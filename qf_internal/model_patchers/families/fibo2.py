"""qf_fibo2_modelpatcher -- FIBO 2.0 (Dev & Edit-Turbo) family seam for QuantFunc PC Engine.

Supports FIBO 2.0 Dev (50-step T2I with text_render two-stage switching and multi-reference
editing) and FIBO 2.0 Edit-Turbo (4-step single-pass editing) via the frozen QuantFunc C-API.
All numeric geometry and policy settings are loaded from configs/fibo2/{qf_native,transformer/config}.json.
"""
import json
import math
import os
import struct

import torch
import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.supported_models
import comfy.supported_models_base

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from ...introspection import safetensors_header as qfh
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype

FAMILY = "fibo2"

_CONFIG_RELDIR = os.path.join("configs", "fibo2")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"

_DEFAULT_ALL_TENSOR_HINTS = (
    ("perceiver.latent_queries",),
    ("layers.0.attention.qkv.", "layers.0.attention.to_q."),
    ("final_layer.linear.",),
)
_DEFAULT_EXCLUDE_TENSOR_HINTS = (
    "cap_embedder.",
    "cap_pad_token",
    "x_pad_token",
    "context_refiner.",
    "shared_block_modulation.",
    "video_head_modulation.",
)
_LORA_KEY_PREFIXES = ("lora_unet_", "lora_te_", "lora_te1_", "lora_te2_", "lycoris_")
_LORA_KEY_SUBSTRS = (".lora_up.", ".lora_down.", ".lora_a.", ".lora_b.", ".hada_w", ".lokr_w", ".dora_scale")
_FP8_DTYPES = ("F8_E4M3", "F8_E5M2", "F8_E8M0")
_DENSE_FLOAT_DTYPES = ("F32", "F16", "BF16", "F64")
_QUANT_INT_DTYPES = ("I8", "U8")
_PACKED_4BIT_WEIGHT_SUFFIXES = qfh.PACKED_4BIT_WEIGHT_SUFFIXES
_INT4_SCALE_SUFFIXES = qfh.INT4_SCALE_SUFFIXES + (".weight_scale", ".weight_scale_2", ".scales")
_GPTQ_AWQ_FORBIDDEN_SUFFIXES = (".qzeros", ".g_idx")
_COMFY_ATTN_CONFIG_SUFFIX = ".comfy_attention.config"
_ROPE_OPTION_KEYS = ("scale_x", "scale_y", "shift_t", "shift_y", "shift_x")


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    return (
        p.startswith("Fibo2")
        or p.startswith("BriaFibo2")
        or p.startswith("QuantFuncFibo2")
        or t in (
            "BriaFibo2Transformer2DModel",
            "QuantFuncFibo2Transformer",
            "QuantFuncFibo2Transformer2DModel",
            "Fibo2",
        )
    )


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_fibo2_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _load_fibo2_transformer_config(bundle_dir=None):
    return qfmp.load_family_manifest(
        FAMILY,
        _CONFIG_RELDIR,
        bundle_dir,
        filename=os.path.join(_TRANSFORMER_DIR, _CONFIG_FILENAME),
        label="transformer config",
    )


def _expected_context_dim_from_cfg(cfg_doc):
    if not isinstance(cfg_doc, dict):
        return None
    cap_feat_dim = cfg_doc.get("cap_feat_dim")
    inj = cfg_doc.get("injection_layers")
    if (
        isinstance(cap_feat_dim, int)
        and not isinstance(cap_feat_dim, bool)
        and cap_feat_dim > 0
        and isinstance(inj, (list, tuple))
    ):
        return (1 + len(inj)) * int(cap_feat_dim)
    return None


def _validate_fibo2_quant_entry(obj, source, expected_convrot_groupsize):
    """Validate one quantization descriptor entry aligned with engine convrot_groupsize semantics."""
    qfh.validate_quant_entry(obj, source, expected_convrot_groupsize=int(expected_convrot_groupsize))


def _anchor_matches(stripped_keys, hint):
    if hint.endswith("."):
        return any(sk.startswith(hint) for sk in stripped_keys)
    return hint in stripped_keys


def _validate_u8_json_tensor(fh, data_start, file_size, key, info, max_bytes, label):
    """Validate a U8 JSON sidecar tensor (.comfy_quant or .comfy_attention.config)."""
    if not isinstance(info, dict):
        raise ValueError(f"malformed {label} tensor entry for {key!r}")
    offsets = info.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"malformed data_offsets for {key!r}")
    begin, end = offsets[0], offsets[1]
    if (
        isinstance(begin, bool)
        or isinstance(end, bool)
        or not isinstance(begin, int)
        or not isinstance(end, int)
    ):
        raise ValueError(f"non-integer data_offsets for {key!r}")
    if begin < 0 or end <= begin or (end - begin) > int(max_bytes):
        raise ValueError(f"invalid {label} byte range [{begin}, {end}] for {key!r}")
    if info.get("dtype") != "U8":
        raise ValueError(f"invalid {label} dtype {info.get('dtype')!r} for {key!r} (expected 'U8')")
    if file_size <= data_start:
        return None
    if data_start + end > file_size:
        raise ValueError(f"truncated {label} tensor payload for {key!r}")
    fh.seek(data_start + begin)
    raw = fh.read(end - begin)
    if len(raw) != end - begin:
        raise ValueError(f"truncated {label} payload read for {key!r}")
    stripped = raw.strip(b"\x00")
    if not stripped:
        raise ValueError(f"empty or zero-filled {label} payload for {key!r}")
    try:
        parsed = json.loads(stripped.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid {label} JSON in {key!r}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} payload in {key!r} must be a JSON object")
    return parsed


def _require_fibo2_checkpoint(weights_path, manifest=None, latent_channels=None, *, lib=None):
    """Fail-closed safetensors header & quant-metadata check for FIBO 2.0 checkpoints."""
    mf = manifest if isinstance(manifest, dict) else _load_fibo2_manifest()
    expected_gs = int(mf["convrot_groupsize"])
    max_cfg_bytes = int(mf["max_comfy_attention_config_bytes"])

    hdr = qfmp.read_safetensors_header(weights_path, FAMILY)
    if not hdr:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint header could not be read or is empty: {weights_path}"
        )

    probed_sealed = qfh.probe_or_verify_sealed_family_header(
        weights_path,
        FAMILY,
        hdr=hdr,
        lib=qfh._active_loaded_engine_lib(lib),
        detected_family_fn=qfh._detect_family_from_tensors_dict,
    )
    if probed_sealed is not None:
        return hdr, {"dim": 0, "attn_config_count": 0, "sealed": True}

    stripped = {}
    orig_by_stripped = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        sk = qfmp.strip_tensor_prefix(k)
        stripped[sk] = v
        orig_by_stripped[sk] = k
    if not stripped:
        raise RuntimeError(f"qf_native {FAMILY}: checkpoint contains no tensors: {weights_path}")

    for sk in stripped:
        skl = sk.lower()
        if any(skl.startswith(p) for p in _LORA_KEY_PREFIXES) or any(s in skl for s in _LORA_KEY_SUBSTRS):
            raise ValueError(
                f"qf_native {FAMILY}: file contains LoRA adapter weights, not a base checkpoint: {weights_path}"
            )

    excluded = (
        tuple(mf["exclude_tensor_hints"])
        if isinstance(mf.get("exclude_tensor_hints"), list)
        else _DEFAULT_EXCLUDE_TENSOR_HINTS
    )
    for hint in excluded:
        if any(hint in sk for sk in stripped):
            raise RuntimeError(
                f"qf_native {FAMILY}: incompatible architecture hint {hint!r} detected; "
                f"expected FIBO 2.0 checkpoint: {weights_path}"
            )

    groups = qfmp.anchor_groups_from_manifest(mf, _DEFAULT_ALL_TENSOR_HINTS)
    missing_groups = []
    for group in groups:
        if not any(_anchor_matches(stripped, hint) for hint in group):
            missing_groups.append(group)
    if missing_groups:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint is missing required FIBO 2.0 anchor(s) "
            f"{missing_groups}: {weights_path}"
        )

    fp8_weights = sorted({
        str(info.get("dtype"))
        for sk, info in stripped.items()
        if sk.endswith(".weight") and isinstance(info, dict) and info.get("dtype") in _FP8_DTYPES
    })
    if fp8_weights:
        raise ValueError(
            f"qf_native {FAMILY}: unsupported FP8 weights {fp8_weights}; "
            f"only canonical quantized checkpoints are supported: {weights_path}"
        )

    meta = hdr.get("__metadata__")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError(f"qf_native {FAMILY}: safetensors __metadata__ must be a JSON object")

    has_valid_qmeta = False
    if isinstance(meta, dict) and "_quantization_metadata" in meta:
        raw_qm = meta["_quantization_metadata"]
        try:
            qm = json.loads(raw_qm) if isinstance(raw_qm, str) else raw_qm
        except ValueError as exc:
            raise ValueError(f"qf_native {FAMILY}: invalid _quantization_metadata JSON: {exc}") from exc
        layers = qm.get("layers") if isinstance(qm, dict) else None
        if not isinstance(layers, dict) or not layers:
            raise ValueError(f"qf_native {FAMILY}: empty or malformed _quantization_metadata.layers")
        for layer_name, layer_cfg in layers.items():
            _validate_fibo2_quant_entry(layer_cfg, f"_quantization_metadata[{layer_name!r}]", expected_gs)
        has_valid_qmeta = True

    has_valid_qweight = False
    qw_keys = [sk for sk in stripped if sk.endswith(_PACKED_4BIT_WEIGHT_SUFFIXES)]
    if qw_keys:
        if any(sk.endswith(_GPTQ_AWQ_FORBIDDEN_SUFFIXES) for sk in stripped):
            raise ValueError(
                f"qf_native {FAMILY}: unsupported GPTQ/AWQ checkpoint (.qzeros/.g_idx are unsupported)"
            )
        bad_qw = sorted({
            str(info.get("dtype")) if isinstance(info, dict) else type(info).__name__
            for sk in qw_keys
            for info in (stripped[sk],)
            if not isinstance(info, dict) or info.get("dtype") not in _QUANT_INT_DTYPES
        })
        if bad_qw:
            raise ValueError(f"qf_native {FAMILY}: unsupported quantized weight dtype(s) {bad_qw}")
        if not any(sk.endswith(_INT4_SCALE_SUFFIXES) for sk in stripped):
            raise ValueError(f"qf_native {FAMILY}: quantized checkpoint lacks required scale tensors")
        has_valid_qweight = True

    has_valid_managed_kv = qfh.has_valid_managed_kv_quant(meta, stripped, err_prefix=f"qf_native {FAMILY}: ")

    has_valid_comfy_quant = False
    cq_keys = sorted(sk for sk in stripped if sk.endswith(".comfy_quant"))
    attn_cfg_keys = sorted(sk for sk in stripped if sk.endswith(_COMFY_ATTN_CONFIG_SUFFIX))
    if cq_keys or attn_cfg_keys:
        hdr_len_size = struct.calcsize("<Q")
        with open(weights_path, "rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            raw_len = fh.read(hdr_len_size)
            if len(raw_len) != hdr_len_size:
                raise ValueError(f"qf_native {FAMILY}: truncated safetensors header length: {weights_path}")
            hdr_len = struct.unpack("<Q", raw_len)[0]
            data_start = hdr_len_size + hdr_len

            if cq_keys:
                for sk in cq_keys:
                    info = stripped[sk]
                    sib_key = f"{sk[:-len('.comfy_quant')]}.weight"
                    sib_info = stripped.get(sib_key)
                    if sib_info is not None:
                        sib_dt = sib_info.get("dtype") if isinstance(sib_info, dict) else None
                        if sib_dt not in _QUANT_INT_DTYPES:
                            raise ValueError(
                                f"qf_native {FAMILY}: unsupported sibling weight dtype {sib_dt!r} for {sk!r}"
                            )
                    elif file_size <= data_start:
                        raise ValueError(
                            f"qf_native {FAMILY}: header-only .comfy_quant entry {sk!r} lacks quantized sibling .weight"
                        )
                    cq_obj = _validate_u8_json_tensor(
                        fh, data_start, file_size, orig_by_stripped[sk], info, max_cfg_bytes, ".comfy_quant"
                    )
                    if cq_obj is not None:
                        _validate_fibo2_quant_entry(cq_obj, orig_by_stripped[sk], expected_gs)
                has_valid_comfy_quant = True

            # Validate all *.comfy_attention.config sidecar tensors when present.
            for sk in attn_cfg_keys:
                _validate_u8_json_tensor(
                    fh,
                    data_start,
                    file_size,
                    orig_by_stripped[sk],
                    stripped[sk],
                    max_cfg_bytes,
                    "comfy_attention.config",
                )

    if not (has_valid_qweight or has_valid_qmeta or has_valid_comfy_quant or has_valid_managed_kv):
        weight_dtypes = sorted({
            str(info.get("dtype"))
            for sk, info in stripped.items()
            if sk.endswith(".weight") and isinstance(info, dict) and info.get("dtype")
        })
        if weight_dtypes and all(dt in _DENSE_FLOAT_DTYPES for dt in weight_dtypes):
            raise ValueError(
                f"qf_native {FAMILY}: unquantized/dense checkpoint weights (dtypes {weight_dtypes}) "
                f"are not supported in ComfyUI plugin: {weights_path}"
            )
        raise ValueError(
            f"qf_native {FAMILY}: checkpoint lacks canonical quantized metadata or tensors: {weights_path}"
        )

    dim = None
    mat_rank = 2
    x_entry = stripped.get("x_embedder.weight")
    if isinstance(x_entry, dict):
        shape = qfmp.validate_shape_dims(x_entry.get("shape"), mat_rank, f"{FAMILY} x_embedder.weight", weights_path)
        dim = int(shape[0])
        if latent_channels is not None and int(shape[1]) != int(latent_channels):
            raise RuntimeError(
                f"qf_native {FAMILY}: x_embedder.weight input dim={shape[1]} != latent_channels={int(latent_channels)}"
            )

    fl_entry = stripped.get("final_layer.linear.weight")
    if isinstance(fl_entry, dict):
        shape = qfmp.validate_shape_dims(
            fl_entry.get("shape"), mat_rank, f"{FAMILY} final_layer.linear.weight", weights_path
        )
        if latent_channels is not None and int(shape[0]) != int(latent_channels):
            raise RuntimeError(
                f"qf_native {FAMILY}: final_layer.linear.weight output dim={shape[0]} != "
                f"latent_channels={int(latent_channels)}"
            )

    return hdr, {"dim": dim, "attn_config_count": len(attn_cfg_keys)}


def _supports_native_bf16(device, lib=None, min_bf16_major=None):
    """Return True when target device supports native BF16 (delegates to qfe.device_supports_native_bf16)."""
    _ = min_bf16_major
    return bool(qfe.device_supports_native_bf16(device, lib=lib))


def _assert_fibo2_engine_version(lib, min_version_str):
    """Fail closed if the loaded native engine reports a version older than min_version_str."""
    if lib is None:
        return
    if not (
        callable(getattr(lib, "qf_version", None))
        or getattr(lib, "_qf_engine_version", None) is not None
        or getattr(lib, "_qf_marker_version", None) is not None
    ):
        return
    ver = qfe.engine_version_tuple(lib)
    req = qfe._version_key(str(min_version_str))
    if ver is None or ver < req:
        ver_str = ".".join(str(x) for x in ver) if ver is not None else "unknown"
        raise RuntimeError(
            f"qf_native {FAMILY}: QuantFunc PC Engine {ver_str} is too old; "
            f"FIBO 2.0 requires >= {min_version_str}."
        )


def _validate_fibo2_rope_options(raw_opts, scale_min, scale_max, tag):
    """Validate FIBO 2.0 rope_options; strictly rejects non-zero shift_t fail-closed."""
    if raw_opts is None:
        return None
    if not isinstance(raw_opts, dict):
        raise RuntimeError(f"qf_native {tag}: rope_options must be a dict (got {type(raw_opts).__name__})")
    clean = {}
    for k, raw_v in raw_opts.items():
        if k not in _ROPE_OPTION_KEYS:
            raise RuntimeError(
                f"qf_native {tag}: unsupported rope_options key {k!r}; allowed: {_ROPE_OPTION_KEYS}"
            )
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise RuntimeError(f"qf_native {tag}: rope_options[{k!r}] must be numeric (got {raw_v!r})")
        v = float(raw_v)
        if not math.isfinite(v):
            raise RuntimeError(f"qf_native {tag}: rope_options[{k!r}]={v!r} must be finite")
        if k == "shift_t" and v != 0.0:
            raise RuntimeError(
                f"qf_native {tag}: rope_options['shift_t']={v} is unsupported on FIBO 2.0 "
                "(only shift_t == 0.0 is allowed)"
            )
        if k in ("scale_x", "scale_y") and v != 0.0 and (v < scale_min or v > scale_max):
            raise RuntimeError(
                f"qf_native {tag}: rope_options[{k!r}]={v} must be 0.0 or in [{scale_min}, {scale_max}]"
            )
        clean[k] = 0.0 if v == 0.0 else v
    return clean or None


_UPSTREAM_FIBO2_SUPPORTED = getattr(comfy.supported_models, "Fibo2", None)


@qfe.console_safe_methods
class _FallbackFibo2Supported(comfy.supported_models_base.BASE):
    """Fallback supported_models config when ComfyUI predates Fibo2."""

    unet_config = {"image_model": "fibo2"}
    sampling_settings = {}
    unet_extra_config = {}
    latent_format = comfy.latent_formats.Flux2
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]
    supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]


_FIBO2_SUPPORTED_BASE = _UPSTREAM_FIBO2_SUPPORTED or _FallbackFibo2Supported


@qfe.console_safe_methods
class _Fibo2Supported(_FIBO2_SUPPORTED_BASE):
    """FIBO 2.0 supported_models config loading sampling_settings from configs/fibo2/qf_native.json."""

    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_fibo2_manifest()
        ss = manifest.get("sampling_settings")
        if isinstance(ss, dict):
            self.sampling_settings = dict(ss)
        mem_factor = manifest.get("memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


_UPSTREAM_FIBO2_MODEL = getattr(comfy.model_base, "Fibo2", None)


@qfe.console_safe_methods
class _FallbackFibo2(comfy.model_base.BaseModel):
    """Fallback BaseModel subclass when ComfyUI predates comfy.model_base.Fibo2."""

    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLUX, device=None):
        super().__init__(model_config, model_type=model_type, device=device, unet_model=None)
        self.memory_usage_factor_conds = ("ref_latents",)


_FIBO2_BASE = _UPSTREAM_FIBO2_MODEL or _FallbackFibo2


@qfe.console_safe_methods
class QFFibo2Model(qfmp.QFImageSessionModel, _FIBO2_BASE):
    """FIBO 2.0 (Dev & Edit-Turbo) wrapper driving the frozen QuantFunc C-API native engine."""

    _TAG = "fibo2"
    _SUPPORTS_COND_SELECT = True
    _ALLOW_FLOAT_NOOP_TEXT_MASK = True
    _NON_BF16_STEP_DTYPE = torch.float16
    _NO_COND_HINT = "wire TextEncodeFibo2"
    _REFUSED_HINT = (
        " (controlnet, reference_latents_method, context_attention_bias, attention_mask, "
        "pooled_output, noise_concat, concat_latent_image, concat_mask, and hooks are unsupported)"
    )
    _ENGINE_IGNORED_COND_KEYS = (
        "reference_latents_method",
        "context_attention_bias",
        "attention_mask",
        "pooled_output",
        "cross_attn_controlnet",
        "noise_concat",
        "concat_latent_image",
        "concat_mask",
        "hooks",
    )

    def __init__(self, model_config, engine, device=None):
        unet_cfg = model_config.unet_config if isinstance(model_config.unet_config, dict) else {}
        manifest = unet_cfg.get("_qf_manifest")
        if not isinstance(manifest, dict):
            manifest = _load_fibo2_manifest()
        cfg_doc = unet_cfg.get("_qf_transformer_config")
        if not isinstance(cfg_doc, dict):
            cfg_doc = _load_fibo2_transformer_config()
        self._manifest = manifest
        self._min_engine_version = str(manifest["min_engine_version"])
        self._rope_scale_min = float(manifest["rope_scale_min"])
        self._rope_scale_max = float(manifest["rope_scale_max"])
        self._latent_channels = int(model_config.latent_format.latent_channels)
        self._expected_context_dim = _expected_context_dim_from_cfg(cfg_doc)
        super().__init__(model_config, engine, device=device)
        self.memory_usage_factor_conds = ("ref_latents",)
        self._sess_max_ctx_seq = 0

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_rope_options = None
        self._begin_ref_latents = None
        self._sess_max_ctx_seq = 0

    def _check_conds(self, kwargs):
        self._require_step_refs_support(kwargs, detail="TextEncodeFibo2 images + vae")

    def concat_cond(self, **kwargs):
        return None

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
            self._check_conds(kwargs)
            out = comfy.model_base.BaseModel.extra_conds(self, **kwargs)

            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                if getattr(cross_attn, "ndim", 0) != 3:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cross_attn must be 3-D [B, S, D] "
                        f"(got {tuple(getattr(cross_attn, 'shape', ()))})"
                    )
                if int(cross_attn.shape[1]) < 1:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cross_attn sequence length must be >= 1 "
                        f"(got {tuple(cross_attn.shape)})"
                    )
                if (
                    self._expected_context_dim is not None
                    and int(cross_attn.shape[-1]) != self._expected_context_dim
                ):
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cross_attn feature dim={int(cross_attn.shape[-1])} "
                        f"!= expected {self._expected_context_dim}"
                    )
                # Gist token count depends on true text length: preserve exact sequence without padding.
                out.update(self._make_cfg_crossattn_cond(cross_attn))
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))

            ref_latents = kwargs.get("reference_latents", None)
            if ref_latents:
                if len(ref_latents) > qfe.QF_MAX_STEP_REFS:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: at most {qfe.QF_MAX_STEP_REFS} reference_latents supported "
                        f"(got {len(ref_latents)})"
                    )
                processed = []
                for lat in ref_latents:
                    if getattr(lat, "ndim", 0) != 4:
                        raise RuntimeError(
                            f"qf_native {self._TAG}: reference_latents must be 4-D [B, C, H, W] "
                            f"(got {tuple(getattr(lat, 'shape', ()))})"
                        )
                    if int(lat.shape[1]) != self._latent_channels:
                        raise RuntimeError(
                            f"qf_native {self._TAG}: reference_latent channels={int(lat.shape[1])} "
                            f"must match {self._latent_channels}"
                        )
                    if int(lat.shape[-2]) <= 0 or int(lat.shape[-1]) <= 0:
                        raise RuntimeError(
                            f"qf_native {self._TAG}: reference_latent spatial dims must be > 0 "
                            f"(got {tuple(lat.shape)})"
                        )
                    scaled = self.process_latent_in(lat)
                    qf_cond_select.propagate_latent_provenance(lat, scaled)
                    processed.append(scaled)
                self._run_extra_cond_refs = list(processed)
                out["ref_latents"] = qf_cond_select.wrap_provenance_cond_list(comfy.conds.CONDList(processed))
                self._run_has_refs = True
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def extra_conds_shapes(self, **kwargs):
        out = super().extra_conds_shapes(**kwargs)
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents:
            out["ref_latents"] = [
                1,
                self._latent_channels,
                sum(math.prod(a.size()[2:]) for a in ref_latents),
            ]
        return out

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs):
        super()._prepare_begin_context(xin, ctx, transformer_options, kwargs)
        self._capture_cond_select_options(transformer_options)
        incoming_refs = kwargs.get("ref_latents")
        if incoming_refs is not None:
            self._begin_ref_latents = list(incoming_refs)
        elif getattr(self, "_run_extra_cond_refs", None):
            self._begin_ref_latents = list(self._run_extra_cond_refs)
        else:
            self._begin_ref_latents = None
        ro = transformer_options.get("rope_options") if isinstance(transformer_options, dict) else None
        self._run_rope_options = _validate_fibo2_rope_options(
            ro, self._rope_scale_min, self._rope_scale_max, self._TAG
        )

    def _begin(self, x_group, ctx_group, *, preserve_run_state=False):
        _assert_fibo2_engine_version(getattr(self._qf, "lib", None), self._min_engine_version)
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = dict(self.residency_opts())
        if self._run_rope_options is not None:
            opts["rope_options"] = dict(self._run_rope_options)
        extra_opts = self._cond_select_session_opts()
        if extra_opts:
            opts.update(extra_opts)

        saved_uuid_map = dict(self._ctx_key_assigner._uuid_to_key)
        saved_step_i = self._step_i
        saved_sess_denoise = self._sess_denoise
        session = self._open_native_session(
            self._TAG,
            (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[-1])),
            _qf_dtype(ctx_group.dtype),
            int(x_group.shape[-1]) * scale,
            int(x_group.shape[-2]) * scale,
            opts,
        )
        if preserve_run_state:
            self._ctx_key_assigner._uuid_to_key = saved_uuid_map
            self._step_i = saved_step_i
            self._sess_denoise = saved_sess_denoise
        sess_mcd = int(getattr(self, "_sess_max_context_seq", 0) or 0)
        eff_max = max(max_seq, sess_mcd)
        self._max_ctx_seq = eff_max
        self._sess_max_ctx_seq = eff_max
        qfe.info(
            f"[qf_native] FIBO2 SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
            f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)}"
        )

    def _apply_model(
        self,
        x,
        t,
        c_concat=None,
        c_crossattn=None,
        control=None,
        transformer_options={},
        **kwargs,
    ):
        self._qf_conds_done = True
        sigma = t
        ctx = c_crossattn
        if ctx is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but the native session consumes no "
                "control input - it would be silently ignored, so it is refused."
            )
        if c_concat is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: c_concat conditioning is not part of the {self._TAG} seam - remove "
                "the node feeding it."
            )
        try:
            if getattr(x, "ndim", 0) != 4:
                raise RuntimeError(
                    f"qf_native {self._TAG}: latent must be 4-D [B, C, H, W] (got {tuple(getattr(x, 'shape', ()))})"
                )
            if int(x.shape[1]) != self._latent_channels:
                raise RuntimeError(
                    f"qf_native {self._TAG}: latent channels={int(x.shape[1])} != {self._latent_channels}"
                )
            if int(x.shape[-2]) <= 0 or int(x.shape[-1]) <= 0:
                raise RuntimeError(
                    f"qf_native {self._TAG}: latent spatial dims must be > 0 (got {tuple(x.shape)})"
                )
            if getattr(ctx, "ndim", 0) != 3:
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_crossattn must be 3-D [B, S, D] (got {tuple(ctx.shape)})"
                )
            if int(ctx.shape[1]) < 1:
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_crossattn sequence length must be >= 1 (got {tuple(ctx.shape)})"
                )
            if (
                self._expected_context_dim is not None
                and int(ctx.shape[-1]) != self._expected_context_dim
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_crossattn feature dim={int(ctx.shape[-1])} "
                    f"!= expected {self._expected_context_dim}"
                )

            dev = x.device
            step_dtype = self._step_input_dtype(x)
            x_in = x if x.dtype == step_dtype else x.to(step_dtype)
            if ctx.dtype != step_dtype or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=step_dtype)

            batch = int(x_in.shape[0])
            ctx_seq = int(ctx.shape[1])
            opening = getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None
            # TextEncodeFibo2 text_render switches to a longer conditioning sequence at sigma <= 0.9:
            # safely reopen the native session with expanded max_context_dims while keeping run state.
            ctx_grew = (not opening) and ctx_seq > int(getattr(self, "_sess_max_ctx_seq", 0))
            self._max_ctx_seq = max(self._max_ctx_seq, ctx_seq)
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_cur=sig_vals[0])
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None

            pre_parsed = None
            step0_b2_refused = False
            if opening or ctx_grew:
                if opening:
                    qfmp.refuse_all_zero_initial_latent(x_in, self._TAG)
                self._stage_schedule(transformer_options, self._TAG)
                self._prepare_begin_context(x_in, ctx, transformer_options, kwargs)
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    ctx,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    trim_by_mask=True,
                    reset_existing=opening,
                    preserve_step_state=(not opening and ctx_grew),
                    fill_slots=False,
                )
                self._begin(x_in[0:1], self._slice_ctx_row(ctx, 0, kwargs), preserve_run_state=ctx_grew)
                self._qf_needs_begin = False

            self._out = self._ensure_scratch("_out", x_in.shape, step_dtype, dev)
            dispatched = (not step0_b2_refused) and self._dispatch_cfg_parallel_b2(
                x_in,
                self._out,
                ctx,
                sig_vals[0],
                step_index,
                dev,
                transformer_options=transformer_options,
                kwargs=kwargs,
                sig_vals=sig_vals,
                trim_by_mask=True,
                squeeze_t1=False,
                reopen_begin_fn=lambda: self._begin(
                    x_in[0:1], self._slice_ctx_row(ctx, 0, kwargs), preserve_run_state=True
                ),
                pre_parsed=pre_parsed,
            )
            if not dispatched:
                chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
                for i in range(batch):
                    qfmp._interrupt_poll_end_session_on_raise(self._qf)
                    xi = x_in[i:i + 1].contiguous()
                    oi = self._out[i:i + 1]
                    ci = self._slice_ctx_row(ctx, i, kwargs)
                    cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
                    ctx_key = self._ctx_key_assigner.key(cuid)
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    p = self.build_step_params(xi, oi, ci, step_index, ctx_key, sig_i, dev)
                    self._denoise_group(p, i, xi, ci, kwargs, step_index, ctx_key)
                    self._qf.step_count += 1
                    self._sess_denoise += 1
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self.model_sampling.calculate_denoised(sigma, self._out.float(), x)
        except BaseException as exc:
            self._recover_after_error(exc)
            raise

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        refs = kwargs.get("ref_latents", None) or []
        if refs:
            if len(refs) > qfe.QF_MAX_STEP_REFS:
                self._qf.end_session_if_open()
                raise RuntimeError(
                    f"qf_native {self._TAG}: at most {qfe.QF_MAX_STEP_REFS} reference latents supported "
                    f"(got {len(refs)})"
                )
            for ref in refs:
                if getattr(ref, "ndim", 0) != 4:
                    self._qf.end_session_if_open()
                    raise RuntimeError(
                        f"qf_native {self._TAG}: reference latents must be 4-D [B, C, H, W]; "
                        f"got {tuple(getattr(ref, 'shape', ()))}"
                    )
                if int(ref.shape[1]) != self._latent_channels:
                    self._qf.end_session_if_open()
                    raise RuntimeError(
                        f"qf_native {self._TAG}: reference latent channels={int(ref.shape[1])} "
                        f"!= {self._latent_channels}"
                    )
        return self._denoise_group_with_refs(p, i, xi, ci, kwargs, step_index, ctx_key, fill_slots=False)


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        eff_bundle = bundle_dir or _default_bundle_dir()
        config_path = os.path.join(eff_bundle, _TRANSFORMER_DIR, _CONFIG_FILENAME)
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native {FAMILY}: transformer config missing: {config_path}")
        manifest = _load_fibo2_manifest(eff_bundle)
        cfg_doc = _load_fibo2_transformer_config(eff_bundle)
        latent_channels = int(
            cfg_doc.get("in_channels", _Fibo2Supported.latent_format.latent_channels)
        )
        _require_fibo2_checkpoint(
            transformer1_path, manifest=manifest, latent_channels=latent_channels
        )
        unet_cfg = {
            "image_model": FAMILY,
            "in_channels": latent_channels,
            "out_channels": latent_channels,
            "disable_unet_model_creation": True,
            "_qf_manifest": manifest,
            "_qf_transformer_config": cfg_doc,
        }
        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": FAMILY, "config_path": config_path},
            _Fibo2Supported,
            unet_cfg,
            QFFibo2Model,
            f"[qf_native] loaded QuantFuncFibo2Loader package={os.path.basename(transformer1_path)} "
            "(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
