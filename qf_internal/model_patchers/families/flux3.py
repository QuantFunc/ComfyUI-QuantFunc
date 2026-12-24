"""qf_flux3_modelpatcher -- FLUX.3 Image (5.6B Base & Distilled) family seam for QuantFunc PC Engine.

Supports FLUX.3 Image 5.6B Base and Distilled (flow-map) variants with up to 10+ reference latents,
native multi-reference condition selection, and exact variable-length text conditioning (no 512-token
zero padding). All numeric settings are loaded from configs/flux3/qf_native.json.
"""
import json
import math
import os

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

FAMILY = "flux3"

_CONFIG_RELDIR = os.path.join("configs", "flux3")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"

_DEFAULT_ALL_TENSOR_HINTS = (
    ("content_mode_blocks.image.0.",),
    ("txt_mode_blocks.0.",),
    ("single_stream_modulations.txt.",),
)
_DEFAULT_EXCLUDE_TENSOR_HINTS = (
    "vector_in.",
    ".img_mod.",
    ".txt_mod.",
    "double_stream_modulation_img.",
)
_QKV_FUSED_MARKER = ".qkv."
_QKV_SPLIT_MARKERS = (".q_proj.", ".k_proj.", ".v_proj.")


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    return (
        p.startswith("Flux3")
        or p.startswith("QuantFuncFlux3")
        or t in ("Flux3Transformer2DModel", "QuantFuncFlux3Transformer2DModel", "Flux3")
    )


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_flux3_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _check_no_mixed_block_qkv(stripped_keys, weights_path):
    """Fail closed when any single FLUX.3 block mixes fused .qkv with split .q_proj/.k_proj/.v_proj."""
    fused_blocks = set()
    split_blocks = set()
    for key in stripped_keys:
        if _QKV_FUSED_MARKER in key:
            fused_blocks.add(key.split(_QKV_FUSED_MARKER, 1)[0])
        for split_m in _QKV_SPLIT_MARKERS:
            if split_m in key:
                split_blocks.add(key.split(split_m, 1)[0])
                break
    overlap = sorted(fused_blocks & split_blocks)
    if overlap:
        raise RuntimeError(
            f"qf_native {FAMILY}: block(s) {overlap} mix fused .qkv and split .q_proj/.k_proj/.v_proj "
            f"tensors in one checkpoint: {weights_path}"
        )


def _require_flux3_checkpoint(weights_path, manifest=None, latent_channels=None, *, lib=None):
    """Fail-closed safetensors header check for FLUX.3 Image (Base & Distilled)."""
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
        return hdr, {"hidden_size": 0, "flow_map": False, "fused_qkv": False, "sealed": True}

    stripped = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        stripped[qfmp.strip_tensor_prefix(k)] = v
    if not stripped:
        raise RuntimeError(f"qf_native {FAMILY}: checkpoint contains no tensors: {weights_path}")

    excluded = (
        tuple(manifest["exclude_tensor_hints"])
        if isinstance(manifest, dict) and isinstance(manifest.get("exclude_tensor_hints"), list)
        else _DEFAULT_EXCLUDE_TENSOR_HINTS
    )
    for hint in excluded:
        if any(hint in sk for sk in stripped):
            raise RuntimeError(
                f"qf_native {FAMILY}: checkpoint matches excluded non-FLUX.3 key {hint!r} "
                f"(legacy FLUX.1 / FLUX.2 checkpoints are not supported on FLUX.3): {weights_path}"
            )

    groups = qfmp.anchor_groups_from_manifest(manifest, _DEFAULT_ALL_TENSOR_HINTS)
    missing_groups = []
    for group in groups:
        if not any(sk.startswith(pfx) for sk in stripped for pfx in group):
            missing_groups.append(group)
    if missing_groups:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint is missing required FLUX.3 anchor(s) "
            f"{missing_groups}: {weights_path}"
        )

    _check_no_mixed_block_qkv(stripped.keys(), weights_path)

    hidden_size = None
    mat_rank = 2
    emb_entry = stripped.get("emb_in.image.weight")
    if isinstance(emb_entry, dict):
        shape = qfmp.validate_shape_dims(
            emb_entry.get("shape"), mat_rank, f"{FAMILY} emb_in.image.weight", weights_path
        )
        hidden_size = int(shape[0])
        if latent_channels is not None and int(shape[1]) != int(latent_channels):
            raise RuntimeError(
                f"qf_native {FAMILY}: emb_in.image.weight input dim={shape[1]} != "
                f"latent_channels={int(latent_channels)}"
            )
    elif isinstance(stripped.get("content_mode_blocks.image.0.attn_out.weight"), dict):
        ao_entry = stripped["content_mode_blocks.image.0.attn_out.weight"]
        shape = qfmp.validate_shape_dims(
            ao_entry.get("shape"), mat_rank, f"{FAMILY} content_mode_blocks.image.0.attn_out.weight", weights_path
        )
        hidden_size = int(shape[0])

    flow_map = any(sk.startswith("ref_time_in.") for sk in stripped)
    fused_qkv = any(_QKV_FUSED_MARKER in sk for sk in stripped)
    return hdr, {"hidden_size": hidden_size, "flow_map": flow_map, "fused_qkv": fused_qkv}


def _supports_native_bf16(device, lib=None):
    """Return True when target device supports native BF16 (delegates to qfe.device_supports_native_bf16)."""
    return bool(qfe.device_supports_native_bf16(device, lib=lib))


def _validate_sample_sigmas(raw_sigmas, min_len, max_len, tag):
    if raw_sigmas is None:
        raise RuntimeError(
            f"qf_native {tag}: sample_sigmas is required in transformer_options (F3_SSIG_REQ)."
        )
    if torch.is_tensor(raw_sigmas):
        if raw_sigmas.dtype == torch.bool:
            raise RuntimeError(f"qf_native {tag}: sample_sigmas tensor must not have bool dtype")
        raw_vals = raw_sigmas.detach().to(device="cpu").reshape(-1).tolist()
    elif isinstance(raw_sigmas, (str, bytes)):
        raise RuntimeError(
            f"qf_native {tag}: sample_sigmas must be a numeric sequence (got {type(raw_sigmas).__name__})"
        )
    else:
        try:
            raw_vals = list(raw_sigmas)
        except TypeError as exc:
            raise RuntimeError(
                f"qf_native {tag}: sample_sigmas must be iterable (got {type(raw_sigmas).__name__})"
            ) from exc
    vals = []
    for idx, raw_v in enumerate(raw_vals):
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise RuntimeError(
                f"qf_native {tag}: sample_sigmas[{idx}]={raw_v!r} must be a finite number (not bool)"
            )
        v = float(raw_v)
        if not math.isfinite(v) or v < 0.0:
            raise RuntimeError(
                f"qf_native {tag}: sample_sigmas[{idx}]={v!r} must be finite and non-negative"
            )
        vals.append(v)
    if len(vals) < min_len or len(vals) > max_len:
        raise RuntimeError(
            f"qf_native {tag}: sample_sigmas length must be in [{min_len}, {max_len}] (got {len(vals)})"
        )
    for idx in range(len(vals) - 1):
        if vals[idx] < vals[idx + 1]:
            raise RuntimeError(
                f"qf_native {tag}: sample_sigmas must be non-increasing "
                f"(index {idx}: {vals[idx]} < {vals[idx + 1]})"
            )
    return vals


_UPSTREAM_FLUX3_SUPPORTED = getattr(comfy.supported_models, "Flux3", None)


@qfe.console_safe_methods
class _FallbackFlux3Supported(comfy.supported_models_base.BASE):
    """Fallback supported_models config when ComfyUI predates Flux3."""

    unet_config = {"image_model": "flux3"}
    sampling_settings = {}
    unet_extra_config = {}
    latent_format = comfy.latent_formats.Flux2
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]
    supported_inference_dtypes = [torch.bfloat16, torch.float32]


_FLUX3_SUPPORTED_BASE = _UPSTREAM_FLUX3_SUPPORTED or _FallbackFlux3Supported


@qfe.console_safe_methods
class _Flux3Supported(_FLUX3_SUPPORTED_BASE):
    """FLUX.3 supported_models config loading sampling_settings from configs/flux3/qf_native.json."""

    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_flux3_manifest()
        ss = manifest.get("sampling_settings")
        if isinstance(ss, dict):
            self.sampling_settings = dict(ss)
        mem_factor = manifest.get("memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


_UPSTREAM_FLUX3_MODEL = getattr(comfy.model_base, "Flux3", None)


@qfe.console_safe_methods
class _FallbackFlux3(comfy.model_base.BaseModel):
    """Fallback BaseModel subclass when ComfyUI predates comfy.model_base.Flux3."""

    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLUX, device=None):
        super().__init__(model_config, model_type=model_type, device=device, unet_model=None)
        self.memory_usage_factor_conds = ("ref_latents",)


_FLUX3_BASE = _UPSTREAM_FLUX3_MODEL or _FallbackFlux3


@qfe.console_safe_methods
class QFFlux3Model(qfmp.QFImageSessionModel, _FLUX3_BASE):
    """FLUX.3 Image (5.6B Base & Distilled) wrapper driving the frozen QuantFunc C-API native engine."""

    _TAG = "flux3"
    _SUPPORTS_COND_SELECT = True
    _NON_BF16_STEP_DTYPE = torch.float32
    _CHECK_STEP_CHANNELS_AND_CTX = True
    _NO_COND_HINT = "wire a FLUX.3 text encoder node (Qwen3-VL)"
    _REFUSED_HINT = " (controlnet, noise_concat, concat_latent_image, concat_mask, and hooks are unsupported)"
    _ENGINE_IGNORED_COND_KEYS = (
        "cross_attn_controlnet",
        "noise_concat",
        "concat_latent_image",
        "concat_mask",
        "hooks",
    )

    def __init__(self, model_config, engine, device=None):
        manifest = (
            model_config.unet_config.get("_qf_manifest")
            if isinstance(model_config.unet_config, dict)
            else None
        )
        if not isinstance(manifest, dict):
            manifest = _load_flux3_manifest()
        self._min_sigmas_len = int(manifest["min_sigmas_len"])
        self._max_sigmas_len = int(manifest["max_sigmas_len"])
        self._flow_map = bool(
            model_config.unet_config.get("flow_map", False)
            if isinstance(model_config.unet_config, dict)
            else False
        )
        self._latent_channels = int(model_config.latent_format.latent_channels)
        super().__init__(model_config, engine, device=device)
        self.memory_usage_factor_conds = ("ref_latents",)

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._sample_sigmas = None
        self._begin_ref_latents = None

    def _check_conds(self, kwargs):
        self._require_step_refs_support(kwargs)
        if kwargs.get("reference_latents_method") is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: 'reference_latents_method' is unsupported on FLUX.3 "
                "(FLUX.3 uses fixed negative reference indexing)."
            )
        if kwargs.get("guidance") is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: 'guidance' conditioning is unsupported on FLUX.3."
            )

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
                # FLUX.3 attends to every text token without padding: preserve exact length.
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
        raw_sigmas = transformer_options.get("sample_sigmas") if isinstance(transformer_options, dict) else None
        self._sample_sigmas = _validate_sample_sigmas(
            raw_sigmas, self._min_sigmas_len, self._max_sigmas_len, self._TAG
        )

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = dict(self.residency_opts())
        if self._sample_sigmas is not None:
            opts["sample_sigmas"] = list(self._sample_sigmas)
        elif self._flow_map:
            raise RuntimeError(
                f"qf_native {self._TAG}: sample_sigmas is required for flow-map checkpoints (F3_SSIG_REQ)."
            )
        extra_opts = self._cond_select_session_opts()
        if extra_opts:
            opts.update(extra_opts)
        session = self._open_native_session(
            self._TAG,
            (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2])),
            _qf_dtype(ctx_group.dtype),
            int(x_group.shape[-1]) * scale,
            int(x_group.shape[-2]) * scale,
            opts,
        )
        qfe.info(
            f"[qf_native] FLUX3 SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
            f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)}"
        )

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        return self._denoise_group_with_refs(p, i, xi, ci, kwargs, step_index, ctx_key, fill_slots=False)


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        eff_bundle = bundle_dir or _default_bundle_dir()
        config_path = os.path.join(eff_bundle, _TRANSFORMER_DIR, _CONFIG_FILENAME)
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native {FAMILY}: transformer config missing: {config_path}")
        manifest = _load_flux3_manifest(eff_bundle)
        with open(config_path, encoding="utf-8") as fh:
            cfg_doc = json.load(fh)
        latent_channels = int(
            cfg_doc.get("in_channels", _Flux3Supported.latent_format.latent_channels)
        )
        _, probed = _require_flux3_checkpoint(
            transformer1_path, manifest=manifest, latent_channels=latent_channels
        )
        hidden_size = int(probed["hidden_size"] or cfg_doc["hidden_size"])
        flow_map = bool(probed["flow_map"] or cfg_doc.get("flow_map", False))
        unet_cfg = {
            "image_model": FAMILY,
            "hidden_size": hidden_size,
            "flow_map": flow_map,
            "disable_unet_model_creation": True,
            "_qf_manifest": manifest,
        }
        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": FAMILY, "config_path": config_path},
            _Flux3Supported,
            unet_cfg,
            QFFlux3Model,
            f"[qf_native] loaded QuantFuncFlux3Loader package={os.path.basename(transformer1_path)} "
            "(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
