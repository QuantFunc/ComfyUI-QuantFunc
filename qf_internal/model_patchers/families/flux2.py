"""qf_flux2_modelpatcher -- FLUX.2 (Klein 4B/9B & Dev 32B) family seam for QuantFunc PC Engine.

Supports FLUX.2 Klein 4B/9B and Dev 32B (T2I and multi-reference editing) across BFL and Diffusers
checkpoint layouts while rejecting legacy FLUX.1 checkpoints fail-closed via conjunctive global
modulation anchors. All numeric settings are loaded from configs/flux2/qf_native.json.
"""
import json
import math
import os

import torch
import torch.nn.functional as F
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

FAMILY = "flux2"

_CONFIG_RELDIR = os.path.join("configs", "flux2")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"

_DEFAULT_ALL_TENSOR_HINTS = (
    ("double_stream_modulation_img.lin.", "double_stream_modulation_img.linear."),
    ("double_stream_modulation_txt.lin.", "double_stream_modulation_txt.linear."),
    ("single_stream_modulation.lin.", "single_stream_modulation.linear."),
)
_DEFAULT_EXCLUDE_TENSOR_HINTS = (
    "vector_in.",
    ".img_mod.",
    ".txt_mod.",
    "single_blocks.0.modulation.",
    ".norm1.linear.",
    "single_transformer_blocks.0.norm.linear.",
    "time_text_embed.",
)
_BFL_BLOCK_PREFIXES = ("double_blocks.", "single_blocks.")
_DIFFUSERS_BLOCK_PREFIXES = ("transformer_blocks.", "single_transformer_blocks.")
_VALID_MOD_TAILS = tuple(s.lstrip(".") for s in qfh.LINEAR_WEIGHT_SUFFIXES) + ("comfy_quant",)
_VALID_MOD_TAIL_PREFIXES = ("_qweight", "qweight")

_DEFAULT_REF_LATENTS_METHOD = "index"
_VALID_REF_LATENTS_METHODS = (
    "index",
    "index_timestep_zero",
    "offset",
    "uxo",
)
_ROPE_OPTION_KEYS = ("scale_x", "scale_y", "shift_t", "shift_y", "shift_x")


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    return (
        p.startswith("Flux2")
        or p.startswith("QuantFuncFlux2")
        or t in ("Flux2Transformer2DModel", "QuantFuncFlux2Transformer2DModel", "Flux2")
    )


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_flux2_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _is_valid_mod_tensor(key, prefix):
    if not key.startswith(prefix):
        return False
    tail = key[len(prefix):]
    if not tail or "." in tail:
        return False
    return tail in _VALID_MOD_TAILS or tail.startswith(_VALID_MOD_TAIL_PREFIXES)


def _require_flux2_checkpoint(weights_path, manifest=None, latent_channels=None, *, lib=None):
    """Fail-closed safetensors header check: accepts FLUX.2 BFL/Diffusers, rejects legacy FLUX.1."""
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
        return hdr, {"hidden_size": 0, "guidance_embed": False, "sealed": True}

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
                f"qf_native {FAMILY}: legacy FLUX.1 checkpoint detected (matched excluded key {hint!r}); "
                f"only FLUX.2 checkpoints are supported: {weights_path}"
            )

    groups = qfmp.anchor_groups_from_manifest(manifest, _DEFAULT_ALL_TENSOR_HINTS)
    missing_groups = []
    for group in groups:
        if not any(_is_valid_mod_tensor(sk, pfx) for sk in stripped for pfx in group):
            missing_groups.append(group)
    if missing_groups:
        has_flux_blocks = any(
            sk.startswith(_BFL_BLOCK_PREFIXES) or sk.startswith(_DIFFUSERS_BLOCK_PREFIXES)
            for sk in stripped
        )
        legacy_tag = "legacy FLUX.1 or unsupported checkpoint: " if has_flux_blocks else ""
        raise RuntimeError(
            f"qf_native {FAMILY}: {legacy_tag}checkpoint is missing required FLUX.2 global modulation "
            f"anchor(s) {missing_groups}: {weights_path}"
        )

    has_bfl = any(sk.startswith(_BFL_BLOCK_PREFIXES) for sk in stripped)
    has_diffusers = any(sk.startswith(_DIFFUSERS_BLOCK_PREFIXES) for sk in stripped)
    if has_bfl and has_diffusers:
        raise RuntimeError(
            f"qf_native {FAMILY}: mixed BFL and Diffusers layouts in one checkpoint are unsupported: "
            f"{weights_path}"
        )

    hidden_size = None
    mat_rank = 2
    for key in ("img_in.weight", "x_embedder.weight"):
        entry = stripped.get(key)
        if isinstance(entry, dict):
            shape = qfmp.validate_shape_dims(entry.get("shape"), mat_rank, f"{FAMILY} {key}", weights_path)
            hidden_size = int(shape[0])
            if latent_channels is not None and int(shape[1]) != int(latent_channels):
                raise RuntimeError(
                    f"qf_native {FAMILY}: {key} input dim={shape[1]} != latent_channels={int(latent_channels)}"
                )
            break

    guidance_embed = any(
        sk.startswith("guidance_in.") or sk.startswith("time_guidance_embed.guidance_embedder.")
        for sk in stripped
    )
    return hdr, {"hidden_size": hidden_size, "guidance_embed": guidance_embed}


def _supports_native_bf16(device, lib=None):
    """Return True when target device supports native BF16 (delegates to qfe.device_supports_native_bf16)."""
    return bool(qfe.device_supports_native_bf16(device, lib=lib))


def _validate_ref_latents_method(method, tag):
    return qfmp.validate_ref_latents_method(
        method, _VALID_REF_LATENTS_METHODS, tag, default=_DEFAULT_REF_LATENTS_METHOD
    )


def _validate_guidance(val, tag):
    if torch.is_tensor(val):
        if val.dtype == torch.bool:
            raise RuntimeError(f"qf_native {tag}: guidance tensor must not have bool dtype")
        if int(val.numel()) < 1:
            raise RuntimeError(f"qf_native {tag}: guidance tensor must be non-empty")
        fval = float(val.detach().reshape(-1)[0].item())
    elif isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RuntimeError(f"qf_native {tag}: guidance must be numeric (got {val!r})")
    else:
        fval = float(val)
    if not math.isfinite(fval):
        raise RuntimeError(f"qf_native {tag}: guidance must be finite (got {val!r})")
    return fval


def _validate_rope_options(raw_opts, scale_min, scale_max, tag):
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
        if k in ("scale_x", "scale_y") and v != 0.0 and (v < scale_min or v > scale_max):
            raise RuntimeError(
                f"qf_native {tag}: rope_options[{k!r}]={v} must be 0.0 or in [{scale_min}, {scale_max}]"
            )
        clean[k] = v
    return clean or None


_UPSTREAM_FLUX2_SUPPORTED = getattr(comfy.supported_models, "Flux2", None)


@qfe.console_safe_methods
class _FallbackFlux2Supported(comfy.supported_models_base.BASE):
    """Fallback supported_models config when ComfyUI predates Flux2."""

    unet_config = {"image_model": "flux2"}
    sampling_settings = {}
    unet_extra_config = {}
    latent_format = comfy.latent_formats.Flux2
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]
    supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]


_FLUX2_SUPPORTED_BASE = _UPSTREAM_FLUX2_SUPPORTED or _FallbackFlux2Supported


@qfe.console_safe_methods
class _Flux2Supported(_FLUX2_SUPPORTED_BASE):
    """FLUX.2 supported_models config loading sampling_settings from configs/flux2/qf_native.json."""

    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_flux2_manifest()
        ss = manifest.get("sampling_settings")
        if isinstance(ss, dict):
            self.sampling_settings = dict(ss)
        mem_factor = manifest.get("memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


_UPSTREAM_FLUX2_MODEL = getattr(comfy.model_base, "Flux2", None)


@qfe.console_safe_methods
class _FallbackFlux2(comfy.model_base.BaseModel):
    """Fallback BaseModel subclass when ComfyUI predates comfy.model_base.Flux2."""

    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLUX, device=None):
        super().__init__(model_config, model_type=model_type, device=device, unet_model=None)
        self.memory_usage_factor_conds = ("ref_latents",)


_FLUX2_BASE = _UPSTREAM_FLUX2_MODEL or _FallbackFlux2


@qfe.console_safe_methods
class QFFlux2Model(qfmp.QFImageSessionModel, _FLUX2_BASE):
    """FLUX.2 (Klein 4B/9B & Dev 32B) wrapper driving the frozen QuantFunc C-API native engine."""

    _TAG = "flux2"
    _SUPPORTS_COND_SELECT = True
    _NON_BF16_STEP_DTYPE = torch.float32
    _CHECK_STEP_CHANNELS_AND_CTX = True
    _NO_COND_HINT = "wire a FLUX.2 text encoder node (Qwen3 or Mistral3)"
    _REFUSED_HINT = (
        " (pooled_output, attention_mask_img_shape, view_grid, token_masks, reference_views, controlnet, "
        "noise_concat, concat_latent_image, concat_mask, and hooks are unsupported)"
    )
    _ENGINE_IGNORED_COND_KEYS = (
        "pooled_output",
        "attention_mask_img_shape",
        "view_grid",
        "token_masks",
        "reference_views",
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
            manifest = _load_flux2_manifest()
        self._target_text_len = int(manifest["target_text_len"])
        self._default_guidance = float(manifest["default_guidance"])
        self._rope_scale_min = float(manifest["rope_scale_min"])
        self._rope_scale_max = float(manifest["rope_scale_max"])
        self._guidance_embed = bool(
            model_config.unet_config.get("guidance_embed", False)
            if isinstance(model_config.unet_config, dict)
            else False
        )
        self._latent_channels = int(model_config.latent_format.latent_channels)
        super().__init__(model_config, engine, device=device)
        self.memory_usage_factor_conds = ("ref_latents",)

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_ref_latents_method = None
        self._run_rope_options = None
        self._run_guidance = None
        self._begin_ref_latents = None

    def _check_conds(self, kwargs):
        am = kwargs.get("attention_mask", None)
        if am is not None and getattr(am, "ndim", 0) > 2:
            raise RuntimeError(
                f"qf_native {self._TAG}: spatial/regional 'attention_mask' conditioning "
                f"(ndim={getattr(am, 'ndim', 0)}) is unsupported{self._REFUSED_HINT}."
            )
        self._require_step_refs_support(kwargs)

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
                cur_len = int(cross_attn.shape[1])
                if cur_len < self._target_text_len:
                    cross_attn = F.pad(cross_attn, (0, 0, self._target_text_len - cur_len, 0))
                out.update(self._make_cfg_crossattn_cond(cross_attn))
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))

            raw_guidance = kwargs.get("guidance", None)
            if raw_guidance is not None:
                g_val = _validate_guidance(raw_guidance, self._TAG)
                out["guidance"] = comfy.conds.CONDRegular(torch.tensor([g_val], dtype=torch.float32))
                self._run_guidance = g_val
            elif self._guidance_embed:
                out["guidance"] = comfy.conds.CONDRegular(
                    torch.tensor([self._default_guidance], dtype=torch.float32)
                )
                self._run_guidance = self._default_guidance

            raw_method = kwargs.get("reference_latents_method", None)
            canon_method = _validate_ref_latents_method(raw_method, self._TAG)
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
                out["ref_latents_method"] = comfy.conds.CONDConstant(canon_method)
                self._run_ref_latents_method = canon_method
            elif raw_method is not None:
                out["ref_latents_method"] = comfy.conds.CONDConstant(canon_method)
                self._run_ref_latents_method = canon_method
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
        self._run_rope_options = _validate_rope_options(
            ro, self._rope_scale_min, self._rope_scale_max, self._TAG
        )
        if kwargs.get("guidance") is not None:
            self._run_guidance = _validate_guidance(kwargs.get("guidance"), self._TAG)
        elif self._guidance_embed and self._run_guidance is None:
            self._run_guidance = self._default_guidance
        if kwargs.get("ref_latents_method") is not None:
            self._run_ref_latents_method = _validate_ref_latents_method(
                kwargs.get("ref_latents_method"), self._TAG
            )
        elif kwargs.get("ref_latents") and self._run_ref_latents_method is None:
            self._run_ref_latents_method = _DEFAULT_REF_LATENTS_METHOD

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = dict(self.residency_opts())
        if self._run_guidance is not None:
            opts["guidance"] = float(self._run_guidance)
        if self._run_ref_latents_method is not None:
            opts["ref_latents_method"] = self._run_ref_latents_method
        if self._run_rope_options is not None:
            opts["rope_options"] = dict(self._run_rope_options)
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
            f"[qf_native] FLUX2 SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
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
        manifest = _load_flux2_manifest(eff_bundle)
        with open(config_path, encoding="utf-8") as fh:
            cfg_doc = json.load(fh)
        latent_channels = int(
            cfg_doc.get("in_channels", _Flux2Supported.latent_format.latent_channels)
        )
        _, probed = _require_flux2_checkpoint(
            transformer1_path, manifest=manifest, latent_channels=latent_channels
        )
        hidden_size = int(probed["hidden_size"] or cfg_doc["hidden_size"])
        guidance_embed = bool(probed["guidance_embed"] or cfg_doc.get("guidance_embed", False))
        unet_cfg = {
            "image_model": FAMILY,
            "in_channels": latent_channels,
            "out_channels": latent_channels,
            "hidden_size": hidden_size,
            "guidance_embed": guidance_embed,
            "disable_unet_model_creation": True,
            "_qf_manifest": manifest,
        }
        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": FAMILY, "config_path": config_path},
            _Flux2Supported,
            unet_cfg,
            QFFlux2Model,
            f"[qf_native] loaded QuantFuncFlux2Loader package={os.path.basename(transformer1_path)} "
            "(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
