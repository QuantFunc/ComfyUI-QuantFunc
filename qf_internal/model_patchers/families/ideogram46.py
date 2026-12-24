"""qf_ideogram46_modelpatcher -- Ideogram 4.6 dev (T2I + multi-reference edit) family seam for QuantFunc PC Engine.

Strictly supports Ideogram 4.6 dev (rejects legacy Ideogram 4.0 checkpoints fail-closed).
All model/scheduler numeric settings and 128-channel latent normalization statistics live in
configs/ideogram-4.6-dev/qf_native.json (zero written-down numeric constants in Python).
"""
from ...capi import abi_helpers as _cabi
import json
import math
import os

import torch
import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.supported_models

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from ...introspection import safetensors_header as qfh
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype

FAMILY = "ideogram46"

_CONFIG_RELDIR = os.path.join("configs", "ideogram-4.6-dev")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"
_EXPECTED_SOURCE_CLASS = "Ideogram46Transformer2DModel"
_REQUIRED_HEADER_KEYS = (
    "ref_latent_proj.weight",
    "reference_latent_indicator.weight",
    "embed_image_indicator.weight",
    "input_proj.weight",
)


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    return (
        p.startswith("Ideogram46")
        or p.startswith("Ideogram4_6")
        or t in (_EXPECTED_SOURCE_CLASS, "Ideogram46")
    )


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_ideogram46_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _require_ideogram46_checkpoint(weights_path, manifest=None, latent_channels=None, *, lib=None):
    """Fail-closed safetensors header validation: accepts Ideogram 4.6 dev, rejects legacy 4.0."""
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
        return hdr

    meta = hdr.get("__metadata__")
    if isinstance(meta, dict) and "source_config" in meta:
        raw_sc = meta.get("source_config")
        if isinstance(raw_sc, str):
            try:
                sc = json.loads(raw_sc)
            except ValueError as exc:
                raise RuntimeError(
                    f"qf_native {FAMILY}: invalid metadata.source_config JSON in {weights_path}: {exc}"
                ) from exc
        elif isinstance(raw_sc, dict):
            sc = raw_sc
        else:
            sc = None
        if not isinstance(sc, dict):
            raise RuntimeError(
                f"qf_native {FAMILY}: metadata.source_config must be a JSON object in {weights_path}"
            )
        cls_name = sc.get("_class_name")
        if cls_name is not None and str(cls_name) != _EXPECTED_SOURCE_CLASS:
            raise RuntimeError(
                f"qf_native {FAMILY}: unsupported metadata.source_config._class_name={cls_name!r}; "
                f"expected {_EXPECTED_SOURCE_CLASS!r} (legacy Ideogram 4.0 is not supported)"
            )

    stripped = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        stripped[qfmp.strip_tensor_prefix(k)] = v

    req = (
        tuple(manifest["required_tensor_hints"])
        if isinstance(manifest, dict) and isinstance(manifest.get("required_tensor_hints"), list)
        else _REQUIRED_HEADER_KEYS
    )
    missing = [k for k in req if k not in stripped]
    if missing:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint is missing required Ideogram 4.6 dev tensor(s) {missing} "
            f"(legacy Ideogram 4.0 checkpoints are not supported): {weights_path}"
        )

    mat_rank = 2
    for key in ("input_proj.weight", "ref_latent_proj.weight"):
        entry = stripped.get(key)
        if not isinstance(entry, dict):
            raise RuntimeError(
                f"qf_native {FAMILY}: header entry {key!r} must be a JSON object: {weights_path}"
            )
        shape = qfmp.validate_shape_dims(entry.get("shape"), mat_rank, f"{FAMILY} {key}", weights_path)
        if key == "input_proj.weight" and latent_channels is not None and shape[1] != int(latent_channels):
            raise RuntimeError(
                f"qf_native {FAMILY}: {key} input dim={shape[1]} != latent_channels={int(latent_channels)}"
            )
    return hdr


@qfe.console_safe_methods
class _FallbackIdeogram46LatentFormat(comfy.latent_formats.Flux2):
    """Data-driven Ideogram 4.6 affine latent format for ComfyUI builds predating comfy.latent_formats.Ideogram46."""

    def __init__(self, scale_values, shift_values):
        super().__init__()
        ch = int(self.latent_channels)
        if len(scale_values) != ch or len(shift_values) != ch:
            raise RuntimeError(
                f"qf_native {FAMILY}: latent_format scale/shift lengths ({len(scale_values)}/{len(shift_values)}) "
                f"must match latent_channels={ch}"
            )
        self.scale = torch.tensor(scale_values, dtype=torch.float32).view(1, ch, 1, 1)
        self.shift = torch.tensor(shift_values, dtype=torch.float32).view(1, ch, 1, 1)

    def process_in(self, latent):
        scale = self.scale.to(device=latent.device, dtype=latent.dtype)
        shift = self.shift.to(device=latent.device, dtype=latent.dtype)
        return torch.addcmul(shift, latent, scale)

    def process_out(self, latent):
        scale = self.scale.to(device=latent.device, dtype=latent.dtype)
        shift = self.shift.to(device=latent.device, dtype=latent.dtype)
        return (latent - shift) / scale


def _resolve_ideogram46_latent_format(manifest):
    upstream = getattr(comfy.latent_formats, "Ideogram46", None)
    if upstream is not None:
        return upstream()
    if not isinstance(manifest, dict):
        raise RuntimeError(f"qf_native {FAMILY}: manifest required to construct Ideogram 4.6 latent format")
    scale_vals = manifest.get("latent_format_scale")
    shift_vals = manifest.get("latent_format_shift")
    if not isinstance(scale_vals, list) or not isinstance(shift_vals, list):
        raise RuntimeError(
            f"qf_native {FAMILY}: manifest missing latent_format_scale/latent_format_shift arrays"
        )
    return _FallbackIdeogram46LatentFormat(scale_vals, shift_vals)


@qfe.console_safe_methods
class _Ideogram46Supported(comfy.supported_models.Ideogram4):
    """Ideogram 4.6 dev supported_models config resolving upstream or data-driven Ideogram46 latent format."""

    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_ideogram46_manifest()
        self.latent_format = _resolve_ideogram46_latent_format(manifest)
        ss = manifest.get("sampling_settings")
        if isinstance(ss, dict):
            base_ss = {}
            if "multiplier" in ss:
                base_ss["multiplier"] = float(ss["multiplier"])
            if "shift" in ss:
                base_ss["shift"] = float(ss["shift"])
            if base_ss:
                self.sampling_settings = base_ss
        mem_factor = manifest.get("memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


def _as_strict_int(val, label):
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an int, got {val!r}")
    return int(val)


def _as_finite_float(val, label):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return out


def _logit_normal_schedule(u, mean, std, logsnr_min, logsnr_max):
    u64 = torch.as_tensor(u, dtype=torch.float64)
    t = 1.0 - torch.special.expit(float(mean) + float(std) * torch.special.ndtri(u64))
    half = 0.5
    t_min = 1.0 / (1.0 + math.exp(half * float(logsnr_max)))
    t_max = 1.0 / (1.0 + math.exp(half * float(logsnr_min)))
    return t.clamp(t_min, t_max)


def compute_ideogram46_sigmas(
    steps=None,
    width=None,
    height=None,
    mu=None,
    std=None,
    alpha=None,
    *,
    manifest=None,
):
    """Pure mathematical logit-normal resolution-shifted sigma schedule matching Ideogram 4.6 dev."""
    doc = manifest if isinstance(manifest, dict) else _load_ideogram46_manifest()
    ss = doc.get("sampling_settings")
    if not isinstance(ss, dict):
        raise RuntimeError(f"qf_native {FAMILY}: manifest missing sampling_settings")

    n_steps = _as_strict_int(ss["steps"] if steps is None else steps, "steps")
    w = _as_strict_int(ss["size_default"] if width is None else width, "width")
    h = _as_strict_int(ss["size_default"] if height is None else height, "height")
    f_mu = _as_finite_float(ss["mu"] if mu is None else mu, "mu")
    f_std = _as_finite_float(ss["std"] if std is None else std, "std")
    f_alpha = _as_finite_float(ss["alpha"] if alpha is None else alpha, "alpha")
    logsnr_min = _as_finite_float(ss["logsnr_min"], "logsnr_min")
    logsnr_max = _as_finite_float(ss["logsnr_max"], "logsnr_max")
    ref_side = _as_finite_float(ss["ref_side"], "ref_side")

    if n_steps < 1:
        raise ValueError(f"steps must be >= 1, got {n_steps}")
    if w < 1 or h < 1:
        raise ValueError(f"width and height must be >= 1, got ({w}, {h})")
    if f_std <= 0.0:
        raise ValueError(f"std must be > 0, got {f_std}")
    if f_alpha < 0.0:
        raise ValueError(f"alpha must be >= 0, got {f_alpha}")
    if ref_side <= 0.0:
        raise ValueError(f"ref_side must be > 0, got {ref_side}")
    if logsnr_min >= logsnr_max:
        raise ValueError(f"logsnr_min ({logsnr_min}) must be < logsnr_max ({logsnr_max})")

    mean = f_mu + f_alpha * math.log((float(w) * float(h)) / (ref_side * ref_side))
    u = torch.linspace(0.0, 1.0, n_steps + 1, dtype=torch.float64)
    sigmas = (1.0 - _logit_normal_schedule(u, mean, f_std, logsnr_min, logsnr_max)).flip(0)
    sigmas[-1] = 0.0
    return sigmas.to(torch.float32)


class QuantFuncIdeogram46Scheduler:
    """Data-driven logit-normal sigma scheduler for Ideogram 4.6 dev (ComfyUI 0.47.0+ compatible)."""

    @classmethod
    def INPUT_TYPES(cls):
        ss = _load_ideogram46_manifest()["sampling_settings"]
        return {
            "required": {
                "steps": (
                    "INT",
                    {
                        "default": int(ss["steps"]),
                        "min": int(ss["steps_min"]),
                        "max": int(ss["steps_max"]),
                        "tooltip": "Number of denoising iterations (default 12 for Ideogram 4.6 dev).",
                    },
                ),
                "width": (
                    "INT",
                    {
                        "default": int(ss["size_default"]),
                        "min": int(ss["size_min"]),
                        "max": int(ss["size_max"]),
                        "step": int(ss["size_step"]),
                        "tooltip": "Target output width in pixels used for resolution-adaptive logSNR shift.",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": int(ss["size_default"]),
                        "min": int(ss["size_min"]),
                        "max": int(ss["size_max"]),
                        "step": int(ss["size_step"]),
                        "tooltip": "Target output height in pixels used for resolution-adaptive logSNR shift.",
                    },
                ),
                "mu": (
                    "FLOAT",
                    {
                        "default": float(ss["mu"]),
                        "min": float(ss["mu_min"]),
                        "max": float(ss["mu_max"]),
                        "step": float(ss["mu_step"]),
                        "tooltip": "Base logSNR schedule mean (default 1.25 for Ideogram 4.6 dev).",
                    },
                ),
                "std": (
                    "FLOAT",
                    {
                        "default": float(ss["std"]),
                        "min": float(ss["std_min"]),
                        "max": float(ss["std_max"]),
                        "step": float(ss["std_step"]),
                        "tooltip": "LogSNR schedule spread (default 2.25 for Ideogram 4.6 dev).",
                    },
                ),
            },
            "optional": {
                "alpha": (
                    "FLOAT",
                    {
                        "default": float(ss["alpha"]),
                        "min": float(ss["alpha_min"]),
                        "max": float(ss["alpha_max"]),
                        "step": float(ss["alpha_step"]),
                        "tooltip": "Resolution shift coefficient for logSNR mean (default 0.25 for Ideogram 4.6 dev).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "get_sigmas"
    CATEGORY = "model/sampling/schedulers"
    DESCRIPTION = "Generates logit-normal resolution-shifted noise schedules for Ideogram 4.6 dev."
    OUTPUT_TOOLTIPS = ("Descending sigma schedule for SamplerCustom.",)

    def get_sigmas(self, steps=None, width=None, height=None, mu=None, std=None, alpha=None):
        return (compute_ideogram46_sigmas(steps=steps, width=width, height=height, mu=mu, std=std, alpha=alpha),)


def _slice_mask_row(attention_mask, row_idx, batch, seq_len):
    if attention_mask is None:
        return None
    if not torch.is_tensor(attention_mask):
        raise RuntimeError(
            f"qf_native {FAMILY}: attention_mask must be a Tensor (got {type(attention_mask).__name__})"
        )
    if attention_mask.ndim == 1:
        row = attention_mask
    elif attention_mask.ndim == 2:
        n_rows = int(attention_mask.shape[0])
        if n_rows == 1:
            row = attention_mask[0]
        elif n_rows == batch:
            row = attention_mask[row_idx]
        else:
            raise RuntimeError(
                f"qf_native {FAMILY}: attention_mask batch={n_rows} does not match input batch={batch}"
            )
    else:
        raise RuntimeError(
            f"qf_native {FAMILY}: attention_mask must be 1-D or 2-D (got {tuple(attention_mask.shape)})"
        )
    if int(row.shape[0]) != seq_len:
        raise RuntimeError(
            f"qf_native {FAMILY}: attention_mask length {int(row.shape[0])} != context length {seq_len}"
        )
    return row


def _trim_context_by_mask(ctx_row, mask_row, has_refs, assistant_prompt_tokens):
    """Trim trailing zero padding from ctx_row; reject non-trailing zero holes and invalid edit lengths."""
    seq_len = int(ctx_row.shape[1])
    if mask_row is None:
        if has_refs and seq_len <= assistant_prompt_tokens:
            raise RuntimeError(
                f"qf_native {FAMILY}: context length {seq_len} must exceed assistant_prompt_tokens "
                f"({assistant_prompt_tokens}) when reference_latents are wired"
            )
        return ctx_row.contiguous(), seq_len

    cpu_mask = mask_row.detach().to(device="cpu")
    if cpu_mask.is_floating_point() and not bool(torch.isfinite(cpu_mask).all().item()):
        raise RuntimeError(f"qf_native {FAMILY}: attention_mask contains non-finite values")
    active = cpu_mask != 0
    eff_len = int(active.sum().item())
    if eff_len == 0:
        if has_refs:
            raise RuntimeError(
                f"qf_native {FAMILY}: all-zero attention_mask (eff_len=0) is invalid with reference_latents"
            )
        return None, 0
    if not bool(active[:eff_len].all().item()):
        raise RuntimeError(
            f"qf_native {FAMILY}: attention_mask contains a non-trailing zero hole; only contiguous "
            "prefix masks with trailing zero padding are supported"
        )
    if has_refs and eff_len <= assistant_prompt_tokens:
        raise RuntimeError(
            f"qf_native {FAMILY}: effective context length {eff_len} must exceed assistant_prompt_tokens "
            f"({assistant_prompt_tokens}) when reference_latents are wired"
        )
    if eff_len == seq_len:
        return ctx_row.contiguous(), eff_len
    return ctx_row[:, :eff_len, :].contiguous(), eff_len


@qfe.console_safe_methods
class QFIdeogram46Model(qfmp.QFImageSessionModel, comfy.model_base.Ideogram4):
    """Ideogram 4.6 dev wrapper driving the frozen QuantFunc C-API native engine."""

    _TAG = "ideogram46"
    _PRESERVE_RAW_AUTO_ATTN_BACKEND = True
    _SUPPORTS_COND_SELECT = True
    _NO_COND_HINT = "wire a Qwen3-VL text encoder or provide image-only conditioning"
    _REFUSED_HINT = (
        " (reference_latents_method, controlnet, noise_concat, concat_latent_image, concat_mask, and hooks "
        "are unsupported)"
    )
    _ENGINE_IGNORED_COND_KEYS = (
        "reference_latents_method",
        "cross_attn_controlnet",
        "noise_concat",
        "concat_latent_image",
        "concat_mask",
        "hooks",
    )

    def __init__(self, model_config, engine, device=None):
        manifest = model_config.unet_config.get("_qf_manifest") if isinstance(model_config.unet_config, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_ideogram46_manifest()
        self._assistant_prompt_tokens = int(manifest["assistant_prompt_tokens"])
        self._ref_patch_size = int(manifest["ref_patch_size"])
        self._latent_channels = int(model_config.latent_format.latent_channels)
        super().__init__(model_config, engine, device=device)
        self.memory_usage_factor_conds = ("ref_latents",)

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._begin_ref_latents = None

    def set_attn_backend(self, v):
        """Preserve raw 'auto' (do not collapse to i4xi8) so dial_opts can map auto->fp16 and pass explicit values."""
        if v is None or v == "":
            self._attn_backend = "auto"
        elif isinstance(v, str):
            s = v.strip().lower()
            self._attn_backend = s if s else "auto"
        else:
            self._attn_backend = str(v)

    def dial_opts(self):
        out = super().dial_opts()
        raw_v = getattr(self, "_attn_backend", None)
        if raw_v is None or raw_v == "":
            attn_backend = "fp16"
        elif isinstance(raw_v, str):
            s = raw_v.strip().lower()
            attn_backend = "fp16" if (not s or s == "auto") else s
        else:
            attn_backend = str(raw_v)
        out["attention_backend"] = attn_backend
        return out

    def _check_conds(self, kwargs):
        self._require_step_refs_support(kwargs)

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
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))

            attention_mask = kwargs.get("attention_mask", None)
            if attention_mask is not None:
                if not torch.is_tensor(attention_mask):
                    raise RuntimeError(
                        f"qf_native {self._TAG}: attention_mask must be a Tensor "
                        f"(got {type(attention_mask).__name__})"
                    )
                if cross_attn is not None:
                    b = int(cross_attn.shape[0])
                    s = int(cross_attn.shape[1])
                    has_refs = bool(kwargs.get("reference_latents"))
                    for i in range(b):
                        row = _slice_mask_row(attention_mask, i, b, s)
                        _trim_context_by_mask(cross_attn[i:i + 1], row, has_refs, self._assistant_prompt_tokens)
                if torch.numel(attention_mask) != int((attention_mask != 0).sum().item()):
                    out["attention_mask"] = comfy.conds.CONDRegular(attention_mask)

            if cross_attn is not None:
                # attention_mask is emitted as CONDRegular matching cross_attn seq_len;
                # only wrap c_crossattn for unequal-len concat when no mask requires equal length.
                if "attention_mask" in out:
                    out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn)
                else:
                    out.update(self._make_cfg_crossattn_cond(cross_attn))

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
            ps = int(self._ref_patch_size)
            ref_tokens = sum(
                ((int(a.shape[-2]) + ps - 1) // ps) * ((int(a.shape[-1]) + ps - 1) // ps)
                for a in ref_latents
            )
            out["ref_latents"] = [1, int(self.latent_format.spacial_downscale_ratio), ref_tokens]
        return out

    def _cond_select_session_opts(self):
        cp_opts = self._effective_cond_select_options()
        if cp_opts is None or not cp_opts.config.enabled:
            return {}
        return qf_cond_select.build_step_ref_session_opts(
            cp_opts,
            getattr(self, "_begin_ref_latents", None),
            ref_patch_size=self._ref_patch_size,
        )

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

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        if ctx_group is not None:
            max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
            max_ctx_dims = (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2]))
            cond_dtype = _qf_dtype(ctx_group.dtype)
            cond_desc = tuple(ctx_group.shape)
        else:
            max_ctx_dims = (0, 0, 0)
            cond_dtype = qfe.QF_DTYPE_BF16
            cond_desc = (0, 0, 0)
        opts = dict(self.residency_opts())
        extra_opts = self._cond_select_session_opts()
        if extra_opts:
            opts.update(extra_opts)
        session = self._open_native_session(
            self._TAG,
            max_ctx_dims,
            cond_dtype,
            int(x_group.shape[-1]) * scale,
            int(x_group.shape[-2]) * scale,
            opts,
        )
        qfe.info(
            f"[qf_native] IDEOGRAM46 SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
            f"latent={tuple(x_group.shape)} cond={cond_desc}"
        )

    def _build_image_only_step_params(self, xi, oi, step_index, ctx_key, sig_i, dev):
        _abi = globals().get("_cabi") or globals().get("ctypes")
        p = qfe.QFStepParams()
        _abi.memset(_abi.byref(p), 0, _abi.sizeof(p))
        p.struct_size = _abi.sizeof(p)
        p.latent_in = xi.data_ptr()
        p.velocity_out = oi.data_ptr()
        p.velocity_out_capacity = oi.numel() * oi.element_size()
        p.dims[:xi.dim()] = list(xi.shape)
        p.dtype = _qf_dtype(xi.dtype)
        p.sigma = sig_i
        p.step_index = step_index
        p.total_steps = self._num_steps
        p.context = 0
        _zeros = (0, 0, 0)
        p.context_dims = (_abi.c_int32 * len(_zeros))(*_zeros)
        p.context_dtype = _qf_dtype(xi.dtype)
        p.cfg_context_key = ctx_key
        _dev = dev if getattr(dev, "type", None) == "cuda" else getattr(self, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _did = getattr(getattr(self, "_qf", None), "device_id", None)
            _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
        p.producer_stream = qfmp._resolve_producer_stream_ptr(_dev)
        return p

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
        refs = kwargs.get("ref_latents", None) or []
        has_refs = bool(refs)
        if ctx is None and has_refs:
            raise RuntimeError(
                f"qf_native {self._TAG}: reference_latents require text conditioning (c_crossattn is None)"
            )
        try:
            dev = x.device
            x_bf = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            if int(x_bf.shape[1]) != self._latent_channels:
                raise RuntimeError(
                    f"qf_native {self._TAG}: latent channels={int(x_bf.shape[1])} != {self._latent_channels}"
                )
            batch = int(x_bf.shape[0])
            attn_mask = kwargs.get("attention_mask", None)
            trimmed_rows = []
            if ctx is not None:
                if ctx.ndim != 3:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: c_crossattn must be 3-D [B, S, D] (got {tuple(ctx.shape)})"
                    )
                if ctx.dtype != torch.bfloat16 or ctx.device != dev:
                    ctx = ctx.to(device=dev, dtype=torch.bfloat16)
                chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
                am_b = int(attn_mask.shape[0]) if (torch.is_tensor(attn_mask) and attn_mask.ndim >= 2) else 0
                for i in range(batch):
                    row_ctx = self._slice_ctx_row(ctx, i, kwargs)
                    am_idx = i if am_b == batch else ((i // b_lat) if (b_lat > 1 and am_b == chunks) else i)
                    am_batch = am_b if am_b > 0 else batch
                    mask_row = _slice_mask_row(attn_mask, am_idx, am_batch, int(row_ctx.shape[1]))
                    ci, eff_len = _trim_context_by_mask(
                        row_ctx, mask_row, has_refs, self._assistant_prompt_tokens
                    )
                    trimmed_rows.append(ci)
                    if eff_len > self._max_ctx_seq:
                        self._max_ctx_seq = eff_len
            else:
                trimmed_rows = [None] * batch

            begin_ctx = next((r for r in trimmed_rows if r is not None), None)
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_cur=sig_vals[0])
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            both_tensor = batch == 2 and all(r is not None for r in trimmed_rows)
            both_none = batch == 2 and all(r is None for r in trimmed_rows)
            symmetric_ctx = both_tensor or both_none
            pre_parsed = None
            step0_b2_refused = False
            if getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None:
                self._stage_schedule(transformer_options, self._TAG)
                self._prepare_begin_context(x_bf, begin_ctx, transformer_options, kwargs)
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    begin_ctx,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    symmetric=symmetric_ctx,
                    ctx_pair=(trimmed_rows[0], trimmed_rows[1]) if batch == 2 else None,
                    allow_none_ctx=True,
                    reset_existing=True,
                )
                self._begin(x_bf[0:1], begin_ctx)
                self._qf_needs_begin = False

            self._out = self._ensure_scratch("_out", x_bf.shape, x_bf.dtype, x_bf.device)
            dispatched = (
                batch == 2
                and symmetric_ctx
                and (not step0_b2_refused)
                and self._dispatch_cfg_parallel_b2(
                    x_bf,
                    self._out,
                    begin_ctx,
                    sig_vals[0],
                    step_index,
                    dev,
                    transformer_options=transformer_options,
                    kwargs=kwargs,
                    sig_vals=sig_vals,
                    ctx_pair=(trimmed_rows[0], trimmed_rows[1]),
                    allow_none_ctx=True,
                    squeeze_t1=False,
                    reopen_begin_fn=lambda: self._begin(x_bf[0:1], begin_ctx),
                    pre_parsed=pre_parsed,
                )
            )
            if not dispatched:
                chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
                for i in range(batch):
                    qfmp._interrupt_poll_end_session_on_raise(self._qf)
                    xi = x_bf[i:i + 1].contiguous()
                    oi = self._out[i:i + 1]
                    ci = trimmed_rows[i]
                    cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
                    ctx_key = self._ctx_key_assigner.key(cuid)
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    if ci is not None:
                        p = self.build_step_params(xi, oi, ci, step_index, ctx_key, sig_i, dev)
                    else:
                        p = self._build_image_only_step_params(xi, oi, step_index, ctx_key, sig_i, dev)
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
        return self._denoise_group_with_refs(p, i, xi, ci, kwargs, step_index, ctx_key, fill_slots=False)


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        eff_bundle = bundle_dir or _default_bundle_dir()
        config_path = os.path.join(eff_bundle, _TRANSFORMER_DIR, _CONFIG_FILENAME)
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native {FAMILY}: transformer config missing: {config_path}")
        manifest = _load_ideogram46_manifest(eff_bundle)
        with open(config_path, encoding="utf-8") as fh:
            cfg_doc = json.load(fh)
        latent_channels = int(cfg_doc.get("in_channels", _Ideogram46Supported.latent_format.latent_channels))
        _require_ideogram46_checkpoint(transformer1_path, manifest=manifest, latent_channels=latent_channels)
        unet_cfg = {
            "image_model": FAMILY,
            "disable_unet_model_creation": True,
            "_qf_manifest": manifest,
        }
        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": FAMILY, "config_path": config_path},
            _Ideogram46Supported,
            unet_cfg,
            QFIdeogram46Model,
            f"[qf_native] loaded QuantFuncIdeogram46Loader package={os.path.basename(transformer1_path)} "
            "(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
