"""qf_qwenimage21_modelpatcher -- Qwen-Image-2.1 (t2i + edit) family seam for QuantFunc PC Engine.

Full-quality guard:
  - quality_enhance=True  -> ratio 1.0
  - quality_enhance=False -> ratio 0.85 ONLY when !has_refs && batch == 1 && single_cond_group;
    edit (reference images), CFG > 1, and batch > 1 ALWAYS emit 1.0.
"""
import dataclasses
import math
import os
import weakref

import comfy.model_base
import comfy.model_sampling
import comfy.patcher_extension
import comfy.supported_models
import torch

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from .. import _facade_ns as qfmp
from .. import cfg_parallel as _cp


FAMILY = "qwenimage21"
_CONFIG_RELDIR = os.path.join("configs", "qwen-image-2.1-int4")
_DYNAMIC_SHIFT_WRAPPER_KEY = "quantfunc.qwenimage21_dynamic_shift"
_DYNAMIC_SHIFT_KEYS = (
    "base_shift",
    "base_shift_tol",
    "base_seq_len",
    "anchor_low_seq",
    "anchor_high_seq",
    "anchor_low_mu",
    "anchor_high_mu",
    "max_mu",
)


def matches(pipeline_class, transformer_class=""):
    return (str(pipeline_class) == "QwenImage21Pipeline"
            or str(transformer_class) == "QwenImage21Transformer2DModel")


@qfe.console_safe_methods
class QFQwenImage21Model(qfmp.QFImageSessionModel, comfy.model_base.QwenImage21):
    _TAG = "qwenimage21"
    _HAS_EXACT_PREFIX_CACHE = True
    _SUPPORTS_COND_SELECT = True
    _FILL_STEP_REF_SLOTS = True
    _NO_COND_HINT = "wire TextEncodeQwenImage21"
    _ENGINE_IGNORED_COND_KEYS = (
        "attention_mask", "reference_latents_method", "cross_attn_controlnet",
        "noise_concat", "concat_latent_image", "concat_mask",
    )

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_cond_groups = 0
        self._begin_ref_latents = None

    @property
    def current_patcher(self):
        ref = getattr(self, "_current_patcher", None)
        if isinstance(ref, weakref.ReferenceType):
            return ref()
        return ref

    @current_patcher.setter
    def current_patcher(self, patcher):
        if patcher is None:
            self._current_patcher = None
        else:
            try:
                self._current_patcher = weakref.ref(patcher)
            except TypeError:
                self._current_patcher = patcher

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        try:
            self._run_cond_groups = getattr(self, "_run_cond_groups", 0) + 1
            raw_refs = kwargs.get("reference_latents")
            if raw_refs is not None:
                self._run_has_refs = True
                ref_cond = out.get("ref_latents")
                proc_refs = getattr(ref_cond, "cond", None)
                if isinstance(proc_refs, (list, tuple)) and len(proc_refs) == len(raw_refs):
                    for raw_lat, proc_lat in zip(raw_refs, proc_refs):
                        qf_cond_select.propagate_latent_provenance(raw_lat, proc_lat)
                    self._run_extra_cond_refs = list(proc_refs)
                if ref_cond is not None:
                    out["ref_latents"] = qf_cond_select.wrap_provenance_cond_list(ref_cond)
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def _check_conds(self, kwargs):
        self._require_step_refs_support(
            kwargs, detail="TextEncodeQwenImage21 images + vae")

    @staticmethod
    def _clamp_prefix_cache_cond_select(attachment):
        """Enforce Sacrosanct S-1: lock Qwen-Image-2.1 to ('static', 0) on both auto and explicit paths."""
        if attachment is None:
            return None
        cfg = getattr(attachment, "config", None)
        if cfg is None or not getattr(cfg, "enabled", False):
            return attachment
        if getattr(cfg, "schedule_mode", "static") != "static" or int(getattr(cfg, "dense_tail_steps", 0) or 0) != 0:
            qfe.say(
                f"[qf_native] qwenimage21: clamping cond_select schedule=({cfg.schedule_mode!r}, "
                f"{cfg.dense_tail_steps}) -> ('static', 0) to protect Exact Prefix Cache",
                flush=True,
            )
            clamped_cfg = dataclasses.replace(cfg, schedule_mode="static", dense_tail_steps=0)
            return dataclasses.replace(attachment, config=clamped_cfg)
        return attachment

    def _resolve_cond_select_options(self, transformer_options=None):
        resolved = super()._resolve_cond_select_options(transformer_options)
        return self._clamp_prefix_cache_cond_select(resolved)

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs):
        super()._prepare_begin_context(xin, ctx, transformer_options, kwargs)
        self._capture_cond_select_options(transformer_options)
        if getattr(self, "_active_cond_select_options", None) is not None:
            self._active_cond_select_options = self._clamp_prefix_cache_cond_select(
                self._active_cond_select_options
            )
        incoming_refs = kwargs.get("ref_latents")
        if incoming_refs is not None:
            self._begin_ref_latents = list(incoming_refs)
        elif getattr(self, "_run_extra_cond_refs", None):
            self._begin_ref_latents = list(self._run_extra_cond_refs)
        else:
            self._begin_ref_latents = None

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        if (isinstance(transformer_options, dict) and transformer_options.get("qwen_image21_cache")
                and not getattr(self, "_qi21_cache_noted", False)):
            self._qi21_cache_noted = True
            qfe.say(
                "[qf_native] qwenimage21: QwenImage21Cache settings do not apply to the QuantFunc engine "
                "(sampling is unaffected)", flush=True)
        return super()._apply_model(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        return self._denoise_group_with_refs(p, i, xi, ci, kwargs, step_index, ctx_key, fill_slots=True)


def _validate_dynamic_shift_cfg(raw):
    if not isinstance(raw, dict):
        return None
    out = {}
    for key in _DYNAMIC_SHIFT_KEYS:
        if key not in raw:
            return None
        val = raw[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        fval = float(val)
        if not math.isfinite(fval):
            return None
        out[key] = fval
    if (out["anchor_high_seq"] <= out["anchor_low_seq"]
            or out["base_shift_tol"] <= 0.0
            or out["base_seq_len"] <= 0.0
            or out["max_mu"] < out["base_shift"]
            or out["anchor_high_mu"] < out["anchor_low_mu"]):
        return None
    return out


def _load_dynamic_shift_cfg(bundle_dir=None):
    try:
        raw = _cp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir).get("dynamic_shift")
    except Exception:  # noqa: BLE001
        raw = None
    cfg = _validate_dynamic_shift_cfg(raw)
    if cfg is not None:
        return cfg
    try:
        fallback = _cp.load_family_manifest(FAMILY, _CONFIG_RELDIR, None).get("dynamic_shift")
    except Exception:  # noqa: BLE001
        return None
    return _validate_dynamic_shift_cfg(fallback)


def _compute_dynamic_shift_sigmas(sigmas, latent_image, ms, ds_cfg):
    """Remap default ModelSamplingFlux sigmas to resolution-aware mu without mutating inputs."""
    cfg = _validate_dynamic_shift_cfg(ds_cfg)
    if cfg is None or not isinstance(ms, comfy.model_sampling.ModelSamplingFlux):
        return sigmas
    raw_shift = getattr(ms, "shift", 0.0)
    if isinstance(raw_shift, bool):
        return sigmas
    try:
        base_shift = float(raw_shift)
    except (TypeError, ValueError):
        return sigmas
    if (not math.isfinite(base_shift)
            or abs(base_shift - cfg["base_shift"]) >= cfg["base_shift_tol"]):
        return sigmas
    if not torch.is_tensor(latent_image) or latent_image.ndim not in (4, 5):
        return sigmas
    base_seq = cfg["base_seq_len"]
    seq_len = float(int(latent_image.shape[-2]) * int(latent_image.shape[-1]))
    if seq_len <= base_seq:
        return sigmas
    if (not torch.is_tensor(sigmas) or sigmas.ndim != 1
            or sigmas.numel() == 0 or not sigmas.is_floating_point()):
        return sigmas
    s64 = sigmas.to(dtype=torch.float64)
    if (not bool(torch.isfinite(s64).all().item())
            or not bool((s64 >= 0.0).all().item())
            or not bool((s64 <= 1.0).all().item())):
        return sigmas
    slope = (cfg["anchor_high_mu"] - cfg["anchor_low_mu"]) / (
        cfg["anchor_high_seq"] - cfg["anchor_low_seq"]
    )
    mu = min(cfg["max_mu"], base_shift + slope * (seq_len - base_seq))
    delta = mu - base_shift
    if not math.isfinite(delta) or delta <= 0.0:
        return sigmas
    try:
        ratio = math.exp(delta)
    except OverflowError:
        return sigmas
    if not math.isfinite(ratio) or ratio <= 0.0:
        return sigmas
    remapped = (ratio * s64) / (ratio * s64 + (1.0 - s64))
    if not bool(torch.isfinite(remapped).all().item()):
        return sigmas
    return remapped.to(device=sigmas.device, dtype=sigmas.dtype)


def _make_dynamic_shift_wrapper(ds_cfg):
    def _dynamic_shift_wrapper(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        guider = getattr(executor, "class_obj", None)
        model = getattr(guider, "model_patcher", None)
        get_obj = getattr(model, "get_model_object", None)
        ms = get_obj("model_sampling") if callable(get_obj) else None
        eff_sigmas = _compute_dynamic_shift_sigmas(sigmas, latent_image, ms, ds_cfg)
        return executor(noise, latent_image, sampler, eff_sigmas, *args, **kwargs)

    return _dynamic_shift_wrapper


def _attach_dynamic_shift_wrapper(patcher, ds_cfg):
    if not isinstance(ds_cfg, dict) or not callable(getattr(patcher, "add_wrapper_with_key", None)):
        return
    outer_key = comfy.patcher_extension.WrappersMP.OUTER_SAMPLE
    rem_w = getattr(patcher, "remove_wrappers_with_key", None)
    if callable(rem_w):
        rem_w(outer_key, _DYNAMIC_SHIFT_WRAPPER_KEY)
    patcher.add_wrapper_with_key(
        outer_key,
        _DYNAMIC_SHIFT_WRAPPER_KEY,
        _make_dynamic_shift_wrapper(ds_cfg),
    )


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        config_path = os.path.join(bundle_dir, "transformer", "config.json") if bundle_dir else ""
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native qwenimage21: transformer config missing: {config_path}")
        ds_cfg = _load_dynamic_shift_cfg(bundle_dir)
        patcher = qfmp.family_build(
            deps, transformer1_path,
            {"model_arch": "qwenimage21", "config_path": config_path},
            comfy.supported_models.QwenImage21,
            {"image_model": "qwen_image21", "disable_unet_model_creation": True},
            QFQwenImage21Model,
            f"[qf_native] loaded QuantFuncQwenImage21Loader package={os.path.basename(transformer1_path)} "
            f"(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))
        _attach_dynamic_shift_wrapper(patcher, ds_cfg)
        return patcher

    return build
