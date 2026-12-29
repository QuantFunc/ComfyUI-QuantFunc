"""QuantFunc MiniMax-H3 Progressive Sampler (`QuantFuncH3ProgressiveSampler`).

Single-pass two-stage progressive sampler for MiniMax-H3 audio+video (and video-only)
workflows that eliminates Stage 2 audio re-noising and audio_scale double-scaling:
  1. Stage 1 runs the selected sampler (default `lcm`, or any wired
     ComfyUI `SAMPLER`) over `sigmas[:split_step + 1]`, capturing `(x_km1, x0_km1)`
     at `step == split_step - 1` (in model-input coordinates).
  2. Video `x0_km1` is mapped to storage space, upscaled via `qf_h3_latent_upscaler`
     (auto-dtype 3D/2D neural upscaler or classic interpolation), and mapped back to model-input
     coordinates to form `video_x0_high`.
  3. Native `qf_enhance_progressive_step(HANDOFF_AV, audio_scale=audio_scale)` computes
     the Stage 2 video resume state and the zero-restart storage-space audio resume state
     (`audio_x_k / ((1 - sigma_k) * audio_scale)`), preventing `audio_scale` double-scaling
     when Stage 2 `CFGGuider.inner_sample` invokes `process_latent_in`.
  4. Stage 2 continues the same sampler over `sigmas[split_step:]` with all-zero noise.
"""

import contextlib
import ctypes
import logging
import math
import os

import numpy as np

_log = logging.getLogger(__name__)

_FALLBACK_UPSCALE_METHODS = ("bilinear", "nearest-exact", "area", "bicubic", "bislerp")
_ENHANCE_REQUIRED_SYMBOLS = (
    "qf_enhance_plan_regions",
    "qf_enhance_crop_regions",
    "qf_enhance_stitch_regions",
    "qf_enhance_progressive_step",
)


# -- Native enhance C-API bridge (prefers qf_capi/qf_engine exports when present) --

class _FallbackQFEnhanceProgressiveStepParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("mode", ctypes.c_int32),
        ("curve_preset", ctypes.c_int32),
        ("num_steps", ctypes.c_int32),
        ("shift_video", ctypes.c_float),
        ("shift_audio", ctypes.c_float),
        ("sigma_km1", ctypes.c_float),
        ("sigma_k", ctypes.c_float),
        ("noise_scale", ctypes.c_float),
        ("audio_scale", ctypes.c_float),
        ("out_video_sigmas", ctypes.POINTER(ctypes.c_float)),
        ("out_audio_sigmas", ctypes.POINTER(ctypes.c_float)),
        ("sigmas_capacity", ctypes.c_size_t),
        ("video_x0_high", ctypes.POINTER(ctypes.c_float)),
        ("video_noise_high", ctypes.POINTER(ctypes.c_float)),
        ("out_video_resume", ctypes.POINTER(ctypes.c_float)),
        ("video_numel", ctypes.c_size_t),
        ("audio_x_km1", ctypes.POINTER(ctypes.c_float)),
        ("audio_x0_km1", ctypes.POINTER(ctypes.c_float)),
        ("out_audio_resume", ctypes.POINTER(ctypes.c_float)),
        ("audio_numel", ctypes.c_size_t),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
    ]


def _import_qf_modules():
    qfc = None
    qfe = None
    qfh3up = None
    if __package__:
        for name in ("qf_capi", "qf_engine", "qf_h3_latent_upscaler"):
            try:
                mod = __import__(f"{__package__}.{name}", fromlist=[name])
            except Exception:  # noqa: BLE001
                mod = None
            if name == "qf_capi":
                qfc = mod
            elif name == "qf_engine":
                qfe = mod
            else:
                qfh3up = mod
    if qfc is None:
        try:
            import qf_capi as qfc  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfc = None
    if qfe is None:
        try:
            import qf_engine as qfe  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfe = None
    if qfh3up is None:
        try:
            import qf_h3_latent_upscaler as qfh3up  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfh3up = None
    return qfc, qfe, qfh3up


def _import_flex_scheduler():
    if __package__:
        try:
            from . import qf_h3_flex_scheduler as qf_flex  # noqa: PLC0415

            return qf_flex
        except Exception:  # noqa: BLE001
            pass
    try:
        import qf_h3_flex_scheduler as qf_flex  # noqa: PLC0415

        return qf_flex
    except Exception:  # noqa: BLE001
        pass
    try:
        import importlib.util  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        sched_path = Path(__file__).resolve().with_name("qf_h3_flex_scheduler.py")
        if sched_path.is_file():
            spec = importlib.util.spec_from_file_location("qf_h3_flex_scheduler", sched_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    except Exception:  # noqa: BLE001
        pass
    return None


def _import_sampler_policy():
    last_exc = None
    if __package__:
        try:
            from .qf_internal.runtime_policy import sampler_policy as sp  # noqa: PLC0415

            return sp
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    try:
        from pathlib import Path  # noqa: PLC0415
        import sys  # noqa: PLC0415

        sp_path = Path(__file__).resolve().parent / "qf_internal" / "runtime_policy" / "sampler_policy.py"
        sp_resolved = sp_path.resolve() if sp_path.is_file() else None
        for mod_key, mod_obj in list(sys.modules.items()):
            if mod_obj is None:
                continue
            if mod_key in ("qf_internal.runtime_policy.sampler_policy", "qf_sampler_policy_standalone"):
                return mod_obj
            if mod_key.endswith(".qf_internal.runtime_policy.sampler_policy"):
                mod_file = getattr(mod_obj, "__file__", None)
                if sp_resolved is not None and mod_file:
                    try:
                        if Path(mod_file).resolve() == sp_resolved:
                            return mod_obj
                    except Exception:  # noqa: BLE001
                        continue
    except Exception as exc:  # noqa: BLE001
        last_exc = exc
    try:
        from qf_internal.runtime_policy import sampler_policy as sp  # noqa: PLC0415

        return sp
    except Exception as exc:  # noqa: BLE001
        last_exc = exc
    try:
        import importlib.util  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415
        import sys  # noqa: PLC0415

        sp_path = Path(__file__).resolve().parent / "qf_internal" / "runtime_policy" / "sampler_policy.py"
        if sp_path.is_file():
            mod_name = "qf_sampler_policy_standalone"
            spec = importlib.util.spec_from_file_location(mod_name, sp_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                # Register before exec_module so Python 3.12 dataclasses + postponed annotations resolve module globals.
                sys.modules[mod_name] = mod
                try:
                    spec.loader.exec_module(mod)
                except Exception:
                    sys.modules.pop(mod_name, None)
                    raise
                return mod
    except Exception as exc:  # noqa: BLE001
        last_exc = exc
    _log.warning(
        "[qf_native] QuantFuncH3ProgressiveSampler: sampler_policy unavailable (%r); "
        "active sampler context not bound.",
        last_exc,
    )
    return None


def _get_progressive_params_cls():
    qfc, qfe, _ = _import_qf_modules()
    return (
        getattr(qfc, "QFEnhanceProgressiveStepParams", None)
        or getattr(qfe, "QFEnhanceProgressiveStepParams", None)
        or _FallbackQFEnhanceProgressiveStepParams
    )


def _require_enhance_lib(lib=None):
    _, qfe, _ = _import_qf_modules()
    if lib is None:
        if qfe is not None and callable(getattr(qfe, "require_native_enhance_api", None)):
            return qfe.require_native_enhance_api()
        if qfe is not None and callable(getattr(qfe, "load_lib", None)):
            lib = qfe.load_lib()
        else:
            raise RuntimeError(
                "QuantFuncH3ProgressiveSampler: QuantFunc engine library is unavailable; "
                "install or update QuantFunc PC Engine (run 'python update.py --engine-only')."
            )
    else:
        if qfe is not None and callable(getattr(qfe, "require_native_enhance_api", None)):
            try:
                return qfe.require_native_enhance_api(lib)
            except TypeError:
                pass
    has_fn = getattr(qfe, "has_native_enhance_api", None) if qfe is not None else None
    if callable(has_fn):
        if not has_fn(lib):
            raise RuntimeError(
                "QuantFuncH3ProgressiveSampler: loaded QuantFunc PC Engine does not expose the native "
                "enhancement API (qf_enhance_*); upgrade QuantFunc PC Engine "
                "(run 'python update.py --engine-only')."
            )
        return lib
    missing = [name for name in _ENHANCE_REQUIRED_SYMBOLS if not callable(getattr(lib, name, None))]
    if missing:
        raise RuntimeError(
            f"QuantFuncH3ProgressiveSampler: loaded QuantFunc PC Engine is missing native enhancement "
            f"symbol(s) {', '.join(missing)}; upgrade QuantFunc PC Engine "
            f"(run 'python update.py --engine-only')."
        )
    return lib


def _last_err_text(lib):
    _, qfe, _ = _import_qf_modules()
    if qfe is not None and callable(getattr(qfe, "last_err", None)):
        try:
            return qfe.last_err(lib)
        except Exception:  # noqa: BLE001
            pass
    fn = getattr(lib, "qf_last_error", None)
    if callable(fn):
        try:
            raw = fn()
            if isinstance(raw, bytes):
                return raw.decode("utf-8", "replace")
            return str(raw or "")
        except Exception:  # noqa: BLE001
            pass
    return "unknown engine error"


# -- Validation & tensor helpers --

def _upscale_method_choices():
    try:
        import nodes as comfy_nodes  # noqa: PLC0415

        methods = getattr(getattr(comfy_nodes, "LatentUpscaleBy", None), "upscale_methods", None)
        if methods:
            return list(methods)
    except Exception:  # noqa: BLE001
        pass
    return list(_FALLBACK_UPSCALE_METHODS)


def _upscale_model_choices():
    _, _, qfh3up = _import_qf_modules()
    fp = None
    try:
        import folder_paths as fp  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        fp = None
    if qfh3up is not None and callable(getattr(qfh3up, "latent_upscale_model_choices", None)):
        return qfh3up.latent_upscale_model_choices(fp)
    return ["none"]


def _unpack_samples(latent_dict, label):
    """Unpack LATENT dict into (samples_obj, video_5d, audio_or_none, is_nested)."""
    import torch  # noqa: PLC0415

    if not isinstance(latent_dict, dict) or "samples" not in latent_dict:
        raise ValueError(f"QuantFuncH3ProgressiveSampler: {label} must be a LATENT dict with 'samples'")
    if latent_dict.get("noise_mask") is not None:
        raise ValueError(f"QuantFuncH3ProgressiveSampler: {label} with noise_mask is not supported")
    samples = latent_dict["samples"]
    is_nested = bool(getattr(samples, "is_nested", False))
    if is_nested:
        parts = list(samples.unbind())
        if len(parts) != 2:
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: {label} NestedTensor must have 2 streams (video, audio), "
                f"got {len(parts)}"
            )
        video, audio = parts[0], parts[1]
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: {label} video stream must be 5D [B,C,T,H,W], "
                f"got {getattr(video, 'shape', type(video).__name__)}"
            )
        if not isinstance(audio, torch.Tensor) or audio.ndim != 4:
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: {label} audio stream must be 4D [B,C,K,T], "
                f"got {getattr(audio, 'shape', type(audio).__name__)}"
            )
        return samples, video, audio, True
    if not isinstance(samples, torch.Tensor) or samples.ndim != 5:
        raise ValueError(
            f"QuantFuncH3ProgressiveSampler: {label} video latent must be 5D [B,C,T,H,W] "
            f"or an AV NestedTensor, got {getattr(samples, 'shape', type(samples).__name__)}"
        )
    return samples, samples, None, False


def _validate_sigmas_and_split(sigmas, split_step):
    import torch  # noqa: PLC0415

    if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or sigmas.dtype == torch.bool or not sigmas.is_floating_point():
        raise ValueError("QuantFuncH3ProgressiveSampler: sigmas must be a 1D floating-point tensor")
    if sigmas.numel() < 3:
        raise ValueError(
            f"QuantFuncH3ProgressiveSampler: sigmas must have at least 3 entries (>= 2 steps), got {sigmas.numel()}"
        )
    sig_cpu = sigmas.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.all(torch.isfinite(sig_cpu))):
        raise ValueError("QuantFuncH3ProgressiveSampler: sigmas must be finite")
    vals = [float(v) for v in sig_cpu.tolist()]
    if any(not (a > b) for a, b in zip(vals, vals[1:])):
        raise ValueError("QuantFuncH3ProgressiveSampler: sigmas must be strictly decreasing")
    if vals[-1] != 0.0:
        raise ValueError(f"QuantFuncH3ProgressiveSampler: terminal sigma must be 0.0, got {vals[-1]!r}")

    total_steps = len(vals) - 1
    if isinstance(split_step, bool) or not isinstance(split_step, int):
        raise ValueError(f"QuantFuncH3ProgressiveSampler: split_step must be an integer, got {split_step!r}")
    if split_step < 1 or split_step >= total_steps:
        raise ValueError(
            f"QuantFuncH3ProgressiveSampler: split_step={split_step} must satisfy 1 <= split_step < total_steps ({total_steps})"
        )

    sigma_km1 = vals[split_step - 1]
    sigma_k = vals[split_step]
    if not (sigma_km1 > sigma_k > 0.0) or sigma_k > 1.0 - 1e-5:
        raise ValueError(
            f"QuantFuncH3ProgressiveSampler: invalid handoff sigmas sigma_km1={sigma_km1!r}, sigma_k={sigma_k!r}"
        )
    return total_steps, sigma_km1, sigma_k


def _compute_refine_step_count_fallback(pct, total_steps):
    """Exact fallback matching qf_engine.compute_refine_step_count when qf_engine is unavailable."""
    total = int(total_steps)
    if total <= 0:
        return 0
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be numeric in [0, 100], got {pct!r}")
    fp = float(pct)
    if not math.isfinite(fp) or fp < 0.0 or fp > 100.0:
        raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be finite in [0.0, 100.0], got {pct!r}")
    if fp <= 0.0:
        return 0
    if fp >= 100.0:
        return total
    scale_micro = 1000000
    denom_micro = 100 * scale_micro
    prod_micro = fp * scale_micro
    floored_micro = math.floor(prod_micro)
    rounded_micro = int(floored_micro) + (1 if (prod_micro - floored_micro) >= 0.5 else 0)
    pct_micro = max(1, rounded_micro)
    return min(total, (pct_micro * total + (denom_micro - 1)) // denom_micro)


def _plan_shared_model_refine_split(mm_low, mm_high, total_steps, split_step, *, low_nested):
    """Split global step-level refinement across Stage 1 / Stage 2 when both guiders share one model."""
    if mm_low is None or mm_low is not mm_high:
        return None
    raw_steps = getattr(mm_low, "_qf_refine_steps", None)
    raw_pct = getattr(mm_low, "_qf_refine_step_pct", None)
    raw_anc = getattr(mm_low, "_qf_refine_step_anchor", None)
    raw_env_pct = os.environ.get("QF_REFINE_STEP_PCT", "").strip()
    raw_env_anc = os.environ.get("QF_REFINE_STEP_ANCHOR", "").strip()

    _, qfe, _ = _import_qf_modules()
    count_fn = getattr(qfe, "compute_refine_step_count", None)
    if not callable(count_fn):
        count_fn = _compute_refine_step_count_fallback
    mm_qf = getattr(mm_low, "_qf", None)

    total = int(total_steps)
    s1_total = int(split_step)
    s2_total = total - s1_total

    # Resolve explicit refine count BEFORE inspecting engine lib so unmaterialized QFLazyEngine
    # is never forced to materialize weights early.
    explicit_r: int | None = None
    if raw_steps is not None:
        if isinstance(raw_steps, bool) or not isinstance(raw_steps, int):
            raise ValueError(f"CA_OPT_RSTEPS: refine_steps must be an integer, got {raw_steps!r}")
        explicit_r = min(max(raw_steps, 0), total)
    elif raw_pct is not None:
        explicit_r = int(count_fn(raw_pct, total))
    elif raw_env_pct:
        try:
            env_pct = float(raw_env_pct)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"CA_OPT_RPCT: invalid QF_REFINE_STEP_PCT={raw_env_pct!r}; expected finite number in [0, 100]"
            ) from exc
        explicit_r = int(count_fn(env_pct, total))

    want_default_refine = explicit_r is None and bool(getattr(mm_low, "_ENGINE_HAS_DEFAULT_REFINE", False))
    if explicit_r is None and not want_default_refine:
        return None

    # Use non-materializing peek_lib() first; only load the shared library (zero weight creation!)
    # when version caps are actually needed for non-zero refine steps or default refine.
    peek_lib_fn = getattr(mm_qf, "peek_lib", None) if mm_qf is not None else None
    if callable(peek_lib_fn):
        lib = peek_lib_fn()
        if lib is None and (want_default_refine or (explicit_r is not None and explicit_r > 0)):
            load_lib_fn = getattr(qfe, "load_lib", None) if qfe is not None else None
            if callable(load_lib_fn):
                try:
                    dev_id = int(getattr(mm_qf, "device_id", 0) or 0)
                except Exception:  # noqa: BLE001
                    dev_id = 0
                try:
                    lib = load_lib_fn(dev_id)
                except Exception:  # noqa: BLE001
                    lib = None
    else:
        lib = getattr(mm_qf, "lib", None) if mm_qf is not None else None

    is_real_or_ver_fn = getattr(qfe, "is_real_or_versioned_engine_lib", None)
    is_real_or_ver = bool(lib is not None and callable(is_real_or_ver_fn) and is_real_or_ver_fn(lib))
    supports_v030_fn = getattr(qfe, "engine_supports_v030", None)
    supports_v030 = bool(lib is not None and callable(supports_v030_fn) and supports_v030_fn(lib))

    if explicit_r is not None:
        global_r = explicit_r
    elif want_default_refine and supports_v030:
        global_r = min(total, max(2, int(count_fn(20.0, total))))
    else:
        return None

    cand_anc = raw_anc if raw_anc is not None else (raw_env_anc or None)
    valid_ancs = getattr(qfe, "VALID_REFINE_STEP_ANCHORS", ("auto", "first", "last", "ends"))
    if cand_anc is not None:
        if not isinstance(cand_anc, str) or cand_anc.strip().lower() not in valid_ancs:
            raise ValueError(
                f"CA_OPT_RANC: invalid refine_step_anchor {cand_anc!r}; expected one of {sorted(valid_ancs)}"
            )
        norm_anc = cand_anc.strip().lower()
    else:
        norm_anc = ""
    if norm_anc == "ends" and global_r > 0 and is_real_or_ver and not supports_v030:
        assert_v030_fn = getattr(qfe, "assert_engine_supports_v030", None)
        if callable(assert_v030_fn):
            assert_v030_fn(lib, "refine_step_anchor='ends'")
        else:
            raise RuntimeError("refine_step_anchor='ends' requires QuantFunc native engine >= 0.0.30")
    if norm_anc in ("first", "last", "ends"):
        eff_anc = norm_anc
    elif supports_v030:
        eff_anc = "ends"
    else:
        # Align with native H3 default: AV resolves "auto" to "last"; video-only resolves to "first".
        eff_anc = "last" if low_nested else "first"

    if eff_anc == "ends":
        r = min(max(global_r, 0), total)
        if r == 0:
            return ((0, "first"), (0, "last"))
        if r >= total:
            return ((s1_total, "first"), (s2_total, "last"))
        first_cnt = r // 2
        last_cnt = r - first_cnt
        if first_cnt <= s1_total and last_cnt <= s2_total:
            return ((first_cnt, "first"), (last_cnt, "last"))
        if first_cnt > s1_total:
            overflow_a = first_cnt - s1_total
            if (last_cnt - overflow_a) in (0, 1):
                return ((s1_total, "first"), (r - s1_total, "ends"))
            return ((s1_total, "first"), (r - s1_total, "last"))
        overflow_b = last_cnt - s2_total
        if (overflow_b - first_cnt) in (0, 1):
            return ((r - s2_total, "ends"), (s2_total, "last"))
        return ((r - s2_total, "first"), (s2_total, "last"))

    if eff_anc == "first":
        s1_steps = min(global_r, s1_total)
        s2_steps = max(0, global_r - s1_total)
    else:
        s2_steps = min(global_r, s2_total)
        s1_steps = max(0, global_r - s2_total)
    return ((s1_steps, eff_anc), (s2_steps, eff_anc))


@contextlib.contextmanager
def _scoped_stage_refine(model, stage_spec):
    """Temporarily apply per-stage refine_steps/anchor on a shared model and always restore original state."""
    if model is None or stage_spec is None:
        yield
        return
    stage_steps, stage_anchor = stage_spec
    sentinel = object()
    attrs = ("_qf_refine_steps", "_qf_refine_step_pct", "_qf_refine_step_anchor")
    saved = tuple(getattr(model, attr, sentinel) for attr in attrs)
    model._qf_refine_steps = int(stage_steps)
    model._qf_refine_step_pct = None
    model._qf_refine_step_anchor = stage_anchor
    try:
        yield
    finally:
        for attr, old_val in zip(attrs, saved):
            if old_val is sentinel:
                try:
                    delattr(model, attr)
                except AttributeError:
                    pass
            else:
                setattr(model, attr, old_val)


@contextlib.contextmanager
def _scoped_stage_sparse_offset(model, step_offset):
    """Temporarily apply global sparse step offset for Stage-2 and always restore original state."""
    if isinstance(step_offset, bool) or not isinstance(step_offset, int) or step_offset < 0:
        raise ValueError(f"QuantFuncH3ProgressiveSampler: step_offset must be a non-negative int, got {step_offset!r}")
    if model is None or step_offset == 0:
        yield
        return
    sentinel = object()
    attr = "_qf_sparse_step_offset"
    saved = getattr(model, attr, sentinel)
    setattr(model, attr, int(step_offset))
    try:
        yield
    finally:
        if saved is sentinel:
            try:
                delattr(model, attr)
            except AttributeError:
                pass
        else:
            setattr(model, attr, saved)


def _resolve_model_sampling(model):
    getter = getattr(model, "get_model_object", None)
    ms = None
    if callable(getter):
        try:
            ms = getter("model_sampling")
        except Exception:  # noqa: BLE001
            ms = None
    if ms is None:
        inner = getattr(model, "model", model)
        ms = getattr(inner, "model_sampling", None)
    return ms


def _resolve_latent_format(model):
    getter = getattr(model, "get_model_object", None)
    lf = None
    if callable(getter):
        try:
            lf = getter("latent_format")
        except Exception:  # noqa: BLE001
            lf = None
    if lf is None:
        inner = getattr(model, "model", model)
        lf = getattr(inner, "latent_format", None)
    return lf


def _resolve_audio_and_noise_scales(model):
    """Read live audio_scale (e.g. 4.0 for MiniMax-H3) and noise_scale from model.model.model_sampling."""
    ms = _resolve_model_sampling(model)
    raw_audio_scale = getattr(ms, "audio_scale", 1.0) if ms is not None else 1.0
    raw_noise_scale = getattr(ms, "noise_scale", 1.0) if ms is not None else 1.0
    if isinstance(raw_audio_scale, bool) or not isinstance(raw_audio_scale, (int, float)):
        raise ValueError(f"QuantFuncH3ProgressiveSampler: invalid model_sampling.audio_scale={raw_audio_scale!r}")
    if isinstance(raw_noise_scale, bool) or not isinstance(raw_noise_scale, (int, float)):
        raise ValueError(f"QuantFuncH3ProgressiveSampler: invalid model_sampling.noise_scale={raw_noise_scale!r}")
    audio_scale = float(raw_audio_scale)
    noise_scale = float(raw_noise_scale)
    if not math.isfinite(audio_scale) or audio_scale <= 0.0:
        raise ValueError(f"QuantFuncH3ProgressiveSampler: audio_scale must be finite and > 0, got {audio_scale!r}")
    if not math.isfinite(noise_scale) or noise_scale <= 0.0:
        raise ValueError(f"QuantFuncH3ProgressiveSampler: noise_scale must be finite and > 0, got {noise_scale!r}")
    return audio_scale, noise_scale


def _clone_detached_cpu_f32(obj):
    import torch  # noqa: PLC0415

    if bool(getattr(obj, "is_nested", False)):
        parts = [t.detach().to(device="cpu", dtype=torch.float32).clone() for t in obj.unbind()]
        return _make_nested(parts)
    return obj.detach().to(device="cpu", dtype=torch.float32).clone()


def _make_nested(tensors):
    try:
        import comfy.nested_tensor as cnt  # noqa: PLC0415

        return cnt.NestedTensor(tensors)
    except Exception:  # noqa: BLE001
        class _FallbackNested:
            def __init__(self, items):
                self.tensors = list(items)
                self.is_nested = True

            def unbind(self):
                return self.tensors

            def to(self, *args, **kwargs):
                return _FallbackNested([t.to(*args, **kwargs) for t in self.tensors])

            @property
            def shape(self):
                return self.tensors[0].shape

            @property
            def device(self):
                return self.tensors[0].device

            @property
            def dtype(self):
                return self.tensors[0].dtype

        return _FallbackNested(tensors)


def _is_cuda_graph_capturing_observable(dev_id=0, *, qfe_mod=None, torch_mod=None):
    """Real observable CUDA graph capture probe using PyTorch stream capture state."""
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None:
            is_init = getattr(cuda_mod, "is_initialized", None)
            cap_fn = getattr(cuda_mod, "is_current_stream_capturing", None)
            if callable(cap_fn) and (not callable(is_init) or is_init()):
                try:
                    dev_ctx = getattr(cuda_mod, "device", None)
                    if callable(dev_ctx):
                        with dev_ctx(int(dev_id)):
                            if bool(cap_fn()):
                                return True
                    elif bool(cap_fn()):
                        return True
                except Exception:  # noqa: BLE001
                    return True
    del qfe_mod
    return False


def should_trigger_stage1_upscaler_preload(
    *,
    step_idx,
    total_steps,
    graph_mode="auto",
    dev_id=0,
    qfe_mod=None,
    torch_mod=None,
):
    """Real observable Stage-1 Upscaler async preload gate.

    - Honors `QF_ASYNC_PRELOAD` and `QF_BG_UPSCALER_PRELOAD` kill switches.
    - Blocks while CUDA graph capture is active.
    - Non-graph (`graph_mode == "off"`): triggers at `step_idx >= 1`.
    - Graph mode (`"auto"` / `"on"`): triggers only after Warm Step 0 + Graph-Capture Step 1
      finish (`total_steps >= 4 and step_idx >= 2`).
    """
    eff_qfe = qfe_mod
    if eff_qfe is None:
        _, eff_qfe, _ = _import_qf_modules()
    env_dis = getattr(eff_qfe, "bg_preload_env_disabled", None) if eff_qfe is not None else None
    if callable(env_dis):
        if env_dis(component="upscaler"):
            return False
    else:
        for env_name in ("QF_ASYNC_PRELOAD", "QF_BG_UPSCALER_PRELOAD"):
            raw = (os.environ.get(env_name) or "").strip().lower()
            if raw not in ("", "auto", "1", "true", "yes", "on"):
                return False
    if _is_cuda_graph_capturing_observable(dev_id, qfe_mod=eff_qfe, torch_mod=torch_mod):
        return False
    gmode = str(graph_mode or "auto").strip().lower()
    if gmode in ("off", "0", "false", "disabled"):
        return int(step_idx) >= 1
    return int(total_steps) >= 4 and int(step_idx) >= 2


def _should_unload_upscaler_after_handoff(
    qfe_mod,
    qfh3up_mod,
    *,
    video_storage,
    target_h,
    target_w,
    keep_patchers,
    parallel_config=None,
    vram_budget_mb=0,
):
    """Delegate Stage 1 -> Stage 2 upscaler residency check to canonical h3_upscaler policy."""
    keep_fn = getattr(qfh3up_mod, "should_keep_upscaler_resident", None)
    if not callable(keep_fn):
        try:
            from qf_internal.vsr import h3_upscaler as _h3up_mod  # noqa: PLC0415

            keep_fn = getattr(_h3up_mod, "should_keep_upscaler_resident", None)
        except Exception:  # noqa: BLE001
            keep_fn = None
    if not callable(keep_fn):
        return True
    return not bool(
        keep_fn(
            video_storage=video_storage,
            target_h=int(target_h),
            target_w=int(target_w),
            parallel_config=parallel_config,
            keep_patchers=keep_patchers,
            vram_budget_mb=vram_budget_mb,
            qfe_mod=qfe_mod,
            qfh3up_mod=qfh3up_mod,
            allow_default_dev0=True,
        )
    )


def _upscale_video_x0(
    video_storage,
    target_h,
    target_w,
    *,
    upscale_method,
    upscale_model,
    sharpness,
    parallel_config=None,
    keep_patchers=None,
    _out_meta=None,
):
    """Upscale 5D [B, C, T, H, W] video latent via neural 3D/2D upscaler (auto dtype: BF16 on RTX 30-series+, FP32 on older GPUs/CPU) or classic interpolation."""
    if _out_meta is not None:
        _out_meta["did_neural_upscale"] = False
    _, qfe, qfh3up = _import_qf_modules()
    in_h, in_w = int(video_storage.shape[-2]), int(video_storage.shape[-1])
    if target_h == in_h and target_w == in_w:
        return video_storage.clone()

    model_path = None
    if upscale_model and upscale_model != "none":
        if qfh3up is None or not callable(getattr(qfh3up, "resolve_latent_upscale_model_path", None)):
            raise RuntimeError("QuantFuncH3ProgressiveSampler: qf_h3_latent_upscaler module is unavailable")
        fp = None
        try:
            import folder_paths as fp  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            fp = None
        model_path = qfh3up.resolve_latent_upscale_model_path(upscale_model, fp)

    if model_path is not None:
        up_kw = {"sharpness": int(sharpness)}
        if parallel_config is not None:
            up_kw["parallel_config"] = parallel_config
        if keep_patchers is not None:
            up_kw["keep_patchers"] = keep_patchers
        exc_raised = False
        try:
            up_out = qfh3up.upscale_video_latent(video_storage, int(target_h), int(target_w), model_path, **up_kw)
            if _out_meta is not None:
                _out_meta["did_neural_upscale"] = True
            return up_out
        except BaseException:
            exc_raised = True
            raise
        finally:
            unload_fn = getattr(qfh3up, "unload_native_upscaler_cache_vram", None)
            if callable(unload_fn) and (
                exc_raised
                or _should_unload_upscaler_after_handoff(
                    qfe,
                    qfh3up,
                    video_storage=video_storage,
                    target_h=int(target_h),
                    target_w=int(target_w),
                    keep_patchers=keep_patchers,
                    parallel_config=parallel_config,
                )
            ):
                unload_fn()

    try:
        import comfy.utils as cutils  # noqa: PLC0415

        return cutils.common_upscale(video_storage, int(target_w), int(target_h), upscale_method, "disabled")
    except Exception:  # noqa: BLE001
        import torch.nn.functional as F  # noqa: PLC0415

        b, c, t, _h, _w = video_storage.shape
        mode = "nearest" if upscale_method == "nearest-exact" else ("bicubic" if upscale_method == "bicubic" else "bilinear")
        flat = video_storage.permute(0, 2, 1, 3, 4).reshape(b * t, c, in_h, in_w)
        kwargs = {"mode": mode}
        if mode in ("bilinear", "bicubic"):
            kwargs["align_corners"] = False
        up = F.interpolate(flat, size=(int(target_h), int(target_w)), **kwargs)
        return up.reshape(b, t, c, int(target_h), int(target_w)).permute(0, 2, 1, 3, 4)


def _upscale_video_x0_ex(
    video_storage,
    target_h,
    target_w,
    *,
    upscale_method,
    upscale_model,
    sharpness,
    parallel_config=None,
    keep_patchers=None,
):
    """Internal helper returning (upscaled_tensor, did_neural_upscale) while preserving _upscale_video_x0 signature."""
    meta = {}
    out_tensor = _upscale_video_x0(
        video_storage,
        target_h,
        target_w,
        upscale_method=upscale_method,
        upscale_model=upscale_model,
        sharpness=sharpness,
        parallel_config=parallel_config,
        keep_patchers=keep_patchers,
        _out_meta=meta,
    )
    return out_tensor, bool(meta.get("did_neural_upscale", False))


def _mark_neural_upscaled_storage(tensor):
    """Best-effort register tensor untyped_storage weakref with qf_image_cas (package + top-level)."""
    mods = []
    seen_ids = set()
    if __package__:
        try:
            from . import qf_image_cas as _pkg_qfcas  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            _pkg_qfcas = None
        if _pkg_qfcas is not None:
            mods.append(_pkg_qfcas)
            seen_ids.add(id(_pkg_qfcas))
    try:
        import qf_image_cas as _top_qfcas  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        _top_qfcas = None
    if _top_qfcas is not None and id(_top_qfcas) not in seen_ids:
        mods.append(_top_qfcas)
        seen_ids.add(id(_top_qfcas))
    for _qfcas in mods:
        mark_fn = getattr(_qfcas, "mark_neural_upscaled_tensor", None)
        if callable(mark_fn):
            mark_fn(tensor)


def compute_progressive_handoff_native(
    *,
    video_x0_high,
    video_noise_high,
    sigma_km1,
    sigma_k,
    noise_scale=1.0,
    audio_scale=1.0,
    audio_x_km1=None,
    audio_x0_km1=None,
    lib=None,
):
    """Call native `qf_enhance_progressive_step(HANDOFF_AV)` with explicit `audio_scale`."""
    import torch  # noqa: PLC0415

    qf_ok = 0
    mode_handoff_av = 1
    native = _require_enhance_lib(lib)
    params_cls = _get_progressive_params_cls()

    vx0_np = np.ascontiguousarray(video_x0_high.detach().to(device="cpu", dtype=torch.float32).numpy(), dtype=np.float32)
    vnoise_np = np.ascontiguousarray(video_noise_high.detach().to(device="cpu", dtype=torch.float32).numpy(), dtype=np.float32)
    if vx0_np.shape != vnoise_np.shape:
        raise ValueError(
            f"QuantFuncH3ProgressiveSampler: video_x0_high shape {vx0_np.shape} != video_noise_high shape {vnoise_np.shape}"
        )
    if not (np.all(np.isfinite(vx0_np)) and np.all(np.isfinite(vnoise_np))):
        raise ValueError("QuantFuncH3ProgressiveSampler: video handoff tensors contain non-finite values")
    out_v_np = np.empty_like(vx0_np)

    has_audio = audio_x_km1 is not None or audio_x0_km1 is not None
    if has_audio:
        if audio_x_km1 is None or audio_x0_km1 is None:
            raise ValueError("QuantFuncH3ProgressiveSampler: both audio_x_km1 and audio_x0_km1 are required for AV handoff")
        ax_np = np.ascontiguousarray(audio_x_km1.detach().to(device="cpu", dtype=torch.float32).numpy(), dtype=np.float32)
        ax0_np = np.ascontiguousarray(audio_x0_km1.detach().to(device="cpu", dtype=torch.float32).numpy(), dtype=np.float32)
        if ax_np.shape != ax0_np.shape:
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: audio_x_km1 shape {ax_np.shape} != audio_x0_km1 shape {ax0_np.shape}"
            )
        if not (np.all(np.isfinite(ax_np)) and np.all(np.isfinite(ax0_np))):
            raise ValueError("QuantFuncH3ProgressiveSampler: audio handoff tensors contain non-finite values")
        out_a_np = np.empty_like(ax_np)
        audio_numel = int(ax_np.size)
    else:
        ax_np = None
        ax0_np = None
        out_a_np = None
        audio_numel = 0

    f_ptr = ctypes.POINTER(ctypes.c_float)
    params = params_cls()
    ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
    params.struct_size = ctypes.sizeof(params)
    params.mode = mode_handoff_av
    params.curve_preset = 0
    params.num_steps = 0
    params.shift_video = 0.0
    params.shift_audio = 0.0
    params.sigma_km1 = float(sigma_km1)
    params.sigma_k = float(sigma_k)
    params.noise_scale = float(noise_scale)
    params.audio_scale = float(audio_scale)
    params.video_x0_high = vx0_np.ctypes.data_as(f_ptr)
    params.video_noise_high = vnoise_np.ctypes.data_as(f_ptr)
    params.out_video_resume = out_v_np.ctypes.data_as(f_ptr)
    params.video_numel = int(vx0_np.size)
    if has_audio and out_a_np is not None:
        params.audio_x_km1 = ax_np.ctypes.data_as(f_ptr)
        params.audio_x0_km1 = ax0_np.ctypes.data_as(f_ptr)
        params.out_audio_resume = out_a_np.ctypes.data_as(f_ptr)
        params.audio_numel = audio_numel
    else:
        params.audio_x_km1 = None
        params.audio_x0_km1 = None
        params.out_audio_resume = None
        params.audio_numel = 0
    params.flags = 0
    params.options_json = None

    st = int(native.qf_enhance_progressive_step(ctypes.pointer(params)))
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncH3ProgressiveSampler: qf_enhance_progressive_step(HANDOFF_AV) failed "
            f"(status {st}): {_last_err_text(native)}"
        )
    if not np.all(np.isfinite(out_v_np)):
        raise RuntimeError("QuantFuncH3ProgressiveSampler: native handoff produced non-finite video resume state")
    if out_a_np is not None and not np.all(np.isfinite(out_a_np)):
        raise RuntimeError("QuantFuncH3ProgressiveSampler: native handoff produced non-finite audio resume state")

    v_out = torch.from_numpy(out_v_np)
    a_out = torch.from_numpy(out_a_np) if out_a_np is not None else None
    return v_out, a_out


class QuantFuncH3ProgressiveSampler:
    """Two-stage progressive MiniMax-H3 AV/video sampler with zero-restart audio handoff."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Loaded MiniMax-H3 MODEL providing model_sampling and latent_format."}),
                "guider_low": ("GUIDER", {"tooltip": "Stage 1 low-resolution guider."}),
                "guider_high": ("GUIDER", {"tooltip": "Stage 2 high-resolution guider."}),
                "latent_low": ("LATENT", {"tooltip": "Stage 1 low-resolution AV or video latent."}),
                "latent_high_template": (
                    "LATENT",
                    {"tooltip": "Stage 2 target-resolution AV or video latent template (defines high-res H, W)."},
                ),
                "noise_seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": "Deterministic base seed for Stage 1 noise and Stage 2 video re-noising.",
                    },
                ),
                "split_step": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 64,
                        "step": 1,
                        "tooltip": (
                            "Number of Stage 1 passes executed before progressive handoff to Stage 2 "
                            "(when sigmas is disconnected, <= 2 auto-selects 4-step standard and >= 3 selects 6-step standard)."
                        ),
                    },
                ),
                "upscale_method": (
                    _upscale_method_choices(),
                    {
                        "default": "nearest-exact",
                        "tooltip": "Classic interpolation fallback when upscale_model is 'none'.",
                    },
                ),
            },
            "optional": {
                "upscale_model": (
                    _upscale_model_choices(),
                    {
                        "default": "none",
                        "tooltip": (
                            "Optional 3D/2D neural latent upscaler checkpoint in models/latent_upscale_models/ "
                            "(auto dtype: BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; "
                            "override via QF_UPSCALER_DTYPE=fp32)."
                        ),
                    },
                ),
                "sharpness": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 6,
                        "step": 1,
                        "tooltip": "Neural upscaler sharpness tier (1 = most natural default, 6 = sharpest).",
                    },
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": "Optional Multi-GPU configuration wired from QuantFunc Multi-GPU Config.",
                    },
                ),
                "sigmas": (
                    "SIGMAS",
                    {
                        "tooltip": (
                            "Optional strictly decreasing sigma schedule ending at 0.0. "
                            "Defaults to 4-step standard (split_step <= 2) or 6-step standard (split_step >= 3) when disconnected."
                        ),
                    },
                ),
                "sampler": (
                    "SAMPLER",
                    {
                        "tooltip": "Optional ComfyUI SAMPLER (e.g. from KSamplerSelect: lcm, euler, etc.). Defaults to 'lcm' when disconnected.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("output", "denoised_output")
    FUNCTION = "sample"
    CATEGORY = "model/sampling/custom"
    DESCRIPTION = (
        "Executes two-stage progressive sampling for MiniMax-H3 with user-selectable sampler "
        "(defaults to lcm) and optional sigma schedule (auto-fallback when disconnected): "
        "upscales Stage 1 video denoised latents to Stage 2 resolution while continuing the audio "
        "ODE seamlessly without audio noise restart or audio_scale double-scaling."
    )

    def sample(
        self,
        model,
        guider_low,
        guider_high,
        sigmas=None,
        latent_low=None,
        latent_high_template=None,
        noise_seed=0,
        split_step=1,
        upscale_method="nearest-exact",
        upscale_model="none",
        sharpness=1,
        parallel_config=None,
        sampler=None,
    ):
        import torch  # noqa: PLC0415
        import comfy.model_management as mm  # noqa: PLC0415
        import comfy.sample as csample  # noqa: PLC0415
        import comfy.samplers as csamplers  # noqa: PLC0415
        import comfy.utils as cutils  # noqa: PLC0415

        if isinstance(noise_seed, bool) or not isinstance(noise_seed, int):
            raise ValueError(f"QuantFuncH3ProgressiveSampler: noise_seed must be an integer, got {noise_seed!r}")
        valid_methods = _upscale_method_choices()
        if not isinstance(upscale_method, str) or upscale_method not in valid_methods:
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: upscale_method must be one of {valid_methods}, got {upscale_method!r}"
            )
        _, _, qfh3up = _import_qf_modules()
        if qfh3up is not None and callable(getattr(qfh3up, "validate_sharpness", None)):
            sharp = qfh3up.validate_sharpness(sharpness)
        else:
            if isinstance(sharpness, bool) or not isinstance(sharpness, int) or not (1 <= sharpness <= 6):
                raise ValueError(f"QuantFuncH3ProgressiveSampler: sharpness must be an int in [1, 6], got {sharpness!r}")
            sharp = int(sharpness)

        if sampler is not None and not callable(getattr(sampler, "sample", None)):
            raise ValueError(
                "QuantFuncH3ProgressiveSampler: sampler must provide a callable .sample(...) method "
                "(wire KSamplerSelect or leave disconnected for default lcm)"
            )
        if isinstance(split_step, bool) or not isinstance(split_step, int) or split_step < 1:
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: split_step must be a positive integer, got {split_step!r}"
            )
        if sigmas is None:
            qf_flex = _import_flex_scheduler()
            if qf_flex is None or not callable(getattr(qf_flex, "compute_sigmas_list", None)):
                raise RuntimeError(
                    "QuantFuncH3ProgressiveSampler: default sigma schedule requires qf_h3_flex_scheduler"
                )
            default_steps, default_sched = ("4" if int(split_step) <= 2 else "6"), "standard"
            sigmas = torch.tensor(
                qf_flex.compute_sigmas_list(model, steps=default_steps, schedule=default_sched),
                dtype=torch.float32,
                device="cpu",
            )

        _total_steps, sigma_km1, sigma_k = _validate_sigmas_and_split(sigmas, split_step)

        samples_low, vid_low, aud_low, low_nested = _unpack_samples(latent_low, "latent_low")
        _samples_hi, vid_hi_tpl, aud_hi_tpl, hi_nested = _unpack_samples(latent_high_template, "latent_high_template")

        if low_nested != hi_nested:
            raise ValueError(
                "QuantFuncH3ProgressiveSampler: latent_low and latent_high_template must both be AV NestedTensors "
                "or both be pure video latents"
            )
        if tuple(int(d) for d in vid_low.shape[:3]) != tuple(int(d) for d in vid_hi_tpl.shape[:3]):
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: video (B,C,T) mismatch between latent_low {tuple(vid_low.shape)} "
                f"and latent_high_template {tuple(vid_hi_tpl.shape)}"
            )
        low_h, low_w = int(vid_low.shape[-2]), int(vid_low.shape[-1])
        target_h, target_w = int(vid_hi_tpl.shape[-2]), int(vid_hi_tpl.shape[-1])
        if target_h < low_h or target_w < low_w:
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: latent_high_template spatial size ({target_h}x{target_w}) "
                f"must be >= latent_low ({low_h}x{low_w})"
            )
        if low_nested and tuple(int(d) for d in aud_low.shape) != tuple(int(d) for d in aud_hi_tpl.shape):
            raise ValueError(
                f"QuantFuncH3ProgressiveSampler: audio shape mismatch between latent_low {tuple(aud_low.shape)} "
                f"and latent_high_template {tuple(aud_hi_tpl.shape)}"
            )

        # Fail closed on missing 57-symbol native enhancement API before executing Stage 1.
        native = _require_enhance_lib()
        audio_scale, noise_scale = _resolve_audio_and_noise_scales(model)
        latent_format = _resolve_latent_format(model)

        sigmas_stage1 = sigmas[: split_step + 1]
        sigmas_stage2 = sigmas[split_step:]
        active_sampler = csamplers.ksampler("lcm") if sampler is None else sampler
        active_sampler_name = "lcm" if sampler is None else None
        sp_mod = _import_sampler_policy()
        sampler_ctx = (
            sp_mod.ActiveSamplerContext(active_sampler, sampler_name=active_sampler_name)
            if sp_mod is not None else contextlib.nullcontext()
        )
        disable_pbar = not bool(getattr(cutils, "PROGRESS_BAR_ENABLED", True))

        mm_low = getattr(getattr(guider_low, "model_patcher", None), "model", None)
        mm_high = getattr(getattr(guider_high, "model_patcher", None), "model", None)
        refine_split = _plan_shared_model_refine_split(
            mm_low, mm_high, _total_steps, split_step, low_nested=low_nested
        )
        s1_refine = refine_split[0] if refine_split is not None else None
        s2_refine = refine_split[1] if refine_split is not None else None

        _, qfe_mod, _ = _import_qf_modules()
        high_patcher_pre = getattr(guider_high, "model_patcher", None)
        keep_patchers_pre = (high_patcher_pre,) if high_patcher_pre is not None else (model,)
        s1_eng = getattr(mm_low, "_qf", None) if mm_low is not None else None
        s1_dev_id = int(getattr(s1_eng, "device_id", 0) or 0) if s1_eng is not None else 0
        s1_graph_mode = getattr(s1_eng, "graph_mode", None) or getattr(mm_low, "graph_mode", None) or "auto"
        upscaler_preload_path = None
        if (
            upscale_model
            and upscale_model != "none"
            and (target_h != low_h or target_w != low_w)
            and qfh3up is not None
            and callable(getattr(qfh3up, "resolve_latent_upscale_model_path", None))
            and callable(getattr(qfh3up, "start_bg_upscaler_preload", None))
        ):
            try:
                fp_pre = None
                try:
                    import folder_paths as fp_pre  # noqa: PLC0415
                except Exception:  # noqa: BLE001
                    fp_pre = None
                upscaler_preload_path = qfh3up.resolve_latent_upscale_model_path(upscale_model, fp_pre)
            except Exception:  # noqa: BLE001
                upscaler_preload_path = None

        captured = {}
        up_preload_triggered = [False]

        def _stage1_cb(step, x0, x, _total):
            if int(step) == int(split_step) - 1:
                captured["x_km1"] = _clone_detached_cpu_f32(x)
                captured["x0_km1"] = _clone_detached_cpu_f32(x0)
            if (
                not up_preload_triggered[0]
                and upscaler_preload_path is not None
                and should_trigger_stage1_upscaler_preload(
                    step_idx=int(step),
                    total_steps=int(_total_steps),
                    graph_mode=s1_graph_mode,
                    dev_id=s1_dev_id,
                    qfe_mod=qfe_mod,
                    torch_mod=torch,
                )
            ):
                up_preload_triggered[0] = True
                try:
                    qfh3up.start_bg_upscaler_preload(
                        upscaler_preload_path,
                        video_storage=vid_low,
                        target_h=int(target_h),
                        target_w=int(target_w),
                        parallel_config=parallel_config,
                        keep_patchers=keep_patchers_pre,
                        dev_id=s1_dev_id,
                        qfe_mod=qfe_mod,
                        torch_mod=torch,
                    )
                except Exception:  # noqa: BLE001
                    pass

        noise_low = csample.prepare_noise(samples_low, int(noise_seed))
        try:
            with sampler_ctx:
                with _scoped_stage_refine(mm_low, s1_refine):
                    guider_low.sample(
                        noise_low,
                        samples_low,
                        active_sampler,
                        sigmas_stage1,
                        denoise_mask=None,
                        callback=_stage1_cb,
                        disable_pbar=disable_pbar,
                        seed=int(noise_seed),
                    )

                if up_preload_triggered[0] and qfh3up is not None and callable(getattr(qfh3up, "wait_bg_upscaler_preload", None)):
                    try:
                        qfh3up.wait_bg_upscaler_preload(device_id=s1_dev_id)
                    except Exception:  # noqa: BLE001
                        pass

                if "x_km1" not in captured or "x0_km1" not in captured:
                    raise RuntimeError(
                        f"QuantFuncH3ProgressiveSampler: Stage 1 callback did not capture step {split_step - 1} state"
                    )

                x_km1 = captured["x_km1"]
                x0_km1 = captured["x0_km1"]
                if low_nested:
                    _vid_x_km1, aud_x_km1 = x_km1.unbind()
                    vid_x0_km1, aud_x0_km1 = x0_km1.unbind()
                else:
                    vid_x0_km1 = x0_km1
                    aud_x_km1 = None
                    aud_x0_km1 = None

                # Video coordinate round-trip around upscaler: model-input -> storage -> upscale -> model-input.
                if latent_format is not None and callable(getattr(latent_format, "process_out", None)):
                    vid_x0_storage = latent_format.process_out(vid_x0_km1)
                else:
                    vid_x0_storage = vid_x0_km1
                high_patcher = getattr(guider_high, "model_patcher", None)
                keep_patchers = (high_patcher,) if high_patcher is not None else (model,)
                vid_x0_high_storage, did_neural_upscale = _upscale_video_x0_ex(
                    vid_x0_storage,
                    target_h,
                    target_w,
                    upscale_method=upscale_method,
                    upscale_model=upscale_model,
                    sharpness=sharp,
                    parallel_config=parallel_config,
                    keep_patchers=keep_patchers,
                )
                if latent_format is not None and callable(getattr(latent_format, "process_in", None)):
                    vid_x0_high = latent_format.process_in(vid_x0_high_storage)
                else:
                    vid_x0_high = vid_x0_high_storage

                high_seed = (int(noise_seed) + 1) & 0xFFFFFFFFFFFFFFFF
                vid_noise_high = csample.prepare_noise(vid_hi_tpl.to(dtype=torch.float32), high_seed)

                vid_resume_model_in, aud_resume_storage = compute_progressive_handoff_native(
                    video_x0_high=vid_x0_high,
                    video_noise_high=vid_noise_high,
                    sigma_km1=sigma_km1,
                    sigma_k=sigma_k,
                    noise_scale=noise_scale,
                    audio_scale=audio_scale,
                    audio_x_km1=aud_x_km1,
                    audio_x0_km1=aud_x0_km1,
                    lib=native,
                )

                # Video resume converts back to storage space so Stage 2 process_latent_in cancels cleanly.
                # Audio resume is ALREADY in storage space (divided by audio_scale natively) -- never re-divide!
                if latent_format is not None and callable(getattr(latent_format, "process_out", None)):
                    vid_resume_storage = latent_format.process_out(vid_resume_model_in)
                else:
                    vid_resume_storage = vid_resume_model_in

                vid_resume_storage = vid_resume_storage.to(dtype=vid_hi_tpl.dtype)
                if low_nested and aud_resume_storage is not None:
                    aud_resume_storage = aud_resume_storage.to(dtype=aud_hi_tpl.dtype)
                    stage2_latent = _make_nested((vid_resume_storage, aud_resume_storage))
                else:
                    stage2_latent = vid_resume_storage

                zero_noise = csample.prepare_empty_noise(stage2_latent)
                stage2_x0 = {}

                def _stage2_cb(step, x0, _x, _total):
                    stage2_x0["x0"] = _clone_detached_cpu_f32(x0)

                with _scoped_stage_refine(mm_high, s2_refine), _scoped_stage_sparse_offset(mm_high, split_step):
                    samples_out = guider_high.sample(
                        zero_noise,
                        stage2_latent,
                        active_sampler,
                        sigmas_stage2,
                        denoise_mask=None,
                        callback=_stage2_cb,
                        disable_pbar=disable_pbar,
                        seed=int(noise_seed),
                    )
        except BaseException as exc:
            if up_preload_triggered[0] and qfh3up is not None and callable(getattr(qfh3up, "cancel_bg_upscaler_preload", None)):
                try:
                    qfh3up.cancel_bg_upscaler_preload(device_id=s1_dev_id, wait=True)
                except Exception:  # noqa: BLE001
                    pass
            for mm_obj in (mm_low, mm_high):
                if mm_obj is None:
                    continue
                rec_fn = getattr(mm_obj, "_recover_after_error", None)
                if callable(rec_fn):
                    try:
                        rec_fn(exc)
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    eng_obj = getattr(mm_obj, "_qf", None)
                    end_fn = getattr(eng_obj, "end_session_if_open", None) if eng_obj is not None else None
                    if callable(end_fn):
                        try:
                            end_fn()
                        except Exception:  # noqa: BLE001
                            pass
            raise
        inter_dev = mm.intermediate_device() if callable(getattr(mm, "intermediate_device", None)) else "cpu"
        samples_out = samples_out.to(inter_dev)

        out = latent_high_template.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = samples_out

        if "x0" in stage2_x0:
            x0_last = stage2_x0["x0"]
            if bool(getattr(x0_last, "is_nested", False)):
                vid_x0_last, aud_x0_last = x0_last.unbind()
                vid_x0_out = (
                    latent_format.process_out(vid_x0_last)
                    if latent_format is not None and callable(getattr(latent_format, "process_out", None))
                    else vid_x0_last
                )
                aud_x0_out = aud_x0_last / float(audio_scale) if float(audio_scale) != 1.0 else aud_x0_last
                x0_storage = _make_nested((vid_x0_out, aud_x0_out))
            else:
                x0_storage = (
                    latent_format.process_out(x0_last)
                    if latent_format is not None and callable(getattr(latent_format, "process_out", None))
                    else x0_last
                )
            out_denoised = latent_high_template.copy()
            out_denoised.pop("downscale_ratio_spacial", None)
            out_denoised.pop("downscale_ratio_temporal", None)
            out_denoised["samples"] = x0_storage
        else:
            out_denoised = out

        if did_neural_upscale:
            out["qf_neural_upscaled"] = True
            out_denoised["qf_neural_upscaled"] = True
            _mark_neural_upscaled_storage(samples_out)
            if out_denoised is not out:
                _mark_neural_upscaled_storage(out_denoised["samples"])
        else:
            out.pop("qf_neural_upscaled", None)
            out_denoised.pop("qf_neural_upscaled", None)

        return (out, out_denoised)
