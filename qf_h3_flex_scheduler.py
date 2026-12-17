"""MiniMax-H3 Flex sigma scheduler node (pure-Python core + native curved_4step solver, live model_sampling)."""

import ctypes
import math

STEP_CHOICES = ("4", "6", "7", "8", "9", "10")
DEFAULT_FLEX_ANCHORS = "1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0"
DEFAULT_SCHEDULE = "standard"
TWO_STAGE_SHARP_ANCHORS = "1.0, 0.80, 0.60, 0.42, 0.15, 0.03, 0.0"
SIMPLE_ANCHORS = "1.0, 0.0"
SCHEDULE_CHOICES = ("standard", "two_stage_sharp", "curved_4step", "simple")
SCHEDULE_ANCHORS = {
    "standard": DEFAULT_FLEX_ANCHORS,
    "two_stage_sharp": TWO_STAGE_SHARP_ANCHORS,
    "simple": SIMPLE_ANCHORS,
}
_ENHANCE_REQUIRED_SYMBOLS = (
    "qf_enhance_plan_regions",
    "qf_enhance_crop_regions",
    "qf_enhance_stitch_regions",
    "qf_enhance_progressive_step",
)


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
    if __package__:
        try:
            from . import qf_capi as qfc  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfc = None
        try:
            from . import qf_engine as qfe  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfe = None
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
    return qfc, qfe


def _require_enhance_lib(lib=None):
    _, qfe = _import_qf_modules()
    if lib is None:
        if qfe is not None and callable(getattr(qfe, "require_native_enhance_api", None)):
            return qfe.require_native_enhance_api()
        if qfe is not None and callable(getattr(qfe, "load_lib", None)):
            lib = qfe.load_lib()
        else:
            raise RuntimeError(
                "QuantFuncH3FlexScheduler: schedule='curved_4step' requires QuantFunc PC Engine "
                "with native enhancement API (qf_enhance_*); run 'python update.py --engine-only'."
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
                "QuantFuncH3FlexScheduler: schedule='curved_4step' requires an upgraded QuantFunc PC Engine "
                "exposing qf_enhance_* (run 'python update.py --engine-only')."
            )
        return lib
    missing = [name for name in _ENHANCE_REQUIRED_SYMBOLS if not callable(getattr(lib, name, None))]
    if missing:
        raise RuntimeError(
            f"QuantFuncH3FlexScheduler: schedule='curved_4step' requires an upgraded QuantFunc PC Engine "
            f"exposing {', '.join(missing)} (run 'python update.py --engine-only')."
        )
    return lib


def _last_err_text(lib):
    _, qfe = _import_qf_modules()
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


def _as_positive_float(val, label):
    out = _as_scalar_float(val, label)
    if out <= 0.0:
        raise ValueError(f"{label} must be strictly > 0.0, got {out!r}")
    return out


def _solve_native_curved_4step_sigmas(model_sampling, num_steps, lib=None):
    """Solve curved_4step sigmas via native qf_enhance_progressive_step(SOLVE_SIGMAS)."""
    qf_ok = 0
    mode_solve_sigmas = 0
    curve_curved_4step = 1

    raw_shift = getattr(model_sampling, "shift", 1.0)
    shift_video = _as_positive_float(raw_shift, "model_sampling.shift")
    raw_audio_shift = getattr(model_sampling, "audio_shift", None)
    shift_audio = (
        shift_video
        if raw_audio_shift is None
        else _as_positive_float(raw_audio_shift, "model_sampling.audio_shift")
    )

    native = _require_enhance_lib(lib)
    qfc, qfe = _import_qf_modules()
    params_cls = (
        getattr(qfc, "QFEnhanceProgressiveStepParams", None)
        or getattr(qfe, "QFEnhanceProgressiveStepParams", None)
        or _FallbackQFEnhanceProgressiveStepParams
    )

    cap = int(num_steps) + 1
    out_v = (ctypes.c_float * cap)()
    out_a = (ctypes.c_float * cap)()

    params = params_cls()
    ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
    params.struct_size = ctypes.sizeof(params)
    params.mode = mode_solve_sigmas
    params.curve_preset = curve_curved_4step
    params.num_steps = int(num_steps)
    params.shift_video = float(shift_video)
    params.shift_audio = float(shift_audio)
    params.out_video_sigmas = out_v
    params.out_audio_sigmas = out_a
    params.sigmas_capacity = cap
    params.flags = 0
    params.options_json = None

    st = int(native.qf_enhance_progressive_step(ctypes.pointer(params)))
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncH3FlexScheduler: qf_enhance_progressive_step(SOLVE_SIGMAS) failed "
            f"(status {st}): {_last_err_text(native)}"
        )

    return [_as_scalar_float(out_v[i], f"native_sigmas[{i}]") for i in range(cap)]


def _validate_step_choice(steps):
    if not isinstance(steps, str) or steps not in STEP_CHOICES:
        raise ValueError(f"steps must be one of {list(STEP_CHOICES)}, got {steps!r}")
    return int(steps)


def _validate_schedule_choice(schedule):
    if not isinstance(schedule, str) or schedule not in SCHEDULE_CHOICES:
        raise ValueError(f"schedule must be one of {list(SCHEDULE_CHOICES)}, got {schedule!r}")
    return schedule


def flex_interp_knots(steps, anchors=None):
    """Interpolate monotone base knots across normalized anchor knots using exact integer divmod."""
    max_steps = 10000
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > max_steps:
        raise ValueError(f"steps must be an int in [1, {max_steps}], got {steps!r}")
    if anchors is None:
        seq = [float(part.strip()) for part in DEFAULT_FLEX_ANCHORS.split(",")]
    else:
        if not isinstance(anchors, (list, tuple)) or len(anchors) < 2:
            raise ValueError("anchors must be a list or tuple of at least 2 finite numbers")
        seq = []
        for item in anchors:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"anchor entry must be a real number, got {item!r}")
            try:
                val = float(item)
            except OverflowError as exc:
                raise ValueError(f"anchor entry out of float64 range: {item!r}") from exc
            if not math.isfinite(val):
                raise ValueError(f"anchor entry must be finite, got {item!r}")
            seq.append(val)
    m = len(seq) - 1
    out = []
    for i in range(steps + 1):
        idx, rem = divmod(i * m, steps)
        if rem == 0:
            out.append(seq[idx])
        else:
            frac = rem / steps
            out.append((1.0 - frac) * seq[idx] + frac * seq[idx + 1])
    return out


def _resolve_model_sampling(model):
    getter = getattr(model, "get_model_object", None)
    if not callable(getter):
        raise ValueError("model must provide a callable get_model_object('model_sampling') method")
    try:
        model_sampling = getter("model_sampling")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"failed to resolve model_sampling from model: {exc}") from exc
    if model_sampling is None or not callable(getattr(model_sampling, "percent_to_sigma", None)):
        raise ValueError("model_sampling must be non-None and provide a callable percent_to_sigma method")
    return model_sampling


def _as_scalar_float(val, label):
    if isinstance(val, bool) or str(getattr(val, "dtype", "")).endswith("bool"):
        raise ValueError(f"{label} must be a real scalar, got bool {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"{label} must be convertible to a scalar float, got {type(val).__name__}") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{label} must be finite and >= 0.0, got {out!r}")
    if out == 0.0:
        out = 0.0
    return out


def _sigma_from_q(model_sampling, q):
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        try:
            smax = getattr(model_sampling, "sigma_max", None)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"failed to read model_sampling.sigma_max: {exc}") from exc
        if smax is not None:
            return _as_scalar_float(smax, "model_sampling.sigma_max")
        try:
            raw = model_sampling.percent_to_sigma(0.0)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"model_sampling.percent_to_sigma(0.0) failed: {exc}") from exc
        return _as_scalar_float(raw, "model_sampling.percent_to_sigma(0.0)")
    percent = 1.0 - q
    if percent >= 1.0:
        percent = math.nextafter(1.0, 0.0)
    try:
        raw = model_sampling.percent_to_sigma(percent)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"model_sampling.percent_to_sigma({percent!r}) failed: {exc}") from exc
    return _as_scalar_float(raw, "model_sampling.percent_to_sigma")


def compute_sigmas_list(model, steps="6", schedule=DEFAULT_SCHEDULE):
    """Pure-Python/native core returning strictly decreasing float64 sigmas mapped via model_sampling."""
    num_steps = _validate_step_choice(steps)
    sched_key = _validate_schedule_choice(schedule)
    model_sampling = _resolve_model_sampling(model)
    if sched_key == "curved_4step":
        sigmas = _solve_native_curved_4step_sigmas(model_sampling, num_steps)
    else:
        anchors = [float(part.strip()) for part in SCHEDULE_ANCHORS[sched_key].split(",")]
        knots = flex_interp_knots(num_steps, anchors=anchors)
        sigmas = [_sigma_from_q(model_sampling, q) for q in knots]
    if any(not (a > b) for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError("QuantFuncH3FlexScheduler: generated sigmas must be strictly decreasing")
    return sigmas


class QuantFuncH3FlexScheduler:
    """MiniMax-H3 Flex sigma scheduler (4 and 6-10 steps) derived from live model_sampling."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "steps": (
                    list(STEP_CHOICES),
                    {
                        "default": "6",
                        "tooltip": (
                            "Denoising steps (6 = recommended default 6-step low-noise schedule; "
                            "7-10 interpolate the curve; 4 available for custom low-step schedules)."
                        ),
                    },
                ),
            },
            "optional": {
                "schedule": (
                    list(SCHEDULE_CHOICES),
                    {
                        "default": DEFAULT_SCHEDULE,
                        "tooltip": (
                            "Sigma curve preset (standard = recommended default 6-step low-noise audio/video Flex curve; "
                            "two_stage_sharp = sharper Stage 1->2 handoff curve for double-sampling workflows; "
                            "curved_4step = native low-tail curve solver supporting arbitrary step counts; "
                            "simple = uniform q-grid matching BasicScheduler(simple) / LightX2V 4-step, safe with res_multistep)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get_sigmas"
    CATEGORY = "model/sampling/schedulers"
    DESCRIPTION = (
        "Generates MiniMax-H3 sigma schedules (default 6-step low-noise audio/video curve; "
        "supports 4 and 6-10 steps) derived dynamically from the model's live model_sampling shift."
    )

    def get_sigmas(self, model, steps="6", schedule=DEFAULT_SCHEDULE):
        import torch

        sigmas = compute_sigmas_list(model, steps=steps, schedule=schedule)
        out = torch.tensor(sigmas, dtype=torch.float32, device="cpu")
        if out.numel() >= 2 and not (bool(torch.all(torch.isfinite(out))) and bool(torch.all(out[:-1] > out[1:]))):
            raise ValueError(
                "QuantFuncH3FlexScheduler: generated float32 sigmas must be finite and strictly decreasing"
            )
        return (out,)
