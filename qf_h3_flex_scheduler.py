"""MiniMax-H3 Flex sigma scheduler node (pure-Python core, live model_sampling)."""

import math

STEP_CHOICES = ("6", "7", "8", "9", "10")
DEFAULT_FLEX_ANCHORS = "1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0"
DEFAULT_SCHEDULE = "standard"
TWO_STAGE_SHARP_ANCHORS = "1.0, 0.80, 0.60, 0.42, 0.15, 0.03, 0.0"
SCHEDULE_CHOICES = ("standard", "two_stage_sharp")
SCHEDULE_ANCHORS = {
    "standard": DEFAULT_FLEX_ANCHORS,
    "two_stage_sharp": TWO_STAGE_SHARP_ANCHORS,
}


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
    """Pure-Python core returning strictly decreasing float64 sigmas mapped via model_sampling."""
    num_steps = _validate_step_choice(steps)
    sched_key = _validate_schedule_choice(schedule)
    model_sampling = _resolve_model_sampling(model)
    anchors = [float(part.strip()) for part in SCHEDULE_ANCHORS[sched_key].split(",")]
    knots = flex_interp_knots(num_steps, anchors=anchors)
    sigmas = [_sigma_from_q(model_sampling, q) for q in knots]
    if any(not (a > b) for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError("QuantFuncH3FlexScheduler: generated sigmas must be strictly decreasing")
    return sigmas


class QuantFuncH3FlexScheduler:
    """MiniMax-H3 Flex sigma scheduler (6-10 steps) derived from live model_sampling."""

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
                            "Flex denoising steps (6 = official Pika H3 Flex; "
                            "7-10 interpolate the official curve)."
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
                            "Sigma curve preset (standard = single-stage Flex curve; "
                            "two_stage_sharp = sharper Stage 1->2 handoff curve for double-sampling workflows)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get_sigmas"
    CATEGORY = "model/sampling/schedulers"
    DESCRIPTION = (
        "Generates MiniMax-H3 Flex sigma schedules (6-10 steps) "
        "derived dynamically from the model's live model_sampling shift."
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
