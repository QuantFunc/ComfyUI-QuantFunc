"""Sol settings and legacy migration. Stdlib only; no engine/Comfy imports."""
from dataclasses import dataclass
import math
import struct
from typing import Optional

_PROFILES = ("off", "balanced", "quality", "fast")
_SINK_MODES = ("off", "exact_kv", "exact_kv_and_rows")
_SHORT_SCHEDULE_MAX_STEPS = 6
_MIN_SPARSE_STEPS_BEFORE_TAIL = 4


def _number(value, default, name):
    value = default if value is None else value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Sol {name} must be a finite number")
    return float(value)


def _f32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(value)))[0])


def _require_non_neg_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Sol {name} must be a non-negative integer")
    return int(value)


def compute_effective_dense_steps(first_steps_dense=0, first_steps_dense_frac=0.0, total_steps=0):
    """Compute effective dense leading steps with FP32-rounded fraction ceiling."""
    fsd = 0 if first_steps_dense is None else _require_non_neg_int(first_steps_dense, "first_steps_dense")
    if first_steps_dense_frac is None:
        fsf = 0.0
    else:
        fsf = _number(first_steps_dense_frac, 0.0, "first_steps_dense_frac")
        if fsf < 0.0 or fsf > 1.0:
            raise ValueError("Sol first_steps_dense_frac must be in [0, 1]")
    ts = 0 if total_steps is None else _require_non_neg_int(total_steps, "total_steps")
    if fsd > 0:
        return fsd
    if fsf > 0.0 and ts > 0:
        return int(math.ceil(_f32(fsf) * float(ts)))
    return 0


def split_stage_dense_steps(first_steps_dense=0, first_steps_dense_frac=0.0, total_steps=0, split_step=0):
    """Split global dense prefix steps across Stage-1 and Stage-2 using exact engine FP32 rounding."""
    split = _require_non_neg_int(split_step, "split_step")
    eff = compute_effective_dense_steps(first_steps_dense, first_steps_dense_frac, total_steps)
    return min(eff, split), max(0, eff - split)


def _boolean(value, default, name):
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"Sol {name} must be boolean")
    return value


@dataclass(frozen=True)
class Options:
    profile: str = "off"
    min_tokens: int = 0
    sink_conditioning: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.profile != "off"

    def native(self, sampling=None, *, total_steps=None, step_offset=0):
        if total_steps is not None and (isinstance(total_steps, bool) or not isinstance(total_steps, int)):
            raise ValueError("Sol total_steps must be an integer")
        offset = _require_non_neg_int(step_offset, "step_offset")
        if not self.enabled:
            return None
        steps = total_steps if (total_steps is not None and total_steps > 0) else None
        global_first_dense = compute_effective_dense_steps(1, 0.0, steps or 0)
        first_steps_dense = max(0, global_first_dense - offset)
        last_steps_dense = 0 if self.profile == "fast" else 1
        if steps is not None and last_steps_dense > 0:
            if steps in (3, 4, 5):
                avail = max(0, steps - first_steps_dense - 1)
            else:
                avail = max(0, steps - first_steps_dense - _MIN_SPARSE_STEPS_BEFORE_TAIL)
            last_steps_dense = min(last_steps_dense, avail)
        out = {
            "enabled": True,
            "profile": self.profile,
            "first_steps_dense": first_steps_dense,
            "last_steps_dense": last_steps_dense,
            "window": None,
            "min_tokens": self.min_tokens,
        }
        if first_steps_dense == 0:
            out["first_steps_dense_frac"] = 0.0
        if self.profile == "fast" and offset > 0 and first_steps_dense == 0:
            out["first_layers_dense"] = 0
        if steps is not None and steps <= _SHORT_SCHEDULE_MAX_STEPS:
            out["plan_interval"] = 1
            out["budget_edge_steps"] = 0
        if self.sink_conditioning is not None:
            out["sink_conditioning"] = self.sink_conditioning
        return out


def _validate_window_and_limits(start_percent, end_percent, min_tokens, sink_conditioning, default_min_tokens):
    start = _number(start_percent, 0.2, "start percent")
    end = _number(end_percent, 0.9, "end percent")
    if not 0.0 <= start <= end <= 1.0:
        raise ValueError("Sol percentages must satisfy 0 <= start <= end <= 1")
    tokens = _number(min_tokens, default_min_tokens, "minimum tokens")
    if not tokens.is_integer() or not 0 <= tokens <= 1 << 20:
        raise ValueError("Sol minimum tokens must be an integer between 0 and 1048576")
    if sink_conditioning is not None and sink_conditioning not in _SINK_MODES:
        raise ValueError("Unknown Sol conditioning sink mode")
    return int(tokens)


def from_loader(*, sparse_attn=None, sol_version=None, sol_tau=None, sol_enabled=None,
                sol_window_enabled=None, sol_start_percent=None, sol_end_percent=None,
                sol_min_tokens=None, sol_sink_conditioning=None):
    if isinstance(sol_version, bool) or sol_version not in (None, 1, 2, 3):
        raise ValueError("Unsupported Sol parameter version")
    if sparse_attn is not None:
        if not isinstance(sparse_attn, str):
            raise ValueError("Sol sparse_attn must be a string")
        profile = sparse_attn.strip().lower()
        if profile not in _PROFILES:
            raise ValueError(f"Unsupported Sol sparse_attn profile {sparse_attn!r}; expected one of {list(_PROFILES)}")
        if sol_tau is not None:
            _number(sol_tau, 0.0, "tau")
        tokens = _validate_window_and_limits(
            sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning, 0)
        return Options(
            profile=profile,
            min_tokens=tokens,
            sink_conditioning=sol_sink_conditioning,
        )
    if sol_version == 3:
        if any(v is not None for v in (sol_tau, sol_enabled, sol_window_enabled)):
            raise ValueError("Sol version 3 options require sparse_attn")
        tokens = _validate_window_and_limits(
            sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning, 0)
        return Options(
            profile="off",
            min_tokens=tokens,
            sink_conditioning=sol_sink_conditioning,
        )
    if sol_version == 2:
        tau = _number(sol_tau, 1.3, "tau")
        if not -4.0 <= tau <= 4.0:
            raise ValueError("Sol tau must be between -4 and 4")
        sink = "exact_kv_and_rows" if sol_sink_conditioning is None else sol_sink_conditioning
        tokens = _validate_window_and_limits(
            sol_start_percent, sol_end_percent, sol_min_tokens, sink, 12288)
        enabled = _boolean(sol_enabled, False, "enabled")
        _boolean(sol_window_enabled, True, "window enabled")
        return Options(
            profile="balanced" if enabled else "off",
            min_tokens=tokens,
            sink_conditioning=sink,
        )
    v2_only = (sol_enabled, sol_window_enabled, sol_start_percent, sol_end_percent,
               sol_min_tokens, sol_sink_conditioning)
    if any(v is not None for v in v2_only):
        raise ValueError("New Sol options require sparse_attn or sol_version=2; legacy sol_tau is a fraction")
    ratio = _number(sol_tau, 1.0, "legacy fraction")
    if ratio == 0.0 or abs(ratio - 1.0) <= 1e-6:
        return Options()
    if not 0.0 < ratio < 1.0:
        raise ValueError("Legacy Sol fraction must be between 0 and 1")
    return Options(
        profile="balanced",
        min_tokens=0,
        sink_conditioning="off",
    )
