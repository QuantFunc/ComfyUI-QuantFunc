"""Sol settings and legacy migration. Stdlib only; no engine/Comfy imports."""
from dataclasses import dataclass
import math
from typing import Optional

_PROFILES = ("off", "balanced", "quality", "fast")
_SINK_MODES = ("off", "exact_kv", "exact_kv_and_rows")


def _number(value, default, name):
    value = default if value is None else value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Sol {name} must be a finite number")
    return float(value)


def _boolean(value, default, name):
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"Sol {name} must be boolean")
    return value


@dataclass(frozen=True)
class Options:
    profile: str = "off"
    window_enabled: bool = True
    start_percent: float = 0.2
    end_percent: float = 0.9
    min_tokens: int = 0
    sink_conditioning: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.profile != "off"

    def native(self, sampling=None):
        if not self.enabled:
            return None
        window = None
        if self.window_enabled and not (self.start_percent == 0.0 and self.end_percent == 1.0):
            if sampling is None or not callable(getattr(sampling, "percent_to_sigma", None)):
                raise ValueError("Sol sampling window requires the model's percent_to_sigma mapping")
            start = float(sampling.percent_to_sigma(self.start_percent))
            end = float(sampling.percent_to_sigma(self.end_percent))
            if not math.isfinite(start) or not math.isfinite(end) or start < end:
                raise ValueError("Sol model sampling returned invalid sigma window bounds")
            window = {"sigma_start": start, "sigma_end": end}
        out = {
            "enabled": True,
            "profile": self.profile,
            "window": window,
            "min_tokens": self.min_tokens,
        }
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
    return start, end, int(tokens)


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
        start, end, tokens = _validate_window_and_limits(
            sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning, 0)
        return Options(
            profile=profile,
            window_enabled=not (start == 0.0 and end == 1.0),
            start_percent=start,
            end_percent=end,
            min_tokens=tokens,
            sink_conditioning=sol_sink_conditioning,
        )
    if sol_version == 3:
        if any(v is not None for v in (sol_tau, sol_enabled, sol_window_enabled)):
            raise ValueError("Sol version 3 options require sparse_attn")
        start, end, tokens = _validate_window_and_limits(
            sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning, 0)
        return Options(
            profile="off",
            window_enabled=not (start == 0.0 and end == 1.0),
            start_percent=start,
            end_percent=end,
            min_tokens=tokens,
            sink_conditioning=sol_sink_conditioning,
        )
    if sol_version == 2:
        tau = _number(sol_tau, 1.3, "tau")
        if not -4.0 <= tau <= 4.0:
            raise ValueError("Sol tau must be between -4 and 4")
        sink = "exact_kv_and_rows" if sol_sink_conditioning is None else sol_sink_conditioning
        start, end, tokens = _validate_window_and_limits(
            sol_start_percent, sol_end_percent, sol_min_tokens, sink, 12288)
        enabled = _boolean(sol_enabled, False, "enabled")
        return Options(
            profile="balanced" if enabled else "off",
            window_enabled=_boolean(sol_window_enabled, True, "window enabled"),
            start_percent=start,
            end_percent=end,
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
        window_enabled=False,
        start_percent=0.0,
        end_percent=1.0,
        min_tokens=0,
        sink_conditioning="off",
    )
