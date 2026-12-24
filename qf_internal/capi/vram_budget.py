"""L0 single-source VRAM budget (MiB) validation for QuantFunc ComfyUI nodes."""

from __future__ import annotations

from typing import Any

# C-API uint64 byte conversion ceiling: floor(UINT64_MAX / 1 MiB) = (1 << 44) - 1.
MAX_VRAM_BUDGET_MB: int = (1 << 44) - 1
# QFClipConfig.vram_budget_mb is ctypes.c_uint32 (unsigned 32-bit MiB ceiling).
MAX_CLIP_VRAM_BUDGET_MB: int = (1 << 32) - 1


def validate_vram_budget_mb(
    vram_budget_mb: Any,
    *,
    max_mb: int = MAX_VRAM_BUDGET_MB,
    prefix: str = "",
) -> int:
    """Validate a non-bool integer VRAM budget in ``[0, max_mb]``."""
    lead = f"{prefix}: " if prefix else ""
    if isinstance(vram_budget_mb, bool) or not isinstance(vram_budget_mb, int):
        raise ValueError(
            f"{lead}vram_budget_mb must be a non-bool integer, got {vram_budget_mb!r}"
        )
    if vram_budget_mb < 0 or vram_budget_mb > max_mb:
        raise ValueError(
            f"{lead}vram_budget_mb must be in [0, {max_mb}], got {vram_budget_mb!r}"
        )
    return int(vram_budget_mb)
