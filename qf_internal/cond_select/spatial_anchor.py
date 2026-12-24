"""Origin-aligned 0::4/0::8 spatial anchors, pixel-aware small-ref exemption, multi-ref quota, and dual-track schedule (L1).

Implements Sec.4.4 of Track 3 v2.2:
  - `SMALL_REF_EXEMPT_TOKENS = 64`, `SMALL_REF_EXEMPT_MAX_PIXELS = 65536` (256x256):
    a 512x512 reference on a 16x/32x VAE is NEVER exempted!
  - Origin-aligned `0::4` spatial anchor grid (`>= 6.25%` for all H, W >= 1),
    applied only to keyframes `0::8` on video (`t_tok > 1`).
  - `MULTI_REF_MIN_SURVIVAL_FLOOR = 0.35` fair per-reference survival floor when `len(refs) >= 2`.
  - Dual-track schedule locking `has_exact_prefix_cache=True` (`Qwen-Image-2.1`) to `("static", 0)`.
"""
from __future__ import annotations

import math
from typing import Any

SMALL_REF_EXEMPT_TOKENS = 64
SMALL_REF_EXEMPT_MAX_PIXELS = 65536
MULTI_REF_MIN_SURVIVAL_FLOOR = 0.35
SPATIAL_ANCHOR_STRIDE = 4
VIDEO_ANCHOR_KEYFRAME_STRIDE = 8
IMAGE_EDIT_TAIL_MIN_STEPS = 4
VIDEO_TAIL_TWO_MIN_STEPS = 8
VIDEO_TAIL_ONE_MIN_STEPS = 4
TERMINAL_LAST_SIGMA_EPS = 1e-4


def is_small_ref_exempt(
    orig_grid: tuple[int, int, int],
    px_hw: tuple[int, int] | None = None,
) -> bool:
    """Pixel-aware small-ref exemption for auto_bind (never exempts 512x512 on 16x/32x VAEs)."""
    t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
    orig_tokens = t_tok * h_tok * w_tok
    if orig_tokens <= SMALL_REF_EXEMPT_TOKENS:
        return True
    if t_tok == 1 and px_hw is not None:
        px_h, px_w = int(px_hw[0]), int(px_hw[1])
        if px_h > 0 and px_w > 0 and (px_h * px_w) <= SMALL_REF_EXEMPT_MAX_PIXELS:
            return True
    return False


def apply_spatial_anchor_lattice(keep_mask: Any) -> Any:
    """OR origin-aligned `0::4` spatial anchors (`>= 6.25%` on all H,W >= 1; keyframe `0::8` on video)."""
    import torch  # noqa: PLC0415

    if not torch.is_tensor(keep_mask) or int(keep_mask.ndim) != 3:
        return keep_mask
    t_tok, h_tok, w_tok = (int(d) for d in keep_mask.shape)
    if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
        return keep_mask
    out = keep_mask.clone()
    anchor_2d = torch.zeros((h_tok, w_tok), dtype=torch.bool, device=out.device)
    anchor_2d[0::SPATIAL_ANCHOR_STRIDE, 0::SPATIAL_ANCHOR_STRIDE] = True
    if t_tok == 1:
        out[0] |= anchor_2d
    else:
        out[0::VIDEO_ANCHOR_KEYFRAME_STRIDE] |= anchor_2d.unsqueeze(0)
    return out


def enforce_multi_ref_min_keep_quota(
    keep_mask: Any,
    token_scores: Any | None = None,
    *,
    num_refs: int,
) -> Any:
    """Enforce >= 35% per-ref survival floor when `num_refs >= 2`."""
    import torch  # noqa: PLC0415

    if int(num_refs) < 2 or not torch.is_tensor(keep_mask):
        return keep_mask
    orig_tokens = int(keep_mask.numel())
    if orig_tokens <= 0:
        return keep_mask
    floor = min(orig_tokens, int(math.ceil(MULTI_REF_MIN_SURVIVAL_FLOOR * orig_tokens)))
    kept = int(keep_mask.sum().item())
    if kept >= floor:
        return keep_mask
    need = floor - kept
    out_flat = keep_mask.clone().reshape(-1)
    dropped_idx = (~out_flat).nonzero(as_tuple=False).reshape(-1)
    if int(dropped_idx.numel()) == 0:
        return keep_mask
    if token_scores is not None and torch.is_tensor(token_scores) and int(token_scores.numel()) == orig_tokens:
        scores_flat = token_scores.detach().reshape(-1).to(device=out_flat.device, dtype=torch.float32)
        dropped_scores = scores_flat[dropped_idx]
        order = torch.argsort(dropped_scores, descending=True, stable=True)
        pick = dropped_idx[order[:need]]
    else:
        pick = dropped_idx[:need]
    out_flat[pick] = True
    return out_flat.reshape(keep_mask.shape)


def resolve_loader_cond_select_schedule(
    num_steps: int | None,
    last_sigma: float | None = None,
    *,
    is_video_model: bool = False,
    has_exact_prefix_cache: bool = False,
) -> tuple[str, int]:
    """Dual-track schedule policy locking Qwen-Image-2.1 Exact Prefix Cache to ('static', 0)."""
    if has_exact_prefix_cache:
        return ("static", 0)
    is_terminal = last_sigma is None or float(last_sigma) <= TERMINAL_LAST_SIGMA_EPS
    steps = int(num_steps) if (isinstance(num_steps, int) and not isinstance(num_steps, bool)) else 0
    if not is_terminal or steps <= 0:
        return ("static", 0)
    if is_video_model:
        if steps >= VIDEO_TAIL_TWO_MIN_STEPS:
            return ("prefix_sparse_tail_full", 2)
        if steps >= VIDEO_TAIL_ONE_MIN_STEPS:
            return ("prefix_sparse_tail_full", 1)
        return ("static", 0)
    if steps >= IMAGE_EDIT_TAIL_MIN_STEPS:
        return ("prefix_sparse_tail_full", 1)
    return ("static", 0)
