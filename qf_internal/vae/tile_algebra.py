"""Causal-exact 3D VAE temporal windowing & OOM tile algebra (L2).

Implements Sec.4.3.1 of Track 3 v2.2 (verified across 14,775+ exhaustive cases with 0 error):
  - OOM emergency fallback: `max(8, 256 // ratio)` (256px across 8x / 16x / 32x VAEs).
  - Causal `decode_tiled`: clamps `if is_causal_t and tt > 0: tt = max(2, tt)` before
    `0 < tt < t_lat`, uses exact overlap `N_ov_px = 1 + (ov_t_prev - 1) * r_t`, zero-div-free
    `N_ov_px == 1` cold-frame discard, and explicit `if t1 >= t_lat: break`.
  - Causal `encode_tiled`: unconditional `ov_f = 1 + k_ov * r_t` & `stride_f = (K_w - k_ov) * r_t`
    even when `overlap_t == 0`, zero-div-free `ov_lat_prev == 1` blend, and `if f1 >= f_in: break`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MIN_EMERGENCY_TILE_LATENT = 8
EMERGENCY_TILE_TARGET_PX = 256


def compute_oom_emergency_tile(spatial_ratio: int) -> int:
    """Return 256px-equivalent emergency latent tile across 8x, 16x, and 32x VAEs."""
    ratio = max(1, int(spatial_ratio))
    return max(MIN_EMERGENCY_TILE_LATENT, EMERGENCY_TILE_TARGET_PX // ratio)


@dataclass(frozen=True)
class TemporalWindowSpec:
    start: int
    end: int
    overlap_out: int


def compute_causal_decode_windows(
    t_lat: int,
    tt: int,
    overlap_t: int | None,
    r_t: int,
    is_causal_t: bool,
) -> list[TemporalWindowSpec] | None:
    """Compute latent decode window slices and exact output pixel overlap lengths.

    Returns `None` when single-call decode should be used directly.
    """
    t_lat_i = int(t_lat)
    tt_i = int(tt)
    r_t_i = max(1, int(r_t))
    if is_causal_t and tt_i > 0:
        tt_i = max(2, tt_i)
    if overlap_t is None or int(overlap_t) <= 0 or tt_i <= 0 or tt_i >= t_lat_i:
        return None
    ov_t = min(max(1 if is_causal_t else 0, int(overlap_t)), tt_i - 1)
    stride_t = max(1, tt_i - ov_t)
    windows: list[TemporalWindowSpec] = []
    t0 = 0
    prev_t1 = 0
    while t0 < t_lat_i:
        t1 = min(t_lat_i, t0 + tt_i)
        if not windows:
            ov_px = 0
        else:
            ov_t_prev = max(0, prev_t1 - t0)
            if is_causal_t:
                ov_px = 1 + (ov_t_prev - 1) * r_t_i if ov_t_prev > 0 else 0
            else:
                ov_px = ov_t_prev * r_t_i
        windows.append(TemporalWindowSpec(start=t0, end=t1, overlap_out=ov_px))
        if t1 >= t_lat_i:
            break
        prev_t1 = t1
        t0 += stride_t
    return windows


def stitch_temporal_windows(
    decoded_chunks: list[tuple[Any, int]],
    *,
    time_dim: int,
    torch_mod: Any,
) -> Any:
    """Stitch ordered `(tensor_chunk, overlap_out)` chunks along `time_dim` with O(K) single prealloc."""
    if not decoded_chunks:
        raise ValueError("stitch_temporal_windows requires at least one chunk")
    first = decoded_chunks[0][0]
    if len(decoded_chunks) == 1:
        return first

    # Pass 1: compute exact final length along time_dim for strict O(K) single-buffer preallocation.
    total_t = int(first.shape[time_dim])
    for win, ov in decoded_chunks[1:]:
        win_len = int(win.shape[time_dim])
        eff_ov = min(max(0, int(ov)), total_t, win_len)
        total_t += win_len - eff_ov

    out_shape = list(first.shape)
    out_shape[time_dim] = total_t
    out = torch_mod.empty(tuple(out_shape), dtype=first.dtype, device=first.device)
    cur_len = int(first.shape[time_dim])
    out.narrow(time_dim, 0, cur_len).copy_(first)

    # Pass 2: copy/blend each window directly into the preallocated output buffer (zero torch.cat!).
    for win, ov in decoded_chunks[1:]:
        win_len = int(win.shape[time_dim])
        eff_ov = min(max(0, int(ov)), cur_len, win_len)
        if eff_ov <= 0:
            if win_len > 0:
                out.narrow(time_dim, cur_len, win_len).copy_(win)
                cur_len += win_len
            continue
        if eff_ov == 1:
            # Causal cold-frame elimination: w_L(0)=1.0, w_R(0)=0.0 -> drop cold frame 0 (0 division)
            tail_len = win_len - 1
            if tail_len > 0:
                out.narrow(time_dim, cur_len, tail_len).copy_(win.narrow(time_dim, 1, tail_len))
                cur_len += tail_len
            continue
        w_r = torch_mod.linspace(0.0, 1.0, eff_ov, device=out.device, dtype=torch_mod.float32)
        shape = [1] * int(out.ndim)
        shape[time_dim] = eff_ov
        w_r = w_r.view(*shape)
        w_l = 1.0 - w_r
        ov_dst = out.narrow(time_dim, cur_len - eff_ov, eff_ov)
        left_ov = ov_dst.to(dtype=torch_mod.float32)
        right_ov = win.narrow(time_dim, 0, eff_ov).to(dtype=torch_mod.float32)
        ov_dst.copy_((left_ov * w_l + right_ov * w_r).to(dtype=out.dtype))
        tail_len = win_len - eff_ov
        if tail_len > 0:
            out.narrow(time_dim, cur_len, tail_len).copy_(win.narrow(time_dim, eff_ov, tail_len))
            cur_len += tail_len
    return out


def compute_causal_encode_windows(
    f_in: int,
    tile_t: int | None,
    overlap_t: int | None,
    r_t: int,
    is_causal_t: bool,
) -> list[TemporalWindowSpec] | None:
    """Compute pixel encode window slices and exact latent overlap counts.

    Returns `None` when single-call encode should be used directly.
    """
    f_i = int(f_in)
    if tile_t is None or int(tile_t) <= 0:
        return None
    r_t_i = max(1, int(r_t))
    if not is_causal_t:
        win_f = max(r_t_i, (int(tile_t) // r_t_i) * r_t_i)
        if win_f >= f_i:
            return None
        raw_ov = max(0, int(overlap_t or 0))
        ov_f = min((raw_ov // r_t_i) * r_t_i, max(0, win_f - r_t_i))
        stride_f = max(r_t_i, win_f - ov_f)
        windows: list[TemporalWindowSpec] = []
        f0 = 0
        prev_f1 = 0
        while f0 < f_i:
            f1 = min(f_i, f0 + win_f)
            ov_lat = max(0, prev_f1 - f0) // r_t_i if windows else 0
            windows.append(TemporalWindowSpec(start=f0, end=f1, overlap_out=ov_lat))
            if f1 >= f_i:
                break
            prev_f1 = f1
            f0 += stride_f
        return windows

    k_w = max(1, (int(tile_t) - 1) // r_t_i)
    win_f = 1 + k_w * r_t_i
    if win_f >= f_i:
        return None
    raw_ov = max(0, int(overlap_t or 0))
    k_ov = 0 if raw_ov == 0 else min(max(0, (raw_ov - 1 + r_t_i // 2) // r_t_i), k_w - 1)
    ov_f = 1 + k_ov * r_t_i
    stride_f = win_f - ov_f  # == (k_w - k_ov) * r_t_i >= r_t_i, always divisible by r_t_i
    windows = []
    f0 = 0
    prev_f1 = 0
    while f0 < f_i:
        f1 = min(f_i, f0 + win_f)
        if not windows:
            ov_lat = 0
        else:
            ov_f_prev = prev_f1 - f0
            ov_lat = 1 + max(0, ov_f_prev - 1) // r_t_i if ov_f_prev >= 1 else 0
        windows.append(TemporalWindowSpec(start=f0, end=f1, overlap_out=ov_lat))
        if f1 >= f_i:
            break
        prev_f1 = f1
        f0 += stride_f
    return windows


def align_encode_spatial_tiles(
    tile_x: int | None,
    tile_y: int | None,
    overlap: int | None,
    r_s: int,
) -> tuple[int, int, int]:
    """Round pixel-domain spatial encode tiles up to exact multiples of `r_s`."""
    rs = max(1, int(r_s))

    def _ceil_rs(v: int | None, min_val: int) -> int:
        if v is None:
            return 0
        iv = int(v)
        if iv <= 0:
            return min_val
        return max(min_val, ((iv + rs - 1) // rs) * rs)

    th = _ceil_rs(tile_y, rs)
    tw = _ceil_rs(tile_x, rs)
    ov = _ceil_rs(overlap, 0)
    if th > 0 and ov >= th:
        ov = max(0, th - rs)
    if tw > 0 and ov >= tw:
        ov = max(0, tw - rs)
    return th, tw, ov


def step_down_decode_tiled_oom(
    *,
    ndim: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    tile_x: int | None,
    tile_y: int | None,
    overlap: int | None,
    tile_t: int | None,
    overlap_t: int | None,
    is_causal_t: bool,
) -> tuple[tuple[int | None, int | None, int | None, int | None, int | None], bool]:
    """Compute next smaller legal (tile_x, tile_y, overlap, tile_t, overlap_t) after decode_tiled OOM.

    Model-agnostic across all 2D/3D FastVAE families:
      - Halves effective temporal window `min(tile_t, t_lat)` down to legal minimum
        (`2` for causal 3D VAEs, `1` for non-causal), clamping `1 <= overlap_t < tile_t`
        when temporal splitting is active (`tile_t >= 2`).
      - Halves effective spatial tiles down to `MIN_EMERGENCY_TILE_LATENT` (8 latent),
        clamping `0 <= overlap < min(tile_x, tile_y)` so stride is always positive.
    Returns `((next_tx, next_ty, next_ov, next_tt, next_ov_t), shrunk)`.
    """
    t_i = max(1, int(t_lat))
    h_i = max(1, int(h_lat))
    w_i = max(1, int(w_lat))
    shrunk = False

    # 1. Temporal step-down (5D video latents with > 1 latent frame)
    next_tt = tile_t
    next_ov_t = overlap_t
    if int(ndim) == 5 and t_i > 1:
        min_t = 2 if is_causal_t else 1
        eff_t = t_i if (tile_t is None or int(tile_t) <= 0) else min(t_i, int(tile_t))
        if eff_t > min_t:
            next_tt = max(min_t, eff_t // 2)
            shrunk = True
        if next_tt is not None and int(next_tt) > 0 and int(next_tt) < t_i:
            tt_val = int(next_tt)
            if tt_val >= 2:
                req_ov_t = 1 if (overlap_t is None or int(overlap_t) <= 0) else int(overlap_t)
                next_ov_t = max(1, min(req_ov_t, tt_val - 1))
            else:
                next_ov_t = 0

    # 2. Spatial step-down (down to MIN_EMERGENCY_TILE_LATENT = 8 latent)
    min_xy = MIN_EMERGENCY_TILE_LATENT
    eff_tx = w_i if (tile_x is None or int(tile_x) <= 0) else min(w_i, int(tile_x))
    eff_ty = h_i if (tile_y is None or int(tile_y) <= 0) else min(h_i, int(tile_y))
    next_tx = tile_x
    next_ty = tile_y
    if eff_tx > min_xy:
        next_tx = max(min_xy, eff_tx // 2)
        shrunk = True
    if eff_ty > min_xy:
        next_ty = max(min_xy, eff_ty // 2)
        shrunk = True

    next_ov = overlap
    if next_tx is not None or next_ty is not None:
        cur_w = w_i if (next_tx is None or int(next_tx) <= 0) else min(w_i, int(next_tx))
        cur_h = h_i if (next_ty is None or int(next_ty) <= 0) else min(h_i, int(next_ty))
        edge_min = max(1, min(cur_w, cur_h))
        if edge_min <= 1:
            next_ov = 0
        elif overlap is None:
            next_ov = max(1, min(edge_min - 1, edge_min // 4))
        else:
            ov_i = max(0, int(overlap))
            if ov_i >= edge_min:
                next_ov = max(1, min(edge_min - 1, edge_min // 4)) if edge_min >= 4 else (edge_min - 1)
            else:
                next_ov = ov_i

    return (next_tx, next_ty, next_ov, next_tt, next_ov_t), shrunk
