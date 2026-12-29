"""L2 VSR common submodule `tile_stream_planner`."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from ..capi import abi_helpers as _cabi
import math
from typing import Any, NamedTuple

from .. import _facade as _qf_fac_vsr
_qf_capi = _qf_fac_vsr.import_root_module("qf_capi", __name__)
from ..runtime_policy import _engine_facade as _qfe
from ..introspection import safetensors_header as _qfh
_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)
try:
    import folder_paths as _default_folder_paths
except Exception:  # noqa: BLE001
    _default_folder_paths = None

from . import capi_abi as _vabi

# ── Frame Padding, Spatial Tile Planning & Streaming F_chunk=1 ColorFix ───────


def seedvr2_padded_frame_count(num_frames: int, manifest: Mapping[str, Any] | None = None) -> int:
    """Compute SeedVR2 padded frame count: 1 -> 1; F>=2 -> 4n+1 >= min_video_frames."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    cfg = (manifest or {}).get("vsr_config") or _vabi.load_vsr_manifest("seedvr2")["vsr_config"]
    base_f = int(cfg["base_frames"])
    stride = int(cfg["frame_stride"])
    min_vid = int(cfg["min_video_frames"])
    if num_frames == base_f:
        return base_f
    eff = max(num_frames, min_vid)
    rem = (eff - base_f) % stride
    return eff if rem == 0 else eff + (stride - rem)


def relayvsr_keyframes(num_frames: int, manifest: Mapping[str, Any] | None = None) -> list[int]:
    """Compute RelayVSR sparse keyframe indices ``list(range(0, F-1, stride)) + [F-1]``."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    if num_frames == 1:
        return [0]
    cfg = (manifest or {}).get("vsr_config") or _vabi.load_vsr_manifest("relayvsr")["vsr_config"]
    stride = int(cfg["keyframe_stride"])
    return list(range(0, num_frames - 1, stride)) + [num_frames - 1]


def flashvsr_frame_plan(num_frames: int, manifest: Mapping[str, Any] | None = None) -> tuple[int, int]:
    """Return ``(padded_count, effective_frames)`` for FlashVSR (minimum 21 -> 25 frames)."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    cfg = (manifest or {}).get("vsr_config") or _vabi.load_vsr_manifest("flashvsr")["vsr_config"]
    min_padded = int(cfg["min_padded_frames"])
    stride = int(cfg["frame_stride"])
    pad_off = int(cfg["padded_offset"])
    eff_off = int(cfg["effective_offset"])
    if num_frames < min_padded:
        padded_count = min_padded
    else:
        padded_count = ((num_frames - pad_off + stride - 1) // stride) * stride + pad_off
    target_eff = padded_count + (stride // 2)
    rem = (target_eff - eff_off) % stride
    effective_frames = target_eff if rem == 0 else target_eff + (stride - rem)
    min_eff = int(cfg["min_effective_frames"])
    effective_frames = max(effective_frames, min_eff)
    return int(padded_count), int(effective_frames)


def plan_temporal_windows(
    total_frames: int,
    window_frames: int,
    window_overlap: int,
    *,
    min_window_frames: int,
    max_window_frames: int,
    window_stride: int,
    max_overlap: int | None = None,
    overlap_stride: int = 1,
    family_label: str = "VSR",
) -> list[dict[str, int]]:
    """Single-source temporal sliding-window planner with actual-overlap skip_leading=1 rule."""
    lim = _vabi.vsr_limits()
    if (
        isinstance(total_frames, bool)
        or not isinstance(total_frames, int)
        or total_frames < 1
        or total_frames > lim.max_frames
    ):
        raise ValueError(f"total_frames must be in [1, {lim.max_frames}], got {total_frames!r}")
    if (
        isinstance(window_frames, bool)
        or not isinstance(window_frames, int)
        or window_frames < min_window_frames
        or window_frames > max_window_frames
        or (window_frames - 1) % window_stride != 0
    ):
        raise ValueError(
            f"{family_label} window_frames must satisfy {window_stride}k+1 in "
            f"[{min_window_frames}, {max_window_frames}], got {window_frames!r}"
        )
    if isinstance(window_overlap, bool) or not isinstance(window_overlap, int):
        raise ValueError(f"{family_label} window_overlap must be an integer, got {window_overlap!r}")
    if max_overlap is None:
        if window_overlap < 0 or window_overlap >= window_frames:
            raise ValueError(
                f"{family_label} window_overlap must satisfy 0 <= window_overlap < {window_frames}, "
                f"got {window_overlap!r}"
            )
    else:
        eff_max_overlap = int(max_overlap)
        if window_overlap < 0 or window_overlap > eff_max_overlap or window_overlap >= window_frames:
            raise ValueError(
                f"{family_label} window_overlap must satisfy 0 <= window_overlap <= {eff_max_overlap} "
                f"and < {window_frames}, got {window_overlap!r}"
            )
    if overlap_stride > 1 and (window_overlap % overlap_stride != 0):
        raise ValueError(
            f"{family_label} window_overlap must be divisible by {overlap_stride}, got {window_overlap!r}"
        )

    if total_frames <= window_frames:
        return [{"start": 0, "count": int(total_frames), "overlap_prev": 0, "skip_leading": 0}]

    eff_step = max(1, window_frames - window_overlap)
    starts = list(range(0, max(1, total_frames - window_frames + 1), eff_step))
    tail = total_frames - window_frames
    if starts[-1] != tail:
        starts.append(tail)

    windows: list[dict[str, int]] = []
    for idx, pos in enumerate(starts):
        prev_end = (windows[-1]["start"] + windows[-1]["count"]) if idx > 0 else 0
        overlap_prev = max(0, prev_end - pos) if idx > 0 else 0
        skip_leading = 1 if (idx > 0 and overlap_prev >= (1 + 1)) else 0
        windows.append(
            {
                "start": int(pos),
                "count": int(window_frames),
                "overlap_prev": int(overlap_prev),
                "skip_leading": int(skip_leading),
            }
        )
    return windows


def make_axis_blend_weights_1d(
    length: int,
    ov_start: int,
    ov_end: int,
    *,
    blend_curve: str = "linear",
    min_weight: float = 1e-6,
    device: Any,
    dtype: Any = None,
    torch_mod: Any,
) -> Any:
    """Build 1D spatial feather weights (``linear`` default or half-pixel ``raised_cosine``)."""
    if blend_curve not in ("linear", "raised_cosine"):
        raise ValueError(f"Unsupported blend_curve {blend_curve!r}; expected 'linear' or 'raised_cosine'")
    eff_dtype = dtype if dtype is not None else torch_mod.float32
    w = torch_mod.ones(length, device=device, dtype=eff_dtype)
    if blend_curve == "linear":
        if ov_start > 0:
            n = min(ov_start, length)
            ramp = torch_mod.arange(1, n + 1, device=device, dtype=eff_dtype) / float(n + 1)
            w[:n] = torch_mod.minimum(w[:n], ramp)
        if ov_end > 0:
            n = min(ov_end, length)
            ramp = torch_mod.arange(n, 0, -1, device=device, dtype=eff_dtype) / float(n + 1)
            w[length - n :] = torch_mod.minimum(w[length - n :], ramp)
        return w
    # RaisedCosine (half-pixel Hann): keep tensors on the left of arithmetic ops and avoid
    # torch.minimum so minimal tensor shims blend cleanly without extra operator hooks.
    n_s = 0
    if ov_start > 0:
        n_s = min(ov_start, length)
        t_s = (torch_mod.arange(n_s, device=device, dtype=eff_dtype) + 0.5) / float(n_s)
        w[:n_s] = ((1.0 - torch_mod.cos(t_s * math.pi)) * 0.5).clamp(min=min_weight)
    if ov_end > 0:
        n_e = min(ov_end, length)
        t_e = (torch_mod.arange(n_e, device=device, dtype=eff_dtype) + 0.5) / float(n_e)
        ramp_e = ((1.0 - torch_mod.cos((1.0 - t_e) * math.pi)) * 0.5).clamp(min=min_weight)
        if n_s + n_e > length:
            cur = w[length - n_e :]
            diff = cur - ramp_e
            w[length - n_e :] = (cur + ramp_e - diff.abs()) * 0.5
        else:
            w[length - n_e :] = ramp_e
    return w


def _apply_actual_overlap_feathers(rects: list[dict[str, int]]) -> list[dict[str, int]]:
    """Recompute per-side feather widths from actual adjacent overlapping tile coordinates."""
    for r in rects:
        oy0, oy1 = int(r["out_y0"]), int(r["out_y1"])
        ox0, ox1 = int(r["out_x0"]), int(r["out_x1"])
        tw = max(0, ox1 - ox0)
        th = max(0, oy1 - oy0)
        fl = max(
            (int(o["out_x1"]) - ox0 for o in rects if o is not r and int(o["out_x0"]) < ox0 < int(o["out_x1"]) and int(o["out_y0"]) < oy1 and oy0 < int(o["out_y1"])),
            default=0,
        )
        fr = max(
            (ox1 - int(o["out_x0"]) for o in rects if o is not r and ox0 < int(o["out_x0"]) < ox1 and int(o["out_y0"]) < oy1 and oy0 < int(o["out_y1"])),
            default=0,
        )
        ft = max(
            (int(o["out_y1"]) - oy0 for o in rects if o is not r and int(o["out_y0"]) < oy0 < int(o["out_y1"]) and int(o["out_x0"]) < ox1 and ox0 < int(o["out_x1"])),
            default=0,
        )
        fb = max(
            (oy1 - int(o["out_y0"]) for o in rects if o is not r and oy0 < int(o["out_y0"]) < oy1 and int(o["out_x0"]) < ox1 and ox0 < int(o["out_x1"])),
            default=0,
        )
        r["feather_left"] = min(tw, max(0, fl))
        r["feather_right"] = min(tw, max(0, fr))
        r["feather_top"] = min(th, max(0, ft))
        r["feather_bottom"] = min(th, max(0, fb))
    return rects


def plan_vsr_tiles(
    full_height: int,
    full_width: int,
    *,
    num_frames: int = 1,
    scale_factor: int = 1,
    align_multiple: int = 16,
    tile_h: int = 0,
    tile_w: int = 0,
    overlap_h: int = 0,
    overlap_w: int = 0,
    vram_budget_bytes: int = 0,
    bytes_per_out_px: int = 96,
    lib: Any = None,
    api_key_override: str | None = None,
    actual_overlap_feather: bool = False,
) -> tuple[int, int, list[dict[str, int]]]:
    """Plan deterministic spatial tiles via native ``qf_upscale_plan_tiles`` (#82) or pure fallback."""
    lim = _vabi.vsr_limits()
    if (
        full_height < lim.min_resolution
        or full_height > lim.max_resolution
        or full_width < lim.min_resolution
        or full_width > lim.max_resolution
    ):
        raise ValueError(
            f"Resolution {full_width}x{full_height} out of bounds [{lim.min_resolution}, {lim.max_resolution}]"
        )
    if num_frames < 1 or num_frames > lim.max_frames:
        raise ValueError(f"num_frames={num_frames} out of bounds [1, {lim.max_frames}]")

    if lib is not None and _vabi.has_vsr_capi(lib):
        p = lib.qf_default_upscale_tile_plan_params()
        p.struct_size = _cabi.sizeof(_vabi.QFUpscaleTilePlanParams)
        p.full_height = int(full_height)
        p.full_width = int(full_width)
        p.num_frames = int(num_frames)
        p.scale_factor = int(scale_factor)
        p.target_full_height = 0
        p.target_full_width = 0
        p.align_multiple = int(align_multiple)
        p.tile_h = int(tile_h)
        p.tile_w = int(tile_w)
        eff_ov_h = int(overlap_h)
        eff_ov_w = int(overlap_w)
        if tile_h == 0 or tile_w == 0:
            est_out_h = int(full_height) * int(scale_factor)
            est_out_w = int(full_width) * int(scale_factor)
            if vram_budget_bytes > 0 and bytes_per_out_px > 0:
                est_side = max(
                    align_multiple,
                    (
                        int(
                            math.isqrt(
                                max(
                                    align_multiple * align_multiple,
                                    vram_budget_bytes // max(1, bytes_per_out_px * num_frames),
                                )
                            )
                        )
                        // align_multiple
                    )
                    * align_multiple,
                )
            else:
                est_side = max(est_out_h, est_out_w)
            if tile_h == 0:
                eff_ov_h = min(eff_ov_h, min(est_out_h, est_side) // 2)
            if tile_w == 0:
                eff_ov_w = min(eff_ov_w, min(est_out_w, est_side) // 2)
        p.overlap_h = eff_ov_h
        p.overlap_w = eff_ov_w
        p.vram_budget_bytes = int(vram_budget_bytes)
        p.bytes_per_out_px = int(bytes_per_out_px)
        p.rank = 0
        p.world_size = 1
        p.flags = 0
        num_out = _cabi.c_int32(0)
        eff_h = _cabi.c_int32(0)
        eff_w = _cabi.c_int32(0)
        p.out_tiles = None
        p.out_tiles_cap = 0
        p.out_num_tiles = _cabi.pointer(num_out)
        p.out_eff_tile_h = _cabi.pointer(eff_h)
        p.out_eff_tile_w = _cabi.pointer(eff_w)
        _qfe._sync_native_auth_config(lib, api_key_override=_vabi._resolve_explicit_api_key(api_key_override))  # noqa: SLF001
        st = int(lib.qf_upscale_plan_tiles(_cabi.byref(p)))
        if st != _qf_capi.QF_OK:
            raise RuntimeError(_vabi._format_capi_error(lib, "qf_upscale_plan_tiles query", st))
        count = int(num_out.value)
        if count <= 0 or count > lim.max_planned_tiles:
            raise ValueError(f"Planned tile count {count} outside [1, {lim.max_planned_tiles}]")
        buf = (_vabi.QFUpscaleTileRect * count)()
        p.out_tiles = buf
        p.out_tiles_cap = count
        st2 = int(lib.qf_upscale_plan_tiles(_cabi.byref(p)))
        if st2 != _qf_capi.QF_OK:
            raise RuntimeError(_vabi._format_capi_error(lib, "qf_upscale_plan_tiles fill", st2))
        rects = [
            {
                "in_x0": int(buf[i].in_x0),
                "in_y0": int(buf[i].in_y0),
                "in_x1": int(buf[i].in_x1),
                "in_y1": int(buf[i].in_y1),
                "pad_right": int(buf[i].pad_right),
                "pad_bottom": int(buf[i].pad_bottom),
                "out_x0": int(buf[i].out_x0),
                "out_y0": int(buf[i].out_y0),
                "out_x1": int(buf[i].out_x1),
                "out_y1": int(buf[i].out_y1),
                "feather_left": int(buf[i].feather_left),
                "feather_top": int(buf[i].feather_top),
                "feather_right": int(buf[i].feather_right),
                "feather_bottom": int(buf[i].feather_bottom),
                "tile_index": int(buf[i].tile_index),
            }
            for i in range(count)
        ]
        if actual_overlap_feather:
            _apply_actual_overlap_feathers(rects)
        return int(eff_h.value), int(eff_w.value), rects

    # Pure-Python deterministic fallback matching SpatialTiler invariants
    out_h = full_height * scale_factor
    out_w = full_width * scale_factor
    eff_th = tile_h if tile_h > 0 else min(out_h, max(align_multiple, ((out_h + align_multiple - 1) // align_multiple) * align_multiple))
    eff_tw = tile_w if tile_w > 0 else min(out_w, max(align_multiple, ((out_w + align_multiple - 1) // align_multiple) * align_multiple))
    if vram_budget_bytes > 0 and (tile_h == 0 or tile_w == 0) and bytes_per_out_px > 0:
        max_px = max(align_multiple * align_multiple, vram_budget_bytes // max(1, bytes_per_out_px * num_frames))
        side = int(math.isqrt(max_px))
        snapped = max(align_multiple, (side // align_multiple) * align_multiple)
        if tile_h == 0:
            eff_th = min(eff_th, snapped)
        if tile_w == 0:
            eff_tw = min(eff_tw, snapped)
    eff_ov_h = min(overlap_h, eff_th // 2) if tile_h == 0 else overlap_h
    eff_ov_w = min(overlap_w, eff_tw // 2) if tile_w == 0 else overlap_w
    if eff_ov_h > eff_th // 2 or eff_ov_w > eff_tw // 2:
        raise ValueError("tile overlap exceeds half effective tile dimension")

    def _axis(total: int, win: int, ov: int) -> list[tuple[int, int]]:
        if total <= win:
            return [(0, total)]
        step = max(1, win - ov)
        starts = list(range(0, max(1, total - win + 1), step))
        if starts[-1] + win < total:
            starts.append(total - win)
        return [(s, min(total, s + win)) for s in starts]

    ys = _axis(out_h, eff_th, eff_ov_h)
    xs = _axis(out_w, eff_tw, eff_ov_w)
    if len(ys) * len(xs) > lim.max_planned_tiles:
        raise ValueError(f"Planned tiles exceed {lim.max_planned_tiles}")

    rects: list[dict[str, int]] = []
    idx = 0
    for yi, (oy0, oy1) in enumerate(ys):
        for xi, (ox0, ox1) in enumerate(xs):
            iy0 = oy0 // scale_factor
            ix0 = ox0 // scale_factor
            iy1 = min(full_height, (oy1 + scale_factor - 1) // scale_factor)
            ix1 = min(full_width, (ox1 + scale_factor - 1) // scale_factor)
            ov_left = max(0, xs[xi - 1][1] - ox0) if xi > 0 else 0
            ov_top = max(0, ys[yi - 1][1] - oy0) if yi > 0 else 0
            ov_right = max(0, ox1 - xs[xi + 1][0]) if xi + 1 < len(xs) else 0
            ov_bot = max(0, oy1 - ys[yi + 1][0]) if yi + 1 < len(ys) else 0
            rects.append(
                {
                    "in_x0": ix0,
                    "in_y0": iy0,
                    "in_x1": ix1,
                    "in_y1": iy1,
                    "pad_right": (-(ix1 - ix0)) % align_multiple,
                    "pad_bottom": (-(iy1 - iy0)) % align_multiple,
                    "out_x0": ox0,
                    "out_y0": oy0,
                    "out_x1": ox1,
                    "out_y1": oy1,
                    "feather_left": ov_left if actual_overlap_feather else (eff_ov_w if xi > 0 else 0),
                    "feather_top": ov_top if actual_overlap_feather else (eff_ov_h if yi > 0 else 0),
                    "feather_right": ov_right if actual_overlap_feather else (eff_ov_w if xi + 1 < len(xs) else 0),
                    "feather_bottom": ov_bot if actual_overlap_feather else (eff_ov_h if yi + 1 < len(ys) else 0),
                    "tile_index": idx,
                }
            )
            idx += 1
    return int(eff_th), int(eff_tw), rects
