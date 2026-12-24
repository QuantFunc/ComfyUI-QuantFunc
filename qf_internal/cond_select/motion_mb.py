"""L1 macroblock intra/inter DCT motion salience scoring and providers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import sys
from typing import Any

from . import ycbcra_dct as _qf_ycbcra
from . import spatial_anchor as _qf_anchor
from . import config as _cfg

def _dct8_matrix():
    import numpy as np  # noqa: PLC0415

    pass  # mutated on owning module
    if _cfg._DCT_8X8_NP is None:
        with _cfg._DCT_8X8_LOCK:
            if _cfg._DCT_8X8_NP is None:
                n = _cfg.DCT_BLOCK_SIZE
                c = np.zeros((n, n), dtype=np.float32)
                for u in range(n):
                    alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
                    for x in range(n):
                        c[u, x] = alpha * math.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * n))
                _cfg._DCT_8X8_NP = c
    return _cfg._DCT_8X8_NP


def _dct8_matrix_torch_cpu():
    import torch  # noqa: PLC0415

    pass  # mutated on owning module
    if _cfg._DCT_8X8_TORCH_CPU is None:
        mat_np = _dct8_matrix()
        with _cfg._DCT_8X8_LOCK:
            if _cfg._DCT_8X8_TORCH_CPU is None:
                _cfg._DCT_8X8_TORCH_CPU = torch.from_numpy(mat_np.copy())
    return _cfg._DCT_8X8_TORCH_CPU


def _normalize_torch_pixel_layout(pixels: Any, *, is_video: bool):
    """Normalize a torch.Tensor into a zero-copy [T, H, W, C] view (C in {1, 3, 4}, preserving RGBA)."""
    import torch  # noqa: PLC0415

    t = pixels
    if not _cfg._is_torch_tensor(t):
        raise TypeError("Expected torch.Tensor")
    t = t.detach()
    if int(t.ndim) == 0 or int(t.numel()) == 0:
        raise ValueError(f"pixels must be non-empty, got shape {tuple(int(d) for d in t.shape)}")
    if t.dtype == torch.bool:
        raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")
    if t.dtype != torch.uint8 and not t.dtype.is_floating_point and t.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"Unsupported reference_pixels dtype {t.dtype}")

    valid_ch = (1, 3, 4)
    shape = tuple(int(d) for d in t.shape)
    ndim = int(t.ndim)
    if not is_video:
        if ndim == 2:
            frames = t.unsqueeze(0).unsqueeze(-1)
        elif ndim == 3:
            if shape[0] in valid_ch and shape[-1] not in valid_ch:
                frames = t.permute(1, 2, 0).unsqueeze(0)
            elif shape[-1] in valid_ch:
                frames = t.unsqueeze(0)
            elif shape[0] in valid_ch:
                frames = t.permute(1, 2, 0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 3D image shape {shape}")
        elif ndim == 4:
            if shape[0] != 1:
                raise ValueError(f"Single image expects batch=1, got shape {shape}")
            inner = t[0]
            ish = tuple(int(d) for d in inner.shape)
            if ish[0] in valid_ch and ish[-1] not in valid_ch:
                frames = inner.permute(1, 2, 0).unsqueeze(0)
            elif ish[-1] in valid_ch:
                frames = inner.unsqueeze(0)
            elif ish[0] in valid_ch:
                frames = inner.permute(1, 2, 0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 4D image shape {shape}")
        elif ndim == 5:
            if shape[0] != 1:
                raise ValueError(f"Single 5D image expects batch=1, got shape {shape}")
            if shape[1] in valid_ch and shape[2] == 1:
                frames = t[0].permute(1, 2, 3, 0)
            elif shape[1] == 1 and shape[-1] in valid_ch:
                frames = t[0]
            else:
                raise ValueError(f"Unsupported 5D image shape {shape}")
        else:
            raise ValueError(f"Image pixels must be 2D..5D, got {ndim}D")
    else:
        if ndim == 3:
            frames = t.unsqueeze(-1)
        elif ndim == 4:
            if shape[-1] in valid_ch:
                frames = t
            elif shape[1] in valid_ch:
                frames = t.permute(0, 2, 3, 1)
            elif shape[0] in valid_ch:
                frames = t.permute(1, 2, 3, 0)
            else:
                raise ValueError(f"Unsupported 4D video shape {shape}")
        elif ndim == 5:
            if shape[0] != 1:
                raise ValueError(f"Single 5D video expects batch=1, got shape {shape}")
            inner = t[0]
            ish = tuple(int(d) for d in inner.shape)
            if ish[-1] in valid_ch:
                frames = inner
            elif ish[0] in valid_ch and ish[1] not in valid_ch:
                frames = inner.permute(1, 2, 3, 0)
            elif ish[1] in valid_ch and ish[0] not in valid_ch:
                frames = inner.permute(0, 2, 3, 1)
            elif ish[0] in valid_ch:
                frames = inner.permute(1, 2, 3, 0)
            else:
                raise ValueError(f"Unsupported 5D video shape {shape}")
        else:
            raise ValueError(f"Video pixels must be 3D..5D, got {ndim}D")

    orig_h = int(frames.shape[1])
    orig_w = int(frames.shape[2])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"reference_pixels spatial dimensions must be positive, got {(orig_h, orig_w)}")
    return frames, orig_h, orig_w


def _prescan_torch_scale_mode(frames: Any) -> str:
    """Streaming global min/max/isfinite scan in <= 32 MiB chunks to lock [0,1] vs [0,255] scale."""
    import torch  # noqa: PLC0415

    if frames.dtype == torch.uint8:
        return "uint8"
    if not frames.dtype.is_floating_point:
        return "int_clip"

    need_f32_cast = (frames.dtype == torch.float64)
    elem_bytes = 4 if need_f32_cast else int(frames.element_size())
    slices = list(
        _cfg._iter_bounded_slices(frames, _cfg._SLICE_BUDGET_BYTES, itemsize=elem_bytes, total_elems=int(frames.numel()))
    )

    def _scan_slice(chunk: Any) -> tuple[float, float]:
        with torch.inference_mode():
            c_t = chunk.to(dtype=torch.float32) if need_f32_cast else chunk
            c_min = float(c_t.min().item())
            c_max = float(c_t.max().item())
            del c_t
            if not (math.isfinite(c_min) and math.isfinite(c_max)):
                raise ValueError("reference_pixels contain NaN or Inf values")
            return c_min, c_max

    if not frames.is_cuda and len(slices) > 1:
        n_workers = min(_cfg._HOST_POOL_MAX_WORKERS, os.cpu_count() or 1, len(slices))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                pairs = list(pool.map(_scan_slice, slices))
        else:
            pairs = [_scan_slice(ch) for ch in slices]
    else:
        pairs = [_scan_slice(ch) for ch in slices]

    min_v = min(p[0] for p in pairs)
    max_v = max(p[1] for p in pairs)

    if min_v < -1e-4:
        return "neg1_pos1"
    if max_v <= 1.0 + 1e-4:
        return "zero_one"
    return "zero_255"


def _frames_slice_to_luma_torch(chunk: Any, scale_mode: str, device: Any):
    """Convert a bounded [B, H, W, C] frame slice into float32 BT.601 luma [B, H, W] on device."""
    import torch  # noqa: PLC0415

    f32 = chunk.to(device=device, dtype=torch.float32)
    if scale_mode != "uint8":
        if f32.data_ptr() == chunk.data_ptr():
            f32 = f32.clone()
        if scale_mode == "neg1_pos1":
            f32.add_(1.0).mul_(0.5).clamp_(0.0, 1.0).mul_(255.0)
        elif scale_mode == "zero_one":
            f32.clamp_(0.0, 1.0).mul_(255.0)
        elif scale_mode in ("zero_255", "int_clip"):
            f32.clamp_(0.0, 255.0)

    ch = int(f32.shape[-1])
    if ch == 4:
        alpha = (f32[..., 3] * (1.0 / 255.0)).clamp_(0.0, 1.0)
        ng = (1.0 - alpha) * _qf_ycbcra._ALPHA_NEUTRAL_GRAY
        r = f32[..., 0] * alpha + ng
        g = f32[..., 1] * alpha + ng
        b = f32[..., 2] * alpha + ng
        luma = r * _cfg.BT601_R_WEIGHT
        luma.add_(g, alpha=_cfg.BT601_G_WEIGHT)
        luma.add_(b, alpha=_cfg.BT601_B_WEIGHT)
        del alpha, ng, r, g, b
    elif ch == 3:
        luma = f32[..., 0] * _cfg.BT601_R_WEIGHT
        luma.add_(f32[..., 1], alpha=_cfg.BT601_G_WEIGHT)
        luma.add_(f32[..., 2], alpha=_cfg.BT601_B_WEIGHT)
    else:
        luma = f32[..., 0].clone() if f32.data_ptr() == chunk.data_ptr() else f32[..., 0]
    del f32
    return luma


def _extract_luma_frames_from_torch_cpu(frames: Any, scale_mode: str):
    """Convert a torch [T, H, W, C] tensor into contiguous float32 NumPy luma [T, H, W] in <= 32 MiB slices."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    t_len, h, w, c = (int(d) for d in frames.shape)
    luma_out = np.empty((t_len, h, w), dtype=np.float32)
    frame_f32_bytes = max(1, h * w * c * 4)
    step_t = max(1, _cfg._SLICE_BUDGET_BYTES // frame_f32_bytes)
    cpu_dev = torch.device("cpu")

    with torch.inference_mode():
        for t0 in range(0, t_len, step_t):
            t1 = min(t_len, t0 + step_t)
            luma_chunk = _frames_slice_to_luma_torch(frames[t0:t1], scale_mode, cpu_dev)
            luma_out[t0:t1] = luma_chunk.contiguous().numpy()
            del luma_chunk
    return luma_out


def _extract_luma_frames(pixels: Any, *, is_video: bool):
    """Normalize image/video pixels into float32 BT.601 luma [T, H, W] in [0.0, 255.0]."""
    import numpy as np  # noqa: PLC0415

    arr = _cfg._to_numpy_array(_cfg._strip_alpha_if_rgba(pixels), name="pixels")
    if arr.dtype == np.bool_:
        raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")

    if not is_video:
        if arr.ndim == 2:
            frames = arr[None, :, :, None]
        elif arr.ndim == 3:
            if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
                frames = np.transpose(arr, (1, 2, 0))[None, :, :, :]
            elif arr.shape[-1] in (1, 3):
                frames = arr[None, :, :, :]
            elif arr.shape[0] in (1, 3):
                frames = np.transpose(arr, (1, 2, 0))[None, :, :, :]
            else:
                raise ValueError(f"Unsupported 3D image shape {tuple(arr.shape)}")
        elif arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError(f"Single image expects batch=1, got shape {tuple(arr.shape)}")
            inner = arr[0]
            if inner.shape[0] in (1, 3) and inner.shape[-1] not in (1, 3):
                frames = np.transpose(inner, (1, 2, 0))[None, :, :, :]
            elif inner.shape[-1] in (1, 3):
                frames = inner[None, :, :, :]
            elif inner.shape[0] in (1, 3):
                frames = np.transpose(inner, (1, 2, 0))[None, :, :, :]
            else:
                raise ValueError(f"Unsupported 4D image shape {tuple(arr.shape)}")
        elif arr.ndim == 5:
            if arr.shape[0] != 1:
                raise ValueError(f"Single 5D image expects batch=1, got shape {tuple(arr.shape)}")
            if arr.shape[1] in (1, 3) and arr.shape[2] == 1:
                frames = np.transpose(arr[0], (1, 2, 3, 0))
            elif arr.shape[1] == 1 and arr.shape[-1] in (1, 3):
                frames = arr[0]
            else:
                raise ValueError(f"Unsupported 5D image shape {tuple(arr.shape)}")
        else:
            raise ValueError(f"Image pixels must be 2D..5D, got {arr.ndim}D")
    else:
        if arr.ndim == 3:
            frames = arr[:, :, :, None]
        elif arr.ndim == 4:
            if arr.shape[-1] in (1, 3):
                frames = arr
            elif arr.shape[1] in (1, 3):
                frames = np.transpose(arr, (0, 2, 3, 1))
            elif arr.shape[0] in (1, 3):
                frames = np.transpose(arr, (1, 2, 3, 0))
            else:
                raise ValueError(f"Unsupported 4D video shape {tuple(arr.shape)}")
        elif arr.ndim == 5:
            if arr.shape[0] != 1:
                raise ValueError(f"Single 5D video expects batch=1, got shape {tuple(arr.shape)}")
            inner = arr[0]
            if inner.shape[-1] in (1, 3):
                frames = inner
            elif inner.shape[0] in (1, 3) and inner.shape[1] not in (1, 3):
                frames = np.transpose(inner, (1, 2, 3, 0))
            elif inner.shape[1] in (1, 3) and inner.shape[0] not in (1, 3):
                frames = np.transpose(inner, (0, 2, 3, 1))
            elif inner.shape[0] in (1, 3):
                frames = np.transpose(inner, (1, 2, 3, 0))
            else:
                raise ValueError(f"Unsupported 5D video shape {tuple(arr.shape)}")
        else:
            raise ValueError(f"Video pixels must be 3D..5D, got {arr.ndim}D")

    if frames.dtype == np.uint8:
        f32 = frames.astype(np.float32, copy=False)
    elif np.issubdtype(frames.dtype, np.floating):
        f32 = frames.astype(np.float32, copy=False)
        if not bool(np.isfinite(f32).all()):
            raise ValueError("reference_pixels contain NaN or Inf values")
        min_v = float(f32.min())
        max_v = float(f32.max())
        if min_v < -1e-4:
            f32 = np.clip((f32 + 1.0) * 0.5, 0.0, 1.0) * 255.0
        elif max_v <= 1.0 + 1e-4:
            f32 = np.clip(f32, 0.0, 1.0) * 255.0
        else:
            f32 = np.clip(f32, 0.0, 255.0)
    elif np.issubdtype(frames.dtype, np.integer):
        f32 = np.clip(frames.astype(np.float32), 0.0, 255.0)
    else:
        raise ValueError(f"Unsupported reference_pixels dtype {frames.dtype}")

    orig_h = int(f32.shape[1])
    orig_w = int(f32.shape[2])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"reference_pixels spatial dimensions must be positive, got {(orig_h, orig_w)}")

    if int(f32.shape[-1]) == 3:
        luma = (
            _cfg.BT601_R_WEIGHT * f32[..., 0]
            + _cfg.BT601_G_WEIGHT * f32[..., 1]
            + _cfg.BT601_B_WEIGHT * f32[..., 2]
        ).astype(np.float32, copy=False)
    else:
        luma = f32[..., 0].astype(np.float32, copy=False)
    return np.ascontiguousarray(luma), orig_h, orig_w


def _compute_padded_hw(h: int, w: int, h_tok: int, w_tok: int) -> tuple[int, int]:
    target_h = ((h + _cfg.MB_SIZE - 1) // _cfg.MB_SIZE) * _cfg.MB_SIZE
    target_w = ((w + _cfg.MB_SIZE - 1) // _cfg.MB_SIZE) * _cfg.MB_SIZE
    if h_tok * 2 * _cfg.MB_SIZE >= h and (h_tok * 2 * _cfg.MB_SIZE - h) < 2 * _cfg.MB_SIZE:
        target_h = h_tok * 2 * _cfg.MB_SIZE
    if w_tok * 2 * _cfg.MB_SIZE >= w and (w_tok * 2 * _cfg.MB_SIZE - w) < 2 * _cfg.MB_SIZE:
        target_w = w_tok * 2 * _cfg.MB_SIZE
    return target_h, target_w


def _pad_luma_for_grid(luma, h_tok: int, w_tok: int):
    import numpy as np  # noqa: PLC0415

    _, h, w = luma.shape
    target_h, target_w = _compute_padded_hw(int(h), int(w), h_tok, w_tok)
    pad_h = max(0, target_h - int(h))
    pad_w = max(0, target_w - int(w))
    if pad_h == 0 and pad_w == 0:
        return luma
    mode_h = "reflect" if (h > 1 and pad_h < h) else "edge"
    mode_w = "reflect" if (w > 1 and pad_w < w) else "edge"
    out = luma
    if pad_h > 0:
        out = np.pad(out, ((0, 0), (0, pad_h), (0, 0)), mode=mode_h)
    if pad_w > 0:
        out = np.pad(out, ((0, 0), (0, 0), (0, pad_w)), mode=mode_w)
    return np.ascontiguousarray(out)


def _pad_luma_for_grid_torch(luma, h_tok: int, w_tok: int):
    """Pad [B, H, W] torch luma using reflect when pad < dim and dim > 1, else replicate."""
    import torch.nn.functional as F  # noqa: PLC0415

    h = int(luma.shape[-2])
    w = int(luma.shape[-1])
    target_h, target_w = _compute_padded_hw(h, w, h_tok, w_tok)
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    if pad_h == 0 and pad_w == 0:
        return luma.contiguous()
    out = luma.unsqueeze(1)
    if pad_h > 0:
        mode_h = "reflect" if (h > 1 and pad_h < h) else "replicate"
        out = F.pad(out, (0, 0, 0, pad_h), mode=mode_h)
    if pad_w > 0:
        mode_w = "reflect" if (w > 1 and pad_w < w) else "replicate"
        out = F.pad(out, (0, pad_w, 0, 0), mode=mode_w)
    return out.squeeze(1).contiguous()


def _dct_deadzone_energy(residual_blocks, deadzone: float):
    import numpy as np  # noqa: PLC0415

    mb_h, mb_w = int(residual_blocks.shape[0]), int(residual_blocks.shape[1])
    sub = residual_blocks.reshape(mb_h, mb_w, 2, _cfg.DCT_BLOCK_SIZE, 2, _cfg.DCT_BLOCK_SIZE).transpose(0, 1, 2, 4, 3, 5)
    c = _dct8_matrix()
    coeff = np.matmul(np.matmul(c, sub), c.T)
    if deadzone > 0.0:
        kept_mask = np.abs(coeff) > float(deadzone)
        coeff_q = np.where(kept_mask, coeff, 0.0)
        any_coded = kept_mask.any(axis=(2, 3, 4, 5))
        skip = (~any_coded).astype(np.uint8)
    else:
        coeff_q = coeff
        skip = np.zeros((mb_h, mb_w), dtype=np.uint8)

    recon = np.matmul(np.matmul(c.T, coeff_q), c)
    res_sum = np.abs(recon).sum(axis=(2, 3, 4, 5), dtype=np.float64).astype(np.float32)
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return res_sum, skip


def _compute_intra_macroblock_signals(frame, deadzone: float):
    import numpy as np  # noqa: PLC0415

    h, w = int(frame.shape[0]), int(frame.shape[1])
    mb_h = h // _cfg.MB_SIZE
    mb_w = w // _cfg.MB_SIZE
    blocks = frame.reshape(mb_h, _cfg.MB_SIZE, mb_w, _cfg.MB_SIZE).transpose(0, 2, 1, 3)

    top_border = np.empty((mb_h, mb_w, 1, _cfg.MB_SIZE), dtype=np.float32)
    left_border = np.empty((mb_h, mb_w, _cfg.MB_SIZE, 1), dtype=np.float32)

    if mb_h > 1:
        top_border[1:, :, 0, :] = blocks[:-1, :, -1, :]
    top_border[0, :, 0, :] = blocks[0, :, 0, :].mean(axis=-1, keepdims=True)

    if mb_w > 1:
        left_border[:, 1:, :, 0] = blocks[:, :-1, :, -1]
    left_border[:, 0, :, 0] = blocks[:, 0, :, 0].mean(axis=-1, keepdims=True)

    top_mean = top_border.mean(axis=-1, keepdims=True)
    left_mean = left_border.mean(axis=-2, keepdims=True)
    dc_val = 0.5 * (top_mean + left_mean)
    if mb_h > 0:
        dc_val[0, :, :, :] = left_mean[0, :, :, :]
    if mb_w > 0:
        dc_val[:, 0, :, :] = top_mean[:, 0, :, :]
    dc_val[0, 0, :, :] = blocks[0, 0].mean()

    pred_dc = np.broadcast_to(dc_val, blocks.shape)
    pred_v = np.broadcast_to(top_border, blocks.shape)
    pred_h = np.broadcast_to(left_border, blocks.shape)
    pred_planar = 0.5 * (pred_v + pred_h)

    res_dc = blocks - pred_dc
    res_v = blocks - pred_v
    res_h = blocks - pred_h
    res_p = blocks - pred_planar

    sad_dc = np.abs(res_dc).sum(axis=(-2, -1))
    sad_v = np.abs(res_v).sum(axis=(-2, -1))
    sad_h = np.abs(res_h).sum(axis=(-2, -1))
    sad_p = np.abs(res_p).sum(axis=(-2, -1))

    inf_val = np.float32(1e30)
    sad_v[0, :] = inf_val
    sad_h[:, 0] = inf_val
    sad_p[0, :] = inf_val
    sad_p[:, 0] = inf_val

    sads = np.stack([sad_dc, sad_v, sad_h, sad_p], axis=0)
    best_mode = np.argmin(sads, axis=0)
    all_res = np.stack([res_dc, res_v, res_h, res_p], axis=0)
    iy, ix = np.ogrid[:mb_h, :mb_w]
    best_res = all_res[best_mode, iy, ix]

    return _dct_deadzone_energy(best_res, deadzone)


def _extract_shifted_blocks_flat(
    ref_flat,
    w_stride: int,
    base_flat,
    tile_off,
    dy,
    dx,
    mb_h: int,
    mb_w: int,
    block_size: int,
):
    import numpy as np  # noqa: PLC0415

    idx = (base_flat + dy * w_stride + dx)[:, :, None] + tile_off
    return np.take(ref_flat, idx).reshape(mb_h, mb_w, block_size, block_size)


def _extract_shifted_blocks(ref_padded, pad: int, dy, dx, mb_h: int, mb_w: int, block_size: int):
    import numpy as np  # noqa: PLC0415

    w_stride = int(ref_padded.shape[1])
    base_y = (np.arange(mb_h, dtype=np.int32) * block_size + pad)[:, None]
    base_x = (np.arange(mb_w, dtype=np.int32) * block_size + pad)[None, :]
    offs = np.arange(block_size, dtype=np.int32)
    base_flat = base_y * w_stride + base_x
    tile_off = (offs[:, None] * w_stride + offs[None, :]).reshape(1, 1, block_size * block_size)
    ref_flat = np.ascontiguousarray(ref_padded).ravel()
    return _extract_shifted_blocks_flat(ref_flat, w_stride, base_flat, tile_off, dy, dx, mb_h, mb_w, block_size)


def _make_cpu_inter_geometry(h: int, w: int):
    import numpy as np  # noqa: PLC0415

    mb_h = h // _cfg.MB_SIZE
    mb_w = w // _cfg.MB_SIZE
    half_h = h // 2
    half_w = w // 2
    half_bs = _cfg.MB_SIZE // 2
    pad_half = max(abs(o) for o in _cfg.COARSE_OFFSETS_HALF) + 2
    pad_full = (pad_half + 1) * 2 + 4

    w_stride_h = half_w + 2 * pad_half
    base_y_h = (np.arange(mb_h, dtype=np.int32) * half_bs + pad_half)[:, None]
    base_x_h = (np.arange(mb_w, dtype=np.int32) * half_bs + pad_half)[None, :]
    offs_h = np.arange(half_bs, dtype=np.int32)
    base_flat_h = base_y_h * w_stride_h + base_x_h
    tile_off_h = (offs_h[:, None] * w_stride_h + offs_h[None, :]).reshape(1, 1, half_bs * half_bs)

    w_stride_f = w + 2 * pad_full
    base_y_f = (np.arange(mb_h, dtype=np.int32) * _cfg.MB_SIZE + pad_full)[:, None]
    base_x_f = (np.arange(mb_w, dtype=np.int32) * _cfg.MB_SIZE + pad_full)[None, :]
    offs_f = np.arange(_cfg.MB_SIZE, dtype=np.int32)
    base_flat_f = base_y_f * w_stride_f + base_x_f
    tile_off_f = (offs_f[:, None] * w_stride_f + offs_f[None, :]).reshape(1, 1, _cfg.MB_SIZE * _cfg.MB_SIZE)

    return (
        mb_h,
        mb_w,
        half_h,
        half_w,
        half_bs,
        pad_half,
        pad_full,
        w_stride_h,
        base_flat_h,
        tile_off_h,
        w_stride_f,
        base_flat_f,
        tile_off_f,
    )


def _compute_inter_macroblock_signals(
    cur_frame,
    ref_frame,
    *,
    skip_sad: float,
    intra_deadzone: float,
    cur_half=None,
    ref_half=None,
    geom=None,
):
    import numpy as np  # noqa: PLC0415

    h, w = int(cur_frame.shape[0]), int(cur_frame.shape[1])
    if geom is None:
        geom = _make_cpu_inter_geometry(h, w)
    (
        mb_h,
        mb_w,
        half_h,
        half_w,
        half_bs,
        pad_half,
        pad_full,
        w_stride_h,
        base_flat_h,
        tile_off_h,
        w_stride_f,
        base_flat_f,
        tile_off_f,
    ) = geom
    mb_pixels = float(_cfg.MB_SIZE * _cfg.MB_SIZE)

    cur_blocks = cur_frame.reshape(mb_h, _cfg.MB_SIZE, mb_w, _cfg.MB_SIZE).transpose(0, 2, 1, 3)
    ref_blocks0 = ref_frame.reshape(mb_h, _cfg.MB_SIZE, mb_w, _cfg.MB_SIZE).transpose(0, 2, 1, 3)

    diff0 = np.abs(cur_blocks - ref_blocks0)
    sad0 = diff0.sum(axis=(-2, -1), dtype=np.float64).astype(np.float32)
    mad0 = sad0 / np.float32(mb_pixels)
    zero_skip = mad0 <= float(skip_sad)

    if bool(zero_skip.all()):
        zeros_f = np.zeros((mb_h, mb_w), dtype=np.float32)
        ones_u8 = np.ones((mb_h, mb_w), dtype=np.uint8)
        return zeros_f, zeros_f.copy(), ones_u8

    if cur_half is None:
        cur_half = cur_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    if ref_half is None:
        ref_half = ref_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    cur_half_blocks = cur_half.reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)

    ref_half_pad = np.ascontiguousarray(np.pad(ref_half, ((pad_half, pad_half), (pad_half, pad_half)), mode="edge"))
    ref_half_flat = ref_half_pad.ravel()

    best_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)
    best_dy_h = np.zeros((mb_h, mb_w), dtype=np.int32)
    best_dx_h = np.zeros((mb_h, mb_w), dtype=np.int32)

    for sy in _cfg.COARSE_OFFSETS_HALF:
        for sx in _cfg.COARSE_OFFSETS_HALF:
            cand = ref_half_pad[
                pad_half + sy : pad_half + sy + half_h,
                pad_half + sx : pad_half + sx + half_w,
            ].reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)
            mv_bias = np.float32(1e-3 * (sy * sy + sx * sx))
            cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_cost
            best_cost = np.where(better, cost, best_cost)
            best_dy_h = np.where(better, sy, best_dy_h)
            best_dx_h = np.where(better, sx, best_dx_h)

    base_dy_h = best_dy_h.copy()
    base_dx_h = best_dx_h.copy()
    for oy, ox in _cfg.HALF_REFINE_OFFSETS:
        if oy == 0 and ox == 0:
            continue
        dy_c = base_dy_h + oy
        dx_c = base_dx_h + ox
        cand = _extract_shifted_blocks_flat(
            ref_half_flat, w_stride_h, base_flat_h, tile_off_h, dy_c, dx_c, mb_h, mb_w, half_bs
        )
        mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
        cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
        better = cost < best_cost
        best_cost = np.where(better, cost, best_cost)
        best_dy_h = np.where(better, dy_c, best_dy_h)
        best_dx_h = np.where(better, dx_c, best_dx_h)

    ref_full_pad = np.ascontiguousarray(np.pad(ref_frame, ((pad_full, pad_full), (pad_full, pad_full)), mode="edge"))
    ref_full_flat = ref_full_pad.ravel()

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    best_full_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)

    for diamond in (_cfg.DIAMOND_LARGE, _cfg.DIAMOND_SMALL):
        seed_dy = best_dy.copy()
        seed_dx = best_dx.copy()
        for oy, ox in diamond:
            dy_c = seed_dy + oy
            dx_c = seed_dx + ox
            cand = _extract_shifted_blocks_flat(
                ref_full_flat, w_stride_f, base_flat_f, tile_off_f, dy_c, dx_c, mb_h, mb_w, _cfg.MB_SIZE
            )
            mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
            cost = np.abs(cur_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_full_cost
            best_full_cost = np.where(better, cost, best_full_cost)
            best_dy = np.where(better, dy_c, best_dy)
            best_dx = np.where(better, dx_c, best_dx)

    zero_better = sad0 <= best_full_cost
    best_dy = np.where(zero_better | zero_skip, 0, best_dy)
    best_dx = np.where(zero_better | zero_skip, 0, best_dx)

    best_ref = _extract_shifted_blocks_flat(
        ref_full_flat, w_stride_f, base_flat_f, tile_off_f, best_dy, best_dx, mb_h, mb_w, _cfg.MB_SIZE
    )
    res_inter = cur_blocks - best_ref
    res_sum, dct_skip = _dct_deadzone_energy(res_inter, intra_deadzone)

    motion_sq = best_dy.astype(np.float32) ** 2 + best_dx.astype(np.float32) ** 2
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).astype(np.uint8)
    motion_sq = np.where(skip == 0, motion_sq, np.float32(0.0))
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return motion_sq, res_sum, skip


def _compute_signals_cpu(luma_pad, *, is_video: bool, skip_frame0_intra: bool = False):
    """Multi-threaded optimized CPU macroblock signal computation with bit-exact parity."""
    import numpy as np  # noqa: PLC0415

    t_len, h_pad, w_pad = (int(d) for d in luma_pad.shape)
    mb_h = h_pad // _cfg.MB_SIZE
    mb_w = w_pad // _cfg.MB_SIZE

    motion_sq = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    res_sum = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    skip = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

    _dct8_matrix()
    if not skip_frame0_intra:
        intra_dz = _cfg.VIDEO_INTRA_DEADZONE if is_video else _cfg.IMAGE_DEADZONE
        r0, s0 = _compute_intra_macroblock_signals(luma_pad[0], intra_dz)
        res_sum[0] = r0
        skip[0] = s0

    if is_video and t_len > 1:
        geom = _make_cpu_inter_geometry(h_pad, w_pad)
        half_h = h_pad // 2
        half_w = w_pad // 2
        luma_half = luma_pad.reshape(t_len, half_h, 2, half_w, 2).mean(axis=(2, 4))

        def _run_pair(t_idx: int):
            mt, rt, st = _compute_inter_macroblock_signals(
                luma_pad[t_idx],
                luma_pad[t_idx - 1],
                skip_sad=_cfg.SKIP_MAD_THRESH,
                intra_deadzone=_cfg.VIDEO_INTRA_DEADZONE,
                cur_half=luma_half[t_idx],
                ref_half=luma_half[t_idx - 1],
                geom=geom,
            )
            return t_idx, mt, rt, st

        n_pairs = t_len - 1
        n_workers = min(_cfg._HOST_POOL_MAX_WORKERS, os.cpu_count() or 1, n_pairs)
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for t_idx, mt, rt, st in pool.map(_run_pair, range(1, t_len)):
                    motion_sq[t_idx] = mt
                    res_sum[t_idx] = rt
                    skip[t_idx] = st
        else:
            for t_idx in range(1, t_len):
                _, mt, rt, st = _run_pair(t_idx)
                motion_sq[t_idx] = mt
                res_sum[t_idx] = rt
                skip[t_idx] = st

    return motion_sq, res_sum, skip


def _dct_deadzone_energy_torch(residual_blocks, deadzone: float, dct_c):
    """Pure IEEE FP32 broadcast-FMA 8x8 DCT/IDCT in bounded micro-batches (TF32-immune)."""
    import torch  # noqa: PLC0415

    b_sz, mb_h, mb_w = (int(residual_blocks.shape[0]), int(residual_blocks.shape[1]), int(residual_blocks.shape[2]))
    device = residual_blocks.device
    sub = (
        residual_blocks.reshape(b_sz, mb_h, mb_w, 2, _cfg.DCT_BLOCK_SIZE, 2, _cfg.DCT_BLOCK_SIZE)
        .permute(0, 1, 2, 3, 5, 4, 6)
        .reshape(-1, _cfg.DCT_BLOCK_SIZE, _cfg.DCT_BLOCK_SIZE)
    )
    total_sub = int(sub.shape[0])
    c_l = dct_c.view(1, _cfg.DCT_BLOCK_SIZE, _cfg.DCT_BLOCK_SIZE, 1)
    c_r = dct_c.view(1, 1, _cfg.DCT_BLOCK_SIZE, _cfg.DCT_BLOCK_SIZE)
    ct = dct_c.transpose(0, 1).contiguous()
    ct_l = ct.view(1, _cfg.DCT_BLOCK_SIZE, _cfg.DCT_BLOCK_SIZE, 1)
    ct_r = ct.view(1, 1, _cfg.DCT_BLOCK_SIZE, _cfg.DCT_BLOCK_SIZE)

    sub_sum = torch.empty((total_sub,), dtype=torch.float32, device=device)
    sub_coded = torch.empty((total_sub,), dtype=torch.bool, device=device) if deadzone > 0.0 else None
    dz = float(deadzone)
    zero_scalar = torch.zeros((), dtype=torch.float32, device=device)
    dct_batch = max(
        _cfg._MB_GPU_DCT_MICROBATCH_BLOCKS,
        _cfg._SLICE_BUDGET_BYTES // (_cfg.DCT_BLOCK_SIZE * _cfg.DCT_BLOCK_SIZE * _cfg.DCT_BLOCK_SIZE * 4),
    )

    for start in range(0, total_sub, dct_batch):
        end = min(total_sub, start + dct_batch)
        blk = sub[start:end]
        tmp = (c_l * blk.unsqueeze(1)).sum(dim=2)
        coeff = (tmp.unsqueeze(2) * c_r).sum(dim=3)
        del tmp
        if dz > 0.0:
            kept = coeff.abs() > dz
            coeff_q = torch.where(kept, coeff, zero_scalar)
            sub_coded[start:end] = kept.any(dim=(-2, -1))
            del kept
        else:
            coeff_q = coeff
        del coeff
        tmp2 = (ct_l * coeff_q.unsqueeze(1)).sum(dim=2)
        del coeff_q
        recon = (tmp2.unsqueeze(2) * ct_r).sum(dim=3)
        del tmp2
        recon.abs_()
        sub_sum[start:end] = recon.sum(dim=(-2, -1), dtype=torch.float64).to(dtype=torch.float32)
        del recon

    res_sum = sub_sum.view(b_sz, mb_h, mb_w, 4).sum(dim=-1, dtype=torch.float64).to(dtype=torch.float32)
    if sub_coded is not None:
        any_coded = sub_coded.view(b_sz, mb_h, mb_w, 4).any(dim=-1)
        skip = (~any_coded).to(dtype=torch.uint8)
        res_sum = torch.where(skip == 0, res_sum, zero_scalar)
    else:
        skip = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.uint8, device=device)
    return res_sum, skip


def _compute_intra_macroblock_signals_torch(frame, deadzone: float, dct_c):
    """PyTorch 16x16 Intra DC/V/H/Planar prediction with deterministic tie-breaking + 8x8 DCT."""
    import torch  # noqa: PLC0415

    h, w = int(frame.shape[0]), int(frame.shape[1])
    mb_h = h // _cfg.MB_SIZE
    mb_w = w // _cfg.MB_SIZE
    device = frame.device
    blocks = frame.reshape(mb_h, _cfg.MB_SIZE, mb_w, _cfg.MB_SIZE).permute(0, 2, 1, 3)

    top_border = torch.empty((mb_h, mb_w, 1, _cfg.MB_SIZE), dtype=torch.float32, device=device)
    left_border = torch.empty((mb_h, mb_w, _cfg.MB_SIZE, 1), dtype=torch.float32, device=device)

    if mb_h > 1:
        top_border[1:, :, 0, :] = blocks[:-1, :, -1, :]
    top_border[0, :, 0, :] = blocks[0, :, 0, :].mean(dim=-1, keepdim=True)

    if mb_w > 1:
        left_border[:, 1:, :, 0] = blocks[:, :-1, :, -1]
    left_border[:, 0, :, 0] = blocks[:, 0, :, 0].mean(dim=-1, keepdim=True)

    top_mean = top_border.mean(dim=-1, keepdim=True)
    left_mean = left_border.mean(dim=-2, keepdim=True)
    dc_val = 0.5 * (top_mean + left_mean)
    if mb_h > 0:
        dc_val[0, :, :, :] = left_mean[0, :, :, :]
    if mb_w > 0:
        dc_val[:, 0, :, :] = top_mean[:, 0, :, :]
    dc_val[0, 0, :, :] = blocks[0, 0].mean()

    inf_val = 1e30

    best_res = blocks - dc_val.expand_as(blocks)
    best_sad = best_res.abs().sum(dim=(-2, -1))

    res_v = blocks - top_border.expand_as(blocks)
    sad_v = res_v.abs().sum(dim=(-2, -1))
    sad_v[0, :] = inf_val
    better = sad_v < best_sad
    best_sad = torch.where(better, sad_v, best_sad)
    best_res = torch.where(better.unsqueeze(-1).unsqueeze(-1), res_v, best_res)
    del res_v, sad_v

    res_h = blocks - left_border.expand_as(blocks)
    sad_h = res_h.abs().sum(dim=(-2, -1))
    sad_h[:, 0] = inf_val
    better = sad_h < best_sad
    best_sad = torch.where(better, sad_h, best_sad)
    best_res = torch.where(better.unsqueeze(-1).unsqueeze(-1), res_h, best_res)
    del res_h, sad_h

    res_p = blocks - 0.5 * (top_border.expand_as(blocks) + left_border.expand_as(blocks))
    sad_p = res_p.abs().sum(dim=(-2, -1))
    sad_p[0, :] = inf_val
    sad_p[:, 0] = inf_val
    better = sad_p < best_sad
    best_res = torch.where(better.unsqueeze(-1).unsqueeze(-1), res_p, best_res)
    del res_p, sad_p, best_sad, better

    res_sum, skip = _dct_deadzone_energy_torch(best_res.unsqueeze(0), deadzone, dct_c)
    return res_sum[0], skip[0]


def _gather_mb_patches_bounded(
    ref_flat_2d,
    w_stride: int,
    y_base,
    x_base,
    dy_tl,
    dx_tl,
    patch_sz: int,
    b_sz: int,
    mb_h: int,
    mb_w: int,
):
    """Gather [B, mb_h, mb_w, patch_sz, patch_sz] neighborhood patches with <= 32 MiB int64 index scratch."""
    import torch  # noqa: PLC0415

    device = ref_flat_2d.device
    offs = torch.arange(patch_sz, dtype=torch.int64, device=device)
    tile_off = (offs.view(patch_sz, 1) * w_stride + offs.view(1, patch_sz)).reshape(1, 1, 1, patch_sz * patch_sz)
    row_idx_bytes = max(1, b_sz * mb_w * patch_sz * patch_sz * 8)
    row_step = max(1, _cfg._SLICE_BUDGET_BYTES // row_idx_bytes)

    if row_step >= mb_h:
        top_left = (y_base + dy_tl.to(dtype=torch.int64)) * w_stride + (x_base + dx_tl.to(dtype=torch.int64))
        flat_idx = (top_left.unsqueeze(-1) + tile_off).reshape(b_sz, -1)
        out = ref_flat_2d.gather(1, flat_idx).view(b_sz, mb_h, mb_w, patch_sz, patch_sz)
        del top_left, flat_idx, offs, tile_off
        return out

    out = torch.empty((b_sz, mb_h, mb_w, patch_sz, patch_sz), dtype=torch.float32, device=device)
    for r0 in range(0, mb_h, row_step):
        r1 = min(mb_h, r0 + row_step)
        top_left = (y_base[:, r0:r1, :] + dy_tl[:, r0:r1, :].to(dtype=torch.int64)) * w_stride + (
            x_base + dx_tl[:, r0:r1, :].to(dtype=torch.int64)
        )
        flat_idx = (top_left.unsqueeze(-1) + tile_off).reshape(b_sz, -1)
        out[:, r0:r1] = ref_flat_2d.gather(1, flat_idx).view(b_sz, r1 - r0, mb_w, patch_sz, patch_sz)
        del top_left, flat_idx
    del offs, tile_off
    return out


def _compute_inter_macroblock_signals_batch_torch(
    cur_frames,
    ref_frames,
    *,
    skip_sad: float,
    intra_deadzone: float,
    dct_c,
):
    """Batched PyTorch 71-point macroblock motion search + FP32 broadcast DCT residual energy."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    b_sz, h, w = (int(cur_frames.shape[0]), int(cur_frames.shape[1]), int(cur_frames.shape[2]))
    mb_h = h // _cfg.MB_SIZE
    mb_w = w // _cfg.MB_SIZE
    mb_pixels = float(_cfg.MB_SIZE * _cfg.MB_SIZE)
    device = cur_frames.device

    cur_blocks = cur_frames.reshape(b_sz, mb_h, _cfg.MB_SIZE, mb_w, _cfg.MB_SIZE).permute(0, 1, 3, 2, 4)
    ref_blocks0 = ref_frames.reshape(b_sz, mb_h, _cfg.MB_SIZE, mb_w, _cfg.MB_SIZE).permute(0, 1, 3, 2, 4)

    diff0 = cur_blocks - ref_blocks0
    diff0.abs_()
    sad0 = diff0.sum(dim=(-2, -1), dtype=torch.float64).to(dtype=torch.float32)
    del diff0
    mad0 = sad0 / mb_pixels
    zero_skip = mad0 <= float(skip_sad)
    del ref_blocks0, mad0

    if bool(zero_skip.all().item()):
        zeros_f = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.float32, device=device)
        ones_u8 = torch.ones((b_sz, mb_h, mb_w), dtype=torch.uint8, device=device)
        return zeros_f, zeros_f.clone(), ones_u8

    half_h = h // 2
    half_w = w // 2
    half_bs = _cfg.MB_SIZE // 2
    cur_half = F.avg_pool2d(cur_frames.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    ref_half = F.avg_pool2d(ref_frames.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    cur_half_blocks = cur_half.reshape(b_sz, mb_h, half_bs, mb_w, half_bs).permute(0, 1, 3, 2, 4)

    pad_half = max(abs(o) for o in _cfg.COARSE_OFFSETS_HALF) + 2
    ref_half_pad = (
        F.pad(ref_half.unsqueeze(1), (pad_half, pad_half, pad_half, pad_half), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    del cur_half, ref_half

    best_cost = torch.full((b_sz, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)
    best_dy_h = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.int32, device=device)
    best_dx_h = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.int32, device=device)

    # Coarse 49-point search folded into 7 row-batched passes (exact '<' & smallest-index tie-break)
    coarse_sx_t = torch.tensor(_cfg.COARSE_OFFSETS_HALF, dtype=torch.int32, device=device)
    coarse_sx_sq = (coarse_sx_t * coarse_sx_t).to(dtype=torch.float32)
    n_cx = len(_cfg.COARSE_OFFSETS_HALF)
    c_min_x = _cfg.COARSE_OFFSETS_HALF[0]
    c_step_x = _cfg.COARSE_OFFSETS_HALF[1] - _cfg.COARSE_OFFSETS_HALF[0] if n_cx > 1 else 0
    c_is_uniform = n_cx > 1 and c_step_x > 0 and all(
        _cfg.COARSE_OFFSETS_HALF[i + 1] - _cfg.COARSE_OFFSETS_HALF[i] == c_step_x for i in range(n_cx - 1)
    )
    cur_half_u0 = cur_half_blocks.unsqueeze(0)

    for sy in _cfg.COARSE_OFFSETS_HALF:
        y0 = pad_half + sy
        y1 = y0 + half_h
        if c_is_uniform:
            strip = ref_half_pad[:, y0:y1, pad_half + c_min_x : pad_half + _cfg.COARSE_OFFSETS_HALF[-1] + half_w]
            cands = (
                strip.unfold(2, half_w, c_step_x)
                .reshape(b_sz, mb_h, half_bs, n_cx, mb_w, half_bs)
                .permute(3, 0, 1, 4, 2, 5)
            )
        else:
            cands = torch.stack(
                [
                    ref_half_pad[:, y0:y1, pad_half + sx : pad_half + sx + half_w]
                    .reshape(b_sz, mb_h, half_bs, mb_w, half_bs)
                    .permute(0, 1, 3, 2, 4)
                    for sx in _cfg.COARSE_OFFSETS_HALF
                ],
                dim=0,
            )
        diff = cands - cur_half_u0
        diff.abs_()
        mv_bias = (1e-3 * (float(sy * sy) + coarse_sx_sq)).view(n_cx, 1, 1, 1)
        row_costs = diff.sum(dim=(-2, -1)) + mv_bias
        del diff, cands
        row_min_cost, row_min_idx = row_costs.min(dim=0)
        del row_costs
        better = row_min_cost < best_cost
        best_cost = torch.where(better, row_min_cost, best_cost)
        best_dy_h.masked_fill_(better, sy)
        best_dx_h = torch.where(better, coarse_sx_t[row_min_idx], best_dx_h)
    del coarse_sx_t, coarse_sx_sq, cur_half_u0

    # Half-res 8-neighbor refine folded into 1 bounded 10x10 neighborhood gather + 3x3 unfold
    w_stride_h = int(ref_half_pad.shape[2])
    ref_half_flat_2d = ref_half_pad.view(b_sz, -1)
    y_base_h = (torch.arange(mb_h, dtype=torch.int64, device=device) * half_bs + pad_half).view(1, mb_h, 1)
    x_base_h = (torch.arange(mb_w, dtype=torch.int64, device=device) * half_bs + pad_half).view(1, 1, mb_w)

    base_dy_h = best_dy_h.clone()
    base_dx_h = best_dx_h.clone()
    patch10 = _gather_mb_patches_bounded(
        ref_half_flat_2d,
        w_stride_h,
        y_base_h,
        x_base_h,
        base_dy_h - 1,
        base_dx_h - 1,
        half_bs + 2,
        b_sz,
        mb_h,
        mb_w,
    )
    diff_h = patch10.unfold(3, half_bs, 1).unfold(4, half_bs, 1) - cur_half_blocks.unsqueeze(3).unsqueeze(4)
    diff_h.abs_()
    sad_3x3 = diff_h.sum(dim=(-2, -1)).reshape(b_sz, mb_h, mb_w, 9)
    del diff_h, patch10

    hr_pairs = [(oy, ox) for oy, ox in _cfg.HALF_REFINE_OFFSETS if not (oy == 0 and ox == 0)]
    hr_grid_idx = torch.tensor([(oy + 1) * 3 + (ox + 1) for oy, ox in hr_pairs], dtype=torch.int64, device=device)
    hr_oy_1d = torch.tensor([oy for oy, _ in hr_pairs], dtype=torch.int32, device=device)
    hr_ox_1d = torch.tensor([ox for _, ox in hr_pairs], dtype=torch.int32, device=device)
    hr_dy = base_dy_h.unsqueeze(0) + hr_oy_1d.view(-1, 1, 1, 1)
    hr_dx = base_dx_h.unsqueeze(0) + hr_ox_1d.view(-1, 1, 1, 1)
    hr_bias = (hr_dy * hr_dy + hr_dx * hr_dx).to(dtype=torch.float32) * 1e-3
    hr_costs = sad_3x3.index_select(3, hr_grid_idx).permute(3, 0, 1, 2) + hr_bias
    del sad_3x3, hr_dy, hr_dx, hr_bias
    hr_min_cost, hr_min_idx = hr_costs.min(dim=0)
    del hr_costs
    better = hr_min_cost < best_cost
    best_cost = torch.where(better, hr_min_cost, best_cost)
    best_dy_h = torch.where(better, base_dy_h + hr_oy_1d[hr_min_idx], best_dy_h)
    best_dx_h = torch.where(better, base_dx_h + hr_ox_1d[hr_min_idx], best_dx_h)

    del ref_half_pad, ref_half_flat_2d, cur_half_blocks, best_cost, base_dy_h, base_dx_h
    del y_base_h, x_base_h, hr_grid_idx, hr_oy_1d, hr_ox_1d

    # Full-res 9+5 diamond folded via 20x20 & 18x18 neighborhood patches + bounded multi-offset batches
    pad_full = (pad_half + 1) * 2 + 4
    ref_full_pad = (
        F.pad(ref_frames.unsqueeze(1), (pad_full, pad_full, pad_full, pad_full), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    w_stride_f = int(ref_full_pad.shape[2])
    ref_full_flat_2d = ref_full_pad.view(b_sz, -1)
    y_base_f = (torch.arange(mb_h, dtype=torch.int64, device=device) * _cfg.MB_SIZE + pad_full).view(1, mb_h, 1)
    x_base_f = (torch.arange(mb_w, dtype=torch.int64, device=device) * _cfg.MB_SIZE + pad_full).view(1, 1, mb_w)

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    del best_dy_h, best_dx_h
    best_full_cost = torch.full((b_sz, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)

    full_frame_bytes = max(1, b_sz * h * w * 4)
    luma_est_bytes = (b_sz + 1) * h * w * 4
    ref_pad_bytes = int(ref_full_pad.numel()) * 4
    vram_target = (_cfg._MB_GPU_VRAM_HARD_CAP_BYTES * 7) // 8  # 112 MiB ceiling (< 128 MiB cap)
    cur_blocks_u0 = cur_blocks.unsqueeze(0)

    def _eval_diamond_on_patch(patch, rad: int, diamond, seed_dy_t, seed_dx_t, live_bytes: int, cur_u0):
        nonlocal best_full_cost, best_dy, best_dx
        k_batch = max(1, min(len(diamond), (vram_target - live_bytes) // full_frame_bytes))
        for start_k in range(0, len(diamond), k_batch):
            sub_offs = diamond[start_k : start_k + k_batch]
            if len(sub_offs) == 1:
                oy, ox = sub_offs[0]
                cand = patch[:, :, :, rad + oy : rad + oy + _cfg.MB_SIZE, rad + ox : rad + ox + _cfg.MB_SIZE] - cur_blocks
                cand.abs_()
                dy_c = seed_dy_t + oy
                dx_c = seed_dx_t + ox
                mv_bias = (dy_c * dy_c + dx_c * dx_c).to(dtype=torch.float32) * 1e-3
                cost = cand.sum(dim=(-2, -1)) + mv_bias
                del cand
                better_f = cost < best_full_cost
                best_full_cost = torch.where(better_f, cost, best_full_cost)
                best_dy = torch.where(better_f, dy_c, best_dy)
                best_dx = torch.where(better_f, dx_c, best_dx)
            else:
                cand = torch.stack(
                    [patch[:, :, :, rad + oy : rad + oy + _cfg.MB_SIZE, rad + ox : rad + ox + _cfg.MB_SIZE] for oy, ox in sub_offs],
                    dim=0,
                )
                cand.sub_(cur_u0).abs_()
                b_oy = torch.tensor([oy for oy, _ in sub_offs], dtype=torch.int32, device=device)
                b_ox = torch.tensor([ox for _, ox in sub_offs], dtype=torch.int32, device=device)
                dy_b = seed_dy_t.unsqueeze(0) + b_oy.view(-1, 1, 1, 1)
                dx_b = seed_dx_t.unsqueeze(0) + b_ox.view(-1, 1, 1, 1)
                mv_bias = (dy_b * dy_b + dx_b * dx_b).to(dtype=torch.float32) * 1e-3
                costs_b = cand.sum(dim=(-2, -1)) + mv_bias
                del cand, dy_b, dx_b, mv_bias
                b_min_c, b_min_i = costs_b.min(dim=0)
                del costs_b
                better_f = b_min_c < best_full_cost
                best_full_cost = torch.where(better_f, b_min_c, best_full_cost)
                best_dy = torch.where(better_f, seed_dy_t + b_oy[b_min_i], best_dy)
                best_dx = torch.where(better_f, seed_dx_t + b_ox[b_min_i], best_dx)
                del b_oy, b_ox

    # Stage 3a: DIAMOND_LARGE (radius 2 -> 20x20 patch)
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    patch20 = _gather_mb_patches_bounded(
        ref_full_flat_2d, w_stride_f, y_base_f, x_base_f, seed_dy - 2, seed_dx - 2, _cfg.MB_SIZE + 4, b_sz, mb_h, mb_w
    )
    _eval_diamond_on_patch(
        patch20, 2, _cfg.DIAMOND_LARGE, seed_dy, seed_dx, luma_est_bytes + ref_pad_bytes + int(patch20.numel()) * 4, cur_blocks_u0
    )
    del patch20, seed_dy, seed_dx

    # Stage 3b: DIAMOND_SMALL (radius 1 -> 18x18 patch); free ref_full_pad immediately after gather!
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    patch18 = _gather_mb_patches_bounded(
        ref_full_flat_2d, w_stride_f, y_base_f, x_base_f, seed_dy - 1, seed_dx - 1, _cfg.MB_SIZE + 2, b_sz, mb_h, mb_w
    )
    del ref_full_pad, ref_full_flat_2d, y_base_f, x_base_f
    _eval_diamond_on_patch(
        patch18, 1, _cfg.DIAMOND_SMALL, seed_dy, seed_dx, luma_est_bytes + int(patch18.numel()) * 4, cur_blocks_u0
    )
    del cur_blocks_u0

    # Assemble best_ref directly from patch18 + zero-MV ref_blocks0 (zero extra gather!)
    rel_y = best_dy - seed_dy
    rel_x = best_dx - seed_dx
    best_ref = patch18[:, :, :, 1 : 1 + _cfg.MB_SIZE, 1 : 1 + _cfg.MB_SIZE].clone()
    for oy, ox in _cfg.DIAMOND_SMALL:
        if oy == 0 and ox == 0:
            continue
        sel = (rel_y == oy) & (rel_x == ox)
        torch.where(
            sel.unsqueeze(-1).unsqueeze(-1),
            patch18[:, :, :, 1 + oy : 1 + oy + _cfg.MB_SIZE, 1 + ox : 1 + ox + _cfg.MB_SIZE],
            best_ref,
            out=best_ref,
        )
    del patch18, seed_dy, seed_dx, rel_y, rel_x

    zero_mask = (sad0 <= best_full_cost) | zero_skip
    best_dy.masked_fill_(zero_mask, 0)
    best_dx.masked_fill_(zero_mask, 0)
    ref_blocks0 = ref_frames.reshape(b_sz, mb_h, _cfg.MB_SIZE, mb_w, _cfg.MB_SIZE).permute(0, 1, 3, 2, 4)
    torch.where(zero_mask.unsqueeze(-1).unsqueeze(-1), ref_blocks0, best_ref, out=best_ref)
    del best_full_cost, zero_mask, ref_blocks0

    res_inter = cur_blocks - best_ref
    del best_ref

    res_sum, dct_skip = _dct_deadzone_energy_torch(res_inter, intra_deadzone, dct_c)
    del res_inter

    motion_sq = best_dy.to(dtype=torch.float32).square() + best_dx.to(dtype=torch.float32).square()
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).to(dtype=torch.uint8)
    zero_f = torch.zeros((), dtype=torch.float32, device=device)
    motion_sq = torch.where(skip == 0, motion_sq, zero_f)
    res_sum = torch.where(skip == 0, res_sum, zero_f)
    return motion_sq, res_sum, skip


def _resolve_cond_select_device_mode() -> str:
    raw = os.environ.get(_cfg._ENV_COND_SELECT_DEVICE, "auto")
    mode = str(raw).strip().lower() if raw is not None else "auto"
    return mode if mode in _cfg._VALID_DEVICE_MODES else "auto"


def _compute_gpu_chunk_size(free_vram: int, h_pad: int, w_pad: int, t_len: int) -> int:
    """Compute bounded GPU chunk size under <= 128 MiB hard cap; returns 0 to fall back to CPU."""
    if free_vram < _cfg._MB_GPU_MIN_FREE_VRAM_BYTES:
        return 0
    frame_bytes = int(h_pad) * int(w_pad) * 4
    per_frame_work = _cfg._MB_GPU_FRAME_WORK_MULTIPLIER * frame_bytes
    if per_frame_work <= 0 or per_frame_work > _cfg._MB_GPU_VRAM_HARD_CAP_BYTES:
        return 0
    vram_budget = min(_cfg._MB_GPU_VRAM_BUDGET_CAP_BYTES, int(free_vram * _cfg._MB_GPU_VRAM_FREE_FRAC))
    raw_chunk = vram_budget // per_frame_work
    if raw_chunk < 1:
        return 0
    return min(int(raw_chunk), max(1, int(t_len) - 1))


def _select_mb_gpu_plan(frames: Any, h_pad: int, w_pad: int, t_len: int):
    """Select (cuda_device, chunk_size) or (None, 0) when CPU fallback should be used."""
    import torch  # noqa: PLC0415

    mode = _resolve_cond_select_device_mode()
    if mode == "cpu":
        return None, 0
    if not torch.cuda.is_available():
        return None, 0
    try:
        dev = frames.device if frames.is_cuda else torch.device("cuda", torch.cuda.current_device())
        free_vram, _ = torch.cuda.mem_get_info(dev)
    except Exception:
        return None, 0
    chunk_size = _compute_gpu_chunk_size(int(free_vram), h_pad, w_pad, t_len)
    if chunk_size < 1:
        return None, 0
    return dev, chunk_size


def _is_cuda_oom_error(exc: BaseException) -> bool:
    torch_mod = sys.modules.get("torch")
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None) if torch_mod is not None else None
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "out of memory" in msg and ("cuda" in msg or "hip" in msg or "cublas" in msg):
            return True
    return False


def _compute_intra_ycbcra_frame0_cpu(
    frame0_hwc: Any,
    scale_mode: str,
    *,
    h_tok: int,
    w_tok: int,
    deadzone: float,
):
    """Compute neutral-gray alpha-premultiplied YCbCrA intra signals on a single frame [H, W, C]."""
    import numpy as np  # noqa: PLC0415

    y_p, cb_p, cr_p, a_p = _qf_ycbcra.extract_ycbcra_planes_np(frame0_hwc[None, ...], scale_mode=scale_mode)
    y_pad = _pad_luma_for_grid(y_p, h_tok, w_tok)[0]
    r_y, s_y = _compute_intra_macroblock_signals(y_pad, deadzone)
    total_r = r_y.astype(np.float32, copy=True)
    total_skip = s_y.astype(np.uint8, copy=True)

    if cb_p is not None and cr_p is not None:
        cb_pad = _pad_luma_for_grid(cb_p, h_tok, w_tok)[0]
        cr_pad = _pad_luma_for_grid(cr_p, h_tok, w_tok)[0]
        r_cb, s_cb = _compute_intra_macroblock_signals(cb_pad, deadzone)
        r_cr, s_cr = _compute_intra_macroblock_signals(cr_pad, deadzone)
        total_r = total_r + np.float32(_qf_ycbcra._CHROMA_ENERGY_WEIGHT) * (r_cb + r_cr)
        total_skip = (total_skip & s_cb & s_cr).astype(np.uint8, copy=False)

    if a_p is not None:
        a_pad = _pad_luma_for_grid(a_p, h_tok, w_tok)[0]
        r_a, s_a = _compute_intra_macroblock_signals(a_pad, deadzone)
        total_r = total_r + r_a
        total_skip = (total_skip & s_a).astype(np.uint8, copy=False)

    return total_r, total_skip


def _compute_signals_on_torch_device(
    frames: Any,
    scale_mode: str,
    *,
    h_tok: int,
    w_tok: int,
    is_video: bool,
    device: Any,
    chunk_size: int,
    include_ycbcra_frame0: bool = False,
):
    """Execute bounded-VRAM chunked PyTorch macroblock scoring with OOM halving and unconditional cache cleanup."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    t_len, orig_h, orig_w = (int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2]))
    h_pad, w_pad = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
    mb_h = h_pad // _cfg.MB_SIZE
    mb_w = w_pad // _cfg.MB_SIZE

    motion_sq_out = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    res_sum_out = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    skip_out = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

    use_cuda_cleanup = _cfg._is_cuda_device(device)
    allocated_cuda = False
    dct_c = None
    luma_buf = None
    prev_luma = None

    try:
        with torch.inference_mode():
            if use_cuda_cleanup:
                allocated_cuda = True
            dct_c = _dct8_matrix_torch_cpu().to(device=device)

            intra_dz = _cfg.VIDEO_INTRA_DEADZONE if is_video else _cfg.IMAGE_DEADZONE
            ch0 = int(frames.shape[-1])
            if include_ycbcra_frame0 and ch0 in (3, 4):
                fr0 = frames[0:1].to(device=device, dtype=torch.float32)
                if scale_mode == "neg1_pos1":
                    fr0 = ((fr0 + 1.0) * 0.5).clamp_(0.0, 1.0).mul_(255.0)
                elif scale_mode == "zero_one":
                    fr0 = fr0.clamp(0.0, 1.0).mul_(255.0)
                elif scale_mode in ("zero_255", "int_clip"):
                    fr0 = fr0.clamp(0.0, 255.0)
                r_ch = fr0[0, ..., 0]
                g_ch = fr0[0, ..., 1]
                b_ch = fr0[0, ..., 2]
                a_pl_t = None
                if ch0 == 4:
                    a_pl_t = fr0[0, ..., 3].clamp(0.0, 255.0)
                    alp = (a_pl_t * (1.0 / 255.0)).clamp(0.0, 1.0)
                    ng = (1.0 - alp) * _qf_ycbcra._ALPHA_NEUTRAL_GRAY
                    r_ch = r_ch * alp + ng
                    g_ch = g_ch * alp + ng
                    b_ch = b_ch * alp + ng
                y_pl_t = r_ch * _cfg.BT601_R_WEIGHT + g_ch * _cfg.BT601_G_WEIGHT + b_ch * _cfg.BT601_B_WEIGHT
                cb_pl_t = (
                    _qf_ycbcra._CHROMA_BIAS
                    + _qf_ycbcra._BT601_CB_R * r_ch
                    + _qf_ycbcra._BT601_CB_G * g_ch
                    + _qf_ycbcra._BT601_CB_B * b_ch
                )
                cr_pl_t = (
                    _qf_ycbcra._CHROMA_BIAS
                    + _qf_ycbcra._BT601_CR_R * r_ch
                    + _qf_ycbcra._BT601_CR_G * g_ch
                    + _qf_ycbcra._BT601_CR_B * b_ch
                )
                luma0 = _pad_luma_for_grid_torch(y_pl_t.unsqueeze(0), h_tok, w_tok)
                r0, s0 = _compute_intra_macroblock_signals_torch(luma0[0], intra_dz, dct_c)
                cb0 = _pad_luma_for_grid_torch(cb_pl_t.unsqueeze(0), h_tok, w_tok)[0]
                cr0 = _pad_luma_for_grid_torch(cr_pl_t.unsqueeze(0), h_tok, w_tok)[0]
                r_cb, s_cb = _compute_intra_macroblock_signals_torch(cb0, intra_dz, dct_c)
                r_cr, s_cr = _compute_intra_macroblock_signals_torch(cr0, intra_dz, dct_c)
                r0 = r0 + _qf_ycbcra._CHROMA_ENERGY_WEIGHT * (r_cb + r_cr)
                s0 = s0 & s_cb & s_cr
                if a_pl_t is not None:
                    a0 = _pad_luma_for_grid_torch(a_pl_t.unsqueeze(0), h_tok, w_tok)[0]
                    r_a, s_a = _compute_intra_macroblock_signals_torch(a0, intra_dz, dct_c)
                    r0 = r0 + r_a
                    s0 = s0 & s_a
                    del a0, r_a, s_a
                res_sum_out[0] = r0.detach().to(device="cpu").numpy()
                skip_out[0] = s0.detach().to(device="cpu").numpy()
                prev_luma = luma0 if (is_video and t_len > 1) else None
                del fr0, r_ch, g_ch, b_ch, y_pl_t, cb_pl_t, cr_pl_t, a_pl_t, luma0, cb0, cr0, r0, s0, r_cb, s_cb, r_cr, s_cr
            else:
                luma0 = _pad_luma_for_grid_torch(
                    _frames_slice_to_luma_torch(frames[0:1], scale_mode, device), h_tok, w_tok
                )
                r0, s0 = _compute_intra_macroblock_signals_torch(luma0[0], intra_dz, dct_c)
                res_sum_out[0] = r0.detach().to(device="cpu").numpy()
                skip_out[0] = s0.detach().to(device="cpu").numpy()
                prev_luma = luma0 if (is_video and t_len > 1) else None
                del luma0, r0, s0

            if is_video and t_len > 1:
                rgb_frame_bytes = max(1, orig_h * orig_w * int(frames.shape[3]) * 4)
                rgb_step = max(1, _cfg._SLICE_BUDGET_BYTES // rgb_frame_bytes)
                cur_chunk = max(1, int(chunk_size))
                pos = 1
                while pos < t_len:
                    end = min(t_len, pos + cur_chunk)
                    try:
                        n_new = end - pos
                        luma_buf = torch.empty((n_new + 1, h_pad, w_pad), dtype=torch.float32, device=device)
                        if prev_luma is not None:
                            luma_buf[0] = prev_luma[0]
                            prev_luma = None
                        else:
                            l_prev = _pad_luma_for_grid_torch(
                                _frames_slice_to_luma_torch(frames[pos - 1 : pos], scale_mode, device),
                                h_tok,
                                w_tok,
                            )
                            luma_buf[0] = l_prev[0]
                            del l_prev
                        for s_off in range(0, n_new, rgb_step):
                            s_end = min(n_new, s_off + rgb_step)
                            l_batch = _pad_luma_for_grid_torch(
                                _frames_slice_to_luma_torch(frames[pos + s_off : pos + s_end], scale_mode, device),
                                h_tok,
                                w_tok,
                            )
                            luma_buf[1 + s_off : 1 + s_end] = l_batch
                            del l_batch
                        mt, rt, st = _compute_inter_macroblock_signals_batch_torch(
                            luma_buf[1:],
                            luma_buf[:-1],
                            skip_sad=_cfg.SKIP_MAD_THRESH,
                            intra_deadzone=_cfg.VIDEO_INTRA_DEADZONE,
                            dct_c=dct_c,
                        )
                        motion_sq_out[pos:end] = mt.detach().to(device="cpu").numpy()
                        res_sum_out[pos:end] = rt.detach().to(device="cpu").numpy()
                        skip_out[pos:end] = st.detach().to(device="cpu").numpy()
                        prev_luma = luma_buf[-1:].clone() if end < t_len else None
                        del luma_buf, mt, rt, st
                        luma_buf = None
                        pos = end
                    except Exception as exc:
                        luma_buf = None
                        prev_luma = None
                        if use_cuda_cleanup and _is_cuda_oom_error(exc):
                            if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                                torch.cuda.empty_cache()
                            if cur_chunk > 1:
                                cur_chunk = max(1, cur_chunk // 2)
                                continue
                        raise
    finally:
        luma_buf = None
        prev_luma = None
        dct_c = None
        if allocated_cuda:
            if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()

    return motion_sq_out, res_sum_out, skip_out


def _aggregate_macroblocks_to_tokens(motion_sq, res_sum, skip, *, orig_grid: tuple[int, int, int], groups):
    import numpy as np  # noqa: PLC0415

    t_tok, h_tok, w_tok = orig_grid
    _, mb_h, mb_w = motion_sq.shape
    mb_pixels = float(_cfg.MB_SIZE * _cfg.MB_SIZE)

    coded = (skip == 0).astype(np.float32)
    m_coded = motion_sq * coded
    r_coded = res_sum * coded

    if mb_h == 2 * h_tok and mb_w == 2 * w_tok:
        m_sp = m_coded.reshape(motion_sq.shape[0], h_tok, 2, w_tok, 2).max(axis=(2, 4))
        r_sp = r_coded.reshape(res_sum.shape[0], h_tok, 2, w_tok, 2).sum(axis=(2, 4)) / np.float32(4.0 * mb_pixels)
    elif mb_h == h_tok and mb_w == w_tok:
        m_sp = m_coded
        r_sp = r_coded / np.float32(mb_pixels)
    else:
        t_len = int(motion_sq.shape[0])
        m_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        r_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        for ty in range(h_tok):
            y0 = (ty * mb_h) // h_tok
            y1 = max(y0 + 1, ((ty + 1) * mb_h) // h_tok)
            for tx in range(w_tok):
                x0 = (tx * mb_w) // w_tok
                x1 = max(x0 + 1, ((tx + 1) * mb_w) // w_tok)
                area_px = float((y1 - y0) * (x1 - x0)) * mb_pixels
                m_sp[:, ty, tx] = m_coded[:, y0:y1, x0:x1].max(axis=(1, 2))
                r_sp[:, ty, tx] = r_coded[:, y0:y1, x0:x1].sum(axis=(1, 2)) / np.float32(area_px)

    tok_m = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    tok_r = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    for g_idx, f_idxs in enumerate(groups):
        idx_arr = list(f_idxs)
        tok_m[g_idx] = np.sqrt(np.maximum(0.0, m_sp[idx_arr].max(axis=0)))
        tok_r[g_idx] = r_sp[idx_arr].max(axis=0)
    return tok_m, tok_r


def _percentile_ranks(values_1d):
    import numpy as np  # noqa: PLC0415

    n = int(values_1d.shape[0])
    if n <= 1:
        return np.ones((n,), dtype=np.float64) if n == 1 else np.zeros((0,), dtype=np.float64)
    if float(values_1d.max()) == float(values_1d.min()):
        return np.zeros((n,), dtype=np.float64)
    order = np.argsort(values_1d, kind="mergesort")
    sorted_v = values_1d[order]
    ranks = np.empty((n,), dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / float(n - 1)


def _select_mask_from_scores(
    motion_mag,
    res_energy,
    *,
    mode: str,
    tau_m: float,
    tau_r: float,
    target_drop_ratio: float | None,
    priority_lambda: float,
):
    """Select boolean keep mask [T_tok, H_tok, W_tok] matching SDK deterministic tie-breaking."""
    import numpy as np  # noqa: PLC0415

    r_flat = np.asarray(res_energy).reshape(-1)
    m_flat = np.asarray(motion_mag).reshape(-1)
    n = int(r_flat.shape[0])
    if n <= 0:
        raise ValueError("token score tensor must be non-empty")

    min_keep = 1
    idx = np.arange(n, dtype=np.int64)
    shape = tuple(int(d) for d in res_energy.shape)
    anchor_flat = None
    if len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] > 0:
        import torch as _th_anc  # noqa: PLC0415

        anchor_3d = _qf_anchor.apply_spatial_anchor_lattice(_th_anc.zeros(shape, dtype=_th_anc.bool)).numpy()
        anchor_flat = anchor_3d.reshape(-1)
    keep_thresh = (m_flat >= float(tau_m)) | (r_flat > float(tau_r))
    if anchor_flat is not None:
        keep_thresh = keep_thresh | anchor_flat
    if int(keep_thresh.sum()) < min_keep:
        thresh_order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64)))
        keep_thresh = keep_thresh.copy()
        keep_thresh[thresh_order[0]] = True

    if mode == "threshold":
        return keep_thresh.reshape(res_energy.shape)

    r_bar = _percentile_ranks(r_flat.astype(np.float64))
    m_bar = _percentile_ranks(m_flat.astype(np.float64))
    score = r_bar * (1.0 + float(priority_lambda) * m_bar) + 1e-6 * m_bar

    eff_drop = _cfg.DEFAULT_DROP_RATIO if target_drop_ratio is None else float(target_drop_ratio)
    target_k = max(min_keep, min(n, int(round((1.0 - eff_drop) * n))))

    order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64), -score))
    keep_prio = np.zeros((n,), dtype=bool)
    if anchor_flat is not None:
        keep_prio |= anchor_flat
        kept_cnt = int(keep_prio.sum())
        if kept_cnt < target_k:
            for pos in order:
                if not keep_prio[pos]:
                    keep_prio[pos] = True
                    kept_cnt += 1
                    if kept_cnt >= target_k:
                        break
    else:
        keep_prio[order[:target_k]] = True

    if mode == "priority":
        return keep_prio.reshape(res_energy.shape)
    if mode == "hybrid":
        chosen = keep_thresh if int(keep_thresh.sum()) <= int(keep_prio.sum()) else keep_prio
        return chosen.reshape(res_energy.shape)
    raise ValueError(f"Unsupported selection mode {mode!r}")


class NativeMacroblockProvider:
    """Clean-room GPU/CPU macroblock motion + Intra/DCT token mask provider with exact SDK parity."""

    algo_version = _cfg.LOCAL_NATIVE_MB_ALGO_VERSION

    def compute_token_scores(
        self,
        pixels: Any,
        orig_grid: tuple[int, int, int],
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Return (motion_mag Tensor [T_tok, H_tok, W_tok], res_energy Tensor [T_tok, H_tok, W_tok], orig_hw)."""
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
            raise ValueError(f"orig_grid must have positive dims, got {orig_grid!r}")
        is_video = (t_tok > 1)
        intra_dz = _cfg.VIDEO_INTRA_DEADZONE if is_video else _cfg.IMAGE_DEADZONE

        if _qf_ycbcra.is_ycbcr420_provenance(pixels):
            import numpy as np  # noqa: PLC0415

            luma_t = pixels[1]
            cbcr_t = pixels[2]
            luma_np = luma_t.detach().to(device="cpu", dtype=torch.float32).numpy()[..., 0]
            num_frames, orig_h, orig_w = (int(d) for d in luma_np.shape)
            luma_pad = _pad_luma_for_grid(luma_np, h_tok, w_tok)
            motion_sq, res_sum, skip = _compute_signals_cpu(
                luma_pad, is_video=is_video, skip_frame0_intra=True
            )
            # Frame-0 YCbCr intra energy (1 frame only -> ~2 ms, zero 81-frame 4x upsample!)
            r_y, s_y = _compute_intra_macroblock_signals(luma_pad[0], intra_dz)
            cbcr0_np = cbcr_t[0:1].detach().to(device="cpu").numpy()
            cb0_full, cr0_full = _qf_ycbcra.upsample_cbcr420_to_hw(cbcr0_np, orig_h, orig_w)
            cb0_pad = _pad_luma_for_grid(cb0_full, h_tok, w_tok)[0]
            cr0_pad = _pad_luma_for_grid(cr0_full, h_tok, w_tok)[0]
            r_cb, s_cb = _compute_intra_macroblock_signals(cb0_pad, intra_dz)
            r_cr, s_cr = _compute_intra_macroblock_signals(cr0_pad, intra_dz)
            res_sum[0] = r_y + np.float32(_qf_ycbcra._CHROMA_ENERGY_WEIGHT) * (r_cb + r_cr)
            skip[0] = (s_y & s_cb & s_cr).astype(np.uint8, copy=False)
            groups = _cfg._build_frame_groups(num_frames, t_tok, temporal_grid)
            tok_m, tok_r = _aggregate_macroblocks_to_tokens(
                motion_sq, res_sum, skip, orig_grid=(t_tok, h_tok, w_tok), groups=groups
            )
            return torch.from_numpy(tok_m), torch.from_numpy(tok_r), (orig_h, orig_w)

        if _cfg._is_torch_tensor(pixels):
            frames, orig_h, orig_w = _normalize_torch_pixel_layout(pixels, is_video=is_video)
            scale_mode = _prescan_torch_scale_mode(frames)
            t_len = int(frames.shape[0])
            c_in = int(frames.shape[-1])
            has_ycbcra = c_in in (3, 4)
            h_pad, w_pad = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
            gpu_dev, chunk_size = _select_mb_gpu_plan(frames, h_pad, w_pad, t_len)
            motion_sq = res_sum = skip = None
            used_gpu = False
            if gpu_dev is not None and chunk_size >= 1:
                try:
                    motion_sq, res_sum, skip = _compute_signals_on_torch_device(
                        frames,
                        scale_mode,
                        h_tok=h_tok,
                        w_tok=w_tok,
                        is_video=is_video,
                        device=gpu_dev,
                        chunk_size=chunk_size,
                        include_ycbcra_frame0=has_ycbcra,
                    )
                    used_gpu = True
                except Exception as exc:
                    if not _is_cuda_oom_error(exc):
                        raise
            if motion_sq is None:
                if has_ycbcra and t_len == 1:
                    # Single image: compute frame-0 YCbCrA directly without double luma extraction
                    import numpy as np  # noqa: PLC0415

                    mb_h = h_pad // _cfg.MB_SIZE
                    mb_w = w_pad // _cfg.MB_SIZE
                    motion_sq = np.zeros((1, mb_h, mb_w), dtype=np.float32)
                    res_sum = np.zeros((1, mb_h, mb_w), dtype=np.float32)
                    skip = np.zeros((1, mb_h, mb_w), dtype=np.uint8)
                else:
                    luma = _extract_luma_frames_from_torch_cpu(frames, scale_mode)
                    luma_pad = _pad_luma_for_grid(luma, h_tok, w_tok)
                    motion_sq, res_sum, skip = _compute_signals_cpu(
                        luma_pad, is_video=is_video, skip_frame0_intra=has_ycbcra
                    )
            if has_ycbcra and not used_gpu:
                # Copy ONLY frame 0 (zero full-video unchunked D2H copy!)
                _cpu_dt = torch.float32 if frames.dtype.is_floating_point else frames.dtype
                fr0_np = frames[0].detach().to(device="cpu", dtype=_cpu_dt).numpy()
                r0_y, s0_y = _compute_intra_ycbcra_frame0_cpu(
                    fr0_np, scale_mode, h_tok=h_tok, w_tok=w_tok, deadzone=intra_dz
                )
                res_sum[0] = r0_y
                skip[0] = s0_y
            num_frames = t_len
        else:
            import numpy as np

            arr_np = _cfg._to_numpy_array(pixels, name="pixels")
            if arr_np.dtype == np.bool_:
                raise ValueError("reference_pixels must be numeric float/int/uint8, got bool")
            if arr_np.ndim == 2:
                frames_np = arr_np[None, :, :, None]
            elif arr_np.ndim == 3:
                if not is_video:
                    if arr_np.shape[0] in (1, 3, 4) and arr_np.shape[-1] not in (1, 3, 4):
                        frames_np = np.transpose(arr_np, (1, 2, 0))[None, ...]
                    elif arr_np.shape[-1] in (1, 3, 4):
                        frames_np = arr_np[None, ...]
                    elif arr_np.shape[0] in (1, 3, 4):
                        frames_np = np.transpose(arr_np, (1, 2, 0))[None, ...]
                    else:
                        frames_np = None
                else:
                    frames_np = arr_np[..., None]
            elif arr_np.ndim == 4:
                if not is_video:
                    if arr_np.shape[0] == 1 and arr_np.shape[-1] in (1, 3, 4):
                        frames_np = arr_np
                    elif arr_np.shape[0] == 1 and arr_np.shape[1] in (1, 3, 4):
                        frames_np = np.transpose(arr_np[0], (1, 2, 0))[None, ...]
                    else:
                        frames_np = None
                else:
                    if arr_np.shape[-1] in (1, 3, 4):
                        frames_np = arr_np
                    elif arr_np.shape[1] in (1, 3, 4):
                        frames_np = np.transpose(arr_np, (0, 2, 3, 1))
                    elif arr_np.shape[0] in (1, 3, 4):
                        frames_np = np.transpose(arr_np, (1, 2, 3, 0))
                    else:
                        frames_np = None
            elif arr_np.ndim == 5 and arr_np.shape[0] == 1:
                inner = arr_np[0]
                if not is_video:
                    if inner.shape[0] == 1 and inner.shape[-1] in (1, 3, 4):
                        frames_np = inner
                    elif inner.shape[0] == 1 and inner.shape[1] in (1, 3, 4):
                        frames_np = np.transpose(inner, (0, 2, 3, 1))
                    elif inner.shape[0] in (1, 3, 4) and inner.shape[1] == 1:
                        frames_np = np.transpose(inner[:, 0], (1, 2, 0))[None, ...]
                    else:
                        frames_np = None
                elif inner.shape[-1] in (1, 3, 4):
                    frames_np = inner
                elif inner.shape[0] in (1, 3, 4) and inner.shape[1] not in (1, 3, 4):
                    frames_np = np.transpose(inner, (1, 2, 3, 0))
                elif inner.shape[1] in (1, 3, 4):
                    frames_np = np.transpose(inner, (0, 2, 3, 1))
                else:
                    frames_np = None
            else:
                frames_np = None

            if frames_np is not None and frames_np.ndim == 4 and int(frames_np.shape[-1]) in (3, 4):
                num_frames, orig_h, orig_w = (
                    int(frames_np.shape[0]),
                    int(frames_np.shape[1]),
                    int(frames_np.shape[2]),
                )
                if frames_np.dtype == np.uint8:
                    sc = "u8"
                else:
                    f_min = float(frames_np.min())
                    f_max = float(frames_np.max())
                    if not (math.isfinite(f_min) and math.isfinite(f_max)):
                        raise ValueError("reference_pixels contain NaN or Inf values")
                    if f_min < -1e-4:
                        sc = "neg1_pos1"
                    elif f_max <= 1.0 + 1e-4:
                        sc = "zero_one"
                    else:
                        sc = "u8"
                h_pad, w_pad = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
                if num_frames == 1:
                    mb_h = h_pad // _cfg.MB_SIZE
                    mb_w = w_pad // _cfg.MB_SIZE
                    motion_sq = np.zeros((1, mb_h, mb_w), dtype=np.float32)
                    res_sum = np.zeros((1, mb_h, mb_w), dtype=np.float32)
                    skip = np.zeros((1, mb_h, mb_w), dtype=np.uint8)
                else:
                    y_all, _, _, _ = _qf_ycbcra.extract_ycbcra_planes_np(frames_np, scale_mode=sc)
                    luma_pad = _pad_luma_for_grid(y_all, h_tok, w_tok)
                    motion_sq, res_sum, skip = _compute_signals_cpu(
                        luma_pad, is_video=is_video, skip_frame0_intra=True
                    )
                r0_y, s0_y = _compute_intra_ycbcra_frame0_cpu(
                    frames_np[0], sc, h_tok=h_tok, w_tok=w_tok, deadzone=intra_dz
                )
                res_sum[0] = r0_y
                skip[0] = s0_y
            else:
                luma, orig_h, orig_w = _extract_luma_frames(pixels, is_video=is_video)
                luma_pad = _pad_luma_for_grid(luma, h_tok, w_tok)
                motion_sq, res_sum, skip = _compute_signals_cpu(luma_pad, is_video=is_video)
                num_frames = int(luma.shape[0])

        groups = _cfg._build_frame_groups(num_frames, t_tok, temporal_grid)
        tok_m, tok_r = _aggregate_macroblocks_to_tokens(
            motion_sq,
            res_sum,
            skip,
            orig_grid=(t_tok, h_tok, w_tok),
            groups=groups,
        )
        return torch.from_numpy(tok_m), torch.from_numpy(tok_r), (orig_h, orig_w)

    def compute_keep_mask(
        self,
        pixels: Any,
        orig_grid: tuple[int, int, int],
        config: _cfg.ConditionSelectConfig,
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Return (keep_mask [T_tok, H_tok, W_tok] bool Tensor, optional vlm_keep_mask)."""
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
            raise ValueError(f"orig_grid must have positive dims, got {orig_grid!r}")
        norm_grid = (t_tok, h_tok, w_tok)

        if not config.enabled:
            keep = torch.ones(norm_grid, dtype=torch.bool)
            vlm_keep = keep.clone() if config.select_vlm_vision else None
            return keep, vlm_keep

        norm_tgrid: tuple[int, int | None] | None = None
        if temporal_grid is not None:
            stride_raw, clip_raw = temporal_grid
            if not _cfg._is_strict_int(stride_raw) or stride_raw <= 0:
                raise ValueError(f"temporal_grid stride must be positive int, got {stride_raw!r}")
            if clip_raw is not None and (not _cfg._is_strict_int(clip_raw) or clip_raw <= 0):
                raise ValueError(f"temporal_grid clip_len must be positive int or None, got {clip_raw!r}")
            norm_tgrid = (stride_raw, clip_raw)

        if _qf_ycbcra.is_ycbcr420_provenance(pixels):
            px_clean = pixels
        elif _cfg._is_torch_tensor(pixels):
            px_clean = pixels
            if px_clean.dtype == torch.bool:
                raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")
        else:
            px_clean = _cfg._to_numpy_array(pixels, name="pixels")
            if str(px_clean.dtype) == "bool":
                raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")

        cache_key = _cfg._build_cond_select_cache_key(
            algo_version=int(self.algo_version),
            pixels=px_clean,
            orig_grid=norm_grid,
            temporal_grid=norm_tgrid,
            config=config,
        )
        cached = _cfg._cond_select_cache_get(cache_key)
        if cached is not None:
            return cached

        motion_mag, res_energy, (orig_h, orig_w) = self.compute_token_scores(
            px_clean, norm_grid, temporal_grid=norm_tgrid
        )
        is_image = (t_tok == 1)
        tau_r0 = config.image_tau_r if is_image else config.tau_r
        short_side = _cfg.REF_IMAGE_SHORT_SIDE if is_image else None
        tau_m, tau_r = _cfg.rescale_thresholds(
            orig_h, orig_w, tau_m0=config.tau_m, tau_r0=tau_r0, residual_short_side=short_side
        )
        m_np = motion_mag.numpy()
        r_np = res_energy.numpy()
        keep_np = _select_mask_from_scores(
            m_np,
            r_np,
            mode=config.mode,
            tau_m=tau_m,
            tau_r=tau_r,
            target_drop_ratio=config.target_drop_ratio,
            priority_lambda=config.priority_lambda,
        )
        keep = torch.from_numpy(keep_np.copy())
        vlm_keep = None
        if config.select_vlm_vision:
            if is_image:
                vlm_thr = _select_mask_from_scores(
                    m_np,
                    r_np,
                    mode="threshold",
                    tau_m=tau_m,
                    tau_r=tau_r * float(config.vlm_image_tau_scale),
                    target_drop_ratio=None,
                    priority_lambda=config.priority_lambda,
                )
                vlm_keep = keep | torch.from_numpy(vlm_thr.copy())
            else:
                vlm_keep = keep.clone()

        _cfg._cond_select_cache_put(cache_key, keep, vlm_keep)
        return keep, vlm_keep


def _pool_2d_to_grid(plane2d, h_tok: int, w_tok: int):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    mh, mw = int(plane2d.shape[0]), int(plane2d.shape[1])
    if (mh, mw) == (h_tok, w_tok):
        return plane2d
    if mh >= h_tok and mw >= w_tok and (mh % h_tok) == 0 and (mw % w_tok) == 0:
        in_dtype = plane2d.dtype
        src = plane2d.to(dtype=torch.float32) if in_dtype in (torch.bool, torch.float16, torch.bfloat16) or not in_dtype.is_floating_point else plane2d
        pooled = F.max_pool2d(
            src.unsqueeze(0).unsqueeze(0),
            kernel_size=(mh // h_tok, mw // w_tok),
            stride=(mh // h_tok, mw // w_tok),
        ).squeeze(0).squeeze(0)
        if in_dtype == torch.bool:
            return pooled > 0.5
        if not in_dtype.is_floating_point:
            return pooled.to(dtype=in_dtype)
        return pooled
    raise ValueError(f"2-D custom_keep_mask shape ({mh}, {mw}) does not match or evenly divide ({h_tok}, {w_tok})")


class CustomMaskProvider:
    """Validates and aligns explicit user masks or continuous float salience maps to target token grids."""

    def align_values(
        self,
        mask: Any,
        orig_grid: tuple[int, int, int],
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Align mask/score map to [T_tok, H_tok, W_tok] without binarizing continuous floats."""
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        orig_count = t_tok * h_tok * w_tok
        if orig_count <= 0:
            raise ValueError(f"orig_grid must have positive product, got {orig_grid!r}")
        if mask is None:
            raise ValueError("custom_keep_mask must not be None")
        if isinstance(mask, str):
            bits = _cfg.decode_keep_mask_b64(mask, orig_count)
            return torch.tensor(bits, dtype=torch.bool).reshape(t_tok, h_tok, w_tok)

        t = mask if torch.is_tensor(mask) else torch.as_tensor(mask)
        t = t.detach().to(device="cpu")
        if t.numel() == 0:
            raise ValueError("custom_keep_mask must be non-empty")
        if t.dtype.is_floating_point:
            if not bool(torch.isfinite(t).all()):
                raise ValueError("custom_keep_mask contains NaN or Inf")
        elif t.dtype != torch.bool:
            # Strict integer check: only {0, 1}.
            if not bool(((t == 0) | (t == 1)).all()):
                raise ValueError("Integer custom_keep_mask entries must be 0 or 1")

        if t.ndim == 1:
            if int(t.shape[0]) != orig_count:
                raise ValueError(f"1-D custom_keep_mask length {int(t.shape[0])} != orig_count {orig_count}")
            return t.reshape(t_tok, h_tok, w_tok).contiguous()

        if t.ndim == 2:
            plane = _pool_2d_to_grid(t, h_tok, w_tok)
            if t_tok == 1:
                return plane.unsqueeze(0).contiguous()
            return plane.unsqueeze(0).expand(t_tok, h_tok, w_tok).contiguous()

        if t.ndim == 4 and int(t.shape[0]) == 1:
            t = t[0]

        if t.ndim == 3:
            mt, mh, mw = (int(d) for d in t.shape)
            if (mt, mh, mw) == (t_tok, h_tok, w_tok):
                return t.contiguous()
            if t_tok == 1:
                if mt != 1:
                    raise ValueError(f"3-D custom_keep_mask shape {tuple(t.shape)} incompatible with {orig_grid}")
                return _pool_2d_to_grid(t[0], h_tok, w_tok).unsqueeze(0).contiguous()
            # Multi-frame video mask: group pixel frames into t_tok slots using temporal max then pool spatially.
            eff_grid = temporal_grid if temporal_grid is not None else _cfg.MINIMAX_H3_TEMPORAL_GRID
            if mt != t_tok:
                groups = _cfg.frame_groups(mt, eff_grid)
                if len(groups) != t_tok:
                    raise ValueError(
                        f"3-D custom_keep_mask frames ({mt}) incompatible with T_tok={t_tok} under {eff_grid}"
                    )
            else:
                groups = [[idx] for idx in range(mt)]
            slots = []
            for f_idxs in groups:
                slot_plane = t[f_idxs].max(dim=0).values if len(f_idxs) > 1 else t[f_idxs[0]]
                slots.append(_pool_2d_to_grid(slot_plane, h_tok, w_tok))
            return torch.stack(slots, dim=0).contiguous()

        raise ValueError(f"custom_keep_mask shape {tuple(t.shape)} incompatible with grid {orig_grid}")

    def materialize_mask(
        self,
        aligned,
        orig_grid: tuple[int, int, int],
        config: _cfg.ConditionSelectConfig | None = None,
    ):
        """Convert aligned bool / 0-1 / continuous float map into [T_tok, H_tok, W_tok] bool Tensor."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        expected = t_tok * h_tok * w_tok
        if aligned.dtype == torch.bool:
            if not bool(aligned.any()):
                raise ValueError("custom_keep_mask keeps 0 tokens (popcount == 0)")
            return aligned.contiguous()
        if not aligned.dtype.is_floating_point:
            out = (aligned != 0)
            if not bool(out.any()):
                raise ValueError("custom_keep_mask keeps 0 tokens (popcount == 0)")
            return out.contiguous()

        f64 = aligned.reshape(-1).to(dtype=torch.float64).numpy()
        eff_drop = None if config is None else config.target_drop_ratio
        mode = "threshold" if config is None else config.mode
        if mode in ("priority", "hybrid") or eff_drop is not None:
            drop = _cfg.DEFAULT_DROP_RATIO if eff_drop is None else float(eff_drop)
            target_k = max(1, min(expected, int(round((1.0 - drop) * expected))))
            idx = np.arange(expected, dtype=np.int64)
            order = np.lexsort((idx, -f64))
            keep = np.zeros((expected,), dtype=bool)
            keep[order[:target_k]] = True
            return torch.from_numpy(keep).reshape(t_tok, h_tok, w_tok).contiguous()

        out = aligned > 0.0
        if not bool(out.any()):
            raise ValueError("Floating-point custom_keep_mask has zero positive entries (all-zero mask rejected)")
        return out.contiguous()

    def align_mask(
        self,
        mask: Any,
        orig_grid: tuple[int, int, int],
        config: _cfg.ConditionSelectConfig | None = None,
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Align explicit mask or float salience map to bool Tensor [T_tok, H_tok, W_tok]."""
        aligned = self.align_values(mask, orig_grid, temporal_grid=temporal_grid)
        return self.materialize_mask(aligned, orig_grid, config=config)


def _split_per_cond_sources(raw_src: Any, num_conds: int, is_video_flags: list[bool], kind_label: str) -> list[Any]:
    """Match user-supplied IMAGE / MASK input to num_conds visual conditions (fail-closed on ambiguity)."""
    if raw_src is None:
        return [None] * num_conds
    if isinstance(raw_src, (list, tuple)):
        if len(raw_src) == num_conds:
            return list(raw_src)
        if len(raw_src) == 1 and num_conds == 1:
            return [raw_src[0]]
        raise ValueError(
            f"qf_cond_select: {kind_label} sequence length {len(raw_src)} != visual condition count {num_conds}"
        )
    if num_conds == 1:
        return [raw_src]
    if hasattr(raw_src, "shape") and len(raw_src.shape) >= 3 and not any(is_video_flags):
        batch = int(raw_src.shape[0])
        if batch == num_conds:
            return [raw_src[i : i + 1] for i in range(num_conds)]
        raise ValueError(
            f"qf_cond_select: {kind_label} batch size {batch} != visual condition count {num_conds}"
        )
    raise ValueError(
        f"qf_cond_select: {num_conds} mixed/multi-frame visual conditions require a per-condition list/tuple of {kind_label}"
    )


def _is_single_audio_tuple(obj: Any) -> bool:
    return (
        isinstance(obj, tuple)
        and len(obj) == 2
        and not isinstance(obj[1], bool)
        and isinstance(obj[1], (int, float))
        and (hasattr(obj[0], "shape") or isinstance(obj[0], (list, tuple)))
    )


def _split_per_audio_cond_sources(raw_src: Any, num_conds: int, kind_label: str) -> list[Any]:
    """Match user-supplied AUDIO / audio MASK input to num_conds audio conditions (fail-closed on ambiguity)."""
    if raw_src is None:
        return [None] * num_conds
    if kind_label == "reference_audio" and _is_single_audio_tuple(raw_src):
        if num_conds == 1:
            return [raw_src]
        raise ValueError(
            f"qf_cond_select: {num_conds} audio conditions require a per-condition list/tuple of {kind_label}"
        )
    if isinstance(raw_src, (list, tuple)):
        if len(raw_src) == num_conds:
            return list(raw_src)
        raise ValueError(
            f"qf_cond_select: {kind_label} sequence length {len(raw_src)} != audio condition count {num_conds}"
        )
    if num_conds == 1:
        return [raw_src]
    raise ValueError(
        f"qf_cond_select: {num_conds} audio conditions require a per-condition list/tuple of {kind_label}"
    )


def _derive_text_keep_plan(
    text_token_tags: Any,
    vlm_masks: list[Any],
    expected_len: int | None,
) -> dict[str, Any] | None:
    """Derive 3-key text_keep_plan for VLM vision spans marked by tag==0 in minimax_token_tags."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if text_token_tags is None or not vlm_masks:
        return None
    tags = text_token_tags.view(-1).tolist() if hasattr(text_token_tags, "view") else list(text_token_tags)
    orig_len = len(tags)
    if orig_len <= 0 or orig_len > _cfg.MAX_TEXT_KEEP_TOKENS:
        raise ValueError(f"text_token_tags length {orig_len} out of range [1, {_cfg.MAX_TEXT_KEEP_TOKENS}]")
    if expected_len is not None and orig_len != int(expected_len):
        return None

    ranges = _cfg.token_tags_to_vision_ranges(tags)
    if not ranges:
        return None

    keep = [True] * orig_len
    for seg_idx, (r_start, r_len) in enumerate(ranges):
        src_mask = vlm_masks[min(seg_idx, len(vlm_masks) - 1)]
        flat = torch.as_tensor(src_mask, dtype=torch.float32).reshape(-1)
        if int(flat.numel()) == r_len:
            seg_keep = [bool(v > 0.5) for v in flat.tolist()]
        else:
            pooled = F.adaptive_max_pool1d(flat.view(1, 1, -1), r_len).view(-1)
            seg_keep = [bool(v > 0.5) for v in pooled.tolist()]
        if not any(seg_keep):
            seg_keep[0] = True
        for offset, flag in enumerate(seg_keep):
            keep[r_start + offset] = flag

    return {
        "orig_len": orig_len,
        "keep_mask_b64": _cfg.encode_keep_mask_b64(keep),
        "already_compacted": False,
    }


def _make_sdk_config(sdk_sel: Any, cfg: _cfg.ConditionSelectConfig, *, force_provider: str | None = None):
    cfg_cls = getattr(sdk_sel, "ConditionSelectConfig", None)
    if cfg_cls is None:
        return None
    kw = dict(
        enabled=cfg.enabled,
        provider=force_provider or cfg.provider,
        mode=cfg.mode,
        tau_m=cfg.tau_m,
        tau_r=cfg.tau_r,
        image_tau_r=cfg.image_tau_r,
        target_drop_ratio=cfg.target_drop_ratio,
        priority_lambda=cfg.priority_lambda,
        schedule_mode=cfg.schedule_mode,
        dense_tail_steps=cfg.dense_tail_steps,
        select_vlm_vision=cfg.select_vlm_vision,
        vlm_image_tau_scale=cfg.vlm_image_tau_scale,
        max_workers=cfg.max_workers,
    )
    if cfg.audio is not None:
        try:
            import inspect as _insp  # noqa: PLC0415

            if "audio" in _insp.signature(cfg_cls).parameters:
                if hasattr(cfg.audio, "to_dict") and callable(cfg.audio.to_dict):
                    kw["audio"] = cfg.audio.to_dict()
                else:
                    import dataclasses as _dc  # noqa: PLC0415

                    kw["audio"] = _dc.asdict(cfg.audio) if _dc.is_dataclass(cfg.audio) else cfg.audio
        except Exception:  # noqa: BLE001
            pass
    return cfg_cls(**kw)


def _compute_entry_mask(
    attachment: _cfg.CondSelectAttachment,
    orig_grid: tuple[int, int, int],
    px_src: Any,
    msk_src: Any,
    *,
    temporal_grid: tuple[int, int | None] | None,
):
    import torch  # noqa: PLC0415

    cfg = attachment.config
    if not cfg.enabled:
        keep_all = torch.ones(orig_grid, dtype=torch.bool)
        return keep_all, (keep_all.clone() if cfg.select_vlm_vision else None)
    sdk_sel, sdk_providers = _cfg._resolve_sdk_cond_select()
    use_custom = (cfg.provider == "custom_mask") or (msk_src is not None and px_src is None)
    if use_custom:
        if msk_src is None:
            raise ValueError(
                "qf_cond_select: custom_mask provider requires custom_keep_mask; latent fallback is forbidden"
            )
        cm_provider = CustomMaskProvider()
        aligned_vals = cm_provider.align_values(msk_src, orig_grid, temporal_grid=temporal_grid)
        if sdk_sel is not None and sdk_providers is not None and hasattr(sdk_providers, "CustomMaskProvider"):
            sdk_cfg = _make_sdk_config(sdk_sel, cfg, force_provider="custom_mask")
            if sdk_cfg is not None:
                entry = sdk_providers.CustomMaskProvider().compute_entry(
                    aligned_vals,
                    cond_index=0,
                    orig_grid=orig_grid,
                    config=sdk_cfg,
                    is_video=(int(orig_grid[0]) > 1),
                    temporal_grid=temporal_grid,
                )
                mask_tensor = torch.tensor(entry.keep_mask, dtype=torch.bool).reshape(orig_grid)
                return mask_tensor, mask_tensor
        mask_tensor = cm_provider.materialize_mask(aligned_vals, orig_grid, config=cfg)
        return mask_tensor, mask_tensor

    if px_src is None:
        raise ValueError(
            "qf_cond_select: reference_pixels (IMAGE) or custom_keep_mask (MASK) is required; latent fallback is forbidden"
        )
    if sdk_providers is not None and hasattr(sdk_providers, "NativeMacroblockProvider") and sdk_sel is not None:
        if not _qf_ycbcra.is_ycbcr420_provenance(px_src):
            sdk_cfg = _make_sdk_config(sdk_sel, cfg)
            if sdk_cfg is not None:
                sdk_provider = sdk_providers.NativeMacroblockProvider()
                px_sdk = px_src
                t_tok = int(orig_grid[0])
                eff_grid = temporal_grid
                if t_tok > 1 and eff_grid is not None:
                    luma_shape_t = _cfg._peek_frame_count(px_sdk)
                    if len(_cfg.frame_groups(luma_shape_t, eff_grid)) != t_tok:
                        eff_grid = None
                try:
                    entry = sdk_provider.compute_entry(
                        px_sdk,
                        cond_index=0,
                        orig_grid=orig_grid,
                        config=sdk_cfg,
                        is_video=(t_tok > 1),
                        temporal_grid=eff_grid,
                    )
                except AttributeError as exc:
                    if "motion_weight" in str(exc):
                        _cfg._log.warning(
                            "[qf_native] cond_select: incompatible sibling SDK (%s); falling back to local provider",
                            exc,
                        )
                        return NativeMacroblockProvider().compute_keep_mask(
                            px_src, orig_grid, cfg, temporal_grid=temporal_grid
                        )
                    raise
                keep_t = torch.tensor(entry.keep_mask, dtype=torch.bool).reshape(orig_grid)
                vlm_t = (
                    torch.tensor(entry.vlm_keep_mask, dtype=torch.bool).reshape(orig_grid)
                    if entry.vlm_keep_mask is not None
                    else None
                )
                return keep_t, vlm_t

    return NativeMacroblockProvider().compute_keep_mask(px_src, orig_grid, cfg, temporal_grid=temporal_grid)
