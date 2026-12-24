"""4-channel neutral-gray alpha-premultiplied YCbCrA DCT energy & 4:2:0 compact video provenance (L1).

Implements Sec.4.4 of Track 3 v2.2:
  - `YCbCrA` energy: neutral-gray alpha premultiplication + BT.601 Y + 0.5*(Cb+Cr) + A DCT energy.
  - Dual-format compact CPU provenance:
      * T == 1 (images): full 4-ch `uint8 [1, H, W, C]` (`C in {1, 3, 4}`).
      * T > 1 (video): 4:2:0 compact `Y [T, H, W, 1]` + 2x2-subsampled `CbCr [T, H//2, W//2, 2]` (1.5 B/px).
  - O(1) 2D image latent `content_fp` (1024-sample strided gather + blake2b 16B digest).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

_ALPHA_NEUTRAL_GRAY = 127.5
_CHROMA_ENERGY_WEIGHT = 0.5
_BT601_KR = 0.299
_BT601_KG = 0.587
_BT601_KB = 0.114
_BT601_CB_R = -0.168736
_BT601_CB_G = -0.331264
_BT601_CB_B = 0.5
_BT601_CR_R = 0.5
_BT601_CR_G = -0.418688
_BT601_CR_B = -0.081312
_CHROMA_BIAS = 128.0
_IMG_FP_SAMPLE_COUNT = 1024
_IMG_FP_DIGEST_BYTES = 16
_PROV_420_TAG = "ycbcr420"


def is_ycbcr420_provenance(obj: Any) -> bool:
    return isinstance(obj, tuple) and len(obj) == 3 and obj[0] == _PROV_420_TAG


def provenance_pixel_hw(px_src: Any) -> tuple[int, int] | None:
    """Return `(H, W)` pixel dimensions of a provenance payload or raw pixel tensor/array."""
    if px_src is None:
        return None
    if is_ycbcr420_provenance(px_src):
        luma = px_src[1]
        if hasattr(luma, "shape") and len(luma.shape) >= 3:
            return int(luma.shape[-3]), int(luma.shape[-2])
        return None
    shape = getattr(px_src, "shape", None)
    if shape is None:
        return None
    if len(shape) == 4:
        # [T, H, W, C] or [B, H, W, C]
        if int(shape[-1]) in (1, 3, 4):
            return int(shape[1]), int(shape[2])
        return int(shape[2]), int(shape[3])
    if len(shape) == 3:
        if int(shape[-1]) in (1, 3, 4):
            return int(shape[0]), int(shape[1])
        return int(shape[1]), int(shape[2])
    return None


def compute_image_latent_fingerprint(tensor: Any) -> bytes | None:
    """O(1) 2D image latent fingerprint: 1024-sample strided gather + blake2b 16-byte digest."""
    import torch  # noqa: PLC0415

    if not torch.is_tensor(tensor):
        return None
    if getattr(tensor, "is_meta", False) or tensor.layout != torch.strided:
        return None
    if not tensor.dtype.is_floating_point:
        return None
    if int(tensor.ndim) not in (4, 5):
        return None
    if int(tensor.ndim) == 5 and int(tensor.shape[2]) != 1:
        return None
    numel = int(tensor.numel())
    if numel <= 0:
        return None
    with torch.no_grad():
        flat = tensor.detach().reshape(-1)
        if numel <= _IMG_FP_SAMPLE_COUNT:
            sample = flat
        else:
            step = max(1, numel // _IMG_FP_SAMPLE_COUNT)
            sample = flat[::step][:_IMG_FP_SAMPLE_COUNT]
        cpu_f32 = sample.to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(cpu_f32).all().item()):
            return None
        if float(cpu_f32.max().item() - cpu_f32.min().item()) <= 0.0:
            return None
        h = hashlib.blake2b(digest_size=_IMG_FP_DIGEST_BYTES)
        h.update(repr(tuple(int(d) for d in tensor.shape)).encode("ascii"))
        h.update(cpu_f32.numpy().tobytes())
        return h.digest()


def _to_u8_scale_np(arr: Any, scale_mode: str) -> Any:
    import numpy as np  # noqa: PLC0415

    f = arr.astype(np.float32, copy=False)
    if scale_mode in ("zero_one", "unit_01"):
        return np.clip(f, 0.0, 1.0) * 255.0
    if scale_mode in ("neg1_pos1", "signed_11"):
        return np.clip((f + 1.0) * 0.5, 0.0, 1.0) * 255.0
    return np.clip(f, 0.0, 255.0)


def extract_ycbcra_planes_np(frames_thwc: Any, scale_mode: str = "u8") -> tuple[Any, Any | None, Any | None, Any | None]:
    """Convert [T, H, W, C] (`C in {1, 3, 4}`) to float32 `(Y, Cb, Cr, A)` planes in `[0, 255]`.

    Applies neutral-gray alpha premultiplication when `C == 4` so white-on-transparent and
    dirty `A=0` RGB pixels never lose contours or inject false texture.
    """
    import numpy as np  # noqa: PLC0415

    arr = _to_u8_scale_np(frames_thwc, scale_mode)
    c = int(arr.shape[-1])
    if c == 1:
        return arr[..., 0], None, None, None
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    a_plane = None
    if c == 4:
        a_plane = arr[..., 3]
        alpha = np.clip(a_plane / 255.0, 0.0, 1.0)
        one_minus_a = 1.0 - alpha
        r = alpha * r + one_minus_a * _ALPHA_NEUTRAL_GRAY
        g = alpha * g + one_minus_a * _ALPHA_NEUTRAL_GRAY
        b = alpha * b + one_minus_a * _ALPHA_NEUTRAL_GRAY
    y = _BT601_KR * r + _BT601_KG * g + _BT601_KB * b
    cb = _CHROMA_BIAS + _BT601_CB_R * (r - b) + _BT601_CB_G * (g - b)
    cr = _CHROMA_BIAS + _BT601_CR_G * (g - r) + _BT601_CR_B * (b - r)
    return y, cb, cr, a_plane


def extract_compact_provenance_cpu(
    pixels: Any,
    *,
    max_entry_bytes: int,
    prescan_scale_fn: Any,
) -> tuple[Any, int] | None:
    """Extract dual-format compact CPU provenance payload and exact byte count.

    - `T == 1` (images): `uint8 [1, H, W, C]` (`C in {1, 3, 4}`) preserving full RGBA!
    - `T > 1` (videos): `("ycbcr420", luma_u8 [T, H, W, 1], cbcr_u8 [T, H2, W2, 2])` (`1.5 B/px`!).
    """
    import torch  # noqa: PLC0415

    if not torch.is_tensor(pixels) or int(pixels.ndim) != 4:
        return None
    t_eff, h_crop, w_crop, c_in = (int(d) for d in pixels.shape)
    if t_eff <= 0 or h_crop <= 0 or w_crop <= 0 or c_in not in (1, 3, 4):
        return None

    scale_mode = prescan_scale_fn(pixels.detach())
    with torch.no_grad():
        if t_eff == 1:
            nbytes = t_eff * h_crop * w_crop * c_in
            if nbytes > max_entry_bytes:
                return None
            src = pixels.detach()
            if src.dtype == torch.uint8:
                dst = src.to(device="cpu", dtype=torch.uint8).contiguous()
                if dst.data_ptr() == src.data_ptr():
                    dst = dst.clone()
            else:
                f = src.to(device="cpu", dtype=torch.float32)
                if scale_mode in ("zero_one", "unit_01"):
                    f = torch.clamp(f, 0.0, 1.0) * 255.0
                elif scale_mode in ("neg1_pos1", "signed_11"):
                    f = torch.clamp((f + 1.0) * 0.5, 0.0, 1.0) * 255.0
                dst = torch.clamp(torch.round(f), 0.0, 255.0).to(dtype=torch.uint8).contiguous()
            return dst, int(dst.numel())

        # T > 1: 4:2:0 compact Y [T, H, W, 1] + 2x2-subsampled CbCr [T, H2, W2, 2] (1.5 B/px)
        # Vectorized <= 32 MiB chunked BLAS np.dot + 2x2 downsample (faster than v0.0.24 Y-only!).
        import os as _os  # noqa: PLC0415
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        h2 = max(1, h_crop // 2)
        w2 = max(1, w_crop // 2)
        nbytes = t_eff * (h_crop * w_crop + 2 * h2 * w2)
        if nbytes > max_entry_bytes:
            return None
        luma_u8 = torch.empty((t_eff, h_crop, w_crop, 1), dtype=torch.uint8, device="cpu")
        cbcr_u8 = torch.empty((t_eff, h2, w2, 2), dtype=torch.uint8, device="cpu")
        luma_np = luma_u8.numpy()
        cbcr_np = cbcr_u8.numpy()
        src = pixels.detach()
        src_is_cpu = getattr(getattr(src, "device", None), "type", "cpu") == "cpu"
        chunk_budget = 32 * 1024 * 1024
        frame_f32_bytes = max(1, h_crop * w_crop * c_in * 4)
        step_t = max(1, chunk_budget // frame_f32_bytes)
        hh = h2 * 2
        ww = w2 * 2
        can_2x2 = (h_crop >= 2 and w_crop >= 2)

        is_unit01 = scale_mode in ("zero_one", "unit_01")
        is_neg11 = scale_mode in ("neg1_pos1", "signed_11")
        rgb_scale = 255.0 if is_unit01 else (127.5 if is_neg11 else 1.0)
        wy = np.array(
            [_BT601_KR * rgb_scale, _BT601_KG * rgb_scale, _BT601_KB * rgb_scale],
            dtype=np.float32,
        )
        wcbcr = np.array(
            [
                [_BT601_CB_R * rgb_scale, _BT601_CR_R * rgb_scale],
                [_BT601_CB_G * rgb_scale, _BT601_CR_G * rgb_scale],
                [_BT601_CB_B * rgb_scale, _BT601_CR_B * rgb_scale],
            ],
            dtype=np.float32,
        )
        y_bias = np.float32(127.5 if is_neg11 else 0.0)
        cbcr_bias = np.float32(_CHROMA_BIAS)

        def _process_chunk(bounds: tuple[int, int]) -> None:
            t0, t1 = bounds
            fr = src[t0:t1].to(device="cpu", dtype=torch.float32).numpy()
            if c_in == 1:
                ch0 = fr[..., 0]
                if is_unit01:
                    y = np.clip(ch0, 0.0, 1.0) * np.float32(255.0)
                elif is_neg11:
                    y = (np.clip(ch0, -1.0, 1.0) + np.float32(1.0)) * np.float32(127.5)
                else:
                    y = np.clip(ch0, 0.0, 255.0)
                np.rint(y, out=y)
                np.clip(y, 0.0, 255.0, out=y)
                luma_np[t0:t1, :, :, 0] = y
                cbcr_np[t0:t1] = int(_CHROMA_BIAS)
                return

            if c_in == 4:
                if is_unit01:
                    fr = np.clip(fr, 0.0, 1.0)
                    alp = fr[..., 3:4]
                    rgb = fr[..., :3] * alp + (np.float32(1.0) - alp) * np.float32(0.5)
                elif is_neg11:
                    fr = np.clip(fr, -1.0, 1.0)
                    alp = (fr[..., 3:4] + np.float32(1.0)) * np.float32(0.5)
                    rgb = fr[..., :3] * alp
                else:
                    fr = np.clip(fr, 0.0, 255.0)
                    alp = fr[..., 3:4] * np.float32(1.0 / 255.0)
                    rgb = fr[..., :3] * alp + (np.float32(1.0) - alp) * np.float32(_ALPHA_NEUTRAL_GRAY)
            else:
                if is_unit01:
                    rgb = np.clip(fr, 0.0, 1.0)
                elif is_neg11:
                    rgb = np.clip(fr, -1.0, 1.0)
                else:
                    rgb = np.clip(fr, 0.0, 255.0)

            y = np.dot(rgb, wy)
            if y_bias != 0.0:
                y += y_bias
            np.rint(y, out=y)
            np.clip(y, 0.0, 255.0, out=y)
            luma_np[t0:t1, :, :, 0] = y

            if can_2x2:
                sub = np.float32(0.25) * (
                    rgb[:, 0:hh:2, 0:ww:2]
                    + rgb[:, 1:hh:2, 0:ww:2]
                    + rgb[:, 0:hh:2, 1:ww:2]
                    + rgb[:, 1:hh:2, 1:ww:2]
                )
            else:
                sub = rgb[:, :h2, :w2, :]
            cc = np.dot(sub, wcbcr)
            cc += cbcr_bias
            np.rint(cc, out=cc)
            np.clip(cc, 0.0, 255.0, out=cc)
            cbcr_np[t0:t1] = cc

        ranges = [(t0, min(t_eff, t0 + step_t)) for t0 in range(0, t_eff, step_t)]
        if src_is_cpu and len(ranges) > 1:
            n_workers = min(4, _os.cpu_count() or 1, len(ranges))
            if n_workers > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    list(pool.map(_process_chunk, ranges))
            else:
                for rng in ranges:
                    _process_chunk(rng)
        else:
            for rng in ranges:
                _process_chunk(rng)
        return (_PROV_420_TAG, luma_u8, cbcr_u8), int(luma_u8.numel() + cbcr_u8.numel())


def compute_plane_dct_res_energy_np(plane_thw: Any, h_tok: int, w_tok: int, dct8: Any, deadzone: float = 0.0) -> Any:
    """Compute per-16x16-macroblock intra-predicted DCT residual sum (256-px units) on [T, H, W]."""
    import numpy as np  # noqa: PLC0415

    t_len, orig_h, orig_w = (int(d) for d in plane_thw.shape)
    mb = 16
    bs = 8
    target_h = ((orig_h + mb - 1) // mb) * mb
    target_w = ((orig_w + mb - 1) // mb) * mb
    if int(h_tok) * 2 * mb >= orig_h and (int(h_tok) * 2 * mb - orig_h) < 2 * mb:
        target_h = int(h_tok) * 2 * mb
    if int(w_tok) * 2 * mb >= orig_w and (int(w_tok) * 2 * mb - orig_w) < 2 * mb:
        target_w = int(w_tok) * 2 * mb
    mb_h = target_h // mb
    mb_w = target_w // mb
    if float(plane_thw.max() - plane_thw.min()) <= 1e-6:
        return np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    pad_h = max(0, target_h - orig_h)
    pad_w = max(0, target_w - orig_w)
    mode_h = "reflect" if (orig_h > 1 and pad_h < orig_h) else "edge"
    mode_w = "reflect" if (orig_w > 1 and pad_w < orig_w) else "edge"
    padded = plane_thw
    if pad_h > 0:
        padded = np.pad(padded, ((0, 0), (0, pad_h), (0, 0)), mode=mode_h)
    if pad_w > 0:
        padded = np.pad(padded, ((0, 0), (0, 0), (0, pad_w)), mode=mode_w)
    padded = np.ascontiguousarray(padded, dtype=np.float32)

    out = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    inf_val = np.float32(1e30)
    iy, ix = np.ogrid[:mb_h, :mb_w]
    for t_idx in range(t_len):
        blocks = padded[t_idx].reshape(mb_h, mb, mb_w, mb).transpose(0, 2, 1, 3)
        top_border = np.empty((mb_h, mb_w, 1, mb), dtype=np.float32)
        left_border = np.empty((mb_h, mb_w, mb, 1), dtype=np.float32)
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
        res_dc = blocks - np.broadcast_to(dc_val, blocks.shape)
        res_v = blocks - np.broadcast_to(top_border, blocks.shape)
        res_h = blocks - np.broadcast_to(left_border, blocks.shape)
        res_p = blocks - 0.5 * (np.broadcast_to(top_border, blocks.shape) + np.broadcast_to(left_border, blocks.shape))
        sad_dc = np.abs(res_dc).sum(axis=(-2, -1))
        sad_v = np.abs(res_v).sum(axis=(-2, -1))
        sad_h = np.abs(res_h).sum(axis=(-2, -1))
        sad_p = np.abs(res_p).sum(axis=(-2, -1))
        sad_v[0, :] = inf_val
        sad_h[:, 0] = inf_val
        sad_p[0, :] = inf_val
        sad_p[:, 0] = inf_val
        best_mode = np.argmin(np.stack([sad_dc, sad_v, sad_h, sad_p], axis=0), axis=0)
        best_res = np.stack([res_dc, res_v, res_h, res_p], axis=0)[best_mode, iy, ix]
        sub = best_res.reshape(mb_h, mb_w, 2, bs, 2, bs).transpose(0, 1, 2, 4, 3, 5)
        coeff = np.matmul(np.matmul(dct8, sub), dct8.T)
        if deadzone > 0.0:
            kept = np.abs(coeff) > float(deadzone)
            coeff_q = np.where(kept, coeff, 0.0)
            any_coded = kept.any(axis=(2, 3, 4, 5))
            recon = np.matmul(np.matmul(dct8.T, coeff_q), dct8)
            r_sum = np.abs(recon).sum(axis=(2, 3, 4, 5), dtype=np.float64).astype(np.float32)
            out[t_idx] = np.where(any_coded, r_sum, np.float32(0.0))
        else:
            recon = np.matmul(np.matmul(dct8.T, coeff), dct8)
            out[t_idx] = np.abs(recon).sum(axis=(2, 3, 4, 5), dtype=np.float64).astype(np.float32)
    return out


def upsample_cbcr420_to_hw(cbcr_u8: Any, h_out: int, w_out: int) -> tuple[Any, Any]:
    """Nearest 2x2 upsample of [T, H2, W2, 2] CbCr plane to float32 `(Cb [T,H,W], Cr [T,H,W])`."""
    import numpy as np  # noqa: PLC0415

    cb = np.repeat(np.repeat(cbcr_u8[..., 0].astype(np.float32), 2, axis=1), 2, axis=2)
    cr = np.repeat(np.repeat(cbcr_u8[..., 1].astype(np.float32), 2, axis=1), 2, axis=2)
    if cb.shape[1] < h_out:
        cb = np.pad(cb, ((0, 0), (0, h_out - cb.shape[1]), (0, 0)), mode="edge")
        cr = np.pad(cr, ((0, 0), (0, h_out - cr.shape[1]), (0, 0)), mode="edge")
    if cb.shape[2] < w_out:
        cb = np.pad(cb, ((0, 0), (0, 0), (0, w_out - cb.shape[2])), mode="edge")
        cr = np.pad(cr, ((0, 0), (0, 0), (0, w_out - cr.shape[2])), mode="edge")
    return cb[:, :h_out, :w_out], cr[:, :h_out, :w_out]
