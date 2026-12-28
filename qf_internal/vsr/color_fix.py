"""L2 VSR common submodule `color_fix`."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from ..capi import abi_helpers as _cabi
import os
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

def _wavelet_blur_2d(
    img_nchw: Any,
    radius: int,
    torch_mod: Any,
    *,
    strict_dilations: bool = False,
) -> Any:
    """3x3 dilated binomial blur (strict_dilations=True skips small-image radius clamping)."""
    if strict_dilations:
        r = int(radius)
    else:
        h, w = int(img_nchw.shape[-2]), int(img_nchw.shape[-1])
        max_safe_r = max(0, min(h, w) - 1)
        r = min(int(radius), max_safe_r)
    if r <= 0:
        return img_nchw
    pad = (r, r, r, r)
    padded = torch_mod.nn.functional.pad(img_nchw, pad, mode="replicate")
    k_vals = [
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
        [2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0],
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
    ]
    c = int(img_nchw.shape[1])
    kernel = torch_mod.tensor(k_vals, device=img_nchw.device, dtype=img_nchw.dtype).view(1, 1, 3, 3)
    kernel = kernel.expand(c, 1, 3, 3).contiguous()
    return torch_mod.nn.functional.conv2d(padded, kernel, dilation=r, groups=c)


def _color_fix_frame_torch(
    src_hwc: Any,
    ref_hwc: Any,
    *,
    mode: str,
    luminance_weight: float,
    fidelity_blend: float,
    wavelet_levels: int,
    torch_mod: Any,
    strict_dilations: bool = False,
) -> Any:
    """Pure-PyTorch reference color_fix operating on a single [H, W, 3] frame in [0, 1]."""
    if mode == "none" or fidelity_blend == 0.0:
        return src_hwc.clone()
    src_f = src_hwc.float()
    ref_f = ref_hwc.to(device=src_f.device, dtype=torch_mod.float32) if _vabi._device_key(ref_hwc.device) != _vabi._device_key(src_f.device) else ref_hwc.float()
    eps = 1e-6

    if mode == "adain":
        s_mean = src_f.mean(dim=(0, 1), keepdim=True)
        s_std = src_f.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(eps)
        r_mean = ref_f.mean(dim=(0, 1), keepdim=True)
        r_std = ref_f.std(dim=(0, 1), unbiased=False, keepdim=True)
        corr = ((src_f - s_mean) / s_std) * r_std + r_mean
    else:
        # Wavelet low-frequency transfer (shared base for wavelet, lab, oklab)
        s_nchw = src_f.permute(2, 0, 1).unsqueeze(0)
        r_nchw = ref_f.permute(2, 0, 1).unsqueeze(0)
        if strict_dilations and mode == "wavelet":
            delta = r_nchw - s_nchw
            for lvl in range(wavelet_levels):
                delta = _wavelet_blur_2d(delta, 1 << lvl, torch_mod, strict_dilations=True)
            wav = (s_nchw + delta).squeeze(0).permute(1, 2, 0)
        else:
            s_cur, r_cur = s_nchw, r_nchw
            s_high = torch_mod.zeros_like(s_nchw)
            for lvl in range(wavelet_levels):
                radius = 1 << lvl
                s_low = _wavelet_blur_2d(s_cur, radius, torch_mod, strict_dilations=strict_dilations)
                r_low = _wavelet_blur_2d(r_cur, radius, torch_mod, strict_dilations=strict_dilations)
                s_high = s_high + (s_cur - s_low)
                s_cur, r_cur = s_low, r_low
            wav = (s_high + r_cur).squeeze(0).permute(1, 2, 0)
        if mode == "wavelet":
            corr = wav
        else:
            # Perceptual color-space statistical alignment: CIE L*a*b* (D65) vs OKLab (Ottosson).
            def _srgb_to_linear(c: Any) -> Any:
                c01 = c.clamp(0.0, 1.0)
                return torch_mod.where(c01 <= 0.04045, c01 / 12.92, ((c01 + 0.055) / 1.055).clamp_min(eps).pow(2.4))

            def _linear_to_srgb(c: Any) -> Any:
                c01 = c.clamp(0.0, 1.0)
                return torch_mod.where(c01 <= 0.0031308, c01 * 12.92, 1.055 * c01.clamp_min(eps).pow(1.0 / 2.4) - 0.055)

            def _to_perceptual(rgb: Any) -> Any:
                lin = _srgb_to_linear(rgb)
                r, g, b = lin[..., 0:1], lin[..., 1:2], lin[..., 2:3]
                if mode == "lab":
                    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
                    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
                    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
                    d3 = (6.0 / 29.0) ** 3
                    k = 1.0 / (3.0 * (6.0 / 29.0) ** 2)
                    def _f_xyz(t: Any) -> Any:
                        t_pos = t.clamp_min(0.0)
                        return torch_mod.where(t_pos > d3, t_pos.clamp_min(eps).pow(1.0 / 3.0), t_pos * k + (4.0 / 29.0))
                    fx, fy, fz = _f_xyz(x), _f_xyz(y), _f_xyz(z)
                    return torch_mod.cat((116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), dim=-1)
                l_c = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
                m_c = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
                s_c = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
                l_r = torch_mod.sign(l_c) * l_c.abs().clamp_min(eps).pow(1.0 / 3.0)
                m_r = torch_mod.sign(m_c) * m_c.abs().clamp_min(eps).pow(1.0 / 3.0)
                s_r = torch_mod.sign(s_c) * s_c.abs().clamp_min(eps).pow(1.0 / 3.0)
                return torch_mod.cat((
                    0.2104542553 * l_r + 0.7936177850 * m_r - 0.0040720468 * s_r,
                    1.9779984951 * l_r - 2.4285922050 * m_r + 0.4505937099 * s_r,
                    0.0259040371 * l_r + 0.7827717662 * m_r - 0.8086757660 * s_r,
                ), dim=-1)

            def _from_perceptual(cs: Any) -> Any:
                c0, c1, c2 = cs[..., 0:1], cs[..., 1:2], cs[..., 2:3]
                if mode == "lab":
                    fy = (c0 + 16.0) / 116.0
                    fx = fy + c1 / 500.0
                    fz = fy - c2 / 200.0
                    d = 6.0 / 29.0
                    def _finv(t: Any) -> Any:
                        return torch_mod.where(t > d, t.clamp_min(0.0).pow(3.0), 3.0 * d * d * (t - 4.0 / 29.0))
                    x = _finv(fx) * 0.95047
                    y = _finv(fy)
                    z = _finv(fz) * 1.08883
                    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
                    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
                    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
                    return _linear_to_srgb(torch_mod.cat((r, g, b), dim=-1))
                l_r = c0 + 0.3963377774 * c1 + 0.2158037573 * c2
                m_r = c0 - 0.1055613458 * c1 - 0.0638541728 * c2
                s_r = c0 - 0.0894841775 * c1 - 1.2914855480 * c2
                l_c = l_r * l_r * l_r
                m_c = m_r * m_r * m_r
                s_c = s_r * s_r * s_r
                r = 4.0767416621 * l_c - 3.3077115913 * m_c + 0.2309699292 * s_c
                g = -1.2684380046 * l_c + 2.6097574011 * m_c - 0.3413193965 * s_c
                b = -0.0041960863 * l_c - 0.7034186147 * m_c + 1.7076147010 * s_c
                return _linear_to_srgb(torch_mod.cat((r, g, b), dim=-1))

            s_cs = _to_perceptual(wav)
            r_cs = _to_perceptual(ref_f)
            s_l, s_ab = s_cs[..., 0:1], s_cs[..., 1:3]
            r_l, r_ab = r_cs[..., 0:1], r_cs[..., 1:3]
            ab_mean_s = s_ab.mean(dim=(0, 1), keepdim=True)
            ab_std_s = s_ab.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(eps)
            ab_mean_r = r_ab.mean(dim=(0, 1), keepdim=True)
            ab_std_r = r_ab.std(dim=(0, 1), unbiased=False, keepdim=True)
            adj_ab = ((s_ab - ab_mean_s) / ab_std_s) * ab_std_r + ab_mean_r
            l_mean_s = s_l.mean(dim=(0, 1), keepdim=True)
            l_std_s = s_l.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(eps)
            l_mean_r = r_l.mean(dim=(0, 1), keepdim=True)
            l_std_r = r_l.std(dim=(0, 1), unbiased=False, keepdim=True)
            matched_l = ((s_l - l_mean_s) / l_std_s) * l_std_r + l_mean_r
            adj_l = luminance_weight * s_l + (1.0 - luminance_weight) * matched_l
            corr = _from_perceptual(torch_mod.cat((adj_l, adj_ab), dim=-1))

    corr = corr.clamp(0.0, 1.0)
    out = src_f + float(fidelity_blend) * (corr - src_f)
    return out.clamp(0.0, 1.0).to(dtype=src_hwc.dtype)


def apply_vsr_color_fix_streaming(
    src_frames: Any,
    ref_frames: Any | None,
    *,
    mode: str = "lab",
    luminance_weight: float = 0.8,
    fidelity_blend: float = 1.0,
    wavelet_levels: int = 5,
    lib: Any = None,
    vae_ctx: Any = None,
    xfm_ctx: Any = None,
    torch_mod: Any = None,
    is_low_vram: bool = False,
    strict_dilations: bool = False,
) -> Any:
    """Run full-frame-assembled batched GPU (or streaming CPU) color correction across all frames."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    lim = _vabi.vsr_limits()
    abi = _vabi.vsr_abi()
    mode_enum = _vabi.color_mode_to_enum(mode)
    norm_mode = mode.strip().lower()
    lum_w = _vabi.validate_finite_range(luminance_weight, "luminance_weight", 0.0, 1.0)
    blend = _vabi.validate_finite_range(fidelity_blend, "fidelity_blend", 0.0, 1.0)
    if isinstance(wavelet_levels, bool) or not isinstance(wavelet_levels, int) or not (1 <= wavelet_levels <= lim.max_wavelet_levels):
        raise ValueError(f"wavelet_levels must be an int in [1, {lim.max_wavelet_levels}], got {wavelet_levels!r}")
    if not isinstance(src_frames, torch_mod.Tensor) or src_frames.ndim != 4 or int(src_frames.shape[-1]) != 3:
        raise ValueError("src_frames must be a 4D [F, H, W, 3] tensor for color_fix")
    if norm_mode != "none":
        if ref_frames is None or not isinstance(ref_frames, torch_mod.Tensor):
            raise ValueError("ref_frames [F, H, W, 3] is required when color_fix mode != 'none'")
        if tuple(ref_frames.shape) != tuple(src_frames.shape):
            raise ValueError(
                f"ref_frames shape {tuple(ref_frames.shape)} must match src_frames {tuple(src_frames.shape)}"
            )

    isfinite_fn = getattr(torch_mod, "isfinite", None)
    if callable(isfinite_fn):
        if not bool(isfinite_fn(src_frames).all().item()):
            raise ValueError("src_frames contains NaN or Inf values")
        if ref_frames is not None and not bool(isfinite_fn(ref_frames).all().item()):
            raise ValueError("ref_frames contains NaN or Inf values")

    if norm_mode == "none" or blend == 0.0:
        return src_frames.clone()

    n_frames, h, w, c = [int(d) for d in src_frames.shape]
    frame_elems = h * w * c
    elem_size = max(1, int(src_frames.element_size()))
    frame_bytes = frame_elems * elem_size
    out_frames = torch_mod.zeros_like(src_frames)

    # Guard against single-frame volumes exceeding QF_VSR_POST_MAX_ELEMENTS (256M) to prevent CA_VCF_VOL.
    # For strict_dilations=True, route small frames (<128) to exact PyTorch so un-clamped dilations hold.
    oversized_single_frame = frame_elems > lim.color_fix_max_elements
    strict_small_bypass = bool(strict_dilations) and (min(h, w) < int(lim.color_fix_strict_native_min_dim))
    use_native = (
        (lib is not None)
        and _vabi.has_vsr_capi(lib)
        and (not oversized_single_frame)
        and (not strict_small_bypass)
    )

    if use_native:
        raw_vae = getattr(vae_ctx, "vae", vae_ctx) if vae_ctx is not None else None
        raw_xfm = getattr(xfm_ctx, "xfm", xfm_ctx) if xfm_ctx is not None else None
        # include/qf_capi.h:770: vae_ctx and xfm_ctx are strictly mutually exclusive.
        active_ctx = vae_ctx if raw_vae is not None else xfm_ctx
        has_ctx = (raw_vae is not None) or (raw_xfm is not None)
        if has_ctx:
            target_device = _vabi._resolve_vsr_step_device(
                lib,
                active_ctx,
                src_frames.device,
                torch_mod,
                allow_cpu_fallback=True,
            )
        else:
            target_device = (
                torch_mod.device("cpu")
                if callable(getattr(torch_mod, "device", None))
                else src_frames.device
            )

        if getattr(target_device, "type", None) == "cuda" and not is_low_vram:
            max_by_elems = lim.color_fix_batch_elem_cap // max(1, frame_elems)
            max_by_vol = lim.color_fix_max_elements // max(1, frame_elems)
            max_by_bytes = lim.color_fix_batch_max_bytes // max(1, frame_bytes)
            f_batch = max(1, min(n_frames, max_by_elems, max_by_vol, max_by_bytes))
        else:
            f_batch = 1

        dtype_map = {
            torch_mod.float32: _qf_capi.QF_DTYPE_FP32,
            torch_mod.float16: _qf_capi.QF_DTYPE_FP16,
            torch_mod.bfloat16: _qf_capi.QF_DTYPE_BF16,
        }
        if src_frames.dtype not in dtype_map:
            raise ValueError(f"Unsupported tensor dtype for qf_vsr_color_fix: {src_frames.dtype}")
        qf_dt = dtype_map[src_frames.dtype]

        for f0 in range(0, n_frames, f_batch):
            f1 = min(n_frames, f0 + f_batch)
            cur_f = f1 - f0
            src_chunk = src_frames[f0:f1]
            if _vabi._device_key(src_chunk.device) != _vabi._device_key(target_device):
                src_chunk = src_chunk.to(device=target_device)
            src_chunk = src_chunk.contiguous()

            ref_chunk = None
            if ref_frames is not None:
                ref_chunk = ref_frames[f0:f1]
                if _vabi._device_key(ref_chunk.device) != _vabi._device_key(target_device):
                    ref_chunk = ref_chunk.to(device=target_device)
                ref_chunk = ref_chunk.contiguous()

            dst_chunk = torch_mod.zeros_like(src_chunk)
            p = lib.qf_default_vsr_color_fix_params()
            p.struct_size = _cabi.sizeof(_vabi.QFVsrColorFixParams)
            p.vae_ctx = raw_vae
            p.xfm_ctx = None if raw_vae is not None else raw_xfm
            p.src_frames = int(src_chunk.data_ptr())
            p.src_frames_bytes = int(src_chunk.numel()) * int(src_chunk.element_size())
            if ref_chunk is not None:
                p.ref_frames = int(ref_chunk.data_ptr())
                p.ref_frames_bytes = int(ref_chunk.numel()) * int(ref_chunk.element_size())
            else:
                p.ref_frames = None
                p.ref_frames_bytes = 0
            p.dst_frames = int(dst_chunk.data_ptr())
            p.dst_frames_cap = int(dst_chunk.numel()) * int(dst_chunk.element_size())
            # [B=1, F=cur_f, H, W, C=3] BTHWC
            p.dims = _vabi._DIM5(1, cur_f, h, w, c)
            p.dtype = qf_dt
            p.color_space = 1  # RGB_01
            p.mode = mode_enum
            p.luminance_weight = lum_w
            p.fidelity_blend = blend
            p.wavelet_levels = wavelet_levels
            flags = abi.color_flag_layout_bthwc
            if getattr(src_chunk.device, "type", None) == "cpu":
                flags |= abi.color_flag_src_is_host
            if getattr(dst_chunk.device, "type", None) == "cpu":
                flags |= abi.color_flag_dst_is_host
            if ref_chunk is None or getattr(ref_chunk.device, "type", None) == "cpu":
                flags |= abi.color_flag_ref_is_host
            p.flags = flags
            if hasattr(p, "producer_stream"):
                p.producer_stream = _vabi._cuda_stream_ptr(target_device, torch_mod)
            st = int(lib.qf_vsr_color_fix(_cabi.byref(p)))
            if st != _qf_capi.QF_OK:
                raise RuntimeError(_vabi._format_capi_error(lib, f"qf_vsr_color_fix on frames [{f0}:{f1})", st))
            if _vabi._device_key(dst_chunk.device) != _vabi._device_key(out_frames.device):
                out_frames[f0:f1] = dst_chunk.to(device=out_frames.device)
            else:
                out_frames[f0:f1] = dst_chunk
            del src_chunk, ref_chunk, dst_chunk
        return out_frames

    for f_idx in range(n_frames):
        src_one = src_frames[f_idx : f_idx + 1].contiguous()
        ref_one = ref_frames[f_idx : f_idx + 1].contiguous() if ref_frames is not None else None
        out_frames[f_idx] = _color_fix_frame_torch(
            src_one[0],
            ref_one[0],
            mode=norm_mode,
            luminance_weight=lum_w,
            fidelity_blend=blend,
            wavelet_levels=wavelet_levels,
            torch_mod=torch_mod,
            strict_dilations=bool(strict_dilations),
        )
    return out_frames


def split_rgb_alpha(
    images: Any,
    *,
    torch_mod: Any = None,
    min_dim: int | None = None,
    require_tensor_type: bool = False,
    require_float: bool = False,
    return_original_rgb: bool = False,
) -> tuple[Any, Any | None]:
    """Validate ComfyUI IMAGE [N, H, W, C] (C in {3, 4}), returning ``(rgb, alpha_or_None)``."""
    if require_tensor_type or require_float:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
    if require_tensor_type:
        if not isinstance(images, torch_mod.Tensor):
            raise ValueError(f"images must be a torch.Tensor, got {type(images).__name__}")
    elif images is None or not hasattr(images, "shape"):
        raise ValueError("images input must be a ComfyUI IMAGE tensor [F, H, W, C]")
    if len(images.shape) != 4:
        raise ValueError(f"images must be 4D [N, H, W, C], got {len(images.shape)}D {tuple(images.shape)}")
    n, h, w, c = [int(d) for d in images.shape]
    if n < 1 or (min_dim is not None and (h < min_dim or w < min_dim)):
        raise ValueError(
            f"images shape {tuple(images.shape)} must have N >= 1 and H, W >= {min_dim or 1}"
        )
    if c not in (3, 4):
        raise ValueError(f"images must have 3 (RGB) or 4 (RGBA) channels, got {c}")
    if require_float and not images.is_floating_point():
        raise ValueError(f"images must be floating-point, got {images.dtype}")
    if c == 3:
        return (images if return_original_rgb else images[..., :3]), None
    alpha = images[..., 3:] if return_original_rgb else images[..., 3:4]
    return images[..., :3], alpha


def validate_vsr_images(images: Any, *, min_dim: int = 16, torch_mod: Any = None) -> tuple[Any, Any | None]:
    """Validate ComfyUI IMAGE [N, H, W, C] (C in {3, 4}), returning ``(rgb, alpha_or_None)``."""
    return split_rgb_alpha(
        images,
        torch_mod=torch_mod,
        min_dim=min_dim,
        require_tensor_type=True,
        require_float=True,
    )


def resize_alpha_like(alpha: Any, out_h: int, out_w: int, *, torch_mod: Any = None) -> Any:
    """Upscale RGBA alpha channel cleanly via bicubic interpolation with [0, 1] clamping."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    a_nchw = alpha.permute(0, 3, 1, 2).float()
    resized = torch_mod.nn.functional.interpolate(
        a_nchw,
        size=(int(out_h), int(out_w)),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)
    return resized.permute(0, 2, 3, 1).to(dtype=alpha.dtype)


def passthrough_vsr_audio(
    audio: Any,
    *,
    expected_frames: int,
    actual_frames: int,
    validate_mapping: bool = False,
) -> Any:
    """Enforce exact frame-count audio/video sync parity and pass AUDIO through losslessly."""
    if audio is not None and validate_mapping:
        if not isinstance(audio, Mapping) or "waveform" not in audio or "sample_rate" not in audio:
            raise ValueError("AUDIO input must be a mapping containing 'waveform' and 'sample_rate'")
    if actual_frames != expected_frames:
        raise ValueError(
            f"Audio/video frame-count mismatch after upscale: expected {expected_frames} frame(s), "
            f"got {actual_frames}"
        )
    if audio is not None and validate_mapping:
        return {"waveform": audio["waveform"], "sample_rate": int(audio["sample_rate"])}
    return audio


def resize_reference_frames(
    rgb: Any,
    out_h: int,
    out_w: int,
    *,
    device: Any = None,
    torch_mod: Any = None,
) -> Any:
    """Bicubic-resize input frames to target resolution as color_fix reference (GPU-accelerated when available)."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    target_h = int(out_h)
    target_w = int(out_w)
    if device is not None and getattr(device, "type", None) == "cuda" and _vabi._device_key(rgb.device) != _vabi._device_key(device):
        lim = _vabi.vsr_limits()
        n_frames = int(rgb.shape[0])
        ch = int(rgb.shape[-1])
        frame_bytes = target_h * target_w * ch * max(1, int(rgb.element_size()))
        total_bytes = n_frames * frame_bytes
        if total_bytes <= lim.color_fix_batch_max_bytes:
            nchw = rgb.to(device=device, dtype=torch_mod.float32).permute(0, 3, 1, 2)
            resized = torch_mod.nn.functional.interpolate(
                nchw,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
            return resized.permute(0, 2, 3, 1).to(dtype=rgb.dtype).contiguous()
        f_chunk = max(1, lim.color_fix_batch_max_bytes // max(1, frame_bytes))
        out = torch_mod.empty((n_frames, target_h, target_w, ch), device=rgb.device, dtype=rgb.dtype)
        for f0 in range(0, n_frames, f_chunk):
            f1 = min(n_frames, f0 + f_chunk)
            nchw = rgb[f0:f1].to(device=device, dtype=torch_mod.float32).permute(0, 3, 1, 2)
            resized = torch_mod.nn.functional.interpolate(
                nchw,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
            out[f0:f1] = resized.permute(0, 2, 3, 1).to(device=rgb.device, dtype=rgb.dtype)
        return out
    nchw = rgb.permute(0, 3, 1, 2).float()
    resized = torch_mod.nn.functional.interpolate(
        nchw,
        size=(target_h, target_w),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)
    return resized.permute(0, 2, 3, 1).to(dtype=rgb.dtype)


# ── Safetensors Header Inspection & Shared Pipeline Helpers ──────────────────


def sniff_safetensors_header(path: str | os.PathLike[str]) -> tuple[list[str], dict[str, list[int]]]:
    """Safely read safetensors JSON header returning ``(tensor_keys, shape_map)`` without loading weights."""
    lim = _vabi.vsr_limits()
    raw_path = os.fspath(path)
    fh, file_size = _qfh._open_regular_safetensors(raw_path)  # noqa: SLF001
    try:
        if file_size < 8:
            return [], {}
        tensors, _meta, _ds = _qfh.read_safetensors_header_entries(  # noqa: SLF001
            fh, file_size, path=raw_path, max_bytes=lim.max_safetensors_header_bytes
        )
    finally:
        fh.close()
    keys = list(tensors.keys())
    shapes = {k: list(info["shape"]) for k, info in tensors.items()}
    return keys, shapes


def _match_any_tensor_hint(key: str, hints: Sequence[str]) -> bool:
    for h in hints:
        if key == h or key.startswith(f"{h}.") or h in key:
            return True
    return False
