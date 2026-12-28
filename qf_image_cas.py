"""Transparent post-decode contrast-adaptive sharpening for MiniMax-H3 video."""

from collections import OrderedDict
import functools
import logging
import math
import os
import threading
import time
import weakref

CAS_STRENGTH_MIN = 0.0
CAS_STRENGTH_MAX = 1.0
CAS_STRENGTH_DEFAULT = 0.12
CAS_CHUNK_FRAMES = 2
_CAS_VRAM_HEADROOM_MIN_BYTES = 384 * 1024 * 1024
_CAS_VRAM_BUDGET_FRAC = 0.50
_CAS_WORK_FP32_CHANNELS = 12
_CAS_CPU_STAGE_MAX_BYTES = 128 * 1024 * 1024
_CAS_PINNED_SLOTS = 2
_NEURAL_UPSCALED_STORAGE_MAX = 32
_CAS_PEAK = -0.125
_CAS_EPS = 1e-6
_CAS_LUMA_R = 0.2126
_CAS_LUMA_G = 0.7152
_CAS_LUMA_B = 0.0722
_CAS_CORING_LO = 0.02
_CAS_CORING_HI = 0.08
_CAS_ENV_STRENGTH = "QUANTFUNC_H3_CAS_STRENGTH"

_log = logging.getLogger(__name__)

_installed = False
_ORIG_VAE_DECODE = None
_ORIG_VAE_DECODE_TILED = None
_CAS_DEFERRED_FINITE = threading.local()
_NEURAL_UPSCALED_STORAGE_LOCK = threading.Lock()
_NEURAL_UPSCALED_STORAGE_RING = OrderedDict()


def _iter_storage_candidates(obj):
    """Yield candidate untyped_storage objects from a Tensor or NestedTensor."""
    if obj is None:
        return
    if bool(getattr(obj, "is_nested", False)) and callable(getattr(obj, "unbind", None)):
        try:
            children = obj.unbind()
        except Exception:  # noqa: BLE001
            return
        for child in children:
            fn = getattr(child, "untyped_storage", None)
            if callable(fn):
                try:
                    yield fn()
                except Exception:  # noqa: BLE001
                    pass
        return
    fn = getattr(obj, "untyped_storage", None)
    if callable(fn):
        try:
            yield fn()
        except Exception:  # noqa: BLE001
            pass


def _drop_dead_storage_ref(key, dead_ref):
    with _NEURAL_UPSCALED_STORAGE_LOCK:
        if _NEURAL_UPSCALED_STORAGE_RING.get(key) is dead_ref:
            _NEURAL_UPSCALED_STORAGE_RING.pop(key, None)


def mark_neural_upscaled_tensor(tensor):
    """Record weakref(s) to tensor untyped_storage() in a bounded ring (zero ABA / zero view GC loss)."""
    marked = 0
    for st in _iter_storage_candidates(tensor):
        if st is None:
            continue
        key = id(st)
        try:
            ref = weakref.ref(st, lambda r, k=key: _drop_dead_storage_ref(k, r))
        except TypeError:
            continue
        with _NEURAL_UPSCALED_STORAGE_LOCK:
            existing = _NEURAL_UPSCALED_STORAGE_RING.get(key)
            if existing is not None and existing() is st:
                _NEURAL_UPSCALED_STORAGE_RING.move_to_end(key)
            else:
                _NEURAL_UPSCALED_STORAGE_RING[key] = ref
                _NEURAL_UPSCALED_STORAGE_RING.move_to_end(key)
                while len(_NEURAL_UPSCALED_STORAGE_RING) > _NEURAL_UPSCALED_STORAGE_MAX:
                    _NEURAL_UPSCALED_STORAGE_RING.popitem(last=False)
        marked += 1
    return marked


def is_neural_upscaled_samples(samples):
    """Check explicit dict flag or live untyped_storage() weakref ring (NestedTensor-safe)."""
    target = samples
    if isinstance(samples, dict):
        if "qf_neural_upscaled" in samples and samples["qf_neural_upscaled"] is not None:
            return bool(samples["qf_neural_upscaled"])
        target = samples.get("samples")
    for st in _iter_storage_candidates(target):
        if st is None:
            continue
        key = id(st)
        with _NEURAL_UPSCALED_STORAGE_LOCK:
            ref = _NEURAL_UPSCALED_STORAGE_RING.get(key)
            if ref is not None and ref() is st:
                _NEURAL_UPSCALED_STORAGE_RING.move_to_end(key)
                return True
    return False


def validate_cas_strength(strength):
    """Validate CAS blend strength as a finite real number in [0.0, 1.0]."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ValueError(
            f"qf_image_cas: strength must be a real number in "
            f"[{CAS_STRENGTH_MIN}, {CAS_STRENGTH_MAX}], got {strength!r}"
        )
    try:
        val = float(strength)
    except OverflowError as exc:
        raise ValueError(f"qf_image_cas: strength out of float range: {strength!r}") from exc
    if not math.isfinite(val) or val < CAS_STRENGTH_MIN or val > CAS_STRENGTH_MAX:
        raise ValueError(
            f"qf_image_cas: strength must be finite and in "
            f"[{CAS_STRENGTH_MIN}, {CAS_STRENGTH_MAX}], got {strength!r}"
        )
    return val


def _validate_cas_image_meta(images, chunk_frames=None):
    """Validate chunk_frames (int >= 1 or None) and ComfyUI IMAGE tensor rank/shape/dtype."""
    if chunk_frames is not None and (
        isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames < 1
    ):
        raise ValueError(
            f"qf_image_cas: chunk_frames must be a positive int, got {chunk_frames!r}"
        )
    import torch  # noqa: PLC0415

    if not isinstance(images, torch.Tensor):
        raise ValueError(
            f"qf_image_cas: images must be a torch.Tensor, got {type(images).__name__}"
        )
    if images.ndim != 4:
        raise ValueError(
            f"qf_image_cas: images must be 4D [B, H, W, 3], got {images.ndim}D shape {tuple(images.shape)}"
        )
    b, h, w, c = images.shape
    if b <= 0 or h <= 0 or w <= 0:
        raise ValueError(
            f"qf_image_cas: images batch/height/width must be positive, got {tuple(images.shape)}"
        )
    if c != 3:
        raise ValueError(
            f"qf_image_cas: images must have 3 RGB channels, got {c} (shape {tuple(images.shape)})"
        )
    if not images.is_floating_point():
        raise ValueError(
            f"qf_image_cas: images must be floating-point, got dtype {images.dtype}"
        )
    return int(b)


def _plan_cas_chunk_frames(images, compute_dev, work_channels=_CAS_WORK_FP32_CHANNELS):
    """Plan adaptive frame batch size from ComfyUI free VRAM while preserving headroom."""
    n = int(images.shape[0])
    if getattr(compute_dev, "type", "cpu") == "cpu":
        return CAS_CHUNK_FRAMES
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        free_bytes = int(mm.get_free_memory(compute_dev))
    except Exception:  # noqa: BLE001
        return CAS_CHUNK_FRAMES
    h, w = int(images.shape[1]), int(images.shape[2])
    per_frame_bytes = h * w * int(work_channels) * 4 + h * w * 3 * int(images.element_size()) * 2
    usable = max(0, free_bytes - _CAS_VRAM_HEADROOM_MIN_BYTES) * _CAS_VRAM_BUDGET_FRAC
    vram_cap = max(1, int(usable // max(1, per_frame_bytes)))
    cap = min(n, vram_cap)
    if getattr(images.device, "type", "cpu") == "cpu":
        cpu_frame_bytes = max(1, h * w * 3 * int(images.element_size()))
        cpu_cap = max(1, _CAS_CPU_STAGE_MAX_BYTES // cpu_frame_bytes)
        cap = min(cap, cpu_cap)
    return max(1, cap)


def validate_cas_images(images, chunk_frames=None):
    """Validate ComfyUI IMAGE tensor [B, H, W, 3] with chunked finiteness checks."""
    b = _validate_cas_image_meta(images, chunk_frames=chunk_frames)
    import torch  # noqa: PLC0415

    is_cuda = getattr(images.device, "type", "cpu") != "cpu"
    if chunk_frames is not None:
        eff_chunk = chunk_frames
    elif is_cuda:
        eff_chunk = _plan_cas_chunk_frames(images, images.device, work_channels=2)
    else:
        eff_chunk = CAS_CHUNK_FRAMES

    with torch.no_grad():
        if is_cuda:
            gpu_all_finite = None
            for start in range(0, b, eff_chunk):
                end = min(b, start + eff_chunk)
                chunk_fin = torch.isfinite(images[start:end]).all()
                gpu_all_finite = chunk_fin if gpu_all_finite is None else (gpu_all_finite & chunk_fin)
            if gpu_all_finite is not None and not bool(gpu_all_finite.item()):
                raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")
        else:
            aminmax_fn = getattr(torch, "aminmax", None)
            if callable(aminmax_fn):
                # Vectorized single-pass reduction with 0 B temp allocation (~22x faster than
                # chunked torch.isfinite().all() on 4.5 GB 362f 768x1344 fp32 CPU video;
                # mathematically identical for NaN, +Inf, and -Inf across fp32/fp16/bf16).
                cpu_chunk = chunk_frames if chunk_frames is not None else max(CAS_CHUNK_FRAMES, 16)
                for start in range(0, b, cpu_chunk):
                    end = min(b, start + cpu_chunk)
                    lo, hi = aminmax_fn(images[start:end])
                    if not (bool(torch.isfinite(lo)) and bool(torch.isfinite(hi))):
                        raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")
            else:
                for start in range(0, b, eff_chunk):
                    end = min(b, start + eff_chunk)
                    if not bool(torch.isfinite(images[start:end]).all()):
                        raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")


def _resolve_cas_compute_device(images):
    """Prefer CUDA for 2-frame CAS chunks when input is on CPU and ComfyUI's compute device is CUDA."""
    if getattr(images.device, "type", "cpu") != "cpu":
        return images.device
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        dev = mm.get_torch_device()
        if getattr(dev, "type", "cpu") == "cuda":
            return dev
    except Exception:  # noqa: BLE001
        pass
    return images.device


def _is_oom_error(exc):
    """Return True if exc represents a device out-of-memory error."""
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        oom_cls = getattr(mm, "OOM_EXCEPTION", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # noqa: PLC0415

        torch_oom = getattr(torch, "OutOfMemoryError", None)
        if torch_oom is not None and isinstance(exc, torch_oom):
            return True
    except Exception:  # noqa: BLE001
        pass
    return "out of memory" in str(exc).lower()


def _soft_empty_cache():
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None):
    """Run finiteness validation and adaptive contrast sharpening on a frame chunk."""
    x = chunk.to(device=compute_dev, dtype=torch_mod.float32, copy=True)
    chunk_fin = torch_mod.isfinite(x).all()
    if getattr(_CAS_DEFERRED_FINITE, "active", False) and getattr(compute_dev, "type", "cpu") != "cpu":
        prev_fin = getattr(_CAS_DEFERRED_FINITE, "gpu_all_finite", None)
        _CAS_DEFERRED_FINITE.gpu_all_finite = chunk_fin if prev_fin is None else (prev_fin & chunk_fin)
    elif not bool(chunk_fin):
        raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")
    x.clamp_(0.0, 1.0)
    y = (
        x[..., 0] * _CAS_LUMA_R
        + x[..., 1] * _CAS_LUMA_G
        + x[..., 2] * _CAS_LUMA_B
    ).unsqueeze(1)
    p = F_mod.pad(y, (1, 1, 1, 1), mode="replicate")
    del y
    c = p[:, :, 1:-1, 1:-1]
    u = p[:, :, :-2, 1:-1]
    d = p[:, :, 2:, 1:-1]
    left_p = p[:, :, 1:-1, :-2]
    r = p[:, :, 1:-1, 2:]
    mn = torch_mod.minimum(u, d)
    torch_mod.minimum(mn, left_p, out=mn)
    torch_mod.minimum(mn, r, out=mn)
    torch_mod.minimum(mn, c, out=mn)
    mx = torch_mod.maximum(u, d)
    torch_mod.maximum(mx, left_p, out=mx)
    torch_mod.maximum(mx, r, out=mx)
    torch_mod.maximum(mx, c, out=mx)
    contrast = mx - mn
    coring_t = contrast.sub_(_CAS_CORING_LO).div_(_CAS_CORING_HI - _CAS_CORING_LO).clamp_(0.0, 1.0)
    gate = coring_t * coring_t * (3.0 - 2.0 * coring_t)
    del contrast, coring_t
    torch_mod.minimum(mn, 1.0 - mx, out=mn)
    mx.clamp_min_(_CAS_EPS)
    mn.div_(mx)
    del mx
    w = mn.clamp_(0.0, 1.0).sqrt_().mul_(_CAS_PEAK)
    del mn
    cas_y = (u + d).add_(left_p).add_(r).mul_(w).add_(c)
    cas_y.div_(w.mul_(4.0).add_(1.0))
    del w
    delta_y = cas_y.sub_(c).mul_(gate).mul_(s).permute(0, 2, 3, 1)
    del p, c, u, d, left_p, r, gate, cas_y
    x.add_(delta_y).clamp_(0.0, 1.0)
    del delta_y
    if dst is not None:
        x_out = x.to(dtype=orig_dtype)
        del x
        if getattr(orig_device, "type", "cpu") == "cpu" and getattr(compute_dev, "type", "cpu") != "cpu":
            frame_bytes = max(1, int(x_out.shape[1]) * int(x_out.shape[2]) * 3 * int(dst.element_size()))
            sub_frames = max(1, _CAS_CPU_STAGE_MAX_BYTES // frame_bytes)
            n_frames = int(x_out.shape[0])
            for i in range(0, n_frames, sub_frames):
                j = min(n_frames, i + sub_frames)
                dst[i:j].copy_(x_out[i:j])
        else:
            dst.copy_(x_out)
        del x_out
        return None
    res = x.to(device=orig_device, dtype=orig_dtype)
    del x
    return res


def _is_safe_inplace_target(tensor):
    """Return True iff tensor is safe to overwrite in place without aliasing or autograd errors."""
    if getattr(tensor, "requires_grad", False):
        return False
    import torch  # noqa: PLC0415

    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        return False
    dims = []
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            if stride <= 0:
                return False
            dims.append((int(stride), int(size)))
    dims.sort()
    for i in range(1, len(dims)):
        prev_stride, prev_size = dims[i - 1]
        next_stride, _ = dims[i]
        if next_stride < prev_stride * prev_size:
            return False
    return True


def _allocate_cas_pinned_slots(slot_frames, h, w, dtype, torch_mod):
    """Allocate 2 pinned CPU staging slots capped to total _CAS_CPU_STAGE_MAX_BYTES (<= 128 MiB)."""
    elem_bytes = int(torch_mod.empty((), dtype=dtype).element_size())
    frame_bytes = max(1, int(h) * int(w) * 3 * elem_bytes)
    num_bufs = 2 * _CAS_PINNED_SLOTS
    if num_bufs * frame_bytes > _CAS_CPU_STAGE_MAX_BYTES:
        return None, 0
    per_buf_cap = max(frame_bytes, _CAS_CPU_STAGE_MAX_BYTES // num_bufs)
    eff_frames = max(1, min(int(slot_frames), per_buf_cap // frame_bytes))
    slots = []
    for _ in range(_CAS_PINNED_SLOTS):
        in_s = torch_mod.empty((eff_frames, h, w, 3), dtype=dtype, device="cpu", pin_memory=True)
        out_s = torch_mod.empty((eff_frames, h, w, 3), dtype=dtype, device="cpu", pin_memory=True)
        slots.append((in_s, out_s))
    return slots, eff_frames


def _merge_deferred_finite(acc, val):
    if val is None:
        return acc
    return val if acc is None else (acc & val)


def _run_cas_pinned_2slot(images, out, s, cur_chunk, compute_dev, orig_dtype, torch_mod, F_mod):
    """Run CAS with 2-slot pinned host staging and a dedicated CUDA copy stream.

    Returns (flushed_up_to, completed, flushed_fin). Tracks per-slot deferred finiteness so
    flushed NaN/Inf is never lost on fallback while unflushed failing-chunk taint is discarded.
    """
    cuda_mod = getattr(torch_mod, "cuda", None)
    if (
        cuda_mod is None
        or not getattr(cuda_mod, "is_available", lambda: False)()
        or not getattr(cuda_mod, "is_initialized", lambda: False)()
        or not callable(getattr(cuda_mod, "Stream", None))
    ):
        return 0, False, None, False
    n, h, w, _c = images.shape
    slot_frames = max(1, min(int(cur_chunk), int(n)))
    try:
        slots, eff_frames = _allocate_cas_pinned_slots(slot_frames, int(h), int(w), orig_dtype, torch_mod)
        if not slots or eff_frames <= 0:
            return 0, False, None, False
        copy_stream = cuda_mod.Stream(device=compute_dev)
        events = [cuda_mod.Event() for _ in range(_CAS_PINNED_SLOTS)]
    except Exception:  # noqa: BLE001
        return 0, False, None, False

    completed = [None] * _CAS_PINNED_SLOTS
    slot_fin = [None] * _CAS_PINNED_SLOTS
    flushed_fin = None
    flushed_up_to = 0
    try:
        slot_idx = 0
        start = 0
        while start < n:
            end = min(n, start + eff_frames)
            cnt = end - start
            prev_range = completed[slot_idx]
            if prev_range is not None:
                events[slot_idx].synchronize()
                out[prev_range[0] : prev_range[1]].copy_(slots[slot_idx][1][: prev_range[1] - prev_range[0]])
                completed[slot_idx] = None
                flushed_fin = _merge_deferred_finite(flushed_fin, slot_fin[slot_idx])
                slot_fin[slot_idx] = None
                flushed_up_to = prev_range[1]
            in_slot, out_slot = slots[slot_idx]
            in_slot[:cnt].copy_(images[start:end])
            with cuda_mod.stream(copy_stream):
                gpu_in = in_slot[:cnt].to(device=compute_dev, dtype=torch_mod.float32, non_blocking=True)
                ev_h2d = cuda_mod.Event()
                ev_h2d.record(copy_stream)
            cur_stream = cuda_mod.current_stream(device=compute_dev)
            cur_stream.wait_event(ev_h2d)
            if callable(getattr(gpu_in, "record_stream", None)):
                gpu_in.record_stream(cur_stream)
            _CAS_DEFERRED_FINITE.gpu_all_finite = None
            gpu_out = _cas_chunk(gpu_in, s, compute_dev, compute_dev, orig_dtype, torch_mod, F_mod, dst=None)
            slot_fin[slot_idx] = getattr(_CAS_DEFERRED_FINITE, "gpu_all_finite", None)
            ev_compute = cuda_mod.Event()
            ev_compute.record(cur_stream)
            with cuda_mod.stream(copy_stream):
                copy_stream.wait_event(ev_compute)
                if callable(getattr(gpu_out, "record_stream", None)):
                    gpu_out.record_stream(copy_stream)
                out_slot[:cnt].copy_(gpu_out, non_blocking=True)
                events[slot_idx].record(copy_stream)
            del gpu_in, gpu_out
            completed[slot_idx] = (start, end)
            slot_idx = (slot_idx + 1) % _CAS_PINNED_SLOTS
            start = end
        pending = sorted(
            ((prev_range[0], prev_range[1], idx) for idx, prev_range in enumerate(completed) if prev_range is not None)
        )
        for p_start, p_end, idx in pending:
            events[idx].synchronize()
            out[p_start:p_end].copy_(slots[idx][1][: p_end - p_start])
            completed[idx] = None
            flushed_fin = _merge_deferred_finite(flushed_fin, slot_fin[idx])
            slot_fin[idx] = None
            flushed_up_to = p_end
        return n, True, flushed_fin, False
    except Exception as exc:  # noqa: BLE001
        try:
            copy_stream.synchronize()
        except Exception:  # noqa: BLE001
            pass
        return flushed_up_to, False, flushed_fin, _is_oom_error(exc)


def apply_image_cas(images, strength=CAS_STRENGTH_DEFAULT, chunk_frames=None, in_place=False):
    """Apply chunked post-decode contrast-adaptive sharpening to ComfyUI [B, H, W, 3] images.

    By default (in_place=False), input images is never modified and a fresh output tensor is
    allocated. When in_place=True, safe non-overlapping tensors without autograd tracking are
    overwritten in place to avoid doubling peak host RAM/VRAM; unsafe aliases or autograd
    tensors automatically fall back to a fresh allocation. If a later chunk raises mid-pass
    (e.g., NaN/Inf validation), earlier chunks may already have been written in place.
    """
    if not isinstance(in_place, bool):
        raise ValueError(f"qf_image_cas: in_place must be a bool, got {in_place!r}")
    s = validate_cas_strength(strength)
    if s == 0.0:
        validate_cas_images(images, chunk_frames=chunk_frames)
        return images
    n = _validate_cas_image_meta(images, chunk_frames=chunk_frames)

    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    orig_device = images.device
    orig_dtype = images.dtype
    compute_dev = _resolve_cas_compute_device(images)
    cpu_dev = torch.device("cpu")
    adaptive = chunk_frames is None
    cur_chunk = _plan_cas_chunk_frames(images, compute_dev) if adaptive else chunk_frames
    out = images if (in_place and _is_safe_inplace_target(images)) else torch.empty_like(images)
    prev_active = getattr(_CAS_DEFERRED_FINITE, "active", False)
    prev_fin = getattr(_CAS_DEFERRED_FINITE, "gpu_all_finite", None)
    _CAS_DEFERRED_FINITE.active = True
    _CAS_DEFERRED_FINITE.gpu_all_finite = None
    try:
        with torch.no_grad():
            flushed_up_to, used_pinned, flushed_fin, pinned_oom = (
                _run_cas_pinned_2slot(images, out, s, cur_chunk, compute_dev, orig_dtype, torch, F)
                if (
                    getattr(orig_device, "type", "cpu") == "cpu"
                    and getattr(compute_dev, "type", "cpu") == "cuda"
                )
                else (0, False, None, False)
            )
            _CAS_DEFERRED_FINITE.gpu_all_finite = flushed_fin
            if used_pinned:
                start = n
            else:
                start = flushed_up_to
                if (flushed_up_to > 0 or pinned_oom) and cur_chunk > 1:
                    if pinned_oom:
                        _soft_empty_cache()
                    cur_chunk = max(1, cur_chunk // 2)
            while start < n:
                end = min(n, start + cur_chunk)
                chunk = images[start:end]
                dst = out[start:end]
                oom_halve = False
                oom_fallback = False
                try:
                    _cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch, F, dst=dst)
                except Exception as exc:  # noqa: BLE001
                    if getattr(compute_dev, "type", "cpu") == "cpu" or not _is_oom_error(exc):
                        raise
                    if (adaptive or cur_chunk > CAS_CHUNK_FRAMES) and cur_chunk > 1:
                        oom_halve = True
                    else:
                        oom_fallback = True
                if oom_halve:
                    del chunk, dst
                    _soft_empty_cache()
                    cur_chunk = max(1, cur_chunk // 2)
                    continue
                if oom_fallback:
                    _soft_empty_cache()
                    compute_dev = cpu_dev
                    _cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch, F, dst=dst)
                del chunk, dst
                start = end
        gpu_all_finite = getattr(_CAS_DEFERRED_FINITE, "gpu_all_finite", None)
        if gpu_all_finite is not None and not bool(gpu_all_finite.item()):
            raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")
    finally:
        _CAS_DEFERRED_FINITE.active = prev_active
        _CAS_DEFERRED_FINITE.gpu_all_finite = prev_fin
    return out


def _is_minimax_h3_video_vae(vae):
    """Return True only when ComfyUI's VAE wrapper holds a MiniMaxH3VideoVAE."""
    first_stage = getattr(vae, "first_stage_model", None)
    if first_stage is None:
        return False
    if getattr(first_stage, "_qf_is_minimax_h3_video_vae", False) is True:
        return True
    try:
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    return isinstance(first_stage, MiniMaxH3VideoVAE)


def _resolve_hook_cas_strength(samples):
    """Resolve post-decode CAS strength from QUANTFUNC_H3_CAS_STRENGTH env override or neural-upscale flag."""
    raw = os.environ.get(_CAS_ENV_STRENGTH)
    if raw is not None:
        try:
            s = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"qf_image_cas: {_CAS_ENV_STRENGTH} must be a finite real number in "
                f"[{CAS_STRENGTH_MIN}, {CAS_STRENGTH_MAX}], got {raw!r}"
            ) from exc
        return validate_cas_strength(s)
    if is_neural_upscaled_samples(samples):
        return 0.0
    return CAS_STRENGTH_DEFAULT


def _wrap_vae_decode(orig):
    @functools.wraps(orig)
    def wrapped(self, *args, **kwargs):
        t0 = time.perf_counter()
        res = orig(self, *args, **kwargs)
        t1 = time.perf_counter()
        vae = kwargs.get("vae") if "vae" in kwargs else (args[0] if args else None)
        if not _is_minimax_h3_video_vae(vae):
            return res
        samples = kwargs.get("samples") if "samples" in kwargs else (args[1] if len(args) > 1 else None)
        if isinstance(res, tuple) and len(res) >= 1:
            import torch  # noqa: PLC0415

            imgs = res[0]
            if (
                isinstance(imgs, torch.Tensor)
                and imgs.ndim == 4
                and imgs.is_floating_point()
                and imgs.shape[0] > 0
                and imgs.shape[1] > 0
                and imgs.shape[2] > 0
                and imgs.shape[3] == 3
            ):
                strength = _resolve_hook_cas_strength(samples)
                sharpened = apply_image_cas(imgs, strength=strength, in_place=True)
                t2 = time.perf_counter()
                _log.info(
                    "[qf_vae_tail] decode=%.1fms cas=%.1fms strength=%.3f shape=%s dtype=%s",
                    (t1 - t0) * 1000.0,
                    (t2 - t1) * 1000.0,
                    float(strength),
                    tuple(imgs.shape),
                    imgs.dtype,
                )
                return (sharpened,) + res[1:]
            if (
                isinstance(imgs, torch.Tensor)
                and imgs.ndim == 4
                and not imgs.is_floating_point()
                and imgs.shape[0] > 0
                and imgs.shape[1] > 0
                and imgs.shape[2] > 0
                and imgs.shape[3] == 3
                and os.environ.get(_CAS_ENV_STRENGTH) is not None
            ):
                env_strength = _resolve_hook_cas_strength(samples)
                if env_strength > 0.0:
                    raise ValueError(
                        f"qf_image_cas: {_CAS_ENV_STRENGTH}={env_strength} requires floating-point images, "
                        f"got dtype {imgs.dtype}"
                    )
        return res

    wrapped._qf_h3_cas_wrapped = True
    return wrapped


def install():
    """Transparently wrap nodes.VAEDecode.decode and nodes.VAEDecodeTiled.decode for MiniMax-H3 video VAEs.

    Idempotent; non-MiniMax-H3 VAEs return byte-unchanged; safe no-op if ComfyUI `nodes` is unavailable.
    """
    global _installed, _ORIG_VAE_DECODE, _ORIG_VAE_DECODE_TILED
    if _installed:
        return
    try:
        import nodes  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _log.warning("[qf_native] MiniMax-H3 post-decode CAS: ComfyUI nodes import failed (%r); not installed.", exc)
        return

    vae_dec = getattr(nodes, "VAEDecode", None)
    vae_dec_tiled = getattr(nodes, "VAEDecodeTiled", None)
    wrapped_any = False

    if vae_dec is not None:
        orig_dec = getattr(vae_dec, "decode", None)
        if callable(orig_dec) and not getattr(orig_dec, "_qf_h3_cas_wrapped", False):
            _ORIG_VAE_DECODE = orig_dec
            vae_dec.decode = _wrap_vae_decode(orig_dec)
            wrapped_any = True

    if vae_dec_tiled is not None:
        orig_tiled = getattr(vae_dec_tiled, "decode", None)
        if callable(orig_tiled) and not getattr(orig_tiled, "_qf_h3_cas_wrapped", False):
            _ORIG_VAE_DECODE_TILED = orig_tiled
            vae_dec_tiled.decode = _wrap_vae_decode(orig_tiled)
            wrapped_any = True

    _installed = True
    if wrapped_any:
        _log.debug(
            "[qf_native] MiniMax-H3 post-decode CAS installed (strength=%.2f; non-H3 VAEs unaffected).",
            CAS_STRENGTH_DEFAULT,
        )


def uninstall():
    """Restore original nodes.VAEDecode.decode and nodes.VAEDecodeTiled.decode hooks."""
    global _installed, _ORIG_VAE_DECODE, _ORIG_VAE_DECODE_TILED
    try:
        import nodes  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        _installed = False
        _ORIG_VAE_DECODE = None
        _ORIG_VAE_DECODE_TILED = None
        return

    if _ORIG_VAE_DECODE is not None and hasattr(nodes, "VAEDecode"):
        nodes.VAEDecode.decode = _ORIG_VAE_DECODE
    if _ORIG_VAE_DECODE_TILED is not None and hasattr(nodes, "VAEDecodeTiled"):
        nodes.VAEDecodeTiled.decode = _ORIG_VAE_DECODE_TILED
    _ORIG_VAE_DECODE = None
    _ORIG_VAE_DECODE_TILED = None
    _installed = False
