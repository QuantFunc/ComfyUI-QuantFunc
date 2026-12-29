"""L3 enhance submodule `crop_stitch`."""
from ..capi import abi_helpers as _cabi
from ..capi import structs as _cs
import importlib.util
import json
import math
import os
import re
import sys
import numpy as np

from .. import _facade as _qf_fac_enh
from . import vlm_conditioning as _vlm

MODEL_REFINE_ADAPTERS = (
    _vlm.MiniMaxH3RefineAdapter,
    _vlm.Wan22RefineAdapter,
    _vlm.LTX25RefineAdapter,
    _vlm.Image2DRefineAdapter,
    _vlm.GenericVideoOrImageAdapter,
)


def select_refine_adapter(model, vae, num_frames):
    """Select the highest-priority ModelRefineAdapter matching (model, vae, num_frames)."""
    for adapter_cls in MODEL_REFINE_ADAPTERS:
        if adapter_cls.matches(model, vae, num_frames):
            return adapter_cls()
    return _vlm.GenericVideoOrImageAdapter()


# -- Native crop / stitch wrappers & v1/v2 track validation --

def _validate_segment_arrays(seg_dict, *, seg_frames, label):
    k = seg_dict.get("num_tracks")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0 or k > 16:
        raise ValueError(f"QuantFuncRegionRefine: {label} invalid num_tracks={k!r} (expected int in [0, 16])")
    if k == 0:
        return {
            "num_tracks": 0,
            "crop_boxes": None,
            "region_rects_norm": None,
            "frame_weights": None,
            "roll_angles": None,
            "track_areas": None,
        }

    raw_boxes = seg_dict.get("crop_boxes")
    raw_rects = seg_dict.get("region_rects_norm")
    raw_weights = seg_dict.get("frame_weights")
    if raw_boxes is None or raw_rects is None or raw_weights is None:
        raise ValueError(f"QuantFuncRegionRefine: {label} missing required track arrays")

    boxes = np.ascontiguousarray(raw_boxes, dtype=np.float32)
    rects = np.ascontiguousarray(raw_rects, dtype=np.float32)
    weights = np.ascontiguousarray(raw_weights, dtype=np.float32)
    if boxes.shape != (k, int(seg_frames), 4):
        raise ValueError(
            f"QuantFuncRegionRefine: {label} crop_boxes shape {boxes.shape} != expected ({k}, {seg_frames}, 4)"
        )
    if rects.shape != (k, int(seg_frames), 4):
        raise ValueError(
            f"QuantFuncRegionRefine: {label} region_rects_norm shape {rects.shape} != expected ({k}, {seg_frames}, 4)"
        )
    if weights.shape != (k, int(seg_frames)):
        raise ValueError(
            f"QuantFuncRegionRefine: {label} frame_weights shape {weights.shape} != expected ({k}, {seg_frames})"
        )
    if not (np.all(np.isfinite(boxes)) and np.all(np.isfinite(rects)) and np.all(np.isfinite(weights))):
        raise ValueError(f"QuantFuncRegionRefine: {label} contains non-finite values")

    raw_rolls = seg_dict.get("roll_angles")
    if raw_rolls is not None:
        rolls = np.ascontiguousarray(raw_rolls, dtype=np.float32)
        if rolls.shape != (k, int(seg_frames)) or not np.all(np.isfinite(rolls)):
            raise ValueError(
                f"QuantFuncRegionRefine: {label} roll_angles shape {rolls.shape} invalid or non-finite "
                f"(expected ({k}, {seg_frames}))"
            )
    else:
        rolls = None

    raw_areas = seg_dict.get("track_areas")
    if raw_areas is not None:
        areas = np.ascontiguousarray(raw_areas, dtype=np.float32).reshape(-1)
        if areas.shape != (k,) or not np.all(np.isfinite(areas)):
            raise ValueError(
                f"QuantFuncRegionRefine: {label} track_areas shape {areas.shape} invalid or non-finite "
                f"(expected ({k},))"
            )
        for idx in range(k - 1):
            if float(areas[idx]) < float(areas[idx + 1]) - 1e-4:
                raise ValueError(
                    f"QuantFuncRegionRefine: {label} track_areas must be non-increasing, got {areas.tolist()}"
                )
    else:
        areas = None

    raw_kpts = seg_dict.get("kpts_norm")
    kpts_norm = None
    if raw_kpts is not None:
        kpts_arr = np.ascontiguousarray(raw_kpts, dtype=np.float32)
        if kpts_arr.shape != (k, int(seg_frames), 10):
            raise ValueError(
                f"QuantFuncRegionRefine: {label} kpts_norm shape {kpts_arr.shape} != expected ({k}, {seg_frames}, 10)"
            )
        kpts_norm = kpts_arr

    return {
        "num_tracks": k,
        "crop_boxes": boxes,
        "region_rects_norm": rects,
        "frame_weights": weights,
        "roll_angles": rolls,
        "track_areas": areas,
        "kpts_norm": kpts_norm,
    }


def _validate_region_track(region_track, *, num_frames, src_width, src_height):
    """Validate QF_REGION_TRACK schema (v1 single-shot or v2 multi-shot) fail-closed.

    Returns `(total_tracks, segments)` where each segment dict carries:
    `frame_start`, `frame_end`, `is_video_start`, `is_video_end`, `is_cut_start`, `is_cut_end`,
    `num_tracks`, `crop_boxes`, `region_rects_norm`, `frame_weights`, `roll_angles`, `track_areas`.
    """
    if not isinstance(region_track, dict):
        raise ValueError(
            f"QuantFuncRegionRefine: region_track must be a QF_REGION_TRACK dict, got {type(region_track).__name__}"
        )
    sv = region_track.get("schema_version")
    if isinstance(sv, bool) or sv not in (1, 2):
        raise ValueError(
            f"QuantFuncRegionRefine: unsupported QF_REGION_TRACK schema_version={sv!r} (expected 1 or 2)"
        )
    tf = region_track.get("num_frames")
    if isinstance(tf, bool) or not isinstance(tf, int) or tf != int(num_frames):
        raise ValueError(
            f"QuantFuncRegionRefine: region_track num_frames={tf!r} does not match images frames={num_frames}"
        )
    ss = region_track.get("src_size")
    if (
        not isinstance(ss, (tuple, list))
        or len(ss) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in ss)
        or (int(ss[0]), int(ss[1])) != (int(src_width), int(src_height))
    ):
        raise ValueError(
            f"QuantFuncRegionRefine: region_track src_size={ss!r} does not match images size=({src_width}, {src_height})"
        )

    if sv == 1:
        validated = _validate_segment_arrays(region_track, seg_frames=int(num_frames), label="region_track")
        seg = {
            "frame_start": 0,
            "frame_end": int(num_frames),
            "is_video_start": True,
            "is_video_end": True,
            "is_cut_start": False,
            "is_cut_end": False,
            **validated,
        }
        return int(validated["num_tracks"]), [seg]

    raw_segments = region_track.get("segments")
    if not isinstance(raw_segments, (list, tuple)) or len(raw_segments) < 1:
        raise ValueError("QuantFuncRegionRefine: schema_version=2 requires a non-empty 'segments' list")

    expected_start = 0
    total_tracks = 0
    segments = []
    for seg_idx, raw_seg in enumerate(raw_segments):
        if not isinstance(raw_seg, dict):
            raise ValueError(
                f"QuantFuncRegionRefine: segments[{seg_idx}] must be a dict, got {type(raw_seg).__name__}"
            )
        s = raw_seg.get("frame_start")
        e = raw_seg.get("frame_end")
        if (
            isinstance(s, bool)
            or isinstance(e, bool)
            or not isinstance(s, int)
            or not isinstance(e, int)
            or s != expected_start
            or s >= e
            or e > int(num_frames)
        ):
            raise ValueError(
                f"QuantFuncRegionRefine: segments[{seg_idx}] frame range [{s!r}, {e!r}) is invalid "
                f"(expected contiguous start={expected_start}, end <= {num_frames})"
            )
        seg_len = e - s
        validated = _validate_segment_arrays(raw_seg, seg_frames=seg_len, label=f"segments[{seg_idx}]")
        total_tracks += int(validated["num_tracks"])
        segments.append({
            "frame_start": s,
            "frame_end": e,
            "is_video_start": s == 0,
            "is_video_end": e == int(num_frames),
            "is_cut_start": s > 0,
            "is_cut_end": e < int(num_frames),
            **validated,
        })
        expected_start = e

    if expected_start != int(num_frames):
        raise ValueError(
            f"QuantFuncRegionRefine: schema_version=2 segments cover [0, {expected_start}), "
            f"expected full coverage [0, {num_frames})"
        )
    return total_tracks, segments


def _compute_segment_seam_fade(seg):
    """Enforce seam_fade=0 at video boundaries (including N=1), hard-cut endpoints, and short shots (L<=4)."""
    seg_len = int(seg["frame_end"]) - int(seg["frame_start"])
    if seg_len <= 4:
        return 0, 0
    head = 0 if (seg.get("is_video_start") or seg.get("is_cut_start")) else 2
    tail = 0 if (seg.get("is_video_end") or seg.get("is_cut_end")) else 2
    return head, tail


def _call_native_crop(
    lib,
    src_rgb_f32,
    track_boxes,
    track_rolls,
    *,
    canvas_h,
    canvas_w,
    pad_to_frames,
    use_v2=None,
    out_to_dev=False,
):
    qfc, _, _ = _vlm._import_qf_modules()
    if qfc is None:
        qfc = _vlm._import_qf_capi_fallback()
    if qfc is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi")
    qf_ok = int(qfc.QF_OK)
    qf_dtype_fp32 = int(qfc.QF_DTYPE_FP32)
    pol = _vlm._refine_v2_policy()
    if use_v2 is None:
        use_v2 = _vlm._engine_supports_enhance_v2(lib)
    crop_cls, _ = _vlm._get_crop_stitch_structs()
    n_frames, src_h, src_w, _ = (int(d) for d in src_rgb_f32.shape)
    eff_n = int(pad_to_frames) if int(pad_to_frames) > n_frames else int(n_frames)

    boxes_c = np.ascontiguousarray(track_boxes, dtype=np.float32)
    rolls_c = np.ascontiguousarray(track_rolls, dtype=np.float32) if track_rolls is not None else None
    base_flags = int(pol.crop_flag_hq_resample) if use_v2 else 0
    f_ptr = _cabi.POINTER(_cabi.c_float)

    def _fill_common(params, src_ptr, src_bytes, out_ptr, out_bytes, flags, opts_bytes):
        _cabi.memset(_cabi.byref(params), 0, _cabi.sizeof(params))
        params.struct_size = _cabi.sizeof(params)
        params.src_frames = _cabi.c_void_p(int(src_ptr))
        params.src_frames_bytes = int(src_bytes)
        params.num_frames = int(n_frames)
        params.src_height = int(src_h)
        params.src_width = int(src_w)
        params.dtype = qf_dtype_fp32
        params.crop_boxes = boxes_c.ctypes.data_as(f_ptr)
        params.roll_angles = rolls_c.ctypes.data_as(f_ptr) if rolls_c is not None else None
        params.canvas_height = int(canvas_h)
        params.canvas_width = int(canvas_w)
        params.pad_to_frames = int(pad_to_frames) if int(pad_to_frames) > n_frames else 0
        params.out_crops = _cabi.c_void_p(int(out_ptr))
        params.out_crops_capacity = int(out_bytes)
        params.flags = int(flags)
        params.options_json = opts_bytes

    src_is_cuda = _vlm._is_cuda_tensor(src_rgb_f32)
    try_dev = bool(src_is_cuda and out_to_dev and _vlm._cached_dev_flags_support(lib) is not False)
    if try_dev:
        src_dev = _vlm._ensure_cuda_f32_contiguous(src_rgb_f32[..., :3])
        out_crops_dev = _vlm._alloc_cuda_f32_like(src_dev, (eff_n, int(canvas_h), int(canvas_w), 3))
        src_ptr, src_bytes = _vlm._buf_ptr_and_bytes(src_dev)
        out_ptr, out_bytes = _vlm._buf_ptr_and_bytes(out_crops_dev)
        dev_id = _vlm._tensor_cuda_device_id(src_dev)
        opts_bytes = json.dumps({"device_id": int(dev_id)}, separators=(",", ":")).encode("utf-8")
        dev_flags = base_flags | int(pol.crop_flag_src_is_dev) | int(pol.crop_flag_out_is_dev)
        params = crop_cls()
        _fill_common(params, src_ptr, src_bytes, out_ptr, out_bytes, dev_flags, opts_bytes)
        _vlm._sync_cuda_stream_if_needed(src_dev, out_crops_dev)
        try:
            st = int(lib.qf_enhance_crop_regions(_cabi.pointer(params)))
            _ = (src_dev, boxes_c, rolls_c, opts_bytes)
            if st == qf_ok:
                _vlm._record_dev_flags_support(lib, True)
                return out_crops_dev
            err_msg = _vlm._last_err_text(lib)
            if _vlm._is_dev_flag_unsupported(err_msg):
                _vlm._record_dev_flags_support(lib, False)
            else:
                raise RuntimeError(f"QuantFuncRegionRefine: qf_enhance_crop_regions failed (status {st}): {err_msg}")
        except (RuntimeError, ValueError) as exc:
            if _vlm._is_dev_flag_unsupported(exc):
                _vlm._record_dev_flags_support(lib, False)
            else:
                raise

    src_c = _vlm._to_cpu_f32_contiguous(src_rgb_f32[..., :3] if src_rgb_f32.shape[-1] != 3 else src_rgb_f32)
    out_crops = np.empty((eff_n, int(canvas_h), int(canvas_w), 3), dtype=np.float32)
    params = crop_cls()
    _fill_common(params, src_c.ctypes.data, src_c.nbytes, out_crops.ctypes.data, out_crops.nbytes, base_flags, None)
    st = int(lib.qf_enhance_crop_regions(_cabi.pointer(params)))
    _ = (src_c, boxes_c, rolls_c)
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_crop_regions failed (status {st}): {_vlm._last_err_text(lib)}"
        )
    return out_crops


def _encode_kpts_norm_for_stitch(kpts_norm, n_frames):
    if kpts_norm is None:
        return None
    arr = np.asarray(kpts_norm, dtype=np.float32)
    if arr.shape != (int(n_frames), 10):
        return None
    rows = []
    any_valid = False
    for f in range(int(n_frames)):
        row = arr[f]
        if bool(np.all(np.isfinite(row))) and float(np.min(row)) >= -0.5 and float(np.max(row)) <= 1.5:
            rows.append([float(v) for v in row.tolist()])
            any_valid = True
        else:
            rows.append(None)
    return rows if any_valid else None


def _call_native_stitch_inplace(
    lib,
    out_buf_f32,
    refined_crops_f32,
    track_boxes,
    track_rects,
    track_weights,
    track_rolls,
    *,
    mask_mode,
    color_match,
    de_shine,
    seam_fade_head=0,
    seam_fade_tail=0,
    kpts_norm=None,
    use_v2=None,
):
    qfc, _, _ = _vlm._import_qf_modules()
    if qfc is None:
        qfc = _vlm._import_qf_capi_fallback()
    if qfc is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi")
    qf_ok = int(qfc.QF_OK)
    qf_dtype_fp32 = int(qfc.QF_DTYPE_FP32)
    flag_ellipse = int(qfc.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK)
    flag_full_crop = int(qfc.QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK)
    flag_enable_deshine = int(qfc.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE)
    pol = _vlm._refine_v2_policy()
    if use_v2 is None:
        use_v2 = _vlm._engine_supports_enhance_v2(lib)
    _, stitch_cls = _vlm._get_crop_stitch_structs()

    n_frames, frame_h, frame_w, _ = (int(d) for d in out_buf_f32.shape)
    c_n, canvas_h, canvas_w, _ = (int(d) for d in refined_crops_f32.shape)
    if c_n != n_frames:
        raise ValueError(
            f"QuantFuncRegionRefine: refined_crops frame count {c_n} != video num_frames {n_frames}"
        )

    boxes_c = np.ascontiguousarray(track_boxes, dtype=np.float32)
    rects_c = np.ascontiguousarray(track_rects, dtype=np.float32)
    weights_c = np.ascontiguousarray(track_weights, dtype=np.float32)
    rolls_c = np.ascontiguousarray(track_rolls, dtype=np.float32) if track_rolls is not None else None

    flags = 0
    kpts_payload = _encode_kpts_norm_for_stitch(kpts_norm, n_frames) if (use_v2 and mask_mode == "anatomical_5pt") else None
    if mask_mode == "anatomical_5pt":
        if use_v2 and kpts_payload is not None:
            flags |= pol.stitch_flag_anatomical_5pt
        else:
            flags |= flag_ellipse
    elif mask_mode == "face_ellipse":
        flags |= flag_ellipse
    elif mask_mode == "full_crop":
        flags |= flag_full_crop
    if float(de_shine) > 0.0:
        flags |= flag_enable_deshine

    opts_dict = {"seam_fade_head": int(seam_fade_head), "seam_fade_tail": int(seam_fade_tail)}
    if use_v2:
        flags |= pol.stitch_flag_hq_resample | pol.stitch_flag_canvas_feather_core
        if float(color_match) > 0.0:
            flags |= pol.stitch_flag_oklab_color
        opts_dict["core_protect_ratio"] = float(pol.stitch_core_protect_ratio)
        if kpts_payload is not None and (flags & pol.stitch_flag_anatomical_5pt):
            opts_dict["kpts_norm"] = kpts_payload

    dilation_px = min(256, max(4, int(canvas_w) // 32))
    feather_px = min(256, max(8, int(canvas_w) // 16))
    f_ptr = _cabi.POINTER(_cabi.c_float)

    def _build_params(base_ptr, base_bytes, ref_ptr, ref_bytes, p_flags, opts_bytes):
        params = stitch_cls()
        _cabi.memset(_cabi.byref(params), 0, _cabi.sizeof(params))
        params.struct_size = _cabi.sizeof(params)
        buf_ptr = _cabi.c_void_p(int(base_ptr))
        params.base_frames = buf_ptr
        params.base_frames_bytes = int(base_bytes)
        params.refined_crops = _cabi.c_void_p(int(ref_ptr))
        params.refined_crops_bytes = int(ref_bytes)
        params.out_frames = buf_ptr
        params.out_frames_capacity = int(base_bytes)
        params.num_frames = int(n_frames)
        params.frame_height = int(frame_h)
        params.frame_width = int(frame_w)
        params.canvas_height = int(canvas_h)
        params.canvas_width = int(canvas_w)
        params.dtype = qf_dtype_fp32
        params.crop_boxes = boxes_c.ctypes.data_as(f_ptr)
        params.region_rects_norm = rects_c.ctypes.data_as(f_ptr)
        params.frame_weights = weights_c.ctypes.data_as(f_ptr)
        params.roll_angles = rolls_c.ctypes.data_as(f_ptr) if rolls_c is not None else None
        params.mask_dilation_px = dilation_px
        params.feather_px = feather_px
        params.color_match = float(color_match)
        params.blend = 1.0
        params.de_shine_strength = float(de_shine)
        params.flags = int(p_flags)
        params.options_json = opts_bytes
        return params

    out_is_cuda = _vlm._is_cuda_tensor(out_buf_f32)
    ref_is_cuda = _vlm._is_cuda_tensor(refined_crops_f32)
    try_dev = bool((out_is_cuda or ref_is_cuda) and _vlm._cached_dev_flags_support(lib) is not False)
    if try_dev:
        out_dev = _vlm._ensure_cuda_f32_contiguous(out_buf_f32) if out_is_cuda else _vlm._to_cpu_f32_contiguous(out_buf_f32)
        ref_dev = _vlm._ensure_cuda_f32_contiguous(refined_crops_f32) if ref_is_cuda else _vlm._to_cpu_f32_contiguous(refined_crops_f32)
        dev_id = _vlm._tensor_cuda_device_id(out_dev if out_is_cuda else ref_dev)
        opts_dev = dict(opts_dict)
        opts_dev["device_id"] = int(dev_id)
        opts_bytes_dev = json.dumps(opts_dev, separators=(",", ":")).encode("utf-8")
        dev_flags = flags
        if out_is_cuda:
            dev_flags |= int(pol.stitch_flag_base_is_dev) | int(pol.stitch_flag_out_is_dev)
        if ref_is_cuda:
            dev_flags |= int(pol.stitch_flag_refined_is_dev)
        out_ptr, out_bytes = _vlm._buf_ptr_and_bytes(out_dev)
        ref_ptr, ref_bytes = _vlm._buf_ptr_and_bytes(ref_dev)
        params = _build_params(out_ptr, out_bytes, ref_ptr, ref_bytes, dev_flags, opts_bytes_dev)
        _vlm._sync_cuda_stream_if_needed(out_dev if out_is_cuda else None, ref_dev if ref_is_cuda else None)
        try:
            st = int(lib.qf_enhance_stitch_regions(_cabi.pointer(params)))
            _ = (out_dev, ref_dev, boxes_c, rects_c, weights_c, rolls_c, opts_bytes_dev)
            if st == qf_ok:
                _vlm._record_dev_flags_support(lib, True)
                if out_is_cuda and out_dev is not out_buf_f32:
                    if hasattr(out_buf_f32, "copy_"):
                        out_buf_f32.copy_(out_dev.to(dtype=out_buf_f32.dtype))
                    else:
                        out_buf_f32[...] = out_dev
                return
            err_msg = _vlm._last_err_text(lib)
            if _vlm._is_dev_flag_unsupported(err_msg):
                _vlm._record_dev_flags_support(lib, False)
            else:
                raise RuntimeError(f"QuantFuncRegionRefine: qf_enhance_stitch_regions failed (status {st}): {err_msg}")
        except (RuntimeError, ValueError) as exc:
            if _vlm._is_dev_flag_unsupported(exc):
                _vlm._record_dev_flags_support(lib, False)
            else:
                raise

    opts_bytes = json.dumps(opts_dict, separators=(",", ":")).encode("utf-8")
    out_host = (
        out_buf_f32
        if (isinstance(out_buf_f32, np.ndarray) and out_buf_f32.dtype == np.float32 and out_buf_f32.flags["C_CONTIGUOUS"])
        else _vlm._to_cpu_f32_contiguous(out_buf_f32)
    )
    ref_host = _vlm._to_cpu_f32_contiguous(refined_crops_f32)
    params = _build_params(
        out_host.ctypes.data,
        out_host.nbytes,
        ref_host.ctypes.data,
        ref_host.nbytes,
        flags,
        opts_bytes,
    )
    st = int(lib.qf_enhance_stitch_regions(_cabi.pointer(params)))
    _ = (out_host, ref_host, boxes_c, rects_c, weights_c, rolls_c, opts_bytes)
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_stitch_regions failed (status {st}): {_vlm._last_err_text(lib)}"
        )
    if out_host is not out_buf_f32:
        _vlm._write_inplace_from_host(out_buf_f32, out_host)


def _resolve_flow_lock_env():
    raw = os.environ.get("QF_ENHANCE_FLOW_LOCK", "auto").strip().lower()
    if raw in ("on", "true", "1"):
        return "on"
    if raw in ("off", "false", "0", "disabled"):
        return "off"
    if raw == "host":
        return "host"
    return "auto"


def _has_cuda_device():
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available() and int(torch.cuda.device_count()) > 0)
    except Exception:  # noqa: BLE001
        return False


def _box_center_jitter_max(boxes_arr):
    arr = np.asarray(boxes_arr, dtype=np.float32)
    if arr.ndim != 2 or int(arr.shape[0]) < 3:
        return 0.0
    cx = arr[:, 0] + 0.5 * arr[:, 2]
    cy = arr[:, 1] + 0.5 * arr[:, 3]
    ddx = cx[2:] - 2.0 * cx[1:-1] + cx[:-2]
    ddy = cy[2:] - 2.0 * cy[1:-1] + cy[:-2]
    return float(np.max(np.hypot(ddx, ddy))) if ddx.size > 0 else 0.0


def _should_enable_flow_lock(span_len, eff_mode, span_boxes, env_mode, native):
    """Gate #83 Flow Lock: zero tax on regular >=48px refine & legacy 57-sym engine."""
    pol = _vlm._refine_v2_policy()
    if int(span_len) <= 1 or env_mode == "off":
        return False, False
    has_api = _vlm._has_native_flow_lock_api(native)
    if not has_api:
        if env_mode == "host" and callable(getattr(native, _vlm._FLOW_LOCK_REQUIRED_SYMBOL, None)):
            return True, True
        return False, False
    if env_mode == "host":
        return True, True
    if env_mode == "on":
        return True, (not _has_cuda_device() and not bool(getattr(native, "_qf_test_allow_cuda_flow_lock", False)))
    # "auto": only N >= 4 AND (redraw/<48px OR high box jitter) AND GPU-capable v0.0.28 #83
    if int(span_len) < pol.flow_lock_min_frames:
        return False, False
    is_target = (str(eff_mode) == "redraw") or (_box_center_jitter_max(span_boxes) > pol.flow_lock_jitter_px)
    if not is_target:
        return False, False
    has_gpu = _has_cuda_device() or bool(getattr(native, "_qf_test_allow_cuda_flow_lock", False))
    if not has_gpu:
        return False, False
    return True, False


def _call_native_flow_lock(
    lib,
    src_crops_f32,
    refined_crops_f32,
    frame_weights,
    *,
    shot_cut_frames=None,
    device_id=0,
    force_host=False,
):
    """Invoke #83 qf_enhance_flow_lock with disjoint output allocation and full capacity checks."""
    qfc, _, _ = _vlm._import_qf_modules()
    if qfc is None:
        qfc = _vlm._import_qf_capi_fallback()
    if qfc is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi")
    qf_ok = int(qfc.QF_OK)
    qf_dtype_fp32 = int(qfc.QF_DTYPE_FP32)
    pol = _vlm._refine_v2_policy()
    fl_cls = _vlm._get_flow_lock_struct()
    w_c = np.ascontiguousarray(frame_weights, dtype=np.float32) if frame_weights is not None else None
    opts_bytes = (
        json.dumps({"shot_cut_frames": [int(f) for f in shot_cut_frames]}, separators=(",", ":")).encode("utf-8")
        if shot_cut_frames
        else None
    )

    def _fill_fl(params, p_flags, p_dev_id, src_ptr, src_bytes, ref_ptr, ref_bytes, out_ptr, out_bytes):
        _cabi.memset(_cabi.byref(params), 0, _cabi.sizeof(params))
        params.struct_size = _cabi.sizeof(params)
        params.flags = int(p_flags)
        params.device_id = int(p_dev_id)
        params.dtype = qf_dtype_fp32
        params.num_frames = int(n_frames)
        params.height = int(h)
        params.width = int(w)
        params.src_crops = _cabi.c_void_p(int(src_ptr))
        params.src_crops_bytes = int(src_bytes)
        params.refined_crops = _cabi.c_void_p(int(ref_ptr))
        params.refined_crops_bytes = int(ref_bytes)
        params.frame_weights = w_c.ctypes.data_as(_cabi.POINTER(_cabi.c_float)) if w_c is not None else None
        params.frame_weights_bytes = int(w_c.nbytes) if w_c is not None else 0
        params.out_crops = _cabi.c_void_p(int(out_ptr))
        params.out_crops_capacity = int(out_bytes)
        params.blend_strength = float(pol.flow_lock_blend)
        params.fb_threshold_px = float(pol.flow_lock_fb_px)
        params.color_reject_thresh = float(pol.flow_lock_color_reject)
        params.pyramid_levels = int(pol.flow_lock_pyr_levels)
        params.lk_window_radius = int(pol.flow_lock_lk_radius)
        params.lk_iters = int(pol.flow_lock_lk_iters)
        params.options_json = opts_bytes

    src_is_cuda = _vlm._is_cuda_tensor(src_crops_f32)
    ref_is_cuda = _vlm._is_cuda_tensor(refined_crops_f32)
    same_cuda_dev = (
        src_is_cuda
        and ref_is_cuda
        and _vlm._tensor_cuda_device_id(src_crops_f32, device_id) == _vlm._tensor_cuda_device_id(refined_crops_f32, device_id)
    )
    try_dev = bool(not force_host and same_cuda_dev and _vlm._cached_dev_flags_support(lib) is not False)
    if try_dev:
        src_dev = _vlm._ensure_cuda_f32_contiguous(src_crops_f32)
        ref_dev = _vlm._ensure_cuda_f32_contiguous(refined_crops_f32)
        n_frames, h, w, _ = (int(d) for d in ref_dev.shape)
        out_dev = _vlm._alloc_cuda_f32_like(ref_dev, (n_frames, h, w, 3))
        src_ptr, src_bytes = _vlm._buf_ptr_and_bytes(src_dev)
        ref_ptr, ref_bytes = _vlm._buf_ptr_and_bytes(ref_dev)
        out_ptr, out_bytes = _vlm._buf_ptr_and_bytes(out_dev)
        dev_flags = pol.flow_lock_flag_fb_consistency | pol.flow_lock_flag_weights_is_host
        params = fl_cls()
        _fill_fl(
            params,
            dev_flags,
            _vlm._tensor_cuda_device_id(ref_dev, default=device_id),
            src_ptr,
            src_bytes,
            ref_ptr,
            ref_bytes,
            out_ptr,
            out_bytes,
        )
        _vlm._sync_cuda_stream_if_needed(src_dev, ref_dev, out_dev)
        try:
            st = int(lib.qf_enhance_flow_lock(_cabi.pointer(params)))
            _ = (src_dev, ref_dev, w_c, opts_bytes)
            if st == qf_ok:
                return out_dev
            err_msg = _vlm._last_err_text(lib)
            if not _vlm._is_dev_flag_unsupported(err_msg):
                raise RuntimeError(
                    f"QuantFuncRegionRefine: qf_enhance_flow_lock failed (status {st}): {err_msg}"
                )
        except (RuntimeError, ValueError) as exc:
            if not _vlm._is_dev_flag_unsupported(exc):
                raise

    src_c = _vlm._to_cpu_f32_contiguous(src_crops_f32)
    ref_c = _vlm._to_cpu_f32_contiguous(refined_crops_f32)
    n_frames, h, w, _ = ref_c.shape
    out_c = np.empty_like(ref_c)

    flags = (
        pol.flow_lock_flag_fb_consistency
        | pol.flow_lock_flag_src_is_host
        | pol.flow_lock_flag_refined_is_host
        | pol.flow_lock_flag_out_is_host
        | pol.flow_lock_flag_weights_is_host
    )
    if force_host:
        flags |= pol.flow_lock_flag_force_host

    params = fl_cls()
    _fill_fl(
        params,
        flags,
        -1 if force_host else int(device_id),
        src_c.ctypes.data,
        src_c.nbytes,
        ref_c.ctypes.data,
        ref_c.nbytes,
        out_c.ctypes.data,
        out_c.nbytes,
    )

    st = int(lib.qf_enhance_flow_lock(_cabi.pointer(params)))
    _ = (src_c, ref_c, w_c, opts_bytes)
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_flow_lock failed (status {st}): {_vlm._last_err_text(lib)}"
        )
    return out_c


# -- Pillars (b), (c), (d): adaptive denoise, identity anchor, chunking & lighting lock --

def _smoothstep(x, edge0, edge1):
    denom = max(float(edge1) - float(edge0), 1e-8)
    t = np.clip((np.asarray(x, dtype=np.float32) - float(edge0)) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32, copy=False)


def _smooth_reflect_1d(arr, window):
    """Reflective 1D Gaussian smoothing along axis 0 for 1D [L] or 2D [L, C] arrays."""
    a = np.asarray(arr, dtype=np.float32)
    n = int(a.shape[0])
    w = int(window)
    if n <= 1 or w <= 1:
        return a.copy()
    radius = w // 2
    sigma = max(1.0, float(w) / 3.5)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)
    kernel /= float(np.sum(kernel))

    if a.ndim == 1:
        padded = np.pad(a, (radius, radius), mode="reflect")
        out = np.convolve(padded, kernel, mode="valid").astype(np.float32, copy=False)
        return out[:n]

    padded = np.pad(a, ((radius, radius), (0, 0)), mode="reflect")
    out = np.empty_like(a, dtype=np.float32)
    for c_idx in range(a.shape[1]):
        out[:, c_idx] = np.convolve(padded[:, c_idx], kernel, mode="valid")[:n]
    return out


def _compute_face_sharpness_scores(seg_rgb_f32, track_boxes, track_rects):
    """Compute per-frame normalized local Laplacian sharpness S[t] = std(lap(Y)) / (std(Y) + 0.03)."""
    seg_len, src_h, src_w, _ = seg_rgb_f32.shape
    scores = np.zeros(seg_len, dtype=np.float32)
    for t in range(seg_len):
        bx, by, bw, bh = (float(v) for v in track_boxes[t])
        rx, ry, rw, rh = (float(v) for v in track_rects[t])
        x0 = max(0, int(math.floor(bx + rx * bw)))
        y0 = max(0, int(math.floor(by + ry * bh)))
        x1 = min(src_w, int(math.ceil(bx + (rx + rw) * bw)))
        y1 = min(src_h, int(math.ceil(by + (ry + rh) * bh)))
        if (x1 - x0) < 3 or (y1 - y0) < 3:
            x0 = max(0, int(math.floor(bx)))
            y0 = max(0, int(math.floor(by)))
            x1 = min(src_w, int(math.ceil(bx + bw)))
            y1 = min(src_h, int(math.ceil(by + bh)))
        if (x1 - x0) < 3 or (y1 - y0) < 3:
            scores[t] = 0.0
            continue
        roi = seg_rgb_f32[t, y0:y1, x0:x1, :]
        lum = 0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]
        if min(int(lum.shape[0]), int(lum.shape[1])) >= 256:
            lum = lum[::2, ::2]
        if int(lum.shape[0]) < 3 or int(lum.shape[1]) < 3:
            scores[t] = 0.0
            continue
        lap = (
            lum[:-2, 1:-1]
            + lum[2:, 1:-1]
            + lum[1:-1, :-2]
            + lum[1:-1, 2:]
            - 4.0 * lum[1:-1, 1:-1]
        )
        scores[t] = float(np.std(lap) / (float(np.std(lum)) + 0.03))
    return scores


def _compute_adaptive_alpha(seg_rgb_f32, track_boxes, track_rects, *, src_h, src_w, frame_weights=None):
    """Compute per-frame (face_px, sharpness, alpha) using scale + sharpness C1 ramp."""
    fw = np.maximum(0.0, track_rects[:, 2] * track_boxes[:, 2])
    fh = np.maximum(0.0, track_rects[:, 3] * track_boxes[:, 3])
    face_px = np.sqrt(np.maximum(1.0, fw * fh)).astype(np.float32, copy=False)
    sharpness = _compute_face_sharpness_scores(seg_rgb_f32, track_boxes, track_rects)

    eff_sharp_px = max(
        128.0,
        min(_vlm.ADAPTIVE_SHARP_FACE_PX, _vlm.ADAPTIVE_MAX_FRAME_RATIO * float(min(int(src_h), int(src_w)))),
    )
    denom = max(eff_sharp_px - _vlm.ADAPTIVE_SMALL_FACE_PX, 1.0)
    u_s = np.clip((face_px - _vlm.ADAPTIVE_SMALL_FACE_PX) / denom, 0.0, 1.0)
    alpha_scale = 1.0 - (3.0 * (u_s ** 2) - 2.0 * (u_s ** 3))
    # Tiny far-shot faces (<= ADAPTIVE_SMALL_FACE_PX) have inflated discrete pixel-grid
    # Laplacian solely from low pixel count, not high resolution -- only let sharpness
    # attenuate medium/large faces so far-shot faces receive full requested denoise.
    alpha_sharp = 1.0 - 0.70 * (1.0 - alpha_scale) * _smoothstep(sharpness, _vlm.ADAPTIVE_SHARP_BLUR, _vlm.ADAPTIVE_SHARP_CRISP)
    blur_rescue = _vlm.ADAPTIVE_RESCUE_MAX * (
        1.0 - _smoothstep(sharpness, _vlm.ADAPTIVE_RESCUE_BLUR_LO, _vlm.ADAPTIVE_RESCUE_BLUR_HI)
    )
    raw_alpha = np.clip(np.maximum(alpha_scale * alpha_sharp, blur_rescue), 0.0, 1.0).astype(np.float32)
    alpha = _smooth_reflect_1d(raw_alpha, 7)
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32, copy=False)
    if frame_weights is not None:
        vis = (np.asarray(frame_weights, dtype=np.float32).reshape(-1) > 1e-4).astype(np.float32)
        if vis.shape == alpha.shape:
            alpha = np.ascontiguousarray(alpha * vis, dtype=np.float32)
    return face_px, sharpness, alpha


def _validate_ref_images_tensor(ref_images):
    """Validate optional ref_images strictly BEFORE any .cpu().float() copy to prevent Host OOM DoS."""
    import torch  # noqa: PLC0415

    if not isinstance(ref_images, torch.Tensor):
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images must be a 4D floating-point torch.Tensor [R, H, W, C], "
            f"got {type(ref_images).__name__}"
        )
    if ref_images.ndim != 4:
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images must be 4D [R, H, W, C], got shape {tuple(ref_images.shape)}"
        )
    if ref_images.dtype == torch.bool or not ref_images.is_floating_point():
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images must have floating-point dtype, got {ref_images.dtype}"
        )
    r_cnt, h_r, w_r, ch = (int(d) for d in ref_images.shape)
    if ch not in (3, 4):
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images channels must be 3 or 4, got {ch}"
        )
    if r_cnt < 1 or r_cnt > _vlm.REF_IMAGES_MAX_COUNT:
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images batch size {r_cnt} must be in [1, {_vlm.REF_IMAGES_MAX_COUNT}]"
        )
    if h_r < 16 or h_r > _vlm.REF_IMAGES_MAX_DIM or w_r < 16 or w_r > _vlm.REF_IMAGES_MAX_DIM:
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images spatial size ({h_r}, {w_r}) must be in [16, {_vlm.REF_IMAGES_MAX_DIM}]"
        )
    total_pixels = r_cnt * h_r * w_r
    if total_pixels > _vlm.REF_IMAGES_MAX_TOTAL_PIXELS:
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images total pixels {total_pixels} exceeds limit "
            f"{_vlm.REF_IMAGES_MAX_TOTAL_PIXELS}"
        )
    arr = np.ascontiguousarray(
        ref_images.detach().to(device="cpu", dtype=torch.float32).numpy(),
        dtype=np.float32,
    )
    if not np.all(np.isfinite(arr)):
        raise ValueError("QuantFuncRegionRefine: ref_images contain NaN or Inf values")
    return arr


def _upper_center_portrait_crop(img_hwc):
    """Fallback upper-center square portrait crop when no cached face detector is available."""
    h, w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    side = max(16, min(h, w, int(round(min(float(w), 0.75 * float(h))))))
    y0 = max(0, min(h - side, int(round(0.04 * float(h)))))
    x0 = max(0, min(w - side, (w - side) // 2))
    return np.ascontiguousarray(img_hwc[y0 : y0 + side, x0 : x0 + side, :], dtype=np.float32)


def _resize_rgb_hwc(img_hwc, target_h, target_w):
    """Bilinear-resize contiguous float32 [H, W, 3] image to (target_h, target_w, 3)."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as f_nn  # noqa: PLC0415

    h, w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    if h == int(target_h) and w == int(target_w):
        return np.ascontiguousarray(img_hwc[..., :3], dtype=np.float32)
    t = torch.from_numpy(np.ascontiguousarray(img_hwc[..., :3], dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
    resized = f_nn.interpolate(t, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
    return np.ascontiguousarray(resized.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy(), dtype=np.float32)


def _try_detect_ref_crops(ref_arr, detector_name=None):
    """Lazily invoke qf_face_detect.try_detect_single_face_crops (cached detector only, zero loading)."""
    fd_mod = _qf_fac_enh.loaded_submodule("qf_face_detect", __package__)
    fn = getattr(fd_mod, "try_detect_single_face_crops", None) if fd_mod is not None else None
    if not callable(fn):
        return None
    try:
        return fn(ref_arr, detector_name=detector_name)
    except Exception:  # noqa: BLE001
        return None


def _query_free_vram_bytes():
    """Return free GPU VRAM in bytes if available, else None."""
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        get_dev = getattr(mm, "get_torch_device", None)
        get_free = getattr(mm, "get_free_memory", None)
        if callable(get_dev) and callable(get_free):
            val = get_free(get_dev())
            if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                return int(val)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            free_b, _total_b = torch.cuda.mem_get_info()
            return int(free_b)
    except Exception:  # noqa: BLE001
        pass
    return None


def _effective_temporal_chunk_len(chunk_frames, overlap_frames, chunk_spec, free_vram_bytes=None):
    """Return `(eff_chunk, stride)` aligned to `chunk_spec=(P, I, P_lat)` under the 4-tier VRAM budget."""
    p, init_f, _p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
    if p <= 1:
        eff = max(1, int(chunk_frames))
        return eff, eff

    mid_vram_threshold = 16 * 1024**3
    high_vram_threshold = 22 * 1024**3
    mid_vram_chunk_cap = 65
    tight_high_vram_chunk_cap = 129
    if free_vram_bytes is not None and int(free_vram_bytes) < _vlm.LOW_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(int(chunk_frames), _vlm.LOW_VRAM_CHUNK_FRAMES)
    elif free_vram_bytes is not None and int(free_vram_bytes) < mid_vram_threshold:
        chunk_budget = min(int(chunk_frames), mid_vram_chunk_cap)
    elif free_vram_bytes is not None and int(free_vram_bytes) < high_vram_threshold:
        chunk_budget = min(int(chunk_frames), tight_high_vram_chunk_cap)
    else:
        chunk_budget = int(chunk_frames)

    q_min = max(0, math.ceil((_vlm.MIN_OVERLAP_FRAMES - init_f) / p))
    m = max(q_min + 1, (chunk_budget - init_f) // p)
    q = min(max(q_min, (int(overlap_frames) - init_f) // p), m - 1)
    eff_chunk = m * p + init_f
    stride = (m - q) * p
    return eff_chunk, stride


def _plan_temporal_chunks(seg_len, chunk_frames, overlap_frames, chunk_spec, free_vram_bytes=None):
    """Plan overlapping temporal windows `(w_s, w_e, t_lat_offset)` aligned to `chunk_spec=(P, I, P_lat)`.

    Computes `m` BEFORE clamping `q <= m - 1` so 6 GB low-VRAM budgets (`eff_chunk <= chunk_budget`)
    are strictly respected even when `overlap_frames` is large.
    """
    n = int(seg_len)
    if n <= 0:
        return []
    p, _init_f, p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
    if p <= 1 or n <= 1:
        return [(0, n, 0)]

    eff_chunk, stride = _effective_temporal_chunk_len(
        chunk_frames, overlap_frames, chunk_spec, free_vram_bytes=free_vram_bytes
    )

    if n <= eff_chunk:
        return [(0, n, 0)]

    windows = []
    w_s = 0
    while w_s < n:
        w_e = min(n, w_s + eff_chunk)
        t_lat_offset = (w_s // p) * p_lat
        windows.append((w_s, w_e, t_lat_offset))
        if w_e >= n:
            break
        w_s += stride
    return windows


def _coalesce_visible_spans(spans, *, max_merged_len, max_gap=48, frame_weights=None):
    """Coalesce adjacent active spans into a single chunk on high-VRAM GPUs without crossing ghost frames.

    Two adjacent spans `(ps, pe)` and `(ns, ne)` are merged iff:
      1. Inter-span gap `ns - pe <= max_gap` (avoids computing long crisp intermediate gaps);
      2. Combined span length `ne - ps <= max_merged_len` (fits in 1 temporal chunk, avoiding extra DiT pass);
      3. Every intermediate frame in `[pe, ns)` is visible (`frame_weights > 1e-4`), never bridging ghost frames.
    Intermediate crisp frames retain `alpha < ADAPTIVE_SKIP_ALPHA` -> `stitch_weights == 0.0` (bit-exact passthrough).
    """
    if len(spans) <= 1 or int(max_merged_len) <= 0:
        return list(spans)
    vis = None
    if frame_weights is not None:
        w_arr = np.asarray(frame_weights, dtype=np.float32).reshape(-1)
        vis = w_arr > 1e-4
    merged = [tuple(spans[0])]
    for ns, ne in spans[1:]:
        ps, pe = merged[-1]
        can_merge = (int(ns) - int(pe)) <= int(max_gap) and (int(ne) - int(ps)) <= int(max_merged_len)
        if can_merge and vis is not None and int(ns) > int(pe):
            if int(ns) > vis.shape[0] or not bool(np.all(vis[int(pe) : int(ns)])):
                can_merge = False
        if can_merge:
            merged[-1] = (int(ps), int(ne))
        else:
            merged.append((int(ns), int(ne)))
    return merged


def _find_active_spans(alpha_arr, *, thresh=_vlm.ADAPTIVE_SKIP_ALPHA, pad=4, merge_gap=16, frame_weights=None):
    """Return merged disjoint [start, end) active spans where alpha >= thresh (and visible), padded by +-pad frames."""
    seg_len = int(len(alpha_arr))
    if seg_len <= 0:
        return []
    vis = None
    if frame_weights is not None:
        w_arr = np.asarray(frame_weights, dtype=np.float32).reshape(-1)
        if w_arr.shape[0] == seg_len:
            vis = w_arr > 1e-4
    active = np.asarray(alpha_arr, dtype=np.float32) >= float(thresh)
    if vis is not None:
        active = active & vis
    if not bool(np.any(active)):
        return []
    raw_runs = []
    in_run = False
    run_s = 0
    for idx in range(seg_len):
        if active[idx] and not in_run:
            run_s = idx
            in_run = True
        elif not active[idx] and in_run:
            raw_runs.append((run_s, idx))
            in_run = False
    if in_run:
        raw_runs.append((run_s, seg_len))

    merged_runs = [raw_runs[0]]
    for r_s, r_e in raw_runs[1:]:
        prev_s, prev_e = merged_runs[-1]
        if r_s - prev_e <= int(merge_gap) and (vis is None or bool(np.all(vis[prev_e:r_s]))):
            merged_runs[-1] = (prev_s, max(prev_e, r_e))
        else:
            merged_runs.append((r_s, r_e))

    padded = []
    pad_i = max(0, int(pad))
    for r_s, r_e in merged_runs:
        p_s = r_s
        for _ in range(pad_i):
            if p_s <= 0 or (vis is not None and not bool(vis[p_s - 1])):
                break
            p_s -= 1
        p_e = r_e
        for _ in range(pad_i):
            if p_e >= seg_len or (vis is not None and not bool(vis[p_e])):
                break
            p_e += 1
        if padded and p_s <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], p_e))
        else:
            padded.append((p_s, p_e))
    return padded


def _resolve_span_mode(refine_mode, span_max_face_px):
    pol = _vlm._refine_v2_policy()
    if str(refine_mode) in ("refine", "redraw"):
        return str(refine_mode)
    return "redraw" if float(span_max_face_px) < pol.small_face_px else "refine"


def _resolve_span_canvas_size(
    base_canvas,
    span_face_px,
    span_alpha,
    *,
    adaptive_denoise,
    spatial_compression=8,
    refine_mode="auto",
):
    """Adapt crop canvas size: keep 384/320 on 48-79px refine (0 token tax); lift <48px/redraw to >=512."""
    pol = _vlm._refine_v2_policy()
    base = int(base_canvas)
    min_canvas = 384 if int(spatial_compression) >= 16 else 320
    fpx = np.asarray(span_face_px, dtype=np.float32)
    alpha = np.asarray(span_alpha, dtype=np.float32)
    strong_mask = alpha >= 0.50
    active_mask = strong_mask if bool(np.any(strong_mask)) else (alpha >= _vlm.ADAPTIVE_SKIP_ALPHA)
    active_px = fpx[active_mask] if bool(np.any(active_mask)) else fpx
    span_max_face_px = float(np.max(active_px)) if active_px.size > 0 else float(base)

    eff_mode = _resolve_span_mode(refine_mode, span_max_face_px)
    if eff_mode == "redraw":
        return max(base, pol.redraw_canvas_min), span_max_face_px

    if not adaptive_denoise or base <= min_canvas:
        return base, span_max_face_px
    if span_max_face_px < 80.0:
        return min(base, min_canvas), span_max_face_px
    if span_max_face_px < 130.0:
        return min(base, max(384, min_canvas)), span_max_face_px
    return base, span_max_face_px


def _tighten_small_face_crop_geometry(span_boxes, span_rects, span_kpts_norm, *, target_cf=None):
    """Concentrically tighten square crop boxes toward crop_factor=1.65 for small-face redraw tokens."""
    pol = _vlm._refine_v2_policy()
    cf = pol.small_face_crop_factor if target_cf is None else float(target_cf)
    boxes = np.array(span_boxes, dtype=np.float32, copy=True)
    rects = np.array(span_rects, dtype=np.float32, copy=True)
    kpts = np.array(span_kpts_norm, dtype=np.float32, copy=True) if span_kpts_norm is not None else None
    n = int(boxes.shape[0])
    for t in range(n):
        bx, by, bw, bh = (float(v) for v in boxes[t])
        if bw <= 1e-3 or bh <= 1e-3:
            continue
        rx, ry, rw, rh = (float(v) for v in rects[t])
        fw = max(1.0, rw * bw)
        fh = max(1.0, rh * bh)
        target_side = max(fw, fh) * cf
        if target_side >= bw - 1.0:
            continue
        scale = max(0.25, min(1.0, target_side / bw))
        cx_c = bx + 0.5 * bw
        cy_c = by + 0.5 * bh
        new_bw = bw * scale
        new_bh = bh * scale
        boxes[t, 0] = cx_c - 0.5 * new_bw
        boxes[t, 1] = cy_c - 0.5 * new_bh
        boxes[t, 2] = new_bw
        boxes[t, 3] = new_bh
        rects[t, 0] = 0.5 + (rx - 0.5) / scale
        rects[t, 1] = 0.5 + (ry - 0.5) / scale
        rects[t, 2] = rw / scale
        rects[t, 3] = rh / scale
        if kpts is not None:
            row = kpts[t]
            if bool(np.all(np.isfinite(row))):
                kpts[t, 0::2] = 0.5 + (row[0::2] - 0.5) / scale
                kpts[t, 1::2] = 0.5 + (row[1::2] - 0.5) / scale
    return (
        np.ascontiguousarray(boxes, dtype=np.float32),
        np.ascontiguousarray(rects, dtype=np.float32),
        np.ascontiguousarray(kpts, dtype=np.float32) if kpts is not None else None,
    )


def _build_repaint_latent_mask(rects_norm, lat_h, lat_w, target_frames=1):
    """Build soft float32 inner-face edit mask [T_or_B, 1, lat_h, lat_w] for zero-weight outer RePaint."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as f_nn  # noqa: PLC0415

    lh = max(1, int(lat_h))
    lw = max(1, int(lat_w))
    r_arr = np.asarray(rects_norm, dtype=np.float32)
    n = max(1, int(r_arr.shape[0]))
    masks = torch.zeros((n, 1, lh, lw), dtype=torch.float32)
    for t in range(n):
        rx, ry, rw, rh = (float(v) for v in r_arr[t])
        pad_x = 0.18 * rw
        pad_y = 0.18 * rh
        x0 = max(0, min(lw - 1, int(math.floor((rx - pad_x) * lw))))
        y0 = max(0, min(lh - 1, int(math.floor((ry - pad_y) * lh))))
        x1 = max(x0 + 1, min(lw, int(math.ceil((rx + rw + pad_x) * lw))))
        y1 = max(y0 + 1, min(lh, int(math.ceil((ry + rh + pad_y) * lh))))
        masks[t, 0, y0:y1, x0:x1] = 1.0
    if lh >= 3 and lw >= 3:
        # Two smooth 3x3 passes keep facial cheeks/eye corners strictly 1.0 and taper across >=2 DiT patches.
        masks = f_nn.avg_pool2d(masks, kernel_size=3, stride=1, padding=1)
        masks = f_nn.avg_pool2d(masks, kernel_size=3, stride=1, padding=1)
        masks = torch.clamp(masks, 0.0, 1.0)
    if int(target_frames) > 1 and n > 1:
        # Reshape into 5D [1, 1, N, lh, lw] and resample temporally to target_frames.
        m5 = masks.permute(1, 0, 2, 3).unsqueeze(0)
        if n != int(target_frames):
            m5 = f_nn.interpolate(m5, size=(int(target_frames), lh, lw), mode="trilinear", align_corners=False)
        return torch.clamp(m5, 0.0, 1.0)
    if int(target_frames) > 1:
        return masks[:1].unsqueeze(2).expand(1, 1, int(target_frames), lh, lw).clone()
    return masks


def _split_zoom_alpha_span(span_s, span_e, active_alpha, frame_weights, chunk_spec):
    """Split a long push-in/pull-out span along native model period (p_period) with p_init frame overlap."""
    pol = _vlm._refine_v2_policy()
    p_period, p_init, _p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
    span_len = int(span_e) - int(span_s)
    if p_period <= 1 or span_len < 2 * p_period + p_init:
        return [{"span": (int(span_s), int(span_e)), "ov_start": None, "ov_len": 0, "role": "single", "use_p85": False}]

    sub_a = np.asarray(active_alpha[span_s:span_e], dtype=np.float32)
    vis = np.asarray(frame_weights[span_s:span_e], dtype=np.float32) > 1e-4
    act_mask = vis & (sub_a >= _vlm.ADAPTIVE_SKIP_ALPHA)
    act_vals = sub_a[act_mask]
    min_act_tot = max(2 * p_period + p_init, pol.zoom_min_active_frames)
    if act_vals.size < min_act_tot or (float(np.max(act_vals)) - float(np.min(act_vals))) <= pol.zoom_alpha_range_thresh:
        return [{"span": (int(span_s), int(span_e)), "ov_start": None, "ov_len": 0, "role": "single", "use_p85": False}]

    min_left_act = max(p_period, pol.zoom_min_side_active)
    min_right_act = max(p_period + p_init, pol.zoom_min_side_active)
    best_cut = None
    best_score = -1.0
    max_k = (span_len - p_period - p_init) // p_period
    for k in range(1, max_k + 1):
        cut = k * p_period
        if cut < p_period or (span_len - cut) < (p_period + p_init):
            continue
        la = sub_a[:cut][act_mask[:cut]]
        ra = sub_a[cut:][act_mask[cut:]]
        if la.size < min_left_act or ra.size < min_right_act:
            continue
        dp85 = abs(
            float(np.percentile(la, pol.zoom_alpha_percentile))
            - float(np.percentile(ra, pol.zoom_alpha_percentile))
        )
        if dp85 < pol.zoom_p85_diff_min:
            continue
        score = dp85 + 0.1 * float(min(la.size, ra.size)) / float(span_len)
        if score > best_score:
            best_score = score
            best_cut = cut

    if best_cut is None:
        return [{"span": (int(span_s), int(span_e)), "ov_start": None, "ov_len": 0, "role": "single", "use_p85": False}]

    ov_start = int(span_s) + int(best_cut)
    return [
        {
            "span": (int(span_s), ov_start + p_init),
            "ov_start": ov_start,
            "ov_len": p_init,
            "role": "left",
            "use_p85": True,
        },
        {
            "span": (ov_start, int(span_e)),
            "ov_start": ov_start,
            "ov_len": p_init,
            "role": "right",
            "use_p85": True,
        },
    ]


def _apply_mild_unsharp_3x3(crops_np, strength=0.15):
    """Apply fast separable 3x3 unsharp mask to [N, H, W, 3] float32 crops prior to downsampling stitch."""
    s = float(strength)
    if s <= 0.0 or getattr(crops_np, "ndim", 0) != 4 or int(crops_np.shape[1]) < 3 or int(crops_np.shape[2]) < 3:
        return crops_np
    if isinstance(crops_np, np.ndarray):
        p = np.pad(crops_np, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        h_blur = 0.25 * p[:, :, :-2, :] + 0.50 * p[:, :, 1:-1, :] + 0.25 * p[:, :, 2:, :]
        blur = 0.25 * h_blur[:, :-2, :, :] + 0.50 * h_blur[:, 1:-1, :, :] + 0.25 * h_blur[:, 2:, :, :]
        return np.ascontiguousarray(np.clip(crops_np + s * (crops_np - blur), 0.0, 1.0), dtype=np.float32)

    import torch.nn.functional as f_nn  # noqa: PLC0415

    t_nchw = crops_np.permute(0, 3, 1, 2).contiguous()
    p = f_nn.pad(t_nchw, (1, 1, 1, 1), mode="replicate")
    h_blur = 0.25 * p[:, :, :, :-2] + 0.50 * p[:, :, :, 1:-1] + 0.25 * p[:, :, :, 2:]
    blur = 0.25 * h_blur[:, :, :-2, :] + 0.50 * h_blur[:, :, 1:-1, :] + 0.25 * h_blur[:, :, 2:, :]
    blur_nhwc = blur.permute(0, 2, 3, 1)
    return (crops_np + s * (crops_np - blur_nhwc)).clamp(0.0, 1.0).contiguous()


def _apply_low_freq_lighting_lock(refined_crops, src_crops, track_rects):
    """Suppress single-frame exposure flicker via 5-frame reflective Gaussian residual smoothing."""
    seg_len, canvas_h, canvas_w, _ = (int(d) for d in refined_crops.shape)
    if seg_len <= 1:
        return refined_crops
    if isinstance(refined_crops, np.ndarray) and isinstance(src_crops, np.ndarray):
        delta = np.zeros((seg_len, 3), dtype=np.float32)
        for t in range(seg_len):
            rx, ry, rw, rh = (float(v) for v in track_rects[t])
            x0 = max(0, min(canvas_w - 1, int(math.floor(rx * canvas_w))))
            y0 = max(0, min(canvas_h - 1, int(math.floor(ry * canvas_h))))
            x1 = max(x0 + 1, min(canvas_w, int(math.ceil((rx + rw) * canvas_w))))
            y1 = max(y0 + 1, min(canvas_h, int(math.ceil((ry + rh) * canvas_h))))
            diff_roi = refined_crops[t, y0:y1, x0:x1, :] - src_crops[t, y0:y1, x0:x1, :]
            delta[t] = np.mean(diff_roi, axis=(0, 1))
        delta_sm = _smooth_reflect_1d(delta, _vlm.COLOR_LOCK_SMOOTH_WINDOW)
        corr = (delta_sm - delta).reshape(seg_len, 1, 1, 3)
        return np.ascontiguousarray(np.clip(refined_crops + corr, 0.0, 1.0), dtype=np.float32)

    import torch  # noqa: PLC0415

    delta = np.zeros((seg_len, 3), dtype=np.float32)
    for t in range(seg_len):
        rx, ry, rw, rh = (float(v) for v in track_rects[t])
        x0 = max(0, min(canvas_w - 1, int(math.floor(rx * canvas_w))))
        y0 = max(0, min(canvas_h - 1, int(math.floor(ry * canvas_h))))
        x1 = max(x0 + 1, min(canvas_w, int(math.ceil((rx + rw) * canvas_w))))
        y1 = max(y0 + 1, min(canvas_h, int(math.ceil((ry + rh) * canvas_h))))
        diff_roi = refined_crops[t, y0:y1, x0:x1, :] - src_crops[t, y0:y1, x0:x1, :]
        m_t = diff_roi.mean(dim=(0, 1)) if hasattr(diff_roi, "mean") else np.mean(diff_roi, axis=(0, 1))
        delta[t] = (
            np.asarray(m_t, dtype=np.float32) if isinstance(m_t, np.ndarray) else _vlm._to_cpu_f32_contiguous(m_t)
        )
    delta_sm = _smooth_reflect_1d(delta, _vlm.COLOR_LOCK_SMOOTH_WINDOW)
    corr = (delta_sm - delta).reshape(seg_len, 1, 1, 3)
    corr_t = torch.from_numpy(np.ascontiguousarray(corr, dtype=np.float32)).to(
        device=refined_crops.device, dtype=torch.float32
    )
    return (refined_crops + corr_t).clamp(0.0, 1.0).contiguous()


def _validate_scalar_range(val, name, lo, hi, *, as_int=False):
    if isinstance(val, bool):
        raise ValueError(f"QuantFuncRegionRefine: {name} must be numeric, got bool {val!r}")
    if as_int:
        if not isinstance(val, int):
            raise ValueError(f"QuantFuncRegionRefine: {name} must be an integer, got {val!r}")
        out = int(val)
    else:
        if not isinstance(val, (int, float)):
            raise ValueError(f"QuantFuncRegionRefine: {name} must be numeric, got {val!r}")
        out = float(val)
        if not math.isfinite(out):
            raise ValueError(f"QuantFuncRegionRefine: {name} must be finite, got {val!r}")
    if out < lo or out > hi:
        raise ValueError(f"QuantFuncRegionRefine: {name}={out!r} must be in [{lo}, {hi}]")
    return out


def _sibling_import(name):
    """Import sibling QuantFunc module cleanly whether loaded as a package or standalone file."""
    rpkg = _qf_fac_enh.root_package(__package__)
    if rpkg:
        pkg_existing = sys.modules.get(f"{rpkg}.{name}")
        if pkg_existing is not None:
            return pkg_existing
        try:
            return __import__(f"{rpkg}.{name}", fromlist=[name])
        except Exception:  # noqa: BLE001
            pass
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    try:
        return __import__(name)
    except Exception:  # noqa: BLE001
        pass
    file_path = os.path.join(_qf_fac_enh.PLUGIN_ROOT, "qf_region_refine.py")
    if not file_path:
        return None
    sib_path = os.path.join(os.path.dirname(os.path.abspath(file_path)), f"{name}.py")
    if os.path.isfile(sib_path):
        try:
            spec = importlib.util.spec_from_file_location(name, sib_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
                return mod
        except Exception:  # noqa: BLE001
            sys.modules.pop(name, None)
    return None


def _face_id_model_choices():
    try:
        qfid = _sibling_import("qf_face_id")
        if qfid is not None and callable(getattr(qfid, "face_id_model_choices", None)):
            return qfid.face_id_model_choices()
    except Exception:  # noqa: BLE001
        pass
    return list(_vlm._FACE_ID_CONTROL_OPTIONS)


def _import_face_id_module():
    return _sibling_import("qf_face_id")


def _import_multigpu_modules():
    return _sibling_import("qf_multigpu"), _sibling_import("qf_engine")


def _enforce_multigpu_entitlement_direct(native, world_size, device_id=0, api_key_override=None):
    """Fail-closed section 8.7 multi-GPU entitlement probe when qf_engine helper is absent."""
    eff_world = int(world_size)
    if eff_world <= 1:
        return
    is_real_cdll = isinstance(native, _cabi.CDLL)
    qfc, _, _ = _vlm._import_qf_modules()
    if qfc is None:
        qfc = _vlm._import_qf_capi_fallback()
    if qfc is None:
        if is_real_cdll:
            raise RuntimeError("QuantFuncRegionRefine requires qf_capi for multi-GPU authorization")
        return
    ak = _sibling_import("qf_api_key")
    plat = "windows" if sys.platform == "win32" else ("darwin" if sys.platform == "darwin" else "linux")
    pkg_dir = _qf_fac_enh.PLUGIN_ROOT

    def _emit_or_fmt_auth(detail):
        hint = f"bin/{plat}/config.json"
        if ak is not None and callable(getattr(ak, "format_license_auth_error", None)):
            return ak.format_license_auth_error(detail, keyfile_hint=hint, emit_event=True)
        safe_detail = re.sub(
            r"qf_[A-Za-z0-9_-]{8,}",
            "qf_***",
            re.sub(
                r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\r\n\t]+",
                " ",
                re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", str("" if detail is None else detail)),
            ),
        )
        low_detail = safe_detail.lower()
        if "LIC_FILE_SECURITY" in safe_detail:
            return (
                "QuantFunc local file security check failed: verify ownership and permissions on your QuantFunc "
                f"config directory (see https://www.quantfunc.com/install or https://www.quantfunc.com/account) "
                f"({safe_detail})."
            )
        if "API_KEY_REQUIRED" in safe_detail or "KM_NEED_KEY" in safe_detail:
            return (
                "QuantFunc API key required: sign in at https://www.quantfunc.com/account to get an API key "
                "(https://www.quantfunc.com/#pricing), and enter it (qf_...) in the loader's api_key field, "
                f"set QUANTFUNC_API_KEY, or update {hint} ({safe_detail})."
            )
        if "SUBSCRIPTION_PAST_DUE" in safe_detail:
            return (
                "QuantFunc subscription payment is past due: update your payment method at "
                f"https://www.quantfunc.com/account?tab=billing (https://www.quantfunc.com/#pricing) ({safe_detail})."
            )
        explicit_invalid = any(tok in low_detail for tok in ("invalid", "expired")) or bool(re.search(r"\b401\b", low_detail))
        if not explicit_invalid and (
            "SUBSCRIPTION_REQUIRED" in safe_detail
            or "subscription" in low_detail
            or "multi-gpu" in low_detail
            or "license required" in low_detail
        ):
            return (
                "QuantFunc subscription is inactive or required: manage your subscription at "
                "https://www.quantfunc.com/account (https://www.quantfunc.com/#pricing), or enter an API key (qf_...) "
                f"in the loader's api_key field, set QUANTFUNC_API_KEY, or update {hint} ({safe_detail})."
            )
        return (
            f"Your QuantFunc API key is invalid or expired. Please sign in at https://www.quantfunc.com/account "
            f"to purchase a valid license (https://www.quantfunc.com/#pricing), or enter a valid API key (qf_...) "
            f"in the loader's api_key field, set QUANTFUNC_API_KEY, or update {hint} ({safe_detail})."
        )

    def _last_err_text():
        fn = getattr(native, "qf_last_error", None)
        if not callable(fn):
            return "(none)"
        try:
            raw = fn()
            txt = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
            return txt.strip() or "(none)"
        except Exception:  # noqa: BLE001
            return "(none)"

    auth_fn = getattr(native, "qf_auth_configure", None)
    if callable(auth_fn):
        raw_kf = _cs._resolve_keyfile_override_env() or os.path.join(pkg_dir, "bin", plat, "config.json")
        u_doc, d_doc = {}, {}
        for path, target in (
            (raw_kf, u_doc),
            (os.path.join(os.path.dirname(raw_kf), "config.default.json"), d_doc),
        ):
            if os.path.isfile(path):
                try:
                    with open(path, encoding="utf-8") as fh:
                        loaded = json.load(fh)
                    if isinstance(loaded, dict):
                        target.update(loaded)
                except (OSError, ValueError):
                    pass
        ov_key = None
        if isinstance(api_key_override, str) and api_key_override.strip():
            ov_s = api_key_override.strip()
            if (
                ak is not None
                and ov_s.startswith(getattr(ak, "REF_PREFIX", "qfk:"))
                and callable(getattr(ak, "field_key", None))
            ):
                ov_key = ak.field_key(ov_s)
            else:
                ov_key = ov_s
        eff_key = ov_key or os.environ.get("QUANTFUNC_API_KEY", "").strip() or (
            str(u_doc.get("api_key") or d_doc.get("api_key") or "").strip()
        )
        eff_url = (
            os.environ.get("QF_SERVER_URL", "").strip()
            or str(u_doc.get("server_url") or d_doc.get("server_url") or "").strip()
            or "https://service.quantfunc.com"
        )
        _qfe_mod = _sibling_import("qf_engine")
        if _qfe_mod is not None and callable(getattr(_qfe_mod, "_default_cache_dir", None)):
            eff_cache = _qfe_mod._default_cache_dir()
        else:
            eff_cache = os.environ.get("QF_CACHE_DIR", "").strip()
            if not eff_cache:
                if os.name == "nt":
                    _la = os.environ.get("LOCALAPPDATA", "").strip()
                    eff_cache = os.path.join(_la, "quantfunc") if _la else ""
                else:
                    _xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
                    eff_cache = os.path.join(_xdg, "quantfunc") if _xdg else ""
            if not eff_cache:
                try:
                    _home = os.path.expanduser("~")
                except Exception:  # noqa: BLE001
                    _home = ""
                eff_cache = (
                    os.path.join(_home, ".cache", "quantfunc")
                    if (_home and _home != "~")
                    else os.path.join(pkg_dir, "cache")
                )
        try:
            os.makedirs(eff_cache, exist_ok=True)
        except OSError:
            pass
        if _qfe_mod is not None and callable(getattr(_qfe_mod, "get_plugin_code", None)):
            eff_promo = _qfe_mod.get_plugin_code() or ""
        else:
            eff_promo = qfc._resolve_env_plugin_promo_code()
        eff_fallbacks = qfc._resolve_fallback_endpoints(u_doc, d_doc)
        acfg, auth_fn = qfc._bind_and_build_auth_config(
            native,
            server_url=eff_url,
            api_key=eff_key,
            cache_dir=eff_cache,
            device_id=max(0, int(device_id)),
            plugin_promo_code=eff_promo,
            fallback_endpoints=eff_fallbacks,
            engine_version_fn=None,
        )
        _bypass_cm = (
            getattr(_qfe_mod, "auth_sync_external_bypass", None) if _qfe_mod is not None else None
        )
        if callable(_bypass_cm):
            with _bypass_cm(native):
                st_ac = int(auth_fn(_cabi.byref(acfg)))
        else:
            _clear_auth_cache_fn = (
                getattr(_qfe_mod, "clear_auth_sync_cache", None) if _qfe_mod is not None else None
            )
            if callable(_clear_auth_cache_fn):
                _clear_auth_cache_fn(native)
            try:
                st_ac = int(auth_fn(_cabi.byref(acfg)))
            finally:
                if callable(_clear_auth_cache_fn):
                    _clear_auth_cache_fn(native)
        if st_ac != qfc.QF_OK:
            detail = _last_err_text()
            if st_ac == qfc.QF_ERR_AUTH:
                raise RuntimeError(_emit_or_fmt_auth(detail))
            raise RuntimeError(f"qf_auth_configure failed (status {st_ac}): {detail}")
    elif is_real_cdll:
        raise RuntimeError("QuantFunc engine library is missing qf_auth_configure")

    plan_fn = getattr(native, "qf_upscale_plan_tiles", None)
    if not callable(plan_fn):
        if is_real_cdll:
            raise RuntimeError("QuantFunc engine library is missing qf_upscale_plan_tiles for multi-GPU authorization")
        return
    def_fn = getattr(native, "qf_default_upscale_tile_plan_params", None)
    p = def_fn() if callable(def_fn) else qfc.QFUpscaleTilePlanParams(struct_size=_cabi.sizeof(qfc.QFUpscaleTilePlanParams))
    if getattr(p, "struct_size", 0) == 0:
        p.struct_size = _cabi.sizeof(qfc.QFUpscaleTilePlanParams)
    out_tiles = _cabi.c_int32(0)
    p.full_height = 64
    p.full_width = 64
    p.num_frames = 1
    p.scale_factor = 2
    p.align_multiple = 16
    p.rank = 0
    p.world_size = eff_world
    p.flags = int(getattr(p, "flags", 0) or 0) | qfc.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD
    p.out_tiles = None
    p.out_tiles_cap = 0
    p.out_num_tiles = _cabi.pointer(out_tiles)
    st = int(plan_fn(_cabi.byref(p)))
    if st != qfc.QF_OK:
        detail = _last_err_text()
        if st == qfc.QF_ERR_AUTH:
            raise RuntimeError(_emit_or_fmt_auth(detail))
        raise RuntimeError(f"QuantFunc multi-GPU authorization failed (status {st}): {detail}")


def _extract_upstream_minimax_refs(positive):
    all_refs = []
    img_refs = []
    for _t, meta in (positive or ()):
        if not isinstance(meta, dict):
            continue
        for r in (meta.get("minimax_refs") or ()):
            if isinstance(r, dict):
                all_refs.append(r)
                if r.get("kind") == "image":
                    img_refs.append(r)
    return all_refs, img_refs


def _processing_interrupted():
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        fn = getattr(mm, "processing_interrupted", None)
        return bool(callable(fn) and fn())
    except Exception:  # noqa: BLE001
        return False


def _is_cuda_oom_error(exc):
    try:
        import torch  # noqa: PLC0415

        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:  # noqa: BLE001
        pass
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "oom" in msg
