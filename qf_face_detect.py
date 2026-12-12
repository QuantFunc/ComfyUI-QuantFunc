"""QuantFunc Face Detect node (`QuantFuncFaceDetect`).

Detector-only, model-agnostic region planning node that produces a standard
`QF_REGION_TRACK` payload consumed by `QuantFuncRegionRefine`.

Design invariants:
  - Zero MODEL / VAE / CONDITIONING inputs (completely decoupled from diffusion).
  - Pure ONNX detectors prioritized (default SCRFD-2.5G `2.5g_bnkps.onnx`),
    with strict 512 MiB file size cap, safe relative-path/symlink confinement, and zero
    automatic network downloads.
  - Strict lazy imports: ONNX paths never import `ultralytics`. Legacy `.pt` weights
    lazy-import `ultralytics` only when explicitly selected (local trusted pickle boundary).
  - Area-descending Top-K planning (`max_faces` in [1, 16]), large faces never skipped
    by default (`max_face_ratio=1.0`), optional shot-cut isolated per-shot planning
    (`schema_version=1` for single-shot / `schema_version=2` for multi-shot), 5-point
    landmark geometry gating + roll-spike filtering, and native `qf_enhance_plan_regions`.
"""

from collections import OrderedDict
import ctypes
import json
import logging
import math
import os
import re
import threading

import numpy as np

try:
    from . import qf_engine as _qfe_for_log
    _log = _qfe_for_log.logger(__name__)
except Exception:  # noqa: BLE001
    try:
        import qf_engine as _qfe_for_log
        _log = _qfe_for_log.logger(__name__)
    except Exception:  # noqa: BLE001
        _log = logging.getLogger(__name__)

DEFAULT_DETECTOR = "2.5g_bnkps.onnx"
DEFAULT_DETECTOR_DOWNLOAD_URL = (
    "https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx"
)
DEFAULT_DETECTOR_FALLBACK_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip"
)
_DETECTOR_SUBDIRS = ("facedetection", os.path.join("ultralytics", "bbox"), "ultralytics")
_FOLDER_KEYS = ("facedetection", "ultralytics_bbox", "ultralytics")
_SUPPORTED_EXTS = (".onnx", ".pt")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_ENHANCE_REQUIRED_SYMBOLS = (
    "qf_enhance_plan_regions",
    "qf_enhance_crop_regions",
    "qf_enhance_stitch_regions",
    "qf_enhance_progressive_step",
)

# Shot-cut detection and 5-point landmark gating policy constants (non-model UI/tracking policy).
SHOT_CUT_HIST_THRESH = 0.45
SHOT_CUT_PIXEL_THRESH = 0.18
SHOT_CUT_HIST_PURE_THRESH = 0.62
SHOT_CUT_MAD_K = 4.5
SHOT_CUT_MIN_FRAMES = 6
KPTS_MIN_EYE_PX = 6.0
KPTS_MIN_EYE_RATIO = 0.18
KPTS_ROLL_SPIKE_DEG = 18.0
KPTS_ROLL_SMOOTH_WINDOW = 9
KPTS_MAX_ROLL_DEG = 35.0
_GPU_PREP_MAX_UPLOAD_BYTES = 96 * 1024 * 1024

_DETECTOR_CACHE = OrderedDict()
_DETECTOR_CACHE_LOCK = threading.Lock()
_SCRFD_ANCHOR_CACHE = OrderedDict()
_YUNET_ANCHOR_CACHE = OrderedDict()
_ANCHOR_CACHE_LOCK = threading.Lock()


# -- Native enhance C-API bridge (prefers qf_capi/qf_engine exports when present) --

class _FallbackQFRegionDet(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_float),
        ("y0", ctypes.c_float),
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("frame_index", ctypes.c_int32),
        ("has_kpts", ctypes.c_uint32),
        ("kpts", ctypes.c_float * 10),
    ]


class _FallbackQFEnhancePlanRegionsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("num_frames", ctypes.c_int32),
        ("frame_width", ctypes.c_int32),
        ("frame_height", ctypes.c_int32),
        ("detections", ctypes.POINTER(_FallbackQFRegionDet)),
        ("num_detections", ctypes.c_int32),
        ("max_regions", ctypes.c_int32),
        ("crop_factor", ctypes.c_float),
        ("min_region_px", ctypes.c_float),
        ("max_region_ratio", ctypes.c_float),
        ("min_confidence", ctypes.c_float),
        ("smooth_pos_window", ctypes.c_int32),
        ("smooth_size_window", ctypes.c_int32),
        ("smooth_weight_window", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
        ("out_crop_boxes", ctypes.POINTER(ctypes.c_float)),
        ("out_crop_boxes_capacity", ctypes.c_size_t),
        ("out_region_rects_norm", ctypes.POINTER(ctypes.c_float)),
        ("out_region_rects_capacity", ctypes.c_size_t),
        ("out_frame_weights", ctypes.POINTER(ctypes.c_float)),
        ("out_frame_weights_capacity", ctypes.c_size_t),
        ("out_roll_angles", ctypes.POINTER(ctypes.c_float)),
        ("out_roll_angles_capacity", ctypes.c_size_t),
        ("out_track_areas", ctypes.POINTER(ctypes.c_float)),
        ("out_track_areas_capacity", ctypes.c_size_t),
        ("out_num_tracks", ctypes.POINTER(ctypes.c_int32)),
    ]


def _import_qf_modules():
    """Lazily load sibling qf_capi and qf_engine modules whether imported as package or standalone."""
    qfc = None
    qfe = None
    if __package__:
        try:
            from . import qf_capi as qfc  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfc = None
        try:
            from . import qf_engine as qfe  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfe = None
    if qfc is None:
        try:
            import qf_capi as qfc  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfc = None
    if qfe is None:
        try:
            import qf_engine as qfe  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfe = None
    return qfc, qfe


def _get_plan_structs():
    qfc, qfe = _import_qf_modules()
    det_cls = (
        getattr(qfc, "QFRegionDet", None)
        or getattr(qfe, "QFRegionDet", None)
        or _FallbackQFRegionDet
    )
    params_cls = (
        getattr(qfc, "QFEnhancePlanRegionsParams", None)
        or getattr(qfe, "QFEnhancePlanRegionsParams", None)
        or _FallbackQFEnhancePlanRegionsParams
    )
    return det_cls, params_cls


def _require_enhance_lib(lib=None):
    """Obtain a native library guaranteed to expose all 4 qf_enhance_* symbols, or fail closed."""
    _, qfe = _import_qf_modules()
    if lib is None:
        if qfe is not None and callable(getattr(qfe, "require_native_enhance_api", None)):
            return qfe.require_native_enhance_api()
        if qfe is not None and callable(getattr(qfe, "load_lib", None)):
            lib = qfe.load_lib()
        else:
            raise RuntimeError(
                "QuantFuncFaceDetect: QuantFunc engine library is unavailable; "
                "install or update QuantFunc PC Engine (run 'python update.py --engine-only')."
            )
    else:
        if qfe is not None and callable(getattr(qfe, "require_native_enhance_api", None)):
            try:
                return qfe.require_native_enhance_api(lib)
            except TypeError:
                pass
    has_fn = getattr(qfe, "has_native_enhance_api", None) if qfe is not None else None
    if callable(has_fn):
        if not has_fn(lib):
            raise RuntimeError(
                "QuantFuncFaceDetect: loaded QuantFunc PC Engine does not expose the native "
                "enhancement API (qf_enhance_*); upgrade QuantFunc PC Engine "
                "(run 'python update.py --engine-only')."
            )
        return lib
    missing = [name for name in _ENHANCE_REQUIRED_SYMBOLS if not callable(getattr(lib, name, None))]
    if missing:
        raise RuntimeError(
            f"QuantFuncFaceDetect: loaded QuantFunc PC Engine is missing native enhancement "
            f"symbol(s) {', '.join(missing)}; upgrade QuantFunc PC Engine "
            f"(run 'python update.py --engine-only')."
        )
    return lib


def _last_err_text(lib):
    _, qfe = _import_qf_modules()
    if qfe is not None and callable(getattr(qfe, "last_err", None)):
        try:
            return qfe.last_err(lib)
        except Exception:  # noqa: BLE001
            pass
    fn = getattr(lib, "qf_last_error", None)
    if callable(fn):
        try:
            raw = fn()
            if isinstance(raw, bytes):
                return raw.decode("utf-8", "replace")
            return str(raw or "")
        except Exception:  # noqa: BLE001
            pass
    return "unknown engine error"


# -- Detector discovery & strict path confinement --

def _detector_search_roots(folder_paths_mod=None, search_roots=None):
    """Return ordered existing/configured search roots for face detector weights."""
    if search_roots is not None:
        return [os.fspath(r) for r in search_roots if isinstance(r, (str, os.PathLike)) and os.fspath(r)]
    fp = folder_paths_mod
    if fp is None:
        try:
            import folder_paths as fp  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            fp = None
    roots = []
    seen = set()

    def _add(path):
        if not path:
            return
        norm = os.path.normpath(os.fspath(path))
        if norm not in seen:
            seen.add(norm)
            roots.append(norm)

    if fp is not None:
        get_paths = getattr(fp, "get_folder_paths", None)
        if callable(get_paths):
            for key in _FOLDER_KEYS:
                try:
                    for item in get_paths(key) or ():
                        _add(item)
                except Exception:  # noqa: BLE001
                    continue
        models_dir = getattr(fp, "models_dir", None)
        if isinstance(models_dir, (str, os.PathLike)) and os.fspath(models_dir):
            base = os.fspath(models_dir)
            for sub in _DETECTOR_SUBDIRS:
                _add(os.path.join(base, sub))
    return roots


def validate_detector_name(detector_name):
    """Validate relative detector filename (reject absolute, drive, UNC, traversal, NUL, bad ext)."""
    if not isinstance(detector_name, str):
        raise ValueError(
            f"QuantFuncFaceDetect: detector must be a string, got {type(detector_name).__name__}"
        )
    if not detector_name or detector_name != detector_name.strip():
        raise ValueError(
            f"QuantFuncFaceDetect: detector must be a non-empty relative filename without "
            f"leading/trailing whitespace, got {detector_name!r}"
        )
    if "\x00" in detector_name:
        raise ValueError("QuantFuncFaceDetect: detector must not contain NUL bytes")
    if _DRIVE_PREFIX_RE.match(detector_name):
        raise ValueError(f"QuantFuncFaceDetect: drive-prefixed path is not allowed: {detector_name!r}")
    if os.path.isabs(detector_name) or detector_name.startswith(("/", "\\")):
        raise ValueError(f"QuantFuncFaceDetect: absolute or UNC path is not allowed: {detector_name!r}")
    if os.sep != "\\" and "\\" in detector_name:
        raise ValueError(f"QuantFuncFaceDetect: backslash is not allowed in detector path: {detector_name!r}")
    norm = detector_name.replace("\\", "/") if os.sep == "\\" else detector_name
    parts = norm.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise ValueError(f"QuantFuncFaceDetect: invalid path segment in detector: {detector_name!r}")
    base = parts[-1]
    low = base.lower()
    matched_ext = next((ext for ext in _SUPPORTED_EXTS if low.endswith(ext)), None)
    if matched_ext is None:
        raise ValueError(
            f"QuantFuncFaceDetect: detector must end with .onnx or .pt, got {detector_name!r}"
        )
    stem = base[: -len(matched_ext)]
    if not stem or not stem.strip():
        raise ValueError(f"QuantFuncFaceDetect: detector must have a non-empty filename stem: {detector_name!r}")
    return tuple(parts), matched_ext


def _verify_detector_candidate(candidate, real_roots, detector_name, ext):
    """Verify candidate is a regular file confined within registered roots and within size limits."""
    max_onnx_bytes = 512 * 1024 * 1024
    if os.path.isdir(candidate):
        raise ValueError(
            f"QuantFuncFaceDetect: detector {detector_name!r} resolves to a directory, not a weight file"
        )
    if os.path.islink(candidate) and not os.path.exists(candidate):
        raise ValueError(f"QuantFuncFaceDetect: detector {detector_name!r} is a broken symlink")
    if not os.path.isfile(candidate):
        raise ValueError(f"QuantFuncFaceDetect: detector {detector_name!r} is not a regular file")
    cand_real = os.path.realpath(candidate)
    contained = False
    for root_real in real_roots:
        try:
            if os.path.commonpath([root_real, cand_real]) == root_real:
                contained = True
                break
        except ValueError:
            continue
    if not contained:
        raise ValueError(
            f"QuantFuncFaceDetect: detector {detector_name!r} resolves outside allowed detector directories"
        )
    if ext == ".onnx":
        try:
            size_bytes = os.stat(cand_real).st_size
        except OSError as exc:
            raise ValueError(f"QuantFuncFaceDetect: cannot stat ONNX detector {detector_name!r}: {exc}") from exc
        if size_bytes <= 0:
            raise ValueError(f"QuantFuncFaceDetect: ONNX detector {detector_name!r} is empty (0 bytes)")
        if size_bytes > max_onnx_bytes:
            raise ValueError(
                f"QuantFuncFaceDetect: ONNX detector {detector_name!r} size ({size_bytes} bytes) "
                f"exceeds maximum allowed limit ({max_onnx_bytes} bytes / 512 MiB)"
            )
    return cand_real


def _onnx_sort_key(rel_name):
    low = os.path.basename(rel_name).lower()
    if low == "2.5g_bnkps.onnx":
        rank = 0
    elif low == "det_2.5g.onnx":
        rank = 1
    elif low.startswith("scrfd_2.5g"):
        rank = 2
    else:
        rank = 3
    return (rank, rel_name.lower(), rel_name)


def detector_choices(folder_paths_mod=None, search_roots=None):
    """Enumerate available face detectors with `.onnx` files first and `.pt` files after."""
    roots = _detector_search_roots(folder_paths_mod=folder_paths_mod, search_roots=search_roots)
    onnx_items = set()
    pt_items = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        root_real = os.path.realpath(root)
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in filenames:
                low = fname.lower()
                if not low.endswith(_SUPPORTED_EXTS):
                    continue
                full = os.path.join(dirpath, fname)
                if not os.path.isfile(full):
                    continue
                cand_real = os.path.realpath(full)
                try:
                    if os.path.commonpath([root_real, cand_real]) != root_real:
                        continue
                except ValueError:
                    continue
                rel = os.path.relpath(full, root).replace("\\", "/")
                if low.endswith(".onnx"):
                    onnx_items.add(rel)
                else:
                    pt_items.add(rel)
    ordered_onnx = sorted(onnx_items, key=_onnx_sort_key)
    ordered_pt = sorted(pt_items, key=lambda n: (n.lower(), n))
    combined = ordered_onnx + ordered_pt
    return combined if combined else [DEFAULT_DETECTOR]


def _pick_default_detector(choices):
    """Select the preferred default detector from choices (SCRFD-2.5G prioritized)."""
    for cand in choices:
        low = os.path.basename(cand).lower()
        if low == "2.5g_bnkps.onnx":
            return cand
    for cand in choices:
        low = os.path.basename(cand).lower()
        if low == "det_2.5g.onnx" or low.startswith("scrfd_2.5g"):
            return cand
    return choices[0] if choices else DEFAULT_DETECTOR


def resolve_detector_path(detector_name, folder_paths_mod=None, search_roots=None):
    """Resolve detector_name to a confined real file path, failing closed with placement instructions."""
    parts, ext = validate_detector_name(detector_name)
    rel_os = os.path.join(*parts)
    roots = _detector_search_roots(folder_paths_mod=folder_paths_mod, search_roots=search_roots)
    real_roots = [os.path.realpath(r) for r in roots]

    for root in roots:
        candidate = os.path.join(root, rel_os)
        if os.path.lexists(candidate):
            return _verify_detector_candidate(candidate, real_roots, detector_name, ext), ext

    raise FileNotFoundError(
        f"QuantFuncFaceDetect: detector weight {detector_name!r} was not found. "
        f"Automatic downloads are disabled. Download {DEFAULT_DETECTOR} from "
        f"{DEFAULT_DETECTOR_DOWNLOAD_URL} (or extract det_2.5g.onnx from {DEFAULT_DETECTOR_FALLBACK_URL}) "
        f"and place it in ComfyUI/models/facedetection/{DEFAULT_DETECTOR} "
        f"(or ComfyUI/models/ultralytics/bbox/; YuNet and YOLO-face ONNX are also supported)."
    )


def clear_detector_cache():
    """Clear cached detector sessions/models, anchor grids, and release memory."""
    with _DETECTOR_CACHE_LOCK:
        _DETECTOR_CACHE.clear()
    with _ANCHOR_CACHE_LOCK:
        _SCRFD_ANCHOR_CACHE.clear()
        _YUNET_ANCHOR_CACHE.clear()


# -- Pluggable ONNX / PT decoding helpers (pure NumPy, strict validation) --

def _nms_xyxy(boxes, scores, iou_thresh=0.4):
    """Pure-NumPy greedy NMS returning kept indices in descending score order."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x0 = boxes[:, 0]
    y0 = boxes[:, 1]
    x1 = boxes[:, 2]
    y1 = boxes[:, 3]
    areas = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    order = np.argsort(-scores, kind="mergesort")
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(x0[i], x0[rest])
        yy0 = np.maximum(y0[i], y0[rest])
        xx1 = np.minimum(x1[i], x1[rest])
        yy1 = np.minimum(y1[i], y1[rest])
        inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
        denom = areas[i] + areas[rest] - inter
        iou = np.where(denom > 0.0, inter / np.maximum(denom, 1e-12), 0.0)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


def _is_plausible_face_kpts(box, kpts):
    """Reject obvious non-face / back-of-head false positives using 5-point landmark geometry.

    Conservative by design so normal 20-35px frontal and profile faces are never dropped:
      1) Inverted vertical topology: eye midline clearly below mouth midline (eye_y > mouth_y + 0.08 * bh);
      2) Degenerate collapse: max(span_x, span_y) < 0.06 * min(bw, bh);
      3) Severe out-of-box drift: > 2 of 5 landmarks lie outside [-0.35, +1.35] normalized bbox.
    """
    if kpts is None:
        return True
    arr = np.asarray(kpts, dtype=np.float32).reshape(-1)
    if arr.shape != (10,) or not np.all(np.isfinite(arr)):
        return False
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = x1 - x0
    bh = y1 - y0
    if not (math.isfinite(bw) and math.isfinite(bh)) or bw <= 0.0 or bh <= 0.0:
        return False
    xs = arr[0::2]
    ys = arr[1::2]
    eye_y = 0.5 * (float(ys[0]) + float(ys[1]))
    mouth_y = 0.5 * (float(ys[3]) + float(ys[4]))
    if eye_y > mouth_y + 0.08 * bh:
        return False
    span_x = float(np.max(xs) - np.min(xs))
    span_y = float(np.max(ys) - np.min(ys))
    if max(span_x, span_y) < 0.06 * min(bw, bh):
        return False
    nx = (xs - x0) / bw
    ny = (ys - y0) / bh
    out_of_bounds = int(np.sum((nx < -0.35) | (nx > 1.35) | (ny < -0.35) | (ny > 1.35)))
    if out_of_bounds > 2:
        return False
    return True


def _sanitize_five_point_kpts(box, kpts):
    """Validate 5-point face landmarks geometrically; return float32[10] or None (bbox stays intact).

    Enforces 5 geometry gates:
      1) All 5 points within [-0.15, +1.15] expanded bounding box;
      2) Horizontal eye order (re_x > le_x, no flipped eyes);
      3) Eye distance >= max(KPTS_MIN_EYE_PX, KPTS_MIN_EYE_RATIO * box_width);
      4) Nose below eye midline (nose_y > eye_y);
      5) Mouth midline below nose (mouth_y > nose_y).
    """
    if kpts is None:
        return None
    arr = np.asarray(kpts, dtype=np.float32).reshape(-1)
    if arr.shape != (10,) or not np.all(np.isfinite(arr)):
        return None
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    w = x1 - x0
    h = y1 - y0
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0.0 or h <= 0.0:
        return None
    margin_lo = -0.15
    margin_hi = 1.15
    nx = (arr[0::2] - x0) / w
    ny = (arr[1::2] - y0) / h
    if bool(np.any(nx < margin_lo) or np.any(nx > margin_hi) or np.any(ny < margin_lo) or np.any(ny > margin_hi)):
        return None
    le_x, le_y = float(arr[0]), float(arr[1])
    re_x, re_y = float(arr[2]), float(arr[3])
    if re_x <= le_x:
        return None
    eye_dist = math.hypot(re_x - le_x, re_y - le_y)
    if eye_dist < max(KPTS_MIN_EYE_PX, KPTS_MIN_EYE_RATIO * w):
        return None
    eye_y = 0.5 * (le_y + re_y)
    nose_y = float(arr[5])
    if nose_y <= eye_y:
        return None
    mouth_y = 0.5 * (float(arr[7]) + float(arr[9]))
    if mouth_y <= nose_y:
        return None
    return np.ascontiguousarray(arr, dtype=np.float32)


def _kpts_roll_deg(kpts):
    """Compute signed eye-line roll angle in degrees from 5-point landmarks."""
    return math.degrees(math.atan2(float(kpts[3]) - float(kpts[1]), float(kpts[2]) - float(kpts[0])))


def _det_match_neighbor_roll(det, candidates):
    """Find the spatially matching detection with valid kpts in an adjacent sampled frame."""
    if not candidates:
        return None
    x0, y0, x1, y1 = float(det["x0"]), float(det["y0"]), float(det["x1"]), float(det["y1"])
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    area = w * h
    max_dist = 1.5 * max(w, h)
    best_dist = None
    best_roll = None
    for cand in candidates:
        ckpts = cand.get("kpts")
        if ckpts is None:
            continue
        cx0, cy0, cx1, cy1 = float(cand["x0"]), float(cand["y0"]), float(cand["x1"]), float(cand["y1"])
        cw = max(1.0, cx1 - cx0)
        ch = max(1.0, cy1 - cy0)
        ccx = 0.5 * (cx0 + cx1)
        ccy = 0.5 * (cy0 + cy1)
        inter_w = max(0.0, min(x1, cx1) - max(x0, cx0))
        inter_h = max(0.0, min(y1, cy1) - max(y0, cy0))
        inter = inter_w * inter_h
        union = area + cw * ch - inter
        iou = inter / max(union, 1e-12)
        dist = math.hypot(ccx - cx, ccy - cy)
        if iou >= 0.1 or dist <= max(max_dist, 1.5 * max(cw, ch)):
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_roll = _kpts_roll_deg(ckpts)
    return best_roll


def _filter_roll_spikes_per_shot(detections, *, max_spike_deg=KPTS_ROLL_SPIKE_DEG):
    """Gate 5-point geometry and strip isolated single-frame eye-roll spikes (> max_spike_deg) within one shot."""
    if not detections:
        return []
    out = []
    for d in detections:
        item = dict(d)
        if item.get("kpts") is not None:
            box = (item["x0"], item["y0"], item["x1"], item["y1"])
            item["kpts"] = _sanitize_five_point_kpts(box, item["kpts"])
        out.append(item)
    by_frame = {}
    for idx, d in enumerate(out):
        by_frame.setdefault(int(d["frame_index"]), []).append((idx, d))
    frame_list = sorted(by_frame.keys())
    if len(frame_list) < 2:
        return out

    spike_thresh = float(max_spike_deg)
    strip_indices = []
    for fi, frame_idx in enumerate(frame_list):
        prev_cands = [d for _, d in by_frame[frame_list[fi - 1]]] if fi > 0 else None
        next_cands = [d for _, d in by_frame[frame_list[fi + 1]]] if fi + 1 < len(frame_list) else None
        prev2_cands = [d for _, d in by_frame[frame_list[fi - 2]]] if fi > 1 else None
        next2_cands = [d for _, d in by_frame[frame_list[fi + 2]]] if fi + 2 < len(frame_list) else None

        for idx, d in by_frame[frame_idx]:
            kpts = d.get("kpts")
            if kpts is None:
                continue
            roll_d = _kpts_roll_deg(kpts)
            prev_r = _det_match_neighbor_roll(d, prev_cands) if prev_cands is not None else None
            next_r = _det_match_neighbor_roll(d, next_cands) if next_cands is not None else None

            is_spike = False
            if prev_r is not None and next_r is not None:
                ref_r = 0.5 * (prev_r + next_r)
                if (
                    abs(roll_d - prev_r) > spike_thresh
                    and abs(roll_d - next_r) > spike_thresh
                    and abs(roll_d - ref_r) > spike_thresh
                ):
                    is_spike = True
            elif prev_r is None and next_r is not None:
                next2_r = _det_match_neighbor_roll(d, next2_cands) if next2_cands is not None else None
                if abs(roll_d - next_r) > spike_thresh and (
                    next2_r is None or abs(next_r - next2_r) <= spike_thresh
                ):
                    is_spike = True
            elif next_r is None and prev_r is not None:
                prev2_r = _det_match_neighbor_roll(d, prev2_cands) if prev2_cands is not None else None
                if abs(roll_d - prev_r) > spike_thresh and (
                    prev2_r is None or abs(prev_r - prev2_r) <= spike_thresh
                ):
                    is_spike = True

            if is_spike:
                strip_indices.append(idx)

    for idx in strip_indices:
        out[idx]["kpts"] = None
    return out


def _provider_name(provider):
    """Extract canonical provider name from either a string or an ORT (name, options) tuple."""
    if isinstance(provider, (tuple, list)) and len(provider) >= 1:
        return str(provider[0])
    return str(provider)


def _default_cuda_device_id(torch_mod):
    """Return active PyTorch CUDA device index, or 0 if CUDA is unavailable."""
    if torch_mod is None:
        return 0
    try:
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            return int(torch_mod.cuda.current_device())
    except Exception:  # noqa: BLE001
        pass
    return 0


def _cuda_free_bytes(torch_mod, device_id=0):
    """Return free CUDA VRAM in bytes for `device_id`, or 0 when CUDA/query is unavailable."""
    if torch_mod is None:
        return 0
    try:
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            free_b, _total_b = torch_mod.cuda.mem_get_info(int(device_id))
            return max(0, int(free_b))
    except Exception:  # noqa: BLE001
        pass
    return 0


def _compute_quad_hists_cpu(thumb, quad_slices, hist_bins=16):
    """Compute vectorized soft 16-bin per-quadrant RGB histograms on CPU (zero per-frame Python loops)."""
    n_frames = int(thumb.shape[0])
    n_quads = len(quad_slices)
    pos = thumb * float(hist_bins - 1)
    lo = np.minimum(np.floor(pos).astype(np.int32), hist_bins - 2)
    hi = lo + 1
    w_hi = pos - lo.astype(np.float32)
    w_lo = 1.0 - w_hi

    base = (
        np.arange(n_frames, dtype=np.int32)[:, None, None, None] * 3
        + np.arange(3, dtype=np.int32)[None, None, None, :]
    ) * int(hist_bins)
    total_bins = n_frames * 3 * int(hist_bins)

    hists = np.empty((n_frames, n_quads, 3, hist_bins), dtype=np.float32)
    for q_idx, (ys, xs) in enumerate(quad_slices):
        q_lo = lo[:, ys, xs, :]
        q_hi = hi[:, ys, xs, :]
        q_w_lo = w_lo[:, ys, xs, :]
        q_w_hi = w_hi[:, ys, xs, :]
        q_pix = max(int(q_lo.shape[1]) * int(q_lo.shape[2]), 1)
        inv_qpix = np.float32(1.0 / float(q_pix))
        idx_lo = (base + q_lo).ravel()
        idx_hi = (base + q_hi).ravel()
        acc = (
            np.bincount(idx_lo, weights=q_w_lo.ravel(), minlength=total_bins)
            + np.bincount(idx_hi, weights=q_w_hi.ravel(), minlength=total_bins)
        )
        hists[:, q_idx, :, :] = acc.reshape(n_frames, 3, hist_bins).astype(np.float32) * inv_qpix
    return hists


def _writable_contiguous_f32(arr):
    """Return a writable C-contiguous float32 ndarray (avoids torch.from_numpy read-only UserWarning)."""
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not out.flags.writeable:
        out = np.array(out, dtype=np.float32, copy=True, order="C")
    return out


def _onnx_pad_fill(backend):
    """Return letterbox pad fill value matching each ONNX backend's normalized zero-input."""
    if backend == "onnx_scrfd":
        return -127.5 / 128.0
    if backend == "onnx_yunet":
        return 0.0
    return 114.0 / 255.0


def _compute_shot_metrics_torch(thumb_src, quad_slices, *, hist_bins=16, device=None, torch_mod=None):
    """Compute soft 16-bin quadrant histograms + lag-1/lag-2 pixel L1 diffs via vectorized torch scatter_add_."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415

    is_tensor = hasattr(thumb_src, "detach") and callable(getattr(thumb_src, "detach", None))
    dev = torch_mod.device(device) if device is not None else torch_mod.device("cuda:0")
    with torch_mod.no_grad():
        if is_tensor:
            thumb_t = thumb_src.detach().to(device=dev, dtype=torch_mod.float32)
        else:
            thumb_t = torch_mod.from_numpy(_writable_contiguous_f32(thumb_src)).to(device=dev)
        if not bool(torch_mod.isfinite(thumb_t).all().item()):
            raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
        thumb_t = thumb_t.clamp(0.0, 1.0)

        n_frames = int(thumb_t.shape[0])
        n_quads = len(quad_slices)
        pos_t = thumb_t * float(hist_bins - 1)
        lo_t = torch_mod.floor(pos_t).to(dtype=torch_mod.int64).clamp(max=hist_bins - 2)
        hi_t = lo_t + 1
        w_hi_t = pos_t - lo_t.to(dtype=torch_mod.float32)
        w_lo_t = 1.0 - w_hi_t

        hists_t = torch_mod.zeros((n_frames, n_quads, 3, hist_bins), dtype=torch_mod.float32, device=dev)
        for q_idx, (ys, xs) in enumerate(quad_slices):
            q_lo = lo_t[:, ys, xs, :].permute(0, 3, 1, 2).reshape(n_frames, 3, -1)
            q_hi = hi_t[:, ys, xs, :].permute(0, 3, 1, 2).reshape(n_frames, 3, -1)
            q_w_lo = w_lo_t[:, ys, xs, :].permute(0, 3, 1, 2).reshape(n_frames, 3, -1)
            q_w_hi = w_hi_t[:, ys, xs, :].permute(0, 3, 1, 2).reshape(n_frames, 3, -1)
            q_pix = max(int(q_lo.shape[-1]), 1)
            q_buf = torch_mod.zeros((n_frames, 3, hist_bins), dtype=torch_mod.float32, device=dev)
            q_buf.scatter_add_(2, q_lo, q_w_lo)
            q_buf.scatter_add_(2, q_hi, q_w_hi)
            hists_t[:, q_idx, :, :] = q_buf * (1.0 / float(q_pix))

        hists_np = hists_t.to("cpu").numpy()
        d_pix_1 = np.zeros((n_frames,), dtype=np.float64)
        d_pix_1[1:] = torch_mod.abs(thumb_t[1:] - thumb_t[:-1]).mean(dim=(1, 2, 3)).to(
            device="cpu", dtype=torch_mod.float64
        ).numpy()
        d_pix_2 = np.zeros((n_frames,), dtype=np.float64)
        if n_frames >= 3:
            d_pix_2[2:] = torch_mod.abs(thumb_t[2:] - thumb_t[:-2]).mean(dim=(1, 2, 3)).to(
                device="cpu", dtype=torch_mod.float64
            ).numpy()
        del pos_t, lo_t, hi_t, w_hi_t, w_lo_t, hists_t
    return hists_np, d_pix_1, d_pix_2, thumb_t


def _detect_shot_cuts(
    images_nhwc,
    *,
    hist_thresh=SHOT_CUT_HIST_THRESH,
    pixel_thresh=SHOT_CUT_PIXEL_THRESH,
    hist_pure_thresh=SHOT_CUT_HIST_PURE_THRESH,
    mad_k=SHOT_CUT_MAD_K,
    min_frames=SHOT_CUT_MIN_FRAMES,
):
    """Detect hard shot cuts in O(N) with vectorized 2x2 soft histograms, 2-frame flash guard, and min-shot enforcement.

    Returns contiguous disjoint half-open shot intervals [(s_0, e_0), ...] covering [0, N).
    Single-frame or short videos (N < 2 * min_frames) always return [(0, N)].
    """
    is_tensor = hasattr(images_nhwc, "detach") and callable(getattr(images_nhwc, "detach", None))
    if is_tensor:
        arr = images_nhwc.detach()
    elif isinstance(images_nhwc, np.ndarray):
        arr = images_nhwc
    else:
        raise ValueError(
            f"QuantFuncFaceDetect: images_nhwc must be a 4D tensor/ndarray, got {type(images_nhwc).__name__}"
        )
    if arr.ndim != 4 or int(arr.shape[0]) < 1 or int(arr.shape[1]) < 1 or int(arr.shape[2]) < 1 or int(arr.shape[3]) < 3:
        raise ValueError(f"QuantFuncFaceDetect: invalid images_nhwc shape {tuple(arr.shape)}")
    n_frames = int(arr.shape[0])
    min_len = max(1, int(min_frames))
    if n_frames < 2 * min_len:
        return [(0, n_frames)]

    src_h, src_w = int(arr.shape[1]), int(arr.shape[2])
    if src_h >= 256 and src_w >= 256:
        arr_ds = arr[:, ::2, ::2, :3]
        ds_h, ds_w = int(arr_ds.shape[1]), int(arr_ds.shape[2])
        step_h = max(1, ds_h // 64)
        step_w = max(1, ds_w // 64)
        thumb_src = arr_ds[:, ::step_h, ::step_w, :]
    else:
        step = max(1, min(src_h, src_w) // 64)
        thumb_src = arr[:, ::step, ::step, :3]

    th, tw = int(thumb_src.shape[1]), int(thumb_src.shape[2])
    if th >= 2 and tw >= 2:
        mh, mw = th // 2, tw // 2
        quad_slices = (
            (slice(0, mh), slice(0, mw)),
            (slice(0, mh), slice(mw, tw)),
            (slice(mh, th), slice(0, mw)),
            (slice(mh, th), slice(mw, tw)),
        )
    else:
        quad_slices = ((slice(0, th), slice(0, tw)),)

    hist_bins = 16
    thumb = None
    thumb_gpu = None
    torch_mod = None
    used_gpu = False
    thumb_bytes = n_frames * th * tw * 3 * 4
    if n_frames * th * tw >= 32768:
        try:
            import torch as torch_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            torch_mod = None
        if torch_mod is not None:
            dev_id = _default_cuda_device_id(torch_mod)
            need_vram = max(256 * 1024 * 1024, thumb_bytes * 6)
            if _cuda_free_bytes(torch_mod, dev_id) >= need_vram:
                try:
                    hists, d_pix_1, d_pix_2, thumb_gpu = _compute_shot_metrics_torch(
                        thumb_src,
                        quad_slices,
                        hist_bins=hist_bins,
                        device=f"cuda:{dev_id}",
                        torch_mod=torch_mod,
                    )
                    used_gpu = True
                except ValueError:
                    raise
                except Exception:  # noqa: BLE001
                    thumb_gpu = None
                    used_gpu = False

    try:
        if not used_gpu:
            thumb_raw = thumb_src.float().to("cpu").numpy() if is_tensor else thumb_src
            thumb = np.ascontiguousarray(thumb_raw, dtype=np.float32)
            if not np.all(np.isfinite(thumb)):
                raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
            thumb = np.clip(thumb, 0.0, 1.0)
            hists = _compute_quad_hists_cpu(thumb, quad_slices, hist_bins=hist_bins)
            d_pix_1 = np.zeros((n_frames,), dtype=np.float64)
            d_pix_1[1:] = np.mean(np.abs(thumb[1:] - thumb[:-1]), axis=(1, 2, 3))
            d_pix_2 = np.zeros((n_frames,), dtype=np.float64)
            if n_frames >= 3:
                d_pix_2[2:] = np.mean(np.abs(thumb[2:] - thumb[:-2]), axis=(1, 2, 3))

        hist_w = 0.55
        pix_w = 0.45
        lag2_scale = 0.92
        d_hist_1 = np.zeros((n_frames,), dtype=np.float64)
        d_hist_1[1:] = 0.5 * np.mean(np.sum(np.abs(hists[1:] - hists[:-1]), axis=-1), axis=(1, 2))
        score_1 = hist_w * d_hist_1 + pix_w * d_pix_1

        d_hist_2 = np.zeros((n_frames,), dtype=np.float64)
        if n_frames >= 3:
            d_hist_2[2:] = 0.5 * np.mean(np.sum(np.abs(hists[2:] - hists[:-2]), axis=-1), axis=(1, 2))
        score_2 = lag2_scale * (hist_w * d_hist_2 + pix_w * d_pix_2)
        d_hist_2_scaled = lag2_scale * d_hist_2

        score = np.maximum(score_1, score_2)
        d_hist = np.maximum(d_hist_1, d_hist_2_scaled)

        med = float(np.median(score[1:]))
        mad = 1.4826 * float(np.median(np.abs(score[1:] - med)))
        base_thresh = hist_w * float(hist_thresh) + pix_w * float(pixel_thresh)
        t_eff = max(base_thresh, med + float(mad_k) * max(mad, 0.015))
        pure_thresh = float(hist_pure_thresh)

        def _pair_metrics(a, b):
            dh = 0.5 * float(np.mean(np.sum(np.abs(hists[b] - hists[a]), axis=-1)))
            if thumb_gpu is not None and torch_mod is not None:
                dp = float(torch_mod.abs(thumb_gpu[b] - thumb_gpu[a]).mean().item())
            else:
                dp = float(np.mean(np.abs(thumb[b] - thumb[a])))
            return dh, hist_w * dh + pix_w * dp

        # Flash guard: reject candidates where frames across a 1- or 2-frame spike return to the same shot.
        # Lag-2 blended-cut candidates check strictly outside the blended transition frame (t - 1).
        flash_return_scale = 0.75
        flash_sc_lim = flash_return_scale * t_eff
        flash_dh_lim = flash_return_scale * pure_thresh
        lag1_flash_pairs = ((-1, 1), (-1, 2), (-2, 1), (-2, 0), (-3, 0), (-2, 2), (-3, 3))
        lag2_flash_pairs = ((-2, 1), (-2, 2), (-3, 0), (-3, 1), (-3, 2), (-4, 0), (-3, 3))

        candidates = []
        for t in range(min_len, n_frames - min_len + 1):
            hit_lag1 = (score_1[t] >= t_eff) or (d_hist_1[t] >= pure_thresh)
            hit_lag2 = (score_2[t] >= t_eff) or (d_hist_2_scaled[t] >= pure_thresh)
            if not (hit_lag1 or hit_lag2):
                continue
            guard_pairs = lag1_flash_pairs if hit_lag1 else lag2_flash_pairs
            is_flash = False
            for a_off, b_off in guard_pairs:
                a_idx = t + a_off
                b_idx = t + b_off
                if 0 <= a_idx < n_frames and 0 <= b_idx < n_frames:
                    dh_pair, sc_pair = _pair_metrics(a_idx, b_idx)
                    if sc_pair < flash_sc_lim and dh_pair < flash_dh_lim:
                        is_flash = True
                        break
            if not is_flash:
                candidates.append(t)

        if not candidates:
            return [(0, n_frames)]

        # Greedy selection by descending score enforcing min_len spacing from boundaries and other cuts.
        candidates.sort(key=lambda idx: (-float(score[idx]), -float(d_hist[idx]), idx))
        chosen = []
        for t in candidates:
            if all(abs(t - prev_t) >= min_len for prev_t in chosen):
                chosen.append(t)
        if not chosen:
            return [(0, n_frames)]

        chosen.sort()
        bounds = [0] + chosen + [n_frames]
        return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    finally:
        thumb_gpu = None


def _validate_and_pack_dets(boxes, scores, kpts_list, *, frame_index, conf_thresh, iou_thresh=0.4):
    """Validate decoded detections, apply NMS, gate 5-point geometry, and return normalized detection dicts."""
    if boxes.size == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.shape[0] != scores.shape[0]:
        raise ValueError(
            f"QuantFuncFaceDetect: malformed decoded detection shapes boxes={boxes.shape}, scores={scores.shape}"
        )
    if not np.all(np.isfinite(boxes)) or not np.all(np.isfinite(scores)):
        raise ValueError("QuantFuncFaceDetect: detector produced non-finite boxes or scores")
    valid = (scores >= float(conf_thresh)) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    if not np.any(valid):
        return []
    v_idx = np.nonzero(valid)[0]
    v_boxes = boxes[v_idx]
    v_scores = np.clip(scores[v_idx], 0.0, 1.0)
    kept_local = _nms_xyxy(v_boxes, v_scores, iou_thresh=iou_thresh)
    results = []
    for li in kept_local.tolist():
        gi = int(v_idx[li])
        box = v_boxes[li]
        sc = float(v_scores[li])
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        kpts = None
        if kpts_list is not None:
            raw_k = kpts_list[gi]
            if raw_k is not None:
                arr_k = np.asarray(raw_k, dtype=np.float32).reshape(-1)
                if arr_k.shape != (10,) or not np.all(np.isfinite(arr_k)):
                    raise ValueError(
                        f"QuantFuncFaceDetect: detector produced malformed 5-point landmarks shape={arr_k.shape}"
                    )
                if not _is_plausible_face_kpts(box, arr_k):
                    continue
                kpts = _sanitize_five_point_kpts(box, arr_k)
                # Tiny detections (< 40x40 px) lacking clear eye-separation / valid 5-pt geometry
                # require stronger confidence (>= 0.55) to reject distant hair/back-of-head FPs.
                if kpts is None and (bw * bh) < 1600.0 and sc < max(float(conf_thresh), 0.55):
                    continue
        results.append({
            "x0": float(box[0]),
            "y0": float(box[1]),
            "x1": float(box[2]),
            "y1": float(box[3]),
            "confidence": sc,
            "frame_index": int(frame_index),
            "kpts": kpts,
        })
    return results


def _get_yunet_anchors(in_h, in_w, stride):
    """Return cached read-only (gx_flat, gy_flat) float32 grid coordinates for YuNet decoding."""
    key = (int(in_h), int(in_w), int(stride))
    with _ANCHOR_CACHE_LOCK:
        cached = _YUNET_ANCHOR_CACHE.get(key)
        if cached is not None:
            _YUNET_ANCHOR_CACHE.move_to_end(key)
            return cached
    cols = max(1, (int(in_w) + int(stride) - 1) // int(stride))
    rows = max(1, (int(in_h) + int(stride) - 1) // int(stride))
    ys, xs = np.meshgrid(np.arange(rows, dtype=np.float32), np.arange(cols, dtype=np.float32), indexing="ij")
    gx_flat = np.ascontiguousarray(xs.reshape(-1), dtype=np.float32)
    gy_flat = np.ascontiguousarray(ys.reshape(-1), dtype=np.float32)
    gx_flat.setflags(write=False)
    gy_flat.setflags(write=False)
    pair = (gx_flat, gy_flat)
    with _ANCHOR_CACHE_LOCK:
        while len(_YUNET_ANCHOR_CACHE) >= 32:
            _YUNET_ANCHOR_CACHE.popitem(last=False)
        _YUNET_ANCHOR_CACHE[key] = pair
    return pair


def _get_scrfd_anchors(in_h, in_w, stride, num_anchors):
    """Return cached read-only (acx, acy) float32 anchor centers for SCRFD decoding."""
    key = (int(in_h), int(in_w), int(stride), int(num_anchors))
    with _ANCHOR_CACHE_LOCK:
        cached = _SCRFD_ANCHOR_CACHE.get(key)
        if cached is not None:
            _SCRFD_ANCHOR_CACHE.move_to_end(key)
            return cached
    rows = max(1, (int(in_h) + int(stride) - 1) // int(stride))
    cols = max(1, (int(in_w) + int(stride) - 1) // int(stride))
    ys, xs = np.meshgrid(np.arange(rows, dtype=np.float32), np.arange(cols, dtype=np.float32), indexing="ij")
    acx = np.ascontiguousarray(np.repeat((xs.reshape(-1) * float(stride)), int(num_anchors)), dtype=np.float32)
    acy = np.ascontiguousarray(np.repeat((ys.reshape(-1) * float(stride)), int(num_anchors)), dtype=np.float32)
    acx.setflags(write=False)
    acy.setflags(write=False)
    pair = (acx, acy)
    with _ANCHOR_CACHE_LOCK:
        while len(_SCRFD_ANCHOR_CACHE) >= 32:
            _SCRFD_ANCHOR_CACHE.popitem(last=False)
        _SCRFD_ANCHOR_CACHE[key] = pair
    return pair


def _decode_yunet_outputs(outputs, *, input_hw, scale, frame_index, conf_thresh):
    """Decode YuNet ONNX outputs (12-head cls/obj/bbox/kps or flat [M, 15] FaceDetectorYN table)."""
    if not isinstance(outputs, (list, tuple)) or len(outputs) == 0:
        raise ValueError("QuantFuncFaceDetect: YuNet produced empty outputs")

    # Compact [M, 15] or [1, M, 15] format: [x, y, w, h, kpt0_x..kpt4_y, score]
    if len(outputs) == 1:
        arr = np.asarray(outputs[0], dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != 15:
            raise ValueError(f"QuantFuncFaceDetect: unexpected YuNet single-tensor shape {arr.shape}")
        if arr.shape[0] == 0:
            return []
        if not np.all(np.isfinite(arr)):
            raise ValueError("QuantFuncFaceDetect: YuNet output contains non-finite values")
        inv_s = 1.0 / max(float(scale), 1e-8)
        boxes = np.stack(
            [arr[:, 0], arr[:, 1], arr[:, 0] + arr[:, 2], arr[:, 1] + arr[:, 3]],
            axis=-1,
        ) * inv_s
        kpts = arr[:, 4:14] * inv_s
        scores = arr[:, 14]
        return _validate_and_pack_dets(boxes, scores, kpts, frame_index=frame_index, conf_thresh=conf_thresh)

    if len(outputs) != 12:
        raise ValueError(
            f"QuantFuncFaceDetect: unexpected YuNet ONNX output count {len(outputs)} (expected 1 or 12)"
        )

    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    strides = (8, 16, 32)
    inv_s = 1.0 / max(float(scale), 1e-8)
    all_boxes = []
    all_scores = []
    all_kpts = []

    for idx, stride in enumerate(strides):
        cls_t = np.asarray(outputs[idx], dtype=np.float32)
        obj_t = np.asarray(outputs[idx + 3], dtype=np.float32)
        box_t = np.asarray(outputs[idx + 6], dtype=np.float32)
        kps_t = np.asarray(outputs[idx + 9], dtype=np.float32)
        for label, t in (("cls", cls_t), ("obj", obj_t), ("bbox", box_t), ("kps", kps_t)):
            if t.ndim not in (2, 3):
                raise ValueError(f"QuantFuncFaceDetect: malformed YuNet {label} rank {t.ndim}")
            if not np.all(np.isfinite(t)):
                raise ValueError(f"QuantFuncFaceDetect: non-finite values in YuNet {label} output")
        cls_2d = cls_t[0] if cls_t.ndim == 3 else cls_t
        obj_2d = obj_t[0] if obj_t.ndim == 3 else obj_t
        box_2d = box_t[0] if box_t.ndim == 3 else box_t
        kps_2d = kps_t[0] if kps_t.ndim == 3 else kps_t
        if box_2d.shape[-1] != 4 or kps_2d.shape[-1] != 10:
            raise ValueError(
                f"QuantFuncFaceDetect: malformed YuNet head shapes bbox={box_2d.shape}, kps={kps_2d.shape}"
            )
        cols = max(1, (in_w + stride - 1) // stride)
        rows = max(1, (in_h + stride - 1) // stride)
        expected_n = rows * cols
        if box_2d.shape[0] != expected_n or cls_2d.shape[0] != expected_n or obj_2d.shape[0] != expected_n:
            raise ValueError(
                f"QuantFuncFaceDetect: YuNet stride {stride} anchor count mismatch "
                f"(got {box_2d.shape[0]}, expected {expected_n})"
            )
        score = np.sqrt(
            np.clip(cls_2d.reshape(-1), 0.0, 1.0) * np.clip(obj_2d.reshape(-1), 0.0, 1.0)
        )
        if score.size == 0 or float(score.max()) < float(conf_thresh):
            continue
        keep = score >= float(conf_thresh)
        gx_all, gy_all = _get_yunet_anchors(in_h, in_w, stride)
        gx = gx_all[keep]
        gy = gy_all[keep]
        b = box_2d[keep]
        k = kps_2d[keep]
        cx = (gx + b[:, 0]) * float(stride)
        cy = (gy + b[:, 1]) * float(stride)
        bw = np.exp(np.clip(b[:, 2], -20.0, 20.0)) * float(stride)
        bh = np.exp(np.clip(b[:, 3], -20.0, 20.0)) * float(stride)
        xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1) * inv_s
        decoded_k = np.empty_like(k)
        decoded_k[:, 0::2] = (gx[:, None] + k[:, 0::2]) * float(stride) * inv_s
        decoded_k[:, 1::2] = (gy[:, None] + k[:, 1::2]) * float(stride) * inv_s
        all_boxes.append(xyxy)
        all_scores.append(score[keep])
        all_kpts.append(decoded_k)

    if not all_boxes:
        return []
    return _validate_and_pack_dets(
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_kpts, axis=0),
        frame_index=frame_index,
        conf_thresh=conf_thresh,
    )


def _decode_scrfd_outputs(outputs, *, input_hw, scale, frame_index, conf_thresh):
    """Decode SCRFD-2.5G/10G multi-scale ONNX outputs (6 outputs bbox-only or 9 outputs bbox+5pt)."""
    if not isinstance(outputs, (list, tuple)) or len(outputs) not in (6, 9):
        raise ValueError(
            f"QuantFuncFaceDetect: unexpected SCRFD ONNX output count {len(outputs) if isinstance(outputs, (list, tuple)) else 0} "
            f"(expected 6 or 9)"
        )
    has_kpts = len(outputs) == 9
    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    strides = (8, 16, 32)
    inv_s = 1.0 / max(float(scale), 1e-8)

    # Group tensors robustly by head width (score=1, bbox=4, kps=10) and descending row count (stride 8, 16, 32).
    score_heads = []
    bbox_heads = []
    kps_heads = []
    for raw_t in outputs:
        arr = np.asarray(raw_t, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if not np.all(np.isfinite(arr)):
            raise ValueError("QuantFuncFaceDetect: non-finite values in SCRFD output")
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
            score_heads.append(arr.reshape(-1))
        elif arr.ndim == 2 and arr.shape[1] == 4:
            bbox_heads.append(arr)
        elif arr.ndim == 2 and arr.shape[1] == 10:
            kps_heads.append(arr)
        else:
            raise ValueError(f"QuantFuncFaceDetect: malformed SCRFD head shape={arr.shape}")

    if len(score_heads) != 3 or len(bbox_heads) != 3 or (has_kpts and len(kps_heads) != 3):
        raise ValueError(
            f"QuantFuncFaceDetect: malformed SCRFD head partition "
            f"(scores={len(score_heads)}, bboxes={len(bbox_heads)}, kps={len(kps_heads)})"
        )
    score_heads.sort(key=lambda a: -int(a.shape[0]))
    bbox_heads.sort(key=lambda a: -int(a.shape[0]))
    if has_kpts:
        kps_heads.sort(key=lambda a: -int(a.shape[0]))

    all_boxes = []
    all_scores = []
    all_kpts = [] if has_kpts else None

    for idx, stride in enumerate(strides):
        scores_1d = score_heads[idx]
        bb_t = bbox_heads[idx]
        rows = max(1, (in_h + stride - 1) // stride)
        cols = max(1, (in_w + stride - 1) // stride)
        grid_cells = rows * cols
        if bb_t.shape[0] != scores_1d.shape[0] or grid_cells <= 0 or (bb_t.shape[0] % grid_cells) != 0:
            raise ValueError(
                f"QuantFuncFaceDetect: SCRFD stride {stride} anchor mismatch "
                f"(rows={bb_t.shape[0]}, grid={grid_cells})"
            )
        num_anchors = bb_t.shape[0] // grid_cells
        if num_anchors not in (1, 2):
            raise ValueError(f"QuantFuncFaceDetect: unsupported SCRFD anchors/cell={num_anchors}")

        kp_t = None
        if has_kpts:
            kp_t = kps_heads[idx]
            if kp_t.shape != (bb_t.shape[0], 10):
                raise ValueError(f"QuantFuncFaceDetect: malformed SCRFD landmark tensor shape={kp_t.shape}")

        if scores_1d.size == 0 or float(scores_1d.max()) < float(conf_thresh):
            continue
        keep = scores_1d >= float(conf_thresh)
        acx_all, acy_all = _get_scrfd_anchors(in_h, in_w, stride, num_anchors)
        acx = acx_all[keep]
        acy = acy_all[keep]
        b = bb_t[keep] * float(stride)
        xyxy = np.stack([acx - b[:, 0], acy - b[:, 1], acx + b[:, 2], acy + b[:, 3]], axis=-1) * inv_s
        all_boxes.append(xyxy)
        all_scores.append(scores_1d[keep])
        if has_kpts and kp_t is not None:
            k = kp_t[keep] * float(stride)
            dk = np.empty_like(k)
            dk[:, 0::2] = (acx[:, None] + k[:, 0::2]) * inv_s
            dk[:, 1::2] = (acy[:, None] + k[:, 1::2]) * inv_s
            all_kpts.append(dk)

    if not all_boxes:
        return []
    return _validate_and_pack_dets(
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_kpts, axis=0) if all_kpts is not None else None,
        frame_index=frame_index,
        conf_thresh=conf_thresh,
    )


def _decode_yolo_face_outputs(outputs, *, scale, frame_index, conf_thresh):
    """Decode YOLOv11/v12-face ONNX outputs ([1, C, N], [1, N, C], or [N, C] with optional 5-pt)."""
    if not isinstance(outputs, (list, tuple)) or len(outputs) == 0:
        raise ValueError("QuantFuncFaceDetect: YOLO ONNX produced empty outputs")
    raw = np.asarray(outputs[0], dtype=np.float32)
    if raw.ndim == 3:
        if raw.shape[0] != 1:
            raise ValueError(f"QuantFuncFaceDetect: YOLO ONNX batch must be 1, got {raw.shape}")
        raw = raw[0]
    if raw.ndim != 2:
        raise ValueError(f"QuantFuncFaceDetect: malformed YOLO ONNX output rank {raw.ndim} shape={raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("QuantFuncFaceDetect: YOLO ONNX output contains non-finite values")

    # Standard Ultralytics export is [C, N] where C in (5, 15, 20); end-to-end NMS export is [N, 6/16/21].
    valid_cols = (5, 6, 15, 16, 20, 21)
    if raw.shape[0] in valid_cols and raw.shape[1] not in valid_cols:
        mat = raw.T
        is_xyxy_nms = False
    elif raw.shape[1] in valid_cols:
        mat = raw
        is_xyxy_nms = raw.shape[1] in (6, 16, 21)
    elif raw.shape[0] in valid_cols:
        mat = raw.T
        is_xyxy_nms = False
    else:
        raise ValueError(
            f"QuantFuncFaceDetect: unrecognized YOLO-face ONNX output shape {raw.shape}"
        )

    if mat.shape[0] == 0:
        return []
    cols = int(mat.shape[1])
    inv_s = 1.0 / max(float(scale), 1e-8)

    if is_xyxy_nms:
        boxes = mat[:, 0:4] * inv_s
        scores = mat[:, 4]
        kpts = None
        if cols == 16:
            kpts = mat[:, 6:16] * inv_s
        elif cols == 21:
            kp_raw = mat[:, 6:21].reshape(-1, 5, 3)
            kpts = kp_raw[:, :, :2].reshape(-1, 10) * inv_s
    else:
        cx, cy, bw, bh = mat[:, 0], mat[:, 1], mat[:, 2], mat[:, 3]
        boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1) * inv_s
        scores = mat[:, 4]
        kpts = None
        if cols == 15:
            kpts = mat[:, 5:15] * inv_s
        elif cols == 20:
            kp_raw = mat[:, 5:20].reshape(-1, 5, 3)
            kpts = kp_raw[:, :, :2].reshape(-1, 10) * inv_s

    return _validate_and_pack_dets(boxes, scores, kpts, frame_index=frame_index, conf_thresh=conf_thresh)


def _classify_onnx_backend(path, output_names, num_outputs):
    """Route an ONNX face detector session to SCRFD, YuNet, or YOLO-face decoder."""
    low_name = os.path.basename(path).lower()
    low_outs = [str(n).lower() for n in (output_names or ())]
    if "yunet" in low_name or num_outputs == 12 or any(o.startswith("cls_") for o in low_outs):
        return "onnx_yunet"
    if (
        "scrfd" in low_name
        or "bnkps" in low_name
        or "det_2.5g" in low_name
        or "det_10g" in low_name
        or "det_500m" in low_name
        or "2.5g_" in low_name
        or "10g_" in low_name
        or num_outputs in (6, 9)
    ):
        return "onnx_scrfd"
    if "yolo" in low_name or num_outputs == 1:
        return "onnx_yolo"
    raise ValueError(
        f"QuantFuncFaceDetect: unrecognized ONNX detector layout for {os.path.basename(path)!r} "
        f"(num_outputs={num_outputs})"
    )


def _resolve_onnx_input_hw(shape_spec, frame_h, frame_w, backend):
    """Resolve (H_in, W_in) from ONNX input shape metadata."""
    if isinstance(shape_spec, (list, tuple)) and len(shape_spec) == 4:
        h_dim, w_dim = shape_spec[2], shape_spec[3]
        if isinstance(h_dim, int) and h_dim > 0 and isinstance(w_dim, int) and w_dim > 0:
            return int(h_dim), int(w_dim)
    if backend == "onnx_yunet":
        max_side = 640
        scale = min(1.0, float(max_side) / float(max(frame_h, frame_w, 1)))
        ah = max(32, ((int(round(frame_h * scale)) + 31) // 32) * 32)
        aw = max(32, ((int(round(frame_w * scale)) + 31) // 32) * 32)
        return ah, aw
    return 640, 640


def _load_onnx_detector(real_path):
    """Lazy-load an ONNX face detector session (onnxruntime preferred, cv2.FaceDetectorYN fallback for YuNet)."""
    max_cache_entries = 1
    st = os.stat(real_path)
    cache_key = ("onnx", real_path, int(st.st_mtime_ns), int(st.st_size))
    with _DETECTOR_CACHE_LOCK:
        cached = _DETECTOR_CACHE.get(cache_key)
        if cached is not None:
            _DETECTOR_CACHE.move_to_end(cache_key)
            return cached

    ort = None
    try:
        import onnxruntime as ort  # noqa: PLC0415
    except ImportError:
        ort = None

    if ort is not None:
        torch_mod = None
        try:
            import torch as torch_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            torch_mod = None
        cuda_dev_id = _default_cuda_device_id(torch_mod)
        providers = ["CPUExecutionProvider"]
        try:
            avail = list(ort.get_available_providers())
            # Explicitly avoid TensorrtExecutionProvider to prevent multi-second cold engine compilation.
            if "CUDAExecutionProvider" in avail:
                cuda_opts = {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": "1",
                }
                if cuda_dev_id > 0:
                    cuda_opts["device_id"] = str(cuda_dev_id)
                providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
            elif "CPUExecutionProvider" in avail:
                providers = ["CPUExecutionProvider"]
            elif avail:
                non_trt = [p for p in avail if p != "TensorrtExecutionProvider"]
                providers = [non_trt[0]] if non_trt else [avail[0]]
        except Exception:  # noqa: BLE001
            pass
        try:
            sess = ort.InferenceSession(real_path, providers=providers)
        except Exception:  # noqa: BLE001
            if providers and isinstance(providers[0], tuple) and _provider_name(providers[0]) == "CUDAExecutionProvider":
                plain_cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                try:
                    sess = ort.InferenceSession(real_path, providers=plain_cuda)
                    providers = plain_cuda
                except Exception:  # noqa: BLE001
                    sess = ort.InferenceSession(real_path, providers=["CPUExecutionProvider"])
                    providers = ["CPUExecutionProvider"]
            elif providers != ["CPUExecutionProvider"]:
                sess = ort.InferenceSession(real_path, providers=["CPUExecutionProvider"])
                providers = ["CPUExecutionProvider"]
            else:
                raise
        active_providers = []
        try:
            get_p = getattr(sess, "get_providers", None)
            if callable(get_p):
                active_providers = list(get_p())
        except Exception:  # noqa: BLE001
            active_providers = []
        active_names = (
            [_provider_name(p) for p in active_providers]
            if active_providers
            else [_provider_name(p) for p in providers]
        )
        active_provider = active_names[0] if active_names else "CPUExecutionProvider"
        using_cuda = "CUDAExecutionProvider" in active_names
        inp = sess.get_inputs()[0]
        outs = sess.get_outputs()
        output_names = [o.name for o in outs]
        backend = _classify_onnx_backend(real_path, output_names, len(outs))
        _log.info(
            "QuantFuncFaceDetect ONNX loaded: file=%s backend=%s provider=%s",
            os.path.basename(real_path),
            backend,
            active_provider,
        )
        entry = {
            "kind": "ort",
            "backend": backend,
            "session": sess,
            "input_name": inp.name,
            "output_names": output_names,
            "input_shape": list(inp.shape),
            "using_cuda": bool(using_cuda),
            "active_provider": str(active_provider),
            "cuda_device_id": int(cuda_dev_id),
        }
    else:
        if "yunet" in os.path.basename(real_path).lower():
            try:
                import cv2  # noqa: PLC0415
            except ImportError as exc:
                raise RuntimeError(
                    "QuantFuncFaceDetect: ONNX face detection requires 'onnxruntime' "
                    "(or 'opencv-python' with cv2.FaceDetectorYN for YuNet)."
                ) from exc
            if not hasattr(cv2, "FaceDetectorYN"):
                raise RuntimeError(
                    "QuantFuncFaceDetect: installed OpenCV lacks FaceDetectorYN; install 'onnxruntime'."
                )
            entry = {
                "kind": "cv2_yunet",
                "backend": "onnx_yunet",
                "path": real_path,
            }
        else:
            raise RuntimeError(
                "QuantFuncFaceDetect: ONNX face detection requires 'onnxruntime' (pip install onnxruntime)."
            )

    with _DETECTOR_CACHE_LOCK:
        while len(_DETECTOR_CACHE) >= max_cache_entries:
            _DETECTOR_CACHE.popitem(last=False)
        _DETECTOR_CACHE[cache_key] = entry
    return entry


def _onnx_supports_dynamic_batch(input_shape):
    """Return True when ONNX input batch dim is dynamic (None, symbolic string, or <= 0)."""
    if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 4:
        return False
    b_dim = input_shape[0]
    if b_dim is None or isinstance(b_dim, str):
        return True
    if isinstance(b_dim, (int, np.integer)) and int(b_dim) <= 0:
        return True
    return False


def _prepare_onnx_batch_blob(frames_rgb_f32, batch_indices, *, in_h, in_w, backend):
    """Letterbox and normalize a batch of frames into contiguous NCHW float32 [B, 3, in_h, in_w].

    When `frames_rgb_f32` is a `torch.Tensor` (or torch is available), slices only `batch_indices`
    and performs batched `torch.nn.functional.interpolate` before moving the compact resized batch
    to CPU NumPy, eliminating full-video DtoH copies and per-frame CPU resize overhead.
    """
    src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
    scale = min(float(in_w) / float(src_w), float(in_h) / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    cur_b = len(batch_indices)

    pad_fill = _onnx_pad_fill(backend)

    is_tensor = hasattr(frames_rgb_f32, "detach") and callable(getattr(frames_rgb_f32, "detach", None))
    torch_mod = None
    f_nn = None
    try:
        import torch as torch_mod  # noqa: PLC0415
        import torch.nn.functional as f_nn  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        torch_mod = None
        f_nn = None

    if torch_mod is not None and f_nn is not None and (is_tensor or isinstance(frames_rgb_f32, np.ndarray)):
        with torch_mod.no_grad():
            if is_tensor:
                src_t = frames_rgb_f32.detach()
                idx_t = torch_mod.as_tensor(batch_indices, dtype=torch_mod.long, device=src_t.device)
                batch_nhwc = src_t.index_select(0, idx_t)[..., :3].to(dtype=torch_mod.float32)
            else:
                batch_np = _writable_contiguous_f32(frames_rgb_f32[batch_indices, ..., :3])
                batch_nhwc = torch_mod.from_numpy(batch_np)
            if not bool(torch_mod.isfinite(batch_nhwc).all().item()):
                raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
            batch_nchw = batch_nhwc.permute(0, 3, 1, 2)
            if new_h != src_h or new_w != src_w:
                resized = f_nn.interpolate(batch_nchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
            else:
                resized = batch_nchw
            if backend == "onnx_yunet":
                resized = resized[:, [2, 1, 0], :, :] * 255.0
            elif backend == "onnx_scrfd":
                resized = (resized * 255.0 - 127.5) / 128.0
            resized_np = resized.to(device="cpu", dtype=torch_mod.float32).numpy()
        batch_blob = np.full((cur_b, 3, in_h, in_w), float(pad_fill), dtype=np.float32)
        batch_blob[:, :, :new_h, :new_w] = resized_np
        return np.ascontiguousarray(batch_blob, dtype=np.float32), scale

    arr_src = frames_rgb_f32.detach().to("cpu").numpy() if is_tensor else frames_rgb_f32
    ys = np.linspace(0.0, max(src_h - 1, 0), new_h, dtype=np.float32)
    xs = np.linspace(0.0, max(src_w - 1, 0), new_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    batch_blob = np.full((cur_b, 3, in_h, in_w), float(pad_fill), dtype=np.float32)
    for bi, fidx in enumerate(batch_indices):
        frame = np.asarray(arr_src[fidx, ..., :3], dtype=np.float32)
        if not np.all(np.isfinite(frame)):
            raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
        top = (1.0 - wx) * frame[y0[:, None], x0[None, :]] + wx * frame[y0[:, None], x1[None, :]]
        bot = (1.0 - wx) * frame[y1[:, None], x0[None, :]] + wx * frame[y1[:, None], x1[None, :]]
        resized = (1.0 - wy) * top + wy * bot
        if backend == "onnx_yunet":
            proc = resized[:, :, ::-1] * 255.0
        elif backend == "onnx_scrfd":
            proc = (resized * 255.0 - 127.5) / 128.0
        else:
            proc = resized
        batch_blob[bi, :, :new_h, :new_w] = np.transpose(proc, (2, 0, 1))
    return np.ascontiguousarray(batch_blob, dtype=np.float32), scale


def _split_batched_onnx_outputs(raw_outs, cur_b, backend, *, input_hw):
    """Split batched ONNX output tensors into per-image output lists, or return None if unsplittable."""
    if not isinstance(raw_outs, (list, tuple)) or len(raw_outs) == 0:
        return None
    if cur_b == 1:
        return [raw_outs]

    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    per_item_outs = [[] for _ in range(cur_b)]
    valid_scrfd_rows = set()
    if backend == "onnx_scrfd":
        for stride in (8, 16, 32):
            grid_cells = max(1, (in_h + stride - 1) // stride) * max(1, (in_w + stride - 1) // stride)
            valid_scrfd_rows.add(grid_cells)
            valid_scrfd_rows.add(grid_cells * 2)

    for raw_t in raw_outs:
        arr = np.asarray(raw_t, dtype=np.float32)
        if arr.ndim == 3 and int(arr.shape[0]) == cur_b:
            for bi in range(cur_b):
                per_item_outs[bi].append(arr[bi : bi + 1])
        elif backend == "onnx_scrfd" and arr.ndim in (1, 2) and (int(arr.shape[0]) % cur_b) == 0:
            per_img = int(arr.shape[0]) // cur_b
            if per_img <= 0 or per_img not in valid_scrfd_rows:
                return None
            for bi in range(cur_b):
                per_item_outs[bi].append(arr[bi * per_img : (bi + 1) * per_img])
        elif backend == "onnx_yunet" and len(raw_outs) == 12 and arr.ndim == 2 and (int(arr.shape[0]) % cur_b) == 0:
            per_img = int(arr.shape[0]) // cur_b
            if per_img <= 0:
                return None
            for bi in range(cur_b):
                per_item_outs[bi].append(arr[bi * per_img : (bi + 1) * per_img])
        else:
            return None
    return per_item_outs


def _decode_onnx_single_frame(raw_outs, *, backend, input_hw, scale, frame_index, confidence):
    if backend == "onnx_yunet":
        return _decode_yunet_outputs(
            raw_outs, input_hw=input_hw, scale=scale, frame_index=frame_index, conf_thresh=confidence
        )
    if backend == "onnx_scrfd":
        return _decode_scrfd_outputs(
            raw_outs, input_hw=input_hw, scale=scale, frame_index=frame_index, conf_thresh=confidence
        )
    return _decode_yolo_face_outputs(
        raw_outs, scale=scale, frame_index=frame_index, conf_thresh=confidence
    )


def _prepare_onnx_batch_blob_gpu(
    frames_rgb_f32,
    batch_indices,
    *,
    in_h,
    in_w,
    backend,
    device_id=0,
    device=None,
    torch_mod=None,
):
    """Letterbox and normalize a batch of frames directly on GPU into contiguous NCHW float32 [B, 3, in_h, in_w].

    Micro-chunks raw frame uploads to <= 96 MiB so peak extra VRAM stays < 260 MiB even at 1080p/4K
    while producing a single contiguous [B, 3, in_h, in_w] tensor suitable for zero-copy ORT IOBinding.
    """
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    import torch.nn.functional as f_nn  # noqa: PLC0415

    src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
    scale = min(float(in_w) / float(src_w), float(in_h) / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    cur_b = len(batch_indices)

    pad_fill = _onnx_pad_fill(backend)

    is_tensor = hasattr(frames_rgb_f32, "detach") and callable(getattr(frames_rgb_f32, "detach", None))
    dev = torch_mod.device(device) if device is not None else torch_mod.device(f"cuda:{int(device_id)}")
    frame_bytes = max(1, src_h * src_w * 3 * 4)
    sub_b = max(1, min(cur_b, int(_GPU_PREP_MAX_UPLOAD_BYTES) // frame_bytes))

    with torch_mod.no_grad():
        gpu_blob = torch_mod.full((cur_b, 3, in_h, in_w), float(pad_fill), dtype=torch_mod.float32, device=dev)
        all_finite = torch_mod.ones((), dtype=torch_mod.bool, device=dev)
        src_t = frames_rgb_f32.detach() if is_tensor else None
        for s0 in range(0, cur_b, sub_b):
            sub_indices = batch_indices[s0 : s0 + sub_b]
            sub_len = len(sub_indices)
            if is_tensor:
                idx_t = torch_mod.as_tensor(sub_indices, dtype=torch_mod.long, device=src_t.device)
                sub_nhwc = src_t.index_select(0, idx_t)[..., :3].to(
                    device=dev, dtype=torch_mod.float32, non_blocking=True
                )
            else:
                sub_np = _writable_contiguous_f32(frames_rgb_f32[sub_indices, ..., :3])
                sub_nhwc = torch_mod.from_numpy(sub_np).to(device=dev, non_blocking=True)
            all_finite = all_finite & torch_mod.isfinite(sub_nhwc).all()
            sub_nchw = sub_nhwc.permute(0, 3, 1, 2)
            if new_h != src_h or new_w != src_w:
                resized = f_nn.interpolate(sub_nchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
            else:
                resized = sub_nchw
            if backend == "onnx_yunet":
                resized = resized[:, [2, 1, 0], :, :] * 255.0
            elif backend == "onnx_scrfd":
                resized = (resized * 255.0 - 127.5) / 128.0
            gpu_blob[s0 : s0 + sub_len, :, :new_h, :new_w] = resized
            del sub_nhwc, sub_nchw, resized
        if not bool(all_finite.item()):
            del gpu_blob
            raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
    return gpu_blob, scale


def _run_ort_session_iobinding(
    sess,
    input_name,
    output_names,
    gpu_tensor,
    *,
    cuda_dev_id=0,
    torch_mod=None,
    pre_synced=False,
):
    """Run an ORT CUDA session with zero-copy IOBinding directly from a contiguous GPU float32 tensor."""
    t_contig = gpu_tensor if gpu_tensor.is_contiguous() else gpu_tensor.contiguous()
    if not pre_synced and torch_mod is not None and getattr(t_contig, "is_cuda", False):
        if hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "current_stream"):
            torch_mod.cuda.current_stream(int(cuda_dev_id)).synchronize()
    iob = sess.io_binding()
    try:
        iob.bind_input(
            name=input_name,
            device_type="cuda",
            device_id=int(cuda_dev_id),
            element_type=np.float32,
            shape=tuple(int(d) for d in t_contig.shape),
            buffer_ptr=int(t_contig.data_ptr()),
        )
        for out_name in output_names:
            iob.bind_output(out_name)
        sess.run_with_iobinding(iob)
        return iob.copy_outputs_to_cpu()
    finally:
        clear_in = getattr(iob, "clear_binding_inputs", None)
        clear_out = getattr(iob, "clear_binding_outputs", None)
        if callable(clear_in):
            clear_in()
        if callable(clear_out):
            clear_out()


def _can_use_gpu_iobinding(entry, sess, output_names, torch_mod):
    """Return (enabled, free_vram_bytes) when GPU batch preprocessing + ORT IOBinding is safe."""
    if not bool(entry.get("using_cuda", False)):
        return False, 0
    if not output_names:
        return False, 0
    if not (callable(getattr(sess, "io_binding", None)) and callable(getattr(sess, "run_with_iobinding", None))):
        return False, 0
    cuda_dev_id = int(entry.get("cuda_device_id", 0))
    free_b = _cuda_free_bytes(torch_mod, cuda_dev_id)
    if free_b < 512 * 1024 * 1024:
        return False, 0
    return True, free_b


def _run_onnx_on_frames(entry, frames_rgb_f32, sample_indices, confidence):
    """Run loaded ONNX backend over sampled frames (batched when dynamic) and return (detections, any_kpts)."""
    dets = []
    any_kpts = False
    backend = entry["backend"]

    if entry["kind"] == "cv2_yunet":
        import cv2  # noqa: PLC0415

        is_t = hasattr(frames_rgb_f32, "detach") and callable(getattr(frames_rgb_f32, "detach", None))
        src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
        det_obj = cv2.FaceDetectorYN.create(entry["path"], "", (src_w, src_h), float(confidence), 0.3, 5000)
        for fidx in sample_indices:
            frame_np = (
                frames_rgb_f32[fidx, ..., :3].detach().to("cpu").numpy()
                if is_t
                else np.asarray(frames_rgb_f32[fidx, ..., :3], dtype=np.float32)
            )
            if not np.all(np.isfinite(frame_np)):
                raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
            bgr_u8 = np.clip(np.round(frame_np[:, :, ::-1] * 255.0), 0.0, 255.0).astype(np.uint8)
            _ok, faces = det_obj.detect(bgr_u8)
            if faces is None or len(faces) == 0:
                continue
            parsed = _decode_yunet_outputs(
                [faces], input_hw=(src_h, src_w), scale=1.0, frame_index=fidx, conf_thresh=confidence
            )
            for item in parsed:
                if item["kpts"] is not None:
                    any_kpts = True
                dets.append(item)
        return dets, any_kpts

    sess = entry["session"]
    input_name = entry["input_name"]
    input_shape = entry["input_shape"]
    src_h, src_w = int(frames_rgb_f32.shape[1]), int(frames_rgb_f32.shape[2])
    in_h, in_w = _resolve_onnx_input_hw(input_shape, src_h, src_w, backend)
    idx_list = [int(i) for i in sample_indices]
    if not idx_list:
        return dets, any_kpts

    using_cuda = bool(entry.get("using_cuda", False))
    cuda_dev_id = int(entry.get("cuda_device_id", 0))
    output_names = entry.get("output_names")
    if not output_names and callable(getattr(sess, "get_outputs", None)):
        try:
            output_names = [o.name for o in sess.get_outputs()]
        except Exception:  # noqa: BLE001
            output_names = None

    torch_mod = None
    if using_cuda:
        try:
            import torch as torch_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            torch_mod = None

    can_use_gpu_iob, free_vram = _can_use_gpu_iobinding(entry, sess, output_names, torch_mod)
    dyn_ok = entry.get("dynamic_batch_ok")
    can_batch = (
        len(idx_list) > 1
        and _onnx_supports_dynamic_batch(input_shape)
        and (dyn_ok is not False)
    )
    batch_size = (32 if using_cuda else 16) if can_batch else 1

    pos = 0
    while pos < len(idx_list):
        if can_use_gpu_iob:
            prep_chunk = 32 if free_vram >= 1024 * 1024 * 1024 else 16
            cur_indices = idx_list[pos : pos + prep_chunk]
            cur_b = len(cur_indices)
            gpu_blob = None
            per_item_outs = None
            scale = 1.0
            try:
                gpu_blob, scale = _prepare_onnx_batch_blob_gpu(
                    frames_rgb_f32,
                    cur_indices,
                    in_h=in_h,
                    in_w=in_w,
                    backend=backend,
                    device_id=cuda_dev_id,
                    torch_mod=torch_mod,
                )
                if torch_mod is not None and getattr(gpu_blob, "is_cuda", False):
                    if hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "current_stream"):
                        torch_mod.cuda.current_stream(cuda_dev_id).synchronize()

                if can_batch and cur_b > 1:
                    try:
                        raw_outs = _run_ort_session_iobinding(
                            sess,
                            input_name,
                            output_names,
                            gpu_blob,
                            cuda_dev_id=cuda_dev_id,
                            torch_mod=torch_mod,
                            pre_synced=True,
                        )
                        per_item_outs = _split_batched_onnx_outputs(raw_outs, cur_b, backend, input_hw=(in_h, in_w))
                    except Exception:  # noqa: BLE001
                        per_item_outs = None
                    if per_item_outs is None:
                        # Retry single-frame zero-copy slices on the already-prepared GPU batch before falling back to CPU.
                        try:
                            first_out = _run_ort_session_iobinding(
                                sess,
                                input_name,
                                output_names,
                                gpu_blob[0:1],
                                cuda_dev_id=cuda_dev_id,
                                torch_mod=torch_mod,
                                pre_synced=True,
                            )
                            entry["dynamic_batch_ok"] = False
                            can_batch = False
                            batch_size = 1
                            per_item_outs = [first_out]
                            for bi in range(1, cur_b):
                                per_item_outs.append(
                                    _run_ort_session_iobinding(
                                        sess,
                                        input_name,
                                        output_names,
                                        gpu_blob[bi : bi + 1],
                                        cuda_dev_id=cuda_dev_id,
                                        torch_mod=torch_mod,
                                        pre_synced=True,
                                    )
                                )
                        except Exception:  # noqa: BLE001
                            per_item_outs = None
                else:
                    per_item_outs = []
                    for bi in range(cur_b):
                        per_item_outs.append(
                            _run_ort_session_iobinding(
                                sess,
                                input_name,
                                output_names,
                                gpu_blob[bi : bi + 1],
                                cuda_dev_id=cuda_dev_id,
                                torch_mod=torch_mod,
                                pre_synced=True,
                            )
                        )
            except ValueError:
                raise
            except Exception:  # noqa: BLE001
                per_item_outs = None
            finally:
                gpu_blob = None

            if per_item_outs is None:
                can_use_gpu_iob = False
                if torch_mod is not None and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                    try:
                        torch_mod.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
                continue

            for bi, fidx in enumerate(cur_indices):
                parsed = _decode_onnx_single_frame(
                    per_item_outs[bi],
                    backend=backend,
                    input_hw=(in_h, in_w),
                    scale=scale,
                    frame_index=fidx,
                    confidence=confidence,
                )
                for item in parsed:
                    if item["kpts"] is not None:
                        any_kpts = True
                    dets.append(item)
            pos += cur_b
            continue

        cur_indices = idx_list[pos : pos + batch_size]
        cur_b = len(cur_indices)
        batch_blob, scale = _prepare_onnx_batch_blob(
            frames_rgb_f32, cur_indices, in_h=in_h, in_w=in_w, backend=backend
        )
        per_item_outs = None
        if cur_b > 1:
            try:
                raw_outs = sess.run(None, {input_name: batch_blob})
                per_item_outs = _split_batched_onnx_outputs(raw_outs, cur_b, backend, input_hw=(in_h, in_w))
            except Exception:  # noqa: BLE001
                per_item_outs = None
            if per_item_outs is None:
                entry["dynamic_batch_ok"] = False
                can_batch = False
                batch_size = 1
                continue
        else:
            raw_outs = sess.run(None, {input_name: batch_blob})
            per_item_outs = [raw_outs]

        for bi, fidx in enumerate(cur_indices):
            parsed = _decode_onnx_single_frame(
                per_item_outs[bi],
                backend=backend,
                input_hw=(in_h, in_w),
                scale=scale,
                frame_index=fidx,
                confidence=confidence,
            )
            for item in parsed:
                if item["kpts"] is not None:
                    any_kpts = True
                dets.append(item)
        pos += cur_b

    return dets, any_kpts


def _run_ultralytics_pt_on_frames(real_path, frames_rgb_f32, sample_indices, confidence):
    """Legacy `.pt` detector path. Lazy-imports `ultralytics` only when explicitly selected.

    Security note: PyTorch `.pt` weights use pickle deserialization; use only locally trusted
    files. Pure `.onnx` detectors (such as YuNet) are strongly recommended.
    """
    max_cache_entries = 1
    try:
        from ultralytics import YOLO  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "QuantFuncFaceDetect: selected .pt detector requires optional package 'ultralytics', "
            f"or switch to a pure .onnx detector (recommended: {DEFAULT_DETECTOR})."
        ) from exc

    st = os.stat(real_path)
    cache_key = ("pt", real_path, int(st.st_mtime_ns), int(st.st_size))
    with _DETECTOR_CACHE_LOCK:
        model = _DETECTOR_CACHE.get(cache_key)
        if model is not None:
            _DETECTOR_CACHE.move_to_end(cache_key)
    if model is None:
        model = YOLO(real_path)
        with _DETECTOR_CACHE_LOCK:
            while len(_DETECTOR_CACHE) >= max_cache_entries:
                _DETECTOR_CACHE.popitem(last=False)
            _DETECTOR_CACHE[cache_key] = model

    dets = []
    any_kpts = False
    is_t = hasattr(frames_rgb_f32, "detach") and callable(getattr(frames_rgb_f32, "detach", None))
    try:
        bgr_batch = []
        for fidx in sample_indices:
            frame_np = (
                frames_rgb_f32[fidx, ..., :3].detach().to("cpu").numpy()
                if is_t
                else np.asarray(frames_rgb_f32[fidx, ..., :3], dtype=np.float32)
            )
            if not np.all(np.isfinite(frame_np)):
                raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
            bgr_batch.append(np.clip(np.round(frame_np[:, :, ::-1] * 255.0), 0.0, 255.0).astype(np.uint8))
        preds = model.predict(bgr_batch, conf=float(confidence), verbose=False)
        for fidx, res in zip(sample_indices, preds):
            boxes_obj = getattr(res, "boxes", None)
            if boxes_obj is None:
                continue
            xyxy_raw = getattr(boxes_obj, "xyxy", None)
            conf_raw = getattr(boxes_obj, "conf", None)
            if xyxy_raw is None or conf_raw is None or len(xyxy_raw) == 0:
                continue
            xyxy = xyxy_raw.detach().cpu().numpy().astype(np.float32)
            confs = conf_raw.detach().cpu().numpy().astype(np.float32).reshape(-1)
            kps_obj = getattr(res, "keypoints", None)
            kps_xy = None
            if kps_obj is not None and getattr(kps_obj, "xy", None) is not None:
                raw_xy = kps_obj.xy.detach().cpu().numpy().astype(np.float32)
                if raw_xy.ndim == 3 and raw_xy.shape[0] == xyxy.shape[0] and raw_xy.shape[1] >= 5 and raw_xy.shape[2] >= 2:
                    kps_xy = raw_xy[:, :5, :2].reshape(xyxy.shape[0], 10)
            parsed = _validate_and_pack_dets(
                xyxy, confs, kps_xy, frame_index=fidx, conf_thresh=confidence
            )
            for item in parsed:
                if item["kpts"] is not None:
                    any_kpts = True
                dets.append(item)
    finally:
        inner_model = getattr(model, "model", None)
        if inner_model is not None and callable(getattr(inner_model, "to", None)):
            try:
                inner_model.to("cpu")
            except Exception:  # noqa: BLE001
                pass
        _soft_empty_comfy_cache()

    return dets, any_kpts


def _soft_empty_comfy_cache():
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        if callable(getattr(mm, "soft_empty_cache", None)):
            mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _lookup_cached_detector(detector_name=None):
    """Look up an already-loaded in-memory detector session from _DETECTOR_CACHE without any disk I/O."""
    want_base = os.path.basename(str(detector_name)) if detector_name else None
    want_full = str(detector_name) if detector_name else None
    with _DETECTOR_CACHE_LOCK:
        if not _DETECTOR_CACHE:
            return None, None
        for key, value in reversed(_DETECTOR_CACHE.items()):
            if not isinstance(key, tuple) or len(key) < 2:
                continue
            kind, real_path = key[0], str(key[1])
            if want_base is not None and real_path != want_full and os.path.basename(real_path) != want_base:
                continue
            # Never touch disk: skip cv2_yunet entries which re-open the ONNX path on each run.
            if kind == "onnx":
                if isinstance(value, dict) and value.get("kind") == "ort":
                    return kind, value
                continue
            if kind == "pt" and value is not None:
                return kind, value
    return None, None


def try_detect_single_face_crops(
    ref_images_rgb_f32,
    detector_name=None,
    *,
    crop_factor=2.0,
    confidence=0.35,
):
    """Detect and square-crop the largest face in each reference image using ONLY an in-memory cached detector.

    Strictly zero disk reads, zero model loading, and zero network activity:
    returns None immediately if no matching detector session is already cached in _DETECTOR_CACHE.
    When cached, returns a list[np.ndarray | None] of length R (each contiguous float32 [side, side, C],
    preserving RGBA channels if C == 4), or None if no face is found in any reference image.
    """
    kind, cached = _lookup_cached_detector(detector_name=detector_name)
    if kind is None or cached is None:
        return None

    if hasattr(ref_images_rgb_f32, "detach") and callable(getattr(ref_images_rgb_f32, "detach", None)):
        arr = ref_images_rgb_f32.detach().to("cpu").numpy()
    elif isinstance(ref_images_rgb_f32, np.ndarray):
        arr = ref_images_rgb_f32
    else:
        return None
    if arr.ndim != 4:
        return None
    n_refs, src_h, src_w, channels = (int(d) for d in arr.shape)
    if n_refs < 1 or src_h < 16 or src_w < 16 or channels not in (3, 4):
        return None
    src_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    rgb = np.ascontiguousarray(src_f32[..., :3], dtype=np.float32)
    if not np.all(np.isfinite(rgb)):
        return None

    cf = max(1.1, float(crop_factor))
    conf_f = float(confidence)
    crops = [None] * n_refs
    any_found = False

    try:
        for ridx in range(n_refs):
            if kind == "onnx":
                dets, _ = _run_onnx_on_frames(cached, rgb[ridx : ridx + 1], [0], conf_f)
            else:
                bgr_u8 = np.clip(np.round(rgb[ridx, :, :, ::-1] * 255.0), 0.0, 255.0).astype(np.uint8)
                preds = cached.predict([bgr_u8], conf=conf_f, verbose=False)
                dets = []
                if preds:
                    res = preds[0]
                    boxes_obj = getattr(res, "boxes", None)
                    xyxy_raw = getattr(boxes_obj, "xyxy", None) if boxes_obj is not None else None
                    conf_raw = getattr(boxes_obj, "conf", None) if boxes_obj is not None else None
                    if xyxy_raw is not None and conf_raw is not None and len(xyxy_raw) > 0:
                        xyxy = xyxy_raw.detach().cpu().numpy().astype(np.float32)
                        confs = conf_raw.detach().cpu().numpy().astype(np.float32).reshape(-1)
                        dets = _validate_and_pack_dets(xyxy, confs, None, frame_index=0, conf_thresh=conf_f)
            if not dets:
                continue
            best = max(
                dets,
                key=lambda d: (
                    max(0.0, float(d["x1"]) - float(d["x0"])) * max(0.0, float(d["y1"]) - float(d["y0"])),
                    float(d["confidence"]),
                ),
            )
            bw = max(1.0, float(best["x1"]) - float(best["x0"]))
            bh = max(1.0, float(best["y1"]) - float(best["y0"]))
            cx = 0.5 * (float(best["x0"]) + float(best["x1"]))
            cy = 0.5 * (float(best["y0"]) + float(best["y1"]))
            side = min(max(max(bw, bh) * cf, 16.0), float(min(src_h, src_w)))
            iside = max(1, min(int(round(side)), src_h, src_w))
            bx0 = max(0, min(src_w - iside, int(round(cx - 0.5 * iside))))
            by0 = max(0, min(src_h - iside, int(round(cy - 0.5 * iside))))
            crops[ridx] = np.ascontiguousarray(
                src_f32[ridx, by0 : by0 + iside, bx0 : bx0 + iside, :],
                dtype=np.float32,
            )
            any_found = True
    except Exception as exc:  # noqa: BLE001
        _log.debug("try_detect_single_face_crops fallback: %s", exc)
        return None

    return crops if any_found else None


# -- Native planning invocation --

def _validate_images_view(images):
    """Validate 4D IMAGE [N, H, W, C] returning a zero-copy RGB view without full-video CPU conversion."""
    is_tensor = hasattr(images, "detach") and callable(getattr(images, "detach", None))
    if is_tensor:
        arr = images.detach()
    elif isinstance(images, np.ndarray):
        arr = images
    else:
        raise ValueError(
            f"QuantFuncFaceDetect: images must be a 4D IMAGE tensor/array [N, H, W, C], got {type(images).__name__}"
        )
    if arr.ndim != 4:
        raise ValueError(f"QuantFuncFaceDetect: images must be 4D [N, H, W, C], got shape {tuple(arr.shape)}")
    n_frames, h, w, c = (int(d) for d in arr.shape)
    if n_frames < 1 or h < 16 or w < 16 or c < 3:
        raise ValueError(
            f"QuantFuncFaceDetect: invalid images shape {tuple(arr.shape)} "
            f"(requires N>=1, H>=16, W>=16, C>=3)"
        )
    return arr[..., :3]


def _images_to_rgb_f32(images):
    """Convert ComfyUI IMAGE [N, H, W, C] (torch.Tensor or np.ndarray) to contiguous float32 RGB."""
    if hasattr(images, "detach") and callable(getattr(images, "detach", None)):
        arr = images.detach().to("cpu").numpy()
    elif isinstance(images, np.ndarray):
        arr = images
    else:
        raise ValueError(
            f"QuantFuncFaceDetect: images must be a 4D IMAGE tensor/array [N, H, W, C], got {type(images).__name__}"
        )
    if arr.ndim != 4:
        raise ValueError(f"QuantFuncFaceDetect: images must be 4D [N, H, W, C], got shape {tuple(arr.shape)}")
    n_frames, h, w, c = (int(d) for d in arr.shape)
    if n_frames < 1 or h < 16 or w < 16 or c < 3:
        raise ValueError(
            f"QuantFuncFaceDetect: invalid images shape {tuple(arr.shape)} "
            f"(requires N>=1, H>=16, W>=16, C>=3)"
        )
    rgb = np.ascontiguousarray(arr[..., :3], dtype=np.float32)
    if not np.all(np.isfinite(rgb)):
        raise ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values")
    return rgb


def _encode_plan_options_json(options_json):
    """Normalize planning options_json into UTF-8 bytes with default roll-smoothing guardrails."""
    if options_json is None:
        payload = {
            "smooth_roll_window": int(KPTS_ROLL_SMOOTH_WINDOW),
            "max_roll_deg": float(KPTS_MAX_ROLL_DEG),
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if isinstance(options_json, dict):
        return json.dumps(options_json, separators=(",", ":")).encode("utf-8")
    if isinstance(options_json, str):
        return options_json.encode("utf-8") if options_json else None
    if isinstance(options_json, (bytes, bytearray)):
        return bytes(options_json) if options_json else None
    raise ValueError(
        f"QuantFuncFaceDetect: options_json must be dict/str/bytes/None, got {type(options_json).__name__}"
    )


def plan_region_tracks_native(
    *,
    detections,
    num_frames,
    frame_width,
    frame_height,
    max_faces=4,
    crop_factor=2.0,
    min_face_px=24,
    max_face_ratio=1.0,
    confidence=0.35,
    align_face=True,
    detector_name=DEFAULT_DETECTOR,
    backend_name="onnx_scrfd",
    detect_stride=4,
    has_kpts=False,
    options_json=None,
    lib=None,
):
    """Call native `qf_enhance_plan_regions` with explicit buffer capacities and assemble QF_REGION_TRACK."""
    qf_ok = 0
    flag_align_roll = 1
    det_cls, params_cls = _get_plan_structs()
    native = _require_enhance_lib(lib)

    n_frames = int(num_frames)
    w = int(frame_width)
    h = int(frame_height)
    max_k = int(max_faces)
    if max_k < 1 or max_k > 16:
        raise ValueError(f"QuantFuncFaceDetect: max_faces must be in [1, 16], got {max_k}")

    det_count = len(detections)
    if det_count > 0:
        det_arr = (det_cls * det_count)()
        for idx, d in enumerate(detections):
            item = det_arr[idx]
            item.x0 = float(d["x0"])
            item.y0 = float(d["y0"])
            item.x1 = float(d["x1"])
            item.y1 = float(d["y1"])
            item.confidence = float(d["confidence"])
            item.frame_index = int(d["frame_index"])
            kpts = d.get("kpts")
            if kpts is not None:
                item.has_kpts = 1
                for j in range(10):
                    item.kpts[j] = float(kpts[j])
            else:
                item.has_kpts = 0
        det_ptr = ctypes.cast(det_arr, ctypes.POINTER(det_cls))
    else:
        det_arr = None
        det_ptr = None

    out_crop_boxes = np.zeros((max_k, n_frames, 4), dtype=np.float32)
    out_region_rects = np.zeros((max_k, n_frames, 4), dtype=np.float32)
    out_frame_weights = np.zeros((max_k, n_frames), dtype=np.float32)
    out_roll_angles = np.zeros((max_k, n_frames), dtype=np.float32) if align_face else None
    out_track_areas = np.zeros((max_k,), dtype=np.float32)
    out_num_tracks = ctypes.c_int32(0)

    opts_bytes = _encode_plan_options_json(options_json)

    params = params_cls()
    ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
    params.struct_size = ctypes.sizeof(params)
    params.num_frames = n_frames
    params.frame_width = w
    params.frame_height = h
    params.detections = det_ptr
    params.num_detections = det_count
    params.max_regions = max_k
    params.crop_factor = float(crop_factor)
    params.min_region_px = float(min_face_px)
    params.max_region_ratio = float(max_face_ratio)
    params.min_confidence = float(confidence)
    params.smooth_pos_window = 0 if n_frames == 1 else 5
    params.smooth_size_window = 0 if n_frames == 1 else 7
    params.smooth_weight_window = 0 if n_frames == 1 else 5
    params.flags = flag_align_roll if align_face else 0
    params.options_json = opts_bytes

    f_ptr = ctypes.POINTER(ctypes.c_float)
    params.out_crop_boxes = out_crop_boxes.ctypes.data_as(f_ptr)
    params.out_crop_boxes_capacity = int(out_crop_boxes.nbytes)
    params.out_region_rects_norm = out_region_rects.ctypes.data_as(f_ptr)
    params.out_region_rects_capacity = int(out_region_rects.nbytes)
    params.out_frame_weights = out_frame_weights.ctypes.data_as(f_ptr)
    params.out_frame_weights_capacity = int(out_frame_weights.nbytes)
    if out_roll_angles is not None:
        params.out_roll_angles = out_roll_angles.ctypes.data_as(f_ptr)
        params.out_roll_angles_capacity = int(out_roll_angles.nbytes)
    else:
        params.out_roll_angles = None
        params.out_roll_angles_capacity = 0
    params.out_track_areas = out_track_areas.ctypes.data_as(f_ptr)
    params.out_track_areas_capacity = int(out_track_areas.nbytes)
    params.out_num_tracks = ctypes.pointer(out_num_tracks)

    st = int(native.qf_enhance_plan_regions(ctypes.pointer(params)))
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncFaceDetect: qf_enhance_plan_regions failed (status {st}): {_last_err_text(native)}"
        )

    k = int(out_num_tracks.value)
    if k < 0 or k > max_k:
        raise RuntimeError(
            f"QuantFuncFaceDetect: qf_enhance_plan_regions returned invalid track count {k} (max {max_k})"
        )

    # Keep det_arr and opts_bytes alive across C call above.
    _ = (det_arr, opts_bytes)

    return {
        "schema_version": 1,
        "kind": "face",
        "num_frames": n_frames,
        "src_size": (w, h),
        "num_tracks": k,
        "crop_boxes": np.ascontiguousarray(out_crop_boxes[:k], dtype=np.float32),
        "region_rects_norm": np.ascontiguousarray(out_region_rects[:k], dtype=np.float32),
        "frame_weights": np.ascontiguousarray(out_frame_weights[:k], dtype=np.float32),
        "roll_angles": (
            np.ascontiguousarray(out_roll_angles[:k], dtype=np.float32)
            if out_roll_angles is not None
            else None
        ),
        "track_areas": [float(v) for v in out_track_areas[:k].tolist()],
        "meta": {
            "detector": str(detector_name),
            "backend": str(backend_name),
            "detect_stride": int(detect_stride),
            "has_kpts": bool(has_kpts),
        },
    }


def _validate_shot_segments(shot_segments, num_frames):
    """Validate that shot_segments is a contiguous disjoint partition of [0, num_frames)."""
    if not isinstance(shot_segments, (list, tuple)) or len(shot_segments) == 0:
        raise ValueError("QuantFuncFaceDetect: shot_segments must be a non-empty list of (start, end) tuples")
    n = int(num_frames)
    norm = []
    expected_start = 0
    for seg in shot_segments:
        if not isinstance(seg, (list, tuple)) or len(seg) != 2:
            raise ValueError(f"QuantFuncFaceDetect: malformed shot segment {seg!r}")
        s, e = seg
        if isinstance(s, bool) or isinstance(e, bool) or not isinstance(s, int) or not isinstance(e, int):
            raise ValueError(f"QuantFuncFaceDetect: shot segment bounds must be int, got {seg!r}")
        if s != expected_start or e <= s or e > n:
            raise ValueError(
                f"QuantFuncFaceDetect: non-contiguous or out-of-range shot segment {seg!r} "
                f"(expected start={expected_start}, num_frames={n})"
            )
        norm.append((int(s), int(e)))
        expected_start = int(e)
    if expected_start != n:
        raise ValueError(
            f"QuantFuncFaceDetect: shot_segments ended at {expected_start}, expected num_frames={n}"
        )
    return norm


def plan_region_tracks_by_shots(
    *,
    detections,
    shot_segments,
    num_frames,
    frame_width,
    frame_height,
    max_faces=4,
    crop_factor=2.0,
    min_face_px=24,
    max_face_ratio=1.0,
    confidence=0.35,
    align_face=True,
    detector_name=DEFAULT_DETECTOR,
    backend_name="onnx_scrfd",
    detect_stride=4,
    has_kpts=False,
    options_json=None,
    lib=None,
):
    """Plan region tracks per shot segment.

    Schema contract:
      - Single shot (len(shot_segments) == 1): strictly returns schema_version == 1
        with all legacy top-level fields intact (zero downstream regression).
      - Multi-shot (len(shot_segments) >= 2): plans each [s, e) independently via native
        qf_enhance_plan_regions so distant shots keep full max_faces quota and zero
        cross-cut box smear, returning schema_version == 2 with `shot_segments` and
        `segments` (0-face segments cleanly represented with num_tracks == 0).
    """
    n_frames = int(num_frames)
    w = int(frame_width)
    h = int(frame_height)
    norm_segs = _validate_shot_segments(shot_segments, n_frames)
    native = _require_enhance_lib(lib)

    if len(norm_segs) == 1:
        filtered = _filter_roll_spikes_per_shot(detections)
        surviving_kpts = bool(has_kpts and any(d.get("kpts") is not None for d in filtered)) if filtered else False
        return plan_region_tracks_native(
            detections=filtered,
            num_frames=n_frames,
            frame_width=w,
            frame_height=h,
            max_faces=max_faces,
            crop_factor=crop_factor,
            min_face_px=min_face_px,
            max_face_ratio=max_face_ratio,
            confidence=confidence,
            align_face=align_face,
            detector_name=detector_name,
            backend_name=backend_name,
            detect_stride=detect_stride,
            has_kpts=surviving_kpts,
            options_json=options_json,
            lib=native,
        )

    segments_out = []
    total_tracks = 0
    any_surviving_kpts = False
    for seg_start, seg_end in norm_segs:
        seg_len = seg_end - seg_start
        seg_dets = []
        for d in detections:
            fidx = int(d["frame_index"])
            if seg_start <= fidx < seg_end:
                item = dict(d)
                item["frame_index"] = fidx - seg_start
                seg_dets.append(item)
        seg_dets = _filter_roll_spikes_per_shot(seg_dets)
        seg_has_kpts = any(d.get("kpts") is not None for d in seg_dets)
        if seg_has_kpts:
            any_surviving_kpts = True
        seg_plan = plan_region_tracks_native(
            detections=seg_dets,
            num_frames=seg_len,
            frame_width=w,
            frame_height=h,
            max_faces=max_faces,
            crop_factor=crop_factor,
            min_face_px=min_face_px,
            max_face_ratio=max_face_ratio,
            confidence=confidence,
            align_face=align_face,
            detector_name=detector_name,
            backend_name=backend_name,
            detect_stride=detect_stride,
            has_kpts=seg_has_kpts,
            options_json=options_json,
            lib=native,
        )
        seg_k = int(seg_plan["num_tracks"])
        total_tracks += seg_k
        segments_out.append({
            "frame_start": int(seg_start),
            "frame_end": int(seg_end),
            "num_tracks": seg_k,
            "crop_boxes": seg_plan["crop_boxes"],
            "region_rects_norm": seg_plan["region_rects_norm"],
            "frame_weights": seg_plan["frame_weights"],
            "roll_angles": seg_plan["roll_angles"],
            "track_areas": seg_plan["track_areas"],
        })

    return {
        "schema_version": 2,
        "kind": "face",
        "num_frames": n_frames,
        "src_size": (w, h),
        "num_tracks": int(total_tracks),
        "shot_segments": norm_segs,
        "segments": segments_out,
        "meta": {
            "detector": str(detector_name),
            "backend": str(backend_name),
            "detect_stride": int(detect_stride),
            "has_kpts": bool(any_surviving_kpts),
            "shot_cut_detect": True,
            "num_shots": len(segments_out),
        },
    }


def _validate_numeric_arg(val, name, lo, hi, *, as_int=False):
    if isinstance(val, bool):
        raise ValueError(f"QuantFuncFaceDetect: {name} must be numeric, got bool {val!r}")
    if as_int:
        if not isinstance(val, int):
            raise ValueError(f"QuantFuncFaceDetect: {name} must be an integer, got {val!r}")
        out = int(val)
    else:
        if not isinstance(val, (int, float)):
            raise ValueError(f"QuantFuncFaceDetect: {name} must be a number, got {val!r}")
        out = float(val)
        if not math.isfinite(out):
            raise ValueError(f"QuantFuncFaceDetect: {name} must be finite, got {val!r}")
    if out < lo or out > hi:
        raise ValueError(f"QuantFuncFaceDetect: {name}={out!r} must be in [{lo}, {hi}]")
    return out


class QuantFuncFaceDetect:
    """Model-agnostic face detection and region-track planning node."""

    @classmethod
    def INPUT_TYPES(cls):
        choices = detector_choices()
        default_det = _pick_default_detector(choices)
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Input video frames or image batch [N, H, W, C]."},
                ),
                "detector": (
                    choices,
                    {
                        "default": default_det,
                        "tooltip": (
                            f"Local face detector file from ComfyUI/models/facedetection/ or "
                            f"ComfyUI/models/ultralytics/bbox/ (zero automatic downloads). "
                            f"Download {DEFAULT_DETECTOR} (~3.3 MB ONNX) from "
                            f"{DEFAULT_DETECTOR_DOWNLOAD_URL} (fallback: det_2.5g.onnx in "
                            f"{DEFAULT_DETECTOR_FALLBACK_URL}) and save to "
                            f"ComfyUI/models/facedetection/{DEFAULT_DETECTOR}. "
                            f"Also supports scrfd_2.5g*.onnx, YuNet, YOLO-face ONNX, and legacy local .pt files."
                        ),
                    },
                ),
            },
            "optional": {
                "max_faces": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Maximum number of faces to keep, ranked strictly from largest area to smallest.",
                    },
                ),
                "detect_stride": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Run detection every N frames plus the final frame; intermediate frames are smoothly tracked.",
                    },
                ),
                "confidence": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.05,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Minimum face detection confidence score.",
                    },
                ),
                "crop_factor": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 1.4,
                        "max": 3.5,
                        "step": 0.1,
                        "tooltip": "Context expansion ratio around each detected face box.",
                    },
                ),
                "align_face": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use 5-point landmarks (when provided by the detector) to align tilted faces and invert on stitch.",
                    },
                ),
                "min_face_px": (
                    "INT",
                    {
                        "default": 24,
                        "min": 0,
                        "max": 256,
                        "step": 4,
                        "tooltip": "Minimum face box side length in pixels to ignore tiny background false positives.",
                    },
                ),
                "max_face_ratio": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Maximum face-height / frame-height ratio. Default 1.0 disables skipping large close-up faces.",
                    },
                ),
                "shot_cut_detect": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Detect hard shot cuts and plan face tracks independently per shot "
                            "to prevent cross-cut box smear and keep distant faces within quota."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("QF_REGION_TRACK",)
    RETURN_NAMES = ("region_track",)
    FUNCTION = "detect"
    CATEGORY = "image/postprocessing"
    DESCRIPTION = (
        f"Detects faces across images or video frames using a local ONNX (recommended) or legacy PT "
        f"detector and plans area-prioritized, temporally smoothed region tracks for QuantFuncRegionRefine. "
        f"Download {DEFAULT_DETECTOR} from {DEFAULT_DETECTOR_DOWNLOAD_URL} and place it in "
        f"ComfyUI/models/facedetection/."
    )

    def detect(
        self,
        images,
        detector=DEFAULT_DETECTOR,
        max_faces=4,
        detect_stride=4,
        confidence=0.35,
        crop_factor=2.0,
        align_face=True,
        min_face_px=24,
        max_face_ratio=1.0,
        shot_cut_detect=True,
    ):
        max_faces_i = _validate_numeric_arg(max_faces, "max_faces", 1, 16, as_int=True)
        stride_i = _validate_numeric_arg(detect_stride, "detect_stride", 1, 16, as_int=True)
        conf_f = _validate_numeric_arg(confidence, "confidence", 0.05, 0.95, as_int=False)
        crop_f = _validate_numeric_arg(crop_factor, "crop_factor", 1.1, 6.0, as_int=False)
        min_px_i = _validate_numeric_arg(min_face_px, "min_face_px", 0, 16384, as_int=True)
        max_ratio_f = _validate_numeric_arg(max_face_ratio, "max_face_ratio", 0.1, 10.0, as_int=False)
        align_b = bool(align_face)
        shot_cut_b = bool(shot_cut_detect)

        # Fail closed on missing native enhancement API before running detection work.
        native = _require_enhance_lib()
        real_path, ext = resolve_detector_path(detector)
        rgb = _validate_images_view(images)
        n_frames, src_h, src_w, _ = (int(d) for d in rgb.shape)
        eff_stride = 1 if n_frames == 1 else stride_i
        if shot_cut_b and n_frames >= 2 * SHOT_CUT_MIN_FRAMES:
            shot_segments = _detect_shot_cuts(rgb)
        else:
            shot_segments = [(0, n_frames)]
        sample_indices = sorted(
            {
                idx
                for seg_s, seg_e in shot_segments
                for idx in (*range(seg_s, seg_e, eff_stride), seg_s, seg_e - 1)
            }
        )

        active_provider = None
        if ext == ".onnx":
            entry = _load_onnx_detector(real_path)
            backend_name = entry["backend"]
            active_provider = entry.get("active_provider")
            try:
                dets, any_kpts = _run_onnx_on_frames(entry, rgb, sample_indices, conf_f)
            finally:
                _soft_empty_comfy_cache()
        else:
            backend_name = "ultralytics_pt"
            dets, any_kpts = _run_ultralytics_pt_on_frames(real_path, rgb, sample_indices, conf_f)

        track = plan_region_tracks_by_shots(
            detections=dets,
            shot_segments=shot_segments,
            num_frames=n_frames,
            frame_width=src_w,
            frame_height=src_h,
            max_faces=max_faces_i,
            crop_factor=crop_f,
            min_face_px=min_px_i,
            max_face_ratio=max_ratio_f,
            confidence=conf_f,
            align_face=align_b,
            detector_name=detector,
            backend_name=backend_name,
            detect_stride=eff_stride,
            has_kpts=any_kpts,
            lib=native,
        )
        if active_provider and isinstance(track.get("meta"), dict):
            track["meta"]["provider"] = str(active_provider)
        return (track,)
