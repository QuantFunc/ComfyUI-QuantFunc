"""Multi-character 1:1 identity engine for QuantFunc Face Refine v2.

Implements the 5-layer identity locking pipeline with zero heavy resident VRAM:
  1) All-face extraction (single portrait, multi-image batch, group photo, character sheet)
     + 256-D L2-normalized OKLab torso histogram (strict RGBA alpha > 0.1 foreground masking)
     + multi-angle Prototype Bank clustering (cos >= 0.55, forbidding same-image merge).
  2) Per-track Top-5 sharpest/frontal crop ArcFace aggregation (~20 ms, try...finally unload).
  3) Scale-adaptive ArcFace + OKLab torso similarity, exact pure-NumPy Hungarian 1:1 matching,
     0.06 ambiguity margin, single-reference 0 ms reuse bypass, and >=64px self-anchor fallback.
  4) Deterministic order fallback ("left_to_right" / "by_track_order") for uniform-clad tiny faces.
  5) Graceful fallback to 256-D OKLab Torso + Hungarian when w600k_mbf.onnx is absent.
     Note: InsightFace code is MIT-licensed, whereas default pretrained ArcFace weights
     (w600k_mbf.onnx in buffalo_m.zip) are strictly Non-Commercial Research Only.
     The built-in 256-D OKLab Torso and order modes use no InsightFace weights.

Security invariants:
  - Strict path confinement for FaceID ONNX assets (rejects absolute, drive, UNC, '..', symlinks).
  - Strict <= 128 MiB file size cap and protobuf external_data rejection.
  - Zero OpenCV / SciPy dependencies; zero module-level numeric constants.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import re
from typing import NamedTuple

import numpy as np

_log = logging.getLogger(__name__)

# InsightFace ArcFace code is MIT-licensed, whereas default pretrained weights
# (w600k_mbf.onnx / buffalo_m.zip) are strictly Non-Commercial Research Only.
# Commercial production deployments must obtain upstream licensing, substitute
# commercially licensed face-embedding ONNX weights, or rely on built-in OKLab/order modes.
DEFAULT_FACE_ID_MODEL = "w600k_mbf.onnx"
FACE_ID_ENV_DIR = "QF_FACE_ID_MODELS_DIR"
FACE_ID_ENV_MATCH_MODE = "QF_FACE_REF_MATCH_MODE"
FACE_ID_BUILTIN_CHOICES = ("auto", "left_to_right", "by_track_order", "off")
_FACE_ID_SUBDIRS = ("insightface", os.path.join("insightface", "models"), "facedetection")
_FACE_ID_FOLDER_KEYS = ("insightface", "facedetection")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class _IdPolicy(NamedTuple):
    max_onnx_bytes: int
    arcface_dim: int
    arcface_size: int
    alpha_min: float
    alpha_min_frac: float
    min_fg_pixels: int
    oklab_l_bins: int
    oklab_a_bins: int
    oklab_b_bins: int
    oklab_ab_abs: float
    proto_cos_thresh: float
    same_img_iou_merge: float
    arc_scale_hi_px: float
    arc_scale_lo_px: float
    arc_weight_min: float
    tau_arc_small: float
    tau_arc_std: float
    tau_torso_only: float
    tau_self_arc: float
    tau_self_torso: float
    ambiguity_margin: float
    top_k_frames: int
    self_anchor_min_px: float
    self_anchor_closeup_px: float
    self_anchor_min_sharp: float
    self_anchor_scale_gain: float
    turnaround_subview_area_ratio: float


def _id_policy() -> _IdPolicy:
    return _IdPolicy(
        max_onnx_bytes=128 * 1024 * 1024,
        arcface_dim=512,
        arcface_size=112,
        alpha_min=0.1,
        alpha_min_frac=0.01,
        min_fg_pixels=8,
        oklab_l_bins=4,
        oklab_a_bins=8,
        oklab_b_bins=8,
        oklab_ab_abs=0.35,
        proto_cos_thresh=0.55,
        same_img_iou_merge=0.50,
        arc_scale_hi_px=32.0,
        arc_scale_lo_px=12.0,
        arc_weight_min=0.35,
        tau_arc_small=0.28,
        tau_arc_std=0.32,
        tau_torso_only=0.55,
        tau_self_arc=0.55,
        tau_self_torso=0.72,
        ambiguity_margin=0.06,
        top_k_frames=5,
        self_anchor_min_px=64.0,
        self_anchor_closeup_px=112.0,
        self_anchor_min_sharp=0.05,
        self_anchor_scale_gain=1.30,
        turnaround_subview_area_ratio=0.35,
    )


def _arcface_template_112() -> np.ndarray:
    return np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )


def _soft_empty_comfy_cache() -> None:
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        if callable(getattr(mm, "soft_empty_cache", None)):
            mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Security Jail & ONNX Asset Verification (zero external_data, <= 128 MiB)
# ---------------------------------------------------------------------------

def _validate_override_dir(raw_dir: str) -> str:
    if not isinstance(raw_dir, str) or not raw_dir.strip() or raw_dir != raw_dir.strip():
        raise ValueError(f"QuantFuncFaceID: {FACE_ID_ENV_DIR} must be a non-empty directory path")
    if "\x00" in raw_dir:
        raise ValueError(f"QuantFuncFaceID: {FACE_ID_ENV_DIR} must not contain NUL bytes")
    if raw_dir.startswith("\\\\") or raw_dir.startswith("//"):
        raise ValueError(f"QuantFuncFaceID: UNC paths are forbidden in {FACE_ID_ENV_DIR}: {raw_dir!r}")
    norm_sl = raw_dir.replace("\\", "/")
    if ".." in norm_sl.split("/"):
        raise ValueError(f"QuantFuncFaceID: '..' traversal is forbidden in {FACE_ID_ENV_DIR}: {raw_dir!r}")
    if not os.path.isabs(raw_dir):
        raise ValueError(f"QuantFuncFaceID: {FACE_ID_ENV_DIR} must be an absolute directory path: {raw_dir!r}")
    if os.path.islink(raw_dir):
        raise ValueError(f"QuantFuncFaceID: symlink directory is forbidden in {FACE_ID_ENV_DIR}: {raw_dir!r}")
    if not os.path.isdir(raw_dir):
        raise ValueError(f"QuantFuncFaceID: {FACE_ID_ENV_DIR} does not exist or is not a directory: {raw_dir!r}")
    return os.path.realpath(raw_dir)


def _face_id_search_roots(folder_paths_mod=None, search_roots=None) -> list[str]:
    if search_roots is not None:
        return [os.path.normpath(os.fspath(p)) for p in search_roots if p]

    roots: list[str] = []
    seen: set[str] = set()

    def _add(path) -> None:
        if not path:
            return
        norm = os.path.normpath(os.fspath(path))
        if norm not in seen:
            seen.add(norm)
            roots.append(norm)

    env_dir = os.environ.get(FACE_ID_ENV_DIR)
    if env_dir is not None and env_dir != "":
        _add(_validate_override_dir(env_dir))

    fp = folder_paths_mod
    if fp is None:
        try:
            import folder_paths as fp  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            fp = None

    if fp is not None:
        get_paths = getattr(fp, "get_folder_paths", None)
        if callable(get_paths):
            for key in _FACE_ID_FOLDER_KEYS:
                try:
                    for item in get_paths(key) or ():
                        _add(item)
                except Exception:  # noqa: BLE001
                    continue
        models_dir = getattr(fp, "models_dir", None)
        if isinstance(models_dir, (str, os.PathLike)) and os.fspath(models_dir):
            base = os.fspath(models_dir)
            for sub in _FACE_ID_SUBDIRS:
                _add(os.path.join(base, sub))
    return roots


def validate_face_id_model_name(model_name: str) -> tuple[str, ...]:
    """Validate relative FaceID ONNX path (matching qf_face_detect security jail)."""
    if not isinstance(model_name, str):
        raise ValueError(f"QuantFuncFaceID: face_id_model must be str, got {type(model_name).__name__}")
    if not model_name or model_name != model_name.strip():
        raise ValueError(f"QuantFuncFaceID: invalid empty/whitespace face_id_model {model_name!r}")
    if "\x00" in model_name:
        raise ValueError("QuantFuncFaceID: face_id_model must not contain NUL bytes")
    if _DRIVE_PREFIX_RE.match(model_name):
        raise ValueError(f"QuantFuncFaceID: drive-prefixed path forbidden: {model_name!r}")
    if os.path.isabs(model_name) or model_name.startswith(("/", "\\")):
        raise ValueError(f"QuantFuncFaceID: absolute or UNC path forbidden: {model_name!r}")
    if os.sep != "\\" and "\\" in model_name:
        raise ValueError(f"QuantFuncFaceID: backslash forbidden: {model_name!r}")
    norm = model_name.replace("\\", "/") if os.sep == "\\" else model_name
    parts = norm.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise ValueError(f"QuantFuncFaceID: invalid path segment in {model_name!r}")
    base = parts[-1]
    if not base.lower().endswith(".onnx") or len(base) <= len(".onnx"):
        raise ValueError(f"QuantFuncFaceID: model must be a non-empty .onnx filename, got {model_name!r}")
    return tuple(parts)


class _OnnxPbSchema(NamedTuple):
    max_depth: int
    model_graph: int
    model_functions: int
    graph_node: int
    graph_initializer: int
    graph_sparse_initializer: int
    sparse_values: int
    sparse_indices: int
    node_attribute: int
    func_node: int
    func_attr_proto: int
    attr_t: int
    attr_g: int
    attr_tensors: int
    attr_graphs: int
    attr_sparse_tensor: int
    attr_sparse_tensors: int
    tensor_external_data: int
    tensor_data_location: int


def _onnx_pb_schema() -> _OnnxPbSchema:
    """Return onnx.proto field numbers and safety limit cleanly without module numeric constants."""
    return _OnnxPbSchema(
        max_depth=32,
        model_graph=7,
        model_functions=25,
        graph_node=1,
        graph_initializer=5,
        graph_sparse_initializer=15,
        sparse_values=1,
        sparse_indices=2,
        node_attribute=5,
        func_node=7,
        func_attr_proto=11,
        attr_t=5,
        attr_g=6,
        attr_tensors=10,
        attr_graphs=11,
        attr_sparse_tensor=22,
        attr_sparse_tensors=23,
        tensor_external_data=13,
        tensor_data_location=14,
    )


def _read_varint(buf: bytes, pos: int, end: int) -> tuple[int, int]:
    val = 0
    shift = 0
    limit = 64
    while pos < end and shift < limit:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("truncated or overlong protobuf varint")


def _iter_pb_fields(buf: bytes, start: int, end: int, *, depth: int = 0):
    max_depth = _onnx_pb_schema().max_depth
    if depth > max_depth:
        raise ValueError(f"protobuf nesting depth exceeds {max_depth}")
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fnum = tag >> 3
        wtype = tag & 0x7
        if fnum == 0:
            raise ValueError("protobuf field number 0 is invalid")
        if wtype == 0:
            val, pos = _read_varint(buf, pos, end)
            yield fnum, wtype, val, 0, 0
        elif wtype == 1:
            if pos + 8 > end:
                raise ValueError("truncated protobuf 64-bit field")
            yield fnum, wtype, 0, pos, pos + 8
            pos += 8
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos, end)
            if ln < 0 or pos + ln > end:
                raise ValueError("protobuf length-delimited field out of bounds")
            yield fnum, wtype, ln, pos, pos + ln
            pos += ln
        elif wtype == 5:
            if pos + 4 > end:
                raise ValueError("truncated protobuf 32-bit field")
            yield fnum, wtype, 0, pos, pos + 4
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wtype}")


def _tensor_proto_has_external_data(buf: bytes, start: int, end: int, *, depth: int = 0) -> bool:
    schema = _onnx_pb_schema()
    for fnum, wtype, val, s, e in _iter_pb_fields(buf, start, end, depth=depth):
        if fnum == schema.tensor_external_data and wtype == 2 and e > s:
            return True
        if fnum == schema.tensor_data_location and wtype == 0 and int(val) == 1:
            return True
    return False


def _sparse_tensor_has_external_data(buf: bytes, start: int, end: int, *, depth: int) -> bool:
    schema = _onnx_pb_schema()
    for fnum, wtype, _val, s, e in _iter_pb_fields(buf, start, end, depth=depth):
        if fnum in (schema.sparse_values, schema.sparse_indices) and wtype == 2:
            if _tensor_proto_has_external_data(buf, s, e, depth=depth + 1):
                return True
    return False


def _attr_proto_has_external_data(buf: bytes, start: int, end: int, *, depth: int) -> bool:
    schema = _onnx_pb_schema()
    for afnum, awtype, _aval, ts, te in _iter_pb_fields(buf, start, end, depth=depth):
        if awtype != 2:
            continue
        if afnum in (schema.attr_t, schema.attr_tensors):
            if _tensor_proto_has_external_data(buf, ts, te, depth=depth + 1):
                return True
        elif afnum in (schema.attr_g, schema.attr_graphs):
            if _graph_proto_has_external_data(buf, ts, te, depth=depth + 1):
                return True
        elif afnum in (schema.attr_sparse_tensor, schema.attr_sparse_tensors):
            if _sparse_tensor_has_external_data(buf, ts, te, depth=depth + 1):
                return True
    return False


def _node_proto_has_external_data(buf: bytes, start: int, end: int, *, depth: int) -> bool:
    f_attr = _onnx_pb_schema().node_attribute
    for nfnum, nwtype, _nval, as_, ae in _iter_pb_fields(buf, start, end, depth=depth):
        if nfnum == f_attr and nwtype == 2:
            if _attr_proto_has_external_data(buf, as_, ae, depth=depth + 1):
                return True
    return False


def _graph_proto_has_external_data(buf: bytes, start: int, end: int, *, depth: int = 0) -> bool:
    schema = _onnx_pb_schema()
    for gfnum, gwtype, _gval, cs, ce in _iter_pb_fields(buf, start, end, depth=depth):
        if gwtype != 2:
            continue
        if gfnum == schema.graph_initializer:
            if _tensor_proto_has_external_data(buf, cs, ce, depth=depth + 1):
                return True
        elif gfnum == schema.graph_sparse_initializer:
            if _sparse_tensor_has_external_data(buf, cs, ce, depth=depth + 1):
                return True
        elif gfnum == schema.graph_node:
            if _node_proto_has_external_data(buf, cs, ce, depth=depth + 1):
                return True
    return False


def _function_proto_has_external_data(buf: bytes, start: int, end: int, *, depth: int = 0) -> bool:
    schema = _onnx_pb_schema()
    for ffnum, fwtype, _fval, cs, ce in _iter_pb_fields(buf, start, end, depth=depth):
        if fwtype != 2:
            continue
        if ffnum == schema.func_node:
            if _node_proto_has_external_data(buf, cs, ce, depth=depth + 1):
                return True
        elif ffnum == schema.func_attr_proto:
            if _attr_proto_has_external_data(buf, cs, ce, depth=depth + 1):
                return True
    return False


def _onnx_bytes_have_external_data(data: bytes) -> bool:
    """Fail-closed ONNX ModelProto protobuf wire scan for external_data / malformed framing."""
    schema = _onnx_pb_schema()
    try:
        n = len(data)
        for fnum, wtype, _val, gs, ge in _iter_pb_fields(data, 0, n, depth=0):
            if wtype != 2:
                continue
            if fnum == schema.model_graph:
                if _graph_proto_has_external_data(data, gs, ge, depth=1):
                    return True
            elif fnum == schema.model_functions:
                if _function_proto_has_external_data(data, gs, ge, depth=1):
                    return True
        return False
    except (ValueError, RecursionError):
        return True


def _verify_face_id_candidate(candidate: str, real_roots: list[str], model_name: str) -> str:
    pol = _id_policy()
    if os.path.isdir(candidate):
        raise ValueError(f"QuantFuncFaceID: {model_name!r} resolves to a directory, not a weight file")
    if os.path.islink(candidate) and not os.path.exists(candidate):
        raise ValueError(f"QuantFuncFaceID: {model_name!r} is a broken symlink")
    if not os.path.isfile(candidate):
        raise ValueError(f"QuantFuncFaceID: {model_name!r} is not a regular file")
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
        raise ValueError(f"QuantFuncFaceID: {model_name!r} escapes allowed FaceID model directories")

    size_bytes = os.stat(cand_real).st_size
    if size_bytes <= 0:
        raise ValueError(f"QuantFuncFaceID: {model_name!r} is empty (0 bytes)")
    if size_bytes > pol.max_onnx_bytes:
        raise ValueError(
            f"QuantFuncFaceID: {model_name!r} size ({size_bytes} bytes) exceeds 128 MiB limit ({pol.max_onnx_bytes})"
        )
    with open(cand_real, "rb") as fh:
        raw_bytes = fh.read()
    if _onnx_bytes_have_external_data(raw_bytes):
        raise ValueError(f"QuantFuncFaceID: {model_name!r} references forbidden ONNX external_data")
    return cand_real


def face_id_model_choices(folder_paths_mod=None, search_roots=None) -> list[str]:
    """Return UI dropdown choices: builtin options first, then safe local *.onnx files (w600k_mbf first)."""
    try:
        roots = _face_id_search_roots(folder_paths_mod=folder_paths_mod, search_roots=search_roots)
    except ValueError:
        roots = []
    discovered: set[str] = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        root_real = os.path.realpath(root)
        for cur_dir, dirnames, filenames in os.walk(root_real):
            safe_dirs = []
            for d in sorted(dirnames):
                full_d = os.path.join(cur_dir, d)
                try:
                    if os.path.commonpath([root_real, os.path.realpath(full_d)]) == root_real:
                        safe_dirs.append(d)
                except ValueError:
                    continue
            dirnames[:] = safe_dirs
            for fname in sorted(filenames):
                if not fname.lower().endswith(".onnx"):
                    continue
                if "det_" in fname.lower() or "bnkps" in fname.lower() or "yunet" in fname.lower():
                    continue
                full_f = os.path.join(cur_dir, fname)
                try:
                    if os.path.commonpath([root_real, os.path.realpath(full_f)]) != root_real:
                        continue
                except ValueError:
                    continue
                rel = os.path.relpath(full_f, root_real).replace(os.sep, "/")
                discovered.add(rel)

    def _sort_key(item: str):
        low = os.path.basename(item).lower()
        prio = 0 if low == DEFAULT_FACE_ID_MODEL else (1 if "w600k" in low else 2)
        return (prio, item.lower(), item)

    return list(FACE_ID_BUILTIN_CHOICES) + sorted(discovered, key=_sort_key)


def resolve_face_id_model_path(
    model_name: str = "auto",
    *,
    folder_paths_mod=None,
    search_roots=None,
) -> str | None:
    """Resolve and strictly jail-validate an optional FaceID ONNX asset.

    When `model_name == "auto"`: returns None cleanly if no model is installed on disk,
    while still raising ValueError fail-closed if a found file violates security/integrity rules.
    """
    roots = _face_id_search_roots(folder_paths_mod=folder_paths_mod, search_roots=search_roots)
    real_roots = [os.path.realpath(r) for r in roots if os.path.isdir(r)]

    if model_name == "auto":
        choices = [c for c in face_id_model_choices(folder_paths_mod=folder_paths_mod, search_roots=roots)
                   if c not in FACE_ID_BUILTIN_CHOICES]
        target = choices[0] if choices else DEFAULT_FACE_ID_MODEL
        parts = validate_face_id_model_name(target)
        for root in roots:
            cand = os.path.join(root, *parts)
            if os.path.lexists(cand):
                return _verify_face_id_candidate(cand, real_roots, target)
        return None

    parts = validate_face_id_model_name(model_name)
    for root in roots:
        cand = os.path.join(root, *parts)
        if os.path.lexists(cand):
            return _verify_face_id_candidate(cand, real_roots, model_name)
    raise FileNotFoundError(
        f"QuantFuncFaceID: '{model_name}' not found under ComfyUI/models/insightface/ or ComfyUI/models/facedetection/."
    )


# ---------------------------------------------------------------------------
# Layer 1: 256-D OKLab Torso Histogram (RGBA alpha > 0.1 invariant)
# ---------------------------------------------------------------------------

def _srgb_to_oklab(rgb_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert [M, 3] sRGB float32 in [0, 1] to OKLab (L, a, b)."""
    c = np.clip(rgb_f32, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power(np.maximum((c + 0.055) / 1.055, 0.0), 2.4))
    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.maximum(l_cone, 0.0))
    m_ = np.cbrt(np.maximum(m_cone, 0.0))
    s_ = np.cbrt(np.maximum(s_cone, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L, a, b_ok


def extract_torso_oklab_256d(
    img_hwc: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
    alpha_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute a 256-D (4x8x8) L2-normalized OKLab histogram over the torso/collar region below a face.

    Strict RGBA invariance: pixels with `alpha_mask <= 0.1` are completely excluded before OKLab conversion.
    Returns None when the image or foreground mask is effectively empty/transparent.
    """
    pol = _id_policy()
    arr = np.asarray(img_hwc, dtype=np.float32)
    if arr.ndim != 3 or int(arr.shape[0]) < 4 or int(arr.shape[1]) < 4 or int(arr.shape[2]) < 3:
        return None
    h, w, ch = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])

    fg = None
    if alpha_mask is not None:
        am = np.asarray(alpha_mask)
        if am.shape != (h, w):
            return None
        fg = am if am.dtype == bool else (am.astype(np.float32) > pol.alpha_min)
    elif ch >= 4:
        fg = arr[..., 3] > pol.alpha_min

    if fg is not None and float(np.mean(fg)) < pol.alpha_min_frac:
        return None

    if bbox_xyxy is not None:
        x0, y0, x1, y1 = (float(v) for v in bbox_xyxy)
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        cx = 0.5 * (x0 + x1)
        tx0 = max(0, int(math.floor(cx - 0.9 * bw)))
        tx1 = min(w, int(math.ceil(cx + 0.9 * bw)))
        ty0 = max(0, int(math.floor(y1 + 0.1 * bh)))
        ty1 = min(h, int(math.ceil(y1 + 2.0 * bh)))
    else:
        tx0 = max(0, int(round(0.10 * w)))
        tx1 = min(w, int(round(0.90 * w)))
        ty0 = max(0, int(round(0.65 * h)))
        ty1 = h

    pixels = None
    if ty1 > ty0 and tx1 > tx0:
        roi_rgb = arr[ty0:ty1, tx0:tx1, :3]
        if fg is not None:
            roi_fg = fg[ty0:ty1, tx0:tx1]
            if int(np.count_nonzero(roi_fg)) >= pol.min_fg_pixels:
                pixels = roi_rgb[roi_fg]
        else:
            pixels = roi_rgb.reshape(-1, 3)

    if pixels is None or int(pixels.shape[0]) < pol.min_fg_pixels:
        # Tight face crop where torso below y1 is clipped: fall back to lower 35% collar/chin band.
        fb_y0 = max(0, int(round(0.65 * h)))
        fb_rgb = arr[fb_y0:h, :, :3]
        if fg is not None:
            fb_fg = fg[fb_y0:h, :]
            if int(np.count_nonzero(fb_fg)) >= pol.min_fg_pixels:
                pixels = fb_rgb[fb_fg]
            elif int(np.count_nonzero(fg)) >= pol.min_fg_pixels:
                pixels = arr[..., :3][fg]
            else:
                return None
        else:
            pixels = fb_rgb.reshape(-1, 3)

    if pixels is None or int(pixels.shape[0]) < pol.min_fg_pixels or not np.all(np.isfinite(pixels)):
        return None

    L, a, b_ok = _srgb_to_oklab(pixels)
    lb = np.clip(np.floor(L * pol.oklab_l_bins).astype(np.int32), 0, pol.oklab_l_bins - 1)
    ab_lim = pol.oklab_ab_abs
    ab = np.clip(
        np.floor(((a + ab_lim) / (2.0 * ab_lim)) * pol.oklab_a_bins).astype(np.int32),
        0,
        pol.oklab_a_bins - 1,
    )
    bb = np.clip(
        np.floor(((b_ok + ab_lim) / (2.0 * ab_lim)) * pol.oklab_b_bins).astype(np.int32),
        0,
        pol.oklab_b_bins - 1,
    )
    flat_idx = (lb * pol.oklab_a_bins + ab) * pol.oklab_b_bins + bb
    hist = np.bincount(flat_idx, minlength=pol.oklab_l_bins * pol.oklab_a_bins * pol.oklab_b_bins).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    return (hist / norm).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# ArcFace 112x112 Alignment + Transient ORT Session (try...finally unload)
# ---------------------------------------------------------------------------

def _align_face_112(img_rgb: np.ndarray, kpts: np.ndarray | None, box_xyxy: tuple[float, float, float, float] | None) -> np.ndarray:
    """Warp 5-point face (or square crop fallback) to 112x112 RGB float32 in [0, 1] using pure NumPy."""
    sz = _id_policy().arcface_size
    h, w = int(img_rgb.shape[0]), int(img_rgb.shape[1])

    use_sim = False
    if kpts is not None:
        kp = np.asarray(kpts, dtype=np.float32).reshape(-1)
        if kp.shape == (10,) and np.all(np.isfinite(kp)):
            src_pts = kp.reshape(5, 2)
            dst_pts = _arcface_template_112()
            src_mean = src_pts.mean(axis=0)
            dst_mean = dst_pts.mean(axis=0)
            src_c = src_pts - src_mean
            dst_c = dst_pts - dst_mean
            denom = float(np.sum(dst_c * dst_c))
            if denom > 1e-6:
                # Fit inverse similarity dst -> src directly for bilinear sampling.
                a_c = float(np.sum(dst_c[:, 0] * src_c[:, 0] + dst_c[:, 1] * src_c[:, 1])) / denom
                b_c = float(np.sum(dst_c[:, 0] * src_c[:, 1] - dst_c[:, 1] * src_c[:, 0])) / denom
                if math.hypot(a_c, b_c) > 1e-4:
                    use_sim = True

    grid_y, grid_x = np.mgrid[0:sz, 0:sz].astype(np.float32)
    if use_sim:
        sx = a_c * (grid_x - dst_mean[0]) - b_c * (grid_y - dst_mean[1]) + src_mean[0]
        sy = b_c * (grid_x - dst_mean[0]) + a_c * (grid_y - dst_mean[1]) + src_mean[1]
    else:
        if box_xyxy is not None:
            bx0, by0, bx1, by1 = (float(v) for v in box_xyxy)
        else:
            bx0, by0, bx1, by1 = 0.0, 0.0, float(w), float(h)
        bw = max(1.0, bx1 - bx0)
        bh = max(1.0, by1 - by0)
        sx = bx0 + ((grid_x + 0.5) / float(sz)) * bw - 0.5
        sy = by0 + ((grid_y + 0.5) / float(sz)) * bh - 0.5

    sx_c = np.clip(sx, 0.0, max(0.0, float(w - 1)))
    sy_c = np.clip(sy, 0.0, max(0.0, float(h - 1)))
    x0 = np.floor(sx_c).astype(np.int32)
    y0 = np.floor(sy_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (sx_c - x0)[..., None]
    wy = (sy_c - y0)[..., None]
    top = (1.0 - wx) * img_rgb[y0, x0, :3] + wx * img_rgb[y0, x1, :3]
    bot = (1.0 - wx) * img_rgb[y1, x0, :3] + wx * img_rgb[y1, x1, :3]
    return np.ascontiguousarray((1.0 - wy) * top + wy * bot, dtype=np.float32)


def _extract_arcface_embeddings(
    model_path: str,
    aligned_rgb_list: list[np.ndarray],
) -> np.ndarray:
    """Load FaceID ONNX session, extract L2-normalized 512-D embeddings, and unload in finally."""
    pol = _id_policy()
    if not aligned_rgb_list:
        return np.zeros((0, pol.arcface_dim), dtype=np.float32)

    import onnxruntime as ort  # noqa: PLC0415

    providers = ["CPUExecutionProvider"]
    try:
        avail = list(ort.get_available_providers())
        if "CUDAExecutionProvider" in avail:
            providers = [
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider",
            ]
        elif avail:
            non_trt = [p for p in avail if p != "TensorrtExecutionProvider"]
            providers = [non_trt[0]] if non_trt else [avail[0]]
    except Exception:  # noqa: BLE001
        pass

    sess = None
    try:
        try:
            sess = ort.InferenceSession(model_path, providers=providers)
        except Exception:  # noqa: BLE001
            sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

        inp = sess.get_inputs()[0]
        inp_shape = list(getattr(inp, "shape", ()) or ())
        if len(inp_shape) != 4:
            raise ValueError(f"QuantFuncFaceID: unexpected ONNX input rank {inp_shape!r}")
        for dim_idx, exp_val in ((1, 3), (2, pol.arcface_size), (3, pol.arcface_size)):
            d = inp_shape[dim_idx]
            if isinstance(d, (int, np.integer)) and int(d) > 0 and int(d) != exp_val:
                raise ValueError(f"QuantFuncFaceID: unexpected ONNX input shape {inp_shape!r}")

        n_items = len(aligned_rgb_list)
        blob = np.empty((n_items, 3, pol.arcface_size, pol.arcface_size), dtype=np.float32)
        for idx, patch in enumerate(aligned_rgb_list):
            p = np.clip(np.asarray(patch, dtype=np.float32), 0.0, 1.0)
            normed = (p * 255.0 - 127.5) / 127.5
            blob[idx] = np.transpose(normed, (2, 0, 1))

        dyn_b = inp_shape[0] is None or isinstance(inp_shape[0], str) or (
            isinstance(inp_shape[0], (int, np.integer)) and int(inp_shape[0]) <= 0
        )
        if dyn_b or n_items == 1:
            raw = sess.run(None, {inp.name: blob})[0]
            emb = np.asarray(raw, dtype=np.float32)
        else:
            parts = []
            for idx in range(n_items):
                out_i = np.asarray(sess.run(None, {inp.name: blob[idx : idx + 1]})[0], dtype=np.float32)
                parts.append(out_i.reshape(1, -1))
            emb = np.concatenate(parts, axis=0)

        if emb.ndim != 2 or int(emb.shape[0]) != n_items or int(emb.shape[1]) != pol.arcface_dim:
            raise ValueError(
                f"QuantFuncFaceID: unexpected ArcFace output shape {emb.shape}, expected ({n_items}, {pol.arcface_dim})"
            )
        if not np.all(np.isfinite(emb)):
            raise ValueError("QuantFuncFaceID: FaceID ONNX produced non-finite (NaN/Inf) embedding")

        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        if np.any(norms <= 1e-8):
            raise ValueError("QuantFuncFaceID: FaceID ONNX produced zero-norm embedding")
        return np.ascontiguousarray(emb / norms, dtype=np.float32)
    finally:
        if sess is not None:
            del sess
        gc.collect()
        _soft_empty_comfy_cache()


# ---------------------------------------------------------------------------
# Layer 1-4 Matching Pipeline
# ---------------------------------------------------------------------------

def _box_iou_xyxy(a, b) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(0.0, (ax1 - ax0) * (ay1 - ay0)) + max(0.0, (bx1 - bx0) * (by1 - by0)) - inter
    return inter / max(union, 1e-12)


def _laplacian_var(img_rgb: np.ndarray) -> float:
    if img_rgb.ndim != 3 or img_rgb.shape[0] < 3 or img_rgb.shape[1] < 3:
        return 1e-4
    lum = 0.299 * img_rgb[..., 0] + 0.587 * img_rgb[..., 1] + 0.114 * img_rgb[..., 2]
    lap = lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:] - 4.0 * lum[1:-1, 1:-1]
    return max(1e-6, float(np.var(lap)))


def _frontal_score(kpts) -> float:
    if kpts is None:
        return 0.5
    arr = np.asarray(kpts, dtype=np.float32).reshape(-1)
    if arr.shape != (10,) or not np.all(np.isfinite(arr)):
        return 0.5
    d_le = math.hypot(float(arr[4] - arr[0]), float(arr[5] - arr[1]))
    d_re = math.hypot(float(arr[4] - arr[2]), float(arr[5] - arr[3]))
    hi = max(d_le, d_re, 1e-5)
    lo = min(d_le, d_re)
    return 0.35 + 0.65 * (lo / hi)


def _hungarian_min_cost(cost: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy O(N^3) Jonker-Volgenant/Kuhn-Munkres assignment returning col index per row."""
    n = int(cost.shape[0])
    m = int(cost.shape[1])
    if n == 0 or m == 0:
        return np.empty(0, dtype=np.int32)
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int32)
    way = np.zeros(m + 1, dtype=np.int32)
    inf = 1e18

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        row_i = cost[i - 1]
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = inf
            j1 = 0
            u_i0 = u[i0]
            c_row = cost[i0 - 1] if i0 > 0 else row_i
            for j in range(1, m + 1):
                if not used[j]:
                    cur = float(c_row[j - 1]) - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = np.full(n, -1, dtype=np.int32)
    for j in range(1, m + 1):
        if p[j] > 0:
            ans[int(p[j]) - 1] = j - 1
    return ans


def _hungarian_max_bipartite(sim_matrix: np.ndarray, thresholds: np.ndarray) -> dict[int, int]:
    """Solve maximum-weight 1:1 matching with per-row threshold floor using dummy unmatched columns."""
    num_rows, num_cols = int(sim_matrix.shape[0]), int(sim_matrix.shape[1])
    if num_rows == 0 or num_cols == 0:
        return {}
    total_cols = num_cols + num_rows
    cost = np.full((num_rows, total_cols), 1e6, dtype=np.float64)
    for r in range(num_rows):
        cost[r, num_cols + r] = 0.0
        th = float(thresholds[r])
        for c in range(num_cols):
            val = float(sim_matrix[r, c])
            if math.isfinite(val) and val >= th:
                cost[r, c] = -(val - th) - 1e-6
    assign = _hungarian_min_cost(cost)
    matches: dict[int, int] = {}
    for r in range(num_rows):
        col = int(assign[r])
        if 0 <= col < num_cols and float(sim_matrix[r, col]) >= float(thresholds[r]):
            matches[r] = col
    return matches


def _upper_center_portrait_crop(img_hwc: np.ndarray) -> np.ndarray:
    h, w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    side = max(16, min(h, w, int(round(min(float(w), 0.75 * float(h))))))
    y0 = max(0, min(h - side, int(round(0.04 * float(h)))))
    x0 = max(0, min(w - side, (w - side) // 2))
    return np.ascontiguousarray(img_hwc[y0 : y0 + side, x0 : x0 + side, :], dtype=np.float32)


def _resize_rgb_hwc(img_hwc: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    if h == int(target_h) and w == int(target_w):
        return np.ascontiguousarray(img_hwc[..., :3], dtype=np.float32)
    try:
        import torch  # noqa: PLC0415
        import torch.nn.functional as f_nn  # noqa: PLC0415

        t = torch.from_numpy(np.ascontiguousarray(img_hwc[..., :3], dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
        res = f_nn.interpolate(t, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
        return np.ascontiguousarray(res.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy(), dtype=np.float32)
    except Exception:  # noqa: BLE001
        ys = np.linspace(0.0, max(0, h - 1), int(target_h), dtype=np.float32)
        xs = np.linspace(0.0, max(0, w - 1), int(target_w), dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, h - 1)
        x1 = np.minimum(x0 + 1, w - 1)
        wy = (ys - y0)[:, None, None]
        wx = (xs - x0)[None, :, None]
        rgb = np.ascontiguousarray(img_hwc[..., :3], dtype=np.float32)
        top = (1.0 - wx) * rgb[y0[:, None], x0[None, :]] + wx * rgb[y0[:, None], x1[None, :]]
        bot = (1.0 - wx) * rgb[y1[:, None], x0[None, :]] + wx * rgb[y1[:, None], x1[None, :]]
        return np.ascontiguousarray(np.clip((1.0 - wy) * top + wy * bot, 0.0, 1.0), dtype=np.float32)


def _try_detect_all_ref_faces(ref_arr: np.ndarray, detector_name: str | None = None):
    fd_mod = None
    if __package__:
        try:
            fd_mod = __import__(f"{__package__}.qf_face_detect", fromlist=["qf_face_detect"])
        except Exception:  # noqa: BLE001
            fd_mod = None
    if fd_mod is None:
        try:
            import qf_face_detect as fd_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            fd_mod = None
    if fd_mod is None:
        return None
    fn_all = getattr(fd_mod, "try_detect_all_face_crops", None)
    if callable(fn_all):
        try:
            res = fn_all(ref_arr, detector_name=detector_name)
            if res is not None:
                return res
        except Exception:  # noqa: BLE001
            pass
    fn_single = getattr(fd_mod, "try_detect_single_face_crops", None)
    if callable(fn_single):
        try:
            res_s = fn_single(ref_arr, detector_name=detector_name)
            if res_s is not None:
                return [
                    ([{"crop": c, "box": None, "kpts": None, "confidence": 1.0}] if c is not None else [])
                    for c in res_s
                ]
        except Exception:  # noqa: BLE001
            pass
    return None


def extract_reference_candidates(
    ref_arr: np.ndarray | None,
    *,
    canvas_h: int,
    canvas_w: int,
    detector_name: str | None = None,
    detect_fn=None,
) -> list[dict]:
    """Extract all non-transparent face candidates from ref_images [R, H, W, C] with 256-D OKLab torso."""
    if ref_arr is None:
        return []
    pol = _id_policy()
    arr = np.asarray(ref_arr, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[0]) < 1:
        return []
    r_cnt, h_r, w_r, ch = (int(d) for d in arr.shape)
    detected = (
        detect_fn(arr, detector_name=detector_name)
        if callable(detect_fn)
        else _try_detect_all_ref_faces(arr, detector_name=detector_name)
    )

    candidates: list[dict] = []
    for ridx in range(r_cnt):
        frame = arr[ridx]
        alpha_mask = (frame[..., 3] > pol.alpha_min) if ch >= 4 else None
        if alpha_mask is not None and float(np.mean(alpha_mask)) < pol.alpha_min_frac:
            continue

        det_list = detected[ridx] if (isinstance(detected, (list, tuple)) and ridx < len(detected)) else None
        if isinstance(det_list, list) and len(det_list) > 0:
            # Character turnaround sheets place one large close-up beside tiny full-body views;
            # keep only primary faces (>= 35% of largest face area) while preserving multi-person group portraits.
            valid_items: list[tuple[float, dict]] = []
            for item in det_list:
                raw_crop = np.ascontiguousarray(item["crop"], dtype=np.float32)
                if raw_crop.ndim != 3 or raw_crop.shape[0] < 4 or raw_crop.shape[1] < 4:
                    continue
                box = item.get("box")
                area = (
                    max(1.0, (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1])))
                    if box is not None
                    else float(raw_crop.shape[0] * raw_crop.shape[1])
                )
                valid_items.append((area, item))
            if len(valid_items) >= 2:
                max_area = max(a for a, _ in valid_items)
                area_floor = pol.turnaround_subview_area_ratio * max_area
                valid_items = [(a, it) for a, it in valid_items if a >= area_floor]
            for area, item in valid_items:
                raw_crop = np.ascontiguousarray(item["crop"], dtype=np.float32)
                box = item.get("box")
                kpts = item.get("kpts")
                torso = extract_torso_oklab_256d(
                    frame[..., :3], bbox_xyxy=box, alpha_mask=alpha_mask
                )
                if torso is None and alpha_mask is not None:
                    continue
                crop_rgb = np.ascontiguousarray(raw_crop[..., :3], dtype=np.float32)
                resized = _resize_rgb_hwc(crop_rgb, canvas_h, canvas_w)
                cx = 0.5 * (float(box[0]) + float(box[2])) if box is not None else 0.5 * w_r
                candidates.append({
                    "ref_idx": ridx,
                    "box": tuple(float(v) for v in box) if box is not None else None,
                    "kpts": np.ascontiguousarray(kpts, dtype=np.float32) if kpts is not None else None,
                    "cx": cx,
                    "area": area,
                    "img_rgb": np.ascontiguousarray(frame[..., :3], dtype=np.float32),
                    "crop": resized,
                    "torso_sig": torso,
                    "arc_emb": None,
                })
        elif detected is None:
            # No cached detector available: fall back to upper-center portrait crop once per ref image.
            raw_crop = _upper_center_portrait_crop(frame)
            crop_rgb = np.ascontiguousarray(raw_crop[..., :3], dtype=np.float32)
            crop_alpha = (raw_crop[..., 3] > pol.alpha_min) if int(raw_crop.shape[-1]) >= 4 else None
            torso = extract_torso_oklab_256d(crop_rgb, bbox_xyxy=None, alpha_mask=crop_alpha)
            if torso is None:
                continue
            candidates.append({
                "ref_idx": ridx,
                "box": (0.0, 0.0, float(w_r), float(h_r)),
                "kpts": None,
                "cx": 0.5 * float(w_r),
                "area": float(raw_crop.shape[0] * raw_crop.shape[1]),
                "img_rgb": crop_rgb,
                "crop": _resize_rgb_hwc(crop_rgb, canvas_h, canvas_w),
                "torso_sig": torso,
                "arc_emb": None,
            })
    return candidates


def cluster_prototype_banks(candidates: list[dict]) -> list[dict]:
    """Cluster reference candidates across distinct images (`cos >= 0.55`); forbid same-image non-overlapping merge."""
    pol = _id_policy()
    banks: list[dict] = []
    for cand in candidates:
        placed = False
        c_arc = cand.get("arc_emb")
        cb_area = cand.get("area")
        if cb_area is None and cand.get("box") is not None:
            bx0, by0, bx1, by1 = (float(v) for v in cand["box"][:4])
            cb_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        c_area = float(cb_area or 0.0)
        if c_arc is not None:
            best_bank = None
            best_sim = -1.0
            for bank in banks:
                # CRITICAL anti-collapse guard: never merge two non-overlapping faces from the same image!
                same_img_conflict = False
                for member in bank["members"]:
                    if member["ref_idx"] == cand["ref_idx"]:
                        mb = member.get("box")
                        cb = cand.get("box")
                        if mb is None or cb is None or _box_iou_xyxy(mb, cb) < pol.same_img_iou_merge:
                            same_img_conflict = True
                            break
                if same_img_conflict:
                    continue
                sims = [float(np.dot(c_arc, m["arc_emb"])) for m in bank["members"] if m.get("arc_emb") is not None]
                if sims:
                    mx = max(sims)
                    if mx >= pol.proto_cos_thresh and mx > best_sim:
                        best_sim = mx
                        best_bank = bank
            if best_bank is not None:
                best_bank["members"].append(cand)
                best_bank["arc_embs"].append(c_arc)
                if cand.get("torso_sig") is not None:
                    best_bank["torso_sigs"].append(cand["torso_sig"])
                if c_area > best_bank["rep_area"]:
                    best_bank["rep_area"] = c_area
                    best_bank["rep_crop"] = cand["crop"]
                placed = True
        if not placed:
            banks.append({
                "bank_id": len(banks),
                "members": [cand],
                "arc_embs": [c_arc] if c_arc is not None else [],
                "torso_sigs": [cand["torso_sig"]] if cand.get("torso_sig") is not None else [],
                "rep_crop": cand["crop"],
                "rep_area": c_area,
                "ref_idx": cand["ref_idx"],
                "cx": cand["cx"],
            })
    return banks


def _resolve_match_mode(face_id_model: str, ref_match_mode: str = "auto") -> str:
    if face_id_model in ("off", "left_to_right", "by_track_order"):
        return face_id_model
    if ref_match_mode in ("left_to_right", "by_track_order"):
        return ref_match_mode
    env_mode = os.environ.get(FACE_ID_ENV_MATCH_MODE, "auto").strip().lower()
    if env_mode in ("left_to_right", "by_track_order"):
        return env_mode
    return "auto"


def _extract_track_frame_crop(frame_rgb: np.ndarray, box_4: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    h, w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
    bx, by, bw, bh = (float(v) for v in box_4)
    x0 = max(0, int(math.floor(bx)))
    y0 = max(0, int(math.floor(by)))
    x1 = min(w, int(math.ceil(bx + bw)))
    y1 = min(h, int(math.ceil(by + bh)))
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        x0, y0, x1, y1 = 0, 0, w, h
    return np.ascontiguousarray(frame_rgb[y0:y1, x0:x1, :3], dtype=np.float32), (float(x0), float(y0), float(x1), float(y1))


def match_tracks_to_references(
    *,
    tracks: list[dict],
    ref_arr: np.ndarray | None,
    face_id_model: str = "auto",
    ref_match_mode: str = "auto",
    identity_anchor: bool = True,
    canvas_h: int = 512,
    canvas_w: int = 512,
    detector_name: str | None = None,
    upstream_single_ref_only: bool = False,
    folder_paths_mod=None,
    search_roots=None,
    detect_fn=None,
    arcface_fn=None,
) -> dict:
    """Run the 5-layer multi-character 1:1 matching pipeline across all tracks in the video.

    Each item in `tracks` must carry:
      `key`: (seg_idx, t_idx)
      `seg_src`: float32 [seg_len, H, W, 3]
      `crop_boxes`: float32 [seg_len, 4]
      `region_rects_norm`: float32 [seg_len, 4]
      `frame_weights`: float32 [seg_len]
      `face_px`: float32 [seg_len]
      `sharpness`: float32 [seg_len]
      `kpts_norm`: optional float32 [seg_len, 10]
      `t_star`: int
    """
    pol = _id_policy()
    out_matches = {
        tr["key"]: {
            "anchor_crop": None,
            "bank_id": None,
            "matched_external": False,
            "single_ref_reuse": False,
            "match_mode": "none",
        }
        for tr in tracks
    }
    stats = {
        "arcface_loads": 0,
        "used_arcface": False,
        "num_banks": 0,
        "num_tracks": len(tracks),
        "degraded_to_torso": False,
    }
    if not identity_anchor or not tracks:
        return {"matches": out_matches, "stats": stats}

    eff_mode = _resolve_match_mode(face_id_model, ref_match_mode=ref_match_mode)
    if eff_mode == "off":
        return {"matches": out_matches, "stats": stats}

    # Extract reference candidates (0 disk I/O unless cached detector or fallback portrait crop)
    ext_cands = extract_reference_candidates(
        ref_arr,
        canvas_h=canvas_h,
        canvas_w=canvas_w,
        detector_name=detector_name,
        detect_fn=detect_fn,
    )

    # Single-ref single-track 0 ms reuse bypass (skips w600k_mbf.onnx loading completely!)
    if len(ext_cands) == 1 and len(tracks) == 1 and eff_mode == "auto":
        key = tracks[0]["key"]
        out_matches[key] = {
            "anchor_crop": ext_cands[0]["crop"],
            "bank_id": 0,
            "matched_external": True,
            "single_ref_reuse": bool(upstream_single_ref_only),
            "match_mode": "single_ref_reuse",
        }
        stats["num_banks"] = 1
        return {"matches": out_matches, "stats": stats}

    # Deterministic order modes ("left_to_right" / "by_track_order") — 0 ms FaceID
    if ext_cands and eff_mode in ("left_to_right", "by_track_order"):
        banks = cluster_prototype_banks(ext_cands)
        stats["num_banks"] = len(banks)
        if eff_mode == "left_to_right":
            sorted_banks = sorted(banks, key=lambda b: (b["ref_idx"], b["cx"]))
            by_seg: dict[int, list[dict]] = {}
            for tr in tracks:
                by_seg.setdefault(int(tr["key"][0]), []).append(tr)
            for seg_tracks in by_seg.values():
                def _first_cx(tr_item: dict) -> float:
                    fw = tr_item["frame_weights"]
                    vis_idx = np.nonzero(fw > 1e-4)[0]
                    f0 = int(vis_idx[0]) if vis_idx.size > 0 else 0
                    bx, _by, bw, _bh = tr_item["crop_boxes"][f0]
                    rx, _ry, rw, _rh = tr_item["region_rects_norm"][f0]
                    return float(bx + (rx + 0.5 * rw) * bw)

                ordered_tr = sorted(seg_tracks, key=_first_cx)
                for tr, bank in zip(ordered_tr, sorted_banks):
                    out_matches[tr["key"]] = {
                        "anchor_crop": bank["rep_crop"],
                        "bank_id": int(bank["bank_id"]),
                        "matched_external": True,
                        "single_ref_reuse": False,
                        "match_mode": "left_to_right",
                    }
        else:
            by_seg_ord: dict[int, list[dict]] = {}
            for tr in tracks:
                by_seg_ord.setdefault(int(tr["key"][0]), []).append(tr)
            for seg_tracks in by_seg_ord.values():
                for tr, bank in zip(seg_tracks, banks):
                    out_matches[tr["key"]] = {
                        "anchor_crop": bank["rep_crop"],
                        "bank_id": int(bank["bank_id"]),
                        "matched_external": True,
                        "single_ref_reuse": False,
                        "match_mode": "by_track_order",
                    }
        return {"matches": out_matches, "stats": stats}

    # Prepare Top-K sharpest/frontal frames + 256-D torso per track
    track_feats: list[dict] = []
    for tr in tracks:
        seg_src = tr["seg_src"]
        boxes = tr["crop_boxes"]
        rects = tr["region_rects_norm"]
        fw = tr["frame_weights"]
        face_px_arr = tr["face_px"]
        kpts_norm = tr.get("kpts_norm")
        seg_len = int(seg_src.shape[0])

        active_frames = np.nonzero(fw > 1e-4)[0].tolist()
        if not active_frames:
            active_frames = list(range(seg_len))

        scored_frames = []
        for fidx in active_frames:
            crop_img, crop_box = _extract_track_frame_crop(seg_src[fidx], boxes[fidx])
            rx, ry, rw, rh = (float(v) for v in rects[fidx])
            bx0, by0, bx1, by1 = crop_box
            cw = max(1.0, bx1 - bx0)
            ch = max(1.0, by1 - by0)
            face_box = (bx0 + rx * cw, by0 + ry * ch, bx0 + (rx + rw) * cw, by0 + (ry + rh) * ch)
            f_kpts_px = None
            if kpts_norm is not None and fidx < len(kpts_norm):
                kn = kpts_norm[fidx]
                if np.all(np.isfinite(kn)):
                    f_kpts_px = np.empty(10, dtype=np.float32)
                    f_kpts_px[0::2] = bx0 + kn[0::2] * cw
                    f_kpts_px[1::2] = by0 + kn[1::2] * ch
            q = _laplacian_var(crop_img) * _frontal_score(f_kpts_px) * math.sqrt(max(1.0, float(face_px_arr[fidx]) ** 2))
            scored_frames.append((q, fidx, crop_box, face_box, f_kpts_px))

        scored_frames.sort(key=lambda item: item[0], reverse=True)
        top_frames = scored_frames[: pol.top_k_frames]

        best_q, best_f, best_crop_box, best_face_box, _best_kpts = top_frames[0]
        b_rx, b_ry, b_rw, b_rh = (float(v) for v in rects[best_f])
        if b_rw >= 0.95 and b_rh >= 0.95:
            best_crop_sub = _extract_track_frame_crop(seg_src[best_f], boxes[best_f])[0]
            ch_b, cw_b = int(best_crop_sub.shape[0]), int(best_crop_sub.shape[1])
            inner_head_box = (0.20 * cw_b, 0.25 * ch_b, 0.80 * cw_b, 0.72 * ch_b)
            torso = extract_torso_oklab_256d(best_crop_sub, bbox_xyxy=inner_head_box)
        else:
            torso = extract_torso_oklab_256d(seg_src[best_f], bbox_xyxy=best_face_box)
        active_px = face_px_arr[fw > 1e-4] if np.any(fw > 1e-4) else face_px_arr
        rep_px = float(np.median(active_px)) if active_px.size > 0 else float(face_px_arr[tr["t_star"]])

        best_crop_raw = _extract_track_frame_crop(seg_src[tr["t_star"]], boxes[tr["t_star"]])[0]
        best_crop_res = _resize_rgb_hwc(best_crop_raw, canvas_h, canvas_w)

        track_feats.append({
            "tr": tr,
            "top_frames": top_frames,
            "torso_sig": torso,
            "arc_emb": None,
            "rep_px": rep_px,
            "best_crop": best_crop_res,
            "t_star_px": float(face_px_arr[tr["t_star"]]),
            "t_star_sharp": float(tr["sharpness"][tr["t_star"]]),
        })

    # Determine if FaceID ONNX model should run (when external refs exist or cross-shot tracks exist)
    need_arcface = bool(ext_cands or len(tracks) >= 2)
    model_path = None
    if need_arcface:
        if callable(arcface_fn) and face_id_model == "auto":
            model_path = "<custom_arcface_fn>"
        else:
            model_path = resolve_face_id_model_path(
                face_id_model, folder_paths_mod=folder_paths_mod, search_roots=search_roots
            )
            if model_path is None:
                stats["degraded_to_torso"] = True
                _log.info(
                    "QuantFuncFaceID: '%s' not installed under ComfyUI/models/insightface/ or "
                    "ComfyUI/models/facedetection/; falling back gracefully to 256-D OKLab Torso + Hungarian.",
                    DEFAULT_FACE_ID_MODEL,
                )

    if model_path is not None:
        patches_112: list[np.ndarray] = []
        for cand in ext_cands:
            patches_112.append(_align_face_112(cand["img_rgb"], cand.get("kpts"), cand.get("box")))
        track_slices: list[tuple[int, int, list[float]]] = []
        for tf in track_feats:
            s_idx = len(patches_112)
            weights_q: list[float] = []
            for q, fidx, _cbox, fbox, fkpts in tf["top_frames"]:
                patches_112.append(_align_face_112(tf["tr"]["seg_src"][fidx], fkpts, fbox))
                weights_q.append(max(1e-6, float(q)))
            track_slices.append((s_idx, len(patches_112), weights_q))

        if patches_112:
            stats["arcface_loads"] = 1
            embs = (
                arcface_fn(model_path, patches_112)
                if callable(arcface_fn)
                else _extract_arcface_embeddings(model_path, patches_112)
            )
            embs = np.asarray(embs, dtype=np.float32)
            if embs.ndim != 2 or embs.shape[0] != len(patches_112) or embs.shape[1] != pol.arcface_dim:
                raise ValueError(f"QuantFuncFaceID: invalid embedding matrix shape {embs.shape}")
            if not np.all(np.isfinite(embs)):
                raise ValueError("QuantFuncFaceID: FaceID extractor returned non-finite embeddings")
            stats["used_arcface"] = True
            for i, cand in enumerate(ext_cands):
                cand["arc_emb"] = embs[i]
            for tf, (s_idx, e_idx, w_q) in zip(track_feats, track_slices):
                w_arr = np.asarray(w_q, dtype=np.float32).reshape(-1, 1)
                agg = np.sum(embs[s_idx:e_idx] * w_arr, axis=0)
                nrm = float(np.linalg.norm(agg))
                if nrm > 1e-8 and np.all(np.isfinite(agg)):
                    tf["arc_emb"] = (agg / nrm).astype(np.float32, copy=False)

    # Match against external Prototype Banks first (per-shot Hungarian 1:1 + 0.06 ambiguity guard)
    if ext_cands:
        banks = cluster_prototype_banks(ext_cands)
        stats["num_banks"] = len(banks)
        p_cnt = len(banks)
        by_seg_tf: dict[int, list[dict]] = {}
        for tf in track_feats:
            by_seg_tf.setdefault(int(tf["tr"]["key"][0]), []).append(tf)

        for seg_tf_list in by_seg_tf.values():
            k_cnt = len(seg_tf_list)
            sim_mat = np.full((k_cnt, p_cnt), -1.0, dtype=np.float64)
            thresh_arr = np.zeros(k_cnt, dtype=np.float64)

            for k_idx, tf in enumerate(seg_tf_list):
                px = tf["rep_px"]
                w_arc = 1.0 if px >= pol.arc_scale_hi_px else max(
                    pol.arc_weight_min,
                    min(1.0, pol.arc_weight_min + (1.0 - pol.arc_weight_min) * (px - pol.arc_scale_lo_px)
                        / (pol.arc_scale_hi_px - pol.arc_scale_lo_px)),
                )
                has_arc_k = tf["arc_emb"] is not None
                has_any_arc = False
                for p_idx, bank in enumerate(banks):
                    cos_arc = None
                    if has_arc_k and bank["arc_embs"]:
                        cos_arc = max(float(np.dot(tf["arc_emb"], emb_p)) for emb_p in bank["arc_embs"])
                    cos_torso = None
                    if tf["torso_sig"] is not None and bank["torso_sigs"]:
                        cos_torso = max(float(np.dot(tf["torso_sig"], ts_p)) for ts_p in bank["torso_sigs"])

                    if cos_arc is not None and cos_torso is not None:
                        sim_mat[k_idx, p_idx] = w_arc * cos_arc + (1.0 - w_arc) * cos_torso
                        has_any_arc = True
                    elif cos_arc is not None:
                        sim_mat[k_idx, p_idx] = cos_arc
                        has_any_arc = True
                    elif cos_torso is not None:
                        sim_mat[k_idx, p_idx] = cos_torso

                if has_any_arc:
                    thresh_arr[k_idx] = pol.tau_arc_small if px < pol.arc_scale_hi_px else pol.tau_arc_std
                else:
                    thresh_arr[k_idx] = pol.tau_torso_only

            assigned = _hungarian_max_bipartite(sim_mat, thresh_arr)
            for k_idx, p_idx in assigned.items():
                best_s = float(sim_mat[k_idx, p_idx])
                others = [float(sim_mat[k_idx, j]) for j in range(p_cnt) if j != p_idx]
                second_s = max(others) if others else -1.0
                if p_cnt >= 2 and (best_s - second_s) < pol.ambiguity_margin:
                    continue
                key = seg_tf_list[k_idx]["tr"]["key"]
                out_matches[key] = {
                    "anchor_crop": banks[p_idx]["rep_crop"],
                    "bank_id": int(banks[p_idx]["bank_id"]),
                    "matched_external": True,
                    "single_ref_reuse": False,
                    "match_mode": "hungarian_5layer",
                }
        return {"matches": out_matches, "stats": stats}

    # Zero external refs: cross-shot & intra-track self-anchor fallback (only for >= 64px crisp close-ups)
    self_pool = [
        tf
        for tf in track_feats
        if tf["t_star_px"] >= pol.self_anchor_closeup_px
        and tf["t_star_sharp"] >= pol.self_anchor_min_sharp
        and (tf["arc_emb"] is not None or tf["torso_sig"] is not None)
    ]

    for tf in track_feats:
        key = tf["tr"]["key"]
        seg_len = int(tf["tr"]["seg_src"].shape[0])
        if self_pool:
            eligible = [
                cand
                for cand in self_pool
                if cand["tr"]["key"] != key
                and cand["t_star_px"] >= pol.self_anchor_scale_gain * tf["rep_px"]
            ]
            if eligible:
                scored = []
                for cand in eligible:
                    if tf["arc_emb"] is not None and cand["arc_emb"] is not None:
                        sim = float(np.dot(tf["arc_emb"], cand["arc_emb"]))
                        th = pol.tau_self_arc
                    elif tf["torso_sig"] is not None and cand["torso_sig"] is not None:
                        sim = float(np.dot(tf["torso_sig"], cand["torso_sig"]))
                        th = pol.tau_self_torso
                    else:
                        continue
                    if math.isfinite(sim):
                        scored.append((sim, th, cand))
                if scored:
                    scored.sort(key=lambda item: item[0], reverse=True)
                    best_s, best_th, best_cand = scored[0]
                    second_s = scored[1][0] if len(scored) > 1 else -1.0
                    if best_s >= best_th and (len(scored) == 1 or (best_s - second_s) >= pol.ambiguity_margin):
                        out_matches[key] = {
                            "anchor_crop": best_cand["best_crop"],
                            "bank_id": None,
                            "matched_external": False,
                            "single_ref_reuse": False,
                            "match_mode": "self_anchor_cross_shot",
                        }
                        continue

        # Intra-track walk-in anchor (strictly >= 64px so blurred <64px tracks never self-anchor)
        if seg_len >= 2 and tf["t_star_px"] >= pol.self_anchor_min_px and tf["t_star_sharp"] >= pol.self_anchor_min_sharp:
            fw = tf["tr"]["frame_weights"]
            active_px = tf["tr"]["face_px"][fw > 0.5]
            if active_px.size == 0:
                active_px = tf["tr"]["face_px"]
            p25_px = float(np.percentile(active_px, 25))
            if tf["t_star_px"] >= pol.self_anchor_scale_gain * p25_px:
                out_matches[key] = {
                    "anchor_crop": tf["best_crop"],
                    "bank_id": None,
                    "matched_external": False,
                    "single_ref_reuse": False,
                    "match_mode": "self_anchor_intra_track",
                }

    return {"matches": out_matches, "stats": stats}
