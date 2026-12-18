"""QuantFunc Region Refine node (`QuantFuncRegionRefine`) and `ModelRefineAdapter` registry.

Model-agnostic standalone region refinement node that consumes `QF_REGION_TRACK`
(single-shot v1 or multi-shot v2) produced by `QuantFuncFaceDetect` and refines
detected regions using the workflow's already-loaded video or image `MODEL`, `VAE`,
and `CONDITIONING` (zero Text Encoder re-run, zero detector coupling).

Design invariants:
  - Standalone zero-switch execution: empty tracks (`num_tracks == 0`) return `(images,)`
    zero-copy in < 0.1 ms with RGBA alpha preserved losslessly; `region_track=None` or
    unsupported `schema_version` fails closed with `ValueError`.
  - Four consistency pillars:
      (a) Per-shot v1/v2 track isolation with boundary `seam_fade_head/tail = 0` guards;
      (b) Scale + local Laplacian sharpness C1 adaptive denoise ramp with chunk-max guard
          and `de_shine` decoupling;
      (c) Pre-copy guarded `ref_images` + 5-layer identity matching (`qf_face_id` 256-D
          OKLab Torso + ArcFace, anti-swap ambiguity margin, 4D/5D latent rank normalization,
          per-track `_reset_inner_cond_state()` isolation, safe FL2VA/image skip);
      (d) Model-agnostic `temporal_chunk_spec` (H3 17k+5 / Wan 4k+1 / LTX 8k+1) + 6 GB
          low-VRAM budget clamp + `NestedTensor` dual-stream per-frame deterministic noise +
          tail-chunk replicate padding + raised-cosine overlap blend + 5-frame lighting lock.
  - `_temporary_dense_model(model)` isolates all 9 acceleration/caching/cond-select states
    and unconditionally restores them in `finally:`.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import ctypes
import importlib.util
import inspect
import json
import logging
import math
import os
import sys
import threading
import weakref
from typing import NamedTuple

import numpy as np

_log = logging.getLogger(__name__)

MASK_MODES = ("face_ellipse", "face_rect", "full_crop", "anatomical_5pt")
REFINE_MODES = ("auto", "refine", "redraw")
_FACE_ID_CONTROL_OPTIONS = ("auto", "left_to_right", "by_track_order", "off")
_ENHANCE_REQUIRED_SYMBOLS = (
    "qf_enhance_plan_regions",
    "qf_enhance_crop_regions",
    "qf_enhance_stitch_regions",
    "qf_enhance_progressive_step",
)
_FLOW_LOCK_REQUIRED_SYMBOL = "qf_enhance_flow_lock"
_MISSING = object()
_DEFAULT_VLM_POS_TEXT = "close-up natural portrait"
_REF_TOKS = ("ref2va", "ref2av", "transformer_ref", "ref2v_")
_FL_TOKS = ("fl2va", "fl2av", "fl2v_")
_LORA_META_FIELDS = (
    "source_file",
    "ss_h3_training_mode",
    "ss_sd_model_name",
    "base_model",
    "qf_lora_trunk",
    "trunk",
)


class _RefineV2Policy(NamedTuple):
    min_engine_version: tuple
    refine_sigma_lo: float
    refine_sigma_hi: float
    redraw_denoise_floor: float
    redraw_steps_floor: int
    small_face_px: float
    redraw_canvas_min: int
    small_face_crop_factor: float
    default_crop_factor: float
    self_anchor_min_face_px: float
    zoom_alpha_range_thresh: float
    zoom_alpha_percentile: float
    zoom_p85_diff_min: float
    zoom_min_active_frames: int
    zoom_min_side_active: int
    flow_lock_min_frames: int
    flow_lock_jitter_px: float
    flow_lock_blend: float
    flow_lock_fb_px: float
    flow_lock_color_reject: float
    flow_lock_pyr_levels: int
    flow_lock_lk_radius: int
    flow_lock_lk_iters: int
    cfg_short_seq_tokens: int
    cancel_drain_timeout_s: float
    stitch_core_protect_ratio: float
    crop_flag_hq_resample: int
    stitch_flag_hq_resample: int
    stitch_flag_oklab_color: int
    stitch_flag_canvas_feather_core: int
    stitch_flag_anatomical_5pt: int
    flow_lock_flag_force_host: int
    flow_lock_flag_fb_consistency: int
    flow_lock_flag_src_is_host: int
    flow_lock_flag_refined_is_host: int
    flow_lock_flag_out_is_host: int
    flow_lock_flag_weights_is_host: int
    flow_eff_shift_cap: float
    crop_flag_src_is_dev: int
    crop_flag_out_is_dev: int
    crop_flag_force_host: int
    stitch_flag_base_is_dev: int
    stitch_flag_refined_is_dev: int
    stitch_flag_out_is_dev: int
    stitch_flag_force_host: int
    dev_stage_headroom_bytes: int


def _refine_v2_policy():
    """Return immutable v0.0.28 region-refinement policy constants (avoids bare module constants)."""
    qfc, _, _ = _import_qf_modules()
    if qfc is None:
        qfc = _import_qf_capi_fallback()
    if qfc is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi")
    return _RefineV2Policy(
        min_engine_version=(0, 0, 28),
        refine_sigma_lo=0.05,
        refine_sigma_hi=0.45,
        redraw_denoise_floor=0.58,
        redraw_steps_floor=4,
        small_face_px=48.0,
        redraw_canvas_min=512,
        small_face_crop_factor=1.65,
        default_crop_factor=2.0,
        self_anchor_min_face_px=64.0,
        zoom_alpha_range_thresh=0.35,
        zoom_alpha_percentile=85.0,
        zoom_p85_diff_min=0.20,
        zoom_min_active_frames=12,
        zoom_min_side_active=5,
        flow_lock_min_frames=4,
        flow_lock_jitter_px=3.5,
        flow_lock_blend=0.35,
        flow_lock_fb_px=1.5,
        flow_lock_color_reject=0.12,
        flow_lock_pyr_levels=4,
        flow_lock_lk_radius=3,
        flow_lock_lk_iters=5,
        cfg_short_seq_tokens=4096,
        cancel_drain_timeout_s=0.45,
        stitch_core_protect_ratio=0.55,
        crop_flag_hq_resample=(1 << 0),
        stitch_flag_hq_resample=(1 << 3),
        stitch_flag_oklab_color=(1 << 4),
        stitch_flag_canvas_feather_core=(1 << 5),
        stitch_flag_anatomical_5pt=(1 << 6),
        flow_lock_flag_force_host=int(qfc.QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST),
        flow_lock_flag_fb_consistency=int(qfc.QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY),
        flow_lock_flag_src_is_host=int(qfc.QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST),
        flow_lock_flag_refined_is_host=int(qfc.QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST),
        flow_lock_flag_out_is_host=int(qfc.QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST),
        flow_lock_flag_weights_is_host=int(qfc.QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST),
        flow_eff_shift_cap=2.5,
        crop_flag_src_is_dev=int(qfc.QF_ENHANCE_CROP_FLAG_SRC_IS_DEV),
        crop_flag_out_is_dev=int(qfc.QF_ENHANCE_CROP_FLAG_OUT_IS_DEV),
        crop_flag_force_host=int(qfc.QF_ENHANCE_CROP_FLAG_FORCE_HOST),
        stitch_flag_base_is_dev=int(qfc.QF_ENHANCE_STITCH_FLAG_BASE_IS_DEV),
        stitch_flag_refined_is_dev=int(qfc.QF_ENHANCE_STITCH_FLAG_REFINED_IS_DEV),
        stitch_flag_out_is_dev=int(qfc.QF_ENHANCE_STITCH_FLAG_OUT_IS_DEV),
        stitch_flag_force_host=int(qfc.QF_ENHANCE_STITCH_FLAG_FORCE_HOST),
        dev_stage_headroom_bytes=512 * 1024 * 1024,
    )

# -- Consistency & security policy constants (synchronized with tests/no_hardcoded_values_test.py::ALLOWED) --
ADAPTIVE_SMALL_FACE_PX = 96.0
ADAPTIVE_SHARP_FACE_PX = 148.0
ADAPTIVE_MAX_FRAME_RATIO = 0.30
ADAPTIVE_SHARP_BLUR = 0.04
ADAPTIVE_SHARP_CRISP = 0.16
ADAPTIVE_RESCUE_BLUR_LO = 0.025
ADAPTIVE_RESCUE_BLUR_HI = 0.060
ADAPTIVE_RESCUE_MAX = 0.35
ADAPTIVE_SKIP_ALPHA = 0.08
ADAPTIVE_STITCH_RAMP_TOP = 0.25
DEFAULT_CHUNK_FRAMES = 260
MAX_CHUNK_FRAMES = 365
LOW_VRAM_CHUNK_FRAMES = 39
LOW_VRAM_THRESHOLD_BYTES = 7 * 1024**3
DEFAULT_OVERLAP_FRAMES = 9
MIN_OVERLAP_FRAMES = 5
ANCHOR_MIN_FACE_PX = 112.0
ANCHOR_MIN_SHARP = 0.05
ANCHOR_MIN_SCALE_GAIN = 1.30
ANCHOR_SELF_SIM_THRESH = 0.72
ANCHOR_EXT_SIM_THRESH = 0.55
ANCHOR_AMBIGUITY_MARGIN = 0.08
ANCHOR_DISTINCT_SIM_CAP = 0.85
COLOR_LOCK_SMOOTH_WINDOW = 5
REF_IMAGES_MAX_COUNT = 8
REF_IMAGES_MAX_DIM = 16384
REF_IMAGES_MAX_TOTAL_PIXELS = 64 * 1024 * 1024
REF_IMAGES_ALPHA_MIN = 0.1


# -- Native enhance C-API bridge (requires qf_capi / qf_engine exports) --


def _import_qf_capi_fallback():
    """Load sibling qf_capi module directly for constants/structs when mocked callers omit qfc."""
    mod = sys.modules.get("qf_capi")
    if mod is not None:
        return mod
    src_file = globals().get("__file__")
    if src_file:
        plugin_dir = os.path.dirname(os.path.abspath(src_file))
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
    try:
        import qf_capi as mod  # noqa: PLC0415

        return mod
    except Exception:  # noqa: BLE001
        return None


def _import_qf_modules():
    qfc = None
    qfe = None
    qf_sol = None
    if __package__:
        for name in ("qf_capi", "qf_engine", "qf_sol"):
            try:
                mod = __import__(f"{__package__}.{name}", fromlist=[name])
            except Exception:  # noqa: BLE001
                mod = None
            if name == "qf_capi":
                qfc = mod
            elif name == "qf_engine":
                qfe = mod
            else:
                qf_sol = mod
    src_file = globals().get("__file__")
    if src_file and (qfc is None or qfe is None or qf_sol is None):
        plugin_dir = os.path.dirname(os.path.abspath(src_file))
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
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
    if qf_sol is None:
        try:
            import qf_sol  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qf_sol = None
    return qfc, qfe, qf_sol


def _get_crop_stitch_structs():
    qfc, qfe, _ = _import_qf_modules()
    if qfc is None:
        qfc = _import_qf_capi_fallback()
    crop_cls = getattr(qfc, "QFEnhanceCropRegionsParams", None) or getattr(
        qfe, "QFEnhanceCropRegionsParams", None
    )
    stitch_cls = getattr(qfc, "QFEnhanceStitchRegionsParams", None) or getattr(
        qfe, "QFEnhanceStitchRegionsParams", None
    )
    if crop_cls is None or stitch_cls is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi QFEnhanceCropRegionsParams/StitchRegionsParams")
    return crop_cls, stitch_cls


def _get_flow_lock_struct():
    qfc, qfe, _ = _import_qf_modules()
    if qfc is None:
        qfc = _import_qf_capi_fallback()
    fl_cls = getattr(qfc, "QFEnhanceFlowLockParams", None) or getattr(qfe, "QFEnhanceFlowLockParams", None)
    if fl_cls is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi QFEnhanceFlowLockParams")
    return fl_cls


def _engine_supports_enhance_v2(lib=None):
    """Return True when loaded QuantFunc engine supports v0.0.28 enhance flags/options."""
    if lib is None:
        return False
    min_ver = _refine_v2_policy().min_engine_version
    _, qfe, _ = _import_qf_modules()
    if qfe is not None and callable(getattr(qfe, "engine_version_tuple", None)):
        ver = qfe.engine_version_tuple(lib)
        if ver is not None:
            return tuple(int(v) for v in ver[:3]) >= min_ver
    return callable(getattr(lib, _FLOW_LOCK_REQUIRED_SYMBOL, None))


def _has_native_flow_lock_api(lib=None):
    """Return True when the native engine supports #83 qf_enhance_flow_lock safely."""
    if not _engine_supports_enhance_v2(lib):
        return False
    _, qfe, _ = _import_qf_modules()
    if qfe is not None and callable(getattr(qfe, "has_native_flow_lock_api", None)):
        try:
            return bool(qfe.has_native_flow_lock_api(lib))
        except TypeError:
            pass
    return callable(getattr(lib, _FLOW_LOCK_REQUIRED_SYMBOL, None))


_NATIVE_ENHANCE_DEV_FLAGS_CACHE: dict[int, bool] = {}
_NATIVE_ENHANCE_DEV_FLAG_REFS: dict[int, object] = {}
_NATIVE_ENHANCE_DEV_FLAGS_LOCK = threading.Lock()


def _evict_dev_flags_cache_entry(lib_id, ref_obj):
    with _NATIVE_ENHANCE_DEV_FLAGS_LOCK:
        if _NATIVE_ENHANCE_DEV_FLAG_REFS.get(lib_id) is ref_obj:
            _NATIVE_ENHANCE_DEV_FLAG_REFS.pop(lib_id, None)
            _NATIVE_ENHANCE_DEV_FLAGS_CACHE.pop(lib_id, None)


def _cached_dev_flags_support(lib):
    if lib is None:
        return False
    with _NATIVE_ENHANCE_DEV_FLAGS_LOCK:
        return _NATIVE_ENHANCE_DEV_FLAGS_CACHE.get(id(lib))


def _record_dev_flags_support(lib, supported):
    if lib is None:
        return
    key = id(lib)
    val = bool(supported)
    with _NATIVE_ENHANCE_DEV_FLAGS_LOCK:
        _NATIVE_ENHANCE_DEV_FLAGS_CACHE[key] = val
        existing_ref = _NATIVE_ENHANCE_DEV_FLAG_REFS.get(key)
        if existing_ref is None or existing_ref() is not lib:
            try:
                _NATIVE_ENHANCE_DEV_FLAG_REFS[key] = weakref.ref(
                    lib, lambda ref_obj, k=key: _evict_dev_flags_cache_entry(k, ref_obj)
                )
            except TypeError:
                pass


def _is_dev_flag_unsupported(err_msg):
    msg = str(err_msg or "").lower()
    tokens = (
        "enh_cr_flg",
        "enh_st_flg",
        "enh_crop_flg",
        "enh_stch_flg",
        "enh_cr_jkey",
        "enh_st_jkey",
        "unknown flag",
        "invalid flag",
        "invalid crop flag",
        "invalid stitch flag",
        "v027 invalid stitch flags",
        "unknown key in crop options_json",
        "unknown key in stitch options_json",
        "invalidarg",
    )
    return any(tok in msg for tok in tokens)


def _resolve_enhance_gpu_env():
    raw = os.environ.get("QF_ENHANCE_GPU", "auto").strip().lower()
    if raw in ("0", "false", "off", "host"):
        return "host"
    if raw in ("1", "true", "on"):
        return "on"
    return "auto"


def _is_cuda_tensor(val):
    if val is None or isinstance(val, np.ndarray):
        return False
    dev = getattr(val, "device", None)
    return getattr(dev, "type", None) == "cuda"


def _tensor_cuda_device_id(val, default=0):
    dev = getattr(val, "device", None)
    idx = getattr(dev, "index", None) if getattr(dev, "type", None) == "cuda" else None
    return int(default) if idx is None else int(idx)


def _sync_cuda_stream_if_needed(*tensors):
    dev_ids = {_tensor_cuda_device_id(t) for t in tensors if _is_cuda_tensor(t)}
    if not dev_ids:
        return
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            for did in sorted(dev_ids):
                torch.cuda.current_stream(did).synchronize()
    except Exception:  # noqa: BLE001
        pass


def _ensure_cuda_f32_contiguous(val):
    import torch  # noqa: PLC0415

    t = val.detach() if hasattr(val, "detach") else val
    if getattr(t, "dtype", None) == torch.float32 and (not hasattr(t, "is_contiguous") or t.is_contiguous()):
        return t
    if getattr(t, "dtype", None) != torch.float32:
        t = t.to(dtype=torch.float32)
    return t.contiguous()


def _to_cpu_f32_contiguous(val):
    if isinstance(val, np.ndarray):
        return np.ascontiguousarray(val, dtype=np.float32)
    import torch  # noqa: PLC0415

    t = val.detach() if hasattr(val, "detach") else val
    arr = t.to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def _alloc_cuda_f32_like(ref_tensor, shape):
    import torch  # noqa: PLC0415

    shape_t = tuple(int(d) for d in shape)
    if hasattr(ref_tensor, "new_empty"):
        return ref_tensor.new_empty(shape_t, dtype=torch.float32)
    return torch.empty(shape_t, dtype=torch.float32, device=ref_tensor.device)


def _buf_ptr_and_bytes(buf):
    if isinstance(buf, np.ndarray):
        return int(buf.ctypes.data), int(buf.nbytes)
    return int(buf.data_ptr()), int(buf.numel()) * int(buf.element_size())


def _copy_buf(buf):
    return buf.clone() if hasattr(buf, "clone") else buf.copy()


def _write_inplace_from_host(dst_buf, host_np):
    if isinstance(dst_buf, np.ndarray):
        np.copyto(dst_buf, host_np)
        return
    import torch  # noqa: PLC0415

    host_c = np.ascontiguousarray(host_np, dtype=np.float32)
    if hasattr(dst_buf, "copy_"):
        src_t = torch.from_numpy(host_c).to(device=dst_buf.device, dtype=dst_buf.dtype)
        dst_buf.copy_(src_t)
    else:
        dst_buf[...] = host_c


def _all_finite_buf(buf):
    if isinstance(buf, np.ndarray):
        return bool(np.all(np.isfinite(buf)))
    if hasattr(buf, "isfinite"):
        return bool(buf.isfinite().all())
    import torch  # noqa: PLC0415

    if isinstance(buf, torch.Tensor):
        return bool(torch.all(torch.isfinite(buf)))
    return bool(np.all(np.isfinite(_to_cpu_f32_contiguous(buf))))


def _maybe_dump_pre_stitch_frame(assembled_crops, work_item):
    dump_dir = os.environ.get("QF_FACE_REFINE_DUMP_PRE_STITCH_DIR", "").strip()
    if not dump_dir or "\x00" in dump_dir or assembled_crops is None:
        return
    try:
        n_f = int(assembled_crops.shape[0])
        if n_f <= 0:
            return
        from PIL import Image  # noqa: PLC0415

        frame0 = (
            _to_cpu_f32_contiguous(assembled_crops[:1])[0]
            if not isinstance(assembled_crops, np.ndarray)
            else np.asarray(assembled_crops[0], dtype=np.float32)
        )
        u8 = np.clip(frame0[..., :3] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        os.makedirs(dump_dir, exist_ok=True)
        span_s, span_e = work_item.get("span", (0, n_f))
        seg_i = int(work_item.get("seg_idx", 0))
        trk_i = int(work_item.get("t_idx", work_item.get("order_key", (0, 0, 0))[1]))
        fname = f"seg{seg_i}_t{trk_i}_s{int(span_s)}_e{int(span_e)}_f0.png"
        Image.fromarray(u8).save(os.path.join(os.path.realpath(dump_dir), fname))
    except Exception as exc:  # noqa: BLE001
        _log.debug("QuantFuncRegionRefine: pre-stitch dump skipped (%s)", exc)


def _require_enhance_lib(lib=None):
    _, qfe, _ = _import_qf_modules()
    if lib is None:
        if qfe is not None and callable(getattr(qfe, "require_native_enhance_api", None)):
            return qfe.require_native_enhance_api()
        if qfe is not None and callable(getattr(qfe, "load_lib", None)):
            lib = qfe.load_lib()
        else:
            raise RuntimeError(
                "QuantFuncRegionRefine: QuantFunc engine library is unavailable; "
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
                "QuantFuncRegionRefine: loaded QuantFunc PC Engine does not expose the native "
                "enhancement API (qf_enhance_*); upgrade QuantFunc PC Engine "
                "(run 'python update.py --engine-only')."
            )
        return lib
    missing = [name for name in _ENHANCE_REQUIRED_SYMBOLS if not callable(getattr(lib, name, None))]
    if missing:
        raise RuntimeError(
            f"QuantFuncRegionRefine: loaded QuantFunc PC Engine is missing native enhancement "
            f"symbol(s) {', '.join(missing)}; upgrade QuantFunc PC Engine "
            f"(run 'python update.py --engine-only')."
        )
    return lib


def _last_err_text(lib):
    _, qfe, _ = _import_qf_modules()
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


# -- Real ComfyUI VAE compression probing (never calls non-existent/rounded APIs) --

def _pos_int(val):
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        return None
    return int(val)


def _safe_getattr(obj, attr, default=None):
    """Read an attribute safely without triggering noisy ModelConfig __getattr__ fallback warnings."""
    if obj is None:
        return default
    try:
        cls = object.__getattribute__(obj, "__class__")
        has_custom_getattr = any("__getattr__" in getattr(base, "__dict__", ()) for base in cls.__mro__)
    except Exception:  # noqa: BLE001
        has_custom_getattr = False
    if not has_custom_getattr:
        return getattr(obj, attr, default)
    try:
        inst_dict = object.__getattribute__(obj, "__dict__")
        if isinstance(inst_dict, dict) and attr in inst_dict:
            return inst_dict[attr]
    except Exception:  # noqa: BLE001
        pass
    for base in cls.__mro__:
        bd = getattr(base, "__dict__", None)
        if bd is not None and attr in bd:
            val = bd[attr]
            getter = getattr(val, "__get__", None)
            if callable(getter):
                try:
                    return getter(obj, cls)
                except Exception:  # noqa: BLE001
                    return default
            return val
    return default


def probe_vae_compression(vae, model=None):
    """Probe (r_t, r_s) strictly via documented ComfyUI VAE & latent_format attributes.

    Resolution order:
      1. `vae.downscale_index_formula` -> `(r_t, r_s, r_s)` (floored by `latent_format.spacial_downscale_ratio` when present)
      2. `vae.spacial_compression_encode()` (ComfyUI's real spelling) -> `vae.downscale_ratio`
         -> `latent_format.spacial_downscale_ratio` (checking `model.model.latent_format` and
         `model.model.model_config.latent_format`) -> 8, taking `max(r_s, lf_rs)` so 16x/32x
         models never silently drop to 8x when paired with a fallback VAE wrapper
      3. `vae.latent_dim` (<= 2 -> r_t = 1; == 3 -> `latent_format.temporal_downscale_ratio` -> 4)
    Never accesses `vae.spatial_downscale_ratio` or `vae.temporal_compression_decode()`.
    """
    inner = _safe_getattr(model, "model", model) if model is not None else None
    latent_format = _safe_getattr(inner, "latent_format", None) if inner is not None else None
    if latent_format is None and inner is not None:
        mc = _safe_getattr(inner, "model_config", None)
        latent_format = _safe_getattr(mc, "latent_format", None) if mc is not None else None
    lf_rs = _pos_int(getattr(latent_format, "spacial_downscale_ratio", None)) if latent_format is not None else None

    formula = getattr(vae, "downscale_index_formula", None)
    if isinstance(formula, (tuple, list)) and len(formula) >= 2:
        rt = _pos_int(formula[0])
        rs = _pos_int(formula[1])
        if rt is not None and rs is not None:
            if lf_rs is not None:
                rs = max(rs, lf_rs)
            return rt, rs

    r_s = None
    sp_fn = getattr(vae, "spacial_compression_encode", None)
    if callable(sp_fn):
        try:
            r_s = _pos_int(int(sp_fn()))
        except Exception:  # noqa: BLE001
            r_s = None
    if r_s is None:
        raw_dr = getattr(vae, "downscale_ratio", None)
        if isinstance(raw_dr, (tuple, list)) and len(raw_dr) >= 2:
            r_s = _pos_int(raw_dr[-1])
        else:
            r_s = _pos_int(raw_dr)
    if r_s is None and lf_rs is not None:
        r_s = lf_rs
    if r_s is None:
        r_s = 8
    elif lf_rs is not None:
        r_s = max(r_s, lf_rs)

    latent_dim = _pos_int(getattr(vae, "latent_dim", None))
    if latent_dim is not None and latent_dim <= 2:
        r_t = 1
    else:
        lf_rt = _pos_int(getattr(latent_format, "temporal_downscale_ratio", None)) if latent_format is not None else None
        if lf_rt is not None:
            r_t = lf_rt
        elif latent_dim == 3:
            r_t = 4
        else:
            lf_dims = _pos_int(getattr(latent_format, "latent_dimensions", None)) if latent_format is not None else None
            r_t = 4 if lf_dims == 3 else 1
    return r_t, r_s


def _align_up(value, multiple):
    m = max(1, int(multiple))
    v = max(m, int(value))
    return ((v + m - 1) // m) * m


def _align_video_frames(num_frames, r_t):
    n = max(1, int(num_frames))
    rt = max(1, int(r_t))
    if rt <= 1 or n <= 1:
        return n
    rem = (n - 1) % rt
    return n if rem == 0 else (n + (rt - rem))


def _align_h3_frames(num_frames):
    """Align frame count upward to MiniMax-H3 native temporal period 17*k + 5."""
    n = max(1, int(num_frames))
    if n <= 5:
        return 5
    return 5 + ((n - 5 + 16) // 17) * 17


def _replicate_pad_crops_tensor(crops_tensor, target_frames):
    """Replicate-pad [L, H, W, C] crops tensor along dim 0 using its last frame."""
    import torch  # noqa: PLC0415

    cur_n = int(crops_tensor.shape[0])
    tgt = int(target_frames)
    if cur_n >= tgt or cur_n <= 0:
        return crops_tensor
    pad_count = tgt - cur_n
    tail = crops_tensor[-1:].expand(pad_count, *crops_tensor.shape[1:])
    return torch.cat([crops_tensor, tail], dim=0).contiguous()


def _reset_inner_cond_state(model):
    """Clear per-run cached conditioning state on QuantFunc model patchers between tracks/chunks."""
    inner = _inner_model(model)
    reset_fn = getattr(inner, "_reset_run_cond_state", None)
    if callable(reset_fn):
        reset_fn()


def _encode_anchor_latent(vae, anchor_crop, *, target_ndim):
    """Encode an anchor crop [1, H, W, 3] (or [H, W, 3]) and normalize rank to 4D or 5D."""
    import torch  # noqa: PLC0415

    if anchor_crop is None or vae is None:
        return None
    if isinstance(anchor_crop, torch.Tensor):
        t = anchor_crop.detach()
    else:
        t = torch.from_numpy(np.ascontiguousarray(anchor_crop, dtype=np.float32))
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4:
        raise ValueError(
            f"QuantFuncRegionRefine: anchor_crop must be 3D/4D [1, H, W, 3], got shape {tuple(t.shape)}"
        )
    t = t[:1, ..., :3].to(dtype=torch.float32).contiguous()
    lat = vae.encode(t)
    if not isinstance(lat, torch.Tensor):
        return lat
    if int(target_ndim) == 5:
        if lat.ndim == 4:
            lat = lat.unsqueeze(2)
        elif lat.ndim == 5 and int(lat.shape[2]) > 1:
            lat = lat[:, :, :1]
    elif int(target_ndim) == 4:
        if lat.ndim == 5:
            if int(lat.shape[2]) != 1:
                lat = lat[:, :, :1]
            lat = lat.squeeze(2)
    return lat


# -- 10-field temporary dense model state isolation with unconditional finally restore --

def _save_instance_attr(obj, attr):
    try:
        inst_dict = object.__getattribute__(obj, "__dict__")
    except Exception:  # noqa: BLE001
        inst_dict = None
    if isinstance(inst_dict, dict):
        return (True, inst_dict.get(attr, _MISSING))
    return (False, getattr(obj, attr, _MISSING))


def _restore_instance_attr(obj, attr, saved):
    had_dict, orig_val = saved
    if orig_val is _MISSING:
        try:
            if had_dict:
                if attr in object.__getattribute__(obj, "__dict__"):
                    delattr(obj, attr)
            elif hasattr(obj, attr):
                delattr(obj, attr)
        except Exception:  # noqa: BLE001
            pass
    else:
        try:
            setattr(obj, attr, orig_val)
        except Exception:  # noqa: BLE001
            pass


def _model_head_dim(inner):
    """Best-effort inspection of attention head_dim on a model or its config."""
    if inner is None:
        return None
    for attr in ("head_dim", "_head_dim", "attention_head_dim"):
        val = _pos_int(_safe_getattr(inner, attr, None))
        if val is not None:
            return val
    mc = _safe_getattr(inner, "model_config", None)
    unet_cfg = _safe_getattr(mc, "unet_config", None) if mc is not None else None
    if isinstance(unet_cfg, dict):
        for key in ("head_dim", "attention_head_dim"):
            val = _pos_int(unet_cfg.get(key))
            if val is not None:
                return val
    dm = _safe_getattr(inner, "diffusion_model", None)
    if dm is not None:
        for attr in ("head_dim", "attention_head_dim"):
            val = _pos_int(_safe_getattr(dm, attr, None))
            if val is not None:
                return val
    return None


def _should_force_dense_int8_attn(inner):
    """Return True iff `inner._attn_backend` should temporarily switch to dense `"int8"`.

    Rules:
      1. Never downgrade explicit high-precision backends (`fp16`, `bf16`, `fp32`, etc.);
         only upgrade low-bit or unset/auto backends (`None`, `""`, `"auto"`, `"i4xi8"`, `"i4"`, `"int4"`, `"i4xi4"`).
      2. Never force `"int8"` onto models that reject `int8` attention (e.g., Ideogram 4.6
         or any `head_dim >= 256` model) or models whose `dial_opts()` already resolves
         `auto` to `fp16`/`bf16`/`fp32`.
    """
    if inner is None:
        return False
    if getattr(inner, "_SUPPORTS_INT8_ATTN", True) is False:
        return False

    raw_ab = getattr(inner, "_attn_backend", None)
    ab_l = raw_ab.strip().lower() if isinstance(raw_ab, str) else None
    if raw_ab is not None and ab_l not in ("", "auto", "i4xi8", "i4", "int4", "i4xi4"):
        return False

    tag = str(getattr(inner, "_TAG", "") or "").strip().lower()
    if "ideogram46" in tag or "ideogram_46" in tag:
        return False
    names_l = " ".join(_model_class_names(inner)).lower()
    if "ideogram46" in names_l or "ideogram_46" in names_l:
        return False

    hd = _model_head_dim(inner)
    if hd is not None and hd >= 256:
        return False

    if raw_ab is None or ab_l in ("", "auto"):
        dial_fn = getattr(inner, "dial_opts", None)
        if callable(dial_fn):
            try:
                dial = dial_fn()
            except Exception:  # noqa: BLE001
                dial = None
            if isinstance(dial, dict):
                eff_ab = str(dial.get("attention_backend") or "").strip().lower()
                if eff_ab in ("fp16", "bf16", "fp32", "fp16_fast", "sdpa"):
                    return False

    return True


@contextmanager
def _temporary_dense_model(model):
    """Temporarily isolate all 10 acceleration/attention/cache/cond-select states on a cloned model patcher.

    Isolated fields:
      1. `work_model.model_options["transformer_options"].pop("qf_cond_select", None)` (cloned dict)
      2. `inner._sol_options = qf_sol.Options(profile="off")`
      3. `inner._attn_backend = "int8"` ONLY when `_should_force_dense_int8_attn(inner)` is True
         (upgrades low-bit/auto backends to dense int8 on int8-capable models while preserving
         explicit `fp16`/`bf16`/`fp32` and `head_dim >= 256` / Ideogram 4.6 models)
      4. `inner._video_enhance = True` (forces full-quality ratio 1.0 during close-up pass)
      5. `inner._step_cache = 0.0`
      6. `inner._block_cache = 0.0`
      7. `inner._loader_refs_speedup = False`
      8. `inner._cond_select_options = None`
      9. `inner._active_cond_select_options = None`
      10. `inner._has_active_cond_select = False`
    """
    _, _, qf_sol = _import_qf_modules()
    clone_fn = getattr(model, "clone", None)
    work_model = clone_fn() if callable(clone_fn) else model
    same_patcher = work_model is model

    orig_model_options = None
    inner = getattr(work_model, "model", None)
    saved_inner = []
    try:
        raw_opts = getattr(work_model, "model_options", None)
        if isinstance(raw_opts, dict):
            if same_patcher:
                orig_model_options = _save_instance_attr(work_model, "model_options")
            cloned_opts = dict(raw_opts)
            raw_to = cloned_opts.get("transformer_options")
            cloned_to = dict(raw_to) if isinstance(raw_to, dict) else {}
            cloned_to.pop("qf_cond_select", None)
            cloned_opts["transformer_options"] = cloned_to
            work_model.model_options = cloned_opts

        if inner is not None:
            sol_off = qf_sol.Options(profile="off") if (qf_sol is not None and hasattr(qf_sol, "Options")) else None
            overrides = [
                ("_sol_options", sol_off),
            ]
            if _should_force_dense_int8_attn(inner):
                overrides.append(("_attn_backend", "int8"))
            overrides.extend((
                ("_video_enhance", True),
                ("_step_cache", 0.0),
                ("_block_cache", 0.0),
                ("_loader_refs_speedup", False),
                ("_cond_select_options", None),
                ("_active_cond_select_options", None),
                ("_has_active_cond_select", False),
            ))
            for attr, new_val in overrides:
                saved_inner.append((attr, _save_instance_attr(inner, attr)))
                setattr(inner, attr, new_val)

        yield work_model
    finally:
        if inner is not None:
            for attr, saved in reversed(saved_inner):
                _restore_instance_attr(inner, attr, saved)
        if same_patcher and orig_model_options is not None:
            _restore_instance_attr(work_model, "model_options", orig_model_options)


# -- Conditioning cloning & sanitization helpers --

def _inner_model(model):
    return getattr(model, "model", model)


def _model_class_names(inner):
    if inner is None:
        return ()
    return tuple(cls.__name__ for cls in type(inner).__mro__)


def _clone_cond_list(cond, inner, extra_drop_keys=(), meta_transform=None):
    """Shallow-copy ComfyUI CONDITIONING list, dropping engine-ignored and caller-specified keys."""
    if cond is None:
        return None
    ignored = set(getattr(inner, "_ENGINE_IGNORED_COND_KEYS", ()) or ())
    drop = ignored | set(extra_drop_keys)
    out = []
    for item in cond:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"QuantFuncRegionRefine: malformed conditioning entry {type(item).__name__}")
        tensor = item[0]
        meta = item[1]
        new_meta = {k: v for k, v in (meta or {}).items() if k not in drop}
        if meta_transform is not None:
            new_meta = meta_transform(new_meta)
        out.append([tensor, new_meta])
    return out


def _filter_image_only_minimax_refs(meta):
    """Keep only kind=='image' entries in minimax_refs; remove key if none remain."""
    refs = meta.get("minimax_refs")
    if refs is None:
        return meta
    kept = [dict(r) for r in refs if isinstance(r, dict) and r.get("kind") == "image"]
    if kept:
        meta["minimax_refs"] = kept
    else:
        meta.pop("minimax_refs", None)
    return meta


def _mirror_image_refs_to_negative(pos_cond, neg_cond):
    """Mirror positive image-only minimax_refs onto negative without copying minimax_token_tags."""
    if not neg_cond:
        return neg_cond
    pos_refs = None
    for _t, meta in (pos_cond or ()):
        if meta.get("minimax_refs"):
            pos_refs = [dict(r) for r in meta["minimax_refs"]]
            break
    out = []
    for tensor, meta in neg_cond:
        nm = dict(meta)
        if pos_refs is not None:
            nm["minimax_refs"] = [dict(r) for r in pos_refs]
        else:
            nm.pop("minimax_refs", None)
        out.append([tensor, nm])
    return out


def _decode_latent_to_nhwc(vae, latent, num_frames):
    """Decode VAE latent to contiguous 4D [N, H, W, 3] tensor sliced to [:num_frames]."""
    decoded = vae.decode(latent)
    if decoded.ndim == 5:
        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
    if decoded.ndim != 4:
        raise RuntimeError(
            f"QuantFuncRegionRefine: VAE decode returned unexpected shape {tuple(decoded.shape)}"
        )
    if int(decoded.shape[0]) < int(num_frames):
        raise RuntimeError(
            f"QuantFuncRegionRefine: VAE decode produced {int(decoded.shape[0])} frames < required {num_frames}"
        )
    return decoded[: int(num_frames), ..., :3]


def _make_nested_tensor(tensors):
    try:
        import comfy.nested_tensor as cnt  # noqa: PLC0415

        return cnt.NestedTensor(tensors)
    except Exception:  # noqa: BLE001
        class _FallbackNested:
            def __init__(self, items):
                self.tensors = list(items)
                self.is_nested = True

            def unbind(self):
                return self.tensors

            @property
            def shape(self):
                return self.tensors[0].shape

            @property
            def device(self):
                return self.tensors[0].device

            @property
            def dtype(self):
                return self.tensors[0].dtype

        return _FallbackNested(tensors)


def _generate_video_frame_noise(video_lat, seed, latent_frame_offset=0):
    """Generate deterministic per-global-latent-frame Gaussian noise on CPU for 5D [B, C, T, H, W]."""
    import torch  # noqa: PLC0415

    b, c, t_len, h, w = (int(d) for d in video_lat.shape)
    base_seed = int(seed) & 0x7FFFFFFFFFFFFFFF
    offset = int(latent_frame_offset)
    frames = []
    for t_local in range(t_len):
        t_global = offset + t_local
        frame_seed = (base_seed ^ ((t_global + 1) * 0x9E3779B185EBCA87)) & 0x7FFFFFFFFFFFFFFF
        gen = torch.Generator(device="cpu")
        gen.manual_seed(frame_seed)
        frames.append(torch.randn((b, c, 1, h, w), generator=gen, dtype=torch.float32, device="cpu"))
    noise_cpu = torch.cat(frames, dim=2) if len(frames) > 1 else frames[0]
    return noise_cpu.to(device=video_lat.device, dtype=video_lat.dtype)


def _generate_stream_noise(tensor_lat, seed_val):
    """Generate deterministic Gaussian noise on CPU matching tensor_lat shape/device/dtype."""
    import torch  # noqa: PLC0415

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed_val) & 0x7FFFFFFFFFFFFFFF)
    noise_cpu = torch.randn(tuple(int(d) for d in tensor_lat.shape), generator=gen, dtype=torch.float32, device="cpu")
    return noise_cpu.to(device=tensor_lat.device, dtype=tensor_lat.dtype)


def _prepare_temporal_noise(latent_in, seed, latent_frame_offset=0, *, csample=None):
    """Build deterministic initial noise supporting NestedTensor AV pairs, 5D video, and 4D image latents."""
    if bool(getattr(latent_in, "is_nested", False)):
        parts = list(latent_in.unbind())
        noise_parts = []
        for idx, part in enumerate(parts):
            if idx == 0 and getattr(part, "ndim", 0) == 5:
                noise_parts.append(_generate_video_frame_noise(part, seed, latent_frame_offset=latent_frame_offset))
            elif idx == 0:
                noise_parts.append(_generate_stream_noise(part, int(seed)))
            else:
                aux_seed = (int(seed) ^ (0xA0D10 + (idx - 1))) & 0x7FFFFFFFFFFFFFFF
                noise_parts.append(_generate_stream_noise(part, aux_seed))
        return _make_nested_tensor(tuple(noise_parts))
    if getattr(latent_in, "ndim", 0) == 5:
        return _generate_video_frame_noise(latent_in, seed, latent_frame_offset=latent_frame_offset)
    if csample is not None and callable(getattr(csample, "prepare_noise", None)):
        return csample.prepare_noise(latent_in, int(seed))
    return _generate_stream_noise(latent_in, int(seed))


def _invoke_sample_fn(
    sample_fn,
    work_model,
    latent_in,
    pos_cond,
    neg_cond,
    *,
    steps,
    denoise,
    cfg,
    seed,
    latent_frame_offset=0,
    repaint_mask=None,
    refine_mode="refine",
):
    """Invoke sample_fn forwarding optional v2 kwargs when accepted (backward-compatible with stubs)."""
    kwargs = {
        "steps": steps,
        "denoise": denoise,
        "cfg": cfg,
        "seed": seed,
    }
    try:
        params = inspect.signature(sample_fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        accepts_offset = "latent_frame_offset" in params or has_var_kw
        accepts_repaint = "repaint_mask" in params or has_var_kw
        accepts_mode = "refine_mode" in params or has_var_kw
    except (TypeError, ValueError):
        accepts_offset = False
        accepts_repaint = False
        accepts_mode = False
    if accepts_offset:
        kwargs["latent_frame_offset"] = int(latent_frame_offset)
    if accepts_repaint and repaint_mask is not None:
        kwargs["repaint_mask"] = repaint_mask
    if accepts_mode:
        kwargs["refine_mode"] = str(refine_mode)
    return sample_fn(work_model, latent_in, pos_cond, neg_cond, **kwargs)


def _extract_model_sampling_shift(work_model):
    """Extract positive flow shift from model_sampling or model_config (defaults to 1.0)."""
    candidates = []
    get_obj = getattr(work_model, "get_model_object", None)
    if callable(get_obj):
        try:
            ms = get_obj("model_sampling")
            if ms is not None:
                candidates.append(ms)
        except Exception:  # noqa: BLE001
            pass
    inner = _inner_model(work_model)
    if inner is not None:
        ms_inner = _safe_getattr(inner, "model_sampling", None)
        if ms_inner is not None:
            candidates.append(ms_inner)
        mc_inner = _safe_getattr(inner, "model_config", None)
        if mc_inner is not None:
            candidates.append(mc_inner)
    for obj in candidates:
        raw_s = _safe_getattr(obj, "shift", None)
        if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and math.isfinite(float(raw_s)):
            return float(raw_s)
        ss = _safe_getattr(obj, "sampling_settings", None)
        if isinstance(ss, dict):
            raw_ss = ss.get("shift")
            if isinstance(raw_ss, (int, float)) and not isinstance(raw_ss, bool) and math.isfinite(float(raw_ss)):
                return float(raw_ss)
        mc = _safe_getattr(obj, "model_config", None)
        ss_mc = _safe_getattr(mc, "sampling_settings", None) if mc is not None else None
        if isinstance(ss_mc, dict):
            raw_ms = ss_mc.get("shift")
            if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool) and math.isfinite(float(raw_ms)):
                return float(raw_ms)
    return 1.0


def _get_model_sampling_obj(work_model):
    get_obj = getattr(work_model, "get_model_object", None)
    if callable(get_obj):
        try:
            ms = get_obj("model_sampling")
            if ms is not None:
                return ms
        except Exception:  # noqa: BLE001
            pass
    inner = _inner_model(work_model)
    return getattr(inner, "model_sampling", None) if inner is not None else None


def _is_flow_model_sampling(model_sampling):
    """Return True for Rectified Flow / CONST schedulers, False for non-Flow EPS/V_PRED/EDM."""
    if model_sampling is None:
        return True
    cls_names = " ".join(c.__name__ for c in type(model_sampling).__mro__).lower()
    if "flow" in cls_names or "flux" in cls_names or "const" in cls_names or "samplingav" in cls_names:
        return True
    if "edm" in cls_names or "discrete" in cls_names or "eps" in cls_names or "v_pred" in cls_names:
        return False
    smax = getattr(model_sampling, "sigma_max", None)
    if smax is not None:
        try:
            if float(smax) > 2.0:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _build_low_denoise_sigmas(steps, denoise, shift=1.0, *, mode="refine", model_sampling=None):
    """Build de-inflated linear sigma schedule for refine ([0.05..0.45]) and redraw (>=0.58) modes."""
    import torch  # noqa: PLC0415

    pol = _refine_v2_policy()
    n_steps = max(1, int(steps))
    d = max(1e-4, min(1.0, float(denoise)))
    if str(mode) == "redraw":
        eff_d = max(pol.redraw_denoise_floor, d)
    else:
        eff_d = max(pol.refine_sigma_lo, min(pol.refine_sigma_hi, d))

    if model_sampling is not None and not _is_flow_model_sampling(model_sampling):
        pts_fn = getattr(model_sampling, "percent_to_sigma", None)
        if callable(pts_fn):
            # ComfyUI percent_to_sigma reverses percent internally (`percent = 1.0 - percent`),
            # so target denoise fraction `eff_d` maps via `1.0 - eff_d`.
            vals = [
                float(pts_fn(1.0 - eff_d * float(n_steps - i) / float(n_steps)))
                for i in range(n_steps)
            ] + [0.0]
            return torch.tensor(vals, dtype=torch.float32)

    eff_shift = max(1.0, float(shift))
    sigma_0 = eff_d
    if n_steps == 2 and str(mode) != "redraw":
        vals = [sigma_0, sigma_0 * 0.48, 0.0]
        return torch.tensor(vals, dtype=torch.float32)
    if eff_shift > 2.0 and (str(mode) == "redraw" or n_steps >= 3):
        # Distilled flow trunks (e.g. H3 shift=12) collapse under small linear tail steps (0.145 -> 0);
        # bounded concave shift retains mass away from ill-conditioned near-zero velocity intervals.
        s_eff = min(eff_shift, pol.flow_eff_shift_cap)
        vals = [
            sigma_0 * (s_eff * (float(n_steps - i) / float(n_steps)))
            / (1.0 + (s_eff - 1.0) * (float(n_steps - i) / float(n_steps)))
            for i in range(n_steps)
        ] + [0.0]
        return torch.tensor(vals, dtype=torch.float32)
    vals = [sigma_0 * float(n_steps - i) / float(n_steps) for i in range(n_steps)] + [0.0]
    return torch.tensor(vals, dtype=torch.float32)


def _broadcast_repaint_mask(m_lat, target_shape, device, dtype):
    import torch  # noqa: PLC0415
    import torch.nn.functional as f_nn  # noqa: PLC0415

    m = m_lat.to(device=device, dtype=dtype)
    while m.ndim < len(target_shape):
        m = m.unsqueeze(0)
    if m.ndim == 5 and len(target_shape) == 5:
        if tuple(m.shape[2:]) != tuple(target_shape[2:]):
            m = f_nn.interpolate(m, size=tuple(int(d) for d in target_shape[2:]), mode="trilinear", align_corners=False)
    elif m.ndim == 4 and len(target_shape) == 4:
        if tuple(m.shape[2:]) != tuple(target_shape[2:]):
            m = f_nn.interpolate(m, size=tuple(int(d) for d in target_shape[2:]), mode="bilinear", align_corners=False)
    elif m.ndim == 5 and len(target_shape) == 4:
        m = m.max(dim=2).values
        if tuple(m.shape[2:]) != tuple(target_shape[2:]):
            m = f_nn.interpolate(m, size=tuple(int(d) for d in target_shape[2:]), mode="bilinear", align_corners=False)
    elif m.ndim == 4 and len(target_shape) == 5:
        m = m.unsqueeze(2)
        if tuple(m.shape[2:]) != tuple(target_shape[2:]):
            m = f_nn.interpolate(m, size=tuple(int(d) for d in target_shape[2:]), mode="trilinear", align_corners=False)
    return torch.clamp(m, 0.0, 1.0).expand(target_shape)


def _make_repaint_euler_sampler(m_lat, model_sampling):
    """Build a model-agnostic KSAMPLER executing zero-weight outer-loop RePaint without denoise_mask."""
    import comfy.samplers as csamplers  # noqa: PLC0415
    import comfy.utils as cutils  # noqa: PLC0415

    def _repaint_euler_fn(model, x, sigmas, extra_args=None, callback=None, disable=None, **_kwargs):
        extra = {} if extra_args is None else dict(extra_args)
        s_in = x.new_ones([x.shape[0]])

        inner1 = getattr(model, "inner_model", None)
        inner2 = getattr(inner1, "inner_model", None) if inner1 is not None else None
        latent_shapes = getattr(inner2, "latent_shapes", None)
        if not latent_shapes:
            latent_shapes = getattr(inner1, "latent_shapes", None)

        li_raw = getattr(model, "latent_image", None)
        nr_raw = getattr(model, "noise", None)
        ms = model_sampling
        if ms is None and inner1 is not None:
            ms = getattr(inner1, "model_sampling", None)

        def _noise_known(lat0, eps0, sig_next):
            ns_fn = getattr(ms, "noise_scaling", None) if ms is not None else None
            if callable(ns_fn):
                try:
                    return ns_fn(sig_next, eps0, lat0, max_denoise=False)
                except TypeError:
                    return ns_fn(sig_next, eps0, lat0)
            s_val = sig_next
            return s_val * eps0 + (1.0 - s_val) * lat0

        n_steps = max(0, len(sigmas) - 1)
        for i in range(n_steps):
            sigma_hat = sigmas[i]
            denoised = model(x, sigma_hat * s_in, **extra)
            denom = sigma_hat if float(sigma_hat) != 0.0 else 1e-8
            d = (x - denoised) / denom
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})
            dt = sigmas[i + 1] - sigma_hat
            x = x + d * dt

            allow_repaint = (i < n_steps - 2) or (float(sigmas[-1]) > 0.0)
            if m_lat is not None and allow_repaint and float(sigmas[i + 1]) > 0.0 and li_raw is not None and nr_raw is not None:
                li = li_raw.to(device=x.device, dtype=x.dtype)
                nr = nr_raw.to(device=x.device, dtype=x.dtype)
                if latent_shapes and len(latent_shapes) > 1:
                    x_parts = list(cutils.unpack_latents(x, latent_shapes))
                    li_parts = list(cutils.unpack_latents(li, latent_shapes))
                    nr_parts = list(cutils.unpack_latents(nr, latent_shapes))
                    v_lat = x_parts[0]
                    v_known = _noise_known(li_parts[0], nr_parts[0], sigmas[i + 1])
                    m_b = _broadcast_repaint_mask(m_lat, v_lat.shape, v_lat.device, v_lat.dtype)
                    x_parts[0] = m_b * v_lat + (1.0 - m_b) * v_known
                    x = cutils.pack_latents(x_parts)[0]
                else:
                    x_known = _noise_known(li, nr, sigmas[i + 1])
                    m_b = _broadcast_repaint_mask(m_lat, x.shape, x.device, x.dtype)
                    x = m_b * x + (1.0 - m_b) * x_known
        return x

    return csamplers.KSAMPLER(_repaint_euler_fn)


def _run_euler_low_denoise(
    work_model,
    latent_in,
    pos_cond,
    neg_cond,
    *,
    steps,
    denoise,
    cfg,
    seed,
    latent_frame_offset=0,
    repaint_mask=None,
    refine_mode="refine",
):
    """Run deterministic low-denoise Euler sampling with de-inflated sigmas & optional KSAMPLER RePaint."""
    import comfy.sample as csample  # noqa: PLC0415

    noise = _prepare_temporal_noise(
        latent_in,
        int(seed),
        latent_frame_offset=int(latent_frame_offset),
        csample=csample,
    )
    eff_neg = neg_cond if neg_cond is not None else []
    shift = _extract_model_sampling_shift(work_model)
    model_sampling = _get_model_sampling_obj(work_model)
    sample_custom_fn = getattr(csample, "sample_custom", None)
    use_custom = (repaint_mask is not None or str(refine_mode) == "redraw" or shift > 2.0) and callable(
        sample_custom_fn
    )
    if use_custom:
        import comfy.samplers as csamplers  # noqa: PLC0415

        sigmas = _build_low_denoise_sigmas(
            int(steps),
            float(denoise),
            shift=shift,
            mode=str(refine_mode),
            model_sampling=model_sampling,
        )
        if repaint_mask is not None and hasattr(csamplers, "KSAMPLER"):
            try:
                sampler_obj = _make_repaint_euler_sampler(repaint_mask, model_sampling)
            except Exception:  # noqa: BLE001
                ksampler_fn = getattr(csamplers, "ksampler", None)
                sampler_obj = ksampler_fn("euler") if callable(ksampler_fn) else None
        else:
            ksampler_fn = getattr(csamplers, "ksampler", None)
            sampler_obj = ksampler_fn("euler") if callable(ksampler_fn) else None
        if sampler_obj is not None:
            return sample_custom_fn(
                work_model,
                noise,
                float(cfg),
                sampler_obj,
                sigmas,
                pos_cond,
                eff_neg,
                latent_in,
                seed=int(seed),
            )
    return csample.sample(
        work_model,
        noise,
        int(steps),
        float(cfg),
        "euler",
        "simple",
        pos_cond,
        eff_neg,
        latent_in,
        denoise=float(denoise),
        seed=int(seed),
    )


# -- FL2VA / Ref2VA discrimination, strict 1:1 ref replacement, VLM alignment, and Multi-GPU rank views --

def _collect_lora_meta_tokens(obj):
    toks = []
    if obj is None:
        return toks
    if isinstance(obj, dict):
        for k in _LORA_META_FIELDS:
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                s = os.path.basename(v.strip()).lower() if k == "source_file" else v.strip().lower()
                toks.append(s)
        return toks
    for k in _LORA_META_FIELDS:
        v = _safe_getattr(obj, k, None)
        if isinstance(v, str) and v.strip():
            s = os.path.basename(v.strip()).lower() if k == "source_file" else v.strip().lower()
            toks.append(s)
    meta = _safe_getattr(obj, "metadata", None)
    if isinstance(meta, dict):
        toks.extend(_collect_lora_meta_tokens(meta))
    return toks


def _classify_tokens_ref_or_fl(strings):
    has_ref = False
    has_fl = False
    for raw in strings:
        if not raw:
            continue
        low = str(raw).lower()
        if any(tok in low for tok in _REF_TOKS):
            has_ref = True
        if any(tok in low for tok in _FL_TOKS):
            has_fl = True
    return has_ref, has_fl


def _is_minimax_h3_fl2va_trunk(model, positive=None):
    """Identify whether a MiniMax-H3 model is FL2VA vs Ref2VA strictly WITHOUT inspecting config_path/bundle_dir.

    Decision hierarchy:
      1. Attached native LoRA metadata (`_REF_TOKS` overrides base FL2VA trunk -> Ref2VA).
      2. Model weights file basename (`os.path.basename`) + checkpoint metadata fields (`_REF_TOKS` vs `_FL_TOKS`).
      3. Positive CONDITIONING metadata (`minimax_refs` -> Ref2VA; else `minimax_keyframes` -> FL2VA).
      4. Default allow Ref2VA when no strong signal is present so renamed standalone models honor ref_images.
    """
    inner = _inner_model(model)

    # 1. Inspect attached LoRAs first (a Ref2VA LoRA turns a base trunk into Ref2VA)
    lora_strs = []
    for owner in (model, inner):
        if owner is None:
            continue
        for attr in ("_qf_attached_loras", "_qf_loras", "loras"):
            raw_loras = _safe_getattr(owner, attr, None)
            if isinstance(raw_loras, (list, tuple)):
                for item in raw_loras:
                    if isinstance(item, str):
                        lora_strs.append(os.path.basename(item).lower())
                    else:
                        sf = _safe_getattr(item, "source_file", None) or (
                            item.get("source_file") if isinstance(item, dict) else None
                        )
                        if sf:
                            lora_strs.append(os.path.basename(str(sf)).lower())
                        lora_strs.extend(_collect_lora_meta_tokens(item))
    lora_ref, lora_fl = _classify_tokens_ref_or_fl(lora_strs)
    if lora_ref:
        return False

    # 2. Inspect weights filename basename and checkpoint metadata ONLY (NEVER config_path / bundle_dir)
    weight_strs = []
    for owner in (model, inner):
        if owner is None:
            continue
        mc = _safe_getattr(owner, "model_config", None)
        for attr in ("weights_path", "ckpt_path", "model_path", "ckpt_name", "_qf_weights_name", "_h3_variant", "h3_mode"):
            for target_obj in (owner, mc):
                if target_obj is None:
                    continue
                val = _safe_getattr(target_obj, attr, None)
                if isinstance(val, str) and val.strip():
                    weight_strs.append(os.path.basename(val.strip()).lower())
        for target_obj in (owner, mc, _safe_getattr(owner, "_qf", None)):
            weight_strs.extend(_collect_lora_meta_tokens(target_obj))

    w_ref, w_fl = _classify_tokens_ref_or_fl(weight_strs)
    if w_ref:
        return False
    if w_fl or lora_fl:
        return True

    # 3. Fallback to upstream conditioning metadata
    has_refs = False
    has_kfs = False
    for _t, meta in (positive or ()):
        if not isinstance(meta, dict):
            continue
        if meta.get("minimax_refs"):
            has_refs = True
        if meta.get("minimax_keyframes"):
            has_kfs = True
    if has_refs:
        return False
    if has_kfs:
        return True
    return False


def _single_ref_entry(anchor_lat):
    entry = {"kind": "image", "latent": anchor_lat}
    shape = getattr(anchor_lat, "shape", None)
    if shape is not None and len(shape) >= 2:
        entry["latent_h"] = int(shape[-2])
        entry["latent_w"] = int(shape[-1])
    return entry


def _cond_has_token_tags(cond):
    for _t, meta in (cond or ()):
        if isinstance(meta, dict) and meta.get("minimax_token_tags") is not None:
            return True
    return False


def _encode_clean_text_cond(clip, prompt_text):
    """Encode pure text (no reference image items) for replacing VLM vision tokens on strip_refs=True."""
    if clip is None:
        return None
    try:
        toks = clip.tokenize(prompt_text)
        sched_fn = getattr(clip, "encode_from_tokens_scheduled", None)
        if callable(sched_fn):
            out = sched_fn(toks)
        else:
            cond_t, pooled = clip.encode_from_tokens(toks, return_pooled=True)
            meta = {"pooled_output": pooled} if pooled is not None else {}
            out = [[cond_t, meta]]
        if out and isinstance(out, list) and isinstance(out[0], (list, tuple)) and len(out[0]) >= 1:
            return out
    except Exception as exc:  # noqa: BLE001
        _log.debug("QuantFuncRegionRefine: clean text encode fallback (%s)", exc)
    return None


def _replace_cond_cross_attn(cloned_cond, clean_override):
    if not cloned_cond or not clean_override:
        return cloned_cond
    out = []
    for idx, entry in enumerate(cloned_cond):
        clean_entry = clean_override[idx % len(clean_override)]
        meta = dict(entry[1]) if len(entry) > 1 and isinstance(entry[1], dict) else {}
        clean_meta = clean_entry[1] if len(clean_entry) > 1 and isinstance(clean_entry[1], dict) else {}
        if "pooled_output" in clean_meta:
            meta["pooled_output"] = clean_meta["pooled_output"]
        else:
            meta.pop("pooled_output", None)
        out.append([clean_entry[0], meta])
    return out


def _adapt_minimax_h3_conds(
    model,
    positive,
    negative,
    *,
    vae=None,
    anchor_crop=None,
    preencoded_anchor_lat=None,
    single_ref_reuse=False,
    vlm_cond_override=None,
    strip_refs=False,
    replace_refs=False,
    clean_text_pos_override=None,
    clean_text_neg_override=None,
):
    """Shared Ref2VA/FL2VA conditioning isolation + strict 1:1 replacement for H3 Video and Image2D."""
    inner = _inner_model(model)
    is_fl2va = _is_minimax_h3_fl2va_trunk(model, positive)

    raw_up_refs = [
        r
        for _t, m in (positive or ())
        if isinstance(m, dict)
        for r in (m.get("minimax_refs") or ())
        if isinstance(r, dict)
    ]
    had_upstream_refs = len(raw_up_refs) > 0

    if is_fl2va:
        fl_drop = (
            "minimax_keyframes",
            "minimax_refs",
            "minimax_token_tags",
            "minimax_audio_cond_noise_aug",
            "denoise_mask",
            "concat_mask",
            "concat_latent_image",
            "noise_concat",
            "cross_attn_controlnet",
        )
        pos = _clone_cond_list(positive, inner, extra_drop_keys=fl_drop)
        neg = _clone_cond_list(negative, inner, extra_drop_keys=fl_drop) if negative is not None else None
        return pos, neg

    drop = [
        "minimax_keyframes",
        "minimax_audio_cond_noise_aug",
        "denoise_mask",
        "concat_mask",
        "concat_latent_image",
        "noise_concat",
        "cross_attn_controlnet",
    ]

    # Single-reference 0 ms reuse bypass: keep upstream single image ref + cross_attn + minimax_token_tags untouched.
    if (
        not strip_refs
        and single_ref_reuse
        and sum(1 for r in raw_up_refs if r.get("kind") == "image") == 1
        and vlm_cond_override is None
    ):
        pos = _clone_cond_list(positive, inner, extra_drop_keys=drop, meta_transform=_filter_image_only_minimax_refs)
        neg = (
            _clone_cond_list(negative, inner, extra_drop_keys=drop, meta_transform=_filter_image_only_minimax_refs)
            if negative is not None
            else None
        )
        if neg is not None:
            neg = _mirror_image_refs_to_negative(pos, neg)
        return pos, neg

    anchor_lat = None
    if preencoded_anchor_lat is not None:
        anchor_lat = preencoded_anchor_lat
    elif anchor_crop is not None and vae is not None and not strip_refs:
        anchor_lat = _encode_anchor_latent(vae, anchor_crop, target_ndim=5)

    # VLM override carries fresh matched cross_attn + <Picture 1> minimax_token_tags on pos & neg.
    if vlm_cond_override is not None:
        vlm_pos, vlm_neg = vlm_cond_override
        pos = _clone_cond_list(vlm_pos, inner, extra_drop_keys=drop)
        neg = (
            _clone_cond_list(vlm_neg, inner, extra_drop_keys=drop)
            if vlm_neg is not None
            else (_clone_cond_list(negative, inner, extra_drop_keys=(*drop, "minimax_token_tags")) if negative is not None else None)
        )
        if anchor_lat is not None:
            ref_one = _single_ref_entry(anchor_lat)
            for _t, meta in pos:
                meta["minimax_refs"] = [dict(ref_one)]
        else:
            for _t, meta in pos:
                meta.pop("minimax_refs", None)
        if neg is not None:
            neg = _mirror_image_refs_to_negative(pos, neg)
        return pos, neg

    pos_had_tags = _cond_has_token_tags(positive)
    neg_had_tags = _cond_has_token_tags(negative) if negative is not None else False
    need_strip_tags = bool(
        strip_refs
        or (anchor_lat is not None and (had_upstream_refs or replace_refs))
    )
    if strip_refs:
        drop.extend(("minimax_refs", "minimax_token_tags"))
    elif need_strip_tags:
        drop.append("minimax_token_tags")

    pos = _clone_cond_list(positive, inner, extra_drop_keys=drop, meta_transform=_filter_image_only_minimax_refs)
    neg = (
        _clone_cond_list(negative, inner, extra_drop_keys=drop, meta_transform=_filter_image_only_minimax_refs)
        if negative is not None
        else None
    )
    if strip_refs:
        if pos_had_tags and clean_text_pos_override:
            pos = _replace_cond_cross_attn(pos, clean_text_pos_override)
        if neg is not None and neg_had_tags and clean_text_neg_override:
            neg = _replace_cond_cross_attn(neg, clean_text_neg_override)
    if anchor_lat is not None and not strip_refs:
        ref_one = _single_ref_entry(anchor_lat)
        for _t, meta in pos:
            # Strict 1:1 replacement: never append onto existing upstream scene/character refs!
            meta["minimax_refs"] = [dict(ref_one)]
    if neg is not None:
        neg = _mirror_image_refs_to_negative(pos, neg)
    return pos, neg


def _extract_tags_max_end(cond):
    max_end = 0
    for _t, meta in (cond or ()):
        if not isinstance(meta, dict):
            continue
        tags = meta.get("minimax_token_tags")
        if tags is None:
            continue
        arr = np.asarray(tags).reshape(-1)
        if arr.ndim == 1 and arr.size > 0:
            # Find highest positive tag index + 1 (0/negative indicate non-vision tokens).
            pos_idx = np.nonzero(arr > 0)[0]
            if pos_idx.size > 0:
                max_end = max(max_end, int(pos_idx[-1]) + 1)
    return max_end


def _encode_vlm_ref_pair(clip, ref_crop_hwc, cfg):
    """Encode <Picture 1> once via workflow CLIPLoader using MiniMaxH3Tokenizer auto-prefix (no duplicate string).

    Aligns both positive ('close-up natural portrait') and negative ('') text_vision_row_ranges
    at index 0 when cfg > 1.0, stripping minimax_token_tags on both branches if empty-string encode fails.
    """
    import torch  # noqa: PLC0415

    if clip is None or ref_crop_hwc is None:
        return None
    ref_np = np.ascontiguousarray(ref_crop_hwc[..., :3], dtype=np.float32)
    ref_1hwc = torch.from_numpy(ref_np).unsqueeze(0)
    ref_items = [{"type": "image", "data": ref_1hwc}]

    def _encode_one(prompt_text):
        toks = clip.tokenize(prompt_text, minimax_ref_items=ref_items)
        sched_fn = getattr(clip, "encode_from_tokens_scheduled", None)
        if callable(sched_fn):
            return sched_fn(toks)
        cond_t, pooled = clip.encode_from_tokens(toks, return_pooled=True)
        meta = {"pooled_output": pooled} if pooled is not None else {}
        return [[cond_t, meta]]

    try:
        vlm_pos = _encode_one(_DEFAULT_VLM_POS_TEXT)
    except Exception as exc:  # noqa: BLE001
        _log.debug("QuantFuncRegionRefine: VLM positive encode failed cleanly (%s); using latent-only refs", exc)
        return None

    vlm_neg = None
    if float(cfg) > 1.0:
        try:
            vlm_neg = _encode_one("")
            pos_len = int(vlm_pos[0][0].shape[1]) if vlm_pos and hasattr(vlm_pos[0][0], "shape") and vlm_pos[0][0].ndim >= 2 else 0
            neg_len = int(vlm_neg[0][0].shape[1]) if vlm_neg and hasattr(vlm_neg[0][0], "shape") and vlm_neg[0][0].ndim >= 2 else 0
            max_end = max(_extract_tags_max_end(vlm_pos), _extract_tags_max_end(vlm_neg))
            if max_end > 0 and min(pos_len, neg_len) > 0 and max_end > min(pos_len, neg_len):
                raise RuntimeError("MHP_TVR_OVF prevention: token_tags exceed min branch length")
        except Exception as exc:  # noqa: BLE001
            _log.debug("QuantFuncRegionRefine: negative <Picture 1> align fallback (%s); stripping token_tags", exc)
            vlm_pos = [[t, {k: v for k, v in (m or {}).items() if k != "minimax_token_tags"}] for t, m in vlm_pos]
            if vlm_pos and isinstance(vlm_pos[0][0], torch.Tensor):
                vlm_neg = [[torch.zeros_like(vlm_pos[0][0]), {}]]
            else:
                vlm_neg = [[vlm_pos[0][0], {}]] if vlm_pos else None
    return (vlm_pos, vlm_neg)


def _extract_model_parallel_meta(model):
    """Inspect existing parallel device pool and strategy on a loaded ComfyUI model patcher."""
    inner = _inner_model(model)
    qf = getattr(inner, "_qf", None) if inner is not None else None
    devices = None
    strategy = None
    for obj in (model, inner, qf):
        if obj is None:
            continue
        if devices is None:
            for attr in ("parallel_devices", "devices"):
                val = getattr(obj, attr, None)
                if callable(val):
                    try:
                        val = val()
                    except Exception:  # noqa: BLE001
                        val = None
                if isinstance(val, (list, tuple)) and len(val) >= 1:
                    devices = [int(d) for d in val]
                    break
        if strategy is None:
            for attr in ("parallel_strategy", "strategy"):
                val = getattr(obj, attr, None)
                if isinstance(val, str) and val.strip():
                    s_low = val.strip().lower()
                    strategy = "stage_split" if s_low == "pipeline_split" else s_low
                    break
        cfg = getattr(obj, "create_cfg", None)
        if isinstance(cfg, dict) and isinstance(cfg.get("parallel"), dict):
            par = cfg["parallel"]
            if devices is None and isinstance(par.get("devices"), (list, tuple)) and par.get("devices"):
                devices = [int(d) for d in par["devices"]]
            if strategy is None and isinstance(par.get("strategy"), str):
                s_low = par["strategy"].strip().lower()
                strategy = "stage_split" if s_low == "pipeline_split" else s_low
    if devices is None and qf is not None:
        did = getattr(qf, "device_id", None)
        if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
            devices = [int(did)]
    return {"devices": devices, "strategy": strategy or "auto"}


class _RankPinnedEngineView:
    """Thread-local lightweight view over a shared QuantFunc native engine (0 duplicated weights)."""

    def __init__(self, base_qf, *, rank, device_id):
        self._base_qf = base_qf
        self.rank = int(rank)
        self.device_id = int(device_id)
        self.spec = getattr(base_qf, "spec", None)
        self.kind = getattr(base_qf, "kind", None)
        self.current_session = None

    @property
    def lib(self):
        return getattr(self._base_qf, "lib", None)

    @property
    def xfm(self):
        return getattr(self._base_qf, "xfm", None)

    def __getattr__(self, name):
        return getattr(self._base_qf, name)

    def end_session_if_open(self):
        sess = self.current_session
        if sess is None:
            return (False, True)
        end_for_rank = getattr(self._base_qf, "end_session_for_rank", None)
        if callable(end_for_rank):
            try:
                end_for_rank(self.rank, sess)
            except TypeError:
                end_for_rank(self.rank)
            self.current_session = None
            return (True, True)
        lib = self.lib
        end_fn = getattr(lib, "qf_xfm_session_end", None) if lib is not None else None
        if not callable(end_fn):
            return (True, False)
        st = end_fn(sess)
        if st == 0:
            self.current_session = None
            return (True, True)
        _log.warning("QuantFuncRegionRefine: qf_xfm_session_end returned status=%s on rank=%d", st, self.rank)
        return (True, False)

    def unload_vram(self, *_args, **_kwargs):
        # Never unload shared multi-GPU transformer weights from a worker thread!
        return None


class _RankLocalVAEProxy:
    """Thread-safe VAE proxy routing QuantFunc VAEs via parallel_rank_pin and serializing fallback VAEs."""

    def __init__(self, base_vae, *, rank, device_id, vae_lock=None):
        self._base_vae = base_vae
        self._rank = int(rank)
        self._device_id = int(device_id)
        self._vae_lock = vae_lock
        self._supports_rank_local = self._probe_rank_local(base_vae)

    @staticmethod
    def _probe_rank_local(vae):
        if vae is None:
            return False
        if bool(getattr(vae, "_qf_supports_rank_local", False)):
            return True
        if callable(getattr(vae, "encode_rank_local", None)) or callable(getattr(vae, "decode_rank_local", None)):
            return True
        for mname in ("encode", "decode"):
            fn = getattr(vae, mname, None)
            if callable(fn):
                try:
                    if "parallel_rank_pin" in inspect.signature(fn).parameters:
                        return True
                except (TypeError, ValueError):
                    pass
        return False

    def __getattr__(self, name):
        return getattr(self._base_vae, name)

    def encode(self, pixels):
        if self._supports_rank_local:
            enc_rl = getattr(self._base_vae, "encode_rank_local", None)
            if callable(enc_rl):
                return enc_rl(pixels, parallel_rank_pin=self._rank, device_id=self._device_id)
            enc = getattr(self._base_vae, "encode")
            try:
                if "parallel_rank_pin" in inspect.signature(enc).parameters:
                    return enc(pixels, parallel_rank_pin=self._rank)
            except (TypeError, ValueError):
                pass
            return enc(pixels)
        if self._vae_lock is not None:
            with self._vae_lock:
                return self._base_vae.encode(pixels)
        return self._base_vae.encode(pixels)

    def decode(self, samples):
        if self._supports_rank_local:
            dec_rl = getattr(self._base_vae, "decode_rank_local", None)
            if callable(dec_rl):
                return dec_rl(samples, parallel_rank_pin=self._rank, device_id=self._device_id)
            dec = getattr(self._base_vae, "decode")
            try:
                if "parallel_rank_pin" in inspect.signature(dec).parameters:
                    return dec(samples, parallel_rank_pin=self._rank)
            except (TypeError, ValueError):
                pass
            return dec(samples)
        if self._vae_lock is not None:
            with self._vae_lock:
                return self._base_vae.decode(samples)
        return self._base_vae.decode(samples)


def _drain_rank_streams(devices, native=None, *, torch_mod=None):
    """Synchronize CUDA streams across all active devices BEFORE releasing buffers or emptying cache."""
    if torch_mod is None:
        try:
            import torch as torch_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            torch_mod = None
    sync_fn = getattr(native, "qf_sync_device", None) if native is not None else None
    for dev in (devices or ()):
        did = int(dev)
        if callable(sync_fn):
            try:
                sync_fn(did)
            except Exception:  # noqa: BLE001
                pass
        if torch_mod is not None and hasattr(torch_mod, "cuda"):
            try:
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize(did)
            except Exception:  # noqa: BLE001
                pass


# -- Cross-model ModelRefineAdapter registry (5 adapters covering all families) --

class ModelRefineAdapter:
    """Base adapter normalizing geometry, conditioning, latent packing, and sampling per model family."""

    name = "base"

    @classmethod
    def matches(cls, model, vae, num_frames):
        return False

    def temporal_chunk_spec(self, model, vae):
        """Return (period_frames, init_frames, period_latents) for temporal chunk alignment."""
        r_t, _r_s = probe_vae_compression(vae, model)
        if r_t > 1:
            return (int(r_t), 1, 1)
        return (1, 1, 1)

    def align_geometry(self, model, vae, canvas_size, num_frames):
        r_t, r_s = probe_vae_compression(vae, model)
        mult = max(r_s * 2, 16)
        side = _align_up(canvas_size, mult)
        pad_n = _align_video_frames(num_frames, r_t) if (r_t > 1 and num_frames > 1) else int(num_frames)
        return side, side, pad_n

    def adapt_conditioning(
        self,
        model,
        positive,
        negative,
        *,
        cfg,
        vae=None,
        crops_tensor=None,
        latent=None,
        anchor_crop=None,
    ):
        inner = _inner_model(model)
        drop = (
            "concat_latent_image",
            "concat_mask",
            "denoise_mask",
            "noise_concat",
            "reference_latents",
            "ref_latents",
            "minimax_keyframes",
            "cross_attn_controlnet",
            "hooks",
        )
        pos = _clone_cond_list(positive, inner, extra_drop_keys=drop)
        neg = _clone_cond_list(negative, inner, extra_drop_keys=drop) if negative is not None else None
        return pos, neg

    def anchor_latent_ndim(self, model):
        """Return target anchor latent rank (4 or 5) if this adapter encodes anchor_crop, else None."""
        return None

    def supports_rank_local(self, model):
        """Return True iff `model` can safely execute pinned to a single GPU rank via clone_for_rank."""
        inner = _inner_model(model)
        if getattr(inner, "_qf_supports_rank_local", None) is False or getattr(
            model, "_qf_supports_rank_local", None
        ) is False:
            return False
        pmeta = _extract_model_parallel_meta(model)
        if pmeta.get("strategy") == "stage_split":
            return False
        qf = getattr(inner, "_qf", None) if inner is not None else None
        if qf is not None:
            sup_fn = getattr(qf, "supports_rank_local", None)
            if callable(sup_fn):
                return bool(sup_fn())
            lib = getattr(qf, "lib", None)
            if lib is not None and not _engine_supports_enhance_v2(lib):
                return False
            return True
        if inner is not None and (
            callable(getattr(inner, "create_rank_pinned_view", None))
            or callable(getattr(inner, "clone_for_rank", None))
            or bool(getattr(inner, "_qf_supports_rank_local", False))
        ):
            return True
        return False

    def clone_for_rank(self, model, rank, device_id):
        """Create a lightweight rank-pinned shallow clone sharing read-only transformer weights."""
        if not self.supports_rank_local(model):
            return None
        inner = _inner_model(model)
        if inner is not None and callable(getattr(inner, "clone_for_rank", None)):
            return inner.clone_for_rank(rank, device_id)
        if inner is not None and callable(getattr(inner, "create_rank_pinned_view", None)) and getattr(
            model, "model", None
        ) is None:
            return inner.create_rank_pinned_view(int(rank))

        clone_fn = getattr(model, "clone", None)
        cloned = clone_fn() if callable(clone_fn) else copy.copy(model)
        if cloned is model:
            cloned = copy.copy(model)
        base_inner = getattr(cloned, "model", None) or cloned
        rank_inner = copy.copy(base_inner)

        for attr, val in (
            ("_sess", None),
            ("_out_cache", None),
            ("_frozen_av_template", None),
            ("_frozen_av_has_audio", False),
            ("_frozen_av_visual_sig", None),
            ("_frozen_av_full_sig", None),
            ("_kf_keep", []),
            ("_av_conds", None),
            ("_qf_rank_pin", int(rank)),
            ("_qf_target_device_id", int(device_id)),
        ):
            try:
                setattr(rank_inner, attr, copy.copy(val) if isinstance(val, list) else val)
            except Exception:  # noqa: BLE001
                pass

        base_qf = getattr(base_inner, "_qf", None)
        if base_qf is not None:
            rank_inner._qf = _RankPinnedEngineView(base_qf, rank=rank, device_id=device_id)

        orig_residency = getattr(base_inner, "residency_opts", None)
        if callable(orig_residency):
            def _pinned_residency_opts(_orig=orig_residency, _pin=int(rank)):
                d = dict(_orig())
                d["parallel_rank_pin"] = _pin
                return d

            rank_inner.residency_opts = _pinned_residency_opts

        raw_opts = getattr(cloned, "model_options", None)
        if isinstance(raw_opts, dict):
            cloned.model_options = dict(raw_opts)

        if getattr(model, "model", None) is not None:
            cloned.model = rank_inner

        try:
            import torch  # noqa: PLC0415

            cloned.load_device = torch.device(f"cuda:{int(device_id)}")
        except Exception:  # noqa: BLE001
            pass
        cloned._qf_rank_pin = int(rank)
        cloned._qf_target_device_id = int(device_id)
        return cloned

    def refine_crop_sequence(
        self,
        work_model,
        vae,
        crops_tensor,
        positive,
        negative,
        *,
        num_frames,
        steps,
        denoise,
        cfg,
        seed,
        sample_fn=None,
        anchor_crop=None,
        latent_frame_offset=0,
        preencoded_anchor_lat=None,
        repaint_mask=None,
        refine_mode="refine",
    ):
        """Pad tail chunks if needed, encode, adapt conditioning, sample, and decode sliced to [:num_frames]."""
        if sample_fn is None:
            sample_fn = _run_euler_low_denoise
        _reset_inner_cond_state(work_model)
        cur_n = int(crops_tensor.shape[0])
        _, _, pad_n = self.align_geometry(work_model, vae, int(crops_tensor.shape[1]), cur_n)
        enc_input = _replicate_pad_crops_tensor(crops_tensor, pad_n) if pad_n > cur_n else crops_tensor
        lat = vae.encode(enc_input)
        pos_c, neg_c = self.adapt_conditioning(
            work_model,
            positive,
            negative,
            cfg=cfg,
            vae=vae,
            crops_tensor=enc_input,
            latent=lat,
            anchor_crop=anchor_crop,
        )
        refined_lat = _invoke_sample_fn(
            sample_fn,
            work_model,
            lat,
            pos_c,
            neg_c,
            steps=steps,
            denoise=denoise,
            cfg=cfg,
            seed=seed,
            latent_frame_offset=latent_frame_offset,
            repaint_mask=repaint_mask,
            refine_mode=refine_mode,
        )
        return _decode_latent_to_nhwc(vae, refined_lat, num_frames)


class MiniMaxH3RefineAdapter(ModelRefineAdapter):
    """MiniMax-H3 video+audio adapter: audio bypass, 5D anchor refs, CFG alignment, 17k+5 grid."""

    name = "minimax_h3"

    def __init__(self):
        self._anchor_lat_cache = None

    @classmethod
    def matches(cls, model, vae, num_frames):
        inner = _inner_model(model)
        tag = getattr(inner, "_TAG", None)
        names = _model_class_names(inner)
        if tag == "minimax_h3_image" or any("H3Image" in n for n in names):
            return False
        return tag == "H3" or any(n in ("QFH3Model", "MiniMaxH3") for n in names)

    def temporal_chunk_spec(self, model, vae):
        return (17, 5, 5)

    def anchor_latent_ndim(self, model):
        return 5

    def align_geometry(self, model, vae, canvas_size, num_frames):
        _r_t, r_s = probe_vae_compression(vae, model)
        canvas_mult = max(r_s * 2, 16)
        align_fn = None
        try:
            from comfy_extras import nodes_minimax_h3  # noqa: PLC0415

            cm = _pos_int(getattr(nodes_minimax_h3, "CANVAS_MULTIPLE", None))
            if cm is not None:
                canvas_mult = cm
            af = getattr(nodes_minimax_h3, "align_frame_count", None)
            if callable(af):
                align_fn = af
        except Exception:  # noqa: BLE001
            pass
        side = _align_up(canvas_size, canvas_mult)
        if align_fn is not None:
            pad_n = int(align_fn(max(1, int(num_frames))))
        else:
            pad_n = _align_h3_frames(num_frames)
        return side, side, pad_n

    def adapt_conditioning(
        self,
        model,
        positive,
        negative,
        *,
        cfg,
        vae=None,
        crops_tensor=None,
        latent=None,
        anchor_crop=None,
        _preencoded_anchor_lat=None,
        single_ref_reuse=False,
        vlm_cond_override=None,
        strip_refs=False,
        replace_refs=False,
        clean_text_pos_override=None,
        clean_text_neg_override=None,
    ):
        _ = (cfg, crops_tensor, latent)
        return _adapt_minimax_h3_conds(
            model,
            positive,
            negative,
            vae=vae,
            anchor_crop=anchor_crop,
            preencoded_anchor_lat=_preencoded_anchor_lat,
            single_ref_reuse=single_ref_reuse,
            vlm_cond_override=vlm_cond_override,
            strip_refs=strip_refs,
            replace_refs=replace_refs,
            clean_text_pos_override=clean_text_pos_override,
            clean_text_neg_override=clean_text_neg_override,
        )

    def _build_placeholder_audio(self, video_lat, pad_frames):
        import torch  # noqa: PLC0415

        audio_t = max(1, int(video_lat.shape[2]) * 4)
        try:
            from comfy_extras import nodes_minimax_h3  # noqa: PLC0415

            ts_fn = getattr(nodes_minimax_h3, "temporal_shape", None)
            if callable(ts_fn):
                _fc, _lt, at = ts_fn(int(pad_frames))
                audio_t = max(1, int(at))
        except Exception:  # noqa: BLE001
            pass
        b = int(video_lat.shape[0])
        return torch.zeros((b, 32, 2, audio_t), dtype=video_lat.dtype, device=video_lat.device)

    def refine_crop_sequence(
        self,
        work_model,
        vae,
        crops_tensor,
        positive,
        negative,
        *,
        num_frames,
        steps,
        denoise,
        cfg,
        seed,
        sample_fn=None,
        anchor_crop=None,
        latent_frame_offset=0,
        preencoded_anchor_lat=None,
        vlm_cond_override=None,
        single_ref_reuse=False,
        strip_refs=False,
        replace_refs=False,
        clean_text_pos_override=None,
        clean_text_neg_override=None,
        repaint_mask=None,
        refine_mode="refine",
    ):
        if sample_fn is None:
            sample_fn = _run_euler_low_denoise
        _reset_inner_cond_state(work_model)
        is_fl2va = _is_minimax_h3_fl2va_trunk(work_model, positive)
        pre_anchor = None
        if single_ref_reuse or strip_refs or is_fl2va:
            self._anchor_lat_cache = None
        elif preencoded_anchor_lat is not None:
            pre_anchor = preencoded_anchor_lat
        elif anchor_crop is None:
            self._anchor_lat_cache = None
        elif vae is not None:
            cache = getattr(self, "_anchor_lat_cache", None)
            if cache is not None and cache[0] is anchor_crop and cache[1] is vae:
                pre_anchor = cache[2]
            else:
                pre_anchor = _encode_anchor_latent(vae, anchor_crop, target_ndim=5)
                self._anchor_lat_cache = (anchor_crop, vae, pre_anchor) if pre_anchor is not None else None
        cur_n = int(crops_tensor.shape[0])
        _, _, pad_n = self.align_geometry(work_model, vae, int(crops_tensor.shape[1]), cur_n)
        enc_input = _replicate_pad_crops_tensor(crops_tensor, pad_n) if pad_n > cur_n else crops_tensor
        video_lat = vae.encode(enc_input)
        pos_c, neg_c = self.adapt_conditioning(
            work_model,
            positive,
            negative,
            cfg=cfg,
            vae=vae,
            crops_tensor=enc_input,
            latent=video_lat,
            anchor_crop=anchor_crop,
            _preencoded_anchor_lat=pre_anchor,
            single_ref_reuse=single_ref_reuse,
            vlm_cond_override=vlm_cond_override,
            strip_refs=strip_refs,
            replace_refs=replace_refs,
            clean_text_pos_override=clean_text_pos_override,
            clean_text_neg_override=clean_text_neg_override,
        )
        dummy_audio = self._build_placeholder_audio(video_lat, int(enc_input.shape[0]))
        av_lat = _make_nested_tensor((video_lat, dummy_audio))
        refined_av = _invoke_sample_fn(
            sample_fn,
            work_model,
            av_lat,
            pos_c,
            neg_c,
            steps=steps,
            denoise=denoise,
            cfg=cfg,
            seed=seed,
            latent_frame_offset=latent_frame_offset,
            repaint_mask=repaint_mask,
            refine_mode=refine_mode,
        )
        if bool(getattr(refined_av, "is_nested", False)):
            refined_video = refined_av.unbind()[0]
        else:
            refined_video = refined_av
        return _decode_latent_to_nhwc(vae, refined_video, num_frames)


class Wan22RefineAdapter(ModelRefineAdapter):
    """Wan 2.2 adapter covering A14B I2V 36ch (neutral tail + crop frame 0), TI2V-5B 48ch, and A14B T2V 16ch."""

    name = "wan22"

    @classmethod
    def matches(cls, model, vae, num_frames):
        inner = _inner_model(model)
        if getattr(inner, "_TAG", None) == "wan":
            return True
        names = _model_class_names(inner)
        return any(n in ("QFWan22A14BModel", "QFWan22TI2VModel", "WAN21", "WAN22") or n.startswith("QFWan") for n in names)

    def temporal_chunk_spec(self, model, vae):
        return (4, 1, 1)

    @staticmethod
    def _is_ti2v(inner):
        if getattr(inner, "_wan_variant", "") == "ti2v_5b":
            return True
        names = _model_class_names(inner)
        return any(n in ("QFWan22TI2VModel", "WAN22") for n in names)

    def adapt_conditioning(
        self,
        model,
        positive,
        negative,
        *,
        cfg,
        vae=None,
        crops_tensor=None,
        latent=None,
        anchor_crop=None,
    ):
        import torch  # noqa: PLC0415

        inner = _inner_model(model)
        lat_ch = (
            int(latent.shape[1])
            if (latent is not None and getattr(latent, "ndim", 0) >= 2)
            else int(getattr(inner, "_latent_channels", 16))
        )
        in_ch = int(getattr(inner, "_in_channels", lat_ch))
        is_ti2v = self._is_ti2v(inner)
        is_a14b_i2v = (not is_ti2v) and (in_ch > lat_ch)

        common_drop = (
            "clip_vision_output",
            "clip_fea",
            "reference_latents",
            "reference_latent",
            "denoise_mask",
            "concat_latent_image",
            "concat_mask",
            "noise_concat",
            "cross_attn_controlnet",
            "hooks",
        )
        pos = _clone_cond_list(positive, inner, extra_drop_keys=common_drop)
        neg = _clone_cond_list(negative, inner, extra_drop_keys=common_drop) if negative is not None else None

        if is_a14b_i2v:
            if latent is None or vae is None or crops_tensor is None:
                raise ValueError(
                    "QuantFuncRegionRefine: Wan 2.2 A14B I2V adaptation requires encoded crop latent and VAE"
                )
            t_lat = int(latent.shape[2])
            h_lat = int(latent.shape[3])
            w_lat = int(latent.shape[4])
            # Initialize tail frames in neutral model-input zero mapped through latent_format.process_out
            # (zero -latents_mean/std drift and never calls inner.process_latent_out session-close hook).
            zero_lat = torch.zeros((1, lat_ch, t_lat, h_lat, w_lat), dtype=latent.dtype, device=latent.device)
            lf = getattr(inner, "latent_format", None)
            if lf is not None and callable(getattr(lf, "process_out", None)):
                concat_lat = lf.process_out(zero_lat).clone()
            else:
                concat_lat = zero_lat

            first_lat = vae.encode(crops_tensor[:1])
            if first_lat.ndim == 4:
                first_lat = first_lat.unsqueeze(2)
            concat_lat[:, :, :1] = first_lat[:, :lat_ch, :1].to(device=concat_lat.device, dtype=concat_lat.dtype)

            concat_mask = torch.ones((1, 1, t_lat, h_lat, w_lat), dtype=latent.dtype, device=latent.device)
            concat_mask[:, :, :1] = 0.0

            for branch in (pos, neg):
                if branch is None:
                    continue
                for _t, meta in branch:
                    meta["concat_latent_image"] = concat_lat
                    meta["concat_mask"] = concat_mask

        return pos, neg


class LTX25RefineAdapter(ModelRefineAdapter):
    """LTX-2.5 adapter preserving frame_rate & unprocessed_ltxav_embeds with audio bypass for LTX-AV."""

    name = "ltx25"

    @classmethod
    def matches(cls, model, vae, num_frames):
        inner = _inner_model(model)
        if getattr(inner, "_TAG", None) in ("LTX", "LTX-AV"):
            return True
        names = _model_class_names(inner)
        return any(n in ("QFLTXModel", "QFLTXAVModel", "LTXV", "LTXAV") for n in names)

    def temporal_chunk_spec(self, model, vae):
        return (8, 1, 1)

    @staticmethod
    def _is_av(inner):
        if getattr(inner, "_TAG", None) == "LTX-AV":
            return True
        names = _model_class_names(inner)
        return any(n in ("QFLTXAVModel", "LTXAV") for n in names)

    def align_geometry(self, model, vae, canvas_size, num_frames):
        r_t, r_s = probe_vae_compression(vae, model)
        mult = max(r_s, 32)
        side = _align_up(canvas_size, mult)
        pad_n = _align_video_frames(num_frames, r_t)
        return side, side, pad_n

    def adapt_conditioning(
        self,
        model,
        positive,
        negative,
        *,
        cfg,
        vae=None,
        crops_tensor=None,
        latent=None,
        anchor_crop=None,
    ):
        inner = _inner_model(model)
        drop = (
            "concat_latent_image",
            "concat_mask",
            "keyframe_idxs",
            "guide_attention_entries",
            "generated_keyframes",
            "denoise_mask",
            "ref_audio",
            "noise_concat",
            "cross_attn_controlnet",
        )
        pos = _clone_cond_list(positive, inner, extra_drop_keys=drop)
        neg = _clone_cond_list(negative, inner, extra_drop_keys=drop) if negative is not None else None
        return pos, neg

    def _build_placeholder_audio(self, inner, video_lat):
        import torch  # noqa: PLC0415

        audio_ch = 8
        audio_mel = 16
        try:
            if __package__:
                from . import qf_ltx_modelpatcher as ltx_mod  # noqa: PLC0415
            else:
                import qf_ltx_modelpatcher as ltx_mod  # noqa: PLC0415
            audio_ch = int(getattr(ltx_mod, "_LTXAV_AUDIO_CH", audio_ch))
            audio_mel = int(getattr(ltx_mod, "_LTXAV_AUDIO_MEL", audio_mel))
        except Exception:  # noqa: BLE001
            pass
        b = int(video_lat.shape[0])
        la = max(1, int(video_lat.shape[2]))
        return torch.zeros((b, audio_ch, la, audio_mel), dtype=video_lat.dtype, device=video_lat.device)

    def refine_crop_sequence(
        self,
        work_model,
        vae,
        crops_tensor,
        positive,
        negative,
        *,
        num_frames,
        steps,
        denoise,
        cfg,
        seed,
        sample_fn=None,
        anchor_crop=None,
        latent_frame_offset=0,
        repaint_mask=None,
        refine_mode="refine",
    ):
        if sample_fn is None:
            sample_fn = _run_euler_low_denoise
        _reset_inner_cond_state(work_model)
        inner = _inner_model(work_model)
        cur_n = int(crops_tensor.shape[0])
        _, _, pad_n = self.align_geometry(work_model, vae, int(crops_tensor.shape[1]), cur_n)
        enc_input = _replicate_pad_crops_tensor(crops_tensor, pad_n) if pad_n > cur_n else crops_tensor
        video_lat = vae.encode(enc_input)
        pos_c, neg_c = self.adapt_conditioning(
            work_model,
            positive,
            negative,
            cfg=cfg,
            vae=vae,
            crops_tensor=enc_input,
            latent=video_lat,
            anchor_crop=anchor_crop,
        )
        if self._is_av(inner):
            dummy_audio = self._build_placeholder_audio(inner, video_lat)
            lat_in = _make_nested_tensor((video_lat, dummy_audio))
            refined = _invoke_sample_fn(
                sample_fn,
                work_model,
                lat_in,
                pos_c,
                neg_c,
                steps=steps,
                denoise=denoise,
                cfg=cfg,
                seed=seed,
                latent_frame_offset=latent_frame_offset,
                repaint_mask=repaint_mask,
                refine_mode=refine_mode,
            )
            if bool(getattr(refined, "is_nested", False)):
                refined_video = refined.unbind()[0]
            else:
                refined_video = refined
        else:
            refined_video = _invoke_sample_fn(
                sample_fn,
                work_model,
                video_lat,
                pos_c,
                neg_c,
                steps=steps,
                denoise=denoise,
                cfg=cfg,
                seed=seed,
                latent_frame_offset=latent_frame_offset,
                repaint_mask=repaint_mask,
                refine_mode=refine_mode,
            )
        return _decode_latent_to_nhwc(vae, refined_video, num_frames)


class Image2DRefineAdapter(ModelRefineAdapter):
    """Adapter for all 10 2D image model families with B=1 frame-serial execution and 4D/5D anchor routing."""

    name = "image2d"

    _IMAGE_TAGS = frozenset({
        "flux2",
        "flux3",
        "qwen_image",
        "qwenimage21",
        "fibo2",
        "zimage",
        "ideogram46",
        "moss_image",
        "krea2",
        "minimax_h3_image",
    })
    _REF_LATENTS_4D_FAMILIES = frozenset({
        "flux2",
        "flux3",
        "fibo2",
        "qwen_image",
        "qwenimage21",
        "zimage",
        "moss_image",
    })
    _IMAGE_CLASS_NAMES = frozenset({
        "QFFlux2Model",
        "QFFlux3Model",
        "QFQwenImageModel",
        "QFQwenImage21Model",
        "QFFibo2Model",
        "QFZImageModel",
        "QFIdeogram46Model",
        "QFMossImageModel",
        "QFKrea2Model",
        "QFH3ImageModel",
        "Flux2",
        "Flux3",
        "QwenImage",
        "QwenImage21",
        "Fibo2",
        "Lumina2",
        "Ideogram4",
        "MOSSImage",
        "Krea2",
        "MiniMaxH3Image",
    })

    @classmethod
    def matches(cls, model, vae, num_frames):
        inner = _inner_model(model)
        if getattr(inner, "_TAG", None) in cls._IMAGE_TAGS:
            return True
        names = _model_class_names(inner)
        return any(n in cls._IMAGE_CLASS_NAMES for n in names)

    def temporal_chunk_spec(self, model, vae):
        return (1, 1, 1)

    def align_geometry(self, model, vae, canvas_size, num_frames):
        _r_t, r_s = probe_vae_compression(vae, model)
        mult = max(r_s * 2, 16)
        side = _align_up(canvas_size, mult)
        return side, side, int(num_frames)

    @staticmethod
    def _family_id(inner):
        tag = str(getattr(inner, "_TAG", "") or "").lower()
        if tag:
            return tag
        names = _model_class_names(inner)
        for n in names:
            low = n.lower()
            if "h3image" in low:
                return "minimax_h3_image"
            if "flux3" in low:
                return "flux3"
            if "flux2" in low:
                return "flux2"
            if "moss" in low:
                return "moss_image"
            if "qwenimage21" in low:
                return "qwenimage21"
            if "qwenimage" in low:
                return "qwen_image"
            if "ideogram" in low:
                return "ideogram46"
            if "fibo2" in low:
                return "fibo2"
            if "zimage" in low or "lumina2" in low:
                return "zimage"
            if "krea2" in low:
                return "krea2"
        return ""

    def adapt_conditioning(
        self,
        model,
        positive,
        negative,
        *,
        cfg,
        vae=None,
        crops_tensor=None,
        latent=None,
        anchor_crop=None,
        _preencoded_anchor_lat=None,
        single_ref_reuse=False,
        vlm_cond_override=None,
        strip_refs=False,
        replace_refs=False,
        clean_text_pos_override=None,
        clean_text_neg_override=None,
    ):
        inner = _inner_model(model)
        fam = self._family_id(inner)
        if fam == "minimax_h3_image":
            return _adapt_minimax_h3_conds(
                model,
                positive,
                negative,
                vae=vae,
                anchor_crop=anchor_crop,
                preencoded_anchor_lat=_preencoded_anchor_lat,
                single_ref_reuse=single_ref_reuse,
                vlm_cond_override=vlm_cond_override,
                strip_refs=strip_refs,
                replace_refs=replace_refs,
                clean_text_pos_override=clean_text_pos_override,
                clean_text_neg_override=clean_text_neg_override,
            )

        drop = [
            "reference_latents",
            "ref_latents",
            "minimax_keyframes",
            "denoise_mask",
            "concat_mask",
            "noise_concat",
            "cross_attn_controlnet",
            "hooks",
        ]
        is_moss_edit = False
        if fam == "moss_image":
            lat_ch = (
                int(latent.shape[1])
                if (latent is not None and getattr(latent, "ndim", 0) >= 2)
                else int(getattr(inner, "_latent_channels", 0))
            )
            in_ch = int(getattr(inner, "_in_channels", lat_ch))
            is_moss_edit = in_ch > lat_ch and lat_ch > 0
            if not is_moss_edit:
                drop.append("concat_latent_image")
        else:
            drop.append("concat_latent_image")

        if fam == "flux3":
            drop.extend(("guidance", "reference_latents_method"))

        def _meta_fix(meta):
            if fam in ("qwen_image", "qwenimage21"):
                # Keep context_attention_bias and attention_mask mutually exclusive.
                if "context_attention_bias" in meta and "attention_mask" in meta:
                    meta.pop("attention_mask", None)
            if is_moss_edit and latent is not None:
                meta["concat_latent_image"] = latent
            return meta

        pos = _clone_cond_list(positive, inner, extra_drop_keys=drop, meta_transform=_meta_fix)
        neg = (
            _clone_cond_list(negative, inner, extra_drop_keys=drop, meta_transform=_meta_fix)
            if negative is not None
            else None
        )

        # Anchor injection: 4D for the 7 ref-latent 2D families,
        # explicit safe skip for ideogram46 (avoids short-prompt refusal) and krea2.
        if (not strip_refs) and (_preencoded_anchor_lat is not None or (anchor_crop is not None and vae is not None)):
            if fam in self._REF_LATENTS_4D_FAMILIES:
                anchor_lat = (
                    _preencoded_anchor_lat
                    if _preencoded_anchor_lat is not None
                    else _encode_anchor_latent(vae, anchor_crop, target_ndim=4)
                )
                if anchor_lat is not None:
                    for _t, meta in pos:
                        meta["reference_latents"] = [anchor_lat]
                    if neg is not None:
                        for _t, meta in neg:
                            meta["reference_latents"] = [anchor_lat]

        return pos, neg

    def anchor_latent_ndim(self, model):
        fam = self._family_id(_inner_model(model))
        if fam == "minimax_h3_image":
            return 5
        if fam in self._REF_LATENTS_4D_FAMILIES:
            return 4
        return None

    def refine_crop_sequence(
        self,
        work_model,
        vae,
        crops_tensor,
        positive,
        negative,
        *,
        num_frames,
        steps,
        denoise,
        cfg,
        seed,
        sample_fn=None,
        anchor_crop=None,
        latent_frame_offset=0,
        preencoded_anchor_lat=None,
        vlm_cond_override=None,
        single_ref_reuse=False,
        strip_refs=False,
        replace_refs=False,
        clean_text_pos_override=None,
        clean_text_neg_override=None,
        repaint_mask=None,
        refine_mode="refine",
    ):
        import torch  # noqa: PLC0415

        if sample_fn is None:
            sample_fn = _run_euler_low_denoise
        _reset_inner_cond_state(work_model)

        inner = _inner_model(work_model)
        fam = self._family_id(inner)
        is_fl2va = fam == "minimax_h3_image" and _is_minimax_h3_fl2va_trunk(work_model, positive)
        pre_anchor = None
        if single_ref_reuse or strip_refs or is_fl2va:
            pre_anchor = None
        elif preencoded_anchor_lat is not None:
            pre_anchor = preencoded_anchor_lat
        elif anchor_crop is not None and vae is not None:
            if fam == "minimax_h3_image":
                pre_anchor = _encode_anchor_latent(vae, anchor_crop, target_ndim=5)
            elif fam in self._REF_LATENTS_4D_FAMILIES:
                pre_anchor = _encode_anchor_latent(vae, anchor_crop, target_ndim=4)

        # Strictly B=1 frame-serial execution (satisfies QFH3ImageModel shape[0]==1 and 6 GB VRAM).
        out_frames = []
        n = int(num_frames)
        for fidx in range(n):
            frame_crop = crops_tensor[fidx : fidx + 1]
            lat = vae.encode(frame_crop)
            pos_c, neg_c = self.adapt_conditioning(
                work_model,
                positive,
                negative,
                cfg=cfg,
                vae=vae,
                crops_tensor=frame_crop,
                latent=lat,
                anchor_crop=anchor_crop,
                _preencoded_anchor_lat=pre_anchor,
                single_ref_reuse=single_ref_reuse,
                vlm_cond_override=vlm_cond_override,
                strip_refs=strip_refs,
                replace_refs=replace_refs,
                clean_text_pos_override=clean_text_pos_override,
                clean_text_neg_override=clean_text_neg_override,
            )
            frame_seed = (int(seed) + fidx) & 0xFFFFFFFFFFFFFFFF
            frame_rmask = (
                repaint_mask[fidx : fidx + 1]
                if (repaint_mask is not None and getattr(repaint_mask, "ndim", 0) >= 4 and int(repaint_mask.shape[0]) == n)
                else repaint_mask
            )
            refined_lat = _invoke_sample_fn(
                sample_fn,
                work_model,
                lat,
                pos_c,
                neg_c,
                steps=steps,
                denoise=denoise,
                cfg=cfg,
                seed=frame_seed,
                latent_frame_offset=0,
                repaint_mask=frame_rmask,
                refine_mode=refine_mode,
            )
            dec = _decode_latent_to_nhwc(vae, refined_lat, 1)
            out_frames.append(dec)
        return torch.cat(out_frames, dim=0)


class GenericVideoOrImageAdapter(ModelRefineAdapter):
    """Universal safe fallback for any unregistered ComfyUI MODEL/VAE."""

    name = "generic"

    @classmethod
    def matches(cls, model, vae, num_frames):
        return True

    def refine_crop_sequence(
        self,
        work_model,
        vae,
        crops_tensor,
        positive,
        negative,
        *,
        num_frames,
        steps,
        denoise,
        cfg,
        seed,
        sample_fn=None,
        anchor_crop=None,
        latent_frame_offset=0,
        repaint_mask=None,
        refine_mode="refine",
    ):
        import torch  # noqa: PLC0415

        if sample_fn is None:
            sample_fn = _run_euler_low_denoise
        r_t, _r_s = probe_vae_compression(vae, work_model)
        if r_t <= 1 and int(num_frames) > 1:
            _reset_inner_cond_state(work_model)
            out_frames = []
            for fidx in range(int(num_frames)):
                frame_crop = crops_tensor[fidx : fidx + 1]
                lat = vae.encode(frame_crop)
                pos_c, neg_c = self.adapt_conditioning(
                    work_model,
                    positive,
                    negative,
                    cfg=cfg,
                    vae=vae,
                    crops_tensor=frame_crop,
                    latent=lat,
                    anchor_crop=anchor_crop,
                )
                frame_seed = (int(seed) + fidx) & 0xFFFFFFFFFFFFFFFF
                frame_rmask = (
                    repaint_mask[fidx : fidx + 1]
                    if (
                        repaint_mask is not None
                        and getattr(repaint_mask, "ndim", 0) >= 4
                        and int(repaint_mask.shape[0]) == int(num_frames)
                    )
                    else repaint_mask
                )
                refined_lat = _invoke_sample_fn(
                    sample_fn,
                    work_model,
                    lat,
                    pos_c,
                    neg_c,
                    steps=steps,
                    denoise=denoise,
                    cfg=cfg,
                    seed=frame_seed,
                    latent_frame_offset=0,
                    repaint_mask=frame_rmask,
                    refine_mode=refine_mode,
                )
                out_frames.append(_decode_latent_to_nhwc(vae, refined_lat, 1))
            return torch.cat(out_frames, dim=0)
        return super().refine_crop_sequence(
            work_model,
            vae,
            crops_tensor,
            positive,
            negative,
            num_frames=num_frames,
            steps=steps,
            denoise=denoise,
            cfg=cfg,
            seed=seed,
            sample_fn=sample_fn,
            anchor_crop=anchor_crop,
            latent_frame_offset=latent_frame_offset,
            repaint_mask=repaint_mask,
            refine_mode=refine_mode,
        )


MODEL_REFINE_ADAPTERS = (
    MiniMaxH3RefineAdapter,
    Wan22RefineAdapter,
    LTX25RefineAdapter,
    Image2DRefineAdapter,
    GenericVideoOrImageAdapter,
)


def select_refine_adapter(model, vae, num_frames):
    """Select the highest-priority ModelRefineAdapter matching (model, vae, num_frames)."""
    for adapter_cls in MODEL_REFINE_ADAPTERS:
        if adapter_cls.matches(model, vae, num_frames):
            return adapter_cls()
    return GenericVideoOrImageAdapter()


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
    qfc, _, _ = _import_qf_modules()
    if qfc is None:
        qfc = _import_qf_capi_fallback()
    if qfc is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi")
    qf_ok = int(qfc.QF_OK)
    qf_dtype_fp32 = int(qfc.QF_DTYPE_FP32)
    pol = _refine_v2_policy()
    if use_v2 is None:
        use_v2 = _engine_supports_enhance_v2(lib)
    crop_cls, _ = _get_crop_stitch_structs()
    n_frames, src_h, src_w, _ = (int(d) for d in src_rgb_f32.shape)
    eff_n = int(pad_to_frames) if int(pad_to_frames) > n_frames else int(n_frames)

    boxes_c = np.ascontiguousarray(track_boxes, dtype=np.float32)
    rolls_c = np.ascontiguousarray(track_rolls, dtype=np.float32) if track_rolls is not None else None
    base_flags = int(pol.crop_flag_hq_resample) if use_v2 else 0
    f_ptr = ctypes.POINTER(ctypes.c_float)

    def _fill_common(params, src_ptr, src_bytes, out_ptr, out_bytes, flags, opts_bytes):
        ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
        params.struct_size = ctypes.sizeof(params)
        params.src_frames = ctypes.c_void_p(int(src_ptr))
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
        params.out_crops = ctypes.c_void_p(int(out_ptr))
        params.out_crops_capacity = int(out_bytes)
        params.flags = int(flags)
        params.options_json = opts_bytes

    src_is_cuda = _is_cuda_tensor(src_rgb_f32)
    try_dev = bool(src_is_cuda and out_to_dev and _cached_dev_flags_support(lib) is not False)
    if try_dev:
        src_dev = _ensure_cuda_f32_contiguous(src_rgb_f32[..., :3])
        out_crops_dev = _alloc_cuda_f32_like(src_dev, (eff_n, int(canvas_h), int(canvas_w), 3))
        src_ptr, src_bytes = _buf_ptr_and_bytes(src_dev)
        out_ptr, out_bytes = _buf_ptr_and_bytes(out_crops_dev)
        dev_id = _tensor_cuda_device_id(src_dev)
        opts_bytes = json.dumps({"device_id": int(dev_id)}, separators=(",", ":")).encode("utf-8")
        dev_flags = base_flags | int(pol.crop_flag_src_is_dev) | int(pol.crop_flag_out_is_dev)
        params = crop_cls()
        _fill_common(params, src_ptr, src_bytes, out_ptr, out_bytes, dev_flags, opts_bytes)
        _sync_cuda_stream_if_needed(src_dev, out_crops_dev)
        try:
            st = int(lib.qf_enhance_crop_regions(ctypes.pointer(params)))
            _ = (src_dev, boxes_c, rolls_c, opts_bytes)
            if st == qf_ok:
                _record_dev_flags_support(lib, True)
                return out_crops_dev
            err_msg = _last_err_text(lib)
            if _is_dev_flag_unsupported(err_msg):
                _record_dev_flags_support(lib, False)
            else:
                raise RuntimeError(f"QuantFuncRegionRefine: qf_enhance_crop_regions failed (status {st}): {err_msg}")
        except (RuntimeError, ValueError) as exc:
            if _is_dev_flag_unsupported(exc):
                _record_dev_flags_support(lib, False)
            else:
                raise

    src_c = _to_cpu_f32_contiguous(src_rgb_f32[..., :3] if src_rgb_f32.shape[-1] != 3 else src_rgb_f32)
    out_crops = np.empty((eff_n, int(canvas_h), int(canvas_w), 3), dtype=np.float32)
    params = crop_cls()
    _fill_common(params, src_c.ctypes.data, src_c.nbytes, out_crops.ctypes.data, out_crops.nbytes, base_flags, None)
    st = int(lib.qf_enhance_crop_regions(ctypes.pointer(params)))
    _ = (src_c, boxes_c, rolls_c)
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_crop_regions failed (status {st}): {_last_err_text(lib)}"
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
    qfc, _, _ = _import_qf_modules()
    if qfc is None:
        qfc = _import_qf_capi_fallback()
    if qfc is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi")
    qf_ok = int(qfc.QF_OK)
    qf_dtype_fp32 = int(qfc.QF_DTYPE_FP32)
    flag_ellipse = int(qfc.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK)
    flag_full_crop = int(qfc.QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK)
    flag_enable_deshine = int(qfc.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE)
    pol = _refine_v2_policy()
    if use_v2 is None:
        use_v2 = _engine_supports_enhance_v2(lib)
    _, stitch_cls = _get_crop_stitch_structs()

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
    f_ptr = ctypes.POINTER(ctypes.c_float)

    def _build_params(base_ptr, base_bytes, ref_ptr, ref_bytes, p_flags, opts_bytes):
        params = stitch_cls()
        ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
        params.struct_size = ctypes.sizeof(params)
        buf_ptr = ctypes.c_void_p(int(base_ptr))
        params.base_frames = buf_ptr
        params.base_frames_bytes = int(base_bytes)
        params.refined_crops = ctypes.c_void_p(int(ref_ptr))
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

    out_is_cuda = _is_cuda_tensor(out_buf_f32)
    ref_is_cuda = _is_cuda_tensor(refined_crops_f32)
    try_dev = bool((out_is_cuda or ref_is_cuda) and _cached_dev_flags_support(lib) is not False)
    if try_dev:
        out_dev = _ensure_cuda_f32_contiguous(out_buf_f32) if out_is_cuda else _to_cpu_f32_contiguous(out_buf_f32)
        ref_dev = _ensure_cuda_f32_contiguous(refined_crops_f32) if ref_is_cuda else _to_cpu_f32_contiguous(refined_crops_f32)
        dev_id = _tensor_cuda_device_id(out_dev if out_is_cuda else ref_dev)
        opts_dev = dict(opts_dict)
        opts_dev["device_id"] = int(dev_id)
        opts_bytes_dev = json.dumps(opts_dev, separators=(",", ":")).encode("utf-8")
        dev_flags = flags
        if out_is_cuda:
            dev_flags |= int(pol.stitch_flag_base_is_dev) | int(pol.stitch_flag_out_is_dev)
        if ref_is_cuda:
            dev_flags |= int(pol.stitch_flag_refined_is_dev)
        out_ptr, out_bytes = _buf_ptr_and_bytes(out_dev)
        ref_ptr, ref_bytes = _buf_ptr_and_bytes(ref_dev)
        params = _build_params(out_ptr, out_bytes, ref_ptr, ref_bytes, dev_flags, opts_bytes_dev)
        _sync_cuda_stream_if_needed(out_dev if out_is_cuda else None, ref_dev if ref_is_cuda else None)
        try:
            st = int(lib.qf_enhance_stitch_regions(ctypes.pointer(params)))
            _ = (out_dev, ref_dev, boxes_c, rects_c, weights_c, rolls_c, opts_bytes_dev)
            if st == qf_ok:
                _record_dev_flags_support(lib, True)
                if out_is_cuda and out_dev is not out_buf_f32:
                    if hasattr(out_buf_f32, "copy_"):
                        out_buf_f32.copy_(out_dev.to(dtype=out_buf_f32.dtype))
                    else:
                        out_buf_f32[...] = out_dev
                return
            err_msg = _last_err_text(lib)
            if _is_dev_flag_unsupported(err_msg):
                _record_dev_flags_support(lib, False)
            else:
                raise RuntimeError(f"QuantFuncRegionRefine: qf_enhance_stitch_regions failed (status {st}): {err_msg}")
        except (RuntimeError, ValueError) as exc:
            if _is_dev_flag_unsupported(exc):
                _record_dev_flags_support(lib, False)
            else:
                raise

    opts_bytes = json.dumps(opts_dict, separators=(",", ":")).encode("utf-8")
    out_host = (
        out_buf_f32
        if (isinstance(out_buf_f32, np.ndarray) and out_buf_f32.dtype == np.float32 and out_buf_f32.flags["C_CONTIGUOUS"])
        else _to_cpu_f32_contiguous(out_buf_f32)
    )
    ref_host = _to_cpu_f32_contiguous(refined_crops_f32)
    params = _build_params(
        out_host.ctypes.data,
        out_host.nbytes,
        ref_host.ctypes.data,
        ref_host.nbytes,
        flags,
        opts_bytes,
    )
    st = int(lib.qf_enhance_stitch_regions(ctypes.pointer(params)))
    _ = (out_host, ref_host, boxes_c, rects_c, weights_c, rolls_c, opts_bytes)
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_stitch_regions failed (status {st}): {_last_err_text(lib)}"
        )
    if out_host is not out_buf_f32:
        _write_inplace_from_host(out_buf_f32, out_host)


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
    pol = _refine_v2_policy()
    if int(span_len) <= 1 or env_mode == "off":
        return False, False
    has_api = _has_native_flow_lock_api(native)
    if not has_api:
        if env_mode == "host" and callable(getattr(native, _FLOW_LOCK_REQUIRED_SYMBOL, None)):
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
    qfc, _, _ = _import_qf_modules()
    if qfc is None:
        qfc = _import_qf_capi_fallback()
    if qfc is None:
        raise RuntimeError("QuantFuncRegionRefine requires qf_capi")
    qf_ok = int(qfc.QF_OK)
    qf_dtype_fp32 = int(qfc.QF_DTYPE_FP32)
    pol = _refine_v2_policy()
    fl_cls = _get_flow_lock_struct()
    w_c = np.ascontiguousarray(frame_weights, dtype=np.float32) if frame_weights is not None else None
    opts_bytes = (
        json.dumps({"shot_cut_frames": [int(f) for f in shot_cut_frames]}, separators=(",", ":")).encode("utf-8")
        if shot_cut_frames
        else None
    )

    def _fill_fl(params, p_flags, p_dev_id, src_ptr, src_bytes, ref_ptr, ref_bytes, out_ptr, out_bytes):
        ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
        params.struct_size = ctypes.sizeof(params)
        params.flags = int(p_flags)
        params.device_id = int(p_dev_id)
        params.dtype = qf_dtype_fp32
        params.num_frames = int(n_frames)
        params.height = int(h)
        params.width = int(w)
        params.src_crops = ctypes.c_void_p(int(src_ptr))
        params.src_crops_bytes = int(src_bytes)
        params.refined_crops = ctypes.c_void_p(int(ref_ptr))
        params.refined_crops_bytes = int(ref_bytes)
        params.frame_weights = w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if w_c is not None else None
        params.frame_weights_bytes = int(w_c.nbytes) if w_c is not None else 0
        params.out_crops = ctypes.c_void_p(int(out_ptr))
        params.out_crops_capacity = int(out_bytes)
        params.blend_strength = float(pol.flow_lock_blend)
        params.fb_threshold_px = float(pol.flow_lock_fb_px)
        params.color_reject_thresh = float(pol.flow_lock_color_reject)
        params.pyramid_levels = int(pol.flow_lock_pyr_levels)
        params.lk_window_radius = int(pol.flow_lock_lk_radius)
        params.lk_iters = int(pol.flow_lock_lk_iters)
        params.options_json = opts_bytes

    src_is_cuda = _is_cuda_tensor(src_crops_f32)
    ref_is_cuda = _is_cuda_tensor(refined_crops_f32)
    same_cuda_dev = (
        src_is_cuda
        and ref_is_cuda
        and _tensor_cuda_device_id(src_crops_f32, device_id) == _tensor_cuda_device_id(refined_crops_f32, device_id)
    )
    try_dev = bool(not force_host and same_cuda_dev and _cached_dev_flags_support(lib) is not False)
    if try_dev:
        src_dev = _ensure_cuda_f32_contiguous(src_crops_f32)
        ref_dev = _ensure_cuda_f32_contiguous(refined_crops_f32)
        n_frames, h, w, _ = (int(d) for d in ref_dev.shape)
        out_dev = _alloc_cuda_f32_like(ref_dev, (n_frames, h, w, 3))
        src_ptr, src_bytes = _buf_ptr_and_bytes(src_dev)
        ref_ptr, ref_bytes = _buf_ptr_and_bytes(ref_dev)
        out_ptr, out_bytes = _buf_ptr_and_bytes(out_dev)
        dev_flags = pol.flow_lock_flag_fb_consistency | pol.flow_lock_flag_weights_is_host
        params = fl_cls()
        _fill_fl(
            params,
            dev_flags,
            _tensor_cuda_device_id(ref_dev, default=device_id),
            src_ptr,
            src_bytes,
            ref_ptr,
            ref_bytes,
            out_ptr,
            out_bytes,
        )
        _sync_cuda_stream_if_needed(src_dev, ref_dev, out_dev)
        try:
            st = int(lib.qf_enhance_flow_lock(ctypes.pointer(params)))
            _ = (src_dev, ref_dev, w_c, opts_bytes)
            if st == qf_ok:
                return out_dev
            err_msg = _last_err_text(lib)
            if not _is_dev_flag_unsupported(err_msg):
                raise RuntimeError(
                    f"QuantFuncRegionRefine: qf_enhance_flow_lock failed (status {st}): {err_msg}"
                )
        except (RuntimeError, ValueError) as exc:
            if not _is_dev_flag_unsupported(exc):
                raise

    src_c = _to_cpu_f32_contiguous(src_crops_f32)
    ref_c = _to_cpu_f32_contiguous(refined_crops_f32)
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

    st = int(lib.qf_enhance_flow_lock(ctypes.pointer(params)))
    _ = (src_c, ref_c, w_c, opts_bytes)
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_flow_lock failed (status {st}): {_last_err_text(lib)}"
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
        min(ADAPTIVE_SHARP_FACE_PX, ADAPTIVE_MAX_FRAME_RATIO * float(min(int(src_h), int(src_w)))),
    )
    denom = max(eff_sharp_px - ADAPTIVE_SMALL_FACE_PX, 1.0)
    u_s = np.clip((face_px - ADAPTIVE_SMALL_FACE_PX) / denom, 0.0, 1.0)
    alpha_scale = 1.0 - (3.0 * (u_s ** 2) - 2.0 * (u_s ** 3))
    # Tiny far-shot faces (<= ADAPTIVE_SMALL_FACE_PX) have inflated discrete pixel-grid
    # Laplacian solely from low pixel count, not high resolution — only let sharpness
    # attenuate medium/large faces so far-shot faces receive full requested denoise.
    alpha_sharp = 1.0 - 0.70 * (1.0 - alpha_scale) * _smoothstep(sharpness, ADAPTIVE_SHARP_BLUR, ADAPTIVE_SHARP_CRISP)
    blur_rescue = ADAPTIVE_RESCUE_MAX * (
        1.0 - _smoothstep(sharpness, ADAPTIVE_RESCUE_BLUR_LO, ADAPTIVE_RESCUE_BLUR_HI)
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
    if r_cnt < 1 or r_cnt > REF_IMAGES_MAX_COUNT:
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images batch size {r_cnt} must be in [1, {REF_IMAGES_MAX_COUNT}]"
        )
    if h_r < 16 or h_r > REF_IMAGES_MAX_DIM or w_r < 16 or w_r > REF_IMAGES_MAX_DIM:
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images spatial size ({h_r}, {w_r}) must be in [16, {REF_IMAGES_MAX_DIM}]"
        )
    total_pixels = r_cnt * h_r * w_r
    if total_pixels > REF_IMAGES_MAX_TOTAL_PIXELS:
        raise ValueError(
            f"QuantFuncRegionRefine: ref_images total pixels {total_pixels} exceeds limit "
            f"{REF_IMAGES_MAX_TOTAL_PIXELS}"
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
    if free_vram_bytes is not None and int(free_vram_bytes) < LOW_VRAM_THRESHOLD_BYTES:
        chunk_budget = min(int(chunk_frames), LOW_VRAM_CHUNK_FRAMES)
    elif free_vram_bytes is not None and int(free_vram_bytes) < mid_vram_threshold:
        chunk_budget = min(int(chunk_frames), mid_vram_chunk_cap)
    elif free_vram_bytes is not None and int(free_vram_bytes) < high_vram_threshold:
        chunk_budget = min(int(chunk_frames), tight_high_vram_chunk_cap)
    else:
        chunk_budget = int(chunk_frames)

    q_min = max(0, math.ceil((MIN_OVERLAP_FRAMES - init_f) / p))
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


def _find_active_spans(alpha_arr, *, thresh=ADAPTIVE_SKIP_ALPHA, pad=4, merge_gap=16, frame_weights=None):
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
    pol = _refine_v2_policy()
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
    pol = _refine_v2_policy()
    base = int(base_canvas)
    min_canvas = 384 if int(spatial_compression) >= 16 else 320
    fpx = np.asarray(span_face_px, dtype=np.float32)
    alpha = np.asarray(span_alpha, dtype=np.float32)
    strong_mask = alpha >= 0.50
    active_mask = strong_mask if bool(np.any(strong_mask)) else (alpha >= ADAPTIVE_SKIP_ALPHA)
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
    pol = _refine_v2_policy()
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
    pol = _refine_v2_policy()
    p_period, p_init, _p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
    span_len = int(span_e) - int(span_s)
    if p_period <= 1 or span_len < 2 * p_period + p_init:
        return [{"span": (int(span_s), int(span_e)), "ov_start": None, "ov_len": 0, "role": "single", "use_p85": False}]

    sub_a = np.asarray(active_alpha[span_s:span_e], dtype=np.float32)
    vis = np.asarray(frame_weights[span_s:span_e], dtype=np.float32) > 1e-4
    act_mask = vis & (sub_a >= ADAPTIVE_SKIP_ALPHA)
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
        delta_sm = _smooth_reflect_1d(delta, COLOR_LOCK_SMOOTH_WINDOW)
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
            np.asarray(m_t, dtype=np.float32) if isinstance(m_t, np.ndarray) else _to_cpu_f32_contiguous(m_t)
        )
    delta_sm = _smooth_reflect_1d(delta, COLOR_LOCK_SMOOTH_WINDOW)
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
    if __package__:
        pkg_existing = sys.modules.get(f"{__package__}.{name}")
        if pkg_existing is not None:
            return pkg_existing
        try:
            return __import__(f"{__package__}.{name}", fromlist=[name])
        except Exception:  # noqa: BLE001
            pass
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    try:
        return __import__(name)
    except Exception:  # noqa: BLE001
        pass
    file_path = globals().get("__file__")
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
    return list(_FACE_ID_CONTROL_OPTIONS)


def _import_face_id_module():
    return _sibling_import("qf_face_id")


def _import_multigpu_modules():
    return _sibling_import("qf_multigpu"), _sibling_import("qf_engine")


def _enforce_multigpu_entitlement_direct(native, world_size, device_id=0, api_key_override=None):
    """Fail-closed section 8.7 multi-GPU entitlement probe when qf_engine helper is absent."""
    eff_world = int(world_size)
    if eff_world <= 1:
        return
    is_real_cdll = isinstance(native, ctypes.CDLL)
    qfc, _, _ = _import_qf_modules()
    if qfc is None:
        qfc = _import_qf_capi_fallback()
    if qfc is None:
        if is_real_cdll:
            raise RuntimeError("QuantFuncRegionRefine requires qf_capi for multi-GPU authorization")
        return
    ak = _sibling_import("qf_api_key")
    plat = "windows" if sys.platform == "win32" else ("darwin" if sys.platform == "darwin" else "linux")
    pkg_dir = os.path.dirname(os.path.abspath(__file__))

    def _emit_or_fmt_auth(detail):
        hint = f"bin/{plat}/config.json"
        if ak is not None and callable(getattr(ak, "format_license_auth_error", None)):
            return ak.format_license_auth_error(detail, keyfile_hint=hint, emit_event=True)
        return (
            f"QuantFunc API key or subscription missing/rejected: enter a valid key (qf_...) in the loader's "
            f"api_key field, set QUANTFUNC_API_KEY, update {hint}, or manage your account at "
            f"https://www.quantfunc.com/account ({detail})."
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
        raw_kf = os.environ.get("QF_NATIVE_KEYFILE", "").strip() or os.path.join(pkg_dir, "bin", plat, "config.json")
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
        acfg, auth_fn = qfc._bind_and_build_auth_config(
            native,
            server_url=eff_url,
            api_key=eff_key,
            cache_dir=eff_cache,
            device_id=max(0, int(device_id)),
            plugin_promo_code=eff_promo,
            engine_version_fn=None,
        )
        st_ac = int(auth_fn(ctypes.byref(acfg)))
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
    p = def_fn() if callable(def_fn) else qfc.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qfc.QFUpscaleTilePlanParams))
    if getattr(p, "struct_size", 0) == 0:
        p.struct_size = ctypes.sizeof(qfc.QFUpscaleTilePlanParams)
    out_tiles = ctypes.c_int32(0)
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
    p.out_num_tiles = ctypes.pointer(out_tiles)
    st = int(plan_fn(ctypes.byref(p)))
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


def _execute_span_inference(
    *,
    work_item,
    work_model,
    vae,
    adapter,
    positive,
    negative,
    native,
    use_v2_native,
    steps_i,
    denoise_f,
    cfg_f,
    adaptive_denoise,
    deshine_f,
    r_s_vae,
    chunk_i,
    overlap_i,
    chunk_spec,
    free_vram_bytes,
    flow_lock_env,
    exec_device_id,
    anchor_lat_cache=None,
    cancel_event=None,
):
    """Run crop + temporal chunk VAE/DiT + lighting lock + optional Flow Lock + ramp blend for one sub-span."""
    import torch  # noqa: PLC0415

    pol = _refine_v2_policy()
    seg_src = work_item["seg_src"]
    span_s, span_e = work_item["span"]
    span_len = span_e - span_s
    span_src_slice = seg_src[span_s:span_e]
    span_boxes = work_item["span_boxes"]
    span_rects = work_item["span_rects"]
    span_weights = np.ascontiguousarray(work_item["t_weights"][span_s:span_e], dtype=np.float32)
    t_rolls = work_item["t_rolls"]
    span_rolls = (
        np.ascontiguousarray(t_rolls[span_s:span_e], dtype=np.float32) if t_rolls is not None else None
    )
    span_alpha = work_item["alpha_arr"][span_s:span_e]
    alpha_arr = work_item["alpha_arr"]
    span_canvas_h = work_item["span_canvas_h"]
    span_canvas_w = work_item["span_canvas_w"]
    span_max_face_px = work_item["span_max_face_px"]
    eff_mode = work_item["eff_mode"]
    eff_steps = work_item["eff_steps"]
    matched_anchor = work_item["matched_anchor"]
    anchor_ndim = work_item["anchor_ndim"]
    single_ref_reuse = work_item["single_ref_reuse"]
    vlm_cond_override = work_item["vlm_cond_override"]
    strip_refs = work_item["strip_refs"]
    replace_refs = work_item["replace_refs"]
    clean_text_pos_override = work_item.get("clean_text_pos_override")
    clean_text_neg_override = work_item.get("clean_text_neg_override")
    use_p85 = work_item["use_p85"]
    span_seed = work_item["span_seed"]

    if (cancel_event is not None and cancel_event.is_set()) or _processing_interrupted():
        raise InterruptedError("QuantFuncRegionRefine: cancelled prior to crop")

    span_anchor = matched_anchor
    span_anchor_key = (
        (id(matched_anchor), span_canvas_h, span_canvas_w, id(vae), int(exec_device_id))
        if (matched_anchor is not None and anchor_ndim is not None and not single_ref_reuse and not strip_refs)
        else None
    )
    span_pre_anchor = (
        anchor_lat_cache.get(span_anchor_key)
        if (anchor_lat_cache is not None and span_anchor_key is not None)
        else None
    )
    if (
        span_pre_anchor is None
        and span_anchor is not None
        and (int(span_anchor.shape[0]) != span_canvas_h or int(span_anchor.shape[1]) != span_canvas_w)
    ):
        span_anchor = _resize_rgb_hwc(span_anchor, span_canvas_h, span_canvas_w)

    seg_src_cuda = work_item.get("seg_src_cuda")
    span_src_dev = (
        seg_src_cuda[span_s:span_e]
        if (seg_src_cuda is not None and _cached_dev_flags_support(native) is not False)
        else None
    )
    src_crops = _call_native_crop(
        native,
        span_src_dev if span_src_dev is not None else span_src_slice,
        span_boxes,
        span_rolls,
        canvas_h=span_canvas_h,
        canvas_w=span_canvas_w,
        pad_to_frames=0,
        use_v2=use_v2_native,
        out_to_dev=(span_src_dev is not None),
    )
    use_dev_crops = _is_cuda_tensor(src_crops)
    crop_buf_bytes = int(span_len) * int(span_canvas_h) * int(span_canvas_w) * 3 * 4
    if use_dev_crops and (
        free_vram_bytes is not None
        and int(free_vram_bytes) < crop_buf_bytes * 2 + int(pol.dev_stage_headroom_bytes)
    ):
        src_crops = _to_cpu_f32_contiguous(src_crops)
        use_dev_crops = False
    assembled = _alloc_cuda_f32_like(src_crops, src_crops.shape) if use_dev_crops else np.empty_like(src_crops)
    frame_ran_diff = np.zeros(span_len, dtype=bool)
    span_chunks = _plan_temporal_chunks(
        span_len, chunk_i, overlap_i, chunk_spec, free_vram_bytes=free_vram_bytes
    )
    p_period, _p_init, p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
    span_lat_base = (span_s // p_period) * p_lat if p_period > 1 else 0
    prev_e = 0

    for chunk_idx, (cw_s, cw_e, local_lat_offset) in enumerate(span_chunks):
        if (cancel_event is not None and cancel_event.is_set()) or _processing_interrupted():
            raise InterruptedError("QuantFuncRegionRefine: cancelled during chunk loop")
        chunk_len = cw_e - cw_s
        w_s = span_s + cw_s
        w_e = span_s + cw_e
        t_lat_offset = span_lat_base + local_lat_offset
        if use_p85:
            chunk_vis = (span_weights[cw_s:cw_e] > 1e-4)
            chunk_alphas = alpha_arr[w_s:w_e][chunk_vis] if bool(np.any(chunk_vis)) else alpha_arr[w_s:w_e]
            alpha_chunk = float(np.percentile(chunk_alphas, pol.zoom_alpha_percentile)) if adaptive_denoise else 1.0
        else:
            alpha_chunk = float(np.max(alpha_arr[w_s:w_e])) if adaptive_denoise else 1.0

        explicit_redraw = (str(work_item.get("refine_mode", "")) == "redraw")
        skip_chunk = (
            (adaptive_denoise and not explicit_redraw and (
                alpha_chunk < ADAPTIVE_SKIP_ALPHA or denoise_f * alpha_chunk < 0.02
            ))
            or (explicit_redraw and not bool(np.any(span_weights[cw_s:cw_e] > 1e-4)))
        )
        if skip_chunk:
            chunk_refined = src_crops[cw_s:cw_e]
        else:
            frame_ran_diff[cw_s:cw_e] = True
            if span_pre_anchor is None and span_anchor_key is not None:
                span_pre_anchor = _encode_anchor_latent(vae, span_anchor, target_ndim=anchor_ndim)
                if span_pre_anchor is not None and anchor_lat_cache is not None:
                    anchor_lat_cache[span_anchor_key] = span_pre_anchor
            if eff_mode == "redraw":
                base_d = denoise_f * alpha_chunk if adaptive_denoise else denoise_f
                chunk_denoise = max(pol.redraw_denoise_floor, base_d)
                rs_eff = max(1, int(r_s_vae))
                lat_h = max(1, span_canvas_h // rs_eff)
                lat_w = max(1, span_canvas_w // rs_eff)
                _rt_eff = max(1, int(chunk_spec[0])) if int(chunk_spec[0]) > 1 else 1
                chunk_rects = list(span_rects[cw_s:cw_e])
                pad_n = int(chunk_len)
                align_fn = getattr(adapter, "align_geometry", None)
                if callable(align_fn):
                    aligned_geom = align_fn(work_model, vae, span_canvas_h, chunk_len)
                    if isinstance(aligned_geom, (tuple, list)) and len(aligned_geom) >= 3:
                        pad_n = max(int(chunk_len), int(aligned_geom[2]))
                if chunk_rects and pad_n > len(chunk_rects):
                    chunk_rects.extend([chunk_rects[-1]] * (pad_n - len(chunk_rects)))
                chunk_repaint = _build_repaint_latent_mask(chunk_rects, lat_h, lat_w, target_frames=pad_n)
            else:
                chunk_denoise = max(0.04, denoise_f * alpha_chunk) if adaptive_denoise else denoise_f
                chunk_repaint = None

            chunk_t = (
                _ensure_cuda_f32_contiguous(src_crops[cw_s:cw_e])
                if use_dev_crops
                else torch.from_numpy(np.ascontiguousarray(src_crops[cw_s:cw_e], dtype=np.float32))
            )
            extra_kw = {}
            if span_pre_anchor is not None:
                extra_kw["preencoded_anchor_lat"] = span_pre_anchor
            try:
                sig_p = inspect.signature(adapter.refine_crop_sequence).parameters
                if "vlm_cond_override" in sig_p and vlm_cond_override is not None:
                    extra_kw["vlm_cond_override"] = vlm_cond_override
                if "single_ref_reuse" in sig_p and single_ref_reuse:
                    extra_kw["single_ref_reuse"] = True
                if "strip_refs" in sig_p and strip_refs:
                    extra_kw["strip_refs"] = True
                if "replace_refs" in sig_p and replace_refs:
                    extra_kw["replace_refs"] = True
                if "clean_text_pos_override" in sig_p and clean_text_pos_override is not None:
                    extra_kw["clean_text_pos_override"] = clean_text_pos_override
                if "clean_text_neg_override" in sig_p and clean_text_neg_override is not None:
                    extra_kw["clean_text_neg_override"] = clean_text_neg_override
                if "repaint_mask" in sig_p and chunk_repaint is not None:
                    extra_kw["repaint_mask"] = chunk_repaint
                if "refine_mode" in sig_p:
                    extra_kw["refine_mode"] = eff_mode
            except (TypeError, ValueError):
                pass

            refined_t = adapter.refine_crop_sequence(
                work_model,
                vae,
                chunk_t,
                positive,
                negative,
                num_frames=chunk_len,
                steps=eff_steps,
                denoise=chunk_denoise,
                cfg=cfg_f,
                seed=span_seed,
                anchor_crop=span_anchor,
                latent_frame_offset=t_lat_offset,
                **extra_kw,
            )
            if use_dev_crops:
                ref_slice = refined_t[:chunk_len, ..., :3].detach()
                if not _is_cuda_tensor(ref_slice) or ref_slice.device != assembled.device:
                    ref_slice = ref_slice.to(device=assembled.device, dtype=torch.float32)
                elif ref_slice.dtype != torch.float32:
                    ref_slice = ref_slice.to(dtype=torch.float32)
                chunk_refined = ref_slice.clamp(0.0, 1.0).contiguous()
                if not _all_finite_buf(chunk_refined):
                    raise RuntimeError("QuantFuncRegionRefine: refined crops contain non-finite values")
                if tuple(int(d) for d in chunk_refined.shape[1:3]) != tuple(int(d) for d in assembled.shape[1:3]):
                    import torch.nn.functional as f_nn  # noqa: PLC0415

                    tgt_h, tgt_w = int(assembled.shape[1]), int(assembled.shape[2])
                    ref_nchw = chunk_refined.permute(0, 3, 1, 2).contiguous()
                    chunk_refined = (
                        f_nn.interpolate(ref_nchw, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
                        .permute(0, 2, 3, 1)
                        .clamp(0.0, 1.0)
                        .contiguous()
                    )
            else:
                chunk_refined = np.ascontiguousarray(
                    refined_t[:chunk_len, ..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy(),
                    dtype=np.float32,
                )
                if not np.all(np.isfinite(chunk_refined)):
                    raise RuntimeError("QuantFuncRegionRefine: refined crops contain non-finite values")
                if chunk_refined.shape[1:3] != assembled.shape[1:3]:
                    import torch.nn.functional as f_nn  # noqa: PLC0415

                    tgt_h, tgt_w = int(assembled.shape[1]), int(assembled.shape[2])
                    ref_nchw = torch.from_numpy(chunk_refined).permute(0, 3, 1, 2).contiguous()
                    resized_nhwc = (
                        f_nn.interpolate(ref_nchw, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
                        .permute(0, 2, 3, 1)
                        .clamp(0.0, 1.0)
                    )
                    chunk_refined = np.ascontiguousarray(resized_nhwc.numpy(), dtype=np.float32)
            del chunk_t, refined_t

        if chunk_idx == 0:
            assembled[cw_s:cw_e] = chunk_refined
        else:
            ov = prev_e - cw_s
            if ov > 0:
                k_idx = np.arange(ov, dtype=np.float32)
                w_cos_np = (0.5 * (1.0 - np.cos(math.pi * (k_idx + 0.5) / float(ov)))).reshape(ov, 1, 1, 1)
                if use_dev_crops:
                    w_cos = torch.from_numpy(w_cos_np).to(device=assembled.device, dtype=torch.float32)
                    assembled[cw_s:prev_e] = (1.0 - w_cos) * assembled[cw_s:prev_e] + w_cos * chunk_refined[:ov]
                else:
                    assembled[cw_s:prev_e] = (1.0 - w_cos_np) * assembled[cw_s:prev_e] + w_cos_np * chunk_refined[:ov]
                if cw_e > prev_e:
                    assembled[prev_e:cw_e] = chunk_refined[ov:]
            else:
                assembled[cw_s:cw_e] = chunk_refined
        prev_e = cw_e

    if span_len >= 2:
        assembled = _apply_low_freq_lighting_lock(assembled, src_crops, span_rects)

    flow_on, flow_host = _should_enable_flow_lock(span_len, eff_mode, span_boxes, flow_lock_env, native)
    if flow_on and bool(np.any(frame_ran_diff)):
        flow_out = _call_native_flow_lock(
            native,
            src_crops,
            assembled,
            span_weights,
            device_id=exec_device_id,
            force_host=flow_host,
        )
        if use_dev_crops and isinstance(flow_out, np.ndarray):
            assembled = torch.from_numpy(flow_out).to(device=src_crops.device, dtype=torch.float32)
        else:
            assembled = flow_out

    if eff_mode != "redraw" and span_max_face_px < 80.0 and bool(np.any(frame_ran_diff)):
        if bool(np.all(frame_ran_diff)):
            assembled = _apply_mild_unsharp_3x3(assembled, strength=0.15)
        elif use_dev_crops:
            mask_idx = torch.as_tensor(frame_ran_diff, device=assembled.device, dtype=torch.bool)
            assembled[mask_idx] = _apply_mild_unsharp_3x3(assembled[mask_idx], strength=0.15)
        else:
            assembled[frame_ran_diff] = _apply_mild_unsharp_3x3(assembled[frame_ran_diff], strength=0.15)

    _maybe_dump_pre_stitch_frame(assembled, work_item)

    if adaptive_denoise and str(work_item.get("refine_mode", "")) != "redraw":
        if deshine_f == 0.0:
            m_blend_1d = _smoothstep(span_alpha, ADAPTIVE_SKIP_ALPHA, ADAPTIVE_STITCH_RAMP_TOP).astype(
                np.float32, copy=False
            )
            m_blend_1d[~frame_ran_diff] = 0.0
            blended_out = assembled if use_dev_crops else np.ascontiguousarray(assembled, dtype=np.float32)
            stitch_weights = np.ascontiguousarray(span_weights * m_blend_1d, dtype=np.float32)
        else:
            m_blend = _smoothstep(span_alpha, 0.0, ADAPTIVE_STITCH_RAMP_TOP).reshape(span_len, 1, 1, 1)
            if use_dev_crops:
                m_blend_t = torch.from_numpy(np.ascontiguousarray(m_blend, dtype=np.float32)).to(
                    device=assembled.device, dtype=torch.float32
                )
                blended_out = ((1.0 - m_blend_t) * src_crops + m_blend_t * assembled).clamp(0.0, 1.0).contiguous()
            else:
                blended_out = np.ascontiguousarray(
                    np.clip((1.0 - m_blend) * src_crops + m_blend * assembled, 0.0, 1.0),
                    dtype=np.float32,
                )
            stitch_weights = span_weights
    else:
        blended_out = assembled if use_dev_crops else np.ascontiguousarray(assembled, dtype=np.float32)
        stitch_weights = span_weights

    return {
        "blended_np": blended_out,
        "stitch_weights": stitch_weights,
        "span_boxes": span_boxes,
        "span_rects": span_rects,
        "span_rolls": span_rolls,
        "span_kpts": work_item["span_kpts"],
    }


class QuantFuncRegionRefine:
    """Universal standalone cross-model region refinement node consuming QF_REGION_TRACK (v1/v2)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Input video frames or image batch [N, H, W, C] (RGBA alpha is preserved losslessly)."},
                ),
                "region_track": (
                    "QF_REGION_TRACK",
                    {"tooltip": "Region track (single-shot v1 or multi-shot v2) from QuantFuncFaceDetect."},
                ),
                "model": (
                    "MODEL",
                    {"tooltip": "Already-loaded video or image diffusion MODEL used to refine each tracked region."},
                ),
                "vae": (
                    "VAE",
                    {"tooltip": "Already-loaded VAE matching the model."},
                ),
                "positive": (
                    "CONDITIONING",
                    {"tooltip": "Workflow positive conditioning reused directly without re-running the text encoder."},
                ),
            },
            "optional": {
                "negative": (
                    "CONDITIONING",
                    {"tooltip": "Optional negative conditioning (used when cfg > 1.0)."},
                ),
                "ref_images": (
                    "IMAGE",
                    {"tooltip": "Optional close-up reference image batch [R, H, W, C] (R<=8) for identity anchoring."},
                ),
                "canvas_size": (
                    "INT",
                    {
                        "default": 512,
                        "min": 256,
                        "max": 1024,
                        "step": 64,
                        "tooltip": "Square close-up canvas size in pixels (auto-aligned upward to model/VAE grid).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 12,
                        "step": 1,
                        "tooltip": "Low-denoise refinement steps (0 = zero-diffusion specular de-shine only).",
                    },
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 0.85,
                        "step": 0.02,
                        "tooltip": "Base refinement strength on cropped regions (modulated by adaptive_denoise when enabled).",
                    },
                ),
                "de_shine": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Optional zero-step dichromatic specular de-shine strength inside the region mask.",
                    },
                ),
                "color_match": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Weighted local mean/std color matching strength inside the stitched region.",
                    },
                ),
                "mask_mode": (
                    list(MASK_MODES),
                    {
                        "default": "face_ellipse",
                        "tooltip": "Feathered blend mask shape for stitching refined crops back onto frames.",
                    },
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 12.0,
                        "step": 0.1,
                        "tooltip": "Classifier-free guidance scale during region refinement.",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": "Deterministic base seed for region refinement sampling.",
                    },
                ),
                "adaptive_denoise": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Scale- and sharpness-adaptive denoise ramp; skips already crisp close-ups automatically.",
                    },
                ),
                "identity_anchor": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Matches external ref_images or same-video close-ups as identity anchors without cross-person swapping.",
                    },
                ),
                "chunk_frames": (
                    "INT",
                    {
                        "default": DEFAULT_CHUNK_FRAMES,
                        "min": 17,
                        "max": MAX_CHUNK_FRAMES,
                        "step": 1,
                        "tooltip": "Temporal chunk budget in frames (auto-aligned to each video model's native temporal period).",
                    },
                ),
                "overlap_frames": (
                    "INT",
                    {
                        "default": DEFAULT_OVERLAP_FRAMES,
                        "min": MIN_OVERLAP_FRAMES,
                        "max": 64,
                        "step": 1,
                        "tooltip": "Temporal overlap budget in frames for smooth chunk blending (must be < chunk_frames).",
                    },
                ),
                "clip": (
                    "CLIP",
                    {
                        "tooltip": (
                            "Optional workflow CLIPLoader output reused on-demand in <48px redraw mode "
                            "to encode aligned <Picture 1> vision tokens (zero duplicate loader)."
                        ),
                    },
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": (
                            "Optional QuantFuncMultiGPUConfig for Layer-A Track-Parallel / Layer-B StageSplit "
                            "execution (zero overhead when disconnected or world==1)."
                        ),
                    },
                ),
                "refine_mode": (
                    list(REFINE_MODES),
                    {
                        "default": "auto",
                        "tooltip": (
                            "Refinement mode: 'auto' keeps fast 2-step 384/320 refine on >=48px faces and switches to "
                            "4-step RePaint redraw (>=512 canvas) on <48px faces; 'refine'/'redraw' force selection."
                        ),
                    },
                ),
                "face_id_model": (
                    _face_id_model_choices(),
                    {
                        "default": "auto",
                        "tooltip": (
                            "Identity matching mode or local ONNX (ComfyUI/models/insightface/): "
                            "'auto' (w600k_mbf.onnx + 256-D OKLab Torso fallback), 'left_to_right', "
                            "'by_track_order', or 'off'. InsightFace code is MIT, while default "
                            "pretrained w600k_mbf.onnx weights are strictly Non-Commercial Research Only; "
                            "for commercial use, obtain upstream licensing, substitute licensed weights, "
                            "or use the built-in 256-D OKLab Torso / order modes."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "refine"
    CATEGORY = "image/postprocessing"
    DESCRIPTION = (
        "Standalone region refinement node across video and image models using the workflow's "
        "loaded MODEL, VAE, and conditioning, with multi-shot isolation, adaptive denoise, "
        "5-layer identity anchoring, Zoom Alpha native-period splitting, Flow Lock, and multi-GPU execution."
    )

    def refine(
        self,
        images,
        region_track,
        model,
        vae,
        positive,
        negative=None,
        ref_images=None,
        canvas_size=512,
        steps=2,
        denoise=0.35,
        de_shine=0.0,
        color_match=0.85,
        mask_mode="face_ellipse",
        cfg=1.0,
        seed=0,
        adaptive_denoise=True,
        identity_anchor=True,
        chunk_frames=DEFAULT_CHUNK_FRAMES,
        overlap_frames=DEFAULT_OVERLAP_FRAMES,
        clip=None,
        parallel_config=None,
        refine_mode="auto",
        face_id_model="auto",
    ):
        # Validate optional ref_images strictly before any copy or model work (DoS/OOM guard).
        ref_arr = _validate_ref_images_tensor(ref_images) if ref_images is not None else None

        if region_track is None:
            raise ValueError(
                "QuantFuncRegionRefine: region_track is required (wire QuantFuncFaceDetect -> region_track)."
            )

        canvas_i = _validate_scalar_range(canvas_size, "canvas_size", 256, 1024, as_int=True)
        steps_i = _validate_scalar_range(steps, "steps", 0, 12, as_int=True)
        denoise_f = _validate_scalar_range(denoise, "denoise", 0.0, 0.85, as_int=False)
        deshine_f = _validate_scalar_range(de_shine, "de_shine", 0.0, 1.0, as_int=False)
        cmatch_f = _validate_scalar_range(color_match, "color_match", 0.0, 1.0, as_int=False)
        cfg_f = _validate_scalar_range(cfg, "cfg", 1.0, 12.0, as_int=False)
        seed_i = _validate_scalar_range(seed, "seed", 0, 0xFFFFFFFFFFFFFFFF, as_int=True)
        chunk_i = _validate_scalar_range(chunk_frames, "chunk_frames", 17, MAX_CHUNK_FRAMES, as_int=True)
        overlap_i = _validate_scalar_range(overlap_frames, "overlap_frames", MIN_OVERLAP_FRAMES, 64, as_int=True)
        if overlap_i >= chunk_i:
            raise ValueError(
                f"QuantFuncRegionRefine: overlap_frames={overlap_i} must be strictly less than "
                f"chunk_frames={chunk_i}"
            )
        if not isinstance(adaptive_denoise, bool):
            raise ValueError(
                f"QuantFuncRegionRefine: adaptive_denoise must be bool, got {type(adaptive_denoise).__name__}"
            )
        if not isinstance(identity_anchor, bool):
            raise ValueError(
                f"QuantFuncRegionRefine: identity_anchor must be bool, got {type(identity_anchor).__name__}"
            )
        if not isinstance(mask_mode, str) or mask_mode not in MASK_MODES:
            raise ValueError(
                f"QuantFuncRegionRefine: mask_mode must be one of {list(MASK_MODES)}, got {mask_mode!r}"
            )
        if not isinstance(refine_mode, str) or refine_mode not in REFINE_MODES:
            raise ValueError(
                f"QuantFuncRegionRefine: refine_mode must be one of {list(REFINE_MODES)}, got {refine_mode!r}"
            )
        qfid_mod = _import_face_id_module()
        if not isinstance(face_id_model, str) or not face_id_model.strip():
            raise ValueError(f"QuantFuncRegionRefine: face_id_model must be a non-empty string, got {face_id_model!r}")
        if face_id_model not in _FACE_ID_CONTROL_OPTIONS:
            if qfid_mod is not None and callable(getattr(qfid_mod, "validate_face_id_model_name", None)):
                qfid_mod.validate_face_id_model_name(face_id_model)
            else:
                raise ValueError(
                    f"QuantFuncRegionRefine: unsupported face_id_model={face_id_model!r} without qf_face_id module"
                )

        # Layer C multi-GPU validation & fail-closed guards (zero overhead when world==1 / None).
        qfm_mod, qfe_mod = _import_multigpu_modules()
        norm_parallel = None
        if parallel_config is not None and qfm_mod is not None:
            norm_parallel = qfm_mod.normalize_parallel_config(parallel_config)

        model_par = _extract_model_parallel_meta(model)
        mod_devs = model_par.get("devices")
        req_devs = list(norm_parallel["devices"]) if (norm_parallel is not None and norm_parallel.get("devices")) else None

        if req_devs is not None and mod_devs is not None and len(mod_devs) >= 1 and set(req_devs) != set(mod_devs):
            if len(req_devs) >= 2 or len(mod_devs) >= 2:
                raise RuntimeError(
                    f"QuantFuncRegionRefine: parallel_config devices {req_devs!r} conflict with loaded model "
                    f"device pool {mod_devs!r}; refusing to silently load duplicate model weights."
                )

        disable_mgpu = os.environ.get("QF_ENHANCE_DISABLE_MULTIGPU", "0").strip() == "1"
        if disable_mgpu:
            eff_devices = []
        elif req_devs is not None:
            eff_devices = list(req_devs)
        elif mod_devs is not None and len(mod_devs) >= 2:
            eff_devices = list(mod_devs)
        else:
            eff_devices = []

        if len(eff_devices) >= 2 and qfm_mod is not None:
            qfm_mod.refuse_heterogeneous_devices(eff_devices)

        import torch  # noqa: PLC0415

        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError(
                f"QuantFuncRegionRefine: images must be a 4D torch.Tensor [N, H, W, C], "
                f"got {type(images).__name__}"
            )
        n_frames, src_h, src_w, channels = (int(d) for d in images.shape)
        if n_frames < 1 or src_h < 16 or src_w < 16 or channels not in (3, 4):
            raise ValueError(
                f"QuantFuncRegionRefine: invalid images shape {tuple(images.shape)} "
                f"(expected N>=1, H>=16, W>=16, C in {{3, 4}})"
            )

        total_tracks, segments = _validate_region_track(
            region_track, num_frames=n_frames, src_width=src_w, src_height=src_h
        )
        if total_tracks == 0:
            return (images,)

        # Require native engine API before allocating or running model stages.
        native = _require_enhance_lib()
        use_v2_native = _engine_supports_enhance_v2(native)
        if len(eff_devices) >= 2 and qfm_mod is not None and qfe_mod is not None and callable(getattr(qfe_mod, "engine_version_tuple", None)):
            eng_ver = qfe_mod.engine_version_tuple(native)
            if eng_ver is not None:
                qfm_mod.assert_multigpu_engine_version(eng_ver)

        orig_device = images.device
        orig_dtype = images.dtype
        src_rgb_f32 = np.ascontiguousarray(
            images[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy(),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(src_rgb_f32)):
            raise ValueError("QuantFuncRegionRefine: input images contain NaN or Inf values")

        run_diffusion = steps_i > 0 and denoise_f > 0.0

        # Precompute per-track scale, sharpness, adaptive alpha, and diffusion eligibility (pure NumPy).
        track_meta = {}
        any_needs_diffusion = False
        for seg_idx, seg in enumerate(segments):
            if seg["num_tracks"] == 0:
                continue
            s, e = seg["frame_start"], seg["frame_end"]
            seg_src = src_rgb_f32[s:e]
            seg_len = e - s
            for t_idx in range(seg["num_tracks"]):
                t_boxes = seg["crop_boxes"][t_idx]
                t_rects = seg["region_rects_norm"][t_idx]
                t_weights = seg["frame_weights"][t_idx]
                t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                face_px, sharpness, alpha = _compute_adaptive_alpha(
                    seg_src, t_boxes, t_rects, src_h=src_h, src_w=src_w, frame_weights=t_weights
                )
                vis_mask = (np.asarray(t_weights, dtype=np.float32) > 1e-4).astype(np.float32)
                explicit_redraw = (str(refine_mode) == "redraw")
                if not adaptive_denoise or explicit_redraw:
                    alpha_eff = vis_mask
                else:
                    alpha_eff = np.ascontiguousarray(alpha * vis_mask, dtype=np.float32)
                max_alpha = float(np.max(alpha_eff)) if seg_len > 0 else 0.0
                needs_diff = bool(
                    run_diffusion
                    and (
                        ((not adaptive_denoise or explicit_redraw) and bool(np.any(vis_mask > 0.0)))
                        or (adaptive_denoise and max_alpha >= ADAPTIVE_SKIP_ALPHA and denoise_f * max_alpha >= 0.02)
                    )
                )
                if needs_diff:
                    any_needs_diffusion = True
                roll_pen = (
                    np.maximum(0.2, 1.0 - np.abs(t_rolls) / 0.6)
                    if t_rolls is not None
                    else np.ones(seg_len, dtype=np.float32)
                )
                q_score = (face_px ** 2) * np.sqrt(np.maximum(sharpness, 1e-4)) * t_weights * roll_pen
                t_star = int(np.argmax(q_score)) if seg_len > 0 else 0
                track_meta[(seg_idx, t_idx)] = {
                    "face_px": face_px,
                    "sharpness": sharpness,
                    "alpha": alpha_eff,
                    "needs_diff": needs_diff,
                    "t_star": t_star,
                }

        # Zero-copy early exit when every track is crisp/skipped and de_shine is off.
        if not any_needs_diffusion and run_diffusion and deshine_f <= 0.0:
            return (images,)

        pol = _refine_v2_policy()
        free_vram_bytes = _query_free_vram_bytes()
        frame_bytes_f32 = int(n_frames) * int(src_h) * int(src_w) * 3 * 4
        use_cuda_out = bool(
            _is_cuda_tensor(images)
            and len(eff_devices) <= 1
            and _resolve_enhance_gpu_env() != "host"
            and _cached_dev_flags_support(native) is not False
            and (
                free_vram_bytes is None
                or int(free_vram_bytes) >= frame_bytes_f32 + int(pol.dev_stage_headroom_bytes)
            )
        )
        src_cuda_f32 = _ensure_cuda_f32_contiguous(images[..., :3]) if use_cuda_out else None

        out_buf_f32 = None

        def _ensure_out_buf():
            nonlocal out_buf_f32
            if out_buf_f32 is None:
                if src_cuda_f32 is not None and _cached_dev_flags_support(native) is not False:
                    out_buf_f32 = src_cuda_f32.clone().contiguous()
                else:
                    out_buf_f32 = np.array(src_rgb_f32, dtype=np.float32, copy=True, order="C")
            return out_buf_f32

        flow_lock_env = _resolve_flow_lock_env()
        vlm_env = os.environ.get("QF_ENHANCE_REF_VLM_ENCODE", "auto").strip().lower()

        modified = False
        if any_needs_diffusion:
            adapter = select_refine_adapter(model, vae, n_frames)
            canvas_h, canvas_w, _ = adapter.align_geometry(model, vae, canvas_i, n_frames)
            _r_t_vae, r_s_vae = probe_vae_compression(vae, model)
            chunk_spec = adapter.temporal_chunk_spec(model, vae)

            det_name = None
            raw_meta = region_track.get("meta")
            if isinstance(raw_meta, dict) and isinstance(raw_meta.get("detector"), str):
                det_name = raw_meta.get("detector")

            inner_m = _inner_model(model)
            is_h3_ref_family = isinstance(adapter, MiniMaxH3RefineAdapter) or (
                isinstance(adapter, Image2DRefineAdapter)
                and adapter._family_id(inner_m) == "minimax_h3_image"
            )
            is_fl2va_trunk = _is_minimax_h3_fl2va_trunk(model, positive) if is_h3_ref_family else False
            all_up_refs, up_img_refs = _extract_upstream_minimax_refs(positive)
            upstream_single_ref_only = len(all_up_refs) == 1 and len(up_img_refs) == 1

            # 5-layer identity matching via qf_face_id (handles group photos, multi-angle banks,
            # 256-D Torso + ArcFace Hungarian, 0 ms single-ref reuse bypass, and >=64px self-anchoring).
            id_matches = {}
            id_stats = {"num_banks": 0}
            if identity_anchor and qfid_mod is not None:
                tracks_for_id = []
                for seg_idx, seg in enumerate(segments):
                    if seg["num_tracks"] == 0:
                        continue
                    s, e = seg["frame_start"], seg["frame_end"]
                    seg_src = src_rgb_f32[s:e]
                    seg_kpts = seg.get("kpts_norm")
                    for t_idx in range(seg["num_tracks"]):
                        tm = track_meta[(seg_idx, t_idx)]
                        tracks_for_id.append({
                            "key": (seg_idx, t_idx),
                            "seg_src": seg_src,
                            "crop_boxes": seg["crop_boxes"][t_idx],
                            "region_rects_norm": seg["region_rects_norm"][t_idx],
                            "frame_weights": seg["frame_weights"][t_idx],
                            "face_px": tm["face_px"],
                            "sharpness": tm["sharpness"],
                            "kpts_norm": seg_kpts[t_idx] if seg_kpts is not None else None,
                            "t_star": tm["t_star"],
                        })
                if tracks_for_id:
                    id_res = qfid_mod.match_tracks_to_references(
                        tracks=tracks_for_id,
                        ref_arr=ref_arr,
                        face_id_model=face_id_model,
                        identity_anchor=identity_anchor,
                        canvas_h=canvas_h,
                        canvas_w=canvas_w,
                        detector_name=det_name,
                        upstream_single_ref_only=upstream_single_ref_only,
                    )
                    id_matches = id_res.get("matches", {})
                    id_stats = id_res.get("stats", {"num_banks": 0})

            anchor_lat_cache = {}
            try:
                with _temporary_dense_model(model) as work_model:
                    # 1) Build canonical sub-span work items & collect de-shine-only tracks
                    work_items = []
                    vlm_cond_cache = {}
                    clean_text_cond_cache = {}
                    anchor_ndim_base = adapter.anchor_latent_ndim(work_model)

                    for seg_idx, seg in enumerate(segments):
                        if seg["num_tracks"] == 0:
                            continue
                        s, e = seg["frame_start"], seg["frame_end"]
                        seg_len = e - s
                        sf_head, sf_tail = _compute_segment_seam_fade(seg)
                        seg_src = src_rgb_f32[s:e]
                        seg_src_cuda = (
                            src_cuda_f32[s:e]
                            if (src_cuda_f32 is not None and _cached_dev_flags_support(native) is not False)
                            else None
                        )
                        p_period, _p_init, _p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
                        seg_kpts = seg.get("kpts_norm")

                        for t_idx in range(seg["num_tracks"]):
                            tm = track_meta[(seg_idx, t_idx)]
                            t_boxes = seg["crop_boxes"][t_idx]
                            t_rects = seg["region_rects_norm"][t_idx]
                            t_weights = seg["frame_weights"][t_idx]
                            t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                            t_kpts = seg_kpts[t_idx] if seg_kpts is not None else None

                            if not tm["needs_diff"]:
                                if deshine_f == 0.0:
                                    continue
                                deshine_src = (
                                    seg_src_cuda
                                    if (seg_src_cuda is not None and _cached_dev_flags_support(native) is not False)
                                    else seg_src
                                )
                                crops_np = _call_native_crop(
                                    native,
                                    deshine_src,
                                    t_boxes,
                                    t_rolls,
                                    canvas_h=canvas_h,
                                    canvas_w=canvas_w,
                                    pad_to_frames=0,
                                    use_v2=use_v2_native,
                                    out_to_dev=_is_cuda_tensor(deshine_src),
                                )
                                _call_native_stitch_inplace(
                                    native,
                                    _ensure_out_buf()[s:e],
                                    crops_np[:seg_len] if _is_cuda_tensor(crops_np) else np.ascontiguousarray(crops_np[:seg_len], dtype=np.float32),
                                    t_boxes,
                                    t_rects,
                                    t_weights,
                                    t_rolls,
                                    mask_mode=mask_mode,
                                    color_match=cmatch_f,
                                    de_shine=deshine_f,
                                    seam_fade_head=sf_head,
                                    seam_fade_tail=sf_tail,
                                    kpts_norm=t_kpts,
                                    use_v2=use_v2_native,
                                )
                                modified = True
                                continue

                            id_entry = id_matches.get((seg_idx, t_idx), {})
                            matched_anchor = id_entry.get("anchor_crop") if identity_anchor else None
                            matched_ext = bool(id_entry.get("matched_external", False))
                            single_ref_reuse = bool(id_entry.get("single_ref_reuse", False))
                            bank_id = id_entry.get("bank_id")
                            strip_refs = bool(
                                is_h3_ref_family
                                and identity_anchor
                                and not matched_ext
                                and (len(all_up_refs) > 0 or ref_arr is not None)
                                and id_stats.get("num_banks", 0) >= 1
                            )
                            replace_refs = bool(is_h3_ref_family and matched_ext)

                            alpha_arr = tm["alpha"]
                            active_alpha = np.ascontiguousarray(
                                alpha_arr * (np.asarray(t_weights, dtype=np.float32) > 1e-4).astype(np.float32),
                                dtype=np.float32,
                            )
                            face_px_arr = tm["face_px"]
                            if adaptive_denoise and (
                                active_alpha.size == 0 or float(np.max(active_alpha)) < ADAPTIVE_SKIP_ALPHA
                            ):
                                continue
                            if adaptive_denoise and deshine_f <= 1e-6:
                                active_spans = _find_active_spans(
                                    active_alpha,
                                    thresh=ADAPTIVE_SKIP_ALPHA,
                                    pad=4,
                                    merge_gap=16,
                                    frame_weights=t_weights,
                                )
                                if (
                                    len(active_spans) > 1
                                    and chunk_i >= 129
                                    and p_period > 1
                                    and (free_vram_bytes is None or int(free_vram_bytes) >= 22 * 1024**3)
                                ):
                                    eff_chunk_len, _ = _effective_temporal_chunk_len(
                                        chunk_i, overlap_i, chunk_spec, free_vram_bytes=free_vram_bytes
                                    )
                                    active_spans = _coalesce_visible_spans(
                                        active_spans,
                                        max_merged_len=eff_chunk_len,
                                        frame_weights=t_weights,
                                    )
                            else:
                                active_spans = [(0, seg_len)]
                            if not active_spans:
                                continue

                            # Expand Zoom-Alpha push-in/pull-out spans aligned to model period with p_init overlap.
                            expanded_spans = []
                            for raw_s, raw_e in active_spans:
                                if adaptive_denoise:
                                    parts = _split_zoom_alpha_span(raw_s, raw_e, active_alpha, t_weights, chunk_spec)
                                else:
                                    parts = [{"span": (raw_s, raw_e), "ov_start": None, "ov_len": 0, "role": "single", "use_p85": False}]
                                zoom_gid = (seg_idx, t_idx, raw_s, raw_e) if len(parts) > 1 else None
                                for part in parts:
                                    part["zoom_gid"] = zoom_gid
                                    expanded_spans.append(part)

                            track_seed = (seed_i + (seg_idx * 31 + t_idx) * 1009) & 0xFFFFFFFFFFFFFFFF
                            anchor_ndim = anchor_ndim_base if (matched_anchor is not None and not strip_refs) else None

                            for sub_idx, sp_desc in enumerate(expanded_spans):
                                span_s, span_e = sp_desc["span"]
                                span_alpha = active_alpha[span_s:span_e]
                                span_face_px = face_px_arr[span_s:span_e]
                                span_canvas_req, span_max_face_px = _resolve_span_canvas_size(
                                    canvas_i,
                                    span_face_px,
                                    span_alpha,
                                    adaptive_denoise=adaptive_denoise,
                                    spatial_compression=r_s_vae,
                                    refine_mode=refine_mode,
                                )
                                eff_mode = _resolve_span_mode(refine_mode, span_max_face_px)
                                span_len = span_e - span_s
                                span_canvas_h, span_canvas_w, _ = adapter.align_geometry(
                                    model, vae, span_canvas_req, span_len
                                )
                                eff_steps = max(steps_i, pol.redraw_steps_floor) if eff_mode == "redraw" else steps_i

                                span_boxes = np.ascontiguousarray(t_boxes[span_s:span_e], dtype=np.float32)
                                span_rects = np.ascontiguousarray(t_rects[span_s:span_e], dtype=np.float32)
                                span_kpts = (
                                    np.ascontiguousarray(t_kpts[span_s:span_e], dtype=np.float32)
                                    if t_kpts is not None
                                    else None
                                )
                                if eff_mode == "redraw":
                                    span_boxes, span_rects, span_kpts = _tighten_small_face_crop_geometry(
                                        span_boxes, span_rects, span_kpts
                                    )

                                # Pre-encode VLM <Picture 1> ONCE per unique matched external bank_id on main thread.
                                vlm_override = None
                                should_vlm = (
                                    is_h3_ref_family
                                    and not is_fl2va_trunk
                                    and not single_ref_reuse
                                    and matched_ext
                                    and matched_anchor is not None
                                    and clip is not None
                                    and vlm_env != "off"
                                    and (vlm_env == "always" or eff_mode == "redraw")
                                )
                                if should_vlm:
                                    bkey = bank_id if bank_id is not None else (seg_idx, t_idx)
                                    if bkey not in vlm_cond_cache:
                                        vlm_cond_cache[bkey] = _encode_vlm_ref_pair(clip, matched_anchor, cfg_f)
                                    vlm_override = vlm_cond_cache[bkey]

                                clean_text_pos_override = None
                                clean_text_neg_override = None
                                should_clean_text = (
                                    strip_refs
                                    and is_h3_ref_family
                                    and not is_fl2va_trunk
                                    and clip is not None
                                    and vlm_env != "off"
                                    and (vlm_env == "always" or eff_mode == "redraw")
                                )
                                if should_clean_text:
                                    if _cond_has_token_tags(positive):
                                        if "pos" not in clean_text_cond_cache:
                                            clean_text_cond_cache["pos"] = _encode_clean_text_cond(
                                                clip, _DEFAULT_VLM_POS_TEXT
                                            )
                                        clean_text_pos_override = clean_text_cond_cache["pos"]
                                    if negative is not None and _cond_has_token_tags(negative):
                                        if "neg" not in clean_text_cond_cache:
                                            clean_text_cond_cache["neg"] = _encode_clean_text_cond(clip, "")
                                        clean_text_neg_override = clean_text_cond_cache["neg"]

                                span_seed = (
                                    track_seed
                                    if len(expanded_spans) == 1
                                    else ((track_seed + sub_idx * 17) & 0xFFFFFFFFFFFFFFFF)
                                )
                                cost = float(max(1, eff_steps) * max(1, span_len) * span_canvas_h * span_canvas_w)
                                work_items.append({
                                    "order_key": (seg_idx, t_idx, sub_idx),
                                    "seg_idx": seg_idx,
                                    "t_idx": t_idx,
                                    "seg_start": s,
                                    "seg_len": seg_len,
                                    "sf_head": sf_head,
                                    "sf_tail": sf_tail,
                                    "seg_src": seg_src,
                                    "seg_src_cuda": seg_src_cuda,
                                    "t_weights": t_weights,
                                    "t_rolls": t_rolls,
                                    "alpha_arr": alpha_arr,
                                    "span": (span_s, span_e),
                                    "ov_start": sp_desc["ov_start"],
                                    "ov_len": sp_desc["ov_len"],
                                    "role": sp_desc["role"],
                                    "use_p85": sp_desc["use_p85"],
                                    "zoom_gid": sp_desc["zoom_gid"],
                                    "span_boxes": span_boxes,
                                    "span_rects": span_rects,
                                    "span_kpts": span_kpts,
                                    "span_canvas_h": span_canvas_h,
                                    "span_canvas_w": span_canvas_w,
                                    "span_max_face_px": span_max_face_px,
                                    "refine_mode": str(refine_mode),
                                    "eff_mode": eff_mode,
                                    "eff_steps": eff_steps,
                                    "matched_anchor": matched_anchor,
                                    "anchor_ndim": anchor_ndim,
                                    "single_ref_reuse": single_ref_reuse,
                                    "vlm_cond_override": vlm_override,
                                    "strip_refs": strip_refs,
                                    "replace_refs": replace_refs,
                                    "clean_text_pos_override": clean_text_pos_override,
                                    "clean_text_neg_override": clean_text_neg_override,
                                    "span_seed": span_seed,
                                    "cost": cost,
                                })

                    # 2) Execute work items via 3-Layer Multi-GPU routing (Layer C / Layer B / Layer A)
                    completed_results = {}
                    world = len(eff_devices)
                    supports_rl = adapter.supports_rank_local(work_model) if world >= 2 else False
                    exec_did0 = int(eff_devices[0]) if eff_devices else 0
                    rank0_pinned_model = None
                    rank0_shortcircuit = False
                    if world >= 2 and len(work_items) == 1 and supports_rl and cfg_f <= 1.0:
                        wi0 = work_items[0]
                        span_len0 = wi0["span"][1] - wi0["span"][0]
                        rs_eff0 = max(1, int(r_s_vae))
                        rt_eff0 = max(1, int(chunk_spec[0]))
                        lat_t0 = 1 if span_len0 <= 1 else max(1, 1 + (span_len0 - 1 + rt_eff0 - 1) // rt_eff0)
                        s_crop = (wi0["span_canvas_h"] // max(1, rs_eff0 * 2)) * (
                            wi0["span_canvas_w"] // max(1, rs_eff0 * 2)
                        ) * lat_t0
                        if s_crop < pol.cfg_short_seq_tokens:
                            pinned0 = adapter.clone_for_rank(work_model, 0, exec_did0)
                            if pinned0 is not None:
                                rank0_pinned_model = pinned0
                                rank0_shortcircuit = True

                    if world >= 2 and len(work_items) >= 1 and not rank0_shortcircuit:
                        inner_auth_m = _inner_model(work_model)
                        qf_auth_obj = getattr(inner_auth_m, "_qf", None)
                        raw_api_key = getattr(qf_auth_obj, "_api_key", None)
                        if not (isinstance(raw_api_key, str) and raw_api_key.strip()):
                            raw_api_key = getattr(inner_auth_m, "_api_key", None)
                        explicit_api_key = raw_api_key.strip() if isinstance(raw_api_key, str) and raw_api_key.strip() else None
                        if qfe_mod is not None and callable(getattr(qfe_mod, "enforce_multigpu_entitlement", None)):
                            qfe_mod.enforce_multigpu_entitlement(
                                native, world, device_id=exec_did0, api_key_override=explicit_api_key
                            )
                        else:
                            _enforce_multigpu_entitlement_direct(
                                native, world, device_id=exec_did0, api_key_override=explicit_api_key
                            )

                    if world >= 2 and len(work_items) >= 2 and supports_rl:
                        # Layer A: Model-agnostic Crop/Track-Parallel LPT ThreadPoolExecutor
                        lpt_queue = sorted(work_items, key=lambda wi: wi["cost"], reverse=True)
                        q_lock = threading.Lock()
                        vae_lock = threading.Lock()
                        cancel_event = threading.Event()
                        oom_fallback_items = []
                        worker_errors = []

                        def _pop_next_item():
                            with q_lock:
                                return lpt_queue.pop(0) if lpt_queue else None

                        def _drain_pending_into_fallback():
                            with q_lock:
                                while lpt_queue:
                                    oom_fallback_items.append(lpt_queue.pop(0))

                        def _run_rank_worker(rank_idx):
                            did = int(eff_devices[rank_idx])
                            rank_model = adapter.clone_for_rank(work_model, rank_idx, did)
                            if rank_model is None:
                                rank_model = work_model
                            rank_adapter = select_refine_adapter(rank_model, vae, n_frames)
                            rank_vae = _RankLocalVAEProxy(vae, rank=rank_idx, device_id=did, vae_lock=vae_lock)
                            rank_cache = {}
                            try:
                                while not cancel_event.is_set():
                                    if _processing_interrupted():
                                        cancel_event.set()
                                        _drain_rank_streams(eff_devices, native, torch_mod=torch)
                                        break
                                    wi = _pop_next_item()
                                    if wi is None:
                                        break
                                    try:
                                        res = _execute_span_inference(
                                            work_item=wi,
                                            work_model=rank_model,
                                            vae=rank_vae,
                                            adapter=rank_adapter,
                                            positive=positive,
                                            negative=negative,
                                            native=native,
                                            use_v2_native=use_v2_native,
                                            steps_i=steps_i,
                                            denoise_f=denoise_f,
                                            cfg_f=cfg_f,
                                            adaptive_denoise=adaptive_denoise,
                                            deshine_f=deshine_f,
                                            r_s_vae=r_s_vae,
                                            chunk_i=chunk_i,
                                            overlap_i=overlap_i,
                                            chunk_spec=chunk_spec,
                                            free_vram_bytes=free_vram_bytes,
                                            flow_lock_env=flow_lock_env,
                                            exec_device_id=did,
                                            anchor_lat_cache=rank_cache,
                                            cancel_event=cancel_event,
                                        )
                                        completed_results[wi["order_key"]] = res
                                    except InterruptedError as exc:
                                        cancel_event.set()
                                        _drain_rank_streams(eff_devices, native, torch_mod=torch)
                                        worker_errors.append(exc)
                                        break
                                    except Exception as exc:  # noqa: BLE001
                                        if rank_idx > 0 and _is_cuda_oom_error(exc):
                                            _log.warning(
                                                "QuantFuncRegionRefine: OOM on secondary rank=%d (cuda:%d); "
                                                "draining streams, clearing caches, and handing remaining tasks to Rank 0.",
                                                rank_idx,
                                                did,
                                            )
                                            _drain_rank_streams(eff_devices, native, torch_mod=torch)
                                            with q_lock:
                                                oom_fallback_items.append(wi)
                                            _drain_pending_into_fallback()
                                            for clr_d in eff_devices:
                                                try:
                                                    if torch.cuda.is_available():
                                                        with torch.cuda.device(int(clr_d)):
                                                            torch.cuda.empty_cache()
                                                except Exception:  # noqa: BLE001
                                                    pass
                                            break
                                        _drain_rank_streams(eff_devices, native, torch_mod=torch)
                                        cancel_event.set()
                                        worker_errors.append(exc)
                                        break
                            finally:
                                _drain_rank_streams((did,), native, torch_mod=torch)
                                rank_inner = _inner_model(rank_model)
                                r_qf = getattr(rank_inner, "_qf", None) if rank_inner is not None else None
                                if r_qf is not None and callable(getattr(r_qf, "end_session_if_open", None)):
                                    try:
                                        r_qf.end_session_if_open()
                                    except Exception:  # noqa: BLE001
                                        pass
                                rank_cache.clear()
                                if hasattr(rank_adapter, "_anchor_lat_cache"):
                                    rank_adapter._anchor_lat_cache = None

                        with ThreadPoolExecutor(max_workers=world) as pool:
                            futures = [pool.submit(_run_rank_worker, r) for r in range(world)]
                            for fut in futures:
                                fut.result()

                        if cancel_event.is_set() or worker_errors:
                            _drain_rank_streams(eff_devices, native, torch_mod=torch)
                            if worker_errors:
                                raise worker_errors[0]
                            raise InterruptedError("QuantFuncRegionRefine: cancelled during multi-GPU execution")

                        if oom_fallback_items:
                            did0 = int(eff_devices[0])
                            r0_model = adapter.clone_for_rank(work_model, 0, did0) or work_model
                            r0_adapter = select_refine_adapter(r0_model, vae, n_frames)
                            r0_vae = _RankLocalVAEProxy(vae, rank=0, device_id=did0, vae_lock=vae_lock)
                            for wi in sorted(oom_fallback_items, key=lambda x: x["order_key"]):
                                if wi["order_key"] not in completed_results:
                                    completed_results[wi["order_key"]] = _execute_span_inference(
                                        work_item=wi,
                                        work_model=r0_model,
                                        vae=r0_vae,
                                        adapter=r0_adapter,
                                        positive=positive,
                                        negative=negative,
                                        native=native,
                                        use_v2_native=use_v2_native,
                                        steps_i=steps_i,
                                        denoise_f=denoise_f,
                                        cfg_f=cfg_f,
                                        adaptive_denoise=adaptive_denoise,
                                        deshine_f=deshine_f,
                                        r_s_vae=r_s_vae,
                                        chunk_i=chunk_i,
                                        overlap_i=overlap_i,
                                        chunk_spec=chunk_spec,
                                        free_vram_bytes=free_vram_bytes,
                                        flow_lock_env=flow_lock_env,
                                        exec_device_id=did0,
                                        anchor_lat_cache=anchor_lat_cache,
                                    )
                    else:
                        # Layer C (world<=1) OR Layer B (M==1 or StageSplit / UlyssesSp)
                        exec_model = work_model
                        exec_vae = vae
                        exec_adapter = adapter
                        exec_did = exec_did0

                        if rank0_shortcircuit and rank0_pinned_model is not None:
                            exec_model = rank0_pinned_model
                            exec_vae = _RankLocalVAEProxy(vae, rank=0, device_id=exec_did)
                            exec_adapter = select_refine_adapter(exec_model, exec_vae, n_frames)

                        for wi in work_items:
                            completed_results[wi["order_key"]] = _execute_span_inference(
                                work_item=wi,
                                work_model=exec_model,
                                vae=exec_vae,
                                adapter=exec_adapter,
                                positive=positive,
                                negative=negative,
                                native=native,
                                use_v2_native=use_v2_native,
                                steps_i=steps_i,
                                denoise_f=denoise_f,
                                cfg_f=cfg_f,
                                adaptive_denoise=adaptive_denoise,
                                deshine_f=deshine_f,
                                r_s_vae=r_s_vae,
                                chunk_i=chunk_i,
                                overlap_i=overlap_i,
                                chunk_spec=chunk_spec,
                                free_vram_bytes=free_vram_bytes,
                                flow_lock_env=flow_lock_env,
                                exec_device_id=exec_did,
                                anchor_lat_cache=anchor_lat_cache,
                            )
                            if free_vram_bytes is not None and int(free_vram_bytes) < 16 * 1024**3:
                                _soft_empty_comfy_cache()

                    # 3) Stitch all completed spans strictly in canonical (seg, track, sub_span) order
                    #    preserving pre_span_out before left stitch so cross-span cosine blend never loses prior tracks!
                    zoom_overlap_state = {}
                    for wi in sorted(work_items, key=lambda x: x["order_key"]):
                        res = completed_results[wi["order_key"]]
                        s = wi["seg_start"]
                        seg_len = wi["seg_len"]
                        span_s, span_e = wi["span"]
                        span_sf_head = wi["sf_head"] if span_s == 0 else 0
                        span_sf_tail = wi["sf_tail"] if span_e == seg_len else 0
                        out_slice = _ensure_out_buf()[s + span_s : s + span_e]
                        zgid = wi["zoom_gid"]
                        role = wi["role"]
                        ov_s = wi["ov_start"]
                        ov_l = wi["ov_len"]

                        if zgid is not None and role == "left" and ov_s is not None and ov_l > 0:
                            full_buf = _ensure_out_buf()
                            pre_span_out = _copy_buf(full_buf[s + ov_s : s + ov_s + ov_l])
                            _call_native_stitch_inplace(
                                native,
                                out_slice,
                                res["blended_np"],
                                res["span_boxes"],
                                res["span_rects"],
                                res["stitch_weights"],
                                res["span_rolls"],
                                mask_mode=mask_mode,
                                color_match=cmatch_f,
                                de_shine=deshine_f,
                                seam_fade_head=span_sf_head,
                                seam_fade_tail=span_sf_tail,
                                kpts_norm=res["span_kpts"],
                                use_v2=use_v2_native,
                            )
                            out_left = _copy_buf(full_buf[s + ov_s : s + ov_s + ov_l])
                            zoom_overlap_state[zgid] = (pre_span_out, out_left, ov_s, ov_l, s)
                        elif zgid is not None and role == "right" and zgid in zoom_overlap_state:
                            pre_span_out, out_left, prev_ov_s, prev_ov_l, prev_s = zoom_overlap_state.pop(zgid)
                            full_buf = _ensure_out_buf()
                            # Restore pre-left snapshot (keeps prior tracks 0..t-1 intact, zero left outer halo!).
                            full_buf[prev_s + prev_ov_s : prev_s + prev_ov_s + prev_ov_l] = pre_span_out
                            _call_native_stitch_inplace(
                                native,
                                out_slice,
                                res["blended_np"],
                                res["span_boxes"],
                                res["span_rects"],
                                res["stitch_weights"],
                                res["span_rolls"],
                                mask_mode=mask_mode,
                                color_match=cmatch_f,
                                de_shine=deshine_f,
                                seam_fade_head=span_sf_head,
                                seam_fade_tail=span_sf_tail,
                                kpts_norm=res["span_kpts"],
                                use_v2=use_v2_native,
                            )
                            out_right = full_buf[prev_s + prev_ov_s : prev_s + prev_ov_s + prev_ov_l]
                            for idx_ov in range(prev_ov_l):
                                w_cos = 0.5 * (1.0 - math.cos(math.pi * float(idx_ov + 1) / float(prev_ov_l + 1)))
                                full_buf[prev_s + prev_ov_s + idx_ov] = (
                                    (1.0 - w_cos) * out_left[idx_ov] + w_cos * out_right[idx_ov]
                                )
                        else:
                            _call_native_stitch_inplace(
                                native,
                                out_slice,
                                res["blended_np"],
                                res["span_boxes"],
                                res["span_rects"],
                                res["stitch_weights"],
                                res["span_rolls"],
                                mask_mode=mask_mode,
                                color_match=cmatch_f,
                                de_shine=deshine_f,
                                seam_fade_head=span_sf_head,
                                seam_fade_tail=span_sf_tail,
                                kpts_norm=res["span_kpts"],
                                use_v2=use_v2_native,
                            )
                        modified = True
            finally:
                anchor_lat_cache.clear()
                if hasattr(adapter, "_anchor_lat_cache"):
                    adapter._anchor_lat_cache = None
                _soft_empty_comfy_cache()
        else:
            # Zero-diffusion path: either explicit steps==0/denoise==0 OR all tracks skipped by adaptive_denoise.
            canvas_h = canvas_w = canvas_i
            for seg in segments:
                if seg["num_tracks"] == 0:
                    continue
                if run_diffusion and deshine_f == 0.0:
                    continue
                s, e = seg["frame_start"], seg["frame_end"]
                seg_len = e - s
                sf_head, sf_tail = _compute_segment_seam_fade(seg)
                seg_src = src_rgb_f32[s:e]
                seg_src_cuda = (
                    src_cuda_f32[s:e]
                    if (src_cuda_f32 is not None and _cached_dev_flags_support(native) is not False)
                    else None
                )
                seg_kpts = seg.get("kpts_norm")
                for t_idx in range(seg["num_tracks"]):
                    t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                    t_kpts = seg_kpts[t_idx] if seg_kpts is not None else None
                    deshine_src = (
                        seg_src_cuda
                        if (seg_src_cuda is not None and _cached_dev_flags_support(native) is not False)
                        else seg_src
                    )
                    crops_np = _call_native_crop(
                        native,
                        deshine_src,
                        seg["crop_boxes"][t_idx],
                        t_rolls,
                        canvas_h=canvas_h,
                        canvas_w=canvas_w,
                        pad_to_frames=0,
                        use_v2=use_v2_native,
                        out_to_dev=_is_cuda_tensor(deshine_src),
                    )
                    refined_np = (
                        crops_np[:seg_len]
                        if _is_cuda_tensor(crops_np)
                        else np.ascontiguousarray(crops_np[:seg_len], dtype=np.float32)
                    )
                    _call_native_stitch_inplace(
                        native,
                        _ensure_out_buf()[s:e],
                        refined_np,
                        seg["crop_boxes"][t_idx],
                        seg["region_rects_norm"][t_idx],
                        seg["frame_weights"][t_idx],
                        t_rolls,
                        mask_mode=mask_mode,
                        color_match=cmatch_f,
                        de_shine=deshine_f,
                        seam_fade_head=sf_head,
                        seam_fade_tail=sf_tail,
                        kpts_norm=t_kpts,
                        use_v2=use_v2_native,
                    )
                    modified = True

        if not modified or out_buf_f32 is None:
            return (images,)

        if isinstance(out_buf_f32, torch.Tensor):
            out_rgb = out_buf_f32.to(device=orig_device, dtype=orig_dtype)
        else:
            out_rgb = torch.from_numpy(out_buf_f32).to(device=orig_device, dtype=orig_dtype)
        if channels == 4:
            out_img = torch.cat([out_rgb, images[..., 3:4].clone()], dim=-1)
        else:
            out_img = out_rgb
        return (out_img,)


def _soft_empty_comfy_cache():
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        if callable(getattr(mm, "soft_empty_cache", None)):
            mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass
