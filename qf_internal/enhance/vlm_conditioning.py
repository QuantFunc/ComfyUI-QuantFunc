"""L3 enhance submodule `vlm_conditioning`."""
from contextlib import contextmanager
import copy
import inspect
import logging
import math
import os
import sys
import threading
import weakref
from typing import NamedTuple
import numpy as np

from .. import _facade as _qf_fac_enh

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
    src_file = os.path.join(_qf_fac_enh.PLUGIN_ROOT, "qf_region_refine.py")
    if src_file:
        plugin_dir = os.path.dirname(os.path.abspath(src_file))
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
    try:
        mod = _qf_fac_enh.import_root_module('qf_capi', __name__)  # noqa: PLC0415

        return mod
    except Exception:  # noqa: BLE001
        return None


def _import_qf_modules():
    qfc = None
    qfe = None
    qf_sol = None
    rpkg = _qf_fac_enh.root_package(__package__)
    if rpkg:
        for name in ("qf_capi", "qf_sol"):
            try:
                mod = __import__(f"{rpkg}.{name}", fromlist=[name])
            except Exception:  # noqa: BLE001
                mod = None
            if name == "qf_capi":
                qfc = mod
            else:
                qf_sol = mod
    try:
        from ..runtime_policy import _engine_facade as qfe  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        qfe = None
    src_file = os.path.join(_qf_fac_enh.PLUGIN_ROOT, "qf_region_refine.py")
    if src_file and (qfc is None or qf_sol is None):
        plugin_dir = os.path.dirname(os.path.abspath(src_file))
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
    if qfc is None:
        try:
            qfc = _qf_fac_enh.import_root_module('qf_capi', __name__)  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            qfc = None
    if qf_sol is None:
        try:
            qf_sol = _qf_fac_enh.import_root_module('qf_sol', __name__)  # noqa: PLC0415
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


def _release_region_refine_caches(_ctx=None):
    with _NATIVE_ENHANCE_DEV_FLAGS_LOCK:
        n = len(_NATIVE_ENHANCE_DEV_FLAGS_CACHE)
        _NATIVE_ENHANCE_DEV_FLAGS_CACHE.clear()
        _NATIVE_ENHANCE_DEV_FLAG_REFS.clear()
    return n


try:
    if __package__:
        from ..runtime_policy import cache_registry as _qf_rr_cache_reg
    else:
        from ..runtime_policy import cache_registry as _qf_rr_cache_reg
    _qf_rr_cache_reg.CACHE_REGISTRY.register_cache(
        "qf_region_refine.dev_flags_cache",
        offload_vram=None,
        release_all=_release_region_refine_caches,
        holds_gpu_resources=False,
        symbols=("_NATIVE_ENHANCE_DEV_FLAGS_CACHE",),
    )
except Exception:  # noqa: BLE001
    pass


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


def _extract_cond_prompt_text(cond, default_text):
    """Extract preserved user prompt text from ComfyUI conditioning metadata (`_qf_prompt_text`)."""
    if isinstance(cond, (list, tuple)):
        for entry in cond:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
                raw = entry[1].get("_qf_prompt_text")
                if isinstance(raw, str) and raw.strip():
                    return raw
    return default_text


def _encode_vlm_ref_pair(clip, ref_crop_hwc, cfg, *, pos_text=None, neg_text=None):
    """Encode <Picture 1> once via workflow CLIPLoader using MiniMaxH3Tokenizer auto-prefix.

    Preserves user `pos_text` (defaulting to `_DEFAULT_VLM_POS_TEXT` for legacy 3-arg callers)
    and `neg_text` (defaulting to `""`), stripping minimax_token_tags if negative align fails.
    """
    import torch  # noqa: PLC0415

    if clip is None or ref_crop_hwc is None:
        return None
    eff_pos_text = _DEFAULT_VLM_POS_TEXT if (pos_text is None or not str(pos_text).strip()) else str(pos_text)
    eff_neg_text = "" if neg_text is None else str(neg_text)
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
        vlm_pos = _encode_one(eff_pos_text)
    except Exception as exc:  # noqa: BLE001
        _log.debug("QuantFuncRegionRefine: VLM positive encode failed cleanly (%s); using latent-only refs", exc)
        return None

    vlm_neg = None
    if float(cfg) > 1.0:
        try:
            vlm_neg = _encode_one(eff_neg_text)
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

    def __del__(self, _sys=sys):
        try:
            if _sys is None or (callable(getattr(_sys, "is_finalizing", None)) and _sys.is_finalizing()):
                return
            sess = getattr(self, "current_session", None)
            if sess is None:
                return
            self.current_session = None
            base_qf = getattr(self, "_base_qf", None)
            rank = int(getattr(self, "rank", 0))
            end_for_rank = getattr(base_qf, "end_session_for_rank", None)
            from ..capi import structs as _cs  # noqa: PLC0415

            if callable(end_for_rank):
                class _DeferredRankEndRunner:
                    __slots__ = ("_fn", "_rank", "_sess")

                    def __init__(self, fn, r_idx, s_ptr):
                        self._fn = fn
                        self._rank = r_idx
                        self._sess = s_ptr

                    def run(self, _unused=None):
                        try:
                            self._fn(self._rank, self._sess)
                        except TypeError:
                            self._fn(self._rank)

                _cs._DEFERRED_RAW_C_DESTROYS.append((_DeferredRankEndRunner(end_for_rank, rank, sess), "run", None))
                return
            lib = getattr(base_qf, "lib", None) if base_qf is not None else None
            tok = _cs._raw_ptr_to_deferred_token(sess)
            if lib is not None and tok is not None:
                _cs._enqueue_deferred_raw_c_destroy(lib, "qf_xfm_session_end", tok)
        except Exception:  # noqa: BLE001
            pass


class _RankLocalVAEProxy:
    """Thread-safe VAE proxy routing QuantFunc VAEs via parallel_rank_pin and serializing fallback VAEs."""

    def __init__(self, base_vae, *, rank, device_id, vae_lock=None, required_world=2):
        self._base_vae = base_vae
        self._rank = int(rank)
        self._device_id = int(device_id)
        self._vae_lock = vae_lock
        self._required_world = max(1, int(required_world))
        self._supports_rank_local = self._probe_rank_local(
            base_vae, rank=self._rank, required_world=self._required_world
        )

    @staticmethod
    def _probe_rank_local(vae, *, rank=0, required_world=2):
        if vae is None:
            return False
        explicit = getattr(vae, "_qf_supports_rank_local", None)
        if explicit is False:
            return False
        vae_world = getattr(vae, "_qf_parallel_world_size", None)
        if vae_world is not None:
            if isinstance(vae_world, bool) or not isinstance(vae_world, int):
                return False
            if int(vae_world) <= 1 or int(vae_world) < int(required_world):
                return False
            if int(rank) < 0 or int(rank) >= int(vae_world):
                return False
            return True if explicit is None else bool(explicit)
        if explicit is True:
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

        scratch_attrs = tuple(
            getattr(base_inner, "_SCRATCH_ATTRS", ("_out", "_out_video", "_out_audio", "_out_padded"))
        )
        for attr, val in (
            *((a, None) for a in scratch_attrs),
            ("_sess", None),
            ("_out_cache", None),
            ("_frozen_av_template", None),
            ("_frozen_av_has_audio", False),
            ("_frozen_av_visual_sig", None),
            ("_frozen_av_full_sig", None),
            ("_kf_keep", []),
            ("_av_conds", None),
            ("_qf_needs_begin", True),
            ("_begin_ref_latents", None),
            ("_audio_reference", None),
            ("_audio_reference_bound", False),
            ("_audio_reference_begin_failed", False),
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
                from ..model_patchers.families import ltx25 as ltx_mod  # noqa: PLC0415
            else:
                from ..model_patchers.families import ltx25 as ltx_mod  # noqa: PLC0415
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
