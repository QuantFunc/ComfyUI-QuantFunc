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
      (c) Pre-copy guarded `ref_images` + cross-shot self-anchoring (64D illumination-robust
          signature, anti-swap ambiguity margin, 4D/5D latent rank normalization, per-track
          `_reset_run_cond_state()` isolation, safe `ideogram46` skip);
      (d) Model-agnostic `temporal_chunk_spec` (H3 17k+5 / Wan 4k+1 / LTX 8k+1) + 6 GB
          low-VRAM budget clamp + `NestedTensor` dual-stream per-frame deterministic noise +
          tail-chunk replicate padding + raised-cosine overlap blend + 5-frame lighting lock.
  - `_temporary_dense_model(model)` isolates all 9 acceleration/caching/cond-select states
    and unconditionally restores them in `finally:`.
"""

from contextlib import contextmanager
import ctypes
import inspect
import json
import logging
import math

import numpy as np

_log = logging.getLogger(__name__)

MASK_MODES = ("face_ellipse", "face_rect", "full_crop")
_ENHANCE_REQUIRED_SYMBOLS = (
    "qf_enhance_plan_regions",
    "qf_enhance_crop_regions",
    "qf_enhance_stitch_regions",
    "qf_enhance_progressive_step",
)
_MISSING = object()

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


# -- Native enhance C-API bridge (prefers qf_capi/qf_engine exports when present) --

class _FallbackQFEnhanceCropRegionsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("src_frames", ctypes.c_void_p),
        ("src_frames_bytes", ctypes.c_size_t),
        ("num_frames", ctypes.c_int32),
        ("src_height", ctypes.c_int32),
        ("src_width", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("crop_boxes", ctypes.POINTER(ctypes.c_float)),
        ("roll_angles", ctypes.POINTER(ctypes.c_float)),
        ("canvas_height", ctypes.c_int32),
        ("canvas_width", ctypes.c_int32),
        ("pad_to_frames", ctypes.c_int32),
        ("out_crops", ctypes.c_void_p),
        ("out_crops_capacity", ctypes.c_size_t),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
    ]


class _FallbackQFEnhanceStitchRegionsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("base_frames", ctypes.c_void_p),
        ("base_frames_bytes", ctypes.c_size_t),
        ("refined_crops", ctypes.c_void_p),
        ("refined_crops_bytes", ctypes.c_size_t),
        ("out_frames", ctypes.c_void_p),
        ("out_frames_capacity", ctypes.c_size_t),
        ("num_frames", ctypes.c_int32),
        ("frame_height", ctypes.c_int32),
        ("frame_width", ctypes.c_int32),
        ("canvas_height", ctypes.c_int32),
        ("canvas_width", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("crop_boxes", ctypes.POINTER(ctypes.c_float)),
        ("region_rects_norm", ctypes.POINTER(ctypes.c_float)),
        ("frame_weights", ctypes.POINTER(ctypes.c_float)),
        ("roll_angles", ctypes.POINTER(ctypes.c_float)),
        ("mask_dilation_px", ctypes.c_int32),
        ("feather_px", ctypes.c_int32),
        ("color_match", ctypes.c_float),
        ("blend", ctypes.c_float),
        ("de_shine_strength", ctypes.c_float),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
    ]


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
    crop_cls = (
        getattr(qfc, "QFEnhanceCropRegionsParams", None)
        or getattr(qfe, "QFEnhanceCropRegionsParams", None)
        or _FallbackQFEnhanceCropRegionsParams
    )
    stitch_cls = (
        getattr(qfc, "QFEnhanceStitchRegionsParams", None)
        or getattr(qfe, "QFEnhanceStitchRegionsParams", None)
        or _FallbackQFEnhanceStitchRegionsParams
    )
    return crop_cls, stitch_cls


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
    inner = getattr(model, "model", model) if model is not None else None
    latent_format = getattr(inner, "latent_format", None) if inner is not None else None
    if latent_format is None and inner is not None:
        mc = getattr(inner, "model_config", None)
        latent_format = getattr(mc, "latent_format", None) if mc is not None else None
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
        val = _pos_int(getattr(inner, attr, None))
        if val is not None:
            return val
    mc = getattr(inner, "model_config", None)
    unet_cfg = getattr(mc, "unet_config", None) if mc is not None else None
    if isinstance(unet_cfg, dict):
        for key in ("head_dim", "attention_head_dim"):
            val = _pos_int(unet_cfg.get(key))
            if val is not None:
                return val
    dm = getattr(inner, "diffusion_model", None)
    if dm is not None:
        for attr in ("head_dim", "attention_head_dim"):
            val = _pos_int(getattr(dm, attr, None))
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


def _invoke_sample_fn(sample_fn, work_model, latent_in, pos_cond, neg_cond, *, steps, denoise, cfg, seed, latent_frame_offset=0):
    """Invoke sample_fn forwarding latent_frame_offset when accepted (backward-compatible with legacy stubs)."""
    kwargs = {
        "steps": steps,
        "denoise": denoise,
        "cfg": cfg,
        "seed": seed,
    }
    try:
        params = inspect.signature(sample_fn).parameters
        accepts_offset = "latent_frame_offset" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_offset = False
    if accepts_offset:
        kwargs["latent_frame_offset"] = int(latent_frame_offset)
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
        ms_inner = getattr(inner, "model_sampling", None)
        if ms_inner is not None:
            candidates.append(ms_inner)
        mc_inner = getattr(inner, "model_config", None)
        if mc_inner is not None:
            candidates.append(mc_inner)
    for obj in candidates:
        raw_s = getattr(obj, "shift", None)
        if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and math.isfinite(float(raw_s)):
            return float(raw_s)
        ss = getattr(obj, "sampling_settings", None)
        if isinstance(ss, dict):
            raw_ss = ss.get("shift")
            if isinstance(raw_ss, (int, float)) and not isinstance(raw_ss, bool) and math.isfinite(float(raw_ss)):
                return float(raw_ss)
        mc = getattr(obj, "model_config", None)
        ss_mc = getattr(mc, "sampling_settings", None) if mc is not None else None
        if isinstance(ss_mc, dict):
            raw_ms = ss_mc.get("shift")
            if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool) and math.isfinite(float(raw_ms)):
                return float(raw_ms)
    return 1.0


def _build_low_denoise_sigmas(steps, denoise, shift=1.0):
    """Build monotone decreasing sigma-space low-denoise schedule with bounded effective flow shift."""
    import torch  # noqa: PLC0415

    n_steps = max(1, int(steps))
    d = max(1e-4, min(1.0, float(denoise)))
    s = float(shift)
    if s > 2.0:
        s_eff = min(s, 3.0)
        sigma_0 = min(0.60, (s_eff * d) / (1.0 + (s_eff - 1.0) * d))
    else:
        sigma_0 = d
    if n_steps == 2:
        vals = [sigma_0, sigma_0 * 0.48, 0.0]
    else:
        vals = [sigma_0 * (((n_steps - i) / float(n_steps)) ** 1.25) for i in range(n_steps)] + [0.0]
    return torch.tensor(vals, dtype=torch.float32)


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
):
    """Run deterministic low-denoise Euler sampling with temporal-offset-aligned noise."""
    import comfy.sample as csample  # noqa: PLC0415

    noise = _prepare_temporal_noise(
        latent_in,
        int(seed),
        latent_frame_offset=int(latent_frame_offset),
        csample=csample,
    )
    eff_neg = neg_cond if neg_cond is not None else []
    shift = _extract_model_sampling_shift(work_model)
    sample_custom_fn = getattr(csample, "sample_custom", None)
    if shift > 2.0 and callable(sample_custom_fn):
        import comfy.samplers as csamplers  # noqa: PLC0415

        ksampler_fn = getattr(csamplers, "ksampler", None)
        if callable(ksampler_fn):
            sigmas = _build_low_denoise_sigmas(int(steps), float(denoise), shift=shift)
            sampler_obj = ksampler_fn("euler")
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
    ):
        inner = _inner_model(model)
        drop = (
            "minimax_keyframes",
            "minimax_audio_cond_noise_aug",
            "denoise_mask",
            "concat_mask",
            "concat_latent_image",
            "noise_concat",
            "cross_attn_controlnet",
        )
        pos = _clone_cond_list(positive, inner, extra_drop_keys=drop, meta_transform=_filter_image_only_minimax_refs)
        neg = (
            _clone_cond_list(negative, inner, extra_drop_keys=drop, meta_transform=_filter_image_only_minimax_refs)
            if negative is not None
            else None
        )
        if _preencoded_anchor_lat is not None or (anchor_crop is not None and vae is not None):
            anchor_lat = (
                _preencoded_anchor_lat
                if _preencoded_anchor_lat is not None
                else _encode_anchor_latent(vae, anchor_crop, target_ndim=5)
            )
            if anchor_lat is not None:
                for _t, meta in pos:
                    refs = [dict(r) for r in (meta.get("minimax_refs") or [])]
                    refs.append({"kind": "image", "latent": anchor_lat})
                    meta["minimax_refs"] = refs
        if neg is not None:
            neg = _mirror_image_refs_to_negative(pos, neg)
        return pos, neg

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
    ):
        if sample_fn is None:
            sample_fn = _run_euler_low_denoise
        _reset_inner_cond_state(work_model)
        pre_anchor = None
        if preencoded_anchor_lat is not None:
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
    ):
        inner = _inner_model(model)
        fam = self._family_id(inner)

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
            if fam == "minimax_h3_image":
                meta = _filter_image_only_minimax_refs(meta)
            elif fam in ("qwen_image", "qwenimage21"):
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

        # Anchor injection: 5D for MiniMax-H3-Image, 4D for the 7 ref-latent 2D families,
        # explicit safe skip for ideogram46 (avoids short-prompt refusal) and krea2.
        if _preencoded_anchor_lat is not None or (anchor_crop is not None and vae is not None):
            if fam == "minimax_h3_image":
                anchor_lat = (
                    _preencoded_anchor_lat
                    if _preencoded_anchor_lat is not None
                    else _encode_anchor_latent(vae, anchor_crop, target_ndim=5)
                )
                if anchor_lat is not None:
                    for _t, meta in pos:
                        refs = [dict(r) for r in (meta.get("minimax_refs") or [])]
                        refs.append({"kind": "image", "latent": anchor_lat})
                        meta["minimax_refs"] = refs
            elif fam in self._REF_LATENTS_4D_FAMILIES:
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

        if fam == "minimax_h3_image" and neg is not None:
            neg = _mirror_image_refs_to_negative(pos, neg)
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
    ):
        import torch  # noqa: PLC0415

        if sample_fn is None:
            sample_fn = _run_euler_low_denoise
        _reset_inner_cond_state(work_model)

        inner = _inner_model(work_model)
        fam = self._family_id(inner)
        pre_anchor = None
        if preencoded_anchor_lat is not None:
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
            )
            frame_seed = (int(seed) + fidx) & 0xFFFFFFFFFFFFFFFF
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

    return {
        "num_tracks": k,
        "crop_boxes": boxes,
        "region_rects_norm": rects,
        "frame_weights": weights,
        "roll_angles": rolls,
        "track_areas": areas,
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


def _call_native_crop(lib, src_rgb_f32, track_boxes, track_rolls, *, canvas_h, canvas_w, pad_to_frames):
    qf_ok = 0
    qf_dtype_fp32 = 0
    crop_cls, _ = _get_crop_stitch_structs()
    n_frames, src_h, src_w, _ = src_rgb_f32.shape
    eff_n = int(pad_to_frames) if int(pad_to_frames) > n_frames else int(n_frames)
    out_crops = np.empty((eff_n, int(canvas_h), int(canvas_w), 3), dtype=np.float32)

    src_c = np.ascontiguousarray(src_rgb_f32, dtype=np.float32)
    boxes_c = np.ascontiguousarray(track_boxes, dtype=np.float32)
    rolls_c = np.ascontiguousarray(track_rolls, dtype=np.float32) if track_rolls is not None else None

    params = crop_cls()
    ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
    params.struct_size = ctypes.sizeof(params)
    params.src_frames = ctypes.c_void_p(int(src_c.ctypes.data))
    params.src_frames_bytes = int(src_c.nbytes)
    params.num_frames = int(n_frames)
    params.src_height = int(src_h)
    params.src_width = int(src_w)
    params.dtype = qf_dtype_fp32
    f_ptr = ctypes.POINTER(ctypes.c_float)
    params.crop_boxes = boxes_c.ctypes.data_as(f_ptr)
    params.roll_angles = rolls_c.ctypes.data_as(f_ptr) if rolls_c is not None else None
    params.canvas_height = int(canvas_h)
    params.canvas_width = int(canvas_w)
    params.pad_to_frames = int(pad_to_frames) if int(pad_to_frames) > n_frames else 0
    params.out_crops = ctypes.c_void_p(int(out_crops.ctypes.data))
    params.out_crops_capacity = int(out_crops.nbytes)
    params.flags = 0
    params.options_json = None

    st = int(lib.qf_enhance_crop_regions(ctypes.pointer(params)))
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_crop_regions failed (status {st}): {_last_err_text(lib)}"
        )
    return out_crops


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
):
    qf_ok = 0
    qf_dtype_fp32 = 0
    flag_ellipse = 1 << 0
    flag_full_crop = 1 << 1
    flag_enable_deshine = 1 << 2
    _, stitch_cls = _get_crop_stitch_structs()

    n_frames, frame_h, frame_w, _ = out_buf_f32.shape
    c_n, canvas_h, canvas_w, _ = refined_crops_f32.shape
    if c_n != n_frames:
        raise ValueError(
            f"QuantFuncRegionRefine: refined_crops frame count {c_n} != video num_frames {n_frames}"
        )

    boxes_c = np.ascontiguousarray(track_boxes, dtype=np.float32)
    rects_c = np.ascontiguousarray(track_rects, dtype=np.float32)
    weights_c = np.ascontiguousarray(track_weights, dtype=np.float32)
    rolls_c = np.ascontiguousarray(track_rolls, dtype=np.float32) if track_rolls is not None else None

    flags = 0
    if mask_mode == "face_ellipse":
        flags |= flag_ellipse
    elif mask_mode == "full_crop":
        flags |= flag_full_crop
    if float(de_shine) > 0.0:
        flags |= flag_enable_deshine

    dilation_px = min(256, max(4, int(canvas_w) // 32))
    feather_px = min(256, max(8, int(canvas_w) // 16))
    opts_bytes = json.dumps(
        {"seam_fade_head": int(seam_fade_head), "seam_fade_tail": int(seam_fade_tail)},
        separators=(",", ":"),
    ).encode("utf-8")

    params = stitch_cls()
    ctypes.memset(ctypes.byref(params), 0, ctypes.sizeof(params))
    params.struct_size = ctypes.sizeof(params)
    buf_ptr = ctypes.c_void_p(int(out_buf_f32.ctypes.data))
    params.base_frames = buf_ptr
    params.base_frames_bytes = int(out_buf_f32.nbytes)
    params.refined_crops = ctypes.c_void_p(int(refined_crops_f32.ctypes.data))
    params.refined_crops_bytes = int(refined_crops_f32.nbytes)
    params.out_frames = buf_ptr
    params.out_frames_capacity = int(out_buf_f32.nbytes)
    params.num_frames = int(n_frames)
    params.frame_height = int(frame_h)
    params.frame_width = int(frame_w)
    params.canvas_height = int(canvas_h)
    params.canvas_width = int(canvas_w)
    params.dtype = qf_dtype_fp32
    f_ptr = ctypes.POINTER(ctypes.c_float)
    params.crop_boxes = boxes_c.ctypes.data_as(f_ptr)
    params.region_rects_norm = rects_c.ctypes.data_as(f_ptr)
    params.frame_weights = weights_c.ctypes.data_as(f_ptr)
    params.roll_angles = rolls_c.ctypes.data_as(f_ptr) if rolls_c is not None else None
    params.mask_dilation_px = dilation_px
    params.feather_px = feather_px
    params.color_match = float(color_match)
    params.blend = 1.0
    params.de_shine_strength = float(de_shine)
    params.flags = flags
    params.options_json = opts_bytes

    st = int(lib.qf_enhance_stitch_regions(ctypes.pointer(params)))
    if st != qf_ok:
        raise RuntimeError(
            f"QuantFuncRegionRefine: qf_enhance_stitch_regions failed (status {st}): {_last_err_text(lib)}"
        )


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


def _extract_appearance_signature_64d(crop_rgb_f32, alpha_mask=None):
    """Extract a 64-D illumination-robust L2-normalized appearance signature (pure NumPy).

    Layout (64 dims total):
      - Hair/crown [0.05..0.32, 0.22..0.78]: 12 dims (4 rg + 4 yb + 4 Z-lum), weight 0.35
      - Collar/shoulders [0.76..0.98, 0.15..0.85]: 16 dims (6 rg + 6 yb + 4 Z-lum), weight 0.35
      - Inner face chroma [0.30..0.72, 0.28..0.72]: 8 dims (4 rg + 4 yb), weight 0.10
      - 4x4 normalized (Gx, Gy) structural gradients: 28 dims (12 inner cells * 2 + 4 corners mag), weight 0.20
    Masks all statistics with `alpha_mask` when provided; returns None for transparent inputs.
    """
    arr = np.asarray(crop_rgb_f32, dtype=np.float32)
    if arr.ndim != 3 or int(arr.shape[0]) < 4 or int(arr.shape[1]) < 4 or int(arr.shape[2]) < 3:
        return None

    h, w = int(arr.shape[0]), int(arr.shape[1])
    if alpha_mask is not None:
        am = np.asarray(alpha_mask, dtype=bool)
        if am.shape != (h, w) or float(np.mean(am)) < 0.05:
            return None
    else:
        am = None

    grid_n = 64
    ys = np.linspace(0, h - 1, grid_n).astype(np.int32)
    xs = np.linspace(0, w - 1, grid_n).astype(np.int32)
    grid = arr[np.ix_(ys, xs)][..., :3]
    mask = am[np.ix_(ys, xs)] if am is not None else np.ones((grid_n, grid_n), dtype=bool)
    if int(np.count_nonzero(mask)) < 16:
        return None

    r = grid[..., 0]
    g = grid[..., 1]
    b = grid[..., 2]
    rgb_sum = r + g + b + 1e-4
    rg = (r - g) / rgb_sum
    yb = (0.5 * (r + g) - b) / rgb_sum
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    lum_valid = lum[mask]
    lum_z = np.clip((lum - float(np.mean(lum_valid))) / (float(np.std(lum_valid)) + 0.05), -2.5, 2.5)

    def _hist_block(y0f, y1f, x0f, x1f, b_rg, b_yb, b_z, weight):
        r0 = int(round(y0f * grid_n))
        r1 = max(r0 + 1, int(round(y1f * grid_n)))
        c0 = int(round(x0f * grid_n))
        c1 = max(c0 + 1, int(round(x1f * grid_n)))
        m = mask[r0:r1, c0:c1]
        dim = b_rg + b_yb + b_z
        if int(np.count_nonzero(m)) == 0:
            return np.zeros(dim, dtype=np.float32)
        parts = []
        h_rg, _ = np.histogram(rg[r0:r1, c0:c1][m], bins=b_rg, range=(-0.6, 0.6))
        parts.append(h_rg.astype(np.float32))
        h_yb, _ = np.histogram(yb[r0:r1, c0:c1][m], bins=b_yb, range=(-0.6, 0.6))
        parts.append(h_yb.astype(np.float32))
        if b_z > 0:
            h_z, _ = np.histogram(lum_z[r0:r1, c0:c1][m], bins=b_z, range=(-2.5, 2.5))
            parts.append(h_z.astype(np.float32))
        vec = np.concatenate(parts, axis=0)
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-8:
            vec = (vec / nrm) * math.sqrt(float(weight))
        else:
            vec = np.zeros(dim, dtype=np.float32)
        return vec

    hair_vec = _hist_block(0.05, 0.32, 0.22, 0.78, 4, 4, 4, 0.35)
    collar_vec = _hist_block(0.76, 0.98, 0.15, 0.85, 6, 6, 4, 0.35)
    face_vec = _hist_block(0.30, 0.72, 0.28, 0.72, 4, 4, 0, 0.10)

    gx = np.zeros((grid_n, grid_n), dtype=np.float32)
    gy = np.zeros((grid_n, grid_n), dtype=np.float32)
    gx_ok = mask[:, 1:-1] & mask[:, :-2] & mask[:, 2:]
    gy_ok = mask[1:-1, :] & mask[:-2, :] & mask[2:, :]
    gx[:, 1:-1] = np.where(gx_ok, 0.5 * (lum_z[:, 2:] - lum_z[:, :-2]), 0.0)
    gy[1:-1, :] = np.where(gy_ok, 0.5 * (lum_z[2:, :] - lum_z[:-2, :]), 0.0)

    grad_vals = []
    corners = ((0, 0), (0, 3), (3, 0), (3, 3))
    for cy in range(4):
        r0 = 8 + cy * 12
        r1 = r0 + 12
        for cx in range(4):
            c0 = 8 + cx * 12
            c1 = c0 + 12
            cm = mask[r0:r1, c0:c1]
            if int(np.count_nonzero(cm)) == 0:
                if (cy, cx) in corners:
                    grad_vals.append(0.0)
                else:
                    grad_vals.extend((0.0, 0.0))
            else:
                cgx = gx[r0:r1, c0:c1][cm]
                cgy = gy[r0:r1, c0:c1][cm]
                if (cy, cx) in corners:
                    grad_vals.append(float(np.mean(np.sqrt(cgx * cgx + cgy * cgy))))
                else:
                    grad_vals.append(float(np.mean(cgx)))
                    grad_vals.append(float(np.mean(cgy)))
    grad_vec = np.asarray(grad_vals, dtype=np.float32)
    g_nrm = float(np.linalg.norm(grad_vec))
    if g_nrm > 1e-8:
        grad_vec = (grad_vec / g_nrm) * math.sqrt(0.20)
    else:
        grad_vec = np.zeros(28, dtype=np.float32)

    sig = np.concatenate([hair_vec, collar_vec, face_vec, grad_vec], axis=0).astype(np.float32)
    total_nrm = float(np.linalg.norm(sig))
    if total_nrm < 1e-6 or not np.all(np.isfinite(sig)):
        return None
    return (sig / total_nrm).astype(np.float32, copy=False)


def _match_anchor_in_pool(query_sig, candidates, *, sim_thresh):
    """Select best matching anchor candidate with distinct-person ambiguity margin guard."""
    if query_sig is None or not candidates:
        return None
    scored = []
    for cand in candidates:
        csig = cand.get("sig")
        if csig is None:
            continue
        sim = float(np.dot(query_sig, csig))
        if math.isfinite(sim):
            scored.append((sim, cand))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_sim, best_cand = scored[0]
    if best_sim < float(sim_thresh):
        return None
    best_sig = best_cand["sig"]
    second_sim = None
    for sim, cand in scored[1:]:
        inter_sim = float(np.dot(best_sig, cand["sig"]))
        if inter_sim < ANCHOR_DISTINCT_SIM_CAP:
            second_sim = sim
            break
    if second_sim is not None and (best_sim - second_sim) < ANCHOR_AMBIGUITY_MARGIN:
        return None
    return best_cand["crop"]


def _build_external_anchor_pool(ref_arr, *, canvas_h, canvas_w, detector_name=None):
    """Build external anchor pool from validated ref_images using cached detector or upper-center crop."""
    if ref_arr is None:
        return []
    detected = _try_detect_ref_crops(ref_arr, detector_name=detector_name)
    r_cnt = int(ref_arr.shape[0])
    pool = []
    for idx in range(r_cnt):
        raw_crop = None
        if isinstance(detected, (list, tuple)) and idx < len(detected) and detected[idx] is not None:
            raw_crop = np.ascontiguousarray(detected[idx], dtype=np.float32)
        if raw_crop is None or raw_crop.ndim != 3 or raw_crop.shape[0] < 4 or raw_crop.shape[1] < 4:
            raw_crop = _upper_center_portrait_crop(ref_arr[idx])
        crop_rgb = np.ascontiguousarray(raw_crop[..., :3], dtype=np.float32)
        alpha_mask = (raw_crop[..., 3] > REF_IMAGES_ALPHA_MIN) if int(raw_crop.shape[-1]) >= 4 else None
        sig = _extract_appearance_signature_64d(crop_rgb, alpha_mask=alpha_mask)
        if sig is None:
            continue
        resized_crop = _resize_rgb_hwc(crop_rgb, canvas_h, canvas_w)
        pool.append({"sig": sig, "crop": resized_crop})
    return pool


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


def _resolve_span_canvas_size(
    base_canvas,
    span_face_px,
    span_alpha,
    *,
    adaptive_denoise,
    spatial_compression=8,
):
    """Adapt crop canvas size to active face scale with a VAE spatial-compression safety floor."""
    base = int(base_canvas)
    min_canvas = 384 if int(spatial_compression) >= 16 else 320
    fpx = np.asarray(span_face_px, dtype=np.float32)
    alpha = np.asarray(span_alpha, dtype=np.float32)
    strong_mask = alpha >= 0.50
    active_mask = strong_mask if bool(np.any(strong_mask)) else (alpha >= ADAPTIVE_SKIP_ALPHA)
    active_px = fpx[active_mask] if bool(np.any(active_mask)) else fpx
    span_max_face_px = float(np.max(active_px)) if active_px.size > 0 else float(base)
    if not adaptive_denoise or base <= min_canvas:
        return base, span_max_face_px
    if span_max_face_px < 80.0:
        return min(base, min_canvas), span_max_face_px
    if span_max_face_px < 130.0:
        return min(base, max(384, min_canvas)), span_max_face_px
    return base, span_max_face_px


def _apply_mild_unsharp_3x3(crops_np, strength=0.15):
    """Apply fast separable 3x3 unsharp mask to [N, H, W, 3] float32 crops prior to downsampling stitch."""
    s = float(strength)
    if s <= 0.0 or crops_np.ndim != 4 or int(crops_np.shape[1]) < 3 or int(crops_np.shape[2]) < 3:
        return crops_np
    p = np.pad(crops_np, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    h_blur = 0.25 * p[:, :, :-2, :] + 0.50 * p[:, :, 1:-1, :] + 0.25 * p[:, :, 2:, :]
    blur = 0.25 * h_blur[:, :-2, :, :] + 0.50 * h_blur[:, 1:-1, :, :] + 0.25 * h_blur[:, 2:, :, :]
    return np.ascontiguousarray(np.clip(crops_np + s * (crops_np - blur), 0.0, 1.0), dtype=np.float32)


def _apply_low_freq_lighting_lock(refined_crops, src_crops, track_rects):
    """Suppress single-frame exposure flicker via 5-frame reflective Gaussian residual smoothing."""
    seg_len, canvas_h, canvas_w, _ = refined_crops.shape
    if seg_len <= 1:
        return refined_crops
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
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "refine"
    CATEGORY = "image/postprocessing"
    DESCRIPTION = (
        "Standalone region refinement node across video and image models using the workflow's "
        "loaded MODEL, VAE, and conditioning, with multi-shot isolation, adaptive denoise, "
        "identity anchoring, and temporal chunking."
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

        # Require native 57-symbol engine API before allocating or running model stages.
        native = _require_enhance_lib()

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
                if not adaptive_denoise:
                    alpha_eff = vis_mask
                else:
                    alpha_eff = np.ascontiguousarray(alpha * vis_mask, dtype=np.float32)
                max_alpha = float(np.max(alpha_eff)) if seg_len > 0 else 0.0
                needs_diff = bool(
                    run_diffusion
                    and (
                        (not adaptive_denoise and bool(np.any(vis_mask > 0.0)))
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

        out_buf_f32 = None

        def _ensure_out_buf():
            nonlocal out_buf_f32
            if out_buf_f32 is None:
                out_buf_f32 = np.array(src_rgb_f32, dtype=np.float32, copy=True, order="C")
            return out_buf_f32

        modified = False
        if any_needs_diffusion:
            adapter = select_refine_adapter(model, vae, n_frames)
            canvas_h, canvas_w, _ = adapter.align_geometry(model, vae, canvas_i, n_frames)
            _r_t_vae, r_s_vae = probe_vae_compression(vae, model)
            chunk_spec = adapter.temporal_chunk_spec(model, vae)
            free_vram_bytes = _query_free_vram_bytes()

            det_name = None
            raw_meta = region_track.get("meta")
            if isinstance(raw_meta, dict) and isinstance(raw_meta.get("detector"), str):
                det_name = raw_meta.get("detector")

            ext_pool = []
            self_pool = []
            query_sigs = {}
            if identity_anchor:
                ext_pool = _build_external_anchor_pool(
                    ref_arr, canvas_h=canvas_h, canvas_w=canvas_w, detector_name=det_name
                )
                need_track_crops = bool(ext_pool or total_tracks >= 2)
                if not need_track_crops:
                    for seg_idx, seg in enumerate(segments):
                        if seg["num_tracks"] == 0 or (seg["frame_end"] - seg["frame_start"]) < 2:
                            continue
                        for t_idx in range(seg["num_tracks"]):
                            tm = track_meta[(seg_idx, t_idx)]
                            t_star = tm["t_star"]
                            if (
                                float(tm["face_px"][t_star]) >= ANCHOR_MIN_FACE_PX
                                and float(tm["sharpness"][t_star]) >= ANCHOR_MIN_SHARP
                            ):
                                need_track_crops = True
                                break
                        if need_track_crops:
                            break
                if need_track_crops:
                    for seg_idx, seg in enumerate(segments):
                        if seg["num_tracks"] == 0:
                            continue
                        s, e = seg["frame_start"], seg["frame_end"]
                        seg_src = src_rgb_f32[s:e]
                        for t_idx in range(seg["num_tracks"]):
                            tm = track_meta[(seg_idx, t_idx)]
                            t_star = tm["t_star"]
                            t_boxes = seg["crop_boxes"][t_idx]
                            t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                            best_crop = _call_native_crop(
                                native,
                                seg_src[t_star : t_star + 1],
                                t_boxes[t_star : t_star + 1],
                                t_rolls[t_star : t_star + 1] if t_rolls is not None else None,
                                canvas_h=canvas_h,
                                canvas_w=canvas_w,
                                pad_to_frames=0,
                            )[0]
                            q_sig = _extract_appearance_signature_64d(best_crop)
                            query_sigs[(seg_idx, t_idx)] = q_sig
                            if (
                                q_sig is not None
                                and float(tm["face_px"][t_star]) >= ANCHOR_MIN_FACE_PX
                                and float(tm["sharpness"][t_star]) >= ANCHOR_MIN_SHARP
                            ):
                                self_pool.append({
                                    "track_key": (seg_idx, t_idx),
                                    "face_px": float(tm["face_px"][t_star]),
                                    "sig": q_sig,
                                    "crop": best_crop,
                                })

            anchor_lat_cache = {}
            try:
                with _temporary_dense_model(model) as work_model:
                    for seg_idx, seg in enumerate(segments):
                        if seg["num_tracks"] == 0:
                            continue
                        s, e = seg["frame_start"], seg["frame_end"]
                        seg_len = e - s
                        sf_head, sf_tail = _compute_segment_seam_fade(seg)
                        seg_src = src_rgb_f32[s:e]
                        p_period, _p_init, p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))

                        for t_idx in range(seg["num_tracks"]):
                            tm = track_meta[(seg_idx, t_idx)]
                            t_boxes = seg["crop_boxes"][t_idx]
                            t_rects = seg["region_rects_norm"][t_idx]
                            t_weights = seg["frame_weights"][t_idx]
                            t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None

                            if not tm["needs_diff"]:
                                if deshine_f == 0.0:
                                    continue
                                crops_np = _call_native_crop(
                                    native,
                                    seg_src,
                                    t_boxes,
                                    t_rolls,
                                    canvas_h=canvas_h,
                                    canvas_w=canvas_w,
                                    pad_to_frames=0,
                                )
                                _call_native_stitch_inplace(
                                    native,
                                    _ensure_out_buf()[s:e],
                                    np.ascontiguousarray(crops_np[:seg_len], dtype=np.float32),
                                    t_boxes,
                                    t_rects,
                                    t_weights,
                                    t_rolls,
                                    mask_mode=mask_mode,
                                    color_match=cmatch_f,
                                    de_shine=deshine_f,
                                    seam_fade_head=sf_head,
                                    seam_fade_tail=sf_tail,
                                )
                                modified = True
                                continue

                            matched_anchor = None
                            if identity_anchor:
                                q_sig = query_sigs.get((seg_idx, t_idx))
                                if ext_pool:
                                    matched_anchor = _match_anchor_in_pool(
                                        q_sig, ext_pool, sim_thresh=ANCHOR_EXT_SIM_THRESH
                                    )
                                if matched_anchor is None and self_pool:
                                    med_px = float(np.median(tm["face_px"]))
                                    eligible_self = [
                                        c
                                        for c in self_pool
                                        if c["track_key"] != (seg_idx, t_idx)
                                        and c["face_px"] >= ANCHOR_MIN_SCALE_GAIN * med_px
                                    ]
                                    matched_anchor = _match_anchor_in_pool(
                                        q_sig, eligible_self, sim_thresh=ANCHOR_SELF_SIM_THRESH
                                    )
                                    if matched_anchor is None and seg_len >= 2:
                                        active_px = tm["face_px"][t_weights > 0.5]
                                        if active_px.size == 0:
                                            active_px = tm["face_px"]
                                        p25_px = float(np.percentile(active_px, 25))
                                        t_star = tm["t_star"]
                                        if (
                                            float(tm["face_px"][t_star]) >= ANCHOR_MIN_SCALE_GAIN * p25_px
                                            and float(tm["sharpness"][t_star]) >= ANCHOR_MIN_SHARP
                                        ):
                                            for c in self_pool:
                                                if c["track_key"] == (seg_idx, t_idx):
                                                    matched_anchor = c["crop"]
                                                    break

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

                            track_seed = (seed_i + (seg_idx * 31 + t_idx) * 1009) & 0xFFFFFFFFFFFFFFFF
                            anchor_ndim = (
                                adapter.anchor_latent_ndim(work_model) if matched_anchor is not None else None
                            )
                            for span_s, span_e in active_spans:
                                span_len = span_e - span_s
                                span_src = seg_src[span_s:span_e]
                                span_boxes = np.ascontiguousarray(t_boxes[span_s:span_e], dtype=np.float32)
                                span_rects = np.ascontiguousarray(t_rects[span_s:span_e], dtype=np.float32)
                                span_weights = np.ascontiguousarray(t_weights[span_s:span_e], dtype=np.float32)
                                span_rolls = (
                                    np.ascontiguousarray(t_rolls[span_s:span_e], dtype=np.float32)
                                    if t_rolls is not None
                                    else None
                                )
                                span_alpha = active_alpha[span_s:span_e]
                                span_face_px = face_px_arr[span_s:span_e]

                                span_canvas_req, span_max_face_px = _resolve_span_canvas_size(
                                    canvas_i,
                                    span_face_px,
                                    span_alpha,
                                    adaptive_denoise=adaptive_denoise,
                                    spatial_compression=r_s_vae,
                                )
                                span_canvas_h, span_canvas_w, _ = adapter.align_geometry(
                                    model, vae, span_canvas_req, span_len
                                )
                                span_anchor = matched_anchor
                                span_anchor_key = (
                                    (id(matched_anchor), span_canvas_h, span_canvas_w, id(vae))
                                    if (matched_anchor is not None and anchor_ndim is not None)
                                    else None
                                )
                                span_pre_anchor = (
                                    anchor_lat_cache.get(span_anchor_key)
                                    if span_anchor_key is not None
                                    else None
                                )
                                if (
                                    span_pre_anchor is None
                                    and span_anchor is not None
                                    and (
                                        int(span_anchor.shape[0]) != span_canvas_h
                                        or int(span_anchor.shape[1]) != span_canvas_w
                                    )
                                ):
                                    span_anchor = _resize_rgb_hwc(span_anchor, span_canvas_h, span_canvas_w)

                                src_crops_np = _call_native_crop(
                                    native,
                                    span_src,
                                    span_boxes,
                                    span_rolls,
                                    canvas_h=span_canvas_h,
                                    canvas_w=span_canvas_w,
                                    pad_to_frames=0,
                                )
                                assembled_np = np.empty_like(src_crops_np)
                                frame_ran_diff = np.zeros(span_len, dtype=bool)
                                span_chunks = _plan_temporal_chunks(
                                    span_len, chunk_i, overlap_i, chunk_spec, free_vram_bytes=free_vram_bytes
                                )
                                span_lat_base = (span_s // p_period) * p_lat if p_period > 1 else 0
                                prev_e = 0

                                for chunk_idx, (cw_s, cw_e, local_lat_offset) in enumerate(span_chunks):
                                    chunk_len = cw_e - cw_s
                                    w_s = span_s + cw_s
                                    w_e = span_s + cw_e
                                    t_lat_offset = span_lat_base + local_lat_offset
                                    alpha_chunk = float(np.max(alpha_arr[w_s:w_e])) if adaptive_denoise else 1.0
                                    skip_chunk = adaptive_denoise and (
                                        alpha_chunk < ADAPTIVE_SKIP_ALPHA or denoise_f * alpha_chunk < 0.02
                                    )
                                    if skip_chunk:
                                        chunk_refined_np = src_crops_np[cw_s:cw_e]
                                    else:
                                        frame_ran_diff[cw_s:cw_e] = True
                                        if span_pre_anchor is None and span_anchor_key is not None:
                                            span_pre_anchor = _encode_anchor_latent(
                                                vae, span_anchor, target_ndim=anchor_ndim
                                            )
                                            if span_pre_anchor is not None:
                                                anchor_lat_cache[span_anchor_key] = span_pre_anchor
                                        chunk_denoise = (
                                            max(0.04, denoise_f * alpha_chunk) if adaptive_denoise else denoise_f
                                        )
                                        chunk_t = torch.from_numpy(
                                            np.ascontiguousarray(src_crops_np[cw_s:cw_e], dtype=np.float32)
                                        )
                                        extra_ref_kw = (
                                            {"preencoded_anchor_lat": span_pre_anchor}
                                            if span_pre_anchor is not None
                                            else {}
                                        )
                                        refined_t = adapter.refine_crop_sequence(
                                            work_model,
                                            vae,
                                            chunk_t,
                                            positive,
                                            negative,
                                            num_frames=chunk_len,
                                            steps=steps_i,
                                            denoise=chunk_denoise,
                                            cfg=cfg_f,
                                            seed=track_seed,
                                            anchor_crop=span_anchor,
                                            latent_frame_offset=t_lat_offset,
                                            **extra_ref_kw,
                                        )
                                        chunk_refined_np = np.ascontiguousarray(
                                            refined_t[:chunk_len, ..., :3]
                                            .detach()
                                            .to(device="cpu", dtype=torch.float32)
                                            .clamp(0.0, 1.0)
                                            .numpy(),
                                            dtype=np.float32,
                                        )
                                        if not np.all(np.isfinite(chunk_refined_np)):
                                            raise RuntimeError(
                                                "QuantFuncRegionRefine: refined crops contain non-finite values"
                                            )
                                        if chunk_refined_np.shape[1:3] != assembled_np.shape[1:3]:
                                            import torch.nn.functional as f_nn  # noqa: PLC0415

                                            tgt_h, tgt_w = int(assembled_np.shape[1]), int(assembled_np.shape[2])
                                            ref_nchw = (
                                                torch.from_numpy(chunk_refined_np)
                                                .permute(0, 3, 1, 2)
                                                .contiguous()
                                            )
                                            resized_nhwc = (
                                                f_nn.interpolate(
                                                    ref_nchw,
                                                    size=(tgt_h, tgt_w),
                                                    mode="bilinear",
                                                    align_corners=False,
                                                )
                                                .permute(0, 2, 3, 1)
                                                .clamp(0.0, 1.0)
                                            )
                                            chunk_refined_np = np.ascontiguousarray(
                                                resized_nhwc.numpy(), dtype=np.float32
                                            )
                                        del chunk_t, refined_t

                                    if chunk_idx == 0:
                                        assembled_np[cw_s:cw_e] = chunk_refined_np
                                    else:
                                        ov = prev_e - cw_s
                                        if ov > 0:
                                            k_idx = np.arange(ov, dtype=np.float32)
                                            w_cos = (
                                                0.5 * (1.0 - np.cos(math.pi * (k_idx + 0.5) / float(ov)))
                                            ).reshape(ov, 1, 1, 1)
                                            assembled_np[cw_s:prev_e] = (
                                                (1.0 - w_cos) * assembled_np[cw_s:prev_e]
                                                + w_cos * chunk_refined_np[:ov]
                                            )
                                            if cw_e > prev_e:
                                                assembled_np[prev_e:cw_e] = chunk_refined_np[ov:]
                                        else:
                                            assembled_np[cw_s:cw_e] = chunk_refined_np
                                    prev_e = cw_e

                                if span_len >= 2:
                                    assembled_np = _apply_low_freq_lighting_lock(assembled_np, src_crops_np, span_rects)

                                if span_max_face_px < 80.0 and bool(np.any(frame_ran_diff)):
                                    if bool(np.all(frame_ran_diff)):
                                        assembled_np = _apply_mild_unsharp_3x3(assembled_np, strength=0.15)
                                    else:
                                        assembled_np[frame_ran_diff] = _apply_mild_unsharp_3x3(
                                            assembled_np[frame_ran_diff], strength=0.15
                                        )

                                if adaptive_denoise:
                                    if deshine_f == 0.0:
                                        m_blend_1d = _smoothstep(
                                            span_alpha, ADAPTIVE_SKIP_ALPHA, ADAPTIVE_STITCH_RAMP_TOP
                                        ).astype(np.float32, copy=False)
                                        m_blend_1d[~frame_ran_diff] = 0.0
                                        blended_np = np.ascontiguousarray(assembled_np, dtype=np.float32)
                                        stitch_weights = np.ascontiguousarray(span_weights * m_blend_1d, dtype=np.float32)
                                    else:
                                        m_blend = _smoothstep(span_alpha, 0.0, ADAPTIVE_STITCH_RAMP_TOP).reshape(
                                            span_len, 1, 1, 1
                                        )
                                        blended_np = np.ascontiguousarray(
                                            np.clip((1.0 - m_blend) * src_crops_np + m_blend * assembled_np, 0.0, 1.0),
                                            dtype=np.float32,
                                        )
                                        stitch_weights = span_weights
                                else:
                                    blended_np = np.ascontiguousarray(assembled_np, dtype=np.float32)
                                    stitch_weights = span_weights

                                span_sf_head = sf_head if span_s == 0 else 0
                                span_sf_tail = sf_tail if span_e == seg_len else 0
                                _call_native_stitch_inplace(
                                    native,
                                    _ensure_out_buf()[s + span_s : s + span_e],
                                    blended_np,
                                    span_boxes,
                                    span_rects,
                                    stitch_weights,
                                    span_rolls,
                                    mask_mode=mask_mode,
                                    color_match=cmatch_f,
                                    de_shine=deshine_f,
                                    seam_fade_head=span_sf_head,
                                    seam_fade_tail=span_sf_tail,
                                )
                                modified = True
                                del src_crops_np, assembled_np, blended_np
                            if free_vram_bytes is not None and int(free_vram_bytes) < 16 * 1024**3:
                                _soft_empty_comfy_cache()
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
                for t_idx in range(seg["num_tracks"]):
                    t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                    crops_np = _call_native_crop(
                        native,
                        seg_src,
                        seg["crop_boxes"][t_idx],
                        t_rolls,
                        canvas_h=canvas_h,
                        canvas_w=canvas_w,
                        pad_to_frames=0,
                    )
                    refined_np = np.ascontiguousarray(crops_np[:seg_len], dtype=np.float32)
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
                    )
                    modified = True

        if not modified or out_buf_f32 is None:
            return (images,)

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
