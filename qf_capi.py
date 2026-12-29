"""qf_native.qf_capi -- frozen 25-symbol qf_* C-API ABI declarations and ColdNeed value object.

Pure stdlib (ctypes + typing) with zero side effects at import time.
Structs and function signatures mirror include/qf_capi.h verbatim.
"""
import ctypes
import json
import os
import re
from typing import NamedTuple, Optional
from urllib.parse import urlsplit

# qf_status_t (include/qf_capi.h)
QF_OK = 0
QF_ERR_INVALID_ARG = 1
QF_ERR_BACKEND = 2
QF_ERR_OOM = 3
QF_ERR_IO = 4
QF_ERR_INTERNAL = 5
QF_ERR_BUSY = 6
QF_ERR_AUTH = 7
QF_ERR_UNSUPPORTED = 8

# qf_dtype_t (include/qf_capi.h)
QF_DTYPE_FP32 = 0
QF_DTYPE_FP16 = 1
QF_DTYPE_BF16 = 2
QF_DTYPE_INT8 = 3
QF_DTYPE_INT32 = 4
QF_DTYPE_FP8_E4M3 = 5
QF_DTYPE_INT4_PACKED = 6
QF_DTYPE_E2M1_PACKED = 7
QF_FP32, QF_FP16, QF_BF16 = QF_DTYPE_FP32, QF_DTYPE_FP16, QF_DTYPE_BF16

# Capability bits & limits (include/qf_capi.h)
QF_ATTN_CAP_FP16 = 1 << 0
QF_ATTN_CAP_INT8 = 1 << 1
QF_ATTN_CAP_INT4 = 1 << 2
QF_MAX_STEP_REFS = 16
QF_UINT64_MAX = (1 << 64) - 1


# -- Frozen 8 C structs (include/qf_capi.h) ----------------------------------

class QFAuthConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("server_url", ctypes.c_char_p),
        ("api_key", ctypes.c_char_p),
        ("cache_dir", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("plugin_promo_code", ctypes.c_char_p),
        ("fallback_endpoints", ctypes.c_char_p),
    ]


class QFDeviceCaps(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("backend_type", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("arch_code", ctypes.c_int32),
        ("compute_unit_count", ctypes.c_int32),
        ("total_vram_bytes", ctypes.c_uint64),
        ("free_vram_bytes", ctypes.c_uint64),
        ("attn_caps_mask", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("backend_feature_flags", ctypes.c_uint64),
        ("device_name", ctypes.c_char * 128),
        ("uuid_hex", ctypes.c_char * 65),
        ("plugin_path", ctypes.c_char * 512),
    ]


class QFXfmCreateParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("weights_path", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("config_json", ctypes.c_char_p),
    ]


class QFVramEstimate(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("resident_weight_bytes", ctypes.c_uint64),
        ("min_offload_bytes", ctypes.c_uint64),
        ("working_set_floor_bytes", ctypes.c_uint64),
        ("recommended_offload_mode", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class QFSessionBeginParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("num_steps", ctypes.c_int32),
        ("max_context_dims", ctypes.c_int32 * 3),
        ("cond_dtype", ctypes.c_int32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFStepParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("latent_in", ctypes.c_void_p),
        ("velocity_out", ctypes.c_void_p),
        ("velocity_out_capacity", ctypes.c_uint64),
        ("dims", ctypes.c_int32 * 5),
        ("dtype", ctypes.c_int32),
        ("sigma", ctypes.c_float),
        ("step_index", ctypes.c_int32),
        ("total_steps", ctypes.c_int32),
        ("context", ctypes.c_void_p),
        ("context_dims", ctypes.c_int32 * 3),
        ("context_dtype", ctypes.c_int32),
        ("cfg_context_key", ctypes.c_uint64),
        ("producer_stream", ctypes.c_size_t),
    ]


class QFStepAvParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", QFStepParams),
        ("audio_latent_in", ctypes.c_void_p),
        ("audio_velocity_out", ctypes.c_void_p),
        ("audio_velocity_out_capacity", ctypes.c_uint64),
        ("audio_dims", ctypes.c_int32 * 4),
        ("audio_dtype", ctypes.c_int32),
        ("audio_scale", ctypes.c_float),
        ("audio_reference_active", ctypes.c_uint32),
    ]


class QFStepRefsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", QFStepParams),
        ("num_refs", ctypes.c_int32),
        ("ref_latents", ctypes.POINTER(ctypes.c_void_p)),
        ("ref_dims", ctypes.POINTER(ctypes.c_int32)),
        ("image_slots", ctypes.POINTER(ctypes.c_int32)),
    ]


class ColdNeed(NamedTuple):
    """Cold create-time VRAM estimate from qf_xfm_estimate_vram."""

    bytes: Optional[int]
    note: Optional[str] = None
    min_offload_bytes: Optional[int] = None
    working_set_floor_bytes: Optional[int] = None
    recommended_offload_mode: Optional[int] = None

    @property
    def resident_weight_bytes(self):
        return self.bytes

    def effective_model_bytes(self, total_vram_bytes=None, vram_budget_bytes=0):
        """Budget- and VRAM-aware effective model bytes for ComfyUI pre-create eviction planning."""
        if self.bytes is None:
            return 0
        resident = int(self.bytes)
        min_off = int(self.min_offload_bytes or 0)
        work = int(self.working_set_floor_bytes or 0)
        phys = int(total_vram_bytes) if (total_vram_bytes is not None and total_vram_bytes > 0) else 0
        budget = int(vram_budget_bytes) if (vram_budget_bytes is not None and vram_budget_bytes > 0) else 0
        eff_total = min(phys, budget) if (phys > 0 and budget > 0) else (phys or budget)
        fits_phys = eff_total > 0 and (resident + work) <= (eff_total * 9) // 10
        is_offload = (self.recommended_offload_mode == 1) or (eff_total > 0 and min_off > 0 and not fits_phys)
        if not is_offload or min_off <= 0:
            return resident
        if eff_total > 0 and not fits_phys:
            target = (eff_total * 17) // 20 - work
            return min(resident, max(min_off, target))
        return min(resident, min_off)


# -- Frozen 25-symbol qf_* C-API binding -------------------------------------

_V = ctypes.c_void_p
_CAPI_SIGNATURES = (
    ("qf_version", ctypes.c_char_p, []),
    ("qf_last_error", ctypes.c_char_p, []),
    ("qf_set_log_level", None, [ctypes.c_int]),
    ("qf_get_log_level", ctypes.c_int, []),
    ("qf_set_log_stderr", None, [ctypes.c_int]),
    ("qf_auth_configure", ctypes.c_int, [ctypes.POINTER(QFAuthConfig)]),
    ("qf_auth_set_api_key", ctypes.c_int, [_V, ctypes.c_char_p]),
    ("qf_device_query_caps", ctypes.c_int, [ctypes.c_int32, ctypes.POINTER(QFDeviceCaps)]),
    ("qf_xfm_estimate_vram", ctypes.c_int, [ctypes.POINTER(QFXfmCreateParams), ctypes.POINTER(QFVramEstimate)]),
    ("qf_default_xfm_create_params", QFXfmCreateParams, []),
    ("qf_xfm_create", ctypes.c_int, [ctypes.POINTER(QFXfmCreateParams), ctypes.POINTER(_V)]),
    ("qf_xfm_destroy", None, [_V]),
    ("qf_xfm_set_loras", ctypes.c_int, [_V, ctypes.c_char_p]),
    ("qf_xfm_unload_vram", ctypes.c_int, [_V, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_xfm_resident_vram_bytes", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_xfm_vram_need_bytes", ctypes.c_int,
     [_V, ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_default_session_begin_params", QFSessionBeginParams, []),
    ("qf_default_step_params", QFStepParams, []),
    ("qf_default_step_av_params", QFStepAvParams, []),
    ("qf_default_step_refs_params", QFStepRefsParams, []),
    ("qf_xfm_session_begin", ctypes.c_int, [_V, ctypes.POINTER(QFSessionBeginParams), ctypes.POINTER(_V)]),
    ("qf_xfm_step", ctypes.c_int, [_V, ctypes.POINTER(QFStepParams)]),
    ("qf_xfm_step_av", ctypes.c_int, [_V, ctypes.POINTER(QFStepAvParams)]),
    ("qf_xfm_step_refs", ctypes.c_int, [_V, ctypes.POINTER(QFStepRefsParams)]),
    ("qf_xfm_session_end", ctypes.c_int, [_V]),
)

__all__ = [
    "QF_OK", "QF_ERR_INVALID_ARG", "QF_ERR_BACKEND", "QF_ERR_OOM", "QF_ERR_IO",
    "QF_ERR_INTERNAL", "QF_ERR_BUSY", "QF_ERR_AUTH", "QF_ERR_UNSUPPORTED",
    "QF_DTYPE_FP32", "QF_DTYPE_FP16", "QF_DTYPE_BF16", "QF_DTYPE_INT8", "QF_DTYPE_INT32",
    "QF_DTYPE_FP8_E4M3", "QF_DTYPE_INT4_PACKED", "QF_DTYPE_E2M1_PACKED",
    "QF_FP32", "QF_FP16", "QF_BF16",
    "QF_ATTN_CAP_FP16", "QF_ATTN_CAP_INT8", "QF_ATTN_CAP_INT4",
    "QF_MAX_STEP_REFS", "QF_UINT64_MAX",
    "QFAuthConfig", "QFDeviceCaps", "QFXfmCreateParams", "QFVramEstimate",
    "QFSessionBeginParams", "QFStepParams", "QFStepAvParams", "QFStepRefsParams",
    "ColdNeed", "_CAPI_SIGNATURES",
]


# -- Optional v0.0.27 4-symbol native enhancement C-API (symbols 54..57) ------
# Intentionally kept outside frozen 25-symbol _CAPI_SIGNATURES and 35-symbol
# __all__ so older host libraries (25..53 symbols) load cleanly without ABI drift.

QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL = 1 << 0
QF_ENHANCE_PLAN_FLAG_V2_TRACKER = 1 << 1
QF_ENHANCE_PLAN_FLAGS_KNOWN_MASK = 0x03

QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE = 1 << 0
QF_ENHANCE_CROP_FLAG_SRC_IS_DEV = 1 << 8
QF_ENHANCE_CROP_FLAG_OUT_IS_DEV = 1 << 9
QF_ENHANCE_CROP_FLAG_FORCE_HOST = 1 << 10
QF_ENHANCE_CROP_FLAGS_KNOWN_MASK = 0x0701

QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK = 1 << 0
QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK = 1 << 1
QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE = 1 << 2
QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE = 1 << 3
QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH = 1 << 4
QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE = 1 << 5
QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK = 1 << 6
QF_ENHANCE_STITCH_FLAG_BASE_IS_DEV = 1 << 8
QF_ENHANCE_STITCH_FLAG_REFINED_IS_DEV = 1 << 9
QF_ENHANCE_STITCH_FLAG_CROPS_IS_DEV = 1 << 9
QF_ENHANCE_STITCH_FLAG_OUT_IS_DEV = 1 << 10
QF_ENHANCE_STITCH_FLAG_FORCE_HOST = 1 << 11
QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK = 0x0F7F

QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS = 0
QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV = 1

QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO = 1 << 1

QF_ENHANCE_CURVE_SIMPLE = 0
QF_ENHANCE_CURVE_CURVED_4STEP = 1
QF_ENHANCE_CURVE_FLEX_STD = 2
QF_ENHANCE_CURVE_FLEX_SHARP = 3
QF_ENHANCE_CURVE_OPENH3_REGEN = 4
QF_ENHANCE_CURVE_OPENH3_REGEN_IC = 5
QF_ENHANCE_CURVE_PSSR_FLOW = 6


class QFRegionDet(ctypes.Structure):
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


class QFEnhancePlanRegionsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("num_frames", ctypes.c_int32),
        ("frame_width", ctypes.c_int32),
        ("frame_height", ctypes.c_int32),
        ("detections", ctypes.POINTER(QFRegionDet)),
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


class QFEnhanceCropRegionsParams(ctypes.Structure):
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


class QFEnhanceStitchRegionsParams(ctypes.Structure):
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


class QFEnhanceProgressiveStepParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("mode", ctypes.c_int32),
        ("curve_preset", ctypes.c_int32),
        ("num_steps", ctypes.c_int32),
        ("shift_video", ctypes.c_float),
        ("shift_audio", ctypes.c_float),
        ("sigma_km1", ctypes.c_float),
        ("sigma_k", ctypes.c_float),
        ("noise_scale", ctypes.c_float),
        ("audio_scale", ctypes.c_float),
        ("out_video_sigmas", ctypes.POINTER(ctypes.c_float)),
        ("out_audio_sigmas", ctypes.POINTER(ctypes.c_float)),
        ("sigmas_capacity", ctypes.c_size_t),
        ("video_x0_high", ctypes.POINTER(ctypes.c_float)),
        ("video_noise_high", ctypes.POINTER(ctypes.c_float)),
        ("out_video_resume", ctypes.POINTER(ctypes.c_float)),
        ("video_numel", ctypes.c_size_t),
        ("audio_x_km1", ctypes.POINTER(ctypes.c_float)),
        ("audio_x0_km1", ctypes.POINTER(ctypes.c_float)),
        ("out_audio_resume", ctypes.POINTER(ctypes.c_float)),
        ("audio_numel", ctypes.c_size_t),
        ("flags", ctypes.c_uint32),
        ("options_json", ctypes.c_char_p),
    ]


_OPTIONAL_ENHANCE_CAPI_SIGNATURES = (
    ("qf_enhance_plan_regions", ctypes.c_int, [ctypes.POINTER(QFEnhancePlanRegionsParams)]),
    ("qf_enhance_crop_regions", ctypes.c_int, [ctypes.POINTER(QFEnhanceCropRegionsParams)]),
    ("qf_enhance_stitch_regions", ctypes.c_int, [ctypes.POINTER(QFEnhanceStitchRegionsParams)]),
    ("qf_enhance_progressive_step", ctypes.c_int, [ctypes.POINTER(QFEnhanceProgressiveStepParams)]),
)


# -- Optional v0.0.28 ABI v17 incremental C-API (symbols 58..85) -------------
# Kept outside frozen 25-symbol _CAPI_SIGNATURES and 35-symbol __all__ so older
# host libraries (<0.0.28, 25..57 symbols) continue loading cleanly.

QF_DTYPE_FP4_E2M1_PACKED = 7
QF_DTYPE_UINT8 = 9

QF_VAE_LAYOUT_BCTHW = 0
QF_VAE_LAYOUT_BTHWC = 1
QF_VAE_COLOR_RAW = 0
QF_VAE_COLOR_RGB_01 = 1
QF_VAE_COLOR_RGB_U8 = 2
QF_VAE_COLOR_RGB_NEG1_1 = 3
QF_VAE_TEMPORAL_AUTO = 0
QF_VAE_TEMPORAL_SOL_ALIGNED = 1
QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS = 2

QF_VAE_FLAG_APPLY_LATENT_DENORM = 1 << 0
QF_VAE_FLAG_LATENT_IS_HOST = 1 << 1
QF_VAE_FLAG_OUTPUT_IS_HOST = 1 << 2

QF_AUDIO_VAE_FLAG_INPUT_IS_HOST = 1 << 0
QF_AUDIO_VAE_FLAG_OUTPUT_IS_HOST = 1 << 1
QF_AUDIO_VAE_FLAGS_KNOWN_MASK = 0x03

QF_AUDIO_VAE_EX_FLAG_INPUT_IS_HOST = 1 << 0
QF_AUDIO_VAE_EX_FLAG_OUTPUT_IS_HOST = 1 << 1
QF_AUDIO_VAE_EX_FLAGS_KNOWN_MASK = 0x03

QF_UPSCALER_FLAG_INPUT_IS_HOST = 1 << 0
QF_UPSCALER_FLAG_OUTPUT_IS_HOST = 1 << 1
QF_UPSCALER_FLAGS_KNOWN_MASK = 0x03

QF_VSR_POST_OP_LANCZOS4_RESIZE = 0
QF_VSR_POST_OP_STATIC_LATENT_STABILIZE = 1
QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE = 2
QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE = 3
QF_VSR_POST_FLAG_INPUT_IS_HOST = 1 << 0
QF_VSR_POST_FLAG_OUTPUT_IS_HOST = 1 << 1
QF_VSR_POST_FLAGS_KNOWN_MASK = 0x03
QF_VSR_POST_MAX_ELEMENTS = 256 * 1024 * 1024

QF_VSR_STEP_FLAG_COND_IS_HOST = 1 << 0
QF_VSR_STEP_FLAG_RESET_CACHE = 1 << 1
QF_VSR_STEP_FLAG_USE_NEG_COND = 1 << 2
QF_VSR_STEP_FLAGS_KNOWN_MASK = 0x07

QF_VAE_COND_FLAG_IS_HOST = 1 << 0
QF_VAE_COND_FLAG_RESET_STREAM_MEM = 1 << 1
QF_VAE_COND_FLAG_STREAM_CONTINUE = 1 << 2
QF_VAE_COND_FLAGS_KNOWN_MASK = 0x07

QF_VSR_COLOR_NONE = 0
QF_VSR_COLOR_WAVELET = 1
QF_VSR_COLOR_LAB = 2
QF_VSR_COLOR_OKLAB = 3
QF_VSR_COLOR_ADAIN = 4
QF_VSR_COLOR_FLAG_SRC_IS_HOST = 1 << 0
QF_VSR_COLOR_FLAG_REF_IS_HOST = 1 << 1
QF_VSR_COLOR_FLAG_DST_IS_HOST = 1 << 2
QF_VSR_COLOR_FLAG_LAYOUT_BTHWC = 1 << 3
QF_VSR_COLOR_FLAGS_KNOWN_MASK = 0x0F

QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD = 1 << 0
QF_UPSCALE_TILE_FLAGS_KNOWN_MASK = 0x01
QF_UPSCALE_MAX_PLANNED_TILES = 4096

QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST = 1 << 0
QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY = 1 << 1
QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST = 1 << 2
QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST = 1 << 3
QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST = 1 << 4
QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST = 1 << 5
QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK = 0x3F

QF_MAX_REPORTED_GPUS = 16


class QFVaeDecodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("latent_in", ctypes.c_void_p),
        ("pixels_out", ctypes.c_void_p),
        ("pixels_out_capacity", ctypes.c_uint64),
        ("dims", ctypes.c_int32 * 5),
        ("latent_dtype", ctypes.c_int32),
        ("out_dtype", ctypes.c_int32),
        ("out_layout", ctypes.c_int32),
        ("color_space", ctypes.c_int32),
        ("temporal_mode", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("t_global_offset", ctypes.c_int32),
        ("tile_h", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("tile_overlap", ctypes.c_int32),
        ("tile_t", ctypes.c_int32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFVaeEncodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("pixels_in", ctypes.c_void_p),
        ("latent_out", ctypes.c_void_p),
        ("latent_out_capacity", ctypes.c_uint64),
        ("dims", ctypes.c_int32 * 5),
        ("pixels_dtype", ctypes.c_int32),
        ("out_dtype", ctypes.c_int32),
        ("in_layout", ctypes.c_int32),
        ("color_space", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("tile_h", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("tile_overlap", ctypes.c_int32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFAudioVaeCreateParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("weights_path", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("config_json", ctypes.c_char_p),
    ]


class QFAudioVaeEncodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("pcm_in", ctypes.c_void_p),
        ("latent_out", ctypes.c_void_p),
        ("latent_out_capacity", ctypes.c_uint64),
        ("batch", ctypes.c_int32),
        ("channels", ctypes.c_int32),
        ("num_samples", ctypes.c_int32),
        ("sample_rate", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFAudioVaeDecodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("latent_in", ctypes.c_void_p),
        ("pcm_out", ctypes.c_void_p),
        ("pcm_out_capacity", ctypes.c_uint64),
        ("batch", ctypes.c_int32),
        ("channels", ctypes.c_int32),
        ("latent_steps", ctypes.c_int32),
        ("sample_rate", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFAudioVaeInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("arch", ctypes.c_char * 32),
        ("latent_channels", ctypes.c_int32),
        ("latent_freq_bins", ctypes.c_int32),
        ("audio_channels", ctypes.c_int32),
        ("input_sample_rate", ctypes.c_int32),
        ("output_sample_rate", ctypes.c_int32),
        ("mel_hop_length", ctypes.c_int32),
        ("latent_downsample_factor", ctypes.c_int32),
        ("has_encoder", ctypes.c_uint32),
        ("has_bwe", ctypes.c_uint32),
    ]


class QFAudioVaeDecodeExParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("latent_in", ctypes.c_void_p),
        ("latent_in_bytes", ctypes.c_uint64),
        ("pcm_out", ctypes.c_void_p),
        ("pcm_out_capacity", ctypes.c_uint64),
        ("latent_dims", ctypes.c_int32 * 4),
        ("latent_dtype", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFAudioVaeEncodeExParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("pcm_in", ctypes.c_void_p),
        ("pcm_in_bytes", ctypes.c_uint64),
        ("latent_out", ctypes.c_void_p),
        ("latent_out_capacity", ctypes.c_uint64),
        ("batch", ctypes.c_int32),
        ("in_channels", ctypes.c_int32),
        ("num_samples", ctypes.c_int32),
        ("input_sample_rate", ctypes.c_int32),
        ("out_dtype", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFUpscalerCreateParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("weights_path", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("config_json", ctypes.c_char_p),
    ]


class QFUpscalerRunParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("latent_in", ctypes.c_void_p),
        ("latent_in_bytes", ctypes.c_uint64),
        ("latent_out", ctypes.c_void_p),
        ("latent_out_capacity", ctypes.c_uint64),
        ("in_dims", ctypes.c_int32 * 5),
        ("target_latent_t", ctypes.c_int32),
        ("target_latent_h", ctypes.c_int32),
        ("target_latent_w", ctypes.c_int32),
        ("scale_override", ctypes.c_float),
        ("in_dtype", ctypes.c_int32),
        ("out_dtype", ctypes.c_int32),
        ("sharpness", ctypes.c_int32),
        ("tile_h", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("tile_overlap", ctypes.c_int32),
        ("chunk_t", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("producer_stream", ctypes.c_size_t),
        ("options_json", ctypes.c_char_p),
    ]


class QFStepRoi(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("target_patch_y0", ctypes.c_int32),
        ("target_patch_x0", ctypes.c_int32),
        ("target_full_ph", ctypes.c_int32),
        ("target_full_pw", ctypes.c_int32),
        ("ref_patch_y0", ctypes.c_int32),
        ("ref_patch_x0", ctypes.c_int32),
        ("ref_patch_h", ctypes.c_int32),
        ("ref_patch_w", ctypes.c_int32),
    ]


class QFEnhanceVsrPostprocessParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("op_mode", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("xfm_ctx", ctypes.c_void_p),
        ("producer_stream", ctypes.c_size_t),
        ("src_a", ctypes.c_void_p),
        ("src_a_bytes", ctypes.c_uint64),
        ("src_b", ctypes.c_void_p),
        ("src_b_bytes", ctypes.c_uint64),
        ("dst", ctypes.c_void_p),
        ("dst_capacity", ctypes.c_uint64),
        ("dims_a", ctypes.c_int32 * 5),
        ("dims_b", ctypes.c_int32 * 5),
        ("dtype", ctypes.c_int32),
        ("options_json", ctypes.c_char_p),
    ]


class QFStepVsrParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", QFStepParams),
        ("cond_tensor", ctypes.c_void_p),
        ("cond_tensor_bytes", ctypes.c_uint64),
        ("cond_dims", ctypes.c_int32 * 5),
        ("cond_dtype", ctypes.c_int32),
        ("stream_chunk_index", ctypes.c_int32),
        ("tile_index", ctypes.c_int32),
        ("vsr_flags", ctypes.c_uint32),
        ("topk_ratio", ctypes.c_float),
        ("kv_ratio", ctypes.c_float),
        ("local_range", ctypes.c_int32),
        ("upscale_factor", ctypes.c_int32),
        ("options_json", ctypes.c_char_p),
    ]


class QFVaeDecodeCondParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", QFVaeDecodeParams),
        ("cond_pixels", ctypes.c_void_p),
        ("cond_pixels_bytes", ctypes.c_uint64),
        ("cond_dims", ctypes.c_int32 * 5),
        ("cond_dtype", ctypes.c_int32),
        ("cond_layout", ctypes.c_int32),
        ("cond_color_space", ctypes.c_int32),
        ("tile_index", ctypes.c_int32),
        ("detail", ctypes.c_float),
        ("cond_flags", ctypes.c_uint32),
    ]


class QFVsrColorFixParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("vae_ctx", ctypes.c_void_p),
        ("xfm_ctx", ctypes.c_void_p),
        ("src_frames", ctypes.c_void_p),
        ("src_frames_bytes", ctypes.c_uint64),
        ("ref_frames", ctypes.c_void_p),
        ("ref_frames_bytes", ctypes.c_uint64),
        ("dst_frames", ctypes.c_void_p),
        ("dst_frames_cap", ctypes.c_uint64),
        ("dims", ctypes.c_int32 * 5),
        ("dtype", ctypes.c_int32),
        ("color_space", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("luminance_weight", ctypes.c_float),
        ("fidelity_blend", ctypes.c_float),
        ("wavelet_levels", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("producer_stream", ctypes.c_size_t),
    ]


class QFUpscaleTileRect(ctypes.Structure):
    _fields_ = [
        ("in_x0", ctypes.c_int32),
        ("in_y0", ctypes.c_int32),
        ("in_x1", ctypes.c_int32),
        ("in_y1", ctypes.c_int32),
        ("pad_right", ctypes.c_int32),
        ("pad_bottom", ctypes.c_int32),
        ("out_x0", ctypes.c_int32),
        ("out_y0", ctypes.c_int32),
        ("out_x1", ctypes.c_int32),
        ("out_y1", ctypes.c_int32),
        ("feather_left", ctypes.c_int32),
        ("feather_top", ctypes.c_int32),
        ("feather_right", ctypes.c_int32),
        ("feather_bottom", ctypes.c_int32),
        ("tile_index", ctypes.c_int32),
    ]


class QFUpscaleTilePlanParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("full_height", ctypes.c_int32),
        ("full_width", ctypes.c_int32),
        ("num_frames", ctypes.c_int32),
        ("scale_factor", ctypes.c_int32),
        ("target_full_height", ctypes.c_int32),
        ("target_full_width", ctypes.c_int32),
        ("align_multiple", ctypes.c_int32),
        ("tile_h", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("overlap_h", ctypes.c_int32),
        ("overlap_w", ctypes.c_int32),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("bytes_per_out_px", ctypes.c_uint64),
        ("rank", ctypes.c_int32),
        ("world_size", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("out_tiles", ctypes.POINTER(QFUpscaleTileRect)),
        ("out_tiles_cap", ctypes.c_int32),
        ("out_num_tiles", ctypes.POINTER(ctypes.c_int32)),
        ("out_eff_tile_h", ctypes.POINTER(ctypes.c_int32)),
        ("out_eff_tile_w", ctypes.POINTER(ctypes.c_int32)),
    ]


class QFEnhanceFlowLockParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("num_frames", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("src_crops", ctypes.c_void_p),
        ("src_crops_bytes", ctypes.c_size_t),
        ("refined_crops", ctypes.c_void_p),
        ("refined_crops_bytes", ctypes.c_size_t),
        ("frame_weights", ctypes.POINTER(ctypes.c_float)),
        ("frame_weights_bytes", ctypes.c_size_t),
        ("out_crops", ctypes.c_void_p),
        ("out_crops_capacity", ctypes.c_size_t),
        ("blend_strength", ctypes.c_float),
        ("fb_threshold_px", ctypes.c_float),
        ("color_reject_thresh", ctypes.c_float),
        ("pyramid_levels", ctypes.c_int32),
        ("lk_window_radius", ctypes.c_int32),
        ("lk_iters", ctypes.c_int32),
        ("options_json", ctypes.c_char_p),
    ]


class QFGpuHwEntry(ctypes.Structure):
    _fields_ = [
        ("physical_index", ctypes.c_int32),
        ("sm_arch", ctypes.c_int32),
        ("gpu_class", ctypes.c_uint32),
        ("device_name", ctypes.c_char * 128),
        ("uuid_str", ctypes.c_char * 40),
    ]


class QFHardwareIdsInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("queried_device_id", ctypes.c_int32),
        ("visible_gpu_count", ctypes.c_int32),
        ("physical_gpu_count", ctypes.c_int32),
        ("used_nvml", ctypes.c_uint32),
        ("matched_physical_index", ctypes.c_int32),
        ("machine_gpu_uuid", ctypes.c_char * 40),
        ("machine_fingerprint_sha256", ctypes.c_char * 65),
        ("entry_count", ctypes.c_uint32),
        ("entries", QFGpuHwEntry * QF_MAX_REPORTED_GPUS),
    ]


class QFLicenseTierInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("valid", ctypes.c_uint32),
        ("in_grace_period", ctypes.c_uint32),
        ("days_until_hard_cutoff", ctypes.c_int32),
        ("gpu_count_bound", ctypes.c_uint32),
        ("allow_pro_cards", ctypes.c_uint32),
        ("binding_epoch", ctypes.c_uint64),
        ("lease_seq", ctypes.c_uint64),
        ("last_verified_at", ctypes.c_int64),
        ("soft_refresh_at", ctypes.c_int64),
        ("hard_expire_at", ctypes.c_int64),
        ("entitlement_end_at", ctypes.c_int64),
        ("feature_mask", ctypes.c_uint64),
        ("model_allow_mask", ctypes.c_uint64),
        ("tier", ctypes.c_char * 16),
        ("mode", ctypes.c_char * 24),
        ("status_code", ctypes.c_char * 48),
    ]


_OPTIONAL_AUDIO_CAPI_SIGNATURES = (
    ("qf_default_audio_vae_create_params", QFAudioVaeCreateParams, []),
    ("qf_default_audio_vae_encode_params", QFAudioVaeEncodeParams, []),
    ("qf_default_audio_vae_decode_params", QFAudioVaeDecodeParams, []),
    ("qf_audio_vae_estimate_vram", ctypes.c_int, [ctypes.POINTER(QFAudioVaeCreateParams), ctypes.POINTER(QFVramEstimate)]),
    ("qf_audio_vae_create", ctypes.c_int, [ctypes.POINTER(QFAudioVaeCreateParams), ctypes.POINTER(_V)]),
    ("qf_audio_vae_destroy", None, [_V]),
    ("qf_audio_vae_encode", ctypes.c_int, [_V, ctypes.POINTER(QFAudioVaeEncodeParams)]),
    ("qf_audio_vae_decode", ctypes.c_int, [_V, ctypes.POINTER(QFAudioVaeDecodeParams)]),
    ("qf_audio_vae_unload_vram", ctypes.c_int, [_V, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_audio_vae_resident_vram_bytes", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_uint64)]),
)

_OPTIONAL_AUDIO_EX_CAPI_SIGNATURES = (
    ("qf_default_audio_vae_decode_ex_params", QFAudioVaeDecodeExParams, []),
    ("qf_default_audio_vae_encode_ex_params", QFAudioVaeEncodeExParams, []),
    ("qf_audio_vae_query_info", ctypes.c_int, [_V, ctypes.POINTER(QFAudioVaeInfo)]),
    (
        "qf_audio_vae_query_output_shape",
        ctypes.c_int,
        [
            _V,
            ctypes.POINTER(QFAudioVaeDecodeExParams),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
    ),
    ("qf_audio_vae_decode_ex", ctypes.c_int, [_V, ctypes.POINTER(QFAudioVaeDecodeExParams)]),
    ("qf_audio_vae_encode_ex", ctypes.c_int, [_V, ctypes.POINTER(QFAudioVaeEncodeExParams)]),
)

_OPTIONAL_UPSCALER_CAPI_SIGNATURES = (
    ("qf_default_upscaler_create_params", QFUpscalerCreateParams, []),
    ("qf_default_upscaler_run_params", QFUpscalerRunParams, []),
    ("qf_upscaler_estimate_vram", ctypes.c_int, [ctypes.POINTER(QFUpscalerCreateParams), ctypes.POINTER(QFVramEstimate)]),
    ("qf_upscaler_create", ctypes.c_int, [ctypes.POINTER(QFUpscalerCreateParams), ctypes.POINTER(_V)]),
    ("qf_upscaler_destroy", None, [_V]),
    ("qf_upscaler_run", ctypes.c_int, [_V, ctypes.POINTER(QFUpscalerRunParams)]),
    ("qf_upscaler_unload_vram", ctypes.c_int, [_V, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_upscaler_resident_vram_bytes", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_uint64)]),
)

_OPTIONAL_OPENH3_CAPI_SIGNATURES = (
    ("qf_xfm_set_sharp_branches", ctypes.c_int, [_V, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float]),
    ("qf_xfm_set_step_roi", ctypes.c_int, [_V, ctypes.POINTER(QFStepRoi)]),
    ("qf_enhance_vsr_postprocess", ctypes.c_int, [ctypes.POINTER(QFEnhanceVsrPostprocessParams)]),
)

_OPTIONAL_VSR_CAPI_SIGNATURES = (
    ("qf_default_step_vsr_params", QFStepVsrParams, []),
    ("qf_xfm_step_vsr", ctypes.c_int, [_V, ctypes.POINTER(QFStepVsrParams)]),
    ("qf_default_vae_decode_cond_params", QFVaeDecodeCondParams, []),
    ("qf_vae_decode_cond", ctypes.c_int, [_V, ctypes.POINTER(QFVaeDecodeCondParams)]),
    ("qf_default_vsr_color_fix_params", QFVsrColorFixParams, []),
    ("qf_vsr_color_fix", ctypes.c_int, [ctypes.POINTER(QFVsrColorFixParams)]),
    ("qf_default_upscale_tile_plan_params", QFUpscaleTilePlanParams, []),
    ("qf_upscale_plan_tiles", ctypes.c_int, [ctypes.POINTER(QFUpscaleTilePlanParams)]),
)

_OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES = (
    ("qf_enhance_flow_lock", ctypes.c_int, [ctypes.POINTER(QFEnhanceFlowLockParams)]),
)

_OPTIONAL_TRUST_CAPI_SIGNATURES = (
    ("qf_query_hardware_ids", ctypes.c_int, [ctypes.c_int32, ctypes.POINTER(QFHardwareIdsInfo)]),
    ("qf_get_license_tier_info", ctypes.c_int, [ctypes.c_int32, ctypes.c_char_p, ctypes.POINTER(QFLicenseTierInfo)]),
)

# -- Optional Universal Fast CLIP Text Encoder C-API (symbols #86..#94, T19-T7) --

QF_CLIP_ATTN_AUTO = 0
QF_CLIP_ATTN_INT8 = 1
QF_CLIP_ATTN_FP16 = 2
QF_CLIP_ATTN_INT4 = 3

QF_CLIP_SPARSE_OFF = 0
QF_CLIP_SPARSE_BALANCED = 1
QF_CLIP_SPARSE_FAST = 2

QF_CLIP_FMT_UNKNOWN = 0
QF_CLIP_FMT_NVFP4 = 1
QF_CLIP_FMT_INT8_CONVROT = 2
QF_CLIP_FMT_A8W4 = 3
QF_CLIP_FMT_MIXED = 4
QF_CLIP_FMT_CONVROT_W4A8 = 5
QF_CLIP_FMT_SYM_INT4 = 6
QF_CLIP_FMT_FP8 = 7
QF_CLIP_FMT_DENSE = 8

QF_CLIP_ARCH_UNKNOWN = 0
QF_CLIP_ARCH_QWEN3 = 1
QF_CLIP_ARCH_QWEN25_VL = 2
QF_CLIP_ARCH_MISTRAL = 3
QF_CLIP_ARCH_LLAMA = 4
QF_CLIP_ARCH_GEMMA4 = 5
QF_CLIP_ARCH_UMT5 = 6
QF_CLIP_ARCH_GEMMA3 = 7

QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM = 1 << 0
QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC = 1 << 1
QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC = 1 << 2
QF_CLIP_CFG_FLAG_KNOWN_MASK = 0x7

QF_CLIP_FLAG_FINAL_NORM_TAPS = 1 << 0
QF_CLIP_FLAG_OUTPUT_FP32 = 1 << 1
QF_CLIP_FLAG_RETURN_POOLED = 1 << 2
QF_CLIP_FLAG_FORCE_DENSE = 1 << 3
QF_CLIP_FLAG_HAS_MROPE_3D = 1 << 4
QF_CLIP_FLAG_OUTPUT_ALL_STACK = 1 << 5
QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD = 1 << 6
QF_CLIP_FLAG_VISION_ENCODE = 1 << 7
QF_CLIP_FLAG_KNOWN_MASK = 0xFF


class QFClipConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("attn_mode", ctypes.c_uint32),
        ("sparse_mode", ctypes.c_uint32),
        ("vram_budget_mb", ctypes.c_uint32),
        ("graph_mode", ctypes.c_uint32),
        ("arch_hint", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("config_json_utf8", ctypes.c_char_p),
    ]


class QFClipInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("arch", ctypes.c_uint32),
        ("weight_fmt", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("num_q_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("act_dtype", ctypes.c_uint32),
        ("has_vision_tower", ctypes.c_uint32),
        ("supports_current_sm", ctypes.c_uint32),
        ("estimated_weight_bytes", ctypes.c_uint64),
    ]


class QFClipEncodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("batch_size", ctypes.c_int32),
        ("seq_len", ctypes.c_int32),
        ("input_ids_host", ctypes.POINTER(ctypes.c_int32)),
        ("inputs_embeds_dev", ctypes.c_void_p),
        ("inputs_embeds_dtype", ctypes.c_uint32),
        ("attention_mask_host", ctypes.POINTER(ctypes.c_int32)),
        ("position_ids_host", ctypes.POINTER(ctypes.c_int32)),
        ("visual_pos_mask_host", ctypes.POINTER(ctypes.c_uint8)),
        ("deepstack_embeds_dev", ctypes.POINTER(ctypes.c_void_p)),
        ("num_deepstack", ctypes.c_int32),
        ("num_visual_tokens", ctypes.c_int32),
        ("tap_layers_host", ctypes.POINTER(ctypes.c_int32)),
        ("num_taps", ctypes.c_int32),
        ("single_int_pre_norm", ctypes.c_int32),
        ("out_hidden_dev", ctypes.c_void_p),
        ("out_hidden_bytes", ctypes.c_size_t),
        ("out_pooled_dev", ctypes.c_void_p),
        ("out_pooled_bytes", ctypes.c_size_t),
        ("stream_native", ctypes.c_void_p),
    ]


class QFClipEncodeParamsV2(ctypes.Structure):
    """Additive v0.0.31 V2 vision-encode extension of QFClipEncodeParams (200 B, LP64/LLP64 zero-hole)."""

    _fields_ = [
        ("base", QFClipEncodeParams),
        ("vision_patches_ptr", ctypes.c_void_p),
        ("vision_patches_bytes", ctypes.c_size_t),
        ("vision_patches_count", ctypes.c_int32),
        ("vision_patches_dtype", ctypes.c_uint32),
        ("vision_patches_is_host", ctypes.c_uint32),
        ("num_vision_grids", ctypes.c_int32),
        ("vision_grid_thw_host", ctypes.POINTER(ctypes.c_int32)),
        ("vision_out_deepstack_dev", ctypes.POINTER(ctypes.c_void_p)),
        ("vision_out_deepstack_bytes_each", ctypes.c_size_t),
        ("vision_out_num_deepstack", ctypes.c_int32),
        ("vision_flags", ctypes.c_uint32),
    ]


_OPTIONAL_CLIP_CAPI_SIGNATURES = (
    ("qf_clip_probe", ctypes.c_int, [ctypes.c_char_p, ctypes.POINTER(QFClipConfig), ctypes.POINTER(QFClipInfo)]),
    ("qf_clip_create", ctypes.c_int, [ctypes.c_char_p, ctypes.POINTER(QFClipConfig), ctypes.POINTER(_V)]),
    ("qf_clip_destroy", None, [_V]),
    ("qf_clip_get_info", ctypes.c_int, [_V, ctypes.POINTER(QFClipInfo)]),
    ("qf_clip_encode", ctypes.c_int, [_V, ctypes.POINTER(QFClipEncodeParams)]),
    (
        "qf_clip_set_runtime_options",
        ctypes.c_int,
        [_V, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
    ),
    ("qf_clip_unload_vram", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_clip_resident_vram_bytes", ctypes.c_int, [_V, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_clip_get_stats", ctypes.c_int, [_V, _V, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]),
)

ALL_OPTIONAL_V028_CAPI_SIGNATURES = (
    _OPTIONAL_AUDIO_EX_CAPI_SIGNATURES
    + _OPTIONAL_UPSCALER_CAPI_SIGNATURES
    + _OPTIONAL_OPENH3_CAPI_SIGNATURES
    + _OPTIONAL_VSR_CAPI_SIGNATURES
    + _OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES
    + _OPTIONAL_TRUST_CAPI_SIGNATURES
    + _OPTIONAL_CLIP_CAPI_SIGNATURES
)


def bind_optional_signatures(lib, signatures, *, cache_attr=None):
    """Non-intrusively probe and bind an optional C-API group without breaking <0.0.28 libraries."""
    if lib is None:
        return False
    fns = []
    for name, restype, argtypes in signatures:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            if cache_attr:
                try:
                    setattr(lib, cache_attr, False)
                except (AttributeError, TypeError):
                    pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    if cache_attr:
        try:
            setattr(lib, cache_attr, True)
        except (AttributeError, TypeError):
            pass
    return True


# -- Private v0.0.29/v0.0.30 auth-config, promo code & fallback helpers -------
# Kept outside frozen 35-symbol __all__ and free of module-level numeric constants.

_PLUGIN_PROMO_CODE_RE = re.compile(r"^[A-HJ-NP-Z2-9]{8}$", re.ASCII)
_ENV_PLUGIN_CODE_VARS = ("QUANTFUNC_PLUGIN_CODE", "QF_PLUGIN_CODE")
_ENV_FALLBACK_ENDPOINTS = "QF_FALLBACK_ENDPOINTS"
_CDLL_RUNTIME_VERSION_RE = re.compile(
    r"^(?:quantfunc\s+)?v?(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9._-]+)?$"
)
_CDLL_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


def _normalize_fallback_endpoints(raw) -> list[str]:
    """Normalize fallback_endpoints to validated, deduplicated HTTPS origin-only URLs."""
    max_entries = 8
    max_url_len = 512
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return []
    items = None
    if isinstance(raw, (list, tuple)):
        items = raw
    elif isinstance(raw, str):
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
            return []
        trimmed = raw.strip()
        if not trimmed or trimmed.lower() == "none" or trimmed == "[]":
            return []
        if trimmed.startswith("["):
            try:
                parsed_json = json.loads(trimmed)
            except ValueError:
                return []
            if not isinstance(parsed_json, list):
                return []
            items = parsed_json
        else:
            items = trimmed.split(",")
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in item):
            continue
        cleaned = item.strip().rstrip("/")
        if not cleaned or len(cleaned) > max_url_len:
            continue
        if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
            continue
        if any(ch in cleaned for ch in ("\\", "?", "#", "@")):
            continue
        try:
            parsed = urlsplit(cleaned)
            port = parsed.port
            host = parsed.hostname
        except ValueError:
            continue
        if parsed.scheme.lower() != "https":
            continue
        if parsed.username is not None or parsed.password is not None:
            continue
        if parsed.path or parsed.query or parsed.fragment:
            continue
        if parsed.netloc.endswith(":"):
            continue
        if port is not None and (port < 1 or port > 65535):
            continue
        if not host or host.startswith(".") or host.endswith(".") or ".." in host:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= max_entries:
            break
    return out


def _resolve_fallback_endpoints(user_doc=None, default_doc=None, *, env=None) -> list[str]:
    """Resolve fallback_endpoints: QF_FALLBACK_ENDPOINTS > user config key > default config key > []."""
    eff_env = os.environ if env is None else env
    if _ENV_FALLBACK_ENDPOINTS in eff_env:
        return _normalize_fallback_endpoints(eff_env.get(_ENV_FALLBACK_ENDPOINTS))
    if isinstance(user_doc, dict) and "fallback_endpoints" in user_doc:
        return _normalize_fallback_endpoints(user_doc["fallback_endpoints"])
    if isinstance(default_doc, dict) and "fallback_endpoints" in default_doc:
        return _normalize_fallback_endpoints(default_doc["fallback_endpoints"])
    return []


def _serialize_fallback_endpoints(raw) -> str:
    """Serialize normalized fallback_endpoints as a compact JSON array string (empty -> '[]')."""
    return json.dumps(_normalize_fallback_endpoints(raw), ensure_ascii=False, separators=(",", ":"))


def _normalize_plugin_promo_code(raw) -> str:
    """Validate and normalize an 8-char plugin promo code; return '' silently on invalid input."""
    if not isinstance(raw, str) or not raw or len(raw) > 128:
        return ""
    for ch in raw:
        code = ord(ch)
        if (code < 0x20 and code != 0x09) or code == 0x7F:
            return ""
    trimmed = raw.strip(" \t")
    if len(trimmed) != 8 or not trimmed.isascii():
        return ""
    upper = trimmed.upper()
    return upper if _PLUGIN_PROMO_CODE_RE.fullmatch(upper) else ""


def _resolve_env_plugin_promo_code() -> str:
    """Resolve plugin promo code from environment (QUANTFUNC_PLUGIN_CODE > QF_PLUGIN_CODE)."""
    for env_name in _ENV_PLUGIN_CODE_VARS:
        norm = _normalize_plugin_promo_code(os.environ.get(env_name, ""))
        if norm:
            return norm
    return ""


def _probe_cdll_engine_version_tuple(lib):
    """Pure-ctypes engine version probe fallback (zero qf_engine dependency, _CFuncPtr-safe)."""
    if lib is None:
        return None

    def _norm_ver(val):
        if isinstance(val, tuple) and len(val) >= 3:
            if all(isinstance(x, int) and not isinstance(x, bool) for x in val[:3]):
                return (val[0], val[1], val[2])
            return None
        if isinstance(val, str):
            s = val.strip()
            if _CDLL_SEMVER_RE.fullmatch(s):
                return tuple(int(p) for p in s.split("."))
        return None

    override = _norm_ver(getattr(lib, "_qf_engine_version", None))
    if override is not None:
        return override
    marker_ver = _norm_ver(getattr(lib, "_qf_marker_version", None))
    ver_fn = getattr(lib, "qf_version", None)
    if not callable(ver_fn):
        return None
    if isinstance(ver_fn, ctypes._CFuncPtr):
        try:
            ver_fn.restype = ctypes.c_char_p
            ver_fn.argtypes = []
        except (AttributeError, TypeError):
            pass
    try:
        raw = ver_fn()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    body = re.sub(r"^quantfunc\s+", "", stripped)
    if body.endswith("-pc"):
        runtime_ver = (0, 0, 0)
    else:
        m = _CDLL_RUNTIME_VERSION_RE.fullmatch(stripped)
        if m is None:
            return None
        runtime_ver = tuple(int(g) for g in m.groups())
    if marker_ver is not None:
        return min(marker_ver, runtime_ver)
    return runtime_ver


def _bind_and_build_auth_config(
    lib,
    *,
    server_url=None,
    api_key=None,
    cache_dir=None,
    device_id=0,
    plugin_promo_code=None,
    fallback_endpoints=None,
    engine_version_fn=None,
):
    """Lazily bind qf_auth_configure on real CDLLs and build a 40B/48B/56B-safe QFAuthConfig."""
    is_real_cdll = isinstance(lib, ctypes.CDLL)
    fn = getattr(lib, "qf_auth_configure", None)
    auth_cls = QFAuthConfig
    if is_real_cdll and isinstance(fn, ctypes._CFuncPtr):
        existing_argtypes = getattr(fn, "argtypes", None)
        if existing_argtypes is None:
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.POINTER(QFAuthConfig)]
        elif len(existing_argtypes) == 1:
            bound_cls = getattr(existing_argtypes[0], "_type_", None)
            if (
                isinstance(bound_cls, type)
                and issubclass(bound_cls, ctypes.Structure)
                and bound_cls.__name__ == "QFAuthConfig"
            ):
                auth_cls = bound_cls

    eff_ver = None
    if is_real_cdll:
        if callable(engine_version_fn):
            eff_ver = engine_version_fn(lib)
        else:
            eff_ver = _probe_cdll_engine_version_tuple(lib)
    has_promo_field = hasattr(auth_cls, "plugin_promo_code")
    has_fallback_field = hasattr(auth_cls, "fallback_endpoints")
    if is_real_cdll:
        if eff_ver is None or eff_ver < (0, 0, 29):
            abi_ver = 1
        elif eff_ver < (0, 0, 30):
            abi_ver = 2
        else:
            abi_ver = 3
    else:
        abi_ver = 3
    if not has_promo_field:
        abi_ver = 1
    elif not has_fallback_field and abi_ver > 2:
        abi_ver = 2

    b_url = server_url.encode("utf-8") if isinstance(server_url, str) else server_url
    b_key = api_key.encode("utf-8") if isinstance(api_key, str) else api_key
    b_cache = cache_dir.encode("utf-8") if isinstance(cache_dir, str) else cache_dir
    if abi_ver == 1:
        b_promo = None
        b_fallback = None
        struct_size = auth_cls.plugin_promo_code.offset if has_promo_field else ctypes.sizeof(auth_cls)
    elif abi_ver == 2:
        norm_promo = _normalize_plugin_promo_code(plugin_promo_code)
        b_promo = norm_promo.encode("utf-8") if norm_promo else None
        b_fallback = None
        struct_size = auth_cls.fallback_endpoints.offset if has_fallback_field else ctypes.sizeof(auth_cls)
    else:
        norm_promo = _normalize_plugin_promo_code(plugin_promo_code)
        b_promo = norm_promo.encode("utf-8") if norm_promo else None
        b_fallback = _serialize_fallback_endpoints(fallback_endpoints).encode("utf-8")
        struct_size = ctypes.sizeof(auth_cls)

    cfg_kwargs = {
        "struct_size": struct_size,
        "server_url": b_url,
        "api_key": b_key,
        "cache_dir": b_cache,
        "device_id": max(0, int(device_id)),
    }
    if has_promo_field:
        cfg_kwargs["plugin_promo_code"] = b_promo
    if has_fallback_field:
        cfg_kwargs["fallback_endpoints"] = b_fallback
    cfg = auth_cls(**cfg_kwargs)
    cfg._keep = [b_url, b_key, b_cache, b_promo, b_fallback]
    return cfg, fn
