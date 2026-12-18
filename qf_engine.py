"""qf_native.qf_engine -- ctypes bridge to QuantFunc PC Engine (25-symbol qf_* C-API).

Structs and function signatures mirror include/qf_capi.h verbatim.
Host libquantfunc.so has zero direct CUDA runtime imports; CUDA lives in the per-SM
consumer kernel plugin libquantfunc_kernels.so (or libquantfunc_kernels-12.so for CUDA 12).
"""
import atexit
import base64
import builtins
from collections import OrderedDict
import contextlib
from contextvars import ContextVar
import ctypes
import functools
import glob
import hashlib
import hmac
import http.client
import inspect
import ipaddress
import json
import logging
import math
import mmap
import operator
import os
import platform
import re
import secrets
import shutil
import socket
import ssl
import stat
import struct
import subprocess
import sys
import threading
import time
import traceback
import types
import urllib.error
import urllib.parse
import urllib.request
import weakref

if __package__:
    from .qf_capi import (
        QF_OK, QF_ERR_INVALID_ARG, QF_ERR_BACKEND, QF_ERR_OOM, QF_ERR_IO,  # noqa: F401
        QF_ERR_INTERNAL, QF_ERR_BUSY, QF_ERR_AUTH, QF_ERR_UNSUPPORTED,  # noqa: F401
        QF_DTYPE_FP32, QF_DTYPE_FP16, QF_DTYPE_BF16, QF_DTYPE_INT8, QF_DTYPE_INT32,  # noqa: F401
        QF_DTYPE_FP8_E4M3, QF_DTYPE_INT4_PACKED, QF_DTYPE_E2M1_PACKED,  # noqa: F401
        QF_DTYPE_UINT8,  # noqa: F401
        QF_FP32, QF_FP16, QF_BF16,  # noqa: F401
        QF_ATTN_CAP_FP16, QF_ATTN_CAP_INT8, QF_ATTN_CAP_INT4,  # noqa: F401
        QF_MAX_STEP_REFS, QF_UINT64_MAX,  # noqa: F401
        QFAuthConfig, QFDeviceCaps, QFXfmCreateParams, QFVramEstimate,  # noqa: F401
        QFSessionBeginParams, QFStepParams, QFStepAvParams, QFStepRefsParams,  # noqa: F401
        ColdNeed, _CAPI_SIGNATURES,
        QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL,  # noqa: F401
        QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK,  # noqa: F401
        QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK,  # noqa: F401
        QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE,  # noqa: F401
        QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK,  # noqa: F401
        QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS,  # noqa: F401
        QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV,  # noqa: F401
        QF_ENHANCE_CURVE_SIMPLE,  # noqa: F401
        QF_ENHANCE_CURVE_CURVED_4STEP,  # noqa: F401
        QF_ENHANCE_CURVE_FLEX_STD,  # noqa: F401
        QF_ENHANCE_CURVE_FLEX_SHARP,  # noqa: F401
        QFRegionDet,  # noqa: F401
        QFEnhancePlanRegionsParams,  # noqa: F401
        QFEnhanceCropRegionsParams,  # noqa: F401
        QFEnhanceStitchRegionsParams,  # noqa: F401
        QFEnhanceProgressiveStepParams,  # noqa: F401
        _OPTIONAL_ENHANCE_CAPI_SIGNATURES,
        QFVaeDecodeParams, QFVaeEncodeParams,
        QFAudioVaeCreateParams, QFAudioVaeEncodeParams, QFAudioVaeDecodeParams,  # noqa: F401
        QFAudioVaeInfo, QFAudioVaeDecodeExParams, QFAudioVaeEncodeExParams,  # noqa: F401
        QFUpscalerCreateParams, QFUpscalerRunParams,  # noqa: F401
        QFStepRoi, QFEnhanceVsrPostprocessParams,  # noqa: F401
        QFStepVsrParams, QFVaeDecodeCondParams, QFVsrColorFixParams,  # noqa: F401
        QFUpscaleTileRect, QFUpscaleTilePlanParams,  # noqa: F401
        QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD,  # noqa: F401
        QFEnhanceFlowLockParams,  # noqa: F401
        QFGpuHwEntry, QFHardwareIdsInfo, QFLicenseTierInfo,  # noqa: F401
        _OPTIONAL_AUDIO_CAPI_SIGNATURES,
        _OPTIONAL_AUDIO_EX_CAPI_SIGNATURES,
        _OPTIONAL_UPSCALER_CAPI_SIGNATURES,
        _OPTIONAL_OPENH3_CAPI_SIGNATURES,
        _OPTIONAL_VSR_CAPI_SIGNATURES,
        _OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES,
        _OPTIONAL_TRUST_CAPI_SIGNATURES,
        _OPTIONAL_CLIP_CAPI_SIGNATURES,
        QFClipConfig, QFClipInfo, QFClipEncodeParams,  # noqa: F401
        bind_optional_signatures,
        _normalize_plugin_promo_code,
        _resolve_env_plugin_promo_code,
        _bind_and_build_auth_config,
    )
    from . import qf_api_key as _qf_api_key
else:
    import importlib.util as _ilu
    _dir_here = os.path.dirname(os.path.abspath(__file__))
    _capi_path = os.path.join(_dir_here, "qf_capi.py")
    _capi = sys.modules.get("qf_capi")
    _capi_file = getattr(_capi, "__file__", None) if _capi is not None else None
    if _capi is None or not _capi_file or os.path.realpath(_capi_file) != os.path.realpath(_capi_path):
        _capi_spec = _ilu.spec_from_file_location("qf_capi", _capi_path)
        _capi = _ilu.module_from_spec(_capi_spec)
        sys.modules["qf_capi"] = _capi
        try:
            _capi_spec.loader.exec_module(_capi)
        except BaseException:
            sys.modules.pop("qf_capi", None)
            raise
    for _sym in (
        "QF_OK", "QF_ERR_INVALID_ARG", "QF_ERR_BACKEND", "QF_ERR_OOM", "QF_ERR_IO",
        "QF_ERR_INTERNAL", "QF_ERR_BUSY", "QF_ERR_AUTH", "QF_ERR_UNSUPPORTED",
        "QF_DTYPE_FP32", "QF_DTYPE_FP16", "QF_DTYPE_BF16", "QF_DTYPE_INT8", "QF_DTYPE_INT32",
        "QF_DTYPE_FP8_E4M3", "QF_DTYPE_INT4_PACKED", "QF_DTYPE_E2M1_PACKED",
        "QF_DTYPE_UINT8",
        "QF_FP32", "QF_FP16", "QF_BF16",
        "QF_ATTN_CAP_FP16", "QF_ATTN_CAP_INT8", "QF_ATTN_CAP_INT4",
        "QF_MAX_STEP_REFS", "QF_UINT64_MAX",
        "QFAuthConfig", "QFDeviceCaps", "QFXfmCreateParams", "QFVramEstimate",
        "QFSessionBeginParams", "QFStepParams", "QFStepAvParams", "QFStepRefsParams",
        "ColdNeed", "_CAPI_SIGNATURES",
        "QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL",
        "QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK",
        "QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK",
        "QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE",
        "QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK",
        "QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS",
        "QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV",
        "QF_ENHANCE_CURVE_SIMPLE",
        "QF_ENHANCE_CURVE_CURVED_4STEP",
        "QF_ENHANCE_CURVE_FLEX_STD",
        "QF_ENHANCE_CURVE_FLEX_SHARP",
        "QFRegionDet",
        "QFEnhancePlanRegionsParams",
        "QFEnhanceCropRegionsParams",
        "QFEnhanceStitchRegionsParams",
        "QFEnhanceProgressiveStepParams",
        "_OPTIONAL_ENHANCE_CAPI_SIGNATURES",
        "QFVaeDecodeParams", "QFVaeEncodeParams",
        "QFAudioVaeCreateParams", "QFAudioVaeEncodeParams", "QFAudioVaeDecodeParams",
        "QFAudioVaeInfo", "QFAudioVaeDecodeExParams", "QFAudioVaeEncodeExParams",
        "QFUpscalerCreateParams", "QFUpscalerRunParams",
        "QFStepRoi", "QFEnhanceVsrPostprocessParams",
        "QFStepVsrParams", "QFVaeDecodeCondParams", "QFVsrColorFixParams",
        "QFUpscaleTileRect", "QFUpscaleTilePlanParams",
        "QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD",
        "QFEnhanceFlowLockParams",
        "QFGpuHwEntry", "QFHardwareIdsInfo", "QFLicenseTierInfo",
        "_OPTIONAL_AUDIO_CAPI_SIGNATURES",
        "_OPTIONAL_AUDIO_EX_CAPI_SIGNATURES",
        "_OPTIONAL_UPSCALER_CAPI_SIGNATURES",
        "_OPTIONAL_OPENH3_CAPI_SIGNATURES",
        "_OPTIONAL_VSR_CAPI_SIGNATURES",
        "_OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES",
        "_OPTIONAL_TRUST_CAPI_SIGNATURES",
        "_OPTIONAL_CLIP_CAPI_SIGNATURES",
        "QFClipConfig", "QFClipInfo", "QFClipEncodeParams",
        "bind_optional_signatures",
        "_normalize_plugin_promo_code",
        "_resolve_env_plugin_promo_code",
        "_bind_and_build_auth_config",
    ):
        globals()[_sym] = getattr(_capi, _sym)
    _qf_api_key = sys.modules.get("qf_api_key")
    _ak_path = os.path.join(_dir_here, "qf_api_key.py")
    if _qf_api_key is None and os.path.isfile(_ak_path):
        _ak_spec = _ilu.spec_from_file_location("qf_api_key", _ak_path)
        _qf_api_key = _ilu.module_from_spec(_ak_spec)
        sys.modules["qf_api_key"] = _qf_api_key
        try:
            _ak_spec.loader.exec_module(_qf_api_key)
        except BaseException:
            sys.modules.pop("qf_api_key", None)
            raise
    del _ilu, _capi, _capi_path, _capi_file, _ak_path, _dir_here, _sym
    if "_capi_spec" in globals():
        del globals()["_capi_spec"]
    if "_ak_spec" in globals():
        del globals()["_ak_spec"]

# Pending LTX reference-audio borrows must survive model/handle GC until native cleanup.
# Zero lock nesting: _destroy_lock and _PENDING_OWNERS_LOCK are never held simultaneously;
# both use RLock so same-thread cyclic GC reentrancy cannot self-deadlock, and discards
# triggered while any _destroy_lock is held on the current thread are deferred until release.
_REFERENCE_AUDIO_PENDING_OWNERS = set()
_PENDING_OWNERS_LOCK = threading.RLock()
_PENDING_SNAPSHOT_STACK = []
_DEFERRED_PENDING_DISCARDS = []
_THREAD_DESTROY_STATE = threading.local()


def _enter_destroy_scope():
    _THREAD_DESTROY_STATE.depth = getattr(_THREAD_DESTROY_STATE, "depth", 0) + 1


def _exit_destroy_scope():
    depth = getattr(_THREAD_DESTROY_STATE, "depth", 0)
    new_depth = depth - 1 if depth > 1 else 0
    _THREAD_DESTROY_STATE.depth = new_depth
    if new_depth > 0:
        return []
    pending = getattr(_THREAD_DESTROY_STATE, "pending_discards", None)
    if not pending:
        return []
    _THREAD_DESTROY_STATE.pending_discards = None
    return pending


def _flush_pending_discards(items):
    if not items:
        return
    with _PENDING_OWNERS_LOCK:
        if _PENDING_SNAPSHOT_STACK:
            _DEFERRED_PENDING_DISCARDS.extend(items)
            return
        for handle in items:
            if not getattr(handle, "_reference_audio_pending", False):
                _REFERENCE_AUDIO_PENDING_OWNERS.discard(handle)


def _discard_or_defer_pending_owner(handle):
    if getattr(_THREAD_DESTROY_STATE, "depth", 0) > 0:
        pending = getattr(_THREAD_DESTROY_STATE, "pending_discards", None)
        if pending is None:
            pending = []
            _THREAD_DESTROY_STATE.pending_discards = pending
        pending.append(handle)
        return
    _flush_pending_discards([handle])


def _snapshot_pending_reference_audio_owners():
    """Return a thread-safe snapshot of handles with pending LTX reference-audio borrows."""
    with _PENDING_OWNERS_LOCK:
        _PENDING_SNAPSHOT_STACK.append(None)
        try:
            return list(_REFERENCE_AUDIO_PENDING_OWNERS)
        finally:
            _PENDING_SNAPSHOT_STACK.pop()
            if not _PENDING_SNAPSHOT_STACK and _DEFERRED_PENDING_DISCARDS:
                for handle in _DEFERRED_PENDING_DISCARDS:
                    if not getattr(handle, "_reference_audio_pending", False):
                        _REFERENCE_AUDIO_PENDING_OWNERS.discard(handle)
                _DEFERRED_PENDING_DISCARDS.clear()

_IS_WINDOWS = platform.system() == "Windows"
_IS_DARWIN = platform.system() == "Darwin"
_BIN_SUBDIR = "windows" if _IS_WINDOWS else ("darwin" if _IS_DARWIN else "linux")
_LIB_BASENAME = ("quantfunc.dll" if _IS_WINDOWS else
                 ("libquantfunc.dylib" if _IS_DARWIN else "libquantfunc.so"))
_KEYFILE_BASENAME = "config.json"
_ENV_SO_OVERRIDE = "QF_NATIVE_SO_PATH"
_ENV_KEYFILE_OVERRIDE = "QF_NATIVE_KEYFILE"
_ENV_KERNEL_PLUGIN_DIR = "QF_KERNEL_PLUGIN_DIR"
_ENV_ALLOW_UNVERIFIED_TOOLCHAIN = "QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN"
_ENV_AUTO_UPDATE = "QF_AUTO_UPDATE"
_ENV_ENGINE_BASE_URL = "QF_ENGINE_BASE_URL"
_ENV_ALLOW_PRIVATE_MIRROR = "QF_ALLOW_PRIVATE_MIRROR"
_ENV_ENGINE_MIRROR = "QF_ENGINE_MIRROR"
_ENV_OFFLINE_MANIFEST = "QF_ENGINE_OFFLINE_MANIFEST"
_ENV_LICENSE_PATH = "QF_LICENSE_PATH"
_TARGET_ENGINE_VERSION = "0.0.29"
_TARGET_KERNEL_PLUGIN_ABI = 17

# System V ELF constants for pure-stdlib DT_NEEDED parsing.
_SHT_DYNAMIC = 6
_DT_NULL = 0
_DT_NEEDED = 1

# Consumer 4-SM scope (Turing 75, Ampere 86, Ada 89, Blackwell 120).
_CONSUMER_SMS = (75, 86, 89, 120)
_MIN_NATIVE_BF16_SM = 80

# Minimum QuantFunc PC Engine versions for optional capabilities.
_MIN_ENGINE_VERSION_COND_SELECT = (0, 0, 26)
_MIN_ENGINE_VERSION_AUDIO_COND_SELECT = (0, 0, 27)
_MIN_ENGINE_VERSION_FAST_VAE = (0, 0, 27)
_MIN_ENGINE_VERSION_DUAL_XFM = (0, 0, 27)
_MIN_ENGINE_VERSION_V028 = (0, 0, 28)
_LEGACY_PLACEHOLDER_VERSION = (0, 0, 0)
_STRICT_RUNTIME_VERSION_RE = re.compile(
    r"^(?:quantfunc\s+)?v?(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9._-]+)?$"
)
_COND_SELECT_SESSION_KEYS = ("text_keep_plan", "step_ref_keep_masks", "cond_select_schedule")
_VALID_LORA_SCOPES = frozenset(("auto", "all", "ref_only", "ref_visual_only", "ref_audio_only"))

# Unified ABI v17 create config & session options allowlists (Phase 0 Lock v1.3: 22 & 43 keys)
CREATE_CONFIG_ALLOWLIST = frozenset({
    "model_arch", "config_path", "connectors_path", "attention_backend",
    "offload_mode", "pinned_memory", "vram_budget_mb", "act_scale_g32",
    "glu_fuse", "server_url", "api_key", "cache_dir", "keep_host_backup",
    "parallel", "pssr_draft_path", "pssr_empty_context_path", "sharp_branches_path",
    "aux_weights_path", "prompt_weights_path", "upscale_factor", "lq_proj_mode",
    "license_path",
})
SESSION_OPTIONS_ALLOWLIST = frozenset({
    "attention_backend", "step_cache_thresh", "block_cache_thresh",
    "cat_keep_ratio", "cat_external_signal", "sparse", "num_frames", "fps",
    "audio_dims", "av_sigma_shift_video", "av_sigma_shift_audio",
    "av_unprocessed_ctx", "av_conds", "text_vision_row_ranges",
    "frame_t_scales", "audio_frame_t_scales", "stg_blocks",
    "disable_av_cross_attn", "audio_ref_step_gating", "audio_cond_noise_aug",
    "idle_timeout_ms", "sample_sigmas", "rope_options", "ref_latents_method",
    "context_attention_biases", "text_keep_plan", "step_ref_keep_masks",
    "cond_select_schedule", "guidance", "attn_head_chunks",
    "additional_t_cond", "release_on_last_step", "peer_policy",
    "sharp_strength", "freeze_clean_audio", "video_cond_noise_aug",
    "hyperflow_endpoint_mode", "vsr_lcsa", "vsr_tile_index",
    "parallel_rank_pin", "refine_step_pct", "refine_algo", "refine_step_anchor",
})
DEFAULT_REFINE_ALGO = "int8convrot"
VALID_REFINE_ALGOS = frozenset((DEFAULT_REFINE_ALGO,))
VALID_REFINE_STEP_ANCHORS = frozenset(("auto", "first", "last"))
MAX_REFINE_STEPS = 64


def library_identity(lib):
    """Loaded image identity, not its filename (load_lib retains the CDLL)."""
    handle = getattr(lib, "_handle", None)
    return ("dso", int(handle)) if handle is not None else ("library", lib)


# ── Optional Host OOM Reclaim / Cancel Callbacks & 11-symbol Native VAE C-API ──
# Deliberately kept outside qf_capi.py (_CAPI_SIGNATURES=25, __all__=35) so
# older 0.0.24 host libraries remain 100% compatible without ABI mismatch.

QF_ERR_CANCELLED = 9

_QF_DTYPE_UINT8 = 9
_QF_VAE_LAYOUT_BCTHW = 0
_QF_VAE_LAYOUT_BTHWC = 1
_QF_VAE_COLOR_RAW = 0
_QF_VAE_COLOR_RGB_01 = 1
_QF_VAE_COLOR_RGB_U8 = 2
_QF_VAE_COLOR_RGB_NEG1_1 = 3
_QF_VAE_TEMPORAL_AUTO = 0
_QF_VAE_TEMPORAL_SOL_ALIGNED = 1
_QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS = 2

_QF_VAE_FLAG_APPLY_LATENT_DENORM = 1 << 0
_QF_VAE_FLAG_LATENT_IS_HOST = 1 << 1
_QF_VAE_FLAG_OUTPUT_IS_HOST = 1 << 2
_QF_VAE_FLAG_STILL_FRAME_SINGLE = 1 << 3
_QF_VAE_FLAG_FIRST_FRAME_DWD = 1 << 4
_QF_VAE_FLAGS_KNOWN_MASK = 0x1F

_QF_VAE_ENC_FLAG_APPLY_LATENT_NORM = 1 << 0
_QF_VAE_ENC_FLAG_PIXELS_IS_HOST = 1 << 1
_QF_VAE_ENC_FLAG_OUTPUT_IS_HOST = 1 << 2
_QF_VAE_ENC_FLAG_RETURN_MOMENTS = 1 << 3
_QF_VAE_ENC_FLAGS_KNOWN_MASK = 0x0F


class _QFVaeCreateParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("weights_path", ctypes.c_char_p),
        ("device_id", ctypes.c_int32),
        ("config_json", ctypes.c_char_p),
    ]


_QFVaeDecodeParams = QFVaeDecodeParams


class _QFVaeDecodeBatchParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("base", _QFVaeDecodeParams),
        ("num_items", ctypes.c_int32),
        ("latents_in", ctypes.POINTER(ctypes.c_void_p)),
        ("pixels_out", ctypes.POINTER(ctypes.c_void_p)),
        ("out_capacities", ctypes.POINTER(ctypes.c_uint64)),
    ]


_QFVaeEncodeParams = QFVaeEncodeParams


_V_OPT = ctypes.c_void_p
_OPTIONAL_VAE_CAPI_SIGNATURES = (
    ("qf_default_vae_create_params", _QFVaeCreateParams, []),
    ("qf_default_vae_decode_params", _QFVaeDecodeParams, []),
    ("qf_default_vae_decode_batch_params", _QFVaeDecodeBatchParams, []),
    ("qf_vae_estimate_vram", ctypes.c_int, [ctypes.POINTER(_QFVaeCreateParams), ctypes.POINTER(QFVramEstimate)]),
    ("qf_vae_create", ctypes.c_int, [ctypes.POINTER(_QFVaeCreateParams), ctypes.POINTER(_V_OPT)]),
    ("qf_vae_destroy", None, [_V_OPT]),
    ("qf_vae_query_output_shape", ctypes.c_int,
     [_V_OPT, ctypes.POINTER(_QFVaeDecodeParams), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_vae_decode", ctypes.c_int, [_V_OPT, ctypes.POINTER(_QFVaeDecodeParams)]),
    ("qf_vae_decode_batch", ctypes.c_int, [_V_OPT, ctypes.POINTER(_QFVaeDecodeBatchParams)]),
    ("qf_vae_unload_vram", ctypes.c_int, [_V_OPT, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_vae_resident_vram_bytes", ctypes.c_int, [_V_OPT, ctypes.POINTER(ctypes.c_uint64)]),
)

_OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES = (
    ("qf_default_vae_encode_params", _QFVaeEncodeParams, []),
    ("qf_vae_has_encoder", ctypes.c_int, [_V_OPT, ctypes.POINTER(ctypes.c_int32)]),
    ("qf_vae_query_encode_output_shape", ctypes.c_int,
     [_V_OPT, ctypes.POINTER(_QFVaeEncodeParams), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)]),
    ("qf_vae_encode", ctypes.c_int, [_V_OPT, ctypes.POINTER(_QFVaeEncodeParams)]),
)


_HOST_OOM_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_HOST_OOM_CB_LOCK = threading.Lock()
_HOST_OOM_CB_REF = None
_HOST_OOM_CB_FN = None
_HOST_OOM_CB_ATEXIT_REGISTERED = False

_STAGE_DIT_VRAM_CAP_PCT = 90
_STAGE_VAE_VRAM_CAP_PCT = 85
_STAGE_SAFETY_MARGIN_MIN_BYTES = 512 << 20
_STAGE_SAFETY_MARGIN_MAX_BYTES = 1536 << 20
_STAGE_SAFETY_MARGIN_PCT = 5
_STAGE_COMFY_RESERVE_CAP_DIV = 4

_STAGE_RECLAIM_TLS = threading.local()
_ACTIVE_STAGE_PATCHERS_LOCK = threading.RLock()
_ACTIVE_STAGE_PATCHERS = {}


def _get_comfy_model_management():
    _sys = sys
    if _sys is None or _sys.is_finalizing():
        return None
    cmm = _sys.modules.get("comfy.model_management")
    if cmm is None:
        comfy_pkg = _sys.modules.get("comfy")
        cmm = getattr(comfy_pkg, "model_management", None) if comfy_pkg is not None else None
    return cmm


@contextlib.contextmanager
def active_stage_patchers(*objs):
    """Mark patchers/models/engines as actively executing so stage or OOM reclaim never evicts them."""
    keys = []
    seen = set()
    for obj in objs:
        if obj is None:
            continue
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        keys.append((oid, obj))
    if not keys:
        yield
        return
    with _ACTIVE_STAGE_PATCHERS_LOCK:
        for oid, obj in keys:
            entry = _ACTIVE_STAGE_PATCHERS.get(oid)
            if entry is None:
                _ACTIVE_STAGE_PATCHERS[oid] = [obj, 1]
            else:
                entry[1] += 1
    try:
        yield
    finally:
        with _ACTIVE_STAGE_PATCHERS_LOCK:
            for oid, _obj in keys:
                entry = _ACTIVE_STAGE_PATCHERS.get(oid)
                if entry is not None:
                    entry[1] -= 1
                    if entry[1] <= 0:
                        _ACTIVE_STAGE_PATCHERS.pop(oid, None)


def _snapshot_active_stage_patchers():
    with _ACTIVE_STAGE_PATCHERS_LOCK:
        return tuple(entry[0] for entry in _ACTIVE_STAGE_PATCHERS.values())


def _normalize_cuda_device_for_reclaim(torch_mod, device):
    if device is None:
        try:
            idx = int(torch_mod.cuda.current_device())
            return torch_mod.device("cuda", idx)
        except Exception:  # noqa: BLE001
            return torch_mod.device("cuda", 0)
    if isinstance(device, bool):
        return None
    if isinstance(device, int):
        return torch_mod.device("cuda", device) if device >= 0 else None
    if getattr(device, "type", None) != "cuda":
        return None
    idx = getattr(device, "index", None)
    if idx is None:
        try:
            idx = int(torch_mod.cuda.current_device())
        except Exception:  # noqa: BLE001
            idx = 0
        return torch_mod.device("cuda", idx)
    return device


def _cuda_device_index(dev):
    if dev is None or isinstance(dev, bool):
        return None
    if isinstance(dev, int):
        return dev if dev >= 0 else None
    if getattr(dev, "type", None) != "cuda":
        return None
    idx = getattr(dev, "index", None)
    return 0 if idx is None else int(idx)


def _same_cuda_device(dev_a, dev_b):
    idx_a = _cuda_device_index(dev_a)
    idx_b = _cuda_device_index(dev_b)
    return idx_a is not None and idx_b is not None and idx_a == idx_b


def _cuda_mem_get_info(torch_mod, cuda_dev):
    try:
        free_b, total_b = torch_mod.cuda.mem_get_info(cuda_dev)
        return int(free_b), int(total_b)
    except Exception:  # noqa: BLE001
        return None, None


def cuda_total_vram_bytes(device):
    """Return total CUDA VRAM bytes for device using documented ComfyUI/PyTorch APIs, or 0 if unavailable."""
    if device is None or isinstance(device, bool):
        return 0
    if isinstance(device, int):
        if device < 0:
            return 0
        try:
            import torch as _torch  # noqa: PLC0415
            cuda_dev = _torch.device("cuda", device)
        except Exception:  # noqa: BLE001
            return 0
    elif getattr(device, "type", None) == "cuda":
        cuda_dev = device
    else:
        return 0
    cmm = _get_comfy_model_management()
    if cmm is not None:
        get_total = getattr(cmm, "get_total_memory", None)
        if callable(get_total):
            try:
                total = int(get_total(cuda_dev) or 0)
                if total > 0:
                    return total
            except Exception:  # noqa: BLE001
                pass
    try:
        import torch as _torch  # noqa: PLC0415
        if _torch.cuda.is_available():
            _free, total = _torch.cuda.mem_get_info(cuda_dev)
            if total and int(total) > 0:
                return int(total)
    except Exception:  # noqa: BLE001
        pass
    return 0


def stage_vram_safety_margin_bytes(device, *, total_vram_bytes=0, vram_budget_bytes=0):
    """Compute cross-stage VRAM safety margin from GPU capacity, WDDM policy, and ComfyUI reserve."""
    total = int(total_vram_bytes or 0)
    if total <= 0:
        total = cuda_total_vram_bytes(device)
    budget = int(vram_budget_bytes or 0)
    eff_total = min(total, budget) if (total > 0 and budget > 0) else (total or budget)
    if eff_total <= 0:
        return _STAGE_SAFETY_MARGIN_MIN_BYTES
    pct_margin = (eff_total * _STAGE_SAFETY_MARGIN_PCT) // 100
    margin = max(_STAGE_SAFETY_MARGIN_MIN_BYTES, min(_STAGE_SAFETY_MARGIN_MAX_BYTES, pct_margin))
    if _IS_WINDOWS or os.environ.get(_ENV_WDDM_SIMULATE) == "1":
        margin = max(margin, _engine_wddm_safety_margin_bytes(eff_total, eff_total))
    cmm = _get_comfy_model_management()
    if cmm is not None:
        extra_fn = getattr(cmm, "extra_reserved_memory", None)
        if callable(extra_fn):
            try:
                raw_res = extra_fn()
                if (not isinstance(raw_res, bool) and isinstance(raw_res, (int, float))
                        and math.isfinite(raw_res) and raw_res > 0):
                    margin = max(margin, min(int(raw_res), eff_total // _STAGE_COMFY_RESERVE_CAP_DIV))
            except Exception:  # noqa: BLE001
                pass
    return min(margin, eff_total // 2)


def compute_stage_vram_target_bytes(raw_needed_bytes, total_vram_bytes, *, is_vae=False):
    """Cap a cross-stage VRAM eviction target at 90% (DiT) or 85% (VAE) of total GPU VRAM."""
    raw = max(0, int(raw_needed_bytes or 0))
    total = int(total_vram_bytes or 0)
    if raw <= 0 or total <= 0:
        return raw
    cap_pct = _STAGE_VAE_VRAM_CAP_PCT if is_vae else _STAGE_DIT_VRAM_CAP_PCT
    cap_bytes = (total * cap_pct) // 100
    return min(raw, cap_bytes)


def _extract_stage_engine_identity(obj, _depth=0):
    if obj is None or _depth > 3:
        return None
    for attr in ("_engine_identity", "_vae_identity"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                val = fn()
                if val is not None:
                    return val
            except Exception:  # noqa: BLE001
                pass
    eng = None
    eng_fn = getattr(obj, "_engine", None)
    if callable(eng_fn):
        try:
            eng = eng_fn()
        except Exception:  # noqa: BLE001
            eng = None
    if eng is None:
        eng = getattr(obj, "_qf", None)
    if eng is None:
        inner = getattr(obj, "model", None)
        if inner is not None and inner is not obj:
            eng = getattr(inner, "_qf", None)
    if eng is not None and eng is not obj:
        sub = _extract_stage_engine_identity(eng, _depth + 1)
        if sub is not None:
            return sub
    for ptr_attr, kind in (("xfm", "xfm"), ("vae", "vae")):
        ptr = getattr(obj, ptr_attr, None)
        if ptr is not None:
            val = getattr(ptr, "value", ptr)
            if val is not None:
                lib = getattr(obj, "lib", None)
                lib_id = library_identity(lib) if lib is not None else ("id", id(lib))
                return (kind, lib_id, int(val))
    return None


def _is_kept_loaded_model(lm, keep_objs):
    if not keep_objs:
        return False
    lm_patcher = getattr(lm, "model", None)
    lm_inner = getattr(lm_patcher, "model", None) if lm_patcher is not None else None
    lm_eng = None
    if lm_patcher is not None:
        eng_fn = getattr(lm_patcher, "_engine", None)
        if callable(eng_fn):
            try:
                lm_eng = eng_fn()
            except Exception:  # noqa: BLE001
                lm_eng = None
    if lm_eng is None and lm_inner is not None:
        lm_eng = getattr(lm_inner, "_qf", None)
    lm_eng_real = getattr(lm_eng, "_real", None) if lm_eng is not None else None
    lm_eng_id = _extract_stage_engine_identity(lm_patcher) if lm_patcher is not None else None

    for kp in keep_objs:
        if kp is None:
            continue
        if kp is lm or (lm_patcher is not None and kp is lm_patcher):
            return True
        if lm_inner is not None and kp is lm_inner:
            return True
        if lm_eng is not None and (kp is lm_eng or (lm_eng_real is not None and kp is lm_eng_real)):
            return True
        kp_inner = getattr(kp, "model", None)
        if kp_inner is not None and lm_inner is not None and kp_inner is lm_inner:
            return True
        kp_eng = getattr(kp, "_qf", None)
        if kp_eng is not None and lm_eng is not None:
            kp_real = getattr(kp_eng, "_real", kp_eng)
            if kp_eng is lm_eng or kp_real is lm_eng or (lm_eng_real is not None and kp_real is lm_eng_real):
                return True
        if lm_patcher is not None:
            is_clone = getattr(lm_patcher, "is_clone", None)
            if callable(is_clone):
                try:
                    if is_clone(kp):
                        return True
                except Exception:  # noqa: BLE001
                    pass
            kp_is_clone = getattr(kp, "is_clone", None)
            if callable(kp_is_clone):
                try:
                    if kp_is_clone(lm_patcher):
                        return True
                except Exception:  # noqa: BLE001
                    pass
        if lm_eng_id is not None:
            kp_eng_id = _extract_stage_engine_identity(kp)
            if kp_eng_id is not None and kp_eng_id == lm_eng_id:
                return True
    return False


def _is_dead_loaded_model(lm):
    is_dead_fn = getattr(lm, "is_dead", None)
    if callable(is_dead_fn):
        try:
            if is_dead_fn():
                return True
        except Exception:  # noqa: BLE001
            return False
    return getattr(lm, "model", None) is None


def _is_partially_unloaded_model(lm):
    try:
        mp = getattr(lm, "model", None)
        inner = getattr(mp, "model", None) if mp is not None else None
        if inner is not None and getattr(inner, "_qf", None) is not None:
            # A QuantFunc native model (e.g. QuantFunc INT4 whose conservative cold_bytes upper
            # bound exceeds actual GPU resident_vram_bytes) is NOT a partially-unloaded zombie
            # unless it was actually evicted/partially-unloaded since its last session.
            if not bool(getattr(inner, "_qf_evicted_since_last_session", False)):
                return False
        off_fn = getattr(lm, "model_offloaded_memory", None)
        loaded_fn = getattr(lm, "model_loaded_memory", None)
        if callable(off_fn) and callable(loaded_fn):
            return int(off_fn()) > 0 and int(loaded_fn()) > 0
        if mp is not None:
            ms = getattr(mp, "model_size", None)
            ls = getattr(mp, "loaded_size", None)
            if callable(ms) and callable(ls):
                loaded = int(ls())
                return loaded > 0 and int(ms()) > loaded
    except Exception:  # noqa: BLE001
        return False
    return False


def _remove_loaded_model_by_identity(loaded_models, target_lm):
    for idx, cur in enumerate(loaded_models):
        if cur is target_lm:
            loaded_models.pop(idx)
            return True
    return False


def _unload_loaded_model_full(lm, loaded_models):
    """Fully unload a ComfyUI LoadedModel via documented model_unload() and pop if unloaded."""
    unload_fn = getattr(lm, "model_unload", None)
    if not callable(unload_fn):
        return False
    try:
        unloaded = bool(unload_fn())
    except Exception:  # noqa: BLE001
        return False
    if unloaded:
        _remove_loaded_model_by_identity(loaded_models, lm)
        return True
    try:
        mp = getattr(lm, "model", None)
        ls = getattr(mp, "loaded_size", None) if mp is not None else None
        if callable(ls) and int(ls()) == 0:
            _remove_loaded_model_by_identity(loaded_models, lm)
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _is_aimdo_enabled(cmm=None):
    try:
        import comfy.memory_management as cmem  # noqa: PLC0415

        if bool(getattr(cmem, "aimdo_enabled", False)):
            return True
    except Exception:  # noqa: BLE001
        pass
    if cmm is not None:
        try:
            if bool(getattr(cmm, "aimdo_enabled", False)):
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _has_own_or_callable_attr(obj, attr):
    if obj is None:
        return False
    try:
        obj_dict = object.__getattribute__(obj, "__dict__")
    except Exception:  # noqa: BLE001
        obj_dict = None
    if isinstance(obj_dict, dict) and attr in obj_dict:
        return obj_dict[attr] is not None
    try:
        val = getattr(obj, attr, None)
    except Exception:  # noqa: BLE001
        return False
    return callable(val)


def _classify_loaded_model_evict_kind(lm, cmm=None):
    """Classify LoadedModel eviction path: 'quantfunc', 'aimdo_dynamic', or 'legacy'."""
    mp = getattr(lm, "model", None)
    inner = getattr(mp, "model", None) if mp is not None else None
    for obj in (mp, inner):
        if obj is None:
            continue
        if getattr(obj, "_qf_is_quantfunc", False) is True:
            return "quantfunc"
        if getattr(obj, "_qf_is_native_vae", False) is True:
            return "quantfunc"
        if _has_own_or_callable_attr(obj, "_qf_release_vram"):
            return "quantfunc"
    if inner is not None:
        try:
            inner_dict = object.__getattribute__(inner, "__dict__")
        except Exception:  # noqa: BLE001
            inner_dict = None
        if isinstance(inner_dict, dict) and (
            inner_dict.get("_qf") is not None or inner_dict.get("_qf_load_device") is not None
        ):
            return "quantfunc"
    for obj in (mp, inner):
        if obj is None:
            continue
        try:
            if getattr(obj, "vbar", None) is not None:
                return "aimdo_dynamic"
        except Exception:  # noqa: BLE001
            pass
        try:
            if bool(getattr(obj, "dynamic_vbars", None)):
                return "aimdo_dynamic"
        except Exception:  # noqa: BLE001
            pass
    if mp is not None:
        is_dyn_fn = getattr(mp, "is_dynamic", None)
        if callable(is_dyn_fn):
            try:
                if bool(is_dyn_fn()):
                    return "aimdo_dynamic"
            except Exception:  # noqa: BLE001
                pass
        if _is_aimdo_enabled(cmm):
            try:
                import comfy.model_patcher as cmp  # noqa: PLC0415

                dyn_cls = getattr(cmp, "ModelPatcherDynamic", None)
                if isinstance(dyn_cls, type) and isinstance(mp, dyn_cls):
                    return "aimdo_dynamic"
            except Exception:  # noqa: BLE001
                pass
    return "legacy"


def _safe_cmm_free_memory(cmm, cuda_dev):
    if cmm is None:
        return None
    get_free_fn = getattr(cmm, "get_free_memory", None)
    if not callable(get_free_fn):
        return None
    try:
        raw = get_free_fn(cuda_dev)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
            return max(0, int(raw))
    except Exception:  # noqa: BLE001
        return None
    return None


def _idle_eviction_candidates(loaded_models, cuda_dev, keep_objs, *, require_not_currently_used=False, cmm=None):
    """Return non-kept CUDA LoadedModels ordered: idle+partial-zombie first, fast/AIMDO before legacy."""
    candidates = []
    for pos, lm in enumerate(list(loaded_models)):
        if _is_dead_loaded_model(lm):
            continue
        lm_dev = getattr(lm, "device", None)
        if lm_dev is None:
            mp = getattr(lm, "model", None)
            lm_dev = getattr(mp, "load_device", None) if mp is not None else None
        if cuda_dev is not None and not _same_cuda_device(lm_dev, cuda_dev):
            continue
        if cuda_dev is None and _cuda_device_index(lm_dev) is None:
            continue
        if _is_kept_loaded_model(lm, keep_objs):
            continue
        cur_used = bool(getattr(lm, "currently_used", False))
        if require_not_currently_used and cur_used:
            continue
        partial = _is_partially_unloaded_model(lm)
        legacy_rank = 1 if _classify_loaded_model_evict_kind(lm, cmm) == "legacy" else 0
        # Priority: not currently_used first, partially-unloaded zombies first,
        # instant AIMDO/QuantFunc evictions before slow legacy pageable DtoH, then reverse recency.
        candidates.append((1 if cur_used else 0, 0 if partial else 1, legacy_rank, -pos, lm))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [item[4] for item in candidates]


def _normalize_keep_patchers(keep_patchers):
    if keep_patchers is None:
        return ()
    if isinstance(keep_patchers, (tuple, list, set, frozenset)):
        return tuple(p for p in keep_patchers if p is not None)
    return (keep_patchers,)


def reclaim_comfy_vram_for_stage(
    needed_free_bytes,
    device,
    keep_patchers=(),
    force_full_evict_idle_non_kept=True,
):
    """Reclaim idle ComfyUI GPU models cleanly before a native DiT/VAE stage via documented ComfyUI APIs.

    Accepts either a single CUDA device/index or a sequence/set of devices (for Multi-GPU stages).
    """
    _sys = sys
    if _sys is None or _sys.is_finalizing():
        return 0
    needed = int(needed_free_bytes or 0)
    if needed <= 0:
        return 0
    if isinstance(device, (list, tuple, set)):
        devs = []
        seen_idx = set()
        for item in device:
            idx = _cuda_device_index(item)
            key = ("idx", idx) if idx is not None else ("raw", repr(item))
            if key not in seen_idx:
                seen_idx.add(key)
                devs.append(item)
        if not devs:
            return 0
        results = [
            reclaim_comfy_vram_for_stage(
                needed,
                d,
                keep_patchers=keep_patchers,
                force_full_evict_idle_non_kept=force_full_evict_idle_non_kept,
            )
            for d in devs
        ]
        return min(results) if results else 0
    if getattr(_STAGE_RECLAIM_TLS, "in_reclaim", False):
        return 0
    try:
        import torch  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return 0
    if not torch.cuda.is_available():
        return 0
    cuda_dev = _normalize_cuda_device_for_reclaim(torch, device)
    if cuda_dev is None:
        return 0
    cmm = _get_comfy_model_management()
    phys_free, _phys_total = _cuda_mem_get_info(torch, cuda_dev)
    if phys_free is None:
        phys_free = _safe_cmm_free_memory(cmm, cuda_dev)
        if phys_free is None:
            return 0
    loaded_models = getattr(cmm, "current_loaded_models", None) if cmm is not None else None
    keep_objs = None
    zombies = []
    if force_full_evict_idle_non_kept and isinstance(loaded_models, list) and loaded_models:
        keep_objs = _normalize_keep_patchers(keep_patchers) + _snapshot_active_stage_patchers()
        zombies = [
            lm
            for lm in _idle_eviction_candidates(loaded_models, cuda_dev, keep_objs, cmm=cmm)
            if _is_partially_unloaded_model(lm)
        ]
    if phys_free >= needed and not zombies:
        return phys_free

    _STAGE_RECLAIM_TLS.in_reclaim = True
    try:
        def _flush_cache():
            if cmm is not None:
                soft_fn = getattr(cmm, "soft_empty_cache", None)
                if callable(soft_fn):
                    try:
                        soft_fn()
                        return
                    except Exception:  # noqa: BLE001
                        pass
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

        # Pre-step: Cleanly full-unload any partially-unloaded non-kept zombies first so residual
        # weights never stay pinned across stages when phys_free >= needed.
        if zombies and isinstance(loaded_models, list):
            evicted_zombie = False
            for lm in zombies:
                if not any(cur is lm for cur in loaded_models) or _is_dead_loaded_model(lm):
                    continue
                if _unload_loaded_model_full(lm, loaded_models):
                    evicted_zombie = True
            if evicted_zombie:
                _flush_cache()
                updated, _ = _cuda_mem_get_info(torch, cuda_dev)
                if updated is not None:
                    phys_free = updated
            if phys_free >= needed:
                return phys_free

        if cmm is None:
            _flush_cache()
            updated, _ = _cuda_mem_get_info(torch, cuda_dev)
            return phys_free if updated is None else updated

        if keep_objs is None:
            keep_objs = _normalize_keep_patchers(keep_patchers) + _snapshot_active_stage_patchers()

        # Fast cache-only flush when excess PyTorch caching-allocator reserve alone can satisfy needed,
        # avoiding unnecessary eviction of small co-resident models.
        if phys_free < needed:
            try:
                cache_free = max(
                    0,
                    int(torch.cuda.memory_reserved(cuda_dev)) - int(torch.cuda.memory_allocated(cuda_dev)),
                )
            except Exception:  # noqa: BLE001
                cache_free = 0
            if cache_free > 0 and (phys_free + cache_free) >= needed:
                _flush_cache()
                updated, _ = _cuda_mem_get_info(torch, cuda_dev)
                if updated is not None:
                    phys_free = updated
                if phys_free >= needed:
                    return phys_free

        # Step 1 (when force_full_evict_idle_non_kept): cleanly full-unload eligible idle non-kept
        # models via LoadedModel.model_unload() BEFORE calling cmm.free_memory(), skipping ComfyUI's
        # partial-unload host-pin/unpin storm. Instant AIMDO dynamic & QuantFunc evictions run ahead
        # of legacy non-AIMDO third-party ModelPatcher pageable CPU DtoH transfers, and non-zombie
        # legacy models are evicted only when free VRAM actually remains below needed.
        if force_full_evict_idle_non_kept and isinstance(loaded_models, list):
            candidates = _idle_eviction_candidates(loaded_models, cuda_dev, keep_objs, cmm=cmm)
            cmm_free_sufficient = None
            for lm in candidates:
                need_more = phys_free < needed
                is_zombie = _is_partially_unloaded_model(lm)
                if not need_more and not is_zombie:
                    continue
                if not is_zombie and _classify_loaded_model_evict_kind(lm, cmm) == "legacy":
                    eff_free = _safe_cmm_free_memory(cmm, cuda_dev)
                    if eff_free is not None and eff_free >= needed:
                        cmm_free_sufficient = max(phys_free, eff_free)
                        continue
                if not any(cur is lm for cur in loaded_models) or _is_dead_loaded_model(lm):
                    continue
                if _unload_loaded_model_full(lm, loaded_models):
                    _flush_cache()
                    updated, _ = _cuda_mem_get_info(torch, cuda_dev)
                    if updated is None:
                        updated = _safe_cmm_free_memory(cmm, cuda_dev)
                    if updated is not None:
                        phys_free = updated
            if phys_free >= needed:
                return phys_free
            if cmm_free_sufficient is not None and cmm_free_sufficient >= needed:
                return cmm_free_sufficient

        keep_lms = (
            [lm for lm in list(loaded_models) if _is_kept_loaded_model(lm, keep_objs)]
            if isinstance(loaded_models, list)
            else []
        )

        # Step 2: Fallback to ComfyUI free_memory() and ALWAYS follow with soft_empty_cache(), fixing
        # ComfyUI's partial-unload path where len(unloaded_model) == 0 skips soft_empty_cache().
        free_fn = getattr(cmm, "free_memory", None)
        if callable(free_fn):
            try:
                free_fn(needed, cuda_dev, keep_loaded=keep_lms)
            except TypeError:
                if not keep_lms:
                    try:
                        free_fn(needed, cuda_dev)
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001
                pass
        _flush_cache()

        updated, _ = _cuda_mem_get_info(torch, cuda_dev)
        if updated is not None:
            phys_free = updated
        return phys_free
    finally:
        _STAGE_RECLAIM_TLS.in_reclaim = False


def _evict_idle_comfy_models_for_oom(torch_mod):
    """Best-effort idle ComfyUI model eviction inside C++ OOM reclaim (never calls soft_empty_cache)."""
    if getattr(_STAGE_RECLAIM_TLS, "in_reclaim", False):
        return False
    cmm = _get_comfy_model_management()
    if cmm is None:
        return False
    loaded_models = getattr(cmm, "current_loaded_models", None)
    if not isinstance(loaded_models, list) or not loaded_models:
        return False
    active_objs = _snapshot_active_stage_patchers()
    try:
        cuda_dev = torch_mod.device("cuda", int(torch_mod.cuda.current_device()))
    except Exception:  # noqa: BLE001
        cuda_dev = None
    candidates = _idle_eviction_candidates(
        loaded_models,
        cuda_dev,
        active_objs,
        require_not_currently_used=(len(active_objs) == 0),
    )
    if not candidates:
        return False
    _STAGE_RECLAIM_TLS.in_reclaim = True
    evicted_any = False
    try:
        for lm in candidates:
            if not any(cur is lm for cur in loaded_models) or _is_dead_loaded_model(lm):
                continue
            if _unload_loaded_model_full(lm, loaded_models):
                evicted_any = True
    finally:
        _STAGE_RECLAIM_TLS.in_reclaim = False
    return evicted_any


def _host_oom_reclaim_trampoline(_user_data):
    """Host OOM reclaim callback invoked by the engine outside allocator locks; never raises into C."""
    try:
        _sys = sys
        if _sys is None or _sys.is_finalizing():
            return
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            _evict_idle_comfy_models_for_oom(torch)
            torch.cuda.empty_cache()
    except BaseException:  # noqa: BLE001
        pass


def _unregister_host_oom_reclaim_cb():
    """Unregister host OOM callback so C++ drains in-flight calls before dropping the trampoline ref."""
    global _HOST_OOM_CB_REF, _HOST_OOM_CB_FN
    with _HOST_OOM_CB_LOCK:
        fn = _HOST_OOM_CB_FN
        _HOST_OOM_CB_FN = None
        if fn is not None:
            try:
                fn(None, None)
            except BaseException:  # noqa: BLE001
                pass
        _HOST_OOM_CB_REF = None


def _register_host_oom_reclaim_cb(lib):
    """Optionally probe and register qf_set_host_oom_reclaim_cb (compatible with 25-symbol 0.0.24 engines)."""
    global _HOST_OOM_CB_REF, _HOST_OOM_CB_FN, _HOST_OOM_CB_ATEXIT_REGISTERED
    fn = getattr(lib, "qf_set_host_oom_reclaim_cb", None)
    if fn is None or not callable(fn):
        return False
    try:
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except (AttributeError, TypeError):
        pass
    with _HOST_OOM_CB_LOCK:
        if _HOST_OOM_CB_REF is None:
            _HOST_OOM_CB_REF = _HOST_OOM_CB_TYPE(_host_oom_reclaim_trampoline)
        cb = _HOST_OOM_CB_REF
        try:
            st = fn(cb, None)
        except Exception:  # noqa: BLE001
            return False
        if st is not None and st != QF_OK:
            return False
        _HOST_OOM_CB_FN = fn
        if not _HOST_OOM_CB_ATEXIT_REGISTERED:
            atexit.register(_unregister_host_oom_reclaim_cb)
            _HOST_OOM_CB_ATEXIT_REGISTERED = True
        return True


_CANCEL_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_CANCEL_CB_LOCK = threading.Lock()
_CANCEL_CB_REF = None
_CANCEL_CB_FN = None
_CANCEL_CB_ATEXIT_REGISTERED = False

_LOAD_PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(
    None, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_void_p
)
_LOAD_PROGRESS_CB_LOCK = threading.Lock()
_LOAD_PROGRESS_CB_REF = None
_LOAD_PROGRESS_CB_FN = None
_LOAD_PROGRESS_CB_ATEXIT_REGISTERED = False
_LOAD_PROGRESS_TLS = threading.local()
_LOAD_PROGRESS_TOTAL = 100
_ENV_HOST_RESERVED_VRAM_MB = "QF_HOST_RESERVED_VRAM_MB"
_ENV_WDDM_SIMULATE = "QF_WDDM_SIMULATE"
_ENV_SAFETY_MARGIN_MB = "QF_SAFETY_MARGIN_MB"
_WDDM_MARGIN_1GIB_BYTES = 1 << 30
_WDDM_MARGIN_4GIB_BYTES = 4 << 30
_WDDM_MARGIN_MIN_BYTES = 1024 << 20
_WDDM_MARGIN_MAX_BYTES = 1536 << 20
_WDDM_MARGIN_PCT = 12
_IN_UNLOAD_ALL_MODELS = ContextVar("qf_in_unload_all_models", default=False)


def in_unload_all_models():
    """Return True while the current execution context is inside ComfyUI's unload_all_models()."""
    return bool(_IN_UNLOAD_ALL_MODELS.get())


def _enter_unload_all_models():
    return _IN_UNLOAD_ALL_MODELS.set(True)


def _exit_unload_all_models(token):
    _IN_UNLOAD_ALL_MODELS.reset(token)


def _parse_optional_env_mb(env_key):
    """Parse an optional non-negative integer MiB env var without raising; returns bytes or None."""
    raw = os.environ.get(env_key)
    if not raw:
        return None
    if not (raw.isascii() and raw.isdigit()):
        return None
    mb = int(raw)
    if mb > (QF_UINT64_MAX >> 20):
        return None
    return mb << 20


def _engine_wddm_safety_margin_bytes(avail_bytes, total_vram_bytes=0):
    """Compute the engine's WDDM VRAM safety margin from available and total VRAM."""
    avail = int(avail_bytes or 0)
    if avail <= 0:
        return 0
    total = int(total_vram_bytes or 0)
    eff_total = total if total > 0 else avail
    half_avail = avail // 2
    explicit = _parse_optional_env_mb(_ENV_SAFETY_MARGIN_MB)
    if explicit is not None:
        return min(half_avail, explicit)
    host_reserved = _parse_optional_env_mb(_ENV_HOST_RESERVED_VRAM_MB)
    host_reserved_bytes = min(half_avail, host_reserved) if host_reserved is not None else 0
    if eff_total < _WDDM_MARGIN_1GIB_BYTES:
        base = avail // 10
    elif eff_total >= _WDDM_MARGIN_4GIB_BYTES:
        pct = (eff_total * _WDDM_MARGIN_PCT) // 100
        base = max(_WDDM_MARGIN_MIN_BYTES, min(_WDDM_MARGIN_MAX_BYTES, pct))
    else:
        base = avail // 5
    return min(half_avail, max(base, host_reserved_bytes))


def wddm_safety_margin_delta_bytes(device, *, avail_vram_bytes=None, vram_budget_bytes=0):
    """Extra WDDM safety margin the engine reserves above ComfyUI's extra_reserved_memory() on CUDA."""
    if not (_IS_WINDOWS or os.environ.get(_ENV_WDDM_SIMULATE) == "1"):
        return 0
    if device is None or getattr(device, "type", None) != "cuda":
        return 0
    cmm = sys.modules.get("comfy.model_management")
    if cmm is None:
        comfy_pkg = sys.modules.get("comfy")
        cmm = getattr(comfy_pkg, "model_management", None) if comfy_pkg is not None else None
    if cmm is None:
        return 0
    get_total = getattr(cmm, "get_total_memory", None)
    if not callable(get_total):
        return 0
    try:
        total_vram = int(get_total(device) or 0)
    except Exception:  # noqa: BLE001
        return 0
    if total_vram <= 0:
        return 0
    budget = int(vram_budget_bytes or 0)
    eff_total = min(total_vram, budget) if budget > 0 else total_vram
    if avail_vram_bytes is not None:
        avail_v = int(avail_vram_bytes or 0)
        eff_avail = avail_v if avail_v > 0 else eff_total
    else:
        eff_avail = eff_total
    engine_margin = _engine_wddm_safety_margin_bytes(eff_avail, eff_total)
    comfy_reserved = 0
    extra_fn = getattr(cmm, "extra_reserved_memory", None)
    if callable(extra_fn):
        try:
            raw_res = extra_fn()
            if (not isinstance(raw_res, bool) and isinstance(raw_res, (int, float))
                    and math.isfinite(raw_res) and raw_res > 0):
                comfy_reserved = int(raw_res)
        except Exception:  # noqa: BLE001
            comfy_reserved = 0
    return max(0, engine_margin - comfy_reserved)


def _cancel_poll_trampoline(_user_data):
    """Cancel poll callback invoked by the C engine; never raises into C and returns 1 when interrupted."""
    try:
        _sys = sys
        if _sys is None or _sys.is_finalizing():
            return 0
        cmm = _sys.modules.get("comfy.model_management")
        if cmm is None:
            comfy_pkg = _sys.modules.get("comfy")
            cmm = getattr(comfy_pkg, "model_management", None) if comfy_pkg is not None else None
        fn = getattr(cmm, "processing_interrupted", None)
        return 1 if (callable(fn) and bool(fn())) else 0
    except BaseException:  # noqa: BLE001
        return 0


def _unregister_cancel_cb():
    """Unregister cancel callback so C++ drains in-flight polls before dropping the trampoline ref."""
    global _CANCEL_CB_REF, _CANCEL_CB_FN
    with _CANCEL_CB_LOCK:
        fn = _CANCEL_CB_FN
        _CANCEL_CB_FN = None
        if fn is not None:
            try:
                fn(None, None)
            except BaseException:  # noqa: BLE001
                pass
        _CANCEL_CB_REF = None


def _register_cancel_cb(lib):
    """Optionally probe and register qf_set_cancel_cb (compatible with 25/37-symbol engines)."""
    global _CANCEL_CB_REF, _CANCEL_CB_FN, _CANCEL_CB_ATEXIT_REGISTERED
    fn = getattr(lib, "qf_set_cancel_cb", None)
    if fn is None or not callable(fn):
        return False
    try:
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except (AttributeError, TypeError):
        pass
    with _CANCEL_CB_LOCK:
        if _CANCEL_CB_REF is None:
            _CANCEL_CB_REF = _CANCEL_CB_TYPE(_cancel_poll_trampoline)
        cb = _CANCEL_CB_REF
        try:
            st = fn(cb, None)
        except Exception:  # noqa: BLE001
            return False
        if st is not None and st != QF_OK:
            return False
        _CANCEL_CB_FN = fn
        if not _CANCEL_CB_ATEXIT_REGISTERED:
            atexit.register(_unregister_cancel_cb)
            _CANCEL_CB_ATEXIT_REGISTERED = True
        return True


def _progress_stack():
    stack = getattr(_LOAD_PROGRESS_TLS, "stack", None)
    if stack is None:
        stack = []
        _LOAD_PROGRESS_TLS.stack = stack
    return stack


def _make_load_progress_bar():
    _sys = sys
    if _sys is None or _sys.is_finalizing():
        return None
    cu = _sys.modules.get("comfy.utils")
    if cu is None and "comfy.utils" not in _sys.modules:
        comfy_pkg = _sys.modules.get("comfy")
        cu = getattr(comfy_pkg, "utils", None) if comfy_pkg is not None else None
        if cu is None:
            try:
                import comfy.utils as cu  # noqa: PLC0415
            except Exception:  # noqa: BLE001
                cu = None
    pb_cls = getattr(cu, "ProgressBar", None) if cu is not None else None
    if not callable(pb_cls):
        return None
    try:
        return pb_cls(_LOAD_PROGRESS_TOTAL)
    except Exception:  # noqa: BLE001
        return None


class _LoadProgressSink:
    """Per-thread scope pushing a lazy ComfyUI ProgressBar onto _LOAD_PROGRESS_TLS."""

    def __init__(self):
        self._bar = None
        self._last_pct = -1

    def __enter__(self):
        self._bar = _make_load_progress_bar()
        _progress_stack().append(self)
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        stack = _progress_stack()
        if stack and stack[-1] is self:
            stack.pop()
        elif self in stack:
            stack.remove(self)

    def update(self, current, total, _stage=None):
        _sys = sys
        if _sys is None or _sys.is_finalizing():
            return
        if self._bar is None:
            return
        try:
            cur = int(current)
            tot = int(total)
        except (TypeError, ValueError):
            return
        if tot <= 0:
            return
        if cur <= 0:
            pct = 0
        elif cur >= tot:
            pct = _LOAD_PROGRESS_TOTAL
        else:
            pct = (cur * _LOAD_PROGRESS_TOTAL) // tot
        if pct <= self._last_pct:
            return
        self._last_pct = pct
        upd = getattr(self._bar, "update_absolute", None)
        if callable(upd):
            try:
                upd(pct)
            except BaseException:  # noqa: BLE001
                pass


def _load_progress_trampoline(current, total, stage, _user_data):
    """Load progress callback invoked by the C engine; never raises into C."""
    try:
        _sys = sys
        if _sys is None or _sys.is_finalizing():
            return
        stack = getattr(_LOAD_PROGRESS_TLS, "stack", None)
        if not stack:
            return
        sink = stack[-1]
        if sink is not None:
            sink.update(current, total, stage)
    except BaseException:  # noqa: BLE001
        pass


def _unregister_load_progress_cb():
    """Unregister load progress callback so C++ drains in-flight calls before dropping trampoline ref."""
    global _LOAD_PROGRESS_CB_REF, _LOAD_PROGRESS_CB_FN
    _sys = sys
    if _sys is None or _sys.is_finalizing():
        return
    with _LOAD_PROGRESS_CB_LOCK:
        fn = _LOAD_PROGRESS_CB_FN
        _LOAD_PROGRESS_CB_FN = None
        if fn is not None:
            try:
                fn(None, None)
            except BaseException:  # noqa: BLE001
                pass
        _LOAD_PROGRESS_CB_REF = None


def _register_load_progress_cb(lib):
    """Optionally probe and register qf_set_load_progress_cb (compatible with 25..52-symbol engines)."""
    global _LOAD_PROGRESS_CB_REF, _LOAD_PROGRESS_CB_FN, _LOAD_PROGRESS_CB_ATEXIT_REGISTERED
    fn = getattr(lib, "qf_set_load_progress_cb", None)
    if fn is None or not callable(fn):
        return False
    try:
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except (AttributeError, TypeError):
        pass
    with _LOAD_PROGRESS_CB_LOCK:
        if _LOAD_PROGRESS_CB_REF is None:
            _LOAD_PROGRESS_CB_REF = _LOAD_PROGRESS_CB_TYPE(_load_progress_trampoline)
        cb = _LOAD_PROGRESS_CB_REF
        try:
            st = fn(cb, None)
        except Exception:  # noqa: BLE001
            return False
        if st is not None and st != QF_OK:
            return False
        _LOAD_PROGRESS_CB_FN = fn
        if not _LOAD_PROGRESS_CB_ATEXIT_REGISTERED:
            atexit.register(_unregister_load_progress_cb)
            _LOAD_PROGRESS_CB_ATEXIT_REGISTERED = True
        return True


def _sync_host_reserved_vram_env():
    """Propagate ComfyUI extra_reserved_memory() to QF_HOST_RESERVED_VRAM_MB unless already user-set."""
    if os.environ.get(_ENV_HOST_RESERVED_VRAM_MB, "").strip():
        return False
    _sys = sys
    if _sys is None:
        return False
    cmm = _sys.modules.get("comfy.model_management")
    if cmm is None:
        comfy_pkg = _sys.modules.get("comfy")
        cmm = getattr(comfy_pkg, "model_management", None) if comfy_pkg is not None else None
    fn = getattr(cmm, "extra_reserved_memory", None)
    if not callable(fn):
        return False
    try:
        raw = fn()
    except Exception:  # noqa: BLE001
        return False
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return False
    if isinstance(raw, float) and not math.isfinite(raw):
        return False
    if raw < 0:
        return False
    os.environ[_ENV_HOST_RESERVED_VRAM_MB] = str(int(raw) >> 20)
    return True


def _bind_optional_vae(lib):
    """Non-intrusively probe and bind all 11 optional qf_vae_* symbols; sets lib._qf_has_vae_api."""
    fns = []
    for name, restype, argtypes in _OPTIONAL_VAE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_vae_api = False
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
    try:
        lib._qf_has_vae_api = True
    except (AttributeError, TypeError):
        pass
    return True


def has_native_vae_api(lib=None):
    """Return True iff lib (or the process-wide loaded _LIB) exposes all 11 qf_vae_* symbols."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_vae_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_VAE_CAPI_SIGNATURES)


def _bind_optional_vae_encode(lib):
    """Non-intrusively probe and bind all 4 optional qf_vae_encode* symbols; sets lib._qf_has_vae_encode_api."""
    fns = []
    for name, restype, argtypes in _OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_vae_encode_api = False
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
    try:
        lib._qf_has_vae_encode_api = True
    except (AttributeError, TypeError):
        pass
    return True


def has_native_vae_encode_api(lib=None):
    """Return True iff lib (or the process-wide loaded _LIB) exposes all 4 qf_vae_encode* symbols."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_vae_encode_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES)


def _bind_optional_enhance(lib):
    """Non-intrusively probe and bind all 4 optional qf_enhance_* symbols; sets lib._qf_has_enhance_api."""
    fns = []
    for name, restype, argtypes in _OPTIONAL_ENHANCE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_enhance_api = False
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
    try:
        lib._qf_has_enhance_api = True
    except (AttributeError, TypeError):
        pass
    return True


def has_native_enhance_api(lib=None):
    """Return True iff lib (or the process-wide loaded _LIB) exposes all 4 qf_enhance_* symbols."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_enhance_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_ENHANCE_CAPI_SIGNATURES)


def require_native_enhance_api(lib=None):
    """Return lib (or load_lib() if None) guaranteed to expose all 4 qf_enhance_* symbols, or fail closed."""
    target = load_lib() if lib is None else lib
    if target is None:
        raise RuntimeError(
            "QuantFunc PC Engine library is unavailable; "
            "install or update QuantFunc PC Engine (run 'python update.py --engine-only')."
        )
    if not has_native_enhance_api(target) and not _bind_optional_enhance(target):
        missing = [
            name for name, _, _ in _OPTIONAL_ENHANCE_CAPI_SIGNATURES
            if not callable(getattr(target, name, None))
        ]
        detail = f" (missing: {', '.join(missing)})" if missing else ""
        raise RuntimeError(
            f"Loaded QuantFunc PC Engine does not expose the native enhancement API "
            f"(qf_enhance_*){detail}; upgrade QuantFunc PC Engine "
            f"(run 'python update.py --engine-only')."
        )
    return target


def _bind_optional_audio(lib):
    """Probe and bind Audio VAE lifecycle symbols (#43..#52)."""
    return bind_optional_signatures(lib, _OPTIONAL_AUDIO_CAPI_SIGNATURES, cache_attr="_qf_has_audio_api")


def has_native_audio_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 10 qf_audio_vae_* lifecycle symbols (#43..#52)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_audio_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_AUDIO_CAPI_SIGNATURES)


def _bind_optional_audio_ex(lib):
    """Probe and bind ABI v17 Audio VAE Extended symbols (#58..#63)."""
    return bind_optional_signatures(lib, _OPTIONAL_AUDIO_EX_CAPI_SIGNATURES, cache_attr="_qf_has_audio_ex_api")


def has_native_audio_ex_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 6 qf_audio_vae_* extended symbols (#58..#63)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_audio_ex_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_AUDIO_EX_CAPI_SIGNATURES)


def _bind_optional_upscaler(lib):
    """Probe and bind ABI v17 unified LatentResizer3D/2D upscaler symbols (#64..#71)."""
    return bind_optional_signatures(lib, _OPTIONAL_UPSCALER_CAPI_SIGNATURES, cache_attr="_qf_has_upscaler_api")


def has_native_upscaler_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 8 qf_upscaler_* symbols (#64..#71)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_upscaler_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_UPSCALER_CAPI_SIGNATURES)


def _bind_optional_openh3(lib):
    """Probe and bind ABI v17 Open-H3 Sharp/RoI/PSSR symbols (#72..#74)."""
    return bind_optional_signatures(lib, _OPTIONAL_OPENH3_CAPI_SIGNATURES, cache_attr="_qf_has_openh3_api")


def has_native_openh3_api(lib=None):
    """Return True iff lib (or _LIB) exposes Open-H3 / PSSR ABI v17 symbols (#72..#74)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_openh3_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_OPENH3_CAPI_SIGNATURES)


def _bind_optional_vsr(lib):
    """Probe and bind ABI v17 VSR symbols (#75..#82)."""
    return bind_optional_signatures(lib, _OPTIONAL_VSR_CAPI_SIGNATURES, cache_attr="_qf_has_vsr_api")


def has_native_vsr_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 8 VSR ABI v17 symbols (#75..#82)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_vsr_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_VSR_CAPI_SIGNATURES)


def _bind_optional_flow_lock(lib):
    """Probe and bind ABI v17 Face Refine v2 PyrLK flow-lock symbol (#83)."""
    return bind_optional_signatures(lib, _OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES, cache_attr="_qf_has_flow_lock_api")


def has_native_flow_lock_api(lib=None):
    """Return True iff lib (or _LIB) exposes qf_enhance_flow_lock (#83)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_flow_lock_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES)


def _bind_optional_trust(lib):
    """Probe and bind ABI v17 hardware UUID & license tier query symbols (#84..#85)."""
    return bind_optional_signatures(lib, _OPTIONAL_TRUST_CAPI_SIGNATURES, cache_attr="_qf_has_trust_api")


def has_native_trust_api(lib=None):
    """Return True iff lib (or _LIB) exposes qf_query_hardware_ids & qf_get_license_tier_info (#84..#85)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_trust_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_TRUST_CAPI_SIGNATURES)


def _bind_optional_clip(lib):
    """Probe and bind ABI v17 Universal Fast CLIP symbols (#86..#94)."""
    return bind_optional_signatures(lib, _OPTIONAL_CLIP_CAPI_SIGNATURES, cache_attr="_qf_has_clip_api")


def has_native_clip_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 9 qf_clip_* symbols (#86..#94)."""
    target = _LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_clip_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _OPTIONAL_CLIP_CAPI_SIGNATURES)


def _bind(lib):
    missing = [name for name, _, _ in _CAPI_SIGNATURES if not hasattr(lib, name)]
    if missing:
        installed = _markers() and not _engine_local_choice()
        hint = "; run 'python update.py --engine-only' to update the engine" if installed else ""
        raise RuntimeError(
            f"QuantFunc engine/plugin mismatch: library lacks PC Engine C-API symbol(s) "
            f"{', '.join(missing[:5])}{hint}")
    for name, restype, argtypes in _CAPI_SIGNATURES:
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes
    _register_host_oom_reclaim_cb(lib)
    _register_cancel_cb(lib)
    _register_load_progress_cb(lib)
    _bind_optional_vae(lib)
    _bind_optional_vae_encode(lib)
    _bind_optional_enhance(lib)
    _bind_optional_audio(lib)
    _bind_optional_audio_ex(lib)
    _bind_optional_upscaler(lib)
    _bind_optional_openh3(lib)
    _bind_optional_vsr(lib)
    _bind_optional_flow_lock(lib)
    _bind_optional_trust(lib)
    _bind_optional_clip(lib)
    return lib


_LIB = None
_LIB_PATH = None
_FINGERPRINT_PENDING = None
_LIB_LOCK = threading.Lock()
_LOG_LEVEL = None
_LOG_INFO = 2


def set_log_level(level):
    """Engine console detail, process-wide. Never triggers library loading."""
    global _LOG_LEVEL
    _LOG_LEVEL = int(level)
    if _LIB is not None:
        _LIB.qf_set_log_level(_LOG_LEVEL)
    _emit_fingerprint()


def loaded_so_path():
    """The engine library path loaded in this process, or None before load_lib."""
    return _LIB_PATH


def _emit_fingerprint():
    global _FINGERPRINT_PENDING
    if _FINGERPRINT_PENDING is not None and _LOG_LEVEL is not None and _LOG_LEVEL <= _LOG_INFO:
        lib, path, ident = _FINGERPRINT_PENDING
        _FINGERPRINT_PENDING = None
        _log_lib_fingerprint(lib, path, ident)


def info(msg, *args, flush=True):
    """Plugin detail line; printed only when log level is info or lower."""
    if _LOG_LEVEL is not None and _LOG_LEVEL <= _LOG_INFO:
        say(msg % args if args else msg, flush=flush)


# ── Console-safe output & exception boundary ─────────────────────────────────

def console_safe(text):
    """Escape characters that stdout/stderr code pages cannot encode."""
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None)
        if enc:
            try:
                text = text.encode(enc, "backslashreplace").decode(enc)
            except LookupError:
                text = text.encode("ascii", "backslashreplace").decode("ascii")
    return text


def say(msg, flush=True):
    """print() for plugin lines: never raises on the console's code page."""
    print(console_safe(msg), flush=flush)


class _ConsoleSafe(logging.Filter):
    """Ensure plugin log records are printable on the active console code page."""

    def filter(self, record):
        try:
            text = record.getMessage()
        except (TypeError, ValueError):
            return True
        if record.exc_info:
            text += "\n" + "".join(traceback.format_exception(*record.exc_info)).rstrip("\n")
            record.exc_info = record.exc_text = None
        if record.stack_info:
            text += "\n" + record.stack_info
            record.stack_info = None
        record.msg, record.args = console_safe(text), None
        return True


def logger(name):
    """logging.getLogger(name) with _ConsoleSafe filter attached."""
    log = logging.getLogger(name)
    if not any(isinstance(f, _ConsoleSafe) for f in log.filters):
        log.addFilter(_ConsoleSafe())
    return log


def _console_safe_one(exc):
    fields = (("strerror", "filename", "filename2") if isinstance(exc, OSError) else
              ("msg", "filename", "text") if isinstance(exc, SyntaxError) else ())
    args, values, notes = exc.args, [getattr(exc, a, None) for a in fields], getattr(exc, "__notes__", None)
    if isinstance(notes, list):
        exc.__notes__ = [console_safe(n) if isinstance(n, str) else n for n in notes]
    try:
        text = str(exc)
    except Exception:  # noqa: BLE001
        return True
    if console_safe(text) == text:
        return True
    exc.args = tuple(console_safe(a) if isinstance(a, str) else a for a in args)
    for attr, value in zip(fields, values):
        if isinstance(value, str):
            setattr(exc, attr, console_safe(value))
    try:
        now = str(exc)
    except Exception:  # noqa: BLE001
        now = ""
    if console_safe(now) == now:
        try:
            exc.qf_console_original = text
        except (AttributeError, TypeError):
            pass
        return True
    exc.args = args
    for attr, value in zip(fields, values):
        if isinstance(value, str):
            setattr(exc, attr, value)
    if isinstance(notes, list):
        exc.__notes__ = notes
    return False


def _group_members(e):
    return e.exceptions if isinstance(e, getattr(builtins, "BaseExceptionGroup", ())) else ()


def _stand_in(e):
    safe = RuntimeError(console_safe("".join(traceback.format_exception_only(type(e), e)).strip()))
    safe.qf_console_original = e
    safe.__cause__ = e.__cause__ if e.__cause__ is not None or e.__suppress_context__ else e.__context__
    safe.__context__ = e.__context__
    safe.__suppress_context__ = e.__suppress_context__
    return safe.with_traceback(e.__traceback__)


def console_safe_exception(exc):
    """Make an exception tree printable on the console code page while preserving types/chains."""
    order, pending, seen = [], [exc], set()
    while pending:
        e = pending.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        order.append((e, _console_safe_one(e)))
        pending += [e.__cause__, e.__context__, *_group_members(e)]
    unsafe = {id(e) for e, ok in order if not ok}
    grown = True
    while grown:
        grown = False
        for e, _ in order:
            if id(e) not in unsafe and any(id(m) in unsafe for m in _group_members(e)):
                unsafe.add(id(e))
                grown = True
    stand = {id(e): _stand_in(e) for e, _ in order if id(e) in unsafe}
    for e in [e for e, _ in order if id(e) not in unsafe] + list(stand.values()):
        for attr in ("__cause__", "__context__"):
            link = getattr(e, attr)
            if link is not None and id(link) in stand:
                setattr(e, attr, stand[id(link)])
    return stand.get(id(exc), exc)


def console_safe_errors(fn):
    """Wrap a ComfyUI entry point so any raised exception is console-safe."""
    if getattr(fn, "__qf_console_safe__", False):
        return fn

    @functools.wraps(fn)
    def wrapper(*args, _safe_exc=console_safe_exception, _is_finalizing=sys.is_finalizing, **kwargs):
        safe = None
        try:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if _safe_exc is None or (_is_finalizing is not None and _is_finalizing()):
                    raise
                safe = _safe_exc(exc)
                if safe is exc:
                    safe = None
                    raise
            raise safe
        finally:
            safe = None
    wrapper.__qf_console_safe__ = True
    try:
        wrapper.__signature__ = inspect.signature(fn)
    except (TypeError, ValueError):
        pass
    return wrapper


def _console_safe_attr(cls, name):
    raw = inspect.getattr_static(cls, name)
    if isinstance(raw, (classmethod, staticmethod)):
        setattr(cls, name, type(raw)(console_safe_errors(raw.__func__)))
    elif isinstance(raw, property):
        fns = (f and console_safe_errors(f) for f in (raw.fget, raw.fset, raw.fdel))
        setattr(cls, name, property(*fns, raw.__doc__))
    elif isinstance(raw, types.FunctionType):
        setattr(cls, name, console_safe_errors(raw))


def console_safe_methods(cls):
    """Wrap every ComfyUI-facing method/property and __init__ of cls."""
    for name in list(vars(cls)):
        if name == "__init__" or not (name.startswith("__") and name.endswith("__")):
            _console_safe_attr(cls, name)
    return cls


_NODE_ENTRY_POINTS = ("INPUT_TYPES", "VALIDATE_INPUTS", "IS_CHANGED", "check_lazy_status")


def console_safe_nodes(mapping):
    """Wrap every registered ComfyUI node class's FUNCTION and lifecycle hooks."""
    for cls in mapping.values():
        for name in (getattr(cls, "FUNCTION", None), *_NODE_ENTRY_POINTS):
            if isinstance(name, str) and hasattr(cls, name):
                _console_safe_attr(cls, name)
    return mapping


# ── Engine installer & resolver (consumer 4-SM single-arch plugins) ──────────

_ENGINE_R2_BASE = "https://releases.quantfunc.com/engine"
_ENGINE_SOURCES = {
    "r2": _ENGINE_R2_BASE,
}
_ENGINE_BASE_URL = _ENGINE_SOURCES["r2"]
_VALID_ENGINE_SOURCES = ("auto", "r2", "cn")
_RETIRED_ENGINE_SOURCES = ("github", "modelscope")
_VALID_ENGINE_MIRRORS = ("auto", "global", "cn")
_ENGINE_MANIFEST_REL_PATH = os.path.join("configs", "engine_manifest.json")
_ENGINE_LATEST_MANIFEST_NAME = "latest_manifest.json"
_ENGINE_VERSIONED_MANIFEST_NAME = "signed_manifest.json"
_MANIFEST_SIGNING_DOMAIN = b"QF-ENGINE-MANIFEST-V2\n"
_MANIFEST_VERIFY_PUBKEYS = {
    "qf-manifest-ed25519-2026-v1": "2fe961c957bfbedb431f111b20c706d1156db7d95a0606e7b9cebafc4f7ea42b",
}
_VALID_MANIFEST_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ENVELOPE_KEY_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$", re.ASCII)
_ENVELOPE_SIG_HEX_RE = re.compile(r"^[0-9a-f]{128}$", re.ASCII)
_ENVELOPE_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", re.ASCII)
_WINDOWS_AUTH_ORG = "MYNDEER LLC"
_FORBIDDEN_GH_API_HOST = "api." + "github.com"
_FORBIDDEN_R2_DEV_SUFFIX = ".r2.dev"
_REMOTE_MANIFEST_MAX_BYTES = 262144
_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES = 393216
_ENGINE_DOWNLOAD_MAX_ATTEMPTS = 4
_ENGINE_PLATFORMS = {
    "linux": {"key": "linux", "arches": ("x86_64",), "kernel": True,
              "hosts": {13: "libquantfunc.so", 12: "libquantfunc-12.so"}},
    "windows": {"key": "win32", "arches": ("AMD64",), "kernel": True,
                "hosts": {13: "quantfunc.dll", 12: "quantfunc-12.dll"}},
}
_ENGINE_KERNEL_RE = re.compile(r"libquantfunc_kernels(?:-12)?\.so")
_ENGINE_KERNEL_WIN_RE = re.compile(r"libquantfunc_kernels(?:-12)?\.dll", re.IGNORECASE)
_ENGINE_ADDON_RE = re.compile(r"[A-Za-z0-9][-A-Za-z0-9_.]{0,63}\.(?:so|dll|dylib)")
_ENGINE_VERSION_RE = re.compile(r"\d+\.\d+\.\d+")
_CUDA_ARG_RE = re.compile(r"^(?:cu(12|13)\d{0,2}|(12|13)(?:\.\d+){0,2})$", re.ASCII)
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$", re.ASCII)
_CLOUD_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_PRIVATE_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_TRUTHY_ENV = frozenset({"1", "true", "yes"})
_ENGINE_SET_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
_ENGINE_SETS_SCHEMA = 2
_ENGINE_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_ENGINE_PAIR_ID_RE = re.compile(r"[0-9a-f]{32}")
_ENGINE_MARKER_RE = re.compile(r"\.engine-([a-z][a-z0-9_]{0,31})-cu(\d+)\.json")
_ENGINE_PAIR_RE = re.compile(r"(\d+\.\d+\.\d+)-([a-z][a-z0-9_]{0,31})-cu(\d+)")
_ENGINE_STALE_RE = re.compile(r"\..+\.stale-\d+-[0-9a-f]+")
_ENGINE_LOCAL_BUILD_LOCK = ".dev_lib_lock"
_ENGINE_INSTALL_LOCKFILE = ".engine-install.lock"
_ENGINE_VERIFY_SCHEMA_MAX = 1
_ENGINE_HTTP_TIMEOUT_S = 120
_ENGINE_PLUGIN_VERSION_FILE = "version.json"

_ENGINE_STATUS = {"state": "idle", "detail": ""}
_ENGINE_STATUS_LOCK = threading.Lock()
_ENGINE_DEVICE = 0
_ALLOW_PRIVATE_MIRROR_CTX = ContextVar("qf_allow_private_mirror", default=False)


class EngineNotInstallable(RuntimeError):
    """This machine cannot take a published PC Engine build."""


@contextlib.contextmanager
def _private_mirror_scope(allow):
    token = _ALLOW_PRIVATE_MIRROR_CTX.set(bool(allow))
    try:
        yield
    finally:
        _ALLOW_PRIVATE_MIRROR_CTX.reset(token)


def _normalize_cuda_major(raw):
    """Normalize supported CUDA major strings (12/13, cu12*, cu13*, 12.*, 13.*) to 12 or 13."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported CUDA version: {raw!r}; expected 12 or 13")
    text = str(raw).strip().lower()
    m = _CUDA_ARG_RE.fullmatch(text)
    if m is None:
        raise ValueError(f"Unsupported CUDA version {raw!r}; supported CUDA major versions: 12, 13")
    return int(m.group(1) or m.group(2))


def _normalize_sm(raw):
    """Normalize consumer GPU SM targets (75, 86, 89, 120) and reject all other values."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported GPU SM: {raw!r}")
    text = str(raw).strip().lower()
    dotted = {"7.5": 75, "8.6": 86, "8.9": 89, "12.0": 120}
    if text in dotted:
        return dotted[text]
    if text.startswith("sm_"):
        text = text[3:]
    elif text.startswith("sm"):
        text = text[2:]
    digits = {"75": 75, "86": 86, "89": 89, "120": 120, "120a": 120}
    if text in digits:
        return digits[text]
    raise ValueError(f"Unsupported GPU architecture {raw!r}; supported consumer SM targets: 75, 86, 89, 120")


def _engine_status(state, detail=""):
    with _ENGINE_STATUS_LOCK:
        _ENGINE_STATUS.update(state=state, detail=detail)


def engine_install_status():
    """(state, detail): idle | checking | downloading | installed | offline | offline_corrupt | offline_missing | unavailable | failed | local."""
    with _ENGINE_STATUS_LOCK:
        return _ENGINE_STATUS["state"], _ENGINE_STATUS["detail"]


def _engine_bin_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", _BIN_SUBDIR)


def _engine_platform():
    return _ENGINE_PLATFORMS.get(_BIN_SUBDIR)


def _torch_cuda_major():
    try:
        import torch
        return int(str(torch.version.cuda).split(".")[0]) if torch.version.cuda else None
    except Exception:  # noqa: BLE001
        return None


def _driver_cuda_major():
    try:
        cuda = ctypes.CDLL("nvcuda.dll" if _BIN_SUBDIR == "windows" else "libcuda.so.1")
        v = ctypes.c_int(0)
        if cuda.cuDriverGetVersion(ctypes.byref(v)) != 0:
            return None
        return v.value // 1000
    except Exception:  # noqa: BLE001
        return None


def _gpu_sm(device_idx=0):
    try:
        import torch
        major, minor = torch.cuda.get_device_capability(int(device_idx))
        return major * 10 + minor
    except Exception:  # noqa: BLE001
        return None


def device_supports_native_bf16(device=None, lib=None):
    """Return True iff target device natively supports BF16 tensor compute (False on SM75/Turing)."""
    dev_idx = 0
    is_cuda = False
    if isinstance(device, int) and not isinstance(device, bool):
        is_cuda = True
        dev_idx = int(device)
    elif isinstance(device, str):
        s = device.strip().lower()
        if s == "cuda" or s.startswith("cuda:"):
            is_cuda = True
            if ":" in s:
                try:
                    dev_idx = int(s.split(":", 1)[1])
                except ValueError:
                    dev_idx = 0
    elif device is not None:
        if getattr(device, "type", None) == "cuda":
            is_cuda = True
            dev_idx = int(getattr(device, "index", 0) or 0)

    if lib is not None and callable(getattr(lib, "qf_device_query_caps", None)):
        try:
            caps = query_device_caps(lib, dev_idx)
            arch_code = int(getattr(caps, "arch_code", 0) or 0)
            if arch_code > 0:
                return arch_code >= _MIN_NATIVE_BF16_SM
        except Exception:  # noqa: BLE001
            pass

    if not is_cuda:
        return True

    try:
        import torch
        is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16):
            try:
                return bool(is_bf16(including_emulation=False))
            except TypeError:
                pass
    except Exception:  # noqa: BLE001
        pass

    sm = _gpu_sm(dev_idx)
    return bool(sm is not None and int(sm) >= _MIN_NATIVE_BF16_SM)


_TUN_FAKE_IP_V4 = ipaddress.IPv4Network("198.18.0.0/15")


def _assert_allowed_ip(ip, *, allow_private_mirror=False, allow_tun_fake_ip=False):
    """Enforce IP-level Anti-SSRF with mapped/tunnelled IPv4 unpacking and unconditional IMDS block."""
    if allow_tun_fake_ip and isinstance(ip, ipaddress.IPv4Address) and ip in _TUN_FAKE_IP_V4:
        return
    alibaba_imds = ipaddress.ip_address("100.100.100.200")
    aws_v6_imds = ipaddress.ip_address("fd00:ec2::254")
    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            candidates.append(ip.sixtofour)
        if ip.teredo is not None:
            candidates.extend(ip.teredo)

    for eff in candidates:
        if (
            eff.is_link_local
            or eff == alibaba_imds
            or eff == aws_v6_imds
            or eff.is_multicast
            or eff.is_unspecified
        ):
            raise ValueError(f"refusing blocked metadata/link-local/unspecified IP address: {ip}")
        if not allow_private_mirror:
            if not eff.is_global or eff.is_private or eff.is_loopback or eff.is_reserved:
                raise ValueError(
                    f"refusing non-global IP address {ip}; pass allow_private_mirror=True with "
                    f"an explicit HTTPS mirror base_url"
                )
        elif not (eff.is_global or eff.is_private or eff.is_loopback):
            raise ValueError(f"refusing non-routable IP address for private mirror: {ip}")


def _validate_host_for_ssrf(raw_host, *, allow_private_mirror=False):
    """Validate hostname or IP literal against Anti-SSRF policy; returns (host, ip_obj_or_None)."""
    if not isinstance(raw_host, str) or not raw_host:
        raise ValueError(f"missing hostname: {raw_host!r}")
    hl = raw_host.strip().lower()
    if "%" in hl:
        raise ValueError(f"refusing IPv6 zone identifier in host: {raw_host!r}")
    host = hl.rstrip(".")
    if not host:
        raise ValueError(f"missing hostname: {raw_host!r}")
    if host in _CLOUD_METADATA_HOSTS:
        raise ValueError(f"refusing cloud metadata hostname: {host!r}")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        _assert_allowed_ip(ip_obj, allow_private_mirror=allow_private_mirror)
        return host, ip_obj
    labels = host.split(".")
    if labels and all(_NUMERIC_LABEL_RE.fullmatch(lbl) for lbl in labels):
        raise ValueError(f"refusing non-canonical numeric IP hostname: {host!r}")
    if not allow_private_mirror:
        if host == "localhost" or host.endswith(_PRIVATE_HOST_SUFFIXES):
            raise ValueError(
                f"refusing local/private hostname {host!r}; pass allow_private_mirror=True with "
                f"an explicit HTTPS mirror base_url"
            )
    return host, None


def validate_https_url(url, *, allow_private_mirror=False, allow_private=None, _allow_query=False):
    """Validate an HTTPS engine URL with Anti-SSRF host/IP rules."""
    eff_allow_private = bool(allow_private_mirror if allow_private is None else allow_private)
    if (
        not isinstance(url, str)
        or not url
        or url != url.strip()
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
    ):
        raise ValueError(f"invalid engine URL: {url!r}")
    if "#" in url or (not _allow_query and "?" in url):
        raise ValueError(f"refusing engine URL with forbidden query or fragment: {url!r}")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https":
        raise ValueError(f"refusing a non-HTTPS engine URL: {url}")
    if not parts.hostname:
        raise ValueError(f"HTTPS engine URL missing hostname: {url!r}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"refusing HTTPS engine URL containing userinfo: {url!r}")
    if parts.fragment or (not _allow_query and parts.query):
        raise ValueError(f"refusing engine URL with forbidden query or fragment: {url!r}")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"invalid port in HTTPS engine URL: {url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"invalid port in HTTPS engine URL: {url!r}")
    _validate_host_for_ssrf(parts.hostname, allow_private_mirror=eff_allow_private)
    return url if _allow_query else url.rstrip("/")


def _validate_redirect_url(url, *, allow_private_mirror=False):
    """Validate a request or redirect target URL (allows signed CDN query strings, forbids #/HTTP/SSRF)."""
    try:
        return validate_https_url(url, allow_private_mirror=allow_private_mirror, _allow_query=True)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc


def _resolve_and_validate_host_ips(host, port, *, allow_private_mirror=False):
    """Resolve host via getaddrinfo and validate ALL returned IPs before any TCP connect."""
    clean_host, ip_obj = _validate_host_for_ssrf(host, allow_private_mirror=allow_private_mirror)
    try:
        infos = socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise
    if not infos:
        raise OSError(f"getaddrinfo returned no addresses for {clean_host!r}")
    for _fam, _stype, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(raw_ip)
            _assert_allowed_ip(
                addr,
                allow_private_mirror=allow_private_mirror,
                allow_tun_fake_ip=(ip_obj is None),
            )
        except ValueError as exc:
            raise RuntimeError(f"DNS resolved {clean_host!r} to blocked IP {raw_ip}: {exc}") from exc
    return infos


class _SafeHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinning DNS-validated IPs with dual-stack fallback and HTTPS_PROXY tunnel checks."""

    def __init__(self, host, port=None, *args, allow_private_mirror=None, **kwargs):
        self._allow_private_mirror = (
            _ALLOW_PRIVATE_MIRROR_CTX.get()
            if allow_private_mirror is None
            else bool(allow_private_mirror)
        )
        super().__init__(host, port=port, *args, **kwargs)

    def connect(self):
        if self._tunnel_host:
            try:
                tunnel_host, ip_obj = _validate_host_for_ssrf(
                    self._tunnel_host, allow_private_mirror=self._allow_private_mirror
                )
            except ValueError as exc:
                raise RuntimeError(f"refusing HTTPS_PROXY tunnel target {self._tunnel_host!r}: {exc}") from exc
            if ip_obj is None:
                try:
                    _resolve_and_validate_host_ips(
                        tunnel_host,
                        self._tunnel_port or 443,
                        allow_private_mirror=self._allow_private_mirror,
                    )
                except socket.gaierror:
                    # Enterprise proxy environments may isolate local DNS; allow proxy to resolve valid public host.
                    pass
            http.client.HTTPConnection.connect(self)
            self.sock = self._context.wrap_socket(self.sock, server_hostname=self._tunnel_host)
            return

        infos = _resolve_and_validate_host_ips(
            self.host, self.port, allow_private_mirror=self._allow_private_mirror
        )
        last_err = None
        sock = None
        for family, socktype, proto, _canon, sockaddr in infos:
            cand = None
            try:
                cand = socket.socket(family, socktype, proto)
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    cand.settimeout(self.timeout)
                if self.source_address:
                    cand.bind(self.source_address)
                cand.connect(sockaddr)
                sock = cand
                break
            except OSError as exc:
                last_err = exc
                if cand is not None:
                    try:
                        cand.close()
                    except OSError:
                        pass
        if sock is None:
            if last_err is not None:
                raise last_err
            raise OSError(f"unable to connect to {self.host}:{self.port}")
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            try:
                sock.close()
            except OSError:
                pass
            raise


class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPSHandler building _SafeHTTPSConnection instances with pinned Anti-SSRF validation."""

    def __init__(self, *, allow_private_mirror=None, context=None, check_hostname=None):
        self._allow_private_mirror = allow_private_mirror
        if context is None:
            context = ssl.create_default_context()
        if check_hostname is not None:
            context.check_hostname = bool(check_hostname)
        super().__init__(context=context)

    def https_open(self, req):
        allow_pm = (
            _ALLOW_PRIVATE_MIRROR_CTX.get()
            if self._allow_private_mirror is None
            else bool(self._allow_private_mirror)
        )
        return self.do_open(
            lambda host, **kw: _SafeHTTPSConnection(host, allow_private_mirror=allow_pm, **kw),
            req,
            context=self._context,
        )


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every non-HTTPS or Anti-SSRF-violating redirect hop before any request is sent."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_redirect_url(resolved, allow_private_mirror=_ALLOW_PRIVATE_MIRROR_CTX.get())
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_ENGINE_HTTP_USER_AGENT = f"QuantFunc-ComfyUI/{_TARGET_ENGINE_VERSION}"


def _engine_http_open(url, headers=None):
    allow_private = bool(_ALLOW_PRIVATE_MIRROR_CTX.get())
    _validate_redirect_url(url, allow_private_mirror=allow_private)
    handlers = []
    if allow_private:
        handlers.append(urllib.request.ProxyHandler({}))
    handlers.append(_HttpsOnlyRedirectHandler)
    handlers.append(_SafeHTTPSHandler(allow_private_mirror=allow_private))
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", _ENGINE_HTTP_USER_AGENT)]
    req = urllib.request.Request(url, headers=dict(headers)) if headers else url
    resp = opener.open(req, timeout=_ENGINE_HTTP_TIMEOUT_S)
    try:
        _validate_redirect_url(resp.geturl(), allow_private_mirror=allow_private)
    except BaseException:
        resp.close()
        raise
    return resp


def _engine_http_get(url):
    with _engine_http_open(url) as resp:
        return resp.read()


def _engine_http_get_limited(url, max_bytes):
    """Fetch HTTPS payload with strict streaming byte cap to prevent OOM/DoS."""
    with _engine_http_open(url) as resp:
        hdrs = getattr(resp, "headers", None)
        cl = _parse_nonneg_int_header(hdrs.get("Content-Length") if hdrs is not None and hasattr(hdrs, "get") else None)
        if cl is not None and cl > max_bytes:
            raise RuntimeError(f"remote response Content-Length ({cl}) exceeds limit ({max_bytes} bytes)")
        chunks = []
        total = 0
        while True:
            step = min(65536, max_bytes - total + 1)
            chunk = resp.read(step)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(f"remote response exceeded maximum allowed size ({max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)


def _is_strong_etag(etag):
    """Return True iff etag is a non-empty strong HTTP ETag (rejects weak W/ ETags)."""
    if not isinstance(etag, str):
        return False
    s = etag.strip()
    return bool(s) and not s.lower().startswith("w/")


def _parse_nonneg_int_header(raw):
    """Safely parse a non-negative ASCII decimal integer header value, returning None if malformed."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or not s.isascii() or not s.isdigit():
        return None
    return int(s)


def _harden_posix_mode(path, mode=0o755):
    """Harden a non-symlink POSIX file or directory without an islink->chmod TOCTOU window."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fchmod(fd, mode)
    except OSError:
        pass
    finally:
        os.close(fd)


def _refuse_symlink_dir(path, label):
    if os.path.islink(path):
        raise RuntimeError(f"qf_native: refusing symlinked {label} directory: {path}")


def _refuse_symlink_bin_tree(bin_dir):
    parent = os.path.dirname(os.path.abspath(bin_dir))
    _refuse_symlink_dir(parent, "engine bin parent")
    _refuse_symlink_dir(bin_dir, "engine bin")


def _atomic_open_flags():
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    return flags


def _atomic_rw_open_flags():
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    return flags


def _make_part_path(directory, name):
    sname = str(name)
    if not sname or "/" in sname or "\\" in sname or ".." in sname:
        raise RuntimeError(f"qf_native: refusing unsafe engine part name: {name!r}")
    part_path = os.path.join(directory, f".{sname}.part-{os.getpid()}-{secrets.token_hex(8)}")
    _assert_contained(directory, part_path)
    return part_path


def _assert_contained(parent_dir, target_path):
    if os.path.islink(target_path):
        raise RuntimeError(f"qf_native: refusing symlinked engine target: {target_path}")
    real_parent = os.path.realpath(parent_dir)
    abs_target = os.path.abspath(target_path)
    real_target_dir = os.path.realpath(os.path.dirname(abs_target))
    real_target = os.path.join(real_target_dir, os.path.basename(abs_target))
    try:
        common = os.path.commonpath([real_parent, real_target])
    except ValueError as exc:
        raise RuntimeError(f"qf_native: engine target escapes directory {parent_dir}: {target_path}") from exc
    if common != real_parent or real_target == real_parent:
        raise RuntimeError(f"qf_native: engine target escapes directory {parent_dir}: {target_path}")


def _engine_fetch_to(url, dest, label, *, expected_size=None, _sleep=None):
    """Download an engine file atomically with strong-ETag HTTP 206 resume and exponential backoff."""
    if expected_size is not None:
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"invalid expected_size: {expected_size!r}")
    sleep_fn = time.sleep if _sleep is None else _sleep
    backoff_schedule = (1.0, 2.0, 4.0)
    retryable_http_codes = {408, 429, 500, 502, 503, 504}
    range_206_re = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$", re.ASCII)
    range_416_re = re.compile(r"^bytes \*/(\d+)$", re.ASCII)

    fd = os.open(dest, _atomic_rw_open_flags(), 0o600)
    try:
        with os.fdopen(fd, "w+b") as f:
            fd = None
            completed = False
            offset = 0
            pinned_etag = None
            expected_total = None

            for attempt in range(1, _ENGINE_DOWNLOAD_MAX_ATTEMPTS + 1):
                has_more = attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS
                if offset > 0 and _is_strong_etag(pinned_etag):
                    req_headers = {"Range": f"bytes={offset}-"}
                else:
                    if offset > 0:
                        f.seek(0)
                        f.truncate(0)
                        offset = 0
                        pinned_etag = None
                        expected_total = None
                    req_headers = None

                def _reset_part():
                    nonlocal offset, pinned_etag, expected_total
                    f.seek(0)
                    f.truncate(0)
                    offset = 0
                    pinned_etag = None
                    expected_total = None

                def _sleep_if_more():
                    if has_more:
                        sleep_fn(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])

                try:
                    cm = _engine_http_open(url, headers=req_headers) if req_headers else _engine_http_open(url)
                    with cm as resp:
                        status_code = getattr(resp, "status", None)
                        if status_code is None:
                            getcode = getattr(resp, "getcode", None)
                            status_code = getcode() if callable(getcode) else 200
                        hdrs = getattr(resp, "headers", None) or {}
                        resp_etag_raw = hdrs.get("ETag") if hasattr(hdrs, "get") else None
                        resp_etag = resp_etag_raw.strip() if isinstance(resp_etag_raw, str) else None
                        cl = _parse_nonneg_int_header(hdrs.get("Content-Length") if hasattr(hdrs, "get") else None)
                        cr_raw = hdrs.get("Content-Range") if hasattr(hdrs, "get") else None

                        if status_code == 206:
                            m206 = range_206_re.fullmatch(cr_raw.strip()) if isinstance(cr_raw, str) else None
                            valid_206 = False
                            if req_headers is not None and m206 is not None:
                                r_start = int(m206.group(1))
                                r_end = int(m206.group(2))
                                r_total = int(m206.group(3))
                                valid_206 = (
                                    r_start == offset
                                    and r_end >= r_start
                                    and r_total > r_end
                                    and (expected_total is None or r_total == expected_total)
                                    and (expected_size is None or r_total == expected_size)
                                    and _is_strong_etag(resp_etag)
                                    and resp_etag == pinned_etag
                                    and (cl is None or cl == (r_end - r_start + 1))
                                )
                            if not valid_206:
                                _reset_part()
                                _sleep_if_more()
                                continue
                            expected_total = r_total
                            f.seek(offset)
                            f.truncate(offset)
                        elif status_code == 200:
                            _reset_part()
                            if expected_size is not None and cl is not None and cl > expected_size:
                                raise RuntimeError(
                                    f"download Content-Length ({cl}) exceeds expected size ({expected_size})"
                                )
                            pinned_etag = resp_etag if _is_strong_etag(resp_etag) else None
                            expected_total = cl
                        elif status_code in retryable_http_codes:
                            raise urllib.error.HTTPError(url, status_code, f"HTTP {status_code}", hdrs, None)
                        else:
                            raise RuntimeError(f"unexpected HTTP status {status_code} downloading {label}")

                        hard_limit = expected_size if expected_size is not None else expected_total
                        disp_total = hard_limit or 0
                        for chunk in iter(lambda: resp.read(1 << 20), b""):
                            if hard_limit is not None and offset + len(chunk) > hard_limit:
                                raise RuntimeError(
                                    f"download exceeded expected size ({offset + len(chunk)} > {hard_limit})"
                                )
                            f.write(chunk)
                            offset += len(chunk)
                            _engine_status(
                                "downloading",
                                f"{label}: {offset >> 20} of {disp_total >> 20 if disp_total else '?'} MB",
                            )

                        want_len = expected_size if expected_size is not None else expected_total
                        if want_len is not None and offset > want_len:
                            raise RuntimeError(f"download exceeded expected size ({offset} > {want_len})")
                        if want_len is None or offset == want_len:
                            completed = True
                            break
                        if not _is_strong_etag(pinned_etag):
                            _reset_part()
                        _sleep_if_more()
                        continue
                except urllib.error.HTTPError as exc:
                    if exc.code == 416:
                        cr416 = (
                            exc.headers.get("Content-Range")
                            if exc.headers is not None and hasattr(exc.headers, "get")
                            else None
                        )
                        m416 = range_416_re.fullmatch(cr416.strip()) if isinstance(cr416, str) else None
                        total_416 = int(m416.group(1)) if m416 is not None else None
                        if (
                            total_416 is not None
                            and offset > 0
                            and total_416 == offset
                            and (expected_total is None or total_416 == expected_total)
                            and (expected_size is None or total_416 == expected_size)
                        ):
                            completed = True
                            break
                        _reset_part()
                        _sleep_if_more()
                        continue
                    if exc.code in retryable_http_codes:
                        if not has_more:
                            raise
                        if not _is_strong_etag(pinned_etag):
                            _reset_part()
                        _sleep_if_more()
                        continue
                    raise
                except (ValueError, RuntimeError, PermissionError):
                    raise
                except (TimeoutError, http.client.IncompleteRead, http.client.HTTPException, urllib.error.URLError, OSError):
                    if not has_more:
                        raise
                    if not _is_strong_etag(pinned_etag):
                        _reset_part()
                    _sleep_if_more()
                    continue

            if not completed:
                want_len = expected_size if expected_size is not None else expected_total
                missing = max(0, (want_len or 0) - offset)
                raise http.client.IncompleteRead(b"", missing)

            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            if os.name == "posix":
                try:
                    os.fchmod(f.fileno(), 0o755)
                except OSError:
                    pass
            return h.hexdigest()
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(dest)
        except OSError:
            pass
        raise


def _sha256_of(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _version_key(v):
    return tuple(int(x) for x in v.split("."))


def _normalize_version_tuple(val):
    if isinstance(val, tuple) and len(val) >= 3:
        return tuple(int(x) for x in val[:3])
    if isinstance(val, str):
        s = val.strip()
        if _ENGINE_VERSION_RE.fullmatch(s):
            return _version_key(s)
    return None


def _raw_engine_version_str(lib):
    if lib is None:
        return None
    fn = getattr(lib, "qf_version", None)
    if not callable(fn):
        return None
    if isinstance(fn, ctypes._CFuncPtr):
        try:
            fn.restype = ctypes.c_char_p
            fn.argtypes = []
        except (AttributeError, TypeError):
            pass
    try:
        raw = fn()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    if not isinstance(raw, str):
        return None
    return raw.strip()


def _parse_runtime_engine_version(raw_s):
    if not raw_s:
        return None
    stripped = raw_s.strip()
    body = re.sub(r"^quantfunc\s+", "", stripped)
    if body.endswith("-pc"):
        return _LEGACY_PLACEHOLDER_VERSION
    m = _STRICT_RUNTIME_VERSION_RE.fullmatch(stripped)
    if m is None:
        return None
    return tuple(int(g) for g in m.groups())


def _managed_marker_version(so_path):
    """Best-effort (major, minor, patch) engine version from managed marker or versioned dir."""
    if not so_path:
        return None
    _, marker = _marker_of(so_path)
    if isinstance(marker, dict):
        ver = marker.get("version")
        if isinstance(ver, str) and _ENGINE_VERSION_RE.fullmatch(ver):
            return _version_key(ver)
    parent = os.path.realpath(os.path.dirname(so_path))
    pm = _ENGINE_PAIR_RE.fullmatch(os.path.basename(parent))
    if pm is not None:
        return _version_key(pm.group(1))
    vpath = os.path.join(parent, _ENGINE_PLUGIN_VERSION_FILE)
    if os.path.isfile(vpath):
        try:
            with open(vpath, encoding="utf-8") as f:
                doc = json.load(f)
            eng_v = (doc.get("engine") or doc.get("version")) if isinstance(doc, dict) else None
            if isinstance(eng_v, str) and _ENGINE_VERSION_RE.fullmatch(eng_v):
                return _version_key(eng_v)
        except (OSError, ValueError, TypeError):
            pass
    return None


def engine_version_tuple(lib):
    """Strict (major, minor, patch) engine version tuple, returning legacy (0,0,0) for *-pc or None if invalid."""
    if lib is None:
        return None
    override = _normalize_version_tuple(getattr(lib, "_qf_engine_version", None))
    if override is not None:
        return override
    marker_ver = _normalize_version_tuple(getattr(lib, "_qf_marker_version", None))
    runtime_ver = _parse_runtime_engine_version(_raw_engine_version_str(lib))
    if runtime_ver is None:
        return None
    if marker_ver is not None:
        return min(marker_ver, runtime_ver)
    return runtime_ver


def options_use_audio_cond_select(opts):
    """Return True when session options carry any audio condition-selection wire field."""
    if not isinstance(opts, dict):
        return False
    av_conds = opts.get("av_conds")
    if isinstance(av_conds, (list, tuple)):
        for cond in av_conds:
            if isinstance(cond, dict) and cond.get("audio_keep_mask_b64") is not None:
                return True
    return False


def options_use_cond_select(opts):
    """Return True when session options carry any condition-selection wire field."""
    if not isinstance(opts, dict):
        return False
    if any(k in opts and opts[k] is not None for k in _COND_SELECT_SESSION_KEYS):
        return True
    av_conds = opts.get("av_conds")
    if isinstance(av_conds, (list, tuple)):
        for cond in av_conds:
            if isinstance(cond, dict) and (
                cond.get("keep_mask_b64") is not None or cond.get("audio_keep_mask_b64") is not None
            ):
                return True
    return False


def engine_supports_audio_cond_select(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_AUDIO_COND_SELECT (0.0.27)."""
    target = _LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(
        ver is not None
        and ver != _LEGACY_PLACEHOLDER_VERSION
        and ver >= _MIN_ENGINE_VERSION_AUDIO_COND_SELECT
    )


def engine_supports_dual_xfm(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_DUAL_XFM (0.0.27)."""
    target = _LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(ver is not None and ver >= _MIN_ENGINE_VERSION_DUAL_XFM)


def assert_engine_supports_dual_xfm(lib, feature="dual-transformer weight handoff"):
    """Fail closed when loaded engine library is older than _MIN_ENGINE_VERSION_DUAL_XFM."""
    ver = engine_version_tuple(lib)
    min_ver = _MIN_ENGINE_VERSION_DUAL_XFM
    min_str = ".".join(str(x) for x in min_ver)
    if ver is None or ver == _LEGACY_PLACEHOLDER_VERSION or ver < min_ver:
        ver_str = "unknown" if ver is None else ".".join(str(x) for x in ver)
        raise RuntimeError(
            f"QuantFunc PC Engine {ver_str} does not support {feature}; "
            f"run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )


def _assert_min_engine_version(lib, min_ver, feature):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < min_ver version."""
    ver = engine_version_tuple(lib)
    min_str = ".".join(str(x) for x in min_ver)
    raw_s = _raw_engine_version_str(lib)
    marker_ver = _normalize_version_tuple(getattr(lib, "_qf_marker_version", None))
    if ver is None:
        detail = f"unparseable qf_version={raw_s!r}" if raw_s else "missing or empty qf_version"
        raise RuntimeError(
            f"QuantFunc PC Engine version could not be determined ({detail}) "
            f"and cannot safely enable {feature}; run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )
    if ver == _LEGACY_PLACEHOLDER_VERSION:
        raw_label = repr(raw_s) if raw_s else "'0.0.0'"
        marker_note = f", marker={'.'.join(str(x) for x in marker_ver)}" if marker_ver is not None else ""
        raise RuntimeError(
            f"QuantFunc PC Engine legacy build (qf_version={raw_label}{marker_note}) "
            f"does not support {feature}; run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )
    if ver < min_ver:
        ver_str = ".".join(str(x) for x in ver)
        raise RuntimeError(
            f"QuantFunc PC Engine {ver_str} does not support {feature}; "
            f"run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )


def assert_engine_supports_cond_select(lib, feature="condition selection"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 26) version."""
    _assert_min_engine_version(lib, _MIN_ENGINE_VERSION_COND_SELECT, feature)


def assert_engine_supports_audio_cond_select(lib, feature="audio condition selection"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 27) version."""
    _assert_min_engine_version(lib, _MIN_ENGINE_VERSION_AUDIO_COND_SELECT, feature)


def is_real_or_versioned_engine_lib(lib):
    """Return True for a real ctypes.CDLL or any handle carrying version metadata or callable qf_version."""
    if lib is None:
        return False
    return bool(
        isinstance(lib, ctypes.CDLL)
        or callable(getattr(lib, "qf_version", None))
        or getattr(lib, "_qf_engine_version", None) is not None
        or getattr(lib, "_qf_marker_version", None) is not None
    )


def engine_supports_v028(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_V028 (0.0.28)."""
    target = _LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(
        ver is not None
        and ver != _LEGACY_PLACEHOLDER_VERSION
        and ver >= _MIN_ENGINE_VERSION_V028
    )


def assert_engine_supports_v028(lib, feature="step-level precision refinement"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 28) version."""
    _assert_min_engine_version(lib, _MIN_ENGINE_VERSION_V028, feature)


def engine_choice(device_idx=0, *, cuda_major=None, sm=None):
    """(cuda_major, sm) for this machine (or explicit overrides); raises EngineNotInstallable if unsupported."""
    plat = _engine_platform()
    if plat is None:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only; put the engine library "
            f"in bin/{_BIN_SUBDIR}/")
    hosts = plat["hosts"]
    if cuda_major is not None:
        major = _normalize_cuda_major(cuda_major)
        if major not in hosts:
            raise EngineNotInstallable(
                f"no QuantFunc engine is published for CUDA {major}; published: CUDA {sorted(hosts)}")
    else:
        torch_major, driver_major = _torch_cuda_major(), _driver_cuda_major()
        if torch_major is None:
            raise EngineNotInstallable(
                "PyTorch reports no CUDA version (a CPU-only PyTorch?); the QuantFunc engine needs a "
                "CUDA build of PyTorch; no engine was installed")
        if torch_major not in hosts:
            raise EngineNotInstallable(
                f"no QuantFunc engine is published for CUDA {torch_major} "
                f"(torch CUDA {torch_major}, driver CUDA {driver_major}); published: CUDA {sorted(hosts)}")
        if driver_major is not None and driver_major < torch_major:
            raise EngineNotInstallable(
                f"your NVIDIA driver runs up to CUDA {driver_major}, but torch uses CUDA {torch_major}: "
                f"update the driver; no engine was installed")
        major = torch_major

    if sm is not None:
        chosen_sm = _normalize_sm(sm)
    else:
        chosen_sm = _gpu_sm(device_idx)
        if chosen_sm is None:
            raise EngineNotInstallable("no CUDA GPU is visible to torch; no engine was installed")
    if chosen_sm not in _CONSUMER_SMS:
        supported = ", ".join(f"{s // 10}.{s % 10}" for s in _CONSUMER_SMS)
        raise EngineNotInstallable(
            f"no QuantFunc PC Engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"supported consumer GPUs: SM {supported}; no engine was installed")
    return major, chosen_sm


def _engine_pick_version(versions, plugin_version, major):
    suffix = "-12" if major == 12 else ""
    best = best_lib = None
    for key, info_entry in (versions or {}).items():
        if not (isinstance(key, str) and _ENGINE_VERSION_RE.fullmatch(key)
                and isinstance(info_entry, dict) and info_entry.get("kernel_so")):
            continue
        req = info_entry.get("comfy" + suffix, info_entry.get("comfy"))
        lib = info_entry.get("lib" + suffix, info_entry.get("lib", key))
        if not all(isinstance(x, str) and _ENGINE_VERSION_RE.fullmatch(x) for x in (req, lib)):
            continue
        if _version_key(req) <= _version_key(plugin_version) and (
                best is None or _version_key(lib) > _version_key(best_lib)):
            best, best_lib = key, lib
    return best


def _normalize_mirror(mirror=None):
    """Normalize official engine mirror mode ('global' or 'cn') from arg or QF_ENGINE_MIRROR."""
    arg = "" if mirror is None else str(mirror).strip().lower()
    if arg and arg not in _VALID_ENGINE_MIRRORS:
        raise ValueError(f"unsupported engine mirror {mirror!r}; expected one of {_VALID_ENGINE_MIRRORS}")
    if arg in ("global", "cn"):
        return arg
    env_val = os.environ.get(_ENV_ENGINE_MIRROR, "").strip().lower()
    if not env_val or env_val == "auto":
        return "global"
    if env_val in ("global", "cn"):
        return env_val
    raise ValueError(f"unsupported {_ENV_ENGINE_MIRROR} {env_val!r}; expected one of {_VALID_ENGINE_MIRRORS}")


def _validate_engine_source(source):
    """Validate --source against active R2/CN set and emit a migration error for retired sources."""
    if not isinstance(source, str):
        raise ValueError(f"Unsupported engine source {source!r}; expected one of {_VALID_ENGINE_SOURCES}")
    norm = source.strip().lower()
    if norm in _RETIRED_ENGINE_SOURCES:
        raise ValueError(
            f"Engine source {source!r} was retired in Engine 0.0.28; official engine binaries are now hosted on "
            f"Cloudflare R2 ({_ENGINE_R2_BASE}). Use '--source auto' (default) or '--source r2', "
            f"or pass '--base-url <https://...>' for a custom mirror."
        )
    if norm not in _VALID_ENGINE_SOURCES:
        raise ValueError(f"Unsupported engine source {source!r}; expected one of {_VALID_ENGINE_SOURCES}")
    return norm


def _resolve_engine_sources(*, source="auto", mirror=None, base_url=None, allow_private_mirror=False):
    """Validate and resolve ordered [(source_name, base_url, use_private)] bootstrap/download sources."""
    norm_source = _validate_engine_source(source)
    _normalize_mirror(mirror)
    env_allow = os.environ.get(_ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in _TRUTHY_ENV
    eff_allow_private = bool(allow_private_mirror or env_allow)
    raw_base = base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is not None:
        clean = validate_https_url(raw_base, allow_private_mirror=eff_allow_private)
        return [("custom", clean, eff_allow_private)]
    if _ENGINE_BASE_URL != _ENGINE_SOURCES["r2"] and norm_source in ("auto", "r2"):
        clean = validate_https_url(_ENGINE_BASE_URL, allow_private_mirror=eff_allow_private)
        return [("custom", clean, eff_allow_private)]
    # Always return a non-empty HTTPS URL; deferred '--source cn' is validated once a signed manifest is decoded.
    return [("r2", _ENGINE_SOURCES["r2"], False)]


def _validate_install_args(*, device_idx=None, cuda_major=None, sm=None, version=None,
                           source="auto", mirror=None, base_url=None, allow_private_mirror=False):
    """Zero-side-effect preflight validation of all installer/checker arguments before any FS/lock/network call."""
    if device_idx is not None:
        if isinstance(device_idx, bool) or not isinstance(device_idx, int):
            raise ValueError(f"device_idx must be a non-negative integer, got {device_idx!r}")
        if device_idx < 0:
            raise ValueError(f"device_idx must be >= 0, got {device_idx!r}")
    norm_cuda = _normalize_cuda_major(cuda_major) if cuda_major is not None else None
    norm_sm = _normalize_sm(sm) if sm is not None else None
    norm_ver = None
    if version is not None:
        if not isinstance(version, str) or not _ENGINE_VERSION_RE.fullmatch(version.strip()):
            raise ValueError(f"invalid engine version {version!r}; expected X.Y.Z")
        norm_ver = version.strip()
    sources = _resolve_engine_sources(
        source=source, mirror=mirror, base_url=base_url, allow_private_mirror=allow_private_mirror
    )
    return norm_cuda, norm_sm, norm_ver, sources


def _load_verify_integrity_helper():
    """Lazily load scripts/verify_integrity.py when present beside qf_engine.py."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "verify_integrity.py")
    if not os.path.isfile(script):
        return None
    import importlib.util as ilu  # noqa: PLC0415
    spec = ilu.spec_from_file_location("qf_native_verify_integrity", script)
    if spec is None or spec.loader is None:
        return None
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _configure_authenticode_ctypes(wintrust, crypt32=None):
    """Explicitly configure Win64 ctypes argtypes/restype (prevent 64-bit HANDLE/PCCERT_CONTEXT truncation)."""
    def _cfg(obj, name, restype, argtypes):
        fn = getattr(obj, name, None)
        if fn is None:
            return
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass

    _cfg(wintrust, "WinVerifyTrust", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
    if crypt32 is None:
        return
    _cfg(
        crypt32,
        "CryptQueryObject",
        ctypes.c_int32,
        [
            ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ],
    )
    _cfg(
        crypt32,
        "CryptMsgGetParam",
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)],
    )
    _cfg(
        crypt32,
        "CertFindCertificateInStore",
        ctypes.c_void_p,
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p],
    )
    _cfg(
        crypt32,
        "CertGetNameStringW",
        ctypes.c_uint32,
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32],
    )
    _cfg(crypt32, "CertFreeCertificateContext", ctypes.c_int32, [ctypes.c_void_p])
    _cfg(crypt32, "CertCloseStore", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint32])
    _cfg(crypt32, "CryptMsgClose", ctypes.c_int32, [ctypes.c_void_p])


def verify_windows_authenticode(path, *, expected_org=_WINDOWS_AUTH_ORG, windll=None, is_windows=None):
    """Verify Windows PE Authenticode signature, chain, timestamp, and signer org via native Win32 ctypes."""
    win_host = (platform.system() == "Windows") if is_windows is None else bool(is_windows)
    if not win_host:
        return None, "UNVERIFIED: Windows Authenticode check requires Windows host"
    helper = _load_verify_integrity_helper()
    if helper is not None and callable(getattr(helper, "verify_windows_authenticode", None)):
        return helper.verify_windows_authenticode(
            path, expected_org=expected_org, windll=windll, is_windows=win_host
        )
    dll_root = windll if windll is not None else getattr(ctypes, "windll", None)
    if dll_root is None:
        return False, "Windows ctypes.windll unavailable"

    # Self-contained native WinVerifyTrust + CryptQueryObject fallback (strict org + timestamp parity).
    class _Guid(ctypes.Structure):
        _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]

    class _FileInfo(ctypes.Structure):
        _fields_ = [("cbStruct", ctypes.c_uint32), ("pcwszFilePath", ctypes.c_wchar_p),
                    ("hFile", ctypes.c_void_p), ("pgKnownSubject", ctypes.c_void_p)]

    class _WinTrustData(ctypes.Structure):
        _fields_ = [
            ("cbStruct", ctypes.c_uint32), ("pPolicyCallbackData", ctypes.c_void_p),
            ("pSIPClientData", ctypes.c_void_p), ("dwUIChoice", ctypes.c_uint32),
            ("fdwRevocationChecks", ctypes.c_uint32), ("dwUnionChoice", ctypes.c_uint32),
            ("pFile", ctypes.POINTER(_FileInfo)), ("dwStateAction", ctypes.c_uint32),
            ("hWVTStateData", ctypes.c_void_p), ("pwszURLReference", ctypes.c_wchar_p),
            ("dwProvFlags", ctypes.c_uint32), ("dwUIContext", ctypes.c_uint32),
        ]

    class _CryptoApiBlob(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.c_void_p)]

    class _CryptAlgorithmIdentifier(ctypes.Structure):
        _fields_ = [("pszObjId", ctypes.c_char_p), ("Parameters", _CryptoApiBlob)]

    class _FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    class _CryptBitBlob(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.c_void_p), ("cUnusedBits", ctypes.c_uint32)]

    class _CertPublicKeyInfo(ctypes.Structure):
        _fields_ = [("Algorithm", _CryptAlgorithmIdentifier), ("PublicKey", _CryptBitBlob)]

    class _CryptAttribute(ctypes.Structure):
        _fields_ = [("pszObjId", ctypes.c_char_p), ("cValue", ctypes.c_uint32), ("rgValue", ctypes.c_void_p)]

    class _CryptAttributes(ctypes.Structure):
        _fields_ = [("cAttr", ctypes.c_uint32), ("rgAttr", ctypes.POINTER(_CryptAttribute))]

    class _SignerInfo(ctypes.Structure):
        _fields_ = [
            ("dwVersion", ctypes.c_uint32),
            ("Issuer", _CryptoApiBlob),
            ("SerialNumber", _CryptoApiBlob),
            ("HashAlgorithm", _CryptAlgorithmIdentifier),
            ("HashEncryptionAlgorithm", _CryptAlgorithmIdentifier),
            ("EncryptedHash", _CryptoApiBlob),
            ("AuthAttrs", _CryptAttributes),
            ("UnauthAttrs", _CryptAttributes),
        ]

    class _CertInfo(ctypes.Structure):
        _fields_ = [
            ("dwVersion", ctypes.c_uint32),
            ("SerialNumber", _CryptoApiBlob),
            ("SignatureAlgorithm", _CryptAlgorithmIdentifier),
            ("Issuer", _CryptoApiBlob),
            ("NotBefore", _FileTime),
            ("NotAfter", _FileTime),
            ("Subject", _CryptoApiBlob),
            ("SubjectPublicKeyInfo", _CertPublicKeyInfo),
            ("IssuerUniqueId", _CryptBitBlob),
            ("SubjectUniqueId", _CryptBitBlob),
            ("cExtension", ctypes.c_uint32),
            ("rgExtension", ctypes.c_void_p),
        ]

    wintrust = getattr(dll_root, "wintrust", None)
    crypt32 = getattr(dll_root, "crypt32", None)
    if wintrust is None or crypt32 is None:
        return False, "Windows wintrust/crypt32 ctypes providers unavailable"
    _configure_authenticode_ctypes(wintrust, crypt32)

    file_path = os.fspath(path)
    action_guid = _Guid(0x00AAC56B, 0xCD44, 0x11D0, (ctypes.c_ubyte * 8)(0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE))
    file_info = _FileInfo(cbStruct=ctypes.sizeof(_FileInfo), pcwszFilePath=file_path)
    wt_data = _WinTrustData(
        cbStruct=ctypes.sizeof(_WinTrustData), dwUIChoice=2, fdwRevocationChecks=1,
        dwUnionChoice=1, pFile=ctypes.pointer(file_info), dwStateAction=1, dwProvFlags=0x00001040,
    )
    try:
        rc = int(wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data)))
    finally:
        if wt_data.hWVTStateData:
            wt_data.dwStateAction = 2
            wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data))
    if rc != 0:
        return False, f"WinVerifyTrust failed with HRESULT 0x{rc & 0xFFFFFFFF:08x}"

    enc, ctype, ftype = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
    h_store, h_msg = ctypes.c_void_p(), ctypes.c_void_p()
    if not crypt32.CryptQueryObject(
        1, ctypes.c_wchar_p(file_path), 1 << 10, 1 << 1, 0,
        ctypes.byref(enc), ctypes.byref(ctype), ctypes.byref(ftype),
        ctypes.byref(h_store), ctypes.byref(h_msg), None,
    ):
        return False, "CryptQueryObject failed to extract embedded Authenticode PKCS#7 signature"

    cert_ctx = None
    try:
        cb_signer = ctypes.c_uint32(0)
        if not crypt32.CryptMsgGetParam(h_msg, 6, 0, None, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam size query failed"
        if cb_signer.value < ctypes.sizeof(_SignerInfo):
            return False, f"signer info buffer too small ({cb_signer.value} bytes)"
        signer_buf = ctypes.create_string_buffer(cb_signer.value)
        if not crypt32.CryptMsgGetParam(h_msg, 6, 0, signer_buf, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam read failed"
        sinfo = ctypes.cast(signer_buf, ctypes.POINTER(_SignerInfo)).contents
        ts_oids = (b"1.2.840.113549.1.9.6", b"1.3.6.1.4.1.311.3.3.1")
        has_ts = (
            int(sinfo.UnauthAttrs.cAttr) > 0
            and bool(sinfo.UnauthAttrs.rgAttr)
            and any(sinfo.UnauthAttrs.rgAttr[i].pszObjId in ts_oids for i in range(int(sinfo.UnauthAttrs.cAttr)))
        )
        if not has_ts:
            return False, "Authenticode signature is missing an RFC 3161 or PKCS#9 timestamp"

        cert_query = _CertInfo()
        cert_query.Issuer = sinfo.Issuer
        cert_query.SerialNumber = sinfo.SerialNumber
        cert_ctx = crypt32.CertFindCertificateInStore(
            h_store.value or h_store, 0x00010001, 0, 0x000B0000, ctypes.byref(cert_query), None
        )
        if not cert_ctx:
            return False, "signer certificate not found in PKCS#7 store"

        def _qname(oid):
            buf = ctypes.create_unicode_buffer(512)
            nc = crypt32.CertGetNameStringW(cert_ctx, 3, 0, ctypes.c_char_p(oid), buf, len(buf))
            return buf.value.strip() if nc and nc > 1 else ""

        org_name = _qname(b"2.5.4.10")
        common_name = _qname(b"2.5.4.3")
        if org_name:
            if org_name != expected_org:
                return False, f"unexpected Authenticode organization {org_name!r}, expected {expected_org!r}"
        elif common_name != expected_org:
            return False, f"unexpected Authenticode CN {common_name!r}, expected {expected_org!r}"
        return True, f"Windows Authenticode verified ({expected_org}, timestamped)"
    finally:
        if cert_ctx:
            crypt32.CertFreeCertificateContext(cert_ctx)
        if h_store.value:
            crypt32.CertCloseStore(h_store, 0)
        if h_msg.value:
            crypt32.CryptMsgClose(h_msg)


def _assert_not_r2_dev_or_gh_api(url):
    """Refuse forbidden GitHub REST API and *.r2.dev development endpoints."""
    parts = urllib.parse.urlsplit(str(url))
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if host == _FORBIDDEN_GH_API_HOST:
        raise ValueError(f"refusing forbidden GitHub REST API host in URL: {url!r}")
    if host == "r2.dev" or host.endswith(_FORBIDDEN_R2_DEV_SUFFIX):
        raise ValueError(f"refusing forbidden *.r2.dev host in URL: {url!r}")


def _ed25519_decode_point(raw_bytes):
    """Decode a canonical 32-byte RFC 8032 compressed Edwards25519 point to extended coordinates."""
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) != 32:
        return None
    p = (1 << 255) - 19
    d = (-121665 * pow(121666, -1, p)) % p
    i_root = pow(2, (p - 1) // 4, p)
    val = int.from_bytes(raw_bytes, "little")
    sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    if y >= p:
        return None
    x2 = ((y * y - 1) * pow((d * y * y + 1) % p, -1, p)) % p
    if x2 == 0:
        if sign:
            return None
        return (0, y, 1, 0)
    x = pow(x2, (p + 3) // 8, p)
    if (x * x - x2) % p != 0:
        x = (x * i_root) % p
    if (x * x - x2) % p != 0:
        return None
    if (x & 1) != sign:
        x = p - x
    return (x, y, 1, (x * y) % p)


def _ed25519_verify(pubkey, msg, sig):
    """Pure-stdlib RFC 8032 Ed25519 signature verifier with strict anti-malleability and torsion guards."""
    if (
        not isinstance(pubkey, (bytes, bytearray))
        or not isinstance(msg, (bytes, bytearray))
        or not isinstance(sig, (bytes, bytearray))
    ):
        return False
    pub_b = bytes(pubkey)
    msg_b = bytes(msg)
    sig_b = bytes(sig)
    if len(pub_b) != 32 or len(sig_b) != 64:
        return False
    p = (1 << 255) - 19
    order_l = (1 << 252) + 27742317777372353535851937790883648493
    d = (-121665 * pow(121666, -1, p)) % p
    scalar_s = int.from_bytes(sig_b[32:], "little")
    if not (0 <= scalar_s < order_l):
        return False
    a_pt = _ed25519_decode_point(pub_b)
    r_pt = _ed25519_decode_point(sig_b[:32])
    if a_pt is None or r_pt is None:
        return False

    def _pt_add(p1, p2):
        x1, y1, z1, t1 = p1
        x2, y2, z2, t2 = p2
        a_v = ((y1 - x1) * (y2 - x2)) % p
        b_v = ((y1 + x1) * (y2 + x2)) % p
        c_v = (2 * d * t1 * t2) % p
        d_v = (2 * z1 * z2) % p
        e_v = (b_v - a_v) % p
        f_v = (d_v - c_v) % p
        g_v = (d_v + c_v) % p
        h_v = (b_v + a_v) % p
        return ((e_v * f_v) % p, (g_v * h_v) % p, (f_v * g_v) % p, (e_v * h_v) % p)

    def _pt_mul(pt, n):
        res = (0, 1, 1, 0)
        acc = pt
        while n > 0:
            if n & 1:
                res = _pt_add(res, acc)
            acc = _pt_add(acc, acc)
            n >>= 1
        return res

    def _pt_eq(p1, p2):
        return (
            (p1[0] * p2[2] - p2[0] * p1[2]) % p == 0
            and (p1[1] * p2[2] - p2[1] * p1[2]) % p == 0
        )

    ident = (0, 1, 1, 0)
    if _pt_eq(_pt_mul(a_pt, 8), ident) or _pt_eq(_pt_mul(r_pt, 8), ident):
        return False

    by = (4 * pow(5, -1, p)) % p
    b_pt = _ed25519_decode_point(by.to_bytes(32, "little"))
    if b_pt is None:
        return False
    k = int.from_bytes(hashlib.sha512(sig_b[:32] + pub_b + msg_b).digest(), "little") % order_l
    return _pt_eq(_pt_mul(b_pt, scalar_s), _pt_add(r_pt, _pt_mul(a_pt, k)))


def _active_manifest_verify_pubkeys(pubkeys=None):
    """Return active validated {key_id: 64-hex pubkey} mapping; skip empty placeholders, fail closed on malformed keys."""
    table = _MANIFEST_VERIFY_PUBKEYS if pubkeys is None else pubkeys
    if not isinstance(table, dict):
        return {}
    out = {}
    for k, v in table.items():
        if not isinstance(k, str) or not k:
            continue
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if not isinstance(v, str):
            raise ValueError(f"invalid release manifest verification public key for {k!r}")
        norm_v = v.strip().lower()
        if not _ENVELOPE_KEY_ID_RE.fullmatch(k) or not _ENGINE_SHA256_RE.fullmatch(norm_v):
            raise ValueError(f"invalid release manifest verification public key hex for {k!r}")
        out[k] = norm_v
    return out


def verify_signed_manifest_envelope(raw_envelope_bytes, *, pubkeys=None):
    """Verify a self-contained atomic signed manifest envelope through all 7 fail-closed gates."""
    if (
        not isinstance(raw_envelope_bytes, (bytes, bytearray))
        or len(raw_envelope_bytes) == 0
        or len(raw_envelope_bytes) > _REMOTE_MANIFEST_ENVELOPE_MAX_BYTES
    ):
        raise RuntimeError(
            f"signed manifest envelope size out of bounds ({len(raw_envelope_bytes) if isinstance(raw_envelope_bytes, (bytes, bytearray)) else -1} bytes)"
        )
    try:
        env = json.loads(bytes(raw_envelope_bytes).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"malformed signed manifest envelope JSON: {exc}") from exc
    if not isinstance(env, dict):
        raise RuntimeError("signed manifest envelope must be a JSON object")
    allowed_fields = {
        "schema",
        "alg",
        "domain",
        "key_id",
        "signed_at_utc",
        "manifest_sha256",
        "sig_hex",
        "manifest_b64",
    }
    extra_fields = set(env.keys()) - allowed_fields
    if extra_fields:
        raise RuntimeError(f"signed manifest envelope contains unexpected field(s): {sorted(extra_fields)}")
    if type(env.get("schema")) is not int or env["schema"] != 1:
        raise RuntimeError(f"unsupported signed manifest envelope schema: {env.get('schema')!r}")
    if env.get("alg") != "ed25519":
        raise RuntimeError(f"unsupported signed manifest envelope algorithm: {env.get('alg')!r}")
    if env.get("domain") != "QF-ENGINE-MANIFEST-V2":
        raise RuntimeError(f"invalid signed manifest envelope domain: {env.get('domain')!r}")
    signed_at = env.get("signed_at_utc")
    if not isinstance(signed_at, str) or not _ENVELOPE_UTC_RE.fullmatch(signed_at):
        raise RuntimeError(f"invalid signed_at_utc timestamp in envelope: {signed_at!r}")
    key_id = env.get("key_id")
    if not isinstance(key_id, str) or not _ENVELOPE_KEY_ID_RE.fullmatch(key_id):
        raise RuntimeError(f"invalid key_id in envelope: {key_id!r}")
    manifest_sha = env.get("manifest_sha256")
    if not isinstance(manifest_sha, str) or not _ENGINE_SHA256_RE.fullmatch(manifest_sha):
        raise RuntimeError(f"invalid manifest_sha256 in envelope: {manifest_sha!r}")
    sig_hex = env.get("sig_hex")
    if not isinstance(sig_hex, str) or not _ENVELOPE_SIG_HEX_RE.fullmatch(sig_hex):
        raise RuntimeError("invalid sig_hex in signed manifest envelope")
    manifest_b64 = env.get("manifest_b64")
    if not isinstance(manifest_b64, str) or not manifest_b64.strip():
        raise RuntimeError("missing manifest_b64 in signed manifest envelope")

    try:
        active_keys = _active_manifest_verify_pubkeys(pubkeys)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if not active_keys:
        raise RuntimeError("no active release manifest verification public keys configured")
    pk_hex = active_keys.get(key_id)
    if not isinstance(pk_hex, str) or not _ENGINE_SHA256_RE.fullmatch(pk_hex):
        raise RuntimeError(f"unknown or invalid manifest signing key_id: {key_id!r}")
    pubkey_bytes = bytes.fromhex(pk_hex)

    try:
        raw_manifest_bytes = base64.b64decode(manifest_b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, ValueError) as exc:
        raise RuntimeError(f"invalid manifest_b64 payload in envelope: {exc}") from exc
    if not raw_manifest_bytes or len(raw_manifest_bytes) > _REMOTE_MANIFEST_MAX_BYTES:
        raise RuntimeError(f"decoded manifest size out of bounds ({len(raw_manifest_bytes)} bytes)")

    actual_sha = hashlib.sha256(raw_manifest_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha, manifest_sha):
        raise RuntimeError("signed manifest envelope SHA-256 mismatch against decoded payload")

    sig_bytes = bytes.fromhex(sig_hex)
    if not _ed25519_verify(pubkey_bytes, _MANIFEST_SIGNING_DOMAIN + raw_manifest_bytes, sig_bytes):
        raise RuntimeError("signed manifest envelope cryptographic verification failed")

    try:
        doc = json.loads(raw_manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"decoded signed manifest is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError("decoded signed manifest must be a JSON object")
    if str(doc.get("status") or "").strip() == "PENDING_STAGE1_RELEASE":
        raise RuntimeError("remote signed manifest cannot carry PENDING_STAGE1_RELEASE status")
    try:
        validate_engine_manifest(doc, require_hashes=True)
    except ValueError as exc:
        raise RuntimeError(f"remote signed manifest failed schema validation: {exc}") from exc
    return doc


def load_engine_manifest(path=None):
    """Read static configs/engine_manifest.json from disk without network calls."""
    target = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), _ENGINE_MANIFEST_REL_PATH)
    with open(target, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError("engine_manifest.json must be a JSON object")
    return doc


def _validate_windows_authenticode_org(org):
    """Validate and return stripped printable ASCII (1..128 chars, no control chars) subject_org."""
    if not isinstance(org, str) or any(ord(ch) < 32 or ord(ch) >= 127 for ch in org):
        raise ValueError(f"invalid windows_authenticode.subject_org: {org!r}")
    clean = org.strip()
    if not clean or len(clean) > 128:
        raise ValueError(f"invalid windows_authenticode.subject_org: {org!r}")
    return clean


def _resolve_windows_authenticode_policy(policy):
    """Resolve (required, expected_org) fail-closed from a verified manifest windows_authenticode dict."""
    if not isinstance(policy, dict):
        return True, _WINDOWS_AUTH_ORG
    eff_org = _WINDOWS_AUTH_ORG
    if "subject_org" in policy:
        try:
            eff_org = _validate_windows_authenticode_org(policy["subject_org"])
        except ValueError:
            eff_org = _WINDOWS_AUTH_ORG
    if policy.get("required") is False:
        return False, eff_org
    return True, eff_org


def validate_engine_manifest(manifest, *, require_hashes=False):
    """Strictly validate schema v2 R2 engine manifest (zero api.github.com, zero *.r2.dev, strict regexes)."""
    if not isinstance(manifest, dict):
        raise ValueError("engine_manifest must be a dict")
    raw_lower = json.dumps(manifest).lower()
    if _FORBIDDEN_GH_API_HOST in raw_lower:
        raise ValueError("engine_manifest must never reference the GitHub REST API host")
    if _FORBIDDEN_R2_DEV_SUFFIX in raw_lower:
        raise ValueError("engine_manifest must never reference *.r2.dev URLs")
    if type(manifest.get("schema")) is not int or manifest.get("schema") != _ENGINE_SETS_SCHEMA:
        raise ValueError(f"unsupported engine_manifest schema: {manifest.get('schema')!r}")
    tag = str(manifest.get("release_tag") or "")
    if not _VALID_MANIFEST_NAME_RE.fullmatch(tag) or ".." in tag:
        raise ValueError(f"invalid release_tag in engine_manifest: {tag!r}")
    ver = str(manifest.get("engine_version") or "")
    if not _ENGINE_VERSION_RE.fullmatch(ver):
        raise ValueError(f"invalid engine_version in engine_manifest: {ver!r}")
    rel_notes = manifest.get("release_notes_url")
    if not isinstance(rel_notes, str) or not rel_notes:
        raise ValueError(f"invalid release_notes_url in engine_manifest: {rel_notes!r}")
    validate_https_url(rel_notes, allow_private_mirror=False)
    _assert_not_r2_dev_or_gh_api(rel_notes)
    sources = manifest.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("engine_manifest missing sources")
    r2_base = sources.get("r2_base")
    if not isinstance(r2_base, str) or not r2_base:
        raise ValueError(f"engine_manifest missing valid sources.r2_base: {r2_base!r}")
    validate_https_url(r2_base, allow_private_mirror=False)
    _assert_not_r2_dev_or_gh_api(r2_base)
    cn_base = sources.get("cn_base")
    if cn_base is not None:
        if not isinstance(cn_base, str) or not cn_base:
            raise ValueError(f"invalid sources.cn_base in engine_manifest: {cn_base!r}")
        validate_https_url(cn_base, allow_private_mirror=False)
        _assert_not_r2_dev_or_gh_api(cn_base)
    mirror_order = sources.get("mirror_order")
    if mirror_order is not None:
        if not isinstance(mirror_order, dict):
            raise ValueError("engine_manifest sources.mirror_order must be an object")
        for m_key in ("global", "cn"):
            m_val = mirror_order.get(m_key)
            if not isinstance(m_val, list) or not m_val or not all(x in ("r2", "cn") for x in m_val):
                raise ValueError(f"invalid sources.mirror_order.{m_key} in engine_manifest: {m_val!r}")
    win_auth = manifest.get("windows_authenticode")
    if win_auth is not None:
        if not isinstance(win_auth, dict):
            raise ValueError("engine_manifest windows_authenticode must be an object")
        req = win_auth.get("required", True)
        if "required" in win_auth and not isinstance(win_auth["required"], bool):
            raise ValueError(f"invalid windows_authenticode.required in engine_manifest: {win_auth['required']!r}")
        for flag_name in ("require_chain", "require_timestamp"):
            if flag_name in win_auth:
                flag_val = win_auth[flag_name]
                if not isinstance(flag_val, bool):
                    raise ValueError(f"invalid windows_authenticode.{flag_name} in engine_manifest: {flag_val!r}")
                if req is True and flag_val is False:
                    raise ValueError(
                        f"windows_authenticode.{flag_name} cannot be false when required is true"
                    )
        if "subject_org" in win_auth:
            raw_org = win_auth["subject_org"]
            clean_org = _validate_windows_authenticode_org(raw_org)
            if raw_org != clean_org:
                raise ValueError(
                    f"windows_authenticode.subject_org must not have leading/trailing whitespace: {raw_org!r}"
                )
    plats = manifest.get("platforms")
    if not isinstance(plats, dict) or not {"linux", "win32"}.issubset(plats):
        raise ValueError("engine_manifest.platforms must include linux and win32")
    for plat_key in ("linux", "win32"):
        majors = (plats.get(plat_key) or {}).get("cuda_majors")
        if not isinstance(majors, dict) or not majors:
            raise ValueError(f"engine_manifest missing cuda_majors for {plat_key}")
        for maj, mdoc in majors.items():
            entries = [("host", mdoc.get("host"))] + [
                (f"kernels.{sk}", kv) for sk, kv in (mdoc.get("kernels") or {}).items()
            ]
            for label, entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError(f"engine_manifest {plat_key}.{maj}.{label} must be an object")
                aname = str(entry.get("asset_name") or "")
                if not _VALID_MANIFEST_NAME_RE.fullmatch(aname) or ".." in aname:
                    raise ValueError(f"invalid asset_name in {plat_key}.{maj}.{label}: {aname!r}")
                fname = str(entry.get("filename") or "")
                if not _VALID_MANIFEST_NAME_RE.fullmatch(fname) or ".." in fname:
                    raise ValueError(f"invalid filename in {plat_key}.{maj}.{label}: {fname!r}")
                rpath = str(entry.get("rel_path") or "").lstrip("/")
                if not rpath or "\\" in rpath or ".." in rpath.split("/"):
                    raise ValueError(f"invalid rel_path in {plat_key}.{maj}.{label}: {rpath!r}")
                sha = entry.get("sha256")
                if require_hashes:
                    if not isinstance(sha, str) or not _ENGINE_SHA256_RE.fullmatch(sha):
                        raise ValueError(f"missing/invalid sha256 in {plat_key}.{maj}.{label}: {sha!r}")
                elif sha is not None and (not isinstance(sha, str) or not _ENGINE_SHA256_RE.fullmatch(sha)):
                    raise ValueError(f"invalid sha256 in {plat_key}.{maj}.{label}: {sha!r}")
                sb = entry.get("size_bytes")
                if sb is not None and (isinstance(sb, bool) or not isinstance(sb, int) or sb <= 0):
                    raise ValueError(f"invalid size_bytes in {plat_key}.{maj}.{label}: {sb!r}")
    return manifest


def resolve_manifest_download_plan(
    manifest,
    *,
    plat_key,
    major,
    gpu_set,
    source="auto",
    mirror=None,
    base_url=None,
    allow_private_mirror=False,
):
    """Build ordered HTTPS download URLs, expected sizes & SHA-256 digests directly from manifest."""
    validate_engine_manifest(manifest, require_hashes=True)
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    plat_doc = (manifest.get("platforms") or {}).get(plat_key) or {}
    major_doc = (plat_doc.get("cuda_majors") or {}).get(str(int(major)))
    if not isinstance(major_doc, dict):
        raise EngineNotInstallable(f"engine_manifest has no CUDA {major} entries for {plat_key}")
    host_entry = major_doc.get("host")
    kernel_entry = (major_doc.get("kernels") or {}).get(gpu_set)
    if not isinstance(host_entry, dict) or not isinstance(kernel_entry, dict):
        raise EngineNotInstallable(f"engine_manifest has no {gpu_set} entry for {plat_key} CUDA {major}")
    release_tag = str(manifest["release_tag"])
    sources_cfg = manifest["sources"]
    r2_base = str(sources_cfg["r2_base"]).rstrip("/")
    cn_base_raw = sources_cfg.get("cn_base")
    cn_base = str(cn_base_raw).rstrip("/") if isinstance(cn_base_raw, str) and cn_base_raw.strip() else None
    env_allow = os.environ.get(_ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in _TRUTHY_ENV
    eff_priv = bool(allow_private_mirror or env_allow)
    raw_base = base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is not None:
        clean_base = validate_https_url(raw_base, allow_private_mirror=eff_priv).rstrip("/")
        src_order = [("custom", clean_base, eff_priv)]
    elif norm_source == "cn":
        if cn_base is None:
            raise ValueError(
                "Engine source 'cn' is not currently enabled in this release manifest (sources.cn_base is null); "
                "use '--source auto' or '--source r2'."
            )
        src_order = [("cn", cn_base, False)]
    elif norm_source == "r2":
        src_order = [("r2", r2_base, False)]
    else:
        if norm_mirror == "cn" and cn_base is not None:
            src_order = [("cn", cn_base, False), ("r2", r2_base, False)]
        else:
            src_order = [("r2", r2_base, False)]

    def _entry_urls(entry):
        rpath = str(entry["rel_path"]).lstrip("/")
        if not rpath or "\\" in rpath or ".." in rpath.split("/"):
            raise ValueError(f"invalid rel_path in engine_manifest: {rpath!r}")
        urls = []
        for sname, sbase, priv in src_order:
            u = validate_https_url(f"{sbase}/{rpath}", allow_private_mirror=priv)
            if sname != "custom":
                _assert_not_r2_dev_or_gh_api(u)
            urls.append((sname, u, priv))
        return urls

    return {
        "version": str(manifest["engine_version"]),
        "release_tag": release_tag,
        "release_notes_url": manifest.get("release_notes_url"),
        "sets": {k: list(v) for k, v in (manifest.get("sets") or {}).items()},
        "host": {
            "filename": str(host_entry["filename"]),
            "sha256": str(host_entry["sha256"]),
            "size_bytes": host_entry.get("size_bytes"),
            "urls": _entry_urls(host_entry),
        },
        "kernel": {
            "filename": str(kernel_entry["filename"]),
            "sha256": str(kernel_entry["sha256"]),
            "size_bytes": kernel_entry.get("size_bytes"),
            "urls": _entry_urls(kernel_entry),
        },
        "windows_authenticode": dict(manifest.get("windows_authenticode") or {}),
    }


def _engine_local_choice():
    if os.environ.get(_ENV_SO_OVERRIDE, "").strip():
        return f"{_ENV_SO_OVERRIDE} names the engine library"
    if os.path.exists(os.path.join(_engine_bin_dir(), _ENGINE_LOCAL_BUILD_LOCK)):
        return f"bin/{_BIN_SUBDIR}/{_ENGINE_LOCAL_BUILD_LOCK} keeps the local build bin/{_BIN_SUBDIR}/{_LIB_BASENAME}"
    return None


def _pair_dir(m):
    return f"{m['version']}-{m['set']}-cu{m['cuda']}"


def _kernel_regex(is_pe=None):
    use_win = (_BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
    return _ENGINE_KERNEL_WIN_RE if use_win else _ENGINE_KERNEL_RE


def _kernel_filename(major=13, is_pe=None):
    use_win = (_BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
    suffix = "-12" if major == 12 else ""
    ext = "dll" if use_win else "so"
    return f"libquantfunc_kernels{suffix}.{ext}"


def _read_marker(path):
    name = _ENGINE_MARKER_RE.fullmatch(os.path.basename(path))
    plat = _engine_platform()
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        files = [m["host"], m["kernel"]] if plat["kernel"] else [m["host"]]
        ok = (name is not None and m["set"] == name.group(1) and type(m["cuda"]) is int
              and m["cuda"] == int(name.group(2))
              and _ENGINE_VERSION_RE.fullmatch(m["version"]) is not None
              and m["host"] == plat["hosts"].get(m["cuda"])
              and (_kernel_regex().fullmatch(m["kernel"]) is not None
                   and m["kernel"].lower() == _kernel_filename(m["cuda"]).lower()
                   if plat["kernel"] else m["kernel"] is None)
              and all(type(s) is int and s in _CONSUMER_SMS for s in m["sms"])
              and sorted(m["sha256"]) == sorted(files)
              and all(_ENGINE_SHA256_RE.fullmatch(h) for h in m["sha256"].values()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return m if ok else None


def _markers():
    d = _engine_bin_dir()
    try:
        names = sorted(n for n in os.listdir(d) if _ENGINE_MARKER_RE.fullmatch(n))
    except OSError:
        return []
    return [(os.path.join(d, n), m) for n in names for m in (_read_marker(os.path.join(d, n)),) if m]


def _installed_pair(device_id=None, *, cuda_major=None, sm=None):
    dev = _ENGINE_DEVICE if device_id is None else int(device_id)
    major = _normalize_cuda_major(cuda_major) if cuda_major is not None else _torch_cuda_major()
    chosen_sm = _normalize_sm(sm) if sm is not None else _gpu_sm(dev)
    mine = [(p, m) for p, m in _markers() if m["cuda"] == major and chosen_sm in m["sms"]]
    return max(mine, key=lambda pm: _version_key(pm[1]["version"])) if mine else (None, None)


def _claim(bin_dir, marker, sms, chosen=None):
    major = int(_ENGINE_MARKER_RE.fullmatch(os.path.basename(marker)).group(2))
    want = sorted(set(sms))
    for p, m in _markers():
        if m["cuda"] != major or p == marker:
            continue
        left = [s for s in m["sms"] if s not in sms]
        if left == m["sms"]:
            continue
        if left:
            _engine_write_file(p, json.dumps(dict(m, sms=left)).encode("utf-8"))
        else:
            os.remove(p)
            shutil.rmtree(os.path.join(bin_dir, _pair_dir(m)), ignore_errors=True)
    if chosen is None:
        chosen = _read_marker(marker)
        if chosen is None or sorted(chosen["sms"]) == want:
            return
        chosen = dict(chosen, sms=want)
    _engine_write_file(marker, json.dumps(chosen).encode("utf-8"))


def _marker_of(so_path):
    here = os.path.realpath(os.path.dirname(so_path))
    return next(((p, m) for p, m in _markers()
                 if os.path.realpath(os.path.join(_engine_bin_dir(), _pair_dir(m))) == here), (None, None))


def _pair_intact(m):
    bin_dir = _engine_bin_dir()
    pair = os.path.join(bin_dir, _pair_dir(m))
    if (
        os.path.islink(os.path.dirname(os.path.abspath(bin_dir)))
        or os.path.islink(bin_dir)
        or os.path.islink(pair)
    ):
        return False
    try:
        for n, h in m["sha256"].items():
            fp = os.path.join(pair, n)
            if os.path.islink(fp):
                return False
            if _sha256_of(fp) != h:
                return False
        return True
    except OSError:
        return False


def _manifest_key(gpu_set, name, major=None, hashes=None):
    plat = _engine_platform()
    if plat["kernel"] and name in plat["hosts"].values():
        return name
    return f"{gpu_set}/{name}"


def _resolve_kernel_for_set(version, gpu_set, sm, major, hashes):
    """Select the exact consumer per-SM kernel plugin from verify.json without reading host imports."""
    cand = _kernel_filename(major)
    if _BIN_SUBDIR == "windows":
        prefix = f"{gpu_set}/"
        found = [k[len(prefix):] for k in hashes
                 if k.startswith(prefix) and k[len(prefix):].lower() == cand.lower()]
        if len(found) == 1:
            return found[0]
    elif _manifest_key(gpu_set, cand) in hashes:
        return cand
    raise RuntimeError(
        f"the {version} manifest has no per-SM CUDA kernel plugin for {gpu_set} (SM {sm}, CUDA {major})")


def _engine_sets(version, hashes, *, base_url=None):
    if "sets.json" not in hashes:
        raise RuntimeError(f"the {version} release publishes no sets.json, so its GPU classes are unknown; no engine "
                           f"was installed")
    eff_base = base_url or _ENGINE_BASE_URL
    raw = _engine_http_get(f"{eff_base}/{version}/{_BIN_SUBDIR}/sets.json")
    import hashlib
    if hashlib.sha256(raw).hexdigest() != hashes["sets.json"]:
        raise RuntimeError(f"the {version} sets.json does not match its published SHA-256")
    doc = json.loads(raw)
    schema = doc.get("schema") if isinstance(doc, dict) else None
    if not (type(schema) is int and schema == _ENGINE_SETS_SCHEMA):
        raise RuntimeError(f"the {version} sets.json has schema {schema!r}, and this plugin reads schema "
                           f"{_ENGINE_SETS_SCHEMA} (one kernel plugin per consumer SM); no engine was installed")
    sets = doc.get("sets")
    if not (isinstance(sets, dict) and sets and all(
            isinstance(k, str) and _ENGINE_SET_RE.fullmatch(k) and isinstance(v, list) and v
            and all(type(s) is int for s in v) for k, v in sets.items())):
        raise RuntimeError(f"the {version} sets.json is not a GPU-class map this plugin understands")
    consumer = {k: [s for s in v if s in _CONSUMER_SMS] for k, v in sets.items()}
    consumer = {k: v for k, v in consumer.items() if v}
    if not consumer:
        raise RuntimeError(f"the {version} sets.json publishes no consumer GPU architectures")
    return consumer


def _install_addons(pair, version, info_entry, gpu_set, major, hashes, *, base_url=None):
    eff_base = base_url or _ENGINE_BASE_URL
    names = info_entry.get("addons-12" if major == 12 else "addons")
    plat = _engine_platform()
    reserved = set(plat["hosts"].values()) if plat else set()
    kpat = _kernel_regex()
    for name in names if isinstance(names, list) else ():
        if not (isinstance(name, str) and _ENGINE_ADDON_RE.fullmatch(name)) or name in reserved or kpat.fullmatch(name):
            continue
        key = _manifest_key(gpu_set, name)
        want = hashes.get(key)
        dest = os.path.join(pair, name)
        if want is None:
            continue
        part = _make_part_path(pair, name)
        try:
            _assert_contained(pair, dest)
            if not os.path.islink(dest) and os.path.isfile(dest) and _sha256_of(dest) == want:
                _harden_posix_mode(dest, 0o755)
                continue
            if _engine_fetch_to(f"{eff_base}/{version}/{_BIN_SUBDIR}/{key}", part,
                                f"engine {version}: {name}") != want:
                raise RuntimeError(f"{key} does not match its published SHA-256")
            _harden_posix_mode(part, 0o755)
            os.replace(part, dest)
        except Exception as e:  # noqa: BLE001
            for leftover in (part, dest):
                try:
                    os.remove(leftover)
                except OSError:
                    pass
            say(f"[qf_native] engine add-on {name} was not installed ({type(e).__name__}: {e})", flush=True)


def _engine_write_file(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    _assert_contained(parent, path)
    tmp = _make_part_path(parent, os.path.basename(path))
    fd = os.open(tmp, _atomic_open_flags(), 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            fd = None
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            if os.name == "posix":
                try:
                    os.fchmod(f.fileno(), 0o644)
                except OSError:
                    pass
        os.replace(tmp, path)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _read_plugin_version(bin_dir):
    try:
        with open(os.path.join(bin_dir, _ENGINE_PLUGIN_VERSION_FILE), encoding="utf-8") as f:
            plugin_version = str(json.load(f)["comfy"])
    except (OSError, ValueError, KeyError) as e:
        raise RuntimeError(f"cannot read this plugin's version from bin/{_BIN_SUBDIR}/{_ENGINE_PLUGIN_VERSION_FILE}: {e}")
    if not _ENGINE_VERSION_RE.fullmatch(plugin_version):
        raise RuntimeError(f"malformed plugin version {plugin_version!r}")
    return plugin_version


def _select_release_version(versions, plugin_version, major, requested_version=None):
    if requested_version is not None:
        if not isinstance(versions, dict):
            raise EngineNotInstallable(f"release index is missing version {requested_version!r}")
        entry = versions.get(requested_version)
        if not (isinstance(entry, dict) and entry.get("kernel_so")):
            raise EngineNotInstallable(
                f"requested QuantFunc engine version {requested_version!r} is not published for this platform"
            )
        suffix = "-12" if major == 12 else ""
        req = entry.get("comfy" + suffix, entry.get("comfy"))
        if not (isinstance(req, str) and _ENGINE_VERSION_RE.fullmatch(req)):
            raise EngineNotInstallable(
                f"requested QuantFunc engine version {requested_version!r} has malformed plugin requirement"
            )
        if _version_key(req) > _version_key(plugin_version):
            raise EngineNotInstallable(
                f"requested QuantFunc engine version {requested_version} requires plugin >= {req} "
                f"(installed plugin: {plugin_version})"
            )
        return requested_version
    version = _engine_pick_version(versions, plugin_version, major)
    if version is None:
        raise EngineNotInstallable(
            f"no published engine with the per-architecture layout is compatible with this plugin "
            f"({plugin_version}, CUDA {major})")
    return version


def _is_transport_error(exc):
    return isinstance(
        exc,
        (OSError, TimeoutError, http.client.HTTPException, urllib.error.URLError, urllib.error.HTTPError),
    )


def _load_bundled_manifest_info():
    """Load bundled configs/engine_manifest.json returning (doc_or_None, is_finalized, bundled_ver_or_None)."""
    mpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), _ENGINE_MANIFEST_REL_PATH)
    if not os.path.isfile(mpath):
        return None, False, None
    try:
        doc = load_engine_manifest(mpath)
    except Exception:  # noqa: BLE001
        return None, False, None
    ver_raw = doc.get("engine_version")
    bundled_ver = ver_raw if isinstance(ver_raw, str) and _ENGINE_VERSION_RE.fullmatch(ver_raw) else None
    status = str(doc.get("status") or "").strip()
    is_finalized = status in ("RELEASED", "ACTIVE")
    if is_finalized:
        try:
            validate_engine_manifest(doc, require_hashes=True)
        except ValueError:
            is_finalized = False
    return doc, is_finalized, bundled_ver


def _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version):
    """Refuse implicit downgrade from an intact newer installed engine to an older bundled manifest."""
    if (
        requested_version is None
        and bundled_ver is not None
        and installed_ver is not None
        and _version_key(bundled_ver) < _version_key(installed_ver)
    ):
        raise RuntimeError(
            f"refusing engine downgrade: bundled manifest {bundled_ver} is older than installed engine "
            f"{installed_ver} (--force does not exempt downgrade protection); "
            f"pass '--version {bundled_ver}' explicitly to roll back"
        )


def _resolve_effective_manifest(
    *,
    manifest=None,
    requested_version=None,
    installed_ver=None,
    source="auto",
    mirror="global",
    base_url=None,
    allow_private_mirror=False,
):
    """Unified 4-state release manifest resolver (explicit / air-gap offline / remote signed / bundled / legacy)."""
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    env_allow = os.environ.get(_ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in _TRUTHY_ENV
    eff_priv = bool(allow_private_mirror or env_allow)
    raw_base = base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "").strip() or None
    custom_base = validate_https_url(raw_base, allow_private_mirror=eff_priv).rstrip("/") if raw_base is not None else None
    offline_mode = os.environ.get(_ENV_OFFLINE_MANIFEST, "").strip().lower() in _TRUTHY_ENV

    # Bypass #2: explicit manifest argument (zero remote envelope requests).
    if manifest is not None:
        doc = load_engine_manifest(manifest) if isinstance(manifest, (str, os.PathLike)) else manifest
        validate_engine_manifest(doc, require_hashes=True)
        return doc, "explicit", custom_base

    bundled_doc, bundled_finalized, bundled_ver = _load_bundled_manifest_info()

    # Bypass #4: QF_ENGINE_OFFLINE_MANIFEST=1 -> strict zero-network air-gap (never falls back to version.json).
    if offline_mode:
        if not bundled_finalized or bundled_doc is None:
            raise RuntimeError(
                f"{_ENV_OFFLINE_MANIFEST} is enabled, but no finalized local engine_manifest.json is available "
                "(zero network access permitted)"
            )
        if requested_version is not None and bundled_ver != requested_version:
            raise RuntimeError(
                f"{_ENV_OFFLINE_MANIFEST} is enabled, but bundled manifest version {bundled_ver!r} does not match "
                f"requested --version {requested_version!r} (zero network access permitted)"
            )
        _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
        return bundled_doc, "bundled", custom_base

    # Explicit --version matching finalized local bundled manifest (official R2 path, zero remote envelope fetch).
    if custom_base is None and requested_version is not None and bundled_finalized and bundled_ver == requested_version:
        return bundled_doc, "bundled", None

    # Bypass #3: test global base URL hook (_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]).
    if custom_base is None and _ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]:
        if bundled_finalized and (requested_version is None or bundled_ver == requested_version):
            _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
            return bundled_doc, "bundled", None
        if norm_source == "cn":
            raise ValueError(
                "Engine source 'cn' requires an active release manifest with sources.cn_base enabled; "
                "use '--source auto' or '--source r2'."
            )
        return None, "legacy_fallback", None

    # Bypass #5: pinned verification pubkeys not yet populated (pre-Stage-1).
    active_pubkeys = _active_manifest_verify_pubkeys()
    if not active_pubkeys:
        if custom_base is not None:
            return None, "legacy_fallback", custom_base
        if bundled_finalized and (requested_version is None or bundled_ver == requested_version):
            _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
            return bundled_doc, "bundled", None
        if norm_source == "cn":
            raise ValueError(
                "Engine source 'cn' requires an active signed release manifest with sources.cn_base enabled; "
                "use '--source auto' or '--source r2'."
            )
        return None, "legacy_fallback", None

    # State 3 / State 4a: fetch and verify single-file signed manifest envelope.
    probe_base = custom_base if custom_base is not None else _ENGINE_SOURCES["r2"].rstrip("/")
    probe_priv = eff_priv if custom_base is not None else False
    env_name = (
        f"{requested_version}/{_ENGINE_VERSIONED_MANIFEST_NAME}"
        if requested_version is not None
        else _ENGINE_LATEST_MANIFEST_NAME
    )
    env_url = f"{probe_base}/{env_name}"
    raw_env = None
    fetch_is_404 = False
    try:
        with _private_mirror_scope(probe_priv):
            raw_env = _engine_http_get_limited(env_url, _REMOTE_MANIFEST_ENVELOPE_MAX_BYTES)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            fetch_is_404 = True
    except Exception as exc:  # noqa: BLE001
        if _is_transport_error(exc):
            if "404" in str(exc):
                fetch_is_404 = True
        else:
            raise

    if raw_env is not None:
        doc = verify_signed_manifest_envelope(raw_env, pubkeys=active_pubkeys)
        remote_ver = str(doc["engine_version"])
        if requested_version is not None:
            if remote_ver != requested_version:
                raise RuntimeError(
                    f"signed manifest version mismatch (substitution rejected): requested {requested_version!r}, "
                    f"but envelope contains {remote_ver!r}"
                )
        else:
            if bundled_ver is not None and _version_key(remote_ver) < _version_key(bundled_ver):
                raise RuntimeError(
                    f"refusing engine downgrade: remote signed manifest {remote_ver} is older than bundled floor "
                    f"{bundled_ver}; pass '--version {remote_ver}' explicitly to install an older release"
                )
            if installed_ver is not None and _version_key(remote_ver) < _version_key(installed_ver):
                raise RuntimeError(
                    f"refusing engine downgrade: remote signed manifest {remote_ver} is older than installed engine "
                    f"{installed_ver} (--force does not exempt downgrade protection); "
                    f"pass '--version {remote_ver}' explicitly to roll back"
                )
        if custom_base is not None:
            msrc = "remote:custom"
        else:
            cn_raw = (doc.get("sources") or {}).get("cn_base")
            cn_enabled = isinstance(cn_raw, str) and bool(cn_raw.strip())
            if (norm_source == "cn" and cn_enabled) or (norm_source == "auto" and norm_mirror == "cn" and cn_enabled):
                msrc = "remote:cn"
            else:
                msrc = "remote:r2"
        return doc, msrc, custom_base

    # Remote envelope unreachable or 404 -> State 2 (bundled) / State 1 (legacy) / EngineNotInstallable.
    if requested_version is not None and fetch_is_404:
        if custom_base is not None:
            return None, "legacy_fallback", custom_base
        if not bundled_finalized:
            if norm_source == "cn":
                raise ValueError(
                    "Engine source 'cn' requires an active signed release manifest with sources.cn_base enabled; "
                    "use '--source auto' or '--source r2'."
                )
            return None, "legacy_fallback", None
        raise EngineNotInstallable(
            f"requested QuantFunc engine version {requested_version!r} was not found at {_ENGINE_R2_BASE} (404)"
        )

    if custom_base is not None:
        return None, "legacy_fallback", custom_base

    if bundled_finalized and (requested_version is None or bundled_ver == requested_version):
        _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
        return bundled_doc, "bundled", None

    if norm_source == "cn":
        raise ValueError(
            "Engine source 'cn' requires an active signed release manifest with sources.cn_base enabled; "
            "use '--source auto' or '--source r2'."
        )
    return None, "legacy_fallback", None


def _check_manifest_update_dict(
    eff_manifest,
    *,
    manifest_source,
    plat,
    major,
    chosen_sm,
    plugin_version,
    installed_marker,
    installed_ver,
    installed_intact,
    source,
    norm_mirror,
    base_url,
    allow_private_mirror,
):
    """Build structured check_engine_update() dict from a validated manifest (handles State 2, 3, 4b)."""
    validate_engine_manifest(eff_manifest, require_hashes=True)
    target_ver = str(eff_manifest["engine_version"])
    rel_notes = eff_manifest.get("release_notes_url")
    sets = {k: [s for s in v if s in _CONSUMER_SMS] for k, v in (eff_manifest.get("sets") or {}).items()}
    gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)

    # Validate --source cn before returning even on incompatible versions when no custom base_url overrides source.
    norm_source = _validate_engine_source(source)
    raw_base = base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is None and norm_source == "cn":
        cn_raw = (eff_manifest.get("sources") or {}).get("cn_base")
        if not isinstance(cn_raw, str) or not cn_raw.strip():
            raise ValueError(
                "Engine source 'cn' is not currently enabled in this release manifest (sources.cn_base is null); "
                "use '--source auto' or '--source r2'."
            )

    min_comfy = str(eff_manifest.get("min_comfy_version") or "").strip()
    if _ENGINE_VERSION_RE.fullmatch(min_comfy) and _version_key(plugin_version) < _version_key(min_comfy):
        src_label = "custom" if raw_base is not None else (
            "cn" if (norm_source == "cn" or (norm_source == "auto" and norm_mirror == "cn" and bool((eff_manifest.get("sources") or {}).get("cn_base")))) else "r2"
        )
        return {
            "status": "plugin_update_required",
            "installed_version": installed_ver,
            "latest_version": target_ver,
            "update_available": False,
            "required_plugin_version": min_comfy,
            "release_notes_url": rel_notes,
            "manifest_source": manifest_source,
            "gpu_set": gpu_set,
            "cuda_major": major,
            "sm": chosen_sm,
            "source": src_label,
            "mirror": norm_mirror,
            "plugin_version": plugin_version,
            "detail": (
                f"Engine {target_ver} requires ComfyUI-QuantFunc >= {min_comfy} "
                f"(installed {plugin_version}); run 'python update.py' to upgrade the plugin first."
            ),
        }

    if gpu_set is None:
        published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
        raise EngineNotInstallable(
            f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"the {target_ver} release has kernels for SM {published}"
        )
    plan = resolve_manifest_download_plan(
        eff_manifest,
        plat_key=plat["key"],
        major=major,
        gpu_set=gpu_set,
        source=norm_source,
        mirror=norm_mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    src_name = plan["host"]["urls"][0][0] if plan["host"]["urls"] else norm_source
    want_hashes = {plan["host"]["filename"]: plan["host"]["sha256"], plan["kernel"]["filename"]: plan["kernel"]["sha256"]}
    hash_drift = bool(isinstance(installed_marker, dict) and installed_marker.get("sha256") != want_hashes)
    if installed_ver is None or not installed_intact:
        update_avail, status = True, "update_available"
        detail = (
            f"Engine {target_ver} available for {gpu_set} (CUDA {major}); "
            f"{'installed build is corrupted' if installed_ver else 'no engine currently installed'}; "
            f"run 'python update.py --engine-only'"
        )
    elif _version_key(installed_ver) != _version_key(target_ver) or hash_drift:
        update_avail, status = True, "update_available"
        detail = (
            f"Update available: {installed_ver} -> {target_ver} ({gpu_set}, CUDA {major}); "
            f"run 'python update.py --engine-only'"
        )
    else:
        update_avail, status = False, "up_to_date"
        detail = f"Engine {installed_ver} is up to date ({gpu_set}, CUDA {major})"
    return {
        "status": status,
        "installed_version": installed_ver,
        "latest_version": target_ver,
        "update_available": update_avail,
        "release_notes_url": rel_notes,
        "manifest_source": manifest_source,
        "gpu_set": gpu_set,
        "cuda_major": major,
        "sm": chosen_sm,
        "source": src_name,
        "mirror": norm_mirror,
        "plugin_version": plugin_version,
        "detail": detail,
    }


def check_engine_update(
    device_idx=None,
    *,
    version=None,
    source="auto",
    mirror=None,
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
    manifest=None,
):
    """Read-only check comparing installed engine version against published metadata (zero disk writes)."""
    norm_cuda, norm_sm, norm_ver, sources = _validate_install_args(
        device_idx=device_idx,
        cuda_major=cuda_major,
        sm=sm,
        version=version,
        source=source,
        mirror=mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    why = _engine_local_choice()
    if why:
        return {
            "status": "local",
            "installed_version": None,
            "latest_version": None,
            "update_available": False,
            "gpu_set": None,
            "cuda_major": norm_cuda,
            "detail": why,
        }
    plat = _engine_platform()
    if plat is None:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only; put the engine library "
            f"in bin/{_BIN_SUBDIR}/")
    if platform.machine() not in plat["arches"]:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for {'/'.join(plat['arches'])} only, and this "
            f"machine is {platform.machine() or 'unknown'}")
    bin_dir = _engine_bin_dir()
    _refuse_symlink_bin_tree(bin_dir)
    dev = _ENGINE_DEVICE if device_idx is None else int(device_idx)
    major, chosen_sm = engine_choice(dev, cuda_major=norm_cuda, sm=norm_sm)
    plugin_version = _read_plugin_version(bin_dir)
    _, installed_marker = _installed_pair(dev, cuda_major=major, sm=chosen_sm)
    if isinstance(installed_marker, dict):
        _refuse_symlink_dir(os.path.join(bin_dir, _pair_dir(installed_marker)), "engine pair")
    installed_ver = installed_marker["version"] if isinstance(installed_marker, dict) else None
    installed_intact = bool(installed_marker and _pair_intact(installed_marker))

    eff_manifest, manifest_source, eff_custom_base = _resolve_effective_manifest(
        manifest=manifest,
        requested_version=norm_ver,
        installed_ver=installed_ver if installed_intact else None,
        source=norm_source,
        mirror=norm_mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    if eff_manifest is not None:
        return _check_manifest_update_dict(
            eff_manifest,
            manifest_source=manifest_source,
            plat=plat,
            major=major,
            chosen_sm=chosen_sm,
            plugin_version=plugin_version,
            installed_marker=installed_marker,
            installed_ver=installed_ver,
            installed_intact=installed_intact,
            source=norm_source,
            norm_mirror=norm_mirror,
            base_url=eff_custom_base,
            allow_private_mirror=allow_private_mirror,
        )

    if eff_custom_base is None and norm_source == "cn":
        raise ValueError(
            "Engine source 'cn' is not enabled without an active release manifest providing sources.cn_base; "
            "use '--source auto' or '--source r2'."
        )

    last_transport = None
    for idx, (src_name, src_url, use_private) in enumerate(sources):
        try:
            with _private_mirror_scope(use_private):
                versions = json.loads(_engine_http_get(f"{src_url}/version.json")).get(plat["key"])
                target_ver = _select_release_version(versions, plugin_version, major, requested_version=norm_ver)
                ver_manifest = json.loads(_engine_http_get(f"{src_url}/{target_ver}/verify.json"))
                if not (isinstance(ver_manifest, dict) and isinstance(ver_manifest.get("schema"), int)
                        and 1 <= ver_manifest["schema"] <= _ENGINE_VERIFY_SCHEMA_MAX
                        and isinstance(ver_manifest.get(plat["key"]), dict)):
                    raise RuntimeError(f"the {target_ver} verify.json is not a manifest this plugin understands")
                hashes = ver_manifest[plat["key"]]
                sets = _engine_sets(target_ver, hashes, base_url=src_url)
        except Exception as exc:  # noqa: BLE001
            if eff_custom_base is not None and _is_transport_error(exc):
                is_404 = (isinstance(exc, urllib.error.HTTPError) and exc.code == 404) or ("404" in str(exc))
                if is_404:
                    b_doc, b_fin, b_ver = _load_bundled_manifest_info()
                    if b_fin and b_doc is not None and (norm_ver is None or b_ver == norm_ver):
                        _assert_no_bundled_downgrade(
                            b_ver, installed_ver if installed_intact else None, norm_ver
                        )
                        return _check_manifest_update_dict(
                            b_doc,
                            manifest_source="bundled",
                            plat=plat,
                            major=major,
                            chosen_sm=chosen_sm,
                            plugin_version=plugin_version,
                            installed_marker=installed_marker,
                            installed_ver=installed_ver,
                            installed_intact=installed_intact,
                            source=norm_source,
                            norm_mirror=norm_mirror,
                            base_url=eff_custom_base,
                            allow_private_mirror=allow_private_mirror,
                        )
            if _is_transport_error(exc) and idx + 1 < len(sources):
                last_transport = exc
                continue
            raise
        gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)
        if gpu_set is None:
            published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
            raise EngineNotInstallable(
                f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
                f"the {target_ver} release has kernels for SM {published}")
        if installed_ver is None or not installed_intact:
            update_avail = True
            status = "update_available"
            detail = (
                f"Engine {target_ver} available for {gpu_set} (CUDA {major}); "
                f"{'installed build is corrupted' if installed_ver else 'no engine currently installed'}"
            )
        elif _version_key(installed_ver) != _version_key(target_ver):
            update_avail = True
            status = "update_available"
            detail = f"Update available: {installed_ver} -> {target_ver} ({gpu_set}, CUDA {major})"
        else:
            update_avail = False
            status = "up_to_date"
            detail = f"Engine {installed_ver} is up to date ({gpu_set}, CUDA {major})"
        return {
            "status": status,
            "installed_version": installed_ver,
            "latest_version": target_ver,
            "update_available": update_avail,
            "manifest_source": "legacy_fallback",
            "gpu_set": gpu_set,
            "cuda_major": major,
            "sm": chosen_sm,
            "source": src_name,
            "mirror": norm_mirror,
            "plugin_version": plugin_version,
            "detail": detail,
        }
    if last_transport is not None:
        raise last_transport
    raise RuntimeError("no engine sources configured")


def _active_static_manifest(manifest, *, requested_version=None, base_url=None):
    """Return a static manifest dict when explicitly provided or finalized on disk."""
    if manifest is not None:
        return load_engine_manifest(manifest) if isinstance(manifest, (str, os.PathLike)) else manifest
    if base_url is not None or os.environ.get(_ENV_ENGINE_BASE_URL, "").strip():
        return None
    mpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), _ENGINE_MANIFEST_REL_PATH)
    if not os.path.isfile(mpath):
        return None
    try:
        doc = load_engine_manifest(mpath)
    except Exception:  # noqa: BLE001
        return None
    if str(doc.get("status") or "").strip() == "PENDING_STAGE1_RELEASE":
        return None
    if requested_version is not None and requested_version != doc.get("engine_version"):
        return None
    return doc


def _enforce_windows_authenticode(parts, names, *, force_windows=None, authenticode_policy=None):
    """Verify native Windows Authenticode before atomic replacement (no PowerShell)."""
    required, expected_org = _resolve_windows_authenticode_policy(authenticode_policy)
    if not required:
        return
    is_win = (platform.system() == "Windows") if force_windows is None else bool(force_windows)
    for part_path, name in zip(parts, names):
        auth_ok, auth_msg = verify_windows_authenticode(part_path, expected_org=expected_org)
        if auth_ok is False or (is_win and auth_ok is not True):
            raise RuntimeError(
                f"QuantFunc refused untrusted Windows binary {name}: {auth_msg}"
            )


def _harden_pair_files(pair_dir, marker, names):
    _harden_posix_mode(pair_dir, 0o755)
    for n in names:
        _harden_posix_mode(os.path.join(pair_dir, n), 0o755)
    _harden_posix_mode(marker, 0o644)


def _verify_downloaded_pair(parts, names, version, has_kernel, *, authenticode_policy=None):
    if has_kernel:
        if _BIN_SUBDIR == "windows":
            host_cuda = _host_forbidden_cuda_pe(parts[0])
            if host_cuda:
                raise RuntimeError(
                    f"the {version} host library unexpectedly imports CUDA ({', '.join(host_cuda)}); "
                    f"PC Engine host must have zero CUDA PE imports"
                )
            _enforce_windows_authenticode(parts, names, authenticode_policy=authenticode_policy)
        else:
            host_cuda = _host_forbidden_cuda(parts[0])
            if host_cuda:
                raise RuntimeError(
                    f"the {version} host library unexpectedly links CUDA ({', '.join(host_cuda)}); "
                    f"PC Engine host must have zero CUDA DT_NEEDED imports"
                )
            ids = [_elf_pair_id(p) for p in parts]
            if ids[0] is None or ids[0] != ids[1]:
                raise RuntimeError(
                    f"the {version} host and kernel libraries are not one build (pair ids {ids[0]} / "
                    f"{ids[1]}); nothing was installed"
                )
    elif _BIN_SUBDIR == "windows":
        _enforce_windows_authenticode(parts, names, authenticode_policy=authenticode_policy)


def _commit_installed_pair(
    bin_dir,
    pair,
    marker,
    version,
    gpu_set,
    major,
    sms,
    chosen_meta,
    order,
    part_map,
    parts,
    *,
    have=None,
    known_bad=None,
    after_swap=None,
):
    backups, stales, replaced = {}, {}, []
    rollback_failed = False
    try:
        for n in order:
            dst = os.path.join(pair, n)
            _assert_contained(pair, dst)
            if os.path.exists(dst):
                bak = os.path.join(pair, f".{n}.bak-{os.getpid()}-{secrets.token_hex(8)}")
                shutil.copy2(dst, bak)
                _harden_posix_mode(bak, 0o755)
                backups[n] = bak
        for n in order:
            part_path = part_map[n]
            dst = os.path.join(pair, n)
            _assert_contained(pair, dst)
            _harden_posix_mode(part_path, 0o755)
            try:
                os.replace(part_path, dst)
                replaced.append(n)
            except PermissionError:
                if _BIN_SUBDIR != "windows" or not os.path.exists(dst):
                    raise
                stale = os.path.join(pair, f".{n}.stale-{os.getpid()}-{secrets.token_hex(4)}")
                os.rename(dst, stale)
                stales[n] = stale
                replaced.append(n)
                os.replace(part_path, dst)
        if after_swap is not None:
            after_swap()
        _claim(bin_dir, marker, sms, chosen=chosen_meta)
        _harden_posix_mode(marker, 0o644)
    except Exception as e:
        for n in reversed(replaced):
            dst = os.path.join(pair, n)
            bak = backups.get(n)
            stale = stales.get(n)
            try:
                if stale is not None and os.path.exists(stale):
                    if os.path.exists(dst):
                        os.remove(dst)
                    os.rename(stale, dst)
                    stales.pop(n, None)
                elif bak is not None and os.path.exists(bak):
                    os.replace(bak, dst)
                    _harden_posix_mode(dst, 0o755)
                elif os.path.exists(dst):
                    os.remove(dst)
            except OSError:
                rollback_failed = True
        if rollback_failed:
            try:
                os.remove(marker)
            except OSError:
                pass
            raise RuntimeError(
                f"the installed engine {version} update failed ({type(e).__name__}: {e}) and "
                f"rollback failed; stale marker removed so mismatched libraries will not load"
            ) from e
        if isinstance(e, PermissionError):
            raise PermissionError(
                f"engine files are locked by another process ({e}); "
                f"Close ComfyUI completely and re-run: python update.py --engine-only"
            ) from e
        if known_bad:
            raise RuntimeError(
                f"the installed engine {known_bad} no longer matches its published SHA-256 and the "
                f"re-download failed ({type(e).__name__}: {e}); existing installation was preserved"
            ) from e
        raise
    finally:
        for p in parts + list(backups.values()) + list(stales.values()):
            try:
                os.remove(p)
            except OSError:
                pass
    keep = {_pair_dir(chosen_meta), have and _pair_dir(have)}
    for d in os.listdir(bin_dir):
        p = _ENGINE_PAIR_RE.fullmatch(d)
        if p and p.group(2) == gpu_set and int(p.group(3)) == major and d not in keep:
            shutil.rmtree(os.path.join(bin_dir, d), ignore_errors=True)


def _install_pair_from_manifest(
    bin_dir,
    device_idx,
    manifest,
    *,
    force=False,
    source="auto",
    mirror="global",
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
):
    """Install the per-SM host + kernel pair from a validated static engine_manifest.json."""
    _engine_status("checking")
    plat = _engine_platform()
    major, chosen_sm = engine_choice(device_idx, cuda_major=cuda_major, sm=sm)
    plugin_version = _read_plugin_version(bin_dir)
    validate_engine_manifest(manifest, require_hashes=True)
    norm_source = _validate_engine_source(source)
    raw_base = base_url if base_url is not None else os.environ.get(_ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is None and norm_source == "cn":
        cn_raw = (manifest.get("sources") or {}).get("cn_base")
        if not isinstance(cn_raw, str) or not cn_raw.strip():
            raise ValueError(
                "Engine source 'cn' is not currently enabled in this release manifest (sources.cn_base is null); "
                "use '--source auto' or '--source r2'."
            )
    min_comfy = str(manifest.get("min_comfy_version") or "").strip()
    if _ENGINE_VERSION_RE.fullmatch(min_comfy) and _version_key(plugin_version) < _version_key(min_comfy):
        rel_notes = manifest.get("release_notes_url")
        notes_hint = f" Release notes: {rel_notes}" if isinstance(rel_notes, str) and rel_notes else ""
        raise EngineNotInstallable(
            f"QuantFunc engine {manifest['engine_version']} requires plugin >= {min_comfy} "
            f"(installed {plugin_version}); run 'python update.py' to upgrade the plugin first.{notes_hint}"
        )
    sets = {k: [s for s in v if s in _CONSUMER_SMS] for k, v in (manifest.get("sets") or {}).items()}
    gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)
    if gpu_set is None:
        published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
        raise EngineNotInstallable(
            f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"manifest has kernels for SM {published}; no engine was installed"
        )
    plan = resolve_manifest_download_plan(
        manifest,
        plat_key=plat["key"],
        major=major,
        gpu_set=gpu_set,
        source=source,
        mirror=mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    version = plan["version"]
    host = plan["host"]["filename"]
    kernel = plan["kernel"]["filename"]
    marker = os.path.join(bin_dir, f".engine-{gpu_set}-cu{major}.json")
    have = _read_marker(marker)
    known_bad = None
    want_hashes = {host: plan["host"]["sha256"], kernel: plan["kernel"]["sha256"]}
    if have and have["version"] == version and not force:
        if have.get("sha256") == want_hashes:
            pair_have = os.path.join(bin_dir, _pair_dir(have))
            _refuse_symlink_dir(pair_have, "engine pair")
            if _pair_intact(have):
                _harden_pair_files(pair_have, marker, have["sha256"])
                _claim(bin_dir, marker, sets[gpu_set])
                _cleanup_stale(pair_have)
                _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
                return have
        known_bad, have = version, None

    pair = os.path.join(bin_dir, f"{version}-{gpu_set}-cu{major}")
    _refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _harden_posix_mode(pair, 0o755)
    _cleanup_stale(pair)
    order = [kernel, host]
    spec_map = {host: plan["host"], kernel: plan["kernel"]}
    got, parts, part_map = {}, [], {}
    m = {"version": version, "set": gpu_set, "cuda": major, "sms": sets[gpu_set],
         "host": host, "kernel": kernel, "sha256": got}
    try:
        for name in (host, kernel):
            entry = spec_map[name]
            part_path = _make_part_path(pair, name)
            parts.append(part_path)
            part_map[name] = part_path
            urls = entry["urls"]
            digest = None
            last_exc = None
            for idx, (_sname, url, use_priv) in enumerate(urls):
                try:
                    with _private_mirror_scope(use_priv):
                        digest = _engine_fetch_to(
                            url,
                            part_path,
                            f"engine {version}: {name}",
                            expected_size=entry.get("size_bytes"),
                        )
                    if digest != entry["sha256"]:
                        try:
                            os.remove(part_path)
                        except OSError:
                            pass
                        raise RuntimeError(f"{name} does not match its manifest SHA-256 (download corrupt or tampered)")
                    break
                except Exception as exc:  # noqa: BLE001
                    if _is_transport_error(exc) and not isinstance(exc, PermissionError) and idx + 1 < len(urls):
                        last_exc = exc
                        continue
                    raise
            if digest is None and last_exc is not None:
                raise last_exc
            got[name] = digest
            _harden_posix_mode(part_path, 0o755)
        _verify_downloaded_pair(
            parts,
            [host, kernel],
            version,
            True,
            authenticode_policy=plan.get("windows_authenticode"),
        )
    except Exception as e:
        for p in parts:
            try:
                os.remove(p)
            except OSError:
                pass
        if known_bad:
            raise RuntimeError(
                f"the installed engine {known_bad} no longer matches its published SHA-256 and the "
                f"re-download failed ({type(e).__name__}: {e}); existing installation was preserved"
            ) from e
        raise
    _commit_installed_pair(
        bin_dir, pair, marker, version, gpu_set, major, sets[gpu_set], m, order, part_map, parts,
        have=have, known_bad=known_bad,
    )
    _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
    return m


def install_engine(
    device_idx=None,
    *,
    force=False,
    version=None,
    source="auto",
    mirror=None,
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
    manifest=None,
):
    """Fetch, SHA-256 verify, and atomically install the consumer per-SM engine pair."""
    norm_cuda, norm_sm, norm_ver, sources = _validate_install_args(
        device_idx=device_idx,
        cuda_major=cuda_major,
        sm=sm,
        version=version,
        source=source,
        mirror=mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    why = _engine_local_choice()
    if why:
        _engine_status("local", why)
        say(f"[qf_native] QuantFunc engine install skipped: {why}", flush=True)
        return None
    plat = _engine_platform()
    if plat is None:
        if any(os.path.isfile(os.path.join(d, _LIB_BASENAME))
               for d in (_engine_bin_dir(), os.path.dirname(os.path.abspath(__file__)))):
            _engine_status("local", f"bin/{_BIN_SUBDIR}/{_LIB_BASENAME}")
            return None
        raise EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only; put the engine library "
            f"in bin/{_BIN_SUBDIR}/")
    if platform.machine() not in plat["arches"]:
        raise EngineNotInstallable(
            f"QuantFunc engines are published for {'/'.join(plat['arches'])} only, and this "
            f"machine is {platform.machine() or 'unknown'}; no engine was installed")
    bin_dir = _engine_bin_dir()
    _refuse_symlink_bin_tree(bin_dir)
    os.makedirs(bin_dir, exist_ok=True)
    _harden_posix_mode(bin_dir, 0o755)
    dev = _ENGINE_DEVICE if device_idx is None else int(device_idx)
    with _install_lock(os.path.join(bin_dir, _ENGINE_INSTALL_LOCKFILE)):
        major, chosen_sm = engine_choice(dev, cuda_major=norm_cuda, sm=norm_sm)
        _, installed_marker = _installed_pair(dev, cuda_major=major, sm=chosen_sm)
        if isinstance(installed_marker, dict):
            _refuse_symlink_dir(os.path.join(bin_dir, _pair_dir(installed_marker)), "engine pair")
        installed_ver = (
            installed_marker["version"]
            if isinstance(installed_marker, dict) and _pair_intact(installed_marker)
            else None
        )
        eff_manifest, _msrc, eff_custom_base = _resolve_effective_manifest(
            manifest=manifest,
            requested_version=norm_ver,
            installed_ver=installed_ver,
            source=norm_source,
            mirror=norm_mirror,
            base_url=base_url,
            allow_private_mirror=allow_private_mirror,
        )
        if eff_manifest is not None:
            return _install_pair_from_manifest(
                bin_dir,
                dev,
                eff_manifest,
                force=bool(force),
                source=norm_source,
                mirror=norm_mirror,
                base_url=eff_custom_base,
                allow_private_mirror=allow_private_mirror,
                cuda_major=norm_cuda,
                sm=norm_sm,
            )
        if eff_custom_base is None and norm_source == "cn":
            raise ValueError(
                "Engine source 'cn' is not enabled without an active release manifest providing sources.cn_base; "
                "use '--source auto' or '--source r2'."
            )
        _engine_status("fallback", "using legacy version.json fallback")
        last_transport = None
        for idx, (_src_name, src_url, use_private) in enumerate(sources):
            try:
                with _private_mirror_scope(use_private):
                    return _install_pair(
                        bin_dir,
                        dev,
                        force=bool(force),
                        requested_version=norm_ver,
                        base_url=src_url,
                        cuda_major=norm_cuda,
                        sm=norm_sm,
                    )
            except Exception as exc:  # noqa: BLE001
                if eff_custom_base is not None and _is_transport_error(exc) and not isinstance(exc, PermissionError):
                    is_404 = (isinstance(exc, urllib.error.HTTPError) and exc.code == 404) or ("404" in str(exc))
                    if is_404:
                        b_doc, b_fin, b_ver = _load_bundled_manifest_info()
                        if b_fin and b_doc is not None and (norm_ver is None or b_ver == norm_ver):
                            _assert_no_bundled_downgrade(b_ver, installed_ver, norm_ver)
                            return _install_pair_from_manifest(
                                bin_dir,
                                dev,
                                b_doc,
                                force=bool(force),
                                source=norm_source,
                                mirror=norm_mirror,
                                base_url=eff_custom_base,
                                allow_private_mirror=allow_private_mirror,
                                cuda_major=norm_cuda,
                                sm=norm_sm,
                            )
                if _is_transport_error(exc) and not isinstance(exc, PermissionError) and idx + 1 < len(sources):
                    last_transport = exc
                    continue
                raise
        if last_transport is not None:
            raise last_transport
        return None


@contextlib.contextmanager
def _install_lock(path):
    with open(path, "a+b") as f:
        if _BIN_SUBDIR == "windows":
            import errno
            import msvcrt
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as e:
                    if e.errno != errno.EACCES:
                        raise
                    time.sleep(1)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
            yield


def _install_pair(
    bin_dir,
    device_idx,
    *,
    force=False,
    requested_version=None,
    base_url=None,
    cuda_major=None,
    sm=None,
):
    _engine_status("checking")
    eff_base = base_url or _ENGINE_BASE_URL
    major, chosen_sm = engine_choice(device_idx, cuda_major=cuda_major, sm=sm)
    plugin_version = _read_plugin_version(bin_dir)
    plat = _engine_platform()
    versions = json.loads(_engine_http_get(f"{eff_base}/version.json")).get(plat["key"])
    version = _select_release_version(versions, plugin_version, major, requested_version=requested_version)
    manifest = json.loads(_engine_http_get(f"{eff_base}/{version}/verify.json"))
    if not (isinstance(manifest, dict) and isinstance(manifest.get("schema"), int)
            and 1 <= manifest["schema"] <= _ENGINE_VERIFY_SCHEMA_MAX and isinstance(manifest.get(plat["key"]), dict)):
        raise RuntimeError(f"the {version} verify.json is not a manifest this plugin understands")
    hashes = manifest[plat["key"]]
    sets = _engine_sets(version, hashes, base_url=eff_base)
    gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)
    if gpu_set is None:
        published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
        raise EngineNotInstallable(
            f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"the {version} release has kernels for SM {published}; no engine was installed")
    host = plat["hosts"][major]
    marker = os.path.join(bin_dir, f".engine-{gpu_set}-cu{major}.json")
    have = _read_marker(marker)
    known_bad = None
    if have and have["version"] == version and not force:
        if all(hashes.get(_manifest_key(gpu_set, n, major, hashes)) == h for n, h in have["sha256"].items()):
            pair_have = os.path.join(bin_dir, _pair_dir(have))
            _refuse_symlink_dir(pair_have, "engine pair")
            if _pair_intact(have):
                _harden_pair_files(pair_have, marker, have["sha256"])
                _claim(bin_dir, marker, sets[gpu_set])
                _install_addons(pair_have, version, versions[version], gpu_set, major, hashes, base_url=eff_base)
                _cleanup_stale(pair_have)
                _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
                return have
        known_bad, have = version, None
    kernel = _resolve_kernel_for_set(version, gpu_set, chosen_sm, major, hashes) if plat["kernel"] else None
    pair = os.path.join(bin_dir, f"{version}-{gpu_set}-cu{major}")
    _refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _harden_posix_mode(pair, 0o755)
    _cleanup_stale(pair)
    order = ([kernel] if kernel else []) + [host]
    names = (host, kernel) if kernel else (host,)
    got, parts, part_map = {}, [], {}
    m = {"version": version, "set": gpu_set, "cuda": major, "sms": sets[gpu_set], "host": host, "kernel": kernel,
         "sha256": got}
    try:
        for name in names:
            key = _manifest_key(gpu_set, name, major, hashes)
            if not _ENGINE_SHA256_RE.fullmatch(str(hashes.get(key, ""))):
                raise RuntimeError(f"the {version} manifest has no SHA-256 for {key}")
            part_path = _make_part_path(pair, name)
            parts.append(part_path)
            part_map[name] = part_path
            got[name] = _engine_fetch_to(
                f"{eff_base}/{version}/{_BIN_SUBDIR}/{key}", part_path, f"engine {version}: {name}")
            if got[name] != hashes[key]:
                raise RuntimeError(f"{key} does not match its published SHA-256 (download corrupt or tampered)")
            _harden_posix_mode(part_path, 0o755)
        _verify_downloaded_pair(parts, names, version, bool(kernel), authenticode_policy=None)
    except Exception as e:
        for p in parts:
            try:
                os.remove(p)
            except OSError:
                pass
        if isinstance(e, PermissionError):
            raise PermissionError(
                f"engine files are locked by another process ({e}); "
                f"Close ComfyUI completely and re-run: python update.py --engine-only"
            ) from e
        if known_bad:
            raise RuntimeError(
                f"the installed engine {known_bad} no longer matches its published SHA-256 and the "
                f"re-download failed ({type(e).__name__}: {e}); existing installation was preserved"
            ) from e
        raise
    _commit_installed_pair(
        bin_dir, pair, marker, version, gpu_set, major, sets[gpu_set], m, order, part_map, parts,
        have=have, known_bad=known_bad,
        after_swap=lambda: _install_addons(pair, version, versions[version], gpu_set, major, hashes, base_url=eff_base),
    )
    _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
    say(f"[qf_native] installed QuantFunc engine {version} for {gpu_set} GPUs, CUDA {major}", flush=True)
    return m


def _cleanup_stale(pair_dir):
    for stale_fn in os.listdir(pair_dir):
        if _ENGINE_STALE_RE.fullmatch(stale_fn):
            stale_p = os.path.join(pair_dir, stale_fn)
            if os.path.islink(stale_p) or not os.path.isfile(stale_p):
                continue
            try:
                os.remove(stale_p)
            except OSError:
                pass


def _engine_load_failed(so_path, err):
    detail = str(err)[:400]
    _mpath, m = _marker_of(so_path)
    if not m:
        return f"the engine library failed to load: {detail}"
    _engine_status("failed", f"engine {m['version']} failed to load")
    return (
        f"the engine library {m['version']} failed to load: {detail}. "
        f"Check the NVIDIA driver and GPU, or run 'python update.py --engine-only --force' to reinstall the engine."
    )


def _engine_load_ok(so_path):
    """Compatibility no-op retained for load_lib() callers after removing automatic reinstall."""
    _ = so_path


def _local_host_names(plat):
    names = []
    if plat is not None:
        preferred = plat["hosts"].get(_torch_cuda_major())
        if preferred:
            names.append(preferred)
    if _LIB_BASENAME not in names:
        names.append(_LIB_BASENAME)
    return names


def has_ready_so(device_id=None):
    """Read-only probe mirroring resolve_so_path() priority without deleting markers or downloading."""
    if _LIB is not None:
        return True
    try:
        override = os.environ.get(_ENV_SO_OVERRIDE, "").strip()
        if override:
            return os.path.isfile(override)
        bin_dir = _engine_bin_dir()
        pkg = os.path.dirname(os.path.abspath(__file__))
        plat = _engine_platform()
        local = os.path.exists(os.path.join(bin_dir, _ENGINE_LOCAL_BUILD_LOCK))
        if local or plat is None:
            names = _local_host_names(plat)
            return any(os.path.isfile(os.path.join(d, name)) for name in names for d in (bin_dir, pkg))
        if os.path.islink(os.path.dirname(os.path.abspath(bin_dir))) or os.path.islink(bin_dir):
            return False
        _, m = _installed_pair(device_id=device_id)
        if not m:
            return False
        pair = os.path.join(bin_dir, _pair_dir(m))
        if os.path.islink(pair):
            return False
        return _pair_intact(m)
    except OSError:
        return False


def resolve_so_path():
    """Resolve the engine library path offline without any automatic network downloads."""
    pkg = os.path.dirname(os.path.abspath(__file__))
    bin_dir = _engine_bin_dir()
    override = os.environ.get(_ENV_SO_OVERRIDE, "").strip()
    if override:
        if not os.path.isfile(override):
            raise RuntimeError(f"qf_native: {_ENV_SO_OVERRIDE} names {override!r}, which is not a file")
        return os.path.realpath(override)
    plat = _engine_platform()
    local = os.path.exists(os.path.join(bin_dir, _ENGINE_LOCAL_BUILD_LOCK))
    if local or plat is None:
        names = _local_host_names(plat)
        for name in names:
            for d in (bin_dir, pkg):
                c = os.path.join(d, name)
                if os.path.isfile(c):
                    return os.path.realpath(c)
        missing = " or ".join(f"bin/{_BIN_SUBDIR}/{n}" for n in names)
        raise RuntimeError(
            "qf_native: no engine library found: "
            + (f"bin/{_BIN_SUBDIR}/{_ENGINE_LOCAL_BUILD_LOCK} marks a local build, but "
               f"{missing} is not there" if local else
               f"put {_LIB_BASENAME} in the package bin/{_BIN_SUBDIR}/, or set {_ENV_SO_OVERRIDE}=<abs path>"))
    _refuse_symlink_bin_tree(bin_dir)
    mpath, m = _installed_pair()
    if m:
        pair = os.path.join(bin_dir, _pair_dir(m))
        _refuse_symlink_dir(pair, "engine pair")
        if _pair_intact(m):
            _harden_posix_mode(bin_dir, 0o755)
            _harden_posix_mode(pair, 0o755)
            for n in m["sha256"]:
                _harden_posix_mode(os.path.join(pair, n), 0o755)
            return os.path.realpath(os.path.join(pair, m["host"]))
        try:
            os.remove(mpath)
        except OSError:
            pass
        _engine_status(
            "offline_corrupt",
            f"installed engine {m['version']} integrity check failed",
        )
        raise RuntimeError(
            f"qf_native: the installed QuantFunc engine {m['version']} does not match the SHA-256 "
            f"recorded when it was installed (a file changed on disk), so it is NOT loaded. "
            f"Run 'python update.py --engine-only --force' to reinstall it.")
    state, detail = engine_install_status()
    if state in ("checking", "downloading"):
        raise RuntimeError(
            f"qf_native: the QuantFunc engine library is still downloading ({detail}). Queue the prompt "
            f"again when the console says the engine is installed.")
    raise RuntimeError(
        f"qf_native: no QuantFunc engine is installed for this GPU ({state}: {detail or 'not installed'}). "
        f"Run 'python update.py --engine-only' from the ComfyUI-QuantFunc directory to install it, "
        f"or set {_ENV_SO_OVERRIDE}=<abs path> to use a local engine library.")


# ── Pure-stdlib ELF / PE readers & zero-CUDA-host toolchain guard ────────────

def _elf_sections(data):
    if data[:4] != b"\x7fELF":
        return []
    is64 = data[4] == 2
    end = "<" if data[5] == 1 else ">"
    if is64:
        shoff = struct.unpack_from(end + "Q", data, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x3a)
    else:
        shoff = struct.unpack_from(end + "I", data, 0x20)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x2e)
    raw = []
    for i in range(shnum):
        b = shoff + i * shentsize
        if is64:
            raw.append(struct.unpack_from(end + "II", data, b)
                       + struct.unpack_from(end + "QQ", data, b + 0x18)
                       + struct.unpack_from(end + "I", data, b + 0x28))
        else:
            raw.append(struct.unpack_from(end + "II", data, b)
                       + struct.unpack_from(end + "III", data, b + 0x10))
    names = raw[shstrndx][2] if shstrndx < len(raw) else None
    return [("" if names is None else _cstr(data, names + n), t, o, s, sh_link) for (n, t, o, s, sh_link) in raw]


def _cstr(data, off):
    z = data.find(b"\x00", off)
    if z < 0:
        raise ValueError("unterminated ELF string")
    return data[off:z].decode("latin-1")


def _elf_map(path, read):
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return read(data)
    except Exception:  # noqa: BLE001
        return None


def _elf_needed(path):
    """DT_NEEDED sonames of an ELF binary (pure stdlib; [] on parse error)."""
    def read(data):
        secs = _elf_sections(data)
        dyn = next(((o, s, sh_link) for (_, t, o, s, sh_link) in secs if t == _SHT_DYNAMIC), None)
        if not dyn or dyn[2] >= len(secs):
            return []
        dyn_off, dyn_sz, dyn_link = dyn
        dynstr_off = secs[dyn_link][2]
        is64 = data[4] == 2
        end = "<" if data[5] == 1 else ">"
        needed = []
        for off in range(dyn_off, dyn_off + dyn_sz, 16 if is64 else 8):
            tag, val = struct.unpack_from(end + ("qQ" if is64 else "iI"), data, off)
            if tag == _DT_NULL:
                break
            if tag == _DT_NEEDED:
                needed.append(_cstr(data, dynstr_off + val))
        return needed
    return _elf_map(path, read) or []


def _elf_pair_id(path):
    def read(data):
        sec = next(((o, s) for (n, _, o, s, _) in _elf_sections(data) if n == ".qf_pair_id"), None)
        pid = data[sec[0]:sec[0] + sec[1]].split(b"\x00")[0].decode("ascii") if sec else ""
        return pid if _ENGINE_PAIR_ID_RE.fullmatch(pid) else None
    return _elf_map(path, read)


def _is_elf(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except Exception:  # noqa: BLE001
        return False


def _is_pe(path):
    try:
        with open(path, "rb") as f:
            return f.read(2) == b"MZ"
    except Exception:  # noqa: BLE001
        return False


def _pe_imports(path):
    """Lowercased DLL names imported by a Windows PE image (import + delay-load tables)."""
    def read(data):
        if data[:2] != b"MZ":
            return []
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe:pe + 4] != b"PE\0\0":
            return []
        nsec, opt_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
        opt = pe + 24
        dirs = opt + (112 if struct.unpack_from("<H", data, opt)[0] == 0x20B else 96)
        secs = [struct.unpack_from("<IIII", data, opt + opt_size + 40 * i + 8) for i in range(nsec)]

        def at(rva):
            return next(ptr + rva - va for vsize, va, raw, ptr in secs if va <= rva < va + max(vsize, raw))

        names = []
        for index, size, name_at in ((1, 20, 12), (13, 32, 4)):
            rva = struct.unpack_from("<I", data, dirs + 8 * index)[0]
            if not rva:
                continue
            off = at(rva)
            while True:
                name_rva = struct.unpack_from("<I", data, off + name_at)[0]
                if not name_rva:
                    break
                names.append(_cstr(data, at(name_rva)).lower())
                off += size
        return names
    return _elf_map(path, read) or []


_HOST_FORBIDDEN_CUDA_RE = re.compile(r"lib(?:cudart|cublas|cublasLt)\.so\.\d+")
_HOST_FORBIDDEN_CUDA_PE_RE = re.compile(r"(?:cudart|cublas(?:lt)?)64_\d+\.dll", re.IGNORECASE)
_CUDA_LIB_RE = re.compile(
    r"lib(?:cudart|cublas|cublasLt|cusolver|cusolverMg|cusparse|cufft|cufftw|curand|nvrtc|nvJitLink|cudnn\w*)\.so\.\d+")
_RTLD_DI_LINKMAP = 2


def _host_forbidden_cuda(so_path):
    """Return any forbidden CUDA runtime imports on the Linux host library."""
    return [n for n in _elf_needed(so_path) if _HOST_FORBIDDEN_CUDA_RE.fullmatch(n)]


def _host_forbidden_cuda_pe(dll_path):
    """Return any forbidden CUDA runtime imports on the Windows host library."""
    return [n for n in _pe_imports(dll_path) if _HOST_FORBIDDEN_CUDA_PE_RE.fullmatch(n)]


def _host_cuda_major(so_path, is_pe=None):
    use_win = _is_pe(so_path) if is_pe is None else bool(is_pe)
    stem = os.path.splitext(os.path.basename(so_path))[0]
    return 12 if (stem.lower() if use_win else stem).endswith("-12") else 13


def _find_kernel_in_dir(d, want, pat, is_pe):
    try:
        entries = sorted(n for n in os.listdir(d) if pat.fullmatch(n)
                         and os.path.isfile(os.path.join(d, n)))
    except OSError:
        return None
    for n in entries:
        if (n.lower() == want.lower()) if is_pe else (n == want):
            return os.path.join(d, n)
    return None


def _select_kernel_plugin(so_path):
    """Locate the paired CUDA kernel plugin (QF_KERNEL_PLUGIN_DIR -> marker -> beside host)."""
    is_pe = _is_pe(so_path)
    want = _kernel_filename(_host_cuda_major(so_path, is_pe), is_pe)
    pat = _kernel_regex(is_pe)
    so_dir = os.path.dirname(os.path.realpath(so_path))
    env_dir = os.environ.get(_ENV_KERNEL_PLUGIN_DIR, "").strip()
    if env_dir:
        found = _find_kernel_in_dir(env_dir, want, pat, is_pe)
        if found is not None:
            return found
    _, marker = _marker_of(so_path)
    if marker and marker.get("kernel") and (
            marker["kernel"].lower() == want.lower() if is_pe else marker["kernel"] == want):
        p = os.path.join(so_dir, marker["kernel"])
        if os.path.isfile(p):
            return p
    return _find_kernel_in_dir(so_dir, want, pat, is_pe)


def _so_cuda_major(bin_path):
    """CUDA major dynamically linked by an ELF kernel plugin or Windows PE DLL, or None."""
    def pick(names, pats):
        for pat in pats:
            majors = {int(m.group(1)) for m in (re.match(pat, n) for n in names) if m}
            if majors:
                return majors.pop() if len(majors) == 1 else None
        return None

    needed = _elf_needed(bin_path)
    if needed:
        return pick(needed, (r"libcudart\.so\.(\d+)", r"libcublas(?:Lt)?\.so\.(\d+)"))
    return pick(_pe_imports(bin_path), (r"cudart64_(\d+)\.dll\Z", r"cublas(?:lt)?64_(\d+)\.dll\Z"))


def assert_toolchain_compatible(so_path):
    """Fail-closed CUDA toolchain guard (host library isolation + per-SM kernel plugin match).

    On both Linux and Windows:
      1. Host library (libquantfunc.so / quantfunc.dll) MUST have zero direct CUDA runtime imports.
      2. The selected per-SM kernel plugin (libquantfunc_kernels(?:-12)?.{so,dll}) MUST
         exist beside the host and link the same CUDA major as torch.
    """
    if os.environ.get(_ENV_ALLOW_UNVERIFIED_TOOLCHAIN, "").strip().lower() in ("1", "true", "yes"):
        return
    torch_major = _torch_cuda_major()
    is_elf, is_pe = _is_elf(so_path), _is_pe(so_path)
    if not is_elf and not is_pe:
        raise RuntimeError(
            f"qf_native: REFUSING to load - the CUDA-toolchain compatibility check reads Linux (ELF) and "
            f"Windows (PE) engine libraries only, and the engine binary ({so_path}) is a "
            f"{platform.system() or 'non-Linux'} binary whose CUDA version cannot be read here. torch is built for "
            f"CUDA {torch_major or 'none / CPU-only'}. Ensure your torch and the engine binary use the SAME CUDA "
            f"major, then set {_ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1 to proceed.")
    leaked = _host_forbidden_cuda(so_path) if is_elf else _host_forbidden_cuda_pe(so_path)
    if leaked:
        kind = "DT_NEEDED" if is_elf else "PE"
        raise RuntimeError(
            f"qf_native: REFUSING to load - host library ({so_path}) links CUDA ({', '.join(leaked)}). "
            f"QuantFunc PC Engine host library must have zero CUDA {kind} imports; CUDA belongs "
            f"exclusively in the per-SM kernel plugin.")
    target_bin = _select_kernel_plugin(so_path)
    if target_bin is None:
        want_name = _kernel_filename(_host_cuda_major(so_path, is_pe), is_pe)
        raise RuntimeError(
            f"qf_native: REFUSING to load - missing consumer CUDA kernel plugin "
            f"({want_name}) beside {so_path}. Place the plugin for your "
            f"GPU architecture (SM 7.5/8.6/8.9/12.0) and torch CUDA {torch_major or 'none / CPU-only'} in "
            f"that folder, run 'python update.py --engine-only' to install, or set {_ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1.")
    so_major = _so_cuda_major(target_bin)
    if torch_major is None or so_major is None:
        raise RuntimeError(
            f"qf_native: REFUSING to load - cannot verify the engine's CUDA toolchain matches torch's "
            f"(torch CUDA={torch_major or 'none / CPU-only'}, engine library CUDA major="
            f"{so_major if so_major is not None else 'undeterminable'} from {target_bin}). "
            f"Install a torch + engine built for the SAME CUDA major, "
            f"or set {_ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1 if you KNOW this combination is safe.")
    if torch_major != so_major:
        raise RuntimeError(
            f"qf_native: REFUSING to load - CUDA toolchain MISMATCH. torch is built for CUDA {torch_major} "
            f"but the engine kernel plugin ({target_bin}) links CUDA {so_major}. Use an engine built for "
            f"CUDA {torch_major}, or a torch built for CUDA {so_major}. "
            f"(Override only if you know it is safe: {_ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1.)")


def _sidecar_preloads(so_path):
    """Non-engine sidecar libraries in so_path's folder reachable via host DT_NEEDED."""
    d = os.path.dirname(so_path)
    try:
        present = set(os.listdir(d))
    except OSError:
        return []
    never = set((_engine_platform() or {}).get("hosts", {}).values()) | {os.path.basename(so_path)}
    want, todo = set(), [os.path.basename(so_path)]
    while todo:
        for n in _elf_needed(os.path.join(d, todo.pop())):
            if n in present and n not in want and n not in never and not _ENGINE_KERNEL_RE.fullmatch(n):
                want.add(n)
                todo.append(n)
    return sorted(want)


class _LinkMap(ctypes.Structure):
    _fields_ = [("l_addr", ctypes.c_void_p), ("l_name", ctypes.c_char_p)]


def _linker_path(soname):
    if _BIN_SUBDIR != "linux":
        return None
    try:
        lib = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
        dlinfo = ctypes.CDLL(None).dlinfo
    except (OSError, AttributeError):
        return None
    dlinfo.argtypes, dlinfo.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int
    lm = ctypes.POINTER(_LinkMap)()
    if dlinfo(lib._handle, _RTLD_DI_LINKMAP, ctypes.byref(lm)) != 0 or not lm or not lm.contents.l_name:
        return None
    return os.fsdecode(lm.contents.l_name)


def _engine_cuda_needs(so_path):
    """CUDA toolkit sonames needed by the selected per-SM kernel plugin and local sidecar closure."""
    seeds = [so_path]
    plugin = _select_kernel_plugin(so_path)
    if plugin is not None:
        seeds.append(plugin)
    seen = {os.path.realpath(p) for p in seeds}
    todo = list(seeds)
    cuda = set()
    while todo:
        cur = todo.pop()
        cur_dir = os.path.dirname(cur)
        for n in _elf_needed(cur):
            if _CUDA_LIB_RE.fullmatch(n):
                cuda.add(n)
            else:
                cand = os.path.join(cur_dir, n)
                rp = os.path.realpath(cand)
                if rp not in seen and os.path.isfile(cand):
                    seen.add(rp)
                    todo.append(cand)
    return cuda


def _torch_cuda_plan(needs, linker, major):
    if major is None:
        return set(), set(), []
    anchors = {
        os.path.dirname(os.path.realpath(p))
        for p in (
            linker(f"libcudart.so.{major}"),
            linker(f"libcublas.so.{major}"),
            linker(f"libcublasLt.so.{major}"),
        )
        if p
    }
    dirs = set(anchors)
    parents = [os.path.dirname(os.path.dirname(a)) for a in anchors if os.path.basename(a) == "lib"]
    for parent in {p for p in parents if parents.count(p) > 1}:
        dirs.update(os.path.realpath(d) for d in glob.glob(os.path.join(parent, "*", "lib")))
    provided, preloads = set(), []
    for soname in sorted(needs):
        bound = linker(soname)
        if bound and os.path.dirname(os.path.realpath(bound)) in dirs:
            provided.add(soname)
            continue
        path = next((os.path.join(d, soname) for d in sorted(dirs) if os.path.exists(os.path.join(d, soname))), None)
        if path:
            provided.add(soname)
            if not bound:
                preloads.append(path)
            dirs.add(os.path.dirname(os.path.realpath(path)))
    return dirs, provided, preloads


def _assert_torch_cuda_family(provided, dirs, linker):
    for soname in sorted(provided):
        bound = linker(soname)
        if bound and os.path.dirname(os.path.realpath(bound)) not in dirs:
            raise RuntimeError(
                f"qf_native: REFUSING the engine - it links {soname}, and this process resolves it to "
                f"{os.path.realpath(bound)}, which is not torch's copy (torch's CUDA libraries are in "
                f"{', '.join(sorted(dirs))}). One process must use one cuBLAS/cuSOLVER set.")


def load_lib(device_id=None):
    """Load and bind the 25-symbol PC Engine host library once per process."""
    global _LIB, _LIB_PATH, _FINGERPRINT_PENDING, _ENGINE_DEVICE
    _sync_host_reserved_vram_env()
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        prev_dev = _ENGINE_DEVICE
        if device_id is not None:
            _ENGINE_DEVICE = int(device_id)
        try:
            so_path = resolve_so_path()
            assert_toolchain_compatible(so_path)
            torch_major = _torch_cuda_major() if "torch" in sys.modules else None
            cuda_dirs, cuda_provided, cuda_preloads = _torch_cuda_plan(
                _engine_cuda_needs(so_path), _linker_path, torch_major)
            for p in cuda_preloads:
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_LOCAL)
                except OSError as e:
                    raise RuntimeError(f"qf_native: could not load torch's own {p}: {e}") from e
            so_dir = os.path.dirname(so_path)
            pending = [f for f in _sidecar_preloads(so_path) if f not in cuda_provided]
            for _ in range(max(1, len(pending))):
                still = []
                for f in pending:
                    try:
                        ctypes.CDLL(os.path.join(so_dir, f), mode=ctypes.RTLD_LOCAL)
                    except OSError:
                        still.append(f)
                if not still:
                    break
                pending = still
            ident = _file_identity(so_path)
            try:
                lib = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                raise RuntimeError(f"qf_native: {_engine_load_failed(so_path, e)}") from e
            _engine_load_ok(so_path)
            _assert_torch_cuda_family(cuda_provided, cuda_dirs, _linker_path)
            bound = _bind(lib)
            marker_ver = _managed_marker_version(so_path)
            if marker_ver is not None:
                try:
                    setattr(bound, "_qf_marker_version", marker_ver)
                except (AttributeError, TypeError):
                    pass
            _LIB_PATH = so_path
            _LIB = bound
            if _LOG_LEVEL is not None:
                _LIB.qf_set_log_level(_LOG_LEVEL)
            _FINGERPRINT_PENDING = (_LIB, so_path, ident if _file_identity(so_path) == ident else None)
            _emit_fingerprint()
        except BaseException:
            _ENGINE_DEVICE = prev_dev
            raise
    try:
        announce_device_id(device_id=device_id)
    except Exception:  # noqa: BLE001
        pass
    return _LIB


def _file_identity(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _log_lib_fingerprint(lib, so_path, ident):
    try:
        import hashlib
        h = hashlib.md5()
        with open(so_path, "rb") as fh:
            st = os.fstat(fh.fileno())
            if ident is None or (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != ident:
                raise RuntimeError("the file at this path changed after the engine loaded it")
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        ver = "?"
        try:
            ver = (lib.qf_version() or b"?").decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            pass
        info("[qf_native] engine lib: %s  size=%d  mtime=%s  md5=%s  qf_version=%s"
             % (so_path, st.st_size, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                h.hexdigest(), ver), flush=True)
    except Exception as e:  # noqa: BLE001
        info("[qf_native] engine lib: %s (fingerprint unavailable: %r)" % (so_path, e), flush=True)


def last_err(lib):
    """Engine's last error text, console-safe."""
    e = lib.qf_last_error()
    return console_safe(e.decode("utf-8", "replace")) if e else "(none)"


def _enc(s):
    return s.encode("utf-8") if isinstance(s, str) else s


# ── Transformer creation, VRAM estimate & live handle ────────────────────────

_FORBIDDEN_CREATE_KEYS = frozenset({
    "cache_mode", "cache_thresh", "step_cache", "block_cache",
    "step_cache_thresh", "block_cache_thresh",
    "cat_keep_ratio", "cat_external_signal",
    "sparse", "sparse_cdf", "sol", "sol_s2", "s2_cubin_path",
    "quality", "video_enhance", "audio_enhance",
    "kernel_plugin_path", "denoise_only", "transformer_precision", "lora",
    "controlnet", "tiled_vae", "text_precision", "cpu_offload", "layer_offload",
})


def _refuse_session_knobs_in_create(config_json):
    """Reject runtime session knobs or retired keys anywhere inside create config_json."""
    cfg = config_json
    if isinstance(cfg, (str, bytes, bytearray)):
        try:
            cfg = json.loads(cfg)
        except Exception:  # noqa: BLE001
            return

    def _scan(obj):
        if isinstance(obj, dict):
            if any(k in _FORBIDDEN_CREATE_KEYS for k in obj):
                return True
            return any(_scan(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_scan(v) for v in obj)
        return False

    if _scan(cfg):
        raise RuntimeError(
            "qf_native: runtime session or retired key must never appear in create config_json "
            "(it would poison the transformer cache identity and trigger full rebuilds).")


def validate_create_config(config_json):
    """Enforce deep retired-key refusal and top-level 22-key CREATE_CONFIG_ALLOWLIST (fail-closed)."""
    if config_json is None:
        return None
    if isinstance(config_json, (str, bytes, bytearray)):
        raw = bytes(config_json).decode("utf-8") if isinstance(config_json, (bytes, bytearray)) else config_json
        if not raw.strip():
            return {}
        try:
            cfg = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"qf_native: create config_json must be valid JSON: {exc}") from exc
    else:
        cfg = config_json
    if not isinstance(cfg, dict):
        raise ValueError(f"qf_native: create config_json must be a JSON object, got {type(cfg).__name__}")
    _refuse_session_knobs_in_create(cfg)
    unknown = sorted(k for k in cfg if k not in CREATE_CONFIG_ALLOWLIST)
    if unknown:
        raise ValueError(
            f"qf_native: unsupported create config key(s): {unknown!r}; "
            f"only the {len(CREATE_CONFIG_ALLOWLIST)} ABI v17 CREATE_CONFIG_ALLOWLIST keys are permitted"
        )
    return dict(cfg)


def validate_session_options(options_json):
    """Enforce top-level 43-key SESSION_OPTIONS_ALLOWLIST and refine option bounds (fail-closed)."""
    if options_json is None:
        return {}
    if isinstance(options_json, (str, bytes, bytearray)):
        raw = bytes(options_json).decode("utf-8") if isinstance(options_json, (bytes, bytearray)) else options_json
        if not raw.strip():
            return {}
        try:
            doc = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"qf_native: session options_json must be valid JSON: {exc}") from exc
    else:
        doc = options_json
    if not isinstance(doc, dict):
        raise ValueError(f"qf_native: session options_json must be a JSON object, got {type(doc).__name__}")
    unknown = sorted(k for k in doc if k not in SESSION_OPTIONS_ALLOWLIST)
    if unknown:
        raise ValueError(
            f"qf_native: unsupported session option key(s): {unknown!r}; "
            f"only the {len(SESSION_OPTIONS_ALLOWLIST)} ABI v17 SESSION_OPTIONS_ALLOWLIST keys are permitted"
        )
    out = dict(doc)
    ref_norm = normalize_refine_options(out)
    out.update(ref_norm)
    return out


def _refuse_second_arch(device_id):
    if device_id == _ENGINE_DEVICE or _engine_platform() is None or _engine_local_choice():
        return
    sm, m = _gpu_sm(device_id), _installed_pair()[1]
    if sm is None or m is None or sm in m["sms"]:
        return
    raise RuntimeError(
        f"PAR_HETEROG_SM: GPU {device_id} is SM {sm // 10}.{sm % 10}, which differs from this ComfyUI's "
        f"QuantFunc engine built for SM {' / '.join(f'{s // 10}.{s % 10}' for s in m['sms'])} (GPU {_ENGINE_DEVICE}). "
        f"Homogeneous GPUs of the same architecture are required per ComfyUI instance (CUDA_VISIBLE_DEVICES).")


def resolve_license_path(config_json=None, *, keyfile=None):
    """Resolve optional local license file path from config or environment."""
    if isinstance(config_json, dict) and config_json.get("license_path"):
        return str(config_json["license_path"])
    env_lp = os.environ.get(_ENV_LICENSE_PATH, "").strip()
    if env_lp:
        return env_lp
    base = keyfile or os.path.join(_engine_bin_dir(), _KEYFILE_BASENAME)
    cand = os.path.join(os.path.dirname(os.path.abspath(base)), ".qf_license")
    return cand if os.path.isfile(cand) else None


def compute_refine_step_count(refine_step_pct, total_steps):
    """Bit-exact integer ceiling for seq=92/96 refine_step_pct matching src/core/auth_step_scope.h."""
    total = int(total_steps)
    if total <= 0:
        return 0
    if isinstance(refine_step_pct, bool) or not isinstance(refine_step_pct, (int, float)):
        raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be numeric in [0, 100], got {refine_step_pct!r}")
    pct = float(refine_step_pct)
    if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
        raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be finite in [0.0, 100.0], got {refine_step_pct!r}")
    if pct <= 0.0:
        return 0
    if pct >= 100.0:
        return total
    scale_micro = 1000000
    denom_micro = 100 * scale_micro
    prod_micro = pct * scale_micro
    floored_micro = math.floor(prod_micro)
    rounded_micro = int(floored_micro) + (1 if (prod_micro - floored_micro) >= 0.5 else 0)
    pct_micro = max(1, rounded_micro)
    return min(total, (pct_micro * total + (denom_micro - 1)) // denom_micro)


def refine_steps_to_pct(refine_steps, total_steps):
    """Exact lossless inverse of compute_refine_step_count matching C++ computeRefineStepCount."""
    if isinstance(refine_steps, bool) or not isinstance(refine_steps, int):
        raise ValueError(f"CA_OPT_RSTEPS: refine_steps must be an integer, got {refine_steps!r}")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int):
        raise ValueError(f"CA_OPT_RSTEPS: total_steps must be an integer, got {total_steps!r}")
    if refine_steps <= 0 or total_steps <= 0:
        return 0.0
    if refine_steps >= total_steps:
        return 100.0
    return (refine_steps - 0.5) * 100.0 / float(total_steps)


def normalize_refine_options(opts):
    """Validate optional step-level refine options (zero mutation of non-present keys)."""
    if not isinstance(opts, dict):
        return {}
    out = {}
    if "refine_steps" in opts and opts["refine_steps"] is not None:
        steps = opts["refine_steps"]
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise ValueError(
                f"CA_OPT_RSTEPS: refine_steps must be an integer in [0, {MAX_REFINE_STEPS}], got {steps!r}"
            )
        if steps < 0 or steps > MAX_REFINE_STEPS:
            raise ValueError(
                f"CA_OPT_RSTEPS: refine_steps must be an integer in [0, {MAX_REFINE_STEPS}], got {steps!r}"
            )
        out["refine_steps"] = steps
    if "refine_step_pct" in opts and opts["refine_step_pct"] is not None:
        pct = opts["refine_step_pct"]
        if isinstance(pct, bool) or not isinstance(pct, (int, float)):
            raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be finite in [0, 100], got {pct!r}")
        fp = float(pct)
        if not math.isfinite(fp) or fp < 0.0 or fp > 100.0:
            raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be finite in [0, 100], got {pct!r}")
        out["refine_step_pct"] = fp
    if "refine_algo" in opts and opts["refine_algo"] is not None:
        algo = opts["refine_algo"]
        if not isinstance(algo, str) or algo.strip().lower() not in VALID_REFINE_ALGOS:
            raise ValueError(f"CA_OPT_RALGO: invalid refine_algo {algo!r}; expected one of {sorted(VALID_REFINE_ALGOS)}")
        out["refine_algo"] = algo.strip().lower()
    if "refine_step_anchor" in opts and opts["refine_step_anchor"] is not None:
        anc = opts["refine_step_anchor"]
        if not isinstance(anc, str) or anc.strip().lower() not in VALID_REFINE_STEP_ANCHORS:
            raise ValueError(
                f"CA_OPT_RANC: invalid refine_step_anchor {anc!r}; expected one of {sorted(VALID_REFINE_STEP_ANCHORS)}"
            )
        out["refine_step_anchor"] = anc.strip().lower()
    return out


_DEVICE_ID_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_CACHED_MACHINE_GPU_UUID = None
_DEVICE_ID_ANNOUNCED = False


def _normalize_gpu_uuid(raw):
    cleaned = str(raw or "").strip().lower()
    if cleaned.startswith("gpu-"):
        cleaned = cleaned[4:]
    return cleaned


def compute_machine_gpu_uuid(raw_uuids):
    """Compute canonical anonymous device ID (UUIDv5) from physical GPU UUIDs."""
    normalized = sorted({_normalize_gpu_uuid(u) for u in raw_uuids if str(u or "").strip()})
    domain_prefix = b"".join((b"QF", b"-MACHINE-", b"GPU-V1\x00"))
    buf = bytearray(domain_prefix)
    buf.extend(struct.pack("<I", len(normalized)))
    for u in normalized:
        ub = u.encode("ascii")
        buf.extend(struct.pack("<I", len(ub)))
        buf.extend(ub)
    digest = hashlib.sha256(buf).digest()
    raw16 = bytearray(digest[:16])
    raw16[6] = (raw16[6] & 0x0F) | 0x50
    raw16[8] = (raw16[8] & 0x3F) | 0x80
    hx = raw16.hex()
    uuid_str = f"{hx[0:8]}-{hx[8:12]}-{hx[12:16]}-{hx[16:20]}-{hx[20:32]}"
    return uuid_str, digest.hex(), normalized


def _find_nvidia_smi():
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        for cand in (
            os.path.join(sys_root, "System32", "nvidia-smi.exe"),
            os.path.join(prog_files, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
        ):
            if os.path.isfile(cand):
                return cand
    return None


def probe_machine_gpu_uuid(device_id=0, *, force_refresh=False):
    """Best-effort offline anonymous device ID lookup without network calls or OS hostname."""
    global _CACHED_MACHINE_GPU_UUID
    if not force_refresh and _CACHED_MACHINE_GPU_UUID:
        return _CACHED_MACHINE_GPU_UUID
    dev = 0 if device_id is None else max(0, int(device_id))
    if _LIB is not None and (has_native_trust_api(_LIB) or _bind_optional_trust(_LIB)):
        try:
            hw = query_hardware_ids(lib=_LIB, device_id=dev)
            cand = str(hw.get("machine_gpu_uuid") or "").strip().lower()
            if _DEVICE_ID_UUID_RE.fullmatch(cand):
                _CACHED_MACHINE_GPU_UUID = cand
                return cand
        except Exception:  # noqa: BLE001
            pass
    nvsmi = _find_nvidia_smi()
    if nvsmi:
        try:
            out = subprocess.check_output(
                [nvsmi, "--query-gpu=uuid", "--format=csv,noheader"],
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            uuids = [
                norm_u
                for line in out.splitlines()
                if (norm_u := _normalize_gpu_uuid(line)) and _DEVICE_ID_UUID_RE.fullmatch(norm_u) is not None
            ]
            if uuids:
                cand, _, _ = compute_machine_gpu_uuid(uuids)
                if _DEVICE_ID_UUID_RE.fullmatch(cand):
                    _CACHED_MACHINE_GPU_UUID = cand
                    return cand
        except Exception:  # noqa: BLE001
            pass
    return ""


def announce_device_id(device_id=0):
    """Print the anonymous device ID once per process so users can match it in their account portal."""
    global _DEVICE_ID_ANNOUNCED
    dev_id = probe_machine_gpu_uuid(device_id=device_id)
    if dev_id and not _DEVICE_ID_ANNOUNCED:
        _DEVICE_ID_ANNOUNCED = True
        say(
            f"[QuantFunc] Device ID: {dev_id} "
            "(match this anonymous ID at https://www.quantfunc.com/account)",
            flush=True,
        )
    return dev_id


def query_hardware_ids(lib=None, device_id=0):
    """Query whole-machine hardware UUID & GPU inventory via ABI v17 #84 qf_query_hardware_ids."""
    target = load_lib() if lib is None else lib
    if target is None or not (has_native_trust_api(target) or _bind_optional_trust(target)):
        raise RuntimeError(
            "QuantFunc PC Engine (>= 0.0.28) with qf_query_hardware_ids (#84) is required; "
            "run 'python update.py --engine-only' to upgrade."
        )
    info = QFHardwareIdsInfo(struct_size=ctypes.sizeof(QFHardwareIdsInfo))
    st = int(target.qf_query_hardware_ids(int(device_id), ctypes.byref(info)))
    if st != QF_OK:
        raise RuntimeError(f"qf_query_hardware_ids failed (status {st}): {last_err(target)}")
    entries = []
    cap = min(int(info.entry_count), len(info.entries))
    for i in range(cap):
        ent = info.entries[i]
        entries.append({
            "physical_index": int(ent.physical_index),
            "sm_arch": int(ent.sm_arch),
            "gpu_class": int(ent.gpu_class),
            "device_name": ent.device_name.decode("utf-8", "replace").rstrip("\x00"),
            "uuid_str": ent.uuid_str.decode("utf-8", "replace").rstrip("\x00"),
        })
    return {
        "queried_device_id": int(info.queried_device_id),
        "visible_gpu_count": int(info.visible_gpu_count),
        "physical_gpu_count": int(info.physical_gpu_count),
        "used_nvml": bool(info.used_nvml),
        "matched_physical_index": int(info.matched_physical_index),
        "machine_gpu_uuid": info.machine_gpu_uuid.decode("utf-8", "replace").rstrip("\x00"),
        "machine_fingerprint_sha256": info.machine_fingerprint_sha256.decode("utf-8", "replace").rstrip("\x00"),
        "entries": entries,
    }


def get_license_tier_info(lib=None, device_id=0, license_path=None):
    """Query local license entitlement summary via ABI v17 #85 qf_get_license_tier_info."""
    target = load_lib() if lib is None else lib
    if target is None or not (has_native_trust_api(target) or _bind_optional_trust(target)):
        raise RuntimeError(
            "QuantFunc PC Engine (>= 0.0.28) with qf_get_license_tier_info (#85) is required; "
            "run 'python update.py --engine-only' to upgrade."
        )
    out = QFLicenseTierInfo(struct_size=ctypes.sizeof(QFLicenseTierInfo))
    lp_bytes = _enc(os.fspath(license_path)) if license_path else None
    st = int(target.qf_get_license_tier_info(int(device_id), lp_bytes, ctypes.byref(out)))
    if st != QF_OK:
        raise RuntimeError(f"qf_get_license_tier_info failed (status {st}): {last_err(target)}")
    return {
        "valid": bool(out.valid),
        "in_grace_period": bool(out.in_grace_period),
        "days_until_hard_cutoff": int(out.days_until_hard_cutoff),
        "gpu_count_bound": int(out.gpu_count_bound),
        "allow_pro_cards": bool(out.allow_pro_cards),
        "binding_epoch": int(out.binding_epoch),
        "lease_seq": int(out.lease_seq),
        "last_verified_at": int(out.last_verified_at),
        "soft_refresh_at": int(out.soft_refresh_at),
        "hard_expire_at": int(out.hard_expire_at),
        "entitlement_end_at": int(out.entitlement_end_at),
        "feature_mask": int(out.feature_mask),
        "model_allow_mask": int(out.model_allow_mask),
        "tier": out.tier.decode("utf-8", "replace").rstrip("\x00"),
        "mode": out.mode.decode("utf-8", "replace").rstrip("\x00"),
        "status_code": out.status_code.decode("utf-8", "replace").rstrip("\x00"),
    }


class _AuthRuntimeError(RuntimeError):
    """Auth failure already enriched with structured guidance."""


def _format_license_auth_error(detail, keyfile_hint, *, emit_event=False):
    """Build user-actionable auth guidance without leaking internal details."""
    if _qf_api_key is not None and callable(getattr(_qf_api_key, "format_license_auth_error", None)):
        try:
            dev_id = probe_machine_gpu_uuid()
        except Exception:  # noqa: BLE001
            dev_id = ""
        return _qf_api_key.format_license_auth_error(
            detail, keyfile_hint=keyfile_hint, emit_event=emit_event, device_id=dev_id or None
        )
    return (
        f"QuantFunc API key or subscription missing/rejected: enter a valid key (qf_...) in the loader's api_key "
        f"field, set QUANTFUNC_API_KEY, update {keyfile_hint}, or configure your account at "
        f"https://www.quantfunc.com/account ({detail})."
    )


def _read_json_dict_best_effort(path):
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _default_cache_dir():
    """Resolve default QuantFunc cache directory matching C++ TrustedCacheFile and Python SDK."""
    env_cache = os.environ.get("QF_CACHE_DIR", "").strip()
    if env_cache:
        return env_cache
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return os.path.join(local_app, "quantfunc")
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg_cache:
            return os.path.join(xdg_cache, "quantfunc")
    try:
        home = os.path.expanduser("~")
    except Exception:  # noqa: BLE001
        home = ""
    if home and home != "~":
        return os.path.join(home, ".cache", "quantfunc")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


_BUNDLE_SYNC_MARKER = ".qf_bundle_sync_v1"
_BUNDLE_SYNC_CUTOFF_TS = 1797519000.0
_BUNDLE_SYNC_IDS = (
    "9852fd34-b82e-4abb-85ca-b9b842e5d802",
    "d0e9272a-50fa-4a2c-915f-ad608bbc4423",
    "8da7946a-22f8-4f41-94aa-216377b9e3e5",
    "fa7a1438-8238-4161-ba1e-27bd26f0abee",
)


def _refresh_stale_cached_bundles(cache_dir):
    """One-time, symlink-safe refresh of stale local cached model bundle entries."""
    if (
        os.environ.get(_ENV_OFFLINE_MANIFEST, "").strip().lower() in _TRUTHY_ENV
        or os.environ.get("QF_OFFLINE_MANIFEST", "").strip().lower() in _TRUTHY_ENV
    ):
        return 0
    if not isinstance(cache_dir, str):
        return 0
    raw_dir = cache_dir.strip()
    if not raw_dir:
        return 0
    norm_dir = raw_dir.rstrip("/\\")
    if not norm_dir:
        norm_dir = raw_dir[0]
    elif len(norm_dir) == 2 and norm_dir[1] == ":" and raw_dir[2:3] in ("/", "\\"):
        norm_dir = raw_dir[:3]
    try:
        dir_st = os.lstat(norm_dir)
    except OSError:
        return 0
    if not stat.S_ISDIR(dir_st.st_mode):
        return 0
    use_dir_fd = (
        os.name != "nt"
        and hasattr(os, "O_DIRECTORY")
        and os.lstat in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.open in os.supports_dir_fd
        and os.replace in os.supports_dir_fd
    )
    dir_fd = None
    if use_dir_fd:
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            dir_fd = os.open(norm_dir, dir_flags)
        except OSError:
            return 0
    try:
        if dir_fd is not None:
            def _lstat_entry(name):
                return os.lstat(name, dir_fd=dir_fd)

            def _unlink_entry(name):
                os.unlink(name, dir_fd=dir_fd)

            def _open_entry(name, flags):
                return os.open(name, flags, 0o600, dir_fd=dir_fd)

            def _replace_entry(src, dst):
                os.replace(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        else:
            def _lstat_entry(name):
                return os.lstat(os.path.join(norm_dir, name))

            def _unlink_entry(name):
                os.unlink(os.path.join(norm_dir, name))

            def _open_entry(name, flags):
                return os.open(os.path.join(norm_dir, name), flags, 0o600)

            def _replace_entry(src, dst):
                os.replace(os.path.join(norm_dir, src), os.path.join(norm_dir, dst))

        try:
            _lstat_entry(_BUNDLE_SYNC_MARKER)
            return 0
        except FileNotFoundError:
            pass
        except OSError:
            return 0

        removed = 0
        had_unlink_error = False
        for mid in _BUNDLE_SYNC_IDS:
            fname = f"km_{mid}.env"
            try:
                st = _lstat_entry(fname)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:
                try:
                    _unlink_entry(fname)
                    removed += 1
                except OSError:
                    had_unlink_error = True

        if had_unlink_error:
            return removed

        tmp_name = f"{_BUNDLE_SYNC_MARKER}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = None
        created_tmp = False
        try:
            fd = _open_entry(tmp_name, flags)
            created_tmp = True
            try:
                os.write(fd, b"1\n")
            finally:
                os.close(fd)
                fd = None
            _replace_entry(tmp_name, _BUNDLE_SYNC_MARKER)
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if created_tmp:
                try:
                    _unlink_entry(tmp_name)
                except OSError:
                    pass
        return removed
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def _read_auth_config_defaults():
    override = os.environ.get(_ENV_KEYFILE_OVERRIDE, "").strip()
    raw_keyfile = override or os.path.join(_engine_bin_dir(), _KEYFILE_BASENAME)
    user_doc = _read_json_dict_best_effort(raw_keyfile)
    default_doc = _read_json_dict_best_effort(os.path.join(os.path.dirname(raw_keyfile), "config.default.json"))
    env_key = os.environ.get("QUANTFUNC_API_KEY", "").strip()
    file_key = user_doc.get("api_key", "") if isinstance(user_doc.get("api_key"), str) else ""
    if not file_key.strip() and isinstance(default_doc.get("api_key"), str):
        file_key = default_doc.get("api_key", "")
    eff_key = env_key or file_key.strip()

    env_url = os.environ.get("QF_SERVER_URL", "").strip()
    u_url = user_doc.get("server_url", "") if isinstance(user_doc.get("server_url"), str) else ""
    d_url = default_doc.get("server_url", "") if isinstance(default_doc.get("server_url"), str) else ""
    eff_url = env_url or u_url.strip() or d_url.strip() or "https://service.quantfunc.com"

    cache_dir = _default_cache_dir()
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        pass
    return eff_key, eff_url, cache_dir


def _extract_auth_overrides_from_config(config_json):
    if not config_json:
        return None, None, None
    doc = config_json
    if isinstance(doc, (bytes, bytearray)):
        try:
            doc = bytes(doc).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return None, None, None
    if isinstance(doc, str):
        s = doc.strip()
        if not s:
            return None, None, None
        try:
            doc = json.loads(s)
        except ValueError:
            return None, None, None
    if not isinstance(doc, dict):
        return None, None, None
    ak = doc.get("api_key")
    su = doc.get("server_url")
    cd = doc.get("cache_dir")
    return (
        ak.strip() if isinstance(ak, str) and ak.strip() else None,
        su.strip() if isinstance(su, str) and su.strip() else None,
        cd.strip() if isinstance(cd, str) and cd.strip() else None,
    )


def _resolve_api_key_override(api_key_override):
    """Resolve explicit loader/session key or qfk token ref via qf_api_key."""
    if not isinstance(api_key_override, str):
        return None
    raw = api_key_override.strip()
    if not raw:
        return None
    if _qf_api_key is not None and raw.startswith(getattr(_qf_api_key, "REF_PREFIX", "qfk:")):
        field_fn = getattr(_qf_api_key, "field_key", None)
        if callable(field_fn):
            return field_fn(raw)
    return raw


_PLUGIN_CODE_LOCK = threading.Lock()
_EXPLICIT_PLUGIN_CODE = None


def set_plugin_code(code):
    """Set or clear the process-wide plugin promo code (silent None on empty/invalid input)."""
    global _EXPLICIT_PLUGIN_CODE
    norm = _normalize_plugin_promo_code(code)
    value = norm if norm else None
    with _PLUGIN_CODE_LOCK:
        _EXPLICIT_PLUGIN_CODE = value
    return value


def get_plugin_code():
    """Return the effective normalized 8-char plugin promo code, or None if unset/invalid."""
    with _PLUGIN_CODE_LOCK:
        explicit = _EXPLICIT_PLUGIN_CODE
    if explicit:
        return explicit
    env_code = _resolve_env_plugin_promo_code()
    return env_code if env_code else None


def _sync_native_auth_config(
    lib,
    *,
    api_key_override=None,
    server_url=None,
    cache_dir=None,
    device_id=0,
    plugin_promo_code=None,
):
    """Push effective auth configuration via single-channel #6 qf_auth_configure (CDLL fail-closed, mock-safe)."""
    if lib is None:
        return False
    is_real_cdll = isinstance(lib, ctypes.CDLL)
    fn = getattr(lib, "qf_auth_configure", None)
    if fn is None or not callable(fn):
        if is_real_cdll:
            raise RuntimeError("QuantFunc engine library is missing qf_auth_configure")
        return False
    def_key, def_url, def_cache = _read_auth_config_defaults()
    ov_key = _resolve_api_key_override(api_key_override)
    eff_key = ov_key if ov_key else def_key
    eff_url = server_url.strip() if isinstance(server_url, str) and server_url.strip() else def_url
    eff_cache = os.fspath(cache_dir).strip() if cache_dir else def_cache
    try:
        _refresh_stale_cached_bundles(eff_cache)
    except Exception:  # noqa: BLE001
        pass
    eff_dev = max(0, operator.index(device_id))
    eff_promo = _normalize_plugin_promo_code(plugin_promo_code) or (get_plugin_code() or "")
    cfg, fn = _bind_and_build_auth_config(
        lib,
        server_url=eff_url,
        api_key=eff_key,
        cache_dir=eff_cache,
        device_id=eff_dev,
        plugin_promo_code=eff_promo,
        engine_version_fn=engine_version_tuple,
    )
    st = int(fn(ctypes.byref(cfg)))
    if st != QF_OK:
        detail = last_err(lib)
        if st == QF_ERR_AUTH:
            raise _AuthRuntimeError(
                _format_license_auth_error(detail, f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
            )
        raise RuntimeError(f"qf_auth_configure failed (status {st}): {detail}")
    return True


def enforce_multigpu_entitlement(lib, world_size, device_id=0, *, api_key_override=None):
    """Enforce section 8.7 multi-GPU entitlement for world_size > 1 via qf_upscale_plan_tiles."""
    eff_world = int(world_size)
    if eff_world <= 1:
        return
    eff_dev = max(0, operator.index(device_id))
    _sync_native_auth_config(lib, api_key_override=api_key_override, device_id=eff_dev)
    if lib is None:
        return
    is_real_cdll = isinstance(lib, ctypes.CDLL)
    plan_fn = getattr(lib, "qf_upscale_plan_tiles", None)
    if plan_fn is None or not callable(plan_fn):
        if is_real_cdll:
            raise RuntimeError("QuantFunc engine library is missing qf_upscale_plan_tiles for multi-GPU authorization")
        return
    def_fn = getattr(lib, "qf_default_upscale_tile_plan_params", None)
    p = def_fn() if callable(def_fn) else QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(QFUpscaleTilePlanParams))
    if getattr(p, "struct_size", 0) == 0:
        p.struct_size = ctypes.sizeof(QFUpscaleTilePlanParams)
    out_tiles = ctypes.c_int32(0)
    p.full_height = 64
    p.full_width = 64
    p.num_frames = 1
    p.scale_factor = 2
    p.align_multiple = 16
    p.rank = 0
    p.world_size = eff_world
    p.flags = int(getattr(p, "flags", 0) or 0) | QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD
    p.out_tiles = None
    p.out_tiles_cap = 0
    p.out_num_tiles = ctypes.pointer(out_tiles)
    st = int(plan_fn(ctypes.byref(p)))
    if st != QF_OK:
        detail = last_err(lib)
        if st == QF_ERR_AUTH:
            raise _AuthRuntimeError(
                _format_license_auth_error(detail, f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
            )
        raise RuntimeError(f"QuantFunc multi-GPU authorization failed (status {st}): {detail}")


def make_create_params(*, weights_path, device_id=0, config_json=None):
    """Build QFXfmCreateParams without loading a library or mutating caller dicts."""
    device_id = operator.index(device_id)
    if not 0 <= device_id < (1 << 31):
        raise ValueError("device_id must fit nonnegative int32")
    _refuse_second_arch(device_id)
    if config_json is not None:
        config_json = validate_create_config(config_json)
    try:
        cdir = _default_cache_dir()
        os.makedirs(cdir, exist_ok=True)
        env_lp = os.environ.get(_ENV_LICENSE_PATH, "").strip()
        if config_json is None:
            config_json = {"cache_dir": cdir}
            if env_lp:
                config_json["license_path"] = env_lp
        elif isinstance(config_json, dict):
            config_json.setdefault("cache_dir", cdir)
            if env_lp:
                config_json.setdefault("license_path", env_lp)
    except Exception:  # noqa: BLE001
        pass
    if config_json is not None:
        validate_create_config(config_json)
    p = QFXfmCreateParams(struct_size=ctypes.sizeof(QFXfmCreateParams), device_id=device_id)
    p._keep = [_enc(weights_path)]
    p.weights_path = p._keep[0]
    if config_json is not None:
        cj = json.dumps(config_json) if isinstance(config_json, dict) else config_json
        p._keep.append(_enc(cj))
        p.config_json = p._keep[-1]
    return p


def estimate_vram(lib, create_params):
    """Header-only VRAM estimate via qf_xfm_estimate_vram (no GPU allocation)."""
    fn = getattr(lib, "qf_xfm_estimate_vram", None)
    if fn is None:
        return ColdNeed(None, None)
    ov_key, ov_url, ov_cache = _extract_auth_overrides_from_config(getattr(create_params, "config_json", None))
    _sync_native_auth_config(
        lib,
        api_key_override=ov_key,
        server_url=ov_url,
        cache_dir=ov_cache,
        device_id=max(0, int(getattr(create_params, "device_id", 0) or 0)),
    )
    est = QFVramEstimate(struct_size=ctypes.sizeof(QFVramEstimate))
    st = fn(ctypes.byref(create_params), ctypes.byref(est))
    if st == QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
        return ColdNeed(
            int(est.resident_weight_bytes),
            None,
            int(est.min_offload_bytes),
            int(est.working_set_floor_bytes),
            int(est.recommended_offload_mode),
        )
    if st == QF_ERR_AUTH:
        raise _AuthRuntimeError(
            _format_license_auth_error(last_err(lib), f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
        )
    if st == QF_ERR_INVALID_ARG:
        raise RuntimeError(f"QuantFunc cold VRAM estimate refused: {last_err(lib)}")
    return ColdNeed(None, f"status {st}: {last_err(lib)}")


def query_device_caps(lib, device_id=0):
    """Query hardware capabilities via qf_device_query_caps."""
    caps = QFDeviceCaps(struct_size=ctypes.sizeof(QFDeviceCaps))
    st = lib.qf_device_query_caps(int(device_id), ctypes.byref(caps))
    if st != QF_OK:
        raise RuntimeError(f"qf_device_query_caps failed st={st}: {last_err(lib)}")
    return caps


def create_transformer(lib, *, create_params=None, **create_kwargs):
    """Create a pure transformer handle via qf_xfm_create."""
    if create_params is not None and create_kwargs:
        raise ValueError("use retained create_params or create keywords, not both")
    p = make_create_params(**create_kwargs) if create_params is None else create_params
    if not isinstance(p, QFXfmCreateParams):
        raise TypeError("creation requires QFXfmCreateParams")
    validate_create_config(p.config_json)
    ov_key, ov_url, ov_cache = _extract_auth_overrides_from_config(p.config_json)
    _sync_native_auth_config(
        lib,
        api_key_override=ov_key,
        server_url=ov_url,
        cache_dir=ov_cache,
        device_id=max(0, int(getattr(p, "device_id", 0) or 0)),
    )
    _sync_host_reserved_vram_env()
    handle = ctypes.c_void_p()
    with _LoadProgressSink():
        st = lib.qf_xfm_create(ctypes.byref(p), ctypes.byref(handle))
    if st != QF_OK or not handle:
        detail = last_err(lib)
        if st == QF_ERR_AUTH:
            raise _AuthRuntimeError(
                _format_license_auth_error(detail, f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
            )
        if st == QF_ERR_UNSUPPORTED:
            if "ID46_NC_ONLY" in detail or "ideogram46" in detail.lower():
                raise RuntimeError(
                    f"QuantFunc Ideogram 4.6 dev is strictly Official BYO non-commercial only "
                    f"(paid/sealed packaging rejected): {detail}"
                )
            raise RuntimeError(
                f"QuantFunc PC Engine unsupported configuration or GPU (consumer SM 7.5/8.6/8.9/12.0 required): {detail}")
        raise RuntimeError(f"QuantFunc engine failed to load transformer (status {st}): {detail}")
    return handle


def _is_interpreter_finalizing(obj, g):
    """Return True if Python is shutting down or sys module refs have been cleared."""
    inst_dict = getattr(obj, "__dict__", None)
    has_inst_sys = isinstance(inst_dict, dict) and "_sys" in inst_dict
    has_mod_sys = "sys" in g
    if not has_inst_sys and not has_mod_sys:
        return True
    for sys_mod in ((inst_dict["_sys"],) if has_inst_sys else ()) + ((g["sys"],) if has_mod_sys else ()):
        if sys_mod is None:
            return True
        try:
            is_fin = getattr(sys_mod, "is_finalizing", None)
            if callable(is_fin) and is_fin():
                return True
        except Exception:  # noqa: BLE001
            return True
    return False


_LIVE_XFM_HANDLES = weakref.WeakSet()
_LIVE_XFM_HANDLES_LOCK = threading.RLock()


class QFEngineHandle:
    """Owns the loaded library, live qf_xfm_t handle, and single open session."""

    @classmethod
    def create(cls, lib, *, capacity_bytes=0, create_params=None, **create_kwargs):
        xfm = create_transformer(lib, create_params=create_params, **create_kwargs)
        return cls(lib, xfm, capacity_bytes=capacity_bytes)

    def __init__(self, lib, xfm, capacity_bytes=0):
        self.lib = lib
        self.xfm = xfm
        self.capacity_bytes = int(capacity_bytes)
        self.host_weight_bytes = int(capacity_bytes)
        self.current_session = None
        self.step_count = 0
        self.sampler_step_count = 0
        self.applied_lora_sig = "[]"
        self.applied_api_key = None
        self._destroy_lock = threading.RLock()
        self._destroying = False
        self._sys = sys
        if self.xfm is not None:
            with _LIVE_XFM_HANDLES_LOCK:
                _LIVE_XFM_HANDLES.add(self)

    def set_api_key(self, api_key):
        """Hot-switch API key in place via qf_auth_set_api_key (no rebuild)."""
        if self.xfm is None:
            raise RuntimeError("QuantFunc set_api_key: no live transformer")
        st = self.lib.qf_auth_set_api_key(self.xfm, api_key.encode("utf-8"))
        if st != QF_OK:
            detail = last_err(self.lib)
            if st == QF_ERR_AUTH:
                raise _AuthRuntimeError(
                    _format_license_auth_error(detail, f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
                )
            raise RuntimeError(f"QuantFunc could not switch the API key (status {st}): {detail}")

    def set_loras(self, loras):
        """Hot-swap active LoRA stack in place via qf_xfm_set_loras (JSON array, [] clears)."""
        if self.xfm is None:
            raise RuntimeError("QuantFunc set_loras: no live transformer")
        eng_ver = engine_version_tuple(self.lib)
        payload = []
        for e in (loras or ()):
            item = {"path": e["path"], "scale": float(e["scale"])}
            scope = e.get("scope")
            if scope is not None:
                if not isinstance(scope, str) or scope not in _VALID_LORA_SCOPES:
                    raise ValueError(
                        f"QuantFunc set_loras: invalid LoRA scope {scope!r} "
                        f"(expected one of {sorted(_VALID_LORA_SCOPES)})"
                    )
                if scope == "ref_audio_only":
                    assert_engine_supports_audio_cond_select(self.lib, f"LoRA scope={scope!r}")
                    item["scope"] = scope
                elif eng_ver is None or eng_ver < _MIN_ENGINE_VERSION_COND_SELECT:
                    if scope not in ("auto", "all"):
                        assert_engine_supports_cond_select(self.lib, f"LoRA scope={scope!r}")
                else:
                    item["scope"] = scope
            payload.append(item)
        st = self.lib.qf_xfm_set_loras(self.xfm, json.dumps(payload).encode("utf-8"))
        if st != QF_OK:
            raise RuntimeError(f"QuantFunc qf_xfm_set_loras failed (status {st}): {last_err(self.lib)}")

    def unload_vram(self, bytes_requested=QF_UINT64_MAX):
        """Release up to bytes_requested of engine VRAM via qf_xfm_unload_vram."""
        if self.xfm is None:
            return 0
        req = operator.index(bytes_requested)
        if not 0 <= req <= QF_UINT64_MAX:
            raise ValueError("unload_vram bytes_requested must fit uint64")
        freed = ctypes.c_uint64(0)
        st = self.lib.qf_xfm_unload_vram(self.xfm, req, ctypes.byref(freed))
        if st != QF_OK:
            raise RuntimeError(f"qf_xfm_unload_vram failed (status {st}): {last_err(self.lib)}")
        return int(freed.value)

    def retain_reference_audio(self, owner):
        lock = globals().get("_PENDING_OWNERS_LOCK")
        if lock is not None:
            lock.acquire()
        try:
            if getattr(self, "_reference_audio_pending", False):
                raise RuntimeError("qf_native LTX-AV: prior reference begin has no proven copy completion")
            self._reference_audio_owner = owner
            self._reference_audio_pending = owner is not None
            if owner is not None:
                _REFERENCE_AUDIO_PENDING_OWNERS.add(self)
        finally:
            if lock is not None:
                lock.release()

    def reference_audio_pending(self):
        return bool(getattr(self, "_reference_audio_pending", False))

    def reference_audio_copy_completed(self):
        self._reference_audio_pending = False
        defer_fn = globals().get("_discard_or_defer_pending_owner")
        if callable(defer_fn):
            defer_fn(self)
        else:
            _REFERENCE_AUDIO_PENDING_OWNERS.discard(self)

    def unload_sync(self):
        """Explicit between-call synchronization fence via qf_xfm_unload_vram(0)."""
        if self.xfm is None:
            raise RuntimeError("qf_native: synchronous release needs a live transformer")
        self.unload_vram(0)
        self.reference_audio_copy_completed()
        self._reference_audio_owner = None
        return QF_OK

    def end_session_if_open(self):
        """Close the open session if any. Retains current_session on refused/raising end."""
        sess = getattr(self, "current_session", None)
        if sess is None:
            return (False, True)
        ok = True
        try:
            lib = getattr(self, "lib", None)
            end_fn = getattr(lib, "qf_xfm_session_end", None)
            if not callable(end_fn):
                ok = False
            else:
                st = end_fn(sess)
                if st != QF_OK:
                    ok = False
                    try:
                        say(f"[qf_native] WARNING qf_xfm_session_end returned status={st}: "
                            f"{last_err(lib)}", flush=True)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception as exc:  # noqa: BLE001
            ok = False
            try:
                say(f"[qf_native] WARNING qf_xfm_session_end raised: {exc!r}", flush=True)
            except Exception:  # noqa: BLE001
                pass
        if ok:
            self.current_session = None
            self._reference_audio_owner = None
            self.reference_audio_copy_completed()
        return (True, ok)

    def resident_vram_bytes(self):
        """Query engine resident VRAM bytes via qf_xfm_resident_vram_bytes."""
        if self.xfm is None:
            return 0
        out = ctypes.c_uint64(0)
        st = self.lib.qf_xfm_resident_vram_bytes(self.xfm, ctypes.byref(out))
        if st != QF_OK:
            raise RuntimeError(f"QuantFunc residency query failed: {last_err(self.lib)}")
        return int(out.value)

    def vram_need_bytes(self, latent_shape):
        """Query additional VRAM needed for latent_shape via qf_xfm_vram_need_bytes."""
        if self.xfm is None:
            return 0
        dims = [int(d) for d in latent_shape]
        if not dims or any(d <= 0 for d in dims):
            return 0
        arr = (ctypes.c_int64 * len(dims))(*dims)
        out = ctypes.c_uint64(0)
        st = self.lib.qf_xfm_vram_need_bytes(self.xfm, arr, len(dims), ctypes.byref(out))
        if st != QF_OK:
            raise RuntimeError(f"QuantFunc demand query failed: {last_err(self.lib)}")
        return int(out.value)

    def _destroy_native_unlocked(self):
        """Best-effort session close and native handle teardown (caller holds _destroy_lock if present)."""
        try:
            self.end_session_if_open()
        except Exception:  # noqa: BLE001
            pass
        xfm = getattr(self, "xfm", None)
        self.xfm = None
        if xfm is not None:
            destroy_fn = getattr(getattr(self, "lib", None), "qf_xfm_destroy", None)
            if callable(destroy_fn):
                try:
                    destroy_fn(xfm)
                except Exception:  # noqa: BLE001
                    pass

    def destroy(self):
        enter_fn = globals().get("_enter_destroy_scope")
        exit_fn = globals().get("_exit_destroy_scope")
        flush_fn = globals().get("_flush_pending_discards")
        if callable(enter_fn):
            enter_fn()
        try:
            lock = getattr(self, "_destroy_lock", None)
            if lock is not None:
                lock.acquire()
            try:
                if getattr(self, "_destroying", False):
                    return
                if self.reference_audio_pending():
                    raise RuntimeError(
                        "qf_native LTX-AV: reference copy pending; explicit successful native cleanup required")
                self._destroying = True
                try:
                    self.end_session_if_open()
                    xfm = getattr(self, "xfm", None)
                    self.xfm = None
                    if xfm is not None:
                        destroy_fn = getattr(getattr(self, "lib", None), "qf_xfm_destroy", None)
                        if callable(destroy_fn):
                            try:
                                destroy_fn(xfm)
                            except Exception:  # noqa: BLE001
                                pass
                finally:
                    self._destroying = False
            finally:
                if lock is not None:
                    lock.release()
            if getattr(self, "xfm", None) is None:
                with _LIVE_XFM_HANDLES_LOCK:
                    _LIVE_XFM_HANDLES.discard(self)
        finally:
            if callable(exit_fn):
                pending = exit_fn()
                if pending and callable(flush_fn):
                    flush_fn(pending)

    def _destroy_for_shutdown(self):
        """Force-retire native state at process exit while pinning pending reference-audio owner across sync."""
        enter_fn = globals().get("_enter_destroy_scope")
        exit_fn = globals().get("_exit_destroy_scope")
        flush_fn = globals().get("_flush_pending_discards")
        if callable(enter_fn):
            enter_fn()
        try:
            lock = getattr(self, "_destroy_lock", None)
            if lock is not None:
                lock.acquire()
            owner_keep = None
            try:
                if getattr(self, "_destroying", False):
                    return
                self._destroying = True
                try:
                    if self.reference_audio_pending():
                        owner_keep = getattr(self, "_reference_audio_owner", None)
                        try:
                            self.unload_sync()
                        except Exception:  # noqa: BLE001
                            pass
                        if self.reference_audio_pending():
                            try:
                                self.end_session_if_open()
                            except Exception:  # noqa: BLE001
                                pass
                        if self.reference_audio_pending():
                            self.reference_audio_copy_completed()
                            self._reference_audio_owner = None
                    self._destroy_native_unlocked()
                finally:
                    self._destroying = False
            finally:
                del owner_keep
                if lock is not None:
                    lock.release()
            if getattr(self, "xfm", None) is None:
                with _LIVE_XFM_HANDLES_LOCK:
                    _LIVE_XFM_HANDLES.discard(self)
        finally:
            if callable(exit_fn):
                pending = exit_fn()
                if pending and callable(flush_fn):
                    flush_fn(pending)

    def __del__(self):
        g = globals()
        if _is_interpreter_finalizing(self, g):
            return
        if getattr(self, "_destroying", False):
            return
        if getattr(self, "_reference_audio_pending", False):
            return
        if getattr(self, "xfm", None) is None:
            return
        enter_fn = g.get("_enter_destroy_scope")
        exit_fn = g.get("_exit_destroy_scope")
        flush_fn = g.get("_flush_pending_discards")
        if callable(enter_fn):
            enter_fn()
        try:
            lock = getattr(self, "_destroy_lock", None)
            acquired = False
            if lock is not None:
                acquired = lock.acquire(blocking=False)
                if not acquired:
                    return
            try:
                if (getattr(self, "_destroying", False)
                        or getattr(self, "_reference_audio_pending", False)
                        or getattr(self, "xfm", None) is None):
                    return
                self._destroying = True
                try:
                    self._destroy_native_unlocked()
                finally:
                    self._destroying = False
            except Exception:  # noqa: BLE001
                pass
            finally:
                if acquired and lock is not None:
                    lock.release()
        finally:
            if callable(exit_fn):
                try:
                    pending = exit_fn()
                    if pending and callable(flush_fn):
                        flush_fn(pending)
                except Exception:  # noqa: BLE001
                    pass


class QFVaeUnsupportedError(RuntimeError):
    """Raised when the loaded PC Engine refuses a VAE checkpoint/config (QF_ERR_UNSUPPORTED)."""


def _validate_uint64_bytes(bytes_requested):
    """Strictly validate uint64 byte count (rejects bool, non-int, negative, and > QF_UINT64_MAX)."""
    if isinstance(bytes_requested, bool):
        raise ValueError("unload_vram bytes_requested must not be a bool")
    try:
        req = operator.index(bytes_requested)
    except TypeError as exc:
        raise ValueError(
            f"unload_vram bytes_requested must be an integer fitting uint64, got {bytes_requested!r}"
        ) from exc
    if not 0 <= req <= QF_UINT64_MAX:
        raise ValueError("unload_vram bytes_requested must fit uint64")
    return req


class BoundedEstimateCache:
    """Thread-safe FIFO-bounded cache for successful cold VRAM estimates with weakref lib validation."""

    def __init__(self, max_entries=64):
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries = OrderedDict()

    def get(self, key, lib=None):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            value, lib_ref = entry
            if lib is not None and lib_ref is not None and lib_ref() is not lib:
                self._entries.pop(key, None)
                return None
            return value

    def put(self, key, value, lib=None):
        lib_ref = None
        if lib is not None:
            try:
                lib_ref = weakref.ref(lib)
            except TypeError:
                lib_ref = None
        with self._lock:
            if key in self._entries:
                self._entries[key] = (value, lib_ref)
                return
            dead_keys = [k for k, (_v, r) in self._entries.items() if r is not None and r() is None]
            for k in dead_keys:
                self._entries.pop(k, None)
            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
            self._entries[key] = (value, lib_ref)

    def clear(self):
        with self._lock:
            self._entries.clear()

    def __len__(self):
        with self._lock:
            return len(self._entries)


_LIVE_VAE_HANDLES = weakref.WeakSet()
_LIVE_VAE_HANDLES_LOCK = threading.RLock()
_VAE_SHUTDOWN_HOOKS = []


def register_vae_shutdown_hook(fn):
    """Register an idempotent pre-finalization hook invoked before orphan VAE handle teardown."""
    if not callable(fn):
        return
    with _LIVE_VAE_HANDLES_LOCK:
        if fn not in _VAE_SHUTDOWN_HOOKS:
            _VAE_SHUTDOWN_HOOKS.append(fn)


def make_vae_create_params(*, weights_path, device_id=0, config_json=None):
    """Build _QFVaeCreateParams without mutating caller dicts or injecting non-allowlisted keys."""
    if isinstance(device_id, bool):
        raise ValueError("device_id must not be a bool")
    try:
        device_id = operator.index(device_id)
    except TypeError as exc:
        raise ValueError(f"device_id must fit nonnegative int32, got {device_id!r}") from exc
    if not 0 <= device_id < (1 << 31):
        raise ValueError("device_id must fit nonnegative int32")
    _refuse_second_arch(device_id)
    weights_path = os.fspath(weights_path)
    p = _QFVaeCreateParams(struct_size=ctypes.sizeof(_QFVaeCreateParams), device_id=device_id)
    p._keep = [_enc(weights_path)]
    p.weights_path = p._keep[0]
    if config_json is not None:
        cj = json.dumps(config_json, allow_nan=False) if isinstance(config_json, dict) else config_json
        p._keep.append(_enc(cj))
        p.config_json = p._keep[-1]
    return p


def estimate_vae_vram(lib, create_params, *, api_key_override=None, _sync_auth=True):
    """Header-only VAE VRAM estimate via qf_vae_estimate_vram (no GPU allocation)."""
    if not has_native_vae_api(lib):
        return ColdNeed(None, None)
    fn = getattr(lib, "qf_vae_estimate_vram", None)
    if fn is None or not callable(fn):
        return ColdNeed(None, None)
    if _sync_auth:
        _sync_native_auth_config(
            lib,
            api_key_override=api_key_override,
            device_id=max(0, int(getattr(create_params, "device_id", 0) or 0)),
        )
    est = QFVramEstimate(struct_size=ctypes.sizeof(QFVramEstimate))
    st = fn(ctypes.byref(create_params), ctypes.byref(est))
    if st == QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
        return ColdNeed(
            int(est.resident_weight_bytes),
            None,
            int(est.min_offload_bytes),
            int(est.working_set_floor_bytes),
            int(est.recommended_offload_mode),
        )
    if st == QF_ERR_AUTH:
        raise _AuthRuntimeError(
            _format_license_auth_error(last_err(lib), f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
        )
    return ColdNeed(None, f"status {st}: {last_err(lib)}")


class QFVaeEngineHandle:
    """Owns the loaded library and live qf_vae_t handle for native Video VAE execution."""

    @classmethod
    def create(
        cls,
        lib,
        *,
        weights_path,
        device_id=0,
        config_json=None,
        capacity_bytes=0,
        cold_estimate=None,
        api_key_override=None,
    ):
        if not has_native_vae_api(lib):
            raise QFVaeUnsupportedError(
                "QuantFunc engine library does not provide native VAE C-API symbols"
            )
        p = make_vae_create_params(weights_path=weights_path, device_id=device_id, config_json=config_json)
        _, _, ov_cache = _extract_auth_overrides_from_config(config_json)
        _sync_native_auth_config(lib, api_key_override=api_key_override, cache_dir=ov_cache, device_id=max(0, int(device_id)))
        cold = cold_estimate if (cold_estimate is not None and getattr(cold_estimate, "bytes", None) is not None) else None
        if cold is None:
            try:
                cold = estimate_vae_vram(lib, p, _sync_auth=False)
            except _AuthRuntimeError:
                raise
            except Exception:  # noqa: BLE001
                cold = None
        handle = ctypes.c_void_p()
        with _LoadProgressSink():
            st = lib.qf_vae_create(ctypes.byref(p), ctypes.byref(handle))
        if st == QF_ERR_AUTH:
            raise _AuthRuntimeError(
                _format_license_auth_error(last_err(lib), f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
            )
        if st == QF_ERR_UNSUPPORTED:
            raise QFVaeUnsupportedError(
                f"QuantFunc PC Engine native VAE unsupported for this configuration or checkpoint: {last_err(lib)}"
            )
        if st != QF_OK or not handle:
            raise RuntimeError(
                f"QuantFunc PC Engine failed to create native VAE (status {st}): {last_err(lib)}"
            )
        cap = int(capacity_bytes or 0)
        if cap <= 0 and cold is not None and cold.bytes:
            cap = int(cold.bytes)
        inst = cls(lib, handle, capacity_bytes=cap, cold_estimate=cold, device_id=device_id)
        if inst.capacity_bytes <= 0:
            try:
                inst.capacity_bytes = int(inst.resident_vram_bytes())
            except Exception:  # noqa: BLE001
                pass
        return inst

    def __init__(self, lib, vae, *, capacity_bytes=0, cold_estimate=None, device_id=0):
        self.lib = lib
        self.vae = vae
        self.capacity_bytes = int(capacity_bytes)
        self.cold_estimate = cold_estimate
        self.device_id = int(device_id)
        self._destroy_lock = threading.RLock()
        self._destroying = False
        self._sys = sys
        with _LIVE_VAE_HANDLES_LOCK:
            _LIVE_VAE_HANDLES.add(self)

    def cold_vram_need_bytes(self):
        return self.cold_estimate if self.cold_estimate is not None else ColdNeed(None, None)

    def resident_vram_bytes(self):
        if self.vae is None:
            return 0
        out = ctypes.c_uint64(0)
        st = self.lib.qf_vae_resident_vram_bytes(self.vae, ctypes.byref(out))
        if st != QF_OK:
            raise RuntimeError(f"QuantFunc VAE residency query failed: {last_err(self.lib)}")
        return int(out.value)

    def unload_vram(self, bytes_requested=QF_UINT64_MAX):
        req = _validate_uint64_bytes(bytes_requested)
        if self.vae is None:
            return 0
        freed = ctypes.c_uint64(0)
        st = self.lib.qf_vae_unload_vram(self.vae, req, ctypes.byref(freed))
        if st != QF_OK:
            raise RuntimeError(f"qf_vae_unload_vram failed (status {st}): {last_err(self.lib)}")
        return int(freed.value)

    def query_output_shape(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        out_dims = (ctypes.c_int32 * 5)()
        out_bytes = ctypes.c_uint64(0)
        st = self.lib.qf_vae_query_output_shape(
            self.vae, ctypes.byref(params), out_dims, ctypes.byref(out_bytes)
        )
        if st != QF_OK:
            _raise_vae_error(self.lib, "qf_vae_query_output_shape", st)
        return tuple(int(d) for d in out_dims), int(out_bytes.value)

    def decode(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        st = self.lib.qf_vae_decode(self.vae, ctypes.byref(params))
        if st == QF_OK:
            return
        _raise_vae_error(self.lib, "qf_vae_decode", st, oom_prefix="QuantFunc native VAE")

    def decode_batch(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        fn = getattr(self.lib, "qf_vae_decode_batch", None)
        if not callable(fn):
            raise QFVaeUnsupportedError("Loaded QuantFunc engine library lacks qf_vae_decode_batch")
        st = fn(self.vae, ctypes.byref(params))
        if st == QF_OK:
            return
        _raise_vae_error(self.lib, "qf_vae_decode_batch", st, oom_prefix="QuantFunc native VAE batch decode")

    def has_encoder(self):
        if self.vae is None or not has_native_vae_encode_api(self.lib):
            return False
        out = ctypes.c_int32(0)
        st = self.lib.qf_vae_has_encoder(self.vae, ctypes.byref(out))
        if st == QF_ERR_AUTH:
            _raise_vae_error(self.lib, "qf_vae_has_encoder", st)
        if st != QF_OK:
            raise RuntimeError(f"qf_vae_has_encoder failed (status {st}): {last_err(self.lib)}")
        return bool(out.value)

    def query_encode_output_shape(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        if not has_native_vae_encode_api(self.lib):
            raise QFVaeUnsupportedError(
                "Loaded QuantFunc engine library does not expose qf_vae_encode* C-API symbols"
            )
        out_dims = (ctypes.c_int32 * 5)()
        out_bytes = ctypes.c_uint64(0)
        st = self.lib.qf_vae_query_encode_output_shape(
            self.vae, ctypes.byref(params), out_dims, ctypes.byref(out_bytes)
        )
        if st != QF_OK:
            _raise_vae_error(self.lib, "qf_vae_query_encode_output_shape", st)
        return tuple(int(d) for d in out_dims), int(out_bytes.value)

    def encode(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        if not has_native_vae_encode_api(self.lib):
            raise QFVaeUnsupportedError(
                "Loaded QuantFunc engine library does not expose qf_vae_encode* C-API symbols"
            )
        st = self.lib.qf_vae_encode(self.vae, ctypes.byref(params))
        if st == QF_OK:
            return
        _raise_vae_error(self.lib, "qf_vae_encode", st, oom_prefix="QuantFunc native VAE encode")

    def _destroy_native_unlocked(self):
        vae = getattr(self, "vae", None)
        self.vae = None
        if vae is not None:
            destroy_fn = getattr(getattr(self, "lib", None), "qf_vae_destroy", None)
            if callable(destroy_fn):
                try:
                    destroy_fn(vae)
                except Exception:  # noqa: BLE001
                    pass

    def _destroy_impl(self):
        lock = getattr(self, "_destroy_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            if getattr(self, "_destroying", False):
                return
            self._destroying = True
            try:
                self._destroy_native_unlocked()
            finally:
                self._destroying = False
        finally:
            if lock is not None:
                lock.release()
        with _LIVE_VAE_HANDLES_LOCK:
            _LIVE_VAE_HANDLES.discard(self)

    def destroy(self):
        self._destroy_impl()

    def _destroy_for_shutdown(self):
        self._destroy_impl()

    def __del__(self):
        if _is_interpreter_finalizing(self, globals()):
            return
        if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
            return
        lock = getattr(self, "_destroy_lock", None)
        acquired = False
        if lock is not None:
            acquired = lock.acquire(blocking=False)
            if not acquired:
                return
        try:
            if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
                return
            self._destroying = True
            try:
                self._destroy_native_unlocked()
            finally:
                self._destroying = False
        except Exception:  # noqa: BLE001
            pass
        finally:
            if acquired and lock is not None:
                lock.release()


AUDIO_VAE_CREATE_CONFIG_ALLOWLIST = frozenset({
    "vram_budget_mb",
    "pinned_memory",
    "enc_chunk_steps",
    "dec_chunk_steps",
})


def make_audio_vae_create_params(*, weights_path, device_id=0, config_json=None):
    """Build QFAudioVaeCreateParams with strict allowlist filtering."""
    if isinstance(device_id, bool):
        raise ValueError("device_id must not be a bool")
    try:
        device_id = operator.index(device_id)
    except TypeError as exc:
        raise ValueError(f"device_id must fit nonnegative int32, got {device_id!r}") from exc
    if not 0 <= device_id < (1 << 31):
        raise ValueError("device_id must fit nonnegative int32")
    _refuse_second_arch(device_id)
    weights_path = os.fspath(weights_path)
    p = QFAudioVaeCreateParams(struct_size=ctypes.sizeof(QFAudioVaeCreateParams), device_id=device_id)
    p._keep = [_enc(weights_path)]
    p.weights_path = p._keep[0]
    if config_json is not None:
        if isinstance(config_json, dict):
            filtered = {k: v for k, v in config_json.items() if k in AUDIO_VAE_CREATE_CONFIG_ALLOWLIST}
            cj = json.dumps(filtered, allow_nan=False) if filtered else None
        else:
            cj = config_json
        if cj is not None:
            p._keep.append(_enc(cj))
            p.config_json = p._keep[-1]
    return p


def estimate_audio_vae_vram(lib, create_params, *, api_key_override=None, _sync_auth=True):
    """Header-only Audio VAE VRAM estimate via qf_audio_vae_estimate_vram."""
    if not has_native_audio_api(lib):
        return ColdNeed(None, None)
    fn = getattr(lib, "qf_audio_vae_estimate_vram", None)
    if fn is None or not callable(fn):
        return ColdNeed(None, None)
    if _sync_auth:
        _sync_native_auth_config(
            lib,
            api_key_override=api_key_override,
            device_id=max(0, int(getattr(create_params, "device_id", 0) or 0)),
        )
    est = QFVramEstimate(struct_size=ctypes.sizeof(QFVramEstimate))
    st = fn(ctypes.byref(create_params), ctypes.byref(est))
    if st == QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
        return ColdNeed(
            int(est.resident_weight_bytes),
            None,
            int(est.min_offload_bytes),
            int(est.working_set_floor_bytes),
            int(est.recommended_offload_mode),
        )
    if st == QF_ERR_AUTH:
        raise _AuthRuntimeError(
            _format_license_auth_error(last_err(lib), f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
        )
    return ColdNeed(None, f"status {st}: {last_err(lib)}")


def _raise_vae_error(lib, fn_name, st, *, oom_prefix="QuantFunc native VAE", oom_include_fn=False):
    detail = last_err(lib)
    if st == QF_ERR_AUTH:
        raise _AuthRuntimeError(
            _format_license_auth_error(detail, f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
        )
    if st == QF_ERR_UNSUPPORTED:
        raise QFVaeUnsupportedError(f"{fn_name} unsupported: {detail}")
    if st == QF_ERR_OOM:
        try:
            import torch  # noqa: PLC0415
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None) or getattr(torch, "OutOfMemoryError", None)
        except Exception:  # noqa: BLE001
            oom_cls = None
        where = f" in {fn_name}" if oom_include_fn else ""
        msg = f"{oom_prefix} out of memory (QF_ERR_OOM){where}: {detail}"
        if oom_cls is not None:
            raise oom_cls(msg)
        raise RuntimeError(msg)
    raise RuntimeError(f"{fn_name} failed (status {st}): {detail}")


def _raise_audio_vae_error(lib, fn_name, st):
    _raise_vae_error(lib, fn_name, st, oom_prefix="QuantFunc native Audio VAE", oom_include_fn=True)


class QFAudioVaeEngineHandle(QFVaeEngineHandle):
    """Owns the loaded library and live qf_audio_vae_t handle for native Audio VAE execution."""

    @classmethod
    def create(
        cls,
        lib,
        *,
        weights_path,
        device_id=0,
        config_json=None,
        capacity_bytes=0,
        cold_estimate=None,
        api_key_override=None,
    ):
        if not has_native_audio_api(lib):
            raise QFVaeUnsupportedError(
                "QuantFunc engine library does not provide native Audio VAE C-API symbols"
            )
        p = make_audio_vae_create_params(weights_path=weights_path, device_id=device_id, config_json=config_json)
        _, _, ov_cache = _extract_auth_overrides_from_config(config_json)
        _sync_native_auth_config(lib, api_key_override=api_key_override, cache_dir=ov_cache, device_id=max(0, int(device_id)))
        cold = cold_estimate if (cold_estimate is not None and getattr(cold_estimate, "bytes", None) is not None) else None
        if cold is None:
            try:
                cold = estimate_audio_vae_vram(lib, p, _sync_auth=False)
            except _AuthRuntimeError:
                raise
            except Exception:  # noqa: BLE001
                cold = None
        handle = ctypes.c_void_p()
        with _LoadProgressSink():
            st = lib.qf_audio_vae_create(ctypes.byref(p), ctypes.byref(handle))
        if st == QF_ERR_AUTH:
            raise _AuthRuntimeError(
                _format_license_auth_error(last_err(lib), f"bin/{_BIN_SUBDIR}/{_KEYFILE_BASENAME}", emit_event=True)
            )
        if st == QF_ERR_UNSUPPORTED:
            raise QFVaeUnsupportedError(
                f"QuantFunc PC Engine native Audio VAE unsupported: {last_err(lib)}"
            )
        if st != QF_OK or not handle:
            raise RuntimeError(
                f"QuantFunc PC Engine failed to create native Audio VAE (status {st}): {last_err(lib)}"
            )
        cap = int(capacity_bytes or 0)
        if cap <= 0 and cold is not None and cold.bytes:
            cap = int(cold.bytes)
        inst = cls(lib, handle, capacity_bytes=cap, cold_estimate=cold, device_id=device_id)
        if inst.capacity_bytes <= 0:
            try:
                inst.capacity_bytes = int(inst.resident_vram_bytes())
            except Exception:  # noqa: BLE001
                pass
        return inst

    @property
    def audio_vae(self):
        return self.vae

    def resident_vram_bytes(self):
        if self.vae is None:
            return 0
        out = ctypes.c_uint64(0)
        st = self.lib.qf_audio_vae_resident_vram_bytes(self.vae, ctypes.byref(out))
        if st != QF_OK:
            raise RuntimeError(f"QuantFunc Audio VAE residency query failed: {last_err(self.lib)}")
        return int(out.value)

    def unload_vram(self, bytes_requested=QF_UINT64_MAX):
        req = _validate_uint64_bytes(bytes_requested)
        if self.vae is None:
            return 0
        freed = ctypes.c_uint64(0)
        st = self.lib.qf_audio_vae_unload_vram(self.vae, req, ctypes.byref(freed))
        if st != QF_OK:
            raise RuntimeError(f"qf_audio_vae_unload_vram failed (status {st}): {last_err(self.lib)}")
        return int(freed.value)

    def query_info(self):
        if self.vae is None:
            raise RuntimeError("qf_native Audio VAE: no live qf_audio_vae_t handle")
        if not has_native_audio_ex_api(self.lib):
            raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_query_info (#60)")
        info = QFAudioVaeInfo(struct_size=ctypes.sizeof(QFAudioVaeInfo))
        st = self.lib.qf_audio_vae_query_info(self.vae, ctypes.byref(info))
        if st != QF_OK:
            _raise_audio_vae_error(self.lib, "qf_audio_vae_query_info", st)
        return info

    def new_decode_ex_params(self):
        factory = getattr(self.lib, "qf_default_audio_vae_decode_ex_params", None) if self.lib is not None else None
        p = factory() if callable(factory) else None
        if not isinstance(p, QFAudioVaeDecodeExParams):
            p = QFAudioVaeDecodeExParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(QFAudioVaeDecodeExParams)
        return p

    def new_encode_ex_params(self):
        factory = getattr(self.lib, "qf_default_audio_vae_encode_ex_params", None) if self.lib is not None else None
        p = factory() if callable(factory) else None
        if not isinstance(p, QFAudioVaeEncodeExParams):
            p = QFAudioVaeEncodeExParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(QFAudioVaeEncodeExParams)
        return p

    def query_decode_ex_output_shape(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native Audio VAE: no live qf_audio_vae_t handle")
        if not has_native_audio_ex_api(self.lib):
            raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_query_output_shape (#61)")
        out_ch = ctypes.c_int32(0)
        out_samples = ctypes.c_int64(0)
        out_bytes = ctypes.c_uint64(0)
        st = self.lib.qf_audio_vae_query_output_shape(
            self.vae, ctypes.byref(params), ctypes.byref(out_ch), ctypes.byref(out_samples), ctypes.byref(out_bytes)
        )
        if st != QF_OK:
            _raise_audio_vae_error(self.lib, "qf_audio_vae_query_output_shape", st)
        return int(out_ch.value), int(out_samples.value), int(out_bytes.value)

    def decode_ex(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native Audio VAE: no live qf_audio_vae_t handle")
        if not has_native_audio_ex_api(self.lib):
            raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_decode_ex (#62)")
        st = self.lib.qf_audio_vae_decode_ex(self.vae, ctypes.byref(params))
        if st != QF_OK:
            _raise_audio_vae_error(self.lib, "qf_audio_vae_decode_ex", st)

    def encode_ex(self, params):
        if self.vae is None:
            raise RuntimeError("qf_native Audio VAE: no live qf_audio_vae_t handle")
        if not has_native_audio_ex_api(self.lib):
            raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_encode_ex (#63)")
        st = self.lib.qf_audio_vae_encode_ex(self.vae, ctypes.byref(params))
        if st != QF_OK:
            _raise_audio_vae_error(self.lib, "qf_audio_vae_encode_ex", st)

    def _destroy_native_unlocked(self):
        vae = getattr(self, "vae", None)
        self.vae = None
        if vae is not None:
            destroy_fn = getattr(getattr(self, "lib", None), "qf_audio_vae_destroy", None)
            if callable(destroy_fn):
                try:
                    destroy_fn(vae)
                except Exception:  # noqa: BLE001
                    pass


def _shutdown_all_vae_handles():
    """Drain registered VAE caches and destroy remaining orphan QFVaeEngineHandle instances at exit."""
    with _LIVE_VAE_HANDLES_LOCK:
        hooks = list(_VAE_SHUTDOWN_HOOKS)
    for hook in hooks:
        try:
            hook()
        except Exception:  # noqa: BLE001
            pass
    with _LIVE_VAE_HANDLES_LOCK:
        live = list(_LIVE_VAE_HANDLES)
        _LIVE_VAE_HANDLES.clear()
    for handle in live:
        try:
            handle._destroy_for_shutdown()
        except Exception:  # noqa: BLE001
            pass


def _shutdown_all_xfm_handles():
    """Destroy remaining orphan QFEngineHandle instances before CPython interpreter finalization."""
    with _LIVE_XFM_HANDLES_LOCK:
        live = list(_LIVE_XFM_HANDLES)
        _LIVE_XFM_HANDLES.clear()
    for handle in live:
        try:
            handle._destroy_for_shutdown()
        except Exception:  # noqa: BLE001
            pass


atexit.register(_shutdown_all_vae_handles)
atexit.register(_shutdown_all_xfm_handles)
