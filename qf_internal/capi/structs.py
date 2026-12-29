"""L0 C-API struct definitions, frozen `qf_capi` symbol bridge, and engine constants."""
import collections
import ctypes
import os
import platform
import re
import threading

from .. import _facade as _qf_fac

_qf_capi_mod = _qf_fac.import_root_module('qf_capi', __name__)
for _qf_sym in ('QF_OK', 'QF_ERR_INVALID_ARG', 'QF_ERR_BACKEND', 'QF_ERR_OOM', 'QF_ERR_IO', 'QF_ERR_INTERNAL', 'QF_ERR_BUSY', 'QF_ERR_AUTH', 'QF_ERR_UNSUPPORTED', 'QF_DTYPE_FP32', 'QF_DTYPE_FP16', 'QF_DTYPE_BF16', 'QF_DTYPE_INT8', 'QF_DTYPE_INT32', 'QF_DTYPE_FP8_E4M3', 'QF_DTYPE_INT4_PACKED', 'QF_DTYPE_E2M1_PACKED', 'QF_DTYPE_FP4_E2M1_PACKED', 'QF_DTYPE_UINT8', 'QF_VAE_COLOR_RAW', 'QF_VAE_COLOR_RGB_01', 'QF_VAE_COLOR_RGB_U8', 'QF_VAE_COLOR_RGB_NEG1_1', 'QF_VAE_TEMPORAL_AUTO', 'QF_VAE_TEMPORAL_SOL_ALIGNED', 'QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS', 'QF_FP32', 'QF_FP16', 'QF_BF16', 'QF_ATTN_CAP_FP16', 'QF_ATTN_CAP_INT8', 'QF_ATTN_CAP_INT4', 'QF_MAX_STEP_REFS', 'QF_UINT64_MAX', 'QFAuthConfig', 'QFDeviceCaps', 'QFXfmCreateParams', 'QFVramEstimate', 'QFSessionBeginParams', 'QFStepParams', 'QFStepAvParams', 'QFStepRefsParams', 'ColdNeed', '_CAPI_SIGNATURES', 'QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL', 'QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK', 'QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK', 'QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE', 'QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK', 'QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS', 'QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV', 'QF_ENHANCE_CURVE_SIMPLE', 'QF_ENHANCE_CURVE_CURVED_4STEP', 'QF_ENHANCE_CURVE_FLEX_STD', 'QF_ENHANCE_CURVE_FLEX_SHARP', 'QFRegionDet', 'QFEnhancePlanRegionsParams', 'QFEnhanceCropRegionsParams', 'QFEnhanceStitchRegionsParams', 'QFEnhanceProgressiveStepParams', '_OPTIONAL_ENHANCE_CAPI_SIGNATURES', 'QFVaeDecodeParams', 'QFVaeEncodeParams', 'QFAudioVaeCreateParams', 'QFAudioVaeEncodeParams', 'QFAudioVaeDecodeParams', 'QFAudioVaeInfo', 'QFAudioVaeDecodeExParams', 'QFAudioVaeEncodeExParams', 'QFUpscalerCreateParams', 'QFUpscalerRunParams', 'QFStepRoi', 'QFEnhanceVsrPostprocessParams', 'QFStepVsrParams', 'QFVaeDecodeCondParams', 'QFVsrColorFixParams', 'QFUpscaleTileRect', 'QFUpscaleTilePlanParams', 'QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD', 'QFEnhanceFlowLockParams', 'QFGpuHwEntry', 'QFHardwareIdsInfo', 'QFLicenseTierInfo', '_OPTIONAL_AUDIO_CAPI_SIGNATURES', '_OPTIONAL_AUDIO_EX_CAPI_SIGNATURES', '_OPTIONAL_UPSCALER_CAPI_SIGNATURES', '_OPTIONAL_OPENH3_CAPI_SIGNATURES', '_OPTIONAL_VSR_CAPI_SIGNATURES', '_OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES', '_OPTIONAL_TRUST_CAPI_SIGNATURES', '_OPTIONAL_CLIP_CAPI_SIGNATURES', 'QFClipConfig', 'QFClipInfo', 'QFClipEncodeParams', 'bind_optional_signatures', '_normalize_plugin_promo_code', '_resolve_env_plugin_promo_code', '_ENV_FALLBACK_ENDPOINTS', '_normalize_fallback_endpoints', '_resolve_fallback_endpoints', '_serialize_fallback_endpoints', '_bind_and_build_auth_config'):
    globals()[_qf_sym] = getattr(_qf_capi_mod, _qf_sym)
del _qf_capi_mod, _qf_sym

# Pending LTX reference-audio borrows must survive model/handle GC until native cleanup.
# Zero lock nesting: _destroy_lock and _PENDING_OWNERS_LOCK are never held simultaneously;
# both use RLock so same-thread cyclic GC reentrancy cannot self-deadlock, and discards
# triggered while any _destroy_lock is held on the current thread are deferred until release.
_REFERENCE_AUDIO_PENDING_OWNERS = set()
_PENDING_OWNERS_LOCK = threading.RLock()
_PENDING_SNAPSHOT_STACK = []
_DEFERRED_PENDING_DISCARDS = []
_THREAD_DESTROY_STATE = threading.local()

# Lock-free CPython-atomic deque holding ONLY (lib, fn_name, raw_ptr_token) tuples
# so GC __del__ / weakref finalizers never execute synchronous C++ teardown or block on locks.
_DEFERRED_RAW_C_DESTROYS = collections.deque()
_DEFERRED_RETIRE_SCANNERS = []


def _raw_ptr_to_deferred_token(raw):
    if raw is None:
        return None
    if isinstance(raw, ctypes.c_void_p):
        return int(raw.value) if raw.value is not None else None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return int(raw)
    return raw


def _enqueue_deferred_raw_c_destroy(lib, fn_name, raw_ptr):
    if lib is None or raw_ptr is None:
        return
    tok = _raw_ptr_to_deferred_token(raw_ptr)
    if tok is None:
        return
    _DEFERRED_RAW_C_DESTROYS.append((lib, fn_name, tok))


def _drain_deferred_raw_c_destroys():
    """Execute queued non-blocking native C++ teardowns outside GC and locks."""
    for scanner in tuple(_DEFERRED_RETIRE_SCANNERS):
        try:
            scanner()
        except Exception:  # noqa: BLE001
            pass
    drained = 0
    while True:
        try:
            lib, fn_name, tok = _DEFERRED_RAW_C_DESTROYS.popleft()
        except IndexError:
            break
        fn = getattr(lib, fn_name, None)
        if callable(fn):
            arg = ctypes.c_void_p(tok) if isinstance(tok, int) and not isinstance(tok, bool) else tok
            try:
                fn(arg)
            except Exception:  # noqa: BLE001
                pass
        drained += 1
    return drained


def _restore_pending_discards(items):
    if not items:
        return
    cur = getattr(_THREAD_DESTROY_STATE, "pending_discards", None)
    if cur is None:
        _THREAD_DESTROY_STATE.pending_discards = list(items)
    else:
        cur.extend(items)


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
    work = list(items)
    idx = 0
    try:
        with _PENDING_OWNERS_LOCK:
            if _PENDING_SNAPSHOT_STACK:
                _DEFERRED_PENDING_DISCARDS.extend(work)
                return
            for idx, handle in enumerate(work):
                if not getattr(handle, "_reference_audio_pending", False):
                    _REFERENCE_AUDIO_PENDING_OWNERS.discard(handle)
    except BaseException:
        _restore_pending_discards(work[idx:])
        raise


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
_ENV_CONFIG_PATH = "QF_CONFIG_PATH"
_ENV_KEYFILE_OVERRIDE = "QF_NATIVE_KEYFILE"
_ENV_KERNEL_PLUGIN_DIR = "QF_KERNEL_PLUGIN_DIR"
_ENV_ALLOW_UNVERIFIED_TOOLCHAIN = "QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN"
_ENV_AUTO_UPDATE = "QF_AUTO_UPDATE"
_ENV_ENGINE_BASE_URL = "QF_ENGINE_BASE_URL"
_ENV_ALLOW_PRIVATE_MIRROR = "QF_ALLOW_PRIVATE_MIRROR"
_ENV_ENGINE_MIRROR = "QF_ENGINE_MIRROR"
_ENV_OFFLINE_MANIFEST = "QF_ENGINE_OFFLINE_MANIFEST"
_ENV_LICENSE_PATH = "QF_LICENSE_PATH"
_TARGET_ENGINE_VERSION = "0.0.31"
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
_MIN_ENGINE_VERSION_V030 = (0, 0, 30)
_MIN_ENGINE_VERSION_V031 = (0, 0, 31)
_MIN_ENGINE_VERSION_CFG_CONTEXT_PAIRS = (0, 0, 30)
_MAX_CFG_CONTEXT_PAIRS = 64
_CFG_PAIR_KEY_BASE = 1 << 20
_LEGACY_PLACEHOLDER_VERSION = (0, 0, 0)
_STRICT_RUNTIME_VERSION_RE = re.compile(
    r"^(?:quantfunc\s+)?v?(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9._-]+)?$"
)
_COND_SELECT_SESSION_KEYS = ("text_keep_plan", "step_ref_keep_masks", "cond_select_schedule")
_VALID_LORA_SCOPES = frozenset(("auto", "all", "ref_only", "ref_visual_only", "ref_audio_only"))


def library_identity(lib):
    """Loaded image identity, not its filename (load_lib retains the CDLL)."""
    handle = getattr(lib, "_handle", None)
    return ("dso", int(handle)) if handle is not None else ("library", lib)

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
_ENV_HOST_RESERVED_VRAM_MB = "QF_HOST_RESERVED_VRAM_MB"
_ENV_HOST_RESERVED_VRAM_EXPLICIT = "QF_HOST_RESERVED_VRAM_EXPLICIT"
_ENGINE_MANIFEST_REL_PATH = os.path.join("configs", "engine_manifest.json")
_ENGINE_PLATFORMS = {
    "linux": {"key": "linux", "arches": ("x86_64",), "kernel": True,
              "hosts": {13: "libquantfunc.so", 12: "libquantfunc-12.so"}},
    "windows": {"key": "win32", "arches": ("AMD64",), "kernel": True,
                "hosts": {13: "quantfunc.dll", 12: "quantfunc-12.dll"}},
}
_ENGINE_VERSION_RE = re.compile(r"\d+\.\d+\.\d+")
_ENGINE_PAIR_RE = re.compile(r"(\d+\.\d+\.\d+)-([a-z][a-z0-9_]{0,31})-cu(\d+)")
_ENGINE_PLUGIN_VERSION_FILE = "version.json"

_ENGINE_STATUS = {"state": "idle", "detail": ""}
_ENGINE_STATUS_LOCK = threading.Lock()


class EngineNotInstallable(RuntimeError):
    """This machine cannot take a published PC Engine build."""


def _version_key(v):
    return tuple(int(x) for x in v.split("."))


class _LinkMap(ctypes.Structure):
    _fields_ = [("l_addr", ctypes.c_void_p), ("l_name", ctypes.c_char_p)]


def _enc(s):
    return s.encode("utf-8") if isinstance(s, str) else s


def _resolve_keyfile_override_env():
    """Return configured config file override (QF_CONFIG_PATH > QF_NATIVE_KEYFILE > '')."""
    for env_name in (_ENV_CONFIG_PATH, _ENV_KEYFILE_OVERRIDE):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return ""
