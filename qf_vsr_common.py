"""Shared ComfyUI VSR utilities: ABI v17 C-API bindings, safe .ckpt/.pth conversion,
tile/frame planning, batched GPU / streaming color_fix, RGBA/AUDIO preservation, and multi-GPU guards.

Zero hardcoded model geometry constants at module or class scope (reads from
``configs/<family>/qf_native.json`` and returns ABI/safety constants via factories).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from contextvars import ContextVar
import ctypes
import hashlib
import json
import math
import os
import secrets
import stat
import struct
import sys
import threading
from types import SimpleNamespace
from typing import Any, NamedTuple
import zipfile

if __package__:
    from . import qf_capi as _qf_capi
    from . import qf_engine as _qfe
    from . import qf_file_hints as _qfh
    from . import qf_multigpu as _qmg
else:
    import qf_capi as _qf_capi
    import qf_engine as _qfe
    import qf_file_hints as _qfh
    import qf_multigpu as _qmg

try:
    import folder_paths as _default_folder_paths
except Exception:  # noqa: BLE001
    _default_folder_paths = None

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIGS_DIR = os.path.join(_PLUGIN_DIR, "configs")
_FALLBACK_LOADER_API_KEY: ContextVar[str | None] = ContextVar("quantfunc_vsr_loader_api_key", default=None)

VALID_ATTENTION_BACKENDS: tuple[str, ...] = ("auto", "int8", "i4xi8", "int4", "fp16")
_ATTENTION_BACKEND_ALIASES: dict[str, str] = {
    "int4_pv8": "i4xi8",
    "sage": "int8",
    "fp16_native": "fp16",
    "native": "fp16",
    "flash": "fp16",
}
VALID_VSR_ARCHES: tuple[str, ...] = ("seedvr2", "relayvsr", "flashvsr")
VAE_CREATE_CONFIG_ALLOWLIST: frozenset[str] = frozenset({
    "vae_arch",
    "compute_dtype",
    "attention_mode",
    "offload_mode",
    "pinned_memory",
    "vram_budget_mb",
    "max_batch",
    "sparse_top_p",
    "sparse_keep_min",
    "sparse_keep_max",
    "temporal_mode",
    "latents_mean",
    "latents_std",
    "pixel_mean",
    "pixel_std",
    "parallel",
    "upscale_factor",
})
VALID_OFFLOAD_MODES: tuple[str, ...] = ("auto", "resident", "block_offload")
VALID_COLOR_MODES: tuple[str, ...] = ("none", "wavelet", "lab", "oklab", "adain")
VALID_FLASH_MODES: tuple[str, ...] = ("tiny_long", "tiny", "full")
VALID_LQ_PROJ_MODES: tuple[str, ...] = ("causal", "buffer")
_WRAPPER_STATE_DICT_KEYS: frozenset[str] = frozenset({"state_dict", "model"})
_ENV_VSR_CACHE_DIR = "QF_VSR_CACHE_DIR"
_EMBEDDED_SENTINEL = "embedded"


class _VsrLimits(NamedTuple):
    max_legacy_ckpt_bytes: int
    max_unpacked_bytes: int
    max_safetensors_header_bytes: int
    max_planned_tiles: int
    min_resolution: int
    max_resolution: int
    max_frames: int
    max_vram_budget_mb: int
    default_vram_budget_bytes: int
    min_engine_version: tuple[int, int, int]
    file_attribute_reparse_point: int
    cache_key_hex_len: int
    cache_dir_mode: int
    max_tile_index: int
    max_wavelet_levels: int
    low_vram_threshold_bytes: int
    gpu_blend_min_bytes: int
    gpu_blend_max_bytes: int
    gpu_blend_vram_ratio: float
    t4_mid_vram_unload_bytes: int
    gpu_blend_min_vram_bytes: int
    gpu_blend_free_headroom_bytes: int
    color_fix_max_elements: int
    color_fix_batch_elem_cap: int
    color_fix_batch_max_bytes: int
    max_pos_emb_bytes: int


def vsr_limits() -> _VsrLimits:
    """Return bounded security, ABI, and DoS limits without module-level numeric globals."""
    return _VsrLimits(
        max_legacy_ckpt_bytes=2 * 1024 * 1024 * 1024,
        max_unpacked_bytes=4 * 1024 * 1024 * 1024,
        max_safetensors_header_bytes=128 * 1024 * 1024,
        max_planned_tiles=4096,
        min_resolution=16,
        max_resolution=16384,
        max_frames=65536,
        max_vram_budget_mb=(1 << 44) - 1,
        default_vram_budget_bytes=16 * 1024 * 1024 * 1024,
        min_engine_version=(0, 0, 28),
        file_attribute_reparse_point=0x0400,
        cache_key_hex_len=24,
        cache_dir_mode=0o700,
        max_tile_index=4096,
        max_wavelet_levels=8,
        low_vram_threshold_bytes=7 * 1024 * 1024 * 1024,
        gpu_blend_min_bytes=256 * 1024 * 1024,
        gpu_blend_max_bytes=2 * 1024 * 1024 * 1024,
        gpu_blend_vram_ratio=0.25,
        t4_mid_vram_unload_bytes=18 * 1024 * 1024 * 1024,
        gpu_blend_min_vram_bytes=20 * 1024 * 1024 * 1024,
        gpu_blend_free_headroom_bytes=4 * 1024 * 1024 * 1024,
        color_fix_max_elements=_qf_capi.QF_VSR_POST_MAX_ELEMENTS,
        color_fix_batch_elem_cap=48 * 1024 * 1024,
        color_fix_batch_max_bytes=192 * 1024 * 1024,
        max_pos_emb_bytes=16 * 1024 * 1024,
    )


class _VsrAbi(NamedTuple):
    step_flag_cond_is_host: int
    step_flag_reset_cache: int
    step_flag_use_neg_cond: int
    step_flags_known_mask: int
    vae_cond_flag_is_host: int
    vae_cond_flag_reset_stream_mem: int
    vae_cond_flag_stream_continue: int
    vae_cond_flags_known_mask: int
    color_none: int
    color_wavelet: int
    color_lab: int
    color_oklab: int
    color_adain: int
    color_flag_src_is_host: int
    color_flag_ref_is_host: int
    color_flag_dst_is_host: int
    color_flag_layout_bthwc: int
    color_flags_known_mask: int
    tile_flag_enable_rank_shard: int
    tile_flags_known_mask: int
    attn_cap_window_2d3d: int
    attn_cap_fp16_compact_sparse: int


def vsr_abi() -> _VsrAbi:
    """Return ABI v17 flag constants matching include/qf_capi.h verbatim via qf_capi."""
    return _VsrAbi(
        step_flag_cond_is_host=_qf_capi.QF_VSR_STEP_FLAG_COND_IS_HOST,
        step_flag_reset_cache=_qf_capi.QF_VSR_STEP_FLAG_RESET_CACHE,
        step_flag_use_neg_cond=_qf_capi.QF_VSR_STEP_FLAG_USE_NEG_COND,
        step_flags_known_mask=_qf_capi.QF_VSR_STEP_FLAGS_KNOWN_MASK,
        vae_cond_flag_is_host=_qf_capi.QF_VAE_COND_FLAG_IS_HOST,
        vae_cond_flag_reset_stream_mem=_qf_capi.QF_VAE_COND_FLAG_RESET_STREAM_MEM,
        vae_cond_flag_stream_continue=_qf_capi.QF_VAE_COND_FLAG_STREAM_CONTINUE,
        vae_cond_flags_known_mask=_qf_capi.QF_VAE_COND_FLAGS_KNOWN_MASK,
        color_none=_qf_capi.QF_VSR_COLOR_NONE,
        color_wavelet=_qf_capi.QF_VSR_COLOR_WAVELET,
        color_lab=_qf_capi.QF_VSR_COLOR_LAB,
        color_oklab=_qf_capi.QF_VSR_COLOR_OKLAB,
        color_adain=_qf_capi.QF_VSR_COLOR_ADAIN,
        color_flag_src_is_host=_qf_capi.QF_VSR_COLOR_FLAG_SRC_IS_HOST,
        color_flag_ref_is_host=_qf_capi.QF_VSR_COLOR_FLAG_REF_IS_HOST,
        color_flag_dst_is_host=_qf_capi.QF_VSR_COLOR_FLAG_DST_IS_HOST,
        color_flag_layout_bthwc=_qf_capi.QF_VSR_COLOR_FLAG_LAYOUT_BTHWC,
        color_flags_known_mask=_qf_capi.QF_VSR_COLOR_FLAGS_KNOWN_MASK,
        tile_flag_enable_rank_shard=_qf_capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD,
        tile_flags_known_mask=_qf_capi.QF_UPSCALE_TILE_FLAGS_KNOWN_MASK,
        attn_cap_window_2d3d=1 << 13,
        attn_cap_fp16_compact_sparse=1 << 18,
    )


def color_mode_to_enum(mode: str) -> int:
    """Convert string color correction mode to qf_vsr_color_mode_t enum."""
    if not isinstance(mode, str):
        raise ValueError(f"color_fix mode must be a string, got {type(mode).__name__}")
    norm = mode.strip().lower()
    abi = vsr_abi()
    mapping = {
        "none": abi.color_none,
        "wavelet": abi.color_wavelet,
        "lab": abi.color_lab,
        "oklab": abi.color_oklab,
        "adain": abi.color_adain,
    }
    if norm not in mapping:
        raise ValueError(f"Unsupported color_fix mode {mode!r}; expected one of {VALID_COLOR_MODES}")
    return mapping[norm]


# ── ABI v17 ctypes Structs (#75..#82, re-exported from qf_capi) ──────────────

_DIM5 = ctypes.c_int32 * len((0, 0, 0, 0, 0))

QFStepVsrParams = _qf_capi.QFStepVsrParams
QFVaeDecodeCondParams = _qf_capi.QFVaeDecodeCondParams
QFVsrColorFixParams = _qf_capi.QFVsrColorFixParams
QFUpscaleTileRect = _qf_capi.QFUpscaleTileRect
QFUpscaleTilePlanParams = _qf_capi.QFUpscaleTilePlanParams


def align_up(value: int, multiple: int) -> int:
    """Round ``value`` upward to the nearest positive multiple of ``multiple``."""
    mult = int(multiple)
    if mult <= 0:
        raise ValueError(f"align multiple must be positive, got {multiple!r}")
    return ((int(value) + mult - 1) // mult) * mult


def parse_upscale_factor(
    value: Any,
    supported: Sequence[int],
    *,
    family_label: str = "VSR",
) -> int:
    """Parse integer or string upscale factor (e.g. '4' or 'x4') against supported scales."""
    allowed = tuple(int(s) for s in supported)
    if isinstance(value, bool):
        raise ValueError(f"upscale_factor must be one of {allowed}, got {value!r}")
    if isinstance(value, str):
        raw = value.strip().lower().lstrip("x")
        if not raw.isdigit():
            raise ValueError(f"upscale_factor must be one of {allowed}, got {value!r}")
        scale = int(raw)
    elif isinstance(value, int):
        scale = int(value)
    else:
        raise ValueError(f"upscale_factor must be one of {allowed}, got {value!r}")
    if scale not in allowed:
        raise ValueError(f"{family_label} supports upscale_factor in {allowed}, got {value!r}")
    return scale


def _bind_vsr_core_signatures(lib: Any) -> None:
    """Best-effort ctypes binding for core session/create/destroy/VAE functions on native or mock ``lib``."""
    _v = ctypes.c_void_p
    sigs = (
        ("qf_version", ctypes.c_char_p, []),
        ("qf_last_error", ctypes.c_char_p, []),
        ("qf_device_query_caps", ctypes.c_int, [ctypes.c_int32, ctypes.POINTER(_qf_capi.QFDeviceCaps)]),
        ("qf_default_xfm_create_params", _qf_capi.QFXfmCreateParams, []),
        ("qf_xfm_create", ctypes.c_int, [ctypes.POINTER(_qf_capi.QFXfmCreateParams), ctypes.POINTER(_v)]),
        ("qf_xfm_destroy", None, [_v]),
        ("qf_xfm_unload_vram", ctypes.c_int, [_v, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]),
        ("qf_default_session_begin_params", _qf_capi.QFSessionBeginParams, []),
        ("qf_xfm_session_begin", ctypes.c_int, [_v, ctypes.POINTER(_qf_capi.QFSessionBeginParams), ctypes.POINTER(_v)]),
        ("qf_xfm_session_end", ctypes.c_int, [_v]),
        ("qf_default_vae_decode_params", _qf_capi.QFVaeDecodeParams, []),
        (
            "qf_vae_query_output_shape",
            ctypes.c_int,
            [_v, ctypes.POINTER(_qf_capi.QFVaeDecodeParams), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)],
        ),
        ("qf_vae_decode", ctypes.c_int, [_v, ctypes.POINTER(_qf_capi.QFVaeDecodeParams)]),
        ("qf_default_vae_encode_params", _qf_capi.QFVaeEncodeParams, []),
        ("qf_vae_has_encoder", ctypes.c_int, [_v, ctypes.POINTER(ctypes.c_int32)]),
        (
            "qf_vae_query_encode_output_shape",
            ctypes.c_int,
            [_v, ctypes.POINTER(_qf_capi.QFVaeEncodeParams), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)],
        ),
        ("qf_vae_encode", ctypes.c_int, [_v, ctypes.POINTER(_qf_capi.QFVaeEncodeParams)]),
    )
    for name, restype, argtypes in sigs:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            continue
        if isinstance(fn, ctypes._CFuncPtr):  # noqa: SLF001
            fn.restype = restype
            fn.argtypes = argtypes


def bind_vsr_capi(lib: Any) -> bool:
    """Bind optional ABI v17 VSR C-API symbols (#75..#82) via qf_capi without breaking older libs."""
    if lib is None:
        return False
    _bind_vsr_core_signatures(lib)
    return bool(_qf_capi.bind_optional_signatures(lib, _qf_capi._OPTIONAL_VSR_CAPI_SIGNATURES))


def has_vsr_capi(lib: Any) -> bool:
    """Return True if all 8 ABI v17 VSR symbols (#75..#82) are available on ``lib``."""
    return bind_vsr_capi(lib)


def _ptr_identity(ptr: Any) -> int:
    """Return a deterministic integer identity for a ctypes handle, integer, or mock object."""
    raw = getattr(ptr, "value", ptr)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return int(raw)
    return id(ptr)


def _device_key(dev: Any) -> tuple[str | None, int | None]:
    """Normalize torch.device or lightweight stub device to ``(type, index)`` for safe comparison."""
    dev_type = getattr(dev, "type", None)
    dev_idx = getattr(dev, "index", None)
    if dev_type == "cuda" and dev_idx is None:
        dev_idx = 0
    return (dev_type, int(dev_idx) if dev_idx is not None else None)


def _make_cuda_device(torch_mod: Any, dev_id: int) -> Any:
    """Construct a CUDA device descriptor compatible with both torch and lightweight test shims."""
    dev_fn = getattr(torch_mod, "device", None)
    if callable(dev_fn):
        return dev_fn("cuda", int(dev_id))
    return SimpleNamespace(type="cuda", index=int(dev_id))


def _release_handle_vram_best_effort(
    lib: Any,
    handle_ptr: Any,
    *,
    attr_name: str,
    fn_name: str,
) -> int:
    """Release handle VRAM/workspace via ``qf_*_unload_vram(QF_UINT64_MAX)`` best-effort."""
    if lib is None or handle_ptr is None:
        return 0
    raw_handle = getattr(handle_ptr, attr_name, handle_ptr)
    if raw_handle is None:
        return 0
    unload_fn = getattr(lib, fn_name, None)
    if not callable(unload_fn):
        return 0
    if isinstance(unload_fn, ctypes._CFuncPtr) and not unload_fn.argtypes:  # noqa: SLF001
        unload_fn.restype = ctypes.c_int
        unload_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
    freed = ctypes.c_uint64(0)
    req_bytes = int(getattr(_qf_capi, "QF_UINT64_MAX", (1 << 64) - 1))
    st = int(unload_fn(raw_handle, req_bytes, ctypes.byref(freed)))
    if st != _qf_capi.QF_OK:
        return 0
    return int(freed.value)


def _release_xfm_workspace_best_effort(lib: Any, xfm_ptr: Any) -> int:
    """Release DiT transient workspace buffers via ``qf_xfm_unload_vram(QF_UINT64_MAX)`` without weight eviction."""
    return _release_handle_vram_best_effort(
        lib, xfm_ptr, attr_name="xfm", fn_name="qf_xfm_unload_vram"
    )


def _release_vae_vram_best_effort(lib: Any, vae_ptr: Any) -> int:
    """Unload cached native VAE GPU weights/buffers via ``qf_vae_unload_vram(QF_UINT64_MAX)``."""
    return _release_handle_vram_best_effort(
        lib, vae_ptr, attr_name="vae", fn_name="qf_vae_unload_vram"
    )


def _probe_total_vram_bytes(
    *,
    lib: Any = None,
    device_id: int | None = None,
    torch_mod: Any = None,
    input_device: Any = None,
) -> int:
    """Best-effort query of GPU total VRAM bytes (returns 0 on pure-CPU mocks without real GPU info)."""
    if isinstance(device_id, int) and not isinstance(device_id, bool) and device_id >= 0:
        eff_id = int(device_id)
    elif getattr(input_device, "type", None) == "cuda" and getattr(input_device, "index", None) is not None:
        eff_id = int(input_device.index)
    else:
        eff_id = 0
    if lib is not None and callable(getattr(lib, "qf_device_query_caps", None)):
        try:
            caps = _qfe.query_device_caps(lib, eff_id)
            total = int(getattr(caps, "total_vram_bytes", 0) or 0)
            if total > 0:
                return total
        except Exception:  # noqa: BLE001
            pass
    allow_cuda_probe = (
        isinstance(lib, ctypes.CDLL)
        or bool(getattr(lib, "_qf_requires_device_ptrs", False))
        or getattr(input_device, "type", None) == "cuda"
    )
    if allow_cuda_probe and torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        is_avail = getattr(cuda_mod, "is_available", None)
        if cuda_mod is not None and callable(is_avail):
            try:
                if is_avail():
                    mem_info = getattr(cuda_mod, "mem_get_info", None)
                    if callable(mem_info):
                        _free, total = mem_info(eff_id)
                        if int(total) > 0:
                            return int(total)
            except Exception:  # noqa: BLE001
                pass
    return 0


def _probe_free_vram_bytes(
    *,
    lib: Any = None,
    device_id: int | None = None,
    torch_mod: Any = None,
    input_device: Any = None,
) -> int:
    """Best-effort query of GPU free VRAM bytes (returns 0 on pure-CPU mocks)."""
    if isinstance(device_id, int) and not isinstance(device_id, bool) and device_id >= 0:
        eff_id = int(device_id)
    elif getattr(input_device, "type", None) == "cuda" and getattr(input_device, "index", None) is not None:
        eff_id = int(input_device.index)
    else:
        eff_id = 0
    if lib is not None and callable(getattr(lib, "qf_device_query_caps", None)):
        try:
            caps = _qfe.query_device_caps(lib, eff_id)
            free_b = int(getattr(caps, "free_vram_bytes", 0) or 0)
            if free_b > 0:
                return free_b
        except Exception:  # noqa: BLE001
            pass
    allow_cuda_probe = (
        isinstance(lib, ctypes.CDLL)
        or bool(getattr(lib, "_qf_requires_device_ptrs", False))
        or getattr(input_device, "type", None) == "cuda"
    )
    if allow_cuda_probe and torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        is_avail = getattr(cuda_mod, "is_available", None)
        if cuda_mod is not None and callable(is_avail):
            try:
                if is_avail():
                    mem_info = getattr(cuda_mod, "mem_get_info", None)
                    if callable(mem_info):
                        free_b, _total_b = mem_info(eff_id)
                        if int(free_b) > 0:
                            return int(free_b)
            except Exception:  # noqa: BLE001
                pass
    return 0


def _cuda_empty_cache_best_effort(torch_mod: Any, device: Any = None) -> None:
    """Release idle PyTorch CUDA allocator blocks back to the CUDA driver when available."""
    if torch_mod is None:
        return
    if device is not None and getattr(device, "type", None) != "cuda":
        return
    cuda_mod = getattr(torch_mod, "cuda", None)
    is_avail = getattr(cuda_mod, "is_available", None)
    empty_fn = getattr(cuda_mod, "empty_cache", None)
    if cuda_mod is None or not callable(is_avail) or not callable(empty_fn):
        return
    try:
        if is_avail():
            empty_fn()
    except Exception:  # noqa: BLE001
        pass


def _resolve_effective_vram_budget_bytes(
    vram_budget_mb: int,
    *,
    lib: Any = None,
    device_id: int | None = None,
    torch_mod: Any = None,
    input_device: Any = None,
    default_bytes: int | None = None,
) -> int:
    """Resolve effective VRAM budget cap combining explicit MiB setting and physical device VRAM."""
    lim = vsr_limits()
    explicit_bytes = int(vram_budget_mb) * 1024 * 1024 if int(vram_budget_mb) > 0 else 0
    phys_total = _probe_total_vram_bytes(
        lib=lib,
        device_id=device_id,
        torch_mod=torch_mod,
        input_device=input_device,
    )
    if explicit_bytes > 0 and phys_total > 0:
        return min(explicit_bytes, phys_total)
    if explicit_bytes > 0:
        return explicit_bytes
    if phys_total > 0:
        return phys_total
    return int(default_bytes) if default_bytes is not None else lim.default_vram_budget_bytes


def _is_low_vram_budget(vram_budget_bytes: int) -> bool:
    """Return True when effective VRAM budget falls within the 6 GB low-VRAM tier (<= 7 GiB)."""
    lim = vsr_limits()
    return 0 < int(vram_budget_bytes) <= lim.low_vram_threshold_bytes


class _VsrSessionScopeState:
    """Thread-local hoisted DiT session state shared across VSR/PSSR tiles and chunks."""

    __slots__ = (
        "max_tile_w",
        "max_tile_h",
        "low_vram_mode",
        "prefer_gpu_output",
        "active_key",
        "active_lib",
        "active_xfm_ptr",
        "active_sess_ptr",
        "active_sess_end_fn",
        "deferred_unload_targets",
        "hoist_flashvsr_low_vram",
    )

    def __init__(
        self,
        max_tile_w: int,
        max_tile_h: int,
        low_vram_mode: bool,
        hoist_flashvsr_low_vram: bool = True,
    ) -> None:
        self.max_tile_w = max(0, int(max_tile_w))
        self.max_tile_h = max(0, int(max_tile_h))
        self.low_vram_mode = bool(low_vram_mode)
        self.prefer_gpu_output = False
        self.active_key: tuple[Any, ...] | None = None
        self.active_lib: Any = None
        self.active_xfm_ptr: Any = None
        self.active_sess_ptr: Any = None
        self.active_sess_end_fn: Any = None
        self.deferred_unload_targets: list[tuple[Any, Any]] = []
        self.hoist_flashvsr_low_vram = bool(hoist_flashvsr_low_vram)


_VSR_SESSION_TLS = threading.local()


def _current_vsr_session_scope() -> _VsrSessionScopeState | None:
    """Return active thread-local VSR session scope, or None outside a scope."""
    return getattr(_VSR_SESSION_TLS, "scope", None)


def _close_scope_session(scope: _VsrSessionScopeState, *, suppress_errors: bool) -> None:
    """Close any currently open hoisted DiT session inside ``scope`` without double-closing."""
    sess_ptr = scope.active_sess_ptr
    end_fn = scope.active_sess_end_fn
    lib = scope.active_lib
    scope.active_key = None
    scope.active_lib = None
    scope.active_xfm_ptr = None
    scope.active_sess_ptr = None
    scope.active_sess_end_fn = None
    if sess_ptr is None or not callable(end_fn):
        return
    st_end = int(end_fn(sess_ptr))
    if st_end != _qf_capi.QF_OK and not suppress_errors:
        raise RuntimeError(_format_capi_error(lib, "qf_xfm_session_end", st_end))


def _acquire_or_reuse_vsr_session(
    lib: Any,
    *,
    xfm_ptr: Any,
    bp: Any,
    reuse_key: tuple[Any, ...],
    allow_hoist: bool = True,
) -> tuple[Any, bool]:
    """Acquire or reuse a hoisted DiT session from the active scope, or open a standalone one.

    Returns ``(sess_ptr_value, owns_session)``. When ``owns_session`` is True, the caller must
    invoke ``qf_xfm_session_end(sess_ptr_value)`` in a ``finally`` block.
    """
    sess_begin_fn = getattr(lib, "qf_xfm_session_begin", None)
    sess_end_fn = getattr(lib, "qf_xfm_session_end", None)
    if not callable(sess_begin_fn) or not callable(sess_end_fn):
        raise RuntimeError(
            "QuantFunc native runtime must expose qf_xfm_session_begin and qf_xfm_session_end"
        )
    scope = _current_vsr_session_scope()
    if scope is not None and allow_hoist:
        if scope.active_sess_ptr is not None and scope.active_key == reuse_key:
            return scope.active_sess_ptr, False
        if scope.active_sess_ptr is not None:
            _close_scope_session(scope, suppress_errors=False)
        bp.width = max(int(scope.max_tile_w), int(bp.width))
        bp.height = max(int(scope.max_tile_h), int(bp.height))
        sess_ptr = ctypes.c_void_p()
        st_begin = int(sess_begin_fn(xfm_ptr, ctypes.byref(bp), ctypes.byref(sess_ptr)))
        if st_begin != _qf_capi.QF_OK or not sess_ptr.value:
            raise RuntimeError(_format_capi_error(lib, "qf_xfm_session_begin", st_begin))
        scope.active_key = reuse_key
        scope.active_lib = lib
        scope.active_xfm_ptr = xfm_ptr
        scope.active_sess_ptr = sess_ptr.value
        scope.active_sess_end_fn = sess_end_fn
        return sess_ptr.value, False

    if scope is not None and scope.active_sess_ptr is not None:
        _close_scope_session(scope, suppress_errors=False)
    sess_ptr = ctypes.c_void_p()
    st_begin = int(sess_begin_fn(xfm_ptr, ctypes.byref(bp), ctypes.byref(sess_ptr)))
    if st_begin != _qf_capi.QF_OK or not sess_ptr.value:
        raise RuntimeError(_format_capi_error(lib, "qf_xfm_session_begin", st_begin))
    return sess_ptr.value, True


@contextlib.contextmanager
def vsr_session_scope(
    max_tile_w: int = 0,
    max_tile_h: int = 0,
    low_vram_mode: bool = False,
    hoist_flashvsr_low_vram: bool = True,
) -> Iterator[_VsrSessionScopeState]:
    """Hoist DiT ``qf_xfm_session_begin``/``end`` across tiles and chunks with exception-safe cleanup."""
    outer = _current_vsr_session_scope()
    if outer is not None:
        prev_w = outer.max_tile_w
        prev_h = outer.max_tile_h
        prev_low = outer.low_vram_mode
        prev_hoist = outer.hoist_flashvsr_low_vram
        outer.max_tile_w = max(prev_w, max(0, int(max_tile_w)))
        outer.max_tile_h = max(prev_h, max(0, int(max_tile_h)))
        outer.low_vram_mode = bool(prev_low or low_vram_mode)
        outer.hoist_flashvsr_low_vram = bool(prev_hoist and hoist_flashvsr_low_vram)
        try:
            yield outer
        finally:
            outer.max_tile_w = prev_w
            outer.max_tile_h = prev_h
            outer.low_vram_mode = prev_low
            outer.hoist_flashvsr_low_vram = prev_hoist
        return

    scope = _VsrSessionScopeState(
        max_tile_w,
        max_tile_h,
        low_vram_mode,
        hoist_flashvsr_low_vram=hoist_flashvsr_low_vram,
    )
    _VSR_SESSION_TLS.scope = scope
    body_ok = False
    try:
        yield scope
        body_ok = True
    finally:
        _VSR_SESSION_TLS.scope = None
        try:
            _close_scope_session(scope, suppress_errors=not body_ok)
        finally:
            if scope.low_vram_mode and scope.deferred_unload_targets:
                seen_targets: set[tuple[int, int]] = set()
                for tgt_lib, tgt_xfm in scope.deferred_unload_targets:
                    tid = (id(tgt_lib), _ptr_identity(tgt_xfm))
                    if tid in seen_targets:
                        continue
                    seen_targets.add(tid)
                    _release_xfm_workspace_best_effort(tgt_lib, tgt_xfm)
                scope.deferred_unload_targets.clear()


def assert_vsr_engine_version(lib: Any) -> None:
    """Fail-closed unless ``lib`` meets >= 0.0.28 and exposes VSR ABI v17 symbols."""
    min_ver = vsr_limits().min_engine_version
    parsed = _qfe.engine_version_tuple(lib)
    if parsed is None or parsed < min_ver:
        raw_ver = None
        if lib is not None and callable(getattr(lib, "qf_version", None)):
            try:
                raw_ver = lib.qf_version()
            except Exception:  # noqa: BLE001
                raw_ver = None
        raise RuntimeError(
            f"QuantFunc VSR requires QuantFunc Engine >= {'.'.join(str(x) for x in min_ver)}, "
            f"found {raw_ver!r}."
        )
    if not has_vsr_capi(lib):
        raise RuntimeError(
            "Loaded QuantFunc Engine library is missing VSR ABI v17 symbols (#75..#82). "
            "Please update QuantFunc Engine to >= 0.0.28."
        )


# ── Manifest, Loader Auth & Option Validation ────────────────────────────────


def load_vsr_manifest(family: str) -> dict[str, Any]:
    """Load ``configs/<family>/qf_native.json`` as the single source of truth for VSR geometry."""
    path = os.path.join(_CONFIGS_DIR, family, "qf_native.json")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or doc.get("family") != family:
        raise RuntimeError(f"Invalid VSR config manifest at {path}")
    return doc


def get_qfmp_module() -> Any:
    """Return the active qf_modelpatcher module (or pure-Python fallback ContextVar namespace)."""
    candidates = []
    if __package__:
        candidates.append(f"{__package__}.qf_modelpatcher")
    candidates.append("qf_modelpatcher")
    for mod_name in candidates:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "LOADER_API_KEY"):
            return mod
    if __package__:
        try:
            from . import qf_modelpatcher as qfmp  # noqa: PLC0415

            return qfmp
        except Exception:  # noqa: BLE001
            pass
    return SimpleNamespace(LOADER_API_KEY=_FALLBACK_LOADER_API_KEY)


def normalize_attention_backend(value: Any) -> str:
    """Validate and normalize attention backend dial."""
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise ValueError(f"attention_backend must be a string, got {type(value).__name__}")
    raw = value.strip().lower()
    if not raw:
        return "auto"
    mapped = _ATTENTION_BACKEND_ALIASES.get(raw, raw)
    if mapped not in VALID_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unsupported attention_backend {value!r}; expected one of {VALID_ATTENTION_BACKENDS}"
        )
    return mapped


def validate_offload_mode(offload_mode: Any) -> str:
    """Validate offload_mode dial."""
    if not isinstance(offload_mode, str) or offload_mode not in VALID_OFFLOAD_MODES:
        raise ValueError(
            f"offload_mode must be one of {VALID_OFFLOAD_MODES}, got {offload_mode!r}"
        )
    return offload_mode


def validate_vram_budget_mb(vram_budget_mb: Any) -> int:
    """Validate non-negative integer VRAM budget in MiB."""
    lim = vsr_limits()
    if isinstance(vram_budget_mb, bool) or not isinstance(vram_budget_mb, int):
        raise ValueError(f"vram_budget_mb must be an integer, got {vram_budget_mb!r}")
    if vram_budget_mb < 0 or vram_budget_mb > lim.max_vram_budget_mb:
        raise ValueError(
            f"vram_budget_mb must be in [0, {lim.max_vram_budget_mb}], got {vram_budget_mb!r}"
        )
    return int(vram_budget_mb)


def validate_finite_range(
    value: Any,
    name: str,
    lo: float,
    hi: float,
    *,
    strict_lo: bool = False,
) -> float:
    """Validate finite numeric value in [lo, hi] or (lo, hi]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    in_range = (lo < fval <= hi) if strict_lo else (lo <= fval <= hi)
    if not in_range:
        bracket = "(" if strict_lo else "["
        raise ValueError(f"{name} must be in {bracket}{lo}, {hi}], got {value!r}")
    return fval


def validate_tile_params(tile_size: Any, tile_overlap: Any, *, align_multiple: int) -> tuple[int, int]:
    """Validate spatial tile_size (0=auto or aligned >= align_multiple) and overlap <= tile_size // 2."""
    lim = vsr_limits()
    if isinstance(tile_size, bool) or not isinstance(tile_size, int):
        raise ValueError(f"tile_size must be an int, got {tile_size!r}")
    if isinstance(tile_overlap, bool) or not isinstance(tile_overlap, int):
        raise ValueError(f"tile_overlap must be an int, got {tile_overlap!r}")
    if tile_size < 0 or tile_size > lim.max_resolution:
        raise ValueError(f"tile_size={tile_size} must be 0 or in [{align_multiple}, {lim.max_resolution}]")
    if tile_size != 0:
        if tile_size < align_multiple or (tile_size % align_multiple) != 0:
            raise ValueError(
                f"tile_size={tile_size} must be 0 or a positive multiple of {align_multiple}"
            )
    if tile_overlap < 0:
        raise ValueError(f"tile_overlap must be >= 0, got {tile_overlap!r}")
    if tile_size > 0 and tile_overlap > tile_size // 2:
        raise ValueError(
            f"tile_overlap ({tile_overlap}) must be <= tile_size // 2 ({tile_size // 2})"
        )
    return int(tile_size), int(tile_overlap)


def normalize_vsr_parallel_config(
    parallel_config: Mapping[str, Any] | None,
    *,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    check_bounds: bool = True,
) -> dict[str, Any] | None:
    """Validate QF_PARALLEL_CONFIG for VSR (enforcing PAR_HETEROG_SM & Phase 1 ulysses_sp reject)."""
    if parallel_config is None:
        return None
    cfg = _qmg.normalize_parallel_config(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    if cfg.get("strategy") == "ulysses_sp":
        raise ValueError(
            "VSR_PAR_ULYSSES_UNSUP: strategy='ulysses_sp' is unsupported for VSR in Phase 1; "
            "use 'auto' (spatial tile / keyframe interval) or 'stage_split'."
        )
    return cfg


def build_vsr_parallel_create_payload(
    parallel_config: Mapping[str, Any] | None,
    *,
    role: str = "transformer",
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    check_bounds: bool = True,
) -> tuple[int, dict[str, Any] | None]:
    """Return ``(primary_device_id, create_parallel_payload_or_None)`` for VSR handles."""
    if parallel_config is None:
        return 0, None
    cfg = normalize_vsr_parallel_config(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    assert cfg is not None
    primary = _qmg.primary_device_id(cfg, default=0)
    payload = _qmg.build_engine_parallel_payload(
        cfg,
        role=role,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    return primary, payload


def _normalize_device_int_list(raw_devices: Any) -> list[int]:
    if isinstance(raw_devices, Sequence) and not isinstance(raw_devices, (str, bytes, bytearray)):
        out: list[int] = []
        for dev in raw_devices:
            if isinstance(dev, bool) or not isinstance(dev, int):
                return []
            out.append(int(dev))
        return out
    if isinstance(raw_devices, str):
        text = raw_devices.strip()
        if not text or text.lower() == "auto":
            return []
        parsed, _ = _qmg.parse_devices(text, check_bounds=False)
        return [int(d) for d in parsed]
    return []


def _canonical_parallel_payload(
    raw_cfg: Mapping[str, Any],
    devices: Sequence[int],
    strategy: str,
    *,
    role: str,
    sm_probe: Callable[[int], int | None] | None,
    device_count_probe: Callable[[], int | None] | None,
) -> dict[str, Any]:
    if len(devices) < 2:
        return {}
    try:
        _, created = _qmg.inject_parallel_into_create_config(
            None,
            raw_cfg,
            role=role,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            check_bounds=False,
            default_device_id=int(devices[0]),
        )
        payload = created.get("parallel")
        if isinstance(payload, Mapping):
            return dict(payload)
    except Exception:  # noqa: BLE001
        pass
    return {"devices": [int(d) for d in devices], "strategy": strategy}


def _inspect_upstream_parallel_state(
    upstream: Any,
    *,
    role: str = "transformer",
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
) -> tuple[list[int], str, int, dict[str, Any] | None, str | None]:
    """Inspect loaded parallel devices, strategy, primary device, payload, and API key from pipe or model."""
    up_devices: list[int] = []
    up_strategy = ""
    up_primary_raw: int | None = None
    up_payload: dict[str, Any] | None = None
    up_api_key: str | None = None
    raw_cfg: Mapping[str, Any] | None = None
    raw_par_devs: Any = None
    raw_par_strat: Any = None

    if isinstance(upstream, Mapping):
        cand_payload = upstream.get("parallel_payload")
        if cand_payload is None:
            cand_payload = upstream.get("parallel")
        if cand_payload is None and isinstance(upstream.get("create_config"), Mapping):
            cand_payload = upstream["create_config"].get("parallel")
        if isinstance(cand_payload, Mapping):
            up_payload = dict(cand_payload)
        cand_cfg = upstream.get("parallel_config")
        if isinstance(cand_cfg, Mapping):
            raw_cfg = cand_cfg
        up_primary_raw = upstream.get("primary_device_id")
        if up_primary_raw is None:
            up_primary_raw = upstream.get("primary_device")
        if up_primary_raw is None:
            xfm_ctx = upstream.get("_xfm_ctx")
            cand_did = getattr(xfm_ctx, "device_id", None)
            if isinstance(cand_did, int) and not isinstance(cand_did, bool):
                up_primary_raw = cand_did
        up_api_key = extract_pipe_api_key(upstream)
    elif upstream is not None:
        inner = getattr(upstream, "model", upstream)
        qf_handle = getattr(inner, "_qf", None)
        if qf_handle is None and inner is not upstream:
            qf_handle = getattr(upstream, "_qf", None)
        real_qf = getattr(qf_handle, "_real", None) if qf_handle is not None else None

        for obj in (qf_handle, real_qf, inner, upstream):
            cand_p = getattr(obj, "parallel", None) if obj is not None else None
            if isinstance(cand_p, Mapping):
                up_payload = dict(cand_p)
                break
        for obj, attr in (
            (inner, "_qf_parallel_cfg"),
            (upstream, "_qf_parallel_cfg"),
            (qf_handle, "parallel_config"),
            (real_qf, "parallel_config"),
            (inner, "parallel_config"),
            (upstream, "parallel_config"),
        ):
            cand_c = getattr(obj, attr, None) if obj is not None else None
            if isinstance(cand_c, Mapping):
                raw_cfg = cand_c
                break
        for obj in (qf_handle, real_qf, upstream):
            cand_d = getattr(obj, "parallel_devices", None) if obj is not None else None
            if cand_d is not None:
                raw_par_devs = cand_d
                break
        if raw_par_devs is None and callable(getattr(inner, "_parallel_devices", None)):
            raw_par_devs = inner._parallel_devices()
        for obj in (qf_handle, real_qf, upstream):
            cand_s = getattr(obj, "parallel_strategy", None) if obj is not None else None
            if cand_s:
                raw_par_strat = cand_s
                break
        if not raw_par_strat and callable(getattr(inner, "_parallel_strategy", None)):
            raw_par_strat = inner._parallel_strategy()

        load_dev = getattr(upstream, "load_device", None)
        inner_dev = getattr(inner, "device", None)
        for cand_did in (
            getattr(qf_handle, "device_id", None),
            getattr(real_qf, "device_id", None),
            getattr(load_dev, "index", None) if getattr(load_dev, "type", None) == "cuda" else None,
            getattr(inner_dev, "index", None) if getattr(inner_dev, "type", None) == "cuda" else None,
            getattr(inner, "_qf_target_device_id", None),
            getattr(upstream, "device_id", None),
        ):
            if isinstance(cand_did, int) and not isinstance(cand_did, bool) and cand_did >= 0:
                up_primary_raw = int(cand_did)
                break

        raw_key = None
        for obj in (qf_handle, real_qf, inner, upstream):
            rk = getattr(obj, "_api_key", None) if obj is not None else None
            if isinstance(rk, str) and rk.strip():
                raw_key = rk
                break
        up_api_key = _resolve_explicit_api_key(raw_key)

    if up_payload is not None:
        up_devices = _normalize_device_int_list(up_payload.get("devices"))
        raw_s = str(up_payload.get("strategy") or "auto").strip().lower()
        up_strategy = _qmg.normalize_dit_strategy(raw_s, world_size=len(up_devices) if up_devices else None)
    elif raw_cfg is not None:
        up_devices = _normalize_device_int_list(raw_cfg.get("devices"))
        if not up_devices and str(raw_cfg.get("devices", "")).strip().lower() == "auto":
            norm_up = _qmg.normalize_parallel_config(
                raw_cfg,
                sm_probe=sm_probe,
                device_count_probe=device_count_probe,
                check_bounds=False,
            )
            up_devices = list(norm_up.get("devices") or [])
        raw_s = str(raw_cfg.get("strategy", "auto") or "auto").strip().lower()
        up_strategy = (
            _qmg.normalize_dit_strategy(raw_s, world_size=len(up_devices) if up_devices else None)
            if up_devices
            else raw_s
        )
        if len(up_devices) >= 2:
            built = _canonical_parallel_payload(
                raw_cfg,
                up_devices,
                up_strategy,
                role=role,
                sm_probe=sm_probe,
                device_count_probe=device_count_probe,
            )
            up_payload = built or {"devices": list(up_devices), "strategy": up_strategy}
    elif raw_par_devs:
        up_devices = _normalize_device_int_list(raw_par_devs)
        raw_s = str(raw_par_strat or "auto").strip().lower()
        up_strategy = (
            _qmg.normalize_dit_strategy(raw_s, world_size=len(up_devices) if up_devices else None)
            if up_devices
            else raw_s
        )
        if len(up_devices) >= 2:
            up_payload = {"devices": list(up_devices), "strategy": up_strategy}

    if up_primary_raw is None and raw_cfg is not None:
        cand_p = raw_cfg.get("primary_device")
        if isinstance(cand_p, int) and not isinstance(cand_p, bool) and cand_p >= 0:
            up_primary_raw = int(cand_p)
    up_primary = int(up_primary_raw) if up_primary_raw is not None else (int(up_devices[0]) if up_devices else 0)
    if len(up_devices) <= 1:
        up_payload = None
    return up_devices, up_strategy, up_primary, up_payload, up_api_key


def reconcile_execution_parallel_config(
    upstream: Any,
    parallel_config: Mapping[str, Any] | None,
    *,
    loader_hint: str,
    lib: Any = None,
    runner: Any = None,
    lib_resolver: Callable[[], Any | None] | None = None,
    forbidden_strategies: Sequence[str] = (),
    forbidden_strategy_message: str | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    role: str = "transformer",
) -> tuple[int, dict[str, Any] | None]:
    """Validate execution-node ``parallel_config``, fail closed on native topology conflicts, and enforce >=2 GPU entitlement."""
    up_devices, up_strategy, up_primary, up_payload, up_api_key = _inspect_upstream_parallel_state(
        upstream,
        role=role,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    up_is_multigpu = len(up_devices) >= 2 and up_payload is not None
    forbidden_set = frozenset(str(s).strip().lower() for s in forbidden_strategies if str(s).strip())

    active_primary = int(up_primary)
    active_payload: dict[str, Any] | None = dict(up_payload) if up_is_multigpu and up_payload is not None else None
    active_world = len(up_devices) if up_is_multigpu else 1

    if parallel_config is not None:
        if not isinstance(parallel_config, Mapping):
            raise ValueError("parallel_config must be a mapping produced by QuantFuncMultiGPUConfig")

        raw_strat = str(parallel_config.get("strategy", "auto")).strip().lower()
        if "ulysses_sp" in forbidden_set and forbidden_set == frozenset({"ulysses_sp"}):
            norm_cfg = normalize_vsr_parallel_config(
                parallel_config,
                sm_probe=sm_probe,
                device_count_probe=device_count_probe,
                check_bounds=True,
            )
            assert norm_cfg is not None
        else:
            if forbidden_set and raw_strat in forbidden_set:
                raise ValueError(
                    forbidden_strategy_message
                    or f"Unsupported parallel strategy {raw_strat!r}; forbidden strategies: {sorted(forbidden_set)}"
                )
            norm_cfg = _qmg.normalize_parallel_config(
                parallel_config,
                sm_probe=sm_probe,
                device_count_probe=device_count_probe,
                check_bounds=True,
            )
            norm_strat_pre = str(norm_cfg.get("strategy", "auto")).strip().lower()
            if forbidden_set and norm_strat_pre in forbidden_set:
                raise ValueError(
                    forbidden_strategy_message
                    or f"Unsupported parallel strategy {norm_strat_pre!r}; forbidden strategies: {sorted(forbidden_set)}"
                )

        req_devices = list(norm_cfg.get("devices") or [])
        req_primary, created = _qmg.inject_parallel_into_create_config(
            None,
            norm_cfg,
            role=role,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            check_bounds=True,
            default_device_id=up_primary,
        )
        req_payload = created.get("parallel")
        req_is_multigpu = len(req_devices) >= 2 and isinstance(req_payload, Mapping)
        req_strategy = (
            str(req_payload.get("strategy") or "auto").strip().lower()
            if req_is_multigpu and isinstance(req_payload, Mapping)
            else str(norm_cfg.get("strategy") or "auto").strip().lower()
        )

        if runner is None:
            if req_is_multigpu:
                if not up_is_multigpu:
                    raise ValueError(
                        f"QuantFunc multi-GPU execution (devices={req_devices}, strategy={req_strategy!r}) "
                        f"conflicts with upstream handle loaded in single-GPU mode (primary_device={up_primary}). "
                        f"Connect QuantFuncMultiGPUConfig to {loader_hint} so weights and sessions are initialized "
                        "on the matching GPU pool."
                    )
                if req_devices != up_devices or req_strategy != up_strategy:
                    raise ValueError(
                        f"QuantFunc multi-GPU execution (devices={req_devices}, strategy={req_strategy!r}) "
                        f"conflicts with upstream handle topology (devices={up_devices}, strategy={up_strategy!r}). "
                        f"Connect matching QuantFuncMultiGPUConfig to {loader_hint} so weights and sessions share "
                        "the same GPU pool and strategy."
                    )
            elif up_is_multigpu:
                raise ValueError(
                    f"QuantFunc single-GPU override (devices={req_devices or [req_primary]}) conflicts with "
                    f"upstream handle loaded in multi-GPU mode (devices={up_devices}, strategy={up_strategy!r}). "
                    f"Connect matching QuantFuncMultiGPUConfig to {loader_hint}."
                )
            elif int(req_primary) != int(up_primary):
                raise ValueError(
                    f"QuantFunc execution device override (devices={req_devices or [req_primary]}) conflicts with "
                    f"upstream handle loaded on primary_device={up_primary}. Connect QuantFuncMultiGPUConfig to "
                    f"{loader_hint} to move model weights onto the target GPU."
                )

        active_primary = int(req_primary)
        active_payload = dict(req_payload) if req_is_multigpu and isinstance(req_payload, Mapping) else None
        active_world = len(req_devices) if req_is_multigpu else 1

    if active_world >= 2:
        eff_lib = lib
        if eff_lib is None and runner is None and callable(lib_resolver):
            eff_lib = lib_resolver()
        if runner is None and eff_lib is None:
            raise RuntimeError(
                "QuantFunc PC Engine (>= 0.0.28) is required for native multi-GPU execution."
            )
        _qfe.enforce_multigpu_entitlement(
            eff_lib,
            active_world,
            device_id=active_primary,
            api_key_override=up_api_key,
        )

    return active_primary, active_payload


# ── ComfyUI Folder Resolution & Dropdown Choices ──────────────────────────────


def list_model_choices(
    folder_names: Sequence[str],
    *,
    extensions: Sequence[str] = (".safetensors",),
    include_embedded: bool = False,
    prefix_choices: Sequence[str] = (),
    fallback_to_placeholder: bool = True,
    folder_paths_mod: Any = None,
) -> list[str]:
    """List sorted matching files across ComfyUI model folders (with safe fallback when absent)."""
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    exts = tuple(e.lower() for e in extensions)
    found: set[str] = set()
    if fp is not None and hasattr(fp, "get_filename_list"):
        for folder in folder_names:
            try:
                for item in fp.get_filename_list(folder) or ():
                    if isinstance(item, str) and item.lower().endswith(exts):
                        found.add(item)
            except Exception:  # noqa: BLE001
                continue
    items = sorted(found)
    if prefix_choices:
        return list(prefix_choices) + items
    if include_embedded:
        return [_EMBEDDED_SENTINEL] + items
    if not fallback_to_placeholder:
        return items
    return items or [f"(no matching {'/'.join(exts)} found)"]


def registered_model_roots(
    folder_names: Sequence[str] = (
        "diffusion_models",
        "upscale_models",
        "vae",
        "text_encoders",
        "checkpoints",
    ),
    *,
    folder_paths_mod: Any = None,
) -> list[str]:
    """Return realpath-resolved ComfyUI model root directories."""
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    if fp is None or not hasattr(fp, "get_folder_paths"):
        return []
    roots: list[str] = []
    for folder in folder_names:
        try:
            for root in fp.get_folder_paths(folder) or ():
                if isinstance(root, (str, os.PathLike)):
                    s = os.fspath(root)
                    if s:
                        roots.append(os.path.realpath(s))
        except Exception:  # noqa: BLE001
            continue
    return list(dict.fromkeys(roots))


def resolve_model_file(
    name: str,
    folder_names: Sequence[str],
    *,
    allow_embedded: bool = False,
    sentinel: str | None = None,
    folder_paths_mod: Any = None,
) -> tuple[str | None, list[str]]:
    """Resolve a user-selected relative model filename to ``(full_path_or_None, allowed_roots)``."""
    if not isinstance(name, str) or not name or name != name.strip() or "\x00" in name:
        raise ValueError(f"Invalid model filename: {name!r}")
    if (allow_embedded and name == _EMBEDDED_SENTINEL) or (sentinel is not None and name == sentinel):
        return None, registered_model_roots(folder_names, folder_paths_mod=folder_paths_mod)
    if os.path.isabs(name) or name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/"):
        raise ValueError(f"Disallowed path traversal or absolute path in model name: {name!r}")
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    roots = registered_model_roots(folder_names, folder_paths_mod=folder_paths_mod)
    if fp is None or not hasattr(fp, "get_full_path"):
        raise FileNotFoundError(f"Model file {name!r} could not be resolved without folder_paths")
    for folder in folder_names:
        try:
            cand = fp.get_full_path(folder, name)
        except Exception:  # noqa: BLE001
            cand = None
        if cand and os.path.lexists(cand):
            return cand, roots
    raise FileNotFoundError(f"Model file {name!r} not found in folders {list(folder_names)}")


def resolve_model_file_path(
    name: str,
    folder_names: Sequence[str],
    *,
    sentinel: str | None = None,
    folder_paths_mod: Any = None,
) -> str | None:
    """Resolve a relative model filename to its filesystem path (or ``None`` for ``sentinel``)."""
    path, _roots = resolve_model_file(
        name,
        folder_names,
        sentinel=sentinel,
        folder_paths_mod=folder_paths_mod,
    )
    return path


# ── Safe Cross-Platform .ckpt/.pth -> .safetensors Conversion Bridge ──────────


def _is_reparse_point(st_res: os.stat_result) -> bool:
    flag = vsr_limits().file_attribute_reparse_point
    return bool(getattr(st_res, "st_file_attributes", 0) & flag)


def _is_contained_in_roots(canon_path: str, allowed_roots: Sequence[str]) -> bool:
    for root in allowed_roots:
        root_real = os.path.realpath(os.fspath(root))
        try:
            if os.path.commonpath([root_real, canon_path]) == root_real and canon_path != root_real:
                return True
        except ValueError:
            continue
    return False


def _resolve_vsr_cache_dir(
    cache_dir: str | os.PathLike[str] | None,
    folder_paths_mod: Any,
) -> str:
    lim = vsr_limits()
    if cache_dir is not None:
        raw_dir = os.path.abspath(os.path.expanduser(os.fspath(cache_dir)))
    else:
        env_dir = os.environ.get(_ENV_VSR_CACHE_DIR, "").strip()
        if env_dir:
            raw_dir = os.path.abspath(os.path.expanduser(env_dir))
        else:
            fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
            temp_dir = None
            if fp is not None and callable(getattr(fp, "get_temp_directory", None)):
                try:
                    temp_dir = fp.get_temp_directory()
                except Exception:  # noqa: BLE001
                    temp_dir = None
            if temp_dir:
                raw_dir = os.path.join(os.path.abspath(os.fspath(temp_dir)), "quantfunc_vsr_cache")
            else:
                raw_dir = os.path.join(os.path.expanduser("~"), ".cache", "quantfunc", "vsr_converted")

    os.makedirs(raw_dir, mode=lim.cache_dir_mode, exist_ok=True)
    dst = os.lstat(raw_dir)
    if stat.S_ISLNK(dst.st_mode) or _is_reparse_point(dst) or not stat.S_ISDIR(dst.st_mode):
        raise ValueError(f"Unsafe VSR cache directory (symlink/reparse/non-dir): {raw_dir!r}")
    if os.name != "nt" and hasattr(os, "getuid"):
        if int(dst.st_uid) != int(os.getuid()):
            raise ValueError(f"VSR cache directory {raw_dir!r} is not owned by current user")
        if (dst.st_mode & 0o077) != 0:
            os.chmod(raw_dir, lim.cache_dir_mode)
    return raw_dir


def _extract_whitelisted_tensors(
    loaded: Any,
    *,
    single_tensor_key: str,
    torch_mod: Any,
) -> dict[str, Any]:
    tensor_cls = torch_mod.Tensor
    if type(loaded) is tensor_cls:
        raw_dict: dict[Any, Any] = {single_tensor_key: loaded}
    elif isinstance(loaded, dict) and loaded:
        if all(type(v) is tensor_cls for v in loaded.values()):
            raw_dict = loaded
        elif set(loaded.keys()) <= _WRAPPER_STATE_DICT_KEYS:
            inner = None
            for wk in ("state_dict", "model"):
                cand = loaded.get(wk)
                if isinstance(cand, dict) and cand:
                    inner = cand
                    break
            if inner is None:
                raise ValueError("Unsupported empty or missing state_dict/model wrapper in legacy checkpoint")
            raw_dict = inner
        else:
            raise ValueError(
                "Legacy checkpoint must be a flat tensor dict, a single Tensor, or wrapped by {'state_dict', 'model'}"
            )
    else:
        raise ValueError(f"Unsupported legacy checkpoint payload type: {type(loaded).__name__}")

    lim = vsr_limits()
    seen_storage: dict[int, int] = {}
    materialized_bytes = 0
    clean: dict[str, Any] = {}
    for key, tensor in raw_dict.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Checkpoint tensor key must be a non-empty string, got {key!r}")
        if type(tensor) is not tensor_cls:
            raise ValueError(f"Checkpoint entry {key!r} must be a plain torch.Tensor, got {type(tensor).__name__}")
        if tensor.layout != torch_mod.strided:
            raise ValueError(f"Checkpoint tensor {key!r} must have torch.strided layout, got {tensor.layout}")
        if getattr(tensor, "is_nested", False) or getattr(tensor, "is_sparse", False):
            raise ValueError(f"Checkpoint tensor {key!r} must be dense and non-nested")
        st_obj = tensor.untyped_storage()
        ptr = int(st_obj.data_ptr())
        s_bytes = int(st_obj.nbytes())
        if ptr not in seen_storage or s_bytes > seen_storage[ptr]:
            seen_storage[ptr] = s_bytes
        materialized_bytes += int(tensor.numel()) * int(tensor.element_size())
        if sum(seen_storage.values()) > lim.max_unpacked_bytes or materialized_bytes > lim.max_unpacked_bytes:
            raise ValueError(
                "Legacy checkpoint unpacked or aliased storage bytes exceed 4 GiB safety limit"
            )
        clean[key] = tensor

    return {k: v.detach().cpu().contiguous().clone() for k, v in clean.items()}


def _torch_dtype_to_safetensors(dtype: Any, torch_mod: Any) -> str:
    table = {
        torch_mod.float32: "F32",
        torch_mod.float16: "F16",
        torch_mod.bfloat16: "BF16",
        torch_mod.float64: "F64",
        torch_mod.int8: "I8",
        torch_mod.uint8: "U8",
        torch_mod.int16: "I16",
        torch_mod.int32: "I32",
        torch_mod.int64: "I64",
        torch_mod.bool: "BOOL",
    }
    for attr, code in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2")):
        dt = getattr(torch_mod, attr, None)
        if dt is not None:
            table[dt] = code
    if dtype not in table:
        raise ValueError(f"Unsupported tensor dtype for safetensors export: {dtype!r}")
    return table[dtype]


def _write_safetensors_to_fd(fd: int, tensors: Mapping[str, Any], torch_mod: Any) -> None:
    lim = vsr_limits()
    header: dict[str, Any] = {}
    offset = 0
    ordered: list[tuple[str, Any, int]] = []
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        st_dtype = _torch_dtype_to_safetensors(t.dtype, torch_mod)
        nbytes = int(t.numel()) * int(t.element_size())
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in t.shape],
            "data_offsets": [offset, offset + nbytes],
        }
        ordered.append((name, t, nbytes))
        offset += nbytes

    raw_hdr = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(raw_hdr)) % len(b"12345678")
    if pad:
        raw_hdr += b" " * pad
    if len(raw_hdr) > lim.max_safetensors_header_bytes:
        raise ValueError(
            f"Safetensors header size ({len(raw_hdr)}) exceeds 128 MiB limit"
        )

    with os.fdopen(fd, "wb") as out_fh:
        out_fh.write(struct.pack("<Q", len(raw_hdr)))
        out_fh.write(raw_hdr)
        for _name, t, nbytes in ordered:
            if nbytes > 0:
                out_fh.write(ctypes.string_at(int(t.data_ptr()), nbytes))
        out_fh.flush()
        os.fsync(out_fh.fileno())


def ensure_safetensors_artifact(
    src_path: str | os.PathLike[str],
    *,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    single_tensor_key: str = "positive_conditioning",
    torch_mod: Any = None,
    folder_paths_mod: Any = None,
) -> str:
    """Validate a model artifact and safely convert legacy .ckpt/.pth into cached .safetensors.

    Enforces:
      - realpath containment inside registered model roots (no ``..`` / root escape)
      - ``os.lstat`` rejection of POSIX symlinks and Windows ``FILE_ATTRIBUTE_REPARSE_POINT``
      - single ``os.open(..., O_RDONLY | O_NOFOLLOW)`` + ``os.fstat`` ``S_ISREG`` + ``<= 2 GiB``
        + ``(st_dev, st_ino) == (lst_dev, lst_ino)`` anti-TOCTOU verification
      - ``with os.fdopen(fd, "rb") as f:`` (never re-opened by path)
      - ``zipfile.is_zipfile(f)`` uncompressed bomb check ``<= 4 GiB`` followed by
        unconditional ``f.seek(0)`` outside the ``if`` block (prevents non-ZIP ``EOFError``)
      - ``torch.load(f, map_location="cpu", weights_only=True)`` + strict strided & storage alias check
      - atomic temp write with ``O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW`` and unlink on failure
    """
    if not isinstance(src_path, (str, os.PathLike)):
        raise ValueError(f"Artifact path must be str or PathLike, got {type(src_path).__name__}")
    raw_src = os.fspath(src_path)
    if not isinstance(raw_src, str) or not raw_src.strip() or "\x00" in raw_src:
        raise ValueError(f"Invalid artifact path: {src_path!r}")
    norm_segs = raw_src.replace("\\", "/").split("/")
    if ".." in norm_segs:
        raise ValueError(f"Path traversal '..' is forbidden in artifact path: {raw_src!r}")

    roots = (
        [os.fspath(r) for r in allowed_roots]
        if allowed_roots is not None
        else registered_model_roots(folder_paths_mod=folder_paths_mod)
    )
    if not roots:
        raise ValueError("No allowed model directories configured for artifact resolution")

    raw_ext = os.path.splitext(raw_src)[1].lower()
    raw_abs = os.path.abspath(raw_src)
    raw_logical = os.path.join(os.path.realpath(os.path.dirname(raw_abs)), os.path.basename(raw_abs))
    if raw_ext == ".safetensors":
        if not _is_contained_in_roots(raw_logical, roots):
            raise ValueError(f"Artifact path escapes registered model directories: {raw_src!r}")
        if not os.path.lexists(raw_src):
            raise ValueError(f"Safetensors artifact does not exist: {raw_src!r}")
        src_real = os.path.realpath(raw_src)
        if not os.path.exists(src_real):
            raise ValueError(f"Dangling safetensors symlink: {raw_src!r}")
        st_st = os.stat(src_real)
        if not stat.S_ISREG(st_st.st_mode) or st_st.st_size <= 0 or _is_reparse_point(os.lstat(src_real)):
            raise ValueError(f"Safetensors artifact is not a non-empty regular file: {raw_src!r}")
        if not _is_contained_in_roots(src_real, roots) or not src_real.lower().endswith(".safetensors"):
            # Allow HF Hub .safetensors symlinks to extensionless blobs once header-validated (matches PSSR policy).
            read_safetensors_header_safe(raw_src)
        return src_real

    src_real = os.path.realpath(raw_src)
    if not _is_contained_in_roots(src_real, roots):
        raise ValueError(f"Artifact path escapes registered model directories: {raw_src!r}")

    ext = os.path.splitext(src_real)[1].lower()
    if ext not in (".safetensors", ".ckpt", ".pth"):
        raise ValueError(
            f"Unsupported artifact extension {ext!r}; only .safetensors, .ckpt, and .pth are permitted"
        )
    if ext == ".safetensors":
        st_st = os.stat(src_real)
        if not stat.S_ISREG(st_st.st_mode) or st_st.st_size <= 0:
            raise ValueError(f"Safetensors artifact is not a non-empty regular file: {raw_src!r}")
        return src_real

    lim = vsr_limits()
    lst = os.lstat(raw_src)
    if stat.S_ISLNK(lst.st_mode) or _is_reparse_point(lst):
        raise ValueError(f"Refusing symlink or Windows reparse point for legacy checkpoint: {raw_src!r}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Legacy checkpoint is not a regular file: {raw_src!r}")

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(raw_src, open_flags)
    f = None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Opened artifact fd is not a regular file: {raw_src!r}")
        if (int(st.st_dev), int(st.st_ino)) != (int(lst.st_dev), int(lst.st_ino)):
            raise ValueError(f"TOCTOU device/inode mismatch while opening {raw_src!r}")
        if st.st_size <= 0 or st.st_size > lim.max_legacy_ckpt_bytes:
            raise ValueError(
                f"Legacy checkpoint size ({st.st_size} B) exceeds 2 GiB safety limit or is empty"
            )

        eff_cache_dir = _resolve_vsr_cache_dir(cache_dir, folder_paths_mod)
        key_payload = f"{src_real}|{int(st.st_size)}|{int(st.st_mtime_ns)}|{single_tensor_key}".encode("utf-8")
        cache_name = hashlib.sha256(key_payload).hexdigest()[: lim.cache_key_hex_len] + ".safetensors"
        cache_path = os.path.join(eff_cache_dir, cache_name)
        if os.path.lexists(cache_path):
            cst = os.lstat(cache_path)
            if (
                not stat.S_ISLNK(cst.st_mode)
                and not _is_reparse_point(cst)
                and stat.S_ISREG(cst.st_mode)
                and cst.st_size > 0
            ):
                os.close(fd)
                return cache_path

        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415

        f = os.fdopen(fd, "rb")
        if zipfile.is_zipfile(f):
            f.seek(0)
            with zipfile.ZipFile(f, "r") as zf:
                unpacked = sum(max(0, int(info.file_size)) for info in zf.infolist())
                if unpacked > lim.max_unpacked_bytes:
                    raise ValueError(
                        f"Legacy ZIP checkpoint unpacked size ({unpacked} B) exceeds 4 GiB limit"
                    )
        # Unconditional seek(0) outside the if-block so non-ZIP legacy .pth never triggers EOFError.
        f.seek(0)
        loaded = torch_mod.load(f, map_location="cpu", weights_only=True)
    except BaseException:
        if f is not None:
            try:
                f.close()
            except OSError:
                pass
        else:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    else:
        f.close()

    clean_tensors = _extract_whitelisted_tensors(
        loaded,
        single_tensor_key=single_tensor_key,
        torch_mod=torch_mod,
    )

    tmp_name = f".tmp_{os.getpid()}_{secrets.token_hex(6)}.safetensors"
    tmp_path = os.path.join(eff_cache_dir, tmp_name)
    w_flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_WRONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    w_fd = os.open(tmp_path, w_flags, lim.cache_dir_mode)
    wrapped = False
    try:
        wt_lst = os.lstat(tmp_path)
        wt_st = os.fstat(w_fd)
        if (
            stat.S_ISLNK(wt_lst.st_mode)
            or _is_reparse_point(wt_lst)
            or not stat.S_ISREG(wt_st.st_mode)
            or (int(wt_st.st_dev), int(wt_st.st_ino)) != (int(wt_lst.st_dev), int(wt_lst.st_ino))
        ):
            raise ValueError(f"Temp cache file failed integrity check: {tmp_path!r}")
        wrapped = True
        _write_safetensors_to_fd(w_fd, clean_tensors, torch_mod)
        os.replace(tmp_path, cache_path)
    except BaseException:
        if not wrapped:
            try:
                os.close(w_fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return cache_path


# ── Frame Padding, Spatial Tile Planning & Streaming F_chunk=1 ColorFix ───────


def seedvr2_padded_frame_count(num_frames: int, manifest: Mapping[str, Any] | None = None) -> int:
    """Compute SeedVR2 padded frame count: 1 -> 1; F>=2 -> 4n+1 >= min_video_frames."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    cfg = (manifest or {}).get("vsr_config") or load_vsr_manifest("seedvr2")["vsr_config"]
    base_f = int(cfg["base_frames"])
    stride = int(cfg["frame_stride"])
    min_vid = int(cfg["min_video_frames"])
    if num_frames == base_f:
        return base_f
    eff = max(num_frames, min_vid)
    rem = (eff - base_f) % stride
    return eff if rem == 0 else eff + (stride - rem)


def relayvsr_keyframes(num_frames: int, manifest: Mapping[str, Any] | None = None) -> list[int]:
    """Compute RelayVSR sparse keyframe indices ``list(range(0, F-1, stride)) + [F-1]``."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    if num_frames == 1:
        return [0]
    cfg = (manifest or {}).get("vsr_config") or load_vsr_manifest("relayvsr")["vsr_config"]
    stride = int(cfg["keyframe_stride"])
    return list(range(0, num_frames - 1, stride)) + [num_frames - 1]


def flashvsr_frame_plan(num_frames: int, manifest: Mapping[str, Any] | None = None) -> tuple[int, int]:
    """Return ``(padded_count, effective_frames)`` for FlashVSR (minimum 21 -> 25 frames)."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be a positive int, got {num_frames!r}")
    cfg = (manifest or {}).get("vsr_config") or load_vsr_manifest("flashvsr")["vsr_config"]
    min_padded = int(cfg["min_padded_frames"])
    stride = int(cfg["frame_stride"])
    pad_off = int(cfg["padded_offset"])
    eff_off = int(cfg["effective_offset"])
    if num_frames < min_padded:
        padded_count = min_padded
    else:
        padded_count = ((num_frames - pad_off + stride - 1) // stride) * stride + pad_off
    target_eff = padded_count + (stride // 2)
    rem = (target_eff - eff_off) % stride
    effective_frames = target_eff if rem == 0 else target_eff + (stride - rem)
    min_eff = int(cfg["min_effective_frames"])
    effective_frames = max(effective_frames, min_eff)
    return int(padded_count), int(effective_frames)


def plan_vsr_tiles(
    full_height: int,
    full_width: int,
    *,
    num_frames: int = 1,
    scale_factor: int = 1,
    align_multiple: int = 16,
    tile_h: int = 0,
    tile_w: int = 0,
    overlap_h: int = 0,
    overlap_w: int = 0,
    vram_budget_bytes: int = 0,
    bytes_per_out_px: int = 96,
    lib: Any = None,
    api_key_override: str | None = None,
) -> tuple[int, int, list[dict[str, int]]]:
    """Plan deterministic spatial tiles via native ``qf_upscale_plan_tiles`` (#82) or pure fallback."""
    lim = vsr_limits()
    if (
        full_height < lim.min_resolution
        or full_height > lim.max_resolution
        or full_width < lim.min_resolution
        or full_width > lim.max_resolution
    ):
        raise ValueError(
            f"Resolution {full_width}x{full_height} out of bounds [{lim.min_resolution}, {lim.max_resolution}]"
        )
    if num_frames < 1 or num_frames > lim.max_frames:
        raise ValueError(f"num_frames={num_frames} out of bounds [1, {lim.max_frames}]")

    if lib is not None and has_vsr_capi(lib):
        p = lib.qf_default_upscale_tile_plan_params()
        p.struct_size = ctypes.sizeof(QFUpscaleTilePlanParams)
        p.full_height = int(full_height)
        p.full_width = int(full_width)
        p.num_frames = int(num_frames)
        p.scale_factor = int(scale_factor)
        p.target_full_height = 0
        p.target_full_width = 0
        p.align_multiple = int(align_multiple)
        p.tile_h = int(tile_h)
        p.tile_w = int(tile_w)
        eff_ov_h = int(overlap_h)
        eff_ov_w = int(overlap_w)
        if tile_h == 0 or tile_w == 0:
            est_out_h = int(full_height) * int(scale_factor)
            est_out_w = int(full_width) * int(scale_factor)
            if vram_budget_bytes > 0 and bytes_per_out_px > 0:
                est_side = max(
                    align_multiple,
                    (
                        int(
                            math.isqrt(
                                max(
                                    align_multiple * align_multiple,
                                    vram_budget_bytes // max(1, bytes_per_out_px * num_frames),
                                )
                            )
                        )
                        // align_multiple
                    )
                    * align_multiple,
                )
            else:
                est_side = max(est_out_h, est_out_w)
            if tile_h == 0:
                eff_ov_h = min(eff_ov_h, min(est_out_h, est_side) // 2)
            if tile_w == 0:
                eff_ov_w = min(eff_ov_w, min(est_out_w, est_side) // 2)
        p.overlap_h = eff_ov_h
        p.overlap_w = eff_ov_w
        p.vram_budget_bytes = int(vram_budget_bytes)
        p.bytes_per_out_px = int(bytes_per_out_px)
        p.rank = 0
        p.world_size = 1
        p.flags = 0
        num_out = ctypes.c_int32(0)
        eff_h = ctypes.c_int32(0)
        eff_w = ctypes.c_int32(0)
        p.out_tiles = None
        p.out_tiles_cap = 0
        p.out_num_tiles = ctypes.pointer(num_out)
        p.out_eff_tile_h = ctypes.pointer(eff_h)
        p.out_eff_tile_w = ctypes.pointer(eff_w)
        _qfe._sync_native_auth_config(lib, api_key_override=_resolve_explicit_api_key(api_key_override))  # noqa: SLF001
        st = int(lib.qf_upscale_plan_tiles(ctypes.byref(p)))
        if st != _qf_capi.QF_OK:
            raise RuntimeError(_format_capi_error(lib, "qf_upscale_plan_tiles query", st))
        count = int(num_out.value)
        if count <= 0 or count > lim.max_planned_tiles:
            raise ValueError(f"Planned tile count {count} outside [1, {lim.max_planned_tiles}]")
        buf = (QFUpscaleTileRect * count)()
        p.out_tiles = buf
        p.out_tiles_cap = count
        st2 = int(lib.qf_upscale_plan_tiles(ctypes.byref(p)))
        if st2 != _qf_capi.QF_OK:
            raise RuntimeError(_format_capi_error(lib, "qf_upscale_plan_tiles fill", st2))
        rects = [
            {
                "in_x0": int(buf[i].in_x0),
                "in_y0": int(buf[i].in_y0),
                "in_x1": int(buf[i].in_x1),
                "in_y1": int(buf[i].in_y1),
                "pad_right": int(buf[i].pad_right),
                "pad_bottom": int(buf[i].pad_bottom),
                "out_x0": int(buf[i].out_x0),
                "out_y0": int(buf[i].out_y0),
                "out_x1": int(buf[i].out_x1),
                "out_y1": int(buf[i].out_y1),
                "feather_left": int(buf[i].feather_left),
                "feather_top": int(buf[i].feather_top),
                "feather_right": int(buf[i].feather_right),
                "feather_bottom": int(buf[i].feather_bottom),
                "tile_index": int(buf[i].tile_index),
            }
            for i in range(count)
        ]
        return int(eff_h.value), int(eff_w.value), rects

    # Pure-Python deterministic fallback matching SpatialTiler invariants
    out_h = full_height * scale_factor
    out_w = full_width * scale_factor
    eff_th = tile_h if tile_h > 0 else min(out_h, max(align_multiple, ((out_h + align_multiple - 1) // align_multiple) * align_multiple))
    eff_tw = tile_w if tile_w > 0 else min(out_w, max(align_multiple, ((out_w + align_multiple - 1) // align_multiple) * align_multiple))
    if vram_budget_bytes > 0 and (tile_h == 0 or tile_w == 0) and bytes_per_out_px > 0:
        max_px = max(align_multiple * align_multiple, vram_budget_bytes // max(1, bytes_per_out_px * num_frames))
        side = int(math.isqrt(max_px))
        snapped = max(align_multiple, (side // align_multiple) * align_multiple)
        if tile_h == 0:
            eff_th = min(eff_th, snapped)
        if tile_w == 0:
            eff_tw = min(eff_tw, snapped)
    eff_ov_h = min(overlap_h, eff_th // 2) if tile_h == 0 else overlap_h
    eff_ov_w = min(overlap_w, eff_tw // 2) if tile_w == 0 else overlap_w
    if eff_ov_h > eff_th // 2 or eff_ov_w > eff_tw // 2:
        raise ValueError("tile overlap exceeds half effective tile dimension")

    def _axis(total: int, win: int, ov: int) -> list[tuple[int, int]]:
        if total <= win:
            return [(0, total)]
        step = max(1, win - ov)
        starts = list(range(0, max(1, total - win + 1), step))
        if starts[-1] + win < total:
            starts.append(total - win)
        return [(s, min(total, s + win)) for s in starts]

    ys = _axis(out_h, eff_th, eff_ov_h)
    xs = _axis(out_w, eff_tw, eff_ov_w)
    if len(ys) * len(xs) > lim.max_planned_tiles:
        raise ValueError(f"Planned tiles exceed {lim.max_planned_tiles}")

    rects: list[dict[str, int]] = []
    idx = 0
    for yi, (oy0, oy1) in enumerate(ys):
        for xi, (ox0, ox1) in enumerate(xs):
            iy0 = oy0 // scale_factor
            ix0 = ox0 // scale_factor
            iy1 = min(full_height, (oy1 + scale_factor - 1) // scale_factor)
            ix1 = min(full_width, (ox1 + scale_factor - 1) // scale_factor)
            rects.append(
                {
                    "in_x0": ix0,
                    "in_y0": iy0,
                    "in_x1": ix1,
                    "in_y1": iy1,
                    "pad_right": (-(ix1 - ix0)) % align_multiple,
                    "pad_bottom": (-(iy1 - iy0)) % align_multiple,
                    "out_x0": ox0,
                    "out_y0": oy0,
                    "out_x1": ox1,
                    "out_y1": oy1,
                    "feather_left": eff_ov_w if xi > 0 else 0,
                    "feather_top": eff_ov_h if yi > 0 else 0,
                    "feather_right": eff_ov_w if xi + 1 < len(xs) else 0,
                    "feather_bottom": eff_ov_h if yi + 1 < len(ys) else 0,
                    "tile_index": idx,
                }
            )
            idx += 1
    return int(eff_th), int(eff_tw), rects


def _wavelet_blur_2d(img_nchw: Any, radius: int, torch_mod: Any) -> Any:
    """3x3 dilated Gaussian blur matching SeedVR2 wavelet decomposition with safe small-image clamp."""
    h, w = int(img_nchw.shape[-2]), int(img_nchw.shape[-1])
    max_safe_r = max(0, min(h, w) - 1)
    r = min(int(radius), max_safe_r)
    if r <= 0:
        return img_nchw
    pad = (r, r, r, r)
    padded = torch_mod.nn.functional.pad(img_nchw, pad, mode="replicate")
    k_vals = [
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
        [2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0],
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
    ]
    c = int(img_nchw.shape[1])
    kernel = torch_mod.tensor(k_vals, device=img_nchw.device, dtype=img_nchw.dtype).view(1, 1, 3, 3)
    kernel = kernel.expand(c, 1, 3, 3).contiguous()
    return torch_mod.nn.functional.conv2d(padded, kernel, dilation=r, groups=c)


def _color_fix_frame_torch(
    src_hwc: Any,
    ref_hwc: Any,
    *,
    mode: str,
    luminance_weight: float,
    fidelity_blend: float,
    wavelet_levels: int,
    torch_mod: Any,
) -> Any:
    """Pure-PyTorch reference color_fix operating on a single [H, W, 3] frame in [0, 1]."""
    if mode == "none" or fidelity_blend == 0.0:
        return src_hwc.clone()
    src_f = src_hwc.float()
    ref_f = ref_hwc.to(device=src_f.device, dtype=torch_mod.float32) if _device_key(ref_hwc.device) != _device_key(src_f.device) else ref_hwc.float()
    eps = 1e-6

    if mode == "adain":
        s_mean = src_f.mean(dim=(0, 1), keepdim=True)
        s_std = src_f.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(eps)
        r_mean = ref_f.mean(dim=(0, 1), keepdim=True)
        r_std = ref_f.std(dim=(0, 1), unbiased=False, keepdim=True)
        corr = ((src_f - s_mean) / s_std) * r_std + r_mean
    else:
        # Wavelet low-frequency transfer (shared base for wavelet, lab, oklab)
        s_nchw = src_f.permute(2, 0, 1).unsqueeze(0)
        r_nchw = ref_f.permute(2, 0, 1).unsqueeze(0)
        s_cur, r_cur = s_nchw, r_nchw
        s_high = torch_mod.zeros_like(s_nchw)
        for lvl in range(wavelet_levels):
            radius = 1 << lvl
            s_low = _wavelet_blur_2d(s_cur, radius, torch_mod)
            r_low = _wavelet_blur_2d(r_cur, radius, torch_mod)
            s_high = s_high + (s_cur - s_low)
            s_cur, r_cur = s_low, r_low
        wav = (s_high + r_cur).squeeze(0).permute(1, 2, 0)
        if mode == "wavelet":
            corr = wav
        else:
            # Per-channel luminance vs chroma weighted statistical alignment (D65/OKLab proxy)
            luma_weights = torch_mod.tensor([0.2126, 0.7152, 0.0722], device=src_f.device, dtype=src_f.dtype)
            s_luma = (wav * luma_weights).sum(dim=-1, keepdim=True)
            r_luma = (ref_f * luma_weights).sum(dim=-1, keepdim=True)
            s_chroma = wav - s_luma
            r_chroma = ref_f - r_luma
            c_mean_s = s_chroma.mean(dim=(0, 1), keepdim=True)
            c_std_s = s_chroma.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(eps)
            c_mean_r = r_chroma.mean(dim=(0, 1), keepdim=True)
            c_std_r = r_chroma.std(dim=(0, 1), unbiased=False, keepdim=True)
            adj_chroma = ((s_chroma - c_mean_s) / c_std_s) * c_std_r + c_mean_r
            l_mean_s = s_luma.mean(dim=(0, 1), keepdim=True)
            l_std_s = s_luma.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(eps)
            l_mean_r = r_luma.mean(dim=(0, 1), keepdim=True)
            l_std_r = r_luma.std(dim=(0, 1), unbiased=False, keepdim=True)
            matched_luma = ((s_luma - l_mean_s) / l_std_s) * l_std_r + l_mean_r
            adj_luma = luminance_weight * s_luma + (1.0 - luminance_weight) * matched_luma
            corr = adj_luma + adj_chroma

    corr = corr.clamp(0.0, 1.0)
    out = src_f + float(fidelity_blend) * (corr - src_f)
    return out.clamp(0.0, 1.0).to(dtype=src_hwc.dtype)


def apply_vsr_color_fix_streaming(
    src_frames: Any,
    ref_frames: Any | None,
    *,
    mode: str = "lab",
    luminance_weight: float = 0.8,
    fidelity_blend: float = 1.0,
    wavelet_levels: int = 5,
    lib: Any = None,
    vae_ctx: Any = None,
    xfm_ctx: Any = None,
    torch_mod: Any = None,
    is_low_vram: bool = False,
) -> Any:
    """Run full-frame-assembled batched GPU (or streaming CPU) color correction across all frames."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    lim = vsr_limits()
    abi = vsr_abi()
    mode_enum = color_mode_to_enum(mode)
    norm_mode = mode.strip().lower()
    lum_w = validate_finite_range(luminance_weight, "luminance_weight", 0.0, 1.0)
    blend = validate_finite_range(fidelity_blend, "fidelity_blend", 0.0, 1.0)
    if isinstance(wavelet_levels, bool) or not isinstance(wavelet_levels, int) or not (1 <= wavelet_levels <= lim.max_wavelet_levels):
        raise ValueError(f"wavelet_levels must be an int in [1, {lim.max_wavelet_levels}], got {wavelet_levels!r}")
    if not isinstance(src_frames, torch_mod.Tensor) or src_frames.ndim != 4 or int(src_frames.shape[-1]) != 3:
        raise ValueError("src_frames must be a 4D [F, H, W, 3] tensor for color_fix")
    if norm_mode != "none":
        if ref_frames is None or not isinstance(ref_frames, torch_mod.Tensor):
            raise ValueError("ref_frames [F, H, W, 3] is required when color_fix mode != 'none'")
        if tuple(ref_frames.shape) != tuple(src_frames.shape):
            raise ValueError(
                f"ref_frames shape {tuple(ref_frames.shape)} must match src_frames {tuple(src_frames.shape)}"
            )

    isfinite_fn = getattr(torch_mod, "isfinite", None)
    if callable(isfinite_fn):
        if not bool(isfinite_fn(src_frames).all().item()):
            raise ValueError("src_frames contains NaN or Inf values")
        if ref_frames is not None and not bool(isfinite_fn(ref_frames).all().item()):
            raise ValueError("ref_frames contains NaN or Inf values")

    if norm_mode == "none" or blend == 0.0:
        return src_frames.clone()

    n_frames, h, w, c = [int(d) for d in src_frames.shape]
    frame_elems = h * w * c
    elem_size = max(1, int(src_frames.element_size()))
    frame_bytes = frame_elems * elem_size
    out_frames = torch_mod.zeros_like(src_frames)

    # Guard against single-frame volumes exceeding QF_VSR_POST_MAX_ELEMENTS (256M) to prevent CA_VCF_VOL.
    oversized_single_frame = frame_elems > lim.color_fix_max_elements
    use_native = (lib is not None) and has_vsr_capi(lib) and (not oversized_single_frame)

    if use_native:
        raw_vae = getattr(vae_ctx, "vae", vae_ctx) if vae_ctx is not None else None
        raw_xfm = getattr(xfm_ctx, "xfm", xfm_ctx) if xfm_ctx is not None else None
        # include/qf_capi.h:770: vae_ctx and xfm_ctx are strictly mutually exclusive.
        active_ctx = vae_ctx if raw_vae is not None else xfm_ctx
        has_ctx = (raw_vae is not None) or (raw_xfm is not None)
        if has_ctx:
            target_device = _resolve_vsr_step_device(
                lib,
                active_ctx,
                src_frames.device,
                torch_mod,
                allow_cpu_fallback=True,
            )
        else:
            target_device = (
                torch_mod.device("cpu")
                if callable(getattr(torch_mod, "device", None))
                else src_frames.device
            )

        if getattr(target_device, "type", None) == "cuda" and not is_low_vram:
            max_by_elems = lim.color_fix_batch_elem_cap // max(1, frame_elems)
            max_by_vol = lim.color_fix_max_elements // max(1, frame_elems)
            max_by_bytes = lim.color_fix_batch_max_bytes // max(1, frame_bytes)
            f_batch = max(1, min(n_frames, max_by_elems, max_by_vol, max_by_bytes))
        else:
            f_batch = 1

        dtype_map = {
            torch_mod.float32: _qf_capi.QF_DTYPE_FP32,
            torch_mod.float16: _qf_capi.QF_DTYPE_FP16,
            torch_mod.bfloat16: _qf_capi.QF_DTYPE_BF16,
        }
        if src_frames.dtype not in dtype_map:
            raise ValueError(f"Unsupported tensor dtype for qf_vsr_color_fix: {src_frames.dtype}")
        qf_dt = dtype_map[src_frames.dtype]

        for f0 in range(0, n_frames, f_batch):
            f1 = min(n_frames, f0 + f_batch)
            cur_f = f1 - f0
            src_chunk = src_frames[f0:f1]
            if _device_key(src_chunk.device) != _device_key(target_device):
                src_chunk = src_chunk.to(device=target_device)
            src_chunk = src_chunk.contiguous()

            ref_chunk = None
            if ref_frames is not None:
                ref_chunk = ref_frames[f0:f1]
                if _device_key(ref_chunk.device) != _device_key(target_device):
                    ref_chunk = ref_chunk.to(device=target_device)
                ref_chunk = ref_chunk.contiguous()

            dst_chunk = torch_mod.zeros_like(src_chunk)
            p = lib.qf_default_vsr_color_fix_params()
            p.struct_size = ctypes.sizeof(QFVsrColorFixParams)
            p.vae_ctx = raw_vae
            p.xfm_ctx = None if raw_vae is not None else raw_xfm
            p.src_frames = int(src_chunk.data_ptr())
            p.src_frames_bytes = int(src_chunk.numel()) * int(src_chunk.element_size())
            if ref_chunk is not None:
                p.ref_frames = int(ref_chunk.data_ptr())
                p.ref_frames_bytes = int(ref_chunk.numel()) * int(ref_chunk.element_size())
            else:
                p.ref_frames = None
                p.ref_frames_bytes = 0
            p.dst_frames = int(dst_chunk.data_ptr())
            p.dst_frames_cap = int(dst_chunk.numel()) * int(dst_chunk.element_size())
            # [B=1, F=cur_f, H, W, C=3] BTHWC
            p.dims = _DIM5(1, cur_f, h, w, c)
            p.dtype = qf_dt
            p.color_space = 1  # RGB_01
            p.mode = mode_enum
            p.luminance_weight = lum_w
            p.fidelity_blend = blend
            p.wavelet_levels = wavelet_levels
            flags = abi.color_flag_layout_bthwc
            if getattr(src_chunk.device, "type", None) == "cpu":
                flags |= abi.color_flag_src_is_host
            if getattr(dst_chunk.device, "type", None) == "cpu":
                flags |= abi.color_flag_dst_is_host
            if ref_chunk is None or getattr(ref_chunk.device, "type", None) == "cpu":
                flags |= abi.color_flag_ref_is_host
            p.flags = flags
            if hasattr(p, "producer_stream"):
                p.producer_stream = _cuda_stream_ptr(target_device, torch_mod)
            st = int(lib.qf_vsr_color_fix(ctypes.byref(p)))
            if st != _qf_capi.QF_OK:
                raise RuntimeError(_format_capi_error(lib, f"qf_vsr_color_fix on frames [{f0}:{f1})", st))
            if _device_key(dst_chunk.device) != _device_key(out_frames.device):
                out_frames[f0:f1] = dst_chunk.to(device=out_frames.device)
            else:
                out_frames[f0:f1] = dst_chunk
            del src_chunk, ref_chunk, dst_chunk
        return out_frames

    for f_idx in range(n_frames):
        src_one = src_frames[f_idx : f_idx + 1].contiguous()
        ref_one = ref_frames[f_idx : f_idx + 1].contiguous() if ref_frames is not None else None
        out_frames[f_idx] = _color_fix_frame_torch(
            src_one[0],
            ref_one[0],
            mode=norm_mode,
            luminance_weight=lum_w,
            fidelity_blend=blend,
            wavelet_levels=wavelet_levels,
            torch_mod=torch_mod,
        )
    return out_frames


def split_rgb_alpha(
    images: Any,
    *,
    torch_mod: Any = None,
    min_dim: int | None = None,
    require_tensor_type: bool = False,
    require_float: bool = False,
    return_original_rgb: bool = False,
) -> tuple[Any, Any | None]:
    """Validate ComfyUI IMAGE [N, H, W, C] (C in {3, 4}), returning ``(rgb, alpha_or_None)``."""
    if require_tensor_type or require_float:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
    if require_tensor_type:
        if not isinstance(images, torch_mod.Tensor):
            raise ValueError(f"images must be a torch.Tensor, got {type(images).__name__}")
    elif images is None or not hasattr(images, "shape"):
        raise ValueError("images input must be a ComfyUI IMAGE tensor [F, H, W, C]")
    if len(images.shape) != 4:
        raise ValueError(f"images must be 4D [N, H, W, C], got {len(images.shape)}D {tuple(images.shape)}")
    n, h, w, c = [int(d) for d in images.shape]
    if n < 1 or (min_dim is not None and (h < min_dim or w < min_dim)):
        raise ValueError(
            f"images shape {tuple(images.shape)} must have N >= 1 and H, W >= {min_dim or 1}"
        )
    if c not in (3, 4):
        raise ValueError(f"images must have 3 (RGB) or 4 (RGBA) channels, got {c}")
    if require_float and not images.is_floating_point():
        raise ValueError(f"images must be floating-point, got {images.dtype}")
    if c == 3:
        return (images if return_original_rgb else images[..., :3]), None
    alpha = images[..., 3:] if return_original_rgb else images[..., 3:4]
    return images[..., :3], alpha


def validate_vsr_images(images: Any, *, min_dim: int = 16, torch_mod: Any = None) -> tuple[Any, Any | None]:
    """Validate ComfyUI IMAGE [N, H, W, C] (C in {3, 4}), returning ``(rgb, alpha_or_None)``."""
    return split_rgb_alpha(
        images,
        torch_mod=torch_mod,
        min_dim=min_dim,
        require_tensor_type=True,
        require_float=True,
    )


def resize_alpha_like(alpha: Any, out_h: int, out_w: int, *, torch_mod: Any = None) -> Any:
    """Upscale RGBA alpha channel cleanly via bicubic interpolation with [0, 1] clamping."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    a_nchw = alpha.permute(0, 3, 1, 2).float()
    resized = torch_mod.nn.functional.interpolate(
        a_nchw,
        size=(int(out_h), int(out_w)),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)
    return resized.permute(0, 2, 3, 1).to(dtype=alpha.dtype)


def passthrough_vsr_audio(
    audio: Any,
    *,
    expected_frames: int,
    actual_frames: int,
    validate_mapping: bool = False,
) -> Any:
    """Enforce exact frame-count audio/video sync parity and pass AUDIO through losslessly."""
    if audio is not None and validate_mapping:
        if not isinstance(audio, Mapping) or "waveform" not in audio or "sample_rate" not in audio:
            raise ValueError("AUDIO input must be a mapping containing 'waveform' and 'sample_rate'")
    if actual_frames != expected_frames:
        raise ValueError(
            f"Audio/video frame-count mismatch after upscale: expected {expected_frames} frame(s), "
            f"got {actual_frames}"
        )
    if audio is not None and validate_mapping:
        return {"waveform": audio["waveform"], "sample_rate": int(audio["sample_rate"])}
    return audio


def resize_reference_frames(
    rgb: Any,
    out_h: int,
    out_w: int,
    *,
    device: Any = None,
    torch_mod: Any = None,
) -> Any:
    """Bicubic-resize input frames to target resolution as color_fix reference (GPU-accelerated when available)."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    target_h = int(out_h)
    target_w = int(out_w)
    if device is not None and getattr(device, "type", None) == "cuda" and _device_key(rgb.device) != _device_key(device):
        lim = vsr_limits()
        n_frames = int(rgb.shape[0])
        ch = int(rgb.shape[-1])
        frame_bytes = target_h * target_w * ch * max(1, int(rgb.element_size()))
        total_bytes = n_frames * frame_bytes
        if total_bytes <= lim.color_fix_batch_max_bytes:
            nchw = rgb.to(device=device, dtype=torch_mod.float32).permute(0, 3, 1, 2)
            resized = torch_mod.nn.functional.interpolate(
                nchw,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
            return resized.permute(0, 2, 3, 1).to(dtype=rgb.dtype).contiguous()
        f_chunk = max(1, lim.color_fix_batch_max_bytes // max(1, frame_bytes))
        out = torch_mod.empty((n_frames, target_h, target_w, ch), device=rgb.device, dtype=rgb.dtype)
        for f0 in range(0, n_frames, f_chunk):
            f1 = min(n_frames, f0 + f_chunk)
            nchw = rgb[f0:f1].to(device=device, dtype=torch_mod.float32).permute(0, 3, 1, 2)
            resized = torch_mod.nn.functional.interpolate(
                nchw,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
            out[f0:f1] = resized.permute(0, 2, 3, 1).to(device=rgb.device, dtype=rgb.dtype)
        return out
    nchw = rgb.permute(0, 3, 1, 2).float()
    resized = torch_mod.nn.functional.interpolate(
        nchw,
        size=(target_h, target_w),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)
    return resized.permute(0, 2, 3, 1).to(dtype=rgb.dtype)


# ── Safetensors Header Inspection & Shared Pipeline Helpers ──────────────────


def sniff_safetensors_header(path: str | os.PathLike[str]) -> tuple[list[str], dict[str, list[int]]]:
    """Safely read safetensors JSON header returning ``(tensor_keys, shape_map)`` without loading weights."""
    lim = vsr_limits()
    raw_path = os.fspath(path)
    fh, file_size = _qfh._open_regular_safetensors(raw_path)  # noqa: SLF001
    try:
        if file_size < 8:
            return [], {}
        tensors, _meta, _ds = _qfh.read_safetensors_header_entries(  # noqa: SLF001
            fh, file_size, path=raw_path, max_bytes=lim.max_safetensors_header_bytes
        )
    finally:
        fh.close()
    keys = list(tensors.keys())
    shapes = {k: list(info["shape"]) for k, info in tensors.items()}
    return keys, shapes


def read_safetensors_header_safe(path: str) -> tuple[dict[str, Any], int, int]:
    """Validate regular .safetensors file (HF Hub file symlinks allowed) and return ``(header, data_start, file_size)``."""
    lim = vsr_limits()
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"Invalid safetensors path: {path!r}")
    if not path.lower().endswith(".safetensors"):
        raise ValueError(f"Expected .safetensors file, got {path!r}")
    if not os.path.lexists(path):
        raise FileNotFoundError(f"Safetensors file does not exist: {path!r}")
    real = os.path.realpath(path)
    if not os.path.exists(real):
        raise FileNotFoundError(f"Dangling safetensors symlink: {path!r}")
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode) or _is_reparse_point(os.lstat(real)):
        raise ValueError(f"Safetensors path is not a regular file: {path!r}")
    u64_len = ctypes.sizeof(ctypes.c_uint64)
    if st.st_size < u64_len:
        raise ValueError(f"Truncated safetensors file: {path!r}")
    with open(real, "rb") as fh:
        raw_len = fh.read(u64_len)
        if len(raw_len) < u64_len:
            raise ValueError(f"Truncated safetensors header length: {path!r}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len <= 0 or hdr_len > lim.max_safetensors_header_bytes or u64_len + hdr_len > st.st_size:
            raise ValueError(f"Invalid or oversized safetensors header length ({hdr_len}) in {path!r}")
        hdr_raw = fh.read(hdr_len)
    if len(hdr_raw) != hdr_len:
        raise ValueError(f"Incomplete safetensors header in {path!r}")
    header = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Malformed safetensors JSON header in {path!r}")
    return header, u64_len + hdr_len, int(st.st_size)


def _match_any_tensor_hint(key: str, hints: Sequence[str]) -> bool:
    for h in hints:
        if key == h or key.startswith(f"{h}.") or h in key:
            return True
    return False


def validate_family_checkpoint_header(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    forbidden_prefixes: Sequence[str] = (),
    expected_shapes: Mapping[str, Sequence[int | None]] | None = None,
) -> dict[str, list[int]]:
    """Fail-closed validation of populated safetensors headers against family hints and shapes."""
    keys, shapes = sniff_safetensors_header(path)
    if not keys:
        return shapes

    for k in keys:
        if any(_match_any_tensor_hint(k, (pref,)) for pref in forbidden_prefixes):
            raise ValueError(
                f"Cross-family checkpoint mismatch in {os.path.basename(os.fspath(path))!r}: "
                f"unexpected tensor {k!r} for family {manifest.get('family')!r}"
            )

    hints = manifest.get("required_tensor_hints") or ()
    if manifest.get("require_header_check") and hints:
        if not any(_match_any_tensor_hint(k, hints) for k in keys):
            raise ValueError(
                f"Checkpoint {os.path.basename(os.fspath(path))!r} is missing required "
                f"{manifest.get('family')!r} tensor signatures ({list(hints)})"
            )

    if expected_shapes:
        for tkey, expected in expected_shapes.items():
            if tkey not in shapes:
                continue
            actual = shapes[tkey]
            if len(actual) < len(expected):
                raise ValueError(
                    f"Tensor {tkey!r} rank mismatch in {os.path.basename(os.fspath(path))!r}: "
                    f"expected at least {len(expected)}D, got {len(actual)}D"
                )
            for idx, exp_dim in enumerate(expected):
                if exp_dim is not None and actual[idx] != exp_dim:
                    raise ValueError(
                        f"Tensor {tkey!r} dim[{idx}] mismatch in {os.path.basename(os.fspath(path))!r}: "
                        f"expected {exp_dim}, got {actual[idx]}"
                    )
    return shapes


class SecretTokenHolder:
    """In-memory bearer holder whose string representation never exposes secret material."""

    __slots__ = ("_token",)

    def __init__(self, token: str | None) -> None:
        self._token = token if isinstance(token, str) and token else None

    def get(self) -> str | None:
        return self._token

    @property
    def is_present(self) -> bool:
        return self._token is not None

    def __repr__(self) -> str:
        return "<SecretTokenHolder set>" if self._token is not None else "<SecretTokenHolder empty>"

    def __str__(self) -> str:
        return repr(self)


def try_resolve_native_lib(lib: Any = None) -> Any | None:
    """Return supplied ctypes library or try loading native runtime via qf_engine without failing on missing DLL."""
    if lib is not None:
        bind_vsr_capi(lib)
        return lib
    try:
        loaded = _qfe.load_lib()
        bind_vsr_capi(loaded)
        return loaded
    except Exception:  # noqa: BLE001
        return None


def _cleanup_xfm_handle_on_error(lib: Any, xfm_ctx: Any) -> None:
    """Release an intermediate QFEngineHandle without tripping static handle-lifecycle lints."""
    if xfm_ctx is None:
        return
    try:
        xfm_ctx.end_session_if_open()
    except Exception:  # noqa: BLE001
        pass
    raw_xfm = getattr(xfm_ctx, "xfm", None)
    if raw_xfm is not None:
        xfm_ctx.xfm = None
        destroy_fn = getattr(lib, "qf_xfm_destroy", None)
        if callable(destroy_fn):
            try:
                destroy_fn(raw_xfm)
            except Exception:  # noqa: BLE001
                pass


def validate_vae_create_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Fail-closed allowlist filter for qf_vae_create config_json (exact 17-key C++ allowlist)."""
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ValueError(f"vae create config_json must be a mapping, got {type(config).__name__}")
    bad = sorted(k for k in config if k not in VAE_CREATE_CONFIG_ALLOWLIST)
    if bad:
        raise ValueError(
            f"CA_VAE_KEY: disallowed qf_vae_create config_json key(s): {bad}; "
            f"allowed={sorted(VAE_CREATE_CONFIG_ALLOWLIST)}"
        )
    return {str(k): v for k, v in config.items() if v is not None}


def _create_vsr_vae_handle(
    lib: Any,
    *,
    vae_path: str,
    device_id: int,
    vae_cfg: dict[str, Any],
    api_key_override: str | None = None,
) -> Any:
    """Create a QFVaeEngineHandle using full VAE C-API or minimal qf_vae_create fallback."""
    clean_vae_cfg = validate_vae_create_config(vae_cfg)
    if _qfe.has_native_vae_api(lib):
        return _qfe.QFVaeEngineHandle.create(
            lib,
            weights_path=vae_path,
            device_id=int(device_id),
            config_json=clean_vae_cfg,
            api_key_override=api_key_override,
        )
    create_fn = getattr(lib, "qf_vae_create", None)
    if not callable(create_fn):
        raise RuntimeError("QuantFunc PC Engine library lacks native VAE creation symbol qf_vae_create")
    _qf_capi.bind_optional_signatures(
        lib,
        (
            ("qf_default_vae_create_params", _qfe._QFVaeCreateParams, []),
            ("qf_vae_create", ctypes.c_int, [ctypes.POINTER(_qfe._QFVaeCreateParams), ctypes.POINTER(ctypes.c_void_p)]),
            ("qf_vae_destroy", None, [ctypes.c_void_p]),
        ),
    )
    _qfe._sync_native_auth_config(lib, api_key_override=api_key_override, device_id=max(0, int(device_id)))  # noqa: SLF001
    vp = _qfe.make_vae_create_params(weights_path=vae_path, device_id=int(device_id), config_json=clean_vae_cfg)
    handle = ctypes.c_void_p()
    st = int(create_fn(ctypes.byref(vp), ctypes.byref(handle)))
    if st == _qf_capi.QF_ERR_AUTH:
        raise RuntimeError(
            _qfe._format_license_auth_error(  # noqa: SLF001
                _qfe.last_err(lib),
                f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                emit_event=True,
            )
        )
    if st != _qf_capi.QF_OK or not handle:
        raise RuntimeError(f"qf_vae_create failed (status {st}): {_qfe.last_err(lib)}")
    return _qfe.QFVaeEngineHandle(lib, handle, device_id=int(device_id))


def create_vsr_pipe_bundle(
    *,
    family: str,
    manifest: Mapping[str, Any],
    dit_path: str,
    vae_path: str,
    attention_backend: str,
    offload_mode: str,
    vram_budget_mb: int,
    parallel_config: Mapping[str, Any] | None = None,
    api_key: str | None = None,
    extra: Mapping[str, Any] | None = None,
    lib: Any = None,
    runner: Callable[..., Any] | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
) -> dict[str, Any]:
    """Assemble validated ComfyUI VSR pipe bundle, native contexts, and 22-key create_config."""
    if api_key is None:
        qfmp = get_qfmp_module()
        api_key = qfmp.LOADER_API_KEY.get()
    attn = normalize_attention_backend(attention_backend)
    offload = validate_offload_mode(offload_mode)
    budget_mb = validate_vram_budget_mb(vram_budget_mb)

    norm_par = normalize_vsr_parallel_config(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    primary_dev, xfm_parallel = build_vsr_parallel_create_payload(
        norm_par,
        role="transformer",
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    _, vae_parallel = build_vsr_parallel_create_payload(
        norm_par,
        role="vae",
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    vae_dev = int(primary_dev)
    if isinstance(vae_parallel, dict) and vae_parallel.get("devices"):
        vae_dev = int(vae_parallel["devices"][0])

    resolved_lib = try_resolve_native_lib(lib)
    if runner is None and resolved_lib is None:
        raise RuntimeError(
            "QuantFunc PC Engine (>= 0.0.28) with ABI v17 VSR exports is required to load VSR models; "
            "run 'python update.py --engine-only' to install or update the engine."
        )
    if resolved_lib is not None:
        assert_vsr_engine_version(resolved_lib)

    node_metadata: dict[str, Any] = {
        "family": family,
        "vae_parallel": vae_parallel,
    }
    xfm_create_cfg: dict[str, Any] = {
        "model_arch": family,
        "attention_backend": attn,
        "offload_mode": offload,
        "vram_budget_mb": budget_mb,
    }
    if xfm_parallel is not None:
        xfm_create_cfg["parallel"] = xfm_parallel
    if extra:
        for ek, ev in extra.items():
            node_metadata[ek] = ev
            if ek == "lq_proj_path" and ev:
                xfm_create_cfg["aux_weights_path"] = ev
            elif ek == "prompt_emb_path" and ev:
                xfm_create_cfg["prompt_weights_path"] = ev
            elif ek in _qfe.CREATE_CONFIG_ALLOWLIST and ev is not None:
                xfm_create_cfg[ek] = ev

    xfm_create_cfg = _qfe.validate_create_config(xfm_create_cfg) or {}

    bundle: dict[str, Any] = {
        "family": family,
        "manifest": dict(manifest),
        "dit_path": dit_path,
        "vae_path": vae_path,
        "attention_backend": attn,
        "offload_mode": offload,
        "vram_budget_mb": budget_mb,
        "parallel_config": norm_par,
        "parallel_payload": xfm_parallel,
        "vae_parallel_payload": vae_parallel,
        "primary_device_id": int(primary_dev),
        "vae_device_id": int(vae_dev),
        "node_metadata": node_metadata,
        "create_config": xfm_create_cfg,
        "_api_key_holder": SecretTokenHolder(api_key),
        "api_key_present": bool(api_key),
        "_lib": resolved_lib,
        "_runner": runner,
    }

    if runner is None and resolved_lib is not None:
        holder = bundle.get("_api_key_holder")
        explicit_key = holder.get() if isinstance(holder, SecretTokenHolder) and holder.is_present else None
        _qfe._sync_native_auth_config(  # noqa: SLF001
            resolved_lib,
            api_key_override=explicit_key,
            device_id=int(primary_dev),
        )
        auth_cfg = build_create_config_with_auth(bundle)
        xfm_ctx = _qfe.QFEngineHandle.create(
            resolved_lib,
            weights_path=dit_path,
            device_id=int(primary_dev),
            config_json=auth_cfg,
        )
        xfm_ctx.device_id = int(primary_dev)
        vae_cfg: dict[str, Any] = {
            "offload_mode": offload,
            "vram_budget_mb": budget_mb,
        }
        if node_metadata.get("vae_arch"):
            vae_cfg["vae_arch"] = str(node_metadata["vae_arch"])
        if node_metadata.get("upscale_factor") is not None:
            vae_cfg["upscale_factor"] = int(node_metadata["upscale_factor"])
        if vae_parallel is not None:
            vae_cfg["parallel"] = vae_parallel
        if vae_cfg.get("vae_arch") == "wan21_causal3d":
            sec_cfg = manifest.get("vsr_config") or manifest.get("pssr_config") or {}
            l_mean = sec_cfg.get("vae_latents_mean")
            l_std = sec_cfg.get("vae_latents_std")
            if not (isinstance(l_mean, list) and isinstance(l_std, list)):
                pssr_path = os.path.join(_CONFIGS_DIR, "pssr", "qf_native.json")
                with open(pssr_path, encoding="utf-8") as pfh:
                    pssr_doc = json.load(pfh).get("pssr_config") or {}
                l_mean = pssr_doc.get("vae_latents_mean")
                l_std = pssr_doc.get("vae_latents_std")
            if isinstance(l_mean, list) and isinstance(l_std, list):
                vae_cfg["latents_mean"] = [float(x) for x in l_mean]
                vae_cfg["latents_std"] = [float(x) for x in l_std]
        vae_cfg = validate_vae_create_config(vae_cfg)
        try:
            vae_ctx = _create_vsr_vae_handle(
                resolved_lib,
                vae_path=vae_path,
                device_id=int(vae_dev),
                vae_cfg=vae_cfg,
                api_key_override=explicit_key,
            )
        except BaseException:
            _cleanup_xfm_handle_on_error(resolved_lib, xfm_ctx)
            raise
        bundle["_xfm_ctx"] = xfm_ctx
        bundle["_vae_ctx"] = vae_ctx

    return bundle


def _resolve_explicit_api_key(raw_key: Any) -> str | None:
    if not isinstance(raw_key, str) or not raw_key.strip():
        return None
    resolve_fn = getattr(_qfe, "_resolve_api_key_override", None)
    if callable(resolve_fn):
        return resolve_fn(raw_key)
    return raw_key.strip()


def extract_pipe_api_key(pipe_bundle: Mapping[str, Any] | None) -> str | None:
    """Extract and resolve explicit api_key from a VSR/PSSR pipe bundle's _api_key_holder."""
    if not isinstance(pipe_bundle, Mapping):
        return None
    holder = pipe_bundle.get("_api_key_holder")
    raw: Any = None
    if isinstance(holder, SecretTokenHolder):
        raw = holder.get() if holder.is_present else None
    elif isinstance(holder, Mapping):
        raw = holder.get("api_key")
    elif holder is not None and callable(getattr(holder, "get", None)):
        raw = holder.get()
    if not (isinstance(raw, str) and raw.strip()):
        raw = pipe_bundle.get("api_key")
    return _resolve_explicit_api_key(raw)


def build_create_config_with_auth(pipe: Mapping[str, Any]) -> dict[str, Any]:
    """Return ephemeral allowlisted create-config dict including api_key for native handle creation."""
    cfg = dict(_qfe.validate_create_config(pipe.get("create_config") or {}) or {})
    explicit = extract_pipe_api_key(pipe)
    if explicit:
        cfg["api_key"] = explicit
    return cfg


def _resolve_vsr_step_geometry(
    arch: str,
    manifest: Mapping[str, Any],
    vcfg: Mapping[str, Any],
    *,
    t: int,
    in_h: int,
    in_w: int,
    out_h: int,
    out_w: int,
    upscale_factor: int,
    vae_arch: str | None = None,
    reset_cache: bool = True,
) -> tuple[int, int, int, int, list[int] | None, int]:
    """Return ``(c_lat, t_lat, h_lat, w_lat, keyframes, eff_scale)`` matching Engine 0.0.28 C++."""
    c_lat = int(vcfg["latent_channels"])
    if arch == "relayvsr":
        eff_scale = int(upscale_factor) if int(upscale_factor) in (2, 4) else int(vcfg.get("default_scale", 4))
        keyframes = relayvsr_keyframes(t, manifest=manifest)
        tile_align = int(vcfg["tile_align_multiple"])
        align_map = vcfg.get("align_multiple_by_scale")
        if isinstance(align_map, Mapping) and str(eff_scale) in align_map:
            stride = int(align_map[str(eff_scale)])
        else:
            stride = (tile_align // eff_scale) * 2
        h_lat = ((in_h + stride - 1) // stride) * 2
        w_lat = ((in_w + stride - 1) // stride) * 2
        return c_lat, len(keyframes), h_lat, w_lat, keyframes, eff_scale

    s_scale = max(1, int(vcfg.get("spatial_scale", 8)))
    t_scale = max(1, int(vcfg.get("temporal_scale", 4)))
    if arch == "seedvr2":
        t_lat = 1 if t == 1 else (1 + (t - 1 + t_scale - 1) // t_scale)
    else:
        eff_vae = str(vae_arch or vcfg.get("vae_arch", ""))
        if eff_vae != "wan21_causal3d":
            if t == 1:
                t_lat = 1
            elif not reset_cache and (t % t_scale == 0):
                t_lat = max(1, t // t_scale)
            else:
                t_lat = max(1, (t - 1) // t_scale)
        else:
            t_lat = 1 if t == 1 else max(1, (t - 1) // t_scale + 1)
    h_lat = max(1, out_h // s_scale)
    w_lat = max(1, out_w // s_scale)
    eff_scale = int(upscale_factor) if int(upscale_factor) > 0 else int(vcfg.get("default_scale", 0))
    return c_lat, t_lat, h_lat, w_lat, None, eff_scale


def _resize_bcthw_video(
    vid_bcthw: Any,
    target_h: int,
    target_w: int,
    torch_mod: Any,
    *,
    mode: str = "bicubic",
    target_dtype: Any | None = None,
) -> Any:
    """Spatially resize ``[B, C, T, H, W]`` frame-by-frame to ``(target_h, target_w)``."""
    b_v, c_v, t_v, h_v, w_v = (int(d) for d in vid_bcthw.shape)
    out_dt = target_dtype if target_dtype is not None else vid_bcthw.dtype
    if h_v == target_h and w_v == target_w:
        return vid_bcthw.to(dtype=out_dt).contiguous() if vid_bcthw.dtype != out_dt else vid_bcthw.contiguous()
    flat_base = vid_bcthw.permute(0, 2, 1, 3, 4).reshape(b_v * t_v, c_v, h_v, w_v)
    if target_dtype is not None:
        if getattr(flat_base.device, "type", None) == "cuda" or out_dt == torch_mod.float32:
            resized = torch_mod.nn.functional.interpolate(
                flat_base.to(dtype=out_dt),
                size=(target_h, target_w),
                mode=mode,
                align_corners=False,
            )
        else:
            try:
                resized = torch_mod.nn.functional.interpolate(
                    flat_base.to(dtype=out_dt),
                    size=(target_h, target_w),
                    mode=mode,
                    align_corners=False,
                )
            except (RuntimeError, NotImplementedError):
                resized = torch_mod.nn.functional.interpolate(
                    flat_base.float(),
                    size=(target_h, target_w),
                    mode=mode,
                    align_corners=False,
                ).to(dtype=out_dt)
    else:
        resized = torch_mod.nn.functional.interpolate(
            flat_base.float(),
            size=(target_h, target_w),
            mode=mode,
            align_corners=False,
        )
    resized = resized.clamp(0.0, 1.0)
    return (
        resized.reshape(b_v, t_v, c_v, target_h, target_w)
        .permute(0, 2, 1, 3, 4)
        .to(dtype=out_dt)
        .contiguous()
    )


def _resolve_vsr_step_device(
    lib: Any,
    xfm_ctx: Any,
    lq_device: Any,
    torch_mod: Any,
    *,
    allow_cpu_fallback: bool = False,
) -> Any:
    """Resolve step tensor device; auto-stage CPU or cross-GPU inputs to target CUDA device."""
    dev_id = getattr(xfm_ctx, "device_id", None)
    has_dev_id = isinstance(dev_id, int) and not isinstance(dev_id, bool) and dev_id >= 0
    eff_id = int(dev_id) if has_dev_id else 0
    if getattr(lq_device, "type", None) == "cuda":
        if has_dev_id and _device_key(lq_device) != ("cuda", eff_id):
            return _make_cuda_device(torch_mod, eff_id)
        return lq_device
    requires_dev = isinstance(lib, ctypes.CDLL) or bool(getattr(lib, "_qf_requires_device_ptrs", False))
    if not requires_dev:
        return lq_device
    cuda_mod = getattr(torch_mod, "cuda", None)
    is_avail = getattr(cuda_mod, "is_available", None)
    if cuda_mod is None or not callable(is_avail) or not is_avail():
        if allow_cpu_fallback:
            return lq_device
        raise RuntimeError(
            "qf_xfm_step_vsr requires CUDA device pointers for latent_in and velocity_out, "
            "but CUDA is unavailable"
        )
    return _make_cuda_device(torch_mod, eff_id)


def _format_capi_error(lib: Any, op_label: str, status: int) -> str:
    """Format native C-API error message including ``qf_last_error()`` diagnostic when present."""
    detail = ""
    if lib is not None and callable(getattr(lib, "qf_last_error", None)):
        try:
            detail = str(_qfe.last_err(lib) or "").strip()
        except Exception:  # noqa: BLE001
            try:
                raw = lib.qf_last_error()
                detail = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
                detail = detail.strip()
            except Exception:  # noqa: BLE001
                detail = ""
    if int(status) == _qf_capi.QF_ERR_AUTH:
        return _qfe._format_license_auth_error(  # noqa: SLF001
            detail,
            f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
            emit_event=True,
        )
    msg = f"{op_label} failed (status {status})"
    if detail and detail != "(none)":
        return f"{msg}: {detail}"
    return msg


def _resolve_vsr_compute_dtype(
    lib: Any,
    device_id: Any,
    step_device: Any,
    torch_mod: Any,
    fallback_dtype: Any = None,
) -> Any:
    """Resolve native compute dtype (FP16 on SM<80, BF16 on SM>=80) for VSR/PSSR C-API."""
    eff_id = int(device_id) if isinstance(device_id, int) and not isinstance(device_id, bool) and device_id >= 0 else 0
    dev_type = getattr(step_device, "type", None)
    dev_idx = getattr(step_device, "index", None)
    if dev_type == "cuda" and dev_idx is not None:
        eff_id = int(dev_idx)

    if lib is not None and callable(getattr(lib, "qf_device_query_caps", None)):
        try:
            caps = _qfe.query_device_caps(lib, eff_id)
            arch_code = int(getattr(caps, "arch_code", 0) or 0)
            if arch_code > 0:
                return (
                    torch_mod.float16
                    if arch_code < _qfe._MIN_NATIVE_BF16_SM  # noqa: SLF001
                    else torch_mod.bfloat16
                )
        except Exception:  # noqa: BLE001
            pass

    if dev_type == "cuda":
        cuda_mod = getattr(torch_mod, "cuda", None)
        cap_fn = getattr(cuda_mod, "get_device_capability", None)
        if callable(cap_fn):
            try:
                major, minor = cap_fn(eff_id)
                return (
                    torch_mod.float16
                    if (int(major) * 10 + int(minor)) < _qfe._MIN_NATIVE_BF16_SM  # noqa: SLF001
                    else torch_mod.bfloat16
                )
            except Exception:  # noqa: BLE001
                pass
        return torch_mod.bfloat16 if _qfe.device_supports_native_bf16(step_device, lib=lib) else torch_mod.float16

    if not isinstance(lib, ctypes.CDLL) and fallback_dtype in (torch_mod.float16, torch_mod.bfloat16):
        return fallback_dtype
    return torch_mod.bfloat16


def _encode_seedvr2_cond_17ch(
    lib: Any,
    *,
    vae_ctx: Any,
    lq_bcthw: Any,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    out_h: int,
    out_w: int,
    qf_dtype: int,
    act_dtype: Any,
    step_device: Any,
    cond_latent: Any | None,
    vae_tile_size: int = 0,
    vae_overlap: int = 0,
    torch_mod: Any,
) -> Any:
    """Build SeedVR2 17-channel conditioning ``[B, 17, T_lat, H_lat, W_lat]`` (16ch VAE latent + 1ch mask)."""
    b, _, t, _, _ = (int(d) for d in lq_bcthw.shape)
    expected_cond_shape = (b, c_lat + 1, t_lat, h_lat, w_lat)
    if cond_latent is not None:
        if tuple(int(d) for d in cond_latent.shape) != expected_cond_shape:
            raise ValueError(
                f"SeedVR2 cond_latent shape {tuple(cond_latent.shape)} != expected {expected_cond_shape}"
            )
        return cond_latent.to(device=step_device, dtype=act_dtype).contiguous()

    encode_fn = getattr(lib, "qf_vae_encode", None)
    has_full_handle_enc = callable(getattr(vae_ctx, "encode", None)) and _qfe.has_native_vae_encode_api(lib)
    if vae_ctx is None or (not has_full_handle_enc and not callable(encode_fn)):
        raise RuntimeError(
            "SeedVR2 requires vae_ctx with qf_vae_encode (or pre-encoded 17ch cond_latent) to encode conditioning"
        )

    lq_scaled = _resize_bcthw_video(lq_bcthw, out_h, out_w, torch_mod, target_dtype=act_dtype)
    if _device_key(lq_scaled.device) != _device_key(step_device) or lq_scaled.dtype != act_dtype:
        lq_scaled = lq_scaled.to(device=step_device, dtype=act_dtype).contiguous()

    alloc_zeros = getattr(torch_mod, "zeros", torch_mod.empty)
    enc_lat = alloc_zeros((b, c_lat, t_lat, h_lat, w_lat), dtype=act_dtype, device=step_device)
    new_ep = getattr(vae_ctx, "new_encode_params", None)
    def_ep = getattr(lib, "qf_default_vae_encode_params", None)
    if callable(new_ep):
        ep = new_ep()
    elif callable(def_ep):
        ep = def_ep()
    else:
        ep = _qf_capi.QFVaeEncodeParams()

    ep.struct_size = ctypes.sizeof(_qf_capi.QFVaeEncodeParams)
    ep.pixels_in = int(lq_scaled.data_ptr())
    ep.dims = _DIM5(b, 3, t, out_h, out_w)
    ep.pixels_dtype = int(qf_dtype)
    ep.out_dtype = int(qf_dtype)
    ep.in_layout = _qf_capi.QF_VAE_LAYOUT_BCTHW
    ep.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    if int(vae_tile_size) > 0:
        eff_tile = max(16, (int(vae_tile_size) // 16) * 16)
        eff_ov = max(0, (int(vae_overlap) // 16) * 16)
        if eff_ov >= eff_tile:
            eff_ov = max(0, ((eff_tile // 2) // 16) * 16)
        ep.tile_h = eff_tile
        ep.tile_w = eff_tile
        ep.tile_overlap = eff_ov
    enc_flags = _qfe._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM  # noqa: SLF001
    if lq_scaled.device.type == "cpu":
        enc_flags |= _qfe._QF_VAE_ENC_FLAG_PIXELS_IS_HOST  # noqa: SLF001
    if enc_lat.device.type == "cpu":
        enc_flags |= _qfe._QF_VAE_ENC_FLAG_OUTPUT_IS_HOST  # noqa: SLF001
    ep.flags = int(enc_flags)
    if hasattr(ep, "producer_stream"):
        ep.producer_stream = _cuda_stream_ptr(lq_scaled.device, torch_mod)

    q_shape_fn = getattr(lib, "qf_vae_query_encode_output_shape", None)
    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    if has_full_handle_enc and callable(getattr(vae_ctx, "query_encode_output_shape", None)):
        q_dims, q_bytes = vae_ctx.query_encode_output_shape(ep)
        if all(d > 0 for d in q_dims) and (
            q_dims != tuple(int(d) for d in enc_lat.shape)
            or q_bytes > int(enc_lat.numel()) * int(enc_lat.element_size())
        ):
            enc_lat = alloc_zeros(q_dims, dtype=act_dtype, device=step_device)
    elif callable(q_shape_fn):
        q_dims_arr = (ctypes.c_int32 * 5)()
        q_bytes_u64 = ctypes.c_uint64(0)
        st_q = int(q_shape_fn(vae_ptr, ctypes.byref(ep), q_dims_arr, ctypes.byref(q_bytes_u64)))
        if st_q != _qf_capi.QF_OK:
            raise RuntimeError(_format_capi_error(lib, "qf_vae_query_encode_output_shape", st_q))
        q_dims = tuple(int(q_dims_arr[i]) for i in range(5))
        if all(d > 0 for d in q_dims) and (
            q_dims != tuple(int(d) for d in enc_lat.shape)
            or int(q_bytes_u64.value) > int(enc_lat.numel()) * int(enc_lat.element_size())
        ):
            enc_lat = alloc_zeros(q_dims, dtype=act_dtype, device=step_device)

    ep.latent_out = int(enc_lat.data_ptr())
    ep.latent_out_capacity = int(enc_lat.numel()) * int(enc_lat.element_size())
    if has_full_handle_enc:
        vae_ctx.encode(ep)
    else:
        st_enc = int(encode_fn(vae_ptr, ctypes.byref(ep)))
        if st_enc != _qf_capi.QF_OK:
            raise RuntimeError(_format_capi_error(lib, "qf_vae_encode", st_enc))
    del lq_scaled

    mask_ones = torch_mod.ones(
        (b, 1, int(enc_lat.shape[2]), int(enc_lat.shape[3]), int(enc_lat.shape[4])),
        dtype=enc_lat.dtype,
        device=enc_lat.device,
    )
    return torch_mod.cat([enc_lat, mask_ones], dim=1).contiguous()


def _cuda_stream_ptr(device: Any, torch_mod: Any | None) -> int:
    """Return active CUDA stream handle (0x1 sentinel for default stream), or 0 without CUDA."""
    if torch_mod is None or getattr(device, "type", None) != "cuda":
        return 0
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return 0
    is_avail = getattr(cuda_mod, "is_available", None)
    if callable(is_avail) and not is_avail():
        return 0
    cur_fn = getattr(cuda_mod, "current_stream", None)
    if not callable(cur_fn):
        return 0
    raw = int(getattr(cur_fn(device), "cuda_stream", 0) or 0)
    return raw if raw != 0 else 1


def _sample_seeded_latent(
    shape: tuple[int, ...],
    seed: int,
    dtype: Any,
    device: Any,
    torch_mod: Any,
    *,
    scale: float = 1.0,
) -> Any:
    """Generate deterministic CPU-seeded standard Gaussian latent noise on ``device``."""
    gen = torch_mod.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
    noise_f32 = torch_mod.randn(shape, generator=gen, dtype=torch_mod.float32)
    if scale != 1.0:
        noise_f32 = noise_f32 * float(scale)
    return noise_f32.to(device=device, dtype=dtype).contiguous()


def _decode_vsr_latent(
    lib: Any,
    *,
    arch: str,
    vae_arch: str,
    vae_ctx: Any,
    velocity_buf: Any,
    out_rgb: Any,
    dec_cond: Any | None,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    qf_dtype: int,
    tile_index: int,
    detail: float,
    reset_cache: bool,
    dec_bytes: bytes,
    vae_tile_size: int = 0,
    vae_overlap: int = 0,
    spatial_scale: int = 8,
    step_device: Any | None = None,
    torch_mod: Any | None = None,
) -> None:
    """Decode VSR latent via ``qf_vae_decode`` (SeedVR2 / wan21_causal3d) or ``qf_vae_decode_cond``."""
    if vae_ctx is None:
        raise RuntimeError(f"QuantFunc VSR arch={arch!r} requires a live vae_ctx for decode")
    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    eff_dev = step_device if step_device is not None else velocity_buf.device
    stream_ptr = _cuda_stream_ptr(eff_dev, torch_mod)
    base_flags = 0
    if arch == "seedvr2" or vae_arch == "wan21_causal3d":
        base_flags |= _qf_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM
    if velocity_buf.device.type == "cpu":
        base_flags |= _qf_capi.QF_VAE_FLAG_LATENT_IS_HOST
    if out_rgb.device.type == "cpu":
        base_flags |= _qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST
    out_dtype_map: dict[Any, int] = {}
    if torch_mod is not None:
        for attr_name, dt_code in (
            ("float32", _qf_capi.QF_DTYPE_FP32),
            ("float16", _qf_capi.QF_DTYPE_FP16),
            ("bfloat16", _qf_capi.QF_DTYPE_BF16),
        ):
            dt_obj = getattr(torch_mod, attr_name, None)
            if dt_obj is not None:
                out_dtype_map[dt_obj] = dt_code
    out_qf_dtype = int(out_dtype_map.get(getattr(out_rgb, "dtype", None), qf_dtype))

    if arch == "seedvr2" or vae_arch == "wan21_causal3d":
        new_dp = getattr(vae_ctx, "new_decode_params", None)
        def_dp = getattr(lib, "qf_default_vae_decode_params", None)
        if callable(new_dp):
            dp = new_dp()
        elif callable(def_dp):
            dp = def_dp()
        else:
            dp = _qf_capi.QFVaeDecodeParams()
        dp.struct_size = ctypes.sizeof(_qf_capi.QFVaeDecodeParams)
        dp.latent_in = int(velocity_buf.data_ptr())
        dp.pixels_out = int(out_rgb.data_ptr())
        dp.pixels_out_capacity = int(out_rgb.numel()) * int(out_rgb.element_size())
        dp.dims = _DIM5(int(out_rgb.shape[0]), c_lat, t_lat, h_lat, w_lat)
        dp.latent_dtype = int(qf_dtype)
        dp.out_dtype = int(out_qf_dtype)
        dp.out_layout = _qf_capi.QF_VAE_LAYOUT_BTHWC
        dp.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
        dp.flags = int(base_flags)
        if arch == "seedvr2" and int(vae_tile_size) > 0:
            s_div = max(1, int(spatial_scale))
            lat_tile = max(1, int(vae_tile_size) // s_div)
            lat_ov = max(0, int(vae_overlap) // s_div)
            if lat_ov >= lat_tile:
                lat_ov = max(0, lat_tile // 2)
            dp.tile_h = lat_tile
            dp.tile_w = lat_tile
            dp.tile_overlap = lat_ov
        if hasattr(dp, "producer_stream"):
            dp.producer_stream = stream_ptr
        if dec_bytes:
            dp._opts = dec_bytes
            dp.options_json = dec_bytes
        dec_fn = getattr(lib, "qf_vae_decode", None)
        if callable(getattr(vae_ctx, "decode", None)) and _qfe.has_native_vae_api(lib):
            vae_ctx.decode(dp)
        elif callable(dec_fn):
            st_dec = int(dec_fn(vae_ptr, ctypes.byref(dp)))
            if st_dec != _qf_capi.QF_OK:
                raise RuntimeError(_format_capi_error(lib, "qf_vae_decode", st_dec))
        else:
            raise RuntimeError(f"QuantFunc native runtime lacks qf_vae_decode for {arch} ({vae_arch}) decode")
        return

    assert dec_cond is not None
    abi = vsr_abi()
    dp = lib.qf_default_vae_decode_cond_params()
    dp.struct_size = ctypes.sizeof(QFVaeDecodeCondParams)
    dp.base.struct_size = ctypes.sizeof(_qfe._QFVaeDecodeParams)
    dp.base.latent_in = int(velocity_buf.data_ptr())
    dp.base.pixels_out = int(out_rgb.data_ptr())
    dp.base.pixels_out_capacity = int(out_rgb.numel()) * int(out_rgb.element_size())
    dp.base.dims = _DIM5(int(out_rgb.shape[0]), c_lat, t_lat, h_lat, w_lat)
    dp.base.latent_dtype = int(qf_dtype)
    dp.base.out_dtype = int(out_qf_dtype)
    dp.base.out_layout = _qf_capi.QF_VAE_LAYOUT_BTHWC
    dp.base.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    dp.base.flags = int(base_flags)
    if hasattr(dp.base, "producer_stream"):
        dp.base.producer_stream = stream_ptr
    if dec_bytes:
        dp._opts = dec_bytes
        dp.base.options_json = dec_bytes
    dp.cond_pixels = int(dec_cond.data_ptr())
    dp.cond_pixels_bytes = int(dec_cond.numel()) * int(dec_cond.element_size())
    dp.cond_dims = _DIM5(*(int(d) for d in dec_cond.shape))
    dp.cond_dtype = int(qf_dtype)
    dp.cond_layout = _qf_capi.QF_VAE_LAYOUT_BTHWC
    dp.cond_color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    dp.tile_index = int(tile_index)
    dp.detail = float(detail)
    cond_flags = abi.vae_cond_flag_reset_stream_mem if reset_cache else abi.vae_cond_flag_stream_continue
    if dec_cond.device.type == "cpu":
        cond_flags |= abi.vae_cond_flag_is_host
    dp.cond_flags = int(cond_flags)
    st_dec = int(lib.qf_vae_decode_cond(vae_ptr, ctypes.byref(dp)))
    if st_dec != _qf_capi.QF_OK:
        raise RuntimeError(_format_capi_error(lib, "qf_vae_decode_cond", st_dec))


def execute_native_vsr_step(
    lib: Any,
    *,
    xfm_ctx: Any,
    vae_ctx: Any,
    tile_rgb: Any,
    out_h: int,
    out_w: int,
    sigma: float,
    seed: int,
    arch: str | None = None,
    vae_arch: str | None = None,
    reset_cache: bool = True,
    stream_chunk_index: int = 0,
    tile_index: int = 0,
    topk_ratio: float = 0.0,
    kv_ratio: float = 0.0,
    local_range: int = 0,
    upscale_factor: int = 0,
    detail: float = 1.0,
    step_extra_json: Mapping[str, Any] | None = None,
    decode_cond_json: Mapping[str, Any] | None = None,
    cond_latent: Any | None = None,
    context_emb: Any | None = None,
    vae_tile_size: int | None = None,
    vram_budget_mb: int | None = None,
    manifest: Mapping[str, Any] | None = None,
    torch_mod: Any = None,
    phase: str = "both",
    phase_state: Mapping[str, Any] | None = None,
) -> Any:
    """Invoke ABI v17 session + #76 qf_xfm_step_vsr and VAE decode (#78 / qf_vae_decode) for one tile chunk."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    if phase not in ("both", "dit", "vae"):
        raise ValueError(f"Unsupported execute_native_vsr_step phase {phase!r}")
    if not has_vsr_capi(lib):
        raise RuntimeError("QuantFunc native runtime with ABI v17 VSR exports is required")
    assert_vsr_engine_version(lib)
    abi = vsr_abi()

    eff_arch = str(arch or (manifest.get("family") if isinstance(manifest, Mapping) else None) or "seedvr2").strip().lower()
    if eff_arch not in VALID_VSR_ARCHES:
        raise ValueError(f"Unsupported VSR architecture {eff_arch!r}; expected one of {VALID_VSR_ARCHES}")
    eff_manifest = (
        manifest
        if (isinstance(manifest, Mapping) and isinstance(manifest.get("vsr_config"), Mapping))
        else load_vsr_manifest(eff_arch)
    )
    vcfg = eff_manifest["vsr_config"]
    eff_vae_arch = str(vae_arch or vcfg.get("vae_arch", ""))
    lim = vsr_limits()
    scope = _current_vsr_session_scope()
    is_low_vram = bool(
        (scope is not None and scope.low_vram_mode)
        or (
            vram_budget_mb is not None
            and 0 < int(vram_budget_mb) * 1024 * 1024 <= lim.low_vram_threshold_bytes
        )
    )

    if decode_cond_json:
        dec_opts = _qfe.validate_session_options(dict(decode_cond_json))
        dec_bytes = json.dumps(dec_opts, sort_keys=True).encode("utf-8")
    else:
        dec_bytes = b""

    if phase == "vae":
        if not isinstance(phase_state, Mapping):
            raise ValueError("phase='vae' requires a valid phase_state dictionary from phase='dit'")
        decode_latent = phase_state["decode_latent"]
        dec_cond = phase_state["dec_cond"]
        step_device = phase_state["step_device"]
        orig_device = phase_state["orig_device"]
        compute_dtype = phase_state["compute_dtype"]
        compute_qf_dtype = int(phase_state["compute_qf_dtype"])
        b_p = int(phase_state["b"])
        t_p = int(phase_state["t"])
        c_lat_p = int(phase_state["c_lat"])
        t_lat_p = int(phase_state["t_lat"])
        h_lat_p = int(phase_state["h_lat"])
        w_lat_p = int(phase_state["w_lat"])
        dec_out_frames = int(phase_state["dec_out_frames"])
        eff_vae_tile_size = int(phase_state["eff_vae_tile_size"])
        vae_overlap = int(phase_state["vae_overlap"])
        s_scale = int(phase_state["s_scale"])
        use_host_stream_out = (
            eff_vae_arch in ("relayvsr_flash", "flashvsr_tc", "flashvsr_tcdecoder")
            and getattr(step_device, "type", None) == "cuda"
            and getattr(orig_device, "type", None) == "cpu"
            and not (scope is not None and scope.prefer_gpu_output)
        )
        if use_host_stream_out:
            out_shape = (b_p, dec_out_frames, out_h, out_w, 3)
            alloc_empty = getattr(torch_mod, "empty", torch_mod.zeros)
            try:
                out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu", pin_memory=False)
            except (TypeError, RuntimeError):
                out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu")
        else:
            out_rgb = torch_mod.zeros((b_p, dec_out_frames, out_h, out_w, 3), dtype=compute_dtype, device=step_device)
        _decode_vsr_latent(
            lib,
            arch=eff_arch,
            vae_arch=eff_vae_arch,
            vae_ctx=vae_ctx,
            velocity_buf=decode_latent,
            out_rgb=out_rgb,
            dec_cond=dec_cond,
            c_lat=c_lat_p,
            t_lat=t_lat_p,
            h_lat=h_lat_p,
            w_lat=w_lat_p,
            qf_dtype=compute_qf_dtype,
            tile_index=tile_index,
            detail=detail,
            reset_cache=reset_cache,
            dec_bytes=dec_bytes,
            vae_tile_size=eff_vae_tile_size,
            vae_overlap=vae_overlap,
            spatial_scale=s_scale,
            step_device=step_device,
            torch_mod=torch_mod,
        )
        del decode_latent, dec_cond
        _cuda_empty_cache_best_effort(torch_mod, step_device)
        res_frames = out_rgb[0, :t_p]
        if scope is not None and scope.prefer_gpu_output and getattr(step_device, "type", None) == "cuda":
            return res_frames.to(dtype=torch_mod.float32)
        if (
            getattr(res_frames, "dtype", None) == torch_mod.float32
            and _device_key(res_frames.device) == _device_key(orig_device)
        ):
            return res_frames
        return res_frames.to(device=orig_device, dtype=torch_mod.float32)

    sess_begin_fn = getattr(lib, "qf_xfm_session_begin", None)
    sess_end_fn = getattr(lib, "qf_xfm_session_end", None)
    if not callable(sess_begin_fn) or not callable(sess_end_fn):
        raise RuntimeError(
            "QuantFunc native runtime must expose qf_xfm_session_begin and qf_xfm_session_end for qf_xfm_step_vsr"
        )

    orig_device = tile_rgb.device
    step_device = _resolve_vsr_step_device(lib, xfm_ctx, orig_device, torch_mod)
    lq_src = tile_rgb
    if lq_src.dtype not in (torch_mod.float32, torch_mod.float16, torch_mod.bfloat16):
        lq_src = lq_src.float()
    b = 1
    t, in_h, in_w, _ = (int(d) for d in lq_src.shape)

    c_lat, t_lat, h_lat, w_lat, keyframes, eff_scale = _resolve_vsr_step_geometry(
        eff_arch,
        eff_manifest,
        vcfg,
        t=t,
        in_h=in_h,
        in_w=in_w,
        out_h=out_h,
        out_w=out_w,
        upscale_factor=upscale_factor,
        vae_arch=eff_vae_arch,
        reset_cache=reset_cache,
    )

    step_opts: dict[str, Any] = {"vsr_tile_index": int(tile_index)}
    if step_extra_json:
        allowed_step_keys = {"vsr_tile_index", "vsr_lcsa"}
        bad_step_keys = sorted(k for k in step_extra_json if k not in allowed_step_keys)
        if bad_step_keys:
            raise ValueError(f"CA_VSR_OKEY: disallowed step_vsr options_json key(s): {bad_step_keys}")
        step_opts.update(step_extra_json)
    step_opts = _qfe.validate_session_options(step_opts)
    cond_bytes = json.dumps(step_opts, sort_keys=True).encode("utf-8")

    # Strip per-tile/dynamic step keys (vsr_tile_index, vsr_lcsa) from session-level options_json.
    # For FlashVSR TCDecoder streaming, chunk 0 (reset_cache=True) has t_lat=(t-1)//4 while chunk >=1
    # (reset_cache=False, t%4==0) has t_lat=t//4; hoist the upper bound max(t_lat, t//t_scale) so
    # consecutive chunks reuse the same hoisted session without wiping streaming lq_proj_/lcsa_attn_.
    sess_t_lat = t_lat
    if eff_arch == "flashvsr" and eff_vae_arch != "wan21_causal3d" and t > 1:
        t_scale_sess = max(1, int(vcfg.get("temporal_scale", 4)))
        sess_t_lat = max(t_lat, t // t_scale_sess)
    sess_opts = _qfe.validate_session_options({"num_frames": sess_t_lat})
    sess_opt_bytes = json.dumps(sess_opts, sort_keys=True).encode("utf-8")

    dtype_map = {
        torch_mod.float32: _qf_capi.QF_DTYPE_FP32,
        torch_mod.float16: _qf_capi.QF_DTYPE_FP16,
        torch_mod.bfloat16: _qf_capi.QF_DTYPE_BF16,
    }
    eff_dev_id = (
        step_device.index
        if getattr(step_device, "type", None) == "cuda" and getattr(step_device, "index", None) is not None
        else getattr(xfm_ctx, "device_id", 0)
    )
    compute_dtype = _resolve_vsr_compute_dtype(
        lib,
        eff_dev_id,
        step_device,
        torch_mod,
        fallback_dtype=lq_src.dtype,
    )
    compute_qf_dtype = dtype_map[compute_dtype]

    if eff_arch != "relayvsr":
        lq_dev = lq_src.to(device=step_device) if _device_key(lq_src.device) != _device_key(step_device) else lq_src
        lq_bthwc = lq_dev.unsqueeze(0).contiguous()
        lq_bcthw = lq_bthwc.permute(0, 4, 1, 2, 3).contiguous()
        del lq_dev, lq_bthwc
    else:
        lq_bcthw = None

    raw_sigma = float(sigma)
    if not math.isfinite(raw_sigma) or raw_sigma < 0.0:
        raise ValueError(f"sigma must be finite and >= 0.0, got {sigma!r}")

    ctx_dev: Any | None = None
    if context_emb is not None:
        if eff_arch != "seedvr2":
            raise ValueError(f"context_emb is only supported for SeedVR2, got arch={eff_arch!r}")
        if not hasattr(context_emb, "shape") or not hasattr(context_emb, "ndim"):
            raise ValueError(f"context_emb must be a tensor with [L, txt_in_dim] or [1|B, L, txt_in_dim], got {type(context_emb).__name__}")
        if not bool(torch_mod.isfinite(context_emb).all().item()):
            raise ValueError("SeedVR2 context_emb contains NaN or Inf values")
        exp_txt_dim = int(vcfg.get("txt_in_dim", 5120))
        ctx_ndim = int(context_emb.ndim)
        if ctx_ndim == 2:
            if int(context_emb.shape[0]) <= 0 or int(context_emb.shape[1]) != exp_txt_dim:
                raise ValueError(
                    f"SeedVR2 2D context_emb must have shape [L > 0, {exp_txt_dim}], got {tuple(int(d) for d in context_emb.shape)}"
                )
            ctx_3d = context_emb.unsqueeze(0)
        elif ctx_ndim == 3:
            if (
                int(context_emb.shape[0]) not in (1, b)
                or int(context_emb.shape[1]) <= 0
                or int(context_emb.shape[2]) != exp_txt_dim
            ):
                raise ValueError(
                    f"SeedVR2 3D context_emb must have shape [1|{b}, L > 0, {exp_txt_dim}], got {tuple(int(d) for d in context_emb.shape)}"
                )
            ctx_3d = context_emb
        else:
            raise ValueError(
                f"SeedVR2 context_emb must be 2D or 3D, got {ctx_ndim}D shape {tuple(int(d) for d in context_emb.shape)}"
            )
        ctx_dev = ctx_3d.to(device=step_device, dtype=compute_dtype).contiguous()

    if vae_tile_size is not None:
        eff_vae_tile_size = max(0, int(vae_tile_size))
    elif (not is_low_vram) and (vram_budget_mb is not None and int(vram_budget_mb) == 0):
        eff_vae_tile_size = 0
    elif is_low_vram and eff_vae_arch == "seedvr2_causal3d":
        # Delegate to C++ SeedVR2CausalVae::resolveSeedVR2DefaultTilePixels() (256 px under <= 7 GiB)
        # instead of forcing the 512 px manifest default (+2.0 GiB 3D conv activation spike).
        eff_vae_tile_size = 0
    else:
        eff_vae_tile_size = int(vcfg.get("vae_tile_size", 0) or 0)
    vae_overlap = int(vcfg.get("vae_overlap", 0) or 0)
    s_scale = max(1, int(vcfg.get("spatial_scale", 8) or 8))

    if eff_arch == "seedvr2":
        eff_sigma = min(1.0, raw_sigma)
        noise_amp = raw_sigma if raw_sigma > 1.0 else 1.0
        step_cond = _encode_seedvr2_cond_17ch(
            lib,
            vae_ctx=vae_ctx,
            lq_bcthw=lq_bcthw,
            c_lat=c_lat,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            out_h=out_h,
            out_w=out_w,
            qf_dtype=compute_qf_dtype,
            act_dtype=compute_dtype,
            step_device=step_device,
            cond_latent=cond_latent,
            vae_tile_size=eff_vae_tile_size,
            vae_overlap=vae_overlap,
            torch_mod=torch_mod,
        )
        if is_low_vram and vae_ctx is not None:
            _release_vae_vram_best_effort(lib, vae_ctx)
            _cuda_empty_cache_best_effort(torch_mod, step_device)
        dec_cond: Any | None = None
        t_scale = max(1, int(vcfg.get("temporal_scale", 4)))
        dec_out_frames = 1 if t_lat == 1 else max(t, 1 + (t_lat - 1) * t_scale)
        latent_buf = _sample_seeded_latent(
            (b, c_lat, t_lat, h_lat, w_lat),
            seed,
            compute_dtype,
            step_device,
            torch_mod,
            scale=noise_amp,
        )
    elif eff_arch == "relayvsr":
        eff_sigma = raw_sigma
        assert keyframes is not None
        kf_src = lq_src[keyframes].unsqueeze(0)
        kf_dev = kf_src.to(device=step_device) if _device_key(kf_src.device) != _device_key(step_device) else kf_src
        kf_bcthw = kf_dev.permute(0, 4, 1, 2, 3)
        step_cond = (kf_bcthw.float() * 2.0 - 1.0).to(dtype=compute_dtype).contiguous()
        del kf_src, kf_dev, kf_bcthw
        if is_low_vram or phase == "dit":
            dec_cond = lq_src.unsqueeze(0).to(dtype=compute_dtype).contiguous()
        else:
            dec_cond = lq_src.unsqueeze(0).to(device=step_device, dtype=compute_dtype).contiguous()
        dec_out_frames = t
        latent_buf = _sample_seeded_latent(
            (b, c_lat, t_lat, h_lat, w_lat), seed, compute_dtype, step_device, torch_mod
        )
    else:  # flashvsr
        eff_sigma = raw_sigma
        lq_out_bcthw = _resize_bcthw_video(
            lq_bcthw,
            out_h,
            out_w,
            torch_mod,
            mode="bicubic",
            target_dtype=compute_dtype,
        )
        t_scale = max(1, int(vcfg.get("temporal_scale", 4)))
        if eff_vae_arch == "wan21_causal3d":
            dec_cond = None
            dec_out_frames = 1 if t_lat == 1 else max(t, 1 + (t_lat - 1) * t_scale)
        else:
            trim = int(vcfg.get("first_chunk_trim", 3)) if reset_cache else 0
            f_est = max(1, t_lat * t_scale - trim)
            dec_slice = lq_out_bcthw[:, :, : min(t, f_est), :, :].permute(0, 2, 3, 4, 1)
            dec_cond = dec_slice.to(device="cpu").contiguous() if is_low_vram else dec_slice.contiguous()
            del dec_slice
            dec_out_frames = f_est
        step_cond = lq_out_bcthw * 2.0
        if callable(getattr(step_cond, "sub_", None)):
            step_cond.sub_(1.0)
        else:
            step_cond = step_cond - 1.0
        step_cond = step_cond.to(dtype=compute_dtype).contiguous()
        del lq_out_bcthw
        latent_buf = _sample_seeded_latent(
            (b, c_lat, t_lat, h_lat, w_lat), seed, compute_dtype, step_device, torch_mod
        )

    del lq_bcthw, lq_src
    velocity_buf = torch_mod.zeros_like(latent_buf)

    sp = lib.qf_default_step_vsr_params()
    sp.struct_size = ctypes.sizeof(QFStepVsrParams)
    sp.base.struct_size = ctypes.sizeof(_qf_capi.QFStepParams)
    sp.base.latent_in = int(latent_buf.data_ptr())
    sp.base.velocity_out = int(velocity_buf.data_ptr())
    sp.base.velocity_out_capacity = int(velocity_buf.numel()) * int(velocity_buf.element_size())
    sp.base.dims = _DIM5(b, c_lat, t_lat, h_lat, w_lat)
    sp.base.dtype = compute_qf_dtype
    if ctx_dev is not None:
        sp.base.context = int(ctx_dev.data_ptr())
        sp.base.context_dims = (ctypes.c_int32 * 3)(
            int(ctx_dev.shape[0]), int(ctx_dev.shape[1]), int(ctx_dev.shape[2])
        )
    else:
        sp.base.context = None
        sp.base.context_dims = (ctypes.c_int32 * 3)(0, 0, 0)
    sp.base.context_dtype = compute_qf_dtype
    sp.base.sigma = float(eff_sigma)
    sp.base.step_index = 0
    sp.base.total_steps = 1
    sp.base.cfg_context_key = int(seed) & ((1 << 64) - 1)
    stream_ptr = _cuda_stream_ptr(step_device, torch_mod)
    if hasattr(sp.base, "producer_stream"):
        sp.base.producer_stream = stream_ptr
    sp.cond_tensor = int(step_cond.data_ptr())
    sp.cond_tensor_bytes = int(step_cond.numel()) * int(step_cond.element_size())
    sp.cond_dims = _DIM5(*(int(d) for d in step_cond.shape))
    sp.cond_dtype = compute_qf_dtype
    sp.stream_chunk_index = int(stream_chunk_index)
    sp.tile_index = int(tile_index)
    flags = abi.step_flag_reset_cache if reset_cache else 0
    if step_cond.device.type == "cpu":
        flags |= abi.step_flag_cond_is_host
    sp.vsr_flags = flags
    sp.topk_ratio = float(topk_ratio)
    sp.kv_ratio = float(kv_ratio)
    sp.local_range = int(local_range)
    sp.upscale_factor = int(eff_scale) if eff_arch in ("relayvsr", "flashvsr") else int(upscale_factor)
    sp._opts = cond_bytes
    sp.options_json = cond_bytes

    xfm_ptr = getattr(xfm_ctx, "xfm", xfm_ctx)
    default_bp_fn = getattr(lib, "qf_default_session_begin_params", None)
    bp = default_bp_fn() if callable(default_bp_fn) else _qf_capi.QFSessionBeginParams()
    bp.struct_size = ctypes.sizeof(_qf_capi.QFSessionBeginParams)
    bp.width = int(out_w)
    bp.height = int(out_h)
    bp.num_steps = 1
    if ctx_dev is not None:
        max_ctx_dims = (int(ctx_dev.shape[0]), int(ctx_dev.shape[1]), int(ctx_dev.shape[2]))
        bp.max_context_dims = (ctypes.c_int32 * 3)(*max_ctx_dims)
    else:
        max_ctx_dims = (0, 0, 0)
    bp.cond_dtype = compute_qf_dtype
    if hasattr(bp, "producer_stream"):
        bp.producer_stream = stream_ptr
    bp._opts = sess_opt_bytes
    bp.options_json = sess_opt_bytes

    # Streaming vsr_session_scope callers keep FlashVSR sessions hoisted across consecutive chunks
    # to preserve lq_proj_/lcsa_attn_ streaming cache. Spatial tile runs via run_tiled_upscale
    # reset cache per tile (reset_cache=True) and set hoist_flashvsr_low_vram=False under
    # low_vram_mode so DiT closes and unloads idle buffers before TCDecoder avoids 6 GB OOM.
    explicit_mid_unload = (
        vram_budget_mb is not None
        and 0 < int(vram_budget_mb) * 1024 * 1024 <= lim.t4_mid_vram_unload_bytes
    )
    scope_flash_hoist = True if scope is None else bool(getattr(scope, "hoist_flashvsr_low_vram", True))
    mid_vram_flash_unload = (
        eff_arch == "flashvsr"
        and reset_cache
        and (explicit_mid_unload or not scope_flash_hoist)
    )
    hoist_flashvsr = (eff_arch == "flashvsr") and scope_flash_hoist and (not mid_vram_flash_unload)
    allow_hoist = (
        True
        if phase == "dit"
        else ((hoist_flashvsr or (not is_low_vram)) and not mid_vram_flash_unload)
    )
    reuse_key = (
        id(lib),
        _ptr_identity(xfm_ptr),
        int(t),
        int(compute_qf_dtype),
        1,
        max_ctx_dims,
        sess_opt_bytes,
    )
    sess_ptr_val, owns_session = _acquire_or_reuse_vsr_session(
        lib,
        xfm_ptr=xfm_ptr,
        bp=bp,
        reuse_key=reuse_key,
        allow_hoist=allow_hoist,
    )
    if phase != "dit" and hoist_flashvsr and is_low_vram and scope is not None:
        scope.deferred_unload_targets.append((lib, xfm_ptr))

    step_ok = False
    try:
        st_step = int(lib.qf_xfm_step_vsr(sess_ptr_val, ctypes.byref(sp)))
        if st_step != _qf_capi.QF_OK:
            raise RuntimeError(_format_capi_error(lib, "qf_xfm_step_vsr", st_step))
        step_ok = True
    except BaseException:
        if not owns_session and scope is not None:
            _close_scope_session(scope, suppress_errors=True)
        raise
    finally:
        if owns_session:
            st_end = int(sess_end_fn(sess_ptr_val))
            if st_end != _qf_capi.QF_OK and step_ok:
                raise RuntimeError(_format_capi_error(lib, "qf_xfm_session_end", st_end))

    decode_latent = (latent_buf.float() - float(eff_sigma) * velocity_buf.float()).to(
        dtype=compute_dtype
    ).contiguous()
    del step_cond, latent_buf, velocity_buf

    if phase == "dit":
        decode_latent_host = (
            decode_latent.to(device=orig_device)
            if _device_key(decode_latent.device) != _device_key(orig_device)
            else decode_latent
        )
        del decode_latent
        return {
            "decode_latent": decode_latent_host,
            "dec_cond": dec_cond,
            "c_lat": c_lat,
            "t_lat": t_lat,
            "h_lat": h_lat,
            "w_lat": w_lat,
            "compute_dtype": compute_dtype,
            "compute_qf_dtype": compute_qf_dtype,
            "dec_out_frames": dec_out_frames,
            "eff_vae_tile_size": eff_vae_tile_size,
            "vae_overlap": vae_overlap,
            "s_scale": s_scale,
            "b": b,
            "t": t,
            "step_device": step_device,
            "orig_device": orig_device,
        }

    if (is_low_vram or mid_vram_flash_unload) and not hoist_flashvsr:
        _release_xfm_workspace_best_effort(lib, xfm_ptr)
        _cuda_empty_cache_best_effort(torch_mod, step_device)

    use_host_stream_out = (
        (
            eff_vae_arch in ("relayvsr_flash", "flashvsr_tc", "flashvsr_tcdecoder")
            or (is_low_vram and eff_vae_arch == "seedvr2_causal3d")
        )
        and getattr(step_device, "type", None) == "cuda"
        and getattr(orig_device, "type", None) == "cpu"
        and not (scope is not None and scope.prefer_gpu_output)
    )
    if use_host_stream_out:
        out_shape = (b, dec_out_frames, out_h, out_w, 3)
        alloc_empty = getattr(torch_mod, "empty", torch_mod.zeros)
        try:
            out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu", pin_memory=False)
        except (TypeError, RuntimeError):
            out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu")
    else:
        out_rgb = torch_mod.zeros((b, dec_out_frames, out_h, out_w, 3), dtype=compute_dtype, device=step_device)
    _decode_vsr_latent(
        lib,
        arch=eff_arch,
        vae_arch=eff_vae_arch,
        vae_ctx=vae_ctx,
        velocity_buf=decode_latent,
        out_rgb=out_rgb,
        dec_cond=dec_cond,
        c_lat=c_lat,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        qf_dtype=compute_qf_dtype,
        tile_index=tile_index,
        detail=detail,
        reset_cache=reset_cache,
        dec_bytes=dec_bytes,
        vae_tile_size=eff_vae_tile_size,
        vae_overlap=vae_overlap,
        spatial_scale=s_scale,
        step_device=step_device,
        torch_mod=torch_mod,
    )
    if is_low_vram:
        _cuda_empty_cache_best_effort(torch_mod, step_device)

    res_frames = out_rgb[0, :t]
    if scope is not None and scope.prefer_gpu_output and getattr(step_device, "type", None) == "cuda":
        return res_frames.to(dtype=torch_mod.float32)
    if (
        getattr(res_frames, "dtype", None) == torch_mod.float32
        and _device_key(res_frames.device) == _device_key(orig_device)
    ):
        return res_frames
    return res_frames.to(device=orig_device, dtype=torch_mod.float32)


def _make_axis_feather_weights(
    length: int,
    f_start: int,
    f_end: int,
    *,
    device: Any,
    dtype: Any,
    torch_mod: Any,
) -> Any:
    w = torch_mod.ones(length, device=device, dtype=dtype)
    if f_start > 0:
        n = min(f_start, length)
        ramp = (torch_mod.arange(1, n + 1, device=device, dtype=dtype)) / float(n + 1)
        w[:n] = torch_mod.minimum(w[:n], ramp)
    if f_end > 0:
        n = min(f_end, length)
        ramp = (torch_mod.arange(n, 0, -1, device=device, dtype=dtype)) / float(n + 1)
        w[length - n :] = torch_mod.minimum(w[length - n :], ramp)
    return w


def run_tiled_upscale(
    rgb: Any,
    out_h: int,
    out_w: int,
    *,
    scale_factor: int | None,
    align_multiple: int,
    tile_size: int,
    tile_overlap: int,
    vram_budget_bytes: int,
    bytes_per_out_px: int,
    tile_fn: Callable[[Any, int, int, dict[str, int]], Any],
    lib: Any = None,
    device_id: int | None = None,
    torch_mod: Any = None,
    pipe_bundle: Mapping[str, Any] | None = None,
    api_key_override: str | None = None,
    two_phase_low_vram: bool = False,
    phase_dit_fn: Callable[[Any, int, int, dict[str, int]], Any] | None = None,
    phase_vae_fn: Callable[[Any, int, int, dict[str, int]], Any] | None = None,
    between_phases_fn: Callable[[], None] | None = None,
) -> Any:
    """Plan tiles, invoke ``tile_fn(tile_in, tile_out_h, tile_out_w, rect)``, and feather-blend."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415

    eff_api_key = _resolve_explicit_api_key(api_key_override) or extract_pipe_api_key(pipe_bundle)

    n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]
    lim = vsr_limits()
    eff_budget_bytes = int(vram_budget_bytes)
    phys_total = _probe_total_vram_bytes(
        lib=lib,
        device_id=device_id,
        torch_mod=torch_mod,
        input_device=rgb.device,
    )
    if phys_total > 0:
        eff_budget_bytes = min(eff_budget_bytes, phys_total) if eff_budget_bytes > 0 else phys_total

    integer_scale = scale_factor
    if integer_scale is None and out_h % in_h == 0 and out_w % in_w == 0 and (out_h // in_h) == (out_w // in_w):
        integer_scale = out_h // in_h

    eff_ov_h = min(tile_overlap, out_h // 2) if tile_size == 0 else tile_overlap
    eff_ov_w = min(tile_overlap, out_w // 2) if tile_size == 0 else tile_overlap

    if integer_scale is not None and integer_scale >= 1:
        _, _, rects = plan_vsr_tiles(
            in_h,
            in_w,
            num_frames=n_frames,
            scale_factor=integer_scale,
            align_multiple=align_multiple,
            tile_h=tile_size,
            tile_w=tile_size,
            overlap_h=eff_ov_h,
            overlap_w=eff_ov_w,
            vram_budget_bytes=eff_budget_bytes,
            bytes_per_out_px=bytes_per_out_px,
            lib=lib,
            api_key_override=eff_api_key,
        )
        proportional_map = False
    else:
        _, _, rects = plan_vsr_tiles(
            out_h,
            out_w,
            num_frames=n_frames,
            scale_factor=1,
            align_multiple=align_multiple,
            tile_h=tile_size,
            tile_w=tile_size,
            overlap_h=eff_ov_h,
            overlap_w=eff_ov_w,
            vram_budget_bytes=eff_budget_bytes,
            bytes_per_out_px=bytes_per_out_px,
            lib=lib,
            api_key_override=eff_api_key,
        )
        proportional_map = True

    max_tw = max((int(r["out_x1"]) - int(r["out_x0"]) for r in rects), default=int(out_w))
    max_th = max((int(r["out_y1"]) - int(r["out_y0"]) for r in rects), default=int(out_h))
    low_vram = _is_low_vram_budget(eff_budget_bytes)
    accum_bytes = int(n_frames) * int(out_h) * int(out_w) * 12
    phys_free = _probe_free_vram_bytes(
        lib=lib,
        device_id=device_id,
        torch_mod=torch_mod,
        input_device=rgb.device,
    )
    gpu_blend_cap = min(
        lim.gpu_blend_max_bytes,
        max(lim.gpu_blend_min_bytes, int(eff_budget_bytes * lim.gpu_blend_vram_ratio)),
    )
    free_ok = (phys_free <= 0) or (phys_free >= 3 * accum_bytes + lim.gpu_blend_free_headroom_bytes)
    allow_gpu_blend = (
        (not low_vram)
        and (eff_budget_bytes >= lim.gpu_blend_min_vram_bytes)
        and (accum_bytes <= gpu_blend_cap)
        and free_ok
    )

    with vsr_session_scope(
        max_tile_w=max_tw,
        max_tile_h=max_th,
        low_vram_mode=low_vram,
        hoist_flashvsr_low_vram=(eff_budget_bytes == 0 or eff_budget_bytes > lim.t4_mid_vram_unload_bytes),
    ) as scope:
        if (
            len(rects) == 1
            and rects[0]["out_x0"] == 0
            and rects[0]["out_y0"] == 0
            and rects[0]["out_x1"] == out_w
            and rects[0]["out_y1"] == out_h
        ):
            single = tile_fn(rgb, out_h, out_w, rects[0])
            out_single = single[:, :out_h, :out_w, :]
            if _device_key(out_single.device) != _device_key(rgb.device):
                out_single = out_single.to(device=rgb.device)
            return out_single

        prev_prefer_gpu = scope.prefer_gpu_output
        scope.prefer_gpu_output = allow_gpu_blend
        try:
            accum: Any | None = None
            weights: Any | None = None
            blend_device: Any | None = None
            tile_pred: Any | None = None
            w2d: Any | None = None
            wy: Any | None = None
            wx: Any | None = None

            def _slice_tile_in(rect: dict[str, int]) -> tuple[Any, int, int]:
                ox0, oy0, ox1, oy1 = rect["out_x0"], rect["out_y0"], rect["out_x1"], rect["out_y1"]
                tile_out_h = oy1 - oy0
                tile_out_w = ox1 - ox0
                if proportional_map:
                    iy0 = (oy0 * in_h) // out_h
                    ix0 = (ox0 * in_w) // out_w
                    iy1 = min(in_h, max(iy0 + 1, math.ceil((oy1 * in_h) / out_h)))
                    ix1 = min(in_w, max(ix0 + 1, math.ceil((ox1 * in_w) / out_w)))
                else:
                    iy0, ix0, iy1, ix1 = rect["in_y0"], rect["in_x0"], rect["in_y1"], rect["in_x1"]
                return rgb[:, iy0:iy1, ix0:ix1, :].contiguous(), tile_out_h, tile_out_w

            def _accum_tile(rect: dict[str, int], pred: Any, tile_out_h: int, tile_out_w: int) -> None:
                nonlocal accum, weights, blend_device, w2d, wy, wx
                ox0, oy0, ox1, oy1 = rect["out_x0"], rect["out_y0"], rect["out_x1"], rect["out_y1"]
                if accum is None:
                    out_f = int(pred.shape[0])
                    if allow_gpu_blend and getattr(pred.device, "type", None) == "cuda":
                        blend_device = pred.device
                    elif allow_gpu_blend:
                        blend_device = rgb.device
                    else:
                        blend_device = (
                            torch_mod.device("cpu")
                            if callable(getattr(torch_mod, "device", None))
                            else SimpleNamespace(type="cpu", index=None)
                        )
                    accum = torch_mod.zeros((out_f, out_h, out_w, 3), device=blend_device, dtype=torch_mod.float32)
                    weights = torch_mod.zeros((1, out_h, out_w, 1), device=blend_device, dtype=torch_mod.float32)
                assert blend_device is not None and weights is not None
                if _device_key(pred.device) != _device_key(blend_device):
                    pred = pred.to(device=blend_device)
                wy = _make_axis_feather_weights(
                    tile_out_h,
                    rect["feather_top"],
                    rect["feather_bottom"],
                    device=blend_device,
                    dtype=torch_mod.float32,
                    torch_mod=torch_mod,
                )
                wx = _make_axis_feather_weights(
                    tile_out_w,
                    rect["feather_left"],
                    rect["feather_right"],
                    device=blend_device,
                    dtype=torch_mod.float32,
                    torch_mod=torch_mod,
                )
                w2d = (wy.view(1, tile_out_h, 1, 1) * wx.view(1, 1, tile_out_w, 1)).contiguous()
                accum[:, oy0:oy1, ox0:ox1, :] += pred[:, :tile_out_h, :tile_out_w, :] * w2d
                weights[:, oy0:oy1, ox0:ox1, :] += w2d

            use_two_phase = (
                two_phase_low_vram
                and low_vram
                and len(rects) > 1
                and phase_dit_fn is not None
                and phase_vae_fn is not None
            )
            if use_two_phase:
                assert phase_dit_fn is not None and phase_vae_fn is not None
                phase_states: list[Any] = []
                for rect in rects:
                    tile_in, tile_out_h, tile_out_w = _slice_tile_in(rect)
                    phase_states.append((rect, tile_out_h, tile_out_w, phase_dit_fn(tile_in, tile_out_h, tile_out_w, rect)))
                    del tile_in
                _close_scope_session(scope, suppress_errors=False)
                if between_phases_fn is not None:
                    between_phases_fn()
                for idx in range(len(phase_states)):
                    rect, tile_out_h, tile_out_w, p_state = phase_states[idx]
                    phase_states[idx] = None
                    tile_pred = phase_vae_fn(p_state, tile_out_h, tile_out_w, rect).float()
                    del p_state
                    _accum_tile(rect, tile_pred, tile_out_h, tile_out_w)
                    del tile_pred, w2d, wy, wx
                    tile_pred = None
                    w2d = wy = wx = None
            else:
                for rect in rects:
                    tile_in, tile_out_h, tile_out_w = _slice_tile_in(rect)
                    tile_pred = tile_fn(tile_in, tile_out_h, tile_out_w, rect).float()
                    del tile_in
                    _accum_tile(rect, tile_pred, tile_out_h, tile_out_w)
                    del tile_pred, w2d, wy, wx
                    tile_pred = None
                    w2d = wy = wx = None

            assert accum is not None and weights is not None
            if (
                callable(getattr(accum, "div_", None))
                and callable(getattr(weights, "clamp_", None))
                and callable(getattr(accum, "clamp_", None))
            ):
                accum.div_(weights.clamp_(min=1e-6)).clamp_(0.0, 1.0)
                out = accum
            else:
                out = (accum / weights.clamp(min=1e-6)).clamp(0.0, 1.0)
            if _device_key(out.device) != _device_key(rgb.device):
                out = out.to(device=rgb.device)
            return out
        finally:
            scope.prefer_gpu_output = prev_prefer_gpu

