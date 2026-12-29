"""L2 VSR common submodule `capi_abi`."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from contextvars import ContextVar
from ..capi import abi_helpers as _cabi
from ..capi import vram_budget as _qf_vb
import json
import math
import os
import stat
import sys
import threading
from types import SimpleNamespace
from typing import Any, NamedTuple

from .. import _facade as _qf_fac_vsr
_qf_capi = _qf_fac_vsr.import_root_module("qf_capi", __name__)
from ..runtime_policy import _engine_facade as _qfe
from ..introspection import safetensors_header as _qfh
_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)
try:
    import folder_paths as _default_folder_paths
except Exception:  # noqa: BLE001
    _default_folder_paths = None



_PLUGIN_DIR = _qf_fac_vsr.PLUGIN_ROOT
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
VALID_KANDINSKY_SR_ARCHES: tuple[str, ...] = ("kandinsky_imagesr", "kandinsky_vsr")
VALID_VSR_MANIFEST_ARCHES: tuple[str, ...] = VALID_VSR_ARCHES + VALID_KANDINSKY_SR_ARCHES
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
    stage_headroom_min_bytes: int
    stage_headroom_multiplier: int
    gpu_blend_max_bytes: int
    gpu_blend_vram_ratio: float
    t4_mid_vram_unload_bytes: int
    gpu_blend_min_vram_bytes: int
    gpu_blend_free_headroom_bytes: int
    color_fix_max_elements: int
    color_fix_batch_elem_cap: int
    color_fix_batch_max_bytes: int
    color_fix_strict_native_min_dim: int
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
        max_vram_budget_mb=_qf_vb.MAX_VRAM_BUDGET_MB,
        default_vram_budget_bytes=16 * 1024 * 1024 * 1024,
        min_engine_version=(0, 0, 28),
        file_attribute_reparse_point=0x0400,
        cache_key_hex_len=24,
        cache_dir_mode=0o700,
        max_tile_index=4096,
        max_wavelet_levels=8,
        low_vram_threshold_bytes=7 * 1024 * 1024 * 1024,
        gpu_blend_min_bytes=256 * 1024 * 1024,
        stage_headroom_min_bytes=256 * 1024 * 1024,
        stage_headroom_multiplier=4,
        gpu_blend_max_bytes=2 * 1024 * 1024 * 1024,
        gpu_blend_vram_ratio=0.25,
        t4_mid_vram_unload_bytes=18 * 1024 * 1024 * 1024,
        gpu_blend_min_vram_bytes=20 * 1024 * 1024 * 1024,
        gpu_blend_free_headroom_bytes=4 * 1024 * 1024 * 1024,
        color_fix_max_elements=_qf_capi.QF_VSR_POST_MAX_ELEMENTS,
        color_fix_batch_elem_cap=48 * 1024 * 1024,
        color_fix_batch_max_bytes=192 * 1024 * 1024,
        color_fix_strict_native_min_dim=128,
        max_pos_emb_bytes=16 * 1024 * 1024,
    )


class _VsrAbi(NamedTuple):
    step_flag_cond_is_host: int
    step_flag_reset_cache: int
    step_flag_use_neg_cond: int
    step_flag_final_stream_chunk: int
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
        step_flag_final_stream_chunk=_qfe.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK,
        step_flags_known_mask=_qfe.QF_VSR_STEP_FLAGS_KNOWN_MASK,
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

_DIM5 = _cabi.c_int32 * len((0, 0, 0, 0, 0))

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
    _v = _cabi.c_void_p
    sigs = (
        ("qf_version", _cabi.c_char_p, []),
        ("qf_last_error", _cabi.c_char_p, []),
        ("qf_device_query_caps", _cabi.c_int, [_cabi.c_int32, _cabi.POINTER(_qf_capi.QFDeviceCaps)]),
        ("qf_default_xfm_create_params", _qf_capi.QFXfmCreateParams, []),
        ("qf_xfm_create", _cabi.c_int, [_cabi.POINTER(_qf_capi.QFXfmCreateParams), _cabi.POINTER(_v)]),
        ("qf_xfm_destroy", None, [_v]),
        ("qf_xfm_unload_vram", _cabi.c_int, [_v, _cabi.c_uint64, _cabi.POINTER(_cabi.c_uint64)]),
        ("qf_default_session_begin_params", _qf_capi.QFSessionBeginParams, []),
        ("qf_xfm_session_begin", _cabi.c_int, [_v, _cabi.POINTER(_qf_capi.QFSessionBeginParams), _cabi.POINTER(_v)]),
        ("qf_xfm_session_end", _cabi.c_int, [_v]),
        ("qf_default_vae_decode_params", _qf_capi.QFVaeDecodeParams, []),
        (
            "qf_vae_query_output_shape",
            _cabi.c_int,
            [_v, _cabi.POINTER(_qf_capi.QFVaeDecodeParams), _cabi.POINTER(_cabi.c_int32), _cabi.POINTER(_cabi.c_uint64)],
        ),
        ("qf_vae_decode", _cabi.c_int, [_v, _cabi.POINTER(_qf_capi.QFVaeDecodeParams)]),
        ("qf_default_vae_encode_params", _qf_capi.QFVaeEncodeParams, []),
        ("qf_vae_has_encoder", _cabi.c_int, [_v, _cabi.POINTER(_cabi.c_int32)]),
        (
            "qf_vae_query_encode_output_shape",
            _cabi.c_int,
            [_v, _cabi.POINTER(_qf_capi.QFVaeEncodeParams), _cabi.POINTER(_cabi.c_int32), _cabi.POINTER(_cabi.c_uint64)],
        ),
        ("qf_vae_encode", _cabi.c_int, [_v, _cabi.POINTER(_qf_capi.QFVaeEncodeParams)]),
    )
    for name, restype, argtypes in sigs:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            continue
        if isinstance(fn, _cabi._CFuncPtr):  # noqa: SLF001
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
    bytes_requested: int | None = None,
) -> int:
    """Release handle VRAM/workspace via ``qf_*_unload_vram(bytes_requested)`` best-effort."""
    if lib is None or handle_ptr is None:
        return 0
    raw_handle = getattr(handle_ptr, attr_name, handle_ptr)
    if raw_handle is None:
        return 0
    unload_fn = getattr(lib, fn_name, None)
    if not callable(unload_fn):
        return 0
    if isinstance(unload_fn, _cabi._CFuncPtr) and not unload_fn.argtypes:  # noqa: SLF001
        unload_fn.restype = _cabi.c_int
        unload_fn.argtypes = [_cabi.c_void_p, _cabi.c_uint64, _cabi.POINTER(_cabi.c_uint64)]
    freed = _cabi.c_uint64(0)
    u64_max = int(getattr(_qf_capi, "QF_UINT64_MAX", (1 << 64) - 1))
    req_bytes = u64_max if bytes_requested is None else max(0, min(int(bytes_requested), u64_max))
    st = int(unload_fn(raw_handle, req_bytes, _cabi.byref(freed)))
    if st != _qf_capi.QF_OK:
        return 0
    return int(freed.value)


def _release_xfm_workspace_best_effort(
    lib: Any, xfm_ptr: Any, *, bytes_requested: int | None = None
) -> int:
    """Release DiT VRAM/workspace via ``qf_xfm_unload_vram(bytes_requested)``."""
    return _release_handle_vram_best_effort(
        lib,
        xfm_ptr,
        attr_name="xfm",
        fn_name="qf_xfm_unload_vram",
        bytes_requested=bytes_requested,
    )


def _release_vae_vram_best_effort(
    lib: Any, vae_ptr: Any, *, bytes_requested: int | None = None
) -> int:
    """Unload cached native VAE GPU weights/buffers via ``qf_vae_unload_vram(bytes_requested)``.

    Pass ``bytes_requested=0`` for Engine ``>= 0.0.31`` reloadable soft-evict (``FullEvict``,
    preserving ``HostWeightBackupSlab``); omit (``None`` -> ``QF_UINT64_MAX``) for ``ReleaseAll``
    or backward compatibility with ``< 0.0.31`` engines.
    """
    return _release_handle_vram_best_effort(
        lib,
        vae_ptr,
        attr_name="vae",
        fn_name="qf_vae_unload_vram",
        bytes_requested=bytes_requested,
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
        isinstance(lib, _cabi.CDLL)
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
        isinstance(lib, _cabi.CDLL)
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
        "active_xfm_ctx",
        "active_xfm_guarded",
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
        self.active_xfm_ctx: Any = None
        self.active_xfm_guarded: bool = False
        self.active_sess_ptr: Any = None
        self.active_sess_end_fn: Any = None
        self.deferred_unload_targets: list[tuple[Any, Any]] = []
        self.hoist_flashvsr_low_vram = bool(hoist_flashvsr_low_vram)


_VSR_SESSION_TLS = threading.local()


def _unwrap_native_handle(ctx: Any) -> Any:
    """Return underlying native handle for a lazy wrapper, or ``ctx`` unchanged."""
    if ctx is None:
        return None
    real = getattr(ctx, "_real", None)
    return real if real is not None else ctx


def _begin_handle_native_call(ctx: Any, *, missing_msg: str = "QuantFunc: no live native handle") -> tuple[Any, bool]:
    """Protect ``ctx`` (real handle or mock) against concurrent unload/destroy while in a native call."""
    tgt = _unwrap_native_handle(ctx)
    if tgt is None:
        return None, False
    begin_fn = getattr(tgt, "_begin_native_call", None)
    if callable(begin_fn):
        begin_fn(missing_msg=missing_msg)
        return tgt, True
    if hasattr(tgt, "__dict__") or hasattr(tgt, "_active_native_calls"):
        lock = getattr(tgt, "_destroy_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            tgt._active_native_calls = int(getattr(tgt, "_active_native_calls", 0) or 0) + 1
            return tgt, True
        except (AttributeError, TypeError):
            return tgt, False
        finally:
            if lock is not None:
                lock.release()
    return tgt, False


def _end_handle_native_call(tgt: Any, guarded: bool = True) -> None:
    """Release protection acquired by ``_begin_handle_native_call``."""
    if not guarded or tgt is None:
        return
    end_fn = getattr(tgt, "_end_native_call", None)
    if callable(end_fn):
        end_fn()
        return
    lock = getattr(tgt, "_destroy_lock", None)
    if lock is not None:
        lock.acquire()
    try:
        cur = int(getattr(tgt, "_active_native_calls", 0) or 0)
        tgt._active_native_calls = max(0, cur - 1)
    except (AttributeError, TypeError):
        pass
    finally:
        if lock is not None:
            lock.release()


def _set_handle_session(tgt: Any, sess_val: Any) -> None:
    """Publish or clear ``current_session`` on ``tgt`` under ``_destroy_lock`` when supported."""
    if tgt is None:
        return
    if not (hasattr(tgt, "__dict__") or hasattr(tgt, "current_session")):
        return
    lock = getattr(tgt, "_destroy_lock", None)
    if lock is not None:
        lock.acquire()
    try:
        tgt.current_session = sess_val
    except (AttributeError, TypeError):
        pass
    finally:
        if lock is not None:
            lock.release()


def _current_vsr_session_scope() -> _VsrSessionScopeState | None:
    """Return active thread-local VSR session scope, or None outside a scope."""
    return getattr(_VSR_SESSION_TLS, "scope", None)


def _close_scope_session(scope: _VsrSessionScopeState, *, suppress_errors: bool) -> None:
    """Close any currently open hoisted DiT session inside ``scope`` without double-closing."""
    sess_ptr = scope.active_sess_ptr
    end_fn = scope.active_sess_end_fn
    lib = scope.active_lib
    xfm_tgt = scope.active_xfm_ctx
    xfm_guarded = bool(scope.active_xfm_guarded)
    scope.active_key = None
    scope.active_lib = None
    scope.active_xfm_ptr = None
    scope.active_xfm_ctx = None
    scope.active_xfm_guarded = False
    scope.active_sess_ptr = None
    scope.active_sess_end_fn = None
    try:
        if sess_ptr is None or not callable(end_fn):
            return
        st_end = int(end_fn(sess_ptr))
        if st_end != _qf_capi.QF_OK and not suppress_errors:
            raise RuntimeError(_format_capi_error(lib, "qf_xfm_session_end", st_end))
    finally:
        _set_handle_session(xfm_tgt, None)
        _end_handle_native_call(xfm_tgt, xfm_guarded)


def _acquire_or_reuse_vsr_session(
    lib: Any,
    *,
    xfm_ptr: Any,
    bp: Any,
    reuse_key: tuple[Any, ...],
    allow_hoist: bool = True,
    xfm_ctx: Any = None,
) -> tuple[Any, bool]:
    """Acquire or reuse a hoisted DiT session from the active scope, or open a standalone one.

    Returns ``(sess_ptr_value, owns_session)``. When ``owns_session`` is True, the caller must
    invoke ``qf_xfm_session_end(sess_ptr_value)`` and release any handle guard in a ``finally`` block.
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
        xfm_tgt, xfm_guarded = _begin_handle_native_call(
            xfm_ctx,
            missing_msg="QuantFunc VSR: no live transformer handle for qf_xfm_session_begin",
        )
        try:
            sess_ptr = _cabi.c_void_p()
            st_begin = int(sess_begin_fn(xfm_ptr, _cabi.byref(bp), _cabi.byref(sess_ptr)))
            if st_begin != _qf_capi.QF_OK or not sess_ptr.value:
                raise RuntimeError(_format_capi_error(lib, "qf_xfm_session_begin", st_begin))
            _set_handle_session(xfm_tgt, sess_ptr.value)
        except BaseException:
            _set_handle_session(xfm_tgt, None)
            _end_handle_native_call(xfm_tgt, xfm_guarded)
            raise
        scope.active_key = reuse_key
        scope.active_lib = lib
        scope.active_xfm_ptr = xfm_ptr
        scope.active_xfm_ctx = xfm_tgt
        scope.active_xfm_guarded = xfm_guarded
        scope.active_sess_ptr = sess_ptr.value
        scope.active_sess_end_fn = sess_end_fn
        return sess_ptr.value, False

    if scope is not None and scope.active_sess_ptr is not None:
        _close_scope_session(scope, suppress_errors=False)
    xfm_tgt, xfm_guarded = _begin_handle_native_call(
        xfm_ctx,
        missing_msg="QuantFunc VSR: no live transformer handle for qf_xfm_session_begin",
    )
    try:
        sess_ptr = _cabi.c_void_p()
        st_begin = int(sess_begin_fn(xfm_ptr, _cabi.byref(bp), _cabi.byref(sess_ptr)))
        if st_begin != _qf_capi.QF_OK or not sess_ptr.value:
            raise RuntimeError(_format_capi_error(lib, "qf_xfm_session_begin", st_begin))
        _set_handle_session(xfm_tgt, sess_ptr.value)
    except BaseException:
        _set_handle_session(xfm_tgt, None)
        _end_handle_native_call(xfm_tgt, xfm_guarded)
        raise
    return sess_ptr.value, True


def _release_standalone_vsr_session_guard(xfm_ctx: Any) -> None:
    """Clear ``current_session`` and decrement ``_active_native_calls`` for a standalone VSR session."""
    xfm_tgt = _unwrap_native_handle(xfm_ctx)
    _set_handle_session(xfm_tgt, None)
    _end_handle_native_call(xfm_tgt, xfm_tgt is not None)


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


def bind_kandinsky_sr_capi(lib: Any) -> bool:
    """Bind core DiT/VAE + optional upscaler/VSR signatures required by Kandinsky SR."""
    if lib is None:
        return False
    _bind_vsr_core_signatures(lib)
    _v = _cabi.c_void_p
    core_step_sigs = (
        ("qf_default_step_params", _qf_capi.QFStepParams, []),
        ("qf_xfm_step", _cabi.c_int, [_v, _cabi.POINTER(_qf_capi.QFStepParams)]),
    )
    _qf_capi.bind_optional_signatures(lib, core_step_sigs)
    _qf_capi.bind_optional_signatures(lib, _qf_capi._OPTIONAL_UPSCALER_CAPI_SIGNATURES)  # noqa: SLF001
    _qf_capi.bind_optional_signatures(lib, _qf_capi._OPTIONAL_VSR_CAPI_SIGNATURES)  # noqa: SLF001
    required_syms = (
        "qf_xfm_create",
        "qf_xfm_session_begin",
        "qf_xfm_step",
        "qf_xfm_session_end",
        "qf_vae_create",
        "qf_vae_encode",
        "qf_vae_decode",
    )
    return all(callable(getattr(lib, sym, None)) for sym in required_syms)


def assert_kandinsky_sr_engine_version(lib: Any) -> None:
    """Fail-closed unless ``lib`` meets >= 0.0.31 and exposes Kandinsky SR C-API symbols."""
    min_ver = getattr(_qfe, "_MIN_ENGINE_VERSION_V031", (0, 0, 31))
    parsed = _qfe.engine_version_tuple(lib)
    if parsed is None or parsed < min_ver:
        raw_ver = None
        if lib is not None and callable(getattr(lib, "qf_version", None)):
            try:
                raw_ver = lib.qf_version()
            except Exception:  # noqa: BLE001
                raw_ver = None
        raise RuntimeError(
            f"QuantFunc Kandinsky SR requires QuantFunc Engine >= {'.'.join(str(x) for x in min_ver)}, "
            f"found {raw_ver!r}."
        )
    if not bind_kandinsky_sr_capi(lib):
        raise RuntimeError(
            "Loaded QuantFunc Engine library is missing required DiT/VAE C-API symbols for Kandinsky SR. "
            "Please update QuantFunc Engine to >= 0.0.31."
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
    mod = _qf_fac_vsr.loaded_submodule("qf_modelpatcher", __package__)
    if mod is not None and hasattr(mod, "LOADER_API_KEY"):
        return mod
    if __package__:
        try:
            from ..model_patchers import _facade_ns as qfmp  # noqa: PLC0415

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
    return _qf_vb.validate_vram_budget_mb(vram_budget_mb, max_mb=vsr_limits().max_vram_budget_mb)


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
    """Validate QF_PARALLEL_CONFIG for VSR (enforcing PAR_HETEROG_SM & auto-only strategy)."""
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
            "VSR_PAR_ULYSSES_UNSUP: strategy='ulysses_sp' is unsupported for VSR; "
            "use 'auto' (spatial tile / keyframe interval)."
        )
    if cfg.get("strategy") == "stage_split":
        raise ValueError(
            "PAR_STRAT_UNSUP: strategy='stage_split' is unsupported for VSR; "
            "use 'auto' (spatial tile / keyframe interval)."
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
        if forbidden_set and forbidden_set <= frozenset({"ulysses_sp", "stage_split"}) and "ulysses_sp" in forbidden_set:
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


# ── Safe Cross-Platform .ckpt/.pth -> .safetensors Conversion Bridge ──────────


def _is_reparse_point(st_res: os.stat_result) -> bool:
    flag = vsr_limits().file_attribute_reparse_point
    return bool(getattr(st_res, "st_file_attributes", 0) & flag)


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
    u64_len = _cabi.sizeof(_cabi.c_uint64)
    if st.st_size < u64_len:
        raise ValueError(f"Truncated safetensors file: {path!r}")
    header, data_start, file_size = _qfh.read_safetensors_header_cached(
        real, max_bytes=lim.max_safetensors_header_bytes, strict=False
    )
    return header, data_start, int(file_size)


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
    requires_dev = isinstance(lib, _cabi.CDLL) or bool(getattr(lib, "_qf_requires_device_ptrs", False))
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


def _resolve_peer_cuda_device_idx(peer: Any) -> int | None:
    if peer is None:
        return None
    dev = getattr(peer, "device_id", None)
    if isinstance(dev, int) and not isinstance(dev, bool) and dev >= 0:
        return int(dev)
    return None


def _is_peer_same_cuda_device(
    peer: Any,
    step_dev_idx: int | None,
    *,
    torch_mod: Any = None,
) -> bool:
    if step_dev_idx is None:
        return True
    p_dev = _resolve_peer_cuda_device_idx(peer)
    if p_dev is None:
        if int(step_dev_idx) > 0:
            return False
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        cnt_fn = getattr(cuda_mod, "device_count", None) if cuda_mod is not None else None
        if callable(cnt_fn):
            try:
                if int(cnt_fn()) > 1:
                    return False
            except Exception:  # noqa: BLE001
                pass
        return True
    return p_dev == step_dev_idx


def _torch_cuda_reserved_bytes_safe(torch_mod: Any, device: Any) -> int:
    cuda_mod = getattr(torch_mod, "cuda", None)
    fn = getattr(cuda_mod, "memory_reserved", None) if cuda_mod is not None else None
    if not callable(fn):
        return 0
    try:
        val = fn(device)
        return max(0, int(val)) if isinstance(val, int) and not isinstance(val, bool) else 0
    except Exception:  # noqa: BLE001
        return 0


def ensure_stage_cuda_headroom(
    lib: Any,
    *,
    peer_ctx: Any,
    peer_kind: str,
    device: Any,
    min_bytes: int,
    torch_mod: Any,
    dit_ctx: Any = None,
    dit_resident_bytes: int | None = None,
    dit_ws_bytes: int = 0,
    vram_budget_mb: int = 0,
    vram_budget_bytes: int = 0,
    extra_peers: Sequence[tuple[Any, str]] = (),
    offload_peer_fn: Callable[[Any, Any, str], Any] | None = None,
    empty_cache_fn: Callable[[Any, Any], Any] | None = None,
    did_empty_cache_out: list[bool] | None = None,
) -> bool:
    """Single-probe stage CUDA headroom + DiT/peer coexistence guard shared across VSR/Kandinsky SR."""
    if getattr(device, "type", None) != "cuda":
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    mem_info_fn = getattr(cuda_mod, "mem_get_info", None) if cuda_mod is not None else None
    if not callable(mem_info_fn):
        return False

    dev_idx = getattr(device, "index", None)
    if not (isinstance(dev_idx, int) and not isinstance(dev_idx, bool)):
        cur_fn = getattr(cuda_mod, "current_device", None)
        try:
            dev_idx = int(cur_fn()) if callable(cur_fn) else None
        except Exception:  # noqa: BLE001
            dev_idx = None

    def _do_empty_cache() -> None:
        if callable(empty_cache_fn):
            empty_cache_fn(torch_mod, device)
        else:
            ef = getattr(cuda_mod, "empty_cache", None)
            if callable(ef):
                try:
                    ef()
                except Exception:  # noqa: BLE001
                    pass
        if isinstance(did_empty_cache_out, list):
            if did_empty_cache_out:
                did_empty_cache_out[0] = True
            else:
                did_empty_cache_out.append(True)

    def _do_offload(p_ctx: Any, p_kind: str) -> None:
        if p_ctx is None or not _is_peer_same_cuda_device(p_ctx, dev_idx, torch_mod=torch_mod):
            return
        if callable(offload_peer_fn):
            offload_peer_fn(lib, p_ctx, p_kind)
            return
        soft_req = 0 if p_kind in ("vae", "lu", "upscaler") else int(_qf_capi.QF_UINT64_MAX)
        ul_fn = getattr(p_ctx, "unload_vram", None)
        if callable(ul_fn):
            try:
                ul_fn(soft_req)
                return
            except TypeError:
                try:
                    ul_fn()
                    return
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                pass
        if p_kind == "xfm":
            _release_xfm_workspace_best_effort(lib, p_ctx)
        elif p_kind == "vae":
            _release_vae_vram_best_effort(lib, p_ctx, bytes_requested=0)
        elif p_kind in ("lu", "upscaler"):
            _release_handle_vram_best_effort(
                lib, p_ctx, attr_name="handle", fn_name="qf_upscaler_unload_vram", bytes_requested=0
            )

    all_peers: list[tuple[Any, str]] = []
    if peer_ctx is not None:
        all_peers.append((peer_ctx, peer_kind))
    for ep_ctx, ep_kind in (extra_peers or ()):
        if ep_ctx is not None:
            all_peers.append((ep_ctx, ep_kind))

    lim = vsr_limits()
    threshold = max(
        int(lim.stage_headroom_min_bytes),
        int(lim.stage_headroom_multiplier) * max(0, int(min_bytes)),
    )
    try:
        _mem_pair = mem_info_fn(device)
        phys_free = max(0, int(_mem_pair[0]))
        phys_total = max(0, int(_mem_pair[1])) if len(_mem_pair) > 1 else 0
    except Exception:  # noqa: BLE001
        return False

    res_or_none = getattr(_qfe, "safe_resident_vram_bytes_or_none", None) if _qfe is not None else None

    def _query_res(obj: Any) -> int | None:
        if obj is None:
            return 0
        if callable(res_or_none):
            return res_or_none(obj, non_blocking=True)
        fn = getattr(obj, "resident_vram_bytes", None)
        if not callable(fn):
            return None
        try:
            val = fn()
            return int(val) if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None
        except Exception:  # noqa: BLE001
            return None

    def _eff_budget_bytes() -> int:
        node_mb = (
            int(vram_budget_mb)
            if isinstance(vram_budget_mb, int) and not isinstance(vram_budget_mb, bool) and vram_budget_mb > 0
            else 0
        )
        pos: list[int] = []
        eff_fn = getattr(_qfe, "effective_vram_budget_bytes", None) if _qfe is not None else None
        if callable(eff_fn):
            base_b = int(eff_fn(node_mb) or 0)
            if base_b > 0:
                pos.append(base_b)
        else:
            raw_env = (os.environ.get("QF_VRAM_BUDGET_MB") or "").strip()
            if raw_env:
                try:
                    emb = int(raw_env)
                    if emb > 0:
                        pos.append(emb << 20)
                except ValueError:
                    pass
            if node_mb > 0:
                pos.append(node_mb << 20)
        if isinstance(vram_budget_bytes, int) and not isinstance(vram_budget_bytes, bool) and vram_budget_bytes > 0:
            pos.append(int(vram_budget_bytes))
        return min(pos) if pos else 0

    eff_b = _eff_budget_bytes()
    eff_total = min(phys_total, eff_b) if (eff_b > 0 and phys_total > 0) else (eff_b if eff_b > 0 else phys_total)
    is_wddm_env = (os.name == "nt") or ((os.environ.get("QF_WDDM_SIMULATE") or "").strip().lower() in ("1", "true", "yes", "on"))
    wddm_coexist_pad = (
        min(3 << 30, max(2 << 30, (eff_total * 18) // 100))
        if (is_wddm_env and eff_total > 0)
        else (2 << 30)
    )
    coexist_margin = max(2 << 30, wddm_coexist_pad)

    def _coexist_needs_reclaim(cur_phys_free: int) -> bool:
        if int(dit_ws_bytes or 0) <= 0:
            return False
        same_peers = [(p, k) for p, k in all_peers if _is_peer_same_cuda_device(p, dev_idx, torch_mod=torch_mod)]
        if not same_peers:
            return False
        peer_vals = [_query_res(p) for p, _k in same_peers]
        if not any(v is None or v > 0 for v in peer_vals):
            return False
        if dit_resident_bytes is not None:
            dit_res = max(0, int(dit_resident_bytes))
        else:
            dr = _query_res(dit_ctx)
            dit_res = max(0, int(dr)) if dr is not None else 0
        if eff_b > 0:
            peer_known = (
                dit_res
                + sum(int(v) for v in peer_vals if v is not None and v > 0)
                + _torch_cuda_reserved_bytes_safe(torch_mod, device)
            )
            eff_free = min(cur_phys_free, max(0, eff_b - peer_known))
        else:
            eff_free = cur_phys_free
        return (eff_free + dit_res) < (int(dit_ws_bytes) + coexist_margin)

    need_stage = phys_free < threshold
    need_coexist = _coexist_needs_reclaim(phys_free)
    if not need_stage and not need_coexist:
        return False

    if need_stage and not need_coexist:
        _do_empty_cache()
        try:
            phys_free = max(0, int(mem_info_fn(device)[0]))
        except Exception:  # noqa: BLE001
            return False
        need_stage = phys_free < threshold
        need_coexist = _coexist_needs_reclaim(phys_free)
        if not need_stage and not need_coexist:
            return False
        yield_fn = getattr(_qfe, "surgical_yield_native_vram", None) if _qfe is not None else None
        if callable(yield_fn):
            keep_peer = (peer_ctx,) if peer_ctx is not None else ()
            if int(yield_fn(threshold, device, target_patchers=None, keep_patchers=keep_peer, torch_mod=torch_mod) or 0) > 0:
                try:
                    phys_free = max(0, int(mem_info_fn(device)[0]))
                    if phys_free >= threshold and not _coexist_needs_reclaim(phys_free):
                        return True
                except Exception:  # noqa: BLE001
                    pass

    if not all_peers:
        return False
    did_any = False
    for p_ctx, p_kind in all_peers:
        if _is_peer_same_cuda_device(p_ctx, dev_idx, torch_mod=torch_mod):
            _do_offload(p_ctx, p_kind)
            did_any = True
    if did_any:
        _do_empty_cache()
    return did_any
