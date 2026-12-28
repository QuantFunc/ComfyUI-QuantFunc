"""L1 engine handles, VRAM reclaim/protection, session validation, and lifecycle hooks."""
import atexit
from collections import OrderedDict
import contextlib
from contextvars import ContextVar
import ctypes
import inspect
import json
import math
import operator
import os
import re
import sys
import threading
from typing import NamedTuple
import weakref

from .. import _facade as _qf_fac
from ..capi import runtime_state as _rs
from ..capi import structs as _cs
from ..capi import version_probe as _vp
from ..capi import bindings as _cb
from ..installer import manifest_updater as _mu
from ..installer import dll_loader as _dl
from . import allowlists as _qf_allowlists
from ..introspection import engine_query as _qf_eng_query
from . import auth_ui as _au
from . import cache_registry as _qf_cache_reg

_HOST_OOM_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_HOST_OOM_CB_LOCK = threading.Lock()
_HOST_OOM_CB_REF = None
_HOST_OOM_CB_FN = None
_HOST_OOM_CB_ATEXIT_REGISTERED = False

_STAGE_DIT_VRAM_CAP_PCT = 97
_STAGE_VAE_VRAM_CAP_PCT = 95
_STAGE_SAFETY_MARGIN_MIN_BYTES = 512 << 20
_STAGE_SAFETY_MARGIN_MAX_BYTES = 1536 << 20
_STAGE_SAFETY_MARGIN_PCT = 5
_STAGE_COMFY_RESERVE_CAP_DIV = 4
_PARTIAL_UNLOAD_FULL_EVICT_MIN_BYTES = 64 << 20
_PARTIAL_UNLOAD_FULL_EVICT_NUM = 3
_PARTIAL_UNLOAD_FULL_EVICT_DEN = 4
_COMFY_LOAD_MODELS_GPU_MEM_NUM = 11
_COMFY_LOAD_MODELS_GPU_MEM_DEN = 10
_QF_EVICTION_STATES = frozenset({"clean", "surgical_partial", "evicted"})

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


def _is_cuda_stream_capturing(torch_mod) -> bool:
    """Return True iff CUDA is initialized and the current stream is in graph capture mode."""
    if torch_mod is None:
        return False
    cuda_ns = getattr(torch_mod, "cuda", None)
    if cuda_ns is None:
        return False
    is_avail = getattr(cuda_ns, "is_available", None)
    is_init = getattr(cuda_ns, "is_initialized", None)
    cap_fn = getattr(cuda_ns, "is_current_stream_capturing", None)
    if not callable(cap_fn):
        return False
    try:
        if callable(is_avail) and not is_avail():
            return False
        if callable(is_init) and not is_init():
            return False
        return bool(cap_fn())
    except Exception:  # noqa: BLE001
        return False


def _stream_cast_buf_nbytes(buf):
    try:
        return int(buf.numel()) * int(buf.element_size())
    except Exception:  # noqa: BLE001
        return 0


def comfy_stream_cast_buffer_bytes(cmm=None) -> int:
    """Return total bytes currently held in ComfyUI STREAM_CAST_BUFFERS (O(1) when empty/absent)."""
    eff_cmm = _get_comfy_model_management() if cmm is None else cmm
    if eff_cmm is None:
        return 0
    buf_map = getattr(eff_cmm, "STREAM_CAST_BUFFERS", None)
    if not isinstance(buf_map, dict) or not buf_map:
        return 0
    total = 0
    for buf in list(buf_map.values()):
        total += _stream_cast_buf_nbytes(buf)
    return total


def _release_comfy_cast_buffer_map(
    cmm=None,
    torch_mod=None,
    *,
    map_attr: str,
    largest_attr: str,
    require_aimdo: bool = False,
    flush_cache: bool = False,
    use_soft_empty_cache: bool = False,
) -> tuple[int, bool]:
    """Synchronize cast streams, clear one ComfyUI cast-buffer dict, and reset its largest marker."""
    eff_cmm = _get_comfy_model_management() if cmm is None else cmm
    if eff_cmm is None:
        return 0, False
    if require_aimdo and not _is_aimdo_enabled(eff_cmm):
        return 0, False
    buf_map = getattr(eff_cmm, map_attr, None)
    if not isinstance(buf_map, dict) or not buf_map:
        return 0, False
    eff_torch = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if _is_cuda_stream_capturing(eff_torch):
        return 0, False
    items = list(buf_map.items())
    freed_bytes = 0
    for _stream, buf in items:
        freed_bytes += _stream_cast_buf_nbytes(buf)
    # Synchronize cast streams (plus global device fallback) BEFORE clearing references.
    for stream, _buf in items:
        if stream is None:
            continue
        sync_s = getattr(stream, "synchronize", None)
        if callable(sync_s):
            try:
                sync_s()
            except Exception:  # noqa: BLE001
                pass
    cmm_sync = getattr(eff_cmm, "synchronize", None)
    if callable(cmm_sync):
        try:
            cmm_sync()
        except Exception:  # noqa: BLE001
            pass
    elif eff_torch is not None:
        cuda_ns = getattr(eff_torch, "cuda", None)
        is_avail = getattr(cuda_ns, "is_available", None)
        is_init = getattr(cuda_ns, "is_initialized", None)
        cuda_sync = getattr(cuda_ns, "synchronize", None)
        try:
            if (
                callable(cuda_sync)
                and (not callable(is_avail) or is_avail())
                and (not callable(is_init) or is_init())
            ):
                cuda_sync()
        except Exception:  # noqa: BLE001
            pass
    try:
        buf_map.clear()
    except Exception:  # noqa: BLE001
        pass
    if hasattr(eff_cmm, largest_attr):
        try:
            setattr(eff_cmm, largest_attr, (None, 0))
        except Exception:  # noqa: BLE001
            pass
    # Drop loop bindings + snapshot before cache flush so refcounts reach zero immediately.
    stream = _stream = _buf = buf = None
    del items, stream, _stream, _buf, buf
    if flush_cache:
        if use_soft_empty_cache:
            soft_fn = getattr(eff_cmm, "soft_empty_cache", None)
            if callable(soft_fn):
                try:
                    soft_fn()
                    return freed_bytes, True
                except Exception:  # noqa: BLE001
                    pass
        empty_fn = getattr(getattr(eff_torch, "cuda", None), "empty_cache", None) if eff_torch is not None else None
        if callable(empty_fn):
            try:
                empty_fn()
            except Exception:  # noqa: BLE001
                pass
    return freed_bytes, True


def release_comfy_stream_cast_buffers(
    cmm=None,
    torch_mod=None,
    *,
    flush_cache: bool = False,
    use_soft_empty_cache: bool = False,
) -> int:
    """Synchronize cast streams, clear ComfyUI STREAM_CAST_BUFFERS, and reset LARGEST_CASTED_WEIGHT.

    Surgical alternative to cmm.reset_cast_buffers(): leaves CROSS_STEP_STATE, DIRTY_MMAPS, and
    STREAM_AIMDO_CAST_BUFFERS untouched. Strict O(1) zero-sync no-op when STREAM_CAST_BUFFERS is empty.
    """
    return _release_comfy_cast_buffer_map(
        cmm,
        torch_mod,
        map_attr="STREAM_CAST_BUFFERS",
        largest_attr="LARGEST_CASTED_WEIGHT",
        require_aimdo=False,
        flush_cache=flush_cache,
        use_soft_empty_cache=use_soft_empty_cache,
    )[0]


def release_comfy_aimdo_cast_buffers(
    cmm=None,
    torch_mod=None,
    *,
    flush_cache: bool = False,
    use_soft_empty_cache: bool = False,
) -> int:
    """Synchronize cast streams and clear ComfyUI STREAM_AIMDO_CAST_BUFFERS when aimdo is enabled."""
    return _release_comfy_cast_buffer_map(
        cmm,
        torch_mod,
        map_attr="STREAM_AIMDO_CAST_BUFFERS",
        largest_attr="LARGEST_AIMDO_CASTED_WEIGHT",
        require_aimdo=True,
        flush_cache=flush_cache,
        use_soft_empty_cache=use_soft_empty_cache,
    )[0]


def _call_retire_for_full_unload(retire_fn, *, non_blocking: bool = False) -> bool:
    """Invoke retire_for_full_unload, forwarding non_blocking only when supported by signature."""
    pass_nb = False
    try:
        params = inspect.signature(retire_fn).parameters
        if "non_blocking" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            pass_nb = True
    except (TypeError, ValueError):
        pass_nb = False
    return bool(retire_fn(non_blocking=non_blocking) if pass_nb else retire_fn())


def _call_retire_for_full_unload_no_bg(retire_fn, *, non_blocking: bool = False) -> bool:
    """Invoke retire_for_full_unload with run_bg_cancel=False when supported (outer caller runs post_unload_cb)."""
    kwargs = {}
    try:
        params = inspect.signature(retire_fn).parameters
        has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "non_blocking" in params or has_varkw:
            kwargs["non_blocking"] = non_blocking
        if "run_bg_cancel" in params or has_varkw:
            kwargs["run_bg_cancel"] = False
    except (TypeError, ValueError):
        kwargs = {}
    return bool(retire_fn(**kwargs))


def finish_zero_torch_patcher_load(
    patcher,
    device_to=None,
    lowvram_model_memory=0,
    force_patch_weights=False,
    full_load=False,
) -> int:
    """Complete ModelPatcher.load() bookkeeping for zero-Torch-byte native patchers without super().load()."""
    mdl = getattr(patcher, "model", None)
    if mdl is not None:
        if device_to is not None:
            mdl.device = device_to
        mdl.model_loaded_weight_memory = 0
        mdl.model_lowvram = False
        mdl.lowvram_patch_counter = 0
        if hasattr(patcher, "patches_uuid"):
            mdl.current_weight_patches_uuid = getattr(patcher, "patches_uuid", None)
    apply_hooks = getattr(patcher, "apply_hooks", None)
    forced_hooks = getattr(patcher, "forced_hooks", None)
    if callable(apply_hooks) and forced_hooks is not None:
        apply_hooks(forced_hooks, force_apply=True)
    get_cbs = getattr(patcher, "get_all_callbacks", None)
    if callable(get_cbs):
        on_load_key = None
        pe = sys.modules.get("comfy.patcher_extension")
        if pe is not None:
            on_load_key = getattr(getattr(pe, "CallbacksMP", None), "ON_LOAD", None)
        if on_load_key is None:
            mp = sys.modules.get("comfy.model_patcher")
            if mp is not None:
                on_load_key = getattr(getattr(mp, "CallbacksMP", None), "ON_LOAD", None)
        if on_load_key is not None:
            for callback in get_cbs(on_load_key):
                callback(patcher, device_to, lowvram_model_memory, force_patch_weights, full_load)
    return 0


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
    if _cs._IS_WINDOWS or os.environ.get(_ENV_WDDM_SIMULATE) == "1":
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
    """Cap a cross-stage VRAM eviction target at 97% (DiT) or 95% (VAE) of total GPU VRAM."""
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
                lib_id = _cs.library_identity(lib) if lib is not None else ("id", id(lib))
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


class ComfyLoadMemBudget(NamedTuple):
    """De-duplicated `mm.load_models_gpu` memory budget with explicit `minimum_inference_memory()` floor."""

    memory_required: int
    effective_free_target: int
    loaded_on_device: int
    unloaded_on_device: int


class NativeStageVramResult(NamedTuple):
    """Outcome of single-source `prepare_native_stage_vram()` admission sequence."""

    ready: bool
    budget: ComfyLoadMemBudget | None
    residual_needed: int


def _comfy_memory_bounds(cmm) -> tuple[int, int]:
    """Safely query `(minimum_inference_memory, extra_reserved_memory)` from ComfyUI `model_management`."""
    if cmm is None:
        return (0, 0)
    min_inf = 0
    min_inf_fn = getattr(cmm, "minimum_inference_memory", None)
    if callable(min_inf_fn):
        try:
            raw = min_inf_fn()
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                min_inf = max(0, int(math.ceil(raw)))
        except Exception:  # noqa: BLE001
            min_inf = 0
    extra_res = 0
    extra_res_fn = getattr(cmm, "extra_reserved_memory", None)
    if callable(extra_res_fn):
        try:
            raw = extra_res_fn()
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                extra_res = max(0, int(math.ceil(raw)))
        except Exception:  # noqa: BLE001
            extra_res = 0
    return (min_inf, extra_res)


def _comfy_patcher_device_accounting(patcher, device) -> tuple[int, int]:
    """Return `(loaded_on_device, unloaded_on_device)` matching ComfyUI `device == current_loaded_device()`."""
    if patcher is None:
        return (0, 0)
    load_dev = getattr(patcher, "load_device", None)
    if load_dev is not None and device is not None:
        if not _same_cuda_device(load_dev, device):
            try:
                same_dev = bool(load_dev == device)
            except Exception:  # noqa: BLE001
                same_dev = False
            if not same_dev:
                return (0, 0)
    m_size = 0
    size_fn = getattr(patcher, "model_size", None)
    if callable(size_fn):
        try:
            raw = size_fn()
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                m_size = max(0, int(raw))
        except Exception:  # noqa: BLE001
            m_size = 0
    m_loaded = 0
    loaded_fn = getattr(patcher, "loaded_size", None)
    if callable(loaded_fn):
        try:
            raw = loaded_fn()
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                m_loaded = max(0, int(raw))
        except Exception:  # noqa: BLE001
            m_loaded = 0
    cur_dev = None
    cur_dev_fn = getattr(patcher, "current_loaded_device", None)
    if callable(cur_dev_fn):
        try:
            cur_dev = cur_dev_fn()
        except Exception:  # noqa: BLE001
            cur_dev = None
    on_device = False
    if cur_dev is not None and device is not None:
        try:
            on_device = bool(device == cur_dev)
        except Exception:  # noqa: BLE001
            on_device = False
        if not on_device and isinstance(device, int) and not isinstance(device, bool):
            on_device = _same_cuda_device(cur_dev, device)
    if on_device:
        return (m_loaded, max(0, m_size - m_loaded))
    return (0, m_size)


def _expand_comfy_models_for_accounting(models):
    """Order-preserving dedup of `models` + `model_patches_models()`, matching ComfyUI `load_models_gpu`."""
    if models is None:
        return ()
    raw = models if isinstance(models, (list, tuple, set)) else (models,)
    out = []
    seen = set()
    for m in raw:
        if m is None:
            continue
        mid = id(m)
        if mid not in seen:
            seen.add(mid)
            out.append(m)
        sub_fn = getattr(m, "model_patches_models", None)
        if callable(sub_fn):
            try:
                subs = sub_fn()
            except Exception:  # noqa: BLE001
                subs = ()
            if subs:
                for sm in subs:
                    if sm is None:
                        continue
                    smid = id(sm)
                    if smid not in seen:
                        seen.add(smid)
                        out.append(sm)
    return tuple(out)


def compute_comfy_load_models_gpu_free_target(models, device, *, memory_required=0, cmm=None) -> int:
    """Compute the free-VRAM target that ComfyUI `load_models_gpu()` passes to `free_memory()`."""
    eff_cmm = _get_comfy_model_management() if cmm is None else cmm
    min_inf, extra_res = _comfy_memory_bounds(eff_cmm)
    mem_req = 0
    if not isinstance(memory_required, bool) and memory_required is not None:
        try:
            if isinstance(memory_required, (int, float)) and math.isfinite(memory_required):
                mem_req = max(0, int(memory_required))
        except (TypeError, ValueError, OverflowError):
            mem_req = 0
    unloaded_total = 0
    for m in _expand_comfy_models_for_accounting(models):
        _loaded_on_dev, unloaded_on_dev = _comfy_patcher_device_accounting(m, device)
        unloaded_total += unloaded_on_dev
    extra_mem = max(min_inf, mem_req + extra_res)
    unloaded_scaled = (unloaded_total * _COMFY_LOAD_MODELS_GPU_MEM_NUM) // _COMFY_LOAD_MODELS_GPU_MEM_DEN
    return unloaded_scaled + extra_mem


def compute_comfy_load_models_gpu_budget(stage_needed_bytes, patcher, device, cmm=None) -> ComfyLoadMemBudget:
    """Compute de-duplicated `memory_required` for `mm.load_models_gpu([patcher], ...)`.

    Models already loaded on `device` subtract `loaded_on_device`; unloaded/cross-device weights
    subtract ComfyUI's `1.1x` load headroom plus `extra_reserved_memory()`, and `effective_free_target`
    honestly reports ComfyUI's unavoidable `minimum_inference_memory()` floor.
    """
    stage_need = 0
    if not isinstance(stage_needed_bytes, bool) and stage_needed_bytes is not None:
        try:
            if isinstance(stage_needed_bytes, (int, float)) and math.isfinite(stage_needed_bytes):
                stage_need = max(0, int(stage_needed_bytes))
        except (TypeError, ValueError, OverflowError):
            stage_need = 0
    eff_cmm = _get_comfy_model_management() if cmm is None else cmm
    min_inf, extra_res = _comfy_memory_bounds(eff_cmm)
    loaded_on_dev = 0
    unloaded_on_dev = 0
    for m in _expand_comfy_models_for_accounting(patcher):
        l_b, u_b = _comfy_patcher_device_accounting(m, device)
        loaded_on_dev += l_b
        unloaded_on_dev += u_b
    residual_need = max(0, stage_need - loaded_on_dev)
    unloaded_ceil = (
        unloaded_on_dev * _COMFY_LOAD_MODELS_GPU_MEM_NUM + _COMFY_LOAD_MODELS_GPU_MEM_DEN - 1
    ) // _COMFY_LOAD_MODELS_GPU_MEM_DEN
    mem_req = max(0, residual_need - unloaded_ceil - extra_res)
    effective_free_target = unloaded_ceil + max(min_inf, mem_req + extra_res)
    return ComfyLoadMemBudget(
        memory_required=mem_req,
        effective_free_target=effective_free_target,
        loaded_on_device=loaded_on_dev,
        unloaded_on_device=unloaded_on_dev,
    )


def _resident_vram_bytes_on_device(owner_or_patchers, device) -> tuple[int, int]:
    """Return `(max_patcher_loaded_on_dev, max_native_resident_on_dev)` for `owner_or_patchers` on `device`."""
    if owner_or_patchers is None:
        return (0, 0)
    objs = (
        owner_or_patchers
        if isinstance(owner_or_patchers, (list, tuple, set, frozenset))
        else (owner_or_patchers,)
    )
    dev_idx = _cuda_device_index(device)
    patcher_loaded_on_dev = 0
    resident_vram_on_dev = 0
    seen_eng = set()
    for obj in objs:
        if obj is None:
            continue
        loaded_on_dev, _unloaded = _comfy_patcher_device_accounting(obj, device)
        if loaded_on_dev > patcher_loaded_on_dev:
            patcher_loaded_on_dev = loaded_on_dev
        if dev_idx is not None:
            cand_engs = []
            eng_fn = getattr(obj, "_engine", None)
            if callable(eng_fn):
                try:
                    e = eng_fn()
                    if e is not None:
                        cand_engs.append(e)
                except Exception:  # noqa: BLE001
                    pass
            e_qf = getattr(obj, "_qf", None)
            if e_qf is not None:
                cand_engs.append(e_qf)
            inner = getattr(obj, "model", None)
            if inner is not None and inner is not obj:
                e_inner = getattr(inner, "_qf", None)
                if e_inner is not None:
                    cand_engs.append(e_inner)
            if callable(getattr(obj, "resident_vram_bytes", None)):
                cand_engs.append(obj)
            for eng in cand_engs:
                real = getattr(eng, "_real", eng)
                eid = id(real)
                if eid in seen_eng:
                    continue
                seen_eng.add(eid)
                eng_dev = getattr(eng, "device_id", None)
                if eng_dev is None or isinstance(eng_dev, bool):
                    eng_dev = getattr(real, "device_id", None)
                if isinstance(eng_dev, int) and not isinstance(eng_dev, bool) and eng_dev >= 0 and eng_dev != dev_idx:
                    continue
                res_b = safe_resident_vram_bytes(eng)
                if res_b > resident_vram_on_dev:
                    resident_vram_on_dev = res_b
    return (patcher_loaded_on_dev, resident_vram_on_dev)


def compute_stage_residual_vram_needed(stage_needed_bytes, owner_or_patchers, device) -> int:
    """Deduct weights already resident on `device` from `stage_needed_bytes` (zero double-billing)."""
    if isinstance(stage_needed_bytes, bool) or stage_needed_bytes is None:
        return 0
    try:
        if not isinstance(stage_needed_bytes, (int, float)) or not math.isfinite(stage_needed_bytes):
            return 0
        stage_need = max(0, int(stage_needed_bytes))
    except (TypeError, ValueError, OverflowError):
        return 0
    if stage_need <= 0:
        return 0
    patcher_loaded_on_dev, resident_vram_on_dev = _resident_vram_bytes_on_device(owner_or_patchers, device)
    return max(0, stage_need - max(patcher_loaded_on_dev, resident_vram_on_dev))


def prepare_native_stage_vram(
    patcher,
    stage_needed_bytes,
    device,
    *,
    ensure_ready_fn=None,
    keep_patchers=(),
    force_full_load=False,
    register_on_gpu=True,
    is_heavy_stage=False,
    cmm=None,
) -> NativeStageVramResult:
    """Single-source native stage admission: pre-reclaim -> ensure -> de-duplicated load_models_gpu -> residual reclaim."""
    stage_need = 0
    if not isinstance(stage_needed_bytes, bool) and stage_needed_bytes is not None:
        try:
            if isinstance(stage_needed_bytes, (int, float)) and math.isfinite(stage_needed_bytes):
                stage_need = max(0, int(stage_needed_bytes))
        except (TypeError, ValueError, OverflowError):
            stage_need = 0
    raw_keep = (patcher,) + _normalize_keep_patchers(keep_patchers)
    keep_objs = []
    seen_keep = set()
    for obj in raw_keep:
        if obj is None:
            continue
        oid = id(obj)
        if oid not in seen_keep:
            seen_keep.add(oid)
            keep_objs.append(obj)
    keep_tuple = tuple(keep_objs)
    allow_surgical = not bool(is_heavy_stage)

    # (a) Pre-load reclaim (deducts weights already resident on `device` so warm runs never over-evict).
    pre_need = compute_stage_residual_vram_needed(stage_need, keep_tuple, device)
    if pre_need > 0:
        reclaim_comfy_vram_for_stage(
            pre_need,
            device,
            keep_patchers=keep_tuple,
            allow_surgical_partial=allow_surgical,
        )

    # (b) Materialize native handle / ensure readiness (abort cleanly on native refusal / fallback).
    if callable(ensure_ready_fn):
        ready = ensure_ready_fn()
        if ready is False:
            return NativeStageVramResult(ready=False, budget=None, residual_needed=0)

    # (c) Register patcher on GPU with de-duplicated ComfyUI `load_models_gpu` memory_required.
    eff_cmm = _get_comfy_model_management() if cmm is None else cmm
    budget = None
    if register_on_gpu and patcher is not None:
        patcher_loaded, native_res = _resident_vram_bytes_on_device(keep_tuple, device)
        # If ensure_ready_fn already placed native weights in VRAM while patcher.current_loaded_device()
        # is still off-device, avoid billing those already-allocated bytes twice inside load_models_gpu.
        extra_native_on_dev = max(0, native_res - patcher_loaded)
        budget = compute_comfy_load_models_gpu_budget(
            max(0, stage_need - extra_native_on_dev),
            patcher,
            device,
            cmm=eff_cmm,
        )
        load_fn = getattr(eff_cmm, "load_models_gpu", None) if eff_cmm is not None else None
        if callable(load_fn):
            if budget.effective_free_target > 0:
                cmm_free = _safe_cmm_free_memory(eff_cmm, device)
                if cmm_free is not None and cmm_free < budget.effective_free_target:
                    reclaim_comfy_vram_for_stage(
                        budget.effective_free_target,
                        device,
                        keep_patchers=keep_tuple,
                        allow_surgical_partial=allow_surgical,
                    )
            load_fn(
                [patcher],
                memory_required=budget.memory_required,
                force_full_load=bool(force_full_load),
            )

    # (d) Post-load residual reclaim (strictly deducts loaded/resident weights on `device`).
    residual_need = compute_stage_residual_vram_needed(stage_need, keep_tuple, device)
    if residual_need > 0:
        reclaim_comfy_vram_for_stage(
            residual_need,
            device,
            keep_patchers=keep_tuple,
            allow_surgical_partial=allow_surgical,
        )
    return NativeStageVramResult(ready=True, budget=budget, residual_needed=residual_need)


def _resolve_eviction_state_model(target):
    if target is None:
        return None
    if (
        hasattr(target, "_qf_eviction_state")
        or hasattr(target, "_qf_evicted_since_last_session")
        or hasattr(target, "_qf")
    ):
        return target
    inner = getattr(target, "model", None)
    return inner if inner is not None else target


def set_qf_eviction_state(target, state: str) -> str:
    """Single-source writer atomically syncing `_qf_eviction_state` and `_qf_evicted_since_last_session`."""
    if not isinstance(state, str) or state not in _QF_EVICTION_STATES:
        raise ValueError(
            f"invalid QuantFunc eviction state {state!r}; expected one of {sorted(_QF_EVICTION_STATES)}"
        )
    mdl = _resolve_eviction_state_model(target)
    if mdl is not None:
        mdl._qf_eviction_state = state
        mdl._qf_evicted_since_last_session = state != "clean"
    return state


def get_qf_eviction_state(target) -> str:
    """Return canonical eviction state ('clean' | 'surgical_partial' | 'evicted') for a model or patcher."""
    mdl = _resolve_eviction_state_model(target)
    if mdl is None:
        return "clean"
    if not bool(getattr(mdl, "_qf_evicted_since_last_session", False)):
        return "clean"
    raw = getattr(mdl, "_qf_eviction_state", None)
    if isinstance(raw, str) and raw in ("surgical_partial", "evicted"):
        return raw
    return "evicted"


def should_escalate_partial_unload_to_full(want_bytes, resident_bytes) -> bool:
    """Single-source integer escalation threshold shared by Trap B and Trap C: `4 * want >= 3 * resident`."""
    if isinstance(want_bytes, bool) or isinstance(resident_bytes, bool):
        return False
    try:
        want = int(want_bytes or 0)
        res = int(resident_bytes or 0)
    except (TypeError, ValueError, OverflowError):
        return False
    if want <= 0 or res < _PARTIAL_UNLOAD_FULL_EVICT_MIN_BYTES:
        return False
    return want >= res or (_PARTIAL_UNLOAD_FULL_EVICT_DEN * want >= _PARTIAL_UNLOAD_FULL_EVICT_NUM * res)


def can_credit_pending_warm_as_freed(*, surgical_partial: bool = False) -> bool:
    """Return False inside `free_memory()` or `surgical_partial=True` so virtual pending bytes are never forged as freed."""
    return (not bool(surgical_partial)) and (not in_free_memory())


def _probe_raw_patcher_torch_model_size(mp) -> tuple[int, bool]:
    """Return `(raw_torch_bytes, probe_failed)` for `mp` (including 1D model_sampling buffers)."""
    if mp is None:
        return (0, False)
    fn = getattr(mp, "_torch_model_size", None)
    if callable(fn):
        try:
            raw = fn()
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                return (max(0, int(raw)), False)
        except Exception:  # noqa: BLE001
            return (1, True)
    raw_sz = getattr(mp, "size", 0)
    if isinstance(raw_sz, (int, float)) and not isinstance(raw_sz, bool) and math.isfinite(raw_sz):
        return (max(0, int(raw_sz)), False)
    return (0, False)


def _raw_patcher_torch_model_size(mp) -> int:
    """Return raw Torch-side module_size bytes reported by patcher (including 1D model_sampling buffers)."""
    raw, failed = _probe_raw_patcher_torch_model_size(mp)
    return 1 if failed else raw


def _patcher_non_sampling_torch_weight_bytes(mp) -> int:
    """Return real Torch layer weight bytes owned by `mp`, excluding 1D `model_sampling.*` schedule buffers.

    All real ComfyUI `BaseModel` instances carry a `model_sampling` submodule whose 1D schedule buffers
    (`sigmas`, `log_sigmas`, `grid`, etc.) make `super().model_size()` non-zero even for pure-native
    QuantFunc DiT models with zero PyTorch layer parameters/buffers.

    Fail-closed contract:
      - If raw `_torch_model_size()` raises, immediately return 1 (fail-closed, never canceled by buffers).
      - If raw `_torch_model_size()` is 0, immediately return 0 (preserves all stub tests).
      - If `mp.model` is not a real `torch.nn.Module`, or reflection fails, return raw bytes (> 0).
      - Any non-zero `nn.Parameter` anywhere (including under `model_sampling`), any non-1D buffer, or any
        non-zero buffer outside `model_sampling` is counted as real Torch weight (> 0).
      - Only 1D schedule buffers under `mp.model.model_sampling` are excluded (zero byte-size guessing).
    """
    raw_torch, probe_failed = _probe_raw_patcher_torch_model_size(mp)
    if probe_failed:
        return 1
    if raw_torch == 0:
        return 0
    mdl = getattr(mp, "model", None)
    if mdl is None:
        return raw_torch
    try:
        import torch  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return raw_torch
    if not isinstance(mdl, torch.nn.Module):
        return raw_torch
    try:
        non_sampling_bytes = 0
        for _pname, param in mdl.named_parameters():
            if param is not None:
                nb = int(param.nbytes)
                if nb > 0:
                    non_sampling_bytes += nb
        has_ms_submod = isinstance(getattr(mdl, "model_sampling", None), torch.nn.Module)
        sampling_persistent_bytes = 0
        for mod_prefix, submod in mdl.named_modules():
            in_sampling = has_ms_submod and (
                mod_prefix == "model_sampling" or mod_prefix.startswith("model_sampling.")
            )
            non_pers = getattr(submod, "_non_persistent_buffers_set", ()) or ()
            bufs = getattr(submod, "_buffers", None)
            if not isinstance(bufs, dict):
                continue
            for bname, buf in bufs.items():
                if buf is None:
                    continue
                nb = int(buf.nbytes)
                if nb <= 0:
                    continue
                if in_sampling and getattr(buf, "ndim", None) == 1:
                    if bname not in non_pers:
                        sampling_persistent_bytes += nb
                else:
                    non_sampling_bytes += nb
    except Exception:  # noqa: BLE001
        return max(1, raw_torch)
    if non_sampling_bytes > 0:
        return max(non_sampling_bytes, max(0, raw_torch - sampling_persistent_bytes))
    if sampling_persistent_bytes > 0:
        obj_patches = getattr(mp, "object_patches", None)
        obj_backup = getattr(mp, "object_patches_backup", None)
        has_ms_patch = (
            (isinstance(obj_patches, dict) and "model_sampling" in obj_patches)
            or (isinstance(obj_backup, dict) and "model_sampling" in obj_backup)
        )
        cached_sz = getattr(mp, "size", 0)
        if (
            has_ms_patch
            and isinstance(cached_sz, (int, float))
            and not isinstance(cached_sz, bool)
            and math.isfinite(cached_sz)
            and raw_torch == max(0, int(cached_sz))
        ):
            return 0
    return max(0, raw_torch - sampling_persistent_bytes)


def _patcher_torch_model_size(mp) -> int:
    """Return Torch-side weight bytes owned by patcher (0 for pure-native QuantFunc patchers)."""
    return _patcher_non_sampling_torch_weight_bytes(mp)


def _is_qf_surgical_partial_capable(lm) -> bool:
    """Return True iff `lm` wraps a pure-native `QFModelPatcher` supporting surgical partial unload."""
    mp = getattr(lm, "model", None)
    if mp is None:
        return False
    if getattr(mp, "_qf_supports_surgical_partial_unload", False) is not True:
        return False
    if _patcher_torch_model_size(mp) != 0:
        return False
    if not callable(getattr(mp, "partially_unload", None)):
        return False
    inner = getattr(mp, "model", None)
    if inner is None or getattr(inner, "_qf", None) is None:
        return False
    return True


def _loaded_model_resident_vram_bytes(lm) -> int:
    """Query best-effort live resident VRAM bytes of a ComfyUI `LoadedModel`."""
    mp = getattr(lm, "model", None)
    inner = getattr(mp, "model", None) if mp is not None else None
    eng = None
    if mp is not None:
        eng_fn = getattr(mp, "_engine", None)
        if callable(eng_fn):
            try:
                eng = eng_fn()
            except Exception:  # noqa: BLE001
                eng = None
    if eng is None and inner is not None:
        eng = getattr(inner, "_qf", None)
    if eng is not None:
        res_b = safe_resident_vram_bytes_or_none(eng)
        if res_b is not None:
            return res_b
    loaded_fn = getattr(lm, "model_loaded_memory", None)
    if callable(loaded_fn):
        try:
            raw = loaded_fn()
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                return max(0, int(raw))
        except Exception:  # noqa: BLE001
            pass
    if mp is not None:
        ls = getattr(mp, "loaded_size", None)
        if callable(ls):
            try:
                raw = ls()
                if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
                    return max(0, int(raw))
            except Exception:  # noqa: BLE001
                pass
    return 0


def _estimate_single_block_bytes(eng, resident_bytes: int) -> int:
    """Best-effort single-block VRAM granularity estimate for surgical partial unload."""
    if eng is None or resident_bytes <= 0:
        return 0
    real = getattr(eng, "_real", None)
    objs = (eng, real) if real is not None and real is not eng else (eng,)
    for obj in objs:
        for attr in ("single_block_bytes", "single_block_vram_bytes", "avg_block_bytes"):
            val = getattr(obj, attr, None)
            if callable(val):
                try:
                    val = val()
                except Exception:  # noqa: BLE001
                    val = None
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0:
                return int(val)
        for count_attr in ("resident_blocks", "num_resident_blocks"):
            cnt = getattr(obj, count_attr, None)
            if callable(cnt):
                try:
                    cnt = cnt()
                except Exception:  # noqa: BLE001
                    cnt = None
            if isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0:
                return (resident_bytes + cnt - 1) // cnt
    return 0


def _try_surgical_partial_unload_loaded_model(lm, want_bytes: int, torch_mod=None) -> bool:
    """Attempt bounded surgical tail-block unload on an eligible pure-native `QFModelPatcher`.

    Returns True iff physical VRAM was released and `res_after > 0` (leaving `surgical_partial` prefix
    resident). Returns False so the caller degrades cleanly to `_unload_loaded_model_full` on
    escalation (`4 * max(want, single_block_est) >= 3 * resident`), unsupported patcher, `freed <= 0`,
    or `res_after <= 0`.
    """
    if want_bytes <= 0 or not _is_qf_surgical_partial_capable(lm):
        return False
    mp = getattr(lm, "model", None)
    inner = getattr(mp, "model", None) if mp is not None else None
    eng = None
    eng_fn = getattr(mp, "_engine", None)
    if callable(eng_fn):
        try:
            eng = eng_fn()
        except Exception:  # noqa: BLE001
            eng = None
    if eng is None and inner is not None:
        eng = getattr(inner, "_qf", None)
    resident = _loaded_model_resident_vram_bytes(lm)
    if resident <= 0:
        return False
    single_block_est = _estimate_single_block_bytes(eng, resident)
    eff_want = max(int(want_bytes), single_block_est)
    if should_escalate_partial_unload_to_full(eff_want, resident):
        return False
    offload_dev = getattr(mp, "offload_device", None)
    if offload_dev is None and torch_mod is not None:
        dev_fn = getattr(torch_mod, "device", None)
        if callable(dev_fn):
            try:
                offload_dev = dev_fn("cpu")
            except Exception:  # noqa: BLE001
                offload_dev = None
    try:
        freed = int(mp.partially_unload(offload_dev, int(want_bytes), surgical_partial=True) or 0)
    except Exception:  # noqa: BLE001
        return False
    if freed <= 0:
        return False
    res_after = _loaded_model_resident_vram_bytes(lm)
    if res_after <= 0:
        if inner is not None:
            set_qf_eviction_state(inner, "evicted")
        return False
    if inner is not None:
        set_qf_eviction_state(inner, "surgical_partial")
    return True


def _soft_offload_dead_vae_cache_vram(cuda_dev):
    """Soft-offload VRAM (unload_vram(0), keeping Host backup warm) from dead-consumer cached VAEs on cuda_dev."""
    h3a = _qf_fac.loaded_internal_submodule("vae.h3_audio_vae", __package__)
    if h3a is None:
        return 0
    cache = getattr(h3a, "_VAE_CACHE", None)
    consumers = getattr(h3a, "_VAE_CONSUMERS", None)
    lock = getattr(h3a, "_VAE_CACHE_LOCK", None)
    sweep_cond = getattr(h3a, "_VAE_SWEEP_COND", None)
    sweeping_keys = getattr(h3a, "_VAE_SWEEPING_KEYS", None)
    if cache is None or consumers is None or lock is None:
        return 0
    h3i = _qf_fac.loaded_internal_submodule("vae.h3_image_vae", __package__)
    retire_fn = getattr(h3i, "_retire_vae_handle", None) if h3i is not None else None
    dev_idx = _cuda_device_index(cuda_dev)
    tid = threading.get_ident()
    targets = []
    with lock:
        for k, eng in list(cache.items()):
            if sweeping_keys is not None and k in sweeping_keys:
                continue
            if eng is None or getattr(eng, "vae", None) is None:
                continue
            if not callable(getattr(eng, "unload_vram", None)):
                continue
            refs = [r for r in consumers.get(k, ()) if r() is not None]
            if refs:
                consumers[k] = refs
                continue
            eng_dev = getattr(eng, "device_id", None)
            if dev_idx is not None and isinstance(eng_dev, int) and not isinstance(eng_dev, bool) and eng_dev != dev_idx:
                continue
            if sweeping_keys is not None:
                sweeping_keys[k] = tid
            targets.append((k, eng))
    freed_total = 0
    for k, eng in targets:
        try:
            res_fn = getattr(eng, "resident_vram_bytes", None)
            res_before = None
            retire_needed = False
            if not callable(res_fn):
                retire_needed = True
            else:
                try:
                    res_before = int(res_fn())
                except Exception:  # noqa: BLE001
                    retire_needed = True
            freed_reported = False
            res_after = None
            if not retire_needed and res_before is not None and res_before > 0:
                try:
                    f, retired = offload_handle_vram_with_oom_fallback(
                        eng, 0, allow_retire=True, non_blocking=True, raise_non_oom=True,
                    )
                except Exception:  # noqa: BLE001
                    f, retired = 0, False
                    retire_needed = True
                if retired:
                    freed_total += max(int(f or 0), res_before)
                    freed_reported = True
                    retire_needed = True
                elif not retire_needed:
                    f_int = max(0, int(f or 0))
                    if f_int > 0:
                        freed_total += f_int
                        freed_reported = True
                    try:
                        res_after = int(res_fn())
                    except Exception:  # noqa: BLE001
                        retire_needed = True
                    else:
                        if not (res_after == 0 and getattr(eng, "vae", None) is not None):
                            retire_needed = True
            if retire_needed and callable(retire_fn):
                if retire_fn(k, requester=None, expected_real=eng):
                    if not freed_reported:
                        delta = max(res_before if isinstance(res_before, int) and res_before > 0 else 1, 1)
                        freed_total += delta
                        note_free_memory_native_freed(delta)
                    elif isinstance(res_after, int) and res_after > 0:
                        freed_total += res_after
                        note_free_memory_native_freed(res_after)
        finally:
            if sweeping_keys is not None:
                with lock:
                    if sweeping_keys.get(k) == tid:
                        sweeping_keys.pop(k, None)
                    if sweep_cond is not None:
                        sweep_cond.notify_all()
    return freed_total


def _is_partially_unloaded_model(lm, *, phys_total=0):
    del phys_total  # retained for call-site compatibility; zero GPU-capacity cliff
    try:
        mp = getattr(lm, "model", None)
        inner = getattr(mp, "model", None) if mp is not None else None
        if inner is not None and getattr(inner, "_qf", None) is not None:
            # Pure-native QuantFunc models (torch_size == 0) manage block residency in C++
            # (block_offload prefixes and intentional surgical partial tail-block yields).
            # Hybrid patchers (torch_size > 0) are never exempted so half-unloaded Torch
            # layers still get cleaned up cleanly.
            if _patcher_torch_model_size(mp) == 0:
                if not bool(getattr(inner, "_qf_evicted_since_last_session", False)):
                    return False
                if getattr(inner, "_qf_eviction_state", None) == "surgical_partial":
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
    missing = object()

    def _pop_if_zombie():
        try:
            real_ref = getattr(lm, "real_model", missing)
        except Exception:  # noqa: BLE001
            return False
        if real_ref is not missing and not callable(real_ref):
            _remove_loaded_model_by_identity(loaded_models, lm)
            return True
        return False

    try:
        unloaded = bool(unload_fn())
    except Exception:  # noqa: BLE001
        _pop_if_zombie()
        return False
    if unloaded:
        _remove_loaded_model_by_identity(loaded_models, lm)
        return True
    _pop_if_zombie()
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


def _idle_eviction_candidates(
    loaded_models,
    cuda_dev,
    keep_objs,
    *,
    require_not_currently_used=False,
    cmm=None,
    phys_total=0,
    partial_cache=None,
):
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
        if partial_cache is not None:
            lm_id = id(lm)
            partial = partial_cache.get(lm_id)
            if partial is None:
                partial = _is_partially_unloaded_model(lm, phys_total=phys_total)
                partial_cache[lm_id] = partial
        else:
            partial = _is_partially_unloaded_model(lm, phys_total=phys_total)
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


_SURGICAL_MIN_YIELD_BYTES = 256 * 1024 * 1024
_SURGICAL_MAX_YIELD_BYTES = 2 * (1 << 30)


def _resolve_native_unload_targets(target_objs, *, device=None):
    """Return deduplicated `(owner_obj, engine_handle)` pairs exposing callable `unload_vram`."""
    if not target_objs:
        return []
    dev_idx = _cuda_device_index(device) if device is not None else None
    targets = []
    seen = set()
    for obj in target_objs:
        if obj is None:
            continue
        eng = None
        eng_fn = getattr(obj, "_engine", None)
        if callable(eng_fn):
            try:
                eng = eng_fn()
            except Exception:  # noqa: BLE001
                eng = None
        if eng is None:
            eng = getattr(getattr(obj, "model", None), "_qf", None)
        if eng is None:
            eng = getattr(obj, "_qf", None)
        if eng is None and callable(getattr(obj, "unload_vram", None)):
            eng = obj
        if eng is None or not callable(getattr(eng, "unload_vram", None)):
            continue
        if device is not None:
            eng_dev = getattr(eng, "device_id", None)
            if isinstance(eng_dev, int) and not isinstance(eng_dev, bool):
                if dev_idx is not None and int(eng_dev) != dev_idx:
                    continue
            else:
                load_dev = getattr(obj, "load_device", None)
                if load_dev is not None and getattr(load_dev, "type", None) == "cuda":
                    if not _same_cuda_device(load_dev, device):
                        continue
        ident = id(eng)
        if ident in seen:
            continue
        seen.add(ident)
        targets.append((obj, eng))
    return targets


def _sync_model_after_native_unload(owner_obj, freed_bytes, *, surgical_partial: bool = False):
    """Keep patcher warm/eviction flags, schedule cache, and free_memory ledger in sync after unload."""
    freed = int(freed_bytes or 0)
    if freed <= 0:
        return
    mdl = getattr(owner_obj, "model", owner_obj) if owner_obj is not None else None
    if mdl is not None:
        if (
            hasattr(mdl, "_qf_evicted_since_last_session")
            or hasattr(mdl, "_qf_eviction_state")
            or hasattr(mdl, "_qf")
        ):
            set_qf_eviction_state(mdl, "surgical_partial" if surgical_partial else "evicted")
        if hasattr(mdl, "_qf_pending_warm_bytes"):
            old_pending = int(getattr(mdl, "_qf_pending_warm_bytes", 0) or 0)
            mdl._qf_pending_warm_bytes = max(0, old_pending - freed)
        clr_sched = getattr(mdl, "_clear_schedule_cache", None)
        if callable(clr_sched):
            try:
                clr_sched()
            except Exception:  # noqa: BLE001
                pass
    try:
        note_free_memory_native_freed(max(1, freed))
    except Exception:  # noqa: BLE001
        pass


def surgical_yield_native_vram(
    needed_bytes,
    device,
    *,
    target_patchers=None,
    keep_patchers=None,
    min_yield_bytes=_SURGICAL_MIN_YIELD_BYTES,
    max_yield_bytes=_SURGICAL_MAX_YIELD_BYTES,
    resident_frac=0.5,
    full_evict=False,
    escalate_to_full=False,
    torch_mod=None,
    mm_mod=None,
):
    """Partially offload only tail blocks of target or idle resident QuantFunc native models.

    When `target_patchers` is None, discovers idle resident QuantFunc models in
    `comfy.model_management.current_loaded_models`, excluding `keep_patchers` and active-stage
    patchers so downstream stages (upscaler, VSR, SR, OpenH3) never evict their own handles.
    """
    if torch_mod is None:
        try:
            import torch as torch_mod  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return 0
    if isinstance(device, int) and not isinstance(device, bool):
        dev_fn = getattr(torch_mod, "device", None)
        if device < 0 or not callable(dev_fn):
            return 0
        run_dev = dev_fn("cuda", int(device))
    else:
        run_dev = device
    if getattr(run_dev, "type", "cpu") != "cuda":
        return 0
    if not full_evict and int(needed_bytes or 0) <= 0:
        return 0

    cmm = mm_mod if mm_mod is not None else _get_comfy_model_management()
    if target_patchers is not None:
        targets = _resolve_native_unload_targets(target_patchers, device=run_dev)
    else:
        loaded_models = getattr(cmm, "current_loaded_models", None) if cmm is not None else None
        if not isinstance(loaded_models, list) or not loaded_models:
            return 0
        keep_objs = _normalize_keep_patchers(keep_patchers) + _snapshot_active_stage_patchers()
        cand_objs = [
            getattr(lm, "model", None)
            for lm in _idle_eviction_candidates(loaded_models, run_dev, keep_objs, cmm=cmm)
        ]
        targets = _resolve_native_unload_targets(cand_objs)
    if not targets:
        return 0

    cuda_mod = getattr(torch_mod, "cuda", None)
    mem_info_fn = getattr(cuda_mod, "mem_get_info", None) if cuda_mod is not None else None
    free_vram = None
    if not full_evict:
        if not callable(mem_info_fn):
            return 0
        try:
            free_vram = int(mem_info_fn(run_dev)[0])
        except Exception:  # noqa: BLE001
            return 0
        raw_shortfall = int(needed_bytes) - free_vram
        if raw_shortfall <= 0:
            return 0
        hi = max(0, int(max_yield_bytes))
        lo = min(hi, max(0, int(min_yield_bytes)))
        remaining = min(hi, max(lo, raw_shortfall))
    else:
        remaining = _cs.QF_UINT64_MAX

    log_obj = _cb.logger(__name__)
    total_freed = 0
    for owner_obj, eng in targets:
        if not full_evict and remaining <= 0:
            break
        req = _cs.QF_UINT64_MAX if full_evict else remaining
        resident = -1
        if not full_evict:
            res_fn = getattr(eng, "resident_vram_bytes", None)
            if callable(res_fn):
                try:
                    resident = int(res_fn())
                except Exception:  # noqa: BLE001
                    resident = -1
                if resident == 0:
                    continue
                if resident > 0 and resident_frac is not None:
                    frac_cap = max(1, int(resident * float(resident_frac)))
                    req = min(req, frac_cap)
                if escalate_to_full and resident > 0 and should_escalate_partial_unload_to_full(req, resident):
                    req = _cs.QF_UINT64_MAX
        if req <= 0:
            continue
        mdl = getattr(owner_obj, "model", owner_obj)
        end_fn = getattr(eng, "end_session_if_open", None)
        if callable(end_fn):
            try:
                was_open, closed = end_fn()
                if was_open and closed and mdl is not None and hasattr(mdl, "_qf_needs_begin"):
                    mdl._qf_needs_begin = True
                if not closed:
                    log_obj.warning("[qf_native] surgical native VRAM yield skipped (session still open)")
                    continue
            except Exception as exc:  # noqa: BLE001
                log_obj.warning("[qf_native] session close before surgical native VRAM yield failed: %s", exc)
                continue
        try:
            freed = int(eng.unload_vram(req) or 0)
        except Exception as exc:  # noqa: BLE001
            log_obj.warning("[qf_native] surgical native VRAM yield skipped (busy or error): %s", exc)
            continue
        if freed > 0:
            total_freed += freed
            if not full_evict:
                remaining -= freed
            did_full = bool(full_evict) or (req >= _cs.QF_UINT64_MAX)
            if not did_full:
                res_after = safe_resident_vram_bytes_or_none(eng)
                if res_after is not None and res_after == 0:
                    did_full = True
            _sync_model_after_native_unload(owner_obj, freed, surgical_partial=(not did_full))
            if not full_evict and callable(mem_info_fn):
                try:
                    if int(mem_info_fn(run_dev)[0]) >= int(needed_bytes):
                        break
                except Exception:  # noqa: BLE001
                    pass

    if total_freed > 0:
        log_obj.info(
            "[qf_native] surgical native VRAM yield released %.2f MiB (need=%.2f MiB, pre_free=%s, full=%s)",
            total_freed / (1024.0 * 1024.0),
            int(needed_bytes or 0) / (1024.0 * 1024.0),
            f"{free_vram / (1024.0 * 1024.0):.2f} MiB" if free_vram is not None else "n/a",
            full_evict,
        )
        soft_fn = getattr(cmm, "soft_empty_cache", None) if cmm is not None else None
        if callable(soft_fn):
            try:
                soft_fn()
            except Exception:  # noqa: BLE001
                pass
        empty_fn = getattr(cuda_mod, "empty_cache", None) if cuda_mod is not None else None
        if callable(empty_fn):
            try:
                if not callable(getattr(cuda_mod, "is_available", None)) or cuda_mod.is_available():
                    empty_fn()
            except Exception:  # noqa: BLE001
                pass
    return total_freed


def reclaim_comfy_vram_for_stage(
    needed_free_bytes,
    device,
    keep_patchers=(),
    force_full_evict_idle_non_kept=True,
    allow_surgical_partial=True,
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
                allow_surgical_partial=allow_surgical_partial,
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
    partial_cache = {}

    def _is_partial_cached(lm):
        lm_id = id(lm)
        cached = partial_cache.get(lm_id)
        if cached is None:
            cached = _is_partially_unloaded_model(lm, phys_total=_phys_total or 0)
            partial_cache[lm_id] = cached
        return cached

    zombies = []
    if force_full_evict_idle_non_kept and isinstance(loaded_models, list) and loaded_models:
        keep_objs = _normalize_keep_patchers(keep_patchers) + _snapshot_active_stage_patchers()
        zombies = [
            lm
            for lm in _idle_eviction_candidates(
                loaded_models,
                cuda_dev,
                keep_objs,
                cmm=cmm,
                phys_total=_phys_total or 0,
                partial_cache=partial_cache,
            )
            if _is_partial_cached(lm)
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

        # Reclaim pinned ComfyUI STREAM_CAST_BUFFERS before evicting real resident models.
        if phys_free < needed:
            cast_freed = release_comfy_stream_cast_buffers(
                cmm,
                torch,
                flush_cache=True,
                use_soft_empty_cache=True,
            )
            if cast_freed > 0:
                updated, _ = _cuda_mem_get_info(torch, cuda_dev)
                if updated is not None:
                    phys_free = updated
                if phys_free >= needed:
                    return phys_free

        # Reclaim idle ComfyUI STREAM_AIMDO_CAST_BUFFERS when aimdo is enabled and VRAM is still short.
        if phys_free < needed and _is_aimdo_enabled(cmm):
            aimdo_freed = release_comfy_aimdo_cast_buffers(
                cmm,
                torch,
                flush_cache=True,
                use_soft_empty_cache=True,
            )
            if aimdo_freed > 0:
                updated, _ = _cuda_mem_get_info(torch, cuda_dev)
                if updated is not None:
                    phys_free = updated
                if phys_free >= needed:
                    return phys_free

        # Soft-offload VRAM from passive-GC'd cached native VAEs (keeping Host backup warm)
        # before evicting live resident models.
        if phys_free < needed:
            dead_vae_freed = _soft_offload_dead_vae_cache_vram(cuda_dev)
            if dead_vae_freed > 0:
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
            candidates = _idle_eviction_candidates(
                loaded_models,
                cuda_dev,
                keep_objs,
                cmm=cmm,
                phys_total=_phys_total or 0,
                partial_cache=partial_cache,
            )
            cmm_free_sufficient = None
            surgical_candidates = []
            for lm in candidates:
                need_more = phys_free < needed
                is_zombie = _is_partial_cached(lm)
                if not need_more and not is_zombie:
                    continue
                if not is_zombie and _classify_loaded_model_evict_kind(lm, cmm) == "legacy":
                    eff_free = _safe_cmm_free_memory(cmm, cuda_dev)
                    if eff_free is not None and eff_free >= needed:
                        cmm_free_sufficient = max(phys_free, eff_free)
                        continue
                if not any(cur is lm for cur in loaded_models) or _is_dead_loaded_model(lm):
                    continue
                did_reclaim = False
                used_surgical = False
                if (
                    allow_surgical_partial
                    and not is_zombie
                    and need_more
                    and _is_qf_surgical_partial_capable(lm)
                ):
                    did_reclaim = _try_surgical_partial_unload_loaded_model(
                        lm, max(0, needed - phys_free), torch_mod=torch
                    )
                    used_surgical = did_reclaim
                if not did_reclaim:
                    did_reclaim = _unload_loaded_model_full(lm, loaded_models)
                if did_reclaim:
                    if used_surgical:
                        surgical_candidates.append(lm)
                    _flush_cache()
                    updated, _ = _cuda_mem_get_info(torch, cuda_dev)
                    if updated is None:
                        updated = _safe_cmm_free_memory(cmm, cuda_dev)
                    if updated is not None:
                        phys_free = updated
            # Bounded surgical top-up when Pass 1 left phys_free slightly shy of needed (e.g. block
            # granularity or CUDA allocator fragmentation) so we avoid falling into ComfyUI's
            # free_memory() -> LoadedModel.model_unload() -> detach() cliff.
            if phys_free < needed and allow_surgical_partial and surgical_candidates:
                for _top_round in (0, 1):
                    if phys_free >= needed:
                        break
                    made_progress = False
                    for lm in list(surgical_candidates):
                        if phys_free >= needed:
                            break
                        if not any(cur is lm for cur in loaded_models) or _is_dead_loaded_model(lm):
                            continue
                        if not _is_qf_surgical_partial_capable(lm):
                            continue
                        prev_free = phys_free
                        top_ok = _try_surgical_partial_unload_loaded_model(
                            lm, max(0, needed - phys_free), torch_mod=torch
                        )
                        if not top_ok:
                            top_ok = _unload_loaded_model_full(lm, loaded_models)
                        if top_ok:
                            _flush_cache()
                            updated, _ = _cuda_mem_get_info(torch, cuda_dev)
                            if updated is None:
                                updated = _safe_cmm_free_memory(cmm, cuda_dev)
                            if updated is not None:
                                phys_free = updated
                            if phys_free > prev_free:
                                made_progress = True
                    if not made_progress:
                        break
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
            if _is_cuda_stream_capturing(torch):
                return
            release_comfy_stream_cast_buffers(None, torch, flush_cache=False, use_soft_empty_cache=False)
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
        if st is not None and st != _cs.QF_OK:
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
_ENV_WDDM_SIMULATE = "QF_WDDM_SIMULATE"
_ENV_SAFETY_MARGIN_MB = "QF_SAFETY_MARGIN_MB"
_WDDM_MARGIN_1GIB_BYTES = 1 << 30
_WDDM_MARGIN_4GIB_BYTES = 4 << 30
_WDDM_MARGIN_MIN_BYTES = 1024 << 20
_WDDM_MARGIN_MAX_BYTES = 1536 << 20
_WDDM_MARGIN_PCT = 12
_IN_UNLOAD_ALL_MODELS = ContextVar("qf_in_unload_all_models", default=False)
_IN_FREE_MEMORY = ContextVar("qf_in_free_memory", default=False)
_FREE_MEMORY_KEEP_LOADED = ContextVar("qf_free_memory_keep_loaded", default=())
_FREE_MEMORY_FREED_BOX = ContextVar("qf_free_memory_freed_box", default=None)


def in_unload_all_models():
    """Return True while the current execution context is inside ComfyUI's unload_all_models()."""
    return bool(_IN_UNLOAD_ALL_MODELS.get())


def _enter_unload_all_models():
    return _IN_UNLOAD_ALL_MODELS.set(True)


def _exit_unload_all_models(token):
    _IN_UNLOAD_ALL_MODELS.reset(token)


def in_free_memory():
    """Return True while the current execution context is inside ComfyUI's free_memory()."""
    return bool(_IN_FREE_MEMORY.get())


def _enter_free_memory(keep_loaded=()):
    prev_keep = _FREE_MEMORY_KEEP_LOADED.get()
    merged = tuple(prev_keep) + tuple(keep_loaded or ())
    box = [0]
    tok_flag = _IN_FREE_MEMORY.set(True)
    tok_keep = _FREE_MEMORY_KEEP_LOADED.set(merged)
    tok_box = _FREE_MEMORY_FREED_BOX.set(box)
    return (tok_flag, tok_keep, tok_box, box)


def _exit_free_memory(tokens):
    tok_flag, tok_keep, tok_box, box = tokens
    try:
        _FREE_MEMORY_FREED_BOX.reset(tok_box)
        outer_box = _FREE_MEMORY_FREED_BOX.get()
        if outer_box is not None and box[0] > 0:
            outer_box[0] += box[0]
    finally:
        try:
            _FREE_MEMORY_KEEP_LOADED.reset(tok_keep)
        finally:
            _IN_FREE_MEMORY.reset(tok_flag)


def note_free_memory_native_freed(nbytes):
    """Record native VRAM freed within the active free_memory() frame so CUDA cache is flushed."""
    if not nbytes or nbytes <= 0:
        return
    box = _FREE_MEMORY_FREED_BOX.get()
    if box is not None:
        box[0] += int(nbytes)


def _raw_handle_identity(obj):
    """Canonical raw native handle identity tuple, or None when closed/unmaterialized."""
    if obj is None:
        return None
    for kind, attr in (("xfm", "xfm"), ("vae", "vae"), ("clip", "clip_handle")):
        ptr = getattr(obj, attr, None)
        if ptr is None:
            continue
        val = getattr(ptr, "value", ptr)
        if val is None:
            continue
        try:
            ival = int(val)
        except (TypeError, ValueError):
            continue
        if ival == 0:
            continue
        lib = getattr(obj, "lib", None)
        try:
            lib_id = _cs.library_identity(lib) if lib is not None else None
        except Exception:  # noqa: BLE001
            lib_id = id(lib) if lib is not None else None
        return (kind, lib_id, ival)
    return None


def _expand_protected_identities(objs):
    ids = set()
    eng_keys = set()
    queue = [o for o in (objs or ()) if o is not None]
    visited = set()
    while queue:
        cur = queue.pop()
        cid = id(cur)
        if cid in visited:
            continue
        visited.add(cid)
        ids.add(cid)
        for id_attr in ("_engine_identity", "_vae_identity"):
            id_fn = getattr(cur, id_attr, None)
            if callable(id_fn):
                try:
                    ek = id_fn()
                    if ek is not None:
                        eng_keys.add(ek)
                except Exception:  # noqa: BLE001
                    pass
        raw_id = _raw_handle_identity(cur)
        if raw_id is not None:
            eng_keys.add(raw_id)
        for attr in (
            "model", "real_model", "first_stage_model", "_qf", "_real",
            "_qf_clip_holder", "_xfm_ctx", "_vae_ctx",
        ):
            try:
                sub = getattr(cur, attr, None)
            except Exception:  # noqa: BLE001
                sub = None
            if sub is not None and id(sub) not in visited:
                queue.append(sub)
        if isinstance(cur, dict):
            for k in ("_xfm_ctx", "_vae_ctx"):
                sub = cur.get(k)
                if sub is not None and id(sub) not in visited:
                    queue.append(sub)
    return ids, eng_keys


def is_handle_protected_in_free_memory(patcher, model=None, eng=None):
    """Return True if patcher/model/eng (or a sibling clone sharing the same engine) is protected."""
    protected = tuple(_FREE_MEMORY_KEEP_LOADED.get() or ()) + _snapshot_active_stage_patchers()
    if not protected:
        return False
    prot_ids, prot_keys = _expand_protected_identities(protected)
    candidates = [patcher, model, eng]
    if eng is not None:
        real = getattr(eng, "_real", None)
        if real is not None:
            candidates.append(real)
    if patcher is not None:
        hld = getattr(patcher, "_qf_clip_holder", None)
        if hld is not None:
            candidates.append(hld)
    for item in candidates:
        if item is None:
            continue
        if id(item) in prot_ids:
            return True
        for id_attr in ("_engine_identity", "_vae_identity"):
            id_fn = getattr(item, id_attr, None)
            if callable(id_fn):
                try:
                    ek = id_fn()
                    if ek is not None and ek in prot_keys:
                        return True
                except Exception:  # noqa: BLE001
                    pass
        raw_id = _raw_handle_identity(item)
        if raw_id is not None and raw_id in prot_keys:
            return True
    return False


_NATIVE_STATUS_RE = re.compile(r"\bstatus\s+(\d+)\b")


def is_oom_exception(exc):
    """Detect structured QF_ERR_OOM, torch.cuda.OutOfMemoryError, MemoryError, or OOM messages."""
    if exc is None:
        return False
    st = getattr(exc, "qf_status", None)
    if isinstance(st, int) and not isinstance(st, bool):
        return st == _cs.QF_ERR_OOM
    try:
        import torch  # noqa: PLC0415
        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:  # noqa: BLE001
        pass
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    m_status = _NATIVE_STATUS_RE.search(msg)
    if m_status is not None and int(m_status.group(1)) != _cs.QF_ERR_OOM:
        return False
    return (
        "out of memory" in msg
        or "qf_err_oom" in msg
        or "vram grow failed" in msg
        or f"(status {_cs.QF_ERR_OOM})" in msg
    )


def _is_quantfunc_patcher(obj) -> bool:
    """Duck-typed check identifying any QuantFunc ModelPatcher (FastCLIP / DiT / VAE) without L2 imports."""
    if obj is None:
        return False
    if hasattr(obj, "_qf_clip_holder"):
        return True
    if callable(getattr(obj, "_engine", None)):
        return True
    mdl = getattr(obj, "model", None)
    return mdl is not None and getattr(mdl, "_qf", None) is not None


def _run_holder_post_unload_cb(hld, *, log_obj=None, context: str = "_post_unload_cb") -> None:
    """Invoke optional holder `_post_unload_cb()` safely with warning logging on failure."""
    post_cb = getattr(hld, "_post_unload_cb", None)
    if not callable(post_cb):
        return
    try:
        post_cb()
        try:
            hld._qf_post_unload_idle_ran = True  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        eff_log = log_obj if log_obj is not None else _cb.logger(__name__)
        eff_log.warning("[qf_native] FastCLIP %s failed: %s", context, exc)


def safe_resident_vram_bytes_or_none(handle, *, non_blocking: bool = False):
    """Query resident VRAM bytes on any QuantFunc handle; returns None if missing/unsupported/error."""
    if handle is None:
        return 0
    fn = getattr(handle, "resident_vram_bytes", None)
    if not callable(fn):
        return None
    try:
        if non_blocking:
            try:
                params = inspect.signature(fn).parameters
                if "non_blocking" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    val = fn(non_blocking=True)
                else:
                    val = fn()
            except (TypeError, ValueError):
                val = fn()
        else:
            val = fn()
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return None
        return int(val)
    except Exception:  # noqa: BLE001
        return None


def safe_resident_vram_bytes(handle, *, non_blocking: bool = False):
    """Best-effort query of resident VRAM bytes on any QuantFunc handle; returns 0 on error."""
    res = safe_resident_vram_bytes_or_none(handle, non_blocking=non_blocking)
    return 0 if res is None else int(res)


def _is_raw_handle_shared_in_caches(handle):
    """Return True if a raw native handle is owned by any registered plugin cache (must retire via cache chokepoint)."""
    if handle is None:
        return False
    return _qf_cache_reg.CACHE_REGISTRY.owns_raw_handle(handle)


def _call_handle_unload_vram(handle, bytes_requested, non_blocking):
    unload_fn = getattr(handle, "unload_vram", None)
    if not callable(unload_fn):
        return None
    is_clip = hasattr(handle, "clip_handle") or hasattr(handle, "_encoding_depth")
    try:
        sig = inspect.signature(unload_fn)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        params = None
    if is_clip:
        if params is not None and any(p.name == "non_blocking" for p in params):
            return int(unload_fn(non_blocking=bool(non_blocking)) or 0)
        return int(unload_fn() or 0)
    if params is not None:
        pos_params = [
            p for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        if not pos_params and not has_varargs:
            if any(p.name == "non_blocking" for p in params):
                return int(unload_fn(non_blocking=bool(non_blocking)) or 0)
            return int(unload_fn() or 0)
    return int(unload_fn(bytes_requested) or 0)


def offload_handle_vram_with_oom_fallback(
    handle,
    bytes_requested=_cs.QF_UINT64_MAX,
    *,
    allow_retire=True,
    non_blocking=False,
    raise_non_oom=False,
):
    """Soft-unload native handle VRAM; on Host RAM OOM fall back cleanly to retire/close/destroy.

    Returns (freed_bytes, retired_bool).
    """
    if handle is None:
        return 0, False
    log = _cb.logger(__name__)
    before = safe_resident_vram_bytes(handle, non_blocking=non_blocking)
    try:
        freed = _call_handle_unload_vram(handle, bytes_requested, non_blocking)
        if freed is None:
            return 0, False
        if freed > 0:
            note_free_memory_native_freed(freed)
        return freed, False
    except Exception as exc:  # noqa: BLE001
        if not (allow_retire and is_oom_exception(exc)):
            if raise_non_oom:
                raise
            log.warning("[qf_native] native VRAM unload skipped (non-OOM error): %s", exc)
            return 0, False

        # Host RAM OOM fallback: respect reference_audio_pending() fail-closed first.
        ref_pending_fn = getattr(handle, "reference_audio_pending", None)
        ref_pending = False
        if callable(ref_pending_fn):
            try:
                ref_pending = bool(ref_pending_fn())
            except Exception:  # noqa: BLE001
                ref_pending = True
        if ref_pending:
            log.warning("[qf_native] Host RAM OOM fallback retire skipped: reference_audio_pending is True")
            return 0, False

        # 1) QFLazyEngine / QFLazyVaeEngine / _FastClipHandleHolder: retire_for_full_unload()
        retire_fn = getattr(handle, "retire_for_full_unload", None)
        if callable(retire_fn):
            try:
                if _call_retire_for_full_unload(retire_fn, non_blocking=non_blocking):
                    log.warning("[qf_native] Host RAM OOM during unload_vram; retired handle cleanly: %s", exc)
                    note_free_memory_native_freed(max(before, 1))
                    return before, True
            except Exception as r_exc:  # noqa: BLE001
                log.warning("[qf_native] Host RAM OOM fallback retire_for_full_unload failed: %s", r_exc)
            return 0, False

        # 2) _FastClipHandleHolder: atomically close under holder._lock only when idle (_encoding_depth == 0)
        close_idle_fn = getattr(handle, "close_if_idle", None)
        if callable(close_idle_fn):
            try:
                if bool(close_idle_fn(non_blocking=non_blocking)):
                    log.warning("[qf_native] Host RAM OOM during FastCLIP unload_vram; closed handle: %s", exc)
                    note_free_memory_native_freed(max(before, 1))
                    return before, True
            except Exception as c_exc:  # noqa: BLE001
                log.warning("[qf_native] Host RAM OOM fallback FastCLIP close failed: %s", c_exc)
            return 0, False
        if (hasattr(handle, "clip_handle") or hasattr(handle, "_encoding_depth")) and callable(
            getattr(handle, "close", None)
        ):
            lock = getattr(handle, "_lock", None)
            acquired = False
            if lock is not None:
                acquired = lock.acquire(blocking=not non_blocking)
                if not acquired:
                    return 0, False
            try:
                if int(getattr(handle, "_encoding_depth", 0) or 0) == 0:
                    handle.close()
                    log.warning("[qf_native] Host RAM OOM during FastCLIP unload_vram; closed handle: %s", exc)
                    note_free_memory_native_freed(max(before, 1))
                    return before, True
            except Exception as c_exc:  # noqa: BLE001
                log.warning("[qf_native] Host RAM OOM fallback FastCLIP close failed: %s", c_exc)
            finally:
                if acquired and lock is not None:
                    lock.release()
            return 0, False

        # 3) Raw QFEngineHandle / QFVaeEngineHandle / QFAudioVaeEngineHandle (e.g. VSR/PSSR):
        #    retire only when no open session, no pending reference audio (re-checked under _destroy_lock),
        #    and not owned by shared plugin caches.
        retire_raw_fn = getattr(handle, "_retire_on_oom", None)
        if (
            callable(retire_raw_fn)
            and getattr(handle, "current_session", None) is None
            and not _is_raw_handle_shared_in_caches(handle)
        ):
            try:
                if bool(retire_raw_fn()):
                    log.warning("[qf_native] Host RAM OOM during raw handle unload_vram; retired handle: %s", exc)
                    note_free_memory_native_freed(max(before, 1))
                    return before, True
            except Exception as d_exc:  # noqa: BLE001
                log.warning("[qf_native] Host RAM OOM fallback retire failed: %s", d_exc)
        return 0, False


def _parse_optional_env_mb(env_key):
    """Parse an optional non-negative integer MiB env var without raising; returns bytes or None."""
    raw = os.environ.get(env_key)
    if not raw:
        return None
    if not (raw.isascii() and raw.isdigit()):
        return None
    mb = int(raw)
    if mb > (_cs.QF_UINT64_MAX >> 20):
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
    host_reserved = _parse_optional_env_mb(_cs._ENV_HOST_RESERVED_VRAM_MB)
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
    if not (_cs._IS_WINDOWS or os.environ.get(_ENV_WDDM_SIMULATE) == "1"):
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
        if st is not None and st != _cs.QF_OK:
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
        if st is not None and st != _cs.QF_OK:
            return False
        _LOAD_PROGRESS_CB_FN = fn
        if not _LOAD_PROGRESS_CB_ATEXIT_REGISTERED:
            atexit.register(_unregister_load_progress_cb)
            _LOAD_PROGRESS_CB_ATEXIT_REGISTERED = True
        return True


def has_introspection_capi(lib=None, symbol_name=None):
    target = _rs._LIB if lib is None else lib
    return _qf_eng_query.has_introspection_capi(target, symbol_name=symbol_name)


def probe_checkpoint_capabilities_json(checkpoint_path, hint_arch=None, *, lib=None, use_cache=True):
    target = _rs._LIB if lib is None else lib
    return _qf_eng_query.probe_checkpoint_capabilities_json(
        target,
        checkpoint_path,
        hint_arch=hint_arch,
        last_err_fn=_cb.last_err,
        make_err_fn=_cb.make_status_runtime_error,
        use_cache=use_cache,
    )


def query_model_runtime_policy_json(arch_id, sm_arch=0, *, lib=None, use_cache=True):
    target = _rs._LIB if lib is None else lib
    return _qf_eng_query.query_model_runtime_policy_json(
        target,
        arch_id,
        sm_arch=sm_arch,
        last_err_fn=_cb.last_err,
        make_err_fn=_cb.make_status_runtime_error,
        use_cache=use_cache,
    )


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
                return arch_code >= _cs._MIN_NATIVE_BF16_SM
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

    sm = _mu._gpu_sm(dev_idx)
    return bool(sm is not None and int(sm) >= _cs._MIN_NATIVE_BF16_SM)


# ── Transformer creation, VRAM estimate & live handle ────────────────────────

_FORBIDDEN_CREATE_KEYS = frozenset({
    "cache_mode", "cache_thresh", "step_cache", "block_cache",
    "step_cache_thresh", "block_cache_thresh", "step_cache_diff_beta",
    "ref_mask_flag",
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
    """Enforce deep retired-key refusal and top-level 23-key CREATE_CONFIG_ALLOWLIST (fail-closed)."""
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
    unknown = sorted(k for k in cfg if k not in _qf_allowlists.CREATE_CONFIG_ALLOWLIST)
    if unknown:
        raise ValueError(
            f"qf_native: unsupported create config key(s): {unknown!r}; "
            f"only the {len(_qf_allowlists.CREATE_CONFIG_ALLOWLIST)} ABI v17 CREATE_CONFIG_ALLOWLIST keys are permitted"
        )
    out = dict(cfg)
    if "weight_bit_mode" in out and out["weight_bit_mode"] is not None:
        out["weight_bit_mode"] = _qf_allowlists.normalize_weight_bit_mode(out["weight_bit_mode"])
    return out


def _normalize_cfg_context_pairs(raw_pairs):
    """Validate optional session option cfg_context_pairs against ABI v17 bounds."""
    if raw_pairs is None:
        return None
    if not isinstance(raw_pairs, (list, tuple)):
        raise ValueError(
            f"CA_OPT_CFGPAIR: cfg_context_pairs must be a JSON array, got {type(raw_pairs).__name__}"
        )
    if len(raw_pairs) == 0 or len(raw_pairs) > _cs._MAX_CFG_CONTEXT_PAIRS:
        raise ValueError(
            f"CA_OPT_CFGPAIR: cfg_context_pairs length must be in [1, {_cs._MAX_CFG_CONTEXT_PAIRS}], "
            f"got {len(raw_pairs)}"
        )
    req_keys = ("pair_key", "seq0", "seq1", "key_b0", "key_b1")
    req_keys_set = frozenset(req_keys)
    int32_max = (1 << 31) - 1
    seen_pair_keys = set()
    clean = []
    for idx, entry in enumerate(raw_pairs):
        if not isinstance(entry, dict):
            raise ValueError(
                f"CA_OPT_CFGPAIR: cfg_context_pairs[{idx}] must be an object, got {type(entry).__name__}"
            )
        extra = sorted(repr(k) for k in entry if k not in req_keys_set)
        if extra:
            raise ValueError(
                f"CA_OPT_CFGPAIR: cfg_context_pairs[{idx}] has unexpected field(s): {extra}"
            )
        missing = [k for k in req_keys if k not in entry]
        if missing:
            raise ValueError(
                f"CA_OPT_CFGPAIR: cfg_context_pairs[{idx}] missing required field(s): {missing}"
            )
        vals = {}
        for k in req_keys:
            v = entry[k]
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(
                    f"CA_OPT_CFGPAIR: cfg_context_pairs[{idx}][{k!r}] must be an integer, got {v!r}"
                )
            vals[k] = int(v)
        if vals["pair_key"] <= 0 or vals["pair_key"] > _cs.QF_UINT64_MAX or vals["pair_key"] in seen_pair_keys:
            raise ValueError(
                f"CA_OPT_CFGPAIR: cfg_context_pairs[{idx}].pair_key={vals['pair_key']} "
                f"must be in [1, {_cs.QF_UINT64_MAX}] and unique"
            )
        seen_pair_keys.add(vals["pair_key"])
        if not (0 < vals["seq0"] <= int32_max and 0 < vals["seq1"] <= int32_max):
            raise ValueError(
                f"CA_OPT_CFGPAIR: cfg_context_pairs[{idx}] seq0={vals['seq0']}, seq1={vals['seq1']} "
                f"must be in [1, {int32_max}]"
            )
        if not (0 <= vals["key_b0"] <= _cs.QF_UINT64_MAX and 0 <= vals["key_b1"] <= _cs.QF_UINT64_MAX):
            raise ValueError(
                f"CA_OPT_CFGPAIR: cfg_context_pairs[{idx}] key_b0/key_b1 must be in [0, {_cs.QF_UINT64_MAX}]"
            )
        clean.append(vals)
    return clean


def validate_session_options(options_json, *, lib=None):
    """Enforce top-level SESSION_OPTIONS_ALLOWLIST, bounds, and <0.0.30/<0.0.31 session-key gates."""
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
    unknown = sorted(k for k in doc if k not in _qf_allowlists.SESSION_OPTIONS_ALLOWLIST)
    if unknown:
        raise ValueError(
            f"qf_native: unsupported session option key(s): {unknown!r}; "
            f"only the {len(_qf_allowlists.SESSION_OPTIONS_ALLOWLIST)} ABI v17 SESSION_OPTIONS_ALLOWLIST keys are permitted"
        )
    out = dict(doc)
    if "cfg_context_pairs" in out and out["cfg_context_pairs"] is not None:
        out["cfg_context_pairs"] = _normalize_cfg_context_pairs(out["cfg_context_pairs"])
    if "prefix_2x" in out and out["prefix_2x"] is not None:
        out["prefix_2x"] = _qf_allowlists.normalize_prefix_2x(out["prefix_2x"])
    if "cuda_graph_mode" in out and out["cuda_graph_mode"] is not None:
        out["cuda_graph_mode"] = _qf_allowlists.normalize_cuda_graph_mode(out["cuda_graph_mode"])
    if "allow_empty_ref_step" in out and out["allow_empty_ref_step"] is not None:
        out["allow_empty_ref_step"] = _qf_allowlists.normalize_allow_empty_ref_step(out["allow_empty_ref_step"])
    if "ref_mask_flag" in out and out["ref_mask_flag"] is not None:
        out["ref_mask_flag"] = _qf_allowlists.normalize_ref_mask_flag(out["ref_mask_flag"])
    if "step_cache_diff_beta" in out and out["step_cache_diff_beta"] is not None:
        out["step_cache_diff_beta"] = _qf_allowlists.normalize_step_cache_diff_beta(out["step_cache_diff_beta"])
    ref_norm = normalize_refine_options(out)
    out.update(ref_norm)
    if lib is not None and _vp.is_real_or_versioned_engine_lib(lib) and not _vp.engine_supports_v030(lib):
        for v30_key in _qf_allowlists.V030_SESSION_KEYS:
            if v30_key not in out:
                continue
            val = out[v30_key]
            if v30_key in ("prefix_2x", "cuda_graph_mode"):
                if val in (None, "auto"):
                    out.pop(v30_key, None)
                else:
                    _vp.assert_engine_supports_v030(lib, f"{v30_key}={val!r}")
            elif v30_key == "allow_empty_ref_step":
                if not val:
                    out.pop(v30_key, None)
                else:
                    _vp.assert_engine_supports_v030(lib, "allow_empty_ref_step=True")
            elif v30_key == "refine_steps":
                _vp.assert_engine_supports_v030(lib, "refine_steps")
    if lib is not None and _vp.is_real_or_versioned_engine_lib(lib) and not _vp.engine_supports_v031(lib):
        for v31_key in _qf_allowlists.V031_SESSION_KEYS:
            if v31_key not in out:
                continue
            val = out[v31_key]
            if v31_key == "step_cache_diff_beta":
                if val is None or val == 0.0:
                    out.pop(v31_key, None)
                else:
                    _vp.assert_engine_supports_v031(lib, f"step_cache_diff_beta={val!r}")
            elif v31_key == "ref_mask_flag":
                if val is None:
                    out.pop(v31_key, None)
                else:
                    _vp.assert_engine_supports_v031(lib, f"ref_mask_flag={val!r}")
    return out


def _refuse_second_arch(device_id):
    if device_id == _rs._ENGINE_DEVICE or _mu._engine_platform() is None or _mu._engine_local_choice():
        return
    sm, m = _mu._gpu_sm(device_id), _mu._installed_pair()[1]
    if sm is None or m is None or sm in m["sms"]:
        return
    raise RuntimeError(
        f"PAR_HETEROG_SM: GPU {device_id} is SM {sm // 10}.{sm % 10}, which differs from this ComfyUI's "
        f"QuantFunc engine built for SM {' / '.join(f'{s // 10}.{s % 10}' for s in m['sms'])} (GPU {_rs._ENGINE_DEVICE}). "
        f"Homogeneous GPUs of the same architecture are required per ComfyUI instance (CUDA_VISIBLE_DEVICES).")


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
    """Validate optional step-level refine options (delegates to single-source allowlists)."""
    return _qf_allowlists.normalize_refine_options(opts)


def make_create_params(*, weights_path, device_id=0, config_json=None):
    """Build QFXfmCreateParams without loading a library or mutating caller dicts."""
    device_id = operator.index(device_id)
    if not 0 <= device_id < (1 << 31):
        raise ValueError("device_id must fit nonnegative int32")
    _refuse_second_arch(device_id)
    if config_json is not None:
        config_json = validate_create_config(config_json)
    try:
        cdir = _au._default_cache_dir()
        os.makedirs(cdir, exist_ok=True)
        env_lp = os.environ.get(_cs._ENV_LICENSE_PATH, "").strip()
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
    p = _cs.QFXfmCreateParams(struct_size=ctypes.sizeof(_cs.QFXfmCreateParams), device_id=device_id)
    p._keep = [_cs._enc(weights_path)]
    p.weights_path = p._keep[0]
    if config_json is not None:
        cj = json.dumps(config_json) if isinstance(config_json, dict) else config_json
        p._keep.append(_cs._enc(cj))
        p.config_json = p._keep[-1]
    return p


def _sanitize_create_params_for_engine_version(lib, p):
    """Validate V030_CREATE_CONFIG_KEYS against #95/#96 capabilities and strip on <0.0.30 engines."""
    validated_cfg = validate_create_config(getattr(p, "config_json", None))
    if not isinstance(validated_cfg, dict):
        return p
    present_v30 = [k for k in _qf_allowlists.V030_CREATE_CONFIG_KEYS if k in validated_cfg]
    if not present_v30:
        return p

    wbm = validated_cfg.get("weight_bit_mode")
    if _vp.is_real_or_versioned_engine_lib(lib) and not _vp.engine_supports_v030(lib):
        if wbm in ("a4w3", "a4w2"):
            raise _cb.make_status_runtime_error(
                f"QuantFunc weight_bit_mode={wbm!r} requires QuantFunc PC Engine >= 0.0.30",
                _cs.QF_ERR_UNSUPPORTED,
            )
        stripped_cfg = {k: v for k, v in validated_cfg.items() if k not in _qf_allowlists.V030_CREATE_CONFIG_KEYS}
        p_copy = _cs.QFXfmCreateParams()
        ctypes.memmove(ctypes.byref(p_copy), ctypes.byref(p), ctypes.sizeof(_cs.QFXfmCreateParams))
        enc_cfg = _cs._enc(json.dumps(stripped_cfg))
        p_copy._keep = [getattr(p, "_keep", None), enc_cfg]
        p_copy.config_json = enc_cfg
        return p_copy

    if wbm is not None and wbm != "auto":
        wp_raw = getattr(p, "weights_path", None)
        wp_str = wp_raw.decode("utf-8", errors="replace") if isinstance(wp_raw, (bytes, bytearray)) else str(wp_raw or "")
        probed = None
        if wp_str and _qf_eng_query.has_introspection_capi(lib, "qf_probe_checkpoint_capabilities_json"):
            try:
                probed = _qf_eng_query.probe_checkpoint_capabilities_json(
                    lib,
                    wp_str,
                    hint_arch=None,
                    last_err_fn=_cb.last_err,
                    make_err_fn=_cb.make_status_runtime_error,
                )
            except Exception:  # noqa: BLE001
                probed = None
        if probed is None:
            arch_str = str(validated_cfg.get("model_arch") or "").strip()
            if arch_str and _qf_eng_query.has_introspection_capi(lib, "qf_query_model_runtime_policy_json"):
                try:
                    from ..introspection import safetensors_header as _sh  # noqa: PLC0415

                    probed = _qf_eng_query.query_model_runtime_policy_json(
                        lib,
                        _sh.engine_policy_arch_id(arch_str),
                        0,
                        last_err_fn=_cb.last_err,
                        make_err_fn=_cb.make_status_runtime_error,
                    )
                except Exception:  # noqa: BLE001
                    probed = None
        if isinstance(probed, dict):
            supported = probed.get("supports_weight_bit_mode")
            if isinstance(supported, list):
                allowed = set(supported)
                if wbm not in allowed:
                    raise _cb.make_status_runtime_error(
                        f"QuantFunc checkpoint/model does not support weight_bit_mode={wbm!r}; "
                        f"supported modes: {supported}",
                        _cs.QF_ERR_UNSUPPORTED,
                    )
    return p


def estimate_vram(lib, create_params):
    """Header-only VRAM estimate via qf_xfm_estimate_vram (no GPU allocation)."""
    fn = getattr(lib, "qf_xfm_estimate_vram", None)
    if fn is None:
        return _cs.ColdNeed(None, None)
    eff_params = _sanitize_create_params_for_engine_version(lib, create_params)
    ov_key, ov_url, ov_cache = _au._extract_auth_overrides_from_config(getattr(eff_params, "config_json", None))
    _au._sync_native_auth_config(
        lib,
        api_key_override=ov_key,
        server_url=ov_url,
        cache_dir=ov_cache,
        device_id=max(0, int(getattr(eff_params, "device_id", 0) or 0)),
    )
    est = _cs.QFVramEstimate(struct_size=ctypes.sizeof(_cs.QFVramEstimate))
    st = fn(ctypes.byref(eff_params), ctypes.byref(est))
    if st == _cs.QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
        return _cs.ColdNeed(
            int(est.resident_weight_bytes),
            None,
            int(est.min_offload_bytes),
            int(est.working_set_floor_bytes),
            int(est.recommended_offload_mode),
        )
    if st == _cs.QF_ERR_AUTH:
        raise _au._AuthRuntimeError(
            _au._format_license_auth_error(_cb.last_err(lib), f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
        )
    if st == _cs.QF_ERR_INVALID_ARG:
        raise RuntimeError(f"QuantFunc cold VRAM estimate refused: {_cb.last_err(lib)}")
    return _cs.ColdNeed(None, f"status {st}: {_cb.last_err(lib)}")


def query_device_caps(lib, device_id=0):
    """Query hardware capabilities via qf_device_query_caps."""
    caps = _cs.QFDeviceCaps(struct_size=ctypes.sizeof(_cs.QFDeviceCaps))
    st = lib.qf_device_query_caps(int(device_id), ctypes.byref(caps))
    if st != _cs.QF_OK:
        raise RuntimeError(f"qf_device_query_caps failed st={st}: {_cb.last_err(lib)}")
    return caps


def _format_unsupported_guidance(detail):
    """Emit UI guidance and return formatted text when QF_ERR_UNSUPPORTED carries actionable guidance."""
    text = str(detail or "")
    has_guidance = "K_SM120_USE_NVFP4" in text
    if not has_guidance:
        parse_fn = getattr(_au._qf_api_key, "parse_auth_guidance", None)
        if callable(parse_fn) and parse_fn(text) is not None:
            has_guidance = True
    if not has_guidance:
        return None
    return _au._format_license_auth_error(
        text,
        f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}",
        emit_event=True,
    )


def create_transformer(lib, *, create_params=None, **create_kwargs):
    """Create a pure transformer handle via qf_xfm_create."""
    _cs._drain_deferred_raw_c_destroys()
    if create_params is not None and create_kwargs:
        raise ValueError("use retained create_params or create keywords, not both")
    p = make_create_params(**create_kwargs) if create_params is None else create_params
    if not isinstance(p, _cs.QFXfmCreateParams):
        raise TypeError("creation requires QFXfmCreateParams")
    p = _sanitize_create_params_for_engine_version(lib, p)
    ov_key, ov_url, ov_cache = _au._extract_auth_overrides_from_config(p.config_json)
    _au._sync_native_auth_config(
        lib,
        api_key_override=ov_key,
        server_url=ov_url,
        cache_dir=ov_cache,
        device_id=max(0, int(getattr(p, "device_id", 0) or 0)),
    )
    _cb._sync_host_reserved_vram_env()
    handle = ctypes.c_void_p()
    with _LoadProgressSink():
        st = lib.qf_xfm_create(ctypes.byref(p), ctypes.byref(handle))
    if st != _cs.QF_OK or not handle:
        detail = _cb.last_err(lib)
        if st == _cs.QF_ERR_AUTH:
            raise _au._AuthRuntimeError(
                _au._format_license_auth_error(detail, f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
            )
        if st == _cs.QF_ERR_UNSUPPORTED:
            guided = _format_unsupported_guidance(detail)
            if guided is not None:
                raise RuntimeError(guided)
            if "ID46_NC_ONLY" in detail or "ideogram46" in detail.lower():
                raise RuntimeError(
                    f"QuantFunc Ideogram 4.6 dev is strictly Official BYO non-commercial only "
                    f"(paid/sealed packaging rejected): {detail}"
                )
            raise RuntimeError(
                f"QuantFunc PC Engine unsupported configuration or GPU (consumer SM 7.5/8.6/8.9/12.0 required): {detail}")
        raise RuntimeError(f"QuantFunc engine failed to load transformer (status {st}): {detail}")
    _maybe_log_free_wm_notice_from_cfg(
        lib,
        device_id=max(0, int(getattr(p, "device_id", 0) or 0)),
        config_json=getattr(p, "config_json", None),
    )
    return handle


def _maybe_log_free_wm_notice_from_cfg(lib, *, device_id=0, config_json=None):
    """Best-effort one-time Perpetual Free (Watermarked) notice after successful native create."""
    lic_path = None
    try:
        cfg_doc = None
        if isinstance(config_json, dict):
            cfg_doc = config_json
        elif config_json:
            cfg_txt = (
                bytes(config_json).decode("utf-8", "replace")
                if isinstance(config_json, (bytes, bytearray))
                else str(config_json)
            )
            cfg_doc = json.loads(cfg_txt)
        if isinstance(cfg_doc, dict) and isinstance(cfg_doc.get("license_path"), str):
            lic_path = cfg_doc["license_path"].strip() or None
    except Exception:  # noqa: BLE001
        lic_path = None
    try:
        _au.maybe_log_free_wm_notice(lib, device_id=max(0, int(device_id or 0)), license_path=lic_path)
    except Exception:  # noqa: BLE001
        pass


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


def live_xfm_handles():
    """Return a thread-safe snapshot list of live QFEngineHandle instances."""
    _cs._drain_deferred_raw_c_destroys()
    with _LIVE_XFM_HANDLES_LOCK:
        return list(_LIVE_XFM_HANDLES)


def live_xfm_handles_readonly():
    """Return a read-only snapshot list of live QFEngineHandle instances without draining deferred destroys."""
    with _LIVE_XFM_HANDLES_LOCK:
        return list(_LIVE_XFM_HANDLES)


def _flush_exit_destroy_scope(exit_fn, flush_fn):
    if not callable(exit_fn):
        return
    pending = exit_fn()
    if pending and callable(flush_fn):
        try:
            flush_fn(pending)
        except BaseException:
            _cs._restore_pending_discards(pending)
            raise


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
        self._idle_cond = threading.Condition(self._destroy_lock)
        self._destroying = False
        self._session_ending = False
        self._active_native_calls = 0
        self._active_native_tids = {}
        self._retire_when_idle = False
        self._explicit_destroy_waiting = 0
        self._sys = sys
        if self.xfm is not None:
            with _LIVE_XFM_HANDLES_LOCK:
                _LIVE_XFM_HANDLES.add(self)

    def _begin_native_call(self, *, allow_none=False, missing_msg="QuantFunc: no live transformer"):
        lock = getattr(self, "_destroy_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            xfm = getattr(self, "xfm", None)
            if xfm is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                if allow_none:
                    return None
                raise RuntimeError(missing_msg)
            self._active_native_calls = getattr(self, "_active_native_calls", 0) + 1
            tids = getattr(self, "_active_native_tids", None)
            if isinstance(tids, dict):
                tid = threading.get_ident()
                tids[tid] = tids.get(tid, 0) + 1
            return xfm
        finally:
            if lock is not None:
                lock.release()

    def _end_native_call(self):
        enqueued = False
        lock = getattr(self, "_destroy_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            cur = getattr(self, "_active_native_calls", 0)
            if cur > 0:
                cur -= 1
                self._active_native_calls = cur
            tids = getattr(self, "_active_native_tids", None)
            if isinstance(tids, dict):
                tid = threading.get_ident()
                tc = tids.get(tid, 0)
                if tc <= 1:
                    tids.pop(tid, None)
                else:
                    tids[tid] = tc - 1
            if cur == 0:
                cond = getattr(self, "_idle_cond", None)
                if cond is not None:
                    cond.notify_all()
                if (
                    getattr(self, "_retire_when_idle", False)
                    and not getattr(self, "_destroying", False)
                    and getattr(self, "_explicit_destroy_waiting", 0) <= 0
                    and not getattr(self, "_reference_audio_pending", False)
                ):
                    self._enqueue_raw_c_retirement_locked()
                    enqueued = True
        finally:
            if lock is not None:
                lock.release()
        if enqueued:
            _cs._drain_deferred_raw_c_destroys()
        elif (
            getattr(self, "_retire_when_idle", False)
            and not getattr(self, "_destroying", False)
            and getattr(self, "_explicit_destroy_waiting", 0) <= 0
        ):
            self.destroy_nonblocking()

    def _wait_other_native_calls_locked(self):
        cond = getattr(self, "_idle_cond", None)
        tids = getattr(self, "_active_native_tids", None)
        tid = threading.get_ident()
        while getattr(self, "_active_native_calls", 0) > 0:
            own = tids.get(tid, 0) if isinstance(tids, dict) else 0
            if getattr(self, "_active_native_calls", 0) <= own:
                break
            if cond is None:
                break
            self._explicit_destroy_waiting = getattr(self, "_explicit_destroy_waiting", 0) + 1
            try:
                cond.wait(timeout=0.05)
            finally:
                self._explicit_destroy_waiting = max(0, getattr(self, "_explicit_destroy_waiting", 1) - 1)

    def _enqueue_raw_c_retirement_locked(self):
        """Detach raw pointers under _destroy_lock and enqueue ordered deferred C destroys."""
        if getattr(self, "_destroying", False):
            return
        if getattr(self, "_active_native_calls", 0) > 0:
            return
        if getattr(self, "_reference_audio_pending", False):
            return
        sess = getattr(self, "current_session", None)
        xfm = getattr(self, "xfm", None)
        if sess is None and xfm is None:
            return
        self._destroying = True
        try:
            self.current_session = None
            self.xfm = None
            self._reference_audio_owner = None
            lib = getattr(self, "lib", None)
            if sess is not None:
                _cs._enqueue_deferred_raw_c_destroy(lib, "qf_xfm_session_end", sess)
            if xfm is not None:
                _cs._enqueue_deferred_raw_c_destroy(lib, "qf_xfm_destroy", xfm)
        finally:
            self._destroying = False

    def destroy_nonblocking(self):
        """CWE-416-safe non-blocking retirement for GC/__del__ (Dekker store-before-trylock)."""
        if getattr(self, "_destroying", False) or getattr(self, "_reference_audio_pending", False):
            return
        if getattr(self, "xfm", None) is None and getattr(self, "current_session", None) is None:
            return
        # Dekker ordering: publish retirement intent BEFORE non-blocking trylock.
        self._retire_when_idle = True
        lock = getattr(self, "_destroy_lock", None)
        acquired = False
        if lock is not None:
            acquired = lock.acquire(blocking=False)
            if not acquired:
                return
        try:
            if (
                getattr(self, "_destroying", False)
                or getattr(self, "_active_native_calls", 0) > 0
                or getattr(self, "_reference_audio_pending", False)
            ):
                return
            self._enqueue_raw_c_retirement_locked()
        finally:
            if acquired and lock is not None:
                lock.release()

    def set_api_key(self, api_key):
        """Hot-switch API key in place via qf_auth_set_api_key (no rebuild)."""
        xfm = self._begin_native_call(missing_msg="QuantFunc set_api_key: no live transformer")
        try:
            st = self.lib.qf_auth_set_api_key(xfm, api_key.encode("utf-8"))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            detail = _cb.last_err(self.lib)
            if st == _cs.QF_ERR_AUTH:
                raise _au._AuthRuntimeError(
                    _au._format_license_auth_error(detail, f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
                )
            raise RuntimeError(f"QuantFunc could not switch the API key (status {st}): {detail}")

    def set_loras(self, loras):
        """Hot-swap active LoRA stack in place via qf_xfm_set_loras (JSON array, [] clears)."""
        xfm = self._begin_native_call(missing_msg="QuantFunc set_loras: no live transformer")
        try:
            eng_ver = _vp.engine_version_tuple(self.lib)
            payload = []
            for e in (loras or ()):
                item = {"path": e["path"], "scale": float(e["scale"])}
                scope = e.get("scope")
                if scope is not None:
                    if not isinstance(scope, str) or scope not in _cs._VALID_LORA_SCOPES:
                        raise ValueError(
                            f"QuantFunc set_loras: invalid LoRA scope {scope!r} "
                            f"(expected one of {sorted(_cs._VALID_LORA_SCOPES)})"
                        )
                    if scope == "ref_audio_only":
                        _vp.assert_engine_supports_audio_cond_select(self.lib, f"LoRA scope={scope!r}")
                        item["scope"] = scope
                    elif eng_ver is None or eng_ver < _cs._MIN_ENGINE_VERSION_COND_SELECT:
                        if scope not in ("auto", "all"):
                            _vp.assert_engine_supports_cond_select(self.lib, f"LoRA scope={scope!r}")
                    else:
                        item["scope"] = scope
                payload.append(item)
            st = self.lib.qf_xfm_set_loras(xfm, json.dumps(payload).encode("utf-8"))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            raise RuntimeError(f"QuantFunc qf_xfm_set_loras failed (status {st}): {_cb.last_err(self.lib)}")

    def unload_vram(self, bytes_requested=_cs.QF_UINT64_MAX):
        """Release up to bytes_requested of engine VRAM via qf_xfm_unload_vram."""
        req = operator.index(bytes_requested)
        if not 0 <= req <= _cs.QF_UINT64_MAX:
            raise ValueError("unload_vram bytes_requested must fit uint64")
        begin_fn = getattr(self, "_begin_native_call", None)
        end_fn = getattr(self, "_end_native_call", None)
        if callable(begin_fn):
            xfm = begin_fn(allow_none=True)
        else:
            xfm = getattr(self, "xfm", None)
        if xfm is None:
            return 0
        try:
            freed = ctypes.c_uint64(0)
            st = self.lib.qf_xfm_unload_vram(xfm, req, ctypes.byref(freed))
        finally:
            if callable(end_fn):
                end_fn()
        if st != _cs.QF_OK:
            msg = f"qf_xfm_unload_vram failed (status {st}): {_cb.last_err(self.lib)}"
            mk_err = getattr(_cb, "make_status_runtime_error", None)
            if callable(mk_err):
                raise mk_err(msg, st)
            exc = RuntimeError(msg)
            exc.qf_status = int(st)
            raise exc
        return int(freed.value)

    def retain_reference_audio(self, owner):
        lock = getattr(_cs, "_PENDING_OWNERS_LOCK", None)
        if lock is not None:
            lock.acquire()
        try:
            if getattr(self, "_reference_audio_pending", False):
                raise RuntimeError("qf_native LTX-AV: prior reference begin has no proven copy completion")
            self._reference_audio_owner = owner
            self._reference_audio_pending = owner is not None
            if owner is not None:
                _cs._REFERENCE_AUDIO_PENDING_OWNERS.add(self)
        finally:
            if lock is not None:
                lock.release()

    def reference_audio_pending(self):
        return bool(getattr(self, "_reference_audio_pending", False))

    def reference_audio_copy_completed(self):
        self._reference_audio_pending = False
        defer_fn = getattr(_cs, "_discard_or_defer_pending_owner", None)
        if callable(defer_fn):
            defer_fn(self)
        else:
            _cs._REFERENCE_AUDIO_PENDING_OWNERS.discard(self)

    def unload_sync(self):
        """Explicit between-call synchronization fence via qf_xfm_unload_vram(0)."""
        begin_fn = getattr(self, "_begin_native_call", None)
        end_fn = getattr(self, "_end_native_call", None)
        if callable(begin_fn):
            xfm = begin_fn(missing_msg="qf_native: synchronous release needs a live transformer")
        else:
            xfm = getattr(self, "xfm", None)
            if xfm is None:
                raise RuntimeError("qf_native: synchronous release needs a live transformer")
        try:
            freed = ctypes.c_uint64(0)
            st = self.lib.qf_xfm_unload_vram(xfm, 0, ctypes.byref(freed))
            if st != _cs.QF_OK:
                msg = f"qf_xfm_unload_vram failed (status {st}): {_cb.last_err(self.lib)}"
                mk_err = getattr(_cb, "make_status_runtime_error", None)
                if callable(mk_err):
                    raise mk_err(msg, st)
                exc = RuntimeError(msg)
                exc.qf_status = int(st)
                raise exc
        finally:
            if callable(end_fn):
                end_fn()
        self.reference_audio_copy_completed()
        self._reference_audio_owner = None
        return _cs.QF_OK

    def _end_session_if_open_unlocked(self):
        """Close the open session if any while caller already holds _destroy_lock (or serialized)."""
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
                if st != _cs.QF_OK:
                    ok = False
                    try:
                        _cb.say(f"[qf_native] WARNING qf_xfm_session_end returned status={st}: "
                            f"{_cb.last_err(lib)}", flush=True)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception as exc:  # noqa: BLE001
            ok = False
            try:
                _cb.say(f"[qf_native] WARNING qf_xfm_session_end raised: {exc!r}", flush=True)
            except Exception:  # noqa: BLE001
                pass
        if ok:
            self.current_session = None
            self._reference_audio_owner = None
            self.reference_audio_copy_completed()
        return (True, ok)

    def end_session_if_open(self):
        """Close the open session if any. Retains current_session on refused/raising end."""
        lock = getattr(self, "_destroy_lock", None)
        cond = getattr(self, "_idle_cond", None)
        if lock is not None:
            lock.acquire()
        try:
            if getattr(self, "_destroying", False):
                return self._end_session_if_open_unlocked()
            while getattr(self, "_session_ending", False):
                if cond is not None and lock is not None:
                    cond.wait(timeout=0.05)
                else:
                    return (False, True)
            sess = getattr(self, "current_session", None)
            if sess is None:
                return (False, True)
            self._session_ending = True
            self._active_native_calls = getattr(self, "_active_native_calls", 0) + 1
            tids = getattr(self, "_active_native_tids", None)
            if isinstance(tids, dict):
                tid = threading.get_ident()
                tids[tid] = tids.get(tid, 0) + 1
            lib = getattr(self, "lib", None)
        finally:
            if lock is not None:
                lock.release()
        ok = True
        cleared_ref_audio = False
        try:
            try:
                end_fn = getattr(lib, "qf_xfm_session_end", None)
                if not callable(end_fn):
                    ok = False
                else:
                    st = end_fn(sess)
                    if st != _cs.QF_OK:
                        ok = False
                        try:
                            _cb.say(f"[qf_native] WARNING qf_xfm_session_end returned status={st}: "
                                f"{_cb.last_err(lib)}", flush=True)
                        except Exception:  # noqa: BLE001
                            pass
            except Exception as exc:  # noqa: BLE001
                ok = False
                try:
                    _cb.say(f"[qf_native] WARNING qf_xfm_session_end raised: {exc!r}", flush=True)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                if lock is not None:
                    lock.acquire()
                try:
                    self._session_ending = False
                    if ok and getattr(self, "current_session", None) is sess:
                        self.current_session = None
                        self._reference_audio_owner = None
                        cleared_ref_audio = True
                    if cond is not None and lock is not None:
                        cond.notify_all()
                finally:
                    if lock is not None:
                        lock.release()
            if cleared_ref_audio:
                self.reference_audio_copy_completed()
        finally:
            end_call_fn = getattr(self, "_end_native_call", None)
            if callable(end_call_fn):
                end_call_fn()
            else:
                cur = getattr(self, "_active_native_calls", 0)
                if cur > 0:
                    self._active_native_calls = cur - 1
        return (True, ok)

    def resident_vram_bytes(self):
        """Query engine resident VRAM bytes via qf_xfm_resident_vram_bytes."""
        xfm = self._begin_native_call(allow_none=True)
        if xfm is None:
            return 0
        try:
            out = ctypes.c_uint64(0)
            st = self.lib.qf_xfm_resident_vram_bytes(xfm, ctypes.byref(out))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            raise RuntimeError(f"QuantFunc residency query failed: {_cb.last_err(self.lib)}")
        return int(out.value)

    def vram_need_bytes(self, latent_shape):
        """Query additional VRAM needed for latent_shape via qf_xfm_vram_need_bytes."""
        dims = [int(d) for d in latent_shape]
        if not dims or any(d <= 0 for d in dims):
            return 0
        arr = (ctypes.c_int64 * len(dims))(*dims)
        xfm = self._begin_native_call(allow_none=True)
        if xfm is None:
            return 0
        try:
            out = ctypes.c_uint64(0)
            st = self.lib.qf_xfm_vram_need_bytes(xfm, arr, len(dims), ctypes.byref(out))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            raise RuntimeError(f"QuantFunc demand query failed: {_cb.last_err(self.lib)}")
        return int(out.value)

    def _destroy_native_unlocked(self):
        """Best-effort session close and native handle teardown (caller holds _destroy_lock if present)."""
        try:
            self._end_session_if_open_unlocked()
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
        enter_fn = getattr(_cs, "_enter_destroy_scope", None)
        exit_fn = getattr(_cs, "_exit_destroy_scope", None)
        flush_fn = getattr(_cs, "_flush_pending_discards", None)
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
                self._retire_when_idle = True
                wait_fn = getattr(self, "_wait_other_native_calls_locked", None)
                if callable(wait_fn):
                    wait_fn()
                if getattr(self, "_active_native_calls", 0) > 0:
                    return
                self._destroying = True
                try:
                    end_unlocked_fn = getattr(self, "_end_session_if_open_unlocked", None)
                    was_open, ok = end_unlocked_fn() if callable(end_unlocked_fn) else self.end_session_if_open()
                    if was_open and not ok:
                        self._retire_when_idle = False
                        raise RuntimeError(
                            "qf_native: qf_xfm_session_end failed; retaining transformer handle "
                            "to avoid dangling session"
                        )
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
                live_lock = globals().get("_LIVE_XFM_HANDLES_LOCK")
                live_set = globals().get("_LIVE_XFM_HANDLES")
                if live_lock is not None and live_set is not None:
                    with live_lock:
                        live_set.discard(self)
            drain_fn = getattr(_cs, "_drain_deferred_raw_c_destroys", None)
            if callable(drain_fn):
                drain_fn()
        finally:
            if callable(exit_fn):
                pending = exit_fn()
                if pending and callable(flush_fn):
                    try:
                        flush_fn(pending)
                    except BaseException:
                        restore_fn = getattr(_cs, "_restore_pending_discards", None)
                        if callable(restore_fn):
                            restore_fn(pending)
                        raise

    def _retire_on_oom(self):
        """Retire native state on Host RAM OOM only while idle and with no pending reference audio."""
        enter_fn = getattr(_cs, "_enter_destroy_scope", None)
        exit_fn = getattr(_cs, "_exit_destroy_scope", None)
        flush_fn = getattr(_cs, "_flush_pending_discards", None)
        if callable(enter_fn):
            enter_fn()
        retired = False
        try:
            lock = getattr(self, "_destroy_lock", None)
            if lock is not None:
                lock.acquire()
            try:
                if getattr(self, "_destroying", False):
                    return False
                if getattr(self, "_active_native_calls", 0) > 0:
                    return False
                if getattr(self, "current_session", None) is not None:
                    return False
                try:
                    if self.reference_audio_pending():
                        return False
                except Exception:  # noqa: BLE001
                    return False
                self._destroying = True
                try:
                    self._destroy_native_unlocked()
                    retired = True
                finally:
                    self._destroying = False
            finally:
                if lock is not None:
                    lock.release()
            if retired and getattr(self, "xfm", None) is None:
                with _LIVE_XFM_HANDLES_LOCK:
                    _LIVE_XFM_HANDLES.discard(self)
            return retired
        finally:
            _flush_exit_destroy_scope(exit_fn, flush_fn)

    def _destroy_for_shutdown(self):
        """Force-retire native state at process exit while pinning pending reference-audio owner across sync."""
        enter_fn = getattr(_cs, "_enter_destroy_scope", None)
        exit_fn = getattr(_cs, "_exit_destroy_scope", None)
        flush_fn = getattr(_cs, "_flush_pending_discards", None)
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
                self._retire_when_idle = True
                self._wait_other_native_calls_locked()
                self._destroying = True
                try:
                    if self.reference_audio_pending():
                        owner_keep = getattr(self, "_reference_audio_owner", None)
                        try:
                            xfm_s = getattr(self, "xfm", None)
                            if xfm_s is not None:
                                freed_s = ctypes.c_uint64(0)
                                st_s = self.lib.qf_xfm_unload_vram(xfm_s, 0, ctypes.byref(freed_s))
                                if st_s == _cs.QF_OK:
                                    self.reference_audio_copy_completed()
                                    self._reference_audio_owner = None
                        except Exception:  # noqa: BLE001
                            pass
                        if self.reference_audio_pending():
                            try:
                                self._end_session_if_open_unlocked()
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
            _flush_exit_destroy_scope(exit_fn, flush_fn)

    def __del__(self):
        try:
            if _is_interpreter_finalizing(self, globals()):
                return
            self.destroy_nonblocking()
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
    if not 0 <= req <= _cs.QF_UINT64_MAX:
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


def live_vae_handles():
    """Return a thread-safe snapshot list of live QFVaeEngineHandle / QFAudioVaeEngineHandle instances."""
    _cs._drain_deferred_raw_c_destroys()
    with _LIVE_VAE_HANDLES_LOCK:
        return list(_LIVE_VAE_HANDLES)


def live_vae_handles_readonly():
    """Return a read-only snapshot list of live VAE/AudioVAE/Upscaler handles without draining deferred destroys."""
    with _LIVE_VAE_HANDLES_LOCK:
        return list(_LIVE_VAE_HANDLES)


def register_vae_shutdown_hook(fn):
    """Register an idempotent pre-finalization hook invoked before orphan VAE handle teardown."""
    if not callable(fn):
        return
    with _LIVE_VAE_HANDLES_LOCK:
        if fn not in _VAE_SHUTDOWN_HOOKS:
            _VAE_SHUTDOWN_HOOKS.append(fn)


def _rewrite_config_api_key(config_json, api_key_override):
    """Extract auth overrides and overwrite/strip stale config_json api_key when api_key_override is given."""
    cfg_key, cfg_url, cfg_cache = _au._extract_auth_overrides_from_config(config_json)
    if api_key_override is None:
        return config_json, cfg_key, cfg_url, cfg_cache
    if not isinstance(api_key_override, str):
        raise ValueError(f"api_key_override must be a string or None, got {type(api_key_override).__name__}")
    raw_ov = api_key_override.strip()
    if not raw_ov:
        ov_str = ""
    else:
        resolved = _au._resolve_api_key_override(raw_ov)
        if not resolved:
            raise ValueError("api_key_override could not be resolved to an API key")
        ov_str = resolved.strip()
    eff_cfg = config_json
    if config_json is not None:
        if isinstance(config_json, dict):
            doc = dict(config_json)
            if "api_key" in doc:
                if ov_str:
                    doc["api_key"] = ov_str
                else:
                    doc.pop("api_key", None)
            eff_cfg = doc
        elif isinstance(config_json, (str, bytes, bytearray)):
            try:
                raw_s = bytes(config_json).decode("utf-8") if isinstance(config_json, (bytes, bytearray)) else config_json
                parsed = json.loads(raw_s)
                if isinstance(parsed, dict) and "api_key" in parsed:
                    if ov_str:
                        parsed["api_key"] = ov_str
                    else:
                        parsed.pop("api_key", None)
                    eff_cfg = json.dumps(parsed, allow_nan=False)
            except (ValueError, UnicodeDecodeError):
                eff_cfg = config_json
    return eff_cfg, (ov_str or None), cfg_url, cfg_cache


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
    p = _cs._QFVaeCreateParams(struct_size=ctypes.sizeof(_cs._QFVaeCreateParams), device_id=device_id)
    p._keep = [_cs._enc(weights_path)]
    p.weights_path = p._keep[0]
    if config_json is not None:
        cj = json.dumps(config_json, allow_nan=False) if isinstance(config_json, dict) else config_json
        p._keep.append(_cs._enc(cj))
        p.config_json = p._keep[-1]
    return p


def estimate_vae_vram(lib, create_params, *, api_key_override=None, server_url=None, cache_dir=None, _sync_auth=True):
    """Header-only VAE VRAM estimate via qf_vae_estimate_vram (no GPU allocation)."""
    if not _dl.has_native_vae_api(lib):
        return _cs.ColdNeed(None, None)
    fn = getattr(lib, "qf_vae_estimate_vram", None)
    if fn is None or not callable(fn):
        return _cs.ColdNeed(None, None)
    if _sync_auth:
        cfg_key, cfg_url, cfg_cache = _au._extract_auth_overrides_from_config(getattr(create_params, "config_json", None))
        _au._sync_native_auth_config(
            lib,
            api_key_override=api_key_override if api_key_override is not None else cfg_key,
            server_url=server_url if server_url is not None else cfg_url,
            cache_dir=cache_dir if cache_dir is not None else cfg_cache,
            device_id=max(0, int(getattr(create_params, "device_id", 0) or 0)),
        )
    est = _cs.QFVramEstimate(struct_size=ctypes.sizeof(_cs.QFVramEstimate))
    st = fn(ctypes.byref(create_params), ctypes.byref(est))
    if st == _cs.QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
        return _cs.ColdNeed(
            int(est.resident_weight_bytes),
            None,
            int(est.min_offload_bytes),
            int(est.working_set_floor_bytes),
            int(est.recommended_offload_mode),
        )
    if st == _cs.QF_ERR_AUTH:
        raise _au._AuthRuntimeError(
            _au._format_license_auth_error(_cb.last_err(lib), f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
        )
    return _cs.ColdNeed(None, f"status {st}: {_cb.last_err(lib)}")


class QFVaeEngineHandle:
    """Owns the loaded library and live qf_vae_t handle for native Video VAE execution."""

    _native_destroy_fn_name = "qf_vae_destroy"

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
        _cs._drain_deferred_raw_c_destroys()
        if not _dl.has_native_vae_api(lib):
            raise QFVaeUnsupportedError(
                "QuantFunc engine library does not provide native VAE C-API symbols"
            )
        eff_cfg, eff_key, ov_url, ov_cache = _rewrite_config_api_key(config_json, api_key_override)
        p = make_vae_create_params(weights_path=weights_path, device_id=device_id, config_json=eff_cfg)
        _au._sync_native_auth_config(
            lib,
            api_key_override=eff_key,
            server_url=ov_url,
            cache_dir=ov_cache,
            device_id=max(0, int(device_id)),
        )
        cold = cold_estimate if (cold_estimate is not None and getattr(cold_estimate, "bytes", None) is not None) else None
        if cold is None:
            try:
                cold = estimate_vae_vram(lib, p, _sync_auth=False)
            except _au._AuthRuntimeError:
                raise
            except Exception:  # noqa: BLE001
                cold = None
        handle = ctypes.c_void_p()
        with _LoadProgressSink():
            st = lib.qf_vae_create(ctypes.byref(p), ctypes.byref(handle))
        if st == _cs.QF_ERR_AUTH:
            raise _au._AuthRuntimeError(
                _au._format_license_auth_error(_cb.last_err(lib), f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
            )
        if st == _cs.QF_ERR_UNSUPPORTED:
            detail = _cb.last_err(lib)
            guided = _format_unsupported_guidance(detail)
            if guided is not None:
                raise QFVaeUnsupportedError(guided)
            raise QFVaeUnsupportedError(
                f"QuantFunc PC Engine native VAE unsupported for this configuration or checkpoint: {detail}"
            )
        if st != _cs.QF_OK or not handle:
            raise RuntimeError(
                f"QuantFunc PC Engine failed to create native VAE (status {st}): {_cb.last_err(lib)}"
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
        _maybe_log_free_wm_notice_from_cfg(lib, device_id=device_id, config_json=config_json)
        return inst

    def __init__(self, lib, vae, *, capacity_bytes=0, cold_estimate=None, device_id=0):
        self.lib = lib
        self.vae = vae
        self.capacity_bytes = int(capacity_bytes)
        self.cold_estimate = cold_estimate
        self.device_id = int(device_id)
        self._destroy_lock = threading.RLock()
        self._idle_cond = threading.Condition(self._destroy_lock)
        self._destroying = False
        self._session_ending = False
        self._active_native_calls = 0
        self._active_native_tids = {}
        self._retire_when_idle = False
        self._explicit_destroy_waiting = 0
        self._sys = sys
        with _LIVE_VAE_HANDLES_LOCK:
            _LIVE_VAE_HANDLES.add(self)

    def _begin_native_call(self, *, allow_none=False, missing_msg="qf_native VAE: no live qf_vae_t handle"):
        lock = getattr(self, "_destroy_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            vae = getattr(self, "vae", None)
            if vae is None or getattr(self, "_destroying", False) or getattr(self, "_retire_when_idle", False):
                if allow_none:
                    return None
                raise RuntimeError(missing_msg)
            self._active_native_calls = getattr(self, "_active_native_calls", 0) + 1
            tids = getattr(self, "_active_native_tids", None)
            if isinstance(tids, dict):
                tid = threading.get_ident()
                tids[tid] = tids.get(tid, 0) + 1
            return vae
        finally:
            if lock is not None:
                lock.release()

    def _end_native_call(self):
        enqueued = False
        lock = getattr(self, "_destroy_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            cur = getattr(self, "_active_native_calls", 0)
            if cur > 0:
                cur -= 1
                self._active_native_calls = cur
            tids = getattr(self, "_active_native_tids", None)
            if isinstance(tids, dict):
                tid = threading.get_ident()
                tc = tids.get(tid, 0)
                if tc <= 1:
                    tids.pop(tid, None)
                else:
                    tids[tid] = tc - 1
            if cur == 0:
                cond = getattr(self, "_idle_cond", None)
                if cond is not None:
                    cond.notify_all()
                if (
                    getattr(self, "_retire_when_idle", False)
                    and not getattr(self, "_destroying", False)
                    and getattr(self, "_explicit_destroy_waiting", 0) <= 0
                ):
                    self._enqueue_raw_c_retirement_locked()
                    enqueued = True
        finally:
            if lock is not None:
                lock.release()
        if enqueued:
            _cs._drain_deferred_raw_c_destroys()
        elif (
            getattr(self, "_retire_when_idle", False)
            and not getattr(self, "_destroying", False)
            and getattr(self, "_explicit_destroy_waiting", 0) <= 0
        ):
            self.destroy_nonblocking()

    def _wait_other_native_calls_locked(self):
        cond = getattr(self, "_idle_cond", None)
        tids = getattr(self, "_active_native_tids", None)
        tid = threading.get_ident()
        while getattr(self, "_active_native_calls", 0) > 0:
            own = tids.get(tid, 0) if isinstance(tids, dict) else 0
            if getattr(self, "_active_native_calls", 0) <= own:
                break
            if cond is None:
                break
            self._explicit_destroy_waiting = getattr(self, "_explicit_destroy_waiting", 0) + 1
            try:
                cond.wait(timeout=0.05)
            finally:
                self._explicit_destroy_waiting = max(0, getattr(self, "_explicit_destroy_waiting", 1) - 1)

    def _enqueue_raw_c_retirement_locked(self):
        if getattr(self, "_destroying", False) or getattr(self, "_active_native_calls", 0) > 0:
            return
        vae = getattr(self, "vae", None)
        if vae is None:
            return
        self._destroying = True
        try:
            self.vae = None
            fn_name = getattr(self, "_native_destroy_fn_name", "qf_vae_destroy")
            _cs._enqueue_deferred_raw_c_destroy(getattr(self, "lib", None), fn_name, vae)
        finally:
            self._destroying = False

    def destroy_nonblocking(self):
        """CWE-416-safe non-blocking retirement for GC/__del__ (Dekker store-before-trylock)."""
        if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
            return
        self._retire_when_idle = True
        lock = getattr(self, "_destroy_lock", None)
        acquired = False
        if lock is not None:
            acquired = lock.acquire(blocking=False)
            if not acquired:
                return
        try:
            if getattr(self, "_destroying", False) or getattr(self, "_active_native_calls", 0) > 0:
                return
            self._enqueue_raw_c_retirement_locked()
        finally:
            if acquired and lock is not None:
                lock.release()

    def cold_vram_need_bytes(self):
        return self.cold_estimate if self.cold_estimate is not None else _cs.ColdNeed(None, None)

    def resident_vram_bytes(self):
        vae = self._begin_native_call(allow_none=True)
        if vae is None:
            return 0
        try:
            out = ctypes.c_uint64(0)
            st = self.lib.qf_vae_resident_vram_bytes(vae, ctypes.byref(out))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            raise RuntimeError(f"QuantFunc VAE residency query failed: {_cb.last_err(self.lib)}")
        return int(out.value)

    def unload_vram(self, bytes_requested=_cs.QF_UINT64_MAX):
        req = _validate_uint64_bytes(bytes_requested)
        vae = self._begin_native_call(allow_none=True)
        if vae is None:
            return 0
        try:
            freed = ctypes.c_uint64(0)
            st = self.lib.qf_vae_unload_vram(vae, req, ctypes.byref(freed))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            raise _cb.make_status_runtime_error(f"qf_vae_unload_vram failed (status {st}): {_cb.last_err(self.lib)}", st)
        return int(freed.value)

    def query_output_shape(self, params):
        vae = self._begin_native_call()
        try:
            out_dims = (ctypes.c_int32 * 5)()
            out_bytes = ctypes.c_uint64(0)
            st = self.lib.qf_vae_query_output_shape(
                vae, ctypes.byref(params), out_dims, ctypes.byref(out_bytes)
            )
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            _raise_vae_error(self.lib, "qf_vae_query_output_shape", st)
        return tuple(int(d) for d in out_dims), int(out_bytes.value)

    def decode(self, params):
        vae = self._begin_native_call()
        try:
            st = self.lib.qf_vae_decode(vae, ctypes.byref(params))
        finally:
            self._end_native_call()
        if st == _cs.QF_OK:
            return
        _raise_vae_error(self.lib, "qf_vae_decode", st, oom_prefix="QuantFunc native VAE")

    def decode_batch(self, params):
        vae = self._begin_native_call()
        try:
            fn = getattr(self.lib, "qf_vae_decode_batch", None)
            if not callable(fn):
                raise QFVaeUnsupportedError("Loaded QuantFunc engine library lacks qf_vae_decode_batch")
            st = fn(vae, ctypes.byref(params))
        finally:
            self._end_native_call()
        if st == _cs.QF_OK:
            return
        _raise_vae_error(self.lib, "qf_vae_decode_batch", st, oom_prefix="QuantFunc native VAE batch decode")

    def has_encoder(self):
        if not _dl.has_native_vae_encode_api(self.lib):
            return False
        vae = self._begin_native_call(allow_none=True)
        if vae is None:
            return False
        try:
            out = ctypes.c_int32(0)
            st = self.lib.qf_vae_has_encoder(vae, ctypes.byref(out))
        finally:
            self._end_native_call()
        if st == _cs.QF_ERR_AUTH:
            _raise_vae_error(self.lib, "qf_vae_has_encoder", st)
        if st != _cs.QF_OK:
            raise RuntimeError(f"qf_vae_has_encoder failed (status {st}): {_cb.last_err(self.lib)}")
        return bool(out.value)

    def query_encode_output_shape(self, params):
        vae = self._begin_native_call()
        try:
            if not _dl.has_native_vae_encode_api(self.lib):
                raise QFVaeUnsupportedError(
                    "Loaded QuantFunc engine library does not expose qf_vae_encode* C-API symbols"
                )
            out_dims = (ctypes.c_int32 * 5)()
            out_bytes = ctypes.c_uint64(0)
            st = self.lib.qf_vae_query_encode_output_shape(
                vae, ctypes.byref(params), out_dims, ctypes.byref(out_bytes)
            )
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            _raise_vae_error(self.lib, "qf_vae_query_encode_output_shape", st)
        return tuple(int(d) for d in out_dims), int(out_bytes.value)

    def encode(self, params):
        vae = self._begin_native_call()
        try:
            if not _dl.has_native_vae_encode_api(self.lib):
                raise QFVaeUnsupportedError(
                    "Loaded QuantFunc engine library does not expose qf_vae_encode* C-API symbols"
                )
            st = self.lib.qf_vae_encode(vae, ctypes.byref(params))
        finally:
            self._end_native_call()
        if st == _cs.QF_OK:
            return
        _raise_vae_error(self.lib, "qf_vae_encode", st, oom_prefix="QuantFunc native VAE encode")

    def _destroy_native_unlocked(self):
        vae = getattr(self, "vae", None)
        self.vae = None
        if vae is not None:
            fn_name = getattr(self, "_native_destroy_fn_name", "qf_vae_destroy")
            destroy_fn = getattr(getattr(self, "lib", None), fn_name, None)
            if callable(destroy_fn):
                try:
                    destroy_fn(vae)
                except Exception:  # noqa: BLE001
                    pass

    def _destroy_impl(self, *, fail_if_busy=False):
        lock = getattr(self, "_destroy_lock", None)
        if lock is not None:
            lock.acquire()
        destroyed = False
        try:
            if getattr(self, "_destroying", False) or getattr(self, "vae", None) is None:
                return False
            if fail_if_busy and getattr(self, "_active_native_calls", 0) > 0:
                return False
            self._retire_when_idle = True
            self._wait_other_native_calls_locked()
            if getattr(self, "_active_native_calls", 0) > 0 or getattr(self, "vae", None) is None:
                return False
            self._destroying = True
            try:
                self._destroy_native_unlocked()
                destroyed = True
            finally:
                self._destroying = False
        finally:
            if lock is not None:
                lock.release()
        with _LIVE_VAE_HANDLES_LOCK:
            _LIVE_VAE_HANDLES.discard(self)
        _cs._drain_deferred_raw_c_destroys()
        return destroyed

    def destroy(self):
        self._destroy_impl()

    def _destroy_for_shutdown(self):
        self._destroy_impl()

    def _retire_on_oom(self):
        return bool(self._destroy_impl(fail_if_busy=True))

    def __del__(self):
        try:
            if _is_interpreter_finalizing(self, globals()):
                return
            self.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass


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
    p = _cs.QFAudioVaeCreateParams(struct_size=ctypes.sizeof(_cs.QFAudioVaeCreateParams), device_id=device_id)
    p._keep = [_cs._enc(weights_path)]
    p.weights_path = p._keep[0]
    if config_json is not None:
        parsed = None
        if isinstance(config_json, dict):
            parsed = config_json
        elif isinstance(config_json, (str, bytes, bytearray)):
            raw_s = bytes(config_json).decode("utf-8") if isinstance(config_json, (bytes, bytearray)) else config_json
            if raw_s.strip():
                try:
                    obj = json.loads(raw_s)
                except ValueError as exc:
                    raise ValueError(f"audio vae config_json must be valid JSON object: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"audio vae config_json must be a JSON object, got {type(obj).__name__}")
                parsed = obj
        else:
            raise ValueError(
                f"audio vae config_json must be a dict, str, bytes, or None, got {type(config_json).__name__}"
            )
        if parsed is not None:
            filtered = {k: v for k, v in parsed.items() if k in AUDIO_VAE_CREATE_CONFIG_ALLOWLIST}
            cj = json.dumps(filtered, allow_nan=False) if filtered else None
            if cj is not None:
                p._keep.append(_cs._enc(cj))
                p.config_json = p._keep[-1]
    return p


def estimate_audio_vae_vram(lib, create_params, *, api_key_override=None, server_url=None, cache_dir=None, _sync_auth=True):
    """Header-only Audio VAE VRAM estimate via qf_audio_vae_estimate_vram."""
    if not _dl.has_native_audio_api(lib):
        return _cs.ColdNeed(None, None)
    fn = getattr(lib, "qf_audio_vae_estimate_vram", None)
    if fn is None or not callable(fn):
        return _cs.ColdNeed(None, None)
    if _sync_auth:
        cfg_key, cfg_url, cfg_cache = _au._extract_auth_overrides_from_config(getattr(create_params, "config_json", None))
        _au._sync_native_auth_config(
            lib,
            api_key_override=api_key_override if api_key_override is not None else cfg_key,
            server_url=server_url if server_url is not None else cfg_url,
            cache_dir=cache_dir if cache_dir is not None else cfg_cache,
            device_id=max(0, int(getattr(create_params, "device_id", 0) or 0)),
        )
    est = _cs.QFVramEstimate(struct_size=ctypes.sizeof(_cs.QFVramEstimate))
    st = fn(ctypes.byref(create_params), ctypes.byref(est))
    if st == _cs.QF_OK and (est.resident_weight_bytes or est.working_set_floor_bytes):
        return _cs.ColdNeed(
            int(est.resident_weight_bytes),
            None,
            int(est.min_offload_bytes),
            int(est.working_set_floor_bytes),
            int(est.recommended_offload_mode),
        )
    if st == _cs.QF_ERR_AUTH:
        raise _au._AuthRuntimeError(
            _au._format_license_auth_error(_cb.last_err(lib), f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
        )
    return _cs.ColdNeed(None, f"status {st}: {_cb.last_err(lib)}")


def _raise_vae_error(lib, fn_name, st, *, oom_prefix="QuantFunc native VAE", oom_include_fn=False):
    detail = _cb.last_err(lib)
    if st == _cs.QF_ERR_AUTH:
        raise _au._AuthRuntimeError(
            _au._format_license_auth_error(detail, f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
        )
    if st == _cs.QF_ERR_UNSUPPORTED:
        guided = _format_unsupported_guidance(detail)
        if guided is not None:
            raise QFVaeUnsupportedError(guided)
        raise QFVaeUnsupportedError(f"{fn_name} unsupported: {detail}")
    if st == _cs.QF_ERR_OOM:
        try:
            import torch  # noqa: PLC0415
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None) or getattr(torch, "OutOfMemoryError", None)
        except Exception:  # noqa: BLE001
            oom_cls = None
        where = f" in {fn_name}" if oom_include_fn else ""
        msg = f"{oom_prefix} out of memory (QF_ERR_OOM){where}: {detail}"
        exc = oom_cls(msg) if oom_cls is not None else RuntimeError(msg)
        exc.qf_status = int(st)
        raise exc
    raise _cb.make_status_runtime_error(f"{fn_name} failed (status {st}): {detail}", st)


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
        if not _dl.has_native_audio_api(lib):
            raise QFVaeUnsupportedError(
                "QuantFunc engine library does not provide native Audio VAE C-API symbols"
            )
        eff_cfg, eff_key, ov_url, ov_cache = _rewrite_config_api_key(config_json, api_key_override)
        p = make_audio_vae_create_params(weights_path=weights_path, device_id=device_id, config_json=eff_cfg)
        _au._sync_native_auth_config(
            lib,
            api_key_override=eff_key,
            server_url=ov_url,
            cache_dir=ov_cache,
            device_id=max(0, int(device_id)),
        )
        cold = cold_estimate if (cold_estimate is not None and getattr(cold_estimate, "bytes", None) is not None) else None
        if cold is None:
            try:
                cold = estimate_audio_vae_vram(lib, p, _sync_auth=False)
            except _au._AuthRuntimeError:
                raise
            except Exception:  # noqa: BLE001
                cold = None
        handle = ctypes.c_void_p()
        with _LoadProgressSink():
            st = lib.qf_audio_vae_create(ctypes.byref(p), ctypes.byref(handle))
        if st == _cs.QF_ERR_AUTH:
            raise _au._AuthRuntimeError(
                _au._format_license_auth_error(_cb.last_err(lib), f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
            )
        if st == _cs.QF_ERR_UNSUPPORTED:
            detail = _cb.last_err(lib)
            guided = _format_unsupported_guidance(detail)
            if guided is not None:
                raise QFVaeUnsupportedError(guided)
            raise QFVaeUnsupportedError(
                f"QuantFunc PC Engine native Audio VAE unsupported: {detail}"
            )
        if st != _cs.QF_OK or not handle:
            raise RuntimeError(
                f"QuantFunc PC Engine failed to create native Audio VAE (status {st}): {_cb.last_err(lib)}"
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
        _maybe_log_free_wm_notice_from_cfg(lib, device_id=device_id, config_json=config_json)
        return inst

    _native_destroy_fn_name = "qf_audio_vae_destroy"

    @property
    def audio_vae(self):
        return self.vae

    def resident_vram_bytes(self):
        vae = self._begin_native_call(allow_none=True, missing_msg="qf_native Audio VAE: no live qf_audio_vae_t handle")
        if vae is None:
            return 0
        try:
            out = ctypes.c_uint64(0)
            st = self.lib.qf_audio_vae_resident_vram_bytes(vae, ctypes.byref(out))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            raise RuntimeError(f"QuantFunc Audio VAE residency query failed: {_cb.last_err(self.lib)}")
        return int(out.value)

    def unload_vram(self, bytes_requested=_cs.QF_UINT64_MAX):
        req = _validate_uint64_bytes(bytes_requested)
        vae = self._begin_native_call(allow_none=True, missing_msg="qf_native Audio VAE: no live qf_audio_vae_t handle")
        if vae is None:
            return 0
        try:
            freed = ctypes.c_uint64(0)
            st = self.lib.qf_audio_vae_unload_vram(vae, req, ctypes.byref(freed))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            raise _cb.make_status_runtime_error(f"qf_audio_vae_unload_vram failed (status {st}): {_cb.last_err(self.lib)}", st)
        return int(freed.value)

    def query_info(self):
        vae = self._begin_native_call(missing_msg="qf_native Audio VAE: no live qf_audio_vae_t handle")
        try:
            if not _dl.has_native_audio_ex_api(self.lib):
                raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_query_info (#60)")
            info = _cs.QFAudioVaeInfo(struct_size=ctypes.sizeof(_cs.QFAudioVaeInfo))
            st = self.lib.qf_audio_vae_query_info(vae, ctypes.byref(info))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            _raise_audio_vae_error(self.lib, "qf_audio_vae_query_info", st)
        return info

    def new_decode_ex_params(self):
        factory = getattr(self.lib, "qf_default_audio_vae_decode_ex_params", None) if self.lib is not None else None
        p = factory() if callable(factory) else None
        if not isinstance(p, _cs.QFAudioVaeDecodeExParams):
            p = _cs.QFAudioVaeDecodeExParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(_cs.QFAudioVaeDecodeExParams)
        return p

    def new_encode_ex_params(self):
        factory = getattr(self.lib, "qf_default_audio_vae_encode_ex_params", None) if self.lib is not None else None
        p = factory() if callable(factory) else None
        if not isinstance(p, _cs.QFAudioVaeEncodeExParams):
            p = _cs.QFAudioVaeEncodeExParams()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(_cs.QFAudioVaeEncodeExParams)
        return p

    def query_decode_ex_output_shape(self, params):
        vae = self._begin_native_call(missing_msg="qf_native Audio VAE: no live qf_audio_vae_t handle")
        try:
            if not _dl.has_native_audio_ex_api(self.lib):
                raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_query_output_shape (#61)")
            out_ch = ctypes.c_int32(0)
            out_samples = ctypes.c_int64(0)
            out_bytes = ctypes.c_uint64(0)
            st = self.lib.qf_audio_vae_query_output_shape(
                vae, ctypes.byref(params), ctypes.byref(out_ch), ctypes.byref(out_samples), ctypes.byref(out_bytes)
            )
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            _raise_audio_vae_error(self.lib, "qf_audio_vae_query_output_shape", st)
        return int(out_ch.value), int(out_samples.value), int(out_bytes.value)

    def decode_ex(self, params):
        vae = self._begin_native_call(missing_msg="qf_native Audio VAE: no live qf_audio_vae_t handle")
        try:
            if not _dl.has_native_audio_ex_api(self.lib):
                raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_decode_ex (#62)")
            st = self.lib.qf_audio_vae_decode_ex(vae, ctypes.byref(params))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
            _raise_audio_vae_error(self.lib, "qf_audio_vae_decode_ex", st)

    def encode_ex(self, params):
        vae = self._begin_native_call(missing_msg="qf_native Audio VAE: no live qf_audio_vae_t handle")
        try:
            if not _dl.has_native_audio_ex_api(self.lib):
                raise QFVaeUnsupportedError("Loaded engine lacks qf_audio_vae_encode_ex (#63)")
            st = self.lib.qf_audio_vae_encode_ex(vae, ctypes.byref(params))
        finally:
            self._end_native_call()
        if st != _cs.QF_OK:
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


def _scan_retiring_engine_handles():
    """Opportunistically retire handles whose __del__ encountered lock contention once idle."""
    with _LIVE_XFM_HANDLES_LOCK:
        xfms = list(_LIVE_XFM_HANDLES)
    for h in xfms:
        if (
            getattr(h, "_retire_when_idle", False)
            and not getattr(h, "_destroying", False)
            and getattr(h, "_active_native_calls", 0) == 0
            and not getattr(h, "_reference_audio_pending", False)
        ):
            try:
                h.destroy_nonblocking()
            except Exception:  # noqa: BLE001
                pass
    with _LIVE_VAE_HANDLES_LOCK:
        vaes = list(_LIVE_VAE_HANDLES)
    for vh in vaes:
        if (
            getattr(vh, "_retire_when_idle", False)
            and not getattr(vh, "_destroying", False)
            and getattr(vh, "_active_native_calls", 0) == 0
        ):
            try:
                vh.destroy_nonblocking()
            except Exception:  # noqa: BLE001
                pass


if _scan_retiring_engine_handles not in _cs._DEFERRED_RETIRE_SCANNERS:
    _cs._DEFERRED_RETIRE_SCANNERS.append(_scan_retiring_engine_handles)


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
    _cs._drain_deferred_raw_c_destroys()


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
    _cs._drain_deferred_raw_c_destroys()


def _release_engine_cpu_caches(_ctx=None):
    _mu.clear_file_digest_cache()
    _au.clear_config_json_cache()
    _au.clear_bundle_sync_cache()
    _au.clear_auth_sync_cache()
    return 0


def _on_post_bind_callbacks(lib):
    _register_host_oom_reclaim_cb(lib)
    _register_cancel_cb(lib)
    _register_load_progress_cb(lib)


if _on_post_bind_callbacks not in _rs.POST_BIND_HOOKS:
    _rs.POST_BIND_HOOKS.append(_on_post_bind_callbacks)


atexit.register(_shutdown_all_vae_handles)
atexit.register(_shutdown_all_xfm_handles)

_qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_engine.cpu_caches",
    offload_vram=None,
    release_all=_release_engine_cpu_caches,
    holds_gpu_resources=False,
    symbols=("_FILE_DIGEST_CACHE", "_CONFIG_JSON_CACHE", "_AUTH_SYNC_CACHE"),
)
_qf_cache_reg.CACHE_REGISTRY.register_handle_provider(
    "qf_engine.vae_handles",
    lambda: live_vae_handles(),
    kind="vae",
)
_qf_cache_reg.CACHE_REGISTRY.register_handle_provider(
    "qf_engine.xfm_handles",
    lambda: live_xfm_handles(),
    kind="xfm",
)
