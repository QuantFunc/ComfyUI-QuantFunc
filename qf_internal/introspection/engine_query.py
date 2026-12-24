"""Engine L4 C-API introspection bindings (#95 & #96) with QF_ERR_BUFFER_TOO_SMALL=10 retry.

Conforms verbatim to design_v030_phase0_frozen_abi_contract.md Sec.3.2:
  - #95 qf_probe_checkpoint_capabilities_json(checkpoint_path, hint_arch, out_json, out_cap, out_len)
  - #96 qf_query_model_runtime_policy_json(arch_id, sm_arch, out_json, out_cap, out_len)
Both use NUL-inclusive `*out_len = strlen(json) + 1`, retrying on `QF_ERR_BUFFER_TOO_SMALL = 10`
(with legacy `QF_ERR_INVALID_ARG` fallback) and caching in bounded 30s TTL caches registered
with `VramCacheRegistry`.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import itertools
import json
import os
import threading
import time
from typing import Any, Callable

from ..capi.constants import (
    QF_ERR_BUFFER_TOO_SMALL,
    _INTROSPECTION_CACHE_MAX_ENTRIES,
    _INTROSPECTION_CACHE_TTL_SEC,
    _INTROSPECTION_INIT_CAP,
    _INTROSPECTION_MAX_CAP,
    _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES,
)
from ..runtime_policy.cache_registry import CACHE_REGISTRY

_QF_OK = 0
_QF_ERR_INVALID_ARG = 1

_PROBE_CAP_CACHE: OrderedDict[tuple[Any, ...], tuple[float, dict[str, Any]]] = OrderedDict()
_POLICY_CACHE: OrderedDict[tuple[Any, ...], tuple[float, dict[str, Any]]] = OrderedDict()
_INTROSPECTION_CACHE_LOCK = threading.Lock()
_LIB_UID_COUNTER = itertools.count(1)


def clear_introspection_caches(_ctx: Any = None) -> int:
    with _INTROSPECTION_CACHE_LOCK:
        n = len(_PROBE_CAP_CACHE) + len(_POLICY_CACHE)
        _PROBE_CAP_CACHE.clear()
        _POLICY_CACHE.clear()
    return n


CACHE_REGISTRY.register_cache(
    "introspection.probe_and_policy_caches",
    offload_vram=None,
    release_all=clear_introspection_caches,
    holds_gpu_resources=False,
    symbols=("_PROBE_CAP_CACHE", "_POLICY_CACHE"),
)


def bind_optional_introspection(lib: Any) -> bool:
    """Bind optional v0.0.30 #95 and #96 JSON introspection functions once per lib."""
    if lib is None:
        return False
    if getattr(lib, "_qf_introspection_bound", False):
        return bool(getattr(lib, "_qf_has_introspection_capi", False))
    all_bound = True
    bound_syms: list[str] = []
    for name, restype, argtypes in _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            all_bound = False
            continue
        bound_syms.append(name)
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        setattr(lib, "_qf_has_introspection_capi", all_bound)
        setattr(lib, "_qf_introspection_bound_syms", frozenset(bound_syms))
        setattr(lib, "_qf_introspection_bound", True)
    except (AttributeError, TypeError):
        pass
    return all_bound


def has_introspection_capi(lib: Any, symbol_name: str | None = None) -> bool:
    if lib is None:
        return False
    cached_flag = getattr(lib, "_qf_has_introspection_capi", None)
    if getattr(lib, "_qf_introspection_bound", False):
        if symbol_name is not None:
            syms = getattr(lib, "_qf_introspection_bound_syms", None)
            if isinstance(syms, frozenset):
                return symbol_name in syms
        elif cached_flag is not None:
            return bool(cached_flag)
    if cached_flag is False and isinstance(lib, ctypes.CDLL):
        return False
    if isinstance(lib, ctypes.CDLL):
        bind_optional_introspection(lib)
        if symbol_name is not None:
            syms = getattr(lib, "_qf_introspection_bound_syms", frozenset())
            return symbol_name in syms
        return bool(getattr(lib, "_qf_has_introspection_capi", False))
    if symbol_name is not None:
        return callable(getattr(lib, symbol_name, None))
    return all(callable(getattr(lib, n, None)) for n, _, _ in _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES)


def _default_last_err(lib: Any) -> str:
    fn = getattr(lib, "qf_last_error", None)
    if callable(fn):
        try:
            raw = fn()
            if isinstance(raw, (bytes, bytearray)):
                return raw.decode("utf-8", errors="replace")
            if raw is not None:
                return str(raw)
        except Exception:  # noqa: BLE001
            pass
    return ""


def call_json_introspection(
    lib: Any,
    fn: Any,
    fn_name: str,
    *prefix_args: Any,
    last_err_fn: Callable[[Any], str] | None = None,
    make_err_fn: Callable[[str, int], Exception] | None = None,
) -> dict[str, Any]:
    """Invoke a `#95`/`#96` JSON C-API endpoint with NUL-inclusive QF_ERR_BUFFER_TOO_SMALL=10 retry."""
    cap = _INTROSPECTION_INIT_CAP
    buf = ctypes.create_string_buffer(cap)
    out_len = ctypes.c_size_t(0)
    st = int(fn(*prefix_args, buf, ctypes.c_size_t(cap), ctypes.byref(out_len)))
    if st == QF_ERR_BUFFER_TOO_SMALL or (st == _QF_ERR_INVALID_ARG and int(out_len.value) >= cap):
        need = int(out_len.value) if st == QF_ERR_BUFFER_TOO_SMALL else int(out_len.value) + 1
        need = max(need, cap + 1)
        if need > _INTROSPECTION_MAX_CAP:
            raise RuntimeError(f"{fn_name} JSON payload exceeds 1 MiB safety cap ({need} B)")
        buf = ctypes.create_string_buffer(need)
        out_len = ctypes.c_size_t(0)
        st = int(fn(*prefix_args, buf, ctypes.c_size_t(need), ctypes.byref(out_len)))
    if st != _QF_OK:
        detail = last_err_fn(lib) if callable(last_err_fn) else _default_last_err(lib)
        msg = f"{fn_name} failed: {detail}" if detail else f"{fn_name} failed (status={st})"
        if callable(make_err_fn):
            raise make_err_fn(msg, st)
        raise RuntimeError(msg)
    n_valid = min(len(buf), max(0, int(out_len.value)))
    raw = buf.raw[:n_valid].split(b"\x00", 1)[0]
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{fn_name} must return a JSON object")
    return parsed


def _stat4_key(path: str) -> tuple[str, int, int, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.realpath(path), int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))


def _lib_cache_id(lib: Any) -> Any:
    """Return a monotonic per-library-instance cache ID immune to Python GC id() reuse."""
    uid = getattr(lib, "_qf_introspection_lib_uid", None)
    if type(uid) is int:
        return ("uid", uid)
    with _INTROSPECTION_CACHE_LOCK:
        uid = getattr(lib, "_qf_introspection_lib_uid", None)
        if type(uid) is int:
            return ("uid", uid)
        new_uid = next(_LIB_UID_COUNTER)
        try:
            setattr(lib, "_qf_introspection_lib_uid", new_uid)
            return ("uid", new_uid)
        except (AttributeError, TypeError):
            handle = getattr(lib, "_handle", None)
            return ("dso", int(handle)) if handle is not None else ("obj", id(lib))


def probe_checkpoint_capabilities_json(
    lib: Any,
    checkpoint_path: str,
    hint_arch: str | None = None,
    *,
    last_err_fn: Callable[[Any], str] | None = None,
    make_err_fn: Callable[[str, int], Exception] | None = None,
    use_cache: bool = True,
) -> dict[str, Any] | None:
    """Query C-API #95 `qf_probe_checkpoint_capabilities_json`, or return None if lib lacks #95."""
    if lib is None or not has_introspection_capi(lib, "qf_probe_checkpoint_capabilities_json"):
        return None
    norm_hint = str(hint_arch or "").strip()
    now = time.monotonic()
    st_key = _stat4_key(checkpoint_path) if use_cache else None
    ckey = (_lib_cache_id(lib), st_key, norm_hint) if st_key is not None else None
    if ckey is not None:
        with _INTROSPECTION_CACHE_LOCK:
            hit = _PROBE_CAP_CACHE.get(ckey)
            if hit is not None and (now - hit[0]) <= _INTROSPECTION_CACHE_TTL_SEC:
                _PROBE_CAP_CACHE.move_to_end(ckey)
                return dict(hit[1])
            if hit is not None:
                _PROBE_CAP_CACHE.pop(ckey, None)

    if not getattr(lib, "_qf_introspection_bound", False):
        bind_optional_introspection(lib)
    fn = getattr(lib, "qf_probe_checkpoint_capabilities_json", None)
    if not callable(fn):
        return None
    path_b = os.fsencode(os.path.abspath(checkpoint_path))
    hint_b = norm_hint.encode("utf-8") if norm_hint else None
    res = call_json_introspection(
        lib,
        fn,
        "qf_probe_checkpoint_capabilities_json",
        path_b,
        hint_b,
        last_err_fn=last_err_fn,
        make_err_fn=make_err_fn,
    )
    if ckey is not None:
        with _INTROSPECTION_CACHE_LOCK:
            while len(_PROBE_CAP_CACHE) >= _INTROSPECTION_CACHE_MAX_ENTRIES:
                _PROBE_CAP_CACHE.popitem(last=False)
            _PROBE_CAP_CACHE[ckey] = (time.monotonic(), dict(res))
    return res


def query_model_runtime_policy_json(
    lib: Any,
    arch_id: str,
    sm_arch: int = 0,
    *,
    last_err_fn: Callable[[Any], str] | None = None,
    make_err_fn: Callable[[str, int], Exception] | None = None,
    use_cache: bool = True,
) -> dict[str, Any] | None:
    """Query C-API #96 `qf_query_model_runtime_policy_json`, or return None if lib lacks #96."""
    if lib is None or not has_introspection_capi(lib, "qf_query_model_runtime_policy_json"):
        return None
    norm_arch = str(arch_id or "").strip()
    sm_i = int(sm_arch or 0)
    now = time.monotonic()
    ckey = (_lib_cache_id(lib), norm_arch, sm_i) if use_cache else None
    if ckey is not None:
        with _INTROSPECTION_CACHE_LOCK:
            hit = _POLICY_CACHE.get(ckey)
            if hit is not None and (now - hit[0]) <= _INTROSPECTION_CACHE_TTL_SEC:
                _POLICY_CACHE.move_to_end(ckey)
                return dict(hit[1])
            if hit is not None:
                _POLICY_CACHE.pop(ckey, None)

    if not getattr(lib, "_qf_introspection_bound", False):
        bind_optional_introspection(lib)
    fn = getattr(lib, "qf_query_model_runtime_policy_json", None)
    if not callable(fn):
        return None
    res = call_json_introspection(
        lib,
        fn,
        "qf_query_model_runtime_policy_json",
        norm_arch.encode("utf-8"),
        ctypes.c_int32(sm_i),
        last_err_fn=last_err_fn,
        make_err_fn=make_err_fn,
    )
    if ckey is not None:
        with _INTROSPECTION_CACHE_LOCK:
            while len(_POLICY_CACHE) >= _INTROSPECTION_CACHE_MAX_ENTRIES:
                _POLICY_CACHE.popitem(last=False)
            _POLICY_CACHE[ckey] = (time.monotonic(), dict(res))
    return res
