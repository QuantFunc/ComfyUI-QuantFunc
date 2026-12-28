"""Read-only v0.0.31 per-component VRAM & runtime telemetry (#97 + zero-side-effect fallback).

Design invariants:
  - Uses an independent optional binding group (`_OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES` /
    `_qf_has_vram_telemetry_api`) so 96-symbol v0.0.30 engines keep #95/#96 intact.
  - Bounded buffer retry on `QF_ERR_BUFFER_TOO_SMALL (10)`: at most 4 retries, growing by
    `max(out_len + 4096, cap * 2)` capped at 1 MiB.
  - Python fallback is 100% read-only: never loads the native DLL, never calls
    `_drain_deferred_raw_c_destroys()`, never calls handle methods that trigger retirement
    drains, and never initializes CUDA when `torch.cuda.is_initialized()` is False.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import threading
import time
from typing import Any, Callable

from ..capi import runtime_state as _rs
from ..capi.constants import (
    QF_ERR_BUFFER_TOO_SMALL,
    _OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES,
    _VRAM_TELEMETRY_INIT_CAP,
    _VRAM_TELEMETRY_INT32_MAX,
    _VRAM_TELEMETRY_MAX_CAP,
    _VRAM_TELEMETRY_MAX_COMPONENTS,
    _VRAM_TELEMETRY_MAX_RETRIES,
    _VRAM_TELEMETRY_RETRY_HEADROOM,
    _VRAM_TELEMETRY_VALID_FORMATS,
)
from .engine_query import _QF_OK, _default_last_err

_INT_PARAM_RE = re.compile(r"^-?[0-9]+$")
_NO_STORE_HEADERS = {"Cache-Control": "no-store"}
_LAST_UNLOAD_LOCK = threading.Lock()
_LAST_UNLOAD_RECORD: dict[str, Any] | None = None
_ARCH_NAME_MAX_LEN = 128


def _make_telemetry_error(
    msg: str,
    status: int,
    make_err_fn: Callable[[str, int], Exception] | None = None,
) -> Exception:
    if callable(make_err_fn):
        exc = make_err_fn(msg, status)
    else:
        exc = RuntimeError(msg)
        exc.qf_status = int(status)
    return exc


def bind_optional_vram_telemetry(lib: Any) -> bool:
    """Bind optional v0.0.31 #97 telemetry symbol independently of #95/#96."""
    if lib is None:
        return False
    if getattr(lib, "_qf_vram_telemetry_bound", False):
        return bool(getattr(lib, "_qf_has_vram_telemetry_api", False))
    cached = getattr(lib, "_qf_has_vram_telemetry_api", None)
    if isinstance(cached, bool):
        return cached
    all_bound = True
    for name, restype, argtypes in _OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            all_bound = False
            continue
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        setattr(lib, "_qf_has_vram_telemetry_api", all_bound)
        setattr(lib, "_qf_vram_telemetry_bound", True)
    except (AttributeError, TypeError):
        pass
    return all_bound


def has_vram_telemetry_capi(lib: Any = None) -> bool:
    """Return True iff the given (or already-loaded) library exposes #97 telemetry."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    if getattr(target, "_qf_vram_telemetry_bound", False):
        return bool(getattr(target, "_qf_has_vram_telemetry_api", False))
    cached = getattr(target, "_qf_has_vram_telemetry_api", None)
    if isinstance(cached, bool):
        return cached
    return bind_optional_vram_telemetry(target)


def validate_telemetry_device_id(device_id: int | None) -> int:
    """Validate device_id in {-1} U [0, INT32_MAX]; None maps to -1."""
    if device_id is None:
        return -1
    if isinstance(device_id, bool) or not isinstance(device_id, int):
        raise ValueError(f"device_id must be an integer in [-1, {_VRAM_TELEMETRY_INT32_MAX}], got {device_id!r}")
    if device_id < -1 or device_id > _VRAM_TELEMETRY_INT32_MAX:
        raise ValueError(f"device_id out of range [-1, {_VRAM_TELEMETRY_INT32_MAX}]: {device_id}")
    return int(device_id)


def parse_telemetry_device_id(raw: Any) -> int:
    """Parse HTTP query device_id strictly (rejects bool, float, whitespace junk, out-of-range)."""
    if raw is None:
        return -1
    if isinstance(raw, bool):
        raise ValueError("device_id must be an integer, not bool")
    if isinstance(raw, int):
        return validate_telemetry_device_id(raw)
    if not isinstance(raw, str):
        raise ValueError(f"device_id must be an integer string, got {type(raw).__name__}")
    text = raw.strip()
    if not text:
        return -1
    if not _INT_PARAM_RE.match(text):
        raise ValueError(f"invalid device_id: {raw!r}")
    return validate_telemetry_device_id(int(text, 10))


def validate_telemetry_format(fmt: Any) -> str:
    """Validate HTTP telemetry format in {'json', 'summary'} (None/empty defaults to 'json')."""
    if fmt is None:
        return "json"
    if not isinstance(fmt, str):
        raise ValueError(f"format must be one of {_VRAM_TELEMETRY_VALID_FORMATS}")
    norm = fmt.strip().lower()
    if not norm:
        return "json"
    if norm not in _VRAM_TELEMETRY_VALID_FORMATS:
        raise ValueError(f"invalid format {fmt!r}; expected one of {_VRAM_TELEMETRY_VALID_FORMATS}")
    return norm


def call_vram_telemetry_json(
    lib: Any,
    device_id: int | None = -1,
    *,
    last_err_fn: Callable[[Any], str] | None = None,
    make_err_fn: Callable[[str, int], Exception] | None = None,
) -> dict[str, Any] | None:
    """Invoke #97 `qf_get_vram_telemetry_json` with bounded <=4 resize retries; returns None if absent."""
    dev_i = validate_telemetry_device_id(device_id)
    if lib is None or not bind_optional_vram_telemetry(lib):
        return None
    fn = getattr(lib, "qf_get_vram_telemetry_json", None)
    if not callable(fn):
        return None

    cap = _VRAM_TELEMETRY_INIT_CAP
    attempts = 0
    while True:
        buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_size_t(0)
        st = int(fn(ctypes.c_int32(dev_i), buf, ctypes.c_size_t(cap), ctypes.byref(out_len)))
        if st == QF_ERR_BUFFER_TOO_SMALL:
            out_need = int(out_len.value)
            if out_need > _VRAM_TELEMETRY_MAX_CAP:
                raise _make_telemetry_error(
                    f"qf_get_vram_telemetry_json payload exceeds 1 MiB safety cap ({out_need} B)",
                    st,
                    make_err_fn=make_err_fn,
                )
            if attempts >= _VRAM_TELEMETRY_MAX_RETRIES:
                raise _make_telemetry_error(
                    f"qf_get_vram_telemetry_json exceeded {_VRAM_TELEMETRY_MAX_RETRIES} buffer resize retries "
                    f"(last_need={out_need} B)",
                    st,
                    make_err_fn=make_err_fn,
                )
            next_cap = max(out_need + _VRAM_TELEMETRY_RETRY_HEADROOM, cap * 2, cap + 1)
            cap = min(next_cap, _VRAM_TELEMETRY_MAX_CAP)
            attempts += 1
            continue
        break

    if st != _QF_OK:
        detail = last_err_fn(lib) if callable(last_err_fn) else _default_last_err(lib)
        msg = f"qf_get_vram_telemetry_json failed: {detail}" if detail else f"qf_get_vram_telemetry_json failed (status={st})"
        raise _make_telemetry_error(msg, st, make_err_fn=make_err_fn)

    n_valid = min(len(buf), max(0, int(out_len.value)))
    raw = buf.raw[:n_valid].split(b"\x00", 1)[0]
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise _make_telemetry_error("qf_get_vram_telemetry_json must return a JSON object", st, make_err_fn=make_err_fn)
    parsed.setdefault("telemetry_source", "engine_capi_97")
    return parsed


def _classify_fallback_component_kind(handle: Any, hint: str | None = None) -> str:
    if hint:
        return hint
    name = type(handle).__name__.lower()
    mod = type(handle).__module__.lower()
    arch = _read_handle_arch_id(handle).lower()
    for probe in (name, arch, mod):
        if "clip" in probe:
            return "fast_clip"
        if "audio" in probe and "vae" in probe:
            return "audio_vae"
        if "audio" in name:
            return "audio_vae"
        if "upscal" in probe:
            return "upscaler"
        if "vsr" in probe or "relayvsr" in probe or "seedvr" in probe or "flashvsr" in probe:
            return "vsr"
        if "vae" in probe:
            return "video_vae"
    return "dit"


def _read_handle_device_id(handle: Any) -> int:
    val = getattr(handle, "device_id", None)
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return int(val)
    return 0


def _read_handle_arch_id(handle: Any) -> str:
    val = getattr(handle, "arch", None)
    if isinstance(val, str) and val.strip():
        return val.strip()[:_ARCH_NAME_MAX_LEN]
    info = getattr(handle, "info", None)
    info_arch = getattr(info, "arch", None) if info is not None else None
    if isinstance(info_arch, str) and info_arch.strip():
        return info_arch.strip()[:_ARCH_NAME_MAX_LEN]
    return ""


def _sibling_loaded_module(rel_name: str) -> Any:
    """Return an already-loaded sibling module under this plugin package (never imports)."""
    parent_pkg = __package__.rsplit(".", 1)[0] if __package__ and "." in __package__ else ""
    if parent_pkg:
        mod = sys.modules.get(f"{parent_pkg}.{rel_name}")
        if mod is not None:
            return mod
    return sys.modules.get(f"qf_internal.{rel_name}")


def _snapshot_clip_holders_readonly() -> list[Any]:
    """Read already-loaded clip holder registry without importing or draining destroys."""
    candidates = (_sibling_loaded_module("clip.probe_config"), sys.modules.get("qf_fast_clip"))
    for mod in candidates:
        if mod is None:
            continue
        holder_set = getattr(mod, "_LIVE_CLIP_HOLDERS", None)
        holder_lock = getattr(mod, "_LIVE_CLIP_HOLDERS_LOCK", None)
        if holder_set is None or holder_lock is None:
            continue
        try:
            with holder_lock:
                return [h for h in holder_set if not getattr(h, "_closed", True)]
        except Exception:  # noqa: BLE001
            continue
    return []


def _snapshot_native_handles_readonly() -> list[tuple[str | None, Any]]:
    items: list[tuple[str | None, Any]] = []
    seen_ids: set[int] = set()
    handle_mod = _sibling_loaded_module("runtime_policy.handle")
    if handle_mod is not None:
        xfm_fn = getattr(handle_mod, "live_xfm_handles_readonly", None)
        if callable(xfm_fn):
            try:
                for h in xfm_fn():
                    oid = id(h)
                    if oid not in seen_ids:
                        seen_ids.add(oid)
                        items.append((None, h))
            except Exception:  # noqa: BLE001
                pass
        vae_fn = getattr(handle_mod, "live_vae_handles_readonly", None)
        if callable(vae_fn):
            try:
                for h in vae_fn():
                    oid = id(h)
                    if oid not in seen_ids:
                        seen_ids.add(oid)
                        items.append((None, h))
            except Exception:  # noqa: BLE001
                pass
    for ch in _snapshot_clip_holders_readonly():
        oid = id(ch)
        if oid not in seen_ids:
            seen_ids.add(oid)
            items.append(("fast_clip", ch))
    return items


def _read_windows_memory_status_readonly() -> dict[str, Any] | None:
    """Query GlobalMemoryStatusEx read-only on Windows (supports unit test mocking via ctypes.windll)."""
    windll = getattr(ctypes, "windll", None)
    kernel32 = getattr(windll, "kernel32", None) if windll is not None else None
    gmse = getattr(kernel32, "GlobalMemoryStatusEx", None) if kernel32 is not None else None
    if not callable(gmse):
        return None

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not gmse(ctypes.byref(stat)):
        return None
    total_b = int(stat.ullTotalPhys)
    avail_b = int(stat.ullAvailPhys)
    commit_b = int(stat.ullAvailPageFile)
    return {
        "total_bytes": total_b,
        "available_bytes": avail_b,
        "commit_available_bytes": commit_b,
        "has_commit_cap": True,
        "effective_available_bytes": min(avail_b, commit_b),
        "cgroup_capped": False,
    }


def _read_cgroup_v2_pair_readonly(max_path: str, cur_path: str) -> int | None:
    try:
        with open(max_path, "r", encoding="ascii") as fh:
            raw_max = fh.read().strip()
        if not raw_max or raw_max == "max":
            return None
        cg_max = int(raw_max)
        if cg_max <= 0:
            return None
        with open(cur_path, "r", encoding="ascii") as fh:
            cg_cur = int(fh.read().strip())
        return max(0, cg_max - max(0, cg_cur))
    except (OSError, ValueError):
        return None


def _resolve_cgroup_v2_dir_readonly(
    proc_cgroup_path: str = "/proc/self/cgroup",
    proc_mountinfo_path: str = "/proc/self/mountinfo",
) -> tuple[str, str] | None:
    """Resolve (mount_root, leaf_dir) for Linux cgroup v2 with commonpath containment guard."""
    rel_path: str | None = None
    try:
        with open(proc_cgroup_path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split(":", 2)
                if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                    rel_path = parts[2]
                    break
    except (OSError, ValueError):
        return None
    if rel_path is None:
        return None
    mount_root = "/sys/fs/cgroup"
    try:
        with open(proc_mountinfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                sep = line.find(" - ")
                if sep < 0:
                    continue
                pre = line[:sep].split()
                post = line[sep + 3 :].split()
                if len(pre) >= 5 and post and post[0] == "cgroup2":
                    mount_root = pre[4].replace("\\040", " ")
                    break
    except (OSError, ValueError):
        pass
    root_real = os.path.realpath(mount_root)
    rel_clean = rel_path.lstrip("/")
    candidate = os.path.realpath(os.path.join(root_real, rel_clean)) if rel_clean else root_real
    try:
        if os.path.commonpath([root_real, candidate]) != root_real:
            return None
    except ValueError:
        return None
    return root_real, candidate


def _read_cgroup_v2_ram_cap_readonly(
    mem_max_path: str | None = None,
    mem_cur_path: str | None = None,
    *,
    proc_cgroup_path: str = "/proc/self/cgroup",
    proc_mountinfo_path: str = "/proc/self/mountinfo",
) -> tuple[bool, int | None]:
    """Read Linux cgroup v2 memory cap hierarchically without side effects; returns (capped, avail_bytes)."""
    if mem_max_path is not None or mem_cur_path is not None:
        eff_max = mem_max_path or "/sys/fs/cgroup/memory.max"
        eff_cur = mem_cur_path or "/sys/fs/cgroup/memory.current"
        avail = _read_cgroup_v2_pair_readonly(eff_max, eff_cur)
        return (True, avail) if avail is not None else (False, None)

    resolved = _resolve_cgroup_v2_dir_readonly(
        proc_cgroup_path=proc_cgroup_path,
        proc_mountinfo_path=proc_mountinfo_path,
    )
    dirs: list[str] = []
    if resolved is not None:
        root_real, cur_dir = resolved
        while True:
            dirs.append(cur_dir)
            if cur_dir == root_real:
                break
            parent = os.path.dirname(cur_dir)
            if not parent or parent == cur_dir:
                break
            try:
                if os.path.commonpath([root_real, parent]) != root_real:
                    break
            except ValueError:
                break
            cur_dir = parent
    else:
        dirs.append("/sys/fs/cgroup")

    min_avail: int | None = None
    for d in dirs:
        avail = _read_cgroup_v2_pair_readonly(os.path.join(d, "memory.max"), os.path.join(d, "memory.current"))
        if avail is not None:
            min_avail = avail if min_avail is None else min(min_avail, avail)
    if min_avail is None:
        return False, None
    return True, min_avail


def _read_host_ram_readonly() -> dict[str, Any]:
    if sys.platform == "win32":
        try:
            win_info = _read_windows_memory_status_readonly()
            if win_info is not None:
                return win_info
        except Exception:  # noqa: BLE001
            pass
        return {
            "total_bytes": None,
            "available_bytes": None,
            "commit_available_bytes": None,
            "has_commit_cap": False,
            "effective_available_bytes": None,
            "cgroup_capped": False,
        }

    total_b: int | None = None
    avail_b: int | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_b = int(parts[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_b = int(parts[1]) * 1024
    except (OSError, ValueError):
        pass
    cgroup_capped, cg_avail = _read_cgroup_v2_ram_cap_readonly()
    eff_avail = avail_b
    if cgroup_capped and cg_avail is not None:
        eff_avail = cg_avail if avail_b is None else min(avail_b, cg_avail)
    else:
        cgroup_capped = False
    return {
        "total_bytes": total_b,
        "available_bytes": avail_b,
        "commit_available_bytes": None,
        "has_commit_cap": False,
        "effective_available_bytes": eff_avail,
        "cgroup_capped": cgroup_capped,
    }


def _collect_cuda_devices_if_initialized(device_id: int) -> tuple[bool, list[dict[str, Any]]]:
    """Query CUDA memory only when torch is already imported and CUDA is already initialized."""
    torch_mod = sys.modules.get("torch")
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    is_init_fn = getattr(cuda_mod, "is_initialized", None) if cuda_mod is not None else None
    if not callable(is_init_fn):
        return False, []
    try:
        if not bool(is_init_fn()):
            return False, []
    except Exception:  # noqa: BLE001
        return False, []

    devices: list[dict[str, Any]] = []
    mem_info_fn = getattr(cuda_mod, "mem_get_info", None)
    dev_count_fn = getattr(cuda_mod, "device_count", None)
    if not callable(mem_info_fn):
        return True, devices
    try:
        count = int(dev_count_fn()) if callable(dev_count_fn) else 1
    except Exception:  # noqa: BLE001
        return True, devices
    indices = [device_id] if device_id >= 0 and device_id < count else ([] if device_id >= 0 else list(range(max(0, count))))
    for idx in indices:
        try:
            free_b, total_b = mem_info_fn(idx)
            free_i = int(free_b)
            total_i = int(total_b)
            devices.append({
                "device_id": idx,
                "total_vram_bytes": total_i,
                "free_vram_bytes": free_i,
                "used_vram_bytes": max(0, total_i - free_i),
                "memory_source": "cuda_runtime",
            })
        except Exception:  # noqa: BLE001
            continue
    return True, devices


def _build_python_fallback_telemetry(device_id: int) -> dict[str, Any]:
    raw_items = _snapshot_native_handles_readonly()
    components: list[dict[str, Any]] = []
    per_dev_sum: dict[int, int] = {}
    truncated = False

    for hint, h in raw_items:
        if getattr(h, "_destroying", False) or getattr(h, "_retire_when_idle", False) or getattr(h, "_closed", False):
            continue
        h_dev = _read_handle_device_id(h)
        if device_id >= 0 and h_dev != device_id:
            continue
        if len(components) >= _VRAM_TELEMETRY_MAX_COMPONENTS:
            truncated = True
            break
        # Real handles do not cache resident VRAM bytes in Python; zero-side-effect fallback never calls C-API.
        res_b = 0
        per_dev_sum[h_dev] = per_dev_sum.get(h_dev, 0) + res_b
        active_calls = getattr(h, "_active_native_calls", 0)
        in_flight = bool(isinstance(active_calls, int) and not isinstance(active_calls, bool) and active_calls > 0)
        components.append({
            "handle_id": f"py:{type(h).__name__}:{id(h):x}",
            "component_kind": _classify_fallback_component_kind(h, hint),
            "arch_id": _read_handle_arch_id(h),
            "device_id": h_dev,
            "device_ids": [h_dev],
            "per_device_resident_vram_bytes": {str(h_dev): res_b},
            "resident_vram_bytes": res_b,
            "evictable_bytes": 0,
            "in_flight": in_flight,
            "snapshot_stale": True,
        })

    cuda_initialized, devices = _collect_cuda_devices_if_initialized(device_id)
    for dev in devices:
        did = dev.get("device_id")
        if isinstance(did, int):
            dev["qf_component_resident_sum_bytes"] = per_dev_sum.get(did, 0)

    return {
        "schema_version": 1,
        "telemetry_source": "python_fallback",
        "device_id": device_id,
        "truncated": truncated,
        "cuda_initialized": cuda_initialized,
        "devices": devices,
        "components": components,
        "host_ram": _read_host_ram_readonly(),
        "last_unload": get_last_unload_telemetry(),
        "timestamp_unix_ms": int(time.time() * 1000),
    }


def record_last_unload_telemetry(
    *,
    mode: str,
    target: str,
    freed_bytes: int,
    elapsed_ms: float,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record best-effort structured summary of the most recent unload execution."""
    def _sum_res(snap: dict[str, Any] | None) -> int | None:
        if not isinstance(snap, dict):
            return None
        comps = snap.get("components")
        if not isinstance(comps, list):
            return None
        return sum(max(0, int(c.get("resident_vram_bytes") or 0)) for c in comps if isinstance(c, dict))

    rec = {
        "mode": str(mode),
        "target": str(target),
        "freed_bytes": max(0, int(freed_bytes)),
        "elapsed_ms": round(max(0.0, float(elapsed_ms)), 3),
        "before_resident_bytes": _sum_res(before),
        "after_resident_bytes": _sum_res(after),
        "before_source": before.get("telemetry_source") if isinstance(before, dict) else None,
        "after_source": after.get("telemetry_source") if isinstance(after, dict) else None,
        "timestamp_unix_ms": int(time.time() * 1000),
    }
    with _LAST_UNLOAD_LOCK:
        global _LAST_UNLOAD_RECORD
        _LAST_UNLOAD_RECORD = dict(rec)
    return dict(rec)


def get_last_unload_telemetry() -> dict[str, Any] | None:
    """Return a shallow copy of the most recent unload telemetry summary, or None."""
    with _LAST_UNLOAD_LOCK:
        return dict(_LAST_UNLOAD_RECORD) if _LAST_UNLOAD_RECORD is not None else None


def get_vram_telemetry(
    device_id: int | None = None,
    *,
    lib: Any = None,
    last_err_fn: Callable[[Any], str] | None = None,
    make_err_fn: Callable[[str, int], Exception] | None = None,
) -> dict[str, Any]:
    """Query fresh per-component VRAM telemetry without loading libraries or draining destroys."""
    eff_dev = validate_telemetry_device_id(device_id)
    target_lib = _rs._LIB if lib is None else lib
    if target_lib is not None:
        res = call_vram_telemetry_json(
            target_lib,
            eff_dev,
            last_err_fn=last_err_fn,
            make_err_fn=make_err_fn,
        )
        if res is not None:
            res.setdefault("last_unload", get_last_unload_telemetry())
            return res
    return _build_python_fallback_telemetry(eff_dev)


def format_vram_telemetry_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact summary view of a telemetry payload."""
    comps = payload.get("components")
    comp_list = comps if isinstance(comps, list) else []
    by_kind: dict[str, dict[str, int]] = {}
    total_res = 0
    for c in comp_list:
        if not isinstance(c, dict):
            continue
        kind = str(c.get("component_kind") or "unknown")
        res_b = max(0, int(c.get("resident_vram_bytes") or 0))
        total_res += res_b
        bucket = by_kind.setdefault(kind, {"count": 0, "resident_vram_bytes": 0})
        bucket["count"] += 1
        bucket["resident_vram_bytes"] += res_b
    return {
        "schema_version": payload.get("schema_version", 1),
        "telemetry_source": payload.get("telemetry_source"),
        "device_id": payload.get("device_id", -1),
        "truncated": bool(payload.get("truncated", False)),
        "component_count": len(comp_list),
        "total_component_resident_vram_bytes": total_res,
        "by_kind": by_kind,
        "devices": list(payload.get("devices") or []),
        "host_ram": payload.get("host_ram"),
        "last_unload": payload.get("last_unload"),
        "timestamp_unix_ms": payload.get("timestamp_unix_ms"),
    }


def register_telemetry_route(
    routes: Any,
    *,
    lib_getter: Callable[[], Any] | None = None,
) -> None:
    """Register `GET /quantfunc/telemetry` with strict validation and `Cache-Control: no-store`."""
    from aiohttp import web

    async def get_telemetry(request: Any) -> Any:
        try:
            dev_id = parse_telemetry_device_id(request.query.get("device_id"))
            fmt = validate_telemetry_format(request.query.get("format"))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=_NO_STORE_HEADERS)

        target_lib = lib_getter() if callable(lib_getter) else _rs._LIB
        try:
            payload = get_vram_telemetry(dev_id, lib=target_lib)
        except Exception as exc:  # noqa: BLE001
            return web.json_response(
                {"error": "telemetry unavailable", "detail": _rs.redact_secret_text(exc)},
                status=503,
                headers=_NO_STORE_HEADERS,
            )

        body = format_vram_telemetry_summary(payload) if fmt == "summary" else payload
        return web.json_response(body, status=200, headers=_NO_STORE_HEADERS)

    routes.get("/quantfunc/telemetry")(get_telemetry)
