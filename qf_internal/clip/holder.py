"""L2 FastCLIP submodule `holder`."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import contextlib
from ..capi import abi_helpers as _cabi
import hashlib
import inspect
import json
import os
import struct
import sys
import threading
from typing import Any
import weakref

from . import probe_config as _pc
from ..capi import structs as _cs
from ..capi import vram_budget as _qf_vb
from ..runtime_policy import _engine_facade as _qfe
from .. import _facade as _qf_fac_c
_qf_capi = _qf_fac_c.import_root_module('qf_capi', __name__)

_DOWNSTREAM_CAT_HEADROOM_FACTOR = 2
_COND_CACHE_MAX_ENTRIES = 16
_COND_CACHE_MAX_BYTES = 128 * 1024 * 1024
_VISION_CACHE_MAX_ENTRIES = 16
_VISION_CACHE_MAX_BYTES = 64 * 1024 * 1024
_VISION_CACHE_MAX_INPUT_BYTES = 128 * 1024 * 1024
_CACHE_DIGEST_BYTES = 32
_IDLE_RETIRE_ENV = "QF_FASTCLIP_IDLE_RETIRE"
_IDLE_RETIRE_AVAIL_FRAC = 0.35
_IDLE_RETIRE_AVAIL_MIN_BYTES = 16 * 1024**3
_IDLE_RETIRE_HEADROOM_FRAC = 0.25
_IDLE_RETIRE_HEADROOM_MIN_BYTES = 12 * 1024**3
_IDLE_RETIRE_UNKNOWN_RAM_THRESHOLD_BYTES = 8 * 1024**3
_FALSY_ENV_VALUES = frozenset({"0", "off", "false", "no"})
_TRUTHY_ENV_VALUES = frozenset({"1", "on", "true", "yes"})
_SUB_FORWARD_CACHE_TLS = threading.local()


def _query_host_ram_bytes() -> tuple[int, int]:
    """Return (total_bytes, avail_bytes) for host RAM, or (0, 0) when unavailable."""
    try:
        import psutil  # noqa: PLC0415

        vm = psutil.virtual_memory()
        total = int(vm.total)
        avail = int(vm.available)
        if total > 0 and avail >= 0:
            return total, avail
    except Exception:  # noqa: BLE001
        pass
    if sys.platform.startswith("linux"):
        total = 0
        avail_opt: int | None = None
        try:
            with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            total = int(parts[1]) * 1024
                    elif line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            avail_opt = int(parts[1]) * 1024
                    if total > 0 and avail_opt is not None:
                        return total, max(0, avail_opt)
        except Exception:  # noqa: BLE001
            pass
    return 0, 0


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
        return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def should_retire_holder_on_idle_unload(hld: Any) -> bool:
    """Return True when an idle native clip holder should retire (preserving caches) instead of D2H offload."""
    if hld is None or getattr(hld, "clip_handle", None) is None:
        return False
    policy_fn = getattr(hld, "should_retire_on_idle_unload", None)
    if not callable(policy_fn):
        return False
    retire_fn = getattr(hld, "retire_for_full_unload", None)
    if not callable(retire_fn) or not _supports_kwarg(retire_fn, "preserve_caches"):
        return False
    try:
        return bool(policy_fn())
    except Exception:  # noqa: BLE001
        return False


def call_retire_preserve_caches(hld: Any, *, non_blocking: bool = False) -> bool:
    """Invoke hld.retire_for_full_unload(preserve_caches=True), forwarding non_blocking when supported."""
    retire_fn = hld.retire_for_full_unload
    if _supports_kwarg(retire_fn, "non_blocking"):
        return bool(retire_fn(non_blocking=non_blocking, preserve_caches=True))
    return bool(retire_fn(preserve_caches=True))


def _safe_tensor_version_int(tensor: Any) -> int | None:
    try:
        ver = getattr(tensor, "_version", None)
        return None if ver is None else int(ver)
    except Exception:  # noqa: BLE001
        return None


def _hash_value_into(
    h: Any,
    val: Any,
    torch_mod: Any,
    *,
    max_tensor_bytes: int,
) -> bool:
    """Incrementally hash `val` with strict type/length framing and zero CUDA->CPU copies."""
    if val is None:
        h.update(b"N")
        return True
    if isinstance(val, bool):
        h.update(b"B1" if val else b"B0")
        return True
    if isinstance(val, int):
        raw = str(val).encode("ascii")
        h.update(b"I" + struct.pack("!Q", len(raw)) + raw)
        return True
    if isinstance(val, float):
        h.update(b"F" + struct.pack("!d", val))
        return True
    if isinstance(val, str):
        raw = val.encode("utf-8")
        h.update(b"S" + struct.pack("!Q", len(raw)) + raw)
        return True
    if isinstance(val, (bytes, bytearray, memoryview)):
        mv = memoryview(val).cast("B")
        h.update(b"Y" + struct.pack("!Q", len(mv)) + mv)
        return True
    if isinstance(val, list):
        h.update(b"L" + struct.pack("!Q", len(val)))
        for item in val:
            if not _hash_value_into(h, item, torch_mod, max_tensor_bytes=max_tensor_bytes):
                return False
        return True
    if isinstance(val, tuple):
        h.update(b"U" + struct.pack("!Q", len(val)))
        for item in val:
            if not _hash_value_into(h, item, torch_mod, max_tensor_bytes=max_tensor_bytes):
                return False
        return True
    if isinstance(val, dict):
        h.update(b"D" + struct.pack("!Q", len(val)))
        keyed_entries: list[tuple[bytes, Any]] = []
        for k, v in val.items():
            kh = hashlib.blake2b(digest_size=_CACHE_DIGEST_BYTES)
            if not _hash_value_into(kh, k, torch_mod, max_tensor_bytes=max_tensor_bytes):
                return False
            keyed_entries.append((kh.digest(), v))
        keyed_entries.sort(key=lambda pair: pair[0])
        for kd, v in keyed_entries:
            h.update(kd)
            if not _hash_value_into(h, v, torch_mod, max_tensor_bytes=max_tensor_bytes):
                return False
        return True
    if torch_mod is not None:
        dt_cls = getattr(torch_mod, "dtype", None)
        if isinstance(dt_cls, type) and isinstance(val, dt_cls):
            raw = str(val).encode("utf-8")
            h.update(b"E" + struct.pack("!Q", len(raw)) + raw)
            return True
        tensor_cls = getattr(torch_mod, "Tensor", None)
        if isinstance(tensor_cls, type) and isinstance(val, tensor_cls):
            if getattr(val, "is_cuda", False):
                return False
            dev = getattr(val, "device", None)
            if getattr(dev, "type", None) != "cpu":
                return False
            nbytes = int(val.numel()) * int(val.element_size())
            if nbytes > max_tensor_bytes:
                return False
            dt_raw = str(getattr(val, "dtype", "")).encode("utf-8")
            shape = tuple(int(d) for d in val.shape)
            h.update(b"T" + struct.pack("!QQ", len(dt_raw), len(shape)) + dt_raw)
            for dim in shape:
                h.update(struct.pack("!q", dim))
            h.update(struct.pack("!Q", nbytes))
            if nbytes > 0:
                with _pc._non_inference_ctx(torch_mod):
                    t_c = val.detach().contiguous()
                ptr = int(t_c.data_ptr())
                if ptr == 0:
                    return False
                mv = memoryview((_cabi.c_char * nbytes).from_address(ptr))
                h.update(mv)
            return True
    return False


def _clone_tree_to_cpu(obj: Any, torch_mod: Any) -> tuple[Any, int, bool]:
    """Deep-clone nested containers and tensors to independent CPU storage outside inference_mode."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj, 0, True
    if torch_mod is not None:
        tensor_cls = getattr(torch_mod, "Tensor", None)
        if isinstance(tensor_cls, type) and isinstance(obj, tensor_cls):
            with _pc._non_inference_ctx(torch_mod):
                t_cpu = obj.detach().to(device="cpu").clone()
            nbytes = int(t_cpu.numel()) * int(t_cpu.element_size())
            return t_cpu, nbytes, True
    if isinstance(obj, list):
        out_l: list[Any] = []
        total = 0
        for item in obj:
            c_item, b_item, ok = _clone_tree_to_cpu(item, torch_mod)
            if not ok:
                return None, 0, False
            out_l.append(c_item)
            total += b_item
        return out_l, total, True
    if isinstance(obj, tuple):
        out_t: list[Any] = []
        total = 0
        for item in obj:
            c_item, b_item, ok = _clone_tree_to_cpu(item, torch_mod)
            if not ok:
                return None, 0, False
            out_t.append(c_item)
            total += b_item
        return tuple(out_t), total, True
    if isinstance(obj, dict):
        out_d: dict[Any, Any] = {}
        total = 0
        for k, v in obj.items():
            if not isinstance(k, (bool, int, float, str, bytes, tuple, type(None))):
                return None, 0, False
            c_v, b_v, ok = _clone_tree_to_cpu(v, torch_mod)
            if not ok:
                return None, 0, False
            out_d[k] = c_v
            total += b_v
        return out_d, total, True
    return None, 0, False


def _restore_tree_to_device(obj: Any, target_dev: Any, torch_mod: Any) -> Any:
    """Restore cached CPU tree onto `target_dev` with independent tensor/container copies."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if torch_mod is not None:
        tensor_cls = getattr(torch_mod, "Tensor", None)
        if isinstance(tensor_cls, type) and isinstance(obj, tensor_cls):
            with _pc._non_inference_ctx(torch_mod):
                if target_dev is None or getattr(target_dev, "type", None) == "cpu":
                    return obj.clone()
                return obj.to(device=target_dev)
    if isinstance(obj, list):
        return [_restore_tree_to_device(item, target_dev, torch_mod) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_restore_tree_to_device(item, target_dev, torch_mod) for item in obj)
    if isinstance(obj, dict):
        return {k: _restore_tree_to_device(v, target_dev, torch_mod) for k, v in obj.items()}
    return obj


def _clone_tree_to_cpu_with_devices(obj: Any, torch_mod: Any) -> tuple[Any, Any, int, bool]:
    """Deep-clone nested containers/tensors to independent CPU storage while preserving per-tensor devices."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj, None, 0, True
    if torch_mod is not None:
        tensor_cls = getattr(torch_mod, "Tensor", None)
        if isinstance(tensor_cls, type) and isinstance(obj, tensor_cls):
            dev = getattr(obj, "device", None)
            dev_str = str(dev) if dev is not None else "cpu"
            with _pc._non_inference_ctx(torch_mod):
                t_cpu = obj.detach().to(device="cpu").clone()
            nbytes = int(t_cpu.numel()) * int(t_cpu.element_size())
            return t_cpu, dev_str, nbytes, True
    if isinstance(obj, list):
        vals, devs, total = [], [], 0
        for item in obj:
            c_v, d_v, b_v, ok = _clone_tree_to_cpu_with_devices(item, torch_mod)
            if not ok:
                return None, None, 0, False
            vals.append(c_v)
            devs.append(d_v)
            total += b_v
        return vals, devs, total, True
    if isinstance(obj, tuple):
        vals, devs, total = [], [], 0
        for item in obj:
            c_v, d_v, b_v, ok = _clone_tree_to_cpu_with_devices(item, torch_mod)
            if not ok:
                return None, None, 0, False
            vals.append(c_v)
            devs.append(d_v)
            total += b_v
        return tuple(vals), tuple(devs), total, True
    if isinstance(obj, dict):
        vals, devs, total = {}, {}, 0
        for k, v in obj.items():
            if not isinstance(k, (bool, int, float, str, bytes, tuple, type(None))):
                return None, None, 0, False
            c_v, d_v, b_v, ok = _clone_tree_to_cpu_with_devices(v, torch_mod)
            if not ok:
                return None, None, 0, False
            vals[k] = c_v
            devs[k] = d_v
            total += b_v
        return vals, devs, total, True
    return None, None, 0, False


def _restore_tree_with_devices(obj: Any, dev_tree: Any, torch_mod: Any) -> Any:
    """Restore cached CPU tree onto each tensor's recorded original device as independent clones."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if torch_mod is not None:
        tensor_cls = getattr(torch_mod, "Tensor", None)
        if isinstance(tensor_cls, type) and isinstance(obj, tensor_cls):
            target_dev = torch_mod.device(dev_tree) if isinstance(dev_tree, str) else dev_tree
            with _pc._non_inference_ctx(torch_mod):
                if target_dev is None or getattr(target_dev, "type", None) == "cpu":
                    return obj.clone()
                return obj.to(device=target_dev)
    if isinstance(obj, list):
        return [_restore_tree_with_devices(x, d, torch_mod) for x, d in zip(obj, dev_tree)]
    if isinstance(obj, tuple):
        return tuple(_restore_tree_with_devices(x, d, torch_mod) for x, d in zip(obj, dev_tree))
    if isinstance(obj, dict):
        return {k: _restore_tree_with_devices(v, dev_tree[k], torch_mod) for k, v in obj.items()}
    return obj


def _iter_tree_tensors(obj: Any, torch_mod: Any) -> list[Any]:
    tensor_cls = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
    if not isinstance(tensor_cls, type):
        return []
    out: list[Any] = []

    def _walk(node: Any) -> None:
        if isinstance(node, tensor_cls):
            out.append(node)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            for val in node.values():
                _walk(val)

    _walk(obj)
    return out

@_qfe.console_safe_methods
class _FastClipHandleHolder:
    """Owns native qf_clip_t handle lifecycle and executes validated C-API calls."""

    def __init__(
        self,
        *,
        lib: Any,
        clip_handle: Any,
        info: _qf_capi.QFClipInfo,
        device_id: int,
        unload_after_encode: bool,
        attn_mode: int = _qf_capi.QF_CLIP_ATTN_AUTO,
        sparse_mode: int = _qf_capi.QF_CLIP_SPARSE_OFF,
        graph_mode: int = 0,
        vram_budget_mb: int = 0,
        real_path: str | None = None,
        cfg_snapshot: Mapping[str, Any] | None = None,
        ckpt_stat4: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.lib = lib
        self.clip_handle = clip_handle
        self.info = info
        self.device_id = int(device_id)
        self.unload_after_encode = bool(unload_after_encode)
        self._attn_mode = int(attn_mode)
        self._sparse_mode = int(sparse_mode)
        self._graph_mode = int(graph_mode)
        self._vram_budget_mb = _qf_vb.validate_vram_budget_mb(
            vram_budget_mb,
            max_mb=_qf_vb.MAX_CLIP_VRAM_BUDGET_MB,
            prefix="QuantFuncFastCLIP",
        )
        self._real_path = str(real_path) if real_path else None
        self._cfg_snapshot: dict[str, Any] | None = dict(cfg_snapshot) if cfg_snapshot is not None else None
        self._ckpt_stat4: tuple[int, int, int, int] | None = tuple(ckpt_stat4) if ckpt_stat4 is not None else None
        self._retired_for_reopen = False
        self._closed = False
        self._lock = threading.RLock()
        self._cache_lock = threading.RLock()
        self._cond_cache: OrderedDict[Any, tuple[Any, Any, bool, bool, int]] = OrderedDict()
        self._cond_cache_bytes = 0
        self._vision_cache: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._vision_cache_bytes = 0
        self._idle_cond = threading.Condition(self._lock)
        self._encoding_depth = 0
        self._active_native_calls = 0
        self._active_native_tids: dict[int, int] = {}
        self._retire_when_idle = False
        self._explicit_close_waiting = 0
        self._sys = sys
        self._scratch_out_buf: Any = None
        self._scratch_out_key: tuple[Any, ...] | None = None
        self._scratch_pooled_buf: Any = None
        self._scratch_pooled_key: tuple[Any, ...] | None = None
        self._post_unload_cb: Any = None
        self._fin = weakref.finalize(
            self,
            _enqueue_clip_handle_finalizer,
            lib,
            _cs._raw_ptr_to_deferred_token(clip_handle),
        )
        with _pc._LIVE_CLIP_HOLDERS_LOCK:
            _pc._LIVE_CLIP_HOLDERS.add(self)

    def clear_caches(self) -> int:
        """Drop all holder-scoped CPU conditioning and vision caches; returns freed bytes."""
        with self._cache_lock:
            freed = int(self._cond_cache_bytes) + int(self._vision_cache_bytes)
            self._cond_cache.clear()
            self._cond_cache_bytes = 0
            self._vision_cache.clear()
            self._vision_cache_bytes = 0
            return freed

    def cache_ram_bytes(self) -> int:
        with self._cache_lock:
            return int(self._cond_cache_bytes) + int(self._vision_cache_bytes)

    def _caches_enabled(self) -> bool:
        return bool(self._real_path and self._ckpt_stat4 is not None)

    def compute_vision_cache_key(
        self,
        wrapped: Any,
        sub_tag: int | str,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        torch_mod: Any,
    ) -> tuple[Any, bytes] | None:
        """Build a CPU-only vision cache key and digest, stripping positional/keyword `device`."""
        if not self._caches_enabled():
            return None
        embed = args[0] if args else None
        extra_args = args[2:] if len(args) > 2 else ()
        filtered_kw = {k: v for k, v in kwargs.items() if k != "device"}
        h = hashlib.blake2b(digest_size=_CACHE_DIGEST_BYTES)
        cls_name = f"{type(wrapped).__module__}.{type(wrapped).__qualname__}"
        dt_str = str(getattr(wrapped, "dtype", None))
        meta = (cls_name, str(sub_tag), dt_str)
        if not _hash_value_into(h, meta, torch_mod, max_tensor_bytes=_VISION_CACHE_MAX_INPUT_BYTES):
            return None
        if not _hash_value_into(h, (embed, extra_args, filtered_kw), torch_mod, max_tensor_bytes=_VISION_CACHE_MAX_INPUT_BYTES):
            return None
        digest = h.digest()
        key = (self._real_path, self._ckpt_stat4, cls_name, str(sub_tag), dt_str, digest)
        return key, digest

    def lookup_vision_cache(self, key: Any, target_dev: Any, torch_mod: Any) -> tuple[bool, Any]:
        with self._cache_lock:
            entry = self._vision_cache.get(key)
            if entry is None:
                return False, None
            self._vision_cache.move_to_end(key)
            cpu_val, _nbytes = entry
        restored = _restore_tree_to_device(cpu_val, target_dev, torch_mod)
        return True, restored

    def store_vision_cache(self, key: Any, value: Any, torch_mod: Any) -> None:
        if not self._caches_enabled():
            return
        cpu_val, nbytes, ok = _clone_tree_to_cpu(value, torch_mod)
        if not ok or nbytes > _VISION_CACHE_MAX_BYTES:
            return
        with self._cache_lock:
            old = self._vision_cache.pop(key, None)
            if old is not None:
                self._vision_cache_bytes = max(0, self._vision_cache_bytes - int(old[1]))
            while self._vision_cache and (
                len(self._vision_cache) >= _VISION_CACHE_MAX_ENTRIES
                or (self._vision_cache_bytes + nbytes) > _VISION_CACHE_MAX_BYTES
            ):
                _ek, (_ev, eb) = self._vision_cache.popitem(last=False)
                self._vision_cache_bytes = max(0, self._vision_cache_bytes - int(eb))
            self._vision_cache[key] = (cpu_val, nbytes)
            self._vision_cache_bytes += nbytes

    def _in_sub_forward_cache(self) -> bool:
        active = getattr(_SUB_FORWARD_CACHE_TLS, "active_holders", None)
        return bool(active and active.get(id(self), 0) > 0)

    @contextlib.contextmanager
    def sub_forward_cache_scope(self):
        """Suppress direct holder.encode() _cond_cache read/write while _cached_sub_forward owns caching."""
        active = getattr(_SUB_FORWARD_CACHE_TLS, "active_holders", None)
        if active is None:
            active = {}
            _SUB_FORWARD_CACHE_TLS.active_holders = active
        key = id(self)
        active[key] = active.get(key, 0) + 1
        try:
            yield
        finally:
            rem = active.get(key, 0) - 1
            if rem <= 0:
                active.pop(key, None)
            else:
                active[key] = rem

    def compute_sub_forward_cache_key(self, payload: Any, torch_mod: Any) -> bytes | None:
        """Hash SD1ClipModel.forward(tokens) CPU inputs and submodule config with zero D2H copy."""
        if not self._caches_enabled():
            return None
        h = hashlib.blake2b(digest_size=_CACHE_DIGEST_BYTES)
        if not _hash_value_into(h, payload, torch_mod, max_tensor_bytes=_VISION_CACHE_MAX_INPUT_BYTES):
            return None
        return h.digest()

    def lookup_sub_forward_cache(self, digest: bytes, torch_mod: Any) -> tuple[bool, Any]:
        """Lookup cached SD1ClipModel.forward() output; returns independent non-inference clones on hit."""
        if self._closed or self._retire_when_idle:
            raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")
        with self._lock:
            attn_snap = int(self._attn_mode)
            sparse_snap = int(self._sparse_mode)
        key = ("sub_fwd", self._real_path, self._ckpt_stat4, attn_snap, sparse_snap, digest)
        with self._cache_lock:
            entry = self._cond_cache.get(key)
            if entry is None:
                return False, None
            self._cond_cache.move_to_end(key)
            cpu_tree, dev_tree, _mode_tag, _unused, _nbytes = entry
        return True, _restore_tree_with_devices(cpu_tree, dev_tree, torch_mod)

    def store_sub_forward_cache(self, digest: bytes, output: Any, torch_mod: Any) -> None:
        """Store SD1ClipModel.forward() output using the final post-encode attn/sparse mode."""
        if not self._caches_enabled():
            return
        cpu_tree, dev_tree, nbytes, ok = _clone_tree_to_cpu_with_devices(output, torch_mod)
        if not ok or nbytes > _COND_CACHE_MAX_BYTES:
            return
        with self._lock:
            attn_snap = int(self._attn_mode)
            sparse_snap = int(self._sparse_mode)
        key = ("sub_fwd", self._real_path, self._ckpt_stat4, attn_snap, sparse_snap, digest)
        with self._cache_lock:
            old = self._cond_cache.pop(key, None)
            if old is not None:
                self._cond_cache_bytes = max(0, self._cond_cache_bytes - int(old[4]))
            while self._cond_cache and (
                len(self._cond_cache) >= _COND_CACHE_MAX_ENTRIES
                or (self._cond_cache_bytes + nbytes) > _COND_CACHE_MAX_BYTES
            ):
                _ek, old_e = self._cond_cache.popitem(last=False)
                self._cond_cache_bytes = max(0, self._cond_cache_bytes - int(old_e[4]))
            self._cond_cache[key] = (cpu_tree, dev_tree, "sub_fwd", None, nbytes)
            self._cond_cache_bytes += nbytes

    def _begin_native_call(self, *, allow_none: bool = False, non_blocking: bool = False) -> Any:
        if non_blocking:
            if not self._lock.acquire(blocking=False):
                if allow_none:
                    return None
                raise RuntimeError("QuantFuncFastCLIP: clip handle is busy")
        else:
            self._lock.acquire()
        try:
            if self._closed or self._retire_when_idle or self.clip_handle is None:
                if allow_none:
                    return None
                raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")
            self._active_native_calls += 1
            tid = threading.get_ident()
            self._active_native_tids[tid] = self._active_native_tids.get(tid, 0) + 1
            return self.clip_handle
        finally:
            self._lock.release()

    def _end_native_call(self) -> None:
        enqueued = False
        with self._lock:
            if self._active_native_calls > 0:
                self._active_native_calls -= 1
            tid = threading.get_ident()
            tc = self._active_native_tids.get(tid, 0)
            if tc <= 1:
                self._active_native_tids.pop(tid, None)
            else:
                self._active_native_tids[tid] = tc - 1
            if self._active_native_calls == 0:
                self._idle_cond.notify_all()
                if (
                    self._retire_when_idle
                    and not self._closed
                    and self._encoding_depth == 0
                    and self._explicit_close_waiting <= 0
                ):
                    self._enqueue_raw_c_retirement_locked()
                    enqueued = True
        if enqueued:
            _cs._drain_deferred_raw_c_destroys()
        elif self._retire_when_idle and not self._closed and self._explicit_close_waiting <= 0:
            self.destroy_nonblocking()

    def _wait_other_native_calls_locked(self) -> None:
        tid = threading.get_ident()
        while self._active_native_calls > 0:
            own = self._active_native_tids.get(tid, 0)
            if self._active_native_calls <= own:
                break
            self._explicit_close_waiting += 1
            try:
                self._idle_cond.wait(timeout=0.05)
            finally:
                self._explicit_close_waiting = max(0, self._explicit_close_waiting - 1)

    def _enqueue_raw_c_retirement_locked(self) -> None:
        if self._closed or self._active_native_calls > 0 or self._encoding_depth > 0:
            return
        self._closed = True
        self._retired_for_reopen = False
        self._clear_scratch()
        self.clear_caches()
        handle = self.clip_handle
        self.clip_handle = None
        fin = getattr(self, "_fin", None)
        if fin is not None:
            try:
                fin.detach()
            except Exception:  # noqa: BLE001
                pass
        if handle is not None:
            _cs._enqueue_deferred_raw_c_destroy(self.lib, "qf_clip_destroy", handle)

    def destroy_nonblocking(self) -> None:
        """CWE-416-safe non-blocking retirement for GC/__del__ (Dekker store-before-trylock)."""
        if getattr(self, "_closed", False) or getattr(self, "clip_handle", None) is None:
            return
        self._retire_when_idle = True
        lock = getattr(self, "_lock", None)
        acquired = False
        if lock is not None:
            acquired = lock.acquire(blocking=False)
            if not acquired:
                return
        try:
            if (
                getattr(self, "_closed", False)
                or getattr(self, "_active_native_calls", 0) > 0
                or getattr(self, "_encoding_depth", 0) > 0
            ):
                return
            self._enqueue_raw_c_retirement_locked()
        finally:
            if acquired and lock is not None:
                lock.release()

    def __del__(self, _sys: Any = sys) -> None:
        try:
            sys_mod = getattr(self, "_sys", None)
            if sys_mod is None or _sys is None:
                return
            is_fin = getattr(sys_mod, "is_finalizing", None)
            if callable(is_fin) and is_fin():
                return
            self.destroy_nonblocking()
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _flush_cuda_cache(torch_mod: Any) -> None:
        empty_fn = getattr(getattr(torch_mod, "cuda", None), "empty_cache", None)
        if callable(empty_fn):
            try:
                empty_fn()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _tensor_nbytes(tensor: Any) -> int:
        if tensor is None:
            return 0
        try:
            return int(tensor.numel()) * int(tensor.element_size())
        except Exception:  # noqa: BLE001
            return 0

    def _ensure_downstream_output_headroom(self, torch_mod: Any, res_out: Any, res_pooled: Any) -> None:
        """Guarantee headroom for upstream ComfyUI CUDA torch.cat() without touching ample-VRAM GPUs."""
        if (
            self.unload_after_encode
            or res_out is None
            or getattr(getattr(res_out, "device", None), "type", None) != "cuda"
        ):
            return
        out_bytes = self._tensor_nbytes(res_out) + self._tensor_nbytes(res_pooled)
        if out_bytes <= 0:
            return
        mem_info_fn = getattr(getattr(torch_mod, "cuda", None), "mem_get_info", None)
        if not callable(mem_info_fn):
            return

        def _read_free() -> int | None:
            try:
                free_b, _total_b = mem_info_fn(res_out.device)
                return int(free_b)
            except Exception:  # noqa: BLE001
                return None

        free_bytes = _read_free()
        if free_bytes is None:
            return
        min_free = out_bytes * _DOWNSTREAM_CAT_HEADROOM_FACTOR
        if free_bytes >= min_free:
            return
        self._clear_scratch()
        self._flush_cuda_cache(torch_mod)
        free_after_cache = _read_free()
        if free_after_cache is None or free_after_cache >= min_free:
            return
        _pc._LOG.info(
            "QuantFuncFastCLIP: low CUDA headroom before downstream cat "
            "(free=%.1f MiB < need=%.1f MiB for out=%.1f MiB); unloading FastCLIP weights.",
            free_after_cache / (1024.0 * 1024.0),
            min_free / (1024.0 * 1024.0),
            out_bytes / (1024.0 * 1024.0),
        )
        try:
            self.unload_vram(_defer_retire=True, _clear_scratch=True)
        except Exception as exc:  # noqa: BLE001
            _pc._LOG.warning("QuantFuncFastCLIP: headroom unload_vram failed: %s", exc)
        self._flush_cuda_cache(torch_mod)
        free_after = _read_free()
        if free_after is not None and free_after >= min_free:
            return
        if free_after is not None:
            _qfe._run_holder_post_unload_cb(self, log_obj=_pc._LOG, context="headroom aux offload")  # noqa: SLF001
            self._flush_cuda_cache(torch_mod)

    def _reclaim_for_oom(self, torch_mod: Any, *, clear_scratch: bool) -> None:
        """Release FastCLIP resident weights, aux offload state, and cached CUDA blocks after OOM."""
        if clear_scratch:
            self._clear_scratch()
        try:
            self.unload_vram(_defer_retire=True, _clear_scratch=clear_scratch)
        except Exception as exc:  # noqa: BLE001
            _pc._LOG.warning("QuantFuncFastCLIP: unload_vram after OOM failed: %s", exc)
        _qfe._run_holder_post_unload_cb(self, log_obj=_pc._LOG, context="aux offload after OOM")  # noqa: SLF001
        self._flush_cuda_cache(torch_mod)

    def _alloc_scratch_buf_oom_safe(
        self, torch_mod: Any, shape: tuple[int, ...], dtype: Any, run_dev: Any
    ) -> Any:
        """Allocate a scratch buffer on run_dev, reclaiming FastCLIP VRAM once on OOM."""
        try:
            with _pc._non_inference_ctx(torch_mod):
                return torch_mod.empty(shape, dtype=dtype, device=run_dev)
        except BaseException as exc:
            if not _qfe.is_oom_exception(exc):
                raise
            _pc._LOG.warning(
                "QuantFuncFastCLIP: scratch alloc OOM for shape=%s dtype=%s; unloading weights and retrying once.",
                tuple(int(d) for d in shape),
                dtype,
            )
            self._reclaim_for_oom(torch_mod, clear_scratch=True)
            with _pc._non_inference_ctx(torch_mod):
                return torch_mod.empty(shape, dtype=dtype, device=run_dev)

    @staticmethod
    def _build_clip_output_tensor(
        src_buf: Any,
        *,
        out_shape: tuple[int, ...],
        target_dt: Any,
        target_dev: Any,
        all_pad: bool,
        bsz: int,
        seq_len: int,
        s_eff: int,
        hidden_sz: int,
        torch_mod: Any,
    ) -> Any:
        if all_pad:
            return torch_mod.zeros(out_shape, dtype=target_dt, device=target_dev)
        if 0 < s_eff < seq_len:
            if src_buf.ndim == 4:
                num_taps_out = int(src_buf.shape[1])
                valid_flat_elems = bsz * num_taps_out * s_eff * hidden_sz
                valid_slice = (
                    src_buf.view(-1)[:valid_flat_elems]
                    .view(bsz, num_taps_out, s_eff, hidden_sz)
                    .to(device=target_dev, dtype=target_dt)
                )
                out = torch_mod.zeros(out_shape, dtype=target_dt, device=target_dev)
                out[:, :, :s_eff, :] = valid_slice
                return out
            valid_flat_elems = bsz * s_eff * hidden_sz
            valid_slice = (
                src_buf.view(-1)[:valid_flat_elems]
                .view(bsz, s_eff, hidden_sz)
                .to(device=target_dev, dtype=target_dt)
            )
            out = torch_mod.zeros(out_shape, dtype=target_dt, device=target_dev)
            out[:, :s_eff, :] = valid_slice
            return out
        return src_buf.to(device=target_dev, dtype=target_dt)

    def _materialize_clip_output(
        self,
        src_ref: list[Any],
        *,
        scratch_attr: str,
        scratch_key_attr: str,
        out_shape: tuple[int, ...],
        target_dt: Any,
        run_dev: Any,
        all_pad: bool,
        bsz: int,
        seq_len: int,
        s_eff: int,
        hidden_sz: int,
        torch_mod: Any,
    ) -> Any:
        """Zero-copy ownership transfer for full-length same-dtype buffers; Tier-1/Tier-2 OOM-safe otherwise."""
        run_dev_obj = torch_mod.device(run_dev) if isinstance(run_dev, str) else run_dev
        src_buf = src_ref[0]
        if (
            not (0 < s_eff < seq_len)
            and getattr(src_buf, "dtype", None) == target_dt
            and getattr(src_buf, "device", None) == run_dev_obj
        ):
            if all_pad:
                src_buf.zero_()
            setattr(self, scratch_attr, None)
            setattr(self, scratch_key_attr, None)
            src_ref.clear()
            return src_buf

        for attempt in (0, 1):
            try:
                res = self._build_clip_output_tensor(
                    src_buf,
                    out_shape=out_shape,
                    target_dt=target_dt,
                    target_dev=run_dev,
                    all_pad=all_pad,
                    bsz=bsz,
                    seq_len=seq_len,
                    s_eff=s_eff,
                    hidden_sz=hidden_sz,
                    torch_mod=torch_mod,
                )
                if int(res.data_ptr()) == int(src_buf.data_ptr()):
                    setattr(self, scratch_attr, None)
                    setattr(self, scratch_key_attr, None)
                src_ref.clear()
                return res
            except BaseException as exc:
                if not _qfe.is_oom_exception(exc):
                    raise
                if attempt == 0:
                    _pc._LOG.warning(
                        "QuantFuncFastCLIP: output materialize OOM for shape=%s dtype=%s; Tier-1 unloading weights and retrying.",
                        tuple(int(d) for d in out_shape),
                        target_dt,
                    )
                    self._reclaim_for_oom(torch_mod, clear_scratch=False)
                else:
                    _pc._LOG.warning(
                        "QuantFuncFastCLIP: output materialize OOM persisted after unload; Tier-2 staging via CPU."
                    )

        cpu_out = self._build_clip_output_tensor(
            src_buf,
            out_shape=out_shape,
            target_dt=target_dt,
            target_dev="cpu",
            all_pad=all_pad,
            bsz=bsz,
            seq_len=seq_len,
            s_eff=s_eff,
            hidden_sz=hidden_sz,
            torch_mod=torch_mod,
        )
        # Drop every reference to src_buf before empty_cache so CUDA immediately reclaims the buffer.
        self._clear_scratch()
        src_ref.clear()
        del src_buf
        self._flush_cuda_cache(torch_mod)
        try:
            return cpu_out.to(device=run_dev)
        except BaseException as exc2:
            if not _qfe.is_oom_exception(exc2):
                raise
            _pc._LOG.warning(
                "QuantFuncFastCLIP: unable to move staged output back to %s (OOM); returning CPU tensor.",
                run_dev,
            )
            return cpu_out

    def _clear_scratch(self) -> None:
        with self._lock:
            self._scratch_out_buf = None
            self._scratch_out_key = None
            self._scratch_pooled_buf = None
            self._scratch_pooled_key = None

    def resident_vram_bytes(self, *, non_blocking: bool = False) -> int:
        res_fn = getattr(self.lib, "qf_clip_resident_vram_bytes", None)
        if not callable(res_fn):
            return 0
        clip_h = self._begin_native_call(allow_none=True, non_blocking=non_blocking)
        if clip_h is None:
            return 0
        try:
            out_bytes = _cabi.c_uint64(0)
            st = int(res_fn(clip_h, _cabi.byref(out_bytes)))
        finally:
            self._end_native_call()
        if st != _qf_capi.QF_OK:
            return 0
        return int(out_bytes.value)

    def unload_vram(
        self,
        *,
        non_blocking: bool = False,
        _defer_retire: bool = False,
        _clear_scratch: bool = True,
    ) -> int:
        if non_blocking:
            if not self._lock.acquire(blocking=False):
                return 0
        else:
            self._lock.acquire()
        try:
            if self._encoding_depth > 0 or self._active_native_calls > 0:
                return 0
            if _clear_scratch:
                self._clear_scratch()
            if self._closed or self._retire_when_idle or self.clip_handle is None:
                return 0
            freed = _cabi.c_uint64(0)
            st = int(self.lib.qf_clip_unload_vram(self.clip_handle, _cabi.byref(freed)))
            if st != _qf_capi.QF_OK:
                raise _qfe.make_status_runtime_error(
                    _pc._format_diag(self.lib, "QuantFuncFastCLIP: qf_clip_unload_vram failed", st), st
                )
            return int(freed.value)
        finally:
            self._lock.release()
            if (
                not _defer_retire
                and self._retire_when_idle
                and not self._closed
                and self._encoding_depth == 0
                and self._active_native_calls == 0
            ):
                self.destroy_nonblocking()
                _cs._drain_deferred_raw_c_destroys()

    def _can_reopen(self) -> bool:
        return bool(
            self._real_path
            and self._cfg_snapshot is not None
            and self.lib is not None
            and not self._retire_when_idle
            and not self._closed
        )

    def _estimated_weight_bytes(self) -> int:
        path = self._real_path
        if not path:
            return 0
        try:
            file_bytes = int(os.path.getsize(path))
        except OSError:
            return 0
        if file_bytes <= 0:
            return 0
        info_bytes = max(0, int(getattr(self.info, "estimated_weight_bytes", 0) or 0))
        return max(file_bytes, info_bytes)

    def should_retire_on_idle_unload(self) -> bool:
        """Return True when idle offload should retire the native handle (preserving caches) to avoid host RAM spill."""
        if not self._can_reopen():
            return False
        raw_env = os.environ.get(_IDLE_RETIRE_ENV)
        if raw_env is not None:
            mode = raw_env.strip().lower()
            if mode in _FALSY_ENV_VALUES:
                return False
            if mode in _TRUTHY_ENV_VALUES:
                return True
        est_weight_bytes = self._estimated_weight_bytes()
        if est_weight_bytes <= 0:
            return False
        total_ram, avail_ram = _query_host_ram_bytes()
        if total_ram > 0:
            avail_ram = max(0, avail_ram)
            avail_floor = max(int(total_ram * _IDLE_RETIRE_AVAIL_FRAC), _IDLE_RETIRE_AVAIL_MIN_BYTES)
            headroom_floor = max(int(total_ram * _IDLE_RETIRE_HEADROOM_FRAC), _IDLE_RETIRE_HEADROOM_MIN_BYTES)
            return (
                avail_ram < avail_floor
                or est_weight_bytes >= avail_ram // 2
                or (avail_ram - est_weight_bytes) < headroom_floor
            )
        return est_weight_bytes >= _IDLE_RETIRE_UNKNOWN_RAM_THRESHOLD_BYTES

    def retire_for_full_unload(
        self,
        *,
        non_blocking: bool = False,
        preserve_caches: bool = False,
    ) -> bool:
        """Destroy native clip handle with zero D2H; clears caches unless preserve_caches=True and reopenable."""
        if not self._lock.acquire(blocking=not non_blocking):
            return False
        handle = None
        lib = None
        keep_in_live_set = False
        try:
            if self._encoding_depth > 0 or self._active_native_calls > 0:
                return False
            self._clear_scratch()
            can_reopen = self._can_reopen()
            if not (preserve_caches and can_reopen):
                self.clear_caches()
            if self.clip_handle is None:
                return False
            fin = getattr(self, "_fin", None)
            if fin is not None:
                try:
                    fin.detach()
                except Exception:  # noqa: BLE001
                    pass
            handle = self.clip_handle
            lib = self.lib
            self.clip_handle = None
            if can_reopen:
                self._retired_for_reopen = True
                self._closed = False
                keep_in_live_set = bool(preserve_caches)
            else:
                self._retired_for_reopen = False
                self._closed = True
        finally:
            self._lock.release()
        if not keep_in_live_set:
            with _pc._LIVE_CLIP_HOLDERS_LOCK:
                _pc._LIVE_CLIP_HOLDERS.discard(self)
        else:
            _pc._LOG.info(
                "QuantFuncFastCLIP: retired native handle to relieve host RAM pressure "
                "(preserving %d bytes of CPU caches; lazy reopen on cache miss).",
                self.cache_ram_bytes(),
            )
        if handle is not None:
            _destroy_clip_handle(lib, handle)
        _cs._drain_deferred_raw_c_destroys()
        return True

    def _ensure_handle_open(self) -> None:
        """Double-checked lock lazy reopen after retire_for_full_unload(); retryable on transient create failure."""
        with self._lock:
            if self._closed or self._retire_when_idle:
                raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")
            if self.clip_handle is not None:
                return
            if not self._retired_for_reopen or not self._real_path or self._cfg_snapshot is None or self.lib is None:
                raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")
            real_path = self._real_path
            cfg_snap = dict(self._cfg_snapshot)
            eff_attn_mode = int(self._attn_mode)
            sparse_mode = int(self._sparse_mode)
            graph_mode = int(self._graph_mode)
            vram_budget_mb = int(self._vram_budget_mb)
            dev_id = int(self.device_id)
            lib = self.lib
            info = self.info

        try:
            import comfy.model_management as cmm  # noqa: PLC0415
            import torch as _torch  # noqa: PLC0415

            if _torch.cuda.is_available():
                lim = _pc._clip_limits()
                load_dev = _torch.device("cuda", dev_id)
                est_bytes = max(0, int(getattr(info, "estimated_weight_bytes", 0) or 0))
                if vram_budget_mb > 0:
                    budget_bytes = vram_budget_mb * int(lim.mib_bytes)
                    target_bytes = min(est_bytes, budget_bytes) if est_bytes > 0 else budget_bytes
                else:
                    target_bytes = est_bytes
                if target_bytes > 0:
                    with _qfe.active_stage_patchers(self):
                        cmm.free_memory(target_bytes, load_dev)
        except Exception as exc:  # noqa: BLE001
            _pc._LOG.debug("QuantFuncFastCLIP: lazy-reopen pre-create free_memory skipped: %s", exc)

        cfg = _pc._build_clip_config(
            device_id=dev_id,
            attn_backend=cfg_snap.get("attn_backend", "auto"),
            sparse_attn=cfg_snap.get("sparse_attn", "off"),
            vram_budget_mb=vram_budget_mb,
            enable_cuda_graph=cfg_snap.get("enable_cuda_graph", "auto"),
            arch_hint=int(cfg_snap.get("arch_hint", 0) or 0),
            config_json_bytes=cfg_snap.get("config_json_bytes"),
        )
        cfg.attn_mode = eff_attn_mode
        cfg.sparse_mode = sparse_mode
        cfg.graph_mode = graph_mode
        cfg.vram_budget_mb = vram_budget_mb
        _qfe._sync_native_auth_config(lib, device_id=max(0, dev_id))  # noqa: SLF001
        new_handle = _cabi.c_void_p()
        st_crt = int(lib.qf_clip_create(real_path.encode("utf-8"), _cabi.byref(cfg), _cabi.byref(new_handle)))
        diag_crt = ""
        if st_crt != _qf_capi.QF_OK and st_crt != _qf_capi.QF_ERR_AUTH:
            diag_crt = _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_create failed", st_crt)
            if eff_attn_mode == _qf_capi.QF_CLIP_ATTN_INT8 and _pc._is_unsupported_int8_attn_diag(st_crt, diag_crt):
                eff_attn_mode = _qf_capi.QF_CLIP_ATTN_AUTO
                cfg.attn_mode = eff_attn_mode
                new_handle = _cabi.c_void_p()
                st_crt = int(lib.qf_clip_create(real_path.encode("utf-8"), _cabi.byref(cfg), _cabi.byref(new_handle)))
                diag_crt = (
                    _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_create failed", st_crt)
                    if st_crt != _qf_capi.QF_OK and st_crt != _qf_capi.QF_ERR_AUTH
                    else ""
                )
        if st_crt == _qf_capi.QF_ERR_AUTH:
            raise RuntimeError(
                _qfe._format_license_auth_error(  # noqa: SLF001
                    _qfe.last_err(lib),
                    f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                    emit_event=True,
                )
            )
        if st_crt == _qf_capi.QF_ERR_UNSUPPORTED:
            raw_crt_err = _qfe.last_err(lib)
            if "K_SM120_USE_NVFP4" in diag_crt or "K_SM120_USE_NVFP4" in str(raw_crt_err or ""):
                raise RuntimeError(
                    _qfe._format_license_auth_error(  # noqa: SLF001
                        raw_crt_err or diag_crt,
                        f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                        emit_event=True,
                    )
                )
        if st_crt != _qf_capi.QF_OK or not new_handle.value:
            raise _qfe.make_status_runtime_error(
                diag_crt or _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_create failed", st_crt),
                st_crt,
            )

        discard_handle = None
        should_raise_closed = False
        with self._lock:
            if self._closed or self._retire_when_idle:
                discard_handle = new_handle.value
                should_raise_closed = True
            elif self.clip_handle is not None:
                discard_handle = new_handle.value
            else:
                self.clip_handle = new_handle.value
                self._attn_mode = eff_attn_mode
                self._retired_for_reopen = False
                self._fin = weakref.finalize(
                    self,
                    _enqueue_clip_handle_finalizer,
                    lib,
                    _cs._raw_ptr_to_deferred_token(new_handle.value),
                )
                with _pc._LIVE_CLIP_HOLDERS_LOCK:
                    _pc._LIVE_CLIP_HOLDERS.add(self)
        if discard_handle is not None:
            _destroy_clip_handle(lib, discard_handle)
        if should_raise_closed:
            raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")

    def close(self) -> None:
        handle = None
        lib = None
        with self._lock:
            if self._closed:
                self._clear_scratch()
                self.clear_caches()
                return
            self._retire_when_idle = True
            self._wait_other_native_calls_locked()
            if self._closed or self._active_native_calls > 0:
                self._clear_scratch()
                self.clear_caches()
                return
            self._closed = True
            self._retired_for_reopen = False
            self._clear_scratch()
            self.clear_caches()
            fin = getattr(self, "_fin", None)
            if fin is not None:
                try:
                    fin.detach()
                except Exception:  # noqa: BLE001
                    pass
            handle = self.clip_handle
            lib = self.lib
            self.clip_handle = None
        if handle is not None:
            _destroy_clip_handle(lib, handle)
        with _pc._LIVE_CLIP_HOLDERS_LOCK:
            _pc._LIVE_CLIP_HOLDERS.discard(self)
        _cs._drain_deferred_raw_c_destroys()

    def close_if_idle(self, *, non_blocking: bool = True) -> bool:
        """Atomically close the clip handle under self._lock only when no encode() or native call is active."""
        if non_blocking:
            if not self._lock.acquire(blocking=False):
                return False
        else:
            self._lock.acquire()
        handle = None
        lib = None
        try:
            if self._encoding_depth > 0 or self._active_native_calls > 0:
                return False
            if self._closed:
                self._clear_scratch()
                self.clear_caches()
                return True
            self._retire_when_idle = True
            self._closed = True
            self._retired_for_reopen = False
            self._clear_scratch()
            self.clear_caches()
            fin = getattr(self, "_fin", None)
            if fin is not None:
                try:
                    fin.detach()
                except Exception:  # noqa: BLE001
                    pass
            handle = self.clip_handle
            lib = self.lib
            self.clip_handle = None
        finally:
            self._lock.release()
        if handle is not None:
            _destroy_clip_handle(lib, handle)
        with _pc._LIVE_CLIP_HOLDERS_LOCK:
            _pc._LIVE_CLIP_HOLDERS.discard(self)
        _cs._drain_deferred_raw_c_destroys()
        return True

    def encode(
        self,
        *,
        input_ids_host: Any | None = None,
        inputs_embeds_dev: Any | None = None,
        attention_mask_host: Any | None = None,
        position_ids_host: Any | None = None,
        visual_pos_mask_host: Any | None = None,
        deepstack_embeds_dev: list[Any] | None = None,
        intermediate_output: Any = None,
        final_layer_norm_intermediate: bool = True,
        return_pooled: bool = False,
        force_dense: bool = False,
        truncate_right_pad: bool = False,
        out_fp32: bool = False,
        execution_device: Any = None,
        out_dtype: Any = None,
        torch_mod: Any = None,
    ) -> tuple[Any, Any, Any]:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        if self._closed or self._retire_when_idle or (self.clip_handle is None and not self._retired_for_reopen):
            raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")
        if (input_ids_host is None) == (inputs_embeds_dev is None):
            raise ValueError("QuantFuncFastCLIP: encode requires exactly one of input_ids_host or inputs_embeds_dev")

        requires_dev_ptrs = isinstance(self.lib, _cabi.CDLL) or bool(getattr(self.lib, "_qf_requires_device_ptrs", False))
        if execution_device is not None:
            run_dev = execution_device
            if requires_dev_ptrs:
                dev_idx = 0 if getattr(run_dev, "index", None) is None else int(run_dev.index)
                if getattr(run_dev, "type", None) != "cuda" or dev_idx != int(self.device_id):
                    raise ValueError(
                        f"QuantFuncFastCLIP: execution_device must target cuda:{self.device_id}, got {run_dev!r}"
                    )
        elif requires_dev_ptrs:
            if not torch_mod.cuda.is_available():
                raise RuntimeError("QuantFuncFastCLIP: CUDA device pointers required, but CUDA is unavailable")
            run_dev = torch_mod.device("cuda", self.device_id)
        else:
            run_dev = torch_mod.device("cpu")
        if getattr(run_dev, "type", None) == "cuda" and getattr(run_dev, "index", None) is None:
            norm_idx = (
                int(self.device_id)
                if requires_dev_ptrs
                else (
                    int(torch_mod.cuda.current_device())
                    if hasattr(torch_mod, "cuda") and callable(getattr(torch_mod.cuda, "current_device", None))
                    else 0
                )
            )
            run_dev = torch_mod.device("cuda", norm_idx)

        hidden_sz = int(self.info.hidden_size)
        num_layers = int(self.info.num_layers)
        if input_ids_host is not None:
            ids_cpu = input_ids_host.to(device="cpu", dtype=torch_mod.int32).contiguous()
            if ids_cpu.ndim != 2 or int(ids_cpu.shape[0]) <= 0 or int(ids_cpu.shape[1]) <= 0:
                raise ValueError(f"QuantFuncFastCLIP: input_ids must be non-empty 2D [B, S], got {tuple(ids_cpu.shape)}")
            bsz, seq_len = int(ids_cpu.shape[0]), int(ids_cpu.shape[1])
            emb_dev = None
        else:
            if (
                inputs_embeds_dev.ndim != 3
                or int(inputs_embeds_dev.shape[0]) <= 0
                or int(inputs_embeds_dev.shape[1]) <= 0
                or int(inputs_embeds_dev.shape[2]) != hidden_sz
            ):
                raise ValueError(
                    f"QuantFuncFastCLIP: inputs_embeds must be [B, S, {hidden_sz}], got {tuple(inputs_embeds_dev.shape)}"
                )
            bsz, seq_len = int(inputs_embeds_dev.shape[0]), int(inputs_embeds_dev.shape[1])
            emb_dev = None
            ids_cpu = None
        flags = 0
        if final_layer_norm_intermediate:
            flags |= _qf_capi.QF_CLIP_FLAG_FINAL_NORM_TAPS
        if out_fp32:
            flags |= _qf_capi.QF_CLIP_FLAG_OUTPUT_FP32
        if return_pooled:
            flags |= _qf_capi.QF_CLIP_FLAG_RETURN_POOLED
        if force_dense:
            flags |= _qf_capi.QF_CLIP_FLAG_FORCE_DENSE
        if truncate_right_pad:
            flags |= _qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD

        tap_layers: list[int] = []
        single_int_pre_norm = 0
        want_stack = False
        want_single_tap = False
        if isinstance(intermediate_output, list):
            tap_layers = [int(x) for x in intermediate_output]
            want_stack = True
        elif intermediate_output == "all":
            flags |= _qf_capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK
            want_stack = True
        elif isinstance(intermediate_output, int) and not isinstance(intermediate_output, bool):
            idx = int(intermediate_output)
            if idx < 0:
                idx = num_layers + idx
            tap_layers = [idx]
            single_int_pre_norm = 1
            want_single_tap = True

        mask_cpu = None
        if attention_mask_host is not None:
            mask_cpu = attention_mask_host.to(device="cpu", dtype=torch_mod.int32).contiguous()
            if mask_cpu.ndim not in (1, 2) or int(mask_cpu.numel()) < bsz * seq_len or (
                mask_cpu.ndim == 2 and tuple(int(d) for d in mask_cpu.shape) != (bsz, seq_len)
            ):
                raise ValueError(
                    f"QuantFuncFastCLIP: attention_mask must cover ({bsz}, {seq_len}), got {tuple(mask_cpu.shape)}"
                )

        pos_cpu = None
        if position_ids_host is not None:
            pos_cpu = position_ids_host.to(device="cpu", dtype=torch_mod.int32).contiguous()
            if pos_cpu.ndim == 3:
                if tuple(int(d) for d in pos_cpu.shape) != (3, bsz, seq_len):
                    raise ValueError(
                        f"QuantFuncFastCLIP: 3D position_ids must be (3, {bsz}, {seq_len}), got {tuple(pos_cpu.shape)}"
                    )
                flags |= _qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D
            elif pos_cpu.ndim == 2:
                if int(pos_cpu.shape[0]) != bsz or int(pos_cpu.shape[1]) < seq_len:
                    raise ValueError(
                        f"QuantFuncFastCLIP: position_ids must cover ({bsz}, {seq_len}), got {tuple(pos_cpu.shape)}"
                    )
            elif pos_cpu.ndim == 1:
                if bsz != 1 or int(pos_cpu.numel()) < seq_len:
                    raise ValueError(
                        f"QuantFuncFastCLIP: 1D position_ids must cover ({bsz}, {seq_len}), got {tuple(pos_cpu.shape)}"
                    )
            else:
                raise ValueError(f"QuantFuncFastCLIP: invalid position_ids ndim {pos_cpu.ndim}")

        vis_mask_cpu = None
        num_visual_tokens = 0
        if visual_pos_mask_host is not None:
            vis_mask_cpu = visual_pos_mask_host.to(device="cpu", dtype=torch_mod.uint8).contiguous()
            if vis_mask_cpu.ndim not in (1, 2) or int(vis_mask_cpu.numel()) < bsz * seq_len or (
                vis_mask_cpu.ndim == 2 and tuple(int(d) for d in vis_mask_cpu.shape) != (bsz, seq_len)
            ):
                raise ValueError(
                    f"QuantFuncFastCLIP: visual_pos_mask must cover ({bsz}, {seq_len}), got {tuple(vis_mask_cpu.shape)}"
                )
            num_visual_tokens = int((vis_mask_cpu != 0).sum().item())

        ds_tensors: list[Any] = []
        ds_ptr_arr = None
        if deepstack_embeds_dev:
            if vis_mask_cpu is None:
                raise ValueError("QuantFuncFastCLIP: deepstack_embeds requires visual_pos_mask")
            for dt_t in deepstack_embeds_dev:
                if dt_t.ndim != 2 or int(dt_t.shape[0]) != num_visual_tokens or int(dt_t.shape[1]) != hidden_sz:
                    raise ValueError(
                        f"QuantFuncFastCLIP: deepstack tensor must be ({num_visual_tokens}, {hidden_sz}), got {tuple(dt_t.shape)}"
                    )

        tap_arr = (_cabi.c_int32 * len(tap_layers))(*tap_layers) if tap_layers else None

        target_dt = out_dtype if out_dtype is not None else torch_mod.float32

        # Build zero-D2H conditioning cache digest for direct CPU inputs (multimodal workflows cache at SD1ClipModel.forward).
        cond_digest: bytes | None = None
        if self._caches_enabled() and not self._in_sub_forward_cache():
            orig_aux_on_cuda = any(
                getattr(t, "is_cuda", False)
                for t in (input_ids_host, attention_mask_host, position_ids_host, visual_pos_mask_host)
                if t is not None
            )
            if not orig_aux_on_cuda:
                ch = hashlib.blake2b(digest_size=_CACHE_DIGEST_BYTES)
                meta_tuple = (
                    tuple(tap_layers),
                    bool(want_stack),
                    bool(want_single_tap),
                    int(single_int_pre_norm),
                    intermediate_output == "all",
                    bool(final_layer_norm_intermediate),
                    bool(truncate_right_pad),
                    bool(out_fp32),
                    bool(return_pooled),
                    bool(force_dense),
                    str(target_dt),
                )
                key_ok = _hash_value_into(ch, meta_tuple, torch_mod, max_tensor_bytes=_COND_CACHE_MAX_BYTES)
                if key_ok:
                    key_ok = _hash_value_into(
                        ch,
                        (mask_cpu, pos_cpu, vis_mask_cpu),
                        torch_mod,
                        max_tensor_bytes=_COND_CACHE_MAX_BYTES,
                    )
                if key_ok:
                    if ids_cpu is not None:
                        key_ok = _hash_value_into(ch, (b"ids", ids_cpu), torch_mod, max_tensor_bytes=_COND_CACHE_MAX_BYTES)
                    elif (
                        inputs_embeds_dev is not None
                        and (getattr(inputs_embeds_dev, "is_cuda", False) or any(getattr(t, "is_cuda", False) for t in (deepstack_embeds_dev or ())))
                    ):
                        # Direct holder.encode() with CUDA embeds bypasses cache cleanly (zero D2H stall, zero false hit).
                        key_ok = False
                    else:
                        key_ok = _hash_value_into(
                            ch,
                            (b"emb_cpu", inputs_embeds_dev, list(deepstack_embeds_dev) if deepstack_embeds_dev else ()),
                            torch_mod,
                            max_tensor_bytes=_COND_CACHE_MAX_BYTES,
                        )
                if key_ok:
                    cond_digest = ch.digest()

        if cond_digest is not None:
            with self._lock:
                attn_snapshot = int(self._attn_mode)
                sparse_snapshot = int(self._sparse_mode)
            cond_lookup_key = (self._real_path, self._ckpt_stat4, attn_snapshot, sparse_snapshot, cond_digest)
            with self._cache_lock:
                cached = self._cond_cache.get(cond_lookup_key)
                if cached is not None:
                    self._cond_cache.move_to_end(cond_lookup_key)
            if cached is not None:
                c_out_cpu, c_pooled_cpu, c_want_stack, c_want_single, _c_bytes = cached
                res_out = _restore_tree_to_device(c_out_cpu, run_dev, torch_mod)
                res_pooled = (
                    _restore_tree_to_device(c_pooled_cpu, run_dev, torch_mod) if c_pooled_cpu is not None else None
                )
                if c_want_stack:
                    return res_out[:, -1, :, :] if res_out.ndim == 4 else res_out, res_out, res_pooled
                if c_want_single:
                    tapped = res_out[:, 0, :, :] if res_out.ndim == 4 else res_out
                    return tapped, tapped, res_pooled
                return res_out, None, res_pooled

        if self.clip_handle is None:
            self._ensure_handle_open()

        if inputs_embeds_dev is not None:
            act_dt = _pc._qf_dtype_to_torch(int(self.info.act_dtype), torch_mod)
            emb_dev = inputs_embeds_dev.to(device=run_dev, dtype=act_dt).contiguous()
        if deepstack_embeds_dev:
            act_dt = _pc._qf_dtype_to_torch(int(self.info.act_dtype), torch_mod)
            ds_tensors = [t.to(device=run_dev, dtype=act_dt).contiguous() for t in deepstack_embeds_dev]
            ds_ptr_arr = (_cabi.c_void_p * len(ds_tensors))(*[int(t.data_ptr()) for t in ds_tensors])

        buf_dtype = torch_mod.float32 if out_fp32 else _pc._qf_dtype_to_torch(int(self.info.act_dtype), torch_mod)
        if flags & _qf_capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK:
            out_shape: tuple[int, ...] = (bsz, num_layers + 1, seq_len, hidden_sz)
        elif tap_layers:
            out_shape = (bsz, len(tap_layers), seq_len, hidden_sz)
        else:
            out_shape = (bsz, seq_len, hidden_sz)

        self._lock.acquire()
        try:
            if self._closed or self._retire_when_idle or self.clip_handle is None:
                raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")
            out_key = (out_shape, buf_dtype, str(run_dev))
            if (
                self._scratch_out_buf is None
                or self._scratch_out_key != out_key
                or getattr(self._scratch_out_buf, "device", None) != run_dev
            ):
                self._scratch_out_buf = None
                self._scratch_out_key = None
                self._scratch_out_buf = self._alloc_scratch_buf_oom_safe(torch_mod, out_shape, buf_dtype, run_dev)
                self._scratch_out_key = out_key
            out_buf = self._scratch_out_buf

            pooled_buf = None
            if return_pooled:
                pooled_shape = (bsz, hidden_sz)
                pooled_key = (pooled_shape, buf_dtype, str(run_dev))
                if (
                    self._scratch_pooled_buf is None
                    or self._scratch_pooled_key != pooled_key
                    or getattr(self._scratch_pooled_buf, "device", None) != run_dev
                ):
                    self._scratch_pooled_buf = None
                    self._scratch_pooled_key = None
                    self._scratch_pooled_buf = self._alloc_scratch_buf_oom_safe(
                        torch_mod, pooled_shape, buf_dtype, run_dev
                    )
                    self._scratch_pooled_key = pooled_key
                pooled_buf = self._scratch_pooled_buf

            ep = _qf_capi.QFClipEncodeParams()
            ep.struct_size = _cabi.sizeof(_qf_capi.QFClipEncodeParams)
            ep.flags = int(flags)
            ep.batch_size = int(bsz)
            ep.seq_len = int(seq_len)
            ep.input_ids_host = (
                _cabi.cast(int(ids_cpu.data_ptr()), _cabi.POINTER(_cabi.c_int32)) if ids_cpu is not None else None
            )
            ep.inputs_embeds_dev = int(emb_dev.data_ptr()) if emb_dev is not None else None
            ep.inputs_embeds_dtype = int(self.info.act_dtype) if emb_dev is not None else 0
            ep.attention_mask_host = (
                _cabi.cast(int(mask_cpu.data_ptr()), _cabi.POINTER(_cabi.c_int32)) if mask_cpu is not None else None
            )
            ep.position_ids_host = (
                _cabi.cast(int(pos_cpu.data_ptr()), _cabi.POINTER(_cabi.c_int32)) if pos_cpu is not None else None
            )
            ep.visual_pos_mask_host = (
                _cabi.cast(int(vis_mask_cpu.data_ptr()), _cabi.POINTER(_cabi.c_uint8))
                if vis_mask_cpu is not None
                else None
            )
            ep.deepstack_embeds_dev = ds_ptr_arr
            ep.num_deepstack = len(ds_tensors)
            ep.num_visual_tokens = int(num_visual_tokens)
            ep.tap_layers_host = tap_arr
            ep.num_taps = len(tap_layers)
            ep.single_int_pre_norm = int(single_int_pre_norm)
            ep.out_hidden_dev = int(out_buf.data_ptr())
            ep.out_hidden_bytes = int(out_buf.numel()) * int(out_buf.element_size())
            ep.out_pooled_dev = int(pooled_buf.data_ptr()) if pooled_buf is not None else None
            ep.out_pooled_bytes = (
                int(pooled_buf.numel()) * int(pooled_buf.element_size()) if pooled_buf is not None else 0
            )
            stream_ptr = 0
            if getattr(run_dev, "type", None) == "cuda":
                raw_stream = int(torch_mod.cuda.current_stream(run_dev).cuda_stream)
                stream_ptr = raw_stream if raw_stream != 0 else 1
            ep.stream_native = stream_ptr or None

            all_pad = bool(
                truncate_right_pad
                and mask_cpu is not None
                and int((mask_cpu != 0).sum().item()) == 0
            )
            s_eff = seq_len
            enc_exc: BaseException | None = None
            depth_inc = False
            try:
                self._encoding_depth += 1
                depth_inc = True
                st = int(self.lib.qf_clip_encode(self.clip_handle, _cabi.byref(ep)))
                if st == _qf_capi.QF_ERR_AUTH:
                    raise RuntimeError(
                        _qfe._format_license_auth_error(  # noqa: SLF001
                            _qfe.last_err(self.lib),
                            f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                            emit_event=True,
                        )
                    )
                if st != _qf_capi.QF_OK:
                    diag_enc = _pc._format_diag(self.lib, "QuantFuncFastCLIP: qf_clip_encode failed", st)
                    set_opt_fn = getattr(self.lib, "qf_clip_set_runtime_options", None)
                    if (
                        self._attn_mode == _qf_capi.QF_CLIP_ATTN_INT8
                        and _pc._is_unsupported_int8_attn_diag(st, diag_enc)
                        and callable(set_opt_fn)
                    ):
                        with self._lock:
                            st_opt = int(
                                set_opt_fn(
                                    self.clip_handle,
                                    _qf_capi.QF_CLIP_ATTN_AUTO,
                                    self._sparse_mode,
                                    self._graph_mode,
                                    self._vram_budget_mb,
                                )
                            )
                            if st_opt == _qf_capi.QF_OK:
                                _pc._LOG.info(
                                    "[qf_native] QuantFuncFastCLIP: qf_clip_encode rejected 'int8' (%s); "
                                    "downgrading to 'auto' and retrying once.",
                                    diag_enc,
                                )
                                self._attn_mode = _qf_capi.QF_CLIP_ATTN_AUTO
                                st = int(self.lib.qf_clip_encode(self.clip_handle, _cabi.byref(ep)))
                                if st == _qf_capi.QF_ERR_AUTH:
                                    raise RuntimeError(
                                        _qfe._format_license_auth_error(  # noqa: SLF001
                                            _qfe.last_err(self.lib),
                                            f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                                            emit_event=True,
                                        )
                                    )
                                if st != _qf_capi.QF_OK:
                                    diag_enc = _pc._format_diag(
                                        self.lib, "QuantFuncFastCLIP: qf_clip_encode failed", st
                                    )
                    if st != _qf_capi.QF_OK:
                        raise _qfe.make_status_runtime_error(diag_enc, st)
                if truncate_right_pad and mask_cpu is not None and not all_pad:
                    stats_fn = getattr(self.lib, "qf_clip_get_stats", None)
                    if callable(stats_fn):
                        stats_buf = _cabi.create_string_buffer(_pc._STATS_JSON_BUF_BYTES)
                        out_len = _cabi.c_size_t(0)
                        st_s = int(
                            stats_fn(
                                self.clip_handle,
                                stats_buf,
                                _cabi.c_size_t(_pc._STATS_JSON_BUF_BYTES),
                                _cabi.byref(out_len),
                            )
                        )
                        if st_s == _qf_capi.QF_OK and int(out_len.value) > 1:
                            n_written = min(int(out_len.value), _pc._STATS_JSON_BUF_BYTES)
                            raw_json = stats_buf.raw[:n_written].split(b"\x00", 1)[0]
                            if raw_json:
                                stats_obj = json.loads(raw_json.decode("utf-8"))
                                val_s = stats_obj.get("effective_seq_len")
                                if isinstance(val_s, int) and not isinstance(val_s, bool) and 0 < val_s <= seq_len:
                                    s_eff = int(val_s)
            except BaseException as exc:
                enc_exc = exc
                raise
            finally:
                if depth_inc:
                    self._encoding_depth -= 1
                if enc_exc is not None:
                    self._clear_scratch()
                should_unload = self.unload_after_encode or (
                    enc_exc is not None and _qfe.is_oom_exception(enc_exc)
                )
                if should_unload:
                    did_retire = False
                    if self.clip_handle is not None and self.should_retire_on_idle_unload():
                        try:
                            did_retire = self.retire_for_full_unload(preserve_caches=True)
                        except Exception as exc:  # noqa: BLE001
                            _pc._LOG.warning("QuantFuncFastCLIP: idle retire after encode failed: %s", exc)
                    if not did_retire:
                        try:
                            self.unload_vram(_defer_retire=True)
                        except Exception as exc:  # noqa: BLE001
                            _pc._LOG.warning("QuantFuncFastCLIP: unload_vram after encode failed: %s", exc)
                    _qfe._run_holder_post_unload_cb(self, log_obj=_pc._LOG, context="aux offload after encode")  # noqa: SLF001

            target_dt = out_dtype if out_dtype is not None else torch_mod.float32
            out_ref = [out_buf]
            out_buf = None
            pooled_ref = [pooled_buf] if pooled_buf is not None else None
            pooled_buf = None
            res_out = self._materialize_clip_output(
                out_ref,
                scratch_attr="_scratch_out_buf",
                scratch_key_attr="_scratch_out_key",
                out_shape=out_shape,
                target_dt=target_dt,
                run_dev=run_dev,
                all_pad=all_pad,
                bsz=bsz,
                seq_len=seq_len,
                s_eff=s_eff,
                hidden_sz=hidden_sz,
                torch_mod=torch_mod,
            )
            res_pooled = None
            if pooled_ref is not None:
                pooled_out_shape = tuple(int(d) for d in pooled_ref[0].shape)
                pooled_dev = res_out.device if getattr(getattr(res_out, "device", None), "type", None) == "cpu" else run_dev
                res_pooled = self._materialize_clip_output(
                    pooled_ref,
                    scratch_attr="_scratch_pooled_buf",
                    scratch_key_attr="_scratch_pooled_key",
                    out_shape=pooled_out_shape,
                    target_dt=target_dt,
                    run_dev=pooled_dev,
                    all_pad=all_pad,
                    bsz=bsz,
                    seq_len=seq_len,
                    s_eff=seq_len,
                    hidden_sz=hidden_sz,
                    torch_mod=torch_mod,
                )
            final_attn_mode = int(self._attn_mode)
            final_sparse_mode = int(self._sparse_mode)
            if cond_digest is not None:
                c_out_cpu, out_b, ok_o = _clone_tree_to_cpu(res_out, torch_mod)
                c_pooled_cpu, pool_b, ok_p = (
                    _clone_tree_to_cpu(res_pooled, torch_mod) if res_pooled is not None else (None, 0, True)
                )
                entry_bytes = out_b + pool_b
                if ok_o and ok_p and entry_bytes <= _COND_CACHE_MAX_BYTES:
                    write_key = (self._real_path, self._ckpt_stat4, final_attn_mode, final_sparse_mode, cond_digest)
                    with self._cache_lock:
                        old = self._cond_cache.pop(write_key, None)
                        if old is not None:
                            self._cond_cache_bytes = max(0, self._cond_cache_bytes - int(old[4]))
                        while self._cond_cache and (
                            len(self._cond_cache) >= _COND_CACHE_MAX_ENTRIES
                            or (self._cond_cache_bytes + entry_bytes) > _COND_CACHE_MAX_BYTES
                        ):
                            _ek, old_e = self._cond_cache.popitem(last=False)
                            self._cond_cache_bytes = max(0, self._cond_cache_bytes - int(old_e[4]))
                        self._cond_cache[write_key] = (c_out_cpu, c_pooled_cpu, want_stack, want_single_tap, entry_bytes)
                        self._cond_cache_bytes += entry_bytes
            self._ensure_downstream_output_headroom(torch_mod, res_out, res_pooled)
        finally:
            self._lock.release()
            if (
                self._retire_when_idle
                and not self._closed
                and self._encoding_depth == 0
                and self._active_native_calls == 0
            ):
                self.destroy_nonblocking()
                _cs._drain_deferred_raw_c_destroys()

        if want_stack:
            return res_out[:, -1, :, :] if res_out.ndim == 4 else res_out, res_out, res_pooled
        if want_single_tap:
            tapped = res_out[:, 0, :, :] if res_out.ndim == 4 else res_out
            return tapped, tapped, res_pooled
        return res_out, None, res_pooled


def _destroy_clip_handle(lib: Any, clip_handle: Any) -> None:
    if lib is None or clip_handle is None:
        return
    destroy_fn = getattr(lib, "qf_clip_destroy", None)
    if callable(destroy_fn):
        try:
            destroy_fn(clip_handle)
        except Exception:  # noqa: BLE001
            pass


def _enqueue_clip_handle_finalizer(lib: Any, raw_tok: Any) -> None:
    """Non-blocking GC finalizer for _FastClipHandleHolder (never calls C++ synchronously)."""
    try:
        if sys is None or (callable(getattr(sys, "is_finalizing", None)) and sys.is_finalizing()):
            return
        if lib is None or raw_tok is None:
            return
        _cs._DEFERRED_RAW_C_DESTROYS.append((lib, "qf_clip_destroy", raw_tok))
    except Exception:  # noqa: BLE001
        pass


def _scan_retiring_clip_holders() -> None:
    with _pc._LIVE_CLIP_HOLDERS_LOCK:
        holders = list(_pc._LIVE_CLIP_HOLDERS)
    for ch in holders:
        if (
            getattr(ch, "_retire_when_idle", False)
            and not getattr(ch, "_closed", False)
            and getattr(ch, "_active_native_calls", 0) == 0
            and getattr(ch, "_encoding_depth", 0) == 0
        ):
            try:
                ch.destroy_nonblocking()
            except Exception:  # noqa: BLE001
                pass


if _scan_retiring_clip_holders not in _cs._DEFERRED_RETIRE_SCANNERS:
    _cs._DEFERRED_RETIRE_SCANNERS.append(_scan_retiring_clip_holders)


def _find_fp8_aux_scale_key(w_key: str, tensors: Mapping[str, Any]) -> str | None:
    base = w_key[: -len(".weight")] if w_key.endswith(".weight") else w_key
    for sfx in _pc._AUX_FP8_SCALE_SUFFIXES:
        cand = f"{base}{sfx}"
        if cand in tensors:
            return cand
    return None
