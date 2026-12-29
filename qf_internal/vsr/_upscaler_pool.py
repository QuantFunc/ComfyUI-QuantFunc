"""Shared thread-safe native latent upscaler handle pool (per-family isolation & optional auth isolation)."""
from __future__ import annotations

import atexit
from collections import OrderedDict
from collections.abc import Callable, Mapping
import hashlib
import inspect
import json
import logging
import os
import threading
from typing import Any

from .. import _facade as _qf_fac_vsr
from ..capi import abi_helpers as _cabi
from ..introspection import safetensors_header as _qfh
from ..runtime_policy import _engine_facade as _qfe
from . import capi_abi as _vabi

_qfc = _qf_fac_vsr.import_root_module("qf_capi", __name__)
_log = _qfe.logger(__name__) if _qfe is not None and callable(getattr(_qfe, "logger", None)) else logging.getLogger(__name__)


def _is_hard_release_all_active() -> bool:
    """Delegate hard-release check to single-source unload_node.is_hard_release_all_active()."""
    unload_mod = _qf_fac_vsr.loaded_submodule("qf_unload", __package__) or _qf_fac_vsr.loaded_internal_submodule(
        "nodes.unload_node", __package__
    )
    fn = getattr(unload_mod, "is_hard_release_all_active", None) if unload_mod is not None else None
    if callable(fn):
        return bool(fn())
    in_ua = getattr(_qfe, "in_unload_all_models", None) if _qfe is not None else None
    return bool(callable(in_ua) and in_ua())


class NativeUpscalerEntry:
    """Thread-safe refcounted holder for one cached native qf_upscaler_t* handle."""

    __slots__ = ("key", "lib", "handle", "lock", "in_use", "retired", "poisoned")

    def __init__(self, key: tuple[Any, ...], lib: Any, handle: Any) -> None:
        self.key = key
        self.lib = lib
        self.handle = handle
        self.lock = threading.Lock()
        self.in_use = 0
        self.retired = False
        self.poisoned = False

    @property
    def refcount(self) -> int:
        return self.in_use

    @refcount.setter
    def refcount(self, value: int) -> None:
        self.in_use = int(value)


def upscaler_lib_identity(lib: Any) -> Any:
    """Return a hashable process-stable identity tuple for a native library object or mock."""
    if _qfe is not None and callable(getattr(_qfe, "library_identity", None)):
        ident = _qfe.library_identity(lib)
        try:
            hash(ident)
            return ident
        except TypeError:
            pass
    return ("id", id(lib))


def upscaler_path_key_is_cacheable(path_key: tuple[Any, ...] | None) -> bool:
    """Return True iff path_key has a valid non-zero inode (fail-closed on stat failure / st_ino==0)."""
    if not isinstance(path_key, tuple) or len(path_key) < 4:
        return False
    dev_ino = path_key[2]
    return isinstance(dev_ino, tuple) and len(dev_ino) >= 2 and int(dev_ino[1] or 0) != 0


def upscaler_path_key(lib: Any, model_path: str | os.PathLike[str]) -> tuple[Any, ...]:
    """Return canonical path + stat identity tuple without reading checkpoint payload bytes."""
    raw_path = os.fspath(model_path)
    if _qfh is not None and callable(getattr(_qfh, "_canon_cache_path", None)):
        canon_path = _qfh._canon_cache_path(raw_path)  # noqa: SLF001
    else:
        try:
            canon_path = os.path.normcase(os.path.realpath(raw_path))
        except OSError:
            canon_path = os.path.normcase(os.path.abspath(raw_path))
    try:
        st = os.stat(raw_path)
        if _qfh is not None and callable(getattr(_qfh, "_stat4", None)):
            sig = _qfh._stat4(st)  # noqa: SLF001
        else:
            sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        sig = (0, 0, 0, 0)
    return (upscaler_lib_identity(lib), canon_path, sig[:2], sig[2:])


def resolve_auth_snapshot(api_key_override: str | None = None) -> tuple[str, str, int]:
    """Capture a consistent ``(resolved_effective_key, sha256_digest, session_key_epoch)`` snapshot once."""
    epoch_fn = getattr(_qfe, "session_key_epoch", None) if _qfe is not None else None
    resolve_fn = getattr(_qfe, "resolve_effective_api_key", None) if _qfe is not None else None
    for _ in range(8):
        ep0 = int(epoch_fn()) if callable(epoch_fn) else 0
        if callable(resolve_fn):
            resolved_key = str(resolve_fn(api_key_override) or "")
        else:
            ov = _vabi._resolve_explicit_api_key(api_key_override)  # noqa: SLF001
            if ov:
                resolved_key = str(ov)
            else:
                ak_mod = _qf_fac_vsr.loaded_submodule("qf_api_key", __package__)
                eff_fn = getattr(ak_mod, "effective_api_key", None) if ak_mod is not None else None
                mem_key = eff_fn() if callable(eff_fn) else None
                resolved_key = mem_key if isinstance(mem_key, str) else ""
        ep1 = int(epoch_fn()) if callable(epoch_fn) else 0
        if ep0 == ep1:
            digest = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()
            return resolved_key, digest, ep1
    raise RuntimeError(
        "Concurrent authentication state updates prevented a consistent upscaler auth snapshot; please retry."
    )


def _sync_auth_with_resolved_key(
    lib: Any,
    *,
    device_id: int,
    api_key_override: str | None,
    resolved_key: str,
) -> None:
    """Push the exact single-resolution effective API key to native auth (zero split-brain fallback)."""
    sync_fn = getattr(_qfe, "_sync_native_auth_config", None) if _qfe is not None else None
    if not callable(sync_fn):
        return
    kwargs: dict[str, Any] = {
        "device_id": max(0, int(device_id)),
        "api_key_override": api_key_override,
    }
    try:
        sig = inspect.signature(sync_fn)
        if "resolved_effective_api_key" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["resolved_effective_api_key"] = resolved_key
    except (TypeError, ValueError):
        kwargs["resolved_effective_api_key"] = resolved_key
    sync_fn(lib, **kwargs)


class NativeUpscalerPool:
    """Reusable per-family LRU handle pool with deferred retirement (zero UAF) and optional auth isolation."""

    def __init__(
        self,
        *,
        name: str,
        isolate_by_auth: bool = False,
        max_entries: int | Callable[[], int] = 2,
        device_id_from_key: Callable[[tuple[Any, ...]], int] | None = None,
        refcount_attr: str = "in_use",
        has_poisoned: bool = True,
        register_atexit: bool = False,
    ) -> None:
        self.name = str(name)
        self.isolate_by_auth = bool(isolate_by_auth)
        self._max_entries = max_entries
        self._device_id_from_key = device_id_from_key or (lambda k: int(k[1]))
        self._refcount_attr = str(refcount_attr)
        self._has_poisoned = bool(has_poisoned)
        self.entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self.lock = threading.Lock()
        self.create_lock = threading.Lock()
        if register_atexit:
            atexit.register(self.clear_best_effort)

    def max_entries(self) -> int:
        raw = self._max_entries() if callable(self._max_entries) else self._max_entries
        return max(1, int(raw))

    def _get_rc(self, entry: Any) -> int:
        return int(getattr(entry, self._refcount_attr, 0))

    def _set_rc(self, entry: Any, value: int) -> None:
        setattr(entry, self._refcount_attr, max(0, int(value)))

    def is_live(self, entry: Any) -> bool:
        if entry is None or getattr(entry, "retired", False):
            return False
        if self._has_poisoned and getattr(entry, "poisoned", False):
            return False
        return bool(getattr(entry, "handle", None))

    @staticmethod
    def destroy_entry(entry: Any) -> bool:
        """Destroy native handle; return True iff underlying qf_upscaler_destroy succeeded."""
        if entry is None:
            return False
        handle = getattr(entry, "handle", None)
        if not handle:
            entry.handle = None
            return False
        ok = False
        try:
            destroy_fn = getattr(entry.lib, "qf_upscaler_destroy", None)
            if callable(destroy_fn):
                destroy_fn(handle)
                ok = True
        except Exception:  # noqa: BLE001
            ok = False
        finally:
            entry.handle = None
        return ok

    def borrow_existing(self, key: tuple[Any, ...]) -> Any | None:
        """Atomically borrow a live cached entry (incrementing refcount) or return None."""
        with self.lock:
            entry = self.entries.get(key)
            if not self.is_live(entry):
                return None
            self.entries.move_to_end(key)
            self._set_rc(entry, self._get_rc(entry) + 1)
            return entry

    def insert_and_borrow(
        self,
        key: tuple[Any, ...],
        new_entry: Any,
        *,
        reuse_if_present: bool = True,
    ) -> tuple[Any, list[Any]]:
        """Insert ``new_entry`` with refcount=1, enforce LRU cap, and return ``(chosen, to_destroy)``."""
        to_destroy: list[Any] = []
        cap = self.max_entries()
        with self.lock:
            if reuse_if_present:
                existing = self.entries.get(key)
                if self.is_live(existing):
                    self.entries.move_to_end(key)
                    self._set_rc(existing, self._get_rc(existing) + 1)
                    new_entry.retired = True
                    to_destroy.append(new_entry)
                    return existing, to_destroy
            self._set_rc(new_entry, 1)
            self.entries[key] = new_entry
            self.entries.move_to_end(key)
            while len(self.entries) > cap:
                _ev_k, ev_entry = self.entries.popitem(last=False)
                ev_entry.retired = True
                if self._get_rc(ev_entry) == 0:
                    to_destroy.append(ev_entry)
            return new_entry, to_destroy

    def release(
        self,
        entry: Any,
        *,
        invalidate: bool = False,
        poison: bool = False,
        key: tuple[Any, ...] | None = None,
    ) -> bool:
        """Release one active borrow; destroy outside lock iff retired and refcount reaches 0."""
        if entry is None:
            return False
        do_destroy = False
        with self.lock:
            if poison and self._has_poisoned:
                entry.poisoned = True
                invalidate = True
            if invalidate:
                entry.retired = True
                ek = key if key is not None else getattr(entry, "key", None)
                if ek is not None and self.entries.get(ek) is entry:
                    self.entries.pop(ek, None)
            new_rc = max(0, self._get_rc(entry) - 1)
            self._set_rc(entry, new_rc)
            if getattr(entry, "retired", False) and new_rc == 0:
                do_destroy = True
        if do_destroy:
            self.destroy_entry(entry)
        return do_destroy

    def evict_idle(self) -> int:
        """Retire and destroy all idle entries; return evicted count."""
        to_destroy: list[Any] = []
        with self.lock:
            for k, ev_entry in list(self.entries.items()):
                if self._get_rc(ev_entry) == 0:
                    self.entries.pop(k, None)
                    ev_entry.retired = True
                    to_destroy.append(ev_entry)
        for ev_entry in to_destroy:
            self.destroy_entry(ev_entry)
        return len(to_destroy)

    def _query_entry_vram_bytes(self, entry: Any, *, allow_retired: bool = False) -> int | None:
        """Non-blocking query of resident CUDA VRAM bytes for a single live (or retiring) entry."""
        res_fn = getattr(entry.lib, "qf_upscaler_resident_vram_bytes", None)
        if not callable(res_fn):
            return None
        if not entry.lock.acquire(blocking=False):
            return None
        ok_code = int(getattr(_qfc, "QF_OK", 0))
        try:
            has_handle = bool(getattr(entry, "handle", None)) if allow_retired else self.is_live(entry)
            if not has_handle:
                return 0
            out_b = _cabi.c_uint64(0)
            raw_h = entry.handle
            h_arg = raw_h if isinstance(raw_h, _cabi.c_void_p) else _cabi.c_void_p(raw_h)
            if int(res_fn(h_arg, _cabi.byref(out_b))) == ok_code:
                return max(0, int(out_b.value))
            return None
        except Exception:  # noqa: BLE001
            return None
        finally:
            entry.lock.release()

    def clear_and_measure_freed_bytes(self, device_id: int | None = None) -> int:
        """Retire all entries; immediately destroy idle entries and return exact VRAM bytes actually freed.

        Entries currently borrowed (refcount > 0) are retired for deferred destruction on release()
        and contribute 0 bytes here because their VRAM is not yet released.
        """
        to_destroy: list[tuple[tuple[Any, ...], Any]] = []
        with self.lock:
            items = list(self.entries.items())
            self.entries.clear()
            for key, entry in items:
                entry.retired = True
                if self._get_rc(entry) == 0:
                    to_destroy.append((key, entry))
        freed_bytes = 0
        for key, entry in to_destroy:
            want_measure = True
            if device_id is not None:
                try:
                    want_measure = int(self._device_id_from_key(key)) == int(device_id)
                except (IndexError, TypeError, ValueError):
                    want_measure = False
            before_b = 0
            if want_measure and bool(getattr(entry, "handle", None)):
                q = self._query_entry_vram_bytes(entry, allow_retired=True)
                if q is not None:
                    before_b = q
            destroyed_ok = self.destroy_entry(entry)
            if want_measure and before_b > 0 and destroyed_ok:
                freed_bytes += before_b
        return freed_bytes

    def clear(self) -> int:
        """Retire all entries; idle handles destroy immediately, in-use handles defer until release."""
        to_destroy: list[Any] = []
        with self.lock:
            entries = list(self.entries.values())
            self.entries.clear()
            for entry in entries:
                entry.retired = True
                if self._get_rc(entry) == 0:
                    to_destroy.append(entry)
        for entry in to_destroy:
            self.destroy_entry(entry)
        return len(entries)

    def clear_best_effort(self) -> None:
        try:
            self.clear()
        except Exception:  # noqa: BLE001
            pass

    def active_cuda_device_indices(self) -> set[int]:
        """Return CUDA device indices currently held by live cached entries."""
        indices: set[int] = set()
        with self.lock:
            for key, entry in self.entries.items():
                if not self.is_live(entry):
                    continue
                try:
                    did = int(self._device_id_from_key(key))
                    if did >= 0:
                        indices.add(did)
                except (IndexError, TypeError, ValueError):
                    pass
        return indices

    def resident_vram_bytes(
        self,
        device_id: int | None = None,
        *,
        fallback_per_unknown_bytes: int | None = None,
    ) -> int | None:
        """Non-blocking query of total resident CUDA VRAM bytes across live cached entries on ``device_id``.

        Returns ``0`` when no live entries exist for ``device_id``. When ``fallback_per_unknown_bytes``
        is provided, any entry whose C-API query fails/is busy contributes that fallback estimate;
        otherwise returns ``None`` when live entries exist on ``device_id`` but none report bytes.
        """
        borrowed: list[tuple[tuple[Any, ...], Any]] = []
        with self.lock:
            for key, entry in self.entries.items():
                if not self.is_live(entry):
                    continue
                if device_id is not None:
                    try:
                        if int(self._device_id_from_key(key)) != int(device_id):
                            continue
                    except (IndexError, TypeError, ValueError):
                        continue
                self._set_rc(entry, self._get_rc(entry) + 1)
                borrowed.append((key, entry))
        if not borrowed:
            return 0
        total = 0
        any_unknown = False
        for key, entry in borrowed:
            try:
                queried = self._query_entry_vram_bytes(entry, allow_retired=True)
            finally:
                self.release(entry, invalidate=False, key=key)
            if queried is None:
                if fallback_per_unknown_bytes is not None:
                    total += max(0, int(fallback_per_unknown_bytes))
                else:
                    any_unknown = True
            else:
                total += queried
        if fallback_per_unknown_bytes is None and any_unknown and total == 0:
            return None
        return total

    def unload_vram(self, device_id: int | None = None) -> int:
        """Non-blocking VRAM soft-offload of idle cached entries (retires on QF_ERR_OOM)."""
        borrowed: list[tuple[tuple[Any, ...], Any]] = []
        with self.lock:
            for key, entry in list(self.entries.items()):
                if self._get_rc(entry) != 0 or not self.is_live(entry):
                    continue
                if device_id is not None:
                    try:
                        if int(self._device_id_from_key(key)) != int(device_id):
                            continue
                    except (IndexError, TypeError, ValueError):
                        continue
                self._set_rc(entry, self._get_rc(entry) + 1)
                borrowed.append((key, entry))

        total_freed = 0
        u64_max = int(getattr(_qfc, "QF_UINT64_MAX", (1 << 64) - 1))
        # Reloadable upscaler contract: 0ULL -> FullEvict (keep HostWeightBackupSlab),
        # QF_UINT64_MAX -> ReleaseAll (free HostWeightBackupSlab to 0 B).
        req_bytes = u64_max if _is_hard_release_all_active() else 0
        oom_code = int(getattr(_qfc, "QF_ERR_OOM", 3))
        ok_code = int(getattr(_qfc, "QF_OK", 0))
        for key, entry in borrowed:
            invalidate = False
            if not entry.lock.acquire(blocking=False):
                self.release(entry, invalidate=False, key=key)
                continue
            try:
                if self.is_live(entry):
                    ul_fn = getattr(entry.lib, "qf_upscaler_unload_vram", None)
                    if callable(ul_fn):
                        freed = _cabi.c_uint64(0)
                        raw_h = entry.handle
                        handle_arg = (
                            raw_h
                            if isinstance(raw_h, _cabi.c_void_p)
                            else _cabi.c_void_p(raw_h)
                        )
                        st = int(ul_fn(handle_arg, _cabi.c_uint64(req_bytes), _cabi.byref(freed)))
                        if st == ok_code:
                            total_freed += int(freed.value)
                        elif st == oom_code:
                            invalidate = True
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] %s VRAM unload skipped: %s", self.name, exc)
            finally:
                entry.lock.release()
                self.release(entry, invalidate=invalidate, key=key)
        return total_freed

    def acquire_isolated(
        self,
        lib: Any,
        *,
        model_path: str | os.PathLike[str],
        device_id: int,
        config_json: Mapping[str, Any],
        api_key_override: str | None = None,
    ) -> NativeUpscalerEntry:
        """Acquire or create a native upscaler handle with strict single-resolution auth/epoch isolation."""
        if not self.isolate_by_auth:
            raise RuntimeError(f"{self.name}: acquire_isolated requires isolate_by_auth=True")
        dev_id = int(device_id)
        resolved_key, auth_digest, epoch = resolve_auth_snapshot(api_key_override)
        cfg_bytes = json.dumps(dict(config_json), sort_keys=True, separators=(",", ":")).encode("utf-8")
        cfg_hash = hashlib.sha256(cfg_bytes).hexdigest()
        path_key = upscaler_path_key(lib, model_path)
        cacheable = upscaler_path_key_is_cacheable(path_key)
        key = (path_key, dev_id, cfg_hash, auth_digest, int(epoch)) if cacheable else None

        if key is not None:
            cached = self.borrow_existing(key)
            if cached is not None:
                try:
                    _sync_auth_with_resolved_key(
                        lib,
                        device_id=dev_id,
                        api_key_override=api_key_override,
                        resolved_key=resolved_key,
                    )
                except BaseException:
                    self.release(cached, invalidate=False, key=key)
                    raise
                return cached

        with self.create_lock:
            if key is not None:
                cached2 = self.borrow_existing(key)
                if cached2 is not None:
                    try:
                        _sync_auth_with_resolved_key(
                            lib,
                            device_id=dev_id,
                            api_key_override=api_key_override,
                            resolved_key=resolved_key,
                        )
                    except BaseException:
                        self.release(cached2, invalidate=False, key=key)
                        raise
                    return cached2

            _sync_auth_with_resolved_key(
                lib,
                device_id=dev_id,
                api_key_override=api_key_override,
                resolved_key=resolved_key,
            )
            def_fn = getattr(lib, "qf_default_upscaler_create_params", None)
            cp = def_fn() if callable(def_fn) else _qfc.QFUpscalerCreateParams()
            cp.struct_size = _cabi.sizeof(_qfc.QFUpscalerCreateParams)
            wpath_bytes = os.fspath(model_path).encode("utf-8")
            cp._wpath_bytes = wpath_bytes
            cp.weights_path = wpath_bytes
            cp.device_id = dev_id
            if hasattr(cp, "config_json"):
                cp._cfg_bytes = cfg_bytes
                cp.config_json = cfg_bytes

            handle = _cabi.c_void_p()
            create_fn = getattr(lib, "qf_upscaler_create", None)
            if not callable(create_fn):
                raise RuntimeError("QuantFunc engine library is missing qf_upscaler_create")
            st = int(create_fn(_cabi.byref(cp), _cabi.byref(handle)))
            if st == _qfc.QF_ERR_AUTH:
                raise RuntimeError(
                    _qfe._format_license_auth_error(  # noqa: SLF001
                        _qfe.last_err(lib),
                        f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                        emit_event=True,
                    )
                )
            if st != _qfc.QF_OK or not handle.value:
                raise RuntimeError(_vabi._format_capi_error(lib, "qf_upscaler_create", st))  # noqa: SLF001

            raw_handle = _cabi.c_void_p(handle.value)
            new_entry: NativeUpscalerEntry | None = None
            to_destroy: list[Any] = []
            try:
                notice_fn = getattr(_qfe, "_maybe_log_free_wm_notice_from_cfg", None) if _qfe is not None else None
                if callable(notice_fn):
                    notice_fn(lib, device_id=max(0, dev_id), config_json=cfg_bytes)

                if key is None:
                    # Uncacheable file identity (os.stat failed or st_ino == 0): fail-closed one-shot entry
                    # that bypasses pool storage and destroys immediately upon release().
                    new_entry = NativeUpscalerEntry(None, lib, raw_handle)
                    new_entry.retired = True
                    self._set_rc(new_entry, 1)
                    chosen = new_entry
                else:
                    new_entry = NativeUpscalerEntry(key, lib, raw_handle)
                    chosen, to_destroy = self.insert_and_borrow(key, new_entry, reuse_if_present=True)
            except BaseException:
                if new_entry is not None:
                    self.destroy_entry(new_entry)
                else:
                    destroy_fn = getattr(lib, "qf_upscaler_destroy", None)
                    if callable(destroy_fn):
                        try:
                            destroy_fn(raw_handle)
                        except Exception:  # noqa: BLE001
                            pass
                raise
        for victim in to_destroy:
            self.destroy_entry(victim)
        return chosen
