"""Zero-state live __dict__ facade module for backward-compatible root shims.

Provides `_FacadeDictView(dict)` and `_BackwardCompatFacadeModule(types.ModuleType)`
so top-level `qf_*.py` facades proxy attribute reads, writes, deletes, `unittest.mock.patch`,
`pytest.MonkeyPatch`, `exec(..., mod.__dict__)`, and `spec_from_file_location` directly
to the owning `qf_internal/` submodules without stale shadow keys or memory leaks.
"""
from __future__ import annotations

import __future__
import gc
import importlib
import os
import sys
import threading
import types
from collections.abc import Iterable, Mapping
from typing import Any

_INTERNAL_KEYS = frozenset({
    "__qf_facade_owners__",
    "__qf_facade_default_owner__",
    "__qf_facade_dict_view__",
    "__name__",
    "__doc__",
    "__package__",
    "__loader__",
    "__spec__",
    "__path__",
    "__file__",
    "__cached__",
    "__builtins__",
    "__annotations__",
})

# Canonical plugin root directory (parent of `qf_internal/`), valid in package, standalone, and copied-temp-dir modes.
PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def root_package(pkg_name: str | None) -> str:
    """Return top-level plugin package name (or '' in standalone mode) from any qf_internal __package__."""
    if not pkg_name or pkg_name in ("builtins", "__main__"):
        return ""
    if ".qf_internal" in pkg_name:
        cand = pkg_name.split(".qf_internal", 1)[0]
    elif pkg_name == "qf_internal" or pkg_name.startswith("qf_internal."):
        return ""
    else:
        cand = pkg_name
    mod = sys.modules.get(cand)
    if mod is None or not hasattr(mod, "__path__"):
        return ""
    return cand


_LEGACY_TO_INTERNAL_MODULES: dict[str, tuple[str, ...]] = {
    "qf_unload": ("nodes.unload_node",),
    "qf_h3_vae": ("vae.h3_image_vae",),
    "qf_fast_vae": ("vae.fast_vae_comfy",),
    "qf_modelpatcher": ("model_patchers._facade_ns", "model_patchers.lazy_engine"),
    "qf_fast_clip": ("clip.probe_config", "clip.node", "clip.holder"),
    "qf_h3_latent_upscaler": ("vsr.h3_upscaler",),
    "qf_openh3_regenerate": ("vsr.openh3_regen",),
    "qf_face_detect": ("enhance.detector",),
    "utility_nodes": ("nodes.utility_nodes",),
}


def loaded_internal_submodule(rel_name: str, pkg_name: str | None = None) -> types.ModuleType | None:
    """Resolve an already-loaded `qf_internal.<rel_name>` module without triggering any import."""
    rpkg = root_package(pkg_name)
    if rpkg:
        mod = sys.modules.get(f"{rpkg}.qf_internal.{rel_name}")
        if mod is not None:
            return mod
    return sys.modules.get(f"qf_internal.{rel_name}")


def loaded_submodule(name: str, pkg_name: str | None = None) -> types.ModuleType | None:
    """Resolve an already-loaded module by legacy name without triggering any import.

    Priority:
      1. Non-facade custom stub injected into `sys.modules` (`<root>.<name>` or `<name>`).
      2. Real `qf_internal.*` owner module mapped via `_LEGACY_TO_INTERNAL_MODULES`.
      3. Loaded backward-compat facade module (`<root>.<name>` or `<name>`).
    """
    rpkg = root_package(pkg_name)
    candidates: list[str] = []
    if rpkg:
        candidates.append(f"{rpkg}.{name}")
    candidates.append(name)
    for mod_key in candidates:
        mod = sys.modules.get(mod_key)
        if mod is not None and not isinstance(mod, _BackwardCompatFacadeModule):
            return mod
    for rel in _LEGACY_TO_INTERNAL_MODULES.get(name, ()):
        if rpkg:
            mod = sys.modules.get(f"{rpkg}.qf_internal.{rel}")
            if mod is not None:
                return mod
        mod = sys.modules.get(f"qf_internal.{rel}")
        if mod is not None:
            return mod
    for mod_key in candidates:
        mod = sys.modules.get(mod_key)
        if mod is not None:
            return mod
    return None


def import_root_module(name: str, pkg_name: str | None = None) -> types.ModuleType:
    """Import a root plugin module cleanly in both package and standalone modes."""
    root_pkg = root_package(pkg_name)
    if root_pkg:
        return importlib.import_module(f"{root_pkg}.{name}")
    if PLUGIN_ROOT not in sys.path:
        sys.path.insert(0, PLUGIN_ROOT)
    return importlib.import_module(name)


def _is_child_submodule(raw: dict[str, Any], value: Any) -> bool:
    if "__path__" not in raw or not isinstance(value, types.ModuleType):
        return False
    pkg_name = raw.get("__name__")
    mod_name = getattr(value, "__name__", "")
    return isinstance(pkg_name, str) and bool(pkg_name) and mod_name.startswith(f"{pkg_name}.")


class _FacadeDictView(dict):
    """Zero-state live dict subclass proxying module __dict__ directly to owning submodules."""

    def __init__(
        self,
        raw_dict: dict[str, Any],
        owners: dict[str, types.ModuleType],
        default_owner: types.ModuleType | None,
    ) -> None:
        super().__init__()
        self._raw = raw_dict
        self._owners = owners
        self._default = default_owner
        self._dynamic_keys: set[str] = set()
        self._sync_lock = threading.RLock()
        super().update(self._merged())

    def _owner_for(self, key: str) -> types.ModuleType | None:
        if key in _INTERNAL_KEYS:
            return None
        owner = self._owners.get(key)
        if owner is not None:
            return owner
        if self._default is not None and hasattr(self._default, key):
            return self._default
        return None

    def _is_facade_bootstrap_local(self, key: str, value: Any) -> bool:
        if key in self._owners:
            return False
        if self._default is not None and key in self._default.__dict__:
            return False
        if key.startswith("_qf_"):
            return True
        if key == "annotations" and isinstance(value, __future__._Feature):
            return True
        if isinstance(value, types.ModuleType):
            return True
        return False

    def _merged(self) -> dict[str, Any]:
        out = {k: v for k, v in self._raw.items() if not k.startswith("__qf_facade_")}
        if self._default is not None:
            for k, v in self._default.__dict__.items():
                if not k.startswith("__") or (k == "__all__" and "__all__" not in self._raw):
                    out[k] = v
        for sym, owner in self._owners.items():
            if hasattr(owner, sym):
                out[sym] = getattr(owner, sym)
        if "__all__" in self._raw and "__all__" not in self._owners:
            out["__all__"] = self._raw["__all__"]
        return out

    def _sync_snapshot_for_c_exec(self) -> None:
        with self._sync_lock:
            merged = self._merged()
            super().update(merged)
            stale = [k for k in tuple(super().keys()) if k not in merged and k not in _INTERNAL_KEYS]
            for k in stale:
                super().pop(k, None)

    def __getitem__(self, key: str) -> Any:
        if key in _INTERNAL_KEYS:
            return self._raw[key]
        owner = self._owner_for(key)
        if owner is not None and hasattr(owner, key):
            return getattr(owner, key)
        if key in self._raw:
            return self._raw[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        with self._sync_lock:
            if key in _INTERNAL_KEYS or _is_child_submodule(self._raw, value):
                self._raw[key] = value
                super().__setitem__(key, value)
                return
            if self._is_facade_bootstrap_local(key, value):
                self._raw[key] = value
                super().__setitem__(key, value)
                return
            if key == "__all__" and "__all__" in self._raw and "__all__" not in self._owners:
                self._raw[key] = value
                super().__setitem__(key, value)
                return
            owner = self._owners.get(key)
            if owner is None and self._default is not None:
                owner = self._default
                if key not in owner.__dict__:
                    self._dynamic_keys.add(key)
            if owner is not None:
                self._owners[key] = owner
                setattr(owner, key, value)
                self._raw.pop(key, None)
                super().__setitem__(key, value)
                return
            self._raw[key] = value
            super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        with self._sync_lock:
            super().pop(key, None)
            if key in _INTERNAL_KEYS:
                del self._raw[key]
                return
            if key in self._raw and key not in self._owners:
                del self._raw[key]
                return
            owner = self._owner_for(key)
            if owner is not None and hasattr(owner, key):
                delattr(owner, key)
                if key in self._dynamic_keys:
                    self._dynamic_keys.discard(key)
                    self._owners.pop(key, None)
                return
            if key in self._raw:
                del self._raw[key]
                return
            raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in _INTERNAL_KEYS:
            return key in self._raw
        owner = self._owner_for(key)
        return (owner is not None and hasattr(owner, key)) or (key in self._raw)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        return self._merged().keys()

    def items(self):
        return self._merged().items()

    def values(self):
        return self._merged().values()

    def __iter__(self):
        return iter(self._merged())

    def __len__(self) -> int:
        return len(self._merged())

    def copy(self) -> dict[str, Any]:
        return self._merged()

    def pop(self, key: str, *default: Any) -> Any:
        if len(default) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(default)}")
        try:
            val = self[key]
        except KeyError:
            if default:
                return default[0]
            raise
        del self[key]
        return val

    def setdefault(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            self[key] = default
            return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        if args:
            other = args[0]
            items = other.items() if hasattr(other, "items") else other
            for k, v in items:
                self[k] = v
        for k, v in kwargs.items():
            self[k] = v


class _BackwardCompatFacadeModule(types.ModuleType):
    """Module subclass routing all non-dunder attribute access to owning submodules."""

    def install_routes(
        self,
        symbol_to_owner: Mapping[str, types.ModuleType],
        default_owner: types.ModuleType | None = None,
    ) -> None:
        raw = object.__getattribute__(self, "__dict__")
        owners = dict(symbol_to_owner)
        for k in list(owners.keys()):
            if k not in _INTERNAL_KEYS:
                raw.pop(k, None)
        raw["__qf_facade_owners__"] = owners
        raw["__qf_facade_default_owner__"] = default_owner
        raw["__qf_facade_dict_view__"] = _FacadeDictView(raw, owners, default_owner)

    def __getattribute__(self, name: str) -> Any:
        if name == "__dict__":
            raw = object.__getattribute__(self, "__dict__")
            view = raw.get("__qf_facade_dict_view__")
            if view is not None:
                view._sync_snapshot_for_c_exec()
                return view
            return raw
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str) -> Any:
        raw = object.__getattribute__(self, "__dict__")
        view = raw.get("__qf_facade_dict_view__")
        if view is not None:
            try:
                return view[name]
            except KeyError:
                pass
        if (
            "__path__" in raw
            and isinstance(name, str)
            and name.startswith("qf_")
            and os.path.isfile(os.path.join(PLUGIN_ROOT, f"{name}.py"))
        ):
            pkg_name = raw.get("__name__")
            if isinstance(pkg_name, str) and pkg_name:
                mod = importlib.import_module(f"{pkg_name}.{name}")
                raw[name] = mod
                return mod
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _INTERNAL_KEYS:
            object.__setattr__(self, name, value)
            return
        view = object.__getattribute__(self, "__dict__").get("__qf_facade_dict_view__")
        if view is not None:
            view[name] = value
            return
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        view = object.__getattribute__(self, "__dict__").get("__qf_facade_dict_view__")
        if view is not None:
            try:
                del view[name]
                return
            except KeyError as exc:
                raise AttributeError(name) from exc
        object.__delattr__(self, name)

    def __dir__(self) -> list[str]:
        raw = object.__getattribute__(self, "__dict__")
        view = raw.get("__qf_facade_dict_view__")
        return sorted(view.keys()) if view is not None else sorted(raw.keys())


def _resolve_target_module(
    module_name: str,
    module_globals: dict[str, Any] | None,
) -> types.ModuleType:
    mod = sys.modules.get(module_name)
    if mod is not None and (
        module_globals is None
        or object.__getattribute__(mod, "__dict__") is module_globals
        or object.__getattribute__(mod, "__dict__").get("__qf_facade_dict_view__") is module_globals
    ):
        return mod
    if module_globals is not None:
        raw_target = getattr(module_globals, "_raw", module_globals)
        for ref in gc.get_referrers(raw_target):
            if (
                isinstance(ref, types.ModuleType)
                and object.__getattribute__(ref, "__dict__") is raw_target
            ):
                return ref
    if mod is not None:
        return mod
    raise KeyError(f"Unable to locate module object for {module_name!r}")


def install_facade(
    module_name: str,
    owners_in_order: Iterable[types.ModuleType],
    *,
    module_globals: dict[str, Any] | None = None,
    explicit_routes: Mapping[str, types.ModuleType] | None = None,
    default_owner: types.ModuleType | None = None,
    preserve_local_keys: frozenset[str] = frozenset(),
    clear_helper_locals: bool = True,
) -> _BackwardCompatFacadeModule:
    """Upgrade an already-imported or spec_from_file_location module to a zero-shadow facade."""
    owners_tuple = tuple(owners_in_order)
    mod = _resolve_target_module(module_name, module_globals)
    raw = object.__getattribute__(mod, "__dict__")
    symbol_to_owner: dict[str, types.ModuleType] = {}
    all_owners: list[types.ModuleType] = []
    for owner in owners_tuple:
        if "__all__" in owner.__dict__:
            all_owners.append(owner)
        for key in owner.__dict__:
            if key in _INTERNAL_KEYS or key in preserve_local_keys:
                continue
            if key.startswith("__") and key.endswith("__") and key != "__all__":
                continue
            symbol_to_owner[key] = owner
    if explicit_routes:
        symbol_to_owner.update(explicit_routes)
    merged_all: list[str] | None = None
    if len(all_owners) > 1 and (not explicit_routes or "__all__" not in explicit_routes):
        seen_all: set[str] = set()
        merged_all = []
        for owner in all_owners:
            owner_all = owner.__dict__.get("__all__")
            if isinstance(owner_all, (list, tuple)):
                for item in owner_all:
                    if isinstance(item, str) and item not in seen_all:
                        seen_all.add(item)
                        merged_all.append(item)
        symbol_to_owner.pop("__all__", None)
    if default_owner is None and owners_tuple:
        default_owner = owners_tuple[-1]
    keep_keys = set(preserve_local_keys)
    if merged_all is not None:
        keep_keys.add("__all__")
    if clear_helper_locals:
        for k in list(raw.keys()):
            if k in _INTERNAL_KEYS or k in keep_keys:
                continue
            if _is_child_submodule(raw, raw[k]):
                continue
            raw.pop(k, None)
    if merged_all is not None:
        raw["__all__"] = merged_all
    mod.__class__ = _BackwardCompatFacadeModule
    mod.install_routes(symbol_to_owner, default_owner=default_owner)
    return mod
