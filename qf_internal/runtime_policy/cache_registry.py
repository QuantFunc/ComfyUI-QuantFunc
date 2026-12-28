"""Declarative context-aware VRAM and host cache registry (L1, zero L2 imports).

Replaces hardcoded module-name tuples in `QuantFuncUnloadVRAM` while preserving
active-stage protection (`active_ids` / `active_idents`), `_MODEL_CACHE_IN_USE`
borrow guards, `torch.inference_mode(False)`, and `_VAE_CONSUMERS` weakref guards.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable, Literal


@dataclass(frozen=True)
class UnloadContext:
    mode: Literal["offload_to_ram", "release_all"]
    device_id: int | None
    active_ids: frozenset[int]
    active_idents: frozenset[Any]
    mm: Any = None
    preserve_small_cpu_caches: bool = False


@dataclass(frozen=True)
class CachePoolEntry:
    name: str
    offload_vram: Callable[[UnloadContext], int] | None
    release_all: Callable[[UnloadContext], int]
    holds_gpu_resources: bool = True
    symbols: tuple[str, ...] = ()
    owns_handle: Callable[[Any], bool] | None = None


@dataclass(frozen=True)
class LiveHandleProviderEntry:
    name: str
    list_handles: Callable[[], list[Any]]
    kind: str = "generic"


class VramCacheRegistry:
    """Thread-safe declarative registry for all module-level caches and handle providers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pools: dict[str, CachePoolEntry] = {}
        self._handle_providers: dict[str, LiveHandleProviderEntry] = {}
        self._lazy_wrapper_providers: dict[str, LiveHandleProviderEntry] = {}
        self._registered_symbols: set[str] = set()

    def register_pool(self, entry: CachePoolEntry) -> None:
        if not entry.name:
            raise ValueError("CachePoolEntry.name must be non-empty")
        with self._lock:
            self._pools[entry.name] = entry
            for sym in entry.symbols:
                self._registered_symbols.add(sym)

    def register_cache(
        self,
        name: str,
        *,
        offload_vram: Callable[[UnloadContext], int] | None = None,
        release_all: Callable[[UnloadContext], int],
        holds_gpu_resources: bool = True,
        symbols: tuple[str, ...] = (),
        owns_handle: Callable[[Any], bool] | None = None,
    ) -> None:
        self.register_pool(
            CachePoolEntry(
                name=name,
                offload_vram=offload_vram,
                release_all=release_all,
                holds_gpu_resources=holds_gpu_resources,
                symbols=symbols or (name,),
                owns_handle=owns_handle,
            )
        )

    def register_handle_provider(
        self,
        name: str,
        list_handles: Callable[[], list[Any]],
        *,
        kind: str = "generic",
    ) -> None:
        with self._lock:
            self._handle_providers[name] = LiveHandleProviderEntry(
                name=name,
                list_handles=list_handles,
                kind=kind,
            )

    def register_lazy_wrapper_provider(
        self,
        name: str,
        list_handles: Callable[[], list[Any]],
        *,
        kind: str = "generic",
    ) -> None:
        with self._lock:
            self._lazy_wrapper_providers[name] = LiveHandleProviderEntry(
                name=name,
                list_handles=list_handles,
                kind=kind,
            )

    def list_pools(self) -> list[CachePoolEntry]:
        with self._lock:
            return list(self._pools.values())

    def list_handle_providers(self) -> list[LiveHandleProviderEntry]:
        with self._lock:
            return list(self._handle_providers.values())

    def list_lazy_wrapper_providers(self) -> list[LiveHandleProviderEntry]:
        with self._lock:
            return list(self._lazy_wrapper_providers.values())

    def owns_raw_handle(self, handle: Any) -> bool:
        """Return True if any registered cache pool owns `handle` (fail-closed on callback error)."""
        if handle is None:
            return False
        for entry in self.list_pools():
            owns_fn = entry.owns_handle
            if owns_fn is None:
                continue
            try:
                if bool(owns_fn(handle)):
                    return True
            except Exception:  # noqa: BLE001
                return True
        return False

    def registered_symbol_names(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._registered_symbols)

    def offload_all_vram(
        self,
        ctx: UnloadContext,
        *,
        skip_pools: frozenset[str] | tuple[str, ...] = (),
    ) -> int:
        freed = 0
        skip_set = frozenset(skip_pools) if skip_pools else frozenset()
        for entry in self.list_pools():
            if entry.name in skip_set:
                continue
            if not entry.holds_gpu_resources or entry.offload_vram is None:
                continue
            try:
                freed += max(0, int(entry.offload_vram(ctx) or 0))
            except Exception:  # noqa: BLE001
                pass
        return freed

    def release_pool(self, name: str, ctx: UnloadContext) -> int:
        with self._lock:
            entry = self._pools.get(name)
        if entry is None:
            return 0
        try:
            return max(0, int(entry.release_all(ctx) or 0))
        except Exception:  # noqa: BLE001
            return 0

    def release_all_caches(self, ctx: UnloadContext) -> int:
        freed = 0
        for entry in self.list_pools():
            try:
                val = max(0, int(entry.release_all(ctx) or 0))
                if entry.holds_gpu_resources:
                    freed += val
            except Exception:  # noqa: BLE001
                pass
        return freed


CACHE_REGISTRY = VramCacheRegistry()
