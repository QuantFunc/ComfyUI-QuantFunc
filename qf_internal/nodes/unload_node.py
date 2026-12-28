"""qf_unload -- Explicit VRAM offload / release node and untracked-handle reclaim helpers."""

from __future__ import annotations

import contextlib
import contextvars
import math
import sys
import time
from typing import Any

from .. import _facade as _qf_fac_u
from ..runtime_policy import _engine_facade as qfe

_log = qfe.logger(__name__)

VALID_UNLOAD_MODES: tuple[str, ...] = ("offload_to_ram", "release_all")
VALID_UNLOAD_TARGETS: tuple[str, ...] = ("all", "connected_only")
_HARD_RELEASE_ALL_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qf_hard_release_all_scope",
    default=False,
)
_HARD_RELEASE_ALL_ACC: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar(
    "qf_hard_release_all_acc",
    default=None,
)


def in_hard_release_all_scope() -> bool:
    """Return True while unload_quantfunc_vram(mode='release_all', target='all') calls mm.unload_all_models()."""
    return bool(_HARD_RELEASE_ALL_SCOPE.get())


def _record_hard_release_freed_bytes(freed_bytes: int, *, hook_ran: bool = False) -> None:
    acc = _HARD_RELEASE_ALL_ACC.get()
    if acc is None:
        return
    acc[0] += max(0, int(freed_bytes or 0))
    if hook_ran:
        acc[1] = 1


def is_hard_release_all_active() -> bool:
    """Single-source predicate: True during POST /free (unload_all_models) or release_all scope."""
    if qfe is not None and callable(getattr(qfe, "in_unload_all_models", None)) and qfe.in_unload_all_models():
        return True
    return in_hard_release_all_scope()


@contextlib.contextmanager
def _hard_release_all_scope():
    acc = [0, 0]
    token_scope = _HARD_RELEASE_ALL_SCOPE.set(True)
    token_acc = _HARD_RELEASE_ALL_ACC.set(acc)
    try:
        yield acc
    finally:
        _HARD_RELEASE_ALL_ACC.reset(token_acc)
        _HARD_RELEASE_ALL_SCOPE.reset(token_scope)


class _AnyType(str):
    """Symmetric wildcard ComfyUI socket type compatible with any upstream/downstream link."""

    def __eq__(self, _other: object) -> bool:
        return True

    def __ne__(self, _other: object) -> bool:
        return False

    __hash__ = str.__hash__


_ANY_TYPE = _AnyType("*")


def _loaded_submodule(name: str) -> Any:
    return _qf_fac_u.loaded_submodule(name, __package__)


def _lazy_engine_mod() -> Any:
    fn = getattr(_qf_fac_u, "loaded_internal_submodule", None)
    return fn("model_patchers.lazy_engine", __package__) if callable(fn) else None


def _handle_identity(obj: Any) -> Any:
    if obj is None:
        return None
    id_fn = getattr(obj, "_engine_identity", None)
    if callable(id_fn):
        try:
            return id_fn()
        except Exception:  # noqa: BLE001
            return None
    id_fn = getattr(obj, "_vae_identity", None)
    if callable(id_fn):
        try:
            return id_fn()
        except Exception:  # noqa: BLE001
            return None
    return qfe._raw_handle_identity(obj)  # noqa: SLF001


def _ident_in_set(ident: Any, ident_set: set[Any] | frozenset[Any]) -> bool:
    if ident is None or not ident_set:
        return False
    try:
        return ident in ident_set
    except TypeError:
        return False


def _is_active_stage_obj(obj: Any, active_ids: set[int], active_idents: set[Any]) -> bool:
    if obj is None:
        return False
    if id(obj) in active_ids:
        return True
    if _ident_in_set(_handle_identity(obj), active_idents):
        return True
    eng = getattr(obj, "_qf", None) or getattr(obj, "_qf_clip_holder", None)
    if eng is not None:
        if id(eng) in active_ids:
            return True
        if _ident_in_set(_handle_identity(eng), active_idents):
            return True
    return False


def _is_handle_busy(obj: Any) -> bool:
    """Return True when ``obj`` or its underlying native ``_real`` is mid-call/destroying."""
    for cand in (obj, getattr(obj, "_real", None)):
        if cand is None:
            continue
        if int(getattr(cand, "_active_native_calls", 0) or 0) > 0:
            return True
        if int(getattr(cand, "_encoding_depth", 0) or 0) > 0:
            return True
        if bool(getattr(cand, "_destroying", False)) or bool(getattr(cand, "_session_ending", False)):
            return True
    return False


def _is_ref_audio_pending_fail_closed(obj: Any) -> bool:
    for cand in (obj, getattr(obj, "_real", None)):
        if cand is None:
            continue
        fn = getattr(cand, "reference_audio_pending", None)
        if callable(fn):
            try:
                if bool(fn()):
                    return True
            except Exception:  # noqa: BLE001
                return True
    return False


def _close_session_best_effort(handle: Any) -> bool:
    end_fn = getattr(handle, "end_session_if_open", None)
    if not callable(end_fn):
        return True
    try:
        res = end_fn()
        if isinstance(res, tuple) and len(res) == 2:
            return bool(res[1])
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("[qf_native] session close before VRAM unload returned error: %s", exc)
        return False


def _handle_device_id(handle: Any) -> int | None:
    real = getattr(handle, "_real", None)
    src = real if real is not None else handle
    did = getattr(src, "device_id", None)
    if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
        return did
    return None


def _sync_live_patchers_and_loaded_models(
    target_obj: Any,
    *,
    retired: bool,
    mm: Any = None,
) -> None:
    """Sync _qf_pending_warm_bytes, _qf_evicted_since_last_session, and LoadedModel.currently_used."""
    eng = None
    if target_obj is not None:
        eng_fn = getattr(target_obj, "_engine", None)
        eng = eng_fn() if callable(eng_fn) else getattr(target_obj, "_qf", None)
        if eng is None and callable(getattr(target_obj, "unload_vram", None)):
            eng = target_obj
    target_real = getattr(eng, "_real", None) if eng is not None else None
    target_ident = _handle_identity(eng) if eng is not None else _handle_identity(target_obj)

    def _matches_patcher(p: Any) -> bool:
        if p is None:
            return False
        if p is target_obj:
            return True
        if eng is not None:
            p_eng_fn = getattr(p, "_engine", None)
            p_eng = p_eng_fn() if callable(p_eng_fn) else getattr(getattr(p, "model", None), "_qf", None)
            if p_eng is eng:
                return True
            if target_real is not None and (p_eng is target_real or getattr(p_eng, "_real", None) is target_real):
                return True
            if target_ident is not None and _handle_identity(p_eng) == target_ident:
                return True
        if target_ident is not None and _handle_identity(p) == target_ident:
            return True
        return False

    def _apply_model_flags(patcher: Any) -> None:
        mdl = getattr(patcher, "model", None)
        if mdl is not None:
            if hasattr(mdl, "_qf_pending_warm_bytes"):
                mdl._qf_pending_warm_bytes = 0
            if (
                hasattr(mdl, "_qf_evicted_since_last_session")
                or hasattr(mdl, "_qf_eviction_state")
                or hasattr(mdl, "_qf")
            ):
                _ev_st = "clean" if retired else "evicted"
                _set_ev = getattr(qfe, "set_qf_eviction_state", None)
                if callable(_set_ev):
                    _set_ev(mdl, _ev_st)
                else:
                    mdl._qf_eviction_state = _ev_st
                    mdl._qf_evicted_since_last_session = not retired
            rel = getattr(mdl, "_release_scratch_buffers", None)
            if callable(rel):
                try:
                    rel()
                except Exception:  # noqa: BLE001
                    pass
            clr = getattr(mdl, "_clear_schedule_cache", None)
            if callable(clr):
                try:
                    clr()
                except Exception:  # noqa: BLE001
                    pass
            eng_fn = getattr(patcher, "_engine", None)
            eng = eng_fn() if callable(eng_fn) else getattr(mdl, "_qf", None)
            has_open_sess = eng is not None and getattr(eng, "current_session", None) is not None
            if not has_open_sess and not _is_ref_audio_pending_fail_closed(eng):
                reset_fn = getattr(mdl, "_reset_run_cond_state", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except Exception:  # noqa: BLE001
                        pass
        sync_clip = getattr(patcher, "_sync_native_accounting", None)
        if callable(sync_clip):
            try:
                sync_clip()
            except Exception:  # noqa: BLE001
                pass

    if target_obj is not None and hasattr(target_obj, "model"):
        _apply_model_flags(target_obj)

    qfmp = _loaded_submodule("qf_modelpatcher")
    if qfmp is not None:
        plock = getattr(qfmp, "_LIVE_PATCHERS_LOCK", None)
        pset = getattr(qfmp, "_LIVE_PATCHERS", None)
        if plock is not None and pset is not None:
            with plock:
                live = list(pset)
            for p in live:
                if _matches_patcher(p):
                    _apply_model_flags(p)

    if mm is not None:
        loaded_list = getattr(mm, "current_loaded_models", None)
        if isinstance(loaded_list, list):
            for lm in list(loaded_list):
                mp = getattr(lm, "model", None)
                if _matches_patcher(mp):
                    _apply_model_flags(mp)
                    loaded_sz_fn = getattr(mp, "loaded_size", None)
                    if callable(loaded_sz_fn):
                        try:
                            if int(loaded_sz_fn() or 0) == 0:
                                lm.currently_used = False
                        except Exception:  # noqa: BLE001
                            pass


def _flush_active_cuda_caches(mm: Any = None, *, include_dev: Any = None) -> None:
    if mm is not None and callable(getattr(mm, "soft_empty_cache", None)):
        try:
            mm.soft_empty_cache()
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return
    if not torch.cuda.is_available():
        return
    devs: set[int] = set()
    util_mod = _loaded_submodule("utility_nodes")
    act_fn = getattr(util_mod, "_active_cuda_device_indices", None) if util_mod is not None else None
    if not callable(act_fn):
        rpkg = _qf_fac_u.root_package(__package__)
        pkg_mod = sys.modules.get(rpkg) if rpkg else None
        act_fn = getattr(pkg_mod, "_active_cuda_device_indices", None) if pkg_mod is not None else None
    if not callable(act_fn):
        try:
            from . import utility_nodes as _util_mod  # noqa: PLC0415

            act_fn = getattr(_util_mod, "_active_cuda_device_indices", None)
        except Exception:  # noqa: BLE001
            act_fn = None
    if callable(act_fn):
        try:
            devs.update(int(d) for d in act_fn())
        except Exception:  # noqa: BLE001
            pass
    if include_dev is not None and getattr(include_dev, "type", None) == "cuda":
        idx = getattr(include_dev, "index", None)
        if idx is None:
            try:
                idx = int(torch.cuda.current_device())
            except Exception:  # noqa: BLE001
                idx = 0
        devs.add(int(idx))
    if not devs:
        try:
            devs.add(int(torch.cuda.current_device()))
        except Exception:  # noqa: BLE001
            devs.add(0)
    for d in sorted(devs):
        try:
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def reclaim_untracked_native_vram(device: Any, memory_required: int, keep_loaded: Any = ()) -> int:
    """Under VRAM pressure during free_memory(), soft-offload untracked idle native handles until satisfied."""
    if getattr(device, "type", None) != "cuda":
        return 0
    dev_id = getattr(device, "index", None)
    if dev_id is None:
        try:
            import torch  # noqa: PLC0415
            dev_id = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            dev_id = 0
    else:
        dev_id = int(dev_id)

    try:
        import comfy.model_management as mm  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        mm = None

    def _enough() -> bool:
        if mm is None or not callable(getattr(mm, "get_free_memory", None)):
            return False
        try:
            return int(mm.get_free_memory(device)) >= int(memory_required)
        except Exception:  # noqa: BLE001
            return False

    if _enough():
        return 0

    keep_seq = list(keep_loaded or ())
    active_stage = qfe._snapshot_active_stage_patchers()  # noqa: SLF001
    if active_stage:
        keep_seq.extend(active_stage)
    prot_ids, prot_idents = qfe._expand_protected_identities(keep_seq)  # noqa: SLF001

    def _is_protected(obj: Any) -> bool:
        if _is_active_stage_obj(obj, prot_ids, prot_idents):
            return True
        return qfe.is_handle_protected_in_free_memory(obj, None, obj)

    freed_total = 0

    # 1) Idle Upscaler caches (H3 Latent Upscaler + Open-H3-Regenerate + Kandinsky Video SR LU).
    _upscaler_mods = [
        (_loaded_submodule("qf_h3_latent_upscaler"), "unload_native_upscaler_cache_vram"),
        (_loaded_submodule("qf_openh3_regenerate"), "unload_upscaler_cache_vram"),
        (_qf_fac_u.loaded_internal_submodule("vsr.kandinsky_sr", __package__), "unload_upscaler_cache_vram"),
    ]
    for mod, fn_name in _upscaler_mods:
        fn = getattr(mod, fn_name, None) if mod is not None else None
        if callable(fn):
            try:
                f = int(fn(device_id=dev_id) or 0)
            except Exception:  # noqa: BLE001
                f = 0
            if f > 0:
                freed_total += f
                qfe.note_free_memory_native_freed(f)
                if _enough():
                    return freed_total

    # 2) Idle FastCLIP holders (non-blocking, skips actively encoding holders and already-offloaded handles).
    fc_mod = _loaded_submodule("qf_fast_clip")
    live_clips_fn = getattr(fc_mod, "live_clip_holders", None) if fc_mod is not None else None
    if callable(live_clips_fn):
        for hld in live_clips_fn():
            if _handle_device_id(hld) != dev_id or _is_protected(hld):
                continue
            if qfe.safe_resident_vram_bytes(hld, non_blocking=True) <= 0:
                continue
            f, ret = qfe.offload_handle_vram_with_oom_fallback(
                hld, allow_retire=True, non_blocking=True,
            )
            if f > 0 or ret:
                freed_total += max(0, f)
                qfe._run_holder_post_unload_cb(hld, log_obj=_log, context="reclaim_untracked")  # noqa: SLF001
                if _enough():
                    return freed_total

    # 3) Idle native VAEs / AudioVAEs / VSR VAEs / PSSR VAEs (soft FullEvict keeps Host backup warm).
    for vh in qfe.live_vae_handles():
        if _handle_device_id(vh) != dev_id or _is_protected(vh):
            continue
        if qfe.safe_resident_vram_bytes(vh, non_blocking=True) <= 0:
            continue
        f, ret = qfe.offload_handle_vram_with_oom_fallback(
            vh, 0, allow_retire=True, non_blocking=True,
        )
        if f > 0 or ret:
            freed_total += max(0, f)
            if _enough():
                return freed_total

    # 4) Idle DiTs / VSR / PSSR transformers (never touch open sessions or active stage).
    for xh in qfe.live_xfm_handles():
        if _handle_device_id(xh) != dev_id or _is_protected(xh):
            continue
        if getattr(xh, "current_session", None) is not None:
            continue
        if qfe.safe_resident_vram_bytes(xh, non_blocking=True) <= 0:
            continue
        f, ret = qfe.offload_handle_vram_with_oom_fallback(
            xh, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
        )
        if f > 0 or ret:
            freed_total += max(0, f)
            _sync_live_patchers_and_loaded_models(xh, retired=ret, mm=mm)
            if _enough():
                return freed_total

    return freed_total


def _loaded_model_mem_bytes(lm: Any) -> int:
    """Read resident VRAM bytes of a non-QuantFunc ComfyUI ``LoadedModel`` (prefer total over weight-only)."""
    for attr in ("model_loaded_memory", "model_loaded_weight_memory"):
        fn = getattr(lm, attr, None)
        if callable(fn):
            try:
                return max(0, int(fn() or 0))
            except Exception:  # noqa: BLE001
                continue
    return 0


def _snapshot_loaded_models_vram(
    mm: Any,
    active_ids: set[int] | frozenset[int],
    active_idents: set[Any] | frozenset[Any],
) -> list[tuple[Any, Any, int, bool]]:
    """Snapshot pre-unload resident VRAM bytes of unprotected entries in ``mm.current_loaded_models``."""
    if mm is None:
        return []
    loaded_list = getattr(mm, "current_loaded_models", None)
    if not isinstance(loaded_list, list):
        return []
    out: list[tuple[Any, Any, int, bool]] = []
    seen_eng_ids: set[int] = set()
    for lm in list(loaded_list):
        mp = getattr(lm, "model", None)
        if _is_active_stage_obj(mp, active_ids, active_idents):
            continue
        if _is_quantfunc_patcher(mp):
            eng_fn = getattr(mp, "_engine", None)
            eng = eng_fn() if callable(eng_fn) else getattr(mp, "_qf_clip_holder", None)
            if eng is None and hasattr(mp, "model"):
                eng = getattr(mp.model, "_qf", None)
            if eng is None or id(eng) in seen_eng_ids:
                continue
            seen_eng_ids.add(id(eng))
            before = qfe.safe_resident_vram_bytes(eng, non_blocking=True)
            if before > 0:
                out.append((lm, eng, before, True))
        else:
            before = _loaded_model_mem_bytes(lm)
            if before > 0:
                out.append((lm, None, before, False))
    return out


def _measure_unloaded_models_vram(
    pre_loaded: list[tuple[Any, Any, int, bool]],
    mm: Any,
) -> int:
    """Compute exact VRAM bytes freed by ``unload_all_models()`` against ``pre_loaded`` snapshot."""
    if not pre_loaded:
        return 0
    cur_list = getattr(mm, "current_loaded_models", None) if mm is not None else None
    cur_ids = {id(x) for x in cur_list} if isinstance(cur_list, list) else set()
    freed = 0
    for lm, eng, before, is_qf in pre_loaded:
        if before <= 0:
            continue
        if is_qf:
            after = qfe.safe_resident_vram_bytes(eng, non_blocking=True) if eng is not None else 0
        elif id(lm) not in cur_ids:
            after = 0
        else:
            after = _loaded_model_mem_bytes(lm)
        freed += max(0, before - after)
    return freed


def _retire_lazy_wrappers_for_full_unload(
    *,
    active_ids: set[int] | frozenset[int],
    active_idents: set[Any] | frozenset[Any],
    mm: Any = None,
    cancel_bg: bool = False,
) -> tuple[int, bool, set[int], set[Any]]:
    """Shared zero-D2H retirement pass over ``CACHE_REGISTRY.list_lazy_wrapper_providers()``.

    Used by both ``POST /free`` (``sweep_untracked_native_for_unload_all``) and
    ``QuantFuncUnloadVRAM(mode='release_all', target='all')`` BEFORE walking raw native
    handles so detached DiT, FastVAE, and VSR/PSSR/Kandinsky-SR wrappers retire directly
    with zero D2H instead of falling through to raw-handle ``FullEvict``.
    """
    _kind_order = {"clip": 0, "vae": 1, "xfm": 2}
    freed_total = 0
    bg_all_stopped = True
    handled_ids: set[int] = set()
    handled_idents: set[Any] = set()

    def _safe_add_ident(ident_val: Any) -> None:
        if ident_val is None:
            return
        try:
            handled_idents.add(ident_val)
        except TypeError:
            pass

    def _mark_handled(obj: Any) -> None:
        if obj is None:
            return
        handled_ids.add(id(obj))
        real_obj = getattr(obj, "_real", None)
        if real_obj is not None:
            handled_ids.add(id(real_obj))
            _safe_add_ident(_handle_identity(real_obj))
        _safe_add_ident(_handle_identity(obj))

    lazy_providers = sorted(
        qfe._qf_cache_reg.CACHE_REGISTRY.list_lazy_wrapper_providers(),
        key=lambda p: _kind_order.get(p.kind, 3),
    )
    for prov in lazy_providers:
        try:
            wrappers = prov.list_handles() or ()
        except Exception:  # noqa: BLE001
            continue
        for wrp in wrappers:
            if _is_active_stage_obj(wrp, active_ids, active_idents):
                _mark_handled(wrp)
                continue
            if (prov.kind == "xfm" and getattr(wrp, "current_session", None) is not None) or _is_handle_busy(wrp):
                _mark_handled(wrp)
                continue
            if cancel_bg:
                cancel_fn = getattr(wrp, "cancel_bg_preload", None)
                if callable(cancel_fn):
                    try:
                        if not bool(cancel_fn(wait=True)):
                            bg_all_stopped = False
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] unload_node bg preload cancel skipped: %s", exc)
                        bg_all_stopped = False
            if not getattr(wrp, "materialized", False):
                continue
            _mark_handled(wrp)
            f, _ = _release_single_handle(wrp, mm=mm)
            freed_total += max(0, f)
    return freed_total, bg_all_stopped, handled_ids, handled_idents


def sweep_untracked_native_for_unload_all(
    *,
    preserve_small_cpu_caches: bool | None = None,
) -> int:
    """Unload any idle native handles outside ComfyUI's current_loaded_models during unload_all_models().

    ``preserve_small_cpu_caches``:
      - ``True``: enter ``soft_unload_all_preserve_scope()`` so reopenable FastCLIP caches
        within the global soft cap are retained even when invoked standalone.
      - ``False``: explicitly pass ``preserve_caches=False`` when supported so caches wipe to 0 B.
      - ``None`` (default): defer to any caller-established ``soft_unload_all_preserve_scope()``.
    """
    active_stage = qfe._snapshot_active_stage_patchers()  # noqa: SLF001
    active_ids, active_idents = qfe._expand_protected_identities(active_stage)  # noqa: SLF001
    try:
        import comfy.model_management as mm  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        mm = None

    freed_total = 0

    fc_mod = _loaded_submodule("qf_fast_clip")
    live_clips_fn = getattr(fc_mod, "live_clip_holders", None) if fc_mod is not None else None
    if callable(live_clips_fn):
        from ..clip import holder as _clip_holder  # noqa: PLC0415

        scope_fn = getattr(fc_mod, "soft_unload_all_preserve_scope", None)
        soft_ctx = (
            scope_fn()
            if (preserve_small_cpu_caches is True and callable(scope_fn))
            else contextlib.nullcontext()
        )
        with soft_ctx:
            for hld in live_clips_fn():
                if _is_active_stage_obj(hld, active_ids, active_idents):
                    continue
                f = 0
                ret = False
                had_handle = (not hasattr(hld, "clip_handle")) or (getattr(hld, "clip_handle", None) is not None)
                retire_fn = getattr(hld, "retire_for_full_unload", None)
                if not had_handle:
                    # Idle holder with clip_handle already None (including _retired_for_reopen=True)
                    # may still own GPU-resident Vision ViT; use _qf_post_unload_idle_ran as idempotence latch.
                    if (
                        not getattr(hld, "_qf_post_unload_idle_ran", False)
                        and int(getattr(hld, "_encoding_depth", 0) or 0) == 0
                        and int(getattr(hld, "_active_native_calls", 0) or 0) == 0
                    ):
                        h_lk = getattr(hld, "_lock", None)
                        idle_ok = True
                        if h_lk is not None and callable(getattr(h_lk, "acquire", None)):
                            idle_ok = bool(h_lk.acquire(blocking=False))
                            if idle_ok:
                                h_lk.release()
                        if idle_ok:
                            qfe._run_holder_post_unload_cb(hld, log_obj=_log, context="unload_all_models")  # noqa: SLF001
                    continue
                if callable(retire_fn):
                    before_b = qfe.safe_resident_vram_bytes(hld, non_blocking=True)
                    defer_preserve = (
                        False
                        if preserve_small_cpu_caches is False
                        else (
                            True
                            if preserve_small_cpu_caches is True
                            else _clip_holder.is_soft_unload_all_preserve_active()
                        )
                    )
                    try:
                        if preserve_small_cpu_caches is False and _clip_holder._supports_kwarg(
                            retire_fn, "preserve_caches"
                        ):
                            kw_r = {"preserve_caches": False}
                            if _clip_holder._supports_kwarg(retire_fn, "non_blocking"):
                                kw_r["non_blocking"] = True
                            if _clip_holder._supports_kwarg(retire_fn, "run_bg_cancel"):
                                kw_r["run_bg_cancel"] = False
                            did_retire = bool(retire_fn(**kw_r))
                        else:
                            did_retire = bool(
                                qfe._call_retire_for_full_unload_no_bg(retire_fn, non_blocking=True)  # noqa: SLF001
                            )
                        if did_retire:
                            ret = True
                            f = before_b
                        elif getattr(hld, "clip_handle", None) is not None:
                            mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                            if callable(mark_fn):
                                if mark_fn(preserve_caches=defer_preserve, run_post_unload_cb=False):
                                    ret = True
                                    f = before_b
                            elif callable(getattr(hld, "request_deferred_retire", None)):
                                hld.request_deferred_retire(preserve_caches=defer_preserve)
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] FastCLIP retire during unload_all_models failed: %s", exc)
                if not ret:
                    f, ret = qfe.offload_handle_vram_with_oom_fallback(
                        hld, allow_retire=True, non_blocking=True,
                    )
                if f > 0 or ret:
                    freed_total += max(0, f)
                    qfe._run_holder_post_unload_cb(hld, log_obj=_log, context="unload_all_models")  # noqa: SLF001

    # Retire materialized lazy wrappers (detached DiT, FastVAE, VSR/PSSR/Kandinsky-SR)
    # via 0-D2H retire_for_full_unload BEFORE walking raw native handles.
    lazy_freed, _lazy_bg_ok, handled_ids, handled_idents = _retire_lazy_wrappers_for_full_unload(
        active_ids=active_ids,
        active_idents=active_idents,
        mm=mm,
        cancel_bg=False,
    )
    freed_total += max(0, lazy_freed)

    def _ident_handled(ident_val: Any) -> bool:
        if ident_val is None:
            return False
        try:
            return ident_val in handled_idents
        except TypeError:
            return False

    for vh in qfe.live_vae_handles():
        if _is_active_stage_obj(vh, active_ids, active_idents) or _is_handle_busy(vh):
            continue
        v_ident = _handle_identity(vh)
        if id(vh) in handled_ids or _ident_handled(v_ident):
            continue
        f, ret = qfe.offload_handle_vram_with_oom_fallback(
            vh, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
        )
        if f > 0 or ret:
            freed_total += max(0, f)

    for xh in qfe.live_xfm_handles():
        if _is_active_stage_obj(xh, active_ids, active_idents) or _is_handle_busy(xh):
            continue
        if getattr(xh, "current_session", None) is not None:
            continue
        x_ident = _handle_identity(xh)
        if id(xh) in handled_ids or _ident_handled(x_ident):
            continue
        f, ret = qfe.offload_handle_vram_with_oom_fallback(
            xh,
            qfe.QF_UINT64_MAX,
            allow_retire=(not _is_ref_audio_pending_fail_closed(xh)),
            non_blocking=True,
        )
        if f > 0 or ret:
            freed_total += max(0, f)
            _sync_live_patchers_and_loaded_models(xh, retired=ret, mm=mm)

    return freed_total


def _is_quantfunc_patcher(obj: Any) -> bool:
    return qfe._is_quantfunc_patcher(obj)  # noqa: SLF001


def _collect_connected_targets(items: tuple[Any, ...]) -> tuple[list[Any], list[Any]]:
    """Extract (patchers, raw_handles) from connected ComfyUI objects (MODEL, VAE, CLIP, VSR/PSSR bundles)."""
    patchers: list[Any] = []
    handles: list[Any] = []
    seen_p: set[int] = set()
    seen_h: set[int] = set()
    visited: set[int] = set()

    def _add_patcher(p: Any) -> None:
        if p is not None and id(p) not in seen_p:
            seen_p.add(id(p))
            patchers.append(p)

    def _add_handle(h: Any) -> None:
        if h is not None and id(h) not in seen_h:
            seen_h.add(id(h))
            handles.append(h)

    def _visit(obj: Any) -> None:
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))
        if isinstance(obj, dict):
            for val in obj.values():
                if val is not None and not isinstance(val, (str, bytes, int, float, bool)):
                    _visit(val)
            return
        if isinstance(obj, (list, tuple, set)):
            for val in obj:
                if val is not None and not isinstance(val, (str, bytes, int, float, bool)):
                    _visit(val)
            return
        if _is_quantfunc_patcher(obj):
            _add_patcher(obj)
            fb_vae = getattr(getattr(obj, "model", None), "_fallback_vae", None)
            if fb_vae is not None:
                _visit(fb_vae)
            return
        patcher = getattr(obj, "patcher", None)
        if patcher is not None:
            if _is_quantfunc_patcher(patcher):
                _add_patcher(patcher)
            elif callable(getattr(patcher, "partially_unload", None)):
                _add_patcher(patcher)
        for attr in ("first_stage_model", "cond_stage_model", "model", "_fallback_vae", "_qf", "_qf_clip_holder", "xfm", "vae", "audio_vae"):
            sub = getattr(obj, attr, None)
            if sub is not None and sub is not obj:
                if _is_quantfunc_patcher(sub):
                    _add_patcher(sub)
                elif callable(getattr(sub, "unload_vram", None)) or callable(getattr(sub, "retire_for_full_unload", None)):
                    _add_handle(sub)
                elif hasattr(sub, "_qf") or hasattr(sub, "_qf_clip_holder") or hasattr(sub, "_fallback_vae") or hasattr(sub, "patcher"):
                    _visit(sub)
        if (
            callable(getattr(obj, "unload_vram", None))
            or callable(getattr(obj, "retire_for_full_unload", None))
        ):
            _add_handle(obj)

    for item in items:
        _visit(item)
    return patchers, handles


def _release_single_handle(
    handle: Any, *, mm: Any = None, sync_target: Any = None
) -> tuple[int, bool]:
    """Tier-2 release_all for one handle, respecting reference_audio_pending() and multi-consumer sharing."""
    sync_obj = sync_target if sync_target is not None else handle
    had_clip_handle = getattr(handle, "clip_handle", None) is not None
    before = qfe.safe_resident_vram_bytes(handle, non_blocking=True)
    retired_during_probe = had_clip_handle and getattr(handle, "clip_handle", None) is None
    pending = _is_ref_audio_pending_fail_closed(handle)
    if pending:
        _log.warning(
            "[qf_native] release_all skipped destructive retire while reference audio is pending; offloading VRAM safely."
        )
        if not _close_session_best_effort(handle):
            return 0, False
        freed, _ = qfe.offload_handle_vram_with_oom_fallback(
            handle, qfe.QF_UINT64_MAX, allow_retire=False, non_blocking=True,
        )
        if freed > 0 or qfe.safe_resident_vram_bytes(handle, non_blocking=True) == 0:
            _sync_live_patchers_and_loaded_models(sync_obj, retired=False, mm=mm)
        return freed, False

    if not hasattr(handle, "clip_handle") and _is_handle_busy(handle):
        return 0, False

    if not _close_session_best_effort(handle):
        return 0, False

    retire_fn = getattr(handle, "retire_for_full_unload", None)
    if callable(retire_fn):
        try:
            retired = qfe._call_retire_for_full_unload_no_bg(retire_fn, non_blocking=True)  # noqa: SLF001
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] retire_for_full_unload failed during release_all: %s", exc)
            retired = False
        if retired:
            qfe._run_holder_post_unload_cb(handle, log_obj=_log, context="post-retire release_all")  # noqa: SLF001
            _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
            return before, True
        if retired_during_probe:
            # Deferred soft-retire completed inside safe_resident_vram_bytes() (which already invoked
            # _post_unload_cb) and retire_for_full_unload() above cleared any preserved CPU caches.
            _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
            return before, True
        if not had_clip_handle and hasattr(handle, "clip_handle"):
            if (
                int(getattr(handle, "_encoding_depth", 0) or 0) == 0
                and int(getattr(handle, "_active_native_calls", 0) or 0) == 0
            ):
                h_lk = getattr(handle, "_lock", None)
                idle_ok = True
                if h_lk is not None and callable(getattr(h_lk, "acquire", None)):
                    idle_ok = bool(h_lk.acquire(blocking=False))
                    if idle_ok:
                        h_lk.release()
                if idle_ok:
                    qfe._run_holder_post_unload_cb(handle, log_obj=_log, context="post-retire release_all")  # noqa: SLF001
                    _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
                    return 0, True
        if getattr(handle, "clip_handle", None) is not None:
            mark_fn = getattr(handle, "mark_deferred_soft_retire", None)
            if callable(mark_fn):
                if mark_fn(preserve_caches=False, run_post_unload_cb=False):
                    qfe._run_holder_post_unload_cb(handle, log_obj=_log, context="post-retire release_all")  # noqa: SLF001
                    _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
                    return before, True
            elif callable(getattr(handle, "request_deferred_retire", None)):
                handle.request_deferred_retire(preserve_caches=False)
        if _is_handle_busy(handle):
            return 0, False
        freed, _ = qfe.offload_handle_vram_with_oom_fallback(
            handle, qfe.QF_UINT64_MAX, allow_retire=False, non_blocking=True,
        )
        if freed > 0 or qfe.safe_resident_vram_bytes(handle, non_blocking=True) == 0:
            _sync_live_patchers_and_loaded_models(sync_obj, retired=False, mm=mm)
        return freed, False

    close_idle_fn = getattr(handle, "close_if_idle", None)
    if hasattr(handle, "clip_handle") and callable(close_idle_fn):
        try:
            if not bool(close_idle_fn(non_blocking=True)):
                return 0, False
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] FastCLIP close failed during release_all: %s", exc)
            return 0, False
        qfe._run_holder_post_unload_cb(handle, log_obj=_log, context="post-close release_all")  # noqa: SLF001
        try:
            _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] FastCLIP post-close sync failed during release_all: %s", exc)
        return before, True

    if hasattr(handle, "clip_handle") and callable(getattr(handle, "close", None)):
        lock = getattr(handle, "_lock", None)
        acquired = False
        if lock is not None:
            acquired = lock.acquire(blocking=False)
            if not acquired:
                return 0, False
        try:
            if int(getattr(handle, "_encoding_depth", 0) or 0) > 0:
                return 0, False
            handle.close()
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] FastCLIP close failed during release_all: %s", exc)
            return 0, False
        finally:
            if acquired and lock is not None:
                lock.release()
        qfe._run_holder_post_unload_cb(handle, log_obj=_log, context="post-close release_all")  # noqa: SLF001
        try:
            _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] FastCLIP post-close sync failed during release_all: %s", exc)
        return before, True

    destroy_fn = getattr(handle, "destroy", None)
    if (
        callable(destroy_fn)
        and getattr(handle, "current_session", None) is None
        and not qfe._is_raw_handle_shared_in_caches(handle)  # noqa: SLF001
    ):
        try:
            destroy_fn()
            _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
            return before, True
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] handle destroy failed during release_all: %s", exc)

    freed, ret = qfe.offload_handle_vram_with_oom_fallback(
        handle, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
    )
    if ret or freed > 0 or qfe.safe_resident_vram_bytes(handle) == 0:
        _sync_live_patchers_and_loaded_models(sync_obj, retired=ret, mm=mm)
    return freed, ret


def _is_reloadable_vae_or_upscaler(patcher: Any, eng: Any) -> bool:
    """Return True for reloadable VAE/AudioVAE/Upscaler handles using fromCapiReloadableBytes."""
    mdl = getattr(patcher, "model", None) if patcher is not None else None
    if bool(getattr(patcher, "_qf_is_vae_patcher", False)) or bool(
        getattr(mdl, "_qf_is_native_vae", False)
    ) or bool(getattr(mdl, "_qf_is_minimax_h3_video_vae", False)):
        return True
    if eng is None:
        return False
    if hasattr(eng, "_is_audio") or hasattr(eng, "upscaler"):
        return True
    return hasattr(eng, "vae") and not hasattr(eng, "xfm")


def _offload_patcher_to_ram(patcher: Any, *, mm: Any = None) -> int:
    eng_fn = getattr(patcher, "_engine", None)
    eng = eng_fn() if callable(eng_fn) else getattr(patcher, "_qf_clip_holder", None)
    if eng is None and hasattr(patcher, "model"):
        eng = getattr(patcher.model, "_qf", None)
    freed = 0
    ret_from_fallback = False
    is_reloadable = _is_reloadable_vae_or_upscaler(patcher, eng)
    if is_reloadable and eng is not None:
        if not _close_session_best_effort(eng):
            return 0
        if callable(getattr(patcher, "partially_unload", None)) and getattr(patcher, "_torch_model_size", lambda: 0)() > 0:
            freed = int(patcher.partially_unload(getattr(patcher, "offload_device", None), math.inf) or 0)
        else:
            # 0ULL -> Engine FullEvict (0 B D2H, keeps HostWeightBackupSlab warm).
            freed, ret_from_fallback = qfe.offload_handle_vram_with_oom_fallback(
                eng, 0, allow_retire=True, non_blocking=True,
            )
    elif callable(getattr(patcher, "partially_unload", None)):
        offload_dev = getattr(patcher, "offload_device", None)
        freed = int(patcher.partially_unload(offload_dev, math.inf) or 0)
    elif eng is not None:
        if not _close_session_best_effort(eng):
            return 0
        freed, ret_from_fallback = qfe.offload_handle_vram_with_oom_fallback(
            eng, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
        )
    retired = (
        ret_from_fallback
        or (
            eng is not None
            and getattr(eng, "_real", None) is None
            and callable(getattr(eng, "retire_for_full_unload", None))
        )
        or bool(getattr(eng, "_closed", False))
    )
    after_res = qfe.safe_resident_vram_bytes(eng) if (eng is not None and not retired) else 0
    session_still_open = eng is not None and getattr(eng, "current_session", None) is not None
    if not session_still_open and (retired or after_res == 0):
        _sync_live_patchers_and_loaded_models(patcher, retired=retired, mm=mm)
    return freed


def unload_quantfunc_vram(
    mode: str = "offload_to_ram",
    target: str = "all",
    *,
    any_val: Any = None,
    model: Any = None,
    vae: Any = None,
    clip: Any = None,
) -> int:
    """Explicitly offload or release QuantFunc native GPU VRAM with full ComfyUI accounting sync."""
    if not isinstance(mode, str) or mode not in VALID_UNLOAD_MODES:
        raise ValueError(
            f"QuantFuncUnloadVRAM: invalid mode {mode!r}; expected one of {list(VALID_UNLOAD_MODES)}"
        )
    if not isinstance(target, str) or target not in VALID_UNLOAD_TARGETS:
        raise ValueError(
            f"QuantFuncUnloadVRAM: invalid target {target!r}; expected one of {list(VALID_UNLOAD_TARGETS)}"
        )

    try:
        import comfy.model_management as mm  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        mm = None

    active_stage = qfe._snapshot_active_stage_patchers()  # noqa: SLF001
    active_ids, active_idents = qfe._expand_protected_identities(active_stage)  # noqa: SLF001

    freed_total = 0
    _le_mod = _lazy_engine_mod()
    bg_barrier_fn = getattr(_le_mod, "bg_preload_unload_barrier", None) if _le_mod is not None else None
    with bg_barrier_fn() if callable(bg_barrier_fn) else contextlib.nullcontext():
        return _unload_quantfunc_vram_under_barrier(
            mode=mode,
            target=target,
            mm=mm,
            active_ids=active_ids,
            active_idents=active_idents,
            any_val=any_val,
            model=model,
            vae=vae,
            clip=clip,
        )


def _unload_quantfunc_vram_under_barrier(
    *,
    mode: str,
    target: str,
    mm: Any,
    active_ids: set[int],
    active_idents: set[Any],
    any_val: Any = None,
    model: Any = None,
    vae: Any = None,
    clip: Any = None,
) -> int:
    freed_total = 0
    bg_all_stopped = True
    wu_all_stopped = True

    def _cancel_bg_obj(obj: Any) -> bool:
        fn = getattr(obj, "cancel_bg_preload", None)
        if not callable(fn):
            return True
        try:
            return bool(fn(wait=True))
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] unload_node bg preload cancel skipped: %s", exc)
            return False

    def _cancel_all_unprotected_bg_preloads() -> bool:
        stopped = True
        for prov_lw in qfe._qf_cache_reg.CACHE_REGISTRY.list_lazy_wrapper_providers():
            try:
                lw_list = prov_lw.list_handles() or ()
            except Exception:  # noqa: BLE001
                continue
            for wrp in lw_list:
                if _is_active_stage_obj(wrp, active_ids, active_idents):
                    continue
                if not _cancel_bg_obj(wrp):
                    stopped = False
        return stopped

    def _cancel_warmup(*, clear_done: bool) -> bool:
        fn = getattr(qfe, "cancel_torch_cuda_warmup", None)
        if not callable(fn):
            return True
        try:
            return bool(fn(wait=True, clear_done=clear_done))
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] unload_node torch warmup cancel skipped: %s", exc)
            return False

    if target == "connected_only":
        patchers, raw_handles = _collect_connected_targets((model, vae, clip, any_val))
        if not patchers and not raw_handles:
            return 0
        handled_idents: set[Any] = set()
        handled_ids: set[int] = set()

        for p in patchers:
            if _is_active_stage_obj(p, active_ids, active_idents):
                continue
            eng_fn = getattr(p, "_engine", None)
            eng = eng_fn() if callable(eng_fn) else getattr(p, "_qf_clip_holder", None)
            if eng is None and hasattr(p, "model"):
                eng = getattr(p.model, "_qf", None)
            if eng is not None:
                if not _cancel_bg_obj(eng):
                    bg_all_stopped = False
                handled_ids.add(id(eng))
                real = getattr(eng, "_real", None)
                if real is not None:
                    handled_ids.add(id(real))
                ident = _handle_identity(eng)
                if ident is not None:
                    handled_idents.add(ident)
            if mode == "offload_to_ram":
                freed_total += _offload_patcher_to_ram(p, mm=mm)
            else:
                if eng is not None:
                    f, _ret = _release_single_handle(eng, mm=mm, sync_target=p)
                    freed_total += max(0, f)
                else:
                    freed_total += _offload_patcher_to_ram(p, mm=mm)

        for h in raw_handles:
            if _is_active_stage_obj(h, active_ids, active_idents):
                continue
            if not _cancel_bg_obj(h):
                bg_all_stopped = False
            ident = _handle_identity(h)
            if id(h) in handled_ids or (ident is not None and ident in handled_idents):
                continue
            handled_ids.add(id(h))
            if ident is not None:
                handled_idents.add(ident)
            if mode == "offload_to_ram":
                if not _close_session_best_effort(h):
                    continue
                req_bytes = 0 if _is_reloadable_vae_or_upscaler(None, h) else qfe.QF_UINT64_MAX
                f, ret = qfe.offload_handle_vram_with_oom_fallback(
                    h, req_bytes, allow_retire=True, non_blocking=True,
                )
                freed_total += max(0, f)
                if ret or f > 0 or qfe.safe_resident_vram_bytes(h) == 0:
                    _sync_live_patchers_and_loaded_models(h, retired=ret, mm=mm)
            else:
                f, _ = _release_single_handle(h, mm=mm)
                freed_total += max(0, f)

        if bg_all_stopped:
            drain_fn = getattr(qfe, "_drain_deferred_raw_c_destroys", None)
            if callable(drain_fn):
                drain_fn()
        for _cast_fn_name in (
            "release_comfy_stream_cast_buffers",
            "release_comfy_aimdo_cast_buffers",
        ):
            _cast_fn = getattr(qfe, _cast_fn_name, None)
            if callable(_cast_fn):
                try:
                    _cast_fn(mm, flush_cache=False)
                except Exception:  # noqa: BLE001
                    pass
        if bg_all_stopped:
            _flush_active_cuda_caches(mm)
        return freed_total

    # target == "all"
    unload_ctx = qfe._qf_cache_reg.UnloadContext(
        mode=mode,
        device_id=None,
        active_ids=frozenset(active_ids),
        active_idents=frozenset(active_idents),
        mm=mm,
        preserve_small_cpu_caches=(mode != "release_all"),
    )
    if mode == "release_all":
        if not _cancel_all_unprotected_bg_preloads():
            bg_all_stopped = False
        if not _cancel_warmup(clear_done=True):
            wu_all_stopped = False
        if mm is not None and callable(getattr(mm, "unload_all_models", None)):
            pre_loaded = _snapshot_loaded_models_vram(mm, active_ids, active_idents)
            with _hard_release_all_scope() as hard_acc:
                mm.unload_all_models()
            if hard_acc[1]:
                freed_total += max(0, hard_acc[0])
            else:
                freed_total += _measure_unloaded_models_vram(pre_loaded, mm)
        _kind_order = {"clip": 0, "vae": 1, "xfm": 2}
        # Retire surviving materialized lazy wrappers (including ones previously popped
        # from mm.current_loaded_models by mm.free_memory() / detach(unpatch_all=False))
        # BEFORE draining caches and raw handles so wrappers detach cleanly without dead refs.
        lazy_freed, lazy_bg_ok, lazy_ids, lazy_idents = _retire_lazy_wrappers_for_full_unload(
            active_ids=active_ids,
            active_idents=active_idents,
            mm=mm,
            cancel_bg=True,
        )
        if not lazy_bg_ok:
            bg_all_stopped = False
        freed_total += max(0, lazy_freed)
        freed_total += max(0, int(qfe._qf_cache_reg.CACHE_REGISTRY.release_all_caches(unload_ctx) or 0))
        providers = sorted(
            qfe._qf_cache_reg.CACHE_REGISTRY.list_handle_providers(),
            key=lambda p: _kind_order.get(p.kind, 3),
        )
        seen_provider_names = set()
        for prov in providers:
            seen_provider_names.add(prov.name)
            try:
                handles = prov.list_handles() or ()
            except Exception:  # noqa: BLE001
                continue
            for hld in handles:
                if _is_active_stage_obj(hld, active_ids, active_idents):
                    continue
                if id(hld) in lazy_ids:
                    continue
                h_ident = _handle_identity(hld)
                if h_ident is not None:
                    try:
                        if h_ident in lazy_idents:
                            continue
                    except TypeError:
                        pass
                if _is_handle_busy(hld):
                    continue
                if prov.kind == "xfm" and getattr(hld, "current_session", None) is not None:
                    continue
                f, _ = _release_single_handle(hld, mm=mm)
                freed_total += max(0, f)
        if "qf_fast_clip.clip_holders" not in seen_provider_names:
            fc_mod = _loaded_submodule("qf_fast_clip")
            live_clips_fn = getattr(fc_mod, "live_clip_holders", None) if fc_mod is not None else None
            if callable(live_clips_fn):
                for hld in live_clips_fn():
                    if _is_active_stage_obj(hld, active_ids, active_idents):
                        continue
                    f, _ = _release_single_handle(hld, mm=mm)
                    freed_total += max(0, f)
        if bg_all_stopped:
            drain_fn = getattr(qfe, "_drain_deferred_raw_c_destroys", None)
            if callable(drain_fn):
                drain_fn()
        for _cast_fn_name in (
            "release_comfy_stream_cast_buffers",
            "release_comfy_aimdo_cast_buffers",
        ):
            _cast_fn = getattr(qfe, _cast_fn_name, None)
            if callable(_cast_fn):
                try:
                    _cast_fn(mm, flush_cache=False)
                except Exception:  # noqa: BLE001
                    pass
        if bg_all_stopped and wu_all_stopped:
            _flush_active_cuda_caches(mm)
        return freed_total

    # mode == "offload_to_ram", target == "all"
    # Cancel background DiT preloads and warmup BEFORE CACHE_REGISTRY.offload_all_vram(unload_ctx).
    if not _cancel_all_unprotected_bg_preloads():
        bg_all_stopped = False
    if not _cancel_warmup(clear_done=False):
        wu_all_stopped = False

    handled_idents = set()
    handled_ids = set()

    def _record_handled(obj: Any) -> None:
        if obj is None:
            return
        handled_ids.add(id(obj))
        real = getattr(obj, "_real", None)
        if real is not None:
            handled_ids.add(id(real))
        ident = _handle_identity(obj)
        if ident is not None:
            handled_idents.add(ident)

    if mm is not None:
        loaded_list = getattr(mm, "current_loaded_models", None)
        if isinstance(loaded_list, list):
            for lm in list(loaded_list):
                mp = getattr(lm, "model", None)
                if not _is_quantfunc_patcher(mp):
                    continue
                if _is_active_stage_obj(mp, active_ids, active_idents):
                    continue
                eng_fn = getattr(mp, "_engine", None)
                eng = eng_fn() if callable(eng_fn) else getattr(mp, "_qf_clip_holder", None)
                if eng is None and hasattr(mp, "model"):
                    eng = getattr(mp.model, "_qf", None)
                _record_handled(mp)
                _record_handled(eng)
                freed_total += _offload_patcher_to_ram(mp, mm=mm)

    qfmp = _loaded_submodule("qf_modelpatcher")
    if qfmp is not None:
        plock = getattr(qfmp, "_LIVE_PATCHERS_LOCK", None)
        pset = getattr(qfmp, "_LIVE_PATCHERS", None)
        if plock is not None and pset is not None:
            with plock:
                live_patchers = list(pset)
            for p in live_patchers:
                if _is_active_stage_obj(p, active_ids, active_idents):
                    continue
                eng_fn = getattr(p, "_engine", None)
                eng = eng_fn() if callable(eng_fn) else None
                ident = _handle_identity(eng) if eng is not None else _handle_identity(p)
                if id(p) in handled_ids or (eng is not None and id(eng) in handled_ids) or (ident is not None and ident in handled_idents):
                    continue
                _record_handled(p)
                _record_handled(eng)
                freed_total += _offload_patcher_to_ram(p, mm=mm)

    clip_node_mod = _qf_fac_u.loaded_internal_submodule("clip.node", __package__)
    clip_cache_map = getattr(clip_node_mod, "_CLIP_CACHE", None) if clip_node_mod is not None else None
    if isinstance(clip_cache_map, dict) and clip_cache_map:
        for cached_clip in list(clip_cache_map.values()):
            c_hld = getattr(cached_clip, "_qf_fast_clip_holder", None)
            if c_hld is not None and not _is_active_stage_obj(c_hld, active_ids, active_idents):
                _record_handled(c_hld)
    freed_total += max(0, int(qfe._qf_cache_reg.CACHE_REGISTRY.offload_all_vram(unload_ctx) or 0))

    _kind_order = {"clip": 0, "vae": 1, "xfm": 2}
    providers = sorted(
        qfe._qf_cache_reg.CACHE_REGISTRY.list_handle_providers(),
        key=lambda p: _kind_order.get(p.kind, 3),
    )
    seen_provider_names = set()
    for prov in providers:
        seen_provider_names.add(prov.name)
        try:
            handles = prov.list_handles() or ()
        except Exception:  # noqa: BLE001
            continue
        for hld in handles:
            if _is_active_stage_obj(hld, active_ids, active_idents):
                continue
            if prov.kind == "xfm" and getattr(hld, "current_session", None) is not None:
                continue
            ident = _handle_identity(hld)
            if id(hld) in handled_ids or (ident is not None and ident in handled_idents):
                continue
            _record_handled(hld)
            if prov.kind == "clip":
                f, ret = qfe.offload_handle_vram_with_oom_fallback(
                    hld, allow_retire=True, non_blocking=True,
                )
                freed_total += max(0, f)
                if f > 0 or ret:
                    qfe._run_holder_post_unload_cb(hld, log_obj=_log, context="offload_to_ram")  # noqa: SLF001
                elif (
                    getattr(hld, "clip_handle", None) is None
                    and int(getattr(hld, "_encoding_depth", 0) or 0) == 0
                    and int(getattr(hld, "_active_native_calls", 0) or 0) == 0
                ):
                    h_lk = getattr(hld, "_lock", None)
                    idle_ok = True
                    if h_lk is not None and callable(getattr(h_lk, "acquire", None)):
                        idle_ok = bool(h_lk.acquire(blocking=False))
                        if idle_ok:
                            h_lk.release()
                    if idle_ok:
                        qfe._run_holder_post_unload_cb(hld, log_obj=_log, context="offload_to_ram")  # noqa: SLF001
            elif prov.kind == "xfm":
                f, ret = qfe.offload_handle_vram_with_oom_fallback(
                    hld, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
                )
                freed_total += max(0, f)
                if ret or f > 0 or qfe.safe_resident_vram_bytes(hld) == 0:
                    _sync_live_patchers_and_loaded_models(hld, retired=ret, mm=mm)
            else:
                req_bytes = 0 if (
                    prov.kind in ("vae", "upscaler") or _is_reloadable_vae_or_upscaler(None, hld)
                ) else qfe.QF_UINT64_MAX
                f, _ = qfe.offload_handle_vram_with_oom_fallback(
                    hld, req_bytes, allow_retire=True, non_blocking=True,
                )
                freed_total += max(0, f)

    if "qf_fast_clip.clip_holders" not in seen_provider_names:
        fc_mod = _loaded_submodule("qf_fast_clip")
        live_clips_fn = getattr(fc_mod, "live_clip_holders", None) if fc_mod is not None else None
        if callable(live_clips_fn):
            for hld in live_clips_fn():
                if _is_active_stage_obj(hld, active_ids, active_idents):
                    continue
                ident = _handle_identity(hld)
                if id(hld) in handled_ids or (ident is not None and ident in handled_idents):
                    continue
                _record_handled(hld)
                f, ret = qfe.offload_handle_vram_with_oom_fallback(
                    hld, allow_retire=True, non_blocking=True,
                )
                freed_total += max(0, f)
                if f > 0 or ret:
                    qfe._run_holder_post_unload_cb(hld, log_obj=_log, context="offload_to_ram")  # noqa: SLF001

    if bg_all_stopped:
        drain_fn = getattr(qfe, "_drain_deferred_raw_c_destroys", None)
        if callable(drain_fn):
            drain_fn()
    if bg_all_stopped and wu_all_stopped:
        _flush_active_cuda_caches(mm)
    return freed_total


@qfe.console_safe_methods
class QuantFuncUnloadVRAM:
    """Explicit ComfyUI node to offload QuantFunc GPU VRAM to system RAM or release models completely."""

    CATEGORY = "QuantFunc/Memory"
    RETURN_TYPES = (_ANY_TYPE,)
    RETURN_NAMES = ("any",)
    OUTPUT_TOOLTIPS = ("Unmodified passthrough of the connected 'any' input for execution ordering.",)
    FUNCTION = "unload"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Releases GPU memory held by QuantFunc models between workflow stages. "
        "Use 'offload_to_ram' to keep fast warm reload in system RAM, or 'release_all' to free both GPU and system memory."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (
                    list(VALID_UNLOAD_MODES),
                    {
                        "default": "offload_to_ram",
                        "tooltip": (
                            "offload_to_ram frees GPU memory while keeping fast warm reload in host RAM; "
                            "release_all frees both GPU and host memory."
                        ),
                    },
                ),
                "target": (
                    list(VALID_UNLOAD_TARGETS),
                    {
                        "default": "all",
                        "tooltip": (
                            "all affects every idle QuantFunc model; "
                            "connected_only affects only models wired to this node."
                        ),
                    },
                ),
            },
            "optional": {
                "any": (
                    _ANY_TYPE,
                    {
                        "tooltip": "Optional passthrough value used to enforce execution order between workflow stages.",
                    },
                ),
                "model": (
                    "MODEL",
                    {
                        "tooltip": "Optional QuantFunc model to unload when target is 'connected_only'.",
                    },
                ),
                "vae": (
                    "VAE",
                    {
                        "tooltip": "Optional QuantFunc VAE to unload when target is 'connected_only'.",
                    },
                ),
                "clip": (
                    "CLIP",
                    {
                        "tooltip": "Optional QuantFunc CLIP to unload when target is 'connected_only'.",
                    },
                ),
            },
        }

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        del args, kwargs
        return float("nan")

    def unload(self, mode="offload_to_ram", target="all", any=None, model=None, vae=None, clip=None):  # noqa: A002
        before = None
        after = None
        try:
            before = qfe.get_vram_telemetry()
        except Exception as exc:  # noqa: BLE001
            _log.debug("[qf_telemetry] pre-unload telemetry skipped: %s", exc)
        t0 = time.monotonic()
        freed = unload_quantfunc_vram(mode=mode, target=target, any_val=any, model=model, vae=vae, clip=clip)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        try:
            after = qfe.get_vram_telemetry()
            rec = qfe.record_last_unload_telemetry(
                mode=mode,
                target=target,
                freed_bytes=int(freed or 0),
                elapsed_ms=elapsed_ms,
                before=before,
                after=after,
            )
            _log.info(
                "[qf_telemetry] unload mode=%s target=%s freed_bytes=%d elapsed_ms=%.2f "
                "before_resident_bytes=%s after_resident_bytes=%s before_source=%s after_source=%s",
                rec["mode"],
                rec["target"],
                rec["freed_bytes"],
                rec["elapsed_ms"],
                rec["before_resident_bytes"],
                rec["after_resident_bytes"],
                rec["before_source"],
                rec["after_source"],
            )
        except Exception as exc:  # noqa: BLE001
            _log.debug("[qf_telemetry] post-unload telemetry skipped: %s", exc)
        return (any,)
