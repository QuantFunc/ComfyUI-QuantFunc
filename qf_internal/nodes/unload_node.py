"""qf_unload -- Explicit VRAM offload / release node and untracked-handle reclaim helpers."""

from __future__ import annotations

import math
import sys
from typing import Any

from .. import _facade as _qf_fac_u
from ..runtime_policy import _engine_facade as qfe

_log = qfe.logger(__name__)

VALID_UNLOAD_MODES: tuple[str, ...] = ("offload_to_ram", "release_all")
VALID_UNLOAD_TARGETS: tuple[str, ...] = ("all", "connected_only")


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


def _is_active_stage_obj(obj: Any, active_ids: set[int], active_idents: set[Any]) -> bool:
    if obj is None:
        return False
    if id(obj) in active_ids:
        return True
    ident = _handle_identity(obj)
    if ident is not None and ident in active_idents:
        return True
    eng = getattr(obj, "_qf", None) or getattr(obj, "_qf_clip_holder", None)
    if eng is not None:
        if id(eng) in active_ids:
            return True
        e_ident = _handle_identity(eng)
        if e_ident is not None and e_ident in active_idents:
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
            if hasattr(mdl, "_qf_evicted_since_last_session"):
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

    # 1) Idle Upscaler caches (H3 Latent Upscaler + Open-H3-Regenerate).
    for mod_name, fn_name in (
        ("qf_h3_latent_upscaler", "unload_native_upscaler_cache_vram"),
        ("qf_openh3_regenerate", "unload_upscaler_cache_vram"),
    ):
        mod = _loaded_submodule(mod_name)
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

    # 3) Idle native VAEs / AudioVAEs / VSR VAEs / PSSR VAEs.
    for vh in qfe.live_vae_handles():
        if _handle_device_id(vh) != dev_id or _is_protected(vh):
            continue
        if qfe.safe_resident_vram_bytes(vh, non_blocking=True) <= 0:
            continue
        f, ret = qfe.offload_handle_vram_with_oom_fallback(
            vh, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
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


def sweep_untracked_native_for_unload_all() -> int:
    """Unload any idle native handles outside ComfyUI's current_loaded_models during unload_all_models()."""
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
        for hld in live_clips_fn():
            if _is_active_stage_obj(hld, active_ids, active_idents):
                continue
            f = 0
            ret = False
            retire_fn = getattr(hld, "retire_for_full_unload", None)
            if callable(retire_fn):
                before_b = qfe.safe_resident_vram_bytes(hld, non_blocking=True)
                try:
                    if qfe._call_retire_for_full_unload(retire_fn, non_blocking=True):  # noqa: SLF001
                        ret = True
                        f = before_b
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] FastCLIP retire during unload_all_models failed: %s", exc)
            if not ret:
                f, ret = qfe.offload_handle_vram_with_oom_fallback(
                    hld, allow_retire=True, non_blocking=True,
                )
            if f > 0 or ret:
                freed_total += max(0, f)
                qfe._run_holder_post_unload_cb(hld, log_obj=_log, context="unload_all_models")  # noqa: SLF001

    for vh in qfe.live_vae_handles():
        if _is_active_stage_obj(vh, active_ids, active_idents):
            continue
        f, ret = 0, False
        retire_fn = getattr(vh, "retire_for_full_unload", None)
        if callable(retire_fn):
            before_b = qfe.safe_resident_vram_bytes(vh, non_blocking=True)
            try:
                if qfe._call_retire_for_full_unload(retire_fn, non_blocking=True):  # noqa: SLF001
                    ret, f = True, before_b
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] VAE retire during unload_all_models failed: %s", exc)
        if not ret:
            f, ret = qfe.offload_handle_vram_with_oom_fallback(
                vh, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
            )
        if f > 0 or ret:
            freed_total += max(0, f)

    for xh in qfe.live_xfm_handles():
        if _is_active_stage_obj(xh, active_ids, active_idents):
            continue
        if getattr(xh, "current_session", None) is not None:
            continue
        f, ret = 0, False
        if not _is_ref_audio_pending_fail_closed(xh):
            retire_fn = getattr(xh, "retire_for_full_unload", None)
            if callable(retire_fn):
                before_b = qfe.safe_resident_vram_bytes(xh, non_blocking=True)
                try:
                    if qfe._call_retire_for_full_unload(retire_fn, non_blocking=True):  # noqa: SLF001
                        ret, f = True, before_b
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] XFM retire during unload_all_models failed: %s", exc)
        if not ret:
            f, ret = qfe.offload_handle_vram_with_oom_fallback(
                xh, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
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
    before = qfe.safe_resident_vram_bytes(handle, non_blocking=True)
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

    if not _close_session_best_effort(handle):
        return 0, False

    retire_fn = getattr(handle, "retire_for_full_unload", None)
    if callable(retire_fn):
        try:
            retired = qfe._call_retire_for_full_unload(retire_fn, non_blocking=True)  # noqa: SLF001
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] retire_for_full_unload failed during release_all: %s", exc)
            retired = False
        if retired:
            qfe._run_holder_post_unload_cb(handle, log_obj=_log, context="post-retire release_all")  # noqa: SLF001
            _sync_live_patchers_and_loaded_models(sync_obj, retired=True, mm=mm)
            return before, True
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


def _offload_patcher_to_ram(patcher: Any, *, mm: Any = None) -> int:
    eng_fn = getattr(patcher, "_engine", None)
    eng = eng_fn() if callable(eng_fn) else getattr(patcher, "_qf_clip_holder", None)
    if eng is None and hasattr(patcher, "model"):
        eng = getattr(patcher.model, "_qf", None)
    freed = 0
    ret_from_fallback = False
    if callable(getattr(patcher, "partially_unload", None)):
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
            ident = _handle_identity(h)
            if id(h) in handled_ids or (ident is not None and ident in handled_idents):
                continue
            handled_ids.add(id(h))
            if ident is not None:
                handled_idents.add(ident)
            if mode == "offload_to_ram":
                if not _close_session_best_effort(h):
                    continue
                f, ret = qfe.offload_handle_vram_with_oom_fallback(
                    h, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
                )
                freed_total += max(0, f)
                if ret or f > 0 or qfe.safe_resident_vram_bytes(h) == 0:
                    _sync_live_patchers_and_loaded_models(h, retired=ret, mm=mm)
            else:
                f, _ = _release_single_handle(h, mm=mm)
                freed_total += max(0, f)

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
        _flush_active_cuda_caches(mm)
        return freed_total

    # target == "all"
    unload_ctx = qfe._qf_cache_reg.UnloadContext(
        mode=mode,
        device_id=None,
        active_ids=frozenset(active_ids),
        active_idents=frozenset(active_idents),
        mm=mm,
    )
    if mode == "release_all":
        if mm is not None and callable(getattr(mm, "unload_all_models", None)):
            mm.unload_all_models()
        _kind_order = {"clip": 0, "vae": 1, "xfm": 2}
        # Retire surviving materialized lazy wrappers (including ones previously popped
        # from mm.current_loaded_models by mm.free_memory() / detach(unpatch_all=False))
        # BEFORE draining caches and raw handles so wrappers detach cleanly without dead refs.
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
                    continue
                if prov.kind == "xfm" and getattr(wrp, "current_session", None) is not None:
                    continue
                if not getattr(wrp, "materialized", False):
                    continue
                f, _ = _release_single_handle(wrp, mm=mm)
                freed_total += max(0, f)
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
        _flush_active_cuda_caches(mm)
        return freed_total

    # mode == "offload_to_ram", target == "all"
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
            elif prov.kind == "xfm":
                f, ret = qfe.offload_handle_vram_with_oom_fallback(
                    hld, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
                )
                freed_total += max(0, f)
                if ret or f > 0 or qfe.safe_resident_vram_bytes(hld) == 0:
                    _sync_live_patchers_and_loaded_models(hld, retired=ret, mm=mm)
            else:
                f, _ = qfe.offload_handle_vram_with_oom_fallback(
                    hld, qfe.QF_UINT64_MAX, allow_retire=True, non_blocking=True,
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

    drain_fn = getattr(qfe, "_drain_deferred_raw_c_destroys", None)
    if callable(drain_fn):
        drain_fn()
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
        unload_quantfunc_vram(mode=mode, target=target, any_val=any, model=model, vae=vae, clip=clip)
        return (any,)
