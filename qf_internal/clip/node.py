"""L2 FastCLIP submodule `node`."""
from __future__ import annotations

from collections import OrderedDict
from ..capi import abi_helpers as _cabi
import os
import stat
import threading
from typing import Any

from . import probe_config as _pc
from . import holder as _hl
from . import comfy_adapter as _ca
from ..capi import structs as _cs
from ..runtime_policy import _engine_facade as _qfe
from .. import _facade as _qf_fac_c
_qf_capi = _qf_fac_c.import_root_module('qf_capi', __name__)

_CLIP_CACHE_MAX_ENTRIES = 2
_CLIP_CPU_CACHE_SOFT_KEEP_MAX_BYTES = _hl._CLIP_CPU_CACHE_SOFT_KEEP_MAX_BYTES
soft_unload_all_preserve_scope = _hl.soft_unload_all_preserve_scope
is_soft_unload_all_preserve_active = _hl.is_soft_unload_all_preserve_active
_CLIP_CACHE: OrderedDict[Any, Any] = OrderedDict()
_CLIP_CACHE_LOCK = threading.RLock()


def _ckpt_stat4(real_path: str) -> tuple[int, int, int, int] | None:
    return _pc._clip_stat4_regular(real_path)  # noqa: SLF001


def _sibling_config_stat4(real_path: str) -> tuple[int, int, int, int] | None:
    """Return (size, mtime_ns, ino, dev) for sibling config.json next to checkpoint, or None if absent."""
    if not real_path:
        return None
    cfg_path = os.path.join(os.path.dirname(real_path), "config.json")
    try:
        st = os.stat(cfg_path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), int(st.st_dev))


def _build_clip_cache_key(
    lib: Any,
    real_path: str,
    stat4: tuple[int, int, int, int] | None,
    resolved_type: str,
    *,
    attention_backend: str,
    sparse_attn: str,
    dev_id: int,
    vram_budget_mb: int,
    enable_cuda_graph: str,
    unload_after_encode: bool,
    emb_dir: str | None,
    sibling_cfg_stat4: tuple[int, int, int, int] | None | object = _cabi,
) -> tuple[Any, ...] | None:
    if stat4 is None:
        return None
    sib_stat = _sibling_config_stat4(real_path) if sibling_cfg_stat4 is _cabi else sibling_cfg_stat4
    return (
        id(lib),
        real_path,
        stat4,
        sib_stat,
        resolved_type,
        str(attention_backend),
        str(sparse_attn),
        int(dev_id),
        int(vram_budget_mb),
        str(enable_cuda_graph),
        bool(unload_after_encode),
        str(emb_dir or ""),
    )


def _try_reuse_clip_cache(
    clip_cache_key: tuple[Any, ...] | None,
    lib: Any,
    *,
    real_path: str,
    resolved_type: str,
    attention_backend: str,
    sparse_attn: str,
    dev_id: int,
) -> Any | None:
    if clip_cache_key is None:
        return None
    with _CLIP_CACHE_LOCK:
        cached_clip = _CLIP_CACHE.get(clip_cache_key)
        if cached_clip is None:
            return None
        c_hld = getattr(cached_clip, "_qf_fast_clip_holder", None)
        if (
            c_hld is not None
            and not getattr(c_hld, "_closed", True)
            and not getattr(c_hld, "_retire_when_idle", False)
            and getattr(c_hld, "lib", None) is lib
        ):
            _CLIP_CACHE.move_to_end(clip_cache_key)
            _qfe.say(
                f"[qf_native] QuantFuncFastCLIP reused (native, "
                f"file={os.path.basename(real_path)}, type={resolved_type}, "
                f"attn={attention_backend}, sparse={sparse_attn}, device=cuda:{dev_id})"
            )
            return cached_clip
        _CLIP_CACHE.pop(clip_cache_key, None)
    return None


def _clip_cache_ram_stats() -> tuple[int, int]:
    """Return (entry_count, total_cached_cpu_bytes) for live entries in _CLIP_CACHE."""
    with _CLIP_CACHE_LOCK:
        clips = list(_CLIP_CACHE.values())
    total_bytes = 0
    for clip_obj in clips:
        hld = getattr(clip_obj, "_qf_fast_clip_holder", None)
        fn = getattr(hld, "cache_ram_bytes", None)
        if callable(fn):
            try:
                total_bytes += max(0, int(fn() or 0))
            except Exception:  # noqa: BLE001
                pass
    return len(clips), total_bytes


def _is_holder_active(hld: Any, ctx: Any) -> bool:
    if hld is None:
        return False
    active_ids = getattr(ctx, "active_ids", frozenset()) or frozenset()
    active_idents = getattr(ctx, "active_idents", frozenset()) or frozenset()
    if id(hld) in active_ids:
        return True
    ident = _qfe._raw_handle_identity(hld)  # noqa: SLF001
    if ident is not None and ident in active_idents:
        return True
    return False


def _matches_ctx_device(hld: Any, ctx: Any) -> bool:
    dev_id = getattr(ctx, "device_id", None)
    if dev_id is None:
        return True
    h_dev = getattr(hld, "device_id", None)
    return h_dev is None or int(h_dev) == int(dev_id)


def _clip_cache_owns_handle(handle: Any) -> bool:
    if handle is None:
        return False
    with _CLIP_CACHE_LOCK:
        clips = list(_CLIP_CACHE.values())
    for clip_obj in clips:
        hld = getattr(clip_obj, "_qf_fast_clip_holder", None)
        if hld is None:
            continue
        if hld is handle or getattr(hld, "clip_handle", None) == handle:
            return True
    return False


def _is_holder_idle_nonblocking(hld: Any) -> bool:
    """Return True iff holder is definitely idle (not encoding, no active native call, lock uncontended)."""
    if hld is None:
        return False
    if int(getattr(hld, "_encoding_depth", 0) or 0) > 0 or int(getattr(hld, "_active_native_calls", 0) or 0) > 0:
        return False
    h_lock = getattr(hld, "_lock", None)
    if h_lock is not None and callable(getattr(h_lock, "acquire", None)):
        if not h_lock.acquire(blocking=False):
            return False
        h_lock.release()
    return True


def _offload_clip_caches(ctx: Any) -> int:
    freed = 0
    with _CLIP_CACHE_LOCK:
        clips = list(_CLIP_CACHE.values())
    in_unload_all = _qfe.in_unload_all_models()
    seen_holders: set[int] = set()
    keep_ids = (
        _hl.select_soft_keep_holder_ids(
            [getattr(c, "_qf_fast_clip_holder", None) for c in clips] + list(_pc.live_clip_holders())
        )
        if in_unload_all
        else set()
    )
    for clip_obj in clips:
        hld = getattr(clip_obj, "_qf_fast_clip_holder", None)
        if hld is None or id(hld) in seen_holders or _is_holder_active(hld, ctx) or not _matches_ctx_device(hld, ctx):
            continue
        seen_holders.add(id(hld))
        did_unload = False
        had_clip_handle = getattr(hld, "clip_handle", None) is not None
        if not had_clip_handle:
            # Idle holder with clip_handle already None (including _retired_for_reopen=True) may still
            # own GPU-resident aux/Vision modules; use _qf_post_unload_idle_ran as an idempotence latch
            # that resets on every encode or Vision GPU reload.
            if (
                not getattr(hld, "_qf_post_unload_idle_ran", False)
                and _is_holder_idle_nonblocking(hld)
            ):
                did_unload = True
        elif in_unload_all:
            retire_fn = getattr(hld, "retire_for_full_unload", None)
            if callable(retire_fn):
                preserve_this = id(hld) in keep_ids and _hl._supports_kwarg(retire_fn, "preserve_caches")
                before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
                retired = (
                    _hl.call_retire_preserve_caches(hld, non_blocking=True, run_bg_cancel=False)
                    if preserve_this
                    else _qfe._call_retire_for_full_unload_no_bg(retire_fn, non_blocking=True)  # noqa: SLF001
                )
                if retired:
                    freed += max(0, before)
                    did_unload = True
                elif getattr(hld, "clip_handle", None) is not None:
                    mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                    if callable(mark_fn):
                        if mark_fn(preserve_caches=preserve_this, run_post_unload_cb=False):
                            freed += max(0, before)
                            did_unload = True
                    elif callable(getattr(hld, "request_deferred_retire", None)):
                        hld.request_deferred_retire(preserve_caches=preserve_this)
        elif _hl.should_retire_holder_on_idle_unload(hld):
            before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
            if _hl.call_retire_preserve_caches(hld, non_blocking=True, run_bg_cancel=False):
                freed += max(0, before)
                did_unload = True
            elif getattr(hld, "clip_handle", None) is not None:
                mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                if callable(mark_fn):
                    if mark_fn(preserve_caches=True, run_post_unload_cb=False):
                        freed += max(0, before)
                        did_unload = True
                elif callable(getattr(hld, "request_deferred_retire", None)):
                    hld.request_deferred_retire(preserve_caches=True)
        else:
            if _qfe.safe_resident_vram_bytes(hld, non_blocking=True) > 0:
                f_b, ret = _qfe.offload_handle_vram_with_oom_fallback(
                    hld, allow_retire=True, non_blocking=True,
                )
                f_int = max(0, int(f_b or 0))
                freed += f_int
                did_unload = bool(ret or f_int > 0)
            elif (
                getattr(hld, "clip_handle", None) is None
                and not getattr(hld, "_qf_post_unload_idle_ran", False)
                and _is_holder_idle_nonblocking(hld)
            ):
                did_unload = True
        if did_unload:
            _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001
    return freed


def _release_clip_caches(ctx: Any) -> int:
    freed = 0
    with _CLIP_CACHE_LOCK:
        snapshot = list(_CLIP_CACHE.items())
    preserve_small = bool(getattr(ctx, "preserve_small_cpu_caches", False))
    live_snapshot = list(_pc.live_clip_holders())
    keep_ids = (
        _hl.select_soft_keep_holder_ids(
            live_snapshot + [getattr(c, "_qf_fast_clip_holder", None) for _ck, c in snapshot]
        )
        if preserve_small
        else set()
    )
    seen_holders: set[int] = set()
    busy_holders: set[int] = set()
    for ck, clip_obj in snapshot:
        hld = getattr(clip_obj, "_qf_fast_clip_holder", None)
        if hld is not None and (
            id(hld) in seen_holders or _is_holder_active(hld, ctx) or not _matches_ctx_device(hld, ctx)
        ):
            continue
        preserve_this = False
        had_handle = False
        if hld is not None:
            retire_fn = getattr(hld, "retire_for_full_unload", None)
            preserve_this = (
                preserve_small
                and id(hld) in keep_ids
                and _hl._supports_kwarg(retire_fn, "preserve_caches")
            )
            retired = False
            before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
            had_handle = getattr(hld, "clip_handle", None) is not None
            if not had_handle:
                retired = _is_holder_idle_nonblocking(hld)
            elif callable(retire_fn):
                retired = (
                    _hl.call_retire_preserve_caches(hld, non_blocking=True, run_bg_cancel=False)
                    if preserve_this
                    else _qfe._call_retire_for_full_unload_no_bg(retire_fn, non_blocking=True)  # noqa: SLF001
                )
                if not retired:
                    mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                    if callable(mark_fn):
                        retired = bool(mark_fn(preserve_caches=preserve_this, run_post_unload_cb=False))
                    elif callable(getattr(hld, "request_deferred_retire", None)):
                        hld.request_deferred_retire(preserve_caches=preserve_this)
            if not retired:
                # Holder is busy (e.g. locked by another thread): keep entry in _CLIP_CACHE and do not move aux or wipe caches.
                busy_holders.add(id(hld))
                continue
            freed += max(0, before)
            seen_holders.add(id(hld))
        if preserve_this:
            if hld is not None:
                _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001
            continue
        with _CLIP_CACHE_LOCK:
            if _CLIP_CACHE.get(ck) is clip_obj:
                _CLIP_CACHE.pop(ck, None)
        if hld is not None:
            clr_fn = getattr(hld, "clear_caches", None)
            if callable(clr_fn):
                try:
                    clr_fn()
                except Exception:  # noqa: BLE001
                    pass
            _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001
    for hld in live_snapshot:
        if id(hld) in seen_holders or id(hld) in busy_holders or _is_holder_active(hld, ctx) or not _matches_ctx_device(hld, ctx):
            continue
        seen_holders.add(id(hld))
        retire_fn = getattr(hld, "retire_for_full_unload", None)
        preserve_this = (
            preserve_small
            and id(hld) in keep_ids
            and _hl._supports_kwarg(retire_fn, "preserve_caches")
        )
        if int(getattr(hld, "_encoding_depth", 0) or 0) > 0 or int(getattr(hld, "_active_native_calls", 0) or 0) > 0:
            if getattr(hld, "clip_handle", None) is not None:
                before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
                mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                if callable(mark_fn):
                    if mark_fn(preserve_caches=preserve_this, run_post_unload_cb=True):
                        freed += max(0, before)
                elif callable(getattr(hld, "request_deferred_retire", None)):
                    hld.request_deferred_retire(preserve_caches=preserve_this)
            continue
        if getattr(hld, "clip_handle", None) is not None and callable(retire_fn):
            before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
            retired_during_probe = getattr(hld, "clip_handle", None) is None
            retired = (
                _hl.call_retire_preserve_caches(hld, non_blocking=True, run_bg_cancel=False)
                if preserve_this
                else _qfe._call_retire_for_full_unload_no_bg(retire_fn, non_blocking=True)  # noqa: SLF001
            )
            if retired:
                freed += max(0, before)
                _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001
            elif retired_during_probe:
                freed += max(0, before)
            else:
                mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                if callable(mark_fn):
                    if mark_fn(preserve_caches=preserve_this, run_post_unload_cb=False):
                        freed += max(0, before)
                        _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001
                elif callable(getattr(hld, "request_deferred_retire", None)):
                    hld.request_deferred_retire(preserve_caches=preserve_this)
            continue
        # Idle holder with clip_handle already None (e.g., outside _CLIP_CACHE on st_ino==0) may still hold GPU Vision ViT.
        if _is_holder_idle_nonblocking(hld):
            _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001
        if preserve_this:
            continue
        h_lock = getattr(hld, "_lock", None)
        acquired = False
        if h_lock is not None and callable(getattr(h_lock, "acquire", None)):
            if not h_lock.acquire(blocking=False):
                continue
            acquired = True
        try:
            clr_fn = getattr(hld, "clear_caches", None)
            if callable(clr_fn):
                try:
                    clr_fn()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if acquired:
                h_lock.release()
    _cs._drain_deferred_raw_c_destroys()
    return freed


_qfe._qf_cache_reg.CACHE_REGISTRY.register_cache(  # noqa: SLF001
    "qf_fast_clip.clip_caches",
    offload_vram=_offload_clip_caches,
    release_all=_release_clip_caches,
    holds_gpu_resources=True,
    symbols=("_CLIP_CACHE",),
    owns_handle=_clip_cache_owns_handle,
)

@_qfe.console_safe_methods
class QuantFuncFastCLIP:
    """Universal Fast CLIP node with header-only preflight, strict quant whitelist, and VRAM offload."""

    DESCRIPTION = "Fast text encoder loader with optional sparse attention and automatic VRAM offload."
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "QuantFunc"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        import folder_paths  # noqa: PLC0415

        return {
            "required": {
                "clip_name": (folder_paths.get_filename_list("text_encoders"),),
                "type": (
                    list(_pc._CLIP_TYPES),
                    {
                        "default": "auto",
                        "tooltip": "Text encoder family preset. Pick explicitly for shared hidden sizes.",
                    },
                ),
                "attention_backend": (
                    list(_pc._ATTN_BACKEND_MODES),
                    {
                        "default": _pc._DEFAULT_ATTN_BACKEND,
                        "tooltip": (
                            "Attention execution backend. Defaults to int8 and automatically falls back "
                            "to auto when unsupported by the checkpoint architecture or GPU."
                        ),
                    },
                ),
                "sparse_attn": (
                    list(_pc._SPARSE_ATTN_MODES),
                    {
                        "default": "off",
                        "tooltip": "Optional block-sparse attention for long prompts (off = exact dense).",
                    },
                ),
            },
            "optional": {
                "device": (list(_pc._DEVICE_MODES), {"default": "default"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        clip_name: str = "",
        type: str = "auto",
        attention_backend: str = _pc._DEFAULT_ATTN_BACKEND,
        sparse_attn: str = "off",
        device: str = "default",
        **_kwargs: Any,
    ) -> Any:
        if type not in _pc._CLIP_TYPES:
            return f"Unsupported type {type!r}"
        if attention_backend not in _pc._ATTN_BACKEND_MODES:
            return f"Unsupported attention_backend {attention_backend!r}"
        if sparse_attn not in _pc._SPARSE_ATTN_MODES:
            return f"Unsupported sparse_attn {sparse_attn!r}"
        if device not in _pc._DEVICE_MODES:
            return f"Unsupported device {device!r}"
        return True

    def load_clip(
        self,
        clip_name: str,
        type: str = "auto",
        attention_backend: str = _pc._DEFAULT_ATTN_BACKEND,
        sparse_attn: str = "off",
        device: str = "default",
        vram_budget_mb: int = 0,
        enable_cuda_graph: str = "auto",
        unload_after_encode: bool = False,
        *,
        _folder_paths: Any = None,
        _lib: Any = None,
        _comfy_load_clip: Any = None,
        _native_builder: Any = None,
    ) -> tuple[Any]:
        if _folder_paths is None:
            import folder_paths as _folder_paths  # noqa: PLC0415

        _pc._attn_backend_to_enum(attention_backend)
        _pc._sparse_mode_to_enum(sparse_attn)
        _pc._graph_mode_to_enum(enable_cuda_graph)
        if type not in _pc._CLIP_TYPES:
            raise ValueError(f"QuantFuncFastCLIP: invalid type {type!r}")
        if device not in _pc._DEVICE_MODES:
            raise ValueError(f"QuantFuncFastCLIP: invalid device {device!r}")

        clip_path = _folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        emb_dirs = _folder_paths.get_folder_paths("embeddings")
        emb_dir = emb_dirs[0] if emb_dirs else None

        dev_id = 0
        try:
            import comfy.model_management as cmm  # noqa: PLC0415

            tdev = cmm.text_encoder_device()
            if getattr(tdev, "type", None) == "cuda" and getattr(tdev, "index", None) is not None:
                dev_id = int(tdev.index)
        except Exception:  # noqa: BLE001
            dev_id = 0

        # Zero-open direct shortcut: when inspect cache already knows resolved_type and stat4 matches,
        # hit _CLIP_CACHE directly without opening or reading the checkpoint file.
        if device != "cpu" and _native_builder is None:
            try:
                fast_real_path = _pc._resolve_regular_clip_path(clip_path)
            except Exception:  # noqa: BLE001
                fast_real_path = ""
            if fast_real_path:
                fast_stat4 = _ckpt_stat4(fast_real_path)
                fast_type = (
                    _pc.peek_cached_clip_resolved_type(fast_real_path, type, stat4=fast_stat4)
                    if fast_stat4 is not None
                    else None
                )
                if fast_stat4 is not None and fast_type is not None:
                    fast_lib = _pc._try_resolve_clip_lib(_lib)
                    if fast_lib is not None and _qfe.has_native_clip_api(fast_lib):
                        fast_key = _build_clip_cache_key(
                            fast_lib,
                            fast_real_path,
                            fast_stat4,
                            fast_type,
                            attention_backend=attention_backend,
                            sparse_attn=sparse_attn,
                            dev_id=dev_id,
                            vram_budget_mb=vram_budget_mb,
                            enable_cuda_graph=enable_cuda_graph,
                            unload_after_encode=unload_after_encode,
                            emb_dir=emb_dir,
                        )
                        reused_fast = _try_reuse_clip_cache(
                            fast_key,
                            fast_lib,
                            real_path=fast_real_path,
                            resolved_type=fast_type,
                            attention_backend=attention_backend,
                            sparse_attn=sparse_attn,
                            dev_id=dev_id,
                        )
                        if reused_fast is not None:
                            return (reused_fast,)

        hdr_info = _pc.inspect_clip_checkpoint(clip_path, type_name=type)
        real_path = str(hdr_info["real_path"])
        fallback_path = (
            str(clip_path)
            if (not real_path.lower().endswith(".safetensors") and str(clip_path).lower().endswith(".safetensors"))
            else real_path
        )
        resolved_type = str(hdr_info["resolved_type"])
        is_std = bool(hdr_info["is_standard_fp_or_fp8"])

        if device == "cpu":
            if not is_std:
                if hdr_info.get("has_packed_legacy") or hdr_info.get("has_bare_int_linear"):
                    raise RuntimeError(_pc._format_legacy_packed_error(real_path))
                raise RuntimeError(
                    f"QuantFuncFastCLIP: quantized checkpoint {os.path.basename(real_path)!r} "
                    f"(formats={hdr_info['quant_formats']}) requires GPU execution and cannot run on device='cpu'."
                )
            return (
                _ca._fallback_stock_clip(
                    real_path=fallback_path,
                    resolved_type=resolved_type,
                    device_choice="cpu",
                    embedding_directory=emb_dir,
                    comfy_load_clip=_comfy_load_clip,
                    emit_convert_hint=False,
                ),
            )

        lib = _pc._try_resolve_clip_lib(_lib)
        if lib is None or not _qfe.has_native_clip_api(lib):
            if is_std:
                return (
                    _ca._fallback_stock_clip(
                        real_path=fallback_path,
                        resolved_type=resolved_type,
                        device_choice=device,
                        embedding_directory=emb_dir,
                        comfy_load_clip=_comfy_load_clip,
                        emit_convert_hint=True,
                    ),
                )
            if hdr_info.get("has_packed_legacy") or hdr_info.get("has_bare_int_linear"):
                raise RuntimeError(_pc._format_legacy_packed_error(real_path))
            raise RuntimeError(
                f"QuantFuncFastCLIP: quantized checkpoint {os.path.basename(real_path)!r} requires "
                "QuantFunc PC Engine (>= 0.0.28) with native text-encoder support (run 'python update.py --engine-only')."
            )

        stat4 = _ckpt_stat4(real_path)
        clip_cache_key: Any = None
        if _native_builder is None:
            clip_cache_key = _build_clip_cache_key(
                lib,
                real_path,
                stat4,
                resolved_type,
                attention_backend=attention_backend,
                sparse_attn=sparse_attn,
                dev_id=dev_id,
                vram_budget_mb=vram_budget_mb,
                enable_cuda_graph=enable_cuda_graph,
                unload_after_encode=unload_after_encode,
                emb_dir=emb_dir,
            )
            reused_slow = _try_reuse_clip_cache(
                clip_cache_key,
                lib,
                real_path=real_path,
                resolved_type=resolved_type,
                attention_backend=attention_backend,
                sparse_attn=sparse_attn,
                dev_id=dev_id,
            )
            if reused_slow is not None:
                return (reused_slow,)

        arch_hint = _pc._resolve_clip_arch_hint(resolved_type, hdr_info["tensors"])
        allow_vision_cfg = _pc._engine_supports_clip_vision_config(lib)
        ds_indexes, ds_source = (
            _pc._resolve_deepstack_visual_indexes(
                metadata=hdr_info.get("metadata"),
                real_path=real_path,
                tensors=hdr_info["tensors"],
                arch_hint=arch_hint,
            )
            if allow_vision_cfg
            else (None, "")
        )
        vision_config = {"deepstack_visual_indexes": list(ds_indexes)} if ds_indexes is not None else None
        config_json_bytes = _pc._build_clip_config_json(
            resolved_type,
            hdr_info["tensors"],
            arch_hint,
            metadata=hdr_info.get("metadata"),
            real_path=real_path,
            vision_config=vision_config,
            include_vision_config=allow_vision_cfg,
        )
        effective_attn_backend = _pc._resolve_effective_clip_attn_backend(
            attention_backend,
            resolved_type,
            arch_hint,
            hdr_info["tensors"],
            dev_id,
            lib=lib,
        )
        cfg = _pc._build_clip_config(
            device_id=dev_id,
            attn_backend=effective_attn_backend,
            sparse_attn=sparse_attn,
            vram_budget_mb=vram_budget_mb,
            enable_cuda_graph=enable_cuda_graph,
            arch_hint=arch_hint,
            config_json_bytes=config_json_bytes,
        )
        _qfe._sync_native_auth_config(lib, device_id=max(0, int(dev_id)))  # noqa: SLF001
        info = _qf_capi.QFClipInfo()
        info.struct_size = _cabi.sizeof(_qf_capi.QFClipInfo)
        st_probe = int(lib.qf_clip_probe(real_path.encode("utf-8"), _cabi.byref(cfg), _cabi.byref(info)))
        diag_probe = ""
        if st_probe != _qf_capi.QF_OK and st_probe != _qf_capi.QF_ERR_AUTH:
            diag_probe = _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_probe rejected checkpoint", st_probe)
            if effective_attn_backend == "int8" and _pc._is_unsupported_int8_attn_diag(st_probe, diag_probe):
                _pc._LOG.info(
                    "[qf_native] QuantFuncFastCLIP: qf_clip_probe rejected 'int8' (%s); retrying once with 'auto'.",
                    diag_probe,
                )
                effective_attn_backend = "auto"
                cfg.attn_mode = _qf_capi.QF_CLIP_ATTN_AUTO
                info = _qf_capi.QFClipInfo()
                info.struct_size = _cabi.sizeof(_qf_capi.QFClipInfo)
                st_probe = int(lib.qf_clip_probe(real_path.encode("utf-8"), _cabi.byref(cfg), _cabi.byref(info)))
                diag_probe = (
                    _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_probe rejected checkpoint", st_probe)
                    if st_probe != _qf_capi.QF_OK and st_probe != _qf_capi.QF_ERR_AUTH
                    else ""
                )
        if st_probe == _qf_capi.QF_ERR_AUTH:
            raise RuntimeError(
                _qfe._format_license_auth_error(  # noqa: SLF001
                    _qfe.last_err(lib),
                    f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                    emit_event=True,
                )
            )
        if st_probe != _qf_capi.QF_OK or int(info.supports_current_sm) == 0:
            raw_probe_err = _qfe.last_err(lib)
            diag = diag_probe or _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_probe rejected checkpoint", st_probe)
            if st_probe == _qf_capi.QF_ERR_UNSUPPORTED and (
                "K_SM120_USE_NVFP4" in diag or "K_SM120_USE_NVFP4" in str(raw_probe_err or "")
            ):
                raise RuntimeError(
                    _qfe._format_license_auth_error(  # noqa: SLF001
                        raw_probe_err or diag,
                        f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                        emit_event=True,
                    )
                )
            st_allows_fallback = st_probe in (_qf_capi.QF_OK, _qf_capi.QF_ERR_UNSUPPORTED)
            is_unsup_or_sm = st_allows_fallback and (
                int(info.supports_current_sm) == 0
                or st_probe == _qf_capi.QF_ERR_UNSUPPORTED
                or "TE_FMT_UNSUP" in diag
                or "TE_ARCH_UNSUP" in diag
                or "K_NVFP4_SM" in diag
            )
            q_fmts = set(hdr_info.get("quant_formats") or ())
            lin_fmts = set(hdr_info["linear_quant_formats"]) if "linear_quant_formats" in hdr_info else q_fmts
            is_comfy_nvfp4_sm_fallback = (
                "nvfp4" in lin_fmts
                and q_fmts <= _pc._COMFY_EMULATED_NVFP4_FORMATS
                and not bool(hdr_info.get("has_packed_legacy"))
                and not bool(hdr_info.get("has_bare_int_linear"))
                and is_unsup_or_sm
            )
            if (is_std and is_unsup_or_sm) or is_comfy_nvfp4_sm_fallback:
                if is_comfy_nvfp4_sm_fallback:
                    _pc._LOG.info(
                        "[qf_native] QuantFuncFastCLIP: %r uses NVFP4; native acceleration was unavailable "
                        "for this checkpoint or runtime on the current GPU, falling back to ComfyUI emulated execution.",
                        os.path.basename(real_path),
                    )
                return (
                    _ca._fallback_stock_clip(
                        real_path=fallback_path,
                        resolved_type=resolved_type,
                        device_choice=device,
                        embedding_directory=emb_dir,
                        comfy_load_clip=_comfy_load_clip,
                        emit_convert_hint=is_std,
                    ),
                )
            if hdr_info.get("has_packed_legacy") or hdr_info.get("has_bare_int_linear"):
                raise RuntimeError(f"{diag}; {_pc._format_legacy_packed_error(real_path)}")
            raise RuntimeError(
                f"{diag}; formats={hdr_info['quant_formats'] or 'raw'}. "
                "Quantized checkpoint is incompatible with this device or runtime whitelist."
            )

        if effective_attn_backend == "int8":
            post_attn = _pc._resolve_effective_clip_attn_backend(
                effective_attn_backend,
                resolved_type,
                arch_hint,
                hdr_info["tensors"],
                dev_id,
                lib=lib,
                info=info,
            )
            if post_attn != effective_attn_backend:
                effective_attn_backend = post_attn
                cfg.attn_mode = _pc._attn_backend_to_enum(effective_attn_backend)

        cfg_snapshot = {
            "attn_backend": effective_attn_backend,
            "sparse_attn": sparse_attn,
            "enable_cuda_graph": enable_cuda_graph,
            "arch_hint": arch_hint,
            "config_json_bytes": config_json_bytes,
            "vision_config": vision_config,
            "deepstack_source": ds_source,
            "resolved_type": resolved_type,
        }
        del config_json_bytes

        holder = _hl._FastClipHandleHolder(
            lib=lib,
            clip_handle=None,
            info=info,
            device_id=dev_id,
            unload_after_encode=unload_after_encode,
            attn_mode=cfg.attn_mode,
            sparse_mode=cfg.sparse_mode,
            graph_mode=cfg.graph_mode,
            vram_budget_mb=cfg.vram_budget_mb,
            real_path=real_path,
            cfg_snapshot=cfg_snapshot,
            ckpt_stat4=stat4,
            lazy_open=True,
        )
        try:
            builder = _native_builder if callable(_native_builder) else _ca._build_native_fast_clip
            clip_obj = builder(
                real_path=real_path,
                hdr_info=hdr_info,
                holder=holder,
                embedding_directory=emb_dir,
                device_id=dev_id,
            )
            if clip_cache_key is not None:
                evicted_clips: list[Any] = []
                with _CLIP_CACHE_LOCK:
                    _CLIP_CACHE[clip_cache_key] = clip_obj
                    _CLIP_CACHE.move_to_end(clip_cache_key)
                    while len(_CLIP_CACHE) > _CLIP_CACHE_MAX_ENTRIES:
                        _ev_k, ev_c = _CLIP_CACHE.popitem(last=False)
                        evicted_clips.append(ev_c)
                if evicted_clips:
                    evicted_clips.clear()
                    _cs._drain_deferred_raw_c_destroys()
            _qfe.say(
                f"[qf_native] QuantFuncFastCLIP loaded (native, "
                f"file={os.path.basename(real_path)}, type={resolved_type}, "
                f"attn={effective_attn_backend}, sparse={sparse_attn}, device=cuda:{dev_id})"
            )
            return (clip_obj,)
        except BaseException:
            holder.close()
            raise
