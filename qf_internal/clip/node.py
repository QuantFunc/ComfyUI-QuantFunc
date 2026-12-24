"""L2 FastCLIP submodule `node`."""
from __future__ import annotations

from collections import OrderedDict
from ..capi import abi_helpers as _cabi
import os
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
_CLIP_CACHE: OrderedDict[Any, Any] = OrderedDict()
_CLIP_CACHE_LOCK = threading.RLock()


def _ckpt_stat4(real_path: str) -> tuple[int, int, int, int] | None:
    try:
        st = os.stat(real_path)
        return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), int(st.st_dev))
    except OSError:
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


def _offload_clip_caches(ctx: Any) -> int:
    freed = 0
    with _CLIP_CACHE_LOCK:
        clips = list(_CLIP_CACHE.values())
    in_unload_all = _qfe.in_unload_all_models()
    for clip_obj in clips:
        hld = getattr(clip_obj, "_qf_fast_clip_holder", None)
        if hld is None or _is_holder_active(hld, ctx) or not _matches_ctx_device(hld, ctx):
            continue
        did_unload = False
        if in_unload_all:
            retire_fn = getattr(hld, "retire_for_full_unload", None)
            if callable(retire_fn):
                before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
                if _qfe._call_retire_for_full_unload(retire_fn, non_blocking=True):  # noqa: SLF001
                    freed += max(0, before)
                    did_unload = True
        elif _hl.should_retire_holder_on_idle_unload(hld):
            before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
            if _hl.call_retire_preserve_caches(hld, non_blocking=True):
                freed += max(0, before)
                did_unload = True
        else:
            if _qfe.safe_resident_vram_bytes(hld, non_blocking=True) > 0:
                f_b, ret = _qfe.offload_handle_vram_with_oom_fallback(
                    hld, allow_retire=True, non_blocking=True,
                )
                f_int = max(0, int(f_b or 0))
                freed += f_int
                did_unload = bool(ret or f_int > 0)
        if did_unload:
            _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001
    return freed


def _release_clip_caches(ctx: Any) -> int:
    freed = 0
    with _CLIP_CACHE_LOCK:
        snapshot = list(_CLIP_CACHE.items())
    seen_holders: set[int] = set()
    busy_holders: set[int] = set()
    for ck, clip_obj in snapshot:
        hld = getattr(clip_obj, "_qf_fast_clip_holder", None)
        if hld is not None and (_is_holder_active(hld, ctx) or not _matches_ctx_device(hld, ctx)):
            continue
        if hld is not None:
            retire_fn = getattr(hld, "retire_for_full_unload", None)
            retired = False
            before = _qfe.safe_resident_vram_bytes(hld, non_blocking=True)
            if getattr(hld, "clip_handle", None) is None:
                retired = True
            elif callable(retire_fn):
                retired = _qfe._call_retire_for_full_unload(retire_fn, non_blocking=True)  # noqa: SLF001
            if not retired:
                # Holder is busy (e.g. locked by another thread): keep entry in _CLIP_CACHE and do not move aux or wipe caches.
                busy_holders.add(id(hld))
                continue
            freed += max(0, before)
            seen_holders.add(id(hld))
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
    for hld in _pc.live_clip_holders():
        if id(hld) in seen_holders or id(hld) in busy_holders or _is_holder_active(hld, ctx) or not _matches_ctx_device(hld, ctx):
            continue
        if int(getattr(hld, "_encoding_depth", 0) or 0) > 0 or int(getattr(hld, "_active_native_calls", 0) or 0) > 0:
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
        hdr_info = _pc.inspect_clip_checkpoint(clip_path, type_name=type)
        real_path = str(hdr_info["real_path"])
        fallback_path = (
            str(clip_path)
            if (not real_path.lower().endswith(".safetensors") and str(clip_path).lower().endswith(".safetensors"))
            else real_path
        )
        resolved_type = str(hdr_info["resolved_type"])
        is_std = bool(hdr_info["is_standard_fp_or_fp8"])

        emb_dirs = _folder_paths.get_folder_paths("embeddings")
        emb_dir = emb_dirs[0] if emb_dirs else None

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

        dev_id = 0
        try:
            import comfy.model_management as cmm  # noqa: PLC0415

            tdev = cmm.text_encoder_device()
            if getattr(tdev, "type", None) == "cuda" and getattr(tdev, "index", None) is not None:
                dev_id = int(tdev.index)
        except Exception:  # noqa: BLE001
            dev_id = 0

        stat4 = _ckpt_stat4(real_path)
        clip_cache_key: Any = None
        if _native_builder is None and stat4 is not None:
            clip_cache_key = (
                id(lib),
                real_path,
                stat4,
                resolved_type,
                str(attention_backend),
                str(sparse_attn),
                int(dev_id),
                int(vram_budget_mb),
                str(enable_cuda_graph),
                bool(unload_after_encode),
                str(emb_dir or ""),
            )
            with _CLIP_CACHE_LOCK:
                cached_clip = _CLIP_CACHE.get(clip_cache_key)
                if cached_clip is not None:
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
                        return (cached_clip,)
                    _CLIP_CACHE.pop(clip_cache_key, None)

        arch_hint = _pc._resolve_clip_arch_hint(resolved_type, hdr_info["tensors"])
        config_json_bytes = _pc._build_clip_config_json(resolved_type, hdr_info["tensors"], arch_hint)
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

        try:
            import comfy.model_management as cmm  # noqa: PLC0415
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                lim = _pc._clip_limits()
                load_dev = torch.device("cuda", int(dev_id))
                est_bytes = max(0, int(info.estimated_weight_bytes))
                if int(vram_budget_mb) > 0:
                    budget_bytes = int(vram_budget_mb) * int(lim.mib_bytes)
                    target_bytes = min(est_bytes, budget_bytes) if est_bytes > 0 else budget_bytes
                else:
                    target_bytes = est_bytes
                if target_bytes > 0:
                    cmm.free_memory(target_bytes, load_dev)
        except Exception as exc:  # noqa: BLE001
            _pc._LOG.debug("QuantFuncFastCLIP: pre-create free_memory skipped: %s", exc)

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

        _qfe._sync_native_auth_config(lib, device_id=max(0, int(dev_id)))  # noqa: SLF001
        clip_handle = _cabi.c_void_p()
        st_crt = int(lib.qf_clip_create(real_path.encode("utf-8"), _cabi.byref(cfg), _cabi.byref(clip_handle)))
        diag_crt = ""
        if st_crt != _qf_capi.QF_OK and st_crt != _qf_capi.QF_ERR_AUTH:
            diag_crt = _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_create failed", st_crt)
            if effective_attn_backend == "int8" and _pc._is_unsupported_int8_attn_diag(st_crt, diag_crt):
                _pc._LOG.info(
                    "[qf_native] QuantFuncFastCLIP: qf_clip_create rejected 'int8' (%s); retrying once with 'auto'.",
                    diag_crt,
                )
                effective_attn_backend = "auto"
                cfg.attn_mode = _qf_capi.QF_CLIP_ATTN_AUTO
                clip_handle = _cabi.c_void_p()
                st_crt = int(
                    lib.qf_clip_create(real_path.encode("utf-8"), _cabi.byref(cfg), _cabi.byref(clip_handle))
                )
                diag_crt = (
                    _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_create failed", st_crt)
                    if st_crt != _qf_capi.QF_OK and st_crt != _qf_capi.QF_ERR_AUTH
                    else ""
                )
        cfg_snapshot = {
            "attn_backend": effective_attn_backend,
            "sparse_attn": sparse_attn,
            "enable_cuda_graph": enable_cuda_graph,
            "arch_hint": arch_hint,
            "config_json_bytes": config_json_bytes,
        }
        del config_json_bytes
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
        if st_crt != _qf_capi.QF_OK or not clip_handle.value:
            raise RuntimeError(diag_crt or _pc._format_diag(lib, "QuantFuncFastCLIP: qf_clip_create failed", st_crt))

        holder = _hl._FastClipHandleHolder(
            lib=lib,
            clip_handle=clip_handle.value,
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
