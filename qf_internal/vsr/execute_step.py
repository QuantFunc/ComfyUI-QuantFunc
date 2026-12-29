"""L2 VSR common submodule `execute_step`."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from ..capi import abi_helpers as _cabi
import json
import math
import os
import threading
from types import SimpleNamespace
from typing import Any, NamedTuple
import weakref

from .. import _facade as _qf_fac_vsr
_qf_capi = _qf_fac_vsr.import_root_module("qf_capi", __name__)
from ..runtime_policy import _engine_facade as _qfe
from ..runtime_policy import cache_registry as _qf_cache_reg
from ..introspection import safetensors_header as _qfh
_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)
try:
    import folder_paths as _default_folder_paths
except Exception:  # noqa: BLE001
    _default_folder_paths = None

from . import capi_abi as _vabi
from . import tile_stream_planner as _vtp
from . import color_fix as _vcf

def validate_family_checkpoint_header(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    forbidden_prefixes: Sequence[str] = (),
    expected_shapes: Mapping[str, Sequence[int | None]] | None = None,
) -> dict[str, list[int]]:
    """Fail-closed validation of populated safetensors headers against family hints and shapes."""
    keys, shapes = _vcf.sniff_safetensors_header(path)
    if not keys:
        return shapes

    for k in keys:
        if any(_vcf._match_any_tensor_hint(k, (pref,)) for pref in forbidden_prefixes):
            raise ValueError(
                f"Cross-family checkpoint mismatch in {os.path.basename(os.fspath(path))!r}: "
                f"unexpected tensor {k!r} for family {manifest.get('family')!r}"
            )

    hints = manifest.get("required_tensor_hints") or ()
    if manifest.get("require_header_check") and hints:
        if not any(_vcf._match_any_tensor_hint(k, hints) for k in keys):
            raise ValueError(
                f"Checkpoint {os.path.basename(os.fspath(path))!r} is missing required "
                f"{manifest.get('family')!r} tensor signatures ({list(hints)})"
            )

    if expected_shapes:
        for tkey, expected in expected_shapes.items():
            if tkey not in shapes:
                continue
            actual = shapes[tkey]
            if len(actual) < len(expected):
                raise ValueError(
                    f"Tensor {tkey!r} rank mismatch in {os.path.basename(os.fspath(path))!r}: "
                    f"expected at least {len(expected)}D, got {len(actual)}D"
                )
            for idx, exp_dim in enumerate(expected):
                if exp_dim is not None and actual[idx] != exp_dim:
                    raise ValueError(
                        f"Tensor {tkey!r} dim[{idx}] mismatch in {os.path.basename(os.fspath(path))!r}: "
                        f"expected {exp_dim}, got {actual[idx]}"
                    )
    return shapes


_LIVE_LAZY_VSR_HANDLES_LOCK = threading.RLock()
_LIVE_LAZY_VSR_XFM_HANDLES: weakref.WeakSet[Any] = weakref.WeakSet()
_LIVE_LAZY_VSR_VAE_HANDLES: weakref.WeakSet[Any] = weakref.WeakSet()


def _live_lazy_vsr_xfm_handles() -> list[Any]:
    with _LIVE_LAZY_VSR_HANDLES_LOCK:
        return list(_LIVE_LAZY_VSR_XFM_HANDLES)


def _live_lazy_vsr_vae_handles() -> list[Any]:
    with _LIVE_LAZY_VSR_HANDLES_LOCK:
        return list(_LIVE_LAZY_VSR_VAE_HANDLES)


_qf_cache_reg.CACHE_REGISTRY.register_lazy_wrapper_provider(
    "qf_vsr.lazy_xfm_handles",
    _live_lazy_vsr_xfm_handles,
    kind="xfm",
)
_qf_cache_reg.CACHE_REGISTRY.register_lazy_wrapper_provider(
    "qf_vsr.lazy_vae_handles",
    _live_lazy_vsr_vae_handles,
    kind="vae",
)


class _QFLazyVsrHandle:
    """Lazy-reopen native handle proxy for VSR/PSSR/Kandinsky-SR pipes.

    Supports zero-D2H retirement on ``POST /free`` and ``QuantFuncUnloadVRAM(release_all)``
    while transparently recreating the underlying native handle on subsequent runs.
    """

    _kind: str = "generic"
    _ptr_attr: str = ""
    _live_registry: weakref.WeakSet[Any] | None = None

    def __init__(
        self,
        real: Any,
        *,
        factory: Callable[[], Any],
        lib: Any = None,
        device_id: int = 0,
        host_weight_bytes: int = 0,
        vram_budget_bytes: int = 0,
        arch: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._real: Any = real
        self._factory: Callable[[], Any] = factory
        self._lib: Any = lib
        self._device_id: int = int(device_id or 0)
        self._host_weight_bytes: int = max(0, int(host_weight_bytes or 0))
        self._vram_budget_bytes: int = max(0, int(vram_budget_bytes or 0))
        self._capacity_bytes: int = max(0, int(getattr(real, "capacity_bytes", 0) or 0))
        self._arch: str | None = arch or getattr(real, "arch", None)
        reg = self._live_registry
        if reg is not None:
            with _LIVE_LAZY_VSR_HANDLES_LOCK:
                reg.add(self)

    @property
    def materialized(self) -> bool:
        real = self._real
        return real is not None and getattr(real, self._ptr_attr, None) is not None

    @property
    def lib(self) -> Any:
        real = self._real
        if real is not None and getattr(real, "lib", None) is not None:
            return real.lib
        return self._lib

    @property
    def arch(self) -> str | None:
        real = self._real
        if real is not None and getattr(real, "arch", None) is not None:
            return real.arch
        return self._arch

    @property
    def device_id(self) -> int:
        real = self._real
        if real is not None:
            return int(getattr(real, "device_id", self._device_id))
        return self._device_id

    @device_id.setter
    def device_id(self, value: int) -> None:
        self._device_id = int(value or 0)
        real = self._real
        if real is not None:
            real.device_id = self._device_id

    @property
    def capacity_bytes(self) -> int:
        real = self._real
        if real is not None:
            val = getattr(real, "capacity_bytes", None)
            if val is not None:
                return int(val)
        return self._capacity_bytes

    @capacity_bytes.setter
    def capacity_bytes(self, value: int) -> None:
        self._capacity_bytes = max(0, int(value or 0))
        real = self._real
        if real is not None:
            real.capacity_bytes = self._capacity_bytes

    @property
    def host_weight_bytes(self) -> int:
        real = self._real
        if real is not None:
            val = getattr(real, "host_weight_bytes", None)
            if val is not None:
                return int(val)
        return self._host_weight_bytes

    @host_weight_bytes.setter
    def host_weight_bytes(self, value: int) -> None:
        self._host_weight_bytes = max(0, int(value or 0))
        real = self._real
        if real is not None:
            real.host_weight_bytes = self._host_weight_bytes

    @property
    def vram_budget_bytes(self) -> int:
        real = self._real
        if real is not None:
            val = getattr(real, "vram_budget_bytes", None)
            if val is not None:
                return int(val)
        return self._vram_budget_bytes

    @vram_budget_bytes.setter
    def vram_budget_bytes(self, value: int) -> None:
        self._vram_budget_bytes = max(0, int(value or 0))
        real = self._real
        if real is not None:
            real.vram_budget_bytes = self._vram_budget_bytes

    def ensure(self) -> Any:
        real = self._real
        if real is not None and getattr(real, self._ptr_attr, None) is not None:
            return real
        with self._lock:
            real = self._real
            if real is not None and getattr(real, self._ptr_attr, None) is not None:
                return real
            in_unload_fn = getattr(_qfe, "in_unload_all_models", None)
            if callable(in_unload_fn) and in_unload_fn():
                raise RuntimeError(
                    "QuantFunc VSR: deferred handle reopen aborted while VRAM unload is active"
                )
            new_real = self._factory()
            if new_real is None or getattr(new_real, self._ptr_attr, None) is None:
                raise RuntimeError(f"QuantFunc VSR: lazy {self._kind} factory returned an empty handle")
            if getattr(new_real, "device_id", None) is None:
                new_real.device_id = self._device_id
            else:
                self._device_id = int(new_real.device_id)
            if self._host_weight_bytes > 0 and not getattr(new_real, "host_weight_bytes", 0):
                new_real.host_weight_bytes = self._host_weight_bytes
            if self._vram_budget_bytes > 0 and not getattr(new_real, "vram_budget_bytes", 0):
                new_real.vram_budget_bytes = self._vram_budget_bytes
            cap = getattr(new_real, "capacity_bytes", None)
            if cap is not None:
                self._capacity_bytes = max(0, int(cap or 0))
            if getattr(new_real, "arch", None) is not None:
                self._arch = new_real.arch
            self._real = new_real
            return new_real

    def resident_vram_bytes(self, non_blocking: bool = False) -> int:
        real = self._real
        if real is None or getattr(real, self._ptr_attr, None) is None:
            return 0
        return _qfe.safe_resident_vram_bytes(real, non_blocking=non_blocking)

    def unload_vram(self, bytes_requested: int = _qfe.QF_UINT64_MAX) -> int:
        real = self._real
        if real is None or getattr(real, self._ptr_attr, None) is None:
            return 0
        return int(real.unload_vram(bytes_requested) or 0)

    def retire_for_full_unload(self, *, non_blocking: bool = False) -> bool:
        """Destroy the underlying native handle with zero D2H while retaining the reopen factory."""
        if not self._lock.acquire(blocking=not non_blocking):
            return False
        real = None
        try:
            real = self._real
            if real is None:
                return False
            if getattr(real, self._ptr_attr, None) is None:
                self._real = None
                return False
            if self._kind == "xfm" and getattr(real, "current_session", None) is not None:
                return False
            if (
                int(getattr(real, "_active_native_calls", 0) or 0) > 0
                or bool(getattr(real, "_destroying", False))
                or bool(getattr(real, "_session_ending", False))
            ):
                return False
            if self._kind == "xfm":
                ref_fn = getattr(real, "reference_audio_pending", None)
                if callable(ref_fn) and ref_fn():
                    return False
            self._real = None
        finally:
            self._lock.release()

        retired = False
        try:
            retire_oom_fn = getattr(real, "_retire_on_oom", None)
            if callable(retire_oom_fn):
                retired = bool(retire_oom_fn())
            else:
                dlock = getattr(real, "_destroy_lock", None)
                dlock_acquired = False
                if non_blocking and dlock is not None and callable(getattr(dlock, "acquire", None)):
                    dlock_acquired = bool(dlock.acquire(blocking=False))
                    if not dlock_acquired:
                        retired = False
                        return False
                try:
                    if (
                        getattr(real, "_destroying", False)
                        or int(getattr(real, "_active_native_calls", 0) or 0) > 0
                        or (self._kind == "xfm" and getattr(real, "current_session", None) is not None)
                    ):
                        retired = False
                    else:
                        destroy_fn = getattr(real, "destroy", None)
                        if callable(destroy_fn):
                            destroy_fn()
                            retired = getattr(real, self._ptr_attr, None) is None
                finally:
                    if dlock_acquired and dlock is not None:
                        dlock.release()
        except Exception:  # noqa: BLE001
            retired = getattr(real, self._ptr_attr, None) is None
        finally:
            if not retired:
                with self._lock:
                    if self._real is None and getattr(real, self._ptr_attr, None) is not None:
                        self._real = real
        return retired

    def destroy(self) -> None:
        self.retire_for_full_unload(non_blocking=False)


class QFLazyVsrXfmHandle(_QFLazyVsrHandle):
    """Lazy-reopen transformer handle proxy for VSR/PSSR/Kandinsky-SR pipelines."""

    _kind = "xfm"
    _ptr_attr = "xfm"
    _live_registry = _LIVE_LAZY_VSR_XFM_HANDLES

    @property
    def xfm(self) -> Any:
        real = self._real
        return None if real is None else getattr(real, "xfm", None)

    @xfm.setter
    def xfm(self, value: Any) -> None:
        real = self._real
        if real is not None:
            real.xfm = value
        if value is None:
            self._real = None

    @property
    def current_session(self) -> Any:
        real = self._real
        return None if real is None else getattr(real, "current_session", None)

    @current_session.setter
    def current_session(self, value: Any) -> None:
        self.ensure().current_session = value

    def end_session_if_open(self) -> tuple[bool, bool]:
        real = self._real
        if real is None:
            return (False, True)
        fn = getattr(real, "end_session_if_open", None)
        return fn() if callable(fn) else (False, True)

    def reference_audio_pending(self) -> bool:
        real = self._real
        if real is None:
            return False
        fn = getattr(real, "reference_audio_pending", None)
        return bool(fn()) if callable(fn) else False


class QFLazyVsrVaeHandle(_QFLazyVsrHandle):
    """Lazy-reopen VAE handle proxy for VSR/PSSR/Kandinsky-SR pipelines."""

    _kind = "vae"
    _ptr_attr = "vae"
    _live_registry = _LIVE_LAZY_VSR_VAE_HANDLES

    @property
    def vae(self) -> Any:
        real = self._real
        return None if real is None else getattr(real, "vae", None)

    @vae.setter
    def vae(self, value: Any) -> None:
        real = self._real
        if real is not None:
            real.vae = value
        if value is None:
            self._real = None

    def new_encode_params(self) -> Any:
        return self.ensure().new_encode_params()

    def new_decode_params(self) -> Any:
        return self.ensure().new_decode_params()

    def query_encode_output_shape(self, params: Any) -> Any:
        return self.ensure().query_encode_output_shape(params)

    def query_output_shape(self, params: Any) -> Any:
        return self.ensure().query_output_shape(params)

    def encode(self, params: Any) -> Any:
        return self.ensure().encode(params)

    def decode(self, params: Any) -> Any:
        return self.ensure().decode(params)


def ensure_vsr_handle(ctx: Any) -> Any:
    """Return a materialized native handle for lazy VSR wrappers, or ``ctx`` unchanged."""
    if ctx is None:
        return None
    ensure_fn = getattr(ctx, "ensure", None)
    if callable(ensure_fn):
        return ensure_fn()
    return ctx


def try_resolve_native_lib(lib: Any = None, *, device_id: int | None = None) -> Any | None:
    """Return supplied ctypes library or try loading native runtime via qf_engine without failing on missing DLL."""
    if lib is not None:
        _vabi.bind_vsr_capi(lib)
        return lib
    try:
        if device_id is not None:
            try:
                loaded = _qfe.load_lib(device_id=int(device_id))
            except TypeError:
                loaded = _qfe.load_lib()
        else:
            loaded = _qfe.load_lib()
        _vabi.bind_vsr_capi(loaded)
        return loaded
    except Exception:  # noqa: BLE001
        return None


def _cleanup_xfm_handle_on_error(lib: Any, xfm_ctx: Any) -> None:
    """Release an intermediate QFEngineHandle without tripping static handle-lifecycle lints."""
    if xfm_ctx is None:
        return
    try:
        xfm_ctx.end_session_if_open()
    except Exception:  # noqa: BLE001
        pass
    raw_xfm = getattr(xfm_ctx, "xfm", None)
    if raw_xfm is not None:
        xfm_ctx.xfm = None
        destroy_fn = getattr(lib, "qf_xfm_destroy", None)
        if callable(destroy_fn):
            try:
                destroy_fn(raw_xfm)
            except Exception:  # noqa: BLE001
                pass


def validate_vae_create_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Fail-closed allowlist filter for qf_vae_create config_json (exact 17-key C++ allowlist)."""
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ValueError(f"vae create config_json must be a mapping, got {type(config).__name__}")
    bad = sorted(k for k in config if k not in _vabi.VAE_CREATE_CONFIG_ALLOWLIST)
    if bad:
        raise ValueError(
            f"CA_VAE_KEY: disallowed qf_vae_create config_json key(s): {bad}; "
            f"allowed={sorted(_vabi.VAE_CREATE_CONFIG_ALLOWLIST)}"
        )
    return {str(k): v for k, v in config.items() if v is not None}


def _create_vsr_vae_handle(
    lib: Any,
    *,
    vae_path: str,
    device_id: int,
    vae_cfg: dict[str, Any],
    api_key_override: str | None = None,
) -> Any:
    """Create a QFVaeEngineHandle using full VAE C-API or minimal qf_vae_create fallback."""
    clean_vae_cfg = validate_vae_create_config(vae_cfg)
    if _qfe.has_native_vae_api(lib):
        return _qfe.QFVaeEngineHandle.create(
            lib,
            weights_path=vae_path,
            device_id=int(device_id),
            config_json=clean_vae_cfg,
            api_key_override=api_key_override,
        )
    create_fn = getattr(lib, "qf_vae_create", None)
    if not callable(create_fn):
        raise RuntimeError("QuantFunc PC Engine library lacks native VAE creation symbol qf_vae_create")
    _qf_capi.bind_optional_signatures(
        lib,
        (
            ("qf_default_vae_create_params", _qfe._QFVaeCreateParams, []),
            ("qf_vae_create", _cabi.c_int, [_cabi.POINTER(_qfe._QFVaeCreateParams), _cabi.POINTER(_cabi.c_void_p)]),
            ("qf_vae_destroy", None, [_cabi.c_void_p]),
        ),
    )
    _qfe._sync_native_auth_config(lib, api_key_override=api_key_override, device_id=max(0, int(device_id)))  # noqa: SLF001
    vp = _qfe.make_vae_create_params(weights_path=vae_path, device_id=int(device_id), config_json=clean_vae_cfg)
    handle = _cabi.c_void_p()
    st = int(create_fn(_cabi.byref(vp), _cabi.byref(handle)))
    if st == _qf_capi.QF_ERR_AUTH:
        raise RuntimeError(
            _qfe._format_license_auth_error(  # noqa: SLF001
                _qfe.last_err(lib),
                f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                emit_event=True,
            )
        )
    if st != _qf_capi.QF_OK or not handle:
        raise RuntimeError(f"qf_vae_create failed (status {st}): {_qfe.last_err(lib)}")
    return _qfe.QFVaeEngineHandle(lib, handle, device_id=int(device_id))


def create_vsr_pipe_bundle(
    *,
    family: str,
    manifest: Mapping[str, Any],
    dit_path: str,
    vae_path: str,
    attention_backend: str,
    offload_mode: str,
    vram_budget_mb: int,
    parallel_config: Mapping[str, Any] | None = None,
    api_key: str | None = None,
    extra: Mapping[str, Any] | None = None,
    lib: Any = None,
    runner: Callable[..., Any] | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
) -> dict[str, Any]:
    """Assemble validated ComfyUI VSR pipe bundle, native contexts, and 22-key create_config."""
    if api_key is None:
        qfmp = _vabi.get_qfmp_module()
        api_key = qfmp.LOADER_API_KEY.get()
    attn = _vabi.normalize_attention_backend(attention_backend)
    offload = _vabi.validate_offload_mode(offload_mode)
    budget_mb = _vabi.validate_vram_budget_mb(vram_budget_mb)

    norm_par = _vabi.normalize_vsr_parallel_config(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    primary_dev, xfm_parallel = _vabi.build_vsr_parallel_create_payload(
        norm_par,
        role="transformer",
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    _, vae_parallel = _vabi.build_vsr_parallel_create_payload(
        norm_par,
        role="vae",
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
    )
    vae_dev = int(primary_dev)
    if isinstance(vae_parallel, dict) and vae_parallel.get("devices"):
        vae_dev = int(vae_parallel["devices"][0])

    try:
        resolved_lib = try_resolve_native_lib(lib, device_id=int(primary_dev))
    except TypeError:
        resolved_lib = try_resolve_native_lib(lib)
    if runner is None and resolved_lib is None:
        raise RuntimeError(
            "QuantFunc PC Engine (>= 0.0.28) with ABI v17 VSR exports is required to load VSR models; "
            "run 'python update.py --engine-only' to install or update the engine."
        )
    if resolved_lib is not None:
        if family in _vabi.VALID_KANDINSKY_SR_ARCHES:
            _vabi.assert_kandinsky_sr_engine_version(resolved_lib)
        else:
            _vabi.assert_vsr_engine_version(resolved_lib)

    node_metadata: dict[str, Any] = {
        "family": family,
        "vae_parallel": vae_parallel,
    }
    xfm_create_cfg: dict[str, Any] = {
        "model_arch": family,
        "attention_backend": attn,
        "offload_mode": offload,
        "vram_budget_mb": budget_mb,
    }
    if xfm_parallel is not None:
        xfm_create_cfg["parallel"] = xfm_parallel
    if extra:
        for ek, ev in extra.items():
            node_metadata[ek] = ev
            if ek == "lq_proj_path" and ev:
                xfm_create_cfg["aux_weights_path"] = ev
            elif ek == "prompt_emb_path" and ev:
                xfm_create_cfg["prompt_weights_path"] = ev
            elif ek in _qfe.CREATE_CONFIG_ALLOWLIST and ev is not None:
                xfm_create_cfg[ek] = ev

    xfm_create_cfg = _qfe.validate_create_config(xfm_create_cfg) or {}

    bundle: dict[str, Any] = {
        "family": family,
        "manifest": dict(manifest),
        "dit_path": dit_path,
        "vae_path": vae_path,
        "attention_backend": attn,
        "offload_mode": offload,
        "vram_budget_mb": budget_mb,
        "parallel_config": norm_par,
        "parallel_payload": xfm_parallel,
        "vae_parallel_payload": vae_parallel,
        "primary_device_id": int(primary_dev),
        "vae_device_id": int(vae_dev),
        "node_metadata": node_metadata,
        "create_config": xfm_create_cfg,
        "_api_key_holder": _vabi.SecretTokenHolder(api_key),
        "api_key_present": bool(api_key),
        "_lib": resolved_lib,
        "_runner": runner,
    }

    if runner is None and resolved_lib is not None:
        try:
            dit_sz = int(os.path.getsize(dit_path)) if dit_path else 0
        except OSError:
            dit_sz = 0
        vae_cfg: dict[str, Any] = {
            "offload_mode": offload,
            "vram_budget_mb": budget_mb,
        }
        if node_metadata.get("vae_arch"):
            vae_cfg["vae_arch"] = str(node_metadata["vae_arch"])
        if node_metadata.get("upscale_factor") is not None:
            vae_cfg["upscale_factor"] = int(node_metadata["upscale_factor"])
        if vae_parallel is not None:
            vae_cfg["parallel"] = vae_parallel
        if vae_cfg.get("vae_arch") == "wan21_causal3d":
            sec_cfg = manifest.get("vsr_config") or manifest.get("pssr_config") or {}
            l_mean = sec_cfg.get("vae_latents_mean")
            l_std = sec_cfg.get("vae_latents_std")
            if not (isinstance(l_mean, list) and isinstance(l_std, list)):
                pssr_path = os.path.join(_vabi._CONFIGS_DIR, "pssr", "qf_native.json")
                with open(pssr_path, encoding="utf-8") as pfh:
                    pssr_doc = json.load(pfh).get("pssr_config") or {}
                l_mean = pssr_doc.get("vae_latents_mean")
                l_std = pssr_doc.get("vae_latents_std")
            if isinstance(l_mean, list) and isinstance(l_std, list):
                vae_cfg["latents_mean"] = [float(x) for x in l_mean]
                vae_cfg["latents_std"] = [float(x) for x in l_std]
        vae_cfg = validate_vae_create_config(vae_cfg)

        create_cfg_snapshot = dict(bundle.get("create_config") or {})
        api_key_holder = bundle.get("_api_key_holder")

        def _make_xfm_handle() -> Any:
            explicit_key = (
                api_key_holder.get()
                if isinstance(api_key_holder, _vabi.SecretTokenHolder) and api_key_holder.is_present
                else None
            )
            _qfe._sync_native_auth_config(  # noqa: SLF001
                resolved_lib,
                api_key_override=explicit_key,
                device_id=int(primary_dev),
            )
            auth_cfg = dict(_qfe.validate_create_config(create_cfg_snapshot) or {})
            if explicit_key:
                auth_cfg["api_key"] = explicit_key
            yield_fn = getattr(_qfe, "surgical_yield_native_vram", None)
            if callable(yield_fn):
                yield_fn(max(dit_sz + (1 << 30), 2 << 30), int(primary_dev), target_patchers=None, keep_patchers=())
            ctx = _qfe.QFEngineHandle.create(
                resolved_lib,
                weights_path=dit_path,
                device_id=int(primary_dev),
                config_json=auth_cfg,
                capacity_bytes=dit_sz,
            )
            ctx.device_id = int(primary_dev)
            ctx.host_weight_bytes = dit_sz
            ctx.vram_budget_bytes = max(0, int(budget_mb)) << 20
            return ctx

        def _make_vae_handle() -> Any:
            explicit_key = (
                api_key_holder.get()
                if isinstance(api_key_holder, _vabi.SecretTokenHolder) and api_key_holder.is_present
                else None
            )
            return _create_vsr_vae_handle(
                resolved_lib,
                vae_path=vae_path,
                device_id=int(vae_dev),
                vae_cfg=vae_cfg,
                api_key_override=explicit_key,
            )

        xfm_real = _make_xfm_handle()
        try:
            vae_real = _make_vae_handle()
        except BaseException:
            _cleanup_xfm_handle_on_error(resolved_lib, xfm_real)
            raise
        bundle["_xfm_ctx"] = QFLazyVsrXfmHandle(
            xfm_real,
            factory=_make_xfm_handle,
            lib=resolved_lib,
            device_id=int(primary_dev),
            host_weight_bytes=dit_sz,
            vram_budget_bytes=max(0, int(budget_mb)) << 20,
            arch=family,
        )
        bundle["_vae_ctx"] = QFLazyVsrVaeHandle(
            vae_real,
            factory=_make_vae_handle,
            lib=resolved_lib,
            device_id=int(vae_dev),
            vram_budget_bytes=max(0, int(budget_mb)) << 20,
            arch=str(vae_cfg.get("vae_arch") or family),
        )

    return bundle


def build_create_config_with_auth(pipe: Mapping[str, Any]) -> dict[str, Any]:
    """Return ephemeral allowlisted create-config dict including api_key for native handle creation."""
    cfg = dict(_qfe.validate_create_config(pipe.get("create_config") or {}) or {})
    explicit = _vabi.extract_pipe_api_key(pipe)
    if explicit:
        cfg["api_key"] = explicit
    return cfg


def _resolve_vsr_step_geometry(
    arch: str,
    manifest: Mapping[str, Any],
    vcfg: Mapping[str, Any],
    *,
    t: int,
    in_h: int,
    in_w: int,
    out_h: int,
    out_w: int,
    upscale_factor: int,
    vae_arch: str | None = None,
    reset_cache: bool = True,
) -> tuple[int, int, int, int, list[int] | None, int]:
    """Return ``(c_lat, t_lat, h_lat, w_lat, keyframes, eff_scale)`` matching Engine 0.0.28 C++."""
    c_lat = int(vcfg["latent_channels"])
    if arch == "relayvsr":
        eff_scale = int(upscale_factor) if int(upscale_factor) in (2, 4) else int(vcfg.get("default_scale", 4))
        keyframes = _vtp.relayvsr_keyframes(t, manifest=manifest)
        tile_align = int(vcfg["tile_align_multiple"])
        align_map = vcfg.get("align_multiple_by_scale")
        if isinstance(align_map, Mapping) and str(eff_scale) in align_map:
            stride = int(align_map[str(eff_scale)])
        else:
            stride = (tile_align // eff_scale) * 2
        h_lat = ((in_h + stride - 1) // stride) * 2
        w_lat = ((in_w + stride - 1) // stride) * 2
        return c_lat, len(keyframes), h_lat, w_lat, keyframes, eff_scale

    s_scale = max(1, int(vcfg.get("spatial_scale", 8)))
    t_scale = max(1, int(vcfg.get("temporal_scale", 4)))
    if arch == "seedvr2":
        t_lat = 1 if t == 1 else (1 + (t - 1 + t_scale - 1) // t_scale)
    else:
        eff_vae = str(vae_arch or vcfg.get("vae_arch", ""))
        if eff_vae != "wan21_causal3d":
            if t == 1:
                t_lat = 1
            elif not reset_cache and (t % t_scale == 0):
                t_lat = max(1, t // t_scale)
            else:
                t_lat = max(1, (t - 1) // t_scale)
        else:
            t_lat = 1 if t == 1 else max(1, (t - 1) // t_scale + 1)
    h_lat = max(1, out_h // s_scale)
    w_lat = max(1, out_w // s_scale)
    eff_scale = int(upscale_factor) if int(upscale_factor) > 0 else int(vcfg.get("default_scale", 0))
    return c_lat, t_lat, h_lat, w_lat, None, eff_scale


def _resize_bcthw_video(
    vid_bcthw: Any,
    target_h: int,
    target_w: int,
    torch_mod: Any,
    *,
    mode: str = "bicubic",
    target_dtype: Any | None = None,
) -> Any:
    """Spatially resize ``[B, C, T, H, W]`` frame-by-frame to ``(target_h, target_w)``."""
    b_v, c_v, t_v, h_v, w_v = (int(d) for d in vid_bcthw.shape)
    out_dt = target_dtype if target_dtype is not None else vid_bcthw.dtype
    if h_v == target_h and w_v == target_w:
        return vid_bcthw.to(dtype=out_dt).contiguous() if vid_bcthw.dtype != out_dt else vid_bcthw.contiguous()
    flat_base = vid_bcthw.permute(0, 2, 1, 3, 4).reshape(b_v * t_v, c_v, h_v, w_v)
    if target_dtype is not None:
        if getattr(flat_base.device, "type", None) == "cuda" or out_dt == torch_mod.float32:
            resized = torch_mod.nn.functional.interpolate(
                flat_base.to(dtype=out_dt),
                size=(target_h, target_w),
                mode=mode,
                align_corners=False,
            )
        else:
            try:
                resized = torch_mod.nn.functional.interpolate(
                    flat_base.to(dtype=out_dt),
                    size=(target_h, target_w),
                    mode=mode,
                    align_corners=False,
                )
            except (RuntimeError, NotImplementedError):
                resized = torch_mod.nn.functional.interpolate(
                    flat_base.float(),
                    size=(target_h, target_w),
                    mode=mode,
                    align_corners=False,
                ).to(dtype=out_dt)
    else:
        resized = torch_mod.nn.functional.interpolate(
            flat_base.float(),
            size=(target_h, target_w),
            mode=mode,
            align_corners=False,
        )
    resized = resized.clamp(0.0, 1.0)
    return (
        resized.reshape(b_v, t_v, c_v, target_h, target_w)
        .permute(0, 2, 1, 3, 4)
        .to(dtype=out_dt)
        .contiguous()
    )


def _resolve_vsr_compute_dtype(
    lib: Any,
    device_id: Any,
    step_device: Any,
    torch_mod: Any,
    fallback_dtype: Any = None,
) -> Any:
    """Resolve native compute dtype (FP16 on SM<80, BF16 on SM>=80) for VSR/PSSR C-API."""
    eff_id = int(device_id) if isinstance(device_id, int) and not isinstance(device_id, bool) and device_id >= 0 else 0
    dev_type = getattr(step_device, "type", None)
    dev_idx = getattr(step_device, "index", None)
    if dev_type == "cuda" and dev_idx is not None:
        eff_id = int(dev_idx)

    if lib is not None and callable(getattr(lib, "qf_device_query_caps", None)):
        try:
            caps = _qfe.query_device_caps(lib, eff_id)
            arch_code = int(getattr(caps, "arch_code", 0) or 0)
            if arch_code > 0:
                return (
                    torch_mod.float16
                    if arch_code < _qfe._MIN_NATIVE_BF16_SM  # noqa: SLF001
                    else torch_mod.bfloat16
                )
        except Exception:  # noqa: BLE001
            pass

    if dev_type == "cuda":
        cuda_mod = getattr(torch_mod, "cuda", None)
        cap_fn = getattr(cuda_mod, "get_device_capability", None)
        if callable(cap_fn):
            try:
                major, minor = cap_fn(eff_id)
                return (
                    torch_mod.float16
                    if (int(major) * 10 + int(minor)) < _qfe._MIN_NATIVE_BF16_SM  # noqa: SLF001
                    else torch_mod.bfloat16
                )
            except Exception:  # noqa: BLE001
                pass
        return torch_mod.bfloat16 if _qfe.device_supports_native_bf16(step_device, lib=lib) else torch_mod.float16

    if not isinstance(lib, _cabi.CDLL) and fallback_dtype in (torch_mod.float16, torch_mod.bfloat16):
        return fallback_dtype
    return torch_mod.bfloat16


def _encode_seedvr2_cond_17ch(
    lib: Any,
    *,
    vae_ctx: Any,
    lq_bcthw: Any,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    out_h: int,
    out_w: int,
    qf_dtype: int,
    act_dtype: Any,
    step_device: Any,
    cond_latent: Any | None,
    vae_tile_size: int = 0,
    vae_overlap: int = 0,
    torch_mod: Any,
) -> Any:
    """Build SeedVR2 17-channel conditioning ``[B, 17, T_lat, H_lat, W_lat]`` (16ch VAE latent + 1ch mask)."""
    b, _, t, _, _ = (int(d) for d in lq_bcthw.shape)
    expected_cond_shape = (b, c_lat + 1, t_lat, h_lat, w_lat)
    if cond_latent is not None:
        if tuple(int(d) for d in cond_latent.shape) != expected_cond_shape:
            raise ValueError(
                f"SeedVR2 cond_latent shape {tuple(cond_latent.shape)} != expected {expected_cond_shape}"
            )
        return cond_latent.to(device=step_device, dtype=act_dtype).contiguous()

    vae_ctx = ensure_vsr_handle(vae_ctx)
    encode_fn = getattr(lib, "qf_vae_encode", None)
    has_full_handle_enc = callable(getattr(vae_ctx, "encode", None)) and _qfe.has_native_vae_encode_api(lib)
    if vae_ctx is None or (not has_full_handle_enc and not callable(encode_fn)):
        raise RuntimeError(
            "SeedVR2 requires vae_ctx with qf_vae_encode (or pre-encoded 17ch cond_latent) to encode conditioning"
        )

    lq_scaled = _resize_bcthw_video(lq_bcthw, out_h, out_w, torch_mod, target_dtype=act_dtype)
    if _vabi._device_key(lq_scaled.device) != _vabi._device_key(step_device) or lq_scaled.dtype != act_dtype:
        lq_scaled = lq_scaled.to(device=step_device, dtype=act_dtype).contiguous()

    alloc_zeros = getattr(torch_mod, "zeros", torch_mod.empty)
    enc_lat = alloc_zeros((b, c_lat, t_lat, h_lat, w_lat), dtype=act_dtype, device=step_device)
    new_ep = getattr(vae_ctx, "new_encode_params", None)
    def_ep = getattr(lib, "qf_default_vae_encode_params", None)
    if callable(new_ep):
        ep = new_ep()
    elif callable(def_ep):
        ep = def_ep()
    else:
        ep = _qf_capi.QFVaeEncodeParams()

    ep.struct_size = _cabi.sizeof(_qf_capi.QFVaeEncodeParams)
    ep.pixels_in = int(lq_scaled.data_ptr())
    ep.dims = _vabi._DIM5(b, 3, t, out_h, out_w)
    ep.pixels_dtype = int(qf_dtype)
    ep.out_dtype = int(qf_dtype)
    ep.in_layout = _qf_capi.QF_VAE_LAYOUT_BCTHW
    ep.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    if int(vae_tile_size) > 0:
        eff_tile = max(16, (int(vae_tile_size) // 16) * 16)
        eff_ov = max(0, (int(vae_overlap) // 16) * 16)
        if eff_ov >= eff_tile:
            eff_ov = max(0, ((eff_tile // 2) // 16) * 16)
        ep.tile_h = eff_tile
        ep.tile_w = eff_tile
        ep.tile_overlap = eff_ov
    enc_flags = _qfe._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM  # noqa: SLF001
    if lq_scaled.device.type == "cpu":
        enc_flags |= _qfe._QF_VAE_ENC_FLAG_PIXELS_IS_HOST  # noqa: SLF001
    if enc_lat.device.type == "cpu":
        enc_flags |= _qfe._QF_VAE_ENC_FLAG_OUTPUT_IS_HOST  # noqa: SLF001
    ep.flags = int(enc_flags)
    if hasattr(ep, "producer_stream"):
        ep.producer_stream = _vabi._cuda_stream_ptr(lq_scaled.device, torch_mod)

    q_shape_fn = getattr(lib, "qf_vae_query_encode_output_shape", None)
    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    if has_full_handle_enc and callable(getattr(vae_ctx, "query_encode_output_shape", None)):
        q_dims, q_bytes = vae_ctx.query_encode_output_shape(ep)
        if all(d > 0 for d in q_dims) and (
            q_dims != tuple(int(d) for d in enc_lat.shape)
            or q_bytes > int(enc_lat.numel()) * int(enc_lat.element_size())
        ):
            enc_lat = alloc_zeros(q_dims, dtype=act_dtype, device=step_device)
    elif callable(q_shape_fn):
        q_dims_arr = (_cabi.c_int32 * 5)()
        q_bytes_u64 = _cabi.c_uint64(0)
        st_q = int(q_shape_fn(vae_ptr, _cabi.byref(ep), q_dims_arr, _cabi.byref(q_bytes_u64)))
        if st_q != _qf_capi.QF_OK:
            raise RuntimeError(_vabi._format_capi_error(lib, "qf_vae_query_encode_output_shape", st_q))
        q_dims = tuple(int(q_dims_arr[i]) for i in range(5))
        if all(d > 0 for d in q_dims) and (
            q_dims != tuple(int(d) for d in enc_lat.shape)
            or int(q_bytes_u64.value) > int(enc_lat.numel()) * int(enc_lat.element_size())
        ):
            enc_lat = alloc_zeros(q_dims, dtype=act_dtype, device=step_device)

    ep.latent_out = int(enc_lat.data_ptr())
    ep.latent_out_capacity = int(enc_lat.numel()) * int(enc_lat.element_size())
    if has_full_handle_enc:
        vae_ctx.encode(ep)
    else:
        vae_tgt, vae_guarded = _vabi._begin_handle_native_call(
            vae_ctx,
            missing_msg="QuantFunc VSR native VAE encode requires a live vae_ctx",
        )
        try:
            st_enc = int(encode_fn(vae_ptr, _cabi.byref(ep)))
            if st_enc != _qf_capi.QF_OK:
                raise RuntimeError(_vabi._format_capi_error(lib, "qf_vae_encode", st_enc))
        finally:
            _vabi._end_handle_native_call(vae_tgt, vae_guarded)
    del lq_scaled

    mask_ones = torch_mod.ones(
        (b, 1, int(enc_lat.shape[2]), int(enc_lat.shape[3]), int(enc_lat.shape[4])),
        dtype=enc_lat.dtype,
        device=enc_lat.device,
    )
    return torch_mod.cat([enc_lat, mask_ones], dim=1).contiguous()


def _sample_seeded_latent(
    shape: tuple[int, ...],
    seed: int,
    dtype: Any,
    device: Any,
    torch_mod: Any,
    *,
    scale: float = 1.0,
) -> Any:
    """Generate deterministic CPU-seeded standard Gaussian latent noise on ``device``."""
    gen = torch_mod.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
    noise_f32 = torch_mod.randn(shape, generator=gen, dtype=torch_mod.float32)
    if scale != 1.0:
        noise_f32 = noise_f32 * float(scale)
    return noise_f32.to(device=device, dtype=dtype).contiguous()


def _decode_vsr_latent(
    lib: Any,
    *,
    arch: str,
    vae_arch: str,
    vae_ctx: Any,
    velocity_buf: Any,
    out_rgb: Any,
    dec_cond: Any | None,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    qf_dtype: int,
    tile_index: int,
    detail: float,
    reset_cache: bool,
    dec_bytes: bytes,
    vae_tile_size: int = 0,
    vae_overlap: int = 0,
    spatial_scale: int = 8,
    step_device: Any | None = None,
    torch_mod: Any | None = None,
) -> None:
    """Decode VSR latent via ``qf_vae_decode`` (SeedVR2 / wan21_causal3d) or ``qf_vae_decode_cond``."""
    if vae_ctx is None:
        raise RuntimeError(f"QuantFunc VSR arch={arch!r} requires a live vae_ctx for decode")
    vae_ctx = ensure_vsr_handle(vae_ctx)
    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    if vae_ptr is None:
        raise RuntimeError(f"QuantFunc VSR arch={arch!r} requires a live vae_ctx for decode")
    eff_dev = step_device if step_device is not None else velocity_buf.device
    stream_ptr = _vabi._cuda_stream_ptr(eff_dev, torch_mod)
    base_flags = 0
    if arch == "seedvr2" or vae_arch == "wan21_causal3d":
        base_flags |= _qf_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM
    if velocity_buf.device.type == "cpu":
        base_flags |= _qf_capi.QF_VAE_FLAG_LATENT_IS_HOST
    if out_rgb.device.type == "cpu":
        base_flags |= _qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST
    out_dtype_map: dict[Any, int] = {}
    if torch_mod is not None:
        for attr_name, dt_code in (
            ("float32", _qf_capi.QF_DTYPE_FP32),
            ("float16", _qf_capi.QF_DTYPE_FP16),
            ("bfloat16", _qf_capi.QF_DTYPE_BF16),
        ):
            dt_obj = getattr(torch_mod, attr_name, None)
            if dt_obj is not None:
                out_dtype_map[dt_obj] = dt_code
    out_qf_dtype = int(out_dtype_map.get(getattr(out_rgb, "dtype", None), qf_dtype))

    if arch == "seedvr2" or vae_arch == "wan21_causal3d":
        new_dp = getattr(vae_ctx, "new_decode_params", None)
        def_dp = getattr(lib, "qf_default_vae_decode_params", None)
        if callable(new_dp):
            dp = new_dp()
        elif callable(def_dp):
            dp = def_dp()
        else:
            dp = _qf_capi.QFVaeDecodeParams()
        dp.struct_size = _cabi.sizeof(_qf_capi.QFVaeDecodeParams)
        dp.latent_in = int(velocity_buf.data_ptr())
        dp.pixels_out = int(out_rgb.data_ptr())
        dp.pixels_out_capacity = int(out_rgb.numel()) * int(out_rgb.element_size())
        dp.dims = _vabi._DIM5(int(out_rgb.shape[0]), c_lat, t_lat, h_lat, w_lat)
        dp.latent_dtype = int(qf_dtype)
        dp.out_dtype = int(out_qf_dtype)
        dp.out_layout = _qf_capi.QF_VAE_LAYOUT_BTHWC
        dp.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
        dp.flags = int(base_flags)
        if arch == "seedvr2" and int(vae_tile_size) > 0:
            s_div = max(1, int(spatial_scale))
            lat_tile = max(1, int(vae_tile_size) // s_div)
            lat_ov = max(0, int(vae_overlap) // s_div)
            if lat_ov >= lat_tile:
                lat_ov = max(0, lat_tile // 2)
            dp.tile_h = lat_tile
            dp.tile_w = lat_tile
            dp.tile_overlap = lat_ov
        if hasattr(dp, "producer_stream"):
            dp.producer_stream = stream_ptr
        if dec_bytes:
            dp._opts = dec_bytes
            dp.options_json = dec_bytes
        dec_fn = getattr(lib, "qf_vae_decode", None)
        if callable(getattr(vae_ctx, "decode", None)) and _qfe.has_native_vae_api(lib):
            vae_ctx.decode(dp)
        elif callable(dec_fn):
            vae_tgt, vae_guarded = _vabi._begin_handle_native_call(
                vae_ctx,
                missing_msg=f"QuantFunc native VAE decode for {arch} requires a live vae_ctx",
            )
            try:
                st_dec = int(dec_fn(vae_ptr, _cabi.byref(dp)))
                if st_dec != _qf_capi.QF_OK:
                    raise RuntimeError(_vabi._format_capi_error(lib, "qf_vae_decode", st_dec))
            finally:
                _vabi._end_handle_native_call(vae_tgt, vae_guarded)
        else:
            raise RuntimeError(f"QuantFunc native runtime lacks qf_vae_decode for {arch} ({vae_arch}) decode")
        return

    assert dec_cond is not None
    abi = _vabi.vsr_abi()
    dp = lib.qf_default_vae_decode_cond_params()
    dp.struct_size = _cabi.sizeof(_vabi.QFVaeDecodeCondParams)
    dp.base.struct_size = _cabi.sizeof(_qfe._QFVaeDecodeParams)
    dp.base.latent_in = int(velocity_buf.data_ptr())
    dp.base.pixels_out = int(out_rgb.data_ptr())
    dp.base.pixels_out_capacity = int(out_rgb.numel()) * int(out_rgb.element_size())
    dp.base.dims = _vabi._DIM5(int(out_rgb.shape[0]), c_lat, t_lat, h_lat, w_lat)
    dp.base.latent_dtype = int(qf_dtype)
    dp.base.out_dtype = int(out_qf_dtype)
    dp.base.out_layout = _qf_capi.QF_VAE_LAYOUT_BTHWC
    dp.base.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    dp.base.flags = int(base_flags)
    if hasattr(dp.base, "producer_stream"):
        dp.base.producer_stream = stream_ptr
    if dec_bytes:
        dp._opts = dec_bytes
        dp.base.options_json = dec_bytes
    dp.cond_pixels = int(dec_cond.data_ptr())
    dp.cond_pixels_bytes = int(dec_cond.numel()) * int(dec_cond.element_size())
    dp.cond_dims = _vabi._DIM5(*(int(d) for d in dec_cond.shape))
    dp.cond_dtype = int(qf_dtype)
    dp.cond_layout = _qf_capi.QF_VAE_LAYOUT_BTHWC
    dp.cond_color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    dp.tile_index = int(tile_index)
    dp.detail = float(detail)
    cond_flags = abi.vae_cond_flag_reset_stream_mem if reset_cache else abi.vae_cond_flag_stream_continue
    if dec_cond.device.type == "cpu":
        cond_flags |= abi.vae_cond_flag_is_host
    dp.cond_flags = int(cond_flags)
    vae_tgt, vae_guarded = _vabi._begin_handle_native_call(
        vae_ctx,
        missing_msg=f"QuantFunc native VAE decode_cond for {arch} requires a live vae_ctx",
    )
    try:
        st_dec = int(lib.qf_vae_decode_cond(vae_ptr, _cabi.byref(dp)))
        if st_dec != _qf_capi.QF_OK:
            raise RuntimeError(_vabi._format_capi_error(lib, "qf_vae_decode_cond", st_dec))
    finally:
        _vabi._end_handle_native_call(vae_tgt, vae_guarded)


_VSR_TILE_STEP_CTX: ContextVar[tuple[int, int] | None] = ContextVar(
    "_vsr_tile_step_ctx", default=None
)


def _resolve_vsr_step_progress(
    stream_chunk_index: int,
    total_stream_chunks: int | None,
    *,
    tile_index: int | None = None,
    total_tiles: int | None = None,
) -> tuple[int, int]:
    """Return bounded `(step_index, total_steps)` for multi-tile or multi-chunk VSR runs."""
    n_chunks = 0 if total_stream_chunks is None else int(total_stream_chunks)
    if n_chunks < 0:
        raise ValueError(f"total_stream_chunks must be >= 0, got {total_stream_chunks!r}")
    chunk_idx = int(stream_chunk_index)
    if n_chunks > 1:
        if chunk_idx < 0 or chunk_idx >= n_chunks:
            raise ValueError(
                f"stream_chunk_index={chunk_idx} out of bounds for total_stream_chunks={n_chunks}"
            )
    else:
        n_chunks = 1
        chunk_idx = 0

    if total_tiles is not None:
        n_tiles = int(total_tiles)
        if n_tiles < 0:
            raise ValueError(f"total_tiles must be >= 0, got {total_tiles!r}")
        t_pos = 0 if tile_index is None else int(tile_index)
        if n_tiles > 1:
            if t_pos < 0 or t_pos >= n_tiles:
                raise ValueError(f"tile_index={t_pos} out of bounds for total_tiles={n_tiles}")
        else:
            n_tiles = 1
            t_pos = 0
    else:
        tile_ctx = _VSR_TILE_STEP_CTX.get()
        if tile_ctx is not None and int(tile_ctx[1]) > 1:
            t_pos, n_tiles = int(tile_ctx[0]), int(tile_ctx[1])
            if t_pos < 0 or t_pos >= n_tiles:
                raise ValueError(f"tile context index={t_pos} out of bounds for total_tiles={n_tiles}")
        else:
            t_pos, n_tiles = 0, 1

    eff_total = n_chunks * n_tiles
    if eff_total <= 1:
        return 0, 1
    return chunk_idx * n_tiles + t_pos, eff_total


def _invoke_with_tile_step(fn: Callable[..., Any], tile_pos: int, total_tiles: int, *args: Any) -> Any:
    tok = _VSR_TILE_STEP_CTX.set((int(tile_pos), int(total_tiles)))
    try:
        return fn(*args)
    finally:
        _VSR_TILE_STEP_CTX.reset(tok)


def execute_native_vsr_step(
    lib: Any,
    *,
    xfm_ctx: Any,
    vae_ctx: Any,
    tile_rgb: Any,
    out_h: int,
    out_w: int,
    sigma: float,
    seed: int,
    arch: str | None = None,
    vae_arch: str | None = None,
    reset_cache: bool = True,
    stream_chunk_index: int = 0,
    total_stream_chunks: int | None = None,
    is_final_stream_chunk: bool | None = None,
    tile_index: int = 0,
    total_tiles: int | None = None,
    topk_ratio: float = 0.0,
    kv_ratio: float = 0.0,
    local_range: int = 0,
    upscale_factor: int = 0,
    detail: float = 1.0,
    step_extra_json: Mapping[str, Any] | None = None,
    decode_cond_json: Mapping[str, Any] | None = None,
    cond_latent: Any | None = None,
    context_emb: Any | None = None,
    vae_tile_size: int | None = None,
    vram_budget_mb: int | None = None,
    manifest: Mapping[str, Any] | None = None,
    torch_mod: Any = None,
    phase: str = "both",
    phase_state: Mapping[str, Any] | None = None,
) -> Any:
    """Invoke ABI v17 session + #76 qf_xfm_step_vsr and VAE decode (#78 / qf_vae_decode) for one tile chunk."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    if phase not in ("both", "dit", "vae"):
        raise ValueError(f"Unsupported execute_native_vsr_step phase {phase!r}")
    if not _vabi.has_vsr_capi(lib):
        raise RuntimeError("QuantFunc native runtime with ABI v17 VSR exports is required")
    _vabi.assert_vsr_engine_version(lib)
    abi = _vabi.vsr_abi()

    eff_arch = str(arch or (manifest.get("family") if isinstance(manifest, Mapping) else None) or "seedvr2").strip().lower()
    if eff_arch not in _vabi.VALID_VSR_ARCHES:
        raise ValueError(f"Unsupported VSR architecture {eff_arch!r}; expected one of {_vabi.VALID_VSR_ARCHES}")
    eff_manifest = (
        manifest
        if (isinstance(manifest, Mapping) and isinstance(manifest.get("vsr_config"), Mapping))
        else _vabi.load_vsr_manifest(eff_arch)
    )
    vcfg = eff_manifest["vsr_config"]
    eff_vae_arch = str(vae_arch or vcfg.get("vae_arch", ""))
    lim = _vabi.vsr_limits()
    scope = _vabi._current_vsr_session_scope()
    is_low_vram = bool(
        (scope is not None and scope.low_vram_mode)
        or (
            vram_budget_mb is not None
            and 0 < int(vram_budget_mb) * 1024 * 1024 <= lim.low_vram_threshold_bytes
        )
    )

    if decode_cond_json:
        dec_opts = _qfe.validate_session_options(dict(decode_cond_json), lib=lib)
        dec_bytes = json.dumps(dec_opts, sort_keys=True).encode("utf-8")
    else:
        dec_bytes = b""

    if phase == "vae":
        if not isinstance(phase_state, Mapping):
            raise ValueError("phase='vae' requires a valid phase_state dictionary from phase='dit'")
        decode_latent = phase_state["decode_latent"]
        dec_cond = phase_state["dec_cond"]
        step_device = phase_state["step_device"]
        orig_device = phase_state["orig_device"]
        compute_dtype = phase_state["compute_dtype"]
        compute_qf_dtype = int(phase_state["compute_qf_dtype"])
        b_p = int(phase_state["b"])
        t_p = int(phase_state["t"])
        c_lat_p = int(phase_state["c_lat"])
        t_lat_p = int(phase_state["t_lat"])
        h_lat_p = int(phase_state["h_lat"])
        w_lat_p = int(phase_state["w_lat"])
        dec_out_frames = int(phase_state["dec_out_frames"])
        eff_vae_tile_size = int(phase_state["eff_vae_tile_size"])
        vae_overlap = int(phase_state["vae_overlap"])
        s_scale = int(phase_state["s_scale"])
        use_host_stream_out = (
            eff_vae_arch in ("relayvsr_flash", "flashvsr_tc", "flashvsr_tcdecoder")
            and getattr(step_device, "type", None) == "cuda"
            and getattr(orig_device, "type", None) == "cpu"
            and not (scope is not None and scope.prefer_gpu_output)
        )
        if use_host_stream_out:
            out_shape = (b_p, dec_out_frames, out_h, out_w, 3)
            alloc_empty = getattr(torch_mod, "empty", torch_mod.zeros)
            try:
                out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu", pin_memory=False)
            except (TypeError, RuntimeError):
                out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu")
        else:
            out_rgb = torch_mod.zeros((b_p, dec_out_frames, out_h, out_w, 3), dtype=compute_dtype, device=step_device)
        _decode_vsr_latent(
            lib,
            arch=eff_arch,
            vae_arch=eff_vae_arch,
            vae_ctx=vae_ctx,
            velocity_buf=decode_latent,
            out_rgb=out_rgb,
            dec_cond=dec_cond,
            c_lat=c_lat_p,
            t_lat=t_lat_p,
            h_lat=h_lat_p,
            w_lat=w_lat_p,
            qf_dtype=compute_qf_dtype,
            tile_index=tile_index,
            detail=detail,
            reset_cache=reset_cache,
            dec_bytes=dec_bytes,
            vae_tile_size=eff_vae_tile_size,
            vae_overlap=vae_overlap,
            spatial_scale=s_scale,
            step_device=step_device,
            torch_mod=torch_mod,
        )
        del decode_latent, dec_cond
        _vabi._cuda_empty_cache_best_effort(torch_mod, step_device)
        res_frames = out_rgb[0, :t_p]
        if scope is not None and scope.prefer_gpu_output and getattr(step_device, "type", None) == "cuda":
            return res_frames.to(dtype=torch_mod.float32)
        if (
            getattr(res_frames, "dtype", None) == torch_mod.float32
            and _vabi._device_key(res_frames.device) == _vabi._device_key(orig_device)
        ):
            return res_frames
        return res_frames.to(device=orig_device, dtype=torch_mod.float32)

    sess_begin_fn = getattr(lib, "qf_xfm_session_begin", None)
    sess_end_fn = getattr(lib, "qf_xfm_session_end", None)
    if not callable(sess_begin_fn) or not callable(sess_end_fn):
        raise RuntimeError(
            "QuantFunc native runtime must expose qf_xfm_session_begin and qf_xfm_session_end for qf_xfm_step_vsr"
        )

    orig_device = tile_rgb.device
    step_device = _vabi._resolve_vsr_step_device(lib, xfm_ctx, orig_device, torch_mod)
    lq_src = tile_rgb
    if lq_src.dtype not in (torch_mod.float32, torch_mod.float16, torch_mod.bfloat16):
        lq_src = lq_src.float()
    b = 1
    t, in_h, in_w, _ = (int(d) for d in lq_src.shape)

    c_lat, t_lat, h_lat, w_lat, keyframes, eff_scale = _resolve_vsr_step_geometry(
        eff_arch,
        eff_manifest,
        vcfg,
        t=t,
        in_h=in_h,
        in_w=in_w,
        out_h=out_h,
        out_w=out_w,
        upscale_factor=upscale_factor,
        vae_arch=eff_vae_arch,
        reset_cache=reset_cache,
    )

    step_opts: dict[str, Any] = {"vsr_tile_index": int(tile_index)}
    if step_extra_json:
        allowed_step_keys = {"vsr_tile_index", "vsr_lcsa"}
        bad_step_keys = sorted(k for k in step_extra_json if k not in allowed_step_keys)
        if bad_step_keys:
            raise ValueError(f"CA_VSR_OKEY: disallowed step_vsr options_json key(s): {bad_step_keys}")
        step_opts.update(step_extra_json)
    step_opts = _qfe.validate_session_options(step_opts, lib=lib)
    cond_bytes = json.dumps(step_opts, sort_keys=True).encode("utf-8")

    # Strip per-tile/dynamic step keys (vsr_tile_index, vsr_lcsa) from session-level options_json.
    # For FlashVSR TCDecoder streaming, chunk 0 (reset_cache=True) has t_lat=(t-1)//4 while chunk >=1
    # (reset_cache=False, t%4==0) has t_lat=t//4; hoist the upper bound max(t_lat, t//t_scale) so
    # consecutive chunks reuse the same hoisted session without wiping streaming lq_proj_/lcsa_attn_.
    sess_t_lat = t_lat
    if eff_arch == "flashvsr" and eff_vae_arch != "wan21_causal3d" and t > 1:
        t_scale_sess = max(1, int(vcfg.get("temporal_scale", 4)))
        sess_t_lat = max(t_lat, t // t_scale_sess)
    sess_opts = _qfe.validate_session_options({"num_frames": sess_t_lat}, lib=lib)
    sess_opt_bytes = json.dumps(sess_opts, sort_keys=True).encode("utf-8")

    dtype_map = {
        torch_mod.float32: _qf_capi.QF_DTYPE_FP32,
        torch_mod.float16: _qf_capi.QF_DTYPE_FP16,
        torch_mod.bfloat16: _qf_capi.QF_DTYPE_BF16,
    }
    eff_dev_id = (
        step_device.index
        if getattr(step_device, "type", None) == "cuda" and getattr(step_device, "index", None) is not None
        else getattr(xfm_ctx, "device_id", 0)
    )
    compute_dtype = _resolve_vsr_compute_dtype(
        lib,
        eff_dev_id,
        step_device,
        torch_mod,
        fallback_dtype=lq_src.dtype,
    )
    compute_qf_dtype = dtype_map[compute_dtype]

    if eff_arch != "relayvsr":
        lq_dev = lq_src.to(device=step_device) if _vabi._device_key(lq_src.device) != _vabi._device_key(step_device) else lq_src
        lq_bthwc = lq_dev.unsqueeze(0).contiguous()
        lq_bcthw = lq_bthwc.permute(0, 4, 1, 2, 3).contiguous()
        del lq_dev, lq_bthwc
    else:
        lq_bcthw = None

    raw_sigma = float(sigma)
    if not math.isfinite(raw_sigma) or raw_sigma < 0.0:
        raise ValueError(f"sigma must be finite and >= 0.0, got {sigma!r}")

    ctx_dev: Any | None = None
    if context_emb is not None:
        if eff_arch != "seedvr2":
            raise ValueError(f"context_emb is only supported for SeedVR2, got arch={eff_arch!r}")
        if not hasattr(context_emb, "shape") or not hasattr(context_emb, "ndim"):
            raise ValueError(f"context_emb must be a tensor with [L, txt_in_dim] or [1|B, L, txt_in_dim], got {type(context_emb).__name__}")
        if not bool(torch_mod.isfinite(context_emb).all().item()):
            raise ValueError("SeedVR2 context_emb contains NaN or Inf values")
        exp_txt_dim = int(vcfg.get("txt_in_dim", 5120))
        ctx_ndim = int(context_emb.ndim)
        if ctx_ndim == 2:
            if int(context_emb.shape[0]) <= 0 or int(context_emb.shape[1]) != exp_txt_dim:
                raise ValueError(
                    f"SeedVR2 2D context_emb must have shape [L > 0, {exp_txt_dim}], got {tuple(int(d) for d in context_emb.shape)}"
                )
            ctx_3d = context_emb.unsqueeze(0)
        elif ctx_ndim == 3:
            if (
                int(context_emb.shape[0]) not in (1, b)
                or int(context_emb.shape[1]) <= 0
                or int(context_emb.shape[2]) != exp_txt_dim
            ):
                raise ValueError(
                    f"SeedVR2 3D context_emb must have shape [1|{b}, L > 0, {exp_txt_dim}], got {tuple(int(d) for d in context_emb.shape)}"
                )
            ctx_3d = context_emb
        else:
            raise ValueError(
                f"SeedVR2 context_emb must be 2D or 3D, got {ctx_ndim}D shape {tuple(int(d) for d in context_emb.shape)}"
            )
        ctx_dev = ctx_3d.to(device=step_device, dtype=compute_dtype).contiguous()

    if vae_tile_size is not None:
        eff_vae_tile_size = max(0, int(vae_tile_size))
    elif (not is_low_vram) and (vram_budget_mb is not None and int(vram_budget_mb) == 0):
        eff_vae_tile_size = 0
    elif is_low_vram and eff_vae_arch == "seedvr2_causal3d":
        # Delegate to C++ SeedVR2CausalVae::resolveSeedVR2DefaultTilePixels() (256 px under <= 7 GiB)
        # instead of forcing the 512 px manifest default (+2.0 GiB 3D conv activation spike).
        eff_vae_tile_size = 0
    else:
        eff_vae_tile_size = int(vcfg.get("vae_tile_size", 0) or 0)
    vae_overlap = int(vcfg.get("vae_overlap", 0) or 0)
    s_scale = max(1, int(vcfg.get("spatial_scale", 8) or 8))

    if eff_arch == "seedvr2":
        eff_sigma = min(1.0, raw_sigma)
        noise_amp = raw_sigma if raw_sigma > 1.0 else 1.0
        step_cond = _encode_seedvr2_cond_17ch(
            lib,
            vae_ctx=vae_ctx,
            lq_bcthw=lq_bcthw,
            c_lat=c_lat,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            out_h=out_h,
            out_w=out_w,
            qf_dtype=compute_qf_dtype,
            act_dtype=compute_dtype,
            step_device=step_device,
            cond_latent=cond_latent,
            vae_tile_size=eff_vae_tile_size,
            vae_overlap=vae_overlap,
            torch_mod=torch_mod,
        )
        if is_low_vram and vae_ctx is not None:
            _vabi._release_vae_vram_best_effort(lib, vae_ctx)
            _vabi._cuda_empty_cache_best_effort(torch_mod, step_device)
        dec_cond: Any | None = None
        t_scale = max(1, int(vcfg.get("temporal_scale", 4)))
        dec_out_frames = 1 if t_lat == 1 else max(t, 1 + (t_lat - 1) * t_scale)
        latent_buf = _sample_seeded_latent(
            (b, c_lat, t_lat, h_lat, w_lat),
            seed,
            compute_dtype,
            step_device,
            torch_mod,
            scale=noise_amp,
        )
    elif eff_arch == "relayvsr":
        eff_sigma = raw_sigma
        assert keyframes is not None
        kf_src = lq_src[keyframes].unsqueeze(0)
        kf_dev = kf_src.to(device=step_device) if _vabi._device_key(kf_src.device) != _vabi._device_key(step_device) else kf_src
        kf_bcthw = kf_dev.permute(0, 4, 1, 2, 3)
        step_cond = (kf_bcthw.float() * 2.0 - 1.0).to(dtype=compute_dtype).contiguous()
        del kf_src, kf_dev, kf_bcthw
        if is_low_vram or phase == "dit":
            dec_cond = lq_src.unsqueeze(0).to(dtype=compute_dtype).contiguous()
        else:
            dec_cond = lq_src.unsqueeze(0).to(device=step_device, dtype=compute_dtype).contiguous()
        dec_out_frames = t
        latent_buf = _sample_seeded_latent(
            (b, c_lat, t_lat, h_lat, w_lat), seed, compute_dtype, step_device, torch_mod
        )
    else:  # flashvsr
        eff_sigma = raw_sigma
        lq_out_bcthw = _resize_bcthw_video(
            lq_bcthw,
            out_h,
            out_w,
            torch_mod,
            mode="bicubic",
            target_dtype=compute_dtype,
        )
        t_scale = max(1, int(vcfg.get("temporal_scale", 4)))
        if eff_vae_arch == "wan21_causal3d":
            dec_cond = None
            dec_out_frames = 1 if t_lat == 1 else max(t, 1 + (t_lat - 1) * t_scale)
        else:
            trim = int(vcfg.get("first_chunk_trim", 3)) if reset_cache else 0
            f_est = max(1, t_lat * t_scale - trim)
            dec_slice = lq_out_bcthw[:, :, : min(t, f_est), :, :].permute(0, 2, 3, 4, 1)
            dec_cond = dec_slice.to(device="cpu").contiguous() if is_low_vram else dec_slice.contiguous()
            del dec_slice
            dec_out_frames = f_est
        step_cond = lq_out_bcthw * 2.0
        if callable(getattr(step_cond, "sub_", None)):
            step_cond.sub_(1.0)
        else:
            step_cond = step_cond - 1.0
        step_cond = step_cond.to(dtype=compute_dtype).contiguous()
        del lq_out_bcthw
        latent_buf = _sample_seeded_latent(
            (b, c_lat, t_lat, h_lat, w_lat), seed, compute_dtype, step_device, torch_mod
        )

    del lq_bcthw, lq_src
    velocity_buf = torch_mod.zeros_like(latent_buf)

    sp = lib.qf_default_step_vsr_params()
    sp.struct_size = _cabi.sizeof(_vabi.QFStepVsrParams)
    sp.base.struct_size = _cabi.sizeof(_qf_capi.QFStepParams)
    sp.base.latent_in = int(latent_buf.data_ptr())
    sp.base.velocity_out = int(velocity_buf.data_ptr())
    sp.base.velocity_out_capacity = int(velocity_buf.numel()) * int(velocity_buf.element_size())
    sp.base.dims = _vabi._DIM5(b, c_lat, t_lat, h_lat, w_lat)
    sp.base.dtype = compute_qf_dtype
    if ctx_dev is not None:
        sp.base.context = int(ctx_dev.data_ptr())
        sp.base.context_dims = (_cabi.c_int32 * 3)(
            int(ctx_dev.shape[0]), int(ctx_dev.shape[1]), int(ctx_dev.shape[2])
        )
    else:
        sp.base.context = None
        sp.base.context_dims = (_cabi.c_int32 * 3)(0, 0, 0)
    sp.base.context_dtype = compute_qf_dtype
    sp.base.sigma = float(eff_sigma)
    eff_step_index, eff_total_steps = _resolve_vsr_step_progress(
        stream_chunk_index,
        total_stream_chunks,
        tile_index=tile_index,
        total_tiles=total_tiles,
    )
    sp.base.step_index = int(eff_step_index)
    sp.base.total_steps = int(eff_total_steps)
    sp.base.cfg_context_key = int(seed) & ((1 << 64) - 1)
    stream_ptr = _vabi._cuda_stream_ptr(step_device, torch_mod)
    if hasattr(sp.base, "producer_stream"):
        sp.base.producer_stream = stream_ptr
    sp.cond_tensor = int(step_cond.data_ptr())
    sp.cond_tensor_bytes = int(step_cond.numel()) * int(step_cond.element_size())
    sp.cond_dims = _vabi._DIM5(*(int(d) for d in step_cond.shape))
    sp.cond_dtype = compute_qf_dtype
    sp.stream_chunk_index = int(stream_chunk_index)
    sp.tile_index = int(tile_index)
    flags = abi.step_flag_reset_cache if reset_cache else 0
    if step_cond.device.type == "cpu":
        flags |= abi.step_flag_cond_is_host
    eff_final_chunk = (
        bool(is_final_stream_chunk)
        if is_final_stream_chunk is not None
        else (
            total_stream_chunks is not None
            and int(total_stream_chunks) > 0
            and int(stream_chunk_index) == int(total_stream_chunks) - 1
        )
    )
    if eff_final_chunk and (
        not _qfe.is_real_or_versioned_engine_lib(lib) or _qfe.engine_supports_v030(lib)
    ):
        flags |= _qfe.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK
    sp.vsr_flags = flags
    sp.topk_ratio = float(topk_ratio)
    sp.kv_ratio = float(kv_ratio)
    sp.local_range = int(local_range)
    sp.upscale_factor = int(eff_scale) if eff_arch in ("relayvsr", "flashvsr") else int(upscale_factor)
    sp._opts = cond_bytes
    sp.options_json = cond_bytes

    xfm_ctx = ensure_vsr_handle(xfm_ctx)
    xfm_ptr = getattr(xfm_ctx, "xfm", xfm_ctx)
    if xfm_ptr is None:
        raise RuntimeError(f"QuantFunc VSR arch={eff_arch!r} requires a live xfm_ctx")
    default_bp_fn = getattr(lib, "qf_default_session_begin_params", None)
    bp = default_bp_fn() if callable(default_bp_fn) else _qf_capi.QFSessionBeginParams()
    bp.struct_size = _cabi.sizeof(_qf_capi.QFSessionBeginParams)
    bp.width = int(out_w)
    bp.height = int(out_h)
    bp.num_steps = int(eff_total_steps)
    if ctx_dev is not None:
        max_ctx_dims = (int(ctx_dev.shape[0]), int(ctx_dev.shape[1]), int(ctx_dev.shape[2]))
        bp.max_context_dims = (_cabi.c_int32 * 3)(*max_ctx_dims)
    else:
        max_ctx_dims = (0, 0, 0)
    bp.cond_dtype = compute_qf_dtype
    if hasattr(bp, "producer_stream"):
        bp.producer_stream = stream_ptr
    bp._opts = sess_opt_bytes
    bp.options_json = sess_opt_bytes

    # Streaming vsr_session_scope callers keep FlashVSR sessions hoisted across consecutive chunks
    # to preserve lq_proj_/lcsa_attn_ streaming cache. Spatial tile runs via run_tiled_upscale
    # reset cache per tile (reset_cache=True) and set hoist_flashvsr_low_vram=False under
    # low_vram_mode so DiT closes and unloads idle buffers before TCDecoder avoids 6 GB OOM.
    explicit_mid_unload = (
        vram_budget_mb is not None
        and 0 < int(vram_budget_mb) * 1024 * 1024 <= lim.t4_mid_vram_unload_bytes
    )
    scope_flash_hoist = True if scope is None else bool(getattr(scope, "hoist_flashvsr_low_vram", True))
    mid_vram_flash_unload = (
        eff_arch == "flashvsr"
        and reset_cache
        and (explicit_mid_unload or not scope_flash_hoist)
    )
    hoist_flashvsr = (eff_arch == "flashvsr") and scope_flash_hoist and (not mid_vram_flash_unload)
    allow_hoist = (
        True
        if phase == "dit"
        else ((hoist_flashvsr or (not is_low_vram)) and not mid_vram_flash_unload)
    )
    reuse_key = (
        id(lib),
        _vabi._ptr_identity(xfm_ptr),
        int(t),
        int(compute_qf_dtype),
        int(eff_total_steps),
        max_ctx_dims,
        sess_opt_bytes,
    )
    will_reuse_session = (
        scope is not None
        and allow_hoist
        and scope.active_sess_ptr is not None
        and scope.active_key == reuse_key
    )
    if not will_reuse_session:
        dit_ws_b = max(
            0,
            int(getattr(xfm_ctx, "capacity_bytes", 0) or 0),
            int(getattr(xfm_ctx, "host_weight_bytes", 0) or 0),
        )
        dit_vb_b = max(0, int(getattr(xfm_ctx, "vram_budget_bytes", 0) or 0))
        min_dit_b = int(latent_buf.numel()) * int(latent_buf.element_size()) + int(step_cond.numel()) * int(step_cond.element_size())
        _vabi.ensure_stage_cuda_headroom(
            lib,
            peer_ctx=vae_ctx,
            peer_kind="vae",
            device=step_device,
            min_bytes=min_dit_b,
            torch_mod=torch_mod,
            dit_ctx=xfm_ctx,
            dit_ws_bytes=dit_ws_b,
            vram_budget_mb=max(0, int(vram_budget_mb or 0)),
            vram_budget_bytes=dit_vb_b,
            empty_cache_fn=_vabi._cuda_empty_cache_best_effort,
        )
    sess_ptr_val, owns_session = _vabi._acquire_or_reuse_vsr_session(
        lib,
        xfm_ptr=xfm_ptr,
        bp=bp,
        reuse_key=reuse_key,
        allow_hoist=allow_hoist,
        xfm_ctx=xfm_ctx,
    )
    if phase != "dit" and hoist_flashvsr and is_low_vram and scope is not None:
        scope.deferred_unload_targets.append((lib, xfm_ptr))

    step_ok = False
    step_exc: BaseException | None = None
    try:
        st_step = int(lib.qf_xfm_step_vsr(sess_ptr_val, _cabi.byref(sp)))
        if st_step != _qf_capi.QF_OK:
            raise _qfe.make_status_runtime_error(_vabi._format_capi_error(lib, "qf_xfm_step_vsr", st_step), st_step)
        step_ok = True
    except BaseException as exc:
        step_exc = exc
        if not owns_session and scope is not None:
            _vabi._close_scope_session(scope, suppress_errors=True)
        raise
    finally:
        if owns_session:
            try:
                if step_ok:
                    st_end = int(sess_end_fn(sess_ptr_val))
                    if st_end != _qf_capi.QF_OK:
                        raise RuntimeError(_vabi._format_capi_error(lib, "qf_xfm_session_end", st_end))
                else:
                    try:
                        sess_end_fn(sess_ptr_val)
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                _vabi._release_standalone_vsr_session_guard(xfm_ctx)
        if not step_ok:
            try:
                if _qfe.is_oom_exception(step_exc):
                    _vabi._release_handle_vram_best_effort(
                        lib,
                        xfm_ptr,
                        attr_name="xfm",
                        fn_name="qf_xfm_unload_vram",
                        bytes_requested=int(getattr(_qf_capi, "QF_UINT64_MAX", (1 << 64) - 1)),
                    )
                    _vabi._cuda_empty_cache_best_effort(torch_mod, step_device)
                else:
                    _vabi._release_xfm_workspace_best_effort(lib, xfm_ptr, bytes_requested=0)
            except Exception:  # noqa: BLE001
                pass

    decode_latent = (latent_buf.float() - float(eff_sigma) * velocity_buf.float()).to(
        dtype=compute_dtype
    ).contiguous()
    del step_cond, latent_buf, velocity_buf

    if phase == "dit":
        decode_latent_host = (
            decode_latent.to(device=orig_device)
            if _vabi._device_key(decode_latent.device) != _vabi._device_key(orig_device)
            else decode_latent
        )
        del decode_latent
        return {
            "decode_latent": decode_latent_host,
            "dec_cond": dec_cond,
            "c_lat": c_lat,
            "t_lat": t_lat,
            "h_lat": h_lat,
            "w_lat": w_lat,
            "compute_dtype": compute_dtype,
            "compute_qf_dtype": compute_qf_dtype,
            "dec_out_frames": dec_out_frames,
            "eff_vae_tile_size": eff_vae_tile_size,
            "vae_overlap": vae_overlap,
            "s_scale": s_scale,
            "b": b,
            "t": t,
            "step_device": step_device,
            "orig_device": orig_device,
        }

    if (is_low_vram or mid_vram_flash_unload) and not hoist_flashvsr:
        _vabi._release_xfm_workspace_best_effort(lib, xfm_ptr)
        _vabi._cuda_empty_cache_best_effort(torch_mod, step_device)

    use_host_stream_out = (
        (
            eff_vae_arch in ("relayvsr_flash", "flashvsr_tc", "flashvsr_tcdecoder")
            or (is_low_vram and eff_vae_arch == "seedvr2_causal3d")
        )
        and getattr(step_device, "type", None) == "cuda"
        and getattr(orig_device, "type", None) == "cpu"
        and not (scope is not None and scope.prefer_gpu_output)
    )
    if use_host_stream_out:
        out_shape = (b, dec_out_frames, out_h, out_w, 3)
        alloc_empty = getattr(torch_mod, "empty", torch_mod.zeros)
        try:
            out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu", pin_memory=False)
        except (TypeError, RuntimeError):
            out_rgb = alloc_empty(out_shape, dtype=torch_mod.float32, device="cpu")
    else:
        out_rgb = torch_mod.zeros((b, dec_out_frames, out_h, out_w, 3), dtype=compute_dtype, device=step_device)
    _decode_vsr_latent(
        lib,
        arch=eff_arch,
        vae_arch=eff_vae_arch,
        vae_ctx=vae_ctx,
        velocity_buf=decode_latent,
        out_rgb=out_rgb,
        dec_cond=dec_cond,
        c_lat=c_lat,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        qf_dtype=compute_qf_dtype,
        tile_index=tile_index,
        detail=detail,
        reset_cache=reset_cache,
        dec_bytes=dec_bytes,
        vae_tile_size=eff_vae_tile_size,
        vae_overlap=vae_overlap,
        spatial_scale=s_scale,
        step_device=step_device,
        torch_mod=torch_mod,
    )
    if is_low_vram:
        _vabi._cuda_empty_cache_best_effort(torch_mod, step_device)

    res_frames = out_rgb[0, :t]
    if scope is not None and scope.prefer_gpu_output and getattr(step_device, "type", None) == "cuda":
        return res_frames.to(dtype=torch_mod.float32)
    if (
        getattr(res_frames, "dtype", None) == torch_mod.float32
        and _vabi._device_key(res_frames.device) == _vabi._device_key(orig_device)
    ):
        return res_frames
    return res_frames.to(device=orig_device, dtype=torch_mod.float32)


def _make_axis_feather_weights(
    length: int,
    f_start: int,
    f_end: int,
    *,
    blend_curve: str = "linear",
    device: Any,
    dtype: Any,
    torch_mod: Any,
) -> Any:
    return _vtp.make_axis_blend_weights_1d(
        length,
        f_start,
        f_end,
        blend_curve=blend_curve,
        device=device,
        dtype=dtype,
        torch_mod=torch_mod,
    )


def run_tiled_upscale(
    rgb: Any,
    out_h: int,
    out_w: int,
    *,
    scale_factor: int | None,
    align_multiple: int,
    tile_size: int,
    tile_overlap: int,
    vram_budget_bytes: int,
    bytes_per_out_px: int,
    tile_fn: Callable[[Any, int, int, dict[str, int]], Any],
    lib: Any = None,
    device_id: int | None = None,
    torch_mod: Any = None,
    pipe_bundle: Mapping[str, Any] | None = None,
    api_key_override: str | None = None,
    two_phase_low_vram: bool = False,
    phase_dit_fn: Callable[[Any, int, int, dict[str, int]], Any] | None = None,
    phase_vae_fn: Callable[[Any, int, int, dict[str, int]], Any] | None = None,
    between_phases_fn: Callable[[], None] | None = None,
    blend_curve: str = "linear",
    actual_overlap_feather: bool = False,
) -> Any:
    """Plan tiles, invoke ``tile_fn(tile_in, tile_out_h, tile_out_w, rect)``, and feather-blend."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415

    eff_api_key = _vabi._resolve_explicit_api_key(api_key_override) or _vabi.extract_pipe_api_key(pipe_bundle)

    n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]
    lim = _vabi.vsr_limits()
    eff_budget_bytes = int(vram_budget_bytes)
    phys_total = _vabi._probe_total_vram_bytes(
        lib=lib,
        device_id=device_id,
        torch_mod=torch_mod,
        input_device=rgb.device,
    )
    if phys_total > 0:
        eff_budget_bytes = min(eff_budget_bytes, phys_total) if eff_budget_bytes > 0 else phys_total

    integer_scale = scale_factor
    if integer_scale is None and out_h % in_h == 0 and out_w % in_w == 0 and (out_h // in_h) == (out_w // in_w):
        integer_scale = out_h // in_h

    eff_ov_h = min(tile_overlap, out_h // 2) if tile_size == 0 else tile_overlap
    eff_ov_w = min(tile_overlap, out_w // 2) if tile_size == 0 else tile_overlap

    if integer_scale is not None and integer_scale >= 1:
        _, _, rects = _vtp.plan_vsr_tiles(
            in_h,
            in_w,
            num_frames=n_frames,
            scale_factor=integer_scale,
            align_multiple=align_multiple,
            tile_h=tile_size,
            tile_w=tile_size,
            overlap_h=eff_ov_h,
            overlap_w=eff_ov_w,
            vram_budget_bytes=eff_budget_bytes,
            bytes_per_out_px=bytes_per_out_px,
            lib=lib,
            api_key_override=eff_api_key,
            actual_overlap_feather=actual_overlap_feather,
        )
        proportional_map = False
    else:
        _, _, rects = _vtp.plan_vsr_tiles(
            out_h,
            out_w,
            num_frames=n_frames,
            scale_factor=1,
            align_multiple=align_multiple,
            tile_h=tile_size,
            tile_w=tile_size,
            overlap_h=eff_ov_h,
            overlap_w=eff_ov_w,
            vram_budget_bytes=eff_budget_bytes,
            bytes_per_out_px=bytes_per_out_px,
            lib=lib,
            api_key_override=eff_api_key,
            actual_overlap_feather=actual_overlap_feather,
        )
        proportional_map = True

    max_tw = max((int(r["out_x1"]) - int(r["out_x0"]) for r in rects), default=int(out_w))
    max_th = max((int(r["out_y1"]) - int(r["out_y0"]) for r in rects), default=int(out_h))
    low_vram = _vabi._is_low_vram_budget(eff_budget_bytes)
    accum_bytes = int(n_frames) * int(out_h) * int(out_w) * 12
    phys_free = _vabi._probe_free_vram_bytes(
        lib=lib,
        device_id=device_id,
        torch_mod=torch_mod,
        input_device=rgb.device,
    )
    gpu_blend_cap = min(
        lim.gpu_blend_max_bytes,
        max(lim.gpu_blend_min_bytes, int(eff_budget_bytes * lim.gpu_blend_vram_ratio)),
    )
    free_ok = (phys_free <= 0) or (phys_free >= 3 * accum_bytes + lim.gpu_blend_free_headroom_bytes)
    allow_gpu_blend = (
        (not low_vram)
        and (eff_budget_bytes >= lim.gpu_blend_min_vram_bytes)
        and (accum_bytes <= gpu_blend_cap)
        and free_ok
    )

    with _vabi.vsr_session_scope(
        max_tile_w=max_tw,
        max_tile_h=max_th,
        low_vram_mode=low_vram,
        hoist_flashvsr_low_vram=(eff_budget_bytes == 0 or eff_budget_bytes > lim.t4_mid_vram_unload_bytes),
    ) as scope:
        yield_fn = getattr(_qfe, "surgical_yield_native_vram", None)
        if callable(yield_fn) and getattr(rgb.device, "type", "cpu") == "cuda" and eff_budget_bytes > 0:
            keep_vsr = ()
            if isinstance(pipe_bundle, Mapping):
                keep_vsr = tuple(h for h in (pipe_bundle.get("_xfm_ctx"), pipe_bundle.get("_vae_ctx")) if h is not None)
            yield_fn(
                min(eff_budget_bytes, max(int(lim.stage_headroom_min_bytes), 2 << 30)),
                rgb.device,
                target_patchers=None,
                keep_patchers=keep_vsr,
                torch_mod=torch_mod,
            )
        if (
            len(rects) == 1
            and rects[0]["out_x0"] == 0
            and rects[0]["out_y0"] == 0
            and rects[0]["out_x1"] == out_w
            and rects[0]["out_y1"] == out_h
        ):
            single = _invoke_with_tile_step(tile_fn, 0, 1, rgb, out_h, out_w, rects[0])
            out_single = single[:, :out_h, :out_w, :]
            if _vabi._device_key(out_single.device) != _vabi._device_key(rgb.device):
                out_single = out_single.to(device=rgb.device)
            return out_single

        prev_prefer_gpu = scope.prefer_gpu_output
        scope.prefer_gpu_output = allow_gpu_blend
        try:
            accum: Any | None = None
            weights: Any | None = None
            blend_device: Any | None = None
            tile_pred: Any | None = None
            w2d: Any | None = None
            wy: Any | None = None
            wx: Any | None = None

            def _slice_tile_in(rect: dict[str, int]) -> tuple[Any, int, int]:
                ox0, oy0, ox1, oy1 = rect["out_x0"], rect["out_y0"], rect["out_x1"], rect["out_y1"]
                tile_out_h = oy1 - oy0
                tile_out_w = ox1 - ox0
                if proportional_map:
                    iy0 = (oy0 * in_h) // out_h
                    ix0 = (ox0 * in_w) // out_w
                    iy1 = min(in_h, max(iy0 + 1, math.ceil((oy1 * in_h) / out_h)))
                    ix1 = min(in_w, max(ix0 + 1, math.ceil((ox1 * in_w) / out_w)))
                else:
                    iy0, ix0, iy1, ix1 = rect["in_y0"], rect["in_x0"], rect["in_y1"], rect["in_x1"]
                return rgb[:, iy0:iy1, ix0:ix1, :].contiguous(), tile_out_h, tile_out_w

            def _accum_tile(rect: dict[str, int], pred: Any, tile_out_h: int, tile_out_w: int) -> None:
                nonlocal accum, weights, blend_device, w2d, wy, wx
                ox0, oy0, ox1, oy1 = rect["out_x0"], rect["out_y0"], rect["out_x1"], rect["out_y1"]
                if accum is None:
                    out_f = int(pred.shape[0])
                    if allow_gpu_blend and getattr(pred.device, "type", None) == "cuda":
                        blend_device = pred.device
                    elif allow_gpu_blend:
                        blend_device = rgb.device
                    else:
                        blend_device = (
                            torch_mod.device("cpu")
                            if callable(getattr(torch_mod, "device", None))
                            else SimpleNamespace(type="cpu", index=None)
                        )
                    accum = torch_mod.zeros((out_f, out_h, out_w, 3), device=blend_device, dtype=torch_mod.float32)
                    weights = torch_mod.zeros((1, out_h, out_w, 1), device=blend_device, dtype=torch_mod.float32)
                assert blend_device is not None and weights is not None
                if _vabi._device_key(pred.device) != _vabi._device_key(blend_device):
                    pred = pred.to(device=blend_device)
                wy = _make_axis_feather_weights(
                    tile_out_h,
                    rect["feather_top"],
                    rect["feather_bottom"],
                    blend_curve=blend_curve,
                    device=blend_device,
                    dtype=torch_mod.float32,
                    torch_mod=torch_mod,
                )
                wx = _make_axis_feather_weights(
                    tile_out_w,
                    rect["feather_left"],
                    rect["feather_right"],
                    blend_curve=blend_curve,
                    device=blend_device,
                    dtype=torch_mod.float32,
                    torch_mod=torch_mod,
                )
                w2d = (wy.view(1, tile_out_h, 1, 1) * wx.view(1, 1, tile_out_w, 1)).contiguous()
                accum[:, oy0:oy1, ox0:ox1, :] += pred[:, :tile_out_h, :tile_out_w, :] * w2d
                weights[:, oy0:oy1, ox0:ox1, :] += w2d

            use_two_phase = (
                two_phase_low_vram
                and low_vram
                and len(rects) > 1
                and phase_dit_fn is not None
                and phase_vae_fn is not None
            )
            if use_two_phase:
                assert phase_dit_fn is not None and phase_vae_fn is not None
                phase_states: list[Any] = []
                n_rects = len(rects)
                for tile_pos, rect in enumerate(rects):
                    tile_in, tile_out_h, tile_out_w = _slice_tile_in(rect)
                    phase_states.append(
                        (
                            rect,
                            tile_out_h,
                            tile_out_w,
                            _invoke_with_tile_step(phase_dit_fn, tile_pos, n_rects, tile_in, tile_out_h, tile_out_w, rect),
                        )
                    )
                    del tile_in
                _vabi._close_scope_session(scope, suppress_errors=False)
                if between_phases_fn is not None:
                    between_phases_fn()
                for idx in range(len(phase_states)):
                    rect, tile_out_h, tile_out_w, p_state = phase_states[idx]
                    phase_states[idx] = None
                    tile_pred = phase_vae_fn(p_state, tile_out_h, tile_out_w, rect).float()
                    del p_state
                    _accum_tile(rect, tile_pred, tile_out_h, tile_out_w)
                    del tile_pred, w2d, wy, wx
                    tile_pred = None
                    w2d = wy = wx = None
            else:
                n_rects = len(rects)
                for tile_pos, rect in enumerate(rects):
                    tile_in, tile_out_h, tile_out_w = _slice_tile_in(rect)
                    tile_pred = _invoke_with_tile_step(tile_fn, tile_pos, n_rects, tile_in, tile_out_h, tile_out_w, rect).float()
                    del tile_in
                    _accum_tile(rect, tile_pred, tile_out_h, tile_out_w)
                    del tile_pred, w2d, wy, wx
                    tile_pred = None
                    w2d = wy = wx = None

            assert accum is not None and weights is not None
            if (
                callable(getattr(accum, "div_", None))
                and callable(getattr(weights, "clamp_", None))
                and callable(getattr(accum, "clamp_", None))
            ):
                accum.div_(weights.clamp_(min=1e-6)).clamp_(0.0, 1.0)
                out = accum
            else:
                out = (accum / weights.clamp(min=1e-6)).clamp(0.0, 1.0)
            if _vabi._device_key(out.device) != _vabi._device_key(rgb.device):
                out = out.to(device=rgb.device)
            return out
        finally:
            scope.prefer_gpu_output = prev_prefer_gpu
