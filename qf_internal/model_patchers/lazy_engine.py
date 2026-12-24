"""L2 model_patchers submodule `lazy_engine`."""
import inspect
import json
import math
import os
import sys
import threading
import time
import weakref
import torch
import comfy.conds
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.patcher_extension

from .. import _facade as _qf_fac_mp
from ..runtime_policy import _engine_facade as qfe
from ..introspection import safetensors_header as _qfh
qf_sol = _qf_fac_mp.import_root_module("qf_sol", __name__)
from . import batch_algebra as _qf_batch_alg
from ..runtime_policy import cache_registry as _qf_cache_reg
from ..runtime_policy import refine_wire as _qf_refine_wire

from . import cfg_parallel as _cp

_LIVE_LAZY_ENGINES = weakref.WeakSet()
_LIVE_LAZY_ENGINES_LOCK = threading.RLock()


def _live_lazy_xfm_engines():
    with _LIVE_LAZY_ENGINES_LOCK:
        return list(_LIVE_LAZY_ENGINES)


_qf_cache_reg.CACHE_REGISTRY.register_lazy_wrapper_provider(
    "qf_modelpatcher.lazy_xfm_engines",
    _live_lazy_xfm_engines,
    kind="xfm",
)

class QFLazyEngine:
    """Deferred QFEngineHandle proxy: materializes on first real use and applies API key + LoRAs in place."""

    def __init__(self, factory, api_key=None, read_auth=None, peek_cached=None, estimate_cold=None,
                 vram_budget_bytes=0, recipe_key=None, retire=None, bind_cached=None,
                 weight_bit_mode="auto"):
        self._factory = factory
        self._peek_cached = peek_cached
        self._estimate_cold = estimate_cold
        self._retire = retire
        self._bind_cached = bind_cached if callable(bind_cached) else getattr(factory, "_bind_models", None)
        self._real = None
        self._ckey = None
        self._recipe_key = recipe_key
        self._destroyed = False
        self._lora = []
        self._api_key = api_key
        self._read_auth = read_auth
        _norm_wbm = getattr(qfe, "normalize_weight_bit_mode", None)
        self.weight_bit_mode = (
            _norm_wbm(weight_bit_mode) if callable(_norm_wbm) else str(weight_bit_mode or "auto").strip().lower()
        )
        self.capacity_bytes = None
        self.host_weight_bytes = None
        self.vram_budget_bytes = int(vram_budget_bytes or 0)
        self.step_count = 0
        self.sampler_step_count = 0
        with _LIVE_LAZY_ENGINES_LOCK:
            _LIVE_LAZY_ENGINES.add(self)

    def _adopt_real(self, real, ckey):
        if not isinstance(real, qfe.QFEngineHandle) or real.xfm is None:
            raise RuntimeError("QuantFunc factory did not materialize a live transformer handle")
        self._real, self._ckey = real, ckey
        self._destroyed = False
        if real.capacity_bytes > 0:
            self.capacity_bytes = real.capacity_bytes
        hwb = getattr(real, "host_weight_bytes", None)
        if hwb is not None and hwb > 0:
            self.host_weight_bytes = hwb
        self._real.step_count = self.step_count
        self._real.sampler_step_count = self.sampler_step_count
        return self._real

    def _drop_dead_real(self):
        if self._real is not None and self._real.xfm is None:
            self._real = None
            self._ckey = None
            self.capacity_bytes = None
            self.host_weight_bytes = None

    def _engine_identity(self):
        """Canonical identity for ModelPatcher.is_clone(): None when destroyed or anonymous & unmaterialized."""
        if self._real is not None:
            if getattr(self._real, "xfm", None) is None:
                self._drop_dead_real()
            else:
                if self._recipe_key is not None:
                    return ("recipe", self._recipe_key)
                xfm_ptr = self._real.xfm
                val = getattr(xfm_ptr, "value", xfm_ptr)
                if val is None:
                    return None
                return ("xfm", qfe.library_identity(self._real.lib), int(val))
        if self._destroyed:
            return None
        if self._recipe_key is not None:
            return ("recipe", self._recipe_key)
        return None

    def ensure(self):
        self._drop_dead_real()
        if self._real is None:
            with _cp._engine_cache_acquisition(self):
                real, ckey = self._factory()
                self._adopt_real(real, ckey)
        self._apply_runtime_api_key()
        self._apply_runtime_lora()
        return self._real

    def _apply_runtime_api_key(self):
        real, want = self._real, self._api_key
        if getattr(real, "applied_api_key", None) == want:
            return False
        key = want if want is not None else self._read_auth()[0]
        if not key:
            raise RuntimeError(
                "qf_native: this model is signed in with the key from a loader's API key field. This loader's "
                "field is empty and there is no key in config.json or QUANTFUNC_API_KEY to switch to: enter a "
                "key in this loader's API key field, or restore the key in config.json.")
        real.set_api_key(key)
        real.applied_api_key = want
        qfe.info("[qf_native] API key switched in place (no reload): now "
                 + ("this loader's field key" if want is not None else "the key of QUANTFUNC_API_KEY / config.json"),
                 flush=True)
        return True

    def _apply_runtime_lora(self):
        real, want = self._real, self._lora_sig()
        if getattr(real, "applied_lora_sig", "[]") == want:
            return False
        if getattr(real, "current_session", None):
            real.end_session_if_open()
            if getattr(real, "current_session", None):
                time.sleep(_cp._LORA_DRAIN_RETRY_S)
                real.end_session_if_open()
        if getattr(real, "current_session", None):
            raise RuntimeError(
                "qf_native: the LoRA set changed while this model's generation is still running. The engine "
                "applies a LoRA change only between generations; re-queue the prompt.")
        lora = self.lora_set()
        real.applied_lora_sig = None
        try:
            real.set_loras(lora)
        except RuntimeError as e:
            if any(entry.get("path") and qfe.console_safe(entry["path"]) in str(e) for entry in lora):
                warn_lora_not_loaded()
            raise
        real.applied_lora_sig = want
        qfe.info(f"[qf_native] LoRA set applied in place (no reload): {len(lora)} LoRA(s)", flush=True)
        return True

    @property
    def materialized(self):
        return self._real is not None and self._real.xfm is not None

    def ensure_if_cached(self):
        """Return an already-cached QFEngineHandle without ever creating one."""
        if self._real is not None and self._real.xfm is not None:
            return self._real
        self._drop_dead_real()
        if callable(self._peek_cached):
            with _cp._engine_cache_acquisition(self) as acquisition:
                hit = self._peek_cached()
                if hit is not None:
                    eng, ckey = hit
                    if isinstance(eng, qfe.QFEngineHandle) and eng.xfm is not None:
                        if callable(self._bind_cached):
                            self._bind_cached(ckey)
                        self._adopt_real(eng, ckey)
                        return self._real
                acquisition.rollback()
        return None

    def lora_set(self):
        return [dict(e) for e in self._lora]

    def _lora_sig(self):
        return json.dumps(self.lora_set(), sort_keys=True)

    @property
    def lib(self):
        return self.ensure().lib

    @property
    def xfm(self):
        return None if self._real is None else self._real.xfm

    @property
    def current_session(self):
        return None if self._real is None else self._real.current_session

    @current_session.setter
    def current_session(self, v):
        self.ensure().current_session = v

    def retain_reference_audio(self, owner):
        if owner is None:
            if self._real is not None:
                self._real.retain_reference_audio(None)
        else:
            self.ensure().retain_reference_audio(owner)

    def unload_sync(self):
        if self._real is None:
            return qfe.QF_OK
        return self._real.unload_sync()

    def unload_vram(self, bytes_requested=qfe.QF_UINT64_MAX):
        entry = self._real if self.materialized else self.ensure_if_cached()
        return 0 if entry is None else entry.unload_vram(bytes_requested)

    def retire_for_full_unload(self):
        """Retire the cached native handle directly (zero D2H) during unload_all_models if unshared."""
        real = self._real
        ckey = self._ckey
        if real is None or getattr(real, "xfm", None) is None:
            return False
        if ckey is None or not callable(self._retire):
            return False
        if not self._retire(ckey, real, self):
            return False
        self._real = None
        self._ckey = None
        self.capacity_bytes = None
        self.host_weight_bytes = None
        self._destroyed = False
        return True

    def reference_audio_pending(self):
        return self._real is not None and self._real.reference_audio_pending()

    def reference_audio_copy_completed(self):
        assert self._real is not None
        self._real.reference_audio_copy_completed()

    def end_session_if_open(self):
        entry = self._real
        if entry is None or getattr(entry, "xfm", None) is None:
            fn = getattr(self, "ensure_if_cached", None)
            entry = fn() if callable(fn) else None
        return (False, True) if entry is None else entry.end_session_if_open()

    def resident_vram_bytes(self):
        entry = self._real if self.materialized else self.ensure_if_cached()
        return 0 if entry is None else entry.resident_vram_bytes()

    def vram_need_bytes(self, latent_shape):
        entry = self._real if self.materialized else self.ensure_if_cached()
        return 0 if entry is None else entry.vram_need_bytes(latent_shape)

    def cold_vram_need_bytes(self):
        if callable(self._estimate_cold):
            return self._estimate_cold()
        return qfe.ColdNeed(None, None)


def ensure_model_config_attrs(model_config):
    for attr, default in (("manual_cast_dtype", None), ("custom_operations", None),
                          ("optimizations", {}), ("scaled_fp8", None)):
        if inspect.getattr_static(model_config, attr, _cp._ABSENT) is _cp._ABSENT:
            setattr(model_config, attr, default)
    return model_config


def refuse_all_zero_initial_latent(xin, tag):
    """Fail loud before any engine step if the initial latent is pure zeros."""
    if float(xin.abs().max()) == 0.0:
        raise RuntimeError(
            f"qf_native {tag}: the initial latent is ALL ZEROS - denoising pure zeros "
            f"cannot produce an image (it renders a BLACK video). "
            f"Set add_noise=enable on the first sampler stage.")


def tag_lora_rebuild(patcher, lora_entries, rebuild):
    m = patcher.model
    if not isinstance(m._qf, QFLazyEngine):
        raise TypeError(f"tag_lora_rebuild: {type(m).__name__}._qf must be a QFLazyEngine, not {type(m._qf).__name__}")
    m._qf._lora = [dict(e) for e in lora_entries]
    setattr(m, _cp.QF_LORA_STACK_ATTR, list(lora_entries))
    setattr(m, _cp.QF_LORA_REBUILD_ATTR, rebuild)
    return patcher


def family_build(deps, weights_path, create_extra, supported_model, unet_config, make_model, label,
                 pinned_memory=False, parallel_config=None, weight_bit_mode="auto"):
    """Shared builder for all 13 model families: single transformer handle per weight recipe, unified in-place LoRA."""
    get_engine = deps["get_engine"]
    bind_pipeline_model = deps["bind_pipeline_model"]
    read_auth = deps["read_auth"]
    peek_engine = deps.get("peek_engine")
    estimate_engine = deps.get("estimate_engine")
    recipe_key_fn = deps.get("recipe_key")
    retire_engine = deps.get("retire_engine")
    loader_sig = _cp.LOADER_SIG.get()
    api_key = _cp.LOADER_API_KEY.get()
    par_cv = getattr(_cp, "LOADER_PARALLEL_CONFIG", None)
    eff_par = parallel_config if parallel_config is not None else (par_cv.get() if par_cv is not None else None)
    raw_wbm = qfe.normalize_weight_bit_mode(weight_bit_mode)
    if raw_wbm == "auto":
        env_wbm = os.environ.get("QF_WEIGHT_BIT_MODE", "").strip().lower()
        if env_wbm:
            raw_wbm = qfe.normalize_weight_bit_mode(env_wbm)

    def build(lora_entries):
        create_cfg_base = create_extra
        par_fn = getattr(_cp, "_resolve_parallel_for_build", None)
        par_dev_id = None
        if par_fn is not None and eff_par is not None:
            par_dev_id, create_cfg_base = par_fn(eff_par, create_extra)
        wbm_extra = {"weight_bit_mode": raw_wbm} if raw_wbm != "auto" else {}
        create_cfg = dict(create_cfg_base or {}, **({"pinned_memory": True} if pinned_memory else {}), **wbm_extra) or None
        device, device_id = _cp.current_torch_device()
        if par_dev_id is not None and int(par_dev_id) != int(device_id):
            device_id = int(par_dev_id)
            _torch = globals().get("torch")
            if _torch is not None and _torch.cuda.is_available():
                device = _torch.device("cuda", device_id)
        factory, register_model = _cp.make_engine_factory(
            lambda: get_engine(weights_path, create_cfg=create_cfg, device_id=device_id, api_key=api_key),
            bind_pipeline_model)
        peek_fn = ((lambda: peek_engine(weights_path, create_cfg=create_cfg, device_id=device_id))
                   if callable(peek_engine) else None)
        est_fn = ((lambda: estimate_engine(weights_path, create_cfg=create_cfg, device_id=device_id, api_key=api_key))
                  if callable(estimate_engine) else None)
        model_config = supported_model(dict(unet_config))
        ensure_model_config_attrs(model_config)
        budget_mb = int((create_cfg or {}).get("vram_budget_mb") or 0)
        par_frag = None
        if eff_par is not None:
            try:
                from .. import _facade as _qf_fmg; _qfmg = _qf_fmg.import_root_module('qf_multigpu', __name__)  # noqa: PLC0415
            except Exception:  # noqa: BLE001
                _qfmg = None
            if _qfmg is not None and callable(getattr(_qfmg, "parallel_cache_key_fragment", None)):
                par_frag = _qfmg.parallel_cache_key_fragment(eff_par, role="transformer")
        rk = (recipe_key_fn(weights_path, create_cfg=create_cfg, device_id=device_id)
              if callable(recipe_key_fn)
              else (weights_path, int(device_id),
                    globals()["json"].dumps(create_cfg or {}, sort_keys=True)
                    if "json" in globals()
                    else repr(sorted((create_cfg or {}).items())),
                    par_frag))
        engine = QFLazyEngine(factory, api_key=api_key, read_auth=read_auth,
                              peek_cached=peek_fn, estimate_cold=est_fn,
                              vram_budget_bytes=max(0, budget_mb) << 20,
                              recipe_key=rk, retire=retire_engine,
                              weight_bit_mode=raw_wbm)
        model = make_model(model_config, engine, device)
        model._qf_loader_sig = loader_sig
        set_par_fn = getattr(model, "set_parallel_config", None)
        if eff_par is not None and callable(set_par_fn):
            set_par_fn(eff_par)
        register_model(model)
        patcher = QFModelPatcher(
            model,
            load_device=device,
            offload_device=comfy.model_management.unet_offload_device(),
            weight_bit_mode=raw_wbm,
        )
        qfe.info(label)
        return tag_lora_rebuild(patcher, lora_entries, build)

    return build


def lora_stack_of(patcher):
    return list(getattr(getattr(patcher, "model", None), _cp.QF_LORA_STACK_ATTR, []) or [])


def rebuild_of(patcher):
    return getattr(getattr(patcher, "model", None), _cp.QF_LORA_REBUILD_ATTR, None)


def warn_lora_not_loaded(stock_loader=False):
    if stock_loader:
        msg = (
            f"ComfyUI's Load LoRA / LoraLoaderModelOnly nodes cannot apply a LoRA to this QuantFunc model. "
            f"Use the \"{_cp.NATIVE_LORA_NODE}\" node instead (and convert non-diffusers LoRAs with "
            f"scripts/qf_lora_convert.py). Documentation: {_cp.LORA_CONVERT_URL}"
        )
        _cp._log.warning("[qf_native] %s", msg)
        return msg
    msg = (
        f"LoRA could not be loaded for this QuantFunc model: the \"{_cp.NATIVE_LORA_NODE}\" node cannot use this file "
        f"(it is not in the format that node takes, or it is a LoRA for another model). "
        f"Please read {_cp.LORA_CONVERT_URL}"
    )
    _cp._log.warning("[qf_native] %s", msg)
    return msg


def _in_comfy_lora_load(frame):
    while frame is not None:
        if frame.f_code.co_name == "load_lora_for_models" and frame.f_globals.get("__name__") == "comfy.sd":
            return True
        frame = frame.f_back
    return False


_LIVE_PATCHERS = weakref.WeakSet()
_LIVE_PATCHERS_LOCK = threading.RLock()


def _is_engine_materialized(eng):
    """Return True iff eng is a live materialized native transformer handle (never a cold lazy proxy)."""
    if eng is None:
        return False
    if isinstance(eng, QFLazyEngine):
        real = getattr(eng, "_real", None)
        return real is not None and getattr(real, "xfm", None) is not None
    if hasattr(eng, "_real"):
        real = getattr(eng, "_real", None)
        if real is not None:
            return getattr(real, "xfm", None) is not None
        return getattr(eng, "xfm", None) is not None
    return getattr(eng, "xfm", None) is not None


def _engine_peer_identity(eng):
    if eng is None:
        return None
    real = getattr(eng, "_real", None) if isinstance(eng, QFLazyEngine) else eng
    if real is None:
        return None
    xfm_ptr = getattr(real, "xfm", None)
    if xfm_ptr is None:
        return None
    val = getattr(xfm_ptr, "value", xfm_ptr)
    if val is None:
        return None
    lib = getattr(real, "lib", None)
    lib_id = qfe.library_identity(lib) if lib is not None else ("id", id(lib))
    return ("xfm", lib_id, int(val))


def _engine_device_id(eng):
    if eng is None:
        return 0
    real = getattr(eng, "_real", None) if isinstance(eng, QFLazyEngine) else eng
    src = real if real is not None else eng
    did = getattr(src, "device_id", 0)
    return int(did) if isinstance(did, int) and not isinstance(did, bool) else 0


def has_materialized_peer_on_device(self_engine, device_id=None):
    """Return True iff another materialized QF transformer handle is live on the same device."""
    if not _is_engine_materialized(self_engine):
        return False
    target_dev = _engine_device_id(self_engine) if device_id is None else int(device_id)
    self_id = _engine_peer_identity(self_engine)
    self_real = getattr(self_engine, "_real", None) if isinstance(self_engine, QFLazyEngine) else self_engine
    candidates = []
    with _LIVE_PATCHERS_LOCK:
        candidates.extend(list(_LIVE_PATCHERS))
    cmm = getattr(globals().get("comfy"), "model_management", None)
    loaded_models = getattr(cmm, "current_loaded_models", None) if cmm is not None else None
    if isinstance(loaded_models, (list, tuple)):
        for lm in loaded_models:
            mp = getattr(lm, "model", None)
            if isinstance(mp, QFModelPatcher):
                candidates.append(mp)
    seen_patchers = set()
    for p in candidates:
        pid = id(p)
        if pid in seen_patchers:
            continue
        seen_patchers.add(pid)
        eng = p._engine()
        if eng is None or eng is self_engine:
            continue
        if not _is_engine_materialized(eng):
            continue
        real = getattr(eng, "_real", None) if isinstance(eng, QFLazyEngine) else eng
        if real is self_real:
            continue
        other_id = _engine_peer_identity(eng)
        if self_id is not None and other_id is not None and other_id == self_id:
            continue
        if _engine_device_id(eng) == target_dev:
            return True
    return False


@qfe.console_safe_methods
class QFModelPatcher(comfy.model_patcher.ModelPatcher):
    """ComfyUI ModelPatcher with direct PC Engine VRAM coexistence (no ABI-2 resource broker)."""

    def __init__(self, *args, weight_bit_mode="auto", **kwargs):
        super().__init__(*args, **kwargs)
        _norm_wbm = getattr(qfe, "normalize_weight_bit_mode", None)
        self.weight_bit_mode = (
            _norm_wbm(weight_bit_mode) if callable(_norm_wbm) else str(weight_bit_mode or "auto").strip().lower()
        )
        # Keep self.size strictly for Torch module bytes so clone() never compounds native VRAM.
        self.size = 0
        if getattr(self, "model", None) is not None:
            if getattr(self, "load_device", None) is not None:
                self.model._qf_load_device = self.load_device
            if not hasattr(self.model, "_qf_pending_warm_bytes"):
                self.model._qf_pending_warm_bytes = 0
            if not hasattr(self.model, "_qf_evicted_since_last_session"):
                self.model._qf_evicted_since_last_session = False
        with _LIVE_PATCHERS_LOCK:
            _LIVE_PATCHERS.add(self)
        self.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                                  "quantfunc.request_geometry", QFModelPatcher._sampling_geometry)
        self.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP,
                                   "quantfunc.on_cleanup", QFModelPatcher._on_cleanup)
        self._ensure_prepare_sampling_wrapper()

    def _ensure_prepare_sampling_wrapper(self):
        """Register official WrappersMP.PREPARE_SAMPLING hook once (graceful no-op on older ComfyUI)."""
        wrappers_mp = getattr(getattr(comfy, "patcher_extension", None), "WrappersMP", None)
        prepare_key = getattr(wrappers_mp, "PREPARE_SAMPLING", None)
        if prepare_key is None:
            return
        get_w = getattr(self, "get_wrappers", None)
        existing = list(get_w(prepare_key, _cp._PREPARE_SAMPLING_WRAPPER_KEY)) if callable(get_w) else []
        if len(existing) == 1 and existing[0] is QFModelPatcher._prepare_sampling_evict:
            return
        if existing:
            rem_w = getattr(self, "remove_wrappers_with_key", None)
            if callable(rem_w):
                rem_w(prepare_key, _cp._PREPARE_SAMPLING_WRAPPER_KEY)
        self.add_wrapper_with_key(
            prepare_key, _cp._PREPARE_SAMPLING_WRAPPER_KEY, QFModelPatcher._prepare_sampling_evict
        )

    def _reclaim_before_prepare_sampling(
        self,
        *,
        noise_shape=None,
        conds=None,
        model_options=None,
        force_offload=False,
    ):
        """Preemptively full-evict idle non-kept models before ComfyUI load_models_gpu() runs partial_unload."""
        cuda_dev = getattr(self, "load_device", None)
        if getattr(cuda_dev, "type", None) != "cuda":
            return 0
        if not torch.cuda.is_available():
            return 0
        cmm = comfy.model_management
        vram_state_cls = getattr(cmm, "VRAMState", None)
        if vram_state_cls is not None and getattr(cmm, "vram_state", None) == vram_state_cls.DISABLED:
            return 0

        extra_models = []
        inference_memory = 0
        try:
            import comfy.sampler_helpers as sh  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            sh = None
        if sh is not None and isinstance(conds, dict):
            get_add = getattr(sh, "get_additional_models", None)
            if callable(get_add):
                try:
                    add_m, inf_m = get_add(conds, self.model_dtype())
                    extra_models.extend(add_m)
                    inference_memory += int(inf_m or 0)
                except Exception:  # noqa: BLE001
                    pass
        if sh is not None and isinstance(model_options, dict):
            get_opt = getattr(sh, "get_additional_models_from_model_options", None)
            if callable(get_opt):
                try:
                    extra_models.extend(get_opt(model_options))
                except Exception:  # noqa: BLE001
                    pass
        get_nested = getattr(self, "get_nested_additional_models", None)
        if callable(get_nested):
            try:
                extra_models.extend(get_nested())
            except Exception:  # noqa: BLE001
                pass

        target_models = []
        seen_ids = set()
        for m in [self] + extra_models:
            if m is None:
                continue
            mid = id(m)
            if mid not in seen_ids:
                seen_ids.add(mid)
                target_models.append(m)
            pm_fn = getattr(m, "model_patches_models", None)
            if callable(pm_fn):
                try:
                    for pm in pm_fn():
                        if pm is not None and id(pm) not in seen_ids:
                            seen_ids.add(id(pm))
                            target_models.append(pm)
                except Exception:  # noqa: BLE001
                    pass

        keep_list = list(target_models)
        inner = getattr(self, "model", None)
        keep_fn = getattr(inner, "_stage_keep_objects", None) if inner is not None else None
        if callable(keep_fn):
            try:
                for obj in keep_fn():
                    if obj is not None and id(obj) not in seen_ids:
                        seen_ids.add(id(obj))
                        keep_list.append(obj)
            except Exception:  # noqa: BLE001
                pass
        else:
            for obj in (inner, self._engine()):
                if obj is not None and id(obj) not in seen_ids:
                    seen_ids.add(id(obj))
                    keep_list.append(obj)

        total_vram = qfe.cuda_total_vram_bytes(cuda_dev)
        load_mem_req = 0
        for m in target_models:
            if not qfe._same_cuda_device(getattr(m, "load_device", None), cuda_dev):
                continue
            try:
                cur_dev_fn = getattr(m, "current_loaded_device", None)
                cur_dev = cur_dev_fn() if callable(cur_dev_fn) else None
                m_size = int(m.model_size() or 0)
                if qfe._same_cuda_device(cur_dev, cuda_dev):
                    m_loaded = int(m.loaded_size() or 0)
                    load_mem_req += max(0, m_size - m_loaded)
                else:
                    load_mem_req += max(0, m_size)
            except Exception:  # noqa: BLE001
                pass

        est_mem = 0
        if force_offload:
            est_mem = total_vram if total_vram > 0 else load_mem_req
        elif sh is not None and noise_shape is not None and isinstance(conds, dict):
            est_fn = getattr(sh, "estimate_memory", None)
            if callable(est_fn):
                try:
                    mem_req, _min_req = est_fn(self, noise_shape, conds)
                    est_mem = max(0, int(mem_req or 0))
                except Exception:  # noqa: BLE001
                    est_mem = 0

        min_inf = 0
        min_inf_fn = getattr(cmm, "minimum_inference_memory", None)
        if callable(min_inf_fn):
            try:
                min_inf = int(min_inf_fn() or 0)
            except Exception:  # noqa: BLE001
                min_inf = 0
        extra_res = 0
        extra_res_fn = getattr(cmm, "extra_reserved_memory", None)
        if callable(extra_res_fn):
            try:
                extra_res = int(extra_res_fn() or 0)
            except Exception:  # noqa: BLE001
                extra_res = 0
        extra_mem = max(min_inf, est_mem + inference_memory + extra_res)

        # Match ComfyUI load_models_gpu() 1.1x model-load headroom so free_memory() never
        # enters partially_unload on idle non-kept models.
        comfy_free_target = int(load_mem_req * 1.1) + extra_mem

        stage_need = 0
        stage_need_fn = getattr(inner, "_stage_needed_free_bytes", None) if inner is not None else None
        if callable(stage_need_fn):
            try:
                stage_need = int(stage_need_fn(cuda_dev) or 0)
            except Exception:  # noqa: BLE001
                stage_need = 0

        raw_needed = max(comfy_free_target, stage_need)
        needed = qfe.compute_stage_vram_target_bytes(raw_needed, total_vram, is_vae=False)
        par_devs = getattr(inner, "_parallel_devices", lambda: [])() if inner is not None else []
        if needed <= 0 and len(par_devs) <= 1:
            return 0
        freed = 0
        if needed > 0:
            freed = qfe.reclaim_comfy_vram_for_stage(
                needed,
                cuda_dev,
                keep_patchers=tuple(keep_list),
                force_full_evict_idle_non_kept=True,
            )
        if len(par_devs) > 1:
            prim_idx = getattr(cuda_dev, "index", None)
            sec_need = max(needed, int(stage_need or 0))
            for dev_idx in par_devs:
                if prim_idx is not None and int(dev_idx) == int(prim_idx):
                    continue
                try:
                    sec_dev = torch.device("cuda", int(dev_idx))
                    sec_total = qfe.cuda_total_vram_bytes(sec_dev)
                    sec_target = qfe.compute_stage_vram_target_bytes(sec_need, sec_total, is_vae=False)
                    if sec_target > 0:
                        freed += qfe.reclaim_comfy_vram_for_stage(
                            sec_target,
                            sec_dev,
                            keep_patchers=tuple(keep_list),
                            force_full_evict_idle_non_kept=True,
                        )
                except Exception:  # noqa: BLE001
                    pass
        return freed

    @staticmethod
    def _prepare_sampling_evict(executor, *args, **kwargs):
        arg_iter = iter(args)
        model = next(arg_iter, kwargs.get("model"))
        noise_shape = next(arg_iter, kwargs.get("noise_shape"))
        conds = next(arg_iter, kwargs.get("conds"))
        model_options = next(arg_iter, kwargs.get("model_options"))
        next(arg_iter, kwargs.get("force_full_load", False))
        force_offload = bool(next(arg_iter, kwargs.get("force_offload", False)))
        if isinstance(model, QFModelPatcher):
            try:
                model._reclaim_before_prepare_sampling(
                    noise_shape=noise_shape,
                    conds=conds,
                    model_options=model_options,
                    force_offload=force_offload,
                )
            except Exception as exc:  # noqa: BLE001
                _cp._log.warning("[qf_native] preemptive prepare_sampling eviction skipped: %s", exc)
        return executor(*args, **kwargs)

    @staticmethod
    def _sampling_geometry(executor, *args, **kwargs):
        model = executor.class_obj.model_patcher.model
        shapes = kwargs.get("latent_shapes", args[_cp._OUTER_SAMPLE_LATENT_SHAPES_ARG]
                            if len(args) > _cp._OUTER_SAMPLE_LATENT_SHAPES_ARG else None)
        sampler = kwargs.get("sampler", args[2] if len(args) > 2 else None)
        token = _cp._QF_SAMPLING_GEOMETRY.set((model, shapes))
        run_token = _cp._QF_RUN_ID.set(next(_cp._QF_RUN_COUNTER))
        sampler_token = None
        try:
            if sampler is not None:
                sampler_token = _cp._qf_sampler_policy.enter_active_sampler(sampler)
            restore = getattr(model, "_qf_restore_frozen_audio", None)
            if restore is not None and "denoise_mask_function" in executor.class_obj.model_options:
                restore = None
            output = executor(*args, **kwargs)
            if restore is not None and "denoise_mask_function" not in executor.class_obj.model_options:
                return restore(output, *args, **kwargs)
            return output
        finally:
            try:
                eng = getattr(model, "_qf", None)
                if eng is not None and callable(getattr(eng, "end_session_if_open", None)):
                    try:
                        was_open, _ = eng.end_session_if_open()
                        if was_open and hasattr(model, "_qf_needs_begin"):
                            model._qf_needs_begin = True
                    except Exception as exc:  # noqa: BLE001
                        _cp._log.warning("[qf_native] session close after sampling returned error: %s", exc)
            finally:
                clr = getattr(model, "_clear_schedule_cache", None)
                if callable(clr):
                    clr()
                rel_refs_fn = getattr(model, "_release_run_tensor_refs", None)
                if callable(rel_refs_fn):
                    try:
                        rel_refs_fn()
                    except Exception:  # noqa: BLE001
                        pass
                if sampler_token is not None:
                    _cp._qf_sampler_policy.reset_active_sampler(sampler_token)
                _cp._QF_RUN_ID.reset(run_token)
                _cp._QF_SAMPLING_GEOMETRY.reset(token)

    @staticmethod
    def _on_cleanup(patcher):
        if sys is None or sys.is_finalizing():
            return
        model = getattr(patcher, "model", None)
        eng_fn = getattr(patcher, "_engine", None)
        eng = eng_fn() if callable(eng_fn) else getattr(model, "_qf", None)
        if eng is not None and callable(getattr(eng, "end_session_if_open", None)):
            try:
                was_open, closed = eng.end_session_if_open()
                if was_open and closed and hasattr(model, "_qf_needs_begin"):
                    model._qf_needs_begin = True
            except Exception as exc:  # noqa: BLE001
                _cp._log.warning("[qf_native] session close during on_cleanup returned error: %s", exc)
        rel = getattr(model, "_release_scratch_buffers", None)
        if callable(rel):
            try:
                rel()
            except Exception as exc:  # noqa: BLE001
                _cp._log.warning("[qf_native] scratch release during on_cleanup returned error: %s", exc)
        reset_fn = getattr(model, "_reset_run_cond_state", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:  # noqa: BLE001
                pass

        load_dev = getattr(patcher, "load_device", None)
        if load_dev is None or getattr(load_dev, "type", None) != "cuda":
            return
        cmm = comfy.model_management
        vram_state = getattr(cmm, "vram_state", None)
        vram_state_cls = getattr(cmm, "VRAMState", None)
        if vram_state_cls is not None and vram_state == vram_state_cls.DISABLED:
            return
        if eng is None or not callable(getattr(eng, "unload_vram", None)):
            return

        disable_smart = bool(getattr(cmm, "DISABLE_SMART_MEMORY", False))
        no_vram = vram_state_cls is not None and vram_state == vram_state_cls.NO_VRAM
        high_vram = vram_state_cls is not None and vram_state == vram_state_cls.HIGH_VRAM
        try:
            if disable_smart or no_vram:
                eng.unload_vram(qfe.QF_UINT64_MAX)
                return
            if high_vram:
                return
            min_inf_fn = getattr(cmm, "minimum_inference_memory", None)
            free_fn = getattr(cmm, "get_free_memory", None)
            if not callable(min_inf_fn) or not callable(free_fn):
                return
            min_inf = int(min_inf_fn())
            free_now = int(free_fn(load_dev))
            if free_now < min_inf:
                eng.unload_vram(min_inf - free_now)
        except Exception as exc:  # noqa: BLE001
            _cp._log.warning("[qf_native] native VRAM trim during on_cleanup skipped (busy or error): %s", exc)

    def _engine(self):
        return getattr(getattr(self, "model", None), "_qf", None)

    def _engine_identity(self):
        eng = self._engine()
        if eng is None:
            return None
        id_fn = getattr(eng, "_engine_identity", None)
        if callable(id_fn):
            return id_fn()
        if getattr(eng, "xfm", None) is None:
            return None
        xfm_ptr = eng.xfm
        val = getattr(xfm_ptr, "value", xfm_ptr)
        if val is None:
            return None
        return ("xfm", qfe.library_identity(eng.lib), int(val))

    def is_clone(self, other):
        if super().is_clone(other):
            return True
        if not isinstance(other, QFModelPatcher):
            return False
        self_id = self._engine_identity()
        other_id = other._engine_identity()
        return self_id is not None and self_id == other_id

    def _torch_model_size(self):
        return super().model_size()

    def clone(self, *args, **kwargs):
        cloned = super().clone(*args, **kwargs)
        if isinstance(cloned, QFModelPatcher):
            cloned.size = 0
            cloned._ensure_prepare_sampling_wrapper()
            with _LIVE_PATCHERS_LOCK:
                _LIVE_PATCHERS.add(cloned)
        return cloned

    def add_patches(self, patches, *args, **kwargs):
        strength = args[0] if args else kwargs.get("strength_patch", 1.0)
        if strength and _in_comfy_lora_load(getattr(inspect.currentframe(), "f_back", None)):
            msg = warn_lora_not_loaded(stock_loader=True)
            raise RuntimeError(msg)
        return super().add_patches(patches, *args, **kwargs)

    def is_dynamic(self):
        return False

    def loaded_size(self):
        base = super().loaded_size()
        eng = self._engine()
        if eng is None:
            return base
        resident = int(eng.resident_vram_bytes())
        pending = int(getattr(self.model, "_qf_pending_warm_bytes", 0) or 0)
        return base + max(resident, pending)

    def model_size(self):
        base = self._torch_model_size()
        eng = self._engine()
        if eng is None:
            return base
        resident = int(eng.resident_vram_bytes())
        cap = int(getattr(eng, "capacity_bytes", 0) or 0)
        is_cuda = getattr(getattr(self, "load_device", None), "type", None) == "cuda"
        if (resident or cap) and not is_cuda:
            return base + max(resident, cap)
        eff_target = 0
        cold_fn = getattr(eng, "cold_vram_need_bytes", None)
        if callable(cold_fn):
            try:
                cold = cold_fn()
            except Exception:  # noqa: BLE001
                cold = None
            if cold is not None and getattr(cold, "bytes", None) is not None:
                total_vram = None
                if is_cuda:
                    try:
                        total_vram = int(comfy.model_management.get_total_memory(self.load_device))
                    except Exception:  # noqa: BLE001
                        total_vram = None
                budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
                eff_fn = getattr(cold, "effective_model_bytes", None)
                eff_target = (int(eff_fn(total_vram, vram_budget_bytes=budget))
                              if callable(eff_fn) else int(getattr(cold, "bytes", 0) or 0))
        if resident or cap:
            return base + max(resident, cap, eff_target)
        return base + eff_target

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        torch_size = int(self._torch_model_size())
        if torch_size == 0:
            return qfe.finish_zero_torch_patcher_load(
                self,
                device_to=device_to,
                lowvram_model_memory=lowvram_model_memory,
                force_patch_weights=force_patch_weights,
                full_load=full_load,
            )
        res = super().load(
            device_to=device_to,
            lowvram_model_memory=lowvram_model_memory,
            force_patch_weights=force_patch_weights,
            full_load=full_load,
        )
        if getattr(self.model, "model_loaded_weight_memory", 0) > torch_size:
            self.model.model_loaded_weight_memory = torch_size
        return res

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        if device_to != self.load_device:
            raise ValueError("a QuantFunc MODEL cannot migrate its native resources")
        if extra_memory < 0:
            self.partially_unload(
                self.offload_device,
                -extra_memory,
                force_patch_weights=force_patch_weights,
                _allow_full_evict=False,
            )
            return 0
        eng = self._engine()
        was_materialized = _is_engine_materialized(eng)
        before_native = int(eng.resident_vram_bytes()) if eng is not None else 0
        if was_materialized and before_native == 0 and getattr(self, "model", None) is not None:
            self.model._qf_evicted_since_last_session = True
        if eng is not None and callable(getattr(eng, "ensure", None)):
            _keep_objs = (self, getattr(self, "model", None), eng)
            with qfe.active_stage_patchers(*_keep_objs):
                if getattr(device_to, "type", None) == "cuda":
                    real = getattr(eng, "_real", None)
                    if real is None or getattr(real, "xfm", None) is None:
                        cold_fn = getattr(eng, "cold_vram_need_bytes", None)
                        cold = None
                        if callable(cold_fn):
                            try:
                                cold = cold_fn()
                            except Exception:  # noqa: BLE001
                                cold = None
                        cold_need = 0
                        if cold is not None and getattr(cold, "bytes", None) is not None and int(cold.bytes) > 0:
                            total_vram = qfe.cuda_total_vram_bytes(device_to)
                            budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
                            eff_fn = getattr(cold, "effective_model_bytes", None)
                            eff_b = (int(eff_fn(total_vram if total_vram > 0 else None, vram_budget_bytes=budget))
                                     if callable(eff_fn) else int(cold.bytes))
                            work_b = int(getattr(cold, "working_set_floor_bytes", 0) or 0)
                            margin_b = qfe.stage_vram_safety_margin_bytes(
                                device_to, total_vram_bytes=total_vram, vram_budget_bytes=budget)
                            cold_need = qfe.compute_stage_vram_target_bytes(
                                eff_b + work_b + margin_b, total_vram, is_vae=False)
                            if cold_need > 0:
                                qfe.reclaim_comfy_vram_for_stage(cold_need, device_to, keep_patchers=_keep_objs)
                        _mdl = getattr(self, "model", None)
                        _evicted = bool(getattr(_mdl, "_qf_evicted_since_last_session", False))
                        _par_fn = getattr(_mdl, "_parallel_devices", None)
                        try:
                            _par_devs = list(_par_fn() or ()) if callable(_par_fn) else []
                        except Exception:  # noqa: BLE001
                            _skip_soft_empty = False
                        else:
                            _headroom_devs = _par_devs if _par_devs else device_to
                            _skip_soft_empty = _cp._has_ample_vram_headroom_to_skip_soft_empty(
                                _headroom_devs,
                                cold_need,
                                evicted_since_last=_evicted,
                                vram_budget_bytes=getattr(eng, "vram_budget_bytes", 0),
                                resident_bytes=before_native,
                            )
                        if not _skip_soft_empty:
                            _cp._maybe_soft_empty_torch_cache(device_to)
                eng.ensure()
        torch_size = int(self._torch_model_size())
        if torch_size == 0:
            before_torch = 0
            cur_uuid = getattr(self.model, "current_weight_patches_uuid", None)
            uuid_changed = cur_uuid != getattr(self, "patches_uuid", None)
            if uuid_changed and callable(getattr(self, "unpatch_model", None)):
                self.unpatch_model(self.offload_device, unpatch_weights=True)
            if (uuid_changed or bool(getattr(self, "object_patches", None))) and callable(
                getattr(self, "patch_model", None)
            ):
                self.patch_model(load_weights=False)
            self.load(device_to=device_to, force_patch_weights=force_patch_weights)
            after_torch = 0
        else:
            before_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
            super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)
            # ComfyUI's full_load path copies self.model_size() (which includes native bytes) into
            # model_loaded_weight_memory; clamp to Torch-only size so loaded_size() never double-counts native VRAM.
            torch_size = int(self._torch_model_size())
            if getattr(self.model, "model_loaded_weight_memory", 0) > torch_size:
                self.model.model_loaded_weight_memory = torch_size
            after_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
        after_native = int(eng.resident_vram_bytes()) if eng is not None else 0
        evicted = bool(getattr(self.model, "_qf_evicted_since_last_session", False))
        if was_materialized and after_native == before_native and (evicted or before_native == 0):
            target_native = max(0, int(self.model_size()) - int(torch_size))
            if after_native < target_native:
                old_pending = int(getattr(self.model, "_qf_pending_warm_bytes", 0) or 0)
                base_cur = max(after_native, old_pending)
                if extra_memory <= 0 or extra_memory < 1:
                    # 0 or ComfyUI model_management.py:1032 lowvram_model_memory=0.1 sentinel -> full target budget
                    new_pending = target_native
                else:
                    new_pending = min(target_native, base_cur + int(extra_memory))
                planned_delta = max(0, new_pending - base_cur)
                self.model._qf_pending_warm_bytes = new_pending
                return max(0, (after_torch - before_torch) + planned_delta)
        return max(0, (after_torch - before_torch) + (after_native - before_native))

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False, *, _allow_full_evict=True):
        freed_native = 0
        if isinstance(memory_to_free, float) and math.isinf(memory_to_free):
            want = qfe.QF_UINT64_MAX if memory_to_free > 0 else 0
        else:
            want = max(0, min(int(memory_to_free), qfe.QF_UINT64_MAX))
        eng = self._engine()
        if want > 0 and eng is not None and callable(getattr(eng, "unload_vram", None)):
            end_fn = getattr(eng, "end_session_if_open", None)
            closed = True
            if callable(end_fn):
                try:
                    was_open, closed = end_fn()
                    if was_open and closed and hasattr(self.model, "_qf_needs_begin"):
                        self.model._qf_needs_begin = True
                except Exception as exc:  # noqa: BLE001
                    closed = False
                    _cp._log.warning("[qf_native] session close before partial unload returned error: %s", exc)
            unload_target = want
            if _allow_full_evict and closed and unload_target < qfe.QF_UINT64_MAX:
                res_fn = getattr(eng, "resident_vram_bytes", None)
                resident = 0
                if callable(res_fn):
                    try:
                        resident = int(res_fn())
                    except Exception:  # noqa: BLE001
                        resident = 0
                tight_gpu_evict = False
                if qfe.in_free_memory() and getattr(getattr(self, "load_device", None), "type", None) == "cuda":
                    total_vram = qfe.cuda_total_vram_bytes(self.load_device)
                    budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
                    effective_total = (
                        min(total_vram, budget) if (total_vram > 0 and budget > 0)
                        else (budget if budget > 0 else total_vram)
                    )
                    if 0 < effective_total < _cp._PARTIAL_UNLOAD_TIGHT_GPU_CAP_BYTES:
                        rem_resident = max(0, resident - want)
                        remaining_non_self = max(0, effective_total - rem_resident)
                        if remaining_non_self < _cp._PARTIAL_UNLOAD_TIGHT_HEADROOM_BYTES:
                            tight_gpu_evict = True
                if (
                    resident >= _cp._PARTIAL_UNLOAD_FULL_EVICT_MIN_BYTES
                    and (want >= int(resident * _cp._PARTIAL_UNLOAD_FULL_EVICT_FRAC) or tight_gpu_evict)
                ):
                    unload_target = qfe.QF_UINT64_MAX
            unload_failed = False
            retired = False
            try:
                freed_native, retired = qfe.offload_handle_vram_with_oom_fallback(
                    eng, unload_target, allow_retire=True, raise_non_oom=True,
                )
            except Exception as exc:  # noqa: BLE001 - busy session / OOM callback must not crash unload
                unload_failed = True
                _cp._log.warning("[qf_native] partial VRAM unload skipped (busy or error): %s", exc)
            if not unload_failed and getattr(self, "model", None) is not None:
                old_pending = int(getattr(self.model, "_qf_pending_warm_bytes", 0) or 0)
                if retired:
                    self.model._qf_evicted_since_last_session = False
                    self.model._qf_pending_warm_bytes = 0
                elif freed_native > 0:
                    self.model._qf_evicted_since_last_session = True
                    self.model._qf_pending_warm_bytes = max(0, old_pending - freed_native)
                elif old_pending > 0:
                    actual_native = int(eng.resident_vram_bytes())
                    if actual_native == 0:
                        released_pending = min(want, old_pending)
                        self.model._qf_pending_warm_bytes = old_pending - released_pending
                        freed_native = released_pending
                if unload_target == qfe.QF_UINT64_MAX or retired:
                    self.model._qf_pending_warm_bytes = 0
                    self.model._qf_evicted_since_last_session = not retired
                    rel = getattr(self.model, "_release_scratch_buffers", None)
                    if callable(rel):
                        rel()
                if freed_native > 0 or retired:
                    qfe.note_free_memory_native_freed(max(1, freed_native))
            clr = getattr(self.model, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
        if int(self._torch_model_size()) == 0:
            if getattr(self, "model", None) is not None:
                self.model.model_loaded_weight_memory = 0
                self.model.model_lowvram = False
            return freed_native
        return freed_native + super().partially_unload(device_to, memory_to_free,
                                                       force_patch_weights=force_patch_weights)

    def adopt_comfy_state_from(self, src):
        override = (self.model, (self.backup, self.backup_buffers,
                                 self.object_patches_backup, self.pinned))
        self.model.adopt_session_dials_from(src.model)
        return src.clone(model_override=override)

    def detach(self, unpatch_all=True):
        if sys is None or sys.is_finalizing() or qfe is None:
            return getattr(self, "model", None)
        _log = getattr(_cp, "_log", None)
        do_free_mem_soft_offload = (
            not unpatch_all
            and qfe.in_free_memory()
            and not qfe.in_unload_all_models()
        )
        eng = self._engine() if (unpatch_all or do_free_mem_soft_offload) else None
        if do_free_mem_soft_offload and qfe.is_handle_protected_in_free_memory(
            self, getattr(self, "model", None), eng
        ):
            do_free_mem_soft_offload = False
        if unpatch_all or do_free_mem_soft_offload:
            closed = True
            if eng is not None and callable(getattr(eng, "end_session_if_open", None)):
                try:
                    was_open, closed = eng.end_session_if_open()
                    _model_ref = getattr(self, "model", None)
                    if was_open and closed and _model_ref is not None and hasattr(_model_ref, "_qf_needs_begin"):
                        _model_ref._qf_needs_begin = True
                except Exception as exc:  # noqa: BLE001
                    closed = False
                    if _log is not None:
                        _log.warning("[qf_native] session close during detach returned error: %s", exc)
            retired = False
            freed_native = 0
            if unpatch_all and eng is not None and qfe.in_unload_all_models() and closed:
                ref_pending_fn = getattr(eng, "reference_audio_pending", None)
                ref_pending = False
                if callable(ref_pending_fn):
                    try:
                        ref_pending = bool(ref_pending_fn())
                    except Exception:  # noqa: BLE001
                        ref_pending = True
                if ref_pending:
                    sync_fn = getattr(eng, "unload_sync", None)
                    if callable(sync_fn):
                        try:
                            if int(sync_fn()) == qfe.QF_OK:
                                ref_pending = False
                        except Exception as sync_exc:  # noqa: BLE001
                            if _log is not None:
                                _log.warning("[qf_native] ref-audio unload_sync during detach failed: %s", sync_exc)
                retire_fn = getattr(eng, "retire_for_full_unload", None)
                if not ref_pending and callable(retire_fn):
                    try:
                        retired = bool(retire_fn())
                    except Exception as exc:  # noqa: BLE001
                        if _log is not None:
                            _log.warning("[qf_native] full-unload retire during detach fell back to unload_vram: %s", exc)
                        retired = False
            if not retired and eng is not None and callable(getattr(eng, "unload_vram", None)):
                try:
                    freed_native, retired = qfe.offload_handle_vram_with_oom_fallback(
                        eng, qfe.QF_UINT64_MAX, allow_retire=True, raise_non_oom=True,
                    )
                except Exception as exc:  # noqa: BLE001 - OOM handler / POST /free has no failure channel
                    if _log is not None:
                        _log.warning("[qf_native] full VRAM unload during detach returned error: %s", exc)
            if freed_native > 0 or retired:
                qfe.note_free_memory_native_freed(max(1, freed_native))
            _model_ref = getattr(self, "model", None)
            if _model_ref is not None:
                _model_ref._qf_pending_warm_bytes = 0
                _model_ref._qf_evicted_since_last_session = not retired
                rel = getattr(_model_ref, "_release_scratch_buffers", None)
                if callable(rel):
                    rel()
                clr = getattr(_model_ref, "_clear_schedule_cache", None)
                if callable(clr):
                    clr()
                reset_fn = getattr(_model_ref, "_reset_run_cond_state", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except Exception:  # noqa: BLE001
                        pass
        if sys is None or sys.is_finalizing() or not hasattr(self, "model"):
            return getattr(self, "model", None)
        return super().detach(unpatch_all=unpatch_all)
