"""L4 plugin host lifecycle, pipeline/estimate/sysfs caches, OS prefetch, and H3 latent upscale node."""
from .. import _facade as _qf_fac_n
"""qf_native -- ComfyUI plugin for QuantFunc PC Engine (LTX-2.5, MiniMax-H3, Krea-2, Qwen-Image-2.1)."""
import atexit
import contextlib
from contextvars import ContextVar
import inspect
import json
import math
import os
import stat
import sys
import threading
import weakref

try:
    from ..runtime_policy import _engine_facade as qfe
    _log = qfe.logger(__name__)
except Exception as _qfe_exc:  # noqa: BLE001
    import logging
    qfe, _log = None, logging.getLogger(__name__)
    _log.warning("[qf_native] disabled - qf_engine failed to import: %s", ascii(_qfe_exc))

try:
    qf_api_key = _qf_fac_n.import_root_module('qf_api_key', __name__)
except Exception as _qak_exc:  # noqa: BLE001
    qf_api_key = None
    _log.warning("[qf_native] disabled - qf_api_key failed to import: %s", ascii(_qak_exc))

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"

try:
    if qfe is None or qf_api_key is None:
        raise ImportError("qf_engine or qf_api_key did not import")
    import comfy.model_management
    import comfy.supported_models
    from ..model_patchers import _facade_ns as qfmp
    qf_sol = _qf_fac_n.import_root_module('qf_sol', __name__)
    _IMPORT_OK = True
except Exception as _exc:  # noqa: BLE001
    _log.warning("[qf_native] disabled - a required import failed (ComfyUI API drift?): %s", ascii(_exc))
    _IMPORT_OK = False

try:
    import folder_paths as _folder_paths
except Exception as _fp_exc:  # noqa: BLE001
    _folder_paths = None
    _log.warning("[qf_native] folder_paths unavailable: %s", ascii(_fp_exc))

_NO_LORA_HINT = "(no LoRA in models/loras)"
_CONFIGS_DIR = os.path.join(_qf_fac_n.PLUGIN_ROOT, "configs")
_NO_CFG_HINT = "(no official model config shipped)"
_NO_XFM_HINT = "(no .safetensors in models/diffusion_models)"
from ..introspection import lora_preflight as _qf_lora_pre
_MAX_LORA_HEADER_BYTES = _qf_lora_pre._MAX_LORA_HEADER_BYTES


def _model_config_choices(family=None):
    try:
        out = []
        for d in sorted(os.listdir(_CONFIGS_DIR)):
            mp = os.path.join(_CONFIGS_DIR, d, "qf_native.json")
            if not os.path.isfile(mp):
                continue
            if family is not None:
                try:
                    with open(mp, "r", encoding="utf-8") as fh:
                        if str(json.load(fh).get("family")) != family:
                            continue
                except Exception:  # noqa: BLE001
                    continue
            out.append(d)
        return out or [_NO_CFG_HINT]
    except Exception:  # noqa: BLE001
        return [_NO_CFG_HINT]


def _shipped_presets(family):
    return [c for c in _model_config_choices(family=family) if c != _NO_CFG_HINT]


def _family_preset(family):
    presets = _shipped_presets(family)
    if len(presets) == 1:
        return presets[0]
    if not presets:
        _raise_if_a_manifest_is_unreadable(family)
        raise RuntimeError(f"qf_native: this plugin ships no model config for {family} (configs/ has no preset for it).")
    raise RuntimeError(f"qf_native: this plugin ships {len(presets)} model configs for {family} ({', '.join(presets)}) "
                       f"and the loader cannot choose between them.")


def _load_model_config(name):
    if name == _NO_CFG_HINT or os.sep in name or "/" in name or "\\" in name or name in ("", ".", ".."):
        raise RuntimeError(f"qf_native: invalid model_config {name!r} - pick one of {_model_config_choices()}.")
    bundle = os.path.join(_CONFIGS_DIR, name)
    mf = os.path.join(bundle, "qf_native.json")
    if not os.path.isfile(mf):
        raise RuntimeError(f"qf_native: model_config {name!r} has no qf_native.json manifest "
                           f"(shipped presets: {_model_config_choices()}).")
    try:
        with open(mf, encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"qf_native: model_config {name!r} manifest unreadable ({mf}): {exc}. "
                           f"It ships with the plugin: reinstall or update the QuantFunc plugin.") from exc
    if not isinstance(manifest, dict) or not manifest.get("family"):
        raise RuntimeError(f"qf_native: model_config {name!r} manifest ({mf}) must declare a family. "
                           f"It ships with the plugin: reinstall or update the QuantFunc plugin.")
    return bundle, manifest


def _raise_if_a_manifest_is_unreadable(family):
    broken = []
    for name in _shipped_presets(None):
        try:
            _load_model_config(name)
        except RuntimeError as exc:
            broken.append(str(exc))
    if broken:
        raise RuntimeError(f"qf_native: no readable model config for {family}: " + " | ".join(broken))


def _transformer_choices():
    if _folder_paths is None:
        return [_NO_XFM_HINT]
    try:
        files = [f for f in _folder_paths.get_filename_list("diffusion_models")
                 if f.lower().endswith(".safetensors")]
    except Exception:  # noqa: BLE001
        files = []
    try:
        roots = [r for r in _folder_paths.get_folder_paths("diffusion_models") if os.path.isdir(r)]
    except Exception:  # noqa: BLE001
        roots = []

    def _inside_package(rel):
        parts = rel.replace("\\", "/").split("/")[:-1]
        for root in roots:
            cur = root
            for seg in parts:
                cur = os.path.join(cur, seg)
                if os.path.isfile(os.path.join(cur, "model_index.json")):
                    return True
        return False

    files = [f for f in files if "/" not in f.replace("\\", "/") or not _inside_package(f)]
    return sorted(files) or [_NO_XFM_HINT]


def _resolve_transformer(name):
    if _folder_paths is None or name in ("", _NO_XFM_HINT):
        raise RuntimeError("qf_native: no transformer weight selected - put the .safetensors "
                           "under ComfyUI/models/diffusion_models/ and pick it in transformer.")
    return _folder_paths.get_full_path_or_raise("diffusion_models", name)


def _lora_choices():
    if _folder_paths is None:
        return [_NO_LORA_HINT]
    try:
        return list(_folder_paths.get_filename_list("loras")) or [_NO_LORA_HINT]
    except Exception:  # noqa: BLE001
        return [_NO_LORA_HINT]


def _resolve_lora(name):
    if _folder_paths is None or name == _NO_LORA_HINT:
        raise RuntimeError("qf_native: no LoRA available - put .safetensors files in models/loras/")
    return _folder_paths.get_full_path_or_raise("loras", name)


def _resolve_keyfile():
    override = qfe._resolve_keyfile_override_env()
    if override:
        return override
    pkg = _qf_fac_n.PLUGIN_ROOT
    return os.path.join(pkg, "bin", qfe._BIN_SUBDIR, qfe._KEYFILE_BASENAME)


def _read_auth(ui_key=None):
    env_url = os.environ.get("QF_SERVER_URL", "").strip()
    surl = env_url or "https://service.quantfunc.com"
    raw_keyfile = _resolve_keyfile()
    keyfile = qf_api_key.config_to_read(raw_keyfile)

    def _pick_server_url(cfg_doc, default_doc):
        if env_url:
            return env_url
        if isinstance(cfg_doc, dict) and isinstance(cfg_doc.get("server_url"), str) and cfg_doc["server_url"].strip():
            return cfg_doc["server_url"].strip()
        if isinstance(default_doc, dict) and isinstance(default_doc.get("server_url"), str) and default_doc["server_url"].strip():
            return default_doc["server_url"].strip()
        return "https://service.quantfunc.com"

    def _read_url_docs_best_effort():
        if env_url:
            return None, None
        c, dc = None, None
        if keyfile and os.path.exists(keyfile):
            try:
                with open(keyfile, encoding="utf-8") as fh:
                    c = json.load(fh)
            except (OSError, ValueError):
                pass
        if keyfile == raw_keyfile:
            try:
                dc = qf_api_key.load_defaults(raw_keyfile)
            except (OSError, ValueError):
                pass
        return c, dc

    if ui_key:
        c, dc = _read_url_docs_best_effort()
        return ui_key, _pick_server_url(c, dc)

    eff_fn = getattr(qf_api_key, "effective_api_key", None) if qf_api_key is not None else None
    mem_key = eff_fn() if callable(eff_fn) else None

    if isinstance(mem_key, str):
        c, dc = _read_url_docs_best_effort()
        return mem_key, _pick_server_url(c, dc)

    key = os.environ.get("QUANTFUNC_API_KEY", "")
    if key:
        c, dc = _read_url_docs_best_effort()
        return key, _pick_server_url(c, dc)
    if keyfile and os.path.exists(keyfile):
        try:
            with open(keyfile, encoding="utf-8") as fh:
                c = json.load(fh)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"qf_native: the keyfile {keyfile} is unreadable: {exc}. Set QUANTFUNC_API_KEY (the file "
                f"is then not read), or restore the file: reinstall or update the QuantFunc plugin.") from exc
        if not isinstance(c, dict):
            raise RuntimeError(
                f"qf_native: the keyfile {keyfile} must hold a JSON object. Set QUANTFUNC_API_KEY (the file "
                f"is then not read), or restore the file: reinstall or update the QuantFunc plugin.")
        raw_key = c.get("api_key", "")
        key = raw_key.strip() if isinstance(raw_key, str) else ""
        dc = qf_api_key.load_defaults(raw_keyfile) if keyfile == raw_keyfile else None
        if not key and isinstance(dc, dict):
            dkey = dc.get("api_key", "")
            key = dkey.strip() if isinstance(dkey, str) else ""
        surl = _pick_server_url(c, dc)
    return key, surl


def _comfy_device_index():
    try:
        dev = comfy.model_management.get_torch_device()
        return int(dev.index) if getattr(dev, "type", "") == "cuda" and dev.index is not None else 0
    except Exception:  # noqa: BLE001
        return 0


# ── Transformer handle cache & host-RAM lifecycle ────────────────────────────

_PIPELINE_CACHE = {}
_ENGINE_IDENTITY_LOCK = threading.RLock()
_CREATE_LOCKS = {}
_PIPELINE_MODELS = {}
_PIPELINE_SIGS = {}
_UNLOAD_ALL_TLS = threading.local()
_HOOK_OWNER = object()


def _create_lock_for(ckey):
    with _ENGINE_IDENTITY_LOCK:
        lock = _CREATE_LOCKS.get(ckey)
        if lock is None:
            lock = threading.Lock()
            _CREATE_LOCKS[ckey] = lock
        return lock


def _unpin_pipeline_consumer(ckey, consumer):
    with _ENGINE_IDENTITY_LOCK:
        refs = [ref for ref in _PIPELINE_MODELS.get(ckey, []) if ref() is not None and ref() is not consumer]
        if refs:
            _PIPELINE_MODELS[ckey] = refs
        else:
            _PIPELINE_MODELS.pop(ckey, None)
            _PIPELINE_SIGS.pop(ckey, None)


def _pin_pipeline_consumer_locked(ckey):
    acquisition = qfmp._current_engine_cache_acquisition()
    if acquisition is None:
        return None
    consumer = acquisition.consumer
    refs = [ref for ref in _PIPELINE_MODELS.get(ckey, []) if ref() is not None]
    if not any(ref() is consumer for ref in refs):
        refs.append(weakref.ref(consumer))
        _PIPELINE_MODELS[ckey] = refs
        acquisition.register_pin(lambda: _unpin_pipeline_consumer(ckey, consumer))
    elif refs:
        _PIPELINE_MODELS[ckey] = refs
    return consumer


def _bind_pipeline_model(ckey, model):
    with _ENGINE_IDENTITY_LOCK:
        for old_key in list(_PIPELINE_MODELS):
            if old_key not in _PIPELINE_CACHE:
                _live_pipeline_models(old_key)
        refs = [r for r in _PIPELINE_MODELS.get(ckey, []) if r() is not None]
        if not any(r() is model for r in refs):
            refs.append(weakref.ref(model))
        _PIPELINE_MODELS[ckey] = refs
        sig = getattr(model, "_qf_loader_sig", None)
        if sig is not None:
            _PIPELINE_SIGS.setdefault(ckey, set()).add(sig)


def _live_pipeline_models(ckey):
    with _ENGINE_IDENTITY_LOCK:
        refs = [r for r in _PIPELINE_MODELS.get(ckey, []) if r() is not None]
        if refs:
            _PIPELINE_MODELS[ckey] = refs
        else:
            _PIPELINE_MODELS.pop(ckey, None)
            _PIPELINE_SIGS.pop(ckey, None)
        return [r() for r in refs]


def _retire_handle(
    ckey,
    eng,
    requester=None,
    *,
    keep_binding=False,
    reason="",
    force_shutdown=False,
    destroy=True,
):
    """Single authorized .destroy() chokepoint: refuses while any live foreign consumer is bound.

    When ``destroy=False``, atomically revokes cache visibility under ``_ENGINE_IDENTITY_LOCK``
    without calling ``eng.destroy()`` (allowing callers holding outer locks to destroy safely
    outside lock scope).
    """
    if eng is None:
        return False
    with _ENGINE_IDENTITY_LOCK:
        if ckey is None:
            if not force_shutdown:
                return False
        else:
            if _PIPELINE_CACHE.get(ckey) is not eng:
                return False
            if not force_shutdown:
                req_qf = getattr(requester, "_qf", requester)
                foreign = [c for c in _live_pipeline_models(ckey)
                           if requester is None or getattr(c, "_qf", c) is not req_qf]
                if foreign:
                    qfe.info(f"[qf_native] retire refused ({reason or 'unspecified'}): {len(foreign)} live "
                             "foreign consumer(s) still bound to this cache entry", flush=True)
                    return False
            _PIPELINE_CACHE.pop(ckey, None)
            if not keep_binding:
                _PIPELINE_MODELS.pop(ckey, None)
                _PIPELINE_SIGS.pop(ckey, None)
    if not destroy:
        return True
    try:
        shutdown_fn = getattr(eng, "_destroy_for_shutdown", None) if force_shutdown else None
        if callable(shutdown_fn):
            shutdown_fn()
        else:
            eng.destroy()
    except Exception:  # noqa: BLE001
        pass
    return True


def _sweep_dead_pipelines(keep_key=None, *, ignore_pending_sigs=False):
    freed = 0
    for k in _dead_keys(ignore_pending_sigs=ignore_pending_sigs):
        if k == keep_key:
            continue
        with _ENGINE_IDENTITY_LOCK:
            eng = _PIPELINE_CACHE.get(k)
        if eng is None:
            continue
        before = qfe.safe_resident_vram_bytes(eng, non_blocking=True)
        if _retire_handle(k, eng, None, reason="host-RAM sweep"):
            freed += max(0, before)
            qfe.info("[qf_native] host-RAM sweep: destroyed cached transformer whose model was GC'd", flush=True)
    return freed


def _shutdown_all_pipelines():
    """Drain cached and pending native handles at interpreter exit before CUDA/C++ teardown."""
    for _ in range(8):
        with _ENGINE_IDENTITY_LOCK:
            entries = list(_PIPELINE_CACHE.items())
            if not entries:
                _PIPELINE_MODELS.clear()
                _PIPELINE_SIGS.clear()
                break
        snapshot_ids = [(k, id(v)) for k, v in entries]
        retired_any = False
        for ckey, eng in entries:
            try:
                if _retire_handle(ckey, eng, None, reason="process exit", force_shutdown=True):
                    retired_any = True
            except Exception:  # noqa: BLE001
                pass
        if not retired_any:
            with _ENGINE_IDENTITY_LOCK:
                if [(k, id(v)) for k, v in _PIPELINE_CACHE.items()] == snapshot_ids:
                    _PIPELINE_CACHE.clear()
                    _PIPELINE_MODELS.clear()
                    _PIPELINE_SIGS.clear()
                    break
    else:
        with _ENGINE_IDENTITY_LOCK:
            _PIPELINE_CACHE.clear()
            _PIPELINE_MODELS.clear()
            _PIPELINE_SIGS.clear()
    if qfe is not None:
        snap_fn = qfe._snapshot_pending_reference_audio_owners
        try:
            pending = snap_fn()
        except Exception:  # noqa: BLE001
            pending = ()
        for eng in pending:
            try:
                _retire_handle(None, eng, None, reason="process exit pending audio", force_shutdown=True)
            except Exception:  # noqa: BLE001
                pass


atexit.register(_shutdown_all_pipelines)


def _coerce_bool_switch(value, default, name, *, allow_none=False, warn=True):
    """Safely coerce corrupted non-boolean trailing switches from qf_layout: 2 workflows."""
    if value is None:
        return None if allow_none else default
    if isinstance(value, bool):
        return value
    if warn:
        _log.warning("[qf_native] migrated non-boolean %s=%r -> %s (legacy qf_layout: 2 workflow)",
                     name, value, default)
    return default


def _loader_sig(family, transformer, model_config, pinned_memory):
    return family, transformer, model_config, pinned_memory


def _pending_loader_sigs():
    queue = getattr(getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None),
                    "prompt_queue", None)
    if queue is None:
        return set()
    sigs = set()
    try:
        with queue.mutex:
            running = list(queue.currently_running.values())
        for item in running:
            prompt, todo, seen = item[2], [str(o) for o in item[4]], set()
            while todo:
                nid = todo.pop()
                node = prompt.get(nid)
                if nid in seen or not isinstance(node, dict):
                    continue
                seen.add(nid)
                ins = node.get("inputs") or {}
                todo += [str(v[0]) for v in ins.values() if isinstance(v, list) and v]
                cls = NODE_CLASS_MAPPINGS.get(node.get("class_type"))
                family = getattr(cls, "QF_FAMILY", None)
                if family is None or any(isinstance(ins.get(k), list)
                                         for k in ("transformer", "model_config", "pinned_memory")):
                    continue
                defaults = inspect.signature(cls.load).parameters
                pinned_default = defaults["pinned_memory"].default
                pinned = _coerce_bool_switch(
                    ins.get("pinned_memory", pinned_default), pinned_default, "pinned_memory", warn=False)
                sigs.add(_loader_sig(family, ins.get("transformer"),
                                     ins.get("model_config", defaults["model_config"].default),
                                     pinned))
    except Exception as exc:  # noqa: BLE001
        _log.warning("[qf_native] running prompt unreadable from ComfyUI queue (%s)", ascii(exc))
        return set()
    return sigs


def _dead_keys(ignore_pending_sigs=False):
    with _ENGINE_IDENTITY_LOCK:
        dead = [k for k in _PIPELINE_CACHE
                if _PIPELINE_MODELS.get(k) and all(r() is None for r in _PIPELINE_MODELS[k])]
    if not dead or ignore_pending_sigs:
        return dead
    pending = _pending_loader_sigs()
    with _ENGINE_IDENTITY_LOCK:
        return [k for k in dead if not (_PIPELINE_SIGS.get(k, set()) & pending)]


def _dead_pipelines():
    dead = _dead_keys()
    with _ENGINE_IDENTITY_LOCK:
        total = 0
        for k in dead:
            h = _PIPELINE_CACHE.get(k)
            total += max(
                int(getattr(h, "host_weight_bytes", 0) or 0),
                int(getattr(h, "capacity_bytes", 0) or 0),
            )
        return len(dead), total


_LOAD_MODELS_GPU_NATIVE_PINS = ContextVar("_qf_load_models_gpu_native_pins", default=None)


def _is_quantfunc_patcher_duck(obj):
    return qfe._is_quantfunc_patcher(obj)  # noqa: SLF001


def _norm_device_key(dev, torch_mod):
    if getattr(dev, "type", None) == "cuda":
        idx = getattr(dev, "index", None)
        if idx is None:
            try:
                idx = int(torch_mod.cuda.current_device())
            except Exception:  # noqa: BLE001
                idx = 0
        return ("cuda", int(idx))
    return (str(getattr(dev, "type", dev)), None)


def _h3_vae_mod():
    mod = globals().get("qf_h3_vae")
    if mod is not None:
        return mod
    mod = _qf_fac_n.loaded_submodule("qf_h3_vae", __package__)
    if mod is not None:
        return mod
    return _qf_fac_n.loaded_internal_submodule("vae.h3_image_vae", __package__)


def _dead_vae_stats_safe():
    mod = _h3_vae_mod()
    fn = getattr(mod, "_dead_vae_handles_bytes", None) if mod is not None else None
    return fn() if callable(fn) else (0, 0)


def _sweep_dead_vae_safe(keep_key=None):
    mod = _h3_vae_mod()
    fn = getattr(mod, "_sweep_dead_vae_handles", None) if mod is not None else None
    if callable(fn):
        return max(0, int(fn(keep_key) or 0))
    return 0


def _vram_pressure_vae_sweep_scope_safe():
    mod = _h3_vae_mod()
    fn = getattr(mod, "_vram_pressure_vae_sweep_scope", None) if mod is not None else None
    return fn() if callable(fn) else contextlib.nullcontext()


def _loaded_submodule(name):
    return _qf_fac_n.loaded_submodule(name, __package__)


def _lazy_engine_mod():
    fn = getattr(_qf_fac_n, "loaded_internal_submodule", None)
    return fn("model_patchers.lazy_engine", __package__) if callable(fn) else None


def _clear_upscaler_cache_safe():
    if not _IMPORT_OK:
        return 0
    freed = 0
    up = globals().get("qfh3up")
    if up is not None:
        clear_cpu = getattr(up, "clear_upscaler_cache", None)
        if callable(clear_cpu):
            try:
                clear_cpu()
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] upscaler cache clear skipped: %s", ascii(exc))
        native_pool = getattr(up, "_NATIVE_UPSCALER_POOL", None)
        if native_pool is not None and callable(getattr(native_pool, "clear_and_measure_freed_bytes", None)):
            try:
                freed += max(0, int(native_pool.clear_and_measure_freed_bytes() or 0))
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] native upscaler cache clear skipped: %s", ascii(exc))
        else:
            clear_nat = getattr(up, "clear_native_upscaler_cache", None)
            if callable(clear_nat):
                try:
                    clear_nat()
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] upscaler cache clear skipped: %s", ascii(exc))
    regen = _loaded_submodule("qf_openh3_regenerate") or globals().get("qf_openh3_regenerate")
    if regen is not None:
        regen_pool = getattr(regen, "_UPSCALER_POOL", None)
        if regen_pool is not None and callable(getattr(regen_pool, "clear_and_measure_freed_bytes", None)):
            try:
                freed += max(0, int(regen_pool.clear_and_measure_freed_bytes() or 0))
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] openh3_regenerate upscaler cache clear skipped: %s", ascii(exc))
        else:
            clear_regen = getattr(regen, "clear_upscaler_cache", None)
            if callable(clear_regen):
                try:
                    clear_regen()
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] openh3_regenerate upscaler cache clear skipped: %s", ascii(exc))
    _load_internal = getattr(_qf_fac_n, "loaded_internal_submodule", None)
    kand_sr = _load_internal("vsr.kandinsky_sr", __package__) if callable(_load_internal) else None
    if kand_sr is not None:
        kand_pool = getattr(kand_sr, "_KANDINSKY_UPSCALER_POOL", None)
        if kand_pool is not None and callable(getattr(kand_pool, "clear_and_measure_freed_bytes", None)):
            try:
                freed += max(0, int(kand_pool.clear_and_measure_freed_bytes() or 0))
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] kandinsky_sr upscaler cache clear skipped: %s", ascii(exc))
        else:
            clear_kand = getattr(kand_sr, "clear_upscaler_cache", None)
            if callable(clear_kand):
                try:
                    clear_kand()
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] kandinsky_sr upscaler cache clear skipped: %s", ascii(exc))
    return freed


def _clear_detector_cache_safe():
    try:
        fd = (globals().get("qf_face_detect") if _IMPORT_OK else None) or _loaded_submodule("qf_face_detect")
        if fd is not None and callable(getattr(fd, "clear_detector_cache", None)):
            fd.clear_detector_cache()
    except Exception as exc:  # noqa: BLE001
        _log.warning("[qf_native] detector cache clear skipped: %s", ascii(exc))


def _clip_node_mod():
    return _qf_fac_n.loaded_internal_submodule("clip.node", __package__)


def _install_host_ram_release():
    import torch
    import comfy.memory_management as cmm
    if getattr(cmm.extra_ram_release, "_qf_hook_owner", None) is _HOOK_OWNER:
        return
    orig = getattr(cmm.extra_ram_release, "_qf_orig", cmm.extra_ram_release)
    cpu = torch.device("cpu")

    def extra_ram_release(target, *args, **kwargs):
        freed = orig(target, *args, **kwargs)
        try:
            dit_count, dit_held = _dead_pipelines()
            vae_count, vae_held = _dead_vae_stats_safe()
            clip_count, clip_held = 0, 0
            clip_mod = _clip_node_mod()
            stats_fn = getattr(clip_mod, "_clip_cache_ram_stats", None) if clip_mod is not None else None
            if callable(stats_fn):
                try:
                    clip_count, clip_held = stats_fn()
                except Exception:  # noqa: BLE001
                    clip_count, clip_held = 0, 0
            count = dit_count + vae_count + clip_count
            held = dit_held + vae_held + clip_held
            if count:
                available = comfy.model_management.get_free_memory(cpu)
                if available < target:
                    qfe.info(
                        f"[qf_native] host RAM: {int(available) >> 20} MB available, under ComfyUI's "
                        f"{int(target) >> 20} MB headroom ({held >> 20} MB in {count} dropped model(s)): releasing",
                        flush=True)
                    if dit_count:
                        try:
                            _sweep_dead_pipelines(None)
                        except Exception as exc:  # noqa: BLE001
                            _log.warning("[qf_native] host-RAM pipeline sweep skipped: %s", ascii(exc))
                    if vae_count:
                        sweep_vae = True
                        if dit_count:
                            try:
                                sweep_vae = comfy.model_management.get_free_memory(cpu) < target
                            except Exception:  # noqa: BLE001
                                sweep_vae = True
                        if sweep_vae:
                            try:
                                _sweep_dead_vae_safe(None)
                            except Exception as exc:  # noqa: BLE001
                                _log.warning("[qf_native] host-RAM VAE sweep skipped: %s", ascii(exc))
                    if clip_count:
                        try:
                            avail_after = comfy.model_management.get_free_memory(cpu)
                        except Exception:  # noqa: BLE001
                            avail_after = available
                        if callable(stats_fn):
                            try:
                                clip_count, clip_held = stats_fn()
                            except Exception:  # noqa: BLE001
                                pass
                        if clip_count and avail_after < target:
                            try:
                                active_stage = qfe._snapshot_active_stage_patchers()  # noqa: SLF001
                                active_ids, active_idents = qfe._expand_protected_identities(active_stage)  # noqa: SLF001
                                ctx = qfe._qf_cache_reg.UnloadContext(
                                    mode="release_all",
                                    device_id=None,
                                    active_ids=frozenset(active_ids),
                                    active_idents=frozenset(active_idents),
                                    mm=comfy.model_management,
                                    preserve_small_cpu_caches=True,
                                )
                                qfe._qf_cache_reg.CACHE_REGISTRY.release_pool("qf_fast_clip.clip_caches", ctx)
                            except Exception as exc:  # noqa: BLE001
                                _log.warning("[qf_native] host-RAM FastCLIP cache sweep skipped: %s", ascii(exc))
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] host-RAM release skipped: %s", ascii(exc))
        return freed

    extra_ram_release._qf_host_ram_release = True
    extra_ram_release._qf_hook_owner = _HOOK_OWNER
    extra_ram_release._qf_orig = orig
    cmm.extra_ram_release = extra_ram_release


def _active_cuda_device_indices():
    """Return sorted active CUDA device indices across all live QuantFunc native components."""
    devs = set()
    with _ENGINE_IDENTITY_LOCK:
        for ckey, eng in list(_PIPELINE_CACHE.items()):
            if eng is None or getattr(eng, "xfm", None) is None:
                continue
            did = getattr(eng, "device_id", None)
            if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
                devs.add(did)
            if isinstance(ckey, tuple) and len(ckey) >= 3 and isinstance(ckey[2], int) and ckey[2] >= 0:
                devs.add(int(ckey[2]))
    patchers_lock = getattr(qfmp, "_LIVE_PATCHERS_LOCK", None)
    patchers = getattr(qfmp, "_LIVE_PATCHERS", None)
    if patchers_lock is not None and patchers is not None:
        with patchers_lock:
            for p in list(patchers):
                m = getattr(p, "model", None)
                par_fn = getattr(m, "_parallel_devices", None) if m is not None else None
                if callable(par_fn):
                    for d in par_fn():
                        devs.add(int(d))
                ld = getattr(p, "load_device", None)
                if getattr(ld, "type", None) == "cuda" and getattr(ld, "index", None) is not None:
                    devs.add(int(ld.index))
    for fn_name in ("live_xfm_handles", "live_vae_handles"):
        snap_fn = getattr(qfe, fn_name, None) if qfe is not None else None
        if callable(snap_fn):
            for h in snap_fn():
                did = getattr(h, "device_id", None)
                if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
                    devs.add(did)
    fc_mod = _loaded_submodule("qf_fast_clip")
    clip_snap = getattr(fc_mod, "live_clip_holders", None) if fc_mod is not None else None
    if callable(clip_snap):
        for hld in clip_snap():
            did = getattr(hld, "device_id", None)
            if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
                devs.add(did)
    _load_internal = getattr(_qf_fac_n, "loaded_internal_submodule", None)
    for up_mod in (
        _loaded_submodule("qf_h3_latent_upscaler"),
        _loaded_submodule("qf_openh3_regenerate"),
        _load_internal("vsr.kandinsky_sr", __package__) if callable(_load_internal) else None,
    ):
        idx_fn = getattr(up_mod, "active_upscaler_cuda_device_indices", None) if up_mod is not None else None
        if callable(idx_fn):
            try:
                for did in idx_fn():
                    if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
                        devs.add(did)
            except Exception:  # noqa: BLE001
                pass
    return sorted(devs)


_MISSING_ATTR = object()


def _drop_stale_loaded_models(mm, label):
    """Drop LoadedModel entries whose real_model attribute exists and is non-callable."""
    loaded = getattr(mm, "current_loaded_models", None)
    if not isinstance(loaded, list) or not loaded:
        return 0
    dropped = 0
    for idx in range(len(loaded) - 1, -1, -1):
        cur = loaded[idx]
        try:
            real_ref = getattr(cur, "real_model", _MISSING_ATTR)
        except Exception:  # noqa: BLE001
            continue
        if real_ref is not _MISSING_ATTR and not callable(real_ref):
            loaded.pop(idx)
            dropped += 1
    if dropped:
        _log.warning(
            "[qf_native] %s dropped %d zombie LoadedModel entr%s with non-callable real_model",
            label,
            dropped,
            "y" if dropped == 1 else "ies",
        )
    return dropped


def _install_vram_lifecycle_hooks():
    import comfy.model_management as mm
    import torch

    def _cuda_empty_cache_all_active(primary_dev=None, *, include_dev=None):
        if not torch.cuda.is_available():
            return
        seen = set()
        if getattr(primary_dev, "type", None) == "cuda" and getattr(primary_dev, "index", None) is not None:
            seen.add(int(primary_dev.index))
        targets = set(_active_cuda_device_indices())
        if include_dev is not None and getattr(include_dev, "type", None) == "cuda":
            inc_idx = getattr(include_dev, "index", None)
            if inc_idx is None:
                try:
                    inc_idx = int(torch.cuda.current_device())
                except Exception:  # noqa: BLE001
                    inc_idx = 0
            targets.add(int(inc_idx))
        for d in sorted(targets):
            if d in seen:
                continue
            seen.add(d)
            try:
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    if getattr(mm.free_memory, "_qf_hook_owner", None) is not _HOOK_OWNER:
        orig_free_memory = getattr(mm.free_memory, "_qf_orig", mm.free_memory)
        _pins_pos_idx = None
        try:
            for _idx, (_pname, _param) in enumerate(inspect.signature(orig_free_memory).parameters.items()):
                if _pname == "pins_required" and _param.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    _pins_pos_idx = _idx
                    break
        except (TypeError, ValueError):
            _pins_pos_idx = None

        def free_memory(memory_required, device, *args, **kwargs):
            if qfe.in_unload_all_models():
                _drop_stale_loaded_models(mm, "free_memory")
                return orig_free_memory(memory_required, device, *args, **kwargs)
            pins_map = _LOAD_MODELS_GPU_NATIVE_PINS.get()
            if pins_map:
                dev_entries = pins_map.get(_norm_device_key(device, torch))
                deduct = int(sum(dev_entries.values())) if dev_entries else 0
                if deduct > 0:
                    if "pins_required" in kwargs:
                        cur_p = kwargs["pins_required"]
                        if isinstance(cur_p, (int, float)) and not isinstance(cur_p, bool) and cur_p > 0:
                            kwargs = dict(kwargs)
                            kwargs["pins_required"] = max(0, int(cur_p) - deduct)
                    elif _pins_pos_idx is not None:
                        arg_i = _pins_pos_idx - 2
                        if 0 <= arg_i < len(args):
                            cur_p = args[arg_i]
                            if isinstance(cur_p, (int, float)) and not isinstance(cur_p, bool) and cur_p > 0:
                                args_l = list(args)
                                args_l[arg_i] = max(0, int(cur_p) - deduct)
                                args = tuple(args_l)
            keep_loaded = kwargs["keep_loaded"] if "keep_loaded" in kwargs else (args[0] if args else ())
            _UNLOAD_ALL_TLS.post_unload_all_sweep_pending = False
            fm_tokens = qfe._enter_free_memory(keep_loaded=keep_loaded)
            try:
                _drop_stale_loaded_models(mm, "free_memory")
                _le_mod = _lazy_engine_mod()
                bg_barrier_fn = getattr(_le_mod, "bg_preload_unload_barrier", None) if _le_mod is not None else None
                cancel_bg_all = getattr(_le_mod, "cancel_all_bg_preloads", None) if _le_mod is not None else None
                under_pressure = False
                if getattr(device, "type", None) == "cuda":
                    try:
                        res_map = getattr(_le_mod, "_INFLIGHT_PRELOAD_RESERVED_BYTES", None) if _le_mod is not None else None
                        def _bg_reserved_for(dev_obj):
                            if not isinstance(res_map, dict) or not res_map:
                                return 0
                            idx = getattr(dev_obj, "index", None)
                            if idx is None:
                                try:
                                    idx = int(torch.cuda.current_device())
                                except Exception:  # noqa: BLE001
                                    idx = 0
                            return max(0, int(res_map.get(int(idx), 0) or 0))
                        avail_dev = mm.get_free_memory(device)
                        bg_res_dev = _bg_reserved_for(device)
                        under_pressure = (avail_dev < memory_required) or (
                            bg_res_dev > 0 and (avail_dev - bg_res_dev) < memory_required
                        )
                        if not under_pressure:
                            for d in _active_cuda_device_indices():
                                cand = torch.device("cuda", d)
                                if cand != device:
                                    avail_c = mm.get_free_memory(cand)
                                    bg_res_c = _bg_reserved_for(cand)
                                    if avail_c < memory_required or (
                                        bg_res_c > 0 and (avail_c - bg_res_c) < memory_required
                                    ):
                                        under_pressure = True
                                        break
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] VRAM-pressure check skipped: %s", ascii(exc))
                bg_all_stopped = True
                barrier_cm = (
                    bg_barrier_fn()
                    if (under_pressure and callable(bg_barrier_fn))
                    else contextlib.nullcontext()
                )
                with barrier_cm:
                    if under_pressure and callable(cancel_bg_all):
                        try:
                            if not bool(cancel_bg_all(wait=True)):
                                bg_all_stopped = False
                                _log.warning("[qf_native] free_memory bg preload cancel timed out; skipping unsafe sweep/flush")
                        except Exception as exc:  # noqa: BLE001
                            bg_all_stopped = False
                            _log.warning("[qf_native] free_memory bg preload cancel skipped: %s", ascii(exc))
                    if under_pressure:
                        if bg_all_stopped:
                            try:
                                _sweep_dead_pipelines(None, ignore_pending_sigs=False)
                            except Exception as exc:  # noqa: BLE001
                                _log.warning("[qf_native] VRAM-pressure pipeline sweep skipped: %s", ascii(exc))
                        try:
                            with _vram_pressure_vae_sweep_scope_safe():
                                _sweep_dead_vae_safe(None)
                        except Exception as exc:  # noqa: BLE001
                            _log.warning("[qf_native] VRAM-pressure VAE sweep skipped: %s", ascii(exc))
                    res = orig_free_memory(memory_required, device, *args, **kwargs)
                    if getattr(device, "type", None) == "cuda":
                        try:
                            still_short = mm.get_free_memory(device) < memory_required
                        except Exception:  # noqa: BLE001
                            still_short = False
                        if still_short:
                            extra_cm = (
                                bg_barrier_fn()
                                if (not under_pressure and callable(bg_barrier_fn))
                                else contextlib.nullcontext()
                            )
                            with extra_cm:
                                if not under_pressure and callable(cancel_bg_all):
                                    try:
                                        if not bool(cancel_bg_all(wait=True)):
                                            bg_all_stopped = False
                                            _log.warning("[qf_native] free_memory post-check bg preload cancel timed out")
                                    except Exception as exc:  # noqa: BLE001
                                        bg_all_stopped = False
                                        _log.warning("[qf_native] free_memory post-check bg preload cancel skipped: %s", ascii(exc))
                                unload_mod = _loaded_submodule("qf_unload")
                                if unload_mod is None:
                                    try:
                                        from . import unload_node as unload_mod  # noqa: PLC0415
                                    except Exception:  # noqa: BLE001
                                        unload_mod = None
                                rec_fn = (
                                    getattr(unload_mod, "reclaim_untracked_native_vram", None)
                                    if unload_mod is not None
                                    else None
                                )
                                if callable(rec_fn):
                                    try:
                                        rec_fn(device, memory_required, keep_loaded=keep_loaded)
                                    except Exception as exc:  # noqa: BLE001
                                        _log.warning("[qf_native] untracked native VRAM reclaim skipped: %s", ascii(exc))
                        if fm_tokens[3][0] > 0 and bg_all_stopped:
                            _cuda_empty_cache_all_active(primary_dev=None, include_dev=device)
                return res
            finally:
                qfe._exit_free_memory(fm_tokens)

        free_memory._qf_vram_lifecycle_hook = True
        free_memory._qf_hook_owner = _HOOK_OWNER
        free_memory._qf_orig = orig_free_memory
        mm.free_memory = free_memory

    if callable(getattr(mm, "load_models_gpu", None)) and getattr(mm.load_models_gpu, "_qf_hook_owner", None) is not _HOOK_OWNER:
        orig_load_models_gpu = getattr(mm.load_models_gpu, "_qf_orig", mm.load_models_gpu)

        def load_models_gpu(models, *args, **kwargs):
            models_list = list(models) if models is not None else []
            all_dedup = []
            seen_ids = set()

            def _collect(obj):
                if obj is None or id(obj) in seen_ids:
                    return
                seen_ids.add(id(obj))
                all_dedup.append(obj)
                mp_fn = getattr(obj, "model_patches_models", None)
                if callable(mp_fn):
                    try:
                        sub_models = mp_fn() or ()
                    except Exception:  # noqa: BLE001
                        sub_models = ()
                    for sm in sub_models:
                        _collect(sm)

            for m in models_list:
                _collect(m)

            pins_map = {}
            for m in all_dedup:
                if not _is_quantfunc_patcher_duck(m):
                    continue
                is_dyn_fn = getattr(m, "is_dynamic", None)
                try:
                    if callable(is_dyn_fn) and bool(is_dyn_fn()):
                        continue
                except Exception:  # noqa: BLE001
                    pass
                try:
                    m_sz = max(0, int(m.model_size() or 0))
                except Exception:  # noqa: BLE001
                    m_sz = 0
                if hasattr(m, "_qf_clip_holder"):
                    native_b = m_sz
                elif callable(getattr(m, "_torch_model_size", None)):
                    try:
                        t_sz = max(0, int(m._torch_model_size() or 0))
                    except Exception:  # noqa: BLE001
                        t_sz = 0
                    native_b = max(0, m_sz - t_sz)
                else:
                    native_b = m_sz
                if native_b > 0:
                    dev_k = _norm_device_key(getattr(m, "load_device", None), torch)
                    pins_map.setdefault(dev_k, {})[id(m)] = native_b

            prev_pins = _LOAD_MODELS_GPU_NATIVE_PINS.get()
            if prev_pins:
                merged = {dk: dict(entries) for dk, entries in prev_pins.items()}
                for dk, entries in pins_map.items():
                    merged.setdefault(dk, {}).update(entries)
                pins_map = merged
            pins_tok = _LOAD_MODELS_GPU_NATIVE_PINS.set(pins_map if pins_map else None)
            try:
                with qfe.active_stage_patchers(*all_dedup):
                    _drop_stale_loaded_models(mm, "load_models_gpu")
                    return orig_load_models_gpu(models_list, *args, **kwargs)
            finally:
                _LOAD_MODELS_GPU_NATIVE_PINS.reset(pins_tok)

        load_models_gpu._qf_vram_lifecycle_hook = True
        load_models_gpu._qf_hook_owner = _HOOK_OWNER
        load_models_gpu._qf_orig = orig_load_models_gpu
        mm.load_models_gpu = load_models_gpu

    if getattr(mm.unload_all_models, "_qf_hook_owner", None) is not _HOOK_OWNER:
        orig_unload_all_models = getattr(mm.unload_all_models, "_qf_orig", mm.unload_all_models)

        def unload_all_models(*args, **kwargs):
            token = qfe._enter_unload_all_models()
            barrier_ctx = None
            try:
                _le_mod = _lazy_engine_mod()
                bg_barrier = getattr(_le_mod, "bg_preload_unload_barrier", None) if _le_mod is not None else None
                if callable(bg_barrier):
                    barrier_ctx = bg_barrier()
                    barrier_ctx.__enter__()
                bg_all_stopped = True
                cancel_bg_all = getattr(_le_mod, "cancel_all_bg_preloads", None) if _le_mod is not None else None
                if callable(cancel_bg_all):
                    try:
                        try:
                            bg_stopped = bool(cancel_bg_all(wait=True, include_torch_warmup=False))
                        except TypeError:
                            bg_stopped = bool(cancel_bg_all(wait=True))
                        if not bg_stopped:
                            bg_all_stopped = False
                            _log.warning(
                                "[qf_native] pre-unload bg preload cancel timed out; skipping unsafe handle teardown/empty_cache"
                            )
                    except Exception as exc:  # noqa: BLE001
                        bg_all_stopped = False
                        _log.warning("[qf_native] pre-unload bg preload cancel skipped: %s", ascii(exc))
                wu_all_stopped = True
                cancel_wu = getattr(qfe, "cancel_torch_cuda_warmup", None)
                if callable(cancel_wu):
                    try:
                        if not bool(cancel_wu(wait=True)):
                            wu_all_stopped = False
                            _log.warning(
                                "[qf_native] pre-unload torch warmup cancel timed out; skipping empty_cache"
                            )
                    except Exception as exc:  # noqa: BLE001
                        wu_all_stopped = False
                        _log.warning("[qf_native] pre-unload torch warmup cancel skipped: %s", ascii(exc))
                hard_freed = 0
                if bg_all_stopped:
                    try:
                        hard_freed += max(0, int(_sweep_dead_pipelines(None, ignore_pending_sigs=True) or 0))
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] pre-unload pipeline sweep skipped: %s", ascii(exc))
                try:
                    hard_freed += max(0, int(_sweep_dead_vae_safe(None) or 0))
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] pre-unload VAE sweep skipped: %s", ascii(exc))
                hard_freed += max(0, int(_clear_upscaler_cache_safe() or 0))
                _clear_detector_cache_safe()

                def _cleanup_models_safe(label):
                    _drop_stale_loaded_models(mm, label)
                    cleanup_fn = getattr(mm, "cleanup_models", None)
                    if callable(cleanup_fn):
                        try:
                            cleanup_fn()
                        except Exception as c_exc:  # noqa: BLE001
                            _log.warning("[qf_native] %s cleanup_models skipped: %s", label, ascii(c_exc))

                _cleanup_models_safe("pre-unload")
                unload_mod = _loaded_submodule("qf_unload")
                if unload_mod is None:
                    try:
                        from . import unload_node as unload_mod  # noqa: PLC0415
                    except Exception:  # noqa: BLE001
                        unload_mod = None
                in_hard_release = bool(
                    unload_mod is not None
                    and callable(getattr(unload_mod, "in_hard_release_all_scope", None))
                    and unload_mod.in_hard_release_all_scope()
                )
                pre_stage = qfe._snapshot_active_stage_patchers()  # noqa: SLF001
                pre_ids, pre_idents = qfe._expand_protected_identities(pre_stage)  # noqa: SLF001
                pre_loaded = (
                    unload_mod._snapshot_loaded_models_vram(mm, pre_ids, pre_idents)  # noqa: SLF001
                    if (in_hard_release and unload_mod is not None and callable(getattr(unload_mod, "_snapshot_loaded_models_vram", None)))
                    else []
                )
                res = None
                max_retries = 2
                for attempt in range(max_retries + 1):
                    try:
                        res = orig_unload_all_models(*args, **kwargs)
                        break
                    except IndexError as exc:
                        if attempt >= max_retries or not getattr(mm, "current_loaded_models", None):
                            raise
                        _log.warning(
                            "[qf_native] unload_all_models hit IndexError during mid-loop cleanup "
                            "(attempt %d/%d); retrying after cleanup_models(): %s",
                            attempt + 1,
                            max_retries + 1,
                            ascii(exc),
                        )
                        _cleanup_models_safe("retry")
                if in_hard_release and unload_mod is not None and callable(getattr(unload_mod, "_measure_unloaded_models_vram", None)):
                    hard_freed += max(0, int(unload_mod._measure_unloaded_models_vram(pre_loaded, mm) or 0))  # noqa: SLF001
                active_stage = qfe._snapshot_active_stage_patchers()  # noqa: SLF001
                active_ids, active_idents = qfe._expand_protected_identities(active_stage)  # noqa: SLF001
                unload_ctx = qfe._qf_cache_reg.UnloadContext(
                    mode="release_all",
                    device_id=None,
                    active_ids=frozenset(active_ids),
                    active_idents=frozenset(active_idents),
                    mm=mm,
                    preserve_small_cpu_caches=(not in_hard_release),
                )
                if bg_all_stopped:
                    try:
                        hard_freed += max(0, int(_sweep_dead_pipelines(None, ignore_pending_sigs=True) or 0))
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] post-detach pipeline sweep skipped: %s", ascii(exc))
                try:
                    hard_freed += max(0, int(_sweep_dead_vae_safe(None) or 0))
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] post-detach VAE sweep skipped: %s", ascii(exc))
                try:
                    hard_freed += max(
                        0,
                        int(qfe._qf_cache_reg.CACHE_REGISTRY.release_pool("qf_fast_clip.clip_caches", unload_ctx) or 0),
                    )
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] post-detach FastCLIP cache release skipped: %s", ascii(exc))
                sweep_fn = (
                    getattr(unload_mod, "sweep_untracked_native_for_unload_all", None)
                    if unload_mod is not None
                    else None
                )
                if bg_all_stopped and callable(sweep_fn):
                    try:
                        if in_hard_release:
                            hard_freed += max(0, int(sweep_fn(preserve_small_cpu_caches=False) or 0))
                        else:
                            clip_mod = _clip_node_mod()
                            scope_fn = (
                                getattr(clip_mod, "soft_unload_all_preserve_scope", None)
                                if clip_mod is not None
                                else None
                            )
                            preserve_ctx = scope_fn() if callable(scope_fn) else contextlib.nullcontext()
                            with preserve_ctx:
                                hard_freed += max(0, int(sweep_fn() or 0))
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] post-detach untracked native sweep skipped: %s", ascii(exc))
                try:
                    try:
                        hard_freed += max(
                            0,
                            int(
                                qfe._qf_cache_reg.CACHE_REGISTRY.offload_all_vram(
                                    unload_ctx,
                                    skip_pools=("qf_engine.torch_warmup",),
                                )
                                or 0
                            ),
                        )
                    except TypeError:
                        hard_freed += max(0, int(qfe._qf_cache_reg.CACHE_REGISTRY.offload_all_vram(unload_ctx) or 0))
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] post-detach offload_all_vram skipped: %s", ascii(exc))
                if in_hard_release and unload_mod is not None and callable(getattr(unload_mod, "_record_hard_release_freed_bytes", None)):
                    unload_mod._record_hard_release_freed_bytes(hard_freed, hook_ran=True)  # noqa: SLF001
                if bg_all_stopped:
                    drain_fn = getattr(qfe, "_drain_deferred_raw_c_destroys", None)
                    if callable(drain_fn):
                        try:
                            drain_fn()
                        except Exception:  # noqa: BLE001
                            pass
                for _cast_fn_name in (
                    "release_comfy_stream_cast_buffers",
                    "release_comfy_aimdo_cast_buffers",
                ):
                    _cast_fn = getattr(qfe, _cast_fn_name, None)
                    if callable(_cast_fn):
                        try:
                            _cast_fn(mm, flush_cache=False)
                        except Exception as exc:  # noqa: BLE001
                            _log.warning(
                                "[qf_native] post-detach %s skipped: %s",
                                _cast_fn_name,
                                ascii(exc),
                            )
                if not wu_all_stopped and callable(cancel_wu):
                    # Non-blocking status refresh (zero double-wait): if warmup finished cleanly
                    # during orig_unload_all_models, recover wu_all_stopped accurately.
                    try:
                        wu_all_stopped = bool(cancel_wu(wait=False, clear_done=False))
                    except Exception:  # noqa: BLE001
                        wu_all_stopped = False
                if bg_all_stopped and wu_all_stopped:
                    _cuda_empty_cache_all_active()
                return res
            finally:
                try:
                    if barrier_ctx is not None:
                        barrier_ctx.__exit__(None, None, None)
                finally:
                    qfe._exit_unload_all_models(token)
                    _UNLOAD_ALL_TLS.post_unload_all_sweep_pending = True

        unload_all_models._qf_vram_lifecycle_hook = True
        unload_all_models._qf_hook_owner = _HOOK_OWNER
        unload_all_models._qf_orig = orig_unload_all_models
        mm.unload_all_models = unload_all_models

    if getattr(mm.soft_empty_cache, "_qf_hook_owner", None) is not _HOOK_OWNER:
        orig_soft_empty_cache = getattr(mm.soft_empty_cache, "_qf_orig", mm.soft_empty_cache)

        def soft_empty_cache(*args, **kwargs):
            if getattr(_UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False):
                _UNLOAD_ALL_TLS.post_unload_all_sweep_pending = False
                try:
                    _sweep_dead_pipelines(None)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] post-unload GC pipeline sweep skipped: %s", ascii(exc))
                try:
                    _sweep_dead_vae_safe(None)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] post-unload GC VAE sweep skipped: %s", ascii(exc))
            drain_fn = getattr(qfe, "_drain_deferred_raw_c_destroys", None)
            if callable(drain_fn):
                try:
                    drain_fn()
                except Exception:  # noqa: BLE001
                    pass
            res = orig_soft_empty_cache(*args, **kwargs)
            _cuda_empty_cache_all_active()
            return res

        soft_empty_cache._qf_vram_lifecycle_hook = True
        soft_empty_cache._qf_hook_owner = _HOOK_OWNER
        soft_empty_cache._qf_orig = orig_soft_empty_cache
        mm.soft_empty_cache = soft_empty_cache


def _canonical_recipe_key(weights_path, create_cfg=None, device_id=0):
    return (weights_path, int(device_id), json.dumps(create_cfg or {}, sort_keys=True))


def _engine_recipe(weights_path, create_cfg=None, device_id=0):
    lib = qfe.load_lib(device_id=device_id)
    ckey = (qfe.loaded_so_path(), weights_path, int(device_id),
            json.dumps(create_cfg or {}, sort_keys=True))
    return lib, ckey, create_cfg


def _prepare_params(weights_path, create_cfg, device_id, api_key=None):
    key, surl = _read_auth(api_key)
    cfg = dict(create_cfg or {})
    if key:
        cfg["api_key"] = key
    if surl:
        cfg["server_url"] = surl
    lic_fn = getattr(qfe, "resolve_license_path", None)
    if callable(lic_fn) and "license_path" not in cfg:
        lic_path = lic_fn()
        if lic_path:
            cfg["license_path"] = lic_path
    lib = getattr(qfe, "_LIB", None)
    if "keep_host_backup" in cfg and cfg["keep_host_backup"] is not None:
        assert_dual_fn = getattr(qfe, "assert_engine_supports_dual_xfm", None)
        if lib is not None and callable(assert_dual_fn):
            assert_dual_fn(lib, "keep_host_backup")
    else:
        env_khb = os.environ.get("QF_KEEP_HOST_BACKUP", "").strip().lower()
        supports_dual_fn = getattr(qfe, "engine_supports_dual_xfm", None)
        if env_khb and lib is not None and callable(supports_dual_fn) and supports_dual_fn(lib):
            cfg["keep_host_backup"] = env_khb
    return qfe.make_create_params(weights_path=weights_path, device_id=int(device_id), config_json=cfg or None)


def _peek_engine(weights_path, create_cfg=None, device_id=0):
    """Non-creating cache lookup for VRAM ledger queries."""
    so = qfe.loaded_so_path()
    if so is None:
        return None
    ckey = (so, weights_path, int(device_id), json.dumps(create_cfg or {}, sort_keys=True))
    with _ENGINE_IDENTITY_LOCK:
        eng = _PIPELINE_CACHE.get(ckey)
        if eng is not None and eng.xfm is not None:
            _pin_pipeline_consumer_locked(ckey)
            return eng, ckey
    return None


def _should_autoload_for_estimate():
    """True only when ComfyUI's target compute device is CUDA (never headless --cpu)."""
    try:
        import comfy.model_management as cmm
        return getattr(cmm.get_torch_device(), "type", None) == "cuda"
    except Exception:  # noqa: BLE001
        return False


_ESTIMATE_CACHE = {}
_ESTIMATE_CACHE_LOCK = threading.Lock()
_ESTIMATE_CACHE_MAX_ENTRIES = 64

_OS_PREFETCH_MIN_BYTES = 16 * 1024 * 1024
_OS_PREFETCH_RAM_RESERVE_BYTES = 8 * 1024 * 1024 * 1024
_OS_PREFETCH_CHUNK_BYTES = 8 * 1024 * 1024
_OS_PREFETCH_THREADS = 4
_OS_PREFETCH_LOCK = threading.Lock()
_OS_PREFETCH_ACTIVE = {}

_SYSFS_MAX_DEPTH = 8
_SYSFS_READ_MAX_BYTES = 64
_SYSFS_ROTA_CACHE_MAX_ENTRIES = 256
_SYSFS_ROTA_LOCK = threading.Lock()
_SYSFS_ROTA_CACHE = {}


def _estimate_cache_key(weights_path, params, device_id):
    """Build a credential-blinded cache key for cold VRAM estimates, or None to bypass cache."""
    if not weights_path or not isinstance(weights_path, (str, bytes, os.PathLike)):
        return None
    try:
        st = os.stat(weights_path)
    except OSError:
        return None
    raw_json = getattr(params, "config_json", None)
    try:
        if isinstance(raw_json, bytes):
            raw_cfg = json.loads(raw_json.decode("utf-8"))
        elif isinstance(raw_json, str):
            raw_cfg = json.loads(raw_json)
        elif raw_json is None:
            raw_cfg = {}
        else:
            return None
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(raw_cfg, dict):
        return None
    conn_path = raw_cfg.get("connectors_path")
    if conn_path:
        try:
            cst = os.stat(conn_path)
        except OSError:
            return None
        conn_stat = (str(conn_path), int(cst.st_size), int(cst.st_mtime_ns))
    else:
        conn_stat = ()
    resolved_api_key = str(raw_cfg.get("api_key") or "")
    resolved_server_url = str(raw_cfg.get("server_url") or "")
    import hashlib
    cred_sha256 = hashlib.sha256(f"{resolved_api_key}\0{resolved_server_url}".encode("utf-8")).hexdigest()
    nonsecret_cfg = {k: v for k, v in raw_cfg.items() if k not in ("api_key", "server_url")}
    canonical_nonsecret_cfg = json.dumps(nonsecret_cfg, sort_keys=True)
    return (
        os.fspath(weights_path),
        int(st.st_size),
        int(st.st_mtime_ns),
        conn_stat,
        int(device_id),
        os.environ.get("QF_BACKEND", ""),
        canonical_nonsecret_cfg,
        cred_sha256,
    )


def _estimate_vram_cached(lib, params, weights_path, device_id):
    """Memoize successful qf_xfm_estimate_vram results without storing plaintext credentials."""
    if getattr(qfe, "_LIB", None) is None:
        return qfe.estimate_vram(lib, params)
    key = _estimate_cache_key(weights_path, params, device_id)
    if key is None:
        return qfe.estimate_vram(lib, params)
    with _ESTIMATE_CACHE_LOCK:
        hit = _ESTIMATE_CACHE.get(key)
    if hit is not None:
        return hit
    cold = qfe.estimate_vram(lib, params)
    if getattr(cold, "bytes", None) is not None:
        with _ESTIMATE_CACHE_LOCK:
            if len(_ESTIMATE_CACHE) >= _ESTIMATE_CACHE_MAX_ENTRIES:
                _ESTIMATE_CACHE.pop(next(iter(_ESTIMATE_CACHE)), None)
            _ESTIMATE_CACHE[key] = cold
    return cold


def _linux_mem_available_bytes():
    """Return Linux MemAvailable in bytes from /proc/meminfo, or None if unavailable."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:  # noqa: BLE001
        return None
    return None


def _sysfs_is_subpath(canon_path, canon_root, *, strict=False):
    if canon_path == canon_root:
        return not strict
    prefix = "/" if canon_root == "/" else canon_root + os.sep
    return canon_path.startswith(prefix)


def _read_sysfs_rotational_flag(flag_path):
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(flag_path, flags)
    except OSError:
        return False
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            return False
        raw = os.read(fd, _SYSFS_READ_MAX_BYTES)
    except OSError:
        return False
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    stripped = raw.lstrip()
    return bool(stripped) and stripped[:1] == b"1"


def _check_queue_rotational(base_dir, canon_root):
    try:
        queue_dir = os.path.realpath(os.path.join(base_dir, "queue"))
    except OSError:
        return False
    if not _sysfs_is_subpath(queue_dir, canon_root, strict=True):
        return False
    return _read_sysfs_rotational_flag(os.path.join(queue_dir, "rotational"))


def _probe_sysfs_rotational_dir(dir_path, canon_root, visited, depth=0):
    if depth > _SYSFS_MAX_DEPTH:
        return False
    try:
        canon_dir = os.path.realpath(dir_path)
    except OSError:
        return False
    if not _sysfs_is_subpath(canon_dir, canon_root, strict=True):
        return False
    try:
        st_dir = os.stat(canon_dir)
    except OSError:
        return False
    if not stat.S_ISDIR(st_dir.st_mode):
        return False
    dev_ino = (int(st_dir.st_dev), int(st_dir.st_ino))
    if dev_ino in visited:
        return False
    visited.add(dev_ino)

    if _check_queue_rotational(canon_dir, canon_root):
        return True

    try:
        parent_dir = os.path.realpath(os.path.join(canon_dir, ".."))
    except OSError:
        parent_dir = None
    if parent_dir is not None and _sysfs_is_subpath(parent_dir, canon_root, strict=False):
        if _check_queue_rotational(parent_dir, canon_root):
            return True

    try:
        slaves_dir = os.path.realpath(os.path.join(canon_dir, "slaves"))
    except OSError:
        return False
    if not _sysfs_is_subpath(slaves_dir, canon_root, strict=True):
        return False
    try:
        entries = sorted(os.listdir(slaves_dir))
    except OSError:
        return False
    for name in entries:
        if _probe_sysfs_rotational_dir(os.path.join(slaves_dir, name), canon_root, visited, depth + 1):
            return True
    return False


def _is_linux_rotational_path(path, *, _sysfs_root="/sys"):
    """Return True iff path resides on a Linux rotational block device."""
    if not sys.platform.startswith("linux") or not path:
        return False
    major_fn = getattr(os, "major", None)
    minor_fn = getattr(os, "minor", None)
    if not callable(major_fn) or not callable(minor_fn):
        return False
    try:
        st = os.stat(path)
        maj = int(major_fn(st.st_dev))
        min_ = int(minor_fn(st.st_dev))
    except (OSError, TypeError, ValueError):
        return False
    if maj <= 0 or min_ < 0:
        return False
    use_cache = (_sysfs_root == "/sys")
    dev_key = (maj, min_)
    if use_cache:
        with _SYSFS_ROTA_LOCK:
            cached = _SYSFS_ROTA_CACHE.get(dev_key)
        if cached is not None:
            return cached
    try:
        canon_root = os.path.realpath(_sysfs_root)
        root_st = os.stat(canon_root)
    except (OSError, TypeError, ValueError):
        return False
    if not stat.S_ISDIR(root_st.st_mode):
        return False
    try:
        dev_block_dir = os.path.realpath(os.path.join(canon_root, "dev", "block"))
    except OSError:
        return False
    if not _sysfs_is_subpath(dev_block_dir, canon_root, strict=True):
        return False
    res = bool(_probe_sysfs_rotational_dir(os.path.join(dev_block_dir, f"{maj}:{min_}"), canon_root, set(), 0))
    if use_cache:
        with _SYSFS_ROTA_LOCK:
            if len(_SYSFS_ROTA_CACHE) >= _SYSFS_ROTA_CACHE_MAX_ENTRIES:
                _SYSFS_ROTA_CACHE.clear()
            _SYSFS_ROTA_CACHE[dev_key] = res
    return res


def _start_os_pagecache_prefetch(path, *, min_bytes=None, ram_reserve_bytes=None, chunk_bytes=None, num_threads=None):
    """Warm a regular weight file into the Linux OS page cache with zero GPU/VRAM usage."""
    if not sys.platform.startswith("linux") or not path:
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    file_size = int(st.st_size)
    min_sz = _OS_PREFETCH_MIN_BYTES if min_bytes is None else int(min_bytes)
    if file_size <= 0 or file_size < min_sz:
        return False
    mem_avail = _linux_mem_available_bytes()
    reserve = _OS_PREFETCH_RAM_RESERVE_BYTES if ram_reserve_bytes is None else int(ram_reserve_bytes)
    if mem_avail is None or mem_avail < 2 * file_size + reserve:
        return False
    rota_fn = globals().get("_is_linux_rotational_path")
    if callable(rota_fn) and rota_fn(path):
        return False
    key = (int(st.st_dev), int(st.st_ino))
    csize = max(4096, _OS_PREFETCH_CHUNK_BYTES if chunk_bytes is None else int(chunk_bytes))
    n_chunks = (file_size + csize - 1) // csize
    n_workers = max(1, min(_OS_PREFETCH_THREADS if num_threads is None else int(num_threads), n_chunks))
    with _OS_PREFETCH_LOCK:
        existing = _OS_PREFETCH_ACTIVE.get(key)
        if existing is not None and not existing["done"].is_set() and not existing["stop"].is_set():
            return False
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            return False
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or (int(fst.st_dev), int(fst.st_ino)) != key:
                os.close(fd)
                return False
            fadv = getattr(os, "posix_fadvise", None)
            fadv_seq = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
            if callable(fadv) and fadv_seq is not None:
                try:
                    fadv(fd, 0, file_size, fadv_seq)
                except OSError:
                    pass
        except Exception:  # noqa: BLE001
            try:
                os.close(fd)
            except OSError:
                pass
            return False
        stop_evt = threading.Event()
        done_evt = threading.Event()
        fd_lock = threading.Lock()
        remaining = [n_workers]
        entry = {
            "stop": stop_evt,
            "done": done_evt,
            "threads": [],
            "path": os.fspath(path),
            "bytes_read": 0,
        }
        _OS_PREFETCH_ACTIVE[key] = entry

        def _close_fd():
            try:
                os.close(fd)
            except OSError:
                pass
            done_evt.set()

        def _finish_one(n_read):
            close_now = False
            with fd_lock:
                entry["bytes_read"] += n_read
                remaining[0] -= 1
                if remaining[0] == 0:
                    close_now = True
            if close_now:
                _close_fd()
                with _OS_PREFETCH_LOCK:
                    if _OS_PREFETCH_ACTIVE.get(key) is entry:
                        _OS_PREFETCH_ACTIVE.pop(key, None)

        def _worker(start_chunk, end_chunk):
            read_total = 0
            try:
                for ci in range(start_chunk, end_chunk):
                    if stop_evt.is_set():
                        break
                    off = ci * csize
                    length = min(csize, file_size - off)
                    if length <= 0:
                        break
                    try:
                        buf = os.pread(fd, length, off)
                    except OSError:
                        break
                    if not buf:
                        break
                    read_total += len(buf)
            finally:
                _finish_one(read_total)

        base_chunks, extra = divmod(n_chunks, n_workers)
        cur = 0
        started = 0
        try:
            for wi in range(n_workers):
                cnt = base_chunks + (1 if wi < extra else 0)
                t = threading.Thread(target=_worker, args=(cur, cur + cnt), name=f"qf-os-prefetch-{wi}", daemon=True)
                cur += cnt
                t.start()
                entry["threads"].append(t)
                started += 1
        except BaseException as exc:  # noqa: BLE001
            stop_evt.set()
            close_now = False
            with fd_lock:
                remaining[0] -= (n_workers - started)
                if remaining[0] == 0:
                    close_now = True
            if close_now:
                _close_fd()
            if close_now or started == 0:
                if _OS_PREFETCH_ACTIVE.get(key) is entry:
                    _OS_PREFETCH_ACTIVE.pop(key, None)
            if not isinstance(exc, Exception):
                raise
            return started > 0
        return True


def _cancel_os_pagecache_prefetch(path, *, wait=True, timeout=5.0):
    """Cancel and join any active OS page-cache prefetch for path."""
    if not path:
        return False
    key = None
    try:
        st = os.stat(path)
        key = (int(st.st_dev), int(st.st_ino))
    except OSError:
        key = None
    path_s = os.fspath(path)
    entry = None
    threads = ()
    with _OS_PREFETCH_LOCK:
        if key is not None:
            entry = _OS_PREFETCH_ACTIVE.pop(key, None)
        if entry is None:
            for k, v in list(_OS_PREFETCH_ACTIVE.items()):
                if v.get("path") == path_s:
                    entry = _OS_PREFETCH_ACTIVE.pop(k, None)
                    break
        if entry is not None:
            entry["stop"].set()
            threads = list(entry["threads"])
    if entry is None:
        return False
    if wait:
        me = threading.current_thread()
        for t in threads:
            if t is not me:
                t.join(timeout=timeout)
    return True


def _estimate_engine(weights_path, create_cfg=None, device_id=0, api_key=None):
    """Non-creating header-only VRAM estimate via qf_xfm_estimate_vram."""
    lib = qfe._LIB
    if lib is None:
        if _should_autoload_for_estimate() and qfe.has_ready_so(device_id=device_id):
            try:
                lib = qfe.load_lib(device_id=device_id)
            except Exception as exc:  # noqa: BLE001
                return qfe.ColdNeed(None, f"engine library not ready ({type(exc).__name__}: {exc})")
        else:
            return qfe.ColdNeed(None, None)
    params = _prepare_params(weights_path, create_cfg, device_id, api_key)
    est_fn = globals().get("_estimate_vram_cached")
    return est_fn(lib, params, weights_path, device_id) if est_fn is not None else qfe.estimate_vram(lib, params)


def _get_engine(weights_path, create_cfg=None, device_id=0, api_key=None):
    """Create (or reuse) one pure transformer handle per immutable weight recipe."""
    lib, ckey, create_cfg = _engine_recipe(weights_path, create_cfg, device_id)
    if isinstance(create_cfg, dict) and "parallel" in create_cfg:
        ver_fn = getattr(qfe, "_detect_engine_version", None)
        ver = ver_fn(lib) if callable(ver_fn) else None
        if ver is not None and tuple(ver[:3]) < (0, 0, 28):
            raise RuntimeError(
                "qf_native: multi-GPU execution requires QuantFunc Engine >= 0.0.28, found "
                f"{'.'.join(str(x) for x in ver[:3])}. Please update the QuantFunc Engine."
            )
    with _ENGINE_IDENTITY_LOCK:
        eng = _PIPELINE_CACHE.get(ckey)
        if eng is not None and eng.xfm is not None:
            if qfe.library_identity(eng.lib) != qfe.library_identity(lib):
                raise RuntimeError("QuantFunc cache entry belongs to a different loaded native image")
            _pin_pipeline_consumer_locked(ckey)
            cancel_fn = globals().get("_cancel_os_pagecache_prefetch")
            if cancel_fn is not None:
                cancel_fn(weights_path)
            return eng, ckey
    with _create_lock_for(ckey):
        with _ENGINE_IDENTITY_LOCK:
            eng = _PIPELINE_CACHE.get(ckey)
            if eng is not None and eng.xfm is not None:
                if qfe.library_identity(eng.lib) != qfe.library_identity(lib):
                    raise RuntimeError("QuantFunc cache entry belongs to a different loaded native image")
                _pin_pipeline_consumer_locked(ckey)
                cancel_fn = globals().get("_cancel_os_pagecache_prefetch")
                if cancel_fn is not None:
                    cancel_fn(weights_path)
                return eng, ckey
        _sweep_dead_pipelines(ckey)
        key_epoch_fn = getattr(qfe, "session_key_epoch", None)
        epoch_before = int(key_epoch_fn()) if callable(key_epoch_fn) else 0
        params = _prepare_params(weights_path, create_cfg, device_id, api_key)
        est_fn = globals().get("_estimate_vram_cached")
        cold = est_fn(lib, params, weights_path, device_id) if est_fn is not None else qfe.estimate_vram(lib, params)
        cold_bytes = int(cold.bytes or 0)
        min_off = int(getattr(cold, "min_offload_bytes", None) or 0)
        rec_mode = getattr(cold, "recommended_offload_mode", None)
        cancel_fn = globals().get("_cancel_os_pagecache_prefetch")
        pre_cancelled = bool(cancel_fn(weights_path, wait=True)) if cancel_fn is not None else False
        try:
            eng = qfe.QFEngineHandle.create(lib, create_params=params, capacity_bytes=cold_bytes)
        finally:
            if not pre_cancelled and cancel_fn is not None:
                cancel_fn(weights_path)
        eng.applied_api_key = api_key
        eng.applied_api_key_epoch = epoch_before
        eng.host_weight_bytes = cold_bytes
        eng.cold_estimate = cold
        if isinstance(create_cfg, dict) and isinstance(create_cfg.get("offload_mode"), str):
            eng.offload_mode = create_cfg["offload_mode"]
        actual_res = 0
        res_fn = getattr(eng, "resident_vram_bytes", None)
        if callable(res_fn):
            try:
                actual_res = int(res_fn() or 0)
            except Exception:  # noqa: BLE001
                actual_res = 0
        if cold_bytes > 0:
            if rec_mode == 1 and (actual_res > 0 or min_off > 0):
                eng.capacity_bytes = min(cold_bytes, max(actual_res, min_off))
            else:
                eng.capacity_bytes = max(actual_res, cold_bytes)
        _qfmp_mod = globals().get("qfmp")
        _acq_fn = getattr(_qfmp_mod, "_current_engine_cache_acquisition", None) if _qfmp_mod is not None else None
        acq = _acq_fn() if callable(_acq_fn) else None
        p_guard = getattr(acq, "publish_guard", None) if acq is not None else None
        aborted_pre_pub = False

        def _check_and_publish():
            nonlocal aborted_pre_pub
            if acq is not None and callable(getattr(acq, "is_aborted", None)) and acq.is_aborted():
                aborted_pre_pub = True
            else:
                with _ENGINE_IDENTITY_LOCK:
                    _PIPELINE_CACHE[ckey] = eng
                    _pin_pipeline_consumer_locked(ckey)

        if callable(p_guard):
            with p_guard():
                _check_and_publish()
        else:
            _check_and_publish()
        if aborted_pre_pub:
            try:
                eng.destroy()
            except Exception:  # noqa: BLE001
                pass
            _cancel_exc = getattr(acq, "cancelled_exc", None) or RuntimeError
            raise _cancel_exc()
        return eng, ckey


# ── Family registry & ComfyUI nodes ──────────────────────────────────────────


_PARALLEL_CONFIG_INPUT = ("QF_PARALLEL_CONFIG", {
    "tooltip": "Optional QuantFunc Multi-GPU Config connection (leave unconnected for single-GPU execution).",
})

if _IMPORT_OK:
    from ..vsr import h3_upscaler as qfh3up

    class QuantFuncH3LatentUpscale:
        """Latent-space upscale for MiniMax-H3 two-stage workflows."""

        @classmethod
        def INPUT_TYPES(cls):
            import nodes as _comfy_nodes
            return {
                "required": {
                    "samples": ("LATENT", {"tooltip": "The stage 1 sampler's output (MiniMax-H3 audio+video latent)."}),
                    "scale_by": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.05,
                                           "advanced": True,
                                           "tooltip": (
                                               "Standalone fallback scale multiplier (high-res size = the stage 1 size x this, "
                                               "rounded to a multiple of 32) when target_width/target_height are unconnected."
                                           )}),
                    "upscale_method": (_comfy_nodes.LatentUpscaleBy.upscale_methods, {
                        "default": "bilinear",
                        "tooltip": (
                            "Classic latent interpolation method used when upscale_model is 'none' "
                            "(connect from QuantFunc Video Resolution upscale_method in two-stage workflows)."
                        ),
                    }),
                },
                "optional": {
                    "target_width": ("INT", {
                        "forceInput": True,
                        "tooltip": (
                            "Optional exact Stage 2 width (multiple of 32). Connect together with target_height "
                            "from QuantFunc Video Resolution to override scale_by with zero rounding drift."
                        ),
                    }),
                    "target_height": ("INT", {
                        "forceInput": True,
                        "tooltip": (
                            "Optional exact Stage 2 height (multiple of 32). Connect together with target_width "
                            "from QuantFunc Video Resolution to override scale_by with zero rounding drift."
                        ),
                    }),
                    "upscale_model": (qfh3up.latent_upscale_model_choices(_folder_paths), {
                        "default": qfh3up.UPSCALE_MODEL_NONE,
                        "tooltip": (
                            "Optional MiniMax-H3 3D/2D neural latent upscaler checkpoint in models/latent_upscale_models/ "
                            "(set to 'none' to use classic upscale_method interpolation)."
                        ),
                    }),
                    "sharpness": ("INT", {
                        "default": qfh3up.SHARPNESS_DEFAULT,
                        "min": qfh3up.SHARPNESS_MIN,
                        "max": qfh3up.SHARPNESS_MAX,
                        "step": 1,
                        "tooltip": (
                            "Neural upscaler sharpness tier (1 = natural default (softest/most faithful), 6 = sharpest; "
                            "applied when upscale_model is selected)."
                        ),
                    }),
                    "parallel_config": _PARALLEL_CONFIG_INPUT,
                },
            }

        RETURN_TYPES = ("LATENT", "INT", "INT")
        RETURN_NAMES = ("samples", "width", "height")
        FUNCTION = "upscale"
        CATEGORY = "model/latent"
        DESCRIPTION = (
            "Upscales MiniMax-H3 Stage 1 video latents in latent space (preserving audio verbatim) "
            "using either a 3D/2D neural latent upscaler from models/latent_upscale_models/ or classic latent interpolation."
        )

        @classmethod
        def VALIDATE_INPUTS(cls, upscale_model=qfh3up.UPSCALE_MODEL_NONE):
            if upscale_model is None:
                return True
            try:
                qfh3up.resolve_latent_upscale_model_path(upscale_model, _folder_paths)
            except (FileNotFoundError, ValueError) as exc:
                return str(exc)
            return True

        def upscale(self, samples, scale_by, upscale_method, target_width=None, target_height=None, upscale_model=qfh3up.UPSCALE_MODEL_NONE, sharpness=qfh3up.SHARPNESS_DEFAULT, parallel_config=None):
            import math as _math
            import comfy.latent_formats
            import comfy.nested_tensor
            import comfy.utils
            import nodes as _comfy_nodes
            from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE
            fmt = comfy.latent_formats.MiniMaxH3Video
            parts = samples["samples"].unbind() if isinstance(samples, dict) and isinstance(samples.get("samples"), comfy.nested_tensor.NestedTensor) else ()
            if len(parts) != 2 or parts[0].ndim != 5 or parts[0].shape[1] != fmt.latent_channels:
                raise ValueError("QuantFunc MiniMax-H3 Latent Upscale takes the audio+video latent a MiniMax-H3 sampler outputs")
            if samples.get("noise_mask") is not None:
                raise ValueError("QuantFunc MiniMax-H3 Latent Upscale: this latent carries a noise mask, which it cannot scale")
            px = fmt.spacial_downscale_ratio
            if CANVAS_MULTIPLE % px:
                raise ValueError(f"QuantFunc MiniMax-H3 Latent Upscale: canvas multiple {CANVAS_MULTIPLE} is not a whole "
                                 f"number of {px}-pixel latent cells")
            video, audio = parts
            if int(video.shape[0]) <= 0 or int(video.shape[2]) <= 0:
                raise ValueError("QuantFunc MiniMax-H3 Latent Upscale: input video latent must have positive batch and frame dimensions")
            in_w, in_h = int(video.shape[-1]) * px, int(video.shape[-2]) * px
            if in_w <= 0 or in_h <= 0:
                raise ValueError("QuantFunc MiniMax-H3 Latent Upscale: input video latent must have positive spatial dimensions")
            if (target_width is None) != (target_height is None):
                raise ValueError(
                    "QuantFunc MiniMax-H3 Latent Upscale: connect both target_width and target_height together, "
                    "or leave both unconnected to use scale_by"
                )
            if target_width is not None:
                for axis, val in (("target_width", target_width), ("target_height", target_height)):
                    if isinstance(val, bool) or not isinstance(val, int):
                        raise ValueError(
                            f"QuantFunc MiniMax-H3 Latent Upscale: {axis} must be an integer, got {val!r}"
                        )
                    if val < CANVAS_MULTIPLE or val > _comfy_nodes.MAX_RESOLUTION or val % CANVAS_MULTIPLE != 0:
                        raise ValueError(
                            f"QuantFunc MiniMax-H3 Latent Upscale: {axis}={val} must be a multiple of "
                            f"{CANVAS_MULTIPLE} in [{CANVAS_MULTIPLE}, {_comfy_nodes.MAX_RESOLUTION}]"
                        )
                if target_width < in_w or target_height < in_h:
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: target size {target_width}x{target_height} "
                        f"must be >= input size {in_w}x{in_h} on both axes"
                    )
                out_w, out_h = target_width, target_height
            else:
                if isinstance(scale_by, bool) or not isinstance(scale_by, (int, float)):
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: scale_by must be a finite number in [1.0, 4.0], got {scale_by!r}"
                    )
                try:
                    sb = float(scale_by)
                except OverflowError as exc:
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: scale_by out of range: {scale_by!r}"
                    ) from exc
                if not _math.isfinite(sb) or sb < 1.0 or sb > 4.0:
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: scale_by={sb!r} must be finite and in [1.0, 4.0]"
                    )
                out_w, out_h = (max(CANVAS_MULTIPLE, round(n * px * sb / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                                for n in (video.shape[-1], video.shape[-2]))
                if out_w < in_w or out_h < in_h:
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: rounded target size {out_w}x{out_h} "
                        f"must be >= input size {in_w}x{in_h} on both axes"
                    )
                if out_w > _comfy_nodes.MAX_RESOLUTION or out_h > _comfy_nodes.MAX_RESOLUTION:
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: rounded target size {out_w}x{out_h} "
                        f"exceeds MAX_RESOLUTION ({_comfy_nodes.MAX_RESOLUTION})"
                    )
            if not isinstance(upscale_method, str) or upscale_method not in _comfy_nodes.LatentUpscaleBy.upscale_methods:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: upscale_method must be one of "
                    f"{list(_comfy_nodes.LatentUpscaleBy.upscale_methods)}, got {upscale_method!r}"
                )
            sharp = qfh3up.validate_sharpness(sharpness)
            model_path = qfh3up.resolve_latent_upscale_model_path(upscale_model, _folder_paths)
            out = samples.copy()
            if model_path is None:
                video = comfy.utils.common_upscale(video, out_w // px, out_h // px, upscale_method, "disabled")
                out.pop("qf_neural_upscaled", None)
            else:
                exc_up = False
                try:
                    video = qfh3up.upscale_video_latent(video, out_h // px, out_w // px, model_path, sharpness=sharp,
                                                     parallel_config=parallel_config)
                    out["qf_neural_upscaled"] = True
                except BaseException:
                    exc_up = True
                    raise
                finally:
                    unload_fn = getattr(qfh3up, "unload_native_upscaler_cache_vram", None)
                    vid_dev = getattr(video, "device", None)
                    dev_idx = None
                    if getattr(vid_dev, "type", None) == "cuda":
                        raw_idx = getattr(vid_dev, "index", None)
                        dev_idx = 0 if raw_idx is None else int(raw_idx)
                    elif isinstance(parallel_config, dict) and parallel_config.get("devices"):
                        dev_idx = int(parallel_config["devices"][0])
                    node_budget_mb = 0
                    if isinstance(samples, dict):
                        vb_s = samples.get("vram_budget_mb", 0)
                        if isinstance(vb_s, int) and not isinstance(vb_s, bool) and vb_s > 0:
                            node_budget_mb = int(vb_s)
                    keep_fn = getattr(qfh3up, "should_keep_upscaler_resident", None)
                    keep_res = (
                        (not exc_up)
                        and dev_idx is not None
                        and callable(keep_fn)
                        and bool(
                            keep_fn(
                                dev_id=dev_idx,
                                parallel_config=parallel_config,
                                vram_budget_mb=node_budget_mb,
                                qfe_mod=qfe,
                            )
                        )
                    )
                    if callable(unload_fn) and not keep_res:
                        unload_fn()
            out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
            return (out, out_w, out_h)



def _is_init_cache_handle_active(handle, active_ids, active_idents):
    if id(handle) in active_ids:
        return True
    if not active_idents:
        return False
    id_fn = getattr(handle, "_engine_identity", None)
    if callable(id_fn):
        try:
            ident = id_fn()
            if ident is not None and ident in active_idents:
                return True
        except Exception:  # noqa: BLE001
            pass
    if qfe is not None:
        raw_ident = qfe._raw_handle_identity(handle)  # noqa: SLF001
        if raw_ident is not None and raw_ident in active_idents:
            return True
    return False


def _is_init_cache_ref_audio_pending(handle):
    fn = getattr(handle, "reference_audio_pending", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return True


def _release_init_caches(_ctx=None):
    removed = 0
    with _ESTIMATE_CACHE_LOCK:
        removed += len(_ESTIMATE_CACHE)
        _ESTIMATE_CACHE.clear()
    with _SYSFS_ROTA_LOCK:
        removed += len(_SYSFS_ROTA_CACHE)
        _SYSFS_ROTA_CACHE.clear()
    active_ids = getattr(_ctx, "active_ids", frozenset()) if _ctx is not None else frozenset()
    active_idents = getattr(_ctx, "active_idents", frozenset()) if _ctx is not None else frozenset()
    to_destroy = []
    with _ENGINE_IDENTITY_LOCK:
        for k, handle in list(_PIPELINE_CACHE.items()):
            models = _PIPELINE_MODELS.get(k)
            if models:
                continue
            if _is_init_cache_handle_active(handle, active_ids, active_idents):
                continue
            if _is_init_cache_ref_audio_pending(handle):
                continue
            _PIPELINE_CACHE.pop(k, None)
            _PIPELINE_MODELS.pop(k, None)
            saved_sigs = _PIPELINE_SIGS.pop(k, None)
            to_destroy.append((k, handle, saved_sigs))
    for k, handle, saved_sigs in to_destroy:
        try:
            destroy_fn = getattr(handle, "destroy", None)
            if callable(destroy_fn):
                destroy_fn()
            removed += 1
        except Exception:  # noqa: BLE001
            # Do not orphan a live handle if destroy() refused (e.g. pending reference audio or busy session).
            if getattr(handle, "xfm", None) is not None:
                with _ENGINE_IDENTITY_LOCK:
                    if k not in _PIPELINE_CACHE:
                        _PIPELINE_CACHE[k] = handle
                        if saved_sigs is not None:
                            _PIPELINE_SIGS[k] = saved_sigs
    return removed


def _init_pipeline_owns_handle(handle):
    with _ENGINE_IDENTITY_LOCK:
        return any(eng is handle for eng in _PIPELINE_CACHE.values())


from ..runtime_policy import cache_registry as _qf_cache_reg_init
_qf_cache_reg_init.CACHE_REGISTRY.register_cache(
        "__init__.host_and_pipeline_caches",
        offload_vram=None,
        release_all=_release_init_caches,
        holds_gpu_resources=False,
        symbols=("_PIPELINE_CACHE", "_ESTIMATE_CACHE", "_SYSFS_ROTA_CACHE"),
        owns_handle=_init_pipeline_owns_handle,
    )
