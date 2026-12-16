"""qf_native -- ComfyUI plugin for QuantFunc PC Engine (LTX-2.5, MiniMax-H3, Krea-2, Qwen-Image-2.1)."""
import atexit
import inspect
import json
import math
import os
import stat
import sys
import threading
import weakref

try:
    from . import qf_engine as qfe
    _log = qfe.logger(__name__)
except Exception as _qfe_exc:  # noqa: BLE001
    import logging
    qfe, _log = None, logging.getLogger(__name__)
    _log.warning("[qf_native] disabled - qf_engine failed to import: %s", ascii(_qfe_exc))

try:
    from . import qf_api_key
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
    from . import qf_modelpatcher as qfmp
    from . import qf_sol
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
_CONFIGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
_NO_CFG_HINT = "(no official model config shipped)"
_NO_XFM_HINT = "(no .safetensors in models/diffusion_models)"
_MAX_LORA_HEADER_BYTES = 128 * 1024 * 1024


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
    override = os.environ.get(qfe._ENV_KEYFILE_OVERRIDE, "").strip()
    if override:
        return override
    pkg = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(pkg, "bin", qfe._BIN_SUBDIR, qfe._KEYFILE_BASENAME)


def _read_auth(ui_key=None):
    surl = os.environ.get("QF_SERVER_URL", "https://service.quantfunc.com")
    if ui_key:
        return ui_key, surl
    key = os.environ.get("QUANTFUNC_API_KEY", "")
    raw_keyfile = _resolve_keyfile()
    keyfile = qf_api_key.config_to_read(raw_keyfile)
    if not key and keyfile and os.path.exists(keyfile):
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
        if isinstance(c.get("server_url"), str) and c.get("server_url"):
            surl = c["server_url"]
        if not key and keyfile == raw_keyfile:
            dc = qf_api_key.load_defaults(raw_keyfile)
            dkey = dc.get("api_key", "")
            key = dkey.strip() if isinstance(dkey, str) else ""
            if not c.get("server_url") and isinstance(dc.get("server_url"), str) and dc.get("server_url"):
                surl = dc["server_url"]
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


def _retire_handle(ckey, eng, requester=None, *, keep_binding=False, reason="", force_shutdown=False):
    """Single authorized .destroy() chokepoint: refuses while any live foreign consumer is bound."""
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
    for k in _dead_keys(ignore_pending_sigs=ignore_pending_sigs):
        if k == keep_key:
            continue
        with _ENGINE_IDENTITY_LOCK:
            eng = _PIPELINE_CACHE.get(k)
        if eng is not None and _retire_handle(k, eng, None, reason="host-RAM sweep"):
            qfe.info("[qf_native] host-RAM sweep: destroyed cached transformer whose model was GC'd", flush=True)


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


def _h3_vae_mod():
    mod = globals().get("qf_h3_vae")
    if mod is not None:
        return mod
    return sys.modules.get(f"{__name__}.qf_h3_vae")


def _dead_vae_stats_safe():
    mod = _h3_vae_mod()
    fn = getattr(mod, "_dead_vae_handles_bytes", None) if mod is not None else None
    return fn() if callable(fn) else (0, 0)


def _sweep_dead_vae_safe(keep_key=None):
    mod = _h3_vae_mod()
    fn = getattr(mod, "_sweep_dead_vae_handles", None) if mod is not None else None
    if callable(fn):
        fn(keep_key)


def _clear_upscaler_cache_safe():
    try:
        up = globals().get("qfh3up") if _IMPORT_OK else None
        if up is not None:
            up.clear_upscaler_cache()
    except Exception as exc:  # noqa: BLE001
        _log.warning("[qf_native] upscaler cache clear skipped: %s", ascii(exc))


def _clear_detector_cache_safe():
    try:
        fd = globals().get("qf_face_detect") if _IMPORT_OK else None
        if fd is not None and callable(getattr(fd, "clear_detector_cache", None)):
            fd.clear_detector_cache()
    except Exception as exc:  # noqa: BLE001
        _log.warning("[qf_native] detector cache clear skipped: %s", ascii(exc))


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
            count = dit_count + vae_count
            held = dit_held + vae_held
            if count:
                available = comfy.model_management.get_free_memory(cpu)
                if available < target + held:
                    qfe.info(
                        f"[qf_native] host RAM: {int(available) >> 20} MB available, under ComfyUI's "
                        f"{int(target) >> 20} MB headroom plus {held >> 20} MB in {count} dropped model(s): releasing",
                        flush=True)
                    if dit_count:
                        try:
                            _sweep_dead_pipelines(None)
                        except Exception as exc:  # noqa: BLE001
                            _log.warning("[qf_native] host-RAM pipeline sweep skipped: %s", ascii(exc))
                    if vae_count:
                        try:
                            _sweep_dead_vae_safe(None)
                        except Exception as exc:  # noqa: BLE001
                            _log.warning("[qf_native] host-RAM VAE sweep skipped: %s", ascii(exc))
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] host-RAM release skipped: %s", ascii(exc))
        return freed

    extra_ram_release._qf_host_ram_release = True
    extra_ram_release._qf_hook_owner = _HOOK_OWNER
    extra_ram_release._qf_orig = orig
    cmm.extra_ram_release = extra_ram_release


def _active_cuda_device_indices():
    """Return sorted active CUDA device indices across live pipeline handles and multi-GPU patchers."""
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
    return sorted(devs)


def _install_vram_lifecycle_hooks():
    import comfy.model_management as mm
    import torch

    def _cuda_empty_cache_all_active(primary_dev=None):
        if not torch.cuda.is_available():
            return
        seen = set()
        if getattr(primary_dev, "type", None) == "cuda" and getattr(primary_dev, "index", None) is not None:
            seen.add(int(primary_dev.index))
        for d in _active_cuda_device_indices():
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

        def free_memory(memory_required, device, *args, **kwargs):
            if not qfe.in_unload_all_models():
                _UNLOAD_ALL_TLS.post_unload_all_sweep_pending = False
                if getattr(device, "type", None) == "cuda":
                    try:
                        under_pressure = mm.get_free_memory(device) < memory_required
                        if not under_pressure:
                            for d in _active_cuda_device_indices():
                                cand = torch.device("cuda", d)
                                if cand != device and mm.get_free_memory(cand) < memory_required:
                                    under_pressure = True
                                    break
                        if under_pressure:
                            try:
                                _sweep_dead_pipelines(None, ignore_pending_sigs=False)
                            except Exception as exc:  # noqa: BLE001
                                _log.warning("[qf_native] VRAM-pressure pipeline sweep skipped: %s", ascii(exc))
                            try:
                                _sweep_dead_vae_safe(None)
                            except Exception as exc:  # noqa: BLE001
                                _log.warning("[qf_native] VRAM-pressure VAE sweep skipped: %s", ascii(exc))
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] VRAM-pressure orphan sweep skipped: %s", ascii(exc))
            return orig_free_memory(memory_required, device, *args, **kwargs)

        free_memory._qf_vram_lifecycle_hook = True
        free_memory._qf_hook_owner = _HOOK_OWNER
        free_memory._qf_orig = orig_free_memory
        mm.free_memory = free_memory

    if getattr(mm.unload_all_models, "_qf_hook_owner", None) is not _HOOK_OWNER:
        orig_unload_all_models = getattr(mm.unload_all_models, "_qf_orig", mm.unload_all_models)

        def unload_all_models(*args, **kwargs):
            token = qfe._enter_unload_all_models()
            try:
                try:
                    _sweep_dead_pipelines(None, ignore_pending_sigs=True)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] pre-unload pipeline sweep skipped: %s", ascii(exc))
                try:
                    _sweep_dead_vae_safe(None)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] pre-unload VAE sweep skipped: %s", ascii(exc))
                _clear_upscaler_cache_safe()
                _clear_detector_cache_safe()
                res = orig_unload_all_models(*args, **kwargs)
                try:
                    _sweep_dead_pipelines(None, ignore_pending_sigs=True)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] post-detach pipeline sweep skipped: %s", ascii(exc))
                try:
                    _sweep_dead_vae_safe(None)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("[qf_native] post-detach VAE sweep skipped: %s", ascii(exc))
                _cuda_empty_cache_all_active()
                return res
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
        eng.host_weight_bytes = cold_bytes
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
        with _ENGINE_IDENTITY_LOCK:
            _PIPELINE_CACHE[ckey] = eng
            _pin_pipeline_consumer_locked(ckey)
        return eng, ckey


# ── Family registry & ComfyUI nodes ──────────────────────────────────────────

if _IMPORT_OK:
    _FAMILY_MODULES = (
        "qf_ltx_modelpatcher", "qf_h3_modelpatcher", "qf_krea2_modelpatcher",
        "qf_qwenimage21_modelpatcher", "qf_h3_image_modelpatcher", "qf_moss_modelpatcher",
        "qf_flux2_modelpatcher", "qf_flux3_modelpatcher", "qf_qwen_image_modelpatcher",
        "qf_wan_modelpatcher", "qf_ideogram46_modelpatcher", "qf_zimage_modelpatcher",
        "qf_fibo2_modelpatcher",
    )
    _FAMILY_BUILDERS = {}
    _FAMILY_MATCHERS = []

    def _register_families():
        import importlib
        deps = {
            "get_engine": _get_engine,
            "bind_pipeline_model": _bind_pipeline_model,
            "read_auth": _read_auth,
            "peek_engine": _peek_engine,
            "estimate_engine": _estimate_engine,
            "recipe_key": _canonical_recipe_key,
            "retire_engine": lambda ckey, real, req: _retire_handle(
                ckey, real, req, keep_binding=True, reason="unload_all_models"
            ),
        }
        for mod_name in _FAMILY_MODULES:
            try:
                mod = importlib.import_module("." + mod_name, __name__)
                _FAMILY_BUILDERS[mod.FAMILY] = mod.register(deps)
                _FAMILY_MATCHERS.append((mod.FAMILY, mod.matches))
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] family module %s not registered: %s", mod_name, ascii(exc))

    _register_families()

    def _run_family_load(expect_family, transformer1, model_config=None, pinned_memory=False, parallel_config=None):
        sig = _loader_sig(expect_family, transformer1, model_config, pinned_memory)
        if model_config is None:
            model_config = _family_preset(expect_family)
        else:
            shipped = _shipped_presets(expect_family)
            if model_config not in shipped:
                _raise_if_a_manifest_is_unreadable(expect_family)
                raise RuntimeError(
                    f"qf_native: this workflow was saved with model_config {model_config!r}, which is not a "
                    f"{expect_family} model config of this plugin (it ships: {', '.join(shipped) or 'none'}).")
        bundle_dir, manifest = _load_model_config(model_config)
        family = str(manifest["family"])
        if family != expect_family:
            raise RuntimeError(
                f"qf_native: model_config '{model_config}' declares family '{family}' but this "
                f"loader node is the '{expect_family}' loader.")
        builder = _FAMILY_BUILDERS.get(family)
        if builder is None:
            raise RuntimeError(
                f"qf_native: model_config '{model_config}' routes to family '{family}', which "
                f"has no registered native seam (available: {sorted(_FAMILY_BUILDERS)}).")
        xfm1 = _resolve_transformer(transformer1)
        from .qf_file_hints import name_matches_hints, verify_checkpoint_header_for_family
        pats = (manifest.get("file_hints") or {}).get("transformer1") or []
        efh = manifest.get("exclude_file_hints")
        excl = (efh.get("transformer1") or []) if isinstance(efh, dict) else (efh or [])
        if (pats and not name_matches_hints(transformer1, pats, exclude=excl)) or bool(
            manifest.get("require_header_check")
        ):
            verify_checkpoint_header_for_family(
                xfm1,
                family,
                model_config=model_config,
                transformer_name=transformer1,
                expected_patterns=pats,
            )
        token = qfmp.LOADER_SIG.set(sig)
        par_cv = getattr(qfmp, "LOADER_PARALLEL_CONFIG", None)
        par_token = par_cv.set(parallel_config) if par_cv is not None else None
        try:
            res = builder(transformer1_path=xfm1, bundle_dir=bundle_dir, pinned_memory=bool(pinned_memory))
        finally:
            if par_token is not None:
                par_cv.reset(par_token)
            qfmp.LOADER_SIG.reset(token)
        pf_fn = globals().get("_start_os_pagecache_prefetch")
        if pf_fn is not None:
            try:
                pf_fn(xfm1)
            except Exception:  # noqa: BLE001
                pass
        return res

    _STEP_CACHE_INPUT = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.005,
                         "tooltip": "Speed-up that reuses earlier work while the result is barely changing. "
                                    "0 (default) = off; 0.1-0.3 is typical. Higher is faster with softer detail. "
                                    "Takes effect on the next run."})
    _BLOCK_CACHE_INPUT = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.005,
                          "tooltip": "Speed-up that reuses work inside each pass when little changes. "
                                     "0 (default) = off; 0.02-0.08 is typical. Higher is faster with softer detail; "
                                     "can be combined with step_cache. Takes effect on the next run."})
    _QUALITY_ENHANCE_INPUT = ("BOOLEAN", {"default": False,
                              "tooltip": "OFF (default): faster; the subject and scene stay the same, but details such as poses, "
                                         "faces or small objects can differ. ON: the highest quality, a little slower. Takes "
                                         "effect on the next run."})

    _REFS_SPEEDUP_INPUT = ("BOOLEAN", {
        "default": False,
        "tooltip": (
            "OFF (default): keep all reference image/video inputs unchanged. "
            "ON: speed up multi-reference and image/video-guided runs automatically using the reference images or clips "
            "already wired into your workflow, in exact wiring order. Has no effect on text-only runs; if a standalone "
            "QuantFuncConditionSelect node is connected downstream, it overrides this switch completely."
        ),
    })

    _PARALLEL_CONFIG_INPUT = ("QF_PARALLEL_CONFIG", {
        "tooltip": "Optional QuantFunc Multi-GPU Config connection (leave unconnected for single-GPU execution).",
    })
    _PINNED_MEMORY_INPUT = ("BOOLEAN", {"default": False, "tooltip": (
        "OFF (default): the model is kept in ordinary system memory. ON: faster on graphics cards with little VRAM. "
        "When enough RAM is free, the model is kept in locked system memory, which the rest of the PC cannot use while "
        "the model is loaded; on a PC with little RAM this can make the system unstable. "
        "Changing it reloads the model.")})
    _REFINE_STEP_PCT_INPUT = ("FLOAT", {
        "default": 0.0,
        "min": 0.0,
        "max": 100.0,
        "step": 0.5,
        "tooltip": (
            "Share (0-100) of generation passes refined for higher accuracy. "
            "0 (default) = off; 5.0 refines the first pass for runs up to 20 passes; "
            "ignored when not applicable. Takes effect on the next run."
        ),
    })
    _REFINE_STEP_PCT_MOSS_INPUT = ("FLOAT", {
        "default": 5.0,
        "min": 0.0,
        "max": 100.0,
        "step": 0.5,
        "tooltip": (
            "Share (0-100) of generation passes refined for higher accuracy. "
            "5.0 (default) refines the first pass for 1-20 passes; "
            "set 1.0 for 1 pass up to 100 passes, or 0.0 to disable. Takes effect on the next run."
        ),
    })
    _REFINE_ALGO_CHOICES = ["int8convrot", "2xq4"]
    _REFINE_ALGO_INPUT = (_REFINE_ALGO_CHOICES, {
        "default": "int8convrot",
        "tooltip": (
            "Higher-accuracy refinement mode applied on selected passes. "
            "Default matches the loaded model file; alternate mode uses two-pass refinement. "
            "Takes effect on the next run."
        ),
    })
    _REFINE_STEP_ANCHOR_CHOICES = ["auto", "first", "last"]
    _REFINE_STEP_ANCHOR_INPUT = (_REFINE_STEP_ANCHOR_CHOICES, {
        "default": "auto",
        "tooltip": (
            "Which end of the run receives higher-accuracy passes: "
            "auto uses the model default, first refines early passes, and last refines final passes. "
            "Takes effect on the next run."
        ),
    })
    _REFINE_STEP_ANCHOR_MOSS_INPUT = (_REFINE_STEP_ANCHOR_CHOICES, {
        "default": "first",
        "tooltip": (
            "Which end of the run receives higher-accuracy passes: "
            "first (default) refines early passes, auto uses the model default, and last refines final passes. "
            "Takes effect on the next run."
        ),
    })
    _QUALITY_LEGACY_HIDDEN = {
        "quality": ("STRING", {}),
        "sol_tau": ("FLOAT", {}),
        "sol_version": ("INT", {}),
        "sol_enabled": ("BOOLEAN", {}),
        "sol_window_enabled": ("BOOLEAN", {}),
        "sol_start_percent": ("FLOAT", {}),
        "sol_end_percent": ("FLOAT", {}),
        "sol_min_tokens": ("INT", {}),
        "sol_sink_conditioning": ("STRING", {}),
    }

    def _quality_enhance_on(quality_enhance=None, quality=None):
        return bool(quality_enhance) if quality_enhance is not None else quality == "best_quality"

    def _model_config_input(family):
        presets = _shipped_presets(family) or [_NO_CFG_HINT]
        opts = {"default": presets[0], "tooltip": "The model config that matches the chosen model file."}
        if len(presets) == 1:
            opts.update(hidden=True, socketless=True)
        return presets, opts

    _AUDIO_ENHANCE_INPUT = ("BOOLEAN", {"default": False,
                            "tooltip": "Legacy workflow compatibility toggle (no longer needed in QuantFunc PC Engine; ignored)."})

    _SPARSE_ATTN_CHOICES = ["off", "balanced", "quality", "fast"]
    _SPARSE_ATTN_ON_INPUT = (_SPARSE_ATTN_CHOICES, {
        "default": "balanced",
        "tooltip": "Sparse attention mode. off disables it; quality keeps more detail; "
                   "balanced is the recommended trade-off; fast maximizes speed.",
    })
    _SPARSE_ATTN_OFF_INPUT = (_SPARSE_ATTN_CHOICES, {
        "default": "off",
        "tooltip": "Sparse attention mode. off disables it; quality keeps more detail; "
                   "balanced is the recommended trade-off; fast maximizes speed.",
    })

    def _validate_cache_thresh(name, val):
        if val is None:
            return 0.0
        if isinstance(val, bool):
            raise ValueError(f"qf_native: {name} must be a finite number in [0.0, 1.0] (got {val!r})")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"qf_native: {name} must be a finite number in [0.0, 1.0] (got {val!r})") from exc
        if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
            raise ValueError(f"qf_native: {name}={fval!r} must be finite and in [0.0, 1.0]")
        return fval

    def _arm_session_caches(mm, step_cache, block_cache):
        sc = _validate_cache_thresh("step_cache", step_cache)
        bc = _validate_cache_thresh("block_cache", block_cache)
        if mm is None:
            return
        if hasattr(mm, "set_step_cache"):
            mm.set_step_cache(sc)
        if hasattr(mm, "set_block_cache"):
            mm.set_block_cache(bc)

    _COMMON_LIMITS = (
        "Notes: ControlNet is not supported. Interrupting stops at the next safe point of the run. The loader checks "
        "that ComfyUI and this plugin use a matching CUDA version; if they do not, it stops with a message that "
        "explains the fix.")

    # Unified PC Engine attention backends across all 4 consumer SMs (SM75/86/89/120).
    _ATTN_BACKENDS = ["auto", "int8", "i4xi8", "int4", "fp16"]
    _ATTN_BACKEND_ALIASES = {
        "auto": "i4xi8",
        "int8": "int8",
        "i4xi8": "i4xi8",
        "int4_pv8": "i4xi8",
        "int4": "int4",
        "fp16": "fp16",
        "qfa": "int8",
        "sage": "int8",
        "fp16_native": "fp16",
        "native": "fp16",
        "flash": "fp16",
    }

    def _attn_backend_choices(_cc=None):
        return list(_ATTN_BACKENDS)

    def _attn_backend_default(_cc=None, _platform=None):
        return ("auto", "")

    def _attn_backend_input():
        return (_attn_backend_choices(), {"default": "auto",
                "tooltip": "auto (recommended) selects i4xi8 (balances speed and quality). "
                           "Modes trade accuracy for speed (fp16 is reference; i4xi8 balances speed and quality); "
                           "older workflow values map automatically. Takes effect on the next run."})

    def _attn_backend_to_engine(v):
        if v is None or v == "":
            return "i4xi8"
        key = str(v).strip().lower()
        mapped = _ATTN_BACKEND_ALIASES.get(key)
        if mapped is None:
            raise ValueError(f"qf_native: unsupported attention_backend {v!r}; expected one of {_ATTN_BACKENDS}")
        return mapped

    def _validate_attn_backend(attention_backend="auto"):
        try:
            _attn_backend_to_engine(attention_backend)
        except ValueError as exc:
            return str(exc)
        return True

    def _apply_common_loader_dials(patcher, attention_backend, quality_enhance, quality,
                                   sparse_attn, sol_version, sol_tau, sol_enabled, sol_window_enabled,
                                   sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                                   *, refs_speedup=False):
        attn = _attn_backend_to_engine(attention_backend)
        sol = qf_sol.from_loader(
            sparse_attn=sparse_attn, sol_version=sol_version, sol_tau=sol_tau, sol_enabled=sol_enabled,
            sol_window_enabled=sol_window_enabled, sol_start_percent=sol_start_percent,
            sol_end_percent=sol_end_percent, sol_min_tokens=sol_min_tokens,
            sol_sink_conditioning=sol_sink_conditioning)
        enhance = _quality_enhance_on(quality_enhance, quality)
        refs_on = _coerce_bool_switch(refs_speedup, False, "refs_speedup")
        mm = getattr(patcher, "model", None)
        if mm is None:
            return None
        if hasattr(mm, "set_attn_backend"):
            raw_attn = str(attention_backend or "auto").strip().lower()
            if raw_attn in ("", "auto") and (
                getattr(mm, "_PRESERVE_RAW_AUTO_ATTN_BACKEND", False)
                or getattr(mm, "_TAG", None) == "ideogram46"
            ):
                mm.set_attn_backend("auto")
            else:
                mm.set_attn_backend(attn)
        if hasattr(mm, "set_sol_options"):
            mm.set_sol_options(sol)
        if hasattr(mm, "set_video_enhance"):
            mm.set_video_enhance(enhance)
        if hasattr(mm, "set_refs_speedup"):
            mm.set_refs_speedup(refs_on)
        return mm

    class _QuantFuncLoaderBase:
        """Shared base for the QuantFunc model loader nodes (never registered)."""

        QF_FAMILY = ""
        _DEFAULT_PINNED_MEMORY = False
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "load"
        CATEGORY = "loaders"

        @classmethod
        def VALIDATE_INPUTS(cls, attention_backend="auto", sparse_attn=None,
                            step_cache=None, block_cache=None,
                            sol_start_percent=None, sol_end_percent=None,
                            sol_tau=None, sol_version=None, sol_enabled=None,
                            sol_window_enabled=None, sol_min_tokens=None,
                            sol_sink_conditioning=None,
                            refine_step_pct=None, refine_algo=None, refine_step_anchor=None):
            try:
                _attn_backend_to_engine(attention_backend)
                _validate_cache_thresh("step_cache", step_cache)
                _validate_cache_thresh("block_cache", block_cache)
                qf_sol.from_loader(
                    sparse_attn=sparse_attn,
                    sol_version=sol_version,
                    sol_tau=sol_tau,
                    sol_enabled=sol_enabled,
                    sol_window_enabled=sol_window_enabled,
                    sol_start_percent=sol_start_percent,
                    sol_end_percent=sol_end_percent,
                    sol_min_tokens=sol_min_tokens,
                    sol_sink_conditioning=sol_sink_conditioning,
                )
                qfe.normalize_refine_options(
                    {
                        "refine_step_pct": refine_step_pct,
                        "refine_algo": refine_algo,
                        "refine_step_anchor": refine_step_anchor,
                    }
                )
            except ValueError as exc:
                return str(exc)
            return True

        def _load_common(self, transformer, model_config, attention_backend, quality_enhance, quality,
                         pinned_memory, sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                         sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                         *, refs_speedup=False, step_cache=0.0, block_cache=0.0, parallel_config=None,
                         refine_step_pct=None, refine_algo=None, refine_step_anchor=None):
            step_cache = _validate_cache_thresh("step_cache", step_cache)
            block_cache = _validate_cache_thresh("block_cache", block_cache)
            norm_refine = qfe.normalize_refine_options(
                {
                    "refine_step_pct": refine_step_pct,
                    "refine_algo": refine_algo,
                    "refine_step_anchor": refine_step_anchor,
                }
            )
            pinned_memory = _coerce_bool_switch(pinned_memory, self._DEFAULT_PINNED_MEMORY, "pinned_memory")
            quality_enhance = _coerce_bool_switch(quality_enhance, False, "quality_enhance", allow_none=True)
            refs_speedup = _coerce_bool_switch(refs_speedup, False, "refs_speedup")
            p = _run_family_load(self.QF_FAMILY, transformer, model_config, pinned_memory,
                                 parallel_config=parallel_config)
            mm = _apply_common_loader_dials(
                p, attention_backend, quality_enhance, quality,
                sparse_attn, sol_version, sol_tau, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup)
            _arm_session_caches(mm, step_cache, block_cache)
            if mm is not None and norm_refine and hasattr(mm, "set_refine_options"):
                mm.set_refine_options(
                    refine_step_pct=norm_refine.get("refine_step_pct"),
                    refine_algo=norm_refine.get("refine_algo"),
                    refine_step_anchor=norm_refine.get("refine_step_anchor"),
                )
            return p, mm

    class QuantFuncLTXLoader(_QuantFuncLoaderBase):
        """LTX-2.5 joint audio+video loader."""

        QF_FAMILY = "ltx2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc LTX-2 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("ltx2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_ON_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc LTX-2 model (video with sound) for ComfyUI's standard samplers - use it in place "
            "of the usual diffusion-model loader. For image-to-video, add the official LTXVImgToVideoInplace node on "
            "the latent input. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None,
                 attention_backend="auto", sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None, sol_enabled=None,
                 sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                step_cache=step_cache, block_cache=block_cache, parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncKrea2Loader(_QuantFuncLoaderBase):
        """Krea-2 Turbo image t2i loader."""

        QF_FAMILY = "krea2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc Krea-2 Turbo model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("krea2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = ("Loads a QuantFunc Krea-2 Turbo model (text-to-image) for ComfyUI's standard samplers - use it in "
                       "place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                step_cache=step_cache, block_cache=block_cache, parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncQwenImage21Loader(_QuantFuncLoaderBase):
        """Qwen-Image-2.1 (text-to-image + reference edit) loader."""

        QF_FAMILY = "qwenimage21"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc Qwen-Image-2.1 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("qwenimage21"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc Qwen-Image-2.1 model for ComfyUI's standard samplers: text-to-image, and image "
            "editing with TextEncodeQwenImage21 reference images (plus its VAE). Transparent images: VAE Decode + "
            "Save Image keep the transparency. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncH3Loader(_QuantFuncLoaderBase):
        """MiniMax-H3 joint audio+video loader."""

        QF_FAMILY = "minimax-h3"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc MiniMax-H3 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("minimax-h3"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_ON_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "audio_enhance": _AUDIO_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = ("Loads a QuantFunc MiniMax-H3 model (video with sound) for ComfyUI's standard samplers - use it in "
                       "place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None,
                 attention_backend="auto", sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, audio_enhance=False,
                 refs_speedup=False, pinned_memory=False, quality=None, sol_tau=None, sol_version=None, sol_enabled=None,
                 sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            audio_enhance = _coerce_bool_switch(audio_enhance, False, "audio_enhance")
            p, mm = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            if mm is not None and hasattr(mm, "set_audio_enhance"):
                mm.set_audio_enhance(audio_enhance)
            return (p,)

    class QuantFuncH3ImageLoader(_QuantFuncLoaderBase):
        """MiniMax-H3-Image (text-to-image + reference edit) loader."""

        QF_FAMILY = "minimax-h3-image"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc MiniMax-H3-Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("minimax-h3-image"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc MiniMax-H3-Image model (text-to-image and picture-guided image editing) for "
            "ComfyUI's standard samplers - use it in place of the usual diffusion-model loader. Wire "
            "MiniMaxH3ImageConditioning with euler / simple. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncMOSSImageLoader(_QuantFuncLoaderBase):
        """MOSS-Image (text-to-image + edit + control) loader."""

        QF_FAMILY = "moss-image"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc MOSS-Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("moss-image"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_MOSS_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_MOSS_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc MOSS-Image model (text-to-image, reference image editing, and control adapter) for "
            "ComfyUI's standard samplers - use it in place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=5.0, refine_algo="int8convrot", refine_step_anchor="first"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncFlux2Loader(_QuantFuncLoaderBase):
        """FLUX.2 (Klein 4B/9B & Dev 32B) loader."""

        QF_FAMILY = "flux2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc FLUX.2 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("flux2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc FLUX.2 model (Klein 4B/9B and Dev 32B text-to-image and multi-reference editing) "
            "for ComfyUI's standard samplers - use it in place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncFlux3Loader(_QuantFuncLoaderBase):
        """FLUX.3 Image (5.6B Base & Distilled) loader."""

        QF_FAMILY = "flux3"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc FLUX.3 Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("flux3"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc FLUX.3 Image model (Base and Distilled text-to-image and reference editing) "
            "for ComfyUI's standard samplers - use it in place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncQwenImageLoader(_QuantFuncLoaderBase):
        """Qwen-Image / Qwen-Image-Edit (60L) loader."""

        QF_FAMILY = "qwen-image"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc Qwen-Image (60L) model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("qwen-image"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc Qwen-Image / Qwen-Image-Edit (60-layer) model (text-to-image, 2509/2511 editing, "
            "and layered RGBA) for ComfyUI's standard samplers - use it in place of the usual diffusion-model loader. "
            + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncWan22Loader(_QuantFuncLoaderBase):
        """Wan 2.2 (A14B T2V/I2V & TI2V-5B) video loader."""

        QF_FAMILY = "wan"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc Wan 2.2 model file in models/diffusion_models (Wan 2.2 only; Wan 2.1 is not supported)."}),
            }, "optional": {
                "model_config": _model_config_input("wan"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_ON_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc Wan 2.2 video model (A14B T2V/I2V High/Low experts and TI2V-5B; Wan 2.1 is not "
            "supported) for ComfyUI's standard samplers - use it in place of the usual diffusion-model loader. "
            + _COMMON_LIMITS)

        def load(self, transformer, model_config=None,
                 attention_backend="auto", sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None, sol_enabled=None,
                 sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                step_cache=step_cache, block_cache=block_cache, parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncIdeogram46Loader(_QuantFuncLoaderBase):
        """Ideogram 4.6 dev image generation and multi-reference editing loader."""

        QF_FAMILY = "ideogram46"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc Ideogram 4.6 dev model file in models/diffusion_models (4.6 dev only; 4.0 is not supported)."}),
            }, "optional": {
                "model_config": _model_config_input("ideogram46"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc Ideogram 4.6 dev model (text-to-image and multi-reference editing; Ideogram 4.0 is "
            "not supported) for ComfyUI's standard samplers - pair with QuantFunc Ideogram 4.6 Scheduler. "
            + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncZImageLoader(_QuantFuncLoaderBase):
        """Z-Image (Turbo / Base / Omni) loader."""

        QF_FAMILY = "zimage"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc Z-Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("zimage"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc Z-Image model (Turbo, Base, and Omni reference editing) for ComfyUI's standard "
            "samplers - use it in place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncFibo2Loader(_QuantFuncLoaderBase):
        """FIBO 2.0 (Dev & Edit-Turbo) loader."""

        QF_FAMILY = "fibo2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_transformer_choices(),
                                {"tooltip": "The QuantFunc FIBO 2.0 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("fibo2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_step_pct": _REFINE_STEP_PCT_INPUT,
                "refine_algo": _REFINE_ALGO_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc FIBO 2.0 model (Dev and Edit-Turbo structured text-to-image and multi-reference "
            "editing) for ComfyUI's standard samplers - use it in place of the usual diffusion-model loader. "
            + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, refs_speedup=False, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_step_pct=0.0, refine_algo="int8convrot", refine_step_anchor="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_step_pct=refine_step_pct, refine_algo=refine_algo, refine_step_anchor=refine_step_anchor)
            return (p,)

    class QuantFuncNativeLoRA:
        """Unified in-place LoRA stacker via qf_xfm_set_loras (no rebuild)."""

        @classmethod
        def INPUT_TYPES(cls):
            return {
                "required": {
                    "model": ("MODEL",),
                    "lora_name": (_lora_choices(),),
                    "strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                },
                "optional": {
                    "scope": (
                        ["auto", "all", "ref_visual_only", "ref_audio_only"],
                        {
                            "default": "auto",
                            "tooltip": "Modules receiving this LoRA: auto follows the default session routing; ref_visual_only restricts updates to reference image/video keys and values; ref_audio_only restricts updates to reference audio keys and values on MiniMax-H3.",
                        },
                    ),
                },
            }

        RETURN_TYPES = ("MODEL",)
        FUNCTION = "apply"
        CATEGORY = "model/loaders"
        DESCRIPTION = (
            "Applies a LoRA to a QuantFunc model with instant in-place hot-swap (no model reload; "
            "connect after a QuantFunc loader and chain several to stack them).")

        @staticmethod
        def _read_lora_header_safe(path):
            """Read and validate safetensors header with 128 MiB cap, fstat bounds, and dict[str, str] metadata."""
            import json as _json  # noqa: PLC0415
            import os as _os  # noqa: PLC0415
            import struct as _struct  # noqa: PLC0415
            max_bytes = globals().get("_MAX_LORA_HEADER_BYTES", 128 * 1024 * 1024)
            with open(path, "rb") as f:
                st = _os.fstat(f.fileno())
                if st.st_size < 8:
                    raise ValueError(f"file too small for safetensors header ({st.st_size} bytes)")
                raw_len = f.read(8)
                if len(raw_len) != 8:
                    raise ValueError("truncated safetensors header length prefix")
                n = _struct.unpack("<Q", raw_len)[0]
                if n == 0 or n > max_bytes:
                    raise ValueError(f"implausible safetensors header size ({n} bytes)")
                if n > st.st_size - 8:
                    raise ValueError(f"safetensors header length ({n}) exceeds file size ({st.st_size})")
                hdr = f.read(n)
                if len(hdr) != n:
                    raise ValueError(f"truncated safetensors header (read {len(hdr)} of {n} bytes)")
            parsed = _json.loads(hdr.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError(f"safetensors header must be a JSON object, got {type(parsed).__name__}")
            raw_meta = parsed.get("__metadata__")
            if raw_meta is None:
                meta = {}
            elif isinstance(raw_meta, dict) and all(
                isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
            ):
                meta = raw_meta
            else:
                raise ValueError("safetensors __metadata__ must be a dict[str, str]")
            keys = [k for k in parsed if k != "__metadata__"]
            return keys, meta

        @classmethod
        def _preflight_lora_compatibility(cls, path, model):
            """Non-crashing header preflight warning on malformed headers or family/trunk mismatches."""
            import os as _os  # noqa: PLC0415
            lg = globals().get("_log")
            bname = _os.path.basename(str(path))
            warnings_out = []

            def _warn(msg, *args):
                formatted = msg % args if args else msg
                warnings_out.append(formatted)
                if lg is not None:
                    lg.warning(formatted)

            try:
                _keys, meta = cls._read_lora_header_safe(path)
            except Exception as exc:  # noqa: BLE001
                _warn("[qf_native] QuantFuncNativeLoRA: header preflight skipped for '%s': %s", bname, exc)
                return warnings_out

            sig = getattr(getattr(model, "model", None), "_qf_loader_sig", None)
            if not (isinstance(sig, tuple) and len(sig) >= 2):
                return warnings_out
            model_family = str(sig[0] or "").lower()
            xfm_name = str(sig[1] or "").lower()

            family_fields = " ".join(
                meta.get(k, "")
                for k in ("ss_base_model_version", "base_model", "target_format", "modelspec.architecture")
            ).lower()
            lora_families = set()
            if any(tok in family_fields for tok in ("minimax-h3-image", "minimax_h3_image", "minimaxh3image")):
                lora_families.add("minimax-h3-image")
            elif any(tok in family_fields for tok in ("minimax-h3", "minimax_h3", "minimaxh3")):
                lora_families.add("minimax-h3")
            if any(tok in family_fields for tok in ("ltx2", "ltx-2", "ltx_2", "ltxv")):
                lora_families.add("ltx2")
            if any(tok in family_fields for tok in ("qwen-image-2.1", "qwen_image_2.1", "qwen-image-21", "qwen_image_21", "qwenimage21")):
                lora_families.add("qwenimage21")
            elif any(tok in family_fields for tok in ("qwen-image", "qwen_image", "qwenimage")):
                lora_families.add("qwen-image")
            if any(tok in family_fields for tok in ("krea2", "krea-2", "krea_2")):
                lora_families.add("krea2")
            if any(tok in family_fields for tok in ("moss-image", "moss_image", "mossimage")):
                lora_families.add("moss-image")
            if any(tok in family_fields for tok in ("flux3", "flux-3", "flux_3")):
                lora_families.add("flux3")
            elif any(tok in family_fields for tok in ("flux2", "flux-2", "flux_2")):
                lora_families.add("flux2")
            if any(tok in family_fields for tok in ("wan2.2", "wan-2.2", "wan_2.2", "wan22", "wan-22", "wan_22")):
                lora_families.add("wan")
            if any(tok in family_fields for tok in ("ideogram-4.6", "ideogram_4.6", "ideogram4.6", "ideogram46")):
                lora_families.add("ideogram46")
            if any(tok in family_fields for tok in ("z-image", "z_image", "zimage")):
                lora_families.add("zimage")
            if any(tok in family_fields for tok in ("fibo2", "fibo-2", "fibo_2")):
                lora_families.add("fibo2")
            if model_family and lora_families and model_family not in lora_families:
                _warn(
                    "[qf_native] QuantFuncNativeLoRA: model family mismatch - LoRA '%s' metadata targets %s, "
                    "but base model family is '%s'.",
                    bname, "/".join(sorted(lora_families)), model_family,
                )

            if model_family == "minimax-h3" or any(tok in xfm_name for tok in ("fl2va", "ref2va", "fl2av", "ref2av")):
                _REF_TOKS = ("ref2va", "ref2av", "transformer_ref", "ref2v_")
                _FL_TOKS = ("fl2va", "fl2av", "fl2v_")
                bname_l = bname.lower()
                bname_ref2va = any(tok in bname_l for tok in _REF_TOKS)
                bname_fl2va = any(tok in bname_l for tok in _FL_TOKS)
                trunk_fields = " ".join(
                    (
                        meta.get("source_file", ""),
                        meta.get("ss_h3_training_mode", ""),
                        meta.get("ss_sd_model_name", ""),
                        meta.get("base_model", ""),
                        meta.get("qf_lora_trunk", ""),
                        meta.get("trunk", ""),
                        bname,
                    )
                ).lower()
                # Unambiguous filename trunk overrides copy-pasted upstream base_model metadata.
                if bname_ref2va != bname_fl2va:
                    lora_ref2va, lora_fl2va = bname_ref2va, bname_fl2va
                else:
                    lora_ref2va = any(tok in trunk_fields for tok in _REF_TOKS)
                    lora_fl2va = any(tok in trunk_fields for tok in _FL_TOKS)
                lora_is_flex = any(
                    tok in trunk_fields for tok in ("flex_ref2av", "flex_fl2av", "flex_ref2va", "flex_fl2va")
                )
                base_ref2va = ("ref2va" in xfm_name or "ref2av" in xfm_name)
                base_fl2va = ("fl2va" in xfm_name or "fl2av" in xfm_name)
                base_distilled = any(tok in xfm_name for tok in ("4step", "8step", "turbo", "r128"))
                if lora_ref2va and not lora_fl2va and base_fl2va and not base_ref2va:
                    _warn(
                        "[qf_native] QuantFuncNativeLoRA: trunk mismatch - LoRA '%s' targets Ref2VA trunk, "
                        "but base transformer '%s' is FL2VA; output quality may degrade.",
                        bname, xfm_name,
                    )
                elif lora_fl2va and not lora_ref2va and base_ref2va and not base_fl2va:
                    _warn(
                        "[qf_native] QuantFuncNativeLoRA: trunk mismatch - LoRA '%s' targets FL2VA trunk, "
                        "but base transformer '%s' is Ref2VA; output quality may degrade.",
                        bname, xfm_name,
                    )
                if lora_is_flex and base_distilled:
                    _warn(
                        "[qf_native] QuantFuncNativeLoRA: trunk mismatch - Flex LoRA '%s' targets an un-distilled "
                        "base checkpoint, but base transformer '%s' appears distilled.",
                        bname, xfm_name,
                    )
            return warnings_out

        @classmethod
        def _refuse_foreign_lora_format(cls, path):
            try:
                keys, _meta = cls._read_lora_header_safe(path)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"QuantFuncNativeLoRA: cannot read '{path}' as safetensors ({e!r})")
            conv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "qf_lora_convert.py")
            for kind, marks in (("LyCORIS (LoHa/LoKr)", (".hada_", ".lokr_")),
                                ("DoRA", (".dora_scale", "lora_magnitude_vector")),
                                ("OFT/BOFT", (".oft_", ".boft_"))):
                if any(m in k for k in keys for m in marks):
                    raise RuntimeError(
                        f"QuantFuncNativeLoRA: this is {'an' if kind[0] in 'AEIOU' else 'a'} {kind} file, "
                        "which is not supported - merge/re-export to a standard (A,B) LoRA first.")
            if any(k.startswith(("lora_unet_", "lora_transformer_", "lora_te_", "lora_te1_", "lora_te2_"))
                   for k in keys):
                raise RuntimeError(
                    "QuantFuncNativeLoRA: kohya/ai-toolkit-format LoRA detected. Convert once with:\n"
                    f"  python3 {conv} --in '{path}' --out '<same-dir>/<name>-diff.safetensors'\n"
                    "then pick the converted file in this node.")
            if not any(".lora_A." in k or ".lora_B." in k or ".lora_down." in k or ".lora_up." in k for k in keys):
                raise RuntimeError(
                    "QuantFuncNativeLoRA: no recognizable LoRA keys (lora_A/lora_B/lora_down/lora_up) in this file. "
                    f"If it is a LoRA, convert it: python3 {conv} --in ... --out ...")

        def apply(self, model, lora_name, strength, scope="auto"):
            if scope not in ("auto", "all", "ref_visual_only", "ref_audio_only"):
                raise ValueError(
                    f"QuantFuncNativeLoRA: invalid scope {scope!r} "
                    "(expected 'auto', 'all', 'ref_visual_only', or 'ref_audio_only')."
                )
            rebuild = qfmp.rebuild_of(model)
            if rebuild is None:
                raise RuntimeError(
                    "QuantFuncNativeLoRA: this MODEL is not a QuantFunc native model - wire it "
                    "downstream of a QuantFunc loader.")
            path = _resolve_lora(lora_name)
            try:
                self._refuse_foreign_lora_format(path)
            except RuntimeError:
                qfmp.warn_lora_not_loaded()
                raise
            self._preflight_lora_compatibility(path, model)
            stack = qfmp.lora_stack_of(model)
            entry = {"path": path, "scale": float(strength)}
            if scope != "auto":
                entry["scope"] = scope
            stack.append(entry)
            rebuilt = rebuild(stack)
            return (rebuilt.adopt_comfy_state_from(model),)

    from . import qf_h3_latent_upscaler as qfh3up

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
                            "Optional MiniMax-H3 2D neural latent upscaler checkpoint in models/latent_upscale_models/ "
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
            "using either a 2D neural latent upscaler from models/latent_upscale_models/ or classic latent interpolation."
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
                video = qfh3up.upscale_video_latent(video, out_h // px, out_w // px, model_path, sharpness=sharp,
                                                     parallel_config=parallel_config)
                out["qf_neural_upscaled"] = True
            out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
            return (out, out_w, out_h)

    from .qf_h3_flex_scheduler import QuantFuncH3FlexScheduler
    from .qf_h3_progressive_sampler import QuantFuncH3ProgressiveSampler
    from .qf_face_detect import QuantFuncFaceDetect
    from .qf_region_refine import QuantFuncRegionRefine
    from .qf_h3_vae import QuantFuncH3VAE
    from .qf_fast_vae import QuantFuncFastVAE
    from .qf_ideogram46_modelpatcher import QuantFuncIdeogram46Scheduler
    from .qf_video_resolution import QuantFuncVideoResolution
    from .qf_cond_select import QuantFuncConditionSelect
    from .qf_multigpu import QuantFuncMultiGPUConfig
    from .qf_pssr import QuantFuncPSSRLoader, QuantFuncPSSRUpscale
    from .qf_openh3_regenerate import QuantFuncOpenH3Regenerate
    from .qf_vsr_seedvr2 import QuantFuncSeedVR2Loader, QuantFuncSeedVR2Upscale
    from .qf_vsr_relayvsr import QuantFuncRelayVSRLoader, QuantFuncRelayVSRUpscale
    from .qf_vsr_flashvsr import QuantFuncFlashVSRLoader, QuantFuncFlashVSRUpscale
    from .qf_fast_clip import QuantFuncFastCLIP

    NODE_CLASS_MAPPINGS.update({
        "QuantFuncLTXLoader": QuantFuncLTXLoader,
        "QuantFuncH3Loader": QuantFuncH3Loader,
        "QuantFuncH3ImageLoader": QuantFuncH3ImageLoader,
        "QuantFuncMOSSImageLoader": QuantFuncMOSSImageLoader,
        "QuantFuncKrea2Loader": QuantFuncKrea2Loader,
        "QuantFuncQwenImage21Loader": QuantFuncQwenImage21Loader,
        "QuantFuncFlux2Loader": QuantFuncFlux2Loader,
        "QuantFuncFlux3Loader": QuantFuncFlux3Loader,
        "QuantFuncQwenImageLoader": QuantFuncQwenImageLoader,
        "QuantFuncWan22Loader": QuantFuncWan22Loader,
        "QuantFuncIdeogram46Loader": QuantFuncIdeogram46Loader,
        "QuantFuncZImageLoader": QuantFuncZImageLoader,
        "QuantFuncFibo2Loader": QuantFuncFibo2Loader,
        "QuantFuncNativeLoRA": QuantFuncNativeLoRA,
        "QuantFuncConditionSelect": QuantFuncConditionSelect,
        "QuantFuncMultiGPUConfig": QuantFuncMultiGPUConfig,
        "QuantFuncH3LatentUpscale": QuantFuncH3LatentUpscale,
        "QuantFuncH3FlexScheduler": QuantFuncH3FlexScheduler,
        "QuantFuncH3ProgressiveSampler": QuantFuncH3ProgressiveSampler,
        "QuantFuncFaceDetect": QuantFuncFaceDetect,
        "QuantFuncRegionRefine": QuantFuncRegionRefine,
        "QuantFuncIdeogram46Scheduler": QuantFuncIdeogram46Scheduler,
        "QuantFuncH3VAE": QuantFuncH3VAE,
        "QuantFuncFastVAE": QuantFuncFastVAE,
        "QuantFuncVideoResolution": QuantFuncVideoResolution,
        "QuantFuncPSSRLoader": QuantFuncPSSRLoader,
        "QuantFuncPSSRUpscale": QuantFuncPSSRUpscale,
        "QuantFuncOpenH3Regenerate": QuantFuncOpenH3Regenerate,
        "QuantFuncSeedVR2Loader": QuantFuncSeedVR2Loader,
        "QuantFuncSeedVR2Upscale": QuantFuncSeedVR2Upscale,
        "QuantFuncRelayVSRLoader": QuantFuncRelayVSRLoader,
        "QuantFuncRelayVSRUpscale": QuantFuncRelayVSRUpscale,
        "QuantFuncFlashVSRLoader": QuantFuncFlashVSRLoader,
        "QuantFuncFlashVSRUpscale": QuantFuncFlashVSRUpscale,
        "QuantFuncFastCLIP": QuantFuncFastCLIP,
    })
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "QuantFuncLTXLoader": "QuantFunc LTX-2 Loader",
        "QuantFuncH3Loader": "QuantFunc MiniMax-H3 Loader",
        "QuantFuncH3ImageLoader": "QuantFunc MiniMax-H3-Image Loader",
        "QuantFuncMOSSImageLoader": "QuantFunc MOSS-Image Loader",
        "QuantFuncKrea2Loader": "QuantFunc Krea-2 Loader",
        "QuantFuncQwenImage21Loader": "QuantFunc Qwen-Image-2.1 Loader",
        "QuantFuncFlux2Loader": "QuantFunc FLUX.2 Loader",
        "QuantFuncFlux3Loader": "QuantFunc FLUX.3 Loader",
        "QuantFuncQwenImageLoader": "QuantFunc Qwen-Image Loader",
        "QuantFuncWan22Loader": "QuantFunc Wan 2.2 Loader",
        "QuantFuncIdeogram46Loader": "QuantFunc Ideogram 4.6 Loader",
        "QuantFuncZImageLoader": "QuantFunc Z-Image Loader",
        "QuantFuncFibo2Loader": "QuantFunc FIBO-2.0 Loader",
        "QuantFuncNativeLoRA": qfmp.NATIVE_LORA_NODE,
        "QuantFuncConditionSelect": "QuantFunc Condition Select",
        "QuantFuncMultiGPUConfig": "QuantFunc Multi-GPU Config",
        "QuantFuncH3LatentUpscale": "QuantFunc MiniMax-H3 Latent Upscale",
        "QuantFuncH3FlexScheduler": "QuantFunc MiniMax-H3 Flex Scheduler",
        "QuantFuncH3ProgressiveSampler": "QuantFunc MiniMax-H3 Progressive Sampler",
        "QuantFuncFaceDetect": "QuantFunc Face Detect (Region Track)",
        "QuantFuncRegionRefine": "QuantFunc Region Refine (Face / Region)",
        "QuantFuncIdeogram46Scheduler": "QuantFunc Ideogram 4.6 Scheduler",
        "QuantFuncH3VAE": "QuantFunc Fast VAE",
        "QuantFuncFastVAE": "QuantFunc Universal Fast VAE",
        "QuantFuncVideoResolution": "QuantFunc Video Resolution",
        "QuantFuncPSSRLoader": "QuantFunc PSSR Loader",
        "QuantFuncPSSRUpscale": "QuantFunc PSSR Video Upscale",
        "QuantFuncOpenH3Regenerate": "QuantFunc Open-H3 Regenerate (2K / 4K)",
        "QuantFuncSeedVR2Loader": "QuantFunc SeedVR2 Loader",
        "QuantFuncSeedVR2Upscale": "QuantFunc SeedVR2 Upscale",
        "QuantFuncRelayVSRLoader": "QuantFunc RelayVSR Loader",
        "QuantFuncRelayVSRUpscale": "QuantFunc RelayVSR Upscale",
        "QuantFuncFlashVSRLoader": "QuantFunc FlashVSR Loader",
        "QuantFuncFlashVSRUpscale": "QuantFunc FlashVSR Upscale",
        "QuantFuncFastCLIP": "QuantFunc Fast CLIP",
    })

    try:
        from .qf_h3_conditioning import QuantFuncH3ImageToVideoStage2, QuantFuncH3ReferenceToVideoStage2
        NODE_CLASS_MAPPINGS.update({
            "QuantFuncH3ImageToVideoStage2": QuantFuncH3ImageToVideoStage2,
            "QuantFuncH3ReferenceToVideoStage2": QuantFuncH3ReferenceToVideoStage2,
        })
    except ImportError as _h3_cond_exc:
        _log.warning("[qf_native] H3 Stage 2 conditioning unavailable: %s", ascii(_h3_cond_exc))

    try:
        import importlib.util as _ilu
        _rc_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "reject_list_completeness.py")
        _spec = _ilu.spec_from_file_location("qf_native_reject_list_completeness", _rc_path)
        _rc = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_rc)
        _rc.warn_if_stale(comfy_root=os.path.dirname(os.path.dirname(comfy.model_management.__file__)))
    except Exception as _rc_exc:  # noqa: BLE001
        _log.debug("[qf_native] reject-list self-check skipped: %s", ascii(_rc_exc))

    def _serve_api_key_route():
        srv = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
        if srv is not None:
            qf_api_key.register_route(
                srv.routes,
                _resolve_keyfile,
                device_id_getter=getattr(qfe, "probe_machine_gpu_uuid", None),
            )

    try:
        _serve_api_key_route()
    except Exception as _qf_route_exc:  # noqa: BLE001
        _log.warning("[qf_native] API key route not added: %s", ascii(_qf_route_exc))

    try:
        qfe.announce_device_id()
    except Exception as _qf_dev_exc:  # noqa: BLE001
        _log.debug("[qf_native] device ID announcement skipped: %s", ascii(_qf_dev_exc))

if _IMPORT_OK:
    try:
        _install_host_ram_release()
    except Exception as _qf_hr_exc:  # noqa: BLE001
        _log.warning("[qf_native] host-RAM release hook not installed: %s", ascii(_qf_hr_exc))
    try:
        _install_vram_lifecycle_hooks()
    except Exception as _qf_vl_exc:  # noqa: BLE001
        _log.warning("[qf_native] VRAM lifecycle hooks not installed: %s", ascii(_qf_vl_exc))
    try:
        from . import qf_image_cas as _qf_image_cas
        qfe.logger(_qf_image_cas.__name__)
        _qf_image_cas.install()
    except Exception as _qf_cas_exc:  # noqa: BLE001
        _log.warning("[qf_native] MiniMax-H3 post-decode CAS not installed: %s", ascii(_qf_cas_exc))
    try:
        from . import qf_cond_select as _qf_cond_select
        from . import qf_cond_select_audio as _qf_cond_select_audio
        qfe.logger(_qf_cond_select.__name__)
        qfe.logger(_qf_cond_select_audio.__name__)
        _qf_cond_select.install_vae_provenance_hook()
    except Exception as _qf_cs_hook_exc:  # noqa: BLE001
        _log.warning("[qf_native] VAE provenance hook not installed: %s", ascii(_qf_cs_hook_exc))

try:
    from . import qf_ltx_ancestral_audio_fix as _qf_ltx_afix
    qfe.logger(_qf_ltx_afix.__name__)
    _qf_ltx_afix.install(guard=qfe.console_safe_errors)
except Exception as _qf_ltx_afix_exc:  # noqa: BLE001
    _log.warning("[qf_native] LTX-2.5 AV audio fix not installed: %s", ascii(_qf_ltx_afix_exc))

try:
    from . import qf_engine as _qf_ll_engine
    from .qf_log_level import add_log_level_input as _qf_add_log_level
    for _qf_name, _qf_cls in list(NODE_CLASS_MAPPINGS.items()):
        if _qf_name.startswith("QuantFunc") and _qf_name.endswith("Loader"):
            qf_api_key.add_api_key_input(_qf_cls, qfmp.LOADER_API_KEY)
            _qf_add_log_level(_qf_cls, _qf_ll_engine.set_log_level)
except Exception as _qf_ll_exc:  # noqa: BLE001
    _log.warning("[qf_native] hidden loader inputs (api_key, log_level) not attached: %s", ascii(_qf_ll_exc))

if qfe is not None:
    qfe.console_safe_nodes(NODE_CLASS_MAPPINGS)
