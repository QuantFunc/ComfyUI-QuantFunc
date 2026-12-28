"""L4 QuantFunc DiT model loader nodes (all 14 families) and family registry."""
import importlib
import inspect
import json
import math
import os
import sys

from .. import _facade as _qf_fac_n
from . import utility_nodes as _util

_MULTIMODAL_VLM_FAMILIES = frozenset({
    "minimax-h3",
    "minimax-h3-image",
    "qwen-image",
    "qwenimage21",
    "moss-image",
    "ideogram46",
    "fibo2",
    "flux3",
    "krea2",
})

if _util._IMPORT_OK:
    _FAMILY_MODULES = (
        "qf_ltx_modelpatcher", "qf_h3_modelpatcher", "qf_krea2_modelpatcher",
        "qf_qwenimage21_modelpatcher", "qf_h3_image_modelpatcher", "qf_moss_modelpatcher",
        "qf_flux2_modelpatcher", "qf_flux3_modelpatcher", "qf_qwen_image_modelpatcher",
        "qf_wan_modelpatcher", "qf_scail2_modelpatcher", "qf_ideogram46_modelpatcher",
        "qf_zimage_modelpatcher", "qf_fibo2_modelpatcher",
    )
    _FAMILY_BUILDERS = {}
    _FAMILY_MATCHERS = []

    def _register_families():
        import importlib
        deps = {
            "get_engine": _util._get_engine,
            "bind_pipeline_model": _util._bind_pipeline_model,
            "read_auth": _util._read_auth,
            "peek_engine": _util._peek_engine,
            "estimate_engine": _util._estimate_engine,
            "recipe_key": _util._canonical_recipe_key,
            "retire_engine": lambda ckey, real, req, destroy=True: _util._retire_handle(
                ckey, real, req, keep_binding=False, reason="unload_all_models", destroy=destroy
            ),
        }
        for mod_name in _FAMILY_MODULES:
            try:
                mod = _qf_fac_n.import_root_module(mod_name, __name__)
                _FAMILY_BUILDERS[mod.FAMILY] = mod.register(deps)
                _FAMILY_MATCHERS.append((mod.FAMILY, mod.matches))
            except Exception as exc:  # noqa: BLE001
                _util._log.warning("[qf_native] family module %s not registered: %s", mod_name, ascii(exc))

    _register_families()

    _qmg = _qf_fac_n.import_root_module("qf_multigpu", __name__)

    def _gpu_devices_input():
        return _qmg.gpu_devices_input(tooltip=_qmg.GPU_DEVICES_DIT_TOOLTIP)

    def _read_bundle_num_heads(bundle_dir):
        if not bundle_dir:
            return None
        cfg_path = os.path.join(bundle_dir, "transformer", "config.json")
        try:
            with open(cfg_path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(data, dict):
            return None
        for key in ("num_attention_heads", "num_heads", "n_heads"):
            val = data.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return int(val)
        return None

    def _run_family_load(expect_family, transformer1, model_config=None, pinned_memory=False, parallel_config=None,
                         weight_bit_mode="auto", gpu_devices="auto", supports_stage_split_odd_world=False):
        sig = _util._loader_sig(expect_family, transformer1, model_config, pinned_memory)
        if model_config is None:
            model_config = _util._family_preset(expect_family)
        else:
            shipped = _util._shipped_presets(expect_family)
            if model_config not in shipped:
                _util._raise_if_a_manifest_is_unreadable(expect_family)
                raise RuntimeError(
                    f"qf_native: this workflow was saved with model_config {model_config!r}, which is not a "
                    f"{expect_family} model config of this plugin (it ships: {', '.join(shipped) or 'none'}).")
        bundle_dir, manifest = _util._load_model_config(model_config)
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
        xfm1 = _util._resolve_transformer(transformer1)
        # Opportunistically warm-load the engine DLL before Tier-1 #95 preflight / LTX connector discovery
        # so cold-start loads use live #95 introspection instead of silently skipping Tier-1.
        preflight_lib = None
        _qfe_mod = getattr(_util, "qfe", None)
        if getattr(_qfe_mod, "_LIB", None) is not None:
            preflight_lib = _qfe_mod._LIB
        elif callable(getattr(_qfe_mod, "has_ready_so", None)):
            try:
                if _qfe_mod.has_ready_so():
                    preflight_lib = _qfe_mod.load_lib()
            except Exception:  # noqa: BLE001
                preflight_lib = None
        from ..introspection.safetensors_header import name_matches_hints, verify_checkpoint_header_for_family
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
                lib=preflight_lib,
            )
        eff_par = _qmg.resolve_loader_parallel_config(
            parallel_config,
            gpu_devices,
            log_fn=_util._log.warning,
        )
        if eff_par is not None:
            eff_devs = eff_par.get("devices") or []
            world = len(eff_devs)
            if world >= 2:
                if supports_stage_split_odd_world and eff_par.get("strategy", "auto") == "auto":
                    num_heads = _read_bundle_num_heads(bundle_dir)
                    if num_heads is not None:
                        if num_heads % world != 0:
                            eff_par = {**eff_par, "strategy": "stage_split"}
                            _util._log.warning(
                                "[QuantFunc] Selected %dx GPUs on %s; auto-selecting stage_split for parallel execution.",
                                world,
                                family,
                            )
                    elif world >= 3 and (world & (world - 1)) != 0:
                        eff_par = {**eff_par, "strategy": "stage_split"}
                        _util._log.warning(
                            "[QuantFunc] Selected %dx GPUs on %s (config head count unavailable); "
                            "auto-selecting stage_split for parallel execution.",
                            world,
                            family,
                        )
                elif not supports_stage_split_odd_world and world >= 3:
                    _util._log.warning(
                        "[QuantFunc] Model family %s currently accelerates up to 2 GPUs in parallel; "
                        "with %dx selected, extra GPUs will not speed up inference and execution runs "
                        "safely on primary GPU %d.",
                        family,
                        world,
                        int(eff_devs[0]),
                    )
        token = _util.qfmp.LOADER_SIG.set(sig)
        par_cv = getattr(_util.qfmp, "LOADER_PARALLEL_CONFIG", None)
        par_token = par_cv.set(eff_par) if par_cv is not None else None
        try:
            try:
                res = builder(
                    transformer1_path=xfm1,
                    bundle_dir=bundle_dir,
                    pinned_memory=bool(pinned_memory),
                    weight_bit_mode=weight_bit_mode,
                )
            except TypeError:
                res = builder(transformer1_path=xfm1, bundle_dir=bundle_dir, pinned_memory=bool(pinned_memory))
        finally:
            if par_token is not None:
                par_cv.reset(par_token)
            _util.qfmp.LOADER_SIG.reset(token)
        bg_started = False
        try:
            first_item = res[0] if isinstance(res, tuple) and res else res
            mdl = getattr(first_item, "model", None)
            eng = getattr(mdl, "_qf", None) if mdl is not None else None
            start_bg = getattr(eng, "start_bg_preload", None) if eng is not None else None
            if callable(start_bg):
                enc_res_fn = getattr(_qfe_mod, "default_bg_dit_enc_reserve_bytes", None)
                enc_reserve = 0
                if callable(enc_res_fn):
                    try:
                        enc_reserve = int(
                            enc_res_fn(
                                int(getattr(eng, "device_id", 0) or 0),
                                is_multimodal=(family in _MULTIMODAL_VLM_FAMILIES),
                            )
                            or 0
                        )
                    except Exception:  # noqa: BLE001
                        enc_reserve = 0
                try:
                    bg_started = bool(start_bg(enc_reserve_bytes=enc_reserve))
                except TypeError:
                    bg_started = bool(start_bg())
        except Exception:  # noqa: BLE001
            bg_started = False
        if not bg_started:
            pf_fn = getattr(_util, "_start_os_pagecache_prefetch", None)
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

    _PINNED_MEMORY_INPUT = ("BOOLEAN", {"default": False, "tooltip": (
        "OFF (default): the model is kept in ordinary system memory. ON: faster on graphics cards with little VRAM. "
        "When enough RAM is free, the model is kept in locked system memory, which the rest of the PC cannot use while "
        "the model is loaded; on a PC with little RAM this can make the system unstable. "
        "Changing it reloads the model.")})
    _REFINE_STEPS_INPUT = ("INT", {
        "default": 0,
        "min": 0,
        "max": 64,
        "step": 1,
        "tooltip": (
            "Number of generation passes refined for higher accuracy (0 = off). "
            "Higher values improve fine detail at modest runtime cost. Takes effect on the next run."
        ),
    })
    _REFINE_STEPS_H3_INPUT = ("INT", {
        "default": 2,
        "min": 0,
        "max": 64,
        "step": 1,
        "tooltip": (
            "Number of generation passes refined for higher accuracy (2 = default end-anchored refinement; "
            "0 = off). Higher values improve fine detail at modest runtime cost. Takes effect on the next run."
        ),
    })
    _REFINE_STEPS_MOSS_INPUT = ("INT", {
        "default": 1,
        "min": 0,
        "max": 64,
        "step": 1,
        "tooltip": (
            "Number of generation passes refined for higher accuracy (1 = default first-pass refinement; "
            "0 = off). Higher values improve fine detail at modest runtime cost. Takes effect on the next run."
        ),
    })
    _REFINE_STEP_ANCHOR_CHOICES = ["auto", "first", "last", "ends"]
    _REFINE_STEP_ANCHOR_INPUT = (_REFINE_STEP_ANCHOR_CHOICES, {
        "default": "auto",
        "tooltip": (
            "Which end of the run receives higher-accuracy passes: "
            "auto uses the model default, first refines early passes, last refines final passes, "
            "and ends splits refinement across the opening and closing passes (Engine >= 0.0.30). "
            "Takes effect on the next run."
        ),
    })
    _REFINE_STEP_ANCHOR_MOSS_INPUT = (_REFINE_STEP_ANCHOR_CHOICES, {
        "default": "first",
        "tooltip": (
            "Which end of the run receives higher-accuracy passes: "
            "first (default) refines early passes, auto uses the model default, last refines final passes, "
            "and ends splits refinement across the opening and closing passes (Engine >= 0.0.30). "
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
        "refine_step_pct": ("FLOAT", {}),
    }

    def _quality_enhance_on(quality_enhance=None, quality=None):
        return bool(quality_enhance) if quality_enhance is not None else quality == "best_quality"

    def _model_config_input(family):
        presets = _util._shipped_presets(family) or [_util._NO_CFG_HINT]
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

    def _attn_backend_input(choices=None, tooltip=None):
        return (
            _attn_backend_choices() if choices is None else list(choices),
            {
                "default": "auto",
                "tooltip": (
                    "auto (recommended) selects i4xi8 (balances speed and quality). "
                    "Modes trade accuracy for speed (fp16 is reference; i4xi8 balances speed and quality); "
                    "older workflow values map automatically. Takes effect on the next run."
                    if tooltip is None
                    else tooltip
                ),
            },
        )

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

    def _resolve_loader_attn_backend(v, allowed_backends=None, *, reason=""):
        if v is None or (isinstance(v, str) and v == ""):
            raw_is_auto = True
            mapped = "i4xi8"
        elif not isinstance(v, str):
            expected = list(allowed_backends) if allowed_backends is not None else _ATTN_BACKENDS
            raise ValueError(f"qf_native: unsupported attention_backend {v!r}; expected one of {expected}")
        else:
            key = v.strip().lower()
            raw_is_auto = (key == "auto")
            mapped = _ATTN_BACKEND_ALIASES.get(key)
            if mapped is None:
                expected = list(allowed_backends) if allowed_backends is not None else _ATTN_BACKENDS
                raise ValueError(f"qf_native: unsupported attention_backend {v!r}; expected one of {expected}")
        if allowed_backends is not None:
            if raw_is_auto:
                if "auto" in allowed_backends:
                    return "auto"
                detail = f" ({reason})" if reason else ""
                raise ValueError(
                    f"qf_native: unsupported attention_backend {v!r}{detail}; "
                    f"expected one of {list(allowed_backends)}"
                )
            if mapped not in allowed_backends:
                detail = f" ({reason})" if reason else ""
                raise ValueError(
                    f"qf_native: unsupported attention_backend {v!r}{detail}; "
                    f"expected one of {list(allowed_backends)}"
                )
        return mapped

    def _apply_common_loader_dials(patcher, attention_backend, quality_enhance, quality,
                                   sparse_attn, sol_version, sol_tau, sol_enabled, sol_window_enabled,
                                   sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                                   *, refs_speedup=False, allowed_backends=None, reason=""):
        attn = _resolve_loader_attn_backend(attention_backend, allowed_backends, reason=reason)
        sol = _util.qf_sol.from_loader(
            sparse_attn=sparse_attn, sol_version=sol_version, sol_tau=sol_tau, sol_enabled=sol_enabled,
            sol_window_enabled=sol_window_enabled, sol_start_percent=sol_start_percent,
            sol_end_percent=sol_end_percent, sol_min_tokens=sol_min_tokens,
            sol_sink_conditioning=sol_sink_conditioning)
        enhance = _quality_enhance_on(quality_enhance, quality)
        refs_on = _util._coerce_bool_switch(refs_speedup, False, "refs_speedup")
        mm = getattr(patcher, "model", None)
        if mm is None:
            return None
        if hasattr(mm, "set_attn_backend"):
            raw_attn = "" if attention_backend is None else attention_backend.strip().lower()
            if raw_attn in ("", "auto") and getattr(mm, "_PRESERVE_RAW_AUTO_ATTN_BACKEND", False):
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
        _DEFAULT_REFINE_STEPS = 0
        _ALLOWED_ATTN_BACKENDS = None
        _ATTN_BACKEND_RESTRICTION_REASON = ""
        _SUPPORTS_STAGE_SPLIT_ODD_WORLD = False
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
                            refine_steps=None, refine_step_pct=None, refine_step_anchor=None,
                            gpu_devices="auto"):
            try:
                _resolve_loader_attn_backend(
                    attention_backend,
                    cls._ALLOWED_ATTN_BACKENDS,
                    reason=cls._ATTN_BACKEND_RESTRICTION_REASON,
                )
                _validate_cache_thresh("step_cache", step_cache)
                _validate_cache_thresh("block_cache", block_cache)
                _util.qf_sol.from_loader(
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
                _util.qfe.normalize_refine_options(
                    {
                        "refine_steps": refine_steps,
                        "refine_step_pct": refine_step_pct,
                        "refine_step_anchor": refine_step_anchor,
                    }
                )
                _qmg.validate_gpu_devices_input(gpu_devices)
            except ValueError as exc:
                return str(exc)
            return True

        def _load_common(self, transformer, model_config, attention_backend, quality_enhance, quality,
                         pinned_memory, sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                         sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                         *, refs_speedup=False, step_cache=0.0, block_cache=0.0, parallel_config=None,
                         refine_steps=None, refine_step_pct=None, refine_step_anchor=None,
                         gpu_devices="auto"):
            _resolve_loader_attn_backend(
                attention_backend,
                self._ALLOWED_ATTN_BACKENDS,
                reason=self._ATTN_BACKEND_RESTRICTION_REASON,
            )
            step_cache = _validate_cache_thresh("step_cache", step_cache)
            block_cache = _validate_cache_thresh("block_cache", block_cache)
            if refine_steps is None and refine_step_pct is None:
                refine_steps = self._DEFAULT_REFINE_STEPS
            norm_refine = _util.qfe.normalize_refine_options(
                {
                    "refine_steps": refine_steps,
                    "refine_step_pct": refine_step_pct,
                    "refine_step_anchor": refine_step_anchor,
                }
            )
            pinned_memory = _util._coerce_bool_switch(pinned_memory, self._DEFAULT_PINNED_MEMORY, "pinned_memory")
            quality_enhance = _util._coerce_bool_switch(quality_enhance, False, "quality_enhance", allow_none=True)
            refs_speedup = _util._coerce_bool_switch(refs_speedup, False, "refs_speedup")
            p = _run_family_load(
                self.QF_FAMILY,
                transformer,
                model_config,
                pinned_memory,
                parallel_config=parallel_config,
                gpu_devices=gpu_devices,
                supports_stage_split_odd_world=self._SUPPORTS_STAGE_SPLIT_ODD_WORLD,
            )
            mm = _apply_common_loader_dials(
                p, attention_backend, quality_enhance, quality,
                sparse_attn, sol_version, sol_tau, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup,
                allowed_backends=self._ALLOWED_ATTN_BACKENDS,
                reason=self._ATTN_BACKEND_RESTRICTION_REASON)
            _arm_session_caches(mm, step_cache, block_cache)
            if mm is not None and norm_refine and hasattr(mm, "set_refine_options"):
                mm.set_refine_options(
                    refine_steps=norm_refine.get("refine_steps"),
                    refine_step_pct=norm_refine.get("refine_step_pct"),
                    refine_step_anchor=norm_refine.get("refine_step_anchor"),
                )
            return p, mm

    class QuantFuncLTXLoader(_QuantFuncLoaderBase):
        """LTX-2.5 joint audio+video loader."""

        QF_FAMILY = "ltx2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc LTX-2 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("ltx2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_ON_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, refs_speedup=False,
                 gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncKrea2Loader(_QuantFuncLoaderBase):
        """Krea-2 Turbo image t2i loader."""

        QF_FAMILY = "krea2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc Krea-2 Turbo model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("krea2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = ("Loads a QuantFunc Krea-2 Turbo model (text-to-image) for ComfyUI's standard samplers - use it in "
                       "place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None, attention_backend="auto",
                 sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None,
                 sol_enabled=None, sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                step_cache=step_cache, block_cache=block_cache, parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncQwenImage21Loader(_QuantFuncLoaderBase):
        """Qwen-Image-2.1 (text-to-image + reference edit) loader."""

        QF_FAMILY = "qwenimage21"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc Qwen-Image-2.1 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("qwenimage21"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncH3Loader(_QuantFuncLoaderBase):
        """MiniMax-H3 joint audio+video loader."""

        QF_FAMILY = "minimax-h3"
        _DEFAULT_REFINE_STEPS = 2
        _SUPPORTS_STAGE_SPLIT_ODD_WORLD = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc MiniMax-H3 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("minimax-h3"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_ON_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "audio_enhance": _AUDIO_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_H3_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = ("Loads a QuantFunc MiniMax-H3 model (video with sound) for ComfyUI's standard samplers - use it in "
                       "place of the usual diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None,
                 attention_backend="auto", sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, audio_enhance=False,
                 refs_speedup=False, pinned_memory=False, quality=None, sol_tau=None, sol_version=None, sol_enabled=None,
                 sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            audio_enhance = _util._coerce_bool_switch(audio_enhance, False, "audio_enhance")
            p, mm = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            if mm is not None and hasattr(mm, "set_audio_enhance"):
                mm.set_audio_enhance(audio_enhance)
            return (p,)

    class QuantFuncH3ImageLoader(_QuantFuncLoaderBase):
        """MiniMax-H3-Image (text-to-image + reference edit) loader."""

        QF_FAMILY = "minimax-h3-image"
        _DEFAULT_REFINE_STEPS = 0
        _SUPPORTS_STAGE_SPLIT_ODD_WORLD = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc MiniMax-H3-Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("minimax-h3-image"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncMOSSImageLoader(_QuantFuncLoaderBase):
        """MOSS-Image (text-to-image + edit + control) loader."""

        QF_FAMILY = "moss-image"
        _DEFAULT_REFINE_STEPS = 1

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc MOSS-Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("moss-image"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_MOSS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_MOSS_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="first", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncFlux2Loader(_QuantFuncLoaderBase):
        """FLUX.2 (Klein 4B/9B & Dev 32B) loader."""

        QF_FAMILY = "flux2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc FLUX.2 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("flux2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncFlux3Loader(_QuantFuncLoaderBase):
        """FLUX.3 Image (5.6B Base & Distilled) loader."""

        QF_FAMILY = "flux3"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc FLUX.3 Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("flux3"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncQwenImageLoader(_QuantFuncLoaderBase):
        """Qwen-Image / Qwen-Image-Edit (60L) loader."""

        QF_FAMILY = "qwen-image"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc Qwen-Image (60L) model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("qwen-image"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncWan22Loader(_QuantFuncLoaderBase):
        """Wan 2.2 (A14B T2V/I2V & TI2V-5B) video loader."""

        QF_FAMILY = "wan"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc Wan 2.2 model file in models/diffusion_models (Wan 2.2 only; Wan 2.1 is not supported)."}),
            }, "optional": {
                "model_config": _model_config_input("wan"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_ON_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                step_cache=step_cache, block_cache=block_cache, parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncScail2Loader(_QuantFuncLoaderBase):
        """SCAIL-2 (14B animation and character replacement) video loader."""

        QF_FAMILY = "scail2"
        _SUPPORTS_STAGE_SPLIT_ODD_WORLD = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc SCAIL-2 model file in models/diffusion_models (14B animation and character replacement; legacy Preview and Wan 2.1 are not supported)."}),
            }, "optional": {
                "model_config": _model_config_input("scail2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_ON_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
            }, "hidden": dict(_QUALITY_LEGACY_HIDDEN)}

        DESCRIPTION = (
            "Loads a QuantFunc SCAIL-2 video model (14B animation and character replacement with optional pose "
            "guide and reference masks) for ComfyUI's standard samplers - use it in place of the usual "
            "diffusion-model loader. " + _COMMON_LIMITS)

        def load(self, transformer, model_config=None,
                 attention_backend="auto", sparse_attn=None, sol_start_percent=None, sol_end_percent=None,
                 step_cache=0.0, block_cache=0.0, quality_enhance=None, pinned_memory=False,
                 quality=None, sol_tau=None, sol_version=None, sol_enabled=None,
                 sol_window_enabled=None, sol_min_tokens=None, sol_sink_conditioning=None,
                 parallel_config=None,
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                step_cache=step_cache, block_cache=block_cache, parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncIdeogram46Loader(_QuantFuncLoaderBase):
        """Ideogram 4.6 dev image generation and multi-reference editing loader."""

        QF_FAMILY = "ideogram46"
        _ALLOWED_ATTN_BACKENDS = ("auto", "fp16")
        _ATTN_BACKEND_RESTRICTION_REASON = "256-dim heads"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc Ideogram 4.6 dev model file in models/diffusion_models (4.6 dev only; 4.0 is not supported)."}),
            }, "optional": {
                "model_config": _model_config_input("ideogram46"),
                "attention_backend": _attn_backend_input(
                    tooltip=(
                        "auto (recommended) selects reference fp16 attention for Ideogram 4.6. "
                        "Only auto and fp16 are supported on this model; other modes are rejected at validation. "
                        "Takes effect on the next run."
                    )
                ),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncZImageLoader(_QuantFuncLoaderBase):
        """Z-Image (Turbo / Base / Omni) loader."""

        QF_FAMILY = "zimage"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc Z-Image model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("zimage"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

    class QuantFuncFibo2Loader(_QuantFuncLoaderBase):
        """FIBO 2.0 (Dev & Edit-Turbo) loader."""

        QF_FAMILY = "fibo2"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "transformer": (_util._transformer_choices(),
                                {"tooltip": "The QuantFunc FIBO 2.0 model file in models/diffusion_models."}),
            }, "optional": {
                "model_config": _model_config_input("fibo2"),
                "attention_backend": _attn_backend_input(),
                "sparse_attn": _SPARSE_ATTN_OFF_INPUT,
                "step_cache": _STEP_CACHE_INPUT,
                "block_cache": _BLOCK_CACHE_INPUT,
                "parallel_config": _util._PARALLEL_CONFIG_INPUT,
                "quality_enhance": _QUALITY_ENHANCE_INPUT,
                "refs_speedup": _REFS_SPEEDUP_INPUT,
                "pinned_memory": _PINNED_MEMORY_INPUT,
                "refine_steps": _REFINE_STEPS_INPUT,
                "refine_step_anchor": _REFINE_STEP_ANCHOR_INPUT,
                "gpu_devices": _gpu_devices_input(),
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
                 refine_steps=None, refine_step_anchor="auto", refine_step_pct=None, gpu_devices="auto"):
            p, _ = self._load_common(
                transformer, model_config, attention_backend, quality_enhance, quality, pinned_memory,
                sparse_attn, sol_tau, sol_version, sol_enabled, sol_window_enabled,
                sol_start_percent, sol_end_percent, sol_min_tokens, sol_sink_conditioning,
                refs_speedup=refs_speedup, step_cache=step_cache, block_cache=block_cache,
                parallel_config=parallel_config,
                refine_steps=refine_steps, refine_step_pct=refine_step_pct, refine_step_anchor=refine_step_anchor,
                gpu_devices=gpu_devices)
            return (p,)

