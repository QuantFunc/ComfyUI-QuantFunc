"""qf_qwenimage21_modelpatcher -- Qwen-Image-2.1 (t2i + edit) family seam for QuantFunc PC Engine.

Full-quality guard:
  - quality_enhance=True  -> ratio 1.0
  - quality_enhance=False -> ratio 0.85 ONLY when !has_refs && batch == 1 && single_cond_group;
    edit (reference images), CFG > 1, and batch > 1 ALWAYS emit 1.0.
"""
import os

import comfy.model_base
import comfy.supported_models

from . import qf_cond_select
from . import qf_engine as qfe
from . import qf_modelpatcher as qfmp


FAMILY = "qwenimage21"


def matches(pipeline_class, transformer_class=""):
    return (str(pipeline_class) == "QwenImage21Pipeline"
            or str(transformer_class) == "QwenImage21Transformer2DModel")


@qfe.console_safe_methods
class QFQwenImage21Model(qfmp.QFImageSessionModel, comfy.model_base.QwenImage21):
    _TAG = "qwenimage21"
    _SUPPORTS_COND_SELECT = True
    _NO_COND_HINT = "wire TextEncodeQwenImage21"
    _ENGINE_IGNORED_COND_KEYS = (
        "attention_mask", "reference_latents_method", "cross_attn_controlnet",
        "noise_concat", "concat_latent_image", "concat_mask",
    )

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_cond_groups = 0
        self._begin_ref_latents = None

    @property
    def current_patcher(self):
        return getattr(self, "_current_patcher", None)

    @current_patcher.setter
    def current_patcher(self, patcher):
        self._current_patcher = patcher

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        try:
            self._run_cond_groups = getattr(self, "_run_cond_groups", 0) + 1
            raw_refs = kwargs.get("reference_latents")
            if raw_refs is not None:
                self._run_has_refs = True
                ref_cond = out.get("ref_latents")
                proc_refs = getattr(ref_cond, "cond", None)
                if isinstance(proc_refs, (list, tuple)) and len(proc_refs) == len(raw_refs):
                    for raw_lat, proc_lat in zip(raw_refs, proc_refs):
                        qf_cond_select.propagate_latent_provenance(raw_lat, proc_lat)
                if ref_cond is not None:
                    out["ref_latents"] = qf_cond_select.wrap_provenance_cond_list(ref_cond)
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def _check_conds(self, kwargs):
        self._require_step_refs_support(
            kwargs, detail="TextEncodeQwenImage21 images + vae")

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs):
        super()._prepare_begin_context(xin, ctx, transformer_options, kwargs)
        self._capture_cond_select_options(transformer_options)
        incoming_refs = kwargs.get("ref_latents")
        if incoming_refs is not None:
            self._begin_ref_latents = list(incoming_refs)

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        if (isinstance(transformer_options, dict) and transformer_options.get("qwen_image21_cache")
                and not getattr(self, "_qi21_cache_noted", False)):
            self._qi21_cache_noted = True
            qfe.say(
                "[qf_native] qwenimage21: QwenImage21Cache settings do not apply to the QuantFunc engine "
                "(sampling is unaffected)", flush=True)
        return super()._apply_model(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        return self._denoise_group_with_refs(p, i, xi, ci, kwargs, step_index, ctx_key, fill_slots=True)


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False):
        config_path = os.path.join(bundle_dir, "transformer", "config.json") if bundle_dir else ""
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native qwenimage21: transformer config missing: {config_path}")
        return qfmp.family_build(
            deps, transformer1_path,
            {"model_arch": "qwenimage21", "config_path": config_path},
            comfy.supported_models.QwenImage21,
            {"image_model": "qwen_image21", "disable_unet_model_creation": True},
            QFQwenImage21Model,
            f"[qf_native] loaded QuantFuncQwenImage21Loader package={os.path.basename(transformer1_path)} "
            f"(create deferred)",
            pinned_memory=pinned_memory,
        )(list(lora_entries))

    return build
