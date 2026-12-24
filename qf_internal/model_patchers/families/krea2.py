"""qf_krea2_modelpatcher -- Krea-2 (image t2i) family seam for QuantFunc PC Engine."""
import json
import os

import comfy.model_base
import comfy.supported_models

from ...runtime_policy import _engine_facade as qfe
from .. import _facade_ns as qfmp


FAMILY = "krea2"


def matches(pipeline_class, transformer_class=""):
    return (str(pipeline_class).startswith("Krea2")
            or str(transformer_class) == "Krea2Transformer2DModel")


def _parse_patch_size(config_path):
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"qf_native krea2: transformer config must be a JSON object: {config_path}")
    raw_ps = cfg.get("patch_size", 2)
    if raw_ps is None:
        return 2
    if isinstance(raw_ps, bool) or not isinstance(raw_ps, int) or raw_ps <= 0:
        raise ValueError(f"qf_native krea2: invalid patch_size={raw_ps!r} in {config_path}")
    return raw_ps


@qfe.console_safe_methods
class QFKrea2Model(qfmp.QFImageSessionModel, comfy.model_base.Krea2):
    _TAG = "krea2"
    _CAT_KEEP_VALUE = qfmp._CAT_KEEP_DEFAULT
    _NO_COND_HINT = "wire a krea2 CLIPTextEncode"
    _REFUSED_HINT = " (reference/edit conditioning is not part of the krea2 t2i seam)"
    _ENGINE_IGNORED_COND_KEYS = (
        "reference_latents", "reference_latents_method",
        "cross_attn_controlnet", "noise_concat",
        "concat_latent_image", "concat_mask", "denoise_mask",
    )

    def _validate_latent_geometry(self, xin):
        if getattr(xin, "ndim", 0) != 4:
            return
        raw_patch = getattr(self, "_qf_patch_size", 2)
        if raw_patch is None:
            patch = 2
        elif isinstance(raw_patch, bool) or not isinstance(raw_patch, int) or raw_patch <= 0:
            raise ValueError(f"Krea-2 invalid patch_size={raw_patch!r}; expected positive integer.")
        else:
            patch = raw_patch
        if patch <= 1:
            return
        lf = getattr(self, "latent_format", None)
        unpatched_ch = getattr(lf, "latent_channels", None) if lf is not None else None
        if unpatched_ch is None or int(xin.shape[1]) != int(unpatched_ch):
            return
        lat_h = int(xin.shape[2])
        lat_w = int(xin.shape[-1])
        if (lat_h % patch) == 0 and (lat_w % patch) == 0:
            return
        raw_scale = getattr(lf, "spacial_downscale_ratio", None) if lf is not None else None
        if isinstance(raw_scale, int) and not isinstance(raw_scale, bool) and raw_scale > 0:
            px_mult = raw_scale * patch
            px_w = lat_w * raw_scale
            px_h = lat_h * raw_scale
            rec_w = max(px_mult, (px_w // px_mult) * px_mult)
            rec_h = max(px_mult, (px_h // px_mult) * px_mult)
            raise ValueError(
                f"Krea-2 requires pixel width and height divisible by {px_mult} "
                f"(latent H and W divisible by {patch}); got latent {lat_w}x{lat_h} "
                f"(pixel {px_w}x{px_h}); try {rec_w}x{rec_h}."
            )
        rec_lat_w = max(patch, (lat_w // patch) * patch)
        rec_lat_h = max(patch, (lat_h // patch) * patch)
        raise ValueError(
            f"Krea-2 requires latent H and W divisible by {patch}; got latent {lat_w}x{lat_h}; "
            f"try latent {rec_lat_w}x{rec_lat_h}."
        )


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        config_path = os.path.join(bundle_dir, "transformer", "config.json") if bundle_dir else ""
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native krea2: transformer config missing: {config_path}")
        patch_size = _parse_patch_size(config_path)
        patcher = qfmp.family_build(
            deps, transformer1_path,
            {"model_arch": "krea2", "config_path": config_path},
            comfy.supported_models.Krea2,
            {"image_model": "krea2", "disable_unet_model_creation": True},
            QFKrea2Model,
            f"[qf_native] loaded QuantFuncKrea2Loader package={os.path.basename(transformer1_path)} (create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))
        if getattr(patcher, "model", None) is not None:
            patcher.model._qf_patch_size = patch_size
        return patcher

    return build
