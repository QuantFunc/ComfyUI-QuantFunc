"""qf_zimage_modelpatcher -- Z-Image (Turbo / Base / Omni) family seam for QuantFunc PC Engine.

Supports Z-Image Turbo, Base, and Omni (via qf_xfm_step_refs) while explicitly rejecting
Lumina-2.0, NewBie, MingImage, ZImagePixelSpace checkpoints and unsupported Omni conditioning inputs.
All model geometry and sampling settings are loaded from configs/z-image/{qf_native,transformer/config}.json.
"""
import json
import math
import os

import comfy.conds
import comfy.model_base
import comfy.supported_models

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from ...introspection import safetensors_header as qfh
from .. import _facade_ns as qfmp

FAMILY = "zimage"

_CONFIG_RELDIR = os.path.join("configs", "z-image")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"
_REQUIRED_HEADER_KEYS = ("cap_pad_token", "x_pad_token")
_EXCLUDED_HEADER_HINTS = (
    "dec_net.cond_embed.weight",
    "clip_text_pooled_proj.0.weight",
    "__ming_image__",
)


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    return p.startswith("ZImage") or t in ("ZImageTransformer2DModel", "ZImage")


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_zimage_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _require_zimage_checkpoint(weights_path, cfg_doc=None, manifest=None, *, lib=None):
    """Fail-closed safetensors header check: accepts Z-Image, rejects Lumina-2.0/PixelSpace/NewBie/MingImage."""
    hdr = qfmp.read_safetensors_header(weights_path, FAMILY)
    if not hdr:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint header could not be read or is empty: {weights_path}"
        )

    probed_sealed = qfh.probe_or_verify_sealed_family_header(
        weights_path,
        FAMILY,
        hdr=hdr,
        lib=qfh._active_loaded_engine_lib(lib),
        detected_family_fn=qfh._detect_family_from_tensors_dict,
    )
    if probed_sealed is not None:
        return hdr

    stripped = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        stripped[qfmp.strip_tensor_prefix(k)] = v

    excluded = (
        tuple(manifest["exclude_tensor_hints"])
        if isinstance(manifest, dict) and isinstance(manifest.get("exclude_tensor_hints"), list)
        else _EXCLUDED_HEADER_HINTS
    )
    for hint in excluded:
        if hint in stripped or any(hint in sk for sk in stripped):
            raise RuntimeError(
                f"qf_native {FAMILY}: checkpoint matches excluded variant hint {hint!r} "
                f"(ZImagePixelSpace / NewBie / MingImage are not supported): {weights_path}"
            )

    required = (
        tuple(manifest["required_tensor_hints"])
        if isinstance(manifest, dict) and isinstance(manifest.get("required_tensor_hints"), list)
        else _REQUIRED_HEADER_KEYS
    )
    missing = [k for k in required if k not in stripped]
    if missing:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint is missing required Z-Image tensor(s) {missing} "
            f"(Lumina-2.0 checkpoints are not supported): {weights_path}"
        )

    has_attn = qfh.has_any_linear_weight(stripped, ("layers.0.attention.qkv", "layers.0.attention.to_q"))
    has_noise_refiner = any(k.startswith("noise_refiner.0.") for k in stripped)
    has_ctx_refiner = any(k.startswith("context_refiner.0.") for k in stripped)
    if not (has_attn and has_noise_refiner and has_ctx_refiner):
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint lacks expected Z-Image transformer/refiner blocks: {weights_path}"
        )

    if isinstance(cfg_doc, dict):
        mat_rank = 2
        meta = hdr.get("__metadata__")
        managed_kv = qfh.has_valid_managed_kv_quant(meta if isinstance(meta, dict) else {}, stripped)

        def _find_linear_entry(stem):
            for suf in qfh.LINEAR_WEIGHT_SUFFIXES:
                cand = stripped.get(f"{stem}{suf}")
                if isinstance(cand, dict):
                    return f"{stem}{suf}", suf, cand
            return None, None, None

        def _in_dim_matches(entry, stem, suf, shape, expected_in):
            if shape[1] == expected_in:
                return True
            dtype_s = str(entry.get("dtype", "")).upper()
            is_packed_4bit = dtype_s in ("U8", "I8") and (
                suf in qfh.PACKED_4BIT_WEIGHT_SUFFIXES
                or f"{stem}.comfy_quant" in stripped
                or (managed_kv and f"{stem}.weight_scale" in stripped)
            )
            return is_packed_4bit and expected_in % 2 == 0 and shape[1] == expected_in // 2

        dim = cfg_doc.get("dim")
        cap_dim = cfg_doc.get("cap_feat_dim")
        t_mid = cfg_doc.get("t_embed_mid_dim")
        t_in = cfg_doc.get("t_embed_in_dim")
        cap_name, cap_suf, cap_entry = _find_linear_entry("cap_embedder.1")
        if isinstance(cap_entry, dict) and dim is not None and cap_dim is not None:
            shape = qfmp.validate_shape_dims(
                cap_entry.get("shape"), mat_rank, f"{FAMILY} {cap_name}", weights_path
            )
            if shape[0] != int(dim) or not _in_dim_matches(cap_entry, "cap_embedder.1", cap_suf, shape, int(cap_dim)):
                raise RuntimeError(
                    f"qf_native {FAMILY}: {cap_name} shape {shape} != [{int(dim)}, {int(cap_dim)}] "
                    f"(unsupported NextDiT/Lumina variant): {weights_path}"
                )
        t_name, t_suf, t_entry = _find_linear_entry("t_embedder.mlp.0")
        if isinstance(t_entry, dict) and t_mid is not None and t_in is not None:
            shape = qfmp.validate_shape_dims(
                t_entry.get("shape"), mat_rank, f"{FAMILY} {t_name}", weights_path
            )
            if shape[0] != int(t_mid) or not _in_dim_matches(t_entry, "t_embedder.mlp.0", t_suf, shape, int(t_in)):
                raise RuntimeError(
                    f"qf_native {FAMILY}: {t_name} shape {shape} != [{int(t_mid)}, {int(t_in)}] "
                    f"(unsupported NextDiT/Lumina variant): {weights_path}"
                )
    return hdr


_UPSTREAM_ZIMAGE_SUPPORTED = getattr(comfy.supported_models, "ZImage", comfy.supported_models.Lumina2)


@qfe.console_safe_methods
class _ZImageSupported(_UPSTREAM_ZIMAGE_SUPPORTED):
    """Z-Image supported_models config ensuring shift=3.0 and memory_usage_factor from qf_native.json."""

    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_zimage_manifest()
        ss = manifest.get("sampling_settings")
        if isinstance(ss, dict):
            self.sampling_settings = dict(ss)
        mem_factor = manifest.get("memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


@qfe.console_safe_methods
class QFZImageModel(qfmp.QFImageSessionModel, comfy.model_base.Lumina2):
    """Z-Image (Turbo / Base / Omni) wrapper bypassing Lumina2.extra_conds and driving native engine."""

    _TAG = "zimage"
    _SUPPORTS_COND_SELECT = True
    _NO_COND_HINT = "wire a Z-Image text encoder node"
    _REFUSED_HINT = (
        " (external SigLIP vision outputs, reference text embeds, pooled_output, reference_latents_method, "
        "controlnet, noise_concat, concat_latent_image, concat_mask, and hooks are unsupported)"
    )
    _ENGINE_IGNORED_COND_KEYS = (
        "pooled_output",
        "clip_vision_outputs",
        "unclip_conditioning",
        "reference_latents_text_embeds",
        "reference_latents_method",
        "cross_attn_controlnet",
        "noise_concat",
        "concat_latent_image",
        "concat_mask",
        "hooks",
    )

    def __init__(self, model_config, engine, device=None):
        self._latent_channels = int(model_config.latent_format.latent_channels)
        unet_cfg = getattr(model_config, "unet_config", None)
        manifest = unet_cfg.get("_qf_manifest") if isinstance(unet_cfg, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_zimage_manifest()
        self._ref_patch_size = int(manifest.get("ref_patch_size", 2))
        self._begin_ref_latents = None
        super().__init__(model_config, engine, device=device)
        self.memory_usage_factor_conds = ("ref_latents",)

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._begin_ref_latents = None

    def _check_conds(self, kwargs):
        self._require_step_refs_support(kwargs)

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs):
        super()._prepare_begin_context(xin, ctx, transformer_options, kwargs)
        self._capture_cond_select_options(transformer_options)
        incoming_refs = kwargs.get("ref_latents")
        if incoming_refs is not None:
            self._begin_ref_latents = list(incoming_refs)
        elif getattr(self, "_run_extra_cond_refs", None):
            self._begin_ref_latents = list(self._run_extra_cond_refs)
        else:
            self._begin_ref_latents = None

    def _cond_select_session_opts(self):
        cp_opts = self._effective_cond_select_options()
        if cp_opts is None or not cp_opts.config.enabled:
            return {}
        return qf_cond_select.build_step_ref_session_opts(
            cp_opts,
            getattr(self, "_begin_ref_latents", None),
            ref_patch_size=self._ref_patch_size,
        )

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
            self._check_conds(kwargs)
            out = comfy.model_base.BaseModel.extra_conds(self, **kwargs)

            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                if getattr(cross_attn, "ndim", 0) != 3:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cross_attn must be 3-D [B, S, D] "
                        f"(got {tuple(getattr(cross_attn, 'shape', ()))})"
                    )
                out.update(self._make_cfg_crossattn_cond(cross_attn))
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))

            ref_latents = kwargs.get("reference_latents", None)
            if ref_latents:
                if len(ref_latents) > qfe.QF_MAX_STEP_REFS:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: at most {qfe.QF_MAX_STEP_REFS} reference_latents supported "
                        f"(got {len(ref_latents)})"
                    )
                processed = []
                for lat in ref_latents:
                    if getattr(lat, "ndim", 0) != 4:
                        raise RuntimeError(
                            f"qf_native {self._TAG}: reference_latents must be 4-D [B, C, H, W] "
                            f"(got {tuple(getattr(lat, 'shape', ()))})"
                        )
                    if int(lat.shape[1]) != self._latent_channels:
                        raise RuntimeError(
                            f"qf_native {self._TAG}: reference_latent channels={int(lat.shape[1])} "
                            f"must match {self._latent_channels}"
                        )
                    scaled = self.process_latent_in(lat)
                    qf_cond_select.propagate_latent_provenance(lat, scaled)
                    processed.append(scaled)
                self._run_extra_cond_refs = list(processed)
                out["ref_latents"] = qf_cond_select.wrap_provenance_cond_list(comfy.conds.CONDList(processed))
                self._run_has_refs = True
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def extra_conds_shapes(self, **kwargs):
        out = super().extra_conds_shapes(**kwargs)
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents:
            out["ref_latents"] = [
                1,
                self._latent_channels,
                sum(math.prod(a.size()[2:]) for a in ref_latents),
            ]
        return out

    def _apply_model(
        self,
        x,
        t,
        c_concat=None,
        c_crossattn=None,
        control=None,
        transformer_options={},
        **kwargs,
    ):
        for unsupported_key in ("siglip_feats", "ref_contexts", "clip_text_pooled"):
            val = kwargs.get(unsupported_key, None)
            if val is not None and (not isinstance(val, (list, tuple)) or len(val) > 0):
                raise RuntimeError(
                    f"qf_native {self._TAG}: '{unsupported_key}' is unsupported in the native engine "
                    "and refused fail-closed."
                )
        return super()._apply_model(
            x,
            t,
            c_concat=c_concat,
            c_crossattn=c_crossattn,
            control=control,
            transformer_options=transformer_options,
            **kwargs,
        )

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        return self._denoise_group_with_refs(p, i, xi, ci, kwargs, step_index, ctx_key, fill_slots=False)


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        eff_bundle = bundle_dir or _default_bundle_dir()
        config_path = os.path.join(eff_bundle, _TRANSFORMER_DIR, _CONFIG_FILENAME)
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native {FAMILY}: transformer config missing: {config_path}")
        manifest = _load_zimage_manifest(eff_bundle)
        with open(config_path, encoding="utf-8") as fh:
            cfg_doc = json.load(fh)
        _require_zimage_checkpoint(transformer1_path, cfg_doc=cfg_doc, manifest=manifest)
        unet_cfg = {
            "image_model": "lumina2",
            "dim": int(cfg_doc["dim"]),
            "disable_unet_model_creation": True,
            "_qf_manifest": manifest,
        }
        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": FAMILY, "config_path": config_path},
            _ZImageSupported,
            unet_cfg,
            QFZImageModel,
            f"[qf_native] loaded QuantFuncZImageLoader package={os.path.basename(transformer1_path)} "
            "(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
