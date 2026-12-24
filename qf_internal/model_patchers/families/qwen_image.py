"""qf_qwen_image_modelpatcher -- Qwen-Image / Qwen-Image-Edit (60L) & Layered family seam for QuantFunc PC Engine.

Supports T2I (2512), Edit 2509 (index), Edit 2511 (index_timestep_zero), Layered (negative_index +
addition_t_embedding, T = layers + 1), Offset, official attention_mask -> context_attention_biases
conversion, and 2x2 patched multi-reference condition selection.
All numeric limits and geometry settings are loaded from configs/qwen-image/{qf_native,transformer/config}.json.
"""
import hashlib
import json
import os

import torch
import comfy.conds
import comfy.model_base
import comfy.supported_models

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from ...introspection import safetensors_header as qfh
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype

FAMILY = "qwen-image"

_CONFIG_RELDIR = os.path.join("configs", "qwen-image")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"
_STRIP_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_REQUIRED_HEADER_KEYS = (
    "img_in.weight",
    "txt_norm.weight",
    "txt_in.weight",
)
_EXCLUDED_HEADER_HINTS = (
    "txt_in.text_norm.weight",
    "modulation.1.weight",
)
_VALID_REF_LATENTS_METHODS = (
    "index",
    "index_timestep_zero",
    "negative_index",
    "offset",
)
_DEFAULT_REF_LATENTS_METHOD = "index"
_ZERO_COND_T_TENSOR_KEY = "__index_timestep_zero__"
_ADDITION_T_EMBED_KEY = "time_text_embed.addition_t_embedding.weight"


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    if "21" in p or "2.1" in p or "21" in t or "2.1" in t:
        return False
    return (
        p in (
            "QwenImagePipeline",
            "QwenImageEditPipeline",
            "QwenImageEditPlusPipeline",
            "QwenImageLayeredPipeline",
            "QuantFuncQwenImagePipeline",
        )
        or t in (
            "QwenImageTransformer2DModel",
            "QuantFuncQwenImageTransformer2DModel",
            "QwenImage",
        )
    )


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_qwen_image_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _parse_meta_json_dict(raw_val, label, weights_path):
    if raw_val is None:
        return None
    if isinstance(raw_val, dict):
        return raw_val
    if isinstance(raw_val, str):
        stripped = raw_val.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
        except ValueError as exc:
            raise RuntimeError(
                f"qf_native {FAMILY}: invalid metadata.{label} JSON in {weights_path}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(
                f"qf_native {FAMILY}: metadata.{label} must be a JSON object in {weights_path}"
            )
        return parsed
    raise RuntimeError(
        f"qf_native {FAMILY}: metadata.{label} must be a JSON string or object in {weights_path}"
    )


def _metadata_has_zero_cond_t(meta, weights_path):
    if not isinstance(meta, dict):
        return False
    for key in ("config", "source_config"):
        if key not in meta:
            continue
        doc = _parse_meta_json_dict(meta.get(key), key, weights_path)
        if not isinstance(doc, dict):
            continue
        if doc.get("zero_cond_t") is True:
            return True
        nested = doc.get("transformer")
        if isinstance(nested, dict) and nested.get("zero_cond_t") is True:
            return True
    return False


def _require_qwen_image_checkpoint(weights_path, manifest=None, *, lib=None):
    """Fail-closed header validation and variant detection (T2I 2512, Edit 2509/2511, Layered)."""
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
        has_zero_cond_t = _metadata_has_zero_cond_t(hdr.get("__metadata__"), weights_path)
        return {
            "default_ref_method": "index_timestep_zero" if has_zero_cond_t else _DEFAULT_REF_LATENTS_METHOD,
            "zero_cond_t": bool(has_zero_cond_t),
            "use_additional_t_cond": False,
            "sealed": True,
        }

    stripped = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        stripped[qfmp.strip_tensor_prefix(k, _STRIP_PREFIXES)] = v

    excluded = (
        tuple(manifest["exclude_tensor_hints"])
        if isinstance(manifest, dict) and isinstance(manifest.get("exclude_tensor_hints"), list)
        else _EXCLUDED_HEADER_HINTS
    )
    for hint in excluded:
        if hint in stripped or any(hint in sk for sk in stripped):
            raise RuntimeError(
                f"qf_native {FAMILY}: checkpoint matches excluded variant hint {hint!r} "
                f"(use the matching family loader instead): {weights_path}"
            )

    required = (
        tuple(manifest["required_tensor_hints"])
        if isinstance(manifest, dict) and isinstance(manifest.get("required_tensor_hints"), list)
        else _REQUIRED_HEADER_KEYS
    )
    missing = [k for k in required if k not in stripped]
    if missing:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint is missing required Qwen-Image tensor(s) {missing}: {weights_path}"
        )

    if not any(k.startswith("transformer_blocks.0.") for k in stripped):
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint lacks expected transformer_blocks.0.* weights: {weights_path}"
        )

    has_zero_cond_t = (_ZERO_COND_T_TENSOR_KEY in stripped) or _metadata_has_zero_cond_t(
        hdr.get("__metadata__"), weights_path
    )
    use_additional_t_cond = _ADDITION_T_EMBED_KEY in stripped
    if use_additional_t_cond:
        default_ref_method = "negative_index"
    elif has_zero_cond_t:
        default_ref_method = "index_timestep_zero"
    else:
        default_ref_method = _DEFAULT_REF_LATENTS_METHOD

    return {
        "default_ref_method": default_ref_method,
        "zero_cond_t": bool(has_zero_cond_t),
        "use_additional_t_cond": bool(use_additional_t_cond),
    }


def _validate_ref_latents_method(method):
    return qfmp.validate_ref_latents_method(
        method, _VALID_REF_LATENTS_METHODS, "qwen_image", default=None, strict_str=True
    )


def _validate_additional_t_cond(raw_val, *, allow_one):
    if raw_val is None:
        return None
    if torch.is_tensor(raw_val):
        if raw_val.numel() != 1:
            raise RuntimeError(
                f"qf_native qwen_image: additional_t_cond tensor must have 1 element "
                f"(got shape={tuple(raw_val.shape)})"
            )
        if raw_val.dtype == torch.bool or raw_val.is_floating_point():
            raise RuntimeError(
                f"qf_native qwen_image: additional_t_cond tensor must be integer (got {raw_val.dtype})"
            )
        val = int(raw_val.detach().to(device="cpu").item())
    elif isinstance(raw_val, bool) or not isinstance(raw_val, int):
        raise RuntimeError(
            f"qf_native qwen_image: additional_t_cond must be strict int 0 or 1 (got {raw_val!r})"
        )
    else:
        val = int(raw_val)
    if val not in (0, 1):
        raise RuntimeError(
            f"qf_native qwen_image: additional_t_cond must be 0 or 1 (got {val})"
        )
    if val == 1 and not allow_one:
        raise RuntimeError(
            "qf_native qwen_image: additional_t_cond=1 requires a Layered checkpoint with "
            "addition_t_embedding"
        )
    return val


def _slice_row_1d_or_2d(tensor, row_idx, expected_text_len, max_bias_len, label):
    return qfmp.slice_row_1d_or_2d(tensor, row_idx, expected_text_len, max_bias_len, "qwen_image", label)


def _resolve_bias_dtype(noise):
    if noise is not None and getattr(noise, "dtype", None) in (torch.float16, torch.bfloat16):
        return noise.dtype
    return torch.bfloat16


def _attention_mask_row_to_bias_and_digest(mask_tensor, row_idx, expected_text_len, max_bias_len, bias_dtype):
    """Validate and convert ComfyUI attention_mask into (f32_list, sha256_digest) or (None, None) if all-zero."""
    row = _slice_row_1d_or_2d(mask_tensor, row_idx, expected_text_len, max_bias_len, "attention_mask")
    row_cpu = row.detach().to(device="cpu").contiguous()

    if row_cpu.is_floating_point():
        # Strict validation order in original precision (including float64):
        # 1) Reject NaN and +inf.
        if bool(torch.isnan(row_cpu).any().item()) or bool(torch.isposinf(row_cpu).any().item()):
            raise RuntimeError(
                "qf_native qwen_image: attention_mask contains NaN or +inf values"
            )
        # 2) Reject finite values whose magnitude exceeds float32 max BEFORE any float32 cast
        #    so huge float64 finite negatives (e.g. -1e300) cannot overflow into -inf and be saturated.
        finite_mask = torch.isfinite(row_cpu)
        f32_max = torch.finfo(torch.float32).max
        if bool(finite_mask.any().item()) and bool((row_cpu[finite_mask].abs() > f32_max).any().item()):
            raise RuntimeError(
                "qf_native qwen_image: attention_mask contains finite values exceeding float32 range"
            )
        # 3) Saturate ONLY original -inf entries to -finfo(bias_dtype).max, then cast to float32.
        neg_cap = -torch.finfo(bias_dtype).max
        saturated = torch.where(
            torch.isneginf(row_cpu),
            torch.full_like(row_cpu, neg_cap),
            row_cpu,
        )
        f32_cpu = saturated.to(dtype=torch.float32).contiguous()
    elif row_cpu.dtype == torch.bool:
        f32_cpu = ((row_cpu.to(bias_dtype) - 1.0) * torch.finfo(bias_dtype).max).to(dtype=torch.float32).contiguous()
    else:
        if row_cpu.is_complex():
            raise RuntimeError(
                f"qf_native qwen_image: attention_mask complex dtype {row_cpu.dtype} is unsupported"
            )
        valid_binary = (row_cpu == 0) | (row_cpu == 1)
        if not bool(valid_binary.all().item()):
            raise RuntimeError(
                "qf_native qwen_image: integer attention_mask values must be strictly 0 or 1"
            )
        f32_cpu = ((row_cpu.to(bias_dtype) - 1.0) * torch.finfo(bias_dtype).max).to(dtype=torch.float32).contiguous()

    if not bool(torch.isfinite(f32_cpu).all().item()):
        raise RuntimeError("qf_native qwen_image: converted attention_mask contains non-finite float32 values")
    if bool((f32_cpu == 0.0).all().item()):
        return None, None
    vals = [0.0 if float(v) == 0.0 else float(v) for v in f32_cpu.tolist()]
    digest = hashlib.sha256(f32_cpu.numpy().tobytes()).digest()
    return vals, digest


def _bias_row_to_f32_list_and_digest(bias_tensor, row_idx, expected_text_len, max_bias_len):
    return qfmp.bias_row_to_f32_list_and_digest(
        bias_tensor, row_idx, expected_text_len, max_bias_len, "qwen_image",
        require_float=True, skip_all_zero=True,
    )


def _normalize_ref_latent_4d(lat, expected_channels, tag):
    """Validate 4D [B, C, H, W] or 5D [B, C, 1, H, W] ref latent (reject T > 1) and return 4D tensor."""
    if not torch.is_tensor(lat):
        raise RuntimeError(f"qf_native {tag}: reference_latent must be a Tensor (got {type(lat).__name__})")
    if lat.ndim == 5:
        if int(lat.shape[2]) != 1:
            raise RuntimeError(
                f"qf_native {tag}: 5-D reference_latent temporal dim T={int(lat.shape[2])} must be 1 "
                f"(got shape={tuple(lat.shape)})"
            )
        lat_4d = lat.squeeze(2)
    elif lat.ndim == 4:
        lat_4d = lat
    else:
        raise RuntimeError(
            f"qf_native {tag}: reference_latents must be 4-D [B, C, H, W] or 5-D [B, C, 1, H, W] "
            f"(got {tuple(lat.shape)})"
        )
    if int(lat_4d.shape[1]) != int(expected_channels):
        raise RuntimeError(
            f"qf_native {tag}: reference_latent channels={int(lat_4d.shape[1])} must match "
            f"{int(expected_channels)}"
        )
    return lat_4d


@qfe.console_safe_methods
class _QwenImageSupported(comfy.supported_models.QwenImage):
    """Qwen-Image 60L supported_models config hydrating sampling_settings and memory_usage_factor."""

    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if not isinstance(manifest, dict):
            manifest = _load_qwen_image_manifest()
        ss = manifest.get("sampling_settings")
        if isinstance(ss, dict):
            self.sampling_settings = dict(ss)
        mem_factor = manifest.get("memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


@qfe.console_safe_methods
class QFQwenImageModel(qfmp.QFImageSessionModel, comfy.model_base.QwenImage):
    """Qwen-Image / Qwen-Image-Edit (60L) & Layered wrapper driving QuantFunc native C-API."""

    _TAG = "qwen_image"
    _SUPPORTS_COND_SELECT = True
    _NO_COND_HINT = "wire a Qwen-Image text encoder node"
    _REFUSED_HINT = " (controlnet, noise_concat, concat_latent_image, concat_mask, and hooks are unsupported)"
    _ENGINE_IGNORED_COND_KEYS = (
        "cross_attn_controlnet",
        "noise_concat",
        "concat_latent_image",
        "concat_mask",
        "hooks",
    )

    def __init__(self, model_config, engine, device=None):
        unet_cfg = model_config.unet_config if isinstance(model_config.unet_config, dict) else {}
        manifest = unet_cfg.get("_qf_manifest")
        if not isinstance(manifest, dict):
            manifest = _load_qwen_image_manifest()
        self._manifest = manifest
        self._ref_patch_size = int(manifest["ref_patch_size"])
        self._max_ctx_biases = int(manifest["max_context_attn_biases"])
        self._max_ctx_bias_len = int(manifest["max_context_attn_bias_len"])
        self._default_ref_method = str(unet_cfg.get("default_ref_method", _DEFAULT_REF_LATENTS_METHOD))
        self._zero_cond_t = bool(unet_cfg.get("zero_cond_t", False))
        self._use_additional_t_cond = bool(unet_cfg.get("use_additional_t_cond", False))
        self._latent_channels = int(model_config.latent_format.latent_channels)
        super().__init__(model_config, engine, device=device)
        self.memory_usage_factor_conds = ("ref_latents",)

    @property
    def default_ref_method(self):
        return self._default_ref_method

    @property
    def use_additional_t_cond(self):
        return self._use_additional_t_cond

    @property
    def zero_cond_t(self):
        return self._zero_cond_t

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_ref_latents_method = None
        self._run_additional_t_cond = None
        self._bound_additional_t_cond = None
        self._ctx_biases_by_key = {}
        self._ctx_bias_digests = {}
        self._bound_bias_digests = {}
        self._begin_ref_latents = None

    def _process_latent_in_safe(self, lat):
        """Run Wan21 5D latent normalization without 4D->5D broadcast corruption."""
        mean = getattr(self.latent_format, "latents_mean", None)
        if lat.ndim == 4 and (
            getattr(mean, "ndim", 0) == 5
            or getattr(self.latent_format, "latent_dimensions", 2) > 2
        ):
            return self.process_latent_in(lat.unsqueeze(2)).squeeze(2)
        return self.process_latent_in(lat)

    def _check_conds(self, kwargs):
        self._require_step_refs_support(kwargs)
        if kwargs.get("attention_mask") is not None and kwargs.get("context_attention_bias") is not None:
            raise RuntimeError(
                "qf_native qwen_image: attention_mask and context_attention_bias cannot both be provided"
            )

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
            self._check_conds(kwargs)
            out = comfy.model_base.BaseModel.extra_conds(self, **kwargs)

            cross_attn = kwargs.get("cross_attn", None)
            text_len = None
            if cross_attn is not None:
                if getattr(cross_attn, "ndim", 0) != 3:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cross_attn must be 3-D [B, S, D] "
                        f"(got {tuple(getattr(cross_attn, 'shape', ()))})"
                    )
                text_len = int(cross_attn.shape[1])
                self._max_ctx_seq = max(self._max_ctx_seq, text_len)

            bias_dtype = _resolve_bias_dtype(kwargs.get("noise"))
            attn_mask = kwargs.get("attention_mask", None)
            if attn_mask is not None:
                n_rows = int(attn_mask.shape[0]) if (torch.is_tensor(attn_mask) and attn_mask.ndim == 2) else 1
                any_masked = False
                for r in range(n_rows):
                    vals, _ = _attention_mask_row_to_bias_and_digest(
                        attn_mask, r, text_len, self._max_ctx_bias_len, bias_dtype
                    )
                    if vals is not None:
                        any_masked = True
                if any_masked:
                    out["attention_mask"] = comfy.conds.CONDRegular(attn_mask)

            bias = kwargs.get("context_attention_bias", None)
            if bias is not None:
                n_rows = int(bias.shape[0]) if (torch.is_tensor(bias) and bias.ndim == 2) else 1
                any_nonzero = False
                for r in range(n_rows):
                    vals, _ = _bias_row_to_f32_list_and_digest(bias, r, text_len, self._max_ctx_bias_len)
                    if vals is not None:
                        any_nonzero = True
                if any_nonzero:
                    out["context_attention_bias"] = comfy.conds.CONDRegular(bias)

            if cross_attn is not None:
                # attention_mask/context_attention_bias are emitted as CONDRegular matching
                # cross_attn seq_len; only wrap c_crossattn when neither requires equal length.
                if "attention_mask" in out or "context_attention_bias" in out:
                    out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn)
                else:
                    out.update(self._make_cfg_crossattn_cond(cross_attn))

            raw_add_t = kwargs.get("additional_t_cond", None)
            if raw_add_t is not None:
                add_t = _validate_additional_t_cond(raw_add_t, allow_one=self._use_additional_t_cond)
                out["additional_t_cond"] = comfy.conds.CONDConstant(add_t)
                self._run_additional_t_cond = add_t

            raw_method = kwargs.get("reference_latents_method", None)
            canon_method = _validate_ref_latents_method(raw_method)
            ref_latents = kwargs.get("reference_latents", None)
            if ref_latents:
                if len(ref_latents) > qfe.QF_MAX_STEP_REFS:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: at most {qfe.QF_MAX_STEP_REFS} reference_latents supported "
                        f"(got {len(ref_latents)})"
                    )
                processed = []
                for lat in ref_latents:
                    lat_4d = _normalize_ref_latent_4d(lat, self._latent_channels, self._TAG)
                    scaled = self._process_latent_in_safe(lat_4d)
                    qf_cond_select.propagate_latent_provenance(lat, scaled)
                    processed.append(scaled)
                self._run_extra_cond_refs = list(processed)
                out["ref_latents"] = qf_cond_select.wrap_provenance_cond_list(comfy.conds.CONDList(processed))
                self._run_has_refs = True
            if canon_method is not None:
                out["ref_latents_method"] = comfy.conds.CONDConstant(canon_method)
                self._run_ref_latents_method = canon_method
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def extra_conds_shapes(self, **kwargs):
        out = super().extra_conds_shapes(**kwargs)
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents:
            ps = int(self._ref_patch_size)
            ref_tokens = sum(
                ((int(a.shape[-2]) + ps - 1) // ps) * ((int(a.shape[-1]) + ps - 1) // ps)
                for a in ref_latents
            )
            out["ref_latents"] = [1, self._latent_channels, ref_tokens]
        return out

    def _cond_select_session_opts(self):
        cp_opts = self._effective_cond_select_options()
        if cp_opts is None or not cp_opts.config.enabled:
            return {}
        return qf_cond_select.build_step_ref_session_opts(
            cp_opts,
            getattr(self, "_begin_ref_latents", None),
            ref_patch_size=self._ref_patch_size,
        )

    def _collect_group_biases(self, ctx, batch, cuuids, kwargs, bias_dtype, transformer_options=None):
        attn_mask = kwargs.get("attention_mask", None)
        bias = kwargs.get("context_attention_bias", None)
        if attn_mask is not None and bias is not None:
            raise RuntimeError(
                "qf_native qwen_image: attention_mask and context_attention_bias cannot both be provided"
            )
        chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
        assigned = []
        seen_in_group = {}
        changed = False
        src_t = attn_mask if attn_mask is not None else bias
        src_b = int(src_t.shape[0]) if (torch.is_tensor(src_t) and src_t.ndim >= 2) else 0
        for i in range(batch):
            cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
            ctx_key = self._ctx_key_assigner.key(cuid)
            assigned.append(ctx_key)
            ctx_row = self._slice_ctx_row(ctx, i, kwargs)
            text_len = int(ctx_row.shape[1])
            row_idx = i if src_b == batch else ((i // b_lat) if (b_lat > 1 and src_b == chunks) else i)
            if attn_mask is not None:
                vals, digest = _attention_mask_row_to_bias_and_digest(
                    attn_mask, row_idx, text_len, self._max_ctx_bias_len, bias_dtype
                )
            elif bias is not None:
                vals, digest = _bias_row_to_f32_list_and_digest(
                    bias, row_idx, text_len, self._max_ctx_bias_len
                )
            else:
                vals, digest = None, None

            if digest is not None:
                if ctx_key in seen_in_group:
                    if seen_in_group[ctx_key] != digest:
                        raise RuntimeError(
                            f"qf_native qwen_image: conflicting attention bias within batch for "
                            f"cfg_context_key={ctx_key}"
                        )
                else:
                    seen_in_group[ctx_key] = digest
                if self._ctx_bias_digests.get(ctx_key) != digest:
                    self._ctx_biases_by_key[ctx_key] = vals
                    self._ctx_bias_digests[ctx_key] = digest
                if self._bound_bias_digests.get(ctx_key) != digest:
                    changed = True
            else:
                if ctx_key in seen_in_group:
                    if seen_in_group[ctx_key] is not None:
                        raise RuntimeError(
                            f"qf_native qwen_image: conflicting attention bias within batch for "
                            f"cfg_context_key={ctx_key}"
                        )
                else:
                    seen_in_group[ctx_key] = None
                if ctx_key in self._bound_bias_digests:
                    self._ctx_biases_by_key.pop(ctx_key, None)
                    self._ctx_bias_digests.pop(ctx_key, None)
                    changed = True

        if len(self._ctx_biases_by_key) > self._max_ctx_biases:
            raise RuntimeError(
                f"qf_native qwen_image: context_attention_biases exceeds maximum {self._max_ctx_biases} "
                f"entries (got {len(self._ctx_biases_by_key)})"
            )
        return assigned, changed

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs, *, preserve_cached_refs=None):
        super()._prepare_begin_context(xin, ctx, transformer_options, kwargs)
        self._capture_cond_select_options(transformer_options)
        incoming_refs = kwargs.get("ref_latents")
        eff_preserve = (
            (self._qf.current_session is not None) and (not getattr(self, "_qf_needs_begin", False))
            if preserve_cached_refs is None
            else bool(preserve_cached_refs)
        )
        if incoming_refs is not None:
            self._begin_ref_latents = [
                _normalize_ref_latent_4d(r, self._latent_channels, self._TAG) for r in incoming_refs
            ]
        elif not eff_preserve:
            if getattr(self, "_run_extra_cond_refs", None):
                self._begin_ref_latents = list(self._run_extra_cond_refs)
            else:
                self._begin_ref_latents = None
        if kwargs.get("ref_latents_method") is not None:
            self._run_ref_latents_method = _validate_ref_latents_method(kwargs.get("ref_latents_method"))
        if kwargs.get("additional_t_cond") is not None:
            self._run_additional_t_cond = _validate_additional_t_cond(
                kwargs.get("additional_t_cond"), allow_one=self._use_additional_t_cond
            )

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = dict(self.residency_opts())
        if self._run_ref_latents_method is not None:
            opts["ref_latents_method"] = self._run_ref_latents_method
        if self._run_additional_t_cond is not None:
            opts["additional_t_cond"] = int(self._run_additional_t_cond)
        if self._ctx_biases_by_key:
            opts["context_attention_biases"] = [
                {"cfg_context_key": int(k), "bias": list(v)}
                for k, v in sorted(self._ctx_biases_by_key.items())
            ]
        extra_opts = self._cond_select_session_opts()
        if extra_opts:
            opts.update(extra_opts)
        saved_uuid_map = dict(self._ctx_key_assigner._uuid_to_key)
        saved_step_i = self._step_i
        saved_sess_denoise = self._sess_denoise
        session = self._open_native_session(
            self._TAG,
            (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2])),
            _qf_dtype(ctx_group.dtype),
            int(x_group.shape[-1]) * scale,
            int(x_group.shape[-2]) * scale,
            opts,
        )
        self._ctx_key_assigner._uuid_to_key = saved_uuid_map
        self._max_ctx_seq = max(max_seq, int(getattr(self, "_sess_max_context_seq", 0) or 0))
        self._step_i = saved_step_i
        self._sess_denoise = saved_sess_denoise
        self._bound_bias_digests = dict(self._ctx_bias_digests)
        self._bound_additional_t_cond = self._run_additional_t_cond
        qfe.info(
            f"[qf_native] QWEN_IMAGE SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
            f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)}"
        )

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
        self._qf_conds_done = True
        sigma = t
        ctx = c_crossattn
        if ctx is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but the native session consumes no "
                "control input - it would be silently ignored, so it is refused."
            )
        if c_concat is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: c_concat conditioning is not part of the {self._TAG} seam - remove "
                "the node feeding it."
            )
        if x.ndim not in (4, 5):
            raise RuntimeError(
                f"qf_native {self._TAG}: latent must be 4-D [B,C,H,W] or 5-D [B,C,T,H,W] "
                f"(got {tuple(x.shape)})"
            )
        if int(x.shape[1]) != self._latent_channels:
            raise RuntimeError(
                f"qf_native {self._TAG}: latent channels={int(x.shape[1])} != {self._latent_channels}"
            )
        if x.ndim == 5 and int(x.shape[2]) < 1:
            raise RuntimeError(f"qf_native {self._TAG}: latent temporal dim T must be >= 1 (got {tuple(x.shape)})")
        try:
            dev = x.device
            bias_dtype = _resolve_bias_dtype(x)
            x_bf = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            if ctx.ndim != 3:
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_crossattn must be 3-D [B, S, D] (got {tuple(ctx.shape)})"
                )
            if ctx.dtype != torch.bfloat16 or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=torch.bfloat16)

            step_kwargs = dict(kwargs)
            if step_kwargs.get("ref_latents"):
                norm_refs = []
                for r in step_kwargs["ref_latents"]:
                    r4 = _normalize_ref_latent_4d(r, self._latent_channels, self._TAG)
                    qf_cond_select.propagate_latent_provenance(r, r4)
                    norm_refs.append(r4)
                step_kwargs["ref_latents"] = norm_refs

            if step_kwargs.get("additional_t_cond") is not None:
                add_t = _validate_additional_t_cond(
                    step_kwargs.get("additional_t_cond"), allow_one=self._use_additional_t_cond
                )
                step_kwargs["additional_t_cond"] = add_t
            else:
                add_t = self._run_additional_t_cond

            batch = int(x_bf.shape[0])
            self._max_ctx_seq = max(self._max_ctx_seq, int(ctx.shape[1]))
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            assigned_keys, bias_changed = self._collect_group_biases(
                ctx, batch, cuuids, step_kwargs, bias_dtype, transformer_options=transformer_options
            )
            add_t_changed = (
                self._qf.current_session is not None
                and add_t != self._bound_additional_t_cond
            )
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_cur=sig_vals[0])
            b2_keys = (assigned_keys[0], assigned_keys[1]) if batch == 2 else None
            b2_biases = (
                (self._ctx_biases_by_key.get(assigned_keys[0]), self._ctx_biases_by_key.get(assigned_keys[1]))
                if batch == 2
                else None
            )

            opening = getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None
            pre_parsed = None
            step0_b2_refused = False
            if opening or bias_changed or add_t_changed:
                self._stage_schedule(transformer_options, self._TAG)
                self._prepare_begin_context(
                    x_bf, ctx, transformer_options, step_kwargs, preserve_cached_refs=(not opening)
                )
                if opening:
                    self._step_i = 0
                    self._sess_denoise = 0
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    ctx,
                    transformer_options,
                    step_kwargs,
                    sig_vals=sig_vals,
                    keys_pair=b2_keys,
                    bias_pair=b2_biases,
                    reset_existing=opening,
                    preserve_step_state=(not opening),
                    step_kwargs=step_kwargs,
                )
                self._begin(x_bf[0:1], self._slice_ctx_row(ctx, 0, step_kwargs))
                self._qf_needs_begin = False

            self._out = self._ensure_scratch("_out", x_bf.shape, torch.bfloat16, dev)
            dispatched = batch == 2 and (not step0_b2_refused) and self._dispatch_cfg_parallel_b2(
                x_bf,
                self._out,
                ctx,
                sig_vals[0],
                step_index,
                dev,
                transformer_options=transformer_options,
                kwargs=kwargs,
                sig_vals=sig_vals,
                keys_pair=b2_keys,
                bias_pair=b2_biases,
                squeeze_t1=(x_bf.dim() == 5 and int(x_bf.shape[2]) == 1),
                reopen_begin_fn=lambda: self._begin(x_bf[0:1], self._slice_ctx_row(ctx, 0, step_kwargs)),
                step_kwargs=step_kwargs,
                pre_parsed=pre_parsed,
            )
            if not dispatched:
                for i in range(batch):
                    qfmp._interrupt_poll_end_session_on_raise(self._qf)
                    xi = x_bf[i:i + 1].contiguous()
                    oi = self._out[i:i + 1]
                    if xi.dim() == 5 and int(xi.shape[2]) == 1:
                        xi = xi.squeeze(2).contiguous()
                        oi = oi.squeeze(2)
                    ci = self._slice_ctx_row(ctx, i, step_kwargs)
                    ctx_key = assigned_keys[i]
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    p = self.build_step_params(xi, oi, ci, step_index, ctx_key, sig_i, dev)
                    self._denoise_group(p, i, xi, ci, step_kwargs, step_index, ctx_key)
                    self._qf.step_count += 1
                    self._sess_denoise += 1
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self.model_sampling.calculate_denoised(sigma, self._out.float(), x)
        except BaseException as exc:
            self._recover_after_error(exc)
            raise

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        return self._denoise_group_with_refs(p, i, xi, ci, kwargs, step_index, ctx_key, fill_slots=False)

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG.upper(), "qf_xfm_step")
        mean = getattr(self.latent_format, "latents_mean", None)
        if latent.ndim == 4 and (
            getattr(mean, "ndim", 0) == 5
            or getattr(self.latent_format, "latent_dimensions", 2) > 2
        ):
            return comfy.model_base.QwenImage.process_latent_out(self, latent.unsqueeze(2)).squeeze(2)
        return comfy.model_base.QwenImage.process_latent_out(self, latent)


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        eff_bundle = bundle_dir or _default_bundle_dir()
        config_path = os.path.join(eff_bundle, _TRANSFORMER_DIR, _CONFIG_FILENAME)
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native {FAMILY}: transformer config missing: {config_path}")
        manifest = _load_qwen_image_manifest(eff_bundle)
        info = _require_qwen_image_checkpoint(transformer1_path, manifest=manifest)
        unet_cfg = {
            "image_model": "qwen_image",
            "disable_unet_model_creation": True,
            "default_ref_method": info["default_ref_method"],
            "zero_cond_t": info["zero_cond_t"],
            "use_additional_t_cond": info["use_additional_t_cond"],
            "_qf_manifest": manifest,
        }
        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": "qwen_image", "config_path": config_path},
            _QwenImageSupported,
            unet_cfg,
            QFQwenImageModel,
            f"[qf_native] loaded QuantFuncQwenImageLoader package={os.path.basename(transformer1_path)} "
            "(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
