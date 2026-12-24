"""qf_moss_modelpatcher -- MOSS-Image (T2I + Edit + Control) family seam for QuantFunc PC Engine.

Binds frozen 25-symbol qf_* C-API:
  - session begin: ref_latents_method, rope_options, context_attention_biases
  - step: qf_xfm_step or qf_xfm_step_refs with validated 4-D reference latents
  - Control adapter widening (video_embedder.weight [dim, in_channels]) with 128-ch output
"""
import json
import math
import os

import torch
import torch.nn.functional as F
import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.supported_models
import comfy.supported_models_base
import comfy.utils

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype

FAMILY = "moss-image"

_MAX_CONTROL_IN_CHANNELS = 512
_MOSS_WEIGHT_MAT_RANK = 2
_MOSS_STEP_LATENT_RANK = 4
_MOSS_CONTEXT_RANK = 3
_MAX_CONTEXT_ATTN_BIASES = 16
_MAX_CONTEXT_ATTN_BIAS_LEN = 4096
_ROPE_SCALE_MIN = 1e-3
_ROPE_SCALE_MAX = 1e3

_DEFAULT_REF_LATENTS_METHOD = "index_timestep_zero_isolated"
_VALID_REF_LATENTS_METHODS = (
    "index_timestep_zero_isolated",
    "index_timestep_zero_text_start",
    "index_timestep_zero",
    "index",
)
_ROPE_OPTION_KEYS = ("scale_x", "scale_y", "shift_t", "shift_y", "shift_x")


def matches(pipeline_class, transformer_class=""):
    return (str(pipeline_class).startswith("MOSSImage")
            or str(transformer_class) in ("MOSSImage", "MossImageTransformer2DModel"))


_UPSTREAM_MOSS_SUPPORTED = getattr(comfy.supported_models, "MOSSImage", None)


@qfe.console_safe_methods
class _FallbackMOSSImageSupported(comfy.supported_models_base.BASE):
    """Fallback supported_models config when ComfyUI predates MOSSImage."""

    unet_config = {"image_model": "moss_image"}
    sampling_settings = {}
    unet_extra_config = {}
    latent_format = comfy.latent_formats.Flux2
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]
    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    def __init__(self, unet_config):
        super().__init__(unet_config)
        settings = unet_config.get("_qf_sampling_settings")
        if isinstance(settings, dict):
            self.sampling_settings = dict(settings)
        mem_factor = unet_config.get("_qf_memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


_MOSS_SUPPORTED = _UPSTREAM_MOSS_SUPPORTED or _FallbackMOSSImageSupported
_UPSTREAM_MOSS_MODEL = getattr(comfy.model_base, "MOSSImage", None)


@qfe.console_safe_methods
class _FallbackMOSSImage(comfy.model_base.BaseModel):
    """Fallback BaseModel subclass when ComfyUI predates comfy.model_base.MOSSImage."""

    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        super().__init__(model_config, model_type=model_type, device=device, unet_model=None)
        self.memory_usage_factor_conds = ("ref_latents",)


_MOSS_IMAGE_BASE = _UPSTREAM_MOSS_MODEL or _FallbackMOSSImage


def _read_moss_header_channels(weights_path, latent_channels):
    hdr = qfmp.read_safetensors_header(weights_path, FAMILY)
    if not hdr:
        return latent_channels, latent_channels

    in_channels = latent_channels
    for key in ("video_embedder.weight", "model.diffusion_model.video_embedder.weight"):
        if key in hdr:
            entry = hdr[key]
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"qf_native moss-image: header entry {key!r} must be a JSON object: {weights_path}")
            shape = qfmp.validate_shape_dims(
                entry.get("shape"), _MOSS_WEIGHT_MAT_RANK, f"moss-image {key}", weights_path)
            in_channels = shape[1]
            break
    if (in_channels < latent_channels
            or in_channels > _MAX_CONTROL_IN_CHANNELS
            or in_channels % latent_channels != 0):
        raise RuntimeError(
            f"qf_native moss-image: invalid video_embedder in_channels={in_channels}; must be a multiple of "
            f"{latent_channels} in [{latent_channels}, {_MAX_CONTROL_IN_CHANNELS}]")

    out_channels = latent_channels
    for key in ("final_linear_video.weight", "model.diffusion_model.final_linear_video.weight"):
        if key in hdr:
            entry = hdr[key]
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"qf_native moss-image: header entry {key!r} must be a JSON object: {weights_path}")
            shape = qfmp.validate_shape_dims(
                entry.get("shape"), _MOSS_WEIGHT_MAT_RANK, f"moss-image {key}", weights_path)
            if shape[0] != latent_channels:
                raise RuntimeError(
                    f"qf_native moss-image: {key} must have leading dim {latent_channels} "
                    f"(got {shape})")
            out_channels = shape[0]
            break
    return in_channels, out_channels


def _validate_ref_latents_method(method):
    return qfmp.validate_ref_latents_method(
        method, _VALID_REF_LATENTS_METHODS, "moss_image", default=_DEFAULT_REF_LATENTS_METHOD
    )


def _validate_rope_options(raw_opts):
    if raw_opts is None:
        return None
    if not isinstance(raw_opts, dict):
        raise RuntimeError(f"qf_native moss_image: rope_options must be a dict (got {type(raw_opts).__name__})")
    clean = {}
    for k, raw_v in raw_opts.items():
        if k not in _ROPE_OPTION_KEYS:
            raise RuntimeError(
                f"qf_native moss_image: unsupported rope_options key {k!r}; allowed: {_ROPE_OPTION_KEYS}")
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise RuntimeError(f"qf_native moss_image: rope_options[{k!r}] must be numeric (got {raw_v!r})")
        v = float(raw_v)
        if not math.isfinite(v):
            raise RuntimeError(f"qf_native moss_image: rope_options[{k!r}]={v!r} must be finite")
        if k in ("scale_x", "scale_y") and v != 0.0 and (v < _ROPE_SCALE_MIN or v > _ROPE_SCALE_MAX):
            raise RuntimeError(
                f"qf_native moss_image: rope_options[{k!r}]={v} must be 0.0 or in "
                f"[{_ROPE_SCALE_MIN}, {_ROPE_SCALE_MAX}]")
        clean[k] = v
    return clean or None


def _bias_row_to_f32_list_and_digest(bias_tensor, row_idx, expected_text_len):
    return qfmp.bias_row_to_f32_list_and_digest(
        bias_tensor, row_idx, expected_text_len, _MAX_CONTEXT_ATTN_BIAS_LEN, "moss_image",
        require_float=False, skip_all_zero=False,
    )


@qfe.console_safe_methods
class QFMossImageModel(qfmp.QFImageSessionModel, _MOSS_IMAGE_BASE):
    """MOSS-Image wrapper bypassing MOSSImage.extra_conds/diffusion_model and driving C-API native engine."""

    _TAG = "moss_image"
    _SUPPORTS_COND_SELECT = True
    _ENGINE_HAS_DEFAULT_REFINE = True
    _NO_COND_HINT = "wire a MOSS-Image text encoder node"
    _REFUSED_HINT = " (controlnet, noise_concat, concat_mask, and hooks are unsupported)"
    _ENGINE_IGNORED_COND_KEYS = (
        "cross_attn_controlnet", "noise_concat", "concat_mask", "hooks",
    )

    def __init__(self, model_config, engine, device=None):
        self._in_channels = int(
            model_config.unet_config.get("in_channels", model_config.latent_format.latent_channels))
        self._latent_channels = int(model_config.latent_format.latent_channels)
        super().__init__(model_config, engine, device=device)
        self.diffusion_model.arm_concat_shape(self._in_channels)

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_ref_latents_method = None
        self._run_rope_options = None
        self._ctx_biases_by_key = {}
        self._ctx_bias_digests = {}
        self._bound_bias_digests = {}
        self._begin_ref_latents = None

    def concat_cond(self, **kwargs):
        noise = kwargs.get("noise", None)
        latent_ch = int(noise.shape[1]) if noise is not None else self._latent_channels
        channels = self._in_channels - latent_ch
        if channels <= 0 or noise is None:
            return None
        image = kwargs.get("concat_latent_image", None)
        if image is None:
            return noise.new_zeros((noise.shape[0], channels) + noise.shape[2:])
        dev = kwargs.get("device", noise.device)
        image = comfy.utils.common_upscale(
            image.to(dev), noise.shape[-1], noise.shape[-2], "bilinear", "center")
        cond = comfy.utils.resize_to_batch_size(self.process_latent_in(image), noise.shape[0])
        if int(cond.shape[1]) != channels:
            raise RuntimeError(
                f"qf_native moss_image: concat_latent_image after scaling has {int(cond.shape[1])} channels, "
                f"expected {channels} (in_channels={self._in_channels}, latent_channels={int(noise.shape[1])})")
        return cond

    def _check_conds(self, kwargs):
        self._require_step_refs_support(kwargs)

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
            self._check_conds(kwargs)
            out = comfy.model_base.BaseModel.extra_conds(self, **kwargs)

            cross_attn = kwargs.get("cross_attn", None)
            text_len = None
            if cross_attn is not None:
                if getattr(cross_attn, "ndim", 0) != _MOSS_CONTEXT_RANK:
                    raise RuntimeError(
                        f"qf_native moss_image: cross_attn must be 3-D [B, S, D] "
                        f"(got {tuple(getattr(cross_attn, 'shape', ()))})")
                text_len = int(cross_attn.shape[1])
                self._max_ctx_seq = max(self._max_ctx_seq, text_len)

            bias = kwargs.get("context_attention_bias", None)
            if bias is not None:
                _bias_row_to_f32_list_and_digest(bias, 0, text_len)
                out["context_attention_bias"] = comfy.conds.CONDRegular(bias)

            if cross_attn is not None:
                # context_attention_bias is emitted as CONDRegular matching cross_attn seq_len;
                # only wrap c_crossattn for unequal-len concat when no bias requires equal length.
                if "context_attention_bias" in out:
                    out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn)
                else:
                    out.update(self._make_cfg_crossattn_cond(cross_attn))

            raw_method = kwargs.get("reference_latents_method", None)
            canon_method = _validate_ref_latents_method(raw_method)
            ref_latents = kwargs.get("reference_latents", None)
            if ref_latents:
                self._run_has_refs = True
                if len(ref_latents) > qfe.QF_MAX_STEP_REFS:
                    raise RuntimeError(
                        f"qf_native moss_image: at most {qfe.QF_MAX_STEP_REFS} reference_latents supported "
                        f"(got {len(ref_latents)})")
                processed = []
                for lat in ref_latents:
                    if getattr(lat, "ndim", 0) != _MOSS_STEP_LATENT_RANK:
                        raise RuntimeError(
                            f"qf_native moss_image: reference_latents must be 4-D [B, C, H, W] "
                            f"(got {tuple(getattr(lat, 'shape', ()))})")
                    c = int(lat.shape[1])
                    if c not in (self._latent_channels, self._in_channels):
                        raise RuntimeError(
                            f"qf_native moss_image: reference_latent channels={c} must match "
                            f"{self._latent_channels} or {self._in_channels}")
                    scaled = self.process_latent_in(lat)
                    if int(scaled.shape[1]) < self._in_channels:
                        scaled = F.pad(scaled, (0, 0, 0, 0, 0, self._in_channels - int(scaled.shape[1])))
                    qf_cond_select.propagate_latent_provenance(lat, scaled)
                    processed.append(scaled)
                self._run_extra_cond_refs = list(processed)
                out["ref_latents"] = qf_cond_select.wrap_provenance_cond_list(comfy.conds.CONDList(processed))
                out["ref_latents_method"] = comfy.conds.CONDConstant(canon_method)
                self._run_ref_latents_method = canon_method
            elif raw_method is not None:
                out["ref_latents_method"] = comfy.conds.CONDConstant(canon_method)
                self._run_ref_latents_method = canon_method
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def _collect_group_biases(self, ctx, batch, cuuids, kwargs, transformer_options=None):
        bias = kwargs.get("context_attention_bias", None)
        chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
        assigned = []
        seen_in_group = {}
        changed = False
        bias_b = int(bias.shape[0]) if (torch.is_tensor(bias) and bias.ndim >= 2) else 0
        for i in range(batch):
            cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
            ctx_key = self._ctx_key_assigner.key(cuid)
            assigned.append(ctx_key)
            ctx_row = self._slice_ctx_row(ctx, i, kwargs)
            text_len = int(ctx_row.shape[1])
            if bias is not None:
                bias_row_idx = i if bias_b == batch else ((i // b_lat) if (b_lat > 1 and bias_b == chunks) else i)
                vals, digest = _bias_row_to_f32_list_and_digest(bias, bias_row_idx, text_len)
                if ctx_key in seen_in_group:
                    if seen_in_group[ctx_key] != digest:
                        raise RuntimeError(
                            f"qf_native moss_image: conflicting context_attention_bias within batch for "
                            f"cfg_context_key={ctx_key}")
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
                            f"qf_native moss_image: conflicting context_attention_bias within batch for "
                            f"cfg_context_key={ctx_key}")
                else:
                    seen_in_group[ctx_key] = None
                if ctx_key in self._bound_bias_digests:
                    self._ctx_biases_by_key.pop(ctx_key, None)
                    self._ctx_bias_digests.pop(ctx_key, None)
                    changed = True
        if len(self._ctx_biases_by_key) > _MAX_CONTEXT_ATTN_BIASES:
            raise RuntimeError(
                f"qf_native moss_image: context_attention_biases exceeds maximum {_MAX_CONTEXT_ATTN_BIASES} entries "
                f"(got {len(self._ctx_biases_by_key)})")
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
            self._begin_ref_latents = list(incoming_refs)
        elif getattr(self, "_run_extra_cond_refs", None):
            self._begin_ref_latents = list(self._run_extra_cond_refs)
        elif not eff_preserve:
            self._begin_ref_latents = None
        ro = transformer_options.get("rope_options") if isinstance(transformer_options, dict) else None
        self._run_rope_options = _validate_rope_options(ro)
        if kwargs.get("ref_latents_method") is not None:
            self._run_ref_latents_method = _validate_ref_latents_method(kwargs.get("ref_latents_method"))
        elif kwargs.get("ref_latents") and self._run_ref_latents_method is None:
            self._run_ref_latents_method = _DEFAULT_REF_LATENTS_METHOD

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = dict(self.residency_opts())
        if self._run_ref_latents_method is not None:
            opts["ref_latents_method"] = self._run_ref_latents_method
        if self._run_rope_options is not None:
            opts["rope_options"] = dict(self._run_rope_options)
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
        qfe.info(f"[qf_native] MOSS_IMAGE SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
                 f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)}")

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        self._qf_conds_done = True
        sigma = t
        ctx = c_crossattn
        if ctx is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but the native session consumes no "
                "control input - it would be silently ignored, so it is refused.")
        if c_concat is not None:
            if self._in_channels <= int(x.shape[1]):
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_concat conditioning requires widened in_channels > "
                    f"{int(x.shape[1])} (model in_channels={self._in_channels}).")
        try:
            dev = x.device
            x_bf = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            if ctx.dtype != torch.bfloat16 or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=torch.bfloat16)
            if c_concat is not None:
                cc = c_concat.to(device=dev, dtype=torch.bfloat16)
                if (cc.ndim != x_bf.ndim or int(cc.shape[0]) != int(x_bf.shape[0])
                        or tuple(cc.shape[2:]) != tuple(x_bf.shape[2:])
                        or int(x_bf.shape[1]) + int(cc.shape[1]) != self._in_channels):
                    raise RuntimeError(
                        f"qf_native {self._TAG}: c_concat shape {tuple(cc.shape)} incompatible with "
                        f"x={tuple(x_bf.shape)} and model in_channels={self._in_channels}")
                xin = torch.cat([x_bf, cc], dim=1)
            else:
                if int(x_bf.shape[1]) != self._in_channels:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: latent channels={int(x_bf.shape[1])} != "
                        f"in_channels={self._in_channels}; wire concat_cond when in_channels > "
                        f"{self._latent_channels}")
                xin = x_bf

            batch = int(xin.shape[0])
            self._max_ctx_seq = max(self._max_ctx_seq, int(ctx.shape[1]))
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            assigned_keys, bias_changed = self._collect_group_biases(
                ctx, batch, cuuids, kwargs, transformer_options=transformer_options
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
            if opening or bias_changed:
                self._stage_schedule(transformer_options, self._TAG)
                self._prepare_begin_context(
                    xin, ctx, transformer_options, kwargs, preserve_cached_refs=(not opening)
                )
                if opening:
                    self._step_i = 0
                    self._sess_denoise = 0
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    ctx,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    keys_pair=b2_keys,
                    bias_pair=b2_biases,
                    reset_existing=opening,
                    preserve_step_state=(not opening),
                )
                self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs))
                self._qf_needs_begin = False

            out_shape = (batch, self._latent_channels) + tuple(int(d) for d in x.shape[2:])
            self._out = self._ensure_scratch("_out", out_shape, torch.bfloat16, dev)
            dispatched = batch == 2 and (not step0_b2_refused) and self._dispatch_cfg_parallel_b2(
                xin,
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
                squeeze_t1=False,
                reopen_begin_fn=lambda: self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs)),
                pre_parsed=pre_parsed,
            )
            if not dispatched:
                for i in range(batch):
                    qfmp._interrupt_poll_end_session_on_raise(self._qf)
                    xi = xin[i:i + 1].contiguous()
                    oi = self._out[i:i + 1]
                    ci = self._slice_ctx_row(ctx, i, kwargs)
                    ctx_key = assigned_keys[i]
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    p = self.build_step_params(xi, oi, ci, step_index, ctx_key, sig_i, dev)
                    self._denoise_group(p, i, xi, ci, kwargs, step_index, ctx_key)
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


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        config_path = os.path.join(bundle_dir, "transformer", "config.json") if bundle_dir else ""
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native moss-image: transformer config missing: {config_path}")
        with open(config_path, encoding="utf-8") as fh:
            cfg_doc = json.load(fh)
        latent_channels = int(
            cfg_doc.get("latent_channels", _MOSS_SUPPORTED.latent_format.latent_channels))
        in_channels, _ = _read_moss_header_channels(transformer1_path, latent_channels)
        unet_cfg = {
            "image_model": "moss_image",
            "disable_unet_model_creation": True,
            "in_channels": in_channels,
        }
        mf_path = os.path.join(bundle_dir, "qf_native.json") if bundle_dir else ""
        if os.path.isfile(mf_path):
            with open(mf_path, encoding="utf-8") as fh:
                mf_doc = json.load(fh)
            if isinstance(mf_doc, dict):
                if isinstance(mf_doc.get("sampling_settings"), dict):
                    unet_cfg["_qf_sampling_settings"] = dict(mf_doc["sampling_settings"])
                if mf_doc.get("memory_usage_factor") is not None:
                    unet_cfg["_qf_memory_usage_factor"] = float(mf_doc["memory_usage_factor"])
        return qfmp.family_build(
            deps, transformer1_path,
            {"model_arch": "moss_image", "config_path": config_path},
            _MOSS_SUPPORTED,
            unet_cfg,
            QFMossImageModel,
            f"[qf_native] loaded QuantFuncMOSSImageLoader package={os.path.basename(transformer1_path)} "
            f"(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
