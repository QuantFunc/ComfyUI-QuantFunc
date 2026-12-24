"""qf_h3_image_modelpatcher -- MiniMax-H3-Image family seam for QuantFunc PC Engine.

Binds frozen 25-symbol qf_* C-API:
  - session begin: sample_sigmas, optional av_conds (image only), text_vision_row_ranges
  - step: 5-D [1, C, 1, H_pad, W_pad] via qf_xfm_step (zero-pad/crop for odd H/W)
  - PDD head bank grid loaded from checkpoint __metadata__["config"] or config.json
"""
import json
import math
import os

import torch
import torch.nn.functional as F
import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.model_sampling
import comfy.supported_models
import comfy.supported_models_base

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype

FAMILY = "minimax-h3-image"

_PDD_CONFIG_MAX_BYTES = 64 * 1024
_PDD_MAX_STEPS = 64
_MIN_SIGMAS_LEN = 2
_MAX_SIGMAS_LEN = 1024
_VIDEO_LATENT_NDIM = 5
_C_CROSSATTN_NDIM = 3


def matches(pipeline_class, transformer_class=""):
    return (str(pipeline_class) in ("MiniMaxH3ImagePipeline", "MiniMaxH3Image")
            or str(transformer_class) in ("MiniMaxH3ImageTransformer3DModel", "MiniMaxH3ImageModel"))


def _resolve_h3_image_sampling_cls():
    try:
        from comfy.ldm.minimax.sampling import MiniMaxH3ImageModelSampling as upstream_cls
        return upstream_cls
    except ImportError:
        return None


@qfe.console_safe_methods
class _FallbackMiniMaxH3ImageModelSampling(
    comfy.model_sampling.ModelSamplingDiscreteFlow,
    comfy.model_sampling.CONST,
):
    """Fallback PDD sigma grid sampling when ComfyUI predates MiniMaxH3ImageModelSampling."""

    def __init__(self, model_config):
        torch.nn.Module.__init__(self)
        pdd_sigmas = model_config.unet_config["pdd_sigmas"]
        self.register_buffer("grid", torch.tensor(pdd_sigmas, dtype=torch.float32).flip(0))
        self.set_noise_scale(model_config.sampling_settings.get("noise_scale", 1.0))
        self.set_parameters()

    def sigma(self, timestep):
        grid = self.grid.to(timestep.device)
        n = grid.shape[0] - 1
        pos = (timestep / self.multiplier).clamp(0.0, 1.0) * n
        i = pos.floor().long().clamp(max=n - 1)
        return torch.lerp(grid[i], grid[i + 1], pos - i)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return float(self.sigma(torch.tensor((1.0 - percent) * self.multiplier)))


_UPSTREAM_H3_IMAGE_SUPPORTED = getattr(comfy.supported_models, "MiniMaxH3Image", None)
_BASE_H3_SUPPORTED = getattr(comfy.supported_models, "MiniMaxH3", comfy.supported_models_base.BASE)
_H3_IMAGE_SAMPLING_CLS = _resolve_h3_image_sampling_cls() or _FallbackMiniMaxH3ImageModelSampling


@qfe.console_safe_methods
class _FallbackMiniMaxH3ImageSupported(_BASE_H3_SUPPORTED):
    """Fallback supported_models config when ComfyUI predates MiniMaxH3Image."""

    unet_config = {"image_model": "minimax_h3_image"}
    sampling_settings = {}
    latent_format = comfy.latent_formats.MiniMaxH3Video
    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    def __init__(self, unet_config):
        super().__init__(unet_config)
        mem_factor = unet_config.get("_qf_memory_usage_factor")
        if mem_factor is not None:
            self.memory_usage_factor = float(mem_factor)


_H3_IMAGE_SUPPORTED = _UPSTREAM_H3_IMAGE_SUPPORTED or _FallbackMiniMaxH3ImageSupported
_UPSTREAM_H3_IMAGE_MODEL = getattr(comfy.model_base, "MiniMaxH3Image", None)


@qfe.console_safe_methods
class _FallbackMiniMaxH3Image(comfy.model_base.BaseModel):
    """Fallback BaseModel subclass when ComfyUI predates comfy.model_base.MiniMaxH3Image."""

    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        super().__init__(model_config, model_type=model_type, device=device, unet_model=None)
        self.model_sampling = _H3_IMAGE_SAMPLING_CLS(model_config)


_H3_IMAGE_BASE = _UPSTREAM_H3_IMAGE_MODEL or _FallbackMiniMaxH3Image


def _validate_pdd_values(pdd_steps, pdd_sigmas, source_label):
    if isinstance(pdd_steps, bool) or not isinstance(pdd_steps, int):
        raise RuntimeError(f"qf_native minimax-h3-image: {source_label} pdd_steps must be an int (got {pdd_steps!r})")
    if pdd_steps < 1 or pdd_steps > _PDD_MAX_STEPS:
        raise RuntimeError(
            f"qf_native minimax-h3-image: {source_label} pdd_steps={pdd_steps} out of range [1, {_PDD_MAX_STEPS}]")
    if not isinstance(pdd_sigmas, list) or len(pdd_sigmas) != pdd_steps + 1:
        got_len = len(pdd_sigmas) if isinstance(pdd_sigmas, list) else type(pdd_sigmas).__name__
        raise RuntimeError(
            f"qf_native minimax-h3-image: {source_label} pdd_sigmas must have length pdd_steps+1="
            f"{pdd_steps + 1} (got {got_len})")
    out = []
    for raw_v in pdd_sigmas:
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise RuntimeError(f"qf_native minimax-h3-image: {source_label} non-numeric pdd_sigmas entry {raw_v!r}")
        v = float(raw_v)
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise RuntimeError(
                f"qf_native minimax-h3-image: {source_label} pdd_sigmas value {v!r} must be finite in [0.0, 1.0]")
        out.append(v)
    for idx in range(len(out) - 1):
        if not (out[idx] > out[idx + 1]):
            raise RuntimeError(
                f"qf_native minimax-h3-image: {source_label} pdd_sigmas must be strictly decreasing "
                f"(index {idx}: {out[idx]} <= {out[idx + 1]})")
    return pdd_steps, out


def _find_header_shape(hdr, keys, expected_ndim, weights_path):
    for key in keys:
        if key in hdr:
            entry = hdr[key]
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"qf_native minimax-h3-image: header entry {key!r} must be a JSON object: {weights_path}")
            return qfmp.validate_shape_dims(entry.get("shape"), expected_ndim, f"minimax-h3-image {key}", weights_path)
    return None


def _resolve_pdd_config(weights_path, config_path):
    with open(config_path, encoding="utf-8") as fh:
        cfg_doc = json.load(fh)
    if not isinstance(cfg_doc, dict):
        raise RuntimeError(f"qf_native minimax-h3-image: transformer config must be a JSON object: {config_path}")

    hdr = qfmp.read_safetensors_header(weights_path, FAMILY)
    meta = hdr.get("__metadata__") or {}
    raw_cfg = meta.get("config") if isinstance(meta, dict) else None
    if isinstance(raw_cfg, str) and raw_cfg.strip():
        raw_bytes = raw_cfg.encode("utf-8")
        if len(raw_bytes) > _PDD_CONFIG_MAX_BYTES:
            raise RuntimeError(
                f"qf_native minimax-h3-image: checkpoint metadata config exceeds {_PDD_CONFIG_MAX_BYTES} bytes")
        try:
            meta_doc = json.loads(raw_cfg)
        except ValueError as exc:
            raise RuntimeError(
                f"qf_native minimax-h3-image: corrupted __metadata__['config'] JSON in {weights_path}: {exc}"
            ) from exc
        if not isinstance(meta_doc, dict):
            raise RuntimeError(
                f"qf_native minimax-h3-image: __metadata__['config'] must be a JSON object in {weights_path}")
        xfm_doc = meta_doc.get("transformer") if isinstance(meta_doc.get("transformer"), dict) else meta_doc
        pdd_steps, pdd_sigmas = _validate_pdd_values(
            xfm_doc.get("pdd_steps"), xfm_doc.get("pdd_sigmas"), f"{os.path.basename(weights_path)} metadata")
    else:
        pdd_steps, pdd_sigmas = _validate_pdd_values(
            cfg_doc.get("pdd_steps"), cfg_doc.get("pdd_sigmas"), os.path.basename(config_path))

    vo_shape = _find_header_shape(
        hdr, ("final_layer.video_out.weight", "model.diffusion_model.final_layer.video_out.weight"), 2, weights_path)
    vp_shape = _find_header_shape(
        hdr, ("video_patch_proj.weight", "model.diffusion_model.video_patch_proj.weight"), 2, weights_path)
    if vo_shape is not None and vp_shape is not None and vp_shape[1] > 0:
        want_rows = pdd_steps * vp_shape[1]
        if vo_shape[0] != want_rows:
            raise RuntimeError(
                f"qf_native minimax-h3-image: final_layer.video_out.weight rows={vo_shape[0]} "
                f"!= pdd_steps({pdd_steps}) * patch_ch({vp_shape[1]})")

    mem_factor = cfg_doc.get("memory_usage_factor")
    return pdd_steps, pdd_sigmas, (float(mem_factor) if mem_factor is not None else None)


def _validate_sample_sigmas(raw_sigmas):
    if raw_sigmas is None:
        raise RuntimeError(
            "qf_native minimax_h3_image: sample_sigmas is required in transformer_options for PDD head blending.")
    if torch.is_tensor(raw_sigmas):
        if raw_sigmas.dtype == torch.bool:
            raise RuntimeError("qf_native minimax_h3_image: sample_sigmas tensor must not have bool dtype")
        raw_vals = raw_sigmas.detach().reshape(-1).tolist()
    elif isinstance(raw_sigmas, (str, bytes)):
        raise RuntimeError(f"qf_native minimax_h3_image: sample_sigmas must be a numeric sequence, got {type(raw_sigmas).__name__}")
    else:
        try:
            raw_vals = list(raw_sigmas)
        except TypeError as exc:
            raise RuntimeError(
                f"qf_native minimax_h3_image: sample_sigmas must be iterable (got {type(raw_sigmas).__name__})") from exc
    vals = []
    for idx, raw_v in enumerate(raw_vals):
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise RuntimeError(
                f"qf_native minimax_h3_image: sample_sigmas[{idx}]={raw_v!r} must be a finite number (not bool)")
        vals.append(float(raw_v))
    if len(vals) < _MIN_SIGMAS_LEN or len(vals) > _MAX_SIGMAS_LEN:
        raise RuntimeError(
            f"qf_native minimax_h3_image: sample_sigmas length must be in [{_MIN_SIGMAS_LEN}, {_MAX_SIGMAS_LEN}] "
            f"(got {len(vals)})")
    for idx, v in enumerate(vals):
        if not math.isfinite(v) or v < 0.0:
            raise RuntimeError(
                f"qf_native minimax_h3_image: sample_sigmas[{idx}]={v!r} must be finite and non-negative")
    for idx in range(len(vals) - 1):
        if vals[idx] < vals[idx + 1]:
            raise RuntimeError(
                f"qf_native minimax_h3_image: sample_sigmas must be non-increasing "
                f"(index {idx}: {vals[idx]} < {vals[idx + 1]})")
    return vals


_token_tags_to_vision_ranges = qf_cond_select.token_tags_to_vision_ranges


_H3_IMAGE_PAYLOAD_CACHE = {}
qfe._qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_h3_image_modelpatcher.payload_cache",
    offload_vram=None,
    release_all=lambda _ctx=None: _H3_IMAGE_PAYLOAD_CACHE.clear() or 0,
    holds_gpu_resources=False,
    symbols=("_H3_IMAGE_PAYLOAD_CACHE",),
)


@qfe.console_safe_methods
class _H3ImagePayloadMixin:
    """CFG-parallel-aware payload wrapper for MiniMax-H3-Image refs and text tags."""

    def __init__(self, cond, *, cfg_parallel_enabled=False):
        super().__init__(cond)
        self._qf_cfg_parallel_enabled = bool(cfg_parallel_enabled)
        self._cached_vision_ranges = None

    def _copy_with(self, cond):
        copied = self.__class__(cond, cfg_parallel_enabled=self._qf_cfg_parallel_enabled)
        if (
            isinstance(self.cond, dict)
            and isinstance(cond, dict)
            and cond.get("text_token_tags") is self.cond.get("text_token_tags")
        ):
            copied._cached_vision_ranges = self._cached_vision_ranges
        return copied

    def _vision_ranges(self):
        cached = self._cached_vision_ranges
        if cached is not None:
            return cached
        p = self.cond if isinstance(self.cond, dict) else None
        tags = p.get("text_token_tags") if isinstance(p, dict) else None
        vr = tuple((int(s), int(n)) for s, n in qf_cond_select.token_tags_to_vision_ranges(tags))
        self._cached_vision_ranges = vr
        return vr

    @staticmethod
    def _tensors_equal(t0, t1):
        if t0 is t1:
            return True
        is_ten0 = torch.is_tensor(t0)
        is_ten1 = torch.is_tensor(t1)
        if is_ten0 != is_ten1:
            return False
        if not is_ten0:
            return bool(t0 == t1)
        if tuple(t0.shape) != tuple(t1.shape) or t0.dtype != t1.dtype:
            return False
        if t0.device == t1.device:
            return bool(torch.equal(t0, t1))
        return bool(torch.equal(t0.detach().to(device="cpu"), t1.detach().to(device="cpu")))

    def can_concat(self, other):
        if not isinstance(other, _H3ImagePayloadMixin):
            return False
        if not (
            bool(getattr(self, "_qf_cfg_parallel_enabled", False))
            and bool(getattr(other, "_qf_cfg_parallel_enabled", False))
        ):
            return False
        p0 = self.cond if isinstance(self.cond, dict) else None
        p1 = getattr(other, "cond", None)
        if not isinstance(p0, dict) or not isinstance(p1, dict):
            return False
        refs0 = p0.get("refs") or ()
        refs1 = p1.get("refs") or ()
        if len(refs0) != len(refs1):
            return False
        for r0, r1 in zip(refs0, refs1, strict=True):
            if not isinstance(r0, dict) or not isinstance(r1, dict):
                return False
            if r0.get("kind") != r1.get("kind"):
                return False
            if not self._tensors_equal(r0.get("latent"), r1.get("latent")):
                return False
        if self._vision_ranges() != other._vision_ranges():
            return False
        return True

    def concat(self, others):
        return self.cond


def _get_h3_image_payload_cls():
    base = getattr(getattr(comfy, "conds", None), "CONDConstant", None)
    if not isinstance(base, type):
        base = qfmp._get_cond_constant_base()
    cls = _H3_IMAGE_PAYLOAD_CACHE.get(base)
    if cls is None:
        class _H3ImagePayload(_H3ImagePayloadMixin, base):
            pass

        cls = _H3ImagePayload
        _H3_IMAGE_PAYLOAD_CACHE[base] = cls
    return cls


_H3ImagePayload = _get_h3_image_payload_cls()


@qfe.console_safe_methods
class QFH3ImageModel(qfmp.QFImageSessionModel, _H3_IMAGE_BASE):
    """MiniMax-H3-Image wrapper driving qf_xfm_session_begin + qf_xfm_step on 5-D [1, 24, 1, H, W] latents."""

    _TAG = "minimax_h3_image"
    _SUPPORTS_COND_SELECT = True
    _NO_COND_HINT = "wire MiniMaxH3ImageConditioning."
    _REFUSED_HINT = " (only cross_attn, image-kind minimax_refs, and minimax_token_tags are consumed)"
    _SCRATCH_ATTRS = ("_out", "_out_padded")
    _ENGINE_HAS_DEFAULT_REFINE = False
    _ENGINE_IGNORED_COND_KEYS = (
        "minimax_keyframes", "denoise_mask", "concat_mask", "noise_concat",
        "concat_latent_image", "cross_attn_controlnet",
        "minimax_visual_cond_noise_aug", "minimax_audio_cond_noise_aug",
    )

    def _is_cfg_parallel_capable(self):
        devs = self._parallel_devices()
        world = len(devs)
        return (
            world >= 2
            and (world % 2) == 0
            and self._parallel_strategy() in ("auto", "cfg_parallel", "hybrid_cfg_sp")
        )

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._kf_keep = []
        self._sample_sigmas = None
        self._bound_payload = {}
        self._bound_ref_count = 0

    def scale_latent_inpaint(self, *args, **kwargs):
        raise RuntimeError(
            "qf_native minimax_h3_image: masked inpainting (denoise_mask) is not supported on this seam.")

    def process_latent_in(self, latent):
        return self.latent_format.process_in(latent)

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG.upper(), "qf_xfm_step")
        return comfy.model_base.BaseModel.process_latent_out(self, latent)

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
            noise = kwargs.get("noise")
            if noise is not None:
                allow_b2 = self._is_cfg_parallel_capable()
                nb = int(noise.shape[0]) if getattr(noise, "ndim", 0) > 0 else 0
                if (
                    getattr(noise, "ndim", 0) != _VIDEO_LATENT_NDIM
                    or int(noise.shape[2]) != 1
                    or not (nb == 1 or (nb == 2 and allow_b2))
                ):
                    raise RuntimeError(
                        f"qf_native minimax_h3_image: noise latent must be 5-D [1, C, 1, H, W] "
                        f"(got {tuple(getattr(noise, 'shape', ()))})")

            payload = {}
            refs = kwargs.get("minimax_refs")
            if refs is not None:
                if not isinstance(refs, (list, tuple)):
                    raise RuntimeError(
                        f"qf_native minimax_h3_image: minimax_refs must be a list/tuple (got {type(refs).__name__})")
                for ref in refs:
                    kind = ref.get("kind") if isinstance(ref, dict) else None
                    if kind != "image":
                        raise RuntimeError(
                            f"qf_native minimax_h3_image: minimax_refs only allows kind='image' (got {kind!r})")
                    lat = ref.get("latent")
                    if lat is None or getattr(lat, "ndim", 0) != _VIDEO_LATENT_NDIM:
                        raise RuntimeError(
                            f"qf_native minimax_h3_image: image ref lacks a 5-D latent "
                            f"(got {type(lat).__name__}{getattr(lat, 'shape', '')})")
                    if int(lat.shape[0]) != 1 or int(lat.shape[2]) != 1:
                        raise RuntimeError(
                            f"qf_native minimax_h3_image: image ref must be [1, C, 1, H, W] "
                            f"(got {tuple(lat.shape)})")
                    if ref.get("audio_latent") is not None:
                        raise RuntimeError("qf_native minimax_h3_image: audio_latent is forbidden on image refs")
                payload["refs"] = refs
                if refs:
                    self._run_has_refs = True
                    self._run_extra_minimax_payload = dict(payload)

            tags = kwargs.get("minimax_token_tags")
            if tags is not None:
                payload["text_token_tags"] = tags

            out = {}
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                if getattr(cross_attn, "ndim", 0) != _C_CROSSATTN_NDIM:
                    raise RuntimeError(
                        f"qf_native minimax_h3_image: cross_attn must be 3-D [B, S, D] "
                        f"(got {tuple(getattr(cross_attn, 'shape', ()))})")
                out.update(self._make_cfg_crossattn_cond(cross_attn))
                c_len = int(cross_attn.shape[1])
                self._max_ctx_seq = max(self._max_ctx_seq, c_len)
                prev_min = getattr(self, "_min_ctx_seq", None)
                self._min_ctx_seq = c_len if prev_min is None else min(prev_min, c_len)
            out["minimax_payload"] = _get_h3_image_payload_cls()(
                payload, cfg_parallel_enabled=self._is_cfg_parallel_capable()
            )
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs):
        super()._prepare_begin_context(xin, ctx, transformer_options, kwargs)
        allow_b2 = self._is_cfg_parallel_capable()
        batch_x = int(xin.shape[0]) if getattr(xin, "ndim", 0) > 0 else 0
        if (
            xin.ndim != _VIDEO_LATENT_NDIM
            or int(xin.shape[2]) != 1
            or not (batch_x == 1 or (batch_x == 2 and allow_b2))
        ):
            raise RuntimeError(
                f"qf_native minimax_h3_image: requires 5-D [1, C, 1, H, W] latent "
                f"(got {tuple(xin.shape)})")
        sigmas = transformer_options.get("sample_sigmas") if isinstance(transformer_options, dict) else None
        self._sample_sigmas = _validate_sample_sigmas(sigmas)
        self._bound_payload = dict(kwargs.get("minimax_payload") or {})
        if not self._bound_payload.get("refs") and getattr(self, "_run_extra_minimax_payload", None):
            cached_refs = self._run_extra_minimax_payload.get("refs")
            if cached_refs:
                self._bound_payload["refs"] = list(cached_refs)
        self._capture_cond_select_options(transformer_options)

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = {
            **self.residency_opts(),
            "sample_sigmas": list(self._sample_sigmas),
        }
        self._kf_keep = []
        try:
            conds = []
            visual_orig_latents = []
            refs = self._bound_payload.get("refs") or []
            self._bound_ref_count = len(refs)
            for ref in refs:
                if ref.get("kind") != "image":
                    raise RuntimeError(
                        f"qf_native minimax_h3_image: minimax_refs only allows kind='image' (got {ref.get('kind')!r})")
                lat = ref.get("latent")
                if lat is None or getattr(lat, "ndim", 0) != _VIDEO_LATENT_NDIM:
                    raise RuntimeError("qf_native minimax_h3_image: image ref lacks a 5-D latent")
                visual_orig_latents.append(lat)
                if not lat.is_cuda and x_group.is_cuda:
                    lat = lat.to(x_group.device)
                lat = lat.contiguous()
                self._kf_keep.append(lat)
                conds.append({
                    "kind": "image",
                    "latent_ptr": hex(lat.data_ptr()),
                    "latent_dims": [int(d) for d in lat.shape],
                    "latent_dtype": int(_qf_dtype(lat.dtype)),
                })
            if conds:
                opts["av_conds"] = conds
            tags = self._bound_payload.get("text_token_tags")
            ranges = qf_cond_select.token_tags_to_vision_ranges(tags)
            if ranges:
                opts["text_vision_row_ranges"] = ranges
            qf_cond_select.apply_h3_av_cond_select(
                opts,
                attachment=self._effective_cond_select_options(),
                conds=conds,
                patch_hw=(2, 2),
                temporal_grid=qf_cond_select.IMAGE_TEMPORAL_GRID,
                text_token_tags=tags,
                min_ctx_seq=getattr(self, "_min_ctx_seq", None),
                max_ctx_seq=max_seq,
                warn_mismatch_fn=lambda mn, mx: qfe.say(
                    f"[qf_native] minimax_h3_image: skipping text_keep_plan because positive and negative "
                    f"prompt lengths differ ({mn} != {mx})."
                ),
                visual_orig_latents=visual_orig_latents,
            )

            session = self._open_native_session(
                self._TAG,
                (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2])),
                _qf_dtype(ctx_group.dtype),
                int(x_group.shape[-1]) * scale,
                int(x_group.shape[-2]) * scale,
                opts,
                latent_dims=tuple(int(d) for d in x_group.shape),
            )
        finally:
            self._kf_keep = []
        qfe.info(f"[qf_native] MINIMAX_H3_IMAGE SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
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
            raise RuntimeError(
                f"qf_native {self._TAG}: c_concat conditioning is not part of the {self._TAG} seam - "
                "remove the node feeding it.")
        batch_in = int(x.shape[0]) if getattr(x, "ndim", 0) > 0 else 0
        if (
            getattr(x, "ndim", 0) != _VIDEO_LATENT_NDIM
            or int(x.shape[2]) != 1
            or batch_in < 1
        ):
            raise RuntimeError(
                f"qf_native {self._TAG}: expects 5-D [B, C, 1, H, W] latent with B >= 1 "
                f"(got {tuple(getattr(x, 'shape', ()))})")
        try:
            dev = x.device
            x_bf = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            if ctx.dtype != torch.bfloat16 or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=torch.bfloat16)
            orig_h = int(x_bf.shape[-2])
            orig_w = int(x_bf.shape[-1])
            pad_h = orig_h % 2
            pad_w = orig_w % 2
            xin = F.pad(x_bf, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x_bf

            batch = int(xin.shape[0])
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_cur=sig_vals[0])
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            pre_parsed = None
            step0_b2_refused = False
            if getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None:
                self._stage_schedule(transformer_options, self._TAG)
                self._prepare_begin_context(xin, ctx, transformer_options, kwargs)
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    ctx,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    trim_by_mask=True,
                    reset_existing=True,
                )
                self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs))
                self._qf_needs_begin = False
            else:
                now_refs = len((kwargs.get("minimax_payload") or {}).get("refs") or [])
                if now_refs != self._bound_ref_count:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cond group carries {now_refs} refs but session bound "
                        f"{self._bound_ref_count} - minimax_refs bind session-wide.")

            self._out_padded = self._ensure_scratch("_out_padded", xin.shape, xin.dtype, xin.device)
            dispatched = (not step0_b2_refused) and self._dispatch_cfg_parallel_b2(
                xin,
                self._out_padded,
                ctx,
                sig_vals[0],
                step_index,
                dev,
                transformer_options=transformer_options,
                kwargs=kwargs,
                sig_vals=sig_vals,
                trim_by_mask=True,
                squeeze_t1=False,
                reopen_begin_fn=lambda: self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs)),
                pre_parsed=pre_parsed,
            )
            if not dispatched:
                chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
                for i in range(batch):
                    qfmp._interrupt_poll_end_session_on_raise(self._qf)
                    xi = xin[i:i + 1].contiguous()
                    oi = self._out_padded[i:i + 1]
                    ci = self._slice_ctx_row(ctx, i, kwargs)
                    cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
                    ctx_key = self._ctx_key_assigner.key(cuid)
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    p = self.build_step_params(xi, oi, ci, step_index, ctx_key, sig_i, dev)
                    self._denoise_group(p, i, xi, ci, kwargs, step_index, ctx_key)
                    self._qf.step_count += 1
                    self._sess_denoise += 1

            self._out = self._out_padded[:, :, :, :orig_h, :orig_w]
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self.model_sampling.calculate_denoised(sigma, self._out.float(), x)
        except BaseException as exc:
            self._recover_after_error(exc)
            raise


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        config_path = os.path.join(bundle_dir, "transformer", "config.json") if bundle_dir else ""
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native minimax-h3-image: transformer config missing: {config_path}")
        pdd_steps, pdd_sigmas, mem_factor = _resolve_pdd_config(transformer1_path, config_path)
        unet_cfg = {
            "image_model": "minimax_h3_image",
            "disable_unet_model_creation": True,
            "pdd_steps": pdd_steps,
            "pdd_sigmas": pdd_sigmas,
        }
        if mem_factor is not None:
            unet_cfg["_qf_memory_usage_factor"] = mem_factor
        return qfmp.family_build(
            deps, transformer1_path,
            {"model_arch": "minimax_h3_image", "config_path": config_path},
            _H3_IMAGE_SUPPORTED,
            unet_cfg,
            QFH3ImageModel,
            f"[qf_native] loaded QuantFuncH3ImageLoader package={os.path.basename(transformer1_path)} "
            f"(create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
