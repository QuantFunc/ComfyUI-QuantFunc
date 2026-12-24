"""qf_wan_modelpatcher -- Wan 2.2 ONLY (A14B T2V/I2V & TI2V-5B) family seam for QuantFunc PC Engine.

Strictly supports Wan 2.2 checkpoints (ComfyUI and Diffusers naming) and rejects all Wan 2.1 variants
(1.3B, CLIP I2V, VACE, Camera, S2V, HuMo, Animate, SCAIL, RelayVSR, WanDancer) fail-closed.
All numeric geometry and validation bounds are loaded from configs/wan-2.2/qf_native.json.
"""
import math
import os
import re

import torch
import torch.nn.functional as F
import comfy.conds
import comfy.model_base
import comfy.supported_models
import comfy.utils

from ...runtime_policy import _engine_facade as qfe
from ...introspection import safetensors_header as qfh
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype, QFSessionModelMixin

FAMILY = "wan"

_CONFIG_RELDIR = os.path.join("configs", "wan-2.2")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"
_STRIP_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_ROPE_OPTION_KEYS = ("scale_t", "scale_x", "scale_y", "shift_t", "shift_y", "shift_x")
_ROPE_SCALE_KEYS = ("scale_t", "scale_x", "scale_y")
_BLOCK_IDX_RE = re.compile(r"^blocks\.(\d+)\.")


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    low_p = p.lower()
    low_t = t.lower()
    if "wan21" in low_p or "wan2.1" in low_p or "vace" in low_p or "wan21" in low_t or "wan2.1" in low_t:
        return False
    return (
        p in ("WanPipeline", "WanImageToVideoPipeline", "QuantFuncWanPipeline")
        or t in ("WanTransformer3DModel", "QuantFuncWanTransformer3DModel", "WanModel")
    )


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_wan22_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _find_first_entry(stripped, candidates):
    for key in candidates:
        if key in stripped:
            return key, stripped[key]
    return None, None


def _require_wan22_checkpoint(weights_path, manifest=None, *, lib=None):
    """Fail-closed safetensors header validation: accepts only Wan 2.2 (A14B T2V/I2V, TI2V-5B)."""
    doc = manifest if isinstance(manifest, dict) else _load_wan22_manifest()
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
        allowed = list(doc.get("allowed_geometries") or ())
        base_low = os.path.basename(str(weights_path)).lower()
        picked = None
        for spec in allowed:
            vname = str(spec.get("variant") or "").lower()
            if ("ti2v" in base_low or "5b" in base_low) and "ti2v" in vname:
                picked = spec
                break
            if "i2v" in base_low and "ti2v" not in base_low and "i2v" in vname and "ti2v" not in vname:
                picked = spec
                break
        if picked is None and allowed:
            picked = allowed[0]
        if picked is not None:
            return {
                "variant": str(picked["variant"]),
                "dim": int(picked["dim"]),
                "in_dim": int(picked["in_dim"]),
                "out_dim": int(picked["out_dim"]),
                "ffn_dim": int(picked["ffn_dim"]),
                "num_layers": int(picked["num_layers"]),
                "naming": "sealed",
                "sealed": True,
            }
        return {"variant": "a14b_t2v", "dim": 0, "in_dim": 0, "out_dim": 0, "ffn_dim": 0, "num_layers": 0, "naming": "sealed", "sealed": True}

    stripped = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        stripped[qfmp.strip_tensor_prefix(k, _STRIP_PREFIXES)] = v

    excluded = tuple(doc.get("exclude_tensor_hints") or ())
    for hint in excluded:
        if hint in stripped or any(hint in sk for sk in stripped):
            raise RuntimeError(
                f"qf_native {FAMILY}: checkpoint matches unsupported Wan 2.1 / extension hint {hint!r} "
                f"(only Wan 2.2 A14B T2V/I2V and TI2V-5B are supported): {weights_path}"
            )

    has_comfy = "head.modulation" in stripped and "head.head.weight" in stripped
    has_diffusers = "scale_shift_table" in stripped and "proj_out.weight" in stripped
    if not (has_comfy or has_diffusers):
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint lacks Wan 2.2 head/output tensors "
            f"(expected head.modulation + head.head.weight or scale_shift_table + proj_out.weight): {weights_path}"
        )
    naming = "comfy" if has_comfy else "diffusers"

    pe_entry = stripped.get("patch_embedding.weight")
    if not isinstance(pe_entry, dict):
        raise RuntimeError(f"qf_native {FAMILY}: missing patch_embedding.weight in {weights_path}")
    pe_shape = qfmp.validate_shape_dims(
        pe_entry.get("shape"), len(("dim", "in_dim", "kt", "kh", "kw")), f"{FAMILY} patch_embedding.weight", weights_path
    )
    dim = int(pe_shape[0])
    in_dim = int(pe_shape[1])
    patch_area = int(pe_shape[2]) * int(pe_shape[3]) * int(pe_shape[4])
    if patch_area <= 0:
        raise RuntimeError(f"qf_native {FAMILY}: invalid patch_embedding kernel shape {pe_shape} in {weights_path}")

    head_key = "head.head.weight" if has_comfy else "proj_out.weight"
    head_entry = stripped.get(head_key)
    if not isinstance(head_entry, dict):
        raise RuntimeError(f"qf_native {FAMILY}: missing {head_key} in {weights_path}")
    head_shape = qfmp.validate_shape_dims(head_entry.get("shape"), 2, f"{FAMILY} {head_key}", weights_path)
    if int(head_shape[1]) != dim or (int(head_shape[0]) % patch_area) != 0:
        raise RuntimeError(
            f"qf_native {FAMILY}: {head_key} shape {head_shape} incompatible with dim={dim} and "
            f"patch_area={patch_area}: {weights_path}"
        )
    out_dim = int(head_shape[0]) // patch_area

    has_block_attn = qfh.has_any_linear_weight(stripped, ("blocks.0.self_attn.q", "blocks.0.attn1.to_q"))
    if not has_block_attn:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint lacks expected blocks.0 attention weights: {weights_path}"
        )

    matched = None
    for spec in doc.get("allowed_geometries") or ():
        if (
            int(spec["dim"]) == dim
            and int(spec["in_dim"]) == in_dim
            and int(spec["out_dim"]) == out_dim
        ):
            matched = dict(spec)
            break
    if matched is None:
        raise RuntimeError(
            f"qf_native {FAMILY}: unsupported Wan geometry (dim={dim}, in_dim={in_dim}, out_dim={out_dim}); "
            f"Wan 2.1 1.3B and non-Wan-2.2 checkpoints are refused fail-closed: {weights_path}"
        )

    ffn_key, ffn_entry = _find_first_entry(
        stripped,
        tuple(
            f"{stem}{suf}"
            for stem in ("blocks.0.ffn.0", "blocks.0.ffn.net.0.proj")
            for suf in qfh.LINEAR_WEIGHT_SUFFIXES
        ),
    )
    if isinstance(ffn_entry, dict) and isinstance(ffn_entry.get("shape"), list) and len(ffn_entry["shape"]) == 2:
        ffn_shape = qfmp.validate_shape_dims(ffn_entry.get("shape"), 2, f"{FAMILY} {ffn_key}", weights_path)
        if int(ffn_shape[0]) != int(matched["ffn_dim"]):
            raise RuntimeError(
                f"qf_native {FAMILY}: {ffn_key} ffn_dim={int(ffn_shape[0])} != expected "
                f"{int(matched['ffn_dim'])} for variant {matched['variant']}: {weights_path}"
            )

    block_indices = set()
    for sk in stripped:
        m = _BLOCK_IDX_RE.match(sk)
        if m is not None:
            block_indices.add(int(m.group(1)))
    if len(block_indices) > 1 and len(block_indices) != int(matched["num_layers"]):
        raise RuntimeError(
            f"qf_native {FAMILY}: block count {len(block_indices)} != expected {int(matched['num_layers'])} "
            f"for variant {matched['variant']}: {weights_path}"
        )

    return {
        "variant": str(matched["variant"]),
        "dim": dim,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "ffn_dim": int(matched["ffn_dim"]),
        "num_layers": int(matched["num_layers"]),
        "naming": naming,
    }


def _validate_wan_rope_options(raw_opts, manifest):
    if raw_opts is None:
        return None
    if not isinstance(raw_opts, dict):
        raise RuntimeError(
            f"qf_native {FAMILY}: rope_options must be a dict (got {type(raw_opts).__name__})"
        )
    scale_min = float(manifest["rope_scale_min"])
    scale_max = float(manifest["rope_scale_max"])
    clean = {}
    for k, raw_v in raw_opts.items():
        if k not in _ROPE_OPTION_KEYS:
            raise RuntimeError(
                f"qf_native {FAMILY}: unsupported rope_options key {k!r}; allowed: {_ROPE_OPTION_KEYS}"
            )
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise RuntimeError(
                f"qf_native {FAMILY}: rope_options[{k!r}] must be numeric (got {raw_v!r})"
            )
        v = float(raw_v)
        if not math.isfinite(v):
            raise RuntimeError(f"qf_native {FAMILY}: rope_options[{k!r}]={v!r} must be finite")
        if k in _ROPE_SCALE_KEYS and v != 0.0 and (v < scale_min or v > scale_max):
            raise RuntimeError(
                f"qf_native {FAMILY}: rope_options[{k!r}]={v} must be 0.0 or in [{scale_min}, {scale_max}]"
            )
        clean[k] = v
    return clean or None


def _extract_ti2v_frame_scales(dm):
    """Extract spatially uniform per-frame timestep scales in [0, 1] from a 5D denoise_mask."""
    if not torch.is_tensor(dm):
        raise RuntimeError(f"qf_native {FAMILY}: denoise_mask must be a Tensor (got {type(dm).__name__})")
    if dm.ndim != 5:
        raise RuntimeError(
            f"qf_native {FAMILY}: TI2V denoise_mask must be 5-D [B,C,F,H,W] (got {tuple(dm.shape)})"
        )
    if not bool(torch.isfinite(dm).all().item()):
        raise RuntimeError(f"qf_native {FAMILY}: denoise_mask must be finite")
    if int(dm.shape[0]) > 1:
        per_batch = [_extract_ti2v_frame_scales(dm[i:i + 1]) for i in range(int(dm.shape[0]))]
        if any(s != per_batch[0] for s in per_batch[1:]):
            raise RuntimeError(
                f"qf_native {FAMILY}: target batches must share the same per-frame denoise_mask scales"
            )
        return per_batch[0]
    m = dm[0]
    per_frame = []
    for f in range(int(m.shape[1])):
        mf = m[:, f]
        lo = float(mf.min().item())
        hi = float(mf.max().item())
        if hi - lo > 1e-4:
            raise RuntimeError(
                f"qf_native {FAMILY}: denoise_mask varies within frame {f}; only per-frame TI2V masks are supported"
            )
        per_frame.append(max(0.0, min(1.0, hi)))
    return per_frame


@qfe.console_safe_methods
class _Wan22A14BT2VSupported(comfy.supported_models.WAN21_T2V):
    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if isinstance(manifest, dict) and isinstance(manifest.get("sampling_settings"), dict):
            self.sampling_settings = dict(manifest["sampling_settings"])


@qfe.console_safe_methods
class _Wan22A14BI2VSupported(comfy.supported_models.WAN21_I2V):
    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if isinstance(manifest, dict) and isinstance(manifest.get("sampling_settings"), dict):
            self.sampling_settings = dict(manifest["sampling_settings"])


@qfe.console_safe_methods
class _Wan22TI2VSupported(comfy.supported_models.WAN22_T2V):
    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if isinstance(manifest, dict) and isinstance(manifest.get("sampling_settings"), dict):
            self.sampling_settings = dict(manifest["sampling_settings"])


@qfe.console_safe_methods
class _QFWan22Base(QFSessionModelMixin):
    """Shared Wan 2.2 video session base (fail-closed refusal of all 9 unsupported Wan condition categories)."""

    _TAG = "wan"
    _SUPPORTS_COND_SELECT = False
    _NO_COND_HINT = "wire a Wan UMT5 text encoder node"
    _REFUSED_HINT = (
        " (Wan 2.1 CLIP vision, time_dim_concat, reference_latents, context_latents, non-zero "
        "concat_mask_index, VACE, camera_conditions, audio_embed, controlnet, and hooks are unsupported)"
    )
    _ENGINE_IGNORED_COND_KEYS = (
        "clip_vision_output",
        "clip_fea",
        "time_dim_concat",
        "reference_latents",
        "reference_latent",
        "context_latents",
        "vace_context",
        "vace_strength",
        "camera_conditions",
        "audio_embed",
        "control",
        "cross_attn_controlnet",
        "noise_concat",
        "hooks",
        "face_video_pixels",
        "pose_video_latent",
        "context_attention_bias",
    )

    def _init_wan_state(self, model_config, engine):
        unet_cfg = model_config.unet_config if isinstance(model_config.unet_config, dict) else {}
        manifest = unet_cfg.get("_qf_manifest")
        if not isinstance(manifest, dict):
            manifest = _load_wan22_manifest()
        self._manifest = manifest
        self._concat_mask_channels = int(manifest["concat_mask_channels"])
        self._latent_channels = int(model_config.latent_format.latent_channels)
        self._in_channels = int(unet_cfg.get("in_dim", self._latent_channels))
        self._out_channels = int(unet_cfg.get("out_dim", self._latent_channels))
        self._wan_variant = str(unet_cfg.get("_qf_wan_variant", ""))
        self._init_session_state(engine, arm_concat_channels=self._in_channels)
        self._num_frames = 0

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_rope_options = None
        self._pending_frame_t_scale = None
        self._run_batch = 1

    def _effective_cat_ratio(self, quality_enhance):
        if quality_enhance or getattr(self, "_run_batch", 1) != 1:
            return 1.0
        return qfmp._CAT_KEEP_DEFAULT

    def _reject_wan_unsupported(self, kwargs):
        self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
        cmi = kwargs.get("concat_mask_index", None)
        if cmi is not None:
            if isinstance(cmi, bool) or not isinstance(cmi, int) or cmi != 0:
                raise RuntimeError(
                    f"qf_native {self._TAG}: non-zero 'concat_mask_index'={cmi!r} is unsupported in Wan 2.2 "
                    "(FunControl2V / custom mask offsets are refused fail-closed)."
                )

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        t_scale = int(self.latent_format.temporal_downscale_ratio)
        t_lat = int(x_group.shape[2])
        self._num_frames = (t_lat - 1) * t_scale + 1
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = {
            "num_frames": int(self._num_frames),
            **self.residency_opts(),
        }
        if self._run_rope_options is not None:
            opts["rope_options"] = dict(self._run_rope_options)
        if self._pending_frame_t_scale is not None:
            if len(self._pending_frame_t_scale) != t_lat:
                raise RuntimeError(
                    f"qf_native {self._TAG}: frame_t_scales length {len(self._pending_frame_t_scale)} "
                    f"!= latent frames {t_lat}"
                )
            opts["frame_t_scales"] = list(self._pending_frame_t_scale)
        session = self._open_native_session(
            self._TAG,
            (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2])),
            _qf_dtype(ctx_group.dtype),
            int(x_group.shape[-1]) * scale,
            int(x_group.shape[-2]) * scale,
            opts,
        )
        qfe.info(
            f"[qf_native] WAN SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
            f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)} frames={self._num_frames}"
        )

    def _prepare_wan_xin(self, x_act, c_concat, dev):
        if c_concat is not None:
            if self._in_channels <= int(x_act.shape[1]):
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_concat conditioning requires widened in_channels > "
                    f"{int(x_act.shape[1])} (model in_channels={self._in_channels})."
                )
            cc = c_concat.to(device=dev, dtype=x_act.dtype)
            if (
                cc.ndim != x_act.ndim
                or int(cc.shape[0]) != int(x_act.shape[0])
                or tuple(cc.shape[2:]) != tuple(x_act.shape[2:])
                or int(x_act.shape[1]) + int(cc.shape[1]) != self._in_channels
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_concat shape {tuple(cc.shape)} incompatible with "
                    f"x={tuple(x_act.shape)} and in_channels={self._in_channels}"
                )
            return torch.cat([x_act, cc], dim=1)
        if int(x_act.shape[1]) != self._in_channels:
            raise RuntimeError(
                f"qf_native {self._TAG}: latent channels={int(x_act.shape[1])} != "
                f"in_channels={self._in_channels}; wire concat_cond for Wan 2.2 A14B I2V"
            )
        return x_act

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
        self._reject_wan_unsupported(kwargs)
        if x.ndim != 5:
            raise RuntimeError(
                f"qf_native {self._TAG}: video latent must be 5-D [B,C,F,H,W] (got {tuple(x.shape)})"
            )
        if ctx.ndim != 3:
            raise RuntimeError(
                f"qf_native {self._TAG}: c_crossattn must be 3-D [B,S,D] (got {tuple(ctx.shape)})"
            )
        try:
            dev = x.device
            act_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            x_act = x if x.dtype == act_dtype else x.to(act_dtype)
            if ctx.dtype != act_dtype or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=act_dtype)
            xin = self._prepare_wan_xin(x_act, c_concat, dev)

            dm = kwargs.get("denoise_mask", None)
            if dm is not None and isinstance(self, QFWan22TI2VModel):
                scales = _extract_ti2v_frame_scales(dm)
                self._pending_frame_t_scale = None if all(v >= 0.9999 for v in scales) else scales

            batch = int(xin.shape[0])
            self._run_batch = batch
            self._max_ctx_seq = max(self._max_ctx_seq, int(ctx.shape[1]))
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_cur=sig_vals[0])
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            pre_parsed = None
            step0_b2_refused = False
            if getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None:
                self._stage_schedule(transformer_options, self._TAG)
                ro = transformer_options.get("rope_options") if isinstance(transformer_options, dict) else None
                self._run_rope_options = _validate_wan_rope_options(ro, self._manifest)
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    ctx,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    symmetric=(int(ctx.shape[0]) in (1, 2)),
                    trim_by_mask=True,
                    reset_existing=True,
                )
                self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs))
                self._qf_needs_begin = False

            out_shape = (batch, self._out_channels) + tuple(int(d) for d in x.shape[2:])
            self._out = self._ensure_scratch("_out", out_shape, act_dtype, dev)
            dispatched = (
                int(ctx.shape[0]) in (1, 2)
                and (not step0_b2_refused)
                and self._dispatch_cfg_parallel_b2(
                    xin,
                    self._out,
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
            )
            if not dispatched:
                chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
                for i in range(batch):
                    qfmp._interrupt_poll_end_session_on_raise(self._qf)
                    xi = xin[i:i + 1].contiguous()
                    oi = self._out[i:i + 1]
                    ci = self._slice_ctx_row(ctx, i, kwargs)
                    cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
                    ctx_key = self._ctx_key_assigner.key(cuid)
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    p = self.build_step_params(xi, oi, ci, step_index, ctx_key, sig_i, dev)
                    self._call_denoise_step(
                        p, f"{self._TAG} qf_xfm_step[step={step_index},group={i},key={ctx_key}]"
                    )
                    self._qf.step_count += 1
                    self._sess_denoise += 1
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self.model_sampling.calculate_denoised(sigma, self._out.float(), x)
        except BaseException as exc:
            self._recover_after_error(exc)
            raise

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG.upper(), "qf_xfm_step")
        return super().process_latent_out(latent)


@qfe.console_safe_methods
class QFWan22A14BModel(_QFWan22Base, comfy.model_base.WAN21):
    """Wan 2.2 A14B (T2V 16->16ch & I2V 36->16ch, High/Low expert) wrapper using WAN21 inpaint contract."""

    def __init__(self, model_config, engine, device=None, image_to_video=False):
        comfy.model_base.WAN21.__init__(self, model_config, image_to_video=image_to_video, device=device)
        self._init_wan_state(model_config, engine)

    def concat_cond(self, **kwargs):
        noise = kwargs.get("noise", None)
        if noise is None:
            return None
        extra_channels = self._in_channels - int(noise.shape[1])
        if extra_channels <= 0:
            return None

        image = kwargs.get("concat_latent_image", None)
        dev = kwargs.get("device", noise.device)
        if image is None:
            shape_image = list(noise.shape)
            shape_image[1] = extra_channels
            image = torch.zeros(shape_image, dtype=noise.dtype, layout=noise.layout, device=noise.device)
        else:
            latent_dim = int(self.latent_format.latent_channels)
            image = comfy.utils.common_upscale(
                image.to(dev), noise.shape[-1], noise.shape[-2], "bilinear", "center"
            )
            for idx in range(0, int(image.shape[1]), latent_dim):
                image[:, idx:idx + latent_dim] = self.process_latent_in(image[:, idx:idx + latent_dim])
            image = comfy.utils.resize_to_batch_size(image, noise.shape[0])

        mask_ch = int(self._concat_mask_channels)
        if extra_channels != int(image.shape[1]) + mask_ch:
            if not self.image_to_video or extra_channels == int(image.shape[1]):
                return image

        if int(image.shape[1]) > (extra_channels - mask_ch):
            image = image[:, :(extra_channels - mask_ch)]

        mask = kwargs.get("concat_mask", kwargs.get("denoise_mask", None))
        if mask is None:
            mask = torch.zeros_like(noise)[:, :mask_ch]
        else:
            if int(mask.shape[1]) != mask_ch:
                mask = torch.mean(mask, dim=1, keepdim=True)
            mask = 1.0 - mask
            mask = comfy.utils.common_upscale(
                mask.to(dev), noise.shape[-1], noise.shape[-2], "bilinear", "center"
            )
            if int(mask.shape[-3]) < int(noise.shape[-3]):
                mask = F.pad(
                    mask,
                    (0, 0, 0, 0, 0, int(noise.shape[-3]) - int(mask.shape[-3])),
                    mode="constant",
                    value=0,
                )
            if int(mask.shape[1]) == 1:
                mask = mask.repeat(1, mask_ch, 1, 1, 1)
            mask = comfy.utils.resize_to_batch_size(mask, noise.shape[0])
        return torch.cat((mask, image), dim=1)

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_wan_unsupported(kwargs)
            if self._in_channels <= self._latent_channels:
                for ck in ("concat_latent_image", "concat_mask"):
                    if kwargs.get(ck) is not None:
                        raise RuntimeError(
                            f"qf_native {self._TAG}: '{ck}' requires a Wan 2.2 A14B I2V checkpoint "
                            f"(in_channels={self._in_channels} == latent_channels={self._latent_channels})"
                        )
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
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise


@qfe.console_safe_methods
class QFWan22TI2VModel(_QFWan22Base, comfy.model_base.WAN22):
    """Wan 2.2 TI2V-5B (48->48ch, per-frame denoise_mask -> frame_t_scales) wrapper using WAN22 contract."""

    def __init__(self, model_config, engine, device=None):
        comfy.model_base.WAN22.__init__(self, model_config, image_to_video=True, device=device)
        self._init_wan_state(model_config, engine)

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_wan_unsupported(kwargs)
            for ck in ("concat_latent_image", "concat_mask"):
                if kwargs.get(ck) is not None:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: '{ck}' is unsupported on Wan 2.2 TI2V-5B "
                        "(use Wan22ImageToVideoLatent with denoise_mask instead)"
                    )
            out = comfy.model_base.BaseModel.extra_conds(self, **kwargs)
            dm = kwargs.get("denoise_mask", None)
            if dm is not None:
                scales = _extract_ti2v_frame_scales(dm)
                self._pending_frame_t_scale = None if all(v >= 0.9999 for v in scales) else scales
                out["denoise_mask"] = comfy.conds.CONDRegular(dm)
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                if getattr(cross_attn, "ndim", 0) != 3:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cross_attn must be 3-D [B, S, D] "
                        f"(got {tuple(getattr(cross_attn, 'shape', ()))})"
                    )
                out.update(self._make_cfg_crossattn_cond(cross_attn))
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        eff_bundle = bundle_dir or _default_bundle_dir()
        config_path = os.path.join(eff_bundle, _TRANSFORMER_DIR, _CONFIG_FILENAME)
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native {FAMILY}: transformer config missing: {config_path}")
        manifest = _load_wan22_manifest(eff_bundle)
        info = _require_wan22_checkpoint(transformer1_path, manifest=manifest)
        variant = info["variant"]
        unet_cfg = {
            "image_model": "wan2.1",
            "model_type": "i2v" if variant == "a14b_i2v" else "t2v",
            "dim": info["dim"],
            "in_dim": info["in_dim"],
            "out_dim": info["out_dim"],
            "disable_unet_model_creation": True,
            "_qf_manifest": manifest,
            "_qf_wan_variant": variant,
        }
        if variant == "ti2v_5b":
            supported_cls = _Wan22TI2VSupported
            make_model = QFWan22TI2VModel
        elif variant == "a14b_i2v":
            supported_cls = _Wan22A14BI2VSupported

            def make_model(model_config, engine, device=None):
                return QFWan22A14BModel(model_config, engine, device=device, image_to_video=True)
        else:
            supported_cls = _Wan22A14BT2VSupported

            def make_model(model_config, engine, device=None):
                return QFWan22A14BModel(model_config, engine, device=device, image_to_video=False)

        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": "wan", "config_path": config_path},
            supported_cls,
            unet_cfg,
            make_model,
            f"[qf_native] loaded QuantFuncWan22Loader variant={variant} "
            f"package={os.path.basename(transformer1_path)} (create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
