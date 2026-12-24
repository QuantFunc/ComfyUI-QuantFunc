"""L3 enhance submodule `region_refine_node`."""
from concurrent.futures import ThreadPoolExecutor
import inspect
import math
import os
import threading
import numpy as np

from .. import _facade as _qf_fac_enh
from . import vlm_conditioning as _vlm
from . import crop_stitch as _crp

def _execute_span_inference(
    *,
    work_item,
    work_model,
    vae,
    adapter,
    positive,
    negative,
    native,
    use_v2_native,
    steps_i,
    denoise_f,
    cfg_f,
    adaptive_denoise,
    deshine_f,
    r_s_vae,
    chunk_i,
    overlap_i,
    chunk_spec,
    free_vram_bytes,
    flow_lock_env,
    exec_device_id,
    anchor_lat_cache=None,
    cancel_event=None,
):
    """Run crop + temporal chunk VAE/DiT + lighting lock + optional Flow Lock + ramp blend for one sub-span."""
    import torch  # noqa: PLC0415

    pol = _vlm._refine_v2_policy()
    seg_src = work_item["seg_src"]
    span_s, span_e = work_item["span"]
    span_len = span_e - span_s
    span_src_slice = seg_src[span_s:span_e]
    span_boxes = work_item["span_boxes"]
    span_rects = work_item["span_rects"]
    span_weights = np.ascontiguousarray(work_item["t_weights"][span_s:span_e], dtype=np.float32)
    t_rolls = work_item["t_rolls"]
    span_rolls = (
        np.ascontiguousarray(t_rolls[span_s:span_e], dtype=np.float32) if t_rolls is not None else None
    )
    span_alpha = work_item["alpha_arr"][span_s:span_e]
    alpha_arr = work_item["alpha_arr"]
    span_canvas_h = work_item["span_canvas_h"]
    span_canvas_w = work_item["span_canvas_w"]
    span_max_face_px = work_item["span_max_face_px"]
    eff_mode = work_item["eff_mode"]
    eff_steps = work_item["eff_steps"]
    matched_anchor = work_item["matched_anchor"]
    anchor_ndim = work_item["anchor_ndim"]
    single_ref_reuse = work_item["single_ref_reuse"]
    vlm_cond_override = work_item["vlm_cond_override"]
    strip_refs = work_item["strip_refs"]
    replace_refs = work_item["replace_refs"]
    clean_text_pos_override = work_item.get("clean_text_pos_override")
    clean_text_neg_override = work_item.get("clean_text_neg_override")
    use_p85 = work_item["use_p85"]
    span_seed = work_item["span_seed"]

    if (cancel_event is not None and cancel_event.is_set()) or _crp._processing_interrupted():
        raise InterruptedError("QuantFuncRegionRefine: cancelled prior to crop")

    span_anchor = matched_anchor
    span_anchor_key = (
        (id(matched_anchor), span_canvas_h, span_canvas_w, id(vae), int(exec_device_id))
        if (matched_anchor is not None and anchor_ndim is not None and not single_ref_reuse and not strip_refs)
        else None
    )
    span_pre_anchor = (
        anchor_lat_cache.get(span_anchor_key)
        if (anchor_lat_cache is not None and span_anchor_key is not None)
        else None
    )
    if (
        span_pre_anchor is None
        and span_anchor is not None
        and (int(span_anchor.shape[0]) != span_canvas_h or int(span_anchor.shape[1]) != span_canvas_w)
    ):
        span_anchor = _crp._resize_rgb_hwc(span_anchor, span_canvas_h, span_canvas_w)

    seg_src_cuda = work_item.get("seg_src_cuda")
    span_src_dev = (
        seg_src_cuda[span_s:span_e]
        if (seg_src_cuda is not None and _vlm._cached_dev_flags_support(native) is not False)
        else None
    )
    src_crops = _crp._call_native_crop(
        native,
        span_src_dev if span_src_dev is not None else span_src_slice,
        span_boxes,
        span_rolls,
        canvas_h=span_canvas_h,
        canvas_w=span_canvas_w,
        pad_to_frames=0,
        use_v2=use_v2_native,
        out_to_dev=(span_src_dev is not None),
    )
    use_dev_crops = _vlm._is_cuda_tensor(src_crops)
    crop_buf_bytes = int(span_len) * int(span_canvas_h) * int(span_canvas_w) * 3 * 4
    if use_dev_crops and (
        free_vram_bytes is not None
        and int(free_vram_bytes) < crop_buf_bytes * 2 + int(pol.dev_stage_headroom_bytes)
    ):
        src_crops = _vlm._to_cpu_f32_contiguous(src_crops)
        use_dev_crops = False
    assembled = _vlm._alloc_cuda_f32_like(src_crops, src_crops.shape) if use_dev_crops else np.empty_like(src_crops)
    frame_ran_diff = np.zeros(span_len, dtype=bool)
    span_chunks = _crp._plan_temporal_chunks(
        span_len, chunk_i, overlap_i, chunk_spec, free_vram_bytes=free_vram_bytes
    )
    p_period, _p_init, p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
    span_lat_base = (span_s // p_period) * p_lat if p_period > 1 else 0
    prev_e = 0

    for chunk_idx, (cw_s, cw_e, local_lat_offset) in enumerate(span_chunks):
        if (cancel_event is not None and cancel_event.is_set()) or _crp._processing_interrupted():
            raise InterruptedError("QuantFuncRegionRefine: cancelled during chunk loop")
        chunk_len = cw_e - cw_s
        w_s = span_s + cw_s
        w_e = span_s + cw_e
        t_lat_offset = span_lat_base + local_lat_offset
        if use_p85:
            chunk_vis = (span_weights[cw_s:cw_e] > 1e-4)
            chunk_alphas = alpha_arr[w_s:w_e][chunk_vis] if bool(np.any(chunk_vis)) else alpha_arr[w_s:w_e]
            alpha_chunk = float(np.percentile(chunk_alphas, pol.zoom_alpha_percentile)) if adaptive_denoise else 1.0
        else:
            alpha_chunk = float(np.max(alpha_arr[w_s:w_e])) if adaptive_denoise else 1.0

        explicit_redraw = (str(work_item.get("refine_mode", "")) == "redraw")
        skip_chunk = (
            (adaptive_denoise and not explicit_redraw and (
                alpha_chunk < _vlm.ADAPTIVE_SKIP_ALPHA or denoise_f * alpha_chunk < 0.02
            ))
            or (explicit_redraw and not bool(np.any(span_weights[cw_s:cw_e] > 1e-4)))
        )
        if skip_chunk:
            chunk_refined = src_crops[cw_s:cw_e]
        else:
            frame_ran_diff[cw_s:cw_e] = True
            if span_pre_anchor is None and span_anchor_key is not None:
                span_pre_anchor = _vlm._encode_anchor_latent(vae, span_anchor, target_ndim=anchor_ndim)
                if span_pre_anchor is not None and anchor_lat_cache is not None:
                    anchor_lat_cache[span_anchor_key] = span_pre_anchor
            if eff_mode == "redraw":
                base_d = denoise_f * alpha_chunk if adaptive_denoise else denoise_f
                chunk_denoise = max(pol.redraw_denoise_floor, base_d)
                rs_eff = max(1, int(r_s_vae))
                lat_h = max(1, span_canvas_h // rs_eff)
                lat_w = max(1, span_canvas_w // rs_eff)
                _rt_eff = max(1, int(chunk_spec[0])) if int(chunk_spec[0]) > 1 else 1
                chunk_rects = list(span_rects[cw_s:cw_e])
                pad_n = int(chunk_len)
                align_fn = getattr(adapter, "align_geometry", None)
                if callable(align_fn):
                    aligned_geom = align_fn(work_model, vae, span_canvas_h, chunk_len)
                    if isinstance(aligned_geom, (tuple, list)) and len(aligned_geom) >= 3:
                        pad_n = max(int(chunk_len), int(aligned_geom[2]))
                if chunk_rects and pad_n > len(chunk_rects):
                    chunk_rects.extend([chunk_rects[-1]] * (pad_n - len(chunk_rects)))
                chunk_repaint = _crp._build_repaint_latent_mask(chunk_rects, lat_h, lat_w, target_frames=pad_n)
            else:
                chunk_denoise = max(0.04, denoise_f * alpha_chunk) if adaptive_denoise else denoise_f
                chunk_repaint = None

            chunk_t = (
                _vlm._ensure_cuda_f32_contiguous(src_crops[cw_s:cw_e])
                if use_dev_crops
                else torch.from_numpy(np.ascontiguousarray(src_crops[cw_s:cw_e], dtype=np.float32))
            )
            extra_kw = {}
            if span_pre_anchor is not None:
                extra_kw["preencoded_anchor_lat"] = span_pre_anchor
            try:
                sig_p = inspect.signature(adapter.refine_crop_sequence).parameters
                if "vlm_cond_override" in sig_p and vlm_cond_override is not None:
                    extra_kw["vlm_cond_override"] = vlm_cond_override
                if "single_ref_reuse" in sig_p and single_ref_reuse:
                    extra_kw["single_ref_reuse"] = True
                if "strip_refs" in sig_p and strip_refs:
                    extra_kw["strip_refs"] = True
                if "replace_refs" in sig_p and replace_refs:
                    extra_kw["replace_refs"] = True
                if "clean_text_pos_override" in sig_p and clean_text_pos_override is not None:
                    extra_kw["clean_text_pos_override"] = clean_text_pos_override
                if "clean_text_neg_override" in sig_p and clean_text_neg_override is not None:
                    extra_kw["clean_text_neg_override"] = clean_text_neg_override
                if "repaint_mask" in sig_p and chunk_repaint is not None:
                    extra_kw["repaint_mask"] = chunk_repaint
                if "refine_mode" in sig_p:
                    extra_kw["refine_mode"] = eff_mode
            except (TypeError, ValueError):
                pass

            refined_t = adapter.refine_crop_sequence(
                work_model,
                vae,
                chunk_t,
                positive,
                negative,
                num_frames=chunk_len,
                steps=eff_steps,
                denoise=chunk_denoise,
                cfg=cfg_f,
                seed=span_seed,
                anchor_crop=span_anchor,
                latent_frame_offset=t_lat_offset,
                **extra_kw,
            )
            if use_dev_crops:
                ref_slice = refined_t[:chunk_len, ..., :3].detach()
                if not _vlm._is_cuda_tensor(ref_slice) or ref_slice.device != assembled.device:
                    ref_slice = ref_slice.to(device=assembled.device, dtype=torch.float32)
                elif ref_slice.dtype != torch.float32:
                    ref_slice = ref_slice.to(dtype=torch.float32)
                chunk_refined = ref_slice.clamp(0.0, 1.0).contiguous()
                if not _vlm._all_finite_buf(chunk_refined):
                    raise RuntimeError("QuantFuncRegionRefine: refined crops contain non-finite values")
                if tuple(int(d) for d in chunk_refined.shape[1:3]) != tuple(int(d) for d in assembled.shape[1:3]):
                    import torch.nn.functional as f_nn  # noqa: PLC0415

                    tgt_h, tgt_w = int(assembled.shape[1]), int(assembled.shape[2])
                    ref_nchw = chunk_refined.permute(0, 3, 1, 2).contiguous()
                    chunk_refined = (
                        f_nn.interpolate(ref_nchw, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
                        .permute(0, 2, 3, 1)
                        .clamp(0.0, 1.0)
                        .contiguous()
                    )
            else:
                chunk_refined = np.ascontiguousarray(
                    refined_t[:chunk_len, ..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy(),
                    dtype=np.float32,
                )
                if not np.all(np.isfinite(chunk_refined)):
                    raise RuntimeError("QuantFuncRegionRefine: refined crops contain non-finite values")
                if chunk_refined.shape[1:3] != assembled.shape[1:3]:
                    import torch.nn.functional as f_nn  # noqa: PLC0415

                    tgt_h, tgt_w = int(assembled.shape[1]), int(assembled.shape[2])
                    ref_nchw = torch.from_numpy(chunk_refined).permute(0, 3, 1, 2).contiguous()
                    resized_nhwc = (
                        f_nn.interpolate(ref_nchw, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
                        .permute(0, 2, 3, 1)
                        .clamp(0.0, 1.0)
                    )
                    chunk_refined = np.ascontiguousarray(resized_nhwc.numpy(), dtype=np.float32)
            del chunk_t, refined_t

        if chunk_idx == 0:
            assembled[cw_s:cw_e] = chunk_refined
        else:
            ov = prev_e - cw_s
            if ov > 0:
                k_idx = np.arange(ov, dtype=np.float32)
                w_cos_np = (0.5 * (1.0 - np.cos(math.pi * (k_idx + 0.5) / float(ov)))).reshape(ov, 1, 1, 1)
                if use_dev_crops:
                    w_cos = torch.from_numpy(w_cos_np).to(device=assembled.device, dtype=torch.float32)
                    assembled[cw_s:prev_e] = (1.0 - w_cos) * assembled[cw_s:prev_e] + w_cos * chunk_refined[:ov]
                else:
                    assembled[cw_s:prev_e] = (1.0 - w_cos_np) * assembled[cw_s:prev_e] + w_cos_np * chunk_refined[:ov]
                if cw_e > prev_e:
                    assembled[prev_e:cw_e] = chunk_refined[ov:]
            else:
                assembled[cw_s:cw_e] = chunk_refined
        prev_e = cw_e

    if span_len >= 2:
        assembled = _crp._apply_low_freq_lighting_lock(assembled, src_crops, span_rects)

    flow_on, flow_host = _crp._should_enable_flow_lock(span_len, eff_mode, span_boxes, flow_lock_env, native)
    if flow_on and bool(np.any(frame_ran_diff)):
        flow_out = _crp._call_native_flow_lock(
            native,
            src_crops,
            assembled,
            span_weights,
            device_id=exec_device_id,
            force_host=flow_host,
        )
        if use_dev_crops and isinstance(flow_out, np.ndarray):
            assembled = torch.from_numpy(flow_out).to(device=src_crops.device, dtype=torch.float32)
        else:
            assembled = flow_out

    if eff_mode != "redraw" and span_max_face_px < 80.0 and bool(np.any(frame_ran_diff)):
        if bool(np.all(frame_ran_diff)):
            assembled = _crp._apply_mild_unsharp_3x3(assembled, strength=0.15)
        elif use_dev_crops:
            mask_idx = torch.as_tensor(frame_ran_diff, device=assembled.device, dtype=torch.bool)
            assembled[mask_idx] = _crp._apply_mild_unsharp_3x3(assembled[mask_idx], strength=0.15)
        else:
            assembled[frame_ran_diff] = _crp._apply_mild_unsharp_3x3(assembled[frame_ran_diff], strength=0.15)

    _vlm._maybe_dump_pre_stitch_frame(assembled, work_item)

    if adaptive_denoise and str(work_item.get("refine_mode", "")) != "redraw":
        if deshine_f == 0.0:
            m_blend_1d = _crp._smoothstep(span_alpha, _vlm.ADAPTIVE_SKIP_ALPHA, _vlm.ADAPTIVE_STITCH_RAMP_TOP).astype(
                np.float32, copy=False
            )
            m_blend_1d[~frame_ran_diff] = 0.0
            blended_out = assembled if use_dev_crops else np.ascontiguousarray(assembled, dtype=np.float32)
            stitch_weights = np.ascontiguousarray(span_weights * m_blend_1d, dtype=np.float32)
        else:
            m_blend = _crp._smoothstep(span_alpha, 0.0, _vlm.ADAPTIVE_STITCH_RAMP_TOP).reshape(span_len, 1, 1, 1)
            if use_dev_crops:
                m_blend_t = torch.from_numpy(np.ascontiguousarray(m_blend, dtype=np.float32)).to(
                    device=assembled.device, dtype=torch.float32
                )
                blended_out = ((1.0 - m_blend_t) * src_crops + m_blend_t * assembled).clamp(0.0, 1.0).contiguous()
            else:
                blended_out = np.ascontiguousarray(
                    np.clip((1.0 - m_blend) * src_crops + m_blend * assembled, 0.0, 1.0),
                    dtype=np.float32,
                )
            stitch_weights = span_weights
    else:
        blended_out = assembled if use_dev_crops else np.ascontiguousarray(assembled, dtype=np.float32)
        stitch_weights = span_weights

    return {
        "blended_np": blended_out,
        "stitch_weights": stitch_weights,
        "span_boxes": span_boxes,
        "span_rects": span_rects,
        "span_rolls": span_rolls,
        "span_kpts": work_item["span_kpts"],
    }


class QuantFuncRegionRefine:
    """Universal standalone cross-model region refinement node consuming QF_REGION_TRACK (v1/v2)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Input video frames or image batch [N, H, W, C] (RGBA alpha is preserved losslessly)."},
                ),
                "region_track": (
                    "QF_REGION_TRACK",
                    {"tooltip": "Region track (single-shot v1 or multi-shot v2) from QuantFuncFaceDetect."},
                ),
                "model": (
                    "MODEL",
                    {"tooltip": "Already-loaded video or image diffusion MODEL used to refine each tracked region."},
                ),
                "vae": (
                    "VAE",
                    {"tooltip": "Already-loaded VAE matching the model."},
                ),
                "positive": (
                    "CONDITIONING",
                    {"tooltip": "Workflow positive conditioning reused directly without re-running the text encoder."},
                ),
            },
            "optional": {
                "negative": (
                    "CONDITIONING",
                    {"tooltip": "Optional negative conditioning (used when cfg > 1.0)."},
                ),
                "ref_images": (
                    "IMAGE",
                    {"tooltip": "Optional close-up reference image batch [R, H, W, C] (R<=8) for identity anchoring."},
                ),
                "canvas_size": (
                    "INT",
                    {
                        "default": 512,
                        "min": 256,
                        "max": 1024,
                        "step": 64,
                        "tooltip": "Square close-up canvas size in pixels (auto-aligned upward to model/VAE grid).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 12,
                        "step": 1,
                        "tooltip": "Low-denoise refinement steps (0 = zero-diffusion specular de-shine only).",
                    },
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 0.85,
                        "step": 0.02,
                        "tooltip": "Base refinement strength on cropped regions (modulated by adaptive_denoise when enabled).",
                    },
                ),
                "de_shine": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Optional zero-step dichromatic specular de-shine strength inside the region mask.",
                    },
                ),
                "color_match": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Weighted local mean/std color matching strength inside the stitched region.",
                    },
                ),
                "mask_mode": (
                    list(_vlm.MASK_MODES),
                    {
                        "default": "face_ellipse",
                        "tooltip": "Feathered blend mask shape for stitching refined crops back onto frames.",
                    },
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 12.0,
                        "step": 0.1,
                        "tooltip": "Classifier-free guidance scale during region refinement.",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": "Deterministic base seed for region refinement sampling.",
                    },
                ),
                "adaptive_denoise": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Scale- and sharpness-adaptive denoise ramp; skips already crisp close-ups automatically.",
                    },
                ),
                "identity_anchor": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Matches external ref_images or same-video close-ups as identity anchors without cross-person swapping.",
                    },
                ),
                "chunk_frames": (
                    "INT",
                    {
                        "default": _vlm.DEFAULT_CHUNK_FRAMES,
                        "min": 17,
                        "max": _vlm.MAX_CHUNK_FRAMES,
                        "step": 1,
                        "tooltip": "Temporal chunk budget in frames (auto-aligned to each video model's native temporal period).",
                    },
                ),
                "overlap_frames": (
                    "INT",
                    {
                        "default": _vlm.DEFAULT_OVERLAP_FRAMES,
                        "min": _vlm.MIN_OVERLAP_FRAMES,
                        "max": 64,
                        "step": 1,
                        "tooltip": "Temporal overlap budget in frames for smooth chunk blending (must be < chunk_frames).",
                    },
                ),
                "clip": (
                    "CLIP",
                    {
                        "tooltip": (
                            "Optional workflow CLIPLoader output reused on-demand in <48px redraw mode "
                            "to encode aligned <Picture 1> vision tokens (zero duplicate loader)."
                        ),
                    },
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": (
                            "Optional QuantFuncMultiGPUConfig for Layer-A Track-Parallel / Layer-B StageSplit "
                            "execution (zero overhead when disconnected or world==1)."
                        ),
                    },
                ),
                "refine_mode": (
                    list(_vlm.REFINE_MODES),
                    {
                        "default": "auto",
                        "tooltip": (
                            "Refinement mode: 'auto' keeps fast 2-step 384/320 refine on >=48px faces and switches to "
                            "4-step RePaint redraw (>=512 canvas) on <48px faces; 'refine'/'redraw' force selection."
                        ),
                    },
                ),
                "face_id_model": (
                    _crp._face_id_model_choices(),
                    {
                        "default": "auto",
                        "tooltip": (
                            "Identity matching mode or local ONNX (ComfyUI/models/insightface/): "
                            "'auto' (w600k_mbf.onnx + 256-D OKLab Torso fallback), 'left_to_right', "
                            "'by_track_order', or 'off'. InsightFace code is MIT, while default "
                            "pretrained w600k_mbf.onnx weights are strictly Non-Commercial Research Only; "
                            "for commercial use, obtain upstream licensing, substitute licensed weights, "
                            "or use the built-in 256-D OKLab Torso / order modes."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "refine"
    CATEGORY = "image/postprocessing"
    DESCRIPTION = (
        "Standalone region refinement node across video and image models using the workflow's "
        "loaded MODEL, VAE, and conditioning, with multi-shot isolation, adaptive denoise, "
        "5-layer identity anchoring, Zoom Alpha native-period splitting, Flow Lock, and multi-GPU execution."
    )

    def refine(
        self,
        images,
        region_track,
        model,
        vae,
        positive,
        negative=None,
        ref_images=None,
        canvas_size=512,
        steps=2,
        denoise=0.35,
        de_shine=0.0,
        color_match=0.85,
        mask_mode="face_ellipse",
        cfg=1.0,
        seed=0,
        adaptive_denoise=True,
        identity_anchor=True,
        chunk_frames=_vlm.DEFAULT_CHUNK_FRAMES,
        overlap_frames=_vlm.DEFAULT_OVERLAP_FRAMES,
        clip=None,
        parallel_config=None,
        refine_mode="auto",
        face_id_model="auto",
    ):
        # Validate optional ref_images strictly before any copy or model work (DoS/OOM guard).
        ref_arr = _crp._validate_ref_images_tensor(ref_images) if ref_images is not None else None

        if region_track is None:
            raise ValueError(
                "QuantFuncRegionRefine: region_track is required (wire QuantFuncFaceDetect -> region_track)."
            )

        canvas_i = _crp._validate_scalar_range(canvas_size, "canvas_size", 256, 1024, as_int=True)
        steps_i = _crp._validate_scalar_range(steps, "steps", 0, 12, as_int=True)
        denoise_f = _crp._validate_scalar_range(denoise, "denoise", 0.0, 0.85, as_int=False)
        deshine_f = _crp._validate_scalar_range(de_shine, "de_shine", 0.0, 1.0, as_int=False)
        cmatch_f = _crp._validate_scalar_range(color_match, "color_match", 0.0, 1.0, as_int=False)
        cfg_f = _crp._validate_scalar_range(cfg, "cfg", 1.0, 12.0, as_int=False)
        seed_i = _crp._validate_scalar_range(seed, "seed", 0, 0xFFFFFFFFFFFFFFFF, as_int=True)
        chunk_i = _crp._validate_scalar_range(chunk_frames, "chunk_frames", 17, _vlm.MAX_CHUNK_FRAMES, as_int=True)
        overlap_i = _crp._validate_scalar_range(overlap_frames, "overlap_frames", _vlm.MIN_OVERLAP_FRAMES, 64, as_int=True)
        if overlap_i >= chunk_i:
            raise ValueError(
                f"QuantFuncRegionRefine: overlap_frames={overlap_i} must be strictly less than "
                f"chunk_frames={chunk_i}"
            )
        if not isinstance(adaptive_denoise, bool):
            raise ValueError(
                f"QuantFuncRegionRefine: adaptive_denoise must be bool, got {type(adaptive_denoise).__name__}"
            )
        if not isinstance(identity_anchor, bool):
            raise ValueError(
                f"QuantFuncRegionRefine: identity_anchor must be bool, got {type(identity_anchor).__name__}"
            )
        if not isinstance(mask_mode, str) or mask_mode not in _vlm.MASK_MODES:
            raise ValueError(
                f"QuantFuncRegionRefine: mask_mode must be one of {list(_vlm.MASK_MODES)}, got {mask_mode!r}"
            )
        if not isinstance(refine_mode, str) or refine_mode not in _vlm.REFINE_MODES:
            raise ValueError(
                f"QuantFuncRegionRefine: refine_mode must be one of {list(_vlm.REFINE_MODES)}, got {refine_mode!r}"
            )
        qfid_mod = _crp._import_face_id_module()
        if not isinstance(face_id_model, str) or not face_id_model.strip():
            raise ValueError(f"QuantFuncRegionRefine: face_id_model must be a non-empty string, got {face_id_model!r}")
        if face_id_model not in _vlm._FACE_ID_CONTROL_OPTIONS:
            if qfid_mod is not None and callable(getattr(qfid_mod, "validate_face_id_model_name", None)):
                qfid_mod.validate_face_id_model_name(face_id_model)
            else:
                raise ValueError(
                    f"QuantFuncRegionRefine: unsupported face_id_model={face_id_model!r} without qf_face_id module"
                )

        # Layer C multi-GPU validation & fail-closed guards (zero overhead when world==1 / None).
        qfm_mod, qfe_mod = _crp._import_multigpu_modules()
        norm_parallel = None
        if parallel_config is not None and qfm_mod is not None:
            norm_parallel = qfm_mod.normalize_parallel_config(parallel_config)

        model_par = _vlm._extract_model_parallel_meta(model)
        mod_devs = model_par.get("devices")
        req_devs = list(norm_parallel["devices"]) if (norm_parallel is not None and norm_parallel.get("devices")) else None

        if req_devs is not None and mod_devs is not None and len(mod_devs) >= 1 and set(req_devs) != set(mod_devs):
            if len(req_devs) >= 2 or len(mod_devs) >= 2:
                raise RuntimeError(
                    f"QuantFuncRegionRefine: parallel_config devices {req_devs!r} conflict with loaded model "
                    f"device pool {mod_devs!r}; refusing to silently load duplicate model weights."
                )

        disable_mgpu = os.environ.get("QF_ENHANCE_DISABLE_MULTIGPU", "0").strip() == "1"
        if disable_mgpu:
            eff_devices = []
        elif req_devs is not None:
            eff_devices = list(req_devs)
        elif mod_devs is not None and len(mod_devs) >= 2:
            eff_devices = list(mod_devs)
        else:
            eff_devices = []

        if len(eff_devices) >= 2 and qfm_mod is not None:
            qfm_mod.refuse_heterogeneous_devices(eff_devices)

        import torch  # noqa: PLC0415

        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError(
                f"QuantFuncRegionRefine: images must be a 4D torch.Tensor [N, H, W, C], "
                f"got {type(images).__name__}"
            )
        n_frames, src_h, src_w, channels = (int(d) for d in images.shape)
        if n_frames < 1 or src_h < 16 or src_w < 16 or channels not in (3, 4):
            raise ValueError(
                f"QuantFuncRegionRefine: invalid images shape {tuple(images.shape)} "
                f"(expected N>=1, H>=16, W>=16, C in {{3, 4}})"
            )

        total_tracks, segments = _crp._validate_region_track(
            region_track, num_frames=n_frames, src_width=src_w, src_height=src_h
        )
        if total_tracks == 0:
            return (images,)

        # Require native engine API before allocating or running model stages.
        native = _vlm._require_enhance_lib()
        use_v2_native = _vlm._engine_supports_enhance_v2(native)
        if len(eff_devices) >= 2 and qfm_mod is not None and qfe_mod is not None and callable(getattr(qfe_mod, "engine_version_tuple", None)):
            eng_ver = qfe_mod.engine_version_tuple(native)
            if eng_ver is not None:
                qfm_mod.assert_multigpu_engine_version(eng_ver)

        orig_device = images.device
        orig_dtype = images.dtype
        src_rgb_f32 = np.ascontiguousarray(
            images[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy(),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(src_rgb_f32)):
            raise ValueError("QuantFuncRegionRefine: input images contain NaN or Inf values")

        run_diffusion = steps_i > 0 and denoise_f > 0.0

        # Precompute per-track scale, sharpness, adaptive alpha, and diffusion eligibility (pure NumPy).
        track_meta = {}
        any_needs_diffusion = False
        for seg_idx, seg in enumerate(segments):
            if seg["num_tracks"] == 0:
                continue
            s, e = seg["frame_start"], seg["frame_end"]
            seg_src = src_rgb_f32[s:e]
            seg_len = e - s
            for t_idx in range(seg["num_tracks"]):
                t_boxes = seg["crop_boxes"][t_idx]
                t_rects = seg["region_rects_norm"][t_idx]
                t_weights = seg["frame_weights"][t_idx]
                t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                face_px, sharpness, alpha = _crp._compute_adaptive_alpha(
                    seg_src, t_boxes, t_rects, src_h=src_h, src_w=src_w, frame_weights=t_weights
                )
                vis_mask = (np.asarray(t_weights, dtype=np.float32) > 1e-4).astype(np.float32)
                explicit_redraw = (str(refine_mode) == "redraw")
                if not adaptive_denoise or explicit_redraw:
                    alpha_eff = vis_mask
                else:
                    alpha_eff = np.ascontiguousarray(alpha * vis_mask, dtype=np.float32)
                max_alpha = float(np.max(alpha_eff)) if seg_len > 0 else 0.0
                needs_diff = bool(
                    run_diffusion
                    and (
                        ((not adaptive_denoise or explicit_redraw) and bool(np.any(vis_mask > 0.0)))
                        or (adaptive_denoise and max_alpha >= _vlm.ADAPTIVE_SKIP_ALPHA and denoise_f * max_alpha >= 0.02)
                    )
                )
                if needs_diff:
                    any_needs_diffusion = True
                roll_pen = (
                    np.maximum(0.2, 1.0 - np.abs(t_rolls) / 0.6)
                    if t_rolls is not None
                    else np.ones(seg_len, dtype=np.float32)
                )
                q_score = (face_px ** 2) * np.sqrt(np.maximum(sharpness, 1e-4)) * t_weights * roll_pen
                t_star = int(np.argmax(q_score)) if seg_len > 0 else 0
                track_meta[(seg_idx, t_idx)] = {
                    "face_px": face_px,
                    "sharpness": sharpness,
                    "alpha": alpha_eff,
                    "needs_diff": needs_diff,
                    "t_star": t_star,
                }

        # Zero-copy early exit when every track is crisp/skipped and de_shine is off.
        if not any_needs_diffusion and run_diffusion and deshine_f <= 0.0:
            return (images,)

        pol = _vlm._refine_v2_policy()
        free_vram_bytes = _crp._query_free_vram_bytes()
        frame_bytes_f32 = int(n_frames) * int(src_h) * int(src_w) * 3 * 4
        use_cuda_out = bool(
            _vlm._is_cuda_tensor(images)
            and len(eff_devices) <= 1
            and _vlm._resolve_enhance_gpu_env() != "host"
            and _vlm._cached_dev_flags_support(native) is not False
            and (
                free_vram_bytes is None
                or int(free_vram_bytes) >= frame_bytes_f32 + int(pol.dev_stage_headroom_bytes)
            )
        )
        src_cuda_f32 = _vlm._ensure_cuda_f32_contiguous(images[..., :3]) if use_cuda_out else None

        out_buf_f32 = None

        def _ensure_out_buf():
            nonlocal out_buf_f32
            if out_buf_f32 is None:
                if src_cuda_f32 is not None and _vlm._cached_dev_flags_support(native) is not False:
                    out_buf_f32 = src_cuda_f32.clone().contiguous()
                else:
                    out_buf_f32 = np.array(src_rgb_f32, dtype=np.float32, copy=True, order="C")
            return out_buf_f32

        flow_lock_env = _crp._resolve_flow_lock_env()
        vlm_env = os.environ.get("QF_ENHANCE_REF_VLM_ENCODE", "auto").strip().lower()

        modified = False
        if any_needs_diffusion:
            adapter = _crp.select_refine_adapter(model, vae, n_frames)
            canvas_h, canvas_w, _ = adapter.align_geometry(model, vae, canvas_i, n_frames)
            _r_t_vae, r_s_vae = _vlm.probe_vae_compression(vae, model)
            chunk_spec = adapter.temporal_chunk_spec(model, vae)

            det_name = None
            raw_meta = region_track.get("meta")
            if isinstance(raw_meta, dict) and isinstance(raw_meta.get("detector"), str):
                det_name = raw_meta.get("detector")

            inner_m = _vlm._inner_model(model)
            is_h3_ref_family = isinstance(adapter, _vlm.MiniMaxH3RefineAdapter) or (
                isinstance(adapter, _vlm.Image2DRefineAdapter)
                and adapter._family_id(inner_m) == "minimax_h3_image"
            )
            is_fl2va_trunk = _vlm._is_minimax_h3_fl2va_trunk(model, positive) if is_h3_ref_family else False
            all_up_refs, up_img_refs = _crp._extract_upstream_minimax_refs(positive)
            upstream_single_ref_only = len(all_up_refs) == 1 and len(up_img_refs) == 1

            # 5-layer identity matching via qf_face_id (handles group photos, multi-angle banks,
            # 256-D Torso + ArcFace Hungarian, 0 ms single-ref reuse bypass, and >=64px self-anchoring).
            id_matches = {}
            id_stats = {"num_banks": 0}
            if identity_anchor and qfid_mod is not None:
                tracks_for_id = []
                for seg_idx, seg in enumerate(segments):
                    if seg["num_tracks"] == 0:
                        continue
                    s, e = seg["frame_start"], seg["frame_end"]
                    seg_src = src_rgb_f32[s:e]
                    seg_kpts = seg.get("kpts_norm")
                    for t_idx in range(seg["num_tracks"]):
                        tm = track_meta[(seg_idx, t_idx)]
                        tracks_for_id.append({
                            "key": (seg_idx, t_idx),
                            "seg_src": seg_src,
                            "crop_boxes": seg["crop_boxes"][t_idx],
                            "region_rects_norm": seg["region_rects_norm"][t_idx],
                            "frame_weights": seg["frame_weights"][t_idx],
                            "face_px": tm["face_px"],
                            "sharpness": tm["sharpness"],
                            "kpts_norm": seg_kpts[t_idx] if seg_kpts is not None else None,
                            "t_star": tm["t_star"],
                        })
                if tracks_for_id:
                    id_res = qfid_mod.match_tracks_to_references(
                        tracks=tracks_for_id,
                        ref_arr=ref_arr,
                        face_id_model=face_id_model,
                        identity_anchor=identity_anchor,
                        canvas_h=canvas_h,
                        canvas_w=canvas_w,
                        detector_name=det_name,
                        upstream_single_ref_only=upstream_single_ref_only,
                    )
                    id_matches = id_res.get("matches", {})
                    id_stats = id_res.get("stats", {"num_banks": 0})

            anchor_lat_cache = {}
            try:
                with _vlm._temporary_dense_model(model) as work_model:
                    # 1) Build canonical sub-span work items & collect de-shine-only tracks
                    work_items = []
                    vlm_cond_cache = {}
                    clean_text_cond_cache = {}
                    anchor_ndim_base = adapter.anchor_latent_ndim(work_model)

                    for seg_idx, seg in enumerate(segments):
                        if seg["num_tracks"] == 0:
                            continue
                        s, e = seg["frame_start"], seg["frame_end"]
                        seg_len = e - s
                        sf_head, sf_tail = _crp._compute_segment_seam_fade(seg)
                        seg_src = src_rgb_f32[s:e]
                        seg_src_cuda = (
                            src_cuda_f32[s:e]
                            if (src_cuda_f32 is not None and _vlm._cached_dev_flags_support(native) is not False)
                            else None
                        )
                        p_period, _p_init, _p_lat = (int(chunk_spec[0]), int(chunk_spec[1]), int(chunk_spec[2]))
                        seg_kpts = seg.get("kpts_norm")

                        for t_idx in range(seg["num_tracks"]):
                            tm = track_meta[(seg_idx, t_idx)]
                            t_boxes = seg["crop_boxes"][t_idx]
                            t_rects = seg["region_rects_norm"][t_idx]
                            t_weights = seg["frame_weights"][t_idx]
                            t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                            t_kpts = seg_kpts[t_idx] if seg_kpts is not None else None

                            if not tm["needs_diff"]:
                                if deshine_f == 0.0:
                                    continue
                                deshine_src = (
                                    seg_src_cuda
                                    if (seg_src_cuda is not None and _vlm._cached_dev_flags_support(native) is not False)
                                    else seg_src
                                )
                                crops_np = _crp._call_native_crop(
                                    native,
                                    deshine_src,
                                    t_boxes,
                                    t_rolls,
                                    canvas_h=canvas_h,
                                    canvas_w=canvas_w,
                                    pad_to_frames=0,
                                    use_v2=use_v2_native,
                                    out_to_dev=_vlm._is_cuda_tensor(deshine_src),
                                )
                                _crp._call_native_stitch_inplace(
                                    native,
                                    _ensure_out_buf()[s:e],
                                    crops_np[:seg_len] if _vlm._is_cuda_tensor(crops_np) else np.ascontiguousarray(crops_np[:seg_len], dtype=np.float32),
                                    t_boxes,
                                    t_rects,
                                    t_weights,
                                    t_rolls,
                                    mask_mode=mask_mode,
                                    color_match=cmatch_f,
                                    de_shine=deshine_f,
                                    seam_fade_head=sf_head,
                                    seam_fade_tail=sf_tail,
                                    kpts_norm=t_kpts,
                                    use_v2=use_v2_native,
                                )
                                modified = True
                                continue

                            id_entry = id_matches.get((seg_idx, t_idx), {})
                            matched_anchor = id_entry.get("anchor_crop") if identity_anchor else None
                            matched_ext = bool(id_entry.get("matched_external", False))
                            single_ref_reuse = bool(id_entry.get("single_ref_reuse", False))
                            bank_id = id_entry.get("bank_id")
                            strip_refs = bool(
                                is_h3_ref_family
                                and identity_anchor
                                and not matched_ext
                                and (len(all_up_refs) > 0 or ref_arr is not None)
                                and id_stats.get("num_banks", 0) >= 1
                            )
                            replace_refs = bool(is_h3_ref_family and matched_ext)

                            alpha_arr = tm["alpha"]
                            active_alpha = np.ascontiguousarray(
                                alpha_arr * (np.asarray(t_weights, dtype=np.float32) > 1e-4).astype(np.float32),
                                dtype=np.float32,
                            )
                            face_px_arr = tm["face_px"]
                            if adaptive_denoise and (
                                active_alpha.size == 0 or float(np.max(active_alpha)) < _vlm.ADAPTIVE_SKIP_ALPHA
                            ):
                                continue
                            if adaptive_denoise and deshine_f <= 1e-6:
                                active_spans = _crp._find_active_spans(
                                    active_alpha,
                                    thresh=_vlm.ADAPTIVE_SKIP_ALPHA,
                                    pad=4,
                                    merge_gap=16,
                                    frame_weights=t_weights,
                                )
                                if (
                                    len(active_spans) > 1
                                    and chunk_i >= 129
                                    and p_period > 1
                                    and (free_vram_bytes is None or int(free_vram_bytes) >= 22 * 1024**3)
                                ):
                                    eff_chunk_len, _ = _crp._effective_temporal_chunk_len(
                                        chunk_i, overlap_i, chunk_spec, free_vram_bytes=free_vram_bytes
                                    )
                                    active_spans = _crp._coalesce_visible_spans(
                                        active_spans,
                                        max_merged_len=eff_chunk_len,
                                        frame_weights=t_weights,
                                    )
                            else:
                                active_spans = [(0, seg_len)]
                            if not active_spans:
                                continue

                            # Expand Zoom-Alpha push-in/pull-out spans aligned to model period with p_init overlap.
                            expanded_spans = []
                            for raw_s, raw_e in active_spans:
                                if adaptive_denoise:
                                    parts = _crp._split_zoom_alpha_span(raw_s, raw_e, active_alpha, t_weights, chunk_spec)
                                else:
                                    parts = [{"span": (raw_s, raw_e), "ov_start": None, "ov_len": 0, "role": "single", "use_p85": False}]
                                zoom_gid = (seg_idx, t_idx, raw_s, raw_e) if len(parts) > 1 else None
                                for part in parts:
                                    part["zoom_gid"] = zoom_gid
                                    expanded_spans.append(part)

                            track_seed = (seed_i + (seg_idx * 31 + t_idx) * 1009) & 0xFFFFFFFFFFFFFFFF
                            anchor_ndim = anchor_ndim_base if (matched_anchor is not None and not strip_refs) else None

                            for sub_idx, sp_desc in enumerate(expanded_spans):
                                span_s, span_e = sp_desc["span"]
                                span_alpha = active_alpha[span_s:span_e]
                                span_face_px = face_px_arr[span_s:span_e]
                                span_canvas_req, span_max_face_px = _crp._resolve_span_canvas_size(
                                    canvas_i,
                                    span_face_px,
                                    span_alpha,
                                    adaptive_denoise=adaptive_denoise,
                                    spatial_compression=r_s_vae,
                                    refine_mode=refine_mode,
                                )
                                eff_mode = _crp._resolve_span_mode(refine_mode, span_max_face_px)
                                span_len = span_e - span_s
                                span_canvas_h, span_canvas_w, _ = adapter.align_geometry(
                                    model, vae, span_canvas_req, span_len
                                )
                                eff_steps = max(steps_i, pol.redraw_steps_floor) if eff_mode == "redraw" else steps_i

                                span_boxes = np.ascontiguousarray(t_boxes[span_s:span_e], dtype=np.float32)
                                span_rects = np.ascontiguousarray(t_rects[span_s:span_e], dtype=np.float32)
                                span_kpts = (
                                    np.ascontiguousarray(t_kpts[span_s:span_e], dtype=np.float32)
                                    if t_kpts is not None
                                    else None
                                )
                                if eff_mode == "redraw":
                                    span_boxes, span_rects, span_kpts = _crp._tighten_small_face_crop_geometry(
                                        span_boxes, span_rects, span_kpts
                                    )

                                # Pre-encode VLM <Picture 1> ONCE per unique matched external bank_id on main thread.
                                user_pos_text = _vlm._extract_cond_prompt_text(positive, _vlm._DEFAULT_VLM_POS_TEXT)
                                user_neg_text = _vlm._extract_cond_prompt_text(negative, "")
                                vlm_override = None
                                should_vlm = (
                                    is_h3_ref_family
                                    and not is_fl2va_trunk
                                    and not single_ref_reuse
                                    and matched_ext
                                    and matched_anchor is not None
                                    and clip is not None
                                    and vlm_env != "off"
                                )
                                if should_vlm:
                                    bkey = bank_id if bank_id is not None else (seg_idx, t_idx)
                                    if bkey not in vlm_cond_cache:
                                        vlm_cond_cache[bkey] = _vlm._encode_vlm_ref_pair(
                                            clip,
                                            matched_anchor,
                                            cfg_f,
                                            pos_text=user_pos_text,
                                            neg_text=user_neg_text,
                                        )
                                    vlm_override = vlm_cond_cache[bkey]

                                clean_text_pos_override = None
                                clean_text_neg_override = None
                                should_clean_text = (
                                    strip_refs
                                    and is_h3_ref_family
                                    and not is_fl2va_trunk
                                    and clip is not None
                                    and vlm_env != "off"
                                )
                                if should_clean_text:
                                    if _vlm._cond_has_token_tags(positive):
                                        if "pos" not in clean_text_cond_cache:
                                            clean_text_cond_cache["pos"] = _vlm._encode_clean_text_cond(
                                                clip, user_pos_text
                                            )
                                        clean_text_pos_override = clean_text_cond_cache["pos"]
                                    if negative is not None and _vlm._cond_has_token_tags(negative):
                                        if "neg" not in clean_text_cond_cache:
                                            clean_text_cond_cache["neg"] = _vlm._encode_clean_text_cond(
                                                clip, user_neg_text
                                            )
                                        clean_text_neg_override = clean_text_cond_cache["neg"]

                                span_seed = (
                                    track_seed
                                    if len(expanded_spans) == 1
                                    else ((track_seed + sub_idx * 17) & 0xFFFFFFFFFFFFFFFF)
                                )
                                cost = float(max(1, eff_steps) * max(1, span_len) * span_canvas_h * span_canvas_w)
                                work_items.append({
                                    "order_key": (seg_idx, t_idx, sub_idx),
                                    "seg_idx": seg_idx,
                                    "t_idx": t_idx,
                                    "seg_start": s,
                                    "seg_len": seg_len,
                                    "sf_head": sf_head,
                                    "sf_tail": sf_tail,
                                    "seg_src": seg_src,
                                    "seg_src_cuda": seg_src_cuda,
                                    "t_weights": t_weights,
                                    "t_rolls": t_rolls,
                                    "alpha_arr": alpha_arr,
                                    "span": (span_s, span_e),
                                    "ov_start": sp_desc["ov_start"],
                                    "ov_len": sp_desc["ov_len"],
                                    "role": sp_desc["role"],
                                    "use_p85": sp_desc["use_p85"],
                                    "zoom_gid": sp_desc["zoom_gid"],
                                    "span_boxes": span_boxes,
                                    "span_rects": span_rects,
                                    "span_kpts": span_kpts,
                                    "span_canvas_h": span_canvas_h,
                                    "span_canvas_w": span_canvas_w,
                                    "span_max_face_px": span_max_face_px,
                                    "refine_mode": str(refine_mode),
                                    "eff_mode": eff_mode,
                                    "eff_steps": eff_steps,
                                    "matched_anchor": matched_anchor,
                                    "anchor_ndim": anchor_ndim,
                                    "single_ref_reuse": single_ref_reuse,
                                    "vlm_cond_override": vlm_override,
                                    "strip_refs": strip_refs,
                                    "replace_refs": replace_refs,
                                    "clean_text_pos_override": clean_text_pos_override,
                                    "clean_text_neg_override": clean_text_neg_override,
                                    "span_seed": span_seed,
                                    "cost": cost,
                                })

                    # 2) Execute work items via 3-Layer Multi-GPU routing (Layer C / Layer B / Layer A)
                    completed_results = {}
                    world = len(eff_devices)
                    supports_rl = adapter.supports_rank_local(work_model) if world >= 2 else False
                    exec_did0 = int(eff_devices[0]) if eff_devices else 0
                    rank0_pinned_model = None
                    rank0_shortcircuit = False
                    if world >= 2 and len(work_items) == 1 and supports_rl and cfg_f <= 1.0:
                        wi0 = work_items[0]
                        span_len0 = wi0["span"][1] - wi0["span"][0]
                        rs_eff0 = max(1, int(r_s_vae))
                        rt_eff0 = max(1, int(chunk_spec[0]))
                        lat_t0 = 1 if span_len0 <= 1 else max(1, 1 + (span_len0 - 1 + rt_eff0 - 1) // rt_eff0)
                        s_crop = (wi0["span_canvas_h"] // max(1, rs_eff0 * 2)) * (
                            wi0["span_canvas_w"] // max(1, rs_eff0 * 2)
                        ) * lat_t0
                        if s_crop < pol.cfg_short_seq_tokens:
                            pinned0 = adapter.clone_for_rank(work_model, 0, exec_did0)
                            if pinned0 is not None:
                                rank0_pinned_model = pinned0
                                rank0_shortcircuit = True

                    if world >= 2 and len(work_items) >= 1 and not rank0_shortcircuit:
                        inner_auth_m = _vlm._inner_model(work_model)
                        qf_auth_obj = getattr(inner_auth_m, "_qf", None)
                        raw_api_key = getattr(qf_auth_obj, "_api_key", None)
                        if not (isinstance(raw_api_key, str) and raw_api_key.strip()):
                            raw_api_key = getattr(inner_auth_m, "_api_key", None)
                        explicit_api_key = raw_api_key.strip() if isinstance(raw_api_key, str) and raw_api_key.strip() else None
                        if qfe_mod is not None and callable(getattr(qfe_mod, "enforce_multigpu_entitlement", None)):
                            qfe_mod.enforce_multigpu_entitlement(
                                native, world, device_id=exec_did0, api_key_override=explicit_api_key
                            )
                        else:
                            _crp._enforce_multigpu_entitlement_direct(
                                native, world, device_id=exec_did0, api_key_override=explicit_api_key
                            )

                    if world >= 2 and len(work_items) >= 2 and supports_rl:
                        # Layer A: Model-agnostic Crop/Track-Parallel LPT ThreadPoolExecutor
                        lpt_queue = sorted(work_items, key=lambda wi: wi["cost"], reverse=True)
                        q_lock = threading.Lock()
                        vae_lock = threading.Lock()
                        cancel_event = threading.Event()
                        oom_fallback_items = []
                        worker_errors = []

                        def _pop_next_item():
                            with q_lock:
                                return lpt_queue.pop(0) if lpt_queue else None

                        def _drain_pending_into_fallback():
                            with q_lock:
                                while lpt_queue:
                                    oom_fallback_items.append(lpt_queue.pop(0))

                        def _run_rank_worker(rank_idx):
                            did = int(eff_devices[rank_idx])
                            rank_model = adapter.clone_for_rank(work_model, rank_idx, did)
                            if rank_model is None:
                                rank_model = work_model
                            rank_adapter = _crp.select_refine_adapter(rank_model, vae, n_frames)
                            rank_vae = _vlm._RankLocalVAEProxy(
                                vae, rank=rank_idx, device_id=did, vae_lock=vae_lock, required_world=world
                            )
                            rank_cache = {}
                            try:
                                while not cancel_event.is_set():
                                    if _crp._processing_interrupted():
                                        cancel_event.set()
                                        _vlm._drain_rank_streams(eff_devices, native, torch_mod=torch)
                                        break
                                    wi = _pop_next_item()
                                    if wi is None:
                                        break
                                    try:
                                        res = _execute_span_inference(
                                            work_item=wi,
                                            work_model=rank_model,
                                            vae=rank_vae,
                                            adapter=rank_adapter,
                                            positive=positive,
                                            negative=negative,
                                            native=native,
                                            use_v2_native=use_v2_native,
                                            steps_i=steps_i,
                                            denoise_f=denoise_f,
                                            cfg_f=cfg_f,
                                            adaptive_denoise=adaptive_denoise,
                                            deshine_f=deshine_f,
                                            r_s_vae=r_s_vae,
                                            chunk_i=chunk_i,
                                            overlap_i=overlap_i,
                                            chunk_spec=chunk_spec,
                                            free_vram_bytes=free_vram_bytes,
                                            flow_lock_env=flow_lock_env,
                                            exec_device_id=did,
                                            anchor_lat_cache=rank_cache,
                                            cancel_event=cancel_event,
                                        )
                                        completed_results[wi["order_key"]] = res
                                    except InterruptedError as exc:
                                        cancel_event.set()
                                        _vlm._drain_rank_streams(eff_devices, native, torch_mod=torch)
                                        worker_errors.append(exc)
                                        break
                                    except Exception as exc:  # noqa: BLE001
                                        if rank_idx > 0 and _crp._is_cuda_oom_error(exc):
                                            _vlm._log.warning(
                                                "QuantFuncRegionRefine: OOM on secondary rank=%d (cuda:%d); "
                                                "draining streams, clearing caches, and handing remaining tasks to Rank 0.",
                                                rank_idx,
                                                did,
                                            )
                                            _vlm._drain_rank_streams(eff_devices, native, torch_mod=torch)
                                            with q_lock:
                                                oom_fallback_items.append(wi)
                                            _drain_pending_into_fallback()
                                            for clr_d in eff_devices:
                                                try:
                                                    if torch.cuda.is_available():
                                                        with torch.cuda.device(int(clr_d)):
                                                            torch.cuda.empty_cache()
                                                except Exception:  # noqa: BLE001
                                                    pass
                                            break
                                        _vlm._drain_rank_streams(eff_devices, native, torch_mod=torch)
                                        cancel_event.set()
                                        worker_errors.append(exc)
                                        break
                            finally:
                                _vlm._drain_rank_streams((did,), native, torch_mod=torch)
                                rank_inner = _vlm._inner_model(rank_model)
                                r_qf = getattr(rank_inner, "_qf", None) if rank_inner is not None else None
                                if r_qf is not None and callable(getattr(r_qf, "end_session_if_open", None)):
                                    try:
                                        r_qf.end_session_if_open()
                                    except Exception:  # noqa: BLE001
                                        pass
                                rank_cache.clear()
                                if hasattr(rank_adapter, "_anchor_lat_cache"):
                                    rank_adapter._anchor_lat_cache = None

                        with ThreadPoolExecutor(max_workers=world) as pool:
                            futures = [pool.submit(_run_rank_worker, r) for r in range(world)]
                            for fut in futures:
                                fut.result()

                        if cancel_event.is_set() or worker_errors:
                            _vlm._drain_rank_streams(eff_devices, native, torch_mod=torch)
                            if worker_errors:
                                raise worker_errors[0]
                            raise InterruptedError("QuantFuncRegionRefine: cancelled during multi-GPU execution")

                        if oom_fallback_items:
                            did0 = int(eff_devices[0])
                            r0_model = adapter.clone_for_rank(work_model, 0, did0) or work_model
                            r0_adapter = _crp.select_refine_adapter(r0_model, vae, n_frames)
                            r0_vae = _vlm._RankLocalVAEProxy(
                                vae, rank=0, device_id=did0, vae_lock=vae_lock, required_world=world
                            )
                            try:
                                for wi in sorted(oom_fallback_items, key=lambda x: x["order_key"]):
                                    if wi["order_key"] not in completed_results:
                                        completed_results[wi["order_key"]] = _execute_span_inference(
                                            work_item=wi,
                                            work_model=r0_model,
                                            vae=r0_vae,
                                            adapter=r0_adapter,
                                            positive=positive,
                                            negative=negative,
                                            native=native,
                                            use_v2_native=use_v2_native,
                                            steps_i=steps_i,
                                            denoise_f=denoise_f,
                                            cfg_f=cfg_f,
                                            adaptive_denoise=adaptive_denoise,
                                            deshine_f=deshine_f,
                                            r_s_vae=r_s_vae,
                                            chunk_i=chunk_i,
                                            overlap_i=overlap_i,
                                            chunk_spec=chunk_spec,
                                            free_vram_bytes=free_vram_bytes,
                                            flow_lock_env=flow_lock_env,
                                            exec_device_id=did0,
                                            anchor_lat_cache=anchor_lat_cache,
                                        )
                            finally:
                                _vlm._drain_rank_streams((did0,), native, torch_mod=torch)
                                r0_inner = _vlm._inner_model(r0_model)
                                r0_qf = getattr(r0_inner, "_qf", None) if r0_inner is not None else None
                                if r0_qf is not None and callable(getattr(r0_qf, "end_session_if_open", None)):
                                    try:
                                        r0_qf.end_session_if_open()
                                    except Exception:  # noqa: BLE001
                                        pass
                    else:
                        # Layer C (world<=1) OR Layer B (M==1 or StageSplit / UlyssesSp)
                        exec_model = work_model
                        exec_vae = vae
                        exec_adapter = adapter
                        exec_did = exec_did0

                        if rank0_shortcircuit and rank0_pinned_model is not None:
                            exec_model = rank0_pinned_model
                            exec_vae = _vlm._RankLocalVAEProxy(vae, rank=0, device_id=exec_did, required_world=world)
                            exec_adapter = _crp.select_refine_adapter(exec_model, exec_vae, n_frames)

                        try:
                            for wi in work_items:
                                completed_results[wi["order_key"]] = _execute_span_inference(
                                    work_item=wi,
                                    work_model=exec_model,
                                    vae=exec_vae,
                                    adapter=exec_adapter,
                                    positive=positive,
                                    negative=negative,
                                    native=native,
                                    use_v2_native=use_v2_native,
                                    steps_i=steps_i,
                                    denoise_f=denoise_f,
                                    cfg_f=cfg_f,
                                    adaptive_denoise=adaptive_denoise,
                                    deshine_f=deshine_f,
                                    r_s_vae=r_s_vae,
                                    chunk_i=chunk_i,
                                    overlap_i=overlap_i,
                                    chunk_spec=chunk_spec,
                                    free_vram_bytes=free_vram_bytes,
                                    flow_lock_env=flow_lock_env,
                                    exec_device_id=exec_did,
                                    anchor_lat_cache=anchor_lat_cache,
                                )
                                if free_vram_bytes is not None and int(free_vram_bytes) < 16 * 1024**3:
                                    _soft_empty_comfy_cache()
                        finally:
                            if rank0_shortcircuit and rank0_pinned_model is not None:
                                _vlm._drain_rank_streams((exec_did,), native, torch_mod=torch)
                                rp_inner = _vlm._inner_model(rank0_pinned_model)
                                rp_qf = getattr(rp_inner, "_qf", None) if rp_inner is not None else None
                                if rp_qf is not None and callable(getattr(rp_qf, "end_session_if_open", None)):
                                    try:
                                        rp_qf.end_session_if_open()
                                    except Exception:  # noqa: BLE001
                                        pass

                    # 3) Stitch all completed spans strictly in canonical (seg, track, sub_span) order
                    #    preserving pre_span_out before left stitch so cross-span cosine blend never loses prior tracks!
                    zoom_overlap_state = {}
                    for wi in sorted(work_items, key=lambda x: x["order_key"]):
                        res = completed_results[wi["order_key"]]
                        s = wi["seg_start"]
                        seg_len = wi["seg_len"]
                        span_s, span_e = wi["span"]
                        span_sf_head = wi["sf_head"] if span_s == 0 else 0
                        span_sf_tail = wi["sf_tail"] if span_e == seg_len else 0
                        out_slice = _ensure_out_buf()[s + span_s : s + span_e]
                        zgid = wi["zoom_gid"]
                        role = wi["role"]
                        ov_s = wi["ov_start"]
                        ov_l = wi["ov_len"]

                        if zgid is not None and role == "left" and ov_s is not None and ov_l > 0:
                            full_buf = _ensure_out_buf()
                            pre_span_out = _vlm._copy_buf(full_buf[s + ov_s : s + ov_s + ov_l])
                            _crp._call_native_stitch_inplace(
                                native,
                                out_slice,
                                res["blended_np"],
                                res["span_boxes"],
                                res["span_rects"],
                                res["stitch_weights"],
                                res["span_rolls"],
                                mask_mode=mask_mode,
                                color_match=cmatch_f,
                                de_shine=deshine_f,
                                seam_fade_head=span_sf_head,
                                seam_fade_tail=span_sf_tail,
                                kpts_norm=res["span_kpts"],
                                use_v2=use_v2_native,
                            )
                            out_left = _vlm._copy_buf(full_buf[s + ov_s : s + ov_s + ov_l])
                            zoom_overlap_state[zgid] = (pre_span_out, out_left, ov_s, ov_l, s)
                        elif zgid is not None and role == "right" and zgid in zoom_overlap_state:
                            pre_span_out, out_left, prev_ov_s, prev_ov_l, prev_s = zoom_overlap_state.pop(zgid)
                            full_buf = _ensure_out_buf()
                            # Restore pre-left snapshot (keeps prior tracks 0..t-1 intact, zero left outer halo!).
                            full_buf[prev_s + prev_ov_s : prev_s + prev_ov_s + prev_ov_l] = pre_span_out
                            _crp._call_native_stitch_inplace(
                                native,
                                out_slice,
                                res["blended_np"],
                                res["span_boxes"],
                                res["span_rects"],
                                res["stitch_weights"],
                                res["span_rolls"],
                                mask_mode=mask_mode,
                                color_match=cmatch_f,
                                de_shine=deshine_f,
                                seam_fade_head=span_sf_head,
                                seam_fade_tail=span_sf_tail,
                                kpts_norm=res["span_kpts"],
                                use_v2=use_v2_native,
                            )
                            out_right = full_buf[prev_s + prev_ov_s : prev_s + prev_ov_s + prev_ov_l]
                            for idx_ov in range(prev_ov_l):
                                w_cos = 0.5 * (1.0 - math.cos(math.pi * float(idx_ov + 1) / float(prev_ov_l + 1)))
                                full_buf[prev_s + prev_ov_s + idx_ov] = (
                                    (1.0 - w_cos) * out_left[idx_ov] + w_cos * out_right[idx_ov]
                                )
                        else:
                            _crp._call_native_stitch_inplace(
                                native,
                                out_slice,
                                res["blended_np"],
                                res["span_boxes"],
                                res["span_rects"],
                                res["stitch_weights"],
                                res["span_rolls"],
                                mask_mode=mask_mode,
                                color_match=cmatch_f,
                                de_shine=deshine_f,
                                seam_fade_head=span_sf_head,
                                seam_fade_tail=span_sf_tail,
                                kpts_norm=res["span_kpts"],
                                use_v2=use_v2_native,
                            )
                        modified = True
            finally:
                anchor_lat_cache.clear()
                if hasattr(adapter, "_anchor_lat_cache"):
                    adapter._anchor_lat_cache = None
                _soft_empty_comfy_cache()
        else:
            # Zero-diffusion path: either explicit steps==0/denoise==0 OR all tracks skipped by adaptive_denoise.
            canvas_h = canvas_w = canvas_i
            for seg in segments:
                if seg["num_tracks"] == 0:
                    continue
                if run_diffusion and deshine_f == 0.0:
                    continue
                s, e = seg["frame_start"], seg["frame_end"]
                seg_len = e - s
                sf_head, sf_tail = _crp._compute_segment_seam_fade(seg)
                seg_src = src_rgb_f32[s:e]
                seg_src_cuda = (
                    src_cuda_f32[s:e]
                    if (src_cuda_f32 is not None and _vlm._cached_dev_flags_support(native) is not False)
                    else None
                )
                seg_kpts = seg.get("kpts_norm")
                for t_idx in range(seg["num_tracks"]):
                    t_rolls = seg["roll_angles"][t_idx] if seg["roll_angles"] is not None else None
                    t_kpts = seg_kpts[t_idx] if seg_kpts is not None else None
                    deshine_src = (
                        seg_src_cuda
                        if (seg_src_cuda is not None and _vlm._cached_dev_flags_support(native) is not False)
                        else seg_src
                    )
                    crops_np = _crp._call_native_crop(
                        native,
                        deshine_src,
                        seg["crop_boxes"][t_idx],
                        t_rolls,
                        canvas_h=canvas_h,
                        canvas_w=canvas_w,
                        pad_to_frames=0,
                        use_v2=use_v2_native,
                        out_to_dev=_vlm._is_cuda_tensor(deshine_src),
                    )
                    refined_np = (
                        crops_np[:seg_len]
                        if _vlm._is_cuda_tensor(crops_np)
                        else np.ascontiguousarray(crops_np[:seg_len], dtype=np.float32)
                    )
                    _crp._call_native_stitch_inplace(
                        native,
                        _ensure_out_buf()[s:e],
                        refined_np,
                        seg["crop_boxes"][t_idx],
                        seg["region_rects_norm"][t_idx],
                        seg["frame_weights"][t_idx],
                        t_rolls,
                        mask_mode=mask_mode,
                        color_match=cmatch_f,
                        de_shine=deshine_f,
                        seam_fade_head=sf_head,
                        seam_fade_tail=sf_tail,
                        kpts_norm=t_kpts,
                        use_v2=use_v2_native,
                    )
                    modified = True

        if not modified or out_buf_f32 is None:
            return (images,)

        if isinstance(out_buf_f32, torch.Tensor):
            out_rgb = out_buf_f32.to(device=orig_device, dtype=orig_dtype)
        else:
            out_rgb = torch.from_numpy(out_buf_f32).to(device=orig_device, dtype=orig_dtype)
        if channels == 4:
            out_img = torch.cat([out_rgb, images[..., 3:4].clone()], dim=-1)
        else:
            out_img = out_rgb
        return (out_img,)


def _soft_empty_comfy_cache():
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        if callable(getattr(mm, "soft_empty_cache", None)):
            mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass
