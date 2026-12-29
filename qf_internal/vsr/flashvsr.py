"""QuantFunc FlashVSR / FlashVSR+ (1.3B Streaming DMD) ComfyUI Loader and Upscale nodes."""

from __future__ import annotations

from .. import _facade as _qf_fac_vsr

from collections.abc import Callable, Mapping
import os
from typing import Any

from . import _common_facade as qf_vsr_common

_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)

_FAMILY = "flashvsr"
_FORBIDDEN_HEADER_HINTS: tuple[str, ...] = ("vid_in.proj", "lq_proj_in.conv1")
_FORBIDDEN_NAME_TOKENS: tuple[str, ...] = ("seedvr2", "relayvsr", "relay_vsr")


class QuantFuncFlashVSRLoader:
    """Load FlashVSR/FlashVSR+ DiT, optional LQ projection, TCDecoder/VAE, and prompt embedding."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Load a QuantFunc FlashVSR / FlashVSR+ 1.3B streaming video upscaler with buffer or causal "
        "LQ projection, TCDecoder/VAE selection, and positive prompt conditioning."
    )
    RETURN_TYPES = ("QF_FLASHVSR_PIPE",)
    RETURN_NAMES = ("flashvsr_pipe",)
    OUTPUT_TOOLTIPS = ("Loaded FlashVSR pipeline bundle ready for QuantFuncFlashVSRUpscale.",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        vcfg = qf_vsr_common.load_vsr_manifest(_FAMILY)["vsr_config"]
        lim = qf_vsr_common.vsr_limits()
        ext_all = (".safetensors", ".ckpt", ".pth")
        dit_choices = qf_vsr_common.list_model_choices(("diffusion_models", "upscale_models"), extensions=ext_all)
        lq_choices = qf_vsr_common.list_model_choices(
            ("diffusion_models", "upscale_models"),
            extensions=ext_all,
            include_embedded=True,
        )
        dec_choices = qf_vsr_common.list_model_choices(("vae", "upscale_models"), extensions=ext_all)
        prompt_choices = qf_vsr_common.list_model_choices(
            ("text_encoders", "upscale_models", "checkpoints"),
            extensions=ext_all,
            include_embedded=True,
        )
        scales = [str(int(s)) for s in vcfg["supported_scales"]]
        return {
            "required": {
                "dit_name": (
                    dit_choices,
                    {"tooltip": "FlashVSR or FlashVSR+ 1.3B DiT checkpoint (.safetensors / .ckpt / .pth)."},
                ),
                "lq_proj_name": (
                    lq_choices,
                    {"default": "embedded", "tooltip": "LQ projection module weights or 'embedded' when bundled inside DiT."},
                ),
                "vae_or_tcdecoder_name": (
                    dec_choices,
                    {"tooltip": "TCDecoder (.pth/.ckpt/.safetensors) for tiny/tiny_long, or Wan VAE for full mode."},
                ),
                "prompt_emb_name": (
                    prompt_choices,
                    {"default": "embedded", "tooltip": "Positive prompt embedding (.safetensors / .pth) or 'embedded'."},
                ),
                "lq_proj_mode": (
                    list(vcfg["lq_proj_modes"]),
                    {"default": str(vcfg["default_lq_proj_mode"]), "tooltip": "LQ projection mode: buffer (FlashVSR v1.0) or causal (FlashVSR v1.1)."},
                ),
                "mode": (
                    list(vcfg["modes"]),
                    {"default": str(vcfg["default_mode"]), "tooltip": "Streaming decode mode: tiny_long, tiny, or full (Wan VAE)."},
                ),
                "upscale_factor": (
                    scales,
                    {"default": str(int(vcfg["default_scale"])), "tooltip": "Super-resolution scale factor (2 or 4)."},
                ),
                "attention_backend": (
                    list(qf_vsr_common.VALID_ATTENTION_BACKENDS),
                    {"default": "auto", "tooltip": "Attention backend (leave auto for balanced quality and throughput)."},
                ),
                "offload_mode": (
                    list(qf_vsr_common.VALID_OFFLOAD_MODES),
                    {"default": "auto", "tooltip": "Memory offloading strategy across streaming stages."},
                ),
                "vram_budget_mb": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": lim.max_vram_budget_mb,
                        "step": 256,
                        "tooltip": "Optional VRAM budget cap in MiB (0 = automatic).",
                    },
                ),
            },
            "optional": {
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {"tooltip": "Optional multi-GPU configuration from QuantFunc Multi-GPU Config."},
                ),
                "gpu_devices": _qmg.gpu_devices_input(tooltip=_qmg.GPU_DEVICES_VSR_TOOLTIP),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, gpu_devices="auto"):
        try:
            _qmg.validate_gpu_devices_input(gpu_devices)
        except ValueError as exc:
            return str(exc)
        return True

    def load(
        self,
        dit_name: str,
        lq_proj_name: str = "embedded",
        vae_or_tcdecoder_name: str = "",
        prompt_emb_name: str = "embedded",
        lq_proj_mode: str = "buffer",
        mode: str = "tiny_long",
        upscale_factor: int | str = "4",
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Mapping[str, Any] | None = None,
        gpu_devices: str = _qmg.GPU_DEVICES_AUTO,
        *,
        _folder_paths: Any = None,
        _lib: Any = None,
        _runner: Callable[..., Any] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _device_count_probe: Callable[[], int | None] | None = None,
        _cache_dir: str | None = None,
        _gpu_probe: Callable[[], Any] | None = None,
    ) -> tuple[dict[str, Any]]:
        manifest = qf_vsr_common.load_vsr_manifest(_FAMILY)
        vcfg = manifest["vsr_config"]

        if mode not in qf_vsr_common.VALID_FLASH_MODES:
            raise ValueError(f"FlashVSR mode must be one of {qf_vsr_common.VALID_FLASH_MODES}, got {mode!r}")
        if lq_proj_mode not in qf_vsr_common.VALID_LQ_PROJ_MODES:
            raise ValueError(
                f"FlashVSR lq_proj_mode must be one of {qf_vsr_common.VALID_LQ_PROJ_MODES}, got {lq_proj_mode!r}"
            )
        supported = tuple(int(s) for s in vcfg["supported_scales"])
        scale = qf_vsr_common.parse_upscale_factor(upscale_factor, supported, family_label="FlashVSR")

        lower_dit = os.path.basename(dit_name).lower()
        for tok in _FORBIDDEN_NAME_TOKENS:
            if tok in lower_dit:
                raise ValueError(
                    f"Checkpoint {dit_name!r} does not appear to belong to FlashVSR (found {tok!r})"
                )

        lower_dec = os.path.basename(vae_or_tcdecoder_name).lower()
        if mode == "full" and "tcdecoder" in lower_dec:
            raise ValueError(
                f"FlashVSR mode='full' requires a Wan VAE artifact, cannot use TCDecoder {vae_or_tcdecoder_name!r}"
            )

        dit_raw, dit_roots = qf_vsr_common.resolve_model_file(
            dit_name,
            ("diffusion_models", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        lq_raw, lq_roots = qf_vsr_common.resolve_model_file(
            lq_proj_name,
            ("diffusion_models", "upscale_models"),
            allow_embedded=True,
            folder_paths_mod=_folder_paths,
        )
        dec_raw, dec_roots = qf_vsr_common.resolve_model_file(
            vae_or_tcdecoder_name,
            ("vae", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        prompt_raw, prompt_roots = qf_vsr_common.resolve_model_file(
            prompt_emb_name,
            ("text_encoders", "upscale_models", "checkpoints"),
            allow_embedded=True,
            folder_paths_mod=_folder_paths,
        )
        assert dit_raw is not None and dec_raw is not None

        dit_path = qf_vsr_common.ensure_safetensors_artifact(
            dit_raw,
            allowed_roots=dit_roots,
            cache_dir=_cache_dir,
            folder_paths_mod=_folder_paths,
        )
        lq_proj_path = (
            qf_vsr_common.ensure_safetensors_artifact(
                lq_raw,
                allowed_roots=lq_roots,
                cache_dir=_cache_dir,
                folder_paths_mod=_folder_paths,
            )
            if lq_raw is not None
            else None
        )
        dec_path = qf_vsr_common.ensure_safetensors_artifact(
            dec_raw,
            allowed_roots=dec_roots,
            cache_dir=_cache_dir,
            folder_paths_mod=_folder_paths,
        )
        prompt_emb_path = (
            qf_vsr_common.ensure_safetensors_artifact(
                prompt_raw,
                allowed_roots=prompt_roots,
                cache_dir=_cache_dir,
                single_tensor_key="positive_conditioning",
                folder_paths_mod=_folder_paths,
            )
            if prompt_raw is not None
            else None
        )

        qf_vsr_common.validate_family_checkpoint_header(
            dit_path,
            manifest,
            forbidden_prefixes=_FORBIDDEN_HEADER_HINTS,
        )
        if _runner is None and prompt_emb_path is None:
            dit_keys, _ = qf_vsr_common.sniff_safetensors_header(dit_path)
            if dit_keys and not any(
                k == "positive_conditioning" or k.endswith(".positive_conditioning")
                for k in dit_keys
            ):
                raise ValueError(
                    "QuantFuncFlashVSRLoader: selected DiT checkpoint does not embed "
                    "'positive_conditioning', and prompt_emb_name='embedded'. Download "
                    "'posi_prompt.pth' (or 'posi_prompt_emb.pth') into ComfyUI/models/upscale_models/ "
                    "and select it via prompt_emb_name."
                )

        qfmp = qf_vsr_common.get_qfmp_module()
        api_key = qfmp.LOADER_API_KEY.get()

        vae_arch = "wan21_causal3d" if mode == "full" else str(vcfg["vae_arch"])
        eff_par, eff_sm_probe, eff_count_probe = _qmg.resolve_vsr_loader_parallel_config(
            parallel_config,
            gpu_devices,
            gpu_probe=_gpu_probe,
            sm_probe=_sm_probe,
            device_count_probe=_device_count_probe,
        )
        bundle = qf_vsr_common.create_vsr_pipe_bundle(
            family=_FAMILY,
            manifest=manifest,
            dit_path=dit_path,
            vae_path=dec_path,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_par,
            api_key=api_key,
            extra={
                "mode": mode,
                "lq_proj_mode": lq_proj_mode,
                "upscale_factor": scale,
                "vae_arch": vae_arch,
                "lq_proj_path": lq_proj_path,
                "prompt_emb_path": prompt_emb_path,
            },
            lib=_lib,
            runner=_runner,
            sm_probe=eff_sm_probe,
            device_count_probe=eff_count_probe,
        )
        bundle["mode"] = mode
        bundle["lq_proj_mode"] = lq_proj_mode
        bundle["upscale_factor"] = scale
        bundle["lq_proj_path"] = lq_proj_path
        bundle["prompt_emb_path"] = prompt_emb_path
        return (bundle,)


class QuantFuncFlashVSRUpscale:
    """Upscale video clips using FlashVSR LCSA streaming inference, TCDecoder/VAE, and color_fix."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Upscale video clips with QuantFunc FlashVSR / FlashVSR+ (1.3B streaming DMD), supporting "
        "LCSA sparse attention tuning, spatial tiling, full-frame color matching, and audio passthrough."
    )
    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    OUTPUT_TOOLTIPS = (
        "Upscaled frames in ComfyUI IMAGE format (preserves alpha channel if input was RGBA).",
        "Audio passed through unchanged from input when video frame count is preserved.",
    )
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        vcfg = qf_vsr_common.load_vsr_manifest(_FAMILY)["vsr_config"]
        lim = qf_vsr_common.vsr_limits()
        align = int(vcfg["align_multiple"])
        return {
            "required": {
                "flashvsr_pipe": (
                    "QF_FLASHVSR_PIPE",
                    {"tooltip": "FlashVSR pipeline bundle from QuantFuncFlashVSRLoader."},
                ),
                "images": (
                    "IMAGE",
                    {"tooltip": "Input frames [F, H, W, 3] or RGBA images [F, H, W, 4] in [0, 1]."},
                ),
                "topk_ratio": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_topk_ratio"]),
                        "min": 0.1,
                        "max": float(vcfg["max_topk_ratio"]),
                        "step": 0.1,
                        "tooltip": "Locality-constrained sparse attention (LCSA) top-k ratio.",
                    },
                ),
                "kv_ratio": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_kv_ratio"]),
                        "min": float(vcfg["min_kv_ratio"]),
                        "max": float(vcfg["max_kv_ratio"]),
                        "step": 0.5,
                        "tooltip": "LCSA key-value cache budget multiplier.",
                    },
                ),
                "local_range": (
                    "INT",
                    {
                        "default": int(vcfg["default_local_range"]),
                        "min": int(vcfg["min_local_range"]),
                        "max": int(vcfg["max_local_range"]),
                        "step": 2,
                        "tooltip": "Odd local spatial attention window size in [3, 31].",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": (1 << 31) - 1,
                        "tooltip": "Deterministic RNG seed for streaming noise generation.",
                    },
                ),
                "noise_scale": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_sigma"]),
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Input perturbation sigma in [0.0, 2.0].",
                    },
                ),
                "color_correction": (
                    ["wavelet", "lab", "oklab", "adain", "none"],
                    {
                        "default": str(vcfg["default_color_mode"]),
                        "tooltip": "Full-frame color matching applied after spatial tiles blend.",
                    },
                ),
                "fidelity_blend": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_fidelity_blend"]),
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Color correction blend weight in [0.0, 1.0].",
                    },
                ),
                "tile_size": (
                    "INT",
                    {
                        "default": int(vcfg["default_tile_h"]),
                        "min": 0,
                        "max": lim.max_resolution,
                        "step": align,
                        "tooltip": "Spatial tile size in output pixels (0 = automatic from VRAM budget; 128px aligned).",
                    },
                ),
                "tile_overlap": (
                    "INT",
                    {
                        "default": int(vcfg["default_overlap"]),
                        "min": 0,
                        "max": lim.max_resolution // 4,
                        "step": align,
                        "tooltip": "Overlap in output pixels between adjacent spatial tiles.",
                    },
                ),
            },
            "optional": {
                "audio": (
                    "AUDIO",
                    {"tooltip": "Optional audio dictionary passed through losslessly when frame count matches."},
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {"tooltip": "Optional multi-GPU override (auto)."},
                ),
            },
        }

    def upscale(
        self,
        flashvsr_pipe: Mapping[str, Any],
        images: Any,
        topk_ratio: float = 2.0,
        kv_ratio: float = 3.0,
        local_range: int = 9,
        seed: int = 42,
        noise_scale: float = 1.0,
        color_correction: str = "wavelet",
        fidelity_blend: float = 1.0,
        tile_size: int = 768,
        tile_overlap: int = 128,
        audio: Any = None,
        parallel_config: Mapping[str, Any] | None = None,
        *,
        _lib: Any = None,
        _runner: Callable[..., Any] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _device_count_probe: Callable[[], int | None] | None = None,
    ) -> tuple[Any, Any]:
        import torch  # noqa: PLC0415

        if not isinstance(flashvsr_pipe, Mapping) or flashvsr_pipe.get("family") != _FAMILY:
            actual_family = (
                flashvsr_pipe.get("family")
                if isinstance(flashvsr_pipe, Mapping)
                else type(flashvsr_pipe).__name__
            )
            raise ValueError(
                f"QuantFuncFlashVSRUpscale requires a FlashVSR pipe from QuantFuncFlashVSRLoader, got {actual_family!r}"
            )

        runner = _runner if _runner is not None else flashvsr_pipe.get("_runner")
        lib = _lib if _lib is not None else flashvsr_pipe.get("_lib")
        primary_dev_id, _active_parallel = qf_vsr_common.reconcile_execution_parallel_config(
            flashvsr_pipe,
            parallel_config,
            loader_hint="QuantFuncFlashVSRLoader",
            lib=lib,
            runner=runner,
            lib_resolver=lambda: qf_vsr_common.try_resolve_native_lib(
                None, device_id=flashvsr_pipe.get("primary_device_id")
            ),
            forbidden_strategies=("ulysses_sp", "stage_split"),
            sm_probe=_sm_probe,
            device_count_probe=_device_count_probe,
        )

        manifest = flashvsr_pipe.get("manifest") or qf_vsr_common.load_vsr_manifest(_FAMILY)
        vcfg = manifest["vsr_config"]
        lim = qf_vsr_common.vsr_limits()
        align = int(vcfg["align_multiple"])

        scale = int(flashvsr_pipe.get("upscale_factor") or vcfg["default_scale"])
        if scale not in tuple(int(s) for s in vcfg["supported_scales"]):
            raise ValueError(f"Invalid FlashVSR scale factor in pipe: {scale!r}")

        rgb, alpha = qf_vsr_common.validate_vsr_images(images, min_dim=lim.min_resolution, torch_mod=torch)
        n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]

        topk_val = qf_vsr_common.validate_finite_range(
            topk_ratio, "topk_ratio", 0.0, float(vcfg["max_topk_ratio"]), strict_lo=True
        )
        kv_val = qf_vsr_common.validate_finite_range(
            kv_ratio, "kv_ratio", float(vcfg["min_kv_ratio"]), float(vcfg["max_kv_ratio"])
        )
        min_lr = int(vcfg["min_local_range"])
        max_lr = int(vcfg["max_local_range"])
        if (
            isinstance(local_range, bool)
            or not isinstance(local_range, int)
            or not (min_lr <= local_range <= max_lr)
            or (local_range % 2) == 0
        ):
            raise ValueError(
                f"local_range must be an odd integer in [{min_lr}, {max_lr}], got {local_range!r}"
            )
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        sigma = qf_vsr_common.validate_finite_range(noise_scale, "noise_scale", 0.0, 2.0)
        blend = qf_vsr_common.validate_finite_range(fidelity_blend, "fidelity_blend", 0.0, 1.0)
        qf_vsr_common.color_mode_to_enum(color_correction)
        t_size, t_overlap = qf_vsr_common.validate_tile_params(tile_size, tile_overlap, align_multiple=align)

        out_h = in_h * scale
        out_w = in_w * scale
        if out_h > lim.max_resolution or out_w > lim.max_resolution:
            raise ValueError(f"Output dimensions {out_w}x{out_h} exceed maximum {lim.max_resolution}")

        # Pure tail-repeat frame padding for FlashVSR (zero leading head_pad avoids temporal lag vs TCDecoder).
        padded_count, effective_frames = qf_vsr_common.flashvsr_frame_plan(n_frames, manifest)
        tail_needed = max(0, effective_frames - n_frames)
        if tail_needed > 0:
            tail_pad = rgb[-1:].repeat(tail_needed, 1, 1, 1)
            work_rgb = torch.cat([rgb, tail_pad], dim=0)
        else:
            work_rgb = rgb[:effective_frames]

        in_align = max(1, align // scale)
        pad_in_h = qf_vsr_common.align_up(in_h, in_align) - in_h
        pad_in_w = qf_vsr_common.align_up(in_w, in_align) - in_w
        if pad_in_h > 0 or pad_in_w > 0:
            work_rgb = torch.nn.functional.pad(
                work_rgb.permute(0, 3, 1, 2),
                (0, pad_in_w, 0, pad_in_h),
                mode="replicate",
            ).permute(0, 2, 3, 1)
        work_out_h = (in_h + pad_in_h) * scale
        work_out_w = (in_w + pad_in_w) * scale

        if runner is None and lib is None:
            lib = qf_vsr_common.try_resolve_native_lib(lib, device_id=primary_dev_id)
        xfm_ctx = flashvsr_pipe.get("_xfm_ctx")
        vae_ctx = flashvsr_pipe.get("_vae_ctx")

        budget_mb = int(flashvsr_pipe.get("vram_budget_mb") or 0)
        budget_bytes = qf_vsr_common._resolve_effective_vram_budget_bytes(  # noqa: SLF001
            budget_mb,
            lib=lib,
            device_id=primary_dev_id,
            torch_mod=torch,
            input_device=rgb.device,
            default_bytes=lim.default_vram_budget_bytes,
        )
        bytes_per_px = int(vcfg["bytes_per_out_px"])

        def _run_tile(tile_in: Any, t_out_h: int, t_out_w: int, rect: dict[str, int]) -> Any:
            if runner is not None:
                res = runner(
                    family=_FAMILY,
                    pipe=flashvsr_pipe,
                    frames=tile_in,
                    out_h=t_out_h,
                    out_w=t_out_w,
                    rect=rect,
                    scale_factor=scale,
                    mode=flashvsr_pipe.get("mode", "tiny_long"),
                    lq_proj_mode=flashvsr_pipe.get("lq_proj_mode", "buffer"),
                    topk_ratio=topk_val,
                    kv_ratio=kv_val,
                    local_range=local_range,
                    sigma=sigma,
                    seed=seed,
                    padded_count=padded_count,
                    effective_frames=effective_frames,
                )
                if not isinstance(res, torch.Tensor) or tuple(res.shape) != (
                    int(tile_in.shape[0]),
                    t_out_h,
                    t_out_w,
                    3,
                ):
                    raise ValueError(
                        f"FlashVSR runner returned invalid tile shape {getattr(res, 'shape', None)}; "
                        f"expected {(int(tile_in.shape[0]), t_out_h, t_out_w, 3)}"
                    )
                return res
            if lib is not None and qf_vsr_common.has_vsr_capi(lib) and xfm_ctx is not None and vae_ctx is not None:
                vae_arch_meta = str((flashvsr_pipe.get("node_metadata") or {}).get("vae_arch") or vcfg["vae_arch"])
                return qf_vsr_common.execute_native_vsr_step(
                    lib,
                    xfm_ctx=xfm_ctx,
                    vae_ctx=vae_ctx,
                    tile_rgb=tile_in,
                    out_h=t_out_h,
                    out_w=t_out_w,
                    sigma=sigma,
                    seed=seed,
                    arch=_FAMILY,
                    vae_arch=vae_arch_meta,
                    reset_cache=True,
                    stream_chunk_index=0,
                    total_stream_chunks=1,
                    is_final_stream_chunk=True,
                    tile_index=int(rect["tile_index"]),
                    topk_ratio=topk_val,
                    kv_ratio=kv_val,
                    local_range=local_range,
                    upscale_factor=scale,
                    manifest=manifest,
                    torch_mod=torch,
                )
            raise RuntimeError(
                "QuantFunc native runtime library (>= 0.0.28) with loaded FlashVSR handles is required "
                "for inference"
            )

        up_work = qf_vsr_common.run_tiled_upscale(
            work_rgb,
            work_out_h,
            work_out_w,
            scale_factor=scale,
            align_multiple=align,
            tile_size=t_size,
            tile_overlap=t_overlap,
            vram_budget_bytes=budget_bytes,
            bytes_per_out_px=bytes_per_px,
            tile_fn=_run_tile,
            lib=lib,
            device_id=primary_dev_id,
            torch_mod=torch,
            pipe_bundle=flashvsr_pipe,
        )
        full_rgb = up_work[:n_frames, :out_h, :out_w, :]

        if qf_vsr_common.color_mode_to_enum(color_correction) == 0 or blend == 0.0:
            corrected_rgb = full_rgb
        else:
            ref_frames = qf_vsr_common.resize_reference_frames(rgb, out_h, out_w, torch_mod=torch)
            corrected_rgb = qf_vsr_common.apply_vsr_color_fix_streaming(
                full_rgb,
                ref_frames,
                mode=color_correction,
                luminance_weight=float(vcfg["default_luminance_weight"]),
                fidelity_blend=blend,
                wavelet_levels=int(vcfg["default_wavelet_levels"]),
                lib=lib,
                vae_ctx=vae_ctx,
                xfm_ctx=xfm_ctx,
                torch_mod=torch,
            )

        if alpha is not None:
            out_alpha = qf_vsr_common.resize_alpha_like(alpha, out_h, out_w, torch_mod=torch)
            out_images = torch.cat([corrected_rgb, out_alpha], dim=-1)
        else:
            out_images = corrected_rgb

        out_audio = qf_vsr_common.passthrough_vsr_audio(
            audio,
            expected_frames=n_frames,
            actual_frames=int(out_images.shape[0]),
        )
        return (out_images, out_audio)


NODE_CLASS_MAPPINGS = {
    "QuantFuncFlashVSRLoader": QuantFuncFlashVSRLoader,
    "QuantFuncFlashVSRUpscale": QuantFuncFlashVSRUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QuantFuncFlashVSRLoader": "QuantFunc FlashVSR Loader",
    "QuantFuncFlashVSRUpscale": "QuantFunc FlashVSR Upscale",
}
