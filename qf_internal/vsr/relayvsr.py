"""QuantFunc RelayVSR (x2 / x4 Sparse-Keyframe) ComfyUI Loader and Upscale nodes."""

from __future__ import annotations

from .. import _facade as _qf_fac_vsr

from collections.abc import Callable, Mapping
import os
from typing import Any

from . import _common_facade as qf_vsr_common

_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)

_FAMILY = "relayvsr"
_FORBIDDEN_HEADER_HINTS: tuple[str, ...] = ("vid_in.proj", "tcdecoder")
_FORBIDDEN_NAME_TOKENS: tuple[str, ...] = ("seedvr2", "flashvsr", "flash_vsr", "tcdecoder")


class QuantFuncRelayVSRLoader:
    """Load RelayVSR 5B x2/x4 DiT and RelayFlash conditional VAE artifacts."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Load a QuantFunc RelayVSR sparse-keyframe 5B video super-resolution transformer and "
        "RelayFlash conditional decoder for 2x or 4x upscaling."
    )
    RETURN_TYPES = ("QF_RELAYVSR_PIPE",)
    RETURN_NAMES = ("relayvsr_pipe",)
    OUTPUT_TOOLTIPS = ("Loaded RelayVSR pipeline bundle ready for QuantFuncRelayVSRUpscale.",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        vcfg = qf_vsr_common.load_vsr_manifest(_FAMILY)["vsr_config"]
        lim = qf_vsr_common.vsr_limits()
        dit_choices = qf_vsr_common.list_model_choices(
            ("diffusion_models", "upscale_models"),
            extensions=(".safetensors", ".ckpt", ".pth"),
        )
        vae_choices = qf_vsr_common.list_model_choices(
            ("vae", "upscale_models"),
            extensions=(".safetensors", ".ckpt", ".pth"),
        )
        scales = [str(int(s)) for s in vcfg["supported_scales"]]
        return {
            "required": {
                "dit_name": (
                    dit_choices,
                    {"tooltip": "RelayVSR x2 or x4 DiT checkpoint (.safetensors / .ckpt / .pth)."},
                ),
                "vae_name": (
                    vae_choices,
                    {"tooltip": "RelayFlash conditional VAE checkpoint (.safetensors / .ckpt / .pth)."},
                ),
                "upscale_factor": (
                    scales,
                    {"default": str(int(vcfg["default_scale"])), "tooltip": "Checkpoint upscale factor (2 or 4; must match selected DiT)."},
                ),
                "attention_backend": (
                    list(qf_vsr_common.VALID_ATTENTION_BACKENDS),
                    {"default": "auto", "tooltip": "Attention backend for spatial and sparse-keyframe blocks."},
                ),
                "offload_mode": (
                    list(qf_vsr_common.VALID_OFFLOAD_MODES),
                    {"default": "auto", "tooltip": "Memory offloading strategy across DiT and RelayFlash stages."},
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
        vae_name: str,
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
        supported = tuple(int(s) for s in vcfg["supported_scales"])
        scale = qf_vsr_common.parse_upscale_factor(upscale_factor, supported, family_label="RelayVSR")

        lower_dit = os.path.basename(dit_name).lower()
        for tok in _FORBIDDEN_NAME_TOKENS:
            if tok in lower_dit:
                raise ValueError(
                    f"Checkpoint {dit_name!r} does not appear to belong to RelayVSR (found {tok!r})"
                )
        if ("x2" in lower_dit and scale == 4) or ("x4" in lower_dit and scale == 2):
            raise ValueError(
                f"RelayVSR upscale_factor={scale}x mismatches selected checkpoint {dit_name!r}"
            )

        dit_raw, dit_roots = qf_vsr_common.resolve_model_file(
            dit_name,
            ("diffusion_models", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        vae_raw, vae_roots = qf_vsr_common.resolve_model_file(
            vae_name,
            ("vae", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        assert dit_raw is not None and vae_raw is not None

        dit_path = qf_vsr_common.ensure_safetensors_artifact(
            dit_raw,
            allowed_roots=dit_roots,
            cache_dir=_cache_dir,
            folder_paths_mod=_folder_paths,
        )
        vae_path = qf_vsr_common.ensure_safetensors_artifact(
            vae_raw,
            allowed_roots=vae_roots,
            cache_dir=_cache_dir,
            folder_paths_mod=_folder_paths,
        )

        expected_conv1_in = int(vcfg["conv1_in_by_scale"][str(scale)])
        qf_vsr_common.validate_family_checkpoint_header(
            dit_path,
            manifest,
            forbidden_prefixes=_FORBIDDEN_HEADER_HINTS,
            expected_shapes={"lq_proj_in.conv1.weight": (None, expected_conv1_in)},
        )

        qfmp = qf_vsr_common.get_qfmp_module()
        api_key = qfmp.LOADER_API_KEY.get()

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
            vae_path=vae_path,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_par,
            api_key=api_key,
            extra={
                "upscale_factor": scale,
                "vae_arch": str(vcfg["vae_arch"]),
                "keyframe_stride": int(vcfg["keyframe_stride"]),
            },
            lib=_lib,
            runner=_runner,
            sm_probe=eff_sm_probe,
            device_count_probe=eff_count_probe,
        )
        bundle["upscale_factor"] = scale
        return (bundle,)


class QuantFuncRelayVSRUpscale:
    """Upscale video frames using RelayVSR sparse keyframes, RelayFlash decode, and color_fix."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Upscale video clips with QuantFunc RelayVSR (2x / 4x sparse-keyframe diffusion), "
        "supporting spatial tiling, detail control, full-frame color matching, and audio passthrough."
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
        tile_align = int(vcfg["tile_align_multiple"])
        return {
            "required": {
                "relayvsr_pipe": (
                    "QF_RELAYVSR_PIPE",
                    {"tooltip": "RelayVSR pipeline bundle from QuantFuncRelayVSRLoader."},
                ),
                "images": (
                    "IMAGE",
                    {"tooltip": "Input frames [F, H, W, 3] or RGBA images [F, H, W, 4] in [0, 1]."},
                ),
                "detail": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_detail"]),
                        "min": 0.0,
                        "max": float(vcfg["max_detail"]),
                        "step": 0.05,
                        "tooltip": "RelayFlash fine detail sharpness factor in [0.0, 2.0].",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": (1 << 31) - 1,
                        "tooltip": "Deterministic RNG seed for sampling.",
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
                    ["none", "lab", "wavelet", "oklab", "adain"],
                    {
                        "default": str(vcfg["default_color_mode"]),
                        "tooltip": "Optional full-frame color matching applied after all tiles blend.",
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
                        "step": tile_align,
                        "tooltip": "Spatial tile size in output pixels (0 = automatic from VRAM budget).",
                    },
                ),
                "tile_overlap": (
                    "INT",
                    {
                        "default": int(vcfg["default_overlap"]),
                        "min": 0,
                        "max": lim.max_resolution // 4,
                        "step": tile_align,
                        "tooltip": "Overlap in output pixels between adjacent tiles.",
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
        relayvsr_pipe: Mapping[str, Any],
        images: Any,
        detail: float = 1.0,
        seed: int = 42,
        noise_scale: float = 1.0,
        color_correction: str = "none",
        fidelity_blend: float = 1.0,
        tile_size: int = 0,
        tile_overlap: int = 64,
        audio: Any = None,
        parallel_config: Mapping[str, Any] | None = None,
        *,
        _lib: Any = None,
        _runner: Callable[..., Any] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _device_count_probe: Callable[[], int | None] | None = None,
    ) -> tuple[Any, Any]:
        import torch  # noqa: PLC0415

        if not isinstance(relayvsr_pipe, Mapping) or relayvsr_pipe.get("family") != _FAMILY:
            actual_family = relayvsr_pipe.get("family") if isinstance(relayvsr_pipe, Mapping) else type(relayvsr_pipe).__name__
            raise ValueError(
                f"QuantFuncRelayVSRUpscale requires a RelayVSR pipe from QuantFuncRelayVSRLoader, got {actual_family!r}"
            )

        runner = _runner if _runner is not None else relayvsr_pipe.get("_runner")
        lib = _lib if _lib is not None else relayvsr_pipe.get("_lib")
        primary_dev_id, _active_parallel = qf_vsr_common.reconcile_execution_parallel_config(
            relayvsr_pipe,
            parallel_config,
            loader_hint="QuantFuncRelayVSRLoader",
            lib=lib,
            runner=runner,
            lib_resolver=lambda: qf_vsr_common.try_resolve_native_lib(
                None, device_id=relayvsr_pipe.get("primary_device_id")
            ),
            forbidden_strategies=("ulysses_sp", "stage_split"),
            sm_probe=_sm_probe,
            device_count_probe=_device_count_probe,
        )

        manifest = relayvsr_pipe.get("manifest") or qf_vsr_common.load_vsr_manifest(_FAMILY)
        vcfg = manifest["vsr_config"]
        lim = qf_vsr_common.vsr_limits()

        scale = int(relayvsr_pipe.get("upscale_factor") or vcfg["default_scale"])
        if scale not in tuple(int(s) for s in vcfg["supported_scales"]):
            raise ValueError(f"Invalid RelayVSR scale factor in pipe: {scale!r}")

        align_in = int(vcfg["align_multiple_by_scale"][str(scale)])
        tile_align = int(vcfg["tile_align_multiple"])

        rgb, alpha = qf_vsr_common.validate_vsr_images(images, min_dim=lim.min_resolution, torch_mod=torch)
        n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]

        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        detail_val = qf_vsr_common.validate_finite_range(detail, "detail", 0.0, float(vcfg["max_detail"]))
        sigma = qf_vsr_common.validate_finite_range(noise_scale, "noise_scale", 0.0, 2.0)
        blend = qf_vsr_common.validate_finite_range(fidelity_blend, "fidelity_blend", 0.0, 1.0)
        qf_vsr_common.color_mode_to_enum(color_correction)
        t_size, t_overlap = qf_vsr_common.validate_tile_params(tile_size, tile_overlap, align_multiple=tile_align)

        out_h = in_h * scale
        out_w = in_w * scale
        if out_h > lim.max_resolution or out_w > lim.max_resolution:
            raise ValueError(f"Output dimensions {out_w}x{out_h} exceed maximum {lim.max_resolution}")

        pad_h = qf_vsr_common.align_up(in_h, align_in) - in_h
        pad_w = qf_vsr_common.align_up(in_w, align_in) - in_w
        if pad_h > 0 or pad_w > 0:
            work_rgb = torch.nn.functional.pad(
                rgb.permute(0, 3, 1, 2),
                (0, pad_w, 0, pad_h),
                mode="replicate",
            ).permute(0, 2, 3, 1)
        else:
            work_rgb = rgb
        work_out_h = (in_h + pad_h) * scale
        work_out_w = (in_w + pad_w) * scale

        keyframes = qf_vsr_common.relayvsr_keyframes(n_frames, manifest)

        if runner is None and lib is None:
            lib = qf_vsr_common.try_resolve_native_lib(lib, device_id=primary_dev_id)
        xfm_ctx = relayvsr_pipe.get("_xfm_ctx")
        vae_ctx = relayvsr_pipe.get("_vae_ctx")

        budget_mb = int(relayvsr_pipe.get("vram_budget_mb") or 0)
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
                    pipe=relayvsr_pipe,
                    frames=tile_in,
                    out_h=t_out_h,
                    out_w=t_out_w,
                    rect=rect,
                    scale_factor=scale,
                    detail=detail_val,
                    keyframes=keyframes,
                    sigma=sigma,
                    seed=seed,
                )
                if not isinstance(res, torch.Tensor) or tuple(res.shape) != (
                    int(tile_in.shape[0]),
                    t_out_h,
                    t_out_w,
                    3,
                ):
                    raise ValueError(
                        f"RelayVSR runner returned invalid tile shape {getattr(res, 'shape', None)}; "
                        f"expected {(int(tile_in.shape[0]), t_out_h, t_out_w, 3)}"
                    )
                return res
            if lib is not None and qf_vsr_common.has_vsr_capi(lib) and xfm_ctx is not None and vae_ctx is not None:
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
                    vae_arch=str(vcfg["vae_arch"]),
                    reset_cache=True,
                    tile_index=int(rect["tile_index"]),
                    upscale_factor=scale,
                    detail=detail_val,
                    manifest=manifest,
                    torch_mod=torch,
                )
            raise RuntimeError(
                "QuantFunc native runtime library (>= 0.0.28) with loaded RelayVSR handles is required "
                "for inference"
            )

        native_ready = (
            runner is None
            and lib is not None
            and qf_vsr_common.has_vsr_capi(lib)
            and xfm_ctx is not None
            and vae_ctx is not None
        )

        def _run_tile_dit(tile_in: Any, t_out_h: int, t_out_w: int, rect: dict[str, int]) -> Any:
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
                vae_arch=str(vcfg["vae_arch"]),
                reset_cache=True,
                tile_index=int(rect["tile_index"]),
                upscale_factor=scale,
                detail=detail_val,
                manifest=manifest,
                torch_mod=torch,
                phase="dit",
            )

        def _run_tile_vae(phase_state: Any, t_out_h: int, t_out_w: int, rect: dict[str, int]) -> Any:
            return qf_vsr_common.execute_native_vsr_step(
                lib,
                xfm_ctx=xfm_ctx,
                vae_ctx=vae_ctx,
                tile_rgb=None,
                out_h=t_out_h,
                out_w=t_out_w,
                sigma=sigma,
                seed=seed,
                arch=_FAMILY,
                vae_arch=str(vcfg["vae_arch"]),
                reset_cache=True,
                tile_index=int(rect["tile_index"]),
                upscale_factor=scale,
                detail=detail_val,
                manifest=manifest,
                torch_mod=torch,
                phase="vae",
                phase_state=phase_state,
            )

        def _between_phases() -> None:
            qf_vsr_common._release_xfm_workspace_best_effort(lib, xfm_ctx)  # noqa: SLF001
            qf_vsr_common._cuda_empty_cache_best_effort(  # noqa: SLF001
                torch,
                qf_vsr_common._make_cuda_device(torch, primary_dev_id),  # noqa: SLF001
            )

        up_work = qf_vsr_common.run_tiled_upscale(
            work_rgb,
            work_out_h,
            work_out_w,
            scale_factor=scale,
            align_multiple=tile_align,
            tile_size=t_size,
            tile_overlap=t_overlap,
            vram_budget_bytes=budget_bytes,
            bytes_per_out_px=bytes_per_px,
            tile_fn=_run_tile,
            lib=lib,
            device_id=primary_dev_id,
            torch_mod=torch,
            pipe_bundle=relayvsr_pipe,
            two_phase_low_vram=native_ready,
            phase_dit_fn=_run_tile_dit if native_ready else None,
            phase_vae_fn=_run_tile_vae if native_ready else None,
            between_phases_fn=_between_phases if native_ready else None,
        )
        full_rgb = up_work[:, :out_h, :out_w, :]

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
    "QuantFuncRelayVSRLoader": QuantFuncRelayVSRLoader,
    "QuantFuncRelayVSRUpscale": QuantFuncRelayVSRUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QuantFuncRelayVSRLoader": "QuantFunc RelayVSR Loader",
    "QuantFuncRelayVSRUpscale": "QuantFunc RelayVSR Upscale",
}
