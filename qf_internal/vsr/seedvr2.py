"""QuantFunc SeedVR2 (3B / 7B) ComfyUI Loader and Upscale nodes."""

from __future__ import annotations

from .. import _facade as _qf_fac_vsr

from collections.abc import Callable, Mapping, Sequence
import io
import math
import os
import stat
from typing import Any

from . import _common_facade as qf_vsr_common

_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)

_FAMILY = "seedvr2"
_VALID_VARIANTS: tuple[str, ...] = ("auto", "3b", "7b")
_FORBIDDEN_HEADER_HINTS: tuple[str, ...] = ("lq_proj_in", "tcdecoder", "wan.vae")
_FORBIDDEN_NAME_TOKENS: tuple[str, ...] = ("relayvsr", "relay_vsr", "flashvsr", "flash_vsr", "tcdecoder")


def _infer_seedvr2_variant(dit_name: str, variant: str) -> str:
    if not isinstance(variant, str) or variant not in _VALID_VARIANTS:
        raise ValueError(f"SeedVR2 variant must be one of {_VALID_VARIANTS}, got {variant!r}")
    lower = os.path.basename(dit_name).lower()
    if variant == "auto":
        if "7b" in lower:
            return "7b"
        if "3b" in lower:
            return "3b"
        return "auto"
    if ("7b" in lower and variant == "3b") or ("3b" in lower and variant == "7b"):
        raise ValueError(
            f"SeedVR2 variant={variant!r} conflicts with selected checkpoint filename {dit_name!r}"
        )
    return variant


def _candidate_seedvr2_pos_emb_paths(
    dit_path: str,
    *,
    extra_dirs: Sequence[str] | None = None,
) -> list[str]:
    cands: list[str] = []
    env_p = os.environ.get("QF_SEEDVR2_POS_EMB_PATH", "").strip()
    if env_p:
        cands.append(env_p)
    base_dirs: list[str] = []
    if dit_path:
        try:
            dit_real_dir = os.path.dirname(os.path.realpath(dit_path))
        except OSError:
            dit_real_dir = os.path.dirname(os.path.abspath(dit_path))
        dit_abs_dir = os.path.dirname(os.path.abspath(dit_path))
        for d in (dit_real_dir, dit_abs_dir):
            base_dirs.append(d)
            base_dirs.append(os.path.join(d, "text_embeddings"))
    for root in (extra_dirs or ()):
        if root:
            base_dirs.append(str(root))
            base_dirs.append(os.path.join(str(root), "text_embeddings"))
    for base_dir in base_dirs:
        cands.append(os.path.join(base_dir, "pos_emb.safetensors"))
        cands.append(os.path.join(base_dir, "pos_emb.pt"))
    plugin_parent = os.path.dirname(_qf_fac_vsr.PLUGIN_ROOT)
    sib_dir = os.path.join(plugin_parent, "ComfyUI-SeedVR2_VideoUpscaler", "src", "models", "text_embeddings")
    cands.append(os.path.join(sib_dir, "pos_emb.safetensors"))
    cands.append(os.path.join(sib_dir, "pos_emb.pt"))
    seen: set[str] = set()
    unique: list[str] = []
    for p in cands:
        try:
            key = os.path.normcase(os.path.realpath(p))
        except OSError:
            key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _extract_pos_emb_tensor(loaded: Any, torch_mod: Any) -> Any | None:
    if torch_mod.is_tensor(loaded):
        return loaded
    if isinstance(loaded, Mapping):
        for key in ("pos_emb", "context_emb", "context", "emb"):
            val = loaded.get(key)
            if torch_mod.is_tensor(val):
                return val
        if len(loaded) == 1:
            only_val = next(iter(loaded.values()))
            if torch_mod.is_tensor(only_val):
                return only_val
    return None


def _load_pos_emb_from_path_bounded(
    path: str,
    *,
    expected_dim: int,
    max_bytes: int,
    follow_symlink: bool,
    allowed_real_roots: Sequence[str] | None,
    strict_errors: bool,
) -> Any | None:
    """Single-fd, FIFO-safe, TOCTOU-free, pickle-safe bounded loader for SeedVR2 pos_emb."""
    def _fail(msg: str) -> Any | None:
        if strict_errors:
            raise ValueError(msg)
        return None

    if not path or "\x00" in path:
        return _fail(f"QuantFuncSeedVR2Loader: invalid pos_emb path {path!r}")

    open_path = path
    if not follow_symlink:
        canon_roots: list[str] = []
        for root in (allowed_real_roots or ()):
            if not root:
                continue
            try:
                canon_roots.append(os.path.realpath(root))
            except OSError:
                continue
        if canon_roots:
            try:
                real_target = os.path.realpath(path)
            except OSError as exc:
                return _fail(
                    f"QuantFuncSeedVR2Loader: could not resolve pos_emb {path!r}: {exc}"
                )
            contained = False
            for root in canon_roots:
                try:
                    if os.path.commonpath([real_target, root]) == root:
                        contained = True
                        break
                except ValueError:
                    continue
            if not contained:
                return _fail(
                    f"QuantFuncSeedVR2Loader: pos_emb {path!r} points outside allowed directories"
                )
            open_path = real_target
        elif os.path.islink(path):
            return _fail(
                f"QuantFuncSeedVR2Loader: symlink pos_emb {path!r} rejected without allowed roots"
            )

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
        | (0 if follow_symlink else getattr(os, "O_NOFOLLOW", 0))
    )
    try:
        fd = os.open(open_path, flags)
    except OSError as exc:
        return _fail(f"QuantFuncSeedVR2Loader: unable to open pos_emb {path!r}: {exc}")

    chunks: list[bytes] = []
    total = 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return _fail(f"QuantFuncSeedVR2Loader: pos_emb {path!r} is not a regular file")
        if st.st_size <= 0 or st.st_size > max_bytes:
            return _fail(
                f"QuantFuncSeedVR2Loader: pos_emb {path!r} size {st.st_size} outside (0, {max_bytes}] bytes"
            )
        limit = max_bytes + 1
        read_chunk = 65536
        while total < limit:
            chunk = os.read(fd, min(read_chunk, limit - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError as exc:
        return _fail(f"QuantFuncSeedVR2Loader: failed reading pos_emb {path!r}: {exc}")
    finally:
        os.close(fd)

    if total <= 0 or total > max_bytes:
        return _fail(
            f"QuantFuncSeedVR2Loader: pos_emb {path!r} byte count {total} outside (0, {max_bytes}]"
        )
    raw = b"".join(chunks)

    try:
        import torch  # noqa: PLC0415

        open_lower = open_path.lower()
        path_lower = path.lower()
        is_safetensors = open_lower.endswith(".safetensors") or path_lower.endswith(".safetensors")
        if (
            not is_safetensors
            and not open_lower.endswith((".pt", ".pth", ".bin", ".ckpt"))
            and not path_lower.endswith((".pt", ".pth", ".bin", ".ckpt"))
            and len(raw) >= 10
        ):
            hdr_len = int.from_bytes(raw[:8], "little")
            is_safetensors = (
                2 <= hdr_len <= len(raw) - 8
                and raw[8 : 8 + min(hdr_len, 64)].lstrip().startswith(b"{")
            )
        if is_safetensors:
            from safetensors.torch import load as st_load_bytes  # noqa: PLC0415

            loaded = st_load_bytes(raw)
        else:
            from .ckpt_convert import load_torch_weights_only_compat  # noqa: PLC0415

            loaded = load_torch_weights_only_compat(
                io.BytesIO(raw),
                torch,
                max_unpacked_bytes=len(raw),
            )
    except Exception as exc:  # noqa: BLE001
        return _fail(f"QuantFuncSeedVR2Loader: failed to decode pos_emb {path!r}: {exc}")

    tensor = _extract_pos_emb_tensor(loaded, torch)
    if tensor is None or not torch.is_tensor(tensor) or not tensor.is_floating_point():
        return _fail(
            f"QuantFuncSeedVR2Loader: pos_emb {path!r} must contain a floating-point tensor"
        )
    tensor = tensor.detach().cpu()
    if tensor.ndim == 2:
        ok_shape = int(tensor.shape[0]) > 0 and int(tensor.shape[1]) == int(expected_dim)
    elif tensor.ndim == 3:
        ok_shape = (
            int(tensor.shape[0]) == 1
            and int(tensor.shape[1]) > 0
            and int(tensor.shape[2]) == int(expected_dim)
        )
    else:
        ok_shape = False
    if not ok_shape:
        return _fail(
            f"QuantFuncSeedVR2Loader: pos_emb {path!r} shape {tuple(tensor.shape)} "
            f"must be [L, {expected_dim}] or [1, L, {expected_dim}] with L > 0"
        )
    if not bool(torch.isfinite(tensor).all().item()):
        return _fail(f"QuantFuncSeedVR2Loader: pos_emb {path!r} contains non-finite values")
    return tensor.contiguous()


def _discover_seedvr2_pos_emb(
    dit_path: str,
    *,
    expected_dim: int,
    extra_dirs: Sequence[str] | None = None,
) -> Any | None:
    """Safely discover SeedVR2 pos_emb tensor; explicit env path fails closed with ValueError."""
    lim = qf_vsr_common.vsr_limits()
    max_bytes = int(lim.max_pos_emb_bytes)
    env_p = os.environ.get("QF_SEEDVR2_POS_EMB_PATH", "").strip()
    if env_p:
        return _load_pos_emb_from_path_bounded(
            env_p,
            expected_dim=expected_dim,
            max_bytes=max_bytes,
            follow_symlink=True,
            allowed_real_roots=None,
            strict_errors=True,
        )

    allowed_roots: list[str] = []
    if dit_path:
        for base in (os.path.dirname(os.path.abspath(dit_path)), dit_path):
            try:
                rp = os.path.realpath(base)
                allowed_roots.append(rp if os.path.isdir(rp) else os.path.dirname(rp))
            except OSError:
                continue
    for root in (extra_dirs or ()):
        if root:
            try:
                allowed_roots.append(os.path.realpath(str(root)))
            except OSError:
                continue
    plugin_parent = os.path.dirname(_qf_fac_vsr.PLUGIN_ROOT)
    sib_dir = os.path.join(plugin_parent, "ComfyUI-SeedVR2_VideoUpscaler", "src", "models", "text_embeddings")
    try:
        allowed_roots.append(os.path.realpath(sib_dir))
    except OSError:
        pass

    for cand in _candidate_seedvr2_pos_emb_paths(dit_path, extra_dirs=extra_dirs):
        tensor = _load_pos_emb_from_path_bounded(
            cand,
            expected_dim=expected_dim,
            max_bytes=max_bytes,
            follow_symlink=False,
            allowed_real_roots=allowed_roots,
            strict_errors=False,
        )
        if tensor is not None:
            return tensor
    return None


class QuantFuncSeedVR2Loader:
    """Load SeedVR2 DiT and causal 3D VAE artifacts with auth context and multi-GPU routing."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Load a QuantFunc SeedVR2 (3B / 7B) video and image upscaler transformer paired "
        "with its causal 3D VAE."
    )
    RETURN_TYPES = ("QF_SEEDVR2_PIPE",)
    RETURN_NAMES = ("seedvr2_pipe",)
    OUTPUT_TOOLTIPS = ("Loaded SeedVR2 pipeline bundle ready for QuantFuncSeedVR2Upscale.",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        manifest = qf_vsr_common.load_vsr_manifest(_FAMILY)
        lim = qf_vsr_common.vsr_limits()
        dit_choices = qf_vsr_common.list_model_choices(
            ("diffusion_models", "upscale_models"),
            extensions=(".safetensors",),
        )
        vae_choices = qf_vsr_common.list_model_choices(
            ("vae", "upscale_models"),
            extensions=(".safetensors",),
        )
        return {
            "required": {
                "dit_name": (
                    dit_choices,
                    {"tooltip": "SeedVR2 3B or 7B DiT checkpoint (.safetensors)."},
                ),
                "vae_name": (
                    vae_choices,
                    {"tooltip": "SeedVR2 causal 3D VAE checkpoint (.safetensors)."},
                ),
                "variant": (
                    list(_VALID_VARIANTS),
                    {"default": "auto", "tooltip": "Model capacity variant ('auto' detects from filename)."},
                ),
                "attention_backend": (
                    list(qf_vsr_common.VALID_ATTENTION_BACKENDS),
                    {"default": "auto", "tooltip": "Attention backend for spatial and temporal blocks."},
                ),
                "offload_mode": (
                    list(qf_vsr_common.VALID_OFFLOAD_MODES),
                    {"default": "auto", "tooltip": "Memory offloading strategy across DiT and VAE stages."},
                ),
                "vram_budget_mb": (
                    "INT",
                    {
                        "default": int(manifest["vsr_config"]["default_vram_budget_mb"]),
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
        variant: str = "auto",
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
        resolved_variant = _infer_seedvr2_variant(dit_name, variant)

        lower_dit = os.path.basename(dit_name).lower()
        for tok in _FORBIDDEN_NAME_TOKENS:
            if tok in lower_dit:
                raise ValueError(
                    f"Checkpoint {dit_name!r} does not appear to belong to SeedVR2 (found {tok!r})"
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
        qf_vsr_common.validate_family_checkpoint_header(
            dit_path,
            manifest,
            forbidden_prefixes=_FORBIDDEN_HEADER_HINTS,
        )

        ctx_emb = _discover_seedvr2_pos_emb(
            dit_path,
            expected_dim=int(manifest["vsr_config"].get("txt_in_dim", 5120)),
            extra_dirs=dit_roots,
        )
        if _runner is None and ctx_emb is None:
            dit_keys, _ = qf_vsr_common.sniff_safetensors_header(dit_path)
            if dit_keys and not any(
                k == "positive_conditioning" or k.endswith(".positive_conditioning")
                for k in dit_keys
            ):
                raise ValueError(
                    "QuantFuncSeedVR2Loader: selected DiT checkpoint does not embed "
                    "'positive_conditioning', and no external pos_emb file was found. "
                    "Place 'pos_emb.safetensors' or 'pos_emb.pt' next to the checkpoint "
                    "(or in text_embeddings/), or set QF_SEEDVR2_POS_EMB_PATH."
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
                "variant": resolved_variant,
                "vae_arch": str(manifest["vsr_config"]["vae_arch"]),
            },
            lib=_lib,
            runner=_runner,
            sm_probe=eff_sm_probe,
            device_count_probe=eff_count_probe,
        )
        bundle["variant"] = resolved_variant
        bundle["context_emb"] = ctx_emb
        bundle["_context_emb_resolved"] = True
        return (bundle,)


class QuantFuncSeedVR2Upscale:
    """Upscale video clips or RGBA images using SeedVR2 with color_fix and audio passthrough."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Upscale video frames or RGBA images with QuantFunc SeedVR2, supporting spatial tiling, "
        "full-frame color matching, and lossless audio passthrough."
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
                "seedvr2_pipe": (
                    "QF_SEEDVR2_PIPE",
                    {"tooltip": "SeedVR2 pipeline bundle from QuantFuncSeedVR2Loader."},
                ),
                "images": (
                    "IMAGE",
                    {"tooltip": "Input frames [F, H, W, 3] or RGBA images [F, H, W, 4] in [0, 1]."},
                ),
                "target_resolution": (
                    "INT",
                    {
                        "default": 2160,
                        "min": int(vcfg["min_resolution"]),
                        "max": lim.max_resolution,
                        "step": align,
                        "tooltip": "Target shorter-edge resolution in pixels (snapped upward to 16px alignment).",
                    },
                ),
                "batch_size": (
                    "INT",
                    {
                        "default": int(vcfg["min_video_frames"]),
                        "min": 1,
                        "max": lim.max_frames,
                        "step": int(vcfg["frame_stride"]),
                        "tooltip": "Temporal batch window (SeedVR2 uses 4n+1 batches; F=1 runs image mode).",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": (1 << 31) - 1,
                        "tooltip": "Deterministic RNG seed for noise initialization.",
                    },
                ),
                "noise_scale": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_sigma"]),
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Input perturbation scale (0.0 disables extra input noise).",
                    },
                ),
                "color_correction": (
                    ["lab", "wavelet", "oklab", "adain", "none"],
                    {
                        "default": str(vcfg["default_color_mode"]),
                        "tooltip": "Full-frame color matching applied after all spatial tiles blend.",
                    },
                ),
                "fidelity_blend": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_fidelity_blend"]),
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Color correction blend weight (0.0 disables correction).",
                    },
                ),
                "tile_size": (
                    "INT",
                    {
                        "default": int(vcfg["default_tile_h"]),
                        "min": 0,
                        "max": lim.max_resolution,
                        "step": align,
                        "tooltip": "Spatial tile size in output pixels (0 = automatic from VRAM budget).",
                    },
                ),
                "tile_overlap": (
                    "INT",
                    {
                        "default": int(vcfg["default_overlap"]),
                        "min": 0,
                        "max": lim.max_resolution // 4,
                        "step": align,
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
        seedvr2_pipe: Mapping[str, Any],
        images: Any,
        target_resolution: int = 2160,
        batch_size: int = 5,
        seed: int = 42,
        noise_scale: float = 1.0,
        color_correction: str = "lab",
        fidelity_blend: float = 0.85,
        tile_size: int = 960,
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

        if not isinstance(seedvr2_pipe, Mapping) or seedvr2_pipe.get("family") != _FAMILY:
            actual_family = seedvr2_pipe.get("family") if isinstance(seedvr2_pipe, Mapping) else type(seedvr2_pipe).__name__
            raise ValueError(
                f"QuantFuncSeedVR2Upscale requires a SeedVR2 pipe from QuantFuncSeedVR2Loader, got {actual_family!r}"
            )

        runner = _runner if _runner is not None else seedvr2_pipe.get("_runner")
        lib = _lib if _lib is not None else seedvr2_pipe.get("_lib")
        primary_dev_id, _active_parallel = qf_vsr_common.reconcile_execution_parallel_config(
            seedvr2_pipe,
            parallel_config,
            loader_hint="QuantFuncSeedVR2Loader",
            lib=lib,
            runner=runner,
            lib_resolver=lambda: qf_vsr_common.try_resolve_native_lib(
                None, device_id=seedvr2_pipe.get("primary_device_id")
            ),
            forbidden_strategies=("ulysses_sp", "stage_split"),
            sm_probe=_sm_probe,
            device_count_probe=_device_count_probe,
        )

        manifest = seedvr2_pipe.get("manifest") or qf_vsr_common.load_vsr_manifest(_FAMILY)
        vcfg = manifest["vsr_config"]
        lim = qf_vsr_common.vsr_limits()
        align = int(vcfg["align_multiple"])

        rgb, alpha = qf_vsr_common.validate_vsr_images(images, min_dim=lim.min_resolution, torch_mod=torch)
        n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]

        if isinstance(target_resolution, bool) or not isinstance(target_resolution, int):
            raise ValueError(f"target_resolution must be an int, got {target_resolution!r}")
        min_res = int(vcfg["min_resolution"])
        if target_resolution < min_res or target_resolution > lim.max_resolution:
            raise ValueError(
                f"target_resolution={target_resolution} out of bounds [{min_res}, {lim.max_resolution}]"
            )
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1 or batch_size > lim.max_frames:
            raise ValueError(f"batch_size must be an int in [1, {lim.max_frames}], got {batch_size!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

        sigma = qf_vsr_common.validate_finite_range(noise_scale, "noise_scale", 0.0, 2.0)
        blend = qf_vsr_common.validate_finite_range(fidelity_blend, "fidelity_blend", 0.0, 1.0)
        qf_vsr_common.color_mode_to_enum(color_correction)
        t_size, t_overlap = qf_vsr_common.validate_tile_params(tile_size, tile_overlap, align_multiple=align)

        short_side = min(in_h, in_w)
        ratio = float(target_resolution) / float(short_side)
        out_h = qf_vsr_common.align_up(max(align, math.ceil(in_h * ratio)), align)
        out_w = qf_vsr_common.align_up(max(align, math.ceil(in_w * ratio)), align)
        if out_h > lim.max_resolution or out_w > lim.max_resolution:
            raise ValueError(
                f"Target output dimensions {out_w}x{out_h} exceed maximum {lim.max_resolution}"
            )

        if runner is None and lib is None:
            lib = qf_vsr_common.try_resolve_native_lib(lib, device_id=primary_dev_id)
        xfm_ctx = seedvr2_pipe.get("_xfm_ctx")
        vae_ctx = seedvr2_pipe.get("_vae_ctx")

        budget_mb = int(seedvr2_pipe.get("vram_budget_mb") or 0)
        budget_bytes = qf_vsr_common._resolve_effective_vram_budget_bytes(  # noqa: SLF001
            budget_mb,
            lib=lib,
            device_id=primary_dev_id,
            torch_mod=torch,
            input_device=rgb.device,
            default_bytes=lim.default_vram_budget_bytes,
        )
        low_vram_mode = qf_vsr_common._is_low_vram_budget(budget_bytes)  # noqa: SLF001
        bytes_per_px = int(vcfg["bytes_per_out_px"])
        ctx_emb = seedvr2_pipe.get("context_emb")
        if ctx_emb is None and not seedvr2_pipe.get("_context_emb_resolved", False):
            dit_hint = str(seedvr2_pipe.get("dit_path") or "")
            if os.environ.get("QF_SEEDVR2_POS_EMB_PATH", "").strip() or dit_hint:
                ctx_emb = _discover_seedvr2_pos_emb(dit_hint, expected_dim=int(vcfg.get("txt_in_dim", 5120)))

        chunk_outputs: list[Any] = []
        step_size = 1 if n_frames == 1 else max(1, batch_size)
        init_max_w = min(out_w, t_size) if t_size > 0 else 0
        init_max_h = min(out_h, t_size) if t_size > 0 else 0
        with qf_vsr_common.vsr_session_scope(
            max_tile_w=init_max_w,
            max_tile_h=init_max_h,
            low_vram_mode=low_vram_mode,
        ):
            for batch_idx, start in enumerate(range(0, n_frames, step_size)):
                chunk_seed = (int(seed) + batch_idx) & ((1 << 63) - 1)
                chunk = rgb[start : min(n_frames, start + step_size)]
                chunk_len = int(chunk.shape[0])
                padded_len = qf_vsr_common.seedvr2_padded_frame_count(chunk_len, manifest)
                if padded_len > chunk_len:
                    pad_tail = chunk[-1:].repeat(padded_len - chunk_len, 1, 1, 1)
                    chunk_padded = torch.cat([chunk, pad_tail], dim=0)
                else:
                    chunk_padded = chunk

                def _run_tile(tile_in: Any, t_out_h: int, t_out_w: int, rect: dict[str, int]) -> Any:
                    if runner is not None:
                        res = runner(
                            family=_FAMILY,
                            pipe=seedvr2_pipe,
                            frames=tile_in,
                            out_h=t_out_h,
                            out_w=t_out_w,
                            rect=rect,
                            sigma=sigma,
                            seed=chunk_seed,
                            chunk_start=start,
                            original_chunk_len=chunk_len,
                            padded_chunk_len=padded_len,
                        )
                        if not isinstance(res, torch.Tensor) or tuple(res.shape) != (
                            int(tile_in.shape[0]),
                            t_out_h,
                            t_out_w,
                            3,
                        ):
                            raise ValueError(
                                f"SeedVR2 runner returned invalid tile shape {getattr(res, 'shape', None)}; "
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
                            seed=chunk_seed,
                            arch=_FAMILY,
                            vae_arch=str(vcfg["vae_arch"]),
                            reset_cache=True,
                            stream_chunk_index=start,
                            tile_index=int(rect["tile_index"]),
                            context_emb=ctx_emb,
                            vram_budget_mb=budget_mb,
                            manifest=manifest,
                            torch_mod=torch,
                        )
                    raise RuntimeError(
                        "QuantFunc native runtime library (>= 0.0.28) with loaded SeedVR2 handles is required "
                        "for inference"
                    )

                chunk_up = qf_vsr_common.run_tiled_upscale(
                    chunk_padded,
                    out_h,
                    out_w,
                    scale_factor=None,
                    align_multiple=align,
                    tile_size=t_size,
                    tile_overlap=t_overlap,
                    vram_budget_bytes=budget_bytes,
                    bytes_per_out_px=bytes_per_px,
                    tile_fn=_run_tile,
                    lib=lib,
                    device_id=primary_dev_id,
                    torch_mod=torch,
                    pipe_bundle=seedvr2_pipe,
                    blend_curve="raised_cosine",
                    actual_overlap_feather=True,
                )
                chunk_outputs.append(chunk_up[:chunk_len])

        full_rgb = torch.cat(chunk_outputs, dim=0)
        if qf_vsr_common.color_mode_to_enum(color_correction) == 0 or blend == 0.0:
            corrected_rgb = full_rgb
        else:
            if low_vram_mode and lib is not None:
                qf_vsr_common._release_xfm_workspace_best_effort(lib, xfm_ctx)  # noqa: SLF001
                qf_vsr_common._release_vae_vram_best_effort(lib, vae_ctx)  # noqa: SLF001
                empty_ctx = xfm_ctx if xfm_ctx is not None else vae_ctx
                empty_dev = (
                    qf_vsr_common._resolve_vsr_step_device(  # noqa: SLF001
                        lib,
                        empty_ctx,
                        full_rgb.device,
                        torch,
                        allow_cpu_fallback=True,
                    )
                    if empty_ctx is not None
                    else full_rgb.device
                )
                qf_vsr_common._cuda_empty_cache_best_effort(torch, empty_dev)  # noqa: SLF001
            ref_dev = None
            if not low_vram_mode and lib is not None and qf_vsr_common.has_vsr_capi(lib):
                active_ctx = vae_ctx if vae_ctx is not None else xfm_ctx
                if active_ctx is not None:
                    ref_dev = qf_vsr_common._resolve_vsr_step_device(  # noqa: SLF001
                        lib,
                        active_ctx,
                        full_rgb.device,
                        torch,
                        allow_cpu_fallback=True,
                    )
            ref_frames = qf_vsr_common.resize_reference_frames(
                rgb, out_h, out_w, device=ref_dev, torch_mod=torch
            )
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
                is_low_vram=low_vram_mode,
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
    "QuantFuncSeedVR2Loader": QuantFuncSeedVR2Loader,
    "QuantFuncSeedVR2Upscale": QuantFuncSeedVR2Upscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QuantFuncSeedVR2Loader": "QuantFunc SeedVR2 Loader",
    "QuantFuncSeedVR2Upscale": "QuantFunc SeedVR2 Upscale",
}
