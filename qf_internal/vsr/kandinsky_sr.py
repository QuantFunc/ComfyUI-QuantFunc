"""QuantFunc Kandinsky ImageSR 2.0 (4B / Flash 2B) & Kandinsky 6.0 Video SR 2.0 ComfyUI nodes.

All model geometry, schedules, and thresholds are loaded from configs/kandinsky_*/qf_native.json
so this module carries zero written-down model constants.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
import errno
from fractions import Fraction
import json
import logging
import math
import os
import re
import stat
from typing import Any

from .. import _facade as _qf_fac_vsr
from ..capi import abi_helpers as _cabi
from ..introspection import safetensors_header as _qfh
from ..runtime_policy import _engine_facade as _qfe
from ..runtime_policy import cache_registry as _qf_cache_reg
from . import _common_facade as qf_vsr_common
from . import _upscaler_pool as _up_pool
from . import capi_abi as _vabi
from . import execute_step as _vsr_exec

_qf_capi = _qf_fac_vsr.import_root_module("qf_capi", __name__)
_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)
_log = (
    _qfe.logger(__name__)
    if _qfe is not None and callable(getattr(_qfe, "logger", None))
    else logging.getLogger(__name__)
)

_IMAGESR_FAMILY = "kandinsky_imagesr"
_VSR_FAMILY = "kandinsky_vsr"
_NONE_CHOICE = "none"
_AUTO_CHOICE = "auto"
_FEATHER_MIN_WEIGHT = 1e-6

_IMAGESR_VARIANTS: tuple[str, ...] = ("auto", "base_4b", "flash_2b")
_IMAGESR_SCALES: tuple[str, ...] = ("x1", "x2", "x4")
_IMAGESR_COLOR_MODES: tuple[str, ...] = ("auto", "wavelet", "none", "lab", "oklab", "adain")
_VSR_SCALES: tuple[str, ...] = ("2x", "2.25x", "4x")
_VSR_TARGET_RESOLUTIONS: tuple[str, ...] = ("none", "hd", "fullhd", "2k", "4k")
_VSR_STITCH_MODES: tuple[str, ...] = ("pixels", "latent")

_LU_CREATE_CONFIG_ALLOWLIST: frozenset[str] = frozenset({
    "offload_mode",
    "vram_budget_mb",
    "target_scale",
    "parallel",
    "license_path",
})
_LU_FORBIDDEN_HEADER_HINTS: tuple[str, ...] = (
    "text_transformer_blocks",
    "vid_in.proj",
    "time_embed_table",
    "pooled_bias",
)
_FLUX_VAE_FORBIDDEN_HINTS: tuple[str, ...] = (
    "quant_conv",
    "post_quant_conv",
    "conv_y",
    "conv_b",
)
_KVAE_FORBIDDEN_HINTS: tuple[str, ...] = (
    "up.5.",
    "quant_conv",
    "post_quant_conv",
)
_DIM3 = _cabi.c_int32 * len(("", "", ""))


def _imagesr_manifest() -> dict[str, Any]:
    return qf_vsr_common.load_vsr_manifest(_IMAGESR_FAMILY)


def _vsr_manifest() -> dict[str, Any]:
    return qf_vsr_common.load_vsr_manifest(_VSR_FAMILY)


def _kandinsky_lu_pool_max_entries() -> int:
    return int(_vsr_manifest()["vsr_config"]["upscaler_pool_max_entries"])


def _kandinsky_pool_dev_id(key: tuple[Any, ...]) -> int:
    return int(key[1])


_KANDINSKY_UPSCALER_POOL = _up_pool.NativeUpscalerPool(
    name="qf_internal.vsr.kandinsky_sr._KANDINSKY_UPSCALER_POOL",
    isolate_by_auth=True,
    max_entries=_kandinsky_lu_pool_max_entries,
    device_id_from_key=_kandinsky_pool_dev_id,
    refcount_attr="in_use",
    has_poisoned=True,
    register_atexit=True,
)


def clear_upscaler_cache() -> int:
    """Retire all cached Kandinsky latent upscaler handles (in-use handles defer destruction)."""
    return _KANDINSKY_UPSCALER_POOL.clear()


def unload_upscaler_cache_vram(device_id: int | None = None) -> int:
    """Soft-offload VRAM of idle cached Kandinsky latent upscaler handles."""
    return _KANDINSKY_UPSCALER_POOL.unload_vram(device_id=device_id)


def active_upscaler_cuda_device_indices() -> set[int]:
    """Return CUDA device indices currently held by cached Kandinsky latent upscalers."""
    return _KANDINSKY_UPSCALER_POOL.active_cuda_device_indices()


def upscaler_cache_resident_vram_bytes(device_id: int | None = None) -> int | None:
    """Return resident CUDA VRAM bytes held by cached Kandinsky latent upscalers on ``device_id``."""
    return _KANDINSKY_UPSCALER_POOL.resident_vram_bytes(device_id=device_id)


def _offload_kandinsky_upscaler_vram(ctx: Any = None) -> int:
    dev_id = getattr(ctx, "device_id", None) if ctx is not None else None
    return int(unload_upscaler_cache_vram(device_id=dev_id) or 0)


def _release_kandinsky_upscaler_cache(_ctx: Any = None) -> int:
    dev_id = getattr(_ctx, "device_id", None) if _ctx is not None else None
    return _KANDINSKY_UPSCALER_POOL.clear_and_measure_freed_bytes(device_id=dev_id)


_qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_internal.vsr.kandinsky_sr.upscaler_pool",
    offload_vram=_offload_kandinsky_upscaler_vram,
    release_all=_release_kandinsky_upscaler_cache,
    holds_gpu_resources=True,
    symbols=("_KANDINSKY_UPSCALER_POOL",),
)


# ── Strict Checkpoint Header & Companion Config Security Helpers ─────────────


def _open_regular_file_nofollow(
    path: str,
    *,
    label: str,
    dir_fd: int | None = None,
    display_path: str | None = None,
) -> tuple[int, os.stat_result]:
    """Open a regular non-symlink/non-reparse file fail-closed using O_NOFOLLOW + fstat."""
    shown = display_path or path
    lst = os.lstat(path, dir_fd=dir_fd)
    if stat.S_ISLNK(lst.st_mode) or qf_vsr_common._is_reparse_point(lst):  # noqa: SLF001
        raise ValueError(f"Symlink/reparse-point {label} is rejected: {shown!r}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"{label} is not a regular file: {shown!r}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == getattr(errno, "ELOOP", None):
            raise ValueError(f"Symlink/reparse-point {label} is rejected: {shown!r}") from exc
        raise
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"{label} is not a regular file: {shown!r}")
    except BaseException:
        os.close(fd)
        raise
    return fd, fst


def _read_safetensors_header_strict(path: str | os.PathLike[str]) -> tuple[list[str], dict[str, list[int]]]:
    """Strictly inspect a regular non-symlink safetensors header without loading tensor payloads."""
    lim = qf_vsr_common.vsr_limits()
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"Invalid checkpoint path: {path!r}")
    raw_path = os.fspath(path)
    if not raw_path or "\x00" in raw_path:
        raise ValueError(f"Invalid checkpoint path: {raw_path!r}")
    if not raw_path.lower().endswith(".safetensors"):
        raise ValueError(f"Expected a .safetensors checkpoint, got {raw_path!r}")
    if not os.path.lexists(raw_path):
        raise FileNotFoundError(f"Checkpoint file does not exist: {raw_path!r}")
    fd, fst = _open_regular_file_nofollow(raw_path, label="Kandinsky SR checkpoint")
    try:
        file_size = int(fst.st_size)
        u64_len = _cabi.sizeof(_cabi.c_uint64)
        if file_size < u64_len:
            raise ValueError(f"Truncated safetensors file (size={file_size}): {raw_path!r}")
        with os.fdopen(fd, "rb", closefd=True) as fh:
            fd = -1
            tensors, _meta, _ds = _qfh.read_safetensors_header_entries(
                fh,
                file_size,
                path=raw_path,
                max_bytes=lim.max_safetensors_header_bytes,
            )
    finally:
        if fd >= 0:
            os.close(fd)
    keys = list(tensors.keys())
    if not keys:
        raise ValueError(f"Empty safetensors header (zero tensors): {raw_path!r}")
    shapes = {k: list(info["shape"]) for k, info in tensors.items()}
    return keys, shapes


def _has_key_hint(keys: Sequence[str], hint: str) -> bool:
    """Strict dot-delimited tensor key segment match (no raw substring collisions)."""
    norm = hint.strip(".")
    if not norm:
        return False
    prefix = f"{norm}."
    suffix = f".{norm}"
    middle = f".{norm}."
    for k in keys:
        if k == norm or k.startswith(prefix) or k.endswith(suffix) or middle in k:
            return True
    return False


def _find_shape_by_suffix(shapes: Mapping[str, list[int]], suffixes: Sequence[str]) -> list[int] | None:
    for suf in suffixes:
        if suf in shapes:
            return shapes[suf]
    for k, shp in shapes.items():
        for suf in suffixes:
            if k.endswith(f".{suf}") or k == suf:
                return shp
    return None


def _count_transformer_blocks(keys: Sequence[str]) -> int:
    """Count distinct indexed visual/double transformer blocks present in checkpoint keys."""
    block_prefixes = ("visual_transformer_blocks", "double_blocks", "transformer_blocks")
    indices: set[int] = set()
    for k in keys:
        parts = k.split(".")
        for i, seg in enumerate(parts[:-1]):
            if seg in block_prefixes and parts[i + 1].isdigit():
                indices.add(int(parts[i + 1]))
                break
    return len(indices)


def validate_imagesr_dit_header(
    path: str | os.PathLike[str],
    variant: str = _AUTO_CHOICE,
    manifest: Mapping[str, Any] | None = None,
) -> str:
    """Validate Kandinsky ImageSR 2.0 DiT header strictly by tensor structure & block count."""
    if not isinstance(variant, str) or variant not in _IMAGESR_VARIANTS:
        raise ValueError(f"variant must be one of {_IMAGESR_VARIANTS}, got {variant!r}")
    mf = manifest if isinstance(manifest, Mapping) else _imagesr_manifest()
    vcfg = mf["vsr_config"]
    base_blocks = int(vcfg["base_num_blocks"])
    flash_blocks = int(vcfg["flash_num_blocks"])
    keys, _shapes = _read_safetensors_header_strict(path)
    for bad in mf.get("exclude_tensor_hints") or ():
        if _has_key_hint(keys, str(bad)):
            raise ValueError(
                f"Checkpoint {os.fspath(path)!r} contains incompatible tensor {bad!r} for Kandinsky ImageSR 2.0"
            )
    for req in mf.get("required_tensor_hints") or ():
        if not _has_key_hint(keys, str(req)):
            raise ValueError(
                f"Checkpoint {os.fspath(path)!r} is missing required Kandinsky ImageSR 2.0 tensor {req!r}"
            )
    has_bridge = _has_key_hint(keys, "bridge.weight") or _has_key_hint(keys, "bridge_bias")
    has_fused_qkv = _has_key_hint(keys, "self_attention.qkv")
    has_split_q = _has_key_hint(keys, "self_attention.to_query")
    if (has_bridge or has_fused_qkv) and has_split_q:
        raise ValueError(
            f"Checkpoint {os.fspath(path)!r} mixes Flash 2B and Base 4B attention/bridge tensors"
        )
    num_blocks = _count_transformer_blocks(keys)
    if has_bridge or has_fused_qkv:
        if num_blocks > 0 and num_blocks != flash_blocks:
            raise ValueError(
                f"Checkpoint {os.fspath(path)!r} has Flash 2B attention/bridge anchors "
                f"but transformer block count {num_blocks} != {flash_blocks}"
            )
        detected = "flash_2b"
    elif has_split_q:
        if num_blocks > 0 and num_blocks != base_blocks:
            raise ValueError(
                f"Checkpoint {os.fspath(path)!r} has Base 4B attention anchors "
                f"but transformer block count {num_blocks} != {base_blocks}"
            )
        detected = "base_4b"
    elif num_blocks == flash_blocks:
        detected = "flash_2b"
    elif num_blocks == base_blocks:
        detected = "base_4b"
    else:
        raise ValueError(
            f"Checkpoint {os.fspath(path)!r} lacks recognizable Kandinsky ImageSR 2.0 "
            f"attention/bridge anchors or expected block count ({base_blocks} for Base 4B / {flash_blocks} for Flash 2B; "
            f"observed {num_blocks})"
        )
    if variant != _AUTO_CHOICE and variant != detected:
        raise ValueError(
            f"Requested variant={variant!r} conflicts with checkpoint {os.fspath(path)!r} (detected {detected!r})"
        )
    return detected


def validate_flux1_vae_header(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Validate FLUX.1 16-channel 2D VAE header (rejects FLUX.2 32ch, SDXL 4ch, KVAE 64ch/128ch)."""
    mf = manifest if isinstance(manifest, Mapping) else _imagesr_manifest()
    vcfg = mf["vsr_config"]
    expected_ch = int(vcfg["vae_latent_channels"])
    keys, shapes = _read_safetensors_header_strict(path)
    for bad in _FLUX_VAE_FORBIDDEN_HINTS:
        if _has_key_hint(keys, bad):
            raise ValueError(
                f"VAE {os.fspath(path)!r} contains incompatible tensor {bad!r}; expected FLUX.1 {expected_ch}ch VAE"
            )
    if not _has_key_hint(keys, "encoder.conv_in") or not _has_key_hint(keys, "decoder.conv_in"):
        raise ValueError(f"VAE {os.fspath(path)!r} is missing encoder.conv_in / decoder.conv_in tensors")
    dec_shp = _find_shape_by_suffix(shapes, ("decoder.conv_in.weight", "decoder.conv_in.conv.weight"))
    if dec_shp is None or len(dec_shp) < 2 or int(dec_shp[1]) != expected_ch:
        got = dec_shp[1] if (dec_shp is not None and len(dec_shp) >= 2) else None
        raise ValueError(
            f"VAE {os.fspath(path)!r} latent channels={got!r} != expected FLUX.1 {expected_ch}"
        )


def validate_vsr_dit_header(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate Kandinsky 6.0 Video SR DiT header and detect Distilled (640ch) vs Teacher (64ch)."""
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    vcfg = mf["vsr_config"]
    keys, shapes = _read_safetensors_header_strict(path)
    for bad in mf.get("exclude_tensor_hints") or ():
        if _has_key_hint(keys, str(bad)):
            raise ValueError(
                f"Checkpoint {os.fspath(path)!r} contains incompatible tensor {bad!r} for Kandinsky Video SR"
            )
    for req in mf.get("required_tensor_hints") or ():
        if not _has_key_hint(keys, str(req)):
            raise ValueError(
                f"Checkpoint {os.fspath(path)!r} is missing required Kandinsky Video SR tensor {req!r}"
            )
    exp_in = int(vcfg["visual_cond_in_channels"])
    in_shp = _find_shape_by_suffix(shapes, ("visual_embeddings.in_layer.weight",))
    if in_shp is None or len(in_shp) != 2 or int(in_shp[1]) != exp_in:
        raise ValueError(
            f"Checkpoint {os.fspath(path)!r} visual_embeddings.in_layer.weight must be 2D with "
            f"in_features={exp_in}, got shape={in_shp!r}"
        )
    distilled_out = int(vcfg["piflow_out_channels"])
    teacher_out = int(vcfg["teacher_out_channels"])
    out_shp = _find_shape_by_suffix(shapes, ("out_layer.out_layer.weight",))
    if out_shp is None or len(out_shp) < 1:
        raise ValueError(f"Checkpoint {os.fspath(path)!r} is missing out_layer.out_layer.weight shape")
    out_ch = int(out_shp[0])
    if out_ch == distilled_out:
        return {
            "n_grid": int(vcfg["piflow_n_grid"]),
            "out_channels": distilled_out,
            "is_distilled": True,
        }
    if out_ch == teacher_out:
        return {
            "n_grid": 1,
            "out_channels": teacher_out,
            "is_distilled": False,
        }
    raise ValueError(
        f"Unsupported Kandinsky Video SR output channels {out_ch}; expected {distilled_out} or {teacher_out}"
    )


def validate_kvae3d_header(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Validate KVAE-3D-2.0 64-channel 3D VAE header (rejects FLUX 16ch, Wan 16ch, KVAE-3.0 128ch)."""
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    vcfg = mf["vsr_config"]
    expected_ch = int(vcfg["latent_channels"])
    keys, shapes = _read_safetensors_header_strict(path)
    for bad in _KVAE_FORBIDDEN_HINTS:
        if _has_key_hint(keys, bad):
            raise ValueError(
                f"VAE {os.fspath(path)!r} contains incompatible tensor {bad!r}; expected KVAE-3D-2.0 {expected_ch}ch"
            )
    if not _has_key_hint(keys, "encoder.conv_in") or not _has_key_hint(keys, "decoder.conv_in"):
        raise ValueError(f"VAE {os.fspath(path)!r} is missing encoder.conv_in / decoder.conv_in tensors")
    if not (_has_key_hint(keys, "conv_y") and _has_key_hint(keys, "conv_b")):
        raise ValueError(f"VAE {os.fspath(path)!r} is missing spatial-norm conv_y/conv_b tensors for KVAE-3D")
    dec_shp = _find_shape_by_suffix(shapes, ("decoder.conv_in.conv.weight", "decoder.conv_in.weight"))
    if dec_shp is None or len(dec_shp) < 2 or int(dec_shp[1]) != expected_ch:
        got = dec_shp[1] if (dec_shp is not None and len(dec_shp) >= 2) else None
        raise ValueError(
            f"VAE {os.fspath(path)!r} latent channels={got!r} != expected KVAE-3D {expected_ch}"
        )


def validate_kandinsky_lu_header(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None = None,
) -> frozenset[int]:
    """Validate Kandinsky 3D Latent Upscaler header and return available scale branches subset of {2, 4}."""
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    vcfg = mf["vsr_config"]
    expected_ch = int(vcfg["latent_channels"])
    branch_scales = [int(s) for s in vcfg["lu_branch_scales"]]
    scale_2x = branch_scales[0]
    scale_4x = branch_scales[1]
    keys, shapes = _read_safetensors_header_strict(path)
    for bad in _LU_FORBIDDEN_HEADER_HINTS:
        if _has_key_hint(keys, bad):
            raise ValueError(
                f"Latent upscaler {os.fspath(path)!r} contains incompatible tensor {bad!r}"
            )
    has_m0 = any(k.startswith("_models.0.") for k in keys)
    has_m1 = any(k.startswith("_models.1.") for k in keys)
    available: set[int] = set()
    if has_m0 or has_m1:
        if has_m0:
            available.add(scale_2x)
        if has_m1:
            available.add(scale_4x)
    else:
        has_up1 = _has_key_hint(keys, "upsample_1") or _has_key_hint(keys, "upsampler")
        has_up2 = _has_key_hint(keys, "upsample_2")
        if has_up2:
            available.add(scale_4x)
        elif has_up1:
            available.add(scale_2x)
    if not available:
        raise ValueError(
            f"Checkpoint {os.fspath(path)!r} does not match Kandinsky 3D Latent Upscaler structure"
        )
    # Verify 64ch latent input projection when present
    for k, shp in shapes.items():
        if (
            k.endswith("input_proj.0.weight")
            or k.endswith("input_proj.weight")
            or k.endswith("conv_in.weight")
            or k.endswith("conv_in.conv.weight")
        ):
            if len(shp) >= 2 and int(shp[1]) != expected_ch:
                raise ValueError(
                    f"Latent upscaler {os.fspath(path)!r} input channels={shp[1]} != expected {expected_ch}"
                )
    return frozenset(available)


def load_companion_scheduler_config(
    dit_path: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None = None,
    *,
    max_nfe: int | None = None,
) -> dict[str, Any]:
    """Safely read optional companion scheduler_config.json (<=64 KiB, no symlink dir/file, no NaN/Inf)."""
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    vcfg = mf["vsr_config"]
    max_bytes = int(vcfg["max_scheduler_config_bytes"])
    base_dir = os.path.dirname(os.path.abspath(os.fspath(dit_path)))
    direct_path = os.path.join(base_dir, "scheduler_config.json")
    sched_dir = os.path.join(base_dir, "scheduler")
    nested_path = os.path.join(sched_dir, "scheduler_config.json")

    chosen: str | None = None
    fd = -1
    dir_fd = -1
    fst: os.stat_result | None = None
    try:
        if os.path.lexists(direct_path):
            chosen = direct_path
            fd, fst = _open_regular_file_nofollow(direct_path, label="companion scheduler_config.json")
        elif os.path.lexists(sched_dir):
            dlst = os.lstat(sched_dir)
            if stat.S_ISLNK(dlst.st_mode) or qf_vsr_common._is_reparse_point(dlst):  # noqa: SLF001
                raise ValueError(f"Symlink/reparse-point companion scheduler directory is rejected: {sched_dir!r}")
            if not stat.S_ISDIR(dlst.st_mode):
                return {}
            o_dir = getattr(os, "O_DIRECTORY", 0)
            if o_dir and (os.open in os.supports_dir_fd) and (os.lstat in os.supports_dir_fd):
                try:
                    dir_fd = os.open(
                        sched_dir,
                        os.O_RDONLY | o_dir | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
                    )
                except OSError as exc:
                    if exc.errno == getattr(errno, "ELOOP", None):
                        raise ValueError(
                            f"Symlink/reparse-point companion scheduler directory is rejected: {sched_dir!r}"
                        ) from exc
                    raise
                try:
                    os.lstat("scheduler_config.json", dir_fd=dir_fd)
                except FileNotFoundError:
                    return {}
                chosen = nested_path
                fd, fst = _open_regular_file_nofollow(
                    "scheduler_config.json",
                    label="companion scheduler_config.json",
                    dir_fd=dir_fd,
                    display_path=nested_path,
                )
            elif os.path.lexists(nested_path):
                chosen = nested_path
                fd, fst = _open_regular_file_nofollow(nested_path, label="companion scheduler_config.json")
            else:
                return {}
        else:
            return {}

        assert fst is not None and chosen is not None
        if int(fst.st_size) <= 0 or int(fst.st_size) > max_bytes:
            raise ValueError(
                f"Companion scheduler_config.json size {fst.st_size} exceeds (0, {max_bytes}] bytes: {chosen!r}"
            )
        with os.fdopen(fd, "rb", closefd=True) as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
        if dir_fd >= 0:
            os.close(dir_fd)

    if len(raw) == 0 or len(raw) > max_bytes:
        raise ValueError(f"Companion scheduler_config.json byte count {len(raw)} exceeds {max_bytes}: {chosen!r}")
    doc = _qfh.strict_json_loads(raw.decode("utf-8"), context=f"companion scheduler_config.json ({chosen})")
    if not isinstance(doc, dict):
        raise ValueError(f"Companion scheduler_config.json must be a JSON object: {chosen!r}")
    eff_max_nfe = int(vcfg["max_piflow_nfe"]) if max_nfe is None else int(max_nfe)
    max_substeps = int(vcfg["max_policy_substeps"])
    out: dict[str, Any] = {}
    for float_key in ("shift", "eps", "final_step_size_scale"):
        if float_key in doc and doc[float_key] is not None:
            val = doc[float_key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Invalid {float_key!r} in {chosen!r}: {val!r}")
            fval = float(val)
            if fval <= 0.0:
                raise ValueError(f"{float_key!r} must be positive in {chosen!r}, got {fval!r}")
            if float_key == "eps" and fval >= 1.0:
                raise ValueError(f"eps must be in (0, 1) in {chosen!r}, got {fval!r}")
            if float_key == "final_step_size_scale" and fval > 1.0:
                raise ValueError(f"final_step_size_scale must be in (0, 1], got {fval!r}")
            out[float_key] = fval
    int_bounds = (
        ("nfe", eff_max_nfe),
        ("num_policy_substeps", max_substeps),
    )
    for int_key, hi in int_bounds:
        if int_key in doc and doc[int_key] is not None:
            ival = doc[int_key]
            if isinstance(ival, bool) or not isinstance(ival, int) or not (1 <= ival <= hi):
                raise ValueError(f"Invalid {int_key!r} in {chosen!r}: expected int in [1, {hi}], got {ival!r}")
            out[int_key] = int(ival)
    return out


# ── Pure-Torch ImageSR 2.0 Math Helpers ──────────────────────────────────────


def resolve_imagesr_timestep(
    scale: str | int,
    *,
    creativity: int | None = None,
    one_step_t: float | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[int, float]:
    """Resolve ImageSR 2.0 upscale factor and exact baked timestep with 1e-6 tolerance."""
    mf = manifest if isinstance(manifest, Mapping) else _imagesr_manifest()
    vcfg = mf["vsr_config"]
    scale_map: Mapping[str, int] = vcfg["scale_factors"]
    if isinstance(scale, str):
        if scale not in scale_map:
            raise ValueError(f"ImageSR scale must be one of {tuple(scale_map)}, got {scale!r}")
        factor = int(scale_map[scale])
    elif not isinstance(scale, bool) and isinstance(scale, int) and scale in set(int(v) for v in scale_map.values()):
        factor = int(scale)
    else:
        raise ValueError(f"ImageSR scale must be one of {tuple(scale_map)}, got {scale!r}")

    if creativity is not None and one_step_t is not None:
        raise ValueError("creativity and one_step_t are mutually exclusive")

    min_c = int(vcfg["min_creativity"])
    max_c = int(vcfg["max_creativity"])
    def_c = int(vcfg["default_creativity"])
    table = vcfg["creativity_timesteps"][str(factor)]
    if creativity is not None:
        if isinstance(creativity, bool) or not isinstance(creativity, int) or not (min_c <= creativity <= max_c):
            raise ValueError(f"creativity must be an integer in [{min_c}, {max_c}], got {creativity!r}")
        raw_t = float(table[creativity])
    elif one_step_t is not None:
        if isinstance(one_step_t, bool) or not isinstance(one_step_t, (int, float)) or not math.isfinite(float(one_step_t)):
            raise ValueError(f"one_step_t must be a finite float in (0, 1), got {one_step_t!r}")
        raw_t = float(one_step_t)
        if not (0.0 < raw_t < 1.0):
            raise ValueError(f"one_step_t must lie in (0, 1), got {raw_t!r}")
    else:
        raw_t = float(table[def_c])

    tol = float(vcfg["timestep_tolerance"])
    dec_tol = Decimal(str(vcfg["timestep_tolerance"]))
    dec_raw = Decimal(str(raw_t))
    baked = list(vcfg["baked_timesteps"])
    best_t: float | None = None
    best_err: Decimal | None = None
    for bt in baked:
        err = abs(dec_raw - Decimal(str(bt)))
        if err <= dec_tol and (best_err is None or err < best_err):
            best_err = err
            best_t = float(bt)
    if best_t is None:
        raise ValueError(
            f"Timestep {raw_t} does not match any supported ImageSR timestep within tolerance {tol}"
        )
    return factor, float(best_t)


def imagesr_tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def imagesr_boundary_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    flat_y: bool = False,
    flat_x: bool = False,
    device: Any,
    torch_mod: Any,
) -> Any:
    """Boundary-aware cosine window switching to flat 1.0 along zero-overlap axes (zero black seams)."""
    if flat_y:
        wy = torch_mod.ones(height, device=device, dtype=torch_mod.float32)
    else:
        wy = 0.5 - 0.5 * torch_mod.cos(
            2.0 * math.pi * torch_mod.arange(height, device=device, dtype=torch_mod.float32) / float(height)
        )
        if top:
            wy[: height // 2] = 1.0
        if bottom:
            wy[height // 2 :] = 1.0
    if flat_x:
        wx = torch_mod.ones(width, device=device, dtype=torch_mod.float32)
    else:
        wx = 0.5 - 0.5 * torch_mod.cos(
            2.0 * math.pi * torch_mod.arange(width, device=device, dtype=torch_mod.float32) / float(width)
        )
        if left:
            wx[: width // 2] = 1.0
        if right:
            wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


def flash_vae_grid(length: int, side: int, overlap_frac: float, align: int) -> tuple[list[int], int]:
    """Exact Flash 2B VAE tiling grid aligned to `align` pixels."""
    if length <= side:
        return [0], int(length)
    denom = max(1.0, float(side) * (1.0 - float(overlap_frac)))
    count = 1 + math.ceil((length - side) / denom)
    tile_len = min(
        int(side),
        math.ceil((length + (count - 1) * float(side) * float(overlap_frac)) / float(count) / float(align)) * int(align),
    )
    starts = [
        int(round(i * (length - tile_len) / float(count - 1) / float(align))) * int(align)
        for i in range(count)
    ]
    return starts, int(tile_len)


def validate_finite_comfy_images(images: Any, *, min_dim: int, torch_mod: Any) -> tuple[Any, Any | None]:
    """Validate 4D float [N, H, W, 3|4] tensor and check finiteness BEFORE splitting RGBA alpha."""
    if not isinstance(images, torch_mod.Tensor):
        raise ValueError(f"images must be a torch.Tensor, got {type(images).__name__}")
    if images.ndim != 4:
        raise ValueError(f"images must be 4D [N, H, W, C], got {images.ndim}D {tuple(images.shape)}")
    if not images.is_floating_point():
        raise ValueError(f"images must be floating-point, got {images.dtype}")
    if any(int(d) <= 0 for d in images.shape):
        raise ValueError(f"images shape {tuple(images.shape)} must have strictly positive dimensions")
    if not bool(torch_mod.isfinite(images).all().item()):
        raise ValueError("images tensor contains NaN or Inf values (including alpha channel)")
    return qf_vsr_common.validate_vsr_images(images, min_dim=min_dim, torch_mod=torch_mod)


# ── Pure-Torch Video SR 2.0 Math Helpers (PiFlow / DXPolicy / Euler / FPS / Sizing) ──


def shift_timesteps(t: Any, shift: float) -> Any:
    """Warp raw flow-matching time t in [0, 1] via shift * t / (1 + (shift - 1) * t)."""
    return (float(shift) * t) / (1.0 + (float(shift) - 1.0) * t)


def unwarp_timesteps(sigma_t: Any, shift: float) -> Any:
    """Inverse of shift_timesteps: sigma / (shift + (1 - shift) * sigma)."""
    return sigma_t / (float(shift) + (1.0 - float(shift)) * sigma_t)


def build_piflow_schedule(
    nfe: int,
    *,
    shift: float,
    final_step_size_scale: float,
    eps: float,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Build deterministic PiFlow (raw_timesteps, segments, sigmas) matching official PiflowScheduler."""
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    max_nfe = int(mf["vsr_config"]["max_piflow_nfe"])
    if isinstance(nfe, bool) or not isinstance(nfe, int) or not (1 <= nfe <= max_nfe):
        raise ValueError(f"PiFlow nfe must be an int in [1, {max_nfe}], got {nfe!r}")
    if isinstance(shift, bool) or not isinstance(shift, (int, float)) or not math.isfinite(float(shift)) or float(shift) <= 0.0:
        raise ValueError(f"PiFlow shift must be a finite positive float, got {shift!r}")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or not (0.0 < float(eps) < 1.0):
        raise ValueError(f"PiFlow eps must be in (0, 1), got {eps!r}")
    if (
        isinstance(final_step_size_scale, bool)
        or not isinstance(final_step_size_scale, (int, float))
        or not math.isfinite(float(final_step_size_scale))
        or not (0.0 < float(final_step_size_scale) <= 1.0)
    ):
        raise ValueError(
            f"PiFlow final_step_size_scale must be in (0, 1], got {final_step_size_scale!r}"
        )
    eff_final = max(float(final_step_size_scale), float(eps))
    one_minus_final = 1.0 - eff_final
    denom = float(nfe) - one_minus_final
    if denom <= 0.0:
        raise ValueError(f"Invalid PiFlow segment denominator {denom} for nfe={nfe}, final_step_size_scale={final_step_size_scale}")
    base_seg = 1.0 / denom
    segments = [base_seg] * (nfe - 1) + [base_seg * eff_final]
    raw_t = 1.0
    raws: list[float] = []
    for seg in segments:
        raws.append(raw_t)
        raw_t = max(raw_t - seg, float(eps))
    sigmas = [float(shift_timesteps(r, shift)) for r in raws]
    return raws, segments, sigmas


class DXPolicy:
    """Network-free DX grid policy integrating one PiFlow segment in float32."""

    def __init__(
        self,
        denoising_output_grid: Any,
        x_t_src: Any,
        sigma_t_src: float,
        segment_size: float,
        *,
        shift: float,
        eps: float,
        torch_mod: Any,
    ) -> None:
        self.torch = torch_mod
        self.shift = float(shift)
        self.eps = float(eps)
        self.raw_t_src = float(unwarp_timesteps(float(sigma_t_src), self.shift))
        self.raw_t_dst = max(0.0, self.raw_t_src - float(segment_size))
        self.segment_size = max(self.eps, self.raw_t_src - self.raw_t_dst)
        self.denoising_output_x_0 = x_t_src.float().unsqueeze(1) - float(sigma_t_src) * denoising_output_grid.float()

    def _interpolate(self, u: float) -> Any:
        x = self.denoising_output_x_0
        n = int(x.size(1))
        if n < 2:
            return x.squeeze(1)
        pos = max(0.0, min(1.0, float(u))) * float(n - 1)
        t0 = min(max(int(math.floor(pos)), 0), n - 2)
        t1 = t0 + 1
        w1 = pos - float(t0)
        w0 = float(t1) - pos
        return w0 * x[:, t0] + w1 * x[:, t1]

    def pi(self, x_t: Any, sigma_t: float) -> Any:
        raw_t = float(unwarp_timesteps(float(sigma_t), self.shift))
        u = (raw_t - self.raw_t_dst) / self.segment_size
        x_0 = self._interpolate(u)
        denom = max(float(sigma_t), self.eps)
        return (x_t - x_0) / denom


def piflow_policy_rollout(
    x_t_start: Any,
    denoising_output_grid: Any,
    *,
    raw_src: float,
    segment: float,
    sigma_src: float,
    shift: float,
    eps: float,
    num_policy_substeps: int,
    torch_mod: Any,
) -> tuple[Any, int]:
    """Integrate one DXPolicy segment from raw_src to max(raw_src - segment, eps)."""
    raw_dst = max(float(raw_src) - float(segment), float(eps))
    policy = DXPolicy(
        denoising_output_grid,
        x_t_start,
        sigma_src,
        segment,
        shift=shift,
        eps=eps,
        torch_mod=torch_mod,
    )
    delta_raw_t = float(raw_src) - raw_dst
    n_substeps = max(1, int(round(delta_raw_t * float(num_policy_substeps))))
    substep_size = delta_raw_t / float(n_substeps)
    raw_t = float(raw_src)
    sigma_t = float(sigma_src)
    x_t = x_t_start.float()
    for _ in range(n_substeps):
        vel = policy.pi(x_t, sigma_t)
        raw_next = max(0.0, raw_t - substep_size)
        sigma_next = float(shift_timesteps(raw_next, shift))
        x_t = x_t + vel * (sigma_next - sigma_t)
        raw_t = raw_next
        sigma_t = sigma_next
    return x_t, n_substeps


def degraded_start_ddpm(
    z_lq: Any,
    *,
    seed: int | None = None,
    noise: Any | None = None,
    lq_noise_scale: float,
    torch_mod: Any,
) -> Any:
    """Variance-preserving DDPM initial latent: sqrt(1 - s^2) * z_lq + s * eps."""
    s = float(lq_noise_scale)
    if noise is not None:
        z_shape = tuple(int(d) for d in z_lq.shape)
        n_shape = tuple(int(d) for d in noise.shape)
        if n_shape != z_shape:
            raise ValueError(f"noise shape {n_shape} does not match z_lq shape {z_shape}")
        eps = noise.to(device=z_lq.device, dtype=torch_mod.float32)
    else:
        if seed is None:
            raise ValueError("degraded_start_ddpm requires either noise or seed")
        gen = torch_mod.Generator(device="cpu")
        gen.manual_seed(int(seed))
        eps = torch_mod.randn(tuple(int(d) for d in z_lq.shape), generator=gen, dtype=torch_mod.float32)
        eps = eps.to(device=z_lq.device)
    coeff_lq = math.sqrt(max(0.0, 1.0 - s * s))
    return coeff_lq * z_lq.float() + s * eps


def compute_vsr_target_size(
    in_h: int,
    in_w: int,
    scale: str,
    target_resolution: str = _NONE_CHOICE,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[int, float, int, int]:
    """Compute (tiling_scale, total_scale, final_h, final_w): exact even target first, then cap."""
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    vcfg = mf["vsr_config"]
    presets = vcfg["scale_presets"]
    if not isinstance(scale, str) or scale not in presets:
        raise ValueError(f"Video SR scale must be one of {tuple(presets)}, got {scale!r}")
    if not isinstance(target_resolution, str) or target_resolution not in _VSR_TARGET_RESOLUTIONS:
        raise ValueError(
            f"target_resolution must be one of {_VSR_TARGET_RESOLUTIONS}, got {target_resolution!r}"
        )
    tiling_scale = int(presets[scale][0])
    total_scale = float(presets[scale][1])
    exact_h = max(2, int(round((float(in_h) * total_scale) / 2.0)) * 2)
    exact_w = max(2, int(round((float(in_w) * total_scale) / 2.0)) * 2)
    if target_resolution == _NONE_CHOICE:
        return tiling_scale, total_scale, exact_h, exact_w
    buckets = vcfg["target_resolutions"][target_resolution]
    aspect = float(exact_w) / float(max(1, exact_h))
    cap_h, cap_w = min(buckets, key=lambda hw: abs((float(hw[1]) / float(hw[0])) - aspect))
    cap_h_i, cap_w_i = int(cap_h), int(cap_w)
    if exact_h <= cap_h_i and exact_w <= cap_w_i:
        return tiling_scale, total_scale, exact_h, exact_w
    ratio = min(float(cap_h_i) / float(exact_h), float(cap_w_i) / float(exact_w))
    final_h = min(cap_h_i, max(2, int(round((float(exact_h) * ratio) / 2.0)) * 2))
    final_w = min(cap_w_i, max(2, int(round((float(exact_w) * ratio) / 2.0)) * 2))
    return tiling_scale, total_scale, int(final_h), int(final_w)


def select_vsr_base_resolution(
    height: int,
    width: int,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    bases = mf["vsr_config"]["base_resolutions"]
    ratio = float(width) / float(max(1, height))
    chosen = min(bases, key=lambda hw: abs((float(hw[1]) / float(hw[0])) - ratio))
    return int(chosen[0]), int(chosen[1])


def vsr_tile_positions(length: int, tile: int, overlap: float, snap: int) -> list[int]:
    if tile >= length:
        return [0]
    span = (length - tile) // snap
    max_stride = max(1, math.floor(float(tile) * (1.0 - float(overlap)) / float(snap)))
    count = math.ceil(float(span) / float(max_stride)) + 1
    return [int(round((index * span) / float(count - 1))) * int(snap) for index in range(count)]


def _check_planned_tile_limit(n_rows: int, n_cols: int, *, label: str, detail: str) -> None:
    """Enforce shared max_planned_tiles ceiling before any encode call."""
    max_tiles = int(_vabi.vsr_limits().max_planned_tiles)
    total_tiles = int(n_rows) * int(n_cols)
    if total_tiles > max_tiles:
        raise ValueError(
            f"{label} planned tile count ({total_tiles} = {n_rows}x{n_cols}) "
            f"exceeds max_planned_tiles={max_tiles} ({detail}); reduce overlap or input resolution."
        )


def _tile_axis_overlaps(positions: Sequence[int], tile_len: int) -> list[tuple[int, int]]:
    """Return (ov_start, ov_end) physical overlap widths for each tile along one axis."""
    n = len(positions)
    tlen = int(tile_len)
    out: list[tuple[int, int]] = []
    for idx, pos in enumerate(positions):
        p = int(pos)
        ov_s = 0 if idx == 0 else max(0, min(tlen, int(positions[idx - 1]) + tlen - p))
        ov_e = 0 if idx == n - 1 else max(0, min(tlen, p + tlen - int(positions[idx + 1])))
        out.append((ov_s, ov_e))
    return out


def _feather_window_1d(
    length: int,
    ov_start: int,
    ov_end: int,
    *,
    device: Any,
    torch_mod: Any,
) -> Any:
    """1D narrow-band raised-cosine feather window: flat 1.0 outside real overlaps, >= _FEATHER_MIN_WEIGHT."""
    n = int(length)
    if n <= 0:
        return torch_mod.ones(0, device=device, dtype=torch_mod.float32)
    w = torch_mod.ones(n, device=device, dtype=torch_mod.float32)
    os_i = max(0, min(n, int(ov_start)))
    oe_i = max(0, min(n, int(ov_end)))
    if os_i > 0:
        t_s = (torch_mod.arange(os_i, device=device, dtype=torch_mod.float32) + 0.5) / float(os_i)
        ramp_s = 0.5 - 0.5 * torch_mod.cos(math.pi * t_s)
        w[:os_i] = w[:os_i] * ramp_s
    if oe_i > 0:
        t_e = (torch_mod.arange(oe_i, device=device, dtype=torch_mod.float32) + 0.5) / float(oe_i)
        ramp_e = 0.5 + 0.5 * torch_mod.cos(math.pi * t_e)
        w[n - oe_i :] = w[n - oe_i :] * ramp_e
    if os_i > 0 or oe_i > 0:
        w = w.clamp_min(_FEATHER_MIN_WEIGHT)
    return w


def vsr_feather_window_2d(
    height: int,
    width: int,
    *,
    ov_top: int = 0,
    ov_bottom: int = 0,
    ov_left: int = 0,
    ov_right: int = 0,
    device: Any,
    torch_mod: Any,
) -> Any:
    """2D separable narrow-band raised-cosine feather window for VSR tile stitching."""
    wy = _feather_window_1d(height, ov_top, ov_bottom, device=device, torch_mod=torch_mod)
    wx = _feather_window_1d(width, ov_left, ov_right, device=device, torch_mod=torch_mod)
    return wy[:, None] * wx[None, :]


def _to_exact_fraction(value: float | int | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"frame_rate must be a finite positive number, got {value!r}")
    if isinstance(value, int):
        return Fraction(value, 1)
    fval = float(value)
    cand = Fraction(fval).limit_denominator(10000)
    if abs(float(cand) - fval) <= 1e-6 * max(1.0, abs(fval)):
        return cand
    return Fraction(str(fval))


def downsample_video_fps_rational(
    frames: Any,
    src_fps: float | int | Fraction,
    *,
    target_fps: float | int | Fraction | None = None,
    alpha: Any | None = None,
    manifest: Mapping[str, Any] | None = None,
    torch_mod: Any = None,
) -> tuple[Any, Any | None, Fraction, list[int]]:
    """Exact rational FPS downsampling using fractions.Fraction with synchronized RGBA alpha."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    vcfg = mf["vsr_config"]
    min_fps = float(vcfg["min_fps"])
    max_fps = float(vcfg["max_fps"])
    min_fps_exact = Fraction(str(vcfg["min_fps"]))
    max_fps_exact = Fraction(str(vcfg["max_fps"]))
    if isinstance(src_fps, bool) or not isinstance(src_fps, (int, float, Fraction)):
        raise ValueError(f"frame_rate must be a finite positive number, got {src_fps!r}")
    if isinstance(src_fps, Fraction):
        if not (min_fps_exact <= src_fps <= max_fps_exact):
            raise ValueError(f"frame_rate must be in [{min_fps}, {max_fps}], got {src_fps!r}")
        f_src = src_fps
    else:
        raw_src_float = float(src_fps)
        if not math.isfinite(raw_src_float) or not (min_fps <= raw_src_float <= max_fps):
            raise ValueError(f"frame_rate must be in [{min_fps}, {max_fps}], got {src_fps!r}")
        f_src = _to_exact_fraction(src_fps)
        if not (min_fps_exact <= f_src <= max_fps_exact):
            raise ValueError(f"frame_rate must be in [{min_fps}, {max_fps}], got {src_fps!r}")
    eff_target = vcfg["target_fps"] if target_fps is None else target_fps
    f_dst = _to_exact_fraction(eff_target)
    total_frames = int(frames.shape[0])
    if total_frames < 1:
        raise ValueError(f"frames must have at least 1 frame, got shape {tuple(frames.shape)}")
    if alpha is not None and int(alpha.shape[0]) != total_frames:
        raise ValueError(
            f"alpha frame count {int(alpha.shape[0])} != frames count {total_frames}"
        )
    if f_src <= f_dst:
        return frames, alpha, f_src, list(range(total_frames))

    out_count = max(1, int((Fraction(total_frames, 1) * f_dst) / f_src))
    if out_count == 1:
        indices = [0]
    else:
        indices = [
            min(total_frames - 1, int((Fraction(k, 1) * f_src) / f_dst))
            for k in range(out_count)
        ]
    idx_tensor = torch_mod.tensor(indices, dtype=torch_mod.long, device=frames.device)
    down_frames = frames.index_select(0, idx_tensor)
    down_alpha = (
        alpha.index_select(0, idx_tensor.to(device=alpha.device))
        if alpha is not None
        else None
    )
    return down_frames, down_alpha, f_dst, indices


def validate_and_trim_vsr_audio(
    audio: Any,
    *,
    expected_frames: int,
    actual_frames: int,
    out_fps: float | int | Fraction,
    preserve_audio: bool = True,
    torch_mod: Any = None,
) -> Any:
    """Validate AUDIO mapping, positive int sample_rate, finite float waveform, positive out_fps, and exact trim."""
    if not preserve_audio or audio is None:
        return None
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    if isinstance(out_fps, bool) or not isinstance(out_fps, (int, float, Fraction)):
        raise ValueError(f"out_fps must be positive, got {out_fps!r}")
    raw_out_fps = float(out_fps)
    if not math.isfinite(raw_out_fps) or raw_out_fps <= 0.0:
        raise ValueError(f"out_fps must be positive, got {out_fps!r}")
    f_fps = _to_exact_fraction(out_fps)
    if f_fps <= 0:
        raise ValueError(f"out_fps must be positive, got {out_fps!r}")
    if not isinstance(audio, Mapping) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("AUDIO input must be a mapping containing 'waveform' and 'sample_rate'")
    sr = audio["sample_rate"]
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError(f"AUDIO sample_rate must be a positive integer (not bool), got {sr!r}")
    waveform = audio["waveform"]
    if not isinstance(waveform, torch_mod.Tensor) or waveform.ndim < 1 or int(waveform.numel()) == 0:
        raise ValueError("AUDIO waveform must be a non-empty torch.Tensor")
    if not bool(waveform.is_floating_point()):
        raise ValueError(f"AUDIO waveform must be a floating-point tensor, got dtype={waveform.dtype}")
    if int(waveform.shape[-1]) <= 0:
        raise ValueError(f"AUDIO waveform has zero samples: shape {tuple(waveform.shape)}")
    if not bool(torch_mod.isfinite(waveform).all().item()):
        raise ValueError("AUDIO waveform contains NaN or Inf values")
    checked = qf_vsr_common.passthrough_vsr_audio(
        {"waveform": waveform, "sample_rate": int(sr)},
        expected_frames=int(expected_frames),
        actual_frames=int(actual_frames),
        validate_mapping=True,
    )
    target_samples = max(1, int(round((Fraction(int(actual_frames), 1) * Fraction(int(sr), 1)) / f_fps)))
    trimmed = checked["waveform"]
    if int(trimmed.shape[-1]) > target_samples:
        trimmed = trimmed[..., :target_samples].contiguous()
    return {"waveform": trimmed, "sample_rate": int(sr)}


def _chunked_resize_bcthw(
    video_bcthw: Any,
    out_h: int,
    out_w: int,
    *,
    mode: str,
    chunk_frames: int,
    torch_mod: Any,
) -> Any:
    """Chunked spatial resize on [1, C, T, H, W] to keep transient memory bounded."""
    b, c, t, h, w = (int(d) for d in video_bcthw.shape)
    if h == int(out_h) and w == int(out_w):
        return video_bcthw
    out = torch_mod.empty((b, c, t, int(out_h), int(out_w)), dtype=torch_mod.float32, device=video_bcthw.device)
    step = max(1, int(chunk_frames))
    for f0 in range(0, t, step):
        f1 = min(t, f0 + step)
        sl = video_bcthw[0, :, f0:f1].permute(1, 0, 2, 3).float()
        resized = torch_mod.nn.functional.interpolate(
            sl,
            size=(int(out_h), int(out_w)),
            mode=mode,
            align_corners=False,
        )
        out[0, :, f0:f1] = resized.permute(1, 0, 2, 3)
    return out


# ── Native C-API Invocation Helpers (VAE / DiT / Latent Upscaler) ────────────


def _torch_to_qf_dtype(dtype: Any, torch_mod: Any) -> int:
    if dtype == torch_mod.float32:
        return int(_qf_capi.QF_DTYPE_FP32)
    if dtype == torch_mod.float16:
        return int(_qf_capi.QF_DTYPE_FP16)
    if dtype == torch_mod.bfloat16:
        return int(_qf_capi.QF_DTYPE_BF16)
    raise ValueError(f"Unsupported Kandinsky SR tensor dtype: {dtype!r}")


def _dtype_elem_size(dtype: Any, torch_mod: Any) -> int:
    itemsize = getattr(dtype, "itemsize", None)
    if isinstance(itemsize, int) and not isinstance(itemsize, bool) and itemsize > 0:
        return itemsize
    empty_fn = getattr(torch_mod, "empty", None)
    if callable(empty_fn):
        try:
            return max(0, int(empty_fn((), dtype=dtype, device="cpu").element_size()))
        except Exception:  # noqa: BLE001
            pass
    return 0


_STATUS_CODE_RE = re.compile(r"\bstatus\s+(\d+)\b")


def _has_explicit_non_oom_status(exc: BaseException) -> bool:
    oom_code = int(getattr(_qf_capi, "QF_ERR_OOM", 3))
    st = getattr(exc, "qf_status", None)
    if isinstance(st, int) and not isinstance(st, bool):
        return st != oom_code
    pat = getattr(_qfe, "_NATIVE_STATUS_RE", None) if _qfe is not None else None
    m_status = (pat if pat is not None else _STATUS_CODE_RE).search(str(exc).lower())
    return m_status is not None and int(m_status.group(1)) != oom_code


def _is_cuda_oom_error(exc: BaseException, torch_mod: Any) -> bool:
    oom_fn = getattr(_qfe, "is_oom_exception", None) if _qfe is not None else None
    if callable(oom_fn):
        if oom_fn(exc):
            return True
        if _has_explicit_non_oom_status(exc):
            return False
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        return oom_cls is not None and isinstance(exc, oom_cls)
    if _has_explicit_non_oom_status(exc):
        return False
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _cuda_empty_cache_safe(torch_mod: Any, device: Any) -> None:
    if getattr(device, "type", None) != "cuda":
        return
    empty_cache = getattr(getattr(torch_mod, "cuda", None), "empty_cache", None)
    if callable(empty_cache):
        try:
            empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _offload_peer_handle_best_effort(lib: Any, peer_ctx: Any, peer_kind: str) -> int:
    """Best-effort synchronous soft-offload of an idle sibling handle (never retires/destroys).

    Reloadable VAE/LU handles use ``0`` (``FullEvict``, preserving host backup slab) on Engine
    ``>= 0.0.31``, whereas DiT (``xfm``) uses ``QF_UINT64_MAX``.
    """
    if peer_ctx is None:
        return 0
    soft_req = 0 if peer_kind in ("vae", "lu") else int(_qf_capi.QF_UINT64_MAX)
    unload_fn = getattr(peer_ctx, "unload_vram", None)
    if callable(unload_fn):
        try:
            return int(unload_fn(soft_req) or 0)
        except Exception as exc:  # noqa: BLE001
            _log.warning("[QuantFunc] Kandinsky SR %s peer unload_vram skipped: %s", peer_kind, exc)
            return 0
    try:
        if peer_kind == "xfm":
            return int(_vabi._release_xfm_workspace_best_effort(lib, peer_ctx) or 0)  # noqa: SLF001
        if peer_kind == "vae":
            return int(_vabi._release_vae_vram_best_effort(lib, peer_ctx, bytes_requested=0) or 0)  # noqa: SLF001
        if peer_kind == "lu":
            return int(
                _vabi._release_handle_vram_best_effort(  # noqa: SLF001
                    lib, peer_ctx, attr_name="handle", fn_name="qf_upscaler_unload_vram", bytes_requested=0
                )
                or 0
            )
    except Exception as exc:  # noqa: BLE001
        _log.warning("[QuantFunc] Kandinsky SR %s peer C-API unload skipped: %s", peer_kind, exc)
    return 0


def _ensure_stage_cuda_headroom(
    lib: Any,
    *,
    peer_ctx: Any,
    peer_kind: str,
    device: Any,
    min_bytes: int,
    torch_mod: Any,
    dit_ctx: Any = None,
    dit_resident_bytes: int | None = None,
    dit_ws_bytes: int = 0,
    vram_budget_mb: int = 0,
    vram_budget_bytes: int = 0,
    extra_peers: Sequence[tuple[Any, str]] = (),
    did_empty_cache_out: list[bool] | None = None,
) -> bool:
    """Ensure PyTorch CUDA staging headroom & DiT/peer coexistence (single shared probe)."""
    return _vabi.ensure_stage_cuda_headroom(
        lib,
        peer_ctx=peer_ctx,
        peer_kind=peer_kind,
        device=device,
        min_bytes=min_bytes,
        torch_mod=torch_mod,
        dit_ctx=dit_ctx,
        dit_resident_bytes=dit_resident_bytes,
        dit_ws_bytes=dit_ws_bytes,
        vram_budget_mb=vram_budget_mb,
        vram_budget_bytes=vram_budget_bytes,
        extra_peers=extra_peers,
        offload_peer_fn=_offload_peer_handle_best_effort,
        empty_cache_fn=_cuda_empty_cache_safe,
        did_empty_cache_out=did_empty_cache_out,
    )


def _run_with_cuda_oom_recovery(
    op: Callable[[], Any],
    *,
    lib: Any,
    peers: Sequence[tuple[Any, str]],
    device: Any,
    torch_mod: Any,
    cpu_fallback: Callable[[], Any] | None = None,
) -> Any:
    """Run a PyTorch CUDA staging or elementwise op with 1-shot sibling-offload OOM recovery."""
    try:
        return op()
    except Exception as exc:
        if getattr(device, "type", None) != "cuda" or not _is_cuda_oom_error(exc, torch_mod):
            raise
    for p_ctx, p_kind in peers:
        if p_ctx is not None:
            _offload_peer_handle_best_effort(lib, p_ctx, p_kind)
    _cuda_empty_cache_safe(torch_mod, device)
    try:
        return op()
    except Exception as retry_exc:
        if cpu_fallback is not None and _is_cuda_oom_error(retry_exc, torch_mod):
            return cpu_fallback()
        raise


def _native_vae_encode(
    lib: Any,
    vae_ctx: Any,
    pixels_bcthw: Any,
    *,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    act_dtype: Any,
    step_device: Any,
    torch_mod: Any,
    peer_ctx: Any = None,
    peer_kind: str = "xfm",
) -> Any:
    """Invoke qf_vae_encode with QF_VAE_COLOR_RGB_01 and APPLY_LATENT_NORM=0 (Python scales)."""
    if vae_ctx is None:
        raise RuntimeError("Kandinsky SR native VAE encode requires a live vae_ctx")
    b, c_px, t_px, h_px, w_px = (int(d) for d in pixels_bcthw.shape)
    elem_sz = _dtype_elem_size(act_dtype, torch_mod)
    min_bytes = (b * c_px * t_px * h_px * w_px + b * int(c_lat) * int(t_lat) * int(h_lat) * int(w_lat)) * elem_sz
    _ensure_stage_cuda_headroom(
        lib,
        peer_ctx=peer_ctx,
        peer_kind=peer_kind,
        device=step_device,
        min_bytes=min_bytes,
        torch_mod=torch_mod,
    )

    def _stage_encode_io() -> tuple[Any, Any]:
        px_buf = pixels_bcthw.to(device=step_device, dtype=act_dtype).contiguous()
        lat_buf = torch_mod.zeros((b, int(c_lat), int(t_lat), int(h_lat), int(w_lat)), dtype=act_dtype, device=step_device)
        return px_buf, lat_buf

    px, enc_lat = _run_with_cuda_oom_recovery(
        _stage_encode_io,
        lib=lib,
        peers=((peer_ctx, peer_kind),) if peer_ctx is not None else (),
        device=step_device,
        torch_mod=torch_mod,
    )
    vae_ctx = qf_vsr_common.ensure_vsr_handle(vae_ctx)
    qf_dt = _torch_to_qf_dtype(act_dtype, torch_mod)
    new_ep = getattr(vae_ctx, "new_encode_params", None)
    def_ep = getattr(lib, "qf_default_vae_encode_params", None)
    if callable(new_ep):
        ep = new_ep()
    elif callable(def_ep):
        ep = def_ep()
    else:
        ep = _qf_capi.QFVaeEncodeParams()
    ep.struct_size = _cabi.sizeof(_qf_capi.QFVaeEncodeParams)
    ep.pixels_in = int(px.data_ptr())
    ep.dims = _vabi._DIM5(b, c_px, t_px, h_px, w_px)
    ep.pixels_dtype = qf_dt
    ep.out_dtype = qf_dt
    ep.in_layout = int(_qf_capi.QF_VAE_LAYOUT_BCTHW)
    ep.color_space = int(_qf_capi.QF_VAE_COLOR_RGB_01)
    # APPLY_LATENT_NORM is intentionally 0 so Python applies the exact single-source scaling/shift.
    flags = 0
    if getattr(px.device, "type", None) == "cpu":
        flags |= int(_qfe._QF_VAE_ENC_FLAG_PIXELS_IS_HOST)  # noqa: SLF001
    if getattr(enc_lat.device, "type", None) == "cpu":
        flags |= int(_qfe._QF_VAE_ENC_FLAG_OUTPUT_IS_HOST)  # noqa: SLF001
    ep.flags = flags
    if hasattr(ep, "producer_stream"):
        ep.producer_stream = qf_vsr_common._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001
    ep.latent_out = int(enc_lat.data_ptr())
    ep.latent_out_capacity = int(enc_lat.numel()) * int(enc_lat.element_size())

    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    if vae_ptr is None:
        raise RuntimeError("Kandinsky SR native VAE encode requires a live vae_ctx")
    if callable(getattr(vae_ctx, "encode", None)) and _qfe.has_native_vae_encode_api(lib):
        vae_ctx.encode(ep)
    else:
        enc_fn = getattr(lib, "qf_vae_encode", None)
        if not callable(enc_fn):
            raise RuntimeError("QuantFunc engine library is missing qf_vae_encode")
        vae_tgt, vae_guarded = _vabi._begin_handle_native_call(
            vae_ctx,
            missing_msg="Kandinsky SR native VAE encode requires a live vae_ctx",
        )
        try:
            st = int(enc_fn(vae_ptr, _cabi.byref(ep)))
            if st != _qf_capi.QF_OK:
                raise RuntimeError(qf_vsr_common._format_capi_error(lib, "qf_vae_encode", st))  # noqa: SLF001
        finally:
            _vabi._end_handle_native_call(vae_tgt, vae_guarded)
    del px
    return enc_lat


def _native_vae_decode(
    lib: Any,
    vae_ctx: Any,
    latent_bcthw: Any,
    *,
    out_t: int,
    out_h: int,
    out_w: int,
    pixel_channels: int,
    act_dtype: Any,
    step_device: Any,
    torch_mod: Any,
    peer_ctx: Any = None,
    peer_kind: str = "xfm",
) -> Any:
    """Invoke qf_vae_decode with QF_VAE_COLOR_RGB_01 and APPLY_LATENT_DENORM=0, returning [1, C, T, H, W]."""
    if vae_ctx is None:
        raise RuntimeError("Kandinsky SR native VAE decode requires a live vae_ctx")
    b, c_lat, t_lat, h_lat, w_lat = (int(d) for d in latent_bcthw.shape)
    elem_sz = _dtype_elem_size(act_dtype, torch_mod)
    min_bytes = (
        b * c_lat * t_lat * h_lat * w_lat + b * int(out_t) * int(out_h) * int(out_w) * int(pixel_channels)
    ) * elem_sz
    _ensure_stage_cuda_headroom(
        lib,
        peer_ctx=peer_ctx,
        peer_kind=peer_kind,
        device=step_device,
        min_bytes=min_bytes,
        torch_mod=torch_mod,
    )

    def _stage_decode_io() -> tuple[Any, Any]:
        lat_buf = latent_bcthw.to(device=step_device, dtype=act_dtype).contiguous()
        px_buf = torch_mod.zeros(
            (b, int(out_t), int(out_h), int(out_w), int(pixel_channels)),
            dtype=act_dtype,
            device=step_device,
        )
        return lat_buf, px_buf

    peers = ((peer_ctx, peer_kind),) if peer_ctx is not None else ()
    lat, out_px = _run_with_cuda_oom_recovery(
        _stage_decode_io,
        lib=lib,
        peers=peers,
        device=step_device,
        torch_mod=torch_mod,
    )
    vae_ctx = qf_vsr_common.ensure_vsr_handle(vae_ctx)
    qf_dt = _torch_to_qf_dtype(act_dtype, torch_mod)
    new_dp = getattr(vae_ctx, "new_decode_params", None)
    def_dp = getattr(lib, "qf_default_vae_decode_params", None)
    if callable(new_dp):
        dp = new_dp()
    elif callable(def_dp):
        dp = def_dp()
    else:
        dp = _qf_capi.QFVaeDecodeParams()
    dp.struct_size = _cabi.sizeof(_qf_capi.QFVaeDecodeParams)
    dp.latent_in = int(lat.data_ptr())
    dp.pixels_out = int(out_px.data_ptr())
    dp.pixels_out_capacity = int(out_px.numel()) * int(out_px.element_size())
    dp.dims = _vabi._DIM5(b, c_lat, t_lat, h_lat, w_lat)
    dp.latent_dtype = qf_dt
    dp.out_dtype = qf_dt
    dp.out_layout = int(_qf_capi.QF_VAE_LAYOUT_BTHWC)
    dp.color_space = int(_qf_capi.QF_VAE_COLOR_RGB_01)
    # APPLY_LATENT_DENORM is intentionally 0 so Python applies the exact single-source scaling/shift.
    flags = 0
    if getattr(lat.device, "type", None) == "cpu":
        flags |= int(_qf_capi.QF_VAE_FLAG_LATENT_IS_HOST)
    if getattr(out_px.device, "type", None) == "cpu":
        flags |= int(_qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST)
    dp.flags = flags
    if hasattr(dp, "producer_stream"):
        dp.producer_stream = qf_vsr_common._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001

    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    if vae_ptr is None:
        raise RuntimeError("Kandinsky SR native VAE decode requires a live vae_ctx")
    if callable(getattr(vae_ctx, "decode", None)) and _qfe.has_native_vae_api(lib):
        vae_ctx.decode(dp)
    else:
        dec_fn = getattr(lib, "qf_vae_decode", None)
        if not callable(dec_fn):
            raise RuntimeError("QuantFunc engine library is missing qf_vae_decode")
        vae_tgt, vae_guarded = _vabi._begin_handle_native_call(
            vae_ctx,
            missing_msg="Kandinsky SR native VAE decode requires a live vae_ctx",
        )
        try:
            st = int(dec_fn(vae_ptr, _cabi.byref(dp)))
            if st != _qf_capi.QF_OK:
                raise RuntimeError(qf_vsr_common._format_capi_error(lib, "qf_vae_decode", st))  # noqa: SLF001
        finally:
            _vabi._end_handle_native_call(vae_tgt, vae_guarded)
    del lat
    return _run_with_cuda_oom_recovery(
        lambda: out_px.float().clamp(0.0, 1.0).permute(0, 4, 1, 2, 3).contiguous(),
        lib=lib,
        peers=peers,
        device=getattr(out_px, "device", step_device),
        torch_mod=torch_mod,
        cpu_fallback=lambda: out_px.cpu().float().clamp(0.0, 1.0).permute(0, 4, 1, 2, 3).contiguous(),
    )


def _native_dit_session_steps(
    lib: Any,
    xfm_ctx: Any,
    *,
    num_frames_lat: int,
    height_lat: int,
    width_lat: int,
    spatial_scale: int,
    temporal_scale: int,
    num_steps: int,
    act_dtype: Any,
    step_device: Any,
    step_callback: Callable[[Any], Any],
    torch_mod: Any,
    peer_ctx: Any = None,
    peer_kind: str = "vae",
    in_channels: int = 0,
    out_channels: int = 0,
) -> Any:
    """Open a Text-Free session using Engine pixel-unit dims (width, height, num_frames; zero 'sparse')."""
    if xfm_ctx is None:
        raise RuntimeError("Kandinsky SR native DiT step requires a live xfm_ctx")
    elem_sz = _dtype_elem_size(act_dtype, torch_mod)
    io_ch = max(1, int(in_channels) + int(out_channels))
    min_dit_bytes = int(num_frames_lat) * int(height_lat) * int(width_lat) * io_ch * elem_sz
    # Check headroom & DiT/peer coexistence strictly before session begin (single probe,
    # never mid-DiT-session so >95% occupancy holds).
    dit_ws_b = max(0, int(getattr(xfm_ctx, "capacity_bytes", 0) or 0))
    dit_vb_b = max(0, int(getattr(xfm_ctx, "vram_budget_bytes", 0) or 0))
    extra_lu_peers: list[tuple[Any, str]] = []
    if getattr(step_device, "type", None) == "cuda":
        dev_i = getattr(step_device, "index", None)
        active_lu_devs = active_upscaler_cuda_device_indices()
        if active_lu_devs and (dev_i is None or int(dev_i) in active_lu_devs):
            eff_lu_dev = int(dev_i) if isinstance(dev_i, int) and not isinstance(dev_i, bool) else next(iter(active_lu_devs))

            class _PoolLuPeer:
                device_id = eff_lu_dev

                @staticmethod
                def resident_vram_bytes() -> int | None:
                    return upscaler_cache_resident_vram_bytes(device_id=eff_lu_dev)

                @staticmethod
                def unload_vram(_req: int = 0) -> int:
                    return unload_upscaler_cache_vram(device_id=eff_lu_dev)

            extra_lu_peers.append((_PoolLuPeer(), "lu"))

    did_ec: list[bool] = [False]
    _ensure_stage_cuda_headroom(
        lib,
        peer_ctx=peer_ctx,
        peer_kind=peer_kind,
        device=step_device,
        min_bytes=min_dit_bytes,
        torch_mod=torch_mod,
        dit_ctx=xfm_ctx,
        dit_ws_bytes=dit_ws_b,
        vram_budget_bytes=dit_vb_b,
        extra_peers=extra_lu_peers,
        did_empty_cache_out=did_ec,
    )
    # Flush residual PyTorch CUDA caching-allocator blocks from preceding VAE/LU stages
    # before qf_xfm_session_begin only if _ensure_stage_cuda_headroom did not already flush.
    if not did_ec[0] and getattr(getattr(torch_mod, "cuda", None), "is_available", lambda: False)():
        _cuda_empty_cache_safe(torch_mod, step_device)
    xfm_ctx = qf_vsr_common.ensure_vsr_handle(xfm_ctx)
    xfm_ptr = getattr(xfm_ctx, "xfm", xfm_ctx)
    if xfm_ptr is None:
        raise RuntimeError("Kandinsky SR native DiT step requires a live xfm_ctx")
    def_bp = getattr(lib, "qf_default_session_begin_params", None)
    bp = def_bp() if callable(def_bp) else _qf_capi.QFSessionBeginParams()
    bp.struct_size = _cabi.sizeof(_qf_capi.QFSessionBeginParams)
    bp.width = int(width_lat) * int(spatial_scale)
    bp.height = int(height_lat) * int(spatial_scale)
    bp.num_steps = int(num_steps)
    bp.max_context_dims = _DIM3(0, 0, 0)
    bp.cond_dtype = _torch_to_qf_dtype(act_dtype, torch_mod)
    if hasattr(bp, "producer_stream"):
        bp.producer_stream = qf_vsr_common._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001
    # Session begin contract: pixel-unit width/height/frame count.
    num_frames_px = (int(num_frames_lat) - 1) * int(temporal_scale) + 1
    opts_bytes = json.dumps({"num_frames": int(num_frames_px)}, sort_keys=True).encode("utf-8")
    bp._opts_bytes = opts_bytes
    bp.options_json = opts_bytes

    xfm_tgt, xfm_guarded = _vabi._begin_handle_native_call(
        xfm_ctx,
        missing_msg="Kandinsky SR native DiT step requires a live xfm_ctx",
    )
    sess = _cabi.c_void_p()
    sess_opened = False
    try:
        st_beg = int(lib.qf_xfm_session_begin(xfm_ptr, _cabi.byref(bp), _cabi.byref(sess)))
        if st_beg != _qf_capi.QF_OK or not sess.value:
            raise RuntimeError(qf_vsr_common._format_capi_error(lib, "qf_xfm_session_begin", st_beg))  # noqa: SLF001
        sess_opened = True
        _vabi._set_handle_session(xfm_tgt, sess.value)
        return step_callback(sess)
    finally:
        if sess_opened:
            end_fn = getattr(lib, "qf_xfm_session_end", None)
            if callable(end_fn):
                try:
                    end_fn(sess)
                except Exception:  # noqa: BLE001
                    pass
            _vabi._set_handle_session(xfm_tgt, None)
        _vabi._end_handle_native_call(xfm_tgt, xfm_guarded)


def _native_dit_step_once(
    lib: Any,
    sess: Any,
    latent_bcthw: Any,
    *,
    out_channels: int,
    sigma: float,
    step_index: int,
    total_steps: int,
    act_dtype: Any,
    step_device: Any,
    torch_mod: Any,
    peer_ctx: Any = None,
    peer_kind: str = "vae",
) -> Any:
    """Invoke qf_xfm_step on B==1 [1, C_in, T, H, W] returning [1, out_channels, T, H, W]."""
    b, c_in, t_lat, h_lat, w_lat = (int(d) for d in latent_bcthw.shape)
    if b != 1:
        raise ValueError(f"Kandinsky SR qf_xfm_step requires B==1, got B={b}")

    def _stage_dit_io() -> tuple[Any, Any]:
        lat_buf = latent_bcthw.to(device=step_device, dtype=act_dtype).contiguous()
        vel_buf = torch_mod.zeros((1, int(out_channels), t_lat, h_lat, w_lat), dtype=act_dtype, device=step_device)
        return lat_buf, vel_buf

    lat, out_buf = _run_with_cuda_oom_recovery(
        _stage_dit_io,
        lib=lib,
        peers=((peer_ctx, peer_kind),) if peer_ctx is not None else (),
        device=step_device,
        torch_mod=torch_mod,
    )
    def_sp = getattr(lib, "qf_default_step_params", None)
    sp = def_sp() if callable(def_sp) else _qf_capi.QFStepParams()
    sp.struct_size = _cabi.sizeof(_qf_capi.QFStepParams)
    sp.latent_in = int(lat.data_ptr())
    sp.velocity_out = int(out_buf.data_ptr())
    sp.velocity_out_capacity = int(out_buf.numel()) * int(out_buf.element_size())
    sp.dims = _vabi._DIM5(1, c_in, t_lat, h_lat, w_lat)
    sp.dtype = _torch_to_qf_dtype(act_dtype, torch_mod)
    sp.sigma = float(sigma)
    sp.step_index = int(step_index)
    sp.total_steps = int(total_steps)
    sp.context = None
    sp.context_dims = _DIM3(0, 0, 0)
    sp.context_dtype = sp.dtype
    if hasattr(sp, "producer_stream"):
        sp.producer_stream = qf_vsr_common._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001
    st = int(lib.qf_xfm_step(sess, _cabi.byref(sp)))
    if st != _qf_capi.QF_OK:
        raise RuntimeError(qf_vsr_common._format_capi_error(lib, "qf_xfm_step", st))  # noqa: SLF001
    return out_buf


def build_lu_create_config(
    *,
    offload_mode: str,
    vram_budget_mb: int,
    parallel_payload: Mapping[str, Any] | None = None,
    license_path: str | None = None,
) -> dict[str, Any]:
    """Build strict allowlisted config_json for Kandinsky3D LU (target_scale='auto', zero DiT keys)."""
    cfg: dict[str, Any] = {
        "offload_mode": str(offload_mode),
        "vram_budget_mb": int(vram_budget_mb),
        "target_scale": _AUTO_CHOICE,
    }
    if parallel_payload is not None:
        cfg["parallel"] = dict(parallel_payload)
    if license_path:
        cfg["license_path"] = str(license_path)
    clean = {k: v for k, v in cfg.items() if k in _LU_CREATE_CONFIG_ALLOWLIST}
    return clean


def run_kandinsky_latent_upscaler(
    lib: Any,
    *,
    lu_path: str,
    available_scales: frozenset[int],
    latent_tile: Any,
    tiling_scale: int,
    target_latent_t: int,
    target_latent_h: int,
    target_latent_w: int,
    device_id: int,
    lu_create_config: Mapping[str, Any],
    api_key_override: str | None = None,
    out_buffer: Any | None = None,
    manifest: Mapping[str, Any] | None = None,
    torch_mod: Any = None,
    peer_ctxs: Sequence[tuple[Any, str]] = (),
) -> Any:
    """Run Kandinsky 3D Latent Upscaler via isolated pool with strict branch/shape/capacity guards."""
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    mf = manifest if isinstance(manifest, Mapping) else _vsr_manifest()
    vcfg = mf["vsr_config"]
    expected_c = int(vcfg["latent_channels"])
    if int(tiling_scale) not in available_scales:
        raise ValueError(
            f"Requested {tiling_scale}x scale is unavailable in latent upscaler checkpoint "
            f"(available scales: {sorted(available_scales)})"
        )
    if latent_tile.ndim != 5:
        raise ValueError(f"Latent upscaler input must be 5D [1, {expected_c}, T, H, W], got {tuple(latent_tile.shape)}")
    b, c, t_in, h_in, w_in = (int(d) for d in latent_tile.shape)
    if b != 1 or c != expected_c or t_in < 1 or h_in < 1 or w_in < 1:
        raise ValueError(
            f"Invalid latent upscaler in_dims {(b, c, t_in, h_in, w_in)}; expected B==1, C=={expected_c}, T/H/W>=1"
        )
    if int(target_latent_t) != t_in:
        raise ValueError(
            f"Latent upscaler target_latent_t={target_latent_t} must match input T={t_in}"
        )
    exp_h = h_in * int(tiling_scale)
    exp_w = w_in * int(tiling_scale)
    if int(target_latent_h) != exp_h or int(target_latent_w) != exp_w:
        raise ValueError(
            f"Latent upscaler target ({target_latent_h}, {target_latent_w}) != expected ({exp_h}, {exp_w})"
        )
    req_shape = (1, expected_c, t_in, exp_h, exp_w)
    req_bytes = int(exp_h) * int(exp_w) * int(t_in) * int(expected_c) * int(latent_tile.element_size())
    in_bytes = int(latent_tile.numel()) * int(latent_tile.element_size())
    if out_buffer is None:
        for p_ctx, p_kind in peer_ctxs:
            _ensure_stage_cuda_headroom(
                lib,
                peer_ctx=p_ctx,
                peer_kind=p_kind,
                device=latent_tile.device,
                min_bytes=in_bytes + req_bytes,
                torch_mod=torch_mod,
            )

        def _stage_lu_io() -> tuple[Any, Any]:
            lc = latent_tile.contiguous()
            ob = torch_mod.zeros(req_shape, dtype=lc.dtype, device=lc.device)
            return lc, ob

        lat_c, out_buf = _run_with_cuda_oom_recovery(
            _stage_lu_io,
            lib=lib,
            peers=peer_ctxs,
            device=latent_tile.device,
            torch_mod=torch_mod,
        )
    else:
        lat_c = _run_with_cuda_oom_recovery(
            lambda: latent_tile.contiguous(),
            lib=lib,
            peers=peer_ctxs,
            device=latent_tile.device,
            torch_mod=torch_mod,
        )
        if not isinstance(out_buffer, torch_mod.Tensor):
            raise ValueError(f"Latent upscaler out_buffer must be a torch.Tensor, got {type(out_buffer).__name__}")
        if not bool(out_buffer.is_contiguous()):
            raise ValueError("Latent upscaler out_buffer must be contiguous")
        if out_buffer.dtype != lat_c.dtype:
            raise ValueError(
                f"Latent upscaler out_buffer dtype {out_buffer.dtype} != input dtype {lat_c.dtype}"
            )
        if out_buffer.device != lat_c.device:
            raise ValueError(
                f"Latent upscaler out_buffer device {out_buffer.device} != input device {lat_c.device}"
            )
        if tuple(int(d) for d in out_buffer.shape) != req_shape:
            raise ValueError(
                f"Latent upscaler out_buffer shape {tuple(out_buffer.shape)} != required {req_shape}"
            )
        out_buf = out_buffer
    out_cap = int(out_buf.numel()) * int(out_buf.element_size())
    if out_cap < req_bytes:
        raise ValueError(
            f"Latent upscaler output buffer capacity {out_cap} bytes < required {req_bytes} bytes"
        )

    entry = _KANDINSKY_UPSCALER_POOL.acquire_isolated(
        lib,
        model_path=lu_path,
        device_id=int(device_id),
        config_json=lu_create_config,
        api_key_override=api_key_override,
    )
    failed = False
    try:
        with entry.lock:
            def_rp = getattr(lib, "qf_default_upscaler_run_params", None)
            rp = def_rp() if callable(def_rp) else _qf_capi.QFUpscalerRunParams()
            rp.struct_size = _cabi.sizeof(_qf_capi.QFUpscalerRunParams)
            rp.latent_in = int(lat_c.data_ptr())
            rp.latent_in_bytes = int(lat_c.numel()) * int(lat_c.element_size())
            rp.latent_out = int(out_buf.data_ptr())
            rp.latent_out_capacity = out_cap
            rp.in_dims = _vabi._DIM5(b, c, t_in, h_in, w_in)
            rp.target_latent_t = int(t_in)
            rp.target_latent_h = int(exp_h)
            rp.target_latent_w = int(exp_w)
            qf_dt = _torch_to_qf_dtype(lat_c.dtype, torch_mod)
            rp.in_dtype = qf_dt
            rp.out_dtype = qf_dt
            u_flags = 0
            if getattr(lat_c.device, "type", None) == "cpu":
                u_flags |= int(_qf_capi.QF_UPSCALER_FLAG_INPUT_IS_HOST)
            if getattr(out_buf.device, "type", None) == "cpu":
                u_flags |= int(_qf_capi.QF_UPSCALER_FLAG_OUTPUT_IS_HOST)
            rp.flags = u_flags
            if hasattr(rp, "producer_stream"):
                rp.producer_stream = qf_vsr_common._cuda_stream_ptr(lat_c.device, torch_mod)  # noqa: SLF001
            run_fn = getattr(lib, "qf_upscaler_run", None)
            if not callable(run_fn):
                raise RuntimeError("QuantFunc engine library is missing qf_upscaler_run")
            st = int(run_fn(entry.handle, _cabi.byref(rp)))
            if st != _qf_capi.QF_OK:
                raise RuntimeError(qf_vsr_common._format_capi_error(lib, "qf_upscaler_run", st))  # noqa: SLF001
            return out_buf
    except BaseException:
        failed = True
        raise
    finally:
        _KANDINSKY_UPSCALER_POOL.release(entry, invalidate=failed, poison=failed)


# ── End-to-End Execution Engines (ImageSR 2.0 & Video SR 2.0) ────────────────


def _run_imagesr_color_fix(
    sr_hwc: Any,
    ref_hwc: Any,
    *,
    color_mode: str,
    vcfg: Mapping[str, Any],
    lib: Any,
    vae_ctx: Any,
    xfm_ctx: Any,
    peer_xfm: Any,
    peer_vae: Any,
    torch_mod: Any,
) -> Any:
    """Run ImageSR color_fix with pre-stage CUDA headroom check, sibling offload, and CPU fallback."""
    lum_w = float(vcfg["default_luminance_weight"])
    fid_blend = float(vcfg["default_fidelity_blend"])
    wav_levels = int(vcfg["default_wavelet_levels"])
    lim = qf_vsr_common.vsr_limits()
    cf_h, cf_w, cf_c = int(sr_hwc.shape[1]), int(sr_hwc.shape[2]), int(sr_hwc.shape[3])
    cf_use_native = (
        (lib is not None)
        and _vabi.has_vsr_capi(lib)
        and (cf_h * cf_w * cf_c <= lim.color_fix_max_elements)
        and (min(cf_h, cf_w) >= int(lim.color_fix_strict_native_min_dim))
    )
    raw_vae = getattr(vae_ctx, "vae", vae_ctx) if vae_ctx is not None else None
    raw_xfm = getattr(xfm_ctx, "xfm", xfm_ctx) if xfm_ctx is not None else None
    if cf_use_native and (raw_vae is not None or raw_xfm is not None):
        cf_active_ctx = vae_ctx if raw_vae is not None else xfm_ctx
        cf_device = _vabi._resolve_vsr_step_device(  # noqa: SLF001
            lib,
            cf_active_ctx,
            sr_hwc.device,
            torch_mod,
            allow_cpu_fallback=True,
        )
        if raw_vae is not None:
            cf_peer_ctx, cf_peer_kind = peer_xfm, "xfm"
        else:
            cf_peer_ctx, cf_peer_kind = peer_vae, "vae"
        if cf_peer_ctx is cf_active_ctx:
            cf_peer_ctx = None
        cf_peers: tuple[tuple[Any, str], ...] = (
            ((cf_peer_ctx, cf_peer_kind),) if cf_peer_ctx is not None else ()
        )
    else:
        cf_device = sr_hwc.device
        cf_peers = (
            ()
            if cf_use_native
            else tuple((p_ctx, p_kind) for p_ctx, p_kind in ((peer_xfm, "xfm"), (peer_vae, "vae")) if p_ctx is not None)
        )
        cf_peer_ctx, cf_peer_kind = cf_peers[0] if cf_peers else (None, "xfm")

    cf_min_bytes = (
        int(sr_hwc.numel()) * int(sr_hwc.element_size())
        + int(ref_hwc.numel()) * int(ref_hwc.element_size())
    )
    _ensure_stage_cuda_headroom(
        lib,
        peer_ctx=cf_peer_ctx,
        peer_kind=cf_peer_kind,
        device=cf_device,
        min_bytes=cf_min_bytes,
        torch_mod=torch_mod,
    )
    return _run_with_cuda_oom_recovery(
        lambda: qf_vsr_common.apply_vsr_color_fix_streaming(
            sr_hwc,
            ref_hwc,
            mode=color_mode,
            luminance_weight=lum_w,
            fidelity_blend=fid_blend,
            wavelet_levels=wav_levels,
            lib=lib,
            vae_ctx=vae_ctx,
            xfm_ctx=xfm_ctx,
            torch_mod=torch_mod,
            strict_dilations=True,
        ),
        lib=lib,
        peers=cf_peers,
        device=cf_device,
        torch_mod=torch_mod,
        cpu_fallback=lambda: qf_vsr_common.apply_vsr_color_fix_streaming(
            sr_hwc.cpu(),
            ref_hwc.cpu(),
            mode=color_mode,
            luminance_weight=lum_w,
            fidelity_blend=fid_blend,
            wavelet_levels=wav_levels,
            lib=None,
            vae_ctx=None,
            xfm_ctx=None,
            torch_mod=torch_mod,
            strict_dilations=True,
        ),
    )


def _run_imagesr_sample(
    sample_nchw: Any,
    *,
    pipe: Mapping[str, Any],
    factor: int,
    timestep: float,
    tile_size: int,
    tile_overlap: int,
    color_mode: str,
    torch_mod: Any,
) -> Any:
    """Execute ImageSR 2.0 (Base 4B or Flash 2B) for a single sample [1, 3, H, W] in [0, 1]."""
    mf = pipe["manifest"]
    vcfg = mf["vsr_config"]
    variant = str(pipe["variant"])
    spatial_scale = int(vcfg["spatial_scale"])
    align = int(vcfg["align_multiple"])
    c_lat = int(vcfg["latent_channels"])
    pixel_ch = int(vcfg["pixel_channels"])
    vae_scale = float(vcfg["vae_scaling_factor"])
    vae_shift = float(vcfg["vae_shift_factor"])
    lib = pipe.get("_lib")
    xfm_ctx = pipe.get("_xfm_ctx")
    vae_ctx = pipe.get("_vae_ctx")
    runner = pipe.get("_runner")

    in_h, in_w = int(sample_nchw.shape[-2]), int(sample_nchw.shape[-1])
    out_h = in_h * factor
    out_w = in_w * factor

    primary_dev = int(pipe.get("primary_device_id", 0))
    vae_dev = int(pipe.get("vae_device_id", primary_dev))
    has_cuda = bool(getattr(torch_mod.cuda, "is_available", lambda: False)())
    if runner is not None:
        step_device = sample_nchw.device
        vae_device = sample_nchw.device
        act_dtype = torch_mod.float32
    else:
        step_device = qf_vsr_common._make_cuda_device(torch_mod, primary_dev) if has_cuda else torch_mod.device("cpu")  # noqa: SLF001
        vae_device = qf_vsr_common._make_cuda_device(torch_mod, vae_dev) if has_cuda else torch_mod.device("cpu")  # noqa: SLF001
        # Keep ImageSR stage boundary I/O (input RGB, VAE encode out, DiT in/velocity out,
        # VAE decode in/out) in FP32 matching the Python SDK, eliminating 5x 7-bit BF16
        # boundary truncations (-2.2 dB PSNR); internal engine kernels keep native precision.
        act_dtype = torch_mod.float32

    same_vae_dit_dev = vae_device == step_device
    peer_xfm = xfm_ctx if same_vae_dit_dev else None
    peer_vae = vae_ctx if same_vae_dit_dev else None

    def _encode_2d(px_nchw: Any) -> Any:
        px_5d = px_nchw.unsqueeze(2)
        h_px, w_px = int(px_nchw.shape[-2]), int(px_nchw.shape[-1])
        h_l, w_l = h_px // spatial_scale, w_px // spatial_scale
        if runner is not None:
            z_raw = runner("encode", px_5d, c_lat=c_lat, h_lat=h_l, w_lat=w_l)
        else:
            z_raw = _native_vae_encode(
                lib,
                vae_ctx,
                px_5d,
                c_lat=c_lat,
                t_lat=1,
                h_lat=h_l,
                w_lat=w_l,
                act_dtype=act_dtype,
                step_device=vae_device,
                torch_mod=torch_mod,
                peer_ctx=peer_xfm,
                peer_kind="xfm",
            )
        z_dev = getattr(z_raw, "device", vae_device)
        z_peers = ((xfm_ctx, "xfm"),) if (xfm_ctx is not None and z_dev == step_device) else ()
        return _run_with_cuda_oom_recovery(
            lambda: (z_raw.float() - vae_shift) * vae_scale,
            lib=lib,
            peers=z_peers,
            device=z_dev,
            torch_mod=torch_mod,
            cpu_fallback=lambda: (z_raw.cpu().float() - vae_shift) * vae_scale,
        )

    def _decode_2d(z_5d: Any) -> Any:
        z_dev = getattr(z_5d, "device", vae_device)
        z_peers = ((xfm_ctx, "xfm"),) if (xfm_ctx is not None and z_dev == step_device) else ()
        z_unscaled = _run_with_cuda_oom_recovery(
            lambda: (z_5d.float() / vae_scale) + vae_shift,
            lib=lib,
            peers=z_peers,
            device=z_dev,
            torch_mod=torch_mod,
            cpu_fallback=lambda: (z_5d.cpu().float() / vae_scale) + vae_shift,
        )
        h_l, w_l = int(z_5d.shape[-2]), int(z_5d.shape[-1])
        h_px, w_px = h_l * spatial_scale, w_l * spatial_scale
        if runner is not None:
            px_5d = runner("decode", z_unscaled, out_h=h_px, out_w=w_px)
        else:
            px_5d = _native_vae_decode(
                lib,
                vae_ctx,
                z_unscaled,
                out_t=1,
                out_h=h_px,
                out_w=w_px,
                pixel_channels=pixel_ch,
                act_dtype=act_dtype,
                step_device=vae_device,
                torch_mod=torch_mod,
                peer_ctx=peer_xfm,
                peer_kind="xfm",
            )
        return px_5d[:, :, 0]

    def _step_dit(z_lq: Any, *, step_index: int = 0, total_steps: int = 1, sess: Any = None) -> Any:
        if int(z_lq.shape[0]) != 1:
            raise ValueError(f"ImageSR DiT requires B==1, got B={int(z_lq.shape[0])}")
        s_idx = int(step_index)
        t_steps = max(1, int(total_steps))
        if s_idx < 0 or s_idx >= t_steps:
            raise ValueError(f"ImageSR DiT step_index={s_idx} out of bounds for total_steps={t_steps}")
        if runner is not None:
            v_pred = runner("dit_step", z_lq, sigma=timestep, step_index=s_idx, total_steps=t_steps)
        elif sess is not None:
            v_pred = _native_dit_step_once(
                lib,
                sess,
                z_lq,
                out_channels=c_lat,
                sigma=timestep,
                step_index=s_idx,
                total_steps=t_steps,
                act_dtype=act_dtype,
                step_device=step_device,
                torch_mod=torch_mod,
                peer_ctx=peer_vae,
                peer_kind="vae",
            )
        else:
            h_l, w_l = int(z_lq.shape[-2]), int(z_lq.shape[-1])
            v_pred = _native_dit_session_steps(
                lib,
                xfm_ctx,
                num_frames_lat=1,
                height_lat=h_l,
                width_lat=w_l,
                spatial_scale=spatial_scale,
                temporal_scale=int(vcfg["temporal_scale"]),
                num_steps=t_steps,
                act_dtype=act_dtype,
                step_device=step_device,
                peer_ctx=peer_vae,
                peer_kind="vae",
                in_channels=c_lat,
                out_channels=c_lat,
                step_callback=lambda s: _native_dit_step_once(
                    lib,
                    s,
                    z_lq,
                    out_channels=c_lat,
                    sigma=timestep,
                    step_index=s_idx,
                    total_steps=t_steps,
                    act_dtype=act_dtype,
                    step_device=step_device,
                    torch_mod=torch_mod,
                    peer_ctx=peer_vae,
                    peer_kind="vae",
                ),
                torch_mod=torch_mod,
            )
        return _run_with_cuda_oom_recovery(
            lambda: z_lq.to(device=v_pred.device, dtype=torch_mod.float32) - float(timestep) * v_pred.float(),
            lib=lib,
            peers=(),
            device=getattr(v_pred, "device", step_device),
            torch_mod=torch_mod,
            cpu_fallback=lambda: z_lq.to(device="cpu", dtype=torch_mod.float32) - float(timestep) * v_pred.cpu().float(),
        )

    ref_hr = None
    if (variant == "flash_2b") or (color_mode != _NONE_CHOICE):
        ref_hr = sample_nchw.float()
        if factor != 1:
            ref_hr = torch_mod.nn.functional.interpolate(
                ref_hr,
                size=(out_h, out_w),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)

    overlap_frac = float(tile_overlap) / float(tile_size)
    flat_overlap = tile_overlap == 0

    if variant == "flash_2b":
        min_side = int(vcfg["flash_min_padded_side"])
        pad_w = max(min_side - out_w, (-out_w) % align)
        pad_h = max(min_side - out_h, (-out_h) % align)
        padded = (
            torch_mod.nn.functional.pad(ref_hr, (0, pad_w, 0, pad_h), mode="replicate")
            if (pad_w > 0 or pad_h > 0)
            else ref_hr
        )
        ph, pw = int(padded.shape[-2]), int(padded.shape[-1])
        ys, th = flash_vae_grid(ph, tile_size, overlap_frac, align)
        xs, tw = flash_vae_grid(pw, tile_size, overlap_frac, align)
        _check_planned_tile_limit(
            len(ys),
            len(xs),
            label="Kandinsky ImageSR Flash 2B",
            detail=f"tile_size={tile_size}, tile_overlap={tile_overlap}, input={in_h}x{in_w}",
        )
        eps_f = float(vcfg["flash_weight_clamp_eps"])

        # Tiled encode into one shared latent
        if len(ys) == 1 and len(xs) == 1:
            z_lq = _encode_2d(padded)
        else:
            z_acc = torch_mod.zeros((1, c_lat, 1, ph // spatial_scale, pw // spatial_scale), dtype=torch_mod.float32, device=padded.device)
            z_w = torch_mod.zeros((1, 1, 1, ph // spatial_scale, pw // spatial_scale), dtype=torch_mod.float32, device=padded.device)
            for y in ys:
                for x in xs:
                    zt = _encode_2d(padded[..., y : y + th, x : x + tw]).to(device=padded.device)
                    win = imagesr_boundary_window(
                        th // spatial_scale,
                        tw // spatial_scale,
                        top=(y == 0),
                        bottom=(y + th == ph),
                        left=(x == 0),
                        right=(x + tw == pw),
                        flat_y=(flat_overlap or len(ys) == 1),
                        flat_x=(flat_overlap or len(xs) == 1),
                        device=padded.device,
                        torch_mod=torch_mod,
                    )[None, None, None]
                    r0, r1 = y // spatial_scale, (y + th) // spatial_scale
                    c0, c1 = x // spatial_scale, (x + tw) // spatial_scale
                    z_acc[..., r0:r1, c0:c1] += zt * win
                    z_w[..., r0:r1, c0:c1] += win
            z_lq = z_acc / z_w.clamp_min(eps_f)

        # Single full-image DiT step on shared latent
        z_hr = _step_dit(z_lq)

        # Tiled decode
        if len(ys) == 1 and len(xs) == 1:
            decoded_full = _decode_2d(z_hr).to(device=padded.device)
        else:
            p_acc = torch_mod.zeros((1, pixel_ch, ph, pw), dtype=torch_mod.float32, device=padded.device)
            p_w = torch_mod.zeros((1, 1, ph, pw), dtype=torch_mod.float32, device=padded.device)
            for y in ys:
                for x in xs:
                    r0, r1 = y // spatial_scale, (y + th) // spatial_scale
                    c0, c1 = x // spatial_scale, (x + tw) // spatial_scale
                    pt = _decode_2d(z_hr[..., r0:r1, c0:c1]).to(device=padded.device)
                    win = imagesr_boundary_window(
                        th,
                        tw,
                        top=(y == 0),
                        bottom=(y + th == ph),
                        left=(x == 0),
                        right=(x + tw == pw),
                        flat_y=(flat_overlap or len(ys) == 1),
                        flat_x=(flat_overlap or len(xs) == 1),
                        device=padded.device,
                        torch_mod=torch_mod,
                    )[None, None]
                    p_acc[..., y : y + th, x : x + tw] += pt * win
                    p_w[..., y : y + th, x : x + tw] += win
            decoded_full = p_acc / p_w.clamp_min(eps_f)
        sr_nchw = decoded_full[..., :out_h, :out_w].clamp(0.0, 1.0)
    else:
        # Base 4B tiled path: 3-phase batching keeps VAE↔DiT swaps to once per image.
        lq_tile = tile_size // factor
        stride = max(1, int(round(float(lq_tile) * (1.0 - overlap_frac))))
        pad_h = max(0, lq_tile - in_h)
        pad_w = max(0, lq_tile - in_w)
        padded_lq = (
            torch_mod.nn.functional.pad(sample_nchw.float(), (0, pad_w, 0, pad_h), mode="replicate")
            if (pad_h > 0 or pad_w > 0)
            else sample_nchw.float()
        )
        plq_h, plq_w = int(padded_lq.shape[-2]), int(padded_lq.shape[-1])
        tops = imagesr_tile_positions(plq_h, lq_tile, stride)
        lefts = imagesr_tile_positions(plq_w, lq_tile, stride)
        _check_planned_tile_limit(
            len(tops),
            len(lefts),
            label="Kandinsky ImageSR Base 4B",
            detail=f"tile_size={tile_size}, tile_overlap={tile_overlap}, input={in_h}x{in_w}",
        )
        eps_w = float(vcfg["weight_clamp_eps"])
        tile_specs: list[tuple[int, int, int, int]] = [
            (ri, ci, top, left)
            for ri, top in enumerate(tops)
            for ci, left in enumerate(lefts)
        ]

        # Phase 1: VAE encode all tiles onto host RAM.
        z_lq_tiles: list[Any | None] = []
        for _ri, _ci, top, left in tile_specs:
            tile = padded_lq[:, :, top : top + lq_tile, left : left + lq_tile]
            if factor != 1:
                tile = torch_mod.nn.functional.interpolate(
                    tile,
                    size=(tile_size, tile_size),
                    mode="bicubic",
                    align_corners=False,
                ).clamp(0.0, 1.0)
            z_lq = _encode_2d(tile)
            if getattr(getattr(z_lq, "device", None), "type", None) == "cuda":
                z_lq = z_lq.cpu()
            z_lq_tiles.append(z_lq)

        # Phase 2: DiT predict all tiles while keeping the 4B DiT resident in one session.
        total_tiles = len(z_lq_tiles)
        z_hr_tiles: list[Any | None] = []

        def _run_phase2_dit(sess: Any | None) -> None:
            for idx in range(total_tiles):
                z_lq = z_lq_tiles[idx]
                z_lq_tiles[idx] = None
                if sess is not None and (int(z_lq.shape[-2]), int(z_lq.shape[-1])) != (h_l0, w_l0):
                    raise ValueError(
                        f"ImageSR Base 4B tile {idx} latent shape {(int(z_lq.shape[-2]), int(z_lq.shape[-1]))} "
                        f"differs from session shape {(h_l0, w_l0)}"
                    )
                z_hr = _step_dit(z_lq, step_index=idx, total_steps=total_tiles, sess=sess)
                del z_lq
                if getattr(getattr(z_hr, "device", None), "type", None) == "cuda":
                    z_hr = z_hr.cpu()
                z_hr_tiles.append(z_hr)

        if runner is None and total_tiles > 0:
            h_l0, w_l0 = int(z_lq_tiles[0].shape[-2]), int(z_lq_tiles[0].shape[-1])
            _native_dit_session_steps(
                lib,
                xfm_ctx,
                num_frames_lat=1,
                height_lat=h_l0,
                width_lat=w_l0,
                spatial_scale=spatial_scale,
                temporal_scale=int(vcfg["temporal_scale"]),
                num_steps=total_tiles,
                act_dtype=act_dtype,
                step_device=step_device,
                peer_ctx=peer_vae,
                peer_kind="vae",
                in_channels=c_lat,
                out_channels=c_lat,
                step_callback=_run_phase2_dit,
                torch_mod=torch_mod,
            )
        else:
            h_l0 = w_l0 = 0
            _run_phase2_dit(None)
        z_lq_tiles.clear()

        # Phase 3: VAE decode all tiles and accumulate weighted stitch.
        acc = torch_mod.zeros((1, pixel_ch, plq_h * factor, plq_w * factor), dtype=torch_mod.float32, device=padded_lq.device)
        weights = torch_mod.zeros((1, 1, plq_h * factor, plq_w * factor), dtype=torch_mod.float32, device=padded_lq.device)
        for idx, (ri, ci, top, left) in enumerate(tile_specs):
            z_hr = z_hr_tiles[idx]
            z_hr_tiles[idx] = None
            pred = _decode_2d(z_hr).to(device=padded_lq.device)
            del z_hr
            win = imagesr_boundary_window(
                tile_size,
                tile_size,
                top=(ri == 0),
                bottom=(ri == len(tops) - 1),
                left=(ci == 0),
                right=(ci == len(lefts) - 1),
                flat_y=(flat_overlap or len(tops) == 1),
                flat_x=(flat_overlap or len(lefts) == 1),
                device=padded_lq.device,
                torch_mod=torch_mod,
            )[None, None]
            ty, tx = top * factor, left * factor
            acc[:, :, ty : ty + tile_size, tx : tx + tile_size] += pred * win
            weights[:, :, ty : ty + tile_size, tx : tx + tile_size] += win
        z_hr_tiles.clear()
        sr_nchw = (acc / weights.clamp_min(eps_w))[:, :, :out_h, :out_w].clamp(0.0, 1.0)

    sr_hwc = sr_nchw.permute(0, 2, 3, 1).contiguous()
    if color_mode != _NONE_CHOICE:
        ref_hwc = ref_hr.permute(0, 2, 3, 1).contiguous()
        sr_hwc = _run_imagesr_color_fix(
            sr_hwc,
            ref_hwc,
            color_mode=color_mode,
            vcfg=vcfg,
            lib=lib,
            vae_ctx=vae_ctx,
            xfm_ctx=xfm_ctx,
            peer_xfm=peer_xfm,
            peer_vae=peer_vae,
            torch_mod=torch_mod,
        )
    return sr_hwc[0].clamp(0.0, 1.0)


def _run_vsr_window(
    window_fhwc: Any,
    *,
    pipe: Mapping[str, Any],
    tiling_scale: int,
    total_scale: float,
    final_h: int,
    final_w: int,
    seed: int,
    steps: int,
    overlap: float,
    stitch_mode: str,
    torch_mod: Any,
) -> Any:
    """Upscale one temporal window [W_F, H_in, W_in, 3] -> [W_F, final_h, final_w, 3]."""
    mf = pipe["manifest"]
    vcfg = mf["vsr_config"]
    align = int(vcfg["align_multiple"])
    spatial_scale = int(vcfg["spatial_scale"])
    temporal_scale = int(vcfg["temporal_scale"])
    c_lat = int(vcfg["latent_channels"])
    pixel_ch = int(vcfg["pixel_channels"])
    vae_scale = float(vcfg["vae_scaling_factor"])
    resize_chunk = int(vcfg["resize_frame_chunk"])
    eps_w = float(vcfg["weight_clamp_eps"])
    max_seed = int(vcfg["max_seed"])
    lq_noise_scale = float(vcfg["lq_noise_scale"])

    n_grid = int(pipe["n_grid"])
    out_ch = int(pipe["out_channels"])
    is_distilled = bool(pipe["is_distilled"])
    sched = pipe["sampling_settings"]
    lib = pipe.get("_lib")
    xfm_ctx = pipe.get("_xfm_ctx")
    vae_ctx = pipe.get("_vae_ctx")
    runner = pipe.get("_runner")
    lu_path = pipe.get("latent_upscaler_path")
    available_lu_scales = frozenset(pipe.get("available_lu_scales") or ())
    lu_create_cfg = pipe.get("lu_create_config") or {}
    api_key = qf_vsr_common.extract_pipe_api_key(pipe)

    primary_dev = int(pipe.get("primary_device_id", 0))
    vae_dev = int(pipe.get("vae_device_id", primary_dev))
    lu_dev = int(pipe.get("lu_device_id", primary_dev))
    has_cuda = bool(getattr(torch_mod.cuda, "is_available", lambda: False)())
    if runner is not None:
        step_device = window_fhwc.device
        vae_device = window_fhwc.device
        lu_device = window_fhwc.device
        act_dtype = torch_mod.float32
    else:
        step_device = qf_vsr_common._make_cuda_device(torch_mod, primary_dev) if has_cuda else torch_mod.device("cpu")  # noqa: SLF001
        vae_device = qf_vsr_common._make_cuda_device(torch_mod, vae_dev) if has_cuda else torch_mod.device("cpu")  # noqa: SLF001
        lu_device = qf_vsr_common._make_cuda_device(torch_mod, lu_dev) if has_cuda else torch_mod.device("cpu")  # noqa: SLF001
        act_dtype = _vsr_exec._resolve_vsr_compute_dtype(lib, primary_dev, step_device, torch_mod)  # noqa: SLF001

    win_f, in_h, in_w, _c = (int(d) for d in window_fhwc.shape)
    video = window_fhwc.permute(3, 0, 1, 2).unsqueeze(0).float()  # [1, 3, T, H, W]

    # Temporal pad to 1 + temporal_scale * k for KVAE-3D
    rem_t = (win_f - 1) % temporal_scale
    pad_t = 0 if rem_t == 0 else (temporal_scale - rem_t)
    if pad_t > 0:
        tail = video[:, :, -1:].repeat(1, 1, pad_t, 1, 1)
        video = torch_mod.cat([video, tail], dim=2)
    t_padded = int(video.shape[2])
    t_lat = 1 + (t_padded - 1) // temporal_scale

    # Pre-upscale for 2.25x (1.125x aligned to align_multiple)
    pre_scale = total_scale / float(tiling_scale)
    if abs(pre_scale - 1.0) > eps_w:
        pre_h = max(align, int(round((float(in_h) * pre_scale) / float(align))) * align)
        pre_w = max(align, int(round((float(in_w) * pre_scale) / float(align))) * align)
        video = _chunked_resize_bcthw(video, pre_h, pre_w, mode="bilinear", chunk_frames=resize_chunk, torch_mod=torch_mod)
    cur_h, cur_w = int(video.shape[3]), int(video.shape[4])

    # Closest trained base tile resolution + SourcePadding to >= tile_hw & align_multiple
    base_h, base_w = select_vsr_base_resolution(cur_h, cur_w, manifest=mf)
    tile_h = base_h // tiling_scale
    tile_w = base_w // tiling_scale
    padded_h = max(tile_h, qf_vsr_common.align_up(cur_h, align))
    padded_w = max(tile_w, qf_vsr_common.align_up(cur_w, align))
    if padded_h > cur_h or padded_w > cur_w:
        video_4d = video.reshape(pixel_ch, t_padded, cur_h, cur_w)
        video_4d = torch_mod.nn.functional.pad(
            video_4d,
            (0, padded_w - cur_w, 0, padded_h - cur_h),
            mode="replicate",
        )
        video = video_4d.unsqueeze(0)

    tops = vsr_tile_positions(padded_h, tile_h, overlap, spatial_scale)
    lefts = vsr_tile_positions(padded_w, tile_w, overlap, spatial_scale)
    _check_planned_tile_limit(
        len(tops),
        len(lefts),
        label="Kandinsky Video SR",
        detail=f"tile={tile_h}x{tile_w}, overlap={overlap}, input={cur_h}x{cur_w}",
    )
    tile_grid = [
        (r_idx, c_idx, top, left)
        for r_idx, top in enumerate(tops)
        for c_idx, left in enumerate(lefts)
    ]

    same_vae_dit_dev = vae_device == step_device
    peer_xfm = xfm_ctx if same_vae_dit_dev else None
    peer_vae = vae_ctx if same_vae_dit_dev else None

    def _encode_3d(px_5d: Any) -> Any:
        h_l = int(px_5d.shape[3]) // spatial_scale
        w_l = int(px_5d.shape[4]) // spatial_scale
        if runner is not None:
            z_raw = runner("encode", px_5d, c_lat=c_lat, t_lat=t_lat, h_lat=h_l, w_lat=w_l)
        else:
            z_raw = _native_vae_encode(
                lib,
                vae_ctx,
                px_5d,
                c_lat=c_lat,
                t_lat=t_lat,
                h_lat=h_l,
                w_lat=w_l,
                act_dtype=act_dtype,
                step_device=vae_device,
                torch_mod=torch_mod,
                peer_ctx=peer_xfm,
                peer_kind="xfm",
            )
        z_dev = getattr(z_raw, "device", vae_device)
        z_peers = ((xfm_ctx, "xfm"),) if (xfm_ctx is not None and z_dev == step_device) else ()
        return _run_with_cuda_oom_recovery(
            lambda: z_raw.float() * vae_scale,
            lib=lib,
            peers=z_peers,
            device=z_dev,
            torch_mod=torch_mod,
            cpu_fallback=lambda: z_raw.cpu().float() * vae_scale,
        )

    def _decode_3d(z_5d: Any) -> Any:
        z_dev = getattr(z_5d, "device", vae_device)
        z_peers = ((xfm_ctx, "xfm"),) if (xfm_ctx is not None and z_dev == step_device) else ()
        z_unscaled = _run_with_cuda_oom_recovery(
            lambda: z_5d.float() / vae_scale,
            lib=lib,
            peers=z_peers,
            device=z_dev,
            torch_mod=torch_mod,
            cpu_fallback=lambda: z_5d.cpu().float() / vae_scale,
        )
        h_px = int(z_5d.shape[3]) * spatial_scale
        w_px = int(z_5d.shape[4]) * spatial_scale
        if runner is not None:
            return runner("decode", z_unscaled, out_t=t_padded, out_h=h_px, out_w=w_px)
        return _native_vae_decode(
            lib,
            vae_ctx,
            z_unscaled,
            out_t=t_padded,
            out_h=h_px,
            out_w=w_px,
            pixel_channels=pixel_ch,
            act_dtype=act_dtype,
            step_device=vae_device,
            torch_mod=torch_mod,
            peer_ctx=peer_xfm,
            peer_kind="xfm",
        )

    # Prepare LQ latent tiles via LU Route or Pixel Route
    lq_tiles: list[Any] = []
    if lu_path is not None:
        if tiling_scale not in available_lu_scales:
            raise ValueError(
                f"Requested {tiling_scale}x scale is unavailable in latent upscaler checkpoint "
                f"(available scales: {sorted(available_lu_scales)})"
            )
        full_lat = _encode_3d(video)
        base_lat_h = base_h // spatial_scale
        base_lat_w = base_w // spatial_scale
        lu_peers = tuple(
            (ctx, kind)
            for ctx, kind, dev in ((xfm_ctx, "xfm", step_device), (vae_ctx, "vae", vae_device))
            if ctx is not None and dev == lu_device
        )
        elem_sz = _dtype_elem_size(act_dtype, torch_mod)
        for _ri, _ci, top, left in tile_grid:
            r0, r1 = top // spatial_scale, (top + tile_h) // spatial_scale
            c0, c1 = left // spatial_scale, (left + tile_w) // spatial_scale
            sub_lat = full_lat[:, :, :, r0:r1, c0:c1].contiguous()
            if runner is not None:
                up_lat = runner(
                    "lu_upscale",
                    sub_lat,
                    tiling_scale=tiling_scale,
                    target_latent_t=t_lat,
                    target_latent_h=base_lat_h,
                    target_latent_w=base_lat_w,
                )
            else:
                sub_min_bytes = int(sub_lat.numel()) * elem_sz * (1 + int(tiling_scale) * int(tiling_scale))
                for p_ctx, p_kind in lu_peers:
                    _ensure_stage_cuda_headroom(
                        lib,
                        peer_ctx=p_ctx,
                        peer_kind=p_kind,
                        device=lu_device,
                        min_bytes=sub_min_bytes,
                        torch_mod=torch_mod,
                    )
                lu_in = _run_with_cuda_oom_recovery(
                    lambda: sub_lat.to(device=lu_device, dtype=act_dtype),
                    lib=lib,
                    peers=lu_peers,
                    device=lu_device,
                    torch_mod=torch_mod,
                )
                up_lat = run_kandinsky_latent_upscaler(
                    lib,
                    lu_path=lu_path,
                    available_scales=available_lu_scales,
                    latent_tile=lu_in,
                    tiling_scale=tiling_scale,
                    target_latent_t=t_lat,
                    target_latent_h=base_lat_h,
                    target_latent_w=base_lat_w,
                    device_id=lu_dev,
                    lu_create_config=lu_create_cfg,
                    api_key_override=api_key,
                    manifest=mf,
                    torch_mod=torch_mod,
                    peer_ctxs=lu_peers,
                )
                del lu_in
                if lu_device != step_device:
                    up_lat = up_lat.to(device=step_device)
            lq_tiles.append(up_lat.float())
    else:
        for _ri, _ci, top, left in tile_grid:
            px_tile = video[:, :, :, top : top + tile_h, left : left + tile_w]
            px_up = _chunked_resize_bcthw(
                px_tile,
                base_h,
                base_w,
                mode="bilinear",
                chunk_frames=resize_chunk,
                torch_mod=torch_mod,
            )
            lq_tiles.append(_encode_3d(px_up))

    # Share one full-canvas CPU FP32 noise draw per window so overlapping tiles stay coherent.
    out_canvas_h = padded_h * tiling_scale
    out_canvas_w = padded_w * tiling_scale
    out_lat_h = out_canvas_h // spatial_scale
    out_lat_w = out_canvas_w // spatial_scale
    base_lat_h = base_h // spatial_scale
    base_lat_w = base_w // spatial_scale
    c_lat_eff = int(lq_tiles[0].shape[1]) if lq_tiles else c_lat
    t_lat_eff = int(lq_tiles[0].shape[2]) if lq_tiles else t_lat
    gen_full = torch_mod.Generator(device="cpu")
    gen_full.manual_seed(int(seed) & max_seed)
    eps_full = torch_mod.randn(
        (1, c_lat_eff, t_lat_eff, out_lat_h, out_lat_w),
        generator=gen_full,
        dtype=torch_mod.float32,
    )

    # Denoise every tile via PiFlow (Distilled) or FlowMatch Euler (Teacher)
    def _denoise_tile(lq_lat: Any, top: int, left: int) -> Any:
        r0_lat = (top * tiling_scale) // spatial_scale
        c0_lat = (left * tiling_scale) // spatial_scale
        x = degraded_start_ddpm(
            lq_lat,
            noise=eps_full[:, :, :, r0_lat : r0_lat + base_lat_h, c0_lat : c0_lat + base_lat_w],
            lq_noise_scale=lq_noise_scale,
            torch_mod=torch_mod,
        )
        h_l, w_l = int(x.shape[3]), int(x.shape[4])

        if is_distilled:
            trained_nfe = int(vcfg["piflow_nfe"])
            cfg_nfe = int(sched.get("nfe", trained_nfe))
            if cfg_nfe != trained_nfe:
                _log.warning(
                    "[QuantFunc] Kandinsky Video SR distilled checkpoint locks trained nfe=%d (ignoring nfe=%d)",
                    trained_nfe,
                    cfg_nfe,
                )
            nfe = trained_nfe
            shift = float(sched["shift"])
            eps_pf = float(sched["eps"])
            final_scale = float(sched["final_step_size_scale"])
            substeps = int(sched["num_policy_substeps"])
            raws, segments, sigmas = build_piflow_schedule(
                nfe,
                shift=shift,
                final_step_size_scale=final_scale,
                eps=eps_pf,
                manifest=mf,
            )

            def _run_piflow(sess: Any) -> Any:
                cur = x
                for si in range(nfe):
                    sig_src = sigmas[si]
                    if runner is not None:
                        raw_out = runner(
                            "dit_step",
                            cur,
                            sigma=sig_src,
                            step_index=si,
                            total_steps=nfe,
                            out_channels=out_ch,
                        )
                    else:
                        raw_out = _native_dit_step_once(
                            lib,
                            sess,
                            cur,
                            out_channels=out_ch,
                            sigma=sig_src,
                            step_index=si,
                            total_steps=nfe,
                            act_dtype=act_dtype,
                            step_device=step_device,
                            torch_mod=torch_mod,
                            peer_ctx=peer_vae,
                            peer_kind="vae",
                        )
                    # Channel layout: grid * 64 + c -> [1, n_grid, 64, T_lat, H_lat, W_lat]
                    v_grid = raw_out.to(device=cur.device, dtype=torch_mod.float32).reshape(1, n_grid, c_lat, t_lat, h_l, w_l)
                    cur, _ = piflow_policy_rollout(
                        cur,
                        v_grid,
                        raw_src=raws[si],
                        segment=segments[si],
                        sigma_src=sig_src,
                        shift=shift,
                        eps=eps_pf,
                        num_policy_substeps=substeps,
                        torch_mod=torch_mod,
                    )
                return cur

            if runner is not None:
                return _run_piflow(None)
            return _native_dit_session_steps(
                lib,
                xfm_ctx,
                num_frames_lat=t_lat,
                height_lat=h_l,
                width_lat=w_l,
                spatial_scale=spatial_scale,
                temporal_scale=temporal_scale,
                num_steps=nfe,
                act_dtype=act_dtype,
                step_device=step_device,
                step_callback=_run_piflow,
                torch_mod=torch_mod,
                peer_ctx=peer_vae,
                peer_kind="vae",
                in_channels=c_lat,
                out_channels=out_ch,
            )

        # Teacher FlowMatch Euler (steps - 1 NFE)
        euler_shift = float(sched["euler_shift"])
        raw_grid = torch_mod.linspace(1.0, 0.0, int(steps), dtype=torch_mod.float32)
        sigmas_t = [float(shift_timesteps(float(r.item()), euler_shift)) for r in raw_grid]
        n_euler = len(sigmas_t) - 1

        def _run_euler(sess: Any) -> Any:
            cur = x
            for si in range(n_euler):
                sig_cur = sigmas_t[si]
                dt = sigmas_t[si + 1] - sig_cur
                if runner is not None:
                    v_pred = runner(
                        "dit_step",
                        cur,
                        sigma=sig_cur,
                        step_index=si,
                        total_steps=n_euler,
                        out_channels=out_ch,
                    )
                else:
                    v_pred = _native_dit_step_once(
                        lib,
                        sess,
                        cur,
                        out_channels=out_ch,
                        sigma=sig_cur,
                        step_index=si,
                        total_steps=n_euler,
                        act_dtype=act_dtype,
                        step_device=step_device,
                        torch_mod=torch_mod,
                        peer_ctx=peer_vae,
                        peer_kind="vae",
                    )
                cur = cur + dt * v_pred.to(device=cur.device, dtype=torch_mod.float32)
            return cur

        if runner is not None:
            return _run_euler(None)
        return _native_dit_session_steps(
            lib,
            xfm_ctx,
            num_frames_lat=t_lat,
            height_lat=h_l,
            width_lat=w_l,
            spatial_scale=spatial_scale,
            temporal_scale=temporal_scale,
            num_steps=n_euler,
            act_dtype=act_dtype,
            step_device=step_device,
            step_callback=_run_euler,
            torch_mod=torch_mod,
            peer_ctx=peer_vae,
            peer_kind="vae",
            in_channels=c_lat,
            out_channels=out_ch,
        )

    denoised_tiles = [
        _denoise_tile(lq_t, top, left)
        for (_r_idx, _c_idx, top, left), lq_t in zip(tile_grid, lq_tiles)
    ]
    del eps_full

    crop_h = cur_h * tiling_scale
    crop_w = cur_w * tiling_scale
    if stitch_mode == "latent":
        lat_tops = [(t * tiling_scale) // spatial_scale for t in tops]
        lat_lefts = [(left * tiling_scale) // spatial_scale for left in lefts]
        y_overlaps = _tile_axis_overlaps(lat_tops, base_lat_h)
        x_overlaps = _tile_axis_overlaps(lat_lefts, base_lat_w)
        lat_acc = torch_mod.zeros((1, c_lat, t_lat, out_lat_h, out_lat_w), dtype=torch_mod.float32, device=video.device)
        lat_w = torch_mod.zeros((1, 1, 1, out_lat_h, out_lat_w), dtype=torch_mod.float32, device=video.device)
        for (r_idx, c_idx, top, left), z_tile in zip(tile_grid, denoised_tiles):
            ov_t, ov_b = y_overlaps[r_idx]
            ov_l, ov_r = x_overlaps[c_idx]
            win_lat = vsr_feather_window_2d(
                base_lat_h,
                base_lat_w,
                ov_top=ov_t,
                ov_bottom=ov_b,
                ov_left=ov_l,
                ov_right=ov_r,
                device=video.device,
                torch_mod=torch_mod,
            )[None, None, None]
            r0 = (top * tiling_scale) // spatial_scale
            c0 = (left * tiling_scale) // spatial_scale
            z_dev = z_tile.to(device=video.device, dtype=torch_mod.float32)
            lat_acc[..., r0 : r0 + base_lat_h, c0 : c0 + base_lat_w].addcmul_(z_dev, win_lat)
            lat_w[..., r0 : r0 + base_lat_h, c0 : c0 + base_lat_w].add_(win_lat)
            del z_dev, win_lat
        lat_w.clamp_min_(eps_w)
        lat_acc.div_(lat_w)
        del lat_w
        decoded_canvas = _decode_3d(lat_acc).to(device=video.device, dtype=torch_mod.float32)
        del lat_acc
        decoded_canvas.clamp_(0.0, 1.0)
        cropped = decoded_canvas[:, :, :win_f, :crop_h, :crop_w]
        if crop_h != int(final_h) or crop_w != int(final_w):
            resized = _chunked_resize_bcthw(
                cropped,
                int(final_h),
                int(final_w),
                mode="bilinear",
                chunk_frames=resize_chunk,
                torch_mod=torch_mod,
            )
            del cropped, decoded_canvas
            resized.clamp_(0.0, 1.0)
            out_thwc = resized[0].permute(1, 2, 3, 0).contiguous()
            del resized
            return out_thwc
        out_thwc = cropped[0].permute(1, 2, 3, 0).contiguous()
        del cropped, decoded_canvas
        return out_thwc

    # Pixels stitch mode: accumulate directly in THWC on acc_device with in-place normalize/clamp
    # so 41f 720p / 121f 1080p avoids holding multiple simultaneous full-canvas FP32 copies.
    px_tops = [t * tiling_scale for t in tops]
    px_lefts = [left * tiling_scale for left in lefts]
    y_overlaps = _tile_axis_overlaps(px_tops, base_h)
    x_overlaps = _tile_axis_overlaps(px_lefts, base_w)
    acc_device = video.device
    if getattr(acc_device, "type", None) == "cuda":
        fp32_elem_sz = _dtype_elem_size(torch_mod.float32, torch_mod)
        canvas_bytes = int(t_padded) * int(out_canvas_h) * int(out_canvas_w) * int(pixel_ch) * fp32_elem_sz
        free_vram = _vabi._probe_free_vram_bytes(lib=lib, torch_mod=torch_mod, input_device=acc_device)
        if free_vram > 0 and free_vram < (canvas_bytes + canvas_bytes):
            acc_device = torch_mod.device("cpu")
    px_acc = torch_mod.zeros((t_padded, out_canvas_h, out_canvas_w, pixel_ch), dtype=torch_mod.float32, device=acc_device)
    px_w = torch_mod.zeros((1, out_canvas_h, out_canvas_w, 1), dtype=torch_mod.float32, device=acc_device)
    for (r_idx, c_idx, top, left), z_tile in zip(tile_grid, denoised_tiles):
        ov_t, ov_b = y_overlaps[r_idx]
        ov_l, ov_r = x_overlaps[c_idx]
        win_px = vsr_feather_window_2d(
            base_h,
            base_w,
            ov_top=ov_t,
            ov_bottom=ov_b,
            ov_left=ov_l,
            ov_right=ov_r,
            device=acc_device,
            torch_mod=torch_mod,
        )[None, :, :, None]
        dec_tile = _decode_3d(z_tile).to(device=acc_device, dtype=torch_mod.float32)
        ty = top * tiling_scale
        tx = left * tiling_scale
        px_acc[:, ty : ty + base_h, tx : tx + base_w, :].addcmul_(dec_tile[0].permute(1, 2, 3, 0), win_px)
        px_w[:, ty : ty + base_h, tx : tx + base_w, :].add_(win_px)
        del dec_tile, win_px
    px_w.clamp_min_(eps_w)
    px_acc.div_(px_w)
    del px_w
    px_acc.clamp_(0.0, 1.0)

    if crop_h != int(final_h) or crop_w != int(final_w):
        cropped_bcthw = px_acc[:win_f, :crop_h, :crop_w, :].permute(3, 0, 1, 2).unsqueeze(0)
        resized = _chunked_resize_bcthw(
            cropped_bcthw,
            int(final_h),
            int(final_w),
            mode="bilinear",
            chunk_frames=resize_chunk,
            torch_mod=torch_mod,
        )
        del cropped_bcthw, px_acc
        resized.clamp_(0.0, 1.0)
        out_thwc = resized[0].permute(1, 2, 3, 0).contiguous()
        del resized
        return out_thwc
    if t_padded == win_f and out_canvas_h == crop_h and out_canvas_w == crop_w:
        return px_acc
    return px_acc[:win_f, :crop_h, :crop_w, :]


# ── ComfyUI Nodes (4 Nodes, Zero Root Shims) ─────────────────────────────────


class QuantFuncKandinskyImageSRLoader:
    """Load Kandinsky ImageSR 2.0 (Base 4B or Flash 2B) DiT paired with FLUX.1 2D VAE."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Load a QuantFunc Kandinsky ImageSR 2.0 (4B or Flash 2B) super-resolution transformer "
        "paired with its FLUX.1 2D VAE."
    )
    RETURN_TYPES = ("QF_KANDINSKY_IMAGESR_PIPE",)
    RETURN_NAMES = ("imagesr_pipe",)
    OUTPUT_TOOLTIPS = ("Loaded Kandinsky ImageSR 2.0 pipeline bundle ready for QuantFuncKandinskyImageSRUpscale.",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        vcfg = _imagesr_manifest()["vsr_config"]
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
                    {"tooltip": "Kandinsky ImageSR 2.0 (4B or Flash 2B) transformer checkpoint (.safetensors)."},
                ),
                "vae_name": (
                    vae_choices,
                    {"tooltip": "FLUX.1 2D autoencoder checkpoint (.safetensors)."},
                ),
                "variant": (
                    list(_IMAGESR_VARIANTS),
                    {"default": _AUTO_CHOICE, "tooltip": "Model capacity variant ('auto' detects 4B vs Flash 2B)."},
                ),
                "attention_backend": (
                    list(qf_vsr_common.VALID_ATTENTION_BACKENDS),
                    {"default": _AUTO_CHOICE, "tooltip": "Attention backend for spatial transformer blocks."},
                ),
                "offload_mode": (
                    list(qf_vsr_common.VALID_OFFLOAD_MODES),
                    {"default": _AUTO_CHOICE, "tooltip": "Memory offloading strategy across DiT and VAE stages."},
                ),
                "vram_budget_mb": (
                    "INT",
                    {
                        "default": int(vcfg["default_vram_budget_mb"]),
                        "min": 0,
                        "max": lim.max_vram_budget_mb,
                        "step": int(vcfg["vram_budget_step_mb"]),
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
    def VALIDATE_INPUTS(cls, gpu_devices: str = _qmg.GPU_DEVICES_AUTO) -> Any:
        try:
            _qmg.validate_gpu_devices_input(gpu_devices)
        except ValueError as exc:
            return str(exc)
        return True

    def load(
        self,
        dit_name: str,
        vae_name: str,
        variant: str = _AUTO_CHOICE,
        attention_backend: str = _AUTO_CHOICE,
        offload_mode: str = _AUTO_CHOICE,
        vram_budget_mb: int = 0,
        parallel_config: Mapping[str, Any] | None = None,
        gpu_devices: str = _qmg.GPU_DEVICES_AUTO,
        *,
        _folder_paths: Any = None,
        _lib: Any = None,
        _runner: Callable[..., Any] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _device_count_probe: Callable[[], int | None] | None = None,
        _gpu_probe: Callable[[], Any] | None = None,
    ) -> tuple[dict[str, Any]]:
        manifest = _imagesr_manifest()
        vcfg = manifest["vsr_config"]
        dit_path, _dit_roots = qf_vsr_common.resolve_model_file(
            dit_name,
            ("diffusion_models", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        vae_path, _vae_roots = qf_vsr_common.resolve_model_file(
            vae_name,
            ("vae", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        assert dit_path is not None and vae_path is not None

        resolved_variant = validate_imagesr_dit_header(dit_path, variant=variant, manifest=manifest)
        validate_flux1_vae_header(vae_path, manifest=manifest)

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
            family=_IMAGESR_FAMILY,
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
                "vae_arch": str(vcfg["vae_arch"]),
            },
            lib=_lib,
            runner=_runner,
            sm_probe=eff_sm_probe,
            device_count_probe=eff_count_probe,
        )
        bundle["variant"] = resolved_variant
        return (bundle,)


class QuantFuncKandinskyImageSRUpscale:
    """Upscale single images or image batches with Kandinsky ImageSR 2.0 (4B or Flash 2B)."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Upscale RGB or RGBA images using QuantFunc Kandinsky ImageSR 2.0 (4B or Flash 2B) "
        "with configurable creativity, tiled processing, and full-frame color matching."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    OUTPUT_TOOLTIPS = ("Upscaled ComfyUI IMAGE tensor (preserves RGBA alpha channel when present).",)
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        vcfg = _imagesr_manifest()["vsr_config"]
        align = int(vcfg["align_multiple"])
        return {
            "required": {
                "imagesr_pipe": (
                    "QF_KANDINSKY_IMAGESR_PIPE",
                    {"tooltip": "Kandinsky ImageSR 2.0 pipeline bundle from QuantFuncKandinskyImageSRLoader."},
                ),
                "images": (
                    "IMAGE",
                    {"tooltip": "Input RGB or RGBA images [B, H, W, 3|4] in [0, 1]."},
                ),
                "scale": (
                    list(_IMAGESR_SCALES),
                    {"default": "x4", "tooltip": "Target spatial upscale factor (x1 enhances at native resolution)."},
                ),
                "creativity": (
                    "INT",
                    {
                        "default": int(vcfg["default_creativity"]),
                        "min": int(vcfg["min_creativity"]),
                        "max": int(vcfg["max_creativity"]),
                        "step": 1,
                        "tooltip": "Detail synthesis strength from 0 (most faithful) to 8 (strongest detail).",
                    },
                ),
            },
            "optional": {
                "tile_size": (
                    "INT",
                    {
                        "default": int(vcfg["default_tile_size"]),
                        "min": int(vcfg["min_tile_size"]),
                        "max": int(vcfg["max_tile_size"]),
                        "step": align,
                        "tooltip": "Output tile side length in pixels (multiple of 16 and scale factor).",
                    },
                ),
                "tile_overlap": (
                    "INT",
                    {
                        "default": int(vcfg["default_tile_overlap"]),
                        "min": 0,
                        "max": int(vcfg["max_tile_overlap"]),
                        "step": align,
                        "tooltip": "Overlap in output pixels between adjacent tiles (0 uses flat seam weights).",
                    },
                ),
                "color_correction": (
                    list(_IMAGESR_COLOR_MODES),
                    {
                        "default": _AUTO_CHOICE,
                        "tooltip": "Color matching mode ('auto' uses wavelet for Flash 2B and none for Base 4B).",
                    },
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {"tooltip": "Optional execution multi-GPU config reconciled against loader device placement."},
                ),
            },
        }

    def upscale(
        self,
        imagesr_pipe: Mapping[str, Any],
        images: Any,
        scale: str = "x4",
        creativity: int | None = None,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
        color_correction: str = _AUTO_CHOICE,
        parallel_config: Mapping[str, Any] | None = None,
        *,
        one_step_t: float | None = None,
        _torch_mod: Any = None,
    ) -> tuple[Any]:
        if _torch_mod is None:
            import torch as _torch_mod  # noqa: PLC0415
        if not isinstance(imagesr_pipe, Mapping) or imagesr_pipe.get("family") != _IMAGESR_FAMILY:
            raise ValueError(
                f"QuantFuncKandinskyImageSRUpscale requires a {_IMAGESR_FAMILY!r} pipe bundle, "
                f"got {imagesr_pipe.get('family') if isinstance(imagesr_pipe, Mapping) else type(imagesr_pipe).__name__!r}"
            )
        mf = imagesr_pipe.get("manifest") or _imagesr_manifest()
        vcfg = mf["vsr_config"]
        eff_lib = imagesr_pipe.get("_lib")
        if eff_lib is not None and imagesr_pipe.get("_runner") is None:
            qf_vsr_common.assert_kandinsky_sr_engine_version(eff_lib)

        qf_vsr_common.reconcile_execution_parallel_config(
            imagesr_pipe,
            parallel_config,
            loader_hint="QuantFuncKandinskyImageSRLoader",
            lib=eff_lib,
            runner=imagesr_pipe.get("_runner"),
            lib_resolver=lambda: qf_vsr_common.try_resolve_native_lib(
                None, device_id=imagesr_pipe.get("primary_device_id")
            ),
            forbidden_strategies=("ulysses_sp", "stage_split"),
        )

        rgb, alpha = validate_finite_comfy_images(
            images,
            min_dim=int(vcfg["min_resolution"]),
            torch_mod=_torch_mod,
        )
        max_res = int(vcfg.get("max_resolution", _vabi.vsr_limits().max_resolution))
        if int(rgb.shape[1]) > max_res or int(rgb.shape[2]) > max_res:
            raise ValueError(
                f"Kandinsky ImageSR input dimensions ({int(rgb.shape[1])}x{int(rgb.shape[2])}) "
                f"exceed max_resolution={max_res}"
            )
        eff_creativity = int(vcfg["default_creativity"]) if (creativity is None and one_step_t is None) else creativity
        factor, timestep = resolve_imagesr_timestep(
            scale,
            creativity=eff_creativity,
            one_step_t=one_step_t,
            manifest=mf,
        )

        align = int(vcfg["align_multiple"])
        eff_tile = int(vcfg["default_tile_size"]) if tile_size is None else tile_size
        eff_ov = int(vcfg["default_tile_overlap"]) if tile_overlap is None else tile_overlap
        if isinstance(eff_tile, bool) or not isinstance(eff_tile, int):
            raise ValueError(f"tile_size must be an integer, got {eff_tile!r}")
        if isinstance(eff_ov, bool) or not isinstance(eff_ov, int):
            raise ValueError(f"tile_overlap must be an integer, got {eff_ov!r}")
        min_res = int(vcfg["min_resolution"])
        min_tile = int(vcfg["min_tile_size"])
        max_tile = int(vcfg["max_tile_size"])
        max_tile_ov = int(vcfg["max_tile_overlap"])
        if (
            eff_tile < min_tile
            or eff_tile > max_tile
            or (eff_tile % align != 0)
            or (eff_tile % factor != 0)
            or (eff_tile // factor < min_res)
        ):
            raise ValueError(
                f"tile_size={eff_tile} must lie in [{min_tile}, {max_tile}], be divisible by "
                f"{align} and {factor}, and yield an LQ tile side >= {min_res}"
            )
        if eff_ov < 0 or eff_ov > max_tile_ov or eff_ov >= eff_tile:
            raise ValueError(
                f"tile_overlap={eff_ov} must satisfy 0 <= tile_overlap <= {max_tile_ov} and < tile_size ({eff_tile})"
            )
        if not isinstance(color_correction, str) or color_correction not in _IMAGESR_COLOR_MODES:
            raise ValueError(f"color_correction must be one of {_IMAGESR_COLOR_MODES}, got {color_correction!r}")
        variant = str(imagesr_pipe.get("variant", "base_4b"))
        eff_color = (
            str(vcfg["default_color_mode_flash"] if variant == "flash_2b" else vcfg["default_color_mode_4b"])
            if color_correction == _AUTO_CHOICE
            else color_correction
        )

        batch_size = int(rgb.shape[0])
        in_h, in_w = int(rgb.shape[1]), int(rgb.shape[2])
        out_h, out_w = in_h * factor, in_w * factor
        out_list: list[Any] = []
        with _torch_mod.no_grad():
            for bi in range(batch_size):
                sample_nchw = rgb[bi : bi + 1].permute(0, 3, 1, 2).contiguous()
                out_hwc = _run_imagesr_sample(
                    sample_nchw,
                    pipe=imagesr_pipe,
                    factor=factor,
                    timestep=timestep,
                    tile_size=eff_tile,
                    tile_overlap=eff_ov,
                    color_mode=eff_color,
                    torch_mod=_torch_mod,
                )
                out_list.append(out_hwc.to(device=rgb.device, dtype=_torch_mod.float32))
            stacked = _torch_mod.stack(out_list, dim=0)
            if alpha is not None:
                up_alpha = qf_vsr_common.resize_alpha_like(alpha, out_h, out_w, torch_mod=_torch_mod)
                stacked = _torch_mod.cat([stacked, up_alpha.to(device=stacked.device, dtype=_torch_mod.float32)], dim=-1)
        return (stacked,)


class QuantFuncKandinskyVideoSRLoader:
    """Load Kandinsky 6.0 Video SR 2.0 DiT, KVAE-3D, and optional 3D Latent Upscaler."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Load a QuantFunc Kandinsky 6.0 Video SR 2.0 transformer paired with KVAE-3D "
        "and an optional 3D latent upscaler."
    )
    RETURN_TYPES = ("QF_KANDINSKY_VSR_PIPE",)
    RETURN_NAMES = ("kandinsky_vsr_pipe",)
    OUTPUT_TOOLTIPS = ("Loaded Kandinsky 6.0 Video SR pipeline bundle ready for QuantFuncKandinskyVideoSRUpscale.",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        vcfg = _vsr_manifest()["vsr_config"]
        lim = qf_vsr_common.vsr_limits()
        dit_choices = qf_vsr_common.list_model_choices(
            ("diffusion_models", "upscale_models"),
            extensions=(".safetensors",),
        )
        vae_choices = qf_vsr_common.list_model_choices(
            ("vae", "upscale_models"),
            extensions=(".safetensors",),
        )
        lu_choices = qf_vsr_common.list_model_choices(
            ("latent_upscale_models", "upscale_models", "diffusion_models"),
            extensions=(".safetensors",),
            prefix_choices=(_NONE_CHOICE,),
        )
        return {
            "required": {
                "dit_name": (
                    dit_choices,
                    {"tooltip": "Kandinsky 6.0 Video SR transformer checkpoint (.safetensors)."},
                ),
                "vae_name": (
                    vae_choices,
                    {"tooltip": "KVAE-3D 2.0 causal video VAE checkpoint (.safetensors)."},
                ),
                "latent_upscaler_name": (
                    lu_choices,
                    {
                        "default": _NONE_CHOICE,
                        "tooltip": "Optional Kandinsky 3D latent upscaler checkpoint ('none' uses pixel-domain tiling).",
                    },
                ),
                "attention_backend": (
                    list(qf_vsr_common.VALID_ATTENTION_BACKENDS),
                    {"default": _AUTO_CHOICE, "tooltip": "Attention backend for spatial and temporal blocks."},
                ),
                "offload_mode": (
                    list(qf_vsr_common.VALID_OFFLOAD_MODES),
                    {"default": _AUTO_CHOICE, "tooltip": "Memory offloading strategy across DiT, VAE, and upscaler."},
                ),
                "vram_budget_mb": (
                    "INT",
                    {
                        "default": int(vcfg["default_vram_budget_mb"]),
                        "min": 0,
                        "max": lim.max_vram_budget_mb,
                        "step": int(vcfg["vram_budget_step_mb"]),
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
    def VALIDATE_INPUTS(cls, gpu_devices: str = _qmg.GPU_DEVICES_AUTO) -> Any:
        try:
            _qmg.validate_gpu_devices_input(gpu_devices)
        except ValueError as exc:
            return str(exc)
        return True

    def load(
        self,
        dit_name: str,
        vae_name: str,
        latent_upscaler_name: str = _NONE_CHOICE,
        attention_backend: str = _AUTO_CHOICE,
        offload_mode: str = _AUTO_CHOICE,
        vram_budget_mb: int = 0,
        parallel_config: Mapping[str, Any] | None = None,
        gpu_devices: str = _qmg.GPU_DEVICES_AUTO,
        *,
        _folder_paths: Any = None,
        _lib: Any = None,
        _runner: Callable[..., Any] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _device_count_probe: Callable[[], int | None] | None = None,
        _gpu_probe: Callable[[], Any] | None = None,
    ) -> tuple[dict[str, Any]]:
        manifest = _vsr_manifest()
        vcfg = manifest["vsr_config"]
        dit_path, _dit_roots = qf_vsr_common.resolve_model_file(
            dit_name,
            ("diffusion_models", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        vae_path, _vae_roots = qf_vsr_common.resolve_model_file(
            vae_name,
            ("vae", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        assert dit_path is not None and vae_path is not None

        dit_info = validate_vsr_dit_header(dit_path, manifest=manifest)
        validate_kvae3d_header(vae_path, manifest=manifest)
        sched_max_nfe = int(vcfg["max_piflow_nfe"]) if dit_info["is_distilled"] else int(vcfg["max_steps"])
        sched_overrides = load_companion_scheduler_config(
            dit_path, manifest=manifest, max_nfe=sched_max_nfe
        )

        lu_path: str | None = None
        available_lu_scales: frozenset[int] = frozenset()
        if isinstance(latent_upscaler_name, str) and latent_upscaler_name.strip().lower() not in ("", _NONE_CHOICE):
            lu_path, _lu_roots = qf_vsr_common.resolve_model_file(
                latent_upscaler_name,
                ("latent_upscale_models", "upscale_models", "diffusion_models"),
                folder_paths_mod=_folder_paths,
            )
            assert lu_path is not None
            available_lu_scales = validate_kandinsky_lu_header(lu_path, manifest=manifest)

        trained_nfe = int(vcfg["piflow_nfe"])
        min_steps = int(vcfg["min_steps"])
        max_steps = int(vcfg["max_steps"])
        if dit_info["is_distilled"]:
            if "nfe" in sched_overrides and int(sched_overrides["nfe"]) != trained_nfe:
                _log.warning(
                    "[QuantFunc] Companion scheduler_config.json requested nfe=%d on distilled checkpoint %r; "
                    "locking to trained nfe=%d",
                    int(sched_overrides["nfe"]),
                    dit_name,
                    trained_nfe,
                )
            eff_nfe = trained_nfe
        else:
            raw_nfe = sched_overrides.get("nfe")
            if raw_nfe is not None:
                eff_nfe = int(raw_nfe)
                if not (min_steps <= eff_nfe <= max_steps):
                    raise ValueError(
                        f"Companion scheduler_config.json nfe={eff_nfe} must be in [{min_steps}, {max_steps}] "
                        f"for non-distilled checkpoint {dit_name!r}"
                    )
            else:
                eff_nfe = int(vcfg["default_steps"])
        sampling_settings = {
            "nfe": eff_nfe,
            "shift": float(sched_overrides.get("shift", vcfg["piflow_shift"])),
            "eps": float(sched_overrides.get("eps", vcfg["piflow_eps"])),
            "final_step_size_scale": float(
                sched_overrides.get("final_step_size_scale", vcfg["piflow_final_step_size_scale"])
            ),
            "num_policy_substeps": int(
                sched_overrides.get("num_policy_substeps", vcfg["piflow_num_policy_substeps"])
            ),
            "euler_shift": float(sched_overrides.get("shift", vcfg["euler_shift"])),
        }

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
            family=_VSR_FAMILY,
            manifest=manifest,
            dit_path=dit_path,
            vae_path=vae_path,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_par,
            api_key=api_key,
            extra={
                "vae_arch": str(vcfg["vae_arch"]),
                "n_grid": int(dit_info["n_grid"]),
            },
            lib=_lib,
            runner=_runner,
            sm_probe=eff_sm_probe,
            device_count_probe=eff_count_probe,
        )
        lu_dev = int(bundle["primary_device_id"])
        lu_par = bundle.get("parallel_payload")
        lu_cfg = build_lu_create_config(
            offload_mode=bundle["offload_mode"],
            vram_budget_mb=bundle["vram_budget_mb"],
            parallel_payload=lu_par,
        )
        bundle["latent_upscaler_path"] = lu_path
        bundle["available_lu_scales"] = available_lu_scales
        bundle["lu_device_id"] = lu_dev
        bundle["lu_create_config"] = lu_cfg
        bundle["n_grid"] = int(dit_info["n_grid"])
        bundle["out_channels"] = int(dit_info["out_channels"])
        bundle["is_distilled"] = bool(dit_info["is_distilled"])
        bundle["sampling_settings"] = sampling_settings
        return (bundle,)


class QuantFuncKandinskyVideoSRUpscale:
    """Upscale video clips with Kandinsky 6.0 Video SR 2.0, sliding temporal windows, and synchronized audio."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Upscale video clips using QuantFunc Kandinsky 6.0 Video SR 2.0 with optional 3D latent upscaling, "
        "sliding temporal windows, exact frame-rate conversion, and synchronized audio passthrough."
    )
    RETURN_TYPES = ("IMAGE", "FLOAT", "AUDIO")
    RETURN_NAMES = ("images", "frame_rate", "audio")
    OUTPUT_TOOLTIPS = (
        "Upscaled video frames in ComfyUI IMAGE format (preserves RGBA alpha when present).",
        "Effective output frame rate in FPS (connect directly to CreateVideo.fps).",
        "Synchronized AUDIO trimmed to exact output video duration when provided.",
    )
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        vcfg = _vsr_manifest()["vsr_config"]
        frame_stride = int(vcfg["frame_align_stride"])
        return {
            "required": {
                "kandinsky_vsr_pipe": (
                    "QF_KANDINSKY_VSR_PIPE",
                    {"tooltip": "Kandinsky 6.0 Video SR pipeline bundle from QuantFuncKandinskyVideoSRLoader."},
                ),
                "images": (
                    "IMAGE",
                    {"tooltip": "Input video frames [F, H, W, 3|4] in [0, 1]."},
                ),
                "scale": (
                    list(_VSR_SCALES),
                    {"default": "2x", "tooltip": "Spatial upscale factor (2x, 2.25x, or 4x)."},
                ),
                "seed": (
                    "INT",
                    {
                        "default": int(vcfg["default_seed"]),
                        "min": 0,
                        "max": int(vcfg["max_seed"]),
                        "control_after_generate": True,
                        "tooltip": "Deterministic RNG seed for latent refinement.",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": int(vcfg["default_steps"]),
                        "min": int(vcfg["min_steps"]),
                        "max": int(vcfg["max_steps"]),
                        "step": 1,
                        "tooltip": "Refinement steps (distilled checkpoints run at 2 steps; teacher models use multi-step).",
                    },
                ),
            },
            "optional": {
                "frame_rate": (
                    "FLOAT",
                    {
                        "default": float(vcfg["target_fps"]),
                        "min": float(vcfg["min_fps"]),
                        "max": float(vcfg["max_fps"]),
                        "step": float(vcfg["fps_step"]),
                        "tooltip": "Input video FPS (clips above 24 FPS are rationally downsampled to 24 FPS).",
                    },
                ),
                "target_resolution": (
                    list(_VSR_TARGET_RESOLUTIONS),
                    {
                        "default": _NONE_CHOICE,
                        "tooltip": "Optional maximum output resolution cap (fits proportionally without upscaling).",
                    },
                ),
                "overlap": (
                    "FLOAT",
                    {
                        "default": float(vcfg["default_overlap"]),
                        "min": 0.0,
                        "max": float(vcfg["max_overlap"]),
                        "step": float(vcfg["overlap_step"]),
                        "tooltip": "Minimum spatial tile overlap fraction (0.0 uses flat weights).",
                    },
                ),
                "window_frames": (
                    "INT",
                    {
                        "default": int(vcfg["default_window_frames"]),
                        "min": int(vcfg["min_window_frames"]),
                        "max": int(vcfg["max_window_frames"]),
                        "step": frame_stride,
                        "tooltip": "Sliding temporal window length (1 + 8k frames).",
                    },
                ),
                "window_overlap": (
                    "INT",
                    {
                        "default": int(vcfg["default_window_overlap"]),
                        "min": 0,
                        "max": int(vcfg["max_window_overlap"]),
                        "step": frame_stride,
                        "tooltip": "Temporal overlap frames between consecutive windows (multiple of 8).",
                    },
                ),
                "stitch_mode": (
                    list(_VSR_STITCH_MODES),
                    {
                        "default": "pixels",
                        "tooltip": "Spatial tile blending domain ('pixels' matches reference; 'latent' decodes once).",
                    },
                ),
                "audio": (
                    "AUDIO",
                    {"tooltip": "Optional input audio track synchronized and trimmed to output video duration."},
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {"tooltip": "Optional execution multi-GPU config reconciled against loader device placement."},
                ),
            },
        }

    def upscale(
        self,
        kandinsky_vsr_pipe: Mapping[str, Any],
        images: Any,
        scale: str = "2x",
        seed: int | None = None,
        steps: int | None = None,
        frame_rate: float | int | Fraction | None = None,
        target_resolution: str = _NONE_CHOICE,
        overlap: float | None = None,
        window_frames: int | None = None,
        window_overlap: int | None = None,
        stitch_mode: str = "pixels",
        audio: Any = None,
        parallel_config: Mapping[str, Any] | None = None,
        *,
        preserve_audio: bool = True,
        _torch_mod: Any = None,
    ) -> tuple[Any, float, Any]:
        if _torch_mod is None:
            import torch as _torch_mod  # noqa: PLC0415
        if not isinstance(kandinsky_vsr_pipe, Mapping) or kandinsky_vsr_pipe.get("family") != _VSR_FAMILY:
            raise ValueError(
                f"QuantFuncKandinskyVideoSRUpscale requires a {_VSR_FAMILY!r} pipe bundle, "
                f"got {kandinsky_vsr_pipe.get('family') if isinstance(kandinsky_vsr_pipe, Mapping) else type(kandinsky_vsr_pipe).__name__!r}"
            )
        mf = kandinsky_vsr_pipe.get("manifest") or _vsr_manifest()
        vcfg = mf["vsr_config"]
        eff_lib = kandinsky_vsr_pipe.get("_lib")
        if eff_lib is not None and kandinsky_vsr_pipe.get("_runner") is None:
            qf_vsr_common.assert_kandinsky_sr_engine_version(eff_lib)

        qf_vsr_common.reconcile_execution_parallel_config(
            kandinsky_vsr_pipe,
            parallel_config,
            loader_hint="QuantFuncKandinskyVideoSRLoader",
            lib=eff_lib,
            runner=kandinsky_vsr_pipe.get("_runner"),
            lib_resolver=lambda: qf_vsr_common.try_resolve_native_lib(
                None, device_id=kandinsky_vsr_pipe.get("primary_device_id")
            ),
            forbidden_strategies=("ulysses_sp", "stage_split"),
        )

        rgb, alpha = validate_finite_comfy_images(
            images,
            min_dim=int(vcfg["min_resolution"]),
            torch_mod=_torch_mod,
        )
        max_res = int(vcfg.get("max_resolution", _vabi.vsr_limits().max_resolution))
        if int(rgb.shape[1]) > max_res or int(rgb.shape[2]) > max_res:
            raise ValueError(
                f"Kandinsky Video SR input dimensions ({int(rgb.shape[1])}x{int(rgb.shape[2])}) "
                f"exceed max_resolution={max_res}"
            )
        eff_seed = int(vcfg["default_seed"]) if seed is None else seed
        if isinstance(eff_seed, bool) or not isinstance(eff_seed, int) or not (0 <= eff_seed <= int(vcfg["max_seed"])):
            raise ValueError(f"seed must be an integer in [0, {int(vcfg['max_seed'])}], got {eff_seed!r}")
        is_distilled = bool(kandinsky_vsr_pipe.get("is_distilled", True))
        if steps is None:
            sched_map = kandinsky_vsr_pipe.get("sampling_settings")
            if (
                not is_distilled
                and isinstance(sched_map, Mapping)
                and "nfe" in sched_map
                and sched_map["nfe"] is not None
            ):
                eff_steps = sched_map["nfe"]
            else:
                eff_steps = int(vcfg["default_steps"])
        else:
            eff_steps = steps
        min_steps = int(vcfg["min_steps"])
        max_steps = int(vcfg["max_steps"])
        if isinstance(eff_steps, bool) or not isinstance(eff_steps, int) or not (min_steps <= eff_steps <= max_steps):
            raise ValueError(f"steps must be an integer in [{min_steps}, {max_steps}], got {eff_steps!r}")
        if is_distilled:
            locked_nfe = int(vcfg["piflow_nfe"])
            if eff_steps != locked_nfe:
                _log.warning(
                    "[QuantFunc] Kandinsky Video SR distilled checkpoint uses %d steps; overriding steps=%d -> %d",
                    locked_nfe,
                    eff_steps,
                    locked_nfe,
                )
                eff_steps = locked_nfe

        eff_ov = float(vcfg["default_overlap"]) if overlap is None else overlap
        if isinstance(eff_ov, bool) or not isinstance(eff_ov, (int, float)) or not math.isfinite(float(eff_ov)):
            raise ValueError(f"overlap must be a finite float in [0.0, {float(vcfg['max_overlap'])}], got {eff_ov!r}")
        eff_ov_f = float(eff_ov)
        if not (0.0 <= eff_ov_f <= float(vcfg["max_overlap"])):
            raise ValueError(f"overlap={eff_ov_f} out of range [0.0, {float(vcfg['max_overlap'])}]")

        if not isinstance(stitch_mode, str) or stitch_mode not in _VSR_STITCH_MODES:
            raise ValueError(f"stitch_mode must be one of {_VSR_STITCH_MODES}, got {stitch_mode!r}")

        eff_wf = int(vcfg["default_window_frames"]) if window_frames is None else window_frames
        eff_wo = int(vcfg["default_window_overlap"]) if window_overlap is None else window_overlap
        eff_fps_in = float(vcfg["target_fps"]) if frame_rate is None else frame_rate

        # Rational FPS downsampling (RGB and Alpha synchronized)
        rgb_down, alpha_down, out_fps, _frame_indices = downsample_video_fps_rational(
            rgb,
            eff_fps_in,
            target_fps=vcfg["target_fps"],
            alpha=alpha,
            manifest=mf,
            torch_mod=_torch_mod,
        )
        total_out_frames = int(rgb_down.shape[0])

        # Validate audio eagerly before expensive compute
        out_audio = validate_and_trim_vsr_audio(
            audio,
            expected_frames=total_out_frames,
            actual_frames=total_out_frames,
            out_fps=out_fps,
            preserve_audio=preserve_audio,
            torch_mod=_torch_mod,
        )

        # Single-source temporal window plan (also enforce manifest max_window_overlap cap)
        stride_f = int(vcfg["frame_align_stride"])
        max_cfg_wo = int(vcfg["max_window_overlap"])
        if isinstance(eff_wf, int) and not isinstance(eff_wf, bool):
            max_ov_bound: int | None = min(max_cfg_wo, eff_wf // 2)
        else:
            max_ov_bound = max_cfg_wo
        windows = qf_vsr_common.plan_temporal_windows(
            total_out_frames,
            eff_wf,
            eff_wo,
            min_window_frames=int(vcfg["min_window_frames"]),
            max_window_frames=int(vcfg["max_window_frames"]),
            window_stride=stride_f,
            max_overlap=max_ov_bound,
            overlap_stride=stride_f,
            family_label="Kandinsky Video SR",
        )

        in_h, in_w = int(rgb_down.shape[1]), int(rgb_down.shape[2])
        tiling_scale, total_scale, final_h, final_w = compute_vsr_target_size(
            in_h,
            in_w,
            scale,
            target_resolution=target_resolution,
            manifest=mf,
        )

        copy_chunk = max(1, min(int(vcfg["resize_frame_chunk"]), int(vcfg["temporal_scale"])))

        def _copy_frames_chunked(dst_slice: Any, src_win: Any) -> None:
            n_f = int(src_win.shape[0])
            for fi in range(0, n_f, copy_chunk):
                fj = min(n_f, fi + copy_chunk)
                chunk = src_win[fi:fj]
                if chunk.device != dst_slice.device or chunk.dtype != dst_slice.dtype:
                    chunk = chunk.to(device=dst_slice.device, dtype=dst_slice.dtype)
                dst_slice[fi:fj].copy_(chunk)

        out_frames: Any = None
        with _torch_mod.no_grad():
            if len(windows) == 1:
                win = windows[0]
                start = int(win["start"])
                count = int(win["count"])
                up_win = _run_vsr_window(
                    rgb_down[start : start + count],
                    pipe=kandinsky_vsr_pipe,
                    tiling_scale=tiling_scale,
                    total_scale=total_scale,
                    final_h=final_h,
                    final_w=final_w,
                    seed=eff_seed,
                    steps=eff_steps,
                    overlap=eff_ov_f,
                    stitch_mode=stitch_mode,
                    torch_mod=_torch_mod,
                )
                if up_win.device == rgb_down.device and up_win.dtype == _torch_mod.float32:
                    if up_win.is_contiguous():
                        out_frames = up_win
                    else:
                        out_frames = up_win.contiguous()
                        del up_win
                else:
                    out_frames = _torch_mod.empty(
                        (total_out_frames, final_h, final_w, int(vcfg["pixel_channels"])),
                        dtype=_torch_mod.float32,
                        device=rgb_down.device,
                    )
                    _copy_frames_chunked(out_frames, up_win)
                    del up_win
            else:
                out_frames = _torch_mod.zeros(
                    (total_out_frames, final_h, final_w, int(vcfg["pixel_channels"])),
                    dtype=_torch_mod.float32,
                    device=rgb_down.device,
                )
                for w_idx, win in enumerate(windows):
                    start = int(win["start"])
                    count = int(win["count"])
                    ov_prev = int(win["overlap_prev"])
                    skip_lead = int(win["skip_leading"])
                    win_rgb = rgb_down[start : start + count]
                    up_win = _run_vsr_window(
                        win_rgb,
                        pipe=kandinsky_vsr_pipe,
                        tiling_scale=tiling_scale,
                        total_scale=total_scale,
                        final_h=final_h,
                        final_w=final_w,
                        seed=eff_seed,
                        steps=eff_steps,
                        overlap=eff_ov_f,
                        stitch_mode=stitch_mode,
                        torch_mod=_torch_mod,
                    )

                    if w_idx == 0 or ov_prev == 0:
                        _copy_frames_chunked(out_frames[start : start + count], up_win)
                    else:
                        blend_len = max(0, ov_prev - skip_lead)
                        if blend_len > 0:
                            for bi in range(blend_len):
                                alpha_w = float(bi + 1) / float(blend_len + 1)
                                dst_i = start + skip_lead + bi
                                src_i = skip_lead + bi
                                src_f = up_win[src_i]
                                if src_f.device != out_frames.device or src_f.dtype != _torch_mod.float32:
                                    src_f = src_f.to(device=out_frames.device, dtype=_torch_mod.float32)
                                out_frames[dst_i].mul_(1.0 - alpha_w).add_(src_f, alpha=alpha_w)
                        if ov_prev < count:
                            _copy_frames_chunked(
                                out_frames[start + ov_prev : start + count],
                                up_win[ov_prev:],
                            )
                    del up_win

            if alpha_down is not None:
                up_alpha = qf_vsr_common.resize_alpha_like(alpha_down, final_h, final_w, torch_mod=_torch_mod)
                out_frames = _torch_mod.cat(
                    [out_frames, up_alpha.to(device=out_frames.device, dtype=_torch_mod.float32)],
                    dim=-1,
                )

        return (out_frames, float(out_fps), out_audio)
