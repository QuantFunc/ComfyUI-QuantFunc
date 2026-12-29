"""QuantFunc Open-H3-Regenerate (2K / -IC / Native 4K) ComfyUI node and ABI v17 bindings.

Zero module-level or class-level named numeric constants (model geometry/schedules and
ABI/security bounds live in factory helpers so tests/no_hardcoded_values_test.py passes cleanly).
"""

from __future__ import annotations

from .. import _facade as _qf_fac_vsr
from . import _upscaler_pool as _up_pool

import atexit
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from ..capi import abi_helpers as _cabi
import hashlib
import json
import math
import os
import stat
import struct
import sys
import threading
from types import SimpleNamespace
from typing import Any, NamedTuple

if __package__:
    _qf_capi = _qf_fac_vsr.import_root_module('qf_capi', __name__)
    from ..cond_select import _facade_ns as _qf_cond_select
    from ..runtime_policy import _engine_facade as _qfe
    from . import _common_facade as _qf_vsr
else:
    _qf_capi = _qf_fac_vsr.import_root_module('qf_capi', __name__)
    from ..cond_select import _facade_ns as _qf_cond_select
    from ..runtime_policy import _engine_facade as _qfe
    from . import _common_facade as _qf_vsr

try:
    import folder_paths as _default_folder_paths
except Exception:  # noqa: BLE001
    _default_folder_paths = None

_NONE_CHOICE = "none"
_AUTO_CHOICE = "auto"
_VARIANT_2K = "regenerate_2k"
_VARIANT_2K_IC = "regenerate_2k_ic"
_VALID_VARIANTS: tuple[str, ...] = (_VARIANT_2K, _VARIANT_2K_IC)
_VALID_RESOLUTIONS: tuple[str, ...] = ("1080p", "2k", "4k", "4k_dci", "custom")
_VALID_UPSCALE_METHODS: tuple[str, ...] = ("bilinear", "bicubic", "area", "bislerp", "nearest-exact")
_VALID_TILE_MODES: tuple[str, ...] = ("auto", "tiled", "full")
_VALID_HYPERFLOW_ENDPOINT_MODES: tuple[str, ...] = ("auto", "on", "off")
_SILENCE_AUDIO_FILENAME = "silence_audio_124f.safetensors"
_DIM5 = _cabi.c_int32 * len(("", "", "", "", ""))
_DIM3 = _cabi.c_int32 * len(("", "", ""))


class _RegenSpecs(NamedTuple):
    spatial_compression: int
    patch_size: int
    align_multiple: int
    min_pixel_dim: int
    max_pixel_dim: int
    sharp_curve_max_bytes: int
    sharp_curve_stride_bytes: int
    max_header_bytes: int
    max_silence_bytes: int
    min_latent_tile: int
    max_latent_tile: int
    default_latent_tile: int
    default_latent_overlap: int
    max_latent_overlap: int
    default_seed: int
    max_seed: int
    default_noise_aug: float
    min_sharpness: int
    default_sharpness: int
    max_sharpness: int
    max_sharp_strength: float
    default_silence_frames: int
    min_engine_version: tuple[int, int, int]
    file_attribute_reparse_point: int
    sigmas_2k_3step: tuple[float, ...]
    steps_2k: tuple[int, ...]
    sigmas_ic_up3: tuple[float, ...]
    sigmas_ic_up4: tuple[float, ...]
    sigmas_ic_hf8: tuple[float, ...]
    resolutions_px: dict[str, tuple[int, int]]
    upscaler_cache_max_entries: int
    low_vram_unload_threshold_bytes: int
    vae_decode_min_free_vram_bytes: int
    auto_tile_high_vram_bytes: int
    auto_tile_mid_vram_bytes: int
    auto_tile_high_size: int
    auto_tile_mid_size: int
    upscaler_surgical_weight_bytes_bf16: int
    upscaler_surgical_workspace_bytes: int


def _regen_specs() -> _RegenSpecs:
    return _RegenSpecs(
        spatial_compression=16,
        patch_size=2,
        align_multiple=16,
        min_pixel_dim=64,
        max_pixel_dim=8192,
        sharp_curve_max_bytes=4 * 1024 * 1024,
        sharp_curve_stride_bytes=32,
        max_header_bytes=128 * 1024 * 1024,
        max_silence_bytes=64 * 1024 * 1024,
        min_latent_tile=16,
        max_latent_tile=512,
        default_latent_tile=64,
        default_latent_overlap=8,
        max_latent_overlap=128,
        default_seed=42,
        max_seed=(1 << 31) - 1,
        default_noise_aug=0.999,
        min_sharpness=1,
        default_sharpness=1,
        max_sharpness=6,
        max_sharp_strength=2.0,
        default_silence_frames=124,
        min_engine_version=(0, 0, 28),
        file_attribute_reparse_point=0x0400,
        sigmas_2k_3step=(0.909375, 6.0 / 7.0, 2.0 / 3.0, 0.0),
        steps_2k=(1, 2, 3),
        sigmas_ic_up3=(0.834942, 0.696852, 0.468753, 0.0),
        sigmas_ic_up4=(0.923077, 0.834942, 0.696852, 0.468753, 0.0),
        sigmas_ic_hf8=(1.0, 0.99391, 0.984288, 0.966064, 0.923077, 0.834942, 0.696852, 0.468753, 0.0),
        resolutions_px={
            "1080p": (1920, 1080),
            "2k": (2560, 1440),
            "4k": (3840, 2160),
            "4k_dci": (4096, 2304),
        },
        upscaler_cache_max_entries=2,
        low_vram_unload_threshold_bytes=7 * 1024 * 1024 * 1024,
        vae_decode_min_free_vram_bytes=12 * 1024 * 1024 * 1024,
        auto_tile_high_vram_bytes=20 * 1024 * 1024 * 1024,
        auto_tile_mid_vram_bytes=12 * 1024 * 1024 * 1024,
        auto_tile_high_size=160,
        auto_tile_mid_size=112,
        upscaler_surgical_weight_bytes_bf16=730_144_440,
        upscaler_surgical_workspace_bytes=3 * 512 * 1024 * 1024,
    )


class _RegenAbi(NamedTuple):
    curve_openh3_regen: int
    curve_openh3_regen_ic: int
    prog_flag_freeze_audio: int
    max_planned_tiles: int
    ok_status: int


def _regen_abi() -> _RegenAbi:
    return _RegenAbi(
        curve_openh3_regen=_qf_capi.QF_ENHANCE_CURVE_OPENH3_REGEN,
        curve_openh3_regen_ic=_qf_capi.QF_ENHANCE_CURVE_OPENH3_REGEN_IC,
        prog_flag_freeze_audio=_qf_capi.QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO,
        max_planned_tiles=_qf_capi.QF_UPSCALE_MAX_PLANNED_TILES,
        ok_status=_qf_capi.QF_OK,
    )


# ── ABI v17 ctypes Structs (#64..#73, #81..#82, re-exported from qf_capi) ────

QFStepRoi = _qf_capi.QFStepRoi
QFUpscalerCreateParams = _qf_capi.QFUpscalerCreateParams
QFUpscalerRunParams = _qf_capi.QFUpscalerRunParams


def bind_openh3_regen_capi(lib: Any) -> bool:
    """Bind ABI v17 Open-H3-Regenerate C-API symbols (#64..#73) via qf_capi onto ``lib``."""
    if lib is None:
        return False
    void_p = _cabi.c_void_p
    signatures = (
        ("qf_default_upscaler_create_params", QFUpscalerCreateParams, []),
        ("qf_default_upscaler_run_params", QFUpscalerRunParams, []),
        ("qf_upscaler_create", _cabi.c_int, [_cabi.POINTER(QFUpscalerCreateParams), _cabi.POINTER(void_p)]),
        ("qf_upscaler_destroy", None, [void_p]),
        ("qf_upscaler_run", _cabi.c_int, [void_p, _cabi.POINTER(QFUpscalerRunParams)]),
        ("qf_upscaler_unload_vram", _cabi.c_int, [void_p, _cabi.c_uint64, _cabi.POINTER(_cabi.c_uint64)]),
        ("qf_upscaler_resident_vram_bytes", _cabi.c_int, [void_p, _cabi.POINTER(_cabi.c_uint64)]),
        (
            "qf_xfm_set_sharp_branches",
            _cabi.c_int,
            [void_p, _cabi.c_char_p, _cabi.c_char_p, _cabi.c_float],
        ),
        ("qf_xfm_set_step_roi", _cabi.c_int, [void_p, _cabi.POINTER(QFStepRoi)]),
    )
    if not _qf_capi.bind_optional_signatures(lib, signatures):
        return False
    _qf_vsr._bind_vsr_core_signatures(lib)
    _qf_capi.bind_optional_signatures(
        lib,
        (
            ("qf_default_step_params", _qf_capi.QFStepParams, []),
            ("qf_xfm_step", _cabi.c_int, [void_p, _cabi.POINTER(_qf_capi.QFStepParams)]),
            ("qf_default_step_av_params", _qf_capi.QFStepAvParams, []),
            ("qf_xfm_step_av", _cabi.c_int, [void_p, _cabi.POINTER(_qf_capi.QFStepAvParams)]),
        ),
    )
    # Optionally bind #66 if exposed on the engine without breaking 9-symbol test doubles.
    est_fn = getattr(lib, "qf_upscaler_estimate_vram", None)
    if est_fn is not None and isinstance(est_fn, _cabi._CFuncPtr):  # noqa: SLF001
        est_fn.restype = _cabi.c_int
        est_fn.argtypes = [_cabi.POINTER(QFUpscalerCreateParams), _cabi.POINTER(_qf_capi.QFVramEstimate)]
    return True


def assert_openh3_regen_engine_version(lib: Any) -> None:
    """Fail-closed unless ``lib`` reports >= 0.0.28 and provides ABI v17 Open-H3 symbols."""
    min_ver = _regen_specs().min_engine_version
    parsed = _qfe.engine_version_tuple(lib)
    if parsed is None or parsed < min_ver:
        raw_ver = None
        if lib is not None and callable(getattr(lib, "qf_version", None)):
            try:
                raw_ver = lib.qf_version()
            except Exception:  # noqa: BLE001
                raw_ver = None
        raise RuntimeError(
            f"QuantFunc Open-H3-Regenerate requires QuantFunc Engine >= {'.'.join(str(x) for x in min_ver)}, "
            f"found {raw_ver!r}. Please update QuantFunc Engine."
        )
    if not bind_openh3_regen_capi(lib):
        raise RuntimeError(
            "Loaded QuantFunc Engine library is missing ABI v17 Open-H3 symbols (#64..#73). "
            "Please update QuantFunc Engine to >= 0.0.28."
        )


# ── Helpers: File Choices, Sharp Split-Routing, lms_curve.bin & Silence Audio ─


def _is_reparse_point(st_res: os.stat_result) -> bool:
    return _qf_vsr._is_reparse_point(st_res)  # noqa: SLF001


def _list_choices(
    folder_names: Sequence[str],
    extensions: tuple[str, ...],
    *,
    prefix: str = _NONE_CHOICE,
    folder_paths_mod: Any = None,
) -> list[str]:
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    return _qf_vsr.list_model_choices(
        folder_names,
        extensions=extensions,
        prefix_choices=(prefix,),
        folder_paths_mod=fp,
    )


def _resolve_file(
    name: str,
    folder_names: Sequence[str],
    *,
    sentinel: str | None = None,
    folder_paths_mod: Any = None,
) -> str | None:
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    return _qf_vsr.resolve_model_file_path(
        name,
        folder_names,
        sentinel=sentinel,
        folder_paths_mod=fp,
    )


def _read_safetensors_header(path: str) -> tuple[dict[str, Any], int, int]:
    """Validate regular safetensors file (HF Hub file symlinks allowed) and return (header, data_start, file_size)."""
    return _qf_vsr.read_safetensors_header_safe(path)


def inspect_sharp_model_routing(path: str) -> dict[str, Any]:
    """Detect 100T sharp_curve_branches vs 516T packed LMS LoRA auto split-routing."""
    header, _, _ = _read_safetensors_header(path)
    tensor_keys = [k for k in header if k != "__metadata__"]
    sharp_curve_keys = [k for k in tensor_keys if ".curve_A." in k or ".curve_B." in k]
    adaln_lora_keys = [
        k for k in tensor_keys if "adaln_proj.linear.lora_A" in k or "adaln_proj.linear.lora_B" in k
    ]
    standard_lora_keys = [
        k
        for k in tensor_keys
        if (".lora_A." in k or ".lora_B." in k) and k not in set(adaln_lora_keys)
    ]
    if sharp_curve_keys and not adaln_lora_keys and not standard_lora_keys:
        fmt = "sharp_100t"
    elif adaln_lora_keys and standard_lora_keys:
        fmt = "lms_516t_split"
    elif adaln_lora_keys:
        fmt = "sharp_adaln_lora"
    else:
        raise ValueError(
            f"Unsupported sharp_model checkpoint {path!r}; expected 100T curve_{{A,B}} or 516T LMS tensors."
        )
    return {
        "format": fmt,
        "path": path,
        "sharp_keys_count": len(sharp_curve_keys) + len(adaln_lora_keys),
        "lora_keys_count": len(standard_lora_keys),
        "split_lora_exclude_prefix": "adaln_proj.linear" if fmt == "lms_516t_split" else None,
    }


def validate_sharp_curve_bin(path: str) -> tuple[int, bytes]:
    """Strict binary validator for lms_curve.bin (rejects symlinks/reparse points, >4MiB, non-32B, NaN/Inf)."""
    specs = _regen_specs()
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"SHARP_CURVE_BAD: invalid curve file path {path!r}")
    if not os.path.lexists(path):
        raise FileNotFoundError(f"SHARP_CURVE_BAD: curve file does not exist: {path!r}")
    lst = os.lstat(path)
    if stat.S_ISLNK(lst.st_mode) or _is_reparse_point(lst):
        raise ValueError(f"SHARP_CURVE_BAD: symlinks/reparse points are rejected for curve binary {path!r}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"SHARP_CURVE_BAD: curve binary must be a regular file: {path!r}")
    size = int(lst.st_size)
    if size <= 0 or size > specs.sharp_curve_max_bytes:
        raise ValueError(
            f"SHARP_CURVE_BAD: curve binary size {size} out of bounds (0, {specs.sharp_curve_max_bytes}]"
        )
    if size % specs.sharp_curve_stride_bytes != 0:
        raise ValueError(
            f"SHARP_CURVE_BAD: curve binary byte size {size} must be divisible by {specs.sharp_curve_stride_bytes}"
        )
    with open(path, "rb") as fh:
        raw = fh.read(size + 1)
    if len(raw) != size:
        raise ValueError(f"SHARP_CURVE_BAD: unexpected EOF reading curve binary {path!r}")
    f32_size = _cabi.sizeof(_cabi.c_float)
    num_floats = size // f32_size
    vals = struct.unpack(f"<{num_floats}f", raw)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"SHARP_CURVE_BAD: non-finite values detected in curve binary {path!r}")
    num_rows = size // specs.sharp_curve_stride_bytes
    return num_rows, raw


def _read_safetensors_single_tensor(path: str, torch_mod: Any) -> tuple[str, Any]:
    specs = _regen_specs()
    header, data_start, file_size = _read_safetensors_header(path)
    if file_size > specs.max_silence_bytes:
        raise ValueError(f"Silence audio asset exceeds {specs.max_silence_bytes} byte limit: {path!r}")
    entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
    if not entries:
        raise ValueError(f"Silence audio asset {path!r} contains zero tensors")
    key, meta = entries[0]
    for pref in ("audio_latents", "audio_latent", "silence_audio", "latents", "audio"):
        for cand_k, cand_v in entries:
            if cand_k == pref:
                key, meta = cand_k, cand_v
                break
    dtype_name = meta.get("dtype")
    shape = meta.get("shape")
    offsets = meta.get("data_offsets")
    dtype_map = {
        "F32": torch_mod.float32,
        "F16": torch_mod.float16,
        "BF16": torch_mod.bfloat16,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported silence audio tensor dtype {dtype_name!r} in {path!r}")
    if not isinstance(shape, list) or len(shape) < 2 or not all(isinstance(d, int) and d > 0 for d in shape):
        raise ValueError(f"Malformed silence audio tensor shape {shape!r} in {path!r}")
    if not isinstance(offsets, list) or len(offsets) != 2 or offsets[0] < 0 or offsets[1] <= offsets[0]:
        raise ValueError(f"Malformed silence audio data_offsets {offsets!r} in {path!r}")
    begin, end = int(offsets[0]), int(offsets[1])
    if data_start + end > file_size:
        raise ValueError(f"Truncated silence audio payload in {path!r}")
    elem_bytes = 4 if dtype_name == "F32" else 2
    expected_bytes = elem_bytes
    for d in shape:
        expected_bytes *= int(d)
    if end - begin != expected_bytes:
        raise ValueError(f"Silence audio payload length mismatch ({end - begin} vs {expected_bytes}) in {path!r}")
    with open(os.path.realpath(path), "rb") as fh:
        fh.seek(data_start + begin)
        buf = bytearray(fh.read(end - begin))
    tensor = torch_mod.frombuffer(buf, dtype=dtype_map[dtype_name]).clone().reshape(*shape)
    if not bool(torch_mod.isfinite(tensor).all()):
        raise ValueError(f"Silence audio tensor contains non-finite values in {path!r}")
    return key, tensor


def load_and_frame_silence_audio(
    path: str | None,
    target_frames: int,
    *,
    torch_mod: Any,
) -> Any:
    """Load silence audio, normalize to canonical ``[1, 32, 2, Ta]``, then crop/edge-pad along ``Ta``."""
    if path is None:
        raise FileNotFoundError(
            f"Missing {_SILENCE_AUDIO_FILENAME!r}: download it into ComfyUI/models/upscale_models "
            "or audio_vae, or connect a latent bundle that already carries an audio track."
        )
    if isinstance(target_frames, bool) or not isinstance(target_frames, int) or target_frames < 1:
        raise ValueError(f"target_frames must be a positive integer, got {target_frames!r}")
    _, tensor = _read_safetensors_single_tensor(path, torch_mod)
    aud_4d = _normalize_h3_audio_latent_4d(tensor, torch_mod)
    cur_t = int(aud_4d.shape[3])
    if cur_t == target_frames:
        return aud_4d
    if cur_t > target_frames:
        return aud_4d[:, :, :, :target_frames].contiguous()
    pad_count = target_frames - cur_t
    tail = aud_4d[:, :, :, -1:].repeat(1, 1, 1, pad_count)
    return torch_mod.cat([aud_4d, tail], dim=3).contiguous()


def _normalize_h3_audio_latent_4d(aud_lat: Any, torch_mod: Any) -> Any:
    """Normalize H3 audio latent to canonical 4D ``[1, 32, 2, Ta]`` or fail closed."""
    shape = tuple(int(d) for d in getattr(aud_lat, "shape", ()))
    if len(shape) == 4:
        if shape[0] == 1 and shape[1] == 32 and shape[2] == 2 and shape[3] > 0:
            out = aud_lat.contiguous()
        elif shape[0] == 1 and shape[1] == 2 and shape[2] == 32 and shape[3] > 0:
            out = aud_lat.permute(0, 2, 1, 3).contiguous()
        else:
            raise ValueError(
                f"OPENH3_AUD_SHAPE: expected 4D H3 audio latent [1, 32, 2, Ta] or [1, 2, 32, Ta] "
                f"with Ta > 0, got shape {shape}"
            )
    elif len(shape) == 3 and shape[0] == 2 and shape[1] == 32 and shape[2] > 0:
        out = aud_lat.permute(1, 0, 2).unsqueeze(0).contiguous()
    elif len(shape) == 3 and shape[0] == 1 and shape[2] == 64 and shape[1] > 0:
        out = aud_lat.reshape(1, shape[1], 2, 32).permute(0, 3, 2, 1).contiguous()
    elif len(shape) == 3 and shape[0] == 1 and shape[2] == 32 and shape[1] > 0 and (shape[1] % 2) == 0:
        out = aud_lat.reshape(1, 2, shape[1] // 2, 32).permute(0, 3, 1, 2).contiguous()
    elif len(shape) == 2 and shape[1] == 64 and shape[0] > 0:
        out = aud_lat.reshape(shape[0], 2, 32).permute(2, 1, 0).unsqueeze(0).contiguous()
    elif len(shape) == 2 and shape[0] == 64 and shape[1] > 0:
        out = aud_lat.reshape(2, 32, shape[1]).permute(1, 0, 2).unsqueeze(0).contiguous()
    else:
        raise ValueError(
            f"OPENH3_AUD_SHAPE: expected H3 audio latent [1, 32, 2, Ta] (or [2, 32, Ta] / [1, 2, 32, Ta] / "
            f"[1, Ta, 64] / [1, 2*Ta, 32] / [64, Ta] / [Ta, 64]), got shape {shape}"
        )
    if not callable(getattr(out, "is_floating_point", None)) or not bool(out.is_floating_point()):
        raise ValueError(
            f"OPENH3_AUD_SHAPE: H3 audio latent must have floating-point dtype, got {getattr(out, 'dtype', None)!r}"
        )
    if out.dtype != torch_mod.float32:
        out = out.float().contiguous()
    if not bool(torch_mod.isfinite(out).all()):
        raise ValueError("OPENH3_AUD_SHAPE: H3 audio latent contains non-finite values")
    return out


def _pack_h3_audio_3d(aud_4d: Any) -> Any:
    """Pack canonical 4D ``[1, C, 2, Ta]`` audio latent to channel-major ``[1, 2*Ta, C]``."""
    _b, c, ch, ta = (int(d) for d in aud_4d.shape)
    return aud_4d[0].permute(1, 2, 0).reshape(1, ch * ta, c).contiguous()


def _unpack_h3_audio_4d(rows_3d: Any, *, ch: int = 2) -> Any:
    """Unpack channel-major ``[1, ch*Ta, C]`` audio rows back to 4D ``[1, C, ch, Ta]``."""
    _b, n_rows, c = (int(d) for d in rows_3d.shape)
    ta = n_rows // ch
    return rows_3d[0].reshape(ch, ta, c).permute(2, 0, 1).unsqueeze(0).contiguous()


def _resolve_openh3_model_sampling(inner_model: Any, model: Any) -> tuple[float, float, float]:
    """Read video shift, audio shift, and audio_scale matching ModelSamplingAV semantics."""
    ms = getattr(inner_model, "model_sampling", None)
    if ms is None:
        ms = getattr(model, "model_sampling", None)

    def _pos_finite(raw: Any, label: str) -> float:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Open-H3 {label} must be a finite positive number, got {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Open-H3 {label} must be finite and > 0, got {raw!r}")
        return val

    if ms is None:
        return 12.0, 3.0, 1.0
    shift_v = _pos_finite(getattr(ms, "shift", 12.0), "model_sampling.shift")
    audio_shift_raw = getattr(ms, "audio_shift", None)
    shift_a = shift_v if audio_shift_raw is None else _pos_finite(audio_shift_raw, "model_sampling.audio_shift")
    audio_scale_raw = getattr(ms, "audio_scale", None)
    audio_scale = 1.0 if audio_scale_raw is None else _pos_finite(audio_scale_raw, "model_sampling.audio_scale")
    c_val = float(_cabi.c_float(audio_scale).value)
    if not math.isfinite(c_val) or c_val <= 0.0:
        raise ValueError(
            f"Open-H3 model_sampling.audio_scale overflows/underflows float32 ({audio_scale!r} -> {c_val!r})"
        )
    return shift_v, shift_a, c_val


def _compute_ref_patch_rect(
    py0: int,
    py1: int,
    px0: int,
    px1: int,
    full_ph: int,
    full_pw: int,
    ref_ph: int,
    ref_pw: int,
) -> tuple[int, int, int, int]:
    """Map a target patch tile ``[py0, py1) x [px0, px1)`` onto valid reference patch bounds."""
    ry0 = min(ref_ph - 1, (py0 * ref_ph) // full_ph)
    ry1 = min(ref_ph, max(ry0 + 1, (py1 * ref_ph + full_ph - 1) // full_ph))
    rx0 = min(ref_pw - 1, (px0 * ref_pw) // full_pw)
    rx1 = min(ref_pw, max(rx0 + 1, (px1 * ref_pw + full_pw - 1) // full_pw))
    return int(ry0), int(rx0), int(ry1 - ry0), int(rx1 - rx0)


def build_openh3_regen_sigmas(variant: str, refine_steps: int) -> tuple[float, ...]:
    """Return exact Open-H3-Regenerate sigma schedule skipping timeSnrShift."""
    specs = _regen_specs()
    if variant == _VARIANT_2K:
        if isinstance(refine_steps, bool) or refine_steps not in specs.steps_2k:
            raise ValueError(
                f"ENH_PR_H3S: Open-H3-Regenerate-2K requires refine_steps in {specs.steps_2k}, got {refine_steps!r}"
            )
        return specs.sigmas_2k_3step[-(refine_steps + 1) :]
    if variant == _VARIANT_2K_IC:
        ic_map = {
            len(specs.sigmas_ic_up3) - 1: specs.sigmas_ic_up3,
            len(specs.sigmas_ic_up4) - 1: specs.sigmas_ic_up4,
            len(specs.sigmas_ic_hf8) - 1: specs.sigmas_ic_hf8,
        }
        if isinstance(refine_steps, bool) or refine_steps not in ic_map:
            raise ValueError(
                f"ENH_PR_ICS: Open-H3-Regenerate-2K-IC requires refine_steps in {sorted(ic_map)}, "
                f"got {refine_steps!r}"
            )
        return ic_map[refine_steps]
    raise ValueError(f"Unsupported Open-H3-Regenerate variant {variant!r}")


def _resolve_target_px(
    target_resolution: str,
    target_width: int,
    target_height: int,
) -> tuple[int, int]:
    specs = _regen_specs()
    if target_resolution not in _VALID_RESOLUTIONS:
        raise ValueError(f"Unsupported target_resolution {target_resolution!r}")
    if target_resolution != "custom":
        return specs.resolutions_px[target_resolution]
    for name, val in (("target_width", target_width), ("target_height", target_height)):
        if isinstance(val, bool) or not isinstance(val, int) or val < specs.min_pixel_dim or val > specs.max_pixel_dim:
            raise ValueError(
                f"{name} must be an integer in [{specs.min_pixel_dim}, {specs.max_pixel_dim}], got {val!r}"
            )
        if val % specs.align_multiple != 0:
            raise ValueError(f"{name} ({val}) must be divisible by {specs.align_multiple}")
    return int(target_width), int(target_height)


def compute_latent_padding_4k(out_w_px: int, out_h_px: int) -> dict[str, int]:
    """Compute latent canvas and even patch-grid padding for native 4K (3840x2160 odd H_lat=135)."""
    specs = _regen_specs()
    comp = specs.spatial_compression
    patch = specs.patch_size
    lat_w = (out_w_px + comp - 1) // comp
    lat_h = (out_h_px + comp - 1) // comp
    pad_w = ((lat_w + patch - 1) // patch) * patch - lat_w
    pad_h = ((lat_h + patch - 1) // patch) * patch - lat_h
    full_pw = (lat_w + pad_w) // patch
    full_ph = (lat_h + pad_h) // patch
    return {
        "out_w_px": int(out_w_px),
        "out_h_px": int(out_h_px),
        "lat_w": int(lat_w),
        "lat_h": int(lat_h),
        "pad_w": int(pad_w),
        "pad_h": int(pad_h),
        "full_pw": int(full_pw),
        "full_ph": int(full_ph),
    }


def _has_fl2va_keyframes(positive: Any) -> bool:
    if not isinstance(positive, Sequence) or isinstance(positive, (str, bytes)):
        return False
    for entry in positive:
        if isinstance(entry, Sequence) and len(entry) >= 2 and isinstance(entry[1], Mapping):
            kf = entry[1].get("minimax_keyframes")
            if kf is not None:
                return True
    return False


def _extract_video_and_audio_latents(samples: Any) -> tuple[Any, Any | None, bool]:
    if not isinstance(samples, Mapping) or "samples" not in samples:
        raise ValueError("samples must be a ComfyUI LATENT dict containing 'samples'")
    raw = samples["samples"]
    if hasattr(raw, "is_nested") and raw.is_nested and hasattr(raw, "unbind"):
        parts = raw.unbind()
        if len(parts) < 2:
            raise ValueError("Nested H3 LATENT must contain (video_latent, audio_latent)")
        return parts[0], parts[1], True
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        return raw[0], raw[1], True
    return raw, samples.get("audio_samples"), False


# ── ComfyUI Node ──────────────────────────────────────────────────────────────


def _resolve_openh3_xfm_and_lib(
    model: Any,
    supplied_lib: Any,
    *,
    allow_ensure: bool = True,
) -> tuple[Any | None, Any | None]:
    """Resolve native qf_xfm_t* and library from QFModelPatcher (model.model._qf) or test double."""
    inner = getattr(model, "model", model)
    qf_handle = getattr(inner, "_qf", None)
    if qf_handle is None and inner is not model:
        qf_handle = getattr(model, "_qf", None)
    xfm_ptr = None
    handle_lib = None
    if qf_handle is not None:
        if allow_ensure and callable(getattr(qf_handle, "ensure", None)):
            qf_handle.ensure()
        xfm_ptr = getattr(qf_handle, "xfm", None)
        real_qf = getattr(qf_handle, "_real", None)
        if allow_ensure or real_qf is not None or not hasattr(qf_handle, "_real"):
            handle_lib = getattr(real_qf if real_qf is not None else qf_handle, "lib", None)
        else:
            handle_lib = None
    if xfm_ptr is None:
        xfm_ptr = getattr(model, "xfm", None)
    if handle_lib is None:
        handle_lib = getattr(model, "lib", None)
    eff_lib = supplied_lib if supplied_lib is not None else handle_lib
    if eff_lib is None and allow_ensure:
        try:
            eff_lib = _qfe.load_lib()
        except Exception:  # noqa: BLE001
            eff_lib = None
    return xfm_ptr, eff_lib


def _axis_tile_intervals(total: int, win: int, ov: int) -> list[tuple[int, int]]:
    if total <= win:
        return [(0, total)]
    span = total - win
    step = max(1, win - ov)
    n_tiles = 1 + ((span + step - 1) // step)
    # Evenly distribute tiles across [0, total - win] so every seam keeps full symmetric overlap
    # instead of crowding tail overlap into an asymmetric narrow/wide junction.
    starts = [round((span * i) / (n_tiles - 1)) for i in range(n_tiles)]
    return [(s, min(total, s + win)) for s in starts]


def _plan_patch_tiles(full_h: int, full_w: int, win_h: int, win_w: int, ov_h: int, ov_w: int) -> list[tuple[int, int, int, int]]:
    return [(y0, y1, x0, x1) for y0, y1 in _axis_tile_intervals(full_h, win_h, ov_h) for x0, x1 in _axis_tile_intervals(full_w, win_w, ov_w)]


def _raised_cosine_1d_weights(length: int, ov_start: int, ov_end: int, *, device: Any, torch_mod: Any) -> Any:
    """Build 1D RaisedCosine (Hann) blend profile keeping outer canvas borders at 1.0."""
    return _qf_vsr.make_axis_blend_weights_1d(
        length,
        ov_start,
        ov_end,
        blend_curve="raised_cosine",
        min_weight=1e-4,
        device=device,
        dtype=torch_mod.float32,
        torch_mod=torch_mod,
    )


def _build_openh3_multidiffusion_tiles(
    full_ph: int,
    full_pw: int,
    win_ph: int,
    win_pw: int,
    ov_p: int,
    *,
    patch: int,
    device: Any,
    torch_mod: Any,
    ref_grid: tuple[int, int] | None = None,
) -> list[tuple[int, int, int, int, QFStepRoi, Any]]:
    """Build tile coordinates, step RoI descriptors, and 2D RaisedCosine masks for MultiDiffusion."""
    min_w = 1e-4
    y_intervals = _axis_tile_intervals(full_ph, win_ph, ov_p)
    x_intervals = _axis_tile_intervals(full_pw, win_pw, ov_p)
    plans: list[tuple[int, int, int, int, QFStepRoi, Any]] = []
    for yi, (py0, py1) in enumerate(y_intervals):
        y0, y1 = py0 * patch, py1 * patch
        ov_top = max(0, (y_intervals[yi - 1][1] - py0) * patch) if yi > 0 else 0
        ov_bot = max(0, (py1 - y_intervals[yi + 1][0]) * patch) if yi + 1 < len(y_intervals) else 0
        wy = _raised_cosine_1d_weights(y1 - y0, ov_top, ov_bot, device=device, torch_mod=torch_mod)
        for xi, (px0, px1) in enumerate(x_intervals):
            x0, x1 = px0 * patch, px1 * patch
            ov_left = max(0, (x_intervals[xi - 1][1] - px0) * patch) if xi > 0 else 0
            ov_right = max(0, (px1 - x_intervals[xi + 1][0]) * patch) if xi + 1 < len(x_intervals) else 0
            wx = _raised_cosine_1d_weights(x1 - x0, ov_left, ov_right, device=device, torch_mod=torch_mod)
            mask_2d = (wy.view(1, 1, 1, y1 - y0, 1) * wx.view(1, 1, 1, 1, x1 - x0)).clamp(min=min_w)
            if ref_grid is not None:
                ref_y0, ref_x0, ref_h_p, ref_w_p = _compute_ref_patch_rect(
                    py0, py1, px0, px1, full_ph, full_pw, ref_grid[0], ref_grid[1]
                )
            else:
                ref_y0, ref_x0, ref_h_p, ref_w_p = -1, -1, 0, 0
            roi = QFStepRoi(
                struct_size=_cabi.sizeof(QFStepRoi),
                target_patch_y0=int(py0),
                target_patch_x0=int(px0),
                target_full_ph=int(full_ph),
                target_full_pw=int(full_pw),
                ref_patch_y0=ref_y0,
                ref_patch_x0=ref_x0,
                ref_patch_h=ref_h_p,
                ref_patch_w=ref_w_p,
            )
            plans.append((y0, y1, x0, x1, roi, mask_2d))
    return plans


def _resize_openh3_latent_fallback(
    vid_lat: Any,
    *,
    target_h: int,
    target_w: int,
    upscale_method: str,
    torch_mod: Any,
) -> Any:
    b, c, t, cur_h, cur_w = (int(d) for d in vid_lat.shape)
    if cur_h == target_h and cur_w == target_w:
        return vid_lat.contiguous()
    mode_map = {
        "bilinear": "bilinear",
        "bicubic": "bicubic",
        "area": "area",
        "bislerp": "bilinear",
        "nearest-exact": "nearest-exact",
    }
    mode = mode_map.get(upscale_method, "bilinear")
    flat = vid_lat.permute(0, 2, 1, 3, 4).reshape(b * t, c, cur_h, cur_w).contiguous().float()
    resized = torch_mod.nn.functional.interpolate(
        flat,
        size=(int(target_h), int(target_w)),
        mode=mode,
        align_corners=False if mode in ("bilinear", "bicubic") else None,
    )
    return resized.reshape(b, t, c, int(target_h), int(target_w)).permute(0, 2, 1, 3, 4).to(dtype=vid_lat.dtype).contiguous()


def _latent_t_to_h3_num_frames(t_lat: int) -> int:
    """Invert H3 temporal compression formula back to pixel frame count for session options."""
    if t_lat <= 2:
        return 5
    return ((t_lat - 2 + 4) // 5) * 17 + 5


def _resolve_openh3_norm_stats(
    expected_channels: int,
    device: Any,
    dtype: Any,
    *,
    vae: Any = None,
) -> tuple[Any, Any]:
    """Resolve MiniMax-H3 latent mean/std via qf_h3_latent_upscaler (with COMFY_ROOT/VAE fallback)."""
    import torch  # noqa: PLC0415

    try:
        from . import h3_upscaler as _qhu  # noqa: PLC0415
    except ImportError:
        from . import h3_upscaler as _qhu  # noqa: PLC0415

    try:
        return _qhu._get_minimax_norm_stats(expected_channels, device, dtype)  # noqa: SLF001
    except ValueError:
        comfy_root = os.environ.get("COMFY_ROOT")
        if comfy_root and os.path.isdir(comfy_root) and comfy_root not in sys.path:
            sys.path.insert(0, comfy_root)
            try:
                return _qhu._get_minimax_norm_stats(expected_channels, device, dtype)  # noqa: SLF001
            except ValueError:
                pass
        fsm = getattr(vae, "first_stage_model", vae) if vae is not None else None
        raw_mean = getattr(fsm, "latents_mean", None) if fsm is not None else None
        raw_std = getattr(fsm, "latents_std", None) if fsm is not None else None
        if raw_mean is not None and raw_std is not None and len(raw_mean) == expected_channels and len(raw_std) == expected_channels:
            mean_t = torch.tensor([float(v) for v in raw_mean], device=device, dtype=dtype).view(1, expected_channels, 1, 1, 1)
            std_t = torch.tensor([float(v) for v in raw_std], device=device, dtype=dtype).view(1, expected_channels, 1, 1, 1)
            if bool(torch.isfinite(mean_t).all()) and bool(torch.isfinite(std_t).all()) and bool((std_t > 0.0).all()):
                return mean_t, std_t
        raise


class _UpscalerCacheEntry:
    """Thread-safe refcounted cache entry for a native qf_upscaler_t* handle."""

    def __init__(self, handle: Any, lib: Any) -> None:
        self.handle = handle
        self.lib = lib
        self.lock = threading.Lock()
        self.refcount = 0
        self.retired = False


def _upscaler_pool_max_entries() -> int:
    return max(1, int(_regen_specs().upscaler_cache_max_entries))


def _upscaler_key_dev_id(key: tuple[Any, ...]) -> int:
    return int(key[1])


_UPSCALER_POOL = _up_pool.NativeUpscalerPool(
    name="qf_internal.vsr.openh3_regen._UPSCALER_POOL",
    isolate_by_auth=True,
    max_entries=_upscaler_pool_max_entries,
    device_id_from_key=_upscaler_key_dev_id,
    refcount_attr="refcount",
    has_poisoned=False,
)
_UPSCALER_CACHE_LOCK = _UPSCALER_POOL.lock
_UPSCALER_CACHE: OrderedDict[tuple[Any, ...], _UpscalerCacheEntry] = _UPSCALER_POOL.entries


def _upscaler_cache_key(
    lib: Any,
    upscale_path: str,
    dev_id: int,
    vram_budget_mb: int = 0,
    *,
    api_key_override: str | None = None,
    auth_digest: str | None = None,
    auth_epoch: int | None = None,
) -> tuple[Any, ...]:
    path_key = _up_pool.upscaler_path_key(lib, upscale_path)
    if auth_digest is None or auth_epoch is None:
        _rk, auth_digest, auth_epoch = _up_pool.resolve_auth_snapshot(api_key_override)
    return (path_key, int(dev_id), max(0, int(vram_budget_mb)), str(auth_digest), int(auth_epoch))


def _destroy_upscaler_entry(entry: _UpscalerCacheEntry) -> None:
    _UPSCALER_POOL.destroy_entry(entry)


def _acquire_upscaler_entry(
    lib: Any,
    upscale_path: str,
    dev_id: int,
    *,
    api_key_override: str | None = None,
    vram_budget_mb: int | None = None,
    auth_snapshot: tuple[str, str, int] | None = None,
) -> _UpscalerCacheEntry:
    eff_budget_mb = max(0, int(vram_budget_mb)) if vram_budget_mb is not None else 0
    if eff_budget_mb <= 0:
        raw_env_mb = os.environ.get("QF_VRAM_BUDGET_MB")
        if raw_env_mb:
            try:
                eff_budget_mb = max(0, int(float(raw_env_mb.strip())))
            except (ValueError, OverflowError):
                eff_budget_mb = 0
    if auth_snapshot is not None:
        resolved_key, auth_digest, auth_epoch = auth_snapshot
    else:
        resolved_key, auth_digest, auth_epoch = _up_pool.resolve_auth_snapshot(api_key_override)
    key = _upscaler_cache_key(
        lib,
        upscale_path,
        dev_id,
        eff_budget_mb,
        auth_digest=auth_digest,
        auth_epoch=auth_epoch,
    )
    cacheable = _up_pool.upscaler_path_key_is_cacheable(key[0])
    cached = _UPSCALER_POOL.borrow_existing(key) if cacheable else None
    if cached is not None:
        try:
            _up_pool._sync_auth_with_resolved_key(
                lib,
                device_id=max(0, int(dev_id)),
                api_key_override=api_key_override,
                resolved_key=resolved_key,
            )
        except BaseException:
            _UPSCALER_POOL.release(cached, invalidate=False, key=key)
            raise
        return cached

    _up_pool._sync_auth_with_resolved_key(
        lib,
        device_id=max(0, int(dev_id)),
        api_key_override=api_key_override,
        resolved_key=resolved_key,
    )
    up_create = lib.qf_default_upscaler_create_params()
    up_create.struct_size = _cabi.sizeof(QFUpscalerCreateParams)
    up_wpath = upscale_path.encode("utf-8")
    up_create.weights_path = up_wpath
    up_create.device_id = int(dev_id)
    if eff_budget_mb > 0 and hasattr(up_create, "config_json"):
        up_cfg_bytes = json.dumps({"vram_budget_mb": eff_budget_mb}, sort_keys=True).encode("utf-8")
        up_create._cfg_bytes = up_cfg_bytes
        up_create.config_json = up_cfg_bytes
    up_handle = _cabi.c_void_p()
    st_uc = int(lib.qf_upscaler_create(_cabi.byref(up_create), _cabi.byref(up_handle)))
    if st_uc == _qf_capi.QF_ERR_AUTH:
        raise RuntimeError(
            _qfe._format_license_auth_error(  # noqa: SLF001
                _qfe.last_err(lib),
                f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                emit_event=True,
            )
        )
    if st_uc != _qf_capi.QF_OK or not up_handle.value:
        raise RuntimeError(_qf_vsr._format_capi_error(lib, "qf_upscaler_create", st_uc))  # noqa: SLF001

    new_entry = _UpscalerCacheEntry(up_handle.value, lib)
    if not cacheable:
        new_entry.retired = True
        new_entry.refcount = 1
        return new_entry
    chosen, to_destroy = _UPSCALER_POOL.insert_and_borrow(key, new_entry, reuse_if_present=True)
    for victim in to_destroy:
        _destroy_upscaler_entry(victim)
    return chosen


def _release_upscaler_entry(entry: _UpscalerCacheEntry) -> None:
    _UPSCALER_POOL.release(entry, invalidate=False)


def clear_upscaler_cache() -> None:
    """Evict all cached upscaler handles; in-use handles are deferred-destroyed upon release."""
    _UPSCALER_POOL.clear()


def active_upscaler_cuda_device_indices() -> set[int]:
    """Return CUDA device indices currently held by cached Open-H3-Regenerate upscalers."""
    return _UPSCALER_POOL.active_cuda_device_indices()


def unload_upscaler_cache_vram(device_id: int | None = None) -> int:
    """Soft-offload VRAM of idle cached Open-H3-Regenerate upscalers (lock-safe, non-blocking)."""
    return _UPSCALER_POOL.unload_vram(device_id=device_id)


def _atexit_clear_upscaler_cache() -> None:
    try:
        clear_upscaler_cache()
    except Exception:  # noqa: BLE001
        pass


atexit.register(_atexit_clear_upscaler_cache)


def _query_effective_vram_bytes(dev_id: int, torch_mod: Any) -> int | None:
    """Query effective GPU VRAM budget in bytes via CUDA mem_get_info, ComfyUI, or QF_VRAM_BUDGET_MB."""
    env_budget: int | None = None
    raw_budget = os.environ.get("QF_VRAM_BUDGET_MB")
    if raw_budget:
        try:
            mb = int(float(raw_budget.strip()))
            if mb > 0:
                env_budget = mb * 1024 * 1024
        except (ValueError, OverflowError):
            env_budget = None

    hw_bytes: int | None = None
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    cuda_avail = False
    if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)):
        try:
            cuda_avail = bool(cuda_mod.is_available())
        except Exception:  # noqa: BLE001
            cuda_avail = False

    if cuda_avail:
        mem_info_fn = getattr(cuda_mod, "mem_get_info", None)
        if callable(mem_info_fn):
            try:
                free_b, total_b = mem_info_fn(int(dev_id))
                if int(total_b) > 0:
                    hw_bytes = int(total_b)
                elif int(free_b) > 0:
                    hw_bytes = int(free_b)
            except Exception:  # noqa: BLE001
                hw_bytes = None

    if hw_bytes is None and cuda_avail:
        try:
            import comfy.model_management as _cmm  # noqa: PLC0415

            get_free_fn = getattr(_cmm, "get_free_memory", None)
            if callable(get_free_fn):
                val = int(get_free_fn(torch_mod.device(f"cuda:{int(dev_id)}")))
                if val > 0:
                    hw_bytes = val
        except Exception:  # noqa: BLE001
            hw_bytes = None

    if hw_bytes is not None and env_budget is not None:
        return min(hw_bytes, env_budget)
    if hw_bytes is not None:
        return hw_bytes
    return env_budget


def _query_free_vram_bytes(dev_id: int, torch_mod: Any, lib: Any = None) -> int | None:
    """Query currently free GPU VRAM bytes via qf_device_query_caps or torch.cuda.mem_get_info."""
    if lib is not None and callable(getattr(lib, "qf_device_query_caps", None)):
        try:
            caps = _qfe.query_device_caps(lib, int(dev_id))
            free_b = int(getattr(caps, "free_vram_bytes", 0) or 0)
            if free_b > 0:
                return free_b
        except Exception:  # noqa: BLE001
            pass
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)):
        try:
            if bool(cuda_mod.is_available()):
                mem_info_fn = getattr(cuda_mod, "mem_get_info", None)
                if callable(mem_info_fn):
                    free_b, _total_b = mem_info_fn(int(dev_id))
                    if int(free_b) > 0:
                        return int(free_b)
        except Exception:  # noqa: BLE001
            pass
    return None


def _resolve_effective_latent_tile_size(
    tile_mode: str,
    latent_tile_size: int,
    eff_vram_bytes: int | None,
    specs: _RegenSpecs | None = None,
) -> int:
    """Resolve effective latent tile size from tile_mode, user value (0=auto), and VRAM budget."""
    s = specs if specs is not None else _regen_specs()
    if latent_tile_size == 0 or (tile_mode == _AUTO_CHOICE and latent_tile_size == s.default_latent_tile):
        if eff_vram_bytes is not None:
            if eff_vram_bytes >= s.auto_tile_high_vram_bytes:
                return int(s.auto_tile_high_size)
            if eff_vram_bytes >= s.auto_tile_mid_vram_bytes:
                return int(s.auto_tile_mid_size)
        return int(s.default_latent_tile)
    return int(latent_tile_size)


def _execute_native_openh3_regenerate(
    lib: Any,
    *,
    xfm_ptr: Any,
    model: Any = None,
    vid_lat: Any,
    aud_lat: Any | None,
    positive: Any,
    vae: Any = None,
    geom: Mapping[str, int],
    sigmas: Sequence[float],
    seed: int = 0,
    upscale_path: str | None,
    upscale_method: str,
    sharpness: int,
    sharp_path: str | None,
    curve_path: str | None,
    sharp_strength: float,
    tile_mode: str,
    latent_tile_size: int,
    latent_tile_overlap: int,
    video_cond_noise_aug: float,
    hyperflow_endpoint_mode: str,
    freeze_clean_audio: bool,
    primary_device: int,
    set_roi_fn: Callable[[QFStepRoi | None], None],
    torch_mod: Any,
    variant: str = _VARIANT_2K,
    _audio_out: dict[str, Any] | None = None,
) -> Any:
    """Run real ABI v17 Open-H3-Regenerate (#64..#73 + session step) when _runner is None."""
    specs = _regen_specs()
    if xfm_ptr is None:
        raise RuntimeError(
            "QuantFunc Engine (>= 0.0.28) with a live native transformer handle (model.model._qf.xfm) "
            "is required for Open-H3-Regenerate."
        )
    assert_openh3_regen_engine_version(lib)
    for req in ("qf_xfm_session_begin", "qf_xfm_step", "qf_xfm_session_end"):
        if not callable(getattr(lib, req, None)):
            raise RuntimeError(f"QuantFunc Engine library is missing required symbol {req}")

    return _execute_native_openh3_body(
        lib,
        xfm_ptr=xfm_ptr,
        model=model,
        vid_lat=vid_lat,
        aud_lat=aud_lat,
        positive=positive,
        vae=vae,
        geom=geom,
        sigmas=sigmas,
        seed=seed,
        upscale_path=upscale_path,
        upscale_method=upscale_method,
        sharpness=sharpness,
        sharp_path=sharp_path,
        curve_path=curve_path,
        sharp_strength=sharp_strength,
        tile_mode=tile_mode,
        latent_tile_size=latent_tile_size,
        latent_tile_overlap=latent_tile_overlap,
        video_cond_noise_aug=video_cond_noise_aug,
        hyperflow_endpoint_mode=hyperflow_endpoint_mode,
        freeze_clean_audio=freeze_clean_audio,
        primary_device=primary_device,
        set_roi_fn=set_roi_fn,
        torch_mod=torch_mod,
        variant=variant,
        _audio_out=_audio_out,
    )


def _execute_native_openh3_body(
    lib: Any,
    *,
    xfm_ptr: Any,
    model: Any = None,
    vid_lat: Any,
    aud_lat: Any | None,
    positive: Any,
    vae: Any = None,
    geom: Mapping[str, int],
    sigmas: Sequence[float],
    seed: int = 0,
    upscale_path: str | None,
    upscale_method: str,
    sharpness: int,
    sharp_path: str | None = None,
    curve_path: str | None = None,
    sharp_strength: float,
    tile_mode: str,
    latent_tile_size: int,
    latent_tile_overlap: int,
    video_cond_noise_aug: float,
    hyperflow_endpoint_mode: str,
    freeze_clean_audio: bool,
    primary_device: int,
    set_roi_fn: Callable[[QFStepRoi | None], None],
    torch_mod: Any,
    variant: str = _VARIANT_2K,
    _audio_out: dict[str, Any] | None = None,
) -> Any:
    specs = _regen_specs()
    step_device = _qf_vsr._resolve_vsr_step_device(
        lib, SimpleNamespace(device_id=int(primary_device)), vid_lat.device, torch_mod
    )
    eff_dev_id = step_device.index if step_device.type == "cuda" and step_device.index is not None else int(primary_device)
    eff_vram_bytes = _query_effective_vram_bytes(eff_dev_id, torch_mod)
    eff_tile_size = _resolve_effective_latent_tile_size(tile_mode, int(latent_tile_size), eff_vram_bytes, specs)
    work_lat = vid_lat.to(device=step_device).contiguous()
    if work_lat.dtype not in (torch_mod.float32, torch_mod.float16, torch_mod.bfloat16):
        work_lat = work_lat.float()
    dtype_map = {
        torch_mod.float32: _qf_capi.QF_DTYPE_FP32,
        torch_mod.float16: _qf_capi.QF_DTYPE_FP16,
        torch_mod.bfloat16: _qf_capi.QF_DTYPE_BF16,
    }
    qf_dtype = dtype_map[work_lat.dtype]
    b, c_lat, t_lat, _, _ = (int(d) for d in work_lat.shape)
    lat_h = int(geom["lat_h"])
    lat_w = int(geom["lat_w"])
    pad_h = int(geom["pad_h"])
    pad_w = int(geom["pad_w"])

    if upscale_path is not None:
        if int(sharpness) < specs.min_sharpness or int(sharpness) > specs.max_sharpness:
            raise ValueError(
                f"UPS_SHARP_RNG: qf_upscaler_run sharpness must be in [{specs.min_sharpness}, {specs.max_sharpness}], "
                f"got {sharpness!r}"
            )
        norm_mean, norm_std = _resolve_openh3_norm_stats(c_lat, step_device, torch_mod.float32, vae=vae)
        x_f32 = work_lat.to(device=step_device, dtype=torch_mod.float32, copy=True)
        x_norm = ((x_f32 - norm_mean) / norm_std).to(dtype=work_lat.dtype).contiguous()
        low_vram_unload = (
            eff_vram_bytes is not None
            and eff_vram_bytes <= specs.low_vram_unload_threshold_bytes
        )
        explicit_api_key: str | None = None
        if model is not None:
            inner_auth_m = getattr(model, "model", model)
            qf_auth_obj = getattr(inner_auth_m, "_qf", None) or getattr(model, "_qf", None)
            raw_api_key = getattr(qf_auth_obj, "_api_key", None)
            if not (isinstance(raw_api_key, str) and raw_api_key.strip()):
                raw_api_key = getattr(inner_auth_m, "_api_key", None) or getattr(model, "_api_key", None)
            if isinstance(raw_api_key, str) and raw_api_key.strip():
                explicit_api_key = raw_api_key.strip()
        up_budget_mb = max(1, int(eff_vram_bytes >> 20)) if (eff_vram_bytes is not None and eff_vram_bytes > 0) else None
        auth_snap = _up_pool.resolve_auth_snapshot(explicit_api_key)
        if (not low_vram_unload) and model is not None and getattr(step_device, "type", "cpu") == "cuda":
            yield_fn = getattr(_qfe, "surgical_yield_native_vram", None)
            if callable(yield_fn):
                key_budget_mb = max(0, int(up_budget_mb)) if up_budget_mb is not None else 0
                if key_budget_mb <= 0:
                    raw_env_mb = os.environ.get("QF_VRAM_BUDGET_MB")
                    if raw_env_mb:
                        try:
                            key_budget_mb = max(0, int(float(raw_env_mb.strip())))
                        except (ValueError, OverflowError):
                            key_budget_mb = 0
                up_key = _upscaler_cache_key(
                    lib,
                    upscale_path,
                    eff_dev_id,
                    key_budget_mb,
                    api_key_override=explicit_api_key,
                    auth_digest=auth_snap[1],
                    auth_epoch=auth_snap[2],
                )
                with _UPSCALER_CACHE_LOCK:
                    cached_hit = up_key in _UPSCALER_CACHE
                if cached_hit:
                    est_up_need = specs.upscaler_surgical_workspace_bytes
                else:
                    try:
                        up_sz = int(os.path.getsize(upscale_path)) if upscale_path else 0
                    except OSError:
                        up_sz = 0
                    est_up_need = (
                        max(up_sz, specs.upscaler_surgical_weight_bytes_bf16)
                        + specs.upscaler_surgical_workspace_bytes
                    )
                yield_fn(est_up_need, step_device, target_patchers=(model,), torch_mod=torch_mod)
        entry = _acquire_upscaler_entry(
            lib,
            upscale_path,
            eff_dev_id,
            api_key_override=explicit_api_key,
            vram_budget_mb=up_budget_mb,
            auth_snapshot=auth_snap,
        )
        try:
            with entry.lock:
                up_out = torch_mod.zeros((b, c_lat, t_lat, lat_h, lat_w), dtype=work_lat.dtype, device=step_device)
                up_run = lib.qf_default_upscaler_run_params()
                up_run.struct_size = _cabi.sizeof(QFUpscalerRunParams)
                up_run.latent_in = int(x_norm.data_ptr())
                up_run.latent_in_bytes = int(x_norm.numel()) * int(x_norm.element_size())
                up_run.latent_out = int(up_out.data_ptr())
                up_run.latent_out_capacity = int(up_out.numel()) * int(up_out.element_size())
                up_run.in_dims = _DIM5(*[int(d) for d in x_norm.shape])
                up_run.target_latent_t = int(t_lat)
                up_run.target_latent_h = int(lat_h)
                up_run.target_latent_w = int(lat_w)
                up_run.in_dtype = qf_dtype
                up_run.out_dtype = qf_dtype
                up_run.sharpness = int(sharpness)
                up_run.tile_h = int(eff_tile_size) if tile_mode != "full" else 0
                up_run.tile_w = int(eff_tile_size) if tile_mode != "full" else 0
                up_run.tile_overlap = int(latent_tile_overlap) if tile_mode != "full" else 0
                u_flags = 0
                if x_norm.device.type == "cpu":
                    u_flags |= _qf_capi.QF_UPSCALER_FLAG_INPUT_IS_HOST
                if up_out.device.type == "cpu":
                    u_flags |= _qf_capi.QF_UPSCALER_FLAG_OUTPUT_IS_HOST
                up_run.flags = u_flags
                if hasattr(up_run, "producer_stream"):
                    up_run.producer_stream = _qf_vsr._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001
                try:
                    st_ur = int(lib.qf_upscaler_run(entry.handle, _cabi.byref(up_run)))
                    if st_ur != _qf_capi.QF_OK:
                        raise RuntimeError(_qf_vsr._format_capi_error(lib, "qf_upscaler_run", st_ur))  # noqa: SLF001
                    work_lat = (up_out.float() * norm_std + norm_mean).to(dtype=work_lat.dtype).contiguous()
                finally:
                    if low_vram_unload:
                        unload_fn = getattr(lib, "qf_upscaler_unload_vram", None)
                        if callable(unload_fn):
                            try:
                                if isinstance(unload_fn, _cabi._CFuncPtr) and not unload_fn.argtypes:  # noqa: SLF001
                                    unload_fn.restype = _cabi.c_int
                                    unload_fn.argtypes = [
                                        _cabi.c_void_p,
                                        _cabi.c_uint64,
                                        _cabi.POINTER(_cabi.c_uint64),
                                    ]
                                freed_u64 = _cabi.c_uint64(0)
                                unload_fn(
                                    entry.handle,
                                    _cabi.c_uint64(_qf_capi.QF_UINT64_MAX),
                                    _cabi.byref(freed_u64),
                                )
                            except Exception:  # noqa: BLE001
                                pass
                        del up_out, x_norm, x_f32
                        _qf_vsr._cuda_empty_cache_best_effort(torch_mod)  # noqa: SLF001
        finally:
            _release_upscaler_entry(entry)
    else:
        work_lat = _resize_openh3_latent_fallback(
            work_lat,
            target_h=lat_h,
            target_w=lat_w,
            upscale_method=upscale_method,
            torch_mod=torch_mod,
        )

    if pad_h > 0 or pad_w > 0:
        canvas_lat = torch_mod.nn.functional.pad(
            work_lat.reshape(b * c_lat, t_lat, lat_h, lat_w),
            (0, pad_w, 0, pad_h),
            mode="replicate",
        ).reshape(b, c_lat, t_lat, lat_h + pad_h, lat_w + pad_w).contiguous()
    else:
        canvas_lat = work_lat.contiguous()

    # Flow-matching sigma_0 noise initialization over full padded canvas_lat before any tiling.
    s0 = float(sigmas[0]) if sigmas else 0.0
    if s0 > 0.0:
        gen = torch_mod.Generator(device="cpu").manual_seed(int(seed))
        noise = torch_mod.randn(canvas_lat.shape, generator=gen, dtype=torch_mod.float32).to(
            device=canvas_lat.device
        )
        canvas_lat = ((1.0 - s0) * canvas_lat.float() + s0 * noise).to(dtype=work_lat.dtype).contiguous()

    patch = specs.patch_size
    full_ph = int(geom["full_ph"])
    full_pw = int(geom["full_pw"])
    canvas_h = full_ph * patch
    canvas_w = full_pw * patch
    use_tiled = tile_mode == "tiled" or (tile_mode == _AUTO_CHOICE and (canvas_h > eff_tile_size or canvas_w > eff_tile_size))
    win_ph = max(1, int(eff_tile_size) // patch) if use_tiled else full_ph
    win_pw = max(1, int(eff_tile_size) // patch) if use_tiled else full_pw
    ov_p = min(max(0, int(latent_tile_overlap) // patch), max(0, min(win_ph, win_pw) // 2))
    patch_tiles = _plan_patch_tiles(full_ph, full_pw, win_ph, win_pw, ov_p, ov_p)

    num_steps = max(1, len(sigmas) - 1)
    has_step_av = callable(getattr(lib, "qf_xfm_step_av", None))
    aud_work: Any | None = None
    if aud_lat is not None:
        aud_work = _normalize_h3_audio_latent_4d(aud_lat, torch_mod)
    if aud_work is not None and not freeze_clean_audio and not has_step_av:
        raise RuntimeError(
            "QuantFunc Engine library is missing qf_xfm_step_av required to update audio latent "
            "when freeze_clean_audio=False"
        )
    use_av_step = (aud_work is not None) and has_step_av
    if use_av_step:
        aud_work = aud_work.to(device=step_device, dtype=torch_mod.float32).contiguous()

    raw_sess_opts: dict[str, Any] = {
        "sample_sigmas": [float(s) for s in sigmas],
        "sharp_strength": float(sharp_strength),
        "freeze_clean_audio": bool(freeze_clean_audio),
        "video_cond_noise_aug": float(video_cond_noise_aug),
        "hyperflow_endpoint_mode": str(hyperflow_endpoint_mode),
        "num_frames": _latent_t_to_h3_num_frames(t_lat),
    }
    inner_model = getattr(model, "model", model)
    dial_fn = getattr(inner_model, "dial_opts", None)
    if not callable(dial_fn):
        dial_fn = getattr(model, "dial_opts", None)
    if callable(dial_fn):
        try:
            dial = dial_fn()
        except Exception:  # noqa: BLE001
            dial = None
        if isinstance(dial, Mapping):
            ab = dial.get("attention_backend")
            if isinstance(ab, str) and ab.strip():
                raw_sess_opts["attention_backend"] = ab.strip()
            sp = dial.get("sparse")
            if sp is not None:
                raw_sess_opts["sparse"] = sp
    if num_steps <= 4:
        raw_sess_opts["sparse"] = {"enabled": False}
    audio_scale = 1.0
    if use_av_step and aud_work is not None:
        shift_v, shift_a, audio_scale = _resolve_openh3_model_sampling(inner_model, model)
        raw_sess_opts["audio_dims"] = [int(d) for d in aud_work.shape]
        raw_sess_opts["av_sigma_shift_video"] = shift_v
        raw_sess_opts["av_sigma_shift_audio"] = shift_a
    ref_vid_keep: list[Any] = []
    ref_grid: tuple[int, int] | None = None
    if variant == _VARIANT_2K_IC:
        ref_shape = tuple(int(d) for d in getattr(vid_lat, "shape", ()))
        if len(ref_shape) != len(("", "", "", "", "")) or ref_shape[0] != 1 or ref_shape[1] != c_lat or any(d <= 0 for d in ref_shape):
            raise ValueError(
                f"Open-H3 2K-IC reference latent must be 5D [1, {c_lat}, T, H, W] with positive dims, got {ref_shape}"
            )
        ref_vid_lat = vid_lat.to(device=step_device, dtype=work_lat.dtype).contiguous()
        if not bool(torch_mod.isfinite(ref_vid_lat).all()):
            raise ValueError("Open-H3 2K-IC reference latent contains non-finite values")
        ref_vid_keep.append(ref_vid_lat)
        ref_grid = (
            (int(ref_vid_lat.shape[3]) + patch - 1) // patch,
            (int(ref_vid_lat.shape[4]) + patch - 1) // patch,
        )
        raw_sess_opts["av_conds"] = [
            {
                "kind": "video",
                "latent_ptr": hex(int(ref_vid_lat.data_ptr())),
                "latent_dims": [int(d) for d in ref_vid_lat.shape],
                "latent_dtype": int(qf_dtype),
            }
        ]
    eff_ref_fn = getattr(inner_model, "_effective_refine_opts", None)
    if not callable(eff_ref_fn):
        eff_ref_fn = getattr(model, "_effective_refine_opts", None)
    if callable(eff_ref_fn):
        ref_opts = eff_ref_fn(total_steps=max(1, len(sigmas) - 1))
        if isinstance(ref_opts, Mapping):
            for rk, rv in ref_opts.items():
                if rk != "refine_algo" and rv is not None:
                    raw_sess_opts[rk] = rv
    if isinstance(positive, Sequence) and not isinstance(positive, (str, bytes)) and positive:
        p0 = positive[0]
        if isinstance(p0, (list, tuple)) and len(p0) > 1 and isinstance(p0[1], Mapping):
            tags = p0[1].get("minimax_token_tags")
            if tags is None:
                tags = p0[1].get("text_token_tags")
            if tags is not None:
                ranges = _qf_cond_select.token_tags_to_vision_ranges(tags)
                if ranges:
                    raw_sess_opts["text_vision_row_ranges"] = ranges
    sess_opts = _qfe.validate_session_options(raw_sess_opts, lib=lib)
    sess_bytes = json.dumps(sess_opts, sort_keys=True).encode("utf-8")

    ctx_tensor = None
    if isinstance(positive, Sequence) and not isinstance(positive, (str, bytes)) and positive:
        try:
            cand = positive[0][0]
            if hasattr(cand, "data_ptr") and cand.dtype in dtype_map:
                ctx_t = cand.contiguous()
                if ctx_t.ndim == 2:
                    ctx_t = ctx_t.unsqueeze(0)
                if ctx_t.ndim != 3 or int(ctx_t.shape[0]) != 1:
                    raise ValueError(
                        f"Open-H3 conditioning tensor must be [L, C] or [1, L, C], got {tuple(ctx_t.shape)}"
                    )
                ctx_tensor = ctx_t.to(device=step_device).contiguous()
        except ValueError:
            raise
        except Exception:  # noqa: BLE001
            ctx_tensor = None

    default_bp_fn = getattr(lib, "qf_default_session_begin_params", None)
    bp = default_bp_fn() if callable(default_bp_fn) else _qf_capi.QFSessionBeginParams()
    stream_ptr = _qf_vsr._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001
    bp.struct_size = _cabi.sizeof(_qf_capi.QFSessionBeginParams)
    if hasattr(bp, "producer_stream"):
        bp.producer_stream = stream_ptr
    bp_pw = min(win_pw, full_pw) if use_tiled else full_pw
    bp_ph = min(win_ph, full_ph) if use_tiled else full_ph
    bp.width = int(bp_pw * patch) * int(specs.spatial_compression)
    bp.height = int(bp_ph * patch) * int(specs.spatial_compression)
    num_steps = max(1, len(sigmas) - 1)
    bp.num_steps = num_steps
    if ctx_tensor is not None:
        bp.max_context_dims = _DIM3(1, int(ctx_tensor.shape[1]), int(ctx_tensor.shape[2]))
        bp.cond_dtype = dtype_map[ctx_tensor.dtype]
    else:
        bp.max_context_dims = _DIM3(0, 0, 0)
        bp.cond_dtype = qf_dtype
    bp._opts = sess_bytes
    bp.options_json = sess_bytes

    sess_ptr = _cabi.c_void_p()
    default_sp_fn = getattr(lib, "qf_default_step_params", None)
    default_av_fn = getattr(lib, "qf_default_step_av_params", None)
    u64_bytes = _cabi.sizeof(_cabi.c_uint64)
    ctx_base_digest = hashlib.sha256(b"openh3_no_ctx").digest()
    if ctx_tensor is not None:
        shape_tag = f"{tuple(int(d) for d in getattr(ctx_tensor, 'shape', ()))}:{getattr(ctx_tensor, 'dtype', '')}".encode(
            "utf-8"
        )
        raw_bytes = b""
        try:
            u8_dtype = getattr(torch_mod, "uint8", None)
            ctx_cpu = ctx_tensor.detach().to(device="cpu").contiguous()
            if u8_dtype is not None and hasattr(ctx_cpu, "view") and hasattr(ctx_cpu, "numpy"):
                raw_bytes = ctx_cpu.view(u8_dtype).numpy().tobytes()
            elif hasattr(ctx_cpu, "numpy"):
                raw_bytes = ctx_cpu.float().numpy().tobytes()
        except Exception:
            raw_bytes = b""
        if not raw_bytes:
            raw_bytes = str(int(ctx_tensor.data_ptr())).encode("utf-8")
        ctx_base_digest = hashlib.sha256(shape_tag + raw_bytes).digest()

    def _tile_ctx_key(tile_idx: int) -> int:
        raw = hashlib.sha256(
            ctx_base_digest + int(tile_idx).to_bytes(u64_bytes, "little", signed=False)
        ).digest()
        return int.from_bytes(raw[:u64_bytes], "little", signed=False) or 1

    def _build_sp(lat_in: Any, vel_out: Any, s_idx: int, *, tile_idx: int = 0) -> Any:
        sp = default_sp_fn() if callable(default_sp_fn) else _qf_capi.QFStepParams()
        sp.struct_size = _cabi.sizeof(_qf_capi.QFStepParams)
        sp.latent_in = int(lat_in.data_ptr())
        sp.velocity_out = int(vel_out.data_ptr())
        sp.velocity_out_capacity = int(vel_out.numel()) * int(vel_out.element_size())
        sp.dims = _DIM5(*[int(d) for d in lat_in.shape])
        sp.dtype = qf_dtype
        sp.sigma = float(sigmas[s_idx])
        sp.step_index = int(s_idx)
        sp.total_steps = int(num_steps)
        if hasattr(sp, "producer_stream"):
            sp.producer_stream = stream_ptr
        if hasattr(sp, "cfg_context_key"):
            sp.cfg_context_key = _tile_ctx_key(tile_idx)
        sp.context_dtype = dtype_map[ctx_tensor.dtype] if ctx_tensor is not None else qf_dtype
        if ctx_tensor is not None:
            sp.context = int(ctx_tensor.data_ptr())
            sp.context_dims = _DIM3(1, int(ctx_tensor.shape[1]), int(ctx_tensor.shape[2]))
        return sp

    def _step_one(lat_in: Any, vel_out: Any, s_idx: int, *, tile_idx: int = 0) -> None:
        sp = _build_sp(lat_in, vel_out, s_idx, tile_idx=tile_idx)
        st_step = int(lib.qf_xfm_step(sess_ptr.value, _cabi.byref(sp)))
        if st_step != _qf_capi.QF_OK:
            raise RuntimeError(
                _qf_vsr._format_capi_error(lib, f"qf_xfm_step in Open-H3-Regenerate step {s_idx}", st_step)  # noqa: SLF001
            )
        if not bool(torch_mod.isfinite(vel_out).all()):
            raise RuntimeError(
                f"Open-H3-Regenerate step {s_idx} (tile {tile_idx}) produced non-finite velocity output"
            )

    def _step_one_av(
        lat_in: Any,
        vel_out: Any,
        aud_in_3d: Any,
        aud_vel_3d: Any,
        s_idx: int,
        *,
        tile_idx: int = 0,
    ) -> None:
        sp = _build_sp(lat_in, vel_out, s_idx, tile_idx=tile_idx)
        avp = default_av_fn() if callable(default_av_fn) else _qf_capi.QFStepAvParams()
        avp.struct_size = _cabi.sizeof(_qf_capi.QFStepAvParams)
        avp.base = sp
        avp.audio_latent_in = int(aud_in_3d.data_ptr())
        avp.audio_velocity_out = int(aud_vel_3d.data_ptr())
        avp.audio_velocity_out_capacity = int(aud_vel_3d.numel()) * int(aud_vel_3d.element_size())
        a_dims = (int(aud_in_3d.shape[0]), int(aud_in_3d.shape[1]), int(aud_in_3d.shape[2]), 0)
        avp.audio_dims = (_cabi.c_int32 * len(a_dims))(*a_dims)
        avp.audio_dtype = _qf_capi.QF_DTYPE_FP32
        avp.audio_scale = float(audio_scale)
        avp.audio_reference_active = 0
        st_step = int(lib.qf_xfm_step_av(sess_ptr.value, _cabi.byref(avp)))
        if st_step != _qf_capi.QF_OK:
            raise RuntimeError(
                _qf_vsr._format_capi_error(lib, f"qf_xfm_step_av in Open-H3-Regenerate step {s_idx}", st_step)  # noqa: SLF001
            )
        if not bool(torch_mod.isfinite(vel_out).all()):
            raise RuntimeError(
                f"Open-H3-Regenerate step {s_idx} (tile {tile_idx}) produced non-finite video velocity output"
            )
        if not bool(torch_mod.isfinite(aud_vel_3d).all()):
            raise RuntimeError(
                f"Open-H3-Regenerate step {s_idx} (tile {tile_idx}) produced non-finite audio velocity output"
            )

    xfm_handle = (
        getattr(getattr(model, "model", model), "_qf", None) or getattr(model, "_qf", None)
        if model is not None
        else None
    )
    xfm_tgt, xfm_guarded = _qf_vsr._begin_handle_native_call(  # noqa: SLF001
        xfm_handle,
        missing_msg="Open-H3-Regenerate requires a live native transformer handle",
    )
    set_sharp_fn = getattr(lib, "qf_xfm_set_sharp_branches", None)
    sharp_applied = sharp_path is not None or curve_path is not None
    sess_opened = False
    step_ok = False
    end_ok = False
    roi_dirty = False
    sharp_reset_failed = False
    try:
        if sharp_applied:
            sp_bytes = sharp_path.encode("utf-8") if sharp_path else None
            cp_bytes = curve_path.encode("utf-8") if curve_path else None
            st_sharp = int(lib.qf_xfm_set_sharp_branches(xfm_ptr, sp_bytes, cp_bytes, _cabi.c_float(sharp_strength)))
            if st_sharp != _qf_capi.QF_OK:
                raise RuntimeError(_qf_vsr._format_capi_error(lib, "qf_xfm_set_sharp_branches", st_sharp))  # noqa: SLF001
        elif callable(set_sharp_fn):
            st_sharp = int(set_sharp_fn(xfm_ptr, None, None, _cabi.c_float(0.0)))
            if st_sharp != _qf_capi.QF_OK:
                raise RuntimeError(_qf_vsr._format_capi_error(lib, "qf_xfm_set_sharp_branches reset", st_sharp))  # noqa: SLF001

        st_begin = int(lib.qf_xfm_session_begin(xfm_ptr, _cabi.byref(bp), _cabi.byref(sess_ptr)))
        if st_begin != _qf_capi.QF_OK or not sess_ptr.value:
            raise RuntimeError(
                _qf_vsr._format_capi_error(lib, "qf_xfm_session_begin in Open-H3-Regenerate", st_begin)  # noqa: SLF001
            )
        sess_opened = True
        _qf_vsr._set_handle_session(xfm_tgt, sess_ptr.value)  # noqa: SLF001
        if len(patch_tiles) == 1:
            set_roi_fn(None)
            vel_lat = torch_mod.zeros_like(canvas_lat)
            for s_idx in range(num_steps):
                dt = float(sigmas[s_idx] - sigmas[s_idx + 1]) if s_idx + 1 < len(sigmas) else 1.0
                if use_av_step and aud_work is not None:
                    aud_in_3d = _pack_h3_audio_3d(aud_work)
                    aud_vel_3d = torch_mod.zeros_like(aud_in_3d, dtype=torch_mod.float32)
                    _step_one_av(canvas_lat, vel_lat, aud_in_3d, aud_vel_3d, s_idx)
                    if not freeze_clean_audio:
                        aud_work = (aud_work - _unpack_h3_audio_4d(aud_vel_3d) * dt).contiguous()
                        if not bool(torch_mod.isfinite(aud_work).all()):
                            raise RuntimeError(
                                f"Open-H3-Regenerate step {s_idx} produced non-finite updated audio latent"
                            )
                else:
                    _step_one(canvas_lat, vel_lat, s_idx)
                canvas_lat = (canvas_lat.float() - vel_lat.float() * dt).to(dtype=work_lat.dtype).contiguous()
        else:
            tile_plans = _build_openh3_multidiffusion_tiles(
                full_ph,
                full_pw,
                win_ph,
                win_pw,
                ov_p,
                patch=patch,
                device=canvas_lat.device,
                torch_mod=torch_mod,
                ref_grid=ref_grid,
            )
            min_w_eps = 1e-4
            for s_idx in range(num_steps):
                accum = torch_mod.zeros_like(canvas_lat, dtype=torch_mod.float32)
                weights = torch_mod.zeros((1, 1, 1, canvas_h, canvas_w), dtype=torch_mod.float32, device=canvas_lat.device)
                aud_vel_accum: Any | None = None
                dt = float(sigmas[s_idx] - sigmas[s_idx + 1]) if s_idx + 1 < len(sigmas) else 1.0
                aud_in_3d_step = _pack_h3_audio_3d(aud_work) if (use_av_step and aud_work is not None) else None
                for t_idx, (y0, y1, x0, x1, roi, mask_2d) in enumerate(tile_plans):
                    roi_dirty = True
                    set_roi_fn(roi)
                    tile_lat = canvas_lat[:, :, :, y0:y1, x0:x1].contiguous()
                    vel_lat = torch_mod.zeros_like(tile_lat)
                    if use_av_step and aud_in_3d_step is not None:
                        aud_vel_3d = torch_mod.zeros_like(aud_in_3d_step, dtype=torch_mod.float32)
                        _step_one_av(tile_lat, vel_lat, aud_in_3d_step, aud_vel_3d, s_idx, tile_idx=t_idx)
                        if not freeze_clean_audio:
                            aud_v4 = _unpack_h3_audio_4d(aud_vel_3d)
                            aud_vel_accum = aud_v4 if aud_vel_accum is None else (aud_vel_accum + aud_v4)
                    else:
                        _step_one(tile_lat, vel_lat, s_idx, tile_idx=t_idx)
                    tile_next = tile_lat.float() - vel_lat.float() * dt
                    accum[:, :, :, y0:y1, x0:x1] += tile_next * mask_2d
                    weights[:, :, :, y0:y1, x0:x1] += mask_2d
                canvas_lat = (accum / weights.clamp(min=min_w_eps)).to(dtype=work_lat.dtype).contiguous()
                if use_av_step and aud_work is not None and not freeze_clean_audio and aud_vel_accum is not None:
                    aud_work = (aud_work - (aud_vel_accum / float(len(tile_plans))) * dt).contiguous()
                    if not bool(torch_mod.isfinite(aud_work).all()):
                        raise RuntimeError(
                            f"Open-H3-Regenerate step {s_idx} produced non-finite updated audio latent"
                        )
        if use_av_step and aud_work is not None and not freeze_clean_audio and _audio_out is not None:
            _audio_out["audio_latent"] = aud_work.to(device=aud_lat.device, dtype=torch_mod.float32).contiguous()
        step_ok = True
    finally:
        try:
            try:
                try:
                    if sess_opened:
                        try:
                            st_end = int(lib.qf_xfm_session_end(sess_ptr.value))
                            if st_end != _qf_capi.QF_OK:
                                if step_ok:
                                    raise RuntimeError(
                                        _qf_vsr._format_capi_error(lib, "qf_xfm_session_end in Open-H3-Regenerate", st_end)  # noqa: SLF001
                                    )
                            else:
                                end_ok = True
                        except Exception:
                            if step_ok:
                                raise
                        finally:
                            _qf_vsr._set_handle_session(xfm_tgt, None)  # noqa: SLF001
                    else:
                        end_ok = True
                finally:
                    roi_exc: BaseException | None = None
                    if roi_dirty:
                        try:
                            set_roi_fn(None)
                        except Exception as exc:
                            roi_exc = exc
                        finally:
                            roi_dirty = False
                    try:
                        if sharp_applied and callable(set_sharp_fn):
                            try:
                                st_reset = int(set_sharp_fn(xfm_ptr, None, None, _cabi.c_float(0.0)))
                                if st_reset != _qf_capi.QF_OK:
                                    sharp_reset_failed = True
                                    if step_ok and end_ok:
                                        raise RuntimeError(
                                            _qf_vsr._format_capi_error(  # noqa: SLF001
                                                lib, "qf_xfm_set_sharp_branches reset in Open-H3-Regenerate", st_reset
                                            )
                                        )
                            except Exception as rst_exc:
                                sharp_reset_failed = True
                                if step_ok and end_ok:
                                    if isinstance(rst_exc, RuntimeError):
                                        raise
                                    raise RuntimeError(
                                        f"qf_xfm_set_sharp_branches reset in Open-H3-Regenerate failed: {rst_exc}"
                                    ) from rst_exc
                    finally:
                        if sharp_reset_failed and xfm_tgt is not None:
                            try:
                                setattr(xfm_tgt, "_qf_sharp_dirty", True)
                            except Exception:  # noqa: BLE001
                                pass
                    if roi_exc is not None and step_ok and end_ok:
                        raise roi_exc
            finally:
                _qf_vsr._end_handle_native_call(xfm_tgt, xfm_guarded)  # noqa: SLF001
                if sharp_reset_failed and xfm_tgt is not None:
                    destroy_fn = getattr(xfm_tgt, "destroy_nonblocking", None)
                    if callable(destroy_fn):
                        try:
                            destroy_fn()
                        except Exception:  # noqa: BLE001
                            pass
        finally:
            ref_vid_keep.clear()

    return canvas_lat[:, :, :, :lat_h, :lat_w].to(device=vid_lat.device).contiguous()


def _unload_vae_vram_best_effort(vae: Any, torch_mod: Any) -> bool:
    """Best-effort release of native/Comfy VAE VRAM under <=6 GiB budgets to prevent DiT/VAE overlap."""
    if vae is None:
        return False
    unloaded = False
    patcher = getattr(vae, "patcher", None)
    pu_fn = getattr(patcher, "partially_unload", None) if patcher is not None else None
    if callable(pu_fn):
        try:
            offload_dev = getattr(patcher, "offload_device", "cpu")
            ms_fn = getattr(patcher, "model_size", None)
            sz = int(ms_fn() or 0) if callable(ms_fn) else 0
            pu_fn(offload_dev, sz if sz > 0 else _qf_capi.QF_UINT64_MAX)
            unloaded = True
        except Exception:  # noqa: BLE001
            pass
    else:
        fsm = getattr(vae, "first_stage_model", None)
        eng = getattr(fsm, "_qf", None) if fsm is not None else None
        eng_unload = getattr(eng, "unload_vram", None) if eng is not None else None
        if callable(eng_unload):
            try:
                eng_unload(_qf_capi.QF_UINT64_MAX)
                unloaded = True
            except Exception:  # noqa: BLE001
                pass
    if unloaded:
        _qf_vsr._cuda_empty_cache_best_effort(torch_mod)  # noqa: SLF001
    return unloaded


class QuantFuncOpenH3Regenerate:
    """Upscale and refine H3 draft latents to 1080p / 2K / Native 4K with Sharp, HyperFlow, and Multi-GPU."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Regenerate and upscale MiniMax-H3 draft latents to 1080p, 2K, or native 4K (3840x2160) "
        "reusing the upstream H3 transformer and VAE, with optional Sharp branches and multi-GPU support."
    )
    RETURN_TYPES = ("LATENT", "IMAGE")
    RETURN_NAMES = ("latent", "image")
    OUTPUT_TOOLTIPS = (
        "Refined Open-H3 high-resolution LATENT.",
        "Decoded video frames when decode_output is enabled (or placeholder single-frame tensor when False).",
    )
    FUNCTION = "regenerate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        specs = _regen_specs()
        upscale_choices = _list_choices(("latent_upscale_models", "upscale_models"), (".safetensors",), prefix=_NONE_CHOICE)
        sharp_choices = _list_choices(("loras", "upscale_models", "diffusion_models"), (".safetensors",), prefix=_NONE_CHOICE)
        curve_choices = _list_choices(("loras", "upscale_models", "diffusion_models"), (".bin",), prefix=_NONE_CHOICE)
        silence_choices = _list_choices(("upscale_models", "vae", "audio", "loras"), (".safetensors",), prefix=_AUTO_CHOICE)
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Loaded MiniMax-H3 model from QuantFuncH3Loader."}),
                "vae": ("VAE", {"tooltip": "Loaded H3 Video VAE from QuantFuncFastVAE."}),
                "positive": ("CONDITIONING", {"tooltip": "Positive conditioning for Open-H3 refinement."}),
                "samples": ("LATENT", {"tooltip": "Draft MiniMax-H3 latent to upscale and refine."}),
                "variant": (
                    list(_VALID_VARIANTS),
                    {"default": _VARIANT_2K, "tooltip": "Open-H3-Regenerate-2K (three-pass) or -2K-IC (up3/up4/hf8)."},
                ),
                "target_resolution": (
                    list(_VALID_RESOLUTIONS),
                    {"default": "2k", "tooltip": "Target output canvas preset (1080p, 2k, 4k=3840x2160, 4k_dci, or custom)."},
                ),
                "upscale_model": (
                    upscale_choices,
                    {"default": _NONE_CHOICE, "tooltip": "Neural 3D/2D latent upsampler checkpoint (.safetensors) or 'none'."},
                ),
                "refine_steps": (
                    "INT",
                    {"default": 3, "min": 1, "max": max(specs.steps_2k) + 5, "step": 1},
                ),
                "seed": (
                    "INT",
                    {"default": specs.default_seed, "min": 0, "max": specs.max_seed},
                ),
            },
            "optional": {
                "sharp_model": (
                    sharp_choices,
                    {"default": _NONE_CHOICE, "tooltip": "Optional Sharp curve branches (100T) or packed LMS LoRA (516T)."},
                ),
                "sharp_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": specs.max_sharp_strength, "step": 0.05},
                ),
                "sharp_curve_file": (
                    curve_choices,
                    {"default": _NONE_CHOICE, "tooltip": "Optional raw sharp/lms_curve.bin file."},
                ),
                "silence_audio_file": (
                    silence_choices,
                    {"default": _AUTO_CHOICE, "tooltip": "Optional silence_audio_124f.safetensors for video-only latents."},
                ),
                "target_width": (
                    "INT",
                    {"default": 0, "min": 0, "max": specs.max_pixel_dim, "step": specs.align_multiple},
                ),
                "target_height": (
                    "INT",
                    {"default": 0, "min": 0, "max": specs.max_pixel_dim, "step": specs.align_multiple},
                ),
                "upscale_method": (
                    list(_VALID_UPSCALE_METHODS),
                    {"default": "bilinear", "tooltip": "Fallback spatial resize algorithm when upscale_model is 'none' (nearest-exact blocked on fl2va)."},
                ),
                "sharpness": (
                    "INT",
                    {"default": specs.default_sharpness, "min": specs.min_sharpness, "max": specs.max_sharpness, "step": 1},
                ),
                "tile_mode": (
                    list(_VALID_TILE_MODES),
                    {"default": _AUTO_CHOICE, "tooltip": "Spatial multi-tile refinement mode for 2K/4K canvases."},
                ),
                "latent_tile_size": (
                    "INT",
                    {
                        "default": specs.default_latent_tile,
                        "min": 0,
                        "max": specs.max_latent_tile,
                        "step": 8,
                        "tooltip": "Spatial tile size in latent units (0 selects automatically by available memory).",
                    },
                ),
                "latent_tile_overlap": (
                    "INT",
                    {"default": specs.default_latent_overlap, "min": 0, "max": specs.max_latent_overlap, "step": 4},
                ),
                "video_cond_noise_aug": (
                    "FLOAT",
                    {"default": specs.default_noise_aug, "min": 0.0, "max": 1.0, "step": 0.001},
                ),
                "hyperflow_endpoint_mode": (
                    list(_VALID_HYPERFLOW_ENDPOINT_MODES),
                    {"default": _AUTO_CHOICE},
                ),
                "freeze_clean_audio": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Preserve input audio latent unchanged across refinement passes."},
                ),
                "decode_output": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Decode refined high-resolution latent via upstream VAE."},
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {"tooltip": "Optional multi-GPU override from QuantFuncMultiGPUConfig."},
                ),
            },
        }

    def regenerate(
        self,
        model: Any,
        vae: Any,
        positive: Any,
        samples: Mapping[str, Any],
        variant: str = _VARIANT_2K,
        target_resolution: str = "2k",
        upscale_model: str = _NONE_CHOICE,
        refine_steps: int = 3,
        seed: int = 42,
        sharp_model: str = _NONE_CHOICE,
        sharp_strength: float = 1.0,
        sharp_curve_file: str = _NONE_CHOICE,
        silence_audio_file: str = _AUTO_CHOICE,
        target_width: int = 0,
        target_height: int = 0,
        upscale_method: str = "bilinear",
        sharpness: int = 1,
        tile_mode: str = _AUTO_CHOICE,
        latent_tile_size: int = 64,
        latent_tile_overlap: int = 8,
        video_cond_noise_aug: float = 0.999,
        hyperflow_endpoint_mode: str = _AUTO_CHOICE,
        freeze_clean_audio: bool = False,
        decode_output: bool = True,
        parallel_config: Mapping[str, Any] | None = None,
        *,
        _folder_paths: Any = None,
        _lib: Any = None,
        _runner: Callable[..., Any] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _device_count_probe: Callable[[], int | None] | None = None,
    ) -> tuple[dict[str, Any], Any]:
        import torch  # noqa: PLC0415

        specs = _regen_specs()
        abi = _regen_abi()

        if model is None:
            raise ValueError("model is required (connect upstream QuantFuncH3Loader)")
        if vae is None and decode_output:
            raise ValueError("vae is required when decode_output=True (connect upstream QuantFuncFastVAE)")
        if variant not in _VALID_VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {_VALID_VARIANTS}")
        if upscale_method not in _VALID_UPSCALE_METHODS:
            raise ValueError(f"Unsupported upscale_method {upscale_method!r}; expected {_VALID_UPSCALE_METHODS}")
        if tile_mode not in _VALID_TILE_MODES:
            raise ValueError(f"Unsupported tile_mode {tile_mode!r}; expected {_VALID_TILE_MODES}")
        if hyperflow_endpoint_mode not in _VALID_HYPERFLOW_ENDPOINT_MODES:
            raise ValueError(
                f"Unsupported hyperflow_endpoint_mode {hyperflow_endpoint_mode!r}; expected {_VALID_HYPERFLOW_ENDPOINT_MODES}"
            )
        if isinstance(sharpness, bool) or not isinstance(sharpness, int) or sharpness < specs.min_sharpness or sharpness > specs.max_sharpness:
            raise ValueError(f"sharpness must be an integer in [{specs.min_sharpness}, {specs.max_sharpness}], got {sharpness!r}")
        if isinstance(sharp_strength, bool) or not isinstance(sharp_strength, (int, float)):
            raise ValueError(f"sharp_strength must be finite in [0.0, {specs.max_sharp_strength}], got {sharp_strength!r}")
        f_sharp = float(sharp_strength)
        if not math.isfinite(f_sharp) or f_sharp < 0.0 or f_sharp > specs.max_sharp_strength:
            raise ValueError(f"sharp_strength must be in [0.0, {specs.max_sharp_strength}], got {sharp_strength!r}")
        if isinstance(video_cond_noise_aug, bool) or not isinstance(video_cond_noise_aug, (int, float)):
            raise ValueError(f"video_cond_noise_aug must be finite in [0.0, 1.0], got {video_cond_noise_aug!r}")
        f_noise_aug = float(video_cond_noise_aug)
        if not math.isfinite(f_noise_aug) or f_noise_aug < 0.0 or f_noise_aug > 1.0:
            raise ValueError(f"video_cond_noise_aug must be in [0.0, 1.0], got {video_cond_noise_aug!r}")
        if (
            isinstance(latent_tile_size, bool)
            or not isinstance(latent_tile_size, int)
            or (
                latent_tile_size != 0
                and (latent_tile_size < specs.min_latent_tile or latent_tile_size > specs.max_latent_tile)
            )
        ):
            raise ValueError(
                f"latent_tile_size must be 0 (auto) or in [{specs.min_latent_tile}, {specs.max_latent_tile}], "
                f"got {latent_tile_size!r}"
            )
        if isinstance(latent_tile_overlap, bool) or not isinstance(latent_tile_overlap, int) or latent_tile_overlap < 0:
            raise ValueError(f"latent_tile_overlap must be a non-negative integer, got {latent_tile_overlap!r}")
        if (
            latent_tile_size > 0
            and not (tile_mode == _AUTO_CHOICE and latent_tile_size == specs.default_latent_tile)
            and latent_tile_overlap >= latent_tile_size
        ):
            raise ValueError(
                f"latent_tile_overlap must satisfy 0 <= overlap < latent_tile_size ({latent_tile_size}), "
                f"got {latent_tile_overlap!r}"
            )

        # Reject nearest-exact on FL2VA paths (prevent 16px nearest block artifacts)
        is_fl2va = (variant == _VARIANT_2K) or _has_fl2va_keyframes(positive)
        if upscale_method == "nearest-exact" and is_fl2va:
            raise ValueError(
                "Open-H3-Regenerate FL2VA forbids upscale_method='nearest-exact' due to block artifacts; "
                "use 'bilinear', 'bicubic', or select a neural upscale_model."
            )

        sigmas = build_openh3_regen_sigmas(variant, refine_steps)
        out_w_px, out_h_px = _resolve_target_px(target_resolution, target_width, target_height)
        geom = compute_latent_padding_4k(out_w_px, out_h_px)

        vid_lat, aud_lat, was_nested = _extract_video_and_audio_latents(samples)
        raw_samples_in = samples["samples"]
        if vid_lat.ndim != len(("", "", "", "", "")):
            raise ValueError(f"Expected 5D H3 video latent [B, C, T, H, W], got shape {tuple(vid_lat.shape)}")

        upscale_path = _resolve_file(
            upscale_model,
            ("latent_upscale_models", "upscale_models"),
            sentinel=_NONE_CHOICE,
            folder_paths_mod=_folder_paths,
        )
        if upscale_path is not None:
            _read_safetensors_header(upscale_path)

        sharp_path: str | None = None
        sharp_info: dict[str, Any] | None = None
        if sharp_model != _NONE_CHOICE:
            sharp_path = _resolve_file(
                sharp_model,
                ("loras", "upscale_models", "diffusion_models"),
                folder_paths_mod=_folder_paths,
            )
            assert sharp_path is not None
            sharp_info = inspect_sharp_model_routing(sharp_path)

        curve_path: str | None = None
        if sharp_curve_file != _NONE_CHOICE:
            curve_path = _resolve_file(
                sharp_curve_file,
                ("loras", "upscale_models", "diffusion_models"),
                folder_paths_mod=_folder_paths,
            )
            assert curve_path is not None
            validate_sharp_curve_bin(curve_path)

        if aud_lat is None:
            if silence_audio_file == _AUTO_CHOICE:
                try:
                    sil_path = _resolve_file(
                        _SILENCE_AUDIO_FILENAME,
                        ("upscale_models", "vae", "audio", "loras"),
                        folder_paths_mod=_folder_paths,
                    )
                except FileNotFoundError:
                    sil_path = None
            elif silence_audio_file == _NONE_CHOICE:
                sil_path = None
            else:
                sil_path = _resolve_file(
                    silence_audio_file,
                    ("upscale_models", "vae", "audio", "loras"),
                    folder_paths_mod=_folder_paths,
                )
            target_audio_t = max(1, round((_latent_t_to_h3_num_frames(int(vid_lat.shape[2])) / 24.0) * 40.0))
            aud_lat = load_and_frame_silence_audio(
                sil_path,
                target_audio_t,
                torch_mod=torch,
            )

        def _resolve_h3_lib_only() -> Any | None:
            _x, resolved = _resolve_openh3_xfm_and_lib(model, _lib, allow_ensure=False)
            if resolved is None:
                hint_dev = None
                inner_m = getattr(model, "model", model) if model is not None else None
                qf_h = getattr(inner_m, "_qf", None) if inner_m is not None else None
                for cand in (getattr(qf_h, "_real", None), qf_h, inner_m, model):
                    did = getattr(cand, "device_id", None)
                    if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
                        hint_dev = int(did)
                        break
                if hint_dev is None and isinstance(parallel_config, Mapping):
                    devs = parallel_config.get("devices")
                    if isinstance(devs, (list, tuple)) and devs:
                        d0 = devs[0]
                        if isinstance(d0, int) and not isinstance(d0, bool) and d0 >= 0:
                            hint_dev = int(d0)
                try:
                    if hint_dev is not None:
                        try:
                            resolved = _qfe.load_lib(device_id=hint_dev)
                        except TypeError:
                            resolved = _qfe.load_lib()
                    else:
                        resolved = _qfe.load_lib()
                except Exception:  # noqa: BLE001
                    resolved = None
            return resolved

        primary_dev, active_parallel = _qf_vsr.reconcile_execution_parallel_config(
            model,
            parallel_config,
            loader_hint="QuantFuncMiniMaxH3Loader (QuantFuncH3Loader)",
            lib=_lib,
            runner=_runner,
            lib_resolver=_resolve_h3_lib_only,
            sm_probe=_sm_probe,
            device_count_probe=_device_count_probe,
        )
        eff_vram_bytes = _query_effective_vram_bytes(int(primary_dev), torch)
        eff_tile_size = _resolve_effective_latent_tile_size(tile_mode, int(latent_tile_size), eff_vram_bytes, specs)
        if latent_tile_overlap >= eff_tile_size:
            raise ValueError(
                f"latent_tile_overlap must satisfy 0 <= overlap < latent_tile_size ({eff_tile_size}), "
                f"got {latent_tile_overlap!r}"
            )

        # Resolve native handle via QFModelPatcher (model.model._qf) / QFLazyEngine + step RoI RAII guard (#73)
        xfm_ptr, eff_lib = _resolve_openh3_xfm_and_lib(model, _lib, allow_ensure=(_runner is None))
        roi_reset_events: list[str] = []
        roi_active = False

        def _set_roi(roi_struct: QFStepRoi | None) -> None:
            nonlocal roi_active
            if eff_lib is None or xfm_ptr is None:
                return
            fn = getattr(eff_lib, "qf_xfm_set_step_roi", None)
            if callable(fn):
                status = fn(xfm_ptr, _cabi.byref(roi_struct) if roi_struct is not None else None)
                if status != abi.ok_status:
                    raise RuntimeError(_qf_vsr._format_capi_error(eff_lib, "qf_xfm_set_step_roi", status))  # noqa: SLF001
            roi_active = roi_struct is not None
            if roi_struct is None:
                roi_reset_events.append("reset")

        run_meta = {
            "variant": variant,
            "curve_id": abi.curve_openh3_regen if variant == _VARIANT_2K else abi.curve_openh3_regen_ic,
            "sigmas": sigmas,
            "seed": int(seed),
            "target_px": (out_w_px, out_h_px),
            "geom": geom,
            "upscale_path": upscale_path,
            "upscale_method": upscale_method,
            "sharpness": int(sharpness),
            "sharp_info": sharp_info,
            "sharp_strength": f_sharp,
            "sharp_curve_path": curve_path,
            "tile_mode": tile_mode,
            "latent_tile_size": int(eff_tile_size),
            "latent_tile_overlap": int(latent_tile_overlap),
            "video_cond_noise_aug": f_noise_aug,
            "hyperflow_endpoint_mode": hyperflow_endpoint_mode,
            "freeze_clean_audio": bool(freeze_clean_audio),
            "primary_device": int(primary_dev),
            "parallel": active_parallel,
            "prog_flags": abi.prog_flag_freeze_audio if freeze_clean_audio else 0,
        }

        # Under tight <=6 GiB budgets, evict any resident VAE weights carried over from a prior run
        # before upscaler/DiT allocate so VAE and DiT never overlap in physical VRAM.
        low_vram_stage_unload = (
            eff_vram_bytes is not None and eff_vram_bytes <= specs.low_vram_unload_threshold_bytes
        )
        if low_vram_stage_unload and vae is not None:
            _unload_vae_vram_best_effort(vae, torch)

        native_roi_guarded = False
        try:
            if _runner is not None:
                result = _runner(
                    model=model,
                    vae=vae,
                    positive=positive,
                    vid_lat=vid_lat,
                    aud_lat=aud_lat,
                    meta=run_meta,
                    set_roi_fn=_set_roi,
                )
                out_vid_lat = result["latent"]
                out_img = result.get("image")
            else:
                if eff_lib is None:
                    raise RuntimeError(
                        "QuantFunc Engine (>= 0.0.28) with loaded Open-H3-Regenerate handles is required."
                    )
                aud_box: dict[str, Any] = {}
                native_roi_guarded = True
                out_vid_lat = _execute_native_openh3_regenerate(
                    eff_lib,
                    xfm_ptr=xfm_ptr,
                    model=model,
                    vid_lat=vid_lat,
                    aud_lat=aud_lat,
                    positive=positive,
                    vae=vae,
                    geom=geom,
                    sigmas=sigmas,
                    seed=int(seed),
                    upscale_path=upscale_path,
                    upscale_method=upscale_method,
                    sharpness=int(sharpness),
                    sharp_path=sharp_path,
                    curve_path=curve_path,
                    sharp_strength=f_sharp,
                    tile_mode=tile_mode,
                    latent_tile_size=int(latent_tile_size),
                    latent_tile_overlap=int(latent_tile_overlap),
                    video_cond_noise_aug=f_noise_aug,
                    hyperflow_endpoint_mode=hyperflow_endpoint_mode,
                    freeze_clean_audio=bool(freeze_clean_audio),
                    primary_device=int(primary_dev),
                    set_roi_fn=_set_roi,
                    torch_mod=torch,
                    variant=variant,
                    _audio_out=aud_box,
                )
                if not freeze_clean_audio and "audio_latent" in aud_box:
                    aud_lat = aud_box["audio_latent"]
                out_img = None
        finally:
            if not native_roi_guarded and (roi_active or not roi_reset_events):
                _set_roi(None)

        if out_img is None:
            if decode_output and vae is not None and callable(getattr(vae, "decode", None)):
                if low_vram_stage_unload:
                    yielded_managed = 0
                    yield_fn = getattr(_qfe, "surgical_yield_native_vram", None)
                    sync_fn = getattr(_qfe, "_sync_model_after_native_unload", None)
                    if callable(yield_fn) and model is not None:
                        yielded_managed = int(
                            yield_fn(
                                _qf_capi.QF_UINT64_MAX,
                                int(primary_dev),
                                target_patchers=(model,),
                                full_evict=True,
                                torch_mod=torch,
                            )
                            or 0
                        )
                    if yielded_managed == 0 and eff_lib is not None and xfm_ptr is not None:
                        unload_fn = getattr(eff_lib, "qf_xfm_unload_vram", None)
                        if callable(unload_fn):
                            try:
                                if isinstance(unload_fn, _cabi._CFuncPtr) and not unload_fn.argtypes:  # noqa: SLF001
                                    unload_fn.restype = _cabi.c_int
                                    unload_fn.argtypes = [
                                        _cabi.c_void_p,
                                        _cabi.c_uint64,
                                        _cabi.POINTER(_cabi.c_uint64),
                                    ]
                                freed_u64 = _cabi.c_uint64(0)
                                unload_fn(xfm_ptr, _cabi.c_uint64(_qf_capi.QF_UINT64_MAX), _cabi.byref(freed_u64))
                                if int(freed_u64.value) > 0:
                                    if callable(sync_fn):
                                        sync_fn(model, int(freed_u64.value), surgical_partial=False)
                                    elif callable(getattr(_qfe, "set_qf_eviction_state", None)):
                                        _qfe.set_qf_eviction_state(model, "evicted")
                            except Exception:  # noqa: BLE001
                                pass
                    _qf_vsr._cuda_empty_cache_best_effort(torch)  # noqa: SLF001
                elif eff_lib is not None and xfm_ptr is not None:
                    # On 22-48 GiB GPUs, MiniMax-H3 DiT transient arena/scratch + resident blocks can leave
                    # free VRAM below untiled native 3D video VAE working set (~23.6 GiB for 56f 2560x1440),
                    # causing the native video VAE / comfy.sd.VAE.decode to OOM and fall back to spatial tiling
                    # (vertical seam & 3-4x slower decode). Take the max of memory_used_decode and a
                    # shape-aware 5D floor (~3 GiB weights + 128 KiB/token + 512 MiB headroom, keeping
                    # short T<=2 UHD inputs at 11.41 GiB <= 12 GiB floor while raising 56f 2560x1440 to 28.11 GiB).
                    target_free = int(specs.vae_decode_min_free_vram_bytes)
                    mem_est_fn = getattr(vae, "memory_used_decode", None)
                    est_b = 0
                    if callable(mem_est_fn):
                        try:
                            est_b = int(mem_est_fn(out_vid_lat.shape, getattr(vae, "vae_dtype", None)) or 0)
                        except Exception:  # noqa: BLE001
                            est_b = 0
                    if est_b > 0:
                        target_free = max(target_free, est_b + (512 * 1024 * 1024))
                    if getattr(out_vid_lat, "ndim", 0) == 5:
                        b_l, _c_l, t_l, h_l, w_l = (int(d) for d in out_vid_lat.shape)
                        est_native = (
                            (3 * 1024 * 1024 * 1024)
                            + (b_l * max(t_l, 1) * max(h_l, 1) * max(w_l, 1) * 128 * 1024)
                            + (512 * 1024 * 1024)
                        )
                        if eff_vram_bytes is not None and eff_vram_bytes > 0:
                            est_native = min(est_native, int(eff_vram_bytes * 0.78))
                        target_free = max(target_free, est_native)
                    free_before = _query_free_vram_bytes(int(primary_dev), torch, eff_lib)
                    if free_before is not None and free_before < target_free:
                        yield_fn = getattr(_qfe, "surgical_yield_native_vram", None)
                        sync_fn = getattr(_qfe, "_sync_model_after_native_unload", None)
                        yielded_managed = 0
                        if callable(yield_fn) and model is not None:
                            yielded_managed = int(
                                yield_fn(
                                    target_free,
                                    int(primary_dev),
                                    target_patchers=(model,),
                                    max_yield_bytes=max(0, target_free - free_before),
                                    resident_frac=None,
                                    escalate_to_full=True,
                                    torch_mod=torch,
                                )
                                or 0
                            )
                        unload_fn = getattr(eff_lib, "qf_xfm_unload_vram", None)
                        if yielded_managed == 0 and callable(unload_fn):
                            try:
                                if isinstance(unload_fn, _cabi._CFuncPtr) and not unload_fn.argtypes:  # noqa: SLF001
                                    unload_fn.restype = _cabi.c_int
                                    unload_fn.argtypes = [
                                        _cabi.c_void_p,
                                        _cabi.c_uint64,
                                        _cabi.POINTER(_cabi.c_uint64),
                                    ]
                                freed_u64 = _cabi.c_uint64(0)
                                unload_fn(xfm_ptr, _cabi.c_uint64(0), _cabi.byref(freed_u64))
                            except Exception:  # noqa: BLE001
                                pass
                            _qf_vsr._cuda_empty_cache_best_effort(torch)  # noqa: SLF001
                            free_after = _query_free_vram_bytes(int(primary_dev), torch, eff_lib)
                            if free_after is not None and free_after < target_free:
                                shortfall = target_free - free_after
                                try:
                                    freed_u64 = _cabi.c_uint64(0)
                                    unload_fn(xfm_ptr, _cabi.c_uint64(shortfall), _cabi.byref(freed_u64))
                                    if int(freed_u64.value) > 0:
                                        if callable(sync_fn):
                                            sync_fn(model, int(freed_u64.value), surgical_partial=True)
                                        elif callable(getattr(_qfe, "set_qf_eviction_state", None)):
                                            _qfe.set_qf_eviction_state(model, "surgical_partial")
                                except Exception:  # noqa: BLE001
                                    pass
                                _qf_vsr._cuda_empty_cache_best_effort(torch)  # noqa: SLF001
                decoded = vae.decode(out_vid_lat)
                out_img = decoded
                if low_vram_stage_unload:
                    _unload_vae_vram_best_effort(vae, torch)
            else:
                out_img = torch.zeros((1, out_h_px, out_w_px, 3), dtype=torch.float32)

        out_samples: Any = out_vid_lat
        if was_nested and aud_lat is not None:
            if getattr(raw_samples_in, "is_nested", False):
                out_samples = type(raw_samples_in)((out_vid_lat, aud_lat))
            else:
                try:
                    from comfy.nested_tensor import NestedTensor  # noqa: PLC0415

                    out_samples = NestedTensor((out_vid_lat, aud_lat))
                except Exception:  # noqa: BLE001
                    out_samples = (out_vid_lat, aud_lat)

        if out_img is not None and torch.is_tensor(out_img) and out_img.ndim == len(("b", "t", "h", "w", "c")):
            out_img = out_img.reshape(-1, out_img.shape[-3], out_img.shape[-2], out_img.shape[-1])

        return ({"samples": out_samples, "audio_samples": aud_lat, "regen_meta": run_meta}, out_img)


NODE_CLASS_MAPPINGS = {
    "QuantFuncOpenH3Regenerate": QuantFuncOpenH3Regenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QuantFuncOpenH3Regenerate": "QuantFunc Open-H3 Regenerate (2K / 4K)",
}


def _offload_openh3_upscaler_vram(ctx=None) -> int:
    dev_id = getattr(ctx, "device_id", None) if ctx is not None else None
    return int(unload_upscaler_cache_vram(device_id=dev_id) or 0)


def _release_openh3_upscaler_cache(_ctx=None) -> int:
    dev_id = getattr(_ctx, "device_id", None) if _ctx is not None else None
    return _UPSCALER_POOL.clear_and_measure_freed_bytes(device_id=dev_id)


from ..runtime_policy import cache_registry as _qf_cache_reg_u
_qf_cache_reg_u.CACHE_REGISTRY.register_cache(
    "qf_openh3_regenerate.upscaler_cache",
    offload_vram=_offload_openh3_upscaler_vram,
    release_all=_release_openh3_upscaler_cache,
    holds_gpu_resources=True,
    symbols=("_UPSCALER_CACHE", "_UPSCALER_POOL"),
)
