"""QuantFunc PSSR (Fast Base & Quality Base+Draft) ComfyUI Loader and Upscale nodes.

Zero module-level or class-level named numeric constants (model geometry is loaded from
``configs/pssr/qf_native.json``; ABI/trust-boundary limits come from factory functions).
"""

from __future__ import annotations

from .. import _facade as _qf_fac_vsr

from collections.abc import Callable, Mapping, Sequence
from ..capi import abi_helpers as _cabi
from ..capi import vram_budget as _qf_vb
import json
import math
import os
import struct
from types import SimpleNamespace
from typing import Any, NamedTuple

if __package__:
    _qf_capi = _qf_fac_vsr.import_root_module('qf_capi', __name__)
    from ..runtime_policy import _engine_facade as _qfe
    _qmg = _qf_fac_vsr.import_root_module('qf_multigpu', __name__)
    from . import _common_facade as _qf_vsr
else:
    _qf_capi = _qf_fac_vsr.import_root_module('qf_capi', __name__)
    from ..runtime_policy import _engine_facade as _qfe
    _qmg = _qf_fac_vsr.import_root_module('qf_multigpu', __name__)
    from . import _common_facade as _qf_vsr

try:
    import folder_paths as _default_folder_paths
except Exception:  # noqa: BLE001
    _default_folder_paths = None

_FAMILY = "pssr"
_NONE_CHOICE = "none"
_AUTO_CHOICE = "auto"
_MODE_FAST = "fast (base_only)"
_MODE_QUALITY = "quality (base+draft refine)"
_VALID_OFFLOAD_MODES: tuple[str, ...] = ("auto", "resident", "block_offload")
_VALID_COLOR_MATCH_MODES: tuple[str, ...] = ("temporal_affine", "none")
_PSSR_FORBIDDEN_PARALLEL_STRATEGIES: frozenset[str] = frozenset(
    {"cfg_parallel", "hybrid_cfg_sp", "ulysses_sp", "stage_split"}
)
_LEGACY_WAN21_IN_DIM_TAG = "WAN_LEGACY_21"

_PLUGIN_DIR = _qf_fac_vsr.PLUGIN_ROOT
_CONFIG_PATH = os.path.join(_PLUGIN_DIR, "configs", "pssr", "qf_native.json")
_DIM5 = _cabi.c_int32 * len(("", "", "", "", ""))
_DIM3 = _cabi.c_int32 * len(("", "", ""))


class _PssrLimits(NamedTuple):
    max_header_bytes: int
    max_planned_tiles: int
    max_elements: int
    max_frames: int
    max_res: int
    min_res: int
    max_vram_budget_mb: int
    vram_step: int
    default_vram_budget_bytes: int
    min_engine_version: tuple[int, int, int]
    file_attribute_reparse_point: int
    wan21_in_dim: int
    wan21_flat_dim: int
    pssr_in_dim: int
    pssr_flat_dim: int
    pssr_model_dim: int
    context_rank: int
    patch_5d_rank: int
    patch_2d_rank: int
    image_rank: int
    rgb_channels: int
    rgba_channels: int
    preset_step_min: int
    nominal_time_scale: float
    low_vram_threshold_bytes: int
    mid_vram_unload_bytes: int
    affine_std_eps: float
    affine_max_gain_dev: float
    affine_max_bias_dev: float
    lanczos_low_vram_f_chunk: int
    temporal_blend_gpu_max_bytes: int


def _pssr_limits() -> _PssrLimits:
    return _PssrLimits(
        max_header_bytes=128 * 1024 * 1024,
        max_planned_tiles=4096,
        max_elements=256 * 1024 * 1024,
        max_frames=65536,
        max_res=16384,
        min_res=64,
        max_vram_budget_mb=_qf_vb.MAX_VRAM_BUDGET_MB,
        vram_step=256,
        default_vram_budget_bytes=16 * 1024 * 1024 * 1024,
        min_engine_version=(0, 0, 28),
        file_attribute_reparse_point=0x0400,
        wan21_in_dim=16,
        wan21_flat_dim=64,
        pssr_in_dim=32,
        pssr_flat_dim=128,
        pssr_model_dim=1536,
        context_rank=3,
        patch_5d_rank=5,
        patch_2d_rank=2,
        image_rank=4,
        rgb_channels=3,
        rgba_channels=4,
        preset_step_min=1,
        nominal_time_scale=1000.0,
        low_vram_threshold_bytes=7 * 1024 * 1024 * 1024,
        mid_vram_unload_bytes=24 * 1024 * 1024 * 1024,
        affine_std_eps=1e-4,
        affine_max_gain_dev=0.08,
        affine_max_bias_dev=0.08,
        lanczos_low_vram_f_chunk=4,
        temporal_blend_gpu_max_bytes=128 * 1024 * 1024,
    )


# ── ABI v17 ctypes Structs (#74, #81, #82, re-exported from qf_capi) ──────────

QFEnhanceVsrPostprocessParams = _qf_capi.QFEnhanceVsrPostprocessParams
QFPssrTileRect = _qf_capi.QFUpscaleTileRect
QFPssrTilePlanParams = _qf_capi.QFUpscaleTilePlanParams

_PSSR_REQUIRED_SIGNATURES = (
    ("qf_enhance_vsr_postprocess", _cabi.c_int, [_cabi.POINTER(QFEnhanceVsrPostprocessParams)]),
    ("qf_default_upscale_tile_plan_params", QFPssrTilePlanParams, []),
    ("qf_upscale_plan_tiles", _cabi.c_int, [_cabi.POINTER(QFPssrTilePlanParams)]),
)


def bind_pssr_capi(lib: Any) -> bool:
    """Bind optional ABI v17 PSSR symbols (#74, #81, #82) via qf_capi without breaking older libs."""
    if lib is None:
        return False
    _qf_vsr._bind_vsr_core_signatures(lib)
    _qf_capi.bind_optional_signatures(
        lib,
        (
            ("qf_default_step_params", _qf_capi.QFStepParams, []),
            ("qf_xfm_step", _cabi.c_int, [_cabi.c_void_p, _cabi.POINTER(_qf_capi.QFStepParams)]),
            ("qf_default_vae_decode_params", _qf_capi.QFVaeDecodeParams, []),
            ("qf_vae_decode", _cabi.c_int, [_cabi.c_void_p, _cabi.POINTER(_qf_capi.QFVaeDecodeParams)]),
            ("qf_default_vae_encode_params", _qf_capi.QFVaeEncodeParams, []),
            ("qf_vae_encode", _cabi.c_int, [_cabi.c_void_p, _cabi.POINTER(_qf_capi.QFVaeEncodeParams)]),
        ),
    )
    return bool(_qf_capi.bind_optional_signatures(lib, _PSSR_REQUIRED_SIGNATURES))


def has_pssr_capi(lib: Any) -> bool:
    """Return True if PSSR ABI v17 symbols (#74, #81, #82) are available on ``lib``."""
    return bind_pssr_capi(lib)


def _resolve_pssr_lib(lib: Any = None, *, device_id: int | None = None) -> Any | None:
    """Return supplied ctypes library or try loading native runtime via qf_engine."""
    if lib is not None:
        bind_pssr_capi(lib)
        return lib
    try:
        if device_id is not None:
            try:
                loaded = _qfe.load_lib(device_id=int(device_id))
            except TypeError:
                loaded = _qfe.load_lib()
        else:
            loaded = _qfe.load_lib()
        bind_pssr_capi(loaded)
        return loaded
    except Exception:  # noqa: BLE001
        return None


def assert_pssr_engine_version(lib: Any) -> None:
    """Fail-closed unless ``lib`` reports >= 0.0.28 and provides PSSR ABI v17 symbols."""
    min_ver = _pssr_limits().min_engine_version
    parsed = _qfe.engine_version_tuple(lib)
    if parsed is None or parsed < min_ver:
        raw_ver = None
        if lib is not None and callable(getattr(lib, "qf_version", None)):
            try:
                raw_ver = lib.qf_version()
            except Exception:  # noqa: BLE001
                raw_ver = None
        raise RuntimeError(
            f"QuantFunc PSSR requires QuantFunc Engine >= {'.'.join(str(x) for x in min_ver)}, "
            f"found {raw_ver!r}. Please update QuantFunc Engine."
        )
    if not has_pssr_capi(lib):
        raise RuntimeError(
            "Loaded QuantFunc Engine library is missing ABI v17 PSSR postprocess/tiler symbols. "
            "Please update QuantFunc Engine to >= 0.0.28."
        )


# ── Helpers: Manifest, Secret Isolation, Auth, Safe Paths & Validation ────────


def load_pssr_manifest() -> dict[str, Any]:
    """Load ``configs/pssr/qf_native.json`` as single source of truth."""
    with open(_CONFIG_PATH, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or doc.get("family") != _FAMILY:
        raise RuntimeError(f"Invalid PSSR config manifest at {_CONFIG_PATH}")
    return doc


def _is_reparse_point(st_res: os.stat_result) -> bool:
    return _qf_vsr._is_reparse_point(st_res)  # noqa: SLF001


def _list_model_choices(
    folder_names: Sequence[str],
    *,
    extensions: tuple[str, ...] = (".safetensors",),
    prefix_choices: Sequence[str] = (),
    folder_paths_mod: Any = None,
) -> list[str]:
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    return _qf_vsr.list_model_choices(
        folder_names,
        extensions=extensions,
        prefix_choices=prefix_choices,
        folder_paths_mod=fp,
    )


def _resolve_model_file(
    name: str,
    folder_names: Sequence[str],
    *,
    allow_sentinel: str | None = None,
    folder_paths_mod: Any = None,
) -> str | None:
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    return _qf_vsr.resolve_model_file_path(
        name,
        folder_names,
        sentinel=allow_sentinel,
        folder_paths_mod=fp,
    )


def sniff_safetensors_header_safe(path: str) -> dict[str, Any]:
    """Validate regular .safetensors file (HF Hub file symlinks allowed) and return parsed JSON header."""
    header, _data_start, _file_size = _qf_vsr.read_safetensors_header_safe(path)
    return header


def _strip_model_prefix(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _find_tensor_entry(header: Mapping[str, Any], suffix: str) -> Mapping[str, Any] | None:
    for k, v in header.items():
        if k == "__metadata__" or not isinstance(v, Mapping):
            continue
        norm = _strip_model_prefix(k)
        if norm == suffix or norm.endswith("." + suffix):
            return v
    return None


def _validate_pssr_base_checkpoint(path: str, filename: str) -> dict[str, Any]:
    """Validate PSSR Base 30L header and fail closed on Wan 2.1 legacy 16-channel checkpoints."""
    lim = _pssr_limits()
    header = sniff_safetensors_header_safe(path)
    low_name = os.path.basename(filename).lower()
    pe = _find_tensor_entry(header, "patch_embedding.weight")
    if pe is not None:
        shape = pe.get("shape")
        if not isinstance(shape, list) or len(shape) not in (lim.patch_2d_rank, lim.patch_5d_rank):
            raise ValueError(f"Invalid PSSR patch_embedding.weight shape {shape!r} in {filename!r}")
        in_ch = int(shape[1])
        is_wan21_5d = len(shape) == lim.patch_5d_rank and in_ch == lim.wan21_in_dim
        is_wan21_2d = len(shape) == lim.patch_2d_rank and in_ch == lim.wan21_flat_dim
        if is_wan21_5d or is_wan21_2d:
            raise ValueError(
                f"{_LEGACY_WAN21_IN_DIM_TAG}: legacy Wan 2.1 16-channel checkpoint {filename!r} "
                f"is unsupported by PSSR (expected 32-channel latent+condition concat input)."
            )
        if len(shape) == lim.patch_5d_rank and in_ch != lim.pssr_in_dim:
            raise ValueError(
                f"Invalid PSSR Base patch_embedding input channels {in_ch}; expected {lim.pssr_in_dim}"
            )
        if len(shape) == lim.patch_2d_rank and in_ch != lim.pssr_flat_dim:
            raise ValueError(
                f"Invalid PSSR Base flattened patch_embedding width {in_ch}; expected {lim.pssr_flat_dim}"
            )
        if int(shape[0]) != lim.pssr_model_dim:
            raise ValueError(
                f"Invalid PSSR Base hidden dimension {shape[0]}; expected {lim.pssr_model_dim}"
            )
    elif "wan21" in low_name or "wan2.1" in low_name:
        raise ValueError(
            f"{_LEGACY_WAN21_IN_DIM_TAG}: legacy Wan 2.1 checkpoint {filename!r} is unsupported by PSSR."
        )
    return header


def _validate_pssr_draft_checkpoint(path: str, filename: str) -> dict[str, Any]:
    """Validate PSSR Draft 10L checkpoint header."""
    lim = _pssr_limits()
    header = sniff_safetensors_header_safe(path)
    pe = _find_tensor_entry(header, "patch_embedding.weight")
    if pe is not None:
        shape = pe.get("shape") or []
        if len(shape) >= lim.patch_2d_rank and int(shape[1]) in (lim.wan21_in_dim, lim.wan21_flat_dim):
            raise ValueError(
                f"{_LEGACY_WAN21_IN_DIM_TAG}: Draft checkpoint {filename!r} has legacy 16-channel input."
            )
    tensor_keys = [k for k in header if k != "__metadata__"]
    has_draft_hint = any(("fusion_fc" in k or "fc_layers" in k or "blocks." in k) for k in tensor_keys)
    if not has_draft_hint:
        raise ValueError(f"Draft checkpoint {filename!r} is missing expected PSSR Draft/transformer keys")
    return header


def validate_empty_context_file(path: str, manifest: Mapping[str, Any]) -> tuple[int, ...]:
    """Validate external empty prompt context safetensors ('context': [1, 1..512, 4096])."""
    lim = _pssr_limits()
    pssr_cfg = manifest["pssr_config"]
    expected_key = str(pssr_cfg["empty_context_key"])
    text_dim = int(pssr_cfg["text_dim"])
    max_tokens = int(pssr_cfg["max_text_tokens"])
    header = sniff_safetensors_header_safe(path)
    entry = header.get(expected_key)
    if not isinstance(entry, Mapping):
        raise ValueError(
            f"PSSR_NO_CTX: empty context file {path!r} is missing required tensor {expected_key!r}"
        )
    shape = entry.get("shape")
    if not isinstance(shape, list) or len(shape) != lim.context_rank:
        raise ValueError(
            f"PSSR_NO_CTX: empty context tensor {expected_key!r} must have shape [1, L, {text_dim}], got {shape!r}"
        )
    b, seq_len, dim = int(shape[0]), int(shape[1]), int(shape[2])
    if b != 1 or seq_len < 1 or seq_len > max_tokens or dim != text_dim:
        raise ValueError(
            f"PSSR_NO_CTX: empty context tensor {expected_key!r} shape {tuple(shape)} out of bounds "
            f"[1, 1..{max_tokens}, {text_dim}]"
        )
    return (b, seq_len, dim)


def _validate_pssr_parallel_config(
    parallel_config: Mapping[str, Any] | None,
    *,
    role: str = "transformer",
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
) -> tuple[int, dict[str, Any] | None]:
    """Normalize QF_PARALLEL_CONFIG and reject heterogeneous SM or unsupported strategies for PSSR."""
    if parallel_config is None:
        return 0, None
    if not isinstance(parallel_config, Mapping):
        raise ValueError("parallel_config must be a mapping produced by QuantFuncMultiGPUConfig")
    raw_strat = str(parallel_config.get("strategy", "auto")).strip().lower()
    if raw_strat in _PSSR_FORBIDDEN_PARALLEL_STRATEGIES:
        raise ValueError(
            "PSSR does not support non-'auto' parallel strategy; use 'auto'."
        )
    norm_cfg = _qmg.normalize_parallel_config(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=True,
    )
    norm_strat = str(norm_cfg.get("strategy", "auto")).strip().lower()
    if norm_strat in _PSSR_FORBIDDEN_PARALLEL_STRATEGIES:
        raise ValueError(
            "PSSR does not support non-'auto' parallel strategy; use 'auto'."
        )
    primary, cfg = _qmg.inject_parallel_into_create_config(
        None,
        norm_cfg,
        role=role,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=True,
    )
    payload = cfg.get("parallel")
    return int(primary), (dict(payload) if payload is not None else None)


def _normalize_pssr_mode(mode: Any) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"PSSR mode must be a string, got {type(mode).__name__}")
    norm = mode.strip().lower()
    if norm in ("fast", _MODE_FAST.lower(), "base_only"):
        return "fast"
    if norm in ("quality", _MODE_QUALITY.lower(), "full_draft", "base+draft"):
        return "quality"
    raise ValueError(f"Unsupported PSSR mode {mode!r}; expected {_MODE_FAST!r} or {_MODE_QUALITY!r}")


def _validate_finite_range(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [{lo}, {hi}], got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < lo or fval > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value!r}")
    return fval


def _resolve_pssr_target_hw(
    in_h: int,
    in_w: int,
    scale: float,
    target_preset: str,
    target_width: int,
    target_height: int,
    manifest: Mapping[str, Any],
) -> tuple[int, int]:
    """Compute 16-aligned target (out_h, out_w) from explicit override, preset, or scale."""
    pssr_cfg = manifest["pssr_config"]
    align = int(pssr_cfg["align_multiple"])
    min_dim = int(pssr_cfg["min_resolution"])
    max_dim = int(pssr_cfg["max_resolution"])

    if isinstance(target_width, bool) or not isinstance(target_width, int):
        raise ValueError(f"target_width must be an integer, got {target_width!r}")
    if isinstance(target_height, bool) or not isinstance(target_height, int):
        raise ValueError(f"target_height must be an integer, got {target_height!r}")
    if (target_width > 0) != (target_height > 0):
        raise ValueError("target_width and target_height must both be > 0 or both 0")
    if target_width > 0:
        if target_width < min_dim or target_width > max_dim or target_height < min_dim or target_height > max_dim:
            raise ValueError(
                f"Explicit target dimensions ({target_width}, {target_height}) out of bounds [{min_dim}, {max_dim}]"
            )
        return _qf_vsr.align_up(target_height, align), _qf_vsr.align_up(target_width, align)

    presets = pssr_cfg["presets"]
    if target_preset != "auto_from_scale":
        if target_preset not in presets:
            raise ValueError(f"Unsupported PSSR target_preset {target_preset!r}")
        ref_w, ref_h = (int(x) for x in presets[target_preset])
        target_area = float(ref_w * ref_h)
        ratio = float(in_w) / float(max(1, in_h))
        est_h = math.sqrt(target_area / max(ratio, 1e-6))
        est_w = est_h * ratio
        out_h = max(min_dim, min(max_dim, _qf_vsr.align_up(int(round(est_h)), align)))
        out_w = max(min_dim, min(max_dim, _qf_vsr.align_up(int(round(est_w)), align)))
        return out_h, out_w

    allowed_scales = tuple(float(x) for x in pssr_cfg["scale_choices"])
    fscale = _validate_finite_range(scale, "scale", min(allowed_scales), max(allowed_scales))
    if not any(abs(fscale - s) < 1e-6 for s in allowed_scales):
        raise ValueError(f"PSSR scale must be one of {allowed_scales}, got {scale!r}")
    out_h = max(min_dim, min(max_dim, _qf_vsr.align_up(int(round(in_h * fscale)), align)))
    out_w = max(min_dim, min(max_dim, _qf_vsr.align_up(int(round(in_w * fscale)), align)))
    return out_h, out_w


def plan_pssr_temporal_windows(
    total_frames: int,
    window_frames: int,
    window_overlap: int,
    *,
    temporal_scale: int | None = None,
) -> list[dict[str, int]]:
    """Compute PSSR temporal windows implementing P8b skip_leading=1 semantics."""
    pssr_cfg = load_pssr_manifest()["pssr_config"]
    t_scale = int(temporal_scale if temporal_scale is not None else pssr_cfg["temporal_scale"])
    if t_scale < 1:
        raise ValueError(f"PSSR temporal_scale must be >= 1, got {t_scale!r}")
    return _qf_vsr.plan_temporal_windows(
        total_frames,
        window_frames,
        window_overlap,
        min_window_frames=int(pssr_cfg["min_window_frames"]),
        max_window_frames=int(pssr_cfg["max_window_frames"]),
        window_stride=int(pssr_cfg["window_stride"]),
        max_overlap=int(window_frames) if isinstance(window_frames, int) and not isinstance(window_frames, bool) else None,
        overlap_stride=1,
        family_label="PSSR",
    )


def pssr_flow_sigma(raw_t: float, flow_shift: float = 5.0) -> float:
    """Compute PSSR FlowScheduler sigma: 5*raw / (1 + 4*raw) generalized by shift."""
    return (flow_shift * raw_t) / (1.0 + (flow_shift - 1.0) * raw_t)


def _bf16_round_f32(val: float) -> float:
    """Round float32 scalar to bfloat16 round-to-nearest-even, matching FlowScheduler::bf16Scalar."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def resolve_pssr_flow_sigmas(nominal_times: Sequence[int | float], flow_shift: float = 5.0) -> list[float]:
    """Look up PSSR FlowScheduler sigmas via exact 1000-entry BF16-rounded LUT."""
    n_lut = int(_pssr_limits().nominal_time_scale)
    half = n_lut // 2
    step = -1.0 / float(n_lut)
    sigmas_lut: list[float] = []
    ts_lut: list[float] = []
    for i in range(n_lut):
        raw = (1.0 + step * float(i)) if i < half else (0.0 - step * float(n_lut - i))
        sigma = pssr_flow_sigma(raw, float(flow_shift))
        sigmas_lut.append(sigma)
        ts_lut.append(sigma * float(n_lut))

    resolved: list[float] = []
    for nom in nominal_times:
        actual = _bf16_round_f32(float(nom))
        best = min(range(n_lut), key=lambda idx: abs(ts_lut[idx] - actual))
        resolved.append(sigmas_lut[best])
    return resolved


def _split_rgb_alpha(images: Any, torch_mod: Any) -> tuple[Any, Any | None]:
    return _qf_vsr.split_rgb_alpha(images, torch_mod=torch_mod, return_original_rgb=True)


def _passthrough_audio(audio: Any, *, expected_frames: int, actual_frames: int) -> Any:
    return _qf_vsr.passthrough_vsr_audio(
        audio,
        expected_frames=expected_frames,
        actual_frames=actual_frames,
        validate_mapping=True,
    )


# ── Native PSSR Execution Helpers (#74, #82, VAE & Session Step) ──────────────


def _run_pssr_postprocess_op(
    lib: Any,
    *,
    op_mode: int,
    xfm_ptr: Any,
    src_a: Any,
    dst: Any,
    src_b: Any = None,
    device_id: int = 0,
    options: Mapping[str, Any] | None = None,
    torch_mod: Any,
) -> None:
    dtype_map = {
        torch_mod.float32: _qf_capi.QF_DTYPE_FP32,
        torch_mod.float16: _qf_capi.QF_DTYPE_FP16,
        torch_mod.bfloat16: _qf_capi.QF_DTYPE_BF16,
    }
    if src_a.dtype not in dtype_map:
        raise ValueError(f"Unsupported PSSR postprocess tensor dtype: {src_a.dtype}")
    a5 = [int(d) for d in src_a.shape] + [0] * (5 - src_a.ndim)
    p = QFEnhanceVsrPostprocessParams(struct_size=_cabi.sizeof(QFEnhanceVsrPostprocessParams))
    p.op_mode = int(op_mode)
    flags = 0
    if src_a.device.type == "cpu":
        flags |= _qf_capi.QF_VSR_POST_FLAG_INPUT_IS_HOST
    if dst.device.type == "cpu":
        flags |= _qf_capi.QF_VSR_POST_FLAG_OUTPUT_IS_HOST
    p.flags = flags
    p.device_id = int(device_id)
    p.xfm_ctx = xfm_ptr
    p.src_a = int(src_a.data_ptr())
    p.src_a_bytes = int(src_a.numel()) * int(src_a.element_size())
    p.dims_a = _DIM5(*a5[:5])
    if src_b is not None:
        b5 = [int(d) for d in src_b.shape] + [0] * (5 - src_b.ndim)
        p.src_b = int(src_b.data_ptr())
        p.src_b_bytes = int(src_b.numel()) * int(src_b.element_size())
        p.dims_b = _DIM5(*b5[:5])
    elif int(op_mode) == _qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE:
        d5 = [int(d) for d in dst.shape] + [0] * (5 - dst.ndim)
        p.src_b = None
        p.src_b_bytes = 0
        p.dims_b = _DIM5(*d5[:5])
    else:
        p.src_b = None
        p.src_b_bytes = 0
        p.dims_b = _DIM5(0, 0, 0, 0, 0)
    p.dst = int(dst.data_ptr())
    p.dst_capacity = int(dst.numel()) * int(dst.element_size())
    p.dtype = dtype_map[src_a.dtype]
    if hasattr(p, "producer_stream"):
        p.producer_stream = _qf_vsr._cuda_stream_ptr(src_a.device, torch_mod)  # noqa: SLF001
    opt_bytes = json.dumps(dict(options), sort_keys=True).encode("utf-8") if options else None
    p.options_json = opt_bytes
    st = int(lib.qf_enhance_vsr_postprocess(_cabi.byref(p)))
    if st != _qf_capi.QF_OK:
        raise RuntimeError(_qf_vsr._format_capi_error(lib, f"qf_enhance_vsr_postprocess (op={op_mode})", st))  # noqa: SLF001


def _stabilize_pssr_latent(
    lib: Any,
    *,
    xfm_ptr: Any,
    lat: Any,
    cond_lat: Any,
    static_stabilize: float,
    pssr_cfg: Mapping[str, Any],
    device_id: int,
    torch_mod: Any,
) -> Any:
    """Run StaticLatentStabilize on denoised latent against encoded LQ cond_lat into non-aliasing dst."""
    if static_stabilize <= 0.0:
        return lat
    stab_lat = torch_mod.zeros_like(lat)
    _run_pssr_postprocess_op(
        lib,
        op_mode=_qf_capi.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE,
        xfm_ptr=xfm_ptr,
        src_a=lat,
        src_b=cond_lat,
        dst=stab_lat,
        device_id=device_id,
        options={
            "strength": float(static_stabilize),
            "thresh_lo": float(pssr_cfg["static_thresh_lo"]),
            "thresh_hi": float(pssr_cfg["static_thresh_hi"]),
            "radius": int(pssr_cfg["static_radius"]),
        },
        torch_mod=torch_mod,
    )
    return stab_lat


def _release_vae_vram_best_effort(lib: Any, vae_ptr: Any) -> int:
    """Unload cached WanCausalVae GPU buffers & weights via ``qf_vae_unload_vram(QF_UINT64_MAX)``."""
    return _qf_vsr._release_vae_vram_best_effort(lib, vae_ptr)  # noqa: SLF001


def _decode_pssr_latent(
    lib: Any,
    *,
    vae_ptr: Any,
    lat: Any,
    f_pad: int,
    tile_out_h: int,
    tile_out_w: int,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    compute_dtype: Any,
    compute_qf_dtype: int,
    step_device: Any,
    torch_mod: Any,
    is_low_vram: bool = False,
    vae_ctx: Any = None,
) -> Any:
    """Decode PSSR 5D latent ``[1, c_lat, t_lat, h_lat, w_lat]`` to ``[1, f_pad, H, W, 3]``."""
    live_vae = _qf_vsr.ensure_vsr_handle(vae_ctx) if vae_ctx is not None else None
    eff_vae_ptr = getattr(live_vae, "vae", vae_ptr) if live_vae is not None else vae_ptr
    if eff_vae_ptr is None:
        raise RuntimeError("PSSR native VAE decode requires a live vae_ctx")
    if is_low_vram:
        alloc_empty = getattr(torch_mod, "empty", torch_mod.zeros)
        out_bthwc = alloc_empty(
            (1, f_pad, int(tile_out_h), int(tile_out_w), 3),
            dtype=compute_dtype,
            device="cpu",
        )
    else:
        out_bthwc = torch_mod.zeros((1, f_pad, int(tile_out_h), int(tile_out_w), 3), dtype=compute_dtype, device=step_device)
    dec_default_fn = getattr(lib, "qf_default_vae_decode_params", None)
    dp = dec_default_fn() if callable(dec_default_fn) else _qf_capi.QFVaeDecodeParams()
    dp.struct_size = _cabi.sizeof(_qf_capi.QFVaeDecodeParams)
    dp.latent_in = int(lat.data_ptr())
    dp.pixels_out = int(out_bthwc.data_ptr())
    dp.pixels_out_capacity = int(out_bthwc.numel()) * int(out_bthwc.element_size())
    dp.dims = _DIM5(1, c_lat, t_lat, h_lat, w_lat)
    dp.latent_dtype = compute_qf_dtype
    dp.out_dtype = compute_qf_dtype
    dp.out_layout = _qf_capi.QF_VAE_LAYOUT_BTHWC
    dp.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    d_flags = _qf_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM
    if lat.device.type == "cpu":
        d_flags |= _qf_capi.QF_VAE_FLAG_LATENT_IS_HOST
    if out_bthwc.device.type == "cpu":
        d_flags |= _qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST
    dp.flags = d_flags
    if hasattr(dp, "producer_stream"):
        dp.producer_stream = _qf_vsr._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001
    vae_tgt, vae_guarded = _qf_vsr._begin_handle_native_call(  # noqa: SLF001
        live_vae,
        missing_msg="PSSR native VAE decode requires a live vae_ctx",
    )
    try:
        st_dec = int(lib.qf_vae_decode(eff_vae_ptr, _cabi.byref(dp)))
        if st_dec != _qf_capi.QF_OK:
            raise RuntimeError(_qf_vsr._format_capi_error(lib, "qf_vae_decode in PSSR", st_dec))  # noqa: SLF001
    finally:
        _qf_vsr._end_handle_native_call(vae_tgt, vae_guarded)  # noqa: SLF001
    return out_bthwc


def _execute_native_pssr_window_tile(
    lib: Any,
    *,
    xfm_ptr: Any,
    vae_ptr: Any,
    tile_rgb: Any,
    tile_out_h: int,
    tile_out_w: int,
    nominal_times: Sequence[int],
    pssr_cfg: Mapping[str, Any],
    attention_backend: str,
    static_stabilize: float,
    detail_restore: float,
    conditioning: Any,
    device_id: int,
    torch_mod: Any,
    tile_index: int = 0,
    mid_vram_mode: bool | None = None,
    xfm_ctx: Any = None,
    vae_ctx: Any = None,
    vram_budget_mb: int = 0,
) -> Any:
    """Execute real native PSSR pipeline for one window tile: Lanczos -> VAE encode -> DiT -> Stabilize -> Decode."""
    for req_fn in ("qf_xfm_session_begin", "qf_xfm_step", "qf_xfm_session_end", "qf_vae_encode", "qf_vae_decode"):
        if not callable(getattr(lib, req_fn, None)):
            raise RuntimeError(f"QuantFunc PC Engine library is missing required symbol {req_fn}")

    lim = _pssr_limits()
    scope = _qf_vsr._current_vsr_session_scope()  # noqa: SLF001
    is_low_vram = bool(scope is not None and scope.low_vram_mode)

    work = tile_rgb.contiguous()
    if work.dtype not in (torch_mod.float32, torch_mod.float16, torch_mod.bfloat16):
        work = work.float()
    step_device = _qf_vsr._resolve_vsr_step_device(
        lib, SimpleNamespace(device_id=int(device_id)), work.device, torch_mod
    )
    eff_dev_id = step_device.index if step_device.type == "cuda" and step_device.index is not None else int(device_id)
    if is_low_vram:
        is_mid_vram = False
    elif mid_vram_mode is not None:
        is_mid_vram = bool(mid_vram_mode)
    else:
        phys_total = _qf_vsr._probe_total_vram_bytes(  # noqa: SLF001
            lib=lib,
            device_id=eff_dev_id,
            torch_mod=torch_mod,
            input_device=work.device,
        )
        is_mid_vram = 0 < phys_total <= lim.mid_vram_unload_bytes
    compute_dtype = _qf_vsr._resolve_vsr_compute_dtype(  # noqa: SLF001
        lib, eff_dev_id, step_device, torch_mod, fallback_dtype=work.dtype
    )
    f_win = int(work.shape[0])
    dtype_map = {
        torch_mod.float32: _qf_capi.QF_DTYPE_FP32,
        torch_mod.float16: _qf_capi.QF_DTYPE_FP16,
        torch_mod.bfloat16: _qf_capi.QF_DTYPE_BF16,
    }
    compute_qf_dtype = dtype_map[compute_dtype]

    c_lat = int(pssr_cfg["latent_channels"])
    in_dim = int(pssr_cfg.get("in_dim", c_lat * 2))
    if in_dim != c_lat * 2:
        raise ValueError(f"PSSR in_dim ({in_dim}) must equal 2 * latent_channels ({c_lat * 2})")
    s_scale = int(pssr_cfg["spatial_scale"])
    t_scale = int(pssr_cfg["temporal_scale"])
    f_pad = ((f_win - 1 + t_scale - 1) // t_scale) * t_scale + 1 if f_win > 1 else 1
    if f_pad > f_win:
        pad_tail = work[-1:].expand(f_pad - f_win, -1, -1, -1)
        work_pad = torch_mod.cat([work, pad_tail], dim=0).contiguous()
    else:
        work_pad = work

    if is_low_vram:
        f_chunk = max(1, int(lim.lanczos_low_vram_f_chunk))
        alloc_empty = getattr(torch_mod, "empty", torch_mod.zeros)
        up_enc = alloc_empty(
            (1, 3, f_pad, int(tile_out_h), int(tile_out_w)),
            dtype=compute_dtype,
            device="cpu",
        )
        for f0 in range(0, f_pad, f_chunk):
            f1 = min(f_pad, f0 + f_chunk)
            src_c = (
                work_pad[f0:f1]
                .to(device=step_device, dtype=torch_mod.float32)
                .permute(3, 0, 1, 2)
                .unsqueeze(0)
                .contiguous()
            )
            up_c = torch_mod.zeros(
                (1, 3, f1 - f0, int(tile_out_h), int(tile_out_w)),
                dtype=torch_mod.float32,
                device=step_device,
            )
            _run_pssr_postprocess_op(
                lib,
                op_mode=_qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE,
                xfm_ptr=xfm_ptr,
                src_a=src_c,
                dst=up_c,
                device_id=eff_dev_id,
                options={"clamp_unit": True},
                torch_mod=torch_mod,
            )
            up_enc[:, :, f0:f1, :, :] = up_c.to(device="cpu", dtype=compute_dtype)
            del src_c, up_c
        _qf_vsr._release_xfm_workspace_best_effort(lib, xfm_ptr)  # noqa: SLF001
        _qf_vsr._cuda_empty_cache_best_effort(torch_mod, step_device)  # noqa: SLF001
    else:
        src_bcthw_f32 = (
            work_pad.to(device=step_device, dtype=torch_mod.float32).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        )
        up_bcthw_f32 = torch_mod.zeros(
            (1, 3, f_pad, int(tile_out_h), int(tile_out_w)), dtype=torch_mod.float32, device=step_device
        )
        _run_pssr_postprocess_op(
            lib,
            op_mode=_qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE,
            xfm_ptr=xfm_ptr,
            src_a=src_bcthw_f32,
            dst=up_bcthw_f32,
            device_id=eff_dev_id,
            options={"clamp_unit": True},
            torch_mod=torch_mod,
        )
        del src_bcthw_f32
        up_enc = up_bcthw_f32.to(dtype=compute_dtype).contiguous()
        del up_bcthw_f32

    t_lat = max(1, (f_pad - 1) // t_scale + 1)
    h_lat = max(1, int(tile_out_h) // s_scale)
    w_lat = max(1, int(tile_out_w) // s_scale)

    cond_lat = torch_mod.zeros((1, c_lat, t_lat, h_lat, w_lat), dtype=compute_dtype, device=step_device)
    enc_default_fn = getattr(lib, "qf_default_vae_encode_params", None)
    ep = enc_default_fn() if callable(enc_default_fn) else _qf_capi.QFVaeEncodeParams()
    ep.struct_size = _cabi.sizeof(_qf_capi.QFVaeEncodeParams)
    ep.pixels_in = int(up_enc.data_ptr())
    ep.latent_out = int(cond_lat.data_ptr())
    ep.latent_out_capacity = int(cond_lat.numel()) * int(cond_lat.element_size())
    ep.dims = _DIM5(1, 3, f_pad, int(tile_out_h), int(tile_out_w))
    ep.pixels_dtype = compute_qf_dtype
    ep.out_dtype = compute_qf_dtype
    ep.in_layout = _qf_capi.QF_VAE_LAYOUT_BCTHW
    ep.color_space = _qf_capi.QF_VAE_COLOR_RGB_01
    ep.flags = _qfe._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
    if up_enc.device.type == "cpu":
        ep.flags |= _qfe._QF_VAE_ENC_FLAG_PIXELS_IS_HOST
    if cond_lat.device.type == "cpu":
        ep.flags |= _qfe._QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
    stream_ptr = _qf_vsr._cuda_stream_ptr(step_device, torch_mod)  # noqa: SLF001
    if hasattr(ep, "producer_stream"):
        ep.producer_stream = stream_ptr
    live_enc_vae = _qf_vsr.ensure_vsr_handle(vae_ctx) if vae_ctx is not None else None
    eff_enc_vae_ptr = getattr(live_enc_vae, "vae", vae_ptr) if live_enc_vae is not None else vae_ptr
    if eff_enc_vae_ptr is None:
        raise RuntimeError("PSSR native VAE encode requires a live vae_ctx")
    enc_vae_tgt, enc_vae_guarded = _qf_vsr._begin_handle_native_call(  # noqa: SLF001
        live_enc_vae,
        missing_msg="PSSR native VAE encode requires a live vae_ctx",
    )
    try:
        st_enc = int(lib.qf_vae_encode(eff_enc_vae_ptr, _cabi.byref(ep)))
        if st_enc != _qf_capi.QF_OK:
            raise RuntimeError(_qf_vsr._format_capi_error(lib, "qf_vae_encode in PSSR", st_enc))  # noqa: SLF001
    finally:
        _qf_vsr._end_handle_native_call(enc_vae_tgt, enc_vae_guarded)  # noqa: SLF001
    del up_enc
    if is_low_vram or is_mid_vram:
        _release_vae_vram_best_effort(lib, eff_enc_vae_ptr)
        _qf_vsr._cuda_empty_cache_best_effort(torch_mod, step_device)  # noqa: SLF001

    flow_shift = float(pssr_cfg["flow_shift"])
    step_div = lim.nominal_time_scale
    flow_sigmas = resolve_pssr_flow_sigmas(nominal_times, flow_shift)
    sess_opts = _qfe.validate_session_options(
        {
            "attention_backend": attention_backend,
            "num_frames": t_lat,
        },
        lib=lib,
    )
    sess_bytes = json.dumps(sess_opts, sort_keys=True).encode("utf-8")

    ctx_tensor = None
    if conditioning:
        try:
            cand = conditioning[0][0]
            if hasattr(cand, "data_ptr") and cand.dtype in dtype_map:
                ctx_t = cand.contiguous()
                if ctx_t.ndim == 2:
                    ctx_t = ctx_t.unsqueeze(0)
                if ctx_t.ndim != 3 or int(ctx_t.shape[0]) != 1:
                    raise ValueError(
                        f"PSSR conditioning tensor must be [L, C] or [1, L, C], got {tuple(ctx_t.shape)}"
                    )
                ctx_tensor = ctx_t.to(device=step_device, dtype=compute_dtype).contiguous()
        except ValueError:
            raise
        except Exception:  # noqa: BLE001
            ctx_tensor = None

    default_bp_fn = getattr(lib, "qf_default_session_begin_params", None)
    bp = default_bp_fn() if callable(default_bp_fn) else _qf_capi.QFSessionBeginParams()
    bp.struct_size = _cabi.sizeof(_qf_capi.QFSessionBeginParams)
    bp.width = int(tile_out_w)
    bp.height = int(tile_out_h)
    bp.num_steps = len(nominal_times)
    if ctx_tensor is not None:
        ctx_dims_tuple = (1, int(ctx_tensor.shape[1]), int(ctx_tensor.shape[2]))
        bp.max_context_dims = _DIM3(*ctx_dims_tuple)
    else:
        ctx_dims_tuple = (0, 0, 0)
        bp.max_context_dims = _DIM3(0, 0, 0)
    bp.cond_dtype = compute_qf_dtype
    if hasattr(bp, "producer_stream"):
        bp.producer_stream = stream_ptr
    bp._opts = sess_bytes
    bp.options_json = sess_bytes

    lat_state = cond_lat.clone()
    vel_buf = torch_mod.zeros_like(lat_state)
    default_sp_fn = getattr(lib, "qf_default_step_params", None)
    want_base_branch = float(detail_restore) > 0.0 and len(nominal_times) > 1
    base_x0 = None

    # Re-resolve xfm handle AFTER qf_vae_encode so a concurrent unload during VAE encode
    # transparently reopens xfm_ctx instead of reusing a stale pre-encode xfm_ptr.
    live_xfm = _qf_vsr.ensure_vsr_handle(xfm_ctx) if xfm_ctx is not None else None
    if live_xfm is not None:
        xfm_ptr = getattr(live_xfm, "xfm", xfm_ptr)
    if xfm_ptr is None:
        raise RuntimeError("PSSR native DiT step requires a live xfm_ctx")
    eff_xfm_ctx = live_xfm if live_xfm is not None else xfm_ctx

    allow_hoist = not (is_low_vram or is_mid_vram)
    reuse_key = (
        id(lib),
        _qf_vsr._ptr_identity(xfm_ptr),  # noqa: SLF001
        int(t_lat),
        int(compute_qf_dtype),
        int(len(nominal_times)),
        ctx_dims_tuple,
        sess_bytes,
    )
    will_reuse_session = (
        scope is not None
        and allow_hoist
        and scope.active_sess_ptr is not None
        and scope.active_key == reuse_key
    )
    if not will_reuse_session:
        dit_handle = eff_xfm_ctx if eff_xfm_ctx is not None else xfm_ptr
        vae_handle = vae_ctx if vae_ctx is not None else vae_ptr
        dit_ws_b = max(
            0,
            int(getattr(dit_handle, "capacity_bytes", 0) or 0),
            int(getattr(dit_handle, "host_weight_bytes", 0) or 0),
        )
        dit_vb_b = max(0, int(getattr(dit_handle, "vram_budget_bytes", 0) or 0))
        min_dit_b = int(lat_state.numel()) * int(lat_state.element_size()) * 2
        _qf_vsr.ensure_stage_cuda_headroom(
            lib,
            peer_ctx=vae_handle,
            peer_kind="vae",
            device=step_device,
            min_bytes=min_dit_b,
            torch_mod=torch_mod,
            dit_ctx=dit_handle,
            dit_ws_bytes=dit_ws_b,
            vram_budget_mb=max(0, int(vram_budget_mb or 0)),
            vram_budget_bytes=dit_vb_b,
            empty_cache_fn=_qf_vsr._cuda_empty_cache_best_effort,  # noqa: SLF001
        )
    sess_ptr_val, owns_session = _qf_vsr._acquire_or_reuse_vsr_session(  # noqa: SLF001
        lib,
        xfm_ptr=xfm_ptr,
        bp=bp,
        reuse_key=reuse_key,
        allow_hoist=allow_hoist,
        xfm_ctx=eff_xfm_ctx,
    )
    step_ok = False
    step_exc: BaseException | None = None
    try:
        for s_idx, nominal_t in enumerate(nominal_times):
            step_in = torch_mod.cat([lat_state, cond_lat], dim=1).contiguous()
            sp = default_sp_fn() if callable(default_sp_fn) else _qf_capi.QFStepParams()
            sp.struct_size = _cabi.sizeof(_qf_capi.QFStepParams)
            sp.latent_in = int(step_in.data_ptr())
            sp.velocity_out = int(vel_buf.data_ptr())
            sp.velocity_out_capacity = int(vel_buf.numel()) * int(vel_buf.element_size())
            sp.dims = _DIM5(1, in_dim, t_lat, h_lat, w_lat)
            sp.dtype = compute_qf_dtype
            sp.sigma = float(nominal_t) / step_div
            sp.step_index = int(s_idx)
            sp.total_steps = len(nominal_times)
            sp.context_dtype = compute_qf_dtype
            if hasattr(sp, "producer_stream"):
                sp.producer_stream = stream_ptr
            if ctx_tensor is not None:
                sp.context = int(ctx_tensor.data_ptr())
                sp.context_dims = _DIM3(1, int(ctx_tensor.shape[1]), int(ctx_tensor.shape[2]))
            st_step = int(lib.qf_xfm_step(sess_ptr_val, _cabi.byref(sp)))
            if st_step != _qf_capi.QF_OK:
                raise _qfe.make_status_runtime_error(
                    _qf_vsr._format_capi_error(lib, f"qf_xfm_step in PSSR step {s_idx}", st_step),  # noqa: SLF001
                    st_step,
                )
            if want_base_branch and s_idx == 0:
                base_x0 = (cond_lat - vel_buf * float(flow_sigmas[0])).contiguous()
            sigma_cur = float(flow_sigmas[s_idx])
            sigma_next = float(flow_sigmas[s_idx + 1]) if (s_idx + 1) < len(flow_sigmas) else 0.0
            dt = sigma_cur - sigma_next
            lat_state = (lat_state - vel_buf * dt).contiguous()
        step_ok = True
    except BaseException as exc:
        step_exc = exc
        if not owns_session and scope is not None:
            _qf_vsr._close_scope_session(scope, suppress_errors=True)  # noqa: SLF001
        raise
    finally:
        if owns_session:
            try:
                if step_ok:
                    st_end = int(lib.qf_xfm_session_end(sess_ptr_val))
                    if st_end != _qf_capi.QF_OK:
                        raise RuntimeError(_qf_vsr._format_capi_error(lib, "qf_xfm_session_end in PSSR", st_end))  # noqa: SLF001
                else:
                    try:
                        lib.qf_xfm_session_end(sess_ptr_val)
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                _qf_vsr._release_standalone_vsr_session_guard(eff_xfm_ctx)  # noqa: SLF001
        if not step_ok:
            try:
                if _qfe.is_oom_exception(step_exc):
                    _qf_vsr._release_handle_vram_best_effort(  # noqa: SLF001
                        lib,
                        xfm_ptr,
                        attr_name="xfm",
                        fn_name="qf_xfm_unload_vram",
                        bytes_requested=int(getattr(_qf_capi, "QF_UINT64_MAX", (1 << 64) - 1)),
                    )
                    _qf_vsr._cuda_empty_cache_best_effort(torch_mod, step_device)  # noqa: SLF001
                else:
                    _qf_vsr._release_xfm_workspace_best_effort(lib, xfm_ptr, bytes_requested=0)  # noqa: SLF001
            except Exception:  # noqa: BLE001
                pass
    del vel_buf

    if is_low_vram or is_mid_vram:
        _qf_vsr._release_xfm_workspace_best_effort(lib, xfm_ptr)  # noqa: SLF001
        _qf_vsr._cuda_empty_cache_best_effort(torch_mod, step_device)  # noqa: SLF001

    lat_to_decode = _stabilize_pssr_latent(
        lib,
        xfm_ptr=xfm_ptr,
        lat=lat_state,
        cond_lat=cond_lat,
        static_stabilize=static_stabilize,
        pssr_cfg=pssr_cfg,
        device_id=eff_dev_id,
        torch_mod=torch_mod,
    )
    out_bthwc = _decode_pssr_latent(
        lib,
        vae_ptr=vae_ptr,
        lat=lat_to_decode,
        f_pad=f_pad,
        tile_out_h=tile_out_h,
        tile_out_w=tile_out_w,
        c_lat=c_lat,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        compute_dtype=compute_dtype,
        compute_qf_dtype=compute_qf_dtype,
        step_device=step_device,
        torch_mod=torch_mod,
        is_low_vram=is_low_vram,
        vae_ctx=vae_ctx,
    )
    draft_fhwc = out_bthwc[0, :f_win]

    if base_x0 is not None:
        base_lat = _stabilize_pssr_latent(
            lib,
            xfm_ptr=xfm_ptr,
            lat=base_x0,
            cond_lat=cond_lat,
            static_stabilize=static_stabilize,
            pssr_cfg=pssr_cfg,
            device_id=eff_dev_id,
            torch_mod=torch_mod,
        )
        base_bthwc = _decode_pssr_latent(
            lib,
            vae_ptr=vae_ptr,
            lat=base_lat,
            f_pad=f_pad,
            tile_out_h=tile_out_h,
            tile_out_w=tile_out_w,
            c_lat=c_lat,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            compute_dtype=compute_dtype,
            compute_qf_dtype=compute_qf_dtype,
            step_device=step_device,
            torch_mod=torch_mod,
            is_low_vram=is_low_vram,
            vae_ctx=vae_ctx,
        )
        if is_low_vram:
            _release_vae_vram_best_effort(lib, vae_ptr)
            _qf_vsr._cuda_empty_cache_best_effort(torch_mod, step_device)  # noqa: SLF001
        base_fhwc = base_bthwc[0, :f_win]
        draft_bcthw_f32 = draft_fhwc.float().unsqueeze(0).permute(0, 4, 1, 2, 3).contiguous()
        base_bcthw_f32 = base_fhwc.float().unsqueeze(0).permute(0, 4, 1, 2, 3).contiguous()
        fused_bcthw_f32 = torch_mod.zeros_like(draft_bcthw_f32)
        _run_pssr_postprocess_op(
            lib,
            op_mode=_qf_capi.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE,
            xfm_ptr=xfm_ptr,
            src_a=base_bcthw_f32,
            src_b=draft_bcthw_f32,
            dst=fused_bcthw_f32,
            device_id=eff_dev_id,
            options={"alpha": 1.0},
            torch_mod=torch_mod,
        )
        alpha_mix = float(detail_restore)
        out_bcthw_f32 = draft_bcthw_f32 * (1.0 - alpha_mix) + fused_bcthw_f32 * alpha_mix
        res = out_bcthw_f32[0].permute(1, 2, 3, 0).contiguous()
        if scope is not None and scope.prefer_gpu_output and getattr(step_device, "type", None) == "cuda":
            return res.to(dtype=torch_mod.float32)
        return res.to(device=tile_rgb.device, dtype=torch_mod.float32)
    if is_low_vram:
        _release_vae_vram_best_effort(lib, vae_ptr)
        _qf_vsr._cuda_empty_cache_best_effort(torch_mod, step_device)  # noqa: SLF001
    if scope is not None and scope.prefer_gpu_output and getattr(step_device, "type", None) == "cuda":
        return draft_fhwc.to(dtype=torch_mod.float32)
    return draft_fhwc.to(device=tile_rgb.device, dtype=torch_mod.float32)


def _solve_temporal_color_affine(
    prev_ov_bcthw: Any,
    cur_ov_bcthw: Any,
    *,
    skip_leading: int,
    torch_mod: Any,
) -> tuple[Any, Any]:
    """Solve clamped per-channel color affine ``(gain, bias)`` via Chan parallel Welford in pure FP32."""
    lim = _pssr_limits()
    channels = int(prev_ov_bcthw.shape[1])
    overlap = int(prev_ov_bcthw.shape[2])
    height = int(prev_ov_bcthw.shape[3])
    width = int(prev_ov_bcthw.shape[4])
    eff_skip = 0 if (overlap <= 1 or skip_leading <= 0) else min(int(skip_leading), overlap - 1)
    n_f = float(max(1, height * width))
    acc_dev = prev_ov_bcthw.device

    # Anchor-centered per-frame Chan parallel Welford merge eliminates 1e3 offset cancellation in <0.15 GiB.
    anchor_a = prev_ov_bcthw[0, :, eff_skip, :, :].float().mean(dim=(1, 2))
    anchor_b = cur_ov_bcthw[0, :, eff_skip, :, :].float().mean(dim=(1, 2))
    mu_a = torch_mod.zeros((channels,), dtype=torch_mod.float32, device=acc_dev)
    m2_a = torch_mod.zeros((channels,), dtype=torch_mod.float32, device=acc_dev)
    mu_b = torch_mod.zeros((channels,), dtype=torch_mod.float32, device=acc_dev)
    m2_b = torch_mod.zeros((channels,), dtype=torch_mod.float32, device=acc_dev)
    n_a = 0.0
    n_b = 0.0

    for t_idx in range(eff_skip, overlap):
        xa = prev_ov_bcthw[0, :, t_idx, :, :].float() - anchor_a.view(channels, 1, 1)
        mu_af = xa.mean(dim=(1, 2))
        dx = xa - mu_af.view(channels, 1, 1)
        m2_af = (dx * dx).mean(dim=(1, 2)) * n_f
        del xa, dx
        if n_a == 0.0:
            mu_a, m2_a, n_a = mu_af, m2_af, n_f
        else:
            n_ab = n_a + n_f
            delta_a = mu_af - mu_a
            mu_a = mu_a + delta_a * (n_f / n_ab)
            m2_a = m2_a + m2_af + delta_a * delta_a * (n_a * n_f / n_ab)
            n_a = n_ab

        xb = cur_ov_bcthw[0, :, t_idx, :, :].float() - anchor_b.view(channels, 1, 1)
        mu_bf = xb.mean(dim=(1, 2))
        dy = xb - mu_bf.view(channels, 1, 1)
        m2_bf = (dy * dy).mean(dim=(1, 2)) * n_f
        del xb, dy
        if n_b == 0.0:
            mu_b, m2_b, n_b = mu_bf, m2_bf, n_f
        else:
            n_bb = n_b + n_f
            delta_b = mu_bf - mu_b
            mu_b = mu_b + delta_b * (n_f / n_bb)
            m2_b = m2_b + m2_bf + delta_b * delta_b * (n_b * n_f / n_bb)
            n_b = n_bb

    var_a = (m2_a / max(1.0, n_a)).clamp(min=0.0)
    var_b = (m2_b / max(1.0, n_b)).clamp(min=0.0)
    std_a = torch_mod.sqrt(var_a)
    std_b = torch_mod.sqrt(var_b)

    eps = lim.affine_std_eps
    max_g = lim.affine_max_gain_dev
    max_b = lim.affine_max_bias_dev
    raw_delta_g = torch_mod.where(
        std_b > eps,
        (std_a - std_b) / std_b.clamp(min=eps),
        torch_mod.zeros_like(std_b),
    )
    delta_g = raw_delta_g.clamp(-max_g, max_g)
    gain = 1.0 + delta_g
    bias_raw = (anchor_a - anchor_b) + (mu_a - mu_b) - delta_g * anchor_b - delta_g * mu_b
    bias = bias_raw.clamp(-max_b, max_b)
    return gain, bias


def _execute_native_pssr_pipeline(
    lib: Any,
    *,
    pssr_pipe: Mapping[str, Any],
    rgb: Any,
    out_h: int,
    out_w: int,
    tile_size: int,
    tile_overlap: int,
    windows: Sequence[Mapping[str, int]],
    nominal_times: Sequence[int],
    color_match: str,
    detail_restore: float,
    static_stabilize: float,
    conditioning: Any,
    primary_device: int | None = None,
    torch_mod: Any,
) -> Any:
    """Execute full native PSSR upscaling across temporal windows & planned spatial tiles."""
    xfm_wrapper = pssr_pipe.get("_xfm_ctx")
    vae_wrapper = pssr_pipe.get("_vae_ctx")
    xfm_ctx = _qf_vsr.ensure_vsr_handle(xfm_wrapper)
    vae_ctx = _qf_vsr.ensure_vsr_handle(vae_wrapper)
    xfm_ptr = getattr(xfm_ctx, "xfm", xfm_ctx)
    vae_ptr = getattr(vae_ctx, "vae", vae_ctx)
    if xfm_ptr is None or vae_ptr is None:
        raise RuntimeError(
            "QuantFunc Engine (>= 0.0.28) with loaded _xfm_ctx and _vae_ctx handles is required "
            "for native PSSR inference."
        )
    assert_pssr_engine_version(lib)
    manifest = pssr_pipe.get("manifest") or load_pssr_manifest()
    pssr_cfg = manifest["pssr_config"]
    align = int(pssr_cfg["align_multiple"])
    lim = _pssr_limits()
    budget_mb = int(pssr_pipe.get("vram_budget_mb") or 0)
    dev_id = int(primary_device if primary_device is not None else (pssr_pipe.get("primary_device") or 0))
    budget_bytes = _qf_vsr._resolve_effective_vram_budget_bytes(  # noqa: SLF001
        budget_mb,
        lib=lib,
        device_id=dev_id,
        torch_mod=torch_mod,
        input_device=rgb.device,
        default_bytes=lim.default_vram_budget_bytes,
    )
    low_vram_mode = _qf_vsr._is_low_vram_budget(budget_bytes)  # noqa: SLF001
    phys_total_bytes = _qf_vsr._probe_total_vram_bytes(  # noqa: SLF001
        lib=lib,
        device_id=dev_id,
        torch_mod=torch_mod,
        input_device=rgb.device,
    )
    explicit_bytes = budget_mb * 1024 * 1024 if budget_mb > 0 else 0
    cap_bytes = (
        min(explicit_bytes, phys_total_bytes)
        if (explicit_bytes > 0 and phys_total_bytes > 0)
        else (explicit_bytes if explicit_bytes > 0 else phys_total_bytes)
    )
    mid_vram_mode = (not low_vram_mode) and (0 < cap_bytes <= lim.mid_vram_unload_bytes)
    bytes_per_px = int(pssr_cfg["bytes_per_out_px"])
    attn = str(pssr_pipe.get("attention_backend") or _AUTO_CHOICE)

    n_frames = int(rgb.shape[0])
    out_rgb = torch_mod.zeros((n_frames, out_h, out_w, lim.rgb_channels), dtype=torch_mod.float32, device=rgb.device)

    prev_end = 0
    init_max_w = min(out_w, int(tile_size)) if int(tile_size) > 0 else 0
    init_max_h = min(out_h, int(tile_size)) if int(tile_size) > 0 else 0
    with _qf_vsr.vsr_session_scope(
        max_tile_w=init_max_w,
        max_tile_h=init_max_h,
        low_vram_mode=low_vram_mode,
    ):
        for win_idx, win in enumerate(windows):
            w_start = int(win["start"])
            w_count = int(win["count"])
            win_rgb = rgb[w_start : w_start + w_count]

            def _run_tile(tile_in: Any, t_out_h: int, t_out_w: int, _rect: dict[str, int]) -> Any:
                return _execute_native_pssr_window_tile(
                    lib,
                    xfm_ptr=xfm_ptr,
                    vae_ptr=vae_ptr,
                    tile_rgb=tile_in,
                    tile_out_h=t_out_h,
                    tile_out_w=t_out_w,
                    nominal_times=nominal_times,
                    pssr_cfg=pssr_cfg,
                    attention_backend=attn,
                    static_stabilize=static_stabilize,
                    detail_restore=detail_restore,
                    conditioning=conditioning,
                    device_id=dev_id,
                    torch_mod=torch_mod,
                    tile_index=int(_rect["tile_index"]),
                    mid_vram_mode=mid_vram_mode,
                    xfm_ctx=xfm_wrapper if xfm_wrapper is not None else xfm_ctx,
                    vae_ctx=vae_wrapper if vae_wrapper is not None else vae_ctx,
                    vram_budget_mb=budget_mb,
                )

            win_pred = _qf_vsr.run_tiled_upscale(
                win_rgb,
                out_h,
                out_w,
                scale_factor=None,
                align_multiple=align,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                vram_budget_bytes=budget_bytes,
                bytes_per_out_px=bytes_per_px,
                tile_fn=_run_tile,
                lib=lib,
                device_id=dev_id,
                torch_mod=torch_mod,
                pipe_bundle=pssr_pipe,
            )

            if win_idx == 0 or prev_end <= w_start:
                out_rgb[w_start : w_start + w_count] = win_pred.to(device=rgb.device, dtype=torch_mod.float32)
            else:
                overlap = min(w_count, prev_end - w_start)
                step_device = _qf_vsr._resolve_vsr_step_device(
                    lib, SimpleNamespace(device_id=int(dev_id)), rgb.device, torch_mod
                )
                eff_dev_id = (
                    step_device.index if step_device.type == "cuda" and step_device.index is not None else int(dev_id)
                )
                ov_bytes = 3 * int(overlap) * int(out_h) * int(out_w) * 12
                if low_vram_mode or ov_bytes > lim.temporal_blend_gpu_max_bytes:
                    blend_target_dev = (
                        torch_mod.device("cpu")
                        if callable(getattr(torch_mod, "device", None))
                        else rgb.device
                    )
                else:
                    blend_target_dev = step_device
                prev_ov_bcthw = (
                    out_rgb[w_start : w_start + overlap]
                    .to(device=blend_target_dev, dtype=torch_mod.float32)
                    .unsqueeze(0)
                    .permute(0, 4, 1, 2, 3)
                    .contiguous()
                )
                cur_ov_bcthw = (
                    win_pred[0:overlap]
                    .to(device=blend_target_dev, dtype=torch_mod.float32)
                    .unsqueeze(0)
                    .permute(0, 4, 1, 2, 3)
                    .contiguous()
                )
                blended_ov_bcthw = torch_mod.zeros_like(prev_ov_bcthw)
                live_post_xfm = _qf_vsr.ensure_vsr_handle(xfm_wrapper) if xfm_wrapper is not None else xfm_ctx
                post_xfm_ptr = getattr(live_post_xfm, "xfm", xfm_ptr)
                _run_pssr_postprocess_op(
                    lib,
                    op_mode=_qf_capi.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE,
                    xfm_ptr=post_xfm_ptr,
                    src_a=prev_ov_bcthw,
                    src_b=cur_ov_bcthw,
                    dst=blended_ov_bcthw,
                    device_id=eff_dev_id,
                    options={
                        "skip_leading": int(win.get("skip_leading", 0)),
                        "color_match": bool(color_match == "temporal_affine"),
                    },
                    torch_mod=torch_mod,
                )
                out_rgb[w_start : w_start + overlap] = (
                    blended_ov_bcthw[0].permute(1, 2, 3, 0).to(device=rgb.device, dtype=torch_mod.float32)
                )
                del blended_ov_bcthw
                if w_count > overlap:
                    tail = win_pred[overlap:w_count].to(device=rgb.device, dtype=torch_mod.float32)
                    if color_match == "temporal_affine":
                        gain, bias = _solve_temporal_color_affine(
                            prev_ov_bcthw,
                            cur_ov_bcthw,
                            skip_leading=int(win.get("skip_leading", 0)),
                            torch_mod=torch_mod,
                        )
                        gain_v = gain.to(device=rgb.device, dtype=torch_mod.float32).view(1, 1, 1, -1)
                        bias_v = bias.to(device=rgb.device, dtype=torch_mod.float32).view(1, 1, 1, -1)
                        tail = tail * gain_v + bias_v
                    out_rgb[w_start + overlap : w_start + w_count] = tail
                del prev_ov_bcthw, cur_ov_bcthw
            prev_end = max(prev_end, w_start + w_count)

    return out_rgb


# ── ComfyUI Nodes ─────────────────────────────────────────────────────────────


class QuantFuncPSSRLoader:
    """Load PSSR Base 30L, optional Draft 10L, Wan 2.1 VAE, and empty context with auth & multi-GPU."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Load QuantFunc PSSR Base and optional Draft checkpoints paired with a video VAE "
        "and empty prompt context for fast or quality video super-resolution."
    )
    RETURN_TYPES = ("PSSR_PIPELINE",)
    RETURN_NAMES = ("pssr_pipe",)
    OUTPUT_TOOLTIPS = ("Loaded PSSR pipeline bundle ready for QuantFuncPSSRUpscale.",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        lim = _pssr_limits()
        base_choices = _list_model_choices(("diffusion_models", "upscale_models"))
        draft_choices = _list_model_choices(
            ("diffusion_models", "upscale_models"),
            prefix_choices=(_NONE_CHOICE,),
        )
        vae_choices = _list_model_choices(("vae", "upscale_models"))
        ctx_choices = _list_model_choices(
            ("text_encoders", "clip", "upscale_models", "diffusion_models"),
            prefix_choices=(_AUTO_CHOICE,),
        )
        return {
            "required": {
                "base_model": (
                    base_choices,
                    {"tooltip": "PSSR Base 30-layer transformer checkpoint (.safetensors)."},
                ),
                "draft_model": (
                    draft_choices,
                    {"default": _NONE_CHOICE, "tooltip": "Optional PSSR Draft 10-layer refiner (.safetensors) for quality mode."},
                ),
                "vae_name": (
                    vae_choices,
                    {"tooltip": "Wan 2.1 16-channel causal video VAE checkpoint (.safetensors)."},
                ),
                "empty_context_file": (
                    ctx_choices,
                    {"default": _AUTO_CHOICE, "tooltip": "Precomputed empty prompt context ('auto' locates empty_prompt_context.safetensors)."},
                ),
                "offload_mode": (
                    list(_VALID_OFFLOAD_MODES),
                    {"default": "auto", "tooltip": "Memory offloading strategy across Base, Draft, and VAE stages."},
                ),
                "attention_backend": (
                    list(_qf_vsr.VALID_ATTENTION_BACKENDS),
                    {"default": "auto", "tooltip": "Attention execution backend for PSSR transformer blocks."},
                ),
                "vram_budget_mb": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": lim.max_vram_budget_mb,
                        "step": lim.vram_step,
                        "tooltip": "Optional VRAM budget cap in MiB (0 = automatic).",
                    },
                ),
                "pinned_memory": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Enable pinned host memory transfers where supported."},
                ),
            },
            "optional": {
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {"tooltip": "Optional multi-GPU configuration from QuantFuncMultiGPUConfig."},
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
        base_model: str,
        draft_model: str = _NONE_CHOICE,
        vae_name: str = "",
        empty_context_file: str = _AUTO_CHOICE,
        offload_mode: str = "auto",
        attention_backend: str = "auto",
        vram_budget_mb: int = 0,
        pinned_memory: bool = False,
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
        manifest = load_pssr_manifest()
        lim = _pssr_limits()
        pssr_cfg = manifest["pssr_config"]

        if offload_mode not in _VALID_OFFLOAD_MODES:
            raise ValueError(f"offload_mode must be one of {_VALID_OFFLOAD_MODES}, got {offload_mode!r}")
        attn = _qf_vsr.normalize_attention_backend(attention_backend)
        vram_budget_mb = _qf_vb.validate_vram_budget_mb(vram_budget_mb, max_mb=lim.max_vram_budget_mb)
        if not isinstance(pinned_memory, bool):
            raise ValueError(f"pinned_memory must be a bool, got {pinned_memory!r}")

        base_path = _resolve_model_file(
            base_model,
            ("diffusion_models", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        assert base_path is not None
        _validate_pssr_base_checkpoint(base_path, base_model)

        draft_path: str | None = None
        if draft_model != _NONE_CHOICE:
            draft_path = _resolve_model_file(
                draft_model,
                ("diffusion_models", "upscale_models"),
                folder_paths_mod=_folder_paths,
            )
            assert draft_path is not None
            _validate_pssr_draft_checkpoint(draft_path, draft_model)

        vae_path = _resolve_model_file(
            vae_name,
            ("vae", "upscale_models"),
            folder_paths_mod=_folder_paths,
        )
        assert vae_path is not None
        sniff_safetensors_header_safe(vae_path)

        empty_ctx_path: str | None = None
        ctx_folders = ("text_encoders", "clip", "upscale_models", "diffusion_models")
        if empty_context_file == _AUTO_CHOICE:
            default_ctx_name = str(pssr_cfg["empty_context_filename"])
            try:
                cand_ctx = _resolve_model_file(default_ctx_name, ctx_folders, folder_paths_mod=_folder_paths)
            except FileNotFoundError:
                cand_ctx = None
            if cand_ctx is not None:
                validate_empty_context_file(cand_ctx, manifest)
                empty_ctx_path = cand_ctx
        elif empty_context_file != _NONE_CHOICE:
            empty_ctx_path = _resolve_model_file(
                empty_context_file,
                ctx_folders,
                folder_paths_mod=_folder_paths,
            )
            assert empty_ctx_path is not None
            validate_empty_context_file(empty_ctx_path, manifest)

        eff_par, eff_sm_probe, eff_count_probe = _qmg.resolve_vsr_loader_parallel_config(
            parallel_config,
            gpu_devices,
            gpu_probe=_gpu_probe,
            sm_probe=_sm_probe,
            device_count_probe=_device_count_probe,
        )
        primary_dev, parallel_payload = _validate_pssr_parallel_config(
            eff_par,
            role="transformer",
            sm_probe=eff_sm_probe,
            device_count_probe=eff_count_probe,
        )
        _, vae_parallel_payload = _validate_pssr_parallel_config(
            eff_par,
            role="vae",
            sm_probe=eff_sm_probe,
            device_count_probe=eff_count_probe,
        )
        vae_dev = int(primary_dev)
        if isinstance(vae_parallel_payload, dict) and vae_parallel_payload.get("devices"):
            vae_dev = int(vae_parallel_payload["devices"][0])

        try:
            resolved_lib = _resolve_pssr_lib(_lib, device_id=int(primary_dev))
        except TypeError:
            resolved_lib = _resolve_pssr_lib(_lib)
        if _runner is None and resolved_lib is None:
            raise RuntimeError(
                "QuantFunc PC Engine (>= 0.0.28) with ABI v17 PSSR exports is required to load PSSR; "
                "run 'python update.py --engine-only' to install or update the engine."
            )
        if resolved_lib is not None:
            assert_pssr_engine_version(resolved_lib)

        qfmp = _qf_vsr.get_qfmp_module()
        api_key = qfmp.LOADER_API_KEY.get()

        # Strict ABI v17 22-key create_config allowlist
        create_config: dict[str, Any] = {
            "model_arch": "pssr",
            "config_path": base_path,
            "attention_backend": attn,
            "offload_mode": offload_mode,
            "pinned_memory": bool(pinned_memory),
            "vram_budget_mb": int(vram_budget_mb),
        }
        if draft_path is not None:
            create_config["pssr_draft_path"] = draft_path
        if empty_ctx_path is not None:
            create_config["pssr_empty_context_path"] = empty_ctx_path
        if parallel_payload is not None:
            create_config["parallel"] = parallel_payload
        create_config = _qfe.validate_create_config(create_config) or {}

        bundle: dict[str, Any] = {
            "family": _FAMILY,
            "base_path": base_path,
            "draft_path": draft_path,
            "vae_path": vae_path,
            "empty_context_path": empty_ctx_path,
            "offload_mode": offload_mode,
            "attention_backend": attn,
            "vram_budget_mb": int(vram_budget_mb),
            "pinned_memory": bool(pinned_memory),
            "primary_device": int(primary_dev),
            "vae_device": int(vae_dev),
            "parallel": parallel_payload,
            "vae_parallel": vae_parallel_payload,
            "create_config": create_config,
            "manifest": manifest,
            "api_key_present": bool(api_key),
            "_api_key_holder": _qf_vsr.SecretTokenHolder(api_key),
            "_lib": resolved_lib,
            "_runner": _runner,
        }
        if _runner is None and resolved_lib is not None:
            try:
                base_sz = int(os.path.getsize(base_path)) if base_path else 0
            except OSError:
                base_sz = 0
            vae_cfg: dict[str, Any] = {
                "vae_arch": str(pssr_cfg["vae_arch"]),
                "offload_mode": offload_mode,
                "vram_budget_mb": int(vram_budget_mb),
                "latents_mean": [float(v) for v in pssr_cfg["vae_latents_mean"]],
                "latents_std": [float(v) for v in pssr_cfg["vae_latents_std"]],
            }
            if vae_parallel_payload is not None:
                vae_cfg["parallel"] = vae_parallel_payload
            vae_cfg = _qf_vsr.validate_vae_create_config(vae_cfg)

            create_cfg_snapshot = dict(bundle.get("create_config") or {})
            api_key_holder = bundle.get("_api_key_holder")

            def _make_pssr_xfm() -> Any:
                explicit_key = (
                    api_key_holder.get()
                    if isinstance(api_key_holder, _qf_vsr.SecretTokenHolder) and api_key_holder.is_present
                    else None
                )
                _qfe._sync_native_auth_config(  # noqa: SLF001
                    resolved_lib,
                    api_key_override=explicit_key,
                    device_id=int(primary_dev),
                )
                auth_cfg = dict(_qfe.validate_create_config(create_cfg_snapshot) or {})
                if explicit_key:
                    auth_cfg["api_key"] = explicit_key
                yield_fn = getattr(_qfe, "surgical_yield_native_vram", None)
                if callable(yield_fn):
                    yield_fn(max(base_sz + (1 << 30), 2 << 30), int(primary_dev), target_patchers=None, keep_patchers=())
                ctx = _qfe.QFEngineHandle.create(
                    resolved_lib,
                    weights_path=base_path,
                    device_id=int(primary_dev),
                    config_json=auth_cfg,
                    capacity_bytes=base_sz,
                )
                ctx.device_id = int(primary_dev)
                ctx.host_weight_bytes = base_sz
                ctx.vram_budget_bytes = max(0, int(vram_budget_mb)) << 20
                return ctx

            def _make_pssr_vae() -> Any:
                explicit_key = (
                    api_key_holder.get()
                    if isinstance(api_key_holder, _qf_vsr.SecretTokenHolder) and api_key_holder.is_present
                    else None
                )
                return _qf_vsr._create_vsr_vae_handle(
                    resolved_lib,
                    vae_path=vae_path,
                    device_id=int(vae_dev),
                    vae_cfg=vae_cfg,
                    api_key_override=explicit_key,
                )

            xfm_real = _make_pssr_xfm()
            try:
                vae_real = _make_pssr_vae()
            except BaseException:
                _qf_vsr._cleanup_xfm_handle_on_error(resolved_lib, xfm_real)
                raise
            bundle["_xfm_ctx"] = _qf_vsr.QFLazyVsrXfmHandle(
                xfm_real,
                factory=_make_pssr_xfm,
                lib=resolved_lib,
                device_id=int(primary_dev),
                host_weight_bytes=base_sz,
                vram_budget_bytes=max(0, int(vram_budget_mb)) << 20,
                arch=_FAMILY,
            )
            bundle["_vae_ctx"] = _qf_vsr.QFLazyVsrVaeHandle(
                vae_real,
                factory=_make_pssr_vae,
                lib=resolved_lib,
                device_id=int(vae_dev),
                vram_budget_bytes=max(0, int(vram_budget_mb)) << 20,
                arch=str(pssr_cfg["vae_arch"]),
            )
        return (bundle,)


class QuantFuncPSSRUpscale:
    """Upscale video clips or RGBA images using PSSR Fast (Base-only) or Quality (Base+Draft)."""

    CATEGORY = "QuantFunc/VSR"
    DESCRIPTION = (
        "Upscale video frames or RGBA images with QuantFunc PSSR using Fast single-pass Base inference "
        "or Quality Base+Draft refinement, temporal affine color stabilization, and lossless audio passthrough."
    )
    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    OUTPUT_TOOLTIPS = (
        "Upscaled video frames or RGBA image preserving alpha when provided.",
        "Input audio passed through losslessly.",
    )
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        pssr_cfg = load_pssr_manifest()["pssr_config"]
        align = int(pssr_cfg["align_multiple"])
        min_w = int(pssr_cfg["min_window_frames"])
        max_w = int(pssr_cfg["max_window_frames"])
        stride_w = int(pssr_cfg["window_stride"])
        max_tile = int(pssr_cfg["max_tile_size"])
        return {
            "required": {
                "pssr_pipe": (
                    "PSSR_PIPELINE",
                    {"tooltip": "Loaded PSSR pipeline bundle from QuantFuncPSSRLoader."},
                ),
                "images": (
                    "IMAGE",
                    {"tooltip": "Input frames [F, H, W, 3] or RGBA images [F, H, W, 4] in [0, 1]."},
                ),
                "mode": (
                    [_MODE_FAST, _MODE_QUALITY],
                    {"default": _MODE_FAST, "tooltip": "fast runs Base 30L only; quality adds three-pass Draft 10L refinement."},
                ),
                "scale": (
                    "FLOAT",
                    {
                        "default": float(pssr_cfg["default_scale"]),
                        "min": min(float(s) for s in pssr_cfg["scale_choices"]),
                        "max": max(float(s) for s in pssr_cfg["scale_choices"]),
                        "step": 0.5,
                        "tooltip": "Spatial scale factor (1.0, 1.5, or 2.0) when target_preset is auto_from_scale.",
                    },
                ),
            },
            "optional": {
                "target_preset": (
                    ["auto_from_scale", "1080p", "2k", "4k"],
                    {"default": "auto_from_scale", "tooltip": "Optional target resolution tier preset."},
                ),
                "target_width": (
                    "INT",
                    {"default": 0, "min": 0, "max": int(pssr_cfg["max_resolution"]), "step": align},
                ),
                "target_height": (
                    "INT",
                    {"default": 0, "min": 0, "max": int(pssr_cfg["max_resolution"]), "step": align},
                ),
                "tile_size": (
                    "INT",
                    {"default": int(pssr_cfg["default_tile_size"]), "min": 0, "max": max_tile, "step": align},
                ),
                "tile_overlap": (
                    "INT",
                    {"default": int(pssr_cfg["default_tile_overlap"]), "min": 0, "max": max_tile // 2, "step": align},
                ),
                "window_frames": (
                    "INT",
                    {"default": int(pssr_cfg["default_window_frames"]), "min": min_w, "max": max_w, "step": stride_w},
                ),
                "window_overlap": (
                    "INT",
                    {"default": int(pssr_cfg["default_window_overlap"]), "min": 0, "max": max_w // 2, "step": stride_w},
                ),
                "color_match": (
                    list(_VALID_COLOR_MATCH_MODES),
                    {"default": _VALID_COLOR_MATCH_MODES[0], "tooltip": "Temporal affine color stabilization or none."},
                ),
                "detail_restore": (
                    "FLOAT",
                    {"default": float(pssr_cfg["default_detail_restore"]), "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "static_stabilize": (
                    "FLOAT",
                    {
                        "default": float(pssr_cfg["default_static_stabilize"]),
                        "min": 0.0,
                        "max": float(pssr_cfg["max_static_stabilize"]),
                        "step": 0.05,
                    },
                ),
                "single_pass_decode": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Decode temporal windows in a single streaming VAE pass."},
                ),
                "conditioning": (
                    "CONDITIONING",
                    {"tooltip": "Optional external UMT5 CONDITIONING replacing empty_prompt_context.safetensors."},
                ),
                "audio": (
                    "AUDIO",
                    {"tooltip": "Optional input audio passed through losslessly."},
                ),
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {"tooltip": "Optional multi-GPU override for tile/window execution."},
                ),
            },
        }

    def upscale(
        self,
        pssr_pipe: Mapping[str, Any],
        images: Any,
        mode: str = _MODE_FAST,
        scale: float = 2.0,
        target_preset: str = "auto_from_scale",
        target_width: int = 0,
        target_height: int = 0,
        tile_size: int = 0,
        tile_overlap: int = 64,
        window_frames: int = 33,
        window_overlap: int = 16,
        color_match: str = "temporal_affine",
        detail_restore: float = 0.0,
        static_stabilize: float = 0.3,
        single_pass_decode: bool = True,
        conditioning: Any = None,
        audio: Any = None,
        parallel_config: Mapping[str, Any] | None = None,
        *,
        _lib: Any = None,
        _runner: Callable[..., Any] | None = None,
        _sm_probe: Callable[[int], int | None] | None = None,
        _device_count_probe: Callable[[], int | None] | None = None,
    ) -> tuple[Any, Any]:
        import torch  # noqa: PLC0415

        if not isinstance(pssr_pipe, Mapping) or pssr_pipe.get("family") != _FAMILY:
            raise ValueError("Invalid pssr_pipe input; expected bundle from QuantFuncPSSRLoader")
        manifest = pssr_pipe.get("manifest") or load_pssr_manifest()
        pssr_cfg = manifest["pssr_config"]

        resolved_mode = _normalize_pssr_mode(mode)
        d_restore = _validate_finite_range(detail_restore, "detail_restore", 0.0, 1.0)
        s_stab = _validate_finite_range(
            static_stabilize,
            "static_stabilize",
            0.0,
            float(pssr_cfg["max_static_stabilize"]),
        )
        if not isinstance(color_match, str) or color_match not in _VALID_COLOR_MATCH_MODES:
            raise ValueError(
                f"Unsupported color_match {color_match!r}; expected one of {_VALID_COLOR_MATCH_MODES}"
            )
        if resolved_mode == "fast" and d_restore > 0.0:
            raise ValueError(
                "PSSR_FAST_NO_DETAIL: detail_restore > 0 is not supported in 'fast (base_only)' mode; "
                "set detail_restore=0.0 or select 'quality (base+draft refine)'."
            )
        if resolved_mode == "quality" and not pssr_pipe.get("draft_path"):
            raise ValueError(
                "PSSR_NO_DRAFT: 'quality (base+draft refine)' mode requires a loaded Draft 10L checkpoint "
                "in QuantFuncPSSRLoader."
            )

        has_empty_ctx = bool(pssr_pipe.get("empty_context_path"))
        has_ext_ctx = bool(conditioning)
        if not has_empty_ctx and not has_ext_ctx:
            raise ValueError(
                f"PSSR_NO_CTX: PSSR requires {pssr_cfg['empty_context_filename']!r} in "
                "ComfyUI/models/text_encoders (or clip/upscale_models), or a connected CONDITIONING input."
            )

        rgb, alpha = _split_rgb_alpha(images, torch)
        n_frames, in_h, in_w, _ = (int(x) for x in rgb.shape)
        out_h, out_w = _resolve_pssr_target_hw(
            in_h,
            in_w,
            scale,
            target_preset,
            target_width,
            target_height,
            manifest,
        )

        if tile_size < 0 or tile_size > int(pssr_cfg["max_tile_size"]):
            raise ValueError(f"tile_size out of range [0, {pssr_cfg['max_tile_size']}]: {tile_size!r}")
        if tile_overlap < 0 or (tile_size > 0 and tile_overlap >= tile_size):
            raise ValueError(f"tile_overlap must satisfy 0 <= tile_overlap < tile_size, got {tile_overlap!r}")

        windows = plan_pssr_temporal_windows(
            n_frames,
            window_frames,
            window_overlap,
            temporal_scale=int(pssr_cfg["temporal_scale"]),
        )
        effective_runner = _runner if _runner is not None else pssr_pipe.get("_runner")
        effective_lib = _lib if _lib is not None else pssr_pipe.get("_lib")
        def _resolve_lib_for_dev(dev: Any) -> Any:
            if dev is not None:
                try:
                    return _resolve_pssr_lib(None, device_id=dev)
                except TypeError:
                    return _resolve_pssr_lib(None)
            return _resolve_pssr_lib(None)

        active_primary_dev, active_parallel = _qf_vsr.reconcile_execution_parallel_config(
            pssr_pipe,
            parallel_config,
            loader_hint="QuantFuncPSSRLoader",
            lib=effective_lib,
            runner=effective_runner,
            lib_resolver=lambda: _resolve_lib_for_dev(pssr_pipe.get("primary_device")),
            forbidden_strategies=tuple(_PSSR_FORBIDDEN_PARALLEL_STRATEGIES),
            forbidden_strategy_message=(
                "PSSR does not support non-'auto' parallel strategy; use 'auto'."
            ),
            sm_probe=_sm_probe,
            device_count_probe=_device_count_probe,
        )

        total_steps = (
            int(pssr_cfg["fast_total_steps"]) if resolved_mode == "fast" else int(pssr_cfg["quality_total_steps"])
        )
        nominal_times = (
            (int(pssr_cfg["base_nominal_time"]),)
            if resolved_mode == "fast"
            else (
                int(pssr_cfg["base_nominal_time"]),
                *(int(t) for t in pssr_cfg["draft_nominal_times"]),
            )
        )

        run_spec = {
            "mode": resolved_mode,
            "total_steps": total_steps,
            "nominal_times": nominal_times,
            "out_h": out_h,
            "out_w": out_w,
            "tile_size": int(tile_size),
            "tile_overlap": int(tile_overlap),
            "windows": windows,
            "color_match": color_match,
            "detail_restore": float(d_restore),
            "static_stabilize": float(s_stab),
            "single_pass_decode": bool(single_pass_decode),
            "has_external_conditioning": has_ext_ctx,
            "parallel": active_parallel,
        }

        if effective_runner is not None:
            out_rgb = effective_runner(
                rgb=rgb,
                pipe=pssr_pipe,
                spec=run_spec,
                conditioning=conditioning,
            )
            if not hasattr(out_rgb, "shape") or tuple(out_rgb.shape) != (n_frames, out_h, out_w, _pssr_limits().rgb_channels):
                raise ValueError(
                    f"PSSR runner returned invalid shape {getattr(out_rgb, 'shape', None)}; "
                    f"expected {(n_frames, out_h, out_w, _pssr_limits().rgb_channels)}"
                )
        else:
            if effective_lib is None:
                effective_lib = _resolve_lib_for_dev(active_primary_dev)
            if effective_lib is None:
                raise RuntimeError(
                    "QuantFunc Engine (>= 0.0.28) with loaded PSSR handles is required for native PSSR inference."
                )
            out_rgb = _execute_native_pssr_pipeline(
                effective_lib,
                pssr_pipe=pssr_pipe,
                rgb=rgb,
                out_h=out_h,
                out_w=out_w,
                tile_size=int(tile_size),
                tile_overlap=int(tile_overlap),
                windows=windows,
                nominal_times=nominal_times,
                color_match=color_match,
                detail_restore=float(d_restore),
                static_stabilize=float(s_stab),
                conditioning=conditioning,
                primary_device=active_primary_dev,
                torch_mod=torch,
            )

        if alpha is not None:
            out_alpha = _qf_vsr.resize_alpha_like(alpha, out_h, out_w, torch_mod=torch).to(dtype=out_rgb.dtype)
            out_images = torch.cat([out_rgb, out_alpha], dim=-1)
        else:
            out_images = out_rgb

        out_audio = _passthrough_audio(audio, expected_frames=n_frames, actual_frames=int(out_images.shape[0]))
        return (out_images, out_audio)


QuantFuncPSSRVideoUpscale = QuantFuncPSSRUpscale

NODE_CLASS_MAPPINGS = {
    "QuantFuncPSSRLoader": QuantFuncPSSRLoader,
    "QuantFuncPSSRUpscale": QuantFuncPSSRUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QuantFuncPSSRLoader": "QuantFunc PSSR Loader",
    "QuantFuncPSSRUpscale": "QuantFunc PSSR Video Upscale",
}
