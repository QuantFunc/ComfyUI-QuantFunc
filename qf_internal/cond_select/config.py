"""L1 condition-selection configuration, mask encoding, content digest, and mask cache."""
from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import logging
import math
import os
import sys
import threading
from typing import Any
import zlib

from . import ycbcra_dct as _qf_ycbcra
from . import spatial_anchor as _qf_anchor

_log = logging.getLogger(__name__)

LOCAL_NATIVE_MB_ALGO_VERSION = 2
NATIVE_MB_ALGO_VERSION = LOCAL_NATIVE_MB_ALGO_VERSION
SMALL_REF_EXEMPT_TOKENS = _qf_anchor.SMALL_REF_EXEMPT_TOKENS
SMALL_REF_EXEMPT_MAX_PIXELS = _qf_anchor.SMALL_REF_EXEMPT_MAX_PIXELS
MULTI_REF_MIN_SURVIVAL_FLOOR = _qf_anchor.MULTI_REF_MIN_SURVIVAL_FLOOR
compute_image_latent_fingerprint = _qf_ycbcra.compute_image_latent_fingerprint
resolve_loader_cond_select_schedule = _qf_anchor.resolve_loader_cond_select_schedule

MAX_COND_KEEP_TOKENS = 262144
MAX_TEXT_KEEP_TOKENS = 65536
MAX_STEP_REF_MASK_TOKENS = 65536
MAX_DENSE_TAIL_STEPS = 1024
MAX_REF_SLOTS = 16

DEFAULT_TAU_M = 5.0
DEFAULT_TAU_R = 1.0
DEFAULT_IMAGE_TAU_R = 1.5
DEFAULT_DROP_RATIO = 0.70
MAX_DROP_RATIO = 0.99
UI_MAX_DROP_RATIO = 0.95
TAU_R_MIN = 0.05
TAU_R_MAX = 20.0
TAU_M_MIN = 0.1
TAU_M_MAX = 50.0
UI_MAX_DENSE_TAIL_STEPS = 32
DEFAULT_PRIORITY_LAMBDA = 1.0
DEFAULT_VLM_IMAGE_TAU_SCALE = 0.25
DEFAULT_MAX_WORKERS = 2

REF_RES_WIDTH = 640
REF_RES_HEIGHT = 480
REF_IMAGE_SHORT_SIDE = 1024

BT601_R_WEIGHT = 0.299
BT601_G_WEIGHT = 0.587
BT601_B_WEIGHT = 0.114

MB_SIZE = 16
DCT_BLOCK_SIZE = 8
IMAGE_DEADZONE = 12.0
VIDEO_INTRA_DEADZONE = 10.0
SKIP_MAD_THRESH = 2.0

COARSE_OFFSETS_HALF = (-6, -4, -2, 0, 2, 4, 6)
HALF_REFINE_OFFSETS = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)
DIAMOND_LARGE = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)
DIAMOND_SMALL = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)

MINIMAX_H3_TEMPORAL_GRID = (4, 17)
LTX25_TEMPORAL_GRID = (8, None)
IMAGE_TEMPORAL_GRID = (1, None)

VALID_PROVIDERS = ("native_mb", "custom_mask")
VALID_MODES = ("threshold", "priority", "hybrid")
VALID_SCHEDULES = ("static", "prefix_sparse_tail_full")

_REF_PIXEL_SLOT_NAMES = ("reference_pixels",) + tuple(
    f"reference_pixels_{i}" for i in range(2, MAX_REF_SLOTS + 1)
)
_CUSTOM_MASK_SLOT_NAMES = ("custom_keep_mask",) + tuple(
    f"custom_keep_mask_{i}" for i in range(2, MAX_REF_SLOTS + 1)
)
_REF_AUDIO_SLOT_NAMES = ("reference_audio",) + tuple(
    f"reference_audio_{i}" for i in range(2, MAX_REF_SLOTS + 1)
)
_CUSTOM_AUDIO_MASK_SLOT_NAMES = ("custom_audio_keep_mask",) + tuple(
    f"custom_audio_keep_mask_{i}" for i in range(2, MAX_REF_SLOTS + 1)
)
_ALLOWED_EXTRA_SLOT_KWARGS = frozenset(
    _REF_PIXEL_SLOT_NAMES[1:]
    + _CUSTOM_MASK_SLOT_NAMES[1:]
    + _REF_AUDIO_SLOT_NAMES[1:]
    + _CUSTOM_AUDIO_MASK_SLOT_NAMES[1:]
)

_COND_SELECT_CACHE_MAX_ENTRIES = 16
_SLICE_BUDGET_BYTES = 32 * 1024 * 1024
_DIGEST_DIRECT_MAX_BYTES = 64 * 1024 * 1024
_HOST_POOL_MAX_WORKERS = 4
_MB_GPU_MIN_FREE_VRAM_BYTES = 256 * 1024 * 1024
_MB_GPU_VRAM_BUDGET_CAP_BYTES = 96 * 1024 * 1024
_MB_GPU_VRAM_HARD_CAP_BYTES = 128 * 1024 * 1024
_MB_GPU_VRAM_FREE_FRAC = 0.25
_MB_GPU_FRAME_WORK_MULTIPLIER = 6
_MB_GPU_DCT_MICROBATCH_BLOCKS = 4096

_PROVENANCE_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_PROVENANCE_MAX_ENTRY_BYTES = 256 * 1024 * 1024
_PROVENANCE_MAX_ENTRIES = 128
_PROVENANCE_MAX_FP_ENTRIES = 16
_PROVENANCE_MAX_FP_TOTAL_BYTES = 64 * 1024 * 1024
_FP_MAX_NUMEL = 4 * 1024 * 1024
_LTX25_VIDEO_FP_DOMAIN = b"ltx25_vid5d_v2"
_LTX25_VIDEO_LATENT_CH = 128
_LTX25_AUDIO_EXTRA_1D_CH = 16
_LTX25_AUDIO_LATENT_CH = 8
_LTX25_AUDIO_LATENT_MEL = 16
_LTX25_AUDIO_DEFAULT_SAMPLE_RATE = 16000
_TERMINAL_SIGMA_EPS = 1e-6
_H3_LOADER_TAIL2_MIN_STEPS = 6
_H3_LOADER_TAIL1_MIN_STEPS = 2
_AUTO_BIND_MIN_DROP_FRAC = 0.10

_ENV_COND_SELECT_DEVICE = "QF_COND_SELECT_DEVICE"
_VALID_DEVICE_MODES = ("auto", "cuda", "cpu")

_DCT_8X8_NP = None
_DCT_8X8_TORCH_CPU = None
_DCT_8X8_LOCK = threading.Lock()
_COND_SELECT_MASK_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
_COND_SELECT_CACHE_LOCK = threading.Lock()
_AUDIO_UNSUPPORTED_ENGINE_WARNED = False
_LTX25_UNSUPPORTED_ENGINE_WARNED = False


def _audio_mod():
    from . import audio as mod  # noqa: PLC0415

    return mod


def _warn_audio_cond_select_unsupported_once() -> None:
    global _AUDIO_UNSUPPORTED_ENGINE_WARNED
    if not _AUDIO_UNSUPPORTED_ENGINE_WARNED:
        _AUDIO_UNSUPPORTED_ENGINE_WARNED = True
        _log.warning(
            "qf_cond_select: QuantFunc PC Engine < 0.0.27 does not support audio reference condition selection; "
            "skipping audio reference selection while keeping visual reference speedup active."
        )


def _warn_ltx25_cond_select_unsupported_once() -> None:
    global _LTX25_UNSUPPORTED_ENGINE_WARNED
    if not _LTX25_UNSUPPORTED_ENGINE_WARNED:
        _LTX25_UNSUPPORTED_ENGINE_WARNED = True
        _log.warning(
            "qf_cond_select: QuantFunc PC Engine < 0.0.30 does not support LTX-2.5 reference condition selection; "
            "keeping full reference tokens."
        )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float = 0.0,
    max_val: float | None = None,
    strict_gt_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} out of float range: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict_gt_min:
        if out <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {out!r}")
    elif out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out!r}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out!r}")
    return 0.0 if out == 0.0 else out


def _resolve_sdk_cond_select():
    """Import QuantFunc Python SDK condition selection modules if installed and verify algorithm parity."""
    try:
        import quantfunc.core.cond_select as sdk_sel  # noqa: PLC0415
        import quantfunc.core.cond_select_providers as sdk_providers  # noqa: PLC0415
    except ImportError:
        return None, None
    sdk_ver = getattr(sdk_sel, "NATIVE_MB_ALGO_VERSION", None)
    if sdk_ver != LOCAL_NATIVE_MB_ALGO_VERSION:
        raise RuntimeError(
            f"qf_cond_select: Python SDK NATIVE_MB_ALGO_VERSION={sdk_ver!r} mismatches "
            f"plugin version {LOCAL_NATIVE_MB_ALGO_VERSION}; update ComfyUI-QuantFunc and Quantfunc-Python-SDK together."
        )
    return sdk_sel, sdk_providers


def _flatten_strict_bits(mask_flat: Any) -> list[bool]:
    if isinstance(mask_flat, (str, bytes, bytearray)):
        raise ValueError(f"keep mask must be a sequence/tensor/array, not {type(mask_flat).__name__}")
    raw = mask_flat
    if hasattr(raw, "detach") and callable(raw.detach):
        raw = raw.detach()
    if hasattr(raw, "cpu") and callable(raw.cpu):
        raw = raw.cpu()
    if hasattr(raw, "reshape") and hasattr(raw, "tolist"):
        vals = raw.reshape(-1).tolist()
    elif hasattr(raw, "tolist"):
        vals = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        vals = []

        def _walk(item: Any) -> None:
            if isinstance(item, (list, tuple)):
                for sub in item:
                    _walk(sub)
            else:
                vals.append(item)

        _walk(raw)
    else:
        vals = list(raw)

    bits: list[bool] = []
    for idx, v in enumerate(vals):
        if isinstance(v, bool):
            bits.append(v)
        elif isinstance(v, int):
            if v not in (0, 1):
                raise ValueError(f"keep mask entry[{idx}] must be bool or 0/1, got {v!r}")
            bits.append(bool(v))
        elif isinstance(v, float):
            if not math.isfinite(v) or v not in (0.0, 1.0):
                raise ValueError(f"keep mask entry[{idx}] must be bool or 0/1, got {v!r}")
            bits.append(bool(v))
        else:
            raise ValueError(f"keep mask entry[{idx}] must be bool or 0/1, got {type(v).__name__} ({v!r})")
    return bits


def encode_keep_mask_b64(mask_flat: Any) -> str:
    """Encode a bool / 0-1 sequence into strict RFC 4648 LSB-first Base64."""
    bits = _flatten_strict_bits(mask_flat)
    n = len(bits)
    if n <= 0 or n > MAX_COND_KEEP_TOKENS:
        raise ValueError(f"keep mask length {n} out of range [1, {MAX_COND_KEEP_TOKENS}]")
    if not any(bits):
        raise ValueError("keep mask must keep at least 1 token (popcount == 0)")

    sdk_sel, _ = _resolve_sdk_cond_select()
    pack_fn = getattr(sdk_sel, "pack_keep_mask_b64", None) if sdk_sel is not None else None
    if callable(pack_fn):
        return pack_fn(bits, max_tokens=MAX_COND_KEEP_TOKENS)

    raw_bytes = (n + 7) // 8
    buf = bytearray(raw_bytes)
    for idx, keep in enumerate(bits):
        if keep:
            buf[idx >> 3] |= 1 << (idx & 7)
    return base64.b64encode(bytes(buf)).decode("ascii")


def decode_keep_mask_b64(b64: str, orig_count: int, max_tokens: int = MAX_COND_KEEP_TOKENS) -> list[bool]:
    """Decode strict RFC 4648 LSB-first Base64 keep mask with O(1) bounds and tail-bit checks."""
    sdk_sel, _ = _resolve_sdk_cond_select()
    unpack_fn = getattr(sdk_sel, "unpack_keep_mask_b64", None) if sdk_sel is not None else None
    if callable(unpack_fn):
        return unpack_fn(b64, orig_count, max_tokens=max_tokens)

    if not _is_strict_int(orig_count) or not _is_strict_int(max_tokens):
        raise ValueError("orig_count and max_tokens must be strict integers")
    if orig_count <= 0 or max_tokens <= 0 or orig_count > max_tokens:
        raise ValueError(f"orig_count={orig_count} out of range [1, {max_tokens}]")
    if not isinstance(b64, str):
        raise ValueError("keep_mask_b64 must be a string")
    raw_bytes = (orig_count + 7) // 8
    exp_b64_len = ((raw_bytes + 2) // 3) * 4
    if len(b64) != exp_b64_len:
        raise ValueError(f"keep_mask_b64 length {len(b64)} != expected {exp_b64_len}")
    try:
        raw = base64.b64decode(b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError(f"invalid RFC 4648 base64 keep mask: {exc}") from exc
    if len(raw) != raw_bytes:
        raise ValueError(f"decoded byte length {len(raw)} != expected {raw_bytes}")
    if base64.b64encode(raw).decode("ascii") != b64:
        raise ValueError("keep_mask_b64 has non-zero RFC 4648 padding bits")
    rem = orig_count & 7
    if rem != 0 and (raw[-1] >> rem) != 0:
        raise ValueError("keep_mask_b64 has non-zero trailing unused bits")
    out = [bool((raw[i >> 3] >> (i & 7)) & 1) for i in range(orig_count)]
    if not any(out):
        raise ValueError("keep_mask_b64 decodes to empty mask (popcount == 0)")
    return out


def rescale_thresholds(
    height: int,
    width: int,
    tau_m0: float = DEFAULT_TAU_M,
    tau_r0: float = DEFAULT_IMAGE_TAU_R,
    residual_short_side: int | None = REF_IMAGE_SHORT_SIDE,
) -> tuple[float, float]:
    """Resolution-adaptive motion and residual thresholds (Eq. 8)."""
    if not _is_strict_int(height) or not _is_strict_int(width) or height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive integers, got ({height!r}, {width!r})")
    tm0 = _validate_finite_float(tau_m0, "tau_m0", min_val=0.0)
    tr0 = _validate_finite_float(tau_r0, "tau_r0", min_val=0.0)
    tau_m = tm0 * math.sqrt((height * width) / float(REF_RES_HEIGHT * REF_RES_WIDTH))
    if residual_short_side is not None:
        if not _is_strict_int(residual_short_side) or residual_short_side <= 0:
            raise ValueError(f"residual_short_side must be a positive int or None, got {residual_short_side!r}")
        tau_r = tr0 * math.sqrt(residual_short_side / float(max(residual_short_side, min(height, width))))
    else:
        tau_r = tr0
    return float(tau_m), float(tau_r)


@dataclass(frozen=True)
class ConditionSelectConfig:
    """Validated condition-token selection configuration."""

    enabled: bool = False
    provider: str = "native_mb"
    mode: str = "threshold"
    tau_m: float = DEFAULT_TAU_M
    tau_r: float = DEFAULT_TAU_R
    image_tau_r: float = DEFAULT_IMAGE_TAU_R
    target_drop_ratio: float | None = None
    priority_lambda: float = DEFAULT_PRIORITY_LAMBDA
    schedule_mode: str = "static"
    dense_tail_steps: int = 0
    select_vlm_vision: bool = False
    vlm_image_tau_scale: float = DEFAULT_VLM_IMAGE_TAU_SCALE
    max_workers: int = DEFAULT_MAX_WORKERS
    audio: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"ConditionSelectConfig.enabled must be bool, got {self.enabled!r}")
        if not isinstance(self.select_vlm_vision, bool):
            raise ValueError(
                f"ConditionSelectConfig.select_vlm_vision must be bool, got {self.select_vlm_vision!r}"
            )
        if not isinstance(self.provider, str) or self.provider not in VALID_PROVIDERS:
            raise ValueError(f"ConditionSelectConfig.provider must be one of {VALID_PROVIDERS}, got {self.provider!r}")
        if not isinstance(self.mode, str) or self.mode not in VALID_MODES:
            raise ValueError(f"ConditionSelectConfig.mode must be one of {VALID_MODES}, got {self.mode!r}")
        if not isinstance(self.schedule_mode, str) or self.schedule_mode not in VALID_SCHEDULES:
            raise ValueError(
                f"ConditionSelectConfig.schedule_mode must be one of {VALID_SCHEDULES}, got {self.schedule_mode!r}"
            )
        object.__setattr__(self, "tau_m", _validate_finite_float(self.tau_m, "tau_m", min_val=0.0))
        object.__setattr__(self, "tau_r", _validate_finite_float(self.tau_r, "tau_r", min_val=0.0))
        object.__setattr__(self, "image_tau_r", _validate_finite_float(self.image_tau_r, "image_tau_r", min_val=0.0))
        object.__setattr__(
            self, "priority_lambda", _validate_finite_float(self.priority_lambda, "priority_lambda", min_val=0.0)
        )
        object.__setattr__(
            self,
            "vlm_image_tau_scale",
            _validate_finite_float(
                self.vlm_image_tau_scale,
                "vlm_image_tau_scale",
                min_val=0.0,
                max_val=1.0,
                strict_gt_min=True,
            ),
        )
        if self.target_drop_ratio is not None:
            object.__setattr__(
                self,
                "target_drop_ratio",
                _validate_finite_float(self.target_drop_ratio, "target_drop_ratio", min_val=0.0, max_val=MAX_DROP_RATIO),
            )
        if not _is_strict_int(self.dense_tail_steps) or not (0 <= self.dense_tail_steps <= MAX_DENSE_TAIL_STEPS):
            raise ValueError(
                f"ConditionSelectConfig.dense_tail_steps must be an int in [0, {MAX_DENSE_TAIL_STEPS}], "
                f"got {self.dense_tail_steps!r}"
            )
        if not _is_strict_int(self.max_workers) or self.max_workers < 1:
            raise ValueError(f"ConditionSelectConfig.max_workers must be >= 1, got {self.max_workers!r}")
        if self.audio is not None:
            audio_cls = _audio_mod().AudioSelectConfig
            if not isinstance(self.audio, audio_cls):
                raise ValueError(
                    f"ConditionSelectConfig.audio must be AudioSelectConfig or None, got {type(self.audio).__name__}"
                )


@dataclass(frozen=True)
class CondSelectAttachment:
    """Immutable per-model condition selection state attached by QuantFuncConditionSelect or Loader refs_speedup."""

    config: ConditionSelectConfig
    reference_pixels: Any = None
    custom_keep_mask: Any = None
    auto_bind: bool = False
    reference_audio: Any = None
    custom_audio_keep_mask: Any = None


def token_tags_to_vision_ranges(tags: Any) -> list[list[int]]:
    """Convert binary/integer token tags into contiguous [start, length] spans where tag == 0."""
    if tags is None:
        return []
    tl = tags.reshape(-1).tolist() if hasattr(tags, "reshape") else list(tags)
    ranges: list[list[int]] = []
    start = None
    for idx, tv in enumerate(tl):
        if int(tv) == 0 and start is None:
            start = idx
        elif int(tv) != 0 and start is not None:
            ranges.append([start, idx - start])
            start = None
    if start is not None:
        ranges.append([start, len(tl) - start])
    return ranges


def frame_groups(num_frames: int, temporal_grid: tuple[int, int | None] | None) -> list[list[int]]:
    """Group pixel frame indices into latent-time slots."""
    if not _is_strict_int(num_frames) or num_frames <= 0:
        raise ValueError(f"num_frames must be positive int, got {num_frames!r}")
    if temporal_grid is None:
        return [list(range(num_frames))]
    stride, clip_len = temporal_grid
    if stride <= 1:
        return [[t] for t in range(num_frames)]
    groups: list[list[int]] = []
    pos = 0
    while pos < num_frames:
        clip_end = min(num_frames, pos + clip_len) if clip_len is not None else num_frames
        groups.append([pos])
        cur = pos + 1
        while cur < clip_end:
            nxt = min(clip_end, cur + stride)
            groups.append(list(range(cur, nxt)))
            cur = nxt
        pos = clip_end
    return groups


def _build_frame_groups(
    num_frames: int,
    t_tok: int,
    temporal_grid: tuple[int, int | None] | None,
) -> list[list[int]]:
    """Map pixel frame indices 0..num_frames-1 into t_tok temporal token groups."""
    if t_tok <= 0 or num_frames <= 0:
        raise ValueError(f"num_frames ({num_frames}) and t_tok ({t_tok}) must be positive")
    if temporal_grid is not None:
        stride, clip_len = temporal_grid
        if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
            raise ValueError(f"temporal_grid stride must be positive int, got {stride!r}")
        if clip_len is not None and (isinstance(clip_len, bool) or not isinstance(clip_len, int) or clip_len <= 0):
            raise ValueError(f"temporal_grid clip_len must be positive int or None, got {clip_len!r}")
        groups = frame_groups(num_frames, temporal_grid)
        if len(groups) == t_tok:
            return groups

    if t_tok == 1:
        return [list(range(num_frames))]
    if num_frames == t_tok:
        return [[t] for t in range(num_frames)]
    if num_frames == 1 + 4 * (t_tok - 1):
        out = [[0]]
        for k in range(t_tok - 1):
            start = 1 + 4 * k
            out.append(list(range(start, start + 4)))
        return out
    if num_frames < t_tok:
        return [[min(num_frames - 1, (i * num_frames) // t_tok)] for i in range(t_tok)]
    out_gen: list[list[int]] = []
    for i in range(t_tok):
        s = (i * num_frames) // t_tok
        e = ((i + 1) * num_frames) // t_tok
        out_gen.append(list(range(s, max(s + 1, e))))
    return out_gen


def _to_numpy_array(data: Any, *, name: str = "input"):
    import numpy as np  # noqa: PLC0415

    raw = data
    if hasattr(raw, "detach") and callable(raw.detach):
        raw = raw.detach()
    if hasattr(raw, "cpu") and callable(raw.cpu):
        raw = raw.cpu()
    if hasattr(raw, "numpy") and callable(raw.numpy):
        dtype_str = str(getattr(raw, "dtype", ""))
        if "bfloat16" in dtype_str and hasattr(raw, "float") and callable(raw.float):
            raw = raw.float()
        arr = raw.numpy()
    else:
        arr = np.asarray(raw)
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(arr.shape)}")
    return arr


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _is_cuda_device(device: Any) -> bool:
    return getattr(device, "type", "") == "cuda"


def _peek_frame_count(pixels: Any) -> int:
    if _is_torch_tensor(pixels):
        if int(pixels.ndim) == 0 or int(pixels.numel()) == 0:
            raise ValueError(f"pixels must be non-empty, got shape {tuple(int(d) for d in pixels.shape)}")
        return int(pixels.shape[0])
    shape = getattr(pixels, "shape", None)
    if shape is not None:
        if len(shape) == 0 or getattr(pixels, "size", 1) == 0:
            raise ValueError(f"pixels must be non-empty, got shape {tuple(int(d) for d in shape)}")
        return int(shape[0])
    return int(_to_numpy_array(pixels, name="pixels").shape[0])


def _strip_alpha_if_rgba(pixels: Any):
    """Drop alpha channel on 4-channel RGBA image/video inputs without copying torch tensors."""
    if pixels is None:
        return None
    if _is_torch_tensor(pixels):
        t = pixels.detach()
        ndim = int(t.ndim)
        if ndim == 0 or int(t.numel()) == 0:
            raise ValueError(f"pixels must be non-empty, got shape {tuple(int(d) for d in t.shape)}")
        shape = tuple(int(d) for d in t.shape)
        if ndim in (3, 4) and shape[-1] == 4:
            return t[..., :3]
        if ndim in (4, 5) and shape[1] == 4 and shape[-1] not in (1, 3, 4):
            return t[:, :3, ...]
        if ndim == 5 and shape[-1] == 4:
            return t[..., :3]
        return pixels

    import numpy as np  # noqa: PLC0415

    arr = _to_numpy_array(pixels, name="pixels")
    if arr.ndim in (3, 4) and int(arr.shape[-1]) == 4:
        return np.ascontiguousarray(arr[..., :3])
    if arr.ndim == 4 and int(arr.shape[1]) == 4 and int(arr.shape[-1]) not in (1, 3, 4):
        return np.ascontiguousarray(arr[:, :3, ...])
    if arr.ndim == 5 and int(arr.shape[1]) == 4 and int(arr.shape[-1]) not in (1, 3, 4):
        return np.ascontiguousarray(arr[:, :3, ...])
    if arr.ndim == 5 and int(arr.shape[-1]) == 4:
        return np.ascontiguousarray(arr[..., :3])
    return pixels


def _iter_bounded_slices(obj: Any, max_bytes: int, *, itemsize: int, total_elems: int):
    """Yield sub-views of a tensor or ndarray in exact C-order, each <= max_bytes."""
    total_bytes = int(total_elems) * int(itemsize)
    ndim = int(obj.ndim)
    if total_bytes <= max_bytes or ndim == 0:
        yield obj
        return
    dim0 = int(obj.shape[0])
    sub_elems = int(total_elems) // max(1, dim0)
    sub_bytes = sub_elems * int(itemsize)
    if sub_bytes <= max_bytes:
        step = max(1, max_bytes // max(1, sub_bytes))
        for start in range(0, dim0, step):
            yield obj[start : start + step]
    elif ndim == 1:
        step = max(1, max_bytes // max(1, int(itemsize)))
        for start in range(0, dim0, step):
            yield obj[start : start + step]
    else:
        for idx in range(dim0):
            yield from _iter_bounded_slices(obj[idx], max_bytes, itemsize=itemsize, total_elems=sub_elems)


def _iter_bounded_tensor_slices(t: Any, max_bytes: int):
    """Yield sub-tensor views of ``t`` in exact C-order, each <= max_bytes."""
    yield from _iter_bounded_slices(t, max_bytes, itemsize=int(t.element_size()), total_elems=int(t.numel()))


def _iter_bounded_ndarray_slices(arr: Any, max_bytes: int):
    """Yield sub-array views of ``arr`` in exact C-order, each <= max_bytes."""
    yield from _iter_bounded_slices(arr, max_bytes, itemsize=int(arr.itemsize), total_elems=int(arr.size))


def _combine_chunk_crc32(chunk_results: list[tuple[int, int]]) -> bytes:
    combiner = hashlib.blake2b(digest_size=32)
    combiner.update(b"qf_mb_chunked_crc32_v1:")
    for chunk_len, crc_val in chunk_results:
        combiner.update(int(chunk_len).to_bytes(8, "little"))
        combiner.update(int(crc_val).to_bytes(4, "little"))
    return combiner.digest()


def _digest_torch_tensor(t: Any, *, force_device_copy: bool = False) -> bytes:
    """Compute full-byte deterministic content digest in bounded <= 32 MiB contiguous uint8 slices."""
    import torch  # noqa: PLC0415

    raw = t.detach()
    if int(raw.ndim) == 0 or int(raw.numel()) == 0:
        raise ValueError(f"pixels must be non-empty, got shape {tuple(int(d) for d in raw.shape)}")
    itemsize = int(raw.element_size())
    total_bytes = int(raw.numel()) * itemsize
    slices = list(_iter_bounded_tensor_slices(raw, _SLICE_BUDGET_BYTES))
    is_cuda_src = bool(raw.is_cuda)
    use_device_copy = bool(force_device_copy) or is_cuda_src
    cuda_tmp_allocated = False

    try:
        if total_bytes <= _DIGEST_DIRECT_MAX_BYTES:
            hasher = hashlib.blake2b(digest_size=32)
            hasher.update(b"qf_mb_blake2b_v1:")
            for sl in slices:
                if use_device_copy:
                    if not sl.is_contiguous():
                        cuda_tmp_allocated = True
                    c_sl = sl.contiguous()
                    u8_cpu = c_sl.reshape(-1).view(torch.uint8).to(device="cpu", non_blocking=False)
                    del c_sl
                else:
                    u8_cpu = sl.contiguous().reshape(-1).view(torch.uint8)
                arr = u8_cpu.numpy()
                hasher.update(memoryview(arr))
                del arr, u8_cpu
            return hasher.digest()

        if use_device_copy:
            chunk_results: list[tuple[int, int]] = []
            for sl in slices:
                if not sl.is_contiguous():
                    cuda_tmp_allocated = True
                c_sl = sl.contiguous()
                u8_cpu = c_sl.reshape(-1).view(torch.uint8).to(device="cpu", non_blocking=False)
                del c_sl
                arr = u8_cpu.numpy()
                chunk_results.append((len(arr), zlib.crc32(memoryview(arr)) & 0xFFFFFFFF))
                del arr, u8_cpu
            return _combine_chunk_crc32(chunk_results)

        def _hash_cpu_slice(sl_item):
            u8 = sl_item.contiguous().reshape(-1).view(torch.uint8)
            arr = u8.numpy()
            return len(arr), zlib.crc32(memoryview(arr)) & 0xFFFFFFFF

        n_workers = min(_HOST_POOL_MAX_WORKERS, os.cpu_count() or 1, len(slices))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                chunk_results = list(pool.map(_hash_cpu_slice, slices))
        else:
            chunk_results = [_hash_cpu_slice(sl) for sl in slices]
        return _combine_chunk_crc32(chunk_results)
    finally:
        if cuda_tmp_allocated and (is_cuda_src or force_device_copy):
            if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()


def _digest_ndarray(arr: Any) -> bytes:
    """Compute full-byte deterministic content digest for a NumPy array matching torch digest exactly."""
    import numpy as np  # noqa: PLC0415

    if int(arr.ndim) == 0 or int(arr.size) == 0:
        raise ValueError(f"pixels must be non-empty, got shape {tuple(arr.shape)}")
    total_bytes = int(arr.size) * int(arr.itemsize)
    slices = list(_iter_bounded_ndarray_slices(arr, _SLICE_BUDGET_BYTES))

    if total_bytes <= _DIGEST_DIRECT_MAX_BYTES:
        hasher = hashlib.blake2b(digest_size=32)
        hasher.update(b"qf_mb_blake2b_v1:")
        for sl in slices:
            u8 = np.ascontiguousarray(sl).view(np.uint8).ravel()
            hasher.update(memoryview(u8))
            del u8
        return hasher.digest()

    def _hash_np_slice(sl_item):
        u8 = np.ascontiguousarray(sl_item).view(np.uint8).ravel()
        return len(u8), zlib.crc32(memoryview(u8)) & 0xFFFFFFFF

    n_workers = min(_HOST_POOL_MAX_WORKERS, os.cpu_count() or 1, len(slices))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            chunk_results = list(pool.map(_hash_np_slice, slices))
    else:
        chunk_results = [_hash_np_slice(sl) for sl in slices]
    return _combine_chunk_crc32(chunk_results)


def _compute_pixels_content_digest(pixels: Any) -> bytes:
    if _qf_ycbcra.is_ycbcr420_provenance(pixels):
        h = hashlib.blake2b(digest_size=32)
        h.update(b"qf_mb_ycbcr420_v2:")
        h.update(_digest_torch_tensor(pixels[1]) if _is_torch_tensor(pixels[1]) else _digest_ndarray(_to_numpy_array(pixels[1], name="luma")))
        h.update(_digest_torch_tensor(pixels[2]) if _is_torch_tensor(pixels[2]) else _digest_ndarray(_to_numpy_array(pixels[2], name="cbcr")))
        return h.digest()
    if _is_torch_tensor(pixels):
        return _digest_torch_tensor(pixels)
    return _digest_ndarray(_to_numpy_array(pixels, name="pixels"))


def _canonical_dtype_str(pixels: Any) -> str:
    if _qf_ycbcra.is_ycbcr420_provenance(pixels):
        return "ycbcr420_uint8"
    raw = str(getattr(pixels, "dtype", ""))
    return raw[6:] if raw.startswith("torch.") else raw


def _build_cond_select_cache_key(
    *,
    algo_version: int,
    pixels: Any,
    orig_grid: tuple[int, int, int],
    temporal_grid: tuple[int, int | None] | None,
    config: ConditionSelectConfig,
) -> tuple[Any, ...]:
    if _qf_ycbcra.is_ycbcr420_provenance(pixels):
        shape = (tuple(int(d) for d in pixels[1].shape), tuple(int(d) for d in pixels[2].shape))
    else:
        shape = tuple(int(d) for d in pixels.shape)
    dtype_str = _canonical_dtype_str(pixels)
    canonical_cfg = (
        config.mode,
        float(config.tau_m),
        float(config.tau_r),
        float(config.image_tau_r),
        None if config.target_drop_ratio is None else float(config.target_drop_ratio),
        float(config.priority_lambda),
        bool(config.select_vlm_vision),
        float(config.vlm_image_tau_scale),
    )
    digest = _compute_pixels_content_digest(pixels)
    return (int(algo_version), shape, dtype_str, orig_grid, temporal_grid, canonical_cfg, digest)


def _cond_select_cache_get(cache_key: tuple[Any, ...]):
    with _COND_SELECT_CACHE_LOCK:
        entry = _COND_SELECT_MASK_CACHE.get(cache_key)
        if entry is None:
            return None
        _COND_SELECT_MASK_CACHE.move_to_end(cache_key)
        keep_cached, vlm_cached = entry
    return keep_cached.clone(), (None if vlm_cached is None else vlm_cached.clone())


def _cond_select_cache_put(cache_key: tuple[Any, ...], keep_mask: Any, vlm_keep_mask: Any) -> None:
    keep_store = keep_mask.detach().to(device="cpu").clone()
    vlm_store = None if vlm_keep_mask is None else vlm_keep_mask.detach().to(device="cpu").clone()
    with _COND_SELECT_CACHE_LOCK:
        _COND_SELECT_MASK_CACHE[cache_key] = (keep_store, vlm_store)
        _COND_SELECT_MASK_CACHE.move_to_end(cache_key)
        while len(_COND_SELECT_MASK_CACHE) > _COND_SELECT_CACHE_MAX_ENTRIES:
            _COND_SELECT_MASK_CACHE.popitem(last=False)


def _clear_cond_select_cache(_ctx: Any = None) -> int:
    with _COND_SELECT_CACHE_LOCK:
        n = len(_COND_SELECT_MASK_CACHE)
        _COND_SELECT_MASK_CACHE.clear()
    return n


clear_cond_select_cache = _clear_cond_select_cache
