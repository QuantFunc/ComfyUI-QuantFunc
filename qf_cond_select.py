"""Clean-room reference condition selection core and ComfyUI QuantFuncConditionSelect node.

Module top-level is pure Python stdlib; numpy / torch / optional SDK modules are
imported lazily inside functions. Zero external media encoder processes and zero
latent fallback: only real pixel frames or explicit masks are accepted.
"""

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
import weakref
import zlib

_log = logging.getLogger(__name__)

LOCAL_NATIVE_MB_ALGO_VERSION = 1
NATIVE_MB_ALGO_VERSION = LOCAL_NATIVE_MB_ALGO_VERSION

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

_PROVENANCE_MAX_TOTAL_BYTES = 256 * 1024 * 1024
_PROVENANCE_MAX_ENTRY_BYTES = 256 * 1024 * 1024
_PROVENANCE_MAX_ENTRIES = 128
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


def _audio_mod():
    if __package__:
        from . import qf_cond_select_audio as mod  # noqa: PLC0415

        return mod
    import qf_cond_select_audio as mod  # noqa: PLC0415

    return mod


def _warn_audio_cond_select_unsupported_once() -> None:
    global _AUDIO_UNSUPPORTED_ENGINE_WARNED
    if not _AUDIO_UNSUPPORTED_ENGINE_WARNED:
        _AUDIO_UNSUPPORTED_ENGINE_WARNED = True
        _log.warning(
            "qf_cond_select: QuantFunc PC Engine < 0.0.27 does not support audio reference condition selection; "
            "skipping audio reference selection while keeping visual reference speedup active."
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
    tl = tags.view(-1).tolist() if hasattr(tags, "view") else list(tags)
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
    if _is_torch_tensor(pixels):
        return _digest_torch_tensor(pixels)
    return _digest_ndarray(_to_numpy_array(pixels, name="pixels"))


def _canonical_dtype_str(pixels: Any) -> str:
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


def _clear_cond_select_cache() -> None:
    with _COND_SELECT_CACHE_LOCK:
        _COND_SELECT_MASK_CACHE.clear()


def _dct8_matrix():
    import numpy as np  # noqa: PLC0415

    global _DCT_8X8_NP
    if _DCT_8X8_NP is None:
        with _DCT_8X8_LOCK:
            if _DCT_8X8_NP is None:
                n = DCT_BLOCK_SIZE
                c = np.zeros((n, n), dtype=np.float32)
                for u in range(n):
                    alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
                    for x in range(n):
                        c[u, x] = alpha * math.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * n))
                _DCT_8X8_NP = c
    return _DCT_8X8_NP


def _dct8_matrix_torch_cpu():
    import torch  # noqa: PLC0415

    global _DCT_8X8_TORCH_CPU
    if _DCT_8X8_TORCH_CPU is None:
        mat_np = _dct8_matrix()
        with _DCT_8X8_LOCK:
            if _DCT_8X8_TORCH_CPU is None:
                _DCT_8X8_TORCH_CPU = torch.from_numpy(mat_np.copy())
    return _DCT_8X8_TORCH_CPU


def _normalize_torch_pixel_layout(pixels: Any, *, is_video: bool):
    """Normalize a torch.Tensor into a zero-copy [T, H, W, C] view (C in {1, 3})."""
    import torch  # noqa: PLC0415

    t = _strip_alpha_if_rgba(pixels)
    if not _is_torch_tensor(t):
        raise TypeError("Expected torch.Tensor")
    t = t.detach()
    if int(t.ndim) == 0 or int(t.numel()) == 0:
        raise ValueError(f"pixels must be non-empty, got shape {tuple(int(d) for d in t.shape)}")
    if t.dtype == torch.bool:
        raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")
    if t.dtype != torch.uint8 and not t.dtype.is_floating_point and t.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"Unsupported reference_pixels dtype {t.dtype}")

    shape = tuple(int(d) for d in t.shape)
    ndim = int(t.ndim)
    if not is_video:
        if ndim == 2:
            frames = t.unsqueeze(0).unsqueeze(-1)
        elif ndim == 3:
            if shape[0] in (1, 3) and shape[-1] not in (1, 3):
                frames = t.permute(1, 2, 0).unsqueeze(0)
            elif shape[-1] in (1, 3):
                frames = t.unsqueeze(0)
            elif shape[0] in (1, 3):
                frames = t.permute(1, 2, 0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 3D image shape {shape}")
        elif ndim == 4:
            if shape[0] != 1:
                raise ValueError(f"Single image expects batch=1, got shape {shape}")
            inner = t[0]
            ish = tuple(int(d) for d in inner.shape)
            if ish[0] in (1, 3) and ish[-1] not in (1, 3):
                frames = inner.permute(1, 2, 0).unsqueeze(0)
            elif ish[-1] in (1, 3):
                frames = inner.unsqueeze(0)
            elif ish[0] in (1, 3):
                frames = inner.permute(1, 2, 0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 4D image shape {shape}")
        elif ndim == 5:
            if shape[0] != 1:
                raise ValueError(f"Single 5D image expects batch=1, got shape {shape}")
            if shape[1] in (1, 3) and shape[2] == 1:
                frames = t[0].permute(1, 2, 3, 0)
            elif shape[1] == 1 and shape[-1] in (1, 3):
                frames = t[0]
            else:
                raise ValueError(f"Unsupported 5D image shape {shape}")
        else:
            raise ValueError(f"Image pixels must be 2D..5D, got {ndim}D")
    else:
        if ndim == 3:
            frames = t.unsqueeze(-1)
        elif ndim == 4:
            if shape[-1] in (1, 3):
                frames = t
            elif shape[1] in (1, 3):
                frames = t.permute(0, 2, 3, 1)
            elif shape[0] in (1, 3):
                frames = t.permute(1, 2, 3, 0)
            else:
                raise ValueError(f"Unsupported 4D video shape {shape}")
        elif ndim == 5:
            if shape[0] != 1:
                raise ValueError(f"Single 5D video expects batch=1, got shape {shape}")
            inner = t[0]
            ish = tuple(int(d) for d in inner.shape)
            if ish[-1] in (1, 3):
                frames = inner
            elif ish[0] in (1, 3) and ish[1] not in (1, 3):
                frames = inner.permute(1, 2, 3, 0)
            elif ish[1] in (1, 3) and ish[0] not in (1, 3):
                frames = inner.permute(0, 2, 3, 1)
            elif ish[0] in (1, 3):
                frames = inner.permute(1, 2, 3, 0)
            else:
                raise ValueError(f"Unsupported 5D video shape {shape}")
        else:
            raise ValueError(f"Video pixels must be 3D..5D, got {ndim}D")

    orig_h = int(frames.shape[1])
    orig_w = int(frames.shape[2])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"reference_pixels spatial dimensions must be positive, got {(orig_h, orig_w)}")
    return frames, orig_h, orig_w


def _prescan_torch_scale_mode(frames: Any) -> str:
    """Streaming global min/max/isfinite scan in <= 32 MiB chunks to lock [0,1] vs [0,255] scale."""
    import torch  # noqa: PLC0415

    if frames.dtype == torch.uint8:
        return "uint8"
    if not frames.dtype.is_floating_point:
        return "int_clip"

    need_f32_cast = (frames.dtype == torch.float64)
    elem_bytes = 4 if need_f32_cast else int(frames.element_size())
    slices = list(
        _iter_bounded_slices(frames, _SLICE_BUDGET_BYTES, itemsize=elem_bytes, total_elems=int(frames.numel()))
    )

    def _scan_slice(chunk: Any) -> tuple[float, float]:
        with torch.inference_mode():
            c_t = chunk.to(dtype=torch.float32) if need_f32_cast else chunk
            c_min = float(c_t.min().item())
            c_max = float(c_t.max().item())
            del c_t
            if not (math.isfinite(c_min) and math.isfinite(c_max)):
                raise ValueError("reference_pixels contain NaN or Inf values")
            return c_min, c_max

    if not frames.is_cuda and len(slices) > 1:
        n_workers = min(_HOST_POOL_MAX_WORKERS, os.cpu_count() or 1, len(slices))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                pairs = list(pool.map(_scan_slice, slices))
        else:
            pairs = [_scan_slice(ch) for ch in slices]
    else:
        pairs = [_scan_slice(ch) for ch in slices]

    min_v = min(p[0] for p in pairs)
    max_v = max(p[1] for p in pairs)

    if min_v < -1e-4:
        return "neg1_pos1"
    if max_v <= 1.0 + 1e-4:
        return "zero_one"
    return "zero_255"


def _frames_slice_to_luma_torch(chunk: Any, scale_mode: str, device: Any):
    """Convert a bounded [B, H, W, C] frame slice into float32 BT.601 luma [B, H, W] on device."""
    import torch  # noqa: PLC0415

    f32 = chunk.to(device=device, dtype=torch.float32)
    if scale_mode != "uint8":
        if f32.data_ptr() == chunk.data_ptr():
            f32 = f32.clone()
        if scale_mode == "neg1_pos1":
            f32.add_(1.0).mul_(0.5).clamp_(0.0, 1.0).mul_(255.0)
        elif scale_mode == "zero_one":
            f32.clamp_(0.0, 1.0).mul_(255.0)
        elif scale_mode in ("zero_255", "int_clip"):
            f32.clamp_(0.0, 255.0)

    if int(f32.shape[-1]) == 3:
        luma = f32[..., 0] * BT601_R_WEIGHT
        luma.add_(f32[..., 1] * BT601_G_WEIGHT)
        luma.add_(f32[..., 2] * BT601_B_WEIGHT)
    else:
        luma = f32[..., 0].clone() if f32.data_ptr() == chunk.data_ptr() else f32[..., 0]
    del f32
    return luma


def _extract_luma_frames_from_torch_cpu(frames: Any, scale_mode: str):
    """Convert a torch [T, H, W, C] tensor into contiguous float32 NumPy luma [T, H, W] in <= 32 MiB slices."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    t_len, h, w, c = (int(d) for d in frames.shape)
    luma_out = np.empty((t_len, h, w), dtype=np.float32)
    frame_f32_bytes = max(1, h * w * c * 4)
    step_t = max(1, _SLICE_BUDGET_BYTES // frame_f32_bytes)
    cpu_dev = torch.device("cpu")

    with torch.inference_mode():
        for t0 in range(0, t_len, step_t):
            t1 = min(t_len, t0 + step_t)
            luma_chunk = _frames_slice_to_luma_torch(frames[t0:t1], scale_mode, cpu_dev)
            luma_out[t0:t1] = luma_chunk.contiguous().numpy()
            del luma_chunk
    return luma_out


def _extract_luma_frames(pixels: Any, *, is_video: bool):
    """Normalize image/video pixels into float32 BT.601 luma [T, H, W] in [0.0, 255.0]."""
    import numpy as np  # noqa: PLC0415

    arr = _to_numpy_array(_strip_alpha_if_rgba(pixels), name="pixels")
    if arr.dtype == np.bool_:
        raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")

    if not is_video:
        if arr.ndim == 2:
            frames = arr[None, :, :, None]
        elif arr.ndim == 3:
            if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
                frames = np.transpose(arr, (1, 2, 0))[None, :, :, :]
            elif arr.shape[-1] in (1, 3):
                frames = arr[None, :, :, :]
            elif arr.shape[0] in (1, 3):
                frames = np.transpose(arr, (1, 2, 0))[None, :, :, :]
            else:
                raise ValueError(f"Unsupported 3D image shape {tuple(arr.shape)}")
        elif arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError(f"Single image expects batch=1, got shape {tuple(arr.shape)}")
            inner = arr[0]
            if inner.shape[0] in (1, 3) and inner.shape[-1] not in (1, 3):
                frames = np.transpose(inner, (1, 2, 0))[None, :, :, :]
            elif inner.shape[-1] in (1, 3):
                frames = inner[None, :, :, :]
            elif inner.shape[0] in (1, 3):
                frames = np.transpose(inner, (1, 2, 0))[None, :, :, :]
            else:
                raise ValueError(f"Unsupported 4D image shape {tuple(arr.shape)}")
        elif arr.ndim == 5:
            if arr.shape[0] != 1:
                raise ValueError(f"Single 5D image expects batch=1, got shape {tuple(arr.shape)}")
            if arr.shape[1] in (1, 3) and arr.shape[2] == 1:
                frames = np.transpose(arr[0], (1, 2, 3, 0))
            elif arr.shape[1] == 1 and arr.shape[-1] in (1, 3):
                frames = arr[0]
            else:
                raise ValueError(f"Unsupported 5D image shape {tuple(arr.shape)}")
        else:
            raise ValueError(f"Image pixels must be 2D..5D, got {arr.ndim}D")
    else:
        if arr.ndim == 3:
            frames = arr[:, :, :, None]
        elif arr.ndim == 4:
            if arr.shape[-1] in (1, 3):
                frames = arr
            elif arr.shape[1] in (1, 3):
                frames = np.transpose(arr, (0, 2, 3, 1))
            elif arr.shape[0] in (1, 3):
                frames = np.transpose(arr, (1, 2, 3, 0))
            else:
                raise ValueError(f"Unsupported 4D video shape {tuple(arr.shape)}")
        elif arr.ndim == 5:
            if arr.shape[0] != 1:
                raise ValueError(f"Single 5D video expects batch=1, got shape {tuple(arr.shape)}")
            inner = arr[0]
            if inner.shape[-1] in (1, 3):
                frames = inner
            elif inner.shape[0] in (1, 3) and inner.shape[1] not in (1, 3):
                frames = np.transpose(inner, (1, 2, 3, 0))
            elif inner.shape[1] in (1, 3) and inner.shape[0] not in (1, 3):
                frames = np.transpose(inner, (0, 2, 3, 1))
            elif inner.shape[0] in (1, 3):
                frames = np.transpose(inner, (1, 2, 3, 0))
            else:
                raise ValueError(f"Unsupported 5D video shape {tuple(arr.shape)}")
        else:
            raise ValueError(f"Video pixels must be 3D..5D, got {arr.ndim}D")

    if frames.dtype == np.uint8:
        f32 = frames.astype(np.float32, copy=False)
    elif np.issubdtype(frames.dtype, np.floating):
        f32 = frames.astype(np.float32, copy=False)
        if not bool(np.isfinite(f32).all()):
            raise ValueError("reference_pixels contain NaN or Inf values")
        min_v = float(f32.min())
        max_v = float(f32.max())
        if min_v < -1e-4:
            f32 = np.clip((f32 + 1.0) * 0.5, 0.0, 1.0) * 255.0
        elif max_v <= 1.0 + 1e-4:
            f32 = np.clip(f32, 0.0, 1.0) * 255.0
        else:
            f32 = np.clip(f32, 0.0, 255.0)
    elif np.issubdtype(frames.dtype, np.integer):
        f32 = np.clip(frames.astype(np.float32), 0.0, 255.0)
    else:
        raise ValueError(f"Unsupported reference_pixels dtype {frames.dtype}")

    orig_h = int(f32.shape[1])
    orig_w = int(f32.shape[2])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"reference_pixels spatial dimensions must be positive, got {(orig_h, orig_w)}")

    if int(f32.shape[-1]) == 3:
        luma = (
            BT601_R_WEIGHT * f32[..., 0]
            + BT601_G_WEIGHT * f32[..., 1]
            + BT601_B_WEIGHT * f32[..., 2]
        ).astype(np.float32, copy=False)
    else:
        luma = f32[..., 0].astype(np.float32, copy=False)
    return np.ascontiguousarray(luma), orig_h, orig_w


def _compute_padded_hw(h: int, w: int, h_tok: int, w_tok: int) -> tuple[int, int]:
    target_h = ((h + MB_SIZE - 1) // MB_SIZE) * MB_SIZE
    target_w = ((w + MB_SIZE - 1) // MB_SIZE) * MB_SIZE
    if h_tok * 2 * MB_SIZE >= h and (h_tok * 2 * MB_SIZE - h) < 2 * MB_SIZE:
        target_h = h_tok * 2 * MB_SIZE
    if w_tok * 2 * MB_SIZE >= w and (w_tok * 2 * MB_SIZE - w) < 2 * MB_SIZE:
        target_w = w_tok * 2 * MB_SIZE
    return target_h, target_w


def _pad_luma_for_grid(luma, h_tok: int, w_tok: int):
    import numpy as np  # noqa: PLC0415

    _, h, w = luma.shape
    target_h, target_w = _compute_padded_hw(int(h), int(w), h_tok, w_tok)
    pad_h = max(0, target_h - int(h))
    pad_w = max(0, target_w - int(w))
    if pad_h == 0 and pad_w == 0:
        return luma
    mode_h = "reflect" if (h > 1 and pad_h < h) else "edge"
    mode_w = "reflect" if (w > 1 and pad_w < w) else "edge"
    out = luma
    if pad_h > 0:
        out = np.pad(out, ((0, 0), (0, pad_h), (0, 0)), mode=mode_h)
    if pad_w > 0:
        out = np.pad(out, ((0, 0), (0, 0), (0, pad_w)), mode=mode_w)
    return np.ascontiguousarray(out)


def _pad_luma_for_grid_torch(luma, h_tok: int, w_tok: int):
    """Pad [B, H, W] torch luma using reflect when pad < dim and dim > 1, else replicate."""
    import torch.nn.functional as F  # noqa: PLC0415

    h = int(luma.shape[-2])
    w = int(luma.shape[-1])
    target_h, target_w = _compute_padded_hw(h, w, h_tok, w_tok)
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    if pad_h == 0 and pad_w == 0:
        return luma.contiguous()
    out = luma.unsqueeze(1)
    if pad_h > 0:
        mode_h = "reflect" if (h > 1 and pad_h < h) else "replicate"
        out = F.pad(out, (0, 0, 0, pad_h), mode=mode_h)
    if pad_w > 0:
        mode_w = "reflect" if (w > 1 and pad_w < w) else "replicate"
        out = F.pad(out, (0, pad_w, 0, 0), mode=mode_w)
    return out.squeeze(1).contiguous()


def _dct_deadzone_energy(residual_blocks, deadzone: float):
    import numpy as np  # noqa: PLC0415

    mb_h, mb_w = int(residual_blocks.shape[0]), int(residual_blocks.shape[1])
    sub = residual_blocks.reshape(mb_h, mb_w, 2, DCT_BLOCK_SIZE, 2, DCT_BLOCK_SIZE).transpose(0, 1, 2, 4, 3, 5)
    c = _dct8_matrix()
    coeff = np.matmul(np.matmul(c, sub), c.T)
    if deadzone > 0.0:
        kept_mask = np.abs(coeff) > float(deadzone)
        coeff_q = np.where(kept_mask, coeff, 0.0)
        any_coded = kept_mask.any(axis=(2, 3, 4, 5))
        skip = (~any_coded).astype(np.uint8)
    else:
        coeff_q = coeff
        skip = np.zeros((mb_h, mb_w), dtype=np.uint8)

    recon = np.matmul(np.matmul(c.T, coeff_q), c)
    res_sum = np.abs(recon).sum(axis=(2, 3, 4, 5), dtype=np.float64).astype(np.float32)
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return res_sum, skip


def _compute_intra_macroblock_signals(frame, deadzone: float):
    import numpy as np  # noqa: PLC0415

    h, w = int(frame.shape[0]), int(frame.shape[1])
    mb_h = h // MB_SIZE
    mb_w = w // MB_SIZE
    blocks = frame.reshape(mb_h, MB_SIZE, mb_w, MB_SIZE).transpose(0, 2, 1, 3)

    top_border = np.empty((mb_h, mb_w, 1, MB_SIZE), dtype=np.float32)
    left_border = np.empty((mb_h, mb_w, MB_SIZE, 1), dtype=np.float32)

    if mb_h > 1:
        top_border[1:, :, 0, :] = blocks[:-1, :, -1, :]
    top_border[0, :, 0, :] = blocks[0, :, 0, :].mean(axis=-1, keepdims=True)

    if mb_w > 1:
        left_border[:, 1:, :, 0] = blocks[:, :-1, :, -1]
    left_border[:, 0, :, 0] = blocks[:, 0, :, 0].mean(axis=-1, keepdims=True)

    top_mean = top_border.mean(axis=-1, keepdims=True)
    left_mean = left_border.mean(axis=-2, keepdims=True)
    dc_val = 0.5 * (top_mean + left_mean)
    if mb_h > 0:
        dc_val[0, :, :, :] = left_mean[0, :, :, :]
    if mb_w > 0:
        dc_val[:, 0, :, :] = top_mean[:, 0, :, :]
    dc_val[0, 0, :, :] = blocks[0, 0].mean()

    pred_dc = np.broadcast_to(dc_val, blocks.shape)
    pred_v = np.broadcast_to(top_border, blocks.shape)
    pred_h = np.broadcast_to(left_border, blocks.shape)
    pred_planar = 0.5 * (pred_v + pred_h)

    res_dc = blocks - pred_dc
    res_v = blocks - pred_v
    res_h = blocks - pred_h
    res_p = blocks - pred_planar

    sad_dc = np.abs(res_dc).sum(axis=(-2, -1))
    sad_v = np.abs(res_v).sum(axis=(-2, -1))
    sad_h = np.abs(res_h).sum(axis=(-2, -1))
    sad_p = np.abs(res_p).sum(axis=(-2, -1))

    inf_val = np.float32(1e30)
    sad_v[0, :] = inf_val
    sad_h[:, 0] = inf_val
    sad_p[0, :] = inf_val
    sad_p[:, 0] = inf_val

    sads = np.stack([sad_dc, sad_v, sad_h, sad_p], axis=0)
    best_mode = np.argmin(sads, axis=0)
    all_res = np.stack([res_dc, res_v, res_h, res_p], axis=0)
    iy, ix = np.ogrid[:mb_h, :mb_w]
    best_res = all_res[best_mode, iy, ix]

    return _dct_deadzone_energy(best_res, deadzone)


def _extract_shifted_blocks_flat(
    ref_flat,
    w_stride: int,
    base_flat,
    tile_off,
    dy,
    dx,
    mb_h: int,
    mb_w: int,
    block_size: int,
):
    import numpy as np  # noqa: PLC0415

    idx = (base_flat + dy * w_stride + dx)[:, :, None] + tile_off
    return np.take(ref_flat, idx).reshape(mb_h, mb_w, block_size, block_size)


def _extract_shifted_blocks(ref_padded, pad: int, dy, dx, mb_h: int, mb_w: int, block_size: int):
    import numpy as np  # noqa: PLC0415

    w_stride = int(ref_padded.shape[1])
    base_y = (np.arange(mb_h, dtype=np.int32) * block_size + pad)[:, None]
    base_x = (np.arange(mb_w, dtype=np.int32) * block_size + pad)[None, :]
    offs = np.arange(block_size, dtype=np.int32)
    base_flat = base_y * w_stride + base_x
    tile_off = (offs[:, None] * w_stride + offs[None, :]).reshape(1, 1, block_size * block_size)
    ref_flat = np.ascontiguousarray(ref_padded).ravel()
    return _extract_shifted_blocks_flat(ref_flat, w_stride, base_flat, tile_off, dy, dx, mb_h, mb_w, block_size)


def _make_cpu_inter_geometry(h: int, w: int):
    import numpy as np  # noqa: PLC0415

    mb_h = h // MB_SIZE
    mb_w = w // MB_SIZE
    half_h = h // 2
    half_w = w // 2
    half_bs = MB_SIZE // 2
    pad_half = max(abs(o) for o in COARSE_OFFSETS_HALF) + 2
    pad_full = (pad_half + 1) * 2 + 4

    w_stride_h = half_w + 2 * pad_half
    base_y_h = (np.arange(mb_h, dtype=np.int32) * half_bs + pad_half)[:, None]
    base_x_h = (np.arange(mb_w, dtype=np.int32) * half_bs + pad_half)[None, :]
    offs_h = np.arange(half_bs, dtype=np.int32)
    base_flat_h = base_y_h * w_stride_h + base_x_h
    tile_off_h = (offs_h[:, None] * w_stride_h + offs_h[None, :]).reshape(1, 1, half_bs * half_bs)

    w_stride_f = w + 2 * pad_full
    base_y_f = (np.arange(mb_h, dtype=np.int32) * MB_SIZE + pad_full)[:, None]
    base_x_f = (np.arange(mb_w, dtype=np.int32) * MB_SIZE + pad_full)[None, :]
    offs_f = np.arange(MB_SIZE, dtype=np.int32)
    base_flat_f = base_y_f * w_stride_f + base_x_f
    tile_off_f = (offs_f[:, None] * w_stride_f + offs_f[None, :]).reshape(1, 1, MB_SIZE * MB_SIZE)

    return (
        mb_h,
        mb_w,
        half_h,
        half_w,
        half_bs,
        pad_half,
        pad_full,
        w_stride_h,
        base_flat_h,
        tile_off_h,
        w_stride_f,
        base_flat_f,
        tile_off_f,
    )


def _compute_inter_macroblock_signals(
    cur_frame,
    ref_frame,
    *,
    skip_sad: float,
    intra_deadzone: float,
    cur_half=None,
    ref_half=None,
    geom=None,
):
    import numpy as np  # noqa: PLC0415

    h, w = int(cur_frame.shape[0]), int(cur_frame.shape[1])
    if geom is None:
        geom = _make_cpu_inter_geometry(h, w)
    (
        mb_h,
        mb_w,
        half_h,
        half_w,
        half_bs,
        pad_half,
        pad_full,
        w_stride_h,
        base_flat_h,
        tile_off_h,
        w_stride_f,
        base_flat_f,
        tile_off_f,
    ) = geom
    mb_pixels = float(MB_SIZE * MB_SIZE)

    cur_blocks = cur_frame.reshape(mb_h, MB_SIZE, mb_w, MB_SIZE).transpose(0, 2, 1, 3)
    ref_blocks0 = ref_frame.reshape(mb_h, MB_SIZE, mb_w, MB_SIZE).transpose(0, 2, 1, 3)

    diff0 = np.abs(cur_blocks - ref_blocks0)
    sad0 = diff0.sum(axis=(-2, -1), dtype=np.float64).astype(np.float32)
    mad0 = sad0 / np.float32(mb_pixels)
    zero_skip = mad0 <= float(skip_sad)

    if bool(zero_skip.all()):
        zeros_f = np.zeros((mb_h, mb_w), dtype=np.float32)
        ones_u8 = np.ones((mb_h, mb_w), dtype=np.uint8)
        return zeros_f, zeros_f.copy(), ones_u8

    if cur_half is None:
        cur_half = cur_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    if ref_half is None:
        ref_half = ref_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    cur_half_blocks = cur_half.reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)

    ref_half_pad = np.ascontiguousarray(np.pad(ref_half, ((pad_half, pad_half), (pad_half, pad_half)), mode="edge"))
    ref_half_flat = ref_half_pad.ravel()

    best_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)
    best_dy_h = np.zeros((mb_h, mb_w), dtype=np.int32)
    best_dx_h = np.zeros((mb_h, mb_w), dtype=np.int32)

    for sy in COARSE_OFFSETS_HALF:
        for sx in COARSE_OFFSETS_HALF:
            cand = ref_half_pad[
                pad_half + sy : pad_half + sy + half_h,
                pad_half + sx : pad_half + sx + half_w,
            ].reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)
            mv_bias = np.float32(1e-3 * (sy * sy + sx * sx))
            cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_cost
            best_cost = np.where(better, cost, best_cost)
            best_dy_h = np.where(better, sy, best_dy_h)
            best_dx_h = np.where(better, sx, best_dx_h)

    base_dy_h = best_dy_h.copy()
    base_dx_h = best_dx_h.copy()
    for oy, ox in HALF_REFINE_OFFSETS:
        if oy == 0 and ox == 0:
            continue
        dy_c = base_dy_h + oy
        dx_c = base_dx_h + ox
        cand = _extract_shifted_blocks_flat(
            ref_half_flat, w_stride_h, base_flat_h, tile_off_h, dy_c, dx_c, mb_h, mb_w, half_bs
        )
        mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
        cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
        better = cost < best_cost
        best_cost = np.where(better, cost, best_cost)
        best_dy_h = np.where(better, dy_c, best_dy_h)
        best_dx_h = np.where(better, dx_c, best_dx_h)

    ref_full_pad = np.ascontiguousarray(np.pad(ref_frame, ((pad_full, pad_full), (pad_full, pad_full)), mode="edge"))
    ref_full_flat = ref_full_pad.ravel()

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    best_full_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)

    for diamond in (DIAMOND_LARGE, DIAMOND_SMALL):
        seed_dy = best_dy.copy()
        seed_dx = best_dx.copy()
        for oy, ox in diamond:
            dy_c = seed_dy + oy
            dx_c = seed_dx + ox
            cand = _extract_shifted_blocks_flat(
                ref_full_flat, w_stride_f, base_flat_f, tile_off_f, dy_c, dx_c, mb_h, mb_w, MB_SIZE
            )
            mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
            cost = np.abs(cur_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_full_cost
            best_full_cost = np.where(better, cost, best_full_cost)
            best_dy = np.where(better, dy_c, best_dy)
            best_dx = np.where(better, dx_c, best_dx)

    zero_better = sad0 <= best_full_cost
    best_dy = np.where(zero_better | zero_skip, 0, best_dy)
    best_dx = np.where(zero_better | zero_skip, 0, best_dx)

    best_ref = _extract_shifted_blocks_flat(
        ref_full_flat, w_stride_f, base_flat_f, tile_off_f, best_dy, best_dx, mb_h, mb_w, MB_SIZE
    )
    res_inter = cur_blocks - best_ref
    res_sum, dct_skip = _dct_deadzone_energy(res_inter, intra_deadzone)

    motion_sq = best_dy.astype(np.float32) ** 2 + best_dx.astype(np.float32) ** 2
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).astype(np.uint8)
    motion_sq = np.where(skip == 0, motion_sq, np.float32(0.0))
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return motion_sq, res_sum, skip


def _compute_signals_cpu(luma_pad, *, is_video: bool):
    """Multi-threaded optimized CPU macroblock signal computation with bit-exact parity."""
    import numpy as np  # noqa: PLC0415

    t_len, h_pad, w_pad = (int(d) for d in luma_pad.shape)
    mb_h = h_pad // MB_SIZE
    mb_w = w_pad // MB_SIZE

    motion_sq = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    res_sum = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    skip = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

    _dct8_matrix()
    intra_dz = VIDEO_INTRA_DEADZONE if is_video else IMAGE_DEADZONE
    r0, s0 = _compute_intra_macroblock_signals(luma_pad[0], intra_dz)
    res_sum[0] = r0
    skip[0] = s0

    if is_video and t_len > 1:
        geom = _make_cpu_inter_geometry(h_pad, w_pad)
        half_h = h_pad // 2
        half_w = w_pad // 2
        luma_half = luma_pad.reshape(t_len, half_h, 2, half_w, 2).mean(axis=(2, 4))

        def _run_pair(t_idx: int):
            mt, rt, st = _compute_inter_macroblock_signals(
                luma_pad[t_idx],
                luma_pad[t_idx - 1],
                skip_sad=SKIP_MAD_THRESH,
                intra_deadzone=VIDEO_INTRA_DEADZONE,
                cur_half=luma_half[t_idx],
                ref_half=luma_half[t_idx - 1],
                geom=geom,
            )
            return t_idx, mt, rt, st

        n_pairs = t_len - 1
        n_workers = min(_HOST_POOL_MAX_WORKERS, os.cpu_count() or 1, n_pairs)
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for t_idx, mt, rt, st in pool.map(_run_pair, range(1, t_len)):
                    motion_sq[t_idx] = mt
                    res_sum[t_idx] = rt
                    skip[t_idx] = st
        else:
            for t_idx in range(1, t_len):
                _, mt, rt, st = _run_pair(t_idx)
                motion_sq[t_idx] = mt
                res_sum[t_idx] = rt
                skip[t_idx] = st

    return motion_sq, res_sum, skip


def _dct_deadzone_energy_torch(residual_blocks, deadzone: float, dct_c):
    """Pure IEEE FP32 broadcast-FMA 8x8 DCT/IDCT in bounded micro-batches (TF32-immune)."""
    import torch  # noqa: PLC0415

    b_sz, mb_h, mb_w = (int(residual_blocks.shape[0]), int(residual_blocks.shape[1]), int(residual_blocks.shape[2]))
    device = residual_blocks.device
    sub = (
        residual_blocks.reshape(b_sz, mb_h, mb_w, 2, DCT_BLOCK_SIZE, 2, DCT_BLOCK_SIZE)
        .permute(0, 1, 2, 3, 5, 4, 6)
        .reshape(-1, DCT_BLOCK_SIZE, DCT_BLOCK_SIZE)
    )
    total_sub = int(sub.shape[0])
    c_l = dct_c.view(1, DCT_BLOCK_SIZE, DCT_BLOCK_SIZE, 1)
    c_r = dct_c.view(1, 1, DCT_BLOCK_SIZE, DCT_BLOCK_SIZE)
    ct = dct_c.transpose(0, 1).contiguous()
    ct_l = ct.view(1, DCT_BLOCK_SIZE, DCT_BLOCK_SIZE, 1)
    ct_r = ct.view(1, 1, DCT_BLOCK_SIZE, DCT_BLOCK_SIZE)

    sub_sum = torch.empty((total_sub,), dtype=torch.float32, device=device)
    sub_coded = torch.empty((total_sub,), dtype=torch.bool, device=device) if deadzone > 0.0 else None
    dz = float(deadzone)
    zero_scalar = torch.zeros((), dtype=torch.float32, device=device)
    dct_batch = max(
        _MB_GPU_DCT_MICROBATCH_BLOCKS,
        _SLICE_BUDGET_BYTES // (DCT_BLOCK_SIZE * DCT_BLOCK_SIZE * DCT_BLOCK_SIZE * 4),
    )

    for start in range(0, total_sub, dct_batch):
        end = min(total_sub, start + dct_batch)
        blk = sub[start:end]
        tmp = (c_l * blk.unsqueeze(1)).sum(dim=2)
        coeff = (tmp.unsqueeze(2) * c_r).sum(dim=3)
        del tmp
        if dz > 0.0:
            kept = coeff.abs() > dz
            coeff_q = torch.where(kept, coeff, zero_scalar)
            sub_coded[start:end] = kept.any(dim=(-2, -1))
            del kept
        else:
            coeff_q = coeff
        del coeff
        tmp2 = (ct_l * coeff_q.unsqueeze(1)).sum(dim=2)
        del coeff_q
        recon = (tmp2.unsqueeze(2) * ct_r).sum(dim=3)
        del tmp2
        recon.abs_()
        sub_sum[start:end] = recon.sum(dim=(-2, -1), dtype=torch.float64).to(dtype=torch.float32)
        del recon

    res_sum = sub_sum.view(b_sz, mb_h, mb_w, 4).sum(dim=-1, dtype=torch.float64).to(dtype=torch.float32)
    if sub_coded is not None:
        any_coded = sub_coded.view(b_sz, mb_h, mb_w, 4).any(dim=-1)
        skip = (~any_coded).to(dtype=torch.uint8)
        res_sum = torch.where(skip == 0, res_sum, zero_scalar)
    else:
        skip = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.uint8, device=device)
    return res_sum, skip


def _compute_intra_macroblock_signals_torch(frame, deadzone: float, dct_c):
    """PyTorch 16x16 Intra DC/V/H/Planar prediction with deterministic tie-breaking + 8x8 DCT."""
    import torch  # noqa: PLC0415

    h, w = int(frame.shape[0]), int(frame.shape[1])
    mb_h = h // MB_SIZE
    mb_w = w // MB_SIZE
    device = frame.device
    blocks = frame.reshape(mb_h, MB_SIZE, mb_w, MB_SIZE).permute(0, 2, 1, 3)

    top_border = torch.empty((mb_h, mb_w, 1, MB_SIZE), dtype=torch.float32, device=device)
    left_border = torch.empty((mb_h, mb_w, MB_SIZE, 1), dtype=torch.float32, device=device)

    if mb_h > 1:
        top_border[1:, :, 0, :] = blocks[:-1, :, -1, :]
    top_border[0, :, 0, :] = blocks[0, :, 0, :].mean(dim=-1, keepdim=True)

    if mb_w > 1:
        left_border[:, 1:, :, 0] = blocks[:, :-1, :, -1]
    left_border[:, 0, :, 0] = blocks[:, 0, :, 0].mean(dim=-1, keepdim=True)

    top_mean = top_border.mean(dim=-1, keepdim=True)
    left_mean = left_border.mean(dim=-2, keepdim=True)
    dc_val = 0.5 * (top_mean + left_mean)
    if mb_h > 0:
        dc_val[0, :, :, :] = left_mean[0, :, :, :]
    if mb_w > 0:
        dc_val[:, 0, :, :] = top_mean[:, 0, :, :]
    dc_val[0, 0, :, :] = blocks[0, 0].mean()

    inf_val = 1e30

    best_res = blocks - dc_val.expand_as(blocks)
    best_sad = best_res.abs().sum(dim=(-2, -1))

    res_v = blocks - top_border.expand_as(blocks)
    sad_v = res_v.abs().sum(dim=(-2, -1))
    sad_v[0, :] = inf_val
    better = sad_v < best_sad
    best_sad = torch.where(better, sad_v, best_sad)
    best_res = torch.where(better.unsqueeze(-1).unsqueeze(-1), res_v, best_res)
    del res_v, sad_v

    res_h = blocks - left_border.expand_as(blocks)
    sad_h = res_h.abs().sum(dim=(-2, -1))
    sad_h[:, 0] = inf_val
    better = sad_h < best_sad
    best_sad = torch.where(better, sad_h, best_sad)
    best_res = torch.where(better.unsqueeze(-1).unsqueeze(-1), res_h, best_res)
    del res_h, sad_h

    res_p = blocks - 0.5 * (top_border.expand_as(blocks) + left_border.expand_as(blocks))
    sad_p = res_p.abs().sum(dim=(-2, -1))
    sad_p[0, :] = inf_val
    sad_p[:, 0] = inf_val
    better = sad_p < best_sad
    best_res = torch.where(better.unsqueeze(-1).unsqueeze(-1), res_p, best_res)
    del res_p, sad_p, best_sad, better

    res_sum, skip = _dct_deadzone_energy_torch(best_res.unsqueeze(0), deadzone, dct_c)
    return res_sum[0], skip[0]


def _gather_mb_patches_bounded(
    ref_flat_2d,
    w_stride: int,
    y_base,
    x_base,
    dy_tl,
    dx_tl,
    patch_sz: int,
    b_sz: int,
    mb_h: int,
    mb_w: int,
):
    """Gather [B, mb_h, mb_w, patch_sz, patch_sz] neighborhood patches with <= 32 MiB int64 index scratch."""
    import torch  # noqa: PLC0415

    device = ref_flat_2d.device
    offs = torch.arange(patch_sz, dtype=torch.int64, device=device)
    tile_off = (offs.view(patch_sz, 1) * w_stride + offs.view(1, patch_sz)).reshape(1, 1, 1, patch_sz * patch_sz)
    row_idx_bytes = max(1, b_sz * mb_w * patch_sz * patch_sz * 8)
    row_step = max(1, _SLICE_BUDGET_BYTES // row_idx_bytes)

    if row_step >= mb_h:
        top_left = (y_base + dy_tl.to(dtype=torch.int64)) * w_stride + (x_base + dx_tl.to(dtype=torch.int64))
        flat_idx = (top_left.unsqueeze(-1) + tile_off).reshape(b_sz, -1)
        out = ref_flat_2d.gather(1, flat_idx).view(b_sz, mb_h, mb_w, patch_sz, patch_sz)
        del top_left, flat_idx, offs, tile_off
        return out

    out = torch.empty((b_sz, mb_h, mb_w, patch_sz, patch_sz), dtype=torch.float32, device=device)
    for r0 in range(0, mb_h, row_step):
        r1 = min(mb_h, r0 + row_step)
        top_left = (y_base[:, r0:r1, :] + dy_tl[:, r0:r1, :].to(dtype=torch.int64)) * w_stride + (
            x_base + dx_tl[:, r0:r1, :].to(dtype=torch.int64)
        )
        flat_idx = (top_left.unsqueeze(-1) + tile_off).reshape(b_sz, -1)
        out[:, r0:r1] = ref_flat_2d.gather(1, flat_idx).view(b_sz, r1 - r0, mb_w, patch_sz, patch_sz)
        del top_left, flat_idx
    del offs, tile_off
    return out


def _compute_inter_macroblock_signals_batch_torch(
    cur_frames,
    ref_frames,
    *,
    skip_sad: float,
    intra_deadzone: float,
    dct_c,
):
    """Batched PyTorch 71-point macroblock motion search + FP32 broadcast DCT residual energy."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    b_sz, h, w = (int(cur_frames.shape[0]), int(cur_frames.shape[1]), int(cur_frames.shape[2]))
    mb_h = h // MB_SIZE
    mb_w = w // MB_SIZE
    mb_pixels = float(MB_SIZE * MB_SIZE)
    device = cur_frames.device

    cur_blocks = cur_frames.reshape(b_sz, mb_h, MB_SIZE, mb_w, MB_SIZE).permute(0, 1, 3, 2, 4)
    ref_blocks0 = ref_frames.reshape(b_sz, mb_h, MB_SIZE, mb_w, MB_SIZE).permute(0, 1, 3, 2, 4)

    diff0 = cur_blocks - ref_blocks0
    diff0.abs_()
    sad0 = diff0.sum(dim=(-2, -1), dtype=torch.float64).to(dtype=torch.float32)
    del diff0
    mad0 = sad0 / mb_pixels
    zero_skip = mad0 <= float(skip_sad)
    del ref_blocks0, mad0

    if bool(zero_skip.all().item()):
        zeros_f = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.float32, device=device)
        ones_u8 = torch.ones((b_sz, mb_h, mb_w), dtype=torch.uint8, device=device)
        return zeros_f, zeros_f.clone(), ones_u8

    half_h = h // 2
    half_w = w // 2
    half_bs = MB_SIZE // 2
    cur_half = F.avg_pool2d(cur_frames.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    ref_half = F.avg_pool2d(ref_frames.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    cur_half_blocks = cur_half.reshape(b_sz, mb_h, half_bs, mb_w, half_bs).permute(0, 1, 3, 2, 4)

    pad_half = max(abs(o) for o in COARSE_OFFSETS_HALF) + 2
    ref_half_pad = (
        F.pad(ref_half.unsqueeze(1), (pad_half, pad_half, pad_half, pad_half), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    del cur_half, ref_half

    best_cost = torch.full((b_sz, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)
    best_dy_h = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.int32, device=device)
    best_dx_h = torch.zeros((b_sz, mb_h, mb_w), dtype=torch.int32, device=device)

    # Coarse 49-point search folded into 7 row-batched passes (exact '<' & smallest-index tie-break)
    coarse_sx_t = torch.tensor(COARSE_OFFSETS_HALF, dtype=torch.int32, device=device)
    coarse_sx_sq = (coarse_sx_t * coarse_sx_t).to(dtype=torch.float32)
    n_cx = len(COARSE_OFFSETS_HALF)
    c_min_x = COARSE_OFFSETS_HALF[0]
    c_step_x = COARSE_OFFSETS_HALF[1] - COARSE_OFFSETS_HALF[0] if n_cx > 1 else 0
    c_is_uniform = n_cx > 1 and c_step_x > 0 and all(
        COARSE_OFFSETS_HALF[i + 1] - COARSE_OFFSETS_HALF[i] == c_step_x for i in range(n_cx - 1)
    )
    cur_half_u0 = cur_half_blocks.unsqueeze(0)

    for sy in COARSE_OFFSETS_HALF:
        y0 = pad_half + sy
        y1 = y0 + half_h
        if c_is_uniform:
            strip = ref_half_pad[:, y0:y1, pad_half + c_min_x : pad_half + COARSE_OFFSETS_HALF[-1] + half_w]
            cands = (
                strip.unfold(2, half_w, c_step_x)
                .reshape(b_sz, mb_h, half_bs, n_cx, mb_w, half_bs)
                .permute(3, 0, 1, 4, 2, 5)
            )
        else:
            cands = torch.stack(
                [
                    ref_half_pad[:, y0:y1, pad_half + sx : pad_half + sx + half_w]
                    .reshape(b_sz, mb_h, half_bs, mb_w, half_bs)
                    .permute(0, 1, 3, 2, 4)
                    for sx in COARSE_OFFSETS_HALF
                ],
                dim=0,
            )
        diff = cands - cur_half_u0
        diff.abs_()
        mv_bias = (1e-3 * (float(sy * sy) + coarse_sx_sq)).view(n_cx, 1, 1, 1)
        row_costs = diff.sum(dim=(-2, -1)) + mv_bias
        del diff, cands
        row_min_cost, row_min_idx = row_costs.min(dim=0)
        del row_costs
        better = row_min_cost < best_cost
        best_cost = torch.where(better, row_min_cost, best_cost)
        best_dy_h.masked_fill_(better, sy)
        best_dx_h = torch.where(better, coarse_sx_t[row_min_idx], best_dx_h)
    del coarse_sx_t, coarse_sx_sq, cur_half_u0

    # Half-res 8-neighbor refine folded into 1 bounded 10x10 neighborhood gather + 3x3 unfold
    w_stride_h = int(ref_half_pad.shape[2])
    ref_half_flat_2d = ref_half_pad.view(b_sz, -1)
    y_base_h = (torch.arange(mb_h, dtype=torch.int64, device=device) * half_bs + pad_half).view(1, mb_h, 1)
    x_base_h = (torch.arange(mb_w, dtype=torch.int64, device=device) * half_bs + pad_half).view(1, 1, mb_w)

    base_dy_h = best_dy_h.clone()
    base_dx_h = best_dx_h.clone()
    patch10 = _gather_mb_patches_bounded(
        ref_half_flat_2d,
        w_stride_h,
        y_base_h,
        x_base_h,
        base_dy_h - 1,
        base_dx_h - 1,
        half_bs + 2,
        b_sz,
        mb_h,
        mb_w,
    )
    diff_h = patch10.unfold(3, half_bs, 1).unfold(4, half_bs, 1) - cur_half_blocks.unsqueeze(3).unsqueeze(4)
    diff_h.abs_()
    sad_3x3 = diff_h.sum(dim=(-2, -1)).reshape(b_sz, mb_h, mb_w, 9)
    del diff_h, patch10

    hr_pairs = [(oy, ox) for oy, ox in HALF_REFINE_OFFSETS if not (oy == 0 and ox == 0)]
    hr_grid_idx = torch.tensor([(oy + 1) * 3 + (ox + 1) for oy, ox in hr_pairs], dtype=torch.int64, device=device)
    hr_oy_1d = torch.tensor([oy for oy, _ in hr_pairs], dtype=torch.int32, device=device)
    hr_ox_1d = torch.tensor([ox for _, ox in hr_pairs], dtype=torch.int32, device=device)
    hr_dy = base_dy_h.unsqueeze(0) + hr_oy_1d.view(-1, 1, 1, 1)
    hr_dx = base_dx_h.unsqueeze(0) + hr_ox_1d.view(-1, 1, 1, 1)
    hr_bias = (hr_dy * hr_dy + hr_dx * hr_dx).to(dtype=torch.float32) * 1e-3
    hr_costs = sad_3x3.index_select(3, hr_grid_idx).permute(3, 0, 1, 2) + hr_bias
    del sad_3x3, hr_dy, hr_dx, hr_bias
    hr_min_cost, hr_min_idx = hr_costs.min(dim=0)
    del hr_costs
    better = hr_min_cost < best_cost
    best_cost = torch.where(better, hr_min_cost, best_cost)
    best_dy_h = torch.where(better, base_dy_h + hr_oy_1d[hr_min_idx], best_dy_h)
    best_dx_h = torch.where(better, base_dx_h + hr_ox_1d[hr_min_idx], best_dx_h)

    del ref_half_pad, ref_half_flat_2d, cur_half_blocks, best_cost, base_dy_h, base_dx_h
    del y_base_h, x_base_h, hr_grid_idx, hr_oy_1d, hr_ox_1d

    # Full-res 9+5 diamond folded via 20x20 & 18x18 neighborhood patches + bounded multi-offset batches
    pad_full = (pad_half + 1) * 2 + 4
    ref_full_pad = (
        F.pad(ref_frames.unsqueeze(1), (pad_full, pad_full, pad_full, pad_full), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    w_stride_f = int(ref_full_pad.shape[2])
    ref_full_flat_2d = ref_full_pad.view(b_sz, -1)
    y_base_f = (torch.arange(mb_h, dtype=torch.int64, device=device) * MB_SIZE + pad_full).view(1, mb_h, 1)
    x_base_f = (torch.arange(mb_w, dtype=torch.int64, device=device) * MB_SIZE + pad_full).view(1, 1, mb_w)

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    del best_dy_h, best_dx_h
    best_full_cost = torch.full((b_sz, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)

    full_frame_bytes = max(1, b_sz * h * w * 4)
    luma_est_bytes = (b_sz + 1) * h * w * 4
    ref_pad_bytes = int(ref_full_pad.numel()) * 4
    vram_target = (_MB_GPU_VRAM_HARD_CAP_BYTES * 7) // 8  # 112 MiB ceiling (< 128 MiB cap)
    cur_blocks_u0 = cur_blocks.unsqueeze(0)

    def _eval_diamond_on_patch(patch, rad: int, diamond, seed_dy_t, seed_dx_t, live_bytes: int, cur_u0):
        nonlocal best_full_cost, best_dy, best_dx
        k_batch = max(1, min(len(diamond), (vram_target - live_bytes) // full_frame_bytes))
        for start_k in range(0, len(diamond), k_batch):
            sub_offs = diamond[start_k : start_k + k_batch]
            if len(sub_offs) == 1:
                oy, ox = sub_offs[0]
                cand = patch[:, :, :, rad + oy : rad + oy + MB_SIZE, rad + ox : rad + ox + MB_SIZE] - cur_blocks
                cand.abs_()
                dy_c = seed_dy_t + oy
                dx_c = seed_dx_t + ox
                mv_bias = (dy_c * dy_c + dx_c * dx_c).to(dtype=torch.float32) * 1e-3
                cost = cand.sum(dim=(-2, -1)) + mv_bias
                del cand
                better_f = cost < best_full_cost
                best_full_cost = torch.where(better_f, cost, best_full_cost)
                best_dy = torch.where(better_f, dy_c, best_dy)
                best_dx = torch.where(better_f, dx_c, best_dx)
            else:
                cand = torch.stack(
                    [patch[:, :, :, rad + oy : rad + oy + MB_SIZE, rad + ox : rad + ox + MB_SIZE] for oy, ox in sub_offs],
                    dim=0,
                )
                cand.sub_(cur_u0).abs_()
                b_oy = torch.tensor([oy for oy, _ in sub_offs], dtype=torch.int32, device=device)
                b_ox = torch.tensor([ox for _, ox in sub_offs], dtype=torch.int32, device=device)
                dy_b = seed_dy_t.unsqueeze(0) + b_oy.view(-1, 1, 1, 1)
                dx_b = seed_dx_t.unsqueeze(0) + b_ox.view(-1, 1, 1, 1)
                mv_bias = (dy_b * dy_b + dx_b * dx_b).to(dtype=torch.float32) * 1e-3
                costs_b = cand.sum(dim=(-2, -1)) + mv_bias
                del cand, dy_b, dx_b, mv_bias
                b_min_c, b_min_i = costs_b.min(dim=0)
                del costs_b
                better_f = b_min_c < best_full_cost
                best_full_cost = torch.where(better_f, b_min_c, best_full_cost)
                best_dy = torch.where(better_f, seed_dy_t + b_oy[b_min_i], best_dy)
                best_dx = torch.where(better_f, seed_dx_t + b_ox[b_min_i], best_dx)
                del b_oy, b_ox

    # Stage 3a: DIAMOND_LARGE (radius 2 -> 20x20 patch)
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    patch20 = _gather_mb_patches_bounded(
        ref_full_flat_2d, w_stride_f, y_base_f, x_base_f, seed_dy - 2, seed_dx - 2, MB_SIZE + 4, b_sz, mb_h, mb_w
    )
    _eval_diamond_on_patch(
        patch20, 2, DIAMOND_LARGE, seed_dy, seed_dx, luma_est_bytes + ref_pad_bytes + int(patch20.numel()) * 4, cur_blocks_u0
    )
    del patch20, seed_dy, seed_dx

    # Stage 3b: DIAMOND_SMALL (radius 1 -> 18x18 patch); free ref_full_pad immediately after gather!
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    patch18 = _gather_mb_patches_bounded(
        ref_full_flat_2d, w_stride_f, y_base_f, x_base_f, seed_dy - 1, seed_dx - 1, MB_SIZE + 2, b_sz, mb_h, mb_w
    )
    del ref_full_pad, ref_full_flat_2d, y_base_f, x_base_f
    _eval_diamond_on_patch(
        patch18, 1, DIAMOND_SMALL, seed_dy, seed_dx, luma_est_bytes + int(patch18.numel()) * 4, cur_blocks_u0
    )
    del cur_blocks_u0

    # Assemble best_ref directly from patch18 + zero-MV ref_blocks0 (zero extra gather!)
    rel_y = best_dy - seed_dy
    rel_x = best_dx - seed_dx
    best_ref = patch18[:, :, :, 1 : 1 + MB_SIZE, 1 : 1 + MB_SIZE].clone()
    for oy, ox in DIAMOND_SMALL:
        if oy == 0 and ox == 0:
            continue
        sel = (rel_y == oy) & (rel_x == ox)
        torch.where(
            sel.unsqueeze(-1).unsqueeze(-1),
            patch18[:, :, :, 1 + oy : 1 + oy + MB_SIZE, 1 + ox : 1 + ox + MB_SIZE],
            best_ref,
            out=best_ref,
        )
    del patch18, seed_dy, seed_dx, rel_y, rel_x

    zero_mask = (sad0 <= best_full_cost) | zero_skip
    best_dy.masked_fill_(zero_mask, 0)
    best_dx.masked_fill_(zero_mask, 0)
    ref_blocks0 = ref_frames.reshape(b_sz, mb_h, MB_SIZE, mb_w, MB_SIZE).permute(0, 1, 3, 2, 4)
    torch.where(zero_mask.unsqueeze(-1).unsqueeze(-1), ref_blocks0, best_ref, out=best_ref)
    del best_full_cost, zero_mask, ref_blocks0

    res_inter = cur_blocks - best_ref
    del best_ref

    res_sum, dct_skip = _dct_deadzone_energy_torch(res_inter, intra_deadzone, dct_c)
    del res_inter

    motion_sq = best_dy.to(dtype=torch.float32).square() + best_dx.to(dtype=torch.float32).square()
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).to(dtype=torch.uint8)
    zero_f = torch.zeros((), dtype=torch.float32, device=device)
    motion_sq = torch.where(skip == 0, motion_sq, zero_f)
    res_sum = torch.where(skip == 0, res_sum, zero_f)
    return motion_sq, res_sum, skip


def _resolve_cond_select_device_mode() -> str:
    raw = os.environ.get(_ENV_COND_SELECT_DEVICE, "auto")
    mode = str(raw).strip().lower() if raw is not None else "auto"
    return mode if mode in _VALID_DEVICE_MODES else "auto"


def _compute_gpu_chunk_size(free_vram: int, h_pad: int, w_pad: int, t_len: int) -> int:
    """Compute bounded GPU chunk size under <= 128 MiB hard cap; returns 0 to fall back to CPU."""
    if free_vram < _MB_GPU_MIN_FREE_VRAM_BYTES:
        return 0
    frame_bytes = int(h_pad) * int(w_pad) * 4
    per_frame_work = _MB_GPU_FRAME_WORK_MULTIPLIER * frame_bytes
    if per_frame_work <= 0 or per_frame_work > _MB_GPU_VRAM_HARD_CAP_BYTES:
        return 0
    vram_budget = min(_MB_GPU_VRAM_BUDGET_CAP_BYTES, int(free_vram * _MB_GPU_VRAM_FREE_FRAC))
    raw_chunk = vram_budget // per_frame_work
    if raw_chunk < 1:
        return 0
    return min(int(raw_chunk), max(1, int(t_len) - 1))


def _select_mb_gpu_plan(frames: Any, h_pad: int, w_pad: int, t_len: int):
    """Select (cuda_device, chunk_size) or (None, 0) when CPU fallback should be used."""
    import torch  # noqa: PLC0415

    mode = _resolve_cond_select_device_mode()
    if mode == "cpu":
        return None, 0
    if not torch.cuda.is_available():
        return None, 0
    try:
        dev = frames.device if frames.is_cuda else torch.device("cuda", torch.cuda.current_device())
        free_vram, _ = torch.cuda.mem_get_info(dev)
    except Exception:
        return None, 0
    chunk_size = _compute_gpu_chunk_size(int(free_vram), h_pad, w_pad, t_len)
    if chunk_size < 1:
        return None, 0
    return dev, chunk_size


def _is_cuda_oom_error(exc: BaseException) -> bool:
    torch_mod = sys.modules.get("torch")
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None) if torch_mod is not None else None
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "out of memory" in msg and ("cuda" in msg or "hip" in msg or "cublas" in msg):
            return True
    return False


def _compute_signals_on_torch_device(
    frames: Any,
    scale_mode: str,
    *,
    h_tok: int,
    w_tok: int,
    is_video: bool,
    device: Any,
    chunk_size: int,
):
    """Execute bounded-VRAM chunked PyTorch macroblock scoring with OOM halving and unconditional cache cleanup."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    t_len, orig_h, orig_w = (int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2]))
    h_pad, w_pad = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
    mb_h = h_pad // MB_SIZE
    mb_w = w_pad // MB_SIZE

    motion_sq_out = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    res_sum_out = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    skip_out = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

    use_cuda_cleanup = _is_cuda_device(device)
    allocated_cuda = False
    dct_c = None
    luma_buf = None
    prev_luma = None

    try:
        with torch.inference_mode():
            if use_cuda_cleanup:
                allocated_cuda = True
            dct_c = _dct8_matrix_torch_cpu().to(device=device)

            intra_dz = VIDEO_INTRA_DEADZONE if is_video else IMAGE_DEADZONE
            luma0 = _pad_luma_for_grid_torch(
                _frames_slice_to_luma_torch(frames[0:1], scale_mode, device), h_tok, w_tok
            )
            r0, s0 = _compute_intra_macroblock_signals_torch(luma0[0], intra_dz, dct_c)
            res_sum_out[0] = r0.detach().to(device="cpu").numpy()
            skip_out[0] = s0.detach().to(device="cpu").numpy()
            prev_luma = luma0 if (is_video and t_len > 1) else None
            del luma0, r0, s0

            if is_video and t_len > 1:
                rgb_frame_bytes = max(1, orig_h * orig_w * int(frames.shape[3]) * 4)
                rgb_step = max(1, _SLICE_BUDGET_BYTES // rgb_frame_bytes)
                cur_chunk = max(1, int(chunk_size))
                pos = 1
                while pos < t_len:
                    end = min(t_len, pos + cur_chunk)
                    try:
                        n_new = end - pos
                        luma_buf = torch.empty((n_new + 1, h_pad, w_pad), dtype=torch.float32, device=device)
                        if prev_luma is not None:
                            luma_buf[0] = prev_luma[0]
                            prev_luma = None
                        else:
                            l_prev = _pad_luma_for_grid_torch(
                                _frames_slice_to_luma_torch(frames[pos - 1 : pos], scale_mode, device),
                                h_tok,
                                w_tok,
                            )
                            luma_buf[0] = l_prev[0]
                            del l_prev
                        for s_off in range(0, n_new, rgb_step):
                            s_end = min(n_new, s_off + rgb_step)
                            l_batch = _pad_luma_for_grid_torch(
                                _frames_slice_to_luma_torch(frames[pos + s_off : pos + s_end], scale_mode, device),
                                h_tok,
                                w_tok,
                            )
                            luma_buf[1 + s_off : 1 + s_end] = l_batch
                            del l_batch
                        mt, rt, st = _compute_inter_macroblock_signals_batch_torch(
                            luma_buf[1:],
                            luma_buf[:-1],
                            skip_sad=SKIP_MAD_THRESH,
                            intra_deadzone=VIDEO_INTRA_DEADZONE,
                            dct_c=dct_c,
                        )
                        motion_sq_out[pos:end] = mt.detach().to(device="cpu").numpy()
                        res_sum_out[pos:end] = rt.detach().to(device="cpu").numpy()
                        skip_out[pos:end] = st.detach().to(device="cpu").numpy()
                        prev_luma = luma_buf[-1:].clone() if end < t_len else None
                        del luma_buf, mt, rt, st
                        luma_buf = None
                        pos = end
                    except Exception as exc:
                        luma_buf = None
                        prev_luma = None
                        if use_cuda_cleanup and _is_cuda_oom_error(exc):
                            if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                                torch.cuda.empty_cache()
                            if cur_chunk > 1:
                                cur_chunk = max(1, cur_chunk // 2)
                                continue
                        raise
    finally:
        luma_buf = None
        prev_luma = None
        dct_c = None
        if allocated_cuda:
            if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()

    return motion_sq_out, res_sum_out, skip_out


def _aggregate_macroblocks_to_tokens(motion_sq, res_sum, skip, *, orig_grid: tuple[int, int, int], groups):
    import numpy as np  # noqa: PLC0415

    t_tok, h_tok, w_tok = orig_grid
    _, mb_h, mb_w = motion_sq.shape
    mb_pixels = float(MB_SIZE * MB_SIZE)

    coded = (skip == 0).astype(np.float32)
    m_coded = motion_sq * coded
    r_coded = res_sum * coded

    if mb_h == 2 * h_tok and mb_w == 2 * w_tok:
        m_sp = m_coded.reshape(motion_sq.shape[0], h_tok, 2, w_tok, 2).max(axis=(2, 4))
        r_sp = r_coded.reshape(res_sum.shape[0], h_tok, 2, w_tok, 2).sum(axis=(2, 4)) / np.float32(4.0 * mb_pixels)
    elif mb_h == h_tok and mb_w == w_tok:
        m_sp = m_coded
        r_sp = r_coded / np.float32(mb_pixels)
    else:
        t_len = int(motion_sq.shape[0])
        m_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        r_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        for ty in range(h_tok):
            y0 = (ty * mb_h) // h_tok
            y1 = max(y0 + 1, ((ty + 1) * mb_h) // h_tok)
            for tx in range(w_tok):
                x0 = (tx * mb_w) // w_tok
                x1 = max(x0 + 1, ((tx + 1) * mb_w) // w_tok)
                area_px = float((y1 - y0) * (x1 - x0)) * mb_pixels
                m_sp[:, ty, tx] = m_coded[:, y0:y1, x0:x1].max(axis=(1, 2))
                r_sp[:, ty, tx] = r_coded[:, y0:y1, x0:x1].sum(axis=(1, 2)) / np.float32(area_px)

    tok_m = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    tok_r = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    for g_idx, f_idxs in enumerate(groups):
        idx_arr = list(f_idxs)
        tok_m[g_idx] = np.sqrt(np.maximum(0.0, m_sp[idx_arr].max(axis=0)))
        tok_r[g_idx] = r_sp[idx_arr].max(axis=0)
    return tok_m, tok_r


def _percentile_ranks(values_1d):
    import numpy as np  # noqa: PLC0415

    n = int(values_1d.shape[0])
    if n <= 1:
        return np.ones((n,), dtype=np.float64) if n == 1 else np.zeros((0,), dtype=np.float64)
    if float(values_1d.max()) == float(values_1d.min()):
        return np.zeros((n,), dtype=np.float64)
    order = np.argsort(values_1d, kind="mergesort")
    sorted_v = values_1d[order]
    ranks = np.empty((n,), dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / float(n - 1)


def _select_mask_from_scores(
    motion_mag,
    res_energy,
    *,
    mode: str,
    tau_m: float,
    tau_r: float,
    target_drop_ratio: float | None,
    priority_lambda: float,
):
    """Select boolean keep mask [T_tok, H_tok, W_tok] matching SDK deterministic tie-breaking."""
    import numpy as np  # noqa: PLC0415

    r_flat = np.asarray(res_energy).reshape(-1)
    m_flat = np.asarray(motion_mag).reshape(-1)
    n = int(r_flat.shape[0])
    if n <= 0:
        raise ValueError("token score tensor must be non-empty")

    min_keep = 1
    idx = np.arange(n, dtype=np.int64)
    keep_thresh = (m_flat >= float(tau_m)) | (r_flat > float(tau_r))
    if int(keep_thresh.sum()) < min_keep:
        thresh_order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64)))
        keep_thresh = keep_thresh.copy()
        keep_thresh[thresh_order[0]] = True

    if mode == "threshold":
        return keep_thresh.reshape(res_energy.shape)

    r_bar = _percentile_ranks(r_flat.astype(np.float64))
    m_bar = _percentile_ranks(m_flat.astype(np.float64))
    score = r_bar * (1.0 + float(priority_lambda) * m_bar) + 1e-6 * m_bar

    eff_drop = DEFAULT_DROP_RATIO if target_drop_ratio is None else float(target_drop_ratio)
    target_k = max(min_keep, min(n, int(round((1.0 - eff_drop) * n))))

    order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64), -score))
    keep_prio = np.zeros((n,), dtype=bool)
    keep_prio[order[:target_k]] = True

    if mode == "priority":
        return keep_prio.reshape(res_energy.shape)
    if mode == "hybrid":
        chosen = keep_thresh if int(keep_thresh.sum()) <= target_k else keep_prio
        return chosen.reshape(res_energy.shape)
    raise ValueError(f"Unsupported selection mode {mode!r}")


class NativeMacroblockProvider:
    """Clean-room GPU/CPU macroblock motion + Intra/DCT token mask provider with exact SDK parity."""

    algo_version = LOCAL_NATIVE_MB_ALGO_VERSION

    def compute_token_scores(
        self,
        pixels: Any,
        orig_grid: tuple[int, int, int],
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Return (motion_mag Tensor [T_tok, H_tok, W_tok], res_energy Tensor [T_tok, H_tok, W_tok], orig_hw)."""
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
            raise ValueError(f"orig_grid must have positive dims, got {orig_grid!r}")
        is_video = (t_tok > 1)

        if _is_torch_tensor(pixels):
            frames, orig_h, orig_w = _normalize_torch_pixel_layout(pixels, is_video=is_video)
            scale_mode = _prescan_torch_scale_mode(frames)
            t_len = int(frames.shape[0])
            h_pad, w_pad = _compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
            gpu_dev, chunk_size = _select_mb_gpu_plan(frames, h_pad, w_pad, t_len)
            motion_sq = res_sum = skip = None
            if gpu_dev is not None and chunk_size >= 1:
                try:
                    motion_sq, res_sum, skip = _compute_signals_on_torch_device(
                        frames,
                        scale_mode,
                        h_tok=h_tok,
                        w_tok=w_tok,
                        is_video=is_video,
                        device=gpu_dev,
                        chunk_size=chunk_size,
                    )
                except Exception as exc:
                    if not _is_cuda_oom_error(exc):
                        raise
            if motion_sq is None:
                luma = _extract_luma_frames_from_torch_cpu(frames, scale_mode)
                luma_pad = _pad_luma_for_grid(luma, h_tok, w_tok)
                motion_sq, res_sum, skip = _compute_signals_cpu(luma_pad, is_video=is_video)
            num_frames = t_len
        else:
            luma, orig_h, orig_w = _extract_luma_frames(pixels, is_video=is_video)
            luma_pad = _pad_luma_for_grid(luma, h_tok, w_tok)
            motion_sq, res_sum, skip = _compute_signals_cpu(luma_pad, is_video=is_video)
            num_frames = int(luma.shape[0])

        groups = _build_frame_groups(num_frames, t_tok, temporal_grid)
        tok_m, tok_r = _aggregate_macroblocks_to_tokens(
            motion_sq,
            res_sum,
            skip,
            orig_grid=(t_tok, h_tok, w_tok),
            groups=groups,
        )
        return torch.from_numpy(tok_m), torch.from_numpy(tok_r), (orig_h, orig_w)

    def compute_keep_mask(
        self,
        pixels: Any,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig,
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Return (keep_mask [T_tok, H_tok, W_tok] bool Tensor, optional vlm_keep_mask)."""
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
            raise ValueError(f"orig_grid must have positive dims, got {orig_grid!r}")
        norm_grid = (t_tok, h_tok, w_tok)

        if not config.enabled:
            keep = torch.ones(norm_grid, dtype=torch.bool)
            vlm_keep = keep.clone() if config.select_vlm_vision else None
            return keep, vlm_keep

        norm_tgrid: tuple[int, int | None] | None = None
        if temporal_grid is not None:
            stride_raw, clip_raw = temporal_grid
            if not _is_strict_int(stride_raw) or stride_raw <= 0:
                raise ValueError(f"temporal_grid stride must be positive int, got {stride_raw!r}")
            if clip_raw is not None and (not _is_strict_int(clip_raw) or clip_raw <= 0):
                raise ValueError(f"temporal_grid clip_len must be positive int or None, got {clip_raw!r}")
            norm_tgrid = (stride_raw, clip_raw)

        px_clean = _strip_alpha_if_rgba(pixels)
        if _is_torch_tensor(px_clean):
            if px_clean.dtype == torch.bool:
                raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")
        else:
            px_clean = _to_numpy_array(px_clean, name="pixels")
            if str(px_clean.dtype) == "bool":
                raise ValueError("reference_pixels must be numeric (uint8 or floating-point), not bool")

        cache_key = _build_cond_select_cache_key(
            algo_version=int(self.algo_version),
            pixels=px_clean,
            orig_grid=norm_grid,
            temporal_grid=norm_tgrid,
            config=config,
        )
        cached = _cond_select_cache_get(cache_key)
        if cached is not None:
            return cached

        motion_mag, res_energy, (orig_h, orig_w) = self.compute_token_scores(
            px_clean, norm_grid, temporal_grid=norm_tgrid
        )
        is_image = (t_tok == 1)
        tau_r0 = config.image_tau_r if is_image else config.tau_r
        short_side = REF_IMAGE_SHORT_SIDE if is_image else None
        tau_m, tau_r = rescale_thresholds(
            orig_h, orig_w, tau_m0=config.tau_m, tau_r0=tau_r0, residual_short_side=short_side
        )
        m_np = motion_mag.numpy()
        r_np = res_energy.numpy()
        keep_np = _select_mask_from_scores(
            m_np,
            r_np,
            mode=config.mode,
            tau_m=tau_m,
            tau_r=tau_r,
            target_drop_ratio=config.target_drop_ratio,
            priority_lambda=config.priority_lambda,
        )
        keep = torch.from_numpy(keep_np.copy())
        vlm_keep = None
        if config.select_vlm_vision:
            if is_image:
                vlm_thr = _select_mask_from_scores(
                    m_np,
                    r_np,
                    mode="threshold",
                    tau_m=tau_m,
                    tau_r=tau_r * float(config.vlm_image_tau_scale),
                    target_drop_ratio=None,
                    priority_lambda=config.priority_lambda,
                )
                vlm_keep = keep | torch.from_numpy(vlm_thr.copy())
            else:
                vlm_keep = keep.clone()

        _cond_select_cache_put(cache_key, keep, vlm_keep)
        return keep, vlm_keep


def _pool_2d_to_grid(plane2d, h_tok: int, w_tok: int):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    mh, mw = int(plane2d.shape[0]), int(plane2d.shape[1])
    if (mh, mw) == (h_tok, w_tok):
        return plane2d
    if mh >= h_tok and mw >= w_tok and (mh % h_tok) == 0 and (mw % w_tok) == 0:
        in_dtype = plane2d.dtype
        src = plane2d.to(dtype=torch.float32) if in_dtype in (torch.bool, torch.float16, torch.bfloat16) or not in_dtype.is_floating_point else plane2d
        pooled = F.max_pool2d(
            src.unsqueeze(0).unsqueeze(0),
            kernel_size=(mh // h_tok, mw // w_tok),
            stride=(mh // h_tok, mw // w_tok),
        ).squeeze(0).squeeze(0)
        if in_dtype == torch.bool:
            return pooled > 0.5
        if not in_dtype.is_floating_point:
            return pooled.to(dtype=in_dtype)
        return pooled
    raise ValueError(f"2-D custom_keep_mask shape ({mh}, {mw}) does not match or evenly divide ({h_tok}, {w_tok})")


class CustomMaskProvider:
    """Validates and aligns explicit user masks or continuous float salience maps to target token grids."""

    def align_values(
        self,
        mask: Any,
        orig_grid: tuple[int, int, int],
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Align mask/score map to [T_tok, H_tok, W_tok] without binarizing continuous floats."""
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        orig_count = t_tok * h_tok * w_tok
        if orig_count <= 0:
            raise ValueError(f"orig_grid must have positive product, got {orig_grid!r}")
        if mask is None:
            raise ValueError("custom_keep_mask must not be None")
        if isinstance(mask, str):
            bits = decode_keep_mask_b64(mask, orig_count)
            return torch.tensor(bits, dtype=torch.bool).reshape(t_tok, h_tok, w_tok)

        t = mask if torch.is_tensor(mask) else torch.as_tensor(mask)
        t = t.detach().to(device="cpu")
        if t.numel() == 0:
            raise ValueError("custom_keep_mask must be non-empty")
        if t.dtype.is_floating_point:
            if not bool(torch.isfinite(t).all()):
                raise ValueError("custom_keep_mask contains NaN or Inf")
        elif t.dtype != torch.bool:
            # Strict integer check: only {0, 1}.
            if not bool(((t == 0) | (t == 1)).all()):
                raise ValueError("Integer custom_keep_mask entries must be 0 or 1")

        if t.ndim == 1:
            if int(t.shape[0]) != orig_count:
                raise ValueError(f"1-D custom_keep_mask length {int(t.shape[0])} != orig_count {orig_count}")
            return t.reshape(t_tok, h_tok, w_tok).contiguous()

        if t.ndim == 2:
            plane = _pool_2d_to_grid(t, h_tok, w_tok)
            if t_tok == 1:
                return plane.unsqueeze(0).contiguous()
            return plane.unsqueeze(0).expand(t_tok, h_tok, w_tok).contiguous()

        if t.ndim == 4 and int(t.shape[0]) == 1:
            t = t[0]

        if t.ndim == 3:
            mt, mh, mw = (int(d) for d in t.shape)
            if (mt, mh, mw) == (t_tok, h_tok, w_tok):
                return t.contiguous()
            if t_tok == 1:
                if mt != 1:
                    raise ValueError(f"3-D custom_keep_mask shape {tuple(t.shape)} incompatible with {orig_grid}")
                return _pool_2d_to_grid(t[0], h_tok, w_tok).unsqueeze(0).contiguous()
            # Multi-frame video mask: group pixel frames into t_tok slots using temporal max then pool spatially.
            eff_grid = temporal_grid if temporal_grid is not None else MINIMAX_H3_TEMPORAL_GRID
            if mt != t_tok:
                groups = frame_groups(mt, eff_grid)
                if len(groups) != t_tok:
                    raise ValueError(
                        f"3-D custom_keep_mask frames ({mt}) incompatible with T_tok={t_tok} under {eff_grid}"
                    )
            else:
                groups = [[idx] for idx in range(mt)]
            slots = []
            for f_idxs in groups:
                slot_plane = t[f_idxs].max(dim=0).values if len(f_idxs) > 1 else t[f_idxs[0]]
                slots.append(_pool_2d_to_grid(slot_plane, h_tok, w_tok))
            return torch.stack(slots, dim=0).contiguous()

        raise ValueError(f"custom_keep_mask shape {tuple(t.shape)} incompatible with grid {orig_grid}")

    def materialize_mask(
        self,
        aligned,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig | None = None,
    ):
        """Convert aligned bool / 0-1 / continuous float map into [T_tok, H_tok, W_tok] bool Tensor."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        expected = t_tok * h_tok * w_tok
        if aligned.dtype == torch.bool:
            if not bool(aligned.any()):
                raise ValueError("custom_keep_mask keeps 0 tokens (popcount == 0)")
            return aligned.contiguous()
        if not aligned.dtype.is_floating_point:
            out = (aligned != 0)
            if not bool(out.any()):
                raise ValueError("custom_keep_mask keeps 0 tokens (popcount == 0)")
            return out.contiguous()

        f64 = aligned.reshape(-1).to(dtype=torch.float64).numpy()
        eff_drop = None if config is None else config.target_drop_ratio
        mode = "threshold" if config is None else config.mode
        if mode in ("priority", "hybrid") or eff_drop is not None:
            drop = DEFAULT_DROP_RATIO if eff_drop is None else float(eff_drop)
            target_k = max(1, min(expected, int(round((1.0 - drop) * expected))))
            idx = np.arange(expected, dtype=np.int64)
            order = np.lexsort((idx, -f64))
            keep = np.zeros((expected,), dtype=bool)
            keep[order[:target_k]] = True
            return torch.from_numpy(keep).reshape(t_tok, h_tok, w_tok).contiguous()

        out = aligned > 0.0
        if not bool(out.any()):
            raise ValueError("Floating-point custom_keep_mask has zero positive entries (all-zero mask rejected)")
        return out.contiguous()

    def align_mask(
        self,
        mask: Any,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig | None = None,
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Align explicit mask or float salience map to bool Tensor [T_tok, H_tok, W_tok]."""
        aligned = self.align_values(mask, orig_grid, temporal_grid=temporal_grid)
        return self.materialize_mask(aligned, orig_grid, config=config)


def _split_per_cond_sources(raw_src: Any, num_conds: int, is_video_flags: list[bool], kind_label: str) -> list[Any]:
    """Match user-supplied IMAGE / MASK input to num_conds visual conditions (fail-closed on ambiguity)."""
    if raw_src is None:
        return [None] * num_conds
    if isinstance(raw_src, (list, tuple)):
        if len(raw_src) == num_conds:
            return list(raw_src)
        if len(raw_src) == 1 and num_conds == 1:
            return [raw_src[0]]
        raise ValueError(
            f"qf_cond_select: {kind_label} sequence length {len(raw_src)} != visual condition count {num_conds}"
        )
    if num_conds == 1:
        return [raw_src]
    if hasattr(raw_src, "shape") and len(raw_src.shape) >= 3 and not any(is_video_flags):
        batch = int(raw_src.shape[0])
        if batch == num_conds:
            return [raw_src[i : i + 1] for i in range(num_conds)]
        raise ValueError(
            f"qf_cond_select: {kind_label} batch size {batch} != visual condition count {num_conds}"
        )
    raise ValueError(
        f"qf_cond_select: {num_conds} mixed/multi-frame visual conditions require a per-condition list/tuple of {kind_label}"
    )


def _is_single_audio_tuple(obj: Any) -> bool:
    return (
        isinstance(obj, tuple)
        and len(obj) == 2
        and not isinstance(obj[1], bool)
        and isinstance(obj[1], (int, float))
        and (hasattr(obj[0], "shape") or isinstance(obj[0], (list, tuple)))
    )


def _split_per_audio_cond_sources(raw_src: Any, num_conds: int, kind_label: str) -> list[Any]:
    """Match user-supplied AUDIO / audio MASK input to num_conds audio conditions (fail-closed on ambiguity)."""
    if raw_src is None:
        return [None] * num_conds
    if kind_label == "reference_audio" and _is_single_audio_tuple(raw_src):
        if num_conds == 1:
            return [raw_src]
        raise ValueError(
            f"qf_cond_select: {num_conds} audio conditions require a per-condition list/tuple of {kind_label}"
        )
    if isinstance(raw_src, (list, tuple)):
        if len(raw_src) == num_conds:
            return list(raw_src)
        raise ValueError(
            f"qf_cond_select: {kind_label} sequence length {len(raw_src)} != audio condition count {num_conds}"
        )
    if num_conds == 1:
        return [raw_src]
    raise ValueError(
        f"qf_cond_select: {num_conds} audio conditions require a per-condition list/tuple of {kind_label}"
    )


def _derive_text_keep_plan(
    text_token_tags: Any,
    vlm_masks: list[Any],
    expected_len: int | None,
) -> dict[str, Any] | None:
    """Derive 3-key text_keep_plan for VLM vision spans marked by tag==0 in minimax_token_tags."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if text_token_tags is None or not vlm_masks:
        return None
    tags = text_token_tags.view(-1).tolist() if hasattr(text_token_tags, "view") else list(text_token_tags)
    orig_len = len(tags)
    if orig_len <= 0 or orig_len > MAX_TEXT_KEEP_TOKENS:
        raise ValueError(f"text_token_tags length {orig_len} out of range [1, {MAX_TEXT_KEEP_TOKENS}]")
    if expected_len is not None and orig_len != int(expected_len):
        return None

    ranges = token_tags_to_vision_ranges(tags)
    if not ranges:
        return None

    keep = [True] * orig_len
    for seg_idx, (r_start, r_len) in enumerate(ranges):
        src_mask = vlm_masks[min(seg_idx, len(vlm_masks) - 1)]
        flat = torch.as_tensor(src_mask, dtype=torch.float32).reshape(-1)
        if int(flat.numel()) == r_len:
            seg_keep = [bool(v > 0.5) for v in flat.tolist()]
        else:
            pooled = F.adaptive_max_pool1d(flat.view(1, 1, -1), r_len).view(-1)
            seg_keep = [bool(v > 0.5) for v in pooled.tolist()]
        if not any(seg_keep):
            seg_keep[0] = True
        for offset, flag in enumerate(seg_keep):
            keep[r_start + offset] = flag

    return {
        "orig_len": orig_len,
        "keep_mask_b64": encode_keep_mask_b64(keep),
        "already_compacted": False,
    }


def _make_sdk_config(sdk_sel: Any, cfg: ConditionSelectConfig, *, force_provider: str | None = None):
    cfg_cls = getattr(sdk_sel, "ConditionSelectConfig", None)
    if cfg_cls is None:
        return None
    return cfg_cls(
        enabled=cfg.enabled,
        provider=force_provider or cfg.provider,
        mode=cfg.mode,
        tau_m=cfg.tau_m,
        tau_r=cfg.tau_r,
        image_tau_r=cfg.image_tau_r,
        target_drop_ratio=cfg.target_drop_ratio,
        priority_lambda=cfg.priority_lambda,
        schedule_mode=cfg.schedule_mode,
        dense_tail_steps=cfg.dense_tail_steps,
        select_vlm_vision=cfg.select_vlm_vision,
        vlm_image_tau_scale=cfg.vlm_image_tau_scale,
        max_workers=cfg.max_workers,
    )


def _compute_entry_mask(
    attachment: CondSelectAttachment,
    orig_grid: tuple[int, int, int],
    px_src: Any,
    msk_src: Any,
    *,
    temporal_grid: tuple[int, int | None] | None,
):
    import torch  # noqa: PLC0415

    cfg = attachment.config
    if not cfg.enabled:
        keep_all = torch.ones(orig_grid, dtype=torch.bool)
        return keep_all, (keep_all.clone() if cfg.select_vlm_vision else None)
    sdk_sel, sdk_providers = _resolve_sdk_cond_select()
    use_custom = (cfg.provider == "custom_mask") or (msk_src is not None and px_src is None)
    if use_custom:
        if msk_src is None:
            raise ValueError(
                "qf_cond_select: custom_mask provider requires custom_keep_mask; latent fallback is forbidden"
            )
        cm_provider = CustomMaskProvider()
        aligned_vals = cm_provider.align_values(msk_src, orig_grid, temporal_grid=temporal_grid)
        if sdk_sel is not None and sdk_providers is not None and hasattr(sdk_providers, "CustomMaskProvider"):
            sdk_cfg = _make_sdk_config(sdk_sel, cfg, force_provider="custom_mask")
            if sdk_cfg is not None:
                entry = sdk_providers.CustomMaskProvider().compute_entry(
                    aligned_vals,
                    cond_index=0,
                    orig_grid=orig_grid,
                    config=sdk_cfg,
                    is_video=(int(orig_grid[0]) > 1),
                    temporal_grid=temporal_grid,
                )
                mask_tensor = torch.tensor(entry.keep_mask, dtype=torch.bool).reshape(orig_grid)
                return mask_tensor, mask_tensor
        mask_tensor = cm_provider.materialize_mask(aligned_vals, orig_grid, config=cfg)
        return mask_tensor, mask_tensor

    if px_src is None:
        raise ValueError(
            "qf_cond_select: reference_pixels (IMAGE) or custom_keep_mask (MASK) is required; latent fallback is forbidden"
        )
    if sdk_providers is not None and hasattr(sdk_providers, "NativeMacroblockProvider") and sdk_sel is not None:
        sdk_cfg = _make_sdk_config(sdk_sel, cfg)
        if sdk_cfg is not None:
            sdk_provider = sdk_providers.NativeMacroblockProvider()
            px_sdk = _strip_alpha_if_rgba(px_src)
            t_tok = int(orig_grid[0])
            eff_grid = temporal_grid
            if t_tok > 1 and eff_grid is not None:
                # Only pass strict temporal_grid to SDK when frame count matches its group count;
                # otherwise pass None so non-(5+17n) clips use SDK proportional fallback cleanly.
                luma_shape_t = _peek_frame_count(px_sdk)
                if len(frame_groups(luma_shape_t, eff_grid)) != t_tok:
                    eff_grid = None
            entry = sdk_provider.compute_entry(
                px_sdk,
                cond_index=0,
                orig_grid=orig_grid,
                config=sdk_cfg,
                is_video=(t_tok > 1),
                temporal_grid=eff_grid,
            )
            keep_t = torch.tensor(entry.keep_mask, dtype=torch.bool).reshape(orig_grid)
            vlm_t = (
                torch.tensor(entry.vlm_keep_mask, dtype=torch.bool).reshape(orig_grid)
                if entry.vlm_keep_mask is not None
                else None
            )
            return keep_t, vlm_t

    return NativeMacroblockProvider().compute_keep_mask(px_src, orig_grid, cfg, temporal_grid=temporal_grid)


class _ProvenancePayload:
    """Shared compact CPU uint8 luma [T, H, W, 1] payload with deduplicated alias tracking."""

    __slots__ = ("luma_u8", "nbytes", "ref_keys")

    def __init__(self, luma_u8: Any, nbytes: int):
        self.luma_u8 = luma_u8
        self.nbytes = int(nbytes)
        self.ref_keys: set[int] = set()


class _ProvenanceEntry:
    """Per-tensor provenance binding with monotonic token ABA guard and GC finalizer."""

    __slots__ = ("tid", "token", "ref", "payload", "finalizer")

    def __init__(self, tid: int, token: int, ref: Any, payload: _ProvenancePayload, finalizer: Any):
        self.tid = tid
        self.token = token
        self.ref = ref
        self.payload = payload
        self.finalizer = finalizer


class _LatentProvenanceRegistry:
    """Thread-safe bounded LRU mapping encoded latent tensor identity -> compact provenance payload."""

    def __init__(
        self,
        *,
        max_entries: int | None = None,
        max_entry_bytes: int | None = None,
        max_total_bytes: int | None = None,
    ):
        self._lock = threading.RLock()
        self._entries: OrderedDict[int, _ProvenanceEntry] = OrderedDict()
        self._total_bytes = 0
        self._token_seq = 0
        self._max_entries = max_entries
        self._max_entry_bytes = max_entry_bytes
        self._max_total_bytes = max_total_bytes

    def max_entries(self) -> int:
        return int(_PROVENANCE_MAX_ENTRIES if self._max_entries is None else self._max_entries)

    def max_entry_bytes(self) -> int:
        return int(_PROVENANCE_MAX_ENTRY_BYTES if self._max_entry_bytes is None else self._max_entry_bytes)

    def max_total_bytes(self) -> int:
        return int(_PROVENANCE_MAX_TOTAL_BYTES if self._max_total_bytes is None else self._max_total_bytes)

    def _remove_entry_locked(self, tid: int, *, detach_finalizer: bool) -> None:
        ent = self._entries.pop(tid, None)
        if ent is None:
            return
        ent.payload.ref_keys.discard(tid)
        if not ent.payload.ref_keys:
            self._total_bytes = max(0, self._total_bytes - ent.payload.nbytes)
        if detach_finalizer:
            ent.finalizer.detach()

    def _evict_if_token(self, tid: int, token: int) -> None:
        with self._lock:
            cur = self._entries.get(tid)
            if cur is not None and cur.token == token:
                self._remove_entry_locked(tid, detach_finalizer=False)

    def _enforce_limits_locked(self, protect_tid: int) -> None:
        max_ent = self.max_entries()
        max_tot = self.max_total_bytes()
        while (
            len(self._entries) > max_ent
            or self._total_bytes > max_tot
        ):
            oldest_tid = next(iter(self._entries))
            if oldest_tid == protect_tid:
                break
            self._remove_entry_locked(oldest_tid, detach_finalizer=True)

    def bind_payload(self, tensor: Any, payload: Any) -> bool:
        if tensor is None or payload is None:
            return False
        if payload.nbytes <= 0 or payload.nbytes > self.max_entry_bytes():
            return False
        tid = id(tensor)
        with self._lock:
            cur = self._entries.get(tid)
            if cur is not None:
                if cur.ref() is tensor and cur.payload is payload:
                    self._entries.move_to_end(tid)
                    return True
                self._remove_entry_locked(tid, detach_finalizer=True)
            self._token_seq += 1
            token = self._token_seq
            try:
                ref = weakref.ref(tensor)
                finalizer = weakref.finalize(tensor, self._evict_if_token, tid, token)
            except TypeError:
                return False
            finalizer.atexit = False
            if not payload.ref_keys:
                self._total_bytes += payload.nbytes
            payload.ref_keys.add(tid)
            self._entries[tid] = _ProvenanceEntry(tid, token, ref, payload, finalizer)
            self._entries.move_to_end(tid)
            self._enforce_limits_locked(tid)
            return True

    def lookup_payload(self, tensor: Any) -> _ProvenancePayload | None:
        if tensor is None:
            return None
        tid = id(tensor)
        with self._lock:
            ent = self._entries.get(tid)
            if ent is None:
                return None
            if ent.ref() is not tensor:
                self._remove_entry_locked(tid, detach_finalizer=True)
                return None
            self._entries.move_to_end(tid)
            return ent.payload

    def propagate(self, src: Any, dst: Any) -> None:
        if src is dst:
            return
        if src is None or dst is None:
            return
        with self._lock:
            payload = self.lookup_payload(src)
            if payload is None:
                return
            self.bind_payload(dst, payload)

    def clear(self) -> None:
        with self._lock:
            for tid in list(self._entries.keys()):
                self._remove_entry_locked(tid, detach_finalizer=True)
            self._total_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            live_payloads = {id(ent.payload) for ent in self._entries.values()}
            return {
                "entries": len(self._entries),
                "payloads": len(live_payloads),
                "total_bytes": self._total_bytes,
            }


_PROVENANCE_REGISTRY = _LatentProvenanceRegistry()
_PROVENANCE_HOOK_LOCAL = threading.local()
_PROVENANCE_COND_LIST_CLASSES: dict[type, type] = {}
_PROVENANCE_COND_LIST_LOCK = threading.Lock()


def _extract_compact_luma_u8(pixels: Any):
    """Extract compact CPU uint8 BT.601 luma [T, H, W, 1] with O(1) cap pre-check and <=32 MiB slicing."""
    import torch  # noqa: PLC0415

    if not torch.is_tensor(pixels) or int(pixels.ndim) != 4:
        return None
    t_eff, h_crop, w_crop, c_in = (int(d) for d in pixels.shape)
    if t_eff <= 0 or h_crop <= 0 or w_crop <= 0 or c_in not in (1, 3, 4):
        return None
    nbytes = t_eff * h_crop * w_crop
    if nbytes > _PROVENANCE_MAX_ENTRY_BYTES:
        _log.warning(
            "qf_cond_select: skipping VAE provenance for shape (%d, %d, %d) (%d bytes exceeds %d cap)",
            t_eff, h_crop, w_crop, nbytes, _PROVENANCE_MAX_ENTRY_BYTES,
        )
        return None

    rgb = _strip_alpha_if_rgba(pixels.detach())
    c_rgb = int(rgb.shape[-1])
    if c_rgb not in (1, 3):
        return None
    scale_mode = _prescan_torch_scale_mode(rgb)

    with torch.no_grad():
        if rgb.dtype == torch.uint8 and c_rgb == 1:
            dst = rgb.to(device="cpu", dtype=torch.uint8).contiguous()
            if dst.data_ptr() == rgb.data_ptr():
                dst = dst.clone()
            return dst

        dst = torch.empty((t_eff, h_crop, w_crop, 1), dtype=torch.uint8, device="cpu")
        frame_f32_bytes = max(1, h_crop * w_crop * c_rgb * 4)
        work_dev = rgb.device
        if frame_f32_bytes <= _SLICE_BUDGET_BYTES:
            step_t = max(1, _SLICE_BUDGET_BYTES // frame_f32_bytes)
            for t0 in range(0, t_eff, step_t):
                t1 = min(t_eff, t0 + step_t)
                y = _frames_slice_to_luma_torch(rgb[t0:t1], scale_mode, work_dev)
                dst[t0:t1, :, :, 0].copy_(
                    torch.clamp(torch.round(y), 0.0, 255.0).to(dtype=torch.uint8).cpu(),
                    non_blocking=False,
                )
                del y
        else:
            row_f32_bytes = max(1, w_crop * c_rgb * 4)
            rows_per_chunk = max(1, _SLICE_BUDGET_BYTES // row_f32_bytes)
            for t in range(t_eff):
                frame_slice = rgb[t : t + 1]
                for y0 in range(0, h_crop, rows_per_chunk):
                    y1 = min(h_crop, y0 + rows_per_chunk)
                    y = _frames_slice_to_luma_torch(frame_slice[:, y0:y1, :, :], scale_mode, work_dev)
                    dst[t : t + 1, y0:y1, :, 0].copy_(
                        torch.clamp(torch.round(y), 0.0, 255.0).to(dtype=torch.uint8).cpu(),
                        non_blocking=False,
                    )
                    del y
    return dst


def register_latent_provenance(latent: Any, pixels: Any) -> bool:
    """Register compact CPU uint8 luma provenance for an encoded latent tensor."""
    if latent is None or pixels is None:
        return False
    luma_u8 = _extract_compact_luma_u8(pixels)
    if luma_u8 is None:
        return False
    nbytes = int(luma_u8.numel()) * int(luma_u8.element_size())
    payload = _ProvenancePayload(luma_u8, nbytes)
    return _PROVENANCE_REGISTRY.bind_payload(latent, payload)


def propagate_latent_provenance(src: Any, dst: Any) -> None:
    """Alias provenance from src latent to dst latent without duplicating pixel bytes."""
    if src is dst:
        return
    _PROVENANCE_REGISTRY.propagate(src, dst)


def lookup_latent_provenance(latent: Any) -> Any:
    """Return compact CPU uint8 luma [T, H, W, 1] for latent, or None on miss / stale id."""
    payload = _PROVENANCE_REGISTRY.lookup_payload(latent)
    return None if payload is None else payload.luma_u8


def _clear_latent_provenance() -> None:
    """Clear all entries in the latent provenance registry (test helper)."""
    _PROVENANCE_REGISTRY.clear()


def _provenance_registry_stats() -> dict[str, int]:
    """Return read-only entry/payload/byte statistics for the provenance registry."""
    return _PROVENANCE_REGISTRY.stats()


def _provenance_depth_enter() -> int:
    depth = int(getattr(_PROVENANCE_HOOK_LOCAL, "depth", 0)) + 1
    _PROVENANCE_HOOK_LOCAL.depth = depth
    return depth


def _provenance_depth_exit() -> None:
    depth = int(getattr(_PROVENANCE_HOOK_LOCAL, "depth", 1)) - 1
    _PROVENANCE_HOOK_LOCAL.depth = max(0, depth)


def _record_vae_encode_provenance(vae: Any, pixel_samples: Any, out: Any, *, tiled: bool) -> None:
    try:
        import torch  # noqa: PLC0415

        if getattr(vae, "latent_dim", 2) == 1 or getattr(vae, "extra_1d_channel", None) is not None:
            return
        if not torch.is_tensor(pixel_samples) or not torch.is_tensor(out):
            return
        if int(pixel_samples.ndim) == 3 and int(pixel_samples.shape[0]) == 1 and int(out.ndim) == 4:
            audio_sr = getattr(vae, "audio_sample_rate", None)
            if (
                getattr(vae, "latent_dim", 2) == 2
                and int(out.shape[0]) == 1
                and int(out.shape[2]) == 2
                and audio_sr is not None
            ):
                crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
                cropped_audio = crop_fn(pixel_samples) if callable(crop_fn) else pixel_samples
                if torch.is_tensor(cropped_audio) and int(cropped_audio.ndim) == 3 and int(cropped_audio.shape[0]) == 1:
                    waveform_cl = cropped_audio.movedim(-1, 1)[0]
                    _audio_mod().register_audio_latent_provenance(out, waveform_cl, audio_sr)
            return
        if int(pixel_samples.ndim) != 4 or int(pixel_samples.shape[-1]) not in (1, 3, 4):
            return
        if int(out.ndim) not in (4, 5):
            return
        is_video_vae = (getattr(vae, "latent_dim", 2) == 3) and not bool(getattr(vae, "not_video", False))
        if not is_video_vae and int(pixel_samples.shape[0]) != 1:
            return

        crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
        cropped = crop_fn(pixel_samples) if callable(crop_fn) else pixel_samples
        if not torch.is_tensor(cropped) or int(cropped.ndim) != 4:
            return

        should_trunc = False
        if tiled and is_video_vae and not bool(getattr(vae, "handles_tiling", False)):
            should_trunc = True
        elif is_video_vae and bool(getattr(vae, "truncates_unaligned_video_frames", False)):
            should_trunc = True
        if should_trunc:
            up_r = getattr(vae, "upscale_ratio", None)
            dn_r = getattr(vae, "downscale_ratio", None)
            if isinstance(up_r, (tuple, list)) and isinstance(dn_r, (tuple, list)) and up_r and dn_r:
                if callable(up_r[0]) and callable(dn_r[0]):
                    maximum = int(up_r[0](dn_r[0](int(cropped.shape[0]))))
                    if maximum <= 0:
                        return
                    if maximum < int(cropped.shape[0]):
                        cropped = cropped[:maximum]

        register_latent_provenance(out, cropped)
    except Exception as exc:  # noqa: BLE001
        _log.debug("qf_cond_select: VAE provenance capture skipped: %s", exc)


def install_vae_provenance_hook(vae_cls: Any = None) -> bool:
    """Idempotently wrap VAE.encode and VAE.encode_tiled to capture compact luma provenance."""
    if vae_cls is None:
        import comfy.sd as csd  # noqa: PLC0415

        vae_cls = csd.VAE
    if vae_cls.__dict__.get("_qf_provenance_wrapped", False):
        return False

    orig_encode = vae_cls.encode
    orig_encode_tiled = getattr(vae_cls, "encode_tiled", None)

    def _wrapped_encode(self, pixel_samples, *args, **kwargs):
        depth = _provenance_depth_enter()
        try:
            out = orig_encode(self, pixel_samples, *args, **kwargs)
            if depth == 1:
                _record_vae_encode_provenance(self, pixel_samples, out, tiled=False)
            return out
        finally:
            _provenance_depth_exit()

    vae_cls._qf_orig_encode = orig_encode
    vae_cls.encode = _wrapped_encode

    if orig_encode_tiled is not None:
        def _wrapped_encode_tiled(self, pixel_samples, *args, **kwargs):
            depth = _provenance_depth_enter()
            try:
                out = orig_encode_tiled(self, pixel_samples, *args, **kwargs)
                if depth == 1:
                    _record_vae_encode_provenance(self, pixel_samples, out, tiled=True)
                return out
            finally:
                _provenance_depth_exit()

        vae_cls._qf_orig_encode_tiled = orig_encode_tiled
        vae_cls.encode_tiled = _wrapped_encode_tiled

    vae_cls._qf_provenance_wrapped = True
    return True


def uninstall_vae_provenance_hook(vae_cls: Any = None) -> bool:
    """Restore original VAE.encode and VAE.encode_tiled methods (test helper)."""
    if vae_cls is None:
        import comfy.sd as csd  # noqa: PLC0415

        vae_cls = csd.VAE
    if not vae_cls.__dict__.get("_qf_provenance_wrapped", False):
        return False
    orig_encode = vae_cls.__dict__.get("_qf_orig_encode")
    orig_encode_tiled = vae_cls.__dict__.get("_qf_orig_encode_tiled")
    if orig_encode is not None:
        vae_cls.encode = orig_encode
    if orig_encode_tiled is not None:
        vae_cls.encode_tiled = orig_encode_tiled
    delattr(vae_cls, "_qf_provenance_wrapped")
    if "_qf_orig_encode" in vae_cls.__dict__:
        delattr(vae_cls, "_qf_orig_encode")
    if "_qf_orig_encode_tiled" in vae_cls.__dict__:
        delattr(vae_cls, "_qf_orig_encode_tiled")
    return True


def _get_provenance_cond_list_class(base_cls: type) -> type:
    with _PROVENANCE_COND_LIST_LOCK:
        sub = _PROVENANCE_COND_LIST_CLASSES.get(base_cls)
        if sub is not None:
            return sub

        class _QFProvenanceCONDList(base_cls):
            _qf_provenance_cond_list_tag = "provenance"

            def process_cond(self, batch_size, **kwargs):
                res = super().process_cond(batch_size, **kwargs)
                res_cond = getattr(res, "cond", None)
                if isinstance(res_cond, (list, tuple)) and len(res_cond) == len(self.cond):
                    for src, dst in zip(self.cond, res_cond):
                        propagate_latent_provenance(src, dst)
                return res

            def concat(self, others):
                out = super().concat(others)
                if not others:
                    if isinstance(out, (list, tuple)) and len(out) == len(self.cond):
                        for src, dst in zip(self.cond, out):
                            propagate_latent_provenance(src, dst)
                    return out
                if not isinstance(out, (list, tuple)):
                    return out
                import torch  # noqa: PLC0415

                branches = [self, *others]
                for idx, dst in enumerate(out):
                    payloads = []
                    for br in branches:
                        bcond = getattr(br, "cond", None)
                        if isinstance(bcond, (list, tuple)) and idx < len(bcond):
                            payloads.append(_PROVENANCE_REGISTRY.lookup_payload(bcond[idx]))
                        else:
                            payloads.append(None)
                    if any(p is None for p in payloads):
                        if any(p is not None for p in payloads):
                            _log.warning(
                                "qf_cond_select: CFG ref_latents[%d] provenance missing on one or more branches; "
                                "keeping full reference tokens for this slot.",
                                idx,
                            )
                        continue
                    p0 = payloads[0]
                    if all(p is p0 for p in payloads[1:]):
                        _PROVENANCE_REGISTRY.bind_payload(dst, p0)
                        continue
                    matched = True
                    for p in payloads[1:]:
                        if tuple(p.luma_u8.shape) != tuple(p0.luma_u8.shape) or not bool(
                            torch.equal(p.luma_u8, p0.luma_u8)
                        ):
                            matched = False
                            break
                    if matched:
                        _PROVENANCE_REGISTRY.bind_payload(dst, p0)
                    else:
                        _log.warning(
                            "qf_cond_select: CFG ref_latents[%d] provenance differs across branches; "
                            "keeping full reference tokens for this slot.",
                            idx,
                        )
                return out

        _QFProvenanceCONDList.__name__ = f"_QFProvenance{base_cls.__name__}"
        _PROVENANCE_COND_LIST_CLASSES[base_cls] = _QFProvenanceCONDList
        return _QFProvenanceCONDList


def wrap_provenance_cond_list(cond_list: Any) -> Any:
    """Wrap a ComfyUI CONDList so process_cond and concat propagate latent provenance."""
    if cond_list is None or not hasattr(cond_list, "cond"):
        return cond_list
    if getattr(cond_list, "_qf_provenance_cond_list_tag", None) == "provenance":
        return cond_list
    sub_cls = _get_provenance_cond_list_class(type(cond_list))
    return sub_cls(cond_list.cond)


def resolve_loader_h3_schedule(num_steps: int | None, last_sigma: float | None) -> tuple[str, int]:
    """Choose optimal (schedule_mode, dense_tail_steps) for H3 video Loader refs_speedup."""
    if last_sigma is not None and float(last_sigma) > _TERMINAL_SIGMA_EPS:
        return ("static", 0)
    n = int(num_steps or 0)
    if n >= _H3_LOADER_TAIL2_MIN_STEPS:
        return ("prefix_sparse_tail_full", 2)
    if n >= _H3_LOADER_TAIL1_MIN_STEPS:
        return ("prefix_sparse_tail_full", 1)
    return ("static", 0)


def build_loader_default_attachment(
    *,
    is_video_model: bool,
    num_steps: int | None = None,
    last_sigma: float | None = None,
    supports_audio: bool | None = None,
) -> CondSelectAttachment:
    """Synthesize Loader refs_speedup=True default attachment using VAE provenance auto-binding."""
    sched_mode, dts = (
        resolve_loader_h3_schedule(num_steps, last_sigma) if is_video_model else ("static", 0)
    )
    enable_audio = bool(is_video_model) if supports_audio is None else bool(supports_audio)
    audio_cfg = _audio_mod().AudioSelectConfig(enabled=True) if enable_audio else None
    cfg = ConditionSelectConfig(
        enabled=True,
        provider="native_mb",
        mode="threshold",
        tau_m=DEFAULT_TAU_M,
        tau_r=DEFAULT_IMAGE_TAU_R,
        image_tau_r=DEFAULT_IMAGE_TAU_R,
        target_drop_ratio=None,
        schedule_mode=sched_mode,
        dense_tail_steps=dts,
        select_vlm_vision=False,
        audio=audio_cfg,
    )
    return CondSelectAttachment(config=cfg, auto_bind=True)


def build_cond_select_schedule_dict(cfg: ConditionSelectConfig) -> dict[str, Any] | None:
    """Return engine wire cond_select_schedule dict when non-default, else None."""
    if cfg.schedule_mode == "static" and cfg.dense_tail_steps == 0:
        return None
    return {
        "mode": cfg.schedule_mode,
        "dense_tail_steps": int(cfg.dense_tail_steps),
    }


def build_av_cond_select_plan(
    attachment: CondSelectAttachment | None,
    conds: list[dict[str, Any]],
    *,
    patch_hw: tuple[int, int],
    temporal_grid: tuple[int, int | None] | None = MINIMAX_H3_TEMPORAL_GRID,
    text_token_tags: Any = None,
    allow_text_select: bool = True,
    expected_text_len: int | None = None,
    visual_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    audio_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    engine_supports_audio: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Populate keep_mask_b64 / audio_keep_mask_b64 onto av_conds and return (text_keep_plan, cond_select_schedule)."""
    if attachment is None or not attachment.config.enabled:
        return None, None
    cfg = attachment.config
    visual_indices = [
        idx for idx, c in enumerate(conds)
        if isinstance(c, dict) and c.get("kind") != "audio" and "latent_dims" in c
    ]
    audio_indices = [
        idx for idx, c in enumerate(conds)
        if isinstance(c, dict) and c.get("kind") in ("audio", "video_audio") and "audio_latent_dims" in c
    ]
    has_visual_inputs = (attachment.reference_pixels is not None) or (attachment.custom_keep_mask is not None)
    has_audio_inputs = (attachment.reference_audio is not None) or (attachment.custom_audio_keep_mask is not None)

    vlm_masks: list[Any] = []
    any_visual_masked = False
    visual_masked_indices: list[int] = []
    total_ref_tokens = 0
    total_kept_tokens = 0
    if visual_indices:
        if attachment.auto_bind or has_visual_inputs or not has_audio_inputs:
            ph, pw = int(patch_hw[0]), int(patch_hw[1])
            if attachment.auto_bind:
                orig_list = list(visual_orig_latents or ())
                px_sources = [
                    lookup_latent_provenance(orig_list[pos]) if pos < len(orig_list) else None
                    for pos in range(len(visual_indices))
                ]
                msk_sources = [None] * len(visual_indices)
            else:
                is_videos = [int(conds[idx]["latent_dims"][2]) > 1 for idx in visual_indices]
                px_sources = _split_per_cond_sources(attachment.reference_pixels, len(visual_indices), is_videos, "reference_pixels")
                msk_sources = _split_per_cond_sources(attachment.custom_keep_mask, len(visual_indices), is_videos, "custom_keep_mask")
            for pos, cond_idx in enumerate(visual_indices):
                if attachment.auto_bind and px_sources[pos] is None:
                    _log.warning(
                        "qf_cond_select: refs_speedup could not find VAE pixel provenance for av_conds[%d]; "
                        "keeping full reference tokens for this item.",
                        cond_idx,
                    )
                    continue
                dims = conds[cond_idx]["latent_dims"]
                t_tok = int(dims[2])
                h_tok = int(dims[3]) // ph
                w_tok = int(dims[4]) // pw
                orig_grid = (t_tok, h_tok, w_tok)
                orig_count = t_tok * h_tok * w_tok
                if orig_count <= 0 or orig_count > MAX_COND_KEEP_TOKENS:
                    raise ValueError(f"av_conds[{cond_idx}] token count {orig_count} out of bounds")
                t_grid = IMAGE_TEMPORAL_GRID if t_tok == 1 else temporal_grid
                keep_mask, vlm_mask = _compute_entry_mask(
                    attachment, orig_grid, px_sources[pos], msk_sources[pos], temporal_grid=t_grid
                )
                conds[cond_idx]["keep_mask_b64"] = encode_keep_mask_b64(keep_mask)
                any_visual_masked = True
                visual_masked_indices.append(cond_idx)
                total_ref_tokens += orig_count
                total_kept_tokens += int(keep_mask.sum().item())
                if vlm_mask is not None:
                    vlm_masks.append(vlm_mask)
    elif cfg.provider == "custom_mask" and attachment.custom_keep_mask is None and attachment.custom_audio_keep_mask is None:
        raise ValueError("qf_cond_select: custom_mask provider requires custom_keep_mask or custom_audio_keep_mask (MASK); latent fallback is forbidden")

    any_audio_masked = False
    audio_masked_indices: list[int] = []
    audio_cfg = cfg.audio
    if audio_indices and audio_cfg is not None and audio_cfg.enabled:
        if attachment.auto_bind:
            if not engine_supports_audio:
                _warn_audio_cond_select_unsupported_once()
            else:
                audio_mod = _audio_mod()
                aorig_list = list(audio_orig_latents or ())
                for pos, cond_idx in enumerate(audio_indices):
                    orig_alat = aorig_list[pos] if pos < len(aorig_list) else None
                    prov_pair = (
                        audio_mod.lookup_audio_latent_provenance(orig_alat)
                        if orig_alat is not None
                        else None
                    )
                    if prov_pair is None:
                        _log.warning(
                            "qf_cond_select: refs_speedup could not find audio VAE provenance for av_conds[%d]; "
                            "keeping full reference audio for this item.",
                            cond_idx,
                        )
                        continue
                    adims = conds[cond_idx]["audio_latent_dims"]
                    if len(adims) != 4:
                        continue
                    ta = int(adims[3])
                    if ta <= 0 or ta > MAX_COND_KEEP_TOKENS:
                        raise ValueError(f"av_conds[{cond_idx}] audio frame count {ta} out of bounds")
                    keep_audio = audio_mod.compute_audio_entry_mask(attachment, ta, prov_pair, None)
                    conds[cond_idx]["audio_keep_mask_b64"] = encode_keep_mask_b64(keep_audio)
                    any_audio_masked = True
                    audio_masked_indices.append(cond_idx)
                    total_ref_tokens += ta
                    total_kept_tokens += int(keep_audio.sum().item())
        elif has_audio_inputs:
            audio_mod = _audio_mod()
            aud_sources = _split_per_audio_cond_sources(
                attachment.reference_audio, len(audio_indices), "reference_audio"
            )
            amsk_sources = _split_per_audio_cond_sources(
                attachment.custom_audio_keep_mask, len(audio_indices), "custom_audio_keep_mask"
            )
            for pos, cond_idx in enumerate(audio_indices):
                adims = conds[cond_idx]["audio_latent_dims"]
                if len(adims) != 4:
                    raise ValueError(f"av_conds[{cond_idx}] audio_latent_dims must be 4-D, got {adims!r}")
                ta = int(adims[3])
                if ta <= 0 or ta > MAX_COND_KEEP_TOKENS:
                    raise ValueError(f"av_conds[{cond_idx}] audio frame count {ta} out of bounds")
                keep_audio = audio_mod.compute_audio_entry_mask(
                    attachment, ta, aud_sources[pos], amsk_sources[pos]
                )
                conds[cond_idx]["audio_keep_mask_b64"] = encode_keep_mask_b64(keep_audio)
                any_audio_masked = True
                audio_masked_indices.append(cond_idx)
                total_ref_tokens += ta
                total_kept_tokens += int(keep_audio.sum().item())

    text_plan = None
    if cfg.select_vlm_vision and allow_text_select and text_token_tags is not None and vlm_masks:
        text_plan = _derive_text_keep_plan(text_token_tags, vlm_masks, expected_text_len)
    if not any_visual_masked and not any_audio_masked and text_plan is None:
        return None, None
    if attachment.auto_bind and text_plan is None and total_ref_tokens > 0:
        dropped_tokens = total_ref_tokens - total_kept_tokens
        if dropped_tokens <= 0 or (dropped_tokens / float(total_ref_tokens)) < _AUTO_BIND_MIN_DROP_FRAC:
            for cond_idx in visual_masked_indices:
                conds[cond_idx].pop("keep_mask_b64", None)
            for cond_idx in audio_masked_indices:
                conds[cond_idx].pop("audio_keep_mask_b64", None)
            return None, None
    sched = build_cond_select_schedule_dict(cfg)
    return text_plan, sched


def apply_h3_av_cond_select(
    opts: dict[str, Any],
    *,
    attachment: CondSelectAttachment | None,
    conds: list[dict[str, Any]],
    patch_hw: tuple[int, int],
    temporal_grid: tuple[int, int | None] | None,
    text_token_tags: Any,
    min_ctx_seq: int | None,
    max_ctx_seq: int,
    warn_mismatch_fn: Any = None,
    visual_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    audio_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    engine_supports_audio: bool = True,
) -> None:
    """Shared session-begin wiring populating keep_mask_b64, audio_keep_mask_b64, text_keep_plan, and cond_select_schedule."""
    if attachment is None or not attachment.config.enabled:
        return
    allow_text_select = min_ctx_seq is None or int(min_ctx_seq) == int(max_ctx_seq)
    if not allow_text_select and attachment.config.select_vlm_vision and callable(warn_mismatch_fn):
        warn_mismatch_fn(min_ctx_seq, max_ctx_seq)
    text_plan, sched = build_av_cond_select_plan(
        attachment,
        conds,
        patch_hw=patch_hw,
        temporal_grid=temporal_grid,
        text_token_tags=text_token_tags,
        allow_text_select=allow_text_select,
        expected_text_len=max_ctx_seq,
        visual_orig_latents=visual_orig_latents,
        audio_orig_latents=audio_orig_latents,
        engine_supports_audio=engine_supports_audio,
    )
    if text_plan is not None:
        opts["text_keep_plan"] = text_plan
    if sched is not None:
        opts["cond_select_schedule"] = sched


def build_step_ref_select_plan(
    attachment: CondSelectAttachment | None,
    ref_latents: list[Any] | tuple[Any, ...],
    *,
    ref_patch_size: int = 1,
    patch_hw: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any] | None] | None, dict[str, Any] | None]:
    """Build step_ref_keep_masks and cond_select_schedule for step-ref models."""
    if attachment is None or not attachment.config.enabled:
        return None, None
    cfg = attachment.config
    if cfg.provider == "custom_mask" and attachment.custom_keep_mask is None:
        raise ValueError(
            "qf_cond_select: custom_mask provider requires custom_keep_mask (MASK); latent fallback is forbidden"
        )
    if patch_hw is not None:
        ph, pw = int(patch_hw[0]), int(patch_hw[1])
    else:
        ps = int(ref_patch_size)
        ph, pw = ps, ps
    if ph <= 0 or pw <= 0:
        raise ValueError(f"qf_cond_select: ref_patch_size/patch_hw must be positive, got ({ph}, {pw})")
    refs = list(ref_latents or ())
    if not refs:
        return None, None
    n_refs = len(refs)
    if attachment.auto_bind:
        px_sources = [lookup_latent_provenance(ref) for ref in refs]
        msk_sources = [None] * n_refs
    else:
        is_videos = [False] * n_refs
        px_sources = _split_per_cond_sources(attachment.reference_pixels, n_refs, is_videos, "reference_pixels")
        msk_sources = _split_per_cond_sources(attachment.custom_keep_mask, n_refs, is_videos, "custom_keep_mask")

    out_masks: list[dict[str, Any] | None] = []
    any_masked = False
    for idx, ref in enumerate(refs):
        if attachment.auto_bind and px_sources[idx] is None:
            _log.warning(
                "qf_cond_select: refs_speedup could not find VAE pixel provenance for ref_latents[%d]; "
                "keeping full reference tokens for this slot.",
                idx,
            )
            out_masks.append(None)
            continue
        rh, rw = int(ref.shape[-2]), int(ref.shape[-1])
        th = (rh + ph - 1) // ph
        tw = (rw + pw - 1) // pw
        orig_tokens = th * tw
        if orig_tokens <= 0 or orig_tokens > MAX_STEP_REF_MASK_TOKENS:
            raise ValueError(
                f"step_ref_keep_masks[{idx}] token count {orig_tokens} exceeds cap {MAX_STEP_REF_MASK_TOKENS}"
            )
        keep_mask, _ = _compute_entry_mask(
            attachment, (1, th, tw), px_sources[idx], msk_sources[idx], temporal_grid=IMAGE_TEMPORAL_GRID
        )
        out_masks.append({"orig_tokens": orig_tokens, "keep_mask_b64": encode_keep_mask_b64(keep_mask)})
        any_masked = True
    if not any_masked:
        return None, None
    return out_masks, build_cond_select_schedule_dict(cfg)


def build_step_ref_session_opts(
    attachment: CondSelectAttachment | None,
    ref_latents: list[Any] | tuple[Any, ...] | None,
    *,
    ref_patch_size: int = 1,
    patch_hw: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build session-options dict fragment for step-ref models."""
    if attachment is None or not attachment.config.enabled:
        return {}
    masks, sched = build_step_ref_select_plan(
        attachment, ref_latents or (), ref_patch_size=ref_patch_size, patch_hw=patch_hw
    )
    extra: dict[str, Any] = {}
    if masks is not None:
        extra["step_ref_keep_masks"] = masks
    if sched is not None:
        extra["cond_select_schedule"] = sched
    return extra


class QuantFuncConditionSelect:
    """Configure reference-condition selection for supported multi-reference QuantFunc models."""

    @classmethod
    def INPUT_TYPES(cls):
        audio_mod = _audio_mod()
        optional: dict[str, Any] = {
            "provider": (
                list(VALID_PROVIDERS),
                {
                    "default": "native_mb",
                    "tooltip": "Source used to choose kept reference entries: native_mb analyzes pixels and audio; custom_mask uses explicit MASK inputs.",
                },
            ),
            "reference_pixels": (
                "IMAGE",
                {
                    "tooltip": "Pixel frames of the reference image or video used to score salience.",
                },
            ),
            "custom_keep_mask": (
                "MASK",
                {
                    "tooltip": "Explicit binary keep mask choosing which reference regions to keep.",
                },
            ),
            "reference_audio": (
                "AUDIO",
                {
                    "tooltip": "Reference audio waveform used to score active speech and sound segments on MiniMax-H3.",
                },
            ),
            "custom_audio_keep_mask": (
                "MASK",
                {
                    "tooltip": "Explicit 1-D audio keep mask choosing which reference audio frames to keep on MiniMax-H3.",
                },
            ),
        }
        for slot_idx in range(2, MAX_REF_SLOTS + 1):
            optional[f"reference_pixels_{slot_idx}"] = (
                "IMAGE",
                {
                    "tooltip": f"Optional reference image or video #{slot_idx} when multiple visual conditions are wired.",
                },
            )
        for slot_idx in range(2, MAX_REF_SLOTS + 1):
            optional[f"custom_keep_mask_{slot_idx}"] = (
                "MASK",
                {
                    "tooltip": f"Optional explicit binary keep mask #{slot_idx} for multi-reference conditions.",
                },
            )
        for slot_idx in range(2, MAX_REF_SLOTS + 1):
            optional[f"reference_audio_{slot_idx}"] = (
                "AUDIO",
                {
                    "tooltip": f"Optional reference audio #{slot_idx} when multiple audio conditions are wired on MiniMax-H3.",
                },
            )
        for slot_idx in range(2, MAX_REF_SLOTS + 1):
            optional[f"custom_audio_keep_mask_{slot_idx}"] = (
                "MASK",
                {
                    "tooltip": f"Optional explicit audio keep mask #{slot_idx} for multi-reference audio conditions on MiniMax-H3.",
                },
            )
        optional["audio_mode"] = (
            list(VALID_MODES),
            {
                "default": audio_mod.DEFAULT_AUDIO_MODE,
                "tooltip": "Audio frame selection strategy: threshold, priority (conservative cap), or hybrid.",
            },
        )
        optional["audio_residual_threshold"] = (
            "FLOAT",
            {
                "default": audio_mod.DEFAULT_AUDIO_TAU_R,
                "min": audio_mod.AUDIO_TAU_R_MIN,
                "max": audio_mod.AUDIO_TAU_R_MAX,
                "step": 0.05,
                "tooltip": "Spectral change threshold above which reference audio frames are preserved.",
            },
        )
        optional["audio_max_drop_ratio"] = (
            "FLOAT",
            {
                "default": audio_mod.DEFAULT_AUDIO_MAX_DROP_RATIO,
                "min": 0.0,
                "max": audio_mod.MAX_AUDIO_DROP_RATIO,
                "step": 0.01,
                "tooltip": "Conservative upper cap on dropped reference audio frames (default 0.35 preserves at least 65%).",
            },
        )
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable or disable reference condition selection on this model branch.",
                    },
                ),
                "mode": (
                    list(VALID_MODES),
                    {
                        "default": "threshold",
                        "tooltip": "Selection strategy: threshold, priority (target fraction), or hybrid.",
                    },
                ),
                "target_drop_ratio": (
                    "FLOAT",
                    {
                        "default": DEFAULT_DROP_RATIO,
                        "min": 0.0,
                        "max": UI_MAX_DROP_RATIO,
                        "step": 0.01,
                        "tooltip": "Target fraction of reference entries to drop in priority or hybrid mode.",
                    },
                ),
                "residual_threshold": (
                    "FLOAT",
                    {
                        "default": DEFAULT_IMAGE_TAU_R,
                        "min": TAU_R_MIN,
                        "max": TAU_R_MAX,
                        "step": 0.05,
                        "tooltip": "Spatial detail threshold above which reference regions are preserved.",
                    },
                ),
                "motion_threshold": (
                    "FLOAT",
                    {
                        "default": DEFAULT_TAU_M,
                        "min": TAU_M_MIN,
                        "max": TAU_M_MAX,
                        "step": 0.1,
                        "tooltip": "Motion threshold above which moving reference video regions are preserved.",
                    },
                ),
                "schedule": (
                    list(VALID_SCHEDULES),
                    {
                        "default": "static",
                        "tooltip": "Static keeps one reference selection across the run; the adaptive mode restores full references near the end.",
                    },
                ),
                "dense_tail_steps": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": UI_MAX_DENSE_TAIL_STEPS,
                        "step": 1,
                        "tooltip": "Number of final passes that use full references under the adaptive schedule.",
                    },
                ),
                "select_vlm_vision": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Also filter low-salience prompt vision entries when the prompt carries vision spans.",
                    },
                ),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "QuantFunc/Acceleration"
    DESCRIPTION = (
        "Selects high-salience reference condition entries before generation on MiniMax-H3, "
        "MiniMax-H3-Image, Qwen-Image-2.1, MOSS-Image, Qwen-Image, FLUX.2, FLUX.3, "
        "Ideogram 4.6 dev, Z-Image, and FIBO 2.0 models using reference pixels or an explicit mask."
    )

    def apply(
        self,
        model,
        enabled=True,
        mode="threshold",
        target_drop_ratio=DEFAULT_DROP_RATIO,
        residual_threshold=DEFAULT_IMAGE_TAU_R,
        motion_threshold=DEFAULT_TAU_M,
        schedule="static",
        dense_tail_steps=0,
        select_vlm_vision=False,
        provider="native_mb",
        reference_pixels=None,
        custom_keep_mask=None,
        reference_audio=None,
        custom_audio_keep_mask=None,
        audio_mode="threshold",
        audio_residual_threshold=0.65,
        audio_max_drop_ratio=0.35,
        **kwargs,
    ):
        unknown_kwargs = sorted(k for k in kwargs if k not in _ALLOWED_EXTRA_SLOT_KWARGS)
        if unknown_kwargs:
            raise ValueError(
                f"QuantFuncConditionSelect: unexpected input slot(s) {unknown_kwargs!r} "
                f"(allowed extra slots: reference_pixels_2..{MAX_REF_SLOTS}, custom_keep_mask_2..{MAX_REF_SLOTS}, "
                f"reference_audio_2..{MAX_REF_SLOTS}, custom_audio_keep_mask_2..{MAX_REF_SLOTS})."
            )
        inner = getattr(model, "model", None)
        if inner is None or not getattr(inner, "_SUPPORTS_COND_SELECT", False):
            tag = getattr(inner, "_TAG", type(inner).__name__ if inner is not None else type(model).__name__)
            raise RuntimeError(
                f"QuantFuncConditionSelect: model '{tag}' does not support reference condition selection "
                "(supported: MiniMax-H3, MiniMax-H3-Image, Qwen-Image-2.1, MOSS-Image, Qwen-Image, "
                "FLUX.2, FLUX.3, Ideogram 4.6 dev, Z-Image, FIBO 2.0)."
            )
        if not isinstance(enabled, bool):
            raise ValueError(f"QuantFuncConditionSelect: enabled must be a boolean, got {enabled!r}")
        px_list = [
            p for p in (reference_pixels, *(kwargs.get(name) for name in _REF_PIXEL_SLOT_NAMES[1:]))
            if p is not None
        ]
        msk_list = [
            m for m in (custom_keep_mask, *(kwargs.get(name) for name in _CUSTOM_MASK_SLOT_NAMES[1:]))
            if m is not None
        ]
        aud_list = [
            a for a in (reference_audio, *(kwargs.get(name) for name in _REF_AUDIO_SLOT_NAMES[1:]))
            if a is not None
        ]
        amsk_list = [
            m for m in (custom_audio_keep_mask, *(kwargs.get(name) for name in _CUSTOM_AUDIO_MASK_SLOT_NAMES[1:]))
            if m is not None
        ]
        merged_px = None if not px_list else (px_list[0] if len(px_list) == 1 else px_list)
        merged_msk = None if not msk_list else (msk_list[0] if len(msk_list) == 1 else msk_list)
        merged_aud = None if not aud_list else (aud_list[0] if len(aud_list) == 1 else aud_list)
        merged_amsk = None if not amsk_list else (amsk_list[0] if len(amsk_list) == 1 else amsk_list)
        supports_audio = bool(getattr(inner, "_SUPPORTS_AUDIO_COND_SELECT", False))
        has_audio_inputs = (merged_aud is not None) or (merged_amsk is not None)
        if enabled and has_audio_inputs and not supports_audio:
            tag = getattr(inner, "_TAG", type(inner).__name__)
            raise RuntimeError(
                f"QuantFuncConditionSelect: model '{tag}' does not support audio reference condition selection "
                "(remove reference_audio / custom_audio_keep_mask inputs)."
            )
        if enabled and provider == "custom_mask" and merged_msk is None and merged_amsk is None:
            raise ValueError(
                "QuantFuncConditionSelect: provider='custom_mask' requires custom_keep_mask or custom_audio_keep_mask (MASK); "
                "latent fallback is not allowed."
            )

        audio_cfg = None
        if enabled and supports_audio and not (provider == "custom_mask" and merged_amsk is None):
            audio_mod = _audio_mod()
            audio_eff_drop = None if audio_mode == "threshold" else float(audio_max_drop_ratio)
            audio_cfg = audio_mod.AudioSelectConfig(
                enabled=True,
                mode=audio_mode,
                tau_r=float(audio_residual_threshold),
                max_drop_ratio=float(audio_max_drop_ratio),
                target_drop_ratio=audio_eff_drop,
            )

        eff_drop = None if mode == "threshold" else float(target_drop_ratio)
        cfg = ConditionSelectConfig(
            enabled=enabled,
            provider=provider,
            mode=mode,
            tau_m=float(motion_threshold),
            tau_r=float(residual_threshold),
            image_tau_r=float(residual_threshold),
            target_drop_ratio=eff_drop,
            schedule_mode=schedule,
            dense_tail_steps=int(dense_tail_steps),
            select_vlm_vision=bool(select_vlm_vision),
            audio=audio_cfg,
        )
        attachment = CondSelectAttachment(
            config=cfg,
            reference_pixels=merged_px if enabled else None,
            custom_keep_mask=merged_msk if enabled else None,
            reference_audio=merged_aud if enabled else None,
            custom_audio_keep_mask=merged_amsk if enabled else None,
        )

        from . import qf_modelpatcher as qfmp  # noqa: PLC0415

        rebuild = qfmp.rebuild_of(model)
        if rebuild is not None:
            rebuilt = rebuild(qfmp.lora_stack_of(model))
            cloned = rebuilt.adopt_comfy_state_from(model)
            cloned.model._cond_select_options = attachment
        else:
            cloned = model.clone()

        opts_copy = dict(getattr(cloned, "model_options", {}) or {})
        to_copy = dict(opts_copy.get("transformer_options") or {})
        to_copy["qf_cond_select"] = attachment
        opts_copy["transformer_options"] = to_copy
        cloned.model_options = opts_copy
        return (cloned,)
