"""Clean-room reference condition selection core and ComfyUI QuantFuncConditionSelect node.

Module top-level is pure Python stdlib; numpy / torch / optional SDK modules are
imported lazily inside functions. Zero external media encoder processes and zero
latent fallback: only real pixel frames or explicit masks are accepted.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import math
from typing import Any

LOCAL_NATIVE_MB_ALGO_VERSION = 1
NATIVE_MB_ALGO_VERSION = LOCAL_NATIVE_MB_ALGO_VERSION

MAX_COND_KEEP_TOKENS = 262144
MAX_TEXT_KEEP_TOKENS = 65536
MAX_STEP_REF_MASK_TOKENS = 65536
MAX_DENSE_TAIL_STEPS = 1024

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

_DCT_8X8_NP = None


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


@dataclass(frozen=True)
class CondSelectAttachment:
    """Immutable per-model condition selection state attached by QuantFuncConditionSelect."""

    config: ConditionSelectConfig
    reference_pixels: Any = None
    custom_keep_mask: Any = None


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


def _strip_alpha_if_rgba(pixels: Any):
    """Drop alpha channel on 4-channel RGBA image/video arrays without modifying 1/3-channel inputs."""
    import numpy as np  # noqa: PLC0415

    if pixels is None:
        return None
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


def _dct8_matrix():
    import numpy as np  # noqa: PLC0415

    global _DCT_8X8_NP
    if _DCT_8X8_NP is None:
        n = DCT_BLOCK_SIZE
        c = np.zeros((n, n), dtype=np.float32)
        for u in range(n):
            alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
            for x in range(n):
                c[u, x] = alpha * math.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * n))
        _DCT_8X8_NP = c
    return _DCT_8X8_NP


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


def _pad_luma_for_grid(luma, h_tok: int, w_tok: int):
    import numpy as np  # noqa: PLC0415

    _, h, w = luma.shape
    target_h = ((h + MB_SIZE - 1) // MB_SIZE) * MB_SIZE
    target_w = ((w + MB_SIZE - 1) // MB_SIZE) * MB_SIZE
    if h_tok * 2 * MB_SIZE >= h and (h_tok * 2 * MB_SIZE - h) < 2 * MB_SIZE:
        target_h = h_tok * 2 * MB_SIZE
    if w_tok * 2 * MB_SIZE >= w and (w_tok * 2 * MB_SIZE - w) < 2 * MB_SIZE:
        target_w = w_tok * 2 * MB_SIZE

    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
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


def _extract_shifted_blocks(ref_padded, pad: int, dy, dx, mb_h: int, mb_w: int, block_size: int):
    import numpy as np  # noqa: PLC0415

    base_y = (np.arange(mb_h, dtype=np.int32) * block_size + pad)[:, None] + dy
    base_x = (np.arange(mb_w, dtype=np.int32) * block_size + pad)[None, :] + dx
    offs = np.arange(block_size, dtype=np.int32)
    yy = base_y[:, :, None, None] + offs[None, None, :, None]
    xx = base_x[:, :, None, None] + offs[None, None, None, :]
    return ref_padded[yy, xx]


def _compute_inter_macroblock_signals(cur_frame, ref_frame, *, skip_sad: float, intra_deadzone: float):
    import numpy as np  # noqa: PLC0415

    h, w = int(cur_frame.shape[0]), int(cur_frame.shape[1])
    mb_h = h // MB_SIZE
    mb_w = w // MB_SIZE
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

    half_h = h // 2
    half_w = w // 2
    half_bs = MB_SIZE // 2
    cur_half = cur_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    ref_half = ref_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    cur_half_blocks = cur_half.reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)

    pad_half = max(abs(o) for o in COARSE_OFFSETS_HALF) + 2
    ref_half_pad = np.pad(ref_half, ((pad_half, pad_half), (pad_half, pad_half)), mode="edge")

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
        cand = _extract_shifted_blocks(ref_half_pad, pad_half, dy_c, dx_c, mb_h, mb_w, half_bs)
        mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
        cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
        better = cost < best_cost
        best_cost = np.where(better, cost, best_cost)
        best_dy_h = np.where(better, dy_c, best_dy_h)
        best_dx_h = np.where(better, dx_c, best_dx_h)

    pad_full = (pad_half + 1) * 2 + 4
    ref_full_pad = np.pad(ref_frame, ((pad_full, pad_full), (pad_full, pad_full)), mode="edge")

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    best_full_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)

    for diamond in (DIAMOND_LARGE, DIAMOND_SMALL):
        seed_dy = best_dy.copy()
        seed_dx = best_dx.copy()
        for oy, ox in diamond:
            dy_c = seed_dy + oy
            dx_c = seed_dx + ox
            cand = _extract_shifted_blocks(ref_full_pad, pad_full, dy_c, dx_c, mb_h, mb_w, MB_SIZE)
            mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
            cost = np.abs(cur_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_full_cost
            best_full_cost = np.where(better, cost, best_full_cost)
            best_dy = np.where(better, dy_c, best_dy)
            best_dx = np.where(better, dx_c, best_dx)

    zero_better = sad0 <= best_full_cost
    best_dy = np.where(zero_better | zero_skip, 0, best_dy)
    best_dx = np.where(zero_better | zero_skip, 0, best_dx)

    best_ref = _extract_shifted_blocks(ref_full_pad, pad_full, best_dy, best_dx, mb_h, mb_w, MB_SIZE)
    res_inter = cur_blocks - best_ref
    res_sum, dct_skip = _dct_deadzone_energy(res_inter, intra_deadzone)

    motion_sq = best_dy.astype(np.float32) ** 2 + best_dx.astype(np.float32) ** 2
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).astype(np.uint8)
    motion_sq = np.where(skip == 0, motion_sq, np.float32(0.0))
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return motion_sq, res_sum, skip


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
    """Clean-room CPU macroblock motion + Intra/DCT token mask provider with exact SDK parity."""

    algo_version = LOCAL_NATIVE_MB_ALGO_VERSION

    def compute_token_scores(
        self,
        pixels: Any,
        orig_grid: tuple[int, int, int],
        *,
        temporal_grid: tuple[int, int | None] | None = None,
    ):
        """Return (motion_mag Tensor [T_tok, H_tok, W_tok], res_energy Tensor [T_tok, H_tok, W_tok], orig_hw)."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        t_tok, h_tok, w_tok = (int(v) for v in orig_grid)
        if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
            raise ValueError(f"orig_grid must have positive dims, got {orig_grid!r}")
        is_video = (t_tok > 1)
        luma, orig_h, orig_w = _extract_luma_frames(pixels, is_video=is_video)
        luma_pad = _pad_luma_for_grid(luma, h_tok, w_tok)
        t_len, h_pad, w_pad = luma_pad.shape
        mb_h = h_pad // MB_SIZE
        mb_w = w_pad // MB_SIZE

        motion_sq = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
        res_sum = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
        skip = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

        intra_dz = VIDEO_INTRA_DEADZONE if is_video else IMAGE_DEADZONE
        r0, s0 = _compute_intra_macroblock_signals(luma_pad[0], intra_dz)
        res_sum[0] = r0
        skip[0] = s0

        if is_video and t_len > 1:
            for t in range(1, t_len):
                mt, rt, st = _compute_inter_macroblock_signals(
                    luma_pad[t],
                    luma_pad[t - 1],
                    skip_sad=SKIP_MAD_THRESH,
                    intra_deadzone=VIDEO_INTRA_DEADZONE,
                )
                motion_sq[t] = mt
                res_sum[t] = rt
                skip[t] = st

        groups = _build_frame_groups(int(luma.shape[0]), t_tok, temporal_grid)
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

        motion_mag, res_energy, (orig_h, orig_w) = self.compute_token_scores(
            pixels, orig_grid, temporal_grid=temporal_grid
        )
        t_tok = int(orig_grid[0])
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
                vlm_keep = keep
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
                luma_shape_t = int(_to_numpy_array(px_sdk, name="pixels").shape[0])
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
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Populate keep_mask_b64 onto visual av_conds items and return (text_keep_plan, cond_select_schedule)."""
    if attachment is None or not attachment.config.enabled:
        return None, None
    cfg = attachment.config
    visual_indices = [
        idx for idx, c in enumerate(conds)
        if isinstance(c, dict) and c.get("kind") != "audio" and "latent_dims" in c
    ]
    vlm_masks: list[Any] = []
    if visual_indices:
        is_videos = [int(conds[idx]["latent_dims"][2]) > 1 for idx in visual_indices]
        px_sources = _split_per_cond_sources(attachment.reference_pixels, len(visual_indices), is_videos, "reference_pixels")
        msk_sources = _split_per_cond_sources(attachment.custom_keep_mask, len(visual_indices), is_videos, "custom_keep_mask")
        ph, pw = int(patch_hw[0]), int(patch_hw[1])
        for pos, cond_idx in enumerate(visual_indices):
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
            if vlm_mask is not None:
                vlm_masks.append(vlm_mask)
    elif cfg.provider == "custom_mask" and attachment.custom_keep_mask is None:
        raise ValueError("qf_cond_select: custom_mask provider requires custom_keep_mask (MASK); latent fallback is forbidden")

    text_plan = None
    if cfg.select_vlm_vision and allow_text_select and text_token_tags is not None and vlm_masks:
        text_plan = _derive_text_keep_plan(text_token_tags, vlm_masks, expected_text_len)
    if not visual_indices and text_plan is None:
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
) -> None:
    """Shared session-begin wiring populating keep_mask_b64, text_keep_plan, and cond_select_schedule."""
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
    )
    if text_plan is not None:
        opts["text_keep_plan"] = text_plan
    if sched is not None:
        opts["cond_select_schedule"] = sched


def build_step_ref_select_plan(
    attachment: CondSelectAttachment | None,
    ref_latents: list[Any] | tuple[Any, ...],
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Build step_ref_keep_masks and cond_select_schedule for step-ref models (QI21 / MOSS-Image)."""
    if attachment is None or not attachment.config.enabled:
        return None, None
    cfg = attachment.config
    if cfg.provider == "custom_mask" and attachment.custom_keep_mask is None:
        raise ValueError(
            "qf_cond_select: custom_mask provider requires custom_keep_mask (MASK); latent fallback is forbidden"
        )
    refs = list(ref_latents or ())
    if not refs:
        return None, None
    n_refs = len(refs)
    is_videos = [False] * n_refs
    px_sources = _split_per_cond_sources(attachment.reference_pixels, n_refs, is_videos, "reference_pixels")
    msk_sources = _split_per_cond_sources(attachment.custom_keep_mask, n_refs, is_videos, "custom_keep_mask")

    out_masks: list[dict[str, Any]] = []
    for idx, ref in enumerate(refs):
        rh, rw = int(ref.shape[2]), int(ref.shape[3])
        orig_tokens = rh * rw
        if orig_tokens <= 0 or orig_tokens > MAX_STEP_REF_MASK_TOKENS:
            raise ValueError(
                f"step_ref_keep_masks[{idx}] token count {orig_tokens} exceeds cap {MAX_STEP_REF_MASK_TOKENS}"
            )
        keep_mask, _ = _compute_entry_mask(
            attachment, (1, rh, rw), px_sources[idx], msk_sources[idx], temporal_grid=IMAGE_TEMPORAL_GRID
        )
        out_masks.append({"orig_tokens": orig_tokens, "keep_mask_b64": encode_keep_mask_b64(keep_mask)})
    return out_masks, build_cond_select_schedule_dict(cfg)


def build_step_ref_session_opts(
    attachment: CondSelectAttachment | None,
    ref_latents: list[Any] | tuple[Any, ...] | None,
) -> dict[str, Any]:
    """Build session-options dict fragment for step-ref models (QI21 / MOSS-Image)."""
    if attachment is None or not attachment.config.enabled:
        return {}
    masks, sched = build_step_ref_select_plan(attachment, ref_latents or ())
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
            "optional": {
                "provider": (
                    list(VALID_PROVIDERS),
                    {
                        "default": "native_mb",
                        "tooltip": "Source used to choose kept reference entries: native_mb analyzes pixels; custom_mask uses an explicit MASK.",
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
                "reference_pixels_2": (
                    "IMAGE",
                    {
                        "tooltip": "Optional 2nd reference image or video when multiple visual conditions are wired.",
                    },
                ),
                "reference_pixels_3": (
                    "IMAGE",
                    {
                        "tooltip": "Optional 3rd reference image or video when multiple visual conditions are wired.",
                    },
                ),
                "reference_pixels_4": (
                    "IMAGE",
                    {
                        "tooltip": "Optional 4th reference image or video when multiple visual conditions are wired.",
                    },
                ),
                "custom_keep_mask_2": (
                    "MASK",
                    {
                        "tooltip": "Optional 2nd explicit binary keep mask for multi-reference conditions.",
                    },
                ),
                "custom_keep_mask_3": (
                    "MASK",
                    {
                        "tooltip": "Optional 3rd explicit binary keep mask for multi-reference conditions.",
                    },
                ),
                "custom_keep_mask_4": (
                    "MASK",
                    {
                        "tooltip": "Optional 4th explicit binary keep mask for multi-reference conditions.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "QuantFunc/Acceleration"
    DESCRIPTION = (
        "Selects high-salience reference condition entries before generation on MiniMax-H3, "
        "MiniMax-H3-Image, Qwen-Image-2.1, and MOSS-Image models using reference pixels or an explicit mask."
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
        reference_pixels_2=None,
        reference_pixels_3=None,
        reference_pixels_4=None,
        custom_keep_mask_2=None,
        custom_keep_mask_3=None,
        custom_keep_mask_4=None,
    ):
        inner = getattr(model, "model", None)
        if inner is None or not getattr(inner, "_SUPPORTS_COND_SELECT", False):
            tag = getattr(inner, "_TAG", type(inner).__name__ if inner is not None else type(model).__name__)
            raise RuntimeError(
                f"QuantFuncConditionSelect: model '{tag}' does not support reference condition selection "
                "(supported: MiniMax-H3, MiniMax-H3-Image, Qwen-Image-2.1, MOSS-Image)."
            )
        if not isinstance(enabled, bool):
            raise ValueError(f"QuantFuncConditionSelect: enabled must be a boolean, got {enabled!r}")
        px_list = [
            p for p in (reference_pixels, reference_pixels_2, reference_pixels_3, reference_pixels_4)
            if p is not None
        ]
        msk_list = [
            m for m in (custom_keep_mask, custom_keep_mask_2, custom_keep_mask_3, custom_keep_mask_4)
            if m is not None
        ]
        merged_px = None if not px_list else (px_list[0] if len(px_list) == 1 else px_list)
        merged_msk = None if not msk_list else (msk_list[0] if len(msk_list) == 1 else msk_list)
        if enabled and provider == "custom_mask" and merged_msk is None:
            raise ValueError(
                "QuantFuncConditionSelect: provider='custom_mask' requires custom_keep_mask (MASK); "
                "latent fallback is not allowed."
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
        )
        attachment = CondSelectAttachment(
            config=cfg,
            reference_pixels=merged_px,
            custom_keep_mask=merged_msk,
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
