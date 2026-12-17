"""QuantFunc Fast VAE (`QuantFuncH3VAE`) loader and accelerated decoder for ComfyUI.

Supports automatic detection and decoding of:
  - lightweight INT8 ConvRot and dense FP16/BF16/FP32 MiniMax-H3 video/image VAEs
  - standard INT8 ConvRot, INT8 tensorwise, and dense FP16/BF16/FP32 VAEs

All checkpoint metadata, quantization formats, and path boundaries are validated
fail-closed before tensor payload loading.
"""

from collections import OrderedDict
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import inspect
import itertools
import json
import math
import os
import re
import stat
import struct
import sys
import threading
import types
from types import SimpleNamespace
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from . import qf_engine as qfe
    _log = qfe.logger(__name__)
    _console_safe_methods = qfe.console_safe_methods
except Exception:  # noqa: BLE001
    try:
        import qf_engine as qfe
        _log = qfe.logger(__name__)
        _console_safe_methods = qfe.console_safe_methods
    except Exception:  # noqa: BLE001
        import logging
        qfe = None
        _log = logging.getLogger(__name__)

        def _console_safe_methods(cls):
            return cls

try:
    import folder_paths as _folder_paths
except Exception:  # noqa: BLE001
    _folder_paths = None

try:
    from . import qf_multigpu as _qfmg
except Exception:  # noqa: BLE001
    try:
        import qf_multigpu as _qfmg
    except Exception:  # noqa: BLE001
        _qfmg = None


# Policy and trust-boundary constants (registered in tests/no_hardcoded_values_test.py::ALLOWED).
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_MAX_COMFY_QUANT_BYTES = 64 * 1024
_GEOM_CACHE_MAX_ENTRIES = 8
_MAX_TILE_BATCH = 64
_MAX_FFN_CHUNK_ROWS = 65536
_MIN_FFN_CHUNK_ROWS = 1024
_VRAM_HEADROOM_MIN_BYTES = 384 * 1024 * 1024
_VRAM_HEADROOM_MAX_BYTES = 1024 * 1024 * 1024
_VRAM_BUDGET_FRAC = 0.80
_SPATIAL_OVERLAP_LATENT_DEFAULT = 2
_MAX_VRAM_BUDGET_MB = (1 << 44) - 1
_VAE_CACHE_MAX_ENTRIES = 4
_VAE_ESTIMATE_CACHE_MAX_ENTRIES = 64
_H3_VAE_UNTILED_WORK_MULT = 4

VAE_FOLDER = "vae"
_NO_VAE_HINT = "(no .safetensors in models/vae)"
_VALID_DTYPES = ("auto", "fp16", "bf16", "fp32")
_VALID_ATTENTION_MODES = ("auto", "sdpa", "fp16", "sparse")
_VALID_VAE_BACKENDS = ("auto", "native", "python")
_VALID_OFFLOAD_MODES = ("auto", "resident", "block_offload")
_ENV_VAE_BACKEND = "QF_VAE_BACKEND"
_UNSET = object()
_DENSE_SAFETENSORS_DTYPES = frozenset({"F16", "BF16", "F32"})
_SCALE_SAFETENSORS_DTYPES = frozenset({"F16", "BF16", "F32"})
_FOURBIT_SCALE_SAFETENSORS_DTYPES = frozenset({"F8_E4M3", "U8", "I8", "F16", "BF16", "F32"})
_SUPPORTED_QUANT_FORMATS = frozenset({"int8_tensorwise"})
_CONVROT_4BIT_FMT_HASH = "05fd57d66f96f870e282f42a00df88f472c07531ff92984aedcc9b8fcc0e5e75"
_SUPPORTED_4BIT_QUANT_FORMAT_HASHES = frozenset({
    "84e86d0f6ee92e4dfee80c9e3d898943b3ad8e1fe95955078e6dcd8fd904c938",
    "2ff5409a7626b6d7c92d76922436bd22fec7f31f0fd7a70d275b72b179b3d431",
    "f183ca63ed2908b3e31bdfc2bb3179505f4a3b6a9715a9e53678d69f382bb35b",
    "b5b6f245a91f79f2a6a5ade94513377b41c11afbc299d94432272c1bbd79ba3c",
    _CONVROT_4BIT_FMT_HASH,
})
_SUPPORTED_CONVROT_4BIT_LINEAR_DTYPES = frozenset({"", "int8", "int4"})
_H3_PACKED_4BIT_SUFFIXES = (".qw_i4_packed", ".qw_fp4_packed", ".qweight")
_H3_LINEAR_WEIGHT_SUFFIXES = (".weight", ".qw_i4_packed", ".qw_fp4_packed", ".qweight")
_H3_LINEAR_SCALE_SUFFIXES = (
    ".weight_scale", ".wscales", ".weight_scale_2", ".scales", ".qscale",
    ".weight_s_rel", ".w_scale", ".scale", ".qs_row", ".qs_block",
)
_H3_PLAIN_DECODER_PREFIXES = ("decoder.blocks.", "blocks.", "decoder.transformer_blocks.", "transformer_blocks.")
_H3_SEALED_EXCLUDED_PREFIXES = (
    "decoder.up_blocks.",
    "up_blocks.",
    "encoder.down_blocks.",
    "down_blocks.",
    "decoder.mid.",
    "model.diffusion_model.",
)
_H3_BLOCK_SUFFIX_RE = r"(?:weight|qw_i4_packed|qw_fp4_packed|qweight)"
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SOL_DEC_BLOCK_RE = re.compile(rf"^decoder\.blocks\.(\d+)\.attn\.to_qkv\.{_H3_BLOCK_SUFFIX_RE}$")
_SOL_RAW_BLOCK_RE = re.compile(rf"^blocks\.(\d+)\.attn\.to_qkv\.{_H3_BLOCK_SUFFIX_RE}$")
_VIT_DEC_BLOCK_RE = re.compile(rf"^decoder\.transformer_blocks\.(\d+)\.attn\.to_qkv\.{_H3_BLOCK_SUFFIX_RE}$")
_VIT_RAW_BLOCK_RE = re.compile(rf"^transformer_blocks\.(\d+)\.attn\.to_qkv\.{_H3_BLOCK_SUFFIX_RE}$")
_ENC_DOWN_BLOCK_RE = re.compile(r"^encoder\.down\.(\d+)\.block\.(\d+)\.conv2\.weight$")

_ORTHO_CACHE = {}
_ORTHO_CACHE_LOCK = threading.Lock()
_ROPE_LUT_CACHE = {}
_ROPE_LUT_CACHE_LOCK = threading.Lock()
_GEOM_CACHE = OrderedDict()
_GEOM_CACHE_LOCK = threading.Lock()
_COMFY_CLASSES_CACHE = None
_COMFY_CLASSES_LOCK = threading.Lock()
_VAE_SHUTDOWN_EPOCH_GEN = itertools.count(1)
_VAE_CACHE_STATE = SimpleNamespace(shutdown_epoch=0)
_VAE_ESTIMATE_CACHE = (
    qfe.BoundedEstimateCache(_VAE_ESTIMATE_CACHE_MAX_ENTRIES)
    if qfe is not None
    else None
)
_VAE_CACHE = OrderedDict()
_VAE_CONSUMERS = {}
_VAE_CREATE_LOCKS = {}
_VAE_CACHE_LOCK = threading.RLock()


# -- General helpers ----------------------------------------------------------

def _reject_json_constant(val):
    raise ValueError(f"QuantFuncH3VAE: non-standard JSON constant {val!r} is not allowed")


def _strict_json_loads(raw_text, context="JSON"):
    try:
        return json.loads(raw_text, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"QuantFuncH3VAE: invalid {context}: {exc}") from exc


def _is_power_of_four(value):
    return (
        type(value) is int
        and value >= 4
        and (value & (value - 1)) == 0
        and (value & 0x5555555555555555) != 0
    )


def _parse_pos_int(mapping, key, default):
    if key not in mapping:
        return int(default)
    val = mapping[key]
    if type(val) is not int or val <= 0:
        raise ValueError(f"QuantFuncH3VAE: config field {key!r} must be a positive int, got {val!r}")
    return val


def _parse_pos_float(mapping, key, default):
    if key not in mapping:
        return float(default)
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"QuantFuncH3VAE: config field {key!r} must be a positive number, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"QuantFuncH3VAE: config field {key!r} out of float range: {val!r}") from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"QuantFuncH3VAE: config field {key!r} must be finite and > 0, got {val!r}")
    return fval


def _parse_pos_int_seq(mapping, key, default):
    if key not in mapping:
        return tuple(int(x) for x in default)
    val = mapping[key]
    if not isinstance(val, (list, tuple)) or not val or not all(type(x) is int and x > 0 for x in val):
        raise ValueError(
            f"QuantFuncH3VAE: config field {key!r} must be a non-empty list of positive ints, got {val!r}"
        )
    return tuple(val)


def _parse_num_res_blocks(mapping, key, default):
    if key not in mapping:
        return default
    val = mapping[key]
    if type(val) is int and val > 0:
        return val
    if isinstance(val, (list, tuple)) and val and all(type(x) is int and x > 0 for x in val):
        return tuple(val)
    raise ValueError(
        f"QuantFuncH3VAE: config field {key!r} must be a positive int or list of positive ints, got {val!r}"
    )


def _safetensors_dtype_nbytes(dtype_name):
    table = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4,
        "I64": 8, "U64": 8, "F64": 8,
    }
    return table.get(dtype_name)


def _torch_dtype_size(dtype):
    if dtype in (torch.float16, torch.bfloat16, torch.int16):
        return 2
    if dtype in (torch.float32, torch.int32):
        return 4
    if dtype in (torch.float64, torch.int64):
        return 8
    return 1


def _get_comfy_kitchen():
    try:
        import comfy_kitchen as ck  # noqa: PLC0415
        return ck
    except Exception:  # noqa: BLE001
        return None


def _is_cuda_tensor(t):
    return bool(getattr(t, "is_cuda", False))


def _cuda_supports_int8_fast(device):
    if device is None or getattr(device, "type", "cpu") != "cuda":
        return False
    try:
        idx = 0 if device.index is None else int(device.index)
        if not torch.cuda.is_available():
            return True
        major, minor = torch.cuda.get_device_capability(idx)
        return (major, minor) >= (7, 5)
    except Exception:  # noqa: BLE001
        return True


def _ck_int8_attention_available(device):
    ck = _get_comfy_kitchen()
    if ck is None:
        return False
    fn = getattr(ck, "int8_attention_is_available", None)
    attn_fn = getattr(ck, "int8_attention", None)
    if not callable(fn) or not callable(attn_fn):
        return False
    try:
        return bool(fn(device))
    except Exception:  # noqa: BLE001
        return False


def _is_oom_error(exc):
    try:
        import comfy.model_management as mm  # noqa: PLC0415
        oom_cls = getattr(mm, "OOM_EXCEPTION", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:  # noqa: BLE001
        pass
    torch_oom = getattr(torch, "OutOfMemoryError", None)
    if torch_oom is not None and isinstance(exc, torch_oom):
        return True
    return "out of memory" in str(exc).lower()


def _empty_device_cache(device=None):
    try:
        import comfy.model_management as mm  # noqa: PLC0415
        mm.soft_empty_cache()
        return
    except Exception:  # noqa: BLE001
        pass
    if device is not None and getattr(device, "type", "cpu") == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _query_vram_stats(device):
    if device is None or getattr(device, "type", "cpu") != "cuda":
        return None, None
    try:
        import comfy.model_management as mm  # noqa: PLC0415
        free_b = mm.get_free_memory(device)
        total_b = mm.get_total_memory(device)
        return int(free_b), int(total_b)
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(device)
            return int(free_b), int(total_b)
        except Exception:  # noqa: BLE001
            pass
    return None, None


def _intermediate_device():
    try:
        import comfy.model_management as mm  # noqa: PLC0415
        return mm.intermediate_device()
    except Exception:  # noqa: BLE001
        return torch.device("cpu")


def _minimax_h3_defaults():
    """Derive MiniMax-H3 structural defaults from ComfyUI modules without hardcoding model facts."""
    defaults = {
        "vae_ratio": 16,
        "vae_ratio_t": 4,
        "in_channels": 3,
        "out_channels": 3,
        "latent_channels": 24,
        "latent_dim": 3,
        "clip_length": 17,
        "token_drop": 3,
        "time_block": 5,
        "time_shift": 2,
        "tile_size": 256,
        "tile_overlap_min": 64,
        "ch": 128,
        "ch_mult": (1, 2, 2, 4, 4, 8),
        "num_res_blocks": 2,
        "space_down": (2, 2, 2, 2, 1, 1),
        "time_down": (1, 2, 2, 1, 1, 1),
        "dim_head": 64,
        "rope_theta": 100.0,
        "rope_dim_ratio": 0.75,
        "eps": 1e-5,
        "pixel_mean": (0.485, 0.456, 0.406),
        "pixel_std": (0.229, 0.224, 0.225),
        "latents_mean": None,
        "latents_std": None,
    }
    try:
        import comfy.latent_formats as lf  # noqa: PLC0415
        fmt = lf.MiniMaxH3Video
        defaults["latent_channels"] = int(fmt.latent_channels)
        defaults["latent_dim"] = int(fmt.latent_dimensions)
        defaults["vae_ratio"] = int(fmt.spacial_downscale_ratio)
        defaults["vae_ratio_t"] = int(fmt.temporal_downscale_ratio)
    except Exception:  # noqa: BLE001
        pass
    try:
        import comfy.ldm.minimax.vae as mv  # noqa: PLC0415
        defaults["pixel_mean"] = tuple(float(x) for x in mv.IMAGENET_MEAN)
        defaults["pixel_std"] = tuple(float(x) for x in mv.IMAGENET_STD)
        defaults["latents_mean"] = [float(x) for x in mv.LATENTS_MEAN]
        defaults["latents_std"] = [float(x) for x in mv.LATENTS_STD]
        v_sig = inspect.signature(mv.MiniMaxH3VideoVAE.__init__).parameters
        for k in ("in_channels", "ch", "num_res_blocks", "clip_length", "token_drop", "tile_size", "tile_overlap_min"):
            if k in v_sig and v_sig[k].default is not inspect.Parameter.empty:
                defaults[k] = v_sig[k].default
        if "out_ch" in v_sig:
            defaults["out_channels"] = int(v_sig["out_ch"].default)
        for k in ("ch_mult", "space_down", "time_down"):
            if k in v_sig and v_sig[k].default is not inspect.Parameter.empty:
                defaults[k] = tuple(v_sig[k].default)
        d_sig = inspect.signature(mv.ViT3DDecoder.__init__).parameters
        for k in ("dim_head", "rope_theta", "rope_dim_ratio", "eps"):
            if k in d_sig and d_sig[k].default is not inspect.Parameter.empty:
                defaults[k] = d_sig[k].default
        defaults["time_block"] = int(math.ceil(defaults["clip_length"] / defaults["vae_ratio_t"]))
        defaults["time_shift"] = int((-defaults["token_drop"]) % defaults["time_block"])
    except Exception:  # noqa: BLE001
        pass
    return defaults


def sol_output_frames(t_lat, t_global_offset=0, time_block=5, patch_t=4):
    """Exact output frame count matching 4*T - 3*((T+4)//5) at t_global_offset=0."""
    t_lat = int(t_lat)
    t_global_offset = int(t_global_offset)
    time_block = int(time_block)
    patch_t = int(patch_t)
    if t_lat <= 0:
        raise ValueError(f"QuantFuncH3VAE: latent temporal length must be positive, got {t_lat}")
    if t_global_offset < 0:
        raise ValueError(f"QuantFuncH3VAE: t_global_offset must be non-negative, got {t_global_offset}")
    total = 0
    for tt in range(t_lat):
        total += 1 if ((t_global_offset + tt) % time_block) == 0 else patch_t
    return total


# -- Trust-boundary path & choice validation ----------------------------------

def vae_choices(folder_paths_mod=None):
    """Return sorted .safetensors filenames in ComfyUI/models/vae/."""
    fp = folder_paths_mod if folder_paths_mod is not None else _folder_paths
    if fp is None:
        return [_NO_VAE_HINT]
    try:
        files = fp.get_filename_list(VAE_FOLDER)
    except Exception:  # noqa: BLE001
        return [_NO_VAE_HINT]
    filtered = sorted(
        {
            f
            for f in (files or ())
            if isinstance(f, str)
            and f != _NO_VAE_HINT
            and f.lower().endswith(".safetensors")
        }
    )
    return filtered or [_NO_VAE_HINT]


def validate_dtype_choice(dtype):
    if not isinstance(dtype, str) or dtype not in _VALID_DTYPES:
        raise ValueError(
            f"QuantFuncH3VAE: dtype must be one of {list(_VALID_DTYPES)}, got {dtype!r}"
        )
    return dtype


def validate_attention_mode(attention_mode):
    if not isinstance(attention_mode, str) or attention_mode not in _VALID_ATTENTION_MODES:
        raise ValueError(
            f"QuantFuncH3VAE: attention_mode must be one of {list(_VALID_ATTENTION_MODES)}, "
            f"got {attention_mode!r}"
        )
    return attention_mode


def validate_pinned_memory(pinned_memory):
    if not isinstance(pinned_memory, bool):
        raise ValueError(
            f"QuantFuncH3VAE: pinned_memory must be a bool, got {pinned_memory!r}"
        )
    return pinned_memory


def validate_offload_mode(offload_mode):
    if not isinstance(offload_mode, str) or offload_mode not in _VALID_OFFLOAD_MODES:
        raise ValueError(
            f"QuantFuncH3VAE: offload_mode must be one of {list(_VALID_OFFLOAD_MODES)}, "
            f"got {offload_mode!r}"
        )
    return offload_mode


def validate_vram_budget_mb(vram_budget_mb):
    if isinstance(vram_budget_mb, bool) or not isinstance(vram_budget_mb, int):
        raise ValueError(
            f"QuantFuncH3VAE: vram_budget_mb must be a non-bool integer, got {vram_budget_mb!r}"
        )
    if vram_budget_mb < 0 or vram_budget_mb > _MAX_VRAM_BUDGET_MB:
        raise ValueError(
            f"QuantFuncH3VAE: vram_budget_mb must be in [0, {_MAX_VRAM_BUDGET_MB}], got {vram_budget_mb!r}"
        )
    return vram_budget_mb


def validate_lazy(lazy):
    if not isinstance(lazy, bool):
        raise ValueError(
            f"QuantFuncH3VAE: lazy must be a bool, got {lazy!r}"
        )
    return lazy


def validate_vae_name(vae_name):
    """Validate relative .safetensors VAE filename before any folder_paths lookup."""
    if not isinstance(vae_name, str):
        raise ValueError(
            f"QuantFuncH3VAE: vae_name must be a string, got {type(vae_name).__name__}"
        )
    if not vae_name or vae_name == _NO_VAE_HINT or vae_name != vae_name.strip():
        raise ValueError(
            f"QuantFuncH3VAE: vae_name must be a non-empty filename without leading/trailing "
            f"whitespace, got {vae_name!r}"
        )
    if "\x00" in vae_name:
        raise ValueError("QuantFuncH3VAE: vae_name must not contain NUL bytes")
    if _DRIVE_PREFIX_RE.match(vae_name):
        raise ValueError(f"QuantFuncH3VAE: drive-prefixed path is not allowed: {vae_name!r}")
    if os.path.isabs(vae_name) or vae_name.startswith(("/", "\\")):
        raise ValueError(f"QuantFuncH3VAE: absolute or UNC path is not allowed: {vae_name!r}")
    if os.sep != "\\" and "\\" in vae_name:
        raise ValueError(f"QuantFuncH3VAE: backslash is not allowed in vae_name: {vae_name!r}")
    norm = vae_name.replace("\\", "/") if os.sep == "\\" else vae_name
    parts = norm.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise ValueError(f"QuantFuncH3VAE: invalid path segment in vae_name: {vae_name!r}")
    base = parts[-1]
    if not base.lower().endswith(".safetensors"):
        raise ValueError(
            f"QuantFuncH3VAE: vae_name must end with '.safetensors', got {vae_name!r}"
        )
    stem = base[: -len(".safetensors")]
    if not stem or not stem.strip():
        raise ValueError(
            f"QuantFuncH3VAE: vae_name must have a non-empty filename stem, got {vae_name!r}"
        )
    return tuple(parts)


def _verify_vae_candidate(candidate, real_roots, vae_name, *, preserve_safetensors_symlink=False):
    if os.path.isdir(candidate):
        raise ValueError(
            f"QuantFuncH3VAE: vae_name {vae_name!r} resolves to a directory, not a .safetensors file"
        )
    if os.path.islink(candidate) and not os.path.exists(candidate):
        raise ValueError(f"QuantFuncH3VAE: vae_name {vae_name!r} is a broken symlink")
    try:
        st = os.stat(candidate)
    except OSError as exc:
        raise FileNotFoundError(
            f"QuantFuncH3VAE: vae_name {vae_name!r} is not accessible: {exc}"
        ) from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"QuantFuncH3VAE: vae_name {vae_name!r} is not a regular file")
    cand_real = os.path.realpath(candidate)
    contained = False
    for root_real in real_roots:
        try:
            if os.path.commonpath([root_real, cand_real]) == root_real:
                contained = True
                break
        except ValueError:
            continue
    if not contained:
        raise ValueError(
            f"QuantFuncH3VAE: vae_name {vae_name!r} resolves outside registered {VAE_FOLDER} directories"
        )
    if (
        preserve_safetensors_symlink
        and not cand_real.lower().endswith(".safetensors")
        and os.fspath(candidate).lower().endswith(".safetensors")
    ):
        return os.path.abspath(candidate)
    return cand_real


def resolve_vae_path(vae_name, folder_paths_mod=None, *, preserve_safetensors_symlink=False):
    """Resolve vae_name to a validated real file path confined within registered vae roots."""
    parts = validate_vae_name(vae_name)
    rel_os = os.path.join(*parts)
    rel_posix = "/".join(parts)

    fp = folder_paths_mod if folder_paths_mod is not None else _folder_paths
    if fp is None:
        try:
            import folder_paths as fp  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            fp = None

    roots = []
    if fp is not None and hasattr(fp, "get_folder_paths"):
        try:
            raw_roots = fp.get_folder_paths(VAE_FOLDER)
        except Exception:  # noqa: BLE001
            raw_roots = ()
        for root in raw_roots or ():
            if isinstance(root, (str, os.PathLike)):
                root_s = os.fspath(root)
                if root_s:
                    roots.append(root_s)
    real_roots = [os.path.realpath(r) for r in roots]

    for root in roots:
        candidate = os.path.join(root, rel_os)
        if os.path.lexists(candidate):
            return _verify_vae_candidate(
                candidate, real_roots, vae_name, preserve_safetensors_symlink=preserve_safetensors_symlink
            )

    if fp is not None and hasattr(fp, "get_full_path"):
        full = None
        for rel_try in (rel_posix, rel_os):
            try:
                full = fp.get_full_path(VAE_FOLDER, rel_try)
            except Exception:  # noqa: BLE001
                full = None
            if full:
                break
        if full and os.path.lexists(full):
            return _verify_vae_candidate(
                full, real_roots, vae_name, preserve_safetensors_symlink=preserve_safetensors_symlink
            )

    raise FileNotFoundError(
        f"QuantFuncH3VAE: VAE checkpoint {vae_name!r} was not found in ComfyUI/models/{VAE_FOLDER}/."
    )


# -- Safetensors trust-boundary sniffer & checkpoint detector (S1-S7) ---------

def _validate_regular_safetensors_path(path):
    """Validate path points to an accessible regular file (rejects empty/dir/FIFO/broken symlink)."""
    if not isinstance(path, (str, os.PathLike)) or not os.fspath(path):
        raise ValueError("QuantFuncH3VAE: checkpoint path must be a non-empty path")
    path_s = os.fspath(path)
    if os.path.islink(path_s) and not os.path.exists(path_s):
        raise ValueError(f"QuantFuncH3VAE: checkpoint path is a broken symlink: {path_s!r}")
    try:
        st = os.stat(path_s)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"QuantFuncH3VAE: cannot stat checkpoint {path_s!r}: {exc}") from exc
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"QuantFuncH3VAE: checkpoint path is a directory: {path_s!r}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"QuantFuncH3VAE: checkpoint path is not a regular file: {path_s!r}")
    return path_s, st


@contextmanager
def _open_validated_safetensors_fd(path):
    """Open a regular safetensors file once via O_NONBLOCK + fstat(S_ISREG) (zero TOCTOU)."""
    path_s, _st = _validate_regular_safetensors_path(path)

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path_s, flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"QuantFuncH3VAE: cannot open checkpoint {path_s!r}: {exc}") from exc

    fh = None
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"QuantFuncH3VAE: checkpoint path is not a regular file: {path_s!r}")
        file_size = int(fst.st_size)
        fh = os.fdopen(fd, "rb")
        fd = -1
        yield fh, file_size
    finally:
        if fh is not None:
            fh.close()
        elif fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _parse_safetensors_header_from_fh(fh, file_size):
    """Parse and validate safetensors JSON header and tensor offsets from an open binary handle."""
    fh.seek(0)
    raw_len = fh.read(8)
    if len(raw_len) < 8:
        raise ValueError("QuantFuncH3VAE: truncated safetensors header (< 8 bytes)")
    header_len = struct.unpack("<Q", raw_len)[0]
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(
            f"QuantFuncH3VAE: invalid safetensors header size {header_len} "
            f"(allowed 1..{_MAX_SAFETENSORS_HEADER_BYTES})"
        )
    data_start = 8 + header_len
    if data_start > file_size:
        raise ValueError("QuantFuncH3VAE: safetensors header exceeds file size")
    header_bytes = fh.read(header_len)
    if len(header_bytes) != header_len:
        raise ValueError("QuantFuncH3VAE: truncated safetensors header payload")

    try:
        header_text = header_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"QuantFuncH3VAE: safetensors header is not valid UTF-8: {exc}") from exc

    header_obj = _strict_json_loads(header_text, context="safetensors header")
    if not isinstance(header_obj, dict):
        raise ValueError("QuantFuncH3VAE: safetensors header must be a JSON object")

    raw_meta = header_obj.pop("__metadata__", None)
    if raw_meta is None:
        metadata = {}
    elif isinstance(raw_meta, dict):
        metadata = raw_meta
    else:
        raise ValueError("QuantFuncH3VAE: safetensors __metadata__ must be a JSON object")

    data_size = file_size - data_start
    tensors = {}
    for name, info in header_obj.items():
        if not isinstance(name, str) or not isinstance(info, dict):
            raise ValueError(f"QuantFuncH3VAE: malformed safetensors tensor entry {name!r}")
        dtype_name = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(dtype_name, str) or not dtype_name:
            raise ValueError(f"QuantFuncH3VAE: missing/invalid dtype for tensor {name!r}")
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise ValueError(f"QuantFuncH3VAE: invalid shape for tensor {name!r}: {shape!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(o) is int and o >= 0 for o in offsets)
        ):
            raise ValueError(f"QuantFuncH3VAE: invalid data_offsets for tensor {name!r}: {offsets!r}")
        off0, off1 = offsets
        if off0 > off1 or off1 > data_size:
            raise ValueError(
                f"QuantFuncH3VAE: data_offsets {offsets!r} out of bounds (payload size {data_size}) "
                f"for tensor {name!r}"
            )
        bpe = _safetensors_dtype_nbytes(dtype_name)
        if bpe is not None:
            numel = 1
            for d in shape:
                numel *= d
            expected_bytes = numel * bpe
            if (off1 - off0) != expected_bytes:
                raise ValueError(
                    f"QuantFuncH3VAE: tensor {name!r} byte span {off1 - off0} does not match "
                    f"dtype {dtype_name} shape {shape!r} (expected {expected_bytes})"
                )
        tensors[name] = {
            "dtype": dtype_name,
            "shape": tuple(shape),
            "data_offsets": (off0, off1),
        }

    return tensors, metadata, data_start, file_size


def read_safetensors_header(path):
    """Read and validate safetensors JSON header and data_offsets without mapping payload."""
    with _open_validated_safetensors_fd(path) as (fh, file_size):
        return _parse_safetensors_header_from_fh(fh, file_size)


def _read_tensor_bytes(fh, data_start, info):
    off0, off1 = info["data_offsets"]
    fh.seek(data_start + off0)
    raw = fh.read(off1 - off0)
    if len(raw) != (off1 - off0):
        raise ValueError("QuantFuncH3VAE: unexpected EOF while reading tensor slice")
    return raw


def _require_float_tensor(tensors, key, expected_shapes=None, *, optional=False):
    if key not in tensors:
        if optional:
            return None
        raise ValueError(f"QuantFuncH3VAE: missing required tensor {key!r}")
    info = tensors[key]
    if info["dtype"] not in _DENSE_SAFETENSORS_DTYPES:
        raise ValueError(
            f"QuantFuncH3VAE: tensor {key!r} must have floating-point dtype "
            f"{sorted(_DENSE_SAFETENSORS_DTYPES)}, got {info['dtype']!r}"
        )
    if expected_shapes is not None and info["shape"] not in expected_shapes:
        raise ValueError(
            f"QuantFuncH3VAE: tensor {key!r} has invalid shape {info['shape']!r} "
            f"(expected one of {expected_shapes})"
        )
    return info


def _is_sealed_h3_video_vae_header(metadata, tensors):
    """Single-source detector for sealed MiniMax-H3 4-bit Video VAE safetensors headers."""
    if not isinstance(metadata, dict) or not isinstance(tensors, dict):
        return False
    kv = metadata.get("quantfunc_metadata_kv")
    mid = metadata.get("quantfunc_model_id")
    if not (isinstance(kv, str) and kv.strip() and isinstance(mid, str) and mid.strip()):
        return False
    conv_in = tensors.get("encoder.conv_in.weight")
    conv_out = tensors.get("encoder.conv_out.weight")
    if not isinstance(conv_in, dict) or not isinstance(conv_out, dict):
        return False
    cin_shape = conv_in.get("shape")
    cout_shape = conv_out.get("shape")
    if not (isinstance(cin_shape, (tuple, list)) and len(cin_shape) == 5):
        return False
    if not (isinstance(cout_shape, (tuple, list)) and len(cout_shape) == 5):
        return False
    out_ch = int(cout_shape[0])
    if out_ch <= 0 or (out_ch % 2) != 0:
        return False
    if not any(k.startswith("encoder.down.0.") for k in tensors):
        return False
    if "pre_block.attn.zero_k_bias" in tensors or "decoder.conv_in.conv.weight" in tensors:
        return False
    for k in tensors:
        if k.startswith(_H3_SEALED_EXCLUDED_PREFIXES) or k.startswith(_H3_PLAIN_DECODER_PREFIXES):
            return False
    return True


def _find_h3_linear_weight(tensors, layer_base):
    """Locate a linear layer's weight entry across dense, INT8, and packed 4-bit suffixes."""
    for suffix in _H3_LINEAR_WEIGHT_SUFFIXES:
        wk = f"{layer_base}{suffix}"
        entry = tensors.get(wk)
        if entry is not None:
            dtype = entry["dtype"]
            is_packed_4bit = (dtype == "U8") or (suffix in _H3_PACKED_4BIT_SUFFIXES and dtype == "I8")
            return wk, suffix, entry, is_packed_4bit
    return None, None, None, False


def _find_h3_4bit_scales(tensors, layer_base):
    """Collect all recognized 4-bit scale tensor entries for layer_base."""
    found = []
    for suffix in _H3_LINEAR_SCALE_SUFFIXES:
        sk = f"{layer_base}{suffix}"
        entry = tensors.get(sk)
        if entry is not None:
            found.append((sk, entry))
    return found


def _parse_quant_descriptor(raw_obj, layer_name, in_features=None, *, allow_4bit=False, weight_is_packed=True):
    if not isinstance(raw_obj, dict):
        raise ValueError(
            f"QuantFuncH3VAE: quantization config for {layer_name!r} must be a JSON object"
        )
    fmt = raw_obj.get("format")
    fmt_hash = hashlib.sha256(fmt.encode("utf-8")).hexdigest() if isinstance(fmt, str) else ""
    is_4bit_fmt = bool(allow_4bit and fmt_hash in _SUPPORTED_4BIT_QUANT_FORMAT_HASHES)
    if fmt not in _SUPPORTED_QUANT_FORMATS and not is_4bit_fmt:
        raise ValueError(
            f"QuantFuncH3VAE: unsupported quantization format {fmt!r} on {layer_name!r} "
            f"(supported: {sorted(_SUPPORTED_QUANT_FORMATS)})"
        )
    linear_dtype = None
    if is_4bit_fmt:
        if fmt_hash == _CONVROT_4BIT_FMT_HASH:
            ld = raw_obj.get("linear_dtype", "")
            if ld is None:
                ld = ""
            if not isinstance(ld, str) or ld not in _SUPPORTED_CONVROT_4BIT_LINEAR_DTYPES:
                raise ValueError(
                    f"QuantFuncH3VAE: unsupported linear_dtype {ld!r} on {layer_name!r} "
                    f"(supported: {sorted(_SUPPORTED_CONVROT_4BIT_LINEAR_DTYPES)})"
                )
            if not weight_is_packed and ld != "int8":
                raise ValueError(
                    f"QuantFuncH3VAE: 4-bit format {fmt!r} requires packed 4-bit weight "
                    f"(or linear_dtype='int8') on {layer_name!r}"
                )
            linear_dtype = ld
        elif not weight_is_packed:
            raise ValueError(
                f"QuantFuncH3VAE: 4-bit format {fmt!r} requires packed 4-bit weight on {layer_name!r}"
            )
    convrot = raw_obj.get("convrot", False)
    if not isinstance(convrot, bool):
        raise ValueError(
            f"QuantFuncH3VAE: convrot must be a boolean on {layer_name!r}, got {convrot!r}"
        )
    gs = raw_obj.get("convrot_groupsize", 256 if convrot else 0)
    if isinstance(gs, bool):
        raise ValueError(
            f"QuantFuncH3VAE: convrot_groupsize must not be a boolean on {layer_name!r}, got {gs!r}"
        )
    if convrot:
        if not _is_power_of_four(gs):
            raise ValueError(
                f"QuantFuncH3VAE: convrot_groupsize must be a power-of-4 int >= 4 on "
                f"{layer_name!r}, got {gs!r}"
            )
        if in_features is not None and in_features % gs != 0:
            raise ValueError(
                f"QuantFuncH3VAE: convrot_groupsize={gs} does not divide in_features="
                f"{in_features} on {layer_name!r}"
            )
    else:
        if gs is not None and gs != 0:
            if not _is_power_of_four(gs):
                raise ValueError(
                    f"QuantFuncH3VAE: invalid convrot_groupsize {gs!r} on {layer_name!r}"
                )
        gs = 0
    if is_4bit_fmt:
        out = {"format": fmt, "is_4bit": True, "convrot": convrot, "convrot_groupsize": gs}
        if linear_dtype is not None:
            out["linear_dtype"] = linear_dtype
        return out
    return {"format": fmt, "convrot": convrot, "convrot_groupsize": gs}


def _decode_scale_tensor_from_bytes(raw_bytes, dtype_name, shape, key_name):
    if dtype_name not in _SCALE_SAFETENSORS_DTYPES:
        raise ValueError(
            f"QuantFuncH3VAE: weight_scale {key_name!r} must be floating-point, got {dtype_name!r}"
        )
    dt_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    t = torch.frombuffer(bytearray(raw_bytes), dtype=dt_map[dtype_name]).reshape(shape).float()
    if t.numel() == 0 or not bool(torch.isfinite(t).all()) or not bool((t > 0).all()):
        raise ValueError(
            f"QuantFuncH3VAE: weight_scale {key_name!r} must contain strictly positive finite values"
        )
    return t


class H3VAECheckpointSpec:
    """Validated structural specification derived from a MiniMax-H3 VAE checkpoint."""

    def __init__(
        self,
        *,
        path,
        arch,
        decoder_prefix,
        block_prefix,
        num_layers,
        quant,
        group_size,
        has_encoder,
        dim,
        ffn_dim,
        heads,
        dim_head,
        latent_channels,
        out_channels,
        vae_ratio,
        vae_ratio_t,
        register_count,
        rope_theta,
        rope_dim_ratio,
        eps,
        post_quant_conv_prefix,
        quant_conv_prefix,
        layer_quants,
        latents_mean,
        latents_std,
        source_config,
        encoder_config,
        is_sealed=False,
        is_4bit=False,
    ):
        self.path = path
        self.arch = arch
        self.decoder_prefix = decoder_prefix
        self.block_prefix = block_prefix
        self.num_layers = num_layers
        self.quant = quant
        self.group_size = group_size
        self.has_encoder = has_encoder
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.heads = heads
        self.dim_head = dim_head
        self.latent_channels = latent_channels
        self.out_channels = out_channels
        self.vae_ratio = vae_ratio
        self.vae_ratio_t = vae_ratio_t
        self.register_count = register_count
        self.rope_theta = rope_theta
        self.rope_dim_ratio = rope_dim_ratio
        self.eps = eps
        self.post_quant_conv_prefix = post_quant_conv_prefix
        self.quant_conv_prefix = quant_conv_prefix
        self.layer_quants = layer_quants
        self.latents_mean = latents_mean
        self.latents_std = latents_std
        self.source_config = source_config
        self.encoder_config = encoder_config
        self.is_sealed = bool(is_sealed)
        self.is_4bit = bool(is_4bit)

    @property
    def requires_native(self):
        return bool(self.is_sealed or self.is_4bit)


def _validate_latent_stats(mean_vals, std_vals, latent_channels):
    try:
        mean_t = torch.as_tensor(mean_vals, dtype=torch.float32).reshape(-1)
        std_t = torch.as_tensor(std_vals, dtype=torch.float32).reshape(-1)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"QuantFuncH3VAE: invalid latents_mean/latents_std values: {exc}") from exc
    if mean_t.numel() != latent_channels or std_t.numel() != latent_channels:
        raise ValueError(
            f"QuantFuncH3VAE: latents_mean/std length ({mean_t.numel()}/{std_t.numel()}) "
            f"does not match latent_channels={latent_channels}"
        )
    if not bool(torch.isfinite(mean_t).all()) or not bool(torch.isfinite(std_t).all()):
        raise ValueError("QuantFuncH3VAE: latents_mean/latents_std must be finite")
    if not bool((std_t > 0).all()):
        raise ValueError("QuantFuncH3VAE: latents_std must be strictly positive")
    return mean_t.tolist(), std_t.tolist()


def _infer_encoder_config(tensors, source_cfg, defaults, latent_channels, *, vae_ratio=None, vae_ratio_t=None):
    eff_ratio = int(defaults["vae_ratio"] if vae_ratio is None else vae_ratio)
    eff_ratio_t = int(defaults["vae_ratio_t"] if vae_ratio_t is None else vae_ratio_t)
    ch_mult = _parse_pos_int_seq(source_cfg, "ch_mult", defaults["ch_mult"])
    default_td = (1,) * len(ch_mult) if eff_ratio_t == 1 else defaults["time_down"]
    enc_cfg = {
        "ch": _parse_pos_int(source_cfg, "ch", defaults["ch"]),
        "ch_mult": ch_mult,
        "space_down": _parse_pos_int_seq(source_cfg, "space_down", defaults["space_down"]),
        "time_down": _parse_pos_int_seq(source_cfg, "time_down", default_td),
        "num_res_blocks": _parse_num_res_blocks(source_cfg, "num_res_blocks", defaults["num_res_blocks"]),
        "in_channels": _parse_pos_int(source_cfg, "in_channels", defaults["in_channels"]),
        "z_channels": int(latent_channels),
    }
    conv_in = tensors.get("encoder.conv_in.weight")
    if conv_in is not None and len(conv_in["shape"]) in (4, 5):
        enc_cfg["conv_in_ndim"] = len(conv_in["shape"])
        enc_cfg["in_channels"] = int(conv_in["shape"][1])
        first_ch = int(conv_in["shape"][0])
        if first_ch <= 0:
            raise ValueError("QuantFuncH3VAE: encoder.conv_in.weight output channels must be positive")
        if first_ch != enc_cfg["ch"] * enc_cfg["ch_mult"][0]:
            lvl_blocks = {}
            for k, info in tensors.items():
                m = _ENC_DOWN_BLOCK_RE.match(k)
                if m and len(info["shape"]) in (4, 5):
                    lvl, blk = int(m.group(1)), int(m.group(2))
                    lvl_blocks.setdefault(lvl, {})[blk] = int(info["shape"][0])
            if lvl_blocks:
                n_lvls = max(lvl_blocks) + 1
                enc_cfg["ch"] = first_ch
                inferred_mult = []
                res_counts = []
                for lvl in range(n_lvls):
                    blks = lvl_blocks.get(lvl, {})
                    if not blks:
                        raise ValueError(f"QuantFuncH3VAE: missing encoder.down.{lvl} blocks")
                    out_c = blks[0]
                    if out_c % first_ch != 0:
                        raise ValueError(
                            f"QuantFuncH3VAE: encoder channel {out_c} not divisible by base ch {first_ch}"
                        )
                    inferred_mult.append(out_c // first_ch)
                    res_counts.append(len(blks))
                enc_cfg["ch_mult"] = tuple(inferred_mult)
                enc_cfg["num_res_blocks"] = (
                    res_counts[0] if len(set(res_counts)) == 1 else tuple(res_counts)
                )
                if "time_down" not in source_cfg and eff_ratio_t == 1:
                    enc_cfg["time_down"] = (1,) * len(enc_cfg["ch_mult"])
    if not (len(enc_cfg["ch_mult"]) == len(enc_cfg["space_down"]) == len(enc_cfg["time_down"])):
        raise ValueError("QuantFuncH3VAE: encoder ch_mult/space_down/time_down lengths must match")
    if math.prod(enc_cfg["time_down"]) != eff_ratio_t:
        raise ValueError(
            f"QuantFuncH3VAE: encoder time_down product {math.prod(enc_cfg['time_down'])} != vae_ratio_t={eff_ratio_t}"
        )
    if math.prod(enc_cfg["space_down"]) != eff_ratio:
        raise ValueError(
            f"QuantFuncH3VAE: encoder space_down product {math.prod(enc_cfg['space_down'])} != vae_ratio={eff_ratio}"
        )
    return enc_cfg


def detect_h3_vae_checkpoint(path, *, validate_scales=True):
    """Detect and fail-closed validate a MiniMax-H3 VAE checkpoint (S1-S7) on a single FD."""
    defaults = _minimax_h3_defaults()

    with _open_validated_safetensors_fd(path) as (fh, file_size):
        tensors, metadata, data_start, _file_size = _parse_safetensors_header_from_fh(fh, file_size)

        # Explicitly reject known non-MiniMax-H3-video/image architectures.
        if "pre_block.attn.zero_k_bias" in tensors:
            raise ValueError(
                "QuantFuncH3VAE: checkpoint is a MiniMax-H3 Audio VAE, not a video/image VAE"
            )
        if any(
            k.startswith((
                "decoder.up_blocks.", "up_blocks.",
                "encoder.down_blocks.", "down_blocks.",
                "decoder.mid.", "model.diffusion_model.",
            ))
            for k in tensors
        ):
            raise ValueError(
                "QuantFuncH3VAE: checkpoint is not a MiniMax-H3 video/image VAE (foreign VAE/DiT keys)"
            )

        # Sealed 4-bit MiniMax-H3 Video VAE (decoder keys renamed/sealed, 5D encoder plaintext).
        if _is_sealed_h3_video_vae_header(metadata, tensors):
            for k in tensors:
                if k.startswith("encoder."):
                    _require_float_tensor(tensors, k)
            conv_out_shape = tensors["encoder.conv_out.weight"]["shape"]
            latent_channels = int(conv_out_shape[0]) // 2
            vae_ratio = int(defaults["vae_ratio"])
            vae_ratio_t = int(defaults["vae_ratio_t"])
            out_channels = int(defaults["out_channels"])
            try:
                encoder_cfg = _infer_encoder_config(
                    tensors,
                    {},
                    defaults,
                    latent_channels,
                    vae_ratio=vae_ratio,
                    vae_ratio_t=vae_ratio_t,
                )
            except ValueError:
                cin_shape = tensors["encoder.conv_in.weight"]["shape"]
                encoder_cfg = {
                    "conv_in_ndim": len(cin_shape),
                    "in_channels": int(cin_shape[1]),
                    "z_channels": latent_channels,
                }
            if defaults["latents_mean"] is not None and len(defaults["latents_mean"]) == latent_channels:
                latents_mean, latents_std = _validate_latent_stats(
                    defaults["latents_mean"], defaults["latents_std"], latent_channels
                )
            else:
                latents_mean = [0.0] * latent_channels
                latents_std = [1.0] * latent_channels
            qc_prefix = None
            for cand in ("", "decoder."):
                if f"{cand}quant_conv.weight" in tensors:
                    qc_prefix = cand
                    break
            return H3VAECheckpointSpec(
                path=os.fspath(path),
                arch="sealed_h3",
                decoder_prefix="",
                block_prefix="",
                num_layers=0,
                quant="quantfunc_sealed",
                group_size=0,
                has_encoder=True,
                dim=0,
                ffn_dim=0,
                heads=0,
                dim_head=int(defaults["dim_head"]),
                latent_channels=latent_channels,
                out_channels=out_channels,
                vae_ratio=vae_ratio,
                vae_ratio_t=vae_ratio_t,
                register_count=0,
                rope_theta=float(defaults["rope_theta"]),
                rope_dim_ratio=float(defaults["rope_dim_ratio"]),
                eps=float(defaults["eps"]),
                post_quant_conv_prefix=None,
                quant_conv_prefix=qc_prefix,
                layer_quants={},
                latents_mean=latents_mean,
                latents_std=latents_std,
                source_config={},
                encoder_config=encoder_cfg,
                is_sealed=True,
                is_4bit=True,
            )

        # Identify architecture purely from actual tensor keys (never from metadata num_layers).
        matches = []
        for raw_arch, dec_pref, blk_pref, rx in (
            ("sol", "decoder.", "decoder.blocks.", _SOL_DEC_BLOCK_RE),
            ("sol", "", "blocks.", _SOL_RAW_BLOCK_RE),
            ("vit3d", "decoder.", "decoder.transformer_blocks.", _VIT_DEC_BLOCK_RE),
            ("vit3d", "", "transformer_blocks.", _VIT_RAW_BLOCK_RE),
        ):
            idxs = sorted({int(m.group(1)) for k in tensors for m in (rx.match(k),) if m})
            if idxs:
                matches.append((raw_arch, dec_pref, blk_pref, idxs))

        if len(matches) != 1:
            raise ValueError(
                "QuantFuncH3VAE: checkpoint does not match a supported MiniMax-H3 video/image VAE layout"
            )
        raw_arch, dec_prefix, block_prefix, block_indices = matches[0]
        if block_indices != list(range(len(block_indices))):
            raise ValueError(
                f"QuantFuncH3VAE: non-contiguous decoder block indices {block_indices!r} "
                f"(expected 0..{len(block_indices) - 1})"
            )
        num_layers = len(block_indices)

        # Parse optional metadata (strict JSON; never trust num_layers from metadata).
        meta_cfg = {}
        if "minimax_h3_video_vae" in metadata:
            raw_h3_meta = metadata["minimax_h3_video_vae"]
            if not isinstance(raw_h3_meta, str):
                raise ValueError("QuantFuncH3VAE: minimax_h3_video_vae metadata must be a JSON string")
            parsed = _strict_json_loads(raw_h3_meta, context="minimax_h3_video_vae metadata")
            if not isinstance(parsed, dict):
                raise ValueError("QuantFuncH3VAE: minimax_h3_video_vae metadata must be a JSON object")
            meta_cfg = parsed

        if "source_config" in meta_cfg:
            if not isinstance(meta_cfg["source_config"], dict):
                raise ValueError("QuantFuncH3VAE: minimax_h3_video_vae.source_config must be a JSON object")
            source_cfg = meta_cfg["source_config"]
        else:
            source_cfg = {}

        if "vit_decoder_kwargs" in source_cfg:
            if not isinstance(source_cfg["vit_decoder_kwargs"], dict):
                raise ValueError("QuantFuncH3VAE: source_config.vit_decoder_kwargs must be a JSON object")
            vit_kw = source_cfg["vit_decoder_kwargs"]
        else:
            vit_kw = {}

        # Parse optional v2 _quantization_metadata.
        v2_layers = {}
        if "_quantization_metadata" in metadata:
            raw_qmeta = metadata["_quantization_metadata"]
            if not isinstance(raw_qmeta, str):
                raise ValueError("QuantFuncH3VAE: _quantization_metadata must be a JSON string")
            qmeta = _strict_json_loads(raw_qmeta, context="_quantization_metadata")
            if not isinstance(qmeta, dict):
                raise ValueError("QuantFuncH3VAE: _quantization_metadata must be a JSON object")
            layers_obj = qmeta.get("layers", {})
            if not isinstance(layers_obj, dict):
                raise ValueError("QuantFuncH3VAE: _quantization_metadata.layers must be a JSON object")
            v2_layers = layers_obj

        # Validate required decoder head/tail keys (both shape AND floating-point dtype).
        x_emb_info = _require_float_tensor(tensors, f"{dec_prefix}x_embedder.weight")
        proj_out_info = _require_float_tensor(tensors, f"{dec_prefix}proj_out.weight")
        if len(x_emb_info["shape"]) != 2 or len(proj_out_info["shape"]) != 2:
            raise ValueError("QuantFuncH3VAE: x_embedder.weight and proj_out.weight must be 2D")
        dim, latent_channels = x_emb_info["shape"]
        out_proj_dim, proj_in = proj_out_info["shape"]
        if dim <= 0 or latent_channels <= 0 or proj_in != dim:
            raise ValueError(
                f"QuantFuncH3VAE: inconsistent decoder dimensions dim={dim}, "
                f"latent_channels={latent_channels}, proj_in={proj_in}"
            )
        _require_float_tensor(tensors, f"{dec_prefix}x_embedder.bias", ((dim,),), optional=True)
        _require_float_tensor(tensors, f"{dec_prefix}norm_out.weight", ((dim,),))
        _require_float_tensor(tensors, f"{dec_prefix}norm_out.bias", ((dim,),), optional=True)
        _require_float_tensor(tensors, f"{dec_prefix}proj_out.bias", ((out_proj_dim,),), optional=True)
        has_mask_token = f"{dec_prefix}mask_token" in tensors
        if has_mask_token:
            _require_float_tensor(tensors, f"{dec_prefix}mask_token")

        w1_key, _w1_suf, w1_entry, w1_packed = _find_h3_linear_weight(tensors, f"{block_prefix}0.ff.w1")
        if w1_entry is None or len(w1_entry["shape"]) != 2:
            raise ValueError(f"QuantFuncH3VAE: missing/invalid '{block_prefix}0.ff.w1.weight'")
        w1_out, w1_cols = w1_entry["shape"]
        w1_in = w1_cols * 2 if w1_packed else w1_cols
        if w1_in != dim or w1_out <= 0 or w1_out % 2 != 0:
            raise ValueError(
                f"QuantFuncH3VAE: invalid ff.w1 shape {w1_entry['shape']!r} (key={w1_key!r}) for dim={dim}"
            )
        ffn_dim = w1_out // 2

        reg_info = _require_float_tensor(tensors, f"{dec_prefix}register_tokens", optional=True)
        if reg_info is not None:
            reg_shape = reg_info["shape"]
            if len(reg_shape) not in (2, 3) or reg_shape[-1] != dim or (len(reg_shape) == 3 and reg_shape[0] != 1):
                raise ValueError(f"QuantFuncH3VAE: invalid register_tokens shape {reg_shape!r}")
            register_count = int(reg_shape[-2])
        else:
            register_count = 0

        # Derive heads & dim_head with strict type validation.
        if "dim_head" in vit_kw or "heads" in vit_kw:
            dh = vit_kw.get("dim_head")
            hd = vit_kw.get("heads")
            if type(dh) is not int or type(hd) is not int or dh <= 0 or hd <= 0 or hd * dh != dim:
                raise ValueError(
                    f"QuantFuncH3VAE: invalid vit_decoder_kwargs dim_head={dh!r}, heads={hd!r} for dim={dim}"
                )
            dim_head, heads = dh, hd
        else:
            dim_head = int(defaults["dim_head"])
            if dim % dim_head != 0:
                raise ValueError(
                    f"QuantFuncH3VAE: dim={dim} is not divisible by default dim_head={dim_head}"
                )
            heads = dim // dim_head

        vae_ratio = _parse_pos_int(source_cfg, "vae_ratio", defaults["vae_ratio"])
        out_channels = _parse_pos_int(source_cfg, "out_ch", defaults["out_channels"])
        if "vae_ratio_t" in source_cfg:
            vae_ratio_t = _parse_pos_int(source_cfg, "vae_ratio_t", defaults["vae_ratio_t"])
        elif raw_arch != "sol" and out_proj_dim == out_channels * vae_ratio * vae_ratio:
            vae_ratio_t = 1
        else:
            vae_ratio_t = int(defaults["vae_ratio_t"])
        expected_out_proj = out_channels * vae_ratio_t * vae_ratio * vae_ratio
        if out_proj_dim != expected_out_proj:
            raise ValueError(
                f"QuantFuncH3VAE: proj_out dim {out_proj_dim} != expected {expected_out_proj}"
            )
        if raw_arch == "sol" and vae_ratio_t == 1:
            raise ValueError("QuantFuncH3VAE: lightweight video VAE does not support vae_ratio_t=1")

        # Dual-prefix post_quant_conv probing (4D allowed ONLY on image variants; video variants stay strictly 5D/2D).
        is_image_proj = (raw_arch != "sol" and vae_ratio_t == 1)
        pqc_shapes = (
            ((latent_channels, latent_channels, 1, 1, 1),
             (latent_channels, latent_channels, 1, 1),
             (latent_channels, latent_channels))
            if is_image_proj
            else ((latent_channels, latent_channels, 1, 1, 1), (latent_channels, latent_channels))
        )
        pqc_prefix = None
        pqc_info = None
        for cand in (dec_prefix, ""):
            k_pqc = f"{cand}post_quant_conv.weight"
            if k_pqc in tensors:
                pqc_info = _require_float_tensor(tensors, k_pqc, pqc_shapes)
                _require_float_tensor(tensors, f"{cand}post_quant_conv.bias", ((latent_channels,),), optional=True)
                pqc_prefix = cand
                break
        if pqc_prefix is None and raw_arch != "sol":
            raise ValueError("QuantFuncH3VAE: ViT VAE checkpoint is missing post_quant_conv.weight")

        if raw_arch == "sol":
            arch = "sol"
        elif vae_ratio_t == 1:
            pqc_ndim = len(pqc_info["shape"])
            if pqc_ndim in (4, 2) or has_mask_token or dim == 1024 or num_layers == 24:
                arch = "vit2d"
            else:
                arch = "ph3_vit"
        else:
            arch = "vit3d"

        rope_theta = _parse_pos_float(vit_kw, "rope_theta", defaults["rope_theta"])
        default_rope_ratio = 0.5 if arch == "vit2d" else float(defaults["rope_dim_ratio"])
        rope_dim_ratio = _parse_pos_float(vit_kw, "rope_dim_ratio", default_rope_ratio)
        rot_dim = int(round(dim_head * rope_dim_ratio))
        rope_div = 4 if arch == "vit2d" else 6
        if rot_dim <= 0 or rot_dim > dim_head or rot_dim % rope_div != 0:
            raise ValueError(
                f"QuantFuncH3VAE: invalid rotary config arch={arch!r} theta={rope_theta!r}, "
                f"ratio={rope_dim_ratio!r}, dim_head={dim_head}"
            )
        eps = float(defaults["eps"])

        has_encoder = "encoder.conv_in.weight" in tensors
        qc_prefix = None
        if has_encoder:
            for k in tensors:
                if k.startswith("encoder."):
                    _require_float_tensor(tensors, k)
            conv_in_ndim = len(tensors["encoder.conv_in.weight"]["shape"])
            if vae_ratio_t > 1:
                if conv_in_ndim != 5:
                    raise ValueError(
                        f"QuantFuncH3VAE: Video VAE requires 5D encoder.conv_in.weight, got {conv_in_ndim}D"
                    )
                qc_shapes = (
                    (2 * latent_channels, 2 * latent_channels, 1, 1, 1),
                    (2 * latent_channels, 2 * latent_channels),
                )
            elif conv_in_ndim == 5:
                qc_shapes = (
                    (2 * latent_channels, 2 * latent_channels, 1, 1, 1),
                    (2 * latent_channels, 2 * latent_channels),
                )
            elif conv_in_ndim == 4:
                qc_shapes = (
                    (2 * latent_channels, 2 * latent_channels, 1, 1),
                    (2 * latent_channels, 2 * latent_channels),
                )
            else:
                raise ValueError(
                    f"QuantFuncH3VAE: unsupported encoder.conv_in.weight rank {conv_in_ndim}D"
                )
            for cand in ("", dec_prefix):
                k_qc = f"{cand}quant_conv.weight"
                if k_qc in tensors:
                    _require_float_tensor(tensors, k_qc, qc_shapes)
                    _require_float_tensor(tensors, f"{cand}quant_conv.bias", ((2 * latent_channels,),), optional=True)
                    qc_prefix = cand
                    break
            if qc_prefix is None:
                raise ValueError("QuantFuncH3VAE: checkpoint has encoder but is missing quant_conv.weight")

        # Validate every .comfy_quant tensor on the SAME open file handle.
        comfy_quant_map = {}
        for k, info in tensors.items():
            if not k.endswith(".comfy_quant"):
                continue
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            if nbytes <= 0 or nbytes > _MAX_COMFY_QUANT_BYTES:
                raise ValueError(
                    f"QuantFuncH3VAE: .comfy_quant tensor {k!r} size {nbytes} exceeds "
                    f"limit 1..{_MAX_COMFY_QUANT_BYTES}"
                )
            if info["dtype"] not in ("U8", "I8"):
                raise ValueError(
                    f"QuantFuncH3VAE: .comfy_quant tensor {k!r} must be U8/I8, got {info['dtype']!r}"
                )
            raw_cq = _read_tensor_bytes(fh, data_start, info)
            try:
                cq_text = raw_cq.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"QuantFuncH3VAE: .comfy_quant tensor {k!r} is not valid UTF-8: {exc}"
                ) from exc
            cq_obj = _strict_json_loads(cq_text, context=f".comfy_quant ({k})")
            layer_base = k[: -len(".comfy_quant")]
            _wk, _wsuf, w_info, w_packed = _find_h3_linear_weight(tensors, layer_base)
            in_f = (
                int(w_info["shape"][1]) * (2 if w_packed else 1)
                if (w_info is not None and len(w_info["shape"]) == 2)
                else None
            )
            comfy_quant_map[layer_base] = _parse_quant_descriptor(
                cq_obj, layer_base, in_features=in_f, allow_4bit=True, weight_is_packed=w_packed
            )

        v2_quant_map = {}
        for layer_base, desc in v2_layers.items():
            _wk, _wsuf, w_info, w_packed = _find_h3_linear_weight(tensors, layer_base)
            in_f = (
                int(w_info["shape"][1]) * (2 if w_packed else 1)
                if (w_info is not None and len(w_info["shape"]) == 2)
                else None
            )
            v2_quant_map[layer_base] = _parse_quant_descriptor(
                desc, layer_base, in_features=in_f, allow_4bit=True, weight_is_packed=w_packed
            )

        # Validate every block's dense vectors, biases, and linear weights/scales.
        layer_quants = {}
        any_int8 = False
        any_4bit = False
        any_convrot = False
        detected_gs = 0

        for idx in range(num_layers):
            bp = f"{block_prefix}{idx}."
            for vec_name in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
                _require_float_tensor(tensors, bp + vec_name, ((dim,),))
            for proj_rel, exp_out, exp_in in (
                ("attn.to_qkv", 3 * dim, dim),
                ("attn.to_out", dim, dim),
                ("ff.w1", 2 * ffn_dim, dim),
                ("ff.w2", dim, ffn_dim),
            ):
                layer_base = bp + proj_rel
                wk, wsuf, w_info, is_packed_4bit = _find_h3_linear_weight(tensors, layer_base)
                if w_info is None:
                    raise ValueError(f"QuantFuncH3VAE: missing weight tensor '{layer_base}.weight'")
                _require_float_tensor(tensors, f"{layer_base}.bias", ((exp_out,),), optional=True)
                w_dtype = w_info["dtype"]
                if is_packed_4bit:
                    if exp_in % 2 != 0 or w_info["shape"] != (exp_out, exp_in // 2):
                        raise ValueError(
                            f"QuantFuncH3VAE: packed 4-bit weight {wk!r} shape {w_info['shape']!r} "
                            f"!= ({exp_out}, {exp_in // 2})"
                        )
                    any_4bit = True
                    scales = _find_h3_4bit_scales(tensors, layer_base)
                    if not scales:
                        raise ValueError(
                            f"QuantFuncH3VAE: 4-bit weight {wk!r} is missing required scale tensor"
                        )
                    for sk, s_info in scales:
                        if s_info["dtype"] not in _FOURBIT_SCALE_SAFETENSORS_DTYPES:
                            raise ValueError(
                                f"QuantFuncH3VAE: 4-bit scale {sk!r} has unsupported dtype {s_info['dtype']!r}"
                            )
                        if validate_scales and s_info["dtype"] in _SCALE_SAFETENSORS_DTYPES:
                            raw_s = _read_tensor_bytes(fh, data_start, s_info)
                            _decode_scale_tensor_from_bytes(raw_s, s_info["dtype"], s_info["shape"], sk)
                    qdesc = comfy_quant_map.get(layer_base) or v2_quant_map.get(layer_base)
                    if qdesc is None:
                        qdesc = {"format": "quantfunc_4bit", "is_4bit": True, "convrot": False, "convrot_groupsize": 0}
                    else:
                        qdesc = _parse_quant_descriptor(
                            qdesc, layer_base, in_features=exp_in, allow_4bit=True, weight_is_packed=True
                        )
                        any_convrot = True
                        if detected_gs == 0:
                            detected_gs = qdesc["convrot_groupsize"]
                    layer_quants[layer_base] = qdesc
                elif w_dtype == "I8":
                    if w_info["shape"] != (exp_out, exp_in):
                        raise ValueError(
                            f"QuantFuncH3VAE: weight {wk!r} shape {w_info['shape']!r} != ({exp_out}, {exp_in})"
                        )
                    any_int8 = True
                    sk = f"{layer_base}.weight_scale"
                    if sk not in tensors:
                        raise ValueError(f"QuantFuncH3VAE: I8 weight {wk!r} is missing {sk!r}")
                    s_info = tensors[sk]
                    if s_info["dtype"] not in _SCALE_SAFETENSORS_DTYPES:
                        raise ValueError(
                            f"QuantFuncH3VAE: weight_scale {sk!r} must be floating-point, got {s_info['dtype']!r}"
                        )
                    if s_info["shape"] not in ((), (1,), (exp_out,), (exp_out, 1)):
                        raise ValueError(
                            f"QuantFuncH3VAE: invalid weight_scale shape {s_info['shape']!r} for {wk!r}"
                        )
                    if validate_scales:
                        raw_s = _read_tensor_bytes(fh, data_start, s_info)
                        _decode_scale_tensor_from_bytes(raw_s, s_info["dtype"], s_info["shape"], sk)
                    qdesc = comfy_quant_map.get(layer_base) or v2_quant_map.get(layer_base)
                    if qdesc is None:
                        qdesc = {"format": "int8_tensorwise", "convrot": False, "convrot_groupsize": 0}
                    else:
                        qdesc = _parse_quant_descriptor(
                            qdesc, layer_base, in_features=exp_in, allow_4bit=True, weight_is_packed=False
                        )
                    if qdesc.get("is_4bit"):
                        any_4bit = True
                    if qdesc["convrot"]:
                        any_convrot = True
                        if detected_gs == 0:
                            detected_gs = qdesc["convrot_groupsize"]
                    layer_quants[layer_base] = qdesc
                elif w_dtype in _DENSE_SAFETENSORS_DTYPES:
                    if wsuf != ".weight" or w_info["shape"] != (exp_out, exp_in):
                        raise ValueError(
                            f"QuantFuncH3VAE: weight {wk!r} shape {w_info['shape']!r} != ({exp_out}, {exp_in})"
                        )
                    if layer_base in comfy_quant_map or layer_base in v2_quant_map:
                        raise ValueError(
                            f"QuantFuncH3VAE: dense weight {wk!r} ({w_dtype}) unexpectedly has quantization metadata"
                        )
                    layer_quants[layer_base] = None
                else:
                    raise ValueError(
                        f"QuantFuncH3VAE: unsupported weight dtype {w_dtype!r} on {wk!r}"
                    )

        # Resolve latents_mean / latents_std by priority: tensor > metadata > upstream defaults.
        if ("latents_mean" in tensors) != ("latents_std" in tensors):
            raise ValueError(
                "QuantFuncH3VAE: checkpoint must include both latents_mean and latents_std tensors or neither"
            )
        if "latents_mean" in tensors and "latents_std" in tensors:
            m_info = _require_float_tensor(tensors, "latents_mean")
            s_info = _require_float_tensor(tensors, "latents_std")
            dt_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
            m_t = torch.frombuffer(
                bytearray(_read_tensor_bytes(fh, data_start, m_info)),
                dtype=dt_map[m_info["dtype"]],
            ).reshape(m_info["shape"]).float()
            s_t = torch.frombuffer(
                bytearray(_read_tensor_bytes(fh, data_start, s_info)),
                dtype=dt_map[s_info["dtype"]],
            ).reshape(s_info["shape"]).float()
            latents_mean, latents_std = _validate_latent_stats(m_t, s_t, latent_channels)
        elif "latents_mean" in meta_cfg and "latents_std" in meta_cfg:
            latents_mean, latents_std = _validate_latent_stats(
                meta_cfg["latents_mean"], meta_cfg["latents_std"], latent_channels
            )
        elif defaults["latents_mean"] is not None and len(defaults["latents_mean"]) == latent_channels:
            latents_mean, latents_std = _validate_latent_stats(
                defaults["latents_mean"], defaults["latents_std"], latent_channels
            )
        else:
            latents_mean = [0.0] * latent_channels
            latents_std = [1.0] * latent_channels

    if any_4bit:
        quant = "quantfunc_4bit"
    elif any_int8:
        quant = "int8_convrot" if any_convrot else "int8_tensorwise"
    else:
        quant = "dense"

    encoder_cfg = (
        _infer_encoder_config(
            tensors, source_cfg, defaults, latent_channels,
            vae_ratio=vae_ratio, vae_ratio_t=vae_ratio_t,
        )
        if has_encoder
        else None
    )

    return H3VAECheckpointSpec(
        path=os.fspath(path),
        arch=arch,
        decoder_prefix=dec_prefix,
        block_prefix=block_prefix,
        num_layers=num_layers,
        quant=quant,
        group_size=detected_gs,
        has_encoder=has_encoder,
        dim=dim,
        ffn_dim=ffn_dim,
        heads=heads,
        dim_head=dim_head,
        latent_channels=latent_channels,
        out_channels=out_channels,
        vae_ratio=vae_ratio,
        vae_ratio_t=vae_ratio_t,
        register_count=register_count,
        rope_theta=rope_theta,
        rope_dim_ratio=rope_dim_ratio,
        eps=eps,
        post_quant_conv_prefix=pqc_prefix,
        quant_conv_prefix=qc_prefix,
        layer_quants=layer_quants,
        latents_mean=latents_mean,
        latents_std=latents_std,
        source_config=source_cfg,
        encoder_config=encoder_cfg,
        is_sealed=False,
        is_4bit=any_4bit,
    )


# -- INT8 ConvRot linear & fused activation/RoPE primitives -------------------

def regular_orthogonal_matrix(group_size, device=None, dtype=torch.float32):
    """Build normalized regular orthogonal transform matrix H_g = H_4^(kron log4(g)) / sqrt(g)."""
    if not _is_power_of_four(group_size):
        raise ValueError(f"QuantFuncH3VAE: group_size must be a power-of-4 int >= 4, got {group_size!r}")
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (group_size, str(dev), dtype)
    with _ORTHO_CACHE_LOCK:
        cached = _ORTHO_CACHE.get(key)
        if cached is not None:
            return cached
    base = torch.tensor(
        [[1.0, 1.0, 1.0, -1.0],
         [1.0, 1.0, -1.0, 1.0],
         [1.0, -1.0, 1.0, 1.0],
         [-1.0, 1.0, 1.0, 1.0]],
        dtype=torch.float32,
        device=dev,
    )
    mat = base
    cur = 4
    while cur < group_size:
        mat = torch.kron(mat, base)
        cur *= 4
    mat = (mat / math.sqrt(float(group_size))).to(dtype=dtype)
    with _ORTHO_CACHE_LOCK:
        if len(_ORTHO_CACHE) >= _GEOM_CACHE_MAX_ENTRIES * 2:
            _ORTHO_CACHE.pop(next(iter(_ORTHO_CACHE)), None)
        _ORTHO_CACHE[key] = mat
    return mat


def rotate_activation(x, group_size):
    """Apply online group-wise regular orthogonal rotation to activation tensor [..., K]."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"QuantFuncH3VAE: features {k} not divisible by group_size {group_size}")
    h = regular_orthogonal_matrix(group_size, device=x.device, dtype=x.dtype)
    n_groups = k // group_size
    return torch.matmul(x.reshape(-1, n_groups, group_size), h).reshape(orig_shape)


def _apply_input_act(x, input_act, input_act_weight=None, input_act_eps=0.0):
    if input_act in (None, "none"):
        return x
    if input_act == "rms_norm":
        if input_act_weight is None:
            raise ValueError("QuantFuncH3VAE: input_act='rms_norm' requires input_act_weight")
        w = input_act_weight.to(device=x.device, dtype=x.dtype)
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), weight=w, eps=float(input_act_eps))
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(input_act_eps))
        return (xf * inv).to(x.dtype) * w
    if input_act == "swiglu":
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
    if input_act == "gelu_tanh":
        return F.gelu(x, approximate="tanh")
    raise ValueError(f"QuantFuncH3VAE: unsupported input_act {input_act!r}")


def fused_int8_linear(
    x,
    weight,
    weight_scale,
    bias=None,
    *,
    out_dtype=None,
    convrot=False,
    convrot_groupsize=256,
    input_act=None,
    input_act_weight=None,
    input_act_eps=0.0,
    residual=None,
    residual_scale=None,
    use_comfy_kitchen=True,
):
    """INT8 linear projection with explicit out_dtype, fused CUDA path, and pure PyTorch fallbacks."""
    if residual is not None and residual_scale is None:
        raise ValueError("QuantFuncH3VAE: residual requires residual_scale")
    target_out_dtype = x.dtype if out_dtype is None else out_dtype

    ck = _get_comfy_kitchen() if use_comfy_kitchen else None
    if (
        ck is not None
        and callable(getattr(ck, "int8_linear", None))
        and _is_cuda_tensor(x)
        and _cuda_supports_int8_fast(x.device)
    ):
        w_arg = weight if weight.device == x.device else weight.to(device=x.device)
        ws_arg = (
            weight_scale
            if (weight_scale.device == x.device and weight_scale.dtype == torch.float32)
            else weight_scale.to(device=x.device, dtype=torch.float32)
        )
        b_arg = (
            None
            if bias is None
            else (
                bias
                if (bias.device == x.device and bias.dtype == target_out_dtype)
                else bias.to(device=x.device, dtype=target_out_dtype)
            )
        )
        iaw_arg = (
            None
            if input_act_weight is None
            else (
                input_act_weight
                if (input_act_weight.device == x.device and input_act_weight.dtype == x.dtype)
                else input_act_weight.to(device=x.device, dtype=x.dtype)
            )
        )
        rs_arg = (
            None
            if residual_scale is None
            else (
                residual_scale
                if (residual_scale.device == x.device and residual_scale.dtype == target_out_dtype)
                else residual_scale.to(device=x.device, dtype=target_out_dtype)
            )
        )
        return ck.int8_linear(
            x,
            w_arg,
            ws_arg,
            bias=b_arg,
            out_dtype=target_out_dtype,
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
            input_act=input_act,
            input_act_weight=iaw_arg,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=rs_arg,
        )

    # Pure PyTorch fallback path.
    x_act = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
    if convrot:
        x_act = rotate_activation(x_act, convrot_groupsize)

    orig_shape = x_act.shape
    x_2d = x_act.reshape(-1, orig_shape[-1])
    m, k = x_2d.shape
    n, k_w = weight.shape
    if k != k_w:
        raise ValueError(f"QuantFuncH3VAE: inner dim mismatch {k} != {k_w}")

    if (
        _is_cuda_tensor(x_2d)
        and m > 0
        and n % 8 == 0
        and k % 8 == 0
        and hasattr(torch, "_int_mm")
        and _cuda_supports_int8_fast(x_2d.device)
    ):
        # Path A: CUDA torch._int_mm with column-major weight.t() view and M<=16 zero-pad to 17.
        x_scale = x_2d.abs().max(dim=-1, keepdim=True).values.float().clamp_min(1e-30) / 127.0
        x_q = (x_2d.float() / x_scale).round().clamp(-128.0, 127.0).to(torch.int8)
        x_q_mm = F.pad(x_q, (0, 0, 0, 17 - m)) if m <= 16 else x_q
        w_col_major = weight.to(device=x_2d.device).contiguous().t()
        acc = torch._int_mm(x_q_mm, w_col_major)[:m]
        ws = weight_scale.to(device=x_2d.device, dtype=torch.float32).reshape(1, -1)
        out_2d = acc.float() * x_scale * ws
        if bias is not None:
            out_2d = out_2d + bias.to(device=x_2d.device, dtype=torch.float32).reshape(1, -1)
        out = out_2d.to(target_out_dtype).reshape(*orig_shape[:-1], n)
    else:
        # Path B: general CPU / non-multiple-of-8 fallback with fallback dequantization.
        work_dt = torch.float32 if not _is_cuda_tensor(x_2d) else target_out_dtype
        ws = weight_scale.to(device=x_2d.device, dtype=torch.float32)
        if ws.ndim == 1 and ws.numel() == n:
            ws = ws.unsqueeze(1)
        w_f = (weight.to(device=x_2d.device, dtype=torch.float32) * ws).to(work_dt)
        b_f = bias.to(device=x_2d.device, dtype=work_dt) if bias is not None else None
        out = F.linear(x_2d.to(work_dt), w_f, b_f).to(target_out_dtype).reshape(*orig_shape[:-1], n)

    if residual is not None:
        res_t = residual.to(device=out.device, dtype=target_out_dtype)
        rscale_t = residual_scale.to(device=out.device, dtype=target_out_dtype)
        out = torch.addcmul(res_t, out, rscale_t)
    return out


class Int8ConvRotLinear(nn.Module):
    """INT8 linear layer locking weight=int8 and weight_scale=float32 across _apply/device casts."""

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        *,
        convrot=False,
        convrot_groupsize=256,
        dtype=torch.float16,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.convrot = bool(convrot)
        self.convrot_groupsize = int(convrot_groupsize) if self.convrot else 0
        with torch.inference_mode(False), torch.no_grad():
            self.register_buffer(
                "weight",
                torch.zeros((self.out_features, self.in_features), dtype=torch.int8),
            )
            self.register_buffer(
                "weight_scale",
                torch.ones((self.out_features, 1), dtype=torch.float32),
            )
            if bias:
                self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype), requires_grad=False)
            else:
                self.register_parameter("bias", None)

    def _apply(self, fn, recurse=True):
        with torch.inference_mode(False), torch.no_grad():
            probe_dev = self.weight.device if self.weight is not None else torch.device("cpu")
            target_device = fn(torch.empty(0, dtype=torch.float32, device=probe_dev)).device
            if self.weight is not None:
                self._buffers["weight"] = _as_non_inference(self.weight, device=target_device, dtype=torch.int8)
            if self.weight_scale is not None:
                self._buffers["weight_scale"] = _as_non_inference(
                    self.weight_scale, device=target_device, dtype=torch.float32
                )
            if self.bias is not None:
                if callable(getattr(self.bias, "is_inference", None)) and self.bias.is_inference():
                    self.register_parameter("bias", nn.Parameter(fn(self.bias.clone()), requires_grad=False))
                else:
                    self.bias.data = fn(self.bias.data)
                    if self.bias.grad is not None:
                        self.bias.grad.data = fn(self.bias.grad.data)
        return self

    def forward(
        self,
        x,
        *,
        input_act=None,
        input_act_weight=None,
        input_act_eps=0.0,
        residual=None,
        residual_scale=None,
        use_comfy_kitchen=True,
    ):
        return fused_int8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            out_dtype=x.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            input_act=input_act,
            input_act_weight=input_act_weight,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=residual_scale,
            use_comfy_kitchen=use_comfy_kitchen,
        )


def _apply_split_half_rope_eager(x, freqs_cis, rot_dim):
    head_dim = x.shape[-1]
    rot = head_dim if not rot_dim else int(rot_dim)
    half = rot // 2
    x_rot = x[..., :rot].float()
    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]
    fc = freqs_cis.to(device=x.device, dtype=torch.float32)
    y0 = x0 * fc[..., 0, 0] + x1 * fc[..., 0, 1]
    y1 = x0 * fc[..., 1, 0] + x1 * fc[..., 1, 1]
    if rot < head_dim:
        return torch.cat([y0.to(x.dtype), y1.to(x.dtype), x[..., rot:]], dim=-1)
    return torch.cat([y0.to(x.dtype), y1.to(x.dtype)], dim=-1)


def fused_rms_rope_split_half(
    q,
    k,
    freqs_cis,
    qk_scale,
    *,
    eps=1e-5,
    rot_dim=0,
    inplace=True,
    use_comfy_kitchen=True,
):
    """Apply per-head rms_norm + partial split-half RoPE to packed Q and K [B, S, H, D]."""
    ck = _get_comfy_kitchen() if use_comfy_kitchen else None
    scale_d = qk_scale.to(device=q.device, dtype=q.dtype)
    if ck is not None:
        fn = (
            getattr(ck, "rms_rope_split_half_", None)
            if (inplace and not torch.is_grad_enabled())
            else getattr(ck, "rms_rope_split_half", None)
        )
        if callable(fn):
            return fn(q, k, freqs_cis, scale_d, epsilon=float(eps), rot_dim=int(rot_dim))

    q_norm = _apply_input_act(q, "rms_norm", scale_d, eps)
    k_norm = _apply_input_act(k, "rms_norm", scale_d, eps)
    q_out = _apply_split_half_rope_eager(q_norm, freqs_cis, rot_dim)
    k_out = _apply_split_half_rope_eager(k_norm, freqs_cis, rot_dim)
    if inplace and not torch.is_grad_enabled():
        q.copy_(q_out)
        k.copy_(k_out)
        return q, k
    return q_out, k_out


# -- Sol 3D shifted-window geometry & periodic 3D RoPE LUT --------------------

class SolAttnBucket:
    def __init__(self, query_length, key_length, q_idx, k_idx):
        self.query_length = int(query_length)
        self.key_length = int(key_length)
        self.sequences = int(q_idx.shape[0])
        self.q_idx = q_idx
        self.k_idx = k_idx


class SolWindowPlan:
    def __init__(self, t, h, w, globals_per_block, pixels, num_globals, rows, local_buckets, global_buckets):
        self.t = int(t)
        self.h = int(h)
        self.w = int(w)
        self.globals_per_block = int(globals_per_block)
        self.pixels = int(pixels)
        self.num_globals = int(num_globals)
        self.rows = int(rows)
        self.local = local_buckets
        self.global_buckets = global_buckets


def build_shifted_window_3d_plan(
    t,
    h,
    w,
    *,
    window_time=5,
    window_spatial=16,
    time_shift=2,
    globals_per_block=5,
):
    """Build exact lightweight video VAE 3D shifted-window local & global attention buckets (cached)."""
    t, h, w = int(t), int(h), int(w)
    window_time, window_spatial = int(window_time), int(window_spatial)
    time_shift, globals_per_block = int(time_shift), int(globals_per_block)
    if t <= 0 or h <= 0 or w <= 0 or globals_per_block <= 0:
        raise ValueError("QuantFuncH3VAE: T, H, W, and globals_per_block must be positive")

    key = (t, h, w, window_time, window_spatial, time_shift, globals_per_block)
    with _GEOM_CACHE_LOCK:
        hit = _GEOM_CACHE.get(key)
        if hit is not None:
            _GEOM_CACHE.move_to_end(key)
            return hit

    hw = h * w
    n_pixels = t * hw
    nb = (t + window_time - 1) // window_time
    n_globals = nb * globals_per_block
    rows = n_pixels + n_globals

    def _finish_buckets(bucket_map, sort_desc):
        items = []
        for (sq, sk), (q_list, k_list) in bucket_map.items():
            q_t = torch.tensor(q_list, dtype=torch.long)
            k_t = torch.tensor(k_list, dtype=torch.long)
            items.append(SolAttnBucket(sq, sk, q_t, k_t))
        if sort_desc:
            items.sort(key=lambda b: (b.query_length * b.key_length, b.query_length, b.key_length), reverse=True)
        return tuple(items)

    local_by_parity = []
    for parity in (0, 1):
        s = (window_spatial // 2) if parity else 0
        st = time_shift if parity else 0
        nt = (t + st + window_time - 1) // window_time
        nh = (h + s + window_spatial - 1) // window_spatial
        nw = (w + s + window_spatial - 1) // window_spatial
        bm = {}
        for tw in range(nt):
            t0 = max(0, tw * window_time - st)
            t1 = min(t, (tw + 1) * window_time - st)
            if t0 >= t1:
                continue
            b0 = t0 // window_time
            b1 = (t1 - 1) // window_time
            g_tail = [
                n_pixels + b * globals_per_block + j
                for b in range(b0, b1 + 1)
                for j in range(globals_per_block)
            ]
            for yw in range(nh):
                y0 = max(0, yw * window_spatial - s)
                y1 = min(h, (yw + 1) * window_spatial - s)
                if y0 >= y1:
                    continue
                for xw in range(nw):
                    x0 = max(0, xw * window_spatial - s)
                    x1 = min(w, (xw + 1) * window_spatial - s)
                    if x0 >= x1:
                        continue
                    q_seq = [
                        (tt * h + yy) * w + xx
                        for tt in range(t0, t1)
                        for yy in range(y0, y1)
                        for xx in range(x0, x1)
                    ]
                    k_seq = q_seq + g_tail
                    entry = bm.setdefault((len(q_seq), len(k_seq)), ([], []))
                    entry[0].append(q_seq)
                    entry[1].append(k_seq)
        local_by_parity.append(_finish_buckets(bm, sort_desc=True))

    gbm = {}
    for b in range(nb):
        q_seq = [n_pixels + b * globals_per_block + j for j in range(globals_per_block)]
        first = b * window_time * hw
        last = min((b + 1) * window_time, t) * hw
        k_seq = list(range(first, last)) + q_seq
        entry = gbm.setdefault((len(q_seq), len(k_seq)), ([], []))
        entry[0].append(q_seq)
        entry[1].append(k_seq)
    global_buckets = _finish_buckets(gbm, sort_desc=False)

    plan = SolWindowPlan(
        t, h, w, globals_per_block, n_pixels, n_globals, rows,
        tuple(local_by_parity), global_buckets,
    )
    with _GEOM_CACHE_LOCK:
        if len(_GEOM_CACHE) >= _GEOM_CACHE_MAX_ENTRIES:
            _GEOM_CACHE.popitem(last=False)
        _GEOM_CACHE[key] = plan
    return plan


def _get_periodic_3d_rope_base_lut(window_time, window_spatial, rot_dim, rope_theta, device, dtype):
    dev = torch.device(device)
    key = (int(window_time), int(window_spatial), int(rot_dim), float(rope_theta), str(dev), dtype)
    with _ROPE_LUT_CACHE_LOCK:
        hit = _ROPE_LUT_CACHE.get(key)
        if hit is not None:
            return hit

    freq_dim = rot_dim // 6
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(freq_dim, dtype=torch.float64) / float(freq_dim)))
    c_t = ((torch.arange(window_time, dtype=torch.float64) + 0.5) / float(window_time)) * 2.0 - 1.0
    c_y = ((torch.arange(window_spatial, dtype=torch.float64) + 0.5) / float(window_spatial)) * 2.0 - 1.0
    c_x = ((torch.arange(window_spatial, dtype=torch.float64) + 0.5) / float(window_spatial)) * 2.0 - 1.0
    grid = torch.stack(torch.meshgrid(c_t, c_y, c_x, indexing="ij"), dim=-1).reshape(-1, 3)
    angles = (2.0 * math.pi) * grid[:, :, None] * inv_freq[None, None, :]
    angles = angles.reshape(grid.shape[0], -1)
    c = torch.cos(angles).to(torch.float32)
    s = torch.sin(angles).to(torch.float32)
    lut = torch.stack([c, -s, s, c], dim=-1).reshape(grid.shape[0], 1, rot_dim // 2, 2, 2)
    lut = lut.to(device=dev, dtype=dtype)

    with _ROPE_LUT_CACHE_LOCK:
        if len(_ROPE_LUT_CACHE) >= _GEOM_CACHE_MAX_ENTRIES * 2:
            _ROPE_LUT_CACHE.pop(next(iter(_ROPE_LUT_CACHE)), None)
        _ROPE_LUT_CACHE[key] = lut
    return lut


def build_periodic_3d_rope_table(
    t,
    h,
    w,
    *,
    window_time=5,
    window_spatial=16,
    time_shift=2,
    rot_dim=48,
    rope_theta=100.0,
    parity=0,
    t_global_offset=0,
    num_globals=0,
    device=None,
    dtype=torch.float32,
):
    """Build [1, T*H*W + num_globals, 1, rot_dim//2, 2, 2] periodic 3D RoPE table with identity globals."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    base_lut = _get_periodic_3d_rope_base_lut(window_time, window_spatial, rot_dim, rope_theta, dev, dtype)
    s = (window_spatial // 2) if parity else 0
    st = time_shift if parity else 0
    tm = (torch.arange(t, device=dev, dtype=torch.long) + int(t_global_offset) + st) % window_time
    ym = (torch.arange(h, device=dev, dtype=torch.long) + s) % window_spatial
    xm = (torch.arange(w, device=dev, dtype=torch.long) + s) % window_spatial
    lut_idx = ((tm[:, None, None] * window_spatial + ym[None, :, None]) * window_spatial + xm[None, None, :]).reshape(-1)
    freqs_pix = base_lut.index_select(0, lut_idx)
    if num_globals > 0:
        eye = torch.eye(2, device=dev, dtype=dtype).view(1, 1, 1, 2, 2).expand(
            int(num_globals), 1, rot_dim // 2, 2, 2
        )
        freqs = torch.cat([freqs_pix, eye], dim=0)
    else:
        freqs = freqs_pix
    return freqs.unsqueeze(0)


# -- Memory-adaptive planners & strictly monotonic OOM backoff ----------------

def plan_ffn_chunk_rows(free_vram, rows, dim, ffn_dim, dtype, batch_size=1):
    """Choose row-chunk slice size keeping FFN temporary peak bounded while feeding Tensor Cores."""
    rows = max(1, int(rows))
    eb = _torch_dtype_size(dtype)
    bytes_per_row = max(1, int(batch_size) * (2 * int(ffn_dim) * eb + int(ffn_dim) + int(dim) * eb))
    if free_vram is None or free_vram <= 0:
        cap = min(_MAX_FFN_CHUNK_ROWS, max(_MIN_FFN_CHUNK_ROWS, 8192))
        return min(rows, cap)
    ffn_budget = min(512 * 1024 * 1024, max(bytes_per_row, int(free_vram * 0.25)))
    raw = int(ffn_budget // bytes_per_row)
    clamped = max(_MIN_FFN_CHUNK_ROWS, min(_MAX_FFN_CHUNK_ROWS, raw))
    aligned = (clamped // 256) * 256 if clamped >= 256 else clamped
    return max(1, min(rows, max(_MIN_FFN_CHUNK_ROWS, aligned)))


def plan_adaptive_temporal_chunk(
    free_vram,
    total_vram,
    batch_size,
    t_lat,
    h_lat,
    w_lat,
    dim,
    ffn_dim,
    dtype,
    *,
    time_block=5,
    globals_per_block=5,
):
    """Plan initial temporal chunk length chunk_t aligned to time_block when memory-bounded."""
    t_lat = max(1, int(t_lat))
    if free_vram is None:
        return t_lat
    eb = _torch_dtype_size(dtype)
    n_rows = max(1, int(t_lat) * int(h_lat) * int(w_lat))
    chunk_rows = plan_ffn_chunk_rows(free_vram, n_rows, dim, ffn_dim, dtype, batch_size=batch_size)
    m_ffn = int(batch_size) * chunk_rows * (2 * int(ffn_dim) * eb + int(ffn_dim) + int(dim) * eb)
    nb_full = (t_lat + time_block - 1) // time_block
    m_seq_full = int(
        int(batch_size) * (t_lat * int(h_lat) * int(w_lat) + nb_full * int(globals_per_block))
        * int(dim) * eb * 6.5
    )
    headroom = min(
        _VRAM_HEADROOM_MAX_BYTES,
        max(_VRAM_HEADROOM_MIN_BYTES, int((total_vram or 0) * 0.12)),
    )
    budget = int(max(0, int(free_vram) - headroom) * _VRAM_BUDGET_FRAC)
    if m_seq_full + m_ffn <= budget:
        return t_lat
    raw_t = int(t_lat * max(0, budget - m_ffn) // max(1, m_seq_full))
    if raw_t >= time_block:
        return min(t_lat, (raw_t // time_block) * time_block)
    return max(1, min(t_lat, raw_t))


def next_oom_temporal_chunk(cur, time_block=5):
    """Strictly monotonic OOM temporal backoff: cur > time_block -> aligned half >= time_block; <= time_block -> 1."""
    cur = int(cur)
    time_block = int(time_block)
    if cur <= 1:
        return 1
    if time_block <= 1:
        return max(1, cur // 2)
    if cur > time_block:
        aligned = ((cur // 2) // time_block) * time_block
        return max(time_block, aligned)
    return 1


def plan_adaptive_tile_batch(
    free_vram,
    total_vram,
    batch_size,
    seq_len_tile,
    dim,
    ffn_dim,
    dtype,
    *,
    max_tile_batch=_MAX_TILE_BATCH,
):
    """Plan L2-friendly adaptive tile batch size for standard video VAE 2D+T batch tile decode."""
    cap = max(1, int(max_tile_batch))
    # Cap multi-frame clips (seq_len_tile >= 1000, e.g. T_clip >= 5 at 16x16) to <= 8 tiles
    # so standard video VAE stays L2-warm and peak VRAM stays bounded on 480p/768p video.
    eff_cap = min(cap, 8) if int(seq_len_tile) >= 1000 else cap
    if free_vram is None:
        return min(eff_cap, 16)
    eb = _torch_dtype_size(dtype)
    bytes_per_tile = max(
        1,
        int(int(batch_size) * int(seq_len_tile) * (22 * int(dim) * eb + 1.5 * int(ffn_dim))),
    )
    headroom = min(
        _VRAM_HEADROOM_MAX_BYTES,
        max(_VRAM_HEADROOM_MIN_BYTES, int((total_vram or 0) * 0.12)),
    )
    budget = int(max(0, int(free_vram) - headroom) * _VRAM_BUDGET_FRAC)
    return max(1, min(eff_cap, int(budget // bytes_per_tile)))


def _split_axis_with_zero_overlap_guard(input_len, tile_size, overlap_min, unit=1):
    """Split axis of length input_len into unit-aligned tiles; overlap_min==0 yields exact non-overlapping slices."""
    unit = max(1, int(unit))
    input_len = int(input_len)
    if input_len <= 0 or (unit > 1 and input_len % unit != 0):
        raise ValueError(
            f"QuantFuncH3VAE: spatial dimension {input_len} must be a positive multiple of {unit}"
        )
    if unit > 1:
        tile_size = max(unit, (int(tile_size) // unit) * unit)
        ov_min = (max(0, int(overlap_min)) // unit) * unit
    else:
        tile_size = max(1, int(tile_size))
        ov_min = max(0, int(overlap_min))
    if tile_size >= input_len:
        return [0], [input_len], []
    ov_min = min(ov_min, tile_size - unit)
    if ov_min == 0:
        starts = list(range(0, input_len, tile_size))
        lens = [min(tile_size, input_len - s) for s in starts]
        return starts, lens, [0] * max(0, len(starts) - 1)
    n = math.ceil(input_len / tile_size)
    while True:
        overlaps = [ov_min] * (n - 1)
        remaining = tile_size * n - sum(overlaps) - input_len
        if remaining < 0:
            n += 1
        else:
            break
    rem_units = remaining // unit
    for i in range(rem_units):
        overlaps[i % (n - 1)] += unit
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * n, overlaps


def _blend_tiles_linear(a, b, blend_extent, dim):
    blend_extent = min(a.shape[dim], b.shape[dim], int(blend_extent))
    if blend_extent <= 0:
        return b
    pos = torch.arange(blend_extent, device=b.device, dtype=torch.float32)
    wa = (1.0 - pos / float(blend_extent)).to(b.dtype)
    wb = (pos / float(blend_extent)).to(b.dtype)
    shape = [1] * a.ndim
    shape[dim] = blend_extent
    wa = wa.view(shape)
    wb = wb.view(shape)
    sa = [slice(None)] * a.ndim
    sa[dim] = slice(-blend_extent, None)
    sb = [slice(None)] * b.ndim
    sb[dim] = slice(0, blend_extent)
    blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if blend_extent < b.shape[dim]:
        sb_rest = [slice(None)] * b.ndim
        sb_rest[dim] = slice(blend_extent, None)
        return torch.cat([blended, b[tuple(sb_rest)]], dim=dim)
    return blended


def _stitch_2d_tile_grid(tiles_2d, y_idx, y_len, y_overlap, x_idx, x_len, x_overlap, height, width):
    """Stitch 2D grid of decoded/encoded tiles with explicit ov > 0 guards and full-canvas verification."""
    canvas = None
    strip = None
    out_y = 0
    ny = len(y_idx)
    nx = len(x_idx)
    for i in range(ny):
        new_strip = None
        left_tail = None
        out_x = 0
        tile_h = 0
        ov_up = y_overlap[i - 1] if i > 0 else 0
        ov_down = y_overlap[i] if i < ny - 1 else 0
        for j in range(nx):
            tile = tiles_2d[i][j]
            ov_left = x_overlap[j - 1] if j > 0 else 0
            ov_right = x_overlap[j] if j < nx - 1 else 0
            if i > 0 and ov_up > 0:
                tile = _blend_tiles_linear(
                    strip[..., :, x_idx[j] : x_idx[j] + x_len[j]], tile, ov_up, dim=-2
                )
            if j > 0 and ov_left > 0:
                tile = _blend_tiles_linear(left_tail, tile, ov_left, dim=-1)
            if j < nx - 1 and ov_right > 0:
                left_tail = tile[..., :, -ov_right:].clone()
                tile = tile[..., :, :-ov_right]
            else:
                left_tail = None
            if canvas is None:
                canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
            if i < ny - 1 and ov_down > 0:
                if new_strip is None:
                    new_strip = torch.empty(
                        *tile.shape[:-2], ov_down, width, dtype=tile.dtype, device=tile.device
                    )
                new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -ov_down:, :]
                tile = tile[..., :-ov_down, :]
            canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]].copy_(tile)
            tile_h = tile.shape[-2]
            out_x += tile.shape[-1]
            del tile
        if out_x != width:
            raise ValueError(
                f"QuantFuncH3VAE: stitched tile row width {out_x} != expected canvas width {width}"
            )
        strip = new_strip
        out_y += tile_h
    if out_y != height:
        raise ValueError(
            f"QuantFuncH3VAE: stitched tile height {out_y} != expected canvas height {height}"
        )
    return canvas


# -- Shared linear slot, decoder core, _apply guard, and encoder helpers ------

def _make_linear_slot(in_f, out_f, bias, qdesc, dtype):
    if qdesc is not None:
        return Int8ConvRotLinear(
            in_f,
            out_f,
            bias=bias,
            convrot=qdesc["convrot"],
            convrot_groupsize=qdesc["convrot_groupsize"],
            dtype=dtype,
        )
    return nn.Linear(in_f, out_f, bias=bias, dtype=dtype)


def _call_linear_slot(
    mod,
    x,
    *,
    input_act=None,
    input_act_weight=None,
    input_act_eps=0.0,
    residual=None,
    residual_scale=None,
):
    if isinstance(mod, Int8ConvRotLinear):
        return mod(
            x,
            input_act=input_act,
            input_act_weight=input_act_weight,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=residual_scale,
        )
    x_in = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
    out = F.linear(
        x_in,
        mod.weight.to(device=x_in.device, dtype=x_in.dtype),
        None if mod.bias is None else mod.bias.to(device=x_in.device, dtype=x_in.dtype),
    )
    if residual is not None:
        out = torch.addcmul(
            residual.to(device=out.device, dtype=out.dtype),
            out,
            residual_scale.to(device=out.device, dtype=out.dtype),
        )
    return out


class _H3DecoderBlock(nn.Module):
    """Unified H3 decoder block with Int8ConvRotLinear or dense nn.Linear slots."""

    def __init__(self, dim, ffn_dim, heads, dim_head, eps, block_qdescs, has_biases, dtype):
        super().__init__()
        self.dim = int(dim)
        self.ffn_dim = int(ffn_dim)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.eps = float(eps)
        self.is_int8 = any(q is not None for q in block_qdescs.values())

        with torch.inference_mode(False), torch.no_grad():
            self.norm1 = nn.Module()
            self.norm1.weight = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)
            self.norm2 = nn.Module()
            self.norm2.weight = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)
            self.scale1 = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)
            self.scale2 = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)

            self.to_qkv = _make_linear_slot(
                self.dim, 3 * self.dim, has_biases["attn.to_qkv"], block_qdescs["attn.to_qkv"], dtype
            )
            self.to_out = _make_linear_slot(
                self.dim, self.dim, has_biases["attn.to_out"], block_qdescs["attn.to_out"], dtype
            )
            self.ff_w1 = _make_linear_slot(
                self.dim, 2 * self.ffn_dim, has_biases["ff.w1"], block_qdescs["ff.w1"], dtype
            )
            self.ff_w2 = _make_linear_slot(
                self.ffn_dim, self.dim, has_biases["ff.w2"], block_qdescs["ff.w2"], dtype
            )
            self.requires_grad_(False)


def _as_non_inference(t, *, dtype=None, device=None):
    with torch.inference_mode(False), torch.no_grad():
        if dtype is not None or device is not None:
            out = t.to(device=device, dtype=dtype).contiguous()
        else:
            out = t.contiguous()
        if callable(getattr(out, "is_inference", None)) and out.is_inference():
            out = out.clone()
        return out


def _ensure_non_inference_module(mod):
    with torch.inference_mode(False), torch.no_grad():
        for sub in mod.modules():
            for pname, p in list(sub._parameters.items()):  # noqa: SLF001
                if p is not None and callable(getattr(p, "is_inference", None)) and p.is_inference():
                    sub.register_parameter(pname, nn.Parameter(p.clone(), requires_grad=False))
            for bname, b in list(sub._buffers.items()):  # noqa: SLF001
                if b is not None and callable(getattr(b, "is_inference", None)) and b.is_inference():
                    sub._buffers[bname] = b.clone()  # noqa: SLF001


def _load_linear_slot_from_sd(mod, sd, layer_base, target_dtype):
    wk = f"{layer_base}.weight"
    bk = f"{layer_base}.bias"
    w = sd[wk]
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(mod, Int8ConvRotLinear):
            sk = f"{layer_base}.weight_scale"
            s = sd[sk].float()
            if not bool(torch.isfinite(s).all()) or not bool((s > 0).all()):
                raise ValueError(f"QuantFuncH3VAE: non-positive or non-finite weight_scale on {sk!r}")
            if s.ndim == 0 or s.numel() == 1:
                s = s.reshape(1, 1).expand(mod.out_features, 1).contiguous()
            elif s.ndim == 1 and s.numel() == mod.out_features:
                s = s.reshape(mod.out_features, 1).contiguous()
            elif s.shape == (mod.out_features, 1):
                s = s.contiguous()
            else:
                raise ValueError(f"QuantFuncH3VAE: invalid weight_scale shape {tuple(s.shape)} on {sk!r}")
            mod._buffers["weight"] = _as_non_inference(w, dtype=torch.int8)
            mod._buffers["weight_scale"] = _as_non_inference(s, dtype=torch.float32)
        else:
            mod.weight.data = _as_non_inference(w, dtype=target_dtype)
            mod.weight.requires_grad_(False)
        if bk in sd:
            b_val = _as_non_inference(sd[bk], dtype=target_dtype)
            if mod.bias is None:
                mod.bias = nn.Parameter(b_val, requires_grad=False)
            else:
                mod.bias.data = b_val
                mod.bias.requires_grad_(False)
        else:
            mod.register_parameter("bias", None)


def _load_conv3d_1x1_from_sd(conv, sd, prefix, name, target_dtype):
    with torch.inference_mode(False), torch.no_grad():
        w = sd[f"{prefix}{name}.weight"]
        if w.ndim == 2:
            w = w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        elif w.ndim == 4:
            w = w.unsqueeze(2)
        conv.weight.data = _as_non_inference(w, dtype=target_dtype)
        conv.weight.requires_grad_(False)
        bk = f"{prefix}{name}.bias"
        if bk in sd:
            b_val = _as_non_inference(sd[bk], dtype=target_dtype)
            if conv.bias is None:
                conv.bias = nn.Parameter(b_val, requires_grad=False)
            else:
                conv.bias.data = b_val
                conv.bias.requires_grad_(False)
        else:
            # Never retain uninitialized torch.empty bias when optional bias is omitted.
            conv.register_parameter("bias", None)


def _check_proj_out_fp16_safety(proj_w, proj_b, target_dtype):
    if not bool(torch.isfinite(proj_w).all()):
        raise ValueError("QuantFuncH3VAE: proj_out.weight contains non-finite values")
    if proj_b is not None and not bool(torch.isfinite(proj_b).all()):
        raise ValueError("QuantFuncH3VAE: proj_out.bias contains non-finite values")
    if target_dtype != torch.float16:
        return False
    max_w = float(proj_w.float().abs().max().item()) if proj_w.numel() > 0 else 0.0
    max_b = float(proj_b.float().abs().max().item()) if (proj_b is not None and proj_b.numel() > 0) else 0.0
    return max(max_w, max_b) > 60000.0


def _build_and_load_decoder_core(spec, target_dtype, sd):
    """Shared decoder module builder & weight loader for both lightweight and standard video VAEs."""
    dim = int(spec.dim)
    ffn_dim = int(spec.ffn_dim)
    heads = int(spec.heads)
    dim_head = int(spec.dim_head)
    eps = float(spec.eps)
    dp = spec.decoder_prefix

    with torch.inference_mode(False), torch.no_grad():
        has_xe_b = f"{dp}x_embedder.bias" in sd
        x_embedder = nn.Linear(spec.latent_channels, dim, bias=has_xe_b, dtype=target_dtype)
        x_embedder.weight.data = _as_non_inference(sd[f"{dp}x_embedder.weight"], dtype=target_dtype)
        if has_xe_b:
            x_embedder.bias.data = _as_non_inference(sd[f"{dp}x_embedder.bias"], dtype=target_dtype)
        x_embedder.requires_grad_(False)

        reg_k = f"{dp}register_tokens"
        if spec.register_count > 0 and reg_k in sd:
            rt = _as_non_inference(sd[reg_k], dtype=target_dtype)
            if rt.ndim == 2:
                rt = rt.unsqueeze(0)
            register_tokens = nn.Parameter(rt, requires_grad=False)
        else:
            register_tokens = None

        blocks = []
        for idx in range(spec.num_layers):
            bp = f"{spec.block_prefix}{idx}."
            bq = {
                rel: spec.layer_quants[bp + rel]
                for rel in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")
            }
            hb = {
                rel: (f"{bp}{rel}.bias" in sd)
                for rel in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")
            }
            blk = _H3DecoderBlock(dim, ffn_dim, heads, dim_head, eps, bq, hb, target_dtype)
            blk.norm1.weight.data = _as_non_inference(sd[f"{bp}norm1.weight"], dtype=target_dtype)
            blk.norm2.weight.data = _as_non_inference(sd[f"{bp}norm2.weight"], dtype=target_dtype)
            blk.scale1.data = _as_non_inference(sd[f"{bp}scale1"], dtype=target_dtype)
            blk.scale2.data = _as_non_inference(sd[f"{bp}scale2"], dtype=target_dtype)
            _load_linear_slot_from_sd(blk.to_qkv, sd, f"{bp}attn.to_qkv", target_dtype)
            _load_linear_slot_from_sd(blk.to_out, sd, f"{bp}attn.to_out", target_dtype)
            _load_linear_slot_from_sd(blk.ff_w1, sd, f"{bp}ff.w1", target_dtype)
            _load_linear_slot_from_sd(blk.ff_w2, sd, f"{bp}ff.w2", target_dtype)
            blk.requires_grad_(False)
            blocks.append(blk)
        blocks_list = nn.ModuleList(blocks)

        has_no_b = f"{dp}norm_out.bias" in sd
        norm_out = nn.LayerNorm(dim, eps=eps, elementwise_affine=True, bias=has_no_b, dtype=target_dtype)
        norm_out.weight.data = _as_non_inference(sd[f"{dp}norm_out.weight"], dtype=target_dtype)
        if has_no_b and norm_out.bias is not None:
            norm_out.bias.data = _as_non_inference(sd[f"{dp}norm_out.bias"], dtype=target_dtype)
        norm_out.requires_grad_(False)

        proj_w = sd[f"{dp}proj_out.weight"]
        proj_b = sd.get(f"{dp}proj_out.bias")
        proj_out_fp32 = _check_proj_out_fp16_safety(proj_w, proj_b, target_dtype) or (
            spec.arch in ("vit2d", "ph3_vit")
        )
        proj_dt = torch.float32 if proj_out_fp32 else target_dtype
        out_proj_dim = int(spec.out_channels) * int(spec.vae_ratio_t) * int(spec.vae_ratio) * int(spec.vae_ratio)
        proj_out = nn.Linear(dim, out_proj_dim, bias=(proj_b is not None), dtype=proj_dt)
        proj_out.weight.data = _as_non_inference(proj_w, dtype=proj_dt)
        if proj_b is not None:
            proj_out.bias.data = _as_non_inference(proj_b, dtype=proj_dt)
        proj_out.requires_grad_(False)

    return x_embedder, register_tokens, blocks_list, norm_out, proj_out, proj_out_fp32


def _apply_with_fp32_guard(module, super_apply_fn, fn, recurse, proj_out_mod):
    """Shared _apply implementation protecting FP32 norm/stat buffers and FP32-locked proj_out."""
    with torch.inference_mode(False), torch.no_grad():
        _ensure_non_inference_module(module)
        protected = ("latents_mean", "latents_std", "pixel_mean", "pixel_std")
        saved = {k: module._buffers[k] for k in protected if module._buffers.get(k) is not None}
        probe_dev = next((b.device for b in saved.values()), torch.device("cpu"))
        target_device = fn(torch.empty(0, dtype=torch.float32, device=probe_dev)).device
        proj_saved = None
        if getattr(module, "_proj_out_fp32", False) and proj_out_mod is not None:
            proj_saved = (
                proj_out_mod.weight.data.clone(),
                None if proj_out_mod.bias is None else proj_out_mod.bias.data.clone(),
            )
        super_apply_fn(fn, recurse=recurse)
        for k, buf in saved.items():
            module._buffers[k] = _as_non_inference(buf, device=target_device, dtype=torch.float32)
        if proj_saved is not None:
            pw, pb = proj_saved
            proj_out_mod.weight.data = _as_non_inference(pw, device=target_device, dtype=torch.float32)
            if pb is not None and proj_out_mod.bias is not None:
                proj_out_mod.bias.data = _as_non_inference(pb, device=target_device, dtype=torch.float32)
    return module


def _build_upstream_encoder(encoder_cfg, target_dtype):
    from comfy.ldm.minimax.vae import EncoderFCN3D  # noqa: PLC0415
    with torch.inference_mode(False), torch.no_grad():
        enc = EncoderFCN3D(
            ch=int(encoder_cfg["ch"]),
            ch_mult=list(encoder_cfg["ch_mult"]),
            space_down=list(encoder_cfg["space_down"]),
            time_down=list(encoder_cfg["time_down"]),
            num_res_blocks=encoder_cfg["num_res_blocks"],
            in_channels=int(encoder_cfg["in_channels"]),
            z_channels=int(encoder_cfg["z_channels"]),
            double_z=True,
        )
        return enc.to(dtype=target_dtype).requires_grad_(False)


def _load_encoder_state(encoder, sd, target_dtype):
    with torch.inference_mode(False), torch.no_grad():
        enc_sd = {
            k[len("encoder."):]: _as_non_inference(v, dtype=target_dtype)
            for k, v in sd.items()
            if k.startswith("encoder.")
        }
        missing, unexpected = encoder.load_state_dict(enc_sd, strict=True)
        if missing or unexpected:
            raise ValueError(
                f"QuantFuncH3VAE: encoder state_dict mismatch missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        encoder.requires_grad_(False)


def _load_selective_safetensors(path, key_predicate, *, required_keys=()):
    """Load only tensors matching key_predicate via safe_open on a validated regular file."""
    path_s, _st = _validate_regular_safetensors_path(path)
    from safetensors import safe_open  # noqa: PLC0415

    sd = {}
    with torch.inference_mode(False), torch.no_grad():
        with safe_open(path_s, framework="pt", device="cpu") as sf:
            available = list(sf.keys())
            avail_set = set(available)
            for req in required_keys:
                if req not in avail_set:
                    raise ValueError(f"QuantFuncH3VAE: missing required tensor {req!r} in {path_s!r}")
            for key in available:
                if key_predicate(key):
                    sd[key] = sf.get_tensor(key)
    return sd


def _decoder_tensor_keys(spec):
    """Exact decoder + post_quant_conv tensor allowlist (excludes encoder/quant_conv/comfy_quant/mask_token)."""
    dp = spec.decoder_prefix
    keys = {
        f"{dp}x_embedder.weight",
        f"{dp}x_embedder.bias",
        f"{dp}norm_out.weight",
        f"{dp}norm_out.bias",
        f"{dp}proj_out.weight",
        f"{dp}proj_out.bias",
    }
    if spec.register_count > 0:
        keys.add(f"{dp}register_tokens")
    if spec.post_quant_conv_prefix is not None:
        keys.add(f"{spec.post_quant_conv_prefix}post_quant_conv.weight")
        keys.add(f"{spec.post_quant_conv_prefix}post_quant_conv.bias")
    for idx in range(spec.num_layers):
        bp = f"{spec.block_prefix}{idx}."
        for vec_name in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            keys.add(bp + vec_name)
        for rel in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"):
            base = bp + rel
            keys.add(f"{base}.weight")
            keys.add(f"{base}.bias")
            if spec.layer_quants.get(base) is not None:
                keys.add(f"{base}.weight_scale")
    return keys


def _load_decoder_tensors_selective(spec):
    allowed = _decoder_tensor_keys(spec)
    return _load_selective_safetensors(spec.path, allowed.__contains__)


def _load_encoder_tensors_selective(spec):
    qc_p = "" if spec.quant_conv_prefix is None else spec.quant_conv_prefix
    qc_w = f"{qc_p}quant_conv.weight"
    qc_b = f"{qc_p}quant_conv.bias"
    return _load_selective_safetensors(
        spec.path,
        lambda k: k.startswith("encoder.") or k == qc_w or k == qc_b,
        required_keys=(qc_w,),
    )


def _is_physical_cuda_device(device):
    if device is None or getattr(device, "type", None) != "cuda":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        idx = 0 if device.index is None else int(device.index)
        return 0 <= idx < int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return False


def _resolve_fallback_device(target_device, z_device):
    if _is_physical_cuda_device(target_device):
        return torch.device(target_device)
    if _is_physical_cuda_device(z_device):
        return torch.device(z_device)
    return torch.device("cpu")


def _module_weight_bytes(mod):
    if mod is None:
        return 0
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        return int(mm.module_size(mod))
    except Exception:  # noqa: BLE001
        pass
    seen = set()
    total = 0
    for t in mod.state_dict().values():
        if t is None:
            continue
        ptr = int(t.data_ptr())
        if ptr not in seen:
            seen.add(ptr)
            total += int(t.nbytes)
    return total


def _module_device(mod):
    for p in mod.parameters():
        if p is not None:
            return p.device
    for b in mod.buffers():
        if b is not None:
            return b.device
    return torch.device("cpu")


def _resolve_encode_target(module, x, device=None):
    dev = torch.device(x.device if device is None else device) if isinstance(x, torch.Tensor) else None
    dt = (
        torch.float32
        if (dev is not None and dev.type == "cpu" and module.compute_dtype == torch.float16)
        else module.compute_dtype
    )
    return dev, dt


def _ensure_h3_encoder(module, target_device=None):
    _require_5d_encoder_weights(module.spec)
    if not module.has_encoder:
        raise RuntimeError(
            "QuantFuncH3VAE: loaded VAE checkpoint is decoder-only and does not include an encoder"
        )
    dev = None if target_device is None else torch.device(target_device)
    dt = (
        torch.float32
        if (dev is not None and dev.type == "cpu" and module.compute_dtype == torch.float16)
        else module.compute_dtype
    )
    with module._encoder_lock:
        created = False
        if module.encoder is None or module.quant_conv is None:
            sd = _load_encoder_tensors_selective(module.spec)
            try:
                enc, qc = _build_and_load_h3_encoder(module.spec, sd, dt)
            finally:
                del sd
            module.encoder = enc.eval()
            module.quant_conv = qc.eval()
            created = True
        if dev is not None:
            with torch.inference_mode(False), torch.no_grad():
                cur_p = next(module.encoder.parameters(), None)
                if cur_p is None or cur_p.device != dev or (dev.type == "cpu" and cur_p.dtype == torch.float16):
                    module.encoder.to(device=dev, dtype=dt)
                cur_q = module.quant_conv.weight
                if cur_q.device != dev or (dev.type == "cpu" and cur_q.dtype == torch.float16):
                    module.quant_conv.to(device=dev, dtype=dt)
        if created:
            for patcher in list(getattr(module, "_qf_patchers", ())):
                patcher.size = 0


def _attach_patcher_clone_tracker(patcher, model):
    """Track CoreModelPatcher clones on model._qf_patchers without subclassing CoreModelPatcher."""
    patchers = getattr(model, "_qf_patchers", None)
    if patchers is None:
        return patcher
    patchers.add(patcher)
    if getattr(patcher, "_qf_clone_tracker_attached", False):
        return patcher
    orig_clone = patcher.clone

    def _tracked_clone(self_p, *args, **kwargs):
        cloned = orig_clone(*args, **kwargs)
        _attach_patcher_clone_tracker(cloned, getattr(cloned, "model", model))
        return cloned

    patcher.clone = types.MethodType(_tracked_clone, patcher)
    patcher._qf_clone_tracker_attached = True
    return patcher


def _build_and_load_h3_encoder(spec, sd, target_dtype):
    """Construct upstream EncoderFCN3D + 1x1x1 quant_conv from checkpoint state_dict."""
    with torch.inference_mode(False), torch.no_grad():
        enc = _build_upstream_encoder(spec.encoder_config, target_dtype)
        _load_encoder_state(enc, sd, target_dtype)
        latent_ch = int(spec.latent_channels)
        has_qc_b = f"{spec.quant_conv_prefix}quant_conv.bias" in sd
        qc = nn.Conv3d(2 * latent_ch, 2 * latent_ch, 1, bias=has_qc_b, dtype=target_dtype)
        _load_conv3d_1x1_from_sd(qc, sd, spec.quant_conv_prefix, "quant_conv", target_dtype)
        return enc, qc


def _h3_decode_output_shape(input_shape, *, latent_channels, out_channels, time_block, vae_ratio_t, vae_ratio):
    if int(vae_ratio_t) == 1:
        if len(input_shape) == 4:
            b, c, h, w = (int(v) for v in input_shape)
            if b <= 0 or c != latent_channels or h <= 0 or w <= 0:
                raise ValueError(
                    f"QuantFuncH3VAE: invalid 4D latent shape {tuple(input_shape)} "
                    f"(expected [B>0, {latent_channels}, H>0, W>0])"
                )
            return (b, out_channels, h * vae_ratio, w * vae_ratio)
        if len(input_shape) == 5:
            b, c, t, h, w = (int(v) for v in input_shape)
            if b <= 0 or c != latent_channels or t != 1 or h <= 0 or w <= 0:
                raise ValueError(
                    f"QuantFuncH3VAE: invalid 5D image latent shape {tuple(input_shape)} "
                    f"(expected [B>0, {latent_channels}, 1, H>0, W>0])"
                )
            return (b, out_channels, t, h * vae_ratio, w * vae_ratio)
        raise ValueError(f"QuantFuncH3VAE: expected 4D or 5D image latent shape, got {tuple(input_shape)}")
    if len(input_shape) != 5:
        raise ValueError(f"QuantFuncH3VAE: expected 5D latent shape, got {tuple(input_shape)}")
    b, c, t, h, w = (int(v) for v in input_shape)
    if b <= 0 or c != latent_channels or t <= 0 or h <= 0 or w <= 0:
        raise ValueError(
            f"QuantFuncH3VAE: invalid latent shape {tuple(input_shape)} "
            f"(expected [B>0, {latent_channels}, T>0, H>0, W>0])"
        )
    frames = sol_output_frames(t, t_global_offset=0, time_block=time_block, patch_t=vae_ratio_t)
    return (b, out_channels, frames, h * vae_ratio, w * vae_ratio)


def _validate_h3_latent_z(z, latent_channels, *, vae_ratio_t=4):
    _validate_finite_tensor(z, "latent z")
    if int(vae_ratio_t) == 1:
        if z.ndim == 4:
            b, c, h, w = (int(v) for v in z.shape)
            t = 1
        elif z.ndim == 5:
            b, c, t, h, w = (int(v) for v in z.shape)
        else:
            b = c = t = h = w = -1
        if b <= 0 or c != latent_channels or t != 1 or h <= 0 or w <= 0:
            raise ValueError(
                f"QuantFuncH3VAE: invalid image latent shape {tuple(z.shape)} "
                f"(expected [B>0, {latent_channels}, H>0, W>0] or [B>0, {latent_channels}, 1, H>0, W>0])"
            )
        return
    if (
        z.ndim != 5
        or int(z.shape[0]) <= 0
        or int(z.shape[1]) != latent_channels
        or int(z.shape[2]) <= 0
        or int(z.shape[3]) <= 0
        or int(z.shape[4]) <= 0
    ):
        raise ValueError(
            f"QuantFuncH3VAE: invalid latent shape {tuple(z.shape)} "
            f"(expected [B>0, {latent_channels}, T>0, H>0, W>0])"
        )


def _validate_finite_tensor(tensor, name):
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise ValueError(f"QuantFuncH3VAE: {name} must be a floating-point torch.Tensor")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"QuantFuncH3VAE: {name} contains NaN or Inf values")


def _encode_moments_safe(encoder, quant_conv, x):
    """Run EncoderFCN3D + quant_conv with lossless FP32 execution for CPU fp16/bf16."""
    if x.device.type == "cpu" and (
        x.dtype in (torch.bfloat16, torch.float16)
        or quant_conv.weight.dtype in (torch.bfloat16, torch.float16)
    ):
        # PyTorch CPU backend rejects cudnn_convolution on BFloat16 inside CausalConv3d;
        # bf16 -> fp32 -> bf16 is bit-exact and keeps CPU dtype="bf16" encode working cleanly.
        _ensure_non_inference_module(encoder)
        orig_dtypes = {p: p.dtype for p in encoder.parameters()}
        try:
            with torch.inference_mode(False), torch.no_grad():
                encoder.float()
            h = encoder(x.float())
            qw = quant_conv.weight.to(device=h.device, dtype=torch.float32)
            qb = None if quant_conv.bias is None else quant_conv.bias.to(device=h.device, dtype=torch.float32)
            return F.conv3d(h, qw, qb)
        finally:
            with torch.inference_mode(False), torch.no_grad():
                for p, dt in orig_dtypes.items():
                    if p.dtype != dt:
                        p.data = _as_non_inference(p.data, dtype=dt)
    h = encoder(x)
    qw = quant_conv.weight.to(device=h.device, dtype=h.dtype)
    qb = None if quant_conv.bias is None else quant_conv.bias.to(device=h.device, dtype=h.dtype)
    return F.conv3d(h, qw, qb)


def _require_5d_encoder_weights(spec):
    enc_cfg = getattr(spec, "encoder_config", None) or {}
    if int(enc_cfg.get("conv_in_ndim", 5)) == 4:
        raise ValueError(
            "QuantFuncH3VAE: 4D 2D-conv encoder checkpoint is decode-only in ComfyUI (encode requires 5D weights)"
        )


def _encode_video_or_tiled(module, x, *, device=None, tile_x=None, tile_y=None, overlap=None):
    """Shared encoder path for lightweight and standard video VAEs (4D/5D, T=1/video, aligned tiled encode, CPU bf16)."""
    _require_5d_encoder_weights(getattr(module, "spec", None))
    if not module.has_encoder or module.encoder is None or module.quant_conv is None:
        raise RuntimeError(
            "QuantFuncH3VAE: loaded VAE checkpoint is decoder-only and does not include an encoder"
        )
    _validate_finite_tensor(x, "pixels x")
    if x.ndim == 4:
        x = x.unsqueeze(2)
    if x.ndim != 5:
        raise ValueError(f"QuantFuncH3VAE: expected 4D/5D pixels tensor, got {x.ndim}D")
    if int(getattr(module, "vae_ratio_t", 4)) == 1 and int(x.shape[2]) != 1:
        raise ValueError(f"QuantFuncH3VAE: image VAE encode expects T == 1, got {int(x.shape[2])}")
    h_px, w_px = int(x.shape[-2]), int(x.shape[-1])
    if h_px <= 0 or w_px <= 0 or h_px % module.vae_ratio != 0 or w_px % module.vae_ratio != 0:
        raise ValueError(
            f"QuantFuncH3VAE: encode spatial dims ({h_px}, {w_px}) must be positive multiples "
            f"of {module.vae_ratio}"
        )
    target_dev = x.device if device is None else device

    th = module.tile_size if tile_y is None else int(tile_y)
    tw = module.tile_size if tile_x is None else int(tile_x)
    ov = module.tile_overlap_min if overlap is None else max(0, int(overlap))

    def _norm_pixels(clip):
        return (
            clip.add(1.0)
            .mul_(0.5)
            .sub_(module.pixel_mean.to(device=clip.device, dtype=clip.dtype))
            .div_(module.pixel_std.to(device=clip.device, dtype=clip.dtype))
        )

    def _encode_clip(clip_x):
        norm_x = _norm_pixels(clip_x)
        yi, yl, yo = _split_axis_with_zero_overlap_guard(h_px, th, ov, unit=module.vae_ratio)
        xi, xl, xo = _split_axis_with_zero_overlap_guard(w_px, tw, ov, unit=module.vae_ratio)
        if len(yi) == 1 and len(xi) == 1:
            return _encode_moments_safe(module.encoder, module.quant_conv, norm_x)
        rows = [
            [
                _encode_moments_safe(
                    module.encoder, module.quant_conv, norm_x[..., yp : yp + ylen, xp : xp + xlen]
                )
                for xp, xlen in zip(xi, xl)
            ]
            for yp, ylen in zip(yi, yl)
        ]
        return _stitch_2d_tile_grid(
            rows,
            [p // module.vae_ratio for p in yi],
            [ln // module.vae_ratio for ln in yl],
            [o // module.vae_ratio for o in yo],
            [p // module.vae_ratio for p in xi],
            [ln // module.vae_ratio for ln in xl],
            [o // module.vae_ratio for o in xo],
            h_px // module.vae_ratio,
            w_px // module.vae_ratio,
        )

    if x.shape[2] == 1:
        moments = _encode_clip(x.to(target_dev))[:, :, -1:, :, :]
    else:
        z_list = []
        for i in range(math.ceil(x.shape[2] / module.clip_length)):
            clip_x = x[:, :, i * module.clip_length : (i + 1) * module.clip_length, :, :].to(target_dev)
            if clip_x.shape[2] < module.clip_length:
                pad_f = clip_x[:, :, -1:].repeat(1, 1, module.clip_length - clip_x.shape[2], 1, 1)
                clip_x = torch.cat([clip_x, pad_f], dim=2)
            z_list.append(_encode_clip(clip_x))
        moments = torch.cat(z_list, dim=2)
        if module.token_drop > 0:
            moments = moments[:, :, : -module.token_drop]

    mean = torch.chunk(moments.float(), 2, dim=1)[0]
    lm = module.latents_mean.view(1, -1, 1, 1, 1).to(mean)
    ls = module.latents_std.view(1, -1, 1, 1, 1).to(mean)
    return (mean - lm) / ls


# -- Lightweight fused video/image VAE ----------------------------------------

@_console_safe_methods
class _QuantFuncSolVideoVAE(nn.Module):
    """Lightweight MiniMax-H3 video/image VAE with shifted-window fusion and monotonic OOM backoff."""

    comfy_has_chunked_io = True
    _qf_is_minimax_h3_video_vae = True

    def __init__(self, spec, target_dtype, attention_mode, sd, *, defer_encoder=False):
        super().__init__()
        defaults = _minimax_h3_defaults()
        self.arch = "sol"
        self.spec = spec
        self.attention_mode = attention_mode
        self.compute_dtype = target_dtype
        self.dim = int(spec.dim)
        self.ffn_dim = int(spec.ffn_dim)
        self.heads = int(spec.heads)
        self.dim_head = int(spec.dim_head)
        self.latent_channels = int(spec.latent_channels)
        self.out_channels = int(spec.out_channels)
        self.vae_ratio = int(spec.vae_ratio)
        self.vae_ratio_t = int(spec.vae_ratio_t)
        self.register_count = int(spec.register_count)
        self.globals_per_block = self.register_count + 1
        self.rope_theta = float(spec.rope_theta)
        self.rot_dim = int(round(self.dim_head * spec.rope_dim_ratio))
        self.eps = float(spec.eps)
        self.time_block = int(defaults["time_block"])
        self.time_shift = int(defaults["time_shift"])
        self.noncausal = True
        self.still_frame = None
        self.window_spatial = int(self.vae_ratio)
        self.clip_length = int(defaults["clip_length"])
        self.token_drop = int(defaults["token_drop"])
        self.tokens_chunk_size = self.time_block
        self.token_overlap = self.time_shift
        self.tile_size = int(defaults["tile_size"])
        self.tile_overlap_min = int(defaults["tile_overlap_min"])
        self.has_encoder = bool(spec.has_encoder)
        self._ffn_chunk_rows_override = None
        self._vram_override = None
        self._encoder_lock = threading.Lock()
        self._qf_patchers = weakref.WeakSet()

        self.register_buffer("latents_mean", torch.tensor(spec.latents_mean, dtype=torch.float32))
        self.register_buffer("latents_std", torch.tensor(spec.latents_std, dtype=torch.float32))
        self.register_buffer(
            "pixel_mean",
            torch.tensor(defaults["pixel_mean"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(defaults["pixel_std"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "qk_norm_scale", torch.ones(self.dim_head, dtype=target_dtype), persistent=False
        )

        if spec.post_quant_conv_prefix is not None:
            has_pqc_b = f"{spec.post_quant_conv_prefix}post_quant_conv.bias" in sd
            self.post_quant_conv = nn.Conv3d(
                self.latent_channels, self.latent_channels, 1, bias=has_pqc_b, dtype=target_dtype
            )
            _load_conv3d_1x1_from_sd(
                self.post_quant_conv, sd, spec.post_quant_conv_prefix, "post_quant_conv", target_dtype
            )
        else:
            self.post_quant_conv = None

        if self.has_encoder and not defer_encoder:
            self.encoder, self.quant_conv = _build_and_load_h3_encoder(spec, sd, target_dtype)
        else:
            self.encoder = None
            self.quant_conv = None

        (
            self.x_embedder,
            reg_param,
            self.blocks,
            self.norm_out,
            self.proj_out,
            self._proj_out_fp32,
        ) = _build_and_load_decoder_core(spec, target_dtype, sd)
        if reg_param is not None:
            self.register_tokens = reg_param
        else:
            self.register_parameter("register_tokens", None)

    def _apply(self, fn, recurse=True):
        return _apply_with_fp32_guard(self, super()._apply, fn, recurse, self.proj_out)

    def decode_output_shape(self, input_shape):
        return _h3_decode_output_shape(
            input_shape,
            latent_channels=self.latent_channels,
            out_channels=self.out_channels,
            time_block=self.time_block,
            vae_ratio_t=self.vae_ratio_t,
            vae_ratio=self.vae_ratio,
        )

    def _finalize_pixels(self, raw):
        p = raw.float() * self.pixel_std.to(device=raw.device, dtype=torch.float32)
        return p.add_(self.pixel_mean.to(device=raw.device, dtype=torch.float32)).clamp_(0.0, 1.0)

    def _decode_sol_raw_chunk(self, z_denorm_sub, t_global_offset, *, first_frame_only=False):
        """Run full lightweight shifted-window decoder on a chunk -> raw ImageNet [B,3,F_sub,H*16,W*16]."""
        b, _c, t_sub, h, w = z_denorm_sub.shape
        device = z_denorm_sub.device
        dtype = z_denorm_sub.dtype

        if self.post_quant_conv is not None:
            z_in = F.conv3d(
                z_denorm_sub,
                self.post_quant_conv.weight.to(device=device, dtype=dtype),
                None if self.post_quant_conv.bias is None else self.post_quant_conv.bias.to(device=device, dtype=dtype),
            )
        else:
            z_in = z_denorm_sub

        h_pix = F.linear(
            z_in.flatten(2).transpose(1, 2),
            self.x_embedder.weight.to(device=device, dtype=dtype),
            None if self.x_embedder.bias is None else self.x_embedder.bias.to(device=device, dtype=dtype),
        )
        plan = build_shifted_window_3d_plan(
            t_sub,
            h,
            w,
            window_time=self.time_block,
            window_spatial=self.window_spatial,
            time_shift=self.time_shift,
            globals_per_block=self.globals_per_block,
        )
        nb = (t_sub + self.time_block - 1) // self.time_block
        zero_tok = torch.zeros((b, 1, self.dim), device=device, dtype=dtype)
        if self.register_tokens is not None and self.register_count > 0:
            one_block = torch.cat(
                [self.register_tokens.to(device=device, dtype=dtype).expand(b, -1, -1), zero_tok],
                dim=1,
            )
        else:
            one_block = zero_tok
        h_glob = one_block.repeat(1, nb, 1)
        x = torch.cat([h_pix, h_glob], dim=1)
        del h_pix, h_glob, z_in

        freqs_by_parity = (
            build_periodic_3d_rope_table(
                t_sub, h, w,
                window_time=self.time_block, window_spatial=self.window_spatial,
                time_shift=self.time_shift, rot_dim=self.rot_dim, rope_theta=self.rope_theta,
                parity=0, t_global_offset=t_global_offset, num_globals=plan.num_globals,
                device=device, dtype=dtype,
            ),
            build_periodic_3d_rope_table(
                t_sub, h, w,
                window_time=self.time_block, window_spatial=self.window_spatial,
                time_shift=self.time_shift, rot_dim=self.rot_dim, rope_theta=self.rope_theta,
                parity=1, t_global_offset=t_global_offset, num_globals=plan.num_globals,
                device=device, dtype=dtype,
            ),
        )

        dev_local = (
            [(bk.query_length, bk.key_length, bk.q_idx.to(device), bk.k_idx.to(device)) for bk in plan.local[0]],
            [(bk.query_length, bk.key_length, bk.q_idx.to(device), bk.k_idx.to(device)) for bk in plan.local[1]],
        )
        dev_global = [
            (bk.query_length, bk.key_length, bk.q_idx.to(device), bk.k_idx.to(device))
            for bk in plan.global_buckets
        ]

        ck = _get_comfy_kitchen()
        can_int8_attn = self.attention_mode == "auto" and _is_cuda_tensor(x) and _ck_int8_attention_available(device)
        free_vram, _total_vram = self._vram_override if self._vram_override is not None else _query_vram_stats(device)
        if self._ffn_chunk_rows_override is not None:
            chunk_rows = max(1, min(plan.rows, int(self._ffn_chunk_rows_override)))
        else:
            chunk_rows = plan_ffn_chunk_rows(free_vram, plan.rows, self.dim, self.ffn_dim, dtype, batch_size=b)

        qk_scale = self.qk_norm_scale.to(device=device, dtype=dtype)
        for layer_idx, blk in enumerate(self.blocks):
            parity = layer_idx & 1
            qkv = _call_linear_slot(
                blk.to_qkv,
                x,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.eps,
            )
            qkv = qkv.view(b, plan.rows, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q, k, freqs_by_parity[parity], qk_scale, eps=blk.eps, rot_dim=self.rot_dim, inplace=True
            )

            attn_out = torch.empty((b, plan.rows, self.dim), device=device, dtype=dtype)
            use_int8_local = can_int8_attn and blk.is_int8 and ck is not None

            for sq, sk, q_idx_d, k_idx_d in dev_local[parity]:
                n_seq = q_idx_d.shape[0]
                qb = q[:, q_idx_d].reshape(b * n_seq, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                if use_int8_local and sq >= 64:
                    ob = ck.int8_attention(qb, kb, vb)
                else:
                    ob = F.scaled_dot_product_attention(qb, kb, vb)
                ob = ob.transpose(1, 2).reshape(b, n_seq * sq, self.dim)
                attn_out.index_copy_(1, q_idx_d.reshape(-1), ob)
                del qb, kb, vb, ob

            # Global buckets always run exact FP16/BF16/FP32 SDPA (never quantized attention).
            for sq, sk, q_idx_d, k_idx_d in dev_global:
                n_seq = q_idx_d.shape[0]
                qb = q[:, q_idx_d].reshape(b * n_seq, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                ob = F.scaled_dot_product_attention(qb, kb, vb)
                ob = ob.transpose(1, 2).reshape(b, n_seq * sq, self.dim)
                attn_out.index_copy_(1, q_idx_d.reshape(-1), ob)
                del qb, kb, vb, ob

            del qkv, q, k, v

            s1 = blk.scale1.to(device=device, dtype=dtype)
            s2 = blk.scale2.to(device=device, dtype=dtype)
            for r0 in range(0, plan.rows, chunk_rows):
                r1 = min(plan.rows, r0 + chunk_rows)
                x_sub = x[:, r0:r1, :]
                a_sub = attn_out[:, r0:r1, :]
                x_sub = _call_linear_slot(blk.to_out, a_sub, residual=x_sub, residual_scale=s1)
                h_sub = _call_linear_slot(
                    blk.ff_w1,
                    x_sub,
                    input_act="rms_norm",
                    input_act_weight=blk.norm2.weight,
                    input_act_eps=blk.eps,
                )
                x_sub = _call_linear_slot(
                    blk.ff_w2, h_sub, input_act="swiglu", residual=x_sub, residual_scale=s2
                )
                x[:, r0:r1, :] = x_sub
                del x_sub, a_sub, h_sub
            del attn_out

        # Streaming tail: for first_frame_only (repeated T=1 still image), project only tt=0 keeping pt==3.
        x_pix = x[:, : plan.pixels, :].view(b, t_sub, h, w, self.dim)
        no_w = self.norm_out.weight.to(device=device, dtype=torch.float32)
        no_b = None if self.norm_out.bias is None else self.norm_out.bias.to(device=device, dtype=torch.float32)
        proj_dt = torch.float32 if self._proj_out_fp32 else dtype
        pw = self.proj_out.weight.to(device=device, dtype=proj_dt)
        pb = None if self.proj_out.bias is None else self.proj_out.bias.to(device=device, dtype=proj_dt)

        t_limit = 1 if first_frame_only else t_sub
        frame_parts = []
        for tt in range(t_limit):
            h_seg = x_pix[:, tt : tt + 1, :, :, :]
            h_norm = F.layer_norm(h_seg.float(), (self.dim,), weight=no_w, bias=no_b, eps=self.eps)
            out_seg = F.linear(h_norm.to(proj_dt), pw, pb)
            out_seg = out_seg.view(
                b, 1, h, w, self.out_channels, self.vae_ratio_t, self.vae_ratio, self.vae_ratio
            )
            out_seg = out_seg.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
            out_seg = out_seg.reshape(
                b, self.out_channels, self.vae_ratio_t, h * self.vae_ratio, w * self.vae_ratio
            )
            tg = int(t_global_offset) + tt
            if first_frame_only or (tg % self.time_block) == 0:
                out_seg = out_seg[:, :, self.vae_ratio_t - 1 : self.vae_ratio_t, :, :]
            frame_parts.append(out_seg)
        del x, x_pix
        return torch.cat(frame_parts, dim=2)

    def _decode_sol_spatial_tiled_chunk(
        self,
        z_denorm_sub,
        t_global_offset,
        tile_h_lat,
        tile_w_lat,
        ov_h_lat,
        ov_w_lat,
        *,
        first_frame_only=False,
    ):
        _b, _c, _t, h, w = z_denorm_sub.shape
        y_starts, y_lens, y_ovs = _split_axis_with_zero_overlap_guard(h, tile_h_lat, ov_h_lat, unit=1)
        x_starts, x_lens, x_ovs = _split_axis_with_zero_overlap_guard(w, tile_w_lat, ov_w_lat, unit=1)
        if len(y_starts) == 1 and len(x_starts) == 1:
            return self._decode_sol_raw_chunk(z_denorm_sub, t_global_offset, first_frame_only=first_frame_only)
        tiles_2d = []
        for y0, yl in zip(y_starts, y_lens):
            row = []
            for x0, xl in zip(x_starts, x_lens):
                tile_raw = self._decode_sol_raw_chunk(
                    z_denorm_sub[:, :, :, y0 : y0 + yl, x0 : x0 + xl],
                    t_global_offset,
                    first_frame_only=first_frame_only,
                )
                row.append(tile_raw)
            tiles_2d.append(row)
        y_idx_px = [s * self.vae_ratio for s in y_starts]
        y_len_px = [ln * self.vae_ratio for ln in y_lens]
        y_ov_px = [o * self.vae_ratio for o in y_ovs]
        x_idx_px = [s * self.vae_ratio for s in x_starts]
        x_len_px = [ln * self.vae_ratio for ln in x_lens]
        x_ov_px = [o * self.vae_ratio for o in x_ovs]
        return _stitch_2d_tile_grid(
            tiles_2d, y_idx_px, y_len_px, y_ov_px, x_idx_px, x_len_px, x_ov_px,
            h * self.vae_ratio, w * self.vae_ratio,
        )

    def _execute_sol_plan(
        self, z_denorm, output_buffer, cur_batch, chunk_t, spatial_tile, spatial_overlap, *, first_frame_only=False
    ):
        b, _c, t_lat, _h, _w = z_denorm.shape
        for b0 in range(0, b, cur_batch):
            b1 = min(b, b0 + cur_batch)
            write_pos = 0
            for t0 in range(0, t_lat, chunk_t):
                t1 = min(t_lat, t0 + chunk_t)
                z_sub = z_denorm[b0:b1, :, t0:t1, :, :]
                if spatial_tile is None:
                    raw = self._decode_sol_raw_chunk(z_sub, t0, first_frame_only=first_frame_only)
                else:
                    th, tw = spatial_tile
                    ov_h, ov_w = spatial_overlap
                    raw = self._decode_sol_spatial_tiled_chunk(
                        z_sub, t0, th, tw, ov_h, ov_w, first_frame_only=first_frame_only
                    )
                fin = self._finalize_pixels(raw)
                nf = fin.shape[2]
                output_buffer[b0:b1, :, write_pos : write_pos + nf, :, :].copy_(
                    fin.to(device=output_buffer.device, dtype=output_buffer.dtype)
                )
                write_pos += nf
                del raw, fin, z_sub
                if first_frame_only:
                    break
        return output_buffer

    def _decode_sol_with_backoff(
        self,
        z_denorm,
        output_buffer,
        *,
        initial_chunk_t=None,
        explicit_spatial_tile=None,
        explicit_spatial_overlap=None,
        first_frame_only=False,
    ):
        b, _c, t_lat, h, w = z_denorm.shape
        free_vram, total_vram = (
            self._vram_override if self._vram_override is not None else _query_vram_stats(z_denorm.device)
        )
        cur_batch = b
        if first_frame_only:
            # Keep the repeated 5-latent still-image block intact; OOM falls back to batch=1 then spatial tiling.
            chunk_t = t_lat
        elif initial_chunk_t is not None:
            chunk_t = max(1, min(t_lat, int(initial_chunk_t)))
        else:
            chunk_t = plan_adaptive_temporal_chunk(
                free_vram,
                total_vram,
                b,
                t_lat,
                h,
                w,
                self.dim,
                self.ffn_dim,
                z_denorm.dtype,
                time_block=self.time_block,
                globals_per_block=self.globals_per_block,
            )
        spatial_mode = explicit_spatial_tile is not None
        if spatial_mode:
            tile_h, tile_w = int(explicit_spatial_tile[0]), int(explicit_spatial_tile[1])
            ov_h, ov_w = (
                (int(explicit_spatial_overlap[0]), int(explicit_spatial_overlap[1]))
                if explicit_spatial_overlap is not None
                else (_SPATIAL_OVERLAP_LATENT_DEFAULT, _SPATIAL_OVERLAP_LATENT_DEFAULT)
            )
        else:
            tile_h, tile_w = h, w
            ov_h = ov_w = _SPATIAL_OVERLAP_LATENT_DEFAULT

        while True:
            oom_hit = False
            oom_cls = None
            oom_msg = ""
            try:
                eff_ov = (min(ov_h, max(0, tile_h - 1)), min(ov_w, max(0, tile_w - 1)))
                return self._execute_sol_plan(
                    z_denorm,
                    output_buffer,
                    cur_batch,
                    chunk_t,
                    (tile_h, tile_w) if spatial_mode else None,
                    eff_ov,
                    first_frame_only=first_frame_only,
                )
            except Exception as exc:  # noqa: BLE001
                if not _is_oom_error(exc):
                    raise
                oom_hit = True
                oom_cls = type(exc)
                oom_msg = str(exc)

            # Exited except block: traceback frame references are now released before cleanup.
            if oom_hit:
                gc.collect()
                _empty_device_cache(z_denorm.device)
                if cur_batch > 1:
                    cur_batch = 1
                elif not first_frame_only and chunk_t > self.time_block:
                    chunk_t = next_oom_temporal_chunk(chunk_t, self.time_block)
                elif not first_frame_only and chunk_t > 1:
                    chunk_t = 1
                elif not spatial_mode and (h > 1 or w > 1):
                    spatial_mode = True
                    tile_h = max(1, (h + 1) // 2) if h > 1 else 1
                    tile_w = max(1, (w + 1) // 2) if w > 1 else 1
                elif spatial_mode and (tile_h > 1 or tile_w > 1):
                    if tile_h >= tile_w and tile_h > 1:
                        nxt = max(1, (tile_h + 1) // 2)
                        tile_h = nxt if nxt < tile_h else tile_h - 1
                    else:
                        nxt = max(1, (tile_w + 1) // 2)
                        tile_w = nxt if nxt < tile_w else tile_w - 1
                else:
                    raise oom_cls(oom_msg)

    def decode(self, z, output_buffer=None):
        _validate_finite_tensor(z, "latent z")
        out_shape = self.decode_output_shape(z.shape)
        if output_buffer is None:
            output_buffer = torch.empty(out_shape, dtype=torch.float32, device=_intermediate_device())
        lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        z_denorm = (z.float() * ls + lm).to(dtype=z.dtype)
        # Repeat lone still latent T==1 to a full time_block (5) before decoding; emit only 1st valid frame.
        is_still = z_denorm.shape[2] == 1
        if is_still:
            z_denorm = z_denorm.repeat(1, 1, self.time_block, 1, 1)
        return self._decode_sol_with_backoff(z_denorm, output_buffer, first_frame_only=is_still)

    def decode_tiled(self, z, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
        _validate_finite_tensor(z, "latent z")
        out_shape = self.decode_output_shape(z.shape)
        output_buffer = torch.empty(out_shape, dtype=torch.float32, device=_intermediate_device())
        lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        z_denorm = (z.float() * ls + lm).to(dtype=z.dtype)

        is_still = z_denorm.shape[2] == 1
        if is_still:
            z_denorm = z_denorm.repeat(1, 1, self.time_block, 1, 1)

        _b, _c, t_lat, h, w = z_denorm.shape
        # ComfyUI VAEDecodeTiled passes tile_x, tile_y, overlap in latent-cell units.
        tx_lat = h if tile_y is None else max(1, int(tile_y))
        tw_lat = w if tile_x is None else max(1, int(tile_x))
        if overlap is None:
            ov_h = min(_SPATIAL_OVERLAP_LATENT_DEFAULT, max(0, tx_lat - 1))
            ov_w = min(_SPATIAL_OVERLAP_LATENT_DEFAULT, max(0, tw_lat - 1))
        else:
            ov_req = max(0, int(overlap))
            ov_h = min(ov_req, max(0, tx_lat - 1))
            ov_w = min(ov_req, max(0, tw_lat - 1))
        init_t = None
        if not is_still and tile_t is not None:
            t_req = max(1, int(tile_t))
            init_t = (t_req // self.time_block) * self.time_block if t_req >= self.time_block else t_req
            init_t = max(1, min(t_lat, init_t))

        spatial_tile = (tx_lat, tw_lat) if (tile_x is not None or tile_y is not None) else None
        return self._decode_sol_with_backoff(
            z_denorm,
            output_buffer,
            initial_chunk_t=init_t,
            explicit_spatial_tile=spatial_tile,
            explicit_spatial_overlap=(ov_h, ov_w),
            first_frame_only=is_still,
        )

    def _ensure_encoder(self, target_device=None):
        return _ensure_h3_encoder(self, target_device=target_device)

    def encode(self, x, device=None):
        dev, dt = _resolve_encode_target(self, x, device=device)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _encode_video_or_tiled(self, x_in, device=dev)

    def encode_tiled(self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
        dev, dt = _resolve_encode_target(self, x, device=None)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _encode_video_or_tiled(self, x_in, device=dev, tile_x=tile_x, tile_y=tile_y, overlap=overlap)


# -- Standard video decoder helper & lazy ComfyUI subclasses ------------------

class _QuantFunc36LDecoder(nn.Module):
    """Standard video VAE decoder using Int8ConvRotLinear/dense slots, attention_mode, and FP32 norm_out."""

    def __init__(self, spec, target_dtype, attention_mode, sd):
        super().__init__()
        self.arch = spec.arch
        self.is_vit2d = (spec.arch == "vit2d")
        self.is_ph3_vit = (spec.arch == "ph3_vit")
        self.dim = int(spec.dim)
        self.ffn_dim = int(spec.ffn_dim)
        self.heads = int(spec.heads)
        self.dim_head = int(spec.dim_head)
        self.patch_size = int(spec.vae_ratio)
        self.patch_size_t = int(spec.vae_ratio_t)
        self.out_channels = int(spec.out_channels)
        self.register_count = int(spec.register_count)
        self.rope_theta = float(spec.rope_theta)
        self.rot_dim = int(round(self.dim_head * spec.rope_dim_ratio))
        self.eps = float(spec.eps)
        self.attention_mode = attention_mode

        rope_axes = 2 if self.is_vit2d else 3
        freq_dim = self.rot_dim // (2 * rope_axes)
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(freq_dim, dtype=torch.float32) / float(freq_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("qk_norm_scale", torch.ones(self.dim_head, dtype=target_dtype), persistent=False)

        (
            self.x_embedder,
            reg_param,
            self.transformer_blocks,
            self.norm_out,
            self.proj_out,
            self._proj_out_fp32,
        ) = _build_and_load_decoder_core(spec, target_dtype, sd)
        if reg_param is not None:
            self.register_tokens = reg_param
        else:
            self.register_parameter("register_tokens", None)

    def _build_rope(self, t, h, w, num_suffix, device, dtype):
        if self.is_vit2d:
            rope_axes = 2
            coords_list = [
                (torch.arange(0.5, dim_sz, dtype=torch.float32, device=device) / float(dim_sz)) * 2.0 - 1.0
                for dim_sz in (h, w)
            ]
        elif self.is_ph3_vit:
            rope_axes = 3
            c_t = torch.full((t,), 2.0 * (0.5 / 7.0) - 1.0, dtype=torch.float32, device=device)
            coords_list = [
                c_t,
                (torch.arange(0.5, h, dtype=torch.float32, device=device) / float(h)) * 2.0 - 1.0,
                (torch.arange(0.5, w, dtype=torch.float32, device=device) / float(w)) * 2.0 - 1.0,
            ]
        else:
            rope_axes = 3
            coords_list = [
                (torch.arange(0.5, dim_sz, dtype=torch.float32, device=device) / float(dim_sz)) * 2.0 - 1.0
                for dim_sz in (t, h, w)
            ]
        img_ids = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1).reshape(1, -1, rope_axes)
        suffix_ids = torch.zeros((1, num_suffix, rope_axes), device=device, dtype=torch.float32)
        all_ids = torch.cat([img_ids, suffix_ids], dim=1)
        angles = (2.0 * math.pi) * all_ids[:, :, :, None] * self.inv_freq.to(device=device, dtype=torch.float32)[None, None, None, :]
        angles = angles.flatten(2, 3)
        c, s = torch.cos(angles), torch.sin(angles)
        table = torch.stack([c, -s, s, c], dim=-1).reshape(1, all_ids.shape[1], 1, angles.shape[-1], 2, 2)
        return table.to(dtype=dtype)

    def forward(self, x, *, first_token_only=False):
        b, _c, lt, lh, lw = x.shape
        device, dtype = x.device, x.dtype
        h = F.linear(
            x.flatten(2).transpose(1, 2),
            self.x_embedder.weight.to(device=device, dtype=dtype),
            None if self.x_embedder.bias is None else self.x_embedder.bias.to(device=device, dtype=dtype),
        )
        num_patches = h.shape[1]
        num_suffix = 1 + self.register_count
        zero_tok = torch.zeros((b, 1, self.dim), device=device, dtype=dtype)
        if self.register_tokens is not None and self.register_count > 0:
            h = torch.cat(
                [h, self.register_tokens.to(device=device, dtype=dtype).expand(b, -1, -1), zero_tok],
                dim=1,
            )
        else:
            h = torch.cat([h, zero_tok], dim=1)
        seq_len = h.shape[1]

        rotary = self._build_rope(lt, lh, lw, num_suffix, device, dtype)
        qk_scale = self.qk_norm_scale.to(device=device, dtype=dtype)
        ck = _get_comfy_kitchen()
        can_int8_attn = self.attention_mode == "auto" and _is_cuda_tensor(h) and _ck_int8_attention_available(device)

        for blk in self.transformer_blocks:
            qkv = _call_linear_slot(
                blk.to_qkv,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.eps,
            )
            qkv = qkv.view(b, seq_len, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q, k, rotary, qk_scale, eps=blk.eps, rot_dim=self.rot_dim, inplace=True
            )
            q, k, v = (t_i.transpose(1, 2) for t_i in (q, k, v))
            if can_int8_attn and blk.is_int8 and ck is not None:
                out = ck.int8_attention(q, k, v)
            else:
                out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2).reshape(b, seq_len, self.dim)
            s1 = blk.scale1.to(device=device, dtype=dtype)
            s2 = blk.scale2.to(device=device, dtype=dtype)
            h = _call_linear_slot(blk.to_out, out, residual=h, residual_scale=s1)
            h_ff = _call_linear_slot(
                blk.ff_w1,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm2.weight,
                input_act_eps=blk.eps,
            )
            h = _call_linear_slot(blk.ff_w2, h_ff, input_act="swiglu", residual=h, residual_scale=s2)
            del qkv, q, k, v, out, h_ff

        out_lt = 1 if first_token_only else lt
        h_pix = h[:, : out_lt * lh * lw, :] if first_token_only else h[:, :num_patches, :]
        no_w = self.norm_out.weight.to(device=device, dtype=torch.float32)
        no_b = None if self.norm_out.bias is None else self.norm_out.bias.to(device=device, dtype=torch.float32)
        h_norm = F.layer_norm(h_pix.float(), (self.dim,), weight=no_w, bias=no_b, eps=self.eps)
        proj_dt = torch.float32 if self._proj_out_fp32 else dtype
        out = F.linear(
            h_norm.to(proj_dt),
            self.proj_out.weight.to(device=device, dtype=proj_dt),
            None if self.proj_out.bias is None else self.proj_out.bias.to(device=device, dtype=proj_dt),
        )
        out = out.view(
            b, out_lt, lh, lw, self.out_channels, self.patch_size_t, self.patch_size, self.patch_size
        )
        out = out.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return out.reshape(
            b, self.out_channels, out_lt * self.patch_size_t, lh * self.patch_size, lw * self.patch_size
        )


def _get_comfy_vae_classes():
    """Lazily build and cache ComfyUI-facing subclasses decorated with @console_safe_methods."""
    global _COMFY_CLASSES_CACHE
    if _COMFY_CLASSES_CACHE is not None:
        return _COMFY_CLASSES_CACHE
    with _COMFY_CLASSES_LOCK:
        if _COMFY_CLASSES_CACHE is not None:
            return _COMFY_CLASSES_CACHE
        import comfy.model_management as mm  # noqa: PLC0415
        import comfy.model_patcher as mp  # noqa: PLC0415
        import comfy.sd as csd  # noqa: PLC0415
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # noqa: PLC0415

        @_console_safe_methods
        class _QuantFunc36LVideoVAE(MiniMaxH3VideoVAE):
            """Subclass of ComfyUI MiniMaxH3VideoVAE with L2-friendly 2D+T batch decode & zero wasted init."""

            comfy_has_chunked_io = True
            _qf_is_minimax_h3_video_vae = True

            def __init__(self, spec, target_dtype, attention_mode, sd, *, defer_encoder=False):
                # Initialize nn.Module directly (bypassing MiniMaxH3VideoVAE.__init__'s unused upstream decoder
                # & unconditional EncoderFCN3D allocation) while preserving full MiniMaxH3VideoVAE contract.
                nn.Module.__init__(self)
                defaults = _minimax_h3_defaults()
                self.arch = spec.arch
                self.spec = spec
                self.vae_ratio = int(spec.vae_ratio)
                self.vae_ratio_t = int(spec.vae_ratio_t)
                self.latent_channels = int(spec.latent_channels)
                self.out_channels = int(spec.out_channels)
                if self.vae_ratio_t == 1:
                    self.clip_length = 1
                    self.token_drop = 0
                    self.frame_pre_padding = 0
                    self.tokens_chunk_size = 1
                    self.token_overlap = 0
                    self.frame_overlap = 0
                    self.time_block = 1
                else:
                    self.clip_length = int(defaults["clip_length"])
                    self.token_drop = int(defaults["token_drop"])
                    self.frame_pre_padding = (-self.clip_length) % self.vae_ratio_t
                    self.tokens_chunk_size = int(math.ceil(self.clip_length / self.vae_ratio_t))
                    self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
                    self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)
                    self.time_block = self.tokens_chunk_size
                self.noncausal = False
                self.still_frame = None
                self.tiling = True
                self.tile_size = int(defaults["tile_size"])
                self.tile_overlap_min = int(defaults["tile_overlap_min"])
                self.attention_mode = attention_mode
                self.compute_dtype = target_dtype
                self.has_encoder = bool(spec.has_encoder)
                self._tile_batch_override = None
                self._t_batch_override = None
                self._vram_override = None
                self._encoder_lock = threading.Lock()
                self._qf_patchers = weakref.WeakSet()

                self.decoder = _QuantFunc36LDecoder(spec, target_dtype, attention_mode, sd)
                self._proj_out_fp32 = bool(self.decoder._proj_out_fp32)

                has_pqc_b = f"{spec.post_quant_conv_prefix}post_quant_conv.bias" in sd
                self.post_quant_conv = nn.Conv3d(
                    self.latent_channels, self.latent_channels, 1, bias=has_pqc_b, dtype=target_dtype
                )
                _load_conv3d_1x1_from_sd(
                    self.post_quant_conv, sd, spec.post_quant_conv_prefix, "post_quant_conv", target_dtype
                )

                if self.has_encoder and int((spec.encoder_config or {}).get("conv_in_ndim", 5)) == 4:
                    self.encoder = None
                    self.quant_conv = None
                elif self.has_encoder and not defer_encoder:
                    self.encoder, self.quant_conv = _build_and_load_h3_encoder(spec, sd, target_dtype)
                else:
                    self.encoder = None
                    self.quant_conv = None

                self.register_buffer("latents_mean", torch.tensor(spec.latents_mean, dtype=torch.float32))
                self.register_buffer("latents_std", torch.tensor(spec.latents_std, dtype=torch.float32))
                self.register_buffer(
                    "pixel_mean",
                    torch.tensor(defaults["pixel_mean"], dtype=torch.float32).view(1, 3, 1, 1, 1),
                    persistent=False,
                )
                self.register_buffer(
                    "pixel_std",
                    torch.tensor(defaults["pixel_std"], dtype=torch.float32).view(1, 3, 1, 1, 1),
                    persistent=False,
                )

            def decode_output_shape(self, input_shape):
                return _h3_decode_output_shape(
                    input_shape,
                    latent_channels=self.latent_channels,
                    out_channels=self.out_channels,
                    time_block=self.time_block,
                    vae_ratio_t=self.vae_ratio_t,
                    vae_ratio=self.vae_ratio,
                )

            def _apply(self, fn, recurse=True):
                return _apply_with_fp32_guard(self, super()._apply, fn, recurse, self.decoder.proj_out)

            def _ensure_encoder(self, target_device=None):
                return _ensure_h3_encoder(self, target_device=target_device)

            def _encode_moments(self, x):
                dev, dt = _resolve_encode_target(self, x, device=None)
                self._ensure_encoder(target_device=dev)
                x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
                return _encode_moments_safe(self.encoder, self.quant_conv, x_in)

            def _decode_pixels(self, z, *, first_token_only=False):
                z_pqc = F.conv3d(
                    z,
                    self.post_quant_conv.weight.to(device=z.device, dtype=z.dtype),
                    None if self.post_quant_conv.bias is None else self.post_quant_conv.bias.to(device=z.device, dtype=z.dtype),
                )
                return self.decoder(z_pqc, first_token_only=first_token_only)

            def _decode_tile_groups_with_backoff(
                self, clip_tensors, y_idx, y_len, x_idx, x_len, *, first_token_only=False
            ):
                """Decode 1..t_batch temporal clips across full 2D grid with L2-friendly batching & OOM backoff."""
                device = clip_tensors[0].device
                dtype = clip_tensors[0].dtype
                b = int(clip_tensors[0].shape[0])
                t_clip = int(clip_tensors[0].shape[2])
                ny, nx = len(y_idx), len(x_idx)
                tiles_per_clip = ny * nx
                max_tile_h = max(y_len) // self.vae_ratio
                max_tile_w = max(x_len) // self.vae_ratio
                seq_len_tile = t_clip * max_tile_h * max_tile_w + 1 + self.decoder.register_count

                if self._tile_batch_override is not None:
                    tile_batch = max(1, min(_MAX_TILE_BATCH, int(self._tile_batch_override)))
                else:
                    free_v, total_v = (
                        self._vram_override if self._vram_override is not None else _query_vram_stats(device)
                    )
                    tile_batch = plan_adaptive_tile_batch(
                        free_v, total_v, b, seq_len_tile, self.decoder.dim, self.decoder.ffn_dim, dtype
                    )

                cur_t_batch = len(clip_tensors)
                if self._t_batch_override is not None:
                    cur_t_batch = max(1, min(cur_t_batch, int(self._t_batch_override)))
                elif tile_batch <= tiles_per_clip:
                    cur_t_batch = 1
                else:
                    cur_t_batch = min(cur_t_batch, max(1, tile_batch // tiles_per_clip))
                    if seq_len_tile >= 1000 and tiles_per_clip * cur_t_batch > 8:
                        cur_t_batch = min(cur_t_batch, 2)

                while True:
                    oom_hit = False
                    oom_cls = None
                    oom_msg = ""
                    last_actual_batch = tile_batch
                    try:
                        active_clips = clip_tensors[:cur_t_batch]
                        by_shape = OrderedDict()
                        for ci, clip_z in enumerate(active_clips):
                            for i, (yp, yl) in enumerate(zip(y_idx, y_len)):
                                zy, zyl = yp // self.vae_ratio, yl // self.vae_ratio
                                for j, (xp, xl) in enumerate(zip(x_idx, x_len)):
                                    zx, zxl = xp // self.vae_ratio, xl // self.vae_ratio
                                    sl = clip_z[..., zy : zy + zyl, zx : zx + zxl]
                                    by_shape.setdefault((zyl, zxl), []).append((ci, i, j, sl))

                        results = [[[None] * nx for _ in range(ny)] for _ in range(cur_t_batch)]
                        for _shape_key, items in by_shape.items():
                            for k0 in range(0, len(items), tile_batch):
                                batch_items = items[k0 : k0 + tile_batch]
                                last_actual_batch = len(batch_items)
                                if len(batch_items) == 1:
                                    ci, i, j, sl = batch_items[0]
                                    results[ci][i][j] = (
                                        self._decode_pixels(sl, first_token_only=True)
                                        if first_token_only
                                        else self._decode_pixels(sl)
                                    )
                                else:
                                    stacked = torch.cat([it[3] for it in batch_items], dim=0)
                                    dec_batch = (
                                        self._decode_pixels(stacked, first_token_only=True)
                                        if first_token_only
                                        else self._decode_pixels(stacked)
                                    )
                                    decoded_chunks = dec_batch.chunk(len(batch_items), dim=0)
                                    for (ci, i, j, _sl), dec_t in zip(batch_items, decoded_chunks):
                                        results[ci][i][j] = dec_t
                                    del stacked, dec_batch, decoded_chunks
                        return results
                    except Exception as exc:  # noqa: BLE001
                        if not _is_oom_error(exc):
                            raise
                        oom_hit = True
                        oom_cls = type(exc)
                        oom_msg = str(exc)

                    if oom_hit:
                        gc.collect()
                        _empty_device_cache(device)
                        if cur_t_batch > 1:
                            cur_t_batch = 1
                        elif min(tile_batch, last_actual_batch) > 1:
                            tile_batch = max(1, min(tile_batch, last_actual_batch) // 2)
                        else:
                            raise oom_cls(oom_msg)

            def tiled_decode(
                self,
                z,
                *,
                tile_y_px=None,
                tile_x_px=None,
                overlap_y_px=None,
                overlap_x_px=None,
                first_token_only=False,
            ):
                height = int(z.shape[-2]) * self.vae_ratio
                width = int(z.shape[-1]) * self.vae_ratio
                ty = self.tile_size if tile_y_px is None else max(self.vae_ratio, int(tile_y_px))
                tx = self.tile_size if tile_x_px is None else max(self.vae_ratio, int(tile_x_px))
                oy = self.tile_overlap_min if overlap_y_px is None else max(0, int(overlap_y_px))
                ox = self.tile_overlap_min if overlap_x_px is None else max(0, int(overlap_x_px))
                y_idx, y_len, y_ov = _split_axis_with_zero_overlap_guard(height, ty, oy, unit=self.vae_ratio)
                x_idx, x_len, x_ov = _split_axis_with_zero_overlap_guard(width, tx, ox, unit=self.vae_ratio)
                decoded_grids = self._decode_tile_groups_with_backoff(
                    [z], y_idx, y_len, x_idx, x_len, first_token_only=first_token_only
                )
                return _stitch_2d_tile_grid(decoded_grids[0], y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width)

            def decode_temporal(
                self, z, output_buffer=None, *, tile_y_px=None, tile_x_px=None, overlap_y_px=None, overlap_x_px=None
            ):
                chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
                split_count = int(self.token_drop > 0) + 1
                if output_buffer is None:
                    output_buffer = torch.empty(
                        self.decode_output_shape(z.shape), dtype=torch.float32, device=_intermediate_device()
                    )
                pad_tokens, num_chunks = self._decode_temporal_chunks(z.shape[2])
                if pad_tokens > 0:
                    pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
                    z = torch.cat([z, pad_z], dim=2)

                height = int(z.shape[-2]) * self.vae_ratio
                width = int(z.shape[-1]) * self.vae_ratio
                ty = self.tile_size if tile_y_px is None else max(self.vae_ratio, int(tile_y_px))
                tx = self.tile_size if tile_x_px is None else max(self.vae_ratio, int(tile_x_px))
                oy = self.tile_overlap_min if overlap_y_px is None else max(0, int(overlap_y_px))
                ox = self.tile_overlap_min if overlap_x_px is None else max(0, int(overlap_x_px))
                y_idx, y_len, y_ov = _split_axis_with_zero_overlap_guard(height, ty, oy, unit=self.vae_ratio)
                x_idx, x_len, x_ov = _split_axis_with_zero_overlap_guard(width, tx, ox, unit=self.vae_ratio)

                clip_ranges = [
                    (i * self.tokens_chunk_size, i * self.tokens_chunk_size + self.tokens_chunk_size + self.token_overlap)
                    for i in range(num_chunks)
                ]
                dec = output_buffer
                dec_overlap = None
                write_pos = 0

                def _write_part(part):
                    nonlocal write_pos
                    part_frames = part.shape[2]
                    if part_frames <= 0:
                        return
                    fin = self._finalize_pixels(part)
                    copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
                    if copy_frames > 0:
                        dec[:, :, write_pos : write_pos + copy_frames, :, :].copy_(
                            fin[:, :, :copy_frames, :, :].to(device=dec.device, dtype=dec.dtype)
                        )
                        write_pos += copy_frames

                ci = 0
                while ci < num_chunks:
                    t0_base, t1_base = clip_ranges[ci]
                    base_slice = z[:, :, t0_base:t1_base, :, :]
                    base_t = base_slice.shape[2]
                    group_clips = [base_slice]
                    cj = ci + 1
                    while cj < num_chunks:
                        ts, te = clip_ranges[cj]
                        nxt = z[:, :, ts:te, :, :]
                        if nxt.shape[2] != base_t:
                            break
                        group_clips.append(nxt)
                        cj += 1

                    decoded_grids = self._decode_tile_groups_with_backoff(
                        group_clips, y_idx, y_len, x_idx, x_len
                    )
                    consumed = len(decoded_grids)
                    for local_idx in range(consumed):
                        chunk_idx = ci + local_idx
                        clip_dec = _stitch_2d_tile_grid(
                            decoded_grids[local_idx], y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width
                        )
                        for j in range(split_count):
                            f_start = j * chunk_dec
                            f_end = min(f_start + chunk_dec, clip_dec.shape[2])
                            sub = clip_dec[:, :, f_start:f_end, :, :]
                            sub = sub[:, :, self.frame_pre_padding :, :, :]
                            if j == 0:
                                if dec_overlap is not None:
                                    if self.frame_overlap > 0:
                                        sub = _blend_tiles_linear(dec_overlap, sub, self.frame_overlap, dim=-3)
                                    dec_overlap = None
                                _write_part(sub)
                            else:
                                dec_overlap = sub.contiguous()
                        if chunk_idx == num_chunks - 1 and dec_overlap is not None:
                            _write_part(dec_overlap)
                            dec_overlap = None
                        del clip_dec
                    del group_clips, decoded_grids
                    ci += consumed
                return dec

            def _decode_still_frame(self, z_denorm, *, tile_y_px=None, tile_x_px=None, overlap_y_px=None, overlap_x_px=None):
                if self.vae_ratio_t == 1:
                    raw = self.tiled_decode(
                        z_denorm,
                        tile_y_px=tile_y_px,
                        tile_x_px=tile_x_px,
                        overlap_y_px=overlap_y_px,
                        overlap_x_px=overlap_x_px,
                        first_token_only=True,
                    )
                    return self._finalize_pixels(raw)
                # Upstream ComfyUI repeats lone still latent T==1 to tokens_chunk_size (5),
                # decodes the full 5-latent temporal block, and keeps the 1st valid frame (slice(3, 4)).
                z_rep = z_denorm.repeat(1, 1, self.tokens_chunk_size, 1, 1)
                raw = self.tiled_decode(
                    z_rep,
                    tile_y_px=tile_y_px,
                    tile_x_px=tile_x_px,
                    overlap_y_px=overlap_y_px,
                    overlap_x_px=overlap_x_px,
                    first_token_only=True,
                )
                return self._finalize_pixels(raw[:, :, self.frame_pre_padding : self.frame_pre_padding + 1, :, :])

            def _validate_latent_z(self, z):
                _validate_h3_latent_z(z, self.latent_channels, vae_ratio_t=self.vae_ratio_t)

            def decode(self, z, output_buffer=None):
                self._validate_latent_z(z)
                is_4d = z.ndim == 4
                out_shape = self.decode_output_shape(z.shape)
                if output_buffer is not None and (
                    not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != out_shape
                ):
                    raise ValueError(
                        f"QuantFuncH3VAE: output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                        f"!= expected {out_shape!r}"
                    )
                z_5d = z.unsqueeze(2) if is_4d else z
                lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                z_denorm = (z_5d.float() * ls + lm).to(dtype=z_5d.dtype)
                if z_denorm.shape[2] == 1:
                    dec = self._decode_still_frame(z_denorm)
                    res_t = dec.squeeze(2) if is_4d else dec
                    if output_buffer is None:
                        return res_t.to(device=_intermediate_device(), dtype=torch.float32)
                    output_buffer.copy_(res_t.to(device=output_buffer.device, dtype=output_buffer.dtype))
                    return output_buffer
                return self.decode_temporal(z_denorm, output_buffer=output_buffer)

            def decode_tiled(self, z, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
                self._validate_latent_z(z)
                is_4d = z.ndim == 4
                z_5d = z.unsqueeze(2) if is_4d else z
                lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                z_denorm = (z_5d.float() * ls + lm).to(dtype=z_5d.dtype)
                # ComfyUI VAEDecodeTiled passes tile_x, tile_y, overlap in latent-cell units.
                tx_px = None if tile_x is None else max(self.vae_ratio, int(tile_x) * self.vae_ratio)
                ty_px = None if tile_y is None else max(self.vae_ratio, int(tile_y) * self.vae_ratio)
                eff_tx = self.tile_size if tx_px is None else tx_px
                eff_ty = self.tile_size if ty_px is None else ty_px
                if overlap is None:
                    ov_x = min(self.tile_overlap_min, max(0, eff_tx - self.vae_ratio))
                    ov_y = min(self.tile_overlap_min, max(0, eff_ty - self.vae_ratio))
                else:
                    ov_px = max(0, int(overlap) * self.vae_ratio)
                    ov_x = min(ov_px, max(0, eff_tx - self.vae_ratio))
                    ov_y = min(ov_px, max(0, eff_ty - self.vae_ratio))
                output_buffer = torch.empty(
                    self.decode_output_shape(z.shape), dtype=torch.float32, device=_intermediate_device()
                )
                if z_denorm.shape[2] == 1:
                    fin = self._decode_still_frame(
                        z_denorm, tile_y_px=eff_ty, tile_x_px=eff_tx, overlap_y_px=ov_y, overlap_x_px=ov_x
                    )
                    res_t = fin.squeeze(2) if is_4d else fin
                    output_buffer.copy_(res_t.to(device=output_buffer.device, dtype=output_buffer.dtype))
                    return output_buffer
                return self.decode_temporal(
                    z_denorm,
                    output_buffer=output_buffer,
                    tile_y_px=eff_ty,
                    tile_x_px=eff_tx,
                    overlap_y_px=ov_y,
                    overlap_x_px=ov_x,
                )

            def encode(self, x, device=None):
                dev, dt = _resolve_encode_target(self, x, device=device)
                self._ensure_encoder(target_device=dev)
                x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
                return _encode_video_or_tiled(self, x_in, device=dev)

            def encode_tiled(self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
                dev, dt = _resolve_encode_target(self, x, device=None)
                self._ensure_encoder(target_device=dev)
                x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
                return _encode_video_or_tiled(self, x_in, device=dev, tile_x=tile_x, tile_y=tile_y, overlap=overlap)

        @_console_safe_methods
        class _QuantFuncNativeVaePatcher(mp.ModelPatcher):
            """ComfyUI ModelPatcher bridge tracking native qf_vae_t VRAM without ModelPatcherDynamic double-unload."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._qf_torch_size_sig = self._torch_size_sig()
                patchers = getattr(self.model, "_qf_patchers", None)
                if patchers is not None:
                    patchers.add(self)

            def _torch_size_sig(self):
                return (
                    id(getattr(self.model, "encoder", None)),
                    id(getattr(self.model, "_python_fallback", None)),
                )

            def _engine(self):
                return getattr(getattr(self, "model", None), "_qf", None)

            def _vae_identity(self):
                eng = self._engine()
                if eng is None:
                    return None
                id_fn = getattr(eng, "_engine_identity", None)
                if callable(id_fn):
                    return id_fn()
                vae_ptr = getattr(eng, "vae", None)
                if vae_ptr is None:
                    return None
                val = getattr(vae_ptr, "value", vae_ptr)
                if val is None:
                    return None
                lib = getattr(eng, "lib", None)
                lib_id = qfe.library_identity(lib) if qfe is not None and lib is not None else ("id", id(lib))
                return ("vae", lib_id, int(val))

            def is_clone(self, other):
                if super().is_clone(other):
                    return True
                if not isinstance(other, _QuantFuncNativeVaePatcher):
                    return False
                self_id = self._vae_identity()
                other_id = other._vae_identity()
                return self_id is not None and self_id == other_id

            def _torch_model_size(self):
                sig = self._torch_size_sig()
                if sig != getattr(self, "_qf_torch_size_sig", None):
                    self.size = 0
                    self._qf_torch_size_sig = sig
                return super().model_size()

            def clone(self, *args, **kwargs):
                cloned = super().clone(*args, **kwargs)
                if isinstance(cloned, _QuantFuncNativeVaePatcher):
                    cloned.size = 0
                    cloned._qf_torch_size_sig = cloned._torch_size_sig()
                    patchers = getattr(cloned.model, "_qf_patchers", None)
                    if patchers is not None:
                        patchers.add(cloned)
                return cloned

            def is_dynamic(self):
                return False

            def loaded_size(self):
                base = super().loaded_size()
                eng = self._engine()
                if eng is None:
                    return base
                return base + int(eng.resident_vram_bytes())

            def model_size(self):
                base = int(self._torch_model_size())
                eng = self._engine()
                if eng is None:
                    return max(1, base)
                resident = int(eng.resident_vram_bytes())
                cap = int(getattr(eng, "capacity_bytes", 0) or 0)
                if resident or cap:
                    return max(1, base + max(resident, cap))
                cold_fn = getattr(eng, "cold_vram_need_bytes", None)
                cold = cold_fn() if callable(cold_fn) else getattr(eng, "cold_estimate", None)
                cold_bytes = int(getattr(cold, "bytes", 0) or 0) if cold is not None else 0
                if cold is not None and getattr(cold, "bytes", None) is not None and cold_bytes > 0:
                    total_vram = None
                    load_dev = getattr(self, "load_device", None)
                    if getattr(load_dev, "type", None) == "cuda":
                        try:
                            total_vram = int(mm.get_total_memory(load_dev))
                        except Exception:  # noqa: BLE001
                            total_vram = None
                    budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
                    eff_fn = getattr(cold, "effective_model_bytes", None)
                    native_sz = int(eff_fn(total_vram, vram_budget_bytes=budget)) if callable(eff_fn) else cold_bytes
                else:
                    native_sz = int(getattr(self.model, "_qf_cold_fallback_bytes", 0) or 0)
                return max(1, base + native_sz)

            def memory_required(self, input_shape=None, cond_shapes=None, **_kw):
                fn = getattr(self.model, "memory_required", None)
                if callable(fn):
                    return int(fn(input_shape, cond_shapes))
                return int(super().memory_required(input_shape, cond_shapes)) if input_shape is not None else 0

            def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
                if device_to != self.load_device:
                    raise ValueError("a QuantFunc native VAE cannot migrate its native resources")
                if extra_memory < 0:
                    self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
                    return 0
                eng = self._engine()
                before_native = int(eng.resident_vram_bytes()) if eng is not None else 0
                before_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
                super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)
                # ComfyUI's full_load path writes self.model_size() (which includes native bytes) into
                # model_loaded_weight_memory; clamp to Torch-only size so loaded_size() never double-counts.
                torch_size = int(self._torch_model_size())
                if getattr(self.model, "model_loaded_weight_memory", 0) > torch_size:
                    self.model.model_loaded_weight_memory = torch_size
                after_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
                after_native = int(eng.resident_vram_bytes()) if eng is not None else 0
                return max(0, (after_torch - before_torch) + (after_native - before_native))

            def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
                freed_native = 0
                u64_max = qfe.QF_UINT64_MAX if qfe is not None else (1 << 64) - 1
                if isinstance(memory_to_free, float) and math.isinf(memory_to_free):
                    want = u64_max if memory_to_free > 0 else 0
                else:
                    want = max(0, min(int(memory_to_free), u64_max))
                eng = self._engine()
                if want > 0 and eng is not None and callable(getattr(eng, "unload_vram", None)):
                    try:
                        freed_native = int(eng.unload_vram(want))
                    except Exception as exc:  # noqa: BLE001 - busy / OOM handler must not crash unload
                        _log.warning("[qf_native] VAE partial VRAM unload skipped (busy or error): %s", exc)
                freed_torch = int(
                    super().partially_unload(device_to, memory_to_free, force_patch_weights=force_patch_weights) or 0
                )
                extra_freed = 0
                fb = getattr(self.model, "_python_fallback", None)
                if self._engine() is None and want > freed_torch and fb is not None and device_to is not None:
                    seen_ptrs = set()
                    for m in self.model.modules():
                        if want < u64_max and (freed_torch + extra_freed) >= want:
                            break
                        direct_params = list(m.named_parameters(recurse=False))
                        direct_bufs = list(m.named_buffers(recurse=False))
                        has_on_other = any(
                            p.device != device_to for _, p in direct_params if p is not None
                        ) or any(
                            b.device != device_to for _, b in direct_bufs if b is not None
                        )
                        if not has_on_other:
                            continue
                        non_pers = getattr(m, "_non_persistent_buffers_set", set())
                        mod_bytes = 0
                        for _pname, p in direct_params:
                            if p is not None and p.device != device_to:
                                ptr = int(p.data_ptr())
                                if ptr not in seen_ptrs:
                                    seen_ptrs.add(ptr)
                                    mod_bytes += int(p.nbytes)
                        for bname, b in direct_bufs:
                            if b is not None and b.device != device_to and bname not in non_pers:
                                ptr = int(b.data_ptr())
                                if ptr not in seen_ptrs:
                                    seen_ptrs.add(ptr)
                                    mod_bytes += int(b.nbytes)
                        has_children = any(True for _ in m.children())
                        with torch.inference_mode(False), torch.no_grad():
                            _ensure_non_inference_module(m)
                            if not has_children:
                                m.to(device_to)
                            else:
                                for pname, p in list(m._parameters.items()):
                                    if p is not None and p.device != device_to:
                                        p.data = _as_non_inference(p.data, device=device_to)
                                for bname, b in list(m._buffers.items()):
                                    if b is not None and b.device != device_to:
                                        m._buffers[bname] = _as_non_inference(b, device=device_to)
                        if hasattr(m, "comfy_patched_weights"):
                            m.comfy_patched_weights = False
                        extra_freed += mod_bytes
                    if extra_freed > 0:
                        cur = int(getattr(self.model, "model_loaded_weight_memory", 0) or 0)
                        self.model.model_loaded_weight_memory = max(0, cur - extra_freed)
                return freed_native + freed_torch + extra_freed

            def detach(self, unpatch_all=True):
                if unpatch_all:
                    eng = self._engine()
                    retired = False
                    if eng is not None and qfe is not None and qfe.in_unload_all_models():
                        retire_fn = getattr(eng, "retire_for_full_unload", None)
                        if callable(retire_fn):
                            try:
                                retired = bool(retire_fn())
                            except Exception as exc:  # noqa: BLE001
                                _log.warning(
                                    "[qf_native] VAE full-unload retire during detach fell back to unload_vram: %s",
                                    exc,
                                )
                                retired = False
                    if not retired and eng is not None and callable(getattr(eng, "unload_vram", None)):
                        try:
                            u64_max = qfe.QF_UINT64_MAX if qfe is not None else (1 << 64) - 1
                            eng.unload_vram(u64_max)
                        except Exception as exc:  # noqa: BLE001 - OOM / POST /free must not raise
                            _log.warning("[qf_native] VAE full VRAM unload during detach returned error: %s", exc)
                if sys is None or sys.is_finalizing():
                    return self.model
                res = super().detach(unpatch_all=unpatch_all)
                if unpatch_all:
                    fb = getattr(self.model, "_python_fallback", None)
                    if self._engine() is None and fb is not None:
                        offload_dev = getattr(self, "offload_device", None)
                        if offload_dev is not None and any(
                            t.device != offload_dev
                            for t in (*fb.parameters(), *fb.buffers())
                            if t is not None
                        ):
                            with torch.inference_mode(False), torch.no_grad():
                                _ensure_non_inference_module(fb)
                                fb.to(offload_dev)
                            for mod in fb.modules():
                                if hasattr(mod, "comfy_patched_weights"):
                                    del mod.comfy_patched_weights
                        if int(getattr(self.model, "model_loaded_weight_memory", 0) or 0) != 0:
                            self.model.model_loaded_weight_memory = 0
                return res

        @_console_safe_methods
        class _QuantFuncH3ComfyVAE(csd.VAE):
            """ComfyUI comfy.sd.VAE wrapper around lightweight, standard, or native H3 VAE modules."""

            _qf_supports_rank_local = True

            def __init__(self, first_stage_model, *, device, vae_dtype):
                self.first_stage_model = first_stage_model.eval()
                defaults = _minimax_h3_defaults()
                vae_ratio = int(first_stage_model.vae_ratio)
                vae_ratio_t = int(first_stage_model.vae_ratio_t)
                time_block = int(getattr(first_stage_model, "time_block", defaults["time_block"]))
                clip_length = int(getattr(first_stage_model, "clip_length", defaults["clip_length"]))
                token_overlap = int(getattr(first_stage_model, "token_overlap", defaults["time_shift"]))

                self.latent_channels = int(first_stage_model.latent_channels)
                self.latent_dim = int(defaults["latent_dim"])
                self.output_channels = int(first_stage_model.out_channels)
                self.pad_channel_value = None
                self.extra_1d_channel = None
                self.disable_offload = False
                self.not_video = (vae_ratio_t == 1)
                self.crop_input = True
                self.handles_tiling = True
                self.format_encoded = None
                self.size = None
                self.audio_sample_rate = 44100
                self.working_dtypes = [torch.float16, torch.bfloat16, torch.float32]
                self.process_input = lambda image: image * 2.0 - 1.0
                self.process_output = lambda image: image

                self.upscale_ratio = (
                    lambda a: max(1, vae_ratio_t * a - (vae_ratio_t - 1) * ((a + time_block - 1) // time_block)),
                    vae_ratio,
                    vae_ratio,
                )
                self.upscale_index_formula = (vae_ratio_t, vae_ratio, vae_ratio)
                self.downscale_ratio = (
                    lambda a: max(
                        1,
                        (a - (vae_ratio_t + 1))
                        // (time_block * vae_ratio_t - (vae_ratio_t - 1))
                        * time_block
                        + 2,
                    )
                    if a > 1
                    else 1,
                    vae_ratio,
                    vae_ratio,
                )
                self.downscale_index_formula = (vae_ratio_t, vae_ratio, vae_ratio)

                chunk_frames = (time_block + token_overlap) * vae_ratio_t

                def _estimate_encode_memory(frames, height, width, dt):
                    return _h3_vae_estimate_encode_base(frames, height, width, mm.dtype_size(dt), clip_length)

                def _estimate_decode_memory(frames, height, width, dt):
                    return _h3_vae_estimate_decode_base(frames, height, width, mm.dtype_size(dt), chunk_frames)

                def _shape_thw(shape):
                    if len(shape) == 4:
                        return 1, shape[2], shape[3]
                    return shape[2], shape[3], shape[4]

                def _vae_weights_and_budget():
                    patcher = getattr(self, "patcher", None)
                    weights = 0
                    if patcher is not None:
                        try:
                            weights = int(patcher.model_size() or 0)
                        except Exception:  # noqa: BLE001
                            weights = int(getattr(self, "size", 0) or 0)
                    else:
                        weights = int(getattr(self, "size", 0) or 0)
                    fsm = getattr(self, "first_stage_model", None)
                    eng = getattr(fsm, "_qf", None) if fsm is not None else None
                    budget = int(getattr(eng, "vram_budget_bytes", 0) or 0) if eng is not None else 0
                    return weights, budget

                def _memory_used_decode(shape=None, dt=None):
                    eff_dt = vae_dtype if dt is None else dt
                    base_est = (
                        _estimate_decode_memory(
                            self.upscale_ratio[0](_shape_thw(shape)[0]),
                            _shape_thw(shape)[1] * self.upscale_ratio[1],
                            _shape_thw(shape)[2] * self.upscale_ratio[2],
                            eff_dt,
                        )
                        if shape is not None
                        else 0
                    )
                    fsm = getattr(self, "first_stage_model", None)
                    floor = (
                        int(fsm.memory_required(shape) or 0)
                        if (getattr(fsm, "_qf_is_native_vae", False) and hasattr(fsm, "memory_required"))
                        else 0
                    )
                    weights, budget = _vae_weights_and_budget()
                    return _h3_vae_stage_vram_bytes(
                        weights, base_est, floor, getattr(self, "device", device), vram_budget_bytes=budget
                    )

                def _memory_used_encode(shape=None, dt=None):
                    eff_dt = vae_dtype if dt is None else dt
                    base_est = _estimate_encode_memory(*_shape_thw(shape), eff_dt) if shape is not None else 0
                    fsm = getattr(self, "first_stage_model", None)
                    floor = (
                        int(fsm.memory_required(shape) or 0)
                        if (getattr(fsm, "_qf_is_native_vae", False) and hasattr(fsm, "memory_required"))
                        else 0
                    )
                    weights, budget = _vae_weights_and_budget()
                    return _h3_vae_stage_vram_bytes(
                        weights, base_est, floor, getattr(self, "device", device), vram_budget_bytes=budget
                    )

                self.memory_used_encode = _memory_used_encode
                self.memory_used_decode = _memory_used_decode

                self.device = device
                self.vae_dtype = vae_dtype
                self.output_device = mm.intermediate_device()
                offload_device = mm.vae_offload_device()
                mm.archive_model_dtypes(self.first_stage_model)
                is_native = getattr(self.first_stage_model, "_qf_is_native_vae", False)
                patcher_cls = _QuantFuncNativeVaePatcher if is_native else mp.CoreModelPatcher
                self.patcher = patcher_cls(
                    self.first_stage_model,
                    load_device=self.device,
                    offload_device=offload_device,
                )
                if not is_native:
                    _attach_patcher_clone_tracker(self.patcher, self.first_stage_model)
                self.model_size()

            def model_size(self):
                self.size = int(self.patcher.model_size())
                return self.size

            def _decode_tiled_owned(self, samples, **kwargs):
                out = self.first_stage_model.decode_tiled(
                    samples.to(device=self.device, dtype=self.vae_dtype), **kwargs
                )
                target_dt = self.vae_output_dtype()
                if out.device != self.output_device or out.dtype != target_dt:
                    out = out.to(device=self.output_device, dtype=target_dt)
                return self.process_output(out)

            def decode_rank_local(self, samples_in, *, parallel_rank_pin=0, device_id=None, vae_options=None):
                self.throw_exception_if_invalid()
                if self.latent_dim == 2 and samples_in.ndim == 5:
                    samples_in = samples_in[:, :, 0]
                pin = int(parallel_rank_pin)
                fsm = self.first_stage_model
                if not getattr(fsm, "_qf_is_native_vae", False):
                    lock = getattr(fsm, "_backend_lock", None)
                    if lock is not None:
                        with lock:
                            return super().decode(samples_in, vae_options=vae_options or {})
                    return super().decode(samples_in, vae_options=vae_options or {})
                eff_dev_id = fsm._pin_device_id(pin) if device_id is None else int(device_id)
                rank_dev = torch.device("cuda", eff_dev_id) if self.device.type == "cuda" else self.device
                z_in = samples_in.to(dtype=self.vae_dtype) if samples_in.dtype != self.vae_dtype else samples_in
                if fsm._ensure_native_handle_or_fallback(rank_dev):
                    fsm._reclaim_vram_for_op(
                        z_in.shape, tensor_device=rank_dev, is_encode=False, dtype=z_in.dtype, parallel_rank_pin=pin
                    )
                    out = fsm.decode(z_in, parallel_rank_pin=pin)
                else:
                    with fsm._backend_lock:
                        out = fsm.decode(z_in)
                out = out.to(device=self.output_device, dtype=self.vae_output_dtype())
                out = self.process_output(out)
                return out.movedim(1, -1)

            def decode(self, samples_in, vae_options=None, *, parallel_rank_pin=None):
                if parallel_rank_pin is None:
                    return super().decode(samples_in, vae_options=vae_options or {})
                return self.decode_rank_local(
                    samples_in, parallel_rank_pin=parallel_rank_pin, vae_options=vae_options
                )

            def encode_rank_local(self, pixel_samples, *, parallel_rank_pin=0, device_id=None):
                self.throw_exception_if_invalid()
                pin = int(parallel_rank_pin)
                fsm = self.first_stage_model
                if not getattr(fsm, "_qf_is_native_vae", False):
                    lock = getattr(fsm, "_backend_lock", None)
                    if lock is not None:
                        with lock:
                            return super().encode(pixel_samples)
                    return super().encode(pixel_samples)
                cropped = self.vae_encode_crop_pixels(pixel_samples).movedim(-1, 1)
                if self.latent_dim == 3 and cropped.ndim < 5:
                    if not self.not_video:
                        cropped = cropped.movedim(1, 0).unsqueeze(0)
                    else:
                        cropped = cropped.unsqueeze(2)
                pixels_in = self.process_input(cropped).to(dtype=self.vae_dtype)
                eff_dev_id = fsm._pin_device_id(pin) if device_id is None else int(device_id)
                rank_dev = torch.device("cuda", eff_dev_id) if self.device.type == "cuda" else self.device
                out = fsm.encode(pixels_in, device=rank_dev, parallel_rank_pin=pin)
                out = out.to(device=self.output_device, dtype=self.vae_output_dtype())
                if self.format_encoded is not None:
                    out = self.format_encoded(out)
                return out

            def encode(self, pixel_samples, *, parallel_rank_pin=None):
                if parallel_rank_pin is None:
                    return super().encode(pixel_samples)
                return self.encode_rank_local(pixel_samples, parallel_rank_pin=parallel_rank_pin)

        _COMFY_CLASSES_CACHE = (_QuantFunc36LVideoVAE, _QuantFuncH3ComfyVAE)
        return _COMFY_CLASSES_CACHE


def _h3_vae_stage_vram_bytes(
    vae_weights_bytes,
    base_work_bytes,
    floor_bytes,
    device,
    *,
    vram_budget_bytes=0,
):
    """Compute H3 VAE cross-stage VRAM demand: weights + untiled working set + reserve, capped at 85%."""
    weights = max(0, int(vae_weights_bytes or 0))
    work = max(int(base_work_bytes or 0) * _H3_VAE_UNTILED_WORK_MULT, int(floor_bytes or 0))
    total_vram = qfe.cuda_total_vram_bytes(device) if qfe is not None else 0
    if qfe is not None and callable(getattr(qfe, "stage_vram_safety_margin_bytes", None)):
        headroom = int(
            qfe.stage_vram_safety_margin_bytes(
                device, total_vram_bytes=total_vram, vram_budget_bytes=vram_budget_bytes
            )
        )
    else:
        headroom = _VRAM_HEADROOM_MIN_BYTES
    raw_total = weights + work + headroom
    if qfe is not None and callable(getattr(qfe, "compute_stage_vram_target_bytes", None)):
        return int(qfe.compute_stage_vram_target_bytes(raw_total, total_vram, is_vae=True))
    return raw_total


def _h3_vae_estimate_decode_base(frames, height, width, dt_size, chunk_frames):
    fixed = 110_000_000 if frames <= 22 else 270_000_000
    f_eff = min(frames, chunk_frames + 2)
    return int((9.5 * f_eff * height * width + fixed) * dt_size * 1.03)


def _h3_vae_estimate_encode_base(frames, height, width, dt_size, clip_length):
    fixed = 110_000_000 if frames == 1 else 1_300_000_000
    epp = 7 if frames == 1 else 9.5
    f_eff = min(frames, clip_length)
    return int((epp * f_eff * height * width + fixed) * dt_size * 1.03)


def _resolve_vae_backend(backend=None):
    if backend is not None:
        if not isinstance(backend, str) or backend not in _VALID_VAE_BACKENDS:
            raise ValueError(
                f"QuantFuncH3VAE: backend must be one of {list(_VALID_VAE_BACKENDS)}, got {backend!r}"
            )
        if backend != "auto":
            return backend
    raw = os.environ.get(_ENV_VAE_BACKEND, "auto")
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    if not mode:
        return "auto"
    if mode not in _VALID_VAE_BACKENDS:
        raise ValueError(
            f"QuantFuncH3VAE: {_ENV_VAE_BACKEND} must be one of {list(_VALID_VAE_BACKENDS)}, got {raw!r}"
        )
    return mode


def _resolve_vae_producer_stream(z_in):
    if getattr(z_in.device, "type", None) != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        cs = torch.cuda.current_stream(z_in.device)
        raw = int(getattr(cs, "cuda_stream", 0) or 0)
        return raw if raw != 0 else 1
    except Exception:  # noqa: BLE001
        return 0


def _torch_to_qf_vae_dtype(dt):
    return {
        torch.float32: qfe.QF_DTYPE_FP32,
        torch.float16: qfe.QF_DTYPE_FP16,
        torch.bfloat16: qfe.QF_DTYPE_BF16,
    }.get(dt)


def _vae_stat_for_cache(path):
    path_s = os.fspath(path)
    if os.path.islink(path_s) and not os.path.exists(path_s):
        raise ValueError(f"QuantFuncH3VAE: checkpoint path is a broken symlink: {path_s!r}")
    try:
        st = os.stat(path_s)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"QuantFuncH3VAE: checkpoint path is not a regular file: {path_s!r}")
    return st


def _vae_lib_cache_token(lib):
    handle = getattr(lib, "_handle", None)
    return ("dso", int(handle)) if handle is not None else ("lib_id", id(lib))


def _sanitize_vae_cfg_for_key(create_cfg):
    """Redact api_key to a SHA-256 prefix before storing config in cache/lock/recipe keys."""
    if not isinstance(create_cfg, dict) or not create_cfg.get("api_key"):
        return create_cfg
    redacted = dict(create_cfg)
    raw_key = str(redacted.pop("api_key"))
    redacted["api_key_sha256"] = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    return redacted


def _vae_cache_key(lib, weights_path, device_id, create_cfg):
    st = _vae_stat_for_cache(weights_path)
    if st is None:
        return None
    realpath = os.path.realpath(os.fspath(weights_path))
    cfg_key = json.dumps(
        _sanitize_vae_cfg_for_key(create_cfg), sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    return (
        _vae_lib_cache_token(lib),
        realpath,
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(device_id),
        cfg_key,
    )


def _vae_estimate_cache_key(lib, weights_path, device_id, create_cfg):
    ckey = _vae_cache_key(lib, weights_path, device_id, create_cfg)
    if ckey is None:
        return None
    return ckey + (os.environ.get("QF_BACKEND", ""),)


def _vae_create_lock_for(ckey):
    with _VAE_CACHE_LOCK:
        lock = _VAE_CREATE_LOCKS.get(ckey)
        if lock is None:
            lock = threading.Lock()
            _VAE_CREATE_LOCKS[ckey] = lock
        return lock


def _estimate_vae_vram_cached(lib, weights_path, device_id, create_cfg, *, is_audio=False):
    if qfe is None:
        return None
    if is_audio:
        if not qfe.has_native_audio_api(lib):
            return qfe.ColdNeed(None, None)
    elif not qfe.has_native_vae_api(lib):
        return qfe.ColdNeed(None, None)
    key = _vae_estimate_cache_key(lib, weights_path, device_id, create_cfg)
    if key is not None and _VAE_ESTIMATE_CACHE is not None:
        hit = _VAE_ESTIMATE_CACHE.get(key, lib=lib)
        if hit is not None:
            return hit
    try:
        if is_audio:
            params = qfe.make_audio_vae_create_params(
                weights_path=weights_path, device_id=device_id, config_json=create_cfg
            )
            cold = qfe.estimate_audio_vae_vram(lib, params)
        else:
            params = qfe.make_vae_create_params(
                weights_path=weights_path, device_id=device_id, config_json=create_cfg
            )
            cold = qfe.estimate_vae_vram(lib, params)
    except Exception as exc:  # noqa: BLE001
        cold = qfe.ColdNeed(None, str(exc))
    if key is not None and _VAE_ESTIMATE_CACHE is not None and cold is not None and cold.bytes is not None:
        _VAE_ESTIMATE_CACHE.put(key, cold, lib=lib)
    return cold


def _register_vae_consumer_locked(ckey, consumer):
    if consumer is None:
        return
    refs = [r for r in _VAE_CONSUMERS.get(ckey, ()) if r() is not None]
    if not any(r() is consumer for r in refs):
        refs.append(weakref.ref(consumer))
    _VAE_CONSUMERS[ckey] = refs


def _peek_vae_handle(lib, weights_path, device_id, create_cfg):
    ckey = _vae_cache_key(lib, weights_path, device_id, create_cfg)
    if ckey is None:
        return None
    with _VAE_CACHE_LOCK:
        eng = _VAE_CACHE.get(ckey)
        if eng is not None and eng.vae is not None and eng.lib is lib:
            return eng, ckey
    return None


def _retire_vae_handle(ckey, requester=None, *, keep_requester_if_foreign=False, expected_real=None):
    """Unsubscribe requester (unless keep_requester_if_foreign and a foreign consumer lives); destroy outside lock if last."""
    eng = None
    with _VAE_CACHE_LOCK:
        if expected_real is not None and _VAE_CACHE.get(ckey) is not expected_real:
            return False
        if ckey in _VAE_CONSUMERS:
            all_live = []
            refs = []
            for r in _VAE_CONSUMERS.get(ckey, ()):
                obj = r()
                if obj is not None:
                    all_live.append(r)
                    if (requester is None or obj is not requester):
                        refs.append(r)
            if refs and keep_requester_if_foreign:
                _VAE_CONSUMERS[ckey] = all_live
                return False
            if refs:
                _VAE_CONSUMERS[ckey] = refs
                return False
            _VAE_CONSUMERS.pop(ckey, None)
        eng = _VAE_CACHE.pop(ckey, None)
    if eng is not None:
        try:
            eng.destroy()
        except Exception:  # noqa: BLE001
            pass
        return True
    return False


def _dead_vae_handles_bytes():
    """Return (count, held_bytes) for cached native VAE handles with zero live consumers."""
    with _VAE_CACHE_LOCK:
        count = 0
        total = 0
        for k, h in list(_VAE_CACHE.items()):
            refs = [r for r in _VAE_CONSUMERS.get(k, ()) if r() is not None]
            if refs:
                _VAE_CONSUMERS[k] = refs
                continue
            count += 1
            cold = getattr(h, "cold_estimate", None)
            cold_b = int(getattr(cold, "bytes", 0) or 0) if cold is not None else 0
            total += max(
                int(getattr(h, "host_weight_bytes", 0) or 0),
                int(getattr(h, "capacity_bytes", 0) or 0),
                cold_b,
            )
        return count, total


def _sweep_dead_vae_handles(keep_key=None):
    with _VAE_CACHE_LOCK:
        dead_keys = []
        for k in list(_VAE_CACHE.keys()):
            if k == keep_key:
                continue
            refs = [r for r in _VAE_CONSUMERS.get(k, ()) if r() is not None]
            if refs:
                _VAE_CONSUMERS[k] = refs
            else:
                dead_keys.append(k)
    for k in dead_keys:
        _retire_vae_handle(k, requester=None)


def _get_or_create_vae_handle(
    lib, weights_path, device_id, create_cfg, consumer, *, cold_estimate=None, is_audio=False
):
    handle_cls = qfe.QFAudioVaeEngineHandle if is_audio else qfe.QFVaeEngineHandle
    ckey = _vae_cache_key(lib, weights_path, device_id, create_cfg)
    if ckey is None:
        start_epoch = _VAE_CACHE_STATE.shutdown_epoch
        if sys.is_finalizing():
            raise RuntimeError("QuantFunc VAE create aborted by shutdown")
        real = handle_cls.create(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=create_cfg,
            cold_estimate=cold_estimate,
        )
        if _VAE_CACHE_STATE.shutdown_epoch != start_epoch or sys.is_finalizing():
            real.destroy()
            raise RuntimeError("QuantFunc VAE create aborted by shutdown")
        return real, None

    with _VAE_CACHE_LOCK:
        eng = _VAE_CACHE.get(ckey)
        if eng is not None:
            if eng.vae is not None and eng.lib is lib:
                _register_vae_consumer_locked(ckey, consumer)
                return eng, ckey
            if eng.vae is None:
                _VAE_CACHE.pop(ckey, None)
                _VAE_CONSUMERS.pop(ckey, None)

    with _vae_create_lock_for(ckey):
        with _VAE_CACHE_LOCK:
            eng = _VAE_CACHE.get(ckey)
            if eng is not None and eng.vae is not None and eng.lib is lib:
                _register_vae_consumer_locked(ckey, consumer)
                return eng, ckey

        _sweep_dead_vae_handles(keep_key=ckey)
        if cold_estimate is None:
            cold_estimate = _estimate_vae_vram_cached(
                lib, weights_path, device_id, create_cfg, is_audio=is_audio
            )

        start_epoch = _VAE_CACHE_STATE.shutdown_epoch
        if sys.is_finalizing():
            raise RuntimeError("QuantFunc VAE create aborted by shutdown")

        real = handle_cls.create(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=create_cfg,
            cold_estimate=cold_estimate,
        )

        cold_bytes = int(getattr(cold_estimate, "bytes", 0) or 0) if cold_estimate is not None else 0
        min_off = int(getattr(cold_estimate, "min_offload_bytes", 0) or 0) if cold_estimate is not None else 0
        rec_mode = getattr(cold_estimate, "recommended_offload_mode", None) if cold_estimate is not None else None
        actual_res = 0
        try:
            actual_res = int(real.resident_vram_bytes() or 0)
        except Exception:  # noqa: BLE001
            actual_res = 0
        if cold_bytes > 0:
            if rec_mode == 1 and (actual_res > 0 or min_off > 0):
                real.capacity_bytes = min(cold_bytes, max(actual_res, min_off))
            else:
                real.capacity_bytes = max(actual_res, cold_bytes)
        elif actual_res > 0:
            real.capacity_bytes = max(int(getattr(real, "capacity_bytes", 0) or 0), actual_res)

        evict_engs = []
        stored_ckey = ckey
        with _VAE_CACHE_LOCK:
            if _VAE_CACHE_STATE.shutdown_epoch != start_epoch or sys.is_finalizing():
                aborted = True
            else:
                aborted = False
                existing = _VAE_CACHE.get(ckey)
                if existing is not None and existing.vae is not None and existing.lib is not lib:
                    # Different live lib colliding on ckey: do not clobber existing live consumers.
                    stored_ckey = None
                else:
                    if existing is not None and existing.vae is None:
                        _VAE_CACHE.pop(ckey, None)
                        _VAE_CONSUMERS.pop(ckey, None)
                    if ckey not in _VAE_CACHE and len(_VAE_CACHE) >= _VAE_CACHE_MAX_ENTRIES:
                        for old_k in list(_VAE_CACHE.keys()):
                            if len(_VAE_CACHE) < _VAE_CACHE_MAX_ENTRIES:
                                break
                            refs = [r for r in _VAE_CONSUMERS.get(old_k, ()) if r() is not None]
                            if refs:
                                _VAE_CONSUMERS[old_k] = refs
                                continue
                            _VAE_CONSUMERS.pop(old_k, None)
                            old_eng = _VAE_CACHE.pop(old_k, None)
                            if old_eng is not None:
                                evict_engs.append(old_eng)
                    if ckey in _VAE_CACHE or len(_VAE_CACHE) < _VAE_CACHE_MAX_ENTRIES:
                        _VAE_CACHE[ckey] = real
                        _register_vae_consumer_locked(ckey, consumer)
                    else:
                        stored_ckey = None
        if aborted:
            try:
                real.destroy()
            finally:
                raise RuntimeError("QuantFunc VAE create aborted by shutdown")
        for old_eng in evict_engs:
            try:
                old_eng.destroy()
            except Exception:  # noqa: BLE001
                pass
        return real, stored_ckey


def _drain_vae_cache_for_shutdown():
    """Drain cached native VAE handles at exit without acquiring per-key create locks."""
    with _VAE_CACHE_LOCK:
        _VAE_CACHE_STATE.shutdown_epoch = next(_VAE_SHUTDOWN_EPOCH_GEN)
        entries = list(_VAE_CACHE.values())
        _VAE_CACHE.clear()
        _VAE_CONSUMERS.clear()
    for eng in entries:
        try:
            fn = getattr(eng, "_destroy_for_shutdown", None)
            if callable(fn):
                fn()
            else:
                eng.destroy()
        except Exception:  # noqa: BLE001
            pass


class QFLazyVaeEngine:
    """Deferred QFVaeEngineHandle proxy: cold queries stay zero-create; materializes on first decode."""

    def __init__(
        self,
        *,
        lib,
        weights_path,
        device_id,
        create_cfg,
        vram_budget_bytes=0,
        recipe_key=None,
        cold_fallback_bytes=0,
        is_audio=False,
    ):
        self._lib = lib
        self._weights_path = os.fspath(weights_path)
        self._device_id = int(device_id)
        cfg_copy = dict(create_cfg)
        self._secret_api_key = cfg_copy.pop("api_key", None)
        self._create_cfg = cfg_copy
        self.vram_budget_bytes = int(vram_budget_bytes or 0)
        self._recipe_key = recipe_key
        self._cold_fallback_bytes = int(cold_fallback_bytes or 0)
        self._is_audio = bool(is_audio)
        self._lock = threading.RLock()
        self._real = None
        self._ckey = None
        self._destroyed = False
        self.capacity_bytes = 0

    def _drop_dead_real(self):
        if self._real is not None and getattr(self._real, "vae", None) is None:
            self._destroyed = True
            self._real = None
            self._ckey = None
            self.capacity_bytes = 0

    @property
    def materialized(self):
        return self._real is not None and getattr(self._real, "vae", None) is not None

    @property
    def device_id(self):
        return self._device_id if self._real is None else int(getattr(self._real, "device_id", self._device_id))

    @property
    def lib(self):
        return self._lib if self._real is None else self._real.lib

    @property
    def vae(self):
        return None if self._real is None else self._real.vae

    def _engine_identity(self):
        with self._lock:
            if self._real is not None:
                if getattr(self._real, "vae", None) is None:
                    self._drop_dead_real()
                    return None
                if self._recipe_key is not None:
                    return ("recipe", self._recipe_key)
                vae_ptr = self._real.vae
                val = getattr(vae_ptr, "value", vae_ptr)
                if val is None:
                    return None
                lib = self._real.lib
                lib_id = qfe.library_identity(lib) if qfe is not None and lib is not None else ("id", id(lib))
                return ("vae", lib_id, int(val))
            if self._destroyed:
                return None
            if self._recipe_key is not None:
                return ("recipe", self._recipe_key)
            return None

    def _effective_create_cfg(self):
        cfg = dict(self._create_cfg)
        if self._secret_api_key:
            cfg["api_key"] = self._secret_api_key
        return cfg

    def cold_vram_need_bytes(self):
        if self._real is not None:
            return self._real.cold_vram_need_bytes()
        return _estimate_vae_vram_cached(
            self._lib, self._weights_path, self._device_id, self._effective_create_cfg(), is_audio=self._is_audio
        )

    def resident_vram_bytes(self):
        with self._lock:
            self._drop_dead_real()
            if self._destroyed or self._real is None:
                return 0
            real = self._real
        return int(real.resident_vram_bytes())

    def unload_vram(self, bytes_requested=_UNSET):
        u64_max = qfe.QF_UINT64_MAX if qfe is not None else (1 << 64) - 1
        if bytes_requested is _UNSET:
            bytes_requested = u64_max
        qfe._validate_uint64_bytes(bytes_requested)
        with self._lock:
            self._drop_dead_real()
            if self._destroyed or self._real is None:
                return 0
            real = self._real
        return int(real.unload_vram(bytes_requested))

    def ensure(self):
        with self._lock:
            self._drop_dead_real()
            if self._destroyed:
                raise RuntimeError("QuantFuncH3VAE: native VAE handle has been destroyed")
            if self._real is not None:
                return self._real
            eff_cfg = self._effective_create_cfg()
            cold = _estimate_vae_vram_cached(
                self._lib, self._weights_path, self._device_id, eff_cfg, is_audio=self._is_audio
            )
            real, ckey = _get_or_create_vae_handle(
                self._lib,
                self._weights_path,
                self._device_id,
                eff_cfg,
                self,
                cold_estimate=cold,
                is_audio=self._is_audio,
            )
            self._real = real
            self._ckey = ckey
            self.capacity_bytes = int(getattr(real, "capacity_bytes", 0) or 0)
            return self._real

    def query_output_shape(self, params):
        return self.ensure().query_output_shape(params)

    def decode(self, params):
        return self.ensure().decode(params)

    def decode_batch(self, params):
        return self.ensure().decode_batch(params)

    def has_encoder(self):
        return self.ensure().has_encoder()

    def query_encode_output_shape(self, params):
        return self.ensure().query_encode_output_shape(params)

    def encode(self, params):
        return self.ensure().encode(params)

    def retire_for_full_unload(self):
        """Retire cached native VAE handle directly (zero D2H) during unload_all_models if unshared."""
        with self._lock:
            self._drop_dead_real()
            if self._destroyed or self._real is None or self._ckey is None:
                return False
            real = self._real
            ckey = self._ckey
            cap = self.capacity_bytes
            self._real = None
            self._ckey = None
            self.capacity_bytes = 0
        retired = False
        try:
            retired = bool(
                _retire_vae_handle(ckey, requester=self, keep_requester_if_foreign=True, expected_real=real)
            )
        finally:
            if not retired:
                with self._lock:
                    if self._real is None and not self._destroyed and getattr(real, "vae", None) is not None:
                        self._real = real
                        self._ckey = ckey
                        self.capacity_bytes = cap
            else:
                with self._lock:
                    if self._real is real:
                        self._real = None
                        self._ckey = None
                        self.capacity_bytes = 0
        return retired

    def destroy(self):
        with self._lock:
            if self._destroyed:
                return
            self._destroyed = True
            real = self._real
            ckey = self._ckey
            self._real = None
            self._ckey = None
            self.capacity_bytes = 0
        if ckey is not None:
            _retire_vae_handle(ckey, requester=self)
        elif real is not None:
            try:
                real.destroy()
            except Exception:  # noqa: BLE001
                pass


@_console_safe_methods
class _QuantFuncNativeVaeModel(nn.Module):
    """ComfyUI first_stage_model backed by PC Engine qf_vae_t with dtype-aware output_buffer writes."""

    comfy_has_chunked_io = True
    _qf_is_minimax_h3_video_vae = True
    _qf_is_native_vae = True

    def __init__(
        self,
        spec,
        target_dtype,
        attention_mode,
        handle,
        *,
        cold_fallback_bytes=0,
        target_device=None,
        require_native=False,
        parallel_devices=None,
    ):
        super().__init__()
        defaults = _minimax_h3_defaults()
        self.spec = spec
        self.arch = spec.arch
        self.attention_mode = attention_mode
        self.compute_dtype = target_dtype
        self._qf = handle
        self._qf_cold_fallback_bytes = int(cold_fallback_bytes or 0)
        self._target_device = None if target_device is None else torch.device(target_device)
        self._parallel_devices = tuple(int(d) for d in parallel_devices) if parallel_devices else None
        self._require_native = bool(require_native)
        self._backend_lock = threading.RLock()
        self._python_fallback = None
        self.model_loaded_weight_memory = 0
        self.latent_channels = int(spec.latent_channels)
        self.out_channels = int(spec.out_channels)
        self.vae_ratio = int(spec.vae_ratio)
        self.vae_ratio_t = int(spec.vae_ratio_t)
        if self.vae_ratio_t == 1:
            self.time_block = 1
            self.time_shift = 0
            self.clip_length = 1
            self.token_drop = 0
            self.tokens_chunk_size = 1
            self.token_overlap = 0
        else:
            self.time_block = int(defaults["time_block"])
            self.time_shift = int(defaults["time_shift"])
            self.clip_length = int(defaults["clip_length"])
            self.token_drop = int(defaults["token_drop"])
            self.tokens_chunk_size = self.time_block
            self.token_overlap = self.time_shift
        self.tile_size = int(defaults["tile_size"])
        self.tile_overlap_min = int(defaults["tile_overlap_min"])
        self.noncausal = (spec.arch == "sol")
        self.still_frame = None
        self.has_encoder = bool(spec.has_encoder)
        self.encoder = None
        self.quant_conv = None
        self._encoder_lock = threading.Lock()
        self._qf_patchers = weakref.WeakSet()

        mean_vals, std_vals = _validate_latent_stats(spec.latents_mean, spec.latents_std, self.latent_channels)
        self.register_buffer("latents_mean", torch.tensor(mean_vals, dtype=torch.float32))
        self.register_buffer("latents_std", torch.tensor(std_vals, dtype=torch.float32))
        self.register_buffer(
            "pixel_mean",
            torch.tensor(defaults["pixel_mean"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(defaults["pixel_std"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )

    def _apply(self, fn, recurse=True):
        return _apply_with_fp32_guard(self, super()._apply, fn, recurse, None)

    def decode_output_shape(self, input_shape):
        return _h3_decode_output_shape(
            input_shape,
            latent_channels=self.latent_channels,
            out_channels=self.out_channels,
            time_block=self.time_block,
            vae_ratio_t=self.vae_ratio_t,
            vae_ratio=self.vae_ratio,
        )

    def memory_required(self, input_shape=None, cond_shapes=None, **_kw):
        if self._qf is not None and callable(getattr(self._qf, "cold_vram_need_bytes", None)):
            cold = self._qf.cold_vram_need_bytes()
            if cold is not None and getattr(cold, "bytes", None) is not None:
                return int(getattr(cold, "working_set_floor_bytes", 0) or 0)
            return int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0)
        return int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0)

    def _validate_latent_z(self, z):
        if isinstance(z, torch.Tensor) and z.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported latent device {z.device!r}; expected 'cpu' or 'cuda'"
            )
        _validate_h3_latent_z(z, self.latent_channels, vae_ratio_t=self.vae_ratio_t)

    def _validate_output_buffer(self, out_shape, output_buffer):
        if output_buffer is not None:
            if not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != out_shape:
                raise ValueError(
                    f"QuantFuncH3VAE: output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                    f"!= expected {out_shape!r}"
                )
            if output_buffer.device.type not in ("cpu", "cuda"):
                raise ValueError(
                    f"QuantFuncH3VAE: unsupported output_buffer device {output_buffer.device!r}; "
                    "expected 'cpu' or 'cuda'"
                )

    def _stage_keep_objects(self):
        kept = list(getattr(self, "_qf_patchers", ()))
        kept.append(self)
        if self._qf is not None:
            kept.append(self._qf)
        return tuple(kept)

    def _pin_device_id(self, parallel_rank_pin=None):
        if parallel_rank_pin is not None:
            pin = int(parallel_rank_pin)
            if pin < 0:
                raise ValueError(f"QuantFuncH3VAE: parallel_rank_pin must be >= 0, got {pin}")
            if self._parallel_devices and pin < len(self._parallel_devices):
                return int(self._parallel_devices[pin])
            return pin
        return int(self._qf.device_id) if self._qf is not None else 0

    def _resolve_stage_cuda_device(self, tensor_device=None, *, parallel_rank_pin=None):
        if parallel_rank_pin is not None and torch.cuda.is_available():
            return torch.device("cuda", self._pin_device_id(parallel_rank_pin))
        if self._target_device is not None:
            return self._target_device if self._target_device.type == "cuda" else None
        if tensor_device is not None and getattr(tensor_device, "type", None) == "cuda":
            return tensor_device
        for p in list(getattr(self, "_qf_patchers", ())):
            ld = getattr(p, "load_device", None)
            if getattr(ld, "type", None) == "cuda":
                return ld
        did = getattr(self._qf, "device_id", None) if self._qf is not None else None
        if isinstance(did, int) and not isinstance(did, bool) and did >= 0 and torch.cuda.is_available():
            return torch.device("cuda", did)
        return None

    def _reclaim_vram_for_op(
        self, shape, tensor_device=None, *, is_encode=False, dtype=None, parallel_rank_pin=None
    ):
        if qfe is None or not callable(getattr(qfe, "reclaim_comfy_vram_for_stage", None)):
            return 0
        cuda_dev = self._resolve_stage_cuda_device(tensor_device, parallel_rank_pin=parallel_rank_pin)
        if cuda_dev is None:
            return 0
        eff_dt = self.compute_dtype if dtype is None else dtype
        dt_size = 4 if eff_dt == torch.float32 else 2
        base_est = 0
        if shape is not None and len(shape) in (4, 5):
            if len(shape) == 4:
                t_dim, h_dim, w_dim = 1, int(shape[2]), int(shape[3])
            else:
                t_dim, h_dim, w_dim = int(shape[2]), int(shape[3]), int(shape[4])
            if is_encode:
                base_est = _h3_vae_estimate_encode_base(t_dim, h_dim, w_dim, dt_size, self.clip_length)
            else:
                frames = max(
                    1,
                    self.vae_ratio_t * t_dim
                    - (self.vae_ratio_t - 1) * ((t_dim + self.time_block - 1) // self.time_block),
                )
                chunk_frames = (self.time_block + self.token_overlap) * self.vae_ratio_t
                base_est = _h3_vae_estimate_decode_base(
                    frames, h_dim * self.vae_ratio, w_dim * self.vae_ratio, dt_size, chunk_frames
                )
        weights = 0
        for p in list(getattr(self, "_qf_patchers", ())):
            try:
                weights = max(weights, int(p.model_size() or 0))
            except Exception:  # noqa: BLE001
                pass
        if weights <= 0 and self._qf is not None:
            cap = int(getattr(self._qf, "capacity_bytes", 0) or 0)
            res = 0
            try:
                res = int(self._qf.resident_vram_bytes() or 0)
            except Exception:  # noqa: BLE001
                res = 0
            cold_b = 0
            cold_fn = getattr(self._qf, "cold_vram_need_bytes", None)
            if callable(cold_fn):
                try:
                    cold = cold_fn()
                    cold_b = int(getattr(cold, "bytes", 0) or 0) if cold is not None else 0
                except Exception:  # noqa: BLE001
                    cold_b = 0
            weights = max(cap, res, cold_b, int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0))
        floor = int(self.memory_required(shape) or 0)
        budget = int(getattr(self._qf, "vram_budget_bytes", 0) or 0) if self._qf is not None else 0
        needed = _h3_vae_stage_vram_bytes(weights, base_est, floor, cuda_dev, vram_budget_bytes=budget)
        if needed <= 0:
            return 0
        return qfe.reclaim_comfy_vram_for_stage(needed, cuda_dev, keep_patchers=self._stage_keep_objects())

    def _ensure_native_handle_or_fallback(self, z_device):
        if not self._qf_is_native_vae or self._qf is None:
            return False
        with self._backend_lock:
            if not self._qf_is_native_vae or self._qf is None:
                return False
            try:
                if callable(getattr(self._qf, "ensure", None)):
                    with qfe.active_stage_patchers(*self._stage_keep_objects()):
                        self._qf.ensure()
                return True
            except qfe.QFVaeUnsupportedError as exc:
                if self._require_native:
                    raise RuntimeError(str(exc)) from exc
                _log.info(
                    "[qf_native] Native VAE refused checkpoint/config during decode, falling back to Python: %s",
                    exc,
                )
                eff_dev = _resolve_fallback_device(self._target_device, z_device)
                fb = _build_python_vae_model(
                    self.spec,
                    self.compute_dtype,
                    self.attention_mode,
                    defer_encoder=True,
                )
                try:
                    import comfy.model_management as mm  # noqa: PLC0415

                    mm.archive_model_dtypes(fb)
                except Exception:  # noqa: BLE001
                    pass
                fb = fb.to(eff_dev).eval()
                if eff_dev.type == "cuda":
                    for mod in fb.modules():
                        mod.comfy_patched_weights = True
                    fb_bytes = _module_weight_bytes(fb)
                    cur_loaded = int(getattr(self, "model_loaded_weight_memory", 0) or 0)
                    self.model_loaded_weight_memory = cur_loaded + fb_bytes
                old_qf = self._qf
                self._qf = None
                self._qf_is_native_vae = False
                self._python_fallback = fb
                for patcher in list(getattr(self, "_qf_patchers", ())):
                    patcher.size = 0
                if old_qf is not None:
                    try:
                        old_qf.destroy()
                    except Exception:  # noqa: BLE001
                        pass
                return False

    def _decode_native(
        self,
        z,
        *,
        output_buffer=None,
        tile_h=0,
        tile_w=0,
        tile_overlap=0,
        tile_t=0,
        parallel_rank_pin=None,
    ):
        if not isinstance(z, torch.Tensor):
            raise ValueError("QuantFuncH3VAE: latent z must be a floating-point torch.Tensor")
        if z.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported latent device {z.device!r}; expected 'cpu' or 'cuda'"
            )
        self._validate_latent_z(z)
        out_shape = self.decode_output_shape(z.shape)
        is_4d = z.ndim == 4
        if output_buffer is None:
            output_buffer = torch.empty(out_shape, dtype=torch.float32, device=_intermediate_device())
        elif not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != out_shape:
            raise ValueError(
                f"QuantFuncH3VAE: output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                f"!= expected {out_shape!r}"
            )
        if output_buffer.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported output_buffer device {output_buffer.device!r}; expected 'cpu' or 'cuda'"
            )

        z_5d = z.unsqueeze(2) if is_4d else z
        buf_5d = output_buffer.unsqueeze(2) if is_4d else output_buffer
        out_5d_shape = tuple(buf_5d.shape)

        target_dev_id = self._pin_device_id(parallel_rank_pin)
        in_qf_dt = _torch_to_qf_vae_dtype(z_5d.dtype)
        if in_qf_dt is None:
            z_in = z_5d.to(dtype=self.compute_dtype if self.compute_dtype in (torch.float16, torch.bfloat16) else torch.float32)
            if z_in.dtype != z_5d.dtype and not bool(torch.isfinite(z_in).all().item()):
                raise ValueError("QuantFuncH3VAE: latent z overflows target compute dtype (non-finite after downcast)")
            in_qf_dt = _torch_to_qf_vae_dtype(z_in.dtype)
        else:
            z_in = z_5d
        if z_in.device.type == "cuda" and int(z_in.device.index or 0) != target_dev_id:
            z_in = z_in.to(device=torch.device("cuda", target_dev_id))
        if not z_in.is_contiguous():
            z_in = z_in.contiguous()

        out_qf_dt = _torch_to_qf_vae_dtype(output_buffer.dtype)
        z_ptr = int(z_in.data_ptr())
        z_end = z_ptr + int(z_in.numel()) * int(z_in.element_size())
        b_ptr = int(buf_5d.data_ptr())
        b_end = b_ptr + int(buf_5d.numel()) * int(buf_5d.element_size())
        mem_aliased = z_in.device == buf_5d.device and z_ptr < b_end and b_ptr < z_end
        direct_write = (
            not mem_aliased
            and out_qf_dt is not None
            and output_buffer.is_contiguous()
            and buf_5d.is_contiguous()
            and (
                output_buffer.device.type == "cpu"
                or (
                    output_buffer.device.type == "cuda"
                    and int(output_buffer.device.index or 0) == target_dev_id
                )
            )
        )
        if direct_write:
            write_buf = buf_5d
        else:
            write_buf = torch.empty(out_5d_shape, dtype=torch.float32, device=torch.device("cpu"))
            out_qf_dt = qfe.QF_DTYPE_FP32

        flags = qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM
        if z_in.device.type == "cpu":
            flags |= qfe._QF_VAE_FLAG_LATENT_IS_HOST
        if write_buf.device.type == "cpu":
            flags |= qfe._QF_VAE_FLAG_OUTPUT_IS_HOST
        if int(z_in.shape[2]) == 1 and int(self.vae_ratio_t) != 1:
            flags |= qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE

        opts_bytes = (
            json.dumps(
                {"parallel_rank_pin": int(parallel_rank_pin)},
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if parallel_rank_pin is not None
            else None
        )
        params = qfe._QFVaeDecodeParams(
            struct_size=ctypes.sizeof(qfe._QFVaeDecodeParams),
            latent_in=z_in.data_ptr(),
            pixels_out=write_buf.data_ptr(),
            pixels_out_capacity=int(write_buf.numel()) * int(write_buf.element_size()),
            dims=(ctypes.c_int32 * 5)(*(int(d) for d in z_in.shape)),
            latent_dtype=int(in_qf_dt),
            out_dtype=int(out_qf_dt),
            out_layout=qfe._QF_VAE_LAYOUT_BCTHW,
            color_space=qfe._QF_VAE_COLOR_RGB_01,
            temporal_mode=qfe._QF_VAE_TEMPORAL_AUTO,
            flags=flags,
            t_global_offset=0,
            tile_h=int(tile_h),
            tile_w=int(tile_w),
            tile_overlap=int(tile_overlap),
            tile_t=int(tile_t),
            producer_stream=_resolve_vae_producer_stream(z_in),
            options_json=opts_bytes,
        )
        # Keep z_in and write_buf alive across the synchronous C-API decode call.
        self._reclaim_vram_for_op(
            z.shape,
            tensor_device=z_in.device,
            is_encode=False,
            dtype=z_in.dtype,
            parallel_rank_pin=parallel_rank_pin,
        )
        with qfe.active_stage_patchers(*self._stage_keep_objects()):
            self._qf.decode(params)
        if not direct_write:
            src_out = write_buf.squeeze(2) if is_4d else write_buf
            if src_out.dtype != output_buffer.dtype:
                src_out = src_out.to(dtype=output_buffer.dtype)
            output_buffer.copy_(src_out)
        return output_buffer

    def decode(self, z, output_buffer=None, *, parallel_rank_pin=None):
        self._validate_latent_z(z)
        out_shape = self.decode_output_shape(z.shape)
        self._validate_output_buffer(out_shape, output_buffer)
        self._reclaim_vram_for_op(
            z.shape, tensor_device=z.device, is_encode=False, dtype=z.dtype, parallel_rank_pin=parallel_rank_pin
        )
        if not self._ensure_native_handle_or_fallback(z.device):
            fb = self._python_fallback
            fb_dev = _module_device(fb)
            z_fb = z if z.device == fb_dev else z.to(device=fb_dev)
            return fb.decode(z_fb, output_buffer=output_buffer)
        return self._decode_native(z, output_buffer=output_buffer, parallel_rank_pin=parallel_rank_pin)

    def decode_tiled(
        self,
        z,
        tile_x=None,
        tile_y=None,
        overlap=None,
        tile_t=None,
        overlap_t=None,
        output_buffer=None,
        *,
        parallel_rank_pin=None,
    ):
        self._validate_latent_z(z)
        out_shape = self.decode_output_shape(z.shape)
        self._validate_output_buffer(out_shape, output_buffer)
        self._reclaim_vram_for_op(
            z.shape, tensor_device=z.device, is_encode=False, dtype=z.dtype, parallel_rank_pin=parallel_rank_pin
        )
        if not self._ensure_native_handle_or_fallback(z.device):
            fb = self._python_fallback
            fb_dev = _module_device(fb)
            z_fb = z if z.device == fb_dev else z.to(device=fb_dev)
            res = fb.decode_tiled(
                z_fb,
                tile_x=tile_x,
                tile_y=tile_y,
                overlap=overlap,
                tile_t=tile_t,
                overlap_t=overlap_t,
            )
            if output_buffer is None:
                return res
            output_buffer.copy_(res.to(device=output_buffer.device, dtype=output_buffer.dtype))
            return output_buffer
        if z.ndim == 4:
            _b, _c, h, w = (int(v) for v in z.shape)
            t_lat = 1
        else:
            _b, _c, t_lat, h, w = (int(v) for v in z.shape)
        is_still = t_lat == 1
        if tile_x is not None or tile_y is not None:
            req_h = h if tile_y is None else max(1, int(tile_y))
            req_w = w if tile_x is None else max(1, int(tile_x))
            if req_h >= h and req_w >= w:
                th_lat, tw_lat, ov_lat = 0, 0, 0
            else:
                active_h = min(req_h, h)
                active_w = min(req_w, w)
                th_lat = 0 if req_h >= h else active_h
                tw_lat = 0 if req_w >= w else active_w
                edge_min = min(th_lat if th_lat > 0 else h, tw_lat if tw_lat > 0 else w)
                ov_req = _SPATIAL_OVERLAP_LATENT_DEFAULT if overlap is None else max(0, int(overlap))
                ov_lat = min(ov_req, max(0, edge_min - 1))
        else:
            th_lat, tw_lat, ov_lat = 0, 0, 0
        if not is_still and tile_t is not None:
            t_req = max(1, int(tile_t))
            aligned_t = (t_req // self.time_block) * self.time_block if t_req >= self.time_block else t_req
            tt_lat = max(1, min(t_lat, aligned_t))
        else:
            tt_lat = 0
        return self._decode_native(
            z,
            output_buffer=output_buffer,
            tile_h=th_lat,
            tile_w=tw_lat,
            tile_overlap=ov_lat,
            tile_t=tt_lat,
            parallel_rank_pin=parallel_rank_pin,
        )

    def _resolve_encode_target(self, x, device=None):
        return _resolve_encode_target(self, x, device=device)

    def _ensure_encoder(self, target_device=None):
        if self._require_native:
            raise RuntimeError(
                "QuantFuncH3VAE: native-only 4-bit/sealed VAE cannot construct a Python encoder fallback"
            )
        return _ensure_h3_encoder(self, target_device=target_device)

    def _encode_native(self, x, *, tile_h=0, tile_w=0, tile_overlap=0, parallel_rank_pin=None):
        if not isinstance(x, torch.Tensor):
            raise ValueError("QuantFuncH3VAE: pixels x must be a floating-point torch.Tensor")
        if x.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported pixels device {x.device!r}; expected 'cpu' or 'cuda'"
            )
        _validate_finite_tensor(x, "pixels x")
        x_5d = x.unsqueeze(2) if x.ndim == 4 else x
        if x_5d.ndim != 5:
            raise ValueError(f"QuantFuncH3VAE: expected 4D/5D pixels tensor, got {x.ndim}D")
        b, c_in, f_in, h_px, w_px = (int(v) for v in x_5d.shape)
        if int(self.vae_ratio_t) == 1 and f_in != 1:
            raise ValueError(f"QuantFuncH3VAE: image VAE encode expects T == 1, got {f_in}")
        r_s = int(self.vae_ratio)
        if b <= 0 or f_in <= 0 or h_px <= 0 or w_px <= 0 or (h_px % r_s) != 0 or (w_px % r_s) != 0:
            raise ValueError(
                f"QuantFuncH3VAE: encode spatial dims ({h_px}, {w_px}) must be positive multiples of {r_s}"
            )
        if c_in != 3:
            raise ValueError(f"QuantFuncH3VAE: expected 3 pixel channels for encode, got {c_in}")

        th = int(tile_h)
        tw = int(tile_w)
        ov = int(tile_overlap)
        for name, val in (("tile_h", th), ("tile_w", tw), ("tile_overlap", ov)):
            if val < 0 or (val > 0 and (val % r_s) != 0):
                raise ValueError(f"QuantFuncH3VAE: {name}={val} must be 0 or a multiple of {r_s}")
        act_th = min(h_px, th) if th > 0 else min(h_px, int(self.tile_size))
        act_tw = min(w_px, tw) if tw > 0 else min(w_px, int(self.tile_size))
        edge_min = min(act_th, act_tw)
        if ov > 0 and ov >= edge_min:
            ov = max(0, ((edge_min - r_s) // r_s) * r_s)

        target_dev_id = self._pin_device_id(parallel_rank_pin)
        in_qf_dt = _torch_to_qf_vae_dtype(x_5d.dtype)
        if in_qf_dt is None:
            x_in = x_5d.to(dtype=torch.float32)
            if not bool(torch.isfinite(x_in).all().item()):
                raise ValueError("QuantFuncH3VAE: pixels x overflows float32 (non-finite after downcast)")
            in_qf_dt = qfe.QF_DTYPE_FP32
        else:
            x_in = x_5d
        if x_in.device.type == "cuda" and int(x_in.device.index or 0) != target_dev_id:
            x_in = x_in.to(device=torch.device("cuda", target_dev_id))
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()

        out_dev = _intermediate_device()
        out_dt = torch.float32
        out_qf_dt = qfe.QF_DTYPE_FP32

        flags = qfe._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
        if x_in.device.type == "cpu":
            flags |= qfe._QF_VAE_ENC_FLAG_PIXELS_IS_HOST
        if out_dev.type == "cpu":
            flags |= qfe._QF_VAE_ENC_FLAG_OUTPUT_IS_HOST

        opts_bytes = (
            json.dumps(
                {"parallel_rank_pin": int(parallel_rank_pin)},
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if parallel_rank_pin is not None
            else None
        )
        params = qfe._QFVaeEncodeParams(
            struct_size=ctypes.sizeof(qfe._QFVaeEncodeParams),
            pixels_in=x_in.data_ptr(),
            latent_out=None,
            latent_out_capacity=0,
            dims=(ctypes.c_int32 * 5)(*(int(d) for d in x_in.shape)),
            pixels_dtype=int(in_qf_dt),
            out_dtype=int(out_qf_dt),
            in_layout=qfe._QF_VAE_LAYOUT_BCTHW,
            color_space=qfe._QF_VAE_COLOR_RGB_NEG1_1,
            flags=int(flags),
            tile_h=th,
            tile_w=tw,
            tile_overlap=ov,
            producer_stream=_resolve_vae_producer_stream(x_in),
            options_json=opts_bytes,
        )
        queried_dims, queried_bytes = self._qf.query_encode_output_shape(params)
        if len(queried_dims) != 5 or any(d <= 0 for d in queried_dims):
            raise RuntimeError(
                f"QuantFuncH3VAE: qf_vae_query_encode_output_shape returned invalid dims {queried_dims!r}"
            )
        out_buf = torch.empty(queried_dims, dtype=out_dt, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"QuantFuncH3VAE: allocated encode buffer ({buf_bytes} B) < required ({queried_bytes} B)"
            )
        params.latent_out = out_buf.data_ptr()
        params.latent_out_capacity = buf_bytes
        # Keep x_in and out_buf alive across the synchronous C-API encode call.
        self._reclaim_vram_for_op(
            x.shape,
            tensor_device=x_in.device,
            is_encode=True,
            dtype=x_in.dtype,
            parallel_rank_pin=parallel_rank_pin,
        )
        with qfe.active_stage_patchers(*self._stage_keep_objects()):
            self._qf.encode(params)
        return out_buf

    def _try_native_encode(self, x, *, device=None, tile_x=None, tile_y=None, overlap=None, parallel_rank_pin=None):
        _require_5d_encoder_weights(self.spec)
        if not self.has_encoder:
            raise RuntimeError(
                "QuantFuncH3VAE: loaded VAE checkpoint is decoder-only and does not include an encoder"
            )
        if device is not None and torch.device(device).type == "cpu":
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: native-only 4-bit/sealed VAE encode requires a CUDA device "
                    "(CPU/Python fallback is disabled)"
                )
            return False, None
        if not self._qf_is_native_vae or self._qf is None or qfe is None:
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: native-only 4-bit/sealed VAE handle is unavailable "
                    "(Python encoder fallback is disabled)"
                )
            return False, None
        if not qfe.has_native_vae_encode_api(self._qf.lib):
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: native-only 4-bit/sealed VAE encode requires QuantFunc PC Engine "
                    "with qf_vae_encode support; run 'python update.py --engine-only' to upgrade to >= 0.0.28"
                )
            return False, None
        dev, dt = self._resolve_encode_target(x, device=device)
        if isinstance(x, torch.Tensor):
            self._reclaim_vram_for_op(
                x.shape, tensor_device=dev, is_encode=True, dtype=dt, parallel_rank_pin=parallel_rank_pin
            )
        if not self._ensure_native_handle_or_fallback(x.device if isinstance(x, torch.Tensor) else dev):
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: native-only 4-bit/sealed VAE handle failed to initialize "
                    "(Python encoder fallback is disabled)"
                )
            return False, None
        try:
            if not self._qf.has_encoder():
                if self._require_native:
                    raise RuntimeError(
                        "QuantFuncH3VAE: native VAE handle reports no encoder "
                        "(Python encoder fallback is disabled for 4-bit/sealed VAE)"
                    )
                _log.info("[qf_native] Native VAE handle reports no encoder, falling back to Python encoder")
                return False, None
            r_s = int(self.vae_ratio)
            th = 0 if tile_y is None else max(r_s, (int(tile_y) // r_s) * r_s)
            tw = 0 if tile_x is None else max(r_s, (int(tile_x) // r_s) * r_s)
            ov = 0 if overlap is None else max(0, (int(overlap) // r_s) * r_s)
            if th > 0 and ov >= th:
                ov = max(0, th - r_s)
            if tw > 0 and ov >= tw:
                ov = max(0, tw - r_s)
            return True, self._encode_native(
                x, tile_h=th, tile_w=tw, tile_overlap=ov, parallel_rank_pin=parallel_rank_pin
            )
        except qfe.QFVaeUnsupportedError as exc:
            if self._require_native:
                raise RuntimeError(str(exc)) from exc
            _log.info(
                "[qf_native] Native VAE encoder unsupported for checkpoint/request, falling back to Python: %s",
                exc,
            )
            return False, None

    def encode(self, x, device=None, *, parallel_rank_pin=None):
        if parallel_rank_pin is None:
            ok, out = self._try_native_encode(x, device=device)
        else:
            ok, out = self._try_native_encode(x, device=device, parallel_rank_pin=parallel_rank_pin)
        if ok:
            return out
        if self._require_native:
            raise RuntimeError(
                "QuantFuncH3VAE: native-only 4-bit/sealed VAE cannot fall back to the Python encoder"
            )
        dev, dt = self._resolve_encode_target(x, device=device)
        if isinstance(x, torch.Tensor):
            self._reclaim_vram_for_op(x.shape, tensor_device=dev, is_encode=True, dtype=dt)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _encode_video_or_tiled(self, x_in, device=dev)

    def encode_tiled(
        self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None, *, parallel_rank_pin=None
    ):
        ok, out = self._try_native_encode(
            x, device=None, tile_x=tile_x, tile_y=tile_y, overlap=overlap, parallel_rank_pin=parallel_rank_pin
        )
        if ok:
            return out
        if self._require_native:
            raise RuntimeError(
                "QuantFuncH3VAE: native-only 4-bit/sealed VAE cannot fall back to the Python encoder"
            )
        dev, dt = self._resolve_encode_target(x, device=None)
        if isinstance(x, torch.Tensor):
            self._reclaim_vram_for_op(x.shape, tensor_device=dev, is_encode=True, dtype=dt)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _encode_video_or_tiled(self, x_in, device=dev, tile_x=tile_x, tile_y=tile_y, overlap=overlap)


# -- Unified loader entry point -----------------------------------------------

def resolve_compute_dtype(dtype_choice, device):
    """Resolve user dtype choice ('auto'/'fp16'/'bf16'/'fp32') for target device."""
    choice = validate_dtype_choice(dtype_choice)
    dev = torch.device(device)
    if choice == "auto":
        return torch.float16 if dev.type == "cuda" else torch.float32
    mapping = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    resolved = mapping[choice]
    if dev.type == "cpu" and resolved == torch.float16:
        raise ValueError(
            "QuantFuncH3VAE: dtype='fp16' is not supported on CPU; select 'auto', 'fp32', or 'bf16'"
        )
    return resolved


def _build_python_vae_model(spec, target_dtype, attention_mode, *, defer_encoder=True):
    sd = _load_decoder_tensors_selective(spec)
    try:
        if spec.arch == "sol":
            model = _QuantFuncSolVideoVAE(
                spec, target_dtype, attention_mode, sd, defer_encoder=defer_encoder
            )
        else:
            cls_36l, _cls_comfy = _get_comfy_vae_classes()
            model = cls_36l(
                spec, target_dtype, attention_mode, sd, defer_encoder=defer_encoder
            )
    finally:
        del sd
    return model.eval()


def _try_load_native_vae_model(
    spec,
    target_device,
    target_dtype,
    *,
    dtype,
    attention_mode,
    backend=None,
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    pinned_memory = validate_pinned_memory(pinned_memory)
    offload_mode = validate_offload_mode(offload_mode)
    vram_budget_mb = validate_vram_budget_mb(vram_budget_mb)
    lazy = validate_lazy(lazy)

    is_sealed = bool(getattr(spec, "is_sealed", False))
    is_4bit = bool(getattr(spec, "is_4bit", False))
    force_native = bool(getattr(spec, "requires_native", False) or is_sealed or is_4bit)

    backend_mode = _resolve_vae_backend(backend)
    if backend_mode == "python":
        if force_native:
            raise RuntimeError(
                "QuantFuncH3VAE: 4-bit and sealed MiniMax-H3 VAE checkpoints require native CUDA acceleration "
                "(backend='python' is unsupported)"
            )
        return None
    require_native = (backend_mode == "native") or force_native

    if target_device.type != "cuda":
        if require_native:
            raise RuntimeError(
                f"QuantFuncH3VAE: {_ENV_VAE_BACKEND}='native' (and 4-bit/sealed VAEs) requires a CUDA device, "
                f"got {target_device}"
            )
        return None
    if dtype == "fp32":
        if require_native:
            raise RuntimeError(
                f"QuantFuncH3VAE: {_ENV_VAE_BACKEND}='native' supports dtype 'auto', 'fp16', or 'bf16' (got 'fp32')"
            )
        return None
    if attention_mode == "sdpa":
        if require_native:
            raise RuntimeError(
                f"QuantFuncH3VAE: {_ENV_VAE_BACKEND}='native' does not support attention_mode='sdpa'"
            )
        return None
    if qfe is None:
        if require_native:
            raise RuntimeError(f"QuantFuncH3VAE: {_ENV_VAE_BACKEND}='native' requires qf_engine")
        return None

    dev_id = 0 if target_device.index is None else int(target_device.index)
    if not require_native:
        try:
            if not qfe.has_ready_so(device_id=dev_id):
                return None
            lib = qfe.load_lib(device_id=dev_id)
        except Exception as exc:  # noqa: BLE001
            _log.info("[qf_native] QuantFuncH3VAE native probe unavailable, using Python fallback: %s", exc)
            return None
        if not qfe.has_native_vae_api(lib):
            _log.info("[qf_native] Loaded QuantFunc engine lacks native VAE C-API, using Python fallback")
            return None
    else:
        lib = qfe.load_lib(device_id=dev_id)
        if not qfe.has_native_vae_api(lib):
            raise RuntimeError(
                f"QuantFuncH3VAE: {_ENV_VAE_BACKEND}='native' requested, but loaded engine library lacks qf_vae_* C-API symbols"
            )
        if force_native and qfe.is_real_or_versioned_engine_lib(lib):
            qfe.assert_engine_supports_v028(lib, "4-bit and sealed MiniMax-H3 VAE acceleration")

    vae_arch_map = {
        "sol": "minimax_h3_sol",
        "vit2d": "minimax_h3_image",
        "ph3_vit": "minimax_ph3_image",
        "vit3d": "minimax_h3_native",
        "sealed_h3": "auto",
    }
    if spec.arch not in vae_arch_map:
        raise ValueError(f"QuantFuncH3VAE: unsupported VAE arch {spec.arch!r}")
    create_cfg = {
        "vae_arch": vae_arch_map[spec.arch],
        "compute_dtype": "auto" if dtype == "auto" else dtype,
        "attention_mode": attention_mode,
        "offload_mode": offload_mode,
        "pinned_memory": pinned_memory,
        "vram_budget_mb": vram_budget_mb,
        "temporal_mode": "sol_aligned",
    }
    if not is_sealed:
        mean_vals, std_vals = _validate_latent_stats(spec.latents_mean, spec.latents_std, int(spec.latent_channels))
        create_cfg["latents_mean"] = mean_vals
        create_cfg["latents_std"] = std_vals
    if is_sealed or is_4bit:
        auth_reader = getattr(qfe, "_read_auth_config_defaults", None)
        if callable(auth_reader):
            eff_key, eff_url, eff_cache = auth_reader()
            if isinstance(eff_key, str) and eff_key.strip():
                create_cfg["api_key"] = eff_key.strip()
            if isinstance(eff_url, str) and eff_url.strip():
                create_cfg["server_url"] = eff_url.strip()
            if isinstance(eff_cache, str) and eff_cache.strip():
                create_cfg["cache_dir"] = eff_cache.strip()
        lic_resolver = getattr(qfe, "resolve_license_path", None)
        if callable(lic_resolver):
            eff_lic = lic_resolver(create_cfg)
            if isinstance(eff_lic, str) and eff_lic.strip():
                create_cfg["license_path"] = eff_lic.strip()
    parallel_devices = None
    if parallel_config is not None and _qfmg is not None:
        dev_id, create_cfg = _qfmg.inject_parallel_into_create_config(
            create_cfg,
            parallel_config,
            role="vae",
            engine_version=qfe.engine_version_tuple(lib),
            default_device_id=dev_id,
        )
        p_payload = create_cfg.get("parallel")
        if isinstance(p_payload, dict) and p_payload.get("devices"):
            parallel_devices = tuple(int(d) for d in p_payload["devices"])
    try:
        file_bytes = int(os.path.getsize(spec.path))
    except OSError:
        file_bytes = 0
    try:
        recipe_key = _vae_cache_key(lib, spec.path, dev_id, create_cfg)
    except ValueError:
        recipe_key = None
    if recipe_key is None:
        recipe_key = (
            _vae_lib_cache_token(lib),
            os.path.realpath(os.fspath(spec.path)),
            int(dev_id),
            json.dumps(
                _sanitize_vae_cfg_for_key(create_cfg), sort_keys=True, allow_nan=False, separators=(",", ":")
            ),
        )
    handle = QFLazyVaeEngine(
        lib=lib,
        weights_path=spec.path,
        device_id=dev_id,
        create_cfg=create_cfg,
        vram_budget_bytes=int(vram_budget_mb) << 20,
        recipe_key=recipe_key,
        cold_fallback_bytes=file_bytes,
    )
    if not lazy:
        try:
            handle.ensure()
        except qfe.QFVaeUnsupportedError as exc:
            handle.destroy()
            if require_native:
                raise RuntimeError(str(exc)) from exc
            _log.info("[qf_native] Native VAE refused checkpoint/config, falling back to Python: %s", exc)
            return None
        except BaseException:
            handle.destroy()
            raise

    try:
        return _QuantFuncNativeVaeModel(
            spec,
            target_dtype,
            attention_mode,
            handle,
            cold_fallback_bytes=file_bytes,
            target_device=target_device,
            require_native=require_native,
            parallel_devices=parallel_devices,
        )
    except BaseException:
        handle.destroy()
        raise


def load_h3_vae_model(
    path,
    *,
    device=None,
    dtype="auto",
    attention_mode="auto",
    backend=None,
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    """Load and validate a MiniMax-H3 VAE checkpoint into its first-stage nn.Module."""
    validate_dtype_choice(dtype)
    validate_attention_mode(attention_mode)
    _resolve_vae_backend(backend)
    pinned_memory = validate_pinned_memory(pinned_memory)
    offload_mode = validate_offload_mode(offload_mode)
    vram_budget_mb = validate_vram_budget_mb(vram_budget_mb)
    lazy = validate_lazy(lazy)

    spec = detect_h3_vae_checkpoint(path, validate_scales=True)

    if device is None:
        if parallel_config is not None and _qfmg is not None and torch.cuda.is_available():
            prim_dev = _qfmg.primary_device_id(parallel_config, default=0)
            target_device = torch.device("cuda", prim_dev)
        else:
            try:
                import comfy.model_management as mm  # noqa: PLC0415
                target_device = mm.vae_device()
            except Exception:  # noqa: BLE001
                target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    target_dtype = resolve_compute_dtype(dtype, target_device)

    native_model = _try_load_native_vae_model(
        spec,
        target_device,
        target_dtype,
        dtype=dtype,
        attention_mode=attention_mode,
        backend=backend,
        pinned_memory=pinned_memory,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
        lazy=lazy,
        parallel_config=parallel_config,
    )
    if native_model is not None:
        return native_model.eval(), target_device, target_dtype, spec

    if getattr(spec, "requires_native", False) or getattr(spec, "is_sealed", False) or getattr(spec, "is_4bit", False):
        raise RuntimeError(
            "QuantFuncH3VAE: 4-bit and sealed MiniMax-H3 VAE checkpoints require native CUDA acceleration "
            "and cannot fall back to the Python decoder."
        )

    if parallel_config is not None and _qfmg is not None:
        _qfmg.normalize_parallel_config(parallel_config)
    model = _build_python_vae_model(spec, target_dtype, attention_mode, defer_encoder=True)
    return model, target_device, target_dtype, spec


def load_h3_comfy_vae(
    path,
    *,
    device=None,
    dtype="auto",
    attention_mode="auto",
    backend=None,
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    """Load a MiniMax-H3 VAE checkpoint and wrap it in a full comfy.sd.VAE instance."""
    model, target_device, target_dtype, spec = load_h3_vae_model(
        path,
        device=device,
        dtype=dtype,
        attention_mode=attention_mode,
        backend=backend,
        pinned_memory=pinned_memory,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
        lazy=lazy,
        parallel_config=parallel_config,
    )
    _cls_36l, cls_comfy = _get_comfy_vae_classes()
    vae = cls_comfy(model, device=target_device, vae_dtype=target_dtype)
    _log.info(
        "[qf_native] QuantFuncH3VAE loaded arch=%s backend=%s layers=%d quant=%s dtype=%s device=%s attention=%s",
        spec.arch,
        "native" if getattr(model, "_qf_is_native_vae", False) else "python",
        spec.num_layers,
        spec.quant,
        target_dtype,
        target_device,
        attention_mode,
    )
    return vae


# -- ComfyUI node (local, zero API-key, zero log_level) -----------------------

class QuantFuncH3VAE:
    """Loads MiniMax-H3 video and image VAEs from ComfyUI/models/vae/."""

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("VAE",)
    OUTPUT_TOOLTIPS = (
        "Loaded MiniMax-H3 VAE compatible with VAEDecode, VAEDecodeTiled, VAEEncode, "
        "and MiniMax-H3 conditioning nodes.",
    )
    FUNCTION = "load_vae"
    CATEGORY = "model/loaders"
    DESCRIPTION = (
        "Loads MiniMax-H3 video and image VAEs from models/vae/ with automatic format detection, "
        "native acceleration, and memory-adaptive decoding."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae_name": (
                    vae_choices(_folder_paths),
                    {
                        "tooltip": (
                            "MiniMax-H3 VAE checkpoint in ComfyUI/models/vae/ "
                            "(supports video and image VAEs)."
                        )
                    },
                ),
            },
            "optional": {
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": "Optional Multi-GPU configuration wired from QuantFunc Multi-GPU Config.",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, vae_name=None, dtype="auto", attention_mode="auto", parallel_config=None):
        try:
            validate_dtype_choice(dtype)
            validate_attention_mode(attention_mode)
            if vae_name is not None:
                resolve_vae_path(vae_name, _folder_paths)
        except (FileNotFoundError, ValueError) as exc:
            return str(exc)
        return True

    def load_vae(self, vae_name, dtype="auto", attention_mode="auto", parallel_config=None):
        # Unconditionally enforce trust-boundary path and parameter checks inside load_vae().
        validate_dtype_choice(dtype)
        validate_attention_mode(attention_mode)
        path = resolve_vae_path(vae_name, _folder_paths)
        return (
            load_h3_comfy_vae(
                path, dtype=dtype, attention_mode=attention_mode, parallel_config=parallel_config
            ),
        )


if qfe is not None and callable(getattr(qfe, "register_vae_shutdown_hook", None)):
    qfe.register_vae_shutdown_hook(_drain_vae_cache_for_shutdown)
