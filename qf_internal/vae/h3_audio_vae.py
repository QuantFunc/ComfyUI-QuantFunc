"""L2 H3 VAE submodule `h3_audio_vae`."""
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
import copy
import hashlib
import inspect
import itertools
import json
import math
import os
import re
import stat
import struct
import threading
from types import SimpleNamespace
import weakref
import torch
import torch.nn.functional as F

from .. import _facade as _qf_fac_vae
from ..capi import vram_budget as _qf_vb
from ..runtime_policy import _engine_facade as qfe
_log = qfe.logger(__name__)
_console_safe_methods = qfe.console_safe_methods
try:
    import folder_paths as _folder_paths
except Exception:  # noqa: BLE001
    _folder_paths = None
try:
    _qfmg = _qf_fac_vae.import_root_module("qf_multigpu", __name__)
except Exception:  # noqa: BLE001
    _qfmg = None
from . import tile_algebra as _qf_tile_alg



# Policy and trust-boundary constants (registered in tests/no_hardcoded_values_test.py::ALLOWED).
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_H3_VAE_HEADER_CACHE_MAX_ENTRIES = 64
_H3_VAE_HEADER_CACHE_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_H3_VAE_HEADER_CACHE_MAX_ENTRY_BYTES = 8 * 1024 * 1024
_MAX_COMFY_QUANT_BYTES = 64 * 1024
_GEOM_CACHE_MAX_ENTRIES = 8
_MAX_TILE_BATCH = 64
_MAX_FFN_CHUNK_ROWS = 65536
_MIN_FFN_CHUNK_ROWS = 1024
_VRAM_HEADROOM_MIN_BYTES = 384 * 1024 * 1024
_VRAM_HEADROOM_MAX_BYTES = 1024 * 1024 * 1024
_VRAM_BUDGET_FRAC = 0.80
_SPATIAL_OVERLAP_LATENT_DEFAULT = 2
_MAX_VRAM_BUDGET_MB = _qf_vb.MAX_VRAM_BUDGET_MB
_VAE_CACHE_MAX_ENTRIES = 4
_VAE_ESTIMATE_CACHE_MAX_ENTRIES = 64
_VAE_MRU_MIN_HOST_RAM_HEADROOM_BYTES = 2 << 30
_H3_VAE_UNTILED_WORK_MULT = 4
_H3_VAE_VIDEO_DECODE_WORK_MULT = 6
_FP8_MAX_BLOCK_SIZE = 4096
_MAX_QUANT_CONFIG_BYTES = 16 * 1024 * 1024
_MAX_QUANT_CONFIG_DEPTH = 16

VAE_FOLDER = "vae"
_NO_VAE_HINT = "(no .safetensors in models/vae)"
_VALID_DTYPES = ("auto", "fp16", "bf16", "fp32")
_VALID_ATTENTION_MODES = ("auto", "sdpa", "fp16", "bf16", "int8", "i4xi8", "int4_pv8", "int4", "sparse")
_NATIVE_ONLY_ATTENTION_MODES = frozenset({"int8", "i4xi8", "int4_pv8", "int4"})
_VALID_SPARSE_ATTENTION_VALUES = frozenset({"auto", "on", "off", "true", "false"})
_VALID_VAE_BACKENDS = ("auto", "native", "python")
_VALID_OFFLOAD_MODES = ("auto", "resident", "block_offload")
_ENV_VAE_BACKEND = "QF_VAE_BACKEND"
_UNSET = object()
_DENSE_SAFETENSORS_DTYPES = frozenset({"F16", "BF16", "F32"})
_SCALE_SAFETENSORS_DTYPES = frozenset({"F16", "BF16", "F32"})
_FP8_SCALE_DTYPES = frozenset({"F16", "BF16", "F32"})
_FOURBIT_SCALE_SAFETENSORS_DTYPES = frozenset({"F8_E4M3", "U8", "I8", "F16", "BF16", "F32"})
_SUPPORTED_QUANT_FORMATS = frozenset({"int8_tensorwise"})
_FP8_QUANT_FORMATS = frozenset({
    "float8_e4m3fn",
    "float8_e4m3fn_scaled",
    "float8_e4m3fn_blockwise",
    "fp8_e4m3fn",
})
_H3_FP8_SCALE_SUFFIXES = (
    ".weight_scale",
    ".scale_weight",
    ".weight_scales",
    ".scales",
    ".weight_scale_inv",
    ".scale_inv",
)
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
_ENCODER_CAST_LOCK_GUARD = threading.Lock()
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
_VAE_SWEEP_COND = threading.Condition(_VAE_CACHE_LOCK)
_VAE_SWEEPING_KEYS = {}
_LIVE_LAZY_VAE_ENGINES = weakref.WeakSet()
_LIVE_LAZY_VAE_ENGINES_LOCK = threading.RLock()
_H3_VAE_HEADER_CACHE = OrderedDict()
_H3_VAE_HEADER_CACHE_LOCK = threading.Lock()
_H3_VAE_HEADER_CACHE_STATE = SimpleNamespace(cur_bytes=0)
_H3_VAE_SPEC_CACHE_MAX_ENTRIES = 16
_H3_VAE_SPEC_CACHE_MAX_BYTES = 10 << 20
_H3_VAE_SPEC_CACHE = OrderedDict()
_H3_VAE_SPEC_CACHE_LOCK = threading.Lock()
_H3_VAE_SPEC_CACHE_STATE = SimpleNamespace(cur_bytes=0)


def _h3_canon_cache_path(path):
    try:
        return os.path.normcase(os.path.realpath(path))
    except OSError:
        return os.path.normcase(os.path.abspath(path))


def _h3_stat4(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _h3_spec_cache_key(path):
    try:
        p = os.fspath(path)
        st = os.stat(p)
    except (OSError, TypeError):
        return None
    if not stat.S_ISREG(st.st_mode) or int(st.st_ino) == 0:
        return None
    return (_h3_canon_cache_path(p), _h3_stat4(st))


def _clone_h3_header_entry(tensors, metadata):
    return ({k: copy.deepcopy(v) for k, v in tensors.items()}, copy.deepcopy(metadata))


def clear_h3_vae_spec_cache():
    """Clear the bounded ``stat4``-keyed MiniMax-H3 VAE spec LRU."""
    with _H3_VAE_SPEC_CACHE_LOCK:
        _H3_VAE_SPEC_CACHE.clear()
        _H3_VAE_SPEC_CACHE_STATE.cur_bytes = 0


def clear_h3_vae_header_cache():
    """Clear the bounded in-process MiniMax-H3 VAE safetensors header and spec caches."""
    with _H3_VAE_HEADER_CACHE_LOCK:
        _H3_VAE_HEADER_CACHE.clear()
        _H3_VAE_HEADER_CACHE_STATE.cur_bytes = 0
    clear_h3_vae_spec_cache()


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


def validate_sparse_attention(sparse_attention, *, attention_mode=None):
    if isinstance(sparse_attention, bool):
        norm = "on" if sparse_attention else "off"
    elif isinstance(sparse_attention, str):
        low = sparse_attention.strip().lower()
        if low not in _VALID_SPARSE_ATTENTION_VALUES:
            raise ValueError(
                "QuantFuncH3VAE: sparse_attention must be a bool or one of "
                f"['auto', 'on', 'off', 'true', 'false'], got {sparse_attention!r}"
            )
        norm = "on" if low in ("on", "true") else ("off" if low in ("off", "false") else "auto")
    else:
        raise ValueError(
            "QuantFuncH3VAE: sparse_attention must be a bool or one of "
            f"['auto', 'on', 'off', 'true', 'false'], got {sparse_attention!r}"
        )
    if attention_mode == "sparse" and norm == "off":
        raise ValueError(
            "QuantFuncH3VAE: conflicting options attention_mode='sparse' and sparse_attention='off'"
        )
    return norm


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
    return _qf_vb.validate_vram_budget_mb(
        vram_budget_mb,
        max_mb=_MAX_VRAM_BUDGET_MB,
        prefix="QuantFuncH3VAE",
    )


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


def _parse_safetensors_header_from_fh(fh, file_size, *, path=None):
    """Parse and validate safetensors JSON header and tensor offsets from an open binary handle."""
    path_s = os.fspath(path) if path else ""
    fst_pre = None
    if path_s:
        try:
            fst_pre = os.fstat(fh.fileno())
        except (AttributeError, OSError, ValueError):
            fst_pre = None
    cacheable = (
        bool(path_s)
        and fst_pre is not None
        and stat.S_ISREG(fst_pre.st_mode)
        and fst_pre.st_ino != 0
        and int(file_size) == fst_pre.st_size
    )
    canon_path = _h3_canon_cache_path(path_s) if cacheable else ""
    if cacheable:
        cache_key = (canon_path, _h3_stat4(fst_pre))
        with _H3_VAE_HEADER_CACHE_LOCK:
            cached = _H3_VAE_HEADER_CACHE.get(cache_key)
            if cached is not None:
                _H3_VAE_HEADER_CACHE.move_to_end(cache_key)
                t_tpl, m_tpl, c_ds, c_fs, _c_hlen = cached
                t_copy, m_copy = _clone_h3_header_entry(t_tpl, m_tpl)
                return t_copy, m_copy, c_ds, c_fs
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
    spans = []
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
        spans.append((off0, off1, name))
        tensors[name] = {
            "dtype": dtype_name,
            "shape": tuple(shape),
            "data_offsets": (off0, off1),
        }

    spans.sort(key=lambda item: (item[0], item[1]))
    prev_end = 0
    prev_name = None
    for off0, off1, name in spans:
        if prev_name is not None and off0 < prev_end:
            raise ValueError(
                f"QuantFuncH3VAE: overlapping data_offsets between tensors {prev_name!r} and {name!r}"
            )
        if prev_name is None or off1 > prev_end:
            prev_end = off1
            prev_name = name

    if cacheable and header_len <= _H3_VAE_HEADER_CACHE_MAX_ENTRY_BYTES:
        try:
            st_pre = os.stat(path_s)
            fst_post = os.fstat(fh.fileno())
        except (AttributeError, OSError, ValueError):
            st_pre = None
            fst_post = None
        if (
            st_pre is not None
            and fst_post is not None
            and int(st_pre.st_ino) != 0
            and int(fst_post.st_ino) != 0
            and _h3_stat4(st_pre) == _h3_stat4(fst_pre)
            and _h3_stat4(fst_pre) == _h3_stat4(fst_post)
        ):
            t_tpl, m_tpl = _clone_h3_header_entry(tensors, metadata)
            cache_key = (canon_path, _h3_stat4(fst_pre))
            with _H3_VAE_HEADER_CACHE_LOCK:
                old = _H3_VAE_HEADER_CACHE.pop(cache_key, None)
                if old is not None:
                    _H3_VAE_HEADER_CACHE_STATE.cur_bytes = max(
                        0, _H3_VAE_HEADER_CACHE_STATE.cur_bytes - old[4]
                    )
                while _H3_VAE_HEADER_CACHE and (
                    len(_H3_VAE_HEADER_CACHE) >= _H3_VAE_HEADER_CACHE_MAX_ENTRIES
                    or _H3_VAE_HEADER_CACHE_STATE.cur_bytes + header_len
                    > _H3_VAE_HEADER_CACHE_MAX_TOTAL_BYTES
                ):
                    _, evicted = _H3_VAE_HEADER_CACHE.popitem(last=False)
                    _H3_VAE_HEADER_CACHE_STATE.cur_bytes = max(
                        0, _H3_VAE_HEADER_CACHE_STATE.cur_bytes - evicted[4]
                    )
                if (
                    _H3_VAE_HEADER_CACHE_STATE.cur_bytes + header_len
                    <= _H3_VAE_HEADER_CACHE_MAX_TOTAL_BYTES
                ):
                    _H3_VAE_HEADER_CACHE[cache_key] = (t_tpl, m_tpl, data_start, file_size, header_len)
                    _H3_VAE_HEADER_CACHE_STATE.cur_bytes += header_len

    return tensors, metadata, data_start, file_size


def read_safetensors_header(path):
    """Read and validate safetensors JSON header and data_offsets without mapping payload."""
    with _open_validated_safetensors_fd(path) as (fh, file_size):
        return _parse_safetensors_header_from_fh(fh, file_size, path=os.fspath(path))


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


_SEALED_H3_VAE_ARCH_ALIASES = {
    "minimax_h3_image": (1, "minimax_h3_image"),
    "vit2d": (1, "minimax_h3_image"),
    "image_2d": (1, "minimax_h3_image"),
    "minimax_ph3_image": (1, "minimax_ph3_image"),
    "ph3_vit": (1, "minimax_ph3_image"),
    "ph3_image": (1, "minimax_ph3_image"),
    "minimax_h3_native": (4, "minimax_h3_native"),
    "vit3d": (4, "minimax_h3_native"),
    "minimax_h3_sol": (4, "minimax_h3_sol"),
    "sol": (4, "minimax_h3_sol"),
    "minimax_h3_crisp": (4, "minimax_h3_crisp"),
    "crisp": (4, "minimax_h3_crisp"),
    "minimax_h3_dwd": (4, "minimax_h3_dwd"),
}


_CRISP_HEAD_PREFIXES = ("anchor.", "detail.", "tap_gate.", "tap_up.")
_CRISP_FORBIDDEN_QUANT_SUFFIXES = (
    ".comfy_quant",
    ".weight_scale",
    ".qweight",
    ".weight_scale_2",
    ".input_scale",
)


def _build_crisp_expected_tensors():
    exp = {
        "anchor.k_proj.weight": (256, 2048),
        "anchor.query": (4, 64),
        "anchor.proj.weight": (512, 6144),
        "anchor.proj.bias": (512,),
        "detail.detail_in.weight": (3072, 2048),
        "detail.detail_in.bias": (3072,),
        "detail.rgb_q_proj.weight": (48, 3, 1, 1),
        "detail.rgb_q_proj.bias": (48,),
        "detail.up_h.weight": (96, 48, 1, 1),
        "detail.up_h.bias": (96,),
        "detail.rgb_h_proj.weight": (24, 3, 1, 1),
        "detail.rgb_h_proj.bias": (24,),
        "detail.up_f.weight": (64, 24, 1, 1),
        "detail.up_f.bias": (64,),
        "detail.rgb_f_proj.weight": (16, 3, 1, 1),
        "detail.rgb_f_proj.bias": (16,),
        "detail.f_blocks.0.dw.weight": (16, 1, 3, 3),
        "detail.f_blocks.0.dw.bias": (16,),
        "detail.f_blocks.0.tdw.w": (3, 16, 1, 1),
        "detail.f_blocks.0.pw1.weight": (32, 16, 1, 1),
        "detail.f_blocks.0.pw1.bias": (32,),
        "detail.f_blocks.0.pw2.weight": (16, 32, 1, 1),
        "detail.f_blocks.0.pw2.bias": (16,),
        "detail.out_conv.weight": (3, 16, 3, 3),
        "detail.out_conv.bias": (3,),
    }
    for i in range(3):
        exp[f"anchor.convs.{i}.weight"] = (512, 512, 3, 3)
        exp[f"anchor.convs.{i}.bias"] = (512,)
        exp[f"anchor.norms.{i}.weight"] = (512,)
        exp[f"anchor.norms.{i}.bias"] = (512,)
    for i in range(2):
        exp[f"tap_gate.{i}.weight"] = (512, 2560)
        exp[f"tap_gate.{i}.bias"] = (512,)
        exp[f"tap_up.{i}.weight"] = (2048, 512)
        exp[f"tap_up.{i}.bias"] = (2048,)
    for i in range(4):
        exp[f"detail.q_blocks.{i}.conv.weight"] = (48, 48, 3, 3)
        exp[f"detail.q_blocks.{i}.conv.bias"] = (48,)
        exp[f"detail.q_blocks.{i}.tconv.mix.weight"] = (48, 144, 1, 1)
        exp[f"detail.q_blocks.{i}.tconv.mix.bias"] = (48,)
        exp[f"detail.q_blocks.{i}.norm.weight"] = (48,)
        exp[f"detail.q_blocks.{i}.norm.bias"] = (48,)
    for i in range(2):
        exp[f"detail.h_blocks.{i}.conv.weight"] = (24, 24, 3, 3)
        exp[f"detail.h_blocks.{i}.conv.bias"] = (24,)
        exp[f"detail.h_blocks.{i}.tconv.mix.weight"] = (24, 72, 1, 1)
        exp[f"detail.h_blocks.{i}.tconv.mix.bias"] = (24,)
        exp[f"detail.h_blocks.{i}.norm.weight"] = (24,)
        exp[f"detail.h_blocks.{i}.norm.bias"] = (24,)
    return exp


_CRISP_EXPECTED_TENSORS = _build_crisp_expected_tensors()


def _parse_strict_pos_ascii_int(raw, name):
    if not isinstance(raw, str) or not raw or not raw.isascii() or not raw.isdigit():
        raise ValueError(f"QuantFuncH3VAE: CrispVAE metadata {name!r} must be a positive ASCII integer, got {raw!r}")
    val = int(raw)
    if val <= 0:
        raise ValueError(f"QuantFuncH3VAE: CrispVAE metadata {name!r} must be > 0, got {raw!r}")
    return val


_CRISP_ID_META_KEYS = frozenset({"tela.arch", "tela.model"})
# Only CrispVAE-unique structural keys (never generic tela.num_layers / tela.has_encoder,
# which third-party Wan / non-Crisp checkpoints may carry without an identity key).
_CRISP_SPECIFIC_META_KEYS = frozenset({
    "tela.tap_at",
    "tela.q_dil",
    "tela.f_depth",
    "tela.use_anchor",
    "tela.use_detail",
})
_CRISP_ID_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])(h3|crisp|perceiver)(?:$|[^a-z0-9])")


def _has_crisp_vae_signature(metadata, tensors):
    for k in tensors:
        for pfx in ("", "decoder."):
            for cp in _CRISP_HEAD_PREFIXES:
                if k.startswith(pfx + cp):
                    return True
    if not isinstance(metadata, dict):
        return False
    id_vals = [
        metadata[k].strip().lower()
        for k in _CRISP_ID_META_KEYS
        if k in metadata and isinstance(metadata[k], str)
    ]
    if id_vals:
        return any(_CRISP_ID_TOKEN_RE.search(val) is not None for val in id_vals)
    return any(isinstance(k, str) and k in _CRISP_SPECIFIC_META_KEYS for k in metadata)


def _validate_crisp_vae_checkpoint(
    metadata,
    tensors,
    dec_prefix,
    raw_arch,
    num_layers,
    dim,
    ffn_dim,
    latent_channels,
    out_channels,
    vae_ratio,
    vae_ratio_t,
    pqc_info,
    has_encoder,
    qc_prefix,
):
    if raw_arch != "sol":
        raise ValueError(f"QuantFuncH3VAE: CrispVAE requires Sol backbone blocks, got arch={raw_arch!r}")
    if (dim, ffn_dim, latent_channels, out_channels, vae_ratio, vae_ratio_t) != (2048, 8192, 24, 3, 16, 4):
        raise ValueError(
            f"QuantFuncH3VAE: CrispVAE geometry mismatch dim={dim}, ffn={ffn_dim}, "
            f"z={latent_channels}, out={out_channels}, ratio=({vae_ratio},{vae_ratio_t})"
        )
    if pqc_info is None or tuple(pqc_info["shape"]) not in ((24, 24), (24, 24, 1, 1, 1)):
        raise ValueError("QuantFuncH3VAE: CrispVAE requires 2D [24,24] or 5D [24,24,1,1,1] post_quant_conv.weight")
    if not isinstance(metadata, dict):
        raise ValueError("QuantFuncH3VAE: CrispVAE requires metadata dictionary")
    if metadata.get("tela.arch") != "h3_perceiver_fast_vae":
        raise ValueError(f"QuantFuncH3VAE: invalid CrispVAE tela.arch={metadata.get('tela.arch')!r}")
    if "tela.num_layers" in metadata:
        meta_nl = _parse_strict_pos_ascii_int(metadata["tela.num_layers"], "tela.num_layers")
        if meta_nl != num_layers:
            raise ValueError(f"QuantFuncH3VAE: CrispVAE tela.num_layers={meta_nl} != actual blocks {num_layers}")
    tap_at = _parse_strict_pos_ascii_int(metadata.get("tela.tap_at"), "tela.tap_at")
    if tap_at != 20 or not (1 <= tap_at < num_layers):
        raise ValueError(f"QuantFuncH3VAE: unsupported CrispVAE tela.tap_at={tap_at} (num_layers={num_layers})")
    if metadata.get("tela.q_dil") != "1,1,2,4":
        raise ValueError(f"QuantFuncH3VAE: unsupported CrispVAE tela.q_dil={metadata.get('tela.q_dil')!r}")
    if metadata.get("tela.f_depth") != "1":
        raise ValueError(f"QuantFuncH3VAE: unsupported CrispVAE tela.f_depth={metadata.get('tela.f_depth')!r}")
    if metadata.get("tela.use_anchor") != "1":
        raise ValueError(f"QuantFuncH3VAE: CrispVAE requires tela.use_anchor='1', got {metadata.get('tela.use_anchor')!r}")
    if metadata.get("tela.use_detail") != "1":
        raise ValueError(f"QuantFuncH3VAE: CrispVAE requires tela.use_detail='1', got {metadata.get('tela.use_detail')!r}")
    if "tela.has_encoder" in metadata:
        he_val = metadata["tela.has_encoder"]
        if he_val not in ("0", "1"):
            raise ValueError(f"QuantFuncH3VAE: invalid CrispVAE tela.has_encoder={he_val!r}")
        if he_val == "1" and not has_encoder:
            raise ValueError("QuantFuncH3VAE: CrispVAE tela.has_encoder='1' but 5D encoder/quant_conv missing")

    crisp_keys = {
        k
        for k in tensors
        if any(k.startswith(p + cp) for p in ("", "decoder.") for cp in _CRISP_HEAD_PREFIXES)
    }
    for k in sorted(crisp_keys):
        if k.endswith(_CRISP_FORBIDDEN_QUANT_SUFFIXES):
            raise ValueError(f"QuantFuncH3VAE: CrispVAE head tensor {k!r} must not be quantized")
    expected_full = {f"{dec_prefix}{rk}": sh for rk, sh in _CRISP_EXPECTED_TENSORS.items()}
    extra = sorted(crisp_keys - expected_full.keys())
    if extra:
        raise ValueError(f"QuantFuncH3VAE: unexpected CrispVAE head tensor(s): {extra[:4]!r}")
    missing = sorted(expected_full.keys() - crisp_keys)
    if missing:
        raise ValueError(f"QuantFuncH3VAE: missing required CrispVAE head tensor(s): {missing[:4]!r}")
    for k, exp_shape in expected_full.items():
        _require_float_tensor(tensors, k, (exp_shape,))
_SEALED_H3_INT_STR_RE = re.compile(r"[ ]*[+-]?[0-9]+[ ]*", flags=re.ASCII)
_SEALED_H3_VALID_RATIOS = (1, 4)


def _resolve_sealed_h3_temporal_ratio(metadata, *, default_ratio_t=4):
    """Fail-closed 3-scope resolver returning (vae_ratio_t, canonical_arch_hint | None)."""
    if not isinstance(metadata, dict):
        return int(default_ratio_t), None

    scopes = [("metadata", metadata)]
    if "minimax_h3_video_vae" in metadata:
        raw_nested = metadata["minimax_h3_video_vae"]
        if isinstance(raw_nested, str):
            nested_cfg = _strict_json_loads(raw_nested, context="minimax_h3_video_vae metadata")
            if not isinstance(nested_cfg, dict):
                raise ValueError(
                    "QuantFuncH3VAE: minimax_h3_video_vae metadata JSON root must be a dict"
                )
        elif isinstance(raw_nested, dict):
            nested_cfg = raw_nested
        else:
            raise ValueError(
                f"QuantFuncH3VAE: minimax_h3_video_vae metadata must be a JSON string or dict, "
                f"got {type(raw_nested).__name__}"
            )
        scopes.append(("minimax_h3_video_vae", nested_cfg))
        if "source_config" in nested_cfg:
            src_cfg = nested_cfg["source_config"]
            if not isinstance(src_cfg, dict):
                raise ValueError(
                    f"QuantFuncH3VAE: minimax_h3_video_vae.source_config must be a dict, "
                    f"got {type(src_cfg).__name__}"
                )
            scopes.append(("minimax_h3_video_vae.source_config", src_cfg))

    derived_ratios = set()
    canonical_arches = set()
    for scope_name, scope_map in scopes:
        if "vae_arch" in scope_map:
            raw_arch = scope_map["vae_arch"]
            if not isinstance(raw_arch, str) or not raw_arch.strip():
                raise ValueError(
                    f"QuantFuncH3VAE: {scope_name}.vae_arch must be a non-empty string, got {raw_arch!r}"
                )
            norm_arch = raw_arch.strip().lower()
            entry = _SEALED_H3_VAE_ARCH_ALIASES.get(norm_arch)
            if entry is None:
                raise ValueError(
                    f"QuantFuncH3VAE: unknown sealed {scope_name}.vae_arch {raw_arch!r}"
                )
            derived_ratios.add(entry[0])
            canonical_arches.add(entry[1])

        if "vae_ratio_t" in scope_map:
            raw_rt = scope_map["vae_ratio_t"]
            if type(raw_rt) is int:
                parsed_rt = raw_rt
            elif isinstance(raw_rt, str) and _SEALED_H3_INT_STR_RE.fullmatch(raw_rt) is not None:
                parsed_rt = int(raw_rt.strip())
            else:
                raise ValueError(
                    f"QuantFuncH3VAE: {scope_name}.vae_ratio_t must be an int or ASCII integer string, "
                    f"got {raw_rt!r}"
                )
            if parsed_rt not in _SEALED_H3_VALID_RATIOS:
                raise ValueError(
                    f"QuantFuncH3VAE: unsupported sealed {scope_name}.vae_ratio_t={parsed_rt!r} "
                    f"(expected one of {_SEALED_H3_VALID_RATIOS})"
                )
            derived_ratios.add(parsed_rt)

        if "not_video" in scope_map:
            raw_nv = scope_map["not_video"]
            if isinstance(raw_nv, bool):
                nv_flag = raw_nv
            elif isinstance(raw_nv, str) and raw_nv.strip().lower() in ("true", "false", "1", "0"):
                nv_flag = raw_nv.strip().lower() in ("true", "1")
            else:
                raise ValueError(
                    f"QuantFuncH3VAE: {scope_name}.not_video must be a boolean or 'true'/'false'/'1'/'0', "
                    f"got {raw_nv!r}"
                )
            derived_ratios.add(1 if nv_flag else 4)

    if len(canonical_arches) > 1:
        raise ValueError(
            f"QuantFuncH3VAE: Conflicting sealed H3 VAE architecture hints: {sorted(canonical_arches)!r}"
        )
    if len(derived_ratios) > 1:
        raise ValueError(
            f"QuantFuncH3VAE: Conflicting sealed H3 VAE metadata hints for vae_ratio_t: {sorted(derived_ratios)!r}"
        )
    if len(derived_ratios) == 1:
        return next(iter(derived_ratios)), (next(iter(canonical_arches)) if canonical_arches else None)
    return int(default_ratio_t), None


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


def _find_h3_fp8_scales(tensors, layer_base):
    """Collect all recognized FP8 weight scale tensor entries for layer_base (excluding .input_scale)."""
    found = []
    for prefix in (layer_base, f"{layer_base}.weight"):
        for suffix in _H3_FP8_SCALE_SUFFIXES:
            sk = f"{prefix}{suffix}"
            entry = tensors.get(sk)
            if entry is not None:
                found.append((sk, entry))
    return found


def _check_json_depth(obj, max_depth, *, context="JSON"):
    stack = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if isinstance(cur, dict):
            if depth >= max_depth:
                raise ValueError(f"QuantFuncH3VAE: {context} nesting exceeds max depth {max_depth}")
            for val in cur.values():
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))
        elif isinstance(cur, list):
            if depth >= max_depth:
                raise ValueError(f"QuantFuncH3VAE: {context} nesting exceeds max depth {max_depth}")
            for val in cur:
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))


def _validate_fp8_block_size_pair(raw_wbs, context):
    if (
        not isinstance(raw_wbs, list)
        or len(raw_wbs) != 2
        or type(raw_wbs[0]) is not int
        or type(raw_wbs[1]) is not int
        or not (1 <= raw_wbs[0] <= _FP8_MAX_BLOCK_SIZE)
        or not (1 <= raw_wbs[1] <= _FP8_MAX_BLOCK_SIZE)
    ):
        raise ValueError(
            f"QuantFuncH3VAE: invalid weight_block_size {raw_wbs!r} in {context} "
            f"(expected [bn, bk] ints in 1..{_FP8_MAX_BLOCK_SIZE})"
        )
    return raw_wbs[0], raw_wbs[1]


def _parse_global_fp8_quant_config(metadata):
    """Parse file-level __metadata__['quantization_config'] weight_block_size (1:1 with engine loader)."""
    raw_qc = metadata.get("quantization_config")
    if raw_qc is None:
        return 0, 0
    if not isinstance(raw_qc, str):
        raise ValueError("QuantFuncH3VAE: quantization_config metadata must be a JSON string")
    if not raw_qc:
        return 0, 0
    if "\x00" in raw_qc:
        raise ValueError("QuantFuncH3VAE: quantization_config metadata contains NUL byte")
    if len(raw_qc) > _MAX_QUANT_CONFIG_BYTES or len(raw_qc.encode("utf-8")) > _MAX_QUANT_CONFIG_BYTES:
        raise ValueError(
            f"QuantFuncH3VAE: quantization_config metadata exceeds {_MAX_QUANT_CONFIG_BYTES} bytes"
        )
    qc = _strict_json_loads(raw_qc, context="quantization_config")
    _check_json_depth(qc, _MAX_QUANT_CONFIG_DEPTH, context="quantization_config")
    if not isinstance(qc, dict) or qc.get("quant_method") != "fp8":
        return 0, 0
    raw_wbs = qc.get("weight_block_size")
    if raw_wbs is None:
        return 0, 0
    return _validate_fp8_block_size_pair(raw_wbs, "quantization_config")


def _validate_fp8_scale_shape(shape, out_n, in_k, *, block_size_n=0, block_size_k=0, group_size=0, key_name=""):
    """Validate 2D FP8 weight scale tensor shape (1:1 mirror of classifyFp8Scale2d)."""
    if block_size_n > 0 or block_size_k > 0:
        if (
            type(block_size_n) is not int
            or type(block_size_k) is not int
            or not (1 <= block_size_n <= _FP8_MAX_BLOCK_SIZE)
            or not (1 <= block_size_k <= _FP8_MAX_BLOCK_SIZE)
        ):
            raise ValueError(
                f"QuantFuncH3VAE: invalid FP8 block_size ({block_size_n!r}, {block_size_k!r}) for {key_name!r}"
            )
        exp = ((out_n + block_size_n - 1) // block_size_n, (in_k + block_size_k - 1) // block_size_k)
        if shape != exp:
            raise ValueError(
                f"QuantFuncH3VAE: FP8 scale {key_name!r} shape {shape!r} != expected {exp!r} "
                f"for weight_block_size=[{block_size_n}, {block_size_k}]"
            )
        return
    if group_size > 0:
        if type(group_size) is not int or not (1 <= group_size <= _FP8_MAX_BLOCK_SIZE):
            raise ValueError(f"QuantFuncH3VAE: invalid FP8 group_size {group_size!r} for {key_name!r}")
        exp_k = (out_n, (in_k + group_size - 1) // group_size)
        exp_2d = ((out_n + group_size - 1) // group_size, (in_k + group_size - 1) // group_size)
        if shape not in (exp_k, exp_2d):
            raise ValueError(
                f"QuantFuncH3VAE: FP8 scale {key_name!r} shape {shape!r} != expected {exp_k!r} or {exp_2d!r} "
                f"for group_size={group_size}"
            )
        return
    # Implicit layout classification: Scalar, PerRow, PerCol, PerKGroup, Block2D.
    if shape in ((), (1,), (1, 1), (out_n,), (out_n, 1), (1, in_k)):
        return
    if len(shape) == 2:
        sn, sk = shape
        if sn == out_n and sk > 1 and in_k % sk == 0 and 1 <= (in_k // sk) <= _FP8_MAX_BLOCK_SIZE:
            return
        if (
            sn > 1
            and sk > 1
            and out_n % sn == 0
            and in_k % sk == 0
            and 1 <= (out_n // sn) <= _FP8_MAX_BLOCK_SIZE
            and 1 <= (in_k // sk) <= _FP8_MAX_BLOCK_SIZE
        ):
            return
    raise ValueError(
        f"QuantFuncH3VAE: invalid FP8 scale shape {shape!r} for {key_name!r} (weight ({out_n}, {in_k}))"
    )


def _parse_quant_descriptor(
    raw_obj, layer_name, in_features=None, *, allow_4bit=False, allow_fp8=False, weight_is_packed=True
):
    if not isinstance(raw_obj, dict):
        raise ValueError(
            f"QuantFuncH3VAE: quantization config for {layer_name!r} must be a JSON object"
        )
    fmt = raw_obj.get("format")
    fmt_hash = hashlib.sha256(fmt.encode("utf-8")).hexdigest() if isinstance(fmt, str) else ""
    is_4bit_fmt = bool(allow_4bit and fmt_hash in _SUPPORTED_4BIT_QUANT_FORMAT_HASHES)
    is_fp8_fmt = bool(allow_fp8 and isinstance(fmt, str) and fmt in _FP8_QUANT_FORMATS)
    if fmt not in _SUPPORTED_QUANT_FORMATS and not is_4bit_fmt and not is_fp8_fmt:
        raise ValueError(
            f"QuantFuncH3VAE: unsupported quantization format {fmt!r} on {layer_name!r} "
            f"(supported: {sorted(_SUPPORTED_QUANT_FORMATS)})"
        )
    if is_fp8_fmt:
        if weight_is_packed:
            raise ValueError(
                f"QuantFuncH3VAE: FP8 format {fmt!r} cannot be applied to packed weight on {layer_name!r}"
            )
        convrot = raw_obj.get("convrot", False)
        if not isinstance(convrot, bool) or convrot:
            raise ValueError(
                f"QuantFuncH3VAE: FP8 format {fmt!r} does not support convrot={convrot!r} on {layer_name!r}"
            )
        bn, bk, fp8_gs = 0, 0, 0
        raw_wbs = raw_obj.get("weight_block_size")
        if raw_wbs is not None:
            bn, bk = _validate_fp8_block_size_pair(raw_wbs, layer_name)
        raw_gs = raw_obj.get("group_size")
        if raw_gs is not None:
            if type(raw_gs) is not int or not (1 <= raw_gs <= _FP8_MAX_BLOCK_SIZE):
                raise ValueError(
                    f"QuantFuncH3VAE: invalid FP8 group_size {raw_gs!r} on {layer_name!r}"
                )
            fp8_gs = raw_gs
        return {
            "format": fmt,
            "is_fp8": True,
            "convrot": False,
            "convrot_groupsize": 0,
            "block_size_n": bn,
            "block_size_k": bk,
            "group_size": fp8_gs,
        }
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
        is_fp8=False,
        sealed_arch_hint=None,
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
        self.is_fp8 = bool(is_fp8)
        self.sealed_arch_hint = sealed_arch_hint

    @property
    def requires_native(self):
        return bool(self.is_sealed or self.is_4bit or self.is_fp8 or self.arch == "crisp")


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


def _get_cached_h3_vae_spec(ckey, *, require_validated_scales, path_s):
    with _H3_VAE_SPEC_CACHE_LOCK:
        entry = _H3_VAE_SPEC_CACHE.get(ckey)
        if entry is None:
            return None
        spec_tpl, cached_validated, _est_bytes = entry
        if require_validated_scales and not cached_validated:
            return None
        _H3_VAE_SPEC_CACHE.move_to_end(ckey)
        cloned = copy.deepcopy(spec_tpl)
    cloned.path = path_s
    return cloned


def _put_cached_h3_vae_spec(ckey, spec, *, validated_scales):
    cloned = copy.deepcopy(spec)
    est_bytes = qfe.estimate_python_object_bytes(cloned) if qfe is not None else 0
    if est_bytes <= 0 or est_bytes > _H3_VAE_SPEC_CACHE_MAX_BYTES:
        return
    with _H3_VAE_SPEC_CACHE_LOCK:
        old = _H3_VAE_SPEC_CACHE.pop(ckey, None)
        if old is not None:
            _H3_VAE_SPEC_CACHE_STATE.cur_bytes = max(0, _H3_VAE_SPEC_CACHE_STATE.cur_bytes - old[2])
            if old[1] and not validated_scales:
                validated_scales = True
                cloned = old[0]
                est_bytes = old[2]
        while _H3_VAE_SPEC_CACHE and (
            len(_H3_VAE_SPEC_CACHE) >= _H3_VAE_SPEC_CACHE_MAX_ENTRIES
            or _H3_VAE_SPEC_CACHE_STATE.cur_bytes + est_bytes > _H3_VAE_SPEC_CACHE_MAX_BYTES
        ):
            _, evicted = _H3_VAE_SPEC_CACHE.popitem(last=False)
            _H3_VAE_SPEC_CACHE_STATE.cur_bytes = max(0, _H3_VAE_SPEC_CACHE_STATE.cur_bytes - evicted[2])
        if _H3_VAE_SPEC_CACHE_STATE.cur_bytes + est_bytes <= _H3_VAE_SPEC_CACHE_MAX_BYTES:
            _H3_VAE_SPEC_CACHE[ckey] = (cloned, bool(validated_scales), est_bytes)
            _H3_VAE_SPEC_CACHE_STATE.cur_bytes += est_bytes


def detect_h3_vae_checkpoint(path, *, validate_scales=True, _parsed_fd=None):
    """Detect and fail-closed validate a MiniMax-H3 VAE checkpoint (S1-S7) on a single FD."""
    path_s = os.fspath(path)
    pre_key = _parsed_fd[4] if (_parsed_fd is not None and len(_parsed_fd) >= 6) else _h3_spec_cache_key(path_s)
    if pre_key is not None:
        cached = _get_cached_h3_vae_spec(
            pre_key, require_validated_scales=bool(validate_scales), path_s=path_s
        )
        if cached is not None:
            return cached
    if _parsed_fd is not None:
        fh, data_start, tensors, metadata, parsed_pre_key, fstat_ok = _parsed_fd
        spec = _detect_h3_vae_from_parsed(
            path_s,
            fh=fh,
            data_start=data_start,
            tensors=tensors,
            metadata=metadata,
            defaults=_minimax_h3_defaults(),
            validate_scales=bool(validate_scales),
        )
        eff_key = parsed_pre_key if parsed_pre_key is not None else pre_key
        if eff_key is not None and fstat_ok:
            try:
                fst_post = os.fstat(fh.fileno())
                if (
                    int(fst_post.st_ino) != 0
                    and _h3_stat4(fst_post) == eff_key[1]
                    and _h3_spec_cache_key(path_s) == eff_key
                ):
                    _put_cached_h3_vae_spec(eff_key, spec, validated_scales=bool(validate_scales))
            except (AttributeError, OSError, ValueError):
                pass
        return copy.deepcopy(spec)
    spec, fstat_ok = _detect_h3_vae_checkpoint_uncached(
        path_s, validate_scales=bool(validate_scales), pre_key=pre_key
    )
    if pre_key is not None and fstat_ok and _h3_spec_cache_key(path_s) == pre_key:
        _put_cached_h3_vae_spec(pre_key, spec, validated_scales=bool(validate_scales))
    return copy.deepcopy(spec)


def _detect_h3_vae_checkpoint_uncached(path, *, validate_scales=True, pre_key=None):
    defaults = _minimax_h3_defaults()

    with _open_validated_safetensors_fd(path) as (fh, file_size):
        fstat_ok = False
        fst_pre = None
        if pre_key is not None:
            try:
                fst_pre = os.fstat(fh.fileno())
                if int(fst_pre.st_ino) != 0 and _h3_stat4(fst_pre) == pre_key[1]:
                    fstat_ok = True
            except (AttributeError, OSError, ValueError):
                fstat_ok = False
        tensors, metadata, data_start, _file_size = _parse_safetensors_header_from_fh(
            fh, file_size, path=os.fspath(path)
        )
        spec = _detect_h3_vae_from_parsed(
            path,
            fh=fh,
            data_start=data_start,
            tensors=tensors,
            metadata=metadata,
            defaults=defaults,
            validate_scales=validate_scales,
        )
        if fstat_ok and fst_pre is not None:
            try:
                fst_post = os.fstat(fh.fileno())
                fstat_ok = int(fst_post.st_ino) != 0 and _h3_stat4(fst_post) == pre_key[1]
            except (AttributeError, OSError, ValueError):
                fstat_ok = False
        return spec, fstat_ok


def _detect_h3_vae_from_parsed(
    path,
    *,
    fh,
    data_start,
    tensors,
    metadata,
    defaults,
    validate_scales=True,
):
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

    # Sealed 4-bit MiniMax-H3 Video/Image VAE (decoder keys renamed/sealed, 5D encoder plaintext).
    # Never let sealed-header detection preempt a Crisp signature (force fail-closed Crisp validation!).
    if _is_sealed_h3_video_vae_header(metadata, tensors) and not _has_crisp_vae_signature(metadata, tensors):
        for k in tensors:
            if k.startswith("encoder."):
                _require_float_tensor(tensors, k)
        conv_out_shape = tensors["encoder.conv_out.weight"]["shape"]
        latent_channels = int(conv_out_shape[0]) // 2
        vae_ratio = int(defaults["vae_ratio"])
        vae_ratio_t, sealed_arch_hint = _resolve_sealed_h3_temporal_ratio(
            metadata, default_ratio_t=int(defaults["vae_ratio_t"])
        )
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
                "time_down": (
                    (1,) * len(defaults["ch_mult"])
                    if vae_ratio_t == 1
                    else tuple(defaults["time_down"])
                ),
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
        rope_dim_ratio = (
            0.5
            if (vae_ratio_t == 1 and sealed_arch_hint != "minimax_ph3_image")
            else float(defaults["rope_dim_ratio"])
        )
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
            rope_dim_ratio=rope_dim_ratio,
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
            is_fp8=False,
            sealed_arch_hint=sealed_arch_hint,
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
        _check_json_depth(qmeta, _MAX_QUANT_CONFIG_DEPTH, context="_quantization_metadata")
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

    if _has_crisp_vae_signature(metadata, tensors):
        _validate_crisp_vae_checkpoint(
            metadata,
            tensors,
            dec_prefix,
            raw_arch,
            num_layers,
            dim,
            ffn_dim,
            latent_channels,
            out_channels,
            vae_ratio,
            vae_ratio_t,
            pqc_info,
            has_encoder,
            qc_prefix,
        )
        arch = "crisp"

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
        _check_json_depth(cq_obj, _MAX_QUANT_CONFIG_DEPTH, context=f".comfy_quant ({k})")
        layer_base = k[: -len(".comfy_quant")]
        _wk, _wsuf, w_info, w_packed = _find_h3_linear_weight(tensors, layer_base)
        in_f = (
            int(w_info["shape"][1]) * (2 if w_packed else 1)
            if (w_info is not None and len(w_info["shape"]) == 2)
            else None
        )
        comfy_quant_map[layer_base] = _parse_quant_descriptor(
            cq_obj, layer_base, in_features=in_f, allow_4bit=True, allow_fp8=True, weight_is_packed=w_packed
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
            desc, layer_base, in_features=in_f, allow_4bit=True, allow_fp8=True, weight_is_packed=w_packed
        )

    global_fp8_bn, global_fp8_bk = _parse_global_fp8_quant_config(metadata)

    # Validate every block's dense vectors, biases, and linear weights/scales.
    layer_quants = {}
    any_int8 = False
    any_4bit = False
    any_fp8 = False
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
                    if qdesc.get("is_fp8"):
                        raise ValueError(
                            f"QuantFuncH3VAE: packed 4-bit weight {wk!r} cannot use FP8 quantization metadata"
                        )
                    qdesc = _parse_quant_descriptor(
                        qdesc, layer_base, in_features=exp_in, allow_4bit=True, weight_is_packed=True
                    )
                    any_convrot = True
                    if detected_gs == 0:
                        detected_gs = qdesc["convrot_groupsize"]
                layer_quants[layer_base] = qdesc
            elif w_dtype == "F8_E4M3":
                if wsuf != ".weight" or w_info["shape"] != (exp_out, exp_in):
                    raise ValueError(
                        f"QuantFuncH3VAE: FP8 weight {wk!r} shape {w_info['shape']!r} != ({exp_out}, {exp_in})"
                    )
                qdesc = comfy_quant_map.get(layer_base) or v2_quant_map.get(layer_base)
                if qdesc is not None and not qdesc.get("is_fp8"):
                    raise ValueError(
                        f"QuantFuncH3VAE: FP8 weight {wk!r} cannot use non-FP8 quantization metadata "
                        f"{qdesc.get('format')!r}"
                    )
                bn = int(qdesc.get("block_size_n", 0)) if qdesc is not None else 0
                bk = int(qdesc.get("block_size_k", 0)) if qdesc is not None else 0
                gs_fp8 = int(qdesc.get("group_size", 0)) if qdesc is not None else 0
                if bn == 0 and bk == 0 and global_fp8_bn > 0 and global_fp8_bk > 0:
                    bn, bk = global_fp8_bn, global_fp8_bk
                fp8_scales = _find_h3_fp8_scales(tensors, layer_base)
                if not fp8_scales and (bn > 0 or bk > 0 or gs_fp8 > 0):
                    raise ValueError(
                        f"QuantFuncH3VAE: FP8 weight {wk!r} specifies block/group size without a scale tensor"
                    )
                for sk, s_info in fp8_scales:
                    if s_info["dtype"] not in _FP8_SCALE_DTYPES:
                        raise ValueError(
                            f"QuantFuncH3VAE: FP8 scale {sk!r} has unsupported dtype {s_info['dtype']!r}"
                        )
                    _validate_fp8_scale_shape(
                        s_info["shape"],
                        exp_out,
                        exp_in,
                        block_size_n=bn,
                        block_size_k=bk,
                        group_size=gs_fp8,
                        key_name=sk,
                    )
                    if validate_scales:
                        raw_s = _read_tensor_bytes(fh, data_start, s_info)
                        _decode_scale_tensor_from_bytes(raw_s, s_info["dtype"], s_info["shape"], sk)
                any_fp8 = True
                layer_quants[layer_base] = (
                    qdesc
                    if qdesc is not None
                    else {
                        "format": "float8_e4m3fn",
                        "is_fp8": True,
                        "convrot": False,
                        "convrot_groupsize": 0,
                        "block_size_n": bn,
                        "block_size_k": bk,
                        "group_size": gs_fp8,
                    }
                )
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
                    if qdesc.get("is_fp8"):
                        raise ValueError(
                            f"QuantFuncH3VAE: I8 weight {wk!r} cannot use FP8 quantization metadata"
                        )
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
    elif any_fp8 and not any_int8:
        quant = "fp8"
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
        is_fp8=any_fp8,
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
