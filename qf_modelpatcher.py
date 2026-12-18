"""qf_native.qf_modelpatcher -- family-agnostic ComfyUI ModelPatcher substrate for QuantFunc PC Engine.

Drives the 25-symbol qf_* C-API directly from QFModelPatcher:
  - loaded_size()      -> super().loaded_size() + qf_xfm_resident_vram_bytes
  - memory_required()  -> comfy-side bytes + qf_xfm_vram_need_bytes (or cold qf_xfm_estimate_vram)
  - partially_unload() -> qf_xfm_unload_vram + super().partially_unload
  - detach(unpatch_all=True) -> qf_xfm_unload_vram(UINT64_MAX) + super().detach
"""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import hashlib
import inspect
import itertools
import json
import math
import os
import struct
import sys
import threading
import time
from typing import NamedTuple
import weakref

import torch
import comfy.conds
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.patcher_extension

from . import qf_engine as qfe
from . import qf_sol


_QF_SAMPLING_GEOMETRY = ContextVar("quantfunc_sampling_geometry", default=None)
_QF_RUN_COUNTER = itertools.count(1)
_QF_RUN_ID = ContextVar("quantfunc_run_id", default=None)
_QF_ENGINE_CACHE_ACQUISITION = ContextVar("quantfunc_engine_cache_acquisition", default=None)
LOADER_SIG = ContextVar("quantfunc_loader_sig", default=None)
LOADER_API_KEY = ContextVar("quantfunc_loader_api_key", default=None)
LOADER_PARALLEL_CONFIG = ContextVar("quantfunc_loader_parallel_config", default=None)


def _resolve_parallel_for_build(parallel_config, create_extra):
    """Normalize parallel_config and merge non-empty engine 'parallel' spec into create_cfg."""
    if parallel_config is None:
        return None, create_extra
    from . import qf_multigpu as _qfmg  # noqa: PLC0415

    ver_fn = getattr(qfe, "_detect_engine_version", None)
    lib = getattr(qfe, "_LIB", None)
    eng_ver = ver_fn(lib) if (lib is not None and callable(ver_fn)) else None
    _, default_dev_id = current_torch_device()
    primary_dev, merged = _qfmg.inject_parallel_into_create_config(
        create_extra,
        parallel_config,
        role="transformer",
        engine_version=eng_ver,
        default_device_id=default_dev_id,
    )
    has_devs = isinstance(parallel_config, dict) and bool(parallel_config.get("devices"))
    has_explicit_primary = (
        isinstance(parallel_config, dict)
        and parallel_config.get("primary_device") is not None
    )
    return (primary_dev if (has_devs or has_explicit_primary or "parallel" in merged) else None), merged

# Symbolic kNoCtxKey: 0 disables engine step caches safely when ComfyUI provides no uuid.
_KNO_CTX_KEY = 0

# Default session quality ratio for video and Krea-2 families when quality_enhance=False.
_CAT_KEEP_DEFAULT = 0.80

# Default session quality ratio for image families (single-cond T2I, B=1, no refs) when quality_enhance=False.
_CAT_KEEP_IMAGE = 0.85

# ComfyUI CFGGuider.outer_sample positional index for latent_shapes.
_OUTER_SAMPLE_LATENT_SHAPES_ARG = 8

# Bounded wait (seconds) before retrying session_begin when a previous session is draining.
_BUSY_BEGIN_RETRY_S = 2.0

# Bounded wait (seconds) before retrying session_end when swapping LoRAs after an interrupted run.
_LORA_DRAIN_RETRY_S = 2.0

# Minimum excess PyTorch CUDA caching-allocator reserve before proactive soft_empty_cache() at session begin.
_TORCH_CACHE_SOFT_EMPTY_MIN_BYTES = 256 << 20

# Minimum resident native VRAM before a large partial-unload request escalates to clean full eviction.
_PARTIAL_UNLOAD_FULL_EVICT_MIN_BYTES = 64 << 20

# Fraction of resident native VRAM requested in partially_unload above which an idle model unloads cleanly in full.
_PARTIAL_UNLOAD_FULL_EVICT_FRAC = 0.25

# Upper bound on safetensors JSON header read at trust boundary.
_ST_HEADER_MAX_BYTES = 64 * 1024 * 1024

# Tensor rank of 4-D [B, C, H, W] reference latents passed to qf_xfm_step_refs.
_STEP_REF_LATENT_NDIM = 4


def read_safetensors_header(path, tag, max_bytes=None):
    """Read and validate a safetensors JSON header dict; returns {} for absent or 0-length stub files."""
    limit = _ST_HEADER_MAX_BYTES if max_bytes is None else int(max_bytes)
    prefix_size = struct.calcsize("<Q")
    try:
        with open(path, "rb") as fh:
            len_buf = fh.read(prefix_size)
            if len(len_buf) != prefix_size:
                return {}
            hdr_len = struct.unpack("<Q", len_buf)[0]
            if hdr_len == 0:
                return {}
            if hdr_len > limit:
                raise RuntimeError(
                    f"qf_native {tag}: safetensors header exceeds limit ({hdr_len} bytes): {path}")
            raw = fh.read(hdr_len)
            if len(raw) != hdr_len:
                raise RuntimeError(f"qf_native {tag}: truncated safetensors header: {path}")
    except OSError:
        return {}
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"qf_native {tag}: invalid safetensors header JSON in {path}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise RuntimeError(f"qf_native {tag}: safetensors header must be a JSON object: {path}")
    return hdr


def validate_shape_dims(shape, expected_ndim, label, path=""):
    """Validate a safetensors tensor shape list has expected rank and strict non-bool int dims."""
    where = f" in {path}" if path else ""
    if not isinstance(shape, list) or len(shape) != expected_ndim:
        raise RuntimeError(f"qf_native {label}: shape must have {expected_ndim} dims (got {shape!r}){where}")
    dims = []
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise RuntimeError(
                f"qf_native {label}: shape entry {d!r} must be a non-negative strict int{where}")
        dims.append(d)
    return dims


_DEFAULT_STRIP_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
)
_FAMILY_MANIFEST_CACHE = {}


def strip_tensor_prefix(key, prefixes=_DEFAULT_STRIP_PREFIXES):
    """Strip the first matching wrapper prefix from a safetensors tensor key."""
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def default_bundle_dir(config_reldir):
    """Resolve a family's shipped config bundle directory relative to the plugin root."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), config_reldir)


def load_family_manifest(family, config_reldir, bundle_dir=None, *, filename="qf_native.json", label="manifest"):
    """Load and mtime-cache a family JSON manifest or config object from a bundle directory."""
    base = (
        bundle_dir
        if (bundle_dir and os.path.isfile(os.path.join(bundle_dir, filename)))
        else default_bundle_dir(config_reldir)
    )
    mf_path = os.path.abspath(os.path.join(base, filename))
    if not os.path.isfile(mf_path):
        raise RuntimeError(f"qf_native {family}: {label} missing: {mf_path}")
    mtime = os.path.getmtime(mf_path)
    cached = _FAMILY_MANIFEST_CACHE.get(mf_path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    with open(mf_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise RuntimeError(f"qf_native {family}: {label} must be a JSON object: {mf_path}")
    _FAMILY_MANIFEST_CACHE[mf_path] = (mtime, doc)
    return doc


def anchor_groups_from_manifest(manifest, default_hints):
    """Normalize `all_tensor_hints` from a family manifest into a tuple of alternative-prefix tuples."""
    raw = manifest.get("all_tensor_hints") if isinstance(manifest, dict) else None
    if isinstance(raw, list) and raw:
        groups = []
        for entry in raw:
            if isinstance(entry, str):
                groups.append((entry,))
            elif isinstance(entry, list) and entry:
                groups.append(tuple(str(x) for x in entry))
        if groups:
            return tuple(groups)
    return default_hints


def validate_ref_latents_method(method, valid_methods, tag, *, default=None, strict_str=False):
    """Validate and canonicalize a ComfyUI `reference_latents_method` option."""
    if method is None:
        return default
    if strict_str:
        if not isinstance(method, str):
            raise RuntimeError(
                f"qf_native {tag}: reference_latents_method must be a string (got {method!r})"
            )
        m = method.strip()
    else:
        m = str(method)
    if m not in valid_methods:
        raise RuntimeError(
            f"qf_native {tag}: unsupported reference_latents_method={method!r}; "
            f"expected one of {valid_methods}"
        )
    return m


def slice_row_1d_or_2d(tensor, row_idx, expected_text_len, max_bias_len, tag, label="context_attention_bias"):
    """Validate a 1-D or 2-D conditioning bias/mask tensor and slice the target batch row."""
    if not torch.is_tensor(tensor):
        raise RuntimeError(
            f"qf_native {tag}: {label} must be a Tensor (got {type(tensor).__name__})"
        )
    if tensor.ndim == 1:
        row = tensor
    elif tensor.ndim == 2:
        n_rows = int(tensor.shape[0])
        if n_rows < 1:
            raise RuntimeError(
                f"qf_native {tag}: {label} batch dim must be >= 1 (got {tuple(tensor.shape)})"
            )
        if n_rows > 1:
            if row_idx < 0 or row_idx >= n_rows:
                raise RuntimeError(
                    f"qf_native {tag}: {label} row_idx={row_idx} out of bounds for "
                    f"shape={tuple(tensor.shape)}"
                )
            row = tensor[row_idx]
        else:
            row = tensor[0]
    else:
        raise RuntimeError(
            f"qf_native {tag}: {label} must be 1-D or 2-D (got {tuple(tensor.shape)})"
        )
    seq_len = int(row.shape[0])
    if seq_len < 1 or seq_len > int(max_bias_len):
        raise RuntimeError(
            f"qf_native {tag}: {label} length {seq_len} out of range [1, {int(max_bias_len)}]"
        )
    if expected_text_len is not None and seq_len != int(expected_text_len):
        raise RuntimeError(
            f"qf_native {tag}: {label} length {seq_len} != cross_attn length {int(expected_text_len)}"
        )
    return row


def bias_row_to_f32_list_and_digest(
    bias_tensor,
    row_idx,
    expected_text_len,
    max_bias_len,
    tag,
    *,
    require_float=True,
    skip_all_zero=False,
):
    """Validate a 1-D/2-D context_attention_bias row and return (f32_list, sha256_digest)."""
    row = slice_row_1d_or_2d(
        bias_tensor, row_idx, expected_text_len, max_bias_len, tag, "context_attention_bias"
    )
    if row.dtype == torch.bool or (require_float and not row.is_floating_point()):
        msg = (
            f"qf_native {tag}: context_attention_bias must be a non-bool float tensor (got {row.dtype})"
            if require_float
            else f"qf_native {tag}: context_attention_bias tensor must not have bool dtype"
        )
        raise RuntimeError(msg)
    row_cpu = row.detach().to(device="cpu").contiguous()
    if row_cpu.is_floating_point():
        if not bool(torch.isfinite(row_cpu).all().item()):
            raise RuntimeError(f"qf_native {tag}: context_attention_bias contains non-finite values")
        f32_max = torch.finfo(torch.float32).max
        if bool((row_cpu.abs() > f32_max).any().item()):
            raise RuntimeError(f"qf_native {tag}: context_attention_bias exceeds float32 finite range")
    f32_cpu = row_cpu.to(dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(f32_cpu).all().item()):
        raise RuntimeError(f"qf_native {tag}: context_attention_bias contains non-finite float32 values")
    if skip_all_zero and bool((f32_cpu == 0.0).all().item()):
        return None, None
    vals = [0.0 if float(v) == 0.0 else float(v) for v in f32_cpu.tolist()]
    digest = hashlib.sha256(f32_cpu.numpy().tobytes()).digest()
    return vals, digest

_ABSENT = object()
_log = qfe.logger(__name__)

LORA_HELP_URL = "https://www.quantfunc.com/docs/lora"
NATIVE_LORA_NODE = "QuantFunc Native LoRA"
QF_LORA_STACK_ATTR = "_qf_lora_stack"
QF_LORA_REBUILD_ATTR = "_qf_rebuild"
_PREPARE_SAMPLING_WRAPPER_KEY = "quantfunc.prepare_sampling_evict"


class _EngineCacheAcquisition:
    """Atomic cache lookup/publication transaction for one lazy consumer."""

    def __init__(self, consumer):
        self.consumer = consumer
        self._pin_rollbacks = []

    def register_pin(self, rollback):
        self._pin_rollbacks.append(rollback)

    def commit(self):
        self._pin_rollbacks.clear()

    def rollback(self):
        callbacks, self._pin_rollbacks = self._pin_rollbacks, []
        for callback in reversed(callbacks):
            try:
                callback()
            except Exception:  # noqa: BLE001
                pass


def _current_engine_cache_acquisition():
    return _QF_ENGINE_CACHE_ACQUISITION.get()


@contextmanager
def _engine_cache_acquisition(consumer):
    current = _QF_ENGINE_CACHE_ACQUISITION.get()
    if current is not None:
        if current.consumer is not consumer:
            raise RuntimeError("nested QuantFunc cache acquisition changed consumer identity")
        yield current
        return
    acquisition = _EngineCacheAcquisition(consumer)
    token = _QF_ENGINE_CACHE_ACQUISITION.set(acquisition)
    try:
        yield acquisition
    except BaseException:
        acquisition.rollback()
        raise
    else:
        acquisition.commit()
    finally:
        _QF_ENGINE_CACHE_ACQUISITION.reset(token)


def _qf_dtype(torch_dtype):
    return {torch.float32: qfe.QF_DTYPE_FP32, torch.float16: qfe.QF_DTYPE_FP16,
            torch.bfloat16: qfe.QF_DTYPE_BF16}[torch_dtype]


def _normalize_cuda_device(dev_or_none):
    if dev_or_none is None or isinstance(dev_or_none, bool):
        return None
    if isinstance(dev_or_none, int):
        return dev_or_none if dev_or_none >= 0 else None
    return dev_or_none if getattr(dev_or_none, "type", None) == "cuda" else None


def _resolve_producer_stream_ptr(dev_or_none=None):
    """Return active CUDA stream handle (0x1 legacy sentinel for default stream), or 0 without CUDA."""
    _torch = globals().get("torch")
    if _torch is None or not _torch.cuda.is_available():
        return 0
    _dev = _normalize_cuda_device(dev_or_none)
    _cs = _torch.cuda.current_stream(_dev) if _dev is not None else _torch.cuda.current_stream()
    raw = int(getattr(_cs, "cuda_stream", 0) or 0)
    return raw if raw != 0 else 1


def _maybe_soft_empty_torch_cache(dev_or_none=None):
    """Release excess PyTorch CUDA caching-allocator headroom before opening a native session."""
    _torch = globals().get("torch")
    if _torch is None or not _torch.cuda.is_available():
        return False
    _dev = _normalize_cuda_device(dev_or_none)
    try:
        reserved = int(_torch.cuda.memory_reserved(_dev) if _dev is not None else _torch.cuda.memory_reserved())
        allocated = int(_torch.cuda.memory_allocated(_dev) if _dev is not None else _torch.cuda.memory_allocated())
    except Exception:  # noqa: BLE001
        return False
    if (reserved - allocated) < _TORCH_CACHE_SOFT_EMPTY_MIN_BYTES:
        return False
    _mm = getattr(globals().get("comfy"), "model_management", None)
    _fn = getattr(_mm, "soft_empty_cache", None)
    if not callable(_fn):
        return False
    try:
        _fn()
    except Exception:  # noqa: BLE001
        return False
    return True


def _interrupt_poll_end_session_on_raise(qf):
    """Poll ComfyUI interrupt; close open session on ANY BaseException before re-raising."""
    try:
        comfy.model_management.throw_exception_if_processing_interrupted()
    except BaseException:
        qf.end_session_if_open()
        raise


class _CtxKeyAssigner:
    """Assigns each conditioning group a stable per-generation symbolic key from ComfyUI's uuid."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._uuid_to_key = {}

    def key(self, cond_uuid):
        if cond_uuid is None:
            return _KNO_CTX_KEY
        k = self._uuid_to_key.get(cond_uuid)
        if k is None:
            k = len(self._uuid_to_key) + 1
            self._uuid_to_key[cond_uuid] = k
        return k


class _QFStub(torch.nn.Module):
    """Zero-byte stand-in for BaseModel.diffusion_model; fails loud if ever called directly."""

    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.dtype = dtype

    def arm_concat_shape(self, in_channels):
        pe = torch.nn.Module()
        pe.weight = torch.nn.Parameter(
            torch.empty(1, int(in_channels), 0, 0, 0, dtype=self.dtype), requires_grad=False)
        self.patch_embedding = pe

    def forward(self, *a, **k):
        raise RuntimeError(
            "QF stub diffusion_model must never be called - _apply_model is overridden; "
            "a ComfyUI upgrade may have changed the apply-model dispatch")


def current_torch_device():
    """Capture one Comfy device for both the logical model and engine cache key."""
    device = comfy.model_management.get_torch_device()
    return device, int(getattr(device, "index", 0) or 0)


def make_engine_factory(get_engine_fn, bind_pipeline_model):
    """Weakref-backed deferred factory so model<->engine cycles never occur."""
    engine_models = []

    def bind_models(ckey):
        for wr in engine_models:
            m = wr()
            if m is not None:
                bind_pipeline_model(ckey, m)

    def factory():
        eng, ckey = get_engine_fn()
        bind_models(ckey)
        return eng, ckey

    def register_model(m):
        engine_models.append(weakref.ref(m))

    factory._bind_models = bind_models
    return factory, register_model


class _AVPackedMeta(NamedTuple):
    nested: bool
    orig_x: object
    orig_video: object
    orig_audio: object
    targets_per_group: int


@qfe.console_safe_methods
class QFSessionModelMixin:
    """Shared session dials, VRAM ledger, and qf_xfm_step* dispatch across all 13 model families."""

    _step_cache = 0.0
    _block_cache = 0.0
    _cond_select_options = None
    _loader_refs_speedup = False
    _SUPPORTS_COND_SELECT = False
    _SUPPORTS_AUDIO_COND_SELECT = False
    _COND_SELECT_VIDEO_SCHEDULE = False
    _stage_last_sigma = None
    _SCRATCH_ATTRS = ("_out", "_out_video", "_out_audio")
    _ENGINE_IGNORED_COND_KEYS = ()
    _TAG = ""
    _REFUSED_HINT = ""
    _ENGINE_HAS_DEFAULT_REFINE = False
    _qf_supports_rank_local = True

    def _init_session_state(self, engine, *, arm_concat_channels=None):
        self.diffusion_model = _QFStub()
        if arm_concat_channels is not None:
            self.diffusion_model.arm_concat_shape(int(arm_concat_channels))
        self._qf = engine
        self._num_steps = 0
        self._stage_last_sigma = None
        self._step_i = 0
        self._sess_denoise = 0
        self._ctx_key_assigner = _CtxKeyAssigner()
        self._out = None
        self._qf_conds_done = False
        self._qf_conds_run_id = None
        self._qf_conds_noise_ref = None
        self._sched_cache_key = None
        self._sched_cache_vals = None
        self._sched_src_ref = None
        self._qf_rank_pin = None
        self._qf_target_device_id = None
        self._qf_parallel_cfg = None
        self._qf_refine_steps = None
        self._qf_refine_step_pct = None
        self._qf_refine_step_anchor = None
        self._qf_sess_t0 = None
        self._reset_run_cond_state()

    def set_parallel_config(self, parallel_config):
        """Attach normalized QF_PARALLEL_CONFIG dictionary (pure-wire socket or None)."""
        if parallel_config is None:
            self._qf_parallel_cfg = None
            return
        if not isinstance(parallel_config, dict):
            raise TypeError(f"parallel_config must be a dict or None, got {type(parallel_config).__name__}")
        self._qf_parallel_cfg = dict(parallel_config)

    def _parallel_devices(self):
        cfg = getattr(self, "_qf_parallel_cfg", None)
        if not isinstance(cfg, dict):
            return []
        devs = cfg.get("devices") or []
        return [int(d) for d in devs if isinstance(d, int) and not isinstance(d, bool)]

    def _parallel_strategy(self):
        cfg = getattr(self, "_qf_parallel_cfg", None)
        if not isinstance(cfg, dict):
            return ""
        return str(cfg.get("strategy") or "").strip().lower()

    def _can_cfg_parallel_b2(self, batch, sig_vals, *, symmetric=True):
        """True only for symmetric B=2 CfgParallel/HybridCfgSp; asymmetric branches fall back to B=1."""
        if batch != 2 or not symmetric:
            return False
        if self._parallel_strategy() not in ("cfg_parallel", "hybrid_cfg_sp"):
            return False
        if len(self._parallel_devices()) < 2:
            return False
        return len(sig_vals) < 2 or abs(float(sig_vals[0]) - float(sig_vals[1])) <= 1e-6

    def set_refine_options(self, refine_steps=None, refine_step_pct=None, refine_step_anchor=None):
        """Configure step-level precision refine options."""
        norm = qfe.normalize_refine_options(
            {
                "refine_steps": refine_steps,
                "refine_step_pct": refine_step_pct,
                "refine_step_anchor": refine_step_anchor,
            }
        )
        self._qf_refine_steps = norm.get("refine_steps")
        self._qf_refine_step_pct = norm.get("refine_step_pct")
        self._qf_refine_step_anchor = norm.get("refine_step_anchor")

    def _effective_refine_opts(self, total_steps=None):
        explicit_steps = getattr(self, "_qf_refine_steps", None)
        explicit_pct = getattr(self, "_qf_refine_step_pct", None)
        explicit_anc = getattr(self, "_qf_refine_step_anchor", None)
        raw_env_pct = os.environ.get("QF_REFINE_STEP_PCT", "").strip()
        raw_env_anc = os.environ.get("QF_REFINE_STEP_ANCHOR", "").strip()
        anc = explicit_anc if explicit_anc is not None else (raw_env_anc or None)
        qf_eng = getattr(self, "_qf", None)
        lib = getattr(qf_eng, "lib", None) if qf_eng is not None else None
        is_real_or_ver = qfe.is_real_or_versioned_engine_lib(lib)

        if explicit_steps is not None:
            norm = qfe.normalize_refine_options(
                {
                    "refine_steps": explicit_steps,
                    "refine_step_anchor": anc,
                }
            )
            eff_steps = norm["refine_steps"]
            if eff_steps == 0:
                needs_zero_suppress = bool(getattr(self, "_ENGINE_HAS_DEFAULT_REFINE", False)) or bool(raw_env_pct)
                if not needs_zero_suppress:
                    return {}
                if not is_real_or_ver or qfe.engine_supports_v028(lib):
                    return {"refine_step_pct": 0.0}
                return {}
            if is_real_or_ver:
                qfe.assert_engine_supports_v028(lib, "step-level precision refinement")
            ts = total_steps
            if ts is None:
                ns = getattr(self, "_num_steps", None)
                ts = ns if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0 else None
            if ts is None:
                return {}
            out = {
                "refine_step_pct": qfe.refine_steps_to_pct(eff_steps, ts),
                "refine_algo": qfe.DEFAULT_REFINE_ALGO,
            }
            if "refine_step_anchor" in norm:
                out["refine_step_anchor"] = norm["refine_step_anchor"]
            return out

        pct = explicit_pct
        if pct is None and raw_env_pct:
            try:
                pct = float(raw_env_pct)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"CA_OPT_RPCT: invalid QF_REFINE_STEP_PCT={raw_env_pct!r}; expected finite number in [0, 100]"
                ) from exc
        if pct is None and anc is None:
            return {}
        norm = qfe.normalize_refine_options(
            {
                "refine_step_pct": pct,
                "refine_step_anchor": anc,
            }
        )
        eff_pct = norm.get("refine_step_pct")
        if eff_pct == 0.0:
            needs_zero_suppress = bool(getattr(self, "_ENGINE_HAS_DEFAULT_REFINE", False)) or bool(raw_env_pct)
            if not needs_zero_suppress:
                return {}
            if not is_real_or_ver or qfe.engine_supports_v028(lib):
                return {"refine_step_pct": 0.0}
            return {}
        if is_real_or_ver:
            qfe.assert_engine_supports_v028(lib, "step-level precision refinement")
        norm["refine_algo"] = qfe.DEFAULT_REFINE_ALGO
        return norm

    def _clear_schedule_cache(self):
        d = vars(self)
        for attr in ("_sched_cache_key", "_sched_cache_vals", "_sched_src_ref"):
            if attr in d:
                d[attr] = None

    def _reset_run_cond_state(self):
        self._max_ctx_seq = 0
        self._min_ctx_seq = None
        self._stage_last_sigma = None
        self._active_cond_select_options = None
        self._has_active_cond_select = False
        clr = getattr(self, "_clear_schedule_cache", None)
        if callable(clr):
            clr()

    def _resolve_cond_select_options(self, transformer_options=None):
        if isinstance(transformer_options, dict) and "qf_cond_select" in transformer_options:
            return transformer_options.get("qf_cond_select")
        explicit = getattr(self, "_cond_select_options", None)
        if explicit is not None:
            return explicit
        if getattr(self, "_loader_refs_speedup", False) and getattr(self, "_SUPPORTS_COND_SELECT", False):
            from . import qf_cond_select  # noqa: PLC0415

            return qf_cond_select.build_loader_default_attachment(
                is_video_model=bool(getattr(self, "_COND_SELECT_VIDEO_SCHEDULE", False)),
                num_steps=getattr(self, "_num_steps", None),
                last_sigma=getattr(self, "_stage_last_sigma", None),
                supports_audio=bool(getattr(self, "_SUPPORTS_AUDIO_COND_SELECT", False)),
            )
        return None

    def _capture_cond_select_options(self, transformer_options=None):
        resolved = self._resolve_cond_select_options(transformer_options)
        self._active_cond_select_options = resolved
        self._has_active_cond_select = True
        return resolved

    def _effective_cond_select_options(self):
        if getattr(self, "_has_active_cond_select", False):
            return getattr(self, "_active_cond_select_options", None)
        return self._resolve_cond_select_options(None)

    def _begin_extra_conds_guard(self, tag, *, on_close=None, noise=None):
        was_open, ok = self._qf.end_session_if_open()
        self._qf_needs_begin = True
        if on_close is not None:
            on_close(was_open, ok)
        if was_open:
            qfe.info(f"[qf_native] {tag}: closed a pre-existing session at run start "
                     f"(prior run interrupted/uncleaned); end ok={ok}")
        run_id = _QF_RUN_ID.get()
        if run_id is not None:
            fresh = (run_id != getattr(self, "_qf_conds_run_id", None))
            self._qf_conds_run_id = run_id
            if fresh:
                self._qf_conds_noise_ref = None
        elif noise is not None:
            prev_ref = getattr(self, "_qf_conds_noise_ref", None)
            prev = prev_ref() if callable(prev_ref) else None
            fresh = bool(was_open or getattr(self, "_qf_conds_done", False)
                         or (prev_ref is not None and prev is not noise))
            try:
                self._qf_conds_noise_ref = weakref.ref(noise)
            except TypeError:
                self._qf_conds_noise_ref = None
        else:
            fresh = bool(was_open or getattr(self, "_qf_conds_done", False))
        if fresh:
            self._reset_run_cond_state()
        self._qf_conds_done = False
        return fresh

    def _reject_ignored_conds(self, kwargs, tag, hint=""):
        for k in self._ENGINE_IGNORED_COND_KEYS:
            if kwargs.get(k) is not None:
                raise RuntimeError(
                    f"qf_native {tag}: '{k}' conditioning is wired, but the native session "
                    f"cannot consume it - it would be silently ignored, so it is refused. "
                    f"Remove the node feeding '{k}'{hint}.")

    def _ensure_scratch(self, attr, shape, dtype, device):
        buf = getattr(self, attr, None)
        target_shape = tuple(int(d) for d in shape)
        if buf is None or tuple(buf.shape) != target_shape or buf.dtype != dtype or buf.device != device:
            buf = torch.empty(target_shape, dtype=dtype, device=device)
            setattr(self, attr, buf)
        return buf

    def _release_scratch_buffers(self):
        d = vars(self)
        for attr in self._SCRATCH_ATTRS:
            if attr in d:
                setattr(self, attr, None)
        clr = getattr(self, "_clear_schedule_cache", None)
        if callable(clr):
            clr()

    _NON_BF16_STEP_DTYPE = None

    def _step_input_dtype(self, x):
        """Return target step input dtype (bf16 on native-BF16 GPUs, or _NON_BF16_STEP_DTYPE on SM75)."""
        fallback = self._NON_BF16_STEP_DTYPE
        if fallback is None:
            return torch.bfloat16
        qf_obj = getattr(self, "_qf", None)
        lib = getattr(qf_obj, "lib", None)
        if lib is None and qf_obj is not None:
            peek = getattr(qf_obj, "ensure_if_cached", None)
            if callable(peek):
                cached = peek()
                lib = getattr(cached, "lib", None)
        return torch.bfloat16 if qfe.device_supports_native_bf16(x.device, lib=lib) else fallback

    def _stage_keep_objects(self):
        """Return tuple of patchers, model, and engine handle to protect during stage/OOM VRAM reclaim."""
        kept = []
        seen = set()

        def _add(obj):
            if obj is not None:
                oid = id(obj)
                if oid not in seen:
                    seen.add(oid)
                    kept.append(obj)

        _add(getattr(self, "current_patcher", None))
        eng = getattr(self, "_qf", None)
        with _LIVE_PATCHERS_LOCK:
            live = list(_LIVE_PATCHERS)
        for p in live:
            if getattr(p, "model", None) is self or (eng is not None and p._engine() is eng):
                _add(p)
        _add(self)
        _add(eng)
        return tuple(kept)

    def _resolve_stage_cuda_device(self):
        target_did = getattr(self, "_qf_target_device_id", None)
        if isinstance(target_did, int) and not isinstance(target_did, bool) and target_did >= 0:
            if torch.cuda.is_available():
                return torch.device("cuda", target_did)
        dev = getattr(self, "device", None)
        if getattr(dev, "type", None) == "cuda":
            return dev
        patcher = getattr(self, "current_patcher", None)
        cand = getattr(patcher, "load_device", None) if patcher is not None else None
        if getattr(cand, "type", None) == "cuda":
            return cand
        load_dev = getattr(self, "_qf_load_device", None)
        if getattr(load_dev, "type", None) == "cuda":
            return load_dev
        if dev is None and load_dev is None and cand is None:
            did = getattr(getattr(self, "_qf", None), "device_id", None)
            if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
                return torch.device("cuda", did)
        return None

    def _stage_needed_free_bytes(self, cuda_dev, width=0, height=0):
        """Compute cross-stage VRAM eviction target before qf_xfm_session_begin (capped at 90% total VRAM)."""
        if cuda_dev is None:
            return 0
        eng = getattr(self, "_qf", None)
        if eng is None:
            return 0
        total_vram = qfe.cuda_total_vram_bytes(cuda_dev)
        budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
        dims = getattr(self, "_qf_last_latent_dims", None)
        if dims is None and width > 0 and height > 0:
            lf = getattr(self, "latent_format", None)
            scale = getattr(lf, "spacial_downscale_ratio", None)
            ch = getattr(lf, "latent_channels", None)
            if scale and ch:
                dims = [1, int(ch), max(1, int(height) // int(scale)), max(1, int(width) // int(scale))]
        live_need = 0
        need_fn = getattr(eng, "vram_need_bytes", None)
        if dims is not None and callable(need_fn):
            try:
                live_need = int(need_fn(dims) or 0)
            except Exception:  # noqa: BLE001
                live_need = 0
        last_need = int(getattr(self, "_qf_last_vram_need_bytes", 0) or 0)
        cold_work = 0
        cold_eff = 0
        cold_fn = getattr(eng, "cold_vram_need_bytes", None)
        if callable(cold_fn):
            try:
                cold = cold_fn()
            except Exception:  # noqa: BLE001
                cold = None
            if cold is not None and getattr(cold, "bytes", None) is not None:
                cold_work = int(getattr(cold, "working_set_floor_bytes", 0) or 0)
                eff_fn = getattr(cold, "effective_model_bytes", None)
                cold_eff = (int(eff_fn(total_vram if total_vram > 0 else None, vram_budget_bytes=budget))
                            if callable(eff_fn) else int(getattr(cold, "bytes", 0) or 0))
        working_set = max(live_need, last_need, cold_work)
        current_resident = 0
        res_fn = getattr(eng, "resident_vram_bytes", None)
        if callable(res_fn):
            try:
                current_resident = int(res_fn() or 0)
            except Exception:  # noqa: BLE001
                current_resident = 0
        cap = int(getattr(eng, "capacity_bytes", 0) or 0)
        total_model_bytes = max(current_resident, cap, cold_eff)
        resident_weight_deficit = max(0, total_model_bytes - current_resident)
        if working_set <= 0 and resident_weight_deficit <= 0 and total_model_bytes <= 0:
            return 0
        safety_margin = qfe.stage_vram_safety_margin_bytes(
            cuda_dev, total_vram_bytes=total_vram, vram_budget_bytes=budget)
        raw_needed = working_set + resident_weight_deficit + safety_margin
        return qfe.compute_stage_vram_target_bytes(raw_needed, total_vram, is_vae=False)

    def _open_native_session(self, tag, max_context_dims, cond_dtype, width, height, opts,
                             *, allow_busy_retry=True, before_begin=None, after_begin=None,
                             skip_end_if_open=False):
        lib = self._qf.lib
        opts = dict(opts or {})
        dual_keys = ("release_on_last_step", "peer_policy")
        if any(k in opts and opts[k] is not None for k in dual_keys):
            assert_dual_fn = getattr(qfe, "assert_engine_supports_dual_xfm", None)
            if callable(assert_dual_fn):
                assert_dual_fn(lib, "dual-transformer weight handoff")
        elif "release_on_last_step" not in opts:
            supports_dual_fn = getattr(qfe, "engine_supports_dual_xfm", None)
            last_sig = getattr(self, "_stage_last_sigma", None)
            if (
                callable(supports_dual_fn)
                and supports_dual_fn(lib)
                and last_sig is not None
                and float(last_sig) > 0.0
                and has_materialized_peer_on_device(self._qf)
            ):
                opts["release_on_last_step"] = True
        use_audio_cs = getattr(qfe, "options_use_audio_cond_select", None)
        if callable(use_audio_cs) and use_audio_cs(opts):
            if not getattr(self, "_SUPPORTS_AUDIO_COND_SELECT", False):
                raise RuntimeError(
                    f"qf_native {tag}: audio condition selection is not supported for this model architecture"
                )
            qfe.assert_engine_supports_audio_cond_select(lib, "audio condition selection")
        if qfe.options_use_cond_select(opts):
            if not getattr(self, "_SUPPORTS_COND_SELECT", False):
                raise RuntimeError(
                    f"qf_native {tag}: condition selection is not supported for this model architecture"
                )
            qfe.assert_engine_supports_cond_select(lib, "condition selection")
        if not skip_end_if_open:
            self._qf.end_session_if_open()
        self._ctx_key_assigner.reset()
        bpx = qfe.QFSessionBeginParams()
        ctypes.memset(ctypes.byref(bpx), 0, ctypes.sizeof(bpx))
        bpx.struct_size = ctypes.sizeof(bpx)
        bpx.width = int(width)
        bpx.height = int(height)
        bpx.num_steps = self._num_steps
        bpx.max_context_dims = (ctypes.c_int32 * 3)(*(int(v) for v in max_context_dims))
        self._max_ctx_seq = 0
        bpx.cond_dtype = cond_dtype
        if (
            isinstance(opts, dict)
            and "refine_step_pct" not in opts
            and getattr(self, "_qf_refine_steps", None) is not None
            and isinstance(self._num_steps, int)
            and not isinstance(self._num_steps, bool)
            and self._num_steps > 0
        ):
            ref_fn = getattr(self, "_effective_refine_opts", None)
            if callable(ref_fn):
                ref_opts = ref_fn(total_steps=self._num_steps)
                if ref_opts:
                    opts = dict(opts)
                    opts.update(ref_opts)
        validate_sess_fn = getattr(qfe, "validate_session_options", None)
        if callable(validate_sess_fn):
            opts = validate_sess_fn(opts)
        bpx._opts = json.dumps(opts).encode("utf-8")
        bpx.options_json = bpx._opts
        session = ctypes.c_void_p()
        self._begin_keep = bpx
        if before_begin is not None:
            before_begin()
        _dev = getattr(self, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _did = getattr(getattr(self, "_qf", None), "device_id", None)
            _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
        _res_dev_fn = getattr(self, "_resolve_stage_cuda_device", None)
        _stage_dev = _res_dev_fn() if callable(_res_dev_fn) else None
        _keep_fn = getattr(self, "_stage_keep_objects", None)
        _keep_objs = _keep_fn() if callable(_keep_fn) else (self, getattr(self, "_qf", None))
        _need_fn = getattr(self, "_stage_needed_free_bytes", None)
        _reclaim_fn = getattr(qfe, "reclaim_comfy_vram_for_stage", None)
        _active_cm_fn = getattr(qfe, "active_stage_patchers", None)
        _active_cm = _active_cm_fn(*_keep_objs) if callable(_active_cm_fn) else None
        if _active_cm is not None:
            _active_cm.__enter__()
        try:
            if _stage_dev is not None and callable(_reclaim_fn) and callable(_need_fn):
                _needed_free = _need_fn(_stage_dev, width=width, height=height)
                if _needed_free > 0:
                    _reclaim_fn(_needed_free, _stage_dev, keep_patchers=_keep_objs)
            _soft_empty_fn = globals().get("_maybe_soft_empty_torch_cache")
            if _soft_empty_fn is not None:
                _soft_empty_fn(_dev)
            _ps_fn = globals().get("_resolve_producer_stream_ptr")
            bpx.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
            sync_fn = getattr(qfe, "_sync_host_reserved_vram_env", None)
            if callable(sync_fn):
                sync_fn()
            auth_code = getattr(qfe, "QF_ERR_AUTH", None)
            st = lib.qf_xfm_session_begin(self._qf.xfm, ctypes.byref(bpx), ctypes.byref(session))
            if allow_busy_retry and st != qfe.QF_OK and (
                    auth_code is None or st != auth_code) and (
                    st == qfe.QF_ERR_BUSY or "busy" in (qfe.last_err(lib) or "").lower()):
                time.sleep(_BUSY_BEGIN_RETRY_S)
                self._qf.end_session_if_open()
                st = lib.qf_xfm_session_begin(self._qf.xfm, ctypes.byref(bpx), ctypes.byref(session))
            if st != qfe.QF_OK:
                err = qfe.last_err(lib)
                if auth_code is not None and st == auth_code:
                    fmt_auth = getattr(qfe, "_format_license_auth_error", None)
                    if callable(fmt_auth):
                        key_hint = (
                            f"bin/{getattr(qfe, '_BIN_SUBDIR', 'linux')}"
                            f"/{getattr(qfe, '_KEYFILE_BASENAME', 'config.json')}"
                        )
                        auth_cls = getattr(qfe, "_AuthRuntimeError", RuntimeError)
                        raise auth_cls(fmt_auth(err, key_hint, emit_event=True))
                raise RuntimeError(f"qf_xfm_session_begin ({tag}) failed: {err}")
        finally:
            if _active_cm is not None:
                _active_cm.__exit__(None, None, None)
        self._qf.current_session = session
        self._qf_sess_t0 = time.monotonic()
        self._qf_pending_warm_bytes = 0
        self._qf_evicted_since_last_session = False
        if after_begin is not None:
            after_begin()
        self._step_i = 0
        self._sess_denoise = 0
        self._qf_conds_done = True
        return session

    def _close_session_on_latent_out(self, tag, step_fn_name):
        try:
            if self._qf.current_session is not None:
                try:
                    t0 = getattr(self, "_qf_sess_t0", None)
                    elapsed_suffix = ""
                    if t0 is not None and os.environ.get("QF_TERMINAL_BENCH_HINT", "1").strip() != "0":
                        elapsed_suffix = f" in {max(0.0, time.monotonic() - t0):.2f}s"
                    qfe.info(f"[qf_native] {tag} SESSION CLOSED after {self._step_i} sampler steps, "
                             f"{self._sess_denoise} {step_fn_name} calls{elapsed_suffix}", flush=True)
                finally:
                    self._qf_sess_t0 = None
                    self._qf.end_session_if_open()
        finally:
            self._qf_pending_warm_bytes = 0
            self._qf_evicted_since_last_session = False
            self._release_scratch_buffers()
            self._reset_run_cond_state()
            self._qf_conds_done = True

    def set_step_cache(self, t):
        if isinstance(t, bool):
            raise ValueError(f"qf_native: step_cache must be a finite number in [0.0, 1.0], got {t!r}")
        try:
            v = float(t)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"qf_native: step_cache must be a finite number in [0.0, 1.0], got {t!r}") from exc
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"qf_native: step_cache={v!r} must be finite and in [0.0, 1.0]")
        self._step_cache = v

    def set_block_cache(self, t):
        if isinstance(t, bool):
            raise ValueError(f"qf_native: block_cache must be a finite number in [0.0, 1.0], got {t!r}")
        try:
            v = float(t)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"qf_native: block_cache must be a finite number in [0.0, 1.0], got {t!r}") from exc
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"qf_native: block_cache={v!r} must be finite and in [0.0, 1.0]")
        self._block_cache = v

    def set_attn_backend(self, v):
        if v is None or v == "":
            self._attn_backend = "i4xi8"
        elif isinstance(v, str):
            s = v.strip().lower()
            self._attn_backend = "i4xi8" if s == "auto" else (s if s else v)
        else:
            self._attn_backend = str(v)

    def set_sol_tau(self, v):
        if isinstance(v, str):
            try:
                self._sol_options = qf_sol.from_loader(sparse_attn=v)
                self._sol_tau = 1.0
                return
            except ValueError:
                pass
        self._sol_options = None
        try:
            self._sol_tau = float(v)
        except (TypeError, ValueError):
            self._sol_tau = 1.0

    def set_sol_options(self, options):
        if not isinstance(options, qf_sol.Options):
            raise TypeError("Sol options must be normalized before applying them")
        self._sol_options = options

    def set_video_enhance(self, on):
        self._video_enhance = bool(on)

    def set_refs_speedup(self, on):
        self._loader_refs_speedup = bool(on)

    _SESSION_DIALS = (
        "_step_cache", "_block_cache", "_attn_backend", "_sol_tau",
        "_sol_options", "_video_enhance", "_cond_select_options", "_loader_refs_speedup",
        "_qf_parallel_cfg", "_qf_refine_steps", "_qf_refine_step_pct", "_qf_refine_step_anchor",
    )

    def _effective_cat_ratio(self, quality_enhance):
        """Return quality ratio: 1.0 when quality_enhance=True, else default (image/wan subclasses apply guards)."""
        return 1.0 if quality_enhance else _CAT_KEEP_DEFAULT

    def _cached_cpu_schedule(self, transformer_options):
        sched = transformer_options.get("sample_sigmas") if isinstance(transformer_options, dict) else None
        if sched is None:
            return None
        if torch.is_tensor(sched):
            is_inf = False
            try:
                is_inf = bool(sched.is_inference())
            except Exception:  # noqa: BLE001
                is_inf = False
            if not is_inf:
                try:
                    ver = int(getattr(sched, "_version", -1))
                except RuntimeError:
                    is_inf = True
            if is_inf:
                dev = getattr(sched, "device", None)
                if dev is not None and getattr(dev, "type", "cpu") == "cpu":
                    return tuple(float(v) for v in sched.detach().reshape(-1).tolist())
                # PyTorch inference tensors do not track _version; ComfyUI keeps sample_sigmas read-only
                # within a sampling run and _clear_schedule_cache() clears this cache on exit/error/unload.
                key = (id(sched), "inf", int(sched.numel()), int(sched.data_ptr()),
                       tuple(int(d) for d in sched.shape), tuple(int(s) for s in sched.stride()),
                       str(sched.dtype), str(dev))
            else:
                key = (id(sched), ver, int(sched.numel()))
            if (getattr(self, "_sched_cache_key", None) == key
                    and getattr(self, "_sched_src_ref", None) is sched):
                return getattr(self, "_sched_cache_vals", None)
            vals = tuple(float(v) for v in sched.detach().to("cpu", non_blocking=False).reshape(-1).tolist())
            self._sched_cache_key = key
            self._sched_src_ref = sched
            self._sched_cache_vals = vals
            return vals
        return tuple(float(v) for v in sched)

    def _stage_schedule(self, transformer_options, tag):
        sigmas = transformer_options.get("sample_sigmas") if isinstance(transformer_options, dict) else None
        if sigmas is None or len(sigmas) < 2:
            raise RuntimeError(
                f"qf_native {tag}: the sampler did not publish a sigma schedule "
                "(transformer_options['sample_sigmas']) - the engine session needs the step count. "
                "Use a stock KSampler / SamplerCustom on this model.")
        self._num_steps = len(sigmas) - 1
        self._stage_last_sigma = None
        try:
            cache_fn = getattr(self, "_cached_cpu_schedule", None)
            if callable(cache_fn):
                cpu_sched = cache_fn(transformer_options)
                first, last = cpu_sched[0], cpu_sched[-1]
            else:
                first, last = float(sigmas[0]), float(sigmas[-1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        if first <= last:
            raise RuntimeError(
                f"qf_native {tag}: sigma schedule must be strictly DECREASING (got "
                f"{first:.4f}->{last:.4f}) - a non-decreasing schedule would drive the session backwards.")
        self._stage_last_sigma = float(last)
        return first, last

    def adopt_session_dials_from(self, src):
        for name in type(self)._SESSION_DIALS:
            if name in vars(src):
                setattr(self, name, vars(src)[name])

    def residency_opts(self):
        """Session options fragment across all families (optional cache thresholds + common dials)."""
        o = {}
        te = float(getattr(self, "_step_cache", 0.0) or 0.0)
        tf = float(getattr(self, "_block_cache", 0.0) or 0.0)
        if te > 0.0:
            o["step_cache_thresh"] = te
        if tf > 0.0:
            o["block_cache_thresh"] = tf
        rpin = getattr(self, "_qf_rank_pin", None)
        if rpin is not None:
            o["parallel_rank_pin"] = int(rpin)
        ref_fn = getattr(self, "_effective_refine_opts", None)
        if callable(ref_fn):
            ref_opts = ref_fn()
            if ref_opts:
                o.update(ref_opts)
        o.update(self.dial_opts())
        return o

    def dial_opts(self):
        """Common session options emitted for every family: attention_backend, quality ratio, optional sparse."""
        on = getattr(self, "_video_enhance", None)
        if on is None:
            raise RuntimeError(
                "QuantFunc: this model has no quality_enhance setting (the loader sets one on every model it "
                "builds; set_video_enhance was never called)")
        raw_v = getattr(self, "_attn_backend", None)
        if raw_v is None or raw_v == "":
            attn_backend = "i4xi8"
        elif isinstance(raw_v, str):
            s = raw_v.strip().lower()
            attn_backend = "i4xi8" if s == "auto" else (s if s else raw_v)
        else:
            attn_backend = str(raw_v)
        out = {
            "attention_backend": attn_backend,
            "cat_keep_ratio": float(self._effective_cat_ratio(on)),
        }
        options = getattr(self, "_sol_options", None)
        if options is None:
            options = qf_sol.from_loader(sol_tau=getattr(self, "_sol_tau", None))
        ns = getattr(self, "_num_steps", None)
        total_steps = ns if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0 else None
        sparse = options.native(getattr(self, "model_sampling", None), total_steps=total_steps)
        if sparse is not None:
            out["sparse"] = sparse
        return out

    _QF_COMFY_SIDE_BASE_BYTES = 64 * 1024 * 1024
    _QF_COMFY_SIDE_LATENT_COPIES = 8
    _QF_COMFY_SIDE_COND_COPIES = 2
    _QF_COMFY_SIDE_ITEMSIZE = 2

    def _qf_comfy_side_bytes(self, input_shape, cond_shapes=None):
        n_lat = 1
        for d in list(input_shape):
            n_lat *= max(1, int(d))
        n_cond = 0
        for shapes in (cond_shapes or {}).values():
            for sh in (shapes or []):
                try:
                    n = 1
                    for d in list(sh):
                        n *= max(1, int(d))
                    n_cond += n
                except (TypeError, ValueError):
                    continue
        return int(self._QF_COMFY_SIDE_BASE_BYTES
                   + self._QF_COMFY_SIDE_ITEMSIZE * (n_lat * self._QF_COMFY_SIDE_LATENT_COPIES
                                                     + n_cond * self._QF_COMFY_SIDE_COND_COPIES))

    def _qf_engine_latent_dims(self, input_shape, *, strict=True):
        dims = [int(d) for d in input_shape]
        if len(dims) != 3 or dims[1] != 1:
            return dims
        request = _QF_SAMPLING_GEOMETRY.get()
        ls = getattr(self, "latent_shapes", None)
        if request is not None and request[0] is self:
            ls = request[1]
        if ls:
            try:
                streams = [[int(d) for d in s] for s in ls]
                if streams and sum(math.prod(s[1:]) for s in streams) == dims[2]:
                    return [dims[0]] + streams[0][1:]
            except (TypeError, ValueError):
                pass
        if strict:
            raise RuntimeError(
                "QuantFunc packed AV demand requires current latent_shapes; "
                "invoke through ComfyUI's OUTER_SAMPLE hook or supply request geometry")
        return dims

    def extra_conds_shapes(self, **kwargs):
        base_fn = getattr(super(), "extra_conds_shapes", None)
        out = dict(base_fn(**kwargs)) if callable(base_fn) else {}
        cross_attn = kwargs.get("cross_attn")
        if torch.is_tensor(cross_attn):
            out["c_crossattn"] = tuple(int(d) for d in cross_attn.shape)
        return out

    def memory_required(self, input_shape, cond_shapes=None, **_kw):
        """Inference VRAM reserve: comfy-side copies + incremental engine working set (never triggers create)."""
        comfy_side = self._qf_comfy_side_bytes(input_shape, cond_shapes)
        lazy = eng = getattr(self, "_qf", None)
        need = 0
        cold_known = False
        cold_note = None
        if eng is not None:
            peek = getattr(eng, "ensure_if_cached", None)
            if callable(peek):
                eng = peek()
            if eng is not None:
                _eng_dims = self._qf_engine_latent_dims(input_shape)
                need = int(eng.vram_need_bytes(_eng_dims))
                self._qf_last_latent_dims = list(_eng_dims)
                self._qf_last_vram_need_bytes = need
            else:
                cold = lazy.cold_vram_need_bytes()
                cold_note = cold.note
                if cold.bytes is not None:
                    # QFModelPatcher.model_size() already reports resident_weight_bytes to ComfyUI's
                    # LoadedModel (which adds model_size() - loaded_size()); report only the incremental
                    # working-set floor here so cold eviction targets ~1x instead of ~2.1x.
                    cold_known = True
                    need = int(cold.working_set_floor_bytes or 0)
        floor = int(super().memory_required(
            self._qf_engine_latent_dims(input_shape, strict=False),
            cond_shapes=cond_shapes or {})) if (eng is None and not cold_known) else 0
        dev = getattr(self, "device", None)
        if getattr(dev, "type", None) != "cuda":
            patcher = getattr(self, "current_patcher", None)
            cand = getattr(patcher, "load_device", None) if patcher is not None else None
            if getattr(cand, "type", None) != "cuda":
                cand = getattr(self, "_qf_load_device", None)
            if cand is not None:
                dev = cand
        budget = int(getattr(lazy, "vram_budget_bytes", 0) or 0) if lazy is not None else 0
        wddm_delta = (int(qfe.wddm_safety_margin_delta_bytes(dev, vram_budget_bytes=budget))
                      if (eng is not None or cold_known) else 0)
        total = int(max(floor, comfy_side + need + wddm_delta))
        sig = (tuple(int(d) for d in input_shape), comfy_side, need, floor, wddm_delta, eng is None, cold_known)
        if sig != getattr(self, "_qf_ledger_last", None):
            self._qf_ledger_last = sig
            try:
                hold = f"{int(eng.resident_vram_bytes()) >> 20} MB" if eng is not None else "0 MB"
            except Exception as error:  # noqa: BLE001
                hold = f"unknown ({type(error).__name__}: {error})"
            wddm_note = f", wddm delta {wddm_delta >> 20} MB" if wddm_delta else ""
            qfe.info(
                "[qf_native] VRAM ledger: memory_required%s = %d MB (comfy-side %d MB, engine need %d MB%s%s); "
                "engine hold %s"
                % (list(sig[0]), total >> 20, comfy_side >> 20, need >> 20,
                   (" (cold: incremental working set; resident weights reported via model_size)"
                    if cold_known else
                    " (cold: no pipeline yet; the engine's need is %s: comfy's own estimate %d MB is the floor)"
                    % (cold_note, floor >> 20) if cold_note else
                    " (cold: no pipeline yet; comfy's own estimate %d MB is the floor)" % (floor >> 20))
                   if eng is None else
                   ("" if need else " (0: covered by what it holds, or nothing measured yet)"),
                   wddm_note,
                   hold), flush=True)
        return total

    def _sigma_step_index(self, sigma, sig_all, transformer_options, sig_cur=None):
        step_index = self._step_i
        cpu_sched = self._cached_cpu_schedule(transformer_options)
        if cpu_sched is not None and len(cpu_sched) >= 2:
            if sig_cur is not None:
                cur = float(sig_cur)
            else:
                cur = self._extract_sigma_values(sigma, sig_all)[0]
            step_index = min(range(len(cpu_sched) - 1), key=lambda k: abs(cpu_sched[k] - cur))
        return step_index

    @staticmethod
    def _extract_sigma_values(sigma, sig_all):
        """Read sigma scalar(s) once per step before launching batch groups (avoids mid-CFG GPU->CPU sync)."""
        seq = sigma if (sig_all is None and isinstance(sigma, (list, tuple))) else sig_all
        if seq is None:
            return (float(sigma),)
        if torch.is_tensor(seq):
            if seq.numel() <= 0:
                return (float(sigma),)
            return tuple(float(v) for v in seq.detach().to("cpu", non_blocking=False).reshape(-1).tolist())
        vals = tuple(float(v) for v in seq)
        return vals if vals else (float(sigma),)

    def _call_denoise_step(self, p, fail_prefix, fn_name="qf_xfm_step"):
        lib = self._qf.lib
        _keep_fn = getattr(self, "_stage_keep_objects", None)
        _active_cm_fn = getattr(qfe, "active_stage_patchers", None)
        _active_cm = (
            _active_cm_fn(*(_keep_fn() if callable(_keep_fn) else (self, getattr(self, "_qf", None))))
            if callable(_active_cm_fn)
            else None
        )
        try:
            if _active_cm is not None:
                _active_cm.__enter__()
            try:
                st = getattr(lib, fn_name)(self._qf.current_session, ctypes.byref(p))
            finally:
                if _active_cm is not None:
                    _active_cm.__exit__(None, None, None)
        except Exception:
            self._qf.end_session_if_open()
            clr = getattr(self, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
            raise
        if st != qfe.QF_OK:
            cancel_code = getattr(qfe, "QF_ERR_CANCELLED", None)
            if cancel_code is not None and st == cancel_code:
                try:
                    self._qf.end_session_if_open()
                finally:
                    if hasattr(self, "_qf_needs_begin"):
                        self._qf_needs_begin = True
                    clr = getattr(self, "_clear_schedule_cache", None)
                    if callable(clr):
                        clr()
                import comfy.model_management as _cmm  # noqa: PLC0415
                _cmm.throw_exception_if_processing_interrupted()
                raise _cmm.InterruptProcessingException()
            err = qfe.last_err(lib)
            self._qf.end_session_if_open()
            clr = getattr(self, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
            auth_code = getattr(qfe, "QF_ERR_AUTH", None)
            if auth_code is not None and st == auth_code:
                fmt_auth = getattr(qfe, "_format_license_auth_error", None)
                if callable(fmt_auth):
                    key_hint = (
                        f"bin/{getattr(qfe, '_BIN_SUBDIR', 'linux')}"
                        f"/{getattr(qfe, '_KEYFILE_BASENAME', 'config.json')}"
                    )
                    auth_cls = getattr(qfe, "_AuthRuntimeError", RuntimeError)
                    raise auth_cls(fmt_auth(err, key_hint, emit_event=True))
            raise RuntimeError(f"{fail_prefix} failed: {err}")

    def _call_denoise_step_av(self, mp, fail_prefix):
        lib = self._qf.lib
        _keep_fn = getattr(self, "_stage_keep_objects", None)
        _active_cm_fn = getattr(qfe, "active_stage_patchers", None)
        _active_cm = (
            _active_cm_fn(*(_keep_fn() if callable(_keep_fn) else (self, getattr(self, "_qf", None))))
            if callable(_active_cm_fn)
            else None
        )
        try:
            if _active_cm is not None:
                _active_cm.__enter__()
            try:
                st = lib.qf_xfm_step_av(self._qf.current_session, ctypes.byref(mp))
            finally:
                if _active_cm is not None:
                    _active_cm.__exit__(None, None, None)
        except Exception:
            self._qf.end_session_if_open()
            clr = getattr(self, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
            raise
        if st != qfe.QF_OK:
            cancel_code = getattr(qfe, "QF_ERR_CANCELLED", None)
            if cancel_code is not None and st == cancel_code:
                try:
                    self._qf.end_session_if_open()
                finally:
                    if hasattr(self, "_qf_needs_begin"):
                        self._qf_needs_begin = True
                    clr = getattr(self, "_clear_schedule_cache", None)
                    if callable(clr):
                        clr()
                import comfy.model_management as _cmm  # noqa: PLC0415
                _cmm.throw_exception_if_processing_interrupted()
                raise _cmm.InterruptProcessingException()
            err = qfe.last_err(lib)
            self._qf.end_session_if_open()
            clr = getattr(self, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
            auth_code = getattr(qfe, "QF_ERR_AUTH", None)
            if auth_code is not None and st == auth_code:
                fmt_auth = getattr(qfe, "_format_license_auth_error", None)
                if callable(fmt_auth):
                    key_hint = (
                        f"bin/{getattr(qfe, '_BIN_SUBDIR', 'linux')}"
                        f"/{getattr(qfe, '_KEYFILE_BASENAME', 'config.json')}"
                    )
                    auth_cls = getattr(qfe, "_AuthRuntimeError", RuntimeError)
                    raise auth_cls(fmt_auth(err, key_hint, emit_event=True))
            raise RuntimeError(f"{fail_prefix} failed: {err}")

    def build_step_params(self, xi, oi, ci, step_index, ctx_key, sig_i, dev):
        """Construct populated QFStepParams for one B=1 group forward without CUDA stream sync."""
        p = qfe.QFStepParams()
        ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
        p.struct_size = ctypes.sizeof(p)
        p.latent_in = xi.data_ptr()
        p.velocity_out = oi.data_ptr()
        p.velocity_out_capacity = oi.numel() * oi.element_size()
        p.dims[:xi.dim()] = list(xi.shape)
        p.dtype = _qf_dtype(xi.dtype)
        p.sigma = sig_i
        p.step_index = step_index
        p.total_steps = self._num_steps
        p.context = ci.data_ptr()
        p.context_dims = (ctypes.c_int32 * len(ci.shape))(*ci.shape)
        p.context_dtype = _qf_dtype(ci.dtype)
        p.cfg_context_key = ctx_key
        _dev = dev if getattr(dev, "type", None) == "cuda" else getattr(self, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _did = getattr(getattr(self, "_qf", None), "device_id", None)
            _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
        _ps_fn = globals().get("_resolve_producer_stream_ptr")
        p.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
        return p


@qfe.console_safe_methods
class QFImageSessionModel(QFSessionModelMixin):
    """Shared image-family model wrapper across image diffusion families."""

    _TAG = ""
    _NO_COND_HINT = ""
    _REFUSED_HINT = ""
    _ENGINE_IGNORED_COND_KEYS = ()
    _CHECK_STEP_CHANNELS_AND_CTX = False
    _CAT_KEEP_VALUE = _CAT_KEEP_IMAGE

    def __init__(self, model_config, engine, device=None):
        super().__init__(model_config, device=device)
        self._init_session_state(engine, arm_concat_channels=int(self.latent_format.latent_channels))

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_has_refs = False
        self._run_batch = 1
        self._run_single_cond_group = True

    def _effective_cat_ratio(self, quality_enhance):
        """Image quality ratio: 1.0 when quality_enhance=True, refs present, batch!=1, or multi-cond CFG."""
        if quality_enhance:
            return 1.0
        if (getattr(self, "_run_has_refs", False)
                or getattr(self, "_run_batch", 1) != 1
                or not getattr(self, "_run_single_cond_group", True)):
            return 1.0
        return float(self._CAT_KEEP_VALUE)

    def _check_conds(self, kwargs):
        """Per-family run-start conditioning validation (default: no-op)."""

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs):
        """Capture batch, CFG, and reference-image guards before _begin() (subclasses must call super())."""
        batch = int(xin.shape[0]) if getattr(xin, "ndim", 0) >= 1 else 1
        cou = transformer_options.get("cond_or_uncond") if isinstance(transformer_options, dict) else None
        cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
        payload = kwargs.get("minimax_payload")
        payload_has_refs = isinstance(payload, dict) and bool(payload.get("refs"))
        self._run_has_refs = (
            bool(kwargs.get("ref_latents"))
            or payload_has_refs
            or bool(getattr(self, "_run_has_refs", False))
        )
        self._run_batch = batch
        self._run_single_cond_group = (
            batch == 1
            and (cou is None or len(cou) <= 1)
            and (cuuids is None or len(cuuids) <= 1)
        )

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
            self._check_conds(kwargs)
            out = super().extra_conds(**kwargs)
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def _cond_select_session_opts(self):
        """Return optional condition-selection session options for step-ref models."""
        cp_opts = self._effective_cond_select_options()
        if cp_opts is None or not cp_opts.config.enabled:
            return {}
        from . import qf_cond_select  # noqa: PLC0415

        return qf_cond_select.build_step_ref_session_opts(
            cp_opts, getattr(self, "_begin_ref_latents", None)
        )

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = dict(self.residency_opts())
        extra_opts = self._cond_select_session_opts()
        if extra_opts:
            opts.update(extra_opts)
        session = self._open_native_session(
            self._TAG,
            (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2])),
            _qf_dtype(ctx_group.dtype),
            int(x_group.shape[-1]) * scale,
            int(x_group.shape[-2]) * scale,
            opts,
        )
        qfe.info(f"[qf_native] {self._TAG.upper()} SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
                 f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)}")

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        self._qf_conds_done = True
        sigma = t
        ctx = c_crossattn
        if ctx is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but the native session consumes no "
                "control input - it would be silently ignored, so it is refused.")
        if c_concat is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: c_concat conditioning is not part of the {self._TAG} seam - remove "
                "the node feeding it.")
        try:
            dev = x.device
            step_dtype_fn = getattr(self, "_step_input_dtype", None)
            step_dtype = step_dtype_fn(x) if callable(step_dtype_fn) else torch.bfloat16
            x_bf = x if x.dtype == step_dtype else x.to(step_dtype)
            if getattr(self, "_CHECK_STEP_CHANNELS_AND_CTX", False):
                if int(x_bf.shape[1]) != self._latent_channels:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: latent channels={int(x_bf.shape[1])} != {self._latent_channels}"
                    )
                if ctx.ndim != 3:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: c_crossattn must be 3-D [B, S, D] (got {tuple(ctx.shape)})"
                    )
            if ctx.dtype != step_dtype or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=step_dtype)
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            xin = x_bf
            batch = int(xin.shape[0])
            self._max_ctx_seq = max(int(getattr(self, "_max_ctx_seq", 0) or 0), int(ctx.shape[1]))
            if getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None:
                self._stage_schedule(transformer_options, self._TAG)
                self._prepare_begin_context(xin, ctx, transformer_options, kwargs)
                self._begin(xin[0:1], ctx[0:1])
                self._qf_needs_begin = False
            self._out = self._ensure_scratch("_out", xin.shape, xin.dtype, xin.device)
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_vals[0])
            for i in range(batch):
                _interrupt_poll_end_session_on_raise(self._qf)
                xi = xin[i:i + 1].contiguous()
                oi = self._out[i:i + 1]
                if xi.dim() == 5 and xi.shape[2] == 1:
                    xi = xi.squeeze(2).contiguous()
                    oi = oi.squeeze(2)
                ci = (ctx[i:i + 1] if int(ctx.shape[0]) > 1 else ctx[0:1]).contiguous()
                cuid = cuuids[i] if (cuuids is not None and i < len(cuuids)) else None
                ctx_key = self._ctx_key_assigner.key(cuid)
                sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                p = qfe.QFStepParams()
                ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
                p.struct_size = ctypes.sizeof(p)
                p.latent_in = xi.data_ptr()
                p.velocity_out = oi.data_ptr()
                p.velocity_out_capacity = oi.numel() * oi.element_size()
                p.dims[:xi.dim()] = list(xi.shape)
                p.dtype = _qf_dtype(xi.dtype)
                p.sigma = sig_i
                p.step_index = step_index
                p.total_steps = self._num_steps
                p.context = ci.data_ptr()
                p.context_dims = (ctypes.c_int32 * len(ci.shape))(*ci.shape)
                p.context_dtype = _qf_dtype(ci.dtype)
                p.cfg_context_key = ctx_key
                _dev = dev if getattr(dev, "type", None) == "cuda" else getattr(self, "device", None)
                if _dev is None or getattr(_dev, "type", None) != "cuda":
                    _did = getattr(getattr(self, "_qf", None), "device_id", None)
                    _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
                _ps_fn = globals().get("_resolve_producer_stream_ptr")
                p.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
                self._denoise_group(p, i, xi, ci, kwargs, step_index, ctx_key)
                self._qf.step_count += 1
                self._sess_denoise += 1
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self.model_sampling.calculate_denoised(sigma, self._out.float(), x)
        except BaseException:
            self._qf.end_session_if_open()
            self._qf_needs_begin = True
            clr = getattr(self, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
            raise

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        self._call_denoise_step(p, f"{self._TAG} qf_xfm_step[step={step_index},group={i},key={ctx_key}]")

    def _require_step_refs_support(self, kwargs, *, key="reference_latents", detail=""):
        if kwargs.get(key) is not None:
            dev = getattr(self, "device", None)
            dev_id = dev.index if getattr(dev, "type", None) == "cuda" and dev.index is not None else None
            if not hasattr(qfe.load_lib(device_id=dev_id), "qf_xfm_step_refs"):
                extra = f" ({detail})" if detail else ""
                raise RuntimeError(
                    f"qf_native {self._TAG}: {key} are wired{extra}, but the loaded QuantFunc engine "
                    f"has no qf_xfm_step_refs - update the QuantFunc engine.")

    def _denoise_group_with_refs(self, p, i, xi, ci, kwargs, step_index, ctx_key, *, fill_slots=True):
        refs = kwargs.get("ref_latents", None) or []
        if not refs:
            return QFImageSessionModel._denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key)
        n = len(refs)
        if n > qfe.QF_MAX_STEP_REFS:
            self._qf.end_session_if_open()
            raise RuntimeError(
                f"qf_native {self._TAG}: at most {qfe.QF_MAX_STEP_REFS} reference latents supported (got {n})")
        ref_i = [(r[i:i + 1] if int(r.shape[0]) > 1 else r).to(device=xi.device, dtype=xi.dtype).contiguous()
                 for r in refs]
        if any(t.dim() != _STEP_REF_LATENT_NDIM for t in ref_i):
            self._qf.end_session_if_open()
            raise RuntimeError(
                f"qf_native {self._TAG}: reference latents must be 4-D [1, C, h, w]; got "
                f"{[tuple(t.shape) for t in ref_i]}")
        rp = qfe.QFStepRefsParams()
        ctypes.memset(ctypes.byref(rp), 0, ctypes.sizeof(rp))
        rp.struct_size = ctypes.sizeof(rp)
        rp.base = p
        ptrs = (ctypes.c_void_p * n)(*[t.data_ptr() for t in ref_i])
        flat = [int(v) for t in ref_i for v in t.shape]
        dims = (ctypes.c_int32 * len(flat))(*flat)
        if fill_slots:
            slots = (list(kwargs.get("image_slots", None) or []) + [int(ci.shape[1])] * n)[:n]
            sl = (ctypes.c_int32 * n)(*[int(v) for v in slots])
        else:
            sl = (ctypes.c_int32 * n)()
        rp.num_refs = n
        rp.ref_latents = ctypes.cast(ptrs, ctypes.POINTER(ctypes.c_void_p))
        rp.ref_dims = ctypes.cast(dims, ctypes.POINTER(ctypes.c_int32))
        rp.image_slots = ctypes.cast(sl, ctypes.POINTER(ctypes.c_int32))
        self._call_denoise_step(
            rp, f"{self._TAG} qf_xfm_step_refs[step={step_index},group={i},key={ctx_key},refs={n}]",
            fn_name="qf_xfm_step_refs")

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG.upper(), "qf_xfm_step")
        return super().process_latent_out(latent)


@qfe.console_safe_methods
class QFAVSessionModel(QFSessionModelMixin):
    """Shared joint audio+video session template (MiniMax-H3, LTX-2.5 AV)."""

    def _unpack_av_latent(self, x):
        nested = getattr(x, "is_nested", False)
        if nested:
            streams = x.unbind()
            return True, streams[0], streams[1]
        ls = getattr(self, "latent_shapes", None)
        if not ls or len(ls) < 2:
            raise RuntimeError(
                f"qf_native {self._TAG}: packed latent (shape={tuple(getattr(x, 'shape', ()))}) "
                f"but model.latent_shapes is unset.")
        n = int(math.prod(ls[0][1:]))
        xf = x.reshape(int(x.shape[0]), -1)
        video_shape, audio_shape = list(ls[0]), list(ls[1])
        video_shape[0] = audio_shape[0] = int(x.shape[0])
        return False, xf[:, :n].reshape(video_shape), xf[:, n:].reshape(audio_shape)

    def _execute_av_group_step(self, *, vid_in, vid_dims, vid_out, aud_in, aud_dims, aud_out,
                               vi, sig_i, step_index, ctx_key, audio_scale, ref_active, group_i):
        _interrupt_poll_end_session_on_raise(self._qf)
        p = qfe.QFStepParams()
        ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
        p.struct_size = ctypes.sizeof(p)
        p.latent_in = vid_in.data_ptr()
        p.velocity_out = vid_out.data_ptr()
        p.velocity_out_capacity = vid_out.numel() * vid_out.element_size()
        p.dims[:len(vid_dims)] = list(vid_dims)
        p.dtype = _qf_dtype(vid_in.dtype)
        p.sigma = sig_i
        p.step_index = step_index
        p.total_steps = self._num_steps
        p.context = vi.data_ptr()
        p.context_dims = (ctypes.c_int32 * 3)(*vi.shape)
        p.context_dtype = _qf_dtype(vi.dtype)
        p.cfg_context_key = ctx_key
        _dev = getattr(vid_in, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _dev = getattr(self, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _did = getattr(getattr(self, "_qf", None), "device_id", None)
            _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
        _ps_fn = globals().get("_resolve_producer_stream_ptr")
        p.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
        mp = qfe.QFStepAvParams()
        ctypes.memset(ctypes.byref(mp), 0, ctypes.sizeof(mp))
        mp.struct_size = ctypes.sizeof(mp)
        mp.base = p
        mp.audio_latent_in = aud_in.data_ptr()
        mp.audio_velocity_out = aud_out.data_ptr()
        mp.audio_velocity_out_capacity = aud_out.numel() * aud_out.element_size()
        mp.audio_dims[:len(aud_dims)] = list(aud_dims)
        mp.audio_dtype = _qf_dtype(aud_in.dtype)
        mp.audio_scale = float(audio_scale)
        mp.audio_reference_active = 1 if ref_active else 0
        self._call_denoise_step_av(mp, f"{self._TAG} qf_xfm_step_av[step={step_index},group={group_i}]")
        self._qf.step_count += 1
        self._sess_denoise += 1

    def _av_unpack_and_validate(self, x, c_crossattn, transformer_options):
        raise NotImplementedError

    def _av_prepare_session(self, x_vid, x_audio, vemb, transformer_options, kwargs, opening):
        raise NotImplementedError

    def _av_step_tensors(self, x_vid, x_audio, vemb, meta, sigma, sig_all, transformer_options, kwargs, step_index,
                         sig_vals=None):
        raise NotImplementedError

    def _av_repack_output(self, out_vid, out_audio, meta, sigma):
        if meta.nested:
            den_v = self.model_sampling.calculate_denoised(sigma, out_vid.float(), meta.orig_video)
            den_a = self.model_sampling.calculate_denoised(sigma, out_audio.float(), meta.orig_audio)
            return comfy.nested_tensor.NestedTensor((den_v, den_a))
        batch = int(out_vid.shape[0])
        vel_flat = torch.cat([out_vid.reshape(batch, -1), out_audio.reshape(batch, -1)], dim=1).reshape(
            meta.orig_x.shape)
        return self.model_sampling.calculate_denoised(sigma, vel_flat.float(), meta.orig_x)

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        self._qf_conds_done = True
        sigma = t
        if c_crossattn is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but this seam does not consume control hints.")
        try:
            x_vid, x_audio, vemb, meta = self._av_unpack_and_validate(x, c_crossattn, transformer_options)
            opening = self._qf.current_session is None or getattr(self, "_qf_needs_begin", False)
            self._av_prepare_session(x_vid, x_audio, vemb, transformer_options, kwargs, opening)
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_vals[0])
            out_vid, out_audio = self._av_step_tensors(
                x_vid, x_audio, vemb, meta, sigma, sig_all, transformer_options, kwargs, step_index,
                sig_vals=sig_vals)
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self._av_repack_output(out_vid, out_audio, meta, sigma)
        except BaseException:
            self._qf.end_session_if_open()
            self._qf_needs_begin = True
            clr = getattr(self, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
            raise

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG, "qf_xfm_step_av")
        return super().process_latent_out(latent)


class QFLazyEngine:
    """Deferred QFEngineHandle proxy: materializes on first real use and applies API key + LoRAs in place."""

    def __init__(self, factory, api_key=None, read_auth=None, peek_cached=None, estimate_cold=None,
                 vram_budget_bytes=0, recipe_key=None, retire=None, bind_cached=None):
        self._factory = factory
        self._peek_cached = peek_cached
        self._estimate_cold = estimate_cold
        self._retire = retire
        self._bind_cached = bind_cached if callable(bind_cached) else getattr(factory, "_bind_models", None)
        self._real = None
        self._ckey = None
        self._recipe_key = recipe_key
        self._destroyed = False
        self._lora = []
        self._api_key = api_key
        self._read_auth = read_auth
        self.capacity_bytes = None
        self.host_weight_bytes = None
        self.vram_budget_bytes = int(vram_budget_bytes or 0)
        self.step_count = 0
        self.sampler_step_count = 0

    def _adopt_real(self, real, ckey):
        if not isinstance(real, qfe.QFEngineHandle) or real.xfm is None:
            raise RuntimeError("QuantFunc factory did not materialize a live transformer handle")
        self._real, self._ckey = real, ckey
        self._destroyed = False
        if real.capacity_bytes > 0:
            self.capacity_bytes = real.capacity_bytes
        hwb = getattr(real, "host_weight_bytes", None)
        if hwb is not None and hwb > 0:
            self.host_weight_bytes = hwb
        self._real.step_count = self.step_count
        self._real.sampler_step_count = self.sampler_step_count
        return self._real

    def _drop_dead_real(self):
        if self._real is not None and self._real.xfm is None:
            self._destroyed = True
            self._real = None
            self.capacity_bytes = None
            self.host_weight_bytes = None

    def _engine_identity(self):
        """Canonical identity for ModelPatcher.is_clone(): None when destroyed or anonymous & unmaterialized."""
        if self._real is not None:
            if getattr(self._real, "xfm", None) is None:
                self._drop_dead_real()
                return None
            if self._recipe_key is not None:
                return ("recipe", self._recipe_key)
            xfm_ptr = self._real.xfm
            val = getattr(xfm_ptr, "value", xfm_ptr)
            if val is None:
                return None
            return ("xfm", qfe.library_identity(self._real.lib), int(val))
        if self._destroyed:
            return None
        if self._recipe_key is not None:
            return ("recipe", self._recipe_key)
        return None

    def ensure(self):
        self._drop_dead_real()
        if self._real is None:
            with _engine_cache_acquisition(self):
                real, ckey = self._factory()
                self._adopt_real(real, ckey)
        self._apply_runtime_api_key()
        self._apply_runtime_lora()
        return self._real

    def _apply_runtime_api_key(self):
        real, want = self._real, self._api_key
        if getattr(real, "applied_api_key", None) == want:
            return False
        key = want if want is not None else self._read_auth()[0]
        if not key:
            raise RuntimeError(
                "qf_native: this model is signed in with the key from a loader's API key field. This loader's "
                "field is empty and there is no key in config.json or QUANTFUNC_API_KEY to switch to: enter a "
                "key in this loader's API key field, or restore the key in config.json.")
        real.set_api_key(key)
        real.applied_api_key = want
        qfe.info("[qf_native] API key switched in place (no reload): now "
                 + ("this loader's field key" if want is not None else "the key of QUANTFUNC_API_KEY / config.json"),
                 flush=True)
        return True

    def _apply_runtime_lora(self):
        real, want = self._real, self._lora_sig()
        if getattr(real, "applied_lora_sig", "[]") == want:
            return False
        if getattr(real, "current_session", None):
            real.end_session_if_open()
            if getattr(real, "current_session", None):
                time.sleep(_LORA_DRAIN_RETRY_S)
                real.end_session_if_open()
        if getattr(real, "current_session", None):
            raise RuntimeError(
                "qf_native: the LoRA set changed while this model's generation is still running. The engine "
                "applies a LoRA change only between generations; re-queue the prompt.")
        lora = self.lora_set()
        real.applied_lora_sig = None
        try:
            real.set_loras(lora)
        except RuntimeError as e:
            if any(entry.get("path") and qfe.console_safe(entry["path"]) in str(e) for entry in lora):
                warn_lora_not_loaded()
            raise
        real.applied_lora_sig = want
        qfe.info(f"[qf_native] LoRA set applied in place (no reload): {len(lora)} LoRA(s)", flush=True)
        return True

    @property
    def materialized(self):
        return self._real is not None and self._real.xfm is not None

    def ensure_if_cached(self):
        """Return an already-cached QFEngineHandle without ever creating one."""
        if self._real is not None and self._real.xfm is not None:
            return self._real
        self._drop_dead_real()
        if callable(self._peek_cached):
            with _engine_cache_acquisition(self) as acquisition:
                hit = self._peek_cached()
                if hit is not None:
                    eng, ckey = hit
                    if isinstance(eng, qfe.QFEngineHandle) and eng.xfm is not None:
                        if callable(self._bind_cached):
                            self._bind_cached(ckey)
                        self._adopt_real(eng, ckey)
                        return self._real
                acquisition.rollback()
        return None

    def lora_set(self):
        return [dict(e) for e in self._lora]

    def _lora_sig(self):
        return json.dumps(self.lora_set(), sort_keys=True)

    @property
    def lib(self):
        return self.ensure().lib

    @property
    def xfm(self):
        return None if self._real is None else self._real.xfm

    @property
    def current_session(self):
        return None if self._real is None else self._real.current_session

    @current_session.setter
    def current_session(self, v):
        self.ensure().current_session = v

    def retain_reference_audio(self, owner):
        if owner is None:
            if self._real is not None:
                self._real.retain_reference_audio(None)
        else:
            self.ensure().retain_reference_audio(owner)

    def unload_sync(self):
        assert self._real is not None
        return self._real.unload_sync()

    def unload_vram(self, bytes_requested=qfe.QF_UINT64_MAX):
        entry = self._real if self.materialized else self.ensure_if_cached()
        return 0 if entry is None else entry.unload_vram(bytes_requested)

    def retire_for_full_unload(self):
        """Retire the cached native handle directly (zero D2H) during unload_all_models if unshared."""
        real = self._real
        ckey = self._ckey
        if real is None or getattr(real, "xfm", None) is None:
            return False
        if ckey is None or not callable(self._retire):
            return False
        if not self._retire(ckey, real, self):
            return False
        self._real = None
        self._ckey = None
        self.capacity_bytes = None
        self.host_weight_bytes = None
        self._destroyed = False
        return True

    def reference_audio_pending(self):
        return self._real is not None and self._real.reference_audio_pending()

    def reference_audio_copy_completed(self):
        assert self._real is not None
        self._real.reference_audio_copy_completed()

    def end_session_if_open(self):
        entry = self._real
        if entry is None or getattr(entry, "xfm", None) is None:
            fn = getattr(self, "ensure_if_cached", None)
            entry = fn() if callable(fn) else None
        return (False, True) if entry is None else entry.end_session_if_open()

    def resident_vram_bytes(self):
        entry = self._real if self.materialized else self.ensure_if_cached()
        return 0 if entry is None else entry.resident_vram_bytes()

    def vram_need_bytes(self, latent_shape):
        entry = self._real if self.materialized else self.ensure_if_cached()
        return 0 if entry is None else entry.vram_need_bytes(latent_shape)

    def cold_vram_need_bytes(self):
        if callable(self._estimate_cold):
            return self._estimate_cold()
        return qfe.ColdNeed(None, None)


def ensure_model_config_attrs(model_config):
    for attr, default in (("manual_cast_dtype", None), ("custom_operations", None),
                          ("optimizations", {}), ("scaled_fp8", None)):
        if inspect.getattr_static(model_config, attr, _ABSENT) is _ABSENT:
            setattr(model_config, attr, default)
    return model_config


def refuse_all_zero_initial_latent(xin, tag):
    """Fail loud before any engine step if the initial latent is pure zeros."""
    if float(xin.abs().max()) == 0.0:
        raise RuntimeError(
            f"qf_native {tag}: the initial latent is ALL ZEROS - denoising pure zeros "
            f"cannot produce an image (it renders a BLACK video). "
            f"Set add_noise=enable on the first sampler stage.")


def tag_lora_rebuild(patcher, lora_entries, rebuild):
    m = patcher.model
    if not isinstance(m._qf, QFLazyEngine):
        raise TypeError(f"tag_lora_rebuild: {type(m).__name__}._qf must be a QFLazyEngine, not {type(m._qf).__name__}")
    m._qf._lora = [dict(e) for e in lora_entries]
    setattr(m, QF_LORA_STACK_ATTR, list(lora_entries))
    setattr(m, QF_LORA_REBUILD_ATTR, rebuild)
    return patcher


def family_build(deps, weights_path, create_extra, supported_model, unet_config, make_model, label,
                 pinned_memory=False, parallel_config=None):
    """Shared builder for all 13 model families: single transformer handle per weight recipe, unified in-place LoRA."""
    get_engine = deps["get_engine"]
    bind_pipeline_model = deps["bind_pipeline_model"]
    read_auth = deps["read_auth"]
    peek_engine = deps.get("peek_engine")
    estimate_engine = deps.get("estimate_engine")
    recipe_key_fn = deps.get("recipe_key")
    retire_engine = deps.get("retire_engine")
    loader_sig = LOADER_SIG.get()
    api_key = LOADER_API_KEY.get()
    par_cv = globals().get("LOADER_PARALLEL_CONFIG")
    eff_par = parallel_config if parallel_config is not None else (par_cv.get() if par_cv is not None else None)

    def build(lora_entries):
        create_cfg_base = create_extra
        par_fn = globals().get("_resolve_parallel_for_build")
        par_dev_id = None
        if par_fn is not None and eff_par is not None:
            par_dev_id, create_cfg_base = par_fn(eff_par, create_extra)
        create_cfg = dict(create_cfg_base or {}, **({"pinned_memory": True} if pinned_memory else {})) or None
        device, device_id = current_torch_device()
        if par_dev_id is not None and int(par_dev_id) != int(device_id):
            device_id = int(par_dev_id)
            _torch = globals().get("torch")
            if _torch is not None and _torch.cuda.is_available():
                device = _torch.device("cuda", device_id)
        factory, register_model = make_engine_factory(
            lambda: get_engine(weights_path, create_cfg=create_cfg, device_id=device_id, api_key=api_key),
            bind_pipeline_model)
        peek_fn = ((lambda: peek_engine(weights_path, create_cfg=create_cfg, device_id=device_id))
                   if callable(peek_engine) else None)
        est_fn = ((lambda: estimate_engine(weights_path, create_cfg=create_cfg, device_id=device_id, api_key=api_key))
                  if callable(estimate_engine) else None)
        model_config = supported_model(dict(unet_config))
        ensure_model_config_attrs(model_config)
        budget_mb = int((create_cfg or {}).get("vram_budget_mb") or 0)
        par_frag = None
        if eff_par is not None:
            try:
                from . import qf_multigpu as _qfmg  # noqa: PLC0415
            except Exception:  # noqa: BLE001
                _qfmg = None
            if _qfmg is not None and callable(getattr(_qfmg, "parallel_cache_key_fragment", None)):
                par_frag = _qfmg.parallel_cache_key_fragment(eff_par, role="transformer")
        rk = (recipe_key_fn(weights_path, create_cfg=create_cfg, device_id=device_id)
              if callable(recipe_key_fn)
              else (weights_path, int(device_id),
                    globals()["json"].dumps(create_cfg or {}, sort_keys=True)
                    if "json" in globals()
                    else repr(sorted((create_cfg or {}).items())),
                    par_frag))
        engine = QFLazyEngine(factory, api_key=api_key, read_auth=read_auth,
                              peek_cached=peek_fn, estimate_cold=est_fn,
                              vram_budget_bytes=max(0, budget_mb) << 20,
                              recipe_key=rk, retire=retire_engine)
        model = make_model(model_config, engine, device)
        model._qf_loader_sig = loader_sig
        set_par_fn = getattr(model, "set_parallel_config", None)
        if eff_par is not None and callable(set_par_fn):
            set_par_fn(eff_par)
        register_model(model)
        patcher = QFModelPatcher(model, load_device=device, offload_device=comfy.model_management.unet_offload_device())
        qfe.info(label)
        return tag_lora_rebuild(patcher, lora_entries, build)

    return build


def lora_stack_of(patcher):
    return list(getattr(getattr(patcher, "model", None), QF_LORA_STACK_ATTR, []) or [])


def rebuild_of(patcher):
    return getattr(getattr(patcher, "model", None), QF_LORA_REBUILD_ATTR, None)


def warn_lora_not_loaded(stock_loader=False):
    if stock_loader:
        why = (f"ComfyUI's Load LoRA / LoraLoaderModelOnly nodes cannot apply a LoRA to it, "
               f"use the \"{NATIVE_LORA_NODE}\" node instead")
    else:
        why = (f"the \"{NATIVE_LORA_NODE}\" node cannot use this file (it is not in the format that node takes, "
               f"or it is a LoRA for another model)")
    _log.warning(f"[qf_native] LoRA could not be loaded for this QuantFunc model: {why}. Please read {LORA_HELP_URL}")


def _in_comfy_lora_load(frame):
    while frame is not None:
        if frame.f_code.co_name == "load_lora_for_models" and frame.f_globals.get("__name__") == "comfy.sd":
            return True
        frame = frame.f_back
    return False


_LIVE_PATCHERS = weakref.WeakSet()
_LIVE_PATCHERS_LOCK = threading.RLock()


def _is_engine_materialized(eng):
    """Return True iff eng is a live materialized native transformer handle (never a cold lazy proxy)."""
    if eng is None:
        return False
    if isinstance(eng, QFLazyEngine):
        real = getattr(eng, "_real", None)
        return real is not None and getattr(real, "xfm", None) is not None
    if hasattr(eng, "_real"):
        real = getattr(eng, "_real", None)
        if real is not None:
            return getattr(real, "xfm", None) is not None
        return getattr(eng, "xfm", None) is not None
    return getattr(eng, "xfm", None) is not None


def _engine_peer_identity(eng):
    if eng is None:
        return None
    real = getattr(eng, "_real", None) if isinstance(eng, QFLazyEngine) else eng
    if real is None:
        return None
    xfm_ptr = getattr(real, "xfm", None)
    if xfm_ptr is None:
        return None
    val = getattr(xfm_ptr, "value", xfm_ptr)
    if val is None:
        return None
    lib = getattr(real, "lib", None)
    lib_id = qfe.library_identity(lib) if lib is not None else ("id", id(lib))
    return ("xfm", lib_id, int(val))


def _engine_device_id(eng):
    if eng is None:
        return 0
    real = getattr(eng, "_real", None) if isinstance(eng, QFLazyEngine) else eng
    src = real if real is not None else eng
    did = getattr(src, "device_id", 0)
    return int(did) if isinstance(did, int) and not isinstance(did, bool) else 0


def has_materialized_peer_on_device(self_engine, device_id=None):
    """Return True iff another materialized QF transformer handle is live on the same device."""
    if not _is_engine_materialized(self_engine):
        return False
    target_dev = _engine_device_id(self_engine) if device_id is None else int(device_id)
    self_id = _engine_peer_identity(self_engine)
    self_real = getattr(self_engine, "_real", None) if isinstance(self_engine, QFLazyEngine) else self_engine
    candidates = []
    with _LIVE_PATCHERS_LOCK:
        candidates.extend(list(_LIVE_PATCHERS))
    cmm = getattr(globals().get("comfy"), "model_management", None)
    loaded_models = getattr(cmm, "current_loaded_models", None) if cmm is not None else None
    if isinstance(loaded_models, (list, tuple)):
        for lm in loaded_models:
            mp = getattr(lm, "model", None)
            if isinstance(mp, QFModelPatcher):
                candidates.append(mp)
    seen_patchers = set()
    for p in candidates:
        pid = id(p)
        if pid in seen_patchers:
            continue
        seen_patchers.add(pid)
        eng = p._engine()
        if eng is None or eng is self_engine:
            continue
        if not _is_engine_materialized(eng):
            continue
        real = getattr(eng, "_real", None) if isinstance(eng, QFLazyEngine) else eng
        if real is self_real:
            continue
        other_id = _engine_peer_identity(eng)
        if self_id is not None and other_id is not None and other_id == self_id:
            continue
        if _engine_device_id(eng) == target_dev:
            return True
    return False


@qfe.console_safe_methods
class QFModelPatcher(comfy.model_patcher.ModelPatcher):
    """ComfyUI ModelPatcher with direct PC Engine VRAM coexistence (no ABI-2 resource broker)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keep self.size strictly for Torch module bytes so clone() never compounds native VRAM.
        self.size = 0
        if getattr(self, "model", None) is not None:
            if getattr(self, "load_device", None) is not None:
                self.model._qf_load_device = self.load_device
            if not hasattr(self.model, "_qf_pending_warm_bytes"):
                self.model._qf_pending_warm_bytes = 0
            if not hasattr(self.model, "_qf_evicted_since_last_session"):
                self.model._qf_evicted_since_last_session = False
        with _LIVE_PATCHERS_LOCK:
            _LIVE_PATCHERS.add(self)
        self.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                                  "quantfunc.request_geometry", QFModelPatcher._sampling_geometry)
        self.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP,
                                   "quantfunc.on_cleanup", QFModelPatcher._on_cleanup)
        self._ensure_prepare_sampling_wrapper()

    def _ensure_prepare_sampling_wrapper(self):
        """Register official WrappersMP.PREPARE_SAMPLING hook once (graceful no-op on older ComfyUI)."""
        wrappers_mp = getattr(getattr(comfy, "patcher_extension", None), "WrappersMP", None)
        prepare_key = getattr(wrappers_mp, "PREPARE_SAMPLING", None)
        if prepare_key is None:
            return
        get_w = getattr(self, "get_wrappers", None)
        existing = list(get_w(prepare_key, _PREPARE_SAMPLING_WRAPPER_KEY)) if callable(get_w) else []
        if len(existing) == 1 and existing[0] is QFModelPatcher._prepare_sampling_evict:
            return
        if existing:
            rem_w = getattr(self, "remove_wrappers_with_key", None)
            if callable(rem_w):
                rem_w(prepare_key, _PREPARE_SAMPLING_WRAPPER_KEY)
        self.add_wrapper_with_key(
            prepare_key, _PREPARE_SAMPLING_WRAPPER_KEY, QFModelPatcher._prepare_sampling_evict
        )

    def _reclaim_before_prepare_sampling(
        self,
        *,
        noise_shape=None,
        conds=None,
        model_options=None,
        force_offload=False,
    ):
        """Preemptively full-evict idle non-kept models before ComfyUI load_models_gpu() runs partial_unload."""
        cuda_dev = getattr(self, "load_device", None)
        if getattr(cuda_dev, "type", None) != "cuda":
            return 0
        if not torch.cuda.is_available():
            return 0
        cmm = comfy.model_management
        vram_state_cls = getattr(cmm, "VRAMState", None)
        if vram_state_cls is not None and getattr(cmm, "vram_state", None) == vram_state_cls.DISABLED:
            return 0

        extra_models = []
        inference_memory = 0
        try:
            import comfy.sampler_helpers as sh  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            sh = None
        if sh is not None and isinstance(conds, dict):
            get_add = getattr(sh, "get_additional_models", None)
            if callable(get_add):
                try:
                    add_m, inf_m = get_add(conds, self.model_dtype())
                    extra_models.extend(add_m)
                    inference_memory += int(inf_m or 0)
                except Exception:  # noqa: BLE001
                    pass
        if sh is not None and isinstance(model_options, dict):
            get_opt = getattr(sh, "get_additional_models_from_model_options", None)
            if callable(get_opt):
                try:
                    extra_models.extend(get_opt(model_options))
                except Exception:  # noqa: BLE001
                    pass
        get_nested = getattr(self, "get_nested_additional_models", None)
        if callable(get_nested):
            try:
                extra_models.extend(get_nested())
            except Exception:  # noqa: BLE001
                pass

        target_models = []
        seen_ids = set()
        for m in [self] + extra_models:
            if m is None:
                continue
            mid = id(m)
            if mid not in seen_ids:
                seen_ids.add(mid)
                target_models.append(m)
            pm_fn = getattr(m, "model_patches_models", None)
            if callable(pm_fn):
                try:
                    for pm in pm_fn():
                        if pm is not None and id(pm) not in seen_ids:
                            seen_ids.add(id(pm))
                            target_models.append(pm)
                except Exception:  # noqa: BLE001
                    pass

        keep_list = list(target_models)
        inner = getattr(self, "model", None)
        keep_fn = getattr(inner, "_stage_keep_objects", None) if inner is not None else None
        if callable(keep_fn):
            try:
                for obj in keep_fn():
                    if obj is not None and id(obj) not in seen_ids:
                        seen_ids.add(id(obj))
                        keep_list.append(obj)
            except Exception:  # noqa: BLE001
                pass
        else:
            for obj in (inner, self._engine()):
                if obj is not None and id(obj) not in seen_ids:
                    seen_ids.add(id(obj))
                    keep_list.append(obj)

        total_vram = qfe.cuda_total_vram_bytes(cuda_dev)
        load_mem_req = 0
        for m in target_models:
            if not qfe._same_cuda_device(getattr(m, "load_device", None), cuda_dev):
                continue
            try:
                cur_dev_fn = getattr(m, "current_loaded_device", None)
                cur_dev = cur_dev_fn() if callable(cur_dev_fn) else None
                m_size = int(m.model_size() or 0)
                if qfe._same_cuda_device(cur_dev, cuda_dev):
                    m_loaded = int(m.loaded_size() or 0)
                    load_mem_req += max(0, m_size - m_loaded)
                else:
                    load_mem_req += max(0, m_size)
            except Exception:  # noqa: BLE001
                pass

        est_mem = 0
        if force_offload:
            est_mem = total_vram if total_vram > 0 else load_mem_req
        elif sh is not None and noise_shape is not None and isinstance(conds, dict):
            est_fn = getattr(sh, "estimate_memory", None)
            if callable(est_fn):
                try:
                    mem_req, _min_req = est_fn(self, noise_shape, conds)
                    est_mem = max(0, int(mem_req or 0))
                except Exception:  # noqa: BLE001
                    est_mem = 0

        min_inf = 0
        min_inf_fn = getattr(cmm, "minimum_inference_memory", None)
        if callable(min_inf_fn):
            try:
                min_inf = int(min_inf_fn() or 0)
            except Exception:  # noqa: BLE001
                min_inf = 0
        extra_res = 0
        extra_res_fn = getattr(cmm, "extra_reserved_memory", None)
        if callable(extra_res_fn):
            try:
                extra_res = int(extra_res_fn() or 0)
            except Exception:  # noqa: BLE001
                extra_res = 0
        extra_mem = max(min_inf, est_mem + inference_memory + extra_res)

        # Match ComfyUI load_models_gpu() 1.1x model-load headroom so free_memory() never
        # enters partially_unload on idle non-kept models.
        comfy_free_target = int(load_mem_req * 1.1) + extra_mem

        stage_need = 0
        stage_need_fn = getattr(inner, "_stage_needed_free_bytes", None) if inner is not None else None
        if callable(stage_need_fn):
            try:
                stage_need = int(stage_need_fn(cuda_dev) or 0)
            except Exception:  # noqa: BLE001
                stage_need = 0

        raw_needed = max(comfy_free_target, stage_need)
        needed = qfe.compute_stage_vram_target_bytes(raw_needed, total_vram, is_vae=False)
        par_devs = getattr(inner, "_parallel_devices", lambda: [])() if inner is not None else []
        if needed <= 0 and len(par_devs) <= 1:
            return 0
        freed = 0
        if needed > 0:
            freed = qfe.reclaim_comfy_vram_for_stage(
                needed,
                cuda_dev,
                keep_patchers=tuple(keep_list),
                force_full_evict_idle_non_kept=True,
            )
        if len(par_devs) > 1:
            prim_idx = getattr(cuda_dev, "index", None)
            sec_need = max(needed, int(stage_need or 0))
            for dev_idx in par_devs:
                if prim_idx is not None and int(dev_idx) == int(prim_idx):
                    continue
                try:
                    sec_dev = torch.device("cuda", int(dev_idx))
                    sec_total = qfe.cuda_total_vram_bytes(sec_dev)
                    sec_target = qfe.compute_stage_vram_target_bytes(sec_need, sec_total, is_vae=False)
                    if sec_target > 0:
                        freed += qfe.reclaim_comfy_vram_for_stage(
                            sec_target,
                            sec_dev,
                            keep_patchers=tuple(keep_list),
                            force_full_evict_idle_non_kept=True,
                        )
                except Exception:  # noqa: BLE001
                    pass
        return freed

    @staticmethod
    def _prepare_sampling_evict(executor, *args, **kwargs):
        arg_iter = iter(args)
        model = next(arg_iter, kwargs.get("model"))
        noise_shape = next(arg_iter, kwargs.get("noise_shape"))
        conds = next(arg_iter, kwargs.get("conds"))
        model_options = next(arg_iter, kwargs.get("model_options"))
        next(arg_iter, kwargs.get("force_full_load", False))
        force_offload = bool(next(arg_iter, kwargs.get("force_offload", False)))
        if isinstance(model, QFModelPatcher):
            try:
                model._reclaim_before_prepare_sampling(
                    noise_shape=noise_shape,
                    conds=conds,
                    model_options=model_options,
                    force_offload=force_offload,
                )
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] preemptive prepare_sampling eviction skipped: %s", exc)
        return executor(*args, **kwargs)

    @staticmethod
    def _sampling_geometry(executor, *args, **kwargs):
        model = executor.class_obj.model_patcher.model
        shapes = kwargs.get("latent_shapes", args[_OUTER_SAMPLE_LATENT_SHAPES_ARG]
                            if len(args) > _OUTER_SAMPLE_LATENT_SHAPES_ARG else None)
        token = _QF_SAMPLING_GEOMETRY.set((model, shapes))
        run_token = _QF_RUN_ID.set(next(_QF_RUN_COUNTER))
        try:
            restore = getattr(model, "_qf_restore_frozen_audio", None)
            if restore is not None and "denoise_mask_function" in executor.class_obj.model_options:
                restore = None
            output = executor(*args, **kwargs)
            if restore is not None and "denoise_mask_function" not in executor.class_obj.model_options:
                return restore(output, *args, **kwargs)
            return output
        finally:
            try:
                eng = getattr(model, "_qf", None)
                if eng is not None and callable(getattr(eng, "end_session_if_open", None)):
                    try:
                        was_open, _ = eng.end_session_if_open()
                        if was_open and hasattr(model, "_qf_needs_begin"):
                            model._qf_needs_begin = True
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] session close after sampling returned error: %s", exc)
            finally:
                clr = getattr(model, "_clear_schedule_cache", None)
                if callable(clr):
                    clr()
                _QF_RUN_ID.reset(run_token)
                _QF_SAMPLING_GEOMETRY.reset(token)

    @staticmethod
    def _on_cleanup(patcher):
        if sys is None or sys.is_finalizing():
            return
        model = getattr(patcher, "model", None)
        eng_fn = getattr(patcher, "_engine", None)
        eng = eng_fn() if callable(eng_fn) else getattr(model, "_qf", None)
        if eng is not None and callable(getattr(eng, "end_session_if_open", None)):
            try:
                was_open, closed = eng.end_session_if_open()
                if was_open and closed and hasattr(model, "_qf_needs_begin"):
                    model._qf_needs_begin = True
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] session close during on_cleanup returned error: %s", exc)
        rel = getattr(model, "_release_scratch_buffers", None)
        if callable(rel):
            try:
                rel()
            except Exception as exc:  # noqa: BLE001
                _log.warning("[qf_native] scratch release during on_cleanup returned error: %s", exc)

        load_dev = getattr(patcher, "load_device", None)
        if load_dev is None or getattr(load_dev, "type", None) != "cuda":
            return
        cmm = comfy.model_management
        vram_state = getattr(cmm, "vram_state", None)
        vram_state_cls = getattr(cmm, "VRAMState", None)
        if vram_state_cls is not None and vram_state == vram_state_cls.DISABLED:
            return
        if eng is None or not callable(getattr(eng, "unload_vram", None)):
            return

        disable_smart = bool(getattr(cmm, "DISABLE_SMART_MEMORY", False))
        no_vram = vram_state_cls is not None and vram_state == vram_state_cls.NO_VRAM
        high_vram = vram_state_cls is not None and vram_state == vram_state_cls.HIGH_VRAM
        try:
            if disable_smart or no_vram:
                eng.unload_vram(qfe.QF_UINT64_MAX)
                return
            if high_vram:
                return
            min_inf_fn = getattr(cmm, "minimum_inference_memory", None)
            free_fn = getattr(cmm, "get_free_memory", None)
            if not callable(min_inf_fn) or not callable(free_fn):
                return
            min_inf = int(min_inf_fn())
            free_now = int(free_fn(load_dev))
            if free_now < min_inf:
                eng.unload_vram(min_inf - free_now)
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] native VRAM trim during on_cleanup skipped (busy or error): %s", exc)

    def _engine(self):
        return getattr(getattr(self, "model", None), "_qf", None)

    def _engine_identity(self):
        eng = self._engine()
        if eng is None:
            return None
        id_fn = getattr(eng, "_engine_identity", None)
        if callable(id_fn):
            return id_fn()
        if getattr(eng, "xfm", None) is None:
            return None
        xfm_ptr = eng.xfm
        val = getattr(xfm_ptr, "value", xfm_ptr)
        if val is None:
            return None
        return ("xfm", qfe.library_identity(eng.lib), int(val))

    def is_clone(self, other):
        if super().is_clone(other):
            return True
        if not isinstance(other, QFModelPatcher):
            return False
        self_id = self._engine_identity()
        other_id = other._engine_identity()
        return self_id is not None and self_id == other_id

    def _torch_model_size(self):
        return super().model_size()

    def clone(self, *args, **kwargs):
        cloned = super().clone(*args, **kwargs)
        if isinstance(cloned, QFModelPatcher):
            cloned.size = 0
            cloned._ensure_prepare_sampling_wrapper()
            with _LIVE_PATCHERS_LOCK:
                _LIVE_PATCHERS.add(cloned)
        return cloned

    def add_patches(self, patches, *args, **kwargs):
        strength = args[0] if args else kwargs.get("strength_patch", 1.0)
        if strength and _in_comfy_lora_load(getattr(inspect.currentframe(), "f_back", None)):
            warn_lora_not_loaded(stock_loader=True)
        return super().add_patches(patches, *args, **kwargs)

    def is_dynamic(self):
        return False

    def loaded_size(self):
        base = super().loaded_size()
        eng = self._engine()
        if eng is None:
            return base
        resident = int(eng.resident_vram_bytes())
        pending = int(getattr(self.model, "_qf_pending_warm_bytes", 0) or 0)
        return base + max(resident, pending)

    def model_size(self):
        base = self._torch_model_size()
        eng = self._engine()
        if eng is None:
            return base
        resident = int(eng.resident_vram_bytes())
        cap = int(getattr(eng, "capacity_bytes", 0) or 0)
        is_cuda = getattr(getattr(self, "load_device", None), "type", None) == "cuda"
        if (resident or cap) and not is_cuda:
            return base + max(resident, cap)
        eff_target = 0
        cold_fn = getattr(eng, "cold_vram_need_bytes", None)
        if callable(cold_fn):
            try:
                cold = cold_fn()
            except Exception:  # noqa: BLE001
                cold = None
            if cold is not None and getattr(cold, "bytes", None) is not None:
                total_vram = None
                if is_cuda:
                    try:
                        total_vram = int(comfy.model_management.get_total_memory(self.load_device))
                    except Exception:  # noqa: BLE001
                        total_vram = None
                budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
                eff_fn = getattr(cold, "effective_model_bytes", None)
                eff_target = (int(eff_fn(total_vram, vram_budget_bytes=budget))
                              if callable(eff_fn) else int(getattr(cold, "bytes", 0) or 0))
        if resident or cap:
            return base + max(resident, cap, eff_target)
        return base + eff_target

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        if device_to != self.load_device:
            raise ValueError("a QuantFunc MODEL cannot migrate its native resources")
        if extra_memory < 0:
            self.partially_unload(
                self.offload_device,
                -extra_memory,
                force_patch_weights=force_patch_weights,
                _allow_full_evict=False,
            )
            return 0
        eng = self._engine()
        was_materialized = _is_engine_materialized(eng)
        before_native = int(eng.resident_vram_bytes()) if eng is not None else 0
        if was_materialized and before_native == 0 and getattr(self, "model", None) is not None:
            self.model._qf_evicted_since_last_session = True
        if eng is not None and callable(getattr(eng, "ensure", None)):
            _keep_objs = (self, getattr(self, "model", None), eng)
            with qfe.active_stage_patchers(*_keep_objs):
                if getattr(device_to, "type", None) == "cuda":
                    real = getattr(eng, "_real", None)
                    if real is None or getattr(real, "xfm", None) is None:
                        cold_fn = getattr(eng, "cold_vram_need_bytes", None)
                        cold = None
                        if callable(cold_fn):
                            try:
                                cold = cold_fn()
                            except Exception:  # noqa: BLE001
                                cold = None
                        if cold is not None and getattr(cold, "bytes", None) is not None and int(cold.bytes) > 0:
                            total_vram = qfe.cuda_total_vram_bytes(device_to)
                            budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
                            eff_fn = getattr(cold, "effective_model_bytes", None)
                            eff_b = (int(eff_fn(total_vram if total_vram > 0 else None, vram_budget_bytes=budget))
                                     if callable(eff_fn) else int(cold.bytes))
                            work_b = int(getattr(cold, "working_set_floor_bytes", 0) or 0)
                            margin_b = qfe.stage_vram_safety_margin_bytes(
                                device_to, total_vram_bytes=total_vram, vram_budget_bytes=budget)
                            cold_need = qfe.compute_stage_vram_target_bytes(
                                eff_b + work_b + margin_b, total_vram, is_vae=False)
                            if cold_need > 0:
                                qfe.reclaim_comfy_vram_for_stage(cold_need, device_to, keep_patchers=_keep_objs)
                        _maybe_soft_empty_torch_cache(device_to)
                eng.ensure()
        before_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
        super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)
        # ComfyUI's full_load path copies self.model_size() (which includes native bytes) into
        # model_loaded_weight_memory; clamp to Torch-only size so loaded_size() never double-counts native VRAM.
        torch_size = self._torch_model_size()
        if getattr(self.model, "model_loaded_weight_memory", 0) > torch_size:
            self.model.model_loaded_weight_memory = torch_size
        after_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
        after_native = int(eng.resident_vram_bytes()) if eng is not None else 0
        evicted = bool(getattr(self.model, "_qf_evicted_since_last_session", False))
        if was_materialized and after_native == before_native and (evicted or before_native == 0):
            target_native = max(0, int(self.model_size()) - int(torch_size))
            if after_native < target_native:
                old_pending = int(getattr(self.model, "_qf_pending_warm_bytes", 0) or 0)
                base_cur = max(after_native, old_pending)
                if extra_memory <= 0 or extra_memory < 1:
                    # 0 or ComfyUI model_management.py:1032 lowvram_model_memory=0.1 sentinel -> full target budget
                    new_pending = target_native
                else:
                    new_pending = min(target_native, base_cur + int(extra_memory))
                planned_delta = max(0, new_pending - base_cur)
                self.model._qf_pending_warm_bytes = new_pending
                return max(0, (after_torch - before_torch) + planned_delta)
        return max(0, (after_torch - before_torch) + (after_native - before_native))

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False, *, _allow_full_evict=True):
        freed_native = 0
        if isinstance(memory_to_free, float) and math.isinf(memory_to_free):
            want = qfe.QF_UINT64_MAX if memory_to_free > 0 else 0
        else:
            want = max(0, min(int(memory_to_free), qfe.QF_UINT64_MAX))
        eng = self._engine()
        if want > 0 and eng is not None and callable(getattr(eng, "unload_vram", None)):
            end_fn = getattr(eng, "end_session_if_open", None)
            closed = True
            if callable(end_fn):
                try:
                    was_open, closed = end_fn()
                    if was_open and closed and hasattr(self.model, "_qf_needs_begin"):
                        self.model._qf_needs_begin = True
                except Exception as exc:  # noqa: BLE001
                    closed = False
                    _log.warning("[qf_native] session close before partial unload returned error: %s", exc)
            unload_target = want
            if _allow_full_evict and closed and unload_target < qfe.QF_UINT64_MAX:
                res_fn = getattr(eng, "resident_vram_bytes", None)
                resident = 0
                if callable(res_fn):
                    try:
                        resident = int(res_fn())
                    except Exception:  # noqa: BLE001
                        resident = 0
                if (
                    resident >= _PARTIAL_UNLOAD_FULL_EVICT_MIN_BYTES
                    and want >= int(resident * _PARTIAL_UNLOAD_FULL_EVICT_FRAC)
                ):
                    unload_target = qfe.QF_UINT64_MAX
            unload_failed = False
            try:
                freed_native = int(eng.unload_vram(unload_target))
            except Exception as exc:  # noqa: BLE001 - busy session / OOM callback must not crash unload
                unload_failed = True
                _log.warning("[qf_native] partial VRAM unload skipped (busy or error): %s", exc)
            if not unload_failed and getattr(self, "model", None) is not None:
                old_pending = int(getattr(self.model, "_qf_pending_warm_bytes", 0) or 0)
                if freed_native > 0:
                    self.model._qf_evicted_since_last_session = True
                    self.model._qf_pending_warm_bytes = max(0, old_pending - freed_native)
                elif old_pending > 0:
                    actual_native = int(eng.resident_vram_bytes())
                    if actual_native == 0:
                        released_pending = min(want, old_pending)
                        self.model._qf_pending_warm_bytes = old_pending - released_pending
                        freed_native = released_pending
                if unload_target == qfe.QF_UINT64_MAX and freed_native > 0:
                    rel = getattr(self.model, "_release_scratch_buffers", None)
                    if callable(rel):
                        rel()
            clr = getattr(self.model, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
        return freed_native + super().partially_unload(device_to, memory_to_free,
                                                       force_patch_weights=force_patch_weights)

    def adopt_comfy_state_from(self, src):
        override = (self.model, (self.backup, self.backup_buffers,
                                 self.object_patches_backup, self.pinned))
        self.model.adopt_session_dials_from(src.model)
        return src.clone(model_override=override)

    def detach(self, unpatch_all=True):
        if unpatch_all:
            eng = self._engine()
            closed = True
            if eng is not None and callable(getattr(eng, "end_session_if_open", None)):
                try:
                    was_open, closed = eng.end_session_if_open()
                    if was_open and closed and hasattr(self.model, "_qf_needs_begin"):
                        self.model._qf_needs_begin = True
                except Exception as exc:  # noqa: BLE001
                    closed = False
                    _log.warning("[qf_native] session close during detach returned error: %s", exc)
            retired = False
            if eng is not None and qfe.in_unload_all_models() and closed:
                ref_pending_fn = getattr(eng, "reference_audio_pending", None)
                ref_pending = False
                if callable(ref_pending_fn):
                    try:
                        ref_pending = bool(ref_pending_fn())
                    except Exception:  # noqa: BLE001
                        ref_pending = True
                retire_fn = getattr(eng, "retire_for_full_unload", None)
                if not ref_pending and callable(retire_fn):
                    try:
                        retired = bool(retire_fn())
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] full-unload retire during detach fell back to unload_vram: %s", exc)
                        retired = False
            if not retired and eng is not None and callable(getattr(eng, "unload_vram", None)):
                try:
                    eng.unload_vram(qfe.QF_UINT64_MAX)
                except Exception as exc:  # noqa: BLE001 - OOM handler / POST /free has no failure channel
                    _log.warning("[qf_native] full VRAM unload during detach returned error: %s", exc)
            if getattr(self, "model", None) is not None:
                self.model._qf_pending_warm_bytes = 0
                self.model._qf_evicted_since_last_session = not retired
            rel = getattr(self.model, "_release_scratch_buffers", None)
            if callable(rel):
                rel()
            clr = getattr(self.model, "_clear_schedule_cache", None)
            if callable(clr):
                clr()
        if sys is None or sys.is_finalizing():
            return self.model
        return super().detach(unpatch_all=unpatch_all)
