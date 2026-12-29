"""L2 model_patchers submodule `cfg_parallel`."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import itertools
import json
import os
import stat
import struct
from typing import NamedTuple
import weakref
import torch
import comfy.conds
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.patcher_extension

from .. import _facade as _qf_fac_mp
from ..runtime_policy import _engine_facade as qfe
from ..introspection import safetensors_header as _qfh
qf_sol = _qf_fac_mp.import_root_module("qf_sol", __name__)
from . import batch_algebra as _qf_batch_alg
from ..runtime_policy import cache_registry as _qf_cache_reg
from ..runtime_policy import refine_wire as _qf_refine_wire
from ..runtime_policy import sampler_policy as _qf_sampler_policy



_QF_SAMPLING_GEOMETRY = ContextVar("quantfunc_sampling_geometry", default=None)
_QF_ACTIVE_SAMPLER = _qf_sampler_policy._QF_ACTIVE_SAMPLER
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
    from .. import _facade as _qf_fmg; _qfmg = _qf_fmg.import_root_module('qf_multigpu', __name__)  # noqa: PLC0415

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

# Extra free-VRAM cushion above stage need required to skip proactive soft_empty_cache().
_SOFT_EMPTY_SKIP_EXTRA_HEADROOM_BYTES = 1 << 30

# Absolute free-VRAM floor required to skip proactive soft_empty_cache().
_SOFT_EMPTY_SKIP_MIN_FREE_BYTES = 2 << 30

# Continuous proportional headroom divisor (eff_total // 12) for skipping proactive soft_empty_cache().
_SOFT_EMPTY_SKIP_HEADROOM_DIVISOR = 12

# Upper bound on safetensors JSON header read at trust boundary.
_ST_HEADER_MAX_BYTES = 64 * 1024 * 1024

# Tensor rank of 4-D [B, C, H, W] reference latents passed to qf_xfm_step_refs.
_STEP_REF_LATENT_NDIM = 4


def read_safetensors_header(path, tag, max_bytes=None):
    """Read and validate a safetensors JSON header dict; returns {} for absent or 0-length stub files."""
    limit = _ST_HEADER_MAX_BYTES if max_bytes is None else int(max_bytes)
    try:
        st = os.stat(path)
    except OSError:
        return {}
    if not stat.S_ISREG(st.st_mode) or st.st_size < struct.calcsize("<Q"):
        return {}
    try:
        hdr, _data_start, _file_size = _qfh.read_safetensors_header_cached(
            path, max_bytes=limit, strict=False
        )
    except OSError:
        return {}
    except ValueError as exc:
        msg = str(exc)
        if "header length is 0" in msg or "too small" in msg:
            return {}
        raise RuntimeError(f"qf_native {tag}: {exc}: {path}") from exc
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
    return os.path.join(_qf_fac_mp.PLUGIN_ROOT, config_reldir)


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

LORA_HELP_URL = "https://www.quantfunc.com/docs/lora-convert"
LORA_CONVERT_URL = LORA_HELP_URL
NATIVE_LORA_NODE = "QuantFunc Native LoRA"
QF_LORA_STACK_ATTR = "_qf_lora_stack"
QF_LORA_REBUILD_ATTR = "_qf_rebuild"
_PREPARE_SAMPLING_WRAPPER_KEY = "quantfunc.prepare_sampling_evict"


class _BgPreloadCancelled(Exception):
    """Internal control-flow signal when a background DiT preload is cancelled prior to cache publication."""


class _EngineCacheAcquisition:
    """Atomic cache lookup/publication transaction for one lazy consumer."""

    cancelled_exc = _BgPreloadCancelled

    def __init__(self, consumer, *, abort_check=None, publish_guard=None):
        self.consumer = consumer
        self.abort_check = abort_check
        self.publish_guard = publish_guard
        self._pin_rollbacks = []

    def is_aborted(self):
        fn = self.abort_check
        return bool(callable(fn) and fn())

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
def _engine_cache_acquisition(consumer, *, abort_check=None, publish_guard=None):
    current = _QF_ENGINE_CACHE_ACQUISITION.get()
    if current is not None:
        if current.consumer is not consumer:
            raise RuntimeError("nested QuantFunc cache acquisition changed consumer identity")
        yield current
        return
    acquisition = _EngineCacheAcquisition(
        consumer, abort_check=abort_check, publish_guard=publish_guard
    )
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


def _has_ample_vram_headroom_to_skip_soft_empty(
    devices,
    needed_free_bytes,
    *,
    evicted_since_last=False,
    vram_budget_bytes=0,
    resident_bytes=0,
):
    """Return True only when every target CUDA device has ample non-tight VRAM headroom."""
    if evicted_since_last:
        return False
    if needed_free_bytes is None or isinstance(needed_free_bytes, bool):
        return False
    try:
        needed = int(needed_free_bytes)
    except (TypeError, ValueError):
        return False
    if needed <= 0:
        return False
    if vram_budget_bytes is None or isinstance(vram_budget_bytes, bool):
        budget = 0
    else:
        try:
            budget = max(0, int(vram_budget_bytes))
        except (TypeError, ValueError):
            return False
    if resident_bytes is None or isinstance(resident_bytes, bool):
        resident = 0
    else:
        try:
            resident = max(0, int(resident_bytes))
        except (TypeError, ValueError):
            return False
    _torch = globals().get("torch")
    if _torch is None or not _torch.cuda.is_available():
        return False
    raw_devs = devices if isinstance(devices, (list, tuple, set)) else (devices,)
    norm_devs = []
    for item in raw_devs:
        nd = _normalize_cuda_device(item)
        if nd is not None:
            norm_devs.append(nd)
    if not norm_devs:
        return False
    mem_fn = getattr(qfe, "_cuda_mem_get_info", None)
    if not callable(mem_fn):
        return False
    for d in norm_devs:
        try:
            phys_free, phys_total = mem_fn(_torch, d)
        except Exception:  # noqa: BLE001
            return False
        if phys_free is None or phys_total is None or phys_total <= 0:
            return False
        eff_total = min(phys_total, budget) if budget > 0 else phys_total
        if eff_total <= 0:
            return False
        try:
            reserved_d = int(_torch.cuda.memory_reserved(d))
            alloc_d = int(_torch.cuda.memory_allocated(d))
        except Exception:  # noqa: BLE001
            return False
        excess_cache = max(0, reserved_d - alloc_d)
        if excess_cache >= _TORCH_CACHE_SOFT_EMPTY_MIN_BYTES:
            return False
        extra_headroom = max(
            _SOFT_EMPTY_SKIP_EXTRA_HEADROOM_BYTES,
            eff_total // _SOFT_EMPTY_SKIP_HEADROOM_DIVISOR,
        )
        required_free = max(needed + extra_headroom, _SOFT_EMPTY_SKIP_MIN_FREE_BYTES)
        if budget > 0:
            used_est = max(resident, alloc_d)
            eff_free = min(phys_free, max(0, budget - used_est))
        else:
            eff_free = phys_free
        if eff_free < required_free:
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
        cur_acq_fn = globals().get("_current_engine_cache_acquisition")
        acq = cur_acq_fn() if callable(cur_acq_fn) else None
        if acq is not None and callable(getattr(acq, "is_aborted", None)):
            p_guard = getattr(acq, "publish_guard", None)
            if callable(p_guard):
                with p_guard():
                    if acq.is_aborted():
                        return eng, ckey
            elif acq.is_aborted():
                return eng, ckey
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


class _StubCondBase:
    """Minimal cond stub used only when comfy.conds is unavailable at call time."""

    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return self.__class__(cond)

    def process_cond(self, batch_size, device=None, **kwargs):
        return self._copy_with(self.cond)

    def size(self):
        return list(self.cond.shape) if torch.is_tensor(self.cond) else [1]

    def can_concat(self, other):
        return type(self) is type(other) and getattr(self, "cond", None) == getattr(other, "cond", None)

    def concat(self, others):
        return [self.cond] + [o.cond for o in others]


def _get_cond_regular_base():
    base = getattr(getattr(comfy, "conds", None), "CONDRegular", None)
    return base if isinstance(base, type) else _StubCondBase


def _get_cond_constant_base():
    base = getattr(getattr(comfy, "conds", None), "CONDConstant", None)
    return base if isinstance(base, type) else _StubCondBase


def _validate_ctx_len(val):
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"_QFCfgCtxLensCond requires positive int (got {type(val).__name__}: {val!r})")
    if val <= 0:
        raise ValueError(f"_QFCfgCtxLensCond requires positive int > 0 (got {val!r})")
    return int(val)


class _QFCfgCrossAttnCondMixin:
    """3-D B=1 cross-attention wrapper allowing unequal seq_len concat for CFG-parallel pairs."""

    def can_concat(self, other):
        reg_base = _get_cond_regular_base()
        if not (
            isinstance(other, _QFCfgCrossAttnCondMixin)
            or (reg_base is not _StubCondBase and type(other) is reg_base)
        ):
            return False
        t0 = self.cond
        t1 = getattr(other, "cond", None)
        if not (torch.is_tensor(t0) and torch.is_tensor(t1)):
            return False
        if t0.ndim != 3 or t1.ndim != 3:
            return False
        if int(t0.shape[0]) < 1 or int(t0.shape[0]) != int(t1.shape[0]):
            return False
        if int(t0.shape[1]) < 1 or int(t1.shape[1]) < 1:
            return False
        if int(t0.shape[2]) != int(t1.shape[2]):
            return False
        return t0.dtype == t1.dtype and t0.device == t1.device

    def concat(self, others):
        tensors = [self.cond] + [o.cond for o in others]
        max_seq = max(int(t.shape[1]) for t in tensors)
        if all(int(t.shape[1]) == max_seq for t in tensors):
            return torch.cat(tensors, dim=0)
        padded = []
        for t in tensors:
            seq = int(t.shape[1])
            if seq < max_seq:
                pad = torch.zeros(
                    (int(t.shape[0]), max_seq - seq, int(t.shape[2])),
                    dtype=t.dtype,
                    device=t.device,
                )
                t = torch.cat([t, pad], dim=1)
            padded.append(t)
        return torch.cat(padded, dim=0)


class _QFCfgCtxLensCondMixin:
    """Carries unpadded per-branch cross-attention sequence lengths across cond concat."""

    def __init__(self, cond):
        if isinstance(cond, (tuple, list)):
            if not cond:
                raise ValueError("_QFCfgCtxLensCond sequence must be non-empty")
            norm = tuple(_validate_ctx_len(v) for v in cond)
        else:
            norm = _validate_ctx_len(cond)
        super().__init__(norm)

    def can_concat(self, other):
        return isinstance(other, _QFCfgCtxLensCondMixin)

    def concat(self, others):
        out = []
        for item in (self, *others):
            val = item.cond
            if isinstance(val, (tuple, list)):
                out.extend(_validate_ctx_len(v) for v in val)
            else:
                out.append(_validate_ctx_len(val))
        return tuple(out)


_CFG_CROSSATTN_COND_CACHE = {}
_CFG_CTX_LENS_COND_CACHE = {}


def _get_cfg_crossattn_cond_cls():
    base = _get_cond_regular_base()
    cls = _CFG_CROSSATTN_COND_CACHE.get(base)
    if cls is None:
        class _QFCfgCrossAttnCond(_QFCfgCrossAttnCondMixin, base):
            pass

        cls = _QFCfgCrossAttnCond
        _CFG_CROSSATTN_COND_CACHE[base] = cls
    return cls


def _get_cfg_ctx_lens_cond_cls():
    base = _get_cond_constant_base()
    cls = _CFG_CTX_LENS_COND_CACHE.get(base)
    if cls is None:
        class _QFCfgCtxLensCond(_QFCfgCtxLensCondMixin, base):
            pass

        cls = _QFCfgCtxLensCond
        _CFG_CTX_LENS_COND_CACHE[base] = cls
    return cls


_QFCfgCrossAttnCond = _get_cfg_crossattn_cond_cls()
_QFCfgCtxLensCond = _get_cfg_ctx_lens_cond_cls()
