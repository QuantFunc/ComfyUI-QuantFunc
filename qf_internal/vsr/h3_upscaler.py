"""Pure-PyTorch 2D/3D neural latent upscaler for MiniMax-H3 two-stage workflows.

Adapted from LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (MIT License).
Copyright (c) 2026 LBH-123-AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Weights (minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors, Apache-2.0)
are downloaded separately by the user into ComfyUI/models/latent_upscale_models/.
"""

from .. import _facade as _qf_fac_vsr

import atexit
from collections import OrderedDict
from ..capi import abi_helpers as _cabi
import json
import logging
import math
import os
import re
import stat
import struct
import threading
from types import SimpleNamespace

try:
    _qfc = _qf_fac_vsr.import_root_module('qf_capi', __name__)
    from ..runtime_policy import _engine_facade as _qfe
    from ..introspection import safetensors_header as _qfh
    _log = _qfe.logger(__name__)
except Exception:  # noqa: BLE001
    try:
        _qfc = _qf_fac_vsr.import_root_module('qf_capi', __name__)
        from ..runtime_policy import _engine_facade as _qfe
        from ..introspection import safetensors_header as _qfh
        _log = _qfe.logger(__name__)
    except Exception:  # noqa: BLE001
        _qfc = None
        _qfe = None
        _qfh = None
        _log = logging.getLogger(__name__)

try:
    _qfmg = _qf_fac_vsr.import_root_module('qf_multigpu', __name__)
except Exception:  # noqa: BLE001
    try:
        _qfmg = _qf_fac_vsr.import_root_module('qf_multigpu', __name__)
    except Exception:  # noqa: BLE001
        _qfmg = None

LATENT_UPSCALE_FOLDER = "latent_upscale_models"
UPSCALE_MODEL_NONE = "none"
RECOMMENDED_UPSCALER_FILENAME = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
RECOMMENDED_UPSCALER_URL = "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler"

SHARPNESS_MIN = 1
SHARPNESS_MAX = 6
SHARPNESS_DEFAULT = 1
DEFAULT_CHUNK_FRAMES = 32
_MAX_MODEL_CACHE_ENTRIES = 1
_NATIVE_UPSCALER_CACHE_MAX_ENTRIES = 2
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024

_ALLOWED_SAFETENSORS_DTYPES = frozenset({"F16", "BF16", "F32", "F8_E4M3", "F8_E5M2"})
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_IN_BLOCK_RE = re.compile(r"^resizer\.in_blocks\.(\d+)\.")
_OUT_BLOCK_RE = re.compile(r"^resizer\.out_blocks\.(\d+)\.")
_IN_BLOCK_3D_RE = re.compile(r"^in_blocks\.(\d+)\.(.+)$")
_OUT_BLOCK_3D_RE = re.compile(r"^out_blocks\.(\d+)\.(.+)$")
_NN_CLASS_NAMES = frozenset(
    {
        "FourierScaleEmbedding2D",
        "ResBlockEmb",
        "TemporalConv",
        "LatentResizer",
        "VideoLatentResizer",
        "ResBlockEmb3D",
        "TemporalConv3D",
        "LatentResizer3D",
    }
)

_NN_CLASSES = None
_NN_LOCK = threading.Lock()
_MODEL_CACHE = OrderedDict()
_MODEL_CACHE_IN_USE = {}
_MODEL_CACHE_LOCK = threading.Lock()


def _release_cached_upscaler(model):
    """Release one active borrow on a cached PyTorch upscaler module."""
    if model is None:
        return
    mid = id(model)
    with _MODEL_CACHE_LOCK:
        cur = _MODEL_CACHE_IN_USE.get(mid, 0) - 1
        if cur <= 0:
            _MODEL_CACHE_IN_USE.pop(mid, None)
        else:
            _MODEL_CACHE_IN_USE[mid] = cur


class _CachedUpscalerEntry:
    """Thread-safe exclusive-borrow holder for one cached native qf_upscaler_t handle."""

    __slots__ = ("key", "lib", "handle", "lock", "in_use", "retired", "poisoned")

    def __init__(self, key, lib, handle):
        self.key = key
        self.lib = lib
        self.handle = handle
        self.lock = threading.Lock()
        self.in_use = 0
        self.retired = False
        self.poisoned = False


_NATIVE_UPSCALER_CACHE = OrderedDict()
_NATIVE_UPSCALER_CACHE_LOCK = threading.Lock()
_NATIVE_UPSCALER_CREATE_LOCK = threading.Lock()


def _upscaler_lib_identity(lib):
    if _qfe is not None and callable(getattr(_qfe, "library_identity", None)):
        ident = _qfe.library_identity(lib)
        try:
            hash(ident)
            return ident
        except TypeError:
            pass
    return ("id", id(lib))


def _upscaler_cache_key(lib, model_path, dev_id, cfg_bytes):
    raw_path = os.fspath(model_path)
    if _qfh is not None and callable(getattr(_qfh, "_canon_cache_path", None)):
        canon_path = _qfh._canon_cache_path(raw_path)  # noqa: SLF001
    else:
        try:
            canon_path = os.path.normcase(os.path.realpath(raw_path))
        except OSError:
            canon_path = os.path.normcase(os.path.abspath(raw_path))
    try:
        st = os.stat(raw_path)
        if _qfh is not None and callable(getattr(_qfh, "_stat4", None)):
            sig = _qfh._stat4(st)  # noqa: SLF001
        else:
            sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        sig = (0, 0, 0, 0)
    # Keep dev_id at index 4 to preserve existing entry.key[4] contract.
    return (_upscaler_lib_identity(lib), canon_path, sig[:2], sig[2:], int(dev_id), bytes(cfg_bytes))


def _destroy_upscaler_entry(entry):
    if entry is None or entry.handle is None:
        return
    try:
        entry.lib.qf_upscaler_destroy(entry.handle)
    except Exception:  # noqa: BLE001
        pass
    finally:
        entry.handle = None


def _clear_torch_cuda_cache(mm_mod, torch_mod, *, soft_empty=False):
    if soft_empty and mm_mod is not None and callable(getattr(mm_mod, "soft_empty_cache", None)):
        mm_mod.soft_empty_cache()
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
        try:
            if cuda_mod.is_available():
                cuda_mod.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _evict_idle_native_upscalers():
    """Retire and destroy all idle cached native upscaler entries; return evicted count."""
    to_destroy = []
    with _NATIVE_UPSCALER_CACHE_LOCK:
        for k, ev_entry in list(_NATIVE_UPSCALER_CACHE.items()):
            if ev_entry.in_use == 0:
                _NATIVE_UPSCALER_CACHE.pop(k, None)
                ev_entry.retired = True
                to_destroy.append(ev_entry)
    for ev_entry in to_destroy:
        _destroy_upscaler_entry(ev_entry)
    return len(to_destroy)


def _borrow_native_upscaler(
    lib,
    key,
    c_params,
    spec,
    *,
    run_dev,
    require_native,
    keep_patchers=None,
    mm_mod=None,
    torch_mod=None,
):
    with _NATIVE_UPSCALER_CACHE_LOCK:
        entry = _NATIVE_UPSCALER_CACHE.get(key)
        if entry is not None and not entry.retired and not entry.poisoned and entry.handle is not None:
            _NATIVE_UPSCALER_CACHE.move_to_end(key)
            entry.in_use += 1
            return entry

    oom_code = getattr(_qfc, "QF_ERR_OOM", None)
    with _NATIVE_UPSCALER_CREATE_LOCK:
        with _NATIVE_UPSCALER_CACHE_LOCK:
            entry = _NATIVE_UPSCALER_CACHE.get(key)
            if entry is not None and not entry.retired and not entry.poisoned and entry.handle is not None:
                _NATIVE_UPSCALER_CACHE.move_to_end(key)
                entry.in_use += 1
                return entry

        est_fn = getattr(lib, "qf_upscaler_estimate_vram", None)
        reclaim_fn = getattr(_qfe, "reclaim_comfy_vram_for_stage", None) if _qfe is not None else None
        need = 0
        if callable(est_fn) and callable(reclaim_fn):
            est = _qfc.QFVramEstimate(struct_size=_cabi.sizeof(_qfc.QFVramEstimate))
            est_st = int(est_fn(_cabi.byref(c_params), _cabi.byref(est)))
            if est_st == _qfc.QF_ERR_AUTH:
                raise RuntimeError(
                    _qfe._format_license_auth_error(  # noqa: SLF001
                        _qfe.last_err(lib),
                        f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                        emit_event=True,
                    )
                )
            if est_st == spec.ok_status:
                need = int(est.resident_weight_bytes or 0) + int(est.working_set_floor_bytes or 0)
                if need > 0:
                    reclaim_fn(need, run_dev, keep_patchers=keep_patchers)

        evicted_idle_upscalers = False
        released_keep_patchers = False
        for _c_attempt in (0, 1, 2):
            handle = _cabi.c_void_p()
            st = lib.qf_upscaler_create(_cabi.byref(c_params), _cabi.byref(handle))
            if oom_code is not None and st == oom_code:
                if not evicted_idle_upscalers:
                    evicted_idle_upscalers = True
                    if _evict_idle_native_upscalers() > 0:
                        _clear_torch_cuda_cache(mm_mod, torch_mod, soft_empty=True)
                        continue
                if not released_keep_patchers and keep_patchers and callable(reclaim_fn):
                    released_keep_patchers = True
                    fallback_need = (
                        need
                        if need > 0
                        else (
                            (_qfe.cuda_total_vram_bytes(run_dev) if _qfe is not None else 0)
                            or (_qfe.QF_UINT64_MAX if _qfe is not None else (1 << 64) - 1)
                        )
                    )
                    reclaim_fn(fallback_need, run_dev, keep_patchers=())
                    _clear_torch_cuda_cache(mm_mod, torch_mod, soft_empty=True)
                    continue
            break
        if st == _qfc.QF_ERR_AUTH:
            raise RuntimeError(
                _qfe._format_license_auth_error(  # noqa: SLF001
                    _qfe.last_err(lib),
                    f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                    emit_event=True,
                )
            )
        if st == spec.err_unsupported or not handle:
            detail = _qfe.last_err(lib)
            if require_native:
                raise RuntimeError(f"qf_upscaler_create failed (status {st}): {detail}")
            _log.info("[qf_native] H3 latent upscaler native create skipped (%s); using PyTorch fallback", detail)
            return None
        if st != spec.ok_status:
            raise RuntimeError(f"qf_upscaler_create failed (status {st}): {_qfe.last_err(lib)}")

        new_entry = _CachedUpscalerEntry(key, lib, _cabi.c_void_p(handle.value))
        new_entry.in_use = 1
        to_destroy = []
        with _NATIVE_UPSCALER_CACHE_LOCK:
            _NATIVE_UPSCALER_CACHE[key] = new_entry
            _NATIVE_UPSCALER_CACHE.move_to_end(key)
            while len(_NATIVE_UPSCALER_CACHE) > _NATIVE_UPSCALER_CACHE_MAX_ENTRIES:
                _ev_k, ev_entry = _NATIVE_UPSCALER_CACHE.popitem(last=False)
                ev_entry.retired = True
                if ev_entry.in_use == 0:
                    to_destroy.append(ev_entry)
        for ev_entry in to_destroy:
            _destroy_upscaler_entry(ev_entry)
        return new_entry


def _release_native_upscaler(entry, *, invalidate=False, poison=False):
    if entry is None:
        return False
    do_destroy = False
    with _NATIVE_UPSCALER_CACHE_LOCK:
        if poison:
            entry.poisoned = True
            invalidate = True
        if invalidate:
            entry.retired = True
            if _NATIVE_UPSCALER_CACHE.get(entry.key) is entry:
                _NATIVE_UPSCALER_CACHE.pop(entry.key, None)
        entry.in_use = max(0, int(entry.in_use) - 1)
        if entry.retired and entry.in_use == 0:
            do_destroy = True
    if do_destroy:
        _destroy_upscaler_entry(entry)
    return do_destroy


def clear_native_upscaler_cache():
    """Retire all cached native upscaler handles and destroy idle entries safely."""
    to_destroy = []
    with _NATIVE_UPSCALER_CACHE_LOCK:
        entries = list(_NATIVE_UPSCALER_CACHE.values())
        _NATIVE_UPSCALER_CACHE.clear()
        for entry in entries:
            entry.retired = True
            if entry.in_use == 0:
                to_destroy.append(entry)
    for entry in to_destroy:
        _destroy_upscaler_entry(entry)


def active_upscaler_cuda_device_indices():
    """Return CUDA device indices currently held by cached native or PyTorch upscalers."""
    indices = set()
    with _NATIVE_UPSCALER_CACHE_LOCK:
        for entry in _NATIVE_UPSCALER_CACHE.values():
            if not entry.retired and not entry.poisoned and entry.handle is not None:
                try:
                    did = int(entry.key[4])
                    if did >= 0:
                        indices.add(did)
                except (IndexError, TypeError, ValueError):
                    pass
    with _MODEL_CACHE_LOCK:
        for mod in _MODEL_CACHE.values():
            try:
                for p in mod.parameters():
                    dev = getattr(p, "device", None)
                    if getattr(dev, "type", None) == "cuda":
                        indices.add(int(dev.index or 0))
                    break
            except Exception:  # noqa: BLE001
                pass
    return indices


def unload_native_upscaler_cache_vram(device_id=None):
    """Soft-offload VRAM of idle cached native upscalers (lock-safe, non-blocking) and CPU-offload PyTorch cache."""
    borrowed = []
    with _NATIVE_UPSCALER_CACHE_LOCK:
        for entry in list(_NATIVE_UPSCALER_CACHE.values()):
            if entry.in_use != 0 or entry.retired or entry.poisoned or entry.handle is None:
                continue
            if device_id is not None:
                try:
                    if int(entry.key[4]) != int(device_id):
                        continue
                except (IndexError, TypeError, ValueError):
                    continue
            entry.in_use += 1
            borrowed.append(entry)

    total_freed = 0
    u64_max = _qfe.QF_UINT64_MAX if _qfe is not None else (1 << 64) - 1
    oom_code = getattr(_qfc, "QF_ERR_OOM", 3) if _qfc is not None else 3
    ok_code = getattr(_qfc, "QF_OK", 0) if _qfc is not None else 0
    for entry in borrowed:
        invalidate = False
        if not entry.lock.acquire(blocking=False):
            _release_native_upscaler(entry, invalidate=False)
            continue
        try:
            if not entry.retired and not entry.poisoned and entry.handle is not None:
                ul_fn = getattr(entry.lib, "qf_upscaler_unload_vram", None)
                if callable(ul_fn):
                    freed = _cabi.c_uint64(0)
                    st = int(ul_fn(entry.handle, _cabi.c_uint64(u64_max), _cabi.byref(freed)))
                    if st == ok_code:
                        total_freed += int(freed.value)
                    elif st == oom_code:
                        invalidate = True
        except Exception as exc:  # noqa: BLE001
            _log.warning("[qf_native] H3 latent upscaler VRAM unload skipped: %s", exc)
        finally:
            entry.lock.release()
            _release_native_upscaler(entry, invalidate=invalidate)

    py_borrowed = []
    with _MODEL_CACHE_LOCK:
        for mod in list(_MODEL_CACHE.values()):
            mid = id(mod)
            if _MODEL_CACHE_IN_USE.get(mid, 0) != 0:
                continue
            _MODEL_CACHE_IN_USE[mid] = _MODEL_CACHE_IN_USE.get(mid, 0) + 1
            py_borrowed.append(mod)
    for mod in py_borrowed:
        mlock = getattr(mod, "_qf_exec_lock", None)
        acquired = False
        if mlock is not None:
            acquired = mlock.acquire(blocking=False)
            if not acquired:
                _release_cached_upscaler(mod)
                continue
        try:
            p0 = next(iter(mod.parameters()), None)
            dev = getattr(p0, "device", None) if p0 is not None else None
            if getattr(dev, "type", None) == "cuda":
                if device_id is None or int(dev.index or 0) == int(device_id):
                    import torch as _torch  # noqa: PLC0415
                    with _torch.inference_mode(False), _torch.no_grad():
                        mod.to("cpu")
        except Exception:  # noqa: BLE001
            pass
        finally:
            if acquired and mlock is not None:
                mlock.release()
            _release_cached_upscaler(mod)
    return total_freed


atexit.register(clear_native_upscaler_cache)


def validate_sharpness(sharpness):
    """Validate integer sharpness tier in [SHARPNESS_MIN, SHARPNESS_MAX]."""
    if isinstance(sharpness, bool) or not isinstance(sharpness, int):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: sharpness must be an int in "
            f"[{SHARPNESS_MIN}, {SHARPNESS_MAX}], got {sharpness!r}"
        )
    if sharpness < SHARPNESS_MIN or sharpness > SHARPNESS_MAX:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: sharpness={sharpness} must be in "
            f"[{SHARPNESS_MIN}, {SHARPNESS_MAX}]"
        )
    return int(sharpness)


def latent_upscale_model_choices(folder_paths_mod=None):
    """Return dropdown choices ['none', *.safetensors] from ComfyUI latent_upscale_models."""
    if folder_paths_mod is None:
        return [UPSCALE_MODEL_NONE]
    try:
        files = folder_paths_mod.get_filename_list(LATENT_UPSCALE_FOLDER)
    except Exception:  # noqa: BLE001
        return [UPSCALE_MODEL_NONE]
    filtered = sorted(
        {
            f
            for f in (files or ())
            if isinstance(f, str)
            and f != UPSCALE_MODEL_NONE
            and f.lower().endswith(".safetensors")
        }
    )
    return [UPSCALE_MODEL_NONE] + filtered


def validate_upscale_model_name(model_name):
    """Validate relative .safetensors model name before any folder_paths lookup."""
    if not isinstance(model_name, str):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model must be a string, "
            f"got {type(model_name).__name__}"
        )
    if not model_name or model_name != model_name.strip():
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model must be a non-empty filename "
            f"without leading/trailing whitespace, got {model_name!r}"
        )
    if "\x00" in model_name:
        raise ValueError(
            "QuantFunc MiniMax-H3 Latent Upscale: upscale_model must not contain NUL bytes"
        )
    if _DRIVE_PREFIX_RE.match(model_name):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: drive-prefixed path is not allowed: {model_name!r}"
        )
    if os.path.isabs(model_name) or model_name.startswith(("/", "\\")):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: absolute or UNC path is not allowed: {model_name!r}"
        )
    if os.sep != "\\" and "\\" in model_name:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: backslash is not allowed in model path: {model_name!r}"
        )
    norm = model_name.replace("\\", "/") if os.sep == "\\" else model_name
    parts = norm.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: invalid path segment in upscale_model: {model_name!r}"
            )
    base = parts[-1]
    if not base.endswith(".safetensors"):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model must end with '.safetensors', "
            f"got {model_name!r}"
        )
    stem = base[: -len(".safetensors")]
    if not stem or not stem.strip():
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model must have a non-empty filename stem, "
            f"got {model_name!r}"
        )
    return tuple(parts)


def _verify_candidate_path(candidate, real_roots, model_name):
    """Verify an existing candidate path is a regular file confined within registered roots."""
    if os.path.isdir(candidate):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model {model_name!r} resolves to a directory, "
            f"not a .safetensors file"
        )
    if os.path.islink(candidate) and not os.path.exists(candidate):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model {model_name!r} is a broken symlink"
        )
    if not os.path.isfile(candidate):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model {model_name!r} is not a regular file"
        )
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
            f"QuantFunc MiniMax-H3 Latent Upscale: upscale_model {model_name!r} resolves outside "
            f"registered {LATENT_UPSCALE_FOLDER} directories"
        )
    return cand_real


def resolve_latent_upscale_model_path(model_name, folder_paths_mod=None):
    """Resolve upscale_model to a validated real file path, or None for 'none'."""
    if model_name == UPSCALE_MODEL_NONE:
        return None
    parts = validate_upscale_model_name(model_name)
    rel_os = os.path.join(*parts)
    rel_posix = "/".join(parts)

    fp = folder_paths_mod
    if fp is None:
        try:
            import folder_paths as fp  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            fp = None

    roots = []
    if fp is not None and hasattr(fp, "get_folder_paths"):
        try:
            raw_roots = fp.get_folder_paths(LATENT_UPSCALE_FOLDER)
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
            return _verify_candidate_path(candidate, real_roots, model_name)

    if fp is not None and hasattr(fp, "get_full_path"):
        full = None
        for rel_try in (rel_posix, rel_os):
            try:
                full = fp.get_full_path(LATENT_UPSCALE_FOLDER, rel_try)
            except Exception:  # noqa: BLE001
                full = None
            if full:
                break
        if full and os.path.lexists(full):
            return _verify_candidate_path(full, real_roots, model_name)

    raise FileNotFoundError(
        f"QuantFunc MiniMax-H3 Latent Upscale: model {model_name!r} was not found in "
        f"ComfyUI/models/{LATENT_UPSCALE_FOLDER}/. "
        f"Download {RECOMMENDED_UPSCALER_FILENAME} from {RECOMMENDED_UPSCALER_URL} "
        f"into ComfyUI/models/{LATENT_UPSCALE_FOLDER}/, "
        f"or set upscale_model to '{UPSCALE_MODEL_NONE}' to use classic latent interpolation."
    )


def _read_safetensors_header(path):
    """Read and validate safetensors JSON header without mapping tensor payload bytes."""
    try:
        st = os.stat(path)
    except OSError as exc:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: failed to read safetensors file: {exc}"
        ) from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: safetensors path is not a regular file: {path!r}"
        )
    st_size = st.st_size
    if st_size < 8:
        raise ValueError(
            "QuantFunc MiniMax-H3 Latent Upscale: truncated safetensors header (< 8 bytes)"
        )
    if _qfh is not None and callable(getattr(_qfh, "read_safetensors_header_cached", None)):
        try:
            header, data_start, st_size = _qfh.read_safetensors_header_cached(
                path, max_bytes=_MAX_SAFETENSORS_HEADER_BYTES, strict=False
            )
            header_len = data_start - 8
        except ValueError as exc:
            msg = str(exc)
            if "header length is 0" in msg:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: invalid safetensors header size "
                    f"0 bytes (allowed 1..{_MAX_SAFETENSORS_HEADER_BYTES})"
                ) from exc
            if "exceeds" in msg and "byte limit" in msg:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: invalid safetensors header size "
                    f"({msg}; allowed 1..{_MAX_SAFETENSORS_HEADER_BYTES})"
                ) from exc
            if "truncated safetensors header" in msg:
                if ">" in msg:
                    raise ValueError(
                        "QuantFunc MiniMax-H3 Latent Upscale: safetensors header exceeds file size"
                    ) from exc
                raise ValueError(
                    "QuantFunc MiniMax-H3 Latent Upscale: incomplete safetensors header read"
                ) from exc
            if "too small" in msg:
                raise ValueError(
                    "QuantFunc MiniMax-H3 Latent Upscale: truncated safetensors header (< 8 bytes)"
                ) from exc
            if "invalid safetensors header JSON" in msg:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: corrupt safetensors JSON header: {exc}"
                ) from exc
            if "must be a JSON object" in msg:
                raise ValueError(
                    "QuantFunc MiniMax-H3 Latent Upscale: safetensors header must be a JSON object"
                ) from exc
            raise ValueError(f"QuantFunc MiniMax-H3 Latent Upscale: {exc}") from exc
        except OSError as exc:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: failed to read safetensors file: {exc}"
            ) from exc
    else:
        try:
            with open(path, "rb") as fh:
                st_size = os.fstat(fh.fileno()).st_size
                raw_len = fh.read(8)
                if len(raw_len) < 8:
                    raise ValueError(
                        "QuantFunc MiniMax-H3 Latent Upscale: truncated safetensors header (< 8 bytes)"
                    )
                try:
                    header_len = struct.unpack("<Q", raw_len)[0]
                except struct.error as exc:
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: malformed safetensors header length: {exc}"
                    ) from exc
                if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(
                        f"QuantFunc MiniMax-H3 Latent Upscale: invalid safetensors header size "
                        f"{header_len} bytes (allowed 1..{_MAX_SAFETENSORS_HEADER_BYTES})"
                    )
                if 8 + header_len > st_size:
                    raise ValueError(
                        "QuantFunc MiniMax-H3 Latent Upscale: safetensors header exceeds file size"
                    )
                raw_hdr = fh.read(header_len)
                if len(raw_hdr) != header_len:
                    raise ValueError(
                        "QuantFunc MiniMax-H3 Latent Upscale: incomplete safetensors header read"
                    )
        except ValueError:
            raise
        except OSError as exc:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: failed to read safetensors file: {exc}"
            ) from exc

        try:
            header = json.loads(raw_hdr.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: corrupt safetensors JSON header: {exc}"
            ) from exc

        if not isinstance(header, dict):
            raise ValueError("QuantFunc MiniMax-H3 Latent Upscale: safetensors header must be a JSON object")

    meta = {}
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: malformed safetensors tensor entry {key!r}"
            )
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or dtype not in _ALLOWED_SAFETENSORS_DTYPES:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: unsupported tensor dtype {dtype!r} for {key!r} "
                f"(expected one of {sorted(_ALLOWED_SAFETENSORS_DTYPES)})"
            )
        shape = entry.get("shape")
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
        ):
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: malformed tensor shape {shape!r} for {key!r}"
            )
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or 8 + header_len + offsets[1] > st_size
        ):
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: invalid data_offsets {offsets!r} for {key!r}"
            )
        meta[key] = (dtype, tuple(shape))

    if not meta:
        raise ValueError("QuantFunc MiniMax-H3 Latent Upscale: safetensors file contains no tensors")
    return meta


def _validate_arch_bounds(cfg):
    """Enforce anti-DoS structural limits on 2D/3D upscaler architecture configs before allocation."""
    max_in_channels = 256
    max_channels = 1024
    max_embed_dim = 1024
    max_blocks = 32
    allowed_temporal_kernels = (1, 3, 5, 7)

    def _check_int_range(name, val, lo, hi):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: {name}={val!r} exceeds allowed structural range "
                f"[{lo}, {hi}]"
            )

    _check_int_range("in_channels", cfg["in_channels"], 1, max_in_channels)
    _check_int_range("channels", cfg["channels"], 1, max_channels)
    _check_int_range("embed_dim", cfg["embed_dim"], 1, max_embed_dim)
    _check_int_range("in_blocks", cfg["in_blocks"], 1, max_blocks)
    _check_int_range("out_blocks", cfg["out_blocks"], 1, max_blocks)
    _check_int_range("temporal_every", cfg["temporal_every"], 0, max_blocks)

    tk = cfg["temporal_kernel"]
    if isinstance(tk, bool) or not isinstance(tk, int) or tk not in allowed_temporal_kernels:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: temporal_kernel={tk!r} must be one of "
            f"{list(allowed_temporal_kernels)}"
        )
    if cfg.get("arch") == "2d":
        emb_in = 4 * cfg["num_frequencies"] + cfg["tier_dim"]
        _check_int_range("embed_in_dim", emb_in, 4, max_embed_dim)


def _build_expected_shapes(cfg):
    """Build exact expected key -> shape map for the validated 2D VideoLatentResizer architecture."""
    in_ch = cfg["in_channels"]
    ch = cfg["channels"]
    emb_dim = cfg["embed_dim"]
    emb_in = 4 * cfg["num_frequencies"] + cfg["tier_dim"]
    expected = {
        "resizer.embed.linear.0.weight": (emb_dim, emb_in),
        "resizer.embed.linear.0.bias": (emb_dim,),
        "resizer.embed.linear.2.weight": (emb_dim, emb_dim),
        "resizer.embed.linear.2.bias": (emb_dim,),
        "resizer.conv_in.weight": (ch, in_ch, 3, 3),
        "resizer.conv_in.bias": (ch,),
        "resizer.norm_out.weight": (ch,),
        "resizer.norm_out.bias": (ch,),
        "resizer.conv_out.weight": (in_ch, ch, 3, 3),
        "resizer.conv_out.bias": (in_ch,),
    }
    for prefix, count in (("resizer.in_blocks", cfg["in_blocks"]), ("resizer.out_blocks", cfg["out_blocks"])):
        for i in range(count):
            expected[f"{prefix}.{i}.in_layers.0.weight"] = (ch,)
            expected[f"{prefix}.{i}.in_layers.0.bias"] = (ch,)
            expected[f"{prefix}.{i}.in_layers.2.weight"] = (ch, ch, 3, 3)
            expected[f"{prefix}.{i}.in_layers.2.bias"] = (ch,)
            expected[f"{prefix}.{i}.emb_layers.1.weight"] = (2 * ch, emb_dim)
            expected[f"{prefix}.{i}.emb_layers.1.bias"] = (2 * ch,)
            expected[f"{prefix}.{i}.out_norm.weight"] = (ch,)
            expected[f"{prefix}.{i}.out_norm.bias"] = (ch,)
            expected[f"{prefix}.{i}.out_layers.2.weight"] = (ch, ch, 3, 3)
            expected[f"{prefix}.{i}.out_layers.2.bias"] = (ch,)
    if cfg["temporal_every"] > 0:
        tk = cfg["temporal_kernel"]
        for j in (0, 1):
            expected[f"temporal_blocks.{j}.norm.weight"] = (ch,)
            expected[f"temporal_blocks.{j}.norm.bias"] = (ch,)
            expected[f"temporal_blocks.{j}.dwconv.weight"] = (ch, 1, tk, 1, 1)
            expected[f"temporal_blocks.{j}.dwconv.bias"] = (ch,)
            expected[f"temporal_blocks.{j}.pwconv.weight"] = (ch, ch, 1, 1, 1)
            expected[f"temporal_blocks.{j}.pwconv.bias"] = (ch,)
    return expected


def _build_expected_shapes_3d(cfg):
    """Build exact expected key -> shape map for the validated 3D LatentResizer3D architecture."""
    in_ch = cfg["in_channels"]
    ch = cfg["channels"]
    emb_dim = cfg["embed_dim"]
    te = cfg["temporal_every"]
    tk = cfg["temporal_kernel"]
    expected = {
        "conv_in.weight": (ch, in_ch, 3, 3, 3),
        "conv_in.bias": (ch,),
        "embed.0.weight": (emb_dim, 1),
        "embed.0.bias": (emb_dim,),
        "embed.2.weight": (emb_dim, emb_dim),
        "embed.2.bias": (emb_dim,),
        "norm_out.weight": (ch,),
        "norm_out.bias": (ch,),
        "conv_out.weight": (in_ch, ch, 3, 3, 3),
        "conv_out.bias": (in_ch,),
    }
    for prefix, count in (("in_blocks", cfg["in_blocks"]), ("out_blocks", cfg["out_blocks"])):
        mod_idx = 0
        for b_idx in range(count):
            expected[f"{prefix}.{mod_idx}.in_layers.0.weight"] = (ch,)
            expected[f"{prefix}.{mod_idx}.in_layers.0.bias"] = (ch,)
            expected[f"{prefix}.{mod_idx}.in_layers.2.weight"] = (ch, ch, 3, 3, 3)
            expected[f"{prefix}.{mod_idx}.in_layers.2.bias"] = (ch,)
            expected[f"{prefix}.{mod_idx}.emb_layers.1.weight"] = (2 * ch, emb_dim)
            expected[f"{prefix}.{mod_idx}.emb_layers.1.bias"] = (2 * ch,)
            expected[f"{prefix}.{mod_idx}.out_norm.weight"] = (ch,)
            expected[f"{prefix}.{mod_idx}.out_norm.bias"] = (ch,)
            expected[f"{prefix}.{mod_idx}.out_layers.2.weight"] = (ch, ch, 3, 3, 3)
            expected[f"{prefix}.{mod_idx}.out_layers.2.bias"] = (ch,)
            mod_idx += 1
            if te > 0 and b_idx % te == 0:
                expected[f"{prefix}.{mod_idx}.norm.weight"] = (ch,)
                expected[f"{prefix}.{mod_idx}.norm.bias"] = (ch,)
                expected[f"{prefix}.{mod_idx}.dwconv.weight"] = (ch, 1, tk, 1, 1)
                expected[f"{prefix}.{mod_idx}.dwconv.bias"] = (ch,)
                expected[f"{prefix}.{mod_idx}.pwconv.weight"] = (ch, ch, 1, 1, 1)
                expected[f"{prefix}.{mod_idx}.pwconv.bias"] = (ch,)
                mod_idx += 1
    return expected


def _verify_expected_shapes(shapes, expected):
    """Fail-closed key-set and per-tensor shape check against expected checkpoint schema."""
    missing = sorted(set(expected) - set(shapes))
    unexpected = sorted(set(shapes) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: checkpoint key mismatch "
            f"(missing={len(missing)} {missing[:4]}, unexpected={len(unexpected)} {unexpected[:4]})"
        )
    bad_shapes = [(k, shapes[k], expected[k]) for k in expected if shapes[k] != expected[k]]
    if bad_shapes:
        k, got, want = bad_shapes[0]
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: tensor shape mismatch for {k!r}: got {got}, expected {want}"
        )


def _expected_3d_block_tags(num_res, temporal_every):
    tags = []
    for idx in range(num_res):
        tags.append("R")
        if temporal_every > 0 and idx % temporal_every == 0:
            tags.append("T")
    return tags


def _res_positions_with_temporal(tags):
    pos = []
    res_idx = -1
    for tag in tags:
        if tag == "R":
            res_idx += 1
        else:
            if res_idx < 0 or (pos and pos[-1] == res_idx):
                return None
            pos.append(res_idx)
    return pos


def _detect_3d_arch_from_shapes(shapes, expected_in_channels=None):
    """Validate 3D LatentResizer3D architecture purely from safetensors header shapes."""
    required_core = (
        "conv_in.weight",
        "conv_in.bias",
        "conv_out.weight",
        "conv_out.bias",
        "norm_out.weight",
        "norm_out.bias",
        "embed.0.weight",
        "embed.0.bias",
        "embed.2.weight",
        "embed.2.bias",
    )
    missing_core = [k for k in required_core if k not in shapes]
    if missing_core:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: incompatible 3D checkpoint (missing required keys: "
            f"{missing_core[:5]})"
        )

    cin_shape = shapes["conv_in.weight"]
    cout_shape = shapes["conv_out.weight"]
    if len(cin_shape) != 5 or len(cout_shape) != 5:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: expected 5D conv_in/conv_out weights for 3D upscaler, "
            f"got {cin_shape} and {cout_shape}"
        )
    channels, in_channels, kt_in, kh_in, kw_in = cin_shape
    if (
        channels <= 0
        or in_channels <= 0
        or (kt_in, kh_in, kw_in) != (3, 3, 3)
        or cout_shape != (in_channels, channels, 3, 3, 3)
    ):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: incompatible 3D conv_in/conv_out shapes "
            f"{cin_shape} vs {cout_shape}"
        )
    if expected_in_channels is not None and in_channels != expected_in_channels:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: checkpoint expects {in_channels} latent channels, "
            f"got {expected_in_channels}"
        )

    emb_shape = shapes["embed.0.weight"]
    if len(emb_shape) != 2 or emb_shape[0] <= 0 or emb_shape[1] != 1:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: invalid 3D embed.0.weight shape {emb_shape} (expected [E, 1])"
        )
    embed_dim = emb_shape[0]

    res_subkeys = frozenset(
        {
            "in_layers.0.weight",
            "in_layers.0.bias",
            "in_layers.2.weight",
            "in_layers.2.bias",
            "emb_layers.1.weight",
            "emb_layers.1.bias",
            "out_norm.weight",
            "out_norm.bias",
            "out_layers.2.weight",
            "out_layers.2.bias",
        }
    )
    temp_subkeys = frozenset(
        {
            "norm.weight",
            "norm.bias",
            "dwconv.weight",
            "dwconv.bias",
            "pwconv.weight",
            "pwconv.bias",
        }
    )

    def _parse_block_list(pattern, label):
        grouped = {}
        for key in shapes:
            m = pattern.match(key)
            if m:
                grouped.setdefault(int(m.group(1)), set()).add(m.group(2))
        if not grouped or set(grouped) != set(range(len(grouped))):
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: non-contiguous or empty 3D {label} indices "
                f"{sorted(grouped)}"
            )
        tags = []
        dw_keys = []
        for idx in range(len(grouped)):
            subs = grouped[idx]
            if subs == res_subkeys:
                tags.append("R")
            elif subs == temp_subkeys:
                tags.append("T")
                dw_keys.append(f"{label}.{idx}.dwconv.weight")
            else:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: malformed 3D {label}.{idx} subkey set"
                )
        return tags, dw_keys

    in_tags, in_dw_keys = _parse_block_list(_IN_BLOCK_3D_RE, "in_blocks")
    out_tags, out_dw_keys = _parse_block_list(_OUT_BLOCK_3D_RE, "out_blocks")
    in_res_count = in_tags.count("R")
    out_res_count = out_tags.count("R")
    if in_res_count <= 0 or out_res_count <= 0:
        raise ValueError("QuantFunc MiniMax-H3 Latent Upscale: 3D checkpoint has no residual blocks")

    all_dw_keys = in_dw_keys + out_dw_keys
    if all_dw_keys:
        in_tpos = _res_positions_with_temporal(in_tags)
        out_tpos = _res_positions_with_temporal(out_tags)
        if in_tpos is None or out_tpos is None:
            raise ValueError(
                "QuantFunc MiniMax-H3 Latent Upscale: invalid 3D temporal block placement in in_blocks/out_blocks"
            )
        if len(in_tpos) >= 2:
            temporal_every = in_tpos[1] - in_tpos[0]
        elif len(out_tpos) >= 2:
            temporal_every = out_tpos[1] - out_tpos[0]
        else:
            temporal_every = max(2, in_res_count, out_res_count)
        if (
            temporal_every <= 0
            or _expected_3d_block_tags(in_res_count, temporal_every) != in_tags
            or _expected_3d_block_tags(out_res_count, temporal_every) != out_tags
        ):
            raise ValueError(
                "QuantFunc MiniMax-H3 Latent Upscale: inconsistent 3D temporal block interleaving"
            )
        dw0 = shapes[all_dw_keys[0]]
        if len(dw0) != 5:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: expected 5D 3D temporal dwconv weight, got {dw0}"
            )
        temporal_kernel = dw0[2]
        if dw0 != (channels, 1, temporal_kernel, 1, 1) or any(shapes[k] != dw0 for k in all_dw_keys):
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: inconsistent 3D temporal dwconv weight shapes ({dw0})"
            )
    else:
        temporal_every = 0
        temporal_kernel = 1

    cfg = {
        "arch": "3d",
        "in_channels": in_channels,
        "channels": channels,
        "in_blocks": in_res_count,
        "out_blocks": out_res_count,
        "embed_dim": embed_dim,
        "temporal_every": temporal_every,
        "temporal_kernel": temporal_kernel,
    }
    _validate_arch_bounds(cfg)
    expected = _build_expected_shapes_3d(cfg)
    _verify_expected_shapes(shapes, expected)
    return cfg, expected


def _detect_arch_from_header(header_meta, expected_in_channels=None):
    """Validate 2D VideoLatentResizer or 3D LatentResizer3D architecture purely from safetensors header."""
    if not isinstance(header_meta, dict) or not header_meta:
        raise ValueError("QuantFunc MiniMax-H3 Latent Upscale: empty safetensors header metadata")

    prefixed = [k for k in header_meta if k.startswith("upscaler.")]
    if prefixed and len(prefixed) != len(header_meta):
        raise ValueError(
            "QuantFunc MiniMax-H3 Latent Upscale: checkpoint mixes 'upscaler.'-prefixed and unprefixed keys"
        )
    strip_prefix = "upscaler." if prefixed else ""

    shapes = {}
    for raw_k, entry in header_meta.items():
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
            dtype, shape = entry
            if dtype not in _ALLOWED_SAFETENSORS_DTYPES:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: unsupported tensor dtype {dtype!r} for {raw_k!r}"
                )
        else:
            shape = tuple(entry)
        shapes[raw_k[len(strip_prefix):]] = tuple(shape)

    has_2d = "resizer.conv_in.weight" in shapes
    has_3d = "conv_in.weight" in shapes
    if has_2d and has_3d:
        raise ValueError(
            "QuantFunc MiniMax-H3 Latent Upscale: checkpoint mixes 2D ('resizer.conv_in.weight') "
            "and 3D ('conv_in.weight') keys"
        )
    if has_3d:
        cfg, expected = _detect_3d_arch_from_shapes(shapes, expected_in_channels=expected_in_channels)
        return cfg, strip_prefix, expected

    required_core = (
        "resizer.conv_in.weight",
        "resizer.conv_in.bias",
        "resizer.conv_out.weight",
        "resizer.conv_out.bias",
        "resizer.norm_out.weight",
        "resizer.norm_out.bias",
        "resizer.embed.linear.0.weight",
        "resizer.embed.linear.0.bias",
        "resizer.embed.linear.2.weight",
        "resizer.embed.linear.2.bias",
    )
    missing_core = [k for k in required_core if k not in shapes]
    if missing_core:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: incompatible checkpoint (missing required keys: "
            f"{missing_core[:5]}); expected MiniMax-H3 2D/3D latent upscaler ({RECOMMENDED_UPSCALER_FILENAME})"
        )

    cin_shape = shapes["resizer.conv_in.weight"]
    cout_shape = shapes["resizer.conv_out.weight"]
    if len(cin_shape) != 4 or len(cout_shape) != 4:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: expected 4D conv_in/conv_out weights, "
            f"got {cin_shape} and {cout_shape}"
        )
    channels, in_channels, kh_in, kw_in = cin_shape
    if (
        channels <= 0
        or in_channels <= 0
        or (kh_in, kw_in) != (3, 3)
        or cout_shape != (in_channels, channels, 3, 3)
    ):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: incompatible conv_in/conv_out shapes "
            f"{cin_shape} vs {cout_shape}"
        )
    if expected_in_channels is not None and in_channels != expected_in_channels:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: checkpoint expects {in_channels} latent channels, "
            f"got {expected_in_channels}"
        )

    emb_shape = shapes["resizer.embed.linear.0.weight"]
    if len(emb_shape) != 2 or emb_shape[0] <= 0 or emb_shape[1] <= 0:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: invalid embed.linear.0.weight shape {emb_shape}"
        )
    embed_dim, embed_in_dim = emb_shape
    if embed_in_dim == 96:
        num_frequencies, tier_dim = 16, 32
    elif embed_in_dim % 6 == 0 and embed_in_dim % 4 != 0:
        num_frequencies = embed_in_dim // 6
        tier_dim = 2 * num_frequencies
    elif embed_in_dim % 4 == 0:
        num_frequencies = embed_in_dim // 4
        tier_dim = 0
    else:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: unsupported embed input width {embed_in_dim}"
        )

    in_ids, out_ids = set(), set()
    for k in shapes:
        m = _IN_BLOCK_RE.match(k)
        if m:
            in_ids.add(int(m.group(1)))
        m = _OUT_BLOCK_RE.match(k)
        if m:
            out_ids.add(int(m.group(1)))
    if not in_ids or in_ids != set(range(len(in_ids))):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: non-contiguous or empty resizer.in_blocks indices {sorted(in_ids)}"
        )
    if not out_ids or out_ids != set(range(len(out_ids))):
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: non-contiguous or empty resizer.out_blocks indices {sorted(out_ids)}"
        )

    has_temporal = any(k.startswith("temporal_blocks.") for k in shapes)
    if has_temporal:
        dw0 = shapes.get("temporal_blocks.0.dwconv.weight")
        dw1 = shapes.get("temporal_blocks.1.dwconv.weight")
        if dw0 is None or dw1 is None or len(dw0) != 5 or dw0 != dw1:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: invalid temporal_blocks dwconv weights ({dw0}, {dw1})"
            )
        temporal_kernel = dw0[2]
        if temporal_kernel < 1 or temporal_kernel % 2 == 0 or dw0 != (channels, 1, temporal_kernel, 1, 1):
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: invalid temporal kernel shape {dw0} "
                f"(kernel must be odd >= 1)"
            )
        temporal_every = 2
    else:
        temporal_every = 0
        temporal_kernel = 1

    cfg = {
        "arch": "2d",
        "in_channels": in_channels,
        "channels": channels,
        "in_blocks": len(in_ids),
        "out_blocks": len(out_ids),
        "embed_dim": embed_dim,
        "num_frequencies": num_frequencies,
        "tier_dim": tier_dim,
        "temporal_every": temporal_every,
        "temporal_kernel": temporal_kernel,
    }
    _validate_arch_bounds(cfg)
    expected = _build_expected_shapes(cfg)
    _verify_expected_shapes(shapes, expected)
    return cfg, strip_prefix, expected


def _ensure_nn_classes():
    """Lazily define PyTorch nn.Module classes so this module imports cleanly without torch."""
    global _NN_CLASSES
    if _NN_CLASSES is not None:
        return _NN_CLASSES
    with _NN_LOCK:
        if _NN_CLASSES is not None:
            return _NN_CLASSES
        import torch  # noqa: PLC0415
        import torch.nn as nn  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        class _FP32GroupNorm(nn.GroupNorm):
            """GroupNorm that always accumulates normalization statistics in float32."""

            def forward(self, input):
                if (
                    input.dtype == torch.float32
                    and (self.weight is None or self.weight.dtype == torch.float32)
                    and (self.bias is None or self.bias.dtype == torch.float32)
                ):
                    return super().forward(input)
                w = self.weight.float() if self.weight is not None else None
                b = self.bias.float() if self.bias is not None else None
                return F.group_norm(input.float(), self.num_groups, w, b, self.eps).to(dtype=input.dtype)

        def _group_norm(ch):
            groups = 32 if (ch >= 32 and ch % 32 == 0) else ch
            return _FP32GroupNorm(groups, ch)

        def _zero_module(module):
            with torch.no_grad():
                for p in module.parameters():
                    if not p.is_meta:
                        p.zero_()
            return module

        class FourierScaleEmbedding2D(nn.Module):
            """Dual-axis scale_h/scale_w Fourier embedding with optional sharpness tier."""

            def __init__(self, embed_dim, num_frequencies=16, tier_dim=0):
                super().__init__()
                self.num_frequencies = int(num_frequencies)
                self.tier_dim = int(tier_dim)
                in_dim = 4 * self.num_frequencies + self.tier_dim
                self.linear = nn.Sequential(
                    nn.Linear(in_dim, embed_dim),
                    nn.SiLU(),
                    nn.Linear(embed_dim, embed_dim),
                )
                if self.tier_dim > 0 and not self.linear[0].weight.is_meta:
                    with torch.no_grad():
                        self.linear[0].weight[:, 4 * self.num_frequencies :].zero_()

            def forward(self, scale_h, scale_w, tier=None):
                dev = self.linear[0].weight.device
                if isinstance(scale_h, (float, int)):
                    scale_h = torch.tensor([float(scale_h)], device=dev, dtype=torch.float32)
                else:
                    scale_h = scale_h.to(device=dev, dtype=torch.float32)
                if isinstance(scale_w, (float, int)):
                    scale_w = torch.tensor([float(scale_w)], device=dev, dtype=torch.float32)
                else:
                    scale_w = scale_w.to(device=dev, dtype=torch.float32)
                if scale_h.dim() == 0:
                    scale_h = scale_h.unsqueeze(0)
                if scale_w.dim() == 0:
                    scale_w = scale_w.unsqueeze(0)

                freqs = 2.0 ** torch.arange(self.num_frequencies, device=dev, dtype=torch.float32)
                phase_h = scale_h.unsqueeze(1) * freqs.unsqueeze(0)
                phase_w = scale_w.unsqueeze(1) * freqs.unsqueeze(0)
                emb_h = torch.cat([torch.sin(phase_h), torch.cos(phase_h)], dim=1)
                emb_w = torch.cat([torch.sin(phase_w), torch.cos(phase_w)], dim=1)
                emb = torch.cat([emb_h, emb_w], dim=1)

                if self.tier_dim > 0:
                    if tier is None:
                        t = torch.ones(scale_h.shape[0], device=dev, dtype=torch.float32)
                    elif isinstance(tier, (float, int)):
                        t = torch.full((scale_h.shape[0],), float(tier), device=dev, dtype=torch.float32)
                    else:
                        t = tier.to(device=dev, dtype=torch.float32)
                        if t.dim() == 0:
                            t = t.unsqueeze(0)
                    t = t - 1.0
                    tier_freqs = 2.0 ** torch.arange(self.tier_dim // 2, device=dev, dtype=torch.float32)
                    phase_t = t.unsqueeze(1) * tier_freqs.unsqueeze(0)
                    emb = torch.cat([emb, torch.sin(phase_t), torch.cos(phase_t)], dim=1)

                return self.linear(emb.to(self.linear[0].weight.dtype))

        class ResBlockEmb(nn.Module):
            """2D residual block conditioned on scale+sharpness AdaGN embedding."""

            def __init__(self, channels, emb_channels, out_channels=None):
                super().__init__()
                self.out_channels = out_channels or channels
                self.in_layers = nn.Sequential(
                    _group_norm(channels),
                    nn.SiLU(),
                    nn.Conv2d(channels, self.out_channels, 3, padding=1),
                )
                self.emb_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(emb_channels, 2 * self.out_channels),
                )
                self.out_norm = _group_norm(self.out_channels)
                self.out_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Identity(),
                    _zero_module(nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)),
                )
                self.skip = (
                    nn.Conv2d(channels, self.out_channels, 1)
                    if self.out_channels != channels
                    else nn.Identity()
                )

            def forward(self, x, emb):
                h = self.in_layers(x)
                emb_out = self.emb_layers(emb).to(h.dtype)
                while emb_out.ndim < h.ndim:
                    emb_out = emb_out[..., None]
                scale, shift = torch.chunk(emb_out, 2, dim=1)
                h = self.out_norm(h) * (1 + scale) + shift
                h = self.out_layers(h)
                return self.skip(x) + h

        class TemporalConv(nn.Module):
            """Depthwise+pointwise temporal 1D convolution over 5D [B, C, T, H, W] features."""

            def __init__(self, ch, ks=5):
                super().__init__()
                self.norm = _group_norm(ch)
                self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
                self.pwconv = _zero_module(nn.Conv3d(ch, ch, 1))

            def forward(self, x):
                b, c, t, h_dim, w_dim = x.shape
                h = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_dim, w_dim)
                h = self.norm(h)
                h = h.reshape(b, t, c, h_dim, w_dim).permute(0, 2, 1, 3, 4)
                return x + self.pwconv(self.dwconv(F.silu(h)))

        class LatentResizer(nn.Module):
            """2D LBH v1 latent upscaler backbone."""

            def __init__(
                self,
                in_channels=24,
                in_blocks=12,
                out_blocks=12,
                channels=640,
                embed_dim=128,
                num_frequencies=16,
                tier_dim=32,
            ):
                super().__init__()
                self.tier_dim = int(tier_dim)
                self.embed = FourierScaleEmbedding2D(embed_dim, num_frequencies, tier_dim=self.tier_dim)
                self.conv_in = nn.Conv2d(in_channels, channels, 3, padding=1)
                self.in_blocks = nn.ModuleList(
                    [ResBlockEmb(channels, embed_dim) for _ in range(in_blocks)]
                )
                self.out_blocks = nn.ModuleList(
                    [ResBlockEmb(channels, embed_dim) for _ in range(out_blocks)]
                )
                self.norm_out = _group_norm(channels)
                self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)

            def forward(self, x, scale_h=None, scale_w=None, target_hw=None, tier=None):
                if target_hw is not None:
                    size = (int(target_hw[0]), int(target_hw[1]))
                elif scale_h is not None and scale_w is not None:
                    size = (int(round(x.shape[-2] * scale_h)), int(round(x.shape[-1] * scale_w)))
                else:
                    return x
                if size == (x.shape[-2], x.shape[-1]):
                    return x
                if scale_h is None:
                    scale_h = size[0] / x.shape[-2]
                if scale_w is None:
                    scale_w = size[1] / x.shape[-1]

                emb = self.embed(scale_h, scale_w, tier=tier)
                emb_exp = emb.expand(x.shape[0], -1)
                h = self.conv_in(x)
                for block in self.in_blocks:
                    h = block(h, emb_exp)
                h = F.interpolate(h, size=size, mode="bilinear", align_corners=False)
                for block in self.out_blocks:
                    h = block(h, emb_exp)
                return self.conv_out(F.silu(self.norm_out(h)))

        class VideoLatentResizer(nn.Module):
            """5D video latent upscaler with shared TemporalConv blocks and exact-RF chunking."""

            def __init__(
                self,
                in_channels=24,
                in_blocks=12,
                out_blocks=12,
                channels=640,
                embed_dim=128,
                num_frequencies=16,
                tier_dim=32,
                temporal_every=2,
                temporal_kernel=5,
            ):
                super().__init__()
                _validate_arch_bounds(
                    {
                        "arch": "2d",
                        "in_channels": in_channels,
                        "channels": channels,
                        "in_blocks": in_blocks,
                        "out_blocks": out_blocks,
                        "embed_dim": embed_dim,
                        "num_frequencies": num_frequencies,
                        "tier_dim": tier_dim,
                        "temporal_every": temporal_every,
                        "temporal_kernel": temporal_kernel,
                    }
                )
                self.resizer = LatentResizer(
                    in_channels=in_channels,
                    in_blocks=in_blocks,
                    out_blocks=out_blocks,
                    channels=channels,
                    embed_dim=embed_dim,
                    num_frequencies=num_frequencies,
                    tier_dim=tier_dim,
                )
                self.temporal_every = int(temporal_every)
                self.temporal_blocks = nn.ModuleList()
                if self.temporal_every > 0:
                    self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))
                    self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))

            def temporal_overlap(self):
                """Exact total temporal receptive-field half-width in latent frames."""
                if len(self.temporal_blocks) == 0 or self.temporal_every <= 0:
                    return 0
                tk = int(self.temporal_blocks[0].dwconv.weight.shape[2])
                radius = tk // 2
                n_temporal = sum(
                    1 for i in range(len(self.resizer.in_blocks)) if i % self.temporal_every == 0
                )
                if len(self.temporal_blocks) > 1:
                    n_temporal += sum(
                        1 for i in range(len(self.resizer.out_blocks)) if i % self.temporal_every == 0
                    )
                return radius * n_temporal

            def forward(
                self,
                x,
                scale=None,
                target_hw=None,
                enable_chunking=True,
                chunk_frames=None,
                tier=None,
            ):
                b, c, t, h_in, w_in = x.shape
                if target_hw is not None:
                    size = (int(target_hw[0]), int(target_hw[1]))
                elif scale is not None:
                    size = (int(round(h_in * scale)), int(round(w_in * scale)))
                else:
                    size = (h_in, w_in)

                overlap = self.temporal_overlap()
                chunk = max(1, int(chunk_frames)) if chunk_frames else DEFAULT_CHUNK_FRAMES

                if not enable_chunking or len(self.temporal_blocks) == 0 or t <= chunk + overlap:
                    return self._forward_full(x, size, tier=tier)

                out_full = torch.empty((b, c, t, size[0], size[1]), device=x.device, dtype=x.dtype)
                start = 0
                while start < t:
                    seg_start = start
                    seg_end = min(t, start + chunk)
                    lo = max(0, seg_start - overlap)
                    hi = min(t, seg_end + overlap)
                    seg = x[:, :, lo:hi].contiguous()
                    seg_out = self._forward_full(seg, size, tier=tier)
                    s0 = seg_start - lo
                    out_full[:, :, seg_start:seg_end] = seg_out[:, :, s0 : s0 + (seg_end - seg_start)]
                    start += chunk
                    del seg, seg_out
                return out_full

            def _forward_full(self, x, size, tier=None):
                b, c, t, h_in, w_in = x.shape
                x_flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_in, w_in)
                scale_h = size[0] / h_in
                scale_w = size[1] / w_in

                if len(self.temporal_blocks) == 0:
                    out = self.resizer(x_flat, scale_h=scale_h, scale_w=scale_w, target_hw=size, tier=tier)
                    return out.reshape(b, t, c, size[0], size[1]).permute(0, 2, 1, 3, 4)

                emb = self.resizer.embed(scale_h, scale_w, tier=tier)
                emb_bt = emb.expand(b * t, -1)
                out = self.resizer.conv_in(x_flat)

                for i, block in enumerate(self.resizer.in_blocks):
                    out = block(out, emb_bt)
                    if i % self.temporal_every == 0:
                        _, ch, cur_h, cur_w = out.shape
                        out_3d = out.reshape(b, t, ch, cur_h, cur_w).permute(0, 2, 1, 3, 4)
                        out_3d = self.temporal_blocks[0](out_3d)
                        out = out_3d.permute(0, 2, 1, 3, 4).reshape(b * t, ch, cur_h, cur_w)

                out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)

                for i, block in enumerate(self.resizer.out_blocks):
                    out = block(out, emb_bt)
                    if i % self.temporal_every == 0 and len(self.temporal_blocks) > 1:
                        _, ch, cur_h, cur_w = out.shape
                        out_3d = out.reshape(b, t, ch, cur_h, cur_w).permute(0, 2, 1, 3, 4)
                        out_3d = self.temporal_blocks[1](out_3d)
                        out = out_3d.permute(0, 2, 1, 3, 4).reshape(b * t, ch, cur_h, cur_w)

                out = self.resizer.conv_out(F.silu(self.resizer.norm_out(out)))
                return out.reshape(b, t, c, size[0], size[1]).permute(0, 2, 1, 3, 4)

        class ResBlockEmb3D(nn.Module):
            """3D residual block conditioned on scalar spatial scale embedding."""

            def __init__(self, channels, emb_channels, out_channels=None):
                super().__init__()
                self.out_channels = out_channels or channels
                self.in_layers = nn.Sequential(
                    _group_norm(channels),
                    nn.SiLU(),
                    nn.Conv3d(channels, self.out_channels, 3, padding=1),
                )
                self.emb_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(emb_channels, 2 * self.out_channels),
                )
                self.out_norm = _group_norm(self.out_channels)
                self.out_layers = nn.Sequential(
                    nn.SiLU(),
                    nn.Identity(),
                    _zero_module(nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1)),
                )
                self.skip = (
                    nn.Conv3d(channels, self.out_channels, 1)
                    if self.out_channels != channels
                    else nn.Identity()
                )

            def forward(self, x, emb):
                h = self.in_layers(x)
                emb_out = self.emb_layers(emb).to(h.dtype)
                while emb_out.ndim < h.ndim:
                    emb_out = emb_out[..., None]
                scale, shift = torch.chunk(emb_out, 2, dim=1)
                h = self.out_norm(h) * (1 + scale) + shift
                h = self.out_layers(h)
                return self.skip(x) + h

        class TemporalConv3D(nn.Module):
            """Depthwise+pointwise temporal 3D convolution with 5D GroupNorm."""

            def __init__(self, ch, ks=5):
                super().__init__()
                self.norm = _group_norm(ch)
                self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
                self.pwconv = _zero_module(nn.Conv3d(ch, ch, 1))

            def forward(self, x):
                h = F.silu(self.norm(x))
                return x + self.pwconv(self.dwconv(h))

        class LatentResizer3D(nn.Module):
            """5D volumetric latent upscaler with trilinear interpolation and overlap-blended chunking."""

            def __init__(
                self,
                in_channels=24,
                in_blocks=12,
                out_blocks=12,
                channels=512,
                embed_dim=64,
                temporal_every=2,
                temporal_kernel=5,
            ):
                super().__init__()
                _validate_arch_bounds(
                    {
                        "arch": "3d",
                        "in_channels": in_channels,
                        "channels": channels,
                        "in_blocks": in_blocks,
                        "out_blocks": out_blocks,
                        "embed_dim": embed_dim,
                        "temporal_every": temporal_every,
                        "temporal_kernel": temporal_kernel,
                    }
                )
                self.temporal_every = int(temporal_every)
                self.temporal_kernel = int(temporal_kernel)
                self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
                self.embed = nn.Sequential(
                    nn.Linear(1, embed_dim),
                    nn.SiLU(),
                    nn.Linear(embed_dim, embed_dim),
                )
                self.in_blocks = nn.ModuleList()
                for b_idx in range(in_blocks):
                    self.in_blocks.append(ResBlockEmb3D(channels, embed_dim))
                    if self.temporal_every > 0 and b_idx % self.temporal_every == 0:
                        self.in_blocks.append(TemporalConv3D(channels, temporal_kernel))
                self.out_blocks = nn.ModuleList()
                for b_idx in range(out_blocks):
                    self.out_blocks.append(ResBlockEmb3D(channels, embed_dim))
                    if self.temporal_every > 0 and b_idx % self.temporal_every == 0:
                        self.out_blocks.append(TemporalConv3D(channels, temporal_kernel))
                self.norm_out = _group_norm(channels)
                self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

            def temporal_overlap(self):
                """Temporal kernel width used as overlap halo for linear-blended chunking."""
                for block in list(self.in_blocks) + list(self.out_blocks):
                    if isinstance(block, TemporalConv3D):
                        return int(block.dwconv.weight.shape[2])
                return 5

            def forward(
                self,
                x,
                scale=None,
                target_hw=None,
                target_size=None,
                enable_chunking=True,
                chunk_frames=None,
                tier=None,
            ):
                _ = tier
                b, c, t, h_in, w_in = x.shape
                if target_size is not None:
                    t_out, h_out, w_out = int(target_size[0]), int(target_size[1]), int(target_size[2])
                elif target_hw is not None:
                    t_out, h_out, w_out = t, int(target_hw[0]), int(target_hw[1])
                elif scale is not None:
                    t_out = t
                    h_out = int(round(h_in * float(scale)))
                    w_out = int(round(w_in * float(scale)))
                else:
                    return x

                if (t_out, h_out, w_out) == (t, h_in, w_in):
                    return x

                scale_val = (
                    float(scale)
                    if scale is not None
                    else max(h_out / float(h_in), w_out / float(w_in))
                )
                chunk = max(1, int(chunk_frames)) if chunk_frames else DEFAULT_CHUNK_FRAMES
                overlap = self.temporal_overlap()

                if not enable_chunking or t <= chunk or t_out != t:
                    return self._forward_seg(x, scale_val, (t_out, h_out, w_out))

                x_padded = F.pad(x, (0, 0, 0, 0, overlap, overlap), mode="replicate")
                out_full = torch.zeros((b, c, t, h_out, w_out), device=x.device, dtype=torch.float32)
                weight_full = torch.zeros((1, 1, t, 1, 1), device=x.device, dtype=torch.float32)

                start = 0
                while start < t:
                    seg_start = start
                    seg_end = min(t, start + chunk)
                    out_start = max(0, seg_start - overlap)
                    out_end = min(t, seg_end + overlap)
                    lo = out_start
                    hi = out_end + 2 * overlap
                    seg = x_padded[:, :, lo:hi].contiguous()
                    seg_out = self._forward_seg(seg, scale_val, (hi - lo, h_out, w_out))
                    n_valid = out_end - out_start
                    valid_out = seg_out[:, :, overlap : overlap + n_valid]

                    weight = torch.ones(n_valid, device=x.device, dtype=torch.float32)
                    if seg_start > out_start:
                        blend_len = seg_start - out_start
                        weight[:blend_len] = (
                            torch.arange(1, blend_len + 1, device=x.device, dtype=torch.float32)
                            / (blend_len + 1)
                        )
                    if out_end > seg_end:
                        blend_len = out_end - seg_end
                        weight[-blend_len:] = (
                            torch.arange(blend_len, 0, -1, device=x.device, dtype=torch.float32)
                            / (blend_len + 1)
                        )
                    w = weight.view(1, 1, n_valid, 1, 1)
                    out_full[:, :, out_start:out_end] += valid_out.float() * w
                    weight_full[:, :, out_start:out_end] += w
                    start += chunk
                    del seg, seg_out, valid_out

                return (out_full / weight_full.clamp(min=1e-8)).to(dtype=x.dtype)

            def _forward_seg(self, x, scale, target_size):
                scale_emb = torch.tensor(
                    [[float(scale) - 1.0]], dtype=self.embed[0].weight.dtype, device=x.device
                )
                emb = self.embed(scale_emb)
                emb_exp = emb.expand(x.shape[0], -1)
                h = self.conv_in(x)
                for block in self.in_blocks:
                    if isinstance(block, ResBlockEmb3D):
                        h = block(h, emb_exp)
                    else:
                        h = block(h)
                h = F.interpolate(h, size=target_size, mode="trilinear", align_corners=False)
                for block in self.out_blocks:
                    if isinstance(block, ResBlockEmb3D):
                        h = block(h, emb_exp)
                    else:
                        h = block(h)
                h = F.silu(self.norm_out(h))
                return self.conv_out(h)

        _NN_CLASSES = {
            "FourierScaleEmbedding2D": FourierScaleEmbedding2D,
            "ResBlockEmb": ResBlockEmb,
            "TemporalConv": TemporalConv,
            "LatentResizer": LatentResizer,
            "VideoLatentResizer": VideoLatentResizer,
            "ResBlockEmb3D": ResBlockEmb3D,
            "TemporalConv3D": TemporalConv3D,
            "LatentResizer3D": LatentResizer3D,
        }
        globals().update(_NN_CLASSES)
        return _NN_CLASSES


def __getattr__(name):
    if name in _NN_CLASS_NAMES:
        return _ensure_nn_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def clear_upscaler_cache(_ctx=None):
    """Evict idle cached CPU neural upscaler instances while preserving actively borrowed entries."""
    removed = 0
    with _MODEL_CACHE_LOCK:
        for key, mod in list(_MODEL_CACHE.items()):
            if _MODEL_CACHE_IN_USE.get(id(mod), 0) > 0:
                continue
            _MODEL_CACHE.pop(key, None)
            removed += 1
    return removed


def _release_h3_upscaler_caches(ctx=None):
    removed = clear_upscaler_cache(ctx)
    clear_native_upscaler_cache()
    return removed


def _offload_h3_upscaler_vram(ctx=None):
    dev_id = getattr(ctx, "device_id", None) if ctx is not None else None
    return int(unload_native_upscaler_cache_vram(device_id=dev_id) or 0)


from ..runtime_policy import cache_registry as _qf_cache_reg_u
_qf_cache_reg_u.CACHE_REGISTRY.register_cache(
    "qf_h3_latent_upscaler.caches",
    offload_vram=_offload_h3_upscaler_vram,
    release_all=_release_h3_upscaler_caches,
    holds_gpu_resources=True,
    symbols=("_MODEL_CACHE", "_NATIVE_UPSCALER_CACHE"),
)


def _model_in_channels(model):
    conv_in = model.resizer.conv_in if hasattr(model, "resizer") else model.conv_in
    return int(conv_in.in_channels)


def _model_hidden_channels(model):
    conv_in = model.resizer.conv_in if hasattr(model, "resizer") else model.conv_in
    return int(conv_in.out_channels)


def _model_tier_dim(model):
    if hasattr(model, "resizer"):
        return int(getattr(model.resizer, "tier_dim", 0))
    return 0


def _load_cached_upscaler(path, expected_in_channels, compute_dtype, *, borrow=False):
    """Header-first validated, single-slot CPU-cached model loader keyed by (realpath, mtime, size, dtype)."""
    import torch  # noqa: PLC0415
    import safetensors  # noqa: PLC0415

    real_path = os.path.realpath(path)
    try:
        st = os.stat(real_path)
    except OSError as exc:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: cannot stat upscaler checkpoint {path!r}: {exc}"
        ) from exc

    cache_key = (real_path, int(st.st_mtime_ns), int(st.st_size), compute_dtype)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            model_in_ch = _model_in_channels(cached)
            if expected_in_channels is not None and model_in_ch != expected_in_channels:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: cached model expects {model_in_ch} channels, "
                    f"got {expected_in_channels}"
                )
            _MODEL_CACHE.move_to_end(cache_key)
            if borrow:
                mid = id(cached)
                _MODEL_CACHE_IN_USE[mid] = _MODEL_CACHE_IN_USE.get(mid, 0) + 1
            return cached

        header_meta = _read_safetensors_header(real_path)
        cfg, strip_prefix, expected_shapes = _detect_arch_from_header(
            header_meta, expected_in_channels=expected_in_channels
        )

        st_exc_types = tuple(
            t for t in (getattr(safetensors, "SafetensorError", None), OSError, RuntimeError) if t is not None
        )
        fp8_dtypes = tuple(
            dt
            for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
            if dt is not None
        )

        sd = {}
        with torch.inference_mode(False), torch.no_grad():
            try:
                with safetensors.safe_open(real_path, framework="pt", device="cpu") as sf:
                    for raw_k in header_meta:
                        t = sf.get_tensor(raw_k)
                        if fp8_dtypes and t.dtype in fp8_dtypes:
                            t = t.to(torch.float32)
                        if not t.is_floating_point():
                            raise ValueError(
                                f"QuantFunc MiniMax-H3 Latent Upscale: non-floating weight tensor {raw_k!r} ({t.dtype})"
                            )
                        if not bool(torch.isfinite(t).all()):
                            raise ValueError(
                                f"QuantFunc MiniMax-H3 Latent Upscale: non-finite values in weight tensor {raw_k!r}"
                            )
                        out_k = raw_k[len(strip_prefix):] if strip_prefix else raw_k
                        if tuple(t.shape) != expected_shapes[out_k]:
                            raise ValueError(
                                f"QuantFunc MiniMax-H3 Latent Upscale: loaded shape mismatch for {out_k!r}: "
                                f"{tuple(t.shape)} != {expected_shapes[out_k]}"
                            )
                        t_cast = t.to(dtype=compute_dtype)
                        if callable(getattr(t_cast, "is_inference", None)) and t_cast.is_inference():
                            t_cast = t_cast.clone()
                        sd[out_k] = t_cast
            except ValueError:
                raise
            except st_exc_types as exc:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: failed to load safetensors weights: {exc}"
                ) from exc

            nn_classes = _ensure_nn_classes()
            try:
                with torch.device("meta"):
                    if cfg.get("arch") == "3d":
                        model = nn_classes["LatentResizer3D"](
                            in_channels=cfg["in_channels"],
                            in_blocks=cfg["in_blocks"],
                            out_blocks=cfg["out_blocks"],
                            channels=cfg["channels"],
                            embed_dim=cfg["embed_dim"],
                            temporal_every=cfg["temporal_every"],
                            temporal_kernel=cfg["temporal_kernel"],
                        )
                    else:
                        model = nn_classes["VideoLatentResizer"](
                            in_channels=cfg["in_channels"],
                            in_blocks=cfg["in_blocks"],
                            out_blocks=cfg["out_blocks"],
                            channels=cfg["channels"],
                            embed_dim=cfg["embed_dim"],
                            num_frequencies=cfg["num_frequencies"],
                            tier_dim=cfg["tier_dim"],
                            temporal_every=cfg["temporal_every"],
                            temporal_kernel=cfg["temporal_kernel"],
                        )
                model.eval().requires_grad_(False)
                model.load_state_dict(sd, strict=True, assign=True)
                model.eval().requires_grad_(False)
            except RuntimeError as exc:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: strict weight binding failed: {exc}"
                ) from exc

        model._qf_exec_lock = threading.Lock()
        while len(_MODEL_CACHE) >= _MAX_MODEL_CACHE_ENTRIES:
            _MODEL_CACHE.popitem(last=False)
        _MODEL_CACHE[cache_key] = model
        if borrow:
            mid = id(model)
            _MODEL_CACHE_IN_USE[mid] = _MODEL_CACHE_IN_USE.get(mid, 0) + 1
        return model


def _get_minimax_norm_stats(expected_channels, device, dtype):
    """Read MiniMax-H3 VAE latent normalization stats dynamically from ComfyUI."""
    import torch  # noqa: PLC0415

    try:
        from comfy.ldm.minimax import vae as minimax_vae  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: failed to import comfy.ldm.minimax.vae: {exc}"
        ) from exc

    raw_mean = getattr(minimax_vae, "LATENTS_MEAN", None)
    raw_std = getattr(minimax_vae, "LATENTS_STD", None)

    def _validate_vec(vec, label, require_positive=False):
        if isinstance(vec, torch.Tensor):
            if vec.ndim != 1:
                raise ValueError(f"QuantFunc MiniMax-H3 Latent Upscale: {label} must be 1D")
            items = vec.detach().cpu().tolist()
        elif isinstance(vec, (list, tuple)):
            items = list(vec)
        else:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: comfy.ldm.minimax.vae.{label} is missing or invalid"
            )
        if len(items) != expected_channels:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: {label} length {len(items)} != {expected_channels}"
            )
        vals = []
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: {label} contains non-numeric entry {item!r}"
                )
            fval = float(item)
            if not math.isfinite(fval):
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: {label} contains non-finite value {item!r}"
                )
            if require_positive and fval <= 0.0:
                raise ValueError(
                    f"QuantFunc MiniMax-H3 Latent Upscale: {label} must be strictly > 0, got {fval!r}"
                )
            vals.append(fval)
        return torch.tensor(vals, device=device, dtype=dtype).view(1, expected_channels, 1, 1, 1)

    mean = _validate_vec(raw_mean, "LATENTS_MEAN", require_positive=False)
    std = _validate_vec(raw_std, "LATENTS_STD", require_positive=True)
    return mean, std


def _resolve_compute_dtype(dev, mm_mod=None):
    """Always run neural latent upscaler in float32 on CPU and GPU to protect GroupNorm stability."""
    import torch  # noqa: PLC0415

    _ = (dev, mm_mod)
    return torch.float32


def _query_free_memory(dev, mm_mod):
    """Safely query available accelerator bytes via ComfyUI model_management; return None if unavailable."""
    fn = getattr(mm_mod, "get_free_memory", None)
    if not callable(fn):
        return None
    try:
        val = fn(dev)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if not math.isfinite(float(val)) or val <= 0:
        return None
    return int(val)


def _chunk_overhead_frames(model):
    """Return worst-case per-chunk temporal halo/overlap frames beyond core chunk frames."""
    overlap = model.temporal_overlap() if hasattr(model, "temporal_overlap") else 0
    if overlap <= 0:
        return 0
    return 4 * overlap if hasattr(model, "_forward_seg") else 2 * overlap


def _resolve_adaptive_chunk_frames(
    model,
    video,
    target_hw,
    dev,
    compute_dtype,
    mm_mod,
    enable_chunking=True,
    chunk_frames=None,
):
    """Adapt temporal chunk size in [4, DEFAULT_CHUNK_FRAMES] based on available accelerator memory."""
    import torch  # noqa: PLC0415

    if chunk_frames is not None:
        return max(1, int(chunk_frames))
    if not enable_chunking or getattr(dev, "type", "cpu") == "cpu":
        return DEFAULT_CHUNK_FRAMES

    free_bytes = _query_free_memory(dev, mm_mod)
    if free_bytes is None:
        return DEFAULT_CHUNK_FRAMES

    min_chunk = 4
    elem_size = torch.tensor([], dtype=compute_dtype).element_size()
    weights_bytes = sum(p.numel() for p in model.parameters()) * elem_size
    b = int(video.shape[0])
    h_out, w_out = int(target_hw[0]), int(target_hw[1])
    channels = _model_hidden_channels(model)
    per_frame_act_bytes = max(1, 6 * b * channels * h_out * w_out * elem_size)
    act_budget = int(free_bytes * 0.75) - weights_bytes
    if act_budget <= 0:
        return min_chunk

    max_seg_frames = act_budget // per_frame_act_bytes
    overhead = _chunk_overhead_frames(model)
    return max(min_chunk, min(DEFAULT_CHUNK_FRAMES, int(max_seg_frames - overhead)))


def _free_vram_for_upscaler(
    model,
    video,
    target_hw,
    dev,
    compute_dtype,
    mm_mod,
    enable_chunking=True,
    chunk_frames=None,
):
    """Request ComfyUI VRAM headroom covering upscaler weights plus peak spatial/temporal activations."""
    import torch  # noqa: PLC0415

    elem_size = torch.tensor([], dtype=compute_dtype).element_size()
    weights_bytes = sum(p.numel() for p in model.parameters()) * elem_size
    b, _c, t, _h, _w = video.shape
    h_out, w_out = int(target_hw[0]), int(target_hw[1])
    channels = _model_hidden_channels(model)
    chunk = max(1, int(chunk_frames)) if chunk_frames else DEFAULT_CHUNK_FRAMES
    overlap = model.temporal_overlap() if hasattr(model, "temporal_overlap") else 0
    if not enable_chunking:
        eff_t = t
    elif hasattr(model, "_forward_seg"):
        eff_t = t if t <= chunk else min(t + 2 * overlap, chunk + 4 * overlap)
    else:
        eff_t = t if t <= chunk + overlap else min(t, chunk + 2 * overlap)
    activation_bytes = 6 * int(b) * int(eff_t) * channels * h_out * w_out * elem_size
    required_bytes = weights_bytes + activation_bytes
    mm_mod.free_memory(required_bytes, dev)
    return required_bytes


def _is_oom_exception(exc, torch_mod):
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _native_upscaler_spec():
    """Return ABI enums and env policy constants for qf_upscaler_* without adding module literals."""
    return SimpleNamespace(
        ok_status=0,
        err_oom=3,
        err_unsupported=8,
        dtype_fp32=0,
        dtype_fp16=1,
        dtype_bf16=2,
        flag_in_host=1 << 0,
        flag_out_host=1 << 1,
        valid_backends=("auto", "native", "python"),
        valid_dtypes=("auto", "fp32", "bf16", "fp16"),
    )


def _resolve_upscaler_env_backend():
    spec = _native_upscaler_spec()
    raw = os.environ.get("QF_UPSCALER_BACKEND", "auto")
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    if not mode:
        return "auto"
    if mode not in spec.valid_backends:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: QF_UPSCALER_BACKEND must be one of "
            f"{list(spec.valid_backends)}, got {raw!r}"
        )
    return mode


def _resolve_upscaler_env_dtype(dev, torch_mod):
    spec = _native_upscaler_spec()
    raw = os.environ.get("QF_UPSCALER_DTYPE", "auto")
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    if not mode:
        mode = "auto"
    if mode not in spec.valid_dtypes:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: QF_UPSCALER_DTYPE must be one of "
            f"{list(spec.valid_dtypes)}, got {raw!r}"
        )
    if mode == "fp32" or mode == "auto":
        return torch_mod.float32, spec.dtype_fp32
    if mode == "bf16":
        if getattr(dev, "type", "cpu") == "cuda" and _qfe is not None and callable(
            getattr(_qfe, "device_supports_native_bf16", None)
        ):
            if not _qfe.device_supports_native_bf16(dev):
                return torch_mod.float16, spec.dtype_fp16
        return torch_mod.bfloat16, spec.dtype_bf16
    return torch_mod.float16, spec.dtype_fp16


def _resolve_upscaler_env_tile_hw():
    raw = os.environ.get("QF_UPSCALER_TILE_HW", "")
    if not isinstance(raw, str) or not raw.strip():
        return 0
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"QF_UPSCALER_TILE_HW must be a positive integer, got {raw!r}") from exc
    if val <= 0 or val > 2048:
        raise ValueError(f"QF_UPSCALER_TILE_HW out of range [1, 2048], got {val}")
    return val


def _try_native_upscale_video_latent(
    video,
    target_h,
    target_w,
    model_path,
    *,
    sharpness,
    enable_chunking,
    chunk_frames,
    dev,
    mm_mod,
    torch_mod,
    parallel_config=None,
    keep_patchers=None,
):
    """Attempt native ABI v17 (#64..#71) 2D/3D latent upscaling; return None for graceful fallback."""
    backend_mode = _resolve_upscaler_env_backend()
    if backend_mode == "python":
        return None
    require_native = backend_mode == "native"
    spec = _native_upscaler_spec()

    if getattr(dev, "type", "cpu") != "cuda":
        if require_native:
            raise RuntimeError(
                f"QuantFunc MiniMax-H3 Latent Upscale: QF_UPSCALER_BACKEND='native' requires CUDA, got {dev}"
            )
        return None
    if _qfe is None or _qfc is None:
        if require_native:
            raise RuntimeError("QuantFunc MiniMax-H3 Latent Upscale: qf_engine/qf_capi is unavailable")
        return None

    dev_id = 0 if getattr(dev, "index", None) is None else int(dev.index)
    if parallel_config is not None and _qfmg is not None:
        dev_id = _qfmg.primary_device_id(parallel_config, default=dev_id)

    try:
        if not require_native and not _qfe.has_ready_so(device_id=dev_id):
            return None
        lib = _qfe.load_lib(device_id=dev_id)
    except Exception as exc:  # noqa: BLE001
        if require_native:
            raise RuntimeError(
                f"QuantFunc MiniMax-H3 Latent Upscale: native engine load failed: {exc}"
            ) from exc
        return None

    has_fn = getattr(_qfe, "has_native_upscaler_api", None)
    if not callable(has_fn) or not has_fn(lib):
        if require_native:
            raise RuntimeError(
                "QuantFunc MiniMax-H3 Latent Upscale: engine library lacks #64..#71 qf_upscaler_* C-API"
            )
        return None

    tile_hw = _resolve_upscaler_env_tile_hw()
    comp_dt, qf_dt = _resolve_upscaler_env_dtype(dev, torch_mod)
    create_cfg = {
        "compute_dtype": "bf16" if qf_dt == spec.dtype_bf16 else ("fp16" if qf_dt == spec.dtype_fp16 else "fp32"),
    }
    if tile_hw > 0:
        create_cfg["spatial_tiling"] = True
    if parallel_config is not None and _qfmg is not None:
        dev_id, create_cfg = _qfmg.inject_parallel_into_create_config(
            create_cfg,
            parallel_config,
            role="vae",
            engine_version=_qfe.engine_version_tuple(lib),
            default_device_id=dev_id,
        )
    run_dev = torch_mod.device("cuda", dev_id)
    cfg_bytes = json.dumps(create_cfg, allow_nan=False, separators=(",", ":")).encode("utf-8")
    path_bytes = os.fspath(model_path).encode("utf-8")

    c_params = lib.qf_default_upscaler_create_params() if callable(getattr(lib, "qf_default_upscaler_create_params", None)) else _qfc.QFUpscalerCreateParams()
    c_params.struct_size = _cabi.sizeof(_qfc.QFUpscalerCreateParams)
    c_params.weights_path = path_bytes
    c_params.device_id = int(dev_id)
    c_params.config_json = cfg_bytes

    _qfe._sync_native_auth_config(lib, device_id=max(0, int(dev_id)))  # noqa: SLF001

    cache_key = _upscaler_cache_key(lib, model_path, dev_id, cfg_bytes)
    oom_code = getattr(_qfc, "QF_ERR_OOM", None)

    orig_device = getattr(video, "device", None)
    orig_dtype = getattr(video, "dtype", None)
    pre_shape = getattr(video, "shape", None)
    norm_mean = None
    norm_std = None
    if pre_shape is not None and orig_dtype is not None:
        b, c, t, in_h, in_w = (int(v) for v in pre_shape)
        norm_mean, norm_std = _get_minimax_norm_stats(c, run_dev, torch_mod.float32)

    oom_retried = False
    poison_reborrows = 0
    max_poison_reborrows = 2

    while True:
        entry = None
        invalidate = False
        poison = False
        retry_oom = False
        reborrow_poisoned = False
        try:
            entry = _borrow_native_upscaler(
                lib,
                cache_key,
                c_params,
                spec,
                run_dev=run_dev,
                require_native=require_native,
                keep_patchers=(() if oom_retried else keep_patchers),
                mm_mod=mm_mod,
                torch_mod=torch_mod,
            )
            if entry is None:
                return None

            with entry.lock:
                if entry.poisoned:
                    reborrow_poisoned = True
                else:
                    try:
                        if norm_mean is None or norm_std is None:
                            orig_device, orig_dtype = video.device, video.dtype
                            b, c, t, in_h, in_w = (int(v) for v in video.shape)
                            norm_mean, norm_std = _get_minimax_norm_stats(c, run_dev, torch_mod.float32)
                        with torch_mod.no_grad():
                            x_f32 = video.to(device=run_dev, dtype=torch_mod.float32, copy=True)
                            x_norm = ((x_f32 - norm_mean) / norm_std).to(dtype=comp_dt).contiguous()
                            del x_f32
                            out_buf = torch_mod.empty((b, c, t, int(target_h), int(target_w)), dtype=comp_dt, device=run_dev)

                            r_params = (
                                lib.qf_default_upscaler_run_params()
                                if callable(getattr(lib, "qf_default_upscaler_run_params", None))
                                else _qfc.QFUpscalerRunParams()
                            )
                            r_params.struct_size = _cabi.sizeof(_qfc.QFUpscalerRunParams)
                            r_params.latent_in = int(x_norm.data_ptr())
                            r_params.latent_in_bytes = int(x_norm.numel()) * int(x_norm.element_size())
                            r_params.latent_out = int(out_buf.data_ptr())
                            r_params.latent_out_capacity = int(out_buf.numel()) * int(out_buf.element_size())
                            r_params.in_dims = (_cabi.c_int32 * 5)(b, c, t, in_h, in_w)
                            r_params.target_latent_t = 0
                            r_params.target_latent_h = int(target_h)
                            r_params.target_latent_w = int(target_w)
                            r_params.scale_override = 0.0
                            r_params.in_dtype = int(qf_dt)
                            r_params.out_dtype = int(qf_dt)
                            r_params.sharpness = int(sharpness)
                            r_params.tile_h = int(tile_hw)
                            r_params.tile_w = int(tile_hw)
                            r_params.tile_overlap = 0
                            r_params.chunk_t = 0 if (not enable_chunking or chunk_frames is None) else max(1, int(chunk_frames))
                            r_params.flags = 0
                            cs = getattr(torch_mod.cuda, "current_stream", None)
                            cuda_avail = getattr(torch_mod.cuda, "is_available", None)
                            if callable(cs) and (not callable(cuda_avail) or cuda_avail()):
                                r_params.producer_stream = int(getattr(cs(run_dev), "cuda_stream", 0) or 0)
                            else:
                                r_params.producer_stream = 0
                            r_params.options_json = None

                            st_run = lib.qf_upscaler_run(entry.handle, _cabi.byref(r_params))
                            if st_run == _qfc.QF_ERR_AUTH:
                                invalidate = True
                                poison = True
                                entry.poisoned = True
                                raise RuntimeError(
                                    _qfe._format_license_auth_error(  # noqa: SLF001
                                        _qfe.last_err(lib),
                                        f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                                        emit_event=True,
                                    )
                                )
                            if st_run == spec.err_unsupported:
                                invalidate = True
                                poison = True
                                entry.poisoned = True
                                with _NATIVE_UPSCALER_CACHE_LOCK:
                                    entry.retired = True
                                    if _NATIVE_UPSCALER_CACHE.get(entry.key) is entry:
                                        _NATIVE_UPSCALER_CACHE.pop(entry.key, None)
                                detail = _qfe.last_err(lib)
                                if require_native:
                                    raise RuntimeError(f"qf_upscaler_run unsupported: {detail}")
                                _log.info("[qf_native] qf_upscaler_run unsupported (%s); falling back to PyTorch", detail)
                                return None
                            if oom_code is not None and st_run == oom_code:
                                invalidate = True
                                poison = True
                                entry.poisoned = True
                                retry_oom = not oom_retried
                                raise RuntimeError(f"qf_upscaler_run failed (status {st_run}): {_qfe.last_err(lib)}")
                            if st_run != spec.ok_status:
                                invalidate = True
                                poison = True
                                entry.poisoned = True
                                raise RuntimeError(f"qf_upscaler_run failed (status {st_run}): {_qfe.last_err(lib)}")

                            out = out_buf.float() * norm_std + norm_mean
                            if not bool(torch_mod.isfinite(out).all()):
                                invalidate = True
                                poison = True
                                entry.poisoned = True
                                raise RuntimeError(
                                    "QuantFunc MiniMax-H3 Latent Upscale: native upscaler produced non-finite values"
                                )
                            return out.to(device=orig_device, dtype=orig_dtype)
                    except BaseException:
                        # Mark poisoned & unlink from cache BEFORE releasing entry.lock so any
                        # thread waiting on entry.lock immediately observes entry.poisoned==True.
                        invalidate = True
                        poison = True
                        entry.poisoned = True
                        with _NATIVE_UPSCALER_CACHE_LOCK:
                            entry.retired = True
                            if _NATIVE_UPSCALER_CACHE.get(entry.key) is entry:
                                _NATIVE_UPSCALER_CACHE.pop(entry.key, None)
                        raise
            if reborrow_poisoned:
                _release_native_upscaler(entry, invalidate=True)
                entry = None
                poison_reborrows += 1
                if poison_reborrows > max_poison_reborrows:
                    raise RuntimeError(
                        "QuantFunc MiniMax-H3 Latent Upscale: native upscaler handle repeatedly invalidated"
                    )
                continue
        except BaseException:
            destroyed = _release_native_upscaler(entry, invalidate=True, poison=True) if entry is not None else False
            entry = None
            if mm_mod is not None and callable(getattr(mm_mod, "soft_empty_cache", None)):
                mm_mod.soft_empty_cache()
            if retry_oom and destroyed:
                reclaim_fn = getattr(_qfe, "reclaim_comfy_vram_for_stage", None) if _qfe is not None else None
                if keep_patchers and callable(reclaim_fn):
                    fallback_need = (
                        (_qfe.cuda_total_vram_bytes(run_dev) if _qfe is not None else 0)
                        or (_qfe.QF_UINT64_MAX if _qfe is not None else (1 << 64) - 1)
                    )
                    reclaim_fn(fallback_need, run_dev, keep_patchers=())
                _clear_torch_cuda_cache(mm_mod, torch_mod, soft_empty=False)
                oom_retried = True
                continue
            raise
        finally:
            if entry is not None:
                _release_native_upscaler(entry, invalidate=invalidate, poison=poison)
                if invalidate and mm_mod is not None and callable(getattr(mm_mod, "soft_empty_cache", None)):
                    mm_mod.soft_empty_cache()


def _run_pytorch_upscale_video_latent(
    model,
    video,
    target_h,
    target_w,
    *,
    sharp,
    enable_chunking,
    chunk_frames,
    dev,
    compute_dtype,
    mm,
    torch,
):
    _b, c, t, _in_h, _in_w = video.shape
    norm_mean, norm_std = _get_minimax_norm_stats(c, dev, compute_dtype)

    tier_dim = _model_tier_dim(model)
    if tier_dim > 0:
        tier_val = sharp
    else:
        tier_val = None
        if sharp != 1:
            _log.warning(
                "[qf_native] H3 latent upscaler checkpoint has no sharpness tier conditioning "
                "(tier_dim=0); ignoring sharpness=%d",
                sharp,
            )

    orig_device, orig_dtype = video.device, video.dtype
    is_accel = getattr(dev, "type", "cpu") != "cpu"
    eff_chunk = chunk_frames
    if is_accel:
        _free_vram_for_upscaler(
            model,
            video,
            (target_h, target_w),
            dev,
            compute_dtype,
            mm,
            enable_chunking=enable_chunking,
            chunk_frames=chunk_frames,
        )
        eff_chunk = _resolve_adaptive_chunk_frames(
            model,
            video,
            (target_h, target_w),
            dev,
            compute_dtype,
            mm,
            enable_chunking=enable_chunking,
            chunk_frames=chunk_frames,
        )

    cur_enable_chunking = bool(enable_chunking)
    if eff_chunk is not None:
        cur_chunk = max(1, min(int(t), int(eff_chunk)))
    elif cur_enable_chunking:
        cur_chunk = max(1, min(int(t), DEFAULT_CHUNK_FRAMES))
    else:
        cur_chunk = max(1, int(t))
    oom_exc_types = (
        getattr(getattr(torch, "cuda", None), "OutOfMemoryError", RuntimeError),
        RuntimeError,
    )
    min_chunk_retried = False

    try:
        if is_accel:
            with torch.inference_mode(False), torch.no_grad():
                model.to(dev)
        with torch.no_grad():
            x = video.to(device=dev, dtype=compute_dtype, copy=True)
            x_norm = (x - norm_mean) / norm_std
            del x
            out = None
            while True:
                try:
                    out = model(
                        x_norm,
                        target_hw=(target_h, target_w),
                        enable_chunking=cur_enable_chunking,
                        chunk_frames=cur_chunk if cur_enable_chunking else None,
                        tier=tier_val,
                    )
                    break
                except oom_exc_types as exc:
                    if not _is_oom_exception(exc, torch):
                        raise
                    out = None
                    mm.soft_empty_cache()
                    cuda_mod = getattr(torch, "cuda", None)
                    if is_accel and cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)):
                        try:
                            if cuda_mod.is_available():
                                cuda_mod.empty_cache()
                        except Exception:  # noqa: BLE001
                            pass
                    if cur_enable_chunking and cur_chunk > 1:
                        next_chunk = max(1, cur_chunk // 2)
                        _log.warning(
                            "[qf_native] H3 latent upscaler OOM at chunk_frames=%d; "
                            "reclaiming cache and retrying with chunk_frames=%d",
                            cur_chunk,
                            next_chunk,
                        )
                        cur_chunk = next_chunk
                    elif (not cur_enable_chunking) and int(t) > 1:
                        cur_enable_chunking = True
                        next_chunk = max(1, int(t) // 2)
                        _log.warning(
                            "[qf_native] H3 latent upscaler OOM with chunking disabled (T=%d); "
                            "reclaiming cache and retrying with chunk_frames=%d",
                            int(t),
                            next_chunk,
                        )
                        cur_chunk = next_chunk
                    elif not min_chunk_retried:
                        min_chunk_retried = True
                        _log.warning(
                            "[qf_native] H3 latent upscaler OOM at chunk_frames=1; "
                            "reclaiming cache for 1 final retry"
                        )
                    else:
                        raise RuntimeError(
                            f"QuantFunc MiniMax-H3 Latent Upscale: out of memory even after halving "
                            f"to chunk_frames={cur_chunk}: {exc}"
                        ) from exc
            del x_norm
            out = out * norm_std + norm_mean
            if not bool(torch.isfinite(out).all()):
                raise RuntimeError(
                    "QuantFunc MiniMax-H3 Latent Upscale: neural upscaler produced non-finite values"
                )
            out = out.to(device=orig_device, dtype=orig_dtype)
    finally:
        if is_accel:
            with torch.inference_mode(False), torch.no_grad():
                model.to("cpu")
            mm.soft_empty_cache()

    return out


def upscale_video_latent(
    video,
    target_h,
    target_w,
    model_path,
    sharpness=SHARPNESS_DEFAULT,
    enable_chunking=True,
    chunk_frames=None,
    parallel_config=None,
    keep_patchers=None,
):
    """Upscale a 5D [B, C, T, H, W] MiniMax-H3 video latent with a 2D or 3D neural upscaler in float32."""
    import comfy.model_management as mm  # noqa: PLC0415
    import torch  # noqa: PLC0415

    sharp = validate_sharpness(sharpness)
    if not isinstance(video, torch.Tensor) or video.ndim != 5:
        raise ValueError(
            "QuantFunc MiniMax-H3 Latent Upscale: video latent must be a 5D torch.Tensor [B, C, T, H, W]"
        )
    if not video.is_floating_point():
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: video latent must be floating-point, got {video.dtype}"
        )
    b, c, t, in_h, in_w = video.shape
    if b <= 0 or c <= 0 or t <= 0 or in_h <= 0 or in_w <= 0:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: video latent dimensions must be positive, got {tuple(video.shape)}"
        )
    for axis, val in (("target_h", target_h), ("target_w", target_w)):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(
                f"QuantFunc MiniMax-H3 Latent Upscale: {axis} must be a positive int, got {val!r}"
            )
    if target_h < in_h or target_w < in_w:
        raise ValueError(
            f"QuantFunc MiniMax-H3 Latent Upscale: target latent size {target_h}x{target_w} "
            f"must be >= input latent size {in_h}x{in_w} on both axes (downscaling is unsupported)"
        )
    if not bool(torch.isfinite(video).all()):
        raise ValueError(
            "QuantFunc MiniMax-H3 Latent Upscale: input video latent contains NaN or Inf values"
        )

    if target_h == in_h and target_w == in_w:
        return video.clone()

    dev = mm.get_torch_device()
    native_out = _try_native_upscale_video_latent(
        video,
        target_h,
        target_w,
        model_path,
        sharpness=sharp,
        enable_chunking=enable_chunking,
        chunk_frames=chunk_frames,
        dev=dev,
        mm_mod=mm,
        torch_mod=torch,
        parallel_config=parallel_config,
        keep_patchers=keep_patchers,
    )
    if native_out is not None:
        return native_out

    compute_dtype = _resolve_compute_dtype(dev, mm)
    model = _load_cached_upscaler(model_path, expected_in_channels=c, compute_dtype=compute_dtype, borrow=True)
    mlock = getattr(model, "_qf_exec_lock", None)
    try:
        if mlock is not None:
            mlock.acquire()
        try:
            return _run_pytorch_upscale_video_latent(
                model,
                video,
                target_h,
                target_w,
                sharp=sharp,
                enable_chunking=enable_chunking,
                chunk_frames=chunk_frames,
                dev=dev,
                compute_dtype=compute_dtype,
                mm=mm,
                torch=torch,
            )
        finally:
            if mlock is not None:
                mlock.release()
    finally:
        _release_cached_upscaler(model)
