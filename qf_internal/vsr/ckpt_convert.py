"""L2 VSR common submodule `ckpt_convert`."""
from __future__ import annotations

import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
from ..capi import abi_helpers as _cabi
import hashlib
import json
import os
import pickle
import secrets
import stat
import struct
from typing import Any, NamedTuple
import zipfile

from .. import _facade as _qf_fac_vsr
_qf_capi = _qf_fac_vsr.import_root_module("qf_capi", __name__)
from ..runtime_policy import _engine_facade as _qfe
from ..introspection import safetensors_header as _qfh
_qmg = _qf_fac_vsr.import_root_module("qf_multigpu", __name__)
try:
    import folder_paths as _default_folder_paths
except Exception:  # noqa: BLE001
    _default_folder_paths = None

from . import capi_abi as _vabi

# ── ComfyUI Folder Resolution & Dropdown Choices ──────────────────────────────


def list_model_choices(
    folder_names: Sequence[str],
    *,
    extensions: Sequence[str] = (".safetensors",),
    include_embedded: bool = False,
    prefix_choices: Sequence[str] = (),
    fallback_to_placeholder: bool = True,
    folder_paths_mod: Any = None,
) -> list[str]:
    """List sorted matching files across ComfyUI model folders (with safe fallback when absent)."""
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    exts = tuple(e.lower() for e in extensions)
    found: set[str] = set()
    if fp is not None and hasattr(fp, "get_filename_list"):
        for folder in folder_names:
            try:
                for item in fp.get_filename_list(folder) or ():
                    if isinstance(item, str) and item.lower().endswith(exts):
                        found.add(item)
            except Exception:  # noqa: BLE001
                continue
    items = sorted(found)
    if prefix_choices:
        return list(prefix_choices) + items
    if include_embedded:
        return [_vabi._EMBEDDED_SENTINEL] + items
    if not fallback_to_placeholder:
        return items
    return items or [f"(no matching {'/'.join(exts)} found)"]


def registered_model_roots(
    folder_names: Sequence[str] = (
        "diffusion_models",
        "upscale_models",
        "vae",
        "text_encoders",
        "checkpoints",
    ),
    *,
    folder_paths_mod: Any = None,
) -> list[str]:
    """Return realpath-resolved ComfyUI model root directories."""
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    if fp is None or not hasattr(fp, "get_folder_paths"):
        return []
    roots: list[str] = []
    for folder in folder_names:
        try:
            for root in fp.get_folder_paths(folder) or ():
                if isinstance(root, (str, os.PathLike)):
                    s = os.fspath(root)
                    if s:
                        roots.append(os.path.realpath(s))
        except Exception:  # noqa: BLE001
            continue
    return list(dict.fromkeys(roots))


def resolve_model_file(
    name: str,
    folder_names: Sequence[str],
    *,
    allow_embedded: bool = False,
    sentinel: str | None = None,
    folder_paths_mod: Any = None,
) -> tuple[str | None, list[str]]:
    """Resolve a user-selected relative model filename to ``(full_path_or_None, allowed_roots)``."""
    if not isinstance(name, str) or not name or name != name.strip() or "\x00" in name:
        raise ValueError(f"Invalid model filename: {name!r}")
    if (allow_embedded and name == _vabi._EMBEDDED_SENTINEL) or (sentinel is not None and name == sentinel):
        return None, registered_model_roots(folder_names, folder_paths_mod=folder_paths_mod)
    if os.path.isabs(name) or name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/"):
        raise ValueError(f"Disallowed path traversal or absolute path in model name: {name!r}")
    fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
    roots = registered_model_roots(folder_names, folder_paths_mod=folder_paths_mod)
    if fp is None or not hasattr(fp, "get_full_path"):
        raise FileNotFoundError(f"Model file {name!r} could not be resolved without folder_paths")
    for folder in folder_names:
        try:
            cand = fp.get_full_path(folder, name)
        except Exception:  # noqa: BLE001
            cand = None
        if cand and os.path.lexists(cand):
            return cand, roots
    raise FileNotFoundError(f"Model file {name!r} not found in folders {list(folder_names)}")


def resolve_model_file_path(
    name: str,
    folder_names: Sequence[str],
    *,
    sentinel: str | None = None,
    folder_paths_mod: Any = None,
) -> str | None:
    """Resolve a relative model filename to its filesystem path (or ``None`` for ``sentinel``)."""
    path, _roots = resolve_model_file(
        name,
        folder_names,
        sentinel=sentinel,
        folder_paths_mod=folder_paths_mod,
    )
    return path


def _is_contained_in_roots(canon_path: str, allowed_roots: Sequence[str]) -> bool:
    for root in allowed_roots:
        root_real = os.path.realpath(os.fspath(root))
        try:
            if os.path.commonpath([root_real, canon_path]) == root_real and canon_path != root_real:
                return True
        except ValueError:
            continue
    return False


def _resolve_vsr_cache_dir(
    cache_dir: str | os.PathLike[str] | None,
    folder_paths_mod: Any,
) -> str:
    lim = _vabi.vsr_limits()
    if cache_dir is not None:
        raw_dir = os.path.abspath(os.path.expanduser(os.fspath(cache_dir)))
    else:
        env_dir = os.environ.get(_vabi._ENV_VSR_CACHE_DIR, "").strip()
        if env_dir:
            raw_dir = os.path.abspath(os.path.expanduser(env_dir))
        else:
            fp = folder_paths_mod if folder_paths_mod is not None else _default_folder_paths
            temp_dir = None
            if fp is not None and callable(getattr(fp, "get_temp_directory", None)):
                try:
                    temp_dir = fp.get_temp_directory()
                except Exception:  # noqa: BLE001
                    temp_dir = None
            if temp_dir:
                raw_dir = os.path.join(os.path.abspath(os.fspath(temp_dir)), "quantfunc_vsr_cache")
            else:
                raw_dir = os.path.join(os.path.expanduser("~"), ".cache", "quantfunc", "vsr_converted")

    os.makedirs(raw_dir, mode=lim.cache_dir_mode, exist_ok=True)
    dst = os.lstat(raw_dir)
    if stat.S_ISLNK(dst.st_mode) or _vabi._is_reparse_point(dst) or not stat.S_ISDIR(dst.st_mode):
        raise ValueError(f"Unsafe VSR cache directory (symlink/reparse/non-dir): {raw_dir!r}")
    if os.name != "nt" and hasattr(os, "getuid"):
        if int(dst.st_uid) != int(os.getuid()):
            raise ValueError(f"VSR cache directory {raw_dir!r} is not owned by current user")
        if (dst.st_mode & 0o077) != 0:
            os.chmod(raw_dir, lim.cache_dir_mode)
    return raw_dir


def _extract_whitelisted_tensors(
    loaded: Any,
    *,
    single_tensor_key: str,
    torch_mod: Any,
) -> dict[str, Any]:
    tensor_cls = torch_mod.Tensor
    if type(loaded) is tensor_cls:
        raw_dict: dict[Any, Any] = {single_tensor_key: loaded}
    elif isinstance(loaded, dict) and loaded:
        if all(type(v) is tensor_cls for v in loaded.values()):
            raw_dict = loaded
        elif set(loaded.keys()) <= _vabi._WRAPPER_STATE_DICT_KEYS:
            inner = None
            for wk in ("state_dict", "model"):
                cand = loaded.get(wk)
                if isinstance(cand, dict) and cand:
                    inner = cand
                    break
            if inner is None:
                raise ValueError("Unsupported empty or missing state_dict/model wrapper in legacy checkpoint")
            raw_dict = inner
        else:
            raise ValueError(
                "Legacy checkpoint must be a flat tensor dict, a single Tensor, or wrapped by {'state_dict', 'model'}"
            )
    else:
        raise ValueError(f"Unsupported legacy checkpoint payload type: {type(loaded).__name__}")

    lim = _vabi.vsr_limits()
    seen_storage: dict[int, int] = {}
    materialized_bytes = 0
    clean: dict[str, Any] = {}
    for key, tensor in raw_dict.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Checkpoint tensor key must be a non-empty string, got {key!r}")
        if type(tensor) is not tensor_cls:
            raise ValueError(f"Checkpoint entry {key!r} must be a plain torch.Tensor, got {type(tensor).__name__}")
        if tensor.layout != torch_mod.strided:
            raise ValueError(f"Checkpoint tensor {key!r} must have torch.strided layout, got {tensor.layout}")
        if getattr(tensor, "is_nested", False) or getattr(tensor, "is_sparse", False):
            raise ValueError(f"Checkpoint tensor {key!r} must be dense and non-nested")
        st_obj = tensor.untyped_storage()
        ptr = int(st_obj.data_ptr())
        s_bytes = int(st_obj.nbytes())
        if ptr not in seen_storage or s_bytes > seen_storage[ptr]:
            seen_storage[ptr] = s_bytes
        materialized_bytes += int(tensor.numel()) * int(tensor.element_size())
        if sum(seen_storage.values()) > lim.max_unpacked_bytes or materialized_bytes > lim.max_unpacked_bytes:
            raise ValueError(
                "Legacy checkpoint unpacked or aliased storage bytes exceed 4 GiB safety limit"
            )
        clean[key] = tensor

    return {k: v.detach().cpu().contiguous().clone() for k, v in clean.items()}


def _torch_dtype_to_safetensors(dtype: Any, torch_mod: Any) -> str:
    table = {
        torch_mod.float32: "F32",
        torch_mod.float16: "F16",
        torch_mod.bfloat16: "BF16",
        torch_mod.float64: "F64",
        torch_mod.int8: "I8",
        torch_mod.uint8: "U8",
        torch_mod.int16: "I16",
        torch_mod.int32: "I32",
        torch_mod.int64: "I64",
        torch_mod.bool: "BOOL",
    }
    for attr, code in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2")):
        dt = getattr(torch_mod, attr, None)
        if dt is not None:
            table[dt] = code
    if dtype not in table:
        raise ValueError(f"Unsupported tensor dtype for safetensors export: {dtype!r}")
    return table[dtype]


def _write_safetensors_to_fd(fd: int, tensors: Mapping[str, Any], torch_mod: Any) -> None:
    lim = _vabi.vsr_limits()
    header: dict[str, Any] = {}
    offset = 0
    ordered: list[tuple[str, Any, int]] = []
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        st_dtype = _torch_dtype_to_safetensors(t.dtype, torch_mod)
        nbytes = int(t.numel()) * int(t.element_size())
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in t.shape],
            "data_offsets": [offset, offset + nbytes],
        }
        ordered.append((name, t, nbytes))
        offset += nbytes

    raw_hdr = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(raw_hdr)) % len(b"12345678")
    if pad:
        raw_hdr += b" " * pad
    if len(raw_hdr) > lim.max_safetensors_header_bytes:
        raise ValueError(
            f"Safetensors header size ({len(raw_hdr)}) exceeds 128 MiB limit"
        )

    with os.fdopen(fd, "wb") as out_fh:
        out_fh.write(struct.pack("<Q", len(raw_hdr)))
        out_fh.write(raw_hdr)
        for _name, t, nbytes in ordered:
            if nbytes > 0:
                out_fh.write(_cabi.string_at(int(t.data_ptr()), nbytes))
        out_fh.flush()
        os.fsync(out_fh.fileno())


def _load_legacy_nonzip_pth_restricted(
    f: Any,
    torch_mod: Any,
    *,
    max_unpacked_bytes: int,
) -> Any:
    """Strict zero-RCE weights-only loader for pre-1.6 non-ZIP PyTorch `.pth` files (PyTorch >= 2.16 compat).

    PyTorch 2.16+ raises `pickle.UnpicklingError` when `torch.load(..., weights_only=True)` is
    called on a legacy non-ZIP `.pth` saved with `_use_new_zipfile_serialization=False` (such as
    FlashVSR `posi_prompt_emb.pth`). This reader parses only the fixed non-ZIP PyTorch header and
    a minimal dense-tensor pickle allowlist (never executing arbitrary globals or `weights_only=False`),
    enforces file-backed allocation bounds (CWE-770), and requires every allocated root storage to
    be fully populated from the stream (CWE-908).
    """
    f.seek(0, os.SEEK_END)
    file_size = int(f.tell())
    f.seek(0)
    if file_size <= 0:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: empty file")
    effective_budget = min(int(max_unpacked_bytes), file_size)

    class _ZeroGlobalUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            raise ValueError(
                f"Legacy checkpoint rejected under weights_only policy: disallowed header global {module}.{name}"
            )

    ser_mod = getattr(torch_mod, "serialization", None)
    expected_magic = getattr(ser_mod, "MAGIC_NUMBER", 0x1950A86A20F9469CFC6C)
    expected_proto = getattr(ser_mod, "PROTOCOL_VERSION", 1001)
    if expected_magic is None or expected_proto is None:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: missing PyTorch serialization constants")

    magic_number = _ZeroGlobalUnpickler(f).load()
    if magic_number != expected_magic:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid magic number")

    protocol_version = _ZeroGlobalUnpickler(f).load()
    if protocol_version != expected_proto:
        raise ValueError(
            f"Legacy checkpoint rejected under weights_only policy: unsupported protocol version {protocol_version!r}"
        )

    sys_info = _ZeroGlobalUnpickler(f).load()
    if not isinstance(sys_info, dict) or sys_info.get("little_endian") is not True:
        raise ValueError("Legacy checkpoint rejected under weights_only policy: unsupported sys_info endianness")

    storage_dtype_names = {
        "FloatStorage": "float32",
        "HalfStorage": "float16",
        "BFloat16Storage": "bfloat16",
        "DoubleStorage": "float64",
        "IntStorage": "int32",
        "LongStorage": "int64",
        "ShortStorage": "int16",
        "CharStorage": "int8",
        "ByteStorage": "uint8",
        "BoolStorage": "bool",
    }
    storage_dtypes: dict[str, Any] = {}
    for sname, dt_attr in storage_dtype_names.items():
        dt = getattr(torch_mod, dt_attr, None)
        if dt is not None:
            storage_dtypes[sname] = dt

    class _StorageTag:
        __slots__ = ("dtype",)

        def __init__(self, dtype: Any) -> None:
            self.dtype = dtype

        def __setstate__(self, _state: Any) -> None:
            raise ValueError("Legacy checkpoint rejected under weights_only policy: storage tag mutation forbidden")

    root_storages: dict[Any, Any] = {}
    view_storages: dict[Any, Any] = {}
    allocated_bytes = 0

    def _require_hashable_key(key: Any, label: str) -> Any:
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError(
                f"Legacy checkpoint rejected under weights_only policy: non-hashable {label}"
            ) from exc
        return key

    class _RestrictedLegacyUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                fn = getattr(getattr(torch_mod, "_utils", None), name, None)
                if callable(fn):
                    return fn
            if module == "torch" and name in storage_dtypes:
                return _StorageTag(storage_dtypes[name])
            raise ValueError(
                f"Legacy checkpoint rejected under weights_only policy: disallowed global {module}.{name}"
            )

        def persistent_load(self, saved_id: Any) -> Any:
            nonlocal allocated_bytes
            if not isinstance(saved_id, tuple) or len(saved_id) != 6:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid persistent_load id")
            typename = saved_id[0]
            if isinstance(typename, bytes):
                typename = typename.decode("ascii", errors="strict")
            if typename != "storage":
                raise ValueError(
                    f"Legacy checkpoint rejected under weights_only policy: disallowed persistent_load type {typename!r}"
                )
            storage_tag, root_key, _location, numel, view_metadata = saved_id[1:]
            if not isinstance(storage_tag, _StorageTag) or type(numel) is not int or numel < 0:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: malformed storage descriptor")
            root_key = _require_hashable_key(root_key, "root_key")
            if root_key in view_storages:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: root/view key collision")
            dtype = storage_tag.dtype
            itemsize = int(dtype.itemsize)
            nbytes = numel * itemsize
            if root_key not in root_storages:
                if allocated_bytes + nbytes > effective_budget:
                    raise ValueError(
                        f"Legacy checkpoint unpacked storage ({allocated_bytes + nbytes} B) exceeds limit "
                        f"({effective_budget} B; max_unpacked_bytes={max_unpacked_bytes} B)"
                    )
                allocated_bytes += nbytes
                raw_st = torch_mod.UntypedStorage(nbytes)
                root_storages[root_key] = torch_mod.storage.TypedStorage(
                    wrap_storage=raw_st, dtype=dtype, _internal=True
                )
            typed_storage = root_storages[root_key]
            if typed_storage.dtype != dtype:
                raise ValueError("Legacy checkpoint rejected under weights_only policy: storage dtype mismatch")
            if view_metadata is not None:
                if not isinstance(view_metadata, tuple) or len(view_metadata) != 3:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid view_metadata")
                view_key, off, view_size = view_metadata
                view_key = _require_hashable_key(view_key, "view_key")
                if view_key in root_storages:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: view/root key collision")
                if type(off) is not int or type(view_size) is not int or off < 0 or view_size < 0:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid storage view bounds")
                off_b = off * itemsize
                end_b = off_b + view_size * itemsize
                if end_b > int(typed_storage._untyped_storage.nbytes()):
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: storage view out of range")
                if view_key not in view_storages:
                    view_storages[view_key] = torch_mod.storage.TypedStorage(
                        wrap_storage=typed_storage._untyped_storage[off_b:end_b],
                        dtype=dtype,
                        _internal=True,
                    )
                return view_storages[view_key]
            return typed_storage

    result = _RestrictedLegacyUnpickler(f).load()
    storage_keys = _ZeroGlobalUnpickler(f).load()
    if not isinstance(storage_keys, list):
        raise ValueError("Legacy checkpoint rejected under weights_only policy: invalid storage key table")
    seen_root_keys: set[Any] = set()
    hdr_size = struct.calcsize("<q")
    chunk_limit = 4 << 20  # 4 MiB streaming copy buffer (avoids 2x full-storage RAM spike)
    for key in storage_keys:
        key = _require_hashable_key(key, "storage_key")
        if key in seen_root_keys:
            raise ValueError(f"Legacy checkpoint rejected under weights_only policy: duplicate storage key {key!r}")
        if key not in root_storages:
            raise ValueError(f"Legacy checkpoint rejected under weights_only policy: unknown storage key {key!r}")
        seen_root_keys.add(key)
        hdr = f.read(hdr_size)
        if len(hdr) != hdr_size:
            raise ValueError("Legacy checkpoint rejected under weights_only policy: truncated storage header")
        (n_elems,) = struct.unpack("<q", hdr)
        typed_storage = root_storages[key]
        itemsize = int(typed_storage.dtype.itemsize)
        expected_nbytes = int(typed_storage._untyped_storage.nbytes())
        if n_elems < 0 or n_elems * itemsize != expected_nbytes:
            raise ValueError("Legacy checkpoint rejected under weights_only policy: storage length mismatch")
        if expected_nbytes > 0:
            dst_untyped = typed_storage._untyped_storage
            buf = bytearray(min(expected_nbytes, chunk_limit))
            mv = memoryview(buf)
            pos = 0
            while pos < expected_nbytes:
                need = min(len(buf), expected_nbytes - pos)
                got = f.readinto(mv[:need])
                if not got:
                    raise ValueError("Legacy checkpoint rejected under weights_only policy: truncated storage payload")
                src_chunk = torch_mod.frombuffer(buf, dtype=torch_mod.uint8, count=got).untyped_storage()
                dst_untyped[pos : pos + got].copy_(src_chunk)
                pos += got
    if seen_root_keys != set(root_storages.keys()):
        raise ValueError("Legacy checkpoint rejected under weights_only policy: unpopulated storage keys")
    return result


def load_torch_weights_only_compat(
    f: Any,
    torch_mod: Any,
    *,
    max_unpacked_bytes: int,
) -> Any:
    """Load a PyTorch checkpoint with `weights_only=True`, safely handling pre-1.6 non-ZIP `.pth` on PyTorch >= 2.16."""
    f.seek(0)
    try:
        return torch_mod.load(f, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if "not in the zipfile format" in str(exc).lower():
            return _load_legacy_nonzip_pth_restricted(
                f,
                torch_mod,
                max_unpacked_bytes=max_unpacked_bytes,
            )
        raise ValueError(f"Legacy checkpoint rejected under weights_only policy: {exc}") from exc


def ensure_safetensors_artifact(
    src_path: str | os.PathLike[str],
    *,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    single_tensor_key: str = "positive_conditioning",
    torch_mod: Any = None,
    folder_paths_mod: Any = None,
) -> str:
    """Validate a model artifact and safely convert legacy .ckpt/.pth into cached .safetensors.

    Enforces:
      - realpath containment inside registered model roots (no ``..`` / root escape)
      - ``os.lstat`` rejection of POSIX symlinks and Windows ``FILE_ATTRIBUTE_REPARSE_POINT``
      - single ``os.open(..., O_RDONLY | O_NOFOLLOW)`` + ``os.fstat`` ``S_ISREG`` + ``<= 2 GiB``
        + ``(st_dev, st_ino) == (lst_dev, lst_ino)`` anti-TOCTOU verification
      - ``with os.fdopen(fd, "rb") as f:`` (never re-opened by path)
      - ``zipfile.is_zipfile(f)`` uncompressed bomb check ``<= 4 GiB`` followed by
        unconditional ``f.seek(0)`` outside the ``if`` block (prevents non-ZIP ``EOFError``)
      - ``torch.load(f, map_location="cpu", weights_only=True)`` + strict strided & storage alias check
      - atomic temp write with ``O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW`` and unlink on failure
    """
    if not isinstance(src_path, (str, os.PathLike)):
        raise ValueError(f"Artifact path must be str or PathLike, got {type(src_path).__name__}")
    raw_src = os.fspath(src_path)
    if not isinstance(raw_src, str) or not raw_src.strip() or "\x00" in raw_src:
        raise ValueError(f"Invalid artifact path: {src_path!r}")
    norm_segs = raw_src.replace("\\", "/").split("/")
    if ".." in norm_segs:
        raise ValueError(f"Path traversal '..' is forbidden in artifact path: {raw_src!r}")

    roots = (
        [os.fspath(r) for r in allowed_roots]
        if allowed_roots is not None
        else registered_model_roots(folder_paths_mod=folder_paths_mod)
    )
    if not roots:
        raise ValueError("No allowed model directories configured for artifact resolution")

    raw_ext = os.path.splitext(raw_src)[1].lower()
    raw_abs = os.path.abspath(raw_src)
    raw_logical = os.path.join(os.path.realpath(os.path.dirname(raw_abs)), os.path.basename(raw_abs))
    if raw_ext == ".safetensors":
        if not _is_contained_in_roots(raw_logical, roots):
            raise ValueError(f"Artifact path escapes registered model directories: {raw_src!r}")
        if not os.path.lexists(raw_src):
            raise ValueError(f"Safetensors artifact does not exist: {raw_src!r}")
        src_real = os.path.realpath(raw_src)
        if not os.path.exists(src_real):
            raise ValueError(f"Dangling safetensors symlink: {raw_src!r}")
        st_st = os.stat(src_real)
        if not stat.S_ISREG(st_st.st_mode) or st_st.st_size <= 0 or _vabi._is_reparse_point(os.lstat(src_real)):
            raise ValueError(f"Safetensors artifact is not a non-empty regular file: {raw_src!r}")
        if not _is_contained_in_roots(src_real, roots) or not src_real.lower().endswith(".safetensors"):
            # Allow HF Hub .safetensors symlinks to extensionless blobs once header-validated (matches PSSR policy).
            _vabi.read_safetensors_header_safe(raw_src)
        return src_real

    src_real = os.path.realpath(raw_src)
    if not _is_contained_in_roots(src_real, roots):
        raise ValueError(f"Artifact path escapes registered model directories: {raw_src!r}")

    ext = os.path.splitext(src_real)[1].lower()
    if ext not in (".safetensors", ".ckpt", ".pth"):
        raise ValueError(
            f"Unsupported artifact extension {ext!r}; only .safetensors, .ckpt, and .pth are permitted"
        )
    if ext == ".safetensors":
        st_st = os.stat(src_real)
        if not stat.S_ISREG(st_st.st_mode) or st_st.st_size <= 0:
            raise ValueError(f"Safetensors artifact is not a non-empty regular file: {raw_src!r}")
        return src_real

    lim = _vabi.vsr_limits()
    lst = os.lstat(raw_src)
    if stat.S_ISLNK(lst.st_mode) or _vabi._is_reparse_point(lst):
        raise ValueError(f"Refusing symlink or Windows reparse point for legacy checkpoint: {raw_src!r}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Legacy checkpoint is not a regular file: {raw_src!r}")

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(raw_src, open_flags)
    f = None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Opened artifact fd is not a regular file: {raw_src!r}")
        if (int(st.st_dev), int(st.st_ino)) != (int(lst.st_dev), int(lst.st_ino)):
            raise ValueError(f"TOCTOU device/inode mismatch while opening {raw_src!r}")
        if st.st_size <= 0 or st.st_size > lim.max_legacy_ckpt_bytes:
            raise ValueError(
                f"Legacy checkpoint size ({st.st_size} B) exceeds 2 GiB safety limit or is empty"
            )

        eff_cache_dir = _resolve_vsr_cache_dir(cache_dir, folder_paths_mod)
        key_payload = f"{src_real}|{int(st.st_size)}|{int(st.st_mtime_ns)}|{single_tensor_key}".encode("utf-8")
        cache_name = hashlib.sha256(key_payload).hexdigest()[: lim.cache_key_hex_len] + ".safetensors"
        cache_path = os.path.join(eff_cache_dir, cache_name)
        if os.path.lexists(cache_path):
            cst = os.lstat(cache_path)
            if (
                not stat.S_ISLNK(cst.st_mode)
                and not _vabi._is_reparse_point(cst)
                and stat.S_ISREG(cst.st_mode)
                and cst.st_size > 0
            ):
                os.close(fd)
                return cache_path

        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415

        f = os.fdopen(fd, "rb")
        if zipfile.is_zipfile(f):
            f.seek(0)
            with zipfile.ZipFile(f, "r") as zf:
                unpacked = sum(max(0, int(info.file_size)) for info in zf.infolist())
                if unpacked > lim.max_unpacked_bytes:
                    raise ValueError(
                        f"Legacy ZIP checkpoint unpacked size ({unpacked} B) exceeds 4 GiB limit"
                    )
        # Unconditional seek(0) outside the if-block so non-ZIP legacy .pth never triggers EOFError.
        loaded = load_torch_weights_only_compat(
            f,
            torch_mod,
            max_unpacked_bytes=lim.max_unpacked_bytes,
        )
    except BaseException:
        if f is not None:
            try:
                f.close()
            except OSError:
                pass
        else:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    else:
        f.close()

    clean_tensors = _extract_whitelisted_tensors(
        loaded,
        single_tensor_key=single_tensor_key,
        torch_mod=torch_mod,
    )

    tmp_name = f".tmp_{os.getpid()}_{secrets.token_hex(6)}.safetensors"
    tmp_path = os.path.join(eff_cache_dir, tmp_name)
    w_flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_WRONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    w_fd = os.open(tmp_path, w_flags, lim.cache_dir_mode)
    wrapped = False
    try:
        wt_lst = os.lstat(tmp_path)
        wt_st = os.fstat(w_fd)
        if (
            stat.S_ISLNK(wt_lst.st_mode)
            or _vabi._is_reparse_point(wt_lst)
            or not stat.S_ISREG(wt_st.st_mode)
            or (int(wt_st.st_dev), int(wt_st.st_ino)) != (int(wt_lst.st_dev), int(wt_lst.st_ino))
        ):
            raise ValueError(f"Temp cache file failed integrity check: {tmp_path!r}")
        wrapped = True
        _write_safetensors_to_fd(w_fd, clean_tensors, torch_mod)
        os.replace(tmp_path, cache_path)
    except BaseException:
        if not wrapped:
            try:
                os.close(w_fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return cache_path
