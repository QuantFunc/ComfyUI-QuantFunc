#!/usr/bin/env python3
"""Pure-Python unit, negative, security, concurrency, and mutation tests for R17 load/cold-init opts.

Covers C-01..C-19 and mutations M-C1..M-C6 from the approved R17 ComfyUI-QuantFunc design (v2.1):
  - P0-1: qf_engine._file_digests / _sha256_of / _log_lib_fingerprint stat-keyed cache & TOCTOU guards
  - P1-1: __init__.py non-blocking announce_device_id thread, single-flight & authority rank, Windows flags
  - P1-2: qf_ltx_modelpatcher._file_has_prefixes single-pass scan, bytes.find pre-filter, zero json.loads
  - P1-3: qf_file_hints / qf_modelpatcher / qf_h3_vae / qf_fast_vae / qf_vsr_common / qf_h3_latent_upscaler /
          qf_fast_clip (lazy mmap) / qf_fibo2_modelpatcher / QuantFuncNativeLoRA / qf_unload release_all
  - P1-4: _BUNDLE_SYNCED_DIRS (same-tick unlink, reparse point, st_ino==0), _CONFIG_JSON_CACHE,
          _sync_native_auth_config (CDLL, weakref, ABA overlap, zero plaintext), qf_region_refine invalidation
  - P1-6: _has_ample_vram_headroom_to_skip_soft_empty across _open_native_session & QFModelPatcher.partially_load

Run:  python3 tests/r17_universal_load_init_test.py
"""
from __future__ import annotations

import ast
from collections import OrderedDict
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import weakref

# Pre-import numpy before any mock.patch.dict(sys.modules, ...) call so C-extension
# numpy._core._multiarray_umath is never unloaded and reloaded across exec() sandboxes.
try:
    import numpy as _preload_numpy  # noqa: F401
except Exception:
    _preload_numpy = None

PLUGIN = Path(__file__).resolve().parent.parent
_TESTS_DIR = Path(__file__).resolve().parent
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402

# Isolate stubbed imports so pure-Python execution never triggers system torch/comfy C extensions.
_FAKE_PKG_NAME = "_qf_r17_test_pkg"


def _make_torch_stub():
    class _Dev:
        def __init__(self, dev_type, index=None):
            if isinstance(dev_type, str) and ":" in dev_type:
                dev_type, idx_s = dev_type.split(":", 1)
                index = int(idx_s)
            self.type = str(dev_type)
            self.index = index

        def __eq__(self, other):
            return isinstance(other, _Dev) and self.type == other.type and self.index == other.index

        def __repr__(self):
            return f"device({self.type!r}, index={self.index!r})"

    class _Cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def mem_get_info(_dev=None):
            return (0, 0)

        @staticmethod
        def memory_reserved(_dev=None):
            return 0

        @staticmethod
        def memory_allocated(_dev=None):
            return 0

        @staticmethod
        def current_stream(_dev=None):
            return types.SimpleNamespace(cuda_stream=1)

    class _Module:
        def __init__(self, *_a, **_kw):
            pass

    nn = types.SimpleNamespace(
        Module=_Module,
        Parameter=lambda x, **_kw: x,
        functional=types.SimpleNamespace(),
    )
    return types.SimpleNamespace(
        device=_Dev,
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        nn=nn,
        Tensor=type("Tensor", (), {}),
        empty=lambda *_a, **_kw: None,
        cuda=_Cuda,
        inference_mode=lambda: types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda *a: False),
    )


def _make_comfy_stubs():
    comfy_pkg = types.ModuleType("comfy")
    comfy_pkg.__path__ = []
    comfy_conds = types.ModuleType("comfy.conds")
    comfy_model_base = types.ModuleType("comfy.model_base")
    comfy_model_base.LTXV = type("LTXV", (), {"__init__": lambda self, *a, **k: None})
    comfy_model_base.BaseModel = type("BaseModel", (), {"__init__": lambda self, *a, **k: None})
    comfy_model_base.ModelType = types.SimpleNamespace(FLUX=1)
    comfy_mm = types.ModuleType("comfy.model_management")
    comfy_mm.soft_empty_cache = lambda: None
    comfy_mm.unload_all_models = lambda: None
    comfy_mm.throw_exception_if_processing_interrupted = lambda: None
    comfy_mm.get_total_memory = lambda _dev=None: 0
    comfy_mp = types.ModuleType("comfy.model_patcher")

    class _ModelPatcher:
        def __init__(self, model=None, load_device=None, offload_device=None):
            self.model = model
            self.load_device = load_device
            self.offload_device = offload_device

        def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
            return 0

        def model_size(self):
            return 0

    comfy_mp.ModelPatcher = _ModelPatcher
    comfy_sup = types.ModuleType("comfy.supported_models")
    comfy_sup.LTXAV = type("LTXAV", (), {})
    comfy_sup_base = types.ModuleType("comfy.supported_models_base")
    comfy_sup_base.BASE = type("BASE", (), {})
    comfy_lf = types.ModuleType("comfy.latent_formats")
    comfy_lf.Flux2 = type("Flux2", (), {})
    comfy_nt = types.ModuleType("comfy.nested_tensor")
    comfy_pe = types.ModuleType("comfy.patcher_extension")
    comfy_pkg.conds = comfy_conds
    comfy_pkg.model_base = comfy_model_base
    comfy_pkg.model_management = comfy_mm
    comfy_pkg.model_patcher = comfy_mp
    comfy_pkg.supported_models = comfy_sup
    comfy_pkg.supported_models_base = comfy_sup_base
    comfy_pkg.latent_formats = comfy_lf
    comfy_pkg.nested_tensor = comfy_nt
    comfy_pkg.patcher_extension = comfy_pe
    return {
        "comfy": comfy_pkg,
        "comfy.conds": comfy_conds,
        "comfy.model_base": comfy_model_base,
        "comfy.model_management": comfy_mm,
        "comfy.model_patcher": comfy_mp,
        "comfy.supported_models": comfy_sup,
        "comfy.supported_models_base": comfy_sup_base,
        "comfy.latent_formats": comfy_lf,
        "comfy.nested_tensor": comfy_nt,
        "comfy.patcher_extension": comfy_pe,
    }


def _load_plugin_module(filename: str, mod_name: str, *, extra_mods: dict | None = None, mutator=None):
    pkg = (extra_mods or {}).get(_FAKE_PKG_NAME)
    if pkg is None:
        pkg = types.ModuleType(_FAKE_PKG_NAME)
        pkg.__path__ = [str(PLUGIN)]
    stub_mods = {
        _FAKE_PKG_NAME: pkg,
        "torch": _make_torch_stub(),
        "torch.nn": None,
        "torch.nn.functional": types.ModuleType("torch.nn.functional"),
    }
    stub_mods["torch.nn"] = stub_mods["torch"].nn
    stub_mods.update(_make_comfy_stubs())
    if extra_mods:
        stub_mods.update(extra_mods)

    src = (PLUGIN / filename).read_text(encoding="utf-8")
    full_name = f"{_FAKE_PKG_NAME}.{mod_name}"
    mod = types.ModuleType(full_name)
    mod.__file__ = str(PLUGIN / filename)
    mod.__package__ = _FAKE_PKG_NAME
    prefix = f"{_FAKE_PKG_NAME}."
    with mock.patch.dict(sys.modules, stub_mods):
        sys.modules[full_name] = mod
        with mock.patch("atexit.register", lambda *_a, **_kw: None):
            exec(compile(src, str(PLUGIN / filename), "exec"), mod.__dict__)
        if mutator is not None:
            candidates = [filename] + list(LEGACY_TO_SUBMODULES.get(filename, ()))
            chosen_rel = None
            mut_src = None
            last_exc = None
            for cand in candidates:
                p = PLUGIN / cand
                if not p.is_file():
                    continue
                raw = p.read_text(encoding="utf-8")
                try:
                    out = mutator(raw)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    continue
                if out != raw:
                    chosen_rel = cand
                    mut_src = out
                    break
            if chosen_rel is None or mut_src is None:
                if last_exc is not None:
                    raise last_exc
                raise AssertionError(f"mutator made no change across {candidates}")
            parts = Path(chosen_rel).with_suffix("").parts
            if len(parts) > 1:
                sub_full = f"{_FAKE_PKG_NAME}.{'.'.join(parts)}"
                sub_mod = sys.modules.get(sub_full)
                if sub_mod is None:
                    sub_mod = __import__(sub_full, fromlist=["*"])
                with mock.patch("atexit.register", lambda *_a, **_kw: None):
                    exec(compile(mut_src, str(PLUGIN / chosen_rel), "exec"), sub_mod.__dict__)
            else:
                with mock.patch("atexit.register", lambda *_a, **_kw: None):
                    exec(compile(mut_src, str(PLUGIN / chosen_rel), "exec"), mod.__dict__)
        if extra_mods is not None:
            for k, v in list(sys.modules.items()):
                if k == _FAKE_PKG_NAME or k.startswith(prefix):
                    extra_mods[k] = v
    return mod


def _load_core_bundle(*, mutators: dict[str, object] | None = None):
    mutators = mutators or {}
    extra: dict[str, object] = {}
    capi = _load_plugin_module("qf_capi.py", "qf_capi", extra_mods=extra, mutator=mutators.get("qf_capi.py"))
    extra[f"{_FAKE_PKG_NAME}.qf_capi"] = capi
    qfh = _load_plugin_module("qf_file_hints.py", "qf_file_hints", extra_mods=extra, mutator=mutators.get("qf_file_hints.py"))
    extra[f"{_FAKE_PKG_NAME}.qf_file_hints"] = qfh
    qfe = _load_plugin_module(
        "qf_engine.py",
        "qf_engine",
        extra_mods=extra,
        mutator=mutators.get("qf_engine.py"),
    )
    extra[f"{_FAKE_PKG_NAME}.qf_engine"] = qfe
    sol = _load_plugin_module("qf_sol.py", "qf_sol", extra_mods=extra)
    extra[f"{_FAKE_PKG_NAME}.qf_sol"] = sol
    cs = types.ModuleType(f"{_FAKE_PKG_NAME}.qf_cond_select")
    mg = types.ModuleType(f"{_FAKE_PKG_NAME}.qf_multigpu")
    extra[f"{_FAKE_PKG_NAME}.qf_cond_select"] = cs
    extra[f"{_FAKE_PKG_NAME}.qf_multigpu"] = mg
    qfmp = _load_plugin_module(
        "qf_modelpatcher.py", "qf_modelpatcher", extra_mods=extra, mutator=mutators.get("qf_modelpatcher.py")
    )
    extra[f"{_FAKE_PKG_NAME}.qf_modelpatcher"] = qfmp
    return types.SimpleNamespace(capi=capi, qfh=qfh, qfe=qfe, qfmp=qfmp, sol=sol, cs=cs, mg=mg, extra=extra)


def _write_st(path: Path, header_obj: dict, payload: bytes = b"") -> Path:
    raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return path


def _make_fake_stat(base, **overrides):
    vals = {
        "st_mode": base.st_mode,
        "st_ino": base.st_ino,
        "st_dev": base.st_dev,
        "st_nlink": base.st_nlink,
        "st_uid": base.st_uid,
        "st_gid": base.st_gid,
        "st_size": base.st_size,
        "st_atime": base.st_atime,
        "st_mtime": base.st_mtime,
        "st_ctime": base.st_ctime,
        "st_atime_ns": base.st_atime_ns,
        "st_mtime_ns": base.st_mtime_ns,
        "st_ctime_ns": base.st_ctime_ns,
        "st_file_attributes": getattr(base, "st_file_attributes", 0),
    }
    vals.update(overrides)
    return types.SimpleNamespace(**vals)


class _FakeCDLL(ctypes.CDLL):
    """Real ctypes.CDLL subclass that never dlopens anything, supporting weakref."""

    def __init__(self, auth_fn):
        self.qf_auth_configure = auth_fn
        self.qf_last_error = lambda: b"mock err"
        self.qf_version = lambda: b"0.0.30"
        self.qf_upscale_plan_tiles = lambda *_a: 0
        self.qf_default_upscale_tile_plan_params = None

    def __getattr__(self, name):
        raise AttributeError(name)


class _FakeWinDLL(_FakeCDLL):
    """ctypes.CDLL subclass modeling Windows WinDLL handle semantics with weakref support."""


def _count_opens_wrapper(target_path: str, counter: list[int], real_os_open=os.open):
    real_target = os.path.realpath(target_path)

    def _wrapped(path, flags, *args, **kwargs):
        try:
            if os.path.realpath(os.fspath(path)) == real_target:
                counter[0] += 1
        except (TypeError, OSError):
            pass
        return real_os_open(path, flags, *args, **kwargs)

    return _wrapped


def _load_lora_header_safe_fn(qfh_mod):
    src = read_logical_source(PLUGIN, "__init__.py")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_read_lora_header_safe":
            mod_ast = ast.Module(body=[node], type_ignores=[])
            ns = {
                "_MAX_LORA_HEADER_BYTES": 128 * 1024 * 1024,
                "_qfh": qfh_mod,
                "_util": types.SimpleNamespace(_MAX_LORA_HEADER_BYTES=128 * 1024 * 1024, _qfh=qfh_mod),
            }
            exec(compile(mod_ast, str(PLUGIN / "__init__.py"), "exec"), ns)
            return ns["_read_lora_header_safe"]
    raise AssertionError("_read_lora_header_safe not found in __init__.py")


# ── C-01..C-04: P0-1 Binary Digest Cache ──────────────────────────────────────


class TestP0BinaryDigestCache(unittest.TestCase):
    def setUp(self):
        self.b = _load_core_bundle()
        self.qfe = self.b.qfe
        self.qfe.clear_file_digest_cache()

    def test_single_read_and_selective_md5(self):
        """C-01: Host lib read once across has_ready_so/resolve_so_path/_log_lib_fingerprint; kernel & WARN=0 MD5."""
        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td) / "bin" / "linux"
            pair_dir = bin_dir / "0.0.30-sm89-cu13"
            pair_dir.mkdir(parents=True)
            host_so = pair_dir / self.qfe._LIB_BASENAME
            kern_so = pair_dir / "libquantfunc_kernels.so"
            host_bytes = b"HOST-SO-CONTENT-" * 200
            kern_bytes = b"KERN-SO-CONTENT-" * 200
            host_so.write_bytes(host_bytes)
            kern_so.write_bytes(kern_bytes)
            aged_ns = time.time_ns() - 5_000_000_000
            os.utime(host_so, ns=(aged_ns, aged_ns))
            os.utime(kern_so, ns=(aged_ns, aged_ns))
            host_sha = hashlib.sha256(host_bytes).hexdigest()
            host_md5 = hashlib.md5(host_bytes).hexdigest()
            kern_sha = hashlib.sha256(kern_bytes).hexdigest()
            marker = {
                "version": "0.0.30",
                "set": "sm89",
                "cuda": 13,
                "sms": [89],
                "host": self.qfe._LIB_BASENAME,
                "kernel": "libquantfunc_kernels.so",
                "sha256": {self.qfe._LIB_BASENAME: host_sha, "libquantfunc_kernels.so": kern_sha},
            }
            (bin_dir / ".engine-sm89-cu13.json").write_text(json.dumps(marker), encoding="utf-8")

            host_opens = [0]
            kern_md5_calls = [0]
            real_md5 = hashlib.md5

            def _spy_md5(*a, **kw):
                kern_md5_calls[0] += 1
                return real_md5(*a, **kw)

            with (
                mock.patch.object(self.qfe, "_engine_bin_dir", return_value=str(bin_dir)),
                mock.patch.object(self.qfe, "_engine_platform", return_value=self.qfe._ENGINE_PLATFORMS["linux"]),
                mock.patch.object(self.qfe, "_installed_pair", return_value=(str(bin_dir / ".engine-sm89-cu13.json"), marker)),
                mock.patch.object(self.qfe, "_harden_posix_mode", lambda *_a, **_kw: None),
                mock.patch.object(self.qfe.os, "open", side_effect=_count_opens_wrapper(str(host_so), host_opens)),
                mock.patch.object(self.qfe.hashlib, "md5", side_effect=_spy_md5),
                mock.patch.object(time, "time_ns", side_effect=lambda _r=time.time_ns: _r() + 10_000_000_000),
                mock.patch.dict(os.environ, {"QF_NATIVE_SO_PATH": ""}, clear=False),
            ):
                self.qfe._LOG_LEVEL = None
                self.assertTrue(self.qfe.has_ready_so())
                resolved = self.qfe.resolve_so_path()
                self.assertEqual(os.path.realpath(resolved), os.path.realpath(str(host_so)))
                ident = self.qfe._file_identity(resolved)
                self.qfe._LOG_LEVEL = 2
                printed = []
                with mock.patch.object(self.qfe, "say", side_effect=lambda msg, **_kw: printed.append(msg)):
                    self.qfe._log_lib_fingerprint(
                        types.SimpleNamespace(qf_version=lambda: b"0.0.30"), resolved, ident
                    )
                self.assertEqual(host_opens[0], 1)
                self.assertEqual(kern_md5_calls[0], 1)  # ONLY for host_so, NOT kern_so!
                self.assertTrue(any(f"md5={host_md5}" in line for line in printed), printed)

                # WARN mode (log_level=3) computes ZERO md5 even for host lib
                self.qfe.clear_file_digest_cache()
                kern_md5_calls[0] = 0
                self.qfe._LOG_LEVEL = 3
                self.assertEqual(self.qfe._sha256_of(str(host_so)), host_sha)
                self.assertEqual(self.qfe._sha256_of(str(kern_so)), kern_sha)
                self.assertEqual(kern_md5_calls[0], 0)

    def test_invalidation_chmod_and_normcase(self):
        """C-02: new ino, size, ctime_ns, and mtime_ns invalidate; normcase shares entry."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / self.qfe._LIB_BASENAME
            p.write_bytes(b"ALPHA-12345")
            aged_ns = time.time_ns() - 5_000_000_000
            os.utime(p, ns=(aged_ns, aged_ns))
            opens = [0]
            real_time_ns = time.time_ns
            with (
                mock.patch.object(self.qfe.os, "open", side_effect=_count_opens_wrapper(str(p), opens)),
                mock.patch.object(time, "time_ns", side_effect=lambda: real_time_ns() + 10_000_000_000),
            ):
                h1 = self.qfe._sha256_of(str(p))
                self.assertEqual(opens[0], 1)
                # Repeated read of unchanged aged file is a cache hit
                self.assertEqual((self.qfe._sha256_of(str(p)), opens[0]), (h1, 1))
                # ctime_ns change MUST invalidate cache (kills M7 drop_ctime_key mutation deterministically)
                st_base = os.stat(p)
                shifted_ctime = _make_fake_stat(st_base, st_ctime_ns=st_base.st_ctime_ns + 5_000_000)
                with (
                    mock.patch.object(self.qfe.os, "stat", return_value=shifted_ctime),
                    mock.patch.object(self.qfe.os, "fstat", return_value=shifted_ctime),
                ):
                    h2 = self.qfe._sha256_of(str(p))
                self.assertEqual(h2, h1)
                self.assertEqual(opens[0], 2)
                # Real chmod also succeeds cleanly without error
                os.chmod(p, 0o644)
                os.chmod(p, 0o755)
                self.assertEqual(self.qfe._sha256_of(str(p)), h1)
                # normcase aliasing -> shared single entry (NO cache clear between aliases!)
                real_normcase = os.path.normcase
                real_realpath = os.path.realpath
                upper_mode = [False]
                with (
                    mock.patch.object(self.qfe.os.path, "normcase", side_effect=lambda s: real_normcase(s).lower()),
                    mock.patch.object(
                        self.qfe.os.path,
                        "realpath",
                        side_effect=lambda s: real_realpath(s).upper() if upper_mode[0] else real_realpath(s),
                    ),
                ):
                    self.qfe.clear_file_digest_cache()
                    prev_alias_opens = opens[0]
                    h_alias = self.qfe._sha256_of(str(p))
                    upper_mode[0] = True
                    h_up = self.qfe._sha256_of(str(p))
                    self.assertEqual(len(self.qfe._FILE_DIGEST_CACHE), 1)
                    self.assertEqual(opens[0], prev_alias_opens + 1)
                    self.assertEqual((h_alias, h_up), (h1, h1))
                # Size change invalidates
                p.write_bytes(b"BETA-123456789")
                os.utime(p, ns=(aged_ns, aged_ns))
                self.assertEqual(self.qfe._sha256_of(str(p)), hashlib.sha256(b"BETA-123456789").hexdigest())
                # Atomic replace (new inode) invalidates even with same size, mtime, and ctime
                st_old = os.stat(p)
                p_new = Path(td) / "new.so"
                p_new.write_bytes(b"GAMM-123456789")
                os.utime(p_new, ns=(st_old.st_atime_ns, aged_ns))
                os.replace(p_new, p)
                st_rep = os.stat(p)
                same_ctime_rep = _make_fake_stat(st_rep, st_ctime_ns=st_old.st_ctime_ns)
                with (
                    mock.patch.object(self.qfe.os, "stat", return_value=same_ctime_rep),
                    mock.patch.object(self.qfe.os, "fstat", return_value=same_ctime_rep),
                ):
                    self.assertEqual(self.qfe._sha256_of(str(p)), hashlib.sha256(b"GAMM-123456789").hexdigest())
                # mtime_ns change invalidates even with unchanged ctime
                before_m = len(self.qfe._FILE_DIGEST_CACHE)
                st_cur = os.stat(p)
                self.assertEqual(self.qfe._sha256_of(str(p)), hashlib.sha256(b"GAMM-123456789").hexdigest())
                shifted_mtime = _make_fake_stat(st_cur, st_mtime_ns=st_cur.st_mtime_ns - 5_000_000)
                prev_opens = opens[0]
                with (
                    mock.patch.object(self.qfe.os, "stat", return_value=shifted_mtime),
                    mock.patch.object(self.qfe.os, "fstat", return_value=shifted_mtime),
                ):
                    self.qfe._sha256_of(str(p))
                self.assertEqual(opens[0], prev_opens + 1)
                self.assertGreaterEqual(len(self.qfe._FILE_DIGEST_CACHE), before_m)

    def test_toctou_fifo_zero_ino_and_symlink_guards(self):
        """C-03: A->B swap, fst_pre!=fst_post, total_read!=size, st_ino==0 never cache; FIFO no-hang; symlink before hash."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eng.so"
            p.write_bytes(b"PAYLOAD-DATA")
            aged_ns = time.time_ns() - 5_000_000_000
            os.utime(p, ns=(aged_ns, aged_ns))
            real_stat = os.stat
            real_fstat = os.fstat
            base_st = real_stat(p)
            real_time_ns = time.time_ns
            with mock.patch.object(time, "time_ns", side_effect=lambda: real_time_ns() + 10_000_000_000):
                # 1) st_pre != fst_pre (A->B swap)
                with mock.patch.object(
                    self.qfe.os, "stat", return_value=_make_fake_stat(base_st, st_ino=base_st.st_ino + 99)
                ):
                    self.assertEqual(self.qfe._sha256_of(str(p)), hashlib.sha256(b"PAYLOAD-DATA").hexdigest())
                self.assertEqual(len(self.qfe._FILE_DIGEST_CACHE), 0)

                # 2) fst_pre != fst_post
                fstat_seq = [base_st, _make_fake_stat(base_st, st_mtime_ns=base_st.st_mtime_ns + 100)]
                with mock.patch.object(self.qfe.os, "fstat", side_effect=lambda _fd: fstat_seq.pop(0)):
                    self.assertEqual(self.qfe._sha256_of(str(p)), hashlib.sha256(b"PAYLOAD-DATA").hexdigest())
                self.assertEqual(len(self.qfe._FILE_DIGEST_CACHE), 0)

                # 3) total_read != fst_pre.st_size
                fake_bigger = _make_fake_stat(base_st, st_size=base_st.st_size + 10)
                with (
                    mock.patch.object(self.qfe.os, "stat", return_value=fake_bigger),
                    mock.patch.object(self.qfe.os, "fstat", return_value=fake_bigger),
                ):
                    self.assertEqual(self.qfe._sha256_of(str(p)), hashlib.sha256(b"PAYLOAD-DATA").hexdigest())
                self.assertEqual(len(self.qfe._FILE_DIGEST_CACHE), 0)

                # 4) st_ino == 0 (FAT32 / SMB pseudo-inode)
                fake_zero = _make_fake_stat(base_st, st_ino=0)
                with (
                    mock.patch.object(self.qfe.os, "stat", return_value=fake_zero),
                    mock.patch.object(self.qfe.os, "fstat", return_value=fake_zero),
                ):
                    self.assertEqual(self.qfe._sha256_of(str(p)), hashlib.sha256(b"PAYLOAD-DATA").hexdigest())
                self.assertEqual(len(self.qfe._FILE_DIGEST_CACHE), 0)

            # 5) FIFO rejected non-blockingly
            if hasattr(os, "mkfifo"):
                fifo = Path(td) / "eng.fifo"
                os.mkfifo(fifo)
                t0 = time.monotonic()
                with self.assertRaises(OSError):
                    self.qfe._sha256_of(str(fifo))
                self.assertLess(time.monotonic() - t0, 1.0)

            # 6) _pair_intact rejects symlink pair/fp before _sha256_of
            bin_dir = Path(td) / "bin" / "linux"
            real_pair = bin_dir / "real-pair"
            real_pair.mkdir(parents=True)
            real_fp = real_pair / "libquantfunc.so"
            real_fp.write_bytes(b"OK")
            link_pair = bin_dir / "0.0.30-sm89-cu13"
            os.symlink(real_pair, link_pair)
            marker = {
                "version": "0.0.30",
                "set": "sm89",
                "cuda": 13,
                "sha256": {"libquantfunc.so": hashlib.sha256(b"OK").hexdigest()},
            }
            sha_calls = [0]
            with (
                mock.patch.object(self.qfe, "_engine_bin_dir", return_value=str(bin_dir)),
                mock.patch.object(self.qfe, "_sha256_of", side_effect=lambda _p: (sha_calls.__setitem__(0, sha_calls[0] + 1), "")[1]),
            ):
                self.assertFalse(self.qfe._pair_intact(marker))
                self.assertEqual(sha_calls[0], 0)
                os.unlink(link_pair)
                link_pair.mkdir()
                os.symlink(real_fp, link_pair / "libquantfunc.so")
                self.assertFalse(self.qfe._pair_intact(marker))
                self.assertEqual(sha_calls[0], 0)
            self.assertIs(real_fstat, os.fstat)

    def test_lru_clear_and_threads(self):
        """C-04: LRU-64 eviction, 8-thread concurrent hashing, clear_file_digest_cache()."""
        with tempfile.TemporaryDirectory() as td:
            files = []
            aged_ns = time.time_ns() - 5_000_000_000
            for i in range(80):
                fp = Path(td) / f"f_{i}.so"
                fp.write_bytes(f"item-{i}".encode("ascii"))
                os.utime(fp, ns=(aged_ns, aged_ns))
                files.append(fp)
            first_key = None
            real_time_ns = time.time_ns
            with mock.patch.object(time, "time_ns", side_effect=lambda: real_time_ns() + 10_000_000_000):
                for idx, fp in enumerate(files):
                    self.qfe._sha256_of(str(fp))
                    if idx == 0:
                        first_key = next(iter(self.qfe._FILE_DIGEST_CACHE.keys()))
            self.assertEqual(len(self.qfe._FILE_DIGEST_CACHE), 64)
            self.assertNotIn(first_key, self.qfe._FILE_DIGEST_CACHE)

            # 8 concurrent threads hashing the same file produce identical digests
            target = files[-1]
            expected = hashlib.sha256(target.read_bytes()).hexdigest()
            barrier = threading.Barrier(8)
            results = []
            errors = []

            def _worker():
                try:
                    barrier.wait(timeout=5)
                    results.append(self.qfe._sha256_of(str(target)))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=_worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)
            self.assertEqual(errors, [])
            self.assertEqual(results, [expected] * 8)

            self.qfe.clear_file_digest_cache()
            self.assertEqual(len(self.qfe._FILE_DIGEST_CACHE), 0)


# ── C-06..C-07: P1-1 Non-blocking Startup Device ID Probe ─────────────────────


class TestP1StartupAsyncProbe(unittest.TestCase):
    def setUp(self):
        self.b = _load_core_bundle()
        self.qfe = self.b.qfe
        self.qfe._LIB = None
        self.qfe._CACHED_MACHINE_GPU_UUID = None
        self.qfe._DEVICE_ID_ANNOUNCED = False
        self.qfe._DEVICE_ID_STATE.rank = 0
        self.qfe._DEVICE_ID_STATE.gen = 0
        self.qfe._DEVICE_ID_STATE.inflight = 0

    def test_nonblocking_windows_flags_and_shutdown(self):
        """C-06: __init__.py spawns daemon bg thread with zero imports & literal call; Windows flag & finalizing safe."""
        init_src = read_logical_source(PLUGIN, "__init__.py")
        self.assertIn("qfe.announce_device_id()", init_src)
        warn_pos = init_src.find("warn_if_stale(")
        bg_pos = init_src.find("def _announce_device_id_bg():")
        self.assertGreater(warn_pos, 0)
        self.assertGreater(bg_pos, warn_pos)

        tree = ast.parse(init_src)
        bg_fn = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_announce_device_id_bg"
        )
        self.assertFalse(any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(bg_fn)))

        # Verify slow announce returns immediately (<0.2s) from extracted startup snippet
        done = threading.Event()

        def _slow_announce():
            time.sleep(2.0)
            done.set()

        fake_qfe = types.SimpleNamespace(announce_device_id=_slow_announce)
        stmt_nodes = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_announce_device_id_bg":
                stmt_nodes.append(node)
        self.assertEqual(len(stmt_nodes), 1)
        t0 = time.monotonic()
        _fake_log = types.SimpleNamespace(debug=lambda *_a: None)
        ns = {
            "sys": sys,
            "threading": threading,
            "qfe": fake_qfe,
            "_log": _fake_log,
            "_util": types.SimpleNamespace(_log=_fake_log),
        }
        exec(compile(ast.Module(body=[stmt_nodes[0]], type_ignores=[]), "__init__.py", "exec"), ns)
        th = threading.Thread(target=ns["_announce_device_id_bg"], daemon=True)
        th.start()
        self.assertLess(time.monotonic() - t0, 0.2)
        self.assertFalse(done.is_set())

        # Windows CREATE_NO_WINDOW forwarding
        seen_kw = {}

        def _fake_co(_cmd, **kw):
            seen_kw.update(kw)
            return "GPU-9F8E7D6C-5B4A-3210-FEDC-BA9876543210\n"

        with (
            mock.patch.object(self.qfe.os, "name", "nt"),
            mock.patch.object(self.qfe.subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True),
            mock.patch.object(self.qfe, "_find_nvidia_smi", return_value="nvidia-smi.exe"),
            mock.patch.object(self.qfe.subprocess, "check_output", side_effect=_fake_co),
        ):
            self.qfe.probe_machine_gpu_uuid(force_refresh=True)
        self.assertEqual(seen_kw.get("creationflags"), 0x08000000)

        # Finalizing / closed stdout safety
        self.qfe._CACHED_MACHINE_GPU_UUID = None
        self.qfe._DEVICE_ID_ANNOUNCED = False
        with mock.patch.object(self.qfe.sys, "is_finalizing", return_value=True):
            self.assertEqual(self.qfe.announce_device_id(), "")
        with (
            mock.patch.object(self.qfe, "probe_machine_gpu_uuid", return_value="3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"),
            mock.patch.object(self.qfe, "say", side_effect=ValueError("I/O operation on closed file")),
        ):
            self.assertEqual(self.qfe.announce_device_id(), "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1")

    def test_singleflight_authority_rank_and_announce_once(self):
        """C-07: 8-thread single-flight spawns 1 nvidia-smi; slow nvidia-smi cannot overwrite ABI17; announce once."""
        smi_calls = [0]
        smi_lock = threading.Lock()
        smi_entered = threading.Event()
        release_smi = threading.Event()
        raw_uuid_b = "11223344-5566-7788-99aa-bbccddeeff00"
        uuid_a = "9a6c01e9-a43f-5a24-b81c-f83e09777484"
        expected_b, _, _ = self.qfe.compute_machine_gpu_uuid([raw_uuid_b])

        def _slow_smi(*_a, **_kw):
            with smi_lock:
                smi_calls[0] += 1
            smi_entered.set()
            release_smi.wait(timeout=5)
            return f"{raw_uuid_b}\n"

        # Part A: 8 threads hit single-flight -> only 1 subprocess call
        barrier = threading.Barrier(8)
        results = []
        spoken = []
        with (
            mock.patch.object(self.qfe, "_find_nvidia_smi", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(self.qfe.subprocess, "check_output", side_effect=_slow_smi),
            mock.patch.object(self.qfe, "say", side_effect=lambda msg, **_kw: spoken.append(msg)),
        ):
            def _worker():
                barrier.wait(timeout=5)
                results.append(self.qfe.announce_device_id())

            threads = [threading.Thread(target=_worker) for _ in range(8)]
            for t in threads:
                t.start()
            self.assertTrue(smi_entered.wait(timeout=5))
            time.sleep(0.05)
            release_smi.set()
            for t in threads:
                t.join(timeout=5)

        self.assertEqual(smi_calls[0], 1)
        self.assertEqual(results, [expected_b] * 8)
        self.assertEqual(len(spoken), 1)

        # Part B: Slow nvidia-smi cannot overwrite authoritative ABI 17 UUID_A
        self.qfe._CACHED_MACHINE_GPU_UUID = None
        self.qfe._LIB = None
        smi_entered.clear()
        release_smi.clear()
        slow_out = []

        with (
            mock.patch.object(self.qfe, "_find_nvidia_smi", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(self.qfe.subprocess, "check_output", side_effect=_slow_smi),
            mock.patch.object(self.qfe, "has_native_trust_api", return_value=True),
            mock.patch.object(self.qfe, "query_hardware_ids", return_value={"machine_gpu_uuid": uuid_a}),
        ):
            t_smi = threading.Thread(target=lambda: slow_out.append(self.qfe.probe_machine_gpu_uuid()))
            t_smi.start()
            self.assertTrue(smi_entered.wait(timeout=5))
            self.qfe._LIB = object()
            got_abi = self.qfe.probe_machine_gpu_uuid(force_refresh=True)
            self.assertEqual(got_abi, uuid_a)
            release_smi.set()
            t_smi.join(timeout=5)

        self.assertEqual(self.qfe._CACHED_MACHINE_GPU_UUID, uuid_a)
        self.assertEqual(slow_out, [uuid_a])

        # Manual reset of _CACHED_MACHINE_GPU_UUID resets rank so fallback works again
        self.qfe._LIB = None
        self.qfe._CACHED_MACHINE_GPU_UUID = None
        release_smi.set()
        with (
            mock.patch.object(self.qfe, "_find_nvidia_smi", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(self.qfe.subprocess, "check_output", return_value=f"{raw_uuid_b}\n"),
        ):
            self.assertEqual(self.qfe.probe_machine_gpu_uuid(), expected_b)


# ── C-09: P1-2 LTX-2.5 Single-Pass Scan ───────────────────────────────────────


class TestP1LtxSinglePass(unittest.TestCase):
    def setUp(self):
        self.b = _load_core_bundle()
        self.ltx = _load_plugin_module("qf_ltx_modelpatcher.py", "qf_ltx_modelpatcher", extra_mods=self.b.extra)
        self.ltx.clear_ltx_prefix_cache()

    def test_single_pass_spoof_fifo_and_invalidation(self):
        """C-09: 8477-key single pass (open==1), error branch reuses has_vid, 0 json.loads, spoof/FIFO/zero-ino."""
        with tempfile.TemporaryDirectory() as td:
            many = {f"blocks.{i}.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for i in range(8477)}
            many[self.ltx._CONN_VID_PREFIX + "w"] = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
            many[self.ltx._CONN_AUD_PREFIX + "w"] = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
            p_full = _write_st(Path(td) / "full.safetensors", many, b"\x00\x00")

            p_vid_only = _write_st(
                Path(td) / "vid_only.safetensors",
                {
                    "__metadata__": {"note": self.ltx._CONN_AUD_PREFIX + "spoof"},
                    self.ltx._CONN_VID_PREFIX + "w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                },
                b"\x00\x00",
            )

            p_spoof = _write_st(
                Path(td) / "spoof.safetensors",
                {
                    "__metadata__": {"spoof": self.ltx._CONN_VID_PREFIX + "x"},
                    "val": self.ltx._CONN_AUD_PREFIX + "y",
                    "other.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                },
                b"\x00\x00",
            )

            opens_full = [0]
            opens_vid = [0]
            with (
                mock.patch.object(json, "loads", side_effect=AssertionError("json.loads forbidden")),
                mock.patch.object(os, "open", side_effect=_count_opens_wrapper(str(p_full), opens_full)),
            ):
                self.assertEqual(self.ltx._resolve_ltx_connectors(str(p_full)), str(p_full))
                self.assertEqual(opens_full[0], 1)

            with (
                mock.patch.object(json, "loads", side_effect=AssertionError("json.loads forbidden")),
                mock.patch.object(os, "open", side_effect=_count_opens_wrapper(str(p_vid_only), opens_vid)),
            ):
                with self.assertRaisesRegex(RuntimeError, "packs video_embeddings_connector but NOT audio"):
                    self.ltx._resolve_ltx_connectors(str(p_vid_only))
                self.assertEqual(opens_vid[0], 1)

            # Sibling *connector*.safetensors single-pass scan (open == 1 on sibling)
            sib_dir = Path(td) / "ltx_sib"
            sib_dir.mkdir()
            p_base = _write_st(
                sib_dir / "transformer.safetensors",
                {"transformer_blocks.0.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}},
                b"\x00\x00",
            )
            p_conn = _write_st(
                sib_dir / "ltx_av_connectors.safetensors",
                {
                    self.ltx._CONN_VID_PREFIX + "w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                    self.ltx._CONN_AUD_PREFIX + "w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                },
                b"\x00\x00",
            )
            sib_opens = [0]
            with (
                mock.patch.object(json, "loads", side_effect=AssertionError("json.loads forbidden")),
                mock.patch.object(os, "open", side_effect=_count_opens_wrapper(str(p_conn), sib_opens)),
            ):
                self.assertEqual(self.ltx._resolve_ltx_connectors(str(p_base)), str(p_conn))
                self.assertEqual(sib_opens[0], 1)

            with mock.patch.object(json, "loads", side_effect=AssertionError("json.loads forbidden")):
                self.assertEqual(
                    self.ltx._file_has_prefixes(str(p_spoof), (self.ltx._CONN_VID_PREFIX, self.ltx._CONN_AUD_PREFIX)),
                    (False, False),
                )

            # Overwrite invalidates cache
            _write_st(
                p_spoof,
                {self.ltx._CONN_VID_PREFIX + "real": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}},
                b"\x00\x00",
            )
            self.assertTrue(self.ltx._file_has_prefix(str(p_spoof), self.ltx._CONN_VID_PREFIX))

            # st_ino == 0 never cached
            self.ltx.clear_ltx_prefix_cache()
            base_st = os.stat(p_spoof)
            fake_zero = _make_fake_stat(base_st, st_ino=0)
            with (
                mock.patch.object(self.ltx.os, "stat", return_value=fake_zero),
                mock.patch.object(os, "fstat", return_value=fake_zero),
            ):
                self.assertTrue(self.ltx._file_has_prefix(str(p_spoof), self.ltx._CONN_VID_PREFIX))
            self.assertEqual(len(self.ltx._LTX_PREFIX_CACHE), 0)

            # FIFO returns False without hanging
            if hasattr(os, "mkfifo"):
                fifo = Path(td) / "ltx.fifo"
                os.mkfifo(fifo)
                t0 = time.monotonic()
                self.assertFalse(self.ltx._file_has_prefix(str(fifo), self.ltx._CONN_VID_PREFIX))
                self.assertLess(time.monotonic() - t0, 1.0)


# ── C-11..C-13: P1-3 Cross-Loader Header Cache, FastCLIP Lazy mmap, Unload ────


class TestP1HeaderCache(unittest.TestCase):
    def setUp(self):
        self.b = _load_core_bundle()
        self.qfh = self.b.qfh
        self.qfmp = self.b.qfmp
        self.qfh.clear_safetensors_header_cache()

    def test_all_comfy_loaders_cache_hit_and_lazy_mmap(self):
        """C-11: cross-loader header reuse, FastCLIP lazy mmap, FIBO2 zero 2nd open, LoRA cache & metadata check."""
        qfh3 = _load_plugin_module("qf_h3_vae.py", "qf_h3_vae", extra_mods=self.b.extra)
        self.b.extra[f"{_FAKE_PKG_NAME}.qf_h3_vae"] = qfh3
        qffv = _load_plugin_module("qf_fast_vae.py", "qf_fast_vae", extra_mods=self.b.extra)
        qfvsr = _load_plugin_module("qf_vsr_common.py", "qf_vsr_common", extra_mods=self.b.extra)
        qfup = _load_plugin_module("qf_h3_latent_upscaler.py", "qf_h3_latent_upscaler", extra_mods=self.b.extra)
        qffc = _load_plugin_module("qf_fast_clip.py", "qf_fast_clip", extra_mods=self.b.extra)
        qff2 = _load_plugin_module("qf_fibo2_modelpatcher.py", "qf_fibo2_modelpatcher", extra_mods=self.b.extra)
        lora_read = _load_lora_header_safe_fn(self.qfh)
        qfh3.clear_h3_vae_header_cache()

        with tempfile.TemporaryDirectory() as td:
            # 1) verify_checkpoint_header_for_family -> qfmp.read_safetensors_header hits cache (0 extra parse)
            p_fam = _write_st(
                Path(td) / "fam.safetensors",
                {
                    "perceiver.latent_queries": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                    "layers.0.attention.qkv.qweight": {"dtype": "U8", "shape": [4], "data_offsets": [4, 8]},
                    "layers.0.attention.qkv.wscales": {"dtype": "F16", "shape": [2], "data_offsets": [8, 12]},
                    "final_layer.linear.qweight": {"dtype": "U8", "shape": [4], "data_offsets": [12, 16]},
                    "final_layer.linear.wscales": {"dtype": "F16", "shape": [2], "data_offsets": [16, 20]},
                },
                b"\x00" * 20,
            )
            parses = [0]
            real_strict = self.qfh.strict_json_loads

            def _spy_strict(*a, **kw):
                parses[0] += 1
                return real_strict(*a, **kw)

            with mock.patch.object(self.qfh, "strict_json_loads", side_effect=_spy_strict):
                self.qfh.verify_checkpoint_header_for_family(
                    str(p_fam), "fibo2", model_config="fibo2", expected_patterns=("*fibo*",)
                )
                self.assertEqual(parses[0], 1)
                hdr = self.qfmp.read_safetensors_header(str(p_fam), "test")
                self.assertIn("perceiver.latent_queries", hdr)
                self.assertEqual(parses[0], 1)
                # Second verify_checkpoint_header_for_family call also hits cache (0 extra parse)
                self.qfh.verify_checkpoint_header_for_family(
                    str(p_fam), "fibo2", model_config="fibo2", expected_patterns=("*fibo*",)
                )
                self.assertEqual(parses[0], 1)

            # 2) FastVAE -> H3 VAE delegation hits _H3_VAE_HEADER_CACHE (only 1 parse)
            p_vae = _write_st(
                Path(td) / "vae.safetensors",
                {
                    "__metadata__": {"format": "pt"},
                    "encoder.conv_in.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
                    "blocks.0.attn.to_qkv.weight": {"dtype": "F16", "shape": [1], "data_offsets": [2, 4]},
                },
                b"\x00" * 4,
            )
            vae_parses = [0]
            real_h3_strict = qfh3._strict_json_loads
            fake_h3_spec = types.SimpleNamespace(
                arch="sol",
                latent_channels=16,
                out_channels=3,
                vae_ratio=8,
                vae_ratio_t=4,
                not_video=False,
                has_encoder=True,
                is_sealed=False,
                quant=None,
                checkpoint_dtype="F16",
                metadata={},
            )
            with (
                mock.patch.object(
                    qfh3,
                    "_strict_json_loads",
                    side_effect=lambda *a, **k: (vae_parses.__setitem__(0, vae_parses[0] + 1), real_h3_strict(*a, **k))[1],
                ),
                mock.patch.object(qfh3, "detect_h3_vae_checkpoint", wraps=qfh3.detect_h3_vae_checkpoint) as spy_det_h3,
            ):
                try:
                    qffv.detect_fast_vae_checkpoint(str(p_vae), raise_on_unsupported=True)
                except ValueError:
                    pass
                self.assertGreaterEqual(spy_det_h3.call_count, 1)
                self.assertEqual(vae_parses[0], 1)
            self.assertIsNotNone(fake_h3_spec)

            # 3) qf_vsr_common.read_safetensors_header_safe hits cache on 2nd call
            p_vsr = _write_st(
                Path(td) / "vsr.safetensors",
                {"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}},
                b"\x00" * 4,
            )
            vsr_opens = [0]
            with mock.patch.object(os, "open", side_effect=_count_opens_wrapper(str(p_vsr), vsr_opens)):
                qfvsr.read_safetensors_header_safe(str(p_vsr))
                qfvsr.read_safetensors_header_safe(str(p_vsr))
            self.assertEqual(vsr_opens[0], 1)

            # 4) qf_h3_latent_upscaler._read_safetensors_header reuses cache
            up_opens = [0]
            with mock.patch.object(os, "open", side_effect=_count_opens_wrapper(str(p_vsr), up_opens)):
                meta = qfup._read_safetensors_header(str(p_vsr))
                meta2 = qfup._read_safetensors_header(str(p_vsr))
            self.assertEqual(meta, meta2)
            self.assertEqual(up_opens[0], 0)  # already cached by qf_vsr_common!

            # 5) LoRA header reader reuses cache & rejects non dict[str, str] metadata
            lora_opens = [0]
            with mock.patch.object(os, "open", side_effect=_count_opens_wrapper(str(p_vsr), lora_opens)):
                keys, lmeta = lora_read(str(p_vsr))
            self.assertEqual((keys, lmeta, lora_opens[0]), (["w"], {}, 0))
            p_bad_lora = _write_st(
                Path(td) / "bad_lora.safetensors",
                {"__metadata__": {"n": 123}, "w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}},
                b"\x00" * 2,
            )
            with self.assertRaisesRegex(ValueError, "dict\\[str, str\\]"):
                lora_read(str(p_bad_lora))

            # 6) FastCLIP lazy mmap: 0 mmap without .comfy_quant; 1 mmap with .comfy_quant
            p_clip_plain = _write_st(
                Path(td) / "clip_plain.safetensors",
                {"text_model.encoder.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}},
                b"\x00" * 4,
            )
            cq_bytes = json.dumps({"format": "int8_tensorwise"}).encode("utf-8")
            p_clip_cq = _write_st(
                Path(td) / "clip_cq.safetensors",
                {
                    "text_model.l0.weight": {"dtype": "I8", "shape": [4], "data_offsets": [0, 4]},
                    "text_model.l0.comfy_quant": {"dtype": "U8", "shape": [len(cq_bytes)], "data_offsets": [4, 4 + len(cq_bytes)]},
                },
                b"\x00" * 4 + cq_bytes,
            )
            mmap_calls = [0]
            real_open_mmap = qffc._open_mmap_ro
            with mock.patch.object(
                qffc, "_open_mmap_ro", side_effect=lambda *a, **k: (mmap_calls.__setitem__(0, mmap_calls[0] + 1), real_open_mmap(*a, **k))[1]
            ):
                qffc.inspect_clip_checkpoint(str(p_clip_plain), type_name="stable_diffusion")
                self.assertEqual(mmap_calls[0], 0)
                qffc.inspect_clip_checkpoint(str(p_clip_cq), type_name="stable_diffusion")
                self.assertEqual(mmap_calls[0], 1)

            # 7) FIBO2 zero 2nd open without .comfy_quant/.comfy_attention.config; sidecar validated when present
            mf = {
                "convrot_groupsize": 256,
                "max_comfy_attention_config_bytes": 16384,
                "required_tensor_hints": ["anchor.a"],
                "exclude_tensor_hints": [],
            }
            p_fibo_no_cq = _write_st(
                Path(td) / "fibo_nocq.safetensors",
                {
                    "perceiver.latent_queries": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                    "layers.0.attention.qkv.qweight": {"dtype": "U8", "shape": [4], "data_offsets": [4, 8]},
                    "layers.0.attention.qkv.wscales": {"dtype": "F16", "shape": [2], "data_offsets": [8, 12]},
                    "final_layer.linear.qweight": {"dtype": "U8", "shape": [4], "data_offsets": [12, 16]},
                    "final_layer.linear.wscales": {"dtype": "F16", "shape": [2], "data_offsets": [16, 20]},
                },
                b"\x00" * 20,
            )
            fibo_opens = [0]
            real_builtin_open = open

            def _spy_open(path, *a, **k):
                try:
                    if os.path.realpath(os.fspath(path)) == os.path.realpath(str(p_fibo_no_cq)):
                        fibo_opens[0] += 1
                except (TypeError, OSError):
                    pass
                return real_builtin_open(path, *a, **k)

            with mock.patch("builtins.open", side_effect=_spy_open):
                qff2._require_fibo2_checkpoint(str(p_fibo_no_cq), manifest=mf)
            self.assertEqual(fibo_opens[0], 0)

            fibo_cq = json.dumps({"format": "int8_tensorwise"}).encode("utf-8")
            p_fibo_cq = _write_st(
                Path(td) / "fibo_cq.safetensors",
                {
                    "perceiver.latent_queries": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                    "layers.0.attention.qkv.weight": {"dtype": "I8", "shape": [4], "data_offsets": [4, 8]},
                    "layers.0.attention.qkv.comfy_quant": {"dtype": "U8", "shape": [len(fibo_cq)], "data_offsets": [8, 8 + len(fibo_cq)]},
                    "final_layer.linear.weight": {"dtype": "I8", "shape": [2, 2], "data_offsets": [8 + len(fibo_cq), 12 + len(fibo_cq)]},
                },
                b"\x00" * 8 + fibo_cq + b"\x00" * 4,
            )
            qff2._require_fibo2_checkpoint(str(p_fibo_cq), manifest=mf)

            # FIBO2 .comfy_attention.config sidecar is still opened and validated (corrupt payload rejected)
            bad_attn_raw = b"{not-json"
            p_fibo_attn = _write_st(
                Path(td) / "fibo_attn_bad.safetensors",
                {
                    "perceiver.latent_queries": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                    "layers.0.attention.qkv.qweight": {"dtype": "U8", "shape": [4], "data_offsets": [4, 8]},
                    "layers.0.attention.qkv.wscales": {"dtype": "F16", "shape": [2], "data_offsets": [8, 12]},
                    "layers.0.attention.comfy_attention.config": {"dtype": "U8", "shape": [len(bad_attn_raw)], "data_offsets": [12, 12 + len(bad_attn_raw)]},
                    "final_layer.linear.qweight": {"dtype": "U8", "shape": [4], "data_offsets": [12 + len(bad_attn_raw), 16 + len(bad_attn_raw)]},
                    "final_layer.linear.wscales": {"dtype": "F16", "shape": [2], "data_offsets": [16 + len(bad_attn_raw), 20 + len(bad_attn_raw)]},
                },
                b"\x00" * 12 + bad_attn_raw + b"\x00" * 8,
            )
            with self.assertRaisesRegex(ValueError, "comfy_attention.config"):
                qff2._require_fibo2_checkpoint(str(p_fibo_attn), manifest=mf)

    def test_security_immutability_filesize_and_error_contracts(self):
        """C-12: copy-on-read, strict direction, max_bytes, \\u0000 scan, BytesIO, truncated file_size, 4B GGUF, error msgs."""
        qfvsr = _load_plugin_module("qf_vsr_common.py", "qf_vsr_common", extra_mods=self.b.extra)
        qfup = _load_plugin_module("qf_h3_latent_upscaler.py", "qf_h3_latent_upscaler", extra_mods=self.b.extra)

        with tempfile.TemporaryDirectory() as td:
            p = _write_st(
                Path(td) / "sec.safetensors",
                {
                    "__metadata__": {"k": "v"},
                    "t.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
                },
                b"\x00" * 4,
            )
            # Copy-on-read immutability
            h1, _, _ = self.qfh.read_safetensors_header_cached(str(p), strict=True)
            h1.pop("__metadata__")
            h1["t.weight"]["shape"].append(99)
            h2, _, _ = self.qfh.read_safetensors_header_cached(str(p), strict=True)
            self.assertIn("__metadata__", h2)
            self.assertEqual(h2["t.weight"]["shape"], [2])

            # strict=False may hit strict=True
            h_loose, _, _ = self.qfh.read_safetensors_header_cached(str(p), strict=False)
            self.assertIn("t.weight", h_loose)

            # Small max_bytes enforced on hit
            with self.assertRaisesRegex(ValueError, "exceeds"):
                self.qfh.read_safetensors_header_cached(str(p), max_bytes=4, strict=True)

            # strict=True must NEVER hit strict=False (duplicate key file)
            dup_raw = b'{"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
            p_dup = Path(td) / "dup.safetensors"
            p_dup.write_bytes(struct.pack("<Q", len(dup_raw)) + dup_raw + b"\x00\x00")
            self.qfh.read_safetensors_header_cached(str(p_dup), strict=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                self.qfh.read_safetensors_header_cached(str(p_dup), strict=True)

            # strict_json_loads skips tree scan when no \u0000 and catches \u0000 when present
            with mock.patch.object(self.qfh, "_reject_nul_in_json_strings") as spy_nul:
                self.qfh.strict_json_loads('{"a": 1}')
                self.assertEqual(spy_nul.call_count, 0)
            with self.assertRaisesRegex(ValueError, "NUL"):
                self.qfh.strict_json_loads('{"a": "x\\u0000y"}')

            # read_safetensors_header_entries BytesIO fallback (no fileno)
            blob = p.read_bytes()
            tensors, _md, _ds = self.qfh.read_safetensors_header_entries(io.BytesIO(blob), len(blob), path=str(p))
            self.assertIn("t.weight", tensors)

            # Truncated file_size < fst.st_size MUST bypass cache (re-read fh) and raise out-of-range
            self.qfh.read_safetensors_header_cached(str(p), strict=True)
            fh_reads = [0]
            real_read_fh = self.qfh._read_safetensors_header_from_fh

            def _spy_read_fh(*a, **kw):
                fh_reads[0] += 1
                return real_read_fh(*a, **kw)

            with (
                mock.patch.object(self.qfh, "_read_safetensors_header_from_fh", side_effect=_spy_read_fh),
                open(p, "rb") as fh,
            ):
                with self.assertRaisesRegex(ValueError, "out-of-range"):
                    self.qfh.read_safetensors_header_entries(fh, os.fstat(fh.fileno()).st_size - 2, path=str(p))
            self.assertEqual(fh_reads[0], 1)

            # 4B GGUF stub returns {} in qfmp.read_safetensors_header; >=8B GGUF raises RuntimeError
            p_gguf4 = Path(td) / "stub4.gguf"
            p_gguf4.write_bytes(b"GGUF")
            self.assertEqual(self.qfmp.read_safetensors_header(str(p_gguf4), "test"), {})
            p_gguf12 = Path(td) / "stub12.gguf"
            p_gguf12.write_bytes(b"GGUF" + b"\x00" * 8)
            with self.assertRaisesRegex(RuntimeError, "qf_native test:.*GGUF"):
                self.qfmp.read_safetensors_header(str(p_gguf12), "test")

            # Upscaler & VSR exact error contracts
            p_bad_json = Path(td) / "bad.safetensors"
            p_bad_json.write_bytes(struct.pack("<Q", 4) + b"{bad")
            with self.assertRaisesRegex(ValueError, "QuantFunc MiniMax-H3 Latent Upscale: corrupt safetensors JSON header"):
                qfup._read_safetensors_header(str(p_bad_json))
            p_missing = Path(td) / "nope.safetensors"
            with self.assertRaises(FileNotFoundError):
                qfvsr.read_safetensors_header_safe(str(p_missing))
            with self.assertRaises(ValueError):
                qfvsr.read_safetensors_header_safe(str(Path(td) / "wrong.bin"))

    def test_entries_nested_metadata_deepcopy_and_upscaler_cache_key(self):
        """DEFECT-C2/C3: entries metadata deepcopy isolation + upscaler cache key normcase/(st_dev, st_ino)/key[4]."""
        qfup = _load_plugin_module("qf_h3_latent_upscaler.py", "qf_h3_latent_upscaler", extra_mods=self.b.extra)
        with tempfile.TemporaryDirectory() as td:
            p = _write_st(
                Path(td) / "nested_meta.safetensors",
                {
                    "__metadata__": {"nested": {"items": [1, 2], "tag": "orig"}},
                    "t.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
                },
                b"\x00" * 4,
            )
            fsize = p.stat().st_size
            # Populate cache, hit cache and mutate nested __metadata__, then confirm next cache hit is clean.
            with open(p, "rb") as fh:
                self.qfh.read_safetensors_header_entries(fh, fsize, path=str(p))
            with open(p, "rb") as fh:
                _, md_hit1, _ = self.qfh.read_safetensors_header_entries(fh, fsize, path=str(p))
            md_hit1["nested"]["items"].append(999)
            md_hit1["nested"]["tag"] = "poisoned"
            with open(p, "rb") as fh:
                _, md_hit2, _ = self.qfh.read_safetensors_header_entries(fh, fsize, path=str(p))
            self.assertEqual(md_hit2["nested"], {"items": [1, 2], "tag": "orig"})

            # _upscaler_cache_key: symlink + normcase(realpath) dedup, chmod stability, dev/ino/size/mtime invalidation.
            fake_lib = types.SimpleNamespace()
            sym = Path(td) / "alias_link.safetensors"
            os.symlink(p, sym)
            k_base = qfup._upscaler_cache_key(fake_lib, str(p), 2, b"{}")
            self.assertEqual(len(k_base), 8)
            self.assertEqual(k_base[4], 2)
            self.assertEqual(qfup._upscaler_cache_key(fake_lib, str(sym), 2, b"{}"), k_base)

            # _qfh is None fallback produces identical key.
            with mock.patch.object(qfup, "_qfh", None):
                self.assertEqual(qfup._upscaler_cache_key(fake_lib, str(p), 2, b"{}"), k_base)

            # Case aliasing via normcase(realpath) shares one cache key (Windows semantics).
            real_normcase = os.path.normcase
            real_realpath = os.path.realpath
            upper_mode = [False]
            with (
                mock.patch.object(self.qfh.os.path, "normcase", side_effect=lambda s: real_normcase(s).lower()),
                mock.patch.object(
                    self.qfh.os.path,
                    "realpath",
                    side_effect=lambda s: real_realpath(s).upper() if upper_mode[0] else real_realpath(s),
                ),
            ):
                k_lo = qfup._upscaler_cache_key(fake_lib, str(p), 0, b"{}")
                upper_mode[0] = True
                k_hi = qfup._upscaler_cache_key(fake_lib, str(p), 0, b"{}")
                self.assertEqual(k_lo, k_hi)

            # chmod changes ctime only -> identical key.
            os.chmod(p, 0o644)
            os.chmod(p, 0o755)
            self.assertEqual(qfup._upscaler_cache_key(fake_lib, str(p), 2, b"{}"), k_base)

            # st_dev / st_ino / st_size / st_mtime_ns changes invalidate the key.
            st_real = os.stat(p)
            for field, bad_val in (
                ("st_dev", st_real.st_dev + 1),
                ("st_ino", st_real.st_ino + 1),
                ("st_size", st_real.st_size + 4),
                ("st_mtime_ns", st_real.st_mtime_ns + 5_000_000),
            ):
                with mock.patch.object(qfup.os, "stat", return_value=_make_fake_stat(st_real, **{field: bad_val})):
                    self.assertNotEqual(
                        qfup._upscaler_cache_key(fake_lib, str(p), 2, b"{}"),
                        k_base,
                        f"changing {field} must change _upscaler_cache_key",
                    )

            # Atomic replace (new inode, identical size & mtime_ns) produces distinct key.
            p_new = Path(td) / "replacement.safetensors"
            p_new.write_bytes(p.read_bytes())
            os.utime(p_new, ns=(st_real.st_atime_ns, st_real.st_mtime_ns))
            os.replace(p_new, p)
            self.assertNotEqual(qfup._upscaler_cache_key(fake_lib, str(p), 2, b"{}"), k_base)

            # Missing path (OSError) falls back to zeroed stat tuple without raising.
            k_miss = qfup._upscaler_cache_key(fake_lib, str(Path(td) / "missing.safetensors"), 1, b"{}")
            self.assertEqual(k_miss[2:5], ((0, 0), (0, 0), 1))

    def test_byte_budget_unload_hook_toctou_and_threads(self):
        """C-13: 64 MiB byte budget eviction, >8 MiB skip, st_ino==0, TOCTOU, qf_unload release_all hook, 8 threads."""
        qfh3 = _load_plugin_module("qf_h3_vae.py", "qf_h3_vae", extra_mods=self.b.extra)
        self.b.extra[f"{_FAKE_PKG_NAME}.qf_h3_vae"] = qfh3
        ltx = _load_plugin_module("qf_ltx_modelpatcher.py", "qf_ltx_modelpatcher", extra_mods=self.b.extra)
        self.b.extra[f"{_FAKE_PKG_NAME}.qf_ltx_modelpatcher"] = ltx
        qfu = _load_plugin_module("qf_unload.py", "qf_unload", extra_mods=self.b.extra)
        self.qfh.clear_safetensors_header_cache()
        qfh3.clear_h3_vae_header_cache()
        ltx.clear_ltx_prefix_cache()

        with tempfile.TemporaryDirectory() as td:
            # 10 x ~7 MiB headers (>64 MiB total) evict oldest so cur_bytes <= 64 MiB
            pad7m = "x" * (7 * 1024 * 1024)
            for i in range(10):
                p7 = _write_st(
                    Path(td) / f"big7_{i}.safetensors",
                    {"__metadata__": {"p": pad7m}, "w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}},
                    b"\x00\x00",
                )
                self.qfh.read_safetensors_header_cached(str(p7), strict=True)
                self.assertLessEqual(
                    self.qfh._ST_HEADER_CACHE_STATE.cur_bytes, self.qfh._ST_HEADER_CACHE_MAX_TOTAL_BYTES
                )
            self.assertLess(len(self.qfh._ST_HEADER_CACHE), 10)

            # 9 MiB single header parses OK but skips cache
            self.qfh.clear_safetensors_header_cache()
            p9 = _write_st(
                Path(td) / "big9.safetensors",
                {"__metadata__": {"p": "y" * (9 * 1024 * 1024)}, "w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}},
                b"\x00\x00",
            )
            hdr9, _, _ = self.qfh.read_safetensors_header_cached(str(p9), strict=True)
            self.assertIn("w", hdr9)
            self.assertEqual(len(self.qfh._ST_HEADER_CACHE), 0)

            # st_ino == 0 and dual fstat mismatch do not cache
            p_s = _write_st(Path(td) / "s.safetensors", {"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}, b"\x00\x00")
            base_st = os.stat(p_s)
            fake_zero = _make_fake_stat(base_st, st_ino=0)
            with mock.patch.object(self.qfh.os, "stat", return_value=fake_zero), mock.patch.object(self.qfh.os, "fstat", return_value=fake_zero):
                self.qfh.read_safetensors_header_cached(str(p_s), strict=True)
            self.assertEqual(len(self.qfh._ST_HEADER_CACHE), 0)
            fseq = [base_st, _make_fake_stat(base_st, st_mtime_ns=base_st.st_mtime_ns + 50)]
            with mock.patch.object(self.qfh.os, "stat", return_value=base_st), mock.patch.object(self.qfh.os, "fstat", side_effect=lambda _fd: fseq.pop(0)):
                self.qfh.read_safetensors_header_cached(str(p_s), strict=True)
            self.assertEqual(len(self.qfh._ST_HEADER_CACHE), 0)

            # Populate all 4 caches and verify qf_unload release_all clears all of them
            aged_ns = time.time_ns() - 5_000_000_000
            os.utime(p_s, ns=(aged_ns, aged_ns))
            self.qfh.read_safetensors_header_cached(str(p_s), strict=True)
            qfh3.read_safetensors_header(str(p_s))
            ltx._file_has_prefix(str(p_s), "w")
            with mock.patch.object(time, "time_ns", side_effect=lambda _r=time.time_ns: _r() + 10_000_000_000):
                self.b.qfe._sha256_of(str(p_s))
            self.assertGreater(len(self.qfh._ST_HEADER_CACHE), 0)
            self.assertGreater(len(qfh3._H3_VAE_HEADER_CACHE), 0)
            self.assertGreater(len(ltx._LTX_PREFIX_CACHE), 0)
            self.assertGreater(len(self.b.qfe._FILE_DIGEST_CACHE), 0)

            with (
                mock.patch.dict(sys.modules, {**self.b.extra, "torch": _make_torch_stub()}),
                mock.patch.object(self.b.qfe, "live_vae_handles", return_value=[], create=True),
                mock.patch.object(self.b.qfe, "live_xfm_handles", return_value=[], create=True),
            ):
                qfu.unload_quantfunc_vram(mode="release_all", target="all")

            self.assertEqual(len(self.qfh._ST_HEADER_CACHE), 0)
            self.assertEqual(self.qfh._ST_HEADER_CACHE_STATE.cur_bytes, 0)
            self.assertEqual(len(qfh3._H3_VAE_HEADER_CACHE), 0)
            self.assertEqual(qfh3._H3_VAE_HEADER_CACHE_STATE.cur_bytes, 0)
            self.assertEqual(len(ltx._LTX_PREFIX_CACHE), 0)
            self.assertEqual(len(self.b.qfe._FILE_DIGEST_CACHE), 0)

            # 8-thread concurrent read
            barrier = threading.Barrier(8)
            errs = []

            def _worker():
                try:
                    barrier.wait(timeout=5)
                    h, _, _ = self.qfh.read_safetensors_header_cached(str(p_s), strict=True)
                    assert "w" in h
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            threads = [threading.Thread(target=_worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)
            self.assertEqual(errs, [])


# ── C-15..C-16: P1-4 Bundle Sync, Config JSON & Auth FFI Dedup ────────────────


class TestP1AuthBundleSync(unittest.TestCase):
    def setUp(self):
        self.b = _load_core_bundle()
        self.qfe = self.b.qfe
        self.qfe.clear_bundle_sync_cache()
        self.qfe.clear_config_json_cache()
        self.qfe.clear_auth_sync_cache()

    def test_bundle_sync_hit_same_tick_unlink_reparse_and_errors(self):
        """C-15: hit avoids os.open; same-tick unlink + reset mtime rebuilds; reparse/zero-ino/offline/error uncached."""
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache"
            cdir.mkdir()
            marker = cdir / self.qfe._BUNDLE_SYNC_MARKER
            opens = [0]
            real_os_open = os.open
            real_cdir = os.path.realpath(str(cdir))

            def _spy_dir_open(path, flags, *args, **kwargs):
                try:
                    rp = os.path.realpath(os.fspath(path))
                    if rp == real_cdir or os.path.dirname(rp) == real_cdir:
                        opens[0] += 1
                except (TypeError, OSError):
                    pass
                return real_os_open(path, flags, *args, **kwargs)

            with (
                mock.patch.object(self.qfe.os, "open", _spy_dir_open),
                mock.patch.object(self.qfe.os, "supports_dir_fd", os.supports_dir_fd | {_spy_dir_open}),
            ):
                self.qfe._refresh_stale_cached_bundles_cached(str(cdir))
                self.assertEqual(opens[0], 1)
                self.assertTrue(marker.is_file())
                # 2nd call hits cache -> 0 os.open on cdir or entries
                self.qfe._refresh_stale_cached_bundles_cached(str(cdir))
                self.assertEqual(opens[0], 1)
                # Same-tick unlink + forced old dir mtime MUST still detect missing marker & rebuild
                old_dir_st = os.stat(cdir)
                os.unlink(marker)
                os.utime(cdir, ns=(old_dir_st.st_atime_ns, old_dir_st.st_mtime_ns))
                self.qfe._refresh_stale_cached_bundles_cached(str(cdir))
                self.assertEqual(opens[0], 2)
                self.assertTrue(marker.is_file())

            # Reparse point dir rejected and uncached
            self.qfe.clear_bundle_sync_cache()
            base_dir_st = os.lstat(cdir)
            with mock.patch.object(
                self.qfe.os, "lstat", return_value=_make_fake_stat(base_dir_st, st_file_attributes=0x0400)
            ):
                self.assertEqual(self.qfe._refresh_stale_cached_bundles_cached(str(cdir)), 0)
            self.assertEqual(len(self.qfe._BUNDLE_SYNCED_DIRS), 0)

            # st_ino == 0 uncached
            self.qfe.clear_bundle_sync_cache()
            real_lstat = os.lstat
            real_cdir_abs = os.path.abspath(str(cdir))

            def _zero_ino_lstat(path):
                st_r = real_lstat(path)
                if os.path.abspath(os.fspath(path)) == real_cdir_abs:
                    return _make_fake_stat(st_r, st_ino=0)
                return st_r

            with mock.patch.object(self.qfe.os, "lstat", side_effect=_zero_ino_lstat):
                self.qfe._refresh_stale_cached_bundles_cached(str(cdir))
            self.assertEqual(len(self.qfe._BUNDLE_SYNCED_DIRS), 0)

            # Offline env bypasses & never caches
            self.qfe.clear_bundle_sync_cache()
            with mock.patch.dict(os.environ, {"QF_ENGINE_OFFLINE_MANIFEST": "1"}):
                self.assertEqual(self.qfe._refresh_stale_cached_bundles_cached(str(cdir)), 0)
            self.assertEqual(len(self.qfe._BUNDLE_SYNCED_DIRS), 0)

            # had_unlink_error (marker not created) never caches
            cdir2 = Path(td) / "cache_err"
            cdir2.mkdir()
            with mock.patch.object(self.qfe, "_refresh_stale_cached_bundles", return_value=0):
                self.qfe._refresh_stale_cached_bundles_cached(str(cdir2))
            self.assertEqual(len(self.qfe._BUNDLE_SYNCED_DIRS), 0)

    def test_auth_dedup_none_aba_region_refine_and_weakref(self):
        """C-16: config cache, CDLL dedup, eff_key=None, non-CDLL mock, struct_size, QF_ERR_AUTH, weakref, ABA, region_refine."""
        import gc

        # 1) _CONFIG_JSON_CACHE: hit, deepcopy isolation, non-dict & st_ino==0 uncached
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "config.json"
            cfg_p.write_text(json.dumps({"api_key": "qf_secret_1"}), encoding="utf-8")
            opens = [0]
            with mock.patch.object(self.qfe.os, "open", side_effect=_count_opens_wrapper(str(cfg_p), opens)):
                d1 = self.qfe._read_json_dict_best_effort(str(cfg_p))
                d1["api_key"] = "mutated"
                d2 = self.qfe._read_json_dict_best_effort(str(cfg_p))
            self.assertEqual((d2["api_key"], opens[0]), ("qf_secret_1", 1))
            cfg_bad = Path(td) / "bad.json"
            cfg_bad.write_text("[1,2,3]", encoding="utf-8")
            self.assertEqual(self.qfe._read_json_dict_best_effort(str(cfg_bad)), {})
            self.assertEqual(len(self.qfe._CONFIG_JSON_CACHE), 1)
            base_st = os.stat(cfg_p)
            with mock.patch.object(self.qfe.os, "stat", return_value=_make_fake_stat(base_st, st_ino=0)):
                self.qfe._read_json_dict_best_effort(str(cfg_p))
            self.assertEqual(len(self.qfe._CONFIG_JSON_CACHE), 1)
            # Dual-fstat TOCTOU mismatch & > 1 MiB file skip cache
            cfg_toctou = Path(td) / "toctou.json"
            cfg_toctou.write_text(json.dumps({"api_key": "qf_toctou"}), encoding="utf-8")
            st_t = os.stat(cfg_toctou)
            tseq = [st_t, _make_fake_stat(st_t, st_mtime_ns=st_t.st_mtime_ns + 10)]
            with (
                mock.patch.object(self.qfe.os, "stat", return_value=st_t),
                mock.patch.object(self.qfe.os, "fstat", side_effect=lambda _fd: tseq.pop(0)),
            ):
                self.assertEqual(self.qfe._read_json_dict_best_effort(str(cfg_toctou)).get("api_key"), "qf_toctou")
            self.assertEqual(len(self.qfe._CONFIG_JSON_CACHE), 1)
            cfg_big = Path(td) / "big.json"
            cfg_big.write_text(json.dumps({"pad": "z" * (self.qfe._MAX_CONFIG_JSON_CACHE_BYTES + 16)}), encoding="utf-8")
            self.assertIn("pad", self.qfe._read_json_dict_best_effort(str(cfg_big)))
            self.assertEqual(len(self.qfe._CONFIG_JSON_CACHE), 1)

            # 2) Non-CDLL mock never skips
            mock_calls = [0]
            stub = types.SimpleNamespace(
                qf_auth_configure=lambda _p: (mock_calls.__setitem__(0, mock_calls[0] + 1), self.qfe.QF_OK)[1]
            )
            with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=(None, None, str(td))):
                self.assertTrue(self.qfe._sync_native_auth_config(stub, api_key_override=None))
                self.assertTrue(self.qfe._sync_native_auth_config(stub, api_key_override=None))
            self.assertEqual(mock_calls[0], 2)

            # 3) Real CDLL subclass: dedup, eff_key=None, zero plaintext, struct_size change, QF_ERR_AUTH eviction
            cdll_calls = [0]
            ret_code = [self.qfe.QF_OK]

            def _auth_fn(_ptr):
                cdll_calls[0] += 1
                return ret_code[0]

            cdll = _FakeCDLL(_auth_fn)
            secret_key = "qf_super_secret_plain_token_xyz"
            with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=(secret_key, "https://service.quantfunc.com", str(td))):
                self.qfe._sync_native_auth_config(cdll)
                self.qfe._sync_native_auth_config(cdll)
                self.assertEqual(cdll_calls[0], 1)
                self.assertEqual(len(self.qfe._AUTH_SYNC_INFLIGHT), 0)
                # Zero plaintext key stored in cache
                self.assertNotIn(secret_key, repr(self.qfe._AUTH_SYNC_CACHE))
                # Change key -> re-sync
                self.qfe._sync_native_auth_config(cdll, api_key_override="qf_other")
                self.assertEqual(cdll_calls[0], 2)
                # struct_size 48 <-> 40 invalidates cache
                orig_build = self.qfe._bind_and_build_auth_config

                def _build_40(*a, **k):
                    c, fn = orig_build(*a, **k)
                    c.struct_size = 40
                    return c, fn

                with mock.patch.object(self.qfe, "_bind_and_build_auth_config", side_effect=_build_40):
                    self.qfe._sync_native_auth_config(cdll, api_key_override="qf_other")
                self.assertEqual(cdll_calls[0], 3)
                # QF_ERR_AUTH does not cache
                ret_code[0] = self.qfe.QF_ERR_AUTH
                with self.assertRaises(self.qfe._AuthRuntimeError):
                    self.qfe._sync_native_auth_config(cdll, api_key_override="qf_bad")
                self.assertNotIn(id(cdll), self.qfe._AUTH_SYNC_CACHE)
                ret_code[0] = self.qfe.QF_OK
                self.qfe._sync_native_auth_config(cdll, api_key_override="qf_bad")
                self.assertEqual(cdll_calls[0], 5)

            # 4) weakref GC sweep clears dead entry
            def _make_ephemeral():
                tmp_lib = _FakeCDLL(lambda _p: self.qfe.QF_OK)
                with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("qf_gc", "https://service.quantfunc.com", str(td))):
                    self.qfe._sync_native_auth_config(tmp_lib)
                return id(tmp_lib)

            dead_id = _make_ephemeral()
            gc.collect()
            self.assertIn(dead_id, self.qfe._AUTH_SYNC_CACHE)
            self.assertIsNone(self.qfe._AUTH_SYNC_CACHE[dead_id][0]())
            with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("qf_gc", "https://service.quantfunc.com", str(td))):
                self.qfe._sync_native_auth_config(cdll)
            self.assertNotIn(dead_id, self.qfe._AUTH_SYNC_CACHE)
            # Identity mismatch (id reuse / stale ref pointing to another live object) must NEVER hit cache
            other_lib = _FakeCDLL(lambda _p: self.qfe.QF_OK)
            reused_fp = self.qfe._AUTH_SYNC_CACHE[id(cdll)][1]
            self.qfe._AUTH_SYNC_CACHE[id(cdll)] = (lambda: other_lib, reused_fp)
            reused_calls = [0]
            cdll.qf_auth_configure = lambda _p: (reused_calls.__setitem__(0, reused_calls[0] + 1), self.qfe.QF_OK)[1]
            with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("qf_gc", "https://service.quantfunc.com", str(td))):
                self.qfe._sync_native_auth_config(cdll)
            self.assertEqual(reused_calls[0], 1)

            # 5) ABA overlapping concurrent T1(A) & T2(B): BOTH finish orders evict cache so next A and B re-push!
            for finish_t1_first in (True, False):
                self.qfe.clear_auth_sync_cache()
                t1_in = threading.Event()
                t2_in = threading.Event()
                go_t1 = threading.Event()
                go_t2 = threading.Event()
                aba_calls = []
                seq_lock = threading.Lock()

                def _aba_auth(ptr):
                    key_s = ctypes.cast(ctypes.cast(ptr, ctypes.POINTER(self.b.capi.QFAuthConfig)).contents.api_key, ctypes.c_char_p).value.decode("utf-8")
                    with seq_lock:
                        aba_calls.append(key_s)
                        idx = len(aba_calls)
                    if idx == 1:
                        t1_in.set()
                        go_t1.wait(timeout=5)
                    elif idx == 2:
                        t2_in.set()
                        go_t2.wait(timeout=5)
                    return self.qfe.QF_OK

                aba_lib = _FakeCDLL(_aba_auth)
                with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(td))):
                    th1 = threading.Thread(target=lambda: self.qfe._sync_native_auth_config(aba_lib, api_key_override="qf_A"))
                    th2 = threading.Thread(target=lambda: self.qfe._sync_native_auth_config(aba_lib, api_key_override="qf_B"))
                    th1.start()
                    self.assertTrue(t1_in.wait(timeout=5))
                    th2.start()
                    self.assertTrue(t2_in.wait(timeout=5))
                    if finish_t1_first:
                        go_t1.set()
                        th1.join(timeout=5)
                        go_t2.set()
                        th2.join(timeout=5)
                    else:
                        go_t2.set()
                        th2.join(timeout=5)
                        go_t1.set()
                        th1.join(timeout=5)
                    self.assertNotIn(id(aba_lib), self.qfe._AUTH_SYNC_CACHE)
                    self.assertEqual(len(self.qfe._AUTH_SYNC_INFLIGHT), 0)
                    before = len(aba_calls)
                    self.qfe._sync_native_auth_config(aba_lib, api_key_override="qf_B")
                    self.assertEqual(len(aba_calls), before + 1)
                    self.qfe._sync_native_auth_config(aba_lib, api_key_override="qf_A")
                    self.assertEqual(len(aba_calls), before + 2)

            # 5a) Single-thread mid-flight clear_auth_sync_cache(lib) prevents commit on exit
            self.qfe.clear_auth_sync_cache()
            ev_s_in = threading.Event()
            ev_s_go = threading.Event()

            def _single_clear_auth(_ptr):
                ev_s_in.set()
                ev_s_go.wait(timeout=5)
                return self.qfe.QF_OK

            sc_lib = _FakeCDLL(_single_clear_auth)
            with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(td))):
                th_sc = threading.Thread(target=lambda: self.qfe._sync_native_auth_config(sc_lib, api_key_override="qf_SC"))
                th_sc.start()
                self.assertTrue(ev_s_in.wait(timeout=5))
                self.qfe.clear_auth_sync_cache(sc_lib)
                ev_s_go.set()
                th_sc.join(timeout=5)
                self.assertNotIn(id(sc_lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertEqual(len(self.qfe._AUTH_SYNC_INFLIGHT), 0)

            # 5b) Cross-clear_auth_sync_cache concurrent window:
            # T1(A) enters -> clear_auth_sync_cache(lib) -> T2(B) enters -> T1 exits ->
            # T3(C) enters/exits while T2 still in fn(B) -> cache MUST stay empty (no stale commit!)
            self.qfe.clear_auth_sync_cache()
            ev_t1_in = threading.Event()
            ev_t1_go = threading.Event()
            ev_t2_in = threading.Event()
            ev_t2_go = threading.Event()
            cc_calls = []
            cc_lock = threading.Lock()

            def _cc_auth(ptr):
                key_s = ctypes.cast(
                    ctypes.cast(ptr, ctypes.POINTER(self.b.capi.QFAuthConfig)).contents.api_key,
                    ctypes.c_char_p,
                ).value.decode("utf-8")
                with cc_lock:
                    cc_calls.append(key_s)
                if key_s == "qf_A":
                    ev_t1_in.set()
                    ev_t1_go.wait(timeout=5)
                elif key_s == "qf_B":
                    ev_t2_in.set()
                    ev_t2_go.wait(timeout=5)
                return self.qfe.QF_OK

            cc_lib = _FakeCDLL(_cc_auth)
            with mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(td))):
                th1 = threading.Thread(target=lambda: self.qfe._sync_native_auth_config(cc_lib, api_key_override="qf_A"))
                th2 = threading.Thread(target=lambda: self.qfe._sync_native_auth_config(cc_lib, api_key_override="qf_B"))
                th1.start()
                self.assertTrue(ev_t1_in.wait(timeout=5))
                self.qfe.clear_auth_sync_cache(cc_lib)
                th2.start()
                self.assertTrue(ev_t2_in.wait(timeout=5))
                ev_t1_go.set()
                th1.join(timeout=5)
                # T3 runs end-to-end while T2 is still inside fn(B)
                self.qfe._sync_native_auth_config(cc_lib, api_key_override="qf_C")
                self.assertNotIn(id(cc_lib), self.qfe._AUTH_SYNC_CACHE)
                ev_t2_go.set()
                th2.join(timeout=5)
                self.assertNotIn(id(cc_lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertEqual(len(self.qfe._AUTH_SYNC_INFLIGHT), 0)

            # 6) qf_region_refine direct call invalidates auth sync cache (A -> B -> A)
            rr = _load_plugin_module("qf_region_refine.py", "qf_region_refine", extra_mods=self.b.extra)
            rr_calls = [0]

            def _rr_auth(_ptr):
                rr_calls[0] += 1
                return self.qfe.QF_OK

            rr_lib = _FakeCDLL(_rr_auth)
            with (
                mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("qf_A", "https://service.quantfunc.com", str(td))),
                mock.patch.object(rr, "_sibling_import", side_effect=lambda name: self.qfe if name == "qf_engine" else (self.b.capi if name == "qf_capi" else None)),
            ):
                self.qfe._sync_native_auth_config(rr_lib, api_key_override="qf_A")
                self.assertEqual(rr_calls[0], 1)
                rr._enforce_multigpu_entitlement_direct(rr_lib, 2, device_id=0, api_key_override="qf_B")
                self.assertEqual(rr_calls[0], 2)
                self.qfe._sync_native_auth_config(rr_lib, api_key_override="qf_A")
                self.assertEqual(rr_calls[0], 3)

            # 6b) Concurrent qf_region_refine auth_fn overlap with _sync_native_auth_config -> no stale cache commit
            self.qfe.clear_auth_sync_cache()
            rr_in = threading.Event()
            rr_go = threading.Event()
            rr_ov_calls = []

            def _rr_ov_auth(ptr):
                key_s = ctypes.cast(
                    ctypes.cast(ptr, ctypes.POINTER(self.b.capi.QFAuthConfig)).contents.api_key,
                    ctypes.c_char_p,
                ).value.decode("utf-8")
                rr_ov_calls.append(key_s)
                if key_s == "qf_EXT":
                    rr_in.set()
                    rr_go.wait(timeout=5)
                return self.qfe.QF_OK

            rr_ov_lib = _FakeCDLL(_rr_ov_auth)
            with (
                mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(td))),
                mock.patch.object(rr, "_sibling_import", side_effect=lambda name: self.qfe if name == "qf_engine" else (self.b.capi if name == "qf_capi" else None)),
            ):
                th_rr = threading.Thread(
                    target=lambda: rr._enforce_multigpu_entitlement_direct(rr_ov_lib, 2, device_id=0, api_key_override="qf_EXT")
                )
                th_rr.start()
                self.assertTrue(rr_in.wait(timeout=5))
                self.qfe._sync_native_auth_config(rr_ov_lib, api_key_override="qf_SYNC")
                self.assertNotIn(id(rr_ov_lib), self.qfe._AUTH_SYNC_CACHE)
                rr_go.set()
                th_rr.join(timeout=5)
                self.assertNotIn(id(rr_ov_lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertEqual(len(self.qfe._AUTH_SYNC_INFLIGHT), 0)

    def test_auth_sync_external_bypass_direct_and_negative(self):
        """Direct auth_sync_external_bypass(lib): cache eviction, inflight taint, restore, negative & overlap."""
        with tempfile.TemporaryDirectory() as td:
            calls = [0]
            other_calls = [0]
            lib = _FakeCDLL(lambda _p: (calls.__setitem__(0, calls[0] + 1), self.qfe.QF_OK)[1])
            other_lib = _FakeCDLL(lambda _p: (other_calls.__setitem__(0, other_calls[0] + 1), self.qfe.QF_OK)[1])
            with mock.patch.object(
                self.qfe, "_read_auth_config_defaults", return_value=("qf_bypass_A", "https://service.quantfunc.com", str(td))
            ):
                # Warm both caches and verify hit
                self.qfe._sync_native_auth_config(lib, api_key_override="qf_bypass_A")
                self.qfe._sync_native_auth_config(lib, api_key_override="qf_bypass_A")
                self.qfe._sync_native_auth_config(other_lib, api_key_override="qf_bypass_A")
                self.assertEqual((calls[0], other_calls[0]), (1, 1))
                self.assertIn(id(lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertIn(id(other_lib), self.qfe._AUTH_SYNC_CACHE)

                # Positive: enter clears target cache only & sets inflight taint; exit clears inflight & forces re-sync
                epoch_before = self.qfe._AUTH_SYNC_STATE.epoch
                with self.qfe.auth_sync_external_bypass(lib):
                    self.assertNotIn(id(lib), self.qfe._AUTH_SYNC_CACHE)
                    self.assertIn(id(other_lib), self.qfe._AUTH_SYNC_CACHE)
                    self.assertIn(id(lib), self.qfe._AUTH_SYNC_INFLIGHT)
                    entry = self.qfe._AUTH_SYNC_INFLIGHT[id(lib)]
                    self.assertIs(entry[0](), lib)
                    self.assertGreater(entry[1], epoch_before)
                    self.assertEqual(len(entry[2]), 1)
                    self.assertTrue(entry[3])
                    epoch_inside = self.qfe._AUTH_SYNC_STATE.epoch
                self.assertNotIn(id(lib), self.qfe._AUTH_SYNC_INFLIGHT)
                self.assertNotIn(id(lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertGreater(self.qfe._AUTH_SYNC_STATE.epoch, epoch_inside)
                self.assertIn(id(other_lib), self.qfe._AUTH_SYNC_CACHE)
                self.qfe._sync_native_auth_config(lib, api_key_override="qf_bypass_A")
                self.assertEqual(calls[0], 2)
                self.qfe._sync_native_auth_config(lib, api_key_override="qf_bypass_A")
                self.assertEqual(calls[0], 2)

                # Exception inside context still clears inflight and keeps cache evicted
                epoch_pre_err = self.qfe._AUTH_SYNC_STATE.epoch
                with self.assertRaisesRegex(RuntimeError, "bypass_boom"):
                    with self.qfe.auth_sync_external_bypass(lib):
                        self.assertNotIn(id(lib), self.qfe._AUTH_SYNC_CACHE)
                        self.assertIn(id(lib), self.qfe._AUTH_SYNC_INFLIGHT)
                        raise RuntimeError("bypass_boom")
                self.assertNotIn(id(lib), self.qfe._AUTH_SYNC_INFLIGHT)
                self.assertNotIn(id(lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertGreater(self.qfe._AUTH_SYNC_STATE.epoch, epoch_pre_err)
                self.qfe._sync_native_auth_config(lib, api_key_override="qf_bypass_A")
                self.assertEqual(calls[0], 3)

                # Negative: None and non-CDLL handles are no-ops and do not disturb other_lib cache or inflight
                for non_cdll in (None, types.SimpleNamespace(qf_auth_configure=lambda _p: 0)):
                    with self.qfe.auth_sync_external_bypass(non_cdll):
                        self.assertEqual(len(self.qfe._AUTH_SYNC_INFLIGHT), 0)
                        self.assertIn(id(other_lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertIn(id(lib), self.qfe._AUTH_SYNC_CACHE)

                # Concurrent overlap: bypass taints an inflight _sync_native_auth_config so it cannot commit stale cache
                self.qfe.clear_auth_sync_cache(lib)
                sync_in = threading.Event()
                sync_go = threading.Event()
                ov_lib = _FakeCDLL(lambda _p: (sync_in.set(), sync_go.wait(timeout=5), self.qfe.QF_OK)[2])
                th = threading.Thread(target=lambda: self.qfe._sync_native_auth_config(ov_lib, api_key_override="qf_OV"))
                th.start()
                self.assertTrue(sync_in.wait(timeout=5))
                with self.qfe.auth_sync_external_bypass(ov_lib):
                    ov_entry = self.qfe._AUTH_SYNC_INFLIGHT[id(ov_lib)]
                    self.assertIs(ov_entry[0](), ov_lib)
                    self.assertTrue(ov_entry[3])
                    self.assertEqual(len(ov_entry[2]), 2)
                sync_go.set()
                th.join(timeout=5)
                self.assertNotIn(id(ov_lib), self.qfe._AUTH_SYNC_CACHE)
                self.assertNotIn(id(ov_lib), self.qfe._AUTH_SYNC_INFLIGHT)

    def test_windll_subclass_auth_sync_and_weakref(self):
        """WinDLL stub (ctypes.CDLL subclass) supports weakref caching, bypass, TypeError fallback, and propagates errors."""
        if hasattr(ctypes, "WinDLL"):
            self.assertTrue(issubclass(ctypes.WinDLL, ctypes.CDLL))
        with tempfile.TemporaryDirectory() as td:
            win_calls = [0]
            win_lib = _FakeWinDLL(lambda _p: (win_calls.__setitem__(0, win_calls[0] + 1), self.qfe.QF_OK)[1])
            self.assertIsInstance(win_lib, ctypes.CDLL)
            self.assertIs(weakref.ref(win_lib)(), win_lib)
            with mock.patch.object(
                self.qfe, "_read_auth_config_defaults", return_value=("qf_win", "https://service.quantfunc.com", str(td))
            ):
                self.qfe._sync_native_auth_config(win_lib, api_key_override="qf_win")
                self.qfe._sync_native_auth_config(win_lib, api_key_override="qf_win")
                self.assertEqual(win_calls[0], 1)
                self.assertIs(self.qfe._AUTH_SYNC_CACHE[id(win_lib)][0](), win_lib)

                with self.qfe.auth_sync_external_bypass(win_lib):
                    self.assertNotIn(id(win_lib), self.qfe._AUTH_SYNC_CACHE)
                    entry = self.qfe._AUTH_SYNC_INFLIGHT[id(win_lib)]
                    self.assertIs(entry[0](), win_lib)
                    self.assertTrue(entry[3])
                self.assertNotIn(id(win_lib), self.qfe._AUTH_SYNC_INFLIGHT)
                self.qfe._sync_native_auth_config(win_lib, api_key_override="qf_win")
                self.assertEqual(win_calls[0], 2)

                # TypeError from weakref.ref falls back safely: still evicts cache and never stores stale entry
                with mock.patch.object(self.qfe.weakref, "ref", side_effect=TypeError("cannot create weak reference")):
                    with self.qfe.auth_sync_external_bypass(win_lib):
                        self.assertNotIn(id(win_lib), self.qfe._AUTH_SYNC_CACHE)
                        self.assertNotIn(id(win_lib), self.qfe._AUTH_SYNC_INFLIGHT)
                    self.qfe._sync_native_auth_config(win_lib, api_key_override="qf_win")
                    self.assertEqual(win_calls[0], 3)
                    self.assertNotIn(id(win_lib), self.qfe._AUTH_SYNC_CACHE)

                # Non-TypeError from weakref.ref is never silently swallowed
                with mock.patch.object(self.qfe.weakref, "ref", side_effect=RuntimeError("weakref_boom")):
                    with self.assertRaisesRegex(RuntimeError, "weakref_boom"):
                        with self.qfe.auth_sync_external_bypass(win_lib):
                            pass
                    with self.assertRaisesRegex(RuntimeError, "weakref_boom"):
                        self.qfe._sync_native_auth_config(win_lib, api_key_override="qf_win")


# ── SeedVR2 pos_emb symlink deduplication ────────────────────────────────────


class TestSeedVR2PosEmbDedup(unittest.TestCase):
    def setUp(self):
        self.mod = _load_plugin_module(
            "qf_vsr_seedvr2.py",
            "qf_vsr_seedvr2",
            extra_mods={f"{_FAKE_PKG_NAME}.qf_vsr_common": types.ModuleType(f"{_FAKE_PKG_NAME}.qf_vsr_common")},
        )

    def test_pos_emb_symlink_dedup_and_oserror_fallback(self):
        """Symlink and real path pointing to the same pos_emb collapse to 1 candidate; OSError falls back to abspath."""
        with tempfile.TemporaryDirectory() as td:
            real_dir = Path(td) / "real_dit"
            real_dir.mkdir()
            dit_path = real_dir / "seedvr2_3b.safetensors"
            dit_path.write_bytes(b"dit")
            real_pos = real_dir / "pos_emb.safetensors"
            real_pos.write_bytes(b"pos")
            link_pos = Path(td) / "pos_emb_link.safetensors"
            os.symlink(real_pos, link_pos)

            with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": str(link_pos)}, clear=False):
                cands = self.mod._candidate_seedvr2_pos_emb_paths(str(dit_path))
                target_real = os.path.normcase(os.path.realpath(str(real_pos)))
                matching = [p for p in cands if os.path.normcase(os.path.realpath(p)) == target_real]
                self.assertEqual(matching, [str(link_pos)])

                # OSError fallback to abspath must not raise and still returns candidate list
                with mock.patch.object(self.mod.os.path, "realpath", side_effect=OSError("eloop")):
                    fb_cands = self.mod._candidate_seedvr2_pos_emb_paths(str(dit_path))
                self.assertIn(str(link_pos), fb_cands)
                self.assertIn(str(real_pos), fb_cands)


# ── C-18: P1-6 VRAM Headroom Gate ─────────────────────────────────────────────


class TestP1VramHeadroomGate(unittest.TestCase):
    def setUp(self):
        self.b = _load_core_bundle()
        self.qfmp = self.b.qfmp
        self.qfe = self.b.qfe

    def test_headroom_gate_session_partially_load_budget_and_multigpu(self):
        """C-18: exact continuous-proportional matrix across _open_native_session & QFModelPatcher.partially_load (zero 9G cliff)."""
        gib = 1 << 30
        mib = 1 << 20
        dev0 = self.qfmp.torch.device("cuda", 0)
        dev1 = self.qfmp.torch.device("cuda", 1)

        def _check(free_map, total_map, needed, *, evicted=False, budget=0, resident=0, alloc=0, reserved=None, devs=0):
            eff_res = alloc if reserved is None else reserved
            with (
                mock.patch.object(self.qfmp.torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    self.qfe,
                    "_cuda_mem_get_info",
                    side_effect=lambda _t, d: (free_map[d.index if hasattr(d, "index") and d.index is not None else d], total_map[d.index if hasattr(d, "index") and d.index is not None else d]),
                ),
                mock.patch.object(self.qfmp.torch.cuda, "memory_allocated", return_value=alloc),
                mock.patch.object(self.qfmp.torch.cuda, "memory_reserved", return_value=eff_res),
            ):
                return self.qfmp._has_ample_vram_headroom_to_skip_soft_empty(
                    devs, needed, evicted_since_last=evicted, vram_budget_bytes=budget, resident_bytes=resident
                )

        # Ample 24G -> skip
        self.assertTrue(_check({0: 10 * gib}, {0: 24 * gib}, 4 * gib))
        # Exact continuous boundary on 24G: extra = max(1G, 24G//12=2G) = 2G -> required = max(4G + 2G, 2G) = 6G
        self.assertTrue(_check({0: 6 * gib}, {0: 24 * gib}, 4 * gib))
        self.assertFalse(_check({0: 6 * gib - 1}, {0: 24 * gib}, 4 * gib))
        # Excess Torch cache (>= 256 MiB) forces soft_empty_cache even on ample 24G!
        self.assertFalse(_check({0: 10 * gib}, {0: 24 * gib}, 4 * gib, alloc=100 * mib, reserved=356 * mib))
        self.assertTrue(_check({0: 10 * gib}, {0: 24 * gib}, 4 * gib, alloc=100 * mib, reserved=355 * mib))
        # Zero 9G cliff: 8G/9G/9G+1 continuous when headroom ample & excess_cache < 256 MiB
        self.assertTrue(_check({0: 7 * gib}, {0: 8 * gib}, 1 * gib))
        self.assertTrue(_check({0: 5 * gib}, {0: 6 * gib}, 1 * gib))
        self.assertTrue(_check({0: 3 * gib}, {0: 9 * gib - 1}, 1 * gib))
        self.assertTrue(_check({0: 3 * gib}, {0: 9 * gib}, 1 * gib))
        self.assertTrue(_check({0: 3 * gib}, {0: 9 * gib + 1}, 1 * gib))
        # 24G with tight 8G budget and high resident -> eff_free < required -> trigger
        self.assertFalse(_check({0: 20 * gib}, {0: 24 * gib}, 2 * gib, budget=8 * gib, resident=6 * gib))
        # 16G budget with high resident -> eff_free < required -> trigger
        self.assertFalse(_check({0: 12 * gib}, {0: 24 * gib}, 2 * gib, budget=16 * gib, resident=14 * gib))
        # Missing / zero estimate / evicted / invalid budget / mem_get_info failure -> NEVER skip
        self.assertFalse(_check({0: 20 * gib}, {0: 24 * gib}, 0))
        self.assertFalse(_check({0: 20 * gib}, {0: 24 * gib}, 2 * gib, evicted=True))
        self.assertFalse(_check({0: 20 * gib}, {0: 24 * gib}, 2 * gib, budget="bad"))
        with (
            mock.patch.object(self.qfmp.torch.cuda, "is_available", return_value=True),
            mock.patch.object(self.qfe, "_cuda_mem_get_info", side_effect=RuntimeError("boom")),
        ):
            self.assertFalse(self.qfmp._has_ample_vram_headroom_to_skip_soft_empty(0, 2 * gib))

        # _open_native_session skips on ample 24G, triggers when 8G budget lacks headroom for 4G stage need
        order = []

        class _BeginLib:
            def qf_xfm_session_begin(self, _x, _p, _o):
                order.append("begin")
                return self.b_ok

            b_ok = self.qfe.QF_OK

        class _Eng:
            def __init__(self, budget=0):
                self.lib = _BeginLib()
                self.xfm = ctypes.c_void_p(0x1111)
                self.current_session = None
                self.device_id = 0
                self.vram_budget_bytes = budget
                self._real = types.SimpleNamespace(xfm=self.xfm)

            def end_session_if_open(self):
                return (False, True)

            def resident_vram_bytes(self):
                return 0

            def ensure(self):
                pass

            def cold_vram_need_bytes(self):
                return types.SimpleNamespace(bytes=2 * gib, working_set_floor_bytes=gib)

        class _SessModel(self.qfmp.QFSessionModelMixin):
            def __init__(self, eng):
                self.device = dev0
                self._qf = eng
                self._ctx_key_assigner = self.qfmp_mod._CtxKeyAssigner()
                self._num_steps = 4
                self._max_ctx_seq = 0
                self._step_i = 0
                self._sess_denoise = 0
                self._qf_evicted_since_last_session = False

            qfmp_mod = self.qfmp

            def _resolve_stage_cuda_device(self):
                return dev0

            def _stage_needed_free_bytes(self, *_a, **_kw):
                return 4 * gib

            def _parallel_devices(self):
                return [dev0]

        m_ok = _SessModel(_Eng(budget=0))
        soft_calls = [0]
        with (
            mock.patch.object(self.qfmp.torch.cuda, "is_available", return_value=True),
            mock.patch.object(self.qfe, "_cuda_mem_get_info", return_value=(12 * gib, 24 * gib)),
            mock.patch.object(self.qfmp.torch.cuda, "memory_allocated", return_value=0),
            mock.patch.object(self.qfmp.torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(self.qfe, "reclaim_comfy_vram_for_stage", lambda *_a, **_k: 0),
            mock.patch.object(self.qfmp, "_maybe_soft_empty_torch_cache", side_effect=lambda *_a: soft_calls.__setitem__(0, soft_calls[0] + 1)),
            mock.patch.object(self.qfmp, "_resolve_producer_stream_ptr", return_value=0),
        ):
            m_ok._open_native_session("H3", (1, 16, 8), 0, 512, 512, {}, skip_end_if_open=True)
            self.assertEqual(soft_calls[0], 0)
            # Tight 4.5G budget < required_free (4G + 1G = 5G) -> triggers soft_empty_cache
            m_ok._qf.vram_budget_bytes = int(4.5 * gib)
            m_ok._open_native_session("H3", (1, 16, 8), 0, 512, 512, {}, skip_end_if_open=True)
            self.assertEqual(soft_calls[0], 1)

        # QFModelPatcher.partially_load reads self.model._qf_evicted_since_last_session and self.model._parallel_devices()
        class _ColdEng(_Eng):
            def __init__(self):
                super().__init__(budget=0)
                self.xfm = None
                self._real = None

        mdl = types.SimpleNamespace(
            _qf=_ColdEng(),
            _qf_evicted_since_last_session=True,
            _parallel_devices=lambda: [dev0, dev1],
            model_loaded_weight_memory=0,
            _qf_pending_warm_bytes=0,
        )
        patcher = self.qfmp.QFModelPatcher.__new__(self.qfmp.QFModelPatcher)
        patcher.model = mdl
        patcher.load_device = dev0
        patcher.offload_device = self.qfmp.torch.device("cpu")
        patcher._engine = lambda: mdl._qf
        patcher._torch_model_size = lambda: 0
        patcher.model_size = lambda: 0

        pl_soft = [0]
        gpu1_free = [20 * gib]
        with (
            mock.patch.object(self.qfmp.torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                self.qfe,
                "_cuda_mem_get_info",
                side_effect=lambda _t, d: (20 * gib, 24 * gib) if d.index == 0 else (gpu1_free[0], 24 * gib),
            ),
            mock.patch.object(self.qfmp.torch.cuda, "memory_allocated", return_value=0),
            mock.patch.object(self.qfmp.torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(self.qfe, "cuda_total_vram_bytes", return_value=24 * gib),
            mock.patch.object(self.qfe, "stage_vram_safety_margin_bytes", return_value=gib),
            mock.patch.object(self.qfe, "compute_stage_vram_target_bytes", return_value=4 * gib),
            mock.patch.object(self.qfe, "reclaim_comfy_vram_for_stage", lambda *_a, **_k: 0),
            mock.patch.object(self.qfmp, "_maybe_soft_empty_torch_cache", side_effect=lambda *_a: pl_soft.__setitem__(0, pl_soft[0] + 1)),
        ):
            # Case 1: both GPUs ample, self.model._qf_evicted_since_last_session=True -> MUST trigger
            patcher.partially_load(dev0)
            self.assertEqual(pl_soft[0], 1)
            # Case 2: not evicted, GPU 1 ample -> MUST skip
            mdl._qf_evicted_since_last_session = False
            patcher.partially_load(dev0)
            self.assertEqual(pl_soft[0], 1)
            # Case 3: not evicted, BUT GPU 1 in self.model._parallel_devices() is tight -> MUST trigger
            gpu1_free[0] = 2 * gib
            patcher.partially_load(dev0)
            self.assertEqual(pl_soft[0], 2)


# ── M-C1..M-C6: Mutation Tests ────────────────────────────────────────────────


class TestMutations(unittest.TestCase):
    def _run_arm_expect_red(self, test_cls, method_name, bundle_patcher):
        case = test_cls(method_name)
        case.setUp()
        bundle_patcher(case)
        with self.assertRaises((AssertionError, ValueError, RuntimeError)):
            getattr(case, method_name)()

    def test_mut_p0_digest_key_and_toctou(self):
        """M-C1: dropping st_ino, st_mtime_ns, st_ctime_ns, st_ino!=0, or fst_pre==fst_post turns C-02/C-03 RED."""
        for label, fn in (
            ("drop_st_ino_key", lambda s: s.replace("return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)", "return (st.st_dev, 1, st.st_size, st.st_mtime_ns, st.st_ctime_ns)", 1)),
            ("drop_mtime_key", lambda s: s.replace("return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)", "return (st.st_dev, st.st_ino, st.st_size, 0, st.st_ctime_ns)", 1)),
            ("drop_ctime_key", lambda s: s.replace("return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)", "return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, 0)", 1)),
            ("drop_zero_ino_guard", lambda s: s.replace("and fst_pre.st_ino != 0", "and True", 1).replace("fst_pre.st_ino != 0\n", "True\n", 1)),
            ("drop_fst_post_check", lambda s: s.replace("and _stat4(fst_pre) == _stat4(fst_post)", "and True", 1)),
        ):
            with self.subTest(mutation=label):
                mut = _load_core_bundle(mutators={"qf_engine.py": fn})
                target = "test_invalidation_chmod_and_normcase" if "key" in label else "test_toctou_fifo_zero_ino_and_symlink_guards"
                case = TestP0BinaryDigestCache(target)
                case.b = mut
                case.qfe = mut.qfe
                case.qfe.clear_file_digest_cache()
                with self.assertRaises(AssertionError):
                    getattr(case, target)()

    def test_mut_p1_device_id_singleflight_and_rank(self):
        """M-C2: dropping singleflight wait or rank < 2 authority guard turns C-07 RED."""
        for label, fn in (
            ("drop_singleflight", lambda s: s.replace("while _DEVICE_ID_STATE.inflight > 0 and not _CACHED_MACHINE_GPU_UUID:", "while False:", 1)),
            ("drop_rank_guard", lambda s: s.replace("if cand and _DEVICE_ID_STATE.gen == my_gen and _DEVICE_ID_STATE.rank < 2:", "if cand:", 1)),
        ):
            with self.subTest(mutation=label):
                mut = _load_core_bundle(mutators={"qf_engine.py": fn})
                case = TestP1StartupAsyncProbe("test_singleflight_authority_rank_and_announce_once")
                case.b = mut
                case.qfe = mut.qfe
                case.qfe._LIB = None
                case.qfe._CACHED_MACHINE_GPU_UUID = None
                case.qfe._DEVICE_ID_ANNOUNCED = False
                case.qfe._DEVICE_ID_STATE.rank = 0
                case.qfe._DEVICE_ID_STATE.gen = 0
                case.qfe._DEVICE_ID_STATE.inflight = 0
                with self.assertRaises(AssertionError):
                    case.test_singleflight_authority_rank_and_announce_once()

    def test_mut_ltx_prescreen_only(self):
        """M-C3: removing _iter_safetensors_top_keys check (prescreen only) turns C-09 spoof assertion RED."""
        base = _load_core_bundle()
        mut_ltx = _load_plugin_module(
            "qf_ltx_modelpatcher.py",
            "qf_ltx_modelpatcher",
            extra_mods=base.extra,
            mutator=lambda s: s.replace(
                "    if active:\n        remaining = len(active)\n        for key_b in _iter_safetensors_top_keys(raw):",
                "    if active:\n        for idx, _t in active:\n            found[idx] = True\n    if False:\n        for key_b in _iter_safetensors_top_keys(raw):",
                1,
            ),
        )
        case = TestP1LtxSinglePass("test_single_pass_spoof_fifo_and_invalidation")
        case.b = base
        case.ltx = mut_ltx
        case.ltx.clear_ltx_prefix_cache()
        with self.assertRaises(AssertionError):
            case.test_single_pass_spoof_fifo_and_invalidation()

    def test_mut_header_immutability_strict_and_filesize(self):
        """M-C4: breaking clone, strict direction, or file_size==fst_pre.st_size turns C-12 RED."""
        for label, fn in (
            ("break_clone", lambda s: s.replace("def _clone_safetensors_header(hdr):", "def _clone_safetensors_header(hdr):\n    return hdr\n    # dead", 1)),
            ("allow_strict_hit_loose", lambda s: s.replace("keys = ((canon_path, *st_sig, True),) if strict else (", "keys = ((canon_path, *st_sig, False), (canon_path, *st_sig, True)) if strict else (", 1)),
            ("drop_filesize_guard", lambda s: s.replace("and int(file_size) == fst_pre.st_size", "and True", 1)),
        ):
            with self.subTest(mutation=label):
                mut = _load_core_bundle(mutators={"qf_file_hints.py": fn})
                case = TestP1HeaderCache("test_security_immutability_filesize_and_error_contracts")
                case.b = mut
                case.qfh = mut.qfh
                case.qfmp = mut.qfmp
                case.qfh.clear_safetensors_header_cache()
                with self.assertRaises(AssertionError):
                    case.test_security_immutability_filesize_and_error_contracts()

    def test_mut_auth_dedup_weakref_aba_and_region_refine(self):
        """M-C5: breaking weakref, sha256(key), ABA guard, QF_OK guard, or qf_region_refine clear turns C-16 RED."""
        for label, engine_fn in (
            ("drop_weakref_check", lambda s: s.replace("if cached is not None and cached[0]() is lib and cached[1] == fp:", "if cached is not None and cached[1] == fp:", 1)),
            ("plaintext_key", lambda s: s.replace("hashlib.sha256(eff_key.encode(\"utf-8\")).hexdigest()", "eff_key", 1)),
            ("drop_aba_guard", lambda s: s.replace("and not cur[3]", "and True", 1).replace("and cur[1] == my_epoch", "and True", 1).replace("and len(cur[2]) == 0", "and True", 1)),
            ("drop_clear_epoch_taint", lambda s: s.replace("entry[1] = _AUTH_SYNC_STATE.epoch\n                entry[3] = True", "pass", 2)),
            ("drop_qf_ok_guard", lambda s: s.replace("if st != _cs.QF_OK:\n                    _AUTH_SYNC_CACHE.pop(lid, None)", "if False:\n                    _AUTH_SYNC_CACHE.pop(lid, None)", 1)),
            ("drop_region_refine_clear", None),
        ):
            with self.subTest(mutation=label):
                if label == "drop_region_refine_clear":
                    base = _load_core_bundle()
                    orig_load = _load_plugin_module

                    def _mut_loader(fn_name, mn, **kw):
                        if fn_name == "qf_region_refine.py":
                            kw["mutator"] = lambda s: s.replace(
                                "with _bypass_cm(native):", "if True:"
                            ).replace("_clear_auth_cache_fn(native)", "None")
                        return orig_load(fn_name, mn, **kw)

                    with mock.patch.object(sys.modules[__name__], "_load_plugin_module", side_effect=_mut_loader):
                        case = TestP1AuthBundleSync("test_auth_dedup_none_aba_region_refine_and_weakref")
                        case.b = base
                        case.qfe = base.qfe
                        case.qfe.clear_bundle_sync_cache()
                        case.qfe.clear_config_json_cache()
                        case.qfe.clear_auth_sync_cache()
                        with self.assertRaises(AssertionError):
                            case.test_auth_dedup_none_aba_region_refine_and_weakref()
                else:
                    mut = _load_core_bundle(mutators={"qf_engine.py": engine_fn})
                    case = TestP1AuthBundleSync("test_auth_dedup_none_aba_region_refine_and_weakref")
                    case.b = mut
                    case.qfe = mut.qfe
                    case.qfe.clear_bundle_sync_cache()
                    case.qfe.clear_config_json_cache()
                    case.qfe.clear_auth_sync_cache()
                    with self.assertRaises((AssertionError, ReferenceError, TypeError)):
                        case.test_auth_dedup_none_aba_region_refine_and_weakref()

    def test_mut_vram_gate_budget_tight_and_model_ownership(self):
        """M-C6: dropping excess-cache guard, proportional headroom, needed<=0 fail-safe, or reading self._qf_evicted turns C-18 RED."""
        for label, fn in (
            ("drop_excess_cache_guard", lambda s: s.replace("if excess_cache >= _TORCH_CACHE_SOFT_EMPTY_MIN_BYTES:", "if False:", 1)),
            ("drop_proportional_headroom", lambda s: s.replace("eff_total // _SOFT_EMPTY_SKIP_HEADROOM_DIVISOR", "0", 1)),
            ("drop_needed_zero_failsafe", lambda s: s.replace("if needed <= 0:\n        return False", "if needed < 0:\n        return False", 1)),
            ("wrong_self_evicted_owner", lambda s: s.replace('getattr(_mdl, "_qf_evicted_since_last_session", False)', 'getattr(self, "_qf_evicted_since_last_session", False)', 1)),
        ):
            with self.subTest(mutation=label):
                mut = _load_core_bundle(mutators={"qf_modelpatcher.py": fn})
                case = TestP1VramHeadroomGate("test_headroom_gate_session_partially_load_budget_and_multigpu")
                case.b = mut
                case.qfmp = mut.qfmp
                case.qfe = mut.qfe
                with self.assertRaises(AssertionError):
                    case.test_headroom_gate_session_partially_load_budget_and_multigpu()

    def test_mut_windows_create_no_window(self):
        """Removing or zeroing CREATE_NO_WINDOW creationflags must turn C-06 RED."""
        anchor = 'popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW'
        for label, replacement in (
            ("remove_creationflags", "pass"),
            ("zero_creationflags", 'popen_kwargs["creationflags"] = 0'),
        ):
            with self.subTest(mutation=label):
                def _mutate(s, _rep=replacement):
                    if anchor not in s:
                        raise RuntimeError(f"missing anchor: {anchor}")
                    return s.replace(anchor, _rep, 1)

                mut = _load_core_bundle(mutators={"qf_engine.py": _mutate})
                case = TestP1StartupAsyncProbe("test_nonblocking_windows_flags_and_shutdown")
                case.b = mut
                case.qfe = mut.qfe
                case.qfe._LIB = None
                case.qfe._CACHED_MACHINE_GPU_UUID = None
                case.qfe._DEVICE_ID_ANNOUNCED = False
                case.qfe._DEVICE_ID_STATE.rank = 0
                case.qfe._DEVICE_ID_STATE.gen = 0
                case.qfe._DEVICE_ID_STATE.inflight = 0
                with self.assertRaises(AssertionError):
                    case.test_nonblocking_windows_flags_and_shutdown()

    def test_mut_auth_sync_external_bypass_and_seedvr2_realpath(self):
        """Breaking bypass cache eviction, taint flag, or SeedVR2 realpath dedup turns the new tests RED."""
        for label, anchor, replacement in (
            (
                "bypass_drop_entry_pop",
                "    with _AUTH_SYNC_LOCK:\n        _sweep_dead_auth_refs_locked()\n        _AUTH_SYNC_CACHE.pop(lid, None)\n        _AUTH_SYNC_STATE.seq += 1",
                "    with _AUTH_SYNC_LOCK:\n        _sweep_dead_auth_refs_locked()\n        _AUTH_SYNC_STATE.seq += 1",
            ),
            (
                "bypass_drop_new_taint",
                "_AUTH_SYNC_INFLIGHT[lid] = [lib_ref, _AUTH_SYNC_STATE.epoch, {ext_gen}, True]",
                "_AUTH_SYNC_INFLIGHT[lid] = [lib_ref, _AUTH_SYNC_STATE.epoch, {ext_gen}, False]",
            ),
            (
                "bypass_drop_overlap_taint",
                "                prev[2].add(ext_gen)\n                prev[3] = True",
                "                prev[2].add(ext_gen)\n                prev[3] = False",
            ),
        ):
            with self.subTest(mutation=label):
                def _mutate(s, _a=anchor, _r=replacement):
                    if _a not in s:
                        raise RuntimeError(f"missing anchor: {_a}")
                    return s.replace(_a, _r, 1)

                mut = _load_core_bundle(mutators={"qf_engine.py": _mutate})
                case = TestP1AuthBundleSync("test_auth_sync_external_bypass_direct_and_negative")
                case.b = mut
                case.qfe = mut.qfe
                case.qfe.clear_bundle_sync_cache()
                case.qfe.clear_config_json_cache()
                case.qfe.clear_auth_sync_cache()
                with self.assertRaises(AssertionError):
                    case.test_auth_sync_external_bypass_direct_and_negative()

        with self.subTest(mutation="seedvr2_use_abspath"):
            s_anchor = "key = os.path.normcase(os.path.realpath(p))"

            def _mut_seedvr2(s):
                if s_anchor not in s:
                    raise RuntimeError(f"missing anchor: {s_anchor}")
                return s.replace(s_anchor, "key = os.path.normcase(os.path.abspath(p))", 1)

            mut_mod = _load_plugin_module(
                "qf_vsr_seedvr2.py",
                "qf_vsr_seedvr2",
                extra_mods={f"{_FAKE_PKG_NAME}.qf_vsr_common": types.ModuleType(f"{_FAKE_PKG_NAME}.qf_vsr_common")},
                mutator=_mut_seedvr2,
            )
            case = TestSeedVR2PosEmbDedup("test_pos_emb_symlink_dedup_and_oserror_fallback")
            case.mod = mut_mod
            with self.assertRaises(AssertionError):
                case.test_pos_emb_symlink_dedup_and_oserror_fallback()

    def test_mut_entries_metadata_deepcopy_and_upscaler_cache_key(self):
        """Breaking metadata deepcopy or upscaler key normcase/st_dev/st_ino turns DEFECT-C2/C3 tests RED."""
        with self.subTest(mutation="metadata_shallow_dict"):
            mut_bundle = _load_core_bundle(
                mutators={"qf_file_hints.py": lambda s: s.replace("metadata = copy.deepcopy(v)", "metadata = dict(v)", 1)}
            )
            case = TestP1HeaderCache("test_entries_nested_metadata_deepcopy_and_upscaler_cache_key")
            case.b = mut_bundle
            case.qfh = mut_bundle.qfh
            case.qfmp = mut_bundle.qfmp
            case.qfh.clear_safetensors_header_cache()
            with self.assertRaises(AssertionError):
                case.test_entries_nested_metadata_deepcopy_and_upscaler_cache_key()

        pool_path = PLUGIN / "qf_internal" / "vsr" / "_upscaler_pool.py"
        pool_src_base = pool_path.read_text(encoding="utf-8")
        for label, anchor, replacement in (
            (
                "drop_normcase",
                "canon_path = _qfh._canon_cache_path(raw_path)  # noqa: SLF001",
                "canon_path = os.path.realpath(raw_path)",
            ),
            (
                "drop_st_dev",
                "return (upscaler_lib_identity(lib), canon_path, sig[:2], sig[2:])",
                "return (upscaler_lib_identity(lib), canon_path, (0, sig[1]), sig[2:])",
            ),
            (
                "drop_st_ino",
                "return (upscaler_lib_identity(lib), canon_path, sig[:2], sig[2:])",
                "return (upscaler_lib_identity(lib), canon_path, (sig[0], 0), sig[2:])",
            ),
        ):
            with self.subTest(mutation=label):
                base_bundle = _load_core_bundle()
                base_bundle.qfh.clear_safetensors_header_cache()
                if anchor not in pool_src_base:
                    raise RuntimeError(f"missing anchor in _upscaler_pool.py: {anchor}")
                mut_pool_src = pool_src_base.replace(anchor, replacement, 1)
                mut_up = _load_plugin_module(
                    "qf_h3_latent_upscaler.py",
                    "qf_h3_latent_upscaler",
                    extra_mods=base_bundle.extra,
                )
                pool_mod = mut_up._up_pool
                mut_pool_ns = dict(pool_mod.__dict__)
                with mock.patch.dict(sys.modules, base_bundle.extra), mock.patch("atexit.register", lambda *_a, **_kw: None):
                    exec(compile(mut_pool_src, str(pool_path), "exec"), mut_pool_ns)
                mut_pool_ns["_qfh"] = base_bundle.qfh
                mut_pool_ns["_qfe"] = base_bundle.qfe
                mut_pool_stub = types.SimpleNamespace(**mut_pool_ns)
                case = TestP1HeaderCache("test_entries_nested_metadata_deepcopy_and_upscaler_cache_key")
                case.b = base_bundle
                case.qfh = base_bundle.qfh
                case.qfmp = base_bundle.qfmp
                with (
                    mock.patch.object(mut_up, "_up_pool", mut_pool_stub),
                    mock.patch.object(sys.modules[__name__], "_load_plugin_module", return_value=mut_up),
                ):
                    with self.assertRaises(AssertionError):
                        case.test_entries_nested_metadata_deepcopy_and_upscaler_cache_key()


if __name__ == "__main__":
    unittest.main(verbosity=2)
