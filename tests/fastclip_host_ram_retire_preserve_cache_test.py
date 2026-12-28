#!/usr/bin/env python3
"""Unit tests for universal Host-RAM-pressure FastCLIP idle retire with CPU cache preservation."""
from __future__ import annotations

import ast
import atexit
import builtins
import contextlib
import ctypes
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_PLUGIN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _source_map as _sm  # noqa: E402

_COMFY_STUBS_CTX = _sm.install_comfy_stubs()
_COMFY_STUBS_CTX.__enter__()
atexit.register(lambda: _COMFY_STUBS_CTX.__exit__(None, None, None))

import qf_capi  # noqa: E402
from qf_internal.capi import structs as _cs  # noqa: E402
from qf_internal.clip import comfy_adapter as _ca  # noqa: E402
from qf_internal.clip import holder as _hl  # noqa: E402
from qf_internal.clip import node as _cn  # noqa: E402
from qf_internal.clip import probe_config as _pc  # noqa: E402
from qf_internal.runtime_policy import cache_registry as _creg  # noqa: E402
from qf_internal.runtime_policy import handle as _hd  # noqa: E402

_GIB = 1024**3


def _make_clip_info(hidden: int = 16, num_layers: int = 4, est_bytes: int = 64 * 1024 * 1024) -> qf_capi.QFClipInfo:
    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
    info.hidden_size = hidden
    info.num_layers = num_layers
    info.act_dtype = qf_capi.QF_DTYPE_FP32
    info.supports_current_sm = 1
    info.estimated_weight_bytes = est_bytes
    return info


class _FakeClipLib:
    def __init__(self, *, hidden: int = 16, est_bytes: int = 64 * 1024 * 1024) -> None:
        self.hidden = hidden
        self.est_bytes = est_bytes
        self.next_handle = 100
        self.create_calls = 0
        self.destroy_calls = 0
        self.unload_vram_calls = 0
        self.encode_calls = 0
        self.destroyed_handles: list[int] = []
        self.resident_bytes = 256 * 1024 * 1024
        self._lock = threading.Lock()
        self._qf_requires_device_ptrs = False

    def qf_last_error(self) -> bytes:
        return b""

    def qf_clip_create(self, _path, _cfg_p, out_h_p) -> int:
        with self._lock:
            self.create_calls += 1
            self.next_handle += 1
            out_h_p._obj.value = self.next_handle
            self.resident_bytes = 256 * 1024 * 1024
        return qf_capi.QF_OK

    def qf_clip_destroy(self, handle) -> None:
        val = int(handle.value) if isinstance(handle, ctypes.c_void_p) else int(handle)
        with self._lock:
            self.destroy_calls += 1
            self.destroyed_handles.append(val)
            self.resident_bytes = 0

    def qf_clip_resident_vram_bytes(self, _handle, out_p) -> int:
        out_p._obj.value = self.resident_bytes
        return qf_capi.QF_OK

    def qf_clip_unload_vram(self, _handle, out_p) -> int:
        with self._lock:
            self.unload_vram_calls += 1
            freed = self.resident_bytes
            self.resident_bytes = 0
        out_p._obj.value = freed
        return qf_capi.QF_OK

    def qf_clip_set_runtime_options(self, *_a) -> int:
        return qf_capi.QF_OK

    def qf_clip_encode(self, _handle, ep_p) -> int:
        with self._lock:
            self.encode_calls += 1
            call_n = self.encode_calls
        ep = ep_p._obj
        if ep.out_hidden_dev and ep.out_hidden_bytes > 0:
            n_floats = ep.out_hidden_bytes // 4
            buf = (ctypes.c_float * n_floats).from_address(ep.out_hidden_dev)
            for i in range(n_floats):
                buf[i] = float(call_n * 10 + (i % 7))
        if ep.out_pooled_dev and ep.out_pooled_bytes > 0:
            n_p = ep.out_pooled_bytes // 4
            pbuf = (ctypes.c_float * n_p).from_address(ep.out_pooled_dev)
            for i in range(n_p):
                pbuf[i] = float(call_n * 100 + (i % 5))
        return qf_capi.QF_OK


@contextlib.contextmanager
def _patch_comfy(**submods):
    comfy_pkg = sys.modules["comfy"]
    sys_patch = {f"comfy.{k}": v for k, v in submods.items()}
    saved_attrs = {k: getattr(comfy_pkg, k, None) for k in submods}
    with mock.patch.dict(sys.modules, sys_patch):
        for k, v in submods.items():
            setattr(comfy_pkg, k, v)
        try:
            yield
        finally:
            for k, old in saved_attrs.items():
                if old is None:
                    try:
                        delattr(comfy_pkg, k)
                    except AttributeError:
                        pass
                else:
                    setattr(comfy_pkg, k, old)


def _make_comfy_mp_stub():
    class _BaseModelPatcher:
        def __init__(self, model, load_device=None, offload_device=None, size=0, weight_inplace_update=False, **kw):
            del weight_inplace_update, kw
            self.model = model
            self.load_device = load_device or torch.device("cpu")
            self.offload_device = offload_device or torch.device("cpu")
            self.size = size
            self.patches_uuid = "uuid-0"
            self.object_patches = {}
            self.object_patches_backup = {}
            self.forced_hooks = None
            self.hook_mode = None
            self.model_options = {}
            self.backup = {}
            self.backup_buffers = {}
            self.pinned = set()

        def model_size(self):
            return self.size

        def eject_model(self):
            pass

        def inject_model(self):
            pass

        def model_patches_to(self, _dev):
            pass

        def unpatch_hooks(self):
            pass

        def apply_hooks(self, *_a, **_kw):
            pass

        def get_all_callbacks(self, _k):
            return []

        def clone(self):
            return _BaseModelPatcher(self.model, self.load_device, self.offload_device, self.size)

    return types.SimpleNamespace(
        ModelPatcher=_BaseModelPatcher,
        CallbacksMP=types.SimpleNamespace(ON_DETACH="on_detach", ON_LOAD="on_load"),
    )


def _make_clip_graph(
    lib: _FakeClipLib,
    *,
    real_path: str | None,
    stat4: tuple[int, int, int, int] | None,
    cfg_snapshot: dict | None,
    unload_after_encode: bool = False,
    est_bytes: int = 64 * 1024 * 1024,
):
    info = _make_clip_info(hidden=lib.hidden, est_bytes=est_bytes)
    holder = _hl._FastClipHandleHolder(
        lib=lib,
        clip_handle=100,
        info=info,
        device_id=0,
        unload_after_encode=unload_after_encode,
        real_path=real_path,
        cfg_snapshot=cfg_snapshot,
        ckpt_stat4=stat4,
    )
    cond_stage = torch.nn.Module()
    cond_stage.device = torch.device("cpu")
    cond_stage.model_loaded_weight_memory = 0
    clip = SimpleNamespace(
        cond_stage_model=cond_stage,
        patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        _qf_fast_clip_holder=holder,
    )
    mp_stub = _make_comfy_mp_stub()
    pe_stub = types.SimpleNamespace(CallbacksMP=types.SimpleNamespace(ON_DETACH="on_detach", ON_LOAD="on_load"))
    utils_stub = types.SimpleNamespace(set_attr=lambda obj, k, v: setattr(obj, k, v))
    mm_stub = types.SimpleNamespace(free_memory=lambda *_a, **_kw: 0)
    with _patch_comfy(model_patcher=mp_stub, patcher_extension=pe_stub, utils=utils_stub, model_management=mm_stub):
        _ca._attach_fast_clip_adapters(clip, holder, {}, torch, real_path=real_path, hdr_info=None)
    return clip, holder


def _populate_all_three_caches(holder: _hl._FastClipHandleHolder):
    ids_a = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    out_a, _, _ = holder.encode(input_ids_host=ids_a, torch_mod=torch)

    dummy_vis = SimpleNamespace(dtype=torch.float32)
    vis_in = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    vis_key, _ = holder.compute_vision_cache_key(dummy_vis, "visual", (vis_in,), {}, torch)
    vis_val = torch.full((1, 2, 4), 7.5, dtype=torch.float32)
    holder.store_vision_cache(vis_key, vis_val, torch)

    sub_digest = holder.compute_sub_forward_cache_key(("sub_prompt_a", ids_a), torch)
    sub_val = (torch.full((1, 3, 16), 3.25, dtype=torch.float32), True, [1, 2, 3])
    holder.store_sub_forward_cache(sub_digest, sub_val, torch)
    return ids_a, out_a, vis_key, vis_val, sub_digest, sub_val


def _assert_all_three_caches_hit(
    tc: unittest.TestCase,
    holder: _hl._FastClipHandleHolder,
    lib: _FakeClipLib,
    ids_a,
    out_a,
    vis_key,
    vis_val,
    sub_digest,
    sub_val,
):
    prev_creates = lib.create_calls
    prev_encodes = lib.encode_calls
    out_hit, _, _ = holder.encode(input_ids_host=ids_a, torch_mod=torch)
    tc.assertTrue(torch.equal(out_hit, out_a))
    vhit, vout = holder.lookup_vision_cache(vis_key, torch.device("cpu"), torch)
    tc.assertTrue(vhit)
    tc.assertTrue(torch.equal(vout, vis_val))
    shit, sout = holder.lookup_sub_forward_cache(sub_digest, torch)
    tc.assertTrue(shit)
    tc.assertTrue(torch.equal(sout[0], sub_val[0]))
    tc.assertEqual(sout[1], sub_val[1])
    tc.assertEqual(sout[2], sub_val[2])
    tc.assertEqual(lib.create_calls, prev_creates, "cache hits must NOT reopen native handle")
    tc.assertEqual(lib.encode_calls, prev_encodes, "cache hits must NOT invoke qf_clip_encode")


class TestFastClipHostRamRetirePreserveCache(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_env = os.environ.pop("QF_FASTCLIP_IDLE_RETIRE", None)
        _cn._CLIP_CACHE.clear()

    def tearDown(self) -> None:
        _cn._CLIP_CACHE.clear()
        if self._orig_env is None:
            os.environ.pop("QF_FASTCLIP_IDLE_RETIRE", None)
        else:
            os.environ["QF_FASTCLIP_IDLE_RETIRE"] = self._orig_env

    def _cfg_snap(self) -> dict:
        return {"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto", "arch_hint": 0}

    def test_no_raw_ctypes_import_in_clip_package(self) -> None:
        clip_dir = _PLUGIN_ROOT / "qf_internal" / "clip"
        for py_path in sorted(clip_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "ctypes", f"raw import ctypes in {py_path}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "ctypes", f"raw from ctypes import in {py_path}")

    def test_policy_matrix_and_env_overrides(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeClipLib()
            _c, h = _make_clip_graph(lib, real_path=tmp.name, stat4=stat4, cfg_snapshot=self._cfg_snap())
            try:
                cases = [
                    # (total_ram, avail_ram, file_bytes, expected, label)
                    (32 * _GIB, 11 * _GIB, 19 * _GIB, True, "32G_avail11_19G_clip"),
                    (64 * _GIB, 38 * _GIB, 19 * _GIB, True, "64G_est_ge_half_avail"),
                    (32 * _GIB, 20 * _GIB, 9 * _GIB, True, "32G_headroom_below_12G"),
                    (128 * _GIB, 95 * _GIB, 19 * _GIB, False, "128G_ample_19G_clip"),
                    (32 * _GIB, 22 * _GIB, int(2.5 * _GIB), False, "32G_small_2_5G_clip"),
                    (0, 0, 19 * _GIB, True, "unknown_ram_large_clip"),
                    (0, 0, 8 * _GIB, True, "unknown_ram_threshold_8G"),
                    (0, 0, int(2.5 * _GIB), False, "unknown_ram_small_clip"),
                    (32 * _GIB, 11 * _GIB, 0, False, "zero_weight_bytes"),
                ]
                for total_b, avail_b, file_b, expected, label in cases:
                    with (
                        self.subTest(label=label),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(total_b, avail_b)),
                        mock.patch("os.path.getsize", return_value=file_b),
                    ):
                        h.info.estimated_weight_bytes = file_b
                        self.assertEqual(h.should_retire_on_idle_unload(), expected)

                with (
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                    mock.patch("os.path.getsize", side_effect=OSError("missing file")),
                ):
                    h.info.estimated_weight_bytes = 19 * _GIB
                    self.assertFalse(h.should_retire_on_idle_unload(), "OSError on getsize must fail safe to False")

                for falsy in ("0", "off", "false", "no", " FALSE "):
                    with (
                        self.subTest(env=falsy),
                        mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": falsy}),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertFalse(h.should_retire_on_idle_unload())

                for truthy in ("1", "on", "true", "yes", " TRUE "):
                    with (
                        self.subTest(env=truthy),
                        mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": truthy}),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(128 * _GIB, 95 * _GIB)),
                        mock.patch("os.path.getsize", return_value=int(2.5 * _GIB)),
                    ):
                        self.assertTrue(h.should_retire_on_idle_unload())

                with (
                    mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "auto"}),
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                    mock.patch("os.path.getsize", return_value=19 * _GIB),
                ):
                    self.assertTrue(h.should_retire_on_idle_unload())
            finally:
                h.close()

            # Non-reopenable holder must NEVER retire on idle, even with QF_FASTCLIP_IDLE_RETIRE=1
            lib_nr = _FakeClipLib()
            _c_nr, h_nr = _make_clip_graph(lib_nr, real_path=tmp.name, stat4=stat4, cfg_snapshot=None)
            try:
                with (
                    mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "1"}),
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                    mock.patch("os.path.getsize", return_value=19 * _GIB),
                ):
                    self.assertFalse(h_nr.should_retire_on_idle_unload())
                # Direct retire_for_full_unload(preserve_caches=True) on non-reopenable must still clear caches
                h_nr.store_vision_cache(("k",), torch.ones(2), torch)
                self.assertGreater(h_nr.cache_ram_bytes(), 0)
                self.assertTrue(h_nr.retire_for_full_unload(preserve_caches=True))
                self.assertTrue(h_nr._closed)
                self.assertEqual(h_nr.cache_ram_bytes(), 0)
            finally:
                h_nr.close()

    def test_query_host_ram_linux_meminfo_fallback(self) -> None:
        real_import = builtins.__import__

        def _block_psutil(name, *args, **kwargs):
            if name == "psutil":
                raise ImportError("no psutil")
            return real_import(name, *args, **kwargs)

        fake_meminfo = "MemTotal:       33554432 kB\nMemFree:         1024000 kB\nMemAvailable:   11534336 kB\n"
        fake_zero_avail = "MemTotal:       33554432 kB\nMemAvailable:          0 kB\n"
        fake_missing_avail = "MemTotal:       33554432 kB\nMemFree:         1024000 kB\n"
        with (
            mock.patch.object(builtins, "__import__", side_effect=_block_psutil),
            mock.patch.object(_hl.sys, "platform", "linux"),
        ):
            with mock.patch("builtins.open", return_value=io.StringIO(fake_meminfo)):
                self.assertEqual(_hl._query_host_ram_bytes(), (32 * _GIB, 11 * _GIB))
            with mock.patch("builtins.open", return_value=io.StringIO(fake_zero_avail)):
                self.assertEqual(_hl._query_host_ram_bytes(), (32 * _GIB, 0))
            with mock.patch("builtins.open", return_value=io.StringIO(fake_missing_avail)):
                self.assertEqual(_hl._query_host_ram_bytes(), (0, 0))

    def test_positive_32g_partially_unload_detach_and_offload_preserve_caches_and_lazy_reopen(self) -> None:
        ids_b = torch.tensor([[9, 8, 7]], dtype=torch.int32)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            for site in ("partially_unload", "detach_soft", "detach_unpatch", "offload_clip_caches", "offload_zero_vram"):
                with self.subTest(site=site):
                    lib = _FakeClipLib()
                    clip, holder = _make_clip_graph(
                        lib, real_path=tmp.name, stat4=stat4, cfg_snapshot=self._cfg_snap(), est_bytes=19 * _GIB
                    )
                    aux_calls = [0]
                    orig_cb = holder._post_unload_cb
                    holder._post_unload_cb = lambda: (aux_calls.__setitem__(0, aux_calls[0] + 1), orig_cb())
                    ids_a, out_a, vis_key, vis_val, sub_digest, sub_val = _populate_all_three_caches(holder)
                    cache_before = holder.cache_ram_bytes()
                    self.assertGreater(cache_before, 0)
                    if site == "offload_zero_vram":
                        lib.resident_bytes = 0

                    try:
                        with (
                            mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                            mock.patch("os.path.getsize", return_value=19 * _GIB),
                        ):
                            if site == "partially_unload":
                                freed = clip.patcher.partially_unload(torch.device("cpu"), memory_to_free=1024)
                                self.assertEqual(freed, 256 * 1024 * 1024)
                            elif site == "detach_soft":
                                tok = _hd._enter_free_memory()
                                try:
                                    clip.patcher.detach(unpatch_all=False)
                                finally:
                                    _hd._exit_free_memory(tok)
                            elif site == "detach_unpatch":
                                clip.patcher.detach(unpatch_all=True)
                            else:
                                _cn._CLIP_CACHE[("k",)] = clip
                                ctx = _creg.UnloadContext(
                                    mode="offload_to_ram",
                                    device_id=None,
                                    active_ids=frozenset(),
                                    active_idents=frozenset(),
                                )
                                freed = _cn._offload_clip_caches(ctx)
                                expected_freed = 0 if site == "offload_zero_vram" else 256 * 1024 * 1024
                                self.assertEqual(freed, expected_freed)
                                self.assertEqual(aux_calls[0], 1)
                                # Repeated offload on already-retired handle must be a no-op
                                self.assertEqual(_cn._offload_clip_caches(ctx), 0)
                                self.assertEqual(aux_calls[0], 1)

                        self.assertIsNone(holder.clip_handle)
                        self.assertTrue(holder._retired_for_reopen)
                        self.assertFalse(holder._closed)
                        self.assertEqual(lib.unload_vram_calls, 0, "idle retire must do ZERO D2H unload_vram")
                        self.assertEqual(lib.destroy_calls, 1)
                        self.assertEqual(holder.cache_ram_bytes(), cache_before)
                        self.assertIn(holder, _pc.live_clip_holders())
                        self.assertEqual(clip.patcher.loaded_size(), 0)

                        # Run 2: all 3 caches hit with 0 reopen
                        _assert_all_three_caches_hit(
                            self, holder, lib, ids_a, out_a, vis_key, vis_val, sub_digest, sub_val
                        )
                        self.assertIsNone(holder.clip_handle)

                        # Run 3: cache miss lazily reopens handle
                        out_b, _, _ = holder.encode(input_ids_host=ids_b, torch_mod=torch)
                        self.assertIsNotNone(holder.clip_handle)
                        self.assertFalse(holder._retired_for_reopen)
                        self.assertEqual(lib.create_calls, 1)
                        self.assertEqual(lib.encode_calls, 2)
                        self.assertFalse(torch.equal(out_b, out_a))
                    finally:
                        _cn._CLIP_CACHE.clear()
                        holder.close()

    def test_positive_32g_unload_after_encode_preserves_new_and_old_cache_entries(self) -> None:
        ids_a = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        ids_b = torch.tensor([[4, 5, 6]], dtype=torch.int32)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeClipLib()
            _clip, holder = _make_clip_graph(
                lib,
                real_path=tmp.name,
                stat4=stat4,
                cfg_snapshot=self._cfg_snap(),
                unload_after_encode=True,
                est_bytes=19 * _GIB,
            )
            aux_calls = [0]
            holder._post_unload_cb = lambda: aux_calls.__setitem__(0, aux_calls[0] + 1)
            try:
                with (
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                    mock.patch("os.path.getsize", return_value=19 * _GIB),
                ):
                    out_a, _, _ = holder.encode(input_ids_host=ids_a, torch_mod=torch)
                    self.assertIsNone(holder.clip_handle)
                    self.assertTrue(holder._retired_for_reopen)
                    self.assertEqual(lib.unload_vram_calls, 0)
                    self.assertEqual(lib.destroy_calls, 1)
                    self.assertEqual(aux_calls[0], 1)
                    self.assertGreater(holder.cache_ram_bytes(), 0)

                    # Run 2: same prompt hits cache without reopening
                    out_a2, _, _ = holder.encode(input_ids_host=ids_a, torch_mod=torch)
                    self.assertTrue(torch.equal(out_a2, out_a))
                    self.assertIsNone(holder.clip_handle)
                    self.assertEqual(lib.create_calls, 0)
                    self.assertEqual(lib.encode_calls, 1)

                    # Run 3: new prompt lazily reopens, encodes, and retires again while keeping prompt A cached
                    out_b, _, _ = holder.encode(input_ids_host=ids_b, torch_mod=torch)
                    self.assertFalse(torch.equal(out_b, out_a))
                    self.assertIsNone(holder.clip_handle)
                    self.assertEqual(lib.create_calls, 1)
                    self.assertEqual(lib.destroy_calls, 2)
                    self.assertEqual(lib.unload_vram_calls, 0)
                    self.assertEqual(lib.encode_calls, 2)

                    out_a3, _, _ = holder.encode(input_ids_host=ids_a, torch_mod=torch)
                    self.assertTrue(torch.equal(out_a3, out_a))
                    self.assertEqual(lib.create_calls, 1)
                    self.assertEqual(lib.encode_calls, 2)
            finally:
                holder.close()

    def test_negative_ample_ram_and_small_clip_stay_hot(self) -> None:
        scenarios = [
            ("128G_large_clip", 128 * _GIB, 95 * _GIB, 19 * _GIB),
            ("32G_small_clip", 32 * _GIB, 22 * _GIB, int(2.5 * _GIB)),
        ]
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            for label, total_b, avail_b, file_b in scenarios:
                for site in ("partially_unload", "detach", "offload_clip_caches", "unload_after_encode"):
                    with self.subTest(scenario=label, site=site):
                        lib = _FakeClipLib()
                        clip, holder = _make_clip_graph(
                            lib,
                            real_path=tmp.name,
                            stat4=stat4,
                            cfg_snapshot=self._cfg_snap(),
                            unload_after_encode=(site == "unload_after_encode"),
                            est_bytes=file_b,
                        )
                        try:
                            with (
                                mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(total_b, avail_b)),
                                mock.patch("os.path.getsize", return_value=file_b),
                            ):
                                if site == "unload_after_encode":
                                    holder.encode(input_ids_host=torch.tensor([[1, 2]], dtype=torch.int32), torch_mod=torch)
                                elif site == "partially_unload":
                                    clip.patcher.partially_unload(torch.device("cpu"), memory_to_free=1024)
                                elif site == "detach":
                                    clip.patcher.detach(unpatch_all=True)
                                else:
                                    _cn._CLIP_CACHE[("k",)] = clip
                                    ctx = _creg.UnloadContext(
                                        mode="offload_to_ram",
                                        device_id=None,
                                        active_ids=frozenset(),
                                        active_idents=frozenset(),
                                    )
                                    _cn._offload_clip_caches(ctx)
                            self.assertIsNotNone(holder.clip_handle)
                            self.assertEqual(lib.destroy_calls, 0)
                            self.assertEqual(lib.unload_vram_calls, 1)
                        finally:
                            _cn._CLIP_CACHE.clear()
                            holder.close()

    def test_busy_holder_under_ram_pressure_does_not_unload_or_fire_cb(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeClipLib()
            clip, holder = _make_clip_graph(
                lib, real_path=tmp.name, stat4=stat4, cfg_snapshot=self._cfg_snap(), est_bytes=19 * _GIB
            )
            cb_hits = [0]
            holder._post_unload_cb = lambda: cb_hits.__setitem__(0, cb_hits[0] + 1)
            _populate_all_three_caches(holder)
            _cn._CLIP_CACHE[("busy",)] = clip
            locked = threading.Event()
            release = threading.Event()

            def _hold_lock():
                with holder._lock:
                    locked.set()
                    release.wait(timeout=3.0)

            th = threading.Thread(target=_hold_lock)
            th.start()
            self.assertTrue(locked.wait(timeout=2.0))
            try:
                ctx = _creg.UnloadContext(
                    mode="offload_to_ram", device_id=None, active_ids=frozenset(), active_idents=frozenset()
                )
                with (
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                    mock.patch("os.path.getsize", return_value=19 * _GIB),
                ):
                    self.assertEqual(_cn._offload_clip_caches(ctx), 0)
                self.assertEqual(lib.destroy_calls, 0)
                self.assertEqual(lib.unload_vram_calls, 0)
                self.assertEqual(cb_hits[0], 0)
                self.assertGreater(holder.cache_ram_bytes(), 0)
            finally:
                release.set()
                th.join(timeout=3.0)
                _cn._CLIP_CACHE.clear()
                holder.close()

    def test_contract_free_and_release_all_always_clear_caches_on_32g(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            for site in ("detach_unload_all", "offload_unload_all", "release_all", "release_all_after_idle_retire", "detach_unload_all_after_idle_retire"):
                with self.subTest(site=site):
                    lib = _FakeClipLib()
                    clip, holder = _make_clip_graph(
                        lib, real_path=tmp.name, stat4=stat4, cfg_snapshot=self._cfg_snap(), est_bytes=19 * _GIB
                    )
                    _populate_all_three_caches(holder)
                    self.assertGreater(holder.cache_ram_bytes(), 0)
                    try:
                        with (
                            mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                            mock.patch("os.path.getsize", return_value=19 * _GIB),
                        ):
                            if site.endswith("_after_idle_retire"):
                                self.assertTrue(holder.retire_for_full_unload(preserve_caches=True))
                                self.assertIsNone(holder.clip_handle)
                                self.assertGreater(holder.cache_ram_bytes(), 0)
                                self.assertIn(holder, _pc.live_clip_holders())

                            if site in ("detach_unload_all", "detach_unload_all_after_idle_retire"):
                                tok = _hd._enter_unload_all_models()
                                try:
                                    clip.patcher.detach(unpatch_all=True)
                                finally:
                                    _hd._exit_unload_all_models(tok)
                            elif site == "offload_unload_all":
                                _cn._CLIP_CACHE[("k",)] = clip
                                ctx = _creg.UnloadContext(
                                    mode="offload_to_ram",
                                    device_id=None,
                                    active_ids=frozenset(),
                                    active_idents=frozenset(),
                                )
                                tok = _hd._enter_unload_all_models()
                                try:
                                    _cn._offload_clip_caches(ctx)
                                finally:
                                    _hd._exit_unload_all_models(tok)
                            else:
                                # Do NOT put clip in _CLIP_CACHE for after_idle_retire to prove _LIVE_CLIP_HOLDERS sweep clears it
                                if site == "release_all":
                                    _cn._CLIP_CACHE[("k",)] = clip
                                ctx = _creg.UnloadContext(
                                    mode="release_all",
                                    device_id=None,
                                    active_ids=frozenset(),
                                    active_idents=frozenset(),
                                )
                                _cn._release_clip_caches(ctx)

                        self.assertIsNone(holder.clip_handle)
                        self.assertEqual(lib.unload_vram_calls, 0)
                        self.assertEqual(lib.destroy_calls, 1)
                        if site in ("detach_unload_all", "offload_unload_all", "detach_unload_all_after_idle_retire"):
                            self.assertGreater(
                                holder.cache_ram_bytes(),
                                0,
                                "POST /free (unload_all_models) must soft-keep <= 256 MiB CPU caches while retiring handle",
                            )
                        else:
                            self.assertEqual(holder.cache_ram_bytes(), 0, "explicit release_all must clear ALL caches")
                    finally:
                        _cn._CLIP_CACHE.clear()
                        holder.close()

    def test_mutation_preserve_caches_flag_controls_cache_retention(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib_keep = _FakeClipLib()
            _c1, h_keep = _make_clip_graph(lib_keep, real_path=tmp.name, stat4=stat4, cfg_snapshot=self._cfg_snap())
            lib_drop = _FakeClipLib()
            _c2, h_drop = _make_clip_graph(lib_drop, real_path=tmp.name, stat4=stat4, cfg_snapshot=self._cfg_snap())
            try:
                _populate_all_three_caches(h_keep)
                _populate_all_three_caches(h_drop)
                self.assertTrue(h_keep.retire_for_full_unload(preserve_caches=True))
                self.assertGreater(h_keep.cache_ram_bytes(), 0)
                self.assertTrue(h_drop.retire_for_full_unload(preserve_caches=False))
                self.assertEqual(h_drop.cache_ram_bytes(), 0)
                with self.assertRaises(AssertionError):
                    self.assertGreater(h_drop.cache_ram_bytes(), 0)
            finally:
                h_keep.close()
                h_drop.close()

    def test_legacy_retire_signature_without_preserve_caches_is_not_called_on_idle(self) -> None:
        calls = [0]
        legacy_h = SimpleNamespace(
            clip_handle=123,
            should_retire_on_idle_unload=lambda: True,
            retire_for_full_unload=lambda *, non_blocking=False: (calls.__setitem__(0, calls[0] + 1), True)[1],
        )
        self.assertFalse(_hl.should_retire_holder_on_idle_unload(legacy_h))
        self.assertEqual(calls[0], 0)


if __name__ == "__main__":
    unittest.main()
