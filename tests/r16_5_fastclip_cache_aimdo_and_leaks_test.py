#!/usr/bin/env python3
"""ComfyUI-QuantFunc v0.0.25-R16.5 unit, boundary, concurrency, and mutation test suite (U01-U28 + SD1 sub.forward cache).

Pure CPU / headless test suite covering:
  - TestC_P0_1 (U01-U04): FastCLIP 0 refcycles (gc disabled) + TLS prompt isolation + non-str clear, zero-D2H
    retire_for_full_unload + aux offload, concurrent lazy reopen, all destroy paths clearing CPU caches, busy
    holder race guards across _offload_clip_caches/_release_clip_caches/sweep_untracked_native_for_unload_all.
  - TestC_P0_2 (U05-U07): All qf_internal.* lookups without root qf_* facades, lazy non-eager behavior, stub priority.
  - TestC_P0_4 (U08-U10): Duck-typed mm.load_models_gpu self-eviction shield + re-entrant pins dedup + ContextVar reset.
  - TestC_P0_5 (U11-U15): Process _CLIP_CACHE (LRU=2, lib identity & id reuse, stat4/param/close/free/extra_ram_release
    invalidation, loaded/reused logs incl. H3VAE/FastVAE), holder _cond_cache (CPU + 128 MiB eviction + SD1ClipModel
    forward CPU-input cache under torch.inference_mode), holder _vision_cache (pos/kw device, dual sub, Gemma4 pop,
    minimax_video_block/mask/CUDA/128 MiB/16-entry/64 MiB), framing, single-source helpers, and behavioral mutations.
  - TestAimdoInterop (U16-U20): QF_HOST_RESERVED_VRAM_EXPLICIT matrix, zero-Torch DiT & native VAE patcher load/unload +
    planned_delta + uuid/object_patches patch_model + pins_required, reclaim_comfy_vram_for_stage aimdo integration.
  - TestC_P0_3_And_P1 (U21-U26, U28): LTX ref_audio recovery, POST /free zero-D2H & drain<empty_cache order &
    connected_only drain & offload_to_ram no double unload_vram, detector dict CUDA eviction, all 5 _reset_run_cond_state
    sites + h3/h3_image _kf_keep + _begin_ref_latents, RegionRefine finally & _RankPinnedEngineView.__del__
    is_finalizing guard & clone_for_rank reset, FastVAE zero-Torch _fallback_vae forward.
  - TestC_P2 (U27): embed shim & mm guard TLS cleanup, node.py BaseException, qwenimage21 weakref, uncached
    QFLazyVaeEngine retire rollback + post-retire ensure().
"""
from __future__ import annotations

import ast
from collections import OrderedDict
import ctypes
import gc
import inspect
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import types
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

import torch
import torch.nn as nn

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_PLUGIN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _source_map as _sm  # noqa: E402
_COMFY_STUBS_CTX = _sm.install_comfy_stubs()
_COMFY_STUBS_CTX.__enter__()
import atexit as _atexit
_atexit.register(lambda: _COMFY_STUBS_CTX.__exit__(None, None, None))
import qf_capi  # noqa: E402
from qf_internal import _facade as _qf_fac  # noqa: E402
from qf_internal.capi import bindings as _cb  # noqa: E402
from qf_internal.capi import structs as _cs  # noqa: E402
from qf_internal.clip import comfy_adapter as _ca  # noqa: E402
from qf_internal.clip import holder as _hl  # noqa: E402
from qf_internal.clip import node as _cn  # noqa: E402
from qf_internal.clip import probe_config as _pc  # noqa: E402
from qf_internal.enhance import crop_stitch as _crop  # noqa: E402
from qf_internal.enhance import detector as _det  # noqa: E402
from qf_internal.enhance import face_id as _fid  # noqa: E402
from qf_internal.enhance import region_refine_node as _rr  # noqa: E402
from qf_internal.enhance import vlm_conditioning as _vlm  # noqa: E402
from qf_internal.model_patchers import _facade_ns as _qfmp  # noqa: E402
from qf_internal.model_patchers import lazy_engine as _le  # noqa: E402
from qf_internal.model_patchers import session_mixin as _sxm  # noqa: E402
from qf_internal.model_patchers.families import h3 as _h3m  # noqa: E402
from qf_internal.model_patchers.families import h3_image as _h3im  # noqa: E402
from qf_internal.model_patchers.families import ltx25 as _ltx  # noqa: E402
from qf_internal.model_patchers.families import qwenimage21 as _q21  # noqa: E402
from qf_internal.nodes import cond_select_node as _csn  # noqa: E402
from qf_internal.nodes import unload_node as _uln  # noqa: E402
from qf_internal.nodes import utility_nodes as _util  # noqa: E402
from qf_internal.runtime_policy import cache_registry as _creg  # noqa: E402
from qf_internal.runtime_policy import handle as _hd  # noqa: E402
from qf_internal.vae import fast_vae_comfy as _fvc  # noqa: E402
from qf_internal.vae import h3_image_vae as _h3v  # noqa: E402
from qf_internal.vsr import capi_abi as _vabi  # noqa: E402


def _make_clip_info(hidden: int = 16, num_layers: int = 4) -> qf_capi.QFClipInfo:
    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
    info.hidden_size = hidden
    info.num_layers = num_layers
    info.act_dtype = qf_capi.QF_DTYPE_FP32
    info.supports_current_sm = 1
    info.estimated_weight_bytes = 64 * 1024 * 1024
    return info


class _FakeClipLib:
    """In-memory mock C-API library for FastCLIP lifecycle, caching, and concurrency tests."""

    def __init__(self, *, hidden: int = 16, fail_create_times: int = 0, downgrade_int8_once: bool = False) -> None:
        self.hidden = hidden
        self.next_handle = 100
        self.create_calls = 0
        self.probe_calls = 0
        self.destroy_calls = 0
        self.unload_vram_calls = 0
        self.encode_calls = 0
        self.destroyed_handles: list[int] = []
        self.fail_create_times = fail_create_times
        self.downgrade_int8_once = downgrade_int8_once
        self.create_barrier: threading.Barrier | None = None
        self.resident_bytes = 128 * 1024 * 1024
        self.last_attn_modes: list[int] = []
        self.last_err_text = ""
        self._lock = threading.Lock()
        self._qf_requires_device_ptrs = False
        self.skip_host_write = False

    def qf_last_error(self) -> bytes:
        return self.last_err_text.encode("utf-8")

    def qf_clip_probe(self, _path, _cfg_p, info_p) -> int:
        with self._lock:
            self.probe_calls += 1
        info = info_p._obj
        info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
        info.hidden_size = self.hidden
        info.num_layers = 4
        info.act_dtype = qf_capi.QF_DTYPE_FP32
        info.supports_current_sm = 1
        info.estimated_weight_bytes = 64 * 1024 * 1024
        return qf_capi.QF_OK

    def qf_clip_create(self, _path, _cfg_p, out_h_p) -> int:
        with self._lock:
            self.create_calls += 1
            attempt = self.create_calls
        if self.create_barrier is not None:
            try:
                self.create_barrier.wait(timeout=2.0)
            except threading.BrokenBarrierError:
                pass
        if attempt <= self.fail_create_times:
            self.last_err_text = "CUDA out of memory during create"
            return qf_capi.QF_ERR_OOM
        with self._lock:
            self.next_handle += 1
            out_h_p._obj.value = self.next_handle
        return qf_capi.QF_OK

    def qf_clip_destroy(self, handle) -> None:
        val = int(handle.value) if isinstance(handle, ctypes.c_void_p) else int(handle)
        with self._lock:
            self.destroy_calls += 1
            self.destroyed_handles.append(val)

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

    def qf_clip_set_runtime_options(self, _handle, _attn, _sparse, _graph, _budget) -> int:
        return qf_capi.QF_OK

    def qf_clip_encode(self, _handle, ep_p) -> int:
        with self._lock:
            self.encode_calls += 1
            call_n = self.encode_calls
        ep = ep_p._obj
        if self.downgrade_int8_once and call_n == 1:
            self.last_err_text = "TE_ATTN_D: int8 attention unsupported on arch"
            return qf_capi.QF_ERR_UNSUPPORTED
        out_ptr = ep.out_hidden_dev
        if not self.skip_host_write and out_ptr and ep.out_hidden_bytes > 0:
            n_floats = ep.out_hidden_bytes // 4
            buf = (ctypes.c_float * n_floats).from_address(out_ptr)
            for i in range(n_floats):
                buf[i] = float(call_n * 10 + (i % 8))
        if not self.skip_host_write and ep.out_pooled_dev and ep.out_pooled_bytes > 0:
            n_p = ep.out_pooled_bytes // 4
            pbuf = (ctypes.c_float * n_p).from_address(ep.out_pooled_dev)
            for i in range(n_p):
                pbuf[i] = float(call_n * 100 + (i % 4))
        return qf_capi.QF_OK


import contextlib  # noqa: E402


@contextlib.contextmanager
def _patch_comfy(**submods):
    """Patch both sys.modules['comfy.<name>'] and attribute on sys.modules['comfy']."""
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
            self.super_load_calls = 0
            self.super_pl_calls = 0
            self.super_pu_calls = 0
            self.callbacks = {}

        def model_size(self):
            return self.size

        def loaded_size(self):
            return int(getattr(self.model, "model_loaded_weight_memory", 0) or 0)

        def is_dynamic(self):
            return False

        def use_ejected(self):
            class _Ctx:
                def __enter__(self_c):
                    return None

                def __exit__(self_c, *a):
                    return False

            return _Ctx()

        def inject_model(self):
            return None

        def eject_model(self):
            return None

        def model_patches_to(self, _dev):
            return None

        def apply_hooks(self, _hooks, force_apply=False):
            return None

        def unpatch_hooks(self):
            return None

        def get_all_callbacks(self, _key):
            return []

        def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
            self.super_load_calls += 1

        def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
            self.super_pl_calls += 1
            return 0

        def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
            self.super_pu_calls += 1
            return 0

        def detach(self, unpatch_all=True):
            return getattr(self, "model", None)

        def clone(self, model_override=None):
            import copy
            c = copy.copy(self)
            if model_override is not None:
                c.model = model_override[0]
            return c

    mp = types.ModuleType("comfy.model_patcher")
    mp.ModelPatcher = _BaseModelPatcher
    mp.CallbacksMP = SimpleNamespace(ON_LOAD="on_load", ON_DETACH="on_detach", ON_CLEANUP="on_cleanup")
    cutils = types.ModuleType("comfy.utils")
    cutils.set_attr = lambda obj, k, v: setattr(obj, k, v)
    return mp, cutils


def _compile_mutated_fn(fn, old: str, new: str, *, extra_globals: dict | None = None):
    """Compile a single-target behavioral mutation of `fn` in an isolated namespace."""
    src = textwrap.dedent(inspect.getsource(fn))
    if old not in src:
        raise AssertionError(f"mutation target {old!r} not found in {getattr(fn, '__qualname__', fn)}")
    mutated = src.replace(old, new, 1)
    if mutated == src:
        raise AssertionError(f"mutation produced no change for {getattr(fn, '__qualname__', fn)}")
    raw_fn = inspect.unwrap(fn)
    ns = dict(raw_fn.__globals__)
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mutated, f"<mutated:{getattr(fn, '__name__', 'fn')}>", "exec"), ns)
    return ns[raw_fn.__name__]


def _make_fake_clip_graph(lib: _FakeClipLib, *, real_path: str | None = None, stat4=None, cfg_snapshot=None, sub_factory=None):
    hidden = lib.hidden
    info = _make_clip_info(hidden=hidden)
    holder = _hl._FastClipHandleHolder(
        lib=lib,
        clip_handle=100,
        info=info,
        device_id=0,
        unload_after_encode=False,
        attn_mode=qf_capi.QF_CLIP_ATTN_AUTO,
        sparse_mode=qf_capi.QF_CLIP_SPARSE_OFF,
        real_path=real_path,
        cfg_snapshot=cfg_snapshot,
        ckpt_stat4=stat4,
    )

    class _FakeVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)
            self.fwd_calls = 0

        def forward(self, x):
            self.fwd_calls += 1
            return x

    class _FakeTextConn(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, 4))

        def forward(self, x):
            return x

    class _FakeOrigTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_layers = 4
            self.dtype = torch.float32
            self.visual = _FakeVision()
            self.text_connector = _FakeTextConn()
            self.pre_calls = 0
            self.gemma4_pop = False

        def preprocess_embed(self, embed, device=None):
            self.pre_calls += 1
            if self.gemma4_pop and isinstance(embed, dict):
                data = embed.pop("data")
            else:
                data = embed["data"]
            toks = data.reshape(1, -1).mean(dim=1, keepdim=True).expand(2, hidden).clone()
            ds0 = torch.full((2, hidden), float(data.sum().item()), dtype=torch.float32)
            if device is not None:
                dev = torch.device(device) if isinstance(device, str) else device
                if getattr(dev, "type", None) == "cpu":
                    toks = toks.to(dev)
                    ds0 = ds0.to(dev)
            return toks, {"deepstack": [ds0], "tag": embed.get("type", "image")}

        def forward(self, x, **_kw):
            return x, None

    class _FakeSub(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = _FakeOrigTransformer()
            self.execution_device = torch.device("cpu")
            self.zero_out_masked = False
            self.layer = "last"
            self.layer_idx = None

    class _FakeCondStage(nn.Module):
        def __init__(self):
            super().__init__()
            self.qwen3 = sub_factory() if sub_factory is not None else _FakeSub()

    class _FakeClip:
        def __init__(self, cond_stage, base_p):
            self.cond_stage_model = cond_stage
            self.patcher = base_p

        def tokenize(self, text, *args, **kwargs):
            return {"text": text}

        def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
            return [[torch.zeros(1, 2, hidden), {"tok": tokens["text"]}]]

    mp, cutils = _make_comfy_mp_stub()
    cond_stage = _FakeCondStage()
    base_p = mp.ModelPatcher(cond_stage, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    clip = _FakeClip(cond_stage, base_p)
    hdr_info = {
        "data_start": 0,
        "metadata": {},
        "tensors": {
            "model.visual.proj.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
        },
    }
    with _patch_comfy(model_patcher=mp, utils=cutils):
        with mock.patch.object(_ca, "_read_small_aux_tensors", return_value=({}, {})):
            _ca._attach_fast_clip_adapters(
                clip,
                holder,
                aux_sd={},
                torch_mod=torch,
                real_path=real_path,
                hdr_info=hdr_info if real_path else None,
                aux_dtype=torch.float32,
            )
    return clip, holder


class TestC_P0_1(unittest.TestCase):
    def test_zero_refcycles_and_tls_prompt_isolation(self):
        lib = _FakeClipLib()
        clip, holder = _make_fake_clip_graph(lib)
        sub = clip.cond_stage_model.qwen3
        proxy = sub.transformer
        v_root = proxy._wrapped_box[0].visual
        patcher = clip.patcher

        # (a) Concurrent TLS prompt isolation on shared clip
        barrier = threading.Barrier(2)
        results: dict[str, str | None] = {}

        def _worker(name: str):
            toks = clip.tokenize(name)
            barrier.wait(timeout=2.0)
            out = clip.encode_from_tokens_scheduled(toks)
            results[name] = out[0][1].get("_qf_prompt_text")

        t1 = threading.Thread(target=_worker, args=("prompt-alpha",))
        t2 = threading.Thread(target=_worker, args=("prompt-beta",))
        t1.start()
        t2.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        self.assertEqual(results["prompt-alpha"], "prompt-alpha")
        self.assertEqual(results["prompt-beta"], "prompt-beta")

        # (a2) Non-str tokenize() clears stale TLS prompt text so it does not leak to next encode
        toks_str = clip.tokenize("stale-prompt")
        _ = clip.encode_from_tokens_scheduled(toks_str)
        toks_non_str = clip.tokenize({"tokens": [1, 2]})
        out_non_str = clip.encode_from_tokens_scheduled(toks_non_str)
        self.assertNotIn("_qf_prompt_text", out_non_str[0][1])

        # (b) Zero refcycles: dropping strong refs frees everything WITH GC disabled and WITHOUT gc.collect()
        r_clip = weakref.ref(clip)
        r_patcher = weakref.ref(patcher)
        r_holder = weakref.ref(holder)
        r_vroot = weakref.ref(v_root)
        r_proxy = weakref.ref(proxy)
        r_sub = weakref.ref(sub)
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            del sub, proxy, v_root, patcher, holder, clip, toks_str, toks_non_str, out_non_str
            self.assertIsNone(r_clip(), "clip leaked via reference cycle with gc disabled")
            self.assertIsNone(r_patcher(), "patcher leaked via reference cycle with gc disabled")
            self.assertIsNone(r_holder(), "holder leaked via reference cycle with gc disabled")
            self.assertIsNone(r_vroot(), "v_root leaked via reference cycle with gc disabled")
            self.assertIsNone(r_proxy(), "proxy leaked via reference cycle with gc disabled")
            self.assertIsNone(r_sub(), "sub leaked via reference cycle with gc disabled")
        finally:
            if was_enabled:
                gc.enable()
        _cs._drain_deferred_raw_c_destroys()

    def test_retire_zero_d2h_aux_offload_concurrent_reopen_and_transient_retry(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeClipLib(fail_create_times=1)
            cfg_snap = {"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto", "arch_hint": 0}
            clip, holder = _make_fake_clip_graph(lib, real_path=tmp.name, stat4=stat4, cfg_snapshot=cfg_snap)
            aux_hits = [0]
            orig_cb = holder._post_unload_cb
            holder._post_unload_cb = lambda: (aux_hits.__setitem__(0, aux_hits[0] + 1), orig_cb())

            # Populate CPU cache before retire
            ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
            holder.encode(input_ids_host=ids, torch_mod=torch)
            self.assertGreater(holder.cache_ram_bytes(), 0)

            # (a) detach(True) during unload_all_models -> 0 unload_vram, 1 destroy, aux offloaded, cache cleared
            aux_hits = [0]
            with mock.patch.object(_ca, "_offload_single_aux_module", side_effect=lambda *_a, **_kw: (aux_hits.__setitem__(0, aux_hits[0] + 1), True)[1]):
                tok = _hd._enter_unload_all_models()
                try:
                    clip.patcher.detach(unpatch_all=True)
                finally:
                    _hd._exit_unload_all_models(tok)
            self.assertEqual(lib.unload_vram_calls, 0)
            self.assertEqual(lib.destroy_calls, 1)
            self.assertGreaterEqual(aux_hits[0], 1)
            self.assertGreater(holder.cache_ram_bytes(), 0)
            self.assertTrue(holder._retired_for_reopen)
            self.assertFalse(holder._closed)
            # Evict CPU cache explicitly before testing transient reopen create failure
            holder.clear_caches()
            self.assertEqual(holder.cache_ram_bytes(), 0)

            # (b) Transient create failure keeps _retired_for_reopen=True, _closed=False (retryable!)
            with self.assertRaises(RuntimeError):
                holder.encode(input_ids_host=ids, torch_mod=torch)
            self.assertTrue(holder._retired_for_reopen)
            self.assertFalse(holder._closed)

            # (c) Concurrent reopen -> barrier forces race; extra handle destroyed, both succeed
            lib.create_barrier = threading.Barrier(2)
            prev_destroys = lib.destroy_calls
            errs: list[BaseException] = []
            outs: list[torch.Tensor] = []
            olock = threading.Lock()

            def _enc_worker():
                try:
                    o, _, _ = holder.encode(input_ids_host=ids, torch_mod=torch)
                    with olock:
                        outs.append(o)
                except BaseException as exc:  # noqa: BLE001
                    with olock:
                        errs.append(exc)

            t1 = threading.Thread(target=_enc_worker)
            t2 = threading.Thread(target=_enc_worker)
            t1.start()
            t2.start()
            t1.join(timeout=4.0)
            t2.join(timeout=4.0)
            self.assertEqual(errs, [])
            self.assertEqual(len(outs), 2)
            self.assertIsNotNone(holder.clip_handle)
            self.assertEqual(lib.destroy_calls - prev_destroys, 1, "losing concurrent reopen handle must be destroyed")
            holder.close()

    def test_all_destroy_paths_clear_caches_retire_when_idle_and_non_blocking(self):
        ids = torch.tensor([[4, 5]], dtype=torch.int32)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            cfg_snap = {"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto", "arch_hint": 0}

            # (a) close(), close_if_idle(), destroy_nonblocking() all clear caches
            for fn_name in ("close", "close_if_idle", "destroy_nonblocking"):
                lib = _FakeClipLib()
                _c, h = _make_fake_clip_graph(lib, real_path=tmp.name, stat4=stat4, cfg_snapshot=cfg_snap)
                h.encode(input_ids_host=ids, torch_mod=torch)
                self.assertGreater(h.cache_ram_bytes(), 0)
                getattr(h, fn_name)()
                self.assertEqual(h._cond_cache, {})
                self.assertEqual(h._vision_cache, {})
                self.assertEqual(h.cache_ram_bytes(), 0)
                # (b) closed / _retire_when_idle refuses reopen
                with self.assertRaisesRegex(RuntimeError, "already been destroyed"):
                    h.encode(input_ids_host=ids, torch_mod=torch)
                _cs._drain_deferred_raw_c_destroys()

            # (c) non_blocking=True never blocks while another thread holds holder._lock
            lib = _FakeClipLib()
            _c, h = _make_fake_clip_graph(lib, real_path=tmp.name, stat4=stat4, cfg_snapshot=cfg_snap)
            # Populate CPU caches BEFORE acquiring h._lock in the holding thread
            h.encode(input_ids_host=ids, torch_mod=torch)
            locked = threading.Event()
            release = threading.Event()

            def _hold():
                with h._lock:
                    locked.set()
                    release.wait(timeout=3.0)

            th = threading.Thread(target=_hold)
            th.start()
            self.assertTrue(locked.wait(timeout=2.0))
            try:
                self.assertFalse(h.retire_for_full_unload(non_blocking=True))
                freed, ret = _uln._release_single_handle(h)
                self.assertEqual((freed, ret), (0, False))
                with mock.patch.object(h, "unload_vram", side_effect=RuntimeError("CUDA out of memory")):
                    f2, r2 = _hd.offload_handle_vram_with_oom_fallback(h, allow_retire=True, non_blocking=True)
                self.assertEqual((f2, r2), (0, False))

                # Busy FastCLIP race guards: _offload_clip_caches, _release_clip_caches, sweep_untracked_native_for_unload_all
                # must NEVER invoke _post_unload_cb(), pop _CLIP_CACHE, or clear CPU caches while h._lock is held!
                busy_cb = [0]
                h._post_unload_cb = lambda: busy_cb.__setitem__(0, busy_cb[0] + 1)
                _c._qf_fast_clip_holder = h
                _cn._CLIP_CACHE.clear()
                _cn._CLIP_CACHE[("busy_key",)] = _c
                busy_ctx = _creg.UnloadContext(
                    mode="offload_to_ram", device_id=None, active_ids=frozenset(), active_idents=frozenset()
                )
                with mock.patch.object(_cn._qfe, "in_unload_all_models", return_value=False):
                    self.assertEqual(_cn._offload_clip_caches(busy_ctx), 0)
                with mock.patch.object(_cn._qfe, "in_unload_all_models", return_value=True):
                    self.assertEqual(_cn._offload_clip_caches(busy_ctx), 0)
                rel_ctx = _creg.UnloadContext(
                    mode="release_all", device_id=None, active_ids=frozenset(), active_idents=frozenset()
                )
                self.assertEqual(_cn._release_clip_caches(rel_ctx), 0)
                self.assertIn(("busy_key",), _cn._CLIP_CACHE)
                self.assertGreater(h.cache_ram_bytes(), 0)
                with mock.patch.object(_uln, "_loaded_submodule", return_value=SimpleNamespace(live_clip_holders=lambda: [h])):
                    self.assertEqual(_uln.sweep_untracked_native_for_unload_all(), 0)
                self.assertEqual(busy_cb[0], 0, "busy holder must NEVER fire _post_unload_cb()")
                _cn._CLIP_CACHE.clear()
            finally:
                release.set()
                th.join(timeout=3.0)

            # (d) _release_single_handle invokes _post_unload_cb even when retire_for_full_unload succeeds
            cb_calls = [0]
            h._post_unload_cb = lambda: cb_calls.__setitem__(0, cb_calls[0] + 1)
            _f3, r3 = _uln._release_single_handle(h)
            self.assertTrue(r3)
            self.assertEqual(cb_calls[0], 1)

    def test_mutation_m1_cycle_d2h_aux_and_nonblocking_guards(self):
        # (a) Behavioral mutation: dropping non_blocking forwarding in _call_retire_for_full_unload must fail assertion
        seen: list[bool] = []
        target_fn = lambda *, non_blocking=False: (seen.append(non_blocking), True)[1]
        self.assertTrue(_hd._call_retire_for_full_unload(target_fn, non_blocking=True))
        self.assertEqual(seen, [True])
        self.assertTrue(_hd._call_retire_for_full_unload(lambda: True, non_blocking=True))
        mut_retire = _compile_mutated_fn(
            _hd._call_retire_for_full_unload,
            "return bool(retire_fn(non_blocking=non_blocking) if pass_nb else retire_fn())",
            "return bool(retire_fn())",
        )
        seen.clear()
        mut_retire(target_fn, non_blocking=True)
        with self.assertRaises(AssertionError):
            self.assertEqual(seen, [True])

        # (b) Behavioral mutation: dropping `if did_unload:` in _offload_clip_caches fires _post_unload_cb on busy holder
        cb_cnt = [0]
        busy_h = SimpleNamespace(
            device_id=0,
            clip_handle=10,
            _post_unload_cb=lambda: cb_cnt.__setitem__(0, cb_cnt[0] + 1),
            retire_for_full_unload=lambda *, non_blocking=False: False,
            resident_vram_bytes=lambda *, non_blocking=False: 0,
        )
        busy_clip = SimpleNamespace(_qf_fast_clip_holder=busy_h)
        ctx = _creg.UnloadContext(mode="offload_to_ram", device_id=None, active_ids=frozenset(), active_idents=frozenset())
        _cn._CLIP_CACHE.clear()
        _cn._CLIP_CACHE[("m1_busy",)] = busy_clip
        try:
            self.assertEqual(_cn._offload_clip_caches(ctx), 0)
            self.assertEqual(cb_cnt[0], 0)
            mut_offload = _compile_mutated_fn(
                _cn._offload_clip_caches,
                "        if did_unload:\n            _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)  # noqa: SLF001",
                "        _qfe._run_holder_post_unload_cb(hld, log_obj=_pc._LOG)",
            )
            mut_offload(ctx)
            with self.assertRaises(AssertionError):
                self.assertEqual(cb_cnt[0], 0)

            # (c) Behavioral mutation: dropping `if not retired: continue` in _release_clip_caches pops busy clip
            mut_release = _compile_mutated_fn(
                _cn._release_clip_caches,
                "            if not retired:\n                # Holder is busy (e.g. locked by another thread): keep entry in _CLIP_CACHE and do not move aux or wipe caches.\n                busy_holders.add(id(hld))\n                continue",
                "            if not retired:\n                pass",
            )
            mut_release(ctx)
            with self.assertRaises(AssertionError):
                self.assertIn(("m1_busy",), _cn._CLIP_CACHE)
        finally:
            _cn._CLIP_CACHE.clear()


class TestC_P0_2(unittest.TestCase):
    def test_all_qf_internal_module_lookups_work_without_root_facades(self):
        saved = {k: v for k, v in sys.modules.items() if k.startswith("qf_") and not k.startswith("qf_internal")}
        try:
            for k in list(saved):
                sys.modules.pop(k, None)
            self.assertIs(_util._loaded_submodule("qf_unload"), _uln)
            self.assertIs(_util._h3_vae_mod(), _h3v)
            self.assertIs(_util._loaded_submodule("qf_modelpatcher"), _qfmp)
            self.assertIs(_util._loaded_submodule("qf_fast_clip"), _pc)
            self.assertIs(_util._loaded_submodule("qf_face_detect"), _det)
            self.assertIs(_uln._loaded_submodule("utility_nodes"), _util)
            self.assertIs(_vabi.get_qfmp_module(), _qfmp)
            # vlm_conditioning._import_qf_modules resolves qfe straight to _engine_facade (no root qf_engine!)
            from qf_internal.runtime_policy import _engine_facade as _ef
            _qfc, qfe_mod, _qfs = _vlm._import_qf_modules()
            self.assertIs(qfe_mod, _ef)
            # cond_select_node does not import_root_module('qf_modelpatcher')
            self.assertNotIn("import_root_module('qf_modelpatcher'", Path(_csn.__file__).read_text(encoding="utf-8"))
            # crop_stitch & face_id hit qf_internal.enhance.detector directly
            with mock.patch.object(_det, "try_detect_single_face_crops", return_value=["crop0"]) as m_crop:
                self.assertEqual(_crop._try_detect_ref_crops(None), ["crop0"])
                m_crop.assert_called_once()
            with mock.patch.object(_det, "try_detect_all_face_crops", return_value=[["f0"]]) as m_all:
                self.assertEqual(_fid._try_detect_all_ref_faces(None), [["f0"]])
                m_all.assert_called_once()
            # _flush_active_cuda_caches calls utility_nodes._active_cuda_device_indices
            with mock.patch.object(_util, "_active_cuda_device_indices", return_value=[0]) as m_act, \
                 mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "device"), \
                 mock.patch.object(torch.cuda, "empty_cache"):
                _uln._flush_active_cuda_caches(mm=None)
                m_act.assert_called_once()
        finally:
            sys.modules.update(saved)

    def test_unloaded_stays_none_and_non_facade_stub_wins(self):
        before_keys = set(sys.modules.keys())
        self.assertIsNone(_qf_fac.loaded_submodule("qf_nonexistent_test_module"))
        self.assertEqual(set(sys.modules.keys()), before_keys)
        stub = SimpleNamespace(marker="custom_stub")
        with mock.patch.dict(sys.modules, {"qf_unload": stub}):
            self.assertIs(_qf_fac.loaded_submodule("qf_unload"), stub)

    def test_mutation_m2_dead_lookup_fails_closed(self):
        with mock.patch.dict(_qf_fac._LEGACY_TO_INTERNAL_MODULES, {"qf_unload": ()}):
            saved = sys.modules.pop("qf_unload", None)
            try:
                self.assertIsNone(_util._loaded_submodule("qf_unload"))
            finally:
                if saved is not None:
                    sys.modules["qf_unload"] = saved


class TestC_P0_4(unittest.TestCase):
    def test_load_models_gpu_protects_targets_and_nested_evicts_others(self):
        nested_child = SimpleNamespace(_qf_clip_holder=object(), load_device=torch.device("cuda", 0), model_size=lambda: 100, is_dynamic=lambda: False)
        loading_clip = SimpleNamespace(
            _qf_clip_holder=object(),
            load_device=torch.device("cuda", 0),
            model_size=lambda: 200,
            is_dynamic=lambda: False,
            model_patches_models=lambda: [nested_child],
        )
        idle_other = SimpleNamespace(_qf_clip_holder=object(), load_device=torch.device("cuda", 0), model_size=lambda: 300, is_dynamic=lambda: False)
        protected_during_call: list[int] = []

        def _orig_load(models_list, *_a, **_kw):
            self.assertEqual(len(models_list), 1)
            snap = _hd._snapshot_active_stage_patchers()
            protected_during_call.extend(id(o) for o in snap)
            return "ok"

        mm_stub = SimpleNamespace(
            load_models_gpu=_orig_load,
            free_memory=lambda *_a, **_kw: None,
            soft_empty_cache=lambda *_a, **_kw: None,
            unload_all_models=lambda *_a, **_kw: None,
        )
        with _patch_comfy(model_management=mm_stub):
            _util._install_vram_lifecycle_hooks()
            # Pass a generator to verify list conversion
            res = mm_stub.load_models_gpu(m for m in [loading_clip])
        self.assertEqual(res, "ok")
        self.assertIn(id(loading_clip), protected_during_call)
        self.assertIn(id(nested_child), protected_during_call)
        self.assertNotIn(id(idle_other), protected_during_call)

    def test_load_models_gpu_exception_resets_contextvars(self):
        loading_clip = SimpleNamespace(_qf_clip_holder=object(), load_device=torch.device("cuda", 0), model_size=lambda: 200, is_dynamic=lambda: False)

        def _boom(_models, *_a, **_kw):
            raise RuntimeError("load failed")

        mm_stub = SimpleNamespace(
            load_models_gpu=_boom,
            free_memory=lambda *_a, **_kw: None,
            soft_empty_cache=lambda *_a, **_kw: None,
            unload_all_models=lambda *_a, **_kw: None,
        )
        with _patch_comfy(model_management=mm_stub):
            _util._install_vram_lifecycle_hooks()
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                mm_stub.load_models_gpu([loading_clip])
        self.assertIsNone(_util._LOAD_MODELS_GPU_NATIVE_PINS.get())
        self.assertNotIn(id(loading_clip), [id(o) for o in _hd._snapshot_active_stage_patchers()])

    def test_load_models_gpu_reentrant_dedup_pins(self):
        seen_kw: list[int] = []
        seen_pos: list[int] = []
        qf_8g = SimpleNamespace(
            _qf_clip_holder=object(),
            load_device=torch.device("cuda", 0),
            model_size=lambda: 8 << 30,
            is_dynamic=lambda: False,
        )
        stock_4g = SimpleNamespace(
            load_device=torch.device("cuda", 0),
            model_size=lambda: 4 << 30,
            is_dynamic=lambda: False,
        )

        def _orig_fm(memory_required, device, keep_loaded=(), free_all=False, pins_required=0):
            seen_pos.append(pins_required)

        def _orig_fm_kw(memory_required, device, keep_loaded=(), free_all=False, pins_required=0):
            seen_kw.append(pins_required)

        def _orig_load(models, *_a, **_kw):
            if len(models) == 1:
                return mm_stub.load_models_gpu([qf_8g, stock_4g])
            mm_stub.free_memory(1 << 30, torch.device("cuda", 0), (), False, 12 << 30)
            mm_stub.free_memory(1 << 30, torch.device("cuda", 0), pins_required=12 << 30)
            return "nested_ok"

        mm_stub = SimpleNamespace(
            load_models_gpu=_orig_load,
            free_memory=_orig_fm,
            soft_empty_cache=lambda *_a, **_kw: None,
            unload_all_models=lambda *_a, **_kw: None,
            get_free_memory=lambda _d: 100 << 30,
        )
        with _patch_comfy(model_management=mm_stub):
            _util._install_vram_lifecycle_hooks()
            self.assertEqual(mm_stub.load_models_gpu([qf_8g]), "nested_ok")
        self.assertEqual(seen_pos, [4 << 30, 4 << 30], "nested load_models_gpu must deduct 8 GiB, NOT 16 GiB")
        self.assertIsNone(_util._LOAD_MODELS_GPU_NATIVE_PINS.get())

    def test_mutation_m3_drop_active_stage_self_evicts(self):
        qf_8g = SimpleNamespace(
            _qf_clip_holder=object(),
            load_device=torch.device("cuda", 0),
            model_size=lambda: 8 << 30,
            is_dynamic=lambda: False,
        )
        stock_4g = SimpleNamespace(
            load_device=torch.device("cuda", 0),
            model_size=lambda: 4 << 30,
            is_dynamic=lambda: False,
        )

        # (a) Behavioral mutation: dropping active_stage_patchers causes self-eviction gap
        seen_protected: list[int] = []
        mm_a = SimpleNamespace(
            load_models_gpu=lambda _m, *_a, **_kw: seen_protected.extend(id(o) for o in _hd._snapshot_active_stage_patchers()),
            free_memory=lambda *_a, **_kw: None,
            soft_empty_cache=lambda *_a, **_kw: None,
            unload_all_models=lambda *_a, **_kw: None,
        )
        mut_drop_shield = _compile_mutated_fn(
            _util._install_vram_lifecycle_hooks,
            "with qfe.active_stage_patchers(*all_dedup):",
            "if True:",
        )
        with _patch_comfy(model_management=mm_a):
            mut_drop_shield()
            mm_a.load_models_gpu([qf_8g])
        with self.assertRaises(AssertionError):
            self.assertIn(id(qf_8g), seen_protected)

        # (b) Behavioral mutation: reverting pins_map from id-dedup dict to additive int causes 16 GiB double-deduct
        seen_pins: list[int] = []
        def _nested_load(models, *_a, **_kw):
            if len(models) == 1:
                return mm_b.load_models_gpu([qf_8g, stock_4g])
            mm_b.free_memory(1 << 30, torch.device("cuda", 0), pins_required=12 << 30)

        mm_b = SimpleNamespace(
            load_models_gpu=_nested_load,
            free_memory=lambda _mr, _d, keep_loaded=(), free_all=False, pins_required=0: seen_pins.append(pins_required),
            soft_empty_cache=lambda *_a, **_kw: None,
            unload_all_models=lambda *_a, **_kw: None,
            get_free_memory=lambda _d: 100 << 30,
        )
        mut_double_deduct = _compile_mutated_fn(
            _util._install_vram_lifecycle_hooks,
            "                    merged.setdefault(dk, {}).update(entries)",
            "                    cur_e = merged.setdefault(dk, {})\n                    for _mk, _mv in entries.items():\n                        cur_e[_mk + (1 << 60 if _mk in cur_e else 0)] = _mv",
        )
        with _patch_comfy(model_management=mm_b):
            mut_double_deduct()
            mm_b.load_models_gpu([qf_8g])
        with self.assertRaises(AssertionError):
            self.assertEqual(seen_pins, [4 << 30])


class TestC_P0_5(unittest.TestCase):
    def setUp(self):
        _cn._CLIP_CACHE.clear()

    def tearDown(self):
        for clip_obj in list(_cn._CLIP_CACHE.values()):
            h = getattr(clip_obj, "_qf_fast_clip_holder", None)
            if h is not None:
                h.close()
        _cn._CLIP_CACHE.clear()

    def _make_fake_safetensors(self, d: str, name: str) -> Path:
        import json, struct
        p = Path(d) / name
        hdr = json.dumps({"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 512]}}).encode("utf-8")
        p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 512)
        return p

    def test_clip_cache_hit_lib_identity_lru2_and_all_reused_logs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._make_fake_safetensors(tmpdir, "m1.safetensors")
            p2 = self._make_fake_safetensors(tmpdir, "m2.safetensors")
            p3 = self._make_fake_safetensors(tmpdir, "m3.safetensors")
            fp = SimpleNamespace(
                get_full_path_or_raise=lambda _k, n: str(Path(tmpdir) / n),
                get_folder_paths=lambda _k: [],
            )
            lib = _FakeClipLib()
            loader = _cn.QuantFuncFastCLIP()
            logs: list[str] = []

            def _fake_build(*, real_path, hdr_info, holder, embedding_directory, device_id):
                c = SimpleNamespace(_qf_fast_clip_holder=holder, path=real_path)
                return c

            with mock.patch.object(_ca, "_build_native_fast_clip", side_effect=_fake_build), \
                 mock.patch.object(_pc, "inspect_clip_checkpoint", side_effect=lambda path, type_name="auto": {
                     "real_path": str(Path(path).resolve()),
                     "resolved_type": "qwen_image",
                     "is_standard_fp_or_fp8": True,
                     "quant_formats": (),
                     "tensors": {"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [16, 16]}},
                 }), \
                 mock.patch("qf_internal.runtime_policy._engine_facade.has_native_clip_api", return_value=True), \
                 mock.patch("qf_internal.runtime_policy._engine_facade._sync_native_auth_config"), \
                 mock.patch("qf_internal.runtime_policy._engine_facade.say", side_effect=lambda msg: logs.append(str(msg))):
                (c1,) = loader.load_clip(p1.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                self.assertEqual(lib.probe_calls, 1)
                self.assertEqual(lib.create_calls, 0)
                self.assertTrue(any("loaded" in s for s in logs))
                c1._qf_fast_clip_holder._ensure_handle_open()
                self.assertEqual(lib.create_calls, 1)
                logs.clear()
                # Cache hit: 0 probe/create, logs 'reused'
                (c1_hit,) = loader.load_clip(p1.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                self.assertIs(c1_hit, c1)
                self.assertEqual(lib.probe_calls, 1)
                self.assertEqual(lib.create_calls, 1)
                self.assertTrue(any("reused" in s for s in logs))
                # Different lib instance must NOT hit
                lib2 = _FakeClipLib()
                (c1_lib2,) = loader.load_clip(p1.name, type="qwen_image", _folder_paths=fp, _lib=lib2)
                self.assertIsNot(c1_lib2, c1)
                # id(lib) reuse with a distinct object: holder.lib is lib must reject hit
                _cn._CLIP_CACHE.clear()
                (c_old,) = loader.load_clip(p1.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                old_lib_id = id(lib)
                lib_reused = _FakeClipLib()
                real_id = id
                def _fake_id(obj):
                    return old_lib_id if obj is lib_reused else real_id(obj)
                with mock.patch("builtins.id", side_effect=_fake_id):
                    (c_new,) = loader.load_clip(p1.name, type="qwen_image", _folder_paths=fp, _lib=lib_reused)
                self.assertIsNot(c_new, c_old, "reused id(lib) with different lib object must miss cache")
                _cn._CLIP_CACHE.clear()
                # LRU=2 evicts oldest when 3rd entry added
                (c1,) = loader.load_clip(p1.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                (c2,) = loader.load_clip(p2.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                (c3,) = loader.load_clip(p3.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                self.assertLessEqual(len(_cn._CLIP_CACHE), 2)
                self.assertNotIn(c1, _cn._CLIP_CACHE.values())
                self.assertIn(c2, _cn._CLIP_CACHE.values())
                self.assertIn(c3, _cn._CLIP_CACHE.values())

        # Also check _is_vae_recipe_cached + real load_h3_comfy_vae / load_fast_comfy_vae loaded/reused logs
        fake_eng = SimpleNamespace(vae=123, lib=lib)
        rk = ("tok", "/tmp/vae.safetensors", 0, "{}")
        with mock.patch.dict(_h3v._h3a._VAE_CACHE, {rk: fake_eng}, clear=True):
            self.assertTrue(_h3v._is_vae_recipe_cached(lib, rk))
            self.assertFalse(_h3v._is_vae_recipe_cached(_FakeClipLib(), rk))
            self.assertFalse(_h3v._is_vae_recipe_cached(lib, ("other",)))

        h3_msgs: list[str] = []
        fake_h3_spec = SimpleNamespace(arch="h3", num_layers=36, quant="none")
        for reused_flag, expected_word in ((False, "loaded"), (True, "reused")):
            fake_m = SimpleNamespace(_qf_cache_reused=reused_flag, _qf_is_native_vae=True)
            with mock.patch.object(_h3v, "load_h3_vae_model", return_value=(fake_m, torch.device("cpu"), torch.float32, fake_h3_spec)), \
                 mock.patch.object(_h3v, "_get_comfy_vae_classes", return_value=(None, lambda m, device, vae_dtype: SimpleNamespace(m=m))), \
                 mock.patch.object(_h3v._log, "info", side_effect=lambda fmt, *a: h3_msgs.append(fmt % a)):
                _h3v.load_h3_comfy_vae("/tmp/fake_h3_vae.safetensors", device="cpu")
            self.assertTrue(any(f"QuantFuncH3VAE {expected_word} " in m for m in h3_msgs), h3_msgs)
            h3_msgs.clear()

        fv_msgs: list[str] = []
        fake_fv_spec = SimpleNamespace(vae_arch="wan", family="wan", quant="none", checkpoint_dtype=torch.float32, path="/tmp/fake_fast_vae.safetensors")
        for reused_flag, expected_word in ((False, "loaded"), (True, "reused")):
            fake_m = SimpleNamespace(_qf_cache_reused=reused_flag)
            with mock.patch.object(_fvc._fvc, "detect_fast_vae_checkpoint", return_value=fake_fv_spec), \
                 mock.patch.object(_fvc._fvc, "resolve_effective_backend", return_value="native"), \
                 mock.patch.object(_fvc, "_try_build_native_fast_vae", return_value=(fake_m, torch.float32)), \
                 mock.patch.object(_fvc, "_get_fast_comfy_vae_classes", return_value=(None, lambda m, device, vae_dtype: SimpleNamespace(m=m))), \
                 mock.patch.object(_fvc._log, "info", side_effect=lambda fmt, *a: fv_msgs.append(fmt % a)):
                _fvc.load_fast_comfy_vae("/tmp/fake_fast_vae.safetensors", device="cpu")
            self.assertTrue(any(f"QuantFuncFastVAE {expected_word} " in m for m in fv_msgs), fv_msgs)
            fv_msgs.clear()

    def test_clip_cache_invalidation_and_release_paths(self):
        # (a) release_pool clears _CLIP_CACHE & CPU caches
        lib = _FakeClipLib()
        with tempfile.TemporaryDirectory() as tmpdir:
            p = self._make_fake_safetensors(tmpdir, "inv.safetensors")
            st = os.stat(p)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            c, h = _make_fake_clip_graph(lib, real_path=str(p), stat4=stat4)
            h.encode(input_ids_host=torch.tensor([[1, 2]], dtype=torch.int32), torch_mod=torch)
            _cn._CLIP_CACHE[("k",)] = c
            self.assertGreater(h.cache_ram_bytes(), 0)
            ctx = _creg.UnloadContext(mode="release_all", device_id=None, active_ids=frozenset(), active_idents=frozenset())
            _creg.CACHE_REGISTRY.release_pool("qf_fast_clip.clip_caches", ctx)
            self.assertEqual(len(_cn._CLIP_CACHE), 0)
            self.assertEqual(h.cache_ram_bytes(), 0)

            # (b) stat4 change, param change, holder.close(), POST /free, and low-RAM extra_ram_release
            fp = SimpleNamespace(
                get_full_path_or_raise=lambda _k, n: str(Path(tmpdir) / n),
                get_folder_paths=lambda _k: [],
            )
            loader = _cn.QuantFuncFastCLIP()
            def _fake_build(*, real_path, hdr_info, holder, embedding_directory, device_id):
                return SimpleNamespace(_qf_fast_clip_holder=holder, path=real_path)
            with mock.patch.object(_ca, "_build_native_fast_clip", side_effect=_fake_build), \
                 mock.patch.object(_pc, "inspect_clip_checkpoint", side_effect=lambda path, type_name="auto": {
                     "real_path": str(Path(path).resolve()),
                     "resolved_type": "qwen_image",
                     "is_standard_fp_or_fp8": True,
                     "quant_formats": (),
                     "tensors": {"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [16, 16]}},
                 }), \
                 mock.patch("qf_internal.runtime_policy._engine_facade.has_native_clip_api", return_value=True), \
                 mock.patch("qf_internal.runtime_policy._engine_facade._sync_native_auth_config"), \
                 mock.patch("qf_internal.runtime_policy._engine_facade.say"):
                (c_a,) = loader.load_clip(p.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                # param change misses
                (c_param,) = loader.load_clip(p.name, type="qwen_image", unload_after_encode=True, _folder_paths=fp, _lib=lib)
                self.assertIsNot(c_param, c_a)
                # holder.close() invalidates cached entry
                c_a._qf_fast_clip_holder.close()
                (c_after_close,) = loader.load_clip(p.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                self.assertIsNot(c_after_close, c_a)
                # stat4 change invalidates cached entry
                p.write_bytes(p.read_bytes() + b"\x00")
                (c_after_stat,) = loader.load_clip(p.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                self.assertIsNot(c_after_stat, c_after_close)
                # POST /free (unload_all_models) retires native handles while soft-keeping <= 256 MiB CPU caches
                mm_stub = SimpleNamespace(
                    current_loaded_models=[],
                    unload_all_models=lambda: None,
                    free_memory=lambda *_a, **_kw: None,
                    soft_empty_cache=lambda *_a, **_kw: None,
                    get_free_memory=lambda _d: 0,
                )
                with _patch_comfy(model_management=mm_stub):
                    _util._install_vram_lifecycle_hooks()
                    mm_stub.unload_all_models()
                self.assertEqual(len(_cn._CLIP_CACHE), 2)
                for _ck, _c_obj in _cn._CLIP_CACHE.items():
                    self.assertIsNone(_c_obj._qf_fast_clip_holder.clip_handle)
                # low-RAM extra_ram_release retires native handle and soft-keeps <= 256 MiB cache
                (c_ram,) = loader.load_clip(p.name, type="qwen_image", _folder_paths=fp, _lib=lib)
                c_ram._qf_fast_clip_holder.encode(input_ids_host=torch.tensor([[3, 4]], dtype=torch.int32), torch_mod=torch)
                self.assertIsNotNone(c_ram._qf_fast_clip_holder.clip_handle)
                cmm_stub = SimpleNamespace(extra_ram_release=lambda _t, *_a, **_kw: 0)
                with _patch_comfy(model_management=mm_stub, memory_management=cmm_stub):
                    _util._install_host_ram_release()
                    cmm_stub.extra_ram_release(1024 << 20)
                self.assertIsNone(c_ram._qf_fast_clip_holder.clip_handle)
                self.assertGreater(c_ram._qf_fast_clip_holder.cache_ram_bytes(), 0)
                # Explicit release_all (default preserve_small_cpu_caches=False) clears _CLIP_CACHE completely
                _creg.CACHE_REGISTRY.release_pool(
                    "qf_fast_clip.clip_caches",
                    _creg.UnloadContext(
                        mode="release_all",
                        device_id=None,
                        active_ids=frozenset(),
                        active_idents=frozenset(),
                    ),
                )
                self.assertEqual(len(_cn._CLIP_CACHE), 0)

    def test_cond_cache_full_matrix_inference_mode_mt_and_zero_d2h(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeClipLib()
            _c, h = _make_fake_clip_graph(lib, real_path=tmp.name, stat4=stat4)

            ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
            # (1) Hit under torch.inference_mode + mutation isolation
            with torch.inference_mode():
                o1, _, _ = h.encode(input_ids_host=ids, torch_mod=torch)
                o1_copy = o1.clone()
                o1.fill_(-999.0)
                o2, _, _ = h.encode(input_ids_host=ids, torch_mod=torch)
            self.assertEqual(lib.encode_calls, 1)
            self.assertTrue(torch.equal(o2, o1_copy))

            # (2) Sensitivity: truncate_right_pad, force_dense, attention_mask, position_ids, out_dtype
            h.encode(input_ids_host=ids, truncate_right_pad=True, torch_mod=torch)
            self.assertEqual(lib.encode_calls, 2)
            h.encode(input_ids_host=ids, force_dense=True, torch_mod=torch)
            self.assertEqual(lib.encode_calls, 3)
            h.encode(input_ids_host=ids, attention_mask_host=torch.tensor([[1, 1, 0]], dtype=torch.int32), torch_mod=torch)
            self.assertEqual(lib.encode_calls, 4)
            h.encode(input_ids_host=ids, position_ids_host=torch.tensor([[0, 1, 2]], dtype=torch.int32), torch_mod=torch)
            self.assertEqual(lib.encode_calls, 5)
            h.encode(input_ids_host=ids, out_dtype=torch.bfloat16, torch_mod=torch)
            self.assertEqual(lib.encode_calls, 6)

            # Deepstack framing boundary: [t1, t2] vs [t1] with matching visual token counts
            vis_mask = torch.tensor([[1, 1, 0]], dtype=torch.uint8)
            t1 = torch.ones((2, 16), dtype=torch.float32)
            t2 = torch.full((2, 16), 2.0, dtype=torch.float32)
            emb_cpu = torch.zeros((1, 3, 16), dtype=torch.float32)
            h.encode(inputs_embeds_dev=emb_cpu, visual_pos_mask_host=vis_mask, deepstack_embeds_dev=[t1, t2], torch_mod=torch)
            calls_before = lib.encode_calls
            h.encode(inputs_embeds_dev=emb_cpu, visual_pos_mask_host=vis_mask, deepstack_embeds_dev=[t1], torch_mod=torch)
            self.assertEqual(lib.encode_calls, calls_before + 1)

            # (3) int8 -> auto downgrade writes under final auto key
            lib_i8 = _FakeClipLib(downgrade_int8_once=True)
            _ci, hi = _make_fake_clip_graph(lib_i8, real_path=tmp.name, stat4=stat4)
            hi._attn_mode = qf_capi.QF_CLIP_ATTN_INT8
            hi.encode(input_ids_host=ids, torch_mod=torch)
            self.assertEqual(hi._attn_mode, qf_capi.QF_CLIP_ATTN_AUTO)
            enc_after_dw = lib_i8.encode_calls
            hi.encode(input_ids_host=ids, torch_mod=torch)
            self.assertEqual(lib_i8.encode_calls, enc_after_dw, "downgraded entry must hit under final AUTO key")
            hi.close()

            # (4) 4-thread concurrent encode()
            errs: list[BaseException] = []
            def _cw():
                try:
                    h.encode(input_ids_host=ids, torch_mod=torch)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)
            ts = [threading.Thread(target=_cw) for _ in range(4)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=3.0)
            self.assertEqual(errs, [])

            # (5) CUDA-tagged tensor without composite key bypasses cache with 0 .to("cpu") D2H calls during hash
            class _NoD2HCudaTensor:
                is_cuda = True
                ndim = 3
                shape = (1, 3, 16)
                dtype = torch.float32
                device = torch.device("cuda", 0)
                _version = 0

                def to(self, *args, **kwargs):
                    dev = kwargs.get("device", args[0] if args else None)
                    if str(dev).startswith("cpu"):
                        raise AssertionError("forbidden CUDA->CPU D2H copy during cache hash!")
                    return torch.zeros((1, 3, 16), dtype=torch.float32)

                def contiguous(self):
                    return self

                def data_ptr(self):
                    return 0

            no_d2h = _NoD2HCudaTensor()
            hh_cuda = __import__("hashlib").blake2b(digest_size=_hl._CACHE_DIGEST_BYTES)
            self.assertFalse(_hl._hash_value_into(hh_cuda, no_d2h, torch, max_tensor_bytes=1024))
            # Verify encode() bypasses cache cleanly for CUDA input (never caches, 2 calls -> 2 qf_clip_encode)
            no_d2h.to = lambda *a, **kw: torch.zeros((1, 3, 16), dtype=torch.float32)
            c_before = lib.encode_calls
            h.encode(inputs_embeds_dev=no_d2h, torch_mod=torch)
            h.encode(inputs_embeds_dev=no_d2h, torch_mod=torch)
            self.assertEqual(lib.encode_calls, c_before + 2)

            # (6) Zero-byte tensor hashing safe (no from_address(0))
            hh = __import__("hashlib").blake2b(digest_size=_hl._CACHE_DIGEST_BYTES)
            self.assertTrue(_hl._hash_value_into(hh, torch.empty((0, 4), dtype=torch.float32), torch, max_tensor_bytes=1024))

            # (7) Anonymous holder disables cond cache
            lib_a = _FakeClipLib()
            _ca_clip, ha = _make_fake_clip_graph(lib_a, real_path=None, stat4=None)
            ha.encode(input_ids_host=ids, torch_mod=torch)
            ha.encode(input_ids_host=ids, torch_mod=torch)
            self.assertEqual(lib_a.encode_calls, 2)
            ha.close()
            h.close()

            # (8) 16-entry cap enforced
            lib_cap = _FakeClipLib()
            _cc, hcap = _make_fake_clip_graph(lib_cap, real_path=tmp.name, stat4=stat4)
            for i in range(20):
                hcap.encode(input_ids_host=torch.tensor([[i, i + 1]], dtype=torch.int32), torch_mod=torch)
            self.assertLessEqual(len(hcap._cond_cache), _hl._COND_CACHE_MAX_ENTRIES)
            # (9) 128 MiB byte-cap eviction enforced
            hcap.clear_caches()
            self.assertEqual(_hl._COND_CACHE_MAX_BYTES, 128 * 1024 * 1024)
            big_70m = torch.empty((70 * 1024 * 1024,), dtype=torch.uint8)
            d1 = hcap.compute_sub_forward_cache_key(("b", 1), torch)
            d2 = hcap.compute_sub_forward_cache_key(("b", 2), torch)
            hcap.store_sub_forward_cache(d1, big_70m, torch)
            hcap.store_sub_forward_cache(d2, big_70m, torch)
            self.assertLessEqual(hcap._cond_cache_bytes, _hl._COND_CACHE_MAX_BYTES)
            self.assertFalse(hcap.lookup_sub_forward_cache(d1, torch)[0])
            self.assertTrue(hcap.lookup_sub_forward_cache(d2, torch)[0])
            hcap.close()

    def test_sd1_sub_forward_cache_real_inference_mode_and_direct_cuda_bypass(self):
        """SD1ClipModel.forward(tokens) CPU-input cache under real torch.inference_mode() + zero-D2H direct bypass."""
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeClipLib()
            sub_calls = [0]
            build_img_calls = [0]
            deferred_load_calls = [0]

            class _SimSD1Sub(nn.Module):
                def __init__(self):
                    super().__init__()
                    class _SimTr(nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.num_layers = 4
                            self.dtype = torch.float32
                            self.visual = nn.Sequential(nn.Linear(4, 4, bias=False))
                            self.text_connector = nn.Linear(4, 4, bias=False)
                            self.pre_calls = 0

                        def preprocess_embed(self, embed, device=None):
                            self.pre_calls += 1
                            data = embed.pop("data") if isinstance(embed, dict) and "data" in embed else torch.zeros(1)
                            toks = data.reshape(1, -1).mean(dim=1, keepdim=True).expand(2, 16).clone()
                            ds0 = torch.full((2, 16), float(data.sum().item()), dtype=torch.float32)
                            return toks, {"deepstack": [ds0]}

                        def build_image_inputs(self, _embeds, embeds_info):
                            build_img_calls[0] += 1
                            ds_list = [e["extra"]["deepstack"][0] for e in embeds_info if e.get("extra", {}).get("deepstack")]
                            cat_ds = torch.cat(ds_list, dim=0) if ds_list else torch.zeros((2, 16))
                            pos = torch.arange(4, dtype=torch.int64).unsqueeze(0)
                            vis = torch.tensor([[1, 1, 0, 0]], dtype=torch.uint8)
                            return pos, vis, [cat_ds]

                        def forward(self, x, **_kw):
                            return x, None

                    self.transformer = _SimTr()
                    self.execution_device = torch.device("cpu")
                    self.dtype = torch.float32
                    self.zero_out_masked = False
                    self.layer = "last"
                    self.layer_idx = None

                def forward(self, tokens):
                    sub_calls[0] += 1
                    prompt = tokens.get("prompt", "")
                    imgs = tokens.get("images", ())
                    eff_dev = self.execution_device if isinstance(self.execution_device, torch.device) else torch.device("cpu")
                    embeds_info = []
                    emb_parts = [torch.full((1, 16), float(len(prompt)), dtype=torch.float32, device=eff_dev)]
                    for im in imgs:
                        # Fresh dict each call simulates Gemma4 embed.pop("data") inside preprocess_embed
                        im_dict = dict(im)
                        vt, ve = self.transformer.preprocess_embed(im_dict, device=eff_dev)
                        emb_parts.append(vt.to(device=eff_dev))
                        embeds_info.append({"type": "image", "index": 1, "size": 2, "extra": ve})
                    cat_emb = torch.cat(emb_parts, dim=0)
                    # Simulate qwen3vl.py calling build_image_inputs + holder.encode() (CPU ids for fake ctypes reader)
                    pos, vis, cat_ds = self.transformer.build_image_inputs(cat_emb, embeds_info)
                    ids_cpu = torch.tensor([[len(prompt), 2, 3, 4]], dtype=torch.int32)
                    # Invoke proxy.forward on CPU ids (zero fake CUDA ptr deref) while proving cat_emb is inference tensor
                    if torch.is_inference_mode_enabled():
                        try:
                            _ = cat_emb._version
                            raise AssertionError("expected RuntimeError on ._version for torch.cat inference tensor")
                        except RuntimeError:
                            pass
                    out_h, _ = self.transformer(ids_cpu)
                    # Simulate MiniMaxH3ClipModel side-effect populating proxy.last_token_tags
                    self.transformer.last_token_tags = [{"prompt": prompt, "idx": len(prompt)}]
                    z = torch.cat([out_h.reshape(1, -1), cat_ds[0][0:1].to(device=out_h.device).reshape(1, -1)], dim=1).to(device=eff_dev, dtype=self.dtype)
                    pooled = (torch.ones((1, 16), dtype=torch.float32) * float(len(imgs) + 1)).to(device=eff_dev, dtype=self.dtype)
                    return z, pooled, {"deepstack": cat_ds[0], "pos": pos, "vis": vis, "exec_dev": str(self.execution_device)}

            clip, h = _make_fake_clip_graph(lib, real_path=tmp.name, stat4=stat4, sub_factory=_SimSD1Sub)
            sub = clip.cond_stage_model.qwen3
            proxy = sub.transformer
            orig_tr = proxy._wrapped_box[0]

            # Wrap _ld inside preprocess_embed closure to count deferred vision loads accurately
            def _spy_ld():
                deferred_load_calls[0] += 1
            for fv_name, fv_cell in zip(proxy.preprocess_embed.__code__.co_freevars, proxy.preprocess_embed.__closure__ or ()):
                if fv_name == "_ld":
                    fv_cell.cell_contents = _spy_ld

            img1 = torch.ones((1, 2, 2, 3), dtype=torch.float32)
            img2 = torch.full((1, 2, 2, 3), 2.0, dtype=torch.float32)
            toks_a = {"prompt": "hello", "images": [{"type": "image", "data": img1}, {"type": "image", "data": img2}]}

            # (a) Run 1 populates sub_fwd cache; Run 2 hits under real torch.inference_mode()
            #     with 0 orig_forward / 0 preprocess_embed / 0 _load_deferred_vision / 0 qf_clip_encode!
            with torch.inference_mode():
                z1, p1, ex1 = sub.forward(toks_a)
                self.assertEqual(sub_calls[0], 1)
                self.assertEqual(orig_tr.pre_calls, 2)
                self.assertEqual(deferred_load_calls[0], 2)
                self.assertEqual(lib.encode_calls, 1)
                self.assertEqual(len(h._cond_cache), 1, "cold _cached_sub_forward miss must store EXACTLY 1 entry (zero double-caching)")
                self.assertEqual(proxy.last_token_tags, [{"prompt": "hello", "idx": 5}])
                # Mutate returned outputs to verify independent non-inference clones
                z1_ref = z1.clone()
                p1_ref = p1.clone()
                z2, p2, ex2 = sub.forward(toks_a)
                self.assertFalse(z2.is_inference())
                self.assertFalse(p2.is_inference())
                z2.fill_(-777.0)
                p2.fill_(-888.0)
                ex2["deepstack"].fill_(-999.0)
                z3, p3, ex3 = sub.forward(toks_a)
            self.assertEqual(sub_calls[0], 1, "Run 2/3 must hit SD1ClipModel.forward cache")
            self.assertEqual(orig_tr.pre_calls, 2, "Run 2/3 must skip preprocess_embed")
            self.assertEqual(deferred_load_calls[0], 2, "Run 2/3 must skip _load_deferred_vision")
            self.assertEqual(lib.encode_calls, 1, "Run 2/3 must skip qf_clip_encode")
            self.assertTrue(torch.equal(z3, z1_ref))
            self.assertTrue(torch.equal(p3, p1_ref))
            self.assertGreater(float(ex3["deepstack"].abs().sum().item()), 0.0)

            # (b) Same ref-image + different prompt -> misses sub.forward cache, STILL hits _vision_cache!
            #     Also verifies MiniMaxH3ClipModel proxy.last_token_tags side-effect: A -> B -> A(hit) restores tags_A!
            toks_b = {"prompt": "world!!", "images": [{"type": "image", "data": img1}, {"type": "image", "data": img2}]}
            with torch.inference_mode():
                sub.forward(toks_b)
                self.assertEqual(proxy.last_token_tags, [{"prompt": "world!!", "idx": 7}])
                sub.forward(toks_a)
                self.assertEqual(proxy.last_token_tags, [{"prompt": "hello", "idx": 5}])
                # Mutating restored last_token_tags must not pollute cached snapshot
                proxy.last_token_tags.append({"mutated": True})
                sub.forward(toks_a)
                self.assertEqual(proxy.last_token_tags, [{"prompt": "hello", "idx": 5}])
            self.assertEqual(sub_calls[0], 2)
            self.assertEqual(orig_tr.pre_calls, 2, "same ref-image must hit _vision_cache")
            self.assertEqual(deferred_load_calls[0], 2, "_vision_cache hit must skip _load_deferred_vision")
            self.assertEqual(lib.encode_calls, 2)
            self.assertEqual(len(h._cond_cache), 2, "2 distinct prompts must occupy exactly 2 entries (zero double-caching)")

            # (c) Changed ref-image pixels -> MISS
            img3 = torch.full((1, 2, 2, 3), 5.0, dtype=torch.float32)
            with torch.inference_mode():
                sub.forward({"prompt": "hello", "images": [{"type": "image", "data": img3}]})
            self.assertEqual(sub_calls[0], 3)

            # (d) Changed image extra metadata -> MISS
            with torch.inference_mode():
                sub.forward({"prompt": "hello", "images": [{"type": "image", "data": img1, "max_soft_tokens": 32}, {"type": "image", "data": img2}]})
            self.assertEqual(sub_calls[0], 4)

            # (e) Changed sub.layer / layer_idx (clip_skip) -> MISS
            sub.layer = "hidden"
            sub.layer_idx = -2
            with torch.inference_mode():
                sub.forward(toks_a)
            self.assertEqual(sub_calls[0], 5)
            sub.layer = "last"
            sub.layer_idx = None

            # (f) Active LoRA patch on patcher.patches OR patcher.object_patches -> bypass (MISS every call)
            clip.patcher.patches = {"attn.q": [(1.0,)]}
            with torch.inference_mode():
                sub.forward(toks_a)
                sub.forward(toks_a)
            self.assertEqual(sub_calls[0], 7)
            clip.patcher.patches = {}
            clip.patcher.object_patches = {"hook": object()}
            with torch.inference_mode():
                sub.forward(toks_a)
                sub.forward(toks_a)
            self.assertEqual(sub_calls[0], 9)
            clip.patcher.object_patches = {}

            # (f2) execution_device change (cpu -> cuda:0 when CUDA available, else device tag "cuda:0") and dtype change (float32 -> bfloat16)
            if torch.cuda.is_available():
                # Skip CPU ctypes write into real CUDA out_hidden_dev pointer inside _FakeClipLib
                sub.execution_device = torch.device("cuda", 0)
                lib.skip_host_write = True
                try:
                    with torch.inference_mode():
                        zd, pd, exd = sub.forward(toks_a)
                        zd2, pd2, exd2 = sub.forward(toks_a)
                finally:
                    lib.skip_host_write = False
                self.assertEqual(sub_calls[0], 10)
                self.assertEqual(exd["exec_dev"], "cuda:0")
                self.assertEqual(exd2["exec_dev"], "cuda:0")
                self.assertEqual(zd.device, torch.device("cuda", 0))
                self.assertEqual(zd2.device, torch.device("cuda", 0))
                self.assertEqual(pd2.device, torch.device("cuda", 0))
            else:
                sub.execution_device = "cuda:0"
                with mock.patch.object(h, "encode", return_value=(torch.ones((1, 4, 16)), None, None)), \
                     torch.inference_mode():
                    _zd, _pd, exd = sub.forward(toks_a)
                    _zd2, _pd2, exd2 = sub.forward(toks_a)
                self.assertEqual(sub_calls[0], 10)
                self.assertEqual(exd["exec_dev"], "cuda:0")
                self.assertEqual(exd2["exec_dev"], "cuda:0")
            sub.execution_device = torch.device("cpu")
            sub.dtype = torch.bfloat16
            with torch.inference_mode():
                zb, pb, _exb = sub.forward(toks_a)
            self.assertEqual(sub_calls[0], 11)
            self.assertEqual(zb.dtype, torch.bfloat16)
            self.assertEqual(pb.dtype, torch.bfloat16)
            sub.dtype = torch.float32

            # (g) Changed ckpt_stat4 -> MISS
            orig_stat4 = h._ckpt_stat4
            h._ckpt_stat4 = (orig_stat4[0] + 1, orig_stat4[1], orig_stat4[2], orig_stat4[3])
            with torch.inference_mode():
                sub.forward(toks_a)
            self.assertEqual(sub_calls[0], 12)
            h._ckpt_stat4 = orig_stat4

            # (h) Safe bypass: CUDA input tensor (0 D2H), unhashable custom object, > 128 MiB tensor
            class _NoD2HCudaTensor:
                is_cuda = True
                ndim = 3
                shape = (1, 4, 16)
                dtype = torch.float32
                device = torch.device("cuda", 0)

                def to(self, *args, **kwargs):
                    dev = kwargs.get("device", args[0] if args else None)
                    if str(dev).startswith("cpu"):
                        raise AssertionError("forbidden CUDA->CPU D2H copy during sub.forward cache hash!")
                    return torch.zeros(self.shape, dtype=torch.float32)

                def contiguous(self):
                    return self

                def data_ptr(self):
                    return 0

            with torch.inference_mode():
                sub.forward({"prompt": "cuda", "cuda_t": _NoD2HCudaTensor()})
                sub.forward({"prompt": "cuda", "cuda_t": _NoD2HCudaTensor()})
            self.assertEqual(sub_calls[0], 14)
            with torch.inference_mode():
                sub.forward({"prompt": "obj", "x": object()})
                sub.forward({"prompt": "obj", "x": object()})
            self.assertEqual(sub_calls[0], 16)
            with mock.patch.object(_hl, "_VISION_CACHE_MAX_INPUT_BYTES", 64):
                big_in = torch.zeros((32,), dtype=torch.float32)
                with torch.inference_mode():
                    sub.forward({"prompt": "big", "t": big_in})
                    sub.forward({"prompt": "big", "t": big_in})
            self.assertEqual(sub_calls[0], 18)

            # (i) proxy.forward() calling wrapped.build_image_inputs does NOT call _load_deferred_vision eagerly
            bii_ld_calls = [0]
            def _bii_spy():
                bii_ld_calls[0] += 1
            for fv_cell, name in zip(proxy.forward.__code__.co_freevars, proxy.forward.__closure__ or ()):
                if fv_cell == "_load_deferred_vision":
                    name.cell_contents = _bii_spy
            with torch.inference_mode():
                proxy(torch.tensor([[1, 2, 3, 4]], dtype=torch.int32), embeds_info=[{"type": "image", "index": 1, "size": 2, "extra": {}}])
            self.assertEqual(bii_ld_calls[0], 0, "proxy.forward must not call _load_deferred_vision before build_image_inputs")

            # (j) Direct holder.encode() with CUDA inputs_embeds_dev simply bypasses cache cleanly (0 D2H during hash)
            cuda_emb = _NoD2HCudaTensor()
            hh = __import__("hashlib").blake2b(digest_size=_hl._CACHE_DIGEST_BYTES)
            self.assertFalse(_hl._hash_value_into(hh, cuda_emb, torch, max_tensor_bytes=1024))
            cuda_emb.to = lambda *a, **kw: torch.zeros((1, 4, 16), dtype=torch.float32)
            enc_before = lib.encode_calls
            h.encode(inputs_embeds_dev=cuda_emb, torch_mod=torch)
            h.encode(inputs_embeds_dev=cuda_emb, torch_mod=torch)
            self.assertEqual(lib.encode_calls, enc_before + 2)
            h.close()

    def test_vision_cache_positional_dev_dual_sub_gemma4_infmode_and_bounds(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeClipLib()
            clip, h = _make_fake_clip_graph(lib, real_path=tmp.name, stat4=stat4)
            proxy = clip.cond_stage_model.qwen3.transformer
            orig_tr = proxy._wrapped_box[0]
            ld_calls = [0]
            def _vis_spy_ld():
                ld_calls[0] += 1
            for fv_name, fv_cell in zip(proxy.preprocess_embed.__code__.co_freevars, proxy.preprocess_embed.__closure__ or ()):
                if fv_name == "_ld":
                    fv_cell.cell_contents = _vis_spy_ld

            # (1) Positional vs keyword device hit same key + skip _load_deferred_vision on hit
            img = torch.ones((1, 4, 4, 3), dtype=torch.float32)
            with mock.patch.object(_ca, "_read_small_aux_tensors", return_value=({}, {})):
                with torch.inference_mode():
                    t1, e1 = proxy.preprocess_embed({"type": "image", "data": img}, torch.device("cpu"))
                    e1["deepstack"].append(None)  # Mutating returned container must not pollute cache
                    t2, e2 = proxy.preprocess_embed({"type": "image", "data": img}, device=torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 1)
            self.assertEqual(ld_calls[0], 1, "_vision_cache hit must skip _load_deferred_vision")
            self.assertEqual(len(e2["deepstack"]), 1)
            self.assertTrue(torch.equal(t1, t2))

            # (2) Dual submodules with same wrapped class do not collide
            k0, _ = h.compute_vision_cache_key(orig_tr, 0, ({"type": "image", "data": img},), {}, torch)
            k1, _ = h.compute_vision_cache_key(orig_tr, 1, ({"type": "image", "data": img},), {}, torch)
            self.assertNotEqual(k0, k1)

            # (3) Sensitivity: extra metadata, 1-pixel change, minimax_video_block, mask
            proxy.preprocess_embed({"type": "image", "data": img, "max_soft_tokens": 64}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 2)
            img2 = img.clone()
            img2[0, 0, 0, 0] = 2.0
            proxy.preprocess_embed({"type": "image", "data": img2}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 3)
            proxy.preprocess_embed({"type": "minimax_video_block", "data": img}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 4)
            proxy.preprocess_embed({"type": "minimax_video_block", "data": img}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 4)
            m_a = torch.ones((1, 4, 4), dtype=torch.float32)
            m_b = torch.zeros((1, 4, 4), dtype=torch.float32)
            proxy.preprocess_embed({"type": "image", "data": img, "mask": m_a}, torch.device("cpu"))
            proxy.preprocess_embed({"type": "image", "data": img, "mask": m_b}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 6)

            # (4) Gemma4 embed.pop("data") still hits on Run 2 with fresh dict
            orig_tr.gemma4_pop = True
            img3 = torch.full((1, 4, 4, 3), 5.0, dtype=torch.float32)
            proxy.preprocess_embed({"type": "image", "data": img3}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 7)
            proxy.preprocess_embed({"type": "image", "data": img3.clone()}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 7)

            # (5) Unhashable object, CUDA input tensor, and > 128 MiB input bypass safely
            proxy.preprocess_embed({"type": "image", "data": img, "custom": object()}, torch.device("cpu"))
            self.assertEqual(orig_tr.pre_calls, 8)
            class _NoD2HVisCuda:
                is_cuda = True
                def to(self, *_a, **_kw):
                    raise AssertionError("forbidden D2H in vision cache key")
            self.assertIsNone(h.compute_vision_cache_key(orig_tr, 0, ({"type": "image", "data": _NoD2HVisCuda()},), {}, torch))
            self.assertEqual(_hl._VISION_CACHE_MAX_INPUT_BYTES, 128 * 1024 * 1024)
            with mock.patch.object(_hl, "_VISION_CACHE_MAX_INPUT_BYTES", 32):
                self.assertIsNone(h.compute_vision_cache_key(orig_tr, 0, ({"type": "image", "data": img},), {}, torch))

            # (6) 16-entry LRU cap eviction
            h.clear_caches()
            for idx in range(20):
                h.store_vision_cache(("v", idx), torch.full((4,), float(idx)), torch)
            self.assertLessEqual(len(h._vision_cache), _hl._VISION_CACHE_MAX_ENTRIES)
            self.assertNotIn(("v", 0), h._vision_cache)
            self.assertIn(("v", 19), h._vision_cache)

            # (7) Output > 64 MiB skipped
            big_k = ("big",)
            big_val = torch.empty((17 * 1024 * 1024,), dtype=torch.float32)
            h.store_vision_cache(big_k, big_val, torch)
            self.assertNotIn(big_k, h._vision_cache)
            h.close()

    def test_mutation_m4_hash_framing_pos_dev_and_registry(self):
        # (a) Behavioral mutation: dropping bool branch in _hash_value_into makes True and 1 collide
        def _digest(fn, v):
            hh = __import__("hashlib").blake2b(digest_size=_hl._CACHE_DIGEST_BYTES)
            self.assertTrue(fn(hh, v, torch, max_tensor_bytes=1024))
            return hh.digest()

        self.assertEqual(len({_digest(_hl._hash_value_into, v) for v in (True, 1, 1.0, "1")}), 4)
        mut_hash = _compile_mutated_fn(
            _hl._hash_value_into,
            '    if isinstance(val, bool):\n        h.update(b"B1" if val else b"B0")\n        return True\n    if isinstance(val, int):\n        raw = str(val).encode("ascii")',
            '    if isinstance(val, int):\n        raw = str(int(val)).encode("ascii")',
        )
        with self.assertRaises(AssertionError):
            self.assertNotEqual(_digest(mut_hash, True), _digest(mut_hash, 1))

        # (b) Behavioral mutation: skipping positional device strip (args[2:] -> args[1:]) diverges pos vs kw keys
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            _c, h = _make_fake_clip_graph(_FakeClipLib(), real_path=tmp.name, stat4=stat4)
            img = torch.ones((1, 2, 2, 3), dtype=torch.float32)
            kp_pos = h.compute_vision_cache_key(object(), 0, ({"type": "image", "data": img}, "cpu"), {}, torch)
            kp_kw = h.compute_vision_cache_key(object(), 0, ({"type": "image", "data": img},), {"device": "cpu"}, torch)
            self.assertEqual(kp_pos[0], kp_kw[0])
            mut_vkey = _compile_mutated_fn(
                _hl._FastClipHandleHolder.compute_vision_cache_key,
                "extra_args = args[2:] if len(args) > 2 else ()",
                "extra_args = args[1:] if len(args) > 1 else ()",
            )
            mk_pos = mut_vkey(h, object(), 0, ({"type": "image", "data": img}, "cpu"), {}, torch)
            mk_kw = mut_vkey(h, object(), 0, ({"type": "image", "data": img},), {"device": "cpu"}, torch)
            with self.assertRaises(AssertionError):
                self.assertEqual(mk_pos[0], mk_kw[0])
            h.close()

        # (c) Registry & single-source L1 helpers
        self.assertIn("_CLIP_CACHE", _creg.CACHE_REGISTRY.registered_symbol_names())
        self.assertIs(_qf_fac.loaded_internal_submodule("clip.node", "qf_internal.nodes"), _cn)
        self.assertTrue(_hd._is_quantfunc_patcher(SimpleNamespace(_qf_clip_holder=object())))
        self.assertTrue(_hd._is_quantfunc_patcher(SimpleNamespace(_engine=lambda: None)))
        self.assertTrue(_hd._is_quantfunc_patcher(SimpleNamespace(model=SimpleNamespace(_qf=object()))))
        self.assertFalse(_hd._is_quantfunc_patcher(SimpleNamespace(model=SimpleNamespace())))
        cb_ok = [0]
        _hd._run_holder_post_unload_cb(SimpleNamespace(_post_unload_cb=lambda: cb_ok.__setitem__(0, 1)))
        self.assertEqual(cb_ok[0], 1)


class TestAimdoInterop(unittest.TestCase):
    def test_sync_host_reserved_vram_full_matrix_zero_reentry_and_fail_clean(self):
        env_mb = _cs._ENV_HOST_RESERVED_VRAM_MB
        env_ex = _cs._ENV_HOST_RESERVED_VRAM_EXPLICIT
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_mb, None)
            os.environ.pop(env_ex, None)
            cmm = SimpleNamespace(extra_reserved_memory=lambda: 600 << 20)
            cli = SimpleNamespace(args=SimpleNamespace(reserve_vram=None))
            with mock.patch.dict(sys.modules, {"comfy.model_management": cmm, "comfy.cli_args": cli}):
                self.assertTrue(_cb._sync_host_reserved_vram_env())
                self.assertEqual(os.environ[env_mb], "600")
                self.assertEqual(os.environ[env_ex], "0")
                # Reentry preserves existing values and returns False
                self.assertFalse(_cb._sync_host_reserved_vram_env())

            # --reserve-vram 0 -> EXPLICIT="1"
            os.environ.pop(env_mb, None)
            os.environ.pop(env_ex, None)
            cmm0 = SimpleNamespace(extra_reserved_memory=lambda: 0)
            cli0 = SimpleNamespace(args=SimpleNamespace(reserve_vram=0))
            with mock.patch.dict(sys.modules, {"comfy.model_management": cmm0, "comfy.cli_args": cli0}):
                self.assertTrue(_cb._sync_host_reserved_vram_env())
                self.assertEqual(os.environ[env_mb], "0")
                self.assertEqual(os.environ[env_ex], "1")

            # --reserve-vram 2.0 -> EXPLICIT="1"
            os.environ.pop(env_mb, None)
            os.environ.pop(env_ex, None)
            cmm2 = SimpleNamespace(extra_reserved_memory=lambda: 2048 << 20)
            cli2 = SimpleNamespace(args=SimpleNamespace(reserve_vram=2.0))
            with mock.patch.dict(sys.modules, {"comfy.model_management": cmm2, "comfy.cli_args": cli2}):
                self.assertTrue(_cb._sync_host_reserved_vram_env())
                self.assertEqual(os.environ[env_mb], "2048")
                self.assertEqual(os.environ[env_ex], "1")

            # Failure clears stale EXPLICIT
            os.environ.pop(env_mb, None)
            os.environ[env_ex] = "1"
            cmm_nan = SimpleNamespace(extra_reserved_memory=lambda: float("nan"))
            with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_nan}):
                self.assertFalse(_cb._sync_host_reserved_vram_env())
                self.assertNotIn(env_ex, os.environ)

    def test_zero_torch_planned_delta_patch_skip_and_pins_required_matrix(self):
        # Test QFModelPatcher zero-Torch skips super().load/partially_load/partially_unload and keeps planned_delta
        mp, _cutils = _make_comfy_mp_stub()
        with _patch_comfy(model_patcher=mp):
            class _FakeEng:
                xfm = 1
                vram_budget_bytes = 0
                def ensure(self):
                    return self
                def resident_vram_bytes(self):
                    return 0
                def cold_vram_need_bytes(self):
                    return SimpleNamespace(bytes=8 << 30, effective_model_bytes=lambda *_a, **_kw: 8 << 30)
                def unload_vram(self, _req):
                    return 0
                def end_session_if_open(self):
                    return (False, True)

            mdl = SimpleNamespace(
                _qf=_FakeEng(),
                model_loaded_weight_memory=0,
                current_weight_patches_uuid="uuid-0",
                _qf_evicted_since_last_session=True,
                _qf_pending_warm_bytes=0,
            )
            _qfp_cls = type("_TestQFMP", (_le.QFModelPatcher.__bases__[0],), {})
            p = _le.QFModelPatcher.__new__(_le.QFModelPatcher)
            mp.ModelPatcher.__init__(p, mdl, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=0)
            patch_calls = [0]
            p.patch_model = lambda **kw: patch_calls.__setitem__(0, patch_calls[0] + 1)
            with mock.patch.object(p, "_torch_model_size", return_value=0), \
                 mock.patch.object(mp.ModelPatcher, "partially_load", create=True) as m_pl, \
                 mock.patch.object(mp.ModelPatcher, "partially_unload", create=True) as m_pu, \
                 mock.patch.object(p.__class__.__bases__[0], "partially_load", return_value=0, create=True) as mb_pl, \
                 mock.patch.object(p.__class__.__bases__[0], "partially_unload", return_value=0, create=True) as mb_pu, \
                 mock.patch.object(p.__class__.__bases__[0], "load", create=True) as mb_ld:
                delta = p.partially_load(torch.device("cpu"), extra_memory=4 << 30)
                self.assertEqual(delta, 4 << 30)
                self.assertEqual(mdl._qf_pending_warm_bytes, 4 << 30)
                self.assertEqual(mb_pl.call_count, 0)
                self.assertEqual(mb_ld.call_count, 0)
                self.assertEqual(patch_calls[0], 0, "unchanged uuid + empty object_patches must skip patch_model")
                # uuid_changed triggers patch_model(load_weights=False)
                mdl.current_weight_patches_uuid = "uuid-1"
                p.partially_load(torch.device("cpu"), extra_memory=2 << 30)
                self.assertEqual(patch_calls[0], 1)
                # non-empty object_patches triggers patch_model(load_weights=False) even with matching uuid
                p.patches_uuid = "uuid-1"
                p.object_patches = {"k": object()}
                p.partially_load(torch.device("cpu"), extra_memory=1 << 30)
                self.assertEqual(patch_calls[0], 2)
                self.assertEqual(p.partially_unload(torch.device("cpu"), memory_to_free=1024), 1024)
                self.assertEqual(mb_pu.call_count, 0)
                del m_pl, m_pu, _qfp_cls

        # _QuantFuncNativeVaePatcher zero-Torch load / partially_load / partially_unload skips super()
        fake_mm_vae_mod = SimpleNamespace(MiniMaxH3VideoVAE=type("_DummyH3Vae", (nn.Module,), {}))
        class _StubComfyBaseVAE:
            def __init__(self, sd=None, device=None, dtype=None, metadata=None, **kw):
                self.first_stage_model = sd
                self.device = device
                self.vae_dtype = dtype
                self.patcher = None
        with _patch_comfy(model_patcher=mp, sd=SimpleNamespace(VAE=_StubComfyBaseVAE), model_management=SimpleNamespace(intermediate_device=lambda: torch.device("cpu"), vae_offload_device=lambda: torch.device("cpu"), archive_model_dtypes=lambda _m: None)), \
             mock.patch.dict(sys.modules, {"comfy.ldm": SimpleNamespace(), "comfy.ldm.minimax": SimpleNamespace(), "comfy.ldm.minimax.vae": fake_mm_vae_mod}):
            _h3v._h3a._COMFY_CLASSES_CACHE = None
            _nv_36l_cls, nv_vae_cls = _h3v._get_comfy_vae_classes()
            nv_eng = SimpleNamespace(vae=1, resident_vram_bytes=lambda: 0, unload_vram=lambda _r: 512)
            nv_mdl = SimpleNamespace(
                _qf=nv_eng,
                _qf_is_native_vae=True,
                model_loaded_weight_memory=0,
                vae_ratio=8,
                vae_ratio_t=4,
                latent_channels=16,
                out_channels=3,
                memory_required=lambda *_a, **_kw: 0,
                parameters=lambda: iter(()),
                eval=lambda: nv_mdl,
            )
            nv_vae_obj = nv_vae_cls(nv_mdl, device=torch.device("cpu"), vae_dtype=torch.float32)
            nv_p = nv_vae_obj.patcher
            with mock.patch.object(nv_p, "_torch_model_size", return_value=0), \
                 mock.patch.object(mp.ModelPatcher, "partially_load", create=True) as nv_super_pl:
                nv_p.load(device_to=torch.device("cpu"))
                nv_p.partially_load(torch.device("cpu"), extra_memory=4096)
                self.assertEqual(nv_super_pl.call_count, 0)
                self.assertGreaterEqual(nv_p.partially_unload(torch.device("cpu"), memory_to_free=1024), 512)
                self.assertEqual(nv_p.super_pu_calls, 0)

        # pins_required deduction (positional AND keyword, cuda == cuda:0, dedup nested)
        seen_pins: list[int] = []
        def _orig_fm_pos(memory_required, device, keep_loaded=(), free_all=False, pins_required=0):
            seen_pins.append(pins_required)
        qf_14g_cuda = SimpleNamespace(
            _qf_clip_holder=object(),
            load_device=torch.device("cuda"),
            model_size=lambda: 14 << 30,
            is_dynamic=lambda: False,
        )
        stock_3g_cuda0 = SimpleNamespace(
            load_device=torch.device("cuda", 0),
            model_size=lambda: 3 << 30,
            is_dynamic=lambda: False,
        )
        mm_stub = SimpleNamespace(
            free_memory=_orig_fm_pos,
            soft_empty_cache=lambda *_a, **_kw: None,
            unload_all_models=lambda *_a, **_kw: None,
            get_free_memory=lambda _d: 100 << 30,
            load_models_gpu=lambda models, *_a, **_kw: (
                mm_stub.free_memory(1 << 30, torch.device("cuda", 0), (), False, 17 << 30),
                mm_stub.free_memory(1 << 30, torch.device("cuda", 0), pins_required=10 << 30),
            ),
        )
        with _patch_comfy(model_management=mm_stub):
            _util._install_vram_lifecycle_hooks()
            mm_stub.load_models_gpu([qf_14g_cuda, stock_3g_cuda0, qf_14g_cuda])
        self.assertEqual(seen_pins, [3 << 30, 0])

    def test_shared_cast_reclaim_aimdo_only_when_enabled_and_short(self):
        events: list[str] = []
        class _HashStream:
            def synchronize(self):
                events.append("s_sync")
        s1 = _HashStream()
        buf = SimpleNamespace(numel=lambda: 1024, element_size=lambda: 1)
        cmm = SimpleNamespace(
            aimdo_enabled=True,
            STREAM_CAST_BUFFERS={},
            STREAM_AIMDO_CAST_BUFFERS={s1: buf},
            LARGEST_AIMDO_CASTED_WEIGHT=("x", 1024),
            synchronize=lambda: events.append("cmm_sync"),
            soft_empty_cache=lambda: events.append("soft"),
        )
        # stream_cast_buffers must NOT touch STREAM_AIMDO_CAST_BUFFERS
        self.assertEqual(_hd.release_comfy_stream_cast_buffers(cmm, torch), 0)
        self.assertEqual(len(cmm.STREAM_AIMDO_CAST_BUFFERS), 1)
        # aimdo disabled -> untouched
        cmm.aimdo_enabled = False
        self.assertEqual(_hd.release_comfy_aimdo_cast_buffers(cmm, torch), 0)
        self.assertEqual(len(cmm.STREAM_AIMDO_CAST_BUFFERS), 1)
        # aimdo enabled -> sync before clear
        cmm.aimdo_enabled = True
        with _patch_comfy(memory_management=SimpleNamespace(aimdo_enabled=True)):
            freed = _hd.release_comfy_aimdo_cast_buffers(cmm, torch, flush_cache=True, use_soft_empty_cache=True)
        self.assertEqual(freed, 1024)
        self.assertEqual(cmm.STREAM_AIMDO_CAST_BUFFERS, {})
        self.assertEqual(cmm.LARGEST_AIMDO_CASTED_WEIGHT, (None, 0))
        self.assertLess(events.index("s_sync"), events.index("soft"))

        # Integration test: reclaim_comfy_vram_for_stage clears STREAM_AIMDO_CAST_BUFFERS ONLY when
        # aimdo_enabled=True, phys_free < needed, and stream is not capturing
        def _run_reclaim(*, aimdo_on: bool, free_b: int, capturing: bool) -> int:
            cmm_r = SimpleNamespace(
                aimdo_enabled=aimdo_on,
                STREAM_CAST_BUFFERS={},
                STREAM_AIMDO_CAST_BUFFERS={s1: buf},
                LARGEST_AIMDO_CASTED_WEIGHT=("x", 1024),
                synchronize=lambda: None,
                soft_empty_cache=lambda: None,
                current_loaded_models=[],
            )
            with _patch_comfy(model_management=cmm_r, memory_management=SimpleNamespace(aimdo_enabled=aimdo_on)), \
                 mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
                 mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing), \
                 mock.patch.object(torch.cuda, "memory_reserved", return_value=0), \
                 mock.patch.object(torch.cuda, "memory_allocated", return_value=0), \
                 mock.patch.object(torch.cuda, "empty_cache"), \
                 mock.patch.object(torch.cuda, "device", side_effect=lambda _d: contextlib.nullcontext()), \
                 mock.patch.object(_hd, "_cuda_mem_get_info", return_value=(free_b, 24 << 30)):
                _hd.reclaim_comfy_vram_for_stage(4 << 30, torch.device("cuda", 0))
            return len(cmm_r.STREAM_AIMDO_CAST_BUFFERS)

        self.assertEqual(_run_reclaim(aimdo_on=False, free_b=1 << 30, capturing=False), 1)
        self.assertEqual(_run_reclaim(aimdo_on=True, free_b=8 << 30, capturing=False), 1)
        self.assertEqual(_run_reclaim(aimdo_on=True, free_b=1 << 30, capturing=True), 1)
        self.assertEqual(_run_reclaim(aimdo_on=True, free_b=1 << 30, capturing=False), 0)

    def test_load_text_encoder_state_dicts_signature_compat(self):
        for fn in (
            lambda state_dicts, embedding_directory, clip_type, model_options: SimpleNamespace(ok=4),
            lambda state_dicts, embedding_directory, clip_type, model_options, disable_dynamic=False: SimpleNamespace(ok=5),
            lambda state_dicts, embedding_directory, clip_type, model_options, disable_dynamic=False, tokenizer_data=None: SimpleNamespace(ok=6),
            lambda **kw: SimpleNamespace(ok="kw"),
        ):
            csd = SimpleNamespace(CLIPType=SimpleNamespace(QWEN_IMAGE=1), load_text_encoder_state_dicts=fn)
            cmm = SimpleNamespace()
            cops = SimpleNamespace()
            with _patch_comfy(sd=csd, model_management=cmm, ops=cops), \
                 mock.patch.object(_ca, "_read_small_aux_tensors", return_value=({}, {})), \
                 mock.patch.object(_ca, "_resolve_aux_target_dtype", return_value=torch.float32), \
                 mock.patch.object(_ca, "_attach_fast_clip_adapters", side_effect=lambda c, *a, **kw: c), \
                 mock.patch.object(_ca, "_build_skeleton_ops", return_value=cops):
                h = SimpleNamespace(unload_after_encode=True)
                out = _ca._build_native_fast_clip(
                    real_path="/tmp/fake.safetensors",
                    hdr_info={"resolved_type": "qwen_image", "tensors": {}},
                    holder=h,
                    embedding_directory=None,
                    device_id=0,
                )
                self.assertTrue(hasattr(out, "ok"))

    def test_mutation_m5_aimdo_pins_explicit_and_sig(self):
        # (a) Behavioral mutation: dropping _clear_explicit() on invalid return leaks stale EXPLICIT="1"
        with mock.patch.dict(os.environ, {_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT: "1"}, clear=False):
            os.environ.pop(_cs._ENV_HOST_RESERVED_VRAM_MB, None)
            with mock.patch.dict(sys.modules, {"comfy.model_management": SimpleNamespace(extra_reserved_memory=lambda: -1)}):
                self.assertFalse(_cb._sync_host_reserved_vram_env())
            self.assertNotIn(_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT, os.environ)
        mut_sync = _compile_mutated_fn(
            _cb._sync_host_reserved_vram_env,
            "    if raw < 0:\n        _clear_explicit()\n        return False",
            "    if raw < 0:\n        return False",
        )
        with mock.patch.dict(os.environ, {_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT: "1"}, clear=False):
            os.environ.pop(_cs._ENV_HOST_RESERVED_VRAM_MB, None)
            with mock.patch.dict(sys.modules, {"comfy.model_management": SimpleNamespace(extra_reserved_memory=lambda: -1)}):
                self.assertFalse(mut_sync())
            with self.assertRaises(AssertionError):
                self.assertNotIn(_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT, os.environ)

        # (b) Behavioral mutation: dropping require_aimdo gate clears STREAM_AIMDO_CAST_BUFFERS when aimdo disabled
        buf = SimpleNamespace(numel=lambda: 64, element_size=lambda: 1)
        cmm_dis = SimpleNamespace(
            aimdo_enabled=False,
            STREAM_AIMDO_CAST_BUFFERS={None: buf},
            LARGEST_AIMDO_CASTED_WEIGHT=("x", 64),
        )
        mut_rel = _compile_mutated_fn(
            _hd._release_comfy_cast_buffer_map,
            "    if require_aimdo and not _is_aimdo_enabled(eff_cmm):\n        return 0, False",
            "    if False:\n        return 0, False",
        )
        mut_rel(cmm_dis, torch, map_attr="STREAM_AIMDO_CAST_BUFFERS", largest_attr="LARGEST_AIMDO_CASTED_WEIGHT", require_aimdo=True)
        with self.assertRaises(AssertionError):
            self.assertEqual(len(cmm_dis.STREAM_AIMDO_CAST_BUFFERS), 1)


class TestC_P0_3_And_P1(unittest.TestCase):
    def test_ltx_ref_audio_recovery_fail_closed_and_clear(self):
        # (1) unload_sync QF_OK clears _audio_reference; (2) unload_sync error stays fail-closed
        m = _ltx.QFLTXAVModel.__new__(_ltx.QFLTXAVModel)
        m._audio_reference = ("tok",)
        m._audio_reference_bound = False
        m._audio_reference_begin_failed = True
        eng = SimpleNamespace(
            current_session=None,
            reference_audio_pending=lambda: True,
            end_session_if_open=lambda: (False, True),
            unload_sync=lambda: (_ for _ in ()).throw(RuntimeError("busy")),
            unload_vram=lambda _r: 0,
        )
        m._qf = eng
        m._recover_after_error(RuntimeError("begin boom"), session_begin_failed=True)
        self.assertIsNotNone(m._audio_reference, "failed unload_sync must remain fail-closed")

        cleared = [False]
        def _ok_sync():
            cleared[0] = True
            return qf_capi.QF_OK
        eng.unload_sync = _ok_sync
        eng.reference_audio_pending = lambda: not cleared[0]
        m._recover_after_error(RuntimeError("begin boom 2"), session_begin_failed=True)
        self.assertIsNone(m._audio_reference)
        self.assertFalse(m._audio_reference_begin_failed)

        # (3) QFLazyEngine.unload_sync returns QF_OK when _real is None
        le = _le.QFLazyEngine.__new__(_le.QFLazyEngine)
        le._real = None
        self.assertEqual(le.unload_sync(), qf_capi.QF_OK)

    def test_p1_1_free_zero_d2h_order_cached_clip_and_drain_order(self):
        order: list[str] = []
        lib = _FakeClipLib()
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            c, h = _make_fake_clip_graph(lib, real_path=tmp.name, stat4=stat4)
            cb_calls = [0]
            h._post_unload_cb = lambda: cb_calls.__setitem__(0, cb_calls[0] + 1)
            _cn._CLIP_CACHE.clear()
            _cn._CLIP_CACHE[("only_cached",)] = c
            _h3v._h3a._ORTHO_CACHE["k"] = "v"
            _h3v._h3a._ROPE_LUT_CACHE["k"] = "v"
            mm_stub = SimpleNamespace(
                current_loaded_models=[],
                unload_all_models=lambda: order.append("orig_unload_all"),
                free_memory=lambda *_a, **_kw: None,
                soft_empty_cache=lambda: order.append("orig_soft"),
            )
            with _patch_comfy(model_management=mm_stub), \
                 mock.patch.object(_util, "_active_cuda_device_indices", return_value=[0]), \
                 mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "device", side_effect=lambda _d: contextlib.nullcontext()), \
                 mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: order.append("empty_cache")), \
                 mock.patch("qf_internal.runtime_policy._engine_facade._drain_deferred_raw_c_destroys", side_effect=lambda: order.append("drain")):
                _util._install_vram_lifecycle_hooks()
                mm_stub.unload_all_models()
                self.assertEqual(lib.unload_vram_calls, 0)
                self.assertEqual(lib.destroy_calls, 1)
                self.assertGreaterEqual(cb_calls[0], 1)
                self.assertEqual(len(_cn._CLIP_CACHE), 0)
                self.assertEqual(len(_h3v._h3a._ORTHO_CACHE), 0)
                self.assertEqual(len(_h3v._h3a._ROPE_LUT_CACHE), 0)
                self.assertLess(order.index("drain"), order.index("empty_cache"))

                order.clear()
                mm_stub.soft_empty_cache()
                self.assertLess(order.index("drain"), order.index("orig_soft"))

                # connected_only drains before _flush_active_cuda_caches
                order.clear()
                conn_h = SimpleNamespace(unload_vram=lambda *_a, **_kw: 0, resident_vram_bytes=lambda **_kw: 0)
                with mock.patch.object(_uln, "_collect_connected_targets", return_value=([], [conn_h])), \
                     mock.patch.object(_uln, "_flush_active_cuda_caches", side_effect=lambda _mm: order.append("flush")):
                    _uln.unload_quantfunc_vram(mode="offload_to_ram", target="connected_only")
                self.assertLess(order.index("drain"), order.index("flush"))

                # offload_to_ram does NOT double-call unload_vram on a cached FastCLIP holder
                lib_o = _FakeClipLib()
                c_o, h_o = _make_fake_clip_graph(lib_o, real_path=tmp.name, stat4=stat4)
                c_o._qf_fast_clip_holder = h_o
                _cn._CLIP_CACHE[("cached_o",)] = c_o
                prov = SimpleNamespace(kind="clip", name="qf_fast_clip.clip_holders", list_handles=lambda: [h_o])
                with mock.patch.object(_creg.CACHE_REGISTRY, "list_handle_providers", return_value=[prov]), \
                     mock.patch.object(_creg.CACHE_REGISTRY, "offload_all_vram", return_value=0), \
                     mock.patch.object(_uln, "_flush_active_cuda_caches"):
                    _uln.unload_quantfunc_vram(mode="offload_to_ram", target="all")
                self.assertEqual(lib_o.unload_vram_calls, 0, "cached FastCLIP holder must not be unloaded twice")
                _cn._CLIP_CACHE.clear()
                h_o.close()

                # reclaim_untracked_native_vram skips already-offloaded (resident == 0) handles across clip/vae/xfm
                zero_calls = [0]
                def _make_zero_h():
                    return SimpleNamespace(
                        device_id=0,
                        current_session=None,
                        resident_vram_bytes=lambda *, non_blocking=False: 0,
                        unload_vram=lambda *_a, **_kw: (zero_calls.__setitem__(0, zero_calls[0] + 1), 0)[1],
                    )
                with mock.patch.object(_uln, "_loaded_submodule", return_value=SimpleNamespace(live_clip_holders=lambda: [_make_zero_h()])), \
                     mock.patch.object(_hd, "live_vae_handles", return_value=[_make_zero_h()]), \
                     mock.patch.object(_hd, "live_xfm_handles", return_value=[_make_zero_h()]), \
                     _patch_comfy(model_management=SimpleNamespace(get_free_memory=lambda _d: 0)):
                    self.assertEqual(_uln.reclaim_untracked_native_vram(torch.device("cuda", 0), 1 << 20), 0)
                self.assertEqual(zero_calls[0], 0, "reclaim_untracked_native_vram must skip 0-byte handles")

    def test_p1_2_detector_dict_cuda_evicted_cpu_preserved(self):
        with _det._DETECTOR_CACHE_LOCK:
            _det._DETECTOR_CACHE.clear()
            _det._DETECTOR_CACHE["c1"] = {"using_cuda": True}
            _det._DETECTOR_CACHE["c2"] = {"using_cuda": False, "session": SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"])}
            _det._DETECTOR_CACHE["cpu_cuda_key"] = {"using_cuda": False, "active_provider": "CPUExecutionProvider"}
            _det._DETECTOR_CACHE["yunet"] = {"kind": "cv2_yunet"}
        removed = _det._offload_face_detector_cuda_cache()
        self.assertEqual(removed, 2)
        self.assertEqual(sorted(_det._DETECTOR_CACHE.keys()), ["cpu_cuda_key", "yunet"])
        with _det._DETECTOR_CACHE_LOCK:
            _det._DETECTOR_CACHE.clear()

    def test_p1_3_reset_cond_state_kf_keep_and_begin_ref_latents(self):
        # QFImageSessionModel clears _begin_ref_latents
        img_m = _sxm.QFImageSessionModel.__new__(_sxm.QFImageSessionModel)
        img_m._begin_ref_latents = [1, 2]
        img_m._reset_run_cond_state()
        self.assertIsNone(img_m._begin_ref_latents)

        # h3 _kf_keep cleared on exception before _open_native_session
        h3m = _h3m.QFH3Model.__new__(_h3m.QFH3Model)
        h3m._qf = SimpleNamespace(lib=None)
        h3m._num_steps = 1
        h3m._max_ctx_seq = 1
        h3m._num_frames = 5
        h3m._fps = 24.0
        h3m._sample_sigmas = [1.0]
        h3m.model_sampling = SimpleNamespace(shift=1.0, audio_shift=1.0)
        h3m.residency_opts = lambda: {}
        h3m.latent_format = SimpleNamespace(spacial_downscale_ratio=8)
        bad_lat = SimpleNamespace(
            is_cuda=False,
            ndim=5,
            shape=(1, 16, 1, 2, 2),
            dtype=torch.float32,
            contiguous=lambda: bad_lat,
            data_ptr=lambda: (_ for _ in ()).throw(RuntimeError("oom")),
            to=lambda _d: (_ for _ in ()).throw(RuntimeError("oom")),
        )
        h3m._bound_payload = None
        h3m._frozen_av_template = None
        h3m._run_audio_cond_noise_aug = None
        h3m._run_video_cond_noise_aug = None
        h3m._run_seen_audio_split = False
        with self.assertRaisesRegex(RuntimeError, "oom"):
            h3m._begin(
                torch.zeros(1, 4, 2, 2, 2),
                torch.zeros(1, 4, 2),
                torch.zeros(1, 2, 4),
                {"keyframes": [{"latent": bad_lat}]},
            )
        self.assertEqual(h3m._kf_keep, [])

        # h3_image _kf_keep cleared on exception before session open
        h3im = _h3im.QFH3ImageModel.__new__(_h3im.QFH3ImageModel)
        h3im._qf = SimpleNamespace(lib=None)
        h3im._max_ctx_seq = 1
        h3im._sample_sigmas = [1.0]
        h3im._bound_payload = {"refs": [{"kind": "image", "latent": bad_lat}]}
        h3im.residency_opts = lambda: {}
        h3im.latent_format = SimpleNamespace(spacial_downscale_ratio=8)
        with self.assertRaisesRegex(RuntimeError, "oom"):
            h3im._begin(torch.zeros(1, 4, 1, 2, 2), torch.zeros(1, 2, 4))
        self.assertEqual(h3im._kf_keep, [])

        # All 5 lifecycle cleanup sites:
        # (1) _recover_after_error (full reset), (2) _sampling_geometry finally (_release_run_tensor_refs ONLY, keeps scalars),
        # (3) _on_cleanup (full reset), (4) detach (full reset), (5) _apply_model_flags (full reset)
        calls = [0]
        def _bump():
            calls[0] += 1

        # (1) _recover_after_error
        sxm_m = _sxm.QFAVSessionModel.__new__(_sxm.QFAVSessionModel)
        sxm_m._qf = SimpleNamespace(end_session_if_open=lambda: (True, True), reference_audio_pending=lambda: False)
        sxm_m._reset_run_cond_state = _bump
        sxm_m._recover_after_error(RuntimeError("boom"))
        self.assertEqual(calls[0], 1)

        # (2) _sampling_geometry finally releases heavy tensor refs while preserving scalar summaries
        sg_m = _sxm.QFImageSessionModel.__new__(_sxm.QFImageSessionModel)
        sg_m._run_has_refs = True
        sg_m._run_cond_groups = 2
        sg_m._max_ctx_seq = 512
        sg_m._run_extra_cond_refs = [torch.zeros(2)]
        sg_m._run_extra_minimax_payload = {"refs": [torch.zeros(2)]}
        sg_m._begin_ref_latents = [torch.zeros(2)]
        sg_m._kf_keep = [torch.zeros(2)]
        sg_m._clear_schedule_cache = lambda: None
        sg_patcher = SimpleNamespace(model=sg_m)
        class _RaisingExec:
            class_obj = SimpleNamespace(model_patcher=sg_patcher, model_options={})
            def __call__(self, *_a, **_kw):
                raise RuntimeError("geom")
        with self.assertRaisesRegex(RuntimeError, "geom"):
            _le.QFModelPatcher._sampling_geometry(_RaisingExec())
        self.assertIsNone(sg_m._run_extra_cond_refs)
        self.assertIsNone(sg_m._run_extra_minimax_payload)
        self.assertIsNone(sg_m._begin_ref_latents)
        self.assertEqual(sg_m._kf_keep, [])
        self.assertTrue(sg_m._run_has_refs)
        self.assertEqual(sg_m._run_cond_groups, 2)
        self.assertEqual(sg_m._max_ctx_seq, 512)

        # (3) _on_cleanup
        patcher_stub = SimpleNamespace(model=SimpleNamespace(_reset_run_cond_state=_bump, _clear_schedule_cache=lambda: None))
        _le.QFModelPatcher._on_cleanup(patcher_stub)
        self.assertEqual(calls[0], 2)

        # (4) detach
        mp, _cutils = _make_comfy_mp_stub()
        with _patch_comfy(model_patcher=mp):
            det_p = _le.QFModelPatcher.__new__(_le.QFModelPatcher)
            det_p.model = SimpleNamespace(_qf=None, _reset_run_cond_state=_bump, _clear_schedule_cache=lambda: None, _release_scratch_buffers=lambda: None)
            det_p._engine = lambda: None
            det_p.detach(unpatch_all=True)
        self.assertEqual(calls[0], 3)

        # (5) _apply_model_flags via _sync_live_patchers_and_loaded_models (skips when session open)
        reset_hits = [0]
        open_p = SimpleNamespace(
            model=SimpleNamespace(_qf=SimpleNamespace(current_session=1), _reset_run_cond_state=lambda: reset_hits.__setitem__(0, reset_hits[0] + 1)),
            _engine=lambda: open_p.model._qf,
        )
        _uln._sync_live_patchers_and_loaded_models(open_p, retired=False, mm=None)
        self.assertEqual(reset_hits[0], 0)
        open_p.model._qf.current_session = None
        _uln._sync_live_patchers_and_loaded_models(open_p, retired=False, mm=None)
        self.assertEqual(reset_hits[0], 1)

    def test_p1_4_region_refine_view_del_end_for_rank_and_clone_reset(self):
        # _RankPinnedEngineView.__del__ routes via end_session_for_rank (0 raw qf_xfm_session_end)
        events: list[tuple[str, int, int]] = []
        raw_end_calls = [0]
        fake_lib = SimpleNamespace(qf_xfm_session_end=lambda _s: raw_end_calls.__setitem__(0, raw_end_calls[0] + 1))
        base_qf = SimpleNamespace(lib=fake_lib, end_session_for_rank=lambda r, s: events.append(("rank_end", r, s)))
        view = _vlm._RankPinnedEngineView(base_qf, rank=1, device_id=1)
        view.current_session = 777
        _cs._DEFERRED_RAW_C_DESTROYS.clear()
        del view
        gc.collect()
        _cs._drain_deferred_raw_c_destroys()
        self.assertEqual(events, [("rank_end", 1, 777)])
        self.assertEqual(raw_end_calls[0], 0)

        # sys.is_finalizing()=True -> strict no-op
        view_fin = _vlm._RankPinnedEngineView(base_qf, rank=2, device_id=0)
        view_fin.current_session = 999
        view_fin.__del__(_sys=SimpleNamespace(is_finalizing=lambda: True))
        self.assertEqual(len(_cs._DEFERRED_RAW_C_DESTROYS), 0)
        view_fin.current_session = None

        # Runtime execution of both RegionRefine finally blocks (r0_model & rank0_pinned_model) on exception
        rr_src = Path(_rr.__file__).read_text(encoding="utf-8")
        rr_tree = ast.parse(rr_src)
        target_tries = []
        for node in ast.walk(rr_tree):
            if isinstance(node, ast.Try) and node.finalbody:
                fin_src = "\n".join(ast.unparse(stmt) for stmt in node.finalbody)
                if "r0_qf.end_session_if_open()" in fin_src:
                    target_tries.append((node, "r0_ends"))
                elif "rp_qf.end_session_if_open()" in fin_src:
                    target_tries.append((node, "rp_ends"))
        self.assertEqual(len(target_tries), 2)
        for node, qf_var in target_tries:
            end_cnt = [0]
            drain_cnt = [0]
            m_obj = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(end_session_if_open=lambda c=end_cnt: c.__setitem__(0, c[0] + 1))))
            ns = {
                "_vlm": SimpleNamespace(_drain_rank_streams=lambda *_a, **_kw: drain_cnt.__setitem__(0, drain_cnt[0] + 1), _inner_model=lambda m: m.model),
                "torch": torch,
                "native": None,
                "did0": 0,
                "exec_did": 0,
                "rank0_shortcircuit": True,
                "r0_model": m_obj,
                "rank0_pinned_model": m_obj,
                "oom_fallback_items": [{"order_key": 0}],
                "work_items": [{"order_key": 0}],
                "completed_results": {},
                "_execute_span_inference": lambda **_kw: (_ for _ in ()).throw(RuntimeError("span boom")),
            }
            for k in ("r0_adapter", "r0_vae", "exec_model", "exec_vae", "exec_adapter", "positive", "negative", "use_v2_native", "steps_i", "denoise_f", "cfg_f", "adaptive_denoise", "deshine_f", "r_s_vae", "chunk_i", "overlap_i", "chunk_spec", "free_vram_bytes", "flow_lock_env", "anchor_lat_cache"):
                ns[k] = None
            mod_ast = ast.Module(body=[node], type_ignores=[])
            with self.assertRaisesRegex(RuntimeError, "span boom"):
                exec(compile(mod_ast, f"<rr_finally:{qf_var}>", "exec"), ns)
            self.assertEqual(drain_cnt[0], 1)
            self.assertEqual(end_cnt[0], 1)

        # Without end_session_for_rank -> routes to raw qf_xfm_session_end deferred queue
        base_raw = SimpleNamespace(lib=fake_lib)
        view2 = _vlm._RankPinnedEngineView(base_raw, rank=0, device_id=0)
        view2.current_session = 888
        del view2
        gc.collect()
        _cs._drain_deferred_raw_c_destroys()
        self.assertEqual(raw_end_calls[0], 1)

        # clone_for_rank resets _SCRATCH_ATTRS / _begin_ref_latents / _audio_reference*
        adapter = _vlm.Image2DRefineAdapter()
        inner = SimpleNamespace(
            _SCRATCH_ATTRS=("_out", "_out_video", "_out_audio"),
            _out="stale",
            _out_video="stale",
            _out_audio="stale",
            _qf_needs_begin=False,
            _begin_ref_latents=[1],
            _audio_reference=("tok",),
            _audio_reference_bound=True,
            _audio_reference_begin_failed=True,
            _qf=base_qf,
        )
        m_wrap = SimpleNamespace(model=inner, clone=lambda: SimpleNamespace(model=inner, model_options={}))
        with mock.patch.object(adapter, "supports_rank_local", return_value=True):
            cloned = adapter.clone_for_rank(m_wrap, 0, 0)
        self.assertIsNone(cloned.model._out)
        self.assertIsNone(cloned.model._out_video)
        self.assertIsNone(cloned.model._out_audio)
        self.assertTrue(cloned.model._qf_needs_begin)
        self.assertIsNone(cloned.model._begin_ref_latents)
        self.assertIsNone(cloned.model._audio_reference)
        self.assertFalse(cloned.model._audio_reference_bound)
        self.assertFalse(cloned.model._audio_reference_begin_failed)

    def test_p1_5_fast_vae_zero_torch_fallback_forward_and_direct_patcher_collect(self):
        fb_events: list[str] = []
        fb_patcher = SimpleNamespace(
            partially_unload=lambda *_a, **_kw: (fb_events.append("pu"), 512)[1],
            detach=lambda **kw: fb_events.append(f"detach:{kw.get('unpatch_all')}"),
        )
        fb_vae = SimpleNamespace(patcher=fb_patcher)
        mp, _cutils = _make_comfy_mp_stub()
        with _patch_comfy(model_patcher=mp, sd=SimpleNamespace(VAE=object)):
            _fvc._fvc._FAST_COMFY_CLASSES_CACHE = None
            p_cls, vae_cls = _fvc._get_fast_comfy_vae_classes()
            mdl = SimpleNamespace(_qf=None, _fallback_vae=fb_vae, model_loaded_weight_memory=0)
            fast_p = p_cls(mdl, size=0)
            freed = fast_p.partially_unload(torch.device("cpu"), memory_to_free=1024)
            self.assertEqual(freed, 512)
            self.assertEqual(fast_p.super_pu_calls, 0)
            fast_p.detach(unpatch_all=True)
            self.assertEqual(fb_events, ["pu", "detach:True"])
            fast_vae = SimpleNamespace(patcher=fast_p, first_stage_model=mdl)
            p_direct, _ = _uln._collect_connected_targets((fast_p,))
            p_wrap, _ = _uln._collect_connected_targets((fast_vae,))
            self.assertIn(fb_patcher, p_direct)
            self.assertIn(fb_patcher, p_wrap)

    def test_mutation_m6_order_uaf_fallback_and_baseexc(self):
        # (a) Behavioral mutation: bypassing end_session_for_rank in _RankPinnedEngineView.__del__ calls raw C end
        rank_calls = [0]
        raw_calls = [0]
        fake_lib = SimpleNamespace(qf_xfm_session_end=lambda _s: raw_calls.__setitem__(0, raw_calls[0] + 1))
        base_qf = SimpleNamespace(lib=fake_lib, end_session_for_rank=lambda _r, _s: rank_calls.__setitem__(0, rank_calls[0] + 1))
        mut_del = _compile_mutated_fn(
            _vlm._RankPinnedEngineView.__del__,
            "if callable(end_for_rank):",
            "if False:",
        )
        v = _vlm._RankPinnedEngineView(base_qf, rank=1, device_id=0)
        v.current_session = 555
        _cs._DEFERRED_RAW_C_DESTROYS.clear()
        mut_del(v)
        _cs._drain_deferred_raw_c_destroys()
        with self.assertRaises(AssertionError):
            self.assertEqual((rank_calls[0], raw_calls[0]), (1, 0))

        # (b) Behavioral mutation: FastVaePatcher.partially_unload returning early skips _fallback_vae.patcher
        fb_calls = [0]
        fb_p = SimpleNamespace(partially_unload=lambda *_a, **_kw: (fb_calls.__setitem__(0, fb_calls[0] + 1), 128)[1])
        mp, _cu = _make_comfy_mp_stub()
        with _patch_comfy(model_patcher=mp, sd=SimpleNamespace(VAE=object)):
            _fvc._fvc._FAST_COMFY_CLASSES_CACHE = None
            p_cls, _v_cls = _fvc._get_fast_comfy_vae_classes()
            mdl = SimpleNamespace(_qf=None, _fallback_vae=SimpleNamespace(patcher=fb_p), model_loaded_weight_memory=0)
            fast_p = p_cls(mdl, size=0)
            mut_pu = _compile_mutated_fn(
                fast_p.partially_unload,
                "    freed_fb = 0\n    fb_vae = ",
                "    return freed_native + freed_torch\n    freed_fb = 0\n    fb_vae = ",
            )
            mut_pu(fast_p, torch.device("cpu"), memory_to_free=1024)
        with self.assertRaises(AssertionError):
            self.assertEqual(fb_calls[0], 1)

        # (c) Behavioral mutation: swapping offload_all_vram before release_pool violates release-before-offload order
        seq_real: list[str] = []
        seq_mut: list[str] = []
        mm_m6 = SimpleNamespace(
            current_loaded_models=[],
            unload_all_models=lambda: None,
            free_memory=lambda *_a, **_kw: None,
            soft_empty_cache=lambda *_a, **_kw: None,
        )
        with _patch_comfy(model_management=mm_m6), \
             mock.patch.object(_creg.CACHE_REGISTRY, "release_pool", side_effect=lambda *_a, **_kw: seq_real.append("release_pool")), \
             mock.patch.object(_creg.CACHE_REGISTRY, "offload_all_vram", side_effect=lambda *_a, **_kw: seq_real.append("offload_all_vram")):
            _util._install_vram_lifecycle_hooks()
            mm_m6.unload_all_models()
        self.assertLess(seq_real.index("release_pool"), seq_real.index("offload_all_vram"))
        mut_hooks = _compile_mutated_fn(
            _util._install_vram_lifecycle_hooks,
            '                try:\n                    hard_freed += max(\n                        0,\n                        int(qfe._qf_cache_reg.CACHE_REGISTRY.release_pool("qf_fast_clip.clip_caches", unload_ctx) or 0),\n                    )\n                except Exception as exc:  # noqa: BLE001\n                    _log.warning("[qf_native] post-detach FastCLIP cache release skipped: %s", ascii(exc))',
            '                try:\n                    qfe._qf_cache_reg.CACHE_REGISTRY.offload_all_vram(unload_ctx)\n                except Exception:\n                    pass\n                hard_freed += max(\n                    0,\n                    int(qfe._qf_cache_reg.CACHE_REGISTRY.release_pool("qf_fast_clip.clip_caches", unload_ctx) or 0),\n                )',
        )
        mm_m6_mut = SimpleNamespace(
            current_loaded_models=[],
            unload_all_models=lambda: None,
            free_memory=lambda *_a, **_kw: None,
            soft_empty_cache=lambda *_a, **_kw: None,
        )
        with _patch_comfy(model_management=mm_m6_mut), \
             mock.patch.object(_creg.CACHE_REGISTRY, "release_pool", side_effect=lambda *_a, **_kw: seq_mut.append("release_pool")), \
             mock.patch.object(_creg.CACHE_REGISTRY, "offload_all_vram", side_effect=lambda *_a, **_kw: seq_mut.append("offload_all_vram")):
            mut_hooks()
            mm_m6_mut.unload_all_models()
        with self.assertRaises(AssertionError):
            self.assertLess(seq_mut.index("release_pool"), seq_mut.index("offload_all_vram"))


class TestC_P2(unittest.TestCase):
    def test_p2_tls_baseexc_weakref_and_uncached_vae_borrow_reensure(self):
        # (1) preprocess_embed exception clears embed shim TLS (fresh raising raw_fn captured at attach time)
        lib = _FakeClipLib()
        clip, h = _make_fake_clip_graph(lib)
        proxy = clip.cond_stage_model.qwen3.transformer
        proxy._shim(torch.tensor([[1, 2]], dtype=torch.int32))
        self.assertEqual(len(proxy._shim._alloc_records), 1)
        with mock.patch.object(h, "compute_vision_cache_key", side_effect=RuntimeError("vis fail")):
            with self.assertRaisesRegex(RuntimeError, "vis fail"):
                proxy.preprocess_embed({"type": "image", "data": torch.zeros(1, 2, 2, 3)}, torch.device("cpu"))
        self.assertEqual(len(proxy._shim._alloc_records), 0)
        h.close()

        # (2) node.py catches KeyboardInterrupt and closes holder
        lib_k = _FakeClipLib()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "k.safetensors"
            p.write_bytes(b"\x00" * 16)
            fp = SimpleNamespace(get_full_path_or_raise=lambda _k, _n: str(p), get_folder_paths=lambda _k: [])
            loader = _cn.QuantFuncFastCLIP()
            with mock.patch.object(_pc, "inspect_clip_checkpoint", return_value={
                     "real_path": str(p.resolve()),
                     "resolved_type": "qwen_image",
                     "is_standard_fp_or_fp8": True,
                     "quant_formats": (),
                     "tensors": {},
                 }), \
                 mock.patch("qf_internal.runtime_policy._engine_facade.has_native_clip_api", return_value=True), \
                 mock.patch("qf_internal.runtime_policy._engine_facade._sync_native_auth_config"):
                with self.assertRaises(KeyboardInterrupt):
                    loader.load_clip(
                        p.name,
                        type="qwen_image",
                        _folder_paths=fp,
                        _lib=lib_k,
                        _native_builder=lambda **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
                    )
            self.assertEqual(lib_k.create_calls, 0)
            self.assertEqual(lib_k.destroy_calls, 0)

        # (3) qwenimage21.current_patcher uses weakref.ref
        qm = _q21.QFQwenImage21Model.__new__(_q21.QFQwenImage21Model)
        dummy_p = SimpleNamespace(name="p")
        class _WrObj:
            pass
        dummy_p = _WrObj()
        rp = weakref.ref(dummy_p)
        qm.current_patcher = dummy_p
        self.assertIs(qm.current_patcher, dummy_p)
        del dummy_p
        self.assertIsNone(rp())
        self.assertIsNone(qm.current_patcher)

        # (4) QFLazyVaeEngine _ckey=None: rejects busy/shared (rollback!), retires idle unique, re-ensure works
        ve = _h3v.QFLazyVaeEngine.__new__(_h3v.QFLazyVaeEngine)
        ve._lock = threading.RLock()
        ve._destroyed = False
        ve._ckey = None
        ve.capacity_bytes = 4096
        retired_cnt = [0]
        raw_real = SimpleNamespace(
            vae=123,
            _active_native_calls=1,
            _retire_on_oom=lambda: (retired_cnt.__setitem__(0, retired_cnt[0] + 1), True)[1],
        )
        ve._real = raw_real
        with mock.patch("qf_internal.runtime_policy._engine_facade._is_raw_handle_shared_in_caches", return_value=False):
            # Busy -> returns False and rolls back
            self.assertFalse(ve.retire_for_full_unload())
            self.assertIs(ve._real, raw_real)
            self.assertEqual(ve.capacity_bytes, 4096)
            # Idle unique -> retires cleanly and allows post-retire ensure()
            raw_real._active_native_calls = 0
            self.assertTrue(ve.retire_for_full_unload())
            self.assertIsNone(ve._real)
            self.assertFalse(ve._destroyed)
            self.assertEqual(retired_cnt[0], 1)
            rebuilt = SimpleNamespace(vae=456, capacity_bytes=2048)
            ve._create_cfg = {}
            ve._secret_api_key = ""
            ve._lib = object()
            ve._weights_path = "/tmp/fake_vae.safetensors"
            ve._device_id = 0
            ve._is_audio = False
            with mock.patch.object(_h3v, "_estimate_vae_vram_cached", return_value=2048), \
                 mock.patch.object(_h3v, "_get_or_create_vae_handle", return_value=(rebuilt, ("rebuilt_ckey",))):
                self.assertIs(ve.ensure(), rebuilt)
            self.assertIs(ve._real, rebuilt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
