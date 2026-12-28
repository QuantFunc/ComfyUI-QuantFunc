"""Agile loading parity contract & mutation tests for ComfyUI-QuantFunc MiniMax-H3 VAE (C03-C27)."""

from __future__ import annotations

import ast
import ctypes
import gc
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402

import h3_vae_native_routing_test as nrt  # noqa: E402
import h3_vae_test  # noqa: E402

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


class _AgileMockEngineLibrary(nrt._MockEngineLibrary):
    """Extended mock C-API library recording estimate calls and supporting sleep/error hooks."""

    def __init__(
        self,
        qfe,
        *,
        estimate_rc=0,
        estimate_rec_mode=0,
        create_sleep_s=0.0,
        create_hook=None,
        destroy_raise_for_hid=None,
        dso_handle=None,
        **kwargs,
    ):
        self.estimate_rc = estimate_rc
        self.estimate_rec_mode = int(estimate_rec_mode)
        self.estimate_calls = []
        self.create_sleep_s = float(create_sleep_s)
        self.create_hook = create_hook
        self.destroy_raise_for_hid = destroy_raise_for_hid
        if dso_handle is not None:
            self._handle = int(dso_handle)
        super().__init__(qfe, **kwargs)

    def _impl_estimate_vram(self, params_ptr, est_ptr):
        params = nrt._extract_ptr(params_ptr)
        cfg_raw = params.config_json.decode("utf-8") if params.config_json else "{}"
        wpath = params.weights_path.decode("utf-8") if params.weights_path else ""
        self.estimate_calls.append(
            {"weights_path": wpath, "device_id": int(params.device_id), "config": json.loads(cfg_raw)}
        )
        if self.estimate_rc != self.qfe.QF_OK:
            return self.estimate_rc
        est = nrt._extract_ptr(est_ptr)
        est.resident_weight_bytes = self.estimate_weights
        est.min_offload_bytes = self.estimate_min_offload
        est.working_set_floor_bytes = self.estimate_floor
        est.recommended_offload_mode = self.estimate_rec_mode
        return self.qfe.QF_OK

    def _impl_create(self, params_ptr, handle_out_ptr):
        if self.create_sleep_s > 0.0:
            time.sleep(self.create_sleep_s)
        if self.create_hook is not None:
            self.create_hook(self)
        return super()._impl_create(params_ptr, handle_out_ptr)

    def _impl_destroy(self, handle):
        hid = int(handle.value if isinstance(handle, ctypes.c_void_p) else handle)
        super()._impl_destroy(handle)
        if self.destroy_raise_for_hid is not None:
            bad = self.destroy_raise_for_hid(hid) if callable(self.destroy_raise_for_hid) else (hid in self.destroy_raise_for_hid)
            if bad:
                raise RuntimeError(f"simulated destroy error for {hid}")


def _reset_vae_caches(qfe, qfh3):
    qfh3._drain_vae_cache_for_shutdown()
    if qfh3._VAE_ESTIMATE_CACHE is not None:
        qfh3._VAE_ESTIMATE_CACHE.clear()
    with qfh3._VAE_CACHE_LOCK:
        qfh3._VAE_CREATE_LOCKS.clear()
    with qfe._LIVE_VAE_HANDLES_LOCK:
        live = list(qfe._LIVE_VAE_HANDLES)
        qfe._LIVE_VAE_HANDLES.clear()
    for h in live:
        try:
            h.destroy()
        except Exception:  # noqa: BLE001
            pass


def _write_biasfree_linear_ckpt(path, *, arch="sol", num_layers=2, quant="int8_convrot", group_size=256, include_encoder=False):
    """Build a synthetic H3 VAE checkpoint whose linear layers omit optional .bias parameters."""
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    raw_path = Path(path).with_suffix(".tmp.safetensors")
    h3_vae_test._write_synthetic_h3_vae(
        raw_path,
        arch=arch,
        num_layers=num_layers,
        quant=quant,
        group_size=group_size,
        include_encoder=include_encoder,
    )
    tensors = {}
    with safe_open(str(raw_path), framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
        for k in sf.keys():
            if k.endswith((".attn.to_qkv.bias", ".attn.to_out.bias", ".ff.w1.bias", ".ff.w2.bias")):
                continue
            tensors[k] = sf.get_tensor(k)
    raw_path.unlink(missing_ok=True)
    save_file(tensors, str(path), metadata=meta)
    return path


class _AgileBaseTestCase(unittest.TestCase):
    def setUp(self):
        self.env, self.qfe, self.qfh3 = nrt._load_plugin_modules()
        _reset_vae_caches(self.qfe, self.qfh3)
        self._saved_backend = os.environ.get("QF_VAE_BACKEND")
        self._saved_qf_backend = os.environ.get("QF_BACKEND")
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        _reset_vae_caches(self.qfe, self.qfh3)
        if self._saved_backend is None:
            os.environ.pop("QF_VAE_BACKEND", None)
        else:
            os.environ["QF_VAE_BACKEND"] = self._saved_backend
        if self._saved_qf_backend is None:
            os.environ.pop("QF_BACKEND", None)
        else:
            os.environ["QF_BACKEND"] = self._saved_qf_backend
        self._tmp.cleanup()

    def _write_ckpt(self, name, **kwargs):
        path = self.tmp_dir / name
        h3_vae_test._write_synthetic_h3_vae(path, **kwargs)
        return path


class TestComfyColdEstimate(_AgileBaseTestCase):
    def test_cold_model_size_memory_required_and_cache(self):
        """C03: Cold model_size/memory_required/memory_used_decode hit BoundedEstimateCache once & zero create."""
        lib = _AgileMockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            estimate_weights=512 * _MIB,
            estimate_min_offload=64 * _MIB,
            estimate_floor=192 * _MIB,
            resident_bytes=512 * _MIB,
        )
        self.qfe._bind(lib)
        ckpt = self._write_ckpt("c03_sol.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")

        try:
            self.assertEqual(lib.created_configs, [])
            # _QuantFuncH3ComfyVAE.__init__ invokes self.model_size() once, priming BoundedEstimateCache
            self.assertEqual(len(lib.estimate_calls), 1)

            base = vae.patcher._torch_model_size()
            m1 = vae.model_size()
            m2 = vae.patcher.model_size()
            req = vae.patcher.memory_required()
            dec_req = vae.memory_used_decode((1, 24, 2, 4, 4), torch.float16)

            self.assertEqual(m1, m2)
            self.assertEqual(m1, base + 512 * _MIB)
            self.assertEqual(len(lib.estimate_calls), 1)
            self.assertEqual(lib.created_configs, [])
            cfg = lib.estimate_calls[0]["config"]
            self.assertIs(cfg["pinned_memory"], False)
            self.assertEqual(cfg["offload_mode"], "auto")
            self.assertEqual(cfg["vram_budget_mb"], 0)
            self.assertEqual(req, 192 * _MIB)
            self.assertGreaterEqual(dec_req, 192 * _MIB)

            vae.first_stage_model._qf.ensure()
            self.assertEqual(len(lib.created_configs), 1)
            self.assertEqual(len(lib.estimate_calls), 1)
        finally:
            vae.first_stage_model._qf.destroy()

    def test_block_offload_effective_model_bytes_and_capacity(self):
        """C04: recommended_offload_mode==1 uses effective_model_bytes and clamps capacity_bytes on ensure."""
        lib_offload = _AgileMockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            estimate_weights=4 * _GIB,
            estimate_min_offload=512 * _MIB,
            estimate_floor=256 * _MIB,
            estimate_rec_mode=1,
            resident_bytes=600 * _MIB,
        )
        self.qfe._bind(lib_offload)
        ckpt1 = self._write_ckpt("c04_offload.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_offload),
            mock.patch.object(self.env["mm"], "get_total_memory", return_value=6 * _GIB),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae1 = self.qfh3.load_h3_comfy_vae(ckpt1, device=torch.device("cuda", 0), dtype="fp16")
            cold_sz = vae1.model_size()
            self.assertLess(cold_sz, 4 * _GIB)
            self.assertEqual(cold_sz, vae1.patcher._torch_model_size() + 512 * _MIB)
            vae1.first_stage_model._qf.ensure()
            self.assertEqual(vae1.first_stage_model._qf.capacity_bytes, 600 * _MIB)
            vae1.first_stage_model._qf.destroy()

        lib_res = _AgileMockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            estimate_weights=512 * _MIB,
            estimate_min_offload=64 * _MIB,
            estimate_floor=128 * _MIB,
            estimate_rec_mode=0,
            resident_bytes=256 * _MIB,
        )
        self.qfe._bind(lib_res)
        ckpt2 = self._write_ckpt("c04_res.safetensors", arch="sol", num_layers=2, include_encoder=False)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_res),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae2 = self.qfh3.load_h3_comfy_vae(ckpt2, device=torch.device("cuda", 0), dtype="fp16")
            vae2.first_stage_model._qf.ensure()
            self.assertEqual(vae2.first_stage_model._qf.capacity_bytes, 512 * _MIB)
            vae2.first_stage_model._qf.destroy()

    def test_estimate_unavailable_error_zero_and_no_inflation(self):
        """C05: Missing/error/(0, floor) estimates fall back cleanly without caching errors or Defect #3 bloat."""
        ckpt = self._write_ckpt("c05.safetensors", arch="sol", num_layers=2, include_encoder=False)
        file_bytes = os.path.getsize(ckpt)

        # 1. estimate_rc = QF_ERR_IO -> fallback to file_bytes, NEVER cached; recovering to QF_OK immediately succeeds
        lib_err = _AgileMockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            estimate_rc=self.qfe.QF_ERR_IO,
            estimate_weights=512 * _MIB,
            estimate_floor=128 * _MIB,
        )
        self.qfe._bind(lib_err)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_err),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            base = vae.patcher._torch_model_size()
            self.assertEqual(vae.model_size(), base + file_bytes)
            self.assertEqual(vae.patcher.memory_required(), file_bytes)
            # __init__.model_size() + vae.model_size() + patcher.memory_required() = 3 uncached error probes
            self.assertEqual(len(lib_err.estimate_calls), 3)

            lib_err.estimate_rc = self.qfe.QF_OK
            cold_ok = vae.first_stage_model._qf.cold_vram_need_bytes()
            self.assertEqual(cold_ok.bytes, 512 * _MIB)
            self.assertEqual(len(lib_err.estimate_calls), 4)
            vae.first_stage_model._qf.destroy()

        _reset_vae_caches(self.qfe, self.qfh3)

        # 2. (0, 256MiB) -> model_size == base + file_bytes, memory_required == 256MiB
        lib_zero = _AgileMockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            estimate_weights=0,
            estimate_min_offload=0,
            estimate_floor=256 * _MIB,
        )
        self.qfe._bind(lib_zero)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_zero),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_z = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            base_z = vae_z.patcher._torch_model_size()
            self.assertEqual(vae_z.model_size(), base_z + file_bytes)
            self.assertEqual(vae_z.patcher.memory_required(), 256 * _MIB)
            vae_z.first_stage_model._qf.destroy()

        _reset_vae_caches(self.qfe, self.qfh3)

        # 3. Defect #3 regression & missing symbol & OSError getsize
        lib_est = _AgileMockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            estimate_weights=512 * _MIB,
            estimate_floor=128 * _MIB,
        )
        self.qfe._bind(lib_est)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_est),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_d3 = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            vae_d3.first_stage_model._qf_cold_fallback_bytes = 900 * _MIB
            self.assertEqual(vae_d3.model_size(), vae_d3.patcher._torch_model_size() + 512 * _MIB)
            vae_d3.first_stage_model._qf.destroy()

        _reset_vae_caches(self.qfe, self.qfh3)
        lib_nosym = _AgileMockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            omit_vae_symbol="qf_vae_estimate_vram",
        )
        self.qfe._bind(lib_nosym)
        # Missing optional VAE symbol causes _try_load_native_vae_model -> fallback; test direct handle/engine path too:
        delattr(lib_est, "qf_vae_estimate_vram")
        with mock.patch.object(self.qfe, "has_native_vae_api", return_value=True):
            # When has_native_vae_api was spoofed without qf_vae_estimate_vram attribute, fallback still gives file_bytes
            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib_est),
                mock.patch.object(os.path, "getsize", side_effect=OSError("stat fail")),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                vae_os = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
                self.assertEqual(vae_os.model_size(), max(1, vae_os.patcher._torch_model_size()))
                self.assertEqual(vae_os.patcher.memory_required(), 0)
                vae_os.first_stage_model._qf.destroy()

    def test_estimate_cache_invalidation_and_bound(self):
        """C06: Estimate cache invalidates on stat/env/cfg/lib(id-reuse) changes and honors FIFO cap 64."""
        ckpt = self._write_ckpt("c06.safetensors", arch="sol", num_layers=2, include_encoder=False)
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib)

        def _query(
            *,
            target_lib=lib,
            path=ckpt,
            device_id=0,
            dtype="auto",
            offload_mode="auto",
            pinned_memory=False,
            vram_budget_mb=0,
        ):
            cfg = {
                "vae_arch": "minimax_h3_sol",
                "compute_dtype": dtype,
                "attention_mode": "auto",
                "offload_mode": offload_mode,
                "pinned_memory": pinned_memory,
                "vram_budget_mb": vram_budget_mb,
                "temporal_mode": "sol_aligned",
                "latents_mean": [0.0] * 24,
                "latents_std": [1.0] * 24,
            }
            return self.qfh3._estimate_vae_vram_cached(target_lib, path, device_id, cfg)

        _query()
        self.assertEqual(len(lib.estimate_calls), 1)
        _query()
        self.assertEqual(len(lib.estimate_calls), 1)

        # 1. mtime_ns change
        st = os.stat(ckpt)
        os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        _query()
        self.assertEqual(len(lib.estimate_calls), 2)

        # 2. size change
        h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", num_layers=2, include_encoder=True)
        _query()
        self.assertEqual(len(lib.estimate_calls), 3)

        # 3. inode change via os.replace
        ckpt_new = self._write_ckpt("c06_new.safetensors", arch="sol", num_layers=2, include_encoder=True)
        os.replace(ckpt_new, ckpt)
        _query()
        self.assertEqual(len(lib.estimate_calls), 4)

        # 4. env QF_BACKEND & config changes
        with mock.patch.dict(os.environ, {"QF_BACKEND": "alt_backend"}):
            _query()
            self.assertEqual(len(lib.estimate_calls), 5)
        for kw in (
            {"dtype": "bf16"},
            {"offload_mode": "resident"},
            {"pinned_memory": True},
            {"vram_budget_mb": 1024},
            {"device_id": 1},
        ):
            before = len(lib.estimate_calls)
            _query(**kw)
            self.assertEqual(len(lib.estimate_calls), before + 1, msg=f"missing invalidation for {kw}")

        # 5. BoundedEstimateCache weakref check against id() reuse after GC
        cache = self.qfe.BoundedEstimateCache(max_entries=4)

        class _TmpLib:
            pass

        l1 = _TmpLib()
        id1 = id(l1)
        sentinel_a = self.qfe.ColdNeed(111, None)
        cache.put(("lib_id", id1, "k"), sentinel_a, lib=l1)
        self.assertIs(cache.get(("lib_id", id1, "k"), lib=l1), sentinel_a)
        del l1
        gc.collect()
        reused = None
        for _ in range(16):
            cand = _TmpLib()
            if id(cand) == id1:
                reused = cand
                break
        if reused is None:
            reused = _TmpLib()
        self.assertIsNone(cache.get(("lib_id", id1, "k"), lib=reused))

        # 6. FIFO bound 64 via _VAE_ESTIMATE_CACHE
        _reset_vae_caches(self.qfe, self.qfh3)
        for idx in range(70):
            self.qfh3._estimate_vae_vram_cached(
                lib,
                ckpt,
                0,
                {
                    "vae_arch": "minimax_h3_sol",
                    "compute_dtype": "auto",
                    "attention_mode": "auto",
                    "offload_mode": "auto",
                    "pinned_memory": False,
                    "vram_budget_mb": idx,
                    "temporal_mode": "sol_aligned",
                    "latents_mean": [0.0] * 24,
                    "latents_std": [1.0] * 24,
                },
            )
        self.assertLessEqual(len(self.qfh3._VAE_ESTIMATE_CACHE), 64)
        self.assertGreater(len(self.qfh3._VAE_ESTIMATE_CACHE), 0)


class TestComfyColdNoOp(_AgileBaseTestCase):
    def test_cold_lifecycle_ops_and_vae_encode_never_create(self):
        """C07: Cold queries, patcher load/unload/detach, and VAEEncode never materialize native handle."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib)
        ckpt = self._write_ckpt("c07_sol_enc.safetensors", arch="sol", num_layers=2, include_encoder=True)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")

        try:
            qf = vae.first_stage_model._qf
            patcher = vae.patcher
            self.assertFalse(qf.materialized)
            self.assertEqual(qf.resident_vram_bytes(), 0)
            self.assertEqual(qf.unload_vram(), 0)
            self.assertEqual(patcher.partially_load(patcher.load_device, extra_memory=64 * _MIB), 0)
            self.assertEqual(patcher.partially_load(patcher.load_device, extra_memory=-64 * _MIB), 0)
            self.assertEqual(patcher.partially_unload(patcher.offload_device, math.inf), 0)
            patcher.detach(unpatch_all=True)

            # Leading I2V VAEEncode exercises deferred encoder on CPU without touching native decoder
            with (
                mock.patch.object(vae, "device", torch.device("cpu")),
                mock.patch.object(vae.patcher, "load_device", torch.device("cpu")),
            ):
                z = vae.encode(torch.zeros((1, 32, 32, 3), dtype=torch.float32))
            self.assertEqual(tuple(z.shape), (1, 24, 1, 2, 2))
            self.assertEqual(lib.created_configs, [])
            self.assertEqual(lib.unload_requests, [])
            self.assertFalse(qf.materialized)
        finally:
            vae.first_stage_model._qf.destroy()

    def test_cold_and_destroyed_unload_validation_and_device_mismatch(self):
        """C08: uint64 validation precedes None checks on both cold proxy & destroyed raw handle."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib)
        ckpt = self._write_ckpt("c08_sol.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")

        try:
            qf = vae.first_stage_model._qf
            for bad_val in (True, False, -1, 1 << 64):
                with self.assertRaises(ValueError):
                    qf.unload_vram(bad_val)
            self.assertEqual(qf.unload_vram(0), 0)
            self.assertEqual(qf.unload_vram(self.qfe.QF_UINT64_MAX), 0)
            with self.assertRaises(ValueError):
                vae.patcher.partially_load(torch.device("cpu"))
            self.assertEqual(lib.created_configs, [])

            raw = qf.ensure()
            qf.destroy()
            # Ensure standalone destroyed raw QFVaeEngineHandle also validates before `if self.vae is None`
            raw.destroy()
            self.assertIsNone(raw.vae)
            for bad_val in (True, False, -1, 1 << 64):
                with self.assertRaises(ValueError):
                    raw.unload_vram(bad_val)
                with self.assertRaises(ValueError):
                    qf.unload_vram(bad_val)
            self.assertEqual(raw.unload_vram(0), 0)
            self.assertEqual(raw.unload_vram(self.qfe.QF_UINT64_MAX), 0)
        finally:
            vae.first_stage_model._qf.destroy()


class TestComfyLazyDecodeAndFallback(_AgileBaseTestCase):
    def test_invalid_inputs_rejected_before_ensure(self):
        """C09: Invalid z & output_buffer fail closed before lazy handle materializes."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib)
        ckpt_vid = self._write_ckpt("c09_vid.safetensors", arch="sol", num_layers=2, include_encoder=False)
        ckpt_img = self._write_ckpt(
            "c09_img.safetensors",
            arch="vit2d",
            vae_ratio_t=1,
            num_layers=2,
            post_quant_conv_ndim=4,
            include_mask_token=True,
            include_encoder=False,
        )

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_vid, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_vid, device=torch.device("cuda", 0), dtype="fp16")
            m_img, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_img, device=torch.device("cuda", 0), dtype="fp16")

        try:
            z_nan = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
            z_nan[0, 0, 0, 0, 0] = float("nan")
            z_inf = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
            z_inf[0, 0, 0, 0, 0] = float("inf")
            z_meta = torch.empty((1, 24, 1, 2, 2), dtype=torch.float32, device="meta")
            bad_z_list = (
                "not_a_tensor",
                z_meta,
                z_nan,
                z_inf,
                torch.zeros((1, 24, 2, 2), dtype=torch.float32) if False else torch.zeros((1, 24, 2), dtype=torch.float32),
                torch.zeros((1, 16, 1, 2, 2), dtype=torch.float32),
            )
            for bz in bad_z_list:
                with self.assertRaises(ValueError):
                    m_vid.decode(bz)
                with self.assertRaises(ValueError):
                    m_vid.decode_tiled(bz)

            with self.assertRaises(ValueError):
                m_img.decode(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32))
            with self.assertRaises(ValueError):
                m_img.decode_tiled(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32))

            z_ok = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
            bad_buf = torch.empty((1, 3, 2, 32, 32), dtype=torch.float32)
            meta_buf = torch.empty((1, 3, 1, 32, 32), dtype=torch.float32, device="meta")
            for b in (bad_buf, meta_buf):
                with self.assertRaises(ValueError):
                    m_vid.decode(z_ok, output_buffer=b)
                with self.assertRaises(ValueError):
                    m_vid.decode_tiled(z_ok, output_buffer=b)

            self.assertEqual(lib.created_configs, [])
        finally:
            m_vid._qf.destroy()
            m_img._qf.destroy()

    def test_concurrent_8thread_ensure_single_create(self):
        """C10: 8-thread decode on 1 or 2 wrappers creates once; distinct ckeys create in parallel."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, create_sleep_s=0.05)
        self.qfe._bind(lib)
        ckpt_a = self._write_ckpt("c10_a.safetensors", arch="sol", num_layers=2, include_encoder=False)
        ckpt_b = self._write_ckpt("c10_b.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m1, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_a, device=torch.device("cuda", 0), dtype="fp16")
            m2, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_a, device=torch.device("cuda", 0), dtype="fp16")

        try:
            barrier = threading.Barrier(8)
            errs = []

            def _worker(idx):
                try:
                    barrier.wait(timeout=5.0)
                    target = m1 if idx < 4 else m2
                    out = target.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))
                    self.assertEqual(tuple(out.shape), (1, 3, 1, 32, 32))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(errs, [])
            self.assertEqual(len(lib.created_configs), 1)
            self.assertIs(m1._qf._real, m2._qf._real)
        finally:
            m1._qf.destroy()
            m2._qf.destroy()

        _reset_vae_caches(self.qfe, self.qfh3)
        sleep_s = 0.20
        lib_par = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, create_sleep_s=sleep_s)
        self.qfe._bind(lib_par)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_par),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            ma, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_a, device=torch.device("cuda", 0), dtype="fp16")
            mb, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_b, device=torch.device("cuda", 0), dtype="fp16")
        try:
            b2 = threading.Barrier(2)
            errs2 = []

            def _pworker(mod):
                try:
                    b2.wait(timeout=5.0)
                    mod._qf.ensure()
                except BaseException as exc:  # noqa: BLE001
                    errs2.append(exc)

            t0 = time.monotonic()
            ts = [threading.Thread(target=_pworker, args=(ma,)), threading.Thread(target=_pworker, args=(mb,))]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=10.0)
            elapsed = time.monotonic() - t0
            self.assertEqual(errs2, [])
            self.assertLess(elapsed, 1.7 * sleep_s)
        finally:
            ma._qf.destroy()
            mb._qf.destroy()

    def test_lazy_unsupported_fallback_tiling_vram_accounting_and_unload(self):
        """C11: Lazy fallback, single-build concurrency, decode_tiled None preservation, and full/partial unload."""
        # 1. Pre-existing encoder reused on fallback (not duplicated on _python_fallback), 8-thread fallback,
        #    and backend='native' raise (even if env later changes to 'python')
        ckpt_enc = self._write_ckpt("c11_sol_enc.safetensors", arch="sol", num_layers=2, include_encoder=True)
        lib_unsup = _AgileMockEngineLibrary(
            self.qfe, include_oom_cb=True, include_vae=True, create_rc=self.qfe.QF_ERR_UNSUPPORTED
        )
        self.qfe._bind(lib_unsup)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_unsup),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_fb = self.qfh3.load_h3_comfy_vae(ckpt_enc, device=torch.device("cuda", 0), dtype="fp16")
            m_fb = vae_fb.first_stage_model
            p_fb = vae_fb.patcher
            cloned_fb = p_fb.clone()
            with mock.patch.object(vae_fb, "device", torch.device("cpu")):
                z_enc = m_fb.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
            self.assertIsNotNone(m_fb.encoder)
            enc_ref = m_fb.encoder

            build_count = 0
            orig_build = self.qfh3._build_python_vae_model

            def _spy_build(*args, **kwargs):
                nonlocal build_count
                build_count += 1
                return orig_build(*args, **kwargs)

            barrier = threading.Barrier(8)
            errs = []
            with (
                mock.patch.object(self.qfh3, "_build_python_vae_model", _spy_build),
                mock.patch.object(self.qfh3, "_is_physical_cuda_device", return_value=False),
            ):
                def _fb_decode():
                    try:
                        barrier.wait(timeout=5.0)
                        out = m_fb.decode(z_enc)
                        self.assertEqual(tuple(out.shape), (1, 3, 1, 32, 32))
                    except BaseException as exc:  # noqa: BLE001
                        errs.append(exc)

                ts = [threading.Thread(target=_fb_decode) for _ in range(8)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(timeout=10.0)

            self.assertEqual(errs, [])
            self.assertEqual(build_count, 1)
            self.assertFalse(m_fb._qf_is_native_vae)
            self.assertIsNone(m_fb._qf)
            self.assertIs(m_fb.encoder, enc_ref)
            self.assertIsNone(m_fb._python_fallback.encoder)
            self.assertGreater(p_fb.model_size(), 0)
            self.assertEqual(p_fb.model_size(), cloned_fb.model_size())

        # backend='native' captured at load time ignores subsequent env mutation to 'python'
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_unsup),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            m_nat, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_enc, device=torch.device("cuda", 0), dtype="fp16")
        with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}):
            with self.assertRaises(RuntimeError):
                m_nat.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))
        m_nat._qf.destroy()

        # 2. gs=64 comfy_quant & v2 fail in native and fall back lazily in auto;
        #    standard video VAE decode_tiled preserves None tile args & writes output_buffer in-place
        ckpt_36_gs64 = self._write_ckpt(
            "c11_36l_gs64.safetensors", arch="vit3d", num_layers=2, quant="int8_convrot", group_size=64, include_encoder=False
        )
        ckpt_sol_gs64_v2 = self._write_ckpt(
            "c11_sol_gs64_v2.safetensors", arch="sol", num_layers=2, quant="int8_v2_convrot", group_size=64, include_encoder=False
        )
        lib_u64 = _AgileMockEngineLibrary(
            self.qfe, include_oom_cb=True, include_vae=True, unsupported_groupsizes=(64,)
        )
        self.qfe._bind(lib_u64)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_u64),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_v2, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_sol_gs64_v2, device=torch.device("cuda", 0), dtype="fp16")
            with mock.patch.object(self.qfh3, "_is_physical_cuda_device", return_value=False):
                m_v2.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))
            self.assertFalse(m_v2._qf_is_native_vae)

            m_36, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_36_gs64, device=torch.device("cuda", 0), dtype="fp16")
            z_tile = torch.randn((1, 24, 1, 2, 2), dtype=torch.float32) * 0.1
            buf = torch.empty((1, 3, 1, 32, 32), dtype=torch.float32)
            with mock.patch.object(self.qfh3, "_is_physical_cuda_device", return_value=False):
                m_36._ensure_native_handle_or_fallback(z_tile.device)
            seen_tile_kwargs = []
            orig_36_dt = m_36._python_fallback.decode_tiled

            def _spy_36_dt(z_arg, **kwargs):
                seen_tile_kwargs.append(dict(kwargs))
                return orig_36_dt(z_arg, **kwargs)

            with mock.patch.object(m_36._python_fallback, "decode_tiled", _spy_36_dt):
                out_t = m_36.decode_tiled(z_tile, tile_x=None, tile_y=None, output_buffer=buf)
            self.assertIs(out_t, buf)
            self.assertEqual(len(seen_tile_kwargs), 1)
            self.assertIsNone(seen_tile_kwargs[0]["tile_x"])
            self.assertIsNone(seen_tile_kwargs[0]["tile_y"])
            self.assertNotIn("output_buffer", seen_tile_kwargs[0])
            self.assertTrue(bool(torch.isfinite(buf).all()))

        # 3. Stub ModelPatcher residual offload when super().partially_unload returns 0
        ckpt_biasfree = _write_biasfree_linear_ckpt(
            self.tmp_dir / "c11_biasfree.safetensors", arch="sol", num_layers=2, quant="int8_convrot", group_size=256
        )
        if torch.cuda.is_available():
            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib_unsup),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                vae_stub = self.qfh3.load_h3_comfy_vae(ckpt_biasfree, device=torch.device("cuda", 0), dtype="fp16")
            mp_mod = sys.modules[vae_stub.patcher.__class__.__mro__[1].__module__]
            vae_stub.first_stage_model._ensure_native_handle_or_fallback(torch.device("cuda", 0))
            fb_stub = vae_stub.first_stage_model._python_fallback
            stub_bytes = self.qfh3._module_weight_bytes(fb_stub)
            self.assertGreater(stub_bytes, 1024)
            with mock.patch.object(mp_mod.ModelPatcher, "partially_unload", return_value=0):
                freed_stub = vae_stub.patcher.partially_unload(torch.device("cpu"), math.inf)
            self.assertGreaterEqual(freed_stub, stub_bytes)
            self.assertEqual(vae_stub.patcher.loaded_size(), 0)
            for t in (*vae_stub.first_stage_model.parameters(), *vae_stub.first_stage_model.buffers()):
                self.assertEqual(t.device, torch.device("cpu"))
            vae_stub.patcher.detach(unpatch_all=True)
        else:
            # CPU-only host parity for CM12: exercise residual offload when 0 < freed_torch < want
            # and modules lack comfy_patched_weights=True (using target device='meta' with zero CUDA).
            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib_unsup),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                vae_stub = self.qfh3.load_h3_comfy_vae(ckpt_biasfree, device=torch.device("cuda", 0), dtype="fp16")
            mp_mod = sys.modules[vae_stub.patcher.__class__.__mro__[1].__module__]
            with mock.patch.object(self.qfh3, "_is_physical_cuda_device", return_value=False):
                vae_stub.first_stage_model._ensure_native_handle_or_fallback(torch.device("cpu"))
            fb_stub = vae_stub.first_stage_model._python_fallback
            stub_bytes = self.qfh3._module_weight_bytes(fb_stub)
            self.assertGreater(stub_bytes, 1024)
            for mod in fb_stub.modules():
                if hasattr(mod, "comfy_patched_weights"):
                    delattr(mod, "comfy_patched_weights")
            with mock.patch.object(mp_mod.ModelPatcher, "partially_unload", return_value=1):
                freed_stub = vae_stub.patcher.partially_unload(torch.device("cpu", 0), math.inf)
            self.assertGreaterEqual(freed_stub, stub_bytes)
            for t in (*vae_stub.first_stage_model.parameters(), *vae_stub.first_stage_model.buffers()):
                self.assertEqual(t.device, torch.device("cpu"))
            vae_stub.patcher.detach(unpatch_all=True)

        # 4. Real CUDA ModelPatcher accounting + Cycle-1/Cycle-2/post-detach/full_load=False/partial-budget
        if torch.cuda.is_available():
            cuda0 = torch.device("cuda", 0)
            cpu_dev = torch.device("cpu")
            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib_unsup),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                vae_cu = self.qfh3.load_h3_comfy_vae(ckpt_biasfree, device=cuda0, dtype="fp16")

            p_cu = vae_cu.patcher
            m_cu = vae_cu.first_stage_model
            self.assertEqual(p_cu.loaded_size(), 0)
            p_cu.partially_load(cuda0, extra_memory=p_cu.model_size() + 1)
            m_cu.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))
            self.assertFalse(m_cu._qf_is_native_vae)
            fb_cu = m_cu._python_fallback
            fb_cu_bytes = self.qfh3._module_weight_bytes(fb_cu)
            self.assertGreater(fb_cu_bytes, 4096)
            self.assertGreaterEqual(p_cu.loaded_size(), fb_cu_bytes)
            self.assertTrue(all(getattr(mod, "comfy_patched_weights", False) is True for mod in fb_cu.modules()))

            # Cycle-1 unload: ModelPatcher._load_list() skips bias-free Int8ConvRotLinear & _H3DecoderBlock
            # -> super() frees 0 < freed_torch < want, residual sweep clears ALL remaining CUDA weights to 0
            freed_c1 = p_cu.partially_unload(cpu_dev, math.inf)
            self.assertGreaterEqual(freed_c1, fb_cu_bytes)
            self.assertEqual(p_cu.loaded_size(), 0)
            for t in (*m_cu.parameters(), *m_cu.buffers()):
                self.assertEqual(t.device, cpu_dev)

            # Cycle-2 reload (full_load=True) -> ModelPatcher moves whole model to cuda:0 but leaves
            # bias-free Int8ConvRotLinear & _H3DecoderBlock WITHOUT comfy_patched_weights -> unload must still hit 0
            p_cu.partially_load(cuda0, extra_memory=p_cu.model_size() + 1)
            self.assertGreaterEqual(p_cu.loaded_size(), fb_cu_bytes)
            freed_c2 = p_cu.partially_unload(cpu_dev, math.inf)
            self.assertGreaterEqual(freed_c2, fb_cu_bytes)
            self.assertEqual(p_cu.loaded_size(), 0)
            for t in (*m_cu.parameters(), *m_cu.buffers()):
                self.assertEqual(t.device, cpu_dev)

            # Partial budget (want < total): leaves > 0 loaded & > 0 freed
            p_cu.partially_load(cuda0, extra_memory=p_cu.model_size() + 1)
            total_c3 = p_cu.loaded_size()
            want_small = max(1, total_c3 // 3)
            freed_part = p_cu.partially_unload(cpu_dev, want_small)
            self.assertGreater(freed_part, 0)
            self.assertGreater(p_cu.loaded_size(), 0)
            p_cu.partially_unload(cpu_dev, math.inf)
            self.assertEqual(p_cu.loaded_size(), 0)

            # detach(unpatch_all=True) -> partial/full reload -> unload
            p_cu.partially_load(cuda0, extra_memory=p_cu.model_size() + 1)
            p_cu.detach(unpatch_all=True)
            self.assertEqual(p_cu.loaded_size(), 0)
            for t in (*m_cu.parameters(), *m_cu.buffers()):
                self.assertEqual(t.device, cpu_dev)

            # full_load=False partial load preserves CPU residency of unpatched modules & unloads cleanly
            p_cu.partially_load(cuda0, extra_memory=max(1, p_cu.model_size() - 1))
            self.assertGreater(p_cu.loaded_size(), 0)
            self.assertLess(p_cu.loaded_size(), p_cu.model_size())
            for mod in fb_cu.modules():
                if isinstance(mod, self.qfh3.Int8ConvRotLinear):
                    self.assertEqual(mod.weight.device, cpu_dev)
            p_cu.partially_unload(cpu_dev, math.inf)
            self.assertEqual(p_cu.loaded_size(), 0)

            # Post-detach full reload -> unload hits exact 0
            p_cu.detach(unpatch_all=True)
            p_cu.partially_load(cuda0, extra_memory=p_cu.model_size() + 1)
            freed_post_det = p_cu.partially_unload(cpu_dev, math.inf)
            self.assertGreaterEqual(freed_post_det, fb_cu_bytes)
            self.assertEqual(p_cu.loaded_size(), 0)
            for t in (*m_cu.parameters(), *m_cu.buffers()):
                self.assertEqual(t.device, cpu_dev)

    def test_non_unsupported_and_runtime_decode_unsupported_fail_closed(self):
        """C12: Non-UNSUPPORTED create errors & runtime decode UNSUPPORTED stay native and raise."""
        ckpt = self._write_ckpt("c12.safetensors", arch="sol", num_layers=2, include_encoder=False)

        for err_rc in (
            self.qfe.QF_ERR_OOM,
            self.qfe.QF_ERR_INVALID_ARG,
            self.qfe.QF_ERR_IO,
            self.qfe.QF_ERR_BACKEND,
            self.qfe.QF_ERR_INTERNAL,
        ):
            lib_e = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, create_rc=err_rc)
            self.qfe._bind(lib_e)
            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib_e),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                m, _, _, _ = self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), dtype="fp16")
                with self.assertRaises(RuntimeError) as ctx:
                    m.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))
                self.assertNotIsInstance(ctx.exception, self.qfe.QFVaeUnsupportedError)
                self.assertIsNone(m._python_fallback)
                self.assertTrue(m._qf_is_native_vae)
                m._qf.destroy()

        # Hot runtime decode QF_ERR_UNSUPPORTED fails closed without Python fallback
        lib_hot = _AgileMockEngineLibrary(
            self.qfe, include_oom_cb=True, include_vae=True, decode_rc=self.qfe.QF_ERR_UNSUPPORTED
        )
        self.qfe._bind(lib_hot)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_hot),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_hot, _, _, _ = self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            m_hot._qf.ensure()
            with self.assertRaises(self.qfe.QFVaeUnsupportedError):
                m_hot.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))
            self.assertIsNone(m_hot._python_fallback)
            self.assertTrue(m_hot._qf_is_native_vae)
            m_hot._qf.destroy()


class TestComfyHotCache(_AgileBaseTestCase):
    def test_hot_cache_hit_invalidation_sweep_and_bound(self):
        """C13: Hot reuse after GC, invalidation on file/cfg change, bound=4, live non-eviction, S_ISREG."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, dso_handle=0x1001)
        self.qfe._bind(lib)
        ckpt = self._write_ckpt("c13_hot.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae1 = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            real1 = vae1.first_stage_model._qf.ensure()
            hid1 = int(real1.vae.value)
            del real1, vae1
            gc.collect()
            self.assertEqual(lib.destroyed_handles, [])
            self.assertEqual(len(self.qfh3._VAE_CACHE), 1)

            vae2 = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            real2 = vae2.first_stage_model._qf.ensure()
            self.assertEqual(int(real2.vae.value), hid1)
            self.assertEqual(len(lib.created_configs), 1)
            del real2, vae2
            gc.collect()

            # Mutate file mtime -> cache miss + sweeps GC-dead hid1
            st = os.stat(ckpt)
            os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
            vae3 = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            real3 = vae3.first_stage_model._qf.ensure()
            self.assertIn(hid1, lib.destroyed_handles)
            hid3 = int(real3.vae.value)
            self.assertNotEqual(hid3, hid1)
            del real3
            vae3.first_stage_model._qf.destroy()

            # Bounded capacity 4 for dead handles
            for i in range(5):
                p = self._write_ckpt(f"c13_dead_{i}.safetensors", arch="sol", num_layers=2, include_encoder=False)
                v = self.qfh3.load_h3_comfy_vae(p, device=torch.device("cuda", 0), dtype="fp16")
                v.first_stage_model._qf.ensure()
                del v
                gc.collect()
            self.assertLessEqual(len(self.qfh3._VAE_CACHE), 4)

            _reset_vae_caches(self.qfe, self.qfh3)
            lib.destroyed_handles.clear()

            # 5 live consumers never evict an active cached entry
            live_vaes = []
            for i in range(5):
                p = self._write_ckpt(f"c13_live_{i}.safetensors", arch="sol", num_layers=2, include_encoder=False)
                v = self.qfh3.load_h3_comfy_vae(p, device=torch.device("cuda", 0), dtype="fp16")
                v.first_stage_model._qf.ensure()
                live_vaes.append(v)
            self.assertEqual(lib.destroyed_handles, [])
            self.assertLessEqual(len(self.qfh3._VAE_CACHE), 4)
            self.assertIsNone(live_vaes[4].first_stage_model._qf._ckey)
            for v in live_vaes:
                v.first_stage_model._qf.destroy()
            self.assertEqual(len(lib.handles), 0)

            # Replacing file with directory or broken symlink before ensure() raises ValueError
            p_bad = self._write_ckpt("c13_replace.safetensors", arch="sol", num_layers=2, include_encoder=False)
            vae_bad = self.qfh3.load_h3_comfy_vae(p_bad, device=torch.device("cuda", 0), dtype="fp16")
            p_bad.unlink()
            p_bad.mkdir()
            with self.assertRaises(ValueError):
                vae_bad.first_stage_model._qf.ensure()
            vae_bad.first_stage_model._qf.destroy()

            p_sym = self._write_ckpt("c13_sym.safetensors", arch="sol", num_layers=2, include_encoder=False)
            vae_sym = self.qfh3.load_h3_comfy_vae(p_sym, device=torch.device("cuda", 0), dtype="fp16")
            p_sym.unlink()
            os.symlink(str(self.tmp_dir / "nonexistent_target.safetensors"), p_sym)
            with self.assertRaises(ValueError):
                vae_sym.first_stage_model._qf.ensure()
            vae_sym.first_stage_model._qf.destroy()

    def test_shared_consumer_unsub_retire_destroy_and_is_clone(self):
        """C14: Unconditional requester unsub, foreign consumer protection, idempotent destroy, is_clone."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, dso_handle=0x2002)
        self.qfe._bind(lib)
        ckpt_same = self._write_ckpt("c14_same.safetensors", arch="sol", num_layers=2, include_encoder=False)
        ckpt_diff = self._write_ckpt("c14_diff.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_a = self.qfh3.load_h3_comfy_vae(ckpt_same, device=torch.device("cuda", 0), dtype="fp16")
            vae_b = self.qfh3.load_h3_comfy_vae(ckpt_same, device=torch.device("cuda", 0), dtype="fp16")
            vae_other = self.qfh3.load_h3_comfy_vae(ckpt_diff, device=torch.device("cuda", 0), dtype="fp16")

        try:
            pa, pb, p_other = vae_a.patcher, vae_b.patcher, vae_other.patcher
            self.assertTrue(pa.is_clone(pb))
            self.assertFalse(pa.is_clone(p_other))

            real_a = vae_a.first_stage_model._qf.ensure()
            real_b = vae_b.first_stage_model._qf.ensure()
            self.assertIs(real_a, real_b)
            hid1 = int(real_a.vae.value)
            ckey = vae_a.first_stage_model._qf._ckey
            self.assertIsNotNone(ckey)

            # Retire vae_a while vae_b stays alive in SAME scope
            vae_a.first_stage_model._qf.destroy()
            remaining_refs = [r() for r in self.qfh3._VAE_CONSUMERS.get(ckey, ())]
            self.assertNotIn(vae_a.first_stage_model._qf, remaining_refs)
            self.assertIn(vae_b.first_stage_model._qf, remaining_refs)
            self.assertNotIn(hid1, lib.destroyed_handles)
            self.assertIsNone(pa._vae_identity())
            self.assertFalse(pa.is_clone(pb))
            self.assertEqual(vae_a.first_stage_model._qf.resident_vram_bytes(), 0)
            with self.assertRaises(RuntimeError):
                vae_a.first_stage_model.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))

            # vae_b still decodes cleanly
            out_b = vae_b.first_stage_model.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32))
            self.assertEqual(tuple(out_b.shape), (1, 3, 1, 32, 32))

            # Retire vae_b in SAME scope -> triggers native destroy & empties cache/consumers
            vae_b.first_stage_model._qf.destroy()
            self.assertIn(hid1, lib.destroyed_handles)
            self.assertEqual(self.qfh3._VAE_CACHE, {})
            self.assertEqual(self.qfh3._VAE_CONSUMERS, {})

            # Second destroy is idempotent
            before_cnt = len(lib.destroyed_handles)
            vae_b.first_stage_model._qf.destroy()
            self.assertEqual(len(lib.destroyed_handles), before_cnt)
        finally:
            vae_a.first_stage_model._qf.destroy()
            vae_b.first_stage_model._qf.destroy()
            vae_other.first_stage_model._qf.destroy()

    def test_w4_vae_retire_for_full_unload_multiconsumer_and_detach(self):
        """P09/P10 VAE arm: single-consumer zero-D2H retire on unload_all_models, multi-consumer preservation, dead sweep."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, dso_handle=0x2009)
        self.qfe._bind(lib)
        ckpt_s = self._write_ckpt("w4_single.safetensors", arch="sol", num_layers=2, include_encoder=False)
        ckpt_m = self._write_ckpt("w4_multi.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_s = self.qfh3.load_h3_comfy_vae(ckpt_s, device=torch.device("cuda", 0), dtype="fp16")
            vae_s_ref = self.qfh3.load_h3_comfy_vae(ckpt_s, device=torch.device("cuda", 0), dtype="fp16")

        try:
            # Outside unload_all_models: detach(True) uses unload_vram and keeps handle cached
            real_s1 = vae_s.first_stage_model._qf.ensure()
            hid_s1 = int(real_s1.vae.value)
            unloads_before = len(lib.unload_requests)
            vae_s.patcher.detach(unpatch_all=True)
            self.assertEqual(len(lib.unload_requests), unloads_before + 1)
            self.assertNotIn(hid_s1, lib.destroyed_handles)
            self.assertTrue(vae_s.first_stage_model._qf.materialized)

            # Inside unload_all_models (single consumer): detach(True) retires directly (0 unload_vram, _destroyed=False)
            unloads_before2 = len(lib.unload_requests)
            tok = self.qfe._enter_unload_all_models()
            try:
                vae_s.patcher.detach(unpatch_all=True)
            finally:
                self.qfe._exit_unload_all_models(tok)
            self.assertEqual(len(lib.unload_requests), unloads_before2)
            self.assertIn(hid_s1, lib.destroyed_handles)
            self.assertIsNone(vae_s.first_stage_model._qf._real)
            self.assertFalse(vae_s.first_stage_model._qf._destroyed)
            self.assertTrue(vae_s.patcher.is_clone(vae_s_ref.patcher))
            # Transparent rebuild on next ensure()
            real_s2 = vae_s.first_stage_model._qf.ensure()
            self.assertNotEqual(int(real_s2.vae.value), hid_s1)
            self.assertTrue(vae_s.patcher.is_clone(vae_s_ref.patcher))
        finally:
            vae_s.first_stage_model._qf.destroy()
            vae_s_ref.first_stage_model._qf.destroy()

        # Multi-consumer shared ckey: keep_requester_if_foreign prevents sibling poisoning across sequential detaches
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            va = self.qfh3.load_h3_comfy_vae(ckpt_m, device=torch.device("cuda", 0), dtype="fp16")
            vb = self.qfh3.load_h3_comfy_vae(ckpt_m, device=torch.device("cuda", 0), dtype="fp16")

        real_a = va.first_stage_model._qf.ensure()
        real_b = vb.first_stage_model._qf.ensure()
        self.assertIs(real_a, real_b)
        hid_m = int(real_a.vae.value)
        ckey_m = va.first_stage_model._qf._ckey

        tok_m = self.qfe._enter_unload_all_models()
        try:
            va.patcher.detach(unpatch_all=True)
            vb.patcher.detach(unpatch_all=True)
        finally:
            self.qfe._exit_unload_all_models(tok_m)
        # Neither consumer poisoned or destroyed the shared handle
        self.assertNotIn(hid_m, lib.destroyed_handles)
        self.assertFalse(va.first_stage_model._qf._destroyed)
        self.assertFalse(vb.first_stage_model._qf._destroyed)
        self.assertIsNotNone(real_a.vae)
        cons = [r() for r in self.qfh3._VAE_CONSUMERS.get(ckey_m, ()) if r() is not None]
        self.assertIn(va.first_stage_model._qf, cons)
        self.assertIn(vb.first_stage_model._qf, cons)
        del cons

        # Drop both consumers -> _dead_vae_handles_bytes reports (1, >0) and _sweep_dead_vae_handles destroys handle
        del va, vb, real_a, real_b
        gc.collect()
        cnt, held_b = self.qfh3._dead_vae_handles_bytes()
        self.assertEqual(cnt, 1)
        self.assertGreater(held_b, 0)
        self.qfh3._sweep_dead_vae_handles(None)
        self.assertIn(hid_m, lib.destroyed_handles)
        self.assertEqual(self.qfh3._VAE_CACHE, {})
        self.assertEqual(self.qfh3._dead_vae_handles_bytes(), (0, 0))

    def test_w4_vae_retire_for_full_unload_concurrent_ensure_no_poisoning(self):
        """W4 concurrency race + mutation: concurrent ensure() during real.destroy() never poisons _destroyed=True."""
        ckpt = self._write_ckpt("w4_race.safetensors", arch="sol", num_layers=2, include_encoder=False)

        def _run_race(retire_fn):
            lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, dso_handle=0x2019)
            self.qfe._bind(lib)
            destroy_entered = threading.Event()
            destroy_release = threading.Event()
            orig_impl_destroy = lib._impl_destroy

            def _blocking_destroy(handle):
                orig_impl_destroy(handle)
                if not destroy_entered.is_set():
                    destroy_entered.set()
                    destroy_release.wait(timeout=5.0)

            lib._impl_destroy = _blocking_destroy
            lib.qf_vae_destroy = _blocking_destroy

            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
                mock.patch.object(self.qfh3.QFLazyVaeEngine, "retire_for_full_unload", retire_fn),
            ):
                vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
                lz = vae.first_stage_model._qf
                try:
                    real1 = lz.ensure()
                    hid1 = int(real1.vae.value)
                    t1_out = {}

                    def _retirer():
                        t1_out["ret"] = lz.retire_for_full_unload()

                    t1 = threading.Thread(target=_retirer)
                    t1.start()
                    self.assertTrue(destroy_entered.wait(timeout=5.0))
                    # real1.vae is now None inside destroy() before t1 reacquires lz._lock
                    toctou_attached = lz._real is real1
                    t2_exc = None
                    real2 = None
                    try:
                        real2 = lz.ensure()
                    except Exception as exc:  # noqa: BLE001
                        t2_exc = exc
                    finally:
                        destroy_release.set()
                        t1.join(timeout=5.0)
                    if toctou_attached:
                        raise AssertionError("TOCTOU: retire left dying real1 attached during destroy()")
                    if t2_exc is not None:
                        raise t2_exc
                    if lz._destroyed:
                        raise AssertionError("lz._destroyed was poisoned to True")
                    if real2 is None or real2 is real1 or int(real2.vae.value) == hid1:
                        raise AssertionError("concurrent ensure() did not create a fresh live handle")
                    if lz._real is not real2:
                        raise AssertionError("t1 completion clobbered t2's newly created handle")
                finally:
                    lz.destroy()

        # Fixed implementation passes the concurrent race cleanly
        _run_race(self.qfh3.QFLazyVaeEngine.retire_for_full_unload)

        # Mutation: old TOCTOU code that kept self._real set until after _retire_vae_handle MUST fail RED
        def _buggy_retire(self_lz):
            with self_lz._lock:
                self_lz._drop_dead_real()
                if self_lz._destroyed or self_lz._real is None:
                    return False
                real = self_lz._real
                ckey = self_lz._ckey
            if ckey is None:
                return False
            if not self.qfh3._retire_vae_handle(ckey, requester=self_lz, keep_requester_if_foreign=True, expected_real=real):
                return False
            with self_lz._lock:
                if self_lz._real is real:
                    self_lz._real = None
                    self_lz._ckey = None
                    self_lz.capacity_bytes = 0
                    self_lz._destroyed = False
            return True

        with self.assertRaisesRegex(AssertionError, "TOCTOU: retire left dying real1 attached"):
            _run_race(_buggy_retire)


class TestComfyAtexitOrder(_AgileBaseTestCase):
    def test_single_atexit_lifo_order_isolation_and_epoch(self):
        """C15: Single qf_engine atexit, LIFO exit order in subprocess, error isolation, epoch race abort."""
        # 1. qf_h3_vae.py has ZERO atexit.register calls
        tree_h3 = ast.parse(read_logical_source(PLUGIN_ROOT, "qf_h3_vae.py"))
        for node in ast.walk(tree_h3):
            if isinstance(node, ast.Attribute) and node.attr == "register":
                if isinstance(node.value, ast.Name) and node.value.id == "atexit":
                    self.fail("qf_h3_vae.py must have ZERO atexit.register calls")

        # 2. qf_engine.py has ONLY one VAE atexit.register(_shutdown_all_vae_handles)
        tree_eng = ast.parse(read_logical_source(PLUGIN_ROOT, "qf_engine.py"))
        vae_atexit_fns = []
        for node in ast.walk(tree_eng):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "register"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "atexit"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and "vae" in node.args[0].id.lower()
            ):
                vae_atexit_fns.append(node.args[0].id)
        self.assertEqual(vae_atexit_fns, ["_shutdown_all_vae_handles"])

        # 3. Subprocess exit without destroy(): LIFO order + exception isolation + zero stderr
        script = textwrap.dedent(
            f"""
            import ctypes, importlib.util, sys, tempfile
            from pathlib import Path
            plugin_dir = Path({str(PLUGIN_ROOT)!r})
            pkg_name = "qf_atexit_sub_pkg"
            pkg_spec = importlib.util.spec_from_file_location(
                pkg_name, plugin_dir / "qf_capi.py"
            )
            # Load qf_engine and qf_h3_vae under a synthetic package to avoid noisy unrelated imports.
            import types
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(plugin_dir)]
            sys.modules[pkg_name] = pkg
            if str(plugin_dir) not in sys.path:
                sys.path.insert(0, str(plugin_dir))

            def _load_sub(mod_name):
                sp = importlib.util.spec_from_file_location(f"{{pkg_name}}.{{mod_name}}", plugin_dir / f"{{mod_name}}.py")
                m = importlib.util.module_from_spec(sp)
                sys.modules[f"{{pkg_name}}.{{mod_name}}"] = m
                setattr(pkg, mod_name, m)
                sp.loader.exec_module(m)
                return m

            qfe = _load_sub("qf_engine")
            qfh3 = _load_sub("qf_h3_vae")

            class _ExitLib:
                def __init__(self):
                    self.next_id = 100
                def qf_set_host_oom_reclaim_cb(self, cb, ud):
                    self._oom = cb
                    return 0
                def _unregister_host_oom(self):
                    print("unreg_oom", flush=True)
                def qf_last_error(self):
                    return b""
                def qf_vae_estimate_vram(self, p, est):
                    return 0
                def qf_vae_create(self, p, out):
                    self.next_id += 1
                    out._obj.value = self.next_id
                    return 0
                def qf_vae_resident_vram_bytes(self, h, out):
                    out._obj.value = 1024
                    return 0
                def qf_vae_destroy(self, h):
                    hid = int(h.value if isinstance(h, ctypes.c_void_p) else h)
                    if hid == 101:
                        print("destroy_cached_boom", flush=True)
                        raise RuntimeError("boom during destroy")
                    tag = "destroy_cached_vae" if hid == 102 else "destroy_orphan_vae"
                    print(tag, flush=True)

            lib = _ExitLib()
            qfe._HOST_OOM_CB_REF = ctypes.c_void_p(1)
            qfe._HOST_OOM_CB_FN = lambda _a, _b: print("unreg_oom", flush=True) or 0
            qfe._CANCEL_CB_REF = ctypes.c_void_p(1)
            qfe._CANCEL_CB_FN = lambda _a, _b: print("unreg_cancel", flush=True) or 0
            import atexit
            atexit.register(qfe._unregister_host_oom_reclaim_cb)
            atexit.register(qfe._unregister_cancel_cb)

            tmp = tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False)
            tmp.write(b"0")
            tmp.close()
            try:
                cfg = {{"vae_arch": "minimax_h3_sol", "compute_dtype": "fp16", "attention_mode": "auto",
                       "offload_mode": "auto", "pinned_memory": False, "vram_budget_mb": 0,
                       "temporal_mode": "sol_aligned", "latents_mean": [0.0]*24, "latents_std": [1.0]*24}}
                # First handle raises on destroy (101) cached, second cached ok (102), third orphan uncached (103)
                eng_boom = qfe.QFVaeEngineHandle(lib, ctypes.c_void_p(101), device_id=0)
                eng_ok = qfe.QFVaeEngineHandle(lib, ctypes.c_void_p(102), device_id=0)
                eng_orphan = qfe.QFVaeEngineHandle(lib, ctypes.c_void_p(103), device_id=0)
                qfh3._VAE_CACHE[("k1",)] = eng_boom
                qfh3._VAE_CACHE[("k2",)] = eng_ok
                globals()["_keep_orphan"] = eng_orphan
            finally:
                Path(tmp.name).unlink(missing_ok=True)
            """
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "ignore::FutureWarning", "-c", script],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr!r}")
        self.assertEqual(proc.stderr, "")
        events = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(
            events,
            ["unreg_cancel", "unreg_oom", "destroy_cached_boom", "destroy_cached_vae", "destroy_orphan_vae"],
        )

        # 4. Epoch race abort during blocked qf_vae_create
        entered = threading.Event()
        release = threading.Event()

        def _blocking_hook(_lib_obj):
            entered.set()
            release.wait(timeout=5.0)

        lib_race = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, create_hook=_blocking_hook)
        self.qfe._bind(lib_race)
        ckpt = self._write_ckpt("c15_race.safetensors", arch="sol", num_layers=2, include_encoder=False)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_race),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_race, _, _, _ = self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), dtype="fp16")

        race_errs = []

        def _create_thread():
            try:
                m_race._qf.ensure()
            except BaseException as exc:  # noqa: BLE001
                race_errs.append(exc)

        th = threading.Thread(target=_create_thread)
        th.start()
        self.assertTrue(entered.wait(timeout=5.0))
        self.qfh3._drain_vae_cache_for_shutdown()
        release.set()
        th.join(timeout=5.0)
        self.assertEqual(len(race_errs), 1)
        self.assertIsInstance(race_errs[0], RuntimeError)
        self.assertEqual(len(lib_race.destroyed_handles), 1)
        self.assertEqual(lib_race.handles, {})
        self.assertEqual(self.qfh3._VAE_CACHE, {})


class TestComfyConfigValidation(_AgileBaseTestCase):
    def test_explicit_defaults_overrides_and_rejections(self):
        """C16: Default/override serialization & strict rejection of bools, invalid strings, out-of-range, NaN."""
        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib)
        ckpt = self._write_ckpt("c16.safetensors", arch="sol", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_def, _, _, _ = self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            m_def._qf.ensure()
            cfg_def = lib.created_configs[-1]["config"]
            self.assertIs(cfg_def["pinned_memory"], False)
            self.assertEqual(cfg_def["offload_mode"], "auto")
            self.assertEqual(cfg_def["vram_budget_mb"], 0)
            m_def._qf.destroy()

            for om in ("resident", "block_offload"):
                lib.created_configs.clear()
                m_ovr, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt,
                    device=torch.device("cuda", 0),
                    dtype="fp16",
                    pinned_memory=True,
                    offload_mode=om,
                    vram_budget_mb=2048,
                    lazy=False,
                )
                cfg_ovr = lib.created_configs[-1]["config"]
                self.assertIs(cfg_ovr["pinned_memory"], True)
                self.assertEqual(cfg_ovr["offload_mode"], om)
                self.assertEqual(cfg_ovr["vram_budget_mb"], 2048)
                m_ovr._qf.destroy()

            lib.created_configs.clear()
            for bad_pm in (0, 1, "false", None):
                with self.assertRaises(ValueError):
                    self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), pinned_memory=bad_pm)
            for bad_om in ("AUTO", " auto ", "cpu", "", None, 1):
                with self.assertRaises(ValueError):
                    self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), offload_mode=bad_om)
            for bad_mb in (-1, True, False, 1.5, "0", 1 << 44):
                with self.assertRaises(ValueError):
                    self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), vram_budget_mb=bad_mb)
            for bad_lazy in (0, 1, "true", None):
                with self.assertRaises(ValueError):
                    self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), lazy=bad_lazy)
            self.assertEqual(lib.created_configs, [])

        with self.assertRaises(ValueError):
            self.qfe.make_vae_create_params(weights_path=str(ckpt), device_id=True)
        with self.assertRaises(ValueError):
            self.qfe.make_vae_create_params(weights_path=str(ckpt), device_id=0, config_json={"x": float("nan")})


class TestComfySelectiveSafeOpen(_AgileBaseTestCase):
    def test_selective_safe_open_cuda_encode_and_cloned_patcher_size(self):
        """C17: Zero load_file, exact decoder/encoder safe_open allowlists, CoreModelPatcher clones, CUDA encode."""
        tree_h3 = ast.parse(read_logical_source(PLUGIN_ROOT, "qf_h3_vae.py"))
        for node in ast.walk(tree_h3):
            if isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "load_file", msg="qf_h3_vae.py must not reference load_file")
            elif isinstance(node, ast.Attribute):
                self.assertNotEqual(node.attr, "load_file", msg="qf_h3_vae.py must not reference load_file")

        from safetensors import safe_open as real_safe_open  # noqa: PLC0415
        import safetensors as st_mod  # noqa: PLC0415
        import comfy.model_patcher as mp_mod  # noqa: PLC0415

        cases = [
            ("sol_dec.safetensors", {"arch": "sol", "decoder_prefix": "decoder.", "quant_conv_prefix": "decoder.", "post_quant_conv_prefix": "decoder.", "include_encoder": True}),
            ("sol_root.safetensors", {"arch": "sol", "decoder_prefix": "", "quant_conv_prefix": "", "post_quant_conv_prefix": None, "include_encoder": True}),
            ("vit3d_dec.safetensors", {"arch": "vit3d", "decoder_prefix": "decoder.", "quant_conv_prefix": "decoder.", "post_quant_conv_prefix": "decoder.", "include_encoder": True}),
            ("vit2d_nobias.safetensors", {"arch": "vit2d", "vae_ratio_t": 1, "post_quant_conv_ndim": 4, "conv_in_ndim": 5, "quant_conv_ndim": 5, "include_mask_token": True, "omit_quant_conv_bias": True, "omit_post_quant_conv_bias": True, "include_encoder": True}),
            ("ph3_root.safetensors", {"arch": "ph3_vit", "vae_ratio_t": 1, "quant_conv_prefix": "", "post_quant_conv_prefix": "", "include_encoder": True}),
        ]
        for fname, kw in cases:
            with self.subTest(case=fname):
                ckpt = self._write_ckpt(fname, num_layers=2, **kw)
                read_keys = []
                exits = []

                class _SpySafeOpen:
                    def __init__(self, path, *args, **kwargs):
                        self._inner = real_safe_open(path, *args, **kwargs)
                    def __enter__(self):
                        self._ctx = self._inner.__enter__()
                        return self
                    def __exit__(self, exc_type, exc, tb):
                        exits.append(exc_type)
                        return self._inner.__exit__(exc_type, exc, tb)
                    def keys(self):
                        return self._ctx.keys()
                    def metadata(self):
                        return self._ctx.metadata()
                    def get_tensor(self, key):
                        read_keys.append(key)
                        return self._ctx.get_tensor(key)

                target_dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
                target_dt = "bf16" if target_dev.type == "cuda" else "fp32"
                with (
                    mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}),
                    mock.patch.object(st_mod, "safe_open", _SpySafeOpen),
                ):
                    vae = self.qfh3.load_h3_comfy_vae(ckpt, device=target_dev, dtype=target_dt)

                m = vae.first_stage_model
                self.assertIsNone(m.encoder)
                self.assertIsNone(m.quant_conv)
                self.assertIs(type(vae.patcher), mp_mod.CoreModelPatcher)
                self.assertFalse(any(k.startswith("encoder.") for k in read_keys))
                self.assertFalse(any(k.startswith(("quant_conv.", "decoder.quant_conv.")) for k in read_keys))
                self.assertFalse(any(k.endswith((".comfy_quant", "mask_token", "latents_mean", "latents_std")) for k in read_keys))

                c1 = vae.patcher.clone()
                c2 = c1.clone()
                cold_sz = vae.patcher.model_size()
                self.assertEqual(c1.model_size(), cold_sz)
                self.assertEqual(c2.model_size(), cold_sz)

                read_keys.clear()
                cpu_px = torch.randn((1, 3, 1, 32, 32), dtype=torch.float32) * 0.1
                with mock.patch.object(st_mod, "safe_open", _SpySafeOpen):
                    if kw["arch"] == "vit3d":
                        moments = m._encode_moments(cpu_px.to(device=target_dev))
                        self.assertEqual(tuple(moments.shape), (1, 48, 1, 2, 2))
                    else:
                        z = m.encode(cpu_px, device=target_dev)
                        self.assertEqual(tuple(z.shape), (1, 24, 1, 2, 2))
                        zt = m.encode_tiled(cpu_px.to(device=target_dev), tile_x=32, tile_y=32, overlap=0)
                        self.assertEqual(tuple(zt.shape), (1, 24, 1, 2, 2))

                self.assertGreater(len(read_keys), 0)
                self.assertTrue(all(k.startswith("encoder.") or k.endswith(("quant_conv.weight", "quant_conv.bias")) for k in read_keys))
                self.assertFalse(any(k.startswith("decoder.") and "quant_conv" not in k for k in read_keys))
                self.assertIsNotNone(m.encoder)
                self.assertIsNotNone(m.quant_conv)
                expected_dt = torch.bfloat16 if target_dev.type == "cuda" else torch.float32
                self.assertEqual(m.encoder.conv_in.weight.device, target_dev)
                self.assertEqual(m.encoder.conv_in.weight.dtype, expected_dt)
                self.assertEqual(m.quant_conv.weight.device, target_dev)
                self.assertEqual(m.quant_conv.weight.dtype, expected_dt)
                self.assertEqual(vae.patcher.model_size(), c1.model_size())
                self.assertEqual(vae.patcher.model_size(), c2.model_size())
                self.assertGreater(vae.patcher.model_size(), cold_sz)
                self.assertTrue(all(e is None for e in exits))

        # 4D 2D-conv encoder checkpoint still skips encoder at load time & refuses encode() without touching weights
        ckpt_4d = self._write_ckpt(
            "vit2d_4d_enc.safetensors",
            arch="vit2d",
            vae_ratio_t=1,
            num_layers=2,
            post_quant_conv_ndim=4,
            conv_in_ndim=4,
            quant_conv_ndim=4,
            include_mask_token=True,
            include_encoder=True,
        )
        with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}):
            vae_4d = self.qfh3.load_h3_comfy_vae(ckpt_4d, device=torch.device("cpu"), dtype="fp32")
        self.assertIsNone(vae_4d.first_stage_model.encoder)
        with self.assertRaises(ValueError):
            vae_4d.first_stage_model.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))

        # Verify __exit__ runs on exception and dir / broken symlink rejected before safe_open
        ckpt_err = self._write_ckpt("c17_err.safetensors", arch="sol", num_layers=2, include_encoder=True)
        exit_types = []

        class _BoomSafeOpen:
            def __init__(self, path, *args, **kwargs):
                self._inner = real_safe_open(path, *args, **kwargs)
            def __enter__(self):
                self._ctx = self._inner.__enter__()
                return self
            def __exit__(self, exc_type, exc, tb):
                exit_types.append(exc_type)
                return self._inner.__exit__(exc_type, exc, tb)
            def keys(self):
                return self._ctx.keys()
            def get_tensor(self, _k):
                raise RuntimeError("boom in get_tensor")

        with (
            mock.patch.object(st_mod, "safe_open", _BoomSafeOpen),
            self.assertRaisesRegex(RuntimeError, "boom in get_tensor"),
        ):
            self.qfh3._load_selective_safetensors(ckpt_err, lambda _k: True)
        self.assertEqual(exit_types, [RuntimeError])

        bad_dir = self.tmp_dir / "not_a_file.safetensors"
        bad_dir.mkdir()
        bad_sym = self.tmp_dir / "broken.safetensors"
        os.symlink(str(self.tmp_dir / "missing.safetensors"), bad_sym)
        with mock.patch.object(st_mod, "safe_open", side_effect=AssertionError("safe_open must not be called")):
            with self.assertRaises(ValueError):
                self.qfh3._load_selective_safetensors(bad_dir, lambda _k: True)
            with self.assertRaises(ValueError):
                self.qfh3._load_selective_safetensors(bad_sym, lambda _k: True)

    def test_detect_and_load_vae_reads_zero_weight_payload(self):
        """C18: detect_h3_vae_checkpoint & load_h3_comfy_vae(lazy=True) read zero weight/encoder matrix payload."""
        ckpt = self._write_ckpt("c18_zero_io.safetensors", arch="sol", num_layers=2, include_encoder=True)
        raw = ckpt.read_bytes()
        hlen = int.from_bytes(raw[:8], "little")
        data_start = 8 + hlen
        hdr = json.loads(raw[8:data_start].decode("utf-8"))
        forbidden_ranges = []
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            if k.endswith((".comfy_quant", ".weight_scale", "latents_mean", "latents_std")):
                continue
            if k.endswith(".weight") or k.startswith("encoder."):
                a, b = info["data_offsets"]
                forbidden_ranges.append((k, data_start + a, data_start + b))
        self.assertGreater(len(forbidden_ranges), 0)

        read_intervals = []
        orig_fdopen = os.fdopen

        def _spy_fdopen(fd, *args, **kwargs):
            fh = orig_fdopen(fd, *args, **kwargs)
            orig_read = fh.read

            class _ReaderProxy:
                def __init__(self, inner):
                    self._inner = inner
                def seek(self, *a, **kw):
                    return self._inner.seek(*a, **kw)
                def read(self, n=-1):
                    pos0 = self._inner.tell()
                    out = orig_read(n)
                    pos1 = pos0 + len(out)
                    if out:
                        read_intervals.append((pos0, pos1))
                    return out
                def close(self):
                    return self._inner.close()
                def fileno(self):
                    return self._inner.fileno()

            return _ReaderProxy(fh)

        lib = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib)
        with (
            mock.patch.object(os, "fdopen", _spy_fdopen),
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            vae.first_stage_model._qf.destroy()

        self.assertGreater(len(read_intervals), 0)
        for r0, r1 in read_intervals:
            for k, w0, w1 in forbidden_ranges:
                self.assertFalse(r0 < w1 and w0 < r1, msg=f"read [{r0},{r1}) overlapped weight {k} [{w0},{w1})")


class TestComfyAgileMutations(_AgileBaseTestCase):
    def _assert_test_fails(self, test_cls, test_name):
        suite = unittest.TestSuite([test_cls(test_name)])
        buf = open(os.devnull, "w", encoding="utf-8")
        try:
            res = unittest.TextTestRunner(stream=buf, verbosity=0).run(suite)
        finally:
            buf.close()
        self.assertFalse(
            res.wasSuccessful(),
            msg=f"Mutation failed to turn {test_cls.__name__}.{test_name} RED",
        )

    def _patch_qfh3_fn(self, name, mutator):
        fn = getattr(self.qfh3, name)
        src = textwrap.dedent(inspect.getsource(fn))
        mut_src = mutator(src)
        self.assertNotEqual(mut_src, src, msg=f"Mutator did not change {name}")
        ns = {}
        exec(compile(mut_src, f"<mut_{name}>", "exec"), getattr(fn, "__globals__", self.qfh3.__dict__), ns)
        return mock.patch.object(self.qfh3, name, ns[name])

    def _patch_method(self, cls, name, mutator, *, extra_globals=None):
        fn = getattr(cls, name)
        src = textwrap.dedent(inspect.getsource(fn))
        mut_src = mutator(src)
        self.assertNotEqual(mut_src, src, msg=f"Mutator did not change {cls.__name__}.{name}")
        g = dict(getattr(fn, "__globals__", self.qfh3.__dict__))
        if extra_globals:
            g.update(extra_globals)
        ns = {}
        exec(compile(mut_src, f"<mut_{cls.__name__}_{name}>", "exec"), g, ns)
        return mock.patch.object(cls, name, ns[name])

    def test_mutations_turn_red(self):
        """C19-C27: All 12 agile loading mutation arms CM1-CM12 kill their respective contracts."""
        # CM1: default lazy=True -> lazy=False on load_h3_comfy_vae kills C03 & on load_h3_vae_model eagerly creates
        with self._patch_qfh3_fn(
            "load_h3_comfy_vae", lambda s: s.replace("lazy=True,", "lazy=False,", 1)
        ):
            self._assert_test_fails(TestComfyColdEstimate, "test_cold_model_size_memory_required_and_cache")
        with self._patch_qfh3_fn(
            "load_h3_vae_model", lambda s: s.replace("lazy=True,", "lazy=False,", 1)
        ):
            lib_cm1 = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
            self.qfe._bind(lib_cm1)
            ckpt_cm1 = self._write_ckpt("cm1_eager.safetensors", arch="sol", num_layers=2, include_encoder=False)
            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib_cm1),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                m_cm1, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_cm1, device=torch.device("cuda", 0), dtype="fp16")
                self.assertEqual(len(lib_cm1.created_configs), 1)
                m_cm1._qf.destroy()

        # CM2: pinned_memory default False -> True kills C16
        with self._patch_qfh3_fn(
            "load_h3_vae_model", lambda s: s.replace("pinned_memory=False,", "pinned_memory=True,", 1)
        ):
            self._assert_test_fails(TestComfyConfigValidation, "test_explicit_defaults_overrides_and_rejections")

        # CM3: offload_mode default 'auto' -> 'resident' kills C16
        with self._patch_qfh3_fn(
            "load_h3_vae_model", lambda s: s.replace('offload_mode="auto",', 'offload_mode="resident",', 1)
        ):
            self._assert_test_fails(TestComfyConfigValidation, "test_explicit_defaults_overrides_and_rejections")

        # CM4: QFLazyVaeEngine.resident_vram_bytes / unload_vram calling ensure() kills C07
        with self._patch_method(
            self.qfh3.QFLazyVaeEngine,
            "resident_vram_bytes",
            lambda s: s.replace(
                "        if self._destroyed or self._real is None:\n            return 0",
                "        if self._real is None:\n            self.ensure()",
                1,
            ),
        ):
            self._assert_test_fails(TestComfyColdNoOp, "test_cold_lifecycle_ops_and_vae_encode_never_create")
        with self._patch_method(
            self.qfh3.QFLazyVaeEngine,
            "unload_vram",
            lambda s: s.replace(
                "        if self._destroyed or self._real is None:\n            return 0",
                "        if self._real is None:\n            self.ensure()",
                1,
            ),
        ):
            self._assert_test_fails(TestComfyColdNoOp, "test_cold_lifecycle_ops_and_vae_encode_never_create")

        # CM5: QFVaeEngineHandle.unload_vram checking self.vae is None BEFORE _validate_uint64_bytes kills C08
        cls_h = self.qfe.QFVaeEngineHandle
        h_src = textwrap.dedent(inspect.getsource(cls_h.unload_vram))
        target_h = (
            "    req = _validate_uint64_bytes(bytes_requested)\n"
            "    vae = self._begin_native_call(allow_none=True)\n"
            "    if vae is None:\n"
            "        return 0"
        )
        self.assertIn(target_h, h_src)
        mut_h = h_src.replace(
            target_h,
            "    vae = self._begin_native_call(allow_none=True)\n"
            "    if vae is None:\n"
            "        return 0\n"
            "    req = _validate_uint64_bytes(bytes_requested)",
            1,
        )
        ns_h = {}
        exec(compile(mut_h, "<mut_cm5>", "exec"), getattr(cls_h.unload_vram, "__globals__", self.qfe.__dict__), ns_h)
        with mock.patch.object(cls_h, "unload_vram", ns_h["unload_vram"]):
            self._assert_test_fails(TestComfyColdNoOp, "test_cold_and_destroyed_unload_validation_and_device_mismatch")

        # CM6: _ensure_native_handle_or_fallback ignoring _require_native kills C11
        with self._patch_method(
            self.qfh3._QuantFuncNativeVaeModel,
            "_ensure_native_handle_or_fallback",
            lambda s: s.replace("if self._require_native:", "if False:", 1),
        ):
            self._assert_test_fails(
                TestComfyLazyDecodeAndFallback, "test_lazy_unsupported_fallback_tiling_vram_accounting_and_unload"
            )

        # CM7: decode_tiled fallback passing 0 instead of tile_x/tile_y (None) kills C11
        with self._patch_method(
            self.qfh3._QuantFuncNativeVaeModel,
            "decode_tiled",
            lambda s: s.replace(
                "            tile_x=tile_x,\n            tile_y=tile_y,",
                "            tile_x=0,\n            tile_y=0,",
                1,
            ),
        ):
            self._assert_test_fails(
                TestComfyLazyDecodeAndFallback, "test_lazy_unsupported_fallback_tiling_vram_accounting_and_unload"
            )

        # CM8: _vae_cache_key dropping st_mtime_ns kills C13
        with self._patch_qfh3_fn(
            "_vae_cache_key", lambda s: s.replace("        int(st.st_mtime_ns),\n", "", 1)
        ):
            self._assert_test_fails(TestComfyHotCache, "test_hot_cache_hit_invalidation_sweep_and_bound")

        # CM9: _retire_vae_handle skipping requester unsubscribe or foreign consumer guard kills C14
        with self._patch_qfh3_fn(
            "_retire_vae_handle",
            lambda s: s.replace("(requester is None or obj is not requester)", "True", 1),
        ):
            self._assert_test_fails(TestComfyHotCache, "test_shared_consumer_unsub_retire_destroy_and_is_clone")
        with self._patch_qfh3_fn(
            "_retire_vae_handle",
            lambda s: s.replace(
                "            if refs:\n                _h3a._VAE_CONSUMERS[ckey] = refs\n                return False",
                "            if False:\n                pass",
                1,
            ),
        ):
            self._assert_test_fails(TestComfyHotCache, "test_shared_consumer_unsub_retire_destroy_and_is_clone")

        # CM10: allowlists leaking decoder.quant_conv.weight or decoder.x_embedder.weight kill C17
        with self._patch_qfh3_fn(
            "_decoder_tensor_keys",
            lambda s: s.replace('keys.add(f"{spec.post_quant_conv_prefix}post_quant_conv.bias")', 'keys.add(f"{spec.post_quant_conv_prefix}post_quant_conv.bias"); keys.add("decoder.quant_conv.weight")', 1),
        ):
            self._assert_test_fails(TestComfySelectiveSafeOpen, "test_selective_safe_open_cuda_encode_and_cloned_patcher_size")
        with self._patch_qfh3_fn(
            "_load_encoder_tensors_selective",
            lambda s: s.replace('lambda k: k.startswith("encoder.") or k == qc_w or k == qc_b', 'lambda k: k.startswith("encoder.") or k == qc_w or k == qc_b or k == "decoder.x_embedder.weight"', 1),
        ):
            self._assert_test_fails(TestComfySelectiveSafeOpen, "test_selective_safe_open_cuda_encode_and_cloned_patcher_size")

        # CM11: validate_pinned_memory accepting bool-like ints via bool(v) kills C16
        with self._patch_qfh3_fn(
            "validate_pinned_memory",
            lambda s: "def validate_pinned_memory(pinned_memory):\n    return bool(pinned_memory)\n",
        ):
            self._assert_test_fails(TestComfyConfigValidation, "test_explicit_defaults_overrides_and_rejections")

        # CM12: _QuantFuncNativeVaePatcher.partially_unload broken in EITHER condition
        #       (want > freed_torch -> freed_torch == 0, OR re-adding comfy_patched_weights == True) kills C11
        lib_tmp = _AgileMockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib_tmp)
        ckpt_tmp = self._write_ckpt("cm12.safetensors", arch="sol", num_layers=2, include_encoder=False)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_tmp),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_tmp = self.qfh3.load_h3_comfy_vae(ckpt_tmp, device=torch.device("cuda", 0), dtype="fp16")
        native_patcher_cls = type(vae_tmp.patcher)
        vae_tmp.first_stage_model._qf.destroy()

        with self._patch_method(
            native_patcher_cls,
            "partially_unload",
            lambda s: s.replace(
                "super().partially_unload(",
                "super(_OrigNativePatcher, self).partially_unload(",
            ).replace("want > freed_torch", "freed_torch == 0", 1),
            extra_globals={"_OrigNativePatcher": native_patcher_cls},
        ):
            self._assert_test_fails(
                TestComfyLazyDecodeAndFallback, "test_lazy_unsupported_fallback_tiling_vram_accounting_and_unload"
            )

        with self._patch_method(
            native_patcher_cls,
            "partially_unload",
            lambda s: s.replace(
                "super().partially_unload(",
                "super(_OrigNativePatcher, self).partially_unload(",
            ).replace(
                "if not has_on_other:",
                "if not has_on_other or getattr(m, 'comfy_patched_weights', False) is not True:",
                1,
            ),
            extra_globals={"_OrigNativePatcher": native_patcher_cls},
        ):
            self._assert_test_fails(
                TestComfyLazyDecodeAndFallback, "test_lazy_unsupported_fallback_tiling_vram_accounting_and_unload"
            )


class TestCrossStageVramEviction(_AgileBaseTestCase):
    def test_h3_vae_memory_used_caps_and_evicts_idle_dit_before_decode(self):
        """Pillar 1: H3 VAE reports real weights+work+reserve (85% cap on 6G/8G), preserves 0B lazy, evicts idle DiT before decode."""
        state = {"phys_free": 1 * _GIB, "torch_cache": 0, "free_at_decode": None, "soft_empty": 0}
        total_48g = int(45.5 * _GIB)
        dit_bytes = int(22.6 * _GIB)
        clip_bytes = int(21.6 * _GIB)

        class _DecodeSpyLib(_AgileMockEngineLibrary):
            def _impl_decode(self, handle, params_ptr):
                state["free_at_decode"] = state["phys_free"]
                return super()._impl_decode(handle, params_ptr)

        lib = _DecodeSpyLib(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            estimate_weights=700 * _MIB,
            estimate_min_offload=128 * _MIB,
            estimate_floor=256 * _MIB,
            resident_bytes=700 * _MIB,
        )
        self.qfe._bind(lib)
        ckpt = self._write_ckpt("p1_h3_evict.safetensors", arch="sol", num_layers=2, include_encoder=False)
        mm = self.env["mm"]
        cuda0 = torch.device("cuda", 0)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.object(mm, "get_total_memory", return_value=total_48g),
            mock.patch.object(mm, "extra_reserved_memory", return_value=400 * _MIB),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=cuda0, dtype="fp16")
            try:
                # 1. Lazy 0 B VRAM invariant before decode
                self.assertEqual(lib.created_configs, [])
                self.assertEqual(vae.patcher.loaded_size(), 0)
                est_720p = vae.memory_used_decode((1, 24, 21, 45, 80), torch.float16)
                self.assertGreaterEqual(est_720p, 5 * _GIB)
                self.assertEqual(lib.created_configs, [])
                self.assertEqual(len(lib.estimate_calls), 1)

                # 2. 6 GB / 8 GB GPU cap <= 85% of total VRAM (zero OOM)
                for tier_gb in (6, 8):
                    tier_b = tier_gb * _GIB
                    with mock.patch.object(mm, "get_total_memory", return_value=tier_b):
                        dec_cap = vae.memory_used_decode((1, 24, 21, 90, 160), torch.float16)
                        enc_cap = vae.memory_used_encode((1, 3, 81, 1080, 1920), torch.float16)
                    self.assertLessEqual(dec_cap, (tier_b * 85) // 100)
                    self.assertLessEqual(enc_cap, (tier_b * 85) // 100)
                self.assertEqual(lib.created_configs, [])

                # 3. 48 GB co-residency bug: DiT 22.6G + CLIP 21.6G with 1G free -> evicted before qf_vae_decode
                class _IdleLM:
                    def __init__(self, name, size_b):
                        self.model = type(
                            "_P",
                            (),
                            {
                                "model": type("_M", (), {"name": name})(),
                                "load_device": cuda0,
                                "model_size": lambda _s: size_b,
                                "loaded_size": lambda _s: self._loaded,
                                "is_clone": lambda _s, _o: False,
                            },
                        )()
                        self.device = cuda0
                        self.currently_used = False
                        self._total = size_b
                        self._loaded = size_b
                        self.full_unloads = 0

                    def is_dead(self):
                        return False

                    def model_loaded_memory(self):
                        return self._loaded

                    def model_offloaded_memory(self):
                        return max(0, self._total - self._loaded)

                    def model_unload(self, memory_to_free=None, unpatch_weights=True):
                        _ = unpatch_weights
                        if memory_to_free is not None and memory_to_free < self._loaded:
                            freed = min(self._loaded, int(memory_to_free))
                            self._loaded -= freed
                            state["torch_cache"] += freed
                            return False
                        state["torch_cache"] += self._loaded
                        self._loaded = 0
                        self.full_unloads += 1
                        return True

                dit_lm = _IdleLM("idle_dit", dit_bytes)
                clip_lm = _IdleLM("idle_clip", clip_bytes)
                vae_lm = type(
                    "_VaeLM",
                    (),
                    {
                        "model": vae.patcher,
                        "device": cuda0,
                        "currently_used": True,
                        "is_dead": lambda _s: False,
                        "model_loaded_memory": lambda _s: vae.patcher.loaded_size(),
                        "model_offloaded_memory": lambda _s: 0,
                        "model_unload": lambda _s, *a, **k: (_ for _ in ()).throw(AssertionError("VAE must not self-evict")),
                    },
                )()
                loaded_list = [vae_lm, dit_lm, clip_lm]

                def _sim_soft_empty():
                    state["soft_empty"] += 1
                    state["phys_free"] += state["torch_cache"]
                    state["torch_cache"] = 0

                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (state["phys_free"], total_48g)),
                    mock.patch.object(mm, "current_loaded_models", loaded_list),
                    mock.patch.object(mm, "free_memory", return_value=[]),
                    mock.patch.object(mm, "soft_empty_cache", side_effect=_sim_soft_empty),
                ):
                    z = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float16)
                    vae.first_stage_model.decode(z)

                self.assertGreaterEqual(state["free_at_decode"], 22 * _GIB)
                self.assertIn(vae_lm, loaded_list)
                self.assertGreaterEqual(dit_lm.full_unloads + clip_lm.full_unloads, 1)
                self.assertGreaterEqual(state["soft_empty"], 1)

                # 4. Mutation kill: disabling _reclaim_vram_for_op leaves phys_free stuck at 1 GiB at decode
                state["phys_free"] = 1 * _GIB
                state["torch_cache"] = 0
                state["free_at_decode"] = None
                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (state["phys_free"], total_48g)),
                    mock.patch.object(vae.first_stage_model, "_reclaim_vram_for_op", return_value=0),
                ):
                    vae.first_stage_model.decode(z)
                self.assertEqual(state["free_at_decode"], 1 * _GIB)
            finally:
                vae.first_stage_model._qf.destroy()


if __name__ == "__main__":
    unittest.main()
