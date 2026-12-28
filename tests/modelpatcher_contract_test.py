#!/usr/bin/env python3
"""Direct QFModelPatcher VRAM coexistence contract on ComfyUI's real ModelPatcher:
  - is_dynamic() is False;
  - loaded_size() reports qf_xfm_resident_vram_bytes;
  - partially_unload(n) delegates to qf_xfm_unload_vram(n) and returns freed bytes;
  - detach(False) preserves VRAM (clone handoff); detach(True) calls qf_xfm_unload_vram(QF_UINT64_MAX);
  - partially_load materializes lazy handle only and no retired ABI-2 quantfunc_resource_* symbol exists.

Run with COMFY_ROOT and its Python environment (CPU only)."""
import ast
import copy
import ctypes
import importlib
import json
import math
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

root = os.environ.get("COMFY_ROOT")
if not root or not (Path(root) / "comfy/model_management.py").is_file():
    print("[SKIP] modelpatcher_contract: set COMFY_ROOT to the tested host")
    raise SystemExit(77)
sys.path.insert(0, root)
_MP_TESTS_DIR = Path(__file__).resolve().parent
_MP_PLUGIN_ROOT = _MP_TESTS_DIR.parent
if str(_MP_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_MP_TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.model_management as mm  # noqa: E402
import torch  # noqa: E402

pkg = types.ModuleType("qf_modelpatcher_contract")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg
qfe = importlib.import_module("qf_modelpatcher_contract.qf_engine")
qfm = importlib.import_module("qf_modelpatcher_contract.qf_modelpatcher")

XFM_PTR = 17
GIB = 1 << 30
MIB = 1 << 20


def pc_engine_library():
    """Minimal 25-symbol PC Engine stub covering VRAM residency, session close & unload verbs."""
    lib = types.SimpleNamespace(held=1536, need=4096, unload_status=qfe.QF_OK,
                                session_open=False, calls=[])

    def resident(xfm, out_ptr):
        out_ptr._obj.value = lib.held
        return qfe.QF_OK

    def need(xfm, dims, ndim, out_ptr):
        out_ptr._obj.value = lib.need
        return qfe.QF_OK

    def session_end(sess):
        lib.calls.append(("qf_xfm_session_end", sess.value))
        lib.session_open = False
        return qfe.QF_OK

    def unload_vram(xfm, target_bytes, out_freed_ptr):
        lib.calls.append(("qf_xfm_unload_vram", xfm.value, target_bytes))
        if lib.session_open:
            return qfe.QF_ERR_BUSY
        if lib.unload_status != qfe.QF_OK:
            return lib.unload_status
        if target_bytes == qfe.QF_UINT64_MAX:
            freed = lib.held
        else:
            freed = min(target_bytes, 1000, lib.held)
        lib.held -= freed
        out_freed_ptr._obj.value = freed
        return qfe.QF_OK

    def destroy(xfm):
        lib.calls.append(("qf_xfm_destroy", xfm.value))
        lib.held = 0

    lib.qf_xfm_resident_vram_bytes = resident
    lib.qf_xfm_vram_need_bytes = need
    lib.qf_xfm_session_end = session_end
    lib.qf_xfm_unload_vram = unload_vram
    lib.qf_xfm_destroy = destroy
    lib.qf_last_error = lambda: b"QF:CA_UL_BUSY" if lib.session_open else b"session busy"
    return lib


class _ColdTorchModel(qfm.QFSessionModelMixin, torch.nn.Module):
    def __init__(self, lazy, with_weight=False):
        torch.nn.Module.__init__(self)
        self.device = torch.device("cpu")
        self._qf = lazy
        if with_weight:
            self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

    def memory_required(self, input_shape, cond_shapes=None, **_kw):
        return qfm.QFSessionModelMixin.memory_required(self, input_shape, cond_shapes=cond_shapes, **_kw)


def _load_plugin_module():
    plugin_pkg = "qf_modelpatcher_contract_plugin"
    if plugin_pkg in sys.modules:
        return sys.modules[plugin_pkg]
    spec = importlib.util.spec_from_file_location(
        plugin_pkg,
        Path(__file__).resolve().parents[1] / "__init__.py",
        submodule_search_locations=[str(Path(__file__).resolve().parents[1])],
    )
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[plugin_pkg] = plugin
    spec.loader.exec_module(plugin)
    return plugin


class ModelPatcherContract(unittest.TestCase):
    def setUp(self):
        self.lib = pc_engine_library()
        self.handle = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)
        self.model = torch.nn.Module()
        self.model.device = torch.device("cpu")
        self.model._qf = self.handle
        self.patcher = qfm.QFModelPatcher(self.model, torch.device("cpu"), torch.device("cpu"))

    def test_is_dynamic_is_false_and_no_abi2_patcher_exists(self):
        self.assertIs(self.patcher.is_dynamic(), False)
        self.assertFalse(hasattr(qfm, "QFNativeResourcePatcher"))
        self.assertFalse(hasattr(qfe, "NativeResource"))

    def test_loaded_size_and_partially_unload_delegate_to_qf_xfm_vram_verbs(self):
        self.assertEqual(self.patcher.loaded_size(), 1536)
        self.assertEqual(self.patcher.partially_unload(self.patcher.offload_device, 4096), 1000)
        self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, 4096)])
        self.assertEqual(self.patcher.loaded_size(), 536)

    def test_detach_preserves_vram_on_false_and_unloads_all_on_true(self):
        self.patcher.detach(False)
        self.assertEqual(self.lib.calls, [])
        self.assertEqual(self.patcher.loaded_size(), 1536)
        self.patcher.detach(True)
        self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX)])
        self.assertEqual(self.patcher.loaded_size(), 0)

    def test_partially_load_materializes_lazy_engine_without_abi2_verbs(self):
        materialized = []
        lazy = qfm.QFLazyEngine(lambda: (materialized.append(True) or self.handle, ("k",)))
        m = torch.nn.Module()
        m.device = torch.device("cpu")
        m._qf = lazy
        p = qfm.QFModelPatcher(m, torch.device("cpu"), torch.device("cpu"))
        self.assertEqual(p.loaded_size(), 0)
        p.partially_load(p.load_device, 4096)
        self.assertEqual(materialized, [True])
        self.assertEqual(p.loaded_size(), 1536)
        self.assertEqual(self.lib.calls, [])

    def test_partially_load_full_load_clamps_no_2x_double_count(self):
        self.patcher.partially_load(self.patcher.load_device, 10 ** 9)
        self.assertLessEqual(getattr(self.model, "model_loaded_weight_memory", 0), self.patcher.size)
        self.assertEqual(self.patcher.loaded_size(), 1536)

    def test_partially_load_device_mismatch_refused(self):
        with self.assertRaisesRegex(ValueError, "cannot migrate"):
            self.patcher.partially_load(torch.device("meta"), 4096)

    def test_partially_load_negative_extra_memory_delegates_unload(self):
        got = self.patcher.partially_load(self.patcher.load_device, -512)
        self.assertEqual(got, 0)
        self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, 512)])
        self.assertEqual(self.patcher.loaded_size(), 1536 - 512)

    def test_partially_unload_busy_logs_warning_and_returns_zero(self):
        self.lib.unload_status = qfe.QF_ERR_BUSY
        with self.assertLogs(qfm._log, level="WARNING") as logs:
            freed = self.patcher.partially_unload(self.patcher.offload_device, 4096)
        self.assertEqual(freed, 0)
        self.assertEqual(self.patcher.loaded_size(), 1536)
        self.assertTrue(any("busy" in line.lower() for line in logs.output))

    def test_cold_vram_with_real_loaded_model_is_1x_not_2x(self):
        resident_w = 14 * GIB
        min_offload = 4 * GIB
        work_floor = 1536 * MIB
        created = []
        lazy = qfm.QFLazyEngine(
            lambda: (created.append(1) or self.handle, ("k",)),
            estimate_cold=lambda: qfe.ColdNeed(resident_w, None, min_offload, work_floor),
        )
        m = _ColdTorchModel(lazy)
        p = qfm.QFModelPatcher(m, torch.device("cpu"), torch.device("cpu"))
        loaded = mm.LoadedModel(p)
        shape = [1, 16, 64, 64]
        comfy_side = m._qf_comfy_side_bytes(shape, None)

        self.assertEqual(p.model_size(), resident_w)
        self.assertEqual(p.loaded_size(), 0)
        self.assertEqual(loaded.model_memory_required(torch.device("cpu")), resident_w)
        mem_req = m.memory_required(shape)
        self.assertEqual(mem_req, comfy_side + work_floor)
        # ComfyUI load_models_gpu requests 1.1 * model_memory_required + memory_required: must be ~1.2x, never ~2.1x.
        free_target = int(loaded.model_memory_required(torch.device("cpu")) * 1.1) + mem_req
        self.assertGreater(free_target, resident_w)
        self.assertLess(free_target, int(resident_w * 1.4))
        self.assertEqual(created, [])

    def test_cold_estimate_passes_ui_api_key_and_preserves_all_three_fields(self):
        plugin = _load_plugin_module()
        captured = []

        def fake_estimate(params_ptr, est_ptr):
            p = params_ptr._obj
            captured.append(json.loads(p.config_json.decode("utf-8")))
            est_ptr._obj.resident_weight_bytes = 12 * GIB
            est_ptr._obj.min_offload_bytes = 3 * GIB
            est_ptr._obj.working_set_floor_bytes = 768 * MIB
            est_ptr._obj.recommended_offload_mode = 1
            return plugin.qfe.QF_OK

        fake_lib = types.SimpleNamespace(qf_xfm_estimate_vram=fake_estimate, qf_last_error=lambda: b"")
        with mock.patch.object(plugin.qfe, "_LIB", fake_lib), \
             mock.patch.object(plugin, "_read_auth", side_effect=lambda k=None: (k or "", "https://auth.example")):
            cold = plugin._estimate_engine("/m.safetensors", {"model_arch": "krea2"}, device_id=0,
                                           api_key="qf_ui_secret_key_12345")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["api_key"], "qf_ui_secret_key_12345")
        self.assertEqual(captured[0]["server_url"], "https://auth.example")
        self.assertEqual(cold.bytes, 12 * GIB)
        self.assertEqual(cold.resident_weight_bytes, 12 * GIB)
        self.assertEqual(cold.min_offload_bytes, 3 * GIB)
        self.assertEqual(cold.working_set_floor_bytes, 768 * MIB)
        self.assertEqual(cold.recommended_offload_mode, 1)
        self.assertIsNone(cold.note)

    def test_t6_clone_chain_adopt_and_partially_load_never_compound_native_vram(self):
        cpu = torch.device("cpu")
        h14 = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=14 * GIB)
        self.lib.held = 14 * GIB
        m = _ColdTorchModel(h14, with_weight=True)
        p0 = qfm.QFModelPatcher(m, cpu, cpu)
        p1 = p0.clone()
        p2 = p1.clone()
        p3 = p2.clone()
        for px in (p0, p1, p2, p3):
            self.assertEqual(px.model_size(), 16 + 14 * GIB)
            self.assertEqual(px.size, 16)

        p2.partially_load(cpu, 10 ** 12)
        self.assertEqual(m.model_loaded_weight_memory, 16)
        self.assertEqual(p2.loaded_size(), 16 + 14 * GIB)

        m_reb = _ColdTorchModel(h14, with_weight=True)
        rebuilt = qfm.QFModelPatcher(m_reb, cpu, cpu).adopt_comfy_state_from(p2)
        self.assertEqual(rebuilt.model_size(), 16 + 14 * GIB)
        self.assertEqual(rebuilt.size, 16)

        p_over = qfm.QFModelPatcher(m, cpu, cpu, size=999_999_999)
        self.assertEqual(p_over.size, 0)
        self.assertEqual(p_over.model_size(), 16 + 14 * GIB)
        self.assertEqual(p_over.size, 16)

        cuda0 = torch.device("cuda", 0)
        p_off = qfm.QFModelPatcher(m, cuda0, cpu)
        with mock.patch.object(qfm.comfy.model_patcher.ModelPatcher, "partially_unload", return_value=0) as pu:
            got = p_off.partially_load(cuda0, -512)
        self.assertEqual(got, 0)
        self.assertEqual(pu.call_args[0][0], cpu)

    def test_t8_should_autoload_for_estimate_and_cold_estimate_engine(self):
        plugin = _load_plugin_module()
        for dev, want in (
            (torch.device("cuda", 0), True),
            (torch.device("cpu"), False),
            (torch.device("mps"), False),
        ):
            with self.subTest(dev=dev):
                with mock.patch.object(mm, "get_torch_device", return_value=dev):
                    self.assertIs(plugin._should_autoload_for_estimate(), want)
        with mock.patch.object(mm, "get_torch_device", side_effect=RuntimeError("no dev")):
            self.assertIs(plugin._should_autoload_for_estimate(), False)

        def fake_est(params_ptr, est_ptr):
            est_ptr._obj.resident_weight_bytes = 23 * GIB
            est_ptr._obj.min_offload_bytes = 3 * GIB
            est_ptr._obj.working_set_floor_bytes = 1 * GIB
            est_ptr._obj.recommended_offload_mode = 1
            return plugin.qfe.QF_OK

        fake_lib = types.SimpleNamespace(qf_xfm_estimate_vram=fake_est, qf_last_error=lambda: b"")
        with mock.patch.object(plugin.qfe, "_LIB", None), \
             mock.patch.object(plugin.qfe, "_refuse_second_arch", lambda *_a, **_kw: None), \
             mock.patch.object(plugin, "_should_autoload_for_estimate", return_value=True), \
             mock.patch.object(plugin.qfe, "has_ready_so", return_value=True) as hrs, \
             mock.patch.object(plugin.qfe, "load_lib", return_value=fake_lib) as ll, \
             mock.patch.object(plugin, "_read_auth", return_value=("", "https://auth.example")):
            cold = plugin._estimate_engine("/m.safetensors", {"model_arch": "minimax_h3"}, device_id=1)
        hrs.assert_called_once_with(device_id=1)
        ll.assert_called_once_with(device_id=1)
        self.assertEqual(cold, plugin.qfe.ColdNeed(23 * GIB, None, 3 * GIB, 1 * GIB, 1))

        for auto, ready in ((False, True), (True, False)):
            with mock.patch.object(plugin.qfe, "_LIB", None), \
                 mock.patch.object(plugin, "_should_autoload_for_estimate", return_value=auto), \
                 mock.patch.object(plugin.qfe, "has_ready_so", return_value=ready), \
                 mock.patch.object(plugin.qfe, "load_lib") as ll2:
                cold2 = plugin._estimate_engine("/m.safetensors", device_id=0)
            ll2.assert_not_called()
            self.assertEqual(cold2, plugin.qfe.ColdNeed(None, None))

        with mock.patch.object(plugin.qfe, "_LIB", None), \
             mock.patch.object(plugin, "_should_autoload_for_estimate", return_value=True), \
             mock.patch.object(plugin.qfe, "has_ready_so", return_value=True), \
             mock.patch.object(plugin.qfe, "load_lib", side_effect=RuntimeError("not ready")):
            cold3 = plugin._estimate_engine("/m.safetensors", device_id=0)
        self.assertIsNone(cold3.bytes)
        self.assertIn("engine library not ready (RuntimeError: not ready)", cold3.note)

    def test_t9_model_size_cuda_budget_and_get_total_memory_fallback(self):
        cuda0 = torch.device("cuda", 0)
        cpu = torch.device("cpu")
        cold = qfe.ColdNeed(23 * GIB, None, 3 * GIB, 1 * GIB, 1)
        lazy_b = qfm.QFLazyEngine(lambda: (self.handle, ("k",)), estimate_cold=lambda: cold,
                                  vram_budget_bytes=8 * GIB)
        m = _ColdTorchModel(lazy_b, with_weight=True)
        p_cuda = qfm.QFModelPatcher(m, cuda0, cpu)
        with mock.patch.object(qfm.comfy.model_management, "get_total_memory", return_value=24 * GIB) as gtm:
            sz = p_cuda.model_size()
        gtm.assert_called_once_with(cuda0)
        self.assertEqual(sz, 16 + ((8 * GIB * 17) // 20 - 1 * GIB))

        lazy_nb = qfm.QFLazyEngine(lambda: (self.handle, ("k",)), estimate_cold=lambda: cold, vram_budget_bytes=0)
        m2 = _ColdTorchModel(lazy_nb, with_weight=True)
        p_cuda2 = qfm.QFModelPatcher(m2, cuda0, cpu)
        with mock.patch.object(qfm.comfy.model_management, "get_total_memory", side_effect=RuntimeError("cuda err")):
            sz_fb = p_cuda2.model_size()
        self.assertEqual(sz_fb, 16 + 3 * GIB)

        p_cpu = qfm.QFModelPatcher(m2, cpu, cpu)
        with mock.patch.object(qfm.comfy.model_management, "get_total_memory") as gtm_cpu:
            sz_cpu = p_cpu.model_size()
        gtm_cpu.assert_not_called()
        self.assertEqual(sz_cpu, 16 + 3 * GIB)

    def test_t10_and_t15_lazy_destroy_clears_ledger_and_detach_controls_scratch(self):
        h1 = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)
        h2 = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(XFM_PTR + 1), capacity_bytes=8192)
        handles = [h1, h2]
        lazy = qfm.QFLazyEngine(lambda: (handles.pop(0), ("k",)), vram_budget_bytes=8 * GIB)
        self.assertEqual(lazy.vram_budget_bytes, 8 * GIB)
        lazy.ensure()
        self.assertEqual(lazy.capacity_bytes, 4096)
        self.assertEqual(lazy.host_weight_bytes, 4096)

        h1.destroy()
        self.assertIsNone(lazy.ensure_if_cached())
        self.assertIsNone(lazy.capacity_bytes)
        self.assertIsNone(lazy.host_weight_bytes)

        lazy.capacity_bytes = 9999
        lazy.host_weight_bytes = 9999
        lazy.ensure()
        self.assertEqual(lazy.capacity_bytes, 8192)
        self.assertEqual(lazy.host_weight_bytes, 8192)

        m = _ColdTorchModel(lazy)
        m._out = torch.ones(2, 2)
        m._out_video = torch.ones(2, 2)
        m._out_audio = torch.ones(2, 2)
        p = qfm.QFModelPatcher(m, torch.device("cpu"), torch.device("cpu"))
        p.detach(False)
        self.assertIsNotNone(m._out)
        self.assertIsNotNone(m._out_video)
        self.assertIsNotNone(m._out_audio)
        p.detach(True)
        self.assertIsNone(m._out)
        self.assertIsNone(m._out_video)
        self.assertIsNone(m._out_audio)

    def test_t8b_headless_multi_gpu_engine_recipe_device_id(self):
        import hashlib
        import tempfile

        plugin = _load_plugin_module()
        pqfe = plugin.qfe
        plat = pqfe._engine_platform()
        self.assertIsNotNone(plat)
        host_name = plat["hosts"][13]
        host_bytes = b"HOST86"
        sha_map = {host_name: hashlib.sha256(host_bytes).hexdigest()}

        with tempfile.TemporaryDirectory() as td:
            pair = Path(td) / "0.0.14-sm86-cu13"
            pair.mkdir(parents=True, exist_ok=True)
            (pair / host_name).write_bytes(host_bytes)
            kern_name = None
            if plat["kernel"]:
                kern_name = pqfe._kernel_filename(13)
                kern_bytes = b"KERN86"
                (pair / kern_name).write_bytes(kern_bytes)
                sha_map[kern_name] = hashlib.sha256(kern_bytes).hexdigest()
            marker = {
                "version": "0.0.14",
                "set": "sm86",
                "cuda": 13,
                "host": host_name,
                "kernel": kern_name,
                "sms": [86],
                "sha256": sha_map,
            }
            (Path(td) / ".engine-sm86-cu13.json").write_text(json.dumps(marker), encoding="utf-8")

            loaded = []
            raw_cdll = object()
            bound_lib = types.SimpleNamespace(qf_set_log_level=lambda *_: None)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(pqfe._ENV_SO_OVERRIDE, None)
                with mock.patch.multiple(
                    pqfe,
                    _LIB=None,
                    _LIB_PATH=None,
                    _ENGINE_DEVICE=0,
                    _FINGERPRINT_PENDING=None,
                    _engine_bin_dir=lambda: td,
                    _torch_cuda_major=lambda: 13,
                    _gpu_sm=lambda dev=0: {0: 89, 1: 86}[int(dev)],
                    assert_toolchain_compatible=lambda p: None,
                    _engine_cuda_needs=lambda p: set(),
                    _bind=lambda lib: bound_lib,
                    _engine_load_ok=lambda p: None,
                    _log_lib_fingerprint=lambda *_: None,
                ), mock.patch.object(
                    pqfe.ctypes, "CDLL",
                    side_effect=lambda p, mode=0: (loaded.append(p), raw_cdll)[1],
                ):
                    lib, ckey, cfg = plugin._engine_recipe("/m.safetensors", {"model_arch": "flux"}, device_id=1)
                    loaded_hosts = [p for p in loaded if isinstance(p, str) and os.path.basename(p) == host_name]
                    self.assertIs(lib, bound_lib)
                    self.assertEqual(len(loaded_hosts), 1)
                    self.assertEqual(os.path.basename(os.path.dirname(loaded_hosts[0])), "0.0.14-sm86-cu13")
                    self.assertEqual(pqfe._ENGINE_DEVICE, 1)
                    self.assertEqual(ckey[2], 1)
                    self.assertEqual(cfg, {"model_arch": "flux"})
                    lib0, ckey0, _ = plugin._engine_recipe("/m.safetensors", {"model_arch": "flux"}, device_id=0)
                    self.assertIs(lib0, bound_lib)
                    self.assertEqual(ckey0[2], 0)

    def test_t10b_lazy_ensure_directly_after_destroy_drops_dead_real(self):
        h1 = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)
        h2 = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(XFM_PTR + 1), capacity_bytes=8192)
        handles = [h1, h2]
        seen_before_factory = []

        def _factory():
            seen_before_factory.append((lazy.capacity_bytes, lazy.host_weight_bytes))
            return handles.pop(0), ("k",)

        lazy = qfm.QFLazyEngine(_factory)
        self.assertIs(lazy.ensure(), h1)
        self.assertEqual(lazy.capacity_bytes, 4096)
        self.assertEqual(lazy.host_weight_bytes, 4096)

        h1.destroy()
        self.assertIs(lazy.ensure(), h2)
        self.assertEqual(seen_before_factory, [(None, None), (None, None)])
        self.assertEqual(lazy.capacity_bytes, 8192)
        self.assertEqual(lazy.host_weight_bytes, 8192)

    def test_t9_family_build_vram_budget_mb_plumbing_and_legacy_cold_fallback(self):
        deps = {
            "get_engine": lambda *a, **k: (self.handle, ("k",)),
            "bind_pipeline_model": lambda m: None,
            "read_auth": lambda k=None: ("", ""),
        }
        with mock.patch.object(qfm, "current_torch_device", return_value=(torch.device("cpu"), 0)):
            p_pos = qfm.family_build(
                deps, "/w.safetensors", {"vram_budget_mb": 8192},
                lambda cfg: types.SimpleNamespace(**cfg), {}, lambda mc, eng, dev: _ColdTorchModel(eng),
                "test-budget",
            )([])
            p_neg = qfm.family_build(
                deps, "/w.safetensors", {"vram_budget_mb": -10},
                lambda cfg: types.SimpleNamespace(**cfg), {}, lambda mc, eng, dev: _ColdTorchModel(eng),
                "test-neg-budget",
            )([])
        self.assertEqual(p_pos.model._qf.vram_budget_bytes, 8192 << 20)
        self.assertEqual(p_neg.model._qf.vram_budget_bytes, 0)

        lazy_leg = qfm.QFLazyEngine(lambda: (self.handle, ("k",)), estimate_cold=lambda: types.SimpleNamespace(bytes=12345))
        m_leg = _ColdTorchModel(lazy_leg, with_weight=True)
        p_leg = qfm.QFModelPatcher(m_leg, torch.device("cpu"), torch.device("cpu"))
        self.assertEqual(p_leg.model_size(), 16 + 12345)

        lazy_none = qfm.QFLazyEngine(lambda: (self.handle, ("k",)), estimate_cold=lambda: None)
        m_none = _ColdTorchModel(lazy_none, with_weight=True)
        p_none = qfm.QFModelPatcher(m_none, torch.device("cpu"), torch.device("cpu"))
        self.assertEqual(p_none.model_size(), 16)

    def test_detach_closes_open_session_before_unload_preventing_ca_ul_busy(self):
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xCAFE)
        self.model._qf_needs_begin = False
        self.patcher.detach(True)
        self.assertEqual(
            self.lib.calls,
            [
                ("qf_xfm_session_end", 0xCAFE),
                ("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX),
            ],
        )
        self.assertIsNone(self.handle.current_session)
        self.assertTrue(self.model._qf_needs_begin)
        self.assertEqual(self.patcher.loaded_size(), 0)

    def test_lazy_end_session_if_open_reaches_cached_handle_and_detach_unloads(self):
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xBEEF)
        lazy = qfm.QFLazyEngine(
            lambda: (_ for _ in ()).throw(AssertionError("must not materialize")),
            peek_cached=lambda: (self.handle, ("k",)),
        )
        m = _ColdTorchModel(lazy)
        m._qf_needs_begin = False
        p = qfm.QFModelPatcher(m, torch.device("cpu"), torch.device("cpu"))
        p.detach(True)
        self.assertEqual(
            self.lib.calls,
            [
                ("qf_xfm_session_end", 0xBEEF),
                ("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX),
            ],
        )
        self.assertIsNone(self.handle.current_session)
        self.assertTrue(m._qf_needs_begin)
        self.assertEqual(p.loaded_size(), 0)

    def test_sampling_geometry_and_apply_model_close_open_session_on_oom(self):
        # 1) _sampling_geometry closes open session on mid-loop exception (e.g. OOM in sampler).
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0x1111)
        self.model._qf_needs_begin = False

        class _BoomExec:
            def __init__(self, patcher):
                self.class_obj = types.SimpleNamespace(model_patcher=patcher, model_options={})

            def __call__(self, *a, **k):
                raise RuntimeError("simulated CUDA OOM mid-sampler")

        with self.assertRaisesRegex(RuntimeError, "simulated CUDA OOM"):
            qfm.QFModelPatcher._sampling_geometry(_BoomExec(self.patcher), latent_shapes=None)
        self.assertIsNone(self.handle.current_session)
        self.assertFalse(self.lib.session_open)
        self.assertTrue(self.model._qf_needs_begin)
        self.assertEqual(self.lib.calls, [("qf_xfm_session_end", 0x1111)])

        # 2) QFAVSessionModel._apply_model closes open session if _av_step_tensors / _av_repack_output OOMs.
        self.lib.calls.clear()
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0x2222)

        class _DummyAV(qfm.QFAVSessionModel):
            _TAG = "AVTEST"
            _NO_COND_HINT = "missing"

            def __init__(self, eng):
                self._qf = eng
                self._qf_needs_begin = False
                self._step_i = 0

            def _av_unpack_and_validate(self, x, c_crossattn, transformer_options):
                return x, x, c_crossattn, types.SimpleNamespace(nested=False)

            def _av_prepare_session(self, x_vid, x_audio, vemb, transformer_options, kwargs, opening, sig_vals=None):
                return None

            def _av_step_tensors(self, *a, **k):
                raise RuntimeError("simulated OOM in patchify_video")

        av = _DummyAV(self.handle)
        with self.assertRaisesRegex(RuntimeError, "patchify_video"):
            av._apply_model(torch.zeros(1, 2), torch.tensor([1.0]), c_crossattn=torch.zeros(1, 2))
        self.assertIsNone(self.handle.current_session)
        self.assertFalse(self.lib.session_open)
        self.assertTrue(av._qf_needs_begin)
        self.assertEqual(self.lib.calls, [("qf_xfm_session_end", 0x2222)])

    def test_image_session_model_apply_model_closes_open_session_on_to_and_step_oom(self):
        # 1) OOM inside x.to(torch.bfloat16) while session is ALREADY open (step >= 1) must close session.
        self.lib.calls.clear()
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0x3333)

        class _DummyImg(qfm.QFImageSessionModel):
            _TAG = "IMGTEST"
            _NO_COND_HINT = "missing"
            _REFUSED_HINT = "refused"

            def __init__(self, eng):
                self._qf = eng
                self._qf_needs_begin = False
                self._step_i = 0
                self._sess_denoise = 0
                self._num_steps = 4
                self._ctx_key_assigner = qfm._CtxKeyAssigner()
                self._out = None
                self.model_sampling = types.SimpleNamespace(
                    calculate_denoised=lambda s, o, x: o
                )

            def _begin(self, x0, c0):
                self._qf.current_session = ctypes.c_void_p(0x4444)

            def _denoise_group(self, *a, **k):
                raise RuntimeError("simulated OOM inside _denoise_group")

        class _OomToTensor:
            device = torch.device("cpu")
            dtype = torch.float32

            def to(self, *a, **k):
                raise RuntimeError("simulated OOM in x.to(bfloat16)")

        img = _DummyImg(self.handle)
        with self.assertRaisesRegex(RuntimeError, r"x\.to\(bfloat16\)"):
            img._apply_model(_OomToTensor(), torch.tensor([1.0]), c_crossattn=torch.zeros(1, 2, 4, dtype=torch.bfloat16))
        self.assertIsNone(self.handle.current_session)
        self.assertFalse(self.lib.session_open)
        self.assertTrue(img._qf_needs_begin)
        self.assertEqual(self.lib.calls, [("qf_xfm_session_end", 0x3333)])

        # 2) OOM inside _denoise_group after opening session closes the newly opened session.
        self.lib.calls.clear()
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0x4444)
        img._qf_needs_begin = False
        with self.assertRaisesRegex(RuntimeError, "_denoise_group"):
            img._apply_model(
                torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16),
                torch.tensor([1.0]),
                c_crossattn=torch.zeros(1, 2, 4, dtype=torch.bfloat16),
            )
        self.assertIsNone(self.handle.current_session)
        self.assertFalse(self.lib.session_open)
        self.assertTrue(img._qf_needs_begin)
        self.assertEqual(self.lib.calls, [("qf_xfm_session_end", 0x4444)])

    def test_producer_stream_passthrough_without_host_sync_across_begin_and_step(self):
        events = []

        class _FakeStream:
            def __init__(self, stream_ptr):
                self.cuda_stream = stream_ptr

            def synchronize(self):
                events.append(("sync", self.cuda_stream))

        class _StreamLib:
            def qf_xfm_session_begin(self, xfm, bpx_p, sess_p):
                events.append(("qf_xfm_session_begin", int(bpx_p._obj.producer_stream)))
                sess_p._obj.value = 0x5555
                return qfe.QF_OK

            def qf_xfm_step(self, sess, p_p):
                events.append(("qf_xfm_step", int(p_p._obj.producer_stream)))
                return qfe.QF_OK

            def qf_xfm_step_av(self, sess, mp_p):
                events.append(("qf_xfm_step_av", int(mp_p._obj.base.producer_stream)))
                return qfe.QF_OK

        class _FakeEngine:
            def __init__(self, device_id):
                self.lib = _StreamLib()
                self.xfm = ctypes.c_void_p(XFM_PTR)
                self.current_session = ctypes.c_void_p(0x5555)
                self.device_id = device_id
                self.step_count = 0
                self.sampler_step_count = 0

            def end_session_if_open(self):
                return (False, True)

        class _DummyImg(qfm.QFImageSessionModel):
            _TAG = "IMGTEST"
            _NO_COND_HINT = "missing"
            _REFUSED_HINT = "refused"

            def __init__(self, device, device_id):
                self.device = device
                self._qf = _FakeEngine(device_id)
                self._qf_needs_begin = False
                self._ctx_key_assigner = qfm._CtxKeyAssigner()
                self._num_steps = 4
                self._step_i = 0
                self._sess_denoise = 0
                self._out = None
                self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)

        class _DummyAV(qfm.QFAVSessionModel):
            _TAG = "AVTEST"

            def __init__(self, device, device_id):
                self.device = device
                self._qf = _FakeEngine(device_id)
                self._ctx_key_assigner = qfm._CtxKeyAssigner()
                self._num_steps = 4
                self._step_i = 0
                self._sess_denoise = 0

        orig_avail = torch.cuda.is_available
        orig_cur = torch.cuda.current_stream
        x_img = torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16)
        ctx_img = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        vid_in = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        vid_out = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        aud_in = torch.zeros(1, 2, 4, dtype=torch.float32)
        aud_out = torch.zeros(1, 2, 4, dtype=torch.float32)
        try:
            # (a) Non-default stream on self.device=cuda:1 -> passes 0xABCD to begin/step/step_av with 0 syncs
            queried_devs = []
            torch.cuda.is_available = lambda: True
            torch.cuda.current_stream = lambda dev=None: (queried_devs.append(dev), _FakeStream(0xABCD))[1]

            m1 = _DummyImg(torch.device("cuda:1"), device_id=0)
            av1 = _DummyAV(torch.device("cuda:1"), device_id=0)
            m1._open_native_session("T", (1, 4, 8), 0, 512, 512, {}, skip_end_if_open=True)
            m1._apply_model(x_img, torch.tensor([1.0]), c_crossattn=ctx_img)
            av1._execute_av_group_step(
                vid_in=vid_in, vid_dims=(1, 2, 4), vid_out=vid_out,
                aud_in=aud_in, aud_dims=(1, 2, 4), aud_out=aud_out,
                vi=ctx_img, sig_i=1.0, step_index=0, ctx_key=1,
                audio_scale=1.0, ref_active=False, group_i=0,
            )
            self.assertEqual(queried_devs, [torch.device("cuda:1")] * 3)
            self.assertEqual(
                events,
                [
                    ("qf_xfm_session_begin", 0xABCD),
                    ("qf_xfm_step", 0xABCD),
                    ("qf_xfm_step_av", 0xABCD),
                ],
            )
            self.assertEqual(sum(1 for e in events if e[0] == "sync"), 0)

            # (b) CPU self.device falls back to self._qf.device_id=2
            events.clear()
            queried_devs.clear()
            m2 = _DummyImg(torch.device("cpu"), device_id=2)
            av2 = _DummyAV(torch.device("cpu"), device_id=2)
            m2._open_native_session("T", (1, 4, 8), 0, 512, 512, {}, skip_end_if_open=True)
            m2._apply_model(x_img, torch.tensor([1.0]), c_crossattn=ctx_img)
            av2._execute_av_group_step(
                vid_in=vid_in, vid_dims=(1, 2, 4), vid_out=vid_out,
                aud_in=aud_in, aud_dims=(1, 2, 4), aud_out=aud_out,
                vi=ctx_img, sig_i=1.0, step_index=0, ctx_key=1,
                audio_scale=1.0, ref_active=False, group_i=0,
            )
            self.assertEqual(queried_devs, [2, 2, 2])
            self.assertEqual(
                events,
                [
                    ("qf_xfm_session_begin", 0xABCD),
                    ("qf_xfm_step", 0xABCD),
                    ("qf_xfm_step_av", 0xABCD),
                ],
            )

            # (c) Default stream (cuda_stream == 0) -> legacy sentinel 1 and 0 synchronize() calls
            events.clear()
            torch.cuda.current_stream = lambda dev=None: _FakeStream(0)
            m1._open_native_session("T", (1, 4, 8), 0, 512, 512, {}, skip_end_if_open=True)
            m1._apply_model(x_img, torch.tensor([1.0]), c_crossattn=ctx_img)
            av1._execute_av_group_step(
                vid_in=vid_in, vid_dims=(1, 2, 4), vid_out=vid_out,
                aud_in=aud_in, aud_dims=(1, 2, 4), aud_out=aud_out,
                vi=ctx_img, sig_i=1.0, step_index=0, ctx_key=1,
                audio_scale=1.0, ref_active=False, group_i=0,
            )
            self.assertEqual(
                events,
                [
                    ("qf_xfm_session_begin", 1),
                    ("qf_xfm_step", 1),
                    ("qf_xfm_step_av", 1),
                ],
            )

            # (d) CUDA unavailable -> current_stream() never queried, producer_stream == 0
            events.clear()
            queried_devs.clear()
            torch.cuda.is_available = lambda: False
            torch.cuda.current_stream = lambda dev=None: (_ for _ in ()).throw(AssertionError("must not query stream"))
            m1._open_native_session("T", (1, 4, 8), 0, 512, 512, {}, skip_end_if_open=True)
            m1._apply_model(x_img, torch.tensor([1.0]), c_crossattn=ctx_img)
            av1._execute_av_group_step(
                vid_in=vid_in, vid_dims=(1, 2, 4), vid_out=vid_out,
                aud_in=aud_in, aud_dims=(1, 2, 4), aud_out=aud_out,
                vi=ctx_img, sig_i=1.0, step_index=0, ctx_key=1,
                audio_scale=1.0, ref_active=False, group_i=0,
            )
            self.assertEqual(
                events,
                [
                    ("qf_xfm_session_begin", 0),
                    ("qf_xfm_step", 0),
                    ("qf_xfm_step_av", 0),
                ],
            )
        finally:
            torch.cuda.is_available = orig_avail
            torch.cuda.current_stream = orig_cur

    def test_detach_sampling_geometry_and_lazy_edge_branches(self):
        # 1) detach(True) when was_open=False preserves _qf_needs_begin=False
        self.lib.calls.clear()
        self.lib.session_open = False
        self.handle.current_session = None
        self.model._qf_needs_begin = False
        self.patcher.detach(True)
        self.assertFalse(self.model._qf_needs_begin)
        self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX)])

        # 2) detach(True) when end_session_if_open raises still calls unload_vram and _release_scratch_buffers
        unloaded = []
        released = []

        class _ErrEndEng:
            def end_session_if_open(self):
                raise RuntimeError("simulated end_session_if_open failure")

            def unload_vram(self, n):
                unloaded.append(n)
                return 0

        m_err = _ColdTorchModel(_ErrEndEng())
        m_err._release_scratch_buffers = lambda: released.append(True)
        p_err = qfm.QFModelPatcher(m_err, torch.device("cpu"), torch.device("cpu"))
        p_err.detach(True)
        self.assertEqual(unloaded, [qfe.QF_UINT64_MAX])
        self.assertEqual(released, [True])

        # 3) _sampling_geometry when end_session_if_open raises still resets ContextVars and re-raises original error
        prev_geom = qfm._QF_SAMPLING_GEOMETRY.get()
        prev_run = qfm._QF_RUN_ID.get()

        class _BoomExec2:
            def __init__(self, patcher):
                self.class_obj = types.SimpleNamespace(model_patcher=patcher, model_options={})

            def __call__(self, *a, **k):
                raise RuntimeError("original sampling failure")

        with self.assertRaisesRegex(RuntimeError, "original sampling failure"):
            qfm.QFModelPatcher._sampling_geometry(_BoomExec2(p_err), latent_shapes=None)
        self.assertEqual(qfm._QF_SAMPLING_GEOMETRY.get(), prev_geom)
        self.assertEqual(qfm._QF_RUN_ID.get(), prev_run)

        # 4) QFLazyEngine.end_session_if_open on cache miss and on dead handle (xfm is None) -> (False, True), 0 factory calls
        lazy_miss = qfm.QFLazyEngine(
            lambda: (_ for _ in ()).throw(AssertionError("must not materialize on miss")),
            peek_cached=lambda: None,
        )
        self.assertEqual(lazy_miss.end_session_if_open(), (False, True))

        dead_real = types.SimpleNamespace(xfm=None)
        lazy_dead = qfm.QFLazyEngine(
            lambda: (_ for _ in ()).throw(AssertionError("must not materialize on dead handle")),
            peek_cached=lambda: None,
        )
        lazy_dead._real = dead_real
        self.assertEqual(lazy_dead.end_session_if_open(), (False, True))

    def test_u2_optional_host_oom_reclaim_cb_0024_compat_swallow_and_atexit_drain_order(self):
        # 1. qf_set_host_oom_reclaim_cb MUST stay outside _CAPI_SIGNATURES (exact 25 frozen symbols for 0.0.24 compat)
        sig_names = [name for name, _, _ in qfe._CAPI_SIGNATURES]
        self.assertEqual(len(sig_names), 25)
        self.assertNotIn("qf_set_host_oom_reclaim_cb", sig_names)

        def _make_base_25_lib():
            obj = types.SimpleNamespace()
            for name, _, _ in qfe._CAPI_SIGNATURES:
                setattr(obj, name, types.SimpleNamespace())
            return obj

        prev_ref, prev_fn, prev_atx = (
            qfe._HOST_OOM_CB_REF,
            qfe._HOST_OOM_CB_FN,
            qfe._HOST_OOM_CB_ATEXIT_REGISTERED,
        )
        try:
            qfe._HOST_OOM_CB_REF = None
            qfe._HOST_OOM_CB_FN = None
            qfe._HOST_OOM_CB_ATEXIT_REGISTERED = False

            # 2. Old 0.0.24 25-symbol library binds cleanly without error or callback registration
            atx_registered = []
            with mock.patch.object(qfe.atexit, "register", side_effect=atx_registered.append):
                lib25 = _make_base_25_lib()
                self.assertIs(qfe._bind(lib25), lib25)
                self.assertIsNone(qfe._HOST_OOM_CB_REF)
                self.assertIsNone(qfe._HOST_OOM_CB_FN)
                self.assertEqual(atx_registered, [])
                self.assertFalse(qfe._HOST_OOM_CB_ATEXIT_REGISTERED)

                # 2b. _register_host_oom_reclaim_cb handles non-QF_OK return and raising registrar safely
                lib_bad_rc = _make_base_25_lib()
                lib_bad_rc.qf_set_host_oom_reclaim_cb = lambda cb, ud: qfe.QF_ERR_INTERNAL
                self.assertFalse(qfe._register_host_oom_reclaim_cb(lib_bad_rc))
                self.assertIsNone(qfe._HOST_OOM_CB_FN)
                self.assertEqual(atx_registered, [])

                lib_raise = _make_base_25_lib()
                lib_raise.qf_set_host_oom_reclaim_cb = lambda cb, ud: (_ for _ in ()).throw(RuntimeError("reg boom"))
                self.assertFalse(qfe._register_host_oom_reclaim_cb(lib_raise))
                self.assertIsNone(qfe._HOST_OOM_CB_FN)
                self.assertEqual(atx_registered, [])

                # 3. New 26-symbol library registers module-level CFUNCTYPE strong ref, argtypes/restype, and real atexit hook
                qfe._HOST_OOM_CB_REF = None
                calls = []

                class _CbRegistrar:
                    def __call__(self, cb, ud):
                        calls.append((cb, ud, qfe._HOST_OOM_CB_REF is not None))
                        return qfe.QF_OK

                reg = _CbRegistrar()
                lib26 = _make_base_25_lib()
                lib26.qf_set_host_oom_reclaim_cb = reg
                self.assertIs(qfe._bind(lib26), lib26)
                self.assertEqual(reg.restype, ctypes.c_int)
                self.assertEqual(reg.argtypes, [ctypes.c_void_p, ctypes.c_void_p])
                self.assertIsNotNone(qfe._HOST_OOM_CB_REF)
                self.assertIs(qfe._HOST_OOM_CB_FN, reg)
                self.assertEqual(len(calls), 1)
                self.assertIs(calls[0][0], qfe._HOST_OOM_CB_REF)
                self.assertIsNone(calls[0][1])
                self.assertEqual(atx_registered, [qfe._unregister_host_oom_reclaim_cb])
                self.assertTrue(qfe._HOST_OOM_CB_ATEXIT_REGISTERED)

                # Re-binding a second time must NOT double-register atexit
                self.assertTrue(qfe._register_host_oom_reclaim_cb(lib26))
                self.assertEqual(len(atx_registered), 1)

            # 4. Callback invokes torch.cuda.empty_cache() when CUDA available, skips when unavailable/finalizing, swallows BaseException
            emptied = []
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: emptied.append(1)):
                qfe._HOST_OOM_CB_REF(None)
            self.assertEqual(emptied, [1])

            emptied.clear()
            with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                 mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: emptied.append(1)):
                qfe._HOST_OOM_CB_REF(None)
            self.assertEqual(emptied, [])

            emptied.clear()
            with mock.patch.object(sys, "is_finalizing", return_value=True), \
                 mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: emptied.append(1)):
                qfe._HOST_OOM_CB_REF(None)
            self.assertEqual(emptied, [])

            for exc_obj in (RuntimeError("boom"), KeyboardInterrupt("ctrl-c")):
                with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                     mock.patch.object(torch.cuda, "empty_cache", side_effect=exc_obj):
                    # Must NOT raise across extern "C" boundary!
                    qfe._HOST_OOM_CB_REF(None)

            # 5. Unregister calls fn(None, None) BEFORE clearing _HOST_OOM_CB_REF (prevents libffi UAF during C++ drain)
            def _verify_unregister_oracle(unreg_fn, ns):
                log_calls = []

                def _drain(cb, ud):
                    log_calls.append((cb, ud, ns["_HOST_OOM_CB_REF"] is not None))
                    return qfe.QF_OK

                ns["_HOST_OOM_CB_REF"] = object()
                ns["_HOST_OOM_CB_FN"] = _drain
                unreg_fn()
                self.assertEqual(log_calls, [(None, None, True)])
                self.assertIsNone(ns["_HOST_OOM_CB_REF"])
                self.assertIsNone(ns["_HOST_OOM_CB_FN"])

            _verify_unregister_oracle(qfe._unregister_host_oom_reclaim_cb, qfe.__dict__)

            # 6. U2 mutation arms: (a) skip fn(None, None) drain; (b) clear _HOST_OOM_CB_REF BEFORE fn(None, None)
            eng_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_engine.py"))
            unreg_ast = next(
                n for n in eng_tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_unregister_host_oom_reclaim_cb"
            )

            # (a) Drop if fn is not None: ... drain block
            mut_skip = copy.deepcopy(unreg_ast)
            with_node = next(s for s in mut_skip.body if isinstance(s, ast.With))
            orig_wlen = len(with_node.body)
            with_node.body = [s for s in with_node.body if not isinstance(s, ast.If)]
            self.assertEqual(len(with_node.body), orig_wlen - 1)
            ns_skip = {"_HOST_OOM_CB_LOCK": qfe._HOST_OOM_CB_LOCK, "_HOST_OOM_CB_REF": None, "_HOST_OOM_CB_FN": None}
            exec(compile(ast.Module(body=[mut_skip], type_ignores=[]), "mut_u2_skip", "exec"), ns_skip)
            with self.assertRaises(AssertionError):
                _verify_unregister_oracle(ns_skip["_unregister_host_oom_reclaim_cb"], ns_skip)

            # (b) Move _HOST_OOM_CB_REF = None BEFORE if fn is not None: fn(None, None)
            mut_invert = copy.deepcopy(unreg_ast)
            with_inv = next(s for s in mut_invert.body if isinstance(s, ast.With))
            if_idx = next(i for i, s in enumerate(with_inv.body) if isinstance(s, ast.If))
            ref_clear = with_inv.body.pop()
            with_inv.body.insert(if_idx, ref_clear)
            ns_inv = {"_HOST_OOM_CB_LOCK": qfe._HOST_OOM_CB_LOCK, "_HOST_OOM_CB_REF": None, "_HOST_OOM_CB_FN": None}
            exec(compile(ast.Module(body=[mut_invert], type_ignores=[]), "mut_u2_invert", "exec"), ns_inv)
            with self.assertRaises(AssertionError):
                _verify_unregister_oracle(ns_inv["_unregister_host_oom_reclaim_cb"], ns_inv)
        finally:
            qfe._HOST_OOM_CB_REF = prev_ref
            qfe._HOST_OOM_CB_FN = prev_fn
            qfe._HOST_OOM_CB_ATEXIT_REGISTERED = prev_atx

    def test_u4_session_begin_proactive_soft_empty_cache_and_h3_cond_memory_required(self):
        self.assertEqual(qfm._TORCH_CACHE_SOFT_EMPTY_MIN_BYTES, 256 << 20)
        order = []

        class _BeginLib:
            def qf_xfm_session_begin(self, xfm, bpx_p, sess_p):
                order.append("session_begin")
                sess_p._obj.value = 0x7777
                return qfe.QF_OK

        class _FakeEng:
            def __init__(self):
                self.lib = _BeginLib()
                self.xfm = ctypes.c_void_p(XFM_PTR)
                self.current_session = None
                self.device_id = 0

            def end_session_if_open(self):
                return (False, True)

        class _SessModel(qfm.QFSessionModelMixin):
            def __init__(self):
                self.device = torch.device("cuda", 0)
                self._qf = _FakeEng()
                self._ctx_key_assigner = qfm._CtxKeyAssigner()
                self._num_steps = 4
                self._max_ctx_seq = 0
                self._step_i = 0
                self._sess_denoise = 0

        m = _SessModel()

        # (a) Excess cache == 256 MiB -> calls soft_empty_cache BEFORE qf_xfm_session_begin
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=512 << 20), \
             mock.patch.object(torch.cuda, "memory_allocated", return_value=256 << 20), \
             mock.patch.object(qfm, "_resolve_producer_stream_ptr", return_value=0), \
             mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: order.append("soft_empty")):
            m._open_native_session("H3", (1, 16, 8), 0, 512, 512, {}, skip_end_if_open=True)
        self.assertEqual(order, ["soft_empty", "session_begin"])

        # (b) Excess cache == 256 MiB - 1 -> does NOT call soft_empty_cache
        order.clear()
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=(512 << 20) - 1), \
             mock.patch.object(torch.cuda, "memory_allocated", return_value=256 << 20), \
             mock.patch.object(qfm, "_resolve_producer_stream_ptr", return_value=0), \
             mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: order.append("soft_empty")):
            m._open_native_session("H3", (1, 16, 8), 0, 512, 512, {}, skip_end_if_open=True)
        self.assertEqual(order, ["session_begin"])

        # (c) CUDA unavailable -> does NOT call soft_empty_cache
        order.clear()
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
             mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: order.append("soft_empty")):
            m._open_native_session("H3", (1, 16, 8), 0, 512, 512, {}, skip_end_if_open=True)
        self.assertEqual(order, ["session_begin"])

        # (c2) _maybe_soft_empty_torch_cache device normalization & exact device arg forwarding
        for dev_in, want_args in (
            (None, ()),
            (True, ()),
            (False, ()),
            (-1, ()),
            (torch.device("cpu"), ()),
            (types.SimpleNamespace(type="mps"), ()),
            (0, (0,)),
            (1, (1,)),
            (torch.device("cuda", 1), (torch.device("cuda", 1),)),
        ):
            with self.subTest(soft_empty_dev=dev_in):
                seen_res, seen_alloc, emptied_c = [], [], []
                with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                     mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda *a: (seen_res.append(a), 512 << 20)[1]), \
                     mock.patch.object(torch.cuda, "memory_allocated", side_effect=lambda *a: (seen_alloc.append(a), 256 << 20)[1]), \
                     mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: emptied_c.append(1)):
                    self.assertTrue(qfm._maybe_soft_empty_torch_cache(dev_in))
                self.assertEqual(seen_res, [want_args])
                self.assertEqual(seen_alloc, [want_args])
                self.assertEqual(emptied_c, [1])

        # (c3) Safe degradation when memory_reserved / soft_empty_cache raises or soft_empty_cache is missing
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", side_effect=RuntimeError("cuda stats fail")):
            self.assertFalse(qfm._maybe_soft_empty_torch_cache(0))
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=512 << 20), \
             mock.patch.object(torch.cuda, "memory_allocated", return_value=0), \
             mock.patch.object(mm, "soft_empty_cache", None):
            self.assertFalse(qfm._maybe_soft_empty_torch_cache(0))
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "memory_reserved", return_value=512 << 20), \
             mock.patch.object(torch.cuda, "memory_allocated", return_value=0), \
             mock.patch.object(mm, "soft_empty_cache", side_effect=RuntimeError("empty fail")):
            self.assertFalse(qfm._maybe_soft_empty_torch_cache(0))

        # (c4) QFSessionModelMixin.extra_conds_shapes preserves super().extra_conds_shapes and skips non-tensor cross_attn
        class _BaseWithRefs:
            def extra_conds_shapes(self, **kwargs):
                ref = kwargs.get("ref_latents")
                return {"ref_latents": tuple(int(d) for d in ref.shape)} if torch.is_tensor(ref) else {}

        class _MixedModel(qfm.QFSessionModelMixin, _BaseWithRefs):
            pass

        mixed = _MixedModel()
        ref_t = torch.zeros(1, 16, 4, 4)
        s_both = mixed.extra_conds_shapes(cross_attn=torch.zeros(1, 8, 32), ref_latents=ref_t)
        self.assertEqual(s_both, {"ref_latents": (1, 16, 4, 4), "c_crossattn": (1, 8, 32)})
        self.assertEqual(mixed.extra_conds_shapes(cross_attn="not_a_tensor", ref_latents=ref_t), {"ref_latents": (1, 16, 4, 4)})
        self.assertEqual(mixed.extra_conds_shapes(cross_attn=None), {})

        # (d) H3 extra_conds_shapes surfaces cross_attn, keyframes, and refs so memory_required accounts for H3 cond tokens
        qfh3 = importlib.import_module("qf_modelpatcher_contract.qf_h3_modelpatcher")
        import comfy.sampler_helpers as sh

        h3 = qfh3.QFH3Model.__new__(qfh3.QFH3Model)
        h3._qf = self.handle
        h3.latent_shapes = [(1, 24, 57, 48, 84), (1, 32, 2, 208)]
        packed_shape = [1, 1, 24 * 57 * 48 * 84 + 32 * 2 * 208]
        cond_item = {
            "cross_attn": torch.zeros(1, 512, 3584),
            "minimax_keyframes": [{"latent": torch.zeros(1, 24, 1, 48, 84)}],
            "minimax_refs": [
                {"kind": "video_audio", "latent": torch.zeros(1, 24, 12, 48, 84), "audio_latent": torch.zeros(1, 32, 2, 64)},
                {"kind": "image", "latent": torch.zeros(1, 24, 1, 48, 84)},
            ],
            "minimax_token_tags": torch.zeros(512, dtype=torch.long),
        }
        shapes = h3.extra_conds_shapes(**cond_item)
        self.assertEqual(shapes["c_crossattn"], (1, 512, 3584))
        self.assertEqual(shapes["minimax_keyframe_0"], (1, 24, 1, 48, 84))
        self.assertEqual(shapes["minimax_ref_0_latent"], (1, 24, 12, 48, 84))
        self.assertEqual(shapes["minimax_ref_0_audio"], (1, 32, 2, 64))
        self.assertEqual(shapes["minimax_ref_1_latent"], (1, 24, 1, 48, 84))
        self.assertEqual(shapes["minimax_token_tags"], (512,))

        mem_empty = h3.memory_required(packed_shape, cond_shapes={})
        mem_with_conds, min_with_conds = sh.estimate_memory(
            types.SimpleNamespace(model=h3), packed_shape, {"positive": [cond_item]}
        )
        self.assertGreater(min_with_conds, mem_empty)
        self.assertGreater(mem_with_conds, min_with_conds)

        # (e) U4 mutation arms: (1) strict <= threshold breaks exact 256 MiB boundary; (2) dropping super().extra_conds_shapes loses ref_latents
        mp_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_modelpatcher.py"))
        soft_ast = next(
            n for n in mp_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_maybe_soft_empty_torch_cache"
        )
        mut_soft = copy.deepcopy(soft_ast)
        mutated_cmp = 0
        for node in ast.walk(mut_soft):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
                node.ops[0] = ast.LtE()
                mutated_cmp += 1
        self.assertEqual(mutated_cmp, 1)
        ns_soft = {
            "torch": torch,
            "comfy": sys.modules["comfy"],
            "_normalize_cuda_device": qfm._normalize_cuda_device,
            "_TORCH_CACHE_SOFT_EMPTY_MIN_BYTES": qfm._TORCH_CACHE_SOFT_EMPTY_MIN_BYTES,
        }
        ast.fix_missing_locations(mut_soft)
        exec(compile(ast.Module(body=[mut_soft], type_ignores=[]), "mut_u4_thresh", "exec"), ns_soft)

        def _u4_boundary_oracle(fn):
            emptied_b = []
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "memory_reserved", return_value=512 << 20), \
                 mock.patch.object(torch.cuda, "memory_allocated", return_value=256 << 20), \
                 mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: emptied_b.append(1)):
                self.assertTrue(fn(0))
            self.assertEqual(emptied_b, [1])

        _u4_boundary_oracle(qfm._maybe_soft_empty_torch_cache)
        with self.assertRaises(AssertionError):
            _u4_boundary_oracle(ns_soft["_maybe_soft_empty_torch_cache"])

        mixin_ast = next(n for n in mp_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
        ecs_ast = next(n for n in mixin_ast.body if isinstance(n, ast.FunctionDef) and n.name == "extra_conds_shapes")
        mut_ecs = copy.deepcopy(ecs_ast)
        # Drop `base_fn = getattr(super(), ...)` and replace `out = ...` with `out = {}`
        mut_ecs.body = [
            stmt for stmt in mut_ecs.body
            if not (isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "base_fn" for t in stmt.targets))
        ]
        for stmt in mut_ecs.body:
            if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "out" for t in stmt.targets):
                stmt.value = ast.Dict(keys=[], values=[])
        ns_ecs = {"torch": torch}
        ast.fix_missing_locations(mut_ecs)
        exec(compile(ast.Module(body=[mut_ecs], type_ignores=[]), "mut_u4_super", "exec"), ns_ecs)

        class _MutMixed(_BaseWithRefs):
            extra_conds_shapes = ns_ecs["extra_conds_shapes"]

        self.assertEqual(
            mixed.extra_conds_shapes(cross_attn=torch.zeros(1, 8, 32), ref_latents=ref_t),
            {"ref_latents": (1, 16, 4, 4), "c_crossattn": (1, 8, 32)},
        )
        with self.assertRaises(AssertionError):
            self.assertEqual(
                _MutMixed().extra_conds_shapes(cross_attn=torch.zeros(1, 8, 32), ref_latents=ref_t),
                {"ref_latents": (1, 16, 4, 4), "c_crossattn": (1, 8, 32)},
            )

    def test_t9_hook1_outer_sample_try_finally_and_on_cleanup_states(self):
        import comfy.patcher_extension as pe

        # 1. OUTER_SAMPLE try/finally closes open session on BOTH normal return and BaseException cancel unwind
        fake_executor = types.SimpleNamespace(
            class_obj=types.SimpleNamespace(
                model_patcher=self.patcher,
                model_options={},
            )
        )

        def _exec_normal(*_a, **_kw):
            return "normal-out"

        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xA111)
        self.model._qf_needs_begin = False
        fake_executor.__call__ = _exec_normal

        class _ExecCallable:
            def __init__(self, fn):
                self.class_obj = fake_executor.class_obj
                self._fn = fn

            def __call__(self, *args, **kwargs):
                return self._fn(*args, **kwargs)

        out = qfm.QFModelPatcher._sampling_geometry(_ExecCallable(_exec_normal), None)
        self.assertEqual(out, "normal-out")
        self.assertEqual(self.lib.calls, [("qf_xfm_session_end", 0xA111)])
        self.assertIsNone(self.handle.current_session)
        self.assertTrue(self.model._qf_needs_begin)
        self.assertIsNone(qfm._QF_RUN_ID.get())
        self.assertIsNone(qfm._QF_SAMPLING_GEOMETRY.get())

        # Already-closed path is idempotent (0 extra session_end calls)
        self.lib.calls.clear()
        self.model._qf_needs_begin = False
        out2 = qfm.QFModelPatcher._sampling_geometry(_ExecCallable(_exec_normal), None)
        self.assertEqual(out2, "normal-out")
        self.assertEqual(self.lib.calls, [])
        self.assertFalse(self.model._qf_needs_begin)

        # InterruptProcessingException (BaseException!) and RuntimeError both close open session & reset ContextVars
        for exc_cls in (mm.InterruptProcessingException, RuntimeError):
            self.lib.calls.clear()
            self.lib.session_open = True
            self.handle.current_session = ctypes.c_void_p(0xB222)
            self.model._qf_needs_begin = False
            with self.assertRaises(exc_cls):
                qfm.QFModelPatcher._sampling_geometry(
                    _ExecCallable(lambda *_a, **_kw: (_ for _ in ()).throw(exc_cls("abort"))),
                    None,
                )
            self.assertEqual(self.lib.calls, [("qf_xfm_session_end", 0xB222)])
            self.assertIsNone(self.handle.current_session)
            self.assertTrue(self.model._qf_needs_begin)
            self.assertIsNone(qfm._QF_RUN_ID.get())
            self.assertIsNone(qfm._QF_SAMPLING_GEOMETRY.get())

        # end_session_if_open raising inside finally must not break ContextVar reset
        with mock.patch.object(self.handle, "end_session_if_open", side_effect=RuntimeError("end boom")):
            self.assertEqual(
                qfm.QFModelPatcher._sampling_geometry(_ExecCallable(_exec_normal), None),
                "normal-out",
            )
        self.assertIsNone(qfm._QF_RUN_ID.get())
        self.assertIsNone(qfm._QF_SAMPLING_GEOMETRY.get())

        # 2. CallbacksMP.ON_CLEANUP registration on patcher + clone() + all VRAMState & guard branches
        cbs = self.patcher.get_callbacks(pe.CallbacksMP.ON_CLEANUP, "quantfunc.on_cleanup")
        self.assertEqual(len(cbs), 1)
        cloned = self.patcher.clone()
        self.assertEqual(len(cloned.get_callbacks(pe.CallbacksMP.ON_CLEANUP, "quantfunc.on_cleanup")), 1)

        # Verify patcher.cleanup() closes session, releases torch scratch, and guards non-CUDA device
        scratch_calls = []
        self.model._release_scratch_buffers = lambda: scratch_calls.append(1)
        self.lib.calls.clear()
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xC333)
        self.model._qf_needs_begin = False
        self.patcher.cleanup()
        self.assertEqual(scratch_calls, [1])
        self.assertEqual(self.lib.calls, [("qf_xfm_session_end", 0xC333)])
        self.assertTrue(self.model._qf_needs_begin)

        # CUDA device ON_CLEANUP matrix across VRAMState + DISABLE_SMART_MEMORY
        self.patcher.load_device = torch.device("cuda", 0)
        try:
            # (a) VRAMState.DISABLED -> 0 unload calls
            self.lib.calls.clear()
            with mock.patch.object(mm, "vram_state", mm.VRAMState.DISABLED), \
                 mock.patch.object(mm, "DISABLE_SMART_MEMORY", False):
                qfm.QFModelPatcher._on_cleanup(self.patcher)
            self.assertEqual([c for c in self.lib.calls if c[0] == "qf_xfm_unload_vram"], [])

            # (b) DISABLE_SMART_MEMORY=True (even under HIGH_VRAM) -> full QF_UINT64_MAX unload
            self.lib.held = 2000
            self.lib.calls.clear()
            with mock.patch.object(mm, "vram_state", mm.VRAMState.HIGH_VRAM), \
                 mock.patch.object(mm, "DISABLE_SMART_MEMORY", True):
                qfm.QFModelPatcher._on_cleanup(self.patcher)
            self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX)])

            # (c) VRAMState.NO_VRAM -> full QF_UINT64_MAX unload
            self.lib.held = 2000
            self.lib.calls.clear()
            with mock.patch.object(mm, "vram_state", mm.VRAMState.NO_VRAM), \
                 mock.patch.object(mm, "DISABLE_SMART_MEMORY", False):
                qfm.QFModelPatcher._on_cleanup(self.patcher)
            self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX)])

            # (d) VRAMState.HIGH_VRAM -> weights stay warm (0 unload calls)
            self.lib.held = 2000
            self.lib.calls.clear()
            with mock.patch.object(mm, "vram_state", mm.VRAMState.HIGH_VRAM), \
                 mock.patch.object(mm, "DISABLE_SMART_MEMORY", False):
                qfm.QFModelPatcher._on_cleanup(self.patcher)
            self.assertEqual(self.lib.calls, [])

            # (e) VRAMState.NORMAL_VRAM / LOW_VRAM: free >= min_inf -> 0 unloads; free < min_inf -> exact shortfall
            for st in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM):
                self.lib.held = 2000
                self.lib.calls.clear()
                with mock.patch.object(mm, "vram_state", st), \
                     mock.patch.object(mm, "DISABLE_SMART_MEMORY", False), \
                     mock.patch.object(mm, "minimum_inference_memory", return_value=1200 * MIB), \
                     mock.patch.object(mm, "get_free_memory", return_value=1500 * MIB):
                    qfm.QFModelPatcher._on_cleanup(self.patcher)
                self.assertEqual(self.lib.calls, [])

                with mock.patch.object(mm, "vram_state", st), \
                     mock.patch.object(mm, "DISABLE_SMART_MEMORY", False), \
                     mock.patch.object(mm, "minimum_inference_memory", return_value=1200 * MIB), \
                     mock.patch.object(mm, "get_free_memory", return_value=700 * MIB):
                    qfm.QFModelPatcher._on_cleanup(self.patcher)
                self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, 500 * MIB)])
                self.lib.calls.clear()
        finally:
            self.patcher.load_device = torch.device("cpu")

        # 3. Mutation arm: removing finally session close in _sampling_geometry leaks open session on normal exit
        mp_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_modelpatcher.py"))
        patcher_cls_ast = next(n for n in mp_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFModelPatcher")
        sg_ast = next(n for n in patcher_cls_ast.body if isinstance(n, ast.FunctionDef) and n.name == "_sampling_geometry")
        mut_sg = copy.deepcopy(sg_ast)
        outer_try = next(s for s in mut_sg.body if isinstance(s, ast.Try))
        outer_try.finalbody = outer_try.finalbody[0].finalbody  # drop session close, keep only ContextVar resets
        ns_sg = dict(qfm.__dict__)
        ast.fix_missing_locations(mut_sg)
        exec(compile(ast.Module(body=[mut_sg], type_ignores=[]), "mut_sg", "exec"), ns_sg)
        self.lib.calls.clear()
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xD444)
        self.assertEqual(ns_sg["_sampling_geometry"](_ExecCallable(_exec_normal), None), "normal-out")
        self.assertEqual(self.lib.calls, [])  # leaked!
        self.assertIsNotNone(self.handle.current_session)

    def test_t9_hook2_partially_unload_idle_close_busy_retain_and_detach(self):
        # 1. Idle open session: partially_unload closes session BEFORE unload_vram and sets _qf_needs_begin = True
        self.lib.calls.clear()
        self.lib.held = 1536
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xE111)
        self.model._qf_needs_begin = False
        freed = self.patcher.partially_unload(self.patcher.offload_device, 500)
        self.assertEqual(freed, 500)
        self.assertEqual(
            self.lib.calls,
            [("qf_xfm_session_end", 0xE111), ("qf_xfm_unload_vram", XFM_PTR, 500)],
        )
        self.assertIsNone(self.handle.current_session)
        self.assertTrue(self.model._qf_needs_begin)

        # 2. Refused/busy session_end: current_session pointer MUST be preserved & unload returns 0 gracefully
        self.lib.calls.clear()
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xE222)
        self.model._qf_needs_begin = False
        orig_end = self.lib.qf_xfm_session_end
        try:
            self.lib.qf_xfm_session_end = lambda sess: (
                self.lib.calls.append(("qf_xfm_session_end", sess.value)),
                qfe.QF_ERR_BUSY,
            )[1]
            freed_busy = self.patcher.partially_unload(self.patcher.offload_device, 500)
        finally:
            self.lib.qf_xfm_session_end = orig_end
        self.assertEqual(freed_busy, 0)
        self.assertIsNotNone(self.handle.current_session)
        self.assertEqual(self.handle.current_session.value, 0xE222)
        self.assertFalse(self.model._qf_needs_begin)

        # 3. math.inf maps to QF_UINT64_MAX; -math.inf maps cleanly to want=0 (0 unload_vram calls)
        self.lib.session_open = False
        self.handle.current_session = None
        self.lib.held = 1234
        self.lib.calls.clear()
        self.assertEqual(self.patcher.partially_unload(self.patcher.offload_device, -math.inf), 0)
        self.assertEqual(self.lib.calls, [])
        self.assertEqual(self.patcher.partially_unload(self.patcher.offload_device, math.inf), 1234)
        self.assertEqual(self.lib.calls, [("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX)])

        # 4. detach(False) keeps VRAM & scratch; detach(True) closes open session, unloads all, releases scratch
        scratch_calls = []
        self.model._release_scratch_buffers = lambda: scratch_calls.append(1)
        self.lib.held = 900
        self.lib.calls.clear()
        self.patcher.detach(unpatch_all=False)
        self.assertEqual(self.lib.calls, [])
        self.assertEqual(scratch_calls, [])

        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xE333)
        self.model._qf_needs_begin = False
        self.patcher.detach(unpatch_all=True)
        self.assertEqual(scratch_calls, [1])
        self.assertTrue(self.model._qf_needs_begin)
        self.assertEqual(
            self.lib.calls,
            [("qf_xfm_session_end", 0xE333), ("qf_xfm_unload_vram", XFM_PTR, qfe.QF_UINT64_MAX)],
        )

        # 5. Mutation arm: omit end_session_if_open() in partially_unload -> idle open session triggers QF_ERR_BUSY (freed=0)
        mp_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_modelpatcher.py"))
        patcher_cls_ast = next(n for n in mp_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFModelPatcher")
        pu_ast = next(n for n in patcher_cls_ast.body if isinstance(n, ast.FunctionDef) and n.name == "partially_unload")
        mut_pu = copy.deepcopy(pu_ast)
        for node in ast.walk(mut_pu):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "end_fn" for t in node.targets):
                node.value = ast.Constant(value=None)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super" and not node.args:
                node.args = [ast.Name(id="_QFModelPatcherBase", ctx=ast.Load()), ast.Name(id="self", ctx=ast.Load())]
        ns_pu = dict(qfm.__dict__)
        ns_pu["_QFModelPatcherBase"] = qfm.QFModelPatcher
        ast.fix_missing_locations(mut_pu)
        exec(compile(ast.Module(body=[mut_pu], type_ignores=[]), "mut_pu", "exec"), ns_pu)
        self.lib.held = 500
        self.lib.session_open = True
        self.handle.current_session = ctypes.c_void_p(0xE444)
        self.assertEqual(ns_pu["partially_unload"](self.patcher, self.patcher.offload_device, 500), 0)
        self.handle.current_session = None

    def test_t9_hook3_is_clone_and_engine_identity_across_build_cycles(self):
        plugin = _load_plugin_module()
        # 1. Distinct family_build models sharing canonical recipe_key (before ensure(), after ensure(), across so change)
        h_shared = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)
        so_state = [None]
        deps = {
            "get_engine": lambda w, create_cfg=None, device_id=0, api_key=None: (h_shared, (so_state[0], w, device_id)),
            "bind_pipeline_model": lambda *a: None,
            "read_auth": lambda k=None: ("", ""),
            "recipe_key": plugin._canonical_recipe_key,
        }
        with mock.patch.object(qfm, "current_torch_device", return_value=(torch.device("cpu"), 0)):
            p_run1 = qfm.family_build(
                deps, "/w/model.safetensors", {"model_arch": "krea2"},
                lambda cfg: types.SimpleNamespace(**cfg), {}, lambda mc, eng, dev: _ColdTorchModel(eng),
                "run1",
            )([])
            so_state[0] = "/path/to/libquantfunc.so"
            p_run2 = qfm.family_build(
                deps, "/w/model.safetensors", {"model_arch": "krea2"},
                lambda cfg: types.SimpleNamespace(**cfg), {}, lambda mc, eng, dev: _ColdTorchModel(eng),
                "run2",
            )([{"path": "lora.safetensors", "scale": 1.0}])
            p_diff = qfm.family_build(
                deps, "/w/other.safetensors", {"model_arch": "krea2"},
                lambda cfg: types.SimpleNamespace(**cfg), {}, lambda mc, eng, dev: _ColdTorchModel(eng),
                "diff",
            )([])

        # Both unmaterialized: still clones via canonical recipe_key (independent of loaded_so_path)
        self.assertTrue(p_run1.is_clone(p_run2))
        self.assertTrue(p_run2.is_clone(p_run1))
        self.assertFalse(p_run1.is_clone(p_diff))

        # Materialize Run #1 only -> still clones!
        p_run1.model._qf.ensure()
        self.assertTrue(p_run1.is_clone(p_run2))
        self.assertTrue(p_run2.is_clone(p_run1))

        # After raw h_shared.destroy(): _drop_dead_real() unbinds dead _real without poisoning _destroyed,
        # so recipe-keyed lazy wrapper remains idempotently identifiable & rebuildable; explicit _destroyed -> None
        h_shared.destroy()
        id_after_1 = p_run1._engine_identity()
        id_after_2 = p_run1._engine_identity()
        self.assertEqual(id_after_1, id_after_2)
        self.assertIsNotNone(id_after_1)
        self.assertFalse(p_run1.model._qf._destroyed)
        self.assertTrue(p_run1.is_clone(p_run2))
        p_run1.model._qf._destroyed = True
        self.assertIsNone(p_run1._engine_identity())
        self.assertIsNone(p_run1._engine_identity())
        self.assertFalse(p_run1.is_clone(p_run2))

        # 2. Manual QFLazyEngine without recipe_key
        h_a = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(0x501), capacity_bytes=1024)
        h_b = qfe.QFEngineHandle(self.lib, ctypes.c_void_p(0x502), capacity_bytes=1024)
        pa = qfm.QFModelPatcher(_ColdTorchModel(qfm.QFLazyEngine(lambda: (h_a, ("a",)))),
                                torch.device("cpu"), torch.device("cpu"))
        pa_same = qfm.QFModelPatcher(_ColdTorchModel(qfm.QFLazyEngine(lambda: (h_a, ("a",)))),
                                     torch.device("cpu"), torch.device("cpu"))
        pb = qfm.QFModelPatcher(_ColdTorchModel(qfm.QFLazyEngine(lambda: (h_b, ("b",)))),
                                torch.device("cpu"), torch.device("cpu"))
        # Unmaterialized without recipe_key -> None != None -> False (but clone() shares model -> True)
        self.assertFalse(pa.is_clone(pa_same))
        self.assertTrue(pa.is_clone(pa.clone()))
        self.assertFalse(pa.is_clone(types.SimpleNamespace(model=object())))
        # Materialized -> pointer equality determines clone identity
        pa.model._qf.ensure()
        pa_same.model._qf.ensure()
        pb.model._qf.ensure()
        self.assertTrue(pa.is_clone(pa_same))
        self.assertFalse(pa.is_clone(pb))
        h_a.destroy()
        self.assertFalse(pa.is_clone(pa_same))

        # 3. Mutation arm: removing _engine_identity fallback from QFModelPatcher.is_clone -> distinct run1/run2 return False
        p_m1 = qfm.family_build(
            deps, "/w/mut.safetensors", {"model_arch": "krea2"},
            lambda cfg: types.SimpleNamespace(**cfg), {}, lambda mc, eng, dev: _ColdTorchModel(eng), "m1",
        )([])
        p_m2 = qfm.family_build(
            deps, "/w/mut.safetensors", {"model_arch": "krea2"},
            lambda cfg: types.SimpleNamespace(**cfg), {}, lambda mc, eng, dev: _ColdTorchModel(eng), "m2",
        )([])
        self.assertTrue(p_m1.is_clone(p_m2))
        with mock.patch.object(qfm.QFModelPatcher, "is_clone", comfy.model_patcher.ModelPatcher.is_clone):
            self.assertFalse(p_m1.is_clone(p_m2))

        # 4. End-to-end __init__._register_families() auto-injects canonical recipe_key into all 6 family modules
        seen_deps = []
        orig_builders = dict(plugin._FAMILY_BUILDERS)
        orig_matchers = list(plugin._FAMILY_MATCHERS)
        try:
            _orig_import_mod = importlib.import_module

            def _fake_import_mod(name, pkg=None):
                mod_name = name.rsplit(".", 1)[-1]
                real_mod = _orig_import_mod(f"{plugin.__name__}.{mod_name}")
                return types.SimpleNamespace(
                    FAMILY=real_mod.FAMILY,
                    matches=real_mod.matches,
                    register=lambda d, r=real_mod.register: (seen_deps.append(dict(d)), r(d))[1],
                )

            with mock.patch.object(importlib, "import_module", side_effect=_fake_import_mod):
                plugin._FAMILY_BUILDERS.clear()
                plugin._FAMILY_MATCHERS.clear()
                plugin._register_families()
            self.assertEqual(len(seen_deps), len(plugin._FAMILY_MODULES))
            for d in seen_deps:
                self.assertIs(d.get("recipe_key"), plugin._canonical_recipe_key)

            bundle_dir_krea = str(Path(__file__).resolve().parents[1] / "configs" / "krea2-turbo-int4")
            builder_krea = plugin._FAMILY_BUILDERS["krea2"]
            p_end1 = builder_krea(transformer1_path="/w/e2e_krea2.safetensors", bundle_dir=bundle_dir_krea, pinned_memory=False)
            p_end2 = builder_krea(transformer1_path="/w/e2e_krea2.safetensors", bundle_dir=bundle_dir_krea, pinned_memory=False)
            self.assertTrue(p_end1.is_clone(p_end2))
            self.assertIsNotNone(p_end1.model._qf._recipe_key)
            self.assertEqual(p_end1.model._qf._recipe_key[0], "/w/e2e_krea2.safetensors")
        finally:
            plugin._FAMILY_BUILDERS.clear()
            plugin._FAMILY_BUILDERS.update(orig_builders)
            plugin._FAMILY_MATCHERS.clear()
            plugin._FAMILY_MATCHERS.extend(orig_matchers)

    def test_t9_hook4_cancel_callback_abi_atexit_env_sync_and_step_unwind(self):
        qf_capi = importlib.import_module("qf_modelpatcher_contract.qf_capi")

        # 1. qf_capi stays frozen (25/35, no QF_ERR_CANCELLED); qfe exposes QF_ERR_CANCELLED = 9
        self.assertEqual(len(qf_capi._CAPI_SIGNATURES), 25)
        self.assertEqual(len(qf_capi.__all__), 35)
        self.assertFalse(hasattr(qf_capi, "QF_ERR_CANCELLED"))
        self.assertEqual(qfe.QF_ERR_CANCELLED, 9)

        prev_ref = qfe._CANCEL_CB_REF
        prev_fn = qfe._CANCEL_CB_FN
        prev_atx = qfe._CANCEL_CB_ATEXIT_REGISTERED
        prev_env = os.environ.get(qfe._ENV_HOST_RESERVED_VRAM_MB)
        prev_int = mm.processing_interrupted()
        try:
            qfe._CANCEL_CB_REF = None
            qfe._CANCEL_CB_FN = None
            qfe._CANCEL_CB_ATEXIT_REGISTERED = False

            # 2. 25/37-symbol engines without qf_set_cancel_cb bind cleanly returning False
            atx_calls = []
            with mock.patch.object(qfe.atexit, "register", side_effect=atx_calls.append):
                lib25 = types.SimpleNamespace(**{
                    n: (lambda *_a, **_k: qfe.QF_OK) for n, _, _ in qfe._CAPI_SIGNATURES
                })
                lib25.qf_last_error = lambda: b""
                self.assertIs(qfe._bind(lib25), lib25)
                self.assertFalse(qfe._register_cancel_cb(lib25))
                self.assertIsNone(qfe._CANCEL_CB_REF)
                self.assertEqual(atx_calls, [])

                # Failing / raising qf_set_cancel_cb returns False safely
                lib_bad = types.SimpleNamespace(**vars(lib25))
                lib_bad.qf_set_cancel_cb = lambda cb, ud: qfe.QF_ERR_INTERNAL
                self.assertFalse(qfe._register_cancel_cb(lib_bad))
                lib_exc = types.SimpleNamespace(**vars(lib25))
                lib_exc.qf_set_cancel_cb = lambda cb, ud: (_ for _ in ()).throw(RuntimeError("boom"))
                self.assertFalse(qfe._register_cancel_cb(lib_exc))

                # 38-symbol engine binds qf_set_cancel_cb, stores CFUNCTYPE strong ref, and registers atexit once
                reg_calls = []

                class _CancelReg:
                    def __call__(self, cb, ud):
                        reg_calls.append((cb, ud, qfe._CANCEL_CB_REF is not None))
                        return qfe.QF_OK

                cancel_reg = _CancelReg()
                lib38 = types.SimpleNamespace(**vars(lib25))
                lib38.qf_set_cancel_cb = cancel_reg
                self.assertIs(qfe._bind(lib38), lib38)
                self.assertEqual(cancel_reg.restype, ctypes.c_int)
                self.assertEqual(cancel_reg.argtypes, [ctypes.c_void_p, ctypes.c_void_p])
                self.assertIsNotNone(qfe._CANCEL_CB_REF)
                self.assertIs(qfe._CANCEL_CB_FN, cancel_reg)
                self.assertEqual(len(reg_calls), 1)
                self.assertEqual(atx_calls, [qfe._unregister_cancel_cb])
                self.assertTrue(qfe._register_cancel_cb(lib38))
                self.assertEqual(len(atx_calls), 1)

            # 3. Trampoline polls mm.processing_interrupted() & swallows BaseException / finalizing
            mm.interrupt_current_processing(False)
            self.assertEqual(qfe._CANCEL_CB_REF(None), 0)
            mm.interrupt_current_processing(True)
            self.assertEqual(qfe._CANCEL_CB_REF(None), 1)
            mm.interrupt_current_processing(False)

            with mock.patch.object(sys, "is_finalizing", return_value=True), \
                 mock.patch.object(mm, "processing_interrupted", return_value=True):
                self.assertEqual(qfe._CANCEL_CB_REF(None), 0)
            for err_obj in (RuntimeError("boom"), KeyboardInterrupt("abort")):
                with mock.patch.object(mm, "processing_interrupted", side_effect=err_obj):
                    self.assertEqual(qfe._CANCEL_CB_REF(None), 0)

            # 4. _unregister_cancel_cb drain order + AST mutations (skip drain OR clear before drain -> RED)
            def _verify_cancel_drain(unreg_fn, ns):
                drain_log = []

                def _drain(cb, ud):
                    drain_log.append((cb, ud, ns["_CANCEL_CB_REF"] is not None))
                    return qfe.QF_OK

                ns["_CANCEL_CB_REF"] = object()
                ns["_CANCEL_CB_FN"] = _drain
                unreg_fn()
                self.assertEqual(drain_log, [(None, None, True)])
                self.assertIsNone(ns["_CANCEL_CB_REF"])
                self.assertIsNone(ns["_CANCEL_CB_FN"])

            _verify_cancel_drain(qfe._unregister_cancel_cb, qfe.__dict__)
            eng_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_engine.py"))
            unreg_ast = next(
                n for n in eng_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_unregister_cancel_cb"
            )
            mut_skip = copy.deepcopy(unreg_ast)
            w_skip = next(s for s in mut_skip.body if isinstance(s, ast.With))
            w_skip.body = [s for s in w_skip.body if not isinstance(s, ast.If)]
            ns_skip = {"_CANCEL_CB_LOCK": qfe._CANCEL_CB_LOCK, "_CANCEL_CB_REF": None, "_CANCEL_CB_FN": None}
            exec(compile(ast.Module(body=[mut_skip], type_ignores=[]), "mut_cancel_skip", "exec"), ns_skip)
            with self.assertRaises(AssertionError):
                _verify_cancel_drain(ns_skip["_unregister_cancel_cb"], ns_skip)

            mut_inv = copy.deepcopy(unreg_ast)
            w_inv = next(s for s in mut_inv.body if isinstance(s, ast.With))
            if_i = next(i for i, s in enumerate(w_inv.body) if isinstance(s, ast.If))
            w_inv.body.insert(if_i, w_inv.body.pop())
            ns_inv = {"_CANCEL_CB_LOCK": qfe._CANCEL_CB_LOCK, "_CANCEL_CB_REF": None, "_CANCEL_CB_FN": None}
            exec(compile(ast.Module(body=[mut_inv], type_ignores=[]), "mut_cancel_inv", "exec"), ns_inv)
            with self.assertRaises(AssertionError):
                _verify_cancel_drain(ns_inv["_unregister_cancel_cb"], ns_inv)

            # 3b. sys.modules["comfy"] fallback branch (when "comfy.model_management" is absent from sys.modules)
            saved_cmm = sys.modules.pop("comfy.model_management", None)
            try:
                mm.interrupt_current_processing(True)
                self.assertEqual(qfe._cancel_poll_trampoline(None), 1)
                mm.interrupt_current_processing(False)
                self.assertEqual(qfe._cancel_poll_trampoline(None), 0)
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                with mock.patch.object(mm, "extra_reserved_memory", return_value=256 * MIB):
                    self.assertTrue(qfe._sync_host_reserved_vram_env())
                    self.assertEqual(os.environ[qfe._ENV_HOST_RESERVED_VRAM_MB], "256")
            finally:
                if saved_cmm is not None:
                    sys.modules["comfy.model_management"] = saved_cmm

            # 5. _sync_host_reserved_vram_env sync + user override + guards + 3 native call sites + mutations
            os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
            with mock.patch.object(mm, "extra_reserved_memory", return_value=858993459.2):
                self.assertTrue(qfe._sync_host_reserved_vram_env())
                self.assertEqual(os.environ[qfe._ENV_HOST_RESERVED_VRAM_MB], str(int(858993459.2) >> 20))
            os.environ[qfe._ENV_HOST_RESERVED_VRAM_MB] = "0"
            with mock.patch.object(mm, "extra_reserved_memory", return_value=600 * MIB):
                self.assertFalse(qfe._sync_host_reserved_vram_env())
                self.assertEqual(os.environ[qfe._ENV_HOST_RESERVED_VRAM_MB], "0")
            os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
            with mock.patch.object(mm, "extra_reserved_memory", side_effect=RuntimeError("oom query failed")):
                self.assertFalse(qfe._sync_host_reserved_vram_env())
                self.assertNotIn(qfe._ENV_HOST_RESERVED_VRAM_MB, os.environ)
            for bad_val in (True, -1, float("nan"), float("inf"), "600"):
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                with mock.patch.object(mm, "extra_reserved_memory", return_value=bad_val):
                    self.assertFalse(qfe._sync_host_reserved_vram_env())
                    self.assertNotIn(qfe._ENV_HOST_RESERVED_VRAM_MB, os.environ)

            # 5b. Verify load_lib(), create_transformer(), and _open_native_session() all sync BEFORE native call (+ mutations)
            with mock.patch.object(mm, "extra_reserved_memory", return_value=512 * MIB):
                # Site 1: qfe.load_lib()
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                prev_lib = qfe._LIB
                try:
                    qfe._LIB = object()
                    self.assertIs(qfe.load_lib(), qfe._LIB)
                    self.assertEqual(os.environ.get(qfe._ENV_HOST_RESERVED_VRAM_MB), "512")
                finally:
                    qfe._LIB = prev_lib

                # Mutation site 1: drop _sync_host_reserved_vram_env in load_lib
                load_ast = next(n for n in eng_tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_lib")
                mut_load = copy.deepcopy(load_ast)
                mut_load.body = [
                    s for s in mut_load.body
                    if not (
                        isinstance(s, ast.Expr)
                        and isinstance(s.value, ast.Call)
                        and (
                            (isinstance(s.value.func, ast.Name) and s.value.func.id == "_sync_host_reserved_vram_env")
                            or (isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "_sync_host_reserved_vram_env")
                        )
                    )
                ]
                ns_load = dict(qfe.load_lib.__globals__)
                ns_load["_rs"] = types.SimpleNamespace(_LIB=object(), _LIB_LOCK=qfe._rs._LIB_LOCK, _ENGINE_DEVICE=None)
                ast.fix_missing_locations(mut_load)
                exec(compile(ast.Module(body=[mut_load], type_ignores=[]), "mut_load", "exec"), ns_load)
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                ns_load["load_lib"]()
                self.assertNotIn(qfe._ENV_HOST_RESERVED_VRAM_MB, os.environ)

                # Site 2: qfe.create_transformer()
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                seen_env_create = []

                class _CreateLib:
                    def qf_xfm_create(self, _p, handle_p):
                        seen_env_create.append(os.environ.get(qfe._ENV_HOST_RESERVED_VRAM_MB))
                        handle_p._obj.value = 0x7777
                        return qfe.QF_OK

                    def qf_last_error(self):
                        return b""

                p_create = qfe.QFXfmCreateParams(struct_size=ctypes.sizeof(qfe.QFXfmCreateParams))
                qfe.create_transformer(_CreateLib(), create_params=p_create)
                self.assertEqual(seen_env_create, ["512"])

                # Mutation site 2: drop _sync_host_reserved_vram_env in create_transformer
                ct_ast = next(n for n in eng_tree.body if isinstance(n, ast.FunctionDef) and n.name == "create_transformer")
                mut_ct = copy.deepcopy(ct_ast)
                mut_ct.body = [
                    s for s in mut_ct.body
                    if not (
                        isinstance(s, ast.Expr)
                        and isinstance(s.value, ast.Call)
                        and (
                            (isinstance(s.value.func, ast.Name) and s.value.func.id == "_sync_host_reserved_vram_env")
                            or (isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "_sync_host_reserved_vram_env")
                        )
                    )
                ]
                ns_ct = dict(qfe.__dict__)
                ast.fix_missing_locations(mut_ct)
                exec(compile(ast.Module(body=[mut_ct], type_ignores=[]), "mut_ct", "exec"), ns_ct)
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                seen_env_create.clear()
                ns_ct["create_transformer"](_CreateLib(), create_params=p_create)
                self.assertEqual(seen_env_create, [None])

                # Site 3: qfm.QFSessionModelMixin._open_native_session()
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                seen_env_begin = []

                class _BeginSyncLib:
                    def qf_xfm_session_begin(self, _xfm, _bpx, sess_p):
                        seen_env_begin.append(os.environ.get(qfe._ENV_HOST_RESERVED_VRAM_MB))
                        sess_p._obj.value = 0x8888
                        return qfe.QF_OK

                    def qf_xfm_session_end(self, _sess):
                        return qfe.QF_OK

                    def qf_last_error(self):
                        return b""

                m_sync = _ColdTorchModel(qfe.QFEngineHandle(_BeginSyncLib(), ctypes.c_void_p(XFM_PTR), capacity_bytes=1024))
                m_sync._ctx_key_assigner = qfm._CtxKeyAssigner()
                m_sync._num_steps = 1
                m_sync._open_native_session("SYNC", (1, 1, 1), qfe.QF_DTYPE_FP16, 64, 64, {}, skip_end_if_open=True)
                self.assertEqual(seen_env_begin, ["512"])

                # Mutation site 3: drop _sync_host_reserved_vram_env in _open_native_session
                mp_tree_sync = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_modelpatcher.py"))
                mixin_sync = next(n for n in mp_tree_sync.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
                ons_ast = next(n for n in mixin_sync.body if isinstance(n, ast.FunctionDef) and n.name == "_open_native_session")
                mut_ons = copy.deepcopy(ons_ast)
                for node in ast.walk(mut_ons):
                    if (isinstance(node, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "sync_fn" for t in node.targets)):
                        node.value = ast.Constant(value=None)
                ns_ons = dict(qfm.__dict__)
                ast.fix_missing_locations(mut_ons)
                exec(compile(ast.Module(body=[mut_ons], type_ignores=[]), "mut_ons", "exec"), ns_ons)
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
                seen_env_begin.clear()
                ns_ons["_open_native_session"](m_sync, "SYNC", (1, 1, 1), qfe.QF_DTYPE_FP16, 64, 64, {}, skip_end_if_open=True)
                self.assertEqual(seen_env_begin, [None])

            # 6. _call_denoise_step & _call_denoise_step_av turn QF_ERR_CANCELLED -> InterruptProcessingException
            #    and close open session + set _qf_needs_begin = True (tested both with flag True & False)
            class _CancelLib:
                def __init__(self):
                    self.ended = []

                def qf_xfm_step(self, sess, _p):
                    return qfe.QF_ERR_CANCELLED

                def qf_xfm_step_av(self, sess, _mp):
                    return qfe.QF_ERR_CANCELLED

                def qf_xfm_session_end(self, sess):
                    self.ended.append(sess.value)
                    return qfe.QF_OK

                def qf_last_error(self):
                    return b"cancelled"

            for method_name, struct_arg in (
                ("_call_denoise_step", qfe.QFStepParams()),
                ("_call_denoise_step_av", qfe.QFStepAvParams()),
            ):
                for flag_init in (True, False):
                    clib = _CancelLib()
                    eng = qfe.QFEngineHandle(clib, ctypes.c_void_p(XFM_PTR), capacity_bytes=1024)
                    m = _ColdTorchModel(eng)
                    m._qf_needs_begin = False
                    eng.current_session = ctypes.c_void_p(0xF111)
                    mm.interrupt_current_processing(flag_init)
                    with self.assertRaises(mm.InterruptProcessingException):
                        getattr(m, method_name)(struct_arg, "TEST")
                    self.assertEqual(clib.ended, [0xF111])
                    self.assertIsNone(eng.current_session)
                    self.assertTrue(m._qf_needs_begin)
                    self.assertFalse(mm.processing_interrupted())

            # Mutation arms: strip QF_ERR_CANCELLED branch in BOTH _call_denoise_step & _call_denoise_step_av -> RuntimeError
            mp_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_modelpatcher.py"))
            mixin_ast = next(n for n in mp_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
            for step_meth, struct_arg in (
                ("_call_denoise_step", qfe.QFStepParams()),
                ("_call_denoise_step_av", qfe.QFStepAvParams()),
            ):
                step_ast = next(n for n in mixin_ast.body if isinstance(n, ast.FunctionDef) and n.name == step_meth)
                mut_step = copy.deepcopy(step_ast)
                for node in ast.walk(mut_step):
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "cancel_code" for t in node.targets):
                        node.value = ast.Constant(value=None)
                ns_step = dict(qfm.__dict__)
                ast.fix_missing_locations(mut_step)
                exec(compile(ast.Module(body=[mut_step], type_ignores=[]), f"mut_{step_meth}", "exec"), ns_step)
                clib_mut = _CancelLib()
                eng_mut = qfe.QFEngineHandle(clib_mut, ctypes.c_void_p(XFM_PTR), capacity_bytes=1024)
                m_mut = _ColdTorchModel(eng_mut)
                eng_mut.current_session = ctypes.c_void_p(0xF222)
                with self.assertRaises(RuntimeError):
                    ns_step[step_meth](m_mut, struct_arg, "MUT")
        finally:
            qfe._CANCEL_CB_REF = prev_ref
            qfe._CANCEL_CB_FN = prev_fn
            qfe._CANCEL_CB_ATEXIT_REGISTERED = prev_atx
            mm.interrupt_current_processing(prev_int)
            if prev_env is None:
                os.environ.pop(qfe._ENV_HOST_RESERVED_VRAM_MB, None)
            else:
                os.environ[qfe._ENV_HOST_RESERVED_VRAM_MB] = prev_env

    def test_all_4_patchers_sigma_cache_cfg_and_non_tensor_schedule(self):
        import gc
        import weakref

        qfh3 = importlib.import_module("qf_modelpatcher_contract.qf_h3_modelpatcher")
        qfltx = importlib.import_module("qf_modelpatcher_contract.qf_ltx_modelpatcher")

        class _StepRecLib:
            def __init__(self):
                self.begins = 0
                self.steps = []

            def qf_xfm_session_begin(self, _xfm, _bpx, sess_p):
                self.begins += 1
                sess_p._obj.value = 0x9000 + self.begins
                return qfe.QF_OK

            def qf_xfm_session_end(self, _sess):
                return qfe.QF_OK

            def qf_xfm_unload_vram(self, _xfm, _target_bytes, out_freed_ptr):
                out_freed_ptr._obj.value = 0
                return qfe.QF_OK

            def qf_xfm_step(self, _sess, p_p):
                p = p_p._obj
                self.steps.append((int(p.step_index), float(p.sigma)))
                return qfe.QF_OK

            def qf_xfm_step_av(self, _sess, mp_p):
                p = mp_p._obj.base
                self.steps.append((int(p.step_index), float(p.sigma)))
                return qfe.QF_OK

            def qf_last_error(self):
                return b""

        class _ImgSub(qfm.QFImageSessionModel, torch.nn.Module):
            _TAG = "IMGSUB"
            _NO_COND_HINT = "missing"
            _REFUSED_HINT = "refused"

            def __init__(self, eng):
                torch.nn.Module.__init__(self)
                self.device = torch.device("cpu")
                self.latent_format = types.SimpleNamespace(spacial_downscale_ratio=16, latent_channels=4)
                self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)
                self._init_session_state(eng)
                self._qf_needs_begin = True
                self.set_video_enhance(False)

        class _AvSub(qfm.QFAVSessionModel):
            _TAG = "AVSUB"
            _NO_COND_HINT = "missing"

            def __init__(self, eng):
                self.device = torch.device("cpu")
                self.latent_format = types.SimpleNamespace(spacial_downscale_ratio=16, latent_channels=4)
                self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)
                self._init_session_state(eng)
                self._qf_needs_begin = True
                self.set_video_enhance(False)

            def _av_unpack_and_validate(self, x, c_crossattn, _to):
                return x, x, c_crossattn, types.SimpleNamespace(nested=False, orig_x=x)

            def _av_prepare_session(self, x_vid, _x_aud, vemb, to, _kw, opening, sig_vals=None):
                if opening:
                    self._stage_schedule(to, self._TAG)
                    self._open_native_session(
                        self._TAG, (1, int(vemb.shape[1]), int(vemb.shape[2])),
                        qfe.QF_DTYPE_BF16, 64, 64, {}, skip_end_if_open=True,
                    )
                    self._qf_needs_begin = False

            def _av_step_tensors(self, x_vid, x_aud, vemb, _meta, sigma, sig_all, _to, _kw, step_index,
                                 sig_vals=None):
                batch = int(x_vid.shape[0])
                if sig_vals is None:
                    sig_vals = self._extract_sigma_values(sigma, sig_all)
                out_v = torch.empty_like(x_vid)
                out_a = torch.empty_like(x_aud)
                for i in range(batch):
                    self._execute_av_group_step(
                        vid_in=x_vid[i:i + 1].contiguous(), vid_dims=(1, 4, 4), vid_out=out_v[i:i + 1],
                        aud_in=x_aud[i:i + 1].contiguous(), aud_dims=(1, 4, 4), aud_out=out_a[i:i + 1],
                        vi=vemb[i:i + 1].contiguous(), sig_i=(sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]),
                        step_index=step_index, ctx_key=i + 1, audio_scale=1.0, ref_active=False, group_i=i,
                    )
                return out_v, out_a

            def _av_repack_output(self, out_vid, _out_aud, _meta, _sigma):
                return out_vid

        def _make_patcher_case(kind):
            lib = _StepRecLib()
            eng = qfe.QFEngineHandle(lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)
            if kind == "QFImageSessionModel":
                m = _ImgSub(eng)
                x = torch.ones((2, 4, 2, 2), dtype=torch.bfloat16)
                ctx = torch.ones((2, 3, 4), dtype=torch.bfloat16)
                kw = {}
            elif kind == "QFAVSessionModel":
                m = _AvSub(eng)
                x = torch.ones((2, 4, 4), dtype=torch.bfloat16)
                ctx = torch.ones((2, 3, 4), dtype=torch.bfloat16)
                kw = {}
            elif kind == "QFH3Model":
                cfg = importlib.import_module("comfy.supported_models").MiniMaxH3(
                    {"image_model": "minimax_h3", "disable_unet_model_creation": True}
                )
                qfm.ensure_model_config_attrs(cfg)
                m = qfh3.QFH3Model(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                vshape, ashape = (1, 24, 2, 4, 4), (1, 32, 2, 8)
                m.latent_shapes = [list(vshape), list(ashape)]
                xv = torch.ones((2,) + vshape[1:], dtype=torch.float32)
                xa = torch.ones((2,) + ashape[1:], dtype=torch.float32)
                x = torch.cat([xv.reshape(2, -1), xa.reshape(2, -1)], dim=1).unsqueeze(1)
                ctx = torch.ones((2, 3, 16), dtype=torch.bfloat16)
                m.extra_conds(cross_attn=ctx)
                kw = {}
            else:
                assert kind == "QFLTXAVModel"
                cfg = importlib.import_module("comfy.supported_models").LTXAV(
                    {"image_model": "ltxav", "disable_unet_model_creation": True}
                )
                qfm.ensure_model_config_attrs(cfg)
                m = qfltx.QFLTXAVModel(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                vshape, ashape = (1, 128, 1, 2, 2), (1, 8, 2, 16)
                m.latent_shapes = [list(vshape), list(ashape)]
                xv = torch.ones((2,) + vshape[1:], dtype=torch.float32)
                xa = torch.ones((2,) + ashape[1:], dtype=torch.float32)
                x = torch.cat([xv.reshape(2, -1), xa.reshape(2, -1)], dim=1).unsqueeze(1)
                ctx = torch.ones((2, 3, 3840), dtype=torch.bfloat16)
                ec = m.extra_conds(cross_attn=ctx, frame_rate=24.0, unprocessed_ltxav_embeds=True)
                kw = {"frame_rate": ec["frame_rate"].cond}
            return m, lib, eng, x, ctx, kw

        orig_detach = torch.Tensor.detach
        orig_to = torch.Tensor.to
        orig_getitem = torch.Tensor.__getitem__
        orig_item = torch.Tensor.item
        n_steps = 20

        # 1. All 4 Patcher subclasses: 20-step CFG (batch=2) on Tensor schedule (1 transfer, 0 sched[k], 0 .item()),
        #    Heun interpolated sigma parity, and Python list/tuple non-Tensor schedule support
        for kind in ("QFImageSessionModel", "QFAVSessionModel", "QFH3Model", "QFLTXAVModel"):
            with self.subTest(patcher=kind, mode="tensor_20_steps_cfg2"):
                m, lib, _eng, x, ctx, kw = _make_patcher_case(kind)
                sched_t = torch.linspace(1.0, 0.0, n_steps + 1, dtype=torch.float32)
                sched_ptr = sched_t.data_ptr()
                detach_calls = []
                to_calls = []
                sched_getitem_calls = []
                item_calls = []

                def spy_detach(self_t):
                    if self_t is sched_t:
                        detach_calls.append(1)
                    return orig_detach(self_t)

                def spy_to(self_t, *a, **k):
                    if self_t is sched_t or (self_t.numel() == n_steps + 1 and self_t.data_ptr() == sched_ptr):
                        to_calls.append((a, k))
                    return orig_to(self_t, *a, **k)

                def spy_getitem(self_t, idx):
                    if self_t is sched_t:
                        sched_getitem_calls.append(idx)
                    return orig_getitem(self_t, idx)

                def spy_item(self_t):
                    item_calls.append(tuple(self_t.shape))
                    return orig_item(self_t)

                opts = {"sample_sigmas": sched_t, "cond_or_uncond": [0, 1], "uuids": ["p", "n"]}
                with (
                    mock.patch.object(torch.Tensor, "detach", spy_detach),
                    mock.patch.object(torch.Tensor, "to", spy_to),
                    mock.patch.object(torch.Tensor, "__getitem__", spy_getitem),
                    mock.patch.object(torch.Tensor, "item", spy_item),
                ):
                    for step in range(n_steps):
                        sv = 1.0 - step / n_steps
                        sig = torch.tensor([sv, sv], dtype=torch.float32)
                        m._apply_model(x, sig, c_crossattn=ctx, transformer_options=opts, **kw)
                    # Heun interpolated off-grid sigma with distinct per-CFG-group values:
                    # sched_t[1]=0.95, sched_t[2]=0.90 -> sig0=0.91 maps to step_index=2, preserves exact sig0/sig1
                    heun_sig = torch.tensor([0.91, 0.87], dtype=torch.float32)
                    m._apply_model(x, heun_sig, c_crossattn=ctx, transformer_options=opts, **kw)

                self.assertEqual(len(detach_calls), 1, f"{kind} detached sample_sigmas != 1: {detach_calls}")
                self.assertEqual(len(to_calls), 1, f"{kind} moved sample_sigmas != 1: {to_calls}")
                self.assertEqual(sched_getitem_calls, [])
                self.assertEqual(item_calls, [])
                self.assertEqual(len(lib.steps), (n_steps + 1) * 2)
                for step in range(n_steps):
                    want_s = 1.0 - step / n_steps
                    for g in (0, 1):
                        s_idx, s_val = lib.steps[step * 2 + g]
                        self.assertEqual(s_idx, step)
                        self.assertAlmostEqual(s_val, want_s, places=5)
                h0_idx, h0_val = lib.steps[-2]
                h1_idx, h1_val = lib.steps[-1]
                self.assertEqual((h0_idx, h1_idx), (2, 2))
                self.assertAlmostEqual(h0_val, 0.91, places=5)
                self.assertAlmostEqual(h1_val, 0.87, places=5)

            for seq_kind, make_seq in (
                ("list", lambda vals: list(vals)),
                ("tuple", lambda vals: tuple(vals)),
            ):
                with self.subTest(patcher=kind, mode=f"non_tensor_{seq_kind}"):
                    m, lib, _eng, x, ctx, kw = _make_patcher_case(kind)
                    sched_seq = make_seq(1.0 - i / n_steps for i in range(n_steps + 1))
                    opts = {"sample_sigmas": sched_seq, "cond_or_uncond": [0, 1], "uuids": ["p", "n"]}
                    for step in range(n_steps):
                        sv = 1.0 - step / n_steps
                        m._apply_model(
                            x, torch.tensor([sv, sv], dtype=torch.float32),
                            c_crossattn=ctx, transformer_options=opts, **kw,
                        )
                    self.assertEqual([idx for idx, _ in lib.steps], [s for s in range(n_steps) for _ in (0, 1)])
                    if seq_kind == "list":
                        # Non-Tensor list mutated in-place is picked up immediately without stale cache
                        sched_seq[1] = 0.77
                        m._apply_model(
                            x, torch.tensor([0.78, 0.78], dtype=torch.float32),
                            c_crossattn=ctx, transformer_options=opts, **kw,
                        )
                        self.assertEqual(lib.steps[-2][0], 1)

        # 2. In-place Tensor _version mutation invalidation + id()-reuse / identity guard + unload/end_session ref clear
        def _verify_tensor_version_invalidation(model_obj):
            sched_mut = torch.tensor([1.0, 0.8, 0.5, 0.0], dtype=torch.float32)
            opts_mut = {"sample_sigmas": sched_mut}
            sig_probe = torch.tensor([0.52, 0.52], dtype=torch.float32)
            sig_vals = model_obj._extract_sigma_values(sig_probe, sig_probe.reshape(-1))
            idx_before = model_obj._sigma_step_index(sig_probe, sig_probe.reshape(-1), opts_mut, sig_cur=sig_vals[0])
            self.assertEqual(idx_before, 2)
            sched_mut[1] = 0.51  # in-place edit increments _version
            idx_after = model_obj._sigma_step_index(sig_probe, sig_probe.reshape(-1), opts_mut, sig_cur=sig_vals[0])
            self.assertEqual(idx_after, 1)

        m_ver, _lib_v, eng_v, x_v, ctx_v, _kw_v = _make_patcher_case("QFImageSessionModel")
        _verify_tensor_version_invalidation(m_ver)

        # Identity check (`sched is self._sched_src_ref`) protects against poisoned key / id() reuse
        t_orig = torch.tensor([1.0, 0.75, 0.5, 0.0], dtype=torch.float32)
        t_other = torch.tensor([1.0, 0.51, 0.5, 0.0], dtype=torch.float32)
        self.assertEqual(m_ver._cached_cpu_schedule({"sample_sigmas": t_orig}), (1.0, 0.75, 0.5, 0.0))
        m_ver._sched_cache_key = (id(t_other), int(getattr(t_other, "_version", -1)), int(t_other.numel()))
        m_ver._sched_src_ref = object()  # simulate GC'd / different object sharing id/version/numel
        self.assertAlmostEqual(m_ver._cached_cpu_schedule({"sample_sigmas": t_other})[1], 0.51, places=5)

        # Session end / partially_unload / detach / _sampling_geometry clear _sched_src_ref (no pinned tensor leak)
        for clear_action in ("process_latent_out", "partially_unload", "detach", "sampling_geometry"):
            with self.subTest(clear_action=clear_action):
                mc, _lc, _ec, xc, ctxc, kwc = _make_patcher_case("QFImageSessionModel")
                pc = qfm.QFModelPatcher(mc, torch.device("cpu"), torch.device("cpu"))
                sched_pin = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
                wr = weakref.ref(sched_pin)
                mc._apply_model(
                    xc, torch.tensor([1.0, 1.0]), c_crossattn=ctxc,
                    transformer_options={"sample_sigmas": sched_pin, "cond_or_uncond": [0, 1], "uuids": ["a", "b"]},
                    **kwc,
                )
                self.assertIs(mc._sched_src_ref, sched_pin)
                if clear_action == "process_latent_out":
                    mc._close_session_on_latent_out("IMGSUB", "qf_xfm_step")
                elif clear_action == "partially_unload":
                    pc.partially_unload(pc.offload_device, 1024)
                elif clear_action == "detach":
                    pc.detach(True)
                else:
                    fake_ex = types.SimpleNamespace(class_obj=types.SimpleNamespace(model_patcher=pc, model_options={}))

                    class _NoopEx:
                        def __init__(self, c):
                            self.class_obj = c

                        def __call__(self, *a, **k):
                            return None

                    qfm.QFModelPatcher._sampling_geometry(_NoopEx(fake_ex.class_obj), latent_shapes=None)
                self.assertIsNone(mc._sched_src_ref)
                del sched_pin
                gc.collect()
                self.assertIsNone(wr(), f"{clear_action} leaked reference to sample_sigmas tensor")

        # 3. M17 Mutation arm (U38): drop _version from _cached_cpu_schedule cache key -> in-place tensor edit reads stale schedule -> RED
        mp_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_modelpatcher.py"))
        mixin_ast = next(n for n in mp_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
        ccs_ast = next(n for n in mixin_ast.body if isinstance(n, ast.FunctionDef) and n.name == "_cached_cpu_schedule")
        mut_ccs = copy.deepcopy(ccs_ast)
        replaced_ver = 0
        for node in ast.walk(mut_ccs):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                    and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "_version"):
                node.args[1].value = "_missing_version_field"
                replaced_ver += 1
        self.assertEqual(replaced_ver, 1)
        ns_ccs = dict(qfm.__dict__)
        ast.fix_missing_locations(mut_ccs)
        exec(compile(ast.Module(body=[mut_ccs], type_ignores=[]), "mut_m17_version", "exec"), ns_ccs)

        class _MutVersionImg(_ImgSub):
            _cached_cpu_schedule = ns_ccs["_cached_cpu_schedule"]

        m_mut_ver = _MutVersionImg(eng_v)
        with self.assertRaises(AssertionError):
            _verify_tensor_version_invalidation(m_mut_ver)

    def test_inference_mode_all_6_patchers_exceptions_and_m17b(self):
        import gc
        import weakref

        qfh3 = importlib.import_module("qf_modelpatcher_contract.qf_h3_modelpatcher")
        qfltx = importlib.import_module("qf_modelpatcher_contract.qf_ltx_modelpatcher")
        qkrea = importlib.import_module("qf_modelpatcher_contract.qf_krea2_modelpatcher")
        qqi21 = importlib.import_module("qf_modelpatcher_contract.qf_qwenimage21_modelpatcher")
        qmoss = importlib.import_module("qf_modelpatcher_contract.qf_moss_modelpatcher")
        qh3i = importlib.import_module("qf_modelpatcher_contract.qf_h3_image_modelpatcher")
        sm = importlib.import_module("comfy.supported_models")

        class _FullStepRecLib:
            def __init__(self, fail_on_begin=False, step_exc=None, step_status=qfe.QF_OK):
                self.begins = 0
                self.steps = []
                self.fail_on_begin = fail_on_begin
                self.step_exc = step_exc
                self.step_status = step_status

            def qf_xfm_session_begin(self, _xfm, _bpx, sess_p):
                if self.fail_on_begin:
                    return qfe.QF_ERR_BACKEND
                self.begins += 1
                sess_p._obj.value = 0xA000 + self.begins
                return qfe.QF_OK

            def qf_xfm_session_end(self, _sess):
                return qfe.QF_OK

            def qf_xfm_unload_vram(self, _xfm, _target_bytes, out_freed_ptr):
                out_freed_ptr._obj.value = 0
                return qfe.QF_OK

            def qf_xfm_step(self, _sess, p_p):
                if self.step_exc is not None:
                    raise self.step_exc
                if self.step_status != qfe.QF_OK:
                    return self.step_status
                p = p_p._obj
                self.steps.append((int(p.step_index), float(p.sigma)))
                return qfe.QF_OK

            def qf_xfm_step_av(self, _sess, mp_p):
                if self.step_exc is not None:
                    raise self.step_exc
                if self.step_status != qfe.QF_OK:
                    return self.step_status
                p = mp_p._obj.base
                self.steps.append((int(p.step_index), float(p.sigma)))
                return qfe.QF_OK

            def qf_last_error(self):
                return b"simulated engine failure"

        class _ImgSubInf(qfm.QFImageSessionModel, torch.nn.Module):
            _TAG = "IMGINF"
            _NO_COND_HINT = "missing"
            _REFUSED_HINT = "refused"

            def __init__(self, eng):
                torch.nn.Module.__init__(self)
                self.device = torch.device("cpu")
                self.latent_format = types.SimpleNamespace(spacial_downscale_ratio=16, latent_channels=4)
                self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)
                self._init_session_state(eng)
                self._qf_needs_begin = True
                self.set_video_enhance(False)

        class _AvSubInf(qfm.QFAVSessionModel):
            _TAG = "AVINF"
            _NO_COND_HINT = "missing"

            def __init__(self, eng):
                self.device = torch.device("cpu")
                self.latent_format = types.SimpleNamespace(spacial_downscale_ratio=16, latent_channels=4)
                self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)
                self._init_session_state(eng)
                self._qf_needs_begin = True
                self.set_video_enhance(False)

            def _av_unpack_and_validate(self, x, c_crossattn, _to):
                return x, x, c_crossattn, types.SimpleNamespace(nested=False, orig_x=x)

            def _av_prepare_session(self, x_vid, _x_aud, vemb, to, _kw, opening, sig_vals=None):
                if opening:
                    self._stage_schedule(to, self._TAG)
                    self._open_native_session(
                        self._TAG, (1, int(vemb.shape[1]), int(vemb.shape[2])),
                        qfe.QF_DTYPE_BF16, 64, 64, {}, skip_end_if_open=True,
                    )
                    self._qf_needs_begin = False

            def _av_step_tensors(self, x_vid, x_aud, vemb, _meta, sigma, sig_all, _to, _kw, step_index,
                                 sig_vals=None):
                batch = int(x_vid.shape[0])
                if sig_vals is None:
                    sig_vals = self._extract_sigma_values(sigma, sig_all)
                out_v = torch.empty_like(x_vid)
                out_a = torch.empty_like(x_aud)
                for i in range(batch):
                    self._execute_av_group_step(
                        vid_in=x_vid[i:i + 1].contiguous(), vid_dims=(1, 4, 4), vid_out=out_v[i:i + 1],
                        aud_in=x_aud[i:i + 1].contiguous(), aud_dims=(1, 4, 4), aud_out=out_a[i:i + 1],
                        vi=vemb[i:i + 1].contiguous(), sig_i=(sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]),
                        step_index=step_index, ctx_key=i + 1, audio_scale=1.0, ref_active=False, group_i=i,
                    )
                return out_v, out_a

            def _av_repack_output(self, out_vid, _out_aud, _meta, _sigma):
                return out_vid

        def _make_any_patcher(kind, *, fail_on_begin=False, step_exc=None, step_status=qfe.QF_OK):
            lib = _FullStepRecLib(fail_on_begin=fail_on_begin, step_exc=step_exc, step_status=step_status)
            eng = qfe.QFEngineHandle(lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)
            kw = {}
            if kind == "QFImageSessionModel":
                m = _ImgSubInf(eng)
                x = torch.ones((2, 4, 2, 2), dtype=torch.bfloat16)
                ctx = torch.ones((2, 3, 4), dtype=torch.bfloat16)
                batch = 2
            elif kind == "QFAVSessionModel":
                m = _AvSubInf(eng)
                x = torch.ones((2, 4, 4), dtype=torch.bfloat16)
                ctx = torch.ones((2, 3, 4), dtype=torch.bfloat16)
                batch = 2
            elif kind == "QFKrea2Model":
                cfg = sm.Krea2({"image_model": "krea2", "disable_unet_model_creation": True})
                qfm.ensure_model_config_attrs(cfg)
                m = qkrea.QFKrea2Model(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                ch = int(m.latent_format.latent_channels)
                x = torch.ones((2, ch, 4, 4), dtype=torch.bfloat16)
                ctx = torch.ones((2, 3, 16), dtype=torch.bfloat16)
                m.extra_conds(cross_attn=ctx)
                batch = 2
            elif kind == "QFQwenImage21Model":
                cfg = sm.QwenImage21({"image_model": "qwen_image21", "disable_unet_model_creation": True})
                qfm.ensure_model_config_attrs(cfg)
                m = qqi21.QFQwenImage21Model(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                ch = int(m.latent_format.latent_channels)
                x = torch.ones((2, ch, 4, 4), dtype=torch.bfloat16)
                ctx = torch.ones((2, 3, 16), dtype=torch.bfloat16)
                m.extra_conds(cross_attn=ctx)
                batch = 2
            elif kind == "QFMossImageModel":
                cfg = qmoss._MOSS_SUPPORTED({
                    "image_model": "moss_image", "disable_unet_model_creation": True,
                    "in_channels": int(qmoss._MOSS_SUPPORTED.latent_format.latent_channels),
                })
                qfm.ensure_model_config_attrs(cfg)
                m = qmoss.QFMossImageModel(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                ch = int(m.latent_format.latent_channels)
                x = torch.ones((2, ch, 4, 4), dtype=torch.bfloat16)
                ctx = torch.ones((2, 3, 16), dtype=torch.bfloat16)
                m.extra_conds(cross_attn=ctx)
                batch = 2
            elif kind == "QFH3ImageModel":
                cfg = qh3i._H3_IMAGE_SUPPORTED({
                    "image_model": "minimax_h3_image", "disable_unet_model_creation": True,
                    "pdd_steps": 4, "pdd_sigmas": [1.0, 0.75, 0.5, 0.25, 0.0],
                })
                qfm.ensure_model_config_attrs(cfg)
                m = qh3i.QFH3ImageModel(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                ch = int(m.latent_format.latent_channels)
                x = torch.ones((1, ch, 1, 2, 2), dtype=torch.bfloat16)
                ctx = torch.ones((1, 3, 16), dtype=torch.bfloat16)
                m.extra_conds(cross_attn=ctx)
                batch = 1
            elif kind == "QFH3Model":
                cfg = sm.MiniMaxH3({"image_model": "minimax_h3", "disable_unet_model_creation": True})
                qfm.ensure_model_config_attrs(cfg)
                m = qfh3.QFH3Model(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                vshape, ashape = (1, 24, 2, 4, 4), (1, 32, 2, 8)
                m.latent_shapes = [list(vshape), list(ashape)]
                xv = torch.ones((2,) + vshape[1:], dtype=torch.float32)
                xa = torch.ones((2,) + ashape[1:], dtype=torch.float32)
                x = torch.cat([xv.reshape(2, -1), xa.reshape(2, -1)], dim=1).unsqueeze(1)
                ctx = torch.ones((2, 3, 16), dtype=torch.bfloat16)
                m.extra_conds(cross_attn=ctx)
                batch = 2
            else:
                assert kind == "QFLTXAVModel"
                cfg = sm.LTXAV({"image_model": "ltxav", "disable_unet_model_creation": True})
                qfm.ensure_model_config_attrs(cfg)
                m = qfltx.QFLTXAVModel(cfg, eng, device=torch.device("cpu"))
                m.set_video_enhance(False)
                vshape, ashape = (1, 128, 1, 2, 2), (1, 8, 2, 16)
                m.latent_shapes = [list(vshape), list(ashape)]
                xv = torch.ones((2,) + vshape[1:], dtype=torch.float32)
                xa = torch.ones((2,) + ashape[1:], dtype=torch.float32)
                x = torch.cat([xv.reshape(2, -1), xa.reshape(2, -1)], dim=1).unsqueeze(1)
                ctx = torch.ones((2, 3, 3840), dtype=torch.bfloat16)
                ec = m.extra_conds(cross_attn=ctx, frame_rate=24.0, unprocessed_ltxav_embeds=True)
                kw = {"frame_rate": ec["frame_rate"].cond}
                batch = 2
            return m, lib, eng, x, ctx, kw, batch

        orig_detach = torch.Tensor.detach
        orig_to = torch.Tensor.to
        orig_getitem = torch.Tensor.__getitem__
        orig_item = torch.Tensor.item
        orig_device_prop = torch.Tensor.device
        n_steps = 20

        # 1. All 4 additional real image family Patcher subclasses (total 6 real subclasses + 2 base classes consistent)
        for kind in ("QFKrea2Model", "QFQwenImage21Model", "QFMossImageModel", "QFH3ImageModel"):
            with self.subTest(family=kind, mode="tensor_20_steps_heun"):
                m, lib, _eng, x, ctx, kw, batch = _make_any_patcher(kind)
                sched_t = torch.linspace(1.0, 0.0, n_steps + 1, dtype=torch.float32)
                sched_ptr = sched_t.data_ptr()
                to_calls = []
                detach_calls = []
                sched_getitem = []
                item_calls = []

                def spy_detach(self_t):
                    if self_t is sched_t:
                        detach_calls.append(1)
                    return orig_detach(self_t)

                def spy_to(self_t, *a, **k):
                    if self_t is sched_t or (self_t.numel() == n_steps + 1 and self_t.data_ptr() == sched_ptr):
                        to_calls.append((a, k))
                    return orig_to(self_t, *a, **k)

                def spy_getitem(self_t, idx):
                    if self_t is sched_t:
                        sched_getitem.append(idx)
                    return orig_getitem(self_t, idx)

                def spy_item(self_t):
                    item_calls.append(tuple(self_t.shape))
                    return orig_item(self_t)

                opts = {"sample_sigmas": sched_t}
                if batch > 1:
                    opts["cond_or_uncond"] = [0, 1]
                    opts["uuids"] = ["p", "n"]
                else:
                    opts["uuids"] = ["p"]
                with (
                    mock.patch.object(torch.Tensor, "detach", spy_detach),
                    mock.patch.object(torch.Tensor, "to", spy_to),
                    mock.patch.object(torch.Tensor, "__getitem__", spy_getitem),
                    mock.patch.object(torch.Tensor, "item", spy_item),
                ):
                    for step in range(n_steps):
                        sv = 1.0 - step / n_steps
                        sig = torch.full((batch,), sv, dtype=torch.float32)
                        m._apply_model(x, sig, c_crossattn=ctx, transformer_options=opts, **kw)
                    heun_vals = [0.91, 0.87][:batch]
                    m._apply_model(x, torch.tensor(heun_vals, dtype=torch.float32),
                                   c_crossattn=ctx, transformer_options=opts, **kw)
                max_detach = 2 if kind == "QFH3ImageModel" else 1
                self.assertLessEqual(len(detach_calls), max_detach, f"{kind} detach={detach_calls}")
                self.assertEqual(len(to_calls), 1, f"{kind} to={to_calls}")
                self.assertEqual(sched_getitem, [])
                self.assertEqual(item_calls, [])
                self.assertEqual(len(lib.steps), (n_steps + 1) * batch)
                for step in range(n_steps):
                    want_s = 1.0 - step / n_steps
                    for g in range(batch):
                        idx_g, val_g = lib.steps[step * batch + g]
                        self.assertEqual(idx_g, step)
                        self.assertAlmostEqual(val_g, want_s, places=5)
                self.assertEqual(lib.steps[-1][0], 2)
                self.assertAlmostEqual(lib.steps[-batch][1], 0.91, places=5)
                if batch > 1:
                    self.assertAlmostEqual(lib.steps[-1][1], 0.87, places=5)

        # 2. torch.inference_mode() regression across CPU + in-place edit + ascending error + mocked/real non-CPU
        def _verify_inference_mode_regression(model_cls):
            lib = _FullStepRecLib()
            eng = qfe.QFEngineHandle(lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)
            m = model_cls(eng)
            with torch.inference_mode():
                t_inf = torch.tensor([1.0, 0.95, 0.5, 0.0], dtype=torch.float32)
                opts_inf = {"sample_sigmas": t_inf}
                sig_probe = torch.tensor([0.68, 0.68], dtype=torch.float32)
                first_last = m._stage_schedule(opts_inf, m._TAG)
                self.assertEqual(first_last, (1.0, 0.0))
                self.assertEqual(m._sigma_step_index(sig_probe, sig_probe.reshape(-1), opts_inf), 2)
                t_inf[1] = 0.7  # in-place CPU inference edit must NOT trigger stale cache
                self.assertAlmostEqual(m._cached_cpu_schedule(opts_inf)[1], 0.7, places=5)
                self.assertEqual(m._sigma_step_index(sig_probe, sig_probe.reshape(-1), opts_inf), 1)
                t_asc = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float32)
                with self.assertRaisesRegex(RuntimeError, "DECREASING"):
                    m._stage_schedule({"sample_sigmas": t_asc}, m._TAG)

        _verify_inference_mode_regression(_ImgSubInf)

        # Full 20-step inference_mode() run across all 6 real families + 2 session base classes (CPU inference tensor)
        for kind in (
            "QFImageSessionModel", "QFAVSessionModel", "QFH3Model", "QFLTXAVModel",
            "QFKrea2Model", "QFQwenImage21Model", "QFMossImageModel", "QFH3ImageModel",
        ):
            with self.subTest(patcher=kind, mode="inference_mode_cpu"):
                m, lib, _eng, x, ctx, kw, batch = _make_any_patcher(kind)
                with torch.inference_mode():
                    sched_inf = torch.linspace(1.0, 0.0, n_steps + 1, dtype=torch.float32)
                    opts = {"sample_sigmas": sched_inf}
                    if batch > 1:
                        opts["cond_or_uncond"] = [0, 1]
                        opts["uuids"] = ["p", "n"]
                    else:
                        opts["uuids"] = ["p"]
                    to_calls = []

                    def spy_inf_to(self_t, *a, **k):
                        if self_t is sched_inf:
                            to_calls.append((a, k))
                        return orig_to(self_t, *a, **k)

                    with mock.patch.object(torch.Tensor, "to", spy_inf_to):
                        for step in range(n_steps):
                            sv = 1.0 - step / n_steps
                            sig = torch.full((batch,), sv, dtype=torch.float32)
                            m._apply_model(x, sig, c_crossattn=ctx, transformer_options=opts, **kw)
                    self.assertEqual(to_calls, [])
                    self.assertEqual([idx for idx, _ in lib.steps],
                                     [s for s in range(n_steps) for _ in range(batch)])
                    asc_inf = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float32)
                    opts_asc = dict(opts, sample_sigmas=asc_inf)
                    m_asc, _l_asc, _e_asc, xa, ctxa, kwa, ba = _make_any_patcher(kind)
                    with self.assertRaisesRegex(RuntimeError, "DECREASING"):
                        m_asc._apply_model(
                            xa, torch.full((ba,), 0.5, dtype=torch.float32),
                            c_crossattn=ctxa, transformer_options=opts_asc, **kwa,
                        )

        # Mocked non-CPU (CUDA) inference_mode tensor: cached 1 transfer across 20 steps + weakref cleared on unload
        m_nc, lib_nc, _e_nc, x_nc, ctx_nc, kw_nc, batch_nc = _make_any_patcher("QFImageSessionModel")
        fake_cuda = torch.device("cuda", 0)
        with torch.inference_mode():
            sched_nc = torch.linspace(1.0, 0.0, n_steps + 1, dtype=torch.float32)
        wr_nc = weakref.ref(sched_nc)
        sched_nc_id = id(sched_nc)
        sched_nc_numel = int(sched_nc.numel())
        sched_nc_ptr = int(sched_nc.data_ptr())
        nc_to_calls = []
        nc_item_calls = []
        nc_getitem_calls = []

        def spy_nc_to(self_t, *a, **k):
            if id(self_t) == sched_nc_id or (int(self_t.numel()) == sched_nc_numel and int(self_t.data_ptr()) == sched_nc_ptr):
                nc_to_calls.append((a, k))
            return orig_to(self_t, *a, **k)

        def spy_nc_item(self_t):
            nc_item_calls.append(tuple(self_t.shape))
            return orig_item(self_t)

        def spy_nc_getitem(self_t, idx):
            if id(self_t) == sched_nc_id:
                nc_getitem_calls.append(idx)
            return orig_getitem(self_t, idx)

        sel_dev = property(lambda s: fake_cuda if id(s) == sched_nc_id else orig_device_prop.__get__(s, torch.Tensor))
        opts_nc = {"sample_sigmas": sched_nc, "cond_or_uncond": [0, 1], "uuids": ["p", "n"]}
        with (
            torch.inference_mode(),
            mock.patch.object(torch.Tensor, "device", sel_dev),
            mock.patch.object(torch.Tensor, "to", spy_nc_to),
            mock.patch.object(torch.Tensor, "item", spy_nc_item),
            mock.patch.object(torch.Tensor, "__getitem__", spy_nc_getitem),
        ):
            for step in range(n_steps):
                sv = 1.0 - step / n_steps
                m_nc._apply_model(
                    x_nc, torch.full((batch_nc,), sv, dtype=torch.float32),
                    c_crossattn=ctx_nc, transformer_options=opts_nc, **kw_nc,
                )
        self.assertEqual(len(nc_to_calls), 1)
        self.assertEqual(nc_item_calls, [])
        self.assertEqual(nc_getitem_calls, [])
        self.assertIs(m_nc._sched_src_ref, sched_nc)
        m_nc._close_session_on_latent_out(m_nc._TAG, "qf_xfm_step")
        self.assertIsNone(m_nc._sched_src_ref)
        opts_nc.clear()
        del sched_nc, opts_nc, sel_dev
        gc.collect()
        self.assertIsNone(wr_nc())

        if torch.cuda.is_available():
            m_rc, lib_rc, _e_rc, x_rc, ctx_rc, kw_rc, batch_rc = _make_any_patcher("QFImageSessionModel")
            with torch.inference_mode():
                sched_cuda = torch.linspace(1.0, 0.0, n_steps + 1, device="cuda", dtype=torch.float32)
                sig_cuda_asc = torch.tensor([0.2, 0.5, 0.9], device="cuda", dtype=torch.float32)
            wr_rc = weakref.ref(sched_cuda)
            sched_rc_id = id(sched_cuda)
            sched_rc_numel = int(sched_cuda.numel())
            sched_rc_ptr = int(sched_cuda.data_ptr())
            rc_to_calls = []

            def spy_rc_to(self_t, *a, **k):
                if id(self_t) == sched_rc_id or (int(self_t.numel()) == sched_rc_numel and int(self_t.data_ptr()) == sched_rc_ptr):
                    rc_to_calls.append((a, k))
                return orig_to(self_t, *a, **k)

            opts_rc = {"sample_sigmas": sched_cuda, "cond_or_uncond": [0, 1], "uuids": ["p", "n"]}
            with (
                torch.inference_mode(),
                mock.patch.object(torch.Tensor, "to", spy_rc_to),
                mock.patch.object(torch.Tensor, "item", spy_nc_item),
            ):
                for step in range(n_steps):
                    sv = 1.0 - step / n_steps
                    sig_step_cuda = torch.full((batch_rc,), sv, device="cuda", dtype=torch.float32)
                    m_rc._apply_model(
                        x_rc, sig_step_cuda, c_crossattn=ctx_rc, transformer_options=opts_rc, **kw_rc,
                    )
            self.assertEqual(len(rc_to_calls), 1)
            self.assertEqual(nc_item_calls, [])
            m_rc._close_session_on_latent_out(m_rc._TAG, "qf_xfm_step")
            opts_rc.clear()
            del sched_cuda, opts_rc
            gc.collect()
            self.assertIsNone(wr_rc())
            with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "DECREASING"):
                m_rc._stage_schedule({"sample_sigmas": sig_cuda_asc}, m_rc._TAG)

        # 3. Exception-path weakref cleanup on QFMossImageModel._apply_model, QFH3ImageModel._apply_model,
        #    QFImageSessionModel, and QFAVSessionModel (ascending sigmas, begin fail, step error/cancel/BaseException)
        for kind in ("QFMossImageModel", "QFH3ImageModel", "QFImageSessionModel", "QFAVSessionModel"):
            # 3a. Ascending sigma raises DECREASING RuntimeError -> _sched_src_ref cleared
            m_a, _la, _ea, xa, ctxa, kwa, ba = _make_any_patcher(kind)
            sched_asc = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float32)
            wr_asc = weakref.ref(sched_asc)
            with self.subTest(exc_cleanup=kind, cause="ascending"):
                with self.assertRaisesRegex(RuntimeError, "DECREASING"):
                    m_a._apply_model(
                        xa, torch.full((ba,), 0.5, dtype=torch.float32),
                        c_crossattn=ctxa, transformer_options={"sample_sigmas": sched_asc}, **kwa,
                    )
                self.assertIsNone(m_a._sched_src_ref)
                del sched_asc
                gc.collect()
                self.assertIsNone(wr_asc())

            # 3b. Failure AFTER _stage_schedule populates _sched_src_ref (_begin backend error) -> cleared
            m_b, _lb, _eb, xb, ctxb, kwb, bb = _make_any_patcher(kind, fail_on_begin=True)
            sched_beg = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
            wr_beg = weakref.ref(sched_beg)
            with self.subTest(exc_cleanup=kind, cause="begin_fail"):
                with self.assertRaises(RuntimeError):
                    m_b._apply_model(
                        xb, torch.full((bb,), 1.0, dtype=torch.float32),
                        c_crossattn=ctxb, transformer_options={"sample_sigmas": sched_beg}, **kwb,
                    )
                self.assertIsNone(m_b._sched_src_ref)
                del sched_beg
                gc.collect()
                self.assertIsNone(wr_beg())

            # 3c. Step Python exception, QF_ERR_CANCELLED, non-OK QF_ERR_BACKEND, and KeyboardInterrupt BaseException
            exc_cases = [
                ("step_py_exc", {"step_exc": OSError("engine python boom")}, OSError),
                ("step_backend_err", {"step_status": qfe.QF_ERR_BACKEND}, RuntimeError),
                ("step_keyboard_interrupt", {"step_exc": KeyboardInterrupt("abort")}, KeyboardInterrupt),
            ]
            cancel_code = getattr(qfe, "QF_ERR_CANCELLED", None)
            if cancel_code is not None:
                exc_cases.append(("step_cancelled", {"step_status": cancel_code}, mm.InterruptProcessingException))
            for cause, lib_kw, want_exc in exc_cases:
                with self.subTest(exc_cleanup=kind, cause=cause):
                    m_s, _ls, _es, xs, ctxs, kws, bs = _make_any_patcher(kind, **lib_kw)
                    sched_s = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
                    wr_s = weakref.ref(sched_s)
                    with self.assertRaises(want_exc):
                        m_s._apply_model(
                            xs, torch.full((bs,), 1.0, dtype=torch.float32),
                            c_crossattn=ctxs, transformer_options={"sample_sigmas": sched_s}, **kws,
                        )
                    self.assertIsNone(m_s._sched_src_ref)
                    del sched_s
                    gc.collect()
                    self.assertIsNone(wr_s())

        # 4. _sigma_step_index(sig_cur=None) fallback + _extract_sigma_values edge branches + batch broadcast
        m_br, lib_br, _ebr, x_br, ctx_br, _kw_br, _ = _make_any_patcher("QFImageSessionModel")
        sched_br = torch.tensor([1.0, 0.65, 0.3, 0.0], dtype=torch.float32)
        opts_br = {"sample_sigmas": sched_br}
        self.assertEqual(m_br._sigma_step_index(torch.tensor(0.66), None, opts_br), 1)
        self.assertEqual(m_br._sigma_step_index(0.31, None, opts_br), 2)
        self.assertEqual(m_br._sigma_step_index([0.64, 0.64], None, opts_br), 1)
        self.assertEqual(m_br._sigma_step_index((0.29, 0.29), None, opts_br), 2)

        self.assertEqual(qfm.QFSessionModelMixin._extract_sigma_values([0.75, 0.25], None), (0.75, 0.25))
        self.assertEqual(qfm.QFSessionModelMixin._extract_sigma_values((0.75, 0.25), None), (0.75, 0.25))
        self.assertEqual(qfm.QFSessionModelMixin._extract_sigma_values(0.5, None), (0.5,))
        self.assertEqual(qfm.QFSessionModelMixin._extract_sigma_values(0.5, torch.empty((0,))), (0.5,))
        self.assertEqual(qfm.QFSessionModelMixin._extract_sigma_values(0.5, []), (0.5,))
        self.assertEqual(qfm.QFSessionModelMixin._extract_sigma_values(0.5, ()), (0.5,))

        for bcast_kind in ("QFImageSessionModel", "QFAVSessionModel"):
            with self.subTest(broadcast_kind=bcast_kind):
                m_bc, lib_bc, _ebc, x_bc, ctx_bc, kw_bc, _ = _make_any_patcher(bcast_kind)
                # len(sig_vals)=1 < batch=2 -> broadcasts sig_vals[0] to both CFG groups
                m_bc._apply_model(
                    x_bc, torch.tensor([0.65], dtype=torch.float32),
                    c_crossattn=ctx_bc, transformer_options=opts_br, **kw_bc,
                )
                self.assertEqual(len(lib_bc.steps), 2)
                self.assertEqual(lib_bc.steps[0][0], 1)
                self.assertAlmostEqual(lib_bc.steps[0][1], 0.65, places=5)
                self.assertAlmostEqual(lib_bc.steps[1][1], 0.65, places=5)

        # 5. M17b AST Mutation arm: disable is_inference() guard in _cached_cpu_schedule -> inference_mode fails RED
        mp_tree = ast.parse(read_logical_source(_MP_PLUGIN_ROOT, "qf_modelpatcher.py"))
        mixin_ast = next(n for n in mp_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
        ccs_ast = next(n for n in mixin_ast.body if isinstance(n, ast.FunctionDef) and n.name == "_cached_cpu_schedule")
        mut_m17b = copy.deepcopy(ccs_ast)
        replaced_inf = 0
        for node in ast.walk(mut_m17b):
            if isinstance(node, ast.Attribute) and node.attr == "is_inference":
                node.attr = "_disabled_is_inference"
                replaced_inf += 1
            elif isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Name) and node.type.id == "RuntimeError":
                node.body = [ast.Raise(exc=None, cause=None)]
        self.assertEqual(replaced_inf, 1)
        ns_m17b = dict(qfm.__dict__)
        ast.fix_missing_locations(mut_m17b)
        exec(compile(ast.Module(body=[mut_m17b], type_ignores=[]), "mut_m17b_inference", "exec"), ns_m17b)

        class _MutInfImg(_ImgSubInf):
            _cached_cpu_schedule = ns_m17b["_cached_cpu_schedule"]

        with self.assertRaisesRegex(RuntimeError, "version"):
            _verify_inference_mode_regression(_MutInfImg)

    def test_w1_partially_load_cold_cache_and_t6_preserved(self):
        """P06: partially_load empties excess torch cache before cold CUDA create, preserves extra_memory < 0 & CPU; mutation kills."""
        import inspect
        import textwrap

        cuda0 = torch.device("cuda", 0)
        cpu = torch.device("cpu")

        def _verify_p06(patcher_cls):
            order = []
            lib = pc_engine_library()
            handle = qfe.QFEngineHandle(lib, ctypes.c_void_p(XFM_PTR), capacity_bytes=4096)

            def _factory():
                order.append("create")
                return handle, ("k_p06",)

            lazy = qfm.QFLazyEngine(_factory)
            m = _ColdTorchModel(lazy)
            m.device = cuda0
            p = patcher_cls(m, cuda0, cpu)

            # (1) Cold CUDA create with excess >= 256 MiB -> soft_empty BEFORE create
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "memory_reserved", return_value=512 * MIB), \
                 mock.patch.object(torch.cuda, "memory_allocated", return_value=256 * MIB), \
                 mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: order.append("soft_empty")):
                p.partially_load(cuda0, 0)
            self.assertEqual(order, ["soft_empty", "create"])

            # (2) Already materialized CUDA handle -> NO redundant soft_empty
            order.clear()
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "memory_reserved", return_value=512 * MIB), \
                 mock.patch.object(torch.cuda, "memory_allocated", return_value=0), \
                 mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: order.append("soft_empty")):
                p.partially_load(cuda0, 0)
            self.assertEqual(order, [])

            # (3) Cold CUDA create with excess == 0 -> NO soft_empty
            order.clear()
            lazy0 = qfm.QFLazyEngine(_factory)
            m0 = _ColdTorchModel(lazy0)
            m0.device = cuda0
            p0 = patcher_cls(m0, cuda0, cpu)
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "memory_reserved", return_value=256 * MIB), \
                 mock.patch.object(torch.cuda, "memory_allocated", return_value=256 * MIB), \
                 mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: order.append("soft_empty")):
                p0.partially_load(cuda0, 0)
            self.assertEqual(order, ["create"])

            # (4) CPU device with mocked CUDA excess -> NO soft_empty
            order.clear()
            lazy_cpu = qfm.QFLazyEngine(_factory)
            m_cpu = _ColdTorchModel(lazy_cpu)
            m_cpu.device = cpu
            p_cpu = patcher_cls(m_cpu, cpu, cpu)
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "memory_reserved", return_value=512 * MIB), \
                 mock.patch.object(torch.cuda, "memory_allocated", return_value=0), \
                 mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: order.append("soft_empty")):
                p_cpu.partially_load(cpu, 0)
            self.assertEqual(order, ["create"])

            # (5) extra_memory < 0 unloads exact -extra_memory without subtracting reclaimed cache (preserves test_t6)
            unloaded_req = []
            lib_neg = pc_engine_library()
            lib_neg.held = 500 * MIB
            h_neg = qfe.QFEngineHandle(lib_neg, ctypes.c_void_p(XFM_PTR), capacity_bytes=500 * MIB)
            h_neg.unload_vram = lambda n: (unloaded_req.append(int(n)), int(n))[1]
            m_neg = _ColdTorchModel(h_neg)
            m_neg.device = cuda0
            p_neg = patcher_cls(m_neg, cuda0, cpu)
            emptied_neg = []
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "memory_reserved", return_value=512 * MIB), \
                 mock.patch.object(torch.cuda, "memory_allocated", return_value=0), \
                 mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: emptied_neg.append(1)), \
                 mock.patch.object(qfm.comfy.model_patcher.ModelPatcher, "partially_unload", return_value=0):
                got_neg = p_neg.partially_load(cuda0, -200 * MIB)
            self.assertEqual(got_neg, 0)
            self.assertEqual(unloaded_req, [200 * MIB])
            self.assertEqual(emptied_neg, [])

        _verify_p06(qfm.QFModelPatcher)

        # Mutation P06: remove _maybe_soft_empty_torch_cache(device_to) -> cold order assertion MUST fail RED
        pl_src = textwrap.dedent(inspect.getsource(qfm.QFModelPatcher.partially_load))
        self.assertIn("_maybe_soft_empty_torch_cache(device_to)", pl_src)
        target_call = (
            "_cp._maybe_soft_empty_torch_cache(device_to)"
            if "_cp._maybe_soft_empty_torch_cache(device_to)" in pl_src
            else "_maybe_soft_empty_torch_cache(device_to)"
        )
        mut_pl = pl_src.replace(target_call, "pass", 1).replace(
            "super().partially_load(", "super(_OrigMP, self).partially_load(", 1
        )
        g_pl = dict(qfm.__dict__, _OrigMP=qfm.QFModelPatcher)
        ns_pl = {}
        exec(compile(mut_pl, "<mut_p06_partially_load>", "exec"), g_pl, ns_pl)

        class _MutP06Patcher(qfm.QFModelPatcher):
            partially_load = ns_pl["partially_load"]

        with self.assertRaises(AssertionError):
            _verify_p06(_MutP06Patcher)

    def test_w4_post_free_full_chain_multiconsumer_oom_and_thread_isolation(self):
        """P09+P10: Full POST /free chain, single/multi-consumer DiT+VAE, unload_model_and_clones, OOM TLS, threads, 5 mutations."""
        import gc
        import inspect
        import textwrap
        import threading
        import weakref

        plugin = _load_plugin_module()
        p_qfe = plugin.qfe
        p_qfmp = plugin.qfmp
        p_vae = plugin._h3_vae_mod()
        p_vae_cache = getattr(p_vae, "_h3a", p_vae)
        p_up = getattr(plugin, "qfh3up", None)
        self.assertIsNotNone(p_vae)
        self.assertIsNotNone(p_up)

        cuda0 = torch.device("cuda", 0)
        cpu = torch.device("cpu")

        saved_cache = dict(plugin._PIPELINE_CACHE)
        saved_models = {k: list(v) for k, v in plugin._PIPELINE_MODELS.items()}
        saved_sigs = {k: set(v) for k, v in plugin._PIPELINE_SIGS.items()}
        saved_vae_cache = dict(p_vae_cache._VAE_CACHE)
        saved_vae_cons = {k: list(v) for k, v in p_vae_cache._VAE_CONSUMERS.items()}
        saved_free = mm.free_memory
        saved_unload_all = mm.unload_all_models
        saved_soft_empty = mm.soft_empty_cache
        saved_loaded = list(mm.current_loaded_models)
        saved_pending_tls = getattr(plugin._UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False)

        def _reset_caches():
            plugin._PIPELINE_CACHE.clear()
            plugin._PIPELINE_MODELS.clear()
            plugin._PIPELINE_SIGS.clear()
            p_vae_cache._VAE_CACHE.clear()
            p_vae_cache._VAE_CONSUMERS.clear()
            plugin._UNLOAD_ALL_TLS.post_unload_all_sweep_pending = False

        def _make_dit_lib():
            lib = types.SimpleNamespace(
                held=8 * GIB, unloads=[], destroys=[], creates=0, session_open=False,
                fail_session_end=False,
            )

            def _resident(_xfm, out_ptr):
                out_ptr._obj.value = lib.held
                return p_qfe.QF_OK

            def _unload(xfm, target, out_freed):
                lib.unloads.append((int(xfm.value), int(target)))
                freed = lib.held if target >= lib.held else target
                lib.held -= freed
                out_freed._obj.value = freed
                return p_qfe.QF_OK

            def _destroy(xfm):
                lib.destroys.append(int(xfm.value))
                lib.held = 0

            def _sess_end(_sess):
                if lib.fail_session_end:
                    return p_qfe.QF_ERR_BUSY
                lib.session_open = False
                return p_qfe.QF_OK

            lib.qf_xfm_resident_vram_bytes = _resident
            lib.qf_xfm_unload_vram = _unload
            lib.qf_xfm_destroy = _destroy
            lib.qf_xfm_session_end = _sess_end
            lib.qf_xfm_set_loras = lambda _xfm, _spec: p_qfe.QF_OK
            lib.qf_last_error = lambda: b"busy"
            return lib

        def _make_real_family_patcher(dit_lib, weights_path="/w4_dit.safetensors", lora_entries=()):
            """Build a real QFModelPatcher through family_build() using plugin's deps['retire_engine']."""
            import comfy.supported_models as supported
            krea2_mod = importlib.import_module(f"{plugin.__name__}.qf_krea2_modelpatcher")

            def _fake_get_engine(wp, create_cfg=None, device_id=0, api_key=None):
                ckey = ("so_w4", wp, int(device_id), json.dumps(create_cfg or {}, sort_keys=True))
                with plugin._ENGINE_IDENTITY_LOCK:
                    existing = plugin._PIPELINE_CACHE.get(ckey)
                    if existing is not None and existing.xfm is not None:
                        plugin._pin_pipeline_consumer_locked(ckey)
                        return existing, ckey
                dit_lib.creates += 1
                h = p_qfe.QFEngineHandle(
                    dit_lib, ctypes.c_void_p(0x5000 + dit_lib.creates), capacity_bytes=8 * GIB
                )
                dit_lib.held = 8 * GIB
                with plugin._ENGINE_IDENTITY_LOCK:
                    plugin._PIPELINE_CACHE[ckey] = h
                    plugin._pin_pipeline_consumer_locked(ckey)
                return h, ckey

            deps = {
                "get_engine": _fake_get_engine,
                "bind_pipeline_model": plugin._bind_pipeline_model,
                "read_auth": lambda _k=None: ("", "https://auth.example"),
                "peek_engine": plugin._peek_engine,
                "estimate_engine": lambda *a, **kw: p_qfe.ColdNeed(8 * GIB, None, 2 * GIB, 512 * MIB, 0),
                "recipe_key": plugin._canonical_recipe_key,
                "retire_engine": lambda ckey, real, req: plugin._retire_handle(
                    ckey, real, req, keep_binding=True, reason="unload_all_models"
                ),
            }
            with mock.patch.object(p_qfmp, "current_torch_device", return_value=(cuda0, 0)), \
                 mock.patch.object(p_qfmp.comfy.model_management, "unet_offload_device", return_value=cpu):
                build = p_qfmp.family_build(
                    deps, weights_path, {"model_arch": "krea2"},
                    supported.Krea2, {"image_model": "krea2", "disable_unet_model_creation": True},
                    krea2_mod.QFKrea2Model, "[test] w4", False,
                )
                return build(list(lora_entries))

        def _make_fake_vae_lazy(ckey, vae_events):
            class _FakeVaeReal:
                def __init__(self):
                    self.vae = ctypes.c_void_p(0x9001)
                    self.lib = object()
                    self.capacity_bytes = 2 * GIB
                    self.cold_estimate = None

                def resident_vram_bytes(self):
                    return 2 * GIB if self.vae is not None else 0

                def unload_vram(self, _req):
                    vae_events.append("vae_unload")
                    return 2 * GIB

                def destroy(self):
                    if self.vae is not None:
                        self.vae = None
                        vae_events.append("vae_destroy")

            with p_vae_cache._VAE_CACHE_LOCK:
                real = p_vae_cache._VAE_CACHE.get(ckey)
                if real is None or real.vae is None:
                    real = _FakeVaeReal()
                    p_vae_cache._VAE_CACHE[ckey] = real
            lz = p_vae.QFLazyVaeEngine(
                lib=real.lib, weights_path="/w4_vae.safetensors", device_id=0,
                create_cfg={}, recipe_key=("vae_w4", ckey),
            )
            lz._real = real
            lz._ckey = ckey
            lz.capacity_bytes = real.capacity_bytes
            with p_vae_cache._VAE_CACHE_LOCK:
                p_vae._register_vae_consumer_locked(ckey, lz)
            return lz, real

        try:
            # Verify real _register_families wires deps["retire_engine"] into production family builders
            reg_src = inspect.getsource(plugin._register_families)
            self.assertIn('"retire_engine"', reg_src)
            self.assertIn("_retire_handle", reg_src)

            # ── Arm 1 & 2: Single-consumer DiT via real family_build + POST /free chain + single upscaler clear ──
            _reset_caches()
            dit_lib = _make_dit_lib()
            p_single = _make_real_family_patcher(dit_lib)
            p_clone_ref = _make_real_family_patcher(dit_lib)
            p_single.model._qf.ensure()
            self.assertEqual(len(plugin._PIPELINE_CACHE), 1)

            chain_events = []
            upscaler_clears = []

            def _sim_orig_soft_empty(*a, **kw):
                chain_events.append(("orig_soft_empty", getattr(plugin._UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False)))

            def _sim_orig_free(mem_req, dev, keep_loaded=(), *a, **kw):
                chain_events.append(("orig_free", p_qfe.in_unload_all_models()))
                for lm in list(mm.current_loaded_models):
                    if lm not in keep_loaded:
                        lm.detach(unpatch_all=True)
                mm.soft_empty_cache()
                return []

            def _sim_orig_unload_all(*a, **kw):
                chain_events.append(("orig_unload_all", p_qfe.in_unload_all_models()))
                mm.free_memory(1e30, cuda0)

            mm.soft_empty_cache = _sim_orig_soft_empty
            mm.free_memory = _sim_orig_free
            mm.unload_all_models = _sim_orig_unload_all
            plugin._install_vram_lifecycle_hooks()

            mm.current_loaded_models[:] = [p_single]
            with mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append(1)):
                mm.unload_all_models()
                # Strictly AFTER orig_unload_all_models returns, TLS pending flag is True
                self.assertTrue(getattr(plugin._UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False))
                self.assertFalse(p_qfe.in_unload_all_models())
                # Inner soft_empty_cache saw pending=False (never prematurely consumed!)
                self.assertIn(("orig_soft_empty", False), chain_events)
                # Outer soft_empty_cache (main.py:465) consumes the flag once and does NOT re-clear upscaler
                mm.soft_empty_cache()

            self.assertEqual(len(upscaler_clears), 1)
            self.assertEqual(dit_lib.unloads, [])          # 0 D2H copies!
            self.assertEqual(dit_lib.destroys, [0x5001])   # Retired directly via _retire_handle!
            self.assertIsNone(p_single.model._qf._real)
            self.assertFalse(p_single.model._qf._destroyed)
            self.assertEqual(plugin._PIPELINE_CACHE, {})
            self.assertTrue(p_single.is_clone(p_clone_ref))
            # Transparent recreation on next ensure()
            rebuilt_real = p_single.model._qf.ensure()
            self.assertEqual(int(rebuilt_real.xfm.value), 0x5002)
            self.assertTrue(p_single.is_clone(p_clone_ref))

            # Guarded upscaler clear: _IMPORT_OK=False or exception must not break unload_all_models
            upscaler_clears.clear()
            mm.current_loaded_models[:] = []
            with mock.patch.object(plugin, "_IMPORT_OK", False), \
                 mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append(1)):
                mm.unload_all_models()
            self.assertEqual(upscaler_clears, [])
            with mock.patch.object(p_up, "clear_upscaler_cache", side_effect=RuntimeError("upscaler err")):
                mm.unload_all_models()
            plugin._UNLOAD_ALL_TLS.post_unload_all_sweep_pending = False

            # ── Arm 3: Multi-consumer shared ckey (DiT & VAE): no sibling poison, outer soft_empty sweeps after GC ──
            _reset_caches()
            dit_mc = _make_dit_lib()
            p_a = _make_real_family_patcher(dit_mc, weights_path="/mc_dit.safetensors")
            p_b = _make_real_family_patcher(dit_mc, weights_path="/mc_dit.safetensors",
                                            lora_entries=[{"path": "l.safetensors", "scale": 1.0}])
            p_a.model._qf.ensure()
            p_b.model._qf.ensure()
            self.assertIs(p_a.model._qf._real, p_b.model._qf._real)

            vae_events = []
            vae_ckey = ("mc_vae_key",)
            vae_a, vae_real = _make_fake_vae_lazy(vae_ckey, vae_events)
            vae_b, vae_real2 = _make_fake_vae_lazy(vae_ckey, vae_events)
            self.assertIs(vae_real, vae_real2)

            # Detach A & B via unload_all_models while both consumers still live (before e.reset())
            def _make_vae_detach_shim(lz):
                return types.SimpleNamespace(
                    detach=lambda unpatch_all=True: (
                        None if (p_qfe.in_unload_all_models() and lz.retire_for_full_unload())
                        else lz.unload_vram(p_qfe.QF_UINT64_MAX)
                    )
                )

            mm.current_loaded_models[:] = [p_a, p_b, _make_vae_detach_shim(vae_a), _make_vae_detach_shim(vae_b)]
            upscaler_clears.clear()
            with mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append(1)):
                mm.unload_all_models()
            # Neither DiT nor VAE destroyed yet because siblings are alive -> fell back to unload_vram, 0 sibling poison!
            self.assertEqual(dit_mc.destroys, [])
            self.assertGreaterEqual(len(dit_mc.unloads), 1)
            self.assertFalse(p_a.model._qf._destroyed)
            self.assertFalse(p_b.model._qf._destroyed)
            self.assertIsNotNone(p_b.model._qf._real.xfm)
            self.assertNotIn("vae_destroy", vae_events)
            self.assertIn("vae_unload", vae_events)
            self.assertFalse(vae_a._destroyed)
            self.assertFalse(vae_b._destroyed)
            self.assertIsNotNone(vae_real.vae)
            # Both A and B still in _VAE_CONSUMERS (keep_requester_if_foreign preserved A!)
            live_vae_cons = [r() for r in p_vae_cache._VAE_CONSUMERS.get(vae_ckey, ()) if r() is not None]
            self.assertIn(vae_a, live_vae_cons)
            self.assertIn(vae_b, live_vae_cons)
            del live_vae_cons

            # Now simulate main.py:457-465: e.reset() (drop all refs) -> gc.collect() -> outer soft_empty_cache()
            mm.current_loaded_models[:] = []
            del p_a, p_b, vae_a, vae_b
            gc.collect()
            with mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append(1)):
                mm.soft_empty_cache()
            self.assertEqual(dit_mc.destroys, [0x5001])
            self.assertEqual(plugin._PIPELINE_CACHE, {})
            self.assertEqual(vae_events.count("vae_destroy"), 1)
            self.assertEqual(p_vae_cache._VAE_CACHE, {})
            self.assertEqual(len(upscaler_clears), 1)  # Hook C NEVER re-clears upscaler!

            # ── Arm 3b: Real _peek_engine + ensure_if_cached() MUST bind p2 into _PIPELINE_MODELS[ckey] ──
            # p1.ensure() -> p2.model_size() (ensure_if_cached) -> p2.partially_load() must protect p2 from
            # BOTH (A) unload_all_models() -> p1.detach(True) AND (B) del p1; Hook A free_memory()!
            def _verify_ensure_if_cached_binding(peek_fn, ensure_if_cached_fn):
                _reset_caches()
                dit_peek = _make_dit_lib()
                ck_peek = ("so_w4", "/peek_bind.safetensors", 0, json.dumps({"model_arch": "krea2"}, sort_keys=True))
                with mock.patch.object(p_qfe, "loaded_so_path", return_value="so_w4"), \
                     mock.patch.object(plugin, "_peek_engine", peek_fn), \
                     mock.patch.object(p_qfmp.QFLazyEngine, "ensure_if_cached", ensure_if_cached_fn), \
                     mock.patch.object(mm, "get_total_memory", return_value=24 * GIB), \
                     mock.patch.object(mm, "get_free_memory", return_value=1 * GIB), \
                     mock.patch.object(p_up, "clear_upscaler_cache"):
                    p1 = _make_real_family_patcher(dit_peek, weights_path="/peek_bind.safetensors")
                    p2 = _make_real_family_patcher(dit_peek, weights_path="/peek_bind.safetensors",
                                                   lora_entries=[{"path": "b.safetensors", "scale": 1.0}])
                    p1.model._qf.ensure()
                    # p2 adopts cached handle via model_size() -> ensure_if_cached() -> partially_load()
                    _ = p2.model_size()
                    p2.partially_load(cuda0, 0)
                    live_now = plugin._live_pipeline_models(ck_peek)
                    if p2.model not in live_now:
                        raise AssertionError("p2.model was not bound into _PIPELINE_MODELS[ckey] by ensure_if_cached()")
                    del live_now
                    # (A) unload_all_models -> p1.detach(True) MUST NOT destroy shared handle while p2 lives
                    mm.current_loaded_models[:] = [p1]
                    mm.unload_all_models()
                    if dit_peek.destroys or not p2.model._qf.materialized:
                        raise AssertionError(f"scenario A killed live p2: destroys={dit_peek.destroys}, mat={p2.model._qf.materialized}")
                    # (B) del p1; gc.collect(); Hook A free_memory() under pressure MUST NOT sweep live p2
                    mm.current_loaded_models[:] = []
                    del p1
                    gc.collect()
                    mm.free_memory(10 * GIB, cuda0)
                    if dit_peek.destroys or not p2.model._qf.materialized or ck_peek not in plugin._PIPELINE_CACHE:
                        raise AssertionError(f"scenario B Hook A swept live p2: destroys={dit_peek.destroys}, cache={list(plugin._PIPELINE_CACHE)}")
                    # Once p2 is also dropped, Hook A sweeps cleanly
                    del p2
                    gc.collect()
                    mm.free_memory(10 * GIB, cuda0)
                    if dit_peek.destroys != [0x5001] or plugin._PIPELINE_CACHE:
                        raise AssertionError(f"expected final cleanup after p2 GC: destroys={dit_peek.destroys}")

            _verify_ensure_if_cached_binding(plugin._peek_engine, p_qfmp.QFLazyEngine.ensure_if_cached)

            # Mutation arm: removing binding in ensure_if_cached + _peek_engine MUST fail RED
            eic_src = textwrap.dedent(inspect.getsource(p_qfmp.QFLazyEngine.ensure_if_cached))
            self.assertIn("self._bind_cached(ckey)", eic_src)
            mut_eic_src = eic_src.replace("self._bind_cached(ckey)", "pass", 1)
            ns_eic = {}
            exec(compile(mut_eic_src, "<mut_w4_eic>", "exec"), p_qfmp.__dict__, ns_eic)

            pk_src = textwrap.dedent(inspect.getsource(plugin._peek_engine))
            self.assertIn("_pin_pipeline_consumer_locked(ckey)", pk_src)
            mut_pk_src = pk_src.replace("_pin_pipeline_consumer_locked(ckey)", "pass", 1)
            ns_pk = {}
            exec(compile(mut_pk_src, "<mut_w4_peek>", "exec"), plugin.__dict__, ns_pk)

            with self.assertRaises(AssertionError):
                _verify_ensure_if_cached_binding(ns_pk["_peek_engine"], ns_eic["ensure_if_cached"])

            # ── Arm 4: unload_model_and_clones (free_memory(1e30) outside unload_all_models) ──
            _reset_caches()
            dit_umc = _make_dit_lib()
            p_umc = _make_real_family_patcher(dit_umc, weights_path="/umc_dit.safetensors")
            p_umc.model._qf.ensure()
            mm.current_loaded_models[:] = [p_umc]
            upscaler_clears.clear()
            with mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append(1)), \
                 mock.patch.object(mm, "get_free_memory", return_value=24 * GIB):
                mm.free_memory(1e30, cuda0)
            self.assertEqual(upscaler_clears, [])
            self.assertEqual(dit_umc.destroys, [])          # Kept hot, NOT destroyed!
            self.assertEqual(len(dit_umc.unloads), 1)       # Normal unload_vram fallback
            self.assertIn(("so_w4", "/umc_dit.safetensors", 0, json.dumps({"model_arch": "krea2"}, sort_keys=True)),
                          plugin._PIPELINE_CACHE)

            # ── Arm 5: OOM (execution.py:669) + next normal prompt TLS isolation (#748 + upscaler safe!) ──
            _reset_caches()
            sig_oom = ("ltx2", "oom.safetensors", None, False)
            sig_next = ("ltx2", "next.safetensors", None, False)

            def _make_server_queue(xfm_name):
                prompt = {
                    "1": {"class_type": "QuantFuncLTXLoader", "inputs": {"transformer": xfm_name}},
                    "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
                    "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}},
                }
                q = types.SimpleNamespace(mutex=threading.RLock(), currently_running={0: (0, "p", prompt, {}, ["9"])})
                return types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(prompt_queue=q)))

            def _plant_dead_sig(ckey, sig, destroyed_log):
                class _H:
                    lib = object()
                    xfm = object()
                    capacity_bytes = 4 * GIB
                    def destroy(self):
                        self.xfm = None
                        destroyed_log.append(ckey)

                class _C:
                    pass

                c = _C()
                c._qf_loader_sig = sig
                plugin._PIPELINE_CACHE[ckey] = _H()
                plugin._PIPELINE_MODELS[ckey] = [weakref.ref(c)]
                plugin._PIPELINE_SIGS[ckey] = {sig}
                del c
                gc.collect()

            oom_destroyed = []
            _plant_dead_sig("oom_dead", sig_oom, oom_destroyed)
            mm.current_loaded_models[:] = []
            with mock.patch.dict(sys.modules, {"server": _make_server_queue("oom.safetensors")}), \
                 mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append("oom")):
                mm.unload_all_models()
            # OOM unload_all_models uses ignore_pending_sigs=True -> sweeps oom_dead even while in currently_running!
            self.assertEqual(oom_destroyed, ["oom_dead"])
            self.assertTrue(getattr(plugin._UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False))

            # OOM did NOT run outer main.py:465 soft_empty_cache -> Prompt 2 starts with #748 protected sig_next!
            next_destroyed = []
            _plant_dead_sig("next_protected", sig_next, next_destroyed)
            upscaler_clears.clear()
            with mock.patch.dict(sys.modules, {"server": _make_server_queue("next.safetensors")}), \
                 mock.patch.object(mm, "get_free_memory", return_value=1 * GIB), \
                 mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append("leak")):
                mm.free_memory(10 * GIB, cuda0)
                # Hook A cleared TLS pending flag!
                self.assertFalse(getattr(plugin._UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False))
            self.assertEqual(next_destroyed, [])
            self.assertIn("next_protected", plugin._PIPELINE_CACHE)
            self.assertEqual(upscaler_clears, [])

            # Even if Hook C runs directly while pending flag is True, Hook C uses default ignore_pending_sigs=False!
            plugin._UNLOAD_ALL_TLS.post_unload_all_sweep_pending = True
            with mock.patch.dict(sys.modules, {"server": _make_server_queue("next.safetensors")}), \
                 mock.patch.object(p_up, "clear_upscaler_cache", side_effect=lambda: upscaler_clears.append("hookc")):
                mm.soft_empty_cache()
            self.assertIn("next_protected", plugin._PIPELINE_CACHE)
            self.assertEqual(upscaler_clears, [])

            # ── Arm 6: Cross-thread isolation + reference_audio_pending / closed=False guards ──
            _reset_caches()
            dit_t2 = _make_dit_lib()
            p_t2 = _make_real_family_patcher(dit_t2, weights_path="/t2_dit.safetensors")
            p_t2.model._qf.ensure()
            entered = threading.Event()
            release = threading.Event()
            t2_obs = {}

            def _blocking_unload_all(*a, **kw):
                entered.set()
                release.wait(timeout=5.0)

            mm.unload_all_models = _blocking_unload_all
            plugin._install_vram_lifecycle_hooks()

            def _worker_t1():
                with mock.patch.object(p_up, "clear_upscaler_cache"):
                    mm.unload_all_models()

            t1 = threading.Thread(target=_worker_t1)
            t1.start()
            self.assertTrue(entered.wait(timeout=5.0))
            try:
                t2_obs["in_unload"] = p_qfe.in_unload_all_models()
                p_t2.detach(unpatch_all=True)
                t2_obs["destroys_during_t2"] = list(dit_t2.destroys)
                t2_obs["unloads_during_t2"] = len(dit_t2.unloads)
            finally:
                release.set()
                t1.join(timeout=5.0)
            t2_obs["pending_after_t1"] = getattr(plugin._UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False)
            self.assertFalse(t2_obs["in_unload"])
            self.assertFalse(t2_obs["pending_after_t1"])
            self.assertEqual(t2_obs["destroys_during_t2"], [])  # Thread 2 did NOT retire!
            self.assertEqual(t2_obs["unloads_during_t2"], 1)    # Thread 2 used normal unload_vram!
            # After Thread 1 finishes POST /free sweep, idle detached lazy wrapper retires cleanly (0 extra D2H).
            self.assertEqual(len(dit_t2.destroys), 1)
            self.assertEqual(len(dit_t2.unloads), 1)

            # reference_audio_pending() == True & closed == False MUST refuse retire_for_full_unload under unload_all_models
            for guard_kind in ("ref_audio_pending", "session_busy"):
                with self.subTest(detach_guard=guard_kind):
                    _reset_caches()
                    dit_g = _make_dit_lib()
                    p_g = _make_real_family_patcher(dit_g, weights_path=f"/guard_{guard_kind}.safetensors")
                    p_g.model._qf.ensure()
                    if guard_kind == "ref_audio_pending":
                        p_g.model._qf._real._reference_audio_pending = True
                        p_g.model._qf._real.unload_sync = lambda: (_ for _ in ()).throw(RuntimeError("sync busy"))
                    else:
                        dit_g.fail_session_end = True
                        p_g.model._qf._real.current_session = ctypes.c_void_p(0xBEEF)
                    tok = p_qfe._enter_unload_all_models()
                    try:
                        p_g.detach(unpatch_all=True)
                    finally:
                        p_qfe._exit_unload_all_models(tok)
                    self.assertEqual(dit_g.destroys, [])
                    self.assertEqual(len(dit_g.unloads), 1)
                    self.assertIsNotNone(p_g.model._qf._real)
                    self.assertEqual(len(plugin._PIPELINE_CACHE), 1)
                    if guard_kind == "ref_audio_pending":
                        p_g.model._qf._real._reference_audio_pending = False

            # Positive: ref_audio_pending cleared by successful unload_sync() allows safe full-unload retire
            _reset_caches()
            dit_sync = _make_dit_lib()
            p_sync = _make_real_family_patcher(dit_sync, weights_path="/guard_ref_audio_sync_ok.safetensors")
            p_sync.model._qf.ensure()
            p_sync.model._qf._real._reference_audio_pending = True
            tok_sync = p_qfe._enter_unload_all_models()
            try:
                p_sync.detach(unpatch_all=True)
            finally:
                p_qfe._exit_unload_all_models(tok_sync)
            self.assertEqual(len(dit_sync.destroys), 1)
            self.assertIsNone(p_sync.model._qf._real)
            self.assertEqual(plugin._PIPELINE_CACHE, {})

            # ── P10: All 5 live mutation arms MUST fail RED ──
            hooks_src = textwrap.dedent(inspect.getsource(plugin._install_vram_lifecycle_hooks))

            # P10-M1: setting TLS pending flag BEFORE orig_unload_all_models causes inner soft_empty to consume it early
            mut_m1 = hooks_src.replace(
                '_cleanup_models_safe("pre-unload")',
                '_UNLOAD_ALL_TLS.post_unload_all_sweep_pending = True\n                _cleanup_models_safe("pre-unload")',
                1,
            ).replace(
                "                _UNLOAD_ALL_TLS.post_unload_all_sweep_pending = True\n\n        unload_all_models._qf_vram_lifecycle_hook",
                "                pass\n\n        unload_all_models._qf_vram_lifecycle_hook",
                1,
            )
            self.assertNotEqual(mut_m1, hooks_src)
            ns_m1 = {}
            exec(compile(mut_m1, "<mut_p10_m1>", "exec"), plugin.__dict__, ns_m1)
            _reset_caches()
            dit_m1 = _make_dit_lib()
            pa1 = _make_real_family_patcher(dit_m1, weights_path="/m1.safetensors")
            pb1 = _make_real_family_patcher(dit_m1, weights_path="/m1.safetensors",
                                            lora_entries=[{"path": "a.safetensors", "scale": 1.0}])
            pa1.model._qf.ensure()
            pb1.model._qf.ensure()
            mm.soft_empty_cache = _sim_orig_soft_empty
            mm.free_memory = _sim_orig_free
            mm.unload_all_models = _sim_orig_unload_all
            ns_m1["_install_vram_lifecycle_hooks"]()
            mm.current_loaded_models[:] = [pa1, pb1]
            with mock.patch.object(p_up, "clear_upscaler_cache"):
                mm.unload_all_models()
            mm.current_loaded_models[:] = []
            del pa1, pb1
            gc.collect()
            mm.soft_empty_cache()
            with self.assertRaises(AssertionError):
                self.assertEqual(plugin._PIPELINE_CACHE, {})

            # P10-M2: deleting Hook A TLS clear leaves pending flag dangling into next prompt
            target_m2 = "_UNLOAD_ALL_TLS.post_unload_all_sweep_pending = False"
            self.assertIn(target_m2, hooks_src)
            mut_m2 = hooks_src.replace(target_m2, "pass", 1)
            ns_m2 = {}
            exec(compile(mut_m2, "<mut_p10_m2>", "exec"), plugin.__dict__, ns_m2)
            _reset_caches()
            mm.soft_empty_cache = _sim_orig_soft_empty
            mm.free_memory = _sim_orig_free
            mm.unload_all_models = _sim_orig_unload_all
            ns_m2["_install_vram_lifecycle_hooks"]()
            plugin._UNLOAD_ALL_TLS.post_unload_all_sweep_pending = True
            mm.current_loaded_models[:] = []
            with mock.patch.object(mm, "get_free_memory", return_value=24 * GIB):
                # Call free_memory without triggering soft_empty_cache inside it to test Hook A's explicit clear
                def _no_soft_free(mem_req, dev, *a, **kw):
                    return []
                mm.free_memory = _no_soft_free
                ns_m2["_install_vram_lifecycle_hooks"]()
                mm.free_memory(10 * GIB, cuda0)
            with self.assertRaises(AssertionError):
                self.assertFalse(getattr(plugin._UNLOAD_ALL_TLS, "post_unload_all_sweep_pending", False))

            # P10-M3: changing Hook C _sweep_dead_pipelines(None) -> ignore_pending_sigs=True kills #748 protection
            target_m3 = "_sweep_dead_pipelines(None)"
            self.assertIn(target_m3, hooks_src)
            mut_m3 = hooks_src.replace(target_m3, "_sweep_dead_pipelines(None, ignore_pending_sigs=True)", 1)
            ns_m3 = {}
            exec(compile(mut_m3, "<mut_p10_m3>", "exec"), plugin.__dict__, ns_m3)
            _reset_caches()
            _plant_dead_sig("m3_prot", sig_next, [])
            mm.soft_empty_cache = _sim_orig_soft_empty
            ns_m3["_install_vram_lifecycle_hooks"]()
            plugin._UNLOAD_ALL_TLS.post_unload_all_sweep_pending = True
            with mock.patch.dict(sys.modules, {"server": _make_server_queue("next.safetensors")}):
                mm.soft_empty_cache()
            with self.assertRaises(AssertionError):
                self.assertIn("m3_prot", plugin._PIPELINE_CACHE)

            # P10-M4: dropping keep_requester_if_foreign in _retire_vae_handle poisons sibling consumer
            rv_src = textwrap.dedent(inspect.getsource(p_vae._retire_vae_handle))
            self.assertIn("if refs and keep_requester_if_foreign:", rv_src)
            mut_m4 = rv_src.replace("if refs and keep_requester_if_foreign:", "if False:", 1)
            ns_m4 = {}
            exec(compile(mut_m4, "<mut_p10_m4>", "exec"), p_vae.__dict__, ns_m4)
            _reset_caches()
            m4_ev = []
            va4, vr4 = _make_fake_vae_lazy(("m4_vae",), m4_ev)
            vb4, _ = _make_fake_vae_lazy(("m4_vae",), m4_ev)
            with mock.patch.object(p_vae, "_retire_vae_handle", ns_m4["_retire_vae_handle"]):
                self.assertFalse(va4.retire_for_full_unload())
                # Because va4 was wrongly unsubscribed, vb4 now thinks it is the last consumer and destroys vr4!
                vb4.retire_for_full_unload()
            with self.assertRaises(AssertionError):
                self.assertIsNotNone(vr4.vae)

            # P10-M5: dropping not ref_pending guard in QFModelPatcher.detach retires while ref audio is pending
            det_src = textwrap.dedent(inspect.getsource(p_qfmp.QFModelPatcher.detach))
            self.assertIn("if not ref_pending and callable(retire_fn):", det_src)
            mut_m5 = det_src.replace(
                "if not ref_pending and callable(retire_fn):",
                "if callable(retire_fn):",
                1,
            ).replace("super().detach(", "super(_OrigDetMP, self).detach(", 1)
            g_m5 = dict(p_qfmp.__dict__, _OrigDetMP=p_qfmp.QFModelPatcher)
            ns_m5 = {}
            exec(compile(mut_m5, "<mut_p10_m5>", "exec"), g_m5, ns_m5)
            _reset_caches()
            dit_m5 = _make_dit_lib()
            p_m5 = _make_real_family_patcher(dit_m5, weights_path="/m5_ref.safetensors")
            p_m5.model._qf.ensure()
            real_m5 = p_m5.model._qf._real
            real_m5._reference_audio_pending = True
            real_m5.unload_sync = lambda: (_ for _ in ()).throw(RuntimeError("sync busy"))
            tok5 = p_qfe._enter_unload_all_models()
            try:
                ns_m5["detach"](p_m5, unpatch_all=True)
            finally:
                p_qfe._exit_unload_all_models(tok5)
            try:
                # Without the ref_pending guard, detach wrongly retired & popped cache instead of falling back to unload_vram
                with self.assertRaises(AssertionError):
                    self.assertIsNotNone(p_m5.model._qf._real)
                with self.assertRaises(AssertionError):
                    self.assertEqual(len(dit_m5.unloads), 1)
            finally:
                real_m5._reference_audio_pending = False
        finally:
            mm.free_memory = saved_free
            mm.unload_all_models = saved_unload_all
            mm.soft_empty_cache = saved_soft_empty
            mm.current_loaded_models[:] = saved_loaded
            plugin._UNLOAD_ALL_TLS.post_unload_all_sweep_pending = saved_pending_tls
            plugin._PIPELINE_CACHE.clear()
            plugin._PIPELINE_CACHE.update(saved_cache)
            plugin._PIPELINE_MODELS.clear()
            plugin._PIPELINE_MODELS.update(saved_models)
            plugin._PIPELINE_SIGS.clear()
            plugin._PIPELINE_SIGS.update(saved_sigs)
            p_vae_cache._VAE_CACHE.clear()
            p_vae_cache._VAE_CACHE.update(saved_vae_cache)
            p_vae_cache._VAE_CONSUMERS.clear()
            p_vae_cache._VAE_CONSUMERS.update(saved_vae_cons)

    def test_c01_all_10_image_patchers_emit_step_and_block_cache_thresh_and_m9a(self):
        import importlib
        import inspect
        import textwrap

        specs = (
            ("qf_krea2_modelpatcher", "QFKrea2Model", 0.80),
            ("qf_qwenimage21_modelpatcher", "QFQwenImage21Model", 0.85),
            ("qf_h3_image_modelpatcher", "QFH3ImageModel", 0.85),
            ("qf_moss_modelpatcher", "QFMossImageModel", 0.85),
            ("qf_qwen_image_modelpatcher", "QFQwenImageModel", 0.85),
            ("qf_flux2_modelpatcher", "QFFlux2Model", 0.85),
            ("qf_flux3_modelpatcher", "QFFlux3Model", 0.85),
            ("qf_zimage_modelpatcher", "QFZImageModel", 0.85),
            ("qf_fibo2_modelpatcher", "QFFibo2Model", 0.85),
            ("qf_ideogram46_modelpatcher", "QFIdeogram46Model", 0.85),
        )

        def _make_stub_img(mod, cls_name):
            cls = getattr(mod, cls_name)
            m = cls.__new__(cls)
            m._qf = types.SimpleNamespace(current_session=None, lib=None)
            m.latent_format = types.SimpleNamespace(spacial_downscale_ratio=8)
            m._max_ctx_seq = 8
            m._num_steps = 4
            m._step_i = 0
            m._sess_denoise = 0
            m._ctx_key_assigner = types.SimpleNamespace(_uuid_to_key={})
            m._run_has_refs = False
            m._run_batch = 1
            m._run_single_cond_group = True
            m._run_ref_latents_method = None
            m._run_additional_t_cond = None
            m._run_guidance = None
            m._run_rope_options = None
            m._ctx_biases_by_key = {}
            m._ctx_bias_digests = {}
            m._bound_bias_digests = {}
            m._bound_additional_t_cond = None
            m._begin_ref_latents = None
            m._sample_sigmas = [1.0, 0.5, 0.0]
            m._flow_map = False
            m._bound_payload = {}
            m._bound_ref_count = 0
            m._kf_keep = []
            m._min_engine_version = None
            m._sess_max_ctx_seq = 0
            m.set_attn_backend("auto")
            m.set_video_enhance(False)
            return m

        x = torch.zeros((1, 16, 4, 4), dtype=torch.bfloat16)
        ctx = torch.zeros((1, 8, 16), dtype=torch.bfloat16)

        for mod_name, cls_name, exp_ratio in specs:
            with self.subTest(patcher=cls_name):
                mod = importlib.import_module(f"qf_modelpatcher_contract.{mod_name}")
                m = _make_stub_img(mod, cls_name)
                captured = []

                def _fake_open(_tag, _dims, _dtype, _w, _h, opts, **_kw):
                    captured.append(dict(opts))
                    return ctypes.c_void_p(0x5555)

                m._open_native_session = _fake_open
                m._cond_select_session_opts = lambda: {}
                m._effective_cond_select_options = lambda: None
                if cls_name == "QFFibo2Model":
                    with mock.patch.object(mod, "_assert_fibo2_engine_version", lambda *_a, **_k: None):
                        m.set_step_cache(0.05)
                        m.set_block_cache(0.04)
                        m._begin(x, ctx)
                        m.set_step_cache(0.0)
                        m.set_block_cache(0.0)
                        m._begin(x, ctx)
                else:
                    m.set_step_cache(0.05)
                    m.set_block_cache(0.04)
                    m._begin(x, ctx)
                    m.set_step_cache(0.0)
                    m.set_block_cache(0.0)
                    m._begin(x, ctx)

                self.assertEqual(len(captured), 2)
                self.assertEqual(captured[0].get("step_cache_thresh"), 0.05)
                self.assertEqual(captured[0].get("block_cache_thresh"), 0.04)
                ratio_keys = [
                    k for k, v in captured[0].items()
                    if isinstance(v, float) and k not in ("step_cache_thresh", "block_cache_thresh")
                ]
                self.assertEqual(len(ratio_keys), 1)
                self.assertEqual(captured[0][ratio_keys[0]], exp_ratio)
                if cls_name == "QFIdeogram46Model":
                    self.assertEqual(captured[0].get("attention_backend"), "fp16")
                self.assertNotIn("step_cache_thresh", captured[1])
                self.assertNotIn("block_cache_thresh", captured[1])

        # Trust-boundary validation on set_step_cache / set_block_cache
        m_val = _make_stub_img(importlib.import_module("qf_modelpatcher_contract.qf_krea2_modelpatcher"), "QFKrea2Model")
        for bad_val in (-0.01, 1.01, float("nan"), float("inf"), True, False, None, "abc"):
            with self.subTest(bad_cache=repr(bad_val)):
                with self.assertRaises(ValueError):
                    m_val.set_step_cache(bad_val)
                with self.assertRaises(ValueError):
                    m_val.set_block_cache(bad_val)

        # Mutation M9a: reverting QFImageSessionModel._begin to call self.dial_opts() drops step_cache_thresh/block_cache_thresh
        begin_src = textwrap.dedent(inspect.getsource(qfm.QFImageSessionModel._begin))
        self.assertIn("dict(self.residency_opts())", begin_src)
        mut_src = begin_src.replace("dict(self.residency_opts())", "dict(self.dial_opts())", 1)
        ns = {}
        exec(compile(mut_src, "<mut_m9a>", "exec"), qfm.__dict__, ns)
        m_mut = _make_stub_img(importlib.import_module("qf_modelpatcher_contract.qf_krea2_modelpatcher"), "QFKrea2Model")
        m_mut.set_step_cache(0.05)
        m_mut.set_block_cache(0.04)
        mut_opts = []
        m_mut._open_native_session = lambda _t, _d, _dt, _w, _h, opts, **_k: (mut_opts.append(dict(opts)) or ctypes.c_void_p(0x6666))
        m_mut._cond_select_session_opts = lambda: {}
        ns["_begin"](m_mut, x, ctx)
        self.assertNotIn("step_cache_thresh", mut_opts[0])
        self.assertNotIn("block_cache_thresh", mut_opts[0])

    def test_open_native_session_enforces_session_options_allowlist_and_refine_knobs(self):
        lib = pc_engine_library()
        seen_opts = []

        def _rec_begin(xfm, bp_ptr, sess_ptr):
            bp = ctypes.cast(bp_ptr, ctypes.POINTER(qfe.QFSessionBeginParams)).contents
            seen_opts.append(json.loads(bp.options_json.decode("utf-8")))
            sess_ptr._obj.value = 0x7777
            return qfe.QF_OK

        lib.qf_xfm_session_begin = _rec_begin
        stub_cls = type(
            "StubOpenSess",
            (),
            {
                "_qf": qfe.QFEngineHandle(lib, ctypes.c_void_p(XFM_PTR)),
                "_ctx_key_assigner": types.SimpleNamespace(reset=lambda: None, _uuid_to_key={}),
                "_num_steps": 4,
                "_SUPPORTS_AUDIO_COND_SELECT": False,
                "_SUPPORTS_COND_SELECT": False,
                "_stage_last_sigma": None,
                "_qf_refine_steps": None,
                "_qf_refine_step_pct": None,
                "_qf_refine_step_anchor": None,
                "set_refine_options": qfm.QFSessionModelMixin.set_refine_options,
                "_has_engine_default_refine": qfm.QFSessionModelMixin._has_engine_default_refine,
                "_effective_refine_opts": qfm.QFSessionModelMixin._effective_refine_opts,
                "_clear_pending_cfg_state": qfm.QFSessionModelMixin._clear_pending_cfg_state,
                "_recover_after_error": qfm.QFSessionModelMixin._recover_after_error,
                "_open_native_session": qfm.QFSessionModelMixin._open_native_session,
            },
        )
        m = stub_cls()
        m._open_native_session(
            "TEST",
            (1, 8, 16),
            qfe.QF_BF16,
            64,
            64,
            {"refine_step_pct": 25.0, "refine_algo": "INT8CONVROT", "refine_step_anchor": "FIRST"},
        )
        self.assertEqual(seen_opts[-1]["refine_step_pct"], 25.0)
        self.assertEqual(seen_opts[-1]["refine_algo"], "int8convrot")
        self.assertEqual(seen_opts[-1]["refine_step_anchor"], "first")
        # Engine >=0.0.30 accepts native integer refine_steps (0..64) and rejects co-emitting refine_steps + refine_step_pct
        with mock.patch.object(lib, "qf_version", return_value=b"0.0.30", create=True):
            m._open_native_session("TEST", (1, 8, 16), qfe.QF_BF16, 64, 64, {"refine_steps": 1})
            self.assertEqual(seen_opts[-1]["refine_steps"], 1)
            self.assertNotIn("refine_step_pct", seen_opts[-1])
            with self.assertRaises(ValueError):
                m._open_native_session("TEST", (1, 8, 16), qfe.QF_BF16, 64, 64, {"refine_steps": 1, "refine_step_pct": 25.0})
            # Configured _qf_refine_steps emits single-key native refine_steps on >=0.0.30
            m._num_steps = 6
            m.set_refine_options(refine_steps=2, refine_step_anchor="last")
            m._open_native_session("TEST", (1, 8, 16), qfe.QF_BF16, 64, 64, {})
            self.assertEqual(seen_opts[-1]["refine_steps"], 2)
            self.assertNotIn("refine_step_pct", seen_opts[-1])
            self.assertNotIn("refine_algo", seen_opts[-1])
            self.assertEqual(seen_opts[-1]["refine_step_anchor"], "last")
        # Legacy 0.0.29 fallback translates _qf_refine_steps to refine_step_pct
        with mock.patch.object(lib, "qf_version", return_value=b"0.0.29", create=True):
            m._num_steps = 6
            m.set_refine_options(refine_steps=2, refine_step_anchor="last")
            m._open_native_session("TEST", (1, 8, 16), qfe.QF_BF16, 64, 64, {})
            self.assertNotIn("refine_steps", seen_opts[-1])
            self.assertAlmostEqual(seen_opts[-1]["refine_step_pct"], qfe.refine_steps_to_pct(2, 6), places=12)
            self.assertEqual(qfe.compute_refine_step_count(seen_opts[-1]["refine_step_pct"], 6), 2)
            self.assertNotIn("refine_algo", seen_opts[-1])
            self.assertEqual(seen_opts[-1]["refine_step_anchor"], "last")
        # 'ends' anchor passes through on >=0.0.30 without injecting refine_algo and fails closed on 0.0.29
        with mock.patch.object(lib, "qf_version", return_value=b"0.0.30", create=True):
            m.set_refine_options(refine_steps=2, refine_step_anchor="ends")
            m._open_native_session("TEST", (1, 8, 16), qfe.QF_BF16, 64, 64, {})
        self.assertNotIn("refine_algo", seen_opts[-1])
        self.assertEqual(seen_opts[-1]["refine_step_anchor"], "ends")
        m._qf = qfe.QFEngineHandle(
            types.SimpleNamespace(qf_version=lambda: b"0.0.29"), ctypes.c_void_p(XFM_PTR)
        )
        with self.assertRaisesRegex(RuntimeError, r"0\.0\.30"):
            m._effective_refine_opts(total_steps=6)
        # Engine 0.0.27 with explicit 'ends' also fails closed citing >= 0.0.30 (highest version gate first)
        m._qf = qfe.QFEngineHandle(
            types.SimpleNamespace(qf_version=lambda: b"0.0.27"), ctypes.c_void_p(XFM_PTR)
        )
        with self.assertRaisesRegex(RuntimeError, r"0\.0\.30"):
            m._effective_refine_opts(total_steps=6)
        # Safe suppression: eff_steps == 0 + anchor='ends' on 0.0.29 does NOT trip v030 gate
        m._qf = qfe.QFEngineHandle(
            types.SimpleNamespace(qf_version=lambda: b"0.0.29"), ctypes.c_void_p(XFM_PTR)
        )
        m.set_refine_options(refine_steps=0, refine_step_anchor="ends")
        self.assertEqual(m._effective_refine_opts(total_steps=6), {})
        with mock.patch.object(type(m), "_ENGINE_HAS_DEFAULT_REFINE", True, create=True):
            self.assertEqual(m._effective_refine_opts(total_steps=6), {"refine_step_pct": 0.0})
        # explicit_steps is None path (pct+ends and anchor-only ends): positive 0.0.30, negative 0.0.29/0.0.27, safe pct=0.0, and mutation
        for pct_case in (25.0, None):
            m.set_refine_options(refine_steps=None, refine_step_pct=pct_case, refine_step_anchor="ends")
            m._qf = qfe.QFEngineHandle(
                types.SimpleNamespace(qf_version=lambda: b"0.0.30"), ctypes.c_void_p(XFM_PTR)
            )
            eff_none = m._effective_refine_opts(total_steps=6)
            self.assertEqual(eff_none.get("refine_step_anchor"), "ends")
            self.assertNotIn("refine_algo", eff_none)
            if pct_case is not None:
                self.assertEqual(eff_none.get("refine_step_pct"), pct_case)
            for old_ver in (b"0.0.29", b"0.0.27"):
                m._qf = qfe.QFEngineHandle(
                    types.SimpleNamespace(qf_version=lambda v=old_ver: v), ctypes.c_void_p(XFM_PTR)
                )
                with self.assertRaisesRegex(RuntimeError, r"0\.0\.30"):
                    m._effective_refine_opts(total_steps=6)
        # pct=0.0 + anchor='ends' on 0.0.29 safely suppresses without tripping v030 gate
        m.set_refine_options(refine_steps=None, refine_step_pct=0.0, refine_step_anchor="ends")
        m._qf = qfe.QFEngineHandle(
            types.SimpleNamespace(qf_version=lambda: b"0.0.29"), ctypes.c_void_p(XFM_PTR)
        )
        self.assertEqual(m._effective_refine_opts(total_steps=6), {})
        # Mutation: disabling assert_engine_supports_v030 on explicit_steps=None path breaks 0.0.29 fail-closed assertion
        m.set_refine_options(refine_steps=None, refine_step_pct=25.0, refine_step_anchor="ends")
        with mock.patch.object(qfe, "assert_engine_supports_v030", lambda *_a, **_kw: None):
            with self.assertRaises(AssertionError):
                with self.assertRaisesRegex(RuntimeError, r"0\.0\.30"):
                    m._effective_refine_opts(total_steps=6)
        m._qf = qfe.QFEngineHandle(lib, ctypes.c_void_p(XFM_PTR))
        m.set_refine_options(refine_steps=None, refine_step_pct=None, refine_step_anchor=None)
        with self.assertRaises(ValueError):
            m._open_native_session("TEST", (1, 8, 16), qfe.QF_BF16, 64, 64, {"refine_algo": "2XQ4"})
        with self.assertRaises(ValueError):
            m._open_native_session("TEST", (1, 8, 16), qfe.QF_BF16, 64, 64, {"unregistered_knob": 1})


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
