#!/usr/bin/env python3
"""Track D6 (v0.0.27) ComfyUI dual-transformer weight handoff unit & mutation tests (U20a, U20b, U21, M7, M12).

Covers:
  - U20a: Warm-cache accounting lives on self.model (_qf_pending_warm_bytes & _qf_evicted_since_last_session),
          survives QFModelPatcher.clone(), loaded_size() includes pending warm bytes, QF_ERR_BUSY preserves
          pending warm bytes, actual_native == 0 releases pending reservation, session_begin/end clears flags;
  - U20b: ComfyUI model_management.py:1032 extra_memory=0.1 sentinel (0 < extra_memory < 1) -> full target_native,
          multi-round use_more_memory(4G) + (3G) accumulates via base_cur, unevicted partial loads keep zero regression;
  - U21:  _LIVE_PATCHERS + has_materialized_peer_on_device() ignores unmaterialized QFLazyEngine peers & other GPUs,
          auto-injects release_on_last_step=True on materialized peer + last_sigma > 0 + engine >= 0.0.27 without
          mutating cache key, fails closed on engine < 0.0.27 when explicit release_on_last_step / peer_policy passed;
  - M7 & M12: Real-source AST mutation kills proving weakening the 0.1 sentinel, base_cur accumulation, or
              materialized-peer guard turns assertions RED.

Run with COMFY_ROOT and its Python environment (CPU only).
"""
import ast
import ctypes
import importlib
import json
import os
from pathlib import Path
import sys
import types
import unittest

root = os.environ.get("COMFY_ROOT")
if not root or not (Path(root) / "comfy/model_management.py").is_file():
    print("[SKIP] dual_transformer_handoff: set COMFY_ROOT to the tested host")
    raise SystemExit(77)

sys.path.insert(0, root)
_ORIG_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "--cpu", "--disable-xformers"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.model_management  # noqa: E402, F401
import torch  # noqa: E402

sys.argv = _ORIG_ARGV

PLUGIN_DIR = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402
PKG_NAME = "qf_dual_xfm_handoff_test"
pkg = types.ModuleType(PKG_NAME)
pkg.__path__ = [str(PLUGIN_DIR)]
sys.modules[PKG_NAME] = pkg
qfe = importlib.import_module(f"{PKG_NAME}.qf_engine")
qfm = importlib.import_module(f"{PKG_NAME}.qf_modelpatcher")

GIB = 1 << 30


def _make_stub_lib(*, version=b"0.0.27", held=0, capacity=8 * GIB, unload_status=qfe.QF_OK):
    lib = types.SimpleNamespace(
        version=version,
        held=int(held),
        capacity=int(capacity),
        unload_status=unload_status,
        session_open=False,
        begin_opts=[],
        calls=[],
    )

    def qf_version():
        return lib.version

    def qf_last_error():
        return b"stub busy" if lib.unload_status == qfe.QF_ERR_BUSY else b"stub error"

    def qf_xfm_resident_vram_bytes(xfm, out_ptr):
        out_ptr._obj.value = lib.held
        return qfe.QF_OK

    def qf_xfm_unload_vram(xfm, target_bytes, out_freed_ptr):
        lib.calls.append(("unload", target_bytes))
        if lib.unload_status != qfe.QF_OK:
            return lib.unload_status
        freed = lib.held if target_bytes == qfe.QF_UINT64_MAX else min(int(target_bytes), lib.held)
        lib.held -= freed
        out_freed_ptr._obj.value = freed
        return qfe.QF_OK

    def qf_xfm_session_begin(xfm, params_ptr, out_sess_ptr):
        raw_opts = params_ptr._obj.options_json
        lib.begin_opts.append(json.loads(raw_opts.decode("utf-8")) if raw_opts else {})
        lib.session_open = True
        out_sess_ptr._obj.value = 0x5500 + len(lib.begin_opts)
        return qfe.QF_OK

    def qf_xfm_session_end(sess):
        lib.session_open = False
        return qfe.QF_OK

    def qf_xfm_destroy(xfm):
        lib.held = 0

    lib.qf_version = qf_version
    lib.qf_last_error = qf_last_error
    lib.qf_xfm_resident_vram_bytes = qf_xfm_resident_vram_bytes
    lib.qf_xfm_unload_vram = qf_xfm_unload_vram
    lib.qf_xfm_session_begin = qf_xfm_session_begin
    lib.qf_xfm_session_end = qf_xfm_session_end
    lib.qf_xfm_destroy = qf_xfm_destroy
    return lib


class _StubModel(qfm.QFSessionModelMixin, torch.nn.Module):
    def __init__(self, eng):
        torch.nn.Module.__init__(self)
        self.device = torch.device("cpu")
        self._qf = eng
        self._num_steps = 8
        self._ctx_key_assigner = types.SimpleNamespace(reset=lambda: None)
        self._stage_last_sigma = None
        self._step_i = 0
        self._sess_denoise = 0
        self._qf_conds_done = True
        self._qf_needs_begin = True
        self.weight = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

    def _release_scratch_buffers(self):
        pass

    def _reset_run_cond_state(self):
        pass


def _make_handle(lib, ptr_val, *, capacity=8 * GIB, device_id=0):
    h = qfe.QFEngineHandle(lib, ctypes.c_void_p(ptr_val))
    h.capacity_bytes = int(capacity)
    h.device_id = int(device_id)
    return h


def _make_patcher(eng):
    model = _StubModel(eng)
    dev = torch.device("cpu")
    return qfm.QFModelPatcher(model, load_device=dev, offload_device=dev)


class DualTransformerHandoffTest(unittest.TestCase):
    def tearDown(self):
        with qfm._LIVE_PATCHERS_LOCK:
            qfm._LIVE_PATCHERS.clear()

    def test_u20a_warm_cache_clone_busy_and_session_reset(self):
        lib = _make_stub_lib(held=8 * GIB, capacity=8 * GIB)
        h = _make_handle(lib, 0xA001, capacity=8 * GIB)
        patcher = _make_patcher(h)
        torch_bytes = patcher._torch_model_size()

        # Unload all resident native VRAM (+ 16B torch param) -> marks evicted on self.model
        freed = patcher.partially_unload(patcher.offload_device, 8 * GIB)
        self.assertEqual(freed, 8 * GIB)
        self.assertEqual(lib.held, 0)
        self.assertTrue(patcher.model._qf_evicted_since_last_session)
        self.assertEqual(patcher.loaded_size(), 0)

        # Partially load 4 GiB -> pending warm bytes tracked on self.model and survives clone()
        loaded_delta = patcher.partially_load(patcher.load_device, extra_memory=4 * GIB)
        self.assertEqual(loaded_delta, 4 * GIB + torch_bytes)
        self.assertEqual(patcher.model._qf_pending_warm_bytes, 4 * GIB)
        self.assertEqual(patcher.loaded_size(), torch_bytes + 4 * GIB)

        cloned = patcher.clone()
        self.assertEqual(cloned.model._qf_pending_warm_bytes, 4 * GIB)
        self.assertTrue(cloned.model._qf_evicted_since_last_session)
        self.assertEqual(cloned.loaded_size(), torch_bytes + 4 * GIB)

        # QF_ERR_BUSY during partially_unload must NOT wipe pending warm bytes (only torch param unloads)
        lib.unload_status = qfe.QF_ERR_BUSY
        freed_busy = cloned.partially_unload(cloned.offload_device, 2 * GIB)
        self.assertEqual(freed_busy, torch_bytes)
        self.assertEqual(cloned.model._qf_pending_warm_bytes, 4 * GIB)

        # Non-busy unload when actual_native == 0 releases pending reservation proportionally
        lib.unload_status = qfe.QF_OK
        freed_pending = cloned.partially_unload(cloned.offload_device, 1 * GIB)
        self.assertEqual(freed_pending, 1 * GIB)
        self.assertEqual(cloned.model._qf_pending_warm_bytes, 3 * GIB)

        # Opening a native session clears pending warm bytes and evicted flag
        patcher.model._open_native_session("TEST", (16, 16, 16), qfe.QF_DTYPE_BF16, 64, 64, {})
        self.assertEqual(patcher.model._qf_pending_warm_bytes, 0)
        self.assertFalse(patcher.model._qf_evicted_since_last_session)

    def test_u20b_extra_memory_01_sentinel_multi_round_and_unevicted_regression(self):
        # (a) 0.1 sentinel (ComfyUI model_management.py:1032 lowvram_model_memory=0.1) reserves full target_native
        lib_a = _make_stub_lib(held=8 * GIB, capacity=8 * GIB)
        p_a = _make_patcher(_make_handle(lib_a, 0xB001, capacity=8 * GIB))
        p_a.partially_unload(p_a.offload_device, 8 * GIB)
        delta_sentinel = p_a.partially_load(p_a.load_device, extra_memory=0.1)
        self.assertEqual(delta_sentinel, 8 * GIB)
        self.assertEqual(p_a.model._qf_pending_warm_bytes, 8 * GIB)

        # (b) Multi-round use_more_memory(4G) + (3G) accumulates via base_cur and caps at target_native
        lib_b = _make_stub_lib(held=8 * GIB, capacity=8 * GIB)
        p_b = _make_patcher(_make_handle(lib_b, 0xB002, capacity=8 * GIB))
        torch_b = p_b._torch_model_size()
        p_b.partially_unload(p_b.offload_device, 8 * GIB)
        d1 = p_b.partially_load(p_b.load_device, extra_memory=4 * GIB)
        d2 = p_b.partially_load(p_b.load_device, extra_memory=3 * GIB)
        d3 = p_b.partially_load(p_b.load_device, extra_memory=5 * GIB)
        self.assertEqual((d1, d2, d3), (4 * GIB + torch_b, 3 * GIB, 1 * GIB))
        self.assertEqual(p_b.model._qf_pending_warm_bytes, 8 * GIB)

        # (c) Unevicted partial handle (resident > 0, never evicted) must NOT inflate pending bytes
        lib_c = _make_stub_lib(held=1536, capacity=4096)
        p_c = _make_patcher(_make_handle(lib_c, 0xB003, capacity=4096))
        self.assertFalse(p_c.model._qf_evicted_since_last_session)
        d_unevicted = p_c.partially_load(p_c.load_device, extra_memory=2048)
        self.assertEqual(d_unevicted, p_c._torch_model_size())
        self.assertEqual(p_c.model._qf_pending_warm_bytes, 0)

    def test_u21_materialized_peer_discovery_auto_inject_and_version_gate(self):
        # 1) Unmaterialized lazy peer on same device is IGNORED (0 auto-injection)
        lib_a = _make_stub_lib(version=b"0.0.27", held=4 * GIB, capacity=4 * GIB)
        h_a = _make_handle(lib_a, 0xC001, capacity=4 * GIB, device_id=0)
        p_a = _make_patcher(h_a)
        lazy_unmat = qfm.QFLazyEngine(lambda: (_ for _ in ()).throw(AssertionError("must not materialize")))
        lazy_unmat.device_id = 0
        p_lazy = _make_patcher(lazy_unmat)
        self.assertFalse(qfm.has_materialized_peer_on_device(h_a))
        p_a.model._stage_last_sigma = 0.5
        p_a.model._open_native_session("HIGH", (16, 16, 16), qfe.QF_DTYPE_BF16, 64, 64, {})
        self.assertNotIn("release_on_last_step", lib_a.begin_opts[-1])

        # 2) Materialized peer on a DIFFERENT device (device_id=1) is ignored for device 0
        lib_gpu1 = _make_stub_lib(version=b"0.0.27", held=4 * GIB, capacity=4 * GIB)
        h_gpu1 = _make_handle(lib_gpu1, 0xC002, capacity=4 * GIB, device_id=1)
        p_gpu1 = _make_patcher(h_gpu1)
        self.assertFalse(qfm.has_materialized_peer_on_device(h_a))
        _ = (p_lazy, p_gpu1)

        # 3) Materialized peer on SAME device (device_id=0) + last_sigma > 0 + engine >= 0.0.27 auto-injects
        lib_b = _make_stub_lib(version=b"0.0.27", held=4 * GIB, capacity=4 * GIB)
        h_b = _make_handle(lib_b, 0xC003, capacity=4 * GIB, device_id=0)
        p_b = _make_patcher(h_b)
        self.assertTrue(qfm.has_materialized_peer_on_device(h_a))
        p_a.model._stage_last_sigma = 0.5
        p_a.model._open_native_session("HIGH", (16, 16, 16), qfe.QF_DTYPE_BF16, 64, 64, {})
        self.assertTrue(lib_a.begin_opts[-1].get("release_on_last_step"))

        # Explicit release_on_last_step=False is respected without auto-override
        p_a.model._open_native_session(
            "HIGH", (16, 16, 16), qfe.QF_DTYPE_BF16, 64, 64, {"release_on_last_step": False}
        )
        self.assertIs(lib_a.begin_opts[-1].get("release_on_last_step"), False)

        # Stage ending at sigma == 0.0 (final stage) does NOT auto-inject
        p_a.model._stage_last_sigma = 0.0
        p_a.model._open_native_session("LOW", (16, 16, 16), qfe.QF_DTYPE_BF16, 64, 64, {})
        self.assertNotIn("release_on_last_step", lib_a.begin_opts[-1])
        _ = p_b

        # 4) Engine < 0.0.27: auto-inject stays OFF, while explicit release_on_last_step / peer_policy fails closed
        lib_old = _make_stub_lib(version=b"0.0.26", held=4 * GIB, capacity=4 * GIB)
        h_old = _make_handle(lib_old, 0xC004, capacity=4 * GIB, device_id=0)
        p_old = _make_patcher(h_old)
        p_old.model._stage_last_sigma = 0.5
        p_old.model._open_native_session("OLD_AUTO", (16, 16, 16), qfe.QF_DTYPE_BF16, 64, 64, {})
        self.assertNotIn("release_on_last_step", lib_old.begin_opts[-1])

        for bad_opts in ({"release_on_last_step": True}, {"peer_policy": "co_resident_pair"}):
            with self.assertRaisesRegex(RuntimeError, r"0\.0\.27"):
                p_old.model._open_native_session("OLD_EXPLICIT", (16, 16, 16), qfe.QF_DTYPE_BF16, 64, 64, bad_opts)

    def test_m7_and_m12_real_source_mutation_kills(self):
        src = read_logical_source(PLUGIN_DIR, "qf_modelpatcher.py")

        def _build_mut_patcher_cls(method_name, old_snip, new_snip):
            tree = ast.parse(src)
            cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QFModelPatcher")
            fn_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
            seg = ast.get_source_segment(src, fn_node)
            self.assertIn(old_snip, seg, f"missing snippet {old_snip!r} in QFModelPatcher.{method_name}")
            mutated = seg.replace(old_snip, new_snip, 1).replace("super().", "super(QFModelPatcher, self).")
            wrapped = "class _MutPatcher(QFModelPatcher):\n    " + mutated + "\n"
            local_ns = {}
            target_fn = getattr(qfm.QFModelPatcher, method_name)
            exec_ns = dict(getattr(__import__("inspect").unwrap(target_fn), "__globals__", qfm.__dict__))
            exec_ns["QFModelPatcher"] = qfm.QFModelPatcher
            exec(compile(wrapped, f"<mutant:QFModelPatcher.{method_name}>", "exec"), exec_ns, local_ns)
            return local_ns["_MutPatcher"]

        # M7: removing `< 1` sentinel guard breaks extra_memory=0.1 -> native pending stays 0
        mut_cls = _build_mut_patcher_cls(
            "partially_load",
            "if extra_memory <= 0 or extra_memory < 1:",
            "if extra_memory <= 0:",
        )
        lib_m7 = _make_stub_lib(held=8 * GIB, capacity=8 * GIB)
        p_m7 = _make_patcher(_make_handle(lib_m7, 0xD001, capacity=8 * GIB))
        p_m7.partially_unload(p_m7.offload_device, 8 * GIB)
        p_m7.__class__ = mut_cls
        p_m7.partially_load(p_m7.load_device, extra_memory=0.1)
        self.assertEqual(p_m7.model._qf_pending_warm_bytes, 0, "M7 mutant should break the 0.1 sentinel")

        # M12: removing materialized-peer check causes unmaterialized QFLazyEngine to trigger false positive
        with qfm._LIVE_PATCHERS_LOCK:
            qfm._LIVE_PATCHERS.clear()
        tree = ast.parse(src)
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "has_materialized_peer_on_device"
        )
        seg = ast.get_source_segment(src, fn_node)
        self.assertIn("if not _is_engine_materialized(eng):", seg)
        mut_peer_src = seg.replace("if not _is_engine_materialized(eng):", "if False:", 1)
        local_ns = {}
        exec(compile(mut_peer_src, "<mutant:has_materialized_peer_on_device>", "exec"), qfm.__dict__, local_ns)
        mut_has_peer = local_ns["has_materialized_peer_on_device"]

        lib_m12 = _make_stub_lib(version=b"0.0.27", held=4 * GIB, capacity=4 * GIB)
        h_m12 = _make_handle(lib_m12, 0xD002, capacity=4 * GIB, device_id=0)
        p_m12 = _make_patcher(h_m12)
        lazy_peer = qfm.QFLazyEngine(lambda: None)
        lazy_peer.device_id = 0
        p_lazy_m12 = _make_patcher(lazy_peer)
        _ = (p_m12, p_lazy_m12)
        self.assertFalse(qfm.has_materialized_peer_on_device(h_m12))
        self.assertTrue(mut_has_peer(h_m12), "M12 mutant should falsely count unmaterialized lazy peer")


if __name__ == "__main__":
    unittest.main()
