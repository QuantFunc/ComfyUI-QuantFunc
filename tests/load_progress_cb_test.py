#!/usr/bin/env python3
"""Contract tests for optional load progress callback (P3: qf_set_load_progress_cb)."""
import ast
import copy
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys
import threading
import types
import unittest
from unittest import mock

PLUGIN_DIR = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402
PKG_NAME = "qf_native_load_progress_test_pkg"


def _load_qfe():
    if PKG_NAME in sys.modules:
        return sys.modules[f"{PKG_NAME}.qf_capi"], sys.modules[f"{PKG_NAME}.qf_engine"]
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(PLUGIN_DIR)]
    sys.modules[PKG_NAME] = pkg
    capi_spec = importlib.util.spec_from_file_location(f"{PKG_NAME}.qf_capi", PLUGIN_DIR / "qf_capi.py")
    capi_mod = importlib.util.module_from_spec(capi_spec)
    sys.modules[f"{PKG_NAME}.qf_capi"] = capi_mod
    capi_spec.loader.exec_module(capi_mod)
    setattr(pkg, "qf_capi", capi_mod)

    eng_spec = importlib.util.spec_from_file_location(f"{PKG_NAME}.qf_engine", PLUGIN_DIR / "qf_engine.py")
    eng_mod = importlib.util.module_from_spec(eng_spec)
    sys.modules[f"{PKG_NAME}.qf_engine"] = eng_mod
    eng_spec.loader.exec_module(eng_mod)
    setattr(pkg, "qf_engine", eng_mod)
    return capi_mod, eng_mod


qf_capi, qfe = _load_qfe()


def _make_base_52_lib():
    lib = types.SimpleNamespace(**{
        name: (lambda *_a, **_kw: qfe.QF_OK) for name, _, _ in qfe._CAPI_SIGNATURES
    })
    for name, _rt, _at in qfe._OPTIONAL_VAE_CAPI_SIGNATURES:
        setattr(lib, name, lambda *_a, **_kw: qfe.QF_OK)
    lib.qf_last_error = lambda: b""

    def xfm_create(_params_p, handle_p):
        handle_p._obj.value = 0x1001
        return qfe.QF_OK

    def vae_estimate(_params_p, est_p):
        est_p._obj.resident_weight_bytes = 2048
        est_p._obj.working_set_floor_bytes = 512
        return qfe.QF_OK

    def vae_create(_params_p, handle_p):
        handle_p._obj.value = 0x2002
        return qfe.QF_OK

    def vae_resident(_vae, out_p):
        out_p._obj.value = 2048
        return qfe.QF_OK

    lib.qf_xfm_create = xfm_create
    lib.qf_vae_estimate_vram = vae_estimate
    lib.qf_vae_create = vae_create
    lib.qf_vae_resident_vram_bytes = vae_resident
    lib.qf_vae_destroy = lambda _h: None
    lib.qf_xfm_destroy = lambda _h: None
    return lib


class _RecordingProgressBar:
    def __init__(self, total):
        self.total = total
        self.updates = []
        self.thread_id = threading.get_ident()

    def update_absolute(self, value, total=None, preview=None):
        self.updates.append(value)


class LoadProgressCbTests(unittest.TestCase):
    def setUp(self):
        self.prev_ref = qfe._LOAD_PROGRESS_CB_REF
        self.prev_fn = qfe._LOAD_PROGRESS_CB_FN
        self.prev_atx = qfe._LOAD_PROGRESS_CB_ATEXIT_REGISTERED
        qfe._LOAD_PROGRESS_CB_REF = None
        qfe._LOAD_PROGRESS_CB_FN = None
        qfe._LOAD_PROGRESS_CB_ATEXIT_REGISTERED = False
        stack = getattr(qfe._LOAD_PROGRESS_TLS, "stack", None)
        if stack is not None:
            stack.clear()

    def tearDown(self):
        qfe._LOAD_PROGRESS_CB_REF = self.prev_ref
        qfe._LOAD_PROGRESS_CB_FN = self.prev_fn
        qfe._LOAD_PROGRESS_CB_ATEXIT_REGISTERED = self.prev_atx
        stack = getattr(qfe._LOAD_PROGRESS_TLS, "stack", None)
        if stack is not None:
            stack.clear()

    def test_capi_25_exports_untouched_and_old_52_symbol_lib_loads_normally(self):
        self.assertEqual(len(qf_capi._CAPI_SIGNATURES), 25)
        self.assertEqual(len(qf_capi.__all__), 35)
        self.assertFalse(any(n == "qf_set_load_progress_cb" for n, _, _ in qf_capi._CAPI_SIGNATURES))

        atx_calls = []
        bars = []

        def make_bar(total):
            b = _RecordingProgressBar(total)
            bars.append(b)
            return b

        fake_utils = types.SimpleNamespace(ProgressBar=make_bar)
        with mock.patch.object(qfe.atexit, "register", side_effect=atx_calls.append), \
             mock.patch.dict(sys.modules, {"comfy.utils": fake_utils}):
            lib52 = _make_base_52_lib()
            self.assertIs(qfe._bind(lib52), lib52)
            self.assertFalse(qfe._register_load_progress_cb(lib52))
            self.assertIsNone(qfe._LOAD_PROGRESS_CB_REF)
            self.assertIsNone(qfe._LOAD_PROGRESS_CB_FN)
            self.assertEqual(atx_calls, [])

            # Non-OK status and raising registrar both return False safely
            lib_bad = _make_base_52_lib()
            lib_bad.qf_set_load_progress_cb = lambda _cb, _ud: qfe.QF_ERR_INTERNAL
            self.assertFalse(qfe._register_load_progress_cb(lib_bad))
            self.assertIsNone(qfe._LOAD_PROGRESS_CB_FN)
            self.assertEqual(atx_calls, [])

            lib_exc = _make_base_52_lib()
            lib_exc.qf_set_load_progress_cb = lambda _cb, _ud: (_ for _ in ()).throw(RuntimeError("reg boom"))
            self.assertFalse(qfe._register_load_progress_cb(lib_exc))
            self.assertIsNone(qfe._LOAD_PROGRESS_CB_FN)
            self.assertEqual(atx_calls, [])

            # Transformer and VAE loads succeed cleanly on 52-symbol lib with 0 progress updates
            eng = qfe.QFEngineHandle.create(lib52, weights_path="/tmp/m52.safetensors", device_id=0)
            self.assertIsNotNone(eng.xfm)
            eng.xfm = None
            vae = qfe.QFVaeEngineHandle.create(lib52, weights_path="/tmp/v52.safetensors", device_id=0)
            self.assertIsNotNone(vae.vae)
            vae.destroy()
            self.assertTrue(all(b.updates == [] for b in bars))

    def test_53_symbol_bind_monotonic_dedup_transformer_and_vae(self):
        reg_calls = []

        class _ProgressRegistrar:
            def __call__(self, cb, ud):
                reg_calls.append((cb, ud, qfe._LOAD_PROGRESS_CB_REF is not None))
                return qfe.QF_OK

        reg = _ProgressRegistrar()
        lib53 = _make_base_52_lib()
        lib53.qf_set_load_progress_cb = reg

        def emit_seq(events):
            for cur, tot, stage in events:
                qfe._LOAD_PROGRESS_CB_REF(cur, tot, stage, None)

        lib53.qf_xfm_create = lambda _p, hp: (
            emit_seq([
                (0, 0, b"bad_zero_total"),
                (0, 1000, b"open"),
                (50, 1000, b"blocks"),
                (55, 1000, b"blocks"),
                (40, 1000, b"backwards"),
                (500, 1000, b"blocks"),
                (1000, 1000, b"done"),
                (1200, 1000, b"over"),
            ]),
            setattr(hp._obj, "value", 0x3001),
            qfe.QF_OK,
        )[2]

        lib53.qf_vae_create = lambda _p, hp: (
            emit_seq([
                (0, 1000, b"open"),
                (80, 1000, b"decoder_non_block"),
                (89, 1000, b"decoder_non_block"),
                (100, 1000, b"blocks"),
                (995, 1000, b"blocks"),
                (1000, 1000, b"done"),
            ]),
            setattr(hp._obj, "value", 0x3002),
            qfe.QF_OK,
        )[2]

        atx_calls = []
        bars = []

        def make_bar(total):
            b = _RecordingProgressBar(total)
            bars.append(b)
            return b

        fake_utils = types.SimpleNamespace(ProgressBar=make_bar)
        with mock.patch.object(qfe.atexit, "register", side_effect=atx_calls.append), \
             mock.patch.dict(sys.modules, {"comfy.utils": fake_utils}):
            self.assertIs(qfe._bind(lib53), lib53)
            self.assertEqual(reg.restype, ctypes.c_int)
            self.assertEqual(reg.argtypes, [ctypes.c_void_p, ctypes.c_void_p])
            self.assertIsNotNone(qfe._LOAD_PROGRESS_CB_REF)
            self.assertIs(qfe._LOAD_PROGRESS_CB_FN, reg)
            self.assertEqual(len(reg_calls), 1)
            self.assertEqual(atx_calls, [qfe._unregister_load_progress_cb])
            self.assertTrue(qfe._register_load_progress_cb(lib53))
            self.assertEqual(len(atx_calls), 1)

            eng = qfe.QFEngineHandle.create(lib53, weights_path="/tmp/m53.safetensors", device_id=0)
            self.assertIsNotNone(eng.xfm)
            eng.xfm = None

            vae = qfe.QFVaeEngineHandle.create(lib53, weights_path="/tmp/v53.safetensors", device_id=0)
            self.assertIsNotNone(vae.vae)
            vae.destroy()

            self.assertEqual(len(bars), 2)
            self.assertEqual([b.total for b in bars], [100, 100])
            self.assertEqual(bars[0].updates, [0, 5, 50, 100])
            self.assertEqual(bars[1].updates, [0, 8, 10, 99, 100])
            self.assertEqual(qfe._progress_stack(), [])

            # Direct Python-level boundary checks on _LoadProgressSink.update (negative cur/tot, non-int)
            edge_bar = _RecordingProgressBar(100)
            edge_sink = qfe._LoadProgressSink()
            edge_sink._bar = edge_bar
            edge_sink.update(0, 0)
            edge_sink.update(10, -5)
            edge_sink.update("bad", 100)
            self.assertEqual(edge_bar.updates, [])
            edge_sink.update(-3, 1000)
            edge_sink.update(1200, 1000)
            self.assertEqual(edge_bar.updates, [0, 100])

        # Also verify comfy package fallback when "comfy.utils" is absent from sys.modules
        bars.clear()
        fake_pkg = types.SimpleNamespace(utils=fake_utils)
        saved_cu = sys.modules.pop("comfy.utils", None)
        try:
            with mock.patch.dict(sys.modules, {"comfy": fake_pkg}):
                sys.modules.pop("comfy.utils", None)
                qfe.create_transformer(lib53, weights_path="/tmp/m53_pkg.safetensors", device_id=0)
            self.assertEqual(len(bars), 1)
            self.assertEqual(bars[0].updates, [0, 5, 50, 100])
        finally:
            if saved_cu is not None:
                sys.modules["comfy.utils"] = saved_cu

    def test_multithread_tls_isolation_and_unrelated_thread_noop(self):
        lib = _make_base_52_lib()
        lib.qf_set_load_progress_cb = lambda _cb, _ud: qfe.QF_OK
        with mock.patch.object(qfe.atexit, "register"):
            qfe._bind(lib)

        barrier = threading.Barrier(2)

        def xfm_create(_p, hp):
            qfe._LOAD_PROGRESS_CB_REF(0, 100, b"open", None)
            barrier.wait(timeout=5.0)
            qfe._LOAD_PROGRESS_CB_REF(25, 100, b"mid", None)
            qfe._LOAD_PROGRESS_CB_REF(100, 100, b"done", None)
            hp._obj.value = 0x4001
            return qfe.QF_OK

        def vae_create(_p, hp):
            qfe._LOAD_PROGRESS_CB_REF(0, 100, b"open", None)
            barrier.wait(timeout=5.0)
            qfe._LOAD_PROGRESS_CB_REF(70, 100, b"mid", None)
            qfe._LOAD_PROGRESS_CB_REF(100, 100, b"done", None)
            hp._obj.value = 0x4002
            return qfe.QF_OK

        lib.qf_xfm_create = xfm_create
        lib.qf_vae_create = vae_create

        bars_by_tid = {}
        bars_lock = threading.Lock()

        def make_bar(total):
            b = _RecordingProgressBar(total)
            with bars_lock:
                bars_by_tid[b.thread_id] = b
            return b

        fake_utils = types.SimpleNamespace(ProgressBar=make_bar)
        tids = {}
        errs = []
        stack_sizes = {}

        def run_xfm():
            try:
                tids["xfm"] = threading.get_ident()
                h = qfe.QFEngineHandle.create(lib, weights_path="/tmp/t1.safetensors", device_id=0)
                h.xfm = None
                stack_sizes["xfm"] = len(qfe._progress_stack())
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        def run_vae():
            try:
                tids["vae"] = threading.get_ident()
                v = qfe.QFVaeEngineHandle.create(lib, weights_path="/tmp/t2.safetensors", device_id=0)
                v.destroy()
                stack_sizes["vae"] = len(qfe._progress_stack())
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        def run_stray_worker():
            try:
                qfe._LOAD_PROGRESS_CB_REF(50, 100, b"stray", None)
                stack_sizes["stray"] = len(qfe._progress_stack())
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        with mock.patch.dict(sys.modules, {"comfy.utils": fake_utils}):
            t1 = threading.Thread(target=run_xfm)
            t2 = threading.Thread(target=run_vae)
            t3 = threading.Thread(target=run_stray_worker)
            t1.start()
            t2.start()
            t3.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            t3.join(timeout=5.0)

        self.assertEqual(errs, [])
        self.assertEqual(stack_sizes, {"xfm": 0, "vae": 0, "stray": 0})
        self.assertEqual(bars_by_tid[tids["xfm"]].updates, [0, 25, 100])
        self.assertEqual(bars_by_tid[tids["vae"]].updates, [0, 70, 100])

    def test_exception_resilience_missing_comfy_finalizing_and_finally_pop(self):
        lib = _make_base_52_lib()
        lib.qf_set_load_progress_cb = lambda _cb, _ud: qfe.QF_OK
        with mock.patch.object(qfe.atexit, "register"):
            qfe._bind(lib)

        # 1. Missing comfy.utils -> graceful no-op, TLS stack still popped
        with mock.patch.dict(sys.modules, {"comfy.utils": None}):
            def xfm_emit(_p, hp):
                self.assertEqual(len(qfe._progress_stack()), 1)
                qfe._LOAD_PROGRESS_CB_REF(50, 100, b"noop", None)
                hp._obj.value = 0x5001
                return qfe.QF_OK

            lib.qf_xfm_create = xfm_emit
            h = qfe.QFEngineHandle.create(lib, weights_path="/tmp/no_comfy.safetensors", device_id=0)
            h.xfm = None
            self.assertEqual(qfe._progress_stack(), [])

        # 2. ProgressBar.__init__ raising -> swallowed, create still succeeds
        bad_init_utils = types.SimpleNamespace(
            ProgressBar=lambda _t: (_ for _ in ()).throw(RuntimeError("pb init boom"))
        )
        with mock.patch.dict(sys.modules, {"comfy.utils": bad_init_utils}):
            qfe._LOAD_PROGRESS_CB_REF(10, 100, b"outside", None)
            h2 = qfe.QFEngineHandle.create(lib, weights_path="/tmp/bad_init.safetensors", device_id=0)
            h2.xfm = None
            self.assertEqual(qfe._progress_stack(), [])

        # 3. update_absolute raising RuntimeError or KeyboardInterrupt -> swallowed in trampoline
        for exc_cls in (RuntimeError, KeyboardInterrupt):
            class _BoomBar:
                def __init__(self, _total):
                    pass

                def update_absolute(self, _value):
                    raise exc_cls("bar boom")

            with mock.patch.dict(sys.modules, {"comfy.utils": types.SimpleNamespace(ProgressBar=_BoomBar)}):
                h3 = qfe.QFEngineHandle.create(lib, weights_path="/tmp/boom_bar.safetensors", device_id=0)
                h3.xfm = None
                self.assertEqual(qfe._progress_stack(), [])

        # 4. sys.is_finalizing() == True -> trampoline skips update_absolute
        bars = []
        fake_utils = types.SimpleNamespace(
            ProgressBar=lambda t: (bars.append(_RecordingProgressBar(t)), bars[-1])[1]
        )
        with mock.patch.dict(sys.modules, {"comfy.utils": fake_utils}), \
             mock.patch.object(sys, "is_finalizing", return_value=True):
            with qfe._LoadProgressSink() as sink:
                self.assertIsNone(sink._bar)
                qfe._LOAD_PROGRESS_CB_REF(50, 100, b"fin", None)
        self.assertEqual(bars, [])
        self.assertEqual(qfe._progress_stack(), [])

        # Direct sink.update under finalizing also exits cleanly
        with mock.patch.dict(sys.modules, {"comfy.utils": fake_utils}):
            with qfe._LoadProgressSink():
                with mock.patch.object(sys, "is_finalizing", return_value=True):
                    qfe._LOAD_PROGRESS_CB_REF(50, 100, b"fin2", None)
        self.assertEqual(bars[0].updates, [])

        # 5. Failing / raising qf_xfm_create and qf_vae_create always pop TLS stack
        lib.qf_xfm_create = lambda _p, _hp: qfe.QF_ERR_BACKEND
        lib.qf_vae_create = lambda _p, _hp: (_ for _ in ()).throw(RuntimeError("vae exploded"))
        with mock.patch.dict(sys.modules, {"comfy.utils": fake_utils}):
            with self.assertRaises(RuntimeError):
                qfe.create_transformer(lib, weights_path="/tmp/fail_xfm.safetensors", device_id=0)
            self.assertEqual(qfe._progress_stack(), [])

            with self.assertRaisesRegex(RuntimeError, "vae exploded"):
                qfe.QFVaeEngineHandle.create(lib, weights_path="/tmp/fail_vae.safetensors", device_id=0)
            self.assertEqual(qfe._progress_stack(), [])

    def test_atexit_unregister_drain_order_finalizing_guard_and_mutations(self):
        # 1. Drain order: fn(None, None) runs BEFORE _LOAD_PROGRESS_CB_REF becomes None
        drain_log = []

        def _drain(cb, ud):
            drain_log.append((cb, ud, qfe._LOAD_PROGRESS_CB_REF is not None))
            return qfe.QF_OK

        qfe._LOAD_PROGRESS_CB_REF = object()
        qfe._LOAD_PROGRESS_CB_FN = _drain
        qfe._unregister_load_progress_cb()
        self.assertEqual(drain_log, [(None, None, True)])
        self.assertIsNone(qfe._LOAD_PROGRESS_CB_REF)
        self.assertIsNone(qfe._LOAD_PROGRESS_CB_FN)

        # 2. sys.is_finalizing() guard skips drain call
        drain_log.clear()
        sentinel_ref = object()
        qfe._LOAD_PROGRESS_CB_REF = sentinel_ref
        qfe._LOAD_PROGRESS_CB_FN = _drain
        with mock.patch.object(sys, "is_finalizing", return_value=True):
            qfe._unregister_load_progress_cb()
        self.assertEqual(drain_log, [])
        self.assertIs(qfe._LOAD_PROGRESS_CB_REF, sentinel_ref)
        self.assertIs(qfe._LOAD_PROGRESS_CB_FN, _drain)

        with mock.patch.object(qfe, "sys", None):
            qfe._unregister_load_progress_cb()
        self.assertEqual(drain_log, [])

        # 3. Real subprocess atexit invocation with 53-symbol registrar
        script = (
            "import ctypes, importlib.util, json, sys, types\n"
            f"plugin_dir = {str(PLUGIN_DIR)!r}\n"
            "pkg = types.ModuleType('qf_lp_sub')\n"
            "pkg.__path__ = [plugin_dir]\n"
            "sys.modules['qf_lp_sub'] = pkg\n"
            "for mname in ('qf_capi', 'qf_engine'):\n"
            "    sp = importlib.util.spec_from_file_location(f'qf_lp_sub.{mname}', f'{plugin_dir}/{mname}.py')\n"
            "    m = importlib.util.module_from_spec(sp)\n"
            "    sys.modules[f'qf_lp_sub.{mname}'] = m\n"
            "    setattr(pkg, mname, m)\n"
            "    sp.loader.exec_module(m)\n"
            "qfe = sys.modules['qf_lp_sub.qf_engine']\n"
            "events = []\n"
            "lib = types.SimpleNamespace(**{n: (lambda *_a, **_k: qfe.QF_OK) for n, _, _ in qfe._CAPI_SIGNATURES})\n"
            "lib.qf_last_error = lambda: b''\n"
            "def reg(cb, ud):\n"
            "    events.append(('none' if cb is None else 'cb', ud is None, bool(sys.is_finalizing())))\n"
            "    print(json.dumps(events), flush=True)\n"
            "    return qfe.QF_OK\n"
            "lib.qf_set_load_progress_cb = reg\n"
            "qfe._bind(lib)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr!r}")
        self.assertEqual(proc.stderr, "")
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        import json as _json
        self.assertEqual(_json.loads(lines[-1]), [["cb", True, False], ["none", True, False]])

        # 4. AST mutations verify monotonicity/dedup, TLS finally pop, and drain order guards
        eng_tree = ast.parse(read_logical_source(PLUGIN_DIR, "qf_engine.py"))

        # Mutation (a): drop pct <= self._last_pct guard in _LoadProgressSink.update
        sink_ast = next(n for n in eng_tree.body if isinstance(n, ast.ClassDef) and n.name == "_LoadProgressSink")
        mut_sink = copy.deepcopy(sink_ast)
        upd_ast = next(n for n in mut_sink.body if isinstance(n, ast.FunctionDef) and n.name == "update")
        for stmt in upd_ast.body:
            if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare):
                if isinstance(stmt.test.left, ast.Name) and stmt.test.left.id == "pct":
                    stmt.test = ast.Constant(value=False)
        ns_sink = dict(qfe.__dict__)
        ast.fix_missing_locations(mut_sink)
        exec(compile(ast.Module(body=[mut_sink], type_ignores=[]), "mut_sink", "exec"), ns_sink)
        mut_bar = _RecordingProgressBar(100)
        s_mut = ns_sink["_LoadProgressSink"]()
        s_mut._bar = mut_bar
        s_mut.update(50, 1000)
        s_mut.update(55, 1000)
        s_mut.update(40, 1000)
        self.assertNotEqual(mut_bar.updates, [5])

        # Mutation (b): drop TLS pop in _LoadProgressSink.__exit__ -> stack leaks
        mut_sink_nopop = copy.deepcopy(sink_ast)
        exit_ast = next(n for n in mut_sink_nopop.body if isinstance(n, ast.FunctionDef) and n.name == "__exit__")
        exit_ast.body = [ast.Pass()]
        ns_nopop = dict(qfe.__dict__)
        ast.fix_missing_locations(mut_sink_nopop)
        exec(compile(ast.Module(body=[mut_sink_nopop], type_ignores=[]), "mut_nopop", "exec"), ns_nopop)
        with mock.patch.dict(sys.modules, {"comfy.utils": None}):
            with ns_nopop["_LoadProgressSink"]():
                pass
        self.assertGreater(len(qfe._progress_stack()), 0)
        qfe._progress_stack().clear()

        # Mutation (c): clear _LOAD_PROGRESS_CB_REF before fn(None, None) in _unregister_load_progress_cb
        unreg_ast = next(
            n for n in eng_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_unregister_load_progress_cb"
        )
        mut_unreg = copy.deepcopy(unreg_ast)
        w_stmt = next(s for s in mut_unreg.body if isinstance(s, ast.With))
        if_idx = next(i for i, s in enumerate(w_stmt.body) if isinstance(s, ast.If))
        w_stmt.body.insert(if_idx, w_stmt.body.pop())
        ns_unreg = {
            "sys": sys,
            "_LOAD_PROGRESS_CB_LOCK": qfe._LOAD_PROGRESS_CB_LOCK,
            "_LOAD_PROGRESS_CB_REF": object(),
            "_LOAD_PROGRESS_CB_FN": lambda cb, ud: drain_log.append((cb, ud, ns_unreg["_LOAD_PROGRESS_CB_REF"] is not None)),
        }
        drain_log.clear()
        ast.fix_missing_locations(mut_unreg)
        exec(compile(ast.Module(body=[mut_unreg], type_ignores=[]), "mut_unreg", "exec"), ns_unreg)
        ns_unreg["_unregister_load_progress_cb"]()
        with self.assertRaises(AssertionError):
            self.assertEqual(drain_log, [(None, None, True)])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
