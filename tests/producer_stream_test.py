#!/usr/bin/env python3
"""Contract tests for producer_stream passthrough and zero host stream synchronize() calls (U-C08).

Verifies:
  1. _resolve_producer_stream_ptr maps default stream 0 -> 1 (cudaStreamLegacy), preserves non-zero
     stream handles, falls back cleanly on None/CPU/negative/bool devices, and returns 0 without CUDA.
  2. _open_native_session, QFImageSessionModel._apply_model (including QFQwenImage21Model._denoise_group
     QFStepRefsParams), and QFAVSessionModel._execute_av_group_step pass producer_stream through and
     perform 0 stream.synchronize() calls.
  3. AST-extracted methods running in isolated namespaces without _resolve_producer_stream_ptr fall back
     to 0 without NameError or AttributeError.
"""
import ast
import ctypes
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import types
import unittest

PLUGIN_DIR = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402
PKG_NAME = "qf_native_ps_test"

_COMFY_ROOT = os.environ.get("COMFY_ROOT")
if not _COMFY_ROOT or not (Path(_COMFY_ROOT) / "comfy/model_management.py").is_file():
    print("[SKIP] producer_stream_test: set COMFY_ROOT to the tested host")
    raise SystemExit(77)
if _COMFY_ROOT not in sys.path:
    sys.path.insert(0, _COMFY_ROOT)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import torch  # noqa: E402


def _load_pkg():
    if PKG_NAME in sys.modules:
        return (
            sys.modules[f"{PKG_NAME}.qf_engine"],
            sys.modules[f"{PKG_NAME}.qf_modelpatcher"],
            sys.modules[f"{PKG_NAME}.qf_qwenimage21_modelpatcher"],
        )
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(PLUGIN_DIR)]
    sys.modules[PKG_NAME] = pkg
    loaded = []
    for mod_name in ("qf_capi", "qf_engine", "qf_sol", "qf_modelpatcher", "qf_qwenimage21_modelpatcher"):
        spec = importlib.util.spec_from_file_location(f"{PKG_NAME}.{mod_name}", PLUGIN_DIR / f"{mod_name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        loaded.append(mod)
    return loaded[1], loaded[3], loaded[4]


qfe, qfm, qf_qi = _load_pkg()


class _FakeStream:
    def __init__(self, ptr, sync_log):
        self.cuda_stream = ptr
        self._sync_log = sync_log

    def synchronize(self):
        self._sync_log.append(self.cuda_stream)


class _RecordingLib:
    def __init__(self):
        self.calls = []

    def qf_last_error(self):
        return b""

    def qf_xfm_session_begin(self, _xfm, bpx_p, sess_p):
        self.calls.append(("begin", int(bpx_p._obj.producer_stream)))
        sess_p._obj.value = 0x1010
        return qfe.QF_OK

    def qf_xfm_step(self, _sess, p_p):
        self.calls.append(("step", int(p_p._obj.producer_stream)))
        return qfe.QF_OK

    def qf_xfm_step_refs(self, _sess, rp_p):
        self.calls.append(("step_refs", int(rp_p._obj.base.producer_stream), int(rp_p._obj.num_refs)))
        return qfe.QF_OK

    def qf_xfm_step_av(self, _sess, mp_p):
        self.calls.append(("step_av", int(mp_p._obj.base.producer_stream)))
        return qfe.QF_OK


class _FakeEngine:
    def __init__(self, device_id=0):
        self.lib = _RecordingLib()
        self.xfm = ctypes.c_void_p(0x9001)
        self.current_session = ctypes.c_void_p(0x1010)
        self.device_id = device_id
        self.step_count = 0
        self.sampler_step_count = 0

    def end_session_if_open(self):
        return (False, True)


class _TestImgModel(qfm.QFImageSessionModel):
    _TAG = "IMG"
    _NO_COND_HINT = "missing"
    _REFUSED_HINT = "refused"

    def __init__(self, device, device_id=0):
        self.device = device
        self._qf = _FakeEngine(device_id=device_id)
        self._qf_needs_begin = False
        self._ctx_key_assigner = qfm._CtxKeyAssigner()
        self._num_steps = 4
        self._step_i = 0
        self._sess_denoise = 0
        self._out = None
        self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)


class _TestQi21Model(qf_qi.QFQwenImage21Model):
    def __init__(self, device, device_id=0):
        self.device = device
        self._qf = _FakeEngine(device_id=device_id)
        self._qf_needs_begin = False
        self._ctx_key_assigner = qfm._CtxKeyAssigner()
        self._num_steps = 4
        self._step_i = 0
        self._sess_denoise = 0
        self._out = None
        self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)


class _TestAVModel(qfm.QFAVSessionModel):
    _TAG = "AV"

    def __init__(self, device, device_id=0):
        self.device = device
        self._qf = _FakeEngine(device_id=device_id)
        self._ctx_key_assigner = qfm._CtxKeyAssigner()
        self._num_steps = 4
        self._step_i = 0
        self._sess_denoise = 0


class ProducerStreamTests(unittest.TestCase):
    def setUp(self):
        self._orig_avail = torch.cuda.is_available
        self._orig_cur = torch.cuda.current_stream

    def tearDown(self):
        torch.cuda.is_available = self._orig_avail
        torch.cuda.current_stream = self._orig_cur

    def test_resolve_producer_stream_ptr_branches(self):
        syncs = []
        queried = []

        # 1) CUDA unavailable -> 0 and never queries current_stream
        torch.cuda.is_available = lambda: False
        torch.cuda.current_stream = lambda *a: (_ for _ in ()).throw(AssertionError("should not query"))
        self.assertEqual(qfm._resolve_producer_stream_ptr(torch.device("cuda:0")), 0)
        self.assertEqual(qfm._resolve_producer_stream_ptr(None), 0)

        # 2) Default stream (0) -> legacy sentinel 1
        torch.cuda.is_available = lambda: True

        def fake_cur_zero(*args):
            queried.append(args)
            return _FakeStream(0, syncs)

        torch.cuda.current_stream = fake_cur_zero
        self.assertEqual(qfm._resolve_producer_stream_ptr(torch.device("cuda:1")), 1)
        self.assertEqual(qfm._resolve_producer_stream_ptr(2), 1)
        self.assertEqual(qfm._resolve_producer_stream_ptr(None), 1)
        self.assertEqual(qfm._resolve_producer_stream_ptr(torch.device("cpu")), 1)
        self.assertEqual(qfm._resolve_producer_stream_ptr(False), 1)
        self.assertEqual(qfm._resolve_producer_stream_ptr(-1), 1)
        self.assertEqual(queried, [(torch.device("cuda:1"),), (2,), (), (), (), ()])
        self.assertEqual(syncs, [])

        # 3) Non-zero stream pointer preserved verbatim
        torch.cuda.current_stream = lambda *args: _FakeStream(0xCAFEBABE, syncs)
        self.assertEqual(qfm._resolve_producer_stream_ptr(torch.device("cuda:0")), 0xCAFEBABE)
        self.assertEqual(syncs, [])

    def test_begin_step_refs_and_av_pass_producer_stream_with_zero_sync(self):
        x = torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16)
        ctx = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        ref = torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16)
        vid = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        vout = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        aud = torch.zeros(1, 2, 4, dtype=torch.float32)
        aout = torch.zeros(1, 2, 4, dtype=torch.float32)

        for stream_ptr, expected_ps in ((0, 1), (0xDEAD1234, 0xDEAD1234)):
            with self.subTest(stream_ptr=stream_ptr):
                syncs = []
                torch.cuda.is_available = lambda: True
                torch.cuda.current_stream = lambda *args: _FakeStream(stream_ptr, syncs)

                img = _TestImgModel(torch.device("cuda:0"))
                img._open_native_session("IMG", (1, 2, 4), qfe.QF_DTYPE_BF16, 64, 64, {}, skip_end_if_open=True)
                img._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx)
                self.assertEqual(img._qf.lib.calls, [("begin", expected_ps), ("step", expected_ps)])

                qi = _TestQi21Model(torch.device("cuda:0"))
                qi._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, ref_latents=[ref])
                self.assertEqual(qi._qf.lib.calls, [("step_refs", expected_ps, 1)])

                av = _TestAVModel(torch.device("cuda:0"))
                av._open_native_session("AV", (1, 2, 4), qfe.QF_DTYPE_BF16, 64, 64, {}, skip_end_if_open=True)
                av._execute_av_group_step(
                    vid_in=vid, vid_dims=(1, 2, 4), vid_out=vout,
                    aud_in=aud, aud_dims=(1, 2, 4), aud_out=aout,
                    vi=ctx, sig_i=1.0, step_index=0, ctx_key=1,
                    audio_scale=1.0, ref_active=False, group_i=0,
                )
                self.assertEqual(av._qf.lib.calls, [("begin", expected_ps), ("step_av", expected_ps)])
                self.assertEqual(syncs, [], "must never call stream.synchronize() on host")

    def test_cuda_unavailable_passes_zero_producer_stream(self):
        torch.cuda.is_available = lambda: False
        torch.cuda.current_stream = lambda *args: (_ for _ in ()).throw(AssertionError("must not query stream"))

        x = torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16)
        ctx = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        vid = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        vout = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        aud = torch.zeros(1, 2, 4, dtype=torch.float32)
        aout = torch.zeros(1, 2, 4, dtype=torch.float32)

        img = _TestImgModel(torch.device("cpu"))
        img._open_native_session("IMG", (1, 2, 4), qfe.QF_DTYPE_BF16, 64, 64, {}, skip_end_if_open=True)
        img._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx)
        self.assertEqual(img._qf.lib.calls, [("begin", 0), ("step", 0)])

        av = _TestAVModel(torch.device("cpu"))
        av._execute_av_group_step(
            vid_in=vid, vid_dims=(1, 2, 4), vid_out=vout,
            aud_in=aud, aud_dims=(1, 2, 4), aud_out=aout,
            vi=ctx, sig_i=1.0, step_index=0, ctx_key=1,
            audio_scale=1.0, ref_active=False, group_i=0,
        )
        self.assertEqual(av._qf.lib.calls, [("step_av", 0)])

    def test_ast_extracted_methods_without_helper_in_globals_do_not_raise(self):
        """AST-extracted methods must degrade to producer_stream=0 without NameError/AttributeError."""
        src = read_logical_source(PLUGIN_DIR, "qf_modelpatcher.py")
        tree = ast.parse(src)

        def _extract_method(cls_name, meth_name):
            cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
            meth_node = next(m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == meth_name)
            return ast.Module(body=[meth_node], type_ignores=[])

        ns = {
            "ctypes": ctypes,
            "json": json,
            "torch": torch,
            "qfe": qfe,
            "_cp": types.SimpleNamespace(
                _qf_dtype=qfm._qf_dtype,
                _interrupt_poll_end_session_on_raise=lambda _eng: None,
                _BUSY_BEGIN_RETRY_S=0.0,
                _log=qfm._log,
                _QF_SAMPLING_GEOMETRY=qfm._QF_SAMPLING_GEOMETRY,
                _QF_RUN_ID=qfm._QF_RUN_ID,
                _CAT_KEEP_DEFAULT=qfm._CAT_KEEP_DEFAULT,
                _CAT_KEEP_IMAGE=qfm._CAT_KEEP_IMAGE,
                _STEP_REF_LATENT_NDIM=qfm._STEP_REF_LATENT_NDIM,
                _has_ample_vram_headroom_to_skip_soft_empty=lambda *_a, **_kw: False,
            ),
            "_qf_dtype": qfm._qf_dtype,
            "_interrupt_poll_end_session_on_raise": lambda _eng: None,
            "_BUSY_BEGIN_RETRY_S": 0.0,
            "time": types.SimpleNamespace(sleep=lambda _s: None, monotonic=lambda: 0.0),
        }
        for cls_name, meth_name in (
            ("QFSessionModelMixin", "_open_native_session"),
            ("QFSessionModelMixin", "_call_denoise_step"),
            ("QFSessionModelMixin", "_call_denoise_step_av"),
            ("QFImageSessionModel", "_apply_model"),
            ("QFAVSessionModel", "_execute_av_group_step"),
        ):
            exec(compile(ast.fix_missing_locations(_extract_method(cls_name, meth_name)), "<ast>", "exec"), ns)

        self.assertNotIn("_resolve_producer_stream_ptr", ns)

        class _Iso:
            _TAG = "ISO"
            _NO_COND_HINT = "missing"
            _REFUSED_HINT = "refused"

            def __init__(self):
                self.device = torch.device("cpu")
                self._qf = _FakeEngine()
                self._qf_needs_begin = False
                self._ctx_key_assigner = qfm._CtxKeyAssigner()
                self._num_steps = 4
                self._step_i = 0
                self._sess_denoise = 0
                self._out = None
                self.model_sampling = types.SimpleNamespace(calculate_denoised=lambda s, o, x: o)

            _ensure_scratch = qfm.QFSessionModelMixin._ensure_scratch
            _clear_schedule_cache = qfm.QFSessionModelMixin._clear_schedule_cache
            _clear_pending_cfg_state = qfm.QFSessionModelMixin._clear_pending_cfg_state
            _recover_after_error = qfm.QFSessionModelMixin._recover_after_error
            _validate_latent_geometry = qfm.QFImageSessionModel._validate_latent_geometry
            _cached_cpu_schedule = qfm.QFSessionModelMixin._cached_cpu_schedule
            _extract_sigma_values = staticmethod(qfm.QFSessionModelMixin._extract_sigma_values)
            _sigma_step_index = qfm.QFSessionModelMixin._sigma_step_index
            _denoise_group = qfm.QFImageSessionModel._denoise_group
            _parallel_strategy = qfm.QFSessionModelMixin._parallel_strategy
            _parallel_devices = qfm.QFSessionModelMixin._parallel_devices
            _can_cfg_parallel_b2 = qfm.QFSessionModelMixin._can_cfg_parallel_b2
            _engine_supports_cfg_context_pairs = qfm.QFSessionModelMixin._engine_supports_cfg_context_pairs
            _dispatch_cfg_parallel_b2 = qfm.QFSessionModelMixin._dispatch_cfg_parallel_b2
            _resolve_batch_chunk_mapping = staticmethod(qfm.QFSessionModelMixin._resolve_batch_chunk_mapping)
            _resolve_item_ctx_key = staticmethod(qfm.QFSessionModelMixin._resolve_item_ctx_key)
            _slice_ctx_row = staticmethod(qfm.QFSessionModelMixin._slice_ctx_row)

        _Iso._open_native_session = ns["_open_native_session"]
        _Iso._call_denoise_step = ns["_call_denoise_step"]
        _Iso._call_denoise_step_av = ns["_call_denoise_step_av"]
        _Iso._apply_model = ns["_apply_model"]
        _Iso._execute_av_group_step = ns["_execute_av_group_step"]

        iso = _Iso()
        x = torch.zeros(1, 4, 2, 2, dtype=torch.bfloat16)
        ctx = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        vid = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        vout = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        aud = torch.zeros(1, 2, 4, dtype=torch.float32)
        aout = torch.zeros(1, 2, 4, dtype=torch.float32)

        iso._open_native_session("ISO", (1, 2, 4), qfe.QF_DTYPE_BF16, 64, 64, {}, skip_end_if_open=True)
        iso._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx)
        iso._execute_av_group_step(
            vid_in=vid, vid_dims=(1, 2, 4), vid_out=vout,
            aud_in=aud, aud_dims=(1, 2, 4), aud_out=aout,
            vi=ctx, sig_i=1.0, step_index=0, ctx_key=1,
            audio_scale=1.0, ref_active=False, group_i=0,
        )
        self.assertEqual(iso._qf.lib.calls, [("begin", 0), ("step", 0), ("step_av", 0)])

    def test_input_tensor_cuda_device_takes_priority_over_self_device(self):
        class _CudaStubTensor:
            def __init__(self, shape, dtype, device, ptr):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = device
                self._ptr = ptr

            def dim(self):
                return len(self.shape)

            def numel(self):
                return math.prod(self.shape)

            def element_size(self):
                return 2 if self.dtype in (torch.bfloat16, torch.float16) else 4

            def data_ptr(self):
                return self._ptr

            def __getitem__(self, _idx):
                return self

            def contiguous(self):
                return self

            def float(self):
                return self

        for model_dev in (torch.device("cuda:0"), torch.device("cpu")):
            with self.subTest(model_dev=str(model_dev)):
                syncs = []
                queried = []
                torch.cuda.is_available = lambda: True

                def fake_cur(dev=None):
                    queried.append(dev)
                    ptr = 0xBEEF0001 if dev == torch.device("cuda:1") else 0xBEEF0002
                    return _FakeStream(ptr, syncs)

                torch.cuda.current_stream = fake_cur

                img = _TestImgModel(model_dev, device_id=3)
                dev_img = torch.device("cuda:1")
                x_stub = _CudaStubTensor((1, 4, 2, 2), torch.bfloat16, dev_img, 0x3000)
                ctx_stub = _CudaStubTensor((1, 2, 4), torch.bfloat16, dev_img, 0x4000)
                img._out = _CudaStubTensor((1, 4, 2, 2), torch.bfloat16, dev_img, 0x5000)
                img._apply_model(x_stub, torch.tensor([1.0]), c_crossattn=ctx_stub)
                self.assertEqual(queried, [torch.device("cuda:1")])
                self.assertEqual(img._qf.lib.calls, [("step", 0xBEEF0001)])

                queried.clear()
                av = _TestAVModel(model_dev, device_id=3)
                vid_stub = _CudaStubTensor((1, 2, 4), torch.bfloat16, torch.device("cuda:2"), 0x6000)
                vout = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
                aud = torch.zeros(1, 2, 4, dtype=torch.float32)
                aout = torch.zeros(1, 2, 4, dtype=torch.float32)
                vi = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
                av._execute_av_group_step(
                    vid_in=vid_stub, vid_dims=(1, 2, 4), vid_out=vout,
                    aud_in=aud, aud_dims=(1, 2, 4), aud_out=aout,
                    vi=vi, sig_i=1.0, step_index=0, ctx_key=1,
                    audio_scale=1.0, ref_active=False, group_i=0,
                )
                self.assertEqual(queried, [torch.device("cuda:2")])
                self.assertEqual(av._qf.lib.calls, [("step_av", 0xBEEF0002)])
                self.assertEqual(syncs, [])

    def test_vsr_common_cuda_stream_ptr_sentinel_color_fix_and_seedvr2_encode(self):
        pkg_mods = {}
        for mod_name in ("qf_capi", "qf_file_hints", "qf_engine", "qf_multigpu", "qf_vsr_common"):
            spec = importlib.util.spec_from_file_location(f"{PKG_NAME}.{mod_name}", PLUGIN_DIR / f"{mod_name}.py")
            m = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = m
            spec.loader.exec_module(m)
            pkg_mods[mod_name] = m
        capi = pkg_mods["qf_capi"]
        vsr = pkg_mods["qf_vsr_common"]

        torch.cuda.is_available = lambda: True
        torch.cuda.current_stream = lambda _d=None: _FakeStream(0, [])
        self.assertEqual(vsr._cuda_stream_ptr(torch.device("cuda:0"), torch), 1)
        torch.cuda.current_stream = lambda _d=None: _FakeStream(0xABCDEF01, [])
        self.assertEqual(vsr._cuda_stream_ptr(torch.device("cuda:0"), torch), 0xABCDEF01)
        torch.cuda.is_available = lambda: False
        self.assertEqual(vsr._cuda_stream_ptr(torch.device("cuda:0"), torch), 0)
        self.assertEqual(vsr._cuda_stream_ptr(torch.device("cpu"), torch), 0)

        captured_cf = []
        captured_enc = []

        class _ColorEncLib:
            def qf_version(self):
                return b"0.0.28"

            def qf_default_step_vsr_params(self):
                return vsr.QFStepVsrParams(struct_size=ctypes.sizeof(vsr.QFStepVsrParams))

            def qf_default_vae_decode_cond_params(self):
                return vsr.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(vsr.QFVaeDecodeCondParams))

            def qf_default_upscale_tile_plan_params(self):
                return vsr.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(vsr.QFUpscaleTilePlanParams))

            def qf_default_vsr_color_fix_params(self):
                return vsr.QFVsrColorFixParams(struct_size=ctypes.sizeof(vsr.QFVsrColorFixParams))

            def qf_vsr_color_fix(self, p_ptr):
                captured_cf.append(int(p_ptr._obj.producer_stream or 0))
                return capi.QF_OK

            def qf_default_vae_encode_params(self):
                return capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFVaeEncodeParams))

            def qf_vae_encode(self, _v, ep_ptr):
                captured_enc.append(int(ep_ptr._obj.producer_stream or 0))
                return capi.QF_OK

            def qf_vae_decode(self, _v, _d):
                return capi.QF_OK

            def qf_vae_decode_cond(self, _v, _d):
                return capi.QF_OK

            def qf_xfm_step_vsr(self, _s, _p):
                return capi.QF_OK

            def qf_upscale_plan_tiles(self, _p):
                return capi.QF_OK

        fake_lib = _ColorEncLib()
        src = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        ref = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        vsr.apply_vsr_color_fix_streaming(
            src,
            ref,
            mode="wavelet",
            lib=fake_lib,
            vae_ctx=ctypes.c_void_p(0x1111),
            torch_mod=torch,
        )
        self.assertEqual(captured_cf, [0])

        class _FakeCudaBuf:
            def __init__(self, t, dev):
                self._t = t
                self.shape = t.shape
                self.ndim = t.ndim
                self.dtype = t.dtype
                self.device = dev

            def __getitem__(self, item):
                sub = self._t[item]
                return _FakeCudaBuf(sub, self.device)

            def __setitem__(self, item, val):
                self._t[item] = val._t if isinstance(val, _FakeCudaBuf) else val

            def clone(self):
                return _FakeCudaBuf(self._t.clone(), self.device)

            def contiguous(self):
                return self

            def data_ptr(self):
                return int(self._t.data_ptr())

            def numel(self):
                return int(self._t.numel())

            def element_size(self):
                return int(self._t.element_size())

            def to(self, *a, **kw):
                return self

        class _FakeVaeForEnc:
            def __init__(self):
                self.vae = ctypes.c_void_p(0x2222)

            def new_encode_params(self):
                return capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFVaeEncodeParams))

            def query_encode_output_shape(self, _ep):
                return (1, 16, 1, 4, 4), 16 * 16 * 2

            def encode(self, ep):
                captured_enc.append(int(ep.producer_stream or 0))

        class _CudaTorchShim:
            Tensor = _FakeCudaBuf
            float32 = torch.float32
            float16 = torch.float16
            bfloat16 = torch.bfloat16

            class cuda:
                @staticmethod
                def is_available():
                    return True

                @staticmethod
                def current_stream(_d):
                    return _FakeStream(0, [])

            @staticmethod
            def zeros_like(buf):
                return _FakeCudaBuf(torch.zeros_like(buf._t), buf.device)

            @staticmethod
            def empty(shape, dtype=None, device=None):
                return _FakeCudaBuf(torch.zeros(shape, dtype=dtype), device)

            @staticmethod
            def ones(shape, dtype=None, device=None):
                return _FakeCudaBuf(torch.ones(shape, dtype=dtype), device)

            @staticmethod
            def cat(tensors, dim=0):
                return tensors[0]

            class nn:
                class functional:
                    @staticmethod
                    def interpolate(x, **_kw):
                        return x

        cuda_dev = types.SimpleNamespace(type="cuda", index=0)
        tile_fake = _FakeCudaBuf(torch.zeros((1, 8, 8, 3), dtype=torch.bfloat16), cuda_dev)
        # Exercise color_fix with fake CUDA buffer -> default stream 0 -> sentinel 1
        vsr.apply_vsr_color_fix_streaming(
            tile_fake,
            tile_fake,
            mode="wavelet",
            lib=fake_lib,
            vae_ctx=ctypes.c_void_p(0x1111),
            torch_mod=_CudaTorchShim,
        )
        self.assertEqual(captured_cf[-1], 1)

        lq_bcthw_fake = _FakeCudaBuf(torch.zeros((1, 3, 1, 8, 8), dtype=torch.bfloat16), cuda_dev)
        orig_resize = vsr._resize_bcthw_video
        vsr._resize_bcthw_video = lambda *a, **k: _FakeCudaBuf(torch.zeros((1, 3, 1, 16, 16), dtype=torch.bfloat16), cuda_dev)
        try:
            vsr._encode_seedvr2_cond_17ch(
                fake_lib,
                vae_ctx=_FakeVaeForEnc(),
                lq_bcthw=lq_bcthw_fake,
                out_h=16,
                out_w=16,
                c_lat=16,
                t_lat=1,
                h_lat=4,
                w_lat=4,
                qf_dtype=capi.QF_DTYPE_BF16,
                act_dtype=torch.bfloat16,
                step_device=cuda_dev,
                cond_latent=None,
                torch_mod=_CudaTorchShim,
            )
        finally:
            vsr._resize_bcthw_video = orig_resize
        self.assertEqual(captured_enc, [1])

    def test_fast_clip_cuda_stream_native_sentinel_and_cpu_none(self):
        from types import SimpleNamespace as _NS
        pkg_mods = {}
        for mod_name in ("qf_capi", "qf_file_hints", "qf_engine", "qf_fast_clip"):
            spec = importlib.util.spec_from_file_location(f"{PKG_NAME}.{mod_name}", PLUGIN_DIR / f"{mod_name}.py")
            m = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = m
            spec.loader.exec_module(m)
            pkg_mods[mod_name] = m
        capi = pkg_mods["qf_capi"]
        fclip = pkg_mods["qf_fast_clip"]
        captured_streams = []

        class _ClipStreamLib:
            def qf_clip_encode(self, _h, ep_ptr):
                ep = ep_ptr._obj
                captured_streams.append(int(ep.stream_native) if ep.stream_native is not None else None)
                fill = torch.zeros((int(ep.batch_size), int(ep.seq_len), 16), dtype=torch.bfloat16)
                ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
                return capi.QF_OK

            def qf_clip_destroy(self, _h):
                return capi.QF_OK

        info = capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(capi.QFClipInfo)
        info.hidden_size = 16
        info.num_layers = 2
        info.act_dtype = capi.QF_DTYPE_BF16
        holder = fclip._FastClipHandleHolder(
            lib=_ClipStreamLib(),
            clip_handle=0xCAFE9901,
            info=info,
            device_id=0,
            unload_after_encode=False,
        )

        class _OutBuf:
            def __init__(self, t, dev):
                self._t = t
                self.shape = t.shape
                self.ndim = t.ndim
                self.dtype = t.dtype
                self.device = dev

            def data_ptr(self):
                return int(self._t.data_ptr())

            def numel(self):
                return int(self._t.numel())

            def element_size(self):
                return int(self._t.element_size())

            def to(self, *a, **kw):
                dev = kw.get("device")
                if isinstance(dev, _NS):
                    kw = dict(kw)
                    kw.pop("device", None)
                return self._t.to(*a, **kw)

        class _ClipCudaShim:
            int32 = torch.int32
            uint8 = torch.uint8
            bfloat16 = torch.bfloat16
            float16 = torch.float16
            float32 = torch.float32
            raw_ptr = 0

            class cuda:
                @staticmethod
                def current_stream(_d):
                    return _FakeStream(_ClipCudaShim.raw_ptr, [])

            @staticmethod
            def empty(shape, dtype=None, device=None):
                return _OutBuf(torch.zeros(shape, dtype=dtype), device)

        cuda_dev = _NS(type="cuda", index=0)
        ids = torch.ones((1, 4), dtype=torch.int32)
        for raw_ptr, expected in ((0, 1), (0xCAFE1234, 0xCAFE1234)):
            _ClipCudaShim.raw_ptr = raw_ptr
            holder.encode(
                input_ids_host=ids,
                execution_device=cuda_dev,
                torch_mod=_ClipCudaShim,
            )
            self.assertEqual(captured_streams[-1], expected)

        holder.encode(input_ids_host=ids, execution_device=torch.device("cpu"), torch_mod=torch)
        self.assertIsNone(captured_streams[-1])
        holder.close()


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
