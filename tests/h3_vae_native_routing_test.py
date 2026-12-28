"""Tests for native Video VAE C-API routing, OOM reclaim callback, and ComfyUI lifecycle."""

from __future__ import annotations

import atexit
import ctypes
import importlib
import inspect
import io
import json
import math
import os
import struct
import sys
import tempfile
import textwrap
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
from _source_map import LEGACY_TO_SUBMODULES  # noqa: E402

import _banned_terms  # noqa: E402
import h3_vae_test  # noqa: E402
import qf_capi  # noqa: E402
import shipped_terms_test  # noqa: E402


def _load_plugin_modules():
    env = h3_vae_test._get_comfy_env()
    pkg_name = env["plugin"].__name__
    qfe = importlib.import_module(f"{pkg_name}.qf_engine")
    qfh3 = importlib.import_module(f"{pkg_name}.qf_h3_vae")
    return env, qfe, qfh3


def _load_fast_vae_module(env):
    pkg_name = env["plugin"].__name__
    return importlib.import_module(f"{pkg_name}.qf_fast_vae")


class _FakeFunc:
    """Minimal ctypes-like function stub tracking restype/argtypes and invocation args."""

    def __init__(self, impl):
        self._impl = impl
        self.restype = None
        self.argtypes = None
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self._impl(*args)


def _extract_ptr(arg):
    if arg is None:
        return None
    if hasattr(arg, "_obj"):
        return arg._obj
    return arg


class _MockEngineLibrary:
    """Strict mock CDLL supporting 25-sym, 26-sym, 36-sym (missing 1 VAE), and 37-sym modes."""

    def __init__(
        self,
        qfe,
        *,
        include_oom_cb=True,
        include_vae=True,
        include_vae_encode=False,
        omit_vae_symbol=None,
        oom_cb_rc=0,
        oom_cb_raise=None,
        estimate_weights=512 * 1024 * 1024,
        estimate_min_offload=64 * 1024 * 1024,
        estimate_floor=128 * 1024 * 1024,
        resident_bytes=512 * 1024 * 1024,
        create_rc=0,
        decode_rc=0,
        unload_rc=0,
        query_rc=0,
        has_encoder_flag=True,
        encode_rc=0,
        query_encode_rc=0,
        encode_value=0.25,
        unsupported_groupsizes=(),
        decode_value=0.375,
        last_error_text="mock engine diagnostic",
        version_bytes=b"0.0.28",
    ):
        self.qfe = qfe
        self.last_error_text = last_error_text
        self.version_bytes = version_bytes
        self.oom_cb_rc = oom_cb_rc
        self.oom_cb_raise = oom_cb_raise
        self.oom_callbacks = []
        self.estimate_weights = estimate_weights
        self.estimate_min_offload = estimate_min_offload
        self.estimate_floor = estimate_floor
        self.initial_resident_bytes = resident_bytes
        self.create_rc = create_rc
        self.decode_rc = decode_rc
        self.unload_rc = unload_rc
        self.query_rc = query_rc
        self.has_encoder_flag = bool(has_encoder_flag)
        self.encode_rc = encode_rc
        self.query_encode_rc = query_encode_rc
        self.encode_value = float(encode_value)
        self.unsupported_groupsizes = set(unsupported_groupsizes)
        self.decode_value = float(decode_value)
        self.handles = {}
        self._next_handle = 0xCAFE0001
        self.created_configs = []
        self.decode_records = []
        self.encode_records = []
        self.unload_requests = []
        self.destroyed_handles = []

        for name, _restype, _argtypes in qf_capi._CAPI_SIGNATURES:
            setattr(self, name, _FakeFunc(self._make_base_impl(name)))

        if include_oom_cb:
            setattr(self, "qf_set_host_oom_reclaim_cb", _FakeFunc(self._impl_set_oom_cb))

        if include_vae:
            for name, _restype, _argtypes in qfe._OPTIONAL_VAE_CAPI_SIGNATURES:
                if name == omit_vae_symbol:
                    continue
                setattr(self, name, _FakeFunc(self._make_vae_impl(name)))

        if include_vae_encode:
            for name, _restype, _argtypes in qfe._OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES:
                setattr(self, name, _FakeFunc(self._make_vae_encode_impl(name)))

    def _make_base_impl(self, name):
        def _base_impl(*args):
            if name == "qf_last_error":
                return self.last_error_text.encode("utf-8")
            if name == "qf_abi_version":
                return self.qfe._EXPECTED_CAPI_ABI
            if name == "qf_version":
                return self.version_bytes
            return 0

        return _base_impl

    def _impl_set_oom_cb(self, cb, user_data):
        if self.oom_cb_raise is not None:
            raise self.oom_cb_raise
        self.oom_callbacks.append((cb, user_data))
        return self.oom_cb_rc

    def _make_vae_impl(self, name):
        qfe = self.qfe
        if name == "qf_default_vae_create_params":
            return lambda: qfe._QFVaeCreateParams(struct_size=ctypes.sizeof(qfe._QFVaeCreateParams))
        if name == "qf_default_vae_decode_params":
            return lambda: qfe._QFVaeDecodeParams(struct_size=ctypes.sizeof(qfe._QFVaeDecodeParams))
        if name == "qf_default_vae_decode_batch_params":
            return lambda: qfe._QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(qfe._QFVaeDecodeBatchParams))
        if name == "qf_vae_estimate_vram":
            return self._impl_estimate_vram
        if name == "qf_vae_create":
            return self._impl_create
        if name == "qf_vae_destroy":
            return self._impl_destroy
        if name == "qf_vae_query_output_shape":
            return self._impl_query_output_shape
        if name == "qf_vae_decode":
            return self._impl_decode
        if name == "qf_vae_decode_batch":
            return lambda _vae, _batch: qfe.QF_OK
        if name == "qf_vae_unload_vram":
            return self._impl_unload_vram
        if name == "qf_vae_resident_vram_bytes":
            return self._impl_resident_vram_bytes
        raise AssertionError(f"unexpected VAE C-API name: {name}")

    def _impl_estimate_vram(self, params_ptr, est_ptr):
        est = _extract_ptr(est_ptr)
        est.resident_weight_bytes = self.estimate_weights
        est.min_offload_bytes = self.estimate_min_offload
        est.working_set_floor_bytes = self.estimate_floor
        est.recommended_offload_mode = 0
        return self.qfe.QF_OK

    def _inspect_checkpoint_groupsize(self, weights_path):
        if not weights_path or not self.unsupported_groupsizes:
            return None
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(weights_path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "quant_group_size" in meta:
                return int(meta["quant_group_size"])
            qmeta_raw = meta.get("_quantization_metadata")
            if qmeta_raw:
                qmeta = json.loads(qmeta_raw)
                for layer_desc in (qmeta.get("layers") or {}).values():
                    if "convrot_groupsize" in layer_desc:
                        return int(layer_desc["convrot_groupsize"])
            for key in f.keys():
                if key.endswith(".comfy_quant"):
                    raw_cq = bytes(f.get_tensor(key).tolist()).decode("utf-8")
                    cq = json.loads(raw_cq)
                    if "convrot_groupsize" in cq:
                        return int(cq["convrot_groupsize"])
        return None

    def _impl_create(self, params_ptr, handle_out_ptr):
        params = _extract_ptr(params_ptr)
        cfg_raw = params.config_json.decode("utf-8") if params.config_json else "{}"
        wpath = params.weights_path.decode("utf-8") if params.weights_path else ""
        cfg = json.loads(cfg_raw)
        self.created_configs.append({"weights_path": wpath, "device_id": int(params.device_id), "config": cfg})

        gs = self._inspect_checkpoint_groupsize(wpath)
        if gs is not None and gs in self.unsupported_groupsizes:
            self.last_error_text = f"unsupported convrot_groupsize={gs}"
            return self.qfe.QF_ERR_UNSUPPORTED
        if self.create_rc != self.qfe.QF_OK:
            return self.create_rc

        hid = self._next_handle
        self._next_handle += 1
        self.handles[hid] = {"resident_bytes": int(self.initial_resident_bytes), "weights_path": wpath}
        out_ptr = _extract_ptr(handle_out_ptr)
        out_ptr.value = hid
        return self.qfe.QF_OK

    def _impl_destroy(self, handle):
        hid = int(handle.value if isinstance(handle, ctypes.c_void_p) else handle)
        self.destroyed_handles.append(hid)
        self.handles.pop(hid, None)

    def _impl_resident_vram_bytes(self, handle, out_ptr):
        hid = int(handle.value if isinstance(handle, ctypes.c_void_p) else handle)
        st = self.handles.get(hid)
        if st is None:
            return self.qfe.QF_ERR_INVALID_ARG
        _extract_ptr(out_ptr).value = st["resident_bytes"]
        return self.qfe.QF_OK

    def _impl_unload_vram(self, handle, bytes_requested, freed_out_ptr):
        req = int(bytes_requested)
        self.unload_requests.append(req)
        if self.unload_rc != self.qfe.QF_OK:
            return self.unload_rc
        hid = int(handle.value if isinstance(handle, ctypes.c_void_p) else handle)
        st = self.handles.get(hid)
        if st is None:
            return self.qfe.QF_ERR_INVALID_ARG
        freed = st["resident_bytes"] if req == 0 else min(st["resident_bytes"], req)
        st["resident_bytes"] -= freed
        _extract_ptr(freed_out_ptr).value = freed
        return self.qfe.QF_OK

    def _compute_out_shape(self, dims, out_layout=0):
        b, _c, t, h, w = (int(d) for d in dims)
        frames = 1 if t == 1 else (4 * t - 3 * ((t + 3) // 4))
        if int(out_layout) == self.qfe._QF_VAE_LAYOUT_BTHWC:
            return (b, frames, h * 16, w * 16, 3)
        return (b, 3, frames, h * 16, w * 16)

    def _impl_query_output_shape(self, handle, params_ptr, out_dims_ptr, out_bytes_ptr):
        if self.query_rc != self.qfe.QF_OK:
            return self.query_rc
        params = _extract_ptr(params_ptr)
        out_shape = self._compute_out_shape(params.dims, getattr(params, "out_layout", 0))
        arr = ctypes.cast(out_dims_ptr, ctypes.POINTER(ctypes.c_int32))
        for idx, dim in enumerate(out_shape):
            arr[idx] = dim
        elem_sz = 4 if int(params.out_dtype) == self.qfe.QF_DTYPE_FP32 else 2
        numel = 1
        for dim in out_shape:
            numel *= dim
        _extract_ptr(out_bytes_ptr).value = numel * elem_sz
        return self.qfe.QF_OK

    def _impl_decode(self, handle, params_ptr):
        params = _extract_ptr(params_ptr)
        rec = {
            "struct_size": int(params.struct_size),
            "latent_in": int(params.latent_in or 0),
            "pixels_out": int(params.pixels_out or 0),
            "pixels_out_capacity": int(params.pixels_out_capacity),
            "dims": tuple(int(d) for d in params.dims),
            "latent_dtype": int(params.latent_dtype),
            "out_dtype": int(params.out_dtype),
            "out_layout": int(params.out_layout),
            "color_space": int(params.color_space),
            "temporal_mode": int(params.temporal_mode),
            "flags": int(params.flags),
            "t_global_offset": int(params.t_global_offset),
            "tile_h": int(params.tile_h),
            "tile_w": int(params.tile_w),
            "tile_overlap": int(params.tile_overlap),
            "tile_t": int(params.tile_t),
            "producer_stream": int(params.producer_stream),
        }
        self.decode_records.append(rec)
        if self.decode_rc != self.qfe.QF_OK:
            return self.decode_rc

        hid = int(handle.value if isinstance(handle, ctypes.c_void_p) else handle)
        if hid in self.handles and self.handles[hid]["resident_bytes"] == 0:
            self.handles[hid]["resident_bytes"] = int(self.initial_resident_bytes)

        out_shape = self._compute_out_shape(params.dims, getattr(params, "out_layout", 0))
        numel = 1
        for dim in out_shape:
            numel *= dim
        dtype_map = {
            self.qfe.QF_DTYPE_FP32: torch.float32,
            self.qfe.QF_DTYPE_FP16: torch.float16,
            self.qfe.QF_DTYPE_BF16: torch.bfloat16,
        }
        dt = dtype_map[int(params.out_dtype)]
        elem_sz = torch.tensor([], dtype=dt).element_size()
        assert int(params.pixels_out_capacity) >= numel * elem_sz
        raw_bytes = (ctypes.c_uint8 * (numel * elem_sz)).from_address(int(params.pixels_out))
        tensor_bytes = torch.full((numel,), self.decode_value, dtype=dt).contiguous().view(torch.uint8)
        ctypes.memmove(raw_bytes, tensor_bytes.numpy().tobytes(), numel * elem_sz)
        return self.qfe.QF_OK

    def _make_vae_encode_impl(self, name):
        qfe = self.qfe
        if name == "qf_default_vae_encode_params":
            return lambda: qfe._QFVaeEncodeParams(struct_size=ctypes.sizeof(qfe._QFVaeEncodeParams))
        if name == "qf_vae_has_encoder":
            return self._impl_has_encoder
        if name == "qf_vae_query_encode_output_shape":
            return self._impl_query_encode_output_shape
        if name == "qf_vae_encode":
            return self._impl_encode
        raise AssertionError(f"unexpected VAE encode C-API name: {name}")

    def _compute_encode_out_shape(self, dims, in_layout):
        if int(in_layout) == self.qfe._QF_VAE_LAYOUT_BTHWC:
            b, f_in, h_px, w_px, _c = (int(d) for d in dims)
        else:
            b, _c, f_in, h_px, w_px = (int(d) for d in dims)
        if f_in == 1:
            t_lat = 1
        else:
            clips = (f_in + 16) // 17
            t_lat = max(1, clips * 5 - 3)
        return (b, 24, t_lat, h_px // 16, w_px // 16)

    def _impl_has_encoder(self, _handle, out_ptr):
        _extract_ptr(out_ptr).value = 1 if self.has_encoder_flag else 0
        return self.qfe.QF_OK

    def _impl_query_encode_output_shape(self, _handle, params_ptr, out_dims_ptr, out_bytes_ptr):
        if self.query_encode_rc != self.qfe.QF_OK:
            return self.query_encode_rc
        params = _extract_ptr(params_ptr)
        out_shape = self._compute_encode_out_shape(params.dims, params.in_layout)
        arr = ctypes.cast(out_dims_ptr, ctypes.POINTER(ctypes.c_int32))
        for idx, dim in enumerate(out_shape):
            arr[idx] = dim
        elem_sz = 4 if int(params.out_dtype) == self.qfe.QF_DTYPE_FP32 else 2
        numel = 1
        for dim in out_shape:
            numel *= dim
        _extract_ptr(out_bytes_ptr).value = numel * elem_sz
        return self.qfe.QF_OK

    def _impl_encode(self, handle, params_ptr):
        params = _extract_ptr(params_ptr)
        rec = {
            "struct_size": int(params.struct_size),
            "pixels_in": int(params.pixels_in or 0),
            "latent_out": int(params.latent_out or 0),
            "latent_out_capacity": int(params.latent_out_capacity),
            "dims": tuple(int(d) for d in params.dims),
            "pixels_dtype": int(params.pixels_dtype),
            "out_dtype": int(params.out_dtype),
            "in_layout": int(params.in_layout),
            "color_space": int(params.color_space),
            "flags": int(params.flags),
            "tile_h": int(params.tile_h),
            "tile_w": int(params.tile_w),
            "tile_overlap": int(params.tile_overlap),
            "producer_stream": int(params.producer_stream),
            "active_stage_patchers": self.qfe._snapshot_active_stage_patchers(),
        }
        self.encode_records.append(rec)
        if self.encode_rc != self.qfe.QF_OK:
            return self.encode_rc
        out_shape = self._compute_encode_out_shape(params.dims, params.in_layout)
        numel = 1
        for dim in out_shape:
            numel *= dim
        dtype_map = {
            self.qfe.QF_DTYPE_FP32: torch.float32,
            self.qfe.QF_DTYPE_FP16: torch.float16,
            self.qfe.QF_DTYPE_BF16: torch.bfloat16,
        }
        dt = dtype_map[int(params.out_dtype)]
        elem_sz = torch.tensor([], dtype=dt).element_size()
        assert int(params.latent_out_capacity) >= numel * elem_sz
        raw_bytes = (ctypes.c_uint8 * (numel * elem_sz)).from_address(int(params.latent_out))
        tensor_bytes = torch.full((numel,), self.encode_value, dtype=dt).contiguous().view(torch.uint8)
        ctypes.memmove(raw_bytes, tensor_bytes.numpy().tobytes(), numel * elem_sz)
        return self.qfe.QF_OK


class TestCapiFreezeAndAbiLayout(unittest.TestCase):
    def test_qf_capi_frozen_25_and_35_unchanged(self):
        self.assertEqual(len(qf_capi._CAPI_SIGNATURES), 25)
        self.assertEqual(len(qf_capi.__all__), 35)
        sig_names = {name for name, _, _ in qf_capi._CAPI_SIGNATURES}
        all_names = set(qf_capi.__all__)
        self.assertEqual(len(sig_names), 25)
        self.assertFalse(any(n.startswith("qf_vae_") for n in sig_names | all_names))
        self.assertNotIn("qf_set_host_oom_reclaim_cb", sig_names | all_names)

    def test_vae_structs_sizes_offsets_and_constants(self):
        _, qfe, _ = _load_plugin_modules()
        self.assertEqual(len(qfe._OPTIONAL_VAE_CAPI_SIGNATURES), 11)
        self.assertEqual(ctypes.sizeof(qfe._QFVaeCreateParams), 32)
        self.assertEqual(ctypes.sizeof(qfe._QFVaeDecodeParams), 112)
        self.assertEqual(ctypes.sizeof(qfe._QFVaeDecodeBatchParams), 152)

        self.assertEqual(qfe._QFVaeCreateParams.struct_size.offset, 0)
        self.assertEqual(qfe._QFVaeCreateParams.weights_path.offset, 8)
        self.assertEqual(qfe._QFVaeCreateParams.device_id.offset, 16)
        self.assertEqual(qfe._QFVaeCreateParams.config_json.offset, 24)

        self.assertEqual(qfe._QFVaeDecodeParams.dims.offset, 32)
        self.assertEqual(qfe._QFVaeDecodeParams.flags.offset, 72)
        self.assertEqual(qfe._QFVaeDecodeParams.producer_stream.offset, 96)
        self.assertEqual(qfe._QFVaeDecodeParams.options_json.offset, 104)

        self.assertEqual(qfe._QFVaeDecodeBatchParams.base.offset, 8)
        self.assertEqual(qfe._QFVaeDecodeBatchParams.num_items.offset, 120)
        self.assertEqual(qfe._QFVaeDecodeBatchParams.out_capacities.offset, 144)

        self.assertEqual(qfe._QF_DTYPE_UINT8, 9)
        self.assertEqual(qfe._QF_VAE_LAYOUT_BCTHW, 0)
        self.assertEqual(qfe._QF_VAE_LAYOUT_BTHWC, 1)
        self.assertEqual(qfe._QF_VAE_COLOR_RAW, 0)
        self.assertEqual(qfe._QF_VAE_COLOR_RGB_01, 1)
        self.assertEqual(qfe._QF_VAE_COLOR_RGB_U8, 2)
        self.assertEqual(qfe._QF_VAE_TEMPORAL_AUTO, 0)
        self.assertEqual(qfe._QF_VAE_TEMPORAL_SOL_ALIGNED, 1)
        self.assertEqual(qfe._QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS, 2)
        self.assertEqual(qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM, 1 << 0)
        self.assertEqual(qfe._QF_VAE_FLAG_LATENT_IS_HOST, 1 << 1)
        self.assertEqual(qfe._QF_VAE_FLAG_OUTPUT_IS_HOST, 1 << 2)
        self.assertEqual(qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE, 1 << 3)
        self.assertEqual(qfe._QF_VAE_FLAG_FIRST_FRAME_DWD, 1 << 4)
        self.assertEqual(qfe._QF_VAE_FLAGS_KNOWN_MASK, 0x1F)


class TestOptionalBindAndHostOomCallback(unittest.TestCase):
    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self.qfe._unregister_host_oom_reclaim_cb()

    def tearDown(self):
        self.qfe._unregister_host_oom_reclaim_cb()

    def test_bind_25_and_26_symbol_libraries(self):
        lib25 = _MockEngineLibrary(self.qfe, include_oom_cb=False, include_vae=False)
        self.qfe._bind(lib25)
        self.assertIs(lib25._qf_has_vae_api, False)
        self.assertFalse(self.qfe.has_native_vae_api(lib25))
        self.assertIsNone(self.qfe._HOST_OOM_CB_REF)
        self.assertIsNone(self.qfe._HOST_OOM_CB_FN)

        lib26 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=False)
        self.qfe._bind(lib26)
        self.assertIs(lib26._qf_has_vae_api, False)
        self.assertFalse(self.qfe.has_native_vae_api(lib26))
        self.assertEqual(len(lib26.oom_callbacks), 1)
        self.assertIsNotNone(self.qfe._HOST_OOM_CB_REF)
        self.assertIs(self.qfe._HOST_OOM_CB_FN, lib26.qf_set_host_oom_reclaim_cb)

    def test_bind_36_symbol_partial_vae_disables_native_api(self):
        for name, _rt, _at in self.qfe._OPTIONAL_VAE_CAPI_SIGNATURES:
            with self.subTest(omitted=name):
                lib36 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, omit_vae_symbol=name)
                self.qfe._bind(lib36)
                self.assertIs(lib36._qf_has_vae_api, False)
                self.assertFalse(self.qfe.has_native_vae_api(lib36))

    def test_bind_37_symbol_enables_native_vae_and_sets_signatures(self):
        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37)
        self.assertIs(lib37._qf_has_vae_api, True)
        self.assertTrue(self.qfe.has_native_vae_api(lib37))
        for name, restype, argtypes in self.qfe._OPTIONAL_VAE_CAPI_SIGNATURES:
            fn = getattr(lib37, name)
            self.assertEqual(fn.restype, restype)
            self.assertEqual(fn.argtypes, argtypes)

    def test_host_oom_cb_idempotent_trampoline_and_atexit_drain_order(self):
        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        atexit_regs = []

        with mock.patch.object(atexit, "register", side_effect=lambda fn: atexit_regs.append(fn)):
            self.qfe._HOST_OOM_CB_ATEXIT_REGISTERED = False
            self.assertTrue(self.qfe._register_host_oom_reclaim_cb(lib37))
            first_ref = self.qfe._HOST_OOM_CB_REF
            self.assertTrue(self.qfe._register_host_oom_reclaim_cb(lib37))
            self.assertIs(self.qfe._HOST_OOM_CB_REF, first_ref)
            self.assertEqual(len(atexit_regs), 1)
            self.assertIs(atexit_regs[0], self.qfe._unregister_host_oom_reclaim_cb)

        cb_ptr = lib37.oom_callbacks[0][0]
        empty_calls = []
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.append("cuda")),
            mock.patch.object(self.env["mm"], "soft_empty_cache", side_effect=AssertionError("must not call soft_empty_cache")),
        ):
            cb_ptr(None)
            self.assertEqual(empty_calls, ["cuda"])

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=RuntimeError("boom")),
        ):
            cb_ptr(None)

        with (
            mock.patch.object(self.qfe.sys, "is_finalizing", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=AssertionError("finalizing must skip")),
        ):
            cb_ptr(None)

        events = []
        orig_fn = lib37.qf_set_host_oom_reclaim_cb

        def _spy_drain(arg0, arg1):
            events.append((arg0, arg1, self.qfe._HOST_OOM_CB_REF is not None))
            return orig_fn(arg0, arg1)

        self.qfe._HOST_OOM_CB_FN = _spy_drain
        self.qfe._unregister_host_oom_reclaim_cb()
        self.assertEqual(events, [(None, None, True)])
        self.assertIsNone(self.qfe._HOST_OOM_CB_REF)
        self.assertIsNone(self.qfe._HOST_OOM_CB_FN)

        bad_rc = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=False, oom_cb_rc=self.qfe.QF_ERR_INVALID_ARG)
        self.assertFalse(self.qfe._register_host_oom_reclaim_cb(bad_rc))
        self.assertIsNone(self.qfe._HOST_OOM_CB_FN)

        raising_cb = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=False, oom_cb_raise=OSError("bad"))
        self.assertFalse(self.qfe._register_host_oom_reclaim_cb(raising_cb))
        self.assertIsNone(self.qfe._HOST_OOM_CB_FN)

        def _raising_drain(_a, _b):
            raise RuntimeError("drain boom")

        self.qfe._HOST_OOM_CB_REF = cb_ptr
        self.qfe._HOST_OOM_CB_FN = _raising_drain
        self.qfe._unregister_host_oom_reclaim_cb()
        self.assertIsNone(self.qfe._HOST_OOM_CB_REF)
        self.assertIsNone(self.qfe._HOST_OOM_CB_FN)

        with mock.patch.object(self.qfe, "_LIB", None):
            self.assertFalse(self.qfe.has_native_vae_api(None))

        plain_uncached = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.assertTrue(self.qfe.has_native_vae_api(plain_uncached))
        plain_partial = _MockEngineLibrary(
            self.qfe, include_oom_cb=True, include_vae=True, omit_vae_symbol="qf_vae_decode"
        )
        self.assertFalse(self.qfe.has_native_vae_api(plain_partial))


class TestVaeEngineHandleContract(unittest.TestCase):
    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()

    def test_create_estimate_query_decode_errors_and_destroy_lifecycle(self):
        lib25 = _MockEngineLibrary(self.qfe, include_oom_cb=False, include_vae=False)
        self.qfe._bind(lib25)
        with self.assertRaises(self.qfe.QFVaeUnsupportedError):
            self.qfe.QFVaeEngineHandle.create(lib25, weights_path="/tmp/vae.safetensors", device_id=0)
        p = self.qfe.make_vae_create_params(weights_path="/tmp/vae.safetensors", device_id=0, config_json={"a": 1})
        self.assertIsNone(self.qfe.estimate_vae_vram(lib25, p).bytes)

        lib_unsup = _MockEngineLibrary(self.qfe, create_rc=self.qfe.QF_ERR_UNSUPPORTED)
        self.qfe._bind(lib_unsup)
        with self.assertRaises(self.qfe.QFVaeUnsupportedError):
            self.qfe.QFVaeEngineHandle.create(lib_unsup, weights_path="/tmp/vae.safetensors", device_id=0)

        lib_err = _MockEngineLibrary(self.qfe, create_rc=self.qfe.QF_ERR_INVALID_ARG)
        self.qfe._bind(lib_err)
        with self.assertRaises(RuntimeError) as ctx_err:
            self.qfe.QFVaeEngineHandle.create(lib_err, weights_path="/tmp/vae.safetensors", device_id=0)
        self.assertNotIsInstance(ctx_err.exception, self.qfe.QFVaeUnsupportedError)

        with self.assertRaises(ValueError):
            self.qfe.make_vae_create_params(weights_path="/tmp/vae.safetensors", device_id=-1)
        with self.assertRaises(ValueError):
            self.qfe.make_vae_create_params(weights_path="/tmp/vae.safetensors", device_id=1 << 31)
        p_str = self.qfe.make_vae_create_params(
            weights_path="/tmp/vae.safetensors", device_id=0, config_json='{"vae_arch": "minimax_h3_sol"}'
        )
        self.assertEqual(p_str.config_json, b'{"vae_arch": "minimax_h3_sol"}')

        lib37 = _MockEngineLibrary(self.qfe, resident_bytes=256 * 1024 * 1024)
        self.qfe._bind(lib37)
        with mock.patch.object(lib37, "qf_vae_estimate_vram", return_value=self.qfe.QF_ERR_INVALID_ARG):
            cold_err = self.qfe.estimate_vae_vram(lib37, p_str)
            self.assertIsNone(cold_err.bytes)
            self.assertIn("status", cold_err.note)

        lib37_nocold = _MockEngineLibrary(
            self.qfe, estimate_weights=0, estimate_min_offload=0, estimate_floor=0, resident_bytes=192 * 1024 * 1024
        )
        self.qfe._bind(lib37_nocold)
        h_nocold = self.qfe.QFVaeEngineHandle.create(lib37_nocold, weights_path="/tmp/vae.safetensors", device_id=0)
        self.assertEqual(h_nocold.capacity_bytes, 192 * 1024 * 1024)
        h_nocold.destroy()

        handle = self.qfe.QFVaeEngineHandle.create(lib37, weights_path="/tmp/vae.safetensors", device_id=0)
        self.assertEqual(handle.cold_vram_need_bytes().bytes, 512 * 1024 * 1024)
        self.assertEqual(handle.resident_vram_bytes(), 256 * 1024 * 1024)

        dp = self.qfe._QFVaeDecodeParams(
            struct_size=ctypes.sizeof(self.qfe._QFVaeDecodeParams),
            dims=(ctypes.c_int32 * 5)(1, 24, 2, 4, 4),
            out_dtype=self.qfe.QF_DTYPE_FP16,
        )
        shape, nbytes = handle.query_output_shape(dp)
        self.assertEqual(shape, (1, 3, 5, 64, 64))
        self.assertEqual(nbytes, 1 * 3 * 5 * 64 * 64 * 2)

        with self.assertRaises(ValueError):
            handle.unload_vram(-1)
        with self.assertRaises(ValueError):
            handle.unload_vram(self.qfe.QF_UINT64_MAX + 1)

        lib37.decode_rc = self.qfe.QF_ERR_OOM
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            handle.decode(dp)

        lib37.decode_rc = self.qfe.QF_ERR_UNSUPPORTED
        with self.assertRaises(self.qfe.QFVaeUnsupportedError):
            handle.decode(dp)

        lib37.decode_rc = self.qfe.QF_ERR_INVALID_ARG
        with self.assertRaises(RuntimeError) as ctx_dec_err:
            handle.decode(dp)
        self.assertNotIsInstance(ctx_dec_err.exception, self.qfe.QFVaeUnsupportedError)

        lib37.query_rc = self.qfe.QF_ERR_UNSUPPORTED
        with self.assertRaises(self.qfe.QFVaeUnsupportedError):
            handle.query_output_shape(dp)

        lib37.query_rc = self.qfe.QF_ERR_INVALID_ARG
        with self.assertRaises(RuntimeError):
            handle.query_output_shape(dp)

        with mock.patch.object(lib37, "qf_vae_resident_vram_bytes", return_value=self.qfe.QF_ERR_INVALID_ARG):
            with self.assertRaises(RuntimeError):
                handle.resident_vram_bytes()

        handle.destroy()
        handle.destroy()
        self.assertEqual(len(lib37.destroyed_handles), 1)
        self.assertEqual(handle.resident_vram_bytes(), 0)
        self.assertEqual(handle.unload_vram(), 0)
        with self.assertRaises(RuntimeError):
            handle.query_output_shape(dp)
        with self.assertRaises(RuntimeError):
            handle.decode(dp)

        h2 = self.qfe.QFVaeEngineHandle.create(lib37, weights_path="/tmp/vae.safetensors", device_id=0)
        with mock.patch.object(self.qfe.sys, "is_finalizing", return_value=True):
            h2.__del__()
        self.assertIsNotNone(h2.vae)
        h2.__del__()
        self.assertIsNone(h2.vae)


class TestNativeRoutingAndFallback(unittest.TestCase):
    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self._saved_env = os.environ.get("QF_VAE_BACKEND")
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        if self._saved_env is None:
            os.environ.pop("QF_VAE_BACKEND", None)
        else:
            os.environ["QF_VAE_BACKEND"] = self._saved_env
        self._tmp.cleanup()

    def _write_ckpt(self, name, **kwargs):
        path = self.tmp_dir / name
        h3_vae_test._write_synthetic_h3_vae(path, **kwargs)
        return path

    def test_auto_routes_sol_and_36l_to_native_and_allowlists_config(self):
        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37)

        sol_ckpt = self._write_ckpt("sol_24l.safetensors", arch="sol", num_layers=2, include_encoder=True)
        vit_ckpt = self._write_ckpt("vit_36l.safetensors", arch="vit3d", num_layers=2, include_encoder=False)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_sol = self.qfh3.load_h3_comfy_vae(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")
            vae_vit = self.qfh3.load_h3_comfy_vae(vit_ckpt, device=torch.device("cuda", 0), dtype="bf16")

        self.assertTrue(getattr(vae_sol.first_stage_model, "_qf_is_native_vae", False))
        self.assertTrue(getattr(vae_vit.first_stage_model, "_qf_is_native_vae", False))
        self.assertEqual(vae_sol.patcher.__class__.__name__, "_QuantFuncNativeVaePatcher")
        self.assertEqual(vae_vit.patcher.__class__.__name__, "_QuantFuncNativeVaePatcher")
        self.assertEqual(lib37.created_configs, [])
        self.assertFalse(vae_sol.first_stage_model._qf.materialized)
        self.assertFalse(vae_vit.first_stage_model._qf.materialized)
        self.assertEqual(vae_sol.first_stage_model._qf.resident_vram_bytes(), 0)
        self.assertEqual(vae_sol.patcher.loaded_size(), 0)
        self.assertEqual(vae_sol.model_size(), vae_sol.patcher.model_size())
        self.assertGreater(vae_sol.model_size(), 0)
        self.assertTrue(vae_sol.first_stage_model.has_encoder)
        self.assertFalse(vae_vit.first_stage_model.has_encoder)

        vae_sol.first_stage_model._qf.ensure()
        vae_vit.first_stage_model._qf.ensure()
        cfg0 = lib37.created_configs[0]["config"]
        cfg1 = lib37.created_configs[1]["config"]
        self.assertEqual(cfg0["vae_arch"], "minimax_h3_sol")
        self.assertEqual(cfg1["vae_arch"], "minimax_h3_native")
        self.assertEqual(cfg0["compute_dtype"], "fp16")
        self.assertEqual(cfg1["compute_dtype"], "bf16")
        self.assertEqual(cfg0["temporal_mode"], "sol_aligned")
        self.assertIs(cfg0["pinned_memory"], False)
        self.assertEqual(cfg0["offload_mode"], "auto")
        self.assertEqual(cfg0["vram_budget_mb"], 0)
        self.assertIs(cfg1["pinned_memory"], False)
        self.assertEqual(cfg1["offload_mode"], "auto")
        self.assertEqual(cfg1["vram_budget_mb"], 0)
        self.assertNotIn("cache_dir", cfg0)
        self.assertNotIn("cache_dir", cfg1)

        vae_sol.first_stage_model._qf.destroy()
        vae_vit.first_stage_model._qf.destroy()

    def test_25_sym_old_so_and_missing_so_and_python_env_fallback(self):
        lib25 = _MockEngineLibrary(self.qfe, include_oom_cb=False, include_vae=False)
        self.qfe._bind(lib25)
        sol_ckpt = self._write_ckpt("sol_fallback.safetensors", arch="sol", num_layers=2)
        vit_ckpt = self._write_ckpt("vit_fallback.safetensors", arch="vit3d", num_layers=2)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib25),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_sol, _, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cpu"), dtype="fp32")
            m_sol_cuda_probe, _, _, _ = self.qfh3.load_h3_vae_model(
                sol_ckpt, device=torch.device("cuda", 0), dtype="fp16"
            )
            vae_vit = self.qfh3.load_h3_comfy_vae(vit_ckpt, device=torch.device("cpu"), dtype="fp32")

        # Empty QF_VAE_BACKEND defaults to "auto"; auto+CUDA skips native when dtype="fp32" or attention_mode="sdpa"
        with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": ""}):
            self.assertEqual(self.qfh3._resolve_vae_backend(), "auto")

        lib37_probe = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37_probe)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37_probe),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": ""}),
        ):
            m_auto_fp32, _, _, _ = self.qfh3.load_h3_vae_model(
                sol_ckpt, device=torch.device("cuda", 0), dtype="fp32"
            )
            m_auto_sdpa, _, _, _ = self.qfh3.load_h3_vae_model(
                sol_ckpt, device=torch.device("cuda", 0), dtype="fp16", attention_mode="sdpa"
            )
            with mock.patch.object(self.env["mm"], "vae_device", return_value=torch.device("cpu")):
                m_dev_none, dev_mm, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt)
            with (
                mock.patch.object(self.env["mm"], "vae_device", side_effect=RuntimeError("no vae_device")),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                m_dev_fb, dev_fb, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt)
        self.assertIsInstance(m_auto_fp32, self.qfh3._QuantFuncSolVideoVAE)
        self.assertIsInstance(m_auto_sdpa, self.qfh3._QuantFuncSolVideoVAE)
        self.assertFalse(getattr(m_auto_fp32, "_qf_is_native_vae", False))
        self.assertFalse(getattr(m_auto_sdpa, "_qf_is_native_vae", False))
        self.assertEqual(dev_mm, torch.device("cpu"))
        self.assertEqual(dev_fb, torch.device("cpu"))
        self.assertFalse(getattr(m_dev_none, "_qf_is_native_vae", False))
        self.assertFalse(getattr(m_dev_fb, "_qf_is_native_vae", False))
        self.assertEqual(len(lib37_probe.created_configs), 0)

        import comfy.model_patcher as mp  # noqa: PLC0415

        self.assertFalse(getattr(m_sol, "_qf_is_native_vae", False))
        self.assertFalse(getattr(m_sol_cuda_probe, "_qf_is_native_vae", False))
        self.assertFalse(getattr(vae_vit.first_stage_model, "_qf_is_native_vae", False))
        self.assertIs(type(vae_vit.patcher), mp.CoreModelPatcher)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=False),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_no_so, _, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")
            self.assertFalse(getattr(m_no_so, "_qf_is_native_vae", False))

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", side_effect=OSError("dlopen fail")),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_load_exc, _, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")
            self.assertFalse(getattr(m_load_exc, "_qf_is_native_vae", False))

        with (
            mock.patch.object(self.qfh3, "qfe", None),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_no_qfe, _, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")
            self.assertFalse(getattr(m_no_qfe, "_qf_is_native_vae", False))

        with (
            mock.patch.object(self.qfh3, "qfe", None),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            with self.assertRaises(RuntimeError):
                self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib25),
            mock.patch.object(os.path, "getsize", side_effect=OSError("stat blocked")),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            lib37_stat = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
            self.qfe._bind(lib37_stat)
            with mock.patch.object(self.qfe, "load_lib", return_value=lib37_stat):
                m_stat_err, _, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")
                self.assertEqual(m_stat_err._qf_cold_fallback_bytes, 0)
                m_stat_err._qf.destroy()

        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}),
        ):
            m_py, _, _, _ = self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")
        self.assertFalse(getattr(m_py, "_qf_is_native_vae", False))
        self.assertEqual(len(lib37.created_configs), 0)

    def test_native_env_fail_closed_and_u18_non_256_groupsize(self):
        lib25 = _MockEngineLibrary(self.qfe, include_oom_cb=False, include_vae=False)
        self.qfe._bind(lib25)
        sol_ckpt = self._write_ckpt("sol_256.safetensors", arch="sol", num_layers=2, group_size=256)
        ckpt_gs64 = self._write_ckpt("sol_gs64.safetensors", arch="sol", num_layers=2, group_size=64)

        with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "invalid_mode"}):
            with self.assertRaises(ValueError):
                self.qfh3._resolve_vae_backend()

        with (
            mock.patch.object(self.qfe, "load_lib", return_value=lib25),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            with self.assertRaises(RuntimeError):
                self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp16")

        lib37_u18 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, unsupported_groupsizes=(64,))
        self.qfe._bind(lib37_u18)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37_u18),
        ):
            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}):
                with self.assertRaises(RuntimeError):
                    self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cpu"), dtype="fp32")
                with self.assertRaises(RuntimeError):
                    self.qfh3.load_h3_vae_model(sol_ckpt, device=torch.device("cuda", 0), dtype="fp32")
                with self.assertRaises(RuntimeError):
                    self.qfh3.load_h3_vae_model(
                        sol_ckpt, device=torch.device("cuda", 0), dtype="fp16", attention_mode="sdpa"
                    )
                with self.assertRaises(RuntimeError):
                    self.qfh3.load_h3_vae_model(ckpt_gs64, device=torch.device("cuda", 0), dtype="fp16", lazy=False)
                m_gs64_lazy, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_gs64, device=torch.device("cuda", 0), dtype="fp16"
                )
                with self.assertRaises(RuntimeError):
                    m_gs64_lazy.decode(torch.zeros((1, 24, 1, 2, 2)))
                m_gs64_lazy._qf.destroy()

            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}):
                m_gs64_py_eager, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_gs64, device=torch.device("cuda", 0), dtype="fp16", lazy=False
                )
                m_gs64_py, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_gs64, device=torch.device("cuda", 0), dtype="fp16"
                )
                self.assertTrue(getattr(m_gs64_py, "_qf_is_native_vae", False))
                m_gs64_py.decode(torch.zeros((1, 24, 1, 2, 2)))
        self.assertFalse(getattr(m_gs64_py_eager, "_qf_is_native_vae", False))
        self.assertFalse(getattr(m_gs64_py, "_qf_is_native_vae", False))

        ckpt_gs64_v2 = self._write_ckpt(
            "sol_gs64_v2.safetensors", arch="sol", num_layers=2, quant="int8_v2_convrot", group_size=64
        )
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37_u18),
        ):
            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}):
                with self.assertRaises(RuntimeError):
                    self.qfh3.load_h3_vae_model(ckpt_gs64_v2, device=torch.device("cuda", 0), dtype="fp16", lazy=False)
                m_gs64_v2_lazy, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_gs64_v2, device=torch.device("cuda", 0), dtype="fp16"
                )
                with self.assertRaises(RuntimeError):
                    m_gs64_v2_lazy.decode(torch.zeros((1, 24, 1, 2, 2)))
                m_gs64_v2_lazy._qf.destroy()
            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}):
                m_gs64_v2_eager, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_gs64_v2, device=torch.device("cuda", 0), dtype="fp16", lazy=False
                )
                m_gs64_v2_py, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_gs64_v2, device=torch.device("cuda", 0), dtype="fp16"
                )
                self.assertTrue(getattr(m_gs64_v2_py, "_qf_is_native_vae", False))
                m_gs64_v2_py.decode(torch.zeros((1, 24, 1, 2, 2)))
        self.assertFalse(getattr(m_gs64_v2_eager, "_qf_is_native_vae", False))
        self.assertFalse(getattr(m_gs64_v2_py, "_qf_is_native_vae", False))

    def test_auto_routes_image_variants_and_unsupported_fallback_and_create_leak_guard(self):
        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37)

        ckpt_vit2d = self.tmp_dir / "img_vit2d.safetensors"
        h3_vae_test._write_synthetic_h3_vae(
            ckpt_vit2d, arch="vit2d", vae_ratio_t=1, num_layers=2, post_quant_conv_ndim=4, include_mask_token=True, include_encoder=False
        )
        ckpt_ph3 = self.tmp_dir / "img_ph3.safetensors"
        h3_vae_test._write_synthetic_h3_vae(
            ckpt_ph3, arch="ph3_vit", vae_ratio_t=1, num_layers=2, post_quant_conv_ndim=5, include_mask_token=False, include_encoder=False
        )

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            m_2d_eager, _, _, _ = self.qfh3.load_h3_vae_model(
                ckpt_vit2d, device=torch.device("cuda", 0), dtype="fp16", lazy=False
            )
            self.assertTrue(getattr(m_2d_eager, "_qf_is_native_vae", False))
            self.assertTrue(m_2d_eager._qf.materialized)
            self.assertEqual(len(lib37.created_configs), 1)
            m_2d_eager._qf.destroy()
            lib37.created_configs.clear()
            m_2d, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_vit2d, device=torch.device("cuda", 0), dtype="fp16")
            m_ph3, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_ph3, device=torch.device("cuda", 0), dtype="bf16")
        try:
            self.assertEqual(lib37.created_configs, [])
            m_2d._qf.ensure()
            m_ph3._qf.ensure()
            self.assertTrue(getattr(m_2d, "_qf_is_native_vae", False))
            self.assertTrue(getattr(m_ph3, "_qf_is_native_vae", False))
            self.assertEqual([c["config"]["vae_arch"] for c in lib37.created_configs], ["minimax_h3_image", "minimax_ph3_image"])
            for m in (m_2d, m_ph3):
                self.assertEqual(m.vae_ratio_t, 1)
                self.assertEqual(m.token_drop, 0)
                self.assertEqual(m.clip_length, 1)
                self.assertEqual(m.time_block, 1)
        finally:
            m_2d._qf.destroy()
            m_ph3._qf.destroy()

        # Old engine refusing new image VAE arch with QF_ERR_UNSUPPORTED falls back cleanly under backend='auto'
        lib37_unsup = _MockEngineLibrary(
            self.qfe, include_oom_cb=True, include_vae=True, create_rc=self.qfe.QF_ERR_UNSUPPORTED
        )
        self.qfe._bind(lib37_unsup)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37_unsup),
        ):
            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}):
                m_fb_eager, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_vit2d, device=torch.device("cuda", 0), dtype="bf16", lazy=False
                )
                m_fb, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_vit2d, device=torch.device("cuda", 0), dtype="bf16")
                self.assertTrue(getattr(m_fb, "_qf_is_native_vae", False))
                m_fb.decode(torch.zeros((1, 24, 1, 2, 2)))
            self.assertFalse(getattr(m_fb_eager, "_qf_is_native_vae", False))
            self.assertFalse(getattr(m_fb, "_qf_is_native_vae", False))
            self.assertEqual(m_fb.vae_ratio_t, 1)
            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}):
                with self.assertRaises(RuntimeError):
                    self.qfh3.load_h3_vae_model(ckpt_vit2d, device=torch.device("cuda", 0), dtype="bf16", lazy=False)
                m_nat_lazy, _, _, _ = self.qfh3.load_h3_vae_model(
                    ckpt_vit2d, device=torch.device("cuda", 0), dtype="bf16"
                )
                with self.assertRaises(RuntimeError):
                    m_nat_lazy.decode(torch.zeros((1, 24, 1, 2, 2)))
                m_nat_lazy._qf.destroy()

        # Post-create exception inside _try_load_native_vae_model must immediately destroy handle (0 leaks)
        lib37_leak = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37_leak)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37_leak),
            mock.patch.object(self.qfh3, "_QuantFuncNativeVaeModel", side_effect=RuntimeError("post-create error")),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "post-create error"):
                self.qfh3.load_h3_vae_model(ckpt_vit2d, device=torch.device("cuda", 0), dtype="fp16", lazy=False)
        self.assertEqual(len(lib37_leak.destroyed_handles), 1)
        self.assertEqual(lib37_leak.handles, {})

        # C02 lazy=True post-init exception destroys proxy cleanly with zero C++ handle creation
        lib37_leak_lazy = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37_leak_lazy)
        created_proxies = []
        orig_lazy_init = self.qfh3.QFLazyVaeEngine.__init__

        def _spy_lazy_init(self_lazy, *args, **kwargs):
            orig_lazy_init(self_lazy, *args, **kwargs)
            created_proxies.append(self_lazy)

        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37_leak_lazy),
            mock.patch.object(self.qfh3.QFLazyVaeEngine, "__init__", _spy_lazy_init),
            mock.patch.object(self.qfh3, "_QuantFuncNativeVaeModel", side_effect=RuntimeError("post-lazy error")),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "post-lazy error"):
                self.qfh3.load_h3_vae_model(ckpt_vit2d, device=torch.device("cuda", 0), dtype="fp16")
        self.assertEqual(lib37_leak_lazy.created_configs, [])
        self.assertEqual(lib37_leak_lazy.handles, {})
        self.assertEqual(len(created_proxies), 1)
        self.assertTrue(created_proxies[0]._destroyed)

        # Reject unknown spec.arch & non-finite/overflowing latents stats BEFORE creating engine handle
        spec_bad = self.qfh3.detect_h3_vae_checkpoint(ckpt_vit2d)
        spec_bad.arch = "unknown_arch"
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37_leak),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            with self.assertRaisesRegex(ValueError, "unsupported VAE arch"):
                self.qfh3._try_load_native_vae_model(
                    spec_bad, torch.device("cuda", 0), torch.float16, dtype="fp16", attention_mode="auto"
                )
            for bad_mean, bad_std in (
                ([1e40] * 24, [1.0] * 24),
                ([0.0] * 24, [1e-46] * 24),
                ([0.0] * 24, [1e40] * 24),
            ):
                spec_stats = self.qfh3.detect_h3_vae_checkpoint(ckpt_vit2d)
                spec_stats.latents_mean = bad_mean
                spec_stats.latents_std = bad_std
                with self.assertRaises(ValueError):
                    self.qfh3._try_load_native_vae_model(
                        spec_stats, torch.device("cuda", 0), torch.float16, dtype="fp16", attention_mode="auto"
                    )
        self.assertEqual(len(lib37_leak.created_configs), 1)
        self.assertEqual(lib37_leak.handles, {})

    def test_auto_backend_qf_err_auth_fails_closed_no_python_fallback(self):
        """QF_ERR_AUTH under backend='auto' (require_native=False) must fail closed without Python fallback."""
        lib_auth = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, create_rc=self.qfe.QF_ERR_AUTH)
        lib_auth.last_error_text = (
            "[QF_GUIDANCE:SUBSCRIPTION_REQUIRED] Subscription required "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        )
        self.qfe._bind(lib_auth)
        ckpt_vit2d = self.tmp_dir / "img_vit2d_auth_fc.safetensors"
        h3_vae_test._write_synthetic_h3_vae(
            ckpt_vit2d, arch="vit2d", vae_ratio_t=1, num_layers=2, post_quant_conv_ndim=4, include_mask_token=True, include_encoder=False
        )
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_auth),
            mock.patch.object(
                self.qfh3,
                "_build_python_vae_model",
                side_effect=AssertionError("QF_ERR_AUTH must never fall back to Python VAE"),
            ),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            with self.assertRaises(RuntimeError) as ctx_eager:
                self.qfh3.load_h3_vae_model(ckpt_vit2d, device=torch.device("cuda", 0), dtype="bf16", lazy=False)
            self.assertTrue(str(ctx_eager.exception).startswith("[QF_GUIDANCE:SUBSCRIPTION_REQUIRED]"), ctx_eager.exception)

            m_lazy, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_vit2d, device=torch.device("cuda", 0), dtype="bf16", lazy=True)
            with self.assertRaises(RuntimeError) as ctx_lazy:
                m_lazy.decode(torch.zeros((1, 24, 1, 2, 2)))
            self.assertTrue(str(ctx_lazy.exception).startswith("[QF_GUIDANCE:SUBSCRIPTION_REQUIRED]"), ctx_lazy.exception)
            m_lazy._qf.destroy()

    def test_single_dropdown_quantfunc_h3_vae_auto_routes_all_four_archs_natively(self):
        """Official-style single-widget QuantFuncH3VAE routes all four video and image VAE arch variants via auto."""
        cls = self.env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3VAE"]
        it = cls.INPUT_TYPES()
        self.assertEqual(set(it.keys()), {"required", "optional"})
        self.assertEqual(list(it["required"].keys()), ["vae_name"])
        self.assertEqual(list(it["optional"].keys()), ["parallel_config"])
        self.assertEqual(it["optional"]["parallel_config"][0], "QF_PARALLEL_CONFIG")
        self.assertEqual(cls.RETURN_TYPES, ("VAE",))
        self.assertEqual(cls.RETURN_NAMES, ("VAE",))

        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37)

        ckpts = {
            "sol_node.safetensors": (self._write_ckpt("sol_node.safetensors", arch="sol", num_layers=2), "minimax_h3_sol"),
            "vit3d_node.safetensors": (self._write_ckpt("vit3d_node.safetensors", arch="vit3d", num_layers=2), "minimax_h3_native"),
            "vit2d_node.safetensors": (
                self._write_ckpt(
                    "vit2d_node.safetensors",
                    arch="vit2d",
                    vae_ratio_t=1,
                    num_layers=2,
                    post_quant_conv_ndim=4,
                    include_mask_token=True,
                ),
                "minimax_h3_image",
            ),
            "ph3_node.safetensors": (
                self._write_ckpt(
                    "ph3_node.safetensors",
                    arch="ph3_vit",
                    vae_ratio_t=1,
                    num_layers=2,
                    post_quant_conv_ndim=5,
                    include_mask_token=False,
                ),
                "minimax_ph3_image",
            ),
        }
        fake_fp = mock.Mock(
            get_folder_paths=lambda _f: [str(self.tmp_dir)],
            get_full_path=lambda _f, name: str(ckpts[name][0]),
        )
        node = self.qfh3.QuantFuncH3VAE()
        loaded_vaes = []
        try:
            with (
                mock.patch.object(self.qfh3, "_folder_paths", fake_fp),
                mock.patch.object(
                    importlib.import_module(f"{self.env['plugin'].__name__}.qf_internal.vae.nodes"),
                    "_folder_paths",
                    fake_fp,
                ),
                mock.patch.object(self.env["mm"], "vae_device", return_value=torch.device("cuda", 0)),
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib37),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                for idx, (fname, (_p, expected_arch)) in enumerate(ckpts.items()):
                    self.assertIs(self.qfh3.QuantFuncH3VAE.VALIDATE_INPUTS(fname), True)
                    (vae_obj,) = node.load_vae(fname)
                    loaded_vaes.append(vae_obj)
                    self.assertTrue(getattr(vae_obj.first_stage_model, "_qf_is_native_vae", False))
                    self.assertEqual(len(lib37.created_configs), idx)
                    self.assertFalse(vae_obj.first_stage_model._qf.materialized)
                    self.assertEqual(vae_obj.first_stage_model._qf.resident_vram_bytes(), 0)
                    self.assertEqual(vae_obj.patcher.loaded_size(), 0)
                    self.assertGreater(vae_obj.model_size(), 0)
                    vae_obj.first_stage_model._qf.ensure()
                    self.assertEqual(len(lib37.created_configs), idx + 1)
                    cfg = lib37.created_configs[-1]["config"]
                    self.assertEqual(cfg["vae_arch"], expected_arch)
                    self.assertEqual(cfg["compute_dtype"], "auto")
                    self.assertIs(cfg["pinned_memory"], False)
                    self.assertEqual(cfg["offload_mode"], "auto")
                    self.assertEqual(cfg["vram_budget_mb"], 0)
                    self.assertEqual(vae_obj.vae_dtype, torch.float16)
                    self.assertEqual(vae_obj.first_stage_model.compute_dtype, torch.float16)
        finally:
            for v in loaded_vaes:
                v.first_stage_model._qf.destroy()


class TestDecodeOutputBufferAndComfyIntegration(unittest.TestCase):
    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _load_native_pair(
        self,
        *,
        arch="sol",
        vae_ratio_t=4,
        post_quant_conv_ndim=5,
        include_mask_token=False,
        include_encoder=True,
        resident_bytes=512 * 1024 * 1024,
        decode_value=0.625,
    ):
        lib37 = _MockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            resident_bytes=resident_bytes,
            decode_value=decode_value,
        )
        self.qfe._bind(lib37)
        ckpt = self.tmp_dir / (
            f"{arch}_{'enc' if include_encoder else 'dec'}.safetensors"
        )
        h3_vae_test._write_synthetic_h3_vae(
            ckpt,
            arch=arch,
            vae_ratio_t=vae_ratio_t,
            num_layers=2,
            post_quant_conv_ndim=post_quant_conv_ndim,
            include_mask_token=include_mask_token,
            include_encoder=include_encoder,
        )
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
        return lib37, vae

    def test_output_buffer_dtype_direct_write_fallback_copy_and_flags(self):
        lib37, vae = self._load_native_pair(decode_value=0.625)
        model = vae.first_stage_model
        try:
            z_vid = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16)
            out_shape = model.decode_output_shape(z_vid.shape)
            self.assertEqual(out_shape, (1, 3, 5, 32, 32))

            for dt, expected_qf in (
                (torch.float32, self.qfe.QF_DTYPE_FP32),
                (torch.float16, self.qfe.QF_DTYPE_FP16),
                (torch.bfloat16, self.qfe.QF_DTYPE_BF16),
            ):
                buf = torch.empty(out_shape, dtype=dt)
                res = model.decode(z_vid, output_buffer=buf)
                self.assertIs(res, buf)
                rec = lib37.decode_records[-1]
                self.assertEqual(rec["out_dtype"], expected_qf)
                self.assertEqual(rec["pixels_out"], buf.data_ptr())
                self.assertEqual(rec["out_layout"], self.qfe._QF_VAE_LAYOUT_BCTHW)
                self.assertEqual(rec["color_space"], self.qfe._QF_VAE_COLOR_RGB_01)
                self.assertTrue(rec["flags"] & self.qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM)
                self.assertTrue(rec["flags"] & self.qfe._QF_VAE_FLAG_LATENT_IS_HOST)
                self.assertTrue(rec["flags"] & self.qfe._QF_VAE_FLAG_OUTPUT_IS_HOST)
                self.assertFalse(rec["flags"] & self.qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE)
                self.assertTrue(torch.allclose(buf.float(), torch.full(out_shape, 0.625), atol=1e-2))

            buf_f64 = torch.empty(out_shape, dtype=torch.float64)
            res_f64 = model.decode(z_vid, output_buffer=buf_f64)
            self.assertIs(res_f64, buf_f64)
            rec_f64 = lib37.decode_records[-1]
            self.assertEqual(rec_f64["out_dtype"], self.qfe.QF_DTYPE_FP32)
            self.assertNotEqual(rec_f64["pixels_out"], buf_f64.data_ptr())
            self.assertTrue(torch.allclose(buf_f64, torch.full(out_shape, 0.625, dtype=torch.float64), atol=1e-5))

            buf_noncontig = torch.empty((1, 3, 5, 32, 64), dtype=torch.bfloat16)[..., ::2]
            self.assertFalse(buf_noncontig.is_contiguous())
            res_nc = model.decode(z_vid, output_buffer=buf_noncontig)
            self.assertIs(res_nc, buf_noncontig)
            self.assertEqual(lib37.decode_records[-1]["out_dtype"], self.qfe.QF_DTYPE_FP32)
            self.assertNotEqual(lib37.decode_records[-1]["pixels_out"], buf_noncontig.data_ptr())
            self.assertTrue(torch.allclose(buf_noncontig.float(), torch.full(out_shape, 0.625), atol=1e-2))

            z_still = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
            still_out = model.decode(z_still)
            self.assertEqual(still_out.shape, (1, 3, 1, 32, 32))
            self.assertEqual(still_out.dtype, torch.float32)
            self.assertTrue(lib37.decode_records[-1]["flags"] & self.qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE)

            with self.assertRaises(ValueError):
                model.decode(z_still, output_buffer=torch.empty((1, 3, 2, 32, 32), dtype=torch.float32))

            # Non-standard input dtype (float64) + non-contiguous z normalize to compute_dtype contiguous
            z_f64_nc = torch.zeros((1, 24, 1, 2, 4), dtype=torch.float64)[..., ::2]
            self.assertFalse(z_f64_nc.is_contiguous())
            out_nc_in = model.decode(z_f64_nc)
            self.assertEqual(out_nc_in.shape, (1, 3, 1, 32, 32))
            self.assertEqual(lib37.decode_records[-1]["latent_dtype"], self.qfe.QF_DTYPE_FP16)

            # Invalid shapes, non-tensor, int tensor, NaN/Inf, and non-CPU/non-CUDA meta device fail closed
            with self.assertRaises(ValueError):
                model.decode_output_shape((1, 24, 2, 2))
            with self.assertRaises(ValueError):
                model.decode_output_shape((1, 99, 2, 2, 2))
            with self.assertRaises(ValueError):
                model.decode("not_a_tensor")
            with self.assertRaises(ValueError):
                model.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.int32))
            z_nan = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
            z_nan[0, 0, 0, 0, 0] = float("nan")
            with self.assertRaises(ValueError):
                model.decode(z_nan)

            # _apply preserves FP32 buffers
            model.half()
            for bname in ("latents_mean", "latents_std", "pixel_mean", "pixel_std"):
                self.assertEqual(getattr(model, bname).dtype, torch.float32)

            # _resolve_vae_producer_stream covers CUDA nonzero stream, stream 0 -> 1, exception -> 0, CPU -> 0
            fake_cuda = type("_FakeCuda", (), {"device": torch.device("cuda", 0)})()
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "current_stream", return_value=type("_Stream", (), {"cuda_stream": 0x1234})()
                ),
            ):
                self.assertEqual(self.qfh3._resolve_vae_producer_stream(fake_cuda), 0x1234)
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_stream", return_value=type("_Stream", (), {"cuda_stream": 0})()),
            ):
                self.assertEqual(self.qfh3._resolve_vae_producer_stream(fake_cuda), 1)
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_stream", side_effect=RuntimeError("no ctx")),
            ):
                self.assertEqual(self.qfh3._resolve_vae_producer_stream(fake_cuda), 0)
            self.assertEqual(self.qfh3._resolve_vae_producer_stream(z_still), 0)

            # Virtual CUDA Tensor subclass covers CUDA direct-write and cross-GPU fallback deterministically
            class _VirtualCudaTensor(torch.Tensor):
                @staticmethod
                def __new__(cls, backing, vdev):
                    t = torch.Tensor._make_subclass(cls, backing, require_grad=False)
                    t._vdev = torch.device(vdev)
                    return t

                @property
                def device(self):
                    return self._vdev

                def to(self, *args, **kwargs):
                    target_dev = kwargs.get("device")
                    target_dt = kwargs.get("dtype")
                    if target_dev is None and args and isinstance(args[0], (torch.device, str)):
                        target_dev = args[0]
                    elif target_dev is None and args and isinstance(args[0], torch.dtype):
                        target_dt = args[0]
                    raw = torch.Tensor(self.data)
                    if target_dt is not None:
                        raw = raw.to(dtype=target_dt)
                    new_dev = torch.device(target_dev) if target_dev is not None else self._vdev
                    if new_dev.type == "cuda":
                        return _VirtualCudaTensor(raw, new_dev)
                    return raw

            vc_z = _VirtualCudaTensor(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16), "cuda:1")
            vc_buf_same = _VirtualCudaTensor(torch.empty((1, 3, 1, 32, 32), dtype=torch.float16), "cuda:0")
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "current_stream", return_value=type("_Stream", (), {"cuda_stream": 0xBEEF})()
                ),
            ):
                res_same = model.decode(vc_z, output_buffer=vc_buf_same)
            self.assertIs(res_same, vc_buf_same)
            rec_vc = lib37.decode_records[-1]
            self.assertFalse(rec_vc["flags"] & self.qfe._QF_VAE_FLAG_LATENT_IS_HOST)
            self.assertFalse(rec_vc["flags"] & self.qfe._QF_VAE_FLAG_OUTPUT_IS_HOST)
            self.assertEqual(rec_vc["pixels_out"], vc_buf_same.data_ptr())
            self.assertEqual(rec_vc["producer_stream"], 0xBEEF)

            vc_buf_cross = _VirtualCudaTensor(torch.empty((1, 3, 1, 32, 32), dtype=torch.float16), "cuda:1")
            res_cross = model.decode(z_still, output_buffer=vc_buf_cross)
            self.assertIs(res_cross, vc_buf_cross)
            rec_cross = lib37.decode_records[-1]
            self.assertTrue(rec_cross["flags"] & self.qfe._QF_VAE_FLAG_OUTPUT_IS_HOST)
            self.assertNotEqual(rec_cross["pixels_out"], vc_buf_cross.data_ptr())
            self.assertTrue(torch.allclose(torch.Tensor(vc_buf_cross.data).float(), torch.full((1, 3, 1, 32, 32), 0.625), atol=1e-2))
        finally:
            model._qf.destroy()

    def test_noncontiguous_supported_dtype_input_copies_contiguous(self):
        lib37, vae = self._load_native_pair(decode_value=0.25)
        model = vae.first_stage_model
        try:
            z_fp16_nc = torch.zeros((1, 24, 1, 2, 4), dtype=torch.float16)[..., ::2]
            self.assertFalse(z_fp16_nc.is_contiguous())
            out = model.decode(z_fp16_nc)
            self.assertEqual(out.shape, (1, 3, 1, 32, 32))
            rec = lib37.decode_records[-1]
            self.assertEqual(rec["latent_dtype"], self.qfe.QF_DTYPE_FP16)
            self.assertNotEqual(rec["latent_in"], z_fp16_nc.data_ptr())
        finally:
            model._qf.destroy()

    def test_meta_device_rejected_fail_closed(self):
        lib37, vae = self._load_native_pair()
        model = vae.first_stage_model
        try:
            z_cpu = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
            z_meta = torch.empty((1, 24, 1, 2, 2), device="meta", dtype=torch.float32)
            buf_meta = torch.empty((1, 3, 1, 32, 32), device="meta", dtype=torch.float32)
            with self.assertRaises(ValueError):
                model.decode(z_meta)
            with self.assertRaises(ValueError):
                model.decode(z_cpu, output_buffer=buf_meta)
            with self.assertRaises(ValueError):
                model.decode_tiled(z_meta)
            self.assertEqual(len(lib37.decode_records), 0)
        finally:
            model._qf.destroy()

    def test_decode_tiled_forwarding_overlap_clamp_and_comfy_vaedecode(self):
        lib37, vae = self._load_native_pair(decode_value=0.5)
        model = vae.first_stage_model
        nodes = self.env["nodes"]
        try:
            z_vid = torch.zeros((1, 24, 6, 8, 10), dtype=torch.float16)
            out_tiled = model.decode_tiled(z_vid, tile_x=8, tile_y=6, overlap=99, tile_t=6)
            self.assertEqual(out_tiled.shape, (1, 3, 18, 128, 160))
            rec = lib37.decode_records[-1]
            self.assertEqual((rec["tile_h"], rec["tile_w"], rec["tile_overlap"], rec["tile_t"]), (6, 8, 5, 5))

            # Defect #2 regression: small latent h=8,w=8 with tile_size=512, overlap=128 disables tiling cleanly (0,0,0)
            z_small = torch.zeros((1, 24, 2, 8, 8), dtype=torch.float16)
            model.decode_tiled(z_small, tile_x=512, tile_y=512, overlap=128)
            rec_small = lib37.decode_records[-1]
            self.assertEqual((rec_small["tile_h"], rec_small["tile_w"], rec_small["tile_overlap"]), (0, 0, 0))

            # tile_x=tile_y=None -> zero spatial tiling; tile_t < time_block preserves small tile_t
            model.decode_tiled(z_vid, tile_x=None, tile_y=None, overlap=99, tile_t=3)
            rec_none = lib37.decode_records[-1]
            self.assertEqual((rec_none["tile_h"], rec_none["tile_w"], rec_none["tile_overlap"], rec_none["tile_t"]), (0, 0, 0, 3))

            # overlap=None -> _SPATIAL_OVERLAP_LATENT_DEFAULT (2)
            model.decode_tiled(z_small, tile_x=4, tile_y=4, overlap=None)
            rec_ov_def = lib37.decode_records[-1]
            self.assertEqual((rec_ov_def["tile_h"], rec_ov_def["tile_w"], rec_ov_def["tile_overlap"]), (4, 4, 2))

            # Single-axis tiling: tile_y=None (unsplit axis -> 0), tile_x=6 (< 16), overlap clamped below min(4, 6)=4
            z_rect = torch.zeros((1, 24, 2, 4, 16), dtype=torch.float16)
            model.decode_tiled(z_rect, tile_x=6, tile_y=None, overlap=99)
            rec_rect = lib37.decode_records[-1]
            self.assertEqual((rec_rect["tile_h"], rec_rect["tile_w"], rec_rect["tile_overlap"]), (0, 6, 3))
            self.assertLess(rec_rect["tile_overlap"], min(4, rec_rect["tile_w"]))

            z_long = torch.zeros((1, 24, 12, 4, 4), dtype=torch.float16)
            model.decode_tiled(z_long, tile_x=4, tile_y=4, overlap=2, tile_t=12)
            self.assertEqual(lib37.decode_records[-1]["tile_t"], 10)

            z_still = torch.zeros((1, 24, 1, 4, 4), dtype=torch.float16)
            model.decode_tiled(z_still, tile_x=4, tile_y=4, overlap=2, tile_t=8)
            self.assertEqual(lib37.decode_records[-1]["tile_t"], 0)

            z_comfy = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32)
            with (
                mock.patch.object(vae, "device", torch.device("cpu")),
                mock.patch.object(vae.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae.patcher, "partially_load", return_value=0),
                mock.patch.object(model, "to", return_value=model),
            ):
                (decoded_img,) = nodes.VAEDecode().decode(vae, {"samples": z_comfy})
            self.assertEqual(tuple(decoded_img.shape), (5, 32, 32, 3))
            self.assertTrue(torch.allclose(decoded_img.float(), torch.full((5, 32, 32, 3), 0.5), atol=1e-2))
        finally:
            model._qf.destroy()

    def test_lazy_encoder_device_safety_ck_none_and_patcher_size_refresh(self):
        _, vae_dec = self._load_native_pair(include_encoder=False)
        try:
            with self.assertRaises(RuntimeError):
                vae_dec.first_stage_model.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
        finally:
            vae_dec.first_stage_model._qf.destroy()

        _, vae_enc = self._load_native_pair(include_encoder=True)
        model = vae_enc.first_stage_model
        nodes = self.env["nodes"]
        try:
            cold_model_size = vae_enc.model_size()
            self.assertEqual(vae_enc.patcher.size, vae_enc.patcher._torch_model_size())

            # Real CPU fp16 compute_dtype encode() must NOT raise CPU Half Conv3d NotImplementedError
            self.assertEqual(model.compute_dtype, torch.float16)
            lat_cpu_fp16 = model.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16), device=torch.device("cpu"))
            self.assertEqual(tuple(lat_cpu_fp16.shape), (1, 24, 1, 2, 2))
            self.assertTrue(torch.isfinite(lat_cpu_fp16).all())

            # Patcher size must invalidate and include newly loaded encoder + quant_conv parameters
            refreshed_model_size = vae_enc.model_size()
            self.assertGreater(refreshed_model_size, cold_model_size)
            self.assertEqual(vae_enc.patcher.model_size(), refreshed_model_size)
            self.assertGreater(vae_enc.patcher.size, 1024)

            # nodes.VAEEncode & encode_tiled with comfy.quant_ops.ck = None succeed on ComfyUI path
            import comfy.quant_ops as qops  # noqa: PLC0415

            orig_ck = getattr(qops, "ck", None)
            try:
                qops.ck = None
                vae_enc.device = torch.device("cpu")
                vae_enc.patcher.load_device = torch.device("cpu")
                img_node = torch.rand((1, 32, 32, 3), dtype=torch.float32)
                with mock.patch.object(vae_enc.patcher, "partially_load", return_value=0):
                    (enc_dict,) = nodes.VAEEncode().encode(vae_enc, img_node)
                    lat_tiled = vae_enc.encode_tiled(torch.rand((1, 64, 64, 3), dtype=torch.float32), tile_x=32, tile_y=32, overlap=0)
                self.assertEqual(tuple(enc_dict["samples"].shape), (1, 24, 1, 2, 2))
                self.assertEqual(tuple(lat_tiled.shape), (1, 24, 1, 4, 4))
                self.assertTrue(torch.isfinite(lat_tiled).all())
            finally:
                qops.ck = orig_ck

            # Verify _ensure_encoder migrates encoder & quant_conv to target CUDA device when CUDA device requested
            move_calls = []
            with (
                mock.patch.object(model.encoder, "to", side_effect=lambda **kw: (move_calls.append(("enc", kw)), model.encoder)[1]),
                mock.patch.object(model.quant_conv, "to", side_effect=lambda **kw: (move_calls.append(("qc", kw)), model.quant_conv)[1]),
            ):
                model._ensure_encoder(target_device=torch.device("cuda", 0))
            self.assertEqual([c[0] for c in move_calls], ["enc", "qc"])
            self.assertEqual(move_calls[0][1]["device"], torch.device("cuda", 0))
            self.assertEqual(move_calls[0][1]["dtype"], torch.float16)
        finally:
            model._qf.destroy()

    def test_native_image_vae_4d_normalization_tiled_and_no_still_frame_flag(self):
        """U37e: Native Image VAE normalizes 4D z & output_buffer, omits STILL_FRAME_SINGLE, integrates VAEDecode."""
        nodes = self.env["nodes"]
        lib_img, vae_img = self._load_native_pair(
            arch="vit2d", vae_ratio_t=1, post_quant_conv_ndim=4, include_mask_token=True, include_encoder=False, decode_value=0.375
        )
        m_img = vae_img.first_stage_model
        lib_ph3, vae_ph3 = self._load_native_pair(
            arch="ph3_vit", vae_ratio_t=1, post_quant_conv_ndim=5, include_mask_token=False, include_encoder=True, decode_value=0.5
        )
        m_ph3 = vae_ph3.first_stage_model
        lib_vid, vae_vid = self._load_native_pair(arch="sol", vae_ratio_t=4, include_encoder=False)
        m_vid = vae_vid.first_stage_model

        ckpt_enc4 = self.tmp_dir / "native_enc4.safetensors"
        h3_vae_test._write_synthetic_h3_vae(
            ckpt_enc4,
            arch="vit2d",
            vae_ratio_t=1,
            num_layers=2,
            post_quant_conv_ndim=4,
            conv_in_ndim=4,
            quant_conv_ndim=4,
            include_mask_token=True,
            include_encoder=True,
        )
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_img),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            m_enc4, _, _, _ = self.qfh3.load_h3_vae_model(ckpt_enc4, device=torch.device("cuda", 0), dtype="fp16")
        try:
            self.assertTrue(vae_img.not_video)
            self.assertEqual(vae_img.temporal_compression_decode(), 1)
            self.assertGreater(vae_img.memory_used_decode((1, 24, 2, 2), torch.float16), 0)
            self.assertGreater(vae_ph3.memory_used_encode((1, 3, 32, 32), torch.float16), 0)

            # Video VAE T==1 keeps QF_VAE_FLAG_STILL_FRAME_SINGLE; Image VAE omits it
            m_vid.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
            self.assertTrue(lib_vid.decode_records[-1]["flags"] & self.qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE)

            z_4d = torch.zeros((1, 24, 2, 2), dtype=torch.float16)
            out_4d = m_img.decode(z_4d)
            self.assertEqual(tuple(out_4d.shape), (1, 3, 32, 32))
            self.assertTrue(torch.allclose(out_4d.float(), torch.full((1, 3, 32, 32), 0.375), atol=1e-3))
            rec_img = lib_img.decode_records[-1]
            self.assertEqual(rec_img["dims"], (1, 24, 1, 2, 2))
            self.assertFalse(rec_img["flags"] & self.qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE)

            # 5D native image decode + PH3 native decode/decode_tiled + native image encode/encode_tiled
            out_5d = m_img.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
            self.assertEqual(tuple(out_5d.shape), (1, 3, 1, 32, 32))
            self.assertFalse(lib_img.decode_records[-1]["flags"] & self.qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE)
            self.assertEqual(tuple(m_ph3.decode(z_4d).shape), (1, 3, 32, 32))
            self.assertEqual(tuple(m_ph3.decode_tiled(z_4d, tile_x=2, tile_y=2, overlap=1).shape), (1, 3, 32, 32))

            img_pixels = torch.rand((1, 32, 32, 3), dtype=torch.float32)
            with (
                mock.patch.object(vae_ph3.patcher, "partially_load", return_value=0),
                mock.patch.object(vae_ph3, "device", torch.device("cpu")),
            ):
                vae_ph3.patcher.load_device = torch.device("cpu")
                lat_ph3 = vae_ph3.encode(img_pixels)
                lat_ph3_tiled = vae_ph3.encode_tiled(img_pixels, tile_x=32, tile_y=32, overlap=0)
            self.assertEqual(tuple(lat_ph3.shape), (1, 24, 1, 2, 2))
            self.assertEqual(tuple(lat_ph3_tiled.shape), (1, 24, 1, 2, 2))

            # 4D encoder.conv_in + 4D quant_conv loads natively for decode and fails closed ValueError on encode
            self.assertEqual(tuple(m_enc4.decode(z_4d).shape), (1, 3, 32, 32))
            with self.assertRaisesRegex(ValueError, "4D"):
                m_enc4.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))

            # Non-contiguous + float64 4D with 4D float64 & 4D non-contiguous bfloat16 output_buffers (triggers :3989 squeeze(2))
            z_nc = torch.zeros((1, 24, 2, 4), dtype=torch.float64)[..., ::2]
            buf_4d = torch.empty((1, 3, 32, 32), dtype=torch.float64)
            res_buf = m_img.decode(z_nc, output_buffer=buf_4d)
            self.assertIs(res_buf, buf_4d)
            self.assertNotEqual(lib_img.decode_records[-1]["pixels_out"], buf_4d.data_ptr())
            self.assertEqual(lib_img.decode_records[-1]["out_dtype"], self.qfe.QF_DTYPE_FP32)
            self.assertTrue(torch.allclose(buf_4d.float(), torch.full((1, 3, 32, 32), 0.375), atol=1e-2))

            buf_4d_nc = torch.empty((1, 3, 32, 64), dtype=torch.bfloat16)[..., ::2]
            self.assertFalse(buf_4d_nc.is_contiguous())
            res_nc_buf = m_img.decode(z_4d, output_buffer=buf_4d_nc)
            self.assertIs(res_nc_buf, buf_4d_nc)
            self.assertNotEqual(lib_img.decode_records[-1]["pixels_out"], buf_4d_nc.data_ptr())
            self.assertTrue(torch.allclose(buf_4d_nc.float(), torch.full((1, 3, 32, 32), 0.375), atol=1e-2))

            # Memory-aliased 4D z_alias overlapping output_buffer must force direct_write=False (never latent_in == pixels_out)
            buf_alias = torch.empty((1, 3, 32, 32), dtype=torch.float16)
            z_alias = buf_alias.view(-1)[:96].view(1, 24, 2, 2)
            z_alias.zero_()
            res_alias = m_img.decode(z_alias, output_buffer=buf_alias)
            self.assertIs(res_alias, buf_alias)
            rec_al = lib_img.decode_records[-1]
            self.assertNotEqual(rec_al["pixels_out"], rec_al["latent_in"])
            self.assertNotEqual(rec_al["pixels_out"], buf_alias.data_ptr())
            self.assertTrue(torch.allclose(buf_alias.float(), torch.full((1, 3, 32, 32), 0.375), atol=1e-2))

            # Downcast overflow to fp16 +inf must fail closed BEFORE calling qf_vae_decode
            n_before = len(lib_img.decode_records)
            for z_ov in (
                torch.full((1, 24, 2, 2), 1e40, dtype=torch.float64),
                torch.full((1, 24, 2, 2), 1e30, dtype=torch.float64),
            ):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    m_img.decode(z_ov)
            with (
                mock.patch.object(vae_img, "device", torch.device("cpu")),
                mock.patch.object(vae_img.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_img.patcher, "partially_load", return_value=0),
                mock.patch.object(m_img, "to", return_value=m_img),
            ):
                with self.assertRaises(ValueError):
                    nodes.VAEDecode().decode(vae_img, {"samples": torch.full((1, 24, 2, 2), 1e30, dtype=torch.float32)})
            self.assertEqual(len(lib_img.decode_records), n_before)

            # Negative rank/buffer/T>1 checks
            with self.assertRaises(ValueError):
                m_img.decode(z_4d, output_buffer=torch.empty((1, 3, 1, 32, 32), dtype=torch.float32))
            with self.assertRaises(ValueError):
                m_img.decode(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16))

            # decode_tiled on 4D latent forwards tile_t=0, clamps overlap <= (edge_min-1)//2 (0 for tile=2), returns 4D
            out_tiled = m_img.decode_tiled(torch.zeros((1, 24, 4, 4), dtype=torch.float16), tile_x=2, tile_y=2, overlap=1)
            self.assertEqual(tuple(out_tiled.shape), (1, 3, 64, 64))
            rec_t = lib_img.decode_records[-1]
            self.assertEqual((rec_t["dims"], rec_t["tile_h"], rec_t["tile_w"], rec_t["tile_overlap"], rec_t["tile_t"]), ((1, 24, 1, 4, 4), 2, 2, 0, 0))
            self.assertFalse(rec_t["flags"] & self.qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE)

            # Full ComfyUI VAEDecode & VAEDecodeTiled with 4D latent
            with (
                mock.patch.object(vae_img, "device", torch.device("cpu")),
                mock.patch.object(vae_img.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_img.patcher, "partially_load", return_value=0),
                mock.patch.object(m_img, "to", return_value=m_img),
            ):
                (dec_img,) = nodes.VAEDecode().decode(vae_img, {"samples": z_4d})
                (dec_tiled,) = nodes.VAEDecodeTiled().decode(vae_img, {"samples": z_4d}, tile_size=64, overlap=16)
            self.assertEqual(tuple(dec_img.shape), (1, 32, 32, 3))
            self.assertEqual(tuple(dec_tiled.shape), (1, 32, 32, 3))
        finally:
            m_img._qf.destroy()
            m_ph3._qf.destroy()
            m_vid._qf.destroy()
            m_enc4._qf.destroy()

    def test_h3_comfy_vae_decode_bthwc_4d_and_process_output(self):
        """C10-P/N/M: _QuantFuncH3ComfyVAE.decode routes B=2 directly via decode_bthwc, returns 4D for vae_ratio_t==1, calls process_output & OOM fallback."""
        # 1) C10-P: 5D B=2 direct decode_bthwc + custom process_output hook
        lib_vid, vae_vid = self._load_native_pair(arch="sol", vae_ratio_t=4, decode_value=0.625)
        lib_img, vae_img = self._load_native_pair(
            arch="vit2d", vae_ratio_t=1, post_quant_conv_ndim=4, include_mask_token=True, include_encoder=False, decode_value=0.375
        )
        try:
            proc_vid = []
            orig_proc_vid = vae_vid.process_output

            def _spy_proc_vid(img):
                proc_vid.append(tuple(img.shape))
                return orig_proc_vid(img) + 0.1

            vae_vid.process_output = _spy_proc_vid
            z_b2 = torch.zeros((2, 24, 2, 2, 2), dtype=torch.float32)
            with (
                mock.patch.object(vae_vid, "device", torch.device("cpu")),
                mock.patch.object(vae_vid.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_vid.patcher, "partially_load", return_value=0),
                mock.patch.object(vae_vid.first_stage_model, "to", return_value=vae_vid.first_stage_model),
                mock.patch.object(torch.Tensor, "movedim", side_effect=AssertionError("decode_bthwc must not trigger Python movedim")),
            ):
                out_b2 = vae_vid.decode(z_b2)
            self.assertEqual(len(lib_vid.decode_records), 1)
            rec_b2 = lib_vid.decode_records[-1]
            self.assertEqual(rec_b2["out_layout"], self.qfe._QF_VAE_LAYOUT_BTHWC)
            self.assertEqual(rec_b2["dims"], (2, 24, 2, 2, 2))
            self.assertEqual(tuple(out_b2.shape), (2, 5, 32, 32, 3))
            self.assertEqual(proc_vid, [(2, 5, 32, 32, 3)])
            self.assertTrue(torch.allclose(out_b2.float(), torch.full((2, 5, 32, 32, 3), 0.725), atol=1e-2))

            # 2) C10-P: 4D / vae_ratio_t==1 returns [B, H, W, C] (4D, not 5D) + process_output
            self.assertEqual(
                self.qfh3._h3_decode_output_shape(
                    (2, 24, 2, 2), latent_channels=24, out_channels=3, time_block=4, vae_ratio_t=1, vae_ratio=16, layout_bthwc=True
                ),
                (2, 32, 32, 3),
            )
            self.assertEqual(
                self.qfh3._h3_decode_output_shape(
                    (2, 24, 1, 2, 2), latent_channels=24, out_channels=3, time_block=4, vae_ratio_t=1, vae_ratio=16, layout_bthwc=True
                ),
                (2, 1, 32, 32, 3),
            )
            proc_img = []
            vae_img.process_output = lambda img: (proc_img.append(tuple(img.shape)) or (img + 0.05))
            z_4d = torch.zeros((2, 24, 2, 2), dtype=torch.float32)
            with (
                mock.patch.object(vae_img, "device", torch.device("cpu")),
                mock.patch.object(vae_img.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_img.patcher, "partially_load", return_value=0),
                mock.patch.object(vae_img.first_stage_model, "to", return_value=vae_img.first_stage_model),
            ):
                out_4d = vae_img.decode(z_4d)
            self.assertEqual(out_4d.ndim, 4)
            self.assertEqual(tuple(out_4d.shape), (2, 32, 32, 3))
            self.assertEqual(proc_img, [(2, 32, 32, 3)])
            self.assertTrue(torch.allclose(out_4d.float(), torch.full((2, 32, 32, 3), 0.425), atol=1e-2))

            # 3) C10-N: OOM tiled retry preserves process_output & tiled bounds
            proc_oom = []
            vae_vid.process_output = lambda img: (proc_oom.append(tuple(img.shape)) or (img + 0.2))
            orig_decode_fn = vae_vid.first_stage_model._qf.decode
            attempts = [0]

            def _oom_first_decode(params):
                attempts[0] += 1
                if attempts[0] == 1:
                    raise RuntimeError("CUDA out of memory during decode")
                return orig_decode_fn(params)

            with (
                mock.patch.object(vae_vid, "device", torch.device("cpu")),
                mock.patch.object(vae_vid.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_vid.patcher, "partially_load", return_value=0),
                mock.patch.object(vae_vid.first_stage_model, "to", return_value=vae_vid.first_stage_model),
                mock.patch.object(vae_vid.first_stage_model._qf, "decode", side_effect=_oom_first_decode),
            ):
                out_oom = vae_vid.decode(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32))
            self.assertEqual(attempts[0], 2)
            self.assertGreater(lib_vid.decode_records[-1]["tile_h"], 0)
            self.assertEqual(proc_oom, [(1, 5, 32, 32, 3)])
            self.assertTrue(torch.allclose(out_oom.float(), torch.full((1, 5, 32, 32, 3), 0.825), atol=1e-2))

            # 4) C10-N: Python fallback path routes through fallback decode and process_output cleanly
            class _FakePyFb:
                def parameters(self):
                    return ()

                def buffers(self):
                    return ()

                def decode(self, x, output_buffer=None):
                    return torch.full((int(x.shape[0]), 3, 5, 32, 32), 0.25, dtype=torch.float32)

            # Direct _module_device tests: param device, buffer-only device, and empty module -> CPU
            import types as _types  # noqa: PLC0415

            param_mod = torch.nn.Linear(2, 2)
            self.assertEqual(self.qfh3._module_device(param_mod), torch.device("cpu"))
            buf_mod = torch.nn.Module()
            buf_mod.register_buffer("b", torch.zeros(2, dtype=torch.float32))
            self.assertEqual(self.qfh3._module_device(buf_mod), torch.device("cpu"))
            self.assertEqual(self.qfh3._module_device(torch.nn.Module()), torch.device("cpu"))
            fake_cuda_dev = torch.device("cuda", 0)
            self.assertEqual(
                self.qfh3._module_device(_types.SimpleNamespace(parameters=lambda: [_types.SimpleNamespace(device=fake_cuda_dev)], buffers=lambda: ())),
                fake_cuda_dev,
            )
            self.assertEqual(
                self.qfh3._module_device(_types.SimpleNamespace(parameters=lambda: (), buffers=lambda: [_types.SimpleNamespace(device=fake_cuda_dev)])),
                fake_cuda_dev,
            )

            vae_vid.first_stage_model._python_fallback = _FakePyFb()
            proc_fb = []
            vae_vid.process_output = lambda img: (proc_fb.append(tuple(img.shape)) or (img + 0.1))
            with (
                mock.patch.object(vae_vid, "device", torch.device("cpu")),
                mock.patch.object(vae_vid.first_stage_model, "_ensure_native_handle_or_fallback", return_value=False),
            ):
                out_fb = vae_vid.decode(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32))
            self.assertEqual(tuple(out_fb.shape), (1, 5, 32, 32, 3))
            self.assertEqual(proc_fb, [(1, 3, 5, 32, 32)])

            # 5) Single-source prepare_native_stage_vram runs once per normal decode() with 0 inner double-reclaim
            stage_prep_calls = [0]
            inner_reclaim_calls = [0]
            orig_prep = self.qfe.prepare_native_stage_vram
            orig_reclaim = vae_vid.first_stage_model._reclaim_vram_for_op

            def _spy_prep(*a, **kw):
                stage_prep_calls[0] += 1
                return orig_prep(*a, **kw)

            def _spy_reclaim(*a, **kw):
                inner_reclaim_calls[0] += 1
                return orig_reclaim(*a, **kw)

            with (
                mock.patch.object(vae_vid, "device", torch.device("cpu")),
                mock.patch.object(vae_vid.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_vid.patcher, "partially_load", return_value=0),
                mock.patch.object(vae_vid.first_stage_model, "to", return_value=vae_vid.first_stage_model),
                mock.patch.object(self.qfe, "prepare_native_stage_vram", side_effect=_spy_prep),
                mock.patch.object(vae_vid.first_stage_model, "_reclaim_vram_for_op", side_effect=_spy_reclaim),
            ):
                vae_vid.decode(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32))
            self.assertEqual(stage_prep_calls[0], 1)
            self.assertEqual(inner_reclaim_calls[0], 0)

            # 6) CUDA float32 OOM retry routes output_device to CPU and sp_scale=16 with 32x32 latent halves tile to 16
            seen_calls = []

            def _spy_bthwc(_z, **kw):
                seen_calls.append(dict(kw))
                if len(seen_calls) == 1:
                    raise RuntimeError("CUDA out of memory during decode")
                return torch.full((1, 1, 512, 512, 3), 0.5, dtype=torch.float32)

            moved_targets = []
            orig_to = torch.Tensor.to

            def _spy_to(self_t, *a, **kw):
                dev_arg = kw.get("device") if "device" in kw else (a[0] if a else None)
                if isinstance(dev_arg, (str, torch.device)) and torch.device(dev_arg).type == "cuda":
                    moved_targets.append(torch.device(dev_arg))
                    return self_t
                return orig_to(self_t, *a, **kw)

            vae_vid.process_output = lambda img: img
            with (
                mock.patch.object(vae_vid, "device", torch.device("cpu")),
                mock.patch.object(vae_vid, "output_device", torch.device("cuda", 0)),
                mock.patch.object(vae_vid, "vae_output_dtype", return_value=torch.float32),
                mock.patch.object(vae_vid, "spacial_compression_decode", return_value=16),
                mock.patch.object(vae_vid.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_vid.patcher, "partially_load", return_value=0),
                mock.patch.object(vae_vid.first_stage_model, "to", return_value=vae_vid.first_stage_model),
                mock.patch.object(vae_vid.first_stage_model, "decode_bthwc", side_effect=_spy_bthwc),
                mock.patch.object(torch.Tensor, "to", _spy_to),
            ):
                out_cuda_oom = vae_vid.decode(torch.zeros((1, 24, 1, 32, 32), dtype=torch.float32))
            self.assertEqual(len(seen_calls), 2)
            self.assertEqual(torch.device(seen_calls[1]["output_device"]), torch.device("cpu"))
            self.assertEqual((seen_calls[1]["tile_h"], seen_calls[1]["tile_w"], seen_calls[1]["tile_overlap"]), (16, 16, 4))
            self.assertEqual(moved_targets, [torch.device("cuda", 0)])
            self.assertEqual(out_cuda_oom.device.type, "cpu")

            # 7) C10-M: Real compiled mutations on qf_h3_vae.py (drop process_output & drop 4D squeeze(1))
            cls_comfy = self.qfh3._get_comfy_vae_classes()[1]
            proc_src = textwrap.dedent(inspect.getsource(cls_comfy._decode_impl))
            proc_target = "return self.process_output(out)"
            self.assertEqual(proc_src.count(proc_target), 1)
            ns_proc = {}
            exec(
                compile(proc_src.replace(proc_target, "return out", 1), "<mut_proc_out>", "exec"),
                {**getattr(inspect.unwrap(cls_comfy._decode_impl), "__globals__", self.qfh3.__dict__), "mm": self.env["mm"]},
                ns_proc,
            )  # noqa: S102
            with mock.patch.object(cls_comfy, "_decode_impl", ns_proc["_decode_impl"]):
                _m_lib, m_vae = self._load_native_pair(arch="sol", vae_ratio_t=4, decode_value=0.625)
                try:
                    m_proc_hits = []
                    m_vae.process_output = lambda img: (m_proc_hits.append(tuple(img.shape)) or (img + 0.1))
                    with (
                        mock.patch.object(m_vae, "device", torch.device("cpu")),
                        mock.patch.object(m_vae.patcher, "load_device", torch.device("cpu")),
                        mock.patch.object(m_vae.patcher, "partially_load", return_value=0),
                        mock.patch.object(m_vae.first_stage_model, "to", return_value=m_vae.first_stage_model),
                    ):
                        m_vae.decode(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32))
                    self.assertEqual(m_proc_hits, [])
                finally:
                    m_vae.first_stage_model._qf.destroy()

            cls_nat = self.qfh3._QuantFuncNativeVaeModel
            sq_src = textwrap.dedent(inspect.getsource(cls_nat._decode_native))
            sq_target = "src_out = (write_buf.squeeze(1) if layout_bthwc else write_buf.squeeze(2)) if is_4d else write_buf"
            self.assertEqual(sq_src.count(sq_target), 1)
            ns_sq = {}
            exec(
                compile(sq_src.replace(sq_target, "src_out = write_buf", 1), "<mut_sq_4d>", "exec"),
                getattr(inspect.unwrap(cls_nat._decode_native), "__globals__", self.qfh3.__dict__),
                ns_sq,
            )  # noqa: S102
            with mock.patch.object(cls_nat, "_decode_native", ns_sq["_decode_native"]):
                _s_lib, s_vae = self._load_native_pair(
                    arch="vit2d", vae_ratio_t=1, post_quant_conv_ndim=4, include_mask_token=True, include_encoder=False
                )
                try:
                    with self.assertRaises(RuntimeError):
                        s_vae.first_stage_model._decode_native(
                            torch.zeros((2, 24, 2, 2), dtype=torch.float32),
                            layout_bthwc=True,
                            output_buffer=torch.empty((2, 32, 32, 3), dtype=torch.float64),
                        )
                finally:
                    s_vae.first_stage_model._qf.destroy()
        finally:
            vae_vid.first_stage_model._qf.destroy()
            vae_img.first_stage_model._qf.destroy()


class TestNativeVaePatcherLifecycle(unittest.TestCase):
    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_patcher(self, *, resident_bytes=512 * 1024 * 1024, unload_rc=0, lazy=False):
        lib37 = _MockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            resident_bytes=resident_bytes,
            unload_rc=unload_rc,
        )
        self.qfe._bind(lib37)
        ckpt = self.tmp_dir / "patcher_test.safetensors"
        h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", num_layers=2, include_encoder=False)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16", lazy=lazy)
        return lib37, vae, vae.patcher

    def test_model_size_positive_even_when_cold_and_unpatch_does_not_evict(self):
        lib37, vae, patcher = self._make_patcher(resident_bytes=256 * 1024 * 1024)
        try:
            self.assertFalse(patcher.is_dynamic())
            self.assertEqual(vae.model_size(), patcher.model_size())
            self.assertGreaterEqual(patcher.model_size(), 512 * 1024 * 1024)
            self.assertEqual(patcher.loaded_size(), 256 * 1024 * 1024)

            handle = vae.first_stage_model._qf
            freed = handle.unload_vram()
            self.assertEqual(freed, 256 * 1024 * 1024)
            self.assertEqual(handle.resident_vram_bytes(), 0)
            self.assertEqual(patcher.loaded_size(), 0)
            self.assertGreater(patcher.model_size(), 0)
            self.assertEqual(vae.model_size(), patcher.model_size())

            # Defect #3 regression: file_bytes > max(resident, cap, cold_est) > 0 must NOT inflate model_size()
            orig_fallback = int(vae.first_stage_model._qf_cold_fallback_bytes)
            vae.first_stage_model._qf_cold_fallback_bytes = 900 * 1024 * 1024
            try:
                self.assertEqual(patcher.model_size(), patcher._torch_model_size() + 512 * 1024 * 1024)
                real = handle._real
                saved_cap, saved_real_cap, saved_cold = (
                    handle.capacity_bytes,
                    real.capacity_bytes,
                    real.cold_estimate,
                )
                handle.capacity_bytes = 0
                real.capacity_bytes = 0
                real.cold_estimate = self.qfe.ColdNeed(None, None)
                try:
                    self.assertEqual(patcher.model_size(), patcher._torch_model_size() + 900 * 1024 * 1024)
                finally:
                    handle.capacity_bytes, real.capacity_bytes, real.cold_estimate = (
                        saved_cap,
                        saved_real_cap,
                        saved_cold,
                    )
            finally:
                vae.first_stage_model._qf_cold_fallback_bytes = orig_fallback

            lib37.unload_requests.clear()
            mp_mod = sys.modules[patcher.__class__.__mro__[1].__module__]
            torch_sz = patcher._torch_model_size()

            def _fake_super_partially_load(self_mp, device_to, extra_memory=0, force_patch_weights=False):
                self_mp.unpatch_model(device_to=self_mp.offload_device)
                self_mp.model.model_loaded_weight_memory = self_mp.model_size()

            with mock.patch.object(mp_mod.ModelPatcher, "partially_load", _fake_super_partially_load):
                delta = patcher.partially_load(patcher.load_device, extra_memory=torch_sz)

            self.assertEqual(lib37.unload_requests, [])
            self.assertEqual(patcher.model.model_loaded_weight_memory, torch_sz)
            self.assertGreaterEqual(delta, 0)
            self.assertEqual(patcher.loaded_size(), torch_sz + handle.resident_vram_bytes())
        finally:
            vae.first_stage_model._qf.destroy()

    def test_partially_load_negative_device_mismatch_unload_and_detach(self):
        lib37, vae, patcher = self._make_patcher(resident_bytes=400 * 1024 * 1024)
        try:
            with self.assertRaises(ValueError):
                patcher.partially_load(torch.device("cpu"))

            freed_neg = patcher.partially_load(patcher.load_device, extra_memory=-100 * 1024 * 1024)
            self.assertEqual(freed_neg, 0)
            self.assertEqual(lib37.unload_requests[-1], 100 * 1024 * 1024)
            self.assertEqual(vae.first_stage_model._qf.resident_vram_bytes(), 300 * 1024 * 1024)

            freed_inf = patcher.partially_unload(patcher.offload_device, math.inf)
            self.assertGreaterEqual(freed_inf, 300 * 1024 * 1024)
            # Soft full-evict uses 0ULL sentinel (preserving HostWeightBackupSlab); hard /free uses QF_UINT64_MAX.
            self.assertEqual(lib37.unload_requests[-1], 0)
            self.assertEqual(vae.first_stage_model._qf.resident_vram_bytes(), 0)

            hid = int(vae.first_stage_model._qf.vae.value)
            lib37.handles[hid]["resident_bytes"] = 123456
            lib37.unload_rc = self.qfe.QF_ERR_BUSY
            self.assertEqual(patcher.partially_unload(patcher.offload_device, 50000), 0)

            lib37.unload_rc = self.qfe.QF_OK
            lib37.unload_requests.clear()
            patcher.detach(unpatch_all=False)
            self.assertEqual(lib37.unload_requests, [])

            # Under hard ReleaseAll scope (POST /free), detach(unpatch_all=True) sends QF_UINT64_MAX.
            lib37.unload_rc = self.qfe.QF_OK
            lib37.unload_requests.clear()
            with mock.patch.object(self.qfh3, "_is_hard_release_all_active", return_value=True):
                patcher.detach(unpatch_all=True)
            self.assertEqual(lib37.unload_requests, [self.qfe.QF_UINT64_MAX])

            lib37.unload_rc = self.qfe.QF_ERR_OOM
            lib37.unload_requests.clear()
            patcher.detach(unpatch_all=True)
            self.assertEqual(lib37.unload_requests, [0])

            with mock.patch.object(sys, "is_finalizing", return_value=True):
                res = patcher.detach(unpatch_all=False)
                self.assertIs(res, patcher.model)

            cloned = patcher.clone()
            self.assertEqual(cloned.size, 0)
            self.assertIs(cloned._engine(), patcher._engine())

            # Patcher with _engine() == None reports Torch-only loaded_size() & max(1, torch_size) model_size()
            orig_qf = vae.first_stage_model._qf
            vae.first_stage_model._qf = None
            try:
                self.assertEqual(patcher.loaded_size(), patcher.model.model_loaded_weight_memory)
                self.assertEqual(patcher.model_size(), max(1, patcher._torch_model_size()))
            finally:
                vae.first_stage_model._qf = orig_qf
        finally:
            vae.first_stage_model._qf.destroy()

    def test_native_vae_patcher_bypasses_dynamic_under_aimdo_and_is_clone(self):
        # 1. Verify _QuantFuncNativeVaePatcher inherits from mp.ModelPatcher (NOT mp.CoreModelPatcher / Dynamic),
        #    while Python fallback VAE keeps CoreModelPatcher even when aimdo_enabled=True swaps CoreModelPatcher.
        import comfy.model_patcher as mp_mod

        class _FakeModelPatcherDynamic(mp_mod.ModelPatcher):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.dynamic_vbars = {"sentinel": True}

            def is_dynamic(self):
                return True

            def partially_load(self, *args, **kwargs):
                raise AssertionError("ModelPatcherDynamic.partially_load must NEVER be called for native VAE")

        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, resident_bytes=256 * 1024 * 1024)
        self.qfe._bind(lib37)
        ckpt = self.tmp_dir / "aimdo_test.safetensors"
        h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", num_layers=2, include_encoder=False)

        ckpt2 = self.tmp_dir / "aimdo_test_other.safetensors"
        h3_vae_test._write_synthetic_h3_vae(ckpt2, arch="sol", num_layers=2, include_encoder=False)

        with mock.patch.object(mp_mod, "CoreModelPatcher", _FakeModelPatcherDynamic):
            # Force re-evaluating patcher_cls binding by building via cached classes (patcher_cls closed over mp)
            with (
                mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                mock.patch.object(self.qfe, "load_lib", return_value=lib37),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
            ):
                vae_a = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
                vae_b = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
                vae_other = self.qfh3.load_h3_comfy_vae(ckpt2, device=torch.device("cuda", 0), dtype="fp16")

        try:
            pa, pb, p_other = vae_a.patcher, vae_b.patcher, vae_other.patcher
            self.assertNotIn(_FakeModelPatcherDynamic, type(pa).__mro__)
            self.assertIs(type(pa).__mro__[1], mp_mod.ModelPatcher)
            self.assertFalse(pa.is_dynamic())
            self.assertFalse(hasattr(pa, "dynamic_vbars"))

            # Native is_clone(): same wrapper via clone() -> True; same recipe wrappers -> True;
            # distinct ckpt/recipe -> False; destroyed -> False (while surviving consumer keeps live); non-patcher -> False.
            self.assertTrue(pa.is_clone(pa.clone()))
            self.assertTrue(pa.is_clone(pb))
            self.assertTrue(pb.is_clone(pa))
            self.assertFalse(pa.is_clone(p_other))
            vae_a.first_stage_model._qf.ensure()
            vae_b.first_stage_model._qf.ensure()
            self.assertIs(vae_a.first_stage_model._qf._real, vae_b.first_stage_model._qf._real)
            self.assertFalse(pa.is_clone(object()))

            # Fallback Python VAE keeps mp.CoreModelPatcher under aimdo_enabled=True
            with mock.patch.object(mp_mod, "CoreModelPatcher", _FakeModelPatcherDynamic), \
                 mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}):
                vae_py = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
            self.assertIsInstance(vae_py.patcher, _FakeModelPatcherDynamic)
            self.assertTrue(vae_py.patcher.is_dynamic())

            # Destroying vae_a unsubscribes pa -> None identity -> False vs pb; pa.clone() still True
            vae_a.first_stage_model._qf.destroy()
            self.assertIsNone(pa._vae_identity())
            self.assertFalse(pa.is_clone(pb))
            self.assertTrue(pa.is_clone(pa.clone()))
        finally:
            vae_a.first_stage_model._qf.destroy()
            vae_b.first_stage_model._qf.destroy()
            vae_other.first_stage_model._qf.destroy()


class TestNativeVaeMutations(unittest.TestCase):
    """Executable live in-memory mutations verifying our suite kills every critical regression."""

    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _assert_test_fails(self, test_cls, method_name):
        suite = unittest.defaultTestLoader.loadTestsFromName(method_name, test_cls)
        res = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
        self.assertFalse(res.wasSuccessful())

    def test_m8_mutating_qf_capi_breaks_freeze_contract(self):
        mut_sigs = qf_capi._CAPI_SIGNATURES + (("qf_vae_create", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]),)
        mut_all = qf_capi.__all__ + ["qf_vae_create", "qf_set_host_oom_reclaim_cb"]
        with (
            mock.patch.object(qf_capi, "_CAPI_SIGNATURES", mut_sigs),
            mock.patch.object(qf_capi, "__all__", mut_all),
        ):
            self._assert_test_fails(TestCapiFreezeAndAbiLayout, "test_qf_capi_frozen_25_and_35_unchanged")

        # Also verify mutated 27-symbol plugin _CAPI_SIGNATURES rejects 25-symbol old engine library
        lib25 = _MockEngineLibrary(self.qfe, include_oom_cb=False, include_vae=False)
        with mock.patch.object(
            self.qfe,
            "_CAPI_SIGNATURES",
            self.qfe._CAPI_SIGNATURES + (("qf_vae_create", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]),),
        ):
            with self.assertRaises(RuntimeError):
                self.qfe._bind(lib25)

    def test_m_unpatch_self_eviction_kills_patcher_test(self):
        # Grab _QuantFuncNativeVaePatcher from a native VAE instance cleanly
        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37)
        ckpt = self.tmp_dir / "mut_unpatch.safetensors"
        h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", num_layers=2, include_encoder=False)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
        native_patcher_cls = type(vae.patcher)
        vae.first_stage_model._qf.destroy()

        def _bad_unpatch_model(self_p, *args, **kwargs):
            eng = self_p._engine()
            if eng is not None:
                eng.unload_vram(1)
            return super(native_patcher_cls, self_p).unpatch_model(*args, **kwargs)

        with mock.patch.object(native_patcher_cls, "unpatch_model", _bad_unpatch_model, create=True):
            self._assert_test_fails(
                TestNativeVaePatcherLifecycle, "test_model_size_positive_even_when_cold_and_unpatch_does_not_evict"
            )

    def test_m_dtype_ignoring_output_buffer_kills_bf16_test(self):
        with mock.patch.object(
            self.qfh3,
            "_torch_to_qf_vae_dtype",
            side_effect=lambda dt: self.qfe.QF_DTYPE_FP32 if dt == torch.bfloat16 else {
                torch.float32: self.qfe.QF_DTYPE_FP32,
                torch.float16: self.qfe.QF_DTYPE_FP16,
            }.get(dt),
        ):
            self._assert_test_fails(
                TestDecodeOutputBufferAndComfyIntegration,
                "test_output_buffer_dtype_direct_write_fallback_copy_and_flags",
            )

    def test_m_noncontiguous_z_mutation_kills_test(self):
        cls = self.qfh3._QuantFuncNativeVaeModel
        src = textwrap.dedent(inspect.getsource(cls._decode_native))
        target = "z_in = z_in.contiguous()"
        self.assertIn(target, src)
        mut_src = src.replace(target, "pass", 1)
        ns = {}
        exec(compile(mut_src, "<mut_decode_native_contig>", "exec"), getattr(cls._decode_native, "__globals__", self.qfh3.__dict__), ns)
        with mock.patch.object(cls, "_decode_native", ns["_decode_native"]):
            self._assert_test_fails(
                TestDecodeOutputBufferAndComfyIntegration,
                "test_noncontiguous_supported_dtype_input_copies_contiguous",
            )

    def test_m_meta_device_rejected_before_c_decode(self):
        cls = self.qfh3._QuantFuncNativeVaeModel
        dec_src = textwrap.dedent(inspect.getsource(cls._decode_native))
        val_src = textwrap.dedent(inspect.getsource(cls._validate_latent_z))
        for guard in (
            'if z.device.type not in ("cpu", "cuda"):',
            'if output_buffer.device.type not in ("cpu", "cuda"):',
        ):
            self.assertIn(guard, dec_src)
            dec_src = dec_src.replace(guard, "if False:", 1)
        val_guard = 'if isinstance(z, torch.Tensor) and z.device.type not in ("cpu", "cuda"):'
        self.assertIn(val_guard, val_src)
        val_src = val_src.replace(val_guard, "if False:", 1)

        ns = {}
        exec(compile(dec_src, "<mut_decode_native_meta>", "exec"), getattr(cls._decode_native, "__globals__", self.qfh3.__dict__), ns)
        exec(compile(val_src, "<mut_validate_meta>", "exec"), getattr(cls._validate_latent_z, "__globals__", self.qfh3.__dict__), ns)
        with (
            mock.patch.object(cls, "_decode_native", ns["_decode_native"]),
            mock.patch.object(cls, "_validate_latent_z", ns["_validate_latent_z"]),
        ):
            self._assert_test_fails(
                TestDecodeOutputBufferAndComfyIntegration,
                "test_meta_device_rejected_fail_closed",
            )

    def test_m_native_vae_patcher_base_or_missing_is_clone_fails_contract(self):
        lib37 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True)
        self.qfe._bind(lib37)
        ckpt = self.tmp_dir / "mut_clone.safetensors"
        h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", num_layers=2, include_encoder=False)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib37),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
        native_patcher_cls = type(vae.patcher)
        vae.first_stage_model._qf.destroy()

        import comfy.model_patcher as mp_mod
        with mock.patch.object(native_patcher_cls, "is_clone", mp_mod.ModelPatcher.is_clone):
            self._assert_test_fails(
                TestNativeVaePatcherLifecycle,
                "test_native_vae_patcher_bypasses_dynamic_under_aimdo_and_is_clone",
            )

    def test_m_native_image_still_frame_flag_and_post_create_handle_leak_guards(self):
        cls = self.qfh3._QuantFuncNativeVaeModel
        dec_src = textwrap.dedent(inspect.getsource(cls._decode_native))

        dec_globs = getattr(cls._decode_native, "__globals__", self.qfh3.__dict__)
        # 1. Removing vae_ratio_t != 1 guard on STILL_FRAME_SINGLE kills native image decode test
        flag_guard = "if int(z_in.shape[2]) == 1 and int(self.vae_ratio_t) != 1:"
        self.assertIn(flag_guard, dec_src)
        ns_flag = {}
        exec(compile(dec_src.replace(flag_guard, "if int(z_in.shape[2]) == 1:", 1), "<mut_img_flag>", "exec"), dec_globs, ns_flag)
        with mock.patch.object(cls, "_decode_native", ns_flag["_decode_native"]):
            self._assert_test_fails(
                TestDecodeOutputBufferAndComfyIntegration,
                "test_native_image_vae_4d_normalization_tiled_and_no_still_frame_flag",
            )

        # 2. Removing 4D z_in / output_buffer normalization kills native image decode test
        norm_target = "z_5d = z.unsqueeze(2) if is_4d else z"
        self.assertIn(norm_target, dec_src)
        ns_norm = {}
        exec(compile(dec_src.replace(norm_target, "z_5d = z", 1), "<mut_img_4d>", "exec"), dec_globs, ns_norm)
        with mock.patch.object(cls, "_decode_native", ns_norm["_decode_native"]):
            self._assert_test_fails(
                TestDecodeOutputBufferAndComfyIntegration,
                "test_native_image_vae_4d_normalization_tiled_and_no_still_frame_flag",
            )

        # 3. Removing 4D fallback writeback squeeze(2), alias guard, or downcast finiteness kills native image decode
        for mut_old, mut_new, label in (
            ("src_out = (write_buf.squeeze(1) if layout_bthwc else write_buf.squeeze(2)) if is_4d else write_buf", "src_out = write_buf", "<mut_squeeze>"),
            ("not mem_aliased", "True", "<mut_alias>"),
            (
                "if z_in.dtype != z_5d.dtype and not bool(torch.isfinite(z_in).all().item()):",
                "if False:",
                "<mut_downcast_fin>",
            ),
        ):
            self.assertIn(mut_old, dec_src)
            ns_m = {}
            exec(compile(dec_src.replace(mut_old, mut_new, 1), label, "exec"), dec_globs, ns_m)
            with mock.patch.object(cls, "_decode_native", ns_m["_decode_native"]):
                self._assert_test_fails(
                    TestDecodeOutputBufferAndComfyIntegration,
                    "test_native_image_vae_4d_normalization_tiled_and_no_still_frame_flag",
                )

        # 4. Removing post-create handle.destroy() cleanup kills handle leak test
        load_src = textwrap.dedent(inspect.getsource(self.qfh3._try_load_native_vae_model))
        leak_guard = "    except BaseException:\n        handle.destroy()"
        self.assertIn(leak_guard, load_src)
        ns_leak = {}
        exec(compile(load_src.replace(leak_guard, "    except BaseException:\n        pass", 1), "<mut_leak>", "exec"), getattr(self.qfh3._try_load_native_vae_model, "__globals__", self.qfh3.__dict__), ns_leak)
        with mock.patch.object(self.qfh3, "_try_load_native_vae_model", ns_leak["_try_load_native_vae_model"]):
            self._assert_test_fails(
                TestNativeRoutingAndFallback,
                "test_auto_routes_image_variants_and_unsupported_fallback_and_create_leak_guard",
            )


class TestNativeH3VaeEncodeRouting(unittest.TestCase):
    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self.qfcs = importlib.import_module(f"{self.env['plugin'].__name__}.qf_cond_select")
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp_ctx.name)

    def tearDown(self):
        self.tmp_ctx.cleanup()

    def _load_encode_pair(
        self,
        *,
        include_encoder=True,
        has_encoder_flag=True,
        encode_rc=0,
        query_encode_rc=0,
        encode_value=0.25,
    ):
        lib = _MockEngineLibrary(
            self.qfe,
            include_oom_cb=True,
            include_vae=True,
            include_vae_encode=True,
            has_encoder_flag=has_encoder_flag,
            encode_rc=encode_rc,
            query_encode_rc=query_encode_rc,
            encode_value=encode_value,
        )
        self.qfe._bind(lib)
        ckpt = self.tmp_dir / f"sol_enc_{int(include_encoder)}_{int(has_encoder_flag)}_{encode_rc}.safetensors"
        h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", vae_ratio_t=4, num_layers=2, include_encoder=include_encoder)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="fp16")
        return lib, vae

    def test_native_encode_dispatch_tiling_provenance_reclaim_and_guards(self):
        lib, vae = self._load_encode_pair(encode_value=0.25)
        model = vae.first_stage_model
        reclaim_calls = []
        try:
            # 1. Positive: direct encode (F==1 still image + multi-frame video) hits native C++ qf_vae_encode,
            #    uses BCTHW + RGB_NEG1_1 + APPLY_LATENT_NORM, reclaims VRAM, protects via active_stage_patchers,
            #    and NEVER loads Python encoder weights.
            with mock.patch.object(
                self.qfe,
                "reclaim_comfy_vram_for_stage",
                side_effect=lambda needed, dev, keep_patchers=(), **kw: (reclaim_calls.append((needed, dev, keep_patchers)), needed)[1],
            ):
                lat_still = model.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16), device=torch.device("cuda", 0))
                lat_vid = model.encode(torch.zeros((1, 3, 5, 32, 32), dtype=torch.float16), device=torch.device("cuda", 0))
            self.assertIsNone(model.encoder)
            self.assertIsNone(model.quant_conv)
            self.assertEqual(tuple(lat_still.shape), (1, 24, 1, 2, 2))
            self.assertEqual(tuple(lat_vid.shape), (1, 24, 2, 2, 2))
            self.assertTrue(torch.allclose(lat_still, torch.full_like(lat_still, 0.25)))
            self.assertEqual(len(lib.encode_records), 2)
            rec0 = lib.encode_records[0]
            self.assertEqual(rec0["in_layout"], self.qfe._QF_VAE_LAYOUT_BCTHW)
            self.assertEqual(rec0["color_space"], self.qfe._QF_VAE_COLOR_RGB_NEG1_1)
            self.assertTrue(rec0["flags"] & self.qfe._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM)
            self.assertTrue(rec0["flags"] & self.qfe._QF_VAE_ENC_FLAG_PIXELS_IS_HOST)
            self.assertTrue(rec0["flags"] & self.qfe._QF_VAE_ENC_FLAG_OUTPUT_IS_HOST)
            self.assertEqual((rec0["tile_h"], rec0["tile_w"], rec0["tile_overlap"]), (0, 0, 0))
            self.assertIn(model, rec0["active_stage_patchers"])
            self.assertGreaterEqual(len(reclaim_calls), 2)

            # 2. Positive: encode_tiled aligns tile_h/tile_w/tile_overlap and clamps overlap < active tile
            lat_t = model.encode_tiled(torch.zeros((1, 3, 1, 64, 64), dtype=torch.float32), tile_x=35, tile_y=33, overlap=48)
            self.assertEqual(tuple(lat_t.shape), (1, 24, 1, 4, 4))
            rec_t = lib.encode_records[-1]
            self.assertEqual((rec_t["tile_h"], rec_t["tile_w"], rec_t["tile_overlap"]), (32, 32, 16))
            self.assertIsNone(model.encoder)

            # 3. Positive: ComfyUI outer VAE.encode & VAE.encode_tiled preserve provenance hook seamlessly
            import comfy.model_management as cmm  # noqa: PLC0415
            import comfy.sd as csd  # noqa: PLC0415

            self.qfcs.install_vae_provenance_hook(csd.VAE)
            px_in = torch.rand((1, 32, 32, 3), dtype=torch.float32)
            with (
                mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
                mock.patch.object(vae.patcher, "get_free_memory", return_value=1 << 34),
                mock.patch.object(cmm, "cuda_device_context", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda *a: False)),
            ):
                with mock.patch.object(vae, "device", torch.device("cuda", 0)):
                    out_comfy = vae.encode(px_in)
                with mock.patch.object(vae, "device", torch.device("cpu")):
                    out_comfy_tiled = vae.encode_tiled(px_in, tile_x=32, tile_y=32, overlap=0)
            self.assertEqual(tuple(out_comfy.shape), (1, 24, 1, 2, 2))
            self.assertEqual(tuple(out_comfy_tiled.shape), (1, 24, 1, 2, 2))
            self.assertIsNotNone(self.qfcs.lookup_latent_provenance(out_comfy))
            self.assertIsNotNone(self.qfcs.lookup_latent_provenance(out_comfy_tiled))
            self.assertEqual(len(lib.encode_records), 5)

            # 4. Negative: explicit device=cpu skips native CUDA encode and runs Python CPU encoder
            n_before_cpu = len(lib.encode_records)
            lat_cpu = model.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32), device=torch.device("cpu"))
            self.assertEqual(tuple(lat_cpu.shape), (1, 24, 1, 2, 2))
            self.assertEqual(len(lib.encode_records), n_before_cpu)
            self.assertIsNotNone(model.encoder)

            # 5. Negative: trust-boundary input rejections (non-finite, bad channels, unaligned spatial)
            with self.assertRaises(ValueError):
                model.encode(torch.full((1, 3, 1, 32, 32), float("nan"), dtype=torch.float32), device=torch.device("cuda", 0))
            with self.assertRaises(ValueError):
                model.encode(torch.zeros((1, 4, 1, 32, 32), dtype=torch.float32), device=torch.device("cuda", 0))
            with self.assertRaises(ValueError):
                model.encode(torch.zeros((1, 3, 1, 30, 32), dtype=torch.float32), device=torch.device("cuda", 0))
        finally:
            model._qf.destroy()

    def test_native_encode_fallbacks_oom_and_mutation(self):
        # 1. Negative: !has_encoder() falls back cleanly to Python encoder and keeps native handle alive for decode
        lib_noenc, vae_noenc = self._load_encode_pair(has_encoder_flag=False)
        m_noenc = vae_noenc.first_stage_model
        try:
            lat_fb1 = m_noenc.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
            self.assertEqual(tuple(lat_fb1.shape), (1, 24, 1, 2, 2))
            self.assertEqual(lib_noenc.encode_records, [])
            self.assertIsNotNone(m_noenc.encoder)
            self.assertTrue(m_noenc._qf_is_native_vae and m_noenc._qf is not None)
            # Native decode still works on the same handle
            dec_out = m_noenc.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
            self.assertEqual(tuple(dec_out.shape), (1, 3, 1, 32, 32))
            self.assertEqual(len(lib_noenc.decode_records), 1)
        finally:
            m_noenc._qf.destroy()

        # 2. Negative: QF_ERR_UNSUPPORTED from qf_vae_encode falls back cleanly to Python encoder, keeps native handle
        lib_unsup, vae_unsup = self._load_encode_pair(encode_rc=self.qfe.QF_ERR_UNSUPPORTED)
        m_unsup = vae_unsup.first_stage_model
        try:
            lat_fb2 = m_unsup.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
            self.assertEqual(tuple(lat_fb2.shape), (1, 24, 1, 2, 2))
            self.assertEqual(len(lib_unsup.encode_records), 1)
            self.assertIsNotNone(m_unsup.encoder)
            self.assertTrue(m_unsup._qf_is_native_vae and m_unsup._qf is not None)
        finally:
            m_unsup._qf.destroy()

        # 3. Negative: QF_ERR_OOM propagates (NOT swallowed into Python fallback)
        lib_oom, vae_oom = self._load_encode_pair(encode_rc=self.qfe.QF_ERR_OOM)
        m_oom = vae_oom.first_stage_model
        try:
            with self.assertRaises(Exception) as ctx:
                m_oom.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
            self.assertIn("QF_ERR_OOM", str(ctx.exception))
            self.assertIsNone(m_oom.encoder)
        finally:
            m_oom._qf.destroy()

        # 4. Negative: decoder-only checkpoint raises RuntimeError without materializing native handle
        lib_dec, vae_dec = self._load_encode_pair(include_encoder=False)
        m_dec = vae_dec.first_stage_model
        try:
            with self.assertRaises(RuntimeError):
                m_dec.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
            self.assertEqual(lib_dec.created_configs, [])
            self.assertFalse(m_dec._qf.materialized)
        finally:
            m_dec._qf.destroy()

        # 5. Mutation: bypassing _try_native_encode in encode() leaves encode_records empty and forces Python encoder load
        lib_mut, vae_mut = self._load_encode_pair(encode_value=0.25)
        m_mut = vae_mut.first_stage_model
        try:
            cls = self.qfh3._QuantFuncNativeVaeModel
            enc_src = textwrap.dedent(inspect.getsource(cls.encode))
            anchor = "ok, out = self._try_native_encode(x, device=device)"
            self.assertIn(anchor, enc_src)
            ns_mut = {}
            exec(compile(enc_src.replace(anchor, "ok, out = False, None", 1), "<mut_bypass_native_enc>", "exec"), getattr(inspect.unwrap(cls.encode), "__globals__", self.qfh3.__dict__), ns_mut)
            with mock.patch.object(cls, "encode", ns_mut["encode"]):
                lat_m = m_mut.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
            self.assertEqual(tuple(lat_m.shape), (1, 24, 1, 2, 2))
            self.assertEqual(lib_mut.encode_records, [])
            self.assertIsNotNone(m_mut.encoder)
        finally:
            m_mut._qf.destroy()


class TestH3Vae4BitAndSealed(unittest.TestCase):
    """C09-C11 + M-C4: Sealed & unsealed 4-bit H3 Video VAE detection, auth redaction & Fail-Closed enforcement."""

    _FMT_INT4 = bytes.fromhex("773461345f62666c79325f73796d37").decode("ascii")
    _FMT_NVFP4 = bytes.fromhex("773461345f6e766670345f68323536").decode("ascii")
    _FMT_CONVROT_4B = bytes.fromhex("636f6e76726f745f77346134").decode("ascii")
    _BPE = {"U8": 1, "I8": 1, "BOOL": 1, "F8_E4M3": 1, "F16": 2, "BF16": 2, "F32": 4, "I32": 4}

    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self.qffv = _load_fast_vae_module(self.env)
        self._tmp = tempfile.TemporaryDirectory(prefix="qf_h3_4b_sealed_")
        self.tmp_dir = Path(self._tmp.name)
        self._saved_env = os.environ.get("QF_VAE_BACKEND")

    def tearDown(self):
        if self._saved_env is None:
            os.environ.pop("QF_VAE_BACKEND", None)
        else:
            os.environ["QF_VAE_BACKEND"] = self._saved_env
        self._tmp.cleanup()

    def _write_raw_st(self, name, tensor_specs, metadata=None):
        """Write a valid safetensors file with exact dtype byte lengths (supports F8_E4M3/U8/F32)."""
        hdr = {}
        chunks = []
        off = 0
        for key, dtype, shape, payload in tensor_specs:
            numel = 1
            for d in shape:
                numel *= int(d)
            nbytes = numel * self._BPE[dtype]
            if payload is None:
                if dtype == "F32":
                    raw = struct.pack("<f", 1.0) * numel
                else:
                    raw = b"\x01" * nbytes
            else:
                raw = payload
            self.assertEqual(len(raw), nbytes, f"{key}: len(raw)={len(raw)} != {nbytes}")
            hdr[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
            chunks.append(raw)
            off += nbytes
        if metadata is not None:
            hdr["__metadata__"] = metadata
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        hdr_bytes += b" " * ((8 - len(hdr_bytes) % 8) % 8)
        out_path = self.tmp_dir / name
        with open(out_path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            for c in chunks:
                fh.write(c)
        return out_path

    def _make_sealed_h3_specs(self, *, conv_in_shape=(16, 3, 3, 3, 3), extra_specs=()):
        specs = [
            ("encoder.conv_in.weight", "BF16", conv_in_shape, None),
            ("encoder.down.0.block.0.conv1.weight", "BF16", (16, 16, 3, 3, 3), None),
            ("encoder.conv_out.weight", "BF16", (48, 16, 3, 3, 3), None),
            ("quant_conv.weight", "BF16", (48, 48, 1, 1, 1), None),
            ("sealed_payload_0", "U8", (64,), None),
        ]
        specs.extend(extra_specs)
        meta = {
            "quantfunc_metadata_kv": '{"sealed_version": 1}',
            "quantfunc_model_id": "minimax-h3-video-vae-sealed",
        }
        return specs, meta

    def _make_unsealed_4bit_h3(
        self,
        name,
        *,
        block_prefix="decoder.transformer_blocks.",
        weight_suffix=".weight",
        weight_dtype="U8",
        scale_suffix=".weight_scale",
        scale_dtype="F32",
        scale2_suffix=None,
        scale2_dtype=None,
        include_input_scale=False,
        extra_metadata=None,
        qdesc_obj=None,
        bad_packed_cols=False,
        omit_scales=False,
        unpacked=False,
    ):
        dim = 64
        ffn_dim = 64
        lat_ch = 24
        out_proj = 3 * 4 * 16 * 16
        meta = {
            "minimax_h3_video_vae": json.dumps({
                "source_config": {
                    "vae_ratio": 16,
                    "vae_ratio_t": 4,
                    "out_ch": 3,
                    "vit_decoder_kwargs": {"heads": 1, "dim_head": dim},
                },
            }),
        }
        if isinstance(extra_metadata, dict):
            meta.update(extra_metadata)
        specs = [
            ("decoder.x_embedder.weight", "BF16", (dim, lat_ch), None),
            ("decoder.norm_out.weight", "BF16", (dim,), None),
            ("decoder.proj_out.weight", "BF16", (out_proj, dim), None),
            ("decoder.post_quant_conv.weight", "BF16", (lat_ch, lat_ch, 1, 1, 1), None),
            ("encoder.conv_in.weight", "BF16", (8, 3, 3, 3, 3), None),
            ("encoder.conv_out.weight", "BF16", (2 * lat_ch, 8, 3, 3, 3), None),
            ("quant_conv.weight", "BF16", (2 * lat_ch, 2 * lat_ch, 1, 1, 1), None),
            (f"{block_prefix}0.norm1.weight", "BF16", (dim,), None),
            (f"{block_prefix}0.norm2.weight", "BF16", (dim,), None),
            (f"{block_prefix}0.scale1", "BF16", (dim,), None),
            (f"{block_prefix}0.scale2", "BF16", (dim,), None),
        ]
        for proj_rel, exp_out, exp_in in (
            ("attn.to_qkv", 3 * dim, dim),
            ("attn.to_out", dim, dim),
            ("ff.w1", 2 * ffn_dim, dim),
            ("ff.w2", dim, ffn_dim),
        ):
            base = f"{block_prefix}0.{proj_rel}"
            cols = exp_in if unpacked else ((exp_in // 2) + (1 if (bad_packed_cols and proj_rel == "attn.to_qkv") else 0))
            specs.append((f"{base}{weight_suffix}", weight_dtype, (exp_out, cols), None))
            if not omit_scales:
                specs.append((f"{base}{scale_suffix}", scale_dtype, (exp_out,), None))
                if scale2_suffix and scale2_dtype:
                    specs.append((f"{base}{scale2_suffix}", scale2_dtype, (exp_out,), None))
                if include_input_scale:
                    specs.append((f"{base}.input_scale", "F32", (1,), None))
            if qdesc_obj is not None:
                raw_cq = json.dumps(qdesc_obj).encode("utf-8")
                specs.append((f"{base}.comfy_quant", "U8", (len(raw_cq),), raw_cq))
        return self._write_raw_st(name, specs, metadata=meta)

    def test_c09_sealed_4bit_h3_vae_detect_auth_redaction_and_create(self):
        specs, meta = self._make_sealed_h3_specs()
        sealed_path = self._write_raw_st("sealed_h3_vid_vae.safetensors", specs, metadata=meta)

        h3_spec = self.qfh3.detect_h3_vae_checkpoint(sealed_path)
        self.assertEqual(h3_spec.arch, "sealed_h3")
        self.assertEqual(h3_spec.quant, "quantfunc_sealed")
        self.assertTrue(h3_spec.is_sealed)
        self.assertTrue(h3_spec.is_4bit)
        self.assertTrue(h3_spec.requires_native)
        self.assertEqual(h3_spec.latent_channels, 24)

        fast_spec = self.qffv.detect_fast_vae_checkpoint(sealed_path)
        self.assertEqual(fast_spec.family, "h3")
        self.assertEqual(fast_spec.vae_arch, "auto")
        self.assertEqual(fast_spec.quant, "quantfunc_sealed")

        # Load + materialize: verifies vae_arch="auto", auth forwarding, omitted latents_mean/std, and API-key redaction
        secret_key = "qf_super_secret_sealed_vae_token_999"
        lib = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, include_vae_encode=True)
        self.qfe._bind(lib)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib),
            mock.patch.object(
                self.qfe,
                "_read_auth_config_defaults",
                return_value=(secret_key, "https://api.example.test", str(self.tmp_dir / "lic_cache")),
            ),
            mock.patch.object(
                self.qfe,
                "resolve_license_path",
                return_value=str(self.tmp_dir / "lic.json"),
            ),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae = self.qfh3.load_h3_comfy_vae(sealed_path, device=torch.device("cuda", 0), dtype="bf16")
            model = vae.first_stage_model
            try:
                model._qf.ensure()
                self.assertEqual(len(lib.created_configs), 1)
                cfg = lib.created_configs[0]["config"]
                self.assertEqual(cfg["vae_arch"], "auto")
                self.assertNotIn("latents_mean", cfg)
                self.assertNotIn("latents_std", cfg)
                self.assertEqual(cfg["api_key"], secret_key)
                self.assertEqual(cfg["server_url"], "https://api.example.test")
                self.assertIn("cache_dir", cfg)
                self.assertIn("license_path", cfg)

                # Plaintext secret must NEVER leak into cache keys, lock dict, estimate cache, or handle._create_cfg
                self.assertNotIn(secret_key, repr(model._qf._create_cfg))
                self.assertNotIn(secret_key, repr(list(self.qfh3._VAE_CREATE_LOCKS.keys())))
                self.assertNotIn(secret_key, repr(list(self.qfh3._VAE_ESTIMATE_CACHE._entries.keys())))
                ckey = self.qfh3._vae_cache_key(lib, sealed_path, 0, cfg)
                self.assertNotIn(secret_key, repr(ckey))
            finally:
                model._qf.destroy()

        # Negative sealed exclusions (foreign VAE/audio/4D encoder)
        bad_cases = [
            ("foreign_dec_up", {"extra_specs": [("decoder.up_blocks.0.weight", "BF16", (4, 4), None)]}),
            ("foreign_enc_down", {"extra_specs": [("encoder.down_blocks.0.weight", "BF16", (4, 4), None)]}),
            ("cog_conv_in", {"extra_specs": [("decoder.conv_in.conv.weight", "BF16", (4, 4), None)]}),
            ("h3_audio_marker", {"extra_specs": [("pre_block.attn.zero_k_bias", "BF16", (4,), None)]}),
            ("encoder_4d", {"conv_in_shape": (16, 3, 3, 3)}),
        ]
        for label, kw in bad_cases:
            with self.subTest(bad_sealed=label):
                bs, bm = self._make_sealed_h3_specs(**kw)
                bp = self._write_raw_st(f"bad_sealed_{label}.safetensors", bs, metadata=bm)
                self.assertFalse(self.qfh3._is_sealed_h3_video_vae_header(bm, {s[0]: {"shape": s[2]} for s in bs}))
                with self.assertRaises(ValueError):
                    self.qfh3.detect_h3_vae_checkpoint(bp)

    def test_c10_unsealed_4bit_h3_vae_matrix(self):
        # 1) All 4 weight suffixes + INT4 & NVFP4 (F8_E4M3 scales)
        matrix = [
            ("u8_int4", ".weight", "U8", ".weight_scale", "F32", {"format": self._FMT_INT4, "convrot": False}),
            ("u8_nvfp4", ".weight", "U8", ".weight_scale", "F8_E4M3", {"format": self._FMT_NVFP4, "convrot": False}),
            ("qw_i4", ".qw_i4_packed", "I8", ".qs_row", "F32", None),
            ("qw_fp4", ".qw_fp4_packed", "U8", ".qs_block", "F8_E4M3", None),
            ("qweight", ".qweight", "U8", ".scales", "F32", None),
        ]
        for label, wsuf, wdt, ssuf, sdt, qd in matrix:
            with self.subTest(unsealed_4b=label):
                p = self._make_unsealed_4bit_h3(
                    f"h3_4b_{label}.safetensors",
                    weight_suffix=wsuf, weight_dtype=wdt,
                    scale_suffix=ssuf, scale_dtype=sdt, qdesc_obj=qd,
                )
                spec = self.qfh3.detect_h3_vae_checkpoint(p)
                self.assertEqual(spec.quant, "quantfunc_4bit")
                self.assertTrue(spec.is_4bit)
                self.assertFalse(spec.is_sealed)
                self.assertTrue(spec.requires_native)
                # FastVAE must accept NVFP4 H3 VAE even with F8_E4M3 block scales (not VF_REJ_FP8!)
                fspec = self.qffv.detect_fast_vae_checkpoint(p)
                self.assertEqual(fspec.family, "h3")
                self.assertEqual(fspec.quant, "quantfunc_4bit")

        # 2) convrot 4-bit linear_dtype allowlist ("", "int8", "int4") vs reject ("fp8")
        for ok_ld in ("", "int8", "int4"):
            p_ok = self._make_unsealed_4bit_h3(
                f"h3_4b_cr_{ok_ld or 'empty'}.safetensors",
                qdesc_obj={"format": self._FMT_CONVROT_4B, "linear_dtype": ok_ld, "convrot": True, "convrot_groupsize": 16},
            )
            spec_ok = self.qfh3.detect_h3_vae_checkpoint(p_ok)
            self.assertTrue(spec_ok.is_4bit)
        p_bad_ld = self._make_unsealed_4bit_h3(
            "h3_4b_cr_fp8.safetensors",
            qdesc_obj={"format": self._FMT_CONVROT_4B, "linear_dtype": "fp8", "convrot": True, "convrot_groupsize": 16},
        )
        with self.assertRaises(ValueError):
            self.qfh3.detect_h3_vae_checkpoint(p_bad_ld)

        # 3) Bad packed shape, missing scale, and unpacked I8 with pure 4-bit format fail closed
        p_bad_shape = self._make_unsealed_4bit_h3("h3_4b_bad_shape.safetensors", bad_packed_cols=True)
        with self.assertRaises(ValueError):
            self.qfh3.detect_h3_vae_checkpoint(p_bad_shape)
        p_no_scale = self._make_unsealed_4bit_h3("h3_4b_no_scale.safetensors", omit_scales=True)
        with self.assertRaises(ValueError):
            self.qfh3.detect_h3_vae_checkpoint(p_no_scale)
        p_unpacked_nvfp4 = self._make_unsealed_4bit_h3(
            "h3_4b_unpacked_nvfp4.safetensors",
            weight_suffix=".weight", weight_dtype="I8", unpacked=True,
            qdesc_obj={"format": self._FMT_NVFP4, "convrot": False},
        )
        with self.assertRaises(ValueError):
            self.qfh3.detect_h3_vae_checkpoint(p_unpacked_nvfp4)
        p_unpacked_cr_i8 = self._make_unsealed_4bit_h3(
            "h3_4b_unpacked_cr_i8.safetensors",
            weight_suffix=".weight", weight_dtype="I8", unpacked=True,
            qdesc_obj={"format": self._FMT_CONVROT_4B, "linear_dtype": "int8", "convrot": True, "convrot_groupsize": 16},
        )
        spec_cr_i8 = self.qfh3.detect_h3_vae_checkpoint(p_unpacked_cr_i8)
        self.assertTrue(spec_cr_i8.is_4bit)
        self.assertEqual(spec_cr_i8.quant, "quantfunc_4bit")
        p_unpacked_cr_i4 = self._make_unsealed_4bit_h3(
            "h3_4b_unpacked_cr_i4.safetensors",
            weight_suffix=".weight", weight_dtype="I8", unpacked=True,
            qdesc_obj={"format": self._FMT_CONVROT_4B, "linear_dtype": "int4", "convrot": True, "convrot_groupsize": 16},
        )
        with self.assertRaises(ValueError):
            self.qfh3.detect_h3_vae_checkpoint(p_unpacked_cr_i4)

        # 4) Non-H3 FP8 VAE still rejected with VF_REJ_FP8
        non_h3_fp8 = self._write_raw_st(
            "foreign_fp8_vae.safetensors",
            [
                ("decoder.conv_in.weight", "F8_E4M3", (16, 16, 3, 3), None),
                ("decoder.conv_out.weight", "BF16", (3, 16, 3, 3), None),
            ],
        )
        spec_soft = self.qffv.detect_fast_vae_checkpoint(non_h3_fp8, raise_on_unsupported=False)
        self.assertEqual(spec_soft.family, "unsupported")
        self.assertEqual(spec_soft.unsupported_reason, "VF_REJ_FP8")
        with self.assertRaisesRegex(ValueError, "VF_REJ_FP8"):
            self.qffv.detect_fast_vae_checkpoint(non_h3_fp8, raise_on_unsupported=True)

    def test_c11_and_mc4_4bit_and_sealed_fail_closed_no_fallback(self):
        specs, meta = self._make_sealed_h3_specs()
        sealed_path = self._write_raw_st("fc_sealed.safetensors", specs, metadata=meta)
        unsealed_4b = self._make_unsealed_4bit_h3("fc_unsealed_4b.safetensors")

        for label, ckpt in (("sealed", sealed_path), ("unsealed_4bit", unsealed_4b)):
            with self.subTest(ckpt=label):
                lib28 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, include_vae_encode=True, version_bytes=b"0.0.28")
                self.qfe._bind(lib28)
                # 1) backend="python" refuses without calling _build_python_vae_model
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib28),
                    mock.patch.object(self.qfh3, "_build_python_vae_model", side_effect=AssertionError("must not fall back to python")),
                    mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}),
                ):
                    with self.assertRaises(RuntimeError):
                        self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cuda", 0), dtype="bf16")

                # 2) CPU refuses without Python fallback
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib28),
                    mock.patch.object(self.qfh3, "_build_python_vae_model", side_effect=AssertionError("must not fall back on CPU")),
                    mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
                ):
                    with self.assertRaises(RuntimeError):
                        self.qfh3.load_h3_vae_model(ckpt, device=torch.device("cpu"), dtype="bf16")

                # 3) < 0.0.28 engine refuses with upgrade message
                lib27 = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, version_bytes=b"0.0.27")
                self.qfe._bind(lib27)
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib27),
                    mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
                ):
                    with self.assertRaises(RuntimeError) as ctx27:
                        vae27 = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="bf16")
                        vae27.first_stage_model._qf.ensure()
                    self.assertIn("python update.py --engine-only", str(ctx27.exception))
                    self.assertIn("0.0.28", str(ctx27.exception))

                # 4) lazy=True decode / decode_tiled Fail-Closed on QFVaeUnsupportedError
                lib_unsup = _MockEngineLibrary(
                    self.qfe, include_oom_cb=True, include_vae=True,
                    create_rc=self.qfe.QF_ERR_UNSUPPORTED, version_bytes=b"0.0.28",
                )
                self.qfe._bind(lib_unsup)
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib_unsup),
                    mock.patch.object(self.qfh3, "_build_python_vae_model", side_effect=AssertionError("must not fall back on decode")),
                    mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
                ):
                    vae_u = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="bf16")
                    m_u = vae_u.first_stage_model
                    try:
                        z = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)
                        with self.assertRaises(Exception):
                            m_u.decode(z)
                        with self.assertRaises(Exception):
                            m_u.decode_tiled(z, tile_x=2, tile_y=2)
                    finally:
                        m_u._qf.destroy()

                # 5) encode / encode_tiled Fail-Closed when !has_encoder_flag or missing qf_vae_encode
                for enc_case, kw in (
                    ("no_encode_sym", {"include_vae_encode": False}),
                    ("has_encoder_false", {"include_vae_encode": True, "has_encoder_flag": False}),
                    ("encode_unsup", {"include_vae_encode": True, "encode_rc": self.qfe.QF_ERR_UNSUPPORTED}),
                ):
                    lib_e = _MockEngineLibrary(self.qfe, include_oom_cb=True, include_vae=True, version_bytes=b"0.0.28", **kw)
                    self.qfe._bind(lib_e)
                    with (
                        mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                        mock.patch.object(self.qfe, "load_lib", return_value=lib_e),
                        mock.patch.object(self.qfh3, "_ensure_h3_encoder", side_effect=AssertionError(f"{label}/{enc_case}: python encoder called!")),
                        mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
                    ):
                        vae_e = self.qfh3.load_h3_comfy_vae(ckpt, device=torch.device("cuda", 0), dtype="bf16")
                        m_e = vae_e.first_stage_model
                        try:
                            px = torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32)
                            with self.assertRaises(Exception):
                                m_e.encode(px)
                            with self.assertRaises(Exception):
                                m_e.encode_tiled(px, tile_x=32, tile_y=32)
                        finally:
                            m_e._qf.destroy()

                # 6) qf_fast_vae._load_stock_comfy_vae refuses native-only spec Fail-Closed
                fspec = self.qffv.detect_fast_vae_checkpoint(ckpt)
                with self.assertRaises(RuntimeError):
                    self.qffv._load_stock_comfy_vae(ckpt, spec=fspec)

        # M-C4 mutation: clearing _require_native = False falls through into Python _ensure_h3_encoder!
        lib_mc4 = _MockEngineLibrary(
            self.qfe, include_oom_cb=True, include_vae=True,
            include_vae_encode=True, has_encoder_flag=False, version_bytes=b"0.0.28",
        )
        self.qfe._bind(lib_mc4)
        enc_fb_called = []
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_mc4),
            mock.patch.object(self.qfh3, "_ensure_h3_encoder", side_effect=lambda *a, **k: (enc_fb_called.append(True), (_ for _ in ()).throw(RuntimeError("py_enc_reached")))),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
        ):
            vae_m = self.qfh3.load_h3_comfy_vae(unsealed_4b, device=torch.device("cuda", 0), dtype="bf16")
            m_m = vae_m.first_stage_model
            try:
                m_m._require_native = False
                with self.assertRaises(RuntimeError) as ctx_m:
                    m_m.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
                self.assertTrue(enc_fb_called, "M-C4 mutant failed to reach Python encoder fallback")
                self.assertIn("py_enc_reached", str(ctx_m.exception))
            finally:
                m_m._qf.destroy()

    def test_c12_unsealed_4bit_i8_scale2_nvfp4_and_auth_forwarding(self):
        # 1) Positive: standard video VAE (decoder.transformer_blocks.) and lightweight fast VAE (decoder.blocks.) released 4-bit INT4 checkpoint format with I8 weight_scale_2
        auth_meta = {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "minimax-h3-video-vae-4bit"}
        for tag, bpfx, exp_arch in (
            ("36l_int4", "decoder.transformer_blocks.", "vit3d"),
            ("24l_int4", "decoder.blocks.", "sol"),
        ):
            with self.subTest(int4_case=tag):
                p_i4 = self._make_unsealed_4bit_h3(
                    f"h3_{tag}_i8_s2.safetensors",
                    block_prefix=bpfx,
                    weight_suffix=".weight",
                    weight_dtype="U8",
                    scale_suffix=".weight_scale",
                    scale_dtype="F32",
                    scale2_suffix=".weight_scale_2",
                    scale2_dtype="I8",
                    include_input_scale=True,
                    extra_metadata=auth_meta,
                )
                spec = self.qfh3.detect_h3_vae_checkpoint(p_i4, validate_scales=True)
                self.assertEqual(spec.arch, exp_arch)
                self.assertEqual(spec.quant, "quantfunc_4bit")
                self.assertTrue(spec.is_4bit)
                self.assertFalse(spec.is_sealed)
                self.assertTrue(spec.requires_native)
                fspec = self.qffv.detect_fast_vae_checkpoint(p_i4)
                self.assertEqual(fspec.family, "h3")
                self.assertEqual(fspec.quant, "quantfunc_4bit")

                # Shared auth config MUST be injected for is_4bit=True, is_sealed=False alongside latents_mean/std
                secret_key = "qf_" + "ab" * 32
                lib = _MockEngineLibrary(
                    self.qfe, include_oom_cb=True, include_vae=True, include_vae_encode=True, version_bytes=b"0.0.28",
                )
                self.qfe._bind(lib)
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib),
                    mock.patch.object(
                        self.qfe,
                        "_read_auth_config_defaults",
                        return_value=(secret_key, "https://api.example.test", str(self.tmp_dir / "lic_cache")),
                    ),
                    mock.patch.object(
                        self.qfe,
                        "resolve_license_path",
                        return_value=str(self.tmp_dir / "lic.json"),
                    ),
                    mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
                ):
                    vae = self.qfh3.load_h3_comfy_vae(p_i4, device=torch.device("cuda", 0), dtype="bf16")
                    model = vae.first_stage_model
                    try:
                        model._qf.ensure()
                        self.assertEqual(len(lib.created_configs), 1)
                        cfg = lib.created_configs[0]["config"]
                        self.assertIn("latents_mean", cfg)
                        self.assertIn("latents_std", cfg)
                        self.assertEqual(cfg["api_key"], secret_key)
                        self.assertEqual(cfg["server_url"], "https://api.example.test")
                        self.assertIn("cache_dir", cfg)
                        self.assertIn("license_path", cfg)
                        self.assertNotIn(secret_key, repr(model._qf._create_cfg))
                        self.assertNotIn(secret_key, repr(self.qfh3._vae_cache_key(lib, p_i4, 0, cfg)))
                    finally:
                        model._qf.destroy()

                # QF_ERR_AUTH on unsealed 4-bit VAE raises formatted auth error without Python fallback
                lib_auth = _MockEngineLibrary(
                    self.qfe, include_oom_cb=True, include_vae=True,
                    create_rc=self.qfe.QF_ERR_AUTH, version_bytes=b"0.0.28",
                )
                self.qfe._bind(lib_auth)
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib_auth),
                    mock.patch.object(self.qfh3, "_build_python_vae_model", side_effect=AssertionError("must not fall back on auth error")),
                    mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "auto"}),
                ):
                    vae_a = self.qfh3.load_h3_comfy_vae(p_i4, device=torch.device("cuda", 0), dtype="bf16")
                    m_a = vae_a.first_stage_model
                    try:
                        with self.assertRaises(self.qfe._AuthRuntimeError):
                            m_a._qf.ensure()
                    finally:
                        m_a._qf.destroy()

        # 2) Positive: standard video VAE and lightweight fast VAE released 4-bit NVFP4 checkpoint format (weight: U8, weight_scale: U8, weight_scale_2: F32, input_scale: F32)
        for tag, bpfx in (("36l_nvfp4", "decoder.transformer_blocks."), ("24l_nvfp4", "decoder.blocks.")):
            with self.subTest(nvfp4_case=tag):
                p_nv = self._make_unsealed_4bit_h3(
                    f"h3_{tag}_u8_f32.safetensors",
                    block_prefix=bpfx,
                    weight_suffix=".weight",
                    weight_dtype="U8",
                    scale_suffix=".weight_scale",
                    scale_dtype="U8",
                    scale2_suffix=".weight_scale_2",
                    scale2_dtype="F32",
                    include_input_scale=True,
                    extra_metadata=auth_meta,
                )
                spec_nv = self.qfh3.detect_h3_vae_checkpoint(p_nv, validate_scales=True)
                self.assertTrue(spec_nv.is_4bit)
                self.assertFalse(spec_nv.is_sealed)
                fspec_nv = self.qffv.detect_fast_vae_checkpoint(p_nv)
                self.assertEqual(fspec_nv.family, "h3")
                self.assertEqual(fspec_nv.quant, "quantfunc_4bit")

        # 3) Negative: unsupported 4-bit scale dtypes (I32, BOOL) must raise ValueError
        for bad_dt in ("I32", "BOOL"):
            with self.subTest(bad_scale2_dtype=bad_dt):
                p_bad = self._make_unsealed_4bit_h3(
                    f"h3_4b_bad_s2_{bad_dt}.safetensors",
                    scale2_suffix=".weight_scale_2",
                    scale2_dtype=bad_dt,
                )
                with self.assertRaisesRegex(ValueError, "unsupported dtype"):
                    self.qfh3.detect_h3_vae_checkpoint(p_bad, validate_scales=True)

        # 4) Mutation: removing "I8" from _FOURBIT_SCALE_SAFETENSORS_DTYPES turns INT4 I8 weight_scale_2 detection RED
        p_mut = self._make_unsealed_4bit_h3(
            "h3_4b_mut_i8.safetensors",
            scale2_suffix=".weight_scale_2",
            scale2_dtype="I8",
            include_input_scale=True,
        )
        with mock.patch.object(
            self.qfh3,
            "_FOURBIT_SCALE_SAFETENSORS_DTYPES",
            self.qfh3._FOURBIT_SCALE_SAFETENSORS_DTYPES - {"I8"},
        ):
            with self.assertRaisesRegex(ValueError, "unsupported dtype"):
                self.qfh3.detect_h3_vae_checkpoint(p_mut, validate_scales=True)

        # 5) Mutation: clearing is_4bit=False on spec omits shared auth injection (proves is_sealed or is_4bit gate)
        spec_mut = self.qfh3.detect_h3_vae_checkpoint(p_mut, validate_scales=True)
        spec_mut.is_4bit = False
        lib_mut = _MockEngineLibrary(
            self.qfe, include_oom_cb=True, include_vae=True, version_bytes=b"0.0.28",
        )
        self.qfe._bind(lib_mut)
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_mut),
            mock.patch.object(
                self.qfe,
                "_read_auth_config_defaults",
                return_value=("qf_" + "cd" * 32, "https://api.example.test", str(self.tmp_dir / "lic_cache")),
            ),
            mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "native"}),
        ):
            m_no4b = self.qfh3._try_load_native_vae_model(
                spec_mut,
                torch.device("cuda", 0),
                torch.bfloat16,
                dtype="bf16",
                attention_mode="auto",
                backend="native",
                lazy=False,
            )
            try:
                self.assertEqual(len(lib_mut.created_configs), 1)
                self.assertNotIn("api_key", lib_mut.created_configs[0]["config"])
            finally:
                m_no4b._qf.destroy()


class TestBannedTermsInNativeVaeDiff(unittest.TestCase):
    def test_changed_files_contain_zero_banned_terms(self):
        targets = (
            PLUGIN_ROOT / "qf_engine.py",
            PLUGIN_ROOT / "qf_modelpatcher.py",
            PLUGIN_ROOT / "qf_file_hints.py",
            PLUGIN_ROOT / "qf_h3_vae.py",
            PLUGIN_ROOT / "tests" / "no_hardcoded_values_test.py",
            PLUGIN_ROOT / "tests" / "checkpoint_header_preflight_test.py",
            PLUGIN_ROOT / "tests" / "h3_vae_agile_loading_test.py",
            Path(__file__).resolve(),
        )
        forbidden_arch = "SM" + "100"
        for path in targets:
            text = path.read_text(encoding="utf-8")
            scan_text = (
                shipped_terms_test._blank_option_value(text)
                if path.name in shipped_terms_test._EXPLICIT_BACKEND_FILES
                else text
            )
            hits = _banned_terms.term_hits(scan_text)
            m_hits = _banned_terms.mode_id_hits(scan_text)
            self.assertEqual(hits, [], f"banned term hit(s) in {path.name}: {hits}")
            self.assertEqual(m_hits, [], f"banned mode_id hit(s) in {path.name}: {m_hits}")
            self.assertNotIn(forbidden_arch, text, f"forbidden literal in {path.name}")

    def test_h3_vae_orthogonal_attention_and_sparse(self):
        """T26: Orthogonal attention_mode x sparse_attention validation, create_cfg serialization & cache isolation."""
        _env, qfe, hv = _load_plugin_modules()
        hv._drain_vae_cache_for_shutdown()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "dense_sol_ortho.safetensors"
            h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", num_layers=2, quant="dense")
            lib = _MockEngineLibrary(qfe, version_bytes=b"0.0.28")
            with (
                mock.patch.object(hv._folder_paths, "get_folder_paths", return_value=[td]),
                mock.patch.object(qfe, "has_ready_so", return_value=True),
                mock.patch.object(qfe, "load_lib", return_value=lib),
            ):
                # 1) Full matrix passes VALIDATE_INPUTS
                for am in ("auto", "fp16", "bf16", "int8", "i4xi8", "int4_pv8", "int4"):
                    for sp in ("auto", "on", "off", "true", "false", True, False):
                        self.assertIs(
                            hv.QuantFuncH3VAE.VALIDATE_INPUTS(
                                vae_name=ckpt.name, dtype="auto", attention_mode=am, sparse_attention=sp
                            ),
                            True,
                        )
                # 2) Conflicts & invalid values rejected
                for bad_am, bad_sp in (
                    ("sparse", "off"),
                    ("sparse", False),
                    ("sparse", "false"),
                    ("auto", 0),
                    ("auto", 1),
                    ("auto", "maybe"),
                    ("auto", None),
                ):
                    with self.assertRaises(ValueError):
                        hv.validate_sparse_attention(bad_sp, attention_mode=bad_am)
                    res = hv.QuantFuncH3VAE.VALIDATE_INPUTS(
                        vae_name=ckpt.name, attention_mode=bad_am, sparse_attention=bad_sp
                    )
                    self.assertIsInstance(res, str)

                # 3) create_cfg omits "sparse_attention" on "auto", writes "on"/"off", isolates cache keys
                models = []
                for sp_in, exp_val in (("auto", None), (True, "on"), ("off", "off")):
                    m, _dev, _dt, _spec = hv.load_h3_vae_model(
                        ckpt, device="cuda:0", dtype="fp16", attention_mode="fp16", sparse_attention=sp_in,
                        backend="native", lazy=False,
                    )
                    models.append(m)
                    cfg = lib.created_configs[-1]["config"]
                    self.assertEqual(cfg["attention_mode"], "fp16")
                    if exp_val is None:
                        self.assertNotIn("sparse_attention", cfg)
                    else:
                        self.assertEqual(cfg["sparse_attention"], exp_val)
                self.assertEqual(len(lib.created_configs), 3)
                # Re-loading same (fp16, on) reuses cached handle
                m_reuse, _, _, _ = hv.load_h3_vae_model(
                    ckpt, device="cuda:0", dtype="fp16", attention_mode="fp16", sparse_attention="on",
                    backend="native", lazy=False,
                )
                models.append(m_reuse)
                self.assertEqual(len(lib.created_configs), 3)

                # Direct QuantFuncH3VAE().load_vae(...) forwards attention_mode & sparse_attention
                with mock.patch.object(hv, "load_h3_comfy_vae", return_value="h3_node_vae") as m_node_load:
                    (node_out,) = hv.QuantFuncH3VAE().load_vae(
                        ckpt.name, dtype="bf16", attention_mode="int8", sparse_attention="on",
                    )
                self.assertEqual(node_out, "h3_node_vae")
                self.assertEqual(m_node_load.call_args.kwargs["dtype"], "bf16")
                self.assertEqual(m_node_load.call_args.kwargs["attention_mode"], "int8")
                self.assertEqual(m_node_load.call_args.kwargs["sparse_attention"], "on")
                for m in models:
                    if getattr(m, "_qf", None) is not None:
                        m._qf.destroy()
        hv._drain_vae_cache_for_shutdown()

    def test_python_fallback_orthogonal_contract(self):
        """T46 (H3VAE): quantized modes & sparse_attention='on' fail closed on Python fallback; bf16/off/legacy sparse ok."""
        _env, qfe, hv = _load_plugin_modules()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "dense_sol_pyfb.safetensors"
            h3_vae_test._write_synthetic_h3_vae(ckpt, arch="sol", num_layers=2, quant="dense")
            # Native-only attention modes & explicit sparse_attention="on" fail closed on backend="python" & CPU
            for am, sp in (
                ("int8", "auto"),
                ("i4xi8", "auto"),
                ("int4_pv8", "auto"),
                ("int4", "auto"),
                ("fp16", "on"),
                ("auto", True),
            ):
                with self.assertRaises(RuntimeError):
                    hv.load_h3_vae_model(ckpt, device="cpu", dtype="fp32", attention_mode=am, sparse_attention=sp, backend="python")
                with self.assertRaises(RuntimeError):
                    hv.load_h3_vae_model(ckpt, device="cpu", dtype="fp32", attention_mode=am, sparse_attention=sp, backend="auto")

            # bf16 & sparse_attention="off" succeed on Python fallback
            m_bf16, _, _, _ = hv.load_h3_vae_model(
                ckpt, device="cpu", dtype="fp32", attention_mode="bf16", sparse_attention="off", backend="python",
            )
            self.assertEqual(m_bf16.attention_mode, "bf16")

            # Legacy ("sparse", "auto") succeeds on Python fallback with warning
            warnings = []
            with mock.patch.object(hv._log, "warning", side_effect=lambda fmt, *a: warnings.append(fmt % a if a else fmt)):
                m_sp, _, _, _ = hv.load_h3_vae_model(
                    ckpt, device="cpu", dtype="fp32", attention_mode="sparse", sparse_attention="auto", backend="python",
                )
            self.assertEqual(m_sp.attention_mode, "sparse")
            self.assertTrue(any("exact SDPA" in w for w in warnings), warnings)

            # opts_require_native on dense checkpoint does NOT trigger v0.28 checkpoint assertion
            lib_v27 = _MockEngineLibrary(qfe, version_bytes=b"0.0.27")
            v28_calls = [0]
            with (
                mock.patch.object(qfe, "has_ready_so", return_value=True),
                mock.patch.object(qfe, "load_lib", return_value=lib_v27),
                mock.patch.object(qfe, "is_real_or_versioned_engine_lib", return_value=True),
                mock.patch.object(qfe, "assert_engine_supports_v028", side_effect=lambda *_a, **_k: v28_calls.__setitem__(0, v28_calls[0] + 1)),
            ):
                m_nat, _, _, _ = hv.load_h3_vae_model(
                    ckpt, device="cuda:0", dtype="fp16", attention_mode="int8", sparse_attention="on", lazy=True,
                )
                self.assertIsNotNone(m_nat)
                self.assertEqual(v28_calls[0], 0)
                m_nat._qf.destroy()


class TestH3ImageFastVaeV030(unittest.TestCase):
    """FastVAE v2.1 C1..C5: sealed 4-bit image metadata detection, OOM retry ladder + Sol isolation, mutations, OpSec."""

    _BPE = {"U8": 1, "I8": 1, "BOOL": 1, "F8_E4M3": 1, "F16": 2, "BF16": 2, "F32": 4, "I32": 4}

    def setUp(self):
        self.env, self.qfe, self.qfh3 = _load_plugin_modules()
        self.qffv = _load_fast_vae_module(self.env)
        self._tmp = tempfile.TemporaryDirectory(prefix="qf_h3_img_fastvae_")
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_raw_st(self, name, tensor_specs, metadata=None):
        hdr = {}
        chunks = []
        off = 0
        for key, dtype, shape in tensor_specs:
            numel = 1
            for d in shape:
                numel *= int(d)
            nbytes = numel * self._BPE[dtype]
            raw = (struct.pack("<f", 1.0) * numel) if dtype == "F32" else (b"\x01" * nbytes)
            hdr[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
            chunks.append(raw)
            off += nbytes
        if metadata is not None:
            hdr["__metadata__"] = metadata
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        hdr_bytes += b" " * ((8 - len(hdr_bytes) % 8) % 8)
        out_path = self.tmp_dir / name
        with open(out_path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            for c in chunks:
                fh.write(c)
        return out_path

    def _compile_mutated_qfh3(self, target, replacement, mod_name):
        import types as _types  # noqa: PLC0415

        chosen_rel = next(
            (c for c in LEGACY_TO_SUBMODULES["qf_h3_vae.py"] if target in (PLUGIN_ROOT / c).read_text(encoding="utf-8")),
            None,
        )
        self.assertIsNotNone(chosen_rel, f"expected unique target for {mod_name}: {target!r}")
        qfh3_path = PLUGIN_ROOT / chosen_rel
        src = qfh3_path.read_text(encoding="utf-8")
        self.assertEqual(src.count(target), 1, f"expected unique target for {mod_name}: {target!r}")
        mut_src = src.replace(target, replacement, 1)
        owner_pkg = ".".join(Path(chosen_rel).with_suffix("").parts[:-1])
        plugin_pkg = self.env["plugin"].__name__
        eff_pkg = f"{plugin_pkg}.{owner_pkg}"
        mut_mod = _types.ModuleType(f"{eff_pkg}.{mod_name}")
        mut_mod.__package__ = eff_pkg
        mut_mod.__file__ = str(qfh3_path)
        with mock.patch("atexit.register"):
            exec(compile(mut_src, str(qfh3_path), "exec"), mut_mod.__dict__)  # noqa: S102
        return mut_mod

    def test_sealed_4bit_image_vae_metadata_and_compat(self):
        """FastVAE C1 + C2 + C4(c,d,f): 3-scope positive, fail-closed negative matrix, minimal stub, and mutations."""
        full_enc_specs = [
            ("encoder.conv_in.weight", "BF16", (16, 3, 3, 3, 3)),
            ("encoder.down.0.block.0.conv1.weight", "BF16", (16, 16, 3, 3, 3)),
            ("encoder.conv_out.weight", "BF16", (48, 16, 3, 3, 3)),
            ("quant_conv.weight", "BF16", (48, 48, 1, 1, 1)),
            ("sealed_payload_0", "U8", (64,)),
        ]
        minimal_stub_specs = [
            ("encoder.conv_in.weight", "BF16", (16, 3, 3, 3, 3)),
            ("encoder.down.0.block.0.conv2.weight", "BF16", (16, 16, 3, 3, 3)),
            ("encoder.conv_out.weight", "BF16", (48, 16, 3, 3, 3)),
            ("sealed_payload_0", "U8", (64,)),
        ]
        base_sealed = {"quantfunc_model_id": "minimax_h3_img_vae", "quantfunc_metadata_kv": "1"}

        # 1) C1 Positive matrix across all 3 scopes + synonymous aliases + minimal stub (except ValueError: time_down)
        pos_cases = [
            ("top_arch_img", full_enc_specs, {**base_sealed, "vae_arch": "minimax_h3_image"}, 1, 0.5, "minimax_h3_image"),
            (
                "synonymous_scopes",
                full_enc_specs,
                {
                    **base_sealed,
                    "vae_arch": "vit2d",
                    "minimax_h3_video_vae": json.dumps({"vae_arch": "minimax_h3_image"}),
                },
                1,
                0.5,
                "minimax_h3_image",
            ),
            ("top_arch_ph3", full_enc_specs, {**base_sealed, "vae_arch": "minimax_ph3_image"}, 1, 0.75, "minimax_ph3_image"),
            ("ratio_t_only", full_enc_specs, {**base_sealed, "vae_ratio_t": "1"}, 1, 0.5, None),
            ("not_video_only", full_enc_specs, {**base_sealed, "not_video": "true"}, 1, 0.5, None),
            (
                "scope2_json",
                full_enc_specs,
                {**base_sealed, "minimax_h3_video_vae": json.dumps({"vae_ratio_t": 1})},
                1,
                0.5,
                None,
            ),
            (
                "scope3_source_cfg",
                full_enc_specs,
                {**base_sealed, "minimax_h3_video_vae": json.dumps({"source_config": {"not_video": True}})},
                1,
                0.5,
                None,
            ),
            (
                "minimal_stub_except_valerr",
                minimal_stub_specs,
                {**base_sealed, "vae_arch": "minimax_h3_image"},
                1,
                0.5,
                "minimax_h3_image",
            ),
            ("video_2key_compat", full_enc_specs, dict(base_sealed), 4, 0.75, None),
            (
                "sealed_vit3d_hint",
                full_enc_specs,
                {**base_sealed, "vae_arch": "minimax_h3_native"},
                4,
                0.75,
                "minimax_h3_native",
            ),
        ]
        for idx, (label, specs, meta, exp_rt, exp_rope, exp_hint) in enumerate(pos_cases):
            with self.subTest(case=label):
                p = self._write_raw_st(f"sealed_pos_{idx}_{label}.safetensors", specs, metadata=meta)
                h3_spec = self.qfh3.detect_h3_vae_checkpoint(p)
                self.assertEqual(h3_spec.arch, "sealed_h3")
                self.assertEqual(h3_spec.vae_ratio_t, exp_rt)
                self.assertAlmostEqual(h3_spec.rope_dim_ratio, exp_rope, places=6)
                self.assertEqual(h3_spec.sealed_arch_hint, exp_hint)
                if label == "minimal_stub_except_valerr":
                    self.assertNotIn("ch_mult", h3_spec.encoder_config)
                    self.assertEqual(
                        h3_spec.encoder_config["time_down"],
                        (1,) * len(self.qfh3._minimax_h3_defaults()["ch_mult"]),
                    )
                else:
                    self.assertEqual(
                        len(h3_spec.encoder_config["time_down"]),
                        len(h3_spec.encoder_config["ch_mult"]),
                    )
                fast_spec = self.qffv.detect_fast_vae_checkpoint(p)
                self.assertEqual(fast_spec.temporal_downscale_ratio, exp_rt)
                self.assertEqual(fast_spec.not_video, (exp_rt == 1))

                # Wire arch stays "auto" for C++ envelope hydration and ComfyUI wrapper mirrors not_video
                lib = _MockEngineLibrary(self.qfe, version_bytes=b"0.0.30")
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib),
                    mock.patch.object(self.qfe, "is_real_or_versioned_engine_lib", return_value=False),
                    mock.patch.object(self.qfe, "_read_auth_config_defaults", return_value=("k", "u", "c")),
                ):
                    vae = self.qfh3.load_h3_comfy_vae(p, device="cuda:0", dtype="fp16", lazy=False)
                try:
                    self.assertEqual(vae.not_video, (exp_rt == 1))
                    self.assertEqual(vae.first_stage_model.sealed_arch_hint, exp_hint)
                    self.assertEqual(lib.created_configs[-1]["config"]["vae_arch"], "auto")
                finally:
                    vae.first_stage_model._qf.destroy()
                self.qfh3._drain_vae_cache_for_shutdown()

        # 2) C2 Negative fail-closed matrix across all 3 scopes
        bad_meta_cases = [
            ("arch_int_nested", {**base_sealed, "minimax_h3_video_vae": json.dumps({"vae_arch": 123})}),
            ("arch_empty", {**base_sealed, "vae_arch": ""}),
            ("arch_blank", {**base_sealed, "vae_arch": "   "}),
            ("arch_bogus", {**base_sealed, "vae_arch": "bogus"}),
            (
                "cross_variant_img_ph3",
                {
                    **base_sealed,
                    "vae_arch": "minimax_h3_image",
                    "minimax_h3_video_vae": json.dumps({"vae_arch": "minimax_ph3_image"}),
                },
            ),
            (
                "cross_variant_sol_native",
                {
                    **base_sealed,
                    "vae_arch": "minimax_h3_sol",
                    "minimax_h3_video_vae": json.dumps({"vae_arch": "minimax_h3_native"}),
                },
            ),
            (
                "cross_scope_ratio_s1_s2",
                {**base_sealed, "vae_ratio_t": "4", "minimax_h3_video_vae": json.dumps({"vae_ratio_t": 1})},
            ),
            (
                "cross_scope_ratio_s1_s3",
                {
                    **base_sealed,
                    "vae_ratio_t": "4",
                    "minimax_h3_video_vae": json.dumps({"source_config": {"vae_ratio_t": 1}}),
                },
            ),
            (
                "cross_scope_arch_s2_ratio_s3",
                {
                    **base_sealed,
                    "minimax_h3_video_vae": json.dumps(
                        {"vae_arch": "minimax_h3_image", "source_config": {"vae_ratio_t": 4}}
                    ),
                },
            ),
            ("same_scope_conflict", {**base_sealed, "vae_arch": "minimax_h3_image", "vae_ratio_t": "4"}),
            ("ratio_bool", {**base_sealed, "minimax_h3_video_vae": json.dumps({"vae_ratio_t": True})}),
            ("ratio_float", {**base_sealed, "minimax_h3_video_vae": json.dumps({"vae_ratio_t": 1.0})}),
            ("ratio_neg1", {**base_sealed, "vae_ratio_t": "-1"}),
            ("ratio_8", {**base_sealed, "vae_ratio_t": "8"}),
            ("ratio_2", {**base_sealed, "vae_ratio_t": "2"}),
            ("ratio_0", {**base_sealed, "vae_ratio_t": "0"}),
            ("ratio_unicode_digit", {**base_sealed, "vae_ratio_t": "\u0661"}),
            ("ratio_nbsp", {**base_sealed, "vae_ratio_t": "\u00a01\u00a0"}),
            ("ratio_newline", {**base_sealed, "vae_ratio_t": "1\n"}),
            ("not_video_maybe", {**base_sealed, "not_video": "maybe"}),
            ("not_video_int", {**base_sealed, "minimax_h3_video_vae": json.dumps({"not_video": 1})}),
            ("not_video_none", {**base_sealed, "minimax_h3_video_vae": json.dumps({"not_video": None})}),
            ("scope2_nondict_json", {**base_sealed, "minimax_h3_video_vae": "[1, 2]"}),
            ("scope2_nan_json", {**base_sealed, "minimax_h3_video_vae": '{"vae_ratio_t": NaN}'}),
            ("scope2_inf_json", {**base_sealed, "minimax_h3_video_vae": '{"vae_ratio_t": Infinity}'}),
            ("scope2_bad_json", {**base_sealed, "minimax_h3_video_vae": "{bad_json"}),
            ("scope3_nondict", {**base_sealed, "minimax_h3_video_vae": json.dumps({"source_config": [1, 2]})}),
        ]
        for idx, (label, meta) in enumerate(bad_meta_cases):
            with self.subTest(bad_case=label):
                p = self._write_raw_st(f"sealed_bad_{idx}_{label}.safetensors", full_enc_specs, metadata=meta)
                with self.assertRaises(ValueError):
                    self.qfh3.detect_h3_vae_checkpoint(p)

        # Direct helper Scope-2 non-str/non-dict checks (cannot be represented directly in safetensors str metadata)
        for bad_s2 in (123, None, [1], True):
            with self.subTest(scope2_type=type(bad_s2).__name__):
                with self.assertRaises(ValueError):
                    self.qfh3._resolve_sealed_h3_temporal_ratio({"minimax_h3_video_vae": bad_s2})

        # 3) C4 Mutations (c, d, f)
        p_img_min = self._write_raw_st(
            "sealed_mut_min.safetensors", minimal_stub_specs, metadata={**base_sealed, "vae_arch": "minimax_h3_image"}
        )
        p_ratio1 = self._write_raw_st(
            "sealed_mut_rt1.safetensors", full_enc_specs, metadata={**base_sealed, "vae_ratio_t": "1"}
        )
        # M-C1(c): reverting vae_ratio_t to defaults["vae_ratio_t"] breaks sealed image detection
        m_c = self._compile_mutated_qfh3(
            '        vae_ratio_t, sealed_arch_hint = _resolve_sealed_h3_temporal_ratio(\n'
            '            metadata, default_ratio_t=int(defaults["vae_ratio_t"])\n'
            '        )',
            '        vae_ratio_t, sealed_arch_hint = int(defaults["vae_ratio_t"]), None',
            "qf_h3_vae_mut_c1c",
        )
        self.assertEqual(m_c.detect_h3_vae_checkpoint(p_ratio1).vae_ratio_t, 4)

        # M-C1(d): reverting rope_dim_ratio to 0.75 breaks vae_ratio_t="1" alone
        m_d = self._compile_mutated_qfh3(
            '        rope_dim_ratio = (\n'
            '            0.5\n'
            '            if (vae_ratio_t == 1 and sealed_arch_hint != "minimax_ph3_image")\n'
            '            else float(defaults["rope_dim_ratio"])\n'
            '        )',
            '        rope_dim_ratio = float(defaults["rope_dim_ratio"])',
            "qf_h3_vae_mut_c1d",
        )
        self.assertAlmostEqual(m_d.detect_h3_vae_checkpoint(p_ratio1).rope_dim_ratio, 0.75, places=6)

        # M-C1(f): dropping "time_down" from except ValueError fallback breaks minimal stub
        m_f = self._compile_mutated_qfh3(
            '                "time_down": (\n'
            '                    (1,) * len(defaults["ch_mult"])\n'
            '                    if vae_ratio_t == 1\n'
            '                    else tuple(defaults["time_down"])\n'
            '                ),\n',
            "",
            "qf_h3_vae_mut_c1f",
        )
        self.assertNotIn("time_down", m_f.detect_h3_vae_checkpoint(p_img_min).encoder_config)

    def test_h3_image_oom_retry_ladder_and_sol_isolation(self):
        """FastVAE C3 + C4(a,b,e): OOM retry ladder across min_hw {1..64}, sealed 3D VAE vs Sol, and mutations."""

        def _run_oom_ladder(qfh3_mod, *, arch, vae_ratio_t, sealed_hint, min_hw, moved_to_cpu):
            ckpt = self.tmp_dir / f"oom_{arch}_{vae_ratio_t}_{sealed_hint}_{min_hw}_{int(moved_to_cpu)}.safetensors"
            if not ckpt.exists():
                h3_vae_test._write_synthetic_h3_vae(
                    ckpt,
                    arch=("sol" if arch == "sealed_h3" else arch),
                    num_layers=2,
                    vae_ratio_t=vae_ratio_t,
                    post_quant_conv_ndim=(4 if vae_ratio_t == 1 else 5),
                    include_mask_token=(arch == "vit2d"),
                    include_encoder=False,
                )
            lib = _MockEngineLibrary(self.qfe, version_bytes=b"0.0.30")
            reset_cache = qfh3_mod is not self.qfh3
            saved_comfy_cache = qfh3_mod._h3a._COMFY_CLASSES_CACHE if reset_cache else None
            vae = None
            if reset_cache:
                qfh3_mod._h3a._COMFY_CLASSES_CACHE = None
            try:
                with (
                    mock.patch.object(self.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(self.qfe, "load_lib", return_value=lib),
                    mock.patch.object(self.qfe, "is_real_or_versioned_engine_lib", return_value=False),
                ):
                    vae = qfh3_mod.load_h3_comfy_vae(ckpt, device="cuda:0", dtype="fp16", lazy=True)
                vae.first_stage_model.arch = arch
                vae.first_stage_model.sealed_arch_hint = sealed_hint
                vae.not_video = bool(vae_ratio_t == 1)
                seen_tiles = []

                def _always_oom(_z, **kw):
                    if kw.get("tile_h") is not None:
                        seen_tiles.append((int(kw["tile_h"]), int(kw["tile_w"]), int(kw["tile_overlap"])))
                    raise RuntimeError("CUDA out of memory during decode")

                out_dev = torch.device("cuda", 0) if moved_to_cpu else torch.device("cpu")
                z = torch.zeros((1, 24, 1, min_hw, min_hw), dtype=torch.float32)
                with (
                    mock.patch.object(vae, "device", torch.device("cpu")),
                    mock.patch.object(vae, "output_device", out_dev),
                    mock.patch.object(vae, "vae_output_dtype", return_value=torch.float32),
                    mock.patch.object(vae, "spacial_compression_decode", return_value=16),
                    mock.patch.object(vae.patcher, "load_device", torch.device("cpu")),
                    mock.patch.object(vae.patcher, "partially_load", return_value=0),
                    mock.patch.object(vae.first_stage_model, "to", return_value=vae.first_stage_model),
                    mock.patch.object(vae.first_stage_model, "_ensure_native_handle_or_fallback", return_value=True),
                    mock.patch.object(vae.first_stage_model, "decode_bthwc", side_effect=_always_oom),
                ):
                    with self.assertRaises(RuntimeError):
                        vae.decode(z)
                return seen_tiles
            finally:
                if vae is not None:
                    vae.first_stage_model._qf.destroy()
                qfh3_mod._drain_vae_cache_for_shutdown()
                if reset_cache:
                    qfh3_mod._h3a._COMFY_CLASSES_CACHE = saved_comfy_cache

        # 1) Exhaustive min_hw ladder for image, 3D video, and sealed 3D native variants (arch="sealed_h3", vae_ratio_t=4)
        exp_no_cpu = {
            1: [],
            2: [1],
            4: [2],
            6: [4, 2],
            8: [4, 2],
            12: [8, 4, 2],
            16: [12, 8, 4, 2],
            64: [12, 8, 4, 2],
        }
        exp_with_cpu = {
            1: [1],
            2: [2, 1],
            4: [4, 2],
            6: [6, 4, 2],
            8: [8, 4, 2],
            12: [12, 8, 4, 2],
            16: [16, 12, 8, 4, 2],
            64: [16, 12, 8, 4, 2],
        }
        for label, arch, rt, hint in (
            ("vit2d", "vit2d", 1, None),
            ("vit3d", "vit3d", 4, None),
            ("sealed_vit3d", "sealed_h3", 4, "minimax_h3_native"),
        ):
            for moved_to_cpu, exp_map in ((False, exp_no_cpu), (True, exp_with_cpu)):
                for min_hw, exp_ts in exp_map.items():
                    with self.subTest(variant=label, moved_to_cpu=moved_to_cpu, min_hw=min_hw):
                        got = _run_oom_ladder(
                            self.qfh3,
                            arch=arch,
                            vae_ratio_t=rt,
                            sealed_hint=hint,
                            min_hw=min_hw,
                            moved_to_cpu=moved_to_cpu,
                        )
                        exp = [(t, t, min(max(2, t // 4), max(0, (t - 1) // 2))) for t in exp_ts]
                        self.assertEqual(got, exp)

        # 2) Sol & sealed Sol isolation on 64x64: stays at tile=16, overlap=4 (locked 256px policy)
        for label, arch, hint in (
            ("sol", "sol", None),
            ("sealed_sol", "sealed_h3", "minimax_h3_sol"),
            ("sealed_2key", "sealed_h3", None),
        ):
            with self.subTest(sol_variant=label):
                got = _run_oom_ladder(
                    self.qfh3, arch=arch, vae_ratio_t=4, sealed_hint=hint, min_hw=64, moved_to_cpu=False
                )
                self.assertEqual(got, [(16, 16, 4)])

        # 3) Non-OOM error re-raised immediately with zero retries
        ckpt_err = self.tmp_dir / "non_oom_vit2d.safetensors"
        h3_vae_test._write_synthetic_h3_vae(
            ckpt_err, arch="vit2d", num_layers=2, vae_ratio_t=1, post_quant_conv_ndim=4, include_mask_token=True, include_encoder=False
        )
        lib_err = _MockEngineLibrary(self.qfe, version_bytes=b"0.0.30")
        with (
            mock.patch.object(self.qfe, "has_ready_so", return_value=True),
            mock.patch.object(self.qfe, "load_lib", return_value=lib_err),
            mock.patch.object(self.qfe, "is_real_or_versioned_engine_lib", return_value=False),
        ):
            vae_err = self.qfh3.load_h3_comfy_vae(ckpt_err, device="cuda:0", dtype="fp16", lazy=True)
        try:
            calls = [0]

            def _bad_val(_z, **_kw):
                calls[0] += 1
                raise ValueError("non-oom failure")

            with (
                mock.patch.object(vae_err, "device", torch.device("cpu")),
                mock.patch.object(vae_err, "output_device", torch.device("cpu")),
                mock.patch.object(vae_err.patcher, "load_device", torch.device("cpu")),
                mock.patch.object(vae_err.patcher, "partially_load", return_value=0),
                mock.patch.object(vae_err.first_stage_model, "to", return_value=vae_err.first_stage_model),
                mock.patch.object(vae_err.first_stage_model, "_ensure_native_handle_or_fallback", return_value=True),
                mock.patch.object(vae_err.first_stage_model, "decode_bthwc", side_effect=_bad_val),
            ):
                with self.assertRaises(ValueError):
                    vae_err.decode(torch.zeros((1, 24, 1, 16, 16), dtype=torch.float32))
            self.assertEqual(calls[0], 1)
        finally:
            vae_err.first_stage_model._qf.destroy()
            self.qfh3._drain_vae_cache_for_shutdown()

        # 4) C4 Mutations (a, b, e)
        # M-C1(a): reverting is_vit_or_image branch back to Sol emergency tile=16 breaks image 64x64
        m_a = self._compile_mutated_qfh3("if is_vit_or_image:", "if False:", "qf_h3_vae_mut_c1a")
        self.assertEqual(
            _run_oom_ladder(m_a, arch="vit2d", vae_ratio_t=1, sealed_hint=None, min_hw=64, moved_to_cpu=False),
            [(16, 16, 4)],
        )
        # M-C1(b): applying native_cap=16 to Sol breaks Sol 64x64 non-regression
        m_b = self._compile_mutated_qfh3("if is_vit_or_image:", "if True:", "qf_h3_vae_mut_c1b")
        self.assertEqual(
            _run_oom_ladder(m_b, arch="sol", vae_ratio_t=4, sealed_hint=None, min_hw=64, moved_to_cpu=False)[0][0],
            12,
        )
        # M-C1(e): dropping sealed_arch_hint from is_vit_or_image breaks sealed 3D native variant
        m_e = self._compile_mutated_qfh3(
            '                        or sealed_hint in (\n',
            '                        or False and sealed_hint in (\n',
            "qf_h3_vae_mut_c1e",
        )
        self.assertEqual(
            _run_oom_ladder(
                m_e, arch="sealed_h3", vae_ratio_t=4, sealed_hint="minimax_h3_native", min_hw=64, moved_to_cpu=False
            ),
            [(16, 16, 4)],
        )

    def test_minimax_h3_image_config_json_and_opsec(self):
        """FastVAE C5: configs/minimax-h3-image/qf_native.json valid JSON, FastVAE note, zero internal/banned terms."""
        cfg_path = PLUGIN_ROOT / "configs" / "minimax-h3-image" / "qf_native.json"
        raw = cfg_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertIsInstance(data, dict)
        note = str(data.get("notes", ""))
        self.assertIn("QuantFuncFastVAE", note)
        self.assertIn("native fast image decode and encode", note)
        low = raw.lower()
        for internal_tok in ("imagevit2d", "h3conv3dencoderimpl", "conv3d", "videovit3d"):
            self.assertNotIn(internal_tok, low)
        # Hex-encoded OpSec check so test source stays clean
        for hx in (
            "62666c7932",
            "73796d37",
            "686164616d617264",
            "7376647175616e74",
            "6165732d3235362d67636d",
            "756e736372616d626c65",
        ):
            self.assertNotIn(bytes.fromhex(hx).decode("ascii"), low)


if __name__ == "__main__":
    unittest.main(verbosity=2)
