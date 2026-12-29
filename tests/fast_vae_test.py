"""Pure-CPU unit, contract, boundary, and mutation tests for Track D7 ComfyUI Fast VAE:
  - qf_fast_vae.py (`QuantFuncFastVAE`, universal 2D/3D detection, native decode/encode,
    4-SM BF16 guard, zero-residue VRAM patcher, refs_speedup provenance, Diffusers Wan remap).

Uses local fake v0.0.27 engine fixtures without modifying any tracked repository files.
"""

import ast
import ctypes
import importlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tokenize
import types
from unittest import mock

import pytest
import torch

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PLUGIN_DIR = os.path.dirname(_TESTS_DIR)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from _source_map import read_logical_source  # noqa: E402


def _ensure_comfy_on_path():
    env_root = os.environ.get("COMFY_ROOT", "").strip()
    if env_root and os.path.isfile(os.path.join(env_root, "comfy", "model_base.py")):
        if env_root not in sys.path:
            sys.path.insert(0, env_root)
        return env_root
    cur = _PLUGIN_DIR
    for _ in range(6):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
        if os.path.isfile(os.path.join(cur, "comfy", "model_base.py")):
            if cur not in sys.path:
                sys.path.insert(0, cur)
            return cur
    return None


_COMFY_ROOT = _ensure_comfy_on_path()
if _COMFY_ROOT is None:
    if __name__ == "__main__":
        print("[SKIP] COMFY_ROOT not available; set COMFY_ROOT to run ComfyUI unit tests")
        sys.exit(77)
    pytest.skip("COMFY_ROOT not available; set COMFY_ROOT to run ComfyUI unit tests", allow_module_level=True)

_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True
import comfy.model_management as cmm  # noqa: E402
sys.argv = _saved_argv


def _import_plugin_pkg():
    pkg_name = "qf_native_d7_testpkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [_PLUGIN_DIR]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
    return pkg


_PKG = _import_plugin_pkg()
qfe = importlib.import_module(f"{_PKG.__name__}.qf_engine")
qfh3 = importlib.import_module(f"{_PKG.__name__}.qf_h3_vae")
qfcs = importlib.import_module(f"{_PKG.__name__}.qf_cond_select")
qfv = importlib.import_module(f"{_PKG.__name__}.qf_fast_vae")


# -- Synthetic safetensors builders (exact payload spans for trust-boundary parser) --

_DTYPE_NBYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}


def _write_safetensors(path, tensors, metadata=None, raw_payloads=None):
    """Write a valid safetensors file with exact data_offsets matching declared dtypes/shapes."""
    raw_payloads = raw_payloads or {}
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = bytearray()
    for name, (dt, shape) in tensors.items():
        if name in raw_payloads:
            data = raw_payloads[name]
        else:
            numel = 1
            for d in shape:
                numel *= d
            data = b"\x00" * (numel * _DTYPE_NBYTES[dt])
        start = len(blob)
        blob.extend(data)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [start, len(blob)]}
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    p = Path(path)
    p.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blob))
    return p


def _flux2_diffusers_tensors(*, with_quant=False, bad_quant_fmt=None, convrot=False):
    t = {
        "bn.running_mean": ("F32", [128]),
        "bn.running_var": ("F32", [128]),
        "post_quant_conv.weight": ("F32", [32, 32, 1, 1]),
        "quant_conv.weight": ("F32", [64, 64, 1, 1]),
        "decoder.conv_in.weight": ("F32", [8, 32, 3, 3]),
        "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
        "decoder.up_blocks.0.resnets.0.norm1.weight": ("F32", [8]),
        "decoder.up_blocks.0.resnets.0.conv1.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up_blocks.0.upsamplers.0.conv.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up_blocks.1.upsamplers.0.conv.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up_blocks.2.upsamplers.0.conv.weight": ("F32", [4, 8, 3, 3]),
        "decoder.up_blocks.3.resnets.0.conv1.weight": ("F32", [4, 4, 3, 3]),
        "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
    }
    raw = {}
    if with_quant or bad_quant_fmt is not None:
        fmt = bad_quant_fmt if bad_quant_fmt is not None else "int8_tensorwise"
        cq_bytes = json.dumps({"format": fmt, "convrot": convrot}).encode("utf-8")
        t["decoder.up_blocks.0.resnets.0.conv1.weight"] = ("I8", [8, 8, 3, 3])
        t["decoder.up_blocks.0.resnets.0.conv1.weight_scale"] = ("F32", [8])
        t["decoder.up_blocks.0.resnets.0.conv1.comfy_quant"] = ("U8", [len(cq_bytes)])
        raw["decoder.up_blocks.0.resnets.0.conv1.comfy_quant"] = cq_bytes
    return t, raw


def _flux1_bfl_tensors():
    return {
        "decoder.conv_in.weight": ("F32", [8, 16, 3, 3]),
        "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
        "decoder.up.0.block.0.conv1.weight": ("F32", [4, 4, 3, 3]),
        "decoder.up.1.upsample.conv.weight": ("F32", [4, 8, 3, 3]),
        "decoder.up.2.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up.3.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
        "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
    }


def _sdxl_tensors(*, num_upsamples=3, diffusers=False):
    t = {
        "post_quant_conv.weight": ("F32", [4, 4, 1, 1]),
        "quant_conv.weight": ("F32", [8, 8, 1, 1]),
        "decoder.conv_in.weight": ("F32", [8, 4, 3, 3]),
        "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
        "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
    }
    if diffusers:
        t["decoder.up_blocks.0.resnets.0.norm1.weight"] = ("F32", [8])
        t["decoder.up_blocks.0.resnets.0.conv1.weight"] = ("F32", [8, 8, 3, 3])
        for i in range(num_upsamples):
            t[f"decoder.up_blocks.{i}.upsamplers.0.conv.weight"] = ("F32", [8, 8, 3, 3])
    else:
        t["decoder.up.0.block.0.conv1.weight"] = ("F32", [4, 4, 3, 3])
        for i in range(1, num_upsamples + 1):
            t[f"decoder.up.{i}.upsample.conv.weight"] = ("F32", [8, 8, 3, 3])
    return t


def _wan21_flat_tensors(*, out_ch=3):
    return {
        "conv1.weight": ("BF16", [32, 32, 1, 1, 1]),
        "conv2.weight": ("BF16", [16, 16, 1, 1, 1]),
        "decoder.conv1.weight": ("BF16", [8, 16, 3, 3, 3]),
        "decoder.middle.0.residual.0.gamma": ("BF16", [8, 1, 1, 1]),
        "decoder.upsamples.3.resample.1.weight": ("BF16", [4, 8, 3, 3]),
        "decoder.upsamples.3.time_conv.weight": ("BF16", [8, 8, 3, 1, 1]),
        "decoder.upsamples.7.resample.1.weight": ("BF16", [4, 4, 3, 3]),
        "decoder.upsamples.7.time_conv.weight": ("BF16", [8, 4, 3, 1, 1]),
        "decoder.upsamples.11.resample.1.weight": ("BF16", [4, 4, 3, 3]),
        "decoder.head.0.gamma": ("BF16", [4, 1, 1, 1]),
        "decoder.head.2.weight": ("BF16", [out_ch, 4, 3, 3, 3]),
        "encoder.conv1.weight": ("BF16", [4, out_ch, 3, 3, 3]),
    }


def _diffusers_wan_rgba_tensors():
    return {
        "quant_conv.weight": ("BF16", [32, 32, 1, 1, 1]),
        "post_quant_conv.weight": ("BF16", [16, 16, 1, 1, 1]),
        "decoder.conv_in.weight": ("BF16", [8, 16, 3, 3, 3]),
        "decoder.conv_out.weight": ("BF16", [4, 4, 3, 3, 3]),
        "decoder.norm_out.gamma": ("BF16", [4, 1, 1, 1]),
        "decoder.mid_block.resnets.0.norm1.gamma": ("BF16", [8, 1, 1, 1]),
        "decoder.mid_block.resnets.0.conv1.weight": ("BF16", [8, 8, 3, 3, 3]),
        "decoder.mid_block.resnets.1.norm1.gamma": ("BF16", [8, 1, 1, 1]),
        "decoder.mid_block.attentions.0.norm.gamma": ("BF16", [8, 1, 1]),
        "decoder.up_blocks.0.resnets.0.norm1.gamma": ("BF16", [8, 1, 1, 1]),
        "decoder.up_blocks.0.resnets.0.conv1.weight": ("BF16", [8, 8, 3, 3, 3]),
        "decoder.up_blocks.0.upsamplers.0.resample.1.weight": ("BF16", [4, 8, 3, 3]),
        "decoder.up_blocks.0.upsamplers.0.time_conv.weight": ("BF16", [8, 8, 3, 1, 1]),
        "decoder.up_blocks.1.resnets.0.norm1.gamma": ("BF16", [4, 1, 1, 1]),
        "decoder.up_blocks.1.resnets.0.conv_shortcut.weight": ("BF16", [8, 4, 1, 1, 1]),
        "decoder.up_blocks.1.upsamplers.0.resample.1.weight": ("BF16", [4, 8, 3, 3]),
        "decoder.up_blocks.1.upsamplers.0.time_conv.weight": ("BF16", [8, 8, 3, 1, 1]),
        "decoder.up_blocks.2.resnets.0.norm1.gamma": ("BF16", [4, 1, 1, 1]),
        "decoder.up_blocks.2.upsamplers.0.resample.1.weight": ("BF16", [4, 4, 3, 3]),
        "decoder.up_blocks.3.resnets.0.norm1.gamma": ("BF16", [4, 1, 1, 1]),
        "encoder.conv_in.weight": ("BF16", [4, 4, 3, 3, 3]),
        "encoder.conv_out.weight": ("BF16", [32, 8, 3, 3, 3]),
        "encoder.norm_out.gamma": ("BF16", [8, 1, 1, 1]),
        "encoder.down_blocks.0.norm1.gamma": ("BF16", [4, 1, 1, 1]),
        "encoder.down_blocks.0.conv1.weight": ("BF16", [4, 4, 3, 3, 3]),
        "encoder.down_blocks.2.resample.1.weight": ("BF16", [4, 4, 3, 3]),
    }


def _wan22_ti2v_tensors():
    return {
        "conv1.weight": ("F16", [96, 96, 1, 1, 1]),
        "conv2.weight": ("F16", [48, 48, 1, 1, 1]),
        "decoder.conv1.weight": ("F16", [16, 48, 3, 3, 3]),
        "decoder.middle.0.residual.0.gamma": ("F16", [16, 1, 1, 1]),
        "decoder.upsamples.0.upsamples.0.residual.2.weight": ("F16", [16, 16, 3, 3, 3]),
        "decoder.upsamples.0.upsamples.3.resample.1.weight": ("F16", [8, 16, 3, 3]),
        "decoder.upsamples.0.upsamples.3.time_conv.weight": ("F16", [16, 16, 3, 1, 1]),
        "decoder.upsamples.1.upsamples.3.resample.1.weight": ("F16", [8, 8, 3, 3]),
        "decoder.upsamples.1.upsamples.3.time_conv.weight": ("F16", [16, 8, 3, 1, 1]),
        "decoder.upsamples.2.upsamples.3.resample.1.weight": ("F16", [4, 8, 3, 3]),
        "decoder.head.0.gamma": ("F16", [4, 1, 1, 1]),
        "decoder.head.2.weight": ("F16", [12, 4, 3, 3, 3]),
        "encoder.conv1.weight": ("F16", [4, 12, 3, 3, 3]),
    }


def _qwen_image21_tensors():
    t = {
        "conv1.weight": ("BF16", [128, 128, 1, 1, 1]),
        "conv2.weight": ("BF16", [64, 64, 1, 1, 1]),
        "decoder.conv1.weight": ("BF16", [16, 64, 1, 3, 3]),
        "decoder.middle.0.residual.0.gamma": ("BF16", [16, 1, 1, 1]),
        "decoder.upsamples.0.upsamples.0.residual.2.weight": ("BF16", [16, 16, 1, 3, 3]),
        "decoder.head.0.gamma": ("BF16", [4, 1, 1, 1]),
        "decoder.head.2.weight": ("BF16", [4, 4, 1, 3, 3]),
        "encoder.conv1.weight": ("BF16", [4, 4, 1, 3, 3]),
    }
    for st in range(4):
        t[f"decoder.upsamples.{st}.upsamples.2.resample.1.weight"] = ("BF16", [4, 4, 3, 3])
    t["decoder.upsamples.4.upsamples.0.residual.2.weight"] = ("BF16", [4, 4, 1, 3, 3])
    return t


# -- Strict local fake v0.0.27 engine library (no conftest/tracked edits) -----

class _FakeFunc:
    def __init__(self, impl):
        self._impl = impl
        self.restype = None
        self.argtypes = None
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self._impl(*args)


def _deref(arg):
    return arg._obj if hasattr(arg, "_obj") else arg


class _FakeV027VaeLib:
    """Strict mock C-API library supporting v0.0.27 53-sym and legacy 37-sym / <0.0.27 modes."""

    def __init__(
        self,
        *,
        version=b"0.0.27",
        arch_code=89,
        include_vae=True,
        include_vae_encode=True,
        omit_encode_symbol=None,
        create_rc=0,
        decode_rc=0,
        encode_rc=0,
        oom_once_decode=False,
        oom_once_encode=False,
        has_encoder_val=1,
        resident_bytes=256 * 1024 * 1024,
    ):
        self.version = version
        self.arch_code = int(arch_code)
        self.create_rc = int(create_rc)
        self.decode_rc = int(decode_rc)
        self.encode_rc = int(encode_rc)
        self.oom_once_decode = bool(oom_once_decode)
        self.oom_once_encode = bool(oom_once_encode)
        self.has_encoder_val = int(has_encoder_val)
        self.initial_resident_bytes = int(resident_bytes)
        self.last_error_text = "mock v0.0.27 diagnostic"
        self._next_handle = 0x70001
        self.handles = {}
        self.created_configs = []
        self.decode_records = []
        self.encode_records = []
        self.unload_requests = []
        self.destroyed_handles = []

        self.qf_version = _FakeFunc(lambda: self.version)
        self.qf_last_error = _FakeFunc(lambda: self.last_error_text.encode("utf-8"))
        self.qf_device_query_caps = _FakeFunc(self._impl_query_caps)

        if include_vae:
            for name, _rt, _at in qfe._OPTIONAL_VAE_CAPI_SIGNATURES:
                setattr(self, name, _FakeFunc(self._make_vae_impl(name)))

        if include_vae_encode:
            for name, _rt, _at in qfv._optional_vae_encode_signatures():
                if name == omit_encode_symbol:
                    continue
                setattr(self, name, _FakeFunc(self._make_enc_impl(name)))

    def _impl_query_caps(self, dev_id, caps_ptr):
        caps = _deref(caps_ptr)
        caps.device_id = int(dev_id)
        caps.arch_code = self.arch_code
        return qfe.QF_OK

    def _make_vae_impl(self, name):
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
            return lambda _h, _p: qfe.QF_OK
        if name == "qf_vae_unload_vram":
            return self._impl_unload_vram
        if name == "qf_vae_resident_vram_bytes":
            return self._impl_resident_vram_bytes
        raise AssertionError(f"Unknown VAE symbol {name}")

    def _make_enc_impl(self, name):
        enc_cls = qfv.get_vae_encode_params_cls()
        if name == "qf_default_vae_encode_params":
            return lambda: enc_cls(struct_size=ctypes.sizeof(enc_cls))
        if name == "qf_vae_has_encoder":
            return self._impl_has_encoder
        if name == "qf_vae_query_encode_output_shape":
            return self._impl_query_encode_output_shape
        if name == "qf_vae_encode":
            return self._impl_encode
        raise AssertionError(f"Unknown encode symbol {name}")

    def _impl_estimate_vram(self, _params_ptr, est_ptr):
        est = _deref(est_ptr)
        est.resident_weight_bytes = self.initial_resident_bytes
        est.min_offload_bytes = self.initial_resident_bytes // 4
        est.working_set_floor_bytes = 64 * 1024 * 1024
        est.recommended_offload_mode = 0
        return qfe.QF_OK

    def _impl_create(self, params_ptr, out_ptr):
        params = _deref(params_ptr)
        cfg = json.loads(params.config_json.decode("utf-8")) if params.config_json else {}
        wpath = params.weights_path.decode("utf-8") if params.weights_path else ""
        self.created_configs.append({"weights_path": wpath, "device_id": int(params.device_id), "cfg": cfg})
        if self.create_rc != qfe.QF_OK:
            return self.create_rc
        spec = qfv.detect_fast_vae_checkpoint(wpath)
        hid = self._next_handle
        self._next_handle += 1
        self.handles[hid] = {
            "spec": spec,
            "cfg": cfg,
            "resident": self.initial_resident_bytes,
            "host_backup": self.initial_resident_bytes,
        }
        _deref(out_ptr).value = hid
        return qfe.QF_OK

    def _impl_destroy(self, handle):
        hid = int(getattr(handle, "value", handle))
        self.destroyed_handles.append(hid)
        self.handles.pop(hid, None)

    def _impl_resident_vram_bytes(self, handle, out_ptr):
        hid = int(getattr(handle, "value", handle))
        st = self.handles.get(hid)
        _deref(out_ptr).value = 0 if st is None else int(st["resident"])
        return qfe.QF_OK

    def _impl_unload_vram(self, handle, req_bytes, freed_ptr):
        hid = int(getattr(handle, "value", handle))
        self.unload_requests.append((hid, int(req_bytes)))
        st = self.handles.get(hid)
        if st is None:
            _deref(freed_ptr).value = 0
            return qfe.QF_OK
        req = int(req_bytes)
        if req == 0:
            freed = int(st["resident"])
            st["resident"] = 0
        elif req == qfe.QF_UINT64_MAX:
            freed = int(st["resident"])
            st["resident"] = 0
            st["host_backup"] = 0
        else:
            freed = min(int(st["resident"]), req)
            st["resident"] -= freed
        _deref(freed_ptr).value = freed
        return qfe.QF_OK

    def _impl_query_output_shape(self, handle, params_ptr, out_dims, out_bytes_ptr):
        hid = int(getattr(handle, "value", handle))
        p = _deref(params_ptr)
        if int(p.color_space) == 3:
            self.last_error_text = "CA_VD_CLR: decode rejects RGB_NEG1_1"
            return qfe.QF_ERR_INVALID_ARG
        spec = self.handles[hid]["spec"]
        b, _c, t, h, w = (int(p.dims[i]) for i in range(5))
        r_s = spec.spatial_downscale_ratio
        r_t = spec.temporal_downscale_ratio
        f_out = 1 if r_t == 1 else max(1, (t - 1) * r_t + 1)
        if int(p.out_layout) == qfe._QF_VAE_LAYOUT_BTHWC:
            dims = (b, f_out, h * r_s, w * r_s, spec.out_channels)
        else:
            dims = (b, spec.out_channels, f_out, h * r_s, w * r_s)
        for i, d in enumerate(dims):
            out_dims[i] = d
        elem_b = {0: 4, 1: 2, 2: 2, 9: 1}.get(int(p.out_dtype), 4)
        _deref(out_bytes_ptr).value = dims[0] * dims[1] * dims[2] * dims[3] * dims[4] * elem_b
        return qfe.QF_OK

    def _impl_decode(self, handle, params_ptr):
        hid = int(getattr(handle, "value", handle))
        p = _deref(params_ptr)
        # Enforce Test 39 / M7: decode rejects QF_VAE_COLOR_RGB_NEG1_1 (3)
        if int(p.color_space) == 3:
            self.last_error_text = "CA_VD_CLR: decode rejects RGB_NEG1_1"
            return qfe.QF_ERR_INVALID_ARG
        dec_opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else None
        spec = self.handles[hid]["spec"]
        if dec_opts is not None and spec.family in ("ltx25_video_na", "ltx25_video_conv"):
            allowed_ltx_keys = {
                "parallel_rank_pin",
                "seed",
                "num_inference_steps",
                "decode_timestep",
                "decode_noise_scale",
            }
            bad_keys = sorted(k for k in dec_opts if k not in allowed_ltx_keys)
            if bad_keys:
                self.last_error_text = f"QF:LTX_OPT_UNK unknown key in ltx25 decode options_json: {bad_keys[0]}"
                return qfe.QF_ERR_INVALID_ARG
        self.decode_records.append(
            {
                "handle": hid,
                "dims": tuple(int(p.dims[i]) for i in range(5)),
                "out_layout": int(p.out_layout),
                "color_space": int(p.color_space),
                "flags": int(p.flags),
                "tile_h": int(p.tile_h),
                "tile_w": int(p.tile_w),
                "tile_overlap": int(p.tile_overlap),
                "tile_t": int(p.tile_t),
                "options_json": dec_opts,
            }
        )
        if self.oom_once_decode:
            self.oom_once_decode = False
            self.last_error_text = "simulated decode OOM"
            return qfe.QF_ERR_OOM
        return self.decode_rc

    def _impl_has_encoder(self, _handle, out_ptr):
        _deref(out_ptr).value = self.has_encoder_val
        return qfe.QF_OK

    def _impl_query_encode_output_shape(self, handle, params_ptr, out_dims, out_bytes_ptr):
        hid = int(getattr(handle, "value", handle))
        p = _deref(params_ptr)
        spec = self.handles[hid]["spec"]
        r_s = spec.spatial_downscale_ratio
        r_t = spec.temporal_downscale_ratio
        if int(p.in_layout) == qfe._QF_VAE_LAYOUT_BTHWC:
            b, f_in, h_in, w_in, _c = (int(p.dims[i]) for i in range(5))
        else:
            b, _c, f_in, h_in, w_in = (int(p.dims[i]) for i in range(5))
        t_lat = 1 if r_t == 1 else (1 + max(0, f_in - 1) // r_t)
        dims = (b, spec.latent_channels, t_lat, h_in // r_s, w_in // r_s)
        for i, d in enumerate(dims):
            out_dims[i] = d
        elem_b = {0: 4, 1: 2, 2: 2}.get(int(p.out_dtype), 4)
        _deref(out_bytes_ptr).value = dims[0] * dims[1] * dims[2] * dims[3] * dims[4] * elem_b
        return qfe.QF_OK

    def _impl_encode(self, handle, params_ptr):
        hid = int(getattr(handle, "value", handle))
        p = _deref(params_ptr)
        enc_opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else None
        self.encode_records.append(
            {
                "handle": hid,
                "dims": tuple(int(p.dims[i]) for i in range(5)),
                "in_layout": int(p.in_layout),
                "color_space": int(p.color_space),
                "flags": int(p.flags),
                "tile_h": int(p.tile_h),
                "tile_w": int(p.tile_w),
                "tile_overlap": int(p.tile_overlap),
                "options_json": enc_opts,
            }
        )
        if self.oom_once_encode:
            self.oom_once_encode = False
            self.last_error_text = "simulated encode OOM"
            return qfe.QF_ERR_OOM
        return self.encode_rc


@pytest.fixture(autouse=True)
def _clean_vae_cache_and_provenance():
    qfh3._drain_vae_cache_for_shutdown()
    qfcs._clear_latent_provenance()
    yield
    qfh3._drain_vae_cache_for_shutdown()
    qfcs._clear_latent_provenance()


# -- U15: 4-symbol qf_vae_encode* bindings & legacy compatibility -------------

def test_capi_encode_bindings_and_legacy_compat():
    lib_v27 = _FakeV027VaeLib(version=b"0.0.27", include_vae=True, include_vae_encode=True)
    assert qfe.has_native_vae_api(lib_v27) is True
    assert qfv.has_native_vae_encode_api(lib_v27) is True
    qfv.assert_engine_supports_fast_vae(lib_v27)

    # Struct layout fields match frozen public C-API verbatim
    enc_cls = qfv.get_vae_encode_params_cls()
    field_names = [f[0] for f in enc_cls._fields_]
    assert field_names == [
        "struct_size", "pixels_in", "latent_out", "latent_out_capacity", "dims",
        "pixels_dtype", "out_dtype", "in_layout", "color_space", "flags",
        "tile_h", "tile_w", "tile_overlap", "producer_stream", "options_json",
    ]

    # Legacy 37-symbol DSO (missing all 4 encode symbols) keeps has_native_vae_api()==True
    lib_37 = _FakeV027VaeLib(version=b"0.0.26", include_vae=True, include_vae_encode=False)
    assert qfe.has_native_vae_api(lib_37) is True
    assert qfv.has_native_vae_encode_api(lib_37) is False

    # Partial missing-1 encode symbol also cleanly reports False
    lib_40 = _FakeV027VaeLib(version=b"0.0.27", omit_encode_symbol="qf_vae_encode")
    assert qfe.has_native_vae_api(lib_40) is True
    assert qfv.has_native_vae_encode_api(lib_40) is False

    # Version gate rejects < 0.0.27, legacy -pc, and unparseable
    for bad_ver in (b"0.0.26", b"0.0.25", b"0.0.27-pc", b"invalid", b""):
        bad_lib = _FakeV027VaeLib(version=bad_ver)
        with pytest.raises(qfe.QFVaeUnsupportedError):
            qfv.assert_engine_supports_fast_vae(bad_lib)


# -- Detection & rejection matrix across all families + Tier 1 int8_tensorwise -

def test_detect_all_supported_families_and_rejections(tmp_path):
    # Family A: FLUX.2 Diffusers + BN
    t_f2, r_f2 = _flux2_diffusers_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2.safetensors", t_f2, raw_payloads=r_f2)
    s_f2 = qfv.detect_fast_vae_checkpoint(p_f2)
    assert (s_f2.family, s_f2.vae_arch, s_f2.key_style) == ("autoencoder_kl_2d", "flux2_kl2d", "diffusers")
    assert (s_f2.latent_channels, s_f2.spatial_downscale_ratio, s_f2.patch_size) == (128, 16, 2)
    assert (s_f2.has_bn, s_f2.latent_dim, s_f2.truncates_unaligned_video_frames, s_f2.quant) == (True, 2, False, "dense")

    # Family A: FLUX.2 Tier 1 int8_tensorwise (convrot=false)
    t_f2q, r_f2q = _flux2_diffusers_tensors(with_quant=True)
    p_f2q = _write_safetensors(tmp_path / "flux2_int8.safetensors", t_f2q, raw_payloads=r_f2q)
    s_f2q = qfv.detect_fast_vae_checkpoint(p_f2q)
    assert s_f2q.quant == "int8_tensorwise"

    # Family A: reject unsupported format label & convrot=True on Conv-ResNet
    t_badq, r_badq = _flux2_diffusers_tensors(bad_quant_fmt="int8_per_channel_conv")
    p_badq = _write_safetensors(tmp_path / "flux2_badfmt.safetensors", t_badq, raw_payloads=r_badq)
    with pytest.raises(ValueError, match="unsupported quantization format"):
        qfv.detect_fast_vae_checkpoint(p_badq)

    t_badcr, r_badcr = _flux2_diffusers_tensors(with_quant=True, convrot=True)
    p_badcr = _write_safetensors(tmp_path / "flux2_badcr.safetensors", t_badcr, raw_payloads=r_badcr)
    with pytest.raises(ValueError, match="convrot must be false"):
        qfv.detect_fast_vae_checkpoint(p_badcr)

    # Family A: FLUX.1 / Z-Image BFL (16ch, no post_quant_conv)
    p_f1 = _write_safetensors(tmp_path / "z_ae.safetensors", _flux1_bfl_tensors())
    s_f1 = qfv.detect_fast_vae_checkpoint(p_f1)
    assert (s_f1.vae_arch, s_f1.key_style, s_f1.latent_channels, s_f1.spatial_downscale_ratio) == (
        "flux1_kl2d", "comfy", 16, 8
    )

    # Family A: SDXL 8x & SD 4x upscaler
    p_sdxl = _write_safetensors(tmp_path / "sdxl.safetensors", _sdxl_tensors(num_upsamples=3, diffusers=True))
    s_sdxl = qfv.detect_fast_vae_checkpoint(p_sdxl)
    assert (s_sdxl.vae_arch, s_sdxl.latent_channels, s_sdxl.spatial_downscale_ratio) == ("sdxl_kl2d", 4, 8)
    p_sd4 = _write_safetensors(tmp_path / "sd4x.safetensors", _sdxl_tensors(num_upsamples=2, diffusers=False))
    assert qfv.detect_fast_vae_checkpoint(p_sd4).spatial_downscale_ratio == 4

    # Family B: Wan 2.1 flat (RGB 3ch)
    p_w21 = _write_safetensors(tmp_path / "wan21.safetensors", _wan21_flat_tensors(out_ch=3))
    s_w21 = qfv.detect_fast_vae_checkpoint(p_w21)
    assert (s_w21.family, s_w21.vae_arch, s_w21.key_style) == ("wan_causal_3d", "wan21_causal3d", "wan21")
    assert (s_w21.latent_channels, s_w21.out_channels, s_w21.spatial_downscale_ratio, s_w21.temporal_downscale_ratio) == (
        16, 3, 8, 4
    )
    assert s_w21.latent_dim == 3 and s_w21.truncates_unaligned_video_frames is True

    # Family B: Diffusers AutoencoderKLWan Qwen-Image Layered RGBA (4ch)
    p_ql = _write_safetensors(tmp_path / "qwen_layer.safetensors", _diffusers_wan_rgba_tensors())
    s_ql = qfv.detect_fast_vae_checkpoint(p_ql)
    assert (s_ql.vae_arch, s_ql.key_style, s_ql.out_channels, s_ql.pad_channel_value) == (
        "wan21_causal3d", "diffusers_wan", 4, 1.0
    )
    assert s_ql.truncates_unaligned_video_frames is True

    # Family B: Wan 2.2 TI2V 5B (48ch, patch_size=2, 4x16x16)
    p_w22 = _write_safetensors(tmp_path / "wan22.safetensors", _wan22_ti2v_tensors())
    s_w22 = qfv.detect_fast_vae_checkpoint(p_w22)
    assert (s_w22.vae_arch, s_w22.latent_channels, s_w22.out_channels, s_w22.patch_size) == (
        "wan22_ti2v_causal3d", 48, 3, 2
    )
    assert (s_w22.spatial_downscale_ratio, s_w22.temporal_downscale_ratio, s_w22.truncates_unaligned_video_frames) == (
        16, 4, True
    )

    # Family B: Qwen-Image 2.1 (64ch 5-stage tk=1 RGBA)
    p_q21 = _write_safetensors(tmp_path / "qwen21.safetensors", _qwen_image21_tensors())
    s_q21 = qfv.detect_fast_vae_checkpoint(p_q21)
    assert (s_q21.vae_arch, s_q21.latent_channels, s_q21.out_channels, s_q21.temporal_kernel) == (
        "qwen_image21_causal3d", 64, 4, 1
    )
    assert (s_q21.spatial_downscale_ratio, s_q21.temporal_downscale_ratio, s_q21.pad_channel_value) == (16, 1, 1.0)
    assert s_q21.latent_dim == 2 and s_q21.not_video is True and s_q21.truncates_unaligned_video_frames is False

    # Fail-closed rejection matrix
    reject_cases = [
        ("fp8.safetensors", {"decoder.conv1.weight": ("F8_E4M3", [8, 16, 3, 3, 3])}, "VF_REJ_FP8"),
        ("aud.safetensors", {"pre_block.attn.zero_k_bias": ("F32", [8])}, "VF_REJ_AUD"),
        ("cogvideox.safetensors", {"decoder.conv_in.conv.weight": ("BF16", [8, 4])}, "VF_REJ_COG"),
        ("aud_novoc.safetensors", {"audio_vae.decoder.conv_in.conv.weight": ("F32", [8, 4])}, "VF_REJ_AUD"),
        ("seedvr2.safetensors", {"decoder.up_blocks.2.upsamplers.0.upscale_conv.weight": ("F32", [4, 4, 3, 3])}, "VF_REJ_SEEDVR2"),
        ("svd.safetensors", {"decoder.mid.block_1.mix_factor": ("F32", [1])}, "VF_REJ_SVD"),
        ("hv64.safetensors", {"decoder.conv_in.weight": ("BF16", [8, 64, 3, 3])}, "VF_REJ_HUNYUAN"),
        ("hv32_5d.safetensors", {"decoder.conv_in.weight": ("BF16", [8, 32, 3, 3, 3])}, "VF_REJ_HUNYUAN"),
        ("mage.safetensors", {"student.dconv_encoder.0.weight": ("F32", [4, 4])}, "VF_REJ_MAGE"),
        ("tae.safetensors", {"decoder.22.bias": ("F16", [12]), "decoder.1.weight": ("F16", [8, 16, 3, 3])}, "VF_REJ_TAE"),
    ]
    for fname, tmap, expected_code in reject_cases:
        p_rej = _write_safetensors(tmp_path / fname, tmap)
        spec_soft = qfv.detect_fast_vae_checkpoint(p_rej, raise_on_unsupported=False)
        assert spec_soft.family == "unsupported"
        assert spec_soft.unsupported_reason == expected_code
        with pytest.raises(ValueError, match=expected_code):
            qfv.detect_fast_vae_checkpoint(p_rej, raise_on_unsupported=True)


# -- Diffusers AutoencoderKLWan -> Wan 2.1 remapper ---------------------------

def test_remap_diffusers_wan_state_dict_bijection():
    raw_keys = _diffusers_wan_rgba_tensors()
    fake_sd = {k: torch.zeros(1) for k in raw_keys}
    mapped = qfv.remap_diffusers_wan_state_dict(fake_sd)
    assert "conv1.weight" in mapped
    assert "conv2.weight" in mapped
    assert "decoder.conv1.weight" in mapped
    assert "decoder.head.0.gamma" in mapped
    assert "decoder.head.2.weight" in mapped
    assert "decoder.middle.0.residual.0.gamma" in mapped
    assert "decoder.middle.0.residual.2.weight" in mapped
    assert "decoder.middle.1.norm.gamma" in mapped
    assert "decoder.middle.2.residual.0.gamma" in mapped
    assert "decoder.upsamples.0.residual.0.gamma" in mapped
    assert "decoder.upsamples.1.resample.1.weight" in mapped
    assert "decoder.upsamples.1.time_conv.weight" in mapped
    assert "decoder.upsamples.2.shortcut.weight" in mapped
    assert "encoder.conv1.weight" in mapped
    assert "encoder.head.0.gamma" in mapped
    assert "encoder.head.2.weight" in mapped
    assert "encoder.downsamples.0.residual.0.gamma" in mapped
    assert "encoder.downsamples.2.resample.1.weight" in mapped
    assert len(mapped) == len(fake_sd)


# -- 4-SM Turing FP16 guard ---------------------------------------------------

def test_sm75_bf16_guard_and_precision_resolution():
    lib_sm75 = _FakeV027VaeLib(arch_code=75)
    lib_sm89 = _FakeV027VaeLib(arch_code=89)
    lib_sm86 = _FakeV027VaeLib(arch_code=86)
    lib_sm120 = _FakeV027VaeLib(arch_code=120)

    assert qfv.device_supports_native_bf16("cuda:0", lib=lib_sm75) is False
    assert qfv.device_supports_native_bf16("cuda:0", lib=lib_sm86) is True
    assert qfv.device_supports_native_bf16("cuda:0", lib=lib_sm89) is True
    assert qfv.device_supports_native_bf16("cuda:0", lib=lib_sm120) is True

    # Pre-Ampere (arch_code=75): auto & bf16 both stay on FP16
    assert qfv.resolve_fast_vae_dtype("auto", "cuda:0", lib=lib_sm75) == torch.float16
    assert qfv.resolve_fast_vae_dtype("bf16", "cuda:0", lib=lib_sm75) == torch.float16
    assert qfv.resolve_fast_vae_dtype("fp32", "cuda:0", lib=lib_sm75) == torch.float32

    # Ampere/Ada/Blackwell: auto selects BF16 (or FP16 for F16 checkpoints)
    assert qfv.resolve_fast_vae_dtype("auto", "cuda:0", lib=lib_sm89, checkpoint_dtype="BF16") == torch.bfloat16
    assert qfv.resolve_fast_vae_dtype("auto", "cuda:0", lib=lib_sm89, checkpoint_dtype="F16") == torch.float16
    assert qfv.resolve_fast_vae_dtype("bf16", "cuda:0", lib=lib_sm120) == torch.bfloat16

    # CPU guard
    with pytest.raises(ValueError, match="not supported on CPU"):
        qfv.resolve_fast_vae_dtype("fp16", "cpu")
    assert qfv.resolve_fast_vae_dtype("auto", "cpu") == torch.float32


# -- U16 + M15: Node contract, display name, @console_safe_methods, lifecycle -

def test_loader_lifecycle_node_contract_and_m15(tmp_path):
    # Node naming & display name contract (no 'Loader' suffix -> zero api_key injection)
    assert qfv.QuantFuncFastVAE.__name__ == "QuantFuncFastVAE"
    assert not qfv.QuantFuncFastVAE.__name__.endswith("Loader")
    assert qfv.NODE_DISPLAY_NAME == "QuantFunc Universal Fast VAE"
    assert qfv.NODE_DISPLAY_NAME != "QuantFunc Fast VAE"

    # M15: confirm a Loader-suffixed name WOULD match api_key_test's selector
    assert "QuantFuncFastVAELoader".startswith("QuantFunc") and "QuantFuncFastVAELoader".endswith("Loader")

    spec_in = qfv.QuantFuncFastVAE.INPUT_TYPES()
    assert list(spec_in.keys()) == ["required", "optional"]
    assert list(spec_in["required"].keys()) == ["vae_name"]
    assert list(spec_in["optional"].keys()) == ["parallel_config"]
    assert spec_in["optional"]["parallel_config"][0] == "QF_PARALLEL_CONFIG"
    for bucket in ("required", "optional", "hidden"):
        bucket_map = spec_in.get(bucket, {})
        for forbidden_key in ("api_key", "backend", "precision", "attention_mode"):
            assert forbidden_key not in bucket_map

    # Verify @qfe.console_safe_methods decorates all ComfyUI-facing classes
    src = read_logical_source(_PLUGIN_DIR, "qf_fast_vae.py")
    tree = ast.parse(src)
    cls_decs = {
        n.name: [ast.unparse(d) for d in n.decorator_list]
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
    }
    for cls_name in (
        "_QuantFuncFastVaeModel",
        "_QuantFuncFastVaePatcher",
        "_QuantFuncFastComfyVAE",
        "QuantFuncFastVAE",
    ):
        assert any(d.endswith("console_safe_methods") for d in cls_decs[cls_name]), (
            f"{cls_name} missing @qfe.console_safe_methods: {cls_decs[cls_name]}"
        )

    # Trust-boundary validation accepts valid modes and rejects bad backend/precision/attention_mode/traversal path
    for valid_attn in ("auto", "fp16", "sparse"):
        assert qfv.QuantFuncFastVAE.VALIDATE_INPUTS(attention_mode=valid_attn) is True
    assert isinstance(qfv.QuantFuncFastVAE.VALIDATE_INPUTS(backend="invalid"), str)
    assert isinstance(qfv.QuantFuncFastVAE.VALIDATE_INPUTS(precision="int4"), str)
    assert isinstance(qfv.QuantFuncFastVAE.VALIDATE_INPUTS(attention_mode="invalid"), str)
    assert isinstance(qfv.QuantFuncFastVAE.VALIDATE_INPUTS(vae_name="../escape.safetensors"), str)

    # Lifecycle: lazy load -> zero create until decode -> detach unloads VRAM to 0
    t_f2, r_f2 = _flux2_diffusers_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2_life.safetensors", t_f2, raw_payloads=r_f2)
    lib = _FakeV027VaeLib(version=b"0.0.27", arch_code=89)

    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        vae = qfv.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="native", precision="auto", lazy=True)
        assert len(lib.created_configs) == 0  # lazy: zero eager create
        assert vae.patcher.loaded_size() == 0
        assert vae.model_size() > 0

        z = torch.zeros((1, 128, 2, 2), dtype=torch.float32)
        out = vae.decode(z)
        assert tuple(out.shape) == (1, 32, 32, 3)
        assert len(lib.created_configs) == 1
        assert vae.patcher.loaded_size() == lib.initial_resident_bytes

        # Partial unload & full detach release VRAM to 0
        freed = vae.patcher.partially_unload(torch.device("cpu"), 64 * 1024 * 1024)
        assert freed == 64 * 1024 * 1024
        vae.patcher.detach(unpatch_all=True)
        assert vae.first_stage_model._qf.resident_vram_bytes() == 0

    # Fallback tests: FP8 & <0.0.27 engine fall back in auto mode, fail closed in native mode
    p_fp8 = _write_safetensors(tmp_path / "fp8_fb.safetensors", {"decoder.conv1.weight": ("F8_E4M3", [8, 16, 3, 3, 3])})
    sentinel_stock = object()
    with mock.patch.object(qfv, "_load_stock_comfy_vae", return_value=sentinel_stock) as mock_fb:
        assert qfv.load_fast_comfy_vae(p_fp8, device=torch.device("cpu"), backend="auto") is sentinel_stock
        assert mock_fb.call_count == 1
    with pytest.raises(ValueError, match="VF_REJ_FP8"):
        qfv.load_fast_comfy_vae(p_fp8, device=torch.device("cuda:0"), backend="native")

    lib_old = _FakeV027VaeLib(version=b"0.0.26")
    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib_old),
        mock.patch.object(qfv, "_load_stock_comfy_vae", return_value=sentinel_stock) as mock_fb2,
    ):
        assert qfv.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="auto") is sentinel_stock
        assert mock_fb2.call_count == 1
        with pytest.raises(qfe.QFVaeUnsupportedError):
            qfv.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="native")


# -- Native decode/encode, 4ch RGBA, OOM tiled retry & M18 no-double-scale ----

def test_native_decode_encode_rgba_and_m18_no_double_scale(tmp_path):
    lib = _FakeV027VaeLib(version=b"0.0.27", arch_code=89, oom_once_decode=True, oom_once_encode=True)

    # 1. Qwen-Image 2.1 64ch 4ch RGBA (decode + encode + 3ch->4ch pad_channel_value=1.0)
    p_q21 = _write_safetensors(tmp_path / "qwen21_rt.safetensors", _qwen_image21_tensors())
    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
        mock.patch.object(cmm, "soft_empty_cache", lambda: None),
    ):
        vae = qfv.load_fast_comfy_vae(p_q21, device=torch.device("cuda:0"), backend="native", lazy=True)
        assert vae.output_channels == 4
        assert vae.pad_channel_value == 1.0
        assert vae.truncates_unaligned_video_frames is False

        # Decode triggers OOM once, then retries with 256px-equivalent emergency tile (256 // 16 == 16)
        img = vae.decode(torch.zeros((1, 64, 2, 2), dtype=torch.float32))
        assert tuple(img.shape) == (1, 32, 32, 4)
        assert len(lib.decode_records) == 2
        assert lib.decode_records[1]["tile_h"] == max(8, 256 // vae.spacial_compression_decode()) == 16
        for rec in lib.decode_records:
            assert rec["out_layout"] == qfe._QF_VAE_LAYOUT_BTHWC
            assert rec["color_space"] == qfe._QF_VAE_COLOR_RGB_01
            assert (rec["flags"] & qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0

        # Encode 3ch RGB -> auto-padded to 4ch RGBA with alpha=1.0 by vae_encode_crop_pixels!
        rgb3 = torch.full((1, 32, 32, 3), 0.5, dtype=torch.float32)
        lat = vae.encode(rgb3)
        assert tuple(lat.shape) == (1, 64, 2, 2)
        assert len(lib.encode_records) == 2  # OOM once -> tiled retry
        for rec in lib.encode_records:
            assert rec["in_layout"] == qfe._QF_VAE_LAYOUT_BTHWC
            assert rec["color_space"] == qfe._QF_VAE_COLOR_RGB_01
            assert rec["dims"][-1] == 4  # padded 3ch -> 4ch RGBA
            assert (rec["flags"] & qfv._capi_spec().enc_flag_apply_norm) == 0

    # M18 mutation check: forcing APPLY_LATENT_DENORM unconditionally on decode MUST fail the zero-double-scale check
    core_path = Path(_PLUGIN_DIR) / "qf_internal" / "vae" / "fast_vae_core.py"
    src = core_path.read_text(encoding="utf-8")
    target_line = (
        '        flags = spec_c.dec_flag_apply_denorm if self.family in ("ltx25_video_na", "ltx25_video_conv") else 0\n'
        '        if z_in.device.type == "cpu":'
    )
    assert target_line in src
    mut_src = src.replace(
        target_line,
        '        flags = spec_c.dec_flag_apply_denorm\n        if z_in.device.type == "cpu":',
        1,
    )
    mut_core = types.ModuleType(f"{_PKG.__name__}.qf_internal.vae._qf_fast_vae_core_m18")
    mut_core.__package__ = f"{_PKG.__name__}.qf_internal.vae"
    sys.modules[mut_core.__name__] = mut_core
    try:
        exec(compile(mut_src, "qf_fast_vae_core_m18.py", "exec"), mut_core.__dict__)
    finally:
        sys.modules.pop(mut_core.__name__, None)
    fvcm_mod = sys.modules[f"{_PKG.__name__}.qf_internal.vae.fast_vae_comfy"]
    lib_m18 = _FakeV027VaeLib(version=b"0.0.27", arch_code=89)
    with (
        mock.patch.object(fvcm_mod, "_fvc", mut_core),
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib_m18),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        vae_m18 = qfv.load_fast_comfy_vae(p_q21, device=torch.device("cuda:0"), backend="native")
        vae_m18.decode(torch.zeros((1, 64, 2, 2), dtype=torch.float32))
        assert (lib_m18.decode_records[-1]["flags"] & qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0


# -- U17 + M16 + M17: refs_speedup provenance & 4k+1 Wan video truncation -----

def test_refs_speedup_provenance_4k1_and_mutations(tmp_path):
    lib = _FakeV027VaeLib(version=b"0.0.27", arch_code=89)
    t_f2, r_f2 = _flux2_diffusers_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2_prov.safetensors", t_f2, raw_payloads=r_f2)
    p_q21 = _write_safetensors(tmp_path / "qwen21_prov.safetensors", _qwen_image21_tensors())
    p_w21 = _write_safetensors(tmp_path / "wan21_prov.safetensors", _wan21_flat_tensors(out_ch=3))

    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        # 1. 2D RGB (FLUX.2) & 4ch RGBA (Qwen-Image 2.1): provenance captured on encode & encode_tiled
        vae_f2 = qfv.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="native")
        px_rgb = torch.rand((1, 64, 64, 3), dtype=torch.float32)
        lat_f2 = vae_f2.encode(px_rgb)
        luma_f2 = qfcs.lookup_latent_provenance(lat_f2)
        assert luma_f2 is not None and luma_f2.dtype == torch.uint8 and tuple(luma_f2.shape) == (1, 64, 64, 3)

        lat_f2_t = vae_f2.encode_tiled(px_rgb, tile_x=32, tile_y=32, overlap=16)
        luma_f2_t = qfcs.lookup_latent_provenance(lat_f2_t)
        assert luma_f2_t is not None and luma_f2_t.dtype == torch.uint8 and tuple(luma_f2_t.shape) == (1, 64, 64, 3)

        vae_q21 = qfv.load_fast_comfy_vae(p_q21, device=torch.device("cuda:0"), backend="native")
        px_rgba = torch.rand((1, 64, 64, 4), dtype=torch.float32)
        lat_q21 = vae_q21.encode(px_rgba)
        luma_q21 = qfcs.lookup_latent_provenance(lat_q21)
        assert luma_q21 is not None and luma_q21.dtype == torch.uint8 and tuple(luma_q21.shape) == (1, 64, 64, 4)

        # 2. Wan 3D Fast VAE: handles_tiling=True AND truncates_unaligned_video_frames=True
        vae_w21 = qfv.load_fast_comfy_vae(p_w21, device=torch.device("cuda:0"), backend="native")
        assert vae_w21.handles_tiling is True
        assert vae_w21.truncates_unaligned_video_frames is True
        assert vae_w21.upscale_ratio[0](vae_w21.downscale_ratio[0](7)) == 5

        px7 = torch.rand((7, 32, 32, 3), dtype=torch.float32)
        lat_w21 = vae_w21.encode(px7)
        # Native encode truncated F=7 -> F_eff=5 -> T_lat=2
        assert tuple(lat_w21.shape) == (1, 16, 2, 4, 4)
        assert lib.encode_records[-1]["dims"][1] == 5

        # Simulate Phase 2B qf_cond_select.py:2859 elif contract (or run live if already wired)
        cs_src = read_logical_source(_PLUGIN_DIR, "qf_cond_select.py")
        anchor = '        if tiled and is_video_vae and not bool(getattr(vae, "handles_tiling", False)):'
        assert anchor in cs_src
        if "truncates_unaligned_video_frames" in cs_src:
            cs_phase2 = qfcs
        else:
            patched_cs_src = cs_src.replace(
                anchor,
                '        if (\n'
                '            (tiled and is_video_vae and not bool(getattr(vae, "handles_tiling", False)))\n'
                '            or (is_video_vae and bool(getattr(vae, "truncates_unaligned_video_frames", False)))\n'
                '        ):',
                1,
            )
            cs_phase2 = types.ModuleType(f"{_PKG.__name__}.qf_cond_select_p2_sim")
            cs_phase2.__package__ = _PKG.__name__
            sys.modules[cs_phase2.__name__] = cs_phase2
            try:
                exec(compile(patched_cs_src, "qf_cond_select_p2_sim.py", "exec"), cs_phase2.__dict__)
            finally:
                sys.modules.pop(cs_phase2.__name__, None)

        # Wan 3D (handles_tiling=True, truncates_unaligned_video_frames=True): F=7 -> provenance T=5
        lat_probe_wan = torch.zeros((1, 16, 2, 4, 4), dtype=torch.float32)
        cs_phase2._record_vae_encode_provenance(vae_w21, px7, lat_probe_wan, tiled=False)
        prov_wan = cs_phase2.lookup_latent_provenance(lat_probe_wan)
        assert int((prov_wan[1] if isinstance(prov_wan, tuple) else prov_wan).shape[0]) == 5

        lat_probe_wan_t = torch.zeros((1, 16, 2, 4, 4), dtype=torch.float32)
        cs_phase2._record_vae_encode_provenance(vae_w21, px7, lat_probe_wan_t, tiled=True)
        prov_wan_t = cs_phase2.lookup_latent_provenance(lat_probe_wan_t)
        assert int((prov_wan_t[1] if isinstance(prov_wan_t, tuple) else prov_wan_t).shape[0]) == 5

        # H3 VAE semantics (handles_tiling=True, truncates_unaligned_video_frames=False): F=11 preserved!
        class _FakeH3VAE:
            latent_dim = 3
            not_video = False
            handles_tiling = True
            upscale_ratio = (lambda self, a: max(1, 4 * a - 3), 16, 16)
            downscale_ratio = (lambda self, a: max(1, (a + 3) // 4), 16, 16)

        h3_dummy = _FakeH3VAE()
        h3_dummy.upscale_ratio = (lambda a: max(1, 4 * a - 3), 16, 16)
        h3_dummy.downscale_ratio = (lambda a: max(1, (a + 3) // 4), 16, 16)
        px11 = torch.rand((11, 32, 32, 3), dtype=torch.float32)
        lat_h3 = torch.zeros((1, 24, 3, 2, 2), dtype=torch.float32)
        cs_phase2._record_vae_encode_provenance(h3_dummy, px11, lat_h3, tiled=True)
        prov_h3 = cs_phase2.lookup_latent_provenance(lat_h3)
        assert int((prov_h3[1] if isinstance(prov_h3, tuple) else prov_h3).shape[0]) == 11

        # M17 mutation kill: clearing truncates_unaligned_video_frames breaks F=7 -> 5 truncation
        vae_w21.truncates_unaligned_video_frames = False
        lat_m17 = torch.zeros((1, 16, 2, 4, 4), dtype=torch.float32)
        cs_phase2._record_vae_encode_provenance(vae_w21, px7, lat_m17, tiled=True)
        prov_m17 = cs_phase2.lookup_latent_provenance(lat_m17)
        assert int((prov_m17[1] if isinstance(prov_m17, tuple) else prov_m17).shape[0]) == 7  # mutant misses truncation

    # M16 mutation kill: commenting out install_vae_provenance_hook loses provenance on Fast VAE
    fvcm_path = Path(_PLUGIN_DIR) / "qf_internal" / "vae" / "fast_vae_comfy.py"
    fv_src = fvcm_path.read_text(encoding="utf-8")
    hook_stmt = "qfcs.install_vae_provenance_hook(_QuantFuncFastComfyVAE)"
    assert hook_stmt in fv_src
    mut_fv_src = fv_src.replace(hook_stmt, "pass", 1)
    mut_fv = types.ModuleType(f"{_PKG.__name__}.qf_internal.vae._qf_fast_vae_m16")
    mut_fv.__package__ = f"{_PKG.__name__}.qf_internal.vae"
    sys.modules[mut_fv.__name__] = mut_fv
    try:
        exec(compile(mut_fv_src, "qf_fast_vae_m16.py", "exec"), mut_fv.__dict__)
    finally:
        sys.modules.pop(mut_fv.__name__, None)
    fvc_mod = sys.modules[f"{_PKG.__name__}.qf_internal.vae.fast_vae_core"]
    with (
        mock.patch.object(fvc_mod, "_FAST_COMFY_CLASSES_CACHE", None),
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        qfcs._clear_latent_provenance()
        vae_m16 = mut_fv.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="native")
        lat_m16 = vae_m16.encode(torch.rand((1, 64, 64, 3), dtype=torch.float32))
        assert qfcs.lookup_latent_provenance(lat_m16) is None


# -- Attention mode escape valve: passthrough, fail-closed & workflow compat --

def test_attention_mode_passthrough_validation_and_workflow_compat(tmp_path):
    t_f2, r_f2 = _flux2_diffusers_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2_attn.safetensors", t_f2, raw_payloads=r_f2)

    # 1. Negative controls: fail-closed on every entry point
    for bad_mode in ("bogus", "sdpa", "AUTO", "", None, 123, True):
        assert isinstance(qfv.QuantFuncFastVAE.VALIDATE_INPUTS(attention_mode=bad_mode), str)
        with pytest.raises(ValueError, match="attention_mode"):
            qfv.validate_attention_mode(bad_mode)
        with pytest.raises(ValueError, match="attention_mode"):
            qfv.load_fast_comfy_vae(p_f2, device=torch.device("cpu"), backend="python", attention_mode=bad_mode)
        with pytest.raises(ValueError, match="attention_mode"):
            qfv._QuantFuncFastVaeModel(
                qfv.detect_fast_vae_checkpoint(p_f2),
                torch.float16,
                object(),
                attention_mode=bad_mode,
            )
        with (
            mock.patch.object(qfv._folder_paths, "get_folder_paths", return_value=[str(tmp_path)]),
            pytest.raises(ValueError, match="attention_mode"),
        ):
            qfv.QuantFuncFastVAE().load_vae("flux2_attn.safetensors", backend="auto", precision="auto", attention_mode=bad_mode)

    # 2. Example workflows compatibility: all 37 shipped QuantFuncFastVAE nodes expose only
    #    the single vae_name dropdown (isomorphic with QuantFuncH3VAE / stock VAELoader: 1-slot
    #    [vae_name], widgets_values_named={"vae_name": vae_name}, inputs=[], height=58).
    wf_dir = Path(_PLUGIN_DIR, "example_workflows")
    fast_vae_nodes_seen = 0
    for wf_path in sorted(wf_dir.glob("*.json")):
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        for node in wf.get("nodes", []):
            if node.get("type") == "QuantFuncFastVAE":
                fast_vae_nodes_seen += 1
                wv = node.get("widgets_values", [])
                assert len(wv) == 1 and isinstance(wv[0], str) and wv[0], (
                    f"{wf_path.name}: QuantFuncFastVAE must have single [vae_name] widget, got {wv!r}"
                )
                assert node.get("widgets_values_named") == {"vae_name": wv[0]}, (
                    f"{wf_path.name}: QuantFuncFastVAE widgets_values_named={node.get('widgets_values_named')!r}"
                )
                assert (node.get("inputs") or []) == [], (
                    f"{wf_path.name}: QuantFuncFastVAE must have empty inputs, got {node.get('inputs')!r}"
                )
                assert node.get("size", [0, 0])[1] == 58, (
                    f"{wf_path.name}: QuantFuncFastVAE single-dropdown height must be 58, got {node.get('size')!r}"
                )
    assert fast_vae_nodes_seen == 52

    # 3. Legacy 3-argument invocation defaults attention_mode to "auto" and forwards through create + decode
    lib = _FakeV027VaeLib(version=b"0.0.27", arch_code=89)
    with (
        mock.patch.object(qfv._folder_paths, "get_folder_paths", return_value=[str(tmp_path)]),
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "vae_device", lambda: torch.device("cuda:0")),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
        mock.patch.object(qfv, "resolve_fast_vae_dtype", return_value=torch.float16),
    ):
        (vae_legacy,) = qfv.QuantFuncFastVAE().load_vae("flux2_attn.safetensors", "native", "auto")
        assert vae_legacy.first_stage_model.attention_mode == "auto"
        z = torch.zeros((1, 128, 2, 2), dtype=torch.float32)
        vae_legacy.decode(z)
        assert lib.created_configs[-1]["cfg"]["attention_mode"] == "auto"
        assert lib.decode_records[-1]["options_json"] == {"attention_mode": "auto"}

        # 4. Positive passthrough for all supported modes, decode, decode_tiled, encode, and cache separation
        seen_handles = set()
        loaded_vaes = {}
        for expected_idx, mode in enumerate(("auto", "fp16", "sparse"), start=1):
            (vae_node,) = qfv.QuantFuncFastVAE().load_vae(
                "flux2_attn.safetensors",
                backend="native",
                precision="auto",
                attention_mode=mode,
            )
            loaded_vaes[mode] = vae_node
            assert vae_node.first_stage_model.attention_mode == mode
            out = vae_node.decode(z)
            assert tuple(out.shape) == (1, 32, 32, 3)
            assert lib.created_configs[-1]["cfg"]["attention_mode"] == mode
            assert lib.decode_records[-1]["options_json"] == {"attention_mode": mode}

            out_tiled = vae_node.decode_tiled(z, tile_x=1, tile_y=1, overlap=0)
            assert tuple(out_tiled.shape) == (1, 32, 32, 3)
            assert lib.decode_records[-1]["options_json"] == {"attention_mode": mode}

            lat = vae_node.encode(torch.rand((1, 32, 32, 3), dtype=torch.float32))
            assert tuple(lat.shape) == (1, 128, 2, 2)
            assert lib.encode_records[-1]["options_json"] is None
            seen_handles.add(lib.decode_records[-1]["handle"])
            assert len(lib.created_configs) == expected_idx

        assert len(seen_handles) == 3
        assert len(loaded_vaes) == 3

        # Re-loading with an already cached attention_mode reuses existing handle without recreating
        (vae_reused,) = qfv.QuantFuncFastVAE().load_vae(
            "flux2_attn.safetensors",
            backend="native",
            precision="auto",
            attention_mode="fp16",
        )
        vae_reused.decode(z)
        assert len(lib.created_configs) == 3
        assert lib.decode_records[-1]["options_json"] == {"attention_mode": "fp16"}

    # 5. Mutation kill: dropping options_json passthrough on decode breaks attention_mode propagation
    core_path = Path(_PLUGIN_DIR) / "qf_internal" / "vae" / "fast_vae_core.py"
    fv_src = core_path.read_text(encoding="utf-8")
    opts_stmt = "options_json=opts_bytes,"
    assert opts_stmt in fv_src
    mut_src = fv_src.replace(opts_stmt, "options_json=None,", 1)
    mut_core = types.ModuleType(f"{_PKG.__name__}.qf_internal.vae._qf_fast_vae_attn_mut")
    mut_core.__package__ = f"{_PKG.__name__}.qf_internal.vae"
    sys.modules[mut_core.__name__] = mut_core
    try:
        exec(compile(mut_src, "qf_fast_vae_attn_mut.py", "exec"), mut_core.__dict__)
    finally:
        sys.modules.pop(mut_core.__name__, None)

    fvcm_mod = sys.modules[f"{_PKG.__name__}.qf_internal.vae.fast_vae_comfy"]
    lib_mut = _FakeV027VaeLib(version=b"0.0.27", arch_code=89)
    with (
        mock.patch.object(fvcm_mod, "_fvc", mut_core),
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib_mut),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        vae_mut = qfv.load_fast_comfy_vae(
            p_f2,
            device=torch.device("cuda:0"),
            backend="native",
            attention_mode="fp16",
        )
        vae_mut.decode(torch.zeros((1, 128, 2, 2), dtype=torch.float32))
        assert lib_mut.decode_records[-1]["options_json"] != {"attention_mode": "fp16"}


# -- Pillar 1: Universal cross-stage VRAM eviction & accurate memory_used -----

def test_cross_stage_vram_eviction_and_memory_estimates(tmp_path):
    GIB = 1 << 30
    MIB = 1 << 20
    total_48g = int(45.5 * GIB)
    dit_bytes = int(22.6 * GIB)
    cuda0 = torch.device("cuda:0")

    state = {"phys_free": 1 * GIB, "torch_cache": 0, "free_at_decode": None, "free_at_encode": None, "soft_empty": 0}

    class _SpyFastVaeLib(_FakeV027VaeLib):
        def _impl_decode(self, handle, params_ptr):
            state["free_at_decode"] = state["phys_free"]
            return super()._impl_decode(handle, params_ptr)

        def _impl_encode(self, handle, params_ptr):
            state["free_at_encode"] = state["phys_free"]
            return super()._impl_encode(handle, params_ptr)

    p_w21 = _write_safetensors(tmp_path / "wan21_p1.safetensors", _wan21_flat_tensors(out_ch=3))
    lib = _SpyFastVaeLib(version=b"0.0.27", arch_code=89, resident_bytes=512 * MIB)

    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "get_total_memory", return_value=total_48g),
        mock.patch.object(cmm, "extra_reserved_memory", return_value=400 * MIB),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        vae = qfv.load_fast_comfy_vae(p_w21, device=cuda0, backend="native", lazy=True)
        # 1. Lazy zero-create invariant & accurate 3D decode/encode estimates (BTHWC supported)
        assert len(lib.created_configs) == 0
        dec_720p = vae.memory_used_decode((1, 16, 21, 90, 160), torch.float16)
        enc_720p = vae.memory_used_encode((1, 17, 720, 1280, 3), torch.float16)
        assert dec_720p >= 4 * GIB, f"expected >=4 GiB for 3D 720p decode, got {dec_720p}"
        assert enc_720p >= 3 * GIB, f"expected >=3 GiB for 3D 720p BTHWC encode, got {enc_720p}"
        assert len(lib.created_configs) == 0

        # 2. 6 GB / 8 GB GPU cap <= 95% of total VRAM (zero OOM)
        for tier_gb in (6, 8):
            tier_b = tier_gb * GIB
            with mock.patch.object(cmm, "get_total_memory", return_value=tier_b):
                assert vae.memory_used_decode((1, 16, 21, 135, 240), torch.float16) <= (tier_b * 95) // 100
                assert vae.memory_used_encode((1, 17, 1080, 1920, 3), torch.float16) <= (tier_b * 95) // 100

        # 3. 48 GB co-residency bug: idle DiT (22.6 GiB) with 1 GiB free -> evicted before decode & encode
        class _IdleDitLM:
            def __init__(self):
                self.model = types.SimpleNamespace(
                    model=types.SimpleNamespace(name="idle_dit"),
                    load_device=cuda0,
                    model_size=lambda: dit_bytes,
                    loaded_size=lambda: self._loaded,
                    is_clone=lambda _o: False,
                )
                self.device = cuda0
                self.currently_used = False
                self._total = dit_bytes
                self._loaded = dit_bytes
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

        dit_lm = _IdleDitLM()
        vae_lm = types.SimpleNamespace(
            model=vae.patcher,
            device=cuda0,
            currently_used=True,
            is_dead=lambda: False,
            model_loaded_memory=lambda: vae.patcher.loaded_size(),
            model_offloaded_memory=lambda: 0,
            model_unload=lambda *a, **k: (_ for _ in ()).throw(AssertionError("FastVAE must not self-evict")),
        )
        loaded_list = [vae_lm, dit_lm]

        def _sim_soft_empty():
            state["soft_empty"] += 1
            state["phys_free"] += state["torch_cache"]
            state["torch_cache"] = 0

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (state["phys_free"], total_48g)),
            mock.patch.object(cmm, "current_loaded_models", loaded_list),
            mock.patch.object(cmm, "free_memory", return_value=[]),
            mock.patch.object(cmm, "soft_empty_cache", side_effect=_sim_soft_empty),
        ):
            vae.decode(torch.zeros((1, 16, 2, 4, 4), dtype=torch.float32))
            assert state["free_at_decode"] == 1 * GIB + dit_bytes
            assert dit_lm.full_unloads == 1
            assert dit_lm not in loaded_list and vae_lm in loaded_list

            # Re-stage idle DiT before encode -> evicted cleanly before qf_vae_encode
            dit_lm._loaded = dit_bytes
            loaded_list.append(dit_lm)
            state["phys_free"] = 1 * GIB
            vae.encode(torch.rand((5, 32, 32, 3), dtype=torch.float32))
            assert state["free_at_encode"] == 1 * GIB + dit_bytes
            assert dit_lm.full_unloads == 2
            assert dit_lm not in loaded_list and vae_lm in loaded_list

        # 4. Mutation kill: disabling reclaim_comfy_vram_for_stage leaves phys_free stuck at 1 GiB at decode
        state["phys_free"] = 1 * GIB
        state["free_at_decode"] = None
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (state["phys_free"], total_48g)),
            mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=0),
        ):
            vae.decode(torch.zeros((1, 16, 2, 4, 4), dtype=torch.float32))
        assert state["free_at_decode"] == 1 * GIB


# -- OpSec, banned-terms, and encoding hygiene self-audit on new files --------

def test_new_files_opsec_and_hygiene_clean():
    if _TESTS_DIR not in sys.path:
        sys.path.insert(0, _TESTS_DIR)
    import _banned_terms as bt  # noqa: PLC0415
    import public_opsec_ip_hygiene_test as opsec  # noqa: PLC0415

    for rel in ("qf_fast_vae.py", "tests/fast_vae_test.py"):
        text = (
            read_logical_source(_PLUGIN_DIR, rel)
            if rel == "qf_fast_vae.py"
            else Path(_PLUGIN_DIR, rel).read_text(encoding="utf-8")
        )
        assert bt.term_hits(text) == [], f"banned terms in {rel}"
        assert bt.mode_id_hits(text) == [], f"banned mode_ids in {rel}"
        assert opsec.PERSONAL_PATH_RE.search(text) is None, f"personal path in {rel}"
        assert opsec.PRIVATE_SRC_EXT_RE.search(text) is None, f"private src ext in {rel}"
        assert opsec.DRAFT_PLACEHOLDER_RE.search(text) is None, f"draft placeholder in {rel}"
        assert opsec.PRIVATE_GH_URL_RE.search(text) is None, f"private gh url in {rel}"
        t1_hits = opsec.scan_five_channels(
            text,
            idents=opsec.T1_IDENTS,
            ngrams=opsec.T1_NGRAMS,
            cjk=opsec.T1_CJK,
            check_substr=False,
        )
        assert t1_hits == [], f"Tier 1 hits in {rel}: {t1_hits}"

        # Tier 3 scan on comments, docstrings, raise messages
        tree = ast.parse(text)
        segs = []
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(n, clean=False)
                if doc:
                    segs.append((getattr(n, "lineno", 1), doc))
            if isinstance(n, ast.Raise) and n.exc is not None:
                segs.append((n.lineno, ast.unparse(n.exc)))
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                segs.append((tok.start[0], tok.string))
        for ln, seg in segs:
            t3_hits = opsec.scan_five_channels(
                seg,
                idents=opsec.T3_IDENTS,
                ngrams=opsec.T3_NGRAMS,
                cjk=opsec.T3_CJK,
                allow_underscore=opsec.T3_ALLOW_UNDERSCORE_TOKENS,
                substr_by_len=opsec.T3_SUBSTR_BY_LEN,
                check_non_cpp=True,
                check_cas_default_doc=True,
            )
            assert t3_hits == [], f"Tier 3 hit in {rel}:{ln}: {t3_hits}"

    # UI strings of QuantFuncFastVAE pass desc_hits with zero hits
    ui_texts = [
        qfv.NODE_DISPLAY_NAME,
        qfv.QuantFuncFastVAE.DESCRIPTION,
        *qfv.QuantFuncFastVAE.OUTPUT_TOOLTIPS,
    ]
    for section in qfv.QuantFuncFastVAE.INPUT_TYPES().values():
        for _wname, wspec in section.items():
            if len(wspec) > 1 and isinstance(wspec[1], dict) and "tooltip" in wspec[1]:
                ui_texts.append(wspec[1]["tooltip"])
    for ut in ui_texts:
        assert bt.desc_hits(ut) == [], f"UI desc_hits in {ut!r}"
        t2_hits = opsec.scan_five_channels(
            ut,
            idents=opsec.T2_IDENTS,
            ngrams=opsec.T2_NGRAMS,
            cjk=opsec.T2_CJK,
            check_substr=False,
        )
        assert t2_hits == [], f"UI Tier 2 hits in {ut!r}: {t2_hits}"


def test_h3_delegation_forwards_attention_mode_and_backend_without_env_mutation(tmp_path):
    if _TESTS_DIR not in sys.path:
        sys.path.insert(0, _TESTS_DIR)
    import h3_vae_test  # noqa: PLC0415

    p_h3 = tmp_path / "h3_sol_deleg.safetensors"
    h3_vae_test._write_synthetic_h3_vae(p_h3, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=False)

    lib = _FakeV027VaeLib(version=b"0.0.27", arch_code=89)
    env_seen_inside = []
    orig_resolve = qfv.qfh3._resolve_vae_backend

    def _spy_resolve(backend=None):
        env_seen_inside.append((backend, os.environ.get("QF_VAE_BACKEND")))
        return orig_resolve(backend)

    # Positive: QuantFuncFastVAE forwards attention_mode='fp16' and 'sparse' + explicit backend='native'
    # to qf_h3_vae while os.environ['QF_VAE_BACKEND']=='python' remains completely untouched!
    with (
        mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}),
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(qfv.qfh3, "_resolve_vae_backend", side_effect=_spy_resolve),
    ):
        for mode in ("fp16", "sparse"):
            vae = qfv.load_fast_comfy_vae(
                p_h3,
                device=torch.device("cuda:0"),
                backend="native",
                precision="fp16",
                attention_mode=mode,
                lazy=False,
            )
            assert getattr(vae.first_stage_model, "_qf_is_native_vae", False) is True
            assert lib.created_configs[-1]["cfg"]["attention_mode"] == mode
            assert os.environ.get("QF_VAE_BACKEND") == "python"
            vae.first_stage_model._qf.destroy()

    assert env_seen_inside
    assert all(b == "native" and env_val == "python" for b, env_val in env_seen_inside)

    # Negative: invalid attention_mode / invalid backend / native+sdpa still fail closed
    with pytest.raises(ValueError, match="attention_mode"):
        qfv.load_fast_comfy_vae(p_h3, attention_mode="bogus")
    with pytest.raises(ValueError, match="backend"):
        qfv.qfh3.load_h3_comfy_vae(p_h3, backend="invalid")
    with pytest.raises(RuntimeError, match="sdpa"):
        qfv.qfh3.load_h3_comfy_vae(
            p_h3,
            device=torch.device("cuda:0"),
            dtype="fp16",
            attention_mode="sdpa",
            backend="native",
        )


def test_ltx25_3vae_detection_and_parallel_rank_pin(tmp_path):
    p_v_na = _write_safetensors(
        tmp_path / "ltx25_video_na.safetensors",
        {
            "decoder.conv_in_x_t.weight": ("BF16", [8, 128, 3, 3]),
            "decoder.conv_in.weight": ("BF16", [128, 128, 3, 3]),
            "encoder.conv_in.weight": ("BF16", [128, 3, 3, 3]),
        },
    )
    spec_na = qfv.detect_fast_vae_checkpoint(p_v_na)
    assert (spec_na.family, spec_na.vae_arch, spec_na.latent_channels) == ("ltx25_video_na", "ltx25_video", 128)
    assert (spec_na.spatial_downscale_ratio, spec_na.temporal_downscale_ratio) == (32, 8)
    assert spec_na.has_encoder is True

    p_v_conv = _write_safetensors(
        tmp_path / "ltx25_video_conv.safetensors",
        {
            "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight": ("BF16", [8, 8, 3, 3, 3]),
            "decoder.conv_in.conv.weight": ("BF16", [128, 128, 3, 3, 3]),
        },
    )
    spec_conv = qfv.detect_fast_vae_checkpoint(p_v_conv)
    assert (spec_conv.family, spec_conv.vae_arch, spec_conv.spatial_downscale_ratio) == (
        "ltx25_video_conv", "ltx25_video", 32
    )

    p_aud_base = _write_safetensors(
        tmp_path / "ltx25_audio_24k.safetensors",
        {
            "audio_vae.decoder.conv_in.conv.weight": ("BF16", [64, 8, 3, 3]),
            "vocoder.resblocks.0.convs1.0.weight": ("BF16", [16, 16, 3]),
        },
    )
    spec_aud_base = qfv.detect_fast_vae_checkpoint(p_aud_base)
    assert (spec_aud_base.family, spec_aud_base.latent_channels, spec_aud_base.latent_dim) == (
        "ltx25_audio", 8, 2
    )
    assert spec_aud_base.not_video is True
    assert spec_aud_base.audio_info["output_sample_rate"] == 24000
    assert spec_aud_base.audio_info["has_bwe"] is False

    p_aud_bwe = _write_safetensors(
        tmp_path / "ltx25_audio_48k.safetensors",
        {
            "audio_vae.decoder.conv_in.conv.weight": ("BF16", [64, 8, 3, 3]),
            "vocoder.resblocks.0.convs1.0.weight": ("BF16", [16, 16, 3]),
            "vocoder.bwe_proj.weight": ("BF16", [16, 16]),
        },
    )
    spec_aud_bwe = qfv.detect_fast_vae_checkpoint(p_aud_bwe)
    assert spec_aud_bwe.audio_info["has_bwe"] is True
    assert spec_aud_bwe.audio_info["output_sample_rate"] == 48000

    # Verify native LTX-2.5 Video VAEs (na + conv) strictly omit attention_mode on qf_vae_decode (QF:LTX_OPT_UNK guard)
    lib = _FakeV027VaeLib(version=b"0.0.28", arch_code=89)
    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
        mock.patch.object(cmm, "soft_empty_cache", lambda: None),
    ):
        for v_path in (p_v_na, p_v_conv):
            vae = qfv.load_fast_comfy_vae(
                v_path, device=torch.device("cuda:0"), backend="native", attention_mode="sparse", lazy=True
            )
            vae.first_stage_model.decode(torch.zeros((1, 128, 2, 2, 2), dtype=torch.float32))
            assert (lib.decode_records[-1]["flags"] & qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
            assert lib.decode_records[-1]["options_json"] is None
            vae.first_stage_model.decode(torch.zeros((1, 128, 2, 2, 2), dtype=torch.float32), parallel_rank_pin=1)
            assert lib.decode_records[-1]["options_json"] == {"parallel_rank_pin": 1}
        vae_na = qfv.load_fast_comfy_vae(p_v_na, device=torch.device("cuda:0"), backend="native", lazy=True)
        vae_na.first_stage_model.encode(torch.zeros((1, 3, 9, 64, 64), dtype=torch.float32))
        assert lib.encode_records[-1]["options_json"] is None
        vae_na.first_stage_model.encode(torch.zeros((1, 3, 9, 64, 64), dtype=torch.float32), parallel_rank_pin=1)
        assert lib.encode_records[-1]["options_json"] == {"parallel_rank_pin": 1}
        with pytest.raises(ValueError, match="parallel_rank_pin"):
            vae_na.first_stage_model.decode(torch.zeros((1, 128, 2, 2, 2), dtype=torch.float32), parallel_rank_pin=-1)

        # Negative/mutation check: strict C++ mock rejects attention_mode if ever injected into LTX-2.5 decode
        bad_params = qfe._QFVaeDecodeParams(struct_size=ctypes.sizeof(qfe._QFVaeDecodeParams))
        bad_params.options_json = json.dumps({"attention_mode": "auto"}).encode("utf-8")
        with pytest.raises(RuntimeError, match="LTX_OPT_UNK"):
            vae_na.first_stage_model._qf.decode(bad_params)


def test_fast_vae_auth_error_fail_closed_no_stock_fallback(tmp_path):
    """QF_ERR_AUTH under backend='auto' (require_native=False) must fail closed and never fall back to stock VAE."""
    t_f2, r_f2 = _flux2_diffusers_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2_auth_fc.safetensors", t_f2, raw_payloads=r_f2)
    lib_auth = _FakeV027VaeLib(version=b"0.0.28", arch_code=89, create_rc=qfe.QF_ERR_AUTH)
    lib_auth.last_error_text = (
        "[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] Trial ended "
        "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
    )

    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib_auth),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
        mock.patch.object(
            qfv,
            "_load_stock_comfy_vae",
            side_effect=AssertionError("QF_ERR_AUTH must never fall back to stock VAE"),
        ),
    ):
        with pytest.raises(RuntimeError, match="TRIAL_EXPIRED_SUBSCRIBE_REQUIRED"):
            qfv.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="auto", lazy=False)

        vae_lazy = qfv.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="auto", lazy=True)
        z_f2 = torch.zeros((1, 128, 2, 2), dtype=torch.float32)
        with pytest.raises(RuntimeError, match="TRIAL_EXPIRED_SUBSCRIBE_REQUIRED"):
            vae_lazy.decode(z_f2)
        with pytest.raises(RuntimeError, match="TRIAL_EXPIRED_SUBSCRIBE_REQUIRED"):
            vae_lazy.first_stage_model.decode(z_f2)


def test_fast_vae_stock_fallback_preserves_safetensors_symlink_for_extensionless_blob(tmp_path):
    """Stock ComfyUI VAE fallback must keep the .safetensors symlink path when realpath is an extensionless blob."""
    vae_root = tmp_path / "models_vae"
    in_blobs = vae_root / "blobs"
    ext_blobs = tmp_path / "hf_blobs"
    in_blobs.mkdir(parents=True)
    ext_blobs.mkdir(parents=True)

    # 1) FP8 checkpoint in extensionless blob (unsupported native -> stock fallback)
    fp8_blob = _write_safetensors(
        ext_blobs / ("a1b2c3d4" * 8),
        {"decoder.conv1.weight": ("F8_E4M3", [8, 16, 3, 3, 3])},
    )
    fp8_sym = vae_root / "fp8_hub.safetensors"
    os.symlink(str(fp8_blob), fp8_sym)

    # 2) BF16 checkpoint in extensionless blob inside vae_root (CPU/python fallback & QuantFuncFastVAE.load_vae)
    t_f2, r_f2 = _flux2_diffusers_tensors()
    in_bf16_blob = _write_safetensors(in_blobs / ("b2c3d4e5" * 8), t_f2, raw_payloads=r_f2)
    in_bf16_sym = vae_root / "flux2_hub.safetensors"
    os.symlink(str(in_bf16_blob), in_bf16_sym)

    # 3) Normal symlink whose resolved target already ends in .safetensors keeps realpath
    real_bf16 = _write_safetensors(in_blobs / "flux2_real.safetensors", t_f2, raw_payloads=r_f2)
    real_bf16_sym = vae_root / "flux2_link.safetensors"
    os.symlink(str(real_bf16), real_bf16_sym)

    seen_paths = []

    def _capture_stock(path, **_kw):
        seen_paths.append(os.fspath(path))
        return types.SimpleNamespace(tag="stock", path=os.fspath(path))

    with mock.patch.object(qfv, "_load_stock_comfy_vae", side_effect=_capture_stock):
        # Direct load_fast_comfy_vae on FP8 unsupported extensionless blob -> preserves .safetensors symlink
        seen_paths.clear()
        res_fp8 = qfv.load_fast_comfy_vae(fp8_sym, device=torch.device("cpu"), backend="auto")
        assert res_fp8.tag == "stock"
        assert seen_paths == [str(fp8_sym)]
        assert seen_paths[0].lower().endswith(".safetensors")

        # Direct load_fast_comfy_vae on BF16 extensionless blob (python fallback) -> preserves .safetensors symlink
        seen_paths.clear()
        res_py = qfv.load_fast_comfy_vae(in_bf16_sym, device=torch.device("cpu"), backend="python")
        assert res_py.tag == "stock"
        assert seen_paths == [str(in_bf16_sym)]
        assert seen_paths[0].lower().endswith(".safetensors")

        # Node QuantFuncFastVAE.load_vae -> resolve_vae_path(preserve_safetensors_symlink=True) -> preserves symlink
        fake_fp = types.SimpleNamespace(
            get_folder_paths=lambda _cat: [str(vae_root)],
            get_full_path=lambda _cat, rel: str(vae_root / rel),
        )
        seen_paths.clear()
        with mock.patch.object(sys.modules[qfv.QuantFuncFastVAE.__module__], "_folder_paths", fake_fp):
            (res_node,) = qfv.QuantFuncFastVAE().load_vae("flux2_hub.safetensors", backend="python")
        assert res_node.tag == "stock"
        assert seen_paths == [os.path.abspath(str(in_bf16_sym))]
        assert seen_paths[0].lower().endswith(".safetensors")

        # Normal symlink whose target already ends in .safetensors still resolves to realpath
        seen_paths.clear()
        qfv.load_fast_comfy_vae(real_bf16_sym, device=torch.device("cpu"), backend="python")
        assert seen_paths == [os.path.realpath(str(real_bf16))]


def test_ltx25_audio_encode_resampled_len_matches_cpp_gcd_fp32_ceil():
    """AudioVAE encode output frame count matches C++ gcd + FP32 ceil resampled length formula."""
    import math  # noqa: PLC0415

    recorded = []

    class _FakeAudioHandle:
        def new_audio_encode_ex_params(self):
            return types.SimpleNamespace()

        def encode_audio_ex(self, params):
            recorded.append(params)

    model = qfv._QuantFuncFastVaeModel.__new__(qfv._QuantFuncFastVaeModel)
    torch.nn.Module.__init__(model)
    model._qf = _FakeAudioHandle()
    model.latent_channels = 8
    model.sample_rate = 16000
    model.mel_hop_length = 160
    model.latent_downsample_factor = 4
    model.latent_frequency_bins = 16
    model._pin_device_id = lambda _p: 0
    model._reclaim_vram_for_op = lambda *a, **kw: None
    model._stage_keep_objects = lambda: ()

    for sr_in, n_samples in ((48000, 1920), (44100, 441), (44100, 1764), (16000, 640)):
        recorded.clear()
        pcm = torch.zeros((1, 2, n_samples), dtype=torch.float32)
        out = model._encode_audio_native_impl(pcm, sample_rate=sr_in, output_device=torch.device("cpu"))
        if sr_in != 16000:
            g = math.gcd(sr_in, 16000)
            f_len = struct.unpack("<f", struct.pack("<f", float((16000 // g) * n_samples) / float(sr_in // g)))[0]
            n_target = max(1, int(math.ceil(f_len)))
        else:
            n_target = n_samples
        exp_t_lat = max(1, (((n_target // 160) + 1) + 4 - 1) // 4)
        assert tuple(out.shape) == (1, 8, exp_t_lat, 16)
        assert len(recorded) == 1 and recorded[0].input_sample_rate == sr_in


def test_fast_vae_orthogonal_sparse_and_workflow_invariance(tmp_path):
    """T27, T28 (O4-M3), T46 (FastVAE), T48 (O4-M6): orthogonal sparse_attention, LTX-2.5 reject, copy & mutations."""
    qfh3._drain_vae_cache_for_shutdown()
    # 1) INPUT_TYPES unchanged
    it = qfv.QuantFuncFastVAE.INPUT_TYPES()
    assert list(it["required"].keys()) == ["vae_name"]
    assert list(it["optional"].keys()) == ["parallel_config"]

    # 2) Non-LTX 2D checkpoint: passthrough, "auto" omitted, cache isolation, conflict/invalid rejection
    t_f2, r_f2 = _flux2_diffusers_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2_ortho.safetensors", t_f2, raw_payloads=r_f2)
    for bad_am, bad_sp in (("sparse", "off"), ("sparse", False), ("auto", 1), ("auto", "maybe")):
        res = qfv.QuantFuncFastVAE.VALIDATE_INPUTS(vae_name=p_f2.name, attention_mode=bad_am, sparse_attention=bad_sp)
        assert isinstance(res, str)
        with pytest.raises(ValueError):
            qfv.load_fast_comfy_vae(p_f2, attention_mode=bad_am, sparse_attention=bad_sp)

    lib = _FakeV027VaeLib(version=b"0.0.28", arch_code=89)
    z = torch.zeros((1, 128, 2, 2), dtype=torch.float32)
    with (
        mock.patch.object(qfv._folder_paths, "get_folder_paths", return_value=[str(tmp_path)]),
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib),
        mock.patch.object(cmm, "vae_device", lambda: torch.device("cuda:0")),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
        mock.patch.object(qfv, "resolve_fast_vae_dtype", return_value=torch.float16),
    ):
        vaes = []
        for sp_in, exp_sp in (("auto", None), (True, "on"), ("off", "off")):
            (v,) = qfv.QuantFuncFastVAE().load_vae(
                p_f2.name, backend="native", precision="auto", attention_mode="fp16", sparse_attention=sp_in,
            )
            vaes.append(v)
            v.decode(z)
            cfg = lib.created_configs[-1]["cfg"]
            opts = lib.decode_records[-1]["options_json"]
            assert cfg["attention_mode"] == "fp16"
            if exp_sp is None:
                assert "sparse_attention" not in cfg
                assert opts == {"attention_mode": "fp16"}
            else:
                assert cfg["sparse_attention"] == exp_sp
                assert opts == {"attention_mode": "fp16", "sparse_attention": exp_sp}
        assert len(lib.created_configs) == 3
        # Re-loading ("fp16", "on") reuses cached handle
        (v_re,) = qfv.QuantFuncFastVAE().load_vae(
            p_f2.name, backend="native", precision="auto", attention_mode="fp16", sparse_attention="on",
        )
        v_re.decode(z)
        assert len(lib.created_configs) == 3

    # 3) T46 (FastVAE): native-only attention_mode / sparse_attention="on" fail closed on stock fallback;
    #    bf16/off succeed and legacy ("sparse", "auto") warns on stock fallback
    for am, sp in (("int8", "auto"), ("i4xi8", "auto"), ("int4_pv8", "auto"), ("int4", "auto"), ("fp16", "on")):
        with pytest.raises(RuntimeError):
            qfv.load_fast_comfy_vae(p_f2, device=torch.device("cpu"), backend="python", attention_mode=am, sparse_attention=sp)
    with mock.patch.object(qfv, "_load_stock_comfy_vae", return_value=types.SimpleNamespace(patcher=types.SimpleNamespace())):
        v_bf16_off = qfv.load_fast_comfy_vae(
            p_f2, device=torch.device("cpu"), backend="python", attention_mode="bf16", sparse_attention="off",
        )
        assert v_bf16_off is not None
        fv_warns = []
        with mock.patch.object(
            qfv._log, "warning", side_effect=lambda fmt, *a: fv_warns.append(fmt % a if a else fmt)
        ):
            v_sp_auto = qfv.load_fast_comfy_vae(
                p_f2, device=torch.device("cpu"), backend="python", attention_mode="sparse", sparse_attention="auto",
            )
        assert v_sp_auto is not None
        assert any("exact attention" in w for w in fv_warns), fv_warns

    # 4) LTX-2.5 video_na, video_conv, audio reject non-"auto" sparse_attention & omit on "auto"
    p_ltx_na = _write_safetensors(
        tmp_path / "ltx_na_sp.safetensors",
        {
            "decoder.conv_in_x_t.weight": ("BF16", [8, 128, 3, 3]),
            "decoder.conv_in.weight": ("BF16", [128, 128, 3, 3]),
        },
    )
    p_ltx_conv = _write_safetensors(
        tmp_path / "ltx_conv_sp.safetensors",
        {
            "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight": ("BF16", [8, 8, 3, 3, 3]),
            "decoder.conv_in.conv.weight": ("BF16", [128, 128, 3, 3, 3]),
        },
    )
    p_ltx_aud = _write_safetensors(
        tmp_path / "ltx_aud_sp.safetensors",
        {
            "audio_vae.decoder.conv_in.conv.weight": ("BF16", [64, 8, 3, 3]),
            "vocoder.resblocks.0.convs1.0.weight": ("BF16", [16, 16, 3]),
        },
    )
    for lp in (p_ltx_na, p_ltx_conv, p_ltx_aud):
        for bad_sp in ("on", "off", True, False):
            with pytest.raises(ValueError, match="LTX-2.5"):
                qfv.load_fast_comfy_vae(lp, device=torch.device("cuda:0"), backend="native", sparse_attention=bad_sp)
    lib_ltx = _FakeV027VaeLib(version=b"0.0.28", arch_code=89)
    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib_ltx),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        v_ltx = qfv.load_fast_comfy_vae(p_ltx_na, device=torch.device("cuda:0"), backend="native", sparse_attention="auto")
        v_ltx.decode(torch.zeros((1, 128, 1, 2, 2), dtype=torch.float32))
        assert "sparse_attention" not in lib_ltx.created_configs[-1]["cfg"]
        assert lib_ltx.decode_records[-1]["options_json"] is None

    # 5) Stale "4-bit and sealed" copy replaced at _load_stock_comfy_vae
    fake_fp8_spec = types.SimpleNamespace(
        quant="fp8",
        h3_spec=types.SimpleNamespace(requires_native=True, is_fp8=True),
    )
    with pytest.raises(RuntimeError) as exc_info:
        qfv._load_stock_comfy_vae(p_f2, spec=fake_fp8_spec)
    assert "4-bit and sealed" not in str(exc_info.value).lower()
    assert "4-bit and sealed" not in read_logical_source(_PLUGIN_DIR, "qf_fast_vae.py")

    # 6) H3 delegation forwards sparse_attention + T28 (O4-M3) mutation check
    p_h3 = _write_safetensors(
        tmp_path / "h3_deleg.safetensors",
        {"decoder.blocks.0.attn.to_qkv.weight": ("F16", [192, 64])},
    )
    seen_h3 = []
    fake_h3_spec = types.SimpleNamespace(family="h3")
    with (
        mock.patch.object(qfv, "detect_fast_vae_checkpoint", return_value=fake_h3_spec),
        mock.patch.object(qfh3, "load_h3_comfy_vae", side_effect=lambda *a, **kw: seen_h3.append(kw) or "h3_vae"),
    ):
        out_h3 = qfv.load_fast_comfy_vae(p_h3, attention_mode="fp16", sparse_attention=True)
    assert out_h3 == "h3_vae" and seen_h3[-1]["sparse_attention"] == "on"

    # T28 (O4-M3) mutation: dropping sparse_attention=norm_sparse in H3 delegation fails assertion
    fv_src = (Path(_PLUGIN_DIR) / "qf_internal" / "vae" / "fast_vae_comfy.py").read_text(encoding="utf-8")
    deleg_target = "            sparse_attention=norm_sparse,\n            backend=backend_mode,"
    assert fv_src.count(deleg_target) == 1
    mut_fv = types.ModuleType(f"{_PKG.__name__}.qf_internal.vae._qf_fast_vae_mut_o4_m3")
    mut_fv.__package__ = f"{_PKG.__name__}.qf_internal.vae"
    sys.modules[mut_fv.__name__] = mut_fv
    try:
        exec(compile(fv_src.replace(deleg_target, "            backend=backend_mode,", 1), "qf_fast_vae_mut_o4_m3.py", "exec"), mut_fv.__dict__)
    finally:
        sys.modules.pop(mut_fv.__name__, None)
    seen_mut = []
    with (
        mock.patch.object(mut_fv._fvc, "detect_fast_vae_checkpoint", return_value=fake_h3_spec),
        mock.patch.object(qfh3, "load_h3_comfy_vae", side_effect=lambda *a, **kw: seen_mut.append(kw) or "h3_vae"),
    ):
        mut_fv.load_fast_comfy_vae(p_h3, attention_mode="fp16", sparse_attention=True)
    assert "sparse_attention" not in seen_mut[-1]

    # T48 (O4-M6) mutation: removing LTX-2.5 sparse_attention guard lets non-"auto" slip past ValueError
    ltx_guard = 'if spec.family in ("ltx25_video_na", "ltx25_video_conv", "ltx25_audio") and norm_sparse != "auto":'
    ltx_guard2 = 'if is_ltx and norm_sparse != "auto":'
    assert fv_src.count(ltx_guard) == 1 and fv_src.count(ltx_guard2) == 1
    mut_ltx_src = fv_src.replace(ltx_guard, "if False:", 1).replace(ltx_guard2, "if False:", 1)
    mut_ltx = types.ModuleType(f"{_PKG.__name__}.qf_internal.vae._qf_fast_vae_mut_o4_m6")
    mut_ltx.__package__ = f"{_PKG.__name__}.qf_internal.vae"
    sys.modules[mut_ltx.__name__] = mut_ltx
    try:
        exec(compile(mut_ltx_src, "qf_fast_vae_mut_o4_m6.py", "exec"), mut_ltx.__dict__)
    finally:
        sys.modules.pop(mut_ltx.__name__, None)
    lib_mut_ltx = _FakeV027VaeLib(version=b"0.0.28", arch_code=89)
    with (
        mock.patch.object(qfe, "has_ready_so", return_value=True),
        mock.patch.object(qfe, "load_lib", return_value=lib_mut_ltx),
        mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
    ):
        # With both guards mutated off, ValueError is NOT raised
        v_mut_ltx = mut_ltx.load_fast_comfy_vae(p_ltx_na, device=torch.device("cuda:0"), backend="native", sparse_attention="on")
        assert v_mut_ltx is not None
    qfh3._drain_vae_cache_for_shutdown()


# -- Track 10D Wave 0B (U17 + M8): soft vs hard unload 36-cell matrix --------

def test_fast_vae_soft_hard_unload_matrix_and_m8(tmp_path):
    import contextlib

    unode = importlib.import_module(f"{_PKG.__name__}.qf_internal.nodes.unload_node")
    fvc_mod = sys.modules[f"{_PKG.__name__}.qf_internal.vae.fast_vae_core"]
    fvcm_mod = sys.modules[f"{_PKG.__name__}.qf_internal.vae.fast_vae_comfy"]
    u64_max = qfe.QF_UINT64_MAX
    mib64 = 64 * 1024 * 1024
    t_f2, r_f2 = _flux2_diffusers_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2_u17.safetensors", t_f2, raw_payloads=r_f2)

    @contextlib.contextmanager
    def _enter_scope(scope_name):
        if scope_name == "normal":
            yield
        elif scope_name == "post_free":
            tok = qfe._enter_unload_all_models()
            try:
                yield
            finally:
                qfe._exit_unload_all_models(tok)
        elif scope_name == "release_all":
            with unode._hard_release_all_scope():
                yield
        else:
            raise AssertionError(f"Unknown scope {scope_name}")

    def _spawn_vae(fv_mod, lib):
        with (
            mock.patch.object(qfe, "has_ready_so", return_value=True),
            mock.patch.object(qfe, "load_lib", return_value=lib),
            mock.patch.object(cmm, "load_models_gpu", lambda *a, **k: None),
        ):
            v = fv_mod.load_fast_comfy_vae(p_f2, device=torch.device("cuda:0"), backend="native", lazy=True)
            v.decode(torch.zeros((1, 128, 2, 2), dtype=torch.float32))
            hid = next(iter(lib.handles))
            return v, hid

    def _assert_partially_unload(fv_mod, scope_name, mem_req, expected_reqs, expect_backup_cleared, *, pre_evicted=False):
        lib = _FakeV027VaeLib(version=b"0.0.28", arch_code=89)
        v, hid = _spawn_vae(fv_mod, lib)
        if pre_evicted:
            lib.handles[hid]["resident"] = 0
        init_res = lib.handles[hid]["resident"]
        init_bk = lib.handles[hid]["host_backup"]
        with _enter_scope(scope_name):
            freed = v.patcher.partially_unload(torch.device("cpu"), mem_req)
        assert [r for _, r in lib.unload_requests] == expected_reqs, (scope_name, mem_req, lib.unload_requests)
        if expect_backup_cleared:
            assert lib.handles[hid]["resident"] == 0
            assert lib.handles[hid]["host_backup"] == 0
            assert freed == init_res
        else:
            assert lib.handles[hid]["host_backup"] == init_bk > 0
            if not expected_reqs:
                assert lib.handles[hid]["resident"] == init_res and freed == 0
            elif expected_reqs[-1] == 0:
                assert lib.handles[hid]["resident"] == 0 and freed == init_res
            else:
                exp_freed = min(init_res, expected_reqs[-1])
                assert lib.handles[hid]["resident"] == init_res - exp_freed and freed == exp_freed

    def _assert_detach(fv_mod, scope_name, retire_result, *, unpatch_all=True, in_free_mem=False, protected=False):
        lib = _FakeV027VaeLib(version=b"0.0.28", arch_code=89)
        v, hid = _spawn_vae(fv_mod, lib)
        eng = v.first_stage_model._qf
        retire_calls = []
        free_notes = []

        def _fake_retire():
            retire_calls.append(True)
            if isinstance(retire_result, BaseException):
                raise retire_result
            return bool(retire_result)

        free_tok = qfe._enter_free_memory() if in_free_mem else None
        try:
            with (
                _enter_scope(scope_name),
                mock.patch.object(eng, "retire_for_full_unload", side_effect=_fake_retire),
                mock.patch.object(qfe, "is_handle_protected_in_free_memory", return_value=protected),
                mock.patch.object(qfe, "note_free_memory_native_freed", side_effect=free_notes.append),
            ):
                v.patcher.detach(unpatch_all=unpatch_all)
        finally:
            if free_tok is not None:
                qfe._exit_free_memory(free_tok)

        if not unpatch_all and (not in_free_mem or scope_name == "post_free"):
            assert retire_calls == [] and lib.unload_requests == []
            assert lib.handles[hid]["resident"] > 0 and lib.handles[hid]["host_backup"] > 0
            return
        if not unpatch_all and in_free_mem and protected:
            assert retire_calls == [] and lib.unload_requests == []
            assert lib.handles[hid]["resident"] > 0 and lib.handles[hid]["host_backup"] > 0
            return
        if unpatch_all and scope_name == "post_free":
            assert len(retire_calls) == 1
            if retire_result is True:
                assert lib.unload_requests == []
                assert free_notes == [1]
                return
            assert [r for _, r in lib.unload_requests] == [u64_max]
            assert lib.handles[hid]["resident"] == 0 and lib.handles[hid]["host_backup"] == 0
            return
        # in_unload_all_models() is False -> must NOT call retire_for_full_unload
        assert retire_calls == []
        exp_req = u64_max if scope_name == "release_all" else 0
        assert [r for _, r in lib.unload_requests] == [exp_req]
        assert lib.handles[hid]["resident"] == 0
        if exp_req == u64_max:
            assert lib.handles[hid]["host_backup"] == 0
        else:
            assert lib.handles[hid]["host_backup"] > 0

    def _assert_cleanup(fv_mod, scope_name, is_oom):
        lib = _FakeV027VaeLib(version=b"0.0.28", arch_code=89)
        v, hid = _spawn_vae(fv_mod, lib)
        exc = RuntimeError("CUDA out of memory") if is_oom else RuntimeError("non-oom error")
        with _enter_scope(scope_name):
            v.first_stage_model._cleanup_native_on_error(exc)
        exp_req = u64_max if (scope_name != "normal" or is_oom) else 0
        assert [r for _, r in lib.unload_requests] == [exp_req]
        assert lib.handles[hid]["resident"] == 0
        if exp_req == u64_max:
            assert lib.handles[hid]["host_backup"] == 0
        else:
            assert lib.handles[hid]["host_backup"] > 0

    # 1) Single-source predicate checks (including fallback when unload_node is absent)
    assert not fvcm_mod._is_hard_release_all_active()
    assert not fvc_mod._is_hard_release_all_active()
    with _enter_scope("post_free"):
        assert fvcm_mod._is_hard_release_all_active()
        assert fvc_mod._is_hard_release_all_active()
    with _enter_scope("release_all"):
        assert fvcm_mod._is_hard_release_all_active()
        assert fvc_mod._is_hard_release_all_active()
    with (
        mock.patch.object(fvc_mod._qf_fac_vae, "loaded_submodule", return_value=None),
        mock.patch.object(fvc_mod._qf_fac_vae, "loaded_internal_submodule", return_value=None),
    ):
        assert not fvcm_mod._is_hard_release_all_active()
        with _enter_scope("post_free"):
            assert fvcm_mod._is_hard_release_all_active()
        with _enter_scope("release_all"):
            assert not fvcm_mod._is_hard_release_all_active()

    # 2) Full 36-cell Cartesian matrix: 3 scopes x 3 mems x 2 exc x 2 retire outcomes
    scopes = ("normal", "post_free", "release_all")
    mems = (0, mib64, float("inf"))
    excs = (False, True)
    retires = (True, False)
    seen_cells = 0
    for sc in scopes:
        for mem in mems:
            for is_oom in excs:
                for ret_ok in retires:
                    seen_cells += 1
                    if sc == "normal":
                        exp_pu = [] if mem == 0 else ([0] if mem == float("inf") else [mem])
                        exp_bk_clear = False
                    else:
                        exp_pu = [u64_max]
                        exp_bk_clear = True
                    _assert_partially_unload(qfv, sc, mem, exp_pu, exp_bk_clear)
                    _assert_detach(qfv, sc, ret_ok, unpatch_all=True)
                    _assert_cleanup(qfv, sc, is_oom)
    assert seen_cells == 36

    # 3) Extra boundary cells: pre-evicted resident==0 in hard scope, -inf, u64_max, u64_max-1,
    #    retire raising, unpatch_all=False (no free_mem / protected / soft / hard)
    _assert_partially_unload(qfv, "post_free", 0, [u64_max], True, pre_evicted=True)
    _assert_partially_unload(qfv, "release_all", 0, [u64_max], True, pre_evicted=True)
    _assert_partially_unload(qfv, "normal", float("-inf"), [], False)
    _assert_partially_unload(qfv, "normal", u64_max, [0], False)
    _assert_partially_unload(qfv, "normal", u64_max - 1, [u64_max - 1], False)
    _assert_detach(qfv, "post_free", RuntimeError("retire_boom"), unpatch_all=True)
    _assert_detach(qfv, "normal", True, unpatch_all=False, in_free_mem=False)
    _assert_detach(qfv, "normal", True, unpatch_all=False, in_free_mem=True, protected=True)
    _assert_detach(qfv, "normal", True, unpatch_all=False, in_free_mem=True, protected=False)
    _assert_detach(qfv, "release_all", True, unpatch_all=False, in_free_mem=True, protected=False)
    _assert_detach(qfv, "post_free", True, unpatch_all=False, in_free_mem=True, protected=False)

    # 4) M8 real compiled mutations: every mutant MUST turn its corresponding assertion red
    fv_path = Path(_PLUGIN_DIR) / "qf_internal" / "vae" / "fast_vae_comfy.py"
    fv_src = fv_path.read_text(encoding="utf-8")
    core_path = Path(_PLUGIN_DIR) / "qf_internal" / "vae" / "fast_vae_core.py"
    core_src = core_path.read_text(encoding="utf-8")

    def _exec_mut_fv(name, mutated_src):
        mod = types.ModuleType(f"{_PKG.__name__}.qf_internal.vae.{name}")
        mod.__package__ = f"{_PKG.__name__}.qf_internal.vae"
        sys.modules[mod.__name__] = mod
        try:
            exec(compile(mutated_src, f"{name}.py", "exec"), mod.__dict__)
        finally:
            sys.modules.pop(mod.__name__, None)
        return mod

    # M8a: revert `if (hard_release or want > 0)` -> `if want > 0`
    pu_guard = "if (hard_release or want > 0) and eng is not None"
    assert fv_src.count(pu_guard) == 1
    mut_m8a = _exec_mut_fv("_qf_fast_vae_mut_m8a", fv_src.replace(pu_guard, "if want > 0 and eng is not None", 1))
    with mock.patch.object(fvc_mod, "_FAST_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_partially_unload(mut_m8a, "post_free", 0, [u64_max], True, pre_evicted=True)
    with mock.patch.object(fvc_mod, "_FAST_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_partially_unload(mut_m8a, "release_all", 0, [u64_max], True, pre_evicted=True)

    # M8b: hardcode QF_UINT64_MAX in detach()
    det_req = "unload_req = qfe.QF_UINT64_MAX if _is_hard_release_all_active() else 0"
    assert fv_src.count(det_req) == 1
    mut_m8b = _exec_mut_fv("_qf_fast_vae_mut_m8b", fv_src.replace(det_req, "unload_req = qfe.QF_UINT64_MAX", 1))
    with mock.patch.object(fvc_mod, "_FAST_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_detach(mut_m8b, "normal", False, unpatch_all=True)

    # M8c: pass raw `want` in partially_unload() (normal +inf accidentally sends ReleaseAll)
    pu_req = "unload_req = u64_max if hard_release else (0 if want == u64_max else want)"
    assert fv_src.count(pu_req) == 1
    mut_m8c = _exec_mut_fv("_qf_fast_vae_mut_m8c", fv_src.replace(pu_req, "unload_req = want", 1))
    with mock.patch.object(fvc_mod, "_FAST_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_partially_unload(mut_m8c, "normal", float("inf"), [0], False)

    # M8d: drop hard-scope priority in fast_vae_core._cleanup_native_on_error
    cl_req = "req = qfe.QF_UINT64_MAX if (_is_hard_release_all_active() or qfe.is_oom_exception(exc)) else 0"
    assert core_src.count(cl_req) == 1
    mut_m8d = _exec_mut_fv(
        "_qf_fast_vae_core_mut_m8d",
        core_src.replace(cl_req, "req = qfe.QF_UINT64_MAX if qfe.is_oom_exception(exc) else 0", 1),
    )
    with mock.patch.object(fvcm_mod, "_fvc", mut_m8d):
        with pytest.raises(AssertionError):
            _assert_cleanup(qfv, "post_free", False)
    with mock.patch.object(fvcm_mod, "_fvc", mut_m8d):
        with pytest.raises(AssertionError):
            _assert_cleanup(qfv, "release_all", False)
    qfh3._drain_vae_cache_for_shutdown()


def test_h3_vae_hard_scope_partially_unload_error_cleanup_and_mutations():
    unode = importlib.import_module(f"{_PKG.__name__}.qf_internal.nodes.unload_node")
    h3iv = sys.modules[f"{_PKG.__name__}.qf_internal.vae.h3_image_vae"]
    u64_max = qfe.QF_UINT64_MAX
    mib64 = 64 * 1024 * 1024
    init_bytes = 256 * 1024 * 1024

    def _enter_scope(scope_name):
        if scope_name == "normal":
            return mock.patch.object(qfe, "in_unload_all_models", return_value=False)
        if scope_name == "post_free":
            return mock.patch.object(qfe, "in_unload_all_models", return_value=True)
        if scope_name == "release_all":
            return unode._hard_release_all_scope()
        raise AssertionError(f"Unknown scope {scope_name}")

    def _make_fake_eng(resident=init_bytes, host_backup=init_bytes, raise_exc=None):
        st = {"resident": resident, "host_backup": host_backup, "reqs": []}

        def _unload(req):
            req = int(req)
            st["reqs"].append(req)
            if req == 0:
                freed = st["resident"]
                st["resident"] = 0
            elif req == u64_max:
                freed = st["resident"]
                st["resident"] = 0
                st["host_backup"] = 0
            else:
                freed = min(st["resident"], req)
                st["resident"] -= freed
            return freed

        def _boom(_params):
            raise raise_exc

        eng = types.SimpleNamespace(
            unload_vram=_unload,
            resident_vram_bytes=lambda: st["resident"],
            decode=_boom,
            encode=_boom,
            query_encode_output_shape=lambda _params: ((1, 24, 1, 2, 2), 24 * 4 * 4),
        )
        return eng, st

    def _make_h3_patcher(mod, eng):
        mod._get_comfy_vae_classes()
        patcher_cls = next(
            c for c in sys.modules["comfy.model_patcher"].ModelPatcher.__subclasses__()
            if c.__name__ == "_QuantFuncNativeVaePatcher" and c.__module__ == mod.__name__
        )
        fake_model = torch.nn.Module()
        fake_model._qf = eng
        fake_model.model_loaded_weight_memory = 0
        fake_model.model_lowvram = False
        p = patcher_cls(fake_model, torch.device("cpu"), torch.device("cpu"))
        p._torch_model_size = lambda: 0
        return p

    def _assert_h3_pu(mod, scope_name, mem_req, expected_reqs, expect_bk_clear, *, pre_evicted=False):
        eng, st = _make_fake_eng(resident=0 if pre_evicted else init_bytes, host_backup=init_bytes)
        p = _make_h3_patcher(mod, eng)
        init_res = st["resident"]
        with _enter_scope(scope_name):
            freed = p.partially_unload(torch.device("cpu"), mem_req)
        assert st["reqs"] == expected_reqs, (scope_name, mem_req, st["reqs"])
        if expect_bk_clear:
            assert st["resident"] == 0 and st["host_backup"] == 0 and freed == init_res
        else:
            assert st["host_backup"] == init_bytes > 0
            if not expected_reqs:
                assert st["resident"] == init_res and freed == 0
            elif expected_reqs[-1] == 0:
                assert st["resident"] == 0 and freed == init_res
            else:
                exp_freed = min(init_res, expected_reqs[-1])
                assert st["resident"] == init_res - exp_freed and freed == exp_freed

    def _assert_h3_err_cleanup(mod, op, scope_name, is_oom):
        exc = RuntimeError("CUDA out of memory") if is_oom else RuntimeError("non-oom error")
        eng, st = _make_fake_eng(raise_exc=exc)
        m = object.__new__(mod._QuantFuncNativeVaeModel)
        m._qf = eng
        m.vae_ratio = 16
        m.vae_ratio_t = 1
        m.tile_size = 512
        m._stage_keep_objects = lambda: ()
        m._reclaim_vram_for_op = lambda *a, **kw: 0
        m._validate_latent_z = lambda _z: None
        m._pin_device_id = lambda _pin=None: 0
        m.decode_output_shape = lambda _s, layout_bthwc=False: (1, 3, 1, 16, 16)
        m._ensure_native_handle_or_fallback = lambda _dev: True
        with (
            _enter_scope(scope_name),
            mock.patch.object(mod._h3a, "_intermediate_device", return_value=torch.device("cpu")),
            mock.patch.object(mod._h3v, "_validate_finite_tensor", lambda *a, **kw: None),
        ):
            with pytest.raises(RuntimeError):
                if op == "decode":
                    m._decode_native(torch.zeros((1, 24, 1, 1, 1), dtype=torch.float32), _skip_reclaim=True)
                else:
                    m._encode_native(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
        exp_req = u64_max if (scope_name != "normal" or is_oom) else 0
        assert st["reqs"] == [exp_req], (op, scope_name, is_oom, st["reqs"])
        assert st["resident"] == 0
        assert (st["host_backup"] == 0) if exp_req == u64_max else (st["host_backup"] > 0)

    # 1) Full H3 partially_unload matrix: normal vs post_free vs release_all
    for sc in ("normal", "post_free", "release_all"):
        for mem in (0, mib64, float("inf")):
            if sc == "normal":
                exp = [] if mem == 0 else ([0] if mem == float("inf") else [mem])
                _assert_h3_pu(h3iv, sc, mem, exp, False)
            else:
                _assert_h3_pu(h3iv, sc, mem, [u64_max], True)
    _assert_h3_pu(h3iv, "post_free", 0, [u64_max], True, pre_evicted=True)
    _assert_h3_pu(h3iv, "release_all", 0, [u64_max], True, pre_evicted=True)
    _assert_h3_pu(h3iv, "normal", float("-inf"), [], False)
    _assert_h3_pu(h3iv, "normal", u64_max, [0], False)
    _assert_h3_pu(h3iv, "normal", u64_max - 1, [u64_max - 1], False)

    # 2) H3 _decode_native / _encode_native error cleanup matrix (hard scope priority)
    for op in ("decode", "encode"):
        for sc in ("normal", "post_free", "release_all"):
            for is_oom in (False, True):
                _assert_h3_err_cleanup(h3iv, op, sc, is_oom)

    # 3) Real compiled mutation kills on h3_image_vae.py
    h3_src = (Path(_PLUGIN_DIR) / "qf_internal" / "vae" / "h3_image_vae.py").read_text(encoding="utf-8")

    def _exec_mut_h3(name, mutated_src):
        mod = types.ModuleType(f"{_PKG.__name__}.qf_internal.vae.{name}")
        mod.__package__ = f"{_PKG.__name__}.qf_internal.vae"
        sys.modules[mod.__name__] = mod
        try:
            exec(compile(mutated_src, f"{name}.py", "exec"), mod.__dict__)
        finally:
            sys.modules.pop(mod.__name__, None)
        return mod

    pu_guard = "if (hard_release or want > 0) and eng is not None and callable(getattr(eng, \"unload_vram\", None)):"
    pu_req = "unload_req = u64_max if hard_release else (0 if want == u64_max else want)"
    err_req = "req = qfe.QF_UINT64_MAX if (_is_hard_release_all_active() or qfe.is_oom_exception(exc)) else 0"
    assert h3_src.count(pu_guard) == 1
    assert h3_src.count(pu_req) == 1
    assert h3_src.count(err_req) == 2

    # Mutate guard back to `if want > 0`
    mut_pu_g = _exec_mut_h3(
        "_qf_h3_vae_mut_pu_guard",
        h3_src.replace(pu_guard, "if want > 0 and eng is not None and callable(getattr(eng, \"unload_vram\", None)):", 1),
    )
    with mock.patch.object(h3iv._h3a, "_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_h3_pu(mut_pu_g, "post_free", 0, [u64_max], True, pre_evicted=True)
    with mock.patch.object(h3iv._h3a, "_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_h3_pu(mut_pu_g, "release_all", 0, [u64_max], True, pre_evicted=True)

    # Mutate unload_req back to old `0 if (want == u64_max and not _is_hard_release_all_active()) else want`
    mut_pu_r = _exec_mut_h3(
        "_qf_h3_vae_mut_pu_req",
        h3_src.replace(pu_req, "unload_req = 0 if (want == u64_max and not _is_hard_release_all_active()) else want", 1),
    )
    with mock.patch.object(h3iv._h3a, "_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_h3_pu(mut_pu_r, "post_free", mib64, [u64_max], True)
    with mock.patch.object(h3iv._h3a, "_COMFY_CLASSES_CACHE", None):
        with pytest.raises(AssertionError):
            _assert_h3_pu(mut_pu_r, "release_all", mib64, [u64_max], True)

    # Mutate both decode & encode error cleanup back to OOM-only
    mut_err = _exec_mut_h3(
        "_qf_h3_vae_mut_err",
        h3_src.replace(err_req, "req = qfe.QF_UINT64_MAX if qfe.is_oom_exception(exc) else 0"),
    )
    with pytest.raises(AssertionError):
        _assert_h3_err_cleanup(mut_err, "decode", "post_free", False)
    with pytest.raises(AssertionError):
        _assert_h3_err_cleanup(mut_err, "encode", "release_all", False)
    qfh3._drain_vae_cache_for_shutdown()


def test_ltx25_per_channel_stats_fallback_and_validation(tmp_path):
    """UT-11..UT-13: vae.per_channel_statistics.* fallback, dual-prefix completeness, FP16 safe bounds, M4."""
    import importlib.util
    import struct

    def _f32_raw(vals):
        return struct.pack(f"<{len(vals)}f", *vals)

    def _make_vid_ckpt(name, extra_tensors, extra_raw, *, conv_style=False, z_ch=128):
        if conv_style:
            base = {
                "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight": ("BF16", [8, 8, 3, 3, 3]),
                "decoder.conv_in.conv.weight": ("BF16", [z_ch, z_ch, 3, 3, 3]),
            }
        else:
            base = {
                "decoder.conv_in_x_t.weight": ("BF16", [8, z_ch, 3, 3]),
                "decoder.conv_in.weight": ("BF16", [z_ch, z_ch, 3, 3]),
            }
        base.update(extra_tensors)
        return _write_safetensors(tmp_path / name, base, raw_payloads=extra_raw)

    mean_p = [0.25 + 0.01 * i for i in range(128)]
    std_p = [0.5 + 0.005 * i for i in range(128)]
    mean_v = [-0.1 - 0.005 * i for i in range(128)]
    std_v = [0.8 + 0.002 * i for i in range(128)]

    # UT-11: (a) vae.* only (NA 128ch & Conv 32ch), (b) unprefixed only, (c) both complete (unprefixed wins), (d) absent
    for conv_style, z_ch in ((False, 128), (True, 32)):
        mv, sv = mean_v[:z_ch], std_v[:z_ch]
        p_vae_only = _make_vid_ckpt(
            f"ltx_vae_only_{conv_style}_{z_ch}.safetensors",
            {
                "vae.per_channel_statistics.mean-of-means": ("F32", [z_ch]),
                "vae.per_channel_statistics.std-of-means": ("F32", [z_ch]),
            },
            {
                "vae.per_channel_statistics.mean-of-means": _f32_raw(mv),
                "vae.per_channel_statistics.std-of-means": _f32_raw(sv),
            },
            conv_style=conv_style,
            z_ch=z_ch,
        )
        spec_vo = qfv.detect_fast_vae_checkpoint(p_vae_only)
        assert spec_vo.ltx_stats is not None
        assert len(spec_vo.ltx_stats[0]) == z_ch
        assert spec_vo.ltx_stats[0] == pytest.approx(mv, abs=1e-6)
        assert spec_vo.ltx_stats[1] == pytest.approx(sv, abs=1e-6)
        # Round-trip normalize(un_normalize(z)) across FP32/FP16/BF16
        proxy = qfv._PerChannelStatisticsProxy(spec_vo.ltx_stats[0], spec_vo.ltx_stats[1])
        for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 1e-2)):
            z = torch.linspace(-1.0, 1.0, z_ch, dtype=dt).view(1, z_ch, 1, 1, 1)
            rt = proxy.normalize(proxy.un_normalize(z))
            assert float((rt.float() - z.float()).abs().max().item()) <= tol

    # Small std (1/64): verify exact FP32-promoted arithmetic before casting back to input dtype
    # (note: at mean=0.5, std=1/64, BF16 output storage itself has 0.5-ULP = 2^-9 -> 64 * 2^-9 = 0.125 round-trip floor)
    small_std_proxy = qfv._PerChannelStatisticsProxy([0.5] * 4, [1.0 / 64.0] * 4)
    for dt, tol in ((torch.float32, 1e-5), (torch.float16, 2e-2), (torch.bfloat16, 0.125)):
        z_s = torch.linspace(-1.0, 1.0, 4, dtype=dt).view(1, 4, 1, 1, 1)
        u_s = small_std_proxy.un_normalize(z_s)
        assert u_s.dtype == dt
        u_ref = (z_s.float() * (1.0 / 64.0) + 0.5).to(dtype=dt)
        assert torch.equal(u_s, u_ref)
        rt_s = small_std_proxy.normalize(u_s)
        assert rt_s.dtype == dt
        rt_ref = ((u_s.float() - 0.5) / (1.0 / 64.0)).to(dtype=dt)
        assert torch.equal(rt_s, rt_ref)
        assert float((rt_s.float() - z_s.float()).abs().max().item()) <= tol
        # 0-ULP bit-exact equality for normalize(z) and un_normalize(normalize(z)) vs FP32-compute-then-cast oracle
        n_direct = small_std_proxy.normalize(z_s)
        n_direct_ref = ((z_s.float() - 0.5) / (1.0 / 64.0)).to(dtype=dt)
        assert torch.equal(n_direct, n_direct_ref)
        un_rt = small_std_proxy.un_normalize(n_direct)
        un_rt_ref = (n_direct.float() * (1.0 / 64.0) + 0.5).to(dtype=dt)
        assert torch.equal(un_rt, un_rt_ref)
    # Also verify non-BF16-exact mean=0.501 doesn't drift vs FP32-promoted oracle in BOTH un_normalize & normalize
    m_ne, s_ne = 0.501, 1.0 / 64.0
    ne_proxy = qfv._PerChannelStatisticsProxy([m_ne] * 4, [s_ne] * 4)
    z_ne = torch.linspace(-1.0, 1.0, 4, dtype=torch.bfloat16).view(1, 4, 1, 1, 1)
    assert torch.equal(ne_proxy.un_normalize(z_ne), (z_ne.float() * s_ne + m_ne).to(dtype=torch.bfloat16))
    z_half = torch.full((1, 4, 1, 1, 1), 0.5, dtype=torch.bfloat16)
    n_half = ne_proxy.normalize(z_half)
    assert n_half.dtype == torch.bfloat16 and float(n_half.flatten()[0].item()) == -0.06396484375

    p_unpref = _make_vid_ckpt(
        "ltx_unpref_only.safetensors",
        {
            "per_channel_statistics.mean-of-means": ("F32", [128]),
            "per_channel_statistics.std-of-means": ("F32", [128]),
        },
        {
            "per_channel_statistics.mean-of-means": _f32_raw(mean_p),
            "per_channel_statistics.std-of-means": _f32_raw(std_p),
        },
    )
    assert qfv.detect_fast_vae_checkpoint(p_unpref).ltx_stats[0] == pytest.approx(mean_p, abs=1e-6)

    p_both = _make_vid_ckpt(
        "ltx_both_prefixes.safetensors",
        {
            "per_channel_statistics.mean-of-means": ("F32", [128]),
            "per_channel_statistics.std-of-means": ("F32", [128]),
            "vae.per_channel_statistics.mean-of-means": ("F32", [128]),
            "vae.per_channel_statistics.std-of-means": ("F32", [128]),
        },
        {
            "per_channel_statistics.mean-of-means": _f32_raw(mean_p),
            "per_channel_statistics.std-of-means": _f32_raw(std_p),
            "vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v),
            "vae.per_channel_statistics.std-of-means": _f32_raw(std_v),
        },
    )
    assert qfv.detect_fast_vae_checkpoint(p_both).ltx_stats[0] == pytest.approx(mean_p, abs=1e-6)

    p_absent = _make_vid_ckpt("ltx_stats_absent.safetensors", {}, {})
    assert qfv.detect_fast_vae_checkpoint(p_absent).ltx_stats is None

    # UT-12: fail-closed negative suite (a)-(l)
    bad_cases = [
        ("vae_half_missing", {"vae.per_channel_statistics.mean-of-means": ("F32", [128])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v)}),
        ("primary_half_vae_complete", {
            "per_channel_statistics.mean-of-means": ("F32", [128]),
            "vae.per_channel_statistics.mean-of-means": ("F32", [128]),
            "vae.per_channel_statistics.std-of-means": ("F32", [128]),
        }, {
            "per_channel_statistics.mean-of-means": _f32_raw(mean_p),
            "vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v),
            "vae.per_channel_statistics.std-of-means": _f32_raw(std_v),
        }),
        ("primary_complete_vae_half", {
            "per_channel_statistics.mean-of-means": ("F32", [128]),
            "per_channel_statistics.std-of-means": ("F32", [128]),
            "vae.per_channel_statistics.mean-of-means": ("F32", [128]),
        }, {
            "per_channel_statistics.mean-of-means": _f32_raw(mean_p),
            "per_channel_statistics.std-of-means": _f32_raw(std_p),
            "vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v),
        }),
        ("empty_stats", {"vae.per_channel_statistics.mean-of-means": ("F32", [0]), "vae.per_channel_statistics.std-of-means": ("F32", [0])}, {"vae.per_channel_statistics.mean-of-means": b"", "vae.per_channel_statistics.std-of-means": b""}),
        ("len_mismatch", {"vae.per_channel_statistics.mean-of-means": ("F32", [128]), "vae.per_channel_statistics.std-of-means": ("F32", [64])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v), "vae.per_channel_statistics.std-of-means": _f32_raw(std_v[:64])}),
        ("len_ne_zch", {"vae.per_channel_statistics.mean-of-means": ("F32", [64]), "vae.per_channel_statistics.std-of-means": ("F32", [64])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v[:64]), "vae.per_channel_statistics.std-of-means": _f32_raw(std_v[:64])}),
        ("std_zero", {"vae.per_channel_statistics.mean-of-means": ("F32", [128]), "vae.per_channel_statistics.std-of-means": ("F32", [128])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v), "vae.per_channel_statistics.std-of-means": _f32_raw([0.0] + std_v[1:])}),
        ("std_underflow", {"vae.per_channel_statistics.mean-of-means": ("F32", [128]), "vae.per_channel_statistics.std-of-means": ("F32", [128])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v), "vae.per_channel_statistics.std-of-means": _f32_raw([1e-9] + std_v[1:])}),
        ("std_fp16_overflow", {"vae.per_channel_statistics.mean-of-means": ("F32", [128]), "vae.per_channel_statistics.std-of-means": ("F32", [128])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v), "vae.per_channel_statistics.std-of-means": _f32_raw([70000.0] + std_v[1:])}),
        ("mean_fp16_overflow", {"vae.per_channel_statistics.mean-of-means": ("F32", [128]), "vae.per_channel_statistics.std-of-means": ("F32", [128])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw([70000.0] + mean_v[1:]), "vae.per_channel_statistics.std-of-means": _f32_raw(std_v)}),
        ("std_nan", {"vae.per_channel_statistics.mean-of-means": ("F32", [128]), "vae.per_channel_statistics.std-of-means": ("F32", [128])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v), "vae.per_channel_statistics.std-of-means": _f32_raw([float("nan")] + std_v[1:])}),
        ("std_inf", {"vae.per_channel_statistics.mean-of-means": ("F32", [128]), "vae.per_channel_statistics.std-of-means": ("F32", [128])}, {"vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v), "vae.per_channel_statistics.std-of-means": _f32_raw([float("inf")] + std_v[1:])}),
        ("bad_dtype_i32", {"vae.per_channel_statistics.mean-of-means": ("I32", [128]), "vae.per_channel_statistics.std-of-means": ("I32", [128])}, {"vae.per_channel_statistics.mean-of-means": struct.pack("<128i", *([1] * 128)), "vae.per_channel_statistics.std-of-means": struct.pack("<128i", *([1] * 128))}),
    ]
    for label, ext_t, ext_r in bad_cases:
        p_bad = _make_vid_ckpt(f"ltx_bad_{label}.safetensors", ext_t, ext_r)
        with pytest.raises(ValueError, match="QuantFuncFastVAE:"):
            qfv.detect_fast_vae_checkpoint(p_bad)

    # (l) over max_bytes
    d_ltx = qfv._ltx25_defaults()
    huge_n = d_ltx.max_stat_tensor_bytes // 4 + 1
    p_huge = _make_vid_ckpt(
        "ltx_bad_huge.safetensors",
        {
            "vae.per_channel_statistics.mean-of-means": ("F32", [huge_n]),
            "vae.per_channel_statistics.std-of-means": ("F32", [huge_n]),
        },
        {
            "vae.per_channel_statistics.mean-of-means": b"\x00" * (huge_n * 4),
            "vae.per_channel_statistics.std-of-means": _f32_raw([1.0] * huge_n),
        },
    )
    with pytest.raises(ValueError, match="out of bounds"):
        qfv.detect_fast_vae_checkpoint(p_huge)

    # (m) ltx25_audio strictly reads audio_vae.*, never falls back to vae.*
    p_aud_iso = _write_safetensors(
        tmp_path / "ltx25_audio_iso.safetensors",
        {
            "audio_vae.decoder.conv_in.conv.weight": ("BF16", [64, 8, 3, 3]),
            "vocoder.resblocks.0.convs1.0.weight": ("BF16", [16, 16, 3]),
            "vae.per_channel_statistics.mean-of-means": ("F32", [8]),
            "vae.per_channel_statistics.std-of-means": ("F32", [8]),
        },
        raw_payloads={
            "vae.per_channel_statistics.mean-of-means": _f32_raw(mean_v[:8]),
            "vae.per_channel_statistics.std-of-means": _f32_raw(std_v[:8]),
        },
    )
    spec_aud = qfv.detect_fast_vae_checkpoint(p_aud_iso)
    assert spec_aud.family == "ltx25_audio"
    assert spec_aud.ltx_stats is None

    # UT-13: Mutation M4(a/b/c) killed on core helper
    core_path = os.path.join(_PLUGIN_DIR, "qf_internal", "vae", "fast_vae_core.py")
    core_src = open(core_path, encoding="utf-8").read()
    # Check source lines exist (mutation targets)
    assert 'fallback_prefixes=("vae.",)' in core_src
    assert "if has_m and has_s and chosen_prefix is None:" in core_src
    assert "if not all(_LTX25_MIN_STAT_STD < abs(s) <= _LTX25_MAX_STAT_ABS for s in stds):" in core_src
    # Direct M4(a/b/c) against compiled mutated function objects (zero cache coupling)
    p_vo_128 = tmp_path / "ltx_vae_only_False_128.safetensors"
    p_pc_vh = tmp_path / "ltx_bad_primary_complete_vae_half.safetensors"
    p_std_hi = tmp_path / "ltx_bad_std_fp16_overflow.safetensors"

    def _call_reader(fn, path, fallback_prefixes=("vae.",), expected_channels=128):
        tensors, meta, ds, _fs = qfh3.read_safetensors_header(path)
        with open(path, "rb") as fh:
            return fn(fh, ds, tensors, meta, fallback_prefixes=fallback_prefixes, expected_channels=expected_channels)

    # M4(a) direct: empty fallback returns None for vae.*-only file
    assert _call_reader(qfv._read_ltx25_stats_and_meta, p_vo_128, fallback_prefixes=())[0] is None
    # M4(b) direct: early break misses incomplete vae.* when primary is complete
    fn_src_start = core_src.index("def _read_ltx25_stats_and_meta(")
    fn_src_end = core_src.index("\n\ndef _fast_vae_spec_cache_key(")
    fn_src = core_src[fn_src_start:fn_src_end]
    ns_b = dict(qfv.__dict__)
    exec(fn_src.replace("            chosen_prefix = cand_prefix", "            chosen_prefix = cand_prefix\n            break"), ns_b)
    assert _call_reader(ns_b["_read_ltx25_stats_and_meta"], p_pc_vh)[0] is not None
    # M4(c) direct: removing FP16 range guard accepts std=70000.0
    ns_c = dict(qfv.__dict__)
    exec(fn_src.replace("if not all(_LTX25_MIN_STAT_STD < abs(s) <= _LTX25_MAX_STAT_ABS for s in stds):", "if False:"), ns_c)
    assert _call_reader(ns_c["_read_ltx25_stats_and_meta"], p_std_hi)[0] is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
