#!/usr/bin/env python3
"""Comprehensive pure-CPU unit & mutation test suite (C01-C15) for Kandinsky ImageSR 2.0
(Base 4B / Flash 2B) and Kandinsky 6.0 Video SR 2.0 (Distilled / Teacher / KVAE-3D / 3D LU).

Runs 100% headless on CPU (0 skips) via `python3 tests/kandinsky_sr_node_test.py` or `pytest`.
"""
from __future__ import annotations

import copy
import ctypes
from fractions import Fraction
import json
import logging
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import qf_capi  # noqa: E402
from qf_internal.runtime_policy import _engine_facade as _qfe  # noqa: E402
from qf_internal.runtime_policy import auth_ui as _auth_ui  # noqa: E402
from qf_internal.runtime_policy import cache_registry as _cache_reg  # noqa: E402
from qf_internal.vsr import _common_facade as qf_vsr_common  # noqa: E402
from qf_internal.vsr import _upscaler_pool as _up_pool  # noqa: E402
from qf_internal.vsr import capi_abi as _vabi  # noqa: E402
from qf_internal.vsr import color_fix as _color_fix  # noqa: E402
from qf_internal.vsr import h3_upscaler as _h3_up  # noqa: E402
from qf_internal.vsr import kandinsky_sr as _ksr  # noqa: E402
from qf_internal.vsr import openh3_regen as _openh3  # noqa: E402
from qf_internal.vsr import tile_stream_planner as _planner  # noqa: E402


# ── Helpers: synthetic safetensors & fake folder_paths / fake C-API ──────────


def _write_safetensors_header(path: Path, tensors: dict[str, list[int]], dtype: str = "F32") -> Path:
    """Write a minimal valid safetensors file with exact tensor shapes and zero data payload."""
    hdr: dict[str, object] = {}
    offset = 0
    for name, shape in tensors.items():
        # Header-only sniffers check keys + shapes; zero-byte offsets keep test files tiny.
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset]}
    raw = json.dumps(hdr).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
    return path


def _make_fake_folder_paths(mapping: dict[str, Path]) -> types.SimpleNamespace:
    def _get_full_path(folder: str, name: str) -> str | None:
        if name in mapping:
            return str(mapping[name])
        return None

    def _get_folder_paths(folder: str) -> list[str]:
        return sorted({str(p.parent) for p in mapping.values()})

    return types.SimpleNamespace(
        get_full_path=_get_full_path,
        get_folder_paths=_get_folder_paths,
        get_filename_list=lambda _folder: sorted(mapping.keys()),
    )


def _imagesr_4b_header(num_blocks: int = 50) -> dict[str, list[int]]:
    hdr: dict[str, list[int]] = {
        "time_embed_table": [26, 3072],
        "visual_embeddings.in_layer.weight": [3072, 64],
        "out_layer.out_layer.weight": [64, 3072],
    }
    for i in range(num_blocks):
        hdr[f"visual_transformer_blocks.{i}.self_attention.to_query.weight"] = [3072, 3072]
    return hdr


def _imagesr_flash_header(num_blocks: int = 47) -> dict[str, list[int]]:
    hdr: dict[str, list[int]] = {
        "time_embed_table": [26, 1536],
        "bridge.weight": [1536, 1536],
        "visual_embeddings.in_layer.weight": [1536, 64],
        "out_layer.out_layer.weight": [64, 1536],
    }
    for i in range(num_blocks):
        hdr[f"visual_transformer_blocks.{i}.self_attention.qkv.weight"] = [4608, 1536]
    return hdr


def _flux1_vae_header() -> dict[str, list[int]]:
    return {
        "encoder.conv_in.weight": [128, 3, 3, 3],
        "encoder.conv_out.weight": [32, 512, 3, 3],
        "decoder.conv_in.weight": [512, 16, 3, 3],
        "decoder.conv_out.weight": [3, 128, 3, 3],
    }


def _vsr_distilled_header() -> dict[str, list[int]]:
    return {
        "pooled_bias": [1792],
        "visual_embeddings.in_layer.weight": [1792, 129],
        "visual_transformer_blocks.0.self_attention.to_query.weight": [1792, 1792],
        "out_layer.out_layer.weight": [640, 1792],
    }


def _vsr_teacher_header() -> dict[str, list[int]]:
    return {
        "pooled_bias": [1792],
        "visual_embeddings.in_layer.weight": [1792, 129],
        "visual_transformer_blocks.0.self_attention.to_query.weight": [1792, 1792],
        "out_layer.out_layer.weight": [64, 1792],
    }


def _kvae3d_header() -> dict[str, list[int]]:
    return {
        "encoder.conv_in.conv.weight": [128, 3, 3, 3, 3],
        "encoder.conv_out.conv.weight": [128, 512, 3, 3, 3],
        "decoder.conv_in.conv.weight": [512, 64, 3, 3, 3],
        "decoder.up.0.block.0.norm1.conv_y.conv.weight": [512, 64, 1, 1, 1],
        "decoder.up.0.block.0.norm1.conv_b.conv.weight": [512, 64, 1, 1, 1],
        "decoder.conv_out.conv.weight": [3, 128, 3, 3, 3],
    }


def _lu_dual_header() -> dict[str, list[int]]:
    return {
        "_models.0.input_proj.0.weight": [256, 64, 3, 3, 3],
        "_models.0.upsample_1.weight": [256, 256, 3, 3, 3],
        "_models.1.input_proj.0.weight": [256, 64, 3, 3, 3],
        "_models.1.upsample_2.weight": [256, 256, 3, 3, 3],
    }


def _lu_2x_only_header() -> dict[str, list[int]]:
    return {
        "_models.0.input_proj.0.weight": [256, 64, 3, 3, 3],
        "_models.0.upsample_1.weight": [256, 256, 3, 3, 3],
    }


def _mit_reference_wavelet_blur(img_nchw: torch.Tensor, radius: int) -> torch.Tensor:
    """Exact MIT Kandinsky ImageSR 2.0 fast.py:157-164 wavelet_blur (un-clamped dilation)."""
    kernel = torch.tensor(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
        dtype=img_nchw.dtype,
        device=img_nchw.device,
    )
    c = int(img_nchw.shape[1])
    kernel = kernel.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    padded = F.pad(img_nchw, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(padded, kernel, dilation=radius, groups=c)


def _mit_reference_wavelet_reconstruct(src_nchw: torch.Tensor, ref_nchw: torch.Tensor, levels: int = 5) -> torch.Tensor:
    """Exact MIT wavelet color fix: src high-freq + ref low-freq across radii 1,2,4,8,16."""
    src_h = torch.zeros_like(src_nchw)
    src_l = src_nchw.clone()
    ref_l = ref_nchw.clone()
    for i in range(levels):
        r = 2**i
        b_src = _mit_reference_wavelet_blur(src_l, r)
        src_h = src_h + (src_l - b_src)
        src_l = b_src
        ref_l = _mit_reference_wavelet_blur(ref_l, r)
    return src_h + ref_l


def _make_mock_native_lib(
    *,
    version: tuple[int, int, int] = (0, 0, 31),
    dit_velocity_fn=None,
    lu_scale_fn=None,
    fail_lu_create_once: bool = False,
    fail_lu_run_once: bool = False,
) -> types.SimpleNamespace:
    """Pure-CPU ctypes-compatible mock of QuantFunc PC Engine C-API for Kandinsky SR + LU."""
    state = {
        "next_handle": 100,
        "xfm_creates": [],
        "vae_creates": [],
        "lu_creates": [],
        "lu_destroys": [],
        "lu_runs": [],
        "lu_unloads": [],
        "session_begins": [],
        "dit_steps": [],
        "vae_encodes": [],
        "vae_decodes": [],
        "color_fix_calls": [],
        "auth_sync_keys": [],
        "fail_lu_create_rem": 1 if fail_lu_create_once else 0,
        "fail_lu_run_rem": 1 if fail_lu_run_once else 0,
    }

    def _deref(ptr_arg):
        return ptr_arg._obj if hasattr(ptr_arg, "_obj") else ptr_arg

    def qf_version():
        return f"{version[0]}.{version[1]}.{version[2]}".encode("utf-8")

    def qf_set_api_key(key_b):
        state["auth_sync_keys"].append(key_b.decode("utf-8") if isinstance(key_b, bytes) else str(key_b))
        return qf_capi.QF_OK

    def qf_xfm_create(params_p, out_h_p):
        p = _deref(params_p)
        cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
        state["xfm_creates"].append({
            "weights_path": p.weights_path.decode("utf-8") if p.weights_path else "",
            "device_id": int(p.device_id),
            "config": cfg,
        })
        state["next_handle"] += 1
        _deref(out_h_p).value = state["next_handle"]
        return qf_capi.QF_OK

    def qf_xfm_destroy(_h):
        return None

    def qf_vae_create(params_p, out_h_p):
        p = _deref(params_p)
        cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
        state["vae_creates"].append({
            "weights_path": p.weights_path.decode("utf-8") if p.weights_path else "",
            "device_id": int(p.device_id),
            "config": cfg,
        })
        state["next_handle"] += 1
        _deref(out_h_p).value = state["next_handle"]
        return qf_capi.QF_OK

    def qf_vae_destroy(_h):
        return None

    def _qf_dtype_to_torch(qf_dt: int):
        if int(qf_dt) == int(qf_capi.QF_DTYPE_FP16):
            return torch.float16
        if int(qf_dt) == int(qf_capi.QF_DTYPE_BF16):
            return torch.bfloat16
        return torch.float32

    def _read_tensor(ptr: int, shape: tuple[int, ...], qf_dt: int) -> torch.Tensor:
        tdt = _qf_dtype_to_torch(qf_dt)
        nbytes = math.prod(shape) * torch.empty((), dtype=tdt).element_size()
        raw = ctypes.string_at(int(ptr), nbytes)
        return torch.frombuffer(bytearray(raw), dtype=tdt).view(*shape).float()

    def _write_tensor(ptr: int, cap_bytes: int, tensor_f32: torch.Tensor, qf_dt: int) -> None:
        tdt = _qf_dtype_to_torch(qf_dt)
        casted = tensor_f32.to(dtype=tdt).contiguous()
        nbytes = int(casted.numel()) * int(casted.element_size())
        if nbytes > int(cap_bytes):
            raise AssertionError(f"Mock C-API buffer capacity overflow: {nbytes} > {cap_bytes}")
        ctypes.memmove(int(ptr), int(casted.data_ptr()), nbytes)

    def qf_vae_encode(_h, ep_p):
        ep = _deref(ep_p)
        b, c_px, t_px, h_px, w_px = (int(ep.dims[i]) for i in range(5))
        state["vae_encodes"].append({
            "dims": (b, c_px, t_px, h_px, w_px),
            "flags": int(ep.flags),
            "color_space": int(ep.color_space),
            "in_layout": int(ep.in_layout),
            "pixels_dtype": int(ep.pixels_dtype),
            "out_dtype": int(ep.out_dtype),
        })
        in_t = _read_tensor(int(ep.pixels_in), (b, c_px, t_px, h_px, w_px), int(ep.pixels_dtype))
        elem_sz = torch.empty((), dtype=_qf_dtype_to_torch(int(ep.out_dtype))).element_size()
        out_numel = int(ep.latent_out_capacity) // elem_sz
        mean_val = float(in_t.mean().item())
        _write_tensor(int(ep.latent_out), int(ep.latent_out_capacity), torch.full((out_numel,), mean_val, dtype=torch.float32), int(ep.out_dtype))
        return qf_capi.QF_OK

    def qf_vae_decode(_h, dp_p):
        dp = _deref(dp_p)
        b, c_lat, t_lat, h_lat, w_lat = (int(dp.dims[i]) for i in range(5))
        state["vae_decodes"].append({
            "dims": (b, c_lat, t_lat, h_lat, w_lat),
            "flags": int(dp.flags),
            "color_space": int(dp.color_space),
            "out_layout": int(dp.out_layout),
            "latent_dtype": int(dp.latent_dtype),
            "out_dtype": int(dp.out_dtype),
        })
        in_t = _read_tensor(int(dp.latent_in), (b, c_lat, t_lat, h_lat, w_lat), int(dp.latent_dtype))
        mean_val = float(in_t.mean().item())
        elem_sz = torch.empty((), dtype=_qf_dtype_to_torch(int(dp.out_dtype))).element_size()
        out_numel = int(dp.pixels_out_capacity) // elem_sz
        val = max(0.0, min(1.0, mean_val))
        _write_tensor(int(dp.pixels_out), int(dp.pixels_out_capacity), torch.full((out_numel,), val, dtype=torch.float32), int(dp.out_dtype))
        return qf_capi.QF_OK

    def qf_xfm_session_begin(_xfm, bp_p, out_sess_p):
        bp = _deref(bp_p)
        opts = json.loads(bp.options_json.decode("utf-8")) if bp.options_json else {}
        state["session_begins"].append({
            "width": int(bp.width),
            "height": int(bp.height),
            "num_steps": int(bp.num_steps),
            "cond_dtype": int(bp.cond_dtype),
            "options": opts,
        })
        state["next_handle"] += 1
        _deref(out_sess_p).value = state["next_handle"]
        return qf_capi.QF_OK

    def qf_xfm_session_end(_sess):
        return None

    def qf_xfm_step(_sess, sp_p):
        sp = _deref(sp_p)
        dims = tuple(int(sp.dims[i]) for i in range(5))
        in_t = _read_tensor(int(sp.latent_in), dims, int(sp.dtype))
        elem_sz = torch.empty((), dtype=_qf_dtype_to_torch(int(sp.dtype))).element_size()
        out_numel = int(sp.velocity_out_capacity) // elem_sz
        out_c = out_numel // max(1, dims[0] * dims[2] * dims[3] * dims[4])
        if dit_velocity_fn is not None:
            out_t = dit_velocity_fn(in_t, float(sp.sigma), int(sp.step_index), int(sp.total_steps), out_c).contiguous().float()
        else:
            out_t = torch.full((dims[0], out_c, dims[2], dims[3], dims[4]), 0.1, dtype=torch.float32)
        _write_tensor(int(sp.velocity_out), int(sp.velocity_out_capacity), out_t, int(sp.dtype))
        state["dit_steps"].append({
            "dims": dims,
            "sigma": float(sp.sigma),
            "step_index": int(sp.step_index),
            "total_steps": int(sp.total_steps),
            "out_c": out_c,
            "dtype": int(sp.dtype),
        })
        return qf_capi.QF_OK

    def qf_upscaler_create(params_p, out_h_p):
        p = _deref(params_p)
        cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
        if state["fail_lu_create_rem"] > 0:
            state["fail_lu_create_rem"] -= 1
            return qf_capi.QF_ERR_INTERNAL
        state["next_handle"] += 1
        h = state["next_handle"]
        state["lu_creates"].append({
            "handle": h,
            "weights_path": p.weights_path.decode("utf-8") if p.weights_path else "",
            "device_id": int(p.device_id),
            "config": cfg,
        })
        _deref(out_h_p).value = h
        return qf_capi.QF_OK

    def qf_upscaler_destroy(h):
        hv = int(h.value) if hasattr(h, "value") else int(h)
        state["lu_destroys"].append(hv)
        return None

    def qf_upscaler_run(h, rp_p):
        rp = _deref(rp_p)
        hv = int(h.value) if hasattr(h, "value") else int(h)
        dims = tuple(int(rp.in_dims[i]) for i in range(5))
        if state["fail_lu_run_rem"] > 0:
            state["fail_lu_run_rem"] -= 1
            return qf_capi.QF_ERR_INTERNAL
        in_t = _read_tensor(int(rp.latent_in), dims, int(rp.in_dtype))
        out_shape = (dims[0], dims[1], int(rp.target_latent_t), int(rp.target_latent_h), int(rp.target_latent_w))
        if lu_scale_fn is not None:
            out_t = lu_scale_fn(in_t, out_shape).contiguous().float()
        else:
            # Trilinear spatial upscale
            out_t = F.interpolate(
                in_t.reshape(dims[0] * dims[1], dims[2], dims[3], dims[4]),
                size=(out_shape[3], out_shape[4]),
                mode="bilinear",
                align_corners=False,
            ).view(*out_shape)
        _write_tensor(int(rp.latent_out), int(rp.latent_out_capacity), out_t, int(rp.out_dtype))
        state["lu_runs"].append({
            "handle": hv,
            "in_dims": dims,
            "target": (int(rp.target_latent_t), int(rp.target_latent_h), int(rp.target_latent_w)),
            "flags": int(rp.flags),
            "in_dtype": int(rp.in_dtype),
        })
        return qf_capi.QF_OK

    def qf_upscaler_unload_vram(h, _max_bytes=0, freed_out_p=None):
        hv = int(h.value) if hasattr(h, "value") else int(h)
        state["lu_unloads"].append(hv)
        if freed_out_p is not None:
            _deref(freed_out_p).value = 4096
        return qf_capi.QF_OK

    def qf_vsr_color_fix(params_p):
        p = _deref(params_p)
        b, f_cur, h, w, c = (int(p.dims[i]) for i in range(5))
        state["color_fix_calls"].append({
            "f": f_cur,
            "h": h,
            "w": w,
            "mode": int(p.mode),
            "levels": int(p.wavelet_levels),
        })
        n = b * f_cur * h * w * c
        src_arr = (ctypes.c_float * n).from_address(int(p.src_frames))
        dst_arr = (ctypes.c_float * n).from_address(int(p.dst_frames))
        for i in range(n):
            dst_arr[i] = src_arr[i]
        return qf_capi.QF_OK

    lib = types.SimpleNamespace(
        _state=state,
        qf_version=qf_version,
        qf_last_error=lambda: b"mock_error",
        qf_set_api_key=qf_set_api_key,
        qf_xfm_create=qf_xfm_create,
        qf_xfm_destroy=qf_xfm_destroy,
        qf_xfm_session_begin=qf_xfm_session_begin,
        qf_xfm_session_end=qf_xfm_session_end,
        qf_xfm_step=qf_xfm_step,
        qf_xfm_step_vsr=lambda *_a: qf_capi.QF_ERR_UNSUPPORTED,
        qf_vae_create=qf_vae_create,
        qf_vae_destroy=qf_vae_destroy,
        qf_vae_encode=qf_vae_encode,
        qf_vae_decode=qf_vae_decode,
        qf_vae_decode_cond=lambda *_a: qf_capi.QF_ERR_UNSUPPORTED,
        qf_upscaler_create=qf_upscaler_create,
        qf_upscaler_destroy=qf_upscaler_destroy,
        qf_upscaler_run=qf_upscaler_run,
        qf_upscaler_unload_vram=qf_upscaler_unload_vram,
        qf_vsr_color_fix=qf_vsr_color_fix,
        qf_upscale_plan_tiles=lambda *_a: qf_capi.QF_ERR_UNSUPPORTED,
        qf_default_create_params=lambda: qf_capi.QFCreateParams(struct_size=ctypes.sizeof(qf_capi.QFCreateParams)),
        qf_default_vae_create_params=lambda: qf_capi.QFVaeCreateParams(struct_size=ctypes.sizeof(qf_capi.QFVaeCreateParams)),
        qf_default_vae_encode_params=lambda: qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams)),
        qf_default_vae_decode_params=lambda: qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams)),
        qf_default_vae_decode_cond_params=lambda: qf_capi.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeCondParams)),
        qf_default_session_begin_params=lambda: qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams)),
        qf_default_step_params=lambda: qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams)),
        qf_default_step_vsr_params=lambda: qf_capi.QFStepVsrParams(struct_size=ctypes.sizeof(qf_capi.QFStepVsrParams)),
        qf_default_upscaler_create_params=lambda: qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams)),
        qf_default_upscaler_run_params=lambda: qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams)),
        qf_default_vsr_color_fix_params=lambda: _vabi.QFVsrColorFixParams(struct_size=ctypes.sizeof(_vabi.QFVsrColorFixParams)),
        qf_default_upscale_tile_plan_params=lambda: qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams)),
    )
    return lib


# ── C01-C15 Test Suite ───────────────────────────────────────────────────────


class _CpuIsolatedTestCase(unittest.TestCase):
    """Isolate pure-CPU mock C-API tests from real host CUDA devices so ctypes.string_at never reads GPU ptrs."""

    def setUp(self) -> None:
        super().setUp()
        p = mock.patch.object(torch.cuda, "is_available", return_value=False)
        p.start()
        self.addCleanup(p.stop)


class TestKandinskyImageSR(_CpuIsolatedTestCase):
    """C01-C06: ImageSR 2.0 (Base 4B + Flash 2B) timestep table, math, flux1 shift=0, wavelet."""

    def test_c01_all_27_scale_creativity_pairs_and_26_baked_timesteps(self):
        mf = _ksr._imagesr_manifest()
        vcfg = mf["vsr_config"]
        table = vcfg["creativity_timesteps"]
        expected_factors = {"x1": 1, "x2": 2, "x4": 4}
        # All 27 (scale, creativity) pairs
        for scale, exp_f in expected_factors.items():
            row = table[str(exp_f)]
            self.assertEqual(len(row), 9)
            for c_idx in range(9):
                f, t = _ksr.resolve_imagesr_timestep(scale, creativity=c_idx, manifest=mf)
                self.assertEqual(f, exp_f)
                self.assertAlmostEqual(t, float(row[c_idx]), places=12)

        # Independent hardcoded golden anchors (anti-tautology against manifest tampering)
        for g_scale, g_c, g_exp_f, g_exp_t in (
            ("x1", 0, 1, 0.005),
            ("x1", 1, 1, 0.015),
            ("x2", 4, 2, 0.15),
            ("x4", 4, 4, 0.244),
            ("x4", 8, 4, 0.38),
        ):
            f_g, t_g = _ksr.resolve_imagesr_timestep(g_scale, creativity=g_c, manifest=mf)
            self.assertEqual(f_g, g_exp_f)
            self.assertAlmostEqual(t_g, g_exp_t, places=12)

        # All 26 baked_timesteps: exact closed-interval Decimal ±1e-6 accepted & snapped; ±2e-6 rejected!
        from decimal import Decimal  # noqa: PLC0415
        baked = [float(x) for x in vcfg["baked_timesteps"]]
        self.assertEqual(len(baked), 26)
        for bt in baked:
            bt_p1 = float(Decimal(str(bt)) + Decimal("0.000001"))
            bt_m1 = float(Decimal(str(bt)) - Decimal("0.000001"))
            bt_p2 = float(Decimal(str(bt)) + Decimal("0.000002"))
            bt_m2 = float(Decimal(str(bt)) - Decimal("0.000002"))
            _, snapped_p = _ksr.resolve_imagesr_timestep("x2", one_step_t=bt_p1, manifest=mf)
            _, snapped_m = _ksr.resolve_imagesr_timestep("x2", one_step_t=bt_m1, manifest=mf)
            self.assertEqual(snapped_p, bt)
            self.assertEqual(snapped_m, bt)
            with self.assertRaisesRegex(ValueError, "supported ImageSR timestep|tolerance"):
                _ksr.resolve_imagesr_timestep("x2", one_step_t=bt_p2, manifest=mf)
            with self.assertRaisesRegex(ValueError, "supported ImageSR timestep|tolerance"):
                _ksr.resolve_imagesr_timestep("x2", one_step_t=bt_m2, manifest=mf)

        # Mutual exclusion of creativity & one_step_t; omitting both resolves default_creativity
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            _ksr.resolve_imagesr_timestep("x4", creativity=4, one_step_t=baked[0], manifest=mf)
        f_def, t_def = _ksr.resolve_imagesr_timestep("x4", creativity=None, one_step_t=None, manifest=mf)
        self.assertEqual(f_def, 4)
        self.assertAlmostEqual(t_def, float(table["4"][int(vcfg["default_creativity"])]), places=12)

    def test_c02_invalid_imagesr_arguments_and_rgba_guards(self):
        mf = _ksr._imagesr_manifest()
        node = _ksr.QuantFuncKandinskyImageSRUpscale()
        fake_pipe = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf, "_runner": lambda *a, **k: None}
        img = torch.full((1, 16, 16, 3), 0.5)

        for bad_c in (-1, 9, True, False, 1.5, "4"):
            with self.subTest(creativity=bad_c), self.assertRaises(ValueError):
                node.upscale(fake_pipe, img, scale="x2", creativity=bad_c)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            node.upscale(fake_pipe, img, scale="x8", creativity=4)

        with self.assertRaises(ValueError):
            node.upscale(fake_pipe, img, scale="x2", creativity=4, tile_size=256, tile_overlap=256)

        with self.assertRaises(ValueError):
            node.upscale(fake_pipe, img, scale="x2", creativity=4, tile_size=270, tile_overlap=0)

        # Direct-call tile_size / tile_overlap bounds enforced: <256, >4096, >1024, <0 all rejected
        for bad_ts, bad_ov, sc in (
            (16, 0, "x1"),
            (48, 0, "x4"),
            (4112, 0, "x1"),
            (256, -16, "x2"),
            (2048, 1040, "x1"),
        ):
            with self.subTest(bad_tile=(bad_ts, bad_ov, sc)), self.assertRaises(ValueError):
                node.upscale(fake_pipe, img, scale=sc, creativity=4, tile_size=bad_ts, tile_overlap=bad_ov)

        for bad_cc in ("bogus", 123, None):
            with self.subTest(color_correction=bad_cc), self.assertRaises(ValueError):
                node.upscale(fake_pipe, img, scale="x1", creativity=4, tile_size=256, tile_overlap=0, color_correction=bad_cc)  # type: ignore[arg-type]

        # H<16, non-float dtype, ndim!=4 rejected
        with self.assertRaises(ValueError):
            node.upscale(fake_pipe, torch.zeros((1, 8, 16, 3)), scale="x1", creativity=0)
        with self.assertRaises(ValueError):
            node.upscale(fake_pipe, torch.zeros((1, 16, 16, 3), dtype=torch.uint8), scale="x1", creativity=0)
        with self.assertRaises(ValueError):
            node.upscale(fake_pipe, torch.zeros((16, 16, 3)), scale="x1", creativity=0)

        # Wrong-family pipe rejected
        with self.assertRaisesRegex(ValueError, "kandinsky_imagesr"):
            node.upscale({"family": "kandinsky_vsr"}, img, scale="x2", creativity=4)

        # Explicit variant conflicting with checkpoint header rejected
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p4b = _write_safetensors_header(d / "kandinsky_imagesr_2_base_4b.safetensors", _imagesr_4b_header())
            p2b = _write_safetensors_header(d / "kandinsky_imagesr_2_flash_2b.safetensors", _imagesr_flash_header())
            with self.assertRaisesRegex(ValueError, "conflicts"):
                _ksr.validate_imagesr_dit_header(str(p4b), variant="flash_2b", manifest=mf)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                _ksr.validate_imagesr_dit_header(str(p2b), variant="base_4b", manifest=mf)
            self.assertEqual(_ksr.validate_imagesr_dit_header(str(p4b), variant="auto", manifest=mf), "base_4b")
            self.assertEqual(_ksr.validate_imagesr_dit_header(str(p2b), variant="auto", manifest=mf), "flash_2b")

            # Filename-only guessing removed: checkpoint named 'flash' lacking attention/bridge anchors & block count MUST fail
            p_no_anchor = _write_safetensors_header(
                d / "kandinsky_flash_2b_ambiguous.safetensors",
                {
                    "time_embed_table": [26, 1536],
                    "visual_embeddings.in_layer.weight": [1536, 64],
                    "out_layer.out_layer.weight": [64, 1536],
                },
            )
            with self.assertRaisesRegex(ValueError, "anchors|block count"):
                _ksr.validate_imagesr_dit_header(str(p_no_anchor), variant="auto", manifest=mf)

            # Structural anchor vs block count conflict rejected (Flash anchors + 50 blocks; Base anchors + 47 blocks)
            p_flash_50 = _write_safetensors_header(d / "flash_50.safetensors", _imagesr_flash_header(num_blocks=50))
            p_base_47 = _write_safetensors_header(d / "base_47.safetensors", _imagesr_4b_header(num_blocks=47))
            with self.assertRaisesRegex(ValueError, "block count"):
                _ksr.validate_imagesr_dit_header(str(p_flash_50), variant="auto", manifest=mf)
            with self.assertRaisesRegex(ValueError, "block count"):
                _ksr.validate_imagesr_dit_header(str(p_base_47), variant="auto", manifest=mf)

        # Empty-dim B/H/W==0 and NaN/Inf in RGBA alpha rejected before split
        for bad_shape in ((0, 16, 16, 3), (1, 0, 16, 4), (1, 16, 0, 4)):
            with self.assertRaises(ValueError):
                node.upscale(fake_pipe, torch.zeros(bad_shape), scale="x1", creativity=0)
        rgba_nan = torch.full((1, 16, 16, 4), 0.5)
        rgba_nan[0, 3, 4, 3] = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN|Inf|non-finite"):
            node.upscale(fake_pipe, rgba_nan, scale="x1", creativity=0)
        rgba_inf = torch.full((1, 16, 16, 4), 0.5)
        rgba_inf[0, 1, 2, 3] = float("inf")
        with self.assertRaisesRegex(ValueError, "NaN|Inf|non-finite"):
            node.upscale(fake_pipe, rgba_inf, scale="x1", creativity=0)

    def test_c03_and_c04_imagesr_4b_flow_math_shift0_mutation_batch_seams_rgba(self):
        mf = _ksr._imagesr_manifest()
        vcfg = mf["vsr_config"]
        scale_f = float(vcfg["vae_scaling_factor"])
        shift_f = float(vcfg["vae_shift_factor"])
        self.assertAlmostEqual(scale_f, 0.3611, places=6)
        self.assertAlmostEqual(shift_f, 0.0, places=12)

        # Deterministic analytical runner verifying exact 1-step Flow & B==1 splitting
        recorded_dit_batches = []
        recorded_t = []
        const_v = 0.25

        def _make_runner():
            def _runner(op, tensor, **kwargs):
                if op == "encode":
                    b, _c, t, h, w = tensor.shape
                    # Downscale 8x spatially, replicate to 16ch
                    small = F.interpolate(tensor[:, :, 0], size=(h // 8, w // 8), mode="area")
                    mean_c = small.mean(dim=1, keepdim=True)
                    return mean_c.repeat(1, 16, 1, 1).unsqueeze(2)
                if op == "dit_step":
                    recorded_dit_batches.append(int(tensor.shape[0]))
                    recorded_t.append(float(kwargs["sigma"]))
                    return torch.full_like(tensor, const_v)
                if op == "decode":
                    b, _c, _t, h_l, w_l = tensor.shape
                    up = F.interpolate(tensor[:, :1, 0], size=(h_l * 8, w_l * 8), mode="nearest")
                    return up.repeat(1, 3, 1, 1).unsqueeze(2)
                raise AssertionError(op)
            return _runner

        node = _ksr.QuantFuncKandinskyImageSRUpscale()
        pipe = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf, "_runner": _make_runner()}

        # B=2 RGBA input (512x512 with tile_size=256 -> 2x2 tiles per sample = 8 B==1 DiT calls), tile_overlap=0
        img_rgba = torch.empty((2, 512, 512, 4), dtype=torch.float32)
        img_rgba[0, :, :, :3] = 0.70
        img_rgba[0, :, :, 3] = 0.25
        img_rgba[1, :, :, :3] = 0.80
        img_rgba[1, :, :, 3] = 0.90

        _, t_expected = _ksr.resolve_imagesr_timestep("x1", creativity=4, manifest=mf)
        (out,) = node.upscale(
            pipe,
            img_rgba,
            scale="x1",
            creativity=4,
            tile_size=256,
            tile_overlap=0,
            color_correction="none",
        )
        self.assertEqual(tuple(out.shape), (2, 512, 512, 4))
        # Every DiT call received B==1
        self.assertTrue(len(recorded_dit_batches) >= 8 and all(b == 1 for b in recorded_dit_batches))
        self.assertTrue(all(abs(tv - t_expected) < 1e-12 for tv in recorded_t))
        # Exact analytical output: z_lq = (x - 0)*0.3611, z_hr = z_lq - t*v, out = z_hr/0.3611 + 0 = x - t*v/0.3611
        exp0 = max(0.0, min(1.0, 0.70 - t_expected * const_v / scale_f))
        exp1 = max(0.0, min(1.0, 0.80 - t_expected * const_v / scale_f))
        self.assertLess(float((out[0, :, :, :3] - exp0).abs().max().item()), 1e-5)
        self.assertLess(float((out[1, :, :, :3] - exp1).abs().max().item()), 1e-5)
        # Zero black seams even with tile_overlap=0 across 2x2 tiles
        self.assertGreater(float(out[0, :, :, :3].min().item()), exp0 - 1e-4)
        # RGBA alpha preserved exactly
        self.assertLess(float((out[0, :, :, 3] - 0.25).abs().max().item()), 1e-5)
        self.assertLess(float((out[1, :, :, 3] - 0.90).abs().max().item()), 1e-5)

        # Native C-API flag audit: APPLY_LATENT_NORM == 0 and APPLY_LATENT_DENORM == 0
        mock_lib = _make_mock_native_lib()
        native_pipe = {
            "family": "kandinsky_imagesr",
            "variant": "base_4b",
            "manifest": mf,
            "_lib": mock_lib,
            "_xfm_ctx": ctypes.c_void_p(777),
            "_vae_ctx": ctypes.c_void_p(888),
            "primary_device_id": 0,
            "vae_device_id": 0,
        }
        (nat_out,) = node.upscale(
            native_pipe,
            torch.full((1, 16, 16, 3), 0.6),
            scale="x1",
            creativity=2,
            tile_size=256,
            tile_overlap=0,
            color_correction="none",
        )
        self.assertEqual(tuple(nat_out.shape), (1, 16, 16, 3))
        self.assertTrue(mock_lib._state["vae_encodes"] and mock_lib._state["vae_decodes"])
        for enc in mock_lib._state["vae_encodes"]:
            self.assertEqual(enc["flags"] & int(_qfe._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM), 0)
        for dec in mock_lib._state["vae_decodes"]:
            self.assertEqual(dec["flags"] & int(qf_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM), 0)

        # C04 Mutation M-SHIFT: mutating vae_shift_factor 0.0 -> 0.1159 shifts latent by 0.1159 * 0.3611
        # and breaks exact C03 assertion when shift leaks into DiT latent or output.
        mut_mf = copy.deepcopy(mf)
        mut_mf["vsr_config"]["vae_shift_factor"] = 0.1159
        captured_z_clean = []
        captured_z_mut = []

        def _capture_runner(bucket):
            def _r(op, tensor, **kwargs):
                if op == "encode":
                    return torch.full((1, 16, 1, tensor.shape[3] // 8, tensor.shape[4] // 8), 0.70)
                if op == "dit_step":
                    bucket.append(tensor.clone())
                    # Linear-in-z velocity so shift bias propagates visibly to decoded RGB
                    return tensor
                if op == "decode":
                    return tensor[:, :3].repeat_interleave(8, dim=3).repeat_interleave(8, dim=4)
                raise AssertionError(op)
            return _r

        clean_pipe = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf, "_runner": _capture_runner(captured_z_clean)}
        mut_pipe = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mut_mf, "_runner": _capture_runner(captured_z_mut)}
        one_img = torch.full((1, 16, 16, 3), 0.70)
        (out_clean,) = node.upscale(clean_pipe, one_img, scale="x4", creativity=8, tile_size=256, tile_overlap=0, color_correction="none")
        (out_mut,) = node.upscale(mut_pipe, one_img, scale="x4", creativity=8, tile_size=256, tile_overlap=0, color_correction="none")
        lat_delta = float((captured_z_clean[0] - captured_z_mut[0]).abs().max().item())
        self.assertAlmostEqual(lat_delta, 0.1159 * 0.3611, places=5)
        px_delta = float((out_mut - out_clean).abs().max().item())
        self.assertGreater(px_delta, 0.03, f"M-SHIFT mutation must cause visible output drift >0.03, got {px_delta}")

        # Base 4B color_correction="auto" -> "none" (0 calls to color_fix) + explicit lab/oklab/adain
        with mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", wraps=qf_vsr_common.apply_vsr_color_fix_streaming) as spy_cf:
            (out_auto_4b,) = node.upscale(pipe, torch.full((1, 16, 16, 3), 0.7), scale="x1", creativity=4, tile_size=256, tile_overlap=0, color_correction="auto")
            self.assertEqual(tuple(out_auto_4b.shape), (1, 16, 16, 3))
            self.assertEqual(spy_cf.call_count, 0, "Base 4B color_correction='auto' must resolve to 'none'")
        for cc_mode in ("lab", "oklab", "adain"):
            (out_cc,) = node.upscale(pipe, torch.rand((1, 16, 16, 3)), scale="x1", creativity=4, tile_size=256, tile_overlap=0, color_correction=cc_mode)
            self.assertEqual(tuple(out_cc.shape), (1, 16, 16, 3))
            self.assertTrue(bool(torch.isfinite(out_cc).all().item()))

        # Small non-zero tile_overlap=16 on Base 4B (3072/1536/ov16, 4080/2048/ov16, 8176/4096/ov16):
        # zero black dots at 2D tile seam crossings (max_err < 1e-5 on constant 0.8 input)
        def _const08_runner(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 16, 1, tensor.shape[3] // 8, tensor.shape[4] // 8), 0.8)
            if op == "dit_step":
                return torch.zeros_like(tensor)
            if op == "decode":
                return torch.full((1, 3, 1, tensor.shape[3] * 8, tensor.shape[4] * 8), 0.8)
            raise AssertionError(op)

        const_pipe_4b = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf, "_runner": _const08_runner}
        for sz, ts, ov in ((3072, 1536, 16), (4080, 2048, 16), (8176, 4096, 16)):
            (out_ov,) = node.upscale(
                const_pipe_4b,
                torch.full((1, sz, sz, 3), 0.8),
                scale="x1",
                creativity=4,
                tile_size=ts,
                tile_overlap=ov,
                color_correction="none",
            )
            self.assertLess(
                float((out_ov - 0.8).abs().max().item()),
                1e-5,
                f"Base 4B {sz}/{ts}/ov{ov} black-dot seam regression",
            )
            del out_ov

    def test_c05_flash_2b_shared_latent_and_wavelet_strict_dilations_two_layer(self):
        mf = _ksr._imagesr_manifest()
        # 1) Flash 2B shared latent: pads to >=496 (16-aligned), tiles VAE, invokes DiT ONCE per sample even for B=2
        dit_shapes = []
        enc_shapes = []
        dec_shapes = []

        def _flash_runner(op, tensor, **kwargs):
            if op == "encode":
                enc_shapes.append(tuple(tensor.shape))
                return torch.full((1, 16, 1, tensor.shape[3] // 8, tensor.shape[4] // 8), 0.4)
            if op == "dit_step":
                dit_shapes.append(tuple(tensor.shape))
                return torch.zeros_like(tensor)
            if op == "decode":
                dec_shapes.append(tuple(tensor.shape))
                return torch.full((1, 3, 1, tensor.shape[3] * 8, tensor.shape[4] * 8), 0.4)
            raise AssertionError(op)

        node = _ksr.QuantFuncKandinskyImageSRUpscale()
        flash_pipe = {"family": "kandinsky_imagesr", "variant": "flash_2b", "manifest": mf, "_runner": _flash_runner}
        inp = torch.full((2, 64, 64, 3), 0.4)
        (out,) = node.upscale(
            flash_pipe,
            inp,
            scale="x1",
            creativity=4,
            tile_size=256,
            tile_overlap=32,
            color_correction="none",
        )
        self.assertEqual(tuple(out.shape), (2, 64, 64, 3))
        # Padded side >= 496 -> 496/8 = 62 latent side; exactly 2 DiT calls total (1 per batch item)
        self.assertEqual(len(dit_shapes), 2)
        self.assertEqual(dit_shapes[0], (1, 16, 1, 62, 62))
        self.assertEqual(dit_shapes[1], (1, 16, 1, 62, 62))
        # Tiled encode & decode ran > 1 tile per sample
        self.assertGreater(len(enc_shapes), 2)
        self.assertGreater(len(dec_shapes), 2)

        # Flash 2B color_correction="auto" -> "wavelet" with strict_dilations=True
        with mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", wraps=qf_vsr_common.apply_vsr_color_fix_streaming) as spy_cf:
            (out_auto_fl,) = node.upscale(flash_pipe, torch.full((1, 64, 64, 3), 0.4), scale="x1", creativity=4, tile_size=256, tile_overlap=32, color_correction="auto")
            self.assertEqual(tuple(out_auto_fl.shape), (1, 64, 64, 3))
            self.assertEqual(spy_cf.call_count, 1)
            self.assertEqual(spy_cf.call_args.kwargs.get("mode"), "wavelet")
            self.assertIs(spy_cf.call_args.kwargs.get("strict_dilations"), True)

        # Flash 2B small non-zero tile_overlap=16 (8176/4096/ov16): constant 0.8 intersection max_err < 1e-5
        def _const08_flash(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 16, 1, tensor.shape[3] // 8, tensor.shape[4] // 8), 0.8)
            if op == "dit_step":
                return torch.zeros_like(tensor)
            if op == "decode":
                return torch.full((1, 3, 1, tensor.shape[3] * 8, tensor.shape[4] * 8), 0.8)
            raise AssertionError(op)

        const_pipe_fl = {"family": "kandinsky_imagesr", "variant": "flash_2b", "manifest": mf, "_runner": _const08_flash}
        (out_fl_ov,) = node.upscale(
            const_pipe_fl,
            torch.full((1, 8176, 8176, 3), 0.8),
            scale="x1",
            creativity=4,
            tile_size=4096,
            tile_overlap=16,
            color_correction="none",
        )
        self.assertLess(
            float((out_fl_ov - 0.8).abs().max().item()),
            1e-5,
            "Flash 2B 8176/4096/ov16 black-dot seam regression",
        )
        del out_fl_ov

        # Flash 2B cross-device safety: CPU input (padded.device==cpu) + velocity returned on a DIFFERENT device (meta)
        # MUST NOT crash on `z_lq - t * v_pred` (previously threw RuntimeError: Expected all tensors on same device!)
        seen_decode_devs = []

        def _xdev_flash_runner(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 16, 1, tensor.shape[3] // 8, tensor.shape[4] // 8), 0.4, device="cpu")
            if op == "dit_step":
                # Return velocity on distinct 'meta' device (raw cpu - meta raises RuntimeError!)
                return torch.empty_like(tensor, device="meta")
            if op == "decode":
                seen_decode_devs.append(str(tensor.device))
                return torch.full((1, 3, 1, tensor.shape[3] * 8, tensor.shape[4] * 8), 0.4, device="cpu")
            raise AssertionError(op)

        xdev_pipe = {"family": "kandinsky_imagesr", "variant": "flash_2b", "manifest": mf, "_runner": _xdev_flash_runner}
        (out_xdev,) = node.upscale(
            xdev_pipe,
            torch.full((1, 64, 64, 3), 0.4, device="cpu"),
            scale="x1",
            creativity=4,
            tile_size=256,
            tile_overlap=32,
            color_correction="none",
        )
        self.assertEqual(tuple(out_xdev.shape), (1, 64, 64, 3))
        self.assertTrue(seen_decode_devs and all(dv == "meta" for dv in seen_decode_devs))
        # Verify mutation guard: raw subtraction without .to(device=v_pred.device) DOES crash!
        with self.assertRaises(RuntimeError):
            _ = torch.zeros((1, 16, 1, 2, 2), device="cpu") - torch.empty((1, 16, 1, 2, 2), device="meta")

        # 2) Wavelet strict_dilations=True Layer 1: exact formula parity vs MIT fast.py across 16x64, 64x64, 256x256
        gen = torch.Generator().manual_seed(1234)
        for h, w in ((16, 64), (64, 64), (256, 256)):
            src = torch.rand((1, h, w, 3), generator=gen)
            ref = torch.rand((1, h, w, 3), generator=gen)
            got = _color_fix.apply_vsr_color_fix_streaming(
                src,
                ref,
                mode="wavelet",
                wavelet_levels=5,
                strict_dilations=True,
                torch_mod=torch,
            )
            want = _mit_reference_wavelet_reconstruct(
                src.permute(0, 3, 1, 2),
                ref.permute(0, 3, 1, 2),
                levels=5,
            ).permute(0, 2, 3, 1).clamp(0.0, 1.0)
            self.assertLessEqual(
                float((got - want).abs().max().item()),
                1e-6,
                f"strict_dilations=True parity failed at {h}x{w}",
            )

        # 3) Wavelet strict_dilations=True Layer 2: CPU mock dispatch (<128 -> 0 native calls, >=128 -> native call)
        mock_lib_small = _make_mock_native_lib()
        _color_fix.apply_vsr_color_fix_streaming(
            torch.rand((1, 64, 128, 3)),
            torch.rand((1, 64, 128, 3)),
            mode="wavelet",
            wavelet_levels=5,
            lib=mock_lib_small,
            strict_dilations=True,
            torch_mod=torch,
        )
        self.assertEqual(len(mock_lib_small._state["color_fix_calls"]), 0, "<128 must bypass native C-API")

        mock_lib_large = _make_mock_native_lib()
        _color_fix.apply_vsr_color_fix_streaming(
            torch.rand((1, 128, 128, 3)),
            torch.rand((1, 128, 128, 3)),
            mode="wavelet",
            wavelet_levels=5,
            lib=mock_lib_large,
            strict_dilations=True,
            torch_mod=torch,
        )
        self.assertEqual(len(mock_lib_large._state["color_fix_calls"]), 1, ">=128 must dispatch to native qf_vsr_color_fix")

        # 4) Default strict_dilations=False keeps legacy clamped dilation behavior bit-exact
        small_src = torch.rand((1, 12, 12, 3), generator=torch.Generator().manual_seed(7))
        small_ref = torch.rand((1, 12, 12, 3), generator=torch.Generator().manual_seed(8))
        out_default = _color_fix.apply_vsr_color_fix_streaming(small_src, small_ref, mode="wavelet", wavelet_levels=5, torch_mod=torch)
        out_explicit_false = _color_fix.apply_vsr_color_fix_streaming(
            small_src, small_ref, mode="wavelet", wavelet_levels=5, strict_dilations=False, torch_mod=torch
        )
        self.assertTrue(torch.equal(out_default, out_explicit_false))

    def test_c06_mutation_wavelet_clamp_and_box_blur_killed_on_16x64(self):
        # Smooth low-frequency gradient across H=16, W=64 where radius=16 > H-1=15
        y = torch.linspace(0.0, 1.0, 16).view(1, 1, 16, 1).expand(1, 3, 16, 64)
        x = torch.linspace(0.0, 1.0, 64).view(1, 1, 1, 64).expand(1, 3, 16, 64)
        src_nchw = (0.3 * y + 0.5 * x).clamp(0.0, 1.0)
        ref_nchw = (0.8 * y + 0.1 * x).clamp(0.0, 1.0)

        strict_out = _color_fix.apply_vsr_color_fix_streaming(
            src_nchw.permute(0, 2, 3, 1),
            ref_nchw.permute(0, 2, 3, 1),
            mode="wavelet",
            wavelet_levels=5,
            strict_dilations=True,
            torch_mod=torch,
        )
        # Mutation 1: restoring radius clamp (strict_dilations=False -> r clamped to min(16, 15)=15)
        clamped_out = _color_fix.apply_vsr_color_fix_streaming(
            src_nchw.permute(0, 2, 3, 1),
            ref_nchw.permute(0, 2, 3, 1),
            mode="wavelet",
            wavelet_levels=5,
            strict_dilations=False,
            torch_mod=torch,
        )
        clamp_diff = float((strict_out - clamped_out).abs().max().item())
        self.assertGreater(clamp_diff, 1e-3, f"M-WAVELET clamp mutation must differ >1e-3 on 16x64, got {clamp_diff}")

        # Mutation 2: replacing binomial blur with simple 3x3 box blur
        def _box_blur(img_t: torch.Tensor, r: int) -> torch.Tensor:
            k = torch.full((3, 1, 3, 3), 1.0 / 9.0, dtype=img_t.dtype)
            return F.conv2d(F.pad(img_t, (r, r, r, r), mode="replicate"), k, dilation=r, groups=3)

        src_h = torch.zeros_like(src_nchw)
        src_l = src_nchw.clone()
        ref_l = ref_nchw.clone()
        for i in range(5):
            r = 2**i
            bs = _box_blur(src_l, r)
            src_h = src_h + (src_l - bs)
            src_l = bs
            ref_l = _box_blur(ref_l, r)
        box_out = (src_h + ref_l).permute(0, 2, 3, 1).clamp(0.0, 1.0)
        box_diff = float((strict_out - box_out).abs().max().item())
        self.assertGreater(box_diff, 1e-2, f"M-WAVELET box-blur mutation must differ >1e-2 on 16x64, got {box_diff}")


class TestKandinskySecurityAndLoaders(_CpuIsolatedTestCase):
    """C07: Security guards, O_NOFOLLOW symlinks, companion JSON limits, wrong VAEs, ABI version, LU shape guards."""

    def test_c07_security_header_symlink_companion_vae_version_and_lu_guards(self):
        img_mf = _ksr._imagesr_manifest()
        vsr_mf = _ksr._vsr_manifest()

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1) Empty safetensors header (keys==[]) rejected
            empty_st = _write_safetensors_header(d / "empty.safetensors", {})
            with self.assertRaisesRegex(ValueError, "zero tensors"):
                _ksr.validate_imagesr_dit_header(str(empty_st), manifest=img_mf)
            with self.assertRaisesRegex(ValueError, "zero tensors"):
                _ksr.validate_vsr_dit_header(str(empty_st), manifest=vsr_mf)

            # 1b) Oversized (>128 MiB) safetensors header rejected fail-closed
            huge_hdr = d / "huge_header.safetensors"
            with open(huge_hdr, "wb") as fh:
                fh.write(struct.pack("<Q", 128 * 1024 * 1024 + 1))
                fh.write(b"{}")
            with self.assertRaises(ValueError):
                _ksr.validate_imagesr_dit_header(str(huge_hdr), manifest=img_mf)

            # 2) Symlinked safetensors rejected via O_NOFOLLOW
            real_dit = _write_safetensors_header(d / "real_dit.safetensors", _imagesr_4b_header())
            sym_dit = d / "sym_dit.safetensors"
            os.symlink(real_dit, sym_dit)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                _ksr.validate_imagesr_dit_header(str(sym_dit), manifest=img_mf)

            # 3) Companion scheduler_config.json security: NaN, Infinity, >64 KiB, file symlink, AND scheduler/ dir symlink
            vsr_dit = _write_safetensors_header(d / "vsr_dir" / "kandinsky_6_vsr_2.safetensors", _vsr_distilled_header())
            sched_p = vsr_dit.parent / "scheduler_config.json"

            sched_p.write_text('{"shift": NaN}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-standard JSON constant|Non-finite"):
                _ksr.load_companion_scheduler_config(str(vsr_dit), manifest=vsr_mf)

            sched_p.write_text('{"shift": Infinity}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-standard JSON constant|Non-finite"):
                _ksr.load_companion_scheduler_config(str(vsr_dit), manifest=vsr_mf)

            sched_p.write_text(" " * 70000 + "{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                _ksr.load_companion_scheduler_config(str(vsr_dit), manifest=vsr_mf)

            sched_p.unlink()
            real_sched = d / "target_sched.json"
            real_sched.write_text('{"shift": 3.5}', encoding="utf-8")
            os.symlink(real_sched, sched_p)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                _ksr.load_companion_scheduler_config(str(vsr_dit), manifest=vsr_mf)
            sched_p.unlink()

            # Symlinked scheduler/ parent directory rejected (prevents dir-symlink bypass)
            ext_sched_dir = d / "ext_sched_dir"
            ext_sched_dir.mkdir()
            (ext_sched_dir / "scheduler_config.json").write_text('{"shift": 3.5}', encoding="utf-8")
            sym_sched_dir = vsr_dit.parent / "scheduler"
            os.symlink(ext_sched_dir, sym_sched_dir)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                _ksr.load_companion_scheduler_config(str(vsr_dit), manifest=vsr_mf)
            sym_sched_dir.unlink()

            # 4) Wrong VAEs rejected on isolated channel-count mismatch (all required keys present!)
            flux2_vae = _write_safetensors_header(
                d / "flux2_32ch.safetensors",
                {
                    "encoder.conv_in.weight": [128, 3, 3, 3],
                    "decoder.conv_in.weight": [512, 32, 3, 3],
                    "encoder.conv_out.weight": [64, 512, 3, 3],
                },
            )
            sdxl_vae = _write_safetensors_header(
                d / "sdxl_4ch.safetensors",
                {
                    "encoder.conv_in.weight": [128, 3, 3, 3],
                    "decoder.conv_in.weight": [512, 4, 3, 3],
                },
            )
            kvae3_128 = _write_safetensors_header(
                d / "kvae3_128ch.safetensors",
                {
                    "encoder.conv_in.conv.weight": [128, 3, 3, 3, 3],
                    "decoder.conv_in.conv.weight": [512, 128, 3, 3, 3],
                    "decoder.up.0.block.0.norm1.conv_y.conv.weight": [512, 128, 1, 1, 1],
                    "decoder.up.0.block.0.norm1.conv_b.conv.weight": [512, 128, 1, 1, 1],
                },
            )
            with self.assertRaisesRegex(ValueError, "channels=32"):
                _ksr.validate_flux1_vae_header(str(flux2_vae), manifest=img_mf)
            with self.assertRaisesRegex(ValueError, "channels=4"):
                _ksr.validate_flux1_vae_header(str(sdxl_vae), manifest=img_mf)
            with self.assertRaisesRegex(ValueError, "channels=128"):
                _ksr.validate_kvae3d_header(str(kvae3_128), manifest=vsr_mf)

            # 4b) _has_key_hint strict dot-boundary match: 'decoder.group.5.weight' MUST NOT match 'up.5.',
            #     while 'decoder.up.5.block.0.weight' MUST match 'up.5.'!
            self.assertFalse(_ksr._has_key_hint(["decoder.group.5.weight"], "up.5."))
            self.assertTrue(_ksr._has_key_hint(["decoder.up.5.block.0.weight"], "up.5."))
            kvae_with_group5 = _kvae3d_header()
            kvae_with_group5["decoder.group.5.weight"] = [64, 64, 1, 1, 1]
            kvae_ok_p = _write_safetensors_header(d / "kvae_group5_ok.safetensors", kvae_with_group5)
            _ksr.validate_kvae3d_header(str(kvae_ok_p), manifest=vsr_mf)

            # 4c) validate_kandinsky_lu_header rejects wrong input_channels (16 != 64)
            lu_bad_ch = _write_safetensors_header(
                d / "lu_bad_ch.safetensors",
                {"_models.0.input_proj.0.weight": [256, 16, 3, 3, 3]},
            )
            with self.assertRaisesRegex(ValueError, "input channels=16"):
                _ksr.validate_kandinsky_lu_header(str(lu_bad_ch), manifest=vsr_mf)

            # 4d) validate_vsr_dit_header enforces strict 2D visual_embeddings.in_layer.weight (rejects 1D & 3D!)
            for bad_in_shape in ([1792], [1792, 1, 1], [1792, 64]):
                bad_in_hdr = _vsr_distilled_header()
                bad_in_hdr["visual_embeddings.in_layer.weight"] = bad_in_shape
                p_bad_in = _write_safetensors_header(d / f"bad_in_{len(bad_in_shape)}_{bad_in_shape[-1]}.safetensors", bad_in_hdr)
                with self.assertRaisesRegex(ValueError, "2D"):
                    _ksr.validate_vsr_dit_header(str(p_bad_in), manifest=vsr_mf)

            # 4e) Companion scheduler_config.json strict bounds + drops dead n_grid/num_train_timesteps
            for bad_sched_json in (
                '{"eps": 1.0}',
                '{"eps": 1.5}',
                '{"eps": 0.0}',
                '{"nfe": 17}',
                '{"nfe": 0}',
                '{"num_policy_substeps": 4097}',
                '{"final_step_size_scale": 1.5}',
            ):
                sched_p.write_text(bad_sched_json, encoding="utf-8")
                with self.assertRaises(ValueError):
                    _ksr.load_companion_scheduler_config(str(vsr_dit), manifest=vsr_mf)
            sched_p.write_text('{"shift": 3.5, "nfe": 4, "n_grid": 99, "num_train_timesteps": 1000}', encoding="utf-8")
            parsed_sched = _ksr.load_companion_scheduler_config(str(vsr_dit), manifest=vsr_mf)
            self.assertNotIn("n_grid", parsed_sched)
            self.assertNotIn("num_train_timesteps", parsed_sched)

            # Teacher checkpoint companion scheduler_config.json accepts nfe in [2, 50] (incl. 17, 32, 50) & rejects 1/51!
            teacher_dir = d / "vsr_teacher_dir"
            teacher_dit = _write_safetensors_header(
                teacher_dir / "kandinsky_6_vsr_2_teacher.safetensors", _vsr_teacher_header()
            )
            kvae_t = _write_safetensors_header(d / "kvae_teacher.safetensors", _kvae3d_header())
            fp_t = _make_fake_folder_paths({"vsr_t.safetensors": teacher_dit, "kvae_t.safetensors": kvae_t})
            t_sched = teacher_dir / "scheduler_config.json"
            for ok_nfe in (2, 16, 17, 32, 50):
                t_sched.write_text(json.dumps({"shift": 3.5, "nfe": ok_nfe}), encoding="utf-8")
                (t_pipe,) = _ksr.QuantFuncKandinskyVideoSRLoader().load(
                    "vsr_t.safetensors", "kvae_t.safetensors", _folder_paths=fp_t, _runner=lambda *a, **k: None,
                )
                self.assertEqual(t_pipe["sampling_settings"]["nfe"], ok_nfe)
            for bad_t_nfe in (1, 51):
                t_sched.write_text(json.dumps({"shift": 3.5, "nfe": bad_t_nfe}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    _ksr.QuantFuncKandinskyVideoSRLoader().load(
                        "vsr_t.safetensors", "kvae_t.safetensors", _folder_paths=fp_t, _runner=lambda *a, **k: None,
                    )
            t_sched.unlink()

            # Exact Fraction FPS boundary check MUST NOT silently accept Fraction(240) + 1e-18 or 1 - 1e-18!
            from fractions import Fraction as _Frac  # noqa: PLC0415
            import torch as _t_fps  # noqa: PLC0415
            dummy_frames = _t_fps.zeros((4, 8, 8, 3), dtype=_t_fps.float32)
            for bad_frac in (_Frac(240) + _Frac(1, 10**18), _Frac(1) - _Frac(1, 10**18)):
                with self.assertRaises(ValueError):
                    _ksr.downsample_video_fps_rational(dummy_frames, bad_frac, manifest=vsr_mf, torch_mod=_t_fps)
            _, _, ok_fps_hi, _ = _ksr.downsample_video_fps_rational(
                dummy_frames, _Frac(240, 1), manifest=vsr_mf, torch_mod=_t_fps
            )
            self.assertEqual(ok_fps_hi, _Frac(24, 1))

            # Distilled checkpoint strictly locks trained nfe=2 even when companion JSON says nfe=4 or nfe=1!
            kvae_lock = _write_safetensors_header(d / "kvae_lock.safetensors", _kvae3d_header())
            fp_lock = _make_fake_folder_paths({"vsr_d.safetensors": vsr_dit, "kvae_l.safetensors": kvae_lock})
            for bad_nfe in (4, 1):
                sched_p.write_text(json.dumps({"shift": 3.5, "nfe": bad_nfe}), encoding="utf-8")
                with self.assertLogs(_ksr._log.name, level=logging.WARNING):
                    (locked_b,) = _ksr.QuantFuncKandinskyVideoSRLoader().load(
                        "vsr_d.safetensors", "kvae_l.safetensors", _folder_paths=fp_lock, _runner=lambda *a, **k: None,
                    )
                self.assertEqual(locked_b["sampling_settings"]["nfe"], 2)
            sched_p.unlink()

            # 4f) build_piflow_schedule strict parameter validation (ValueError, NEVER ZeroDivisionError)
            for bad_kw in (
                {"nfe": 0, "shift": 5.0, "final_step_size_scale": 0.5, "eps": 1e-6},
                {"nfe": 17, "shift": 5.0, "final_step_size_scale": 0.5, "eps": 1e-6},
                {"nfe": 2, "shift": 0.0, "final_step_size_scale": 0.5, "eps": 1e-6},
                {"nfe": 2, "shift": 5.0, "final_step_size_scale": 0.0, "eps": 1e-6},
                {"nfe": 2, "shift": 5.0, "final_step_size_scale": 1.5, "eps": 1e-6},
                {"nfe": 2, "shift": 5.0, "final_step_size_scale": 0.5, "eps": 1.0},
                {"nfe": 2, "shift": 5.0, "final_step_size_scale": 0.5, "eps": 0.0},
            ):
                with self.assertRaises(ValueError):
                    _ksr.build_piflow_schedule(**bad_kw)

            # 5) Cross-family weights rejected
            with self.assertRaises(ValueError):
                _ksr.validate_imagesr_dit_header(str(vsr_dit), manifest=img_mf)
            with self.assertRaises(ValueError):
                _ksr.validate_vsr_dit_header(str(real_dit), manifest=vsr_mf)

            # 6) Engine 0.0.30 rejected by BOTH ImageSRLoader AND VideoSRLoader (0 handle leak)
            old_lib = _make_mock_native_lib(version=(0, 0, 30))
            with self.assertRaisesRegex(RuntimeError, "0\\.0\\.31"):
                _vabi.assert_kandinsky_sr_engine_version(old_lib)
            flux1_vae = _write_safetensors_header(d / "flux1_vae.safetensors", _flux1_vae_header())
            kvae_ok = _write_safetensors_header(d / "kvae_ok.safetensors", _kvae3d_header())
            fp_old = _make_fake_folder_paths({
                "kandinsky_imagesr_2_base_4b.safetensors": real_dit,
                "flux1_vae.safetensors": flux1_vae,
                "kandinsky_6_vsr_2.safetensors": vsr_dit,
                "kvae_ok.safetensors": kvae_ok,
            })
            with self.assertRaisesRegex(RuntimeError, "0\\.0\\.31"):
                _ksr.QuantFuncKandinskyImageSRLoader().load(
                    "kandinsky_imagesr_2_base_4b.safetensors",
                    "flux1_vae.safetensors",
                    _folder_paths=fp_old,
                    _lib=old_lib,
                )
            with self.assertRaisesRegex(RuntimeError, "0\\.0\\.31"):
                _ksr.QuantFuncKandinskyVideoSRLoader().load(
                    "kandinsky_6_vsr_2.safetensors",
                    "kvae_ok.safetensors",
                    _folder_paths=fp_old,
                    _lib=old_lib,
                )
            self.assertEqual(old_lib._state["xfm_creates"], [])
            self.assertEqual(old_lib._state["vae_creates"], [])

            # 7) Wrong-family imagesr_pipe passed to VSR Upscale rejected
            with self.assertRaisesRegex(ValueError, "kandinsky_vsr"):
                _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                    {"family": "kandinsky_imagesr"},
                    torch.zeros((1, 16, 16, 3)),
                )

            # 8) Single-branch LU missing requested 4x, wrong target_latent_t/h/w, and small out_buffer
            lu2x = _write_safetensors_header(d / "lu_2x.safetensors", _lu_2x_only_header())
            scales_2x = _ksr.validate_kandinsky_lu_header(str(lu2x), manifest=vsr_mf)
            self.assertEqual(scales_2x, frozenset({2}))
            lib31 = _make_mock_native_lib()
            lat = torch.zeros((1, 64, 2, 4, 4), dtype=torch.float32)
            lu_cfg = _ksr.build_lu_create_config(offload_mode="auto", vram_budget_mb=0)

            with self.assertRaisesRegex(ValueError, "4x"):
                _ksr.run_kandinsky_latent_upscaler(
                    lib31,
                    lu_path=str(lu2x),
                    available_scales=scales_2x,
                    latent_tile=lat,
                    tiling_scale=4,
                    target_latent_t=2,
                    target_latent_h=16,
                    target_latent_w=16,
                    device_id=0,
                    lu_create_config=lu_cfg,
                )
            with self.assertRaisesRegex(ValueError, "target_latent_t"):
                _ksr.run_kandinsky_latent_upscaler(
                    lib31,
                    lu_path=str(lu2x),
                    available_scales=scales_2x,
                    latent_tile=lat,
                    tiling_scale=2,
                    target_latent_t=3,
                    target_latent_h=8,
                    target_latent_w=8,
                    device_id=0,
                    lu_create_config=lu_cfg,
                )
            with self.assertRaisesRegex(ValueError, "target"):
                _ksr.run_kandinsky_latent_upscaler(
                    lib31,
                    lu_path=str(lu2x),
                    available_scales=scales_2x,
                    latent_tile=lat,
                    tiling_scale=2,
                    target_latent_t=2,
                    target_latent_h=10,
                    target_latent_w=8,
                    device_id=0,
                    lu_create_config=lu_cfg,
                )
            # out_buffer strict validation: wrong shape, non-contiguous, wrong dtype, non-tensor all rejected
            for bad_buf, pat in (
                (torch.zeros((1, 64, 2, 4, 4), dtype=torch.float32), "shape"),
                (torch.zeros((1, 64, 2, 4, 16), dtype=torch.float32), "shape"),  # same byte size, wrong dims!
                (torch.zeros((1, 64, 2, 8, 8), dtype=torch.float32).transpose(-1, -2), "contiguous"),
                (torch.zeros((1, 64, 2, 8, 8), dtype=torch.float16), "dtype"),
                ("not-a-tensor", "torch.Tensor"),
            ):
                with self.subTest(out_buffer_case=pat), self.assertRaisesRegex(ValueError, pat):
                    _ksr.run_kandinsky_latent_upscaler(
                        lib31,
                        lu_path=str(lu2x),
                        available_scales=scales_2x,
                        latent_tile=lat,
                        tiling_scale=2,
                        target_latent_t=2,
                        target_latent_h=8,
                        target_latent_w=8,
                        device_id=0,
                        lu_create_config=lu_cfg,
                        out_buffer=bad_buf,
                    )
            # Zero handle created or leaked by rejected calls
            self.assertEqual(lib31._state["lu_creates"], [])


class TestKandinskyVSRMathAndPool(_CpuIsolatedTestCase):
    """C08-C13: PiFlow/DXPolicy, Teacher Euler, NativeUpscalerPool isolation/split-brain,
    Pixel Route, 2.25x target sizes, stitch_mode, temporal windows, rational FPS, audio."""

    def setUp(self):
        super().setUp()
        _ksr.clear_upscaler_cache()

    def tearDown(self):
        _ksr.clear_upscaler_cache()

    def test_c08_piflow_dxpolicy_nonconstant_grid_and_mutations(self):
        # Schedule check: shift=5.0, nfe=2, final_step_size_scale=0.5, eps=1e-6
        raw_t, segs, sigmas = _ksr.build_piflow_schedule(2, shift=5.0, final_step_size_scale=0.5, eps=1e-6)
        self.assertEqual(len(raw_t), 2)
        self.assertAlmostEqual(raw_t[0], 1.0, places=9)
        self.assertAlmostEqual(raw_t[1], 1.0 / 3.0, places=9)
        self.assertAlmostEqual(segs[0], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(segs[1], 1.0 / 3.0, places=9)
        self.assertAlmostEqual(sigmas[0], 1.0, places=9)
        self.assertAlmostEqual(sigmas[1], 5.0 / 7.0, places=9)

        # Non-constant n_grid=10 rollout: verify 85 + 43 substeps (round(128 * 2/3)=85, round(128 * 1/3)=43)
        self.assertEqual(round(128 * segs[0]), 85)
        self.assertEqual(round(128 * segs[1]), 43)

        g = torch.Generator().manual_seed(99)
        x0 = torch.randn((1, 64, 1, 2, 2), generator=g)
        # Non-constant grid across all 10 grid slices!
        grid = torch.stack([
            torch.sin(x0 * (0.25 * (k + 1))) + 0.1 * k for k in range(10)
        ], dim=1)  # [1, 10, 64, 1, 2, 2]

        # Compute exact step-by-step analytical rollout for segment 0 (85 substeps)
        policy = _ksr.DXPolicy(grid, x0, sigmas[0], segs[0], shift=5.0, eps=1e-6, torch_mod=torch)
        n_sub = 85
        sub_raw = torch.linspace(raw_t[0], raw_t[0] - segs[0], n_sub + 1, dtype=torch.float64)
        sub_sig = _ksr.shift_timesteps(sub_raw, 5.0)
        x_ref = x0.clone()
        for j in range(n_sub):
            s_cur = float(sub_sig[j].item())
            s_nxt = float(sub_sig[j + 1].item())
            x_ref = x_ref + policy.pi(x_ref, s_cur) * (s_nxt - s_cur)

        x_got, got_n_sub = _ksr.piflow_policy_rollout(
            x0,
            grid,
            raw_src=raw_t[0],
            segment=segs[0],
            sigma_src=sigmas[0],
            shift=5.0,
            eps=1e-6,
            num_policy_substeps=128,
            torch_mod=torch,
        )
        self.assertEqual(got_n_sub, 85)
        self.assertLess(float((x_got - x_ref).abs().max().item()), 1e-6)
        _, got_n_sub_1 = _ksr.piflow_policy_rollout(
            x0,
            grid,
            raw_src=raw_t[1],
            segment=segs[1],
            sigma_src=sigmas[1],
            shift=5.0,
            eps=1e-6,
            num_policy_substeps=128,
            torch_mod=torch,
        )
        self.assertEqual(got_n_sub_1, 43)

        # Mutation M-PIFLOW-SHIFT: wrong shift=3.5 or nfe=4 produces completely different schedule & rollout
        _, _, sigmas_35 = _ksr.build_piflow_schedule(2, shift=3.5, final_step_size_scale=0.5, eps=1e-6)
        self.assertGreater(abs(sigmas_35[1] - sigmas[1]), 0.05)
        x_mut_shift, _ = _ksr.piflow_policy_rollout(
            x0, grid, raw_src=raw_t[0], segment=segs[0], sigma_src=sigmas[0],
            shift=3.5, eps=1e-6, num_policy_substeps=128, torch_mod=torch,
        )
        self.assertGreater(float((x_mut_shift - x_ref).abs().max().item()), 1e-3)
        raw_4, _, _ = _ksr.build_piflow_schedule(4, shift=5.0, final_step_size_scale=0.5, eps=1e-6)
        self.assertNotEqual(len(raw_4), len(raw_t))

        # DDPM degraded_start: exact sqrt(1 - 0.7^2) vs M-DDPM mutations sqrt(1-s) and (1-s)
        z_lq = torch.full((1, 64, 1, 4, 4), 1.0)
        s = 0.7
        z_ddpm = _ksr.degraded_start_ddpm(z_lq, seed=42, lq_noise_scale=s, torch_mod=torch)
        gen = torch.Generator(device="cpu").manual_seed(42)
        eps_noise = torch.randn(z_lq.shape, generator=gen, dtype=torch.float32)
        exp_ddpm = math.sqrt(1.0 - s * s) * z_lq + s * eps_noise
        self.assertLess(float((z_ddpm - exp_ddpm).abs().max().item()), 1e-6)

        # M-DDPM mutations MUST turn RED (large delta)
        mut_sqrt_1ms = math.sqrt(1.0 - s) * z_lq + s * eps_noise
        mut_linear = (1.0 - s) * z_lq + s * eps_noise
        self.assertGreater(float((z_ddpm - mut_sqrt_1ms).abs().max().item()), 0.15)
        self.assertGreater(float((z_ddpm - mut_linear).abs().max().item()), 0.40)

        # Distilled checkpoint with steps=5 logs warning, locks 2 NFE, and unpacks non-constant 640ch = (1, 10, 64, T, H, W)
        mf = _ksr._vsr_manifest()
        seen_sigmas = []
        decoded_z = []

        # Build genuinely non-constant 640ch grid across all 10 grid slices and all 64 channels
        g_vals = torch.arange(1, 11, dtype=torch.float32).view(1, 10, 1, 1, 1, 1) * 0.25
        c_vals = torch.arange(1, 65, dtype=torch.float32).view(1, 1, 64, 1, 1, 1) * 0.01
        nonconst_grid_10x64 = g_vals + c_vals  # [1, 10, 64, 1, 1, 1] -> flat 640ch = grid*64 + c

        def _distilled_runner(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 64, 1, tensor.shape[3] // 16, tensor.shape[4] // 16), 0.5)
            if op == "dit_step":
                seen_sigmas.append(float(kwargs["sigma"]))
                b, c_in, t_l, h_l, w_l = tensor.shape
                self.assertEqual(c_in, 64)
                return nonconst_grid_10x64.expand(b, 10, 64, t_l, h_l, w_l).reshape(b, 640, t_l, h_l, w_l).clone()
            if op == "decode":
                decoded_z.append(tensor.clone())
                return torch.full((1, 3, 1, tensor.shape[3] * 16, tensor.shape[4] * 16), 0.5)
            raise AssertionError(op)

        pipe = {
            "family": "kandinsky_vsr",
            "manifest": mf,
            "_runner": _distilled_runner,
            "n_grid": 10,
            "out_channels": 640,
            "is_distilled": True,
            "sampling_settings": {
                "nfe": 2,
                "shift": 5.0,
                "eps": 1e-6,
                "final_step_size_scale": 0.5,
                "num_policy_substeps": 128,
                "euler_shift": 5.0,
            },
            "latent_upscaler_path": None,
            "available_lu_scales": frozenset(),
            "lu_create_config": {},
        }
        with self.assertLogs(_ksr._log.name, level=logging.WARNING) as cm:
            _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                pipe,
                torch.full((1, 16, 16, 3), 0.5),
                scale="2x",
                seed=42,
                steps=5,
            )
        self.assertTrue(any("distilled" in m.lower() or "locking" in m.lower() for m in cm.output))
        self.assertEqual(len(seen_sigmas), 2)
        self.assertAlmostEqual(seen_sigmas[0], 1.0, places=6)
        self.assertAlmostEqual(seen_sigmas[1], 5.0 / 7.0, places=6)

        # End-to-end assertion on upscale()'s decoded_z[0] (kills reshape transpose mutation at kandinsky_sr.py:1897!)
        self.assertEqual(len(decoded_z), 1)
        vae_scale = float(mf["vsr_config"]["vae_scaling_factor"])
        lq_noise_scale = float(mf["vsr_config"]["lq_noise_scale"])
        z_shape = tuple(int(d) for d in decoded_z[0].shape)
        _, _, t_l, h_l, w_l = z_shape
        flat_640_full = nonconst_grid_10x64.expand(1, 10, 64, t_l, h_l, w_l).reshape(1, 640, t_l, h_l, w_l)
        correct_unpack = flat_640_full.reshape(1, 10, 64, t_l, h_l, w_l)
        wrong_transpose = flat_640_full.reshape(1, 64, 10, t_l, h_l, w_l).transpose(1, 2)
        z_init = _ksr.degraded_start_ddpm(
            torch.full(z_shape, 0.5 * vae_scale, dtype=torch.float32),
            seed=42,
            lq_noise_scale=lq_noise_scale,
            torch_mod=torch,
        )
        z_exp_ok = z_init.clone()
        z_exp_bad = z_init.clone()
        for si in range(2):
            z_exp_ok, _ = _ksr.piflow_policy_rollout(
                z_exp_ok, correct_unpack, raw_src=raw_t[si], segment=segs[si], sigma_src=sigmas[si],
                shift=5.0, eps=1e-6, num_policy_substeps=128, torch_mod=torch,
            )
            z_exp_bad, _ = _ksr.piflow_policy_rollout(
                z_exp_bad, wrong_transpose, raw_src=raw_t[si], segment=segs[si], sigma_src=sigmas[si],
                shift=5.0, eps=1e-6, num_policy_substeps=128, torch_mod=torch,
            )
        actual_scaled_z = decoded_z[0].float() * vae_scale
        self.assertLess(
            float((actual_scaled_z - z_exp_ok).abs().max().item()),
            1e-5,
            "upscale() end-to-end decoded_z[0] must match 2-step grid*64+c PiFlow rollout",
        )
        self.assertGreater(
            float((actual_scaled_z - z_exp_bad).abs().max().item()),
            0.1,
            "Mutating kandinsky_sr.py:1897 reshape to (1,64,10).transpose(1,2) must diverge > 0.1 and kill test_c08",
        )

    def test_c09_vsr10_companion_shift35_vs_vsr20_default_and_teacher_euler(self):
        mf = _ksr._vsr_manifest()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            v1_dit = _write_safetensors_header(d / "v1" / "kandinsky_vsr_1.safetensors", _vsr_distilled_header())
            (v1_dit.parent / "scheduler_config.json").write_text('{"shift": 3.5}', encoding="utf-8")
            v2_dit = _write_safetensors_header(d / "v2" / "kandinsky_vsr_2.safetensors", _vsr_distilled_header())
            t_dit = _write_safetensors_header(d / "teacher" / "kandinsky_vsr_teacher.safetensors", _vsr_teacher_header())
            kvae = _write_safetensors_header(d / "kvae_3d_2_0.safetensors", _kvae3d_header())

            fp = _make_fake_folder_paths({
                "v1.safetensors": v1_dit,
                "v2.safetensors": v2_dit,
                "teacher.safetensors": t_dit,
                "kvae.safetensors": kvae,
            })
            dummy_runner = lambda *a, **k: None
            loader = _ksr.QuantFuncKandinskyVideoSRLoader()
            (b_v1,) = loader.load("v1.safetensors", "kvae.safetensors", _folder_paths=fp, _runner=dummy_runner)
            (b_v2,) = loader.load("v2.safetensors", "kvae.safetensors", _folder_paths=fp, _runner=dummy_runner)
            (b_teacher,) = loader.load("teacher.safetensors", "kvae.safetensors", _folder_paths=fp, _runner=dummy_runner)

            self.assertAlmostEqual(b_v1["sampling_settings"]["shift"], 3.5, places=6)
            self.assertAlmostEqual(b_v2["sampling_settings"]["shift"], 5.0, places=6)
            self.assertEqual(b_v2["sampling_settings"]["nfe"], 2)
            self.assertFalse(b_teacher["is_distilled"])
            self.assertEqual(b_teacher["out_channels"], 64)
            self.assertEqual(b_teacher["n_grid"], 1)

            # Teacher steps=5 -> 4 NFE FlowMatch Euler
            euler_sigmas = []

            def _teacher_runner(op, tensor, **kwargs):
                if op == "encode":
                    return torch.full((1, 64, 1, tensor.shape[3] // 16, tensor.shape[4] // 16), 0.3)
                if op == "dit_step":
                    euler_sigmas.append(float(kwargs["sigma"]))
                    self.assertEqual(kwargs["out_channels"], 64)
                    return torch.zeros_like(tensor)
                if op == "decode":
                    return torch.full((1, 3, 1, tensor.shape[3] * 16, tensor.shape[4] * 16), 0.3)
                raise AssertionError(op)

            b_teacher["_runner"] = _teacher_runner
            _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                b_teacher,
                torch.full((1, 16, 16, 3), 0.3),
                scale="2x",
                seed=7,
                steps=5,
            )
            self.assertEqual(len(euler_sigmas), 4, "Teacher steps=5 must run 4 Euler NFE")
            self.assertAlmostEqual(euler_sigmas[0], 1.0, places=6)
            self.assertGreater(euler_sigmas[0], euler_sigmas[-1])

    def test_c10_shared_upscaler_pool_auth_epoch_splitbrain_deferred_destroy_and_mutation(self):
        # (a) All three upscaler pools (H3, OpenH3, Kandinsky) enforce isolate_by_auth=True
        self.assertTrue(_h3_up._NATIVE_UPSCALER_POOL.isolate_by_auth)
        self.assertTrue(_openh3._UPSCALER_POOL.isolate_by_auth)
        self.assertTrue(_ksr._KANDINSKY_UPSCALER_POOL.isolate_by_auth)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            lu_path = str(_write_safetensors_header(d / "kandinsky_lu.safetensors", _lu_dual_header()))
            avail = frozenset({2, 4})
            lu_cfg = _ksr.build_lu_create_config(offload_mode="auto", vram_budget_mb=2048)
            self.assertEqual(lu_cfg.get("target_scale"), "auto")
            for forbidden_dit_key in ("model_arch", "attention_backend", "sparse_attn", "step_cache"):
                self.assertNotIn(forbidden_dit_key, lu_cfg)

            lib = _make_mock_native_lib()
            lat = torch.ones((1, 64, 1, 4, 4), dtype=torch.float32)

            key_a = "qf_" + "a" * 64
            key_b = "qf_" + "b" * 64
            wm_notices = []
            sync_calls = []

            def _fake_sync(lib_arg, **kwargs):
                sync_calls.append(dict(kwargs))
                return None

            with mock.patch.object(_auth_ui, "_sync_native_auth_config", side_effect=_fake_sync), \
                    mock.patch.object(_auth_ui, "maybe_log_free_wm_notice", side_effect=lambda *a, **k: wm_notices.append((a, k))):
                # (b) Same identity + epoch hits cache across 2x -> 4x -> 2x (only 1 create!)
                _ksr.run_kandinsky_latent_upscaler(
                    lib, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                    tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                    device_id=0, lu_create_config=lu_cfg, api_key_override=key_a,
                )
                _ksr.run_kandinsky_latent_upscaler(
                    lib, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                    tiling_scale=4, target_latent_t=1, target_latent_h=16, target_latent_w=16,
                    device_id=0, lu_create_config=lu_cfg, api_key_override=key_a,
                )
                _ksr.run_kandinsky_latent_upscaler(
                    lib, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                    tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                    device_id=0, lu_create_config=lu_cfg, api_key_override=key_a,
                )
                self.assertEqual(len(lib._state["lu_creates"]), 1)
                self.assertEqual(lib._state["lu_creates"][0]["config"].get("target_scale"), "auto")
                self.assertEqual(len(lib._state["lu_runs"]), 3)
                self.assertEqual(len(wm_notices), 1, "free_wm notice checked once on create")

                # (c) Fixed epoch + changing effective auth digest -> creates new isolated handle!
                _ksr.run_kandinsky_latent_upscaler(
                    lib, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                    tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                    device_id=0, lu_create_config=lu_cfg, api_key_override=key_b,
                )
                self.assertEqual(len(lib._state["lu_creates"]), 2)

                # (d) Fixed effective auth digest + incremented session_key_epoch -> creates new isolated handle!
                with mock.patch.object(_auth_ui, "session_key_epoch", return_value=_auth_ui.session_key_epoch() + 1):
                    _ksr.run_kandinsky_latent_upscaler(
                        lib, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                        tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                        device_id=0, lu_create_config=lu_cfg, api_key_override=key_b,
                    )
                self.assertEqual(len(lib._state["lu_creates"]), 3)

            # (e) Codex R3 ZERO SPLIT-BRAIN: when resolved key is "" at pool-key time, even if
            # default account changes on disk concurrently before _sync_native_auth_config runs,
            # _sync_native_auth_config MUST consume the pre-resolved "" (NOT re-read the new disk key)!
            _ksr.clear_upscaler_cache()
            lib_sb = _make_mock_native_lib()
            disk_state = {"key": ""}

            def _fake_read_defaults():
                return (disk_state["key"], "https://service.quantfunc.com", "/tmp/cache")

            captured_sent_keys = []
            orig_resolve = _auth_ui.resolve_effective_api_key

            def _racy_resolve(api_key_override=None):
                val = orig_resolve(api_key_override)
                # Simulate concurrent POST /quantfunc/api_key saving a personal key AFTER pool key read
                disk_state["key"] = key_a
                return val

            with mock.patch.object(_auth_ui, "_read_auth_config_defaults", side_effect=_fake_read_defaults), \
                    mock.patch.object(_auth_ui, "resolve_effective_api_key", side_effect=_racy_resolve), \
                    mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("QUANTFUNC_API_KEY", None)
                orig_set = lib_sb.qf_set_api_key

                def _spy_set(k):
                    captured_sent_keys.append(k.decode("utf-8") if isinstance(k, bytes) else str(k))
                    return orig_set(k)

                lib_sb.qf_set_api_key = _spy_set
                _ksr.run_kandinsky_latent_upscaler(
                    lib_sb, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                    tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                    device_id=0, lu_create_config=lu_cfg, api_key_override=None,
                )
            # The concurrent disk save key_a MUST NEVER have been synced for the empty-digest pool handle!
            self.assertNotIn(key_a, captured_sent_keys, f"Split-brain detected: {captured_sent_keys!r}")

            # (f) Deferred destruction while in_use > 0 across clear_upscaler_cache & CACHE_REGISTRY
            _ksr.clear_upscaler_cache()
            lib_def = _make_mock_native_lib()
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None):
                entry = _ksr._KANDINSKY_UPSCALER_POOL.acquire_isolated(
                    lib_def, model_path=lu_path, device_id=0, config_json=lu_cfg, api_key_override=key_a,
                )
            h_val = int(entry.handle.value)
            # Clear while borrowed -> MUST NOT destroy yet (0 UAF!)
            _ksr.clear_upscaler_cache()
            self.assertNotIn(h_val, lib_def._state["lu_destroys"])
            _cache_reg.CACHE_REGISTRY.offload_all_vram(
                _cache_reg.UnloadContext(mode="offload_to_ram", device_id=None, active_ids=frozenset(), active_idents=frozenset())
            )
            self.assertNotIn(h_val, lib_def._state["lu_destroys"])
            _cache_reg.CACHE_REGISTRY.release_all_caches(
                _cache_reg.UnloadContext(mode="release_all", device_id=None, active_ids=frozenset(), active_idents=frozenset())
            )
            self.assertNotIn(h_val, lib_def._state["lu_destroys"])
            # Now release -> deferred destroy fires exactly once!
            _ksr._KANDINSKY_UPSCALER_POOL.release(entry)
            self.assertEqual(lib_def._state["lu_destroys"].count(h_val), 1)

            # (g) Create failure & run failure do NOT pollute pool, destroy broken handle once, next retry recovers
            lib_fc = _make_mock_native_lib(fail_lu_create_once=True)
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None):
                with self.assertRaises(RuntimeError):
                    _ksr.run_kandinsky_latent_upscaler(
                        lib_fc, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                        tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                        device_id=0, lu_create_config=lu_cfg, api_key_override=key_a,
                    )
                self.assertEqual(len(_ksr._KANDINSKY_UPSCALER_POOL.entries), 0)
                _ksr.run_kandinsky_latent_upscaler(
                    lib_fc, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                    tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                    device_id=0, lu_create_config=lu_cfg, api_key_override=key_a,
                )
                self.assertEqual(len(lib_fc._state["lu_creates"]), 1)

            _ksr.clear_upscaler_cache()
            lib_fr = _make_mock_native_lib(fail_lu_run_once=True)
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None):
                with self.assertRaises(RuntimeError):
                    _ksr.run_kandinsky_latent_upscaler(
                        lib_fr, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                        tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                        device_id=0, lu_create_config=lu_cfg, api_key_override=key_a,
                    )
                self.assertEqual(len(lib_fr._state["lu_destroys"]), 1, "Failed run must destroy poisoned handle once")
                self.assertEqual(len(_ksr._KANDINSKY_UPSCALER_POOL.entries), 0)
                _ksr.run_kandinsky_latent_upscaler(
                    lib_fr, lu_path=lu_path, available_scales=avail, latent_tile=lat,
                    tiling_scale=2, target_latent_t=1, target_latent_h=8, target_latent_w=8,
                    device_id=0, lu_create_config=lu_cfg, api_key_override=key_a,
                )
                self.assertEqual(len(lib_fr._state["lu_creates"]), 2)

            # (h) Mutation M-POOL-AUTH-EPOCH: dropping auth_digest or epoch collapses isolated keys!
            snap_a = _up_pool.resolve_auth_snapshot(key_a)
            snap_b = _up_pool.resolve_auth_snapshot(key_b)
            self.assertNotEqual(snap_a[1], snap_b[1])
            with mock.patch.object(_auth_ui, "session_key_epoch", return_value=snap_a[2] + 1):
                snap_a_ep2 = _up_pool.resolve_auth_snapshot(key_a)
            self.assertEqual(snap_a[1], snap_a_ep2[1])
            self.assertNotEqual(snap_a[2], snap_a_ep2[2])
            # Mutating resolve_auth_snapshot to drop auth_digest/epoch -> causes handle collision across key_a/key_b
            mut_pool = _up_pool.NativeUpscalerPool(name="mut", isolate_by_auth=True, register_atexit=False)
            lib_mut = _make_mock_native_lib()
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None), \
                    mock.patch.object(_up_pool, "resolve_auth_snapshot", return_value=("", "const", 0)):
                e1 = mut_pool.acquire_isolated(lib_mut, model_path=lu_path, device_id=0, config_json=lu_cfg, api_key_override=key_a)
                mut_pool.release(e1)
                e2 = mut_pool.acquire_isolated(lib_mut, model_path=lu_path, device_id=0, config_json=lu_cfg, api_key_override=key_b)
                mut_pool.release(e2)
            self.assertIs(e1, e2, "M-POOL-AUTH-EPOCH: dropping auth_digest/epoch collides handles across different keys")
            mut_pool.clear()

            # (i) Native handle leak guard: notice_fn raising after qf_upscaler_create MUST destroy handle once!
            _ksr.clear_upscaler_cache()
            lib_nfail = _make_mock_native_lib()
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None), \
                    mock.patch.object(_qfe, "_maybe_log_free_wm_notice_from_cfg", side_effect=RuntimeError("boom-notice")):
                with self.assertRaisesRegex(RuntimeError, "boom-notice"):
                    _ksr._KANDINSKY_UPSCALER_POOL.acquire_isolated(
                        lib_nfail, model_path=lu_path, device_id=0, config_json=lu_cfg, api_key_override=key_a,
                    )
            self.assertEqual(len(lib_nfail._state["lu_creates"]), 1)
            self.assertEqual(len(lib_nfail._state["lu_destroys"]), 1, "Leaked native handle when notice_fn raised!")
            self.assertEqual(len(_ksr._KANDINSKY_UPSCALER_POOL.entries), 0)

            # (j) resolve_auth_snapshot retry exhaustion fails closed with RuntimeError (never mismatched tuple!)
            tick = [0]

            def _always_changing_epoch():
                tick[0] += 1
                return tick[0]

            with mock.patch.object(_auth_ui, "session_key_epoch", side_effect=_always_changing_epoch):
                with self.assertRaisesRegex(RuntimeError, "Concurrent authentication"):
                    _up_pool.resolve_auth_snapshot(key_a)

            # (k) Live wiring into unload_node & utility_nodes actually reaches _KANDINSKY_UPSCALER_POOL
            from qf_internal.nodes import unload_node as _unode  # noqa: PLC0415
            from qf_internal.nodes import utility_nodes as _util_n  # noqa: PLC0415

            _ksr.clear_upscaler_cache()
            lib_wire = _make_mock_native_lib()
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None):
                e_w = _ksr._KANDINSKY_UPSCALER_POOL.acquire_isolated(
                    lib_wire, model_path=lu_path, device_id=2, config_json=lu_cfg, api_key_override=key_a,
                )
                _ksr._KANDINSKY_UPSCALER_POOL.release(e_w)
            # 1) utility_nodes._active_cuda_device_indices sees cached Kandinsky LU on device 2
            with mock.patch.object(_util_n, "qfmp", types.SimpleNamespace(), create=True), \
                    mock.patch.object(_util_n, "qfe", _qfe, create=True):
                self.assertIn(2, _util_n._active_cuda_device_indices())
            # 2) unload_node.reclaim_untracked_native_vram reaches kandinsky_sr.unload_upscaler_cache_vram
            freed_vram = _unode.reclaim_untracked_native_vram(torch.device("cuda:2"), 1024)
            self.assertGreaterEqual(freed_vram, 4096)
            self.assertGreaterEqual(len(lib_wire._state["lu_unloads"]), 1, "reclaim_untracked_native_vram must reach Kandinsky LU")
            # 3) utility_nodes._clear_upscaler_cache_safe clears _KANDINSKY_UPSCALER_POOL
            _ksr.clear_upscaler_cache()
            lib_wire2 = _make_mock_native_lib()
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None):
                e_w2 = _ksr._KANDINSKY_UPSCALER_POOL.acquire_isolated(
                    lib_wire2, model_path=lu_path, device_id=0, config_json=lu_cfg, api_key_override=key_a,
                )
                _ksr._KANDINSKY_UPSCALER_POOL.release(e_w2)
            with mock.patch.object(_util_n, "_IMPORT_OK", True):
                _util_n._clear_upscaler_cache_safe()
            self.assertEqual(len(_ksr._KANDINSKY_UPSCALER_POOL.entries), 0)
            self.assertEqual(len(lib_wire2._state["lu_destroys"]), 1)

    def test_c11_pixel_route_225x_exact_even_target_all_5_tiers_4x_and_zero_overlap(self):
        mf = _ksr._vsr_manifest()
        # 1) Exact even target size BEFORE target_resolution cap:
        # 240x426 @ 2.25x -> 540x958 (NOT 544x960!) under both "none" and "hd"
        t_scale, tot_scale, fh, fw = _ksr.compute_vsr_target_size(240, 426, "2.25x", "none", manifest=mf)
        self.assertEqual((t_scale, tot_scale, fh, fw), (2, 2.25, 540, 958))
        _, _, fh_hd, fw_hd = _ksr.compute_vsr_target_size(240, 426, "2.25x", "hd", manifest=mf)
        self.assertEqual((fh_hd, fw_hd), (540, 958))

        # 512x768 @ 2.25x -> exact 1152x1728 (both divisible by 16 -> zero final resize)
        self.assertEqual(_ksr.compute_vsr_target_size(512, 768, "2.25x", "none", manifest=mf)[2:], (1152, 1728))

        # All 5 target_resolution tiers distinguishable on large input 1200x2160 @ 4x (raw 4800x8640)
        res_by_tier = {}
        for tier in ("none", "hd", "fullhd", "2k", "4k"):
            _, _, h_t, w_t = _ksr.compute_vsr_target_size(1200, 2160, "4x", tier, manifest=mf)
            res_by_tier[tier] = (h_t, w_t)
            self.assertEqual(h_t % 2, 0)
            self.assertEqual(w_t % 2, 0)
        self.assertEqual(res_by_tier["none"], (4800, 8640))
        self.assertLessEqual(max(res_by_tier["hd"]), 1280)
        self.assertLessEqual(max(res_by_tier["fullhd"]), 1920)
        self.assertLessEqual(max(res_by_tier["2k"]), 2560)
        self.assertLessEqual(max(res_by_tier["4k"]), 3840)
        self.assertEqual(len(set(res_by_tier.values())), 5, f"All 5 tiers must be distinguishable: {res_by_tier}")

        # 2) Pixel Route on non-16x 240x426 @ 2.25x (0 LU calls) + exact 540x958 output + zero-overlap flat weights
        lu_called = [0]

        def _px_runner(op, tensor, **kwargs):
            if op == "lu_upscale":
                lu_called[0] += 1
                raise AssertionError("Pixel route must never call LU")
            if op == "encode":
                return torch.full((1, 64, 1, tensor.shape[3] // 16, tensor.shape[4] // 16), 0.5)
            if op == "dit_step":
                return torch.zeros((1, 64, 1, tensor.shape[3], tensor.shape[4]), dtype=torch.float32)
            if op == "decode":
                return torch.full((1, 3, 1, tensor.shape[3] * 16, tensor.shape[4] * 16), 0.65)
            raise AssertionError(op)

        pipe = {
            "family": "kandinsky_vsr",
            "manifest": mf,
            "_runner": _px_runner,
            "n_grid": 1,
            "out_channels": 64,
            "is_distilled": False,
            "sampling_settings": {"nfe": 2, "shift": 5.0, "eps": 1e-6, "final_step_size_scale": 0.5, "num_policy_substeps": 128, "euler_shift": 5.0},
            "latent_upscaler_path": None,
            "available_lu_scales": frozenset(),
            "lu_create_config": {},
        }
        # Scale 2.25x + overlap=0.0 on 240x426 -> exact 540x958, zero seams
        out_225, fps_out, aud_out = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            pipe,
            torch.full((1, 240, 426, 3), 0.65),
            scale="2.25x",
            seed=1,
            steps=2,
            target_resolution="hd",
            overlap=0.0,
        )
        self.assertEqual(tuple(out_225.shape), (1, 540, 958, 3))
        self.assertEqual(lu_called[0], 0)
        self.assertAlmostEqual(fps_out, 24.0, places=6)
        self.assertIsNone(aud_out)
        self.assertGreater(float(out_225.min().item()), 0.64)

        # 4x path produces exact 4x target
        out_4x, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            pipe,
            torch.full((1, 16, 16, 3), 0.65),
            scale="4x",
            seed=1,
            steps=2,
            target_resolution="none",
            overlap=0.0,
        )
        self.assertEqual(tuple(out_4x.shape), (1, 64, 64, 3))

        # Default overlap=0.2 multi-tile constant 0.8 (512x512->1024x1024 and 512x768->1024x1536, pixels & latent):
        # ZERO darkened corners or seams (max_err < 1e-5 including all 4 outer corners!)
        mf_det = copy.deepcopy(mf)
        mf_det["vsr_config"]["lq_noise_scale"] = 0.0

        def _const08_vsr(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 64, 1, tensor.shape[3] // 16, tensor.shape[4] // 16), 0.8)
            if op == "dit_step":
                return torch.zeros((1, 64, 1, tensor.shape[3], tensor.shape[4]), dtype=torch.float32)
            if op == "decode":
                return torch.full((1, 3, 1, tensor.shape[3] * 16, tensor.shape[4] * 16), 0.8)
            raise AssertionError(op)

        pipe_det = dict(pipe, manifest=mf_det, _runner=_const08_vsr)
        for (in_h, in_w), exp_hw in (((512, 512), (1024, 1024)), ((512, 768), (1024, 1536))):
            for sm in ("pixels", "latent"):
                out_mt, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                    pipe_det,
                    torch.full((1, in_h, in_w, 3), 0.8),
                    scale="2x",
                    seed=1,
                    steps=2,
                    overlap=0.2,
                    stitch_mode=sm,
                )
                self.assertEqual(tuple(out_mt.shape), (1, exp_hw[0], exp_hw[1], 3))
                self.assertLess(
                    float((out_mt - 0.8).abs().max().item()),
                    1e-5,
                    f"VSR multi-tile overlap=0.2 corner/seam darkening on {in_h}x{in_w} stitch_mode={sm}",
                )
                for cy, cx in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
                    self.assertLess(abs(float(out_mt[0, cy, cx, 0].item()) - 0.8), 1e-5)

    def test_c12_stitch_mode_pixels_vs_latent_nonlinear_vae_parity(self):
        # Use a small synthetic manifest with tile_hw=64x64 (base 128x128 at 2x) so a 1x96x96 input
        # generates 4 overlapping tiles (2x2), making stitch_mode="pixels" vs "latent" cleanly distinguishable.
        mf = copy.deepcopy(_ksr._vsr_manifest())
        mf["vsr_config"]["base_resolutions"] = [[128, 128]]
        mf["vsr_config"]["lq_noise_scale"] = 0.0  # deterministic zero noise so z_hr == z_lq

        def _make_nonlinear_runner(decode_counter):
            def _r(op, tensor, **kwargs):
                if op == "encode":
                    b, _c, t, h, w = tensor.shape
                    # Spatial coordinate-dependent latent so overlapping tiles have distinct values
                    hl, wl = h // 16, w // 16
                    yy = torch.linspace(-2.0, 2.0, hl).view(1, 1, 1, hl, 1)
                    xx = torch.linspace(-2.0, 2.0, wl).view(1, 1, 1, 1, wl)
                    val = (tensor.mean() * 2.0 + yy + xx).expand(b, 64, t, hl, wl).clone()
                    return val
                if op == "dit_step":
                    return torch.zeros((1, 64, tensor.shape[2], tensor.shape[3], tensor.shape[4]), dtype=torch.float32)
                if op == "decode":
                    decode_counter[0] += 1
                    # Strictly nonlinear VAE decode: sigmoid(z)
                    up = F.interpolate(tensor[:, :3, 0], size=(tensor.shape[3] * 16, tensor.shape[4] * 16), mode="nearest")
                    return torch.sigmoid(up).unsqueeze(2)
                raise AssertionError(op)
            return _r

        img = torch.linspace(0.1, 0.9, 96 * 96).view(1, 96, 96, 1).expand(1, 96, 96, 3).clone()
        dec_px = [0]
        dec_lat = [0]

        def _make_pipe(counter):
            return {
                "family": "kandinsky_vsr",
                "manifest": mf,
                "_runner": _make_nonlinear_runner(counter),
                "n_grid": 1,
                "out_channels": 64,
                "is_distilled": False,
                "sampling_settings": {"nfe": 2, "shift": 5.0, "eps": 1e-6, "final_step_size_scale": 0.5, "num_policy_substeps": 128, "euler_shift": 5.0},
                "latent_upscaler_path": None,
                "available_lu_scales": frozenset(),
                "lu_create_config": {},
            }

        out_px, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            _make_pipe(dec_px), img, scale="2x", seed=1, steps=2, overlap=0.25, stitch_mode="pixels",
        )
        out_lat, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            _make_pipe(dec_lat), img, scale="2x", seed=1, steps=2, overlap=0.25, stitch_mode="latent",
        )
        self.assertEqual(dec_px[0], 4, "stitch_mode='pixels' must call decode N_tiles=4 times")
        self.assertEqual(dec_lat[0], 1, "stitch_mode='latent' must call decode exactly 1 time")
        self.assertEqual(tuple(out_px.shape), (1, 192, 192, 3))
        self.assertEqual(tuple(out_lat.shape), (1, 192, 192, 3))
        # Because sigmoid is strictly nonlinear, blending decoded tiles != decoding blended latents
        self.assertGreater(float((out_px - out_lat).abs().max().item()), 1e-4)

        # Independent pure-math narrow-band raised-cosine feather window reference (DOES NOT call _ksr.vsr_feather_window_2d!)
        # plus equal-weight (all-1) mutation guard proving narrow-band feather blending is genuinely exercised.
        def _independent_feather_2d(h: int, w: int, ov_t: int, ov_b: int, ov_l: int, ov_r: int) -> torch.Tensor:
            def _axis(n: int, os_i: int, oe_i: int) -> torch.Tensor:
                ww = torch.ones(n, dtype=torch.float32)
                if os_i > 0:
                    ts = (torch.arange(os_i, dtype=torch.float32) + 0.5) / float(os_i)
                    ww[:os_i] = ww[:os_i] * (0.5 - 0.5 * torch.cos(math.pi * ts))
                if oe_i > 0:
                    te = (torch.arange(oe_i, dtype=torch.float32) + 0.5) / float(oe_i)
                    ww[n - oe_i :] = ww[n - oe_i :] * (0.5 + 0.5 * torch.cos(math.pi * te))
                if os_i > 0 or oe_i > 0:
                    ww = ww.clamp_min(1e-6)
                return ww

            return _axis(h, ov_t, ov_b)[:, None] * _axis(w, ov_l, ov_r)[None, :]

        vcfg = mf["vsr_config"]
        vae_scale = float(vcfg["vae_scaling_factor"])
        eps_w = float(vcfg["weight_clamp_eps"])
        tops = _ksr.vsr_tile_positions(96, 64, 0.25, 16)
        lefts = _ksr.vsr_tile_positions(96, 64, 0.25, 16)
        px_y_ov = _ksr._tile_axis_overlaps([t * 2 for t in tops], 128)
        px_x_ov = _ksr._tile_axis_overlaps([lf * 2 for lf in lefts], 128)
        lat_y_ov = _ksr._tile_axis_overlaps([(t * 2) // 16 for t in tops], 128 // 16)
        lat_x_ov = _ksr._tile_axis_overlaps([(lf * 2) // 16 for lf in lefts], 128 // 16)
        vid = img.permute(3, 0, 1, 2).unsqueeze(0).float()
        hl, wl = 128 // 16, 128 // 16
        yy = torch.linspace(-2.0, 2.0, hl).view(1, 1, 1, hl, 1)
        xx = torch.linspace(-2.0, 2.0, wl).view(1, 1, 1, 1, wl)

        ref_px_acc = torch.zeros((1, 3, 1, 192, 192), dtype=torch.float32)
        ref_px_w = torch.zeros((1, 1, 1, 192, 192), dtype=torch.float32)
        flat_px_acc = torch.zeros((1, 3, 1, 192, 192), dtype=torch.float32)
        flat_px_w = torch.zeros((1, 1, 1, 192, 192), dtype=torch.float32)
        ref_lat_acc = torch.zeros((1, 64, 1, 12, 12), dtype=torch.float32)
        ref_lat_w = torch.zeros((1, 1, 1, 12, 12), dtype=torch.float32)
        for ri, top in enumerate(tops):
            for ci, left in enumerate(lefts):
                px_tile = vid[:, :, :, top : top + 64, left : left + 64]
                px_up = F.interpolate(px_tile[:, :, 0], size=(128, 128), mode="bilinear", align_corners=False).unsqueeze(2)
                z_raw = (px_up.mean() * 2.0 + yy + xx).expand(1, 64, 1, hl, wl).clone()
                z_scaled = z_raw * vae_scale
                dec_ref = torch.sigmoid(
                    F.interpolate((z_scaled / vae_scale)[:, :3, 0], size=(128, 128), mode="nearest")
                ).unsqueeze(2)
                w_px = _independent_feather_2d(
                    128, 128, px_y_ov[ri][0], px_y_ov[ri][1], px_x_ov[ci][0], px_x_ov[ci][1],
                )[None, None, None]
                ref_px_acc[..., top * 2 : top * 2 + 128, left * 2 : left * 2 + 128] += dec_ref * w_px
                ref_px_w[..., top * 2 : top * 2 + 128, left * 2 : left * 2 + 128] += w_px
                flat_px_acc[..., top * 2 : top * 2 + 128, left * 2 : left * 2 + 128] += dec_ref
                flat_px_w[..., top * 2 : top * 2 + 128, left * 2 : left * 2 + 128] += 1.0
                w_lat = _independent_feather_2d(
                    hl, wl, lat_y_ov[ri][0], lat_y_ov[ri][1], lat_x_ov[ci][0], lat_x_ov[ci][1],
                )[None, None, None]
                r0, c0 = (top * 2) // 16, (left * 2) // 16
                ref_lat_acc[..., r0 : r0 + hl, c0 : c0 + wl] += z_scaled * w_lat
                ref_lat_w[..., r0 : r0 + hl, c0 : c0 + wl] += w_lat
        ref_px_out = (ref_px_acc / ref_px_w.clamp_min(eps_w))[0].permute(1, 2, 3, 0).clamp(0.0, 1.0)
        flat_px_out = (flat_px_acc / flat_px_w.clamp_min(eps_w))[0].permute(1, 2, 3, 0).clamp(0.0, 1.0)
        ref_lat_stitched = (ref_lat_acc / ref_lat_w.clamp_min(eps_w)) / vae_scale
        ref_lat_out = torch.sigmoid(
            F.interpolate(ref_lat_stitched[:, :3, 0], size=(192, 192), mode="nearest")
        ).unsqueeze(2)[0].permute(1, 2, 3, 0).clamp(0.0, 1.0)
        self.assertLessEqual(float((out_px - ref_px_out).abs().max().item()), 1e-6)
        self.assertLessEqual(float((out_lat - ref_lat_out).abs().max().item()), 1e-6)
        # Kill equal-weight (all-1) mutation on overlapping non-constant tiles!
        self.assertGreater(float((out_px - flat_px_out).abs().max().item()), 1e-3)

    def test_c13_temporal_windows_rational_fps_rgba_audio_and_fps_mutation(self):
        mf = _ksr._vsr_manifest()
        vcfg = mf["vsr_config"]

        # 1) Single-source plan_temporal_windows (tile_stream_planner.py)
        kw = dict(
            min_window_frames=int(vcfg["min_window_frames"]),
            max_window_frames=int(vcfg["max_window_frames"]),
            window_stride=int(vcfg["frame_align_stride"]),
            max_overlap=int(vcfg["max_window_overlap"]),
            overlap_stride=int(vcfg["frame_align_stride"]),
            family_label="Kandinsky VSR",
        )
        # 200/121/16 -> 2 windows
        w_16 = _planner.plan_temporal_windows(200, 121, 16, **kw)
        self.assertEqual(len(w_16), 2)
        self.assertEqual((w_16[0]["start"], w_16[0]["count"], w_16[0]["skip_leading"]), (0, 121, 0))
        self.assertEqual((w_16[1]["start"], w_16[1]["count"], w_16[1]["overlap_prev"], w_16[1]["skip_leading"]), (79, 121, 42, 1))

        # 200/121/0 -> start=79, overlap_prev=42, skip_leading=1
        w_0 = _planner.plan_temporal_windows(200, 121, 0, **kw)
        self.assertEqual(len(w_0), 2)
        self.assertEqual((w_0[1]["start"], w_0[1]["count"], w_0[1]["overlap_prev"], w_0[1]["skip_leading"]), (79, 121, 42, 1))

        # 241/121/0 -> start=120, overlap_prev=1, skip_leading=0 (exact boundary)
        w_241 = _planner.plan_temporal_windows(241, 121, 0, **kw)
        self.assertEqual(len(w_241), 2)
        self.assertEqual((w_241[1]["start"], w_241[1]["count"], w_241[1]["overlap_prev"], w_241[1]["skip_leading"]), (120, 121, 1, 0))

        # 242/121/0 -> start=121, overlap_prev=0, skip_leading=0
        w_242 = _planner.plan_temporal_windows(242, 121, 0, **kw)
        self.assertEqual(len(w_242), 2)
        self.assertEqual((w_242[1]["start"], w_242[1]["count"], w_242[1]["overlap_prev"], w_242[1]["skip_leading"]), (121, 121, 0, 0))

        # Illegal window_overlap & window_frames rejected
        with self.assertRaises(ValueError):
            _planner.plan_temporal_windows(200, 121, 121, **kw)
        with self.assertRaises(ValueError):
            _planner.plan_temporal_windows(200, 121, 7, **kw)
        with self.assertRaises(ValueError):
            _planner.plan_temporal_windows(200, 120, 16, **kw)  # not 1 + 8k

        # 200-frame identity continuity through QuantFuncKandinskyVideoSRUpscale with window_frames=121, window_overlap=0
        def _id_runner(op, tensor, **kwargs):
            if op == "encode":
                # Encode per-frame brightness in channel 0 across time
                per_t = tensor[:, :1].mean(dim=(3, 4), keepdim=True)
                return per_t.expand(1, 64, tensor.shape[2], tensor.shape[3] // 16, tensor.shape[4] // 16).clone()
            if op == "dit_step":
                return torch.zeros((1, 64, tensor.shape[2], tensor.shape[3], tensor.shape[4]), dtype=torch.float32)
            if op == "decode":
                out_t = int(kwargs["out_t"])
                per_t = tensor[:, :1, :out_t].mean(dim=(3, 4), keepdim=True)
                return per_t.expand(1, 3, out_t, tensor.shape[3] * 16, tensor.shape[4] * 16).clone()
            raise AssertionError(op)

        id_mf = copy.deepcopy(mf)
        id_mf["vsr_config"]["temporal_scale"] = 1  # 1:1 temporal identity mock
        id_mf["vsr_config"]["lq_noise_scale"] = 0.0
        id_mf["vsr_config"]["base_resolutions"] = [[32, 32]]
        id_pipe = {
            "family": "kandinsky_vsr",
            "manifest": id_mf,
            "_runner": _id_runner,
            "n_grid": 1,
            "out_channels": 64,
            "is_distilled": False,
            "sampling_settings": {"nfe": 2, "shift": 5.0, "eps": 1e-6, "final_step_size_scale": 0.5, "num_policy_substeps": 128, "euler_shift": 5.0},
            "latent_upscaler_path": None,
            "available_lu_scales": frozenset(),
            "lu_create_config": {},
        }
        frames_200 = torch.linspace(0.05, 0.95, 200).view(200, 1, 1, 1).expand(200, 16, 16, 3).clone()
        out_200, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            id_pipe, frames_200, scale="2x", seed=0, steps=2, window_frames=121, window_overlap=0,
        )
        self.assertEqual(tuple(out_200.shape), (200, 32, 32, 3))
        got_ramp = out_200[:, 0, 0, 0]
        exp_ramp = frames_200[:, 0, 0, 0]
        self.assertLess(float((got_ramp - exp_ramp).abs().max().item()), 1e-5)

        # 2) Exact rational FPS downsampling + M-FPS-FLOAT mutation
        f125 = torch.arange(125, dtype=torch.float32).view(125, 1, 1, 1).expand(125, 4, 4, 3)
        a125 = torch.arange(125, dtype=torch.float32).view(125, 1, 1, 1).expand(125, 4, 4, 1)
        ds_f, ds_a, out_fps, kept_idx = _ksr.downsample_video_fps_rational(f125, 25.0, alpha=a125, manifest=mf, torch_mod=torch)
        self.assertEqual(len(kept_idx), 120)
        self.assertEqual(int(ds_f.shape[0]), 120, "125f @ 25fps -> exact 120f")
        self.assertEqual(int(ds_a.shape[0]), 120, "RGBA alpha synced to exact 120f")
        self.assertTrue(torch.equal(ds_f[:, 0, 0, 0], ds_a[:, 0, 0, 0]))
        self.assertAlmostEqual(out_fps, 24.0, places=6)

        # M-FPS-FLOAT mutation: naive float int(125 / (25.0 / 24.0)) produces 119 instead of 120!
        self.assertEqual(int(125 / (25.0 / 24.0)), 119)
        self.assertNotEqual(int(ds_f.shape[0]), int(125 / (25.0 / 24.0)))

        # Non-integer rational FPS: 2000f @ Fraction(48000, 1001) -> floor(2000 * 24 * 1001 / 48000) == 1001f!
        f2000 = torch.zeros((2000, 2, 2, 3), dtype=torch.float32)
        ds_ntsc, _, out_fps_ntsc, _ = _ksr.downsample_video_fps_rational(
            f2000, Fraction(48000, 1001), manifest=mf, torch_mod=torch,
        )
        self.assertEqual(int(ds_ntsc.shape[0]), 1001)
        self.assertAlmostEqual(out_fps_ntsc, 24.0, places=6)

        # 1f @ 60fps -> 1f
        ds_1, _, out_fps_1, _ = _ksr.downsample_video_fps_rational(
            torch.zeros((1, 2, 2, 3)), 60.0, manifest=mf, torch_mod=torch,
        )
        self.assertEqual(int(ds_1.shape[0]), 1)
        self.assertAlmostEqual(out_fps_1, 24.0, places=6)

        # 3) Audio validation & stereo sample-exact trim
        # Valid stereo trim: 24 frames @ 24fps = 1.0s @ 48000Hz -> 48000 samples (from 96000)
        stereo = {"waveform": torch.randn((1, 2, 96000), dtype=torch.float32), "sample_rate": 48000}
        trimmed = _ksr.validate_and_trim_vsr_audio(
            stereo, expected_frames=24, actual_frames=24, out_fps=24.0, preserve_audio=True, torch_mod=torch,
        )
        self.assertEqual(tuple(trimmed["waveform"].shape), (1, 2, 48000))
        self.assertEqual(trimmed["sample_rate"], 48000)

        # preserve_audio=False -> None; audio=None -> None
        self.assertIsNone(_ksr.validate_and_trim_vsr_audio(
            stereo, expected_frames=24, actual_frames=24, out_fps=24.0, preserve_audio=False, torch_mod=torch,
        ))
        self.assertIsNone(_ksr.validate_and_trim_vsr_audio(
            None, expected_frames=24, actual_frames=24, out_fps=24.0, preserve_audio=True, torch_mod=torch,
        ))

        # Reject invalid sample_rate (0, -1, True, "48000"), empty/NaN/Inf waveform, non-mapping audio
        for bad_sr in (0, -1, True, False, "48000", 48000.0):
            with self.subTest(sample_rate=bad_sr), self.assertRaises(ValueError):
                _ksr.validate_and_trim_vsr_audio(
                    {"waveform": torch.zeros((1, 2, 100)), "sample_rate": bad_sr},
                    expected_frames=1, actual_frames=1, out_fps=24.0, torch_mod=torch,
                )
        for bad_wf in (
            torch.zeros((1, 2, 0)),
            torch.tensor([[[float("nan"), 0.0]]]),
            torch.tensor([[[float("inf"), 0.0]]]),
            torch.tensor(1.0),  # 0D scalar
            torch.ones((1, 2, 16), dtype=torch.bool),  # bool waveform
            torch.ones((1, 2, 16), dtype=torch.int32),  # integer waveform
            "not-a-tensor",
        ):
            with self.assertRaises(ValueError):
                _ksr.validate_and_trim_vsr_audio(
                    {"waveform": bad_wf, "sample_rate": 48000},
                    expected_frames=1, actual_frames=1, out_fps=24.0, torch_mod=torch,
                )
        for bad_fps in (0.0, -24.0, True, float("nan"), float("inf")):
            with self.subTest(bad_out_fps=bad_fps), self.assertRaises(ValueError):
                _ksr.validate_and_trim_vsr_audio(
                    stereo, expected_frames=24, actual_frames=24, out_fps=bad_fps, torch_mod=torch,
                )
        with self.assertRaises(ValueError):
            _ksr.validate_and_trim_vsr_audio(
                "not-a-mapping", expected_frames=1, actual_frames=1, out_fps=24.0, torch_mod=torch,
            )

        # Rational Fraction preserved when src_fps <= target_fps (zero float drift)
        _, _, fps_exact, _ = _ksr.downsample_video_fps_rational(
            torch.zeros((10, 2, 2, 3)), Fraction(24000, 1001), manifest=mf, torch_mod=torch,
        )
        self.assertIsInstance(fps_exact, Fraction)
        self.assertEqual(fps_exact, Fraction(24000, 1001))

        # 4) End-to-end via QuantFuncKandinskyVideoSRUpscale.upscale():
        #    (a) RGBA video + audio + frame_rate=25.0 -> 24f RGBA + exact 48000-sample audio
        rgba_25 = torch.full((25, 16, 16, 4), 0.5)
        rgba_25[:, :, :, 3] = torch.linspace(0.1, 0.9, 25).view(25, 1, 1)
        out_rgba, out_fps_e2e, out_aud_e2e = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            id_pipe, rgba_25, scale="2x", seed=0, steps=2, frame_rate=25.0, audio=stereo,
        )
        self.assertEqual(tuple(out_rgba.shape), (24, 32, 32, 4))
        self.assertAlmostEqual(out_fps_e2e, 24.0, places=6)
        self.assertEqual(tuple(out_aud_e2e["waveform"].shape), (1, 2, 48000))
        self.assertLess(abs(float(out_rgba[0, 0, 0, 3].item()) - 0.1), 1e-4)

        #    (b) 241/121/0, 242/121/0, and 200/121/16 (window_overlap=16) end-to-end identity continuity
        for n_fr, wo in ((241, 0), (242, 0), (200, 16)):
            ramp = torch.linspace(0.05, 0.95, n_fr).view(n_fr, 1, 1, 1).expand(n_fr, 16, 16, 3).clone()
            out_r, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                id_pipe, ramp, scale="2x", seed=0, steps=2, window_frames=121, window_overlap=wo,
            )
            self.assertEqual(tuple(out_r.shape), (n_fr, 32, 32, 3))
            self.assertLess(float((out_r[:, 0, 0, 0] - ramp[:, 0, 0, 0]).abs().max().item()), 1e-5)

        # Direct-call window_overlap > max_window_overlap (64) rejected even when window_frames=241
        with self.assertRaises(ValueError):
            _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                id_pipe, torch.full((250, 16, 16, 3), 0.5), scale="2x", seed=0, steps=2,
                window_frames=241, window_overlap=72,
            )

        #    (c) temporal_scale=4 tail-frame padding (10f -> padded to 13f -> cropped cleanly to 10f)
        seen_t_padded = []

        def _t4_runner(op, tensor, **kwargs):
            if op == "encode":
                seen_t_padded.append(int(tensor.shape[2]))
                t_lat = 1 + (int(tensor.shape[2]) - 1) // 4
                return torch.full((1, 64, t_lat, tensor.shape[3] // 16, tensor.shape[4] // 16), 0.4)
            if op == "dit_step":
                return torch.zeros((1, 64, tensor.shape[2], tensor.shape[3], tensor.shape[4]), dtype=torch.float32)
            if op == "decode":
                return torch.full((1, 3, int(kwargs["out_t"]), tensor.shape[3] * 16, tensor.shape[4] * 16), 0.4)
            raise AssertionError(op)

        t4_mf = copy.deepcopy(mf)
        t4_mf["vsr_config"]["base_resolutions"] = [[32, 32]]
        t4_mf["vsr_config"]["lq_noise_scale"] = 0.0
        t4_pipe = dict(id_pipe, manifest=t4_mf, _runner=_t4_runner)
        out_t4, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            t4_pipe, torch.full((10, 16, 16, 3), 0.4), scale="2x", seed=0, steps=2,
        )
        self.assertEqual(seen_t_padded, [13], "10f with temporal_scale=4 must pad to 1 + 4*3 = 13f")
        self.assertEqual(tuple(out_t4.shape), (10, 32, 32, 3), "Must crop padded tail frames back to exact 10f")

        #    (d) Multi-device lu_device_id != primary_device_id device migration in _run_vsr_window
        lib_lu_mig = _make_mock_native_lib()
        with tempfile.TemporaryDirectory() as td_mig:
            lu_mig_p = str(_write_safetensors_header(Path(td_mig) / "lu_mig.safetensors", _lu_dual_header()))
            mig_pipe = {
                "family": "kandinsky_vsr",
                "manifest": t4_mf,
                "_lib": lib_lu_mig,
                "_xfm_ctx": ctypes.c_void_p(11),
                "_vae_ctx": ctypes.c_void_p(22),
                "primary_device_id": 0,
                "vae_device_id": 0,
                "lu_device_id": 1,
                "n_grid": 1,
                "out_channels": 64,
                "is_distilled": False,
                "sampling_settings": {"nfe": 2, "shift": 5.0, "eps": 1e-6, "final_step_size_scale": 0.5, "num_policy_substeps": 128, "euler_shift": 5.0},
                "latent_upscaler_path": lu_mig_p,
                "available_lu_scales": frozenset({2, 4}),
                "lu_create_config": _ksr.build_lu_create_config(offload_mode="auto", vram_budget_mb=0),
            }
            fake_dev_calls = []

            def _fake_make_cuda_dev(_tmod, idx):
                fake_dev_calls.append(int(idx))
                return torch.device("cpu")

            lu_seen_dev_ids = []
            orig_run_lu = _ksr.run_kandinsky_latent_upscaler

            def _spy_run_lu(lib_a, **kw):
                lu_seen_dev_ids.append(int(kw["device_id"]))
                return orig_run_lu(lib_a, **kw)

            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                    mock.patch.object(qf_vsr_common, "_make_cuda_device", side_effect=_fake_make_cuda_dev), \
                    mock.patch.object(_ksr, "run_kandinsky_latent_upscaler", side_effect=_spy_run_lu), \
                    mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None):
                out_mig, _, _ = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                    mig_pipe, torch.full((1, 16, 16, 3), 0.5), scale="2x", seed=0, steps=2,
                )
            self.assertEqual(tuple(out_mig.shape), (1, 32, 32, 3))
            self.assertEqual(lu_seen_dev_ids, [1], "LU must target lu_device_id=1")
            self.assertIn(1, fake_dev_calls, "lu_device must be resolved via _make_cuda_device(1)")
            self.assertEqual(lib_lu_mig._state["lu_creates"][0]["device_id"], 1)


class TestKandinskyHeadlessMultiGPUAndHygiene(_CpuIsolatedTestCase):
    """C14 & C15: inference_mode, multi-GPU/non-zero device + vram_budget forwarding,
    legacy step refusal, zero use_nabla/'sparse', static counts & executable mutations."""

    def tearDown(self):
        _ksr.clear_upscaler_cache()

    def test_c14_inference_mode_multigpu_device_budget_forwarding_and_no_use_nabla(self):
        # 1) QuantFuncKandinskyVideoSRUpscale INPUT_TYPES has NO use_nabla
        vsr_it = _ksr.QuantFuncKandinskyVideoSRUpscale.INPUT_TYPES()
        all_inputs = set(vsr_it.get("required", {})) | set(vsr_it.get("optional", {}))
        self.assertNotIn("use_nabla", all_inputs)

        # 2) Legacy execute_native_vsr_step rejects both kandinsky_imagesr and kandinsky_vsr
        for fam in ("kandinsky_imagesr", "kandinsky_vsr"):
            with self.assertRaisesRegex(ValueError, "seedvr2|relayvsr|flashvsr|Unsupported|arch"):
                qf_vsr_common.execute_native_vsr_step(
                    _make_mock_native_lib(),
                    xfm_ctx=ctypes.c_void_p(1),
                    vae_ctx=ctypes.c_void_p(2),
                    tile_rgb=torch.zeros((1, 16, 16, 3)),
                    out_h=32,
                    out_w=32,
                    sigma=1.0,
                    seed=0,
                    arch=fam,
                    upscale_factor=2,
                )

        # 3) Headless torch.inference_mode() + non-zero GPU (device=1) and multi-GPU (0, 1)
        #    verifying actual device_id and vram_budget_mb forwarded to DiT, VAE, AND LU + zero "sparse"!
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            img_dit = _write_safetensors_header(d / "kandinsky_imagesr_2_base_4b.safetensors", _imagesr_4b_header())
            flux_vae = _write_safetensors_header(d / "flux1_vae.safetensors", _flux1_vae_header())
            vsr_dit = _write_safetensors_header(d / "kandinsky_6_vsr_2_distilled.safetensors", _vsr_distilled_header())
            kvae = _write_safetensors_header(d / "kvae_3d_2_0.safetensors", _kvae3d_header())
            lu_file = _write_safetensors_header(d / "kandinsky_lu.safetensors", _lu_dual_header())
            fp = _make_fake_folder_paths({
                "img_dit.safetensors": img_dit,
                "flux_vae.safetensors": flux_vae,
                "vsr_dit.safetensors": vsr_dit,
                "kvae.safetensors": kvae,
                "lu.safetensors": lu_file,
            })

            def _sm_probe(_idx):
                return 89

            def _cnt_probe():
                return 2

            # 3a) Non-zero GPU device=1 + vram_budget_mb=4096 across ImageSR Loader + Upscale under inference_mode
            lib_dev1 = _make_mock_native_lib()
            par_dev1 = {"devices": [1]}
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None), \
                    mock.patch.object(_auth_ui, "enforce_multigpu_entitlement", return_value=None), \
                    torch.inference_mode():
                (img_bundle,) = _ksr.QuantFuncKandinskyImageSRLoader().load(
                    "img_dit.safetensors",
                    "flux_vae.safetensors",
                    vram_budget_mb=4096,
                    parallel_config=par_dev1,
                    _folder_paths=fp,
                    _lib=lib_dev1,
                    _sm_probe=_sm_probe,
                    _device_count_probe=_cnt_probe,
                )
                self.assertEqual(lib_dev1._state["xfm_creates"][0]["device_id"], 1)
                self.assertEqual(lib_dev1._state["xfm_creates"][0]["config"]["vram_budget_mb"], 4096)
                self.assertEqual(lib_dev1._state["vae_creates"][0]["device_id"], 1)
                self.assertEqual(lib_dev1._state["vae_creates"][0]["config"]["vram_budget_mb"], 4096)

                (img_out,) = _ksr.QuantFuncKandinskyImageSRUpscale().upscale(
                    img_bundle,
                    torch.full((1, 16, 16, 3), 0.5),
                    scale="x1",
                    creativity=4,
                    tile_size=256,
                    tile_overlap=0,
                    color_correction="none",
                )
                self.assertEqual(tuple(img_out.shape), (1, 16, 16, 3))
                self.assertTrue(lib_dev1._state["session_begins"])
                # Item #2: Engine contract requires pixel-unit width, height, and num_frames!
                for sb in lib_dev1._state["session_begins"]:
                    self.assertNotIn("sparse", sb["options"])
                    self.assertEqual(sb["width"], 256)
                    self.assertEqual(sb["height"], 256)
                    self.assertEqual(sb["options"].get("num_frames"), 1)

            # 3b) Multi-GPU (1, 0) + vram_budget_mb=6144 across Video SR Loader + Upscale + LU under inference_mode
            lib_mgpu = _make_mock_native_lib()
            par_mgpu = {"strategy": "auto", "devices": [1, 0]}  # primary device = 1, world_size = 2
            with mock.patch.object(_auth_ui, "_sync_native_auth_config", return_value=None), \
                    mock.patch.object(_auth_ui, "enforce_multigpu_entitlement", return_value=None), \
                    torch.inference_mode():
                (vsr_bundle,) = _ksr.QuantFuncKandinskyVideoSRLoader().load(
                    "vsr_dit.safetensors",
                    "kvae.safetensors",
                    latent_upscaler_name="lu.safetensors",
                    vram_budget_mb=6144,
                    parallel_config=par_mgpu,
                    _folder_paths=fp,
                    _lib=lib_mgpu,
                    _sm_probe=_sm_probe,
                    _device_count_probe=_cnt_probe,
                )
                self.assertEqual(lib_mgpu._state["xfm_creates"][0]["device_id"], 1)
                self.assertEqual(lib_mgpu._state["xfm_creates"][0]["config"]["vram_budget_mb"], 6144)
                self.assertEqual(lib_mgpu._state["vae_creates"][0]["device_id"], 1)
                self.assertEqual(lib_mgpu._state["vae_creates"][0]["config"]["vram_budget_mb"], 6144)

                # Make small synthetic base resolution (32x32) with 5 frames -> t_lat=2 -> pixel num_frames=(2-1)*4+1=5!
                vsr_bundle["manifest"] = copy.deepcopy(vsr_bundle["manifest"])
                vsr_bundle["manifest"]["vsr_config"]["base_resolutions"] = [[32, 32]]
                vsr_out, out_fps, out_aud = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                    vsr_bundle,
                    torch.full((5, 16, 16, 3), 0.5),
                    scale="2x",
                    seed=42,
                    steps=2,
                )
                self.assertEqual(tuple(vsr_out.shape), (5, 32, 32, 3))
                self.assertAlmostEqual(out_fps, 24.0, places=6)
                self.assertIsNone(out_aud)
                # LU created on exact primary_device_id=1 with vram_budget_mb=6144 & parallel payload
                self.assertEqual(len(lib_mgpu._state["lu_creates"]), 1)
                self.assertEqual(lib_mgpu._state["lu_creates"][0]["device_id"], 1)
                self.assertEqual(lib_mgpu._state["lu_creates"][0]["config"]["vram_budget_mb"], 6144)
                self.assertIn("parallel", lib_mgpu._state["lu_creates"][0]["config"])
                # Item #2: Pixel-unit width=32, height=32, options["num_frames"]=5 (zero "sparse")!
                self.assertTrue(lib_mgpu._state["session_begins"])
                for sb in lib_mgpu._state["session_begins"]:
                    self.assertNotIn("sparse", sb["options"])
                    self.assertEqual(sb["width"], 32)
                    self.assertEqual(sb["height"], 32)
                    self.assertEqual(sb["options"].get("num_frames"), 5)

            # 3b2) Item #3: ImageSR keeps FP32 stage boundary I/O across SM75/86/89/120 (aligning SDK,
            #      eliminating 5x BF16 truncations), while VideoSR selects SM75->FP16 / SM86+->BF16 via
            #      shared _resolve_vsr_compute_dtype (ZERO monkeypatching of dtype resolver).
            for sm_arch, exp_vsr_dt in (
                (75, int(qf_capi.QF_DTYPE_FP16)),
                (86, int(qf_capi.QF_DTYPE_BF16)),
                (89, int(qf_capi.QF_DTYPE_BF16)),
                (120, int(qf_capi.QF_DTYPE_BF16)),
            ):
                lib_sm = _make_mock_native_lib()
                lib_sm.qf_device_query_caps = lambda _d, _out: qf_capi.QF_OK
                caps_obj = types.SimpleNamespace(arch_code=sm_arch)
                sm_pipe = {
                    "family": "kandinsky_imagesr",
                    "variant": "base_4b",
                    "manifest": _ksr._imagesr_manifest(),
                    "_lib": lib_sm,
                    "_xfm_ctx": ctypes.c_void_p(101),
                    "_vae_ctx": ctypes.c_void_p(102),
                    "primary_device_id": 0,
                    "vae_device_id": 0,
                }
                with mock.patch.object(_qfe, "query_device_caps", return_value=caps_obj):
                    _ksr.QuantFuncKandinskyImageSRUpscale().upscale(
                        sm_pipe,
                        torch.full((1, 16, 16, 3), 0.5),
                        scale="x1",
                        creativity=4,
                        tile_size=256,
                        tile_overlap=0,
                        color_correction="none",
                    )
                fp32_dt = int(qf_capi.QF_DTYPE_FP32)
                self.assertEqual(lib_sm._state["vae_encodes"][0]["pixels_dtype"], fp32_dt)
                self.assertEqual(lib_sm._state["vae_encodes"][0]["out_dtype"], fp32_dt)
                self.assertEqual(
                    lib_sm._state["session_begins"][0]["cond_dtype"],
                    fp32_dt,
                    f"SM{sm_arch} ImageSR must keep FP32 stage boundary I/O",
                )
                self.assertEqual(lib_sm._state["dit_steps"][0]["dtype"], fp32_dt)
                self.assertEqual(lib_sm._state["vae_decodes"][0]["latent_dtype"], fp32_dt)
                self.assertEqual(lib_sm._state["vae_decodes"][0]["out_dtype"], fp32_dt)

                # VideoSR still routes SM75->FP16 / SM86,89,120->BF16 via _resolve_vsr_compute_dtype.
                lib_vsr_sm = _make_mock_native_lib()
                lib_vsr_sm.qf_device_query_caps = lambda _d, _out: qf_capi.QF_OK
                vsr_mf = copy.deepcopy(_ksr._vsr_manifest())
                vsr_mf["vsr_config"]["base_resolutions"] = [[32, 32]]
                vcfg_sm = vsr_mf["vsr_config"]
                vsr_sm_pipe = {
                    "family": "kandinsky_vsr",
                    "variant": "vsr_2_0",
                    "manifest": vsr_mf,
                    "is_distilled": True,
                    "n_grid": 1,
                    "out_channels": 64,
                    "sampling_settings": {
                        "nfe": 2,
                        "shift": float(vcfg_sm["piflow_shift"]),
                        "eps": float(vcfg_sm["piflow_eps"]),
                        "final_step_size_scale": float(vcfg_sm["piflow_final_step_size_scale"]),
                        "num_policy_substeps": int(vcfg_sm["piflow_num_policy_substeps"]),
                        "euler_shift": float(vcfg_sm["euler_shift"]),
                    },
                    "_lib": lib_vsr_sm,
                    "_xfm_ctx": ctypes.c_void_p(103),
                    "_vae_ctx": ctypes.c_void_p(104),
                    "lu_path": None,
                    "available_lu_scales": frozenset(),
                    "primary_device_id": 0,
                    "vae_device_id": 0,
                }
                with mock.patch.object(_qfe, "query_device_caps", return_value=caps_obj):
                    _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                        vsr_sm_pipe,
                        torch.full((5, 16, 16, 3), 0.5),
                        scale="2x",
                        steps=2,
                        seed=7,
                        overlap=0.0,
                        stitch_mode="pixels",
                        window_frames=17,
                        window_overlap=8,
                    )
                self.assertEqual(
                    lib_vsr_sm._state["session_begins"][0]["cond_dtype"],
                    exp_vsr_dt,
                    f"SM{sm_arch} VideoSR must select cond_dtype={exp_vsr_dt}",
                )
                self.assertEqual(lib_vsr_sm._state["dit_steps"][0]["dtype"], exp_vsr_dt)
            # Also verify CUDA get_device_capability((7, 5)) path directly on _resolve_vsr_compute_dtype!
            from qf_internal.vsr import execute_step as _vsr_exec  # noqa: PLC0415
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
                self.assertEqual(
                    _vsr_exec._resolve_vsr_compute_dtype(None, 0, torch.device("cuda", 0), torch),
                    torch.float16,
                )
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
                self.assertEqual(
                    _vsr_exec._resolve_vsr_compute_dtype(None, 0, torch.device("cuda", 0), torch),
                    torch.bfloat16,
                )

            # 3c) Invalid vram_budget_mb, invalid gpu_devices, unsupported VSR strategy, and execution device conflict rejected
            with self.assertRaises(ValueError):
                _ksr.QuantFuncKandinskyImageSRLoader().load(
                    "img_dit.safetensors",
                    "flux_vae.safetensors",
                    vram_budget_mb=-1,
                    _folder_paths=fp,
                    _runner=lambda *a, **k: None,
                )
            with self.assertRaises(ValueError):
                _ksr.QuantFuncKandinskyVideoSRLoader().load(
                    "vsr_dit.safetensors",
                    "kvae.safetensors",
                    gpu_devices="",
                    _folder_paths=fp,
                    _runner=lambda *a, **k: None,
                )
            with self.assertRaisesRegex(ValueError, "PAR_STRAT_UNSUP"):
                _ksr.QuantFuncKandinskyVideoSRLoader().load(
                    "vsr_dit.safetensors",
                    "kvae.safetensors",
                    parallel_config={"strategy": "stage_split", "devices": [1, 0]},
                    _folder_paths=fp,
                    _runner=lambda *a, **k: None,
                    _sm_probe=_sm_probe,
                    _device_count_probe=_cnt_probe,
                )
            with self.assertRaisesRegex(ValueError, "conflicts"):
                _ksr.QuantFuncKandinskyImageSRUpscale().upscale(
                    img_bundle,
                    torch.full((1, 16, 16, 3), 0.5),
                    scale="x1",
                    creativity=4,
                    tile_size=256,
                    tile_overlap=0,
                    parallel_config={"devices": [0]},
                )

    def test_c15_static_counts_and_executable_geometry_and_pool_mutations(self):
        # 0) Redundant NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS removed from kandinsky_sr.py
        self.assertFalse(hasattr(_ksr, "NODE_CLASS_MAPPINGS"))
        self.assertFalse(hasattr(_ksr, "NODE_DISPLAY_NAME_MAPPINGS"))

        # 1) Static counts: 20 shipped model presets and 49 example workflows
        cfg_root = PLUGIN_ROOT / "configs"
        presets = [d.name for d in sorted(cfg_root.iterdir()) if (d / "qf_native.json").is_file()]
        self.assertEqual(len(presets), 20, f"Expected 20 presets, got {presets}")
        self.assertIn("kandinsky_imagesr", presets)
        self.assertIn("kandinsky_vsr", presets)

        wfs = sorted((PLUGIN_ROOT / "example_workflows").glob("*.json"))
        self.assertEqual(len(wfs), 49)

        # 2) Zero root forwarding shell qf_vsr_kandinsky.py
        self.assertFalse((PLUGIN_ROOT / "qf_vsr_kandinsky.py").exists())

        # 3) Mutation M-COMFY-GEOM: injecting hardcoded geometry (w * 16) into kandinsky_sr.py
        #    MUST be caught by no_hardcoded_values_test.written_down_factors()!
        import no_hardcoded_values_test as nhv  # noqa: PLC0415

        orig_src = (PLUGIN_ROOT / "qf_internal" / "vsr" / "kandinsky_sr.py").read_text(encoding="utf-8")
        # Clean source has zero violations
        clean_bad = nhv.written_down_factors()
        self.assertEqual(clean_bad, [], f"Clean tree must pass R2 guard, got {clean_bad}")

        # Inject hardcoded geometry into a temp copy of kandinsky_sr.py and prove R2 catches it
        with tempfile.TemporaryDirectory() as td:
            mut_root = Path(td)
            target = mut_root / "qf_internal" / "vsr" / "kandinsky_sr.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(orig_src + "\ndef _mut_geom(w):\n    return w * 16\n", encoding="utf-8")
            with mock.patch.object(nhv, "PLUGIN", str(mut_root)):
                mut_bad = nhv.written_down_factors()
            self.assertTrue(
                any("kandinsky_sr.py" in entry and "16" in entry for entry in mut_bad),
                f"M-COMFY-GEOM mutation MUST fail R2 guard, got {mut_bad}",
            )

        # 4) Unregistered NativeUpscalerPool MUST be caught by semantic lint Arm C
        import test_workflows_and_examples_semantic_lint as semlint  # noqa: PLC0415

        self.assertIn("NativeUpscalerPool", semlint._CACHE_CTORS)
        unreg = semlint._find_module_caches_in_source(
            "_MUT_UNREG_POOL = NativeUpscalerPool(name='mut', isolate_by_auth=True)\n",
            "<mut>",
        )
        self.assertIn("_MUT_UNREG_POOL", unreg)
        self.assertNotIn("_MUT_UNREG_POOL", set(_cache_reg.CACHE_REGISTRY.registered_symbol_names()))

    def test_c16_stage_cuda_headroom_and_oom_recovery(self):
        """Tight VRAM offloads idle sibling only; ample VRAM does 0 evictions; transient OOM retries once."""
        GiB = 1024 * 1024 * 1024
        MiB = 1024 * 1024
        u64_max = int(qf_capi.QF_UINT64_MAX)
        cuda0 = types.SimpleNamespace(type="cuda", index=0)
        cuda1 = types.SimpleNamespace(type="cuda", index=1)
        cpu_dev = torch.device("cpu")

        class _FakeOOM(RuntimeError):
            pass

        class _FakeTensor:
            def __init__(self, shape, dtype=torch.float16, device=cpu_dev, data=None, *, real_cpu_float=False):
                self.shape = tuple(int(d) for d in shape)
                self.ndim = len(self.shape)
                self.dtype = dtype
                self.device = device
                self._data = data if data is not None else torch.zeros(self.shape, dtype=torch.float32)
                self.to_hook = None
                self.float_hook = None
                self.real_cpu_float = real_cpu_float

            def numel(self):
                n = 1
                for d in self.shape:
                    n *= d
                return n

            def element_size(self):
                return int(self.dtype.itemsize)

            def data_ptr(self):
                return 0x1000

            def is_contiguous(self):
                return True

            def contiguous(self):
                return self

            def cpu(self):
                return _FakeTensor(self.shape, self.dtype, cpu_dev, self._data.clone(), real_cpu_float=self.real_cpu_float)

            def float(self):
                if self.float_hook is not None:
                    self.float_hook(self)
                if self.real_cpu_float and getattr(self.device, "type", None) == "cpu":
                    return self._data.float()
                return _FakeTensor(self.shape, torch.float32, self.device, self._data.float(), real_cpu_float=self.real_cpu_float)

            def clamp(self, lo, hi):
                return _FakeTensor(self.shape, self.dtype, self.device, self._data.clamp(lo, hi), real_cpu_float=self.real_cpu_float)

            def clamp_min(self, lo):
                return _FakeTensor(self.shape, self.dtype, self.device, self._data.clamp_min(lo), real_cpu_float=self.real_cpu_float)

            def permute(self, *dims):
                d = self._data.permute(*dims)
                return _FakeTensor(d.shape, self.dtype, self.device, d, real_cpu_float=self.real_cpu_float)

            def to(self, device=None, dtype=None):
                if self.to_hook is not None:
                    self.to_hook(device, dtype)
                return _FakeTensor(
                    self.shape,
                    self.dtype if dtype is None else dtype,
                    self.device if device is None else device,
                    self._data.clone(),
                    real_cpu_float=self.real_cpu_float,
                )

            def unsqueeze(self, dim):
                d = self._data.unsqueeze(dim)
                return _FakeTensor(d.shape, self.dtype, self.device, d, real_cpu_float=self.real_cpu_float)

            def __getitem__(self, idx):
                d = self._data[idx]
                return _FakeTensor(d.shape, self.dtype, self.device, d, real_cpu_float=self.real_cpu_float)

            def __setitem__(self, idx, val):
                self._data[idx] = val._data if isinstance(val, _FakeTensor) else val

            def __sub__(self, other):
                val = other._data if isinstance(other, _FakeTensor) else other
                d = self._data - val
                return _FakeTensor(d.shape, self.dtype, self.device, d, real_cpu_float=self.real_cpu_float)

            def __mul__(self, other):
                val = other._data if isinstance(other, _FakeTensor) else other
                d = self._data * val
                return _FakeTensor(d.shape, self.dtype, self.device, d, real_cpu_float=self.real_cpu_float)

            def __rmul__(self, other):
                return self.__mul__(other)

            def __truediv__(self, other):
                val = other._data if isinstance(other, _FakeTensor) else other
                d = self._data / val
                return _FakeTensor(d.shape, self.dtype, self.device, d, real_cpu_float=self.real_cpu_float)

            def __add__(self, other):
                val = other._data if isinstance(other, _FakeTensor) else other
                d = self._data + val
                return _FakeTensor(d.shape, self.dtype, self.device, d, real_cpu_float=self.real_cpu_float)

        def _make_fake_torch(free_seq):
            state = {"mem_calls": 0, "empty_calls": 0, "free_seq": list(free_seq)}

            def _mem_get_info(_dev):
                idx = min(state["mem_calls"], len(state["free_seq"]) - 1)
                state["mem_calls"] += 1
                return (state["free_seq"][idx], 6 * GiB)

            def _empty_cache():
                state["empty_calls"] += 1

            fake_cuda = types.SimpleNamespace(
                OutOfMemoryError=_FakeOOM,
                mem_get_info=_mem_get_info,
                empty_cache=_empty_cache,
                is_available=lambda: True,
                current_stream=lambda _dev=None: types.SimpleNamespace(cuda_stream=0),
            )
            fake_torch = types.SimpleNamespace(
                Tensor=_FakeTensor,
                cuda=fake_cuda,
                float32=torch.float32,
                float16=torch.float16,
                bfloat16=torch.bfloat16,
                device=lambda kind, idx=None: cuda0 if (kind == "cuda" and (idx is None or idx == 0)) else (cuda1 if kind == "cuda" else cpu_dev),
                empty=torch.empty,
                zeros=lambda shape, dtype=torch.float16, device=cpu_dev: _FakeTensor(shape, dtype, device),
            )
            return fake_torch, state

        class _PeerHandle:
            def __init__(self, label, log, attr_name=None, ptr=None, on_unload=None):
                self.label = label
                self.log = log
                self.on_unload = on_unload
                if attr_name is not None:
                    setattr(self, attr_name, ptr)

            def unload_vram(self, req):
                self.log.append((self.label, int(req)))
                if self.on_unload is not None:
                    self.on_unload()
                return 2 * GiB

        class _FakeLib:
            def __init__(self, log):
                self.log = log

            def qf_vae_encode(self, _ptr, _ep):
                self.log.append(("capi_encode",))
                return qf_capi.QF_OK

            def qf_vae_decode(self, _ptr, _dp):
                self.log.append(("capi_decode",))
                return qf_capi.QF_OK

            def qf_xfm_session_begin(self, _ptr, _bp, sess_out):
                self.log.append(("capi_sess_begin",))
                sess_out._obj.value = 0xBEEF
                return qf_capi.QF_OK

            def qf_xfm_session_end(self, _sess):
                self.log.append(("capi_sess_end",))
                return qf_capi.QF_OK

            def qf_xfm_step(self, _sess, _sp):
                self.log.append(("capi_step",))
                return qf_capi.QF_OK

            def qf_upscaler_run(self, _h, _rp):
                self.log.append(("capi_lu_run",))
                return qf_capi.QF_OK

            def qf_xfm_unload_vram(self, _ptr, req, freed_out):
                self.log.append(("raw_xfm_unload", int(req)))
                freed_out._obj.value = GiB
                return qf_capi.QF_OK

            def qf_vae_unload_vram(self, _ptr, req, freed_out):
                self.log.append(("raw_vae_unload", int(req)))
                freed_out._obj.value = GiB
                return qf_capi.QF_OK

            def qf_upscaler_unload_vram(self, _ptr, req, freed_out):
                self.log.append(("raw_lu_unload", int(req)))
                freed_out._obj.value = GiB
                return qf_capi.QF_OK

        # (1) Tight VRAM offloads idle xfm_ctx before VAE encode & decode (never touches vae_ctx)
        events = []
        ft, st = _make_fake_torch([16 * MiB, 16 * MiB])
        xfm = _PeerHandle("xfm", events, attr_name="xfm", ptr=0x11)
        vae = _PeerHandle("vae", events, attr_name="vae", ptr=0x22)
        lib = _FakeLib(events)
        with mock.patch.object(_qfe, "has_native_vae_encode_api", return_value=False), \
             mock.patch.object(_qfe, "has_native_vae_api", return_value=False):
            _ksr._native_vae_encode(
                lib, vae, _FakeTensor((1, 3, 1, 16, 16), torch.float32, cpu_dev),
                c_lat=16, t_lat=1, h_lat=2, w_lat=2,
                act_dtype=torch.float16, step_device=cuda0, torch_mod=ft,
                peer_ctx=xfm, peer_kind="xfm",
            )
            self.assertEqual(events, [("xfm", u64_max), ("capi_encode",)])
            self.assertEqual(st["empty_calls"], 2)

            events.clear()
            st["mem_calls"] = 0
            st["empty_calls"] = 0
            _ksr._native_vae_decode(
                lib, vae, _FakeTensor((1, 16, 1, 2, 2), torch.float32, cpu_dev),
                out_t=1, out_h=16, out_w=16, pixel_channels=3,
                act_dtype=torch.float16, step_device=cuda0, torch_mod=ft,
                peer_ctx=xfm, peer_kind="xfm",
            )
            self.assertEqual(events, [("xfm", u64_max), ("capi_decode",)])
            self.assertEqual(st["empty_calls"], 2)

        # (2) Tight VRAM offloads idle vae_ctx strictly BEFORE session_begin; 0 checks mid-session
        events.clear()
        ft_dit, st_dit = _make_fake_torch([16 * MiB, 16 * MiB])
        lib_dit = _FakeLib(events)
        vae_dit = _PeerHandle("vae", events, attr_name="vae", ptr=0x22)

        def _mid_steps(sess):
            mid_mem, mid_empty = st_dit["mem_calls"], st_dit["empty_calls"]
            for si in range(2):
                _ksr._native_dit_step_once(
                    lib_dit, sess, _FakeTensor((1, 16, 1, 2, 2), torch.float32, cpu_dev),
                    out_channels=16, sigma=0.5, step_index=si, total_steps=2,
                    act_dtype=torch.float16, step_device=cuda0, torch_mod=ft_dit,
                    peer_ctx=vae_dit, peer_kind="vae",
                )
            self.assertEqual(st_dit["mem_calls"], mid_mem)
            self.assertEqual(st_dit["empty_calls"], mid_empty)
            return "done"

        res = _ksr._native_dit_session_steps(
            lib_dit, xfm, num_frames_lat=1, height_lat=2, width_lat=2,
            spatial_scale=8, temporal_scale=1, num_steps=2,
            act_dtype=torch.float16, step_device=cuda0, step_callback=_mid_steps,
            torch_mod=ft_dit, peer_ctx=vae_dit, peer_kind="vae", in_channels=16, out_channels=16,
        )
        self.assertEqual(res, "done")
        self.assertEqual(events, [("vae", 0), ("capi_sess_begin",), ("capi_step",), ("capi_step",), ("capi_sess_end",)])

        # (3) LU headroom: if freeing xfm_ctx restores enough VRAM, vae_ctx is NOT evicted
        events.clear()
        lu_free = [16 * MiB, 16 * MiB]
        ft_lu, _ = _make_fake_torch(lu_free)
        xfm_lu = _PeerHandle("xfm", events, on_unload=lambda: lu_free.__setitem__(1, 4 * GiB))
        vae_lu = _PeerHandle("vae", events)
        # Re-bind mem_get_info to read live lu_free[0] after xfm offload
        ft_lu.cuda.mem_get_info = lambda _dev: (lu_free[1] if any(e[0] == "xfm" for e in events) else lu_free[0], 6 * GiB)
        fake_entry = types.SimpleNamespace(handle=0xCAFE, lock=mock.MagicMock())
        fake_entry.lock.__enter__ = lambda _s: None
        fake_entry.lock.__exit__ = lambda _s, *_a: None
        with mock.patch.object(_ksr._KANDINSKY_UPSCALER_POOL, "acquire_isolated", return_value=fake_entry), \
             mock.patch.object(_ksr._KANDINSKY_UPSCALER_POOL, "release"):
            _ksr.run_kandinsky_latent_upscaler(
                _FakeLib(events), lu_path="fake_lu.safetensors", available_scales=frozenset({2}),
                latent_tile=_FakeTensor((1, 64, 1, 2, 2), torch.float16, cuda0),
                tiling_scale=2, target_latent_t=1, target_latent_h=4, target_latent_w=4,
                device_id=0, lu_create_config={"offload_mode": "auto", "vram_budget_mb": 0, "target_scale": "auto"},
                torch_mod=ft_lu, peer_ctxs=((xfm_lu, "xfm"), (vae_lu, "vae")),
            )
        self.assertEqual(events, [("xfm", u64_max), ("capi_lu_run",)])

        # (4) Raw handle fallback (no .unload_vram method) uses qf_xfm_unload_vram(u64_max) / qf_vae_unload_vram(0) / qf_upscaler_unload_vram(0)
        events.clear()
        ft_raw, _ = _make_fake_torch([16 * MiB, 16 * MiB])
        raw_xfm = types.SimpleNamespace(xfm=ctypes.c_void_p(0x55))
        raw_vae = types.SimpleNamespace(vae=ctypes.c_void_p(0x66))
        raw_lu = types.SimpleNamespace(handle=ctypes.c_void_p(0x77))
        lu_peer = _PeerHandle("lu", events, attr_name="handle", ptr=0x88)
        self.assertTrue(
            _ksr._ensure_stage_cuda_headroom(
                _FakeLib(events), peer_ctx=raw_xfm, peer_kind="xfm", device=cuda0, min_bytes=1024, torch_mod=ft_raw
            )
        )
        self.assertTrue(
            _ksr._ensure_stage_cuda_headroom(
                _FakeLib(events), peer_ctx=raw_vae, peer_kind="vae", device=cuda0, min_bytes=1024, torch_mod=ft_raw
            )
        )
        self.assertTrue(
            _ksr._ensure_stage_cuda_headroom(
                _FakeLib(events), peer_ctx=raw_lu, peer_kind="lu", device=cuda0, min_bytes=1024, torch_mod=ft_raw
            )
        )
        self.assertTrue(
            _ksr._ensure_stage_cuda_headroom(
                _FakeLib(events), peer_ctx=lu_peer, peer_kind="lu", device=cuda0, min_bytes=1024, torch_mod=ft_raw
            )
        )
        self.assertEqual(
            events,
            [("raw_xfm_unload", u64_max), ("raw_vae_unload", 0), ("raw_lu_unload", 0), ("lu", 0)],
        )

        # (5) Negative: ample VRAM (8 GiB) & empty_cache-sufficient & CPU device -> ZERO sibling offloads
        events.clear()
        ft_ample, st_ample = _make_fake_torch([8 * GiB])
        self.assertFalse(
            _ksr._ensure_stage_cuda_headroom(
                _FakeLib(events), peer_ctx=xfm, peer_kind="xfm", device=cuda0, min_bytes=MiB, torch_mod=ft_ample
            )
        )
        self.assertEqual(events, [])
        self.assertEqual(st_ample["empty_calls"], 0)

        ft_flush, st_flush = _make_fake_torch([16 * MiB, 4 * GiB])
        self.assertFalse(
            _ksr._ensure_stage_cuda_headroom(
                _FakeLib(events), peer_ctx=xfm, peer_kind="xfm", device=cuda0, min_bytes=MiB, torch_mod=ft_flush
            )
        )
        self.assertEqual(events, [])
        self.assertEqual(st_flush["empty_calls"], 1)

        self.assertFalse(
            _ksr._ensure_stage_cuda_headroom(
                _FakeLib(events), peer_ctx=xfm, peer_kind="xfm", device=cpu_dev, min_bytes=MiB, torch_mod=ft_ample
            )
        )
        self.assertEqual(events, [])

        # (6) Transient CUDA OOM on staging retries once after sibling offload; persistent OOM fails closed
        events.clear()
        ft_oom, st_oom = _make_fake_torch([8 * GiB])
        to_calls = [0]

        def _transient_to(_dev, _dt):
            to_calls[0] += 1
            if to_calls[0] == 1:
                raise _FakeOOM("CUDA error: out of memory")

        px_oom = _FakeTensor((1, 3, 1, 16, 16), torch.float32, cpu_dev)
        px_oom.to_hook = _transient_to
        with mock.patch.object(_qfe, "has_native_vae_encode_api", return_value=False):
            _ksr._native_vae_encode(
                _FakeLib(events), vae, px_oom,
                c_lat=16, t_lat=1, h_lat=2, w_lat=2,
                act_dtype=torch.float16, step_device=cuda0, torch_mod=ft_oom,
                peer_ctx=xfm, peer_kind="xfm",
            )
        self.assertEqual(to_calls[0], 2)
        self.assertEqual(st_oom["empty_calls"], 1)
        self.assertEqual(events, [("xfm", u64_max), ("capi_encode",)])

        events.clear()
        to_calls[0] = 0

        def _persistent_to(_dev, _dt):
            to_calls[0] += 1
            raise RuntimeError("CUDA error: out of memory")

        px_oom.to_hook = _persistent_to
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            _ksr._native_vae_encode(
                _FakeLib(events), vae, px_oom,
                c_lat=16, t_lat=1, h_lat=2, w_lat=2,
                act_dtype=torch.float16, step_device=cuda0, torch_mod=ft_oom,
                peer_ctx=xfm, peer_kind="xfm",
            )
        self.assertEqual(to_calls[0], 2)
        self.assertEqual(events, [("xfm", u64_max)])

        # (7) Non-OOM staging error propagates immediately with 0 offloads
        events.clear()
        to_calls[0] = 0

        def _bad_arg(_dev, _dt):
            to_calls[0] += 1
            raise ValueError("bad dtype")

        px_oom.to_hook = _bad_arg
        with self.assertRaisesRegex(ValueError, "bad dtype"):
            _ksr._native_vae_encode(
                _FakeLib(events), vae, px_oom,
                c_lat=16, t_lat=1, h_lat=2, w_lat=2,
                act_dtype=torch.float16, step_device=cuda0, torch_mod=ft_oom,
                peer_ctx=xfm, peer_kind="xfm",
            )
        self.assertEqual(to_calls[0], 1)
        self.assertEqual(events, [])

        # (8) Elementwise (z_raw.float() - vae_shift) * vae_scale in _run_imagesr_sample:
        #     transient OOM offloads xfm_ctx and retries; persistent OOM falls back cleanly to CPU
        raw_vals = torch.full((1, 16, 1, 2, 2), 2.5, dtype=torch.float32)
        events.clear()
        fl_calls = [0]

        def _fl_transient(t):
            if getattr(t.device, "type", None) == "cuda":
                fl_calls[0] += 1
                if fl_calls[0] == 1:
                    raise _FakeOOM("CUDA error: out of memory")

        z_fake = _FakeTensor((1, 16, 1, 2, 2), torch.float16, cuda0, raw_vals, real_cpu_float=True)
        z_fake.float_hook = _fl_transient
        ft_ew, _ = _make_fake_torch([8 * GiB])
        xfm_ew = _PeerHandle("xfm", events)
        out_retry = _ksr._run_with_cuda_oom_recovery(
            lambda: (z_fake.float() - 0.5) * 0.3611,
            lib=_FakeLib(events),
            peers=((xfm_ew, "xfm"),),
            device=cuda0,
            torch_mod=ft_ew,
            cpu_fallback=lambda: (z_fake.cpu().float() - 0.5) * 0.3611,
        )
        self.assertEqual(fl_calls[0], 2)
        self.assertEqual(events, [("xfm", u64_max)])
        self.assertEqual(out_retry.device, cuda0)
        self.assertTrue(torch.allclose(out_retry._data, (raw_vals - 0.5) * 0.3611))

        events.clear()
        fl_calls[0] = 0

        def _fl_persist(t):
            if getattr(t.device, "type", None) == "cuda":
                fl_calls[0] += 1
                raise RuntimeError("CUDA error: out of memory")

        z_fake.float_hook = _fl_persist
        out_cpu = _ksr._run_with_cuda_oom_recovery(
            lambda: (z_fake.float() - 0.5) * 0.3611,
            lib=_FakeLib(events),
            peers=((xfm_ew, "xfm"),),
            device=cuda0,
            torch_mod=ft_ew,
            cpu_fallback=lambda: (z_fake.cpu().float() - 0.5) * 0.3611,
        )
        self.assertEqual(fl_calls[0], 2)
        self.assertEqual(events, [("xfm", u64_max)])
        self.assertEqual(out_cpu.device, cpu_dev)
        self.assertTrue(torch.allclose(out_cpu, (raw_vals - 0.5) * 0.3611))

        # (9) Multi-GPU guard: vae_device != step_device prevents cross-device sibling offload
        events.clear()
        ft_mg, _ = _make_fake_torch([16 * MiB, 16 * MiB])
        mf_img = _ksr._imagesr_manifest()
        pipe_mg = {
            "manifest": mf_img,
            "variant": "base_4b",
            "primary_device_id": 0,
            "vae_device_id": 1,
            "_lib": _FakeLib(events),
            "_xfm_ctx": _PeerHandle("xfm", events, attr_name="xfm", ptr=0x11),
            "_vae_ctx": _PeerHandle("vae", events, attr_name="vae", ptr=0x22),
        }
        with mock.patch.object(_qfe, "has_native_vae_encode_api", return_value=False), \
             mock.patch.object(_qfe, "has_native_vae_api", return_value=False), \
             mock.patch.object(_ksr._vsr_exec, "_resolve_vsr_compute_dtype", return_value=torch.float16), \
             mock.patch.object(_ksr, "imagesr_boundary_window", return_value=torch.ones((256, 256), dtype=torch.float32)), \
             mock.patch.object(_ksr, "_native_vae_encode", wraps=_ksr._native_vae_encode) as enc_spy, \
             mock.patch.object(_ksr, "_native_vae_decode", wraps=_ksr._native_vae_decode) as dec_spy, \
             mock.patch.object(_ksr, "_native_dit_session_steps", wraps=_ksr._native_dit_session_steps) as dit_spy:
            ft_mg.nn = types.SimpleNamespace(
                functional=types.SimpleNamespace(
                    interpolate=lambda x, **_kw: x,
                    pad=lambda x, *_a, **_kw: x,
                )
            )
            mg_out = _ksr._run_imagesr_sample(
                _FakeTensor((1, 3, 256, 256), torch.float32, cpu_dev),
                pipe=pipe_mg,
                factor=1,
                timestep=0.1,
                tile_size=256,
                tile_overlap=0,
                color_mode="none",
                torch_mod=ft_mg,
            )
        self.assertEqual(mg_out.device, cpu_dev)
        self.assertIsNone(enc_spy.call_args.kwargs["peer_ctx"])
        self.assertIsNone(dec_spy.call_args.kwargs["peer_ctx"])
        self.assertIsNone(dit_spy.call_args.kwargs["peer_ctx"])
        self.assertFalse(any(e[0] in ("xfm", "vae") for e in events))

        # (10) Post-decode out_px.float() persistent OOM falls back to CPU cleanly
        events.clear()
        orig_zeros = ft_ew.zeros

        def _zeros_with_oom_px(shape, dtype=torch.float16, device=cpu_dev):
            t = orig_zeros(shape, dtype=dtype, device=device)
            if tuple(shape) == (1, 1, 16, 16, 3):
                t._data = torch.full(shape, 0.5, dtype=torch.float32)
                t.float_hook = _fl_persist
                t.real_cpu_float = True
            return t

        ft_ew.zeros = _zeros_with_oom_px
        with mock.patch.object(_qfe, "has_native_vae_api", return_value=False):
            dec_out = _ksr._native_vae_decode(
                _FakeLib(events), vae, _FakeTensor((1, 16, 1, 2, 2), torch.float32, cpu_dev),
                out_t=1, out_h=16, out_w=16, pixel_channels=3,
                act_dtype=torch.float16, step_device=cuda0, torch_mod=ft_ew,
                peer_ctx=xfm, peer_kind="xfm",
            )
        self.assertEqual(dec_out.device, cpu_dev)
        self.assertEqual(tuple(dec_out.shape), (1, 3, 1, 16, 16))
        self.assertTrue(torch.allclose(dec_out, torch.full((1, 3, 1, 16, 16), 0.5)))
        self.assertEqual(events, [("capi_decode",), ("xfm", u64_max)])

    def test_c17_base4b_three_phase_tile_batching_parity_and_host_staging(self):
        """Base 4B runs all encodes -> all DiT steps -> all decodes with exact bit parity & CPU latent staging."""
        mf = _ksr._imagesr_manifest()
        vcfg = mf["vsr_config"]
        scale_f = float(vcfg["vae_scaling_factor"])
        shift_f = float(vcfg["vae_shift_factor"])

        gen = torch.Generator().manual_seed(2026)
        # 1) 2x2 overlapping tiles with factor=2 (input 192x192 -> lq_tile=128, stride=96, 4 tiles; out 384x384)
        sample_nchw = torch.rand((1, 3, 192, 192), generator=gen, dtype=torch.float32)
        factor = 2
        tile_size = 256
        tile_overlap = 64
        _, t_val = _ksr.resolve_imagesr_timestep("x2", creativity=4, manifest=mf)

        ops: list[str] = []

        def _nonconst_runner(op, tensor, **kwargs):
            ops.append(op)
            if op == "encode":
                h_l, w_l = int(kwargs["h_lat"]), int(kwargs["w_lat"])
                small = F.interpolate(tensor[:, :, 0], size=(h_l, w_l), mode="area")
                return small.mean(dim=1, keepdim=True).repeat(1, 16, 1, 1).unsqueeze(2)
            if op == "dit_step":
                self.assertEqual(int(tensor.shape[0]), 1)
                return 0.15 * tensor + 0.05 * torch.sin(tensor)
            if op == "decode":
                out_h, out_w = int(kwargs["out_h"]), int(kwargs["out_w"])
                up = F.interpolate(tensor[:, :3, 0], size=(out_h, out_w), mode="nearest")
                return up.unsqueeze(2)
            raise AssertionError(op)

        pipe = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf, "_runner": _nonconst_runner}
        got = _ksr._run_imagesr_sample(
            sample_nchw,
            pipe=pipe,
            factor=factor,
            timestep=t_val,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            color_mode="none",
            torch_mod=torch,
        )
        # Strictly 4x encode -> 4x dit_step -> 4x decode (1 round-trip instead of interleaved per-tile swaps)
        self.assertEqual(ops, ["encode"] * 4 + ["dit_step"] * 4 + ["decode"] * 4)

        # Compute exact interleaved per-tile reference baseline and assert bit-exact max_abs == 0.0
        lq_tile = tile_size // factor
        stride = max(1, int(round(float(lq_tile) * (1.0 - float(tile_overlap) / float(tile_size)))))
        tops = _ksr.imagesr_tile_positions(192, lq_tile, stride)
        lefts = _ksr.imagesr_tile_positions(192, lq_tile, stride)
        eps_w = float(vcfg["weight_clamp_eps"])
        acc = torch.zeros((1, 3, 192 * factor, 192 * factor), dtype=torch.float32)
        weights = torch.zeros((1, 1, 192 * factor, 192 * factor), dtype=torch.float32)
        ref_ops: list[str] = []

        def _ref_runner(op, tensor, **kwargs):
            ref_ops.append(op)
            if op == "encode":
                small = F.interpolate(tensor[:, :, 0], size=(kwargs["h_lat"], kwargs["w_lat"]), mode="area")
                return small.mean(dim=1, keepdim=True).repeat(1, 16, 1, 1).unsqueeze(2)
            if op == "dit_step":
                return 0.15 * tensor + 0.05 * torch.sin(tensor)
            if op == "decode":
                return F.interpolate(tensor[:, :3, 0], size=(kwargs["out_h"], kwargs["out_w"]), mode="nearest").unsqueeze(2)
            raise AssertionError(op)

        for ri, top in enumerate(tops):
            for ci, left in enumerate(lefts):
                tile = sample_nchw[:, :, top : top + lq_tile, left : left + lq_tile]
                tile = F.interpolate(tile, size=(tile_size, tile_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                z_raw = _ref_runner("encode", tile.unsqueeze(2), h_lat=tile_size // 8, w_lat=tile_size // 8)
                z_lq = (z_raw.float() - shift_f) * scale_f
                v_pred = _ref_runner("dit_step", z_lq, sigma=t_val)
                z_hr = z_lq - float(t_val) * v_pred.float()
                pred = _ref_runner("decode", (z_hr.float() / scale_f) + shift_f, out_h=tile_size, out_w=tile_size)[:, :, 0]
                win = _ksr.imagesr_boundary_window(
                    tile_size, tile_size,
                    top=(ri == 0), bottom=(ri == len(tops) - 1),
                    left=(ci == 0), right=(ci == len(lefts) - 1),
                    flat_y=False, flat_x=False,
                    device=torch.device("cpu"), torch_mod=torch,
                )[None, None]
                ty, tx = top * factor, left * factor
                acc[:, :, ty : ty + tile_size, tx : tx + tile_size] += pred * win
                weights[:, :, ty : ty + tile_size, tx : tx + tile_size] += win
        ref = (acc / weights.clamp_min(eps_w)).permute(0, 2, 3, 1)[0].clamp(0.0, 1.0)
        self.assertEqual(ref_ops, ["encode", "dit_step", "decode"] * 4)
        self.assertEqual(float((got - ref).abs().max().item()), 0.0)

        # 2) Verify CUDA latents from Phase 1 and Phase 2 are staged to CPU before entering next phase
        cuda0 = types.SimpleNamespace(type="cuda", index=0)
        cpu_dev = torch.device("cpu")

        class _CudaLatentStub:
            def __init__(self, data, dev):
                self._data = data
                self.shape = tuple(int(d) for d in data.shape)
                self.device = dev
                self.dtype = data.dtype

            def float(self):
                return _CudaLatentStub(self._data.float(), self.device)

            def cpu(self):
                return _CudaLatentStub(self._data.clone(), cpu_dev)

            def to(self, device=None, dtype=None):
                d = self._data.to(dtype=dtype) if dtype is not None else self._data.clone()
                return _CudaLatentStub(d, self.device if device is None else device)

            def __sub__(self, other):
                rhs = other._data if isinstance(other, _CudaLatentStub) else other
                return _CudaLatentStub(self._data - rhs, self.device)

            def __add__(self, other):
                rhs = other._data if isinstance(other, _CudaLatentStub) else other
                return _CudaLatentStub(self._data + rhs, self.device)

            def __mul__(self, other):
                rhs = other._data if isinstance(other, _CudaLatentStub) else other
                return _CudaLatentStub(self._data * rhs, self.device)

            def __rmul__(self, other):
                return self.__mul__(other)

            def __truediv__(self, other):
                rhs = other._data if isinstance(other, _CudaLatentStub) else other
                return _CudaLatentStub(self._data / rhs, self.device)

        seen_dit_devs: list[str] = []
        seen_dec_devs: list[str] = []
        stage_ops: list[str] = []
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            device=torch.device,
            float32=torch.float32,
            zeros=torch.zeros,
            ones=torch.ones,
            nn=torch.nn,
        )

        def _cuda_latent_runner(op, tensor, **kwargs):
            stage_ops.append(op)
            if op == "encode":
                h_l, w_l = int(kwargs["h_lat"]), int(kwargs["w_lat"])
                return _CudaLatentStub(torch.full((1, 16, 1, h_l, w_l), 0.25, dtype=torch.float32), cuda0)
            if op == "dit_step":
                seen_dit_devs.append(str(tensor.device.type))
                return _CudaLatentStub(torch.full(tensor.shape, 0.1, dtype=torch.float32), cuda0)
            if op == "decode":
                seen_dec_devs.append(str(tensor.device.type))
                return torch.full((1, 3, 1, int(kwargs["out_h"]), int(kwargs["out_w"])), 0.5, dtype=torch.float32)
            raise AssertionError(op)

        pipe_stage = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf, "_runner": _cuda_latent_runner}
        _ = _ksr._run_imagesr_sample(
            torch.full((1, 3, 512, 512), 0.5, dtype=torch.float32),
            pipe=pipe_stage,
            factor=1,
            timestep=0.1,
            tile_size=256,
            tile_overlap=0,
            color_mode="none",
            torch_mod=fake_torch,
        )
        self.assertEqual(stage_ops, ["encode"] * 4 + ["dit_step"] * 4 + ["decode"] * 4)
        self.assertEqual(seen_dit_devs, ["cpu"] * 4)
        self.assertEqual(seen_dec_devs, ["cpu"] * 4)

    def test_c18_imagesr_color_fix_headroom_and_oom_recovery(self):
        """Color fix checks VRAM headroom without evicting its active handle, retries OOM once, and falls back to CPU."""
        import gc
        import weakref

        GiB = 1024 * 1024 * 1024
        MiB = 1024 * 1024
        u64_max = int(qf_capi.QF_UINT64_MAX)
        cuda0 = types.SimpleNamespace(type="cuda", index=0)
        cpu_dev = torch.device("cpu")
        mf = _ksr._imagesr_manifest()
        vcfg = mf["vsr_config"]

        class _FakeOOM(RuntimeError):
            pass

        class _Peer:
            def __init__(self, label, log, attr_name, ptr, dev_id=0):
                self.label = label
                self.log = log
                self.device_id = dev_id
                setattr(self, attr_name, ptr)

            def unload_vram(self, req):
                self.log.append((self.label, int(req)))
                return GiB

        def _make_torch(free_seq):
            st = {"mem_calls": 0, "empty_calls": 0, "free_seq": list(free_seq)}

            def _mem_get_info(_dev):
                idx = min(st["mem_calls"], len(st["free_seq"]) - 1)
                st["mem_calls"] += 1
                return (st["free_seq"][idx], 6 * GiB)

            def _empty_cache():
                st["empty_calls"] += 1

            ft = types.SimpleNamespace(
                Tensor=torch.Tensor,
                cuda=types.SimpleNamespace(
                    OutOfMemoryError=_FakeOOM,
                    mem_get_info=_mem_get_info,
                    empty_cache=_empty_cache,
                    is_available=lambda: True,
                ),
                device=lambda kind, idx=None: cuda0 if kind == "cuda" else cpu_dev,
                float32=torch.float32,
                float16=torch.float16,
                bfloat16=torch.bfloat16,
                isfinite=torch.isfinite,
                zeros_like=torch.zeros_like,
                tensor=torch.tensor,
                nn=torch.nn,
                stack=torch.stack,
                zeros=torch.zeros,
                ones=torch.ones,
            )
            return ft, st

        def _make_lib():
            return types.SimpleNamespace(_qf_requires_device_ptrs=True)

        gen = torch.Generator().manual_seed(99)
        sr_hwc = torch.rand((1, 128, 128, 3), generator=gen, dtype=torch.float32)
        ref_hwc = torch.rand((1, 128, 128, 3), generator=gen, dtype=torch.float32)
        cpu_expected = _color_fix.apply_vsr_color_fix_streaming(
            sr_hwc,
            ref_hwc,
            mode="wavelet",
            luminance_weight=float(vcfg["default_luminance_weight"]),
            fidelity_blend=float(vcfg["default_fidelity_blend"]),
            wavelet_levels=int(vcfg["default_wavelet_levels"]),
            lib=None,
            vae_ctx=None,
            xfm_ctx=None,
            torch_mod=torch,
            strict_dilations=True,
        )

        # (a) Tight VRAM (37 MiB free) with active vae_ctx: offloads idle xfm_ctx only (never vae_ctx)
        events: list[tuple[str, int]] = []
        vae = _Peer("vae", events, "vae", 0x11)
        xfm = _Peer("xfm", events, "xfm", 0x22)
        ft, st = _make_torch([37 * MiB, 37 * MiB, 2 * GiB])
        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", return_value=cpu_expected) as cf_spy:
            out_a = _ksr._run_imagesr_color_fix(
                sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
            )
        self.assertEqual(events, [("xfm", u64_max)])
        self.assertEqual(st["empty_calls"], 2)
        self.assertEqual(cf_spy.call_count, 1)
        self.assertTrue(torch.equal(out_a, cpu_expected))

        # (b) Tight VRAM with raw_vae=None and active xfm_ctx: offloads idle vae_ctx only (never xfm_ctx)
        events.clear()
        empty_vae = _Peer("vae", events, "vae", None)
        ft, st = _make_torch([37 * MiB, 37 * MiB, 2 * GiB])
        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", return_value=cpu_expected):
            _ = _ksr._run_imagesr_color_fix(
                sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=empty_vae, xfm_ctx=xfm,
                peer_xfm=xfm, peer_vae=empty_vae, torch_mod=ft,
            )
        self.assertEqual(events, [("vae", 0)])

        # (c) Multi-GPU guard (peer_xfm=None, peer_vae=None): 0 sibling offloads
        events.clear()
        ft, st = _make_torch([37 * MiB, 37 * MiB])
        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", return_value=cpu_expected):
            _ = _ksr._run_imagesr_color_fix(
                sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                peer_xfm=None, peer_vae=None, torch_mod=ft,
            )
        self.assertEqual(events, [])
        self.assertEqual(st["empty_calls"], 1)

        # (d) Ample VRAM (8 GiB): 0 empty_cache, 0 offloads
        events.clear()
        ft, st = _make_torch([8 * GiB])
        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", return_value=cpu_expected):
            _ = _ksr._run_imagesr_color_fix(
                sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
            )
        self.assertEqual(events, [])
        self.assertEqual(st["empty_calls"], 0)

        # (e) Small frame (<128) strict bypass: 0 headroom checks, 0 offloads
        events.clear()
        small_hwc = sr_hwc[:, :64, :64, :]
        ft, st = _make_torch([1 * MiB])
        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", return_value=small_hwc):
            _ = _ksr._run_imagesr_color_fix(
                small_hwc, small_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
            )
        self.assertEqual(events, [])
        self.assertEqual(st["mem_calls"], 0)
        self.assertEqual(st["empty_calls"], 0)

        # (f) Aliasing guard: if peer_xfm is the active vae_ctx handle, never offload it
        events.clear()
        ft, st = _make_torch([37 * MiB, 37 * MiB])
        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", return_value=cpu_expected):
            _ = _ksr._run_imagesr_color_fix(
                sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=vae, xfm_ctx=vae,
                peer_xfm=vae, peer_vae=vae, torch_mod=ft,
            )
        self.assertEqual(events, [])

        # (g) Transient CUDA OOM: offloads idle xfm_ctx, retries once, succeeds
        events.clear()
        ft, st = _make_torch([8 * GiB])
        cf_calls = [0]

        def _transient_cf(*args, **kwargs):
            cf_calls[0] += 1
            if cf_calls[0] == 1:
                raise _FakeOOM("CUDA out of memory. Tried to allocate 12.00 MiB (37.44 MiB free)")
            return cpu_expected

        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", side_effect=_transient_cf):
            out_g = _ksr._run_imagesr_color_fix(
                sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
            )
        self.assertEqual(cf_calls[0], 2)
        self.assertEqual(events, [("xfm", u64_max)])
        self.assertEqual(st["empty_calls"], 1)
        self.assertTrue(torch.equal(out_g, cpu_expected))

        # (h) Persistent CUDA OOM: retries once, then falls back cleanly to pure CPU color_fix
        events.clear()
        ft, st = _make_torch([8 * GiB])
        orig_cf = _color_fix.apply_vsr_color_fix_streaming
        persist_calls: list[dict[str, object]] = []

        def _persist_cf(*args, **kwargs):
            persist_calls.append({"lib": kwargs.get("lib"), "vae_ctx": kwargs.get("vae_ctx"), "xfm_ctx": kwargs.get("xfm_ctx")})
            if kwargs.get("lib") is not None:
                raise RuntimeError("CUDA out of memory. Tried to allocate 12.00 MiB (37.44 MiB free)")
            return orig_cf(*args, **kwargs)

        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", side_effect=_persist_cf):
            out_h = _ksr._run_imagesr_color_fix(
                sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
            )
        self.assertEqual(len(persist_calls), 3)
        self.assertIsNotNone(persist_calls[0]["lib"])
        self.assertIsNotNone(persist_calls[1]["lib"])
        self.assertIsNone(persist_calls[2]["lib"])
        self.assertIsNone(persist_calls[2]["vae_ctx"])
        self.assertIsNone(persist_calls[2]["xfm_ctx"])
        self.assertEqual(events, [("xfm", u64_max)])
        self.assertEqual(out_h.device, cpu_dev)
        self.assertEqual(out_h.dtype, torch.float32)
        self.assertEqual(float((out_h - cpu_expected).abs().max().item()), 0.0)

        # (i) Non-OOM error raises immediately with 0 offloads and 0 retries
        events.clear()
        ft, st = _make_torch([8 * GiB])
        non_oom_calls = [0]

        def _non_oom_cf(*args, **kwargs):
            non_oom_calls[0] += 1
            raise RuntimeError("invalid color mode")

        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", side_effect=_non_oom_cf):
            with self.assertRaisesRegex(RuntimeError, "invalid color mode"):
                _ksr._run_imagesr_color_fix(
                    sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                    lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                    peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
                )
        self.assertEqual(non_oom_calls[0], 1)
        self.assertEqual(events, [])

        # (j) Retry non-OOM error propagates immediately (does NOT swallow into cpu_fallback)
        events.clear()
        ft, st = _make_torch([8 * GiB])
        retry_bad_calls = [0]

        def _oom_then_bad_cf(*args, **kwargs):
            retry_bad_calls[0] += 1
            if retry_bad_calls[0] == 1:
                raise _FakeOOM("CUDA out of memory")
            raise RuntimeError("CA_INVALID_ARG")

        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", side_effect=_oom_then_bad_cf):
            with self.assertRaisesRegex(RuntimeError, "CA_INVALID_ARG"):
                _ksr._run_imagesr_color_fix(
                    sr_hwc, ref_hwc, color_mode="wavelet", vcfg=vcfg,
                    lib=_make_lib(), vae_ctx=vae, xfm_ctx=xfm,
                    peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
                )
        self.assertEqual(retry_bad_calls[0], 2)

        # (k) End-to-end _run_imagesr_sample wiring survives persistent OOM in color_fix via CPU fallback
        sample_e2e = torch.rand((1, 3, 128, 128), generator=torch.Generator().manual_seed(7), dtype=torch.float32)
        e2e_calls: list[bool] = []
        e2e_events: list[tuple[str, int]] = []
        e2e_vae = _Peer("vae", e2e_events, "vae", 0x33)
        e2e_xfm = _Peer("xfm", e2e_events, "xfm", 0x44)
        ft_e2e, _ = _make_torch([8 * GiB])

        def _e2e_cf(*args, **kwargs):
            e2e_calls.append(kwargs.get("lib") is not None)
            if kwargs.get("lib") is not None:
                raise _FakeOOM("CUDA out of memory")
            return orig_cf(*args, **kwargs)

        def _e2e_runner(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 16, 1, kwargs["h_lat"], kwargs["w_lat"]), 0.2, dtype=torch.float32)
            if op == "dit_step":
                return torch.full_like(tensor, 0.05)
            if op == "decode":
                return torch.full((1, 3, 1, kwargs["out_h"], kwargs["out_w"]), 0.6, dtype=torch.float32)
            raise AssertionError(op)

        e2e_pipe = {
            "family": "kandinsky_imagesr",
            "variant": "base_4b",
            "manifest": mf,
            "_runner": _e2e_runner,
            "_lib": _make_lib(),
            "_vae_ctx": e2e_vae,
            "_xfm_ctx": e2e_xfm,
        }
        with mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True), \
             mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", side_effect=_e2e_cf):
            out_e2e = _ksr._run_imagesr_sample(
                sample_e2e, pipe=e2e_pipe, factor=1, timestep=0.1,
                tile_size=256, tile_overlap=0, color_mode="wavelet", torch_mod=ft_e2e,
            )
        self.assertEqual(e2e_calls, [True, True, False])
        self.assertEqual(e2e_events, [("xfm", u64_max)])
        self.assertEqual(tuple(out_e2e.shape), (128, 128, 3))
        self.assertEqual(out_e2e.device, cpu_dev)

        # (l) First OOM exception frame locals are released BEFORE empty_cache() and retry
        class _TrackObj:
            pass

        holder_ref: list[weakref.ReferenceType[_TrackObj]] = []
        alive_at_empty: list[bool] = []
        attempt = [0]

        def _empty_probe():
            gc.collect()
            alive_at_empty.append(holder_ref[0]() is not None)

        ft_rel, _ = _make_torch([8 * GiB])
        ft_rel.cuda.empty_cache = _empty_probe

        def _failing_op():
            attempt[0] += 1
            if attempt[0] == 1:
                tmp = _TrackObj()
                holder_ref.append(weakref.ref(tmp))
                raise _FakeOOM("CUDA out of memory")
            return "ok"

        res_rel = _ksr._run_with_cuda_oom_recovery(
            _failing_op, lib=_make_lib(), peers=(), device=cuda0, torch_mod=ft_rel,
        )
        self.assertEqual(res_rel, "ok")
        self.assertEqual(alive_at_empty, [False])

    def test_c19_r6_color_fix_oom_status3_limits_overlap64_skip_ref_and_lab_oklab(self):
        # 1) Item 4: qf_vsr_color_fix status 3 (empty & abbreviated diagnostic) triggers offload+retry+CPU fallback; status 1 raises immediately
        mf_i = _ksr._imagesr_manifest()
        vcfg_i = mf_i["vsr_config"]
        cuda0 = torch.device("cuda", 0)
        cpu_dev = torch.device("cpu")
        u64_max = _ksr._qf_capi.QF_UINT64_MAX

        class _FakePeer:
            def __init__(self, tag, events):
                self._tag = tag
                self._events = events
                self.vae = 1 if tag == "vae" else None
                self.xfm = 1 if tag == "xfm" else None
                self.device_id = 0

            def unload_vram(self, req):
                self._events.append((self._tag, req))
                return 1

        def _make_fake_torch(free_bytes=8 * 1024**3):
            def _empty_cache():
                pass

            cuda_ns = types.SimpleNamespace(
                is_available=lambda: True,
                mem_get_info=lambda _d=None: (free_bytes, 16 * 1024**3),
                empty_cache=_empty_cache,
                OutOfMemoryError=type("_FakeOOM", (RuntimeError,), {}),
            )
            return types.SimpleNamespace(
                Tensor=torch.Tensor,
                float32=torch.float32,
                float16=torch.float16,
                bfloat16=torch.bfloat16,
                cuda=cuda_ns,
                nn=torch.nn,
                zeros=torch.zeros,
                zeros_like=torch.zeros_like,
                ones=torch.ones,
                arange=torch.arange,
                cos=torch.cos,
                cat=torch.cat,
                where=torch.where,
                sign=torch.sign,
                isfinite=torch.isfinite,
                tensor=torch.tensor,
                device=lambda x: cpu_dev if x == "cpu" else torch.device(x),
            )

        sr_128 = torch.full((1, 128, 128, 3), 0.5)
        ref_128 = torch.full((1, 128, 128, 3), 0.6)
        cpu_expected = _color_fix.apply_vsr_color_fix_streaming(
            sr_128, ref_128, mode="wavelet", lib=None, strict_dilations=True, torch_mod=torch,
        )

        for status_code, last_err_bytes, expect_fallback in (
            (3, b"", True),
            (3, b"QF_ERR_OOM", True),
            (1, b"invalid color mode", False),
            (1, b"QF_ERR_OOM misleading diagnostic text", False),
            (1, b"CUDA out of memory", False),
        ):
            events = []
            calls = []
            xfm = _FakePeer("xfm", events)
            vae = _FakePeer("vae", events)
            ft = _make_fake_torch()

            def _vsr_cf(_p, _st=status_code, _calls=calls):
                _calls.append(1)
                return _st

            mock_lib = _make_mock_native_lib()
            mock_lib.qf_vsr_color_fix = _vsr_cf
            mock_lib.qf_last_error = lambda _b=last_err_bytes: _b
            with (
                mock.patch.object(_ksr._vabi, "has_vsr_capi", return_value=True),
                mock.patch.object(_ksr._vabi, "_resolve_vsr_step_device", return_value=cuda0),
                mock.patch.object(_ksr._vabi, "_device_key", return_value=("same", 0)),
                mock.patch.object(_ksr._vabi, "_cuda_stream_ptr", return_value=0),
            ):
                if expect_fallback:
                    out = _ksr._run_imagesr_color_fix(
                        sr_128, ref_128, color_mode="wavelet", vcfg=vcfg_i,
                        lib=mock_lib, vae_ctx=vae, xfm_ctx=xfm,
                        peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
                    )
                    self.assertEqual(len(calls), 2, f"status={status_code} err={last_err_bytes!r}")
                    self.assertEqual(events, [("xfm", u64_max)])
                    self.assertTrue(torch.equal(out, cpu_expected))
                else:
                    with self.assertRaisesRegex(RuntimeError, r"\(status 1\)"):
                        _ksr._run_imagesr_color_fix(
                            sr_128, ref_128, color_mode="wavelet", vcfg=vcfg_i,
                            lib=mock_lib, vae_ctx=vae, xfm_ctx=xfm,
                            peer_xfm=xfm, peer_vae=vae, torch_mod=ft,
                        )
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(events, [])

        # 2) Item 5: 16x16385 input rejected on ImageSR & VSR; Base 4B >4096 tiles rejected before VAE/DiT
        def _never_runner(op, *_a, **_kw):
            raise AssertionError(f"runner must not be called on rejected input ({op})")

        img_node = _ksr.QuantFuncKandinskyImageSRUpscale()
        vsr_node = _ksr.QuantFuncKandinskyVideoSRUpscale()
        bad_img_pipe = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf_i, "_runner": _never_runner}
        bad_vsr_pipe = {"family": "kandinsky_vsr", "manifest": _ksr._vsr_manifest(), "_runner": _never_runner}
        tall = torch.zeros((1, 16, 16385, 3), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "max_resolution=16384"):
            img_node.upscale(bad_img_pipe, tall, scale="x1", creativity=4, tile_size=256, tile_overlap=0, color_correction="none")
        with self.assertRaisesRegex(ValueError, "max_resolution=16384"):
            vsr_node.upscale(bad_vsr_pipe, tall, scale="2x", seed=0, steps=2)
        with self.assertRaisesRegex(ValueError, "max_planned_tiles=4096"):
            img_node.upscale(
                bad_img_pipe,
                torch.zeros((1, 540, 960, 3), dtype=torch.float32),
                scale="x4",
                creativity=4,
                tile_size=1024,
                tile_overlap=1008,
                color_correction="none",
            )

        # Flash 2B & Video SR enforce the exact same shared 4,096 planned-tile cap before first encode
        bad_flash_pipe = {"family": "kandinsky_imagesr", "variant": "flash_2b", "manifest": mf_i, "_runner": _never_runner}
        with self.assertRaisesRegex(ValueError, "max_planned_tiles=4096"):
            img_node.upscale(
                bad_flash_pipe,
                torch.zeros((1, 540, 960, 3), dtype=torch.float32),
                scale="x4",
                creativity=4,
                tile_size=1024,
                tile_overlap=1008,
                color_correction="none",
            )
        vsr_tile_mf = copy.deepcopy(_ksr._vsr_manifest())
        vsr_tile_mf["vsr_config"]["temporal_scale"] = 1
        vsr_tile_mf["vsr_config"]["lq_noise_scale"] = 0.0
        bad_vsr_tile_pipe = {
            "family": "kandinsky_vsr",
            "manifest": vsr_tile_mf,
            "_runner": _never_runner,
            "n_grid": 1,
            "out_channels": 64,
            "is_distilled": False,
            "sampling_settings": {"nfe": 2, "shift": 5.0, "eps": 1e-6, "final_step_size_scale": 0.5, "num_policy_substeps": 128, "euler_shift": 5.0},
            "latent_upscaler_path": None,
            "available_lu_scales": frozenset(),
            "lu_create_config": {},
        }
        with self.assertRaisesRegex(ValueError, "max_planned_tiles=4096"):
            vsr_node.upscale(
                bad_vsr_tile_pipe,
                torch.zeros((1, 1152, 1152, 3), dtype=torch.float32),
                scale="4x",
                seed=0,
                steps=2,
                overlap=0.9,
            )

        # Positive boundaries: 16x16384 input allowed on Flash 2B; exact 4,096 tiles allowed on Flash 2B & VSR
        class _StopAtEncode(RuntimeError):
            pass

        def _stop_on_encode(op, *_a, **_kw):
            raise _StopAtEncode(op)

        ok_limit_flash = {"family": "kandinsky_imagesr", "variant": "flash_2b", "manifest": mf_i, "_runner": _stop_on_encode}
        with self.assertRaises(_StopAtEncode):
            img_node.upscale(ok_limit_flash, tall[:, :, :16384, :], scale="x1", creativity=4, tile_size=256, tile_overlap=0, color_correction="none")
        with self.assertRaises(_StopAtEncode):
            img_node.upscale(ok_limit_flash, torch.zeros((1, 1264, 1264, 3), dtype=torch.float32), scale="x1", creativity=4, tile_size=256, tile_overlap=240, color_correction="none")
        ok_limit_vsr = dict(bad_vsr_tile_pipe, _runner=_stop_on_encode)
        with self.assertRaises(_StopAtEncode):
            vsr_node.upscale(ok_limit_vsr, torch.zeros((1, 1136, 1136, 3), dtype=torch.float32), scale="4x", seed=0, steps=2, overlap=0.9)
        _ksr._check_planned_tile_limit(64, 64, label="test", detail="exact")
        with self.assertRaisesRegex(ValueError, "max_planned_tiles=4096"):
            _ksr._check_planned_tile_limit(64, 65, label="test", detail="over")

        # 3) Item 8: VSR window_overlap=64 boundary (250f/241/64 passes; overlap=72 and 65/64 fail)
        def _const_vsr_runner(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 64, tensor.shape[2], tensor.shape[3] // 16, tensor.shape[4] // 16), 0.5)
            if op == "dit_step":
                return torch.zeros((1, 64, tensor.shape[2], tensor.shape[3], tensor.shape[4]), dtype=torch.float32)
            if op == "decode":
                out_t = int(kwargs["out_t"])
                return torch.full((1, 3, out_t, tensor.shape[3] * 16, tensor.shape[4] * 16), 0.5)
            raise AssertionError(op)

        ok_vsr_mf = copy.deepcopy(_ksr._vsr_manifest())
        ok_vsr_mf["vsr_config"]["temporal_scale"] = 1
        ok_vsr_mf["vsr_config"]["lq_noise_scale"] = 0.0
        ok_vsr_mf["vsr_config"]["base_resolutions"] = [[32, 32]]
        ok_vsr_pipe = {
            "family": "kandinsky_vsr",
            "manifest": ok_vsr_mf,
            "_runner": _const_vsr_runner,
            "n_grid": 1,
            "out_channels": 64,
            "is_distilled": False,
            "sampling_settings": {"nfe": 2, "shift": 5.0, "eps": 1e-6, "final_step_size_scale": 0.5, "num_policy_substeps": 128, "euler_shift": 5.0},
            "latent_upscaler_path": None,
            "available_lu_scales": frozenset(),
            "lu_create_config": {},
        }
        out_ov64, _, _ = vsr_node.upscale(
            ok_vsr_pipe,
            torch.full((250, 16, 16, 3), 0.5),
            scale="2x",
            seed=0,
            steps=2,
            window_frames=241,
            window_overlap=64,
        )
        self.assertEqual(tuple(out_ov64.shape), (250, 32, 32, 3))
        for bad_wf, bad_wo in ((241, 72), (65, 64)):
            with self.assertRaises(ValueError):
                vsr_node.upscale(
                    ok_vsr_pipe,
                    torch.full((250, 16, 16, 3), 0.5),
                    scale="2x",
                    seed=0,
                    steps=2,
                    window_frames=bad_wf,
                    window_overlap=bad_wo,
                )

        # Direct planner boundaries: window_overlap=0, max_overlap+1=65 rejected, max_overlap=None allows < window_frames
        vcfg_v = ok_vsr_mf["vsr_config"]
        w_zero = qf_vsr_common.plan_temporal_windows(
            250, 121, 0,
            min_window_frames=int(vcfg_v["min_window_frames"]),
            max_window_frames=int(vcfg_v["max_window_frames"]),
            window_stride=1,
            max_overlap=64,
        )
        self.assertGreaterEqual(len(w_zero), 2)
        with self.assertRaises(ValueError):
            qf_vsr_common.plan_temporal_windows(
                250, 241, 65,
                min_window_frames=int(vcfg_v["min_window_frames"]),
                max_window_frames=int(vcfg_v["max_window_frames"]),
                window_stride=1,
                max_overlap=64,
            )
        w_unbounded = qf_vsr_common.plan_temporal_windows(
            250, 241, 65,
            min_window_frames=int(vcfg_v["min_window_frames"]),
            max_window_frames=int(vcfg_v["max_window_frames"]),
            window_stride=1,
            max_overlap=None,
        )
        self.assertGreaterEqual(len(w_unbounded), 2)
        with self.assertRaises(ValueError):
            qf_vsr_common.plan_temporal_windows(
                250, 241, 241,
                min_window_frames=int(vcfg_v["min_window_frames"]),
                max_window_frames=int(vcfg_v["max_window_frames"]),
                window_stride=1,
                max_overlap=None,
            )

        # 4) Item 10: Base 4B auto/none skips full-res bicubic ref_hr interpolate; wavelet still calls it
        def _id_img_runner(op, tensor, **kwargs):
            if op == "encode":
                return torch.full((1, 16, 1, tensor.shape[3] // 8, tensor.shape[4] // 8), 0.6)
            if op == "dit_step":
                return torch.zeros_like(tensor)
            if op == "decode":
                return torch.full((1, 3, 1, tensor.shape[3] * 8, tensor.shape[4] * 8), 0.6)
            raise AssertionError(op)

        pipe_4b = {"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": mf_i, "_runner": _id_img_runner}
        src_small = torch.full((1, 128, 128, 3), 0.4)
        full_hr_sizes = []
        orig_interp = torch.nn.functional.interpolate

        def _spy_interp(inp, *args, **kwargs):
            sz = kwargs.get("size")
            if sz == (512, 512):
                full_hr_sizes.append((tuple(inp.shape), sz))
            return orig_interp(inp, *args, **kwargs)

        with mock.patch.object(torch.nn.functional, "interpolate", side_effect=_spy_interp):
            (out_auto,) = img_node.upscale(pipe_4b, src_small, scale="x4", creativity=4, tile_size=256, tile_overlap=0, color_correction="auto")
            (out_none,) = img_node.upscale(pipe_4b, src_small, scale="x4", creativity=4, tile_size=256, tile_overlap=0, color_correction="none")
        self.assertEqual(full_hr_sizes, [], f"Base 4B auto/none must skip full-res bicubic ref_hr, got {full_hr_sizes}")
        self.assertTrue(torch.equal(out_auto, out_none))

        with mock.patch.object(torch.nn.functional, "interpolate", side_effect=_spy_interp):
            (out_wav,) = img_node.upscale(pipe_4b, src_small, scale="x4", creativity=4, tile_size=256, tile_overlap=0, color_correction="wavelet")
        self.assertEqual(len(full_hr_sizes), 1, f"Base 4B wavelet must build full-res ref_hr once, got {full_hr_sizes}")
        self.assertEqual(tuple(out_wav.shape), (1, 512, 512, 3))

        # Flash 2B with color_correction="none" still builds ref_hr once (encodes HR-resized input)
        full_hr_sizes.clear()
        pipe_flash_ref = {"family": "kandinsky_imagesr", "variant": "flash_2b", "manifest": mf_i, "_runner": _id_img_runner}
        with mock.patch.object(torch.nn.functional, "interpolate", side_effect=_spy_interp):
            (out_fl_none,) = img_node.upscale(pipe_flash_ref, src_small, scale="x4", creativity=4, tile_size=512, tile_overlap=0, color_correction="none")
        self.assertEqual(len(full_hr_sizes), 1, f"Flash 2B color_correction='none' must still build ref_hr once, got {full_hr_sizes}")
        self.assertEqual(tuple(out_fl_none.shape), (1, 512, 512, 3))

        # 5) Item 11: pure-PyTorch lab vs oklab match independent reference transforms (kills branch swap)
        gen = torch.Generator().manual_seed(2026)
        src_c = torch.rand((1, 48, 48, 3), generator=gen)
        ref_c = (torch.rand((1, 48, 48, 3), generator=gen) * torch.tensor([0.9, 0.4, 1.0])).clamp(0.0, 1.0)
        wav_c = _color_fix.apply_vsr_color_fix_streaming(src_c, ref_c, mode="wavelet", lib=None, torch_mod=torch)[0]
        out_lab = _color_fix.apply_vsr_color_fix_streaming(src_c, ref_c, mode="lab", lib=None, torch_mod=torch)
        out_oklab = _color_fix.apply_vsr_color_fix_streaming(src_c, ref_c, mode="oklab", lib=None, torch_mod=torch)
        self.assertTrue(bool(torch.isfinite(out_lab).all().item()))
        self.assertTrue(bool(torch.isfinite(out_oklab).all().item()))
        self.assertGreaterEqual(float(out_lab.min().item()), 0.0)
        self.assertLessEqual(float(out_lab.max().item()), 1.0)
        self.assertGreaterEqual(float(out_oklab.min().item()), 0.0)
        self.assertLessEqual(float(out_oklab.max().item()), 1.0)

        def _ref_align(space: str, wav_hwc: torch.Tensor, ref_hwc: torch.Tensor, luma_w: float = 0.8) -> torch.Tensor:
            eps = 1e-8
            def _to_lin(c: torch.Tensor) -> torch.Tensor:
                c01 = c.clamp(0.0, 1.0)
                return torch.where(c01 <= 0.04045, c01 / 12.92, ((c01 + 0.055) / 1.055).clamp_min(eps).pow(2.4))
            def _to_srgb(c: torch.Tensor) -> torch.Tensor:
                c01 = c.clamp(0.0, 1.0)
                return torch.where(c01 <= 0.0031308, c01 * 12.92, 1.055 * c01.clamp_min(eps).pow(1.0 / 2.4) - 0.055)
            def _fwd(rgb: torch.Tensor) -> torch.Tensor:
                lin = _to_lin(rgb)
                r, g, b = lin[..., 0:1], lin[..., 1:2], lin[..., 2:3]
                if space == "lab":
                    d3 = (6.0 / 29.0) ** 3
                    k = 1.0 / (3.0 * (6.0 / 29.0) ** 2)
                    def _f(t: torch.Tensor) -> torch.Tensor:
                        tp = t.clamp_min(0.0)
                        return torch.where(tp > d3, tp.clamp_min(eps).pow(1.0 / 3.0), tp * k + 4.0 / 29.0)
                    fx = _f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047)
                    fy = _f(0.2126729 * r + 0.7151522 * g + 0.0721750 * b)
                    fz = _f((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883)
                    return torch.cat((116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), dim=-1)
                lr = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
                mr = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
                sr = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
                l_ = torch.sign(lr) * lr.abs().clamp_min(eps).pow(1.0 / 3.0)
                m_ = torch.sign(mr) * mr.abs().clamp_min(eps).pow(1.0 / 3.0)
                s_ = torch.sign(sr) * sr.abs().clamp_min(eps).pow(1.0 / 3.0)
                return torch.cat((
                    0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                    1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                    0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
                ), dim=-1)
            def _inv(cs: torch.Tensor) -> torch.Tensor:
                c0, c1, c2 = cs[..., 0:1], cs[..., 1:2], cs[..., 2:3]
                if space == "lab":
                    d = 6.0 / 29.0
                    def _fi(t: torch.Tensor) -> torch.Tensor:
                        return torch.where(t > d, t.clamp_min(0.0).pow(3.0), 3.0 * d * d * (t - 4.0 / 29.0))
                    fy = (c0 + 16.0) / 116.0
                    x, y, z = _fi(fy + c1 / 500.0) * 0.95047, _fi(fy), _fi(fy - c2 / 200.0) * 1.08883
                    return _to_srgb(torch.cat((
                        3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
                        -0.9692660 * x + 1.8760108 * y + 0.0415560 * z,
                        0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
                    ), dim=-1))
                l_ = c0 + 0.3963377774 * c1 + 0.2158037573 * c2
                m_ = c0 - 0.1055613458 * c1 - 0.0638541728 * c2
                s_ = c0 - 0.0894841775 * c1 - 1.2914855480 * c2
                lc, mc, sc = l_ ** 3, m_ ** 3, s_ ** 3
                return _to_srgb(torch.cat((
                    4.0767416621 * lc - 3.3077115913 * mc + 0.2309699292 * sc,
                    -1.2684380046 * lc + 2.6097574011 * mc - 0.3413193965 * sc,
                    -0.0041960863 * lc - 0.7034186147 * mc + 1.7076147010 * sc,
                ), dim=-1))
            s_cs, r_cs = _fwd(wav_hwc), _fwd(ref_hwc)
            def _match(sv: torch.Tensor, rv: torch.Tensor) -> torch.Tensor:
                return ((sv - sv.mean(dim=(0, 1), keepdim=True)) / sv.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(eps)) * rv.std(dim=(0, 1), unbiased=False, keepdim=True) + rv.mean(dim=(0, 1), keepdim=True)
            adj_l = luma_w * s_cs[..., 0:1] + (1.0 - luma_w) * _match(s_cs[..., 0:1], r_cs[..., 0:1])
            return _inv(torch.cat((adj_l, _match(s_cs[..., 1:3], r_cs[..., 1:3])), dim=-1)).clamp(0.0, 1.0).unsqueeze(0)

        exp_lab = _ref_align("lab", wav_c, ref_c[0])
        exp_oklab = _ref_align("oklab", wav_c, ref_c[0])
        self.assertTrue(torch.allclose(out_lab, exp_lab, atol=1e-4), "mode='lab' must match CIE L*a*b* D65 reference")
        self.assertTrue(torch.allclose(out_oklab, exp_oklab, atol=1e-4), "mode='oklab' must match OKLab reference")
        self.assertGreater(float((out_lab - exp_oklab).abs().max().item()), 1e-3, "mode='lab' must not return OKLab")
        self.assertGreater(float((out_oklab - exp_lab).abs().max().item()), 1e-3, "mode='oklab' must not return CIE Lab")
        lab_oklab_diff = float((out_lab - out_oklab).abs().max().item())
        self.assertGreater(lab_oklab_diff, 1e-3, f"lab and oklab must differ measurably, got max_diff={lab_oklab_diff}")

    def test_imagesr_fp32_stage_io_precision_and_pre_session_empty_cache(self) -> None:
        """ImageSR preserves FP32 stage boundary I/O (zero BF16 truncation) and flushes CUDA cache pre-session."""
        # 1) Non-BF16-representable FP32 value (1/3 = 0.33333334; BF16 rounds to 0.333984375, err ~6.5e-4):
        #    Both Base 4B and Flash 2B MUST transmit QF_DTYPE_FP32 at every stage boundary and preserve
        #    FP32 precision to <1e-5 through encode -> zero-velocity DiT -> decode.
        exact_fp32_val = float(torch.tensor(1.0 / 3.0, dtype=torch.float32).item())
        bf16_round_err = abs(float(torch.tensor(exact_fp32_val, dtype=torch.bfloat16).float().item()) - exact_fp32_val)
        self.assertGreater(bf16_round_err, 5e-4, "Sanity: test value must expose BF16 truncation if regressed")

        def _zero_vel(lat_in, _sigma, _si, _ts, out_c):
            return torch.zeros((lat_in.shape[0], out_c, lat_in.shape[2], lat_in.shape[3], lat_in.shape[4]), dtype=torch.float32)

        fp32_dt = int(qf_capi.QF_DTYPE_FP32)
        for variant, tile_sz in (("base_4b", 256), ("flash_2b", 512)):
            lib = _make_mock_native_lib(dit_velocity_fn=_zero_vel)
            lib.qf_device_query_caps = lambda _d, _out: qf_capi.QF_OK
            pipe = {
                "family": "kandinsky_imagesr",
                "variant": variant,
                "manifest": _ksr._imagesr_manifest(),
                "_lib": lib,
                "_xfm_ctx": ctypes.c_void_p(301),
                "_vae_ctx": ctypes.c_void_p(302),
                "primary_device_id": 0,
                "vae_device_id": 0,
            }
            inp = torch.full((1, 16, 16, 3), exact_fp32_val, dtype=torch.float32)
            with mock.patch.object(_qfe, "query_device_caps", return_value=types.SimpleNamespace(arch_code=86)):
                (out_img,) = _ksr.QuantFuncKandinskyImageSRUpscale().upscale(
                    pipe,
                    inp,
                    scale="x1",
                    creativity=4,
                    tile_size=tile_sz,
                    tile_overlap=0,
                    color_correction="none",
                )
            for enc in lib._state["vae_encodes"]:
                self.assertEqual(enc["pixels_dtype"], fp32_dt, f"{variant}: encode pixels_dtype must be FP32")
                self.assertEqual(enc["out_dtype"], fp32_dt, f"{variant}: encode out_dtype must be FP32")
            for sb in lib._state["session_begins"]:
                self.assertEqual(sb["cond_dtype"], fp32_dt, f"{variant}: session cond_dtype must be FP32")
            for ds in lib._state["dit_steps"]:
                self.assertEqual(ds["dtype"], fp32_dt, f"{variant}: dit step dtype must be FP32")
            for dec in lib._state["vae_decodes"]:
                self.assertEqual(dec["latent_dtype"], fp32_dt, f"{variant}: decode latent_dtype must be FP32")
                self.assertEqual(dec["out_dtype"], fp32_dt, f"{variant}: decode out_dtype must be FP32")
            max_err = float((out_img.float() - exact_fp32_val).abs().max().item())
            self.assertLess(
                max_err,
                1e-5,
                f"{variant}: ImageSR stage I/O lost FP32 precision (max_err={max_err:.6g}, bf16_err={bf16_round_err:.6g})",
            )

        # 2) Pre-session torch.cuda.empty_cache() BEFORE qf_xfm_session_begin (even under ample 8 GiB VRAM),
        #    0 mid-session empty_cache() calls, and 0 calls on CPU or when CUDA is unavailable.
        GiB = 1024 * 1024 * 1024
        cuda0 = types.SimpleNamespace(type="cuda", index=0)
        cpu_dev = types.SimpleNamespace(type="cpu", index=None)

        def _run_session_probe(*, device_obj, cuda_avail: bool) -> tuple[list[str], int, int]:
            events: list[str] = []
            counts = {"empty": 0, "mid_empty_delta": 0}

            def _empty_cache() -> None:
                counts["empty"] += 1
                events.append("empty_cache")

            fake_cuda = types.SimpleNamespace(
                is_available=lambda: cuda_avail,
                mem_get_info=lambda _d: (8 * GiB, 12 * GiB),
                empty_cache=_empty_cache,
                current_stream=lambda _d=None: types.SimpleNamespace(cuda_stream=0),
            )
            fake_torch = types.SimpleNamespace(
                cuda=fake_cuda,
                float32=torch.float32,
                float16=torch.float16,
                bfloat16=torch.bfloat16,
            )

            class _OrderLib:
                def qf_default_session_begin_params(self):
                    return qf_capi.QFSessionBeginParams()

                def qf_xfm_session_begin(self, _xfm, _bp_p, out_sess_p):
                    events.append("session_begin")
                    ctypes.cast(out_sess_p, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x99
                    return qf_capi.QF_OK

                def qf_xfm_session_end(self, _sess):
                    events.append("session_end")

            def _cb(_sess):
                before = counts["empty"]
                events.append("step_callback")
                counts["mid_empty_delta"] = counts["empty"] - before
                return "ok"

            out = _ksr._native_dit_session_steps(
                _OrderLib(),
                ctypes.c_void_p(0x11),
                num_frames_lat=1,
                height_lat=4,
                width_lat=4,
                spatial_scale=8,
                temporal_scale=1,
                num_steps=2,
                act_dtype=torch.float32,
                step_device=device_obj,
                step_callback=_cb,
                torch_mod=fake_torch,
                in_channels=16,
                out_channels=16,
            )
            self.assertEqual(out, "ok")
            return events, counts["empty"], counts["mid_empty_delta"]

        # Positive: CUDA + ample 8 GiB VRAM -> empty_cache runs strictly BEFORE session_begin, 0 mid-session!
        ev_cuda, n_cuda, mid_cuda = _run_session_probe(device_obj=cuda0, cuda_avail=True)
        self.assertEqual(ev_cuda, ["empty_cache", "session_begin", "step_callback", "session_end"])
        self.assertEqual(n_cuda, 1)
        self.assertEqual(mid_cuda, 0)

        # Negative 1: CPU device -> 0 empty_cache calls
        ev_cpu, n_cpu, _ = _run_session_probe(device_obj=cpu_dev, cuda_avail=True)
        self.assertEqual(ev_cpu, ["session_begin", "step_callback", "session_end"])
        self.assertEqual(n_cpu, 0)

        # Negative 2: CUDA unavailable -> 0 empty_cache calls
        ev_nocuda, n_nocuda, _ = _run_session_probe(device_obj=cuda0, cuda_avail=False)
        self.assertEqual(ev_nocuda, ["session_begin", "step_callback", "session_end"])
        self.assertEqual(n_nocuda, 0)

    def test_teacher_steps_none_reads_sampling_settings_nfe_and_float_fps_ntsc_precision(self):
        # 1) Non-distilled Teacher + steps=None reads sampling_settings["nfe"] (default_steps fallback when absent)
        mf = copy.deepcopy(_ksr._vsr_manifest())
        mf["vsr_config"]["base_resolutions"] = [[32, 32]]

        def _make_teacher_pipe(nfe_val):
            step_records = []

            def _runner(kind, x, **kw):
                if kind == "encode":
                    return torch.zeros((1, 64, 1, 2, 2), dtype=torch.float32)
                if kind == "dit_step":
                    step_records.append(kw["total_steps"])
                    return torch.zeros((1, 64, 1, 2, 2), dtype=torch.float32)
                if kind == "decode":
                    return torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32)
                raise AssertionError(f"unexpected runner op {kind}")

            sched = {
                "shift": 5.0,
                "eps": 1e-6,
                "final_step_size_scale": 0.5,
                "num_policy_substeps": 128,
                "euler_shift": 5.0,
            }
            if nfe_val is not None:
                sched["nfe"] = nfe_val
            return (
                {
                    "family": "kandinsky_vsr",
                    "manifest": mf,
                    "_runner": _runner,
                    "n_grid": 1,
                    "out_channels": 64,
                    "is_distilled": False,
                    "sampling_settings": sched,
                    "latent_upscaler_path": None,
                    "available_lu_scales": frozenset(),
                },
                step_records,
            )

        # (a) Teacher with sampling_settings["nfe"]=6 and steps=None -> Euler runs 6-1=5 NFE
        pipe_nfe6, rec_nfe6 = _make_teacher_pipe(6)
        _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            pipe_nfe6, torch.full((1, 16, 16, 3), 0.5), scale="2x", steps=None
        )
        self.assertEqual(len(rec_nfe6), 5)
        self.assertEqual(rec_nfe6[0], 5)

        # (b) Explicit steps=4 overrides sampling_settings["nfe"]=6 -> Euler runs 4-1=3 NFE
        pipe_ovr, rec_ovr = _make_teacher_pipe(6)
        _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            pipe_ovr, torch.full((1, 16, 16, 3), 0.5), scale="2x", steps=4
        )
        self.assertEqual(len(rec_ovr), 3)
        self.assertEqual(rec_ovr[0], 3)

        # (c) Missing nfe in sampling_settings falls back to default_steps=2 -> Euler runs 2-1=1 NFE
        pipe_fb, rec_fb = _make_teacher_pipe(None)
        _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
            pipe_fb, torch.full((1, 16, 16, 3), 0.5), scale="2x", steps=None
        )
        self.assertEqual(len(rec_fb), 1)
        self.assertEqual(rec_fb[0], 1)

        # 2) Float NTSC FPS (48000/1001 = 47.952047952047955) -> exact rational Fraction(48000, 1001):
        #    2000 frames downsampled to 24000/1001 yields exact 1000 frames & exact 2002000 audio samples!
        ntsc_48 = 48000.0 / 1001.0
        ntsc_24 = 24000.0 / 1001.0
        self.assertEqual(_ksr._to_exact_fraction(ntsc_48), Fraction(48000, 1001))
        self.assertEqual(_ksr._to_exact_fraction(ntsc_24), Fraction(24000, 1001))

        frames_2k = torch.zeros((2000, 2, 2, 3), dtype=torch.float32)
        down_f, _down_a, out_fps_f, indices = _ksr.downsample_video_fps_rational(
            frames_2k, ntsc_48, target_fps=ntsc_24, manifest=mf
        )
        self.assertEqual(int(down_f.shape[0]), 1000)
        self.assertEqual(len(indices), 1000)
        self.assertEqual(out_fps_f, Fraction(24000, 1001))

        aud_in = {"waveform": torch.zeros((1, 2, 2_100_000), dtype=torch.float32), "sample_rate": 48000}
        aud_trimmed = _ksr.validate_and_trim_vsr_audio(
            aud_in, expected_frames=1000, actual_frames=1000, out_fps=ntsc_24
        )
        self.assertEqual(int(aud_trimmed["waveform"].shape[-1]), 2_002_000)

        # (d) Float exceeding 1e-6 relative error vs limit_denominator(10000) keeps exact str value
        weird_fps = 24.0 + 1.0 / 20001.0
        cand_w = Fraction(weird_fps).limit_denominator(10000)
        self.assertGreater(abs(float(cand_w) - weird_fps), 1e-6 * max(1.0, abs(weird_fps)))
        self.assertEqual(_ksr._to_exact_fraction(weird_fps), Fraction(str(weird_fps)))

        # (e) Out-of-range raw float FPS (0.9999999 < 1.0 and 240.00001 > 240.0) MUST be rejected BEFORE limit_denominator!
        for oob_fps in (0.9999999, 240.00001):
            with self.assertRaises(ValueError):
                _ksr.downsample_video_fps_rational(
                    torch.zeros((4, 2, 2, 3), dtype=torch.float32), oob_fps, manifest=mf
                )
        with self.assertRaises(ValueError):
            _ksr.validate_and_trim_vsr_audio(
                aud_in, expected_frames=4, actual_frames=4, out_fps=-1e-9
            )

        # (f) Non-distilled Teacher Loader rejects companion scheduler_config.json nfe=1 (unified [min_steps=2, max_steps=50] floor)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            teacher_hdr = _vsr_distilled_header()
            teacher_hdr["out_layer.out_layer.weight"] = [64, 1536]
            teacher_dit = _write_safetensors_header(d / "kandinsky_6_vsr_2_teacher.safetensors", teacher_hdr)
            kvae_t = _write_safetensors_header(d / "kvae_t.safetensors", _kvae3d_header())
            (d / "scheduler_config.json").write_text('{"nfe": 1, "shift": 5.0}', encoding="utf-8")
            fp_t = _make_fake_folder_paths({"t_dit.safetensors": teacher_dit, "kvae_t.safetensors": kvae_t})
            with self.assertRaisesRegex(ValueError, r"nfe=1.*\[2, 50\]"):
                _ksr.QuantFuncKandinskyVideoSRLoader().load(
                    "t_dit.safetensors", "kvae_t.safetensors", _folder_paths=fp_t, _runner=lambda *a, **k: None
                )
            # Valid Teacher nfe=6 loads cleanly and upscale(steps=None) executes 6-1=5 Euler steps
            (d / "scheduler_config.json").write_text('{"nfe": 6, "shift": 5.0}', encoding="utf-8")
            (tb,) = _ksr.QuantFuncKandinskyVideoSRLoader().load(
                "t_dit.safetensors", "kvae_t.safetensors", _folder_paths=fp_t, _runner=lambda *a, **k: None
            )
            self.assertEqual(tb["sampling_settings"]["nfe"], 6)

    def test_p1_multigpu_loaders_pass_primary_device_id_to_load_lib(self):
        """P1: ImageSR & VideoSR loaders pass resolved primary device_id (e.g. devices=[1]) to qfe.load_lib."""
        load_lib_dev_ids: list[int | None] = []

        class _FakeV031Lib:
            def qf_version(self):
                return b"0.0.31"

            def qf_last_error(self):
                return b""

            def qf_auth_configure(self, _cfg):
                return 0

            def qf_default_xfm_create_params(self):
                return _qfe.QFXfmCreateParams(struct_size=ctypes.sizeof(_qfe.QFXfmCreateParams))

            def qf_xfm_create(self, _p, out_h):
                out_h._obj.value = 0x9101
                return 0

            def qf_xfm_destroy(self, _h):
                return None

            def qf_xfm_session_begin(self, _h, _bp, _out):
                return 0

            def qf_xfm_step(self, _s, _sp):
                return 0

            def qf_xfm_session_end(self, _s):
                return 0

            def qf_default_vae_create_params(self):
                return _qfe._QFVaeCreateParams(struct_size=ctypes.sizeof(_qfe._QFVaeCreateParams))

            def qf_vae_create(self, _p, out_h):
                out_h._obj.value = 0x9201
                return 0

            def qf_vae_destroy(self, _h):
                return None

            def qf_vae_encode(self, _v, _ep):
                return 0

            def qf_vae_decode(self, _v, _dp):
                return 0

            def qf_default_step_vsr_params(self):
                return _qfe.QFStepVsrParams(struct_size=ctypes.sizeof(_qfe.QFStepVsrParams))

            def qf_xfm_step_vsr(self, _s, _p):
                return 0

            def qf_default_vae_decode_cond_params(self):
                return _qfe.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(_qfe.QFVaeDecodeCondParams))

            def qf_vae_decode_cond(self, _v, _p):
                return 0

            def qf_default_vsr_color_fix_params(self):
                return _qfe.QFVsrColorFixParams(struct_size=ctypes.sizeof(_qfe.QFVsrColorFixParams))

            def qf_vsr_color_fix(self, _p):
                return 0

        fake_lib = _FakeV031Lib()

        def _fake_load_lib(device_id=None):
            load_lib_dev_ids.append(device_id)
            return fake_lib

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            img_dit = _write_safetensors_header(d / "img_dit.safetensors", _imagesr_4b_header())
            flux_vae = _write_safetensors_header(d / "flux_vae.safetensors", _flux1_vae_header())
            vsr_dit = _write_safetensors_header(d / "vsr_dit.safetensors", _vsr_distilled_header())
            kvae = _write_safetensors_header(d / "kvae.safetensors", _kvae3d_header())
            fp = _make_fake_folder_paths({
                "img_dit.safetensors": img_dit,
                "flux_vae.safetensors": flux_vae,
                "vsr_dit.safetensors": vsr_dit,
                "kvae.safetensors": kvae,
            })

            with mock.patch.object(_qfe, "load_lib", side_effect=_fake_load_lib):
                (img_b,) = _ksr.QuantFuncKandinskyImageSRLoader().load(
                    "img_dit.safetensors",
                    "flux_vae.safetensors",
                    parallel_config={"devices": [1]},
                    _folder_paths=fp,
                    _sm_probe=lambda dev: 89,
                    _device_count_probe=lambda: 2,
                )
                (vsr_b,) = _ksr.QuantFuncKandinskyVideoSRLoader().load(
                    "vsr_dit.safetensors",
                    "kvae.safetensors",
                    parallel_config={"devices": [1]},
                    _folder_paths=fp,
                    _sm_probe=lambda dev: 89,
                    _device_count_probe=lambda: 2,
                )
            try:
                self.assertEqual(load_lib_dev_ids, [1, 1])
                self.assertEqual(img_b["primary_device_id"], 1)
                self.assertEqual(vsr_b["primary_device_id"], 1)
            finally:
                img_b["_xfm_ctx"].xfm = None
                img_b["_vae_ctx"].vae = None
                vsr_b["_xfm_ctx"].xfm = None
                vsr_b["_vae_ctx"].vae = None

    def test_r2_p1_vsr_pixels_stitch_inplace_zero_extra_copy_and_numerical_parity(self):
        """R2 P1: Kandinsky VSR pixels stitch normalizes/clamps in-place without extra full-canvas FP32 copies and matches exact math."""
        import torch

        mf = _ksr._vsr_manifest()
        vcfg = mf["vsr_config"]
        # Use small deterministic multi-tile 2x2 grid (tile_h=tile_w=64, overlap=0.5 -> 2x2 tiles on 96x96 input -> 192x192 output)
        # Override base_h/base_w via small manifest clone so exact-size (no padding) and padded/resized both run fast on CPU.
        mf_small = json.loads(json.dumps(mf))
        mf_small["vsr_config"]["base_resolutions"] = [[64, 64]]
        mf_small["vsr_config"]["align_multiple"] = 8
        mf_small["vsr_config"]["min_window_frames"] = 5
        mf_small["vsr_config"]["spatial_scale"] = 8
        mf_small["vsr_config"]["temporal_scale"] = 4
        mf_small["vsr_config"]["latent_channels"] = 4
        mf_small["vsr_config"]["piflow_nfe"] = 1
        mf_small["vsr_config"]["piflow_substeps"] = 1
        mf_small["vsr_config"]["piflow_grid_points"] = 2

        win_f, in_h, in_w = 5, 48, 48
        tiling_scale = 2
        final_h, final_w = in_h * tiling_scale, in_w * tiling_scale
        torch.manual_seed(42)
        win_rgb = torch.rand((win_f, in_h, in_w, 3), dtype=torch.float32)

        # Deterministic synthetic tile decode output with out-of-range values to test clamp_(0, 1)
        tile_decodes: list[torch.Tensor] = []

        def _det_runner(op: str, x: torch.Tensor, **kw):
            if op == "encode":
                return torch.zeros((1, 4, 2, x.shape[3] // 8, x.shape[4] // 8), dtype=torch.float32)
            if op == "dit_step":
                return torch.zeros((1, kw["out_channels"], x.shape[2], x.shape[3], x.shape[4]), dtype=torch.float32)
            if op == "decode":
                t_out, h_out, w_out = int(kw["out_t"]), int(kw["out_h"]), int(kw["out_w"])
                idx = len(tile_decodes)
                yy = torch.linspace(-0.2, 1.25, h_out, dtype=torch.float32).view(1, 1, 1, h_out, 1)
                xx = torch.linspace(0.1, 0.9, w_out, dtype=torch.float32).view(1, 1, 1, 1, w_out)
                val = (yy + 0.25 * xx + 0.05 * idx).expand(1, 3, t_out, h_out, w_out).clone()
                tile_decodes.append(val.clone())
                return val
            raise AssertionError(f"unexpected op {op}")

        pipe = {
            "family": "kandinsky_vsr",
            "manifest": mf_small,
            "n_grid": 2,
            "out_channels": 8,
            "is_distilled": True,
            "sampling_settings": {
                "nfe": 1,
                "shift": 1.0,
                "euler_shift": 1.0,
                "eps": 1e-6,
                "final_step_size_scale": 1.0,
                "num_policy_substeps": 1,
            },
            "_runner": _det_runner,
            "primary_device_id": 0,
        }

        # Spy on torch.zeros to capture px_acc storage data_ptr() in exact-size pixels mode
        orig_zeros = torch.zeros
        px_acc_ptrs: list[int] = []

        def _spy_zeros(shape, *args, **kwargs):
            t = orig_zeros(shape, *args, **kwargs)
            if isinstance(shape, tuple) and shape == (win_f, final_h, final_w, 3):
                px_acc_ptrs.append(int(t.data_ptr()))
            return t

        with mock.patch.object(torch, "zeros", side_effect=_spy_zeros):
            out_actual = _ksr._run_vsr_window(
                win_rgb,
                pipe=pipe,
                tiling_scale=tiling_scale,
                total_scale=float(tiling_scale),
                final_h=final_h,
                final_w=final_w,
                seed=7,
                steps=1,
                overlap=0.5,
                stitch_mode="pixels",
                torch_mod=torch,
            )

        self.assertEqual(tuple(out_actual.shape), (win_f, final_h, final_w, 3))
        self.assertEqual(len(px_acc_ptrs), 1, "expected exactly 1 full-canvas px_acc allocation")
        self.assertEqual(
            int(out_actual.data_ptr()),
            px_acc_ptrs[0],
            "exact-size pixels stitch must return in-place normalized/clamped px_acc with 0 extra full-canvas copies",
        )
        self.assertGreaterEqual(float(out_actual.min()), 0.0)
        self.assertLessEqual(float(out_actual.max()), 1.0)

        # Reference BCTHW out-of-place formula check (exact numerical equivalence!)
        tile_h = tile_w = 64 // tiling_scale
        tops = _ksr.vsr_tile_positions(in_h, tile_h, 0.5, 8)
        lefts = _ksr.vsr_tile_positions(in_w, tile_w, 0.5, 8)
        tile_grid = [(ri, ci, ty, lx) for ri, ty in enumerate(tops) for ci, lx in enumerate(lefts)]
        self.assertGreater(len(tile_grid), 1, "test must exercise multi-tile overlap stitching")
        ref_acc = orig_zeros((1, 3, win_f, final_h, final_w), dtype=torch.float32)
        ref_w = orig_zeros((1, 1, 1, final_h, final_w), dtype=torch.float32)
        eps_w = float(mf_small["vsr_config"]["weight_clamp_eps"])
        px_y_ov = _ksr._tile_axis_overlaps([t * tiling_scale for t in tops], 64)
        px_x_ov = _ksr._tile_axis_overlaps([lf * tiling_scale for lf in lefts], 64)
        for (ri, ci, ty, lx), dec_t in zip(tile_grid, tile_decodes):
            w2d = _ksr.vsr_feather_window_2d(
                64, 64,
                ov_top=px_y_ov[ri][0], ov_bottom=px_y_ov[ri][1],
                ov_left=px_x_ov[ci][0], ov_right=px_x_ov[ci][1],
                device=torch.device("cpu"), torch_mod=torch,
            )[None, None, None]
            ref_acc[..., ty * tiling_scale : ty * tiling_scale + 64, lx * tiling_scale : lx * tiling_scale + 64] += dec_t * w2d
            ref_w[..., ty * tiling_scale : ty * tiling_scale + 64, lx * tiling_scale : lx * tiling_scale + 64] += w2d
        ref_out = (ref_acc / ref_w.clamp_min(eps_w)).clamp(0.0, 1.0)[0].permute(1, 2, 3, 0).contiguous()
        self.assertTrue(torch.allclose(out_actual, ref_out, atol=1e-6), f"max diff={(out_actual - ref_out).abs().max().item()}")

        # Multi-window overlap blend parity on QuantFuncKandinskyVideoSRUpscale (25 frames, window_frames=17, overlap=8 -> 2 overlapping windows)
        vid25 = torch.rand((25, in_h, in_w, 3), dtype=torch.float32)
        win_calls: list[int] = []

        def _fake_win(w_rgb, **_kw):
            idx = len(win_calls)
            win_calls.append(int(w_rgb.shape[0]))
            return torch.full((int(w_rgb.shape[0]), final_h, final_w, 3), 0.2 if idx == 0 else 0.8, dtype=torch.float32)

        with mock.patch.object(_ksr, "_run_vsr_window", side_effect=_fake_win):
            out_v, _fps, _aud = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                kandinsky_vsr_pipe=pipe,
                images=vid25,
                scale="2x",
                target_resolution="none",
                seed=0,
                steps=4,
                window_frames=17,
                window_overlap=8,
                overlap=0.5,
                stitch_mode="pixels",
                _torch_mod=torch,
            )
        self.assertEqual(tuple(out_v.shape), (25, final_h, final_w, 3))
        self.assertGreaterEqual(len(win_calls), 2)
        self.assertAlmostEqual(float(out_v[0, 0, 0, 0]), 0.2, places=5)
        self.assertAlmostEqual(float(out_v[-1, 0, 0, 0]), 0.8, places=5)
        self.assertGreater(float(out_v[12, 0, 0, 0]), 0.2)
        self.assertLess(float(out_v[12, 0, 0, 0]), 0.8)

    def test_r3_p1_vsr_single_window_zero_dup_alloc_and_multiwindow_chunked_copy(self):
        """R3 P1: single-window VSR reuses up_win directly (0 duplicate out_frames) & multi-window copies in small chunks."""
        import torch

        mf_small = json.loads(json.dumps(_ksr._vsr_manifest()))
        mf_small["vsr_config"]["base_resolutions"] = [[64, 64]]
        mf_small["vsr_config"]["align_multiple"] = 8
        mf_small["vsr_config"]["min_window_frames"] = 5
        mf_small["vsr_config"]["spatial_scale"] = 8
        mf_small["vsr_config"]["temporal_scale"] = 4
        mf_small["vsr_config"]["resize_frame_chunk"] = 8
        pipe = {
            "family": "kandinsky_vsr",
            "manifest": mf_small,
            "n_grid": 2,
            "out_channels": 8,
            "is_distilled": True,
            "sampling_settings": {
                "nfe": 1,
                "shift": 1.0,
                "euler_shift": 1.0,
                "eps": 1e-6,
                "final_step_size_scale": 1.0,
                "num_policy_substeps": 1,
            },
            "_runner": lambda *_a, **_kw: None,
            "primary_device_id": 0,
        }

        # 1) Single-window (5 frames, window_frames=17): reuses up_win directly with ZERO extra full-video allocation
        vid5 = torch.rand((5, 32, 32, 3), dtype=torch.float32)
        up5_holder: list[torch.Tensor] = []

        def _fake_single_win(w_rgb, **_kw):
            t = torch.full((int(w_rgb.shape[0]), 64, 64, 3), 0.42, dtype=torch.float32)
            up5_holder.append(t)
            return t

        orig_zeros = torch.zeros
        extra_full_zeros: list[tuple[int, ...]] = []

        def _spy_zeros(shape, *args, **kwargs):
            if isinstance(shape, tuple) and shape == (5, 64, 64, 3):
                extra_full_zeros.append(shape)
            return orig_zeros(shape, *args, **kwargs)

        with (
            mock.patch.object(_ksr, "_run_vsr_window", side_effect=_fake_single_win),
            mock.patch.object(torch, "zeros", side_effect=_spy_zeros),
        ):
            out5, _fps5, _aud5 = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                kandinsky_vsr_pipe=pipe,
                images=vid5,
                scale="2x",
                target_resolution="none",
                seed=0,
                steps=4,
                window_frames=17,
                window_overlap=8,
                overlap=0.5,
                stitch_mode="pixels",
                _torch_mod=torch,
            )
        self.assertEqual(extra_full_zeros, [], "single-window VSR must not preallocate duplicate out_frames")
        self.assertEqual(int(out5.data_ptr()), int(up5_holder[0].data_ptr()), "single-window VSR must reuse up_win directly")

        # 2) Multi-window (25 frames, window_frames=17, overlap=8): dtype/device conversion happens in <=4-frame chunks!
        vid25 = torch.rand((25, 32, 32, 3), dtype=torch.float32)
        to_frame_counts: list[int] = []
        orig_tensor_to = torch.Tensor.to

        def _spy_to(self_t, *args, **kwargs):
            if self_t.ndim == 4 and tuple(self_t.shape[1:]) == (64, 64, 3) and self_t.dtype == torch.float16:
                to_frame_counts.append(int(self_t.shape[0]))
            return orig_tensor_to(self_t, *args, **kwargs)

        win_idx_c = [0]

        def _fake_fp16_win(w_rgb, **_kw):
            idx = win_idx_c[0]
            win_idx_c[0] += 1
            return torch.full((int(w_rgb.shape[0]), 64, 64, 3), 0.25 if idx == 0 else 0.75, dtype=torch.float16)

        with (
            mock.patch.object(_ksr, "_run_vsr_window", side_effect=_fake_fp16_win),
            mock.patch.object(torch.Tensor, "to", _spy_to),
        ):
            out25, _fps25, _aud25 = _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                kandinsky_vsr_pipe=pipe,
                images=vid25,
                scale="2x",
                target_resolution="none",
                seed=0,
                steps=4,
                window_frames=17,
                window_overlap=8,
                overlap=0.5,
                stitch_mode="pixels",
                _torch_mod=torch,
            )
        self.assertEqual(tuple(out25.shape), (25, 64, 64, 3))
        self.assertGreater(len(to_frame_counts), 0)
        self.assertLessEqual(max(to_frame_counts), 4, f"multi-window writeback converted whole window at once: {to_frame_counts}")
        self.assertAlmostEqual(float(out25[0, 0, 0, 0]), 0.25, places=3)
        self.assertAlmostEqual(float(out25[-1, 0, 0, 0]), 0.75, places=3)
        self.assertGreater(float(out25[12, 0, 0, 0]), 0.25)
        self.assertLess(float(out25[12, 0, 0, 0]), 0.75)

    def test_shared_canvas_noise_and_narrow_band_feathering(self):
        """UT-20..UT-24: shared full-canvas eps_full lifecycle, overlap slice identity, narrow-band feathering, M8/M9."""
        import inspect
        import torch
        import weakref

        # Dead Hann helpers deleted
        self.assertFalse(hasattr(_ksr, "vsr_hann_window_2d"))
        self.assertFalse(hasattr(_ksr, "_hann_window_2d_nonzero"))
        self.assertNotIn("min_weight", inspect.signature(_ksr.vsr_feather_window_2d).parameters)

        # Negative degraded_start_ddpm validation & noise precedence over seed
        z_lq = torch.full((1, 4, 1, 8, 8), 0.5, dtype=torch.float32)
        explicit_noise = torch.full((1, 4, 1, 8, 8), 2.0, dtype=torch.float32)
        out_prec = _ksr.degraded_start_ddpm(z_lq, seed=123, noise=explicit_noise, lq_noise_scale=0.5, torch_mod=torch)
        self.assertLess(float((out_prec - (math.sqrt(0.75) * 0.5 + 1.0)).abs().max().item()), 1e-6)
        for s_val in (0.0, 0.7, 1.0):
            o_s = _ksr.degraded_start_ddpm(z_lq, noise=explicit_noise, lq_noise_scale=s_val, torch_mod=torch)
            exp_s = math.sqrt(max(0.0, 1.0 - s_val * s_val)) * 0.5 + s_val * 2.0
            self.assertLess(float((o_s - exp_s).abs().max().item()), 1e-6)
        with self.assertRaises(ValueError):
            _ksr.degraded_start_ddpm(z_lq, noise=torch.zeros((1, 4, 1, 4, 4)), lq_noise_scale=0.7, torch_mod=torch)
        with self.assertRaises(ValueError):
            _ksr.degraded_start_ddpm(z_lq, lq_noise_scale=0.7, torch_mod=torch)

        # Public entry rejects seed >= 2**31
        mf = _ksr._vsr_manifest()
        max_seed = int(mf["vsr_config"]["max_seed"])
        with self.assertRaises(ValueError):
            _ksr.QuantFuncKandinskyVideoSRUpscale().upscale(
                {"family": "kandinsky_vsr", "manifest": mf, "_runner": lambda *a, **k: None},
                torch.zeros((1, 16, 16, 3)),
                seed=max_seed + 1,
            )

        # Shared full-canvas noise: randn called ONCE, overlap slices identical (max_abs==0.0), freed before px_acc!
        mf_s = json.loads(json.dumps(mf))
        mf_s["vsr_config"]["base_resolutions"] = [[64, 64]]
        mf_s["vsr_config"]["align_multiple"] = 8
        mf_s["vsr_config"]["min_window_frames"] = 5
        mf_s["vsr_config"]["spatial_scale"] = 8
        mf_s["vsr_config"]["temporal_scale"] = 4
        mf_s["vsr_config"]["latent_channels"] = 4
        mf_s["vsr_config"]["piflow_nfe"] = 1
        mf_s["vsr_config"]["piflow_substeps"] = 1
        mf_s["vsr_config"]["piflow_grid_points"] = 2

        captured_x: list[torch.Tensor] = []
        randn_calls = [0]
        eps_ref_box: list[weakref.ReferenceType | None] = [None]
        eps_alive_at_px_acc: list[bool] = []
        orig_randn = torch.randn
        orig_zeros = torch.zeros

        def _spy_randn(*a, **kw):
            randn_calls[0] += 1
            t = orig_randn(*a, **kw)
            eps_ref_box[0] = weakref.ref(t)
            return t

        def _spy_zeros(shape, *a, **kw):
            if isinstance(shape, tuple) and shape == (5, 96, 96, 3) and eps_ref_box[0] is not None:
                eps_alive_at_px_acc.append(eps_ref_box[0]() is not None)
            return orig_zeros(shape, *a, **kw)

        def _zero_runner(op, x, **kw):
            if op == "encode":
                return torch.zeros((1, 4, 2, x.shape[3] // 8, x.shape[4] // 8), dtype=torch.float32)
            if op == "dit_step":
                captured_x.append(x.clone())
                return torch.zeros((1, kw["out_channels"], x.shape[2], x.shape[3], x.shape[4]), dtype=torch.float32)
            if op == "decode":
                return torch.full((1, 3, int(kw["out_t"]), int(kw["out_h"]), int(kw["out_w"])), 0.5, dtype=torch.float32)
            raise AssertionError(op)

        pipe_s = {
            "family": "kandinsky_vsr",
            "manifest": mf_s,
            "n_grid": 2,
            "out_channels": 8,
            "is_distilled": True,
            "sampling_settings": {"nfe": 1, "shift": 1.0, "euler_shift": 1.0, "eps": 1e-6, "final_step_size_scale": 1.0, "num_policy_substeps": 1},
            "_runner": _zero_runner,
            "primary_device_id": 0,
        }
        with mock.patch.object(torch, "randn", side_effect=_spy_randn), mock.patch.object(torch, "zeros", side_effect=_spy_zeros):
            _ksr._run_vsr_window(
                torch.zeros((5, 48, 48, 3), dtype=torch.float32),
                pipe=pipe_s,
                tiling_scale=2,
                total_scale=2.0,
                final_h=96,
                final_w=96,
                seed=12345,
                steps=1,
                overlap=0.5,
                stitch_mode="pixels",
                torch_mod=torch,
            )
        self.assertEqual(randn_calls[0], 1)
        self.assertEqual(len(captured_x), 4)
        self.assertEqual(eps_alive_at_px_acc, [False], "eps_full must be deleted before px_acc allocation")
        # Overlap between tile (0,0) right half and tile (0,1) left half MUST be 0.0 identically
        self.assertEqual(float((captured_x[0][..., :, 4:] - captured_x[1][..., :, :4]).abs().max().item()), 0.0)
        # Overlap between tile (0,0) bottom half and tile (1,0) top half MUST be 0.0 identically
        self.assertEqual(float((captured_x[0][..., 4:, :] - captured_x[2][..., :4, :]).abs().max().item()), 0.0)

        # Verify against independently generated full-canvas noise (kills M8c global +1 shift!)
        gen_ref = torch.Generator(device="cpu").manual_seed(12345 & max_seed)
        eps_ref = orig_randn((1, 4, 2, 12, 12), generator=gen_ref, dtype=torch.float32)
        s_scale = float(mf_s["vsr_config"]["lq_noise_scale"])
        self.assertEqual(float((captured_x[0] - s_scale * eps_ref[..., :8, :8]).abs().max().item()), 0.0)
        # M8(a) independent tile seed diverges > 1.0; M8(b) interior shift diverges > 1.0; M8(c) global +1 shift diverges > 1.0
        gen_t1 = torch.Generator(device="cpu").manual_seed((12345 + 1) & max_seed)
        eps_t1 = orig_randn((1, 4, 2, 8, 8), generator=gen_t1, dtype=torch.float32)
        self.assertGreater(float((captured_x[0][..., :, 4:] - s_scale * eps_t1[..., :, :4]).abs().max().item()), 0.5)
        self.assertGreater(float((captured_x[0][..., :, 4:] - s_scale * eps_ref[..., :8, 5:9]).abs().max().item()), 0.5)
        self.assertGreater(float((captured_x[0] - s_scale * eps_ref[..., 1:9, :8]).abs().max().item()), 0.5)

        # Internal window seed masking: 7 vs 7 + 2**31 must produce identical canvas noise (removing & max_seed diverges!)
        cap_s7: list[torch.Tensor] = []
        cap_s7_hi: list[torch.Tensor] = []
        for dst, sd in ((cap_s7, 7), (cap_s7_hi, 7 + (1 << 31))):
            pipe_sd = dict(pipe_s)
            pipe_sd["_runner"] = lambda op, x, _dst=dst, **kw: (
                torch.zeros((1, 4, 2, x.shape[3] // 8, x.shape[4] // 8), dtype=torch.float32) if op == "encode"
                else ((_dst.append(x.clone()) or torch.zeros((1, kw["out_channels"], x.shape[2], x.shape[3], x.shape[4]), dtype=torch.float32)) if op == "dit_step"
                      else torch.full((1, 3, int(kw["out_t"]), int(kw["out_h"]), int(kw["out_w"])), 0.5, dtype=torch.float32))
            )
            _ksr._run_vsr_window(
                torch.zeros((5, 48, 48, 3), dtype=torch.float32),
                pipe=pipe_sd, tiling_scale=2, total_scale=2.0, final_h=96, final_w=96,
                seed=sd, steps=1, overlap=0.5, stitch_mode="pixels", torch_mod=torch,
            )
        self.assertEqual(float((cap_s7[0] - cap_s7_hi[0]).abs().max().item()), 0.0)
        g_raw_lo = torch.Generator(device="cpu").manual_seed(7)
        g_raw_hi = torch.Generator(device="cpu").manual_seed(7 + (1 << 31))
        self.assertGreater(float((orig_randn((1, 4, 2, 8, 8), generator=g_raw_lo) - orig_randn((1, 4, 2, 8, 8), generator=g_raw_hi)).abs().max().item()), 0.5)

        # Narrow-band feathering all 6 geometries + independent cosine ref on 3-tile overlap (384, 256, 0.75, 16)
        # (a) 1-tile all 1.0
        w1 = _ksr.vsr_feather_window_2d(64, 64, device=torch.device("cpu"), torch_mod=torch)
        self.assertEqual(float((w1 - 1.0).abs().max().item()), 0.0)
        # (b) 2-tile 1D + (d) overlap=0.0 dual shape: (768,384,0,16) flat 1.0 vs (512,384,0,16) [0,128] feathered
        pos_flat = _ksr.vsr_tile_positions(768, 384, 0.0, 16)
        self.assertEqual(pos_flat, [0, 384])
        self.assertEqual(_ksr._tile_axis_overlaps(pos_flat, 384), [(0, 0), (0, 0)])
        pos_forced = _ksr.vsr_tile_positions(512, 384, 0.0, 16)
        self.assertEqual(pos_forced, [0, 128])
        ov_forced = _ksr._tile_axis_overlaps(pos_forced, 384)
        self.assertEqual(ov_forced, [(0, 256), (256, 0)])
        sum_forced = torch.zeros(512, dtype=torch.float32)
        for p_i, (os_i, oe_i) in zip(pos_forced, ov_forced):
            wi = _ksr._feather_window_1d(384, os_i, oe_i, device=torch.device("cpu"), torch_mod=torch)
            sum_forced[p_i : p_i + 384] += wi
        self.assertLessEqual(float((sum_forced - 1.0).abs().max().item()), 1e-6)
        # Non-overlapping interior exact 1.0
        self.assertEqual(float((_ksr._feather_window_1d(384, 0, 256, device=torch.device("cpu"), torch_mod=torch)[:128] - 1.0).abs().max().item()), 0.0)

        # (c) 2x2 corners strictly > 0 & 4-tile sum == 1.0 within 1e-6
        sum_2x2 = torch.zeros((512, 512), dtype=torch.float32)
        for ri, py in enumerate(pos_forced):
            for ci, px in enumerate(pos_forced):
                w2 = _ksr.vsr_feather_window_2d(
                    384, 384,
                    ov_top=ov_forced[ri][0], ov_bottom=ov_forced[ri][1],
                    ov_left=ov_forced[ci][0], ov_right=ov_forced[ci][1],
                    device=torch.device("cpu"), torch_mod=torch,
                )
                self.assertGreater(float(w2.min().item()), 0.0)
                sum_2x2[py : py + 384, px : px + 384] += w2
        self.assertLessEqual(float((sum_2x2 - 1.0).abs().max().item()), 1e-6)

        # (f) 3-tile overlap (ov_s + ov_e > L): (384, 256, 0.75, 16) with DISTINCT tile values vs independent cosine ref!
        pos_3 = _ksr.vsr_tile_positions(384, 256, 0.75, 16)
        self.assertEqual(pos_3, [0, 64, 128])
        ov_3 = _ksr._tile_axis_overlaps(pos_3, 256)
        self.assertEqual(ov_3, [(0, 192), (192, 192), (192, 0)])
        tile_vals = [torch.full((256,), 0.2, dtype=torch.float32), torch.linspace(0.3, 0.7, 256), torch.full((256,), 0.9, dtype=torch.float32)]
        acc_act = torch.zeros(384, dtype=torch.float32)
        wt_act = torch.zeros(384, dtype=torch.float32)
        acc_ref = torch.zeros(384, dtype=torch.float32)
        wt_ref = torch.zeros(384, dtype=torch.float32)
        for p_i, (os_i, oe_i), tv in zip(pos_3, ov_3, tile_vals):
            w_act = _ksr._feather_window_1d(256, os_i, oe_i, device=torch.device("cpu"), torch_mod=torch)
            w_ref = torch.ones(256, dtype=torch.float32)
            if os_i > 0:
                t_s = (torch.arange(os_i, dtype=torch.float32) + 0.5) / float(os_i)
                w_ref[:os_i] = w_ref[:os_i] * (0.5 - 0.5 * torch.cos(math.pi * t_s))
            if oe_i > 0:
                t_e = (torch.arange(oe_i, dtype=torch.float32) + 0.5) / float(oe_i)
                w_ref[256 - oe_i :] = w_ref[256 - oe_i :] * (0.5 + 0.5 * torch.cos(math.pi * t_e))
            w_ref = w_ref.clamp_min(1e-6)
            acc_act[p_i : p_i + 256] += tv * w_act
            wt_act[p_i : p_i + 256] += w_act
            acc_ref[p_i : p_i + 256] += tv * w_ref
            wt_ref[p_i : p_i + 256] += w_ref
        self.assertLessEqual(float(((acc_act / wt_act) - (acc_ref / wt_ref)).abs().max().item()), 1e-6)
        self.assertGreater(float(wt_act.min().item()), 0.0)

        # Edge boundaries: ov=1, ov=1024 (hits _FEATHER_MIN_WEIGHT clamp!), length<=0
        w_ov1 = _ksr._feather_window_1d(4, 1, 1, device=torch.device("cpu"), torch_mod=torch)
        self.assertAlmostEqual(float(w_ov1[0].item()), 0.5, places=6)
        w_ov1024 = _ksr._feather_window_1d(1024, 1024, 0, device=torch.device("cpu"), torch_mod=torch)
        self.assertAlmostEqual(float(w_ov1024[0].item()), 1e-6, places=9)
        self.assertEqual(tuple(_ksr._feather_window_1d(0, 0, 0, device=torch.device("cpu"), torch_mod=torch).shape), (0,))

        # _StrictDevTorch without __imul__ succeeds cleanly
        class _NoImulTensor(torch.Tensor):
            def __imul__(self, _other):
                raise AssertionError("__imul__ forbidden")

        class _StrictDevTorch:
            float32 = torch.float32

            @staticmethod
            def ones(n, device=None, dtype=None):
                return torch.ones(n, device=device, dtype=dtype).as_subclass(_NoImulTensor)

            @staticmethod
            def arange(n, device=None, dtype=None):
                return torch.arange(n, device=device, dtype=dtype).as_subclass(_NoImulTensor)

            @staticmethod
            def cos(t):
                return torch.cos(t.as_subclass(torch.Tensor)).as_subclass(_NoImulTensor)

        ws = _ksr.vsr_feather_window_2d(16, 16, ov_top=4, ov_bottom=4, ov_left=4, ov_right=4, device=torch.device("cpu"), torch_mod=_StrictDevTorch)
        self.assertGreater(float(ws.as_subclass(torch.Tensor).min().item()), 0.0)

        # End-to-end _run_vsr_window(..., overlap=0.0) on forced-overlap geometry (positions=[0,16], tile=32 -> [0,32] px overlap)
        fo_dec_idx = [0]

        def _fo_runner(op, x, **kw):
            if op == "encode":
                return torch.zeros((1, 4, 2, x.shape[3] // 8, x.shape[4] // 8), dtype=torch.float32)
            if op == "dit_step":
                return torch.zeros((1, kw["out_channels"], x.shape[2], x.shape[3], x.shape[4]), dtype=torch.float32)
            if op == "decode":
                ci = fo_dec_idx[0] % 2
                fo_dec_idx[0] += 1
                val = 0.2 if ci == 0 else 0.8
                return torch.full((1, 3, int(kw["out_t"]), int(kw["out_h"]), int(kw["out_w"])), val, dtype=torch.float32)
            raise AssertionError(op)

        pipe_fo = dict(pipe_s, _runner=_fo_runner)
        out_fo = _ksr._run_vsr_window(
            torch.zeros((5, 48, 48, 3), dtype=torch.float32),
            pipe=pipe_fo,
            tiling_scale=2,
            total_scale=2.0,
            final_h=96,
            final_w=96,
            seed=7,
            steps=1,
            overlap=0.0,
            stitch_mode="pixels",
            torch_mod=torch,
        )
        # Non-overlapping strips exact 0.2 (cols 0..31) and 0.8 (cols 64..95); overlap [32..63] smooth monotonic cosine ramp (NOT flat 0.5!)
        row_fo = out_fo[0, 10, :, 0]
        self.assertLessEqual(float((row_fo[:32] - 0.2).abs().max().item()), 1e-6)
        self.assertLessEqual(float((row_fo[64:] - 0.8).abs().max().item()), 1e-6)
        ov_mid = row_fo[32:64]
        self.assertLess(float(ov_mid[0].item()), 0.25)
        self.assertGreater(float(ov_mid[-1].item()), 0.75)
        self.assertGreater(float((ov_mid - 0.5).abs().max().item()), 0.25, "forced overlap=0.0 must feather, not produce flat 0.5 seam")
        self.assertTrue(bool(torch.all(ov_mid[1:] >= ov_mid[:-1]).item()))

        # M9(a/b/c) directly against compiled production _tile_axis_overlaps / _feather_window_1d source!
        ksr_src = (PLUGIN_ROOT / "qf_internal" / "vsr" / "kandinsky_sr.py").read_text(encoding="utf-8")
        ov_fn_src = ksr_src[ksr_src.index("def _tile_axis_overlaps(") : ksr_src.index("\ndef _to_exact_fraction(")]
        # M9(a): periodic Hann instead of narrow-band flat interior breaks interior==1.0
        w_prod_int = _ksr._feather_window_1d(384, 0, 256, device=torch.device("cpu"), torch_mod=torch)
        self.assertEqual(float((w_prod_int[:128] - 1.0).abs().max().item()), 0.0)
        w_hann_mut = torch.hann_window(384 + 2, dtype=torch.float32)[1:-1]
        self.assertGreater(float((w_hann_mut[:128] - 1.0).abs().max().item()), 0.2)
        # M9(b): drop .clamp_min(_FEATHER_MIN_WEIGHT) and + 0.5 half-pixel offset on production _feather_window_1d -> endpoint hits 0.0
        ns_m9b = dict(_ksr.__dict__)
        mut_b_src = ov_fn_src.replace("+ 0.5", "+ 0.0").replace("w = w.clamp_min(_FEATHER_MIN_WEIGHT)", "pass")
        self.assertNotEqual(mut_b_src, ov_fn_src)
        exec(mut_b_src, ns_m9b)
        w_m9b = ns_m9b["_feather_window_1d"](1024, 1024, 0, device=torch.device("cpu"), torch_mod=torch)
        self.assertEqual(float(w_m9b[0].item()), 0.0)
        self.assertGreater(float(w_ov1024[0].item()), float(w_m9b[0].item()))
        # M9(c): force overlap widths to 0 in production _tile_axis_overlaps -> breaks forced-overlap [0, 16] tile=32 feathering
        ns_m9c = dict(_ksr.__dict__)
        mut_c_src = ov_fn_src.replace("out.append((ov_s, ov_e))", "out.append((0, 0))")
        self.assertNotEqual(mut_c_src, ov_fn_src)
        exec(mut_c_src, ns_m9c)
        self.assertEqual(ns_m9c["_tile_axis_overlaps"]([0, 16], 32), [(0, 0), (0, 0)])
        self.assertEqual(_ksr._tile_axis_overlaps([0, 16], 32), [(0, 16), (16, 0)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
