#!/usr/bin/env python3
"""Unit, ComfyUI integration, trust-boundary, OOM-backoff, and mutation tests for qf_h3_vae.py.

Covers Design section 4 U01-U13 and ComfyUI mutation arms M1-M3, M5-M7.
100% CPU-only (with mocked CUDA paths for fused/int_mm/OOM arms), zero SKIP.

Run:
  COMFY_ROOT=/path/to/ComfyUI python3 tests/h3_vae_test.py -v
"""

import ast
import builtins
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock
import weakref

import torch
import torch.nn.functional as F

if hasattr(torch, "set_num_threads") and hasattr(torch, "get_num_threads"):
    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TESTS_DIR.parent
MODULE_PATH = PLUGIN_ROOT / "qf_h3_vae.py"
INIT_PATH = PLUGIN_ROOT / "__init__.py"

sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(TESTS_DIR))
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402
import _banned_terms as bt  # noqa: E402
import no_hardcoded_values_test as nhv_test  # noqa: E402
import qf_h3_vae as hv  # noqa: E402
import qf_image_cas as cas_mod  # noqa: E402
import shipped_terms_test as st_test  # noqa: E402

_COMFY_ENV_CACHE = None


def _get_comfy_env():
    global _COMFY_ENV_CACHE
    if _COMFY_ENV_CACHE is not None:
        return _COMFY_ENV_CACHE

    candidates = []
    if os.environ.get("COMFY_ROOT"):
        candidates.append(Path(os.environ["COMFY_ROOT"]))
    candidates.append(PLUGIN_ROOT.parent.parent)
    comfy_root = next(
        (c for c in candidates if (c / "comfy" / "model_management.py").is_file() and (c / "execution.py").is_file()),
        None,
    )
    if comfy_root is None:
        raise RuntimeError("COMFY_ROOT is required for ComfyUI integration tests (zero-SKIP policy)")

    saved_argv = sys.argv
    sys.argv = [sys.argv[0], "--cpu"]
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    try:
        import comfy.options
        comfy.options.enable_args_parsing()
        import comfy.ldm.minimax.vae as minimax_vae
        import comfy.model_management as mm
        import comfy.sd as csd
        import nodes
    finally:
        sys.argv = saved_argv

    pkg_name = "qf_h3_vae_plugin_under_test"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(INIT_PATH),
            submodule_search_locations=[str(PLUGIN_ROOT)],
        )
        plugin = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = plugin
        spec.loader.exec_module(plugin)
    else:
        plugin = sys.modules[pkg_name]

    if not getattr(plugin, "_IMPORT_OK", False):
        raise RuntimeError("plugin _IMPORT_OK is False")

    _COMFY_ENV_CACHE = {
        "plugin": plugin,
        "nodes": nodes,
        "mm": mm,
        "csd": csd,
        "minimax_vae": minimax_vae,
    }
    return _COMFY_ENV_CACHE


def _quantize_linear_weight(w_fp32, *, convrot=True, group_size=256):
    """Quantize [out, in] FP32 weight to INT8 + per-channel F32 scale (with optional ConvRot)."""
    w = w_fp32.float()
    if convrot:
        h = hv.regular_orthogonal_matrix(group_size, device=w.device, dtype=torch.float32)
        out_f, in_f = w.shape
        w = torch.matmul(w.reshape(out_f, in_f // group_size, group_size), h.t()).reshape(out_f, in_f)
    scale = w.abs().max(dim=-1, keepdim=True).values.clamp_min(1e-6) / 127.0
    q = (w / scale).round().clamp(-128.0, 127.0).to(torch.int8)
    return q, scale.to(torch.float32)


def _save_safetensors(path, tensors_dict, metadata=None):
    from safetensors.torch import save_file  # noqa: PLC0415
    save_file(tensors_dict, str(path), metadata=metadata)


def _write_synthetic_h3_vae(
    path,
    *,
    arch="sol",
    decoder_prefix="decoder.",
    num_layers=2,
    dim=256,
    heads=4,
    dim_head=64,
    ffn_dim=512,
    latent_channels=24,
    out_channels=3,
    vae_ratio=16,
    vae_ratio_t=4,
    register_count=4,
    quant="int8_convrot",
    group_size=256,
    dense_dtype=torch.float32,
    include_metadata=True,
    meta_num_layers_override=None,
    post_quant_conv_prefix="",
    quant_conv_prefix="",
    post_quant_conv_ndim=5,
    quant_conv_ndim=5,
    conv_in_ndim=5,
    include_mask_token=False,
    rope_dim_ratio=None,
    time_down_override=None,
    space_down_override=None,
    omit_source_ch_mult=False,
    extra_tensors=None,
    include_encoder=True,
    include_latents_tensors=True,
    include_latents_metadata=True,
    omit_post_quant_conv_bias=False,
    omit_quant_conv_bias=False,
    weight_scale_mode="2d",
    proj_out_bias_override=None,
    proj_out_weight_scale=0.01,
    seed=1234,
):
    """Build a small valid MiniMax-H3 VAE safetensors checkpoint covering S1-S6 + Image VAE variants."""
    gen = torch.Generator().manual_seed(seed)
    block_mid = "blocks." if arch == "sol" else "transformer_blocks."
    block_prefix = f"{decoder_prefix}{block_mid}"
    tensors = {}
    dense_ref = {}
    v2_layers = {}

    def _randn(shape, scale=0.05):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * scale

    def _conv_weight_for_ndim(w_5d, ndim):
        if ndim == 5:
            return w_5d
        if ndim == 4:
            return w_5d.squeeze(2)
        if ndim == 2:
            return w_5d.reshape(w_5d.shape[0], w_5d.shape[1])
        raise ValueError(f"unsupported synthetic conv ndim={ndim}")

    if post_quant_conv_prefix is not None:
        w = torch.eye(latent_channels, dtype=torch.float32).view(latent_channels, latent_channels, 1, 1, 1) * 0.9 + _randn(
            (latent_channels, latent_channels, 1, 1, 1), 0.01
        )
        b = _randn((latent_channels,), 0.01)
        tensors[f"{post_quant_conv_prefix}post_quant_conv.weight"] = _conv_weight_for_ndim(w, post_quant_conv_ndim).to(
            dense_dtype
        )
        if not omit_post_quant_conv_bias:
            tensors[f"{post_quant_conv_prefix}post_quant_conv.bias"] = b.to(dense_dtype)
        dense_ref["post_quant_conv.weight"] = w
        dense_ref["post_quant_conv.bias"] = b

    if include_encoder:
        env = _get_comfy_env()
        enc_time_down = (
            [1, 1, 1, 1, 1, 1]
            if (time_down_override is None or time_down_override is False) and int(vae_ratio_t) == 1
            else ([1, 2, 2, 1, 1, 1] if (time_down_override is None or time_down_override is False) else list(time_down_override))
        )
        enc = env["minimax_vae"].EncoderFCN3D(
            ch=32,
            ch_mult=[1, 1, 1, 1, 1, 1],
            space_down=[2, 2, 2, 2, 1, 1],
            time_down=enc_time_down,
            num_res_blocks=1,
            in_channels=out_channels,
            z_channels=latent_channels,
            double_z=True,
        )
        with torch.no_grad():
            for name, p in enc.named_parameters():
                if "weight" in name and "norm" in name:
                    p.fill_(1.0)
                elif "bias" in name:
                    p.zero_()
                else:
                    p.copy_(_randn(tuple(p.shape), 0.02))
        for k, v in enc.state_dict().items():
            tensors[f"encoder.{k}"] = v.to(dense_dtype).contiguous()
        if conv_in_ndim == 4:
            tensors["encoder.conv_in.weight"] = _randn((32, out_channels, 3, 3), 0.02).to(dense_dtype)
        elif conv_in_ndim == 3:
            tensors["encoder.conv_in.weight"] = _randn((32, out_channels, 3), 0.02).to(dense_dtype)
        elif conv_in_ndim == 6:
            tensors["encoder.conv_in.weight"] = _randn((32, out_channels, 1, 3, 3, 3), 0.02).to(dense_dtype)
        elif conv_in_ndim != 5:
            raise ValueError(f"unsupported synthetic conv_in_ndim={conv_in_ndim}")
        qc_w = _randn((2 * latent_channels, 2 * latent_channels, 1, 1, 1), 0.05)
        qc_b = _randn((2 * latent_channels,), 0.01)
        tensors[f"{quant_conv_prefix}quant_conv.weight"] = _conv_weight_for_ndim(qc_w, quant_conv_ndim).to(dense_dtype)
        if not omit_quant_conv_bias:
            tensors[f"{quant_conv_prefix}quant_conv.bias"] = qc_b.to(dense_dtype)

    xe_w = _randn((dim, latent_channels), 0.05)
    xe_b = _randn((dim,), 0.01)
    tensors[f"{decoder_prefix}x_embedder.weight"] = xe_w.to(dense_dtype)
    tensors[f"{decoder_prefix}x_embedder.bias"] = xe_b.to(dense_dtype)
    dense_ref["x_embedder.weight"] = xe_w
    dense_ref["x_embedder.bias"] = xe_b

    if register_count > 0:
        rt = _randn((1, register_count, dim), 0.02)
        tensors[f"{decoder_prefix}register_tokens"] = rt.to(dense_dtype)
        dense_ref["register_tokens"] = rt

    for idx in range(num_layers):
        bp = f"{block_prefix}{idx}."
        tensors[f"{bp}norm1.weight"] = (torch.ones(dim) + _randn((dim,), 0.02)).to(dense_dtype)
        tensors[f"{bp}norm2.weight"] = (torch.ones(dim) + _randn((dim,), 0.02)).to(dense_dtype)
        tensors[f"{bp}scale1"] = (torch.full((dim,), 0.2) + _randn((dim,), 0.01)).to(dense_dtype)
        tensors[f"{bp}scale2"] = (torch.full((dim,), 0.2) + _randn((dim,), 0.01)).to(dense_dtype)
        for rel, out_f, in_f in (
            ("attn.to_qkv", 3 * dim, dim),
            ("attn.to_out", dim, dim),
            ("ff.w1", 2 * ffn_dim, dim),
            ("ff.w2", dim, ffn_dim),
        ):
            base = bp + rel
            w_f = _randn((out_f, in_f), 0.04)
            b_f = _randn((out_f,), 0.01)
            dense_ref[f"{idx}.{rel}.weight"] = w_f
            dense_ref[f"{idx}.{rel}.bias"] = b_f
            tensors[f"{base}.bias"] = b_f.to(dense_dtype)
            if quant == "dense":
                tensors[f"{base}.weight"] = w_f.to(dense_dtype)
            else:
                use_rot = quant in ("int8_convrot", "int8_v2_convrot")
                q_w, q_s = _quantize_linear_weight(w_f, convrot=use_rot, group_size=group_size)
                if weight_scale_mode == "1d":
                    q_s = q_s.reshape(out_f)
                elif weight_scale_mode == "scalar_0d":
                    q_s = q_s.max().reshape(())
                elif weight_scale_mode == "scalar_1d":
                    q_s = q_s.max().reshape(1)
                tensors[f"{base}.weight"] = q_w
                tensors[f"{base}.weight_scale"] = q_s
                if quant == "int8_convrot":
                    cq_json = json.dumps(
                        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group_size}
                    ).encode("utf-8")
                    tensors[f"{base}.comfy_quant"] = torch.tensor(list(cq_json), dtype=torch.uint8)
                elif quant in ("int8_v2", "int8_v2_convrot"):
                    desc = {"format": "int8_tensorwise", "convrot": use_rot}
                    if use_rot:
                        desc["convrot_groupsize"] = group_size
                    v2_layers[base] = desc
                elif quant == "int8_bare":
                    pass
                else:
                    raise ValueError(f"unexpected synthetic quant mode {quant!r}")

    tensors[f"{decoder_prefix}norm_out.weight"] = torch.ones(dim, dtype=dense_dtype)
    tensors[f"{decoder_prefix}norm_out.bias"] = torch.zeros(dim, dtype=dense_dtype)
    out_proj_dim = out_channels * vae_ratio_t * vae_ratio * vae_ratio
    pw = _randn((out_proj_dim, dim), proj_out_weight_scale)
    pb = _randn((out_proj_dim,), 0.01) if proj_out_bias_override is None else proj_out_bias_override.clone()
    tensors[f"{decoder_prefix}proj_out.weight"] = pw.to(dense_dtype)
    tensors[f"{decoder_prefix}proj_out.bias"] = pb.to(dense_dtype)
    dense_ref["proj_out.weight"] = pw
    dense_ref["proj_out.bias"] = pb

    l_mean = torch.linspace(-0.5, 0.5, latent_channels, dtype=torch.float32)
    l_std = torch.linspace(0.8, 1.8, latent_channels, dtype=torch.float32)
    if include_latents_tensors:
        tensors["latents_mean"] = l_mean.to(dense_dtype)
        tensors["latents_std"] = l_std.to(dense_dtype)

    if include_mask_token:
        tensors[f"{decoder_prefix}mask_token"] = _randn((1, 1, dim), 0.02).to(dense_dtype)
    if extra_tensors:
        for k_ext, v_ext in extra_tensors.items():
            tensors[k_ext] = v_ext

    metadata = {}
    if include_metadata:
        vit_kwargs = {
            "dim_head": dim_head,
            "heads": heads,
            "num_layers": num_layers if meta_num_layers_override is None else meta_num_layers_override,
            "rope_theta": 100.0,
        }
        if rope_dim_ratio is not False:
            vit_kwargs["rope_dim_ratio"] = (
                (0.5 if arch == "vit2d" else 0.75) if rope_dim_ratio is None else float(rope_dim_ratio)
            )
        source_cfg = {
            "num_res_blocks": 1 if include_encoder else 2,
            "space_down": [2, 2, 2, 2, 1, 1] if space_down_override is None else list(space_down_override),
            "in_channels": out_channels,
            "out_ch": out_channels,
            "z_channels": latent_channels,
            "vae_ratio": vae_ratio,
            "vae_ratio_t": vae_ratio_t,
            "vit_decoder_kwargs": vit_kwargs,
        }
        if not omit_source_ch_mult:
            source_cfg["ch"] = 32 if include_encoder else 128
            source_cfg["ch_mult"] = [1, 1, 1, 1, 1, 1] if include_encoder else [1, 2, 2, 4, 4, 8]
        if time_down_override is not False:
            source_cfg["time_down"] = (
                [1, 1, 1, 1, 1, 1]
                if (time_down_override is None and int(vae_ratio_t) == 1)
                else ([1, 2, 2, 1, 1, 1] if time_down_override is None else list(time_down_override))
            )
        meta_payload = {
            "vae_clip_length": 1 if int(vae_ratio_t) == 1 else 17,
            "vae_token_drop": 0 if int(vae_ratio_t) == 1 else 3,
            "source_config": source_cfg,
        }
        if include_latents_metadata:
            meta_payload["latents_mean"] = l_mean.tolist()
            meta_payload["latents_std"] = l_std.tolist()
        metadata["minimax_h3_video_vae"] = json.dumps(meta_payload)
    if v2_layers:
        metadata["_quantization_metadata"] = json.dumps({"format_version": "1.0", "layers": v2_layers})

    _save_safetensors(path, tensors, metadata=metadata or None)
    return path, dense_ref


def _write_raw_safetensors(path, header_bytes, payload_bytes=b""):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(payload_bytes)


class _FakeFolderPaths:
    def __init__(self, roots):
        self._roots = [str(r) for r in roots]

    def get_folder_paths(self, folder_name):
        if folder_name == hv.VAE_FOLDER:
            return list(self._roots)
        return []

    def get_filename_list(self, folder_name):
        if folder_name != hv.VAE_FOLDER:
            return []
        out = []
        for root in self._roots:
            if not os.path.isdir(root):
                continue
            for dp, _dns, fns in os.walk(root):
                for fn in fns:
                    rel = os.path.relpath(os.path.join(dp, fn), root)
                    out.append(rel.replace("\\", "/"))
        return sorted(out)

    def get_full_path(self, folder_name, rel):
        for root in self._roots:
            cand = os.path.join(root, rel)
            if os.path.lexists(cand):
                return cand
        return None


# -- U01 & U02: Checkpoint detection & all valid layouts ----------------------

class TestCheckpointDetect(unittest.TestCase):
    def test_sol_metadata_trap(self):
        """U01: Lightweight blocks.0..3 with metadata falsely claiming num_layers=36 detects 4-layer lightweight VAE."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sol_trap.safetensors"
            _write_synthetic_h3_vae(
                p, arch="sol", num_layers=4, quant="int8_convrot", meta_num_layers_override=36
            )
            spec = hv.detect_h3_vae_checkpoint(p)
            self.assertEqual(spec.arch, "sol")
            self.assertEqual(spec.decoder_prefix, "decoder.")
            self.assertEqual(spec.num_layers, 4)
            self.assertEqual(spec.quant, "int8_convrot")
            self.assertEqual(spec.group_size, 256)
            self.assertTrue(spec.has_encoder)

    def test_all_valid_layouts_and_dual_prefix(self):
        """U02: S2-S6 detection, dual prefixes, metadata-missing shape derivation, and S3/S6 forward parity."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            z = torch.randn(1, 24, 2, 2, 2, generator=torch.Generator().manual_seed(77))

            # S4: standard INT8 ConvRot + decoder.post_quant_conv / decoder.quant_conv dual prefix
            p_s4 = td_p / "vit3d_int8.safetensors"
            _write_synthetic_h3_vae(
                p_s4,
                arch="vit3d",
                num_layers=2,
                quant="int8_convrot",
                post_quant_conv_prefix="decoder.",
                quant_conv_prefix="decoder.",
            )
            spec_s4 = hv.detect_h3_vae_checkpoint(p_s4)
            self.assertEqual((spec_s4.arch, spec_s4.num_layers, spec_s4.quant, spec_s4.group_size), ("vit3d", 2, "int8_convrot", 256))
            self.assertEqual(spec_s4.post_quant_conv_prefix, "decoder.")
            self.assertEqual(spec_s4.quant_conv_prefix, "decoder.")

            # S5: standard FP16 dense + missing metadata (derive dim/ffn/heads/dim_head from tensor shapes)
            p_s5 = td_p / "vit3d_fp16_nometa.safetensors"
            _write_synthetic_h3_vae(
                p_s5, arch="vit3d", num_layers=2, quant="dense", dense_dtype=torch.float16, include_metadata=False
            )
            spec_s5 = hv.detect_h3_vae_checkpoint(p_s5)
            self.assertEqual((spec_s5.arch, spec_s5.quant, spec_s5.dim, spec_s5.ffn_dim, spec_s5.heads, spec_s5.dim_head),
                             ("vit3d", "dense", 256, 512, 4, 64))

            # S3: lightweight dense FP32/BF16 + S6: lightweight v2 convrot=False & bare INT8 -> forward parity
            p_s3 = td_p / "sol_dense.safetensors"
            p_s6_v2 = td_p / "sol_v2_nocrot.safetensors"
            p_s6_bare = td_p / "sol_bare_int8.safetensors"
            p_s2 = td_p / "sol_raw_noprefix.safetensors"
            _write_synthetic_h3_vae(p_s3, arch="sol", num_layers=2, quant="dense", dense_dtype=torch.float32, seed=99)
            _write_synthetic_h3_vae(p_s6_v2, arch="sol", num_layers=2, quant="int8_v2", dense_dtype=torch.float32, seed=99)
            _write_synthetic_h3_vae(p_s6_bare, arch="sol", num_layers=2, quant="int8_bare", dense_dtype=torch.float32, seed=99)
            _write_synthetic_h3_vae(
                p_s2, arch="sol", decoder_prefix="", num_layers=2, quant="dense",
                post_quant_conv_prefix=None, include_encoder=False, include_metadata=False, seed=101,
            )

            spec_s2 = hv.detect_h3_vae_checkpoint(p_s2)
            self.assertEqual((spec_s2.arch, spec_s2.decoder_prefix, spec_s2.has_encoder, spec_s2.post_quant_conv_prefix),
                             ("sol", "", False, None))
            m_s2, *_ = hv.load_h3_vae_model(p_s2, device="cpu", dtype="fp32")
            out_s2 = m_s2.decode(z)
            self.assertEqual(tuple(out_s2.shape), (1, 3, 5, 32, 32))

            m_s3, *_ = hv.load_h3_vae_model(p_s3, device="cpu", dtype="fp32")
            m_s6_v2, *_ = hv.load_h3_vae_model(p_s6_v2, device="cpu", dtype="fp32")
            m_s6_bare, *_ = hv.load_h3_vae_model(p_s6_bare, device="cpu", dtype="fp32")
            self.assertEqual(hv.detect_h3_vae_checkpoint(p_s6_v2).quant, "int8_tensorwise")
            self.assertEqual(hv.detect_h3_vae_checkpoint(p_s6_bare).quant, "int8_tensorwise")

            out_ref = m_s3.decode(z)
            out_v2 = m_s6_v2.decode(z)
            out_bare = m_s6_bare.decode(z)
            self.assertEqual(tuple(out_ref.shape), (1, 3, 5, 32, 32))
            self.assertLess(float((out_v2 - out_ref).abs().max().item()), 5e-2)
            self.assertLess(float((out_bare - out_v2).abs().max().item()), 1e-6)

    def test_structural_variants_and_zero_wasted_36l_init(self):
        """A1/V2/B2/B3/A3: register_count=0, latents fallback, scalar/1D scale, omitted standard bias, zero wasted init."""
        env = _get_comfy_env()
        self.assertFalse(hasattr(hv, "has_comfy_kitchen"))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            z_t1 = torch.randn(1, 24, 1, 2, 2, generator=torch.Generator().manual_seed(81))
            z_t2 = torch.randn(1, 24, 2, 2, 2, generator=torch.Generator().manual_seed(82))
            x_t1 = torch.randn(1, 3, 1, 32, 32, generator=torch.Generator().manual_seed(83)).clamp(-1.0, 1.0)

            # 1. register_count == 0 on both lightweight and standard video VAEs
            for arch in ("sol", "vit3d"):
                p_reg0 = td_p / f"{arch}_reg0.safetensors"
                _write_synthetic_h3_vae(
                    p_reg0, arch=arch, num_layers=2, quant="int8_convrot",
                    register_count=0, include_encoder=False,
                )
                spec = hv.detect_h3_vae_checkpoint(p_reg0)
                self.assertEqual(spec.register_count, 0)
                m, *_ = hv.load_h3_vae_model(p_reg0, device="cpu", dtype="fp32")
                if arch == "sol":
                    self.assertIsNone(m.register_tokens)
                else:
                    self.assertIsNone(m.decoder.register_tokens)
                out1 = m.decode(z_t1)
                out2 = m.decode(z_t2)
                self.assertEqual(tuple(out1.shape), (1, 3, 1, 32, 32))
                self.assertEqual(tuple(out2.shape), (1, 3, 5, 32, 32))
                self.assertTrue(bool(torch.isfinite(out1).all()) and bool(torch.isfinite(out2).all()))

            # 2. latents_mean/std priority fallback: metadata JSON, then upstream LATENTS_MEAN/STD defaults
            p_meta_lat = td_p / "sol_meta_latents.safetensors"
            _write_synthetic_h3_vae(
                p_meta_lat, arch="sol", num_layers=2, quant="dense",
                include_encoder=False, include_latents_tensors=False,
                include_metadata=True, include_latents_metadata=True,
            )
            sp_meta = hv.detect_h3_vae_checkpoint(p_meta_lat)
            expected_lin = torch.linspace(-0.5, 0.5, 24).tolist()
            self.assertAlmostEqual(sp_meta.latents_mean[0], expected_lin[0], places=5)
            self.assertAlmostEqual(sp_meta.latents_mean[-1], expected_lin[-1], places=5)

            p_def_lat = td_p / "sol_default_latents.safetensors"
            _write_synthetic_h3_vae(
                p_def_lat, arch="sol", num_layers=2, quant="dense",
                include_encoder=False, include_latents_tensors=False, include_metadata=False,
            )
            sp_def = hv.detect_h3_vae_checkpoint(p_def_lat)
            self.assertAlmostEqual(sp_def.latents_mean[0], float(env["minimax_vae"].LATENTS_MEAN[0]), places=5)
            self.assertAlmostEqual(sp_def.latents_std[0], float(env["minimax_vae"].LATENTS_STD[0]), places=5)

            # 3. Scalar (), (1,), and 1D (out,) weight_scale shapes
            for smode in ("1d", "scalar_0d", "scalar_1d"):
                with self.subTest(weight_scale_mode=smode):
                    p_sc = td_p / f"sol_scale_{smode}.safetensors"
                    _write_synthetic_h3_vae(
                        p_sc, arch="sol", num_layers=2, quant="int8_convrot",
                        include_encoder=False, weight_scale_mode=smode,
                    )
                    m_sc, *_ = hv.load_h3_vae_model(p_sc, device="cpu", dtype="fp32")
                    self.assertEqual(tuple(m_sc.blocks[0].to_qkv.weight_scale.shape), (768, 1))
                    out_sc = m_sc.decode(z_t1)
                    self.assertTrue(bool(torch.isfinite(out_sc).all()))

            # 4. Omitted optional standard post_quant_conv.bias & quant_conv.bias -> bias is None, zero NaN leak!
            p_nobias = td_p / "vit3d_nobias.safetensors"
            _write_synthetic_h3_vae(
                p_nobias, arch="vit3d", num_layers=2, quant="int8_convrot",
                include_encoder=True, omit_post_quant_conv_bias=True, omit_quant_conv_bias=True,
            )
            m_nb, *_ = hv.load_h3_vae_model(p_nobias, device="cpu", dtype="fp32")
            self.assertIsNone(m_nb.post_quant_conv.bias)
            self.assertIsNone(m_nb.encoder)
            self.assertIsNone(m_nb.quant_conv)
            out_nb_dec1 = m_nb.decode(z_t1)
            out_nb_dec2 = m_nb.decode(z_t2)
            self.assertIsNone(m_nb.encoder)
            out_nb_enc = m_nb.encode(x_t1)
            self.assertIsNotNone(m_nb.quant_conv)
            self.assertIsNone(m_nb.quant_conv.bias)
            self.assertTrue(bool(torch.isfinite(out_nb_dec1).all()))
            self.assertTrue(bool(torch.isfinite(out_nb_dec2).all()))
            self.assertTrue(bool(torch.isfinite(out_nb_enc).all()))

            # 5. Standard video VAE __init__ never constructs unused upstream decoder or unused EncoderFCN3D
            p_36l_noenc = td_p / "vit3d_noenc_spy.safetensors"
            _write_synthetic_h3_vae(p_36l_noenc, arch="vit3d", num_layers=2, quant="dense", include_encoder=False)
            with (
                mock.patch.object(
                    env["minimax_vae"].ViT3DDecoder, "__init__",
                    side_effect=AssertionError("unexpected upstream ViT3DDecoder instantiation"),
                ),
                mock.patch.object(
                    env["minimax_vae"].EncoderFCN3D, "__init__",
                    side_effect=AssertionError("unexpected EncoderFCN3D instantiation on decoder-only ckpt"),
                ),
            ):
                m_36_spy, *_ = hv.load_h3_vae_model(p_36l_noenc, device="cpu", dtype="fp32")
            self.assertIsInstance(m_36_spy, env["minimax_vae"].MiniMaxH3VideoVAE)
            self.assertIsNone(m_36_spy.encoder)
            self.assertEqual(tuple(m_36_spy.decode(z_t1).shape), (1, 3, 1, 32, 32))


# -- U03: Fail-closed trust boundary ------------------------------------------

class TestTrustBoundary(unittest.TestCase):
    def test_corrupt_weights_and_validate_inputs_matrix(self):
        """U03: Reject all malformed checkpoints, filesystem hazards, and direct load_vae bypasses."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_p = td_p / "base_valid.safetensors"
            _write_synthetic_h3_vae(base_p, arch="sol", num_layers=2, quant="int8_convrot")
            from safetensors.torch import load_file  # noqa: PLC0415
            base_sd = load_file(str(base_p), device="cpu")

            # 1. Foreign checkpoints
            p_audio = td_p / "audio.safetensors"
            _save_safetensors(p_audio, {"pre_block.attn.zero_k_bias": torch.zeros(4)})
            with self.assertRaisesRegex(ValueError, "Audio VAE"):
                hv.detect_h3_vae_checkpoint(p_audio)

            p_flux = td_p / "flux.safetensors"
            _save_safetensors(p_flux, {"decoder.up_blocks.0.weight": torch.zeros(4, 4)})
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(p_flux)

            # 2. Non-contiguous block indices (0, 2 missing 1)
            gap_sd = {k.replace("blocks.1.", "blocks.2."): v for k, v in base_sd.items()}
            p_gap = td_p / "gap.safetensors"
            _save_safetensors(p_gap, gap_sd)
            with self.assertRaisesRegex(ValueError, "non-contiguous"):
                hv.detect_h3_vae_checkpoint(p_gap)

            # 3. Missing weight_scale, bad scale shape, non-positive / NaN / Inf weight_scale
            no_scale_sd = {k: v for k, v in base_sd.items() if k != "decoder.blocks.0.attn.to_qkv.weight_scale"}
            p_noscale = td_p / "noscale.safetensors"
            _save_safetensors(p_noscale, no_scale_sd)
            with self.assertRaisesRegex(ValueError, "weight_scale"):
                hv.detect_h3_vae_checkpoint(p_noscale)

            for tag, bad_scale in (
                ("bad_shape", torch.ones((10, 1), dtype=torch.float32)),
                ("zero", torch.zeros((768, 1), dtype=torch.float32)),
                ("negative", torch.full((768, 1), -0.1, dtype=torch.float32)),
                ("nan", torch.full((768, 1), float("nan"), dtype=torch.float32)),
                ("inf", torch.full((768, 1), float("inf"), dtype=torch.float32)),
            ):
                with self.subTest(bad_scale=tag):
                    sd_s = dict(base_sd)
                    sd_s["decoder.blocks.0.attn.to_qkv.weight_scale"] = bad_scale
                    p_s = td_p / f"scale_{tag}.safetensors"
                    _save_safetensors(p_s, sd_s)
                    with self.assertRaises(ValueError):
                        hv.detect_h3_vae_checkpoint(p_s)

            # 4. Oversize / invalid JSON / non-dict / NaN / bad groupsize / unsupported format in .comfy_quant
            bad_cq_payloads = {
                "oversize": b"{" + b" " * (hv._MAX_COMFY_QUANT_BYTES + 16) + b"}",
                "bad_utf8": b"\xff\xfe\xfd",
                "bad_json": b"{not-json",
                "list_json": b"[]",
                "nan_json": b'{"format": "int8_tensorwise", "x": NaN}',
                "inf_json": b'{"format": "int8_tensorwise", "x": Infinity}',
                "nvfp4": b'{"format": "nvfp4", "convrot": false}',
                "fp8": b'{"format": "float8_e4m3fn"}',
                "bool_gs_true": b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": true}',
                "bool_gs_false": b'{"format": "int8_tensorwise", "convrot": false, "convrot_groupsize": false}',
                "non_pow4_8": b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 8}',
                "non_pow4_128": b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 128}',
                "indivisible_1024": b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 1024}',
            }
            for tag, raw_b in bad_cq_payloads.items():
                with self.subTest(bad_cq=tag):
                    sd_c = dict(base_sd)
                    sd_c["decoder.blocks.0.attn.to_qkv.comfy_quant"] = torch.tensor(list(raw_b), dtype=torch.uint8)
                    p_c = td_p / f"cq_{tag}.safetensors"
                    _save_safetensors(p_c, sd_c)
                    with self.assertRaises(ValueError):
                        hv.detect_h3_vae_checkpoint(p_c)

            # 5. Non-standard JSON NaN/Infinity in safetensors header, truncated, oversize header, OOB data_offsets
            for tag, hdr_b, pay_b in (
                ("trunc_short", b"", b""),
                ("nan_hdr", b'{"__metadata__": {"v": NaN}}', b""),
                ("inf_hdr", b'{"__metadata__": {"v": Infinity}}', b""),
                ("oob_offsets", b'{"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}', b"\x00" * 4),
            ):
                with self.subTest(raw_st=tag):
                    p_r = td_p / f"raw_{tag}.safetensors"
                    if tag == "trunc_short":
                        p_r.write_bytes(b"\x01\x02")
                    else:
                        _write_raw_safetensors(p_r, hdr_b, pay_b)
                    with self.assertRaises(ValueError):
                        hv.detect_h3_vae_checkpoint(p_r)

            p_huge = td_p / "huge_hdr.safetensors"
            with open(p_huge, "wb") as fh:
                fh.write(struct.pack("<Q", hv._MAX_SAFETENSORS_HEADER_BYTES + 8))
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(p_huge)

            # 6. Filesystem hazards: directory, broken symlink, FIFO, missing file
            d_path = td_p / "dir_fake.safetensors"
            d_path.mkdir()
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(d_path)

            broken_link = td_p / "broken.safetensors"
            os.symlink(str(td_p / "does_not_exist.safetensors"), broken_link)
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(broken_link)

            if hasattr(os, "mkfifo"):
                fifo_path = td_p / "pipe.safetensors"
                os.mkfifo(fifo_path)
                with self.assertRaises(ValueError):
                    hv.detect_h3_vae_checkpoint(fifo_path)

            with self.assertRaises(FileNotFoundError):
                hv.detect_h3_vae_checkpoint(td_p / "missing.safetensors")

            # 7. VALIDATE_INPUTS & direct load_vae() bypass refusal
            vae_root = td_p / "models_vae"
            vae_root.mkdir()
            outside = td_p / "outside.safetensors"
            _write_synthetic_h3_vae(outside, arch="sol", num_layers=2, quant="dense")
            inside = vae_root / "ok.safetensors"
            _write_synthetic_h3_vae(inside, arch="sol", num_layers=2, quant="dense")
            esc_link = vae_root / "escape.safetensors"
            os.symlink(str(outside), esc_link)
            broken_in_root = vae_root / "broken_in.safetensors"
            os.symlink(str(vae_root / "nope.safetensors"), broken_in_root)
            dir_in_root = vae_root / "subdir.safetensors"
            dir_in_root.mkdir()

            fake_fp = _FakeFolderPaths([vae_root])
            with (
                mock.patch.object(hv, "_folder_paths", fake_fp),
                mock.patch("qf_internal.vae.nodes._folder_paths", fake_fp),
            ):
                self.assertIs(hv.QuantFuncH3VAE.VALIDATE_INPUTS("ok.safetensors"), True)
                self.assertIs(hv.QuantFuncH3VAE.VALIDATE_INPUTS("ok.safetensors", "auto", "auto"), True)
                bad_names = (
                    "", "   ", " ok.safetensors", "ok.safetensors ",
                    "a\x00b.safetensors", "../outside.safetensors",
                    str(outside), "sub\\ok.safetensors", "C:ok.safetensors",
                    "ok.pt", ".safetensors", "escape.safetensors",
                    "broken_in.safetensors", "subdir.safetensors", "missing.safetensors",
                )
                for bn in bad_names:
                    with self.subTest(validate_bad_name=bn):
                        res = hv.QuantFuncH3VAE.VALIDATE_INPUTS(bn, "auto", "auto")
                        self.assertIsInstance(res, str)
                self.assertIsInstance(hv.QuantFuncH3VAE.VALIDATE_INPUTS("ok.safetensors", "fp8", "auto"), str)
                self.assertIsInstance(hv.QuantFuncH3VAE.VALIDATE_INPUTS("ok.safetensors", "auto", "flash"), str)

                # Direct load_vae() call bypassing VALIDATE_INPUTS MUST still reject!
                node = hv.QuantFuncH3VAE()
                for bn in ("../outside.safetensors", str(outside), "escape.safetensors", "broken_in.safetensors"):
                    with self.subTest(direct_load_bypass=bn):
                        with self.assertRaises(ValueError):
                            node.load_vae(bn)
                with self.assertRaises(ValueError):
                    node.load_vae("ok.safetensors", dtype="fp8")
                with self.assertRaises(ValueError):
                    node.load_vae("ok.safetensors", attention_mode="bogus")

                # Positive QuantFuncH3VAE.load_vae() works both with 1-arg UI defaults and explicit Python kwargs
                (loaded_default,) = node.load_vae("ok.safetensors")
                self.assertIsInstance(loaded_default, _get_comfy_env()["csd"].VAE)
                (loaded_vae,) = node.load_vae("ok.safetensors", dtype="fp32", attention_mode="auto")
                self.assertIsInstance(loaded_vae, _get_comfy_env()["csd"].VAE)
                dec_ok = loaded_vae.decode(torch.zeros(1, 24, 1, 2, 2, dtype=torch.float32))
                self.assertEqual(tuple(dec_ok.shape), (1, 1, 32, 32, 3))

    def test_v1_dense_bias_source_config_and_v3_single_fd(self):
        """V1 & V3: Dense/bias dtype+shape checks, source_config type safety, RecursionError, single-FD open."""
        _get_comfy_env()
        from safetensors.torch import load_file  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_p = td_p / "base_v1.safetensors"
            _write_synthetic_h3_vae(base_p, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=True)
            base_sd = load_file(str(base_p), device="cpu")
            _t_hdr, base_meta, _ds, _fs = hv.read_safetensors_header(base_p)

            # 1. Single-FD V3 invariant: detect_h3_vae_checkpoint opens file once via os.open, 0 raw builtins.open!
            open_calls = []
            real_os_open = os.open
            real_builtin_open = builtins.open
            base_p_str = str(base_p)

            def _spy_os_open(path_arg, flags, *args, **kwargs):
                if os.fspath(path_arg) == base_p_str:
                    open_calls.append(("os.open", flags))
                return real_os_open(path_arg, flags, *args, **kwargs)

            def _forbid_builtin_open(file_arg, *args, **kwargs):
                if isinstance(file_arg, (str, os.PathLike)) and os.fspath(file_arg) == base_p_str:
                    raise AssertionError("detect_h3_vae_checkpoint must not call raw builtins.open on checkpoint")
                return real_builtin_open(file_arg, *args, **kwargs)

            with (
                mock.patch.object(os, "open", side_effect=_spy_os_open),
                mock.patch.object(builtins, "open", side_effect=_forbid_builtin_open),
            ):
                spec_ok = hv.detect_h3_vae_checkpoint(base_p, validate_scales=True)
            self.assertEqual(spec_ok.arch, "sol")
            self.assertEqual(len(open_calls), 1, f"expected single os.open, got {open_calls}")

            # 2. Invalid non-float dtypes on dense weights/vectors/biases/encoder tensors -> ValueError
            bad_dtype_keys = (
                "decoder.x_embedder.weight",
                "decoder.norm_out.weight",
                "decoder.proj_out.weight",
                "decoder.blocks.0.norm1.weight",
                "decoder.blocks.0.scale1",
                "decoder.blocks.0.attn.to_qkv.bias",
                "post_quant_conv.weight",
                "quant_conv.weight",
                "encoder.conv_in.weight",
            )
            for k in bad_dtype_keys:
                with self.subTest(bad_dtype_key=k):
                    sd_bad = dict(base_sd)
                    sd_bad[k] = torch.zeros(base_sd[k].shape, dtype=torch.int32)
                    p_bad = td_p / f"dtype_{k.replace('.', '_')}.safetensors"
                    _save_safetensors(p_bad, sd_bad, metadata=base_meta)
                    with self.assertRaises(ValueError):
                        hv.detect_h3_vae_checkpoint(p_bad)

            # 3. Invalid shapes on dense vectors & biases -> ValueError
            bad_shapes = (
                ("decoder.norm_out.weight", (256, 1)),
                ("decoder.x_embedder.bias", (257,)),
                ("decoder.blocks.0.attn.to_qkv.bias", (768, 1)),
                ("post_quant_conv.bias", (25,)),
            )
            for k, sh in bad_shapes:
                with self.subTest(bad_shape_key=k):
                    sd_bad = dict(base_sd)
                    sd_bad[k] = torch.zeros(sh, dtype=torch.float32)
                    p_bad = td_p / f"shape_{k.replace('.', '_')}.safetensors"
                    _save_safetensors(p_bad, sd_bad, metadata=base_meta)
                    with self.assertRaises(ValueError):
                        hv.detect_h3_vae_checkpoint(p_bad)

            # 4. Malformed source_config / vit_decoder_kwargs fields (bool/None/container) -> ValueError (never TypeError!)
            parsed_meta = json.loads(base_meta["minimax_h3_video_vae"])

            def _mutate_meta(mutator):
                m_copy = json.loads(json.dumps(parsed_meta))
                mutator(m_copy)
                return {"minimax_h3_video_vae": json.dumps(m_copy)}

            bad_meta_cases = (
                ("source_config_null", lambda m: m.__setitem__("source_config", None)),
                ("vit_kw_null", lambda m: m["source_config"].__setitem__("vit_decoder_kwargs", None)),
                ("vae_ratio_bool", lambda m: m["source_config"].__setitem__("vae_ratio", True)),
                ("vae_ratio_null", lambda m: m["source_config"].__setitem__("vae_ratio", None)),
                ("vae_ratio_list", lambda m: m["source_config"].__setitem__("vae_ratio", [16])),
                ("rope_theta_bool", lambda m: m["source_config"]["vit_decoder_kwargs"].__setitem__("rope_theta", False)),
                ("rope_theta_null", lambda m: m["source_config"]["vit_decoder_kwargs"].__setitem__("rope_theta", None)),
                ("heads_bool", lambda m: m["source_config"]["vit_decoder_kwargs"].__setitem__("heads", True)),
                ("ch_bool", lambda m: m["source_config"].__setitem__("ch", True)),
                ("ch_mult_bool_item", lambda m: m["source_config"].__setitem__("ch_mult", [1, True, 1, 1, 1, 1])),
                ("num_res_blocks_bool", lambda m: m["source_config"].__setitem__("num_res_blocks", False)),
            )
            for tag, fn in bad_meta_cases:
                with self.subTest(bad_source_cfg=tag):
                    p_mc = td_p / f"meta_{tag}.safetensors"
                    _save_safetensors(p_mc, base_sd, metadata=_mutate_meta(fn))
                    with self.assertRaises(ValueError):
                        hv.detect_h3_vae_checkpoint(p_mc)

            # 5. Deeply nested JSON normalized from RecursionError -> ValueError
            p_deep = td_p / "deep_json.safetensors"
            depth = sys.getrecursionlimit() + 500
            _write_raw_safetensors(p_deep, (b"[" * depth) + (b"]" * depth), b"")
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(p_deep)


# -- U04: Int8ConvRotLinear dtype lock, out_dtype, and torch._int_mm ----------

class TestQuantOps(unittest.TestCase):
    def test_int8_linear_dtype_lock_and_fallbacks(self):
        """U04: Explicit out_dtype, _apply FP32 scale / int8 weight lock, column-major _int_mm & CPU fallback."""
        gen = torch.Generator().manual_seed(42)
        in_f, out_f = 256, 256
        w_fp32 = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.1
        b_fp32 = torch.randn((out_f,), generator=gen, dtype=torch.float32) * 0.05
        q_w, q_s = _quantize_linear_weight(w_fp32, convrot=True, group_size=256)

        layer = hv.Int8ConvRotLinear(in_f, out_f, bias=True, convrot=True, convrot_groupsize=256, dtype=torch.float32)
        layer._buffers["weight"] = q_w
        layer._buffers["weight_scale"] = q_s.clone()
        with torch.no_grad():
            layer.bias.data = b_fp32.clone()

        # 1. _apply locks weight=int8 and weight_scale=float32 (losslessly!) across .half()/.bfloat16()/.to(fp16)
        orig_scale_bits = layer.weight_scale.clone()
        layer.half()
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        self.assertEqual(layer.bias.dtype, torch.float16)
        self.assertTrue(torch.equal(layer.weight_scale, orig_scale_bits))
        layer.bfloat16()
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        self.assertEqual(layer.bias.dtype, torch.bfloat16)
        layer.to(dtype=torch.float32)
        self.assertTrue(torch.equal(layer.weight_scale, orig_scale_bits))

        # 2. Mock ck.int8_linear: verify out_dtype == x.dtype (never None)
        ck_calls = []

        class _FakeCK:
            @staticmethod
            def int8_linear(x, weight, weight_scale, bias=None, out_dtype=None, **kw):
                ck_calls.append({
                    "x_dtype": x.dtype,
                    "out_dtype": out_dtype,
                    "w_dtype": weight.dtype,
                    "ws_dtype": weight_scale.dtype,
                    "convrot": kw.get("convrot"),
                    "gs": kw.get("convrot_groupsize"),
                })
                return torch.zeros((*x.shape[:-1], weight.shape[0]), dtype=out_dtype)

        with (
            mock.patch.object(hv, "_get_comfy_kitchen", return_value=_FakeCK),
            mock.patch.object(hv, "_is_cuda_tensor", return_value=True),
            mock.patch.object(hv, "_cuda_supports_int8_fast", return_value=True),
        ):
            for dt in (torch.float16, torch.bfloat16, torch.float32):
                x = torch.randn((4, in_f), dtype=dt)
                out = layer(x)
                self.assertEqual(out.dtype, dt)
        self.assertEqual(len(ck_calls), 3)
        for rec in ck_calls:
            self.assertIsNotNone(rec["out_dtype"])
            self.assertEqual(rec["out_dtype"], rec["x_dtype"])
            self.assertEqual(rec["w_dtype"], torch.int8)
            self.assertEqual(rec["ws_dtype"], torch.float32)
            self.assertTrue(rec["convrot"])
            self.assertEqual(rec["gs"], 256)

        # 3. Mock CUDA torch._int_mm: verify column-major stride (1, K), M<=16 padding to 17, & cos_sim > 0.998
        int_mm_calls = []

        def _fake_int_mm(a, b):
            int_mm_calls.append((tuple(a.shape), tuple(b.shape), b.stride(), b.is_contiguous()))
            return a.to(torch.int32) @ b.to(torch.int32)

        with (
            mock.patch.object(hv, "_get_comfy_kitchen", return_value=None),
            mock.patch.object(hv, "_is_cuda_tensor", return_value=True),
            mock.patch.object(hv, "_cuda_supports_int8_fast", return_value=True),
            mock.patch.object(torch, "_int_mm", side_effect=_fake_int_mm, create=True),
        ):
            for m in (1, 16, 17):
                x = torch.randn((m, in_f), generator=gen, dtype=torch.float32)
                out = layer(x)
                ref = F.linear(x, w_fp32, b_fp32)
                cos = float(F.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0).item())
                self.assertGreater(cos, 0.998, f"m={m} cos_sim={cos}")

        self.assertEqual(len(int_mm_calls), 3)
        self.assertEqual(int_mm_calls[0][0], (17, in_f))
        self.assertEqual(int_mm_calls[1][0], (17, in_f))
        self.assertEqual(int_mm_calls[2][0], (17, in_f))
        for _a_sh, _b_sh, b_stride, b_contig in int_mm_calls:
            self.assertEqual(b_stride, (1, in_f))
            self.assertFalse(b_contig)

        # 4. Non-multiple-of-8 N=10 and CPU path must NOT call torch._int_mm and still match dense ref
        w_n10 = torch.randn((10, in_f), generator=gen, dtype=torch.float32) * 0.1
        q_w10, q_s10 = _quantize_linear_weight(w_n10, convrot=True, group_size=256)
        layer10 = hv.Int8ConvRotLinear(in_f, 10, bias=False, convrot=True, convrot_groupsize=256, dtype=torch.float32)
        layer10._buffers["weight"] = q_w10
        layer10._buffers["weight_scale"] = q_s10

        n10_calls = []
        with (
            mock.patch.object(hv, "_get_comfy_kitchen", return_value=None),
            mock.patch.object(hv, "_is_cuda_tensor", return_value=True),
            mock.patch.object(hv, "_cuda_supports_int8_fast", return_value=True),
            mock.patch.object(torch, "_int_mm", side_effect=lambda a, b: n10_calls.append(1), create=True),
        ):
            x = torch.randn((5, in_f), generator=gen, dtype=torch.float32)
            out10 = layer10(x)
            ref10 = F.linear(x, w_n10)
            self.assertEqual(n10_calls, [])
            self.assertGreater(float(F.cosine_similarity(out10.reshape(-1), ref10.reshape(-1), dim=0).item()), 0.998)

        # Pure CPU path with rms_norm + residual + residual_scale
        x_cpu = torch.randn((2, 5, in_f), generator=gen, dtype=torch.float32)
        norm_w = torch.ones(in_f, dtype=torch.float32)
        res_t = torch.randn((2, 5, out_f), generator=gen, dtype=torch.float32)
        res_s = torch.full((out_f,), 0.3, dtype=torch.float32)
        out_cpu = layer(
            x_cpu, input_act="rms_norm", input_act_weight=norm_w, input_act_eps=1e-5,
            residual=res_t, residual_scale=res_s, use_comfy_kitchen=False,
        )
        ref_in = F.rms_norm(x_cpu, (in_f,), weight=norm_w, eps=1e-5)
        ref_cpu = torch.addcmul(res_t, F.linear(ref_in, w_fp32, b_fp32), res_s)
        self.assertGreater(float(F.cosine_similarity(out_cpu.reshape(-1), ref_cpu.reshape(-1), dim=0).item()), 0.998)

        # 5. fused_rms_rope_split_half pure PyTorch fallback matches comfy_kitchen eager
        q_in = torch.randn((1, 8, 4, 64), generator=gen, dtype=torch.float32)
        k_in = torch.randn((1, 8, 4, 64), generator=gen, dtype=torch.float32)
        freqs = hv.build_periodic_3d_rope_table(1, 2, 2, num_globals=4, device="cpu", dtype=torch.float32)
        scale = torch.ones(64, dtype=torch.float32)
        q_ck, k_ck = hv.fused_rms_rope_split_half(
            q_in.clone(), k_in.clone(), freqs, scale, eps=1e-5, rot_dim=48, inplace=False, use_comfy_kitchen=True
        )
        q_fb, k_fb = hv.fused_rms_rope_split_half(
            q_in.clone(), k_in.clone(), freqs, scale, eps=1e-5, rot_dim=48, inplace=False, use_comfy_kitchen=False
        )
        self.assertLess(float((q_ck - q_fb).abs().max().item()), 1e-5)
        self.assertLess(float((k_ck - k_fb).abs().max().item()), 1e-5)

    def test_attention_mode_dispatch_sol_and_36l(self):
        """A3: attention_mode='sdpa' vs ck.int8_attention (lightweight sq>=64 local-only & global SDPA lock; standard)."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_sol_i8 = td_p / "sol_attn_i8.safetensors"
            p_36l_i8 = td_p / "vit3d_attn_i8.safetensors"
            p_36l_dense = td_p / "vit3d_attn_dense.safetensors"
            _write_synthetic_h3_vae(p_sol_i8, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=False)
            _write_synthetic_h3_vae(p_36l_i8, arch="vit3d", num_layers=2, quant="int8_convrot", include_encoder=False)
            _write_synthetic_h3_vae(p_36l_dense, arch="vit3d", num_layers=2, quant="dense", include_encoder=False)

            attn_calls = []

            class _FakeAttnCK:
                @staticmethod
                def int8_attention_is_available(_dev):
                    return True

                @staticmethod
                def int8_attention(q, k, v):
                    attn_calls.append((int(q.shape[2]), int(k.shape[2])))
                    return F.scaled_dot_product_attention(q, k, v)

            with (
                mock.patch.object(hv, "_get_comfy_kitchen", return_value=_FakeAttnCK),
                mock.patch.object(hv, "_is_cuda_tensor", return_value=True),
                mock.patch.object(hv, "_cuda_supports_int8_fast", return_value=True),
            ):
                # 1. Lightweight INT8 auto on T=2, H=8, W=8 (local Sq=128 >= 64, global Sq=5):
                #    ck.int8_attention called ONLY for local sq>=64, NEVER for global sq==5!
                m_sol_auto, *_ = hv.load_h3_vae_model(p_sol_i8, device="cpu", dtype="fp32", attention_mode="auto")
                z_big = torch.randn(1, 24, 2, 8, 8, generator=torch.Generator().manual_seed(91))
                attn_calls.clear()
                _ = m_sol_auto.decode(z_big)
                self.assertGreater(len(attn_calls), 0)
                self.assertTrue(all(sq >= 64 for sq, _sk in attn_calls), f"unexpected small/global sq: {attn_calls}")
                self.assertNotIn(5, [sq for sq, _sk in attn_calls])

                # 2. Lightweight INT8 auto on small T=1, H=2, W=2 (repeated to T=5 -> local Sq=20 < 64): 0 int8_attention calls!
                z_small = torch.randn(1, 24, 1, 2, 2, generator=torch.Generator().manual_seed(92))
                attn_calls.clear()
                _ = m_sol_auto.decode(z_small)
                self.assertEqual(attn_calls, [])

                # 3. Lightweight INT8 attention_mode="sdpa" on T=2, H=8, W=8: 0 int8_attention calls!
                m_sol_sdpa, *_ = hv.load_h3_vae_model(p_sol_i8, device="cpu", dtype="fp32", attention_mode="sdpa")
                attn_calls.clear()
                _ = m_sol_sdpa.decode(z_big)
                self.assertEqual(attn_calls, [])

                # 4. Standard INT8 auto calls ck.int8_attention once per block; sdpa & dense make 0 calls!
                m_36_auto, *_ = hv.load_h3_vae_model(p_36l_i8, device="cpu", dtype="fp32", attention_mode="auto")
                attn_calls.clear()
                _ = m_36_auto.decode(z_small)
                self.assertEqual(len(attn_calls), 2)

                m_36_sdpa, *_ = hv.load_h3_vae_model(p_36l_i8, device="cpu", dtype="fp32", attention_mode="sdpa")
                attn_calls.clear()
                _ = m_36_sdpa.decode(z_small)
                self.assertEqual(attn_calls, [])

                m_36_dense, *_ = hv.load_h3_vae_model(p_36l_dense, device="cpu", dtype="fp32", attention_mode="auto")
                attn_calls.clear()
                _ = m_36_dense.decode(z_small)
                self.assertEqual(attn_calls, [])


# -- U05: Mixed F32 dense + I8 blocks alignment & CPU fp16 refusal ------------

class TestMixedDtype(unittest.TestCase):
    def test_f32_dense_with_i8_blocks_auto_dtype(self):
        """U05: Mixed F32 dense + I8 checkpoint aligns dense weights to FP16 on CUDA and FP32 on CPU."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vit3d_f32dense_i8.safetensors"
            _write_synthetic_h3_vae(
                p, arch="vit3d", num_layers=2, quant="int8_convrot", dense_dtype=torch.float32
            )

            # CUDA auto -> float16 for all dense params; int8 weight & float32 scale/stats preserved
            model_cuda, dev_c, dt_c, _spec = hv.load_h3_vae_model(p, device="cuda:0", dtype="auto")
            self.assertEqual(dev_c.type, "cuda")
            self.assertEqual(dt_c, torch.float16)
            self.assertEqual(model_cuda.post_quant_conv.weight.dtype, torch.float16)
            self.assertEqual(model_cuda.decoder.x_embedder.weight.dtype, torch.float16)
            self.assertIsNone(model_cuda.encoder)
            model_cuda._ensure_encoder()
            self.assertIsNotNone(model_cuda.encoder)
            self.assertEqual(model_cuda.encoder.conv_in.weight.dtype, torch.float16)
            blk0 = model_cuda.decoder.transformer_blocks[0]
            self.assertEqual(blk0.norm1.weight.dtype, torch.float16)
            self.assertEqual(blk0.scale1.dtype, torch.float16)
            self.assertEqual(blk0.to_qkv.weight.dtype, torch.int8)
            self.assertEqual(blk0.to_qkv.weight_scale.dtype, torch.float32)
            self.assertEqual(blk0.to_qkv.bias.dtype, torch.float16)
            self.assertEqual(model_cuda.latents_mean.dtype, torch.float32)
            self.assertEqual(model_cuda.latents_std.dtype, torch.float32)
            self.assertEqual(model_cuda.pixel_mean.dtype, torch.float32)
            self.assertEqual(model_cuda.pixel_std.dtype, torch.float32)

            # proj_out > 60000 in FP16 stays FP32 even after .half() on BOTH lightweight and standard video VAEs
            p_ovf = Path(td) / "sol_proj_overflow.safetensors"
            p_ovf_36 = Path(td) / "vit3d_proj_overflow.safetensors"
            _write_synthetic_h3_vae(
                p_ovf, arch="sol", num_layers=2, quant="int8_convrot",
                dense_dtype=torch.float32, proj_out_weight_scale=70000.0,
            )
            _write_synthetic_h3_vae(
                p_ovf_36, arch="vit3d", num_layers=2, quant="int8_convrot",
                dense_dtype=torch.float32, proj_out_weight_scale=70000.0,
            )
            m_ovf, _d, _dt, _sp = hv.load_h3_vae_model(p_ovf, device="cuda:0", dtype="auto")
            self.assertTrue(m_ovf._proj_out_fp32)
            self.assertEqual(m_ovf.proj_out.weight.dtype, torch.float32)
            m_ovf.half()
            self.assertEqual(m_ovf.proj_out.weight.dtype, torch.float32)

            m_ovf36, _d36, _dt36, _sp36 = hv.load_h3_vae_model(p_ovf_36, device="cuda:0", dtype="auto")
            self.assertTrue(m_ovf36._proj_out_fp32)
            self.assertEqual(m_ovf36.decoder.proj_out.weight.dtype, torch.float32)
            m_ovf36.half()
            self.assertEqual(m_ovf36.decoder.proj_out.weight.dtype, torch.float32)
            self.assertEqual(m_ovf36.decoder.x_embedder.weight.dtype, torch.float16)

            # CPU auto -> float32 (runs decode cleanly); CPU fp16 -> ValueError
            model_cpu, dev_cpu, dt_cpu, _spec2 = hv.load_h3_vae_model(p, device="cpu", dtype="auto")
            self.assertEqual(dev_cpu.type, "cpu")
            self.assertEqual(dt_cpu, torch.float32)
            out = model_cpu.decode(torch.randn(1, 24, 1, 2, 2))
            self.assertEqual(tuple(out.shape), (1, 3, 1, 32, 32))

            with self.assertRaisesRegex(ValueError, "fp16"):
                hv.load_h3_vae_model(p, device="cpu", dtype="fp16")


# -- U06: Lightweight 3D shifted-window geometry & periodic 3D RoPE -----------

class TestSolMath(unittest.TestCase):
    def test_window_geometry_and_periodic_rope(self):
        """U06: Exact window coverage, parity-1 10-global cross-block keys, and periodic 3D RoPE parity."""
        for t in (1, 2, 5, 7, 12):
            for h, w in ((1, 1), (17, 19), (32, 48)):
                plan = hv.build_shifted_window_3d_plan(t, h, w)
                n_pix = t * h * w
                nb = (t + 4) // 5
                self.assertEqual(plan.pixels, n_pix)
                self.assertEqual(plan.num_globals, nb * 5)
                self.assertEqual(plan.rows, n_pix + nb * 5)

                # Every pixel appears exactly once in each parity's local queries.
                for parity in (0, 1):
                    seen_q = []
                    max_global_keys = 0
                    for bk in plan.local[parity]:
                        seen_q.extend(bk.q_idx.reshape(-1).tolist())
                        g_count = bk.key_length - bk.query_length
                        max_global_keys = max(max_global_keys, g_count)
                        # Keys start with exact queries, followed by global rows in [n_pix, rows).
                        self.assertTrue(torch.equal(bk.k_idx[:, : bk.query_length], bk.q_idx))
                        g_keys = bk.k_idx[:, bk.query_length :]
                        self.assertTrue(bool((g_keys >= n_pix).all() and (g_keys < plan.rows).all()))
                    self.assertEqual(len(seen_q), n_pix)
                    self.assertEqual(len(set(seen_q)), n_pix)
                    if parity == 1 and t >= 7:
                        self.assertEqual(max_global_keys, 10)
                    elif parity == 0:
                        self.assertEqual(max_global_keys, 5)

                # Global buckets cover every global row exactly once.
                seen_g = []
                for bk in plan.global_buckets:
                    seen_g.extend(bk.q_idx.reshape(-1).tolist())
                self.assertEqual(sorted(seen_g), list(range(n_pix, plan.rows)))

        # Analytic periodic 3D RoPE verification across t_global_offset and parity
        freq_dim = 8
        inv_freq = [1.0 / (100.0 ** (f / freq_dim)) for f in range(freq_dim)]
        eye2 = torch.eye(2, dtype=torch.float32)

        for t_off in (0, 5, 10):
            for parity in (0, 1):
                t, h, w = 7, 5, 6
                nb = (t + 4) // 5
                ng = nb * 5
                tbl = hv.build_periodic_3d_rope_table(
                    t, h, w, parity=parity, t_global_offset=t_off, num_globals=ng, device="cpu", dtype=torch.float32
                )
                self.assertEqual(tuple(tbl.shape), (1, t * h * w + ng, 1, 24, 2, 2))
                # Global rows must be exact 2x2 identity matrices.
                glob_mats = tbl[0, t * h * w :, 0]
                self.assertLess(float((glob_mats - eye2).abs().max().item()), 1e-7)

                # Spot-check pixel rows against analytic formula.
                s = 8 if parity else 0
                st = 2 if parity else 0
                for tt, yy, xx in ((0, 0, 0), (3, 4, 5), (6, 2, 3)):
                    row_idx = (tt * h + yy) * w + xx
                    tm = (tt + t_off + st) % 5
                    ym = (yy + s) % 16
                    xm = (xx + s) % 16
                    coords = [((tm + 0.5) / 5.0) * 2.0 - 1.0, ((ym + 0.5) / 16.0) * 2.0 - 1.0, ((xm + 0.5) / 16.0) * 2.0 - 1.0]
                    for axis in range(3):
                        for f in range(freq_dim):
                            ang = 2.0 * math.pi * coords[axis] * inv_freq[f]
                            pair_idx = axis * freq_dim + f
                            got = tbl[0, row_idx, 0, pair_idx]
                            exp = torch.tensor([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                            self.assertLess(float((got - exp).abs().max().item()), 1e-6)


# -- U07: Frame count law, T=1 pt==3 retention, and non-finite input rejection -

class TestDecodeForward(unittest.TestCase):
    def test_frame_count_t1_and_nonfinite_reject(self):
        """U07: Exact 4*T - 3*((T+4)//5) frame counts, T=1 keeps pt==3, NaN/Inf rejected."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Plant distinct per-patch-t bias so pt==3 vs pt==0 is directly observable on T=1!
            proj_b = torch.zeros(3 * 4 * 16 * 16, dtype=torch.float32)
            proj_b_view = proj_b.view(3, 4, 16, 16)
            for pt in range(4):
                proj_b_view[:, pt, :, :] = -1.5 + pt * 1.0  # pt=0->-1.5, pt=3->+1.5
            p_sol = td_p / "sol_t1.safetensors"
            p_36l = td_p / "vit3d_t1.safetensors"
            _write_synthetic_h3_vae(
                p_sol, arch="sol", num_layers=2, quant="int8_convrot",
                proj_out_bias_override=proj_b, proj_out_weight_scale=1e-4,
            )
            _write_synthetic_h3_vae(p_36l, arch="vit3d", num_layers=2, quant="int8_convrot")

            m_sol, *_ = hv.load_h3_vae_model(p_sol, device="cpu", dtype="fp32")
            m_36l, *_ = hv.load_h3_vae_model(p_36l, device="cpu", dtype="fp32")

            for t_lat in (1, 2, 3, 5, 6, 7, 12, 32, 37):
                exp_f = 4 * t_lat - 3 * ((t_lat + 4) // 5)
                self.assertEqual(hv.sol_output_frames(t_lat), exp_f)
                self.assertEqual(m_sol.decode_output_shape((1, 24, t_lat, 2, 2))[2], exp_f)
                self.assertEqual(m_36l.decode_output_shape((1, 24, t_lat, 2, 2))[2], exp_f)

            for t_lat, exp_f in ((1, 1), (2, 5), (5, 17), (7, 22)):
                z = torch.zeros(1, 24, t_lat, 2, 2, dtype=torch.float32)
                o_sol = m_sol.decode(z)
                self.assertEqual(tuple(o_sol.shape), (1, 3, exp_f, 32, 32))
                self.assertEqual(o_sol.dtype, torch.float32)
                self.assertGreaterEqual(float(o_sol.min().item()), 0.0)
                self.assertLessEqual(float(o_sol.max().item()), 1.0)
                if t_lat == 1:
                    # With pt==3 bias = +1.5 -> (1.5 * 0.229 + 0.485) ~= 0.828; pt==0 bias = -1.5 -> ~= 0.14
                    self.assertGreater(float(o_sol.mean().item()), 0.70)

            o_36_t1 = m_36l.decode(torch.zeros(1, 24, 1, 2, 2, dtype=torch.float32))
            self.assertEqual(tuple(o_36_t1.shape), (1, 3, 1, 32, 32))
            o_36_t2 = m_36l.decode(torch.zeros(1, 24, 2, 2, 2, dtype=torch.float32))
            self.assertEqual(tuple(o_36_t2.shape), (1, 3, 5, 32, 32))

            # Non-finite input rejection on both lightweight and standard video VAEs
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                z_bad = torch.zeros(1, 24, 1, 2, 2, dtype=torch.float32)
                z_bad[0, 0, 0, 0, 0] = bad_val
                for model in (m_sol, m_36l):
                    with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                        model.decode(z_bad)
                    with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                        model.decode_tiled(z_bad)

    def test_still_image_t1_repeat5_parity_sol_and_36l(self):
        """Live L40S fix #1: T==1 still latent repeats to 5 before decoding and keeps 1st valid frame."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_sol = td_p / "sol_rep5.safetensors"
            p_36l = td_p / "vit3d_rep5.safetensors"
            _write_synthetic_h3_vae(
                p_sol, arch="sol", num_layers=2, quant="dense", include_encoder=False,
                proj_out_weight_scale=0.1, seed=211,
            )
            _write_synthetic_h3_vae(
                p_36l, arch="vit3d", num_layers=2, quant="dense", include_encoder=False,
                proj_out_weight_scale=0.1, seed=212,
            )
            m_sol, *_ = hv.load_h3_vae_model(p_sol, device="cpu", dtype="fp32")
            m_36l, *_ = hv.load_h3_vae_model(p_36l, device="cpu", dtype="fp32")

            z_t1 = torch.randn(1, 24, 1, 4, 4, generator=torch.Generator().manual_seed(213))
            z_t5 = z_t1.repeat(1, 1, 5, 1, 1)

            # 1. Lightweight: decode(z_t1) == decode(z_t5)[:, :, :1], and decode_tiled(z_t1) == decode_tiled(z_t5)[:, :, :1]
            sol_t1 = m_sol.decode(z_t1)
            sol_t5_f0 = m_sol.decode(z_t5)[:, :, :1]
            self.assertEqual(tuple(sol_t1.shape), (1, 3, 1, 64, 64))
            self.assertLess(float((sol_t1 - sol_t5_f0).abs().max().item()), 1e-5)

            sol_tiled_t1 = m_sol.decode_tiled(z_t1, tile_x=2, tile_y=2, overlap=0)
            sol_tiled_t5_f0 = m_sol.decode_tiled(z_t5, tile_x=2, tile_y=2, overlap=0)[:, :, :1]
            self.assertLess(float((sol_tiled_t1 - sol_tiled_t5_f0).abs().max().item()), 1e-5)

            # Confirm repeat(5) is materially distinct from un-repeated T=1 chunk forward
            lm_s = m_sol.latents_mean.view(1, -1, 1, 1, 1)
            ls_s = m_sol.latents_std.view(1, -1, 1, 1, 1)
            z_den_s = z_t1 * ls_s + lm_s
            sol_unrep = m_sol._finalize_pixels(m_sol._decode_sol_raw_chunk(z_den_s, 0))
            self.assertGreater(float((sol_t1 - sol_unrep).abs().max().item()), 1e-4)

            # 2. Standard: decode(z_t1) & decode_tiled(z_t1) match full 5-block tiled_decode[:, :, 3:4]
            lm_36 = m_36l.latents_mean.view(1, -1, 1, 1, 1)
            ls_36 = m_36l.latents_std.view(1, -1, 1, 1, 1)
            z_den_36 = z_t1 * ls_36 + lm_36
            ref_36 = m_36l._finalize_pixels(m_36l.tiled_decode(z_den_36.repeat(1, 1, 5, 1, 1))[:, :, 3:4])
            got_36 = m_36l.decode(z_t1)
            self.assertEqual(tuple(got_36.shape), (1, 3, 1, 64, 64))
            self.assertLess(float((got_36 - ref_36).abs().max().item()), 1e-5)

            ref_36_tiled = m_36l._finalize_pixels(
                m_36l.tiled_decode(
                    z_den_36.repeat(1, 1, 5, 1, 1),
                    tile_y_px=32, tile_x_px=32, overlap_y_px=0, overlap_x_px=0,
                )[:, :, 3:4]
            )
            got_36_tiled = m_36l.decode_tiled(z_t1, tile_x=2, tile_y=2, overlap=0)
            self.assertLess(float((got_36_tiled - ref_36_tiled).abs().max().item()), 1e-5)

            # Confirm standard repeat(5) differs from un-repeated T=1 tiled_decode[:, :, -1:]
            unrep_36 = m_36l._finalize_pixels(m_36l.tiled_decode(z_den_36)[:, :, -1:])
            self.assertGreater(float((got_36 - unrep_36).abs().max().item()), 1e-4)

            # Invalid latent shape rejected on standard decode_tiled as well
            with self.assertRaises(ValueError):
                m_36l.decode_tiled(torch.zeros(1, 24, 4, 4))


# -- U08: EncoderFCN3D parity (T=1 & video) & decoder-only refusal ------------

class TestEncode(unittest.TestCase):
    def test_encoder_t1_video_and_decoder_only_reject(self):
        """U08: Lightweight/standard encode parity with upstream EncoderFCN3D for T=1 & T=17; decoder-only fails closed."""
        env = _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_sol_enc = td_p / "sol_enc.safetensors"
            p_sol_noenc = td_p / "sol_noenc.safetensors"
            p_36l_enc = td_p / "vit3d_enc.safetensors"
            _write_synthetic_h3_vae(p_sol_enc, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=True, seed=55)
            _write_synthetic_h3_vae(p_sol_noenc, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=False, seed=55)
            _write_synthetic_h3_vae(p_36l_enc, arch="vit3d", num_layers=2, quant="int8_convrot", include_encoder=True, seed=55)

            m_sol, *_ = hv.load_h3_vae_model(p_sol_enc, device="cpu", dtype="fp32")
            m_36l, *_ = hv.load_h3_vae_model(p_36l_enc, device="cpu", dtype="fp32")
            m_noenc, *_ = hv.load_h3_vae_model(p_sol_noenc, device="cpu", dtype="fp32")

            self.assertIsNone(m_sol.encoder)
            self.assertIsNone(m_36l.encoder)

            gen = torch.Generator().manual_seed(11)
            x_t1 = torch.randn((1, 3, 1, 32, 32), generator=gen, dtype=torch.float32).clamp(-1.0, 1.0)
            z_sol_t1 = m_sol.encode(x_t1)
            z_36l_t1 = m_36l.encode(x_t1)
            self.assertIsInstance(m_sol.encoder, env["minimax_vae"].EncoderFCN3D)
            self.assertIsInstance(m_36l.encoder, env["minimax_vae"].EncoderFCN3D)
            self.assertEqual(tuple(z_sol_t1.shape), (1, 24, 1, 2, 2))
            self.assertEqual(tuple(z_36l_t1.shape), (1, 24, 1, 2, 2))
            self.assertLess(float((z_sol_t1 - z_36l_t1).abs().max().item()), 1e-5)

            x_t17 = torch.randn((1, 3, 17, 32, 32), generator=gen, dtype=torch.float32).clamp(-1.0, 1.0)
            z_sol_t17 = m_sol.encode(x_t17)
            z_36l_t17 = m_36l.encode(x_t17)
            self.assertEqual(tuple(z_sol_t17.shape), (1, 24, 2, 2, 2))
            self.assertEqual(tuple(z_36l_t17.shape), (1, 24, 2, 2, 2))
            self.assertLess(float((z_sol_t17 - z_36l_t17).abs().max().item()), 1e-5)

            # Non-finite pixels rejected
            x_nan = x_t1.clone()
            x_nan[0, 0, 0, 0, 0] = float("nan")
            with self.assertRaises(ValueError):
                m_sol.encode(x_nan)
            with self.assertRaises(ValueError):
                m_36l.encode(x_nan)

            # Decoder-only checkpoint refuses encode() and encode_tiled()
            with self.assertRaisesRegex(RuntimeError, "decoder-only"):
                m_noenc.encode(x_t1)
            with self.assertRaisesRegex(RuntimeError, "decoder-only"):
                m_noenc.encode_tiled(x_t1)

    def test_encode_tiled_alignment_4d_video_pad_and_cpu_bf16(self):
        """A2/G2/G1/A3: Aligned/unaligned encode_tiled, 4D encode, T=5 video pad, and CPU bf16 encode+decode."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_sol = td_p / "sol_enc_full.safetensors"
            p_36l = td_p / "vit3d_enc_full.safetensors"
            _write_synthetic_h3_vae(p_sol, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=True, seed=155)
            _write_synthetic_h3_vae(p_36l, arch="vit3d", num_layers=2, quant="int8_convrot", include_encoder=True, seed=155)

            m_sol, *_ = hv.load_h3_vae_model(p_sol, device="cpu", dtype="fp32")
            m_36l, *_ = hv.load_h3_vae_model(p_36l, device="cpu", dtype="fp32")

            gen = torch.Generator().manual_seed(156)
            x64 = torch.randn((1, 3, 1, 64, 64), generator=gen, dtype=torch.float32).clamp(-1.0, 1.0)
            x4d = torch.randn((1, 3, 32, 32), generator=gen, dtype=torch.float32).clamp(-1.0, 1.0)
            x_t5 = torch.randn((1, 3, 5, 32, 32), generator=gen, dtype=torch.float32).clamp(-1.0, 1.0)

            for tag, m in (("sol", m_sol), ("36l", m_36l)):
                with self.subTest(arch=tag):
                    # 1. Multi-tile encode_tiled with overlap=0 matches quadrant-stitched encode
                    z_ov0 = m.encode_tiled(x64, tile_x=32, tile_y=32, overlap=0)
                    q_tl = m.encode(x64[..., :32, :32])
                    q_tr = m.encode(x64[..., :32, 32:])
                    q_bl = m.encode(x64[..., 32:, :32])
                    q_br = m.encode(x64[..., 32:, 32:])
                    ref_q = torch.cat([torch.cat([q_tl, q_tr], dim=-1), torch.cat([q_bl, q_br], dim=-1)], dim=-2)
                    self.assertEqual(tuple(z_ov0.shape), (1, 24, 1, 4, 4))
                    self.assertLess(float((z_ov0 - ref_q).abs().max().item()), 1e-5)

                    # 2. Multi-tile encode_tiled with overlap=16
                    z_ov16 = m.encode_tiled(x64, tile_x=48, tile_y=48, overlap=16)
                    self.assertEqual(tuple(z_ov16.shape), (1, 24, 1, 4, 4))
                    self.assertTrue(bool(torch.isfinite(z_ov16).all()))

                    # 3. Unaligned tile_x/tile_y/overlap (40/100/10) floor-aligns cleanly to multiples of 16
                    z_u40 = m.encode_tiled(x64, tile_x=40, tile_y=40, overlap=0)
                    self.assertEqual(tuple(z_u40.shape), (1, 24, 1, 4, 4))
                    self.assertLess(float((z_u40 - z_ov0).abs().max().item()), 1e-6)

                    z_u100 = m.encode_tiled(x64, tile_x=100, tile_y=40, overlap=10)
                    self.assertEqual(tuple(z_u100.shape), (1, 24, 1, 4, 4))
                    self.assertTrue(bool(torch.isfinite(z_u100).all()))

                    # 4. Non-16-aligned spatial input raises ValueError
                    with self.assertRaises(ValueError):
                        m.encode(torch.zeros(1, 3, 1, 50, 64))
                    with self.assertRaises(ValueError):
                        m.encode_tiled(torch.zeros(1, 3, 1, 50, 64), tile_x=32, tile_y=32, overlap=0)

                    # 5. 4D image input matches 5D [B, 3, 1, H, W]
                    z_4d = m.encode(x4d)
                    z_5d = m.encode(x4d.unsqueeze(2))
                    self.assertEqual(tuple(z_4d.shape), (1, 24, 1, 2, 2))
                    self.assertLess(float((z_4d - z_5d).abs().max().item()), 1e-6)

                    # 6. Non-17-multiple video (T=5) pads cleanly to 17 frames -> 2 latent tokens
                    z_t5 = m.encode(x_t5)
                    self.assertEqual(tuple(z_t5.shape), (1, 24, 2, 2, 2))
                    self.assertTrue(bool(torch.isfinite(z_t5).all()))

            self.assertLess(float((m_sol.encode(x_t5) - m_36l.encode(x_t5)).abs().max().item()), 1e-5)

            # 7. CPU dtype="bf16" supports BOTH encode/encode_tiled AND decode on lightweight and standard (G1 fix)
            for tag, p in (("sol", p_sol), ("36l", p_36l)):
                with self.subTest(cpu_bf16_arch=tag):
                    m_bf, _d, dt_bf, _sp = hv.load_h3_vae_model(p, device="cpu", dtype="bf16")
                    self.assertEqual(dt_bf, torch.bfloat16)
                    self.assertIsNone(m_bf.encoder)
                    z_bf1 = m_bf.encode(x4d.to(torch.bfloat16))
                    z_bf5 = m_bf.encode(x_t5.to(torch.bfloat16))
                    z_bft = m_bf.encode_tiled(x64.to(torch.bfloat16), tile_x=32, tile_y=32, overlap=0)
                    self.assertEqual(tuple(z_bf1.shape), (1, 24, 1, 2, 2))
                    self.assertEqual(tuple(z_bf5.shape), (1, 24, 2, 2, 2))
                    self.assertEqual(tuple(z_bft.shape), (1, 24, 1, 4, 4))
                    self.assertTrue(
                        bool(torch.isfinite(z_bf1).all())
                        and bool(torch.isfinite(z_bf5).all())
                        and bool(torch.isfinite(z_bft).all())
                    )
                    # Encoder parameter and floating buffer dtypes are losslessly restored to bfloat16 after encode!
                    self.assertTrue(all(param.dtype == torch.bfloat16 for param in m_bf.encoder.parameters()))
                    self.assertTrue(
                        all(buf.dtype == torch.bfloat16 for buf in m_bf.encoder.buffers() if buf.is_floating_point())
                    )
                    dec_bf1 = m_bf.decode(z_bf1.to(torch.bfloat16))
                    dec_bf2 = m_bf.decode(z_bf5.to(torch.bfloat16))
                    self.assertEqual(tuple(dec_bf1.shape), (1, 3, 1, 32, 32))
                    self.assertEqual(tuple(dec_bf2.shape), (1, 3, 5, 32, 32))
                    self.assertTrue(bool(torch.isfinite(dec_bf1).all()) and bool(torch.isfinite(dec_bf2).all()))

    def test_cuda_lacks_native_bf16_matrix(self):
        """R5: _cuda_lacks_native_bf16 covers SM75/SM80+/index=None->current_device()/CPU/unavailable/exceptions."""
        self.assertFalse(hv._cuda_lacks_native_bf16(None))
        self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cpu")))
        self.assertFalse(hv._cuda_lacks_native_bf16(types.SimpleNamespace(type="mps", index=0)))

        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda", 0)))

        cap_map = {
            0: (7, 5),
            1: (8, 0),
            2: (8, 6),
            3: (8, 9),
            4: (12, 0),
        }
        seen_indices = []

        def _fake_cap(idx):
            seen_indices.append(idx)
            return cap_map[idx]

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", side_effect=_fake_cap),
            mock.patch.object(torch.cuda, "current_device", return_value=3),
        ):
            self.assertTrue(hv._cuda_lacks_native_bf16(torch.device("cuda", 0)))
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda", 1)))
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda", 2)))
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda", 3)))
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda", 4)))
            # index=None must query torch.cuda.current_device() (3 -> SM89), never hardcode 0 (SM75)
            seen_indices.clear()
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda")))
            self.assertEqual(seen_indices, [3])

        seen_cur = []

        def _fake_cap_cur(idx):
            seen_cur.append(idx)
            return (7, 5)

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", side_effect=_fake_cap_cur),
            mock.patch.object(torch.cuda, "current_device", return_value=2),
        ):
            self.assertTrue(hv._cuda_lacks_native_bf16(torch.device("cuda")))
            self.assertEqual(seen_cur, [2])

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", side_effect=RuntimeError("cap boom")),
        ):
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda", 0)))

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", side_effect=RuntimeError("cur boom")),
        ):
            self.assertFalse(hv._cuda_lacks_native_bf16(torch.device("cuda")))

    def test_encode_moments_safe_sm75_bf16_restore_autocast_and_lock(self):
        """R5: SM75 CUDA BF16 path upcasts under disabled autocast, holds per-encoder lock, and restores buffers on ok & exception."""
        test_case = self

        class _EncWithBuffers(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones((2, 2, 1, 1, 1), dtype=torch.bfloat16))
                self.register_buffer("scale_buf", torch.full((1,), 2.0, dtype=torch.bfloat16))
                self.register_buffer("step_cnt", torch.tensor([7], dtype=torch.int64))
                self.sub = torch.nn.Module()
                self.sub.weight = torch.nn.Parameter(torch.ones((1,), dtype=torch.bfloat16))
                self.sub.register_buffer("sub_scale", torch.full((1,), 1.0, dtype=torch.bfloat16))
                self.should_fail = False
                self.saw_fp32 = False
                self.saw_lock_held = False
                self.saw_autocast_off = False

            def forward(self, inp):
                if isinstance(inp, torch.Tensor):
                    test_case.assertEqual(inp.dtype, torch.float32)
                    test_case.assertEqual(self.weight.dtype, torch.float32)
                    test_case.assertEqual(self.scale_buf.dtype, torch.float32)
                    test_case.assertEqual(self.sub.weight.dtype, torch.float32)
                    test_case.assertEqual(self.sub.sub_scale.dtype, torch.float32)
                    test_case.assertEqual(self.step_cnt.dtype, torch.int64)
                    self.saw_fp32 = True
                    enc_lock = getattr(self, "_qf_fp32_cast_lock", None)
                    test_case.assertIsNotNone(enc_lock)
                    acquired = enc_lock.acquire(blocking=False)
                    if acquired:
                        enc_lock.release()
                    self.saw_lock_held = not acquired
                    self.saw_autocast_off = bool(ac_active[0])
                    if self.should_fail:
                        raise RuntimeError("injected encode failure")
                    return F.conv3d(inp, self.weight) * self.scale_buf.view(1, 1, 1, 1, 1) + self.sub.sub_scale.view(1, 1, 1, 1, 1)
                return inp._data.to(dtype=self.weight.dtype)

        class _FakeCudaInput:
            def __init__(self, data, device_index=1, forbid_float=False):
                self._data = data
                self.device = torch.device("cuda", device_index)
                self.dtype = data.dtype
                self._forbid_float = forbid_float

            def float(self):
                if self._forbid_float:
                    raise AssertionError("must not upcast input on SM80+ CUDA")
                return self._data.float()

        ac_events = []
        ac_active = [False]

        class _FakeAutocast:
            def __init__(self, device_type, enabled=True):
                self.device_type = device_type
                self.enabled = enabled

            def __enter__(self):
                ac_events.append(("enter", self.device_type, self.enabled))
                if self.enabled is False:
                    ac_active[0] = True
                return self

            def __exit__(self, exc_type, exc, tb):
                ac_active[0] = False
                ac_events.append(("exit", self.device_type, self.enabled))
                return False

        enc = _EncWithBuffers()
        qc = types.SimpleNamespace(
            weight=torch.ones((2, 2, 1, 1, 1), dtype=torch.bfloat16),
            bias=torch.zeros((2,), dtype=torch.bfloat16),
        )
        fake_x_bf16 = _FakeCudaInput(torch.ones((1, 2, 1, 2, 2), dtype=torch.bfloat16), device_index=1)
        cap_seen = []

        def _cap_sm75(idx):
            cap_seen.append(idx)
            return (7, 5)

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", side_effect=_cap_sm75),
            mock.patch.object(hv.torch, "amp", types.SimpleNamespace(autocast=_FakeAutocast), create=True),
        ):
            out = hv._encode_moments_safe(enc, qc, fake_x_bf16)
            self.assertEqual(cap_seen, [1])
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertTrue(enc.saw_fp32)
            self.assertTrue(enc.saw_lock_held)
            self.assertTrue(enc.saw_autocast_off)
            self.assertEqual(ac_events, [("enter", "cuda", False), ("exit", "cuda", False)])
            self.assertTrue(all(p.dtype == torch.bfloat16 for p in enc.parameters()))
            self.assertEqual(enc.scale_buf.dtype, torch.bfloat16)
            self.assertEqual(enc.sub.sub_scale.dtype, torch.bfloat16)
            self.assertEqual(enc.step_cnt.dtype, torch.int64)
            lock_obj = getattr(enc, "_qf_fp32_cast_lock", None)
            self.assertIsNotNone(lock_obj)
            self.assertIs(type(lock_obj), type(threading.Lock()))
            self.assertTrue(lock_obj.acquire(blocking=False))
            lock_obj.release()

            # quant_conv-only BF16 on SM75 also triggers safe FP32 path and restores buffers
            fake_x_f32 = _FakeCudaInput(torch.ones((1, 2, 1, 2, 2), dtype=torch.float32), device_index=1)
            ac_events.clear()
            out_qc = hv._encode_moments_safe(enc, qc, fake_x_f32)
            self.assertEqual(out_qc.dtype, torch.float32)
            self.assertEqual(enc.scale_buf.dtype, torch.bfloat16)
            self.assertEqual(enc.sub.sub_scale.dtype, torch.bfloat16)
            self.assertIs(getattr(enc, "_qf_fp32_cast_lock", None), lock_obj)
            self.assertEqual(ac_events, [("enter", "cuda", False), ("exit", "cuda", False)])

            # input-only BF16 (x=bf16, quant_conv=fp32) under ComfyUI's torch.inference_mode()
            # kills left-disjunct deletion (x.dtype == bfloat16) and verifies non-inference restore
            qc_f32 = types.SimpleNamespace(
                weight=torch.ones((2, 2, 1, 1, 1), dtype=torch.float32),
                bias=torch.zeros((2,), dtype=torch.float32),
            )
            enc.saw_fp32 = False
            enc.saw_lock_held = False
            enc.saw_autocast_off = False
            ac_events.clear()
            with torch.inference_mode():
                out_x_only = hv._encode_moments_safe(enc, qc_f32, fake_x_bf16)
            self.assertEqual(out_x_only.dtype, torch.float32)
            self.assertTrue(enc.saw_fp32)
            self.assertTrue(enc.saw_lock_held)
            self.assertTrue(enc.saw_autocast_off)
            self.assertEqual(ac_events, [("enter", "cuda", False), ("exit", "cuda", False)])
            self.assertTrue(all(p.dtype == torch.bfloat16 and not p.is_inference() for p in enc.parameters()))
            self.assertEqual(enc.scale_buf.dtype, torch.bfloat16)
            self.assertFalse(enc.scale_buf.is_inference())
            self.assertEqual(enc.sub.sub_scale.dtype, torch.bfloat16)
            self.assertFalse(enc.sub.sub_scale.is_inference())

            # Exception path still restores parameters & buffers and releases the lock
            enc.should_fail = True
            ac_events.clear()
            with self.assertRaisesRegex(RuntimeError, "injected encode failure"):
                hv._encode_moments_safe(enc, qc, fake_x_bf16)
            self.assertEqual(ac_events, [("enter", "cuda", False), ("exit", "cuda", False)])
            self.assertTrue(all(p.dtype == torch.bfloat16 for p in enc.parameters()))
            self.assertEqual(enc.scale_buf.dtype, torch.bfloat16)
            self.assertEqual(enc.sub.sub_scale.dtype, torch.bfloat16)
            self.assertEqual(enc.step_cnt.dtype, torch.int64)
            self.assertTrue(lock_obj.acquire(blocking=False))
            lock_obj.release()

        # Negative control: SM89 CUDA stays on native BF16 path without upcast or autocast override
        enc.should_fail = False
        ac_events.clear()
        fake_x_sm89 = _FakeCudaInput(
            torch.ones((1, 2, 1, 2, 2), dtype=torch.bfloat16),
            device_index=0,
            forbid_float=True,
        )
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
            mock.patch.object(hv.torch, "amp", types.SimpleNamespace(autocast=_FakeAutocast), create=True),
            mock.patch.object(hv.F, "conv3d", side_effect=lambda h, qw, qb: h) as mock_conv,
        ):
            out_sm89 = hv._encode_moments_safe(enc, qc, fake_x_sm89)
        self.assertEqual(out_sm89.dtype, torch.bfloat16)
        self.assertEqual(mock_conv.call_args.args[1].dtype, torch.bfloat16)
        self.assertEqual(ac_events, [])
        self.assertEqual(enc.scale_buf.dtype, torch.bfloat16)


# -- U09: Lightweight monotonic OOM state machine, except-outside cleanup, FFN chunk --

class TestOOMStateMachine(unittest.TestCase):
    def test_sol_monotonic_backoff_and_except_release(self):
        """U09: Strictly monotonic OOM transitions, empty_cache outside except, non-OOM re-raise, FFN chunk parity."""
        _get_comfy_env()
        # 1. Strict monotonicity for all cur in {15, 10, 6, 5, 4, 3, 2}
        for c in (15, 10, 6, 5, 4, 3, 2):
            nxt = hv.next_oom_temporal_chunk(c, 5)
            self.assertLess(nxt, c, f"next_oom_temporal_chunk({c}, 5) -> {nxt} did not strictly decrease")
            self.assertGreaterEqual(nxt, 1)
        self.assertEqual(hv.next_oom_temporal_chunk(1, 5), 1)
        self.assertEqual(hv.next_oom_temporal_chunk(15, 5), 5)
        self.assertEqual(hv.next_oom_temporal_chunk(10, 5), 5)
        self.assertEqual(hv.next_oom_temporal_chunk(5, 5), 1)
        self.assertEqual(hv.next_oom_temporal_chunk(4, 5), 1)
        self.assertEqual(hv.next_oom_temporal_chunk(3, 5), 1)
        self.assertEqual(hv.next_oom_temporal_chunk(2, 5), 1)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sol_oom.safetensors"
            _write_synthetic_h3_vae(p, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=False)
            model, *_ = hv.load_h3_vae_model(p, device="cpu", dtype="fp32")

            # 2. FFN row-chunk parity: chunk_rows=4 vs full rows
            z_sm = torch.randn(1, 24, 2, 2, 2, generator=torch.Generator().manual_seed(9))
            model._ffn_chunk_rows_override = None
            out_full = model.decode(z_sm)
            model._ffn_chunk_rows_override = 4
            out_chunked = model.decode(z_sm)
            model._ffn_chunk_rows_override = None
            self.assertLess(float((out_full - out_chunked).abs().max().item()), 1e-5)

            # 3. Full monotonic backoff trace + sys.exc_info() == (None, None, None) at empty_cache
            class _FrameSentinel:
                pass

            z_bt = torch.randn(2, 24, 7, 2, 2, generator=torch.Generator().manual_seed(10))
            seen_states = []
            exc_info_at_empty = []
            sentinel_alive = []
            sentinel_ref = [None]
            orig_exec = model._execute_sol_plan

            def _oom_until_spatial(z_d, ob, cur_batch, chunk_t, spatial_tile, spatial_overlap, *, first_frame_only=False):
                seen_states.append((cur_batch, chunk_t, spatial_tile))
                if spatial_tile != (1, 1):
                    local_tok = _FrameSentinel()
                    sentinel_ref[0] = weakref.ref(local_tok)
                    raise RuntimeError("CUDA out of memory during decode")
                # Validate real spatial-tiled execution on first frame chunk, populate remaining frames fast.
                first_out = orig_exec(
                    z_d[:1, :, :1], ob[:1, :, :1], 1, 1, spatial_tile, spatial_overlap, first_frame_only=first_frame_only
                )
                self.assertEqual(tuple(first_out.shape), (1, 3, 1, 32, 32))
                return ob.fill_(0.5)

            def _spy_empty(_dev=None):
                exc_info_at_empty.append(sys.exc_info())
                sentinel_alive.append(sentinel_ref[0] is not None and sentinel_ref[0]() is not None)

            with (
                mock.patch.object(model, "_execute_sol_plan", side_effect=_oom_until_spatial),
                mock.patch.object(hv, "_empty_device_cache", side_effect=_spy_empty),
            ):
                out_rec = model.decode(z_bt)

            self.assertEqual(tuple(out_rec.shape), (2, 3, 22, 32, 32))
            self.assertEqual(
                seen_states,
                [(2, 7, None), (1, 7, None), (1, 5, None), (1, 1, None), (1, 1, (1, 1))],
            )
            self.assertEqual(len(exc_info_at_empty), 4)
            for ei in exc_info_at_empty:
                self.assertEqual(ei, (None, None, None))
            self.assertEqual(sentinel_alive, [False, False, False, False])

            # 4. Terminal OOM at (1, 1, (1, 1)) re-raises OOM (guaranteed termination)
            term_states = []

            def _always_oom(z_d, ob, cur_batch, chunk_t, spatial_tile, spatial_overlap, *, first_frame_only=False):
                term_states.append((cur_batch, chunk_t, spatial_tile))
                raise RuntimeError("CUDA out of memory")

            with (
                mock.patch.object(model, "_execute_sol_plan", side_effect=_always_oom),
                mock.patch.object(hv, "_empty_device_cache"),
            ):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    model.decode(z_bt)
            self.assertEqual(term_states[-1], (1, 1, (1, 1)))

            # 5. Non-OOM exception must propagate immediately without calling _empty_device_cache
            non_oom_empty = []
            with (
                mock.patch.object(model, "_execute_sol_plan", side_effect=RuntimeError("boom")),
                mock.patch.object(hv, "_empty_device_cache", side_effect=lambda _d=None: non_oom_empty.append(1)),
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    model.decode(z_sm)
            self.assertEqual(non_oom_empty, [])

    def test_vram_budget_math_and_multistep_spatial_oom(self):
        """Live L40S fix #2 & A3: Non-None VRAM budget planners + multi-step spatial OOM halving + T=1 OOM."""
        _get_comfy_env()
        gib = 1024 ** 3

        # 1. plan_ffn_chunk_rows: None (caps at 8192) / abundant (512 MiB cap, 256-aligned) / medium / tight
        self.assertEqual(hv.plan_ffn_chunk_rows(None, 20000, 2048, 8192, torch.float16), 8192)
        self.assertEqual(hv.plan_ffn_chunk_rows(24 * gib, 8000, 2048, 8192, torch.float16), 8000)
        abundant_rows = hv.plan_ffn_chunk_rows(24 * gib, 20000, 2048, 8192, torch.float16)
        self.assertEqual(abundant_rows % 256, 0)
        self.assertGreater(abundant_rows, 8192)
        self.assertLess(abundant_rows, 20000)
        med_rows = hv.plan_ffn_chunk_rows(int(0.5 * gib), 20000, 2048, 8192, torch.float16)
        self.assertGreaterEqual(med_rows, hv._MIN_FFN_CHUNK_ROWS)
        self.assertLess(med_rows, abundant_rows)
        tight_rows = hv.plan_ffn_chunk_rows(128 * 1024 * 1024, 20000, 2048, 8192, torch.float16)
        self.assertEqual(tight_rows, hv._MIN_FFN_CHUNK_ROWS)

        # 2. plan_adaptive_temporal_chunk: None / abundant / medium (5-aligned) / tight (< 5)
        self.assertEqual(hv.plan_adaptive_temporal_chunk(None, None, 1, 30, 48, 80, 2048, 8192, torch.float16), 30)
        self.assertEqual(hv.plan_adaptive_temporal_chunk(48 * gib, 48 * gib, 1, 30, 48, 80, 2048, 8192, torch.float16), 30)
        med_t = hv.plan_adaptive_temporal_chunk(int(3.2 * gib), 8 * gib, 1, 30, 48, 80, 2048, 8192, torch.float16)
        self.assertGreaterEqual(med_t, 5)
        self.assertLess(med_t, 30)
        self.assertEqual(med_t % 5, 0)
        tight_t = hv.plan_adaptive_temporal_chunk(int(0.5 * gib), 4 * gib, 1, 30, 48, 80, 2048, 8192, torch.float16)
        self.assertGreaterEqual(tight_t, 1)
        self.assertLess(tight_t, 5)

        # 3. plan_adaptive_tile_batch: L2-friendly <= 8 cap when seq_len_tile >= 1000 vs > 8 on small tiles
        tb_large = hv.plan_adaptive_tile_batch(48 * gib, 48 * gib, 1, 1797, 2048, 8192, torch.float16)
        self.assertEqual(tb_large, 8)
        self.assertEqual(hv.plan_adaptive_tile_batch(None, None, 1, 1797, 2048, 8192, torch.float16), 8)
        tb_small = hv.plan_adaptive_tile_batch(48 * gib, 48 * gib, 1, 261, 2048, 8192, torch.float16)
        self.assertGreater(tb_small, 8)
        tb_tight = hv.plan_adaptive_tile_batch(int(1.2 * gib), 8 * gib, 1, 1797, 2048, 8192, torch.float16)
        self.assertGreaterEqual(tb_tight, 1)
        self.assertLess(tb_tight, 8)

        # 4. Multi-step lightweight spatial OOM halving on (H=5, W=3) + T==1 still-image OOM keeps T=5 intact!
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sol_spatial_oom.safetensors"
            _write_synthetic_h3_vae(p, arch="sol", num_layers=2, quant="dense", include_encoder=False)
            model, *_ = hv.load_h3_vae_model(p, device="cpu", dtype="fp32")

            # (a) T=2, H=5, W=3: transitions monotonically down spatial tiles to (1, 1) then re-raises
            z_5x3 = torch.zeros(1, 24, 2, 5, 3, dtype=torch.float32)
            spatial_trace = []

            def _trace_oom(z_d, ob, cur_batch, chunk_t, spatial_tile, spatial_overlap, *, first_frame_only=False):
                spatial_trace.append((cur_batch, chunk_t, spatial_tile, first_frame_only))
                raise RuntimeError("CUDA out of memory")

            with (
                mock.patch.object(model, "_execute_sol_plan", side_effect=_trace_oom),
                mock.patch.object(hv, "_empty_device_cache"),
            ):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    model.decode(z_5x3)
            self.assertEqual(
                spatial_trace,
                [
                    (1, 2, None, False),
                    (1, 1, None, False),
                    (1, 1, (3, 2), False),
                    (1, 1, (2, 2), False),
                    (1, 1, (1, 2), False),
                    (1, 1, (1, 1), False),
                ],
            )

            # (b) Still image B=2, T=1, H=3, W=2: keeps repeated chunk_t==5 intact, backs off batch -> spatial!
            z_still_b2 = torch.zeros(2, 24, 1, 3, 2, dtype=torch.float32)
            still_trace = []

            def _trace_still_oom(z_d, ob, cur_batch, chunk_t, spatial_tile, spatial_overlap, *, first_frame_only=False):
                still_trace.append((cur_batch, chunk_t, spatial_tile, first_frame_only))
                if spatial_tile != (1, 1):
                    raise RuntimeError("CUDA out of memory")
                return ob.fill_(0.25)

            with (
                mock.patch.object(model, "_execute_sol_plan", side_effect=_trace_still_oom),
                mock.patch.object(hv, "_empty_device_cache"),
            ):
                out_still = model.decode(z_still_b2)
            self.assertEqual(tuple(out_still.shape), (2, 3, 1, 48, 32))
            self.assertEqual(
                still_trace,
                [
                    (2, 5, None, True),
                    (1, 5, None, True),
                    (1, 5, (2, 1), True),
                    (1, 5, (1, 1), True),
                ],
            )


# -- U10: Standard 2D+T adaptive batch tile decode & OOM halving --------------

class Test36LBatch(unittest.TestCase):
    def test_2d_and_t_batch_parity_and_oom(self):
        """U10: Standard 2D+T cross-temporal-chunk batch parity vs batch=1 and OOM t_batch->tile_batch backoff."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vit3d_batch.safetensors"
            _write_synthetic_h3_vae(p, arch="vit3d", num_layers=2, quant="int8_convrot", include_encoder=False)
            model, *_ = hv.load_h3_vae_model(p, device="cpu", dtype="fp32")
            # Configure small tile_size so a 4x4 latent (64x64 px) produces a clean 2x2 spatial grid!
            model.tile_size = 48
            model.tile_overlap_min = 16

            z = torch.randn(1, 24, 12, 4, 4, generator=torch.Generator().manual_seed(33))

            # Reference: tile_batch=1, t_batch=1
            model._tile_batch_override = 1
            model._t_batch_override = 1
            out_b1 = model.decode(z)

            # Batched: tile_batch=8, t_batch=2 (batches across BOTH 2x2=4 2D tiles AND 2 temporal chunks = 8!)
            seen_batch_sizes = []
            orig_dp = model._decode_pixels

            def _spy_dp(zt):
                seen_batch_sizes.append(int(zt.shape[0]))
                return orig_dp(zt)

            model._tile_batch_override = 8
            model._t_batch_override = 2
            with mock.patch.object(model, "_decode_pixels", side_effect=_spy_dp):
                out_bt = model.decode(z)

            self.assertEqual(tuple(out_bt.shape), (1, 3, 39, 64, 64))
            self.assertIn(8, seen_batch_sizes, f"expected 2D+T batch == 8, got {seen_batch_sizes}")
            self.assertLess(float((out_bt - out_b1).abs().max().item()), 1e-5)

            # OOM on first two calls drops t_batch (8->4), then halves tile_batch (4->2), outside except!
            oom_exc_infos = []
            call_batches = []
            fail_budget = [2]

            def _oom_twice_dp(zt):
                call_batches.append(int(zt.shape[0]))
                if fail_budget[0] > 0:
                    fail_budget[0] -= 1
                    raise RuntimeError("CUDA out of memory")
                return orig_dp(zt)

            model._tile_batch_override = 8
            model._t_batch_override = 2
            with (
                mock.patch.object(model, "_decode_pixels", side_effect=_oom_twice_dp),
                mock.patch.object(hv, "_empty_device_cache", side_effect=lambda _d=None: oom_exc_infos.append(sys.exc_info())),
            ):
                out_rec = model.decode(z)

            self.assertEqual(len(oom_exc_infos), 2)
            self.assertEqual(oom_exc_infos, [(None, None, None), (None, None, None)])
            self.assertEqual(call_batches[:3], [8, 4, 2])
            self.assertLess(float((out_rec - out_b1).abs().max().item()), 1e-5)

            # Permanent OOM at t_batch=1, tile_batch=1 re-raises OOM cleanly
            model._tile_batch_override = 2
            model._t_batch_override = 1
            with (
                mock.patch.object(model, "_decode_pixels", side_effect=RuntimeError("CUDA out of memory")),
                mock.patch.object(hv, "_empty_device_cache"),
            ):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    model.decode(z)

            # L2-friendly multi-frame clip cap: seq_len_tile >= 1000 never exceeds tile_batch 8 even on 48 GiB
            model._tile_batch_override = None
            model._t_batch_override = None
            model._vram_override = (48 * 1024 ** 3, 48 * 1024 ** 3)
            model.tile_size = 256
            model.tile_overlap_min = 64
            cap_batches = []
            z_16x16 = torch.zeros(1, 24, 5, 16, 16, dtype=torch.float32)

            def _fake_dp_fast(zt, *, first_token_only=False):
                cap_batches.append(int(zt.shape[0]))
                t_out = 4 if first_token_only else int(zt.shape[2]) * 4
                return torch.zeros(
                    (int(zt.shape[0]), 3, t_out, int(zt.shape[3]) * 16, int(zt.shape[4]) * 16),
                    dtype=zt.dtype,
                )

            with mock.patch.object(model, "_decode_pixels", side_effect=_fake_dp_fast):
                clips = [z_16x16 for _ in range(12)]
                res = model._decode_tile_groups_with_backoff(clips, [0], [256], [0], [256])
            self.assertLessEqual(max(cap_batches), 8)
            self.assertEqual(len(res), 8)

            # When tile_batch_override > 8 and tiles_per_clip * cur_t_batch > 8 on seq_len_tile >= 1000, cur_t_batch <= 2
            model._tile_batch_override = 32
            model._t_batch_override = None
            cap_batches.clear()
            with mock.patch.object(model, "_decode_pixels", side_effect=_fake_dp_fast):
                res2 = model._decode_tile_groups_with_backoff(
                    [torch.zeros(1, 24, 5, 32, 32, dtype=torch.float32) for _ in range(6)],
                    [0, 256], [256, 256], [0, 256], [256, 256],
                )
            self.assertLessEqual(len(res2), 2)
            model._tile_batch_override = None
            model._vram_override = None


# -- U11: VAEDecodeTiled latent-cell units & overlap == 0 ---------------------

class TestVAEDecodeTiled(unittest.TestCase):
    def test_latent_units_zero_overlap_sol_and_36l(self):
        """U11: Real ComfyUI VAEDecodeTiled with overlap=0 & overlap=16 on both lightweight and standard video VAEs."""
        env = _get_comfy_env()
        nodes = env["nodes"]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_sol = td_p / "sol_tiled.safetensors"
            p_36l = td_p / "vit3d_tiled.safetensors"
            _write_synthetic_h3_vae(p_sol, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=False)
            _write_synthetic_h3_vae(p_36l, arch="vit3d", num_layers=2, quant="int8_convrot", include_encoder=False)

            z_vid = torch.randn(1, 24, 2, 4, 4, generator=torch.Generator().manual_seed(61))
            z_img = torch.randn(1, 24, 1, 4, 4, generator=torch.Generator().manual_seed(62))

            for tag, p in (("sol", p_sol), ("36l", p_36l)):
                vae = hv.load_h3_comfy_vae(p, device="cpu", dtype="fp32")
                fs = vae.first_stage_model
                self.assertTrue(getattr(fs, "comfy_has_chunked_io", False))
                for mname in ("decode_output_shape", "decode", "encode", "decode_tiled", "encode_tiled"):
                    self.assertTrue(callable(getattr(fs, mname, None)), f"{tag} missing {mname}")

                for ov in (0, 16):
                    with self.subTest(arch=tag, overlap=ov):
                        (out_v,) = nodes.VAEDecodeTiled().decode(
                            vae, {"samples": z_vid}, tile_size=32, overlap=ov, temporal_size=64, temporal_overlap=8
                        )
                        self.assertEqual(tuple(out_v.shape), (5, 64, 64, 3))
                        self.assertEqual(out_v.dtype, torch.float32)
                        self.assertEqual(out_v.device.type, "cpu")
                        self.assertTrue(bool(torch.isfinite(out_v).all()))
                        self.assertGreaterEqual(float(out_v.min().item()), 0.0)
                        self.assertLessEqual(float(out_v.max().item()), 1.0)

                        (out_i,) = nodes.VAEDecodeTiled().decode(
                            vae, {"samples": z_img}, tile_size=32, overlap=ov, temporal_size=64, temporal_overlap=8
                        )
                        self.assertEqual(tuple(out_i.shape), (1, 64, 64, 3))
                        self.assertTrue(bool(torch.isfinite(out_i).all()))
                        if ov == 0:
                            # Direct first_stage decode_tiled(overlap=0) must write every quadrant cleanly (no [:-0] hole).
                            raw_tiled = fs.decode_tiled(z_img, tile_x=2, tile_y=2, overlap=0)
                            q_tl = fs.decode(z_img[:, :, :, :2, :2])
                            q_tr = fs.decode(z_img[:, :, :, :2, 2:])
                            q_bl = fs.decode(z_img[:, :, :, 2:, :2])
                            q_br = fs.decode(z_img[:, :, :, 2:, 2:])
                            ref_cat = torch.cat(
                                [torch.cat([q_tl, q_tr], dim=-1), torch.cat([q_bl, q_br], dim=-1)],
                                dim=-2,
                            )
                            self.assertLess(float((raw_tiled - ref_cat).abs().max().item()), 1e-5)


# -- U12: ComfyUI end-to-end normalization contract ---------------------------

class TestNormalization(unittest.TestCase):
    def test_comfyui_end_to_end_norm(self):
        """U12: ComfyUI decode(z_norm) applies exact single latent denorm + single ImageNet denorm."""
        env = _get_comfy_env()
        nodes = env["nodes"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sol_norm.safetensors"
            _write_synthetic_h3_vae(p, arch="sol", num_layers=2, quant="dense", include_encoder=True)
            vae = hv.load_h3_comfy_vae(p, device="cpu", dtype="fp32")
            fs = vae.first_stage_model

            z_norm = torch.randn(1, 24, 1, 2, 2, generator=torch.Generator().manual_seed(71))
            z_denorm = z_norm * fs.latents_std.view(1, -1, 1, 1, 1) + fs.latents_mean.view(1, -1, 1, 1, 1)
            raw_ref = fs._decode_sol_raw_chunk(
                z_denorm.repeat(1, 1, fs.time_block, 1, 1), 0, first_frame_only=True
            )
            expected_01 = (raw_ref * fs.pixel_std + fs.pixel_mean).clamp(0.0, 1.0)
            expected_bhwc = expected_01.movedim(1, -1).reshape(-1, 32, 32, 3)

            # 1. Exact vae.decode(z_norm) math without post-sharpening matches manual single-denorm reference (<1e-6)
            got_raw_bhwc = vae.decode(z_norm).reshape(-1, 32, 32, 3)
            self.assertLess(float((got_raw_bhwc - expected_bhwc).abs().max().item()), 1e-6)

            # 2. Through real ComfyUI VAEDecode node (with transparent CAS active), matches exact CAS(expected_bhwc)
            (got_cas_bhwc,) = nodes.VAEDecode().decode(vae, {"samples": z_norm})
            expected_cas = cas_mod.apply_image_cas(expected_bhwc, strength=cas_mod.CAS_STRENGTH_DEFAULT)
            self.assertLess(float((got_cas_bhwc - expected_cas).abs().max().item()), 1e-6)

            # End-to-end VAEEncode -> VAEDecode smoke through real ComfyUI nodes
            img_in = torch.rand(1, 32, 32, 3, dtype=torch.float32)
            (encoded,) = nodes.VAEEncode().encode(vae, img_in)
            self.assertEqual(tuple(encoded["samples"].shape), (1, 24, 1, 2, 2))
            (decoded,) = nodes.VAEDecode().decode(vae, encoded)
            self.assertEqual(tuple(decoded.shape), (1, 32, 32, 3))


# -- U13: ComfyUI compliance, zero api_key/log_level, full comfy.sd.VAE attrs -

class TestComfyCompliance(unittest.TestCase):
    def test_node_registration_attributes_cas_and_hygiene(self):
        """U13: Node schema, zero api_key/log_level, comfy.sd.VAE contract, CAS trigger, zero banned terms."""
        env = _get_comfy_env()
        plugin = env["plugin"]
        csd = env["csd"]

        self.assertIn("QuantFuncH3VAE", plugin.NODE_CLASS_MAPPINGS)
        self.assertEqual(plugin.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncH3VAE"], "QuantFunc Fast VAE")
        cls = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3VAE"]
        self.assertFalse("QuantFuncH3VAE".endswith("Loader"))
        self.assertEqual(cls.RETURN_TYPES, ("VAE",))
        self.assertEqual(cls.RETURN_NAMES, ("VAE",))
        self.assertEqual(cls.CATEGORY, "model/loaders")
        it = cls.INPUT_TYPES()
        self.assertEqual(list(it.keys()), ["required", "optional"])
        self.assertEqual(list(it["required"].keys()), ["vae_name"])
        self.assertEqual(list(it["optional"].keys()), ["parallel_config"])
        self.assertEqual(it["optional"]["parallel_config"][0], "QF_PARALLEL_CONFIG")
        self.assertNotIn("hidden", it)
        all_keys = set(it.get("required", {})) | set(it.get("optional", {})) | set(it.get("hidden", {}))
        self.assertNotIn("api_key", all_keys)
        self.assertNotIn("log_level", all_keys)

        # User-visible text hygiene
        ui_texts = [cls.DESCRIPTION, *cls.OUTPUT_TOOLTIPS]
        for sec in ("required", "optional"):
            for _k, spec in it.get(sec, {}).items():
                if len(spec) > 1 and isinstance(spec[1], dict) and spec[1].get("tooltip"):
                    ui_texts.append(spec[1]["tooltip"])
        for text in ui_texts:
            self.assertEqual(bt.term_hits(text), [], text)
            self.assertEqual(bt.mode_id_hits(text), [], text)
            self.assertEqual(bt.desc_hits(text), [], text)

        # File-wide banned terms hygiene on module & this test file
        for p in (MODULE_PATH, Path(__file__).resolve()):
            txt = p.read_text(encoding="utf-8")
            self.assertEqual(bt.term_hits(txt) + bt.mode_id_hits(txt), [], f"banned term in {p.name}")

        # Full comfy.sd.VAE base attribute contract & CAS identification
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_sol = td_p / "sol_c.safetensors"
            p_36l = td_p / "vit3d_c.safetensors"
            _write_synthetic_h3_vae(p_sol, arch="sol", num_layers=2, quant="int8_convrot", include_encoder=False)
            _write_synthetic_h3_vae(p_36l, arch="vit3d", num_layers=2, quant="int8_convrot", include_encoder=False)

            for p in (p_sol, p_36l):
                vae = hv.load_h3_comfy_vae(p, device="cpu", dtype="fp32")
                self.assertIsInstance(vae, csd.VAE)
                self.assertTrue(cas_mod._is_minimax_h3_video_vae(vae))
                for attr in (
                    "first_stage_model", "crop_input", "not_video", "pad_channel_value",
                    "extra_1d_channel", "disable_offload", "format_encoded", "size",
                    "audio_sample_rate", "latent_channels", "latent_dim", "output_channels",
                    "handles_tiling", "working_dtypes", "process_input", "process_output",
                    "upscale_ratio", "upscale_index_formula", "downscale_ratio",
                    "downscale_index_formula", "memory_used_encode", "memory_used_decode",
                    "device", "vae_dtype", "output_device", "patcher",
                ):
                    self.assertTrue(hasattr(vae, attr), f"missing comfy.sd.VAE attr {attr}")
                self.assertEqual(vae.vae_output_dtype(), torch.float32)
                self.assertGreater(vae.model_size(), 0)
                # Upstream ComfyUI MiniMaxH3VideoVAE.decode_output_shape contract (noncausal + still_frame)
                fsm = vae.first_stage_model
                self.assertIs(fsm.noncausal, p is p_sol)
                self.assertIsNone(fsm.still_frame)
                self.assertEqual(tuple(fsm.decode_output_shape((1, 24, 1, 2, 2))), (1, 3, 1, 32, 32))
                self.assertEqual(tuple(fsm.decode_output_shape((1, 24, 5, 2, 2))), (1, 3, 17, 32, 32))


# -- Mutation arms M1-M3, M5-M7 -----------------------------------------------

class TestMutations(unittest.TestCase):
    def _assert_mutation_red(self, old, new, target_cls, target_method, expected_exc=(AssertionError,)):
        import importlib  # noqa: PLC0415

        candidates = list(LEGACY_TO_SUBMODULES.get("qf_h3_vae.py", ()))
        chosen_rel = None
        orig_src = ""
        for cand in candidates:
            p = PLUGIN_ROOT / cand
            if p.is_file():
                txt = p.read_text(encoding="utf-8")
                if old in txt:
                    chosen_rel = cand
                    orig_src = txt
                    break
        self.assertIsNotNone(chosen_rel, f"mutation anchor missing across {candidates}: {old!r}")
        mut_src = orig_src.replace(old, new, 1)
        self.assertNotEqual(mut_src, orig_src)
        dotted = ".".join(Path(chosen_rel).with_suffix("").parts)
        real_owner = importlib.import_module(dotted)
        _h3a = importlib.import_module("qf_internal.vae.h3_audio_vae")
        saved = dict(real_owner.__dict__)
        saved_comfy_cache = _h3a._COMFY_CLASSES_CACHE
        try:
            _h3a._COMFY_CLASSES_CACHE = None
            with mock.patch("atexit.register", lambda *_a, **_kw: None):
                exec(compile(mut_src, str(PLUGIN_ROOT / chosen_rel), "exec"), real_owner.__dict__)
            with self.assertRaises(expected_exc):
                target_cls(target_method).debug()
        finally:
            real_owner.__dict__.clear()
            real_owner.__dict__.update(saved)
            _h3a._COMFY_CLASSES_CACHE = saved_comfy_cache

    def test_m1_metadata_trap(self):
        """M1: Reading num_layers from metadata instead of actual tensor keys turns U01 RED."""
        self._assert_mutation_red(
            "    num_layers = len(block_indices)",
            '    num_layers = int(json.loads(metadata.get("minimax_h3_video_vae", "{}")).get("source_config", {}).get("vit_decoder_kwargs", {}).get("num_layers", len(block_indices)))',
            TestCheckpointDetect,
            "test_sol_metadata_trap",
            (AssertionError, ValueError),
        )

    def test_m2_sol_parity_and_global_rope(self):
        """M2: Breaking parity-1 shift or global identity RoPE turns U06 RED."""
        self._assert_mutation_red(
            "        st = time_shift if parity else 0",
            "        st = 0",
            TestSolMath,
            "test_window_geometry_and_periodic_rope",
        )
        self._assert_mutation_red(
            "        eye = torch.eye(2, device=dev, dtype=dtype).view(1, 1, 1, 2, 2).expand(",
            "        eye = (torch.eye(2, device=dev, dtype=dtype) * 0.5).view(1, 1, 1, 2, 2).expand(",
            TestSolMath,
            "test_window_geometry_and_periodic_rope",
        )

    def test_m3_frame_drop_and_zero_overlap(self):
        """M3: Breaking T=1 pt==3 frame drop or overlap==0 guard turns U07 / U11 RED."""
        self._assert_mutation_red(
            "                out_seg = out_seg[:, :, self.vae_ratio_t - 1 : self.vae_ratio_t, :, :]",
            "                out_seg = out_seg[:, :, 0:1, :, :]",
            TestDecodeForward,
            "test_frame_count_t1_and_nonfinite_reject",
        )
        self._assert_mutation_red(
            "            if j < nx - 1 and ov_right > 0:",
            "            if j < nx - 1:",
            TestVAEDecodeTiled,
            "test_latent_units_zero_overlap_sol_and_36l",
            (AssertionError, RuntimeError, ValueError),
        )
        # Breaking T==1 repeat(5) on lightweight or standard video VAE turns still-image repeat-5 parity RED
        self._assert_mutation_red(
            "        if is_still:\n            z_denorm = z_denorm.repeat(1, 1, self.time_block, 1, 1)",
            "        if is_still:\n            pass",
            TestDecodeForward,
            "test_still_image_t1_repeat5_parity_sol_and_36l",
        )
        self._assert_mutation_red(
            "                z_rep = z_denorm.repeat(1, 1, self.tokens_chunk_size, 1, 1)",
            "                z_rep = z_denorm",
            TestDecodeForward,
            "test_still_image_t1_repeat5_parity_sol_and_36l",
        )

    def test_m5_convrot_and_dtype_lock_mutations(self):
        """M5: Skipping ConvRot, dropping FP32 weight_scale lock, or passing out_dtype=None turns U04 RED."""
        self._assert_mutation_red(
            "    if convrot:\n        x_act = _h3a.rotate_activation(x_act, convrot_groupsize)",
            "    if False:\n        x_act = _h3a.rotate_activation(x_act, convrot_groupsize)",
            TestQuantOps,
            "test_int8_linear_dtype_lock_and_fallbacks",
        )
        self._assert_mutation_red(
            '            if self.weight_scale is not None:\n'
            '                self._buffers["weight_scale"] = _as_non_inference(\n'
            '                    self.weight_scale, device=target_device, dtype=torch.float32\n'
            '                )',
            '            if self.weight_scale is not None:\n'
            '                self._buffers["weight_scale"] = fn(self.weight_scale)',
            TestQuantOps,
            "test_int8_linear_dtype_lock_and_fallbacks",
        )
        self._assert_mutation_red(
            "            out_dtype=target_out_dtype,",
            "            out_dtype=None,",
            TestQuantOps,
            "test_int8_linear_dtype_lock_and_fallbacks",
            (AssertionError, TypeError),
        )

    def test_m6_oom_backoff_and_except_release(self):
        """M6: Non-monotonic temporal backoff or calling empty_cache inside except turns U09 RED."""
        self._assert_mutation_red(
            "    if cur > time_block:\n        aligned = ((cur // 2) // time_block) * time_block\n        return max(time_block, aligned)\n    return 1",
            "    return max(time_block, ((cur // 2) // time_block) * time_block)",
            TestOOMStateMachine,
            "test_sol_monotonic_backoff_and_except_release",
        )
        self._assert_mutation_red(
            "                oom_hit = True\n                oom_cls = type(exc)\n                oom_msg = str(exc)\n\n            # Exited except block: traceback frame references are now released before cleanup.\n            if oom_hit:\n                gc.collect()\n                _h3a._empty_device_cache(z_denorm.device)",
            "                gc.collect()\n                _h3a._empty_device_cache(z_denorm.device)\n                oom_hit = True\n                oom_cls = type(exc)\n                oom_msg = str(exc)\n\n            if oom_hit:",
            TestOOMStateMachine,
            "test_sol_monotonic_backoff_and_except_release",
        )

    def test_m7_comfy_compliance(self):
        """M7: Loader suffix triggers api_key hook; banned canary trips shipped_terms; unlisted const trips R1."""
        import qf_api_key  # noqa: PLC0415

        # 1. Renaming to *Loader triggers __init__.py's automatic api_key hook
        class _DummyVAELoader:
            FUNCTION = "load_vae"

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"vae_name": (["a.safetensors"],)}}

            def load_vae(self, vae_name):
                return (None,)

        mappings = {"QuantFuncH3VAELoader": _DummyVAELoader}
        for name, cls in mappings.items():
            if name.startswith("QuantFunc") and name.endswith("Loader"):
                qf_api_key.add_api_key_input(cls, "api_key")
        self.assertIn("api_key", _DummyVAELoader.INPUT_TYPES().get("hidden", {}))

        # 4. Official VAELoader-style UI schema contract: adding optional clutter or lowercase 'vae' turns U13 RED
        cls = _get_comfy_env()["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3VAE"]
        with mock.patch.object(
            cls,
            "INPUT_TYPES",
            classmethod(
                lambda c: {
                    "required": {"vae_name": (["a.safetensors"],)},
                    "optional": {"dtype": (["auto"], {"default": "auto"})},
                }
            ),
        ):
            with self.assertRaises(AssertionError):
                TestComfyCompliance("test_node_registration_attributes_cas_and_hygiene").debug()
        with mock.patch.object(cls, "RETURN_NAMES", ("vae",)):
            with self.assertRaises(AssertionError):
                TestComfyCompliance("test_node_registration_attributes_cas_and_hygiene").debug()

        # 2. Runtime hex-decoded banned canary (zero literal banned words in source) trips shipped_terms_test.scan
        canary_word = bytes.fromhex("726d736e6f726d").decode("ascii")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "qf_h3_vae.py"
            p.write_text(f"# probe {canary_word}\n", encoding="utf-8")
            _n, found = st_test.scan(td)
        self.assertTrue(found, "shipped_terms_test.scan failed to catch planted banned-term canary")

        # 3. Unlisted module-level numeric constant trips no_hardcoded_values_test R1
        mut_src = read_logical_source(PLUGIN_ROOT, "qf_h3_vae.py") + "\n_UNLISTED_MAGIC_SCALE = 16\n"
        tree = ast.parse(mut_src)
        unlisted = [
            n.targets[0].id
            for n in tree.body
            if isinstance(n, ast.Assign)
            and nhv_test._numeric(n.value)
            and ("qf_h3_vae.py", n.targets[0].id) not in nhv_test.ALLOWED
        ]
        self.assertIn("_UNLISTED_MAGIC_SCALE", unlisted)


def _write_structural_vit_ckpt(path, *, num_layers, dim, post_quant_conv_ndim=5, include_mask_token=False):
    """Build a minimal header-valid structural image VAE checkpoint (no metadata) for dim detection."""
    latent_ch = 24
    ffn_dim = 64
    pqc_shape = {
        5: (latent_ch, latent_ch, 1, 1, 1),
        4: (latent_ch, latent_ch, 1, 1),
        2: (latent_ch, latent_ch),
    }[post_quant_conv_ndim]
    tensors = {
        "post_quant_conv.weight": torch.zeros(pqc_shape, dtype=torch.bfloat16),
        "decoder.x_embedder.weight": torch.zeros((dim, latent_ch), dtype=torch.bfloat16),
        "decoder.norm_out.weight": torch.ones(dim, dtype=torch.bfloat16),
        "decoder.proj_out.weight": torch.zeros((768, dim), dtype=torch.bfloat16),
        "latents_mean": torch.zeros(latent_ch, dtype=torch.float32),
        "latents_std": torch.ones(latent_ch, dtype=torch.float32),
    }
    if include_mask_token:
        tensors["decoder.mask_token"] = torch.zeros((1, 1, dim), dtype=torch.bfloat16)
    for idx in range(num_layers):
        bp = f"decoder.transformer_blocks.{idx}."
        tensors[f"{bp}norm1.weight"] = torch.ones(dim, dtype=torch.bfloat16)
        tensors[f"{bp}norm2.weight"] = torch.ones(dim, dtype=torch.bfloat16)
        tensors[f"{bp}scale1"] = torch.ones(dim, dtype=torch.bfloat16)
        tensors[f"{bp}scale2"] = torch.ones(dim, dtype=torch.bfloat16)
        tensors[f"{bp}attn.to_qkv.weight"] = torch.zeros((3 * dim, dim), dtype=torch.bfloat16)
        tensors[f"{bp}attn.to_out.weight"] = torch.zeros((dim, dim), dtype=torch.bfloat16)
        tensors[f"{bp}ff.w1.weight"] = torch.zeros((2 * ffn_dim, dim), dtype=torch.bfloat16)
        tensors[f"{bp}ff.w2.weight"] = torch.zeros((dim, ffn_dim), dtype=torch.bfloat16)
    _save_safetensors(path, tensors, metadata=None)
    return path


class TestImageVAEVariants(unittest.TestCase):
    """U37: H3-Image (standard & extended image VAE) detection, math, and ComfyUI integration."""

    def test_detect_vit2d_ph3_vit_metadata_defaults_and_pqc_ranks(self):
        """U37a: image VAE arch detection, rank parity for 4D quant_conv, foreign-key & mismatch rejection."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. Structural dim=1024 metadata-free -> compact image arch (default rope_dim_ratio=0.5 -> rot_dim=32)
            p_vit2d_24 = _write_structural_vit_ckpt(
                td_p / "vit2d_24l.safetensors", num_layers=24, dim=1024, post_quant_conv_ndim=4, include_mask_token=True
            )
            s_vit2d_24 = hv.detect_h3_vae_checkpoint(p_vit2d_24)
            self.assertEqual(s_vit2d_24.arch, "vit2d")
            self.assertEqual(s_vit2d_24.vae_ratio_t, 1)
            self.assertEqual(s_vit2d_24.rope_dim_ratio, 0.5)
            self.assertEqual(round(s_vit2d_24.dim_head * s_vit2d_24.rope_dim_ratio), 32)
            self.assertEqual(round(s_vit2d_24.dim_head * s_vit2d_24.rope_dim_ratio) % 4, 0)

            # 2. Structural dim=2048 metadata-free, 5D post_quant_conv, no mask_token -> extended image arch (rope=0.75 -> rot_dim=48)
            p_ph3_36 = _write_structural_vit_ckpt(
                td_p / "ph3_36l.safetensors", num_layers=36, dim=2048, post_quant_conv_ndim=5, include_mask_token=False
            )
            s_ph3_36 = hv.detect_h3_vae_checkpoint(p_ph3_36)
            self.assertEqual(s_ph3_36.arch, "ph3_vit")
            self.assertEqual(s_ph3_36.vae_ratio_t, 1)
            self.assertEqual(s_ph3_36.rope_dim_ratio, 0.75)
            self.assertEqual(round(s_ph3_36.dim_head * s_ph3_36.rope_dim_ratio), 48)
            self.assertEqual(round(s_ph3_36.dim_head * s_ph3_36.rope_dim_ratio) % 6, 0)

            # 3. Compact image arch accepts 4D/5D/2D post_quant_conv + 6-level encoder defaulting time_down=(1,)*6
            for pqc_ndim in (4, 5, 2):
                p_var = td_p / f"vit2d_pqc_{pqc_ndim}d.safetensors"
                _write_synthetic_h3_vae(
                    p_var,
                    arch="vit2d",
                    vae_ratio_t=1,
                    num_layers=2,
                    post_quant_conv_ndim=pqc_ndim,
                    include_mask_token=True,
                    time_down_override=False,
                    rope_dim_ratio=False,
                )
                sp = hv.detect_h3_vae_checkpoint(p_var)
                self.assertEqual(sp.arch, "vit2d")
                self.assertEqual(sp.vae_ratio_t, 1)
                self.assertEqual(sp.rope_dim_ratio, 0.5)
                self.assertEqual(sp.encoder_config["time_down"], (1, 1, 1, 1, 1, 1))

            # 4. Positive 4D encoder.conv_in + 4D quant_conv rank parity on image variants
            for arch_name, pqc_n, mask_tok in (("vit2d", 4, True), ("ph3_vit", 5, False)):
                p_4d = td_p / f"{arch_name}_4d_enc.safetensors"
                _write_synthetic_h3_vae(
                    p_4d,
                    arch=arch_name,
                    vae_ratio_t=1,
                    num_layers=2,
                    post_quant_conv_ndim=pqc_n,
                    conv_in_ndim=4,
                    quant_conv_ndim=4,
                    include_mask_token=mask_tok,
                )
                sp_4d = hv.detect_h3_vae_checkpoint(p_4d)
                self.assertEqual(sp_4d.arch, arch_name)

            # 4a. Weight-inferred ch_mult + omitted time_down defaults to (1,)*6 + QuantFuncH3VAE node image header load
            p_inf = td_p / "vit2d_inferred_enc.safetensors"
            _write_synthetic_h3_vae(
                p_inf,
                arch="vit2d",
                vae_ratio_t=1,
                num_layers=2,
                post_quant_conv_ndim=4,
                include_mask_token=True,
                time_down_override=False,
                omit_source_ch_mult=True,
            )
            sp_inf = hv.detect_h3_vae_checkpoint(p_inf)
            self.assertEqual(sp_inf.encoder_config["ch_mult"], (1, 1, 1, 1, 1, 1))
            self.assertEqual(sp_inf.encoder_config["time_down"], (1, 1, 1, 1, 1, 1))

            env = _get_comfy_env()
            self.assertIn("QuantFuncH3VAE", env["plugin"].NODE_CLASS_MAPPINGS)
            fake_fp = mock.Mock(
                get_folder_paths=lambda _f: [str(td_p)],
                get_full_path=lambda _f, _n: str(p_inf),
            )
            with (
                mock.patch.object(hv, "_folder_paths", fake_fp),
                mock.patch("qf_internal.vae.nodes._folder_paths", fake_fp),
                mock.patch.object(env["mm"], "vae_device", return_value=torch.device("cpu")),
                mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}),
            ):
                (node_vae,) = hv.QuantFuncH3VAE().load_vae(
                    vae_name="vit2d_inferred_enc.safetensors", dtype="fp32"
                )
            self.assertTrue(node_vae.not_video)
            self.assertEqual(node_vae.first_stage_model.arch, "vit2d")

            # 5. Negative fail-closed contracts
            # 5a. 5D encoder.conv_in + 4D quant_conv mismatch
            p_5_4 = td_p / "mismatch_5_4.safetensors"
            _write_synthetic_h3_vae(
                p_5_4, arch="vit2d", vae_ratio_t=1, post_quant_conv_ndim=4, conv_in_ndim=5, quant_conv_ndim=4, include_mask_token=True
            )
            with self.assertRaisesRegex(ValueError, "quant_conv"):
                hv.detect_h3_vae_checkpoint(p_5_4)

            # 5b. 4D encoder.conv_in + 5D quant_conv mismatch
            p_4_5 = td_p / "mismatch_4_5.safetensors"
            _write_synthetic_h3_vae(
                p_4_5, arch="ph3_vit", vae_ratio_t=1, post_quant_conv_ndim=5, conv_in_ndim=4, quant_conv_ndim=5, include_mask_token=False
            )
            with self.assertRaisesRegex(ValueError, "quant_conv"):
                hv.detect_h3_vae_checkpoint(p_4_5)

            # 5c. Video VAE rejects 4D post_quant_conv / quant_conv / encoder.conv_in
            for kw in (
                {"post_quant_conv_ndim": 4},
                {"quant_conv_ndim": 4},
                {"conv_in_ndim": 4, "quant_conv_ndim": 4},
            ):
                for vid_arch in ("sol", "vit3d"):
                    p_vid = td_p / f"{vid_arch}_{'_'.join(kw)}.safetensors"
                    _write_synthetic_h3_vae(p_vid, arch=vid_arch, vae_ratio_t=4, **kw)
                    with self.assertRaises(ValueError):
                        hv.detect_h3_vae_checkpoint(p_vid)

            # 5d. Foreign models: decoder.up_blocks.*, bare up_blocks.*, bare down_blocks.*, Audio VAE, missing pqc, lightweight vae_ratio_t=1
            for fk in ("decoder.up_blocks.0.weight", "up_blocks.0.weight", "down_blocks.0.weight", "pre_block.attn.zero_k_bias"):
                p_fk = td_p / f"fk_{fk.replace('.', '_')}.safetensors"
                _write_synthetic_h3_vae(
                    p_fk,
                    arch="vit2d",
                    vae_ratio_t=1,
                    post_quant_conv_ndim=4,
                    include_mask_token=True,
                    extra_tensors={fk: torch.zeros((4, 4), dtype=torch.float32)},
                )
                with self.assertRaises(ValueError):
                    hv.detect_h3_vae_checkpoint(p_fk)

            # 5d-2. Unsupported image encoder.conv_in ranks (3D/6D), length mismatch, and bad space_down product
            for bad_rank in (3, 6):
                p_rk = td_p / f"bad_enc_rank_{bad_rank}d.safetensors"
                _write_synthetic_h3_vae(
                    p_rk, arch="vit2d", vae_ratio_t=1, post_quant_conv_ndim=4, include_mask_token=True, conv_in_ndim=bad_rank
                )
                with self.assertRaisesRegex(ValueError, "unsupported encoder.conv_in.weight rank"):
                    hv.detect_h3_vae_checkpoint(p_rk)

            p_len_mismatch = td_p / "bad_seq_len.safetensors"
            _write_synthetic_h3_vae(
                p_len_mismatch,
                arch="vit2d",
                vae_ratio_t=1,
                post_quant_conv_ndim=4,
                include_mask_token=True,
                space_down_override=[2, 2, 2],
            )
            with self.assertRaisesRegex(ValueError, "lengths must match"):
                hv.detect_h3_vae_checkpoint(p_len_mismatch)

            p_bad_sd = td_p / "bad_space_down.safetensors"
            _write_synthetic_h3_vae(
                p_bad_sd,
                arch="vit2d",
                vae_ratio_t=1,
                post_quant_conv_ndim=4,
                include_mask_token=True,
                space_down_override=[2, 2, 2, 1, 1, 1],
            )
            with self.assertRaisesRegex(ValueError, "space_down product"):
                hv.detect_h3_vae_checkpoint(p_bad_sd)

            p_no_pqc = td_p / "no_pqc.safetensors"
            _write_synthetic_h3_vae(
                p_no_pqc, arch="vit2d", vae_ratio_t=1, post_quant_conv_prefix=None, include_mask_token=True
            )
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(p_no_pqc)

            p_sol_img = td_p / "sol_img.safetensors"
            _write_synthetic_h3_vae(p_sol_img, arch="sol", vae_ratio_t=1)
            with self.assertRaisesRegex(ValueError, "vae_ratio_t"):
                hv.detect_h3_vae_checkpoint(p_sol_img)

            # 5e. Explicit mismatched time_down on image VAE fails closed
            p_bad_td = td_p / "bad_td.safetensors"
            _write_synthetic_h3_vae(
                p_bad_td,
                arch="vit2d",
                vae_ratio_t=1,
                post_quant_conv_ndim=4,
                include_mask_token=True,
                time_down_override=[1, 2, 2, 1, 1, 1],
            )
            with self.assertRaisesRegex(ValueError, "time_down"):
                hv.detect_h3_vae_checkpoint(p_bad_td)

            # 5f. Bad RoPE divisibility: compact image arch % 4 != 0, extended image arch % 6 != 0
            p_bad_rope_2d = td_p / "bad_rope_2d.safetensors"
            _write_synthetic_h3_vae(
                p_bad_rope_2d,
                arch="vit2d",
                vae_ratio_t=1,
                post_quant_conv_ndim=4,
                include_mask_token=True,
                dim_head=64,
                rope_dim_ratio=0.53125,  # rot_dim=34 (% 4 == 2)
            )
            with self.assertRaisesRegex(ValueError, "invalid rotary config"):
                hv.detect_h3_vae_checkpoint(p_bad_rope_2d)

            p_bad_rope_ph3 = td_p / "bad_rope_ph3.safetensors"
            _write_synthetic_h3_vae(
                p_bad_rope_ph3,
                arch="ph3_vit",
                vae_ratio_t=1,
                post_quant_conv_ndim=5,
                include_mask_token=False,
                dim_head=64,
                rope_dim_ratio=0.5,  # rot_dim=32 (% 6 == 2)
            )
            with self.assertRaisesRegex(ValueError, "invalid rotary config"):
                hv.detect_h3_vae_checkpoint(p_bad_rope_ph3)

    def test_image_output_shape_and_latent_validation(self):
        """U37b: _h3_decode_output_shape & _validate_h3_latent_z 4D/5D contracts and rejections."""
        self.assertEqual(
            hv._h3_decode_output_shape((2, 24, 3, 4), latent_channels=24, out_channels=3, time_block=1, vae_ratio_t=1, vae_ratio=16),
            (2, 3, 48, 64),
        )
        self.assertEqual(
            hv._h3_decode_output_shape((2, 24, 1, 3, 4), latent_channels=24, out_channels=3, time_block=1, vae_ratio_t=1, vae_ratio=16),
            (2, 3, 1, 48, 64),
        )
        for bad_shape in ((2, 24, 2, 3, 4), (2, 24, 0, 3, 4), (2, 24, 4), (1, 24, 1, 1, 3, 4), (0, 24, 3, 4), (1, 16, 3, 4)):
            with self.assertRaises(ValueError):
                hv._h3_decode_output_shape(
                    bad_shape, latent_channels=24, out_channels=3, time_block=1, vae_ratio_t=1, vae_ratio=16
                )
        with self.assertRaises(ValueError):
            hv._h3_decode_output_shape(
                (1, 24, 3, 4), latent_channels=24, out_channels=3, time_block=2, vae_ratio_t=4, vae_ratio=16
            )

        hv._validate_h3_latent_z(torch.zeros(1, 24, 2, 3), 24, vae_ratio_t=1)
        hv._validate_h3_latent_z(torch.zeros(1, 24, 1, 2, 3), 24, vae_ratio_t=1)
        for bad_z in (
            torch.zeros(1, 24, 2, 2, 3),
            torch.zeros(1, 24, 3),
            torch.zeros(1, 24, 1, 1, 2, 3),
            torch.zeros(1, 24, 0, 3),
            torch.zeros(1, 16, 2, 3),
            torch.tensor([[[[float("nan"), 0.0], [0.0, 0.0]]] * 24], dtype=torch.float32),
        ):
            with self.assertRaises(ValueError):
                hv._validate_h3_latent_z(bad_z, 24, vae_ratio_t=1)
        with self.assertRaises(ValueError):
            hv._validate_h3_latent_z(torch.zeros(1, 24, 2, 2), 24, vae_ratio_t=4)

    def test_vit2d_and_ph3_rope_and_proj_out_fp32_parity(self):
        """U37c: 2D RoPE math, extended image fixed c_t, proj_out FP32 lock under .half(), and metadata-less params."""
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_2d = td_p / "vit2d.safetensors"
            p_ph3 = td_p / "ph3_vit.safetensors"
            _, ref_2d = _write_synthetic_h3_vae(
                p_2d,
                arch="vit2d",
                vae_ratio_t=1,
                num_layers=2,
                post_quant_conv_ndim=4,
                include_mask_token=True,
                include_metadata=False,
                include_encoder=False,
            )
            _write_synthetic_h3_vae(
                p_ph3,
                arch="ph3_vit",
                vae_ratio_t=1,
                num_layers=2,
                post_quant_conv_ndim=5,
                include_mask_token=False,
                include_metadata=False,
                include_encoder=False,
            )
            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}):
                v_2d = hv.load_h3_comfy_vae(p_2d, device=torch.device("cpu"), dtype="bf16")
                v_ph3 = hv.load_h3_comfy_vae(p_ph3, device=torch.device("cpu"), dtype="fp32")

            self.assertTrue(v_2d.not_video)
            self.assertTrue(v_ph3.not_video)
            self.assertEqual(v_2d.temporal_compression_decode(), 1)
            self.assertEqual(v_ph3.temporal_compression_decode(), 1)

            m_2d = v_2d.first_stage_model
            m_ph3 = v_ph3.first_stage_model
            for m in (m_2d, m_ph3):
                self.assertEqual(m.token_drop, 0)
                self.assertEqual(m.clip_length, 1)
                self.assertEqual(m.time_block, 1)
                self.assertEqual(m.frame_pre_padding, 0)
                self.assertEqual(m.tokens_chunk_size, 1)
                self.assertEqual(m.decoder.proj_out.weight.dtype, torch.float32)

            # Verify analytic 2D RoPE math & suffix identity (before calling .half() on buffers)
            dec_2d = m_2d.decoder
            self.assertTrue(dec_2d.is_vit2d)
            self.assertEqual(dec_2d.rot_dim, 32)
            tbl_2d = dec_2d._build_rope(1, 2, 3, 5, torch.device("cpu"), torch.float32)
            self.assertEqual(tuple(tbl_2d.shape), (1, 11, 1, 16, 2, 2))
            # Suffix tokens (positions 6..10) have coord (0, 0) -> angles=0 -> cos=1, sin=0
            suf = tbl_2d[0, 6:, 0]
            eye2 = torch.eye(2).view(1, 1, 2, 2).expand_as(suf)
            torch.testing.assert_close(suf, eye2, atol=1e-6, rtol=1e-6)
            # Token (y=1, x=2) for h=2, w=3 -> cy = 2*(1.5/2)-1 = 0.5, cx = 2*(2.5/3)-1 = 2/3
            inv_2d = 1.0 / (dec_2d.rope_theta ** (torch.arange(8, dtype=torch.float32) / 8.0))
            tok_idx = 1 * 3 + 2
            ang_y = (2.0 * math.pi) * (2.0 * (1.5 / 2.0) - 1.0) * inv_2d
            ang_x = (2.0 * math.pi) * (2.0 * (2.5 / 3.0) - 1.0) * inv_2d
            expected_cos = torch.cat([torch.cos(ang_y), torch.cos(ang_x)])
            expected_sin = torch.cat([torch.sin(ang_y), torch.sin(ang_x)])
            torch.testing.assert_close(tbl_2d[0, tok_idx, 0, :, 0, 0], expected_cos, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(tbl_2d[0, tok_idx, 0, :, 1, 0], expected_sin, atol=1e-5, rtol=1e-5)

            # Verify extended image arch analytic fixed c_t = 2*(0.5/7)-1 in 3D RoPE
            dec_ph3 = m_ph3.decoder
            self.assertTrue(dec_ph3.is_ph3_vit)
            self.assertEqual(dec_ph3.rot_dim, 48)
            tbl_ph3 = dec_ph3._build_rope(1, 2, 2, 5, torch.device("cpu"), torch.float32)
            self.assertEqual(tuple(tbl_ph3.shape), (1, 9, 1, 24, 2, 2))
            inv_ph3 = 1.0 / (dec_ph3.rope_theta ** (torch.arange(8, dtype=torch.float32) / 8.0))
            c_t = 2.0 * (0.5 / 7.0) - 1.0
            expected_ct_cos = torch.cos((2.0 * math.pi) * c_t * inv_ph3)
            expected_ct_sin = torch.sin((2.0 * math.pi) * c_t * inv_ph3)
            torch.testing.assert_close(tbl_ph3[0, 0, 0, :8, 0, 0], expected_ct_cos, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(tbl_ph3[0, 0, 0, :8, 1, 0], expected_ct_sin, atol=1e-5, rtol=1e-5)

            # Calling .half() must keep proj_out locked in FP32 while moving other params
            m_2d.half()
            self.assertEqual(m_2d.decoder.proj_out.weight.dtype, torch.float32)
            self.assertEqual(m_2d.decoder.proj_out.bias.dtype, torch.float32)
            self.assertEqual(m_2d.post_quant_conv.weight.dtype, torch.float16)
            m_2d.to(torch.bfloat16)
            torch.testing.assert_close(
                m_2d.post_quant_conv.weight.float(), ref_2d["post_quant_conv.weight"], atol=1e-2, rtol=1e-2
            )

    def test_vit2d_ph3_decode_decode_tiled_encode_and_comfy_vaedecode(self):
        """U37d: 4D/5D lossless equivalence, no repeat-5 in still frame, ComfyUI VAEDecode/Tiled & encode."""
        env = _get_comfy_env()
        nodes = env["nodes"]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for arch_name, pqc_ndim, mask_tok, dt_name in (
                ("vit2d", 4, True, "fp32"),
                ("ph3_vit", 5, False, "bf16"),
            ):
                ckpt = td_p / f"{arch_name}_{dt_name}.safetensors"
                _write_synthetic_h3_vae(
                    ckpt,
                    arch=arch_name,
                    vae_ratio_t=1,
                    num_layers=2,
                    post_quant_conv_ndim=pqc_ndim,
                    include_mask_token=mask_tok,
                    include_encoder=True,
                )
                with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}):
                    vae = hv.load_h3_comfy_vae(ckpt, device=torch.device("cpu"), dtype=dt_name)
                fsm = vae.first_stage_model

                gen = torch.Generator().manual_seed(77)
                z_4d = torch.randn((1, 24, 3, 4), generator=gen, dtype=torch.float32) * 0.5
                z_5d = z_4d.unsqueeze(2)

                seen_t = []
                orig_tiled = fsm.tiled_decode

                def _spy_tiled(z_arg, **kwargs):
                    seen_t.append(int(z_arg.shape[2]))
                    return orig_tiled(z_arg, **kwargs)

                with mock.patch.object(fsm, "tiled_decode", side_effect=_spy_tiled):
                    out_4d = fsm.decode(z_4d)
                self.assertEqual(seen_t, [1], f"{arch_name} must pass T=1 without repeat-5 in _decode_still_frame")
                self.assertEqual(tuple(out_4d.shape), (1, 3, 48, 64))

                out_5d = fsm.decode(z_5d)
                self.assertEqual(tuple(out_5d.shape), (1, 3, 1, 48, 64))
                torch.testing.assert_close(out_4d, out_5d.squeeze(2), atol=0.0, rtol=0.0)

                tiled_4d = fsm.decode_tiled(z_4d, tile_x=2, tile_y=2, overlap=1)
                tiled_5d = fsm.decode_tiled(z_5d, tile_x=2, tile_y=2, overlap=1)
                self.assertEqual(tuple(tiled_4d.shape), (1, 3, 48, 64))
                torch.testing.assert_close(tiled_4d, tiled_5d.squeeze(2), atol=0.0, rtol=0.0)

                # Wrong buffer rank rejected fail-closed
                with self.assertRaises(ValueError):
                    fsm.decode(z_4d, output_buffer=torch.empty((1, 3, 1, 48, 64), dtype=torch.float32))

                # End-to-end ComfyUI VAEDecode / VAEDecodeTiled with both 4D and 5D latent dicts
                vaedec = nodes.VAEDecode()
                vaetiled = nodes.VAEDecodeTiled()
                for z_in in (z_4d, z_5d):
                    img_res = vaedec.decode(vae=vae, samples={"samples": z_in})[0]
                    self.assertEqual(tuple(img_res.shape), (1, 48, 64, 3))
                    self.assertTrue(bool(torch.isfinite(img_res).all()))
                    img_tiled = vaetiled.decode(vae=vae, samples={"samples": z_in}, tile_size=64, overlap=16)[0]
                    self.assertEqual(tuple(img_tiled.shape), (1, 48, 64, 3))
                    self.assertTrue(bool(torch.isfinite(img_tiled).all()))

                # End-to-end encode & encode_tiled on 4D [B, H, W, 3] image + reject T=2 encode
                pixels = torch.rand((1, 64, 64, 3), generator=gen, dtype=torch.float32)
                lat = vae.encode(pixels)
                lat_tiled = vae.encode_tiled(pixels, tile_x=32, tile_y=32, overlap=16)
                self.assertEqual(tuple(lat.shape), (1, 24, 1, 4, 4))
                self.assertEqual(tuple(lat_tiled.shape), (1, 24, 1, 4, 4))
                with self.assertRaisesRegex(ValueError, "T == 1"):
                    fsm.encode(torch.zeros((1, 3, 2, 32, 32), dtype=torch.float32))

            # Full 6-matrix (compact / extended image VAE) x (fp32 / fp16 / bf16) + 2D pqc + 4D encoder decode-only/encode fail-closed
            p_pqc2 = td_p / "vit2d_pqc2d.safetensors"
            _write_synthetic_h3_vae(
                p_pqc2, arch="vit2d", vae_ratio_t=1, num_layers=2, post_quant_conv_ndim=2, include_mask_token=True, include_encoder=False
            )
            with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}):
                m_pqc2, _, _, _ = hv.load_h3_vae_model(p_pqc2, device=torch.device("cpu"), dtype="fp32")
            out_pqc2 = m_pqc2.decode(torch.zeros((1, 24, 2, 2), dtype=torch.float32))
            self.assertEqual(tuple(out_pqc2.shape), (1, 3, 32, 32))

            p_enc4 = td_p / "vit2d_enc4d.safetensors"
            _write_synthetic_h3_vae(
                p_enc4,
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
                m_enc4, _, _, _ = hv.load_h3_vae_model(p_enc4, device=torch.device("cpu"), dtype="fp32")
            self.assertEqual(tuple(m_enc4.decode(torch.zeros((1, 24, 2, 2), dtype=torch.float32)).shape), (1, 3, 32, 32))
            with self.assertRaisesRegex(ValueError, "4D"):
                m_enc4.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))
            with self.assertRaisesRegex(ValueError, "4D"):
                m_enc4._encode_moments(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float32))

            for arch_name, pqc_ndim, mask_tok in (("vit2d", 4, True), ("ph3_vit", 5, False)):
                ckpt_m = td_p / f"matrix_{arch_name}.safetensors"
                _write_synthetic_h3_vae(
                    ckpt_m, arch=arch_name, vae_ratio_t=1, num_layers=2, post_quant_conv_ndim=pqc_ndim, include_mask_token=mask_tok, include_encoder=False
                )
                for dt_str, dev_arg, t_dt in (
                    ("fp32", torch.device("cpu"), torch.float32),
                    ("bf16", torch.device("cpu"), torch.bfloat16),
                    ("fp16", torch.device("cuda", 0), torch.float16),
                ):
                    with mock.patch.dict(os.environ, {"QF_VAE_BACKEND": "python"}):
                        m_mat, _, resolved_dt, _ = hv.load_h3_vae_model(ckpt_m, device=dev_arg, dtype=dt_str)
                    self.assertEqual(resolved_dt, t_dt)
                    self.assertEqual(m_mat.decoder.proj_out.weight.dtype, torch.float32)
                    out_mat = m_mat.decode(torch.zeros((1, 24, 2, 2), dtype=t_dt))
                    self.assertEqual(tuple(out_mat.shape), (1, 3, 32, 32))
                    self.assertTrue(bool(torch.isfinite(out_mat).all()))


class TestImageVAEMutations(unittest.TestCase):
    """M20: Whole-module source mutations killing every image VAE invariant."""

    _assert_mutation_red = TestMutations._assert_mutation_red

    def test_m20_conv3d_4d_unsqueeze_and_detect_rank_parity(self):
        """M20a/b: Removing 4D unsqueeze(2) or quant_conv rank-parity guard kills Image VAE tests."""
        self._assert_mutation_red(
            "        elif w.ndim == 4:\n            w = w.unsqueeze(2)",
            "        elif w.ndim == 99:\n            w = w.unsqueeze(2)",
            TestImageVAEVariants,
            "test_vit2d_and_ph3_rope_and_proj_out_fp32_parity",
            (AssertionError, RuntimeError, ValueError),
        )
        self._assert_mutation_red(
            "        elif conv_in_ndim == 5:\n"
            "            qc_shapes = (\n"
            "                (2 * latent_channels, 2 * latent_channels, 1, 1, 1),\n"
            "                (2 * latent_channels, 2 * latent_channels),\n"
            "            )\n"
            "        elif conv_in_ndim == 4:\n"
            "            qc_shapes = (\n"
            "                (2 * latent_channels, 2 * latent_channels, 1, 1),\n"
            "                (2 * latent_channels, 2 * latent_channels),\n"
            "            )",
            "        elif conv_in_ndim in (4, 5):\n"
            "            qc_shapes = (\n"
            "                (2 * latent_channels, 2 * latent_channels, 1, 1, 1),\n"
            "                (2 * latent_channels, 2 * latent_channels, 1, 1),\n"
            "                (2 * latent_channels, 2 * latent_channels),\n"
            "            )",
            TestImageVAEVariants,
            "test_detect_vit2d_ph3_vit_metadata_defaults_and_pqc_ranks",
        )

    def test_m20_still_frame_no_repeat_ph3_fixed_t_token_drop_and_proj_out_fp32(self):
        """M20c/d/e/f: Restoring repeat-5, changing extended c_t, token_drop=3, or dropping proj_out FP32 kills U37."""
        # 1. Restoring video repeat-5 still-frame path (disabling image early branch + repeat-5)
        self._assert_mutation_red(
            "            def _decode_still_frame(self, z_denorm, *, tile_y_px=None, tile_x_px=None, overlap_y_px=None, overlap_x_px=None):\n"
            "                if self.vae_ratio_t == 1:\n"
            "                    raw = self.tiled_decode(\n"
            "                        z_denorm,\n"
            "                        tile_y_px=tile_y_px,\n"
            "                        tile_x_px=tile_x_px,\n"
            "                        overlap_y_px=overlap_y_px,\n"
            "                        overlap_x_px=overlap_x_px,\n"
            "                        first_token_only=True,\n"
            "                    )\n"
            "                    return self._finalize_pixels(raw)\n"
            "                # Upstream ComfyUI repeats lone still latent T==1 to tokens_chunk_size (5),\n"
            "                # decodes the full 5-latent temporal block, and keeps the 1st valid frame (slice(3, 4)).\n"
            "                z_rep = z_denorm.repeat(1, 1, self.tokens_chunk_size, 1, 1)",
            "            def _decode_still_frame(self, z_denorm, *, tile_y_px=None, tile_x_px=None, overlap_y_px=None, overlap_x_px=None):\n"
            "                if False:\n"
            "                    raw = None\n"
            "                z_rep = z_denorm.repeat(1, 1, 5, 1, 1)",
            TestImageVAEVariants,
            "test_vit2d_ph3_decode_decode_tiled_encode_and_comfy_vaedecode",
            (AssertionError, RuntimeError, ValueError),
        )
        self._assert_mutation_red(
            "                if self.vae_ratio_t == 1:\n"
            "                    self.clip_length = 1\n"
            "                    self.token_drop = 0\n"
            "                    self.frame_pre_padding = 0\n"
            "                    self.tokens_chunk_size = 1",
            "                if self.vae_ratio_t == 1:\n"
            "                    self.clip_length = 1\n"
            "                    self.token_drop = 0\n"
            "                    self.frame_pre_padding = 0\n"
            "                    self.tokens_chunk_size = 5",
            TestImageVAEVariants,
            "test_vit2d_and_ph3_rope_and_proj_out_fp32_parity",
        )
        self._assert_mutation_red(
            "c_t = torch.full((t,), 2.0 * (0.5 / 7.0) - 1.0, dtype=torch.float32, device=device)",
            "c_t = torch.full((t,), -1.0, dtype=torch.float32, device=device)",
            TestImageVAEVariants,
            "test_vit2d_and_ph3_rope_and_proj_out_fp32_parity",
        )
        self._assert_mutation_red(
            "                if self.vae_ratio_t == 1:\n"
            "                    self.clip_length = 1\n"
            "                    self.token_drop = 0",
            "                if self.vae_ratio_t == 1:\n"
            "                    self.clip_length = 1\n"
            '                    self.token_drop = int(defaults["token_drop"])',
            TestImageVAEVariants,
            "test_vit2d_and_ph3_rope_and_proj_out_fp32_parity",
        )
        self._assert_mutation_red(
            "        proj_out_fp32 = _check_proj_out_fp16_safety(proj_w, proj_b, target_dtype) or (\n"
            '            spec.arch in ("vit2d", "ph3_vit")\n'
            "        )",
            "        proj_out_fp32 = _check_proj_out_fp16_safety(proj_w, proj_b, target_dtype)",
            TestImageVAEVariants,
            "test_vit2d_and_ph3_rope_and_proj_out_fp32_parity",
        )
        self._assert_mutation_red(
            "                            return out\n                return self.process_output(out)",
            "                            return out\n                self.process_output(out)\n                return out",
            TestH3VAEInferenceModeAndProcessOutput,
            "test_decode_rank_local_returns_process_output_result",
        )
        self._assert_mutation_red(
            "        if dev is not None:\n            with torch.inference_mode(False), torch.no_grad():",
            "        if dev is not None:\n            if True:",
            TestH3VAEInferenceModeAndProcessOutput,
            "test_ensure_h3_encoder_and_patcher_unload_inside_inference_mode",
        )
        self._assert_mutation_red(
            "                            with torch.inference_mode(False), torch.no_grad():\n"
            "                                _h3v._ensure_non_inference_module(fb)\n"
            "                                fb.to(offload_dev)",
            "                            if True:\n"
            "                                _h3v._ensure_non_inference_module(fb)\n"
            "                                fb.to(offload_dev)",
            TestH3VAEInferenceModeAndProcessOutput,
            "test_ensure_h3_encoder_and_patcher_unload_inside_inference_mode",
        )


class TestH3VAEInferenceModeAndProcessOutput(unittest.TestCase):
    def test_ensure_h3_encoder_and_patcher_unload_inside_inference_mode(self):
        """v0.0.22 hotfix: _ensure_h3_encoder & patcher unload inside torch.inference_mode keep non-inference params."""
        _get_comfy_env()
        enc = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1)).to(dtype=torch.float16)
        qc = torch.nn.Conv2d(4, 4, 1).to(dtype=torch.float16)
        for p in list(enc.parameters()) + list(qc.parameters()):
            p.requires_grad_(False)
        mod = torch.nn.Module()
        mod._encoder_lock = threading.Lock()
        mod.encoder = enc
        mod.quant_conv = qc
        mod._qf_patchers = []
        mod.has_encoder = True
        mod.compute_dtype = torch.float16
        mod.spec = types.SimpleNamespace(arch="video3d", has_encoder=True, encoder_is_2d=False)

        to_inf_states = []
        orig_enc_to = enc.to
        orig_qc_to = qc.to

        def _spy_enc_to(*a, **kw):
            to_inf_states.append(bool(torch.is_inference_mode_enabled()))
            return orig_enc_to(*a, **kw)

        def _spy_qc_to(*a, **kw):
            to_inf_states.append(bool(torch.is_inference_mode_enabled()))
            return orig_qc_to(*a, **kw)

        enc.to = _spy_enc_to
        qc.to = _spy_qc_to

        with (
            mock.patch.object(hv, "_require_5d_encoder_weights", return_value=None),
            torch.inference_mode(),
        ):
            # Force float16 -> float32 move on cpu to exercise .to() inside _ensure_h3_encoder
            hv._ensure_h3_encoder(mod, torch.device("cpu"))
        self.assertTrue(len(to_inf_states) >= 2 and all(s is False for s in to_inf_states))
        for p in list(enc.parameters()) + list(qc.parameters()):
            self.assertFalse(p.is_inference())
            self.assertFalse(p.requires_grad)

        # Native VAE patcher partially_unload & detach inside inference_mode disable inference_mode around fallback .to()
        import comfy.model_management as mm  # noqa: PLC0415
        import comfy.model_patcher as mp  # noqa: PLC0415

        _v36_cls, vae_cls = hv._get_comfy_vae_classes()

        class _DummyNativeVae(torch.nn.Module):
            _qf_is_native_vae = True
            vae_ratio = 8
            vae_ratio_t = 4
            latent_channels = 24
            out_channels = 3

            def __init__(self):
                super().__init__()
                self._qf = None
                self._qf_patchers = set()
                self._python_fallback = torch.nn.Conv2d(3, 4, 1)
                for p in self._python_fallback.parameters():
                    p.requires_grad_(False)
                self.model_loaded_weight_memory = 0

        dummy_m = _DummyNativeVae()
        fb_to_states = []
        orig_fb_to = dummy_m._python_fallback.to

        def _spy_fb_to(*a, **kw):
            fb_to_states.append(bool(torch.is_inference_mode_enabled()))
            return orig_fb_to("cpu")

        dummy_m._python_fallback.to = _spy_fb_to

        # Construct real _QuantFuncNativeVaePatcher via _QuantFuncH3ComfyVAE init path
        with mock.patch.object(mm, "archive_model_dtypes", lambda _m: None):
            vae_inst = vae_cls(dummy_m, device=torch.device("cpu"), vae_dtype=torch.float32)
        patcher = vae_inst.patcher
        # Exercise partially_unload & detach fallback offload branch inside torch.inference_mode()
        fake_offload = types.SimpleNamespace(type="cuda", index=0)
        patcher.offload_device = fake_offload
        with (
            mock.patch.object(mp.ModelPatcher, "partially_unload", lambda *_a, **_kw: 0),
            mock.patch.object(mp.ModelPatcher, "detach", lambda self_, **_kw: self_.model),
            torch.inference_mode(),
        ):
            patcher.partially_unload(fake_offload, memory_to_free=1 << 30)
            patcher.detach(unpatch_all=True)
        self.assertTrue(len(fb_to_states) >= 2 and all(s is False for s in fb_to_states))
        for p in dummy_m._python_fallback.parameters():
            self.assertFalse(p.is_inference())
            self.assertFalse(p.requires_grad)

    def test_decode_rank_local_returns_process_output_result(self):
        """v0.0.22 hotfix: decode_rank_local must return the transformed tensor from self.process_output(out)."""
        _get_comfy_env()
        _v36_cls, cls = hv._get_comfy_vae_classes()
        vae = object.__new__(cls)
        vae.latent_dim = 3
        vae.device = torch.device("cpu")
        vae.vae_dtype = torch.float32
        vae.output_device = torch.device("cpu")
        vae.throw_exception_if_invalid = lambda: None
        vae.vae_output_dtype = lambda: torch.float32
        vae.process_output = lambda t: t * 2.0 + 1.0
        vae.memory_used_decode = lambda *_a, **_kw: 0

        class _FakeNativeFsm:
            _qf_is_native_vae = True
            _backend_lock = threading.Lock()

            def _pin_device_id(self, pin):
                return int(pin)

            def _ensure_native_handle_or_fallback(self, _dev):
                return True

            def _reclaim_vram_for_op(self, *_a, **_kw):
                return None

            def decode(self, z_in, parallel_rank_pin=0):
                return torch.full((1, 3, 2, 4, 4), 0.25, dtype=torch.float32)

            def decode_bthwc(self, z_in, **_kw):
                return torch.full((1, 2, 4, 4, 3), 0.25, dtype=torch.float32)

        vae.first_stage_model = _FakeNativeFsm()
        out = vae.decode_rank_local(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32), parallel_rank_pin=0)
        self.assertEqual(tuple(out.shape), (1, 2, 4, 4, 3))
        # Expected value is 0.25 * 2.0 + 1.0 = 1.5 (if process_output return value were discarded, would be 0.25!)
        self.assertLess(float((out - 1.5).abs().max().item()), 1e-6)


class TestFp8H3VaeDetectionAndParity(unittest.TestCase):
    """T24 & T25: 8-bit FP8 (F8_E4M3) 1:1 detection parity, fail-closed checks, copy hygiene, and O1-M1 mutation."""

    @staticmethod
    def _build_raw_st(path, raw_entries, metadata=None):
        """Write raw safetensors with explicit dtype strings (supports F8_E4M3/F8_E5M2/F64/F32/F16/BF16/I8/U8)."""
        header = {}
        if metadata is not None:
            header["__metadata__"] = dict(metadata)
        blob = bytearray()
        for key, (dt, shape, payload) in raw_entries.items():
            lo = len(blob)
            blob.extend(payload)
            header[key] = {"dtype": dt, "shape": list(shape), "data_offsets": [lo, len(blob)]}
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            fh.write(blob)
        return path

    @staticmethod
    def _base_fp8_entries(
        *,
        arch="sol",
        dim=64,
        ffn_dim=64,
        w_dtype="F8_E4M3",
        scale_suffix=".weight_scale",
        scale_dtype="F32",
        scale_shape=None,
        scale_val=1.0,
        add_input_scale=False,
        comfy_quant_obj=None,
        mixed_layer_mode=None,
    ):
        dec_prefix = "decoder."
        block_prefix = "decoder.blocks." if arch == "sol" else "decoder.transformer_blocks."
        latent_ch = 24
        out_proj_dim = 3 * 4 * 16 * 16

        def _f32(shape, val=0.05):
            t = torch.full(shape, float(val), dtype=torch.float32)
            return ("F32", list(shape), bytes(t.numpy().tobytes()))

        def _scale_bytes(dt, shape, val):
            n = 1
            for d in shape:
                n *= d
            if dt == "F32":
                t = torch.full((n,), float(val), dtype=torch.float32)
                return bytes(t.numpy().tobytes())
            if dt == "F16":
                t = torch.full((n,), float(val), dtype=torch.float16)
                return bytes(t.numpy().tobytes())
            if dt == "BF16":
                t = torch.full((n,), float(val), dtype=torch.bfloat16).view(torch.uint16)
                return bytes(t.numpy().tobytes())
            if dt == "F64":
                t = torch.full((n,), float(val), dtype=torch.float64)
                return bytes(t.numpy().tobytes())
            raise ValueError(dt)

        entries = {
            f"{dec_prefix}x_embedder.weight": _f32((dim, latent_ch)),
            f"{dec_prefix}norm_out.weight": _f32((dim,), 1.0),
            f"{dec_prefix}proj_out.weight": _f32((out_proj_dim, dim)),
            "latents_mean": _f32((latent_ch,), 0.0),
            "latents_std": _f32((latent_ch,), 1.0),
        }
        if arch != "sol":
            entries[f"{dec_prefix}post_quant_conv.weight"] = _f32((latent_ch, latent_ch, 1, 1, 1))
        bp = f"{block_prefix}0."
        for vn in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            entries[bp + vn] = _f32((dim,), 1.0)
        for proj_rel, exp_out, exp_in in (
            ("attn.to_qkv", 3 * dim, dim),
            ("attn.to_out", dim, dim),
            ("ff.w1", 2 * ffn_dim, dim),
            ("ff.w2", dim, ffn_dim),
        ):
            base = bp + proj_rel
            if mixed_layer_mode == "i8" and proj_rel == "attn.to_out":
                entries[f"{base}.weight"] = ("I8", [exp_out, exp_in], b"\x01" * (exp_out * exp_in))
                entries[f"{base}.weight_scale"] = ("F32", [exp_out], _scale_bytes("F32", (exp_out,), 1.0))
                continue
            if mixed_layer_mode == "4bit" and proj_rel == "attn.to_out":
                entries[f"{base}.qw_i4_packed"] = ("U8", [exp_out, exp_in // 2], b"\x11" * (exp_out * (exp_in // 2)))
                entries[f"{base}.weight_scale"] = ("F32", [exp_out], _scale_bytes("F32", (exp_out,), 1.0))
                continue
            entries[f"{base}.weight"] = (w_dtype, [exp_out, exp_in], b"\x38" * (exp_out * exp_in))
            if scale_suffix is not None:
                if callable(scale_shape):
                    sh = scale_shape(exp_out, exp_in)
                elif scale_shape is not None:
                    sh = scale_shape
                else:
                    sh = (exp_out, 1)
                entries[f"{base}{scale_suffix}"] = (scale_dtype, list(sh), _scale_bytes(scale_dtype, sh, scale_val))
            if add_input_scale:
                # Deliberately invalid F64 .input_scale MUST NOT be probed as a weight scale!
                entries[f"{base}.input_scale"] = ("F64", [1], _scale_bytes("F64", (1,), -5.0))
            if comfy_quant_obj is not None:
                raw_cq = json.dumps(comfy_quant_obj).encode("utf-8")
                entries[f"{base}.comfy_quant"] = ("U8", [len(raw_cq)], raw_cq)
        return entries

    def test_fp8_h3_vae_detection_and_fail_closed(self):
        """T24: lightweight/standard FP8 detection (6 suffixes + .weight.<suf>, 5 shapes, global quant_config, mixed)."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) Bare lightweight and standard F8_E4M3 with .input_scale ignored
            for arch in ("sol", "vit3d"):
                p_bare = self._build_raw_st(
                    td_p / f"bare_{arch}.safetensors",
                    self._base_fp8_entries(arch=arch, scale_suffix=None, add_input_scale=True),
                )
                spec = hv.detect_h3_vae_checkpoint(p_bare, validate_scales=True)
                self.assertEqual(spec.arch, arch)
                self.assertEqual(spec.quant, "fp8")
                self.assertTrue(spec.is_fp8)
                self.assertFalse(spec.is_4bit)
                self.assertFalse(spec.is_sealed)
                self.assertTrue(spec.requires_native)

            # 2) All 12 literal FP8 scale suffixes (6 base + 6 .weight.<suf>) across F16/BF16/F32
            # Hardcoded literals (NEVER read production hv._H3_FP8_SCALE_SUFFIXES) so typos/drops kill test.
            all_sufs = (
                ".weight_scale",
                ".scale_weight",
                ".weight_scales",
                ".scales",
                ".weight_scale_inv",
                ".scale_inv",
                ".weight.weight_scale",
                ".weight.scale_weight",
                ".weight.weight_scales",
                ".weight.scales",
                ".weight.weight_scale_inv",
                ".weight.scale_inv",
            )
            for idx, suf in enumerate(all_sufs):
                dt = ("F16", "BF16", "F32")[idx % 3]
                p_s = self._build_raw_st(
                    td_p / f"suf_{idx}.safetensors",
                    self._base_fp8_entries(scale_suffix=suf, scale_dtype=dt),
                )
                spec = hv.detect_h3_vae_checkpoint(p_s, validate_scales=True)
                self.assertTrue(spec.is_fp8)
                self.assertTrue(spec.requires_native)

            # 3) All 5 implicit shapes: Scalar, PerRow, PerCol, PerKGroup, Block2D + explicit per-layer weight_block_size
            for idx, (sh_fn, cq_obj) in enumerate((
                (lambda n, k: (), None),
                (lambda n, k: (1,), None),
                (lambda n, k: (n,), None),
                (lambda n, k: (n, 1), None),
                (lambda n, k: (1, k), None),
                (lambda n, k: (n, 2), None),
                (lambda n, k: (2, 2), None),
                (lambda n, k: ((n + 31) // 32, (k + 31) // 32), {"format": "float8_e4m3fn_blockwise", "weight_block_size": [32, 32]}),
            )):
                p_sh = self._build_raw_st(
                    td_p / f"shape_{idx}.safetensors",
                    self._base_fp8_entries(scale_shape=sh_fn, comfy_quant_obj=cq_obj),
                )
                spec = hv.detect_h3_vae_checkpoint(p_sh, validate_scales=True)
                self.assertTrue(spec.is_fp8)

            # 4) File-level __metadata__["quantization_config"] weight_block_size (incl. non-divisible ceiling block)
            #    AND global weight_block_size override priority over per-layer group_size (1:1 with engine loader)
            p_global = self._build_raw_st(
                td_p / "global_qc.safetensors",
                self._base_fp8_entries(scale_shape=lambda n, k: ((n + 47) // 48, (k + 47) // 48)),
                metadata={"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [48, 48]})},
            )
            spec_g = hv.detect_h3_vae_checkpoint(p_global, validate_scales=True)
            self.assertTrue(spec_g.is_fp8)

            p_global_overrides_gs = self._build_raw_st(
                td_p / "global_overrides_gs.safetensors",
                self._base_fp8_entries(
                    scale_shape=lambda n, k: ((n + 47) // 48, (k + 47) // 48),
                    comfy_quant_obj={"format": "float8_e4m3fn", "group_size": 16},
                ),
                metadata={"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [48, 48]})},
            )
            self.assertTrue(hv.detect_h3_vae_checkpoint(p_global_overrides_gs, validate_scales=True).is_fp8)
            p_global_overrides_gs_bad = self._build_raw_st(
                td_p / "global_overrides_gs_bad.safetensors",
                self._base_fp8_entries(
                    scale_shape=lambda n, k: (n, k // 16),
                    comfy_quant_obj={"format": "float8_e4m3fn", "group_size": 16},
                ),
                metadata={"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [48, 48]})},
            )
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(p_global_overrides_gs_bad, validate_scales=True)

            # 5) _quantization_metadata v2 FP8 descriptor
            p_v2 = self._build_raw_st(
                td_p / "v2_fp8.safetensors",
                self._base_fp8_entries(scale_shape=lambda n, k: (n, 1)),
                metadata={
                    "_quantization_metadata": json.dumps({
                        "layers": {"decoder.blocks.0.attn.to_qkv": {"format": "float8_e4m3fn_scaled"}}
                    })
                },
            )
            self.assertTrue(hv.detect_h3_vae_checkpoint(p_v2, validate_scales=True).is_fp8)

            # 6) Mixed I8+F8_E4M3 and 4bit+F8_E4M3 still require native
            p_mix_i8 = self._build_raw_st(
                td_p / "mix_i8.safetensors",
                self._base_fp8_entries(mixed_layer_mode="i8"),
            )
            spec_mi8 = hv.detect_h3_vae_checkpoint(p_mix_i8, validate_scales=True)
            self.assertTrue(spec_mi8.is_fp8 and spec_mi8.requires_native)
            self.assertEqual(spec_mi8.quant, "int8_tensorwise")

            p_mix_4b = self._build_raw_st(
                td_p / "mix_4b.safetensors",
                self._base_fp8_entries(mixed_layer_mode="4bit"),
            )
            spec_m4b = hv.detect_h3_vae_checkpoint(p_mix_4b, validate_scales=True)
            self.assertTrue(spec_m4b.is_fp8 and spec_m4b.is_4bit and spec_m4b.requires_native)
            self.assertEqual(spec_m4b.quant, "quantfunc_4bit")

            # 7) Fail-closed negatives: dtype, scale value/shape, metadata bidirectional mismatch,
            #    bool/OOB group_size & weight_block_size, NUL byte, missing scale with block/group size, JSON depth > 16
            fmt_4b = bytes.fromhex("773461345f6e766670345f68323536").decode("ascii")
            packed_4b_with_fp8_meta = self._base_fp8_entries(mixed_layer_mode="4bit")
            raw_fp8_cq = json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")
            packed_4b_with_fp8_meta["decoder.blocks.0.attn.to_out.comfy_quant"] = ("U8", [len(raw_fp8_cq)], raw_fp8_cq)

            deep_obj = {"leaf": 1}
            for _ in range(18):
                deep_obj = {"n": deep_obj}
            deep_cq_entries = self._base_fp8_entries()
            raw_deep_cq = json.dumps({"format": "float8_e4m3fn", "extra": deep_obj}).encode("utf-8")
            deep_cq_entries["decoder.blocks.0.attn.to_qkv.comfy_quant"] = ("U8", [len(raw_deep_cq)], raw_deep_cq)

            neg_cases = [
                ("e5m2", self._base_fp8_entries(w_dtype="F8_E5M2"), None),
                ("f64_scale", self._base_fp8_entries(scale_dtype="F64"), None),
                ("nan_scale", self._base_fp8_entries(scale_val=float("nan")), None),
                ("inf_scale", self._base_fp8_entries(scale_val=float("inf")), None),
                ("zero_scale", self._base_fp8_entries(scale_val=0.0), None),
                ("neg_scale", self._base_fp8_entries(scale_val=-1.0), None),
                ("rank3_scale", self._base_fp8_entries(scale_shape=lambda n, k: (1, n, 1)), None),
                ("nondiv_block2d", self._base_fp8_entries(scale_shape=lambda n, k: (3, 3)), None),
                ("qc_bool", self._base_fp8_entries(), {"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [True, 32]})}),
                ("qc_zero", self._base_fp8_entries(), {"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [0, 32]})}),
                ("qc_neg", self._base_fp8_entries(), {"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [-1, 32]})}),
                ("qc_oob_hi", self._base_fp8_entries(), {"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [4097, 32]})}),
                ("qc_len1", self._base_fp8_entries(), {"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [32]})}),
                ("qc_nul", self._base_fp8_entries(), {"quantization_config": '{"quant_method":"fp8"\x00}'}),
                ("qc_depth", self._base_fp8_entries(), {"quantization_config": json.dumps({"quant_method": "fp8", "extra": deep_obj})}),
                ("v2_depth", self._base_fp8_entries(), {"_quantization_metadata": json.dumps({"layers": {}, "extra": deep_obj})}),
                ("cq_depth", deep_cq_entries, None),
                ("gs_bool", self._base_fp8_entries(comfy_quant_obj={"format": "float8_e4m3fn", "group_size": True}), None),
                ("gs_oob", self._base_fp8_entries(comfy_quant_obj={"format": "float8_e4m3fn", "group_size": 4097}), None),
                ("global_wbs_no_scale", self._base_fp8_entries(scale_suffix=None), {"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [48, 48]})}),
                ("layer_wbs_no_scale", self._base_fp8_entries(scale_suffix=None, comfy_quant_obj={"format": "float8_e4m3fn_blockwise", "weight_block_size": [32, 32]}), None),
                ("layer_gs_no_scale", self._base_fp8_entries(scale_suffix=None, comfy_quant_obj={"format": "float8_e4m3fn", "group_size": 32}), None),
                ("fp8_convrot", self._base_fp8_entries(comfy_quant_obj={"format": "float8_e4m3fn", "convrot": True}), None),
                ("fp8_with_i8_meta", self._base_fp8_entries(comfy_quant_obj={"format": "int8_tensorwise"}), None),
                ("fp8_with_4bit_meta", self._base_fp8_entries(comfy_quant_obj={"format": fmt_4b, "convrot": False}), None),
                ("packed_4bit_with_fp8_meta", packed_4b_with_fp8_meta, None),
                ("i8_with_fp8_meta", self._base_fp8_entries(w_dtype="I8", comfy_quant_obj={"format": "float8_e4m3fn"}), None),
                ("dense_with_fp8_meta", self._base_fp8_entries(w_dtype="F16", comfy_quant_obj={"format": "float8_e4m3fn"}), None),
            ]
            for label, entries_bad, meta_bad in neg_cases:
                p_bad = self._build_raw_st(td_p / f"bad_{label}.safetensors", entries_bad, metadata=meta_bad)
                with self.assertRaises(ValueError, msg=f"expected ValueError for {label}"):
                    hv.detect_h3_vae_checkpoint(p_bad, validate_scales=True)

            # 7b) Pre-encode oversize guard on _parse_global_fp8_quant_config (O(1) reject before UTF-8 allocation)
            class _NoEncodeStr(str):
                def encode(self, *args, **kwargs):
                    raise AssertionError("oversize quantization_config must be rejected before .encode()")

            big_qc = _NoEncodeStr("a" * (hv._MAX_QUANT_CONFIG_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "exceeds"):
                hv._parse_global_fp8_quant_config({"quantization_config": big_qc})

            # 7c) Overlapping data_offsets rejected in _parse_safetensors_header_from_fh; adjacent accepted
            for label, hdr_dict, payload_len, expect_ok in (
                (
                    "dup_overlap",
                    {
                        "a.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                        "b.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    },
                    8,
                    False,
                ),
                (
                    "partial_overlap",
                    {
                        "a.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                        "b.weight": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
                    },
                    12,
                    False,
                ),
                (
                    "adjacent_ok",
                    {
                        "a.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                        "b.weight": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
                    },
                    16,
                    True,
                ),
            ):
                p_ov = td_p / f"offsets_{label}.safetensors"
                hb = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
                p_ov.write_bytes(struct.pack("<Q", len(hb)) + hb + (b"\x00" * payload_len))
                if expect_ok:
                    ts, _md, _ds, _fs = hv.read_safetensors_header(p_ov)
                    self.assertEqual(set(ts.keys()), {"a.weight", "b.weight"})
                else:
                    with self.assertRaisesRegex(ValueError, "overlapping data_offsets", msg=label):
                        hv.read_safetensors_header(p_ov)

            # 8) Python/CPU/fp32/sdpa fail-closed on FP8 checkpoint AND runtime encode fallback refusal paths
            p_fp8 = self._build_raw_st(td_p / "fp8_gate.safetensors", self._base_fp8_entries())
            for kw in (
                {"device": "cpu", "dtype": "fp32", "backend": "python"},
                {"device": "cpu", "dtype": "fp32", "backend": "auto"},
                {"device": "cuda:0", "dtype": "fp32", "backend": "native"},
                {"device": "cuda:0", "dtype": "fp16", "attention_mode": "sdpa", "backend": "native"},
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    hv.load_h3_vae_model(p_fp8, **kw)
                low = str(ctx.exception).lower()
                self.assertNotIn("4-bit/sealed", low)
                self.assertNotIn("4-bit and sealed", low)
                self.assertNotIn("sealed or 4-bit", low)

            # Runtime encode fallback refusal paths on native-only (FP8) _QuantFuncNativeVaeModel
            enc_model = hv._QuantFuncNativeVaeModel.__new__(hv._QuantFuncNativeVaeModel)
            torch.nn.Module.__init__(enc_model)
            enc_model.spec = hv.detect_h3_vae_checkpoint(p_fp8, validate_scales=True)
            enc_model.has_encoder = True
            enc_model._require_native = True
            enc_model._qf_is_native_vae = True
            enc_model.vae_ratio = 16
            enc_model.vae_ratio_t = 4
            enc_model._qf = types.SimpleNamespace(lib=types.SimpleNamespace(), has_encoder=lambda: False)
            enc_model._resolve_encode_target = lambda x, device=None: (torch.device("cuda", 0), torch.float16)
            enc_model._reclaim_vram_for_op = lambda *a, **k: None
            x_pix = torch.zeros((1, 3, 5, 16, 16), dtype=torch.float32)

            def _assert_clean_rt_err(fn, label):
                with self.assertRaises(RuntimeError, msg=label) as ectx:
                    fn()
                low_e = str(ectx.exception).lower()
                self.assertNotIn("4-bit/sealed", low_e, label)
                self.assertNotIn("4-bit and sealed", low_e, label)
                self.assertNotIn("sealed or 4-bit", low_e, label)

            _assert_clean_rt_err(lambda: enc_model._ensure_encoder(), "ensure_encoder")
            with mock.patch.object(hv, "_require_5d_encoder_weights", return_value=None):
                _assert_clean_rt_err(lambda: enc_model._try_native_encode(x_pix, device="cpu"), "encode_cpu")
                enc_model._qf = None
                _assert_clean_rt_err(lambda: enc_model._try_native_encode(x_pix), "encode_no_handle")
                enc_model._qf = types.SimpleNamespace(lib=types.SimpleNamespace(), has_encoder=lambda: False)
                with mock.patch.object(hv.qfe, "has_native_vae_encode_api", return_value=False):
                    _assert_clean_rt_err(lambda: enc_model._try_native_encode(x_pix), "encode_no_capi")
                with mock.patch.object(hv.qfe, "has_native_vae_encode_api", return_value=True):
                    enc_model._ensure_native_handle_or_fallback = lambda _d: False
                    _assert_clean_rt_err(lambda: enc_model._try_native_encode(x_pix), "encode_init_fail")
                    enc_model._ensure_native_handle_or_fallback = lambda _d: True
                    _assert_clean_rt_err(lambda: enc_model._try_native_encode(x_pix), "encode_handle_no_enc")
                    enc_model._qf = types.SimpleNamespace(lib=types.SimpleNamespace(), has_encoder=lambda: True)
                    enc_model._encode_native = lambda *a, **k: (_ for _ in ()).throw(
                        hv.qfe.QFVaeUnsupportedError("fp8 encode unsupported")
                    )
                    _assert_clean_rt_err(lambda: enc_model._try_native_encode(x_pix), "encode_unsupported")

            src_h3 = read_logical_source(PLUGIN_ROOT, "qf_h3_vae.py")
            self.assertNotIn("4-bit/sealed", src_h3)
            self.assertNotIn("4-bit and sealed", src_h3)
            self.assertNotIn("sealed or 4-bit", src_h3)

            # Verify FP8 does NOT trigger commercial auth injection in _try_load_native_vae_model
            qfe_mod = hv.qfe
            spec_fp8 = hv.detect_h3_vae_checkpoint(p_fp8, validate_scales=True)
            auth_reads = [0]
            fake_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.28")
            with (
                mock.patch.object(qfe_mod, "has_ready_so", return_value=True),
                mock.patch.object(qfe_mod, "load_lib", return_value=fake_lib),
                mock.patch.object(qfe_mod, "has_native_vae_api", return_value=True),
                mock.patch.object(qfe_mod, "is_real_or_versioned_engine_lib", return_value=False),
                mock.patch.object(qfe_mod, "_read_auth_config_defaults", side_effect=lambda: (auth_reads.__setitem__(0, auth_reads[0] + 1) or ("k", "u", "c"))),
            ):
                m_fp8 = hv._try_load_native_vae_model(
                    spec_fp8, torch.device("cuda", 0), torch.float16, dtype="fp16", attention_mode="auto", lazy=True,
                )
            self.assertIsNotNone(m_fp8)
            self.assertEqual(auth_reads[0], 0, "FP8 H3 VAE must NOT require auth")

    def test_mutation_o1_m1_requires_native_fp8_caught(self):
        """T25 (O1-M1): removing self.is_fp8 from H3VAECheckpointSpec.requires_native breaks backend='python' gate end-to-end."""
        import importlib  # noqa: PLC0415

        target = 'return bool(self.is_sealed or self.is_4bit or self.is_fp8 or self.arch == "crisp")'
        chosen_rel = next(
            (c for c in LEGACY_TO_SUBMODULES["qf_h3_vae.py"] if target in (PLUGIN_ROOT / c).read_text(encoding="utf-8")),
            None,
        )
        self.assertIsNotNone(chosen_rel, f"mutation target missing: {target!r}")
        owner_path = PLUGIN_ROOT / chosen_rel
        orig_src = owner_path.read_text(encoding="utf-8")
        self.assertEqual(orig_src.count(target), 1)
        mut_src = orig_src.replace(target, 'return bool(self.is_sealed or self.is_4bit or self.arch == "crisp")', 1)
        dotted = ".".join(Path(chosen_rel).with_suffix("").parts)
        real_owner = importlib.import_module(dotted)
        with tempfile.TemporaryDirectory() as td:
            p_fp8 = self._build_raw_st(Path(td) / "fp8_mut.safetensors", self._base_fp8_entries())
            # Unmutated production gate strictly refuses backend='python'
            spec_orig = hv.detect_h3_vae_checkpoint(p_fp8, validate_scales=True)
            self.assertTrue(spec_orig.requires_native)
            with self.assertRaises(RuntimeError):
                hv._try_load_native_vae_model(
                    spec_orig, torch.device("cpu"), torch.float32, dtype="fp32", attention_mode="auto", backend="python",
                )
            with self.assertRaises(RuntimeError):
                hv.load_h3_vae_model(p_fp8, device="cpu", dtype="fp32", backend="python")

            # Mutated production module lets FP8 slip past BOTH _try_load_native_vae_model AND load_h3_vae_model!
            saved = dict(real_owner.__dict__)
            try:
                with mock.patch("atexit.register", lambda *_a, **_kw: None):
                    exec(compile(mut_src, str(owner_path), "exec"), real_owner.__dict__)  # noqa: S102
                spec_mut = hv.detect_h3_vae_checkpoint(p_fp8, validate_scales=True)
                self.assertFalse(spec_mut.requires_native)
                self.assertIsNone(
                    hv._try_load_native_vae_model(
                        spec_mut, torch.device("cpu"), torch.float32, dtype="fp32", attention_mode="auto", backend="python",
                    )
                )
                with mock.patch.object(hv, "_build_python_vae_model", return_value="PYTHON_FALLBACK_BREACHED"):
                    breached_model, _, _, _ = hv.load_h3_vae_model(
                        p_fp8, device="cpu", dtype="fp32", backend="python",
                    )
                self.assertEqual(breached_model, "PYTHON_FALLBACK_BREACHED")
            finally:
                real_owner.__dict__.clear()
                real_owner.__dict__.update(saved)

    def test_encode_rank_local_registers_vae_provenance(self):
        """C14: _QuantFuncH3ComfyVAE.encode_rank_local registers VAE provenance on native path and does not double-record on non-native."""
        import qf_cond_select as qfcs_mod  # noqa: PLC0415

        env = _get_comfy_env()
        csd = env["csd"]
        qfcs_mod._clear_latent_provenance()

        super_encode_calls = []

        def _init_stub_vae(vae_obj):
            vae_obj.device = torch.device("cpu")
            vae_obj.vae_dtype = torch.float32
            vae_obj.output_device = torch.device("cpu")
            vae_obj.latent_dim = 3
            vae_obj.not_video = True
            vae_obj.format_encoded = None
            vae_obj.first_stage_model = None
            vae_obj.throw_exception_if_invalid = lambda: None
            vae_obj.vae_encode_crop_pixels = lambda px: px
            vae_obj.process_input = lambda px: px * 2.0 - 1.0
            vae_obj.vae_output_dtype = lambda: torch.float32

        def _fake_super_encode(vae_self, pixel_samples):
            super_encode_calls.append(tuple(pixel_samples.shape))
            out = torch.randn((1, 24, 1, 2, 2), dtype=torch.float32)
            qfcs_mod._record_vae_encode_provenance(vae_self, pixel_samples, out, tiled=False)
            return out

        _, h3_vae_cls = hv._get_comfy_vae_classes()
        pixels = torch.rand((1, 32, 32, 3), dtype=torch.float32)

        # 1) Native encode_rank_local: encodes natively and registers provenance once
        vae_nat = h3_vae_cls.__new__(h3_vae_cls)
        _init_stub_vae(vae_nat)
        enc_out = torch.randn((1, 24, 1, 2, 2), dtype=torch.float32)
        vae_nat.first_stage_model = types.SimpleNamespace(
            _qf_is_native_vae=True,
            _pin_device_id=lambda pin: int(pin),
            encode=lambda px, device=None, parallel_rank_pin=None: enc_out,
        )
        orig_rec = qfcs_mod._record_vae_encode_provenance
        rec_calls = [0]

        def _spy_rec(*a, **kw):
            rec_calls[0] += 1
            return orig_rec(*a, **kw)

        with mock.patch.dict(sys.modules, {"qf_cond_select": qfcs_mod}):
            with mock.patch.object(csd.VAE, "encode", _fake_super_encode):
                with mock.patch.object(qfcs_mod, "_record_vae_encode_provenance", side_effect=_spy_rec):
                    out_nat = vae_nat.encode_rank_local(pixels, parallel_rank_pin=0)
        self.assertEqual(rec_calls[0], 1)
        self.assertIsNotNone(qfcs_mod.lookup_latent_provenance(out_nat))
        self.assertEqual(super_encode_calls, [])

        # 2) Non-native encode_rank_local: delegates to super().encode() and does NOT double-write provenance
        rec_calls[0] = 0
        vae_py = h3_vae_cls.__new__(h3_vae_cls)
        _init_stub_vae(vae_py)
        vae_py.first_stage_model = types.SimpleNamespace(_qf_is_native_vae=False, _backend_lock=None)
        with mock.patch.dict(sys.modules, {"qf_cond_select": qfcs_mod}):
            with mock.patch.object(csd.VAE, "encode", _fake_super_encode):
                with mock.patch.object(qfcs_mod, "_record_vae_encode_provenance", side_effect=_spy_rec):
                    out_py = vae_py.encode_rank_local(pixels, parallel_rank_pin=0)
        self.assertEqual(len(super_encode_calls), 1)
        self.assertEqual(rec_calls[0], 1)
        self.assertIsNotNone(qfcs_mod.lookup_latent_provenance(out_py))
        qfcs_mod._clear_latent_provenance()


class TestCrispVaeRoutingAndRopePrecision(unittest.TestCase):
    """Track 11C U17 + M11 + M12: 4-variant CrispVAE routing, fail-closed rejection, decode_tiled & inv_freq."""

    @staticmethod
    def _write_header_safetensors(path: Path, entries: dict, metadata: dict | None = None):
        """Write a valid safetensors file whose header declares arbitrary shapes without gigabyte payloads."""
        import json  # noqa: PLC0415
        import struct  # noqa: PLC0415

        dtype_sizes = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1}
        header = {}
        if metadata is not None:
            header["__metadata__"] = dict(metadata)
        # Keep file compact: point huge weight tensors at a shared zero payload region and give real bytes to small tensors.
        payload_chunks = []
        offset = 0
        # Pre-allocate a small zero slab of 16 KiB for any tensor whose data is not read during header-only probe,
        # and store exact bytes for .comfy_quant / weight_scale / latents_mean / latents_std.
        real_read_suffixes = (".comfy_quant", ".weight_scale")
        real_read_names = ("latents_mean", "latents_std")
        for k, spec in entries.items():
            dt, shape = spec[0], list(spec[1])
            raw_override = spec[2] if len(spec) > 2 else None
            if raw_override is not None:
                raw = raw_override
                header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
                payload_chunks.append(raw)
                offset += len(raw)
            else:
                n = 1
                for d in shape:
                    n *= int(d)
                nbytes = n * dtype_sizes[dt]
                if k.endswith(real_read_suffixes) or k in real_read_names:
                    if dt == "F32":
                        raw = struct.pack("<" + "f" * n, *([1.0] * n))
                    elif dt == "U8":
                        raw = b"\x00" * nbytes
                    else:
                        raw = b"\x00" * nbytes
                    header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
                    payload_chunks.append(raw)
                    offset += len(raw)
                else:
                    # Synthetic header-only span (zero-copy sparse file via truncate)
                    header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nbytes]}
                    payload_chunks.append(nbytes)
                    offset += nbytes
        hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hbytes)))
            fh.write(hbytes)
            base_off = 8 + len(hbytes)
            cur = 0
            for ch in payload_chunks:
                if isinstance(ch, (bytes, bytearray)):
                    fh.seek(base_off + cur)
                    fh.write(ch)
                    cur += len(ch)
                else:
                    cur += int(ch)
            fh.truncate(base_off + cur)
        return path

    @staticmethod
    def _build_crisp_entries(
        *,
        dec_prefix: str = "",
        with_encoder: bool = False,
        int8_convrot: bool = False,
        pqc_shape=None,
    ):
        import json  # noqa: PLC0415

        entries = {}
        entries[f"{dec_prefix}x_embedder.weight"] = ("BF16", (2048, 24))
        entries[f"{dec_prefix}x_embedder.bias"] = ("BF16", (2048,))
        entries[f"{dec_prefix}norm_out.weight"] = ("F32", (2048,))
        entries[f"{dec_prefix}norm_out.bias"] = ("F32", (2048,))
        entries[f"{dec_prefix}proj_out.weight"] = ("BF16", (3072, 2048))
        entries[f"{dec_prefix}proj_out.bias"] = ("BF16", (3072,))
        eff_pqc_shape = pqc_shape if pqc_shape is not None else ((24, 24, 1, 1, 1) if with_encoder else (24, 24))
        entries[f"{dec_prefix}post_quant_conv.weight"] = ("BF16", eff_pqc_shape)
        entries[f"{dec_prefix}post_quant_conv.bias"] = ("BF16", (24,))

        cq_bytes = json.dumps(
            {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
        ).encode("utf-8")
        for i in range(24):
            bp = f"{dec_prefix}blocks.{i}."
            for v in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
                entries[bp + v] = ("F32", (2048,))
            for rel, eo, ei in (
                ("attn.to_qkv", 6144, 2048),
                ("attn.to_out", 2048, 2048),
                ("ff.w1", 16384, 2048),
                ("ff.w2", 2048, 8192),
            ):
                base = bp + rel
                entries[f"{base}.bias"] = ("BF16", (eo,))
                if int8_convrot:
                    entries[f"{base}.weight"] = ("I8", (eo, ei))
                    entries[f"{base}.weight_scale"] = ("F32", (eo, 1))
                    entries[f"{base}.comfy_quant"] = ("U8", (len(cq_bytes),), cq_bytes)
                else:
                    entries[f"{base}.weight"] = ("BF16", (eo, ei))

        fixed_crisp_heads = {
            "anchor.k_proj.weight": (256, 2048),
            "anchor.query": (4, 64),
            "anchor.proj.weight": (512, 6144),
            "anchor.proj.bias": (512,),
            "detail.detail_in.weight": (3072, 2048),
            "detail.detail_in.bias": (3072,),
            "detail.rgb_q_proj.weight": (48, 3, 1, 1),
            "detail.rgb_q_proj.bias": (48,),
            "detail.up_h.weight": (96, 48, 1, 1),
            "detail.up_h.bias": (96,),
            "detail.rgb_h_proj.weight": (24, 3, 1, 1),
            "detail.rgb_h_proj.bias": (24,),
            "detail.up_f.weight": (64, 24, 1, 1),
            "detail.up_f.bias": (64,),
            "detail.rgb_f_proj.weight": (16, 3, 1, 1),
            "detail.rgb_f_proj.bias": (16,),
            "detail.f_blocks.0.dw.weight": (16, 1, 3, 3),
            "detail.f_blocks.0.dw.bias": (16,),
            "detail.f_blocks.0.tdw.w": (3, 16, 1, 1),
            "detail.f_blocks.0.pw1.weight": (32, 16, 1, 1),
            "detail.f_blocks.0.pw1.bias": (32,),
            "detail.f_blocks.0.pw2.weight": (16, 32, 1, 1),
            "detail.f_blocks.0.pw2.bias": (16,),
            "detail.out_conv.weight": (3, 16, 3, 3),
            "detail.out_conv.bias": (3,),
            "anchor.convs.0.weight": (512, 512, 3, 3),
            "anchor.convs.0.bias": (512,),
            "anchor.norms.0.weight": (512,),
            "anchor.norms.0.bias": (512,),
            "anchor.convs.1.weight": (512, 512, 3, 3),
            "anchor.convs.1.bias": (512,),
            "anchor.norms.1.weight": (512,),
            "anchor.norms.1.bias": (512,),
            "anchor.convs.2.weight": (512, 512, 3, 3),
            "anchor.convs.2.bias": (512,),
            "anchor.norms.2.weight": (512,),
            "anchor.norms.2.bias": (512,),
            "tap_gate.0.weight": (512, 2560),
            "tap_gate.0.bias": (512,),
            "tap_up.0.weight": (2048, 512),
            "tap_up.0.bias": (2048,),
            "tap_gate.1.weight": (512, 2560),
            "tap_gate.1.bias": (512,),
            "tap_up.1.weight": (2048, 512),
            "tap_up.1.bias": (2048,),
            "detail.q_blocks.0.conv.weight": (48, 48, 3, 3),
            "detail.q_blocks.0.conv.bias": (48,),
            "detail.q_blocks.0.tconv.mix.weight": (48, 144, 1, 1),
            "detail.q_blocks.0.tconv.mix.bias": (48,),
            "detail.q_blocks.0.norm.weight": (48,),
            "detail.q_blocks.0.norm.bias": (48,),
            "detail.q_blocks.1.conv.weight": (48, 48, 3, 3),
            "detail.q_blocks.1.conv.bias": (48,),
            "detail.q_blocks.1.tconv.mix.weight": (48, 144, 1, 1),
            "detail.q_blocks.1.tconv.mix.bias": (48,),
            "detail.q_blocks.1.norm.weight": (48,),
            "detail.q_blocks.1.norm.bias": (48,),
            "detail.q_blocks.2.conv.weight": (48, 48, 3, 3),
            "detail.q_blocks.2.conv.bias": (48,),
            "detail.q_blocks.2.tconv.mix.weight": (48, 144, 1, 1),
            "detail.q_blocks.2.tconv.mix.bias": (48,),
            "detail.q_blocks.2.norm.weight": (48,),
            "detail.q_blocks.2.norm.bias": (48,),
            "detail.q_blocks.3.conv.weight": (48, 48, 3, 3),
            "detail.q_blocks.3.conv.bias": (48,),
            "detail.q_blocks.3.tconv.mix.weight": (48, 144, 1, 1),
            "detail.q_blocks.3.tconv.mix.bias": (48,),
            "detail.q_blocks.3.norm.weight": (48,),
            "detail.q_blocks.3.norm.bias": (48,),
            "detail.h_blocks.0.conv.weight": (24, 24, 3, 3),
            "detail.h_blocks.0.conv.bias": (24,),
            "detail.h_blocks.0.tconv.mix.weight": (24, 72, 1, 1),
            "detail.h_blocks.0.tconv.mix.bias": (24,),
            "detail.h_blocks.0.norm.weight": (24,),
            "detail.h_blocks.0.norm.bias": (24,),
            "detail.h_blocks.1.conv.weight": (24, 24, 3, 3),
            "detail.h_blocks.1.conv.bias": (24,),
            "detail.h_blocks.1.tconv.mix.weight": (24, 72, 1, 1),
            "detail.h_blocks.1.tconv.mix.bias": (24,),
            "detail.h_blocks.1.norm.weight": (24,),
            "detail.h_blocks.1.norm.bias": (24,),
        }
        for rk, sh in fixed_crisp_heads.items():
            dt = "F32" if (rk.endswith(".norm.weight") or rk.endswith(".norm.bias") or ".norms." in rk or rk in ("anchor.query", "detail.f_blocks.0.tdw.w")) else "BF16"
            entries[f"{dec_prefix}{rk}"] = (dt, sh)

        meta = {
            "tela.arch": "h3_perceiver_fast_vae",
            "tela.num_layers": "24",
            "tela.tap_at": "20",
            "tela.q_dil": "1,1,2,4",
            "tela.f_depth": "1",
            "tela.use_anchor": "1",
            "tela.use_detail": "1",
        }
        if with_encoder:
            meta["tela.has_encoder"] = "1"
            entries["encoder.conv_in.weight"] = ("F32", (128, 3, 3, 3, 3))
            entries["quant_conv.weight"] = ("F32", (48, 48, 1, 1, 1))
            entries["quant_conv.bias"] = ("F32", (48,))
            entries["latents_mean"] = ("F32", (24,))
            entries["latents_std"] = ("F32", (24,))
        return entries, meta

    def test_four_crisp_variants_and_decoder_prefix_route_to_minimax_h3_crisp(self):
        from qf_internal.vae import fast_vae_core as fvc  # noqa: PLC0415

        cases = [
            ("bf16", "", False, False),
            ("int8_convrot", "", False, True),
            ("enc_bf16", "", True, False),
            ("enc_int8_convrot", "", True, True),
            ("dec_pref_bf16", "decoder.", False, False),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, pfx, with_enc, is_i8 in cases:
                entries, meta = self._build_crisp_entries(
                    dec_prefix=pfx, with_encoder=with_enc, int8_convrot=is_i8
                )
                p = self._write_header_safetensors(Path(td) / f"crisp_{name}.safetensors", entries, meta)
                spec = hv.detect_h3_vae_checkpoint(p, validate_scales=True)
                self.assertEqual(spec.arch, "crisp", name)
                self.assertTrue(spec.requires_native, name)
                self.assertEqual(spec.has_encoder, with_enc, name)
                self.assertEqual(spec.quant, "int8_convrot" if is_i8 else "dense", name)
                fspec = fvc.detect_fast_vae_checkpoint(p)
                self.assertEqual(fspec.vae_arch, "minimax_h3_crisp", name)
                self.assertEqual(fspec.has_encoder, with_enc, name)

                # Native routing passes minimax_h3_crisp and never requires commercial auth
                auth_reads = [0]
                fake_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.31")
                with (
                    mock.patch.object(hv.qfe, "has_ready_so", return_value=True),
                    mock.patch.object(hv.qfe, "load_lib", return_value=fake_lib),
                    mock.patch.object(hv.qfe, "has_native_vae_api", return_value=True),
                    mock.patch.object(hv.qfe, "is_real_or_versioned_engine_lib", return_value=False),
                    mock.patch.object(
                        hv.qfe,
                        "_read_auth_config_defaults",
                        side_effect=lambda: (auth_reads.__setitem__(0, auth_reads[0] + 1) or ("k", "u", "c")),
                    ),
                ):
                    m = hv._try_load_native_vae_model(
                        spec, torch.device("cuda", 0), torch.bfloat16,
                        dtype="bf16", attention_mode="auto", lazy=True,
                    )
                self.assertIsNotNone(m)
                self.assertEqual(m._qf._create_cfg.get("vae_arch"), "minimax_h3_crisp")
                self.assertEqual(auth_reads[0], 0)
                self.assertTrue(m.noncausal)
                # backend='python' & CPU strictly refused (zero fallback to Sol Python decoder)
                with self.assertRaises(RuntimeError):
                    hv.load_h3_vae_model(p, device="cpu", dtype="fp32", backend="python")
                with self.assertRaises(RuntimeError):
                    hv._build_python_vae_model(spec, torch.bfloat16, "auto")

    def test_crisp_fail_closed_rejection_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            bad_cases = []
            # 1) Missing required head tensor
            e, m = self._build_crisp_entries()
            del e["anchor.query"]
            bad_cases.append(("missing_anchor_query", e, m))
            # 2) Extra unknown Crisp key
            e, m = self._build_crisp_entries()
            e["detail.unknown.weight"] = ("BF16", (16, 16))
            bad_cases.append(("extra_crisp_key", e, m))
            # 3) Quantized Crisp head tensor (.comfy_quant / .weight_scale / .qweight / .weight_scale_2 / .input_scale)
            e, m = self._build_crisp_entries()
            e["anchor.proj.comfy_quant"] = ("U8", (2,), b"{}")
            bad_cases.append(("quant_on_head_cq", e, m))
            e, m = self._build_crisp_entries()
            e["detail.detail_in.weight_scale"] = ("F32", (3072, 1))
            bad_cases.append(("quant_on_head_scale", e, m))
            e, m = self._build_crisp_entries()
            e["anchor.proj.qweight"] = ("I8", (2048, 512))
            bad_cases.append(("quant_on_head_qweight", e, m))
            e, m = self._build_crisp_entries()
            e["detail.up_h.weight_scale_2"] = ("F32", (1,))
            bad_cases.append(("quant_on_head_scale2", e, m))
            e, m = self._build_crisp_entries()
            e["tap_gate.0.input_scale"] = ("F32", (1,))
            bad_cases.append(("quant_on_head_input_scale", e, m))
            # 3b) Non-float Crisp head tensor dtype (keep exact legal shape [512, 6144] so dtype guard is isolated!)
            e, m = self._build_crisp_entries()
            e["anchor.proj.weight"] = ("I8", (512, 6144))
            bad_cases.append(("head_non_float_dtype", e, m))
            # 4) 4D post_quant_conv.weight [24,24,1,1] & 4D quant_conv.weight [48,48,1,1] strictly rejected!
            e, m = self._build_crisp_entries(pqc_shape=(24, 24, 1, 1))
            bad_cases.append(("pqc_4d", e, m))
            e, m = self._build_crisp_entries(with_encoder=True)
            e["quant_conv.weight"] = ("F32", (48, 48, 1, 1))
            bad_cases.append(("qc_4d", e, m))
            # 5) Missing post_quant_conv.weight strictly rejected!
            e, m = self._build_crisp_entries()
            del e["post_quant_conv.weight"]
            bad_cases.append(("pqc_missing", e, m))
            # 5b) Missing tela.arch while other tela.* metadata present
            e, m = self._build_crisp_entries()
            del m["tela.arch"]
            bad_cases.append(("missing_tela_arch", e, m))
            # 5c) True Mixed Sealed + Crisp headers (no plaintext blocks.*, satisfies _is_sealed_h3_video_vae_header == True):
            # MUST NOT be preempted as arch='sealed_h3'; MUST fail closed with ValueError!
            sealed_base_entries = {
                "encoder.conv_in.weight": ("F32", (128, 3, 3, 3, 3)),
                "encoder.down.0.block.0.conv1.weight": ("F32", (128, 128, 3, 3, 3)),
                "encoder.conv_out.weight": ("F32", (48, 1024, 3, 3, 3)),
            }
            sealed_base_meta = {
                "quantfunc_metadata_kv": "sealed_v2_stub_blob",
                "quantfunc_model_id": "minimax_h3_vae_test",
            }
            # (i) Sealed header + tela.* Crisp metadata signature
            e_mix_meta = dict(sealed_base_entries)
            m_mix_meta = {**sealed_base_meta, "tela.arch": "h3_perceiver_fast_vae"}
            hdr_mix_meta = {k: {"dtype": v[0], "shape": list(v[1])} for k, v in e_mix_meta.items()}
            self.assertTrue(hv._h3a._is_sealed_h3_video_vae_header(m_mix_meta, hdr_mix_meta))
            self.assertTrue(hv._h3a._has_crisp_vae_signature(m_mix_meta, hdr_mix_meta))
            bad_cases.append(("mixed_sealed_and_crisp_meta", e_mix_meta, m_mix_meta))
            # (ii) Sealed header + anchor.* Crisp tensor signature (no tela.* metadata)
            e_mix_ten = {**sealed_base_entries, "anchor.query": ("F32", (4, 64))}
            m_mix_ten = dict(sealed_base_meta)
            hdr_mix_ten = {k: {"dtype": v[0], "shape": list(v[1])} for k, v in e_mix_ten.items()}
            self.assertTrue(hv._h3a._is_sealed_h3_video_vae_header(m_mix_ten, hdr_mix_ten))
            self.assertTrue(hv._h3a._has_crisp_vae_signature(m_mix_ten, hdr_mix_ten))
            bad_cases.append(("mixed_sealed_and_crisp_tensor", e_mix_ten, m_mix_ten))
            # (iii) Sealed header + single Crisp-specific structural key (tela.tap_at) without tela.arch/tela.model
            e_mix_struct = dict(sealed_base_entries)
            m_mix_struct = {**sealed_base_meta, "tela.tap_at": "20"}
            hdr_mix_struct = {k: {"dtype": v[0], "shape": list(v[1])} for k, v in e_mix_struct.items()}
            self.assertTrue(hv._h3a._is_sealed_h3_video_vae_header(m_mix_struct, hdr_mix_struct))
            self.assertTrue(hv._h3a._has_crisp_vae_signature(m_mix_struct, hdr_mix_struct))
            bad_cases.append(("mixed_sealed_and_crisp_struct_tap_at", e_mix_struct, m_mix_struct))
            # 6) Metadata mismatches
            for tag, key, val in (
                ("bad_arch", "tela.arch", "other_vae"),
                ("bad_tap_at_val", "tela.tap_at", "19"),
                ("bad_tap_at_non_int", "tela.tap_at", "abc"),
                ("bad_q_dil", "tela.q_dil", "1,2,4"),
                ("bad_f_depth", "tela.f_depth", "2"),
                ("bad_use_anchor", "tela.use_anchor", "0"),
                ("bad_use_detail", "tela.use_detail", "0"),
                ("bad_num_layers", "tela.num_layers", "25"),
                ("has_encoder_1_missing_enc", "tela.has_encoder", "1"),
                ("has_encoder_invalid", "tela.has_encoder", "2"),
            ):
                e, m = self._build_crisp_entries()
                m[key] = val
                bad_cases.append((tag, e, m))

            for tag, entries, meta in bad_cases:
                p = self._write_header_safetensors(Path(td) / f"bad_{tag}.safetensors", entries, meta)
                with self.assertRaises(ValueError, msg=f"Crisp fail-closed must reject {tag}"):
                    hv.detect_h3_vae_checkpoint(p, validate_scales=True)

            # 7) Benign non-architecture tela.* metadata on non-Crisp unknown/Wan VAE must NOT trigger Crisp guard
            from qf_internal.vae import fast_vae_core as fvc  # noqa: PLC0415

            benign_entries = {
                "decoder.conv1.weight": ("BF16", (16, 16, 3, 3, 3)),
                "decoder.head.2.weight": ("BF16", (3, 16, 3, 3, 3)),
            }
            benign_hdr = {k: {"dtype": v[0], "shape": list(v[1])} for k, v in benign_entries.items()}
            for benign_tag, benign_meta in (
                ("comment", {"tela.comment": "exported by community tool", "tela.author": "tester"}),
                ("wan_arch", {"tela.arch": "wan"}),
                ("wan_model", {"tela.model": "wan_2_2"}),
                ("wan_patch32_substring_h3", {"tela.model": "wan_patch32"}),
                ("wan_with_layers", {"tela.arch": "wan", "tela.num_layers": "12"}),
                ("bare_num_layers_no_id", {"tela.num_layers": "12"}),
                ("bare_has_encoder_no_id", {"tela.has_encoder": "0"}),
            ):
                self.assertFalse(hv._h3a._has_crisp_vae_signature(benign_meta, benign_hdr), benign_tag)
                p_benign = self._write_header_safetensors(
                    Path(td) / f"benign_tela_{benign_tag}.safetensors", benign_entries, benign_meta
                )
                fspec_benign = fvc.detect_fast_vae_checkpoint(p_benign, raise_on_unsupported=False)
                self.assertEqual(fspec_benign.family, "unsupported", benign_tag)

            # Native Wan checkpoint with benign/generic tela.* metadata MUST STILL route to wan_causal_3d (never hijacked!)
            wan_entries = {
                "decoder.middle.0.residual.0.gamma": ("BF16", (16,)),
                "decoder.conv1.weight": ("BF16", (16, 16, 3, 3, 3)),
                "decoder.head.2.weight": ("BF16", (3, 16, 3, 3, 3)),
            }
            for w_tag, w_meta in (
                ("wan_num_layers", {"tela.num_layers": "12"}),
                ("wan_has_encoder", {"tela.has_encoder": "0"}),
                ("wan_patch32", {"tela.model": "wan_patch32"}),
            ):
                p_wan = self._write_header_safetensors(Path(td) / f"wan_ok_{w_tag}.safetensors", wan_entries, w_meta)
                fspec_wan = fvc.detect_fast_vae_checkpoint(p_wan, raise_on_unsupported=False)
                self.assertEqual(fspec_wan.family, "wan_causal_3d", w_tag)

            # 8) Positive single-key `tela.model` Crisp signature test (deleting 'tela.model' from whitelist turns RED!)
            self.assertTrue(
                hv._h3a._has_crisp_vae_signature({"tela.model": "h3_perceiver_fast_vae"}, benign_hdr)
            )
            p_model_only = self._write_header_safetensors(
                Path(td) / "crisp_model_key_only.safetensors", benign_entries, {"tela.model": "h3_perceiver_fast_vae"}
            )
            with self.assertRaises(ValueError):
                hv.detect_h3_vae_checkpoint(p_model_only, validate_scales=True)

    def test_crisp_decode_tiled_does_not_apply_36l_rope_cap(self):
        # Verify arch='crisp' passes tile_x=24/tile_y=24 uncapped to _decode_native, whereas the standard video arch caps to 16.
        for arch, sealed_hint, expected_tile in (
            ("crisp", None, 24),
            ("sealed_h3", "minimax_h3_crisp", 24),
            ("vit3d", None, 16),
        ):
            m = hv._QuantFuncNativeVaeModel.__new__(hv._QuantFuncNativeVaeModel)
            torch.nn.Module.__init__(m)
            m.arch = arch
            m.sealed_arch_hint = sealed_hint
            m.latent_channels = 24
            m.out_channels = 3
            m.vae_ratio = 16
            m.vae_ratio_t = 4
            m.tile_size = 256
            m.time_block = 5
            m.noncausal = (arch in ("sol", "crisp"))
            m._target_device = torch.device("cuda", 0)
            m._target_dtype = torch.bfloat16
            m._qf = object()
            m._qf_is_native_vae = True
            m._ensure_native_handle_or_fallback = lambda *_a, **_kw: True
            m._reclaim_vram_for_op = lambda *_a, **_kw: None
            seen = {}

            def _fake_decode_native(z_in, *, tile_h=0, tile_w=0, overlap=0, tile_t=0, **_kw):
                seen.update({"tile_h": tile_h, "tile_w": tile_w, "overlap": overlap, "tile_t": tile_t})
                return torch.zeros((1, 3, 1, 64, 64))

            m._decode_native = _fake_decode_native
            m._get_python_fallback = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no fallback"))
            z = torch.zeros((1, 24, 1, 32, 32))
            m.decode_tiled(z, tile_x=24, tile_y=24, overlap=2)
            self.assertEqual(seen["tile_h"], expected_tile, arch)
            self.assertEqual(seen["tile_w"], expected_tile, arch)

    def test_36l_decoder_inv_freq_immune_to_parent_bf16_cast_and_layered_rope(self):
        # U17 + M12: real _QuantFunc36LDecoder.__init__ under parent wrapper.to(torch.bfloat16) must leave
        # inv_freq at exact FP64, fp32_mid within < 1e-6 of fp64_ref, and target_dtype bit-exact.
        dummy_spec = types.SimpleNamespace(
            arch="vit3d",
            dim=64,
            ffn_dim=128,
            heads=1,
            dim_head=64,
            vae_ratio=16,
            vae_ratio_t=4,
            out_channels=3,
            register_count=0,
            rope_theta=100.0,
            rope_dim_ratio=0.75,
            eps=1e-5,
        )
        dummy_core = (
            torch.nn.Linear(24, 64),
            None,
            torch.nn.ModuleList(),
            torch.nn.LayerNorm(64),
            torch.nn.Linear(64, 3072),
            False,
        )
        with mock.patch.object(hv._h3v, "_build_and_load_decoder_core", return_value=dummy_core):
            dec = hv._h3v._QuantFunc36LDecoder(dummy_spec, torch.float32, "auto", {})

        class _ParentWrapper(torch.nn.Module):
            def __init__(self, child):
                super().__init__()
                self.decoder = child

        wrapper = _ParentWrapper(dec)
        wrapper.to(torch.bfloat16)

        freq_dim = dec.rot_dim // 6
        expected_inv_fp64 = 1.0 / (100.0 ** (torch.arange(freq_dim, dtype=torch.float64) / float(freq_dim)))
        self.assertEqual(dec.inv_freq.dtype, torch.float64)
        self.assertNotIn("inv_freq", dec._buffers)
        self.assertLess(float((dec.inv_freq - expected_inv_fp64).abs().max()), 1e-7)

        # Independent FP64 RoPE reference
        t, h, w, num_suffix = 2, 4, 4, 1
        coords_64 = [
            (torch.arange(0.5, dim_sz, dtype=torch.float64) / float(dim_sz)) * 2.0 - 1.0
            for dim_sz in (t, h, w)
        ]
        img_ids_64 = torch.stack(torch.meshgrid(*coords_64, indexing="ij"), dim=-1).reshape(1, -1, 3)
        all_ids_64 = torch.cat([img_ids_64, torch.zeros((1, num_suffix, 3), dtype=torch.float64)], dim=1)
        ang_64 = (2.0 * math.pi) * all_ids_64[:, :, :, None] * expected_inv_fp64[None, None, None, :]
        ang_64 = ang_64.flatten(2, 3)
        c64, s64 = torch.cos(ang_64), torch.sin(ang_64)
        fp64_ref = torch.stack([c64, -s64, s64, c64], dim=-1).reshape(1, all_ids_64.shape[1], 1, ang_64.shape[-1], 2, 2)

        fp32_mid = dec._build_rope(t, h, w, num_suffix, torch.device("cpu"), torch.float32)
        self.assertLess(float((fp32_mid.to(torch.float64) - fp64_ref).abs().max()), 1e-6)
        for tgt_dt in (torch.bfloat16, torch.float16):
            got = dec._build_rope(t, h, w, num_suffix, torch.device("cpu"), tgt_dt)
            self.assertTrue(torch.equal(got, fp32_mid.to(tgt_dt)), f"bit-exact mismatch vs fp32_mid for {tgt_dt}")
            self.assertLess(
                float((got.to(torch.float64) - fp64_ref.to(tgt_dt).to(torch.float64)).abs().max()),
                1e-5,
                f"exceeded FP64-target tolerance for {tgt_dt}",
            )

        # M12 mutation contrast: registered buffer inv_freq gets silently truncated to BF16 (> 1e-4 error!)
        mut_dec = torch.nn.Module()
        mut_dec.register_buffer("inv_freq", expected_inv_fp64.to(torch.float32), persistent=False)
        _ParentWrapper(mut_dec).to(torch.bfloat16)
        self.assertEqual(mut_dec.inv_freq.dtype, torch.bfloat16)
        self.assertGreater(float((mut_dec.inv_freq.to(torch.float64) - expected_inv_fp64).abs().max()), 1e-4)


def tearDownModule():
    """Restore ComfyUI VAEDecode hooks installed by this module so multi-module unittest runs stay isolated."""
    if _COMFY_ENV_CACHE is None:
        return
    plugin = _COMFY_ENV_CACHE.get("plugin")
    cas_sub = getattr(plugin, "_qf_image_cas", None)
    if cas_sub is not None and callable(getattr(cas_sub, "uninstall", None)):
        cas_sub.uninstall()


if __name__ == "__main__":
    unittest.main()
