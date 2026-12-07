#!/usr/bin/env python3
"""Unit, ComfyUI integration, security/fail-closed, degraded-import, and mutation tests
for qf_h3_latent_upscaler.py and QuantFuncH3LatentUpscale.

Covers Design Rev 2.1 §4 U01-U09, U11 (degraded import), and M01-M04.
100% CPU-only using tiny synthetic safetensors fixtures (zero GPU, zero SKIP).

Run:
  CUDA_VISIBLE_DEVICES="" COMFY_ROOT=/media/jonathan/Data/ComfyUI python3 tests/h3_latent_upscaler_test.py -v
"""

import asyncio
import copy
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TESTS_DIR.parent
MODULE_PATH = PLUGIN_ROOT / "qf_h3_latent_upscaler.py"
INIT_PATH = PLUGIN_ROOT / "__init__.py"

sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(TESTS_DIR))
import _banned_terms as bt  # noqa: E402
import qf_h3_latent_upscaler as up_mod  # noqa: E402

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
        import comfy.latent_formats
        import comfy.ldm.minimax.vae as minimax_vae
        import comfy.model_management as mm
        import comfy.nested_tensor
        import comfy.utils
        import execution
        import folder_paths
        import nodes
    finally:
        sys.argv = saved_argv

    pkg_name = "qf_h3_upscaler_plugin_under_test"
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
        "comfy_root": comfy_root,
        "plugin": plugin,
        "nodes": nodes,
        "execution": execution,
        "folder_paths": folder_paths,
        "mm": mm,
        "latent_formats": comfy.latent_formats,
        "nested_tensor": comfy.nested_tensor,
        "utils": comfy.utils,
        "minimax_vae": minimax_vae,
    }
    return _COMFY_ENV_CACHE


def _make_tiny_state_dict(
    *,
    in_channels=24,
    channels=8,
    in_blocks=1,
    out_blocks=1,
    embed_dim=8,
    num_frequencies=3,
    tier_dim=6,
    temporal_every=2,
    temporal_kernel=3,
    dtype=torch.float32,
    prefix="",
    seed=1234,
):
    gen = torch.Generator().manual_seed(seed)
    cls = up_mod.VideoLatentResizer
    model = cls(
        in_channels=in_channels,
        in_blocks=in_blocks,
        out_blocks=out_blocks,
        channels=channels,
        embed_dim=embed_dim,
        num_frequencies=num_frequencies,
        tier_dim=tier_dim,
        temporal_every=temporal_every,
        temporal_kernel=temporal_kernel,
    )
    sd = {}
    with torch.no_grad():
        for k, p in model.state_dict().items():
            # Non-zero small deterministic weights so ResBlockEmb/TemporalConv/tier channels are all active
            t = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.08
            if k.endswith(".weight") and p.ndim == 1:
                t = 1.0 + t * 0.1
            sd[prefix + k] = t.to(dtype=dtype)
    return sd


def _save_safetensors(path, tensors):
    from safetensors.torch import save_file

    save_file(tensors, str(path))


def _write_raw_safetensors_header(path, header_obj, payload=b""):
    raw_hdr = json.dumps(header_obj).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw_hdr)))
        fh.write(raw_hdr)
        fh.write(payload)


def _read_raw_safetensors_parts(path):
    raw = Path(path).read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = raw[8 + hdr_len :]
    return hdr, payload


def _reference_forward(sd, x, target_hw, *, num_frequencies, tier_dim, temporal_every, tier=None):
    """Independent reference implementation of LBH 2D v1 forward equations."""
    b, c, t, h_in, w_in = x.shape
    h_out, w_out = target_hw
    scale_h = h_out / h_in
    scale_w = w_out / w_in
    freqs = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
    sh = torch.tensor([[scale_h]], dtype=torch.float32) * freqs.unsqueeze(0)
    sw = torch.tensor([[scale_w]], dtype=torch.float32) * freqs.unsqueeze(0)
    parts = [torch.sin(sh), torch.cos(sh), torch.sin(sw), torch.cos(sw)]
    if tier_dim > 0:
        t_val = 1.0 if tier is None else float(tier)
        tfreqs = 2.0 ** torch.arange(tier_dim // 2, dtype=torch.float32)
        st = torch.tensor([[t_val - 1.0]], dtype=torch.float32) * tfreqs.unsqueeze(0)
        parts.extend([torch.sin(st), torch.cos(st)])
    emb = torch.cat(parts, dim=1)
    emb = F.linear(emb, sd["resizer.embed.linear.0.weight"], sd["resizer.embed.linear.0.bias"])
    emb = F.silu(emb)
    emb = F.linear(emb, sd["resizer.embed.linear.2.weight"], sd["resizer.embed.linear.2.bias"])
    emb_bt = emb.expand(b * t, -1)

    def gn(inp, w, bias):
        ch = inp.shape[1]
        g = 32 if (ch >= 32 and ch % 32 == 0) else ch
        return F.group_norm(inp, g, w, bias)

    def resblock(inp, prefix):
        h = gn(inp, sd[f"{prefix}.in_layers.0.weight"], sd[f"{prefix}.in_layers.0.bias"])
        h = F.silu(h)
        h = F.conv2d(h, sd[f"{prefix}.in_layers.2.weight"], sd[f"{prefix}.in_layers.2.bias"], padding=1)
        eo = F.linear(F.silu(emb_bt), sd[f"{prefix}.emb_layers.1.weight"], sd[f"{prefix}.emb_layers.1.bias"])
        sc, shf = torch.chunk(eo[:, :, None, None], 2, dim=1)
        h = gn(h, sd[f"{prefix}.out_norm.weight"], sd[f"{prefix}.out_norm.bias"]) * (1 + sc) + shf
        h = F.silu(h)
        h = F.conv2d(h, sd[f"{prefix}.out_layers.2.weight"], sd[f"{prefix}.out_layers.2.bias"], padding=1)
        return inp + h

    def tconv(inp_2d, idx):
        _, ch, ch_h, ch_w = inp_2d.shape
        x3 = inp_2d.reshape(b, t, ch, ch_h, ch_w).permute(0, 2, 1, 3, 4)
        hn = gn(inp_2d, sd[f"temporal_blocks.{idx}.norm.weight"], sd[f"temporal_blocks.{idx}.norm.bias"])
        hn3 = F.silu(hn.reshape(b, t, ch, ch_h, ch_w).permute(0, 2, 1, 3, 4))
        dw = sd[f"temporal_blocks.{idx}.dwconv.weight"]
        db = sd[f"temporal_blocks.{idx}.dwconv.bias"]
        tk = dw.shape[2]
        hn3 = F.conv3d(hn3, dw, db, padding=(tk // 2, 0, 0), groups=ch)
        hn3 = F.conv3d(hn3, sd[f"temporal_blocks.{idx}.pwconv.weight"], sd[f"temporal_blocks.{idx}.pwconv.bias"])
        out3 = x3 + hn3
        return out3.permute(0, 2, 1, 3, 4).reshape(b * t, ch, ch_h, ch_w)

    h = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_in, w_in)
    h = F.conv2d(h, sd["resizer.conv_in.weight"], sd["resizer.conv_in.bias"], padding=1)
    n_in = sum(1 for k in sd if k.startswith("resizer.in_blocks.") and k.endswith(".out_norm.weight"))
    n_out = sum(1 for k in sd if k.startswith("resizer.out_blocks.") and k.endswith(".out_norm.weight"))
    for i in range(n_in):
        h = resblock(h, f"resizer.in_blocks.{i}")
        if temporal_every > 0 and i % temporal_every == 0:
            h = tconv(h, 0)
    h = F.interpolate(h, size=(h_out, w_out), mode="bilinear", align_corners=False)
    for i in range(n_out):
        h = resblock(h, f"resizer.out_blocks.{i}")
        if temporal_every > 0 and i % temporal_every == 0:
            h = tconv(h, 1)
    h = F.silu(gn(h, sd["resizer.norm_out.weight"], sd["resizer.norm_out.bias"]))
    h = F.conv2d(h, sd["resizer.conv_out.weight"], sd["resizer.conv_out.bias"], padding=1)
    return h.reshape(b, t, c, h_out, w_out).permute(0, 2, 1, 3, 4)


class TestArchitectureAndMath(unittest.TestCase):
    def setUp(self):
        up_mod.clear_upscaler_cache()

    def tearDown(self):
        up_mod.clear_upscaler_cache()

    # U01
    def test_exact_262_keys_param_count_and_forward_parity(self):
        with torch.device("meta"):
            full_model = up_mod.VideoLatentResizer(
                in_channels=24,
                in_blocks=12,
                out_blocks=12,
                channels=640,
                embed_dim=128,
                num_frequencies=16,
                tier_dim=32,
                temporal_every=2,
                temporal_kernel=5,
            )
        full_sd = full_model.state_dict()
        self.assertEqual(len(full_sd), 262)
        self.assertEqual(sum(p.numel() for p in full_model.parameters()), 182_140_312)
        self.assertEqual(full_model.temporal_overlap(), 24)

        header_meta = {k: ("F16", tuple(v.shape)) for k, v in full_sd.items()}
        cfg, strip_prefix, expected = up_mod._detect_arch_from_header(header_meta, expected_in_channels=24)
        self.assertEqual(strip_prefix, "")
        self.assertEqual(cfg["num_frequencies"], 16)
        self.assertEqual(cfg["tier_dim"], 32)
        self.assertEqual(set(expected), set(full_sd))
        for k, shape in expected.items():
            self.assertEqual(tuple(full_sd[k].shape), shape)

        # GroupNorm rule: 32 when ch >= 32 and ch % 32 == 0, else ch (e.g. ch=48 -> 48, ch=8 -> 8)
        with torch.device("meta"):
            m48 = up_mod.VideoLatentResizer(in_channels=4, in_blocks=1, out_blocks=1, channels=48, embed_dim=8, num_frequencies=3, tier_dim=6, temporal_every=2, temporal_kernel=3)
            m8 = up_mod.VideoLatentResizer(in_channels=4, in_blocks=1, out_blocks=1, channels=8, embed_dim=8, num_frequencies=3, tier_dim=6, temporal_every=2, temporal_kernel=3)
        self.assertEqual(full_model.resizer.norm_out.num_groups, 32)
        self.assertEqual(m48.resizer.norm_out.num_groups, 48)
        self.assertEqual(m8.resizer.norm_out.num_groups, 8)

        # Forward parity on both tiny embed_in_dim=18 and full-width embed_in_dim=96, B=1/B=2, T=1/T=5
        for emb_tag, nf, td in (("tiny_18", 3, 6), ("full_96", 16, 32)):
            sd = _make_tiny_state_dict(
                in_channels=24, channels=8, in_blocks=1, out_blocks=1,
                embed_dim=8, num_frequencies=nf, tier_dim=td, temporal_every=2, temporal_kernel=3,
            )
            with torch.device("meta"):
                model = up_mod.VideoLatentResizer(
                    in_channels=24, in_blocks=1, out_blocks=1, channels=8,
                    embed_dim=8, num_frequencies=nf, tier_dim=td, temporal_every=2, temporal_kernel=3,
                )
            model.load_state_dict(sd, strict=True, assign=True)
            model.eval()
            for b, t in ((1, 1), (2, 5)):
                with self.subTest(emb=emb_tag, b=b, t=t):
                    x = torch.randn(b, 24, t, 4, 6)
                    with torch.no_grad():
                        got = model(x, target_hw=(6, 9), enable_chunking=False, tier=3)
                        ref = _reference_forward(
                            sd, x, (6, 9), num_frequencies=nf, tier_dim=td, temporal_every=2, tier=3
                        )
                    self.assertTrue(bool(torch.isfinite(got).all()))
                    max_diff = float((got - ref).abs().max().item())
                    self.assertLess(max_diff, 1e-5, f"max_diff={max_diff}")

        # Verify full verbatim MIT license & banned-terms cleanliness on module and test file
        mod_src = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn("Copyright (c) 2026 LBH-123-AI", mod_src)
        self.assertIn("Permission is hereby granted, free of charge", mod_src)
        self.assertIn('THE SOFTWARE IS PROVIDED "AS IS"', mod_src)
        self.assertIn("Apache-2.0", mod_src)
        for p in (MODULE_PATH, Path(__file__).resolve()):
            txt = p.read_text(encoding="utf-8")
            self.assertEqual(bt.term_hits(txt) + bt.mode_id_hits(txt), [], f"banned term in {p.name}")

    # U02
    def test_sharpness_tiers_and_legacy_zero_tier_weight(self):
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as tmp:
            tier_path = Path(tmp) / "tiny_tier.safetensors"
            _save_safetensors(tier_path, _make_tiny_state_dict(num_frequencies=3, tier_dim=6, seed=7))

            x = torch.randn(1, 24, 3, 4, 6)
            outs = {
                s: up_mod.upscale_video_latent(x, 6, 9, str(tier_path), sharpness=s)
                for s in (1, 3, 6)
            }
            for s1, s2 in ((1, 3), (3, 6), (1, 6)):
                diff = float((outs[s1] - outs[s2]).abs().max().item())
                self.assertGreater(diff, 1e-4, f"tier {s1} vs {s2} diff={diff}")

            # Verify embed_in_dim=64 (full legacy) header detection -> (16, 0)
            legacy64_sd = _make_tiny_state_dict(num_frequencies=16, tier_dim=0, seed=9)
            cfg64, _, _ = up_mod._detect_arch_from_header(
                {k: ("F32", tuple(v.shape)) for k, v in legacy64_sd.items()}, expected_in_channels=24
            )
            self.assertEqual((cfg64["num_frequencies"], cfg64["tier_dim"]), (16, 0))

            # Tiny legacy tier_dim=0 (embed_in_dim=16): sharpness ignored + 1 warning when s != 1
            legacy_path = Path(tmp) / "tiny_legacy.safetensors"
            _save_safetensors(legacy_path, _make_tiny_state_dict(num_frequencies=4, tier_dim=0, seed=11))
            out_s1 = up_mod.upscale_video_latent(x, 6, 9, str(legacy_path), sharpness=1)
            with self.assertLogs(up_mod._log, level="WARNING") as cm:
                out_s3 = up_mod.upscale_video_latent(x, 6, 9, str(legacy_path), sharpness=3)
            self.assertEqual(len(cm.output), 1)
            self.assertIn("tier_dim=0", cm.output[0])
            self.assertTrue(torch.equal(out_s1, out_s3))

    def test_spatial_only_temporal_every_zero_and_latent_resizer_forward(self):
        _get_comfy_env()
        sd_sp = _make_tiny_state_dict(
            in_channels=24,
            channels=8,
            in_blocks=1,
            out_blocks=1,
            embed_dim=8,
            num_frequencies=3,
            tier_dim=6,
            temporal_every=0,
            temporal_kernel=1,
            seed=19,
        )
        self.assertFalse(any(k.startswith("temporal_blocks.") for k in sd_sp))
        cfg, strip_prefix, expected = up_mod._detect_arch_from_header(
            {k: ("F32", tuple(v.shape)) for k, v in sd_sp.items()},
            expected_in_channels=24,
        )
        self.assertEqual(strip_prefix, "")
        self.assertEqual((cfg["temporal_every"], cfg["temporal_kernel"]), (0, 1))
        self.assertEqual(set(expected), set(sd_sp))

        with tempfile.TemporaryDirectory() as tmp:
            sp_path = Path(tmp) / "tiny_spatial_only.safetensors"
            _save_safetensors(sp_path, sd_sp)
            model = up_mod._load_cached_upscaler(str(sp_path), expected_in_channels=24, compute_dtype=torch.float32)
            self.assertEqual(len(model.temporal_blocks), 0)
            self.assertEqual(model.temporal_overlap(), 0)

            mean, std = up_mod._get_minimax_norm_stats(24, torch.device("cpu"), torch.float32)
            for b, t in ((1, 1), (2, 3)):
                with self.subTest(b=b, t=t):
                    gen = torch.Generator().manual_seed(100 + b * 10 + t)
                    x = torch.randn((b, 24, t, 4, 6), generator=gen, dtype=torch.float32)
                    got = up_mod.upscale_video_latent(x, 6, 9, str(sp_path), sharpness=3)
                    self.assertEqual(tuple(got.shape), (b, 24, t, 6, 9))
                    self.assertTrue(bool(torch.isfinite(got).all()))

                    with torch.no_grad():
                        x_norm = (x - mean) / std
                        x_flat = x_norm.permute(0, 2, 1, 3, 4).reshape(b * t, 24, 4, 6)
                        direct_2d = model.resizer(x_flat, scale_h=6 / 4, scale_w=9 / 6, target_hw=(6, 9), tier=3)
                        ref_direct = direct_2d.reshape(b, t, 24, 6, 9).permute(0, 2, 1, 3, 4) * std + mean
                        ref_indep = (
                            _reference_forward(
                                sd_sp, x_norm, (6, 9), num_frequencies=3, tier_dim=6, temporal_every=0, tier=3
                            )
                            * std
                            + mean
                        )
                    self.assertLess(float((got - ref_direct).abs().max().item()), 1e-6)
                    self.assertLess(float((got - ref_indep).abs().max().item()), 1e-5)

            # Direct LatentResizer.forward branches: target_hw-only, scale-only, no-args passthrough, identity HW
            x2d = torch.randn(2, 24, 4, 6, dtype=torch.float32)
            with torch.no_grad():
                y_both = model.resizer(x2d, scale_h=1.5, scale_w=1.5, target_hw=(6, 9), tier=3)
                y_hw_only = model.resizer(x2d, target_hw=(6, 9), tier=3)
                y_scale_only = model.resizer(x2d, scale_h=1.5, scale_w=1.5, tier=3)
                y_noop = model.resizer(x2d)
                y_same_hw = model.resizer(x2d, target_hw=(4, 6), tier=3)
            self.assertLess(float((y_hw_only - y_both).abs().max().item()), 1e-6)
            self.assertLess(float((y_scale_only - y_both).abs().max().item()), 1e-6)
            self.assertIs(y_noop, x2d)
            self.assertIs(y_same_hw, x2d)

    # U03
    def test_continuous_anisotropic_2x_prefix_and_fp8_conversion(self):
        _get_comfy_env()
        with tempfile.TemporaryDirectory() as tmp:
            plain_sd = _make_tiny_state_dict(channels=4, num_frequencies=3, tier_dim=6, seed=21)
            plain_path = Path(tmp) / "plain.safetensors"
            pref_path = Path(tmp) / "prefixed.safetensors"
            _save_safetensors(plain_path, plain_sd)
            _save_safetensors(pref_path, {"upscaler." + k: v for k, v in plain_sd.items()})

            # 1.5x (896x512->1344x768), anisotropic (544x800->832x1216), 2.0x (672x384->1344x768), 4.0x
            for label, in_hw, out_hw in (
                ("1.5x_768p", (32, 56), (48, 84)),
                ("aniso_2_3", (17, 25), (26, 38)),
                ("2.0x_768p", (24, 42), (48, 84)),
                ("4.0x_small", (4, 6), (16, 24)),
            ):
                with self.subTest(scale=label):
                    x = torch.randn(1, 24, 1, in_hw[0], in_hw[1])
                    y = up_mod.upscale_video_latent(x, out_hw[0], out_hw[1], str(plain_path), sharpness=3)
                    self.assertEqual(tuple(y.shape), (1, 24, 1, out_hw[0], out_hw[1]))
                    self.assertTrue(bool(torch.isfinite(y).all()))

            # Prefixed upscaler.* bit-exact parity
            x_sm = torch.randn(1, 24, 2, 4, 6)
            y_plain = up_mod.upscale_video_latent(x_sm, 8, 12, str(plain_path), sharpness=3)
            y_pref = up_mod.upscale_video_latent(x_sm, 8, 12, str(pref_path), sharpness=3)
            self.assertTrue(torch.equal(y_plain, y_pref))

            # FP8 E4M3 and E5M2 safetensors conversion
            for fp8_attr in ("float8_e4m3fn", "float8_e5m2"):
                fp8_dt = getattr(torch, fp8_attr, None)
                self.assertIsNotNone(fp8_dt, f"PyTorch {fp8_attr} required for FP8 conversion arm")
                fp8_sd = {k: v.to(fp8_dt) for k, v in plain_sd.items()}
                fp8_path = Path(tmp) / f"{fp8_attr}.safetensors"
                _save_safetensors(fp8_path, fp8_sd)
                y_fp8 = up_mod.upscale_video_latent(x_sm, 8, 12, str(fp8_path), sharpness=3)
                self.assertEqual(tuple(y_fp8.shape), (1, 24, 2, 8, 12))
                self.assertTrue(bool(torch.isfinite(y_fp8).all()))


class TestChunkingAndMemory(unittest.TestCase):
    def setUp(self):
        up_mod.clear_upscaler_cache()

    def tearDown(self):
        up_mod.clear_upscaler_cache()

    # U04
    def test_temporal_chunking_exact_boundary_remainder_and_batch2(self):
        sd = _make_tiny_state_dict(
            in_channels=24, channels=8, in_blocks=1, out_blocks=1,
            embed_dim=8, num_frequencies=3, tier_dim=6, temporal_every=2, temporal_kernel=3, seed=31,
        )
        with torch.device("meta"):
            model = up_mod.VideoLatentResizer(
                in_channels=24, in_blocks=1, out_blocks=1, channels=8,
                embed_dim=8, num_frequencies=3, tier_dim=6, temporal_every=2, temporal_kernel=3,
            )
        model.load_state_dict(sd, strict=True, assign=True)
        model.eval()
        self.assertEqual(model.temporal_overlap(), 2)

        # Boundary 1: T == chunk + overlap (4 + 2 == 6) -> single _forward_full call
        x6 = torch.randn(1, 24, 6, 4, 6)
        with mock.patch.object(model, "_forward_full", wraps=model._forward_full) as spy:
            with torch.no_grad():
                y6 = model(x6, target_hw=(6, 9), enable_chunking=True, chunk_frames=4, tier=3)
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(tuple(y6.shape), (1, 24, 6, 6, 9))

        # Default T=37 <= 32 + 24 = 56 on 12+12 block k=5 model -> single _forward_full call
        sd12 = _make_tiny_state_dict(
            in_channels=24, channels=4, in_blocks=12, out_blocks=12,
            embed_dim=8, num_frequencies=3, tier_dim=6, temporal_every=2, temporal_kernel=5, seed=32,
        )
        with torch.device("meta"):
            m12 = up_mod.VideoLatentResizer(
                in_channels=24, in_blocks=12, out_blocks=12, channels=4,
                embed_dim=8, num_frequencies=3, tier_dim=6, temporal_every=2, temporal_kernel=5,
            )
        m12.load_state_dict(sd12, strict=True, assign=True)
        m12.eval()
        self.assertEqual(m12.temporal_overlap(), 24)
        x37 = torch.randn(1, 24, 37, 2, 2)
        with mock.patch.object(m12, "_forward_full", wraps=m12._forward_full) as spy37:
            with torch.no_grad():
                _ = m12(x37, target_hw=(4, 4), enable_chunking=True, tier=3)
        self.assertEqual(spy37.call_count, 1)

        # Boundary 2: T == chunk + overlap + 1 (7), remainder T=11 chunk=4, and B=2 T=11 chunk=4
        for label, b, t, exp_calls in (
            ("boundary_plus_1", 1, 7, 2),
            ("remainder_t11", 1, 11, 3),
            ("batch2_t11", 2, 11, 3),
        ):
            with self.subTest(case=label):
                xt = torch.randn(b, 24, t, 4, 6)
                with torch.no_grad():
                    ref = model(xt, target_hw=(6, 9), enable_chunking=False, tier=3)
                    with mock.patch.object(model, "_forward_full", wraps=model._forward_full) as spy_c:
                        got = model(xt, target_hw=(6, 9), enable_chunking=True, chunk_frames=4, tier=3)
                self.assertEqual(spy_c.call_count, exp_calls)
                max_diff = float((got - ref).abs().max().item())
                self.assertLess(max_diff, 1e-5, f"{label}: max_diff={max_diff}")

    # U05
    def test_dynamic_norm_stats_no_inference_tensor_dtype_and_fp32_fallback(self):
        env = _get_comfy_env()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.safetensors"
            _save_safetensors(path, _make_tiny_state_dict(seed=41))
            x = torch.randn(1, 24, 2, 4, 6, dtype=torch.float32)

            out_orig = up_mod.upscale_video_latent(x, 6, 9, str(path), sharpness=3)
            self.assertFalse(out_orig.is_inference())
            out_mut = out_orig.clone()
            out_mut.add_(1.0)  # fails if tensor is an inference tensor

            # Monkeypatching ComfyUI LATENTS_MEAN immediately alters output
            shifted_mean = [v + 2.5 for v in env["minimax_vae"].LATENTS_MEAN]
            with mock.patch.object(env["minimax_vae"], "LATENTS_MEAN", shifted_mean):
                out_shifted = up_mod.upscale_video_latent(x, 6, 9, str(path), sharpness=3)
            self.assertGreater(float((out_shifted - out_orig).abs().max().item()), 1e-2)

            # fp32, bf16, fp16, and non-contiguous input restore exact (device, dtype)
            for dt in (torch.float32, torch.bfloat16, torch.float16):
                x_dt = x.to(dt)
                y_dt = up_mod.upscale_video_latent(x_dt, 6, 9, str(path), sharpness=3)
                self.assertEqual((y_dt.device, y_dt.dtype, tuple(y_dt.shape)), (x_dt.device, dt, (1, 24, 2, 6, 9)))

            x_nc = x.transpose(-1, -2)  # [1, 24, 2, 6, 4], non-contiguous
            self.assertFalse(x_nc.is_contiguous())
            y_nc = up_mod.upscale_video_latent(x_nc, 9, 6, str(path), sharpness=3)
            self.assertEqual(tuple(y_nc.shape), (1, 24, 2, 9, 6))
            self.assertEqual(y_nc.dtype, x_nc.dtype)

            # Mock non-CPU device with should_use_fp16=False -> executes in fp32
            fake_mm = types.SimpleNamespace(should_use_fp16=lambda dev: False)
            self.assertEqual(up_mod._resolve_compute_dtype(types.SimpleNamespace(type="cuda"), fake_mm), torch.float32)
            fake_mm_fp16 = types.SimpleNamespace(should_use_fp16=lambda dev: True)
            self.assertEqual(up_mod._resolve_compute_dtype(types.SimpleNamespace(type="cuda"), fake_mm_fp16), torch.float16)

    # U06
    def test_cache_dtype_key_vram_estimate_and_finally_offload(self):
        env = _get_comfy_env()
        import safetensors

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "m1.safetensors"
            p2 = Path(tmp) / "m2.safetensors"
            # Include a small float32 precision sentinel weight (1.0 + 1e-5) that fp16 would truncate to 1.0
            sd1 = _make_tiny_state_dict(seed=51, dtype=torch.float32)
            sd1["resizer.conv_out.bias"].fill_(1.0 + 1e-5)
            _save_safetensors(p1, sd1)
            _save_safetensors(p2, _make_tiny_state_dict(seed=52, dtype=torch.float32))

            with mock.patch.object(safetensors, "safe_open", wraps=safetensors.safe_open) as open_spy:
                m_a = up_mod._load_cached_upscaler(str(p1), 24, torch.float32)
                m_b = up_mod._load_cached_upscaler(str(p1), 24, torch.float32)
                self.assertIs(m_a, m_b)
                self.assertEqual(open_spy.call_count, 1)

                # Switching compute_dtype fp16 -> fp32 uses separate cache key and does NOT truncate fp32 precision
                m_fp16 = up_mod._load_cached_upscaler(str(p1), 24, torch.float16)
                self.assertEqual(m_fp16.resizer.conv_out.bias.dtype, torch.float16)
                m_fp32_again = up_mod._load_cached_upscaler(str(p1), 24, torch.float32)
                self.assertEqual(m_fp32_again.resizer.conv_out.bias.dtype, torch.float32)
                self.assertAlmostEqual(float(m_fp32_again.resizer.conv_out.bias[0].item()), 1.0 + 1e-5, delta=1e-7)

                # Single-slot capacity bound <= 1
                _ = up_mod._load_cached_upscaler(str(p2), 24, torch.float32)
                self.assertLessEqual(len(up_mod._MODEL_CACHE), 1)

                # Overwriting file invalidates cache (mtime/size change)
                prev_cnt = open_spy.call_count
                sd1_new = _make_tiny_state_dict(channels=12, seed=53, dtype=torch.float32)
                _save_safetensors(p2, sd1_new)
                st = os.stat(p2)
                os.utime(p2, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
                m_reloaded = up_mod._load_cached_upscaler(str(p2), 24, torch.float32)
                self.assertEqual(m_reloaded.resizer.conv_in.out_channels, 12)
                self.assertEqual(open_spy.call_count, prev_cnt + 1)

                # Cache-hit expected_in_channels mismatch guard must reject without reopening disk
                p_4ch = Path(tmp) / "m_4ch.safetensors"
                _save_safetensors(p_4ch, _make_tiny_state_dict(in_channels=4, seed=54, dtype=torch.float32))
                m_4ch = up_mod._load_cached_upscaler(str(p_4ch), 4, torch.float32)
                self.assertEqual(int(m_4ch.resizer.conv_in.in_channels), 4)
                calls_before_mismatch = open_spy.call_count
                with self.assertRaisesRegex(ValueError, "cached model expects 4 channels"):
                    up_mod._load_cached_upscaler(str(p_4ch), 24, torch.float32)
                self.assertEqual(open_spy.call_count, calls_before_mismatch)

            # Activation-aware VRAM reservation + finally CPU offload on BOTH normal return & OOM error
            up_mod.clear_upscaler_cache()
            m_cpu = up_mod._load_cached_upscaler(str(p1), 24, torch.float16)
            x = torch.randn(1, 24, 3, 4, 6, dtype=torch.float32)
            fake_dev = types.SimpleNamespace(type="cuda")
            free_calls = []
            soft_empty_calls = []
            to_calls = []

            orig_to = m_cpu.to

            def spy_to(dest, *a, **kw):
                to_calls.append(dest)
                if dest == fake_dev:
                    return m_cpu
                return orig_to("cpu")

            orig_tensor_to = torch.Tensor.to

            def patched_tensor_to(self_t, *a, **kw):
                if kw.get("device") is fake_dev:
                    kw = dict(kw, device="cpu")
                if a and a[0] is fake_dev:
                    a = ("cpu",) + a[1:]
                return orig_tensor_to(self_t, *a, **kw)

            def fake_norm_stats(c, dev, dtype):
                return (
                    torch.zeros(1, c, 1, 1, 1, dtype=dtype),
                    torch.ones(1, c, 1, 1, 1, dtype=dtype),
                )

            with (
                mock.patch.object(env["mm"], "get_torch_device", return_value=fake_dev),
                mock.patch.object(env["mm"], "should_use_fp16", return_value=True),
                mock.patch.object(env["mm"], "free_memory", side_effect=lambda b, d: free_calls.append((b, d))),
                mock.patch.object(env["mm"], "soft_empty_cache", side_effect=lambda: soft_empty_calls.append(1)),
                mock.patch.object(up_mod, "_get_minimax_norm_stats", side_effect=fake_norm_stats),
                mock.patch.object(m_cpu, "to", side_effect=spy_to),
                mock.patch.object(torch.Tensor, "to", patched_tensor_to),
            ):
                # Normal path
                y = up_mod.upscale_video_latent(x, 6, 9, str(p1), sharpness=3)
                self.assertEqual(tuple(y.shape), (1, 24, 3, 6, 9))
                self.assertEqual(len(free_calls), 1)
                elem_size = 2
                weights_bytes = sum(p.numel() for p in m_cpu.parameters()) * elem_size
                expected_min = weights_bytes + 6 * 1 * 3 * 8 * 6 * 9 * elem_size
                self.assertGreaterEqual(free_calls[0][0], expected_min)
                self.assertIs(free_calls[0][1], fake_dev)
                self.assertEqual(to_calls, [fake_dev, "cpu"])
                self.assertEqual(len(soft_empty_calls), 1)

                # OOM path -> finally STILL offloads to CPU and calls soft_empty_cache
                to_calls.clear()
                soft_empty_calls.clear()
                with mock.patch.object(m_cpu, "forward", side_effect=RuntimeError("CUDA out of memory")):
                    with self.assertRaisesRegex(RuntimeError, "out of memory"):
                        up_mod.upscale_video_latent(x, 6, 9, str(p1), sharpness=3)
                self.assertEqual(to_calls, [fake_dev, "cpu"])
                self.assertEqual(len(soft_empty_calls), 1)


class TestH3LatentUpscaleNode(unittest.TestCase):
    def setUp(self):
        up_mod.clear_upscaler_cache()
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

    def tearDown(self):
        up_mod.clear_upscaler_cache()
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

    def _make_samples(self, env, w_px, h_px, b=1, t=2, c=24):
        px = env["latent_formats"].MiniMaxH3Video.spacial_downscale_ratio
        gen = torch.Generator().manual_seed(777)
        video = torch.randn((b, c, t, h_px // px, w_px // px), generator=gen)
        audio = torch.randn((b, 32, 2, 208), generator=gen)
        return {"samples": env["nested_tensor"].NestedTensor((video, audio))}, video, audio, px

    # U07
    def test_node_neural_fallback_direct_identity_and_downscale_guards(self):
        env = _get_comfy_env()
        plugin = env["plugin"]
        node = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fname = "tiny_h3_up.safetensors"
            fpath = root / fname
            _save_safetensors(fpath, _make_tiny_state_dict(seed=61))

            fake_fp = types.SimpleNamespace(
                get_folder_paths=lambda k: [str(root)] if k == up_mod.LATENT_UPSCALE_FOLDER else [],
                get_filename_list=lambda k: [fname] if k == up_mod.LATENT_UPSCALE_FOLDER else [],
                get_full_path=lambda k, n: str(root / n) if (k == up_mod.LATENT_UPSCALE_FOLDER and (root / n).exists()) else None,
            )

            samples, video, audio, px = self._make_samples(env, 96, 64)
            with mock.patch.object(plugin, "_folder_paths", fake_fp):
                # Neural path via target_width/target_height sets qf_neural_upscaled=True
                out1, w1, h1 = node.upscale(
                    samples, 1.5, "nearest-exact", target_width=160, target_height=96, upscale_model=fname, sharpness=3
                )
                self.assertIs(out1.get("qf_neural_upscaled"), True)
                self.assertNotIn("qf_neural_upscaled", samples)
                v1, a1 = out1["samples"].unbind()
                self.assertEqual((w1, h1), (160, 96))
                self.assertEqual((v1.shape[-1] * px, v1.shape[-2] * px), (160, 96))
                self.assertTrue(torch.equal(a1, audio))
                ref_neural_1 = up_mod.upscale_video_latent(video, 96 // px, 160 // px, str(fpath), sharpness=3)
                self.assertLess(float((v1 - ref_neural_1).abs().max().item()), 1e-6)

                # Neural path via scale_by sets qf_neural_upscaled=True
                out2, w2, h2 = node.upscale(samples, 2.0, "nearest-exact", upscale_model=fname, sharpness=3)
                self.assertIs(out2.get("qf_neural_upscaled"), True)
                v2, a2 = out2["samples"].unbind()
                self.assertEqual((w2, h2), (192, 128))
                self.assertEqual((v2.shape[-1] * px, v2.shape[-2] * px), (192, 128))
                self.assertTrue(torch.equal(a2, audio))
                ref_neural_2 = up_mod.upscale_video_latent(video, 128 // px, 192 // px, str(fpath), sharpness=3)
                ref_classic_2 = env["utils"].common_upscale(video, 192 // px, 128 // px, "nearest-exact", "disabled")
                self.assertLess(float((v2 - ref_neural_2).abs().max().item()), 1e-6)
                self.assertGreater(float((v2 - ref_classic_2).abs().max().item()), 1e-3)

                # 1.0x identity via node skips neural loader/forward and returns independent clone
                with (
                    mock.patch.object(plugin.qfh3up, "_load_cached_upscaler", side_effect=AssertionError("must not load at 1.0x")),
                    mock.patch.object(up_mod, "_load_cached_upscaler", side_effect=AssertionError("must not load at 1.0x")),
                ):
                    out_id, wid, hid = node.upscale(
                        samples, 1.0, "nearest-exact", target_width=96, target_height=64, upscale_model=fname, sharpness=3
                    )
                self.assertIs(out_id.get("qf_neural_upscaled"), True)
                vid, aid = out_id["samples"].unbind()
                self.assertEqual((wid, hid), (96, 64))
                self.assertTrue(torch.equal(vid, video))
                self.assertIsNot(vid, video)
                vid.add_(1.0)
                self.assertFalse(torch.equal(vid, video))
                self.assertTrue(torch.equal(aid, audio))

                # Classic "none" fallback is bit-exact with comfy.utils.common_upscale, omits/clears qf_neural_upscaled,
                # and does not mutate caller's input dict
                out_none, wn, hn = node.upscale(
                    samples, 1.5, "nearest-exact", target_width=160, target_height=96, upscale_model="none", sharpness=3
                )
                self.assertNotIn("qf_neural_upscaled", out_none)
                tagged_samples = dict(samples, qf_neural_upscaled=True)
                out_none_cleared, _, _ = node.upscale(
                    tagged_samples, 1.5, "nearest-exact", target_width=160, target_height=96, upscale_model="none", sharpness=3
                )
                self.assertNotIn("qf_neural_upscaled", out_none_cleared)
                self.assertIs(tagged_samples.get("qf_neural_upscaled"), True)
                vn, an = out_none["samples"].unbind()
                ref_none = env["utils"].common_upscale(video, 160 // px, 96 // px, "nearest-exact", "disabled")
                self.assertTrue(torch.equal(vn, ref_none))
                self.assertTrue(torch.equal(an, audio))
                self.assertGreater(float((v1 - vn).abs().max().item()), 1e-3)

                # 4-widget INPUT_TYPES signature lock (no 5th widget added)
                it = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"].INPUT_TYPES()
                widget_keys = [
                    k for sec in ("required", "optional")
                    for k, spec in it.get(sec, {}).items()
                    if not (isinstance(spec, tuple) and len(spec) >= 2 and isinstance(spec[1], dict) and spec[1].get("forceInput"))
                    and k != "samples"
                ]
                self.assertEqual(widget_keys, ["scale_by", "upscale_method", "upscale_model", "sharpness"])

            # Direct upscale_video_latent 1.0x identity short-circuit & downscale rejection
            with mock.patch.object(up_mod, "_load_cached_upscaler", side_effect=AssertionError("must not load at 1.0x")):
                direct_id = up_mod.upscale_video_latent(video, video.shape[-2], video.shape[-1], str(fpath), sharpness=3)
            self.assertTrue(torch.equal(direct_id, video))
            self.assertIsNot(direct_id, video)
            with self.assertRaises(ValueError):
                up_mod.upscale_video_latent(video, video.shape[-2] - 1, video.shape[-1], str(fpath), sharpness=3)
            with self.assertRaises(ValueError):
                up_mod.upscale_video_latent(video, video.shape[-2], video.shape[-1] - 1, str(fpath), sharpness=3)

    # U08
    def test_comfy_validate_prompt_multiroot_wildcard_choices_and_console_safe(self):
        env = _get_comfy_env()
        plugin = env["plugin"]
        cls = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]

        # Signature preserved across console_safe_nodes wrapping
        self.assertEqual(inspect.getfullargspec(cls.VALIDATE_INPUTS).args, ["cls", "upscale_model"])
        self.assertTrue(getattr(cls.VALIDATE_INPUTS.__func__, "__qf_console_safe__", False))
        self.assertTrue(getattr(cls.upscale, "__qf_console_safe__", False))

        # latent_upscale_model_choices degradation & extension filter
        self.assertEqual(up_mod.latent_upscale_model_choices(None), ["none"])
        raising_fp = types.SimpleNamespace(get_filename_list=lambda k: (_ for _ in ()).throw(KeyError(k)))
        self.assertEqual(up_mod.latent_upscale_model_choices(raising_fp), ["none"])
        mixed_fp = types.SimpleNamespace(
            get_filename_list=lambda k: ["b.safetensors", "a.safetensors", "bad.pth", "bad.pt", "bad.ckpt", "bad.bin", "none"]
        )
        self.assertEqual(up_mod.latent_upscale_model_choices(mixed_fp), ["none", "a.safetensors", "b.safetensors"])

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r1, r2 = Path(tmp1), Path(tmp2)
            m_primary = "primary_v1.safetensors"
            m_extra = "sub/extra_v1.safetensors"
            _save_safetensors(r1 / m_primary, _make_tiny_state_dict(seed=71))
            (r2 / "sub").mkdir()
            _save_safetensors(r2 / m_extra, _make_tiny_state_dict(seed=72))

            multi_fp = types.SimpleNamespace(
                get_folder_paths=lambda k: [str(r1), str(r2)] if k == up_mod.LATENT_UPSCALE_FOLDER else [],
                get_filename_list=lambda k: [m_primary, m_extra] if k == up_mod.LATENT_UPSCALE_FOLDER else [],
                get_full_path=lambda k, n: None,
            )

            class _LatentStub:
                @classmethod
                def INPUT_TYPES(cls):
                    return {"required": {}}

                RETURN_TYPES = ("LATENT",)
                FUNCTION = "emit"
                CATEGORY = "test"

                def emit(self):
                    return ({},)

            class _IntStub:
                @classmethod
                def INPUT_TYPES(cls):
                    return {"required": {}}

                RETURN_TYPES = ("INT",)
                FUNCTION = "emit"
                CATEGORY = "test"

                def emit(self):
                    return (1,)

            class _WildcardStub:
                @classmethod
                def INPUT_TYPES(cls):
                    return {"required": {}}

                RETURN_TYPES = ("*",)
                FUNCTION = "emit"
                CATEGORY = "test"

                def emit(self):
                    return ("none",)

            class _Sink:
                @classmethod
                def INPUT_TYPES(cls):
                    return {"required": {"samples": ("LATENT",)}}

                RETURN_TYPES = ()
                OUTPUT_NODE = True
                FUNCTION = "sink"
                CATEGORY = "test"

                def sink(self, samples):
                    return ()

            with (
                mock.patch.object(plugin, "_folder_paths", multi_fp),
                mock.patch.dict(
                    env["nodes"].NODE_CLASS_MAPPINGS,
                    {
                        "QuantFuncH3LatentUpscale": cls,
                        "_LatentStub": _LatentStub,
                        "_IntStub": _IntStub,
                        "_WildcardStub": _WildcardStub,
                        "_Sink": _Sink,
                    },
                ),
            ):
                def run_validate(up_inputs):
                    prompt = {
                        "1": {"class_type": "_LatentStub", "inputs": {}},
                        "2": {"class_type": "_IntStub", "inputs": {}},
                        "3": {"class_type": "_WildcardStub", "inputs": {}},
                        "21": {"class_type": "QuantFuncH3LatentUpscale", "inputs": up_inputs},
                        "30": {"class_type": "_Sink", "inputs": {"samples": ["21", 0]}},
                    }
                    return asyncio.run(env["execution"].validate_prompt("p", prompt, None))

                # Valid cases: omitted, "none", primary root, secondary extra_model_paths root, wildcard "*"
                for tag, extra in (
                    ("omitted", {}),
                    ("none", {"upscale_model": "none"}),
                    ("primary_root", {"upscale_model": m_primary, "sharpness": 3}),
                    ("extra_root", {"upscale_model": m_extra, "sharpness": 6}),
                    ("wildcard_link", {"upscale_model": ["3", 0]}),
                ):
                    ok, err, _o, node_errs = run_validate(
                        {"samples": ["1", 0], "scale_by": 1.5, "upscale_method": "nearest-exact", **extra}
                    )
                    self.assertTrue(ok, f"{tag} failed: err={err}, node_errs={node_errs}")

                # Missing recommended model -> immediate custom_validation_failed with actionable guidance
                ok, err, _o, node_errs = run_validate(
                    {
                        "samples": ["1", 0],
                        "scale_by": 1.5,
                        "upscale_method": "nearest-exact",
                        "upscale_model": up_mod.RECOMMENDED_UPSCALER_FILENAME,
                    }
                )
                self.assertFalse(ok)
                errs21 = node_errs.get("21", {}).get("errors") or []
                self.assertTrue(any(e["type"] == "custom_validation_failed" for e in errs21), errs21)
                msg = json.dumps(errs21)
                for req in (
                    up_mod.RECOMMENDED_UPSCALER_FILENAME,
                    "models/latent_upscale_models",
                    up_mod.RECOMMENDED_UPSCALER_URL,
                    "'none'",
                ):
                    self.assertIn(req, msg)

                # sharpness min/max still enforced by ComfyUI schema validator
                for bad_s, exp_type in ((0, "value_smaller_than_min"), (7, "value_bigger_than_max")):
                    ok, err, _o, node_errs = run_validate(
                        {"samples": ["1", 0], "scale_by": 1.5, "upscale_method": "nearest-exact", "sharpness": bad_s}
                    )
                    self.assertFalse(ok)
                    types21 = {e["type"] for e in (node_errs.get("21", {}).get("errors") or [])}
                    self.assertIn(exp_type, types21, node_errs)

                # Type mismatch: INT wired to upscale_method or upscale_model
                for target_slot in ("upscale_method", "upscale_model"):
                    inp = {"samples": ["1", 0], "scale_by": 1.5, "upscale_method": "nearest-exact"}
                    inp[target_slot] = ["2", 0]
                    ok, err, _o, node_errs = run_validate(inp)
                    self.assertFalse(ok)
                    types21 = {e["type"] for e in (node_errs.get("21", {}).get("errors") or [])}
                    self.assertIn("return_type_mismatch", types21, (target_slot, node_errs))

        # cp932 console-safe check via child subprocess
        child_code = (
            "import importlib.util, sys\n"
            f"qfe_s = importlib.util.spec_from_file_location('qfe', {str(PLUGIN_ROOT / 'qf_engine.py')!r})\n"
            "qfe = importlib.util.module_from_spec(qfe_s); qfe_s.loader.exec_module(qfe)\n"
            f"up_s = importlib.util.spec_from_file_location('qfu', {str(MODULE_PATH)!r})\n"
            "up = importlib.util.module_from_spec(up_s); up_s.loader.exec_module(up)\n"
            "class DummyNode:\n"
            "    FUNCTION = 'run'\n"
            "    def run(self):\n"
            "        up.validate_upscale_model_name('../bad_\\u5f20\\u4e09\\U0001f600.safetensors')\n"
            "qfe.console_safe_nodes({'DummyNode': DummyNode})\n"
            "try:\n"
            "    DummyNode().run()\n"
            "    raise SystemExit(2)\n"
            "except ValueError as exc:\n"
            "    str(exc).encode('cp932', 'strict')\n"
            "    assert hasattr(exc, 'qf_console_original')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            env=dict(os.environ, PYTHONIOENCODING="cp932", PYTHONUTF8="0"),
            capture_output=True,
            encoding="cp932",
            errors="replace",
        )
        self.assertEqual(proc.returncode, 0, f"cp932 failed: stdout={proc.stdout!r} stderr={proc.stderr!r}")


class TestNegativeSecurityAndFailClosed(unittest.TestCase):
    def setUp(self):
        up_mod.clear_upscaler_cache()

    def tearDown(self):
        up_mod.clear_upscaler_cache()

    # U09
    def test_all_security_header_arch_and_input_guards_fail_closed(self):
        env = _get_comfy_env()
        plugin = env["plugin"]
        node = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]()
        import safetensors

        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            out_dir = Path(outside)
            fp = types.SimpleNamespace(
                get_folder_paths=lambda k: [str(root)] if k == up_mod.LATENT_UPSCALE_FOLDER else [],
                get_full_path=lambda k, n: None,
            )

            # 1. Missing file -> FileNotFoundError with actionable guidance
            with self.assertRaises(FileNotFoundError) as fnf:
                up_mod.resolve_latent_upscale_model_path(up_mod.RECOMMENDED_UPSCALER_FILENAME, fp)
            msg = str(fnf.exception)
            for tok in (up_mod.RECOMMENDED_UPSCALER_FILENAME, "models/latent_upscale_models/", up_mod.RECOMMENDED_UPSCALER_URL, "'none'"):
                self.assertIn(tok, msg)

            # 2. All illegal filenames / path traversal / empty stem / drive prefix / NUL / bad ext -> ValueError
            bad_names = (
                "../a.safetensors",
                "sub/../../a.safetensors",
                "/abs.safetensors",
                "\\\\server\\share\\a.safetensors",
                "C:\\a.safetensors",
                "C:a.safetensors",
                "a\\b.safetensors",
                ".safetensors",
                "sub/.safetensors",
                "   .safetensors",
                "a\x00.safetensors",
                "model.pth",
                "model.ckpt",
                "model.pt",
                "model.SAFETENSORS",
                "",
                "   ",
                " none ",
                "None",
                "./a.safetensors",
                "a//b.safetensors",
                None,
                123,
                True,
                ["a.safetensors"],
            )
            for bn in bad_names:
                with self.subTest(bad_name=bn):
                    with self.assertRaises(ValueError):
                        up_mod.resolve_latent_upscale_model_path(bn, fp)

            # Windows relative backslash subdir allowed when os.sep == "\\"
            with mock.patch.object(os, "sep", "\\"):
                self.assertEqual(up_mod.validate_upscale_model_name("sub\\ok.safetensors"), ("sub", "ok.safetensors"))
                with self.assertRaises(ValueError):
                    up_mod.validate_upscale_model_name("C:\\sub\\ok.safetensors")

            # 3. Escaping symlink, broken symlink, cross-drive symlink (commonpath ValueError), directory-as-file -> ValueError
            secret_file = out_dir / "outside.safetensors"
            _save_safetensors(secret_file, _make_tiny_state_dict(seed=81))
            esc_link = root / "escape.safetensors"
            os.symlink(secret_file, esc_link)
            with self.assertRaises(ValueError):
                up_mod.resolve_latent_upscale_model_path("escape.safetensors", fp)

            broken_link = root / "broken.safetensors"
            os.symlink(out_dir / "nonexistent.safetensors", broken_link)
            with self.assertRaises(ValueError):
                up_mod.resolve_latent_upscale_model_path("broken.safetensors", fp)

            dir_as_file = root / "dir.safetensors"
            dir_as_file.mkdir()
            with self.assertRaises(ValueError):
                up_mod.resolve_latent_upscale_model_path("dir.safetensors", fp)

            good_file = root / "good.safetensors"
            _save_safetensors(good_file, _make_tiny_state_dict(seed=82))
            with mock.patch.object(os.path, "commonpath", side_effect=ValueError("Paths don't have the same drive")):
                with self.assertRaises(ValueError):
                    up_mod.resolve_latent_upscale_model_path("good.safetensors", fp)

            # 4. Header-first zero-DoS & architecture rejection BEFORE safe_open is called!
            with mock.patch.object(safetensors, "safe_open", side_effect=AssertionError("safe_open must NOT be called")):
                # < 8 bytes
                p_short = root / "short.safetensors"
                p_short.write_bytes(b"\x01\x02\x03")
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_short), 24, torch.float32)

                # header_len == 0
                p_zero = root / "zero.safetensors"
                p_zero.write_bytes(struct.pack("<Q", 0))
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_zero), 24, torch.float32)

                # header_len > 64 MiB (DoS)
                p_dos = root / "dos.safetensors"
                p_dos.write_bytes(struct.pack("<Q", up_mod._MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}")
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_dos), 24, torch.float32)

                # 8 + header_len > st_size (truncated header past EOF)
                p_trunc_hdr = root / "trunc_hdr.safetensors"
                p_trunc_hdr.write_bytes(struct.pack("<Q", 1024) + b"{}")
                with self.assertRaisesRegex(ValueError, "exceeds file size"):
                    up_mod._load_cached_upscaler(str(p_trunc_hdr), 24, torch.float32)

                # non-JSON header
                p_badjson = root / "badjson.safetensors"
                raw = b"not valid json!"
                p_badjson.write_bytes(struct.pack("<Q", len(raw)) + raw)
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_badjson), 24, torch.float32)

                # Non-dict JSON header ([]) & non-dict tensor entry ({"a": 123}) & empty headers
                p_list_hdr = root / "list_hdr.safetensors"
                _write_raw_safetensors_header(p_list_hdr, [])
                with self.assertRaisesRegex(ValueError, "JSON object"):
                    up_mod._load_cached_upscaler(str(p_list_hdr), 24, torch.float32)

                p_bad_entry = root / "bad_entry.safetensors"
                _write_raw_safetensors_header(p_bad_entry, {"a": 123})
                with self.assertRaisesRegex(ValueError, "malformed safetensors tensor entry"):
                    up_mod._load_cached_upscaler(str(p_bad_entry), 24, torch.float32)

                for empty_tag, empty_hdr in (("empty_obj", {}), ("metadata_only", {"__metadata__": {"format": "pt"}})):
                    p_empty = root / f"{empty_tag}.safetensors"
                    _write_raw_safetensors_header(p_empty, empty_hdr)
                    with self.assertRaisesRegex(ValueError, "contains no tensors"):
                        up_mod._load_cached_upscaler(str(p_empty), 24, torch.float32)

                # Malformed shape entries (negative dim, string, bool, non-list)
                for idx, bad_shape in enumerate(([-1], ["2"], [True], 4, None)):
                    p_sh = root / f"bad_shape_{idx}.safetensors"
                    _write_raw_safetensors_header(
                        p_sh, {"a": {"dtype": "F32", "shape": bad_shape, "data_offsets": [0, 4]}}, b"\x00" * 4
                    )
                    with self.assertRaisesRegex(ValueError, "malformed tensor shape"):
                        up_mod._load_cached_upscaler(str(p_sh), 24, torch.float32)

                # Out-of-bounds, reversed, negative, non-2-tuple, and bool data_offsets
                for idx, bad_off in enumerate(([100, 50], [0, 999999], [-1, 4], [0, 4, 8], [False, 4], "0..4")):
                    p_off = root / f"bad_off_{idx}.safetensors"
                    _write_raw_safetensors_header(
                        p_off, {"a": {"dtype": "F32", "shape": [1], "data_offsets": bad_off}}, b"\x00" * 4
                    )
                    with self.assertRaisesRegex(ValueError, "invalid data_offsets"):
                        up_mod._load_cached_upscaler(str(p_off), 24, torch.float32)

                # Non-real-float dtypes (I32 / C64 / BOOL)
                for bad_dt in ("I32", "C64", "BOOL", "U8"):
                    p_dt = root / f"bad_{bad_dt}.safetensors"
                    _write_raw_safetensors_header(
                        p_dt, {"a": {"dtype": bad_dt, "shape": [1], "data_offsets": [0, 4]}}, b"\x00" * 4
                    )
                    with self.assertRaises(ValueError):
                        up_mod._load_cached_upscaler(str(p_dt), 24, torch.float32)

                # Valid full tiny header template to test exact architecture/shape/offset guards BEFORE safe_open
                tiny_sd = _make_tiny_state_dict(seed=83)
                p_valid_tpl = root / "valid_tpl.safetensors"
                _save_safetensors(p_valid_tpl, tiny_sd)
                base_hdr, base_payload = _read_raw_safetensors_parts(p_valid_tpl)

                # Full valid keys/shapes with reversed or out-of-bounds data_offsets on one tensor
                for off_tag, bad_pair in (("reversed", [8, 4]), ("oob", [0, len(base_payload) + 4])):
                    hdr_off = copy.deepcopy(base_hdr)
                    hdr_off["resizer.norm_out.bias"]["data_offsets"] = bad_pair
                    p_full_off = root / f"full_bad_off_{off_tag}.safetensors"
                    _write_raw_safetensors_header(p_full_off, hdr_off, base_payload)
                    with self.assertRaisesRegex(ValueError, "invalid data_offsets"):
                        up_mod._load_cached_upscaler(str(p_full_off), 24, torch.float32)

                # Invalid conv_in / conv_out shapes & invalid embed_in_dim (17, non-2D)
                for cfg_tag, mutate_hdr in (
                    ("conv_in_3d", lambda h: h["resizer.conv_in.weight"].__setitem__("shape", [8, 24, 3])),
                    ("conv_in_k5", lambda h: h["resizer.conv_in.weight"].__setitem__("shape", [8, 24, 5, 5])),
                    ("conv_out_ch", lambda h: h["resizer.conv_out.weight"].__setitem__("shape", [16, 8, 3, 3])),
                    ("embed_3d", lambda h: h["resizer.embed.linear.0.weight"].__setitem__("shape", [8, 18, 1])),
                    ("embed_in_17", lambda h: h["resizer.embed.linear.0.weight"].__setitem__("shape", [8, 17])),
                    ("even_tk4", lambda h: (
                        h["temporal_blocks.0.dwconv.weight"].__setitem__("shape", [8, 1, 4, 1, 1]),
                        h["temporal_blocks.1.dwconv.weight"].__setitem__("shape", [8, 1, 4, 1, 1]),
                    )),
                    ("tk_4d", lambda h: h["temporal_blocks.0.dwconv.weight"].__setitem__("shape", [8, 1, 3, 1])),
                    ("tk_missing_dw1", lambda h: h.pop("temporal_blocks.1.dwconv.weight")),
                ):
                    hdr_bad = copy.deepcopy(base_hdr)
                    mutate_hdr(hdr_bad)
                    p_cfg_bad = root / f"cfg_bad_{cfg_tag}.safetensors"
                    _write_raw_safetensors_header(p_cfg_bad, hdr_bad, base_payload)
                    with self.assertRaises(ValueError):
                        up_mod._load_cached_upscaler(str(p_cfg_bad), 24, torch.float32)

                # Non-contiguous in_blocks / out_blocks indices (0, 2 skipping 1) & empty in_blocks
                for blk_prefix in ("resizer.in_blocks", "resizer.out_blocks"):
                    hdr_gap = copy.deepcopy(base_hdr)
                    for k, v in list(base_hdr.items()):
                        if k.startswith(f"{blk_prefix}.0."):
                            hdr_gap[k.replace(f"{blk_prefix}.0.", f"{blk_prefix}.2.", 1)] = copy.deepcopy(v)
                    p_gap = root / f"gap_{blk_prefix.replace('.', '_')}.safetensors"
                    _write_raw_safetensors_header(p_gap, hdr_gap, base_payload)
                    with self.assertRaisesRegex(ValueError, "non-contiguous"):
                        up_mod._load_cached_upscaler(str(p_gap), 24, torch.float32)

                hdr_no_in = {k: v for k, v in copy.deepcopy(base_hdr).items() if not k.startswith("resizer.in_blocks.")}
                p_no_in = root / "empty_in_blocks.safetensors"
                _write_raw_safetensors_header(p_no_in, hdr_no_in, base_payload)
                with self.assertRaisesRegex(ValueError, "non-contiguous or empty"):
                    up_mod._load_cached_upscaler(str(p_no_in), 24, torch.float32)

                # Matching exact key set with wrong tensor shape (bad_shapes) rejected BEFORE safe_open
                hdr_bad_shape = copy.deepcopy(base_hdr)
                hdr_bad_shape["resizer.norm_out.bias"]["shape"] = [9]
                p_bad_shapes = root / "bad_shapes.safetensors"
                _write_raw_safetensors_header(p_bad_shapes, hdr_bad_shape, base_payload)
                with self.assertRaisesRegex(ValueError, "tensor shape mismatch"):
                    up_mod._load_cached_upscaler(str(p_bad_shapes), 24, torch.float32)

                # Mixed upscaler. + unprefixed keys
                keys = list(tiny_sd)
                mixed_sd = {("upscaler." + k if i == 0 else k): v for i, (k, v) in enumerate(tiny_sd.items())}
                p_mixed = root / "mixed.safetensors"
                _save_safetensors(p_mixed, mixed_sd)
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_mixed), 24, torch.float32)

                # Foreign LTX / 3D / missing 1 key / extra 1 key / wrong channel count (16ch)
                p_ltx = root / "ltx_foreign.safetensors"
                _save_safetensors(p_ltx, {"conv_in.weight": torch.zeros(128, 128, 3, 3), "up.0.weight": torch.zeros(4)})
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_ltx), 24, torch.float32)

                p_3d = root / "upscaler_3d.safetensors"
                _save_safetensors(p_3d, {"conv_in.weight": torch.zeros(64, 24, 3, 3, 3)})
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_3d), 24, torch.float32)

                miss_sd = dict(tiny_sd)
                miss_sd.pop(keys[-1])
                p_miss = root / "missing_key.safetensors"
                _save_safetensors(p_miss, miss_sd)
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_miss), 24, torch.float32)

                extra_sd = dict(tiny_sd, **{"extra.garbage.weight": torch.zeros(2)})
                p_extra = root / "extra_key.safetensors"
                _save_safetensors(p_extra, extra_sd)
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_extra), 24, torch.float32)

                p_16ch = root / "ch16.safetensors"
                _save_safetensors(p_16ch, _make_tiny_state_dict(in_channels=16, seed=84))
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_16ch), 24, torch.float32)

            # 5. SafetensorError / OSError wrapping, NaN weight tensor & NaN/Inf input latent -> ValueError; non-finite output -> RuntimeError
            up_mod.clear_upscaler_cache()
            with mock.patch.object(safetensors, "safe_open", side_effect=safetensors.SafetensorError("corrupt payload")):
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(good_file), 24, torch.float32)

            nan_sd = _make_tiny_state_dict(seed=85)
            nan_sd["resizer.conv_out.bias"][0] = float("nan")
            p_nanw = root / "nan_weight.safetensors"
            _save_safetensors(p_nanw, nan_sd)
            with self.assertRaises(ValueError):
                up_mod._load_cached_upscaler(str(p_nanw), 24, torch.float32)

            x_nan = torch.randn(1, 24, 2, 4, 6)
            x_nan[0, 0, 0, 0, 0] = float("nan")
            with self.assertRaises(ValueError):
                up_mod.upscale_video_latent(x_nan, 6, 9, str(good_file), sharpness=3)
            with self.assertRaises(ValueError):
                # Even at 1.0x identity, NaN input must be rejected!
                up_mod.upscale_video_latent(x_nan, 4, 6, str(good_file), sharpness=3)

            m_good = up_mod._load_cached_upscaler(str(good_file), 24, torch.float32)
            with mock.patch.object(m_good, "forward", return_value=torch.full((1, 24, 2, 6, 9), float("inf"))):
                with self.assertRaises(RuntimeError):
                    up_mod.upscale_video_latent(torch.randn(1, 24, 2, 4, 6), 6, 9, str(good_file), sharpness=3)

            # 6. Node-level negative controls: B=0, T=0, 1-part & 3-part NestedTensor, noise_mask, scale_by, method, sharpness
            px = env["latent_formats"].MiniMaxH3Video.spacial_downscale_ratio
            v_ok = torch.randn(1, 24, 2, 4, 6)
            a_ok = torch.randn(1, 32, 2, 208)
            s_ok = {"samples": env["nested_tensor"].NestedTensor((v_ok, a_ok))}

            for bad_samples in (
                {"samples": env["nested_tensor"].NestedTensor((torch.zeros(0, 24, 2, 4, 6), a_ok))},
                {"samples": env["nested_tensor"].NestedTensor((torch.zeros(1, 24, 0, 4, 6), a_ok))},
                {"samples": env["nested_tensor"].NestedTensor((v_ok,))},
                {"samples": env["nested_tensor"].NestedTensor((v_ok, a_ok, a_ok))},
                dict(s_ok, noise_mask=torch.ones(1, 1, 2, 4, 6)),
            ):
                with self.assertRaises(ValueError):
                    node.upscale(bad_samples, 1.5, "nearest-exact")

            # scale_by invalid values + rounding downscale (in_w=80, scale_by=1.0 -> round(80/32)*32=64 < 80) + > MAX_RESOLUTION
            for bad_sb in (0.5, 4.5, True, False, None, float("inf"), float("nan"), "1.5", 10**400):
                with self.assertRaises(ValueError):
                    node.upscale(s_ok, bad_sb, "nearest-exact")
            s_80 = {"samples": env["nested_tensor"].NestedTensor((torch.randn(1, 24, 2, 4, 80 // px), a_ok))}
            with self.assertRaises(ValueError):
                node.upscale(s_80, 1.0, "nearest-exact")
            max_res = env["nodes"].MAX_RESOLUTION
            s_big = {"samples": env["nested_tensor"].NestedTensor((torch.randn(1, 24, 1, 4, (max_res // 2) // px), a_ok))}
            with self.assertRaises(ValueError):
                node.upscale(s_big, 4.0, "nearest-exact")

            # Unconditional upscale_method & sharpness checks EVEN when upscale_model != "none" or 1.0x!
            with mock.patch.object(plugin, "_folder_paths", fp):
                with self.assertRaises(ValueError):
                    node.upscale(s_ok, 1.5, "lanczos", upscale_model="good.safetensors", sharpness=3)
                for bad_sh in (0, 7, -1, True, False, 3.0, "3", None):
                    with self.assertRaises(ValueError):
                        node.upscale(s_ok, 1.5, "nearest-exact", upscale_model="none", sharpness=bad_sh)
                    with self.assertRaises(ValueError):
                        node.upscale(s_ok, 1.0, "nearest-exact", target_width=96, target_height=64, upscale_model="good.safetensors", sharpness=bad_sh)

            # 7. _get_minimax_norm_stats guards: wrong length, NaN, std <= 0
            with mock.patch.object(env["minimax_vae"], "LATENTS_MEAN", [0.0] * 16):
                with self.assertRaises(ValueError):
                    up_mod._get_minimax_norm_stats(24, torch.device("cpu"), torch.float32)
            bad_mean = list(env["minimax_vae"].LATENTS_MEAN)
            bad_mean[0] = float("nan")
            with mock.patch.object(env["minimax_vae"], "LATENTS_MEAN", bad_mean):
                with self.assertRaises(ValueError):
                    up_mod._get_minimax_norm_stats(24, torch.device("cpu"), torch.float32)
            for bad_sval in (0.0, -1.0, float("inf")):
                bad_std = list(env["minimax_vae"].LATENTS_STD)
                bad_std[3] = bad_sval
                with mock.patch.object(env["minimax_vae"], "LATENTS_STD", bad_std):
                    with self.assertRaises(ValueError):
                        up_mod._get_minimax_norm_stats(24, torch.device("cpu"), torch.float32)

    def test_direct_upscale_video_latent_entry_guards(self):
        _get_comfy_env()
        x_ok = torch.randn(1, 24, 2, 4, 6, dtype=torch.float32)
        x_1x1 = torch.randn(1, 24, 1, 1, 1, dtype=torch.float32)

        with mock.patch.object(
            up_mod, "_load_cached_upscaler", side_effect=AssertionError("entry guard must fail before model load")
        ):
            # Non-Tensor and non-5D inputs
            for bad_v in (
                None,
                [[[[[0.0]]]]],
                "not_a_tensor",
                torch.randn(1, 24, 4, 6),
                torch.randn(1, 1, 24, 2, 4, 6),
                torch.randn(24),
            ):
                with self.subTest(bad_video=type(bad_v).__name__):
                    with self.assertRaises(ValueError):
                        up_mod.upscale_video_latent(bad_v, 6, 9, "unused.safetensors", sharpness=3)

            # Non-floating dtypes (tested at both upscale and 1.0x identity target)
            for dt in (torch.int32, torch.bool, torch.uint8):
                v_dt = torch.zeros(1, 24, 2, 4, 6, dtype=dt)
                for th, tw in ((6, 9), (4, 6)):
                    with self.subTest(dtype=dt, target=(th, tw)):
                        with self.assertRaises(ValueError):
                            up_mod.upscale_video_latent(v_dt, th, tw, "unused.safetensors", sharpness=3)

            # Zero dimensions on every axis (B=0, C=0, T=0, H=0, W=0)
            for zero_shape in (
                (0, 24, 2, 4, 6),
                (1, 0, 2, 4, 6),
                (1, 24, 0, 4, 6),
                (1, 24, 2, 0, 6),
                (1, 24, 2, 4, 0),
            ):
                with self.subTest(zero_shape=zero_shape):
                    with self.assertRaises(ValueError):
                        up_mod.upscale_video_latent(
                            torch.zeros(zero_shape, dtype=torch.float32), 4, 6, "unused.safetensors", sharpness=3
                        )

            # Invalid target_h / target_w (including bool on 1x1 and float matching in_h/in_w)
            for bad_t in (True, False, 0, -1, 4.0, 6.0, "6", None):
                with self.subTest(bad_target=bad_t):
                    with self.assertRaises(ValueError):
                        up_mod.upscale_video_latent(x_ok, bad_t, 6, "unused.safetensors", sharpness=3)
                    with self.assertRaises(ValueError):
                        up_mod.upscale_video_latent(x_ok, 4, bad_t, "unused.safetensors", sharpness=3)
            with self.assertRaises(ValueError):
                up_mod.upscale_video_latent(x_1x1, True, 1, "unused.safetensors", sharpness=3)
            with self.assertRaises(ValueError):
                up_mod.upscale_video_latent(x_1x1, 1, True, "unused.safetensors", sharpness=3)

            # Invalid sharpness (including at 1.0x identity target)
            for bad_s in (0, 7, -1, True, False, 3.0, "3", None):
                for th, tw in ((6, 9), (4, 6)):
                    with self.subTest(bad_sharpness=bad_s, target=(th, tw)):
                        with self.assertRaises(ValueError):
                            up_mod.upscale_video_latent(x_ok, th, tw, "unused.safetensors", sharpness=bad_s)


class TestDegradedImport(unittest.TestCase):
    # U11 (upscaler & __init__ degraded import)
    def test_import_safe_without_comfy_or_torch(self):
        child_code = (
            "import importlib.util, sys\n"
            "for k in ('torch', 'comfy', 'comfy.model_management', 'comfy.supported_models'):\n"
            "    sys.modules[k] = None\n"
            f"spec_up = importlib.util.spec_from_file_location('qf_up_pure', {str(MODULE_PATH)!r})\n"
            "mod_up = importlib.util.module_from_spec(spec_up)\n"
            "spec_up.loader.exec_module(mod_up)\n"
            "assert mod_up.validate_sharpness(3) == 3\n"
            "assert mod_up.validate_upscale_model_name('ok.safetensors') == ('ok.safetensors',)\n"
            "assert mod_up.latent_upscale_model_choices(None) == ['none']\n"
            f"spec_init = importlib.util.spec_from_file_location('qf_deg_init', {str(INIT_PATH)!r}, "
            f"submodule_search_locations=[{str(PLUGIN_ROOT)!r}])\n"
            "mod_init = importlib.util.module_from_spec(spec_init)\n"
            "sys.modules['qf_deg_init'] = mod_init\n"
            "spec_init.loader.exec_module(mod_init)\n"
            "assert mod_init._IMPORT_OK is False\n"
            "assert mod_init.NODE_CLASS_MAPPINGS == {}\n"
            "assert mod_init.NODE_DISPLAY_NAME_MAPPINGS == {}\n"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")


class TestMutations(unittest.TestCase):
    def _exec_mutated(self, mutator_fn):
        orig_src = MODULE_PATH.read_text(encoding="utf-8")
        mut_src = mutator_fn(orig_src)
        self.assertNotEqual(mut_src, orig_src, "mutation did not change source")
        mod = types.ModuleType("qf_h3_latent_upscaler_mutated")
        mod.__file__ = str(MODULE_PATH)
        exec(compile(mut_src, str(MODULE_PATH), "exec"), mod.__dict__)
        return mod

    # M01
    def test_mutation_embedding_phase_and_tier_offset_caught(self):
        # Multiply phase by pi -> U01 fails
        m_pi = self._exec_mutated(
            lambda s: s.replace(
                "phase_h = scale_h.unsqueeze(1) * freqs.unsqueeze(0)",
                "phase_h = scale_h.unsqueeze(1) * freqs.unsqueeze(0) * math.pi",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_pi):
            with self.assertRaises(AssertionError):
                TestArchitectureAndMath("test_exact_262_keys_param_count_and_forward_parity").debug()

        # Drop t = t - 1.0 -> U01 fails
        m_tier = self._exec_mutated(lambda s: s.replace("t = t - 1.0", "t = t", 1))
        with mock.patch.object(sys.modules[__name__], "up_mod", m_tier):
            with self.assertRaises(AssertionError):
                TestArchitectureAndMath("test_exact_262_keys_param_count_and_forward_parity").debug()

    # M02
    def test_mutation_header_first_and_strict_load_caught(self):
        # Skip header-first check (call safe_open before _read_safetensors_header) -> U09 catches safe_open spy!
        m_no_hdr = self._exec_mutated(
            lambda s: s.replace(
                "header_meta = _read_safetensors_header(real_path)",
                "safetensors.safe_open(real_path, framework='pt', device='cpu'); header_meta = _read_safetensors_header(real_path)",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_no_hdr):
            with self.assertRaises(AssertionError):
                TestNegativeSecurityAndFailClosed("test_all_security_header_arch_and_input_guards_fail_closed").debug()

        # Downgrade strict=True -> strict=False AND skip missing/unexpected key check in header detector -> U09 fails
        m_nostrict = self._exec_mutated(
            lambda s: s.replace("if missing or unexpected:", "if False:", 1)
            .replace(
                "bad_shapes = [(k, shapes[k], expected[k]) for k in expected if shapes[k] != expected[k]]",
                "bad_shapes = [(k, shapes[k], expected[k]) for k in expected if k in shapes and shapes[k] != expected[k]]",
                1,
            )
            .replace(
                "model.load_state_dict(sd, strict=True, assign=True)",
                "model.load_state_dict(sd, strict=False, assign=True)",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_nostrict):
            with self.assertRaises((AssertionError, KeyError)):
                TestNegativeSecurityAndFailClosed("test_all_security_header_arch_and_input_guards_fail_closed").debug()

        # Disabling bad_shapes, data_offsets (reversed/OOB), or 8 + header_len > st_size guards -> U09 fails
        for label, old, new in (
            ("drop_bad_shapes", "if bad_shapes:", "if False:"),
            ("drop_reversed_offsets", "or offsets[1] < offsets[0]", "or False"),
            ("drop_oob_offsets", "or 8 + header_len + offsets[1] > st_size", "or False"),
            ("drop_header_exceeds_eof", "if 8 + header_len > st_size:", "if False:"),
        ):
            with self.subTest(mutation=label):
                m_hdr = self._exec_mutated(lambda s, o=old, n=new: s.replace(o, n, 1))
                with mock.patch.object(sys.modules[__name__], "up_mod", m_hdr):
                    with self.assertRaises(AssertionError):
                        TestNegativeSecurityAndFailClosed("test_all_security_header_arch_and_input_guards_fail_closed").debug()

    # M03
    def test_mutation_chunk_overlap_and_cache_dtype_key_caught(self):
        # Shrink temporal_overlap to tk // 2 -> U04 chunk parity / overlap check fails
        m_ov = self._exec_mutated(lambda s: s.replace("return radius * n_temporal", "return radius", 1))
        with mock.patch.object(sys.modules[__name__], "up_mod", m_ov):
            with self.assertRaises(AssertionError):
                TestChunkingAndMemory("test_temporal_chunking_exact_boundary_remainder_and_batch2").debug()

        # Drop compute_dtype from cache_key -> U06 fp16->fp32 precision isolation fails
        m_ck = self._exec_mutated(
            lambda s: s.replace(
                "cache_key = (real_path, int(st.st_mtime_ns), int(st.st_size), compute_dtype)",
                "cache_key = (real_path, int(st.st_mtime_ns), int(st.st_size))",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_ck):
            with self.assertRaises(AssertionError):
                TestChunkingAndMemory("test_cache_dtype_key_vram_estimate_and_finally_offload").debug()

        # Drop cache-hit expected_in_channels guard -> U06 fails
        m_ch = self._exec_mutated(
            lambda s: s.replace(
                "if expected_in_channels is not None and model_in_ch != expected_in_channels:",
                "if False:",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_ch):
            with self.assertRaises(AssertionError):
                TestChunkingAndMemory("test_cache_dtype_key_vram_estimate_and_finally_offload").debug()

    def test_mutation_node_neural_dispatch_spatial_resizer_and_entry_guards_caught(self):
        # (a) Mutate __init__.py neural dispatch -> common_upscale -> U07 effective-value test MUST fail RED
        env = _get_comfy_env()
        plugin = env["plugin"]
        cls = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]
        init_src = INIT_PATH.read_text(encoding="utf-8")
        def_start = init_src.index(
            "        def upscale(self, samples, scale_by, upscale_method, target_width=None, target_height=None, upscale_model=qfh3up.UPSCALE_MODEL_NONE, sharpness=qfh3up.SHARPNESS_DEFAULT):"
        )
        def_end = init_src.index("            return (out, out_w, out_h)", def_start) + len(
            "            return (out, out_w, out_h)"
        )
        upscale_src = textwrap.dedent(init_src[def_start:def_end])
        target_call = "video = qfh3up.upscale_video_latent(video, out_h // px, out_w // px, model_path, sharpness=sharp)"
        self.assertIn(target_call, upscale_src)
        mut_upscale_src = upscale_src.replace(
            target_call,
            'video = comfy.utils.common_upscale(video, out_w // px, out_h // px, upscale_method, "disabled")',
            1,
        )
        locs = {}
        exec(compile(mut_upscale_src, str(INIT_PATH), "exec"), plugin.__dict__, locs)
        with mock.patch.object(cls, "upscale", locs["upscale"]):
            with self.assertRaises(AssertionError):
                TestH3LatentUpscaleNode("test_node_neural_fallback_direct_identity_and_downscale_guards").debug()

        # (a2) M14 mutation: classic interpolation branch wrongly sets qf_neural_upscaled=True -> MUST fail RED
        pop_line = 'out.pop("qf_neural_upscaled", None)'
        self.assertIn(pop_line, upscale_src)
        mut_m14_src = upscale_src.replace(pop_line, 'out["qf_neural_upscaled"] = True', 1)
        locs_m14 = {}
        exec(compile(mut_m14_src, str(INIT_PATH), "exec"), plugin.__dict__, locs_m14)
        with mock.patch.object(cls, "upscale", locs_m14["upscale"]):
            with self.assertRaises(AssertionError):
                TestH3LatentUpscaleNode("test_node_neural_fallback_direct_identity_and_downscale_guards").debug()

        # (b) Corrupt LatentResizer.forward -> temporal_every=0 parity test MUST fail RED
        m_lr = self._exec_mutated(
            lambda s: s.replace(
                "return self.conv_out(F.silu(self.norm_out(h)))",
                "return self.conv_out(self.norm_out(h))",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_lr):
            with self.assertRaises(AssertionError):
                TestArchitectureAndMath("test_spatial_only_temporal_every_zero_and_latent_resizer_forward").debug()

        # (c) Drop direct upscale_video_latent entry guards -> entry-guard test MUST fail RED
        for label, old, new, exc_types in (
            (
                "drop_ndim5_guard",
                "if not isinstance(video, torch.Tensor) or video.ndim != 5:",
                "if False:",
                (AssertionError, AttributeError),
            ),
            (
                "drop_floating_guard",
                "if not video.is_floating_point():",
                "if False:",
                AssertionError,
            ),
            (
                "drop_positive_dim_guard",
                "if b <= 0 or c <= 0 or t <= 0 or in_h <= 0 or in_w <= 0:",
                "if False:",
                AssertionError,
            ),
            (
                "drop_target_hw_guard",
                "if isinstance(val, bool) or not isinstance(val, int) or val <= 0:",
                "if False:",
                AssertionError,
            ),
            (
                "drop_sharpness_guard",
                "sharp = validate_sharpness(sharpness)",
                "sharp = sharpness",
                AssertionError,
            ),
        ):
            with self.subTest(mutation=label):
                m_eg = self._exec_mutated(lambda s, o=old, n=new: s.replace(o, n, 1))
                with mock.patch.object(sys.modules[__name__], "up_mod", m_eg):
                    with self.assertRaises(exc_types):
                        TestNegativeSecurityAndFailClosed("test_direct_upscale_video_latent_entry_guards").debug()

    # M04
    def test_mutation_fail_closed_security_and_offload_guards_caught(self):
        # (a) Drop finally offload -> U06 fails
        m_no_offload = self._exec_mutated(
            lambda s: s.replace(
                '        if is_accel:\n            model.to("cpu")\n            mm.soft_empty_cache()',
                "        pass",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_no_offload):
            with self.assertRaises(AssertionError):
                TestChunkingAndMemory("test_cache_dtype_key_vram_estimate_and_finally_offload").debug()

        # (b) Drop empty-stem guard, symlink containment guard, drive-prefix guard, and dtype allowlist -> U09 fails for each
        for label, old, new in (
            ("drop_empty_stem", "if not stem or not stem.strip():", "if False:"),
            ("drop_symlink_containment", "if not contained:", "if False:"),
            ("drop_drive_prefix", "if _DRIVE_PREFIX_RE.match(model_name):", "if False:"),
        ):
            with self.subTest(mutation=label):
                m_bad = self._exec_mutated(lambda s, o=old, n=new: s.replace(o, n, 1))
                with mock.patch.object(sys.modules[__name__], "up_mod", m_bad):
                    with self.assertRaises((AssertionError, FileNotFoundError)):
                        TestNegativeSecurityAndFailClosed("test_all_security_header_arch_and_input_guards_fail_closed").debug()

        with self.subTest(mutation="drop_dtype_allowlist"):
            m_dt = self._exec_mutated(
                lambda s: s.replace(
                    "if not isinstance(dtype, str) or dtype not in _ALLOWED_SAFETENSORS_DTYPES:",
                    "if False:",
                    1,
                ).replace(
                    "if dtype not in _ALLOWED_SAFETENSORS_DTYPES:",
                    "if False:",
                    1,
                )
            )
            with tempfile.TemporaryDirectory() as tmp:
                p_dt = Path(tmp) / "i32.safetensors"
                _write_raw_safetensors_header(
                    p_dt, {"a": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}}, b"\x00" * 4
                )
                # Without dtype allowlist, _read_safetensors_header accepts I32 (real code rejects with ValueError)
                with self.assertRaises(ValueError):
                    up_mod._read_safetensors_header(str(p_dt))
                got_meta = m_dt._read_safetensors_header(str(p_dt))
                self.assertEqual(got_meta["a"], ("I32", (1,)))

        # (c) Missing file silently falling back to common_upscale -> U09 fails
        m_silent = self._exec_mutated(
            lambda s: s.replace(
                '    raise FileNotFoundError(',
                '    return None  # silent fallback\n    raise FileNotFoundError(',
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_silent):
            with self.assertRaises(AssertionError):
                TestNegativeSecurityAndFailClosed("test_all_security_header_arch_and_input_guards_fail_closed").debug()

        # (d) Drop direct upscale_video_latent downscale guard -> U07 fails
        m_nodown = self._exec_mutated(
            lambda s: s.replace("if target_h < in_h or target_w < in_w:", "if False:", 1)
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_nodown):
            with self.assertRaises(AssertionError):
                TestH3LatentUpscaleNode("test_node_neural_fallback_direct_identity_and_downscale_guards").debug()

        # (e) Dropping VALIDATE_INPUTS on QuantFuncH3LatentUpscale -> U08 fails
        env = _get_comfy_env()
        cls = env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]
        orig_vi = cls.VALIDATE_INPUTS
        try:
            delattr(cls, "VALIDATE_INPUTS")
            with self.assertRaises((AssertionError, AttributeError)):
                TestH3LatentUpscaleNode("test_comfy_validate_prompt_multiroot_wildcard_choices_and_console_safe").debug()
        finally:
            cls.VALIDATE_INPUTS = orig_vi


if __name__ == "__main__":
    unittest.main()
