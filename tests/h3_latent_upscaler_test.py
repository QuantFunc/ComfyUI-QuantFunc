#!/usr/bin/env python3
"""Unit, ComfyUI integration, security/fail-closed, degraded-import, and mutation tests
for qf_h3_latent_upscaler.py and QuantFuncH3LatentUpscale.

Covers Design Rev 2.1 §4 U01-U09, U11 (degraded import), and M01-M04.
100% CPU-only using tiny synthetic safetensors fixtures (zero GPU, zero SKIP).

Run:
  CUDA_VISIBLE_DEVICES="" COMFY_ROOT=/path/to/ComfyUI python3 tests/h3_latent_upscaler_test.py -v
"""

import asyncio
import copy
import importlib.util
import inspect
import json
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
MODULE_PATH = PLUGIN_ROOT / "qf_internal" / "vsr" / "h3_upscaler.py"
INIT_PATH = PLUGIN_ROOT / "__init__.py"

sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402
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


def _make_tiny_3d_state_dict(
    *,
    in_channels=24,
    channels=8,
    in_blocks=1,
    out_blocks=1,
    embed_dim=8,
    temporal_every=2,
    temporal_kernel=5,
    dtype=torch.float32,
    prefix="",
    seed=2345,
):
    gen = torch.Generator().manual_seed(seed)
    cls = up_mod.LatentResizer3D
    model = cls(
        in_channels=in_channels,
        in_blocks=in_blocks,
        out_blocks=out_blocks,
        channels=channels,
        embed_dim=embed_dim,
        temporal_every=temporal_every,
        temporal_kernel=temporal_kernel,
    )
    sd = {}
    with torch.no_grad():
        for k, p in model.state_dict().items():
            t = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.08
            if k.endswith(".weight") and p.ndim == 1:
                t = 1.0 + t * 0.1
            sd[prefix + k] = t.to(dtype=dtype)
    return sd


def _reference_forward_3d(sd, x, target_hw, *, scale=None):
    """Independent reference implementation of 3D LatentResizer3D single-segment forward equations."""
    b, _c, t, h_in, w_in = x.shape
    h_out, w_out = target_hw
    scale_val = float(scale) if scale is not None else max(h_out / float(h_in), w_out / float(w_in))
    emb = torch.tensor([[scale_val - 1.0]], dtype=torch.float32, device=x.device)
    emb = F.linear(emb, sd["embed.0.weight"], sd["embed.0.bias"])
    emb = F.silu(emb)
    emb = F.linear(emb, sd["embed.2.weight"], sd["embed.2.bias"])
    emb_b = emb.expand(b, -1)

    def gn(inp, w, bias):
        ch = inp.shape[1]
        g = 32 if (ch >= 32 and ch % 32 == 0) else ch
        return F.group_norm(inp.float(), g, w.float(), bias.float()).to(dtype=inp.dtype)

    def run_blocks(h_cur, prefix):
        idx = 0
        while True:
            if f"{prefix}.{idx}.in_layers.0.weight" in sd:
                h = gn(h_cur, sd[f"{prefix}.{idx}.in_layers.0.weight"], sd[f"{prefix}.{idx}.in_layers.0.bias"])
                h = F.silu(h)
                h = F.conv3d(
                    h,
                    sd[f"{prefix}.{idx}.in_layers.2.weight"],
                    sd[f"{prefix}.{idx}.in_layers.2.bias"],
                    padding=1,
                )
                eo = F.linear(
                    F.silu(emb_b),
                    sd[f"{prefix}.{idx}.emb_layers.1.weight"],
                    sd[f"{prefix}.{idx}.emb_layers.1.bias"],
                )
                sc, shf = torch.chunk(eo[:, :, None, None, None], 2, dim=1)
                h = gn(h, sd[f"{prefix}.{idx}.out_norm.weight"], sd[f"{prefix}.{idx}.out_norm.bias"]) * (1 + sc) + shf
                h = F.silu(h)
                h = F.conv3d(
                    h,
                    sd[f"{prefix}.{idx}.out_layers.2.weight"],
                    sd[f"{prefix}.{idx}.out_layers.2.bias"],
                    padding=1,
                )
                h_cur = h_cur + h
                idx += 1
            elif f"{prefix}.{idx}.dwconv.weight" in sd:
                hn = F.silu(gn(h_cur, sd[f"{prefix}.{idx}.norm.weight"], sd[f"{prefix}.{idx}.norm.bias"]))
                dw = sd[f"{prefix}.{idx}.dwconv.weight"]
                db = sd[f"{prefix}.{idx}.dwconv.bias"]
                tk = dw.shape[2]
                hn = F.conv3d(hn, dw, db, padding=(tk // 2, 0, 0), groups=h_cur.shape[1])
                hn = F.conv3d(hn, sd[f"{prefix}.{idx}.pwconv.weight"], sd[f"{prefix}.{idx}.pwconv.bias"])
                h_cur = h_cur + hn
                idx += 1
            else:
                break
        return h_cur

    h = F.conv3d(x, sd["conv_in.weight"], sd["conv_in.bias"], padding=1)
    h = run_blocks(h, "in_blocks")
    h = F.interpolate(h, size=(t, h_out, w_out), mode="trilinear", align_corners=False)
    h = run_blocks(h, "out_blocks")
    h = F.silu(gn(h, sd["norm_out.weight"], sd["norm_out.bias"]))
    return F.conv3d(h, sd["conv_out.weight"], sd["conv_out.bias"], padding=1)


def _reference_chunked_3d(model, x, target_hw, chunk_frames, *, linear_blend=True):
    """Independent reference for 3D overlap linear-blend chunking (or hard overwrite when linear_blend=False)."""
    b, c, t, h_in, w_in = x.shape
    h_out, w_out = target_hw
    scale_val = max(h_out / float(h_in), w_out / float(w_in))
    overlap = model.temporal_overlap()
    x_padded = F.pad(x, (0, 0, 0, 0, overlap, overlap), mode="replicate")
    out_full = torch.zeros((b, c, t, h_out, w_out), device=x.device, dtype=torch.float32)
    weight_full = torch.zeros((1, 1, t, 1, 1), device=x.device, dtype=torch.float32)

    start = 0
    while start < t:
        seg_start = start
        seg_end = min(t, start + chunk_frames)
        if linear_blend:
            out_start = max(0, seg_start - overlap)
            out_end = min(t, seg_end + overlap)
        else:
            out_start = seg_start
            out_end = seg_end
        lo = out_start
        hi = out_end + 2 * overlap
        seg = x_padded[:, :, lo:hi].contiguous()
        seg_out = model._forward_seg(seg, scale_val, (hi - lo, h_out, w_out))
        n_valid = out_end - out_start
        valid_out = seg_out[:, :, overlap : overlap + n_valid]

        weight = torch.ones(n_valid, device=x.device, dtype=torch.float32)
        if linear_blend:
            if seg_start > out_start:
                bl = seg_start - out_start
                weight[:bl] = torch.arange(1, bl + 1, device=x.device, dtype=torch.float32) / (bl + 1)
            if out_end > seg_end:
                bl = out_end - seg_end
                weight[-bl:] = torch.arange(bl, 0, -1, device=x.device, dtype=torch.float32) / (bl + 1)
        w = weight.view(1, 1, n_valid, 1, 1)
        out_full[:, :, out_start:out_end] += valid_out.float() * w
        weight_full[:, :, out_start:out_end] += w
        start += chunk_frames

    return (out_full / weight_full.clamp(min=1e-8)).to(dtype=x.dtype)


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
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

    def tearDown(self):
        up_mod.clear_upscaler_cache()
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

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

    # C09 (3D architecture auto-detection, exact keys, parity, prefix, FP8, and node integration)
    def test_3d_latent_resizer_autodetect_exact_keys_and_forward_parity(self):
        env = _get_comfy_env()
        plugin = env["plugin"]

        # Full official 3D 512ch 12+12 k=5 shape passes structural anti-DoS limits and exact key validation
        with torch.device("meta"):
            full_3d = up_mod.LatentResizer3D(
                in_channels=24,
                in_blocks=12,
                out_blocks=12,
                channels=512,
                embed_dim=64,
                temporal_every=2,
                temporal_kernel=5,
            )
        full_3d_sd = full_3d.state_dict()
        self.assertEqual(len(full_3d_sd), 322)
        self.assertEqual(full_3d.norm_out.num_groups, 32)
        self.assertEqual(full_3d.temporal_overlap(), 5)

        header_3d = {k: ("F16", tuple(v.shape)) for k, v in full_3d_sd.items()}
        cfg_3d, strip_prefix, expected_3d = up_mod._detect_arch_from_header(header_3d, expected_in_channels=24)
        self.assertEqual(strip_prefix, "")
        self.assertEqual(cfg_3d["arch"], "3d")
        self.assertEqual(
            (
                cfg_3d["in_channels"],
                cfg_3d["channels"],
                cfg_3d["in_blocks"],
                cfg_3d["out_blocks"],
                cfg_3d["embed_dim"],
                cfg_3d["temporal_every"],
                cfg_3d["temporal_kernel"],
            ),
            (24, 512, 12, 12, 64, 2, 5),
        )
        self.assertEqual(set(expected_3d), set(full_3d_sd))
        for k, shape in expected_3d.items():
            self.assertEqual(tuple(full_3d_sd[k].shape), shape)

        # Tiny synthetic 3D checkpoints (temporal k=5, spatial-only temporal_every=0, upscaler.* prefix, FP8)
        with tempfile.TemporaryDirectory() as tmp:
            sd_3d = _make_tiny_3d_state_dict(
                in_channels=24,
                channels=8,
                in_blocks=2,
                out_blocks=2,
                embed_dim=8,
                temporal_every=2,
                temporal_kernel=5,
                seed=201,
            )
            sd_3d_sp = _make_tiny_3d_state_dict(
                in_channels=24,
                channels=8,
                in_blocks=1,
                out_blocks=1,
                embed_dim=8,
                temporal_every=0,
                temporal_kernel=1,
                seed=202,
            )
            p_3d = Path(tmp) / "tiny_3d.safetensors"
            p_3d_pref = Path(tmp) / "tiny_3d_pref.safetensors"
            p_3d_sp = Path(tmp) / "tiny_3d_spatial.safetensors"
            _save_safetensors(p_3d, sd_3d)
            _save_safetensors(p_3d_pref, {"upscaler." + k: v for k, v in sd_3d.items()})
            _save_safetensors(p_3d_sp, sd_3d_sp)

            model_3d = up_mod._load_cached_upscaler(str(p_3d), expected_in_channels=24, compute_dtype=torch.float32)
            self.assertIsInstance(model_3d, up_mod.LatentResizer3D)
            self.assertEqual(model_3d.temporal_overlap(), 5)

            # Cache-hit channel mismatch guard on 3D model
            with self.assertRaisesRegex(ValueError, "cached model expects 24 channels"):
                up_mod._load_cached_upscaler(str(p_3d), expected_in_channels=16, compute_dtype=torch.float32)

            # Forward parity vs independent _reference_forward_3d on B=1/T=1 and B=2/T=4 (isotropic & anisotropic)
            for b, t, target_hw in ((1, 1, (6, 9)), (2, 4, (7, 11))):
                with self.subTest(b=b, t=t, target_hw=target_hw):
                    gen = torch.Generator().manual_seed(300 + b * 10 + t)
                    x = torch.randn((b, 24, t, 4, 6), generator=gen, dtype=torch.float32)
                    with torch.no_grad():
                        got = model_3d(x, target_hw=target_hw, enable_chunking=False)
                        ref = _reference_forward_3d(sd_3d, x, target_hw)
                    self.assertEqual(tuple(got.shape), (b, 24, t, target_hw[0], target_hw[1]))
                    self.assertTrue(bool(torch.isfinite(got).all()))
                    self.assertLess(float((got - ref).abs().max().item()), 1e-5)

            # Direct LatentResizer3D.forward branches: target_size, scale-only, no-args passthrough, identity
            x_br = torch.randn(1, 24, 2, 4, 6, dtype=torch.float32)
            with torch.no_grad():
                y_hw = model_3d(x_br, target_hw=(6, 9), enable_chunking=False)
                y_sz = model_3d(x_br, target_size=(2, 6, 9), enable_chunking=False)
                y_sc = model_3d(x_br, scale=1.5, enable_chunking=False)
                y_noop = model_3d(x_br)
                y_id = model_3d(x_br, target_hw=(4, 6))
            self.assertLess(float((y_sz - y_hw).abs().max().item()), 1e-6)
            self.assertLess(float((y_sc - y_hw).abs().max().item()), 1e-6)
            self.assertIs(y_noop, x_br)
            self.assertIs(y_id, x_br)

            # Spatial-only 3D parity
            model_3d_sp = up_mod._load_cached_upscaler(str(p_3d_sp), expected_in_channels=24, compute_dtype=torch.float32)
            with torch.no_grad():
                got_sp = model_3d_sp(x_br, target_hw=(6, 9), enable_chunking=False)
                ref_sp = _reference_forward_3d(sd_3d_sp, x_br, (6, 9))
            self.assertLess(float((got_sp - ref_sp).abs().max().item()), 1e-5)

            # End-to-end upscale_video_latent with 3D: sharpness=1 emits no warning; sharpness=3 logs tier_dim=0 and matches
            x_e2e = torch.randn(1, 24, 3, 4, 6, dtype=torch.float32)
            with self.assertNoLogs(up_mod._log, level="WARNING"):
                y_3d_s1 = up_mod.upscale_video_latent(x_e2e, 6, 9, str(p_3d), sharpness=1)
            with self.assertLogs(up_mod._log, level="WARNING") as cm:
                y_3d_s3 = up_mod.upscale_video_latent(x_e2e, 6, 9, str(p_3d), sharpness=3)
            self.assertEqual(len(cm.output), 1)
            self.assertIn("tier_dim=0", cm.output[0])
            self.assertTrue(torch.equal(y_3d_s1, y_3d_s3))

            # upscaler.* prefix bit-exact parity for 3D
            y_3d_pref = up_mod.upscale_video_latent(x_e2e, 6, 9, str(p_3d_pref), sharpness=1)
            self.assertTrue(torch.equal(y_3d_s1, y_3d_pref))

            # FP8 3D checkpoint loading into float32
            fp8_dt = getattr(torch, "float8_e4m3fn", None)
            self.assertIsNotNone(fp8_dt)
            p_3d_fp8 = Path(tmp) / "tiny_3d_fp8.safetensors"
            _save_safetensors(p_3d_fp8, {k: v.to(fp8_dt) for k, v in sd_3d.items()})
            y_3d_fp8 = up_mod.upscale_video_latent(x_e2e, 6, 9, str(p_3d_fp8), sharpness=1)
            self.assertEqual(tuple(y_3d_fp8.shape), (1, 24, 3, 6, 9))
            self.assertTrue(bool(torch.isfinite(y_3d_fp8).all()))

            # ComfyUI QuantFuncH3LatentUpscale node end-to-end with 3D checkpoint
            node = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]()
            px = env["latent_formats"].MiniMaxH3Video.spacial_downscale_ratio
            video = torch.randn(1, 24, 2, 64 // px, 96 // px)
            audio = torch.randn(1, 32, 2, 208)
            samples = {"samples": env["nested_tensor"].NestedTensor((video, audio))}
            fake_fp = types.SimpleNamespace(
                get_folder_paths=lambda k: [str(tmp)] if k == up_mod.LATENT_UPSCALE_FOLDER else [],
                get_filename_list=lambda k: ["tiny_3d.safetensors"] if k == up_mod.LATENT_UPSCALE_FOLDER else [],
                get_full_path=lambda k, n: str(p_3d) if (k == up_mod.LATENT_UPSCALE_FOLDER and n == "tiny_3d.safetensors") else None,
            )
            with mock.patch.object(plugin, "_folder_paths", fake_fp):
                out_node, wn, hn = node.upscale(
                    samples, 1.5, "nearest-exact", target_width=160, target_height=96, upscale_model="tiny_3d.safetensors"
                )
            self.assertIs(out_node.get("qf_neural_upscaled"), True)
            self.assertEqual((wn, hn), (160, 96))
            v_node, a_node = out_node["samples"].unbind()
            self.assertTrue(torch.equal(a_node, audio))
            ref_node = up_mod.upscale_video_latent(video, 96 // px, 160 // px, str(p_3d), sharpness=1)
            self.assertLess(float((v_node - ref_node).abs().max().item()), 1e-6)


class TestChunkingAndMemory(unittest.TestCase):
    def setUp(self):
        up_mod.clear_upscaler_cache()
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

    def tearDown(self):
        up_mod.clear_upscaler_cache()
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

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

            # auto selects bfloat16 on SM80+ CUDA and float32 on SM75 CUDA even when should_use_fp16=True
            fake_mm = types.SimpleNamespace(should_use_fp16=lambda dev: False)
            fake_mm_fp16 = types.SimpleNamespace(should_use_fp16=lambda dev: True)
            with mock.patch.object(up_mod, "_cuda_device_supports_native_bf16", return_value=True):
                self.assertEqual(up_mod._resolve_compute_dtype(types.SimpleNamespace(type="cuda"), fake_mm), torch.bfloat16)
                self.assertEqual(up_mod._resolve_compute_dtype(types.SimpleNamespace(type="cuda"), fake_mm_fp16), torch.bfloat16)
            with mock.patch.object(up_mod, "_cuda_device_supports_native_bf16", return_value=False):
                self.assertEqual(up_mod._resolve_compute_dtype(types.SimpleNamespace(type="cuda"), fake_mm_fp16), torch.float32)

    # C09 / M-C4
    def test_resolve_compute_dtype_sm80_bf16_sm75_cpu_fp32(self):
        env = _get_comfy_env()
        fake_mm_fp16 = types.SimpleNamespace(should_use_fp16=lambda dev: True)
        fake_mm_fp32 = types.SimpleNamespace(should_use_fp16=lambda dev: False)
        with mock.patch.object(up_mod, "_cuda_device_supports_native_bf16", return_value=True):
            cuda_dev = types.SimpleNamespace(type="cuda")
            self.assertEqual(up_mod._resolve_compute_dtype(cuda_dev, fake_mm_fp16), torch.bfloat16)
            self.assertEqual(up_mod._resolve_compute_dtype(cuda_dev, fake_mm_fp32), torch.bfloat16)
            self.assertEqual(up_mod._resolve_compute_dtype(cuda_dev, None), torch.bfloat16)
        with mock.patch.object(up_mod, "_cuda_device_supports_native_bf16", return_value=False):
            cuda_dev = types.SimpleNamespace(type="cuda")
            self.assertEqual(up_mod._resolve_compute_dtype(cuda_dev, fake_mm_fp16), torch.float32)
            self.assertEqual(up_mod._resolve_compute_dtype(cuda_dev, fake_mm_fp32), torch.float32)
            self.assertEqual(up_mod._resolve_compute_dtype(cuda_dev, None), torch.float32)
        for dev_type in ("cpu", "mps", "xpu"):
            dev = types.SimpleNamespace(type=dev_type)
            self.assertEqual(up_mod._resolve_compute_dtype(dev, fake_mm_fp16), torch.float32)
            self.assertEqual(up_mod._resolve_compute_dtype(dev, fake_mm_fp32), torch.float32)
            self.assertEqual(up_mod._resolve_compute_dtype(dev, None), torch.float32)

        # GroupNorm FP32 protection: variance of fp16 values near 400.0 exceeds fp16 max (65504)
        # and would overflow/NaN in naive fp16 GroupNorm, but stays finite in _FP32GroupNorm.
        with torch.no_grad():
            m2d = up_mod.VideoLatentResizer(
                in_channels=4, in_blocks=1, out_blocks=1, channels=8,
                embed_dim=8, num_frequencies=3, tier_dim=6, temporal_every=0, temporal_kernel=1,
            ).to(dtype=torch.float16)
            gn = m2d.resizer.norm_out
            x_hi = torch.linspace(-400.0, 400.0, 8 * 4 * 4, dtype=torch.float16).view(1, 8, 4, 4)
            y_gn = gn(x_hi)
            self.assertEqual(y_gn.dtype, torch.float16)
            self.assertTrue(bool(torch.isfinite(y_gn).all()))
            ref_gn = F.group_norm(
                x_hi.float(), gn.num_groups, gn.weight.float(), gn.bias.float(), gn.eps
            ).to(torch.float16)
            self.assertLess(float((y_gn.float() - ref_gn.float()).abs().max().item()), 1e-2)

        # End-to-end upscale_video_latent executes forward in float32 even when should_use_fp16=True
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fp32_guard.safetensors"
            _save_safetensors(p, _make_tiny_state_dict(seed=42, dtype=torch.float16))
            m_cpu = up_mod._load_cached_upscaler(str(p), 24, torch.float32)
            seen_dtypes = []
            orig_fwd = m_cpu.forward

            def spy_fwd(inp, *a, **kw):
                seen_dtypes.append(inp.dtype)
                return orig_fwd(inp, *a, **kw)

            fake_dev = types.SimpleNamespace(type="cuda")
            orig_to = m_cpu.to
            orig_tensor_to = torch.Tensor.to

            def patched_tensor_to(self_t, *a, **kw):
                if kw.get("device") is fake_dev:
                    kw = dict(kw, device="cpu")
                if a and a[0] is fake_dev:
                    a = ("cpu",) + a[1:]
                return orig_tensor_to(self_t, *a, **kw)

            with (
                mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.object(env["mm"], "get_torch_device", return_value=fake_dev),
                mock.patch.object(env["mm"], "should_use_fp16", return_value=True),
                mock.patch.object(env["mm"], "free_memory", return_value=None),
                mock.patch.object(env["mm"], "soft_empty_cache", return_value=None),
                mock.patch.object(
                    up_mod,
                    "_get_minimax_norm_stats",
                    side_effect=lambda c, d, dt: (
                        torch.zeros(1, c, 1, 1, 1, dtype=dt),
                        torch.ones(1, c, 1, 1, 1, dtype=dt),
                    ),
                ),
                mock.patch.object(m_cpu, "to", side_effect=lambda dest, *a, **kw: m_cpu if dest == fake_dev else orig_to("cpu")),
                mock.patch.object(m_cpu, "forward", side_effect=spy_fwd),
                mock.patch.object(torch.Tensor, "to", patched_tensor_to),
            ):
                x_fp16 = torch.randn(1, 24, 2, 4, 6, dtype=torch.float16)
                y = up_mod.upscale_video_latent(x_fp16, 6, 9, str(p), sharpness=1)
            self.assertEqual(seen_dtypes, [torch.float32])
            self.assertEqual(y.dtype, torch.float16)
            self.assertTrue(bool(torch.isfinite(y).all()))

    # C09 / M-C7
    def test_3d_chunked_overlap_blending_continuity(self):
        sd = _make_tiny_3d_state_dict(
            in_channels=24,
            channels=8,
            in_blocks=1,
            out_blocks=1,
            embed_dim=8,
            temporal_every=2,
            temporal_kernel=5,
            seed=404,
        )
        with torch.device("meta"):
            model = up_mod.LatentResizer3D(
                in_channels=24,
                in_blocks=1,
                out_blocks=1,
                channels=8,
                embed_dim=8,
                temporal_every=2,
                temporal_kernel=5,
            )
        model.load_state_dict(sd, strict=True, assign=True)
        model.eval()
        self.assertEqual(model.temporal_overlap(), 5)

        # Boundary 1: T < chunk_frames (4 < 6) and T == chunk_frames (6 == 6) -> single _forward_seg, bit-exact
        for t_short in (4, 6):
            with self.subTest(t_short=t_short):
                x_short = torch.randn(1, 24, t_short, 4, 6)
                with torch.no_grad():
                    ref_short = model(x_short, target_hw=(6, 9), enable_chunking=False)
                    with mock.patch.object(model, "_forward_seg", wraps=model._forward_seg) as spy_s:
                        got_short = model(x_short, target_hw=(6, 9), enable_chunking=True, chunk_frames=6)
                self.assertEqual(spy_s.call_count, 1)
                self.assertTrue(torch.equal(got_short, ref_short))

        # Boundary 2: T > chunk_frames (T=14, chunk_frames=6 -> 3 chunks) with smooth temporal ramp
        # so inter-chunk GroupNorm stats differ cleanly across seam t=5->6.
        for b in (1, 2):
            with self.subTest(batch=b):
                gen = torch.Generator().manual_seed(404 + b)
                x0 = torch.randn((b, 24, 1, 4, 6), generator=gen, dtype=torch.float32)
                amp = torch.linspace(0.2, 2.5, 14, dtype=torch.float32).view(1, 1, 14, 1, 1)
                x = x0 * amp
                with torch.no_grad():
                    ref_full = model(x, target_hw=(6, 9), enable_chunking=False)
                    ref_lin = _reference_chunked_3d(model, x, (6, 9), chunk_frames=6, linear_blend=True)
                    ref_hard = _reference_chunked_3d(model, x, (6, 9), chunk_frames=6, linear_blend=False)
                    with mock.patch.object(model, "_forward_seg", wraps=model._forward_seg) as spy_c:
                        got_chunked = model(x, target_hw=(6, 9), enable_chunking=True, chunk_frames=6)

                self.assertEqual(spy_c.call_count, 3)
                self.assertEqual(tuple(got_chunked.shape), (b, 24, 14, 6, 9))
                self.assertTrue(bool(torch.isfinite(got_chunked).all()))
                self.assertLess(float((got_chunked - ref_lin).abs().max().item()), 1e-5)

                # Seam continuity vs unchunked reference: linear cross-fade suppresses boundary jump vs hard overwrite
                err_lin = got_chunked - ref_full
                err_hard = ref_hard - ref_full
                seam_jump_lin = float((err_lin[:, :, 6] - err_lin[:, :, 5]).pow(2).mean().sqrt().item())
                seam_jump_hard = float((err_hard[:, :, 6] - err_hard[:, :, 5]).pow(2).mean().sqrt().item())
                self.assertGreater(seam_jump_hard, 1e-4)
                self.assertLess(
                    seam_jump_lin,
                    seam_jump_hard * 0.5,
                    f"linear blend did not suppress seam jump: lin={seam_jump_lin} hard={seam_jump_hard}",
                )

    # C09 (adaptive 6 GB chunk sizing + finally CPU offload on 3D & 2D)
    def test_adaptive_chunk_frames_low_vram_and_finally_offload(self):
        env = _get_comfy_env()
        with tempfile.TemporaryDirectory() as tmp:
            p3d = Path(tmp) / "tiny_3d_adapt.safetensors"
            _save_safetensors(
                p3d,
                _make_tiny_3d_state_dict(
                    in_channels=24,
                    channels=8,
                    in_blocks=1,
                    out_blocks=1,
                    embed_dim=8,
                    temporal_every=2,
                    temporal_kernel=3,
                    seed=455,
                ),
            )
            m3d = up_mod._load_cached_upscaler(str(p3d), 24, torch.float32)
            weights_bytes = sum(p.numel() for p in m3d.parameters()) * 4
            per_frame = 6 * 1 * 8 * 6 * 9 * 4  # B=1, ch=8, target_hw=(6,9), fp32
            overhead = 4 * m3d.temporal_overlap()  # 12
            free_high = 16 * 1024 * 1024 * 1024
            free_mid = int((weights_bytes + (overhead + 7) * per_frame + per_frame // 2) / 0.75) + 1024
            free_low = weights_bytes + per_frame  # forces floor eff_chunk == 4

            fake_dev = types.SimpleNamespace(type="cuda")
            cur_free = [free_high]
            to_calls = []
            soft_empty_calls = []
            orig_to = m3d.to
            orig_tensor_to = torch.Tensor.to

            def spy_to(dest, *a, **kw):
                to_calls.append(dest)
                if dest == fake_dev:
                    return m3d
                return orig_to("cpu")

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

            x10 = torch.randn(1, 24, 10, 4, 6, dtype=torch.float32)
            x3 = torch.randn(1, 24, 3, 4, 6, dtype=torch.float32)

            with (
                mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.object(env["mm"], "get_torch_device", return_value=fake_dev),
                mock.patch.object(env["mm"], "should_use_fp16", return_value=True),
                mock.patch.object(env["mm"], "get_free_memory", side_effect=lambda dev: cur_free[0]),
                mock.patch.object(env["mm"], "free_memory", return_value=None),
                mock.patch.object(env["mm"], "soft_empty_cache", side_effect=lambda: soft_empty_calls.append(1)),
                mock.patch.object(up_mod, "_get_minimax_norm_stats", side_effect=fake_norm_stats),
                mock.patch.object(m3d, "to", side_effect=spy_to),
                mock.patch.object(torch.Tensor, "to", patched_tensor_to),
            ):
                # Direct adaptive helper checks across high / mid / tight VRAM regimes
                self.assertEqual(
                    up_mod._resolve_adaptive_chunk_frames(m3d, x10, (6, 9), fake_dev, torch.float32, env["mm"]),
                    up_mod.DEFAULT_CHUNK_FRAMES,
                )
                cur_free[0] = free_mid
                mid_chunk = up_mod._resolve_adaptive_chunk_frames(m3d, x10, (6, 9), fake_dev, torch.float32, env["mm"])
                self.assertGreater(mid_chunk, 4)
                self.assertLess(mid_chunk, up_mod.DEFAULT_CHUNK_FRAMES)
                self.assertEqual(mid_chunk, 7)

                cur_free[0] = free_low
                self.assertEqual(
                    up_mod._resolve_adaptive_chunk_frames(m3d, x10, (6, 9), fake_dev, torch.float32, env["mm"]),
                    4,
                )
                # Explicit caller chunk_frames overrides adaptive sizing
                self.assertEqual(
                    up_mod._resolve_adaptive_chunk_frames(
                        m3d, x10, (6, 9), fake_dev, torch.float32, env["mm"], chunk_frames=6
                    ),
                    6,
                )

                # Effective behavior: high VRAM (eff_chunk=32) runs T=10 in 1 segment;
                # low VRAM (eff_chunk=4) splits T=10 into 3 segments, while T=3 < 4 stays 1 segment!
                cur_free[0] = free_high
                with mock.patch.object(m3d, "_forward_seg", wraps=m3d._forward_seg) as spy_hi:
                    y_hi = up_mod.upscale_video_latent(x10, 6, 9, str(p3d), sharpness=1)
                self.assertEqual(spy_hi.call_count, 1)
                self.assertEqual(tuple(y_hi.shape), (1, 24, 10, 6, 9))

                cur_free[0] = free_low
                to_calls.clear()
                soft_empty_calls.clear()
                with mock.patch.object(m3d, "_forward_seg", wraps=m3d._forward_seg) as spy_lo:
                    y_lo = up_mod.upscale_video_latent(x10, 6, 9, str(p3d), sharpness=1)
                self.assertEqual(spy_lo.call_count, 3)
                self.assertTrue(bool(torch.isfinite(y_lo).all()))
                self.assertEqual(to_calls, [fake_dev, "cpu"])
                self.assertEqual(len(soft_empty_calls), 1)

                # T=3 < eff_chunk=4 -> single segment with zero redundant chunk boundaries
                with mock.patch.object(m3d, "_forward_seg", wraps=m3d._forward_seg) as spy_t3:
                    y_t3 = up_mod.upscale_video_latent(x3, 6, 9, str(p3d), sharpness=1)
                self.assertEqual(spy_t3.call_count, 1)
                self.assertEqual(tuple(y_t3.shape), (1, 24, 3, 6, 9))

                # Exception during 3D forward -> OOM halves chunk & finally STILL offloads to CPU & clears cache
                to_calls.clear()
                soft_empty_calls.clear()
                with mock.patch.object(m3d, "forward", side_effect=RuntimeError("CUDA out of memory")):
                    with self.assertRaisesRegex(RuntimeError, "out of memory"):
                        up_mod.upscale_video_latent(x10, 6, 9, str(p3d), sharpness=1)
                self.assertEqual(to_calls, [fake_dev, "cpu"])
                self.assertGreaterEqual(len(soft_empty_calls), 2)

    def test_oom_chunk_halving_retry_and_exhaustion(self):
        env = _get_comfy_env()
        with tempfile.TemporaryDirectory() as tmp:
            p3d = Path(tmp) / "m3d_oom.safetensors"
            _save_safetensors(p3d, _make_tiny_3d_state_dict(seed=93, dtype=torch.float32))
            m3d = up_mod._load_cached_upscaler(str(p3d), 24, torch.float32)

            fake_dev = torch.device("meta")
            orig_tensor_to = torch.Tensor.to
            to_calls = []
            soft_empty_calls = []

            def spy_to(target, *a, **kw):
                to_calls.append(target)
                return m3d

            def patched_tensor_to(self_t, *a, **kw):
                if a and a[0] == fake_dev:
                    a = (torch.device("cpu"),) + a[1:]
                if kw.get("device") == fake_dev:
                    kw = dict(kw, device=torch.device("cpu"))
                return orig_tensor_to(self_t, *a, **kw)

            def fake_norm_stats(c, dev, dtype):
                return (
                    torch.zeros(1, c, 1, 1, 1, dtype=dtype),
                    torch.ones(1, c, 1, 1, 1, dtype=dtype),
                )

            x10 = torch.randn(1, 24, 10, 4, 6, dtype=torch.float32)
            orig_fwd = m3d.forward

            with (
                mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.object(env["mm"], "get_torch_device", return_value=fake_dev),
                mock.patch.object(env["mm"], "should_use_fp16", return_value=True),
                mock.patch.object(env["mm"], "get_free_memory", return_value=24 * 1024**3),
                mock.patch.object(env["mm"], "free_memory", return_value=None),
                mock.patch.object(env["mm"], "soft_empty_cache", side_effect=lambda: soft_empty_calls.append(1)),
                mock.patch.object(up_mod, "_get_minimax_norm_stats", side_effect=fake_norm_stats),
                mock.patch.object(m3d, "to", side_effect=spy_to),
                mock.patch.object(torch.Tensor, "to", patched_tensor_to),
            ):
                # 1) OOM at chunk=8 and chunk=4 halves to chunk=2 and succeeds cleanly
                seen_chunks = []
                oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", RuntimeError)

                def _oom_until_2(x_in, *, target_hw, enable_chunking=True, chunk_frames=None, tier=None):
                    seen_chunks.append(chunk_frames)
                    if chunk_frames is None or chunk_frames > 2:
                        if len(seen_chunks) == 1:
                            raise oom_cls("CUDA out of memory (simulated)")
                        raise RuntimeError("CUDA out of memory (simulated)")
                    return orig_fwd(x_in, target_hw=target_hw, enable_chunking=enable_chunking, chunk_frames=chunk_frames, tier=tier)

                soft_empty_calls.clear()
                to_calls.clear()
                with mock.patch.object(m3d, "forward", side_effect=_oom_until_2):
                    y_ok = up_mod.upscale_video_latent(x10, 6, 9, str(p3d), sharpness=1, chunk_frames=8)
                self.assertEqual(seen_chunks, [8, 4, 2])
                self.assertEqual(tuple(y_ok.shape), (1, 24, 10, 6, 9))
                self.assertTrue(bool(torch.isfinite(y_ok).all()))
                self.assertEqual(to_calls, [fake_dev, "cpu"])
                self.assertEqual(len(soft_empty_calls), 3)  # 2 OOM reclaims + 1 finally

                # 2) OOM once at chunk=1 retries once after cache reclaim and succeeds
                seen_1 = []

                def _oom_once_at_1(x_in, *, target_hw, enable_chunking=True, chunk_frames=None, tier=None):
                    seen_1.append(chunk_frames)
                    if len(seen_1) == 1:
                        raise RuntimeError("CUDA out of memory")
                    return orig_fwd(x_in, target_hw=target_hw, enable_chunking=enable_chunking, chunk_frames=chunk_frames, tier=tier)

                with mock.patch.object(m3d, "forward", side_effect=_oom_once_at_1):
                    y_1 = up_mod.upscale_video_latent(x10, 6, 9, str(p3d), sharpness=1, chunk_frames=1)
                self.assertEqual(seen_1, [1, 1])
                self.assertEqual(tuple(y_1.shape), (1, 24, 10, 6, 9))

                # 3) Persistent OOM halves 4->2->1->1(final) then raises clear RuntimeError
                seen_exhaust = []

                def _always_oom(x_in, *, target_hw, enable_chunking=True, chunk_frames=None, tier=None):
                    seen_exhaust.append(chunk_frames)
                    raise RuntimeError("CUDA out of memory")

                with mock.patch.object(m3d, "forward", side_effect=_always_oom):
                    with self.assertRaisesRegex(RuntimeError, "out of memory even after halving"):
                        up_mod.upscale_video_latent(x10, 6, 9, str(p3d), sharpness=1, chunk_frames=4)
                self.assertEqual(seen_exhaust, [4, 2, 1, 1])

                # 4) Non-OOM RuntimeError must NOT retry
                seen_non_oom = []

                def _non_oom(x_in, *, target_hw, enable_chunking=True, chunk_frames=None, tier=None):
                    seen_non_oom.append(chunk_frames)
                    raise RuntimeError("simulated non-memory kernel failure")

                soft_empty_calls.clear()
                with mock.patch.object(m3d, "forward", side_effect=_non_oom):
                    with self.assertRaisesRegex(RuntimeError, "non-memory kernel failure"):
                        up_mod.upscale_video_latent(x10, 6, 9, str(p3d), sharpness=1, chunk_frames=8)
                self.assertEqual(seen_non_oom, [8])
                self.assertEqual(len(soft_empty_calls), 1)

                # 5) enable_chunking=False & T=8 OOM -> auto-enables chunking at T//2=4 (and halves to 2 if OOM persists)
                x8 = torch.randn(1, 24, 8, 4, 6, dtype=torch.float32)
                y_ref_c4 = up_mod.upscale_video_latent(x8, 6, 9, str(p3d), sharpness=1, enable_chunking=True, chunk_frames=4)
                seen_auto4 = []

                def _oom_unchunked_then_4(x_in, *, target_hw, enable_chunking=True, chunk_frames=None, tier=None):
                    seen_auto4.append((bool(enable_chunking), chunk_frames))
                    if not enable_chunking:
                        raise RuntimeError("CUDA out of memory (unchunked T=8)")
                    return orig_fwd(x_in, target_hw=target_hw, enable_chunking=enable_chunking, chunk_frames=chunk_frames, tier=tier)

                with mock.patch.object(m3d, "forward", side_effect=_oom_unchunked_then_4):
                    y_auto4 = up_mod.upscale_video_latent(x8, 6, 9, str(p3d), sharpness=1, enable_chunking=False)
                self.assertEqual(seen_auto4, [(False, None), (True, 4)])
                self.assertTrue(bool(torch.allclose(y_auto4, y_ref_c4, atol=1e-6)))

                seen_auto2 = []

                def _oom_until_auto2(x_in, *, target_hw, enable_chunking=True, chunk_frames=None, tier=None):
                    seen_auto2.append((bool(enable_chunking), chunk_frames))
                    if (not enable_chunking) or (chunk_frames is not None and chunk_frames > 2):
                        raise RuntimeError("CUDA out of memory")
                    return orig_fwd(x_in, target_hw=target_hw, enable_chunking=enable_chunking, chunk_frames=chunk_frames, tier=tier)

                with mock.patch.object(m3d, "forward", side_effect=_oom_until_auto2):
                    y_auto2 = up_mod.upscale_video_latent(x8, 6, 9, str(p3d), sharpness=1, enable_chunking=False)
                self.assertEqual(seen_auto2, [(False, None), (True, 4), (True, 2)])
                self.assertEqual(tuple(y_auto2.shape), (1, 24, 8, 6, 9))

                # 6) enable_chunking=False & T=1 OOM -> must NOT enable chunking; retries once unchunked
                x1 = torch.randn(1, 24, 1, 4, 6, dtype=torch.float32)
                seen_t1 = []

                def _oom_once_t1(x_in, *, target_hw, enable_chunking=True, chunk_frames=None, tier=None):
                    seen_t1.append((bool(enable_chunking), chunk_frames))
                    if len(seen_t1) == 1:
                        raise RuntimeError("CUDA out of memory (T=1)")
                    return orig_fwd(x_in, target_hw=target_hw, enable_chunking=enable_chunking, chunk_frames=chunk_frames, tier=tier)

                with mock.patch.object(m3d, "forward", side_effect=_oom_once_t1):
                    y_t1 = up_mod.upscale_video_latent(x1, 6, 9, str(p3d), sharpness=1, enable_chunking=False)
                self.assertEqual(seen_t1, [(False, None), (False, None)])
                self.assertEqual(tuple(y_t1.shape), (1, 24, 1, 6, 9))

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
            m_cpu = up_mod._load_cached_upscaler(str(p1), 24, torch.float32)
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
                mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.object(env["mm"], "get_torch_device", return_value=fake_dev),
                mock.patch.object(env["mm"], "should_use_fp16", return_value=True),
                mock.patch.object(env["mm"], "free_memory", side_effect=lambda b, d: free_calls.append((b, d))),
                mock.patch.object(env["mm"], "soft_empty_cache", side_effect=lambda: soft_empty_calls.append(1)),
                mock.patch.object(up_mod, "_get_minimax_norm_stats", side_effect=fake_norm_stats),
                mock.patch.object(m_cpu, "to", side_effect=spy_to),
                mock.patch.object(torch.Tensor, "to", patched_tensor_to),
            ):
                # Normal path (runs in fp32 even when should_use_fp16=True)
                y = up_mod.upscale_video_latent(x, 6, 9, str(p1), sharpness=3)
                self.assertEqual(tuple(y.shape), (1, 24, 3, 6, 9))
                self.assertEqual(len(free_calls), 1)
                elem_size = 4
                weights_bytes = sum(p.numel() for p in m_cpu.parameters()) * elem_size
                expected_min = weights_bytes + 6 * 1 * 3 * 8 * 6 * 9 * elem_size
                self.assertGreaterEqual(free_calls[0][0], expected_min)
                self.assertIs(free_calls[0][1], fake_dev)
                self.assertEqual(to_calls, [fake_dev, "cpu"])
                self.assertEqual(len(soft_empty_calls), 1)

                # OOM path -> OOM retry reclaims + finally STILL offloads to CPU and calls soft_empty_cache
                to_calls.clear()
                soft_empty_calls.clear()
                with mock.patch.object(m_cpu, "forward", side_effect=RuntimeError("CUDA out of memory")):
                    with self.assertRaisesRegex(RuntimeError, "out of memory"):
                        up_mod.upscale_video_latent(x, 6, 9, str(p1), sharpness=3)
                self.assertEqual(to_calls, [fake_dev, "cpu"])
                self.assertGreaterEqual(len(soft_empty_calls), 2)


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

                # 4-widget INPUT_TYPES signature lock (plus pure-wire parallel_config socket) + SHARPNESS_DEFAULT == 1
                self.assertEqual(up_mod.SHARPNESS_DEFAULT, 1)
                it = plugin.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"].INPUT_TYPES()
                self.assertEqual(it["optional"]["sharpness"][1]["default"], 1)
                self.assertEqual(it["optional"]["parallel_config"][0], "QF_PARALLEL_CONFIG")
                widget_keys = [
                    k for sec in ("required", "optional")
                    for k, spec in it.get(sec, {}).items()
                    if not (isinstance(spec, tuple) and len(spec) >= 2 and isinstance(spec[1], dict) and spec[1].get("forceInput"))
                    and k not in ("samples", "parallel_config")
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

                self.assertEqual(
                    up_mod.RECOMMENDED_UPSCALER_FILENAME,
                    "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
                )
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
            f"up_s = importlib.util.spec_from_file_location('qfu', {str(PLUGIN_ROOT / 'qf_h3_latent_upscaler.py')!r})\n"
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
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

    def tearDown(self):
        up_mod.clear_upscaler_cache()
        if _COMFY_ENV_CACHE is not None:
            _COMFY_ENV_CACHE["plugin"].qfh3up.clear_upscaler_cache()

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

                # Foreign LTX / incomplete 3D / missing 1 key / extra 1 key / wrong channel count (16ch)
                p_ltx = root / "ltx_foreign.safetensors"
                _save_safetensors(p_ltx, {"conv_in.weight": torch.zeros(128, 128, 3, 3), "up.0.weight": torch.zeros(4)})
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_ltx), 24, torch.float32)

                p_3d = root / "upscaler_3d_incomplete.safetensors"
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

    # C09 (anti-DoS structural upper bounds + malformed 3D header fail-closed before safe_open)
    def test_arch_dos_limits_and_3d_malformed_headers_rejected(self):
        import safetensors

        def _write_schema_header(path, expected_map):
            hdr = {
                k: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, 0]}
                for k, shape in expected_map.items()
            }
            _write_raw_safetensors_header(path, hdr, b"")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Anti-DoS upper-bound rejections (consistent headers so ONLY _validate_arch_bounds rejects!)
            with mock.patch.object(safetensors, "safe_open", side_effect=AssertionError("safe_open must NOT be called")):
                hostile_3d_cfgs = (
                    ("3d_ch_2048", {"in_channels": 24, "channels": 2048, "in_blocks": 1, "out_blocks": 1, "embed_dim": 64, "temporal_every": 2, "temporal_kernel": 5}, 24),
                    ("3d_inch_512", {"in_channels": 512, "channels": 64, "in_blocks": 1, "out_blocks": 1, "embed_dim": 64, "temporal_every": 2, "temporal_kernel": 5}, None),
                    ("3d_emb_2048", {"in_channels": 24, "channels": 64, "in_blocks": 1, "out_blocks": 1, "embed_dim": 2048, "temporal_every": 2, "temporal_kernel": 5}, 24),
                    ("3d_inblk_33", {"in_channels": 24, "channels": 64, "in_blocks": 33, "out_blocks": 1, "embed_dim": 64, "temporal_every": 2, "temporal_kernel": 5}, 24),
                    ("3d_outblk_64", {"in_channels": 24, "channels": 64, "in_blocks": 1, "out_blocks": 64, "embed_dim": 64, "temporal_every": 2, "temporal_kernel": 5}, 24),
                    ("3d_tk_9", {"in_channels": 24, "channels": 64, "in_blocks": 1, "out_blocks": 1, "embed_dim": 64, "temporal_every": 2, "temporal_kernel": 9}, 24),
                    ("3d_tk_4", {"in_channels": 24, "channels": 64, "in_blocks": 1, "out_blocks": 1, "embed_dim": 64, "temporal_every": 2, "temporal_kernel": 4}, 24),
                )
                for tag, bad_cfg, exp_c in hostile_3d_cfgs:
                    with self.subTest(hostile=tag):
                        p = root / f"{tag}.safetensors"
                        _write_schema_header(p, up_mod._build_expected_shapes_3d(bad_cfg))
                        with self.assertRaises(ValueError):
                            up_mod._load_cached_upscaler(str(p), exp_c, torch.float32)

                hostile_2d_cfgs = (
                    ("2d_ch_2048", {"in_channels": 24, "channels": 2048, "in_blocks": 1, "out_blocks": 1, "embed_dim": 128, "num_frequencies": 16, "tier_dim": 32, "temporal_every": 2, "temporal_kernel": 5}, 24),
                    ("2d_inch_512", {"in_channels": 512, "channels": 64, "in_blocks": 1, "out_blocks": 1, "embed_dim": 128, "num_frequencies": 16, "tier_dim": 32, "temporal_every": 2, "temporal_kernel": 5}, None),
                    ("2d_emb_2048", {"in_channels": 24, "channels": 64, "in_blocks": 1, "out_blocks": 1, "embed_dim": 2048, "num_frequencies": 16, "tier_dim": 32, "temporal_every": 2, "temporal_kernel": 5}, 24),
                    ("2d_inblk_64", {"in_channels": 24, "channels": 64, "in_blocks": 64, "out_blocks": 1, "embed_dim": 128, "num_frequencies": 16, "tier_dim": 32, "temporal_every": 2, "temporal_kernel": 5}, 24),
                    ("2d_tk_9", {"in_channels": 24, "channels": 64, "in_blocks": 1, "out_blocks": 1, "embed_dim": 128, "num_frequencies": 16, "tier_dim": 32, "temporal_every": 2, "temporal_kernel": 9}, 24),
                )
                for tag, bad_cfg, exp_c in hostile_2d_cfgs:
                    with self.subTest(hostile=tag):
                        p = root / f"{tag}.safetensors"
                        _write_schema_header(p, up_mod._build_expected_shapes(bad_cfg))
                        with self.assertRaises(ValueError):
                            up_mod._load_cached_upscaler(str(p), exp_c, torch.float32)

                # 2. Malformed 3D headers rejected BEFORE safe_open
                valid_3d_sd = _make_tiny_3d_state_dict(
                    in_channels=24, channels=8, in_blocks=2, out_blocks=2, embed_dim=8, temporal_every=2, temporal_kernel=5, seed=901
                )
                p_base = root / "valid_3d_tpl.safetensors"
                _save_safetensors(p_base, valid_3d_sd)
                base_hdr, base_payload = _read_raw_safetensors_parts(p_base)

                def _remove_out_temporal_contiguous(h):
                    for k in [k for k in h if k.startswith("out_blocks.1.")]:
                        h.pop(k)
                    for k in [k for k in h if k.startswith("out_blocks.2.")]:
                        h[k.replace("out_blocks.2.", "out_blocks.1.", 1)] = h.pop(k)

                for m_tag, mut_fn in (
                    ("missing_embed_bias", lambda h: h.pop("embed.2.bias")),
                    ("missing_block_key", lambda h: h.pop("in_blocks.0.out_norm.bias")),
                    ("extra_garbage_key", lambda h: h.__setitem__("extra.junk.weight", {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]})),
                    ("conv_in_4d", lambda h: h["conv_in.weight"].__setitem__("shape", [8, 24, 3, 3])),
                    ("conv_in_k5", lambda h: h["conv_in.weight"].__setitem__("shape", [8, 24, 5, 5, 5])),
                    ("conv_out_ch_mismatch", lambda h: h["conv_out.weight"].__setitem__("shape", [16, 8, 3, 3, 3])),
                    ("embed_in_width_2", lambda h: h["embed.0.weight"].__setitem__("shape", [8, 2])),
                    ("norm_out_bad_shape", lambda h: h["norm_out.bias"].__setitem__("shape", [9])),
                    ("dwconv_mismatch", lambda h: h["out_blocks.1.dwconv.weight"].__setitem__("shape", [8, 1, 3, 1, 1])),
                    ("in_blocks_gap", lambda h: h.update({k.replace("in_blocks.0.", "in_blocks.5."): copy.deepcopy(v) for k, v in list(h.items()) if k.startswith("in_blocks.0.")})),
                    ("mixed_2d_and_3d", lambda h: h.__setitem__("resizer.conv_in.weight", {"dtype": "F32", "shape": [8, 24, 3, 3], "data_offsets": [0, 0]})),
                    ("asymmetric_temporal_out_gap", lambda h: [h.pop(k) for k in list(h) if k.startswith("out_blocks.1.")]),
                    ("asymmetric_temporal_out_contiguous", _remove_out_temporal_contiguous),
                ):
                    with self.subTest(malformed_3d=m_tag):
                        hdr_bad = copy.deepcopy(base_hdr)
                        mut_fn(hdr_bad)
                        p_bad = root / f"mal3d_{m_tag}.safetensors"
                        _write_raw_safetensors_header(p_bad, hdr_bad, base_payload)
                        with self.assertRaises(ValueError):
                            up_mod._load_cached_upscaler(str(p_bad), 24, torch.float32)

                # Wrong in_channels (16ch vs expected 24ch)
                p_3d_16 = root / "ch16_3d.safetensors"
                _save_safetensors(p_3d_16, _make_tiny_3d_state_dict(in_channels=16, seed=902))
                with self.assertRaises(ValueError):
                    up_mod._load_cached_upscaler(str(p_3d_16), 24, torch.float32)

        # 3. Direct constructor defense-in-depth rejects oversized specs
        with torch.device("meta"):
            for bad_kw in (
                {"channels": 2048},
                {"in_channels": 512},
                {"embed_dim": 2048},
                {"in_blocks": 33},
                {"out_blocks": 33},
                {"temporal_kernel": 9},
                {"temporal_kernel": 4},
            ):
                with self.subTest(ctor_3d=bad_kw):
                    with self.assertRaises(ValueError):
                        up_mod.LatentResizer3D(**bad_kw)
                with self.subTest(ctor_2d=bad_kw):
                    with self.assertRaises(ValueError):
                        up_mod.VideoLatentResizer(**bad_kw)


class TestDegradedImport(unittest.TestCase):
    # U11 (upscaler & __init__ degraded import)
    def test_import_safe_without_comfy_or_torch(self):
        facade_path = PLUGIN_ROOT / "qf_h3_latent_upscaler.py"
        child_code = (
            "import importlib.util, sys\n"
            "for k in ('torch', 'comfy', 'comfy.model_management', 'comfy.supported_models'):\n"
            "    sys.modules[k] = None\n"
            f"spec_up = importlib.util.spec_from_file_location('qf_up_pure', {str(facade_path)!r})\n"
            "mod_up = importlib.util.module_from_spec(spec_up)\n"
            "spec_up.loader.exec_module(mod_up)\n"
            "assert mod_up.SHARPNESS_DEFAULT == 1\n"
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
        mod = types.ModuleType("qf_internal.vsr._qf_h3_latent_upscaler_mutated")
        mod.__file__ = str(MODULE_PATH)
        mod.__package__ = "qf_internal.vsr"
        with mock.patch("atexit.register"):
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
                def _mut_hdr(s, o=old, n=new, lbl=label):
                    if lbl == "drop_header_exceeds_eof":
                        s = s.replace(
                            'if _qfh is not None and callable(getattr(_qfh, "read_safetensors_header_cached", None)):',
                            "if False:",
                            1,
                        )
                    return s.replace(o, n, 1)
                m_hdr = self._exec_mutated(_mut_hdr)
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
        init_src = read_logical_source(PLUGIN_ROOT, "__init__.py")
        def_start = init_src.index(
            "        def upscale(self, samples, scale_by, upscale_method, target_width=None, target_height=None, upscale_model=qfh3up.UPSCALE_MODEL_NONE, sharpness=qfh3up.SHARPNESS_DEFAULT, parallel_config=None):"
        )
        def_end = init_src.index("            return (out, out_w, out_h)", def_start) + len(
            "            return (out, out_w, out_h)"
        )
        upscale_src = textwrap.dedent(init_src[def_start:def_end])
        target_call = (
            "video = qfh3up.upscale_video_latent(video, out_h // px, out_w // px, model_path, sharpness=sharp,\n"
            "                                             parallel_config=parallel_config)"
        )
        self.assertIn(target_call, upscale_src)
        mut_upscale_src = upscale_src.replace(
            target_call,
            'video = comfy.utils.common_upscale(video, out_w // px, out_h // px, upscale_method, "disabled")',
            1,
        )
        upscale_globals = getattr(inspect.unwrap(cls.upscale), "__globals__", plugin.__dict__)
        locs = {}
        exec(compile(mut_upscale_src, str(INIT_PATH), "exec"), upscale_globals, locs)
        with mock.patch.object(cls, "upscale", locs["upscale"]):
            with self.assertRaises(AssertionError):
                TestH3LatentUpscaleNode("test_node_neural_fallback_direct_identity_and_downscale_guards").debug()

        # (a2) M14 mutation: classic interpolation branch wrongly sets qf_neural_upscaled=True -> MUST fail RED
        pop_line = 'out.pop("qf_neural_upscaled", None)'
        self.assertIn(pop_line, upscale_src)
        mut_m14_src = upscale_src.replace(pop_line, 'out["qf_neural_upscaled"] = True', 1)
        locs_m14 = {}
        exec(compile(mut_m14_src, str(INIT_PATH), "exec"), upscale_globals, locs_m14)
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
                '        if is_accel:\n            with torch.inference_mode(False), torch.no_grad():\n                model.to("cpu")\n            mm.soft_empty_cache()',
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

    # M-C4
    def test_mutation_m_c4_fp32_compute_dtype_caught(self):
        m_fp32 = self._exec_mutated(
            lambda s: s.replace(
                "        if _cuda_device_supports_native_bf16(dev, torch_mod):\n            return torch_mod.bfloat16, spec.dtype_bf16",
                "        if False:\n            return torch_mod.bfloat16, spec.dtype_bf16",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_fp32):
            with self.assertRaises(AssertionError):
                TestChunkingAndMemory("test_resolve_compute_dtype_sm80_bf16_sm75_cpu_fp32").debug()

    # M-C7 + anti-DoS structural bound mutation
    def test_mutation_m_c7_3d_overlap_linear_blend_and_dos_bounds_caught(self):
        # (a) Deleting 3D overlap linear blending (direct boundary overwrite) -> MUST fail RED
        m_hard = self._exec_mutated(
            lambda s: s.replace(
                "                    out_start = max(0, seg_start - overlap)\n"
                "                    out_end = min(t, seg_end + overlap)",
                "                    out_start = seg_start\n"
                "                    out_end = seg_end",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_hard):
            with self.assertRaises(AssertionError):
                TestChunkingAndMemory("test_3d_chunked_overlap_blending_continuity").debug()

        # (b) Removing linear ramp weights (flat overlap average) -> MUST fail RED
        m_flat = self._exec_mutated(
            lambda s: s.replace("if seg_start > out_start:", "if False:", 1).replace(
                "if out_end > seg_end:", "if False:", 1
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_flat):
            with self.assertRaises(AssertionError):
                TestChunkingAndMemory("test_3d_chunked_overlap_blending_continuity").debug()

        # (c) Loosening anti-DoS max_channels bound -> MUST fail RED
        m_dos = self._exec_mutated(lambda s: s.replace("max_channels = 1024", "max_channels = 4096", 1))
        with mock.patch.object(sys.modules[__name__], "up_mod", m_dos):
            with self.assertRaises(AssertionError):
                TestNegativeSecurityAndFailClosed("test_arch_dos_limits_and_3d_malformed_headers_rejected").debug()

        # (d) Disabling OOM chunk halving retry -> MUST fail RED
        m_no_oom = self._exec_mutated(lambda s: s.replace("if not _is_oom_exception(exc, torch):", "if True:", 1))
        with mock.patch.object(sys.modules[__name__], "up_mod", m_no_oom):
            with self.assertRaises((AssertionError, RuntimeError)):
                TestChunkingAndMemory("test_oom_chunk_halving_retry_and_exhaustion").debug()

        # (e) Disabling enable_chunking=False -> auto-chunk T//2 OOM recovery -> MUST fail RED
        m_no_auto_chunk = self._exec_mutated(
            lambda s: s.replace("elif (not cur_enable_chunking) and int(t) > 1:", "elif False:", 1)
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_no_auto_chunk):
            with self.assertRaises((AssertionError, RuntimeError)):
                TestChunkingAndMemory("test_oom_chunk_halving_retry_and_exhaustion").debug()

    # M05: Native upscaler C-API auth, non-finite guard, backend gate, and unsupported fail-closed mutations
    def test_mutation_m05_native_upscaler_guards_caught(self):
        m_drop_run_auth = self._exec_mutated(
            lambda s: s.replace("if st_run == _qfc.QF_ERR_AUTH:", "if False:", 1)
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_drop_run_auth):
            with self.assertRaises(AssertionError):
                TestNativeH3LatentUpscaler("test_native_upscaler_run_auth_failure_emits_guidance").debug()

        m_drop_finite = self._exec_mutated(
            lambda s: s.replace(
                "out = out_buf.float() * norm_std + norm_mean\n"
                "                            if not bool(torch_mod.isfinite(out).all()):",
                "out = out_buf.float() * norm_std + norm_mean\n"
                "                            if False:",
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_drop_finite):
            with self.assertRaises(AssertionError):
                TestNativeH3LatentUpscaler("test_native_upscaler_nonfinite_output_rejected").debug()

        m_drop_py = self._exec_mutated(
            lambda s: s.replace('if backend_mode == "python":', "if False:", 1)
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_drop_py):
            with self.assertRaises(AssertionError):
                TestNativeH3LatentUpscaler("test_native_upscaler_backend_policies_and_fallback").debug()

        m_drop_req = self._exec_mutated(
            lambda s: s.replace(
                "detail = _qfe.last_err(lib)\n"
                "                                if require_native:\n"
                '                                    raise RuntimeError(f"qf_upscaler_run unsupported: {detail}")',
                "detail = _qfe.last_err(lib)\n"
                "                                if False:\n"
                '                                    raise RuntimeError(f"qf_upscaler_run unsupported: {detail}")',
                1,
            )
        )
        with mock.patch.object(sys.modules[__name__], "up_mod", m_drop_req):
            with self.assertRaises(AssertionError):
                TestNativeH3LatentUpscaler("test_native_upscaler_unsupported_auto_vs_native").debug()


class TestNativeH3LatentUpscaler(unittest.TestCase):
    """Positive, negative, boundary & parallel_config coverage for _try_native_upscale_video_latent."""

    @staticmethod
    def _make_torch_proxy(seen_devices=None):
        class _FakeCudaTorch:
            float32 = torch.float32
            float16 = torch.float16
            bfloat16 = torch.bfloat16
            cuda = types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                get_device_capability=lambda _d: (8, 9),
                current_stream=lambda _d: types.SimpleNamespace(cuda_stream=0xCAFE),
            )

            @staticmethod
            def device(kind, index=0):
                if seen_devices is not None:
                    seen_devices.append((kind, int(index)))
                return torch.device("cpu")

            def __getattr__(self, name):
                return getattr(torch, name)

        return _FakeCudaTorch()

    @staticmethod
    def _make_mock_lib(
        qfc,
        *,
        run_status=0,
        create_status=0,
        fill_value=0.25,
        poison_nan=False,
        last_err_msg=b"",
    ):
        import ctypes  # noqa: PLC0415

        state = {
            "create_configs": [],
            "create_devs": [],
            "run_params": [],
            "destroyed": [],
        }

        class _MockLib:
            def qf_version(self):
                return b"0.0.28"

            def qf_auth_configure(self, _c):
                return qfc.QF_OK

            def qf_last_error(self):
                return last_err_msg

            def qf_default_upscaler_create_params(self):
                return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

            def qf_default_upscaler_run_params(self):
                return qfc.QFUpscalerRunParams(struct_size=ctypes.sizeof(qfc.QFUpscalerRunParams))

            def qf_upscaler_create(self, p_ptr, out_h):
                p = ctypes.cast(p_ptr, ctypes.POINTER(qfc.QFUpscalerCreateParams)).contents
                state["create_devs"].append(int(p.device_id))
                raw_cfg = p.config_json.decode("utf-8") if p.config_json else "{}"
                state["create_configs"].append(json.loads(raw_cfg))
                if create_status != 0:
                    return int(create_status)
                out_h._obj.value = 0x5150
                return qfc.QF_OK

            def qf_upscaler_run(self, _h, r_ptr):
                import ctypes as _ct  # noqa: PLC0415

                rp = _ct.cast(r_ptr, _ct.POINTER(qfc.QFUpscalerRunParams)).contents
                state["run_params"].append(
                    {
                        "in_dims": tuple(int(rp.in_dims[i]) for i in range(5)),
                        "target_h": int(rp.target_latent_h),
                        "target_w": int(rp.target_latent_w),
                        "in_dtype": int(rp.in_dtype),
                        "out_dtype": int(rp.out_dtype),
                        "sharpness": int(rp.sharpness),
                        "chunk_t": int(rp.chunk_t),
                        "producer_stream": int(rp.producer_stream),
                    }
                )
                if run_status != 0:
                    return int(run_status)
                dt_map = {
                    int(qfc.QF_DTYPE_FP32): torch.float32,
                    int(qfc.QF_DTYPE_FP16): torch.float16,
                    int(qfc.QF_DTYPE_BF16): torch.bfloat16,
                }
                out_dt = dt_map[int(rp.out_dtype)]
                b, c, t, _ih, _iw = (int(rp.in_dims[i]) for i in range(5))
                shape = (b, c, t, int(rp.target_latent_h), int(rp.target_latent_w))
                val = float("nan") if poison_nan else float(fill_value)
                buf = torch.full(shape, val, dtype=out_dt).contiguous()
                nbytes = min(int(rp.latent_out_capacity), int(buf.numel()) * int(buf.element_size()))
                _ct.memmove(int(rp.latent_out), int(buf.data_ptr()), nbytes)
                return qfc.QF_OK

            def qf_upscaler_destroy(self, handle):
                state["destroyed"].append(int(getattr(handle, "value", handle) or 0))

        return _MockLib(), state

    def test_native_upscaler_ok_execution_and_dtype_modes(self):
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        env = _get_comfy_env()
        norm_mean = torch.tensor(env["minimax_vae"].LATENTS_MEAN, dtype=torch.float32).view(1, -1, 1, 1, 1)
        norm_std = torch.tensor(env["minimax_vae"].LATENTS_STD, dtype=torch.float32).view(1, -1, 1, 1, 1)
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float16)

        with tempfile.TemporaryDirectory() as tmp_up:
            up_file = Path(tmp_up) / "upscaler.safetensors"
            up_file.write_bytes(b"upscaler")
            for mode, native_bf16, exp_cfg_dt, exp_qf_dt in (
                ("auto", True, "bf16", 2),
                ("auto", False, "fp32", 0),
                ("fp32", True, "fp32", 0),
                ("bf16", True, "bf16", 2),
                ("bf16", False, "fp16", 1),
                ("fp16", True, "fp16", 1),
            ):
                with self.subTest(dtype_mode=mode, native_bf16=native_bf16):
                    up_mod.clear_native_upscaler_cache()
                    lib, st = self._make_mock_lib(qfc, fill_value=0.25)
                    soft_empties = []
                    mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: soft_empties.append(1))
                    torch_proxy = self._make_torch_proxy()
                    with (
                        mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": mode}),
                        mock.patch.object(qfe, "has_ready_so", return_value=True),
                        mock.patch.object(qfe, "load_lib", return_value=lib),
                        mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                        mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                        mock.patch.object(qfe, "device_supports_native_bf16", return_value=native_bf16),
                    ):
                        out = up_mod._try_native_upscale_video_latent(
                            video,
                            8,
                            12,
                            str(up_file),
                            sharpness=3,
                            enable_chunking=True,
                            chunk_frames=2,
                            dev=types.SimpleNamespace(type="cuda", index=0),
                            mm_mod=mm_mod,
                            torch_mod=torch_proxy,
                        )
                    self.assertIsNotNone(out)
                    self.assertEqual(tuple(out.shape), (1, c, 2, 8, 12))
                    self.assertEqual(out.dtype, torch.float16)
                    expected = (0.25 * norm_std + norm_mean).expand(1, c, 2, 8, 12).to(torch.float16)
                    self.assertTrue(torch.allclose(out, expected, atol=2e-2, rtol=2e-2))
                    self.assertEqual(st["create_configs"][0]["compute_dtype"], exp_cfg_dt)
                    self.assertEqual(st["run_params"][0]["in_dtype"], exp_qf_dt)
                    self.assertEqual(st["run_params"][0]["out_dtype"], exp_qf_dt)
                    self.assertEqual(st["run_params"][0]["sharpness"], 3)
                    self.assertEqual(st["run_params"][0]["chunk_t"], 2)
                    self.assertEqual(st["run_params"][0]["producer_stream"], 0xCAFE)
                    self.assertEqual(len(st["destroyed"]), 0)
                    self.assertEqual(len(soft_empties), 0)
                    up_mod.clear_native_upscaler_cache()
                    self.assertEqual(len(st["destroyed"]), 1)

        # Invalid QF_UPSCALER_DTYPE rejected
        with mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "int8"}):
            with self.assertRaises(ValueError):
                up_mod._resolve_upscaler_env_dtype(types.SimpleNamespace(type="cuda", index=0), torch)

    def test_native_upscaler_backend_policies_and_fallback(self):
        import qf_engine as qfe  # noqa: PLC0415

        _get_comfy_env()
        x = torch.zeros((1, 48, 2, 4, 6), dtype=torch.float32)
        cuda_dev = types.SimpleNamespace(type="cuda", index=0)
        cpu_dev = types.SimpleNamespace(type="cpu", index=None)

        # python mode short-circuits without touching qf_engine
        with (
            mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "python"}),
            mock.patch.object(qfe, "has_ready_so", return_value=True),
            mock.patch.object(qfe, "load_lib", side_effect=RuntimeError("sentinel")) as mock_load_lib,
        ):
            self.assertIsNone(
                up_mod._try_native_upscale_video_latent(
                    x,
                    8,
                    12,
                    "/tmp/u.safetensors",
                    sharpness=1,
                    enable_chunking=False,
                    chunk_frames=None,
                    dev=cuda_dev,
                    mm_mod=None,
                    torch_mod=self._make_torch_proxy(),
                )
            )
            mock_load_lib.assert_not_called()

        # auto mode skips gracefully when native engine is not ready
        with (
            mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto"}),
            mock.patch.object(qfe, "has_ready_so", return_value=False),
        ):
            self.assertIsNone(
                up_mod._try_native_upscale_video_latent(
                    x,
                    8,
                    12,
                    "/tmp/u.safetensors",
                    sharpness=1,
                    enable_chunking=False,
                    chunk_frames=None,
                    dev=cuda_dev,
                    mm_mod=None,
                    torch_mod=self._make_torch_proxy(),
                )
            )

        # native mode fails closed on CPU device & invalid backend
        with mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "native"}):
            with self.assertRaises(RuntimeError):
                up_mod._try_native_upscale_video_latent(
                    x,
                    8,
                    12,
                    "/tmp/u.safetensors",
                    sharpness=1,
                    enable_chunking=False,
                    chunk_frames=None,
                    dev=cpu_dev,
                    mm_mod=None,
                    torch_mod=self._make_torch_proxy(),
                )
        with mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "vulkan"}):
            with self.assertRaises(ValueError):
                up_mod._resolve_upscaler_env_backend()

    def test_native_upscaler_unsupported_auto_vs_native(self):
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float32)

        for backend, expect_raise in (("auto", False), ("native", True)):
            lib, st = self._make_mock_lib(qfc, run_status=qfc.QF_ERR_UNSUPPORTED, last_err_msg=b"tile unsupported")
            soft_empties = []
            mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: soft_empties.append(1))
            with (
                mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": backend, "QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.object(qfe, "has_ready_so", return_value=True),
                mock.patch.object(qfe, "load_lib", return_value=lib),
                mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
            ):
                if expect_raise:
                    with self.assertRaisesRegex(RuntimeError, "qf_upscaler_run unsupported"):
                        up_mod._try_native_upscale_video_latent(
                            video,
                            8,
                            12,
                            "/tmp/u.safetensors",
                            sharpness=1,
                            enable_chunking=False,
                            chunk_frames=None,
                            dev=types.SimpleNamespace(type="cuda", index=0),
                            mm_mod=mm_mod,
                            torch_mod=self._make_torch_proxy(),
                        )
                else:
                    res = up_mod._try_native_upscale_video_latent(
                        video,
                        8,
                        12,
                        "/tmp/u.safetensors",
                        sharpness=1,
                        enable_chunking=False,
                        chunk_frames=None,
                        dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=mm_mod,
                        torch_mod=self._make_torch_proxy(),
                    )
                    self.assertIsNone(res)
            self.assertEqual(len(st["destroyed"]), 1)
            self.assertEqual(len(soft_empties), 1)

    def test_native_upscaler_nonfinite_output_rejected(self):
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float32)
        lib, st = self._make_mock_lib(qfc, poison_nan=True)
        soft_empties = []
        mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: soft_empties.append(1))
        with (
            mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
            mock.patch.object(qfe, "has_ready_so", return_value=True),
            mock.patch.object(qfe, "load_lib", return_value=lib),
            mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
            mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                up_mod._try_native_upscale_video_latent(
                    video,
                    8,
                    12,
                    "/tmp/u.safetensors",
                    sharpness=1,
                    enable_chunking=False,
                    chunk_frames=None,
                    dev=types.SimpleNamespace(type="cuda", index=0),
                    mm_mod=mm_mod,
                    torch_mod=self._make_torch_proxy(),
                )
        self.assertEqual(len(st["destroyed"]), 1)
        self.assertEqual(len(soft_empties), 1)

    def test_native_upscaler_run_auth_failure_emits_guidance(self):
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float32)
        secret = "qf_" + "0123456789abcdef" * 4
        msg = (
            f"[QF_GUIDANCE:INVALID_API_KEY] Rejected token {secret} "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        ).encode("utf-8")
        lib, st = self._make_mock_lib(qfc, run_status=qfc.QF_ERR_AUTH, last_err_msg=msg)
        emitted = []
        srv_mod = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, data: emitted.append((ev, data)))
            )
        )
        soft_empties = []
        mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: soft_empties.append(1))
        with (
            mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
            mock.patch.dict(sys.modules, {"server": srv_mod}),
            mock.patch.object(qfe, "has_ready_so", return_value=True),
            mock.patch.object(qfe, "load_lib", return_value=lib),
            mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
            mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                up_mod._try_native_upscale_video_latent(
                    video,
                    8,
                    12,
                    "/tmp/u.safetensors",
                    sharpness=1,
                    enable_chunking=False,
                    chunk_frames=None,
                    dev=types.SimpleNamespace(type="cuda", index=0),
                    mm_mod=mm_mod,
                    torch_mod=self._make_torch_proxy(),
                )
        err = str(ctx.exception)
        self.assertTrue(err.startswith("[QF_GUIDANCE:INVALID_API_KEY]"), err)
        self.assertNotIn(secret, err)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0][0], "quantfunc.auth_guidance")
        self.assertNotIn(secret, emitted[0][1]["message"])
        self.assertEqual(len(st["destroyed"]), 1)
        self.assertEqual(len(soft_empties), 1)

    def test_native_upscaler_parallel_config_propagation(self):
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float32)
        seen_devices = []
        lib, st = self._make_mock_lib(qfc, fill_value=0.1)
        mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: None)
        par_cfg = {"devices": [1, 2], "strategy": "auto", "vae_strategy": "auto"}
        with (
            mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
            mock.patch.object(torch.cuda, "device_count", return_value=4),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
            mock.patch.object(qfe, "has_ready_so", return_value=True),
            mock.patch.object(qfe, "load_lib", return_value=lib),
            mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
            mock.patch.object(qfe, "engine_version_tuple", return_value=(0, 0, 28)),
            mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
        ):
            out = up_mod._try_native_upscale_video_latent(
                video,
                8,
                12,
                "/tmp/u.safetensors",
                sharpness=1,
                enable_chunking=False,
                chunk_frames=None,
                dev=types.SimpleNamespace(type="cuda", index=0),
                mm_mod=mm_mod,
                torch_mod=self._make_torch_proxy(seen_devices),
                parallel_config=par_cfg,
            )
        self.assertIsNotNone(out)
        self.assertEqual(st["create_devs"], [1])
        self.assertEqual(seen_devices, [("cuda", 1)])
        self.assertEqual(st["create_configs"][0]["parallel"]["devices"], [1, 2])
        up_mod.clear_native_upscaler_cache()

    def test_cached_upscaler_loaded_inside_inference_mode_produces_non_inference_params(self):
        """v0.0.22 hotfix: _load_cached_upscaler inside torch.inference_mode() yields non-inference, non-grad params."""
        up_mod.clear_upscaler_cache()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "inf_mode_upscaler.safetensors"
            _save_safetensors(p, _make_tiny_state_dict(seed=77, dtype=torch.float32))
            with torch.inference_mode():
                model = up_mod._load_cached_upscaler(str(p), 24, torch.float32)
            params = list(model.parameters())
            self.assertGreater(len(params), 0)
            for param in params:
                self.assertFalse(param.is_inference(), "cached upscaler parameter must not be an inference tensor")
                self.assertFalse(param.requires_grad, "cached upscaler parameter must have requires_grad=False")
            # Outside inference_mode(), moving and executing the cached model MUST succeed cleanly.
            model.to(device="cpu", dtype=torch.float32)
            x = torch.randn(1, 24, 2, 4, 6, dtype=torch.float32)
            with torch.no_grad():
                y = model(x, target_hw=(6, 9), enable_chunking=False, tier=1)
            self.assertEqual(tuple(y.shape), (1, 24, 2, 6, 9))
            self.assertFalse(y.is_inference())
        up_mod.clear_upscaler_cache()

    def test_upscale_video_latent_inside_inference_mode_wraps_runtime_to_moves(self):
        """v0.0.22 hotfix: runtime model.to(dev)/model.to('cpu') in upscale_video_latent runs outside inference_mode."""
        up_mod.clear_upscaler_cache()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "inf_mode_runtime_upscaler.safetensors"
            _save_safetensors(p, _make_tiny_state_dict(seed=91, dtype=torch.float32))
            env = _get_comfy_env()
            c = len(env["minimax_vae"].LATENTS_MEAN)
            video = torch.randn(1, c, 2, 4, 6, dtype=torch.float32)

            # Preload cached model, then spy on .to() to verify inference_mode is disabled during runtime moves
            cached = up_mod._load_cached_upscaler(str(p), c, torch.float32)
            to_inf_states = []
            orig_to = cached.to

            def _spy_to(dest, *args, **kwargs):
                to_inf_states.append(bool(torch.is_inference_mode_enabled()))
                if dest is fake_dev:
                    return cached
                return orig_to("cpu")

            orig_tensor_to = torch.Tensor.to

            def _patched_tensor_to(self_t, *a, **kw):
                if kw.get("device") is fake_dev:
                    kw = dict(kw, device="cpu")
                if a and a[0] is fake_dev:
                    a = ("cpu",) + a[1:]
                return orig_tensor_to(self_t, *a, **kw)

            fake_dev = types.SimpleNamespace(type="cuda")
            mm_stub = types.SimpleNamespace(
                get_torch_device=lambda: fake_dev,
                free_memory=lambda *_a, **_kw: None,
                get_free_memory=lambda *_a, **_kw: 8 * 1024**3,
                soft_empty_cache=lambda: None,
            )
            with (
                mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.object(cached, "to", side_effect=_spy_to),
                mock.patch.object(torch.Tensor, "to", _patched_tensor_to),
                mock.patch.object(up_mod, "_try_native_upscale_video_latent", return_value=None),
                mock.patch.object(
                    up_mod,
                    "_get_minimax_norm_stats",
                    return_value=(torch.zeros(1, c, 1, 1, 1), torch.ones(1, c, 1, 1, 1)),
                ),
                mock.patch.dict(sys.modules, {"comfy.model_management": mm_stub}),
                mock.patch.object(sys.modules["comfy"], "model_management", mm_stub, create=True),
                torch.inference_mode(),
            ):
                y = up_mod.upscale_video_latent(
                    video,
                    target_h=8,
                    target_w=12,
                    model_path=str(p),
                    sharpness=1,
                    enable_chunking=False,
                )
            self.assertEqual(tuple(y.shape), (1, c, 2, 8, 12))
            self.assertEqual(to_inf_states, [False, False], "runtime model.to(dev)/to('cpu') must disable inference_mode")
            for param in cached.parameters():
                self.assertFalse(param.is_inference())
                self.assertFalse(param.requires_grad)
        up_mod.clear_upscaler_cache()

    def test_upscale_video_latent_keep_patchers_optional(self):
        """C08-N: Direct upscale_video_latent call remains backward compatible with default keep_patchers=None."""
        up_mod.clear_upscaler_cache()
        up_mod.clear_native_upscaler_cache()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "compat_upscaler.safetensors"
            _save_safetensors(p, _make_tiny_state_dict(seed=51, dtype=torch.float32))
            env = _get_comfy_env()
            c = len(env["minimax_vae"].LATENTS_MEAN)
            video = torch.randn(1, c, 2, 4, 6, dtype=torch.float32)
            fake_dev = torch.device("cpu")
            mm_stub = types.SimpleNamespace(
                get_torch_device=lambda: fake_dev,
                free_memory=lambda *_a, **_kw: None,
                get_free_memory=lambda *_a, **_kw: 8 * 1024**3,
                soft_empty_cache=lambda: None,
            )
            seen_kp = []

            def _spy_native(*_args, keep_patchers=None, **_kwargs):
                seen_kp.append(keep_patchers)
                return None

            with (
                mock.patch.object(up_mod, "_try_native_upscale_video_latent", side_effect=_spy_native),
                mock.patch.object(
                    up_mod,
                    "_get_minimax_norm_stats",
                    return_value=(torch.zeros(1, c, 1, 1, 1), torch.ones(1, c, 1, 1, 1)),
                ),
                mock.patch.dict(sys.modules, {"comfy.model_management": mm_stub}),
                mock.patch.object(sys.modules["comfy"], "model_management", mm_stub, create=True),
            ):
                y_default = up_mod.upscale_video_latent(
                    video,
                    target_h=8,
                    target_w=12,
                    model_path=str(p),
                    sharpness=1,
                    enable_chunking=False,
                )
                y_explicit = up_mod.upscale_video_latent(
                    video,
                    target_h=8,
                    target_w=12,
                    model_path=str(p),
                    sharpness=1,
                    enable_chunking=False,
                    keep_patchers=None,
                )
            self.assertEqual(tuple(y_default.shape), (1, c, 2, 8, 12))
            self.assertEqual(tuple(y_explicit.shape), (1, c, 2, 8, 12))
            self.assertEqual(seen_kp, [None, None])
        up_mod.clear_upscaler_cache()

    def test_native_upscaler_cache_lru_borrow_lock_and_deferred_destroy(self):
        """C09-P/M: LRU=2 cache reuse (0 extra create/soft_empty), entry.lock serialization, deferred destroy on active eviction."""
        import ctypes as _ct  # noqa: PLC0415
        import threading  # noqa: PLC0415
        import time  # noqa: PLC0415
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        up_mod.clear_native_upscaler_cache()
        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float32)

        state = {
            "next_h": 0x7001,
            "created_paths": [],
            "destroyed": [],
            "busy_hits": 0,
            "active_handles": set(),
            "run_count": 0,
        }
        guard_lock = threading.Lock()
        entered_busy = threading.Event()
        release_busy = threading.Event()

        class _LruMockLib:
            def qf_version(self):
                return b"0.0.29"

            def qf_auth_configure(self, _c):
                return qfc.QF_OK

            def qf_last_error(self):
                return b""

            def qf_default_upscaler_create_params(self):
                return qfc.QFUpscalerCreateParams(struct_size=_ct.sizeof(qfc.QFUpscalerCreateParams))

            def qf_default_upscaler_run_params(self):
                return qfc.QFUpscalerRunParams(struct_size=_ct.sizeof(qfc.QFUpscalerRunParams))

            def qf_upscaler_create(self, p_ptr, out_h):
                p = _ct.cast(p_ptr, _ct.POINTER(qfc.QFUpscalerCreateParams)).contents
                wpath = p.weights_path.decode("utf-8") if p.weights_path else ""
                with guard_lock:
                    hval = state["next_h"]
                    state["next_h"] += 1
                    state["created_paths"].append((wpath, hval))
                out_h._obj.value = hval
                return qfc.QF_OK

            def qf_upscaler_run(self, h, r_ptr):
                hid = int(getattr(h, "value", h) or 0)
                with guard_lock:
                    if hid in state["active_handles"]:
                        state["busy_hits"] += 1
                        return qfc.QF_ERR_BUSY
                    state["active_handles"].add(hid)
                    state["run_count"] += 1
                try:
                    if hid == 0x7001:
                        entered_busy.set()
                        release_busy.wait(timeout=2.0)
                    else:
                        time.sleep(0.02)
                    rp = _ct.cast(r_ptr, _ct.POINTER(qfc.QFUpscalerRunParams)).contents
                    b, ch, t, _ih, _iw = (int(rp.in_dims[i]) for i in range(5))
                    shape = (b, ch, t, int(rp.target_latent_h), int(rp.target_latent_w))
                    buf = torch.full(shape, 0.25, dtype=torch.float32).contiguous()
                    _ct.memmove(int(rp.latent_out), int(buf.data_ptr()), min(int(rp.latent_out_capacity), int(buf.numel()) * 4))
                    return qfc.QF_OK
                finally:
                    with guard_lock:
                        state["active_handles"].discard(hid)

            def qf_upscaler_destroy(self, handle):
                with guard_lock:
                    state["destroyed"].append(int(getattr(handle, "value", handle) or 0))

        lib = _LruMockLib()
        soft_empties = []
        mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: soft_empties.append(1))
        with tempfile.TemporaryDirectory() as tmp_lru:
            up_a_path = str(Path(tmp_lru) / "up_a.safetensors")
            up_b_path = str(Path(tmp_lru) / "up_b.safetensors")
            up_c_path = str(Path(tmp_lru) / "up_c.safetensors")
            for p_str in (up_a_path, up_b_path, up_c_path):
                Path(p_str).write_bytes(b"up")
            try:
                with (
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=lib),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                ):
                    # 1) Cache hit + no soft_empty_cache
                    release_busy.set()
                    out1 = up_mod._try_native_upscale_video_latent(
                        video, 8, 12, up_a_path, sharpness=1, enable_chunking=False,
                        chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                    )
                    out2 = up_mod._try_native_upscale_video_latent(
                        video, 8, 12, up_a_path, sharpness=1, enable_chunking=False,
                        chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                    )
                    self.assertIsNotNone(out1)
                    self.assertIsNotNone(out2)
                    self.assertEqual(len(state["created_paths"]), 1)
                    self.assertEqual(soft_empties, [])
                    self.assertEqual(state["destroyed"], [])

                    # 2) Concurrent same-key borrow serialized by entry.lock -> 0 busy hits
                    release_busy.clear()
                    errs = []

                    def _worker_same():
                        try:
                            up_mod._try_native_upscale_video_latent(
                                video, 8, 12, up_a_path, sharpness=1, enable_chunking=False,
                                chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                                mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                            )
                        except BaseException as exc:  # noqa: BLE001
                            errs.append(exc)

                    t1 = threading.Thread(target=_worker_same)
                    t2 = threading.Thread(target=_worker_same)
                    t1.start()
                    self.assertTrue(entered_busy.wait(timeout=2.0))
                    t2.start()
                    # Ensure t2 has borrowed up_a_path (in_use==2) before up_b/up_c,
                    # so LRU order is deterministically [up_a, up_b] and up_c always evicts 0x7001.
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with up_mod._NATIVE_UPSCALER_CACHE_LOCK:  # noqa: SLF001
                            if any(e.in_use >= 2 for e in up_mod._NATIVE_UPSCALER_CACHE.values()):  # noqa: SLF001
                                break
                        time.sleep(0.005)
                    else:
                        self.fail("t2 did not borrow cached up_a entry before eviction")
                    # While t1 & t2 hold up_a_path (handle 0x7001), evict it with up_b & up_c!
                    up_mod._try_native_upscale_video_latent(
                        video, 8, 12, up_b_path, sharpness=1, enable_chunking=False,
                        chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                    )
                    up_mod._try_native_upscale_video_latent(
                        video, 8, 12, up_c_path, sharpness=1, enable_chunking=False,
                        chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                    )
                    # Evicted active entry 0x7001 MUST NOT be destroyed before release_busy!
                    self.assertNotIn(0x7001, state["destroyed"])
                    release_busy.set()
                    t1.join(timeout=3.0)
                    t2.join(timeout=3.0)
                    self.assertEqual(errs, [])
                    self.assertEqual(state["busy_hits"], 0)
                    self.assertIn(0x7001, state["destroyed"])
                    self.assertLessEqual(len(up_mod._NATIVE_UPSCALER_CACHE), 2)
            finally:
                release_busy.set()
                up_mod.clear_native_upscaler_cache()
        self.assertGreaterEqual(len(state["destroyed"]), 3)

    def test_native_upscaler_cache_oom_evict_and_retry(self):
        """C09-N: Transient QF_ERR_OOM evicts/destroys handle, calls soft_empty_cache, retries once cleanly; persistent OOM raises."""
        import ctypes as _ct  # noqa: PLC0415
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        up_mod.clear_native_upscaler_cache()
        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float32)

        def _run_oom_scenario(*, fail_times):
            st = {"next_h": 0x8001, "runs": 0, "destroyed": [], "creates": 0}
            soft_empties = []

            class _OomLib:
                def qf_version(self):
                    return b"0.0.29"

                def qf_auth_configure(self, _c):
                    return qfc.QF_OK

                def qf_last_error(self):
                    return b"oom_injected"

                def qf_default_upscaler_create_params(self):
                    return qfc.QFUpscalerCreateParams(struct_size=_ct.sizeof(qfc.QFUpscalerCreateParams))

                def qf_default_upscaler_run_params(self):
                    return qfc.QFUpscalerRunParams(struct_size=_ct.sizeof(qfc.QFUpscalerRunParams))

                def qf_upscaler_create(self, _p, out_h):
                    st["creates"] += 1
                    hval = st["next_h"]
                    st["next_h"] += 1
                    out_h._obj.value = hval
                    return qfc.QF_OK

                def qf_upscaler_run(self, _h, r_ptr):
                    st["runs"] += 1
                    if st["runs"] <= fail_times:
                        return qfc.QF_ERR_OOM
                    rp = _ct.cast(r_ptr, _ct.POINTER(qfc.QFUpscalerRunParams)).contents
                    b, ch, t, _ih, _iw = (int(rp.in_dims[i]) for i in range(5))
                    shape = (b, ch, t, int(rp.target_latent_h), int(rp.target_latent_w))
                    buf = torch.full(shape, 0.25, dtype=torch.float32).contiguous()
                    _ct.memmove(int(rp.latent_out), int(buf.data_ptr()), min(int(rp.latent_out_capacity), int(buf.numel()) * 4))
                    return qfc.QF_OK

                def qf_upscaler_destroy(self, handle):
                    st["destroyed"].append(int(getattr(handle, "value", handle) or 0))

            mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: soft_empties.append(1))
            with tempfile.TemporaryDirectory() as tmp_oom:
                up_oom_path = str(Path(tmp_oom) / "up_oom.safetensors")
                Path(up_oom_path).write_bytes(b"oom")
                with (
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=_OomLib()),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                ):
                    return (
                        up_mod._try_native_upscale_video_latent(
                            video, 8, 12, up_oom_path, sharpness=1, enable_chunking=False,
                            chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                            mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                        ),
                        st,
                        soft_empties,
                    )

        try:
            out_ok, st_ok, soft_ok = _run_oom_scenario(fail_times=1)
            self.assertIsNotNone(out_ok)
            self.assertEqual(st_ok["creates"], 2)
            self.assertEqual(st_ok["runs"], 2)
            self.assertEqual(st_ok["destroyed"], [0x8001])
            self.assertEqual(len(soft_ok), 1)
            up_mod.clear_native_upscaler_cache()
            self.assertEqual(st_ok["destroyed"], [0x8001, 0x8002])

            with self.assertRaises(RuntimeError):
                _run_oom_scenario(fail_times=10)
            self.assertEqual(len(up_mod._NATIVE_UPSCALER_CACHE), 0)
        finally:
            up_mod.clear_native_upscaler_cache()

    def test_native_upscaler_create_oom_evicts_idle_and_poisoned_concurrent(self):
        """C09-P/N: create-OOM evicts idle entries & retries; poisoned concurrent handle skips run and avoids double VRAM alloc; __init__ clears native cache."""
        import ast as _ast  # noqa: PLC0415
        import ctypes as _ct  # noqa: PLC0415
        import threading  # noqa: PLC0415
        import time  # noqa: PLC0415
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        up_mod.clear_native_upscaler_cache()
        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        video = torch.randn((1, c, 2, 4, 6), dtype=torch.float32)

        # 1) Create-OOM evicts all idle native entries before retrying create
        st_c = {"next_h": 0x9101, "creates": [], "destroyed": [], "new_oom_once": True}

        class _CreateOomLib:
            def qf_version(self):
                return b"0.0.29"

            def qf_auth_configure(self, _c):
                return qfc.QF_OK

            def qf_last_error(self):
                return b"create_oom"

            def qf_default_upscaler_create_params(self):
                return qfc.QFUpscalerCreateParams(struct_size=_ct.sizeof(qfc.QFUpscalerCreateParams))

            def qf_default_upscaler_run_params(self):
                return qfc.QFUpscalerRunParams(struct_size=_ct.sizeof(qfc.QFUpscalerRunParams))

            def qf_upscaler_create(self, p_ptr, out_h):
                p = _ct.cast(p_ptr, _ct.POINTER(qfc.QFUpscalerCreateParams)).contents
                wpath = p.weights_path.decode("utf-8") if p.weights_path else ""
                st_c["creates"].append((wpath, list(st_c["destroyed"])))
                if wpath.endswith("up_new.safetensors") and st_c["new_oom_once"]:
                    st_c["new_oom_once"] = False
                    return qfc.QF_ERR_OOM
                hval = st_c["next_h"]
                st_c["next_h"] += 1
                out_h._obj.value = hval
                return qfc.QF_OK

            def qf_upscaler_run(self, _h, r_ptr):
                rp = _ct.cast(r_ptr, _ct.POINTER(qfc.QFUpscalerRunParams)).contents
                b, ch, t, _ih, _iw = (int(rp.in_dims[i]) for i in range(5))
                buf = torch.full((b, ch, t, int(rp.target_latent_h), int(rp.target_latent_w)), 0.25, dtype=torch.float32).contiguous()
                _ct.memmove(int(rp.latent_out), int(buf.data_ptr()), min(int(rp.latent_out_capacity), int(buf.numel()) * 4))
                return qfc.QF_OK

            def qf_upscaler_destroy(self, handle):
                st_c["destroyed"].append(int(getattr(handle, "value", handle) or 0))

        mm_mod = types.SimpleNamespace(soft_empty_cache=lambda: None)
        with tempfile.TemporaryDirectory() as tmp_coom:
            idle1_p = str(Path(tmp_coom) / "up_idle1.safetensors")
            idle2_p = str(Path(tmp_coom) / "up_idle2.safetensors")
            new_p = str(Path(tmp_coom) / "up_new.safetensors")
            for p_str in (idle1_p, idle2_p, new_p):
                Path(p_str).write_bytes(b"coom")
            try:
                with (
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=_CreateOomLib()),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                ):
                    for pth in (idle1_p, idle2_p):
                        self.assertIsNotNone(up_mod._try_native_upscale_video_latent(
                            video, 8, 12, pth, sharpness=1, enable_chunking=False,
                            chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                            mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                        ))
                    out_new = up_mod._try_native_upscale_video_latent(
                        video, 8, 12, new_p, sharpness=1, enable_chunking=False,
                        chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                    )
                self.assertIsNotNone(out_new)
                new_creates = [c for c in st_c["creates"] if c[0].endswith("up_new.safetensors")]
                self.assertEqual(len(new_creates), 2)
                self.assertEqual(set(new_creates[1][1]), {0x9101, 0x9102})
            finally:
                up_mod.clear_native_upscaler_cache()

        # 2) Poisoned concurrent handle: waiting thread skips run on poisoned handle & OOM thread does NOT double-allocate
        st_p = {"next_h": 0x9201, "creates": 0, "run_handles": [], "destroyed": []}
        plock = threading.Lock()
        t1_entered = threading.Event()

        class _PoisonLib:
            def qf_version(self):
                return b"0.0.29"

            def qf_auth_configure(self, _c):
                return qfc.QF_OK

            def qf_last_error(self):
                return b"oom_concurrent"

            def qf_default_upscaler_create_params(self):
                return qfc.QFUpscalerCreateParams(struct_size=_ct.sizeof(qfc.QFUpscalerCreateParams))

            def qf_default_upscaler_run_params(self):
                return qfc.QFUpscalerRunParams(struct_size=_ct.sizeof(qfc.QFUpscalerRunParams))

            def qf_upscaler_create(self, _p, out_h):
                with plock:
                    st_p["creates"] += 1
                    hval = st_p["next_h"]
                    st_p["next_h"] += 1
                out_h._obj.value = hval
                return qfc.QF_OK

            def qf_upscaler_run(self, h, r_ptr):
                hid = int(getattr(h, "value", h) or 0)
                with plock:
                    st_p["run_handles"].append(hid)
                    first_9201 = (hid == 0x9201 and sum(1 for x in st_p["run_handles"] if x == 0x9201) == 1)
                if first_9201:
                    t1_entered.set()
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with up_mod._NATIVE_UPSCALER_CACHE_LOCK:
                            if any(e.in_use >= 2 for e in up_mod._NATIVE_UPSCALER_CACHE.values()):
                                break
                        time.sleep(0.005)
                    time.sleep(0.05)
                    return qfc.QF_ERR_OOM
                rp = _ct.cast(r_ptr, _ct.POINTER(qfc.QFUpscalerRunParams)).contents
                b, ch, t, _ih, _iw = (int(rp.in_dims[i]) for i in range(5))
                buf = torch.full((b, ch, t, int(rp.target_latent_h), int(rp.target_latent_w)), 0.25, dtype=torch.float32).contiguous()
                _ct.memmove(int(rp.latent_out), int(buf.data_ptr()), min(int(rp.latent_out_capacity), int(buf.numel()) * 4))
                return qfc.QF_OK

            def qf_upscaler_destroy(self, handle):
                with plock:
                    st_p["destroyed"].append(int(getattr(handle, "value", handle) or 0))

        t1_err = []
        t2_out = []
        t2_err = []
        with tempfile.TemporaryDirectory() as tmp_poison:
            poison_p = str(Path(tmp_poison) / "up_poison.safetensors")
            Path(poison_p).write_bytes(b"poison")
            try:
                with (
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=_PoisonLib()),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                ):
                    def _w1():
                        try:
                            up_mod._try_native_upscale_video_latent(
                                video, 8, 12, poison_p, sharpness=1, enable_chunking=False,
                                chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                                mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                            )
                        except BaseException as exc:  # noqa: BLE001
                            t1_err.append(exc)

                    def _w2():
                        try:
                            t2_out.append(up_mod._try_native_upscale_video_latent(
                                video, 8, 12, poison_p, sharpness=1, enable_chunking=False,
                                chunk_frames=None, dev=types.SimpleNamespace(type="cuda", index=0),
                                mm_mod=mm_mod, torch_mod=self._make_torch_proxy(),
                            ))
                        except BaseException as exc:  # noqa: BLE001
                            t2_err.append(exc)

                    th1 = threading.Thread(target=_w1)
                    th2 = threading.Thread(target=_w2)
                    th1.start()
                    self.assertTrue(t1_entered.wait(timeout=2.0))
                    th2.start()
                    th1.join(timeout=3.0)
                    th2.join(timeout=3.0)
                self.assertEqual(len(t1_err), 1)
                self.assertEqual(t2_err, [])
                self.assertEqual(len(t2_out), 1)
                self.assertIsNotNone(t2_out[0])
                self.assertEqual(st_p["creates"], 2)
                self.assertEqual(st_p["run_handles"], [0x9201, 0x9202])
                self.assertIn(0x9201, st_p["destroyed"])
            finally:
                up_mod.clear_native_upscaler_cache()

        # 3) __init__._clear_upscaler_cache_safe invokes clear_native_upscaler_cache even if clear_upscaler_cache raises
        init_src = read_logical_source(PLUGIN_ROOT, "__init__.py")
        tree = _ast.parse(init_src, filename=str(INIT_PATH))
        fn_node = next(n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name == "_clear_upscaler_cache_safe")
        fn_mod = _ast.Module(body=[fn_node], type_ignores=[])
        cleared = []

        def _boom_py_clear():
            cleared.append("py")
            raise RuntimeError("py clear boom")

        stub_up = types.SimpleNamespace(
            clear_upscaler_cache=_boom_py_clear,
            clear_native_upscaler_cache=lambda: cleared.append("native"),
        )
        ns = {
            "_IMPORT_OK": True,
            "qfh3up": stub_up,
            "_log": types.SimpleNamespace(warning=lambda *_a, **_kw: None),
            "_loaded_submodule": lambda _name: None,
            "_qf_fac_n": types.SimpleNamespace(root_package=lambda _p: ""),
            "__package__": "",
        }
        exec(compile(fn_mod, str(INIT_PATH), "exec"), ns)  # noqa: S102
        ns["_clear_upscaler_cache_safe"]()
        self.assertEqual(cleared, ["py", "native"])

    def test_host_norm_stats_value_error_does_not_poison_cached_native_upscaler(self):
        """CI-CR #2: invalid host norm stats raises ValueError BEFORE borrowing/poisoning a healthy cached handle."""
        import qf_capi as qfc  # noqa: PLC0415
        import qf_engine as qfe  # noqa: PLC0415

        up_mod.clear_upscaler_cache()
        up_mod.clear_native_upscaler_cache()
        env = _get_comfy_env()
        c = len(env["minimax_vae"].LATENTS_MEAN)
        lib, st = self._make_mock_lib(qfc)
        torch_proxy = self._make_torch_proxy()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "healthy_upscaler.safetensors"
            _save_safetensors(p, _make_tiny_state_dict(seed=63, dtype=torch.float32))
            mm_stub = types.SimpleNamespace(
                get_torch_device=lambda: torch.device("cuda", 0),
                free_memory=lambda *_a, **_kw: None,
                soft_empty_cache=lambda: None,
            )
            try:
                with (
                    mock.patch.object(up_mod, "_qfe", qfe),
                    mock.patch.object(up_mod, "_qfc", qfc),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=lib),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=0),
                    mock.patch.object(qfe, "_sync_native_auth_config", return_value=None),
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "native"}, clear=False),
                ):
                    ok_video = torch.zeros(1, c, 2, 4, 6, dtype=torch.float32)
                    y1 = up_mod._try_native_upscale_video_latent(
                        ok_video, 8, 12, str(p), sharpness=1, enable_chunking=False, chunk_frames=None,
                        dev=torch.device("cuda", 0), mm_mod=mm_stub, torch_mod=torch_proxy,
                    )
                    self.assertIsNotNone(y1)
                    self.assertEqual(len(st["create_devs"]), 1)
                    self.assertEqual(st["destroyed"], [])

                    bad_video = torch.zeros(1, c + 3, 2, 4, 6, dtype=torch.float32)
                    with self.assertRaisesRegex(ValueError, "LATENTS_MEAN"):
                        up_mod._try_native_upscale_video_latent(
                            bad_video, 8, 12, str(p), sharpness=1, enable_chunking=False, chunk_frames=None,
                            dev=torch.device("cuda", 0), mm_mod=mm_stub, torch_mod=torch_proxy,
                        )
                    self.assertEqual(st["destroyed"], [])
                    y2 = up_mod._try_native_upscale_video_latent(
                        ok_video, 8, 12, str(p), sharpness=1, enable_chunking=False, chunk_frames=None,
                        dev=torch.device("cuda", 0), mm_mod=mm_stub, torch_mod=torch_proxy,
                    )
                    self.assertIsNotNone(y2)
                    self.assertEqual(len(st["create_devs"]), 1)
                    self.assertEqual(st["destroyed"], [])
            finally:
                up_mod.clear_native_upscaler_cache()

    def test_mutation_m_c09_native_upscaler_lock_poison_and_oom_caught(self):
        """M-C09: dropping entry.lock, entry.poisoned check, or destroyed gate deterministically fails tests."""
        orig_src = MODULE_PATH.read_text(encoding="utf-8")
        cases = (
            ("with entry.lock:", "with __import__('contextlib').nullcontext():", "test_native_upscaler_cache_lru_borrow_lock_and_deferred_destroy"),
            ("if entry.poisoned:", "if False:", "test_native_upscaler_create_oom_evicts_idle_and_poisoned_concurrent"),
            ("if retry_oom and destroyed:", "if retry_oom:", "test_native_upscaler_create_oom_evicts_idle_and_poisoned_concurrent"),
        )
        for target, repl, test_name in cases:
            self.assertEqual(orig_src.count(target), 1, target)
            mut_src = orig_src.replace(target, repl, 1)
            mut_mod = types.ModuleType(f"qf_internal.vsr._qf_h3_latent_upscaler_mut_{abs(hash(target))}")
            mut_mod.__file__ = str(MODULE_PATH)
            mut_mod.__package__ = "qf_internal.vsr"
            with mock.patch("atexit.register"):
                exec(compile(mut_src, str(MODULE_PATH), "exec"), mut_mod.__dict__)  # noqa: S102
            try:
                with mock.patch.object(sys.modules[__name__], "up_mod", mut_mod):
                    with self.assertRaises((AssertionError, RuntimeError)):
                        self.__class__(test_name).debug()
            finally:
                mut_mod.clear_native_upscaler_cache()


if __name__ == "__main__":
    unittest.main()
