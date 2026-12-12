#!/usr/bin/env python3
"""Comprehensive 66-test suite (T01-T66) for standalone qf_checkpoint_convert.py.

Covers all positive, negative, boundary, security, dialect, architecture, CUDA parity,
full CR Round 1 branch coverage (T56-T62), Windows cross-platform compatibility (T64-T66),
and 9 real executable unittest.mock.patch mutation tests (T32-T38, T55, T63), plus live
cross-validation with ComfyUI-QuantFunc's qf_file_hints.verify_checkpoint_header_for_family.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import warnings

import torch

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_DIR = TESTS_DIR.parent
SCRIPT_DIR = PLUGIN_DIR / "scripts"
for _p in (SCRIPT_DIR, PLUGIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import qf_checkpoint_convert as qcc  # noqa: E402
import qf_file_hints  # noqa: E402

_CONVROT_MIXED_FMT = bytes.fromhex("636f6e76726f745f77346134").decode("ascii")


# ---------------------------------------------------------------------------
# Pure-torch / stdlib safetensors test fixture helpers
# ---------------------------------------------------------------------------

def write_safetensors(
    path: Path | str,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a valid safetensors file from {name: (dtype, shape, raw_bytes)}."""
    p = Path(path)
    hdr: dict[str, object] = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    cursor = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        expected = math.prod(shape) * qcc.DTYPE_NBYTES[dtype]
        assert len(raw) == expected, f"{name}: len {len(raw)} != {expected}"
        hdr[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(p, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for ch in chunks:
            fh.write(ch)
    return p


def pack_tensor(t: torch.Tensor, dtype_name: str) -> tuple[str, tuple[int, ...], bytes]:
    dt = qcc._torch_dtype(torch, dtype_name)
    tc = t.detach().cpu().to(dtype=dt).contiguous()
    return (dtype_name, tuple(tc.shape), qcc.tensor_to_bytes(tc))


def pack_comfy_quant(obj: dict[str, object], trailing_nuls: int = 0) -> tuple[str, tuple[int, ...], bytes]:
    raw = json.dumps(obj).encode("utf-8") + (b"\x00" * trailing_nuls)
    return ("U8", (len(raw),), raw)


def read_all_tensors(path: Path | str) -> tuple[dict[str, qcc.TensorInfo], dict[str, str], dict[str, bytes]]:
    fh, st = qcc.open_regular_file_nonblock(str(path))
    with fh:
        tensors, meta, data_start = qcc.read_safetensors_header(fh, st.st_size, path=str(path))
        raws: dict[str, bytes] = {}
        for k, info in tensors.items():
            fh.seek(data_start + info.begin)
            raws[k] = fh.read(info.nbytes)
        return tensors, meta, raws


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = qcc.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def make_krea2_dense_tensors(
    seed: int = 0,
    dtype_name: str = "BF16",
    n_out: int = 256,
    k_in: int = 512,
    wrapper: str = "",
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    gen = torch.Generator().manual_seed(seed)
    w_wq = torch.randn((n_out, k_in), generator=gen, dtype=torch.float32) * 0.1
    w_gate = torch.randn((n_out, k_in), generator=gen, dtype=torch.float32) * 0.1
    w_txt = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.1
    b_wq = torch.randn((n_out,), generator=gen, dtype=torch.float32) * 0.05
    return {
        f"{wrapper}blocks.0.attn.wq.weight": pack_tensor(w_wq, dtype_name),
        f"{wrapper}blocks.0.attn.wq.bias": pack_tensor(b_wq, "F32"),
        f"{wrapper}blocks.0.mlp.gate.weight": pack_tensor(w_gate, dtype_name),
        f"{wrapper}txtfusion.projector.weight": pack_tensor(w_txt, dtype_name),
    }


def make_canonical_int8_slot(
    w_f32: torch.Tensor,
    slot: str,
    *,
    scale_suffix: str = ".weight_scale",
    scale_dtype: str = "F32",
    scale_shape_mode: str = "2d",
    cq_obj: dict[str, object] | None = None,
    include_cq: bool = True,
    trailing_nuls: int = 0,
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    q, s = qcc.quantize_convrot256_chunk(w_f32, device=torch.device("cpu"))
    if scale_shape_mode == "1d":
        s_out = s.reshape(-1)
    elif scale_shape_mode == "scalar":
        s_out = s.mean().reshape(())
    elif scale_shape_mode == "1x1":
        s_out = s.mean().reshape(1, 1)
    else:
        s_out = s
    res: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        f"{slot}.weight": pack_tensor(q, "I8"),
        f"{slot}{scale_suffix}": pack_tensor(s_out, scale_dtype),
    }
    if include_cq:
        if cq_obj is None and trailing_nuls == 0:
            res[f"{slot}.comfy_quant"] = ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES)
        else:
            obj = cq_obj if cq_obj is not None else {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": 256,
            }
            res[f"{slot}.comfy_quant"] = pack_comfy_quant(obj, trailing_nuls=trailing_nuls)
    return res


def quantize_fp8_tensor(
    w_f32: torch.Tensor,
    fp8_dtype: str = "F8_E4M3",
    scale_mode: str = "per_row_2d",
    block_hw: tuple[int, int] = (128, 128),
) -> tuple[torch.Tensor, torch.Tensor]:
    max_fp8 = 448.0 if fp8_dtype == "F8_E4M3" else 57344.0
    dt = qcc._torch_dtype(torch, fp8_dtype)
    n_out, k_in = w_f32.shape
    if scale_mode == "scalar":
        s = (w_f32.abs().max() / max_fp8).clamp(min=1e-12).reshape(())
        q = (w_f32 / s).to(dt)
        return q, s
    if scale_mode in ("per_row_1d", "per_row_2d"):
        s = (w_f32.abs().max(dim=1, keepdim=True).values / max_fp8).clamp(min=1e-12)
        q = (w_f32 / s).to(dt)
        return q, (s.reshape(-1) if scale_mode == "per_row_1d" else s)
    if scale_mode == "per_col":
        s = (w_f32.abs().max(dim=0, keepdim=True).values / max_fp8).clamp(min=1e-12)
        q = (w_f32 / s).to(dt)
        return q, s
    if scale_mode == "per_k_group":
        g_k = 128
        n_g = k_in // g_k
        w_g = w_f32.reshape(n_out, n_g, g_k)
        s = (w_g.abs().max(dim=-1).values / max_fp8).clamp(min=1e-12)
        q = (w_f32 / s.repeat_interleave(g_k, dim=-1)).to(dt)
        return q, s
    if scale_mode == "blockwise":
        bh, bw = block_hw
        n_b = math.ceil(n_out / bh)
        k_b = math.ceil(k_in / bw)
        s = torch.empty((n_b, k_b), dtype=torch.float32)
        q = torch.empty((n_out, k_in), dtype=dt)
        for bi in range(n_b):
            r0, r1 = bi * bh, min(n_out, (bi + 1) * bh)
            for bj in range(k_b):
                c0, c1 = bj * bw, min(k_in, (bj + 1) * bw)
                blk = w_f32[r0:r1, c0:c1]
                sb = (blk.abs().max() / max_fp8).clamp(min=1e-12)
                s[bi, bj] = sb
                q[r0:r1, c0:c1] = (blk / sb).to(dt)
        return q, s
    raise ValueError(scale_mode)


# ---------------------------------------------------------------------------
# T01: Math & ConvRot Orthogonal Basis
# ---------------------------------------------------------------------------

class TestMath(unittest.TestCase):
    def test_convrot_basis_properties_and_h16_equiv(self) -> None:
        """T01: Regular ConvRot H256 symmetry, orthogonality, non-Walsh, and h16DiamondIsNeg 2-step equiv."""
        qcc._ROT_CACHE.clear()
        h256 = qcc.build_convrot_basis(256, device="cpu")
        self.assertEqual(tuple(h256.shape), (256, 256))
        self.assertEqual(h256.dtype, torch.float32)
        # Symmetric
        self.assertLess(float((h256 - h256.T).abs().max().item()), 1e-7)
        # Orthogonal: H @ H.T == I
        eye = torch.eye(256, dtype=torch.float32)
        self.assertLess(float((h256 @ h256.T - eye).abs().max().item()), 1e-6)
        # Distinct from Walsh basis (H4 row 0 has -1 at col 3, Walsh has all +1)
        h4 = qcc.build_convrot_basis(4, device="cpu") * 2.0
        self.assertLess(float(h4[0, 3].item()), 0.0)
        # Two-step 16x16 equivalence with h16DiamondIsNeg (H16 = H4 kron H4)
        h16 = qcc.build_convrot_basis(16, device="cpu") * 4.0  # unnormalized +/-1
        gen = torch.Generator().manual_seed(123)
        x = torch.randn((8, 256), generator=gen, dtype=torch.float32)
        y_direct = x @ h256
        x16 = x.reshape(8, 16, 16)
        y_2step = (torch.matmul(torch.matmul(h16, x16), h16.T) / 16.0).reshape(8, 256)
        self.assertLess(float((y_direct - y_2step).abs().max().item()), 1e-5)
        # Also verify other valid powers of 4
        for gs in (4, 16, 64, 1024):
            hg = qcc.build_convrot_basis(gs, device="cpu")
            self.assertLess(float((hg @ hg.T - torch.eye(gs)).abs().max().item()), 1e-5)


# ---------------------------------------------------------------------------
# T02 - T06, T49: Mode A (Float & FP8)
# ---------------------------------------------------------------------------

class TestModeA(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_modea_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_dense_bf16_fp16_fp32_to_canonical(self) -> None:
        """T02: BF16 / FP16 / FP32 dense inputs convert to canonical INT8 ConvRot."""
        for dt_name in ("BF16", "F16", "F32"):
            src = self.tmp / f"krea2_{dt_name}.safetensors"
            dst = self.tmp / f"krea2_{dt_name}_out.safetensors"
            in_t = make_krea2_dense_tensors(seed=1, dtype_name=dt_name)
            write_safetensors(src, in_t)

            rc, out, err = run_cli([
                "--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"
            ])
            self.assertEqual(rc, 0, f"{dt_name} failed: {err}")
            rep = json.loads(out)
            self.assertTrue(rep["verify"]["passed"])
            self.assertGreaterEqual(rep["verify"]["min_cos_sim_fp32_act"], 0.999)

            out_t, _meta, out_raw = read_all_tensors(dst)
            for slot in ("blocks.0.attn.wq", "blocks.0.mlp.gate"):
                self.assertEqual(out_t[f"{slot}.weight"].dtype, "I8")
                self.assertEqual(out_t[f"{slot}.weight_scale"].dtype, "F32")
                self.assertEqual(out_t[f"{slot}.weight_scale"].shape, (256, 1))
                self.assertEqual(out_raw[f"{slot}.comfy_quant"], qcc.CANONICAL_COMFY_QUANT_BYTES)
                q_t = qcc.bytes_to_tensor(out_raw[f"{slot}.weight"], "I8", (256, 512))
                s_t = qcc.bytes_to_tensor(out_raw[f"{slot}.weight_scale"], "F32", (256, 1))
                self.assertGreaterEqual(int(q_t.min().item()), -127)
                self.assertLessEqual(int(q_t.max().item()), 127)
                self.assertTrue((s_t >= 1e-30).all())
            # Must-stay-dense retained original dtype and exact bytes
            self.assertEqual(out_t["txtfusion.projector.weight"].dtype, dt_name)
            self.assertEqual(out_raw["txtfusion.projector.weight"], in_t["txtfusion.projector.weight"][2])
            self.assertNotIn("txtfusion.projector.comfy_quant", out_t)
            qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")

    def test_fp8_all_scale_layouts_and_e5m2(self) -> None:
        """T03: FP8 scaled across all 5 scale layouts + F8_E4M3 & F8_E5M2."""
        gen = torch.Generator().manual_seed(7)
        layouts = [
            ("blocks.0.attn.wq", "F8_E4M3", "scalar", ".weight_scale"),
            ("blocks.0.attn.wk", "F8_E4M3", "per_row_1d", ".scale_weight"),
            ("blocks.0.attn.wv", "F8_E4M3", "per_row_2d", ".weight_scales"),
            ("blocks.0.attn.gate", "F8_E4M3", "per_col", ".scales"),
            ("blocks.0.attn.wo", "F8_E4M3", "per_k_group", ".weight_scale"),
            ("blocks.0.mlp.gate", "F8_E4M3", "blockwise", ".weight_scale_inv"),
            ("blocks.0.mlp.up", "F8_E5M2", "per_row_2d", ".weight_scale"),
        ]
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        }
        qmeta_layers: dict[str, object] = {}
        for slot, fp8_dt, mode, sfx in layouts:
            w = torch.randn((256, 512), generator=gen, dtype=torch.float32) * 0.2
            q, s = quantize_fp8_tensor(w, fp8_dtype=fp8_dt, scale_mode=mode)
            tensors[f"{slot}.weight"] = pack_tensor(q, fp8_dt)
            tensors[f"{slot}{sfx}"] = pack_tensor(s, "F32")
            tensors[f"{slot}.input_scale"] = pack_tensor(torch.tensor(1.0), "F32")
            tensors[f"{slot}.scaled_fp8"] = pack_tensor(torch.zeros((0,)), "BF16")
            qmeta_layers[slot] = {"format": "float8_e4m3fn" if fp8_dt == "F8_E4M3" else "float8_e5m2"}

        src = self.tmp / "fp8_all.safetensors"
        dst = self.tmp / "fp8_all_out.safetensors"
        write_safetensors(src, tensors, metadata={"_quantization_metadata": json.dumps({"layers": qmeta_layers})})

        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertTrue(rep["verify"]["passed"])
        out_t, out_meta, _ = read_all_tensors(dst)
        self.assertNotIn("_quantization_metadata", out_meta)
        self.assertEqual([k for k, v in out_t.items() if v.dtype in qcc.FP8_DTYPES], [])
        self.assertEqual([k for k in out_t if k.endswith((".input_scale", ".scaled_fp8"))], [])
        qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")

    def test_fp8_on_dense_layers_and_1d_norm_dequantized(self) -> None:
        """T04: FP8 on must-stay-dense 2D txtfusion, 1D norm, and 1D bias dequantized to --dense-dtype."""
        gen = torch.Generator().manual_seed(11)
        w_slot = torch.randn((256, 512), generator=gen) * 0.1
        w_txt = torch.randn((64, 128), generator=gen) * 0.1
        q_txt, s_txt = quantize_fp8_tensor(w_txt, "F8_E4M3", "per_row_2d")
        norm_f32 = torch.randn((256,), generator=gen) * 0.2
        norm_s = (norm_f32.abs().max() / 448.0).clamp(min=1e-12).reshape(())
        norm_q = (norm_f32 / norm_s).to(torch.float8_e4m3fn)
        bias_q = (torch.randn((256,), generator=gen) * 0.05).to(torch.float8_e4m3fn)

        src = self.tmp / "fp8_dense.safetensors"
        write_safetensors(src, {
            "blocks.0.attn.wq.weight": pack_tensor(w_slot, "BF16"),
            "blocks.0.attn.wq.bias": pack_tensor(bias_q, "F8_E4M3"),
            "blocks.0.mlp.gate.weight": pack_tensor(w_slot, "BF16"),
            "blocks.0.attn.qknorm.qnorm.weight": pack_tensor(norm_q, "F8_E4M3"),
            "blocks.0.attn.qknorm.qnorm.weight_scale": pack_tensor(norm_s, "F32"),
            "txtfusion.projector.weight": pack_tensor(q_txt, "F8_E4M3"),
            "txtfusion.projector.weight_scale": pack_tensor(s_txt, "F32"),
        })

        for flag, expected_dt in (("bf16", "BF16"), ("fp16", "F16"), ("fp32", "F32")):
            dst = self.tmp / f"fp8_dense_{flag}.safetensors"
            rc, _out, err = run_cli([
                "--in", str(src), "--out", str(dst), "--device", "cpu", "--dense-dtype", flag
            ])
            self.assertEqual(rc, 0, err)
            out_t, _, _ = read_all_tensors(dst)
            self.assertEqual(out_t["txtfusion.projector.weight"].dtype, expected_dt)
            self.assertNotIn("txtfusion.projector.weight_scale", out_t)
            self.assertEqual(out_t["blocks.0.attn.qknorm.qnorm.weight"].dtype, expected_dt)
            self.assertNotIn("blocks.0.attn.qknorm.qnorm.weight_scale", out_t)
            self.assertEqual(out_t["blocks.0.attn.wq.bias"].dtype, expected_dt)
            qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")

    def test_raw_fp8_unit_scale_with_warning(self) -> None:
        """T05: Raw FP8 without any scale tensor succeeds with explicit unit-scale warning."""
        gen = torch.Generator().manual_seed(17)
        q_w = (torch.randn((256, 512), generator=gen) * 0.5).to(torch.float8_e4m3fn)
        q_txt = (torch.randn((64, 128), generator=gen) * 0.5).to(torch.float8_e4m3fn)
        src = self.tmp / "raw_fp8.safetensors"
        dst = self.tmp / "raw_fp8_out.safetensors"
        write_safetensors(src, {
            "blocks.0.attn.wq.weight": pack_tensor(q_w, "F8_E4M3"),
            "blocks.0.mlp.gate.weight": pack_tensor(q_w, "F8_E4M3"),
            "txtfusion.projector.weight": pack_tensor(q_txt, "F8_E4M3"),
        })
        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertTrue(any("unit scale" in w for w in rep["warnings"]))
        self.assertTrue(rep["verify"]["passed"])
        out_t, _, _ = read_all_tensors(dst)
        self.assertEqual([k for k, v in out_t.items() if v.dtype in qcc.FP8_DTYPES], [])

    def test_scale_semantics_auto_mul_and_inv(self) -> None:
        """T06: HF .weight_scale_inv mul semantics (with >10 median warning) vs --scale-semantics inv."""
        gen = torch.Generator().manual_seed(23)
        w_true = torch.randn((256, 512), generator=gen) * 0.1
        q_fp8, s_mul = quantize_fp8_tensor(w_true, "F8_E4M3", "per_row_2d")
        s_recip = 1.0 / s_mul  # median >> 10.0

        src = self.tmp / "scale_inv.safetensors"
        write_safetensors(src, {
            "blocks.0.attn.wq.weight": pack_tensor(q_fp8, "F8_E4M3"),
            "blocks.0.attn.wq.weight_scale_inv": pack_tensor(s_recip, "F32"),
            "blocks.0.mlp.gate.weight": pack_tensor(w_true, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })

        dst_auto = self.tmp / "out_auto.safetensors"
        rc, out, err = run_cli(["--in", str(src), "--out", str(dst_auto), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep_auto = json.loads(out)
        self.assertTrue(any("median >" in w for w in rep_auto["warnings"]) or "median >" in err)

        dst_inv = self.tmp / "out_inv.safetensors"
        rc, out, err = run_cli([
            "--in", str(src), "--out", str(dst_inv), "--device", "cpu",
            "--scale-semantics", "inv", "--verify", "--json"
        ])
        self.assertEqual(rc, 0, err)
        rep_inv = json.loads(out)
        self.assertTrue(rep_inv["verify"]["passed"])
        # Verify inv-reconstructed weight matches w_true closely
        _, _, raw_inv = read_all_tensors(dst_inv)
        q_out = qcc.bytes_to_tensor(raw_inv["blocks.0.attn.wq.weight"], "I8", (256, 512)).float()
        s_out = qcc.bytes_to_tensor(raw_inv["blocks.0.attn.wq.weight_scale"], "F32", (256, 1))
        w_rec = qcc.unrotate_chunk(q_out * s_out, 256, torch.device("cpu"))
        cos = float(torch.nn.functional.cosine_similarity(w_rec.reshape(-1), w_true.reshape(-1), dim=0).item())
        self.assertGreaterEqual(cos, 0.995)

    def test_blockwise_fp8_explicit_first_divisible_and_nondiv_refused(self) -> None:
        """T49: 2D Blockwise FP8 explicit-first (N=300,N_b=3,bh=128!), divisible fallback, non-div refused, conflict refused."""
        gen = torch.Generator().manual_seed(49)

        # (1) Divisible without metadata: N=256, K=512, scale [2, 4] -> bh=128, bw=128
        w1 = torch.randn((256, 512), generator=gen) * 0.2
        q1, s1 = quantize_fp8_tensor(w1, "F8_E4M3", "blockwise", (128, 128))
        src1 = self.tmp / "blk_div.safetensors"
        dst1 = self.tmp / "blk_div_out.safetensors"
        write_safetensors(src1, {
            "blocks.0.attn.wq.weight": pack_tensor(q1, "F8_E4M3"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s1, "F32"),
            "blocks.0.mlp.gate.weight": pack_tensor(w1, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc, _, err = run_cli(["--in", str(src1), "--out", str(dst1), "--device", "cpu", "--verify"])
        self.assertEqual(rc, 0, err)

        # (2) CRITICAL: N=300, K=512, N_b=3 (300 % 3 == 0!), explicit weight_block_size=[128, 128]
        # Make block 0 scale ~0.01, block 1 scale ~1.0, block 2 scale ~0.05 so bh=100 vs bh=128 differs dramatically!
        w2 = torch.randn((300, 512), generator=gen) * 0.1
        w2[0:128] *= 0.1
        w2[128:256] *= 10.0
        w2[256:300] *= 0.5
        q2, s2 = quantize_fp8_tensor(w2, "F8_E4M3", "blockwise", (128, 128))
        self.assertEqual(tuple(s2.shape), (3, 4))
        w2_true_deq = qcc.dequantize_fp8_chunk(
            q2, s2, w_full_shape=(300, 512), r0=0, r1=300,
            layout="blockwise_2d", block_hw=(128, 128), device=torch.device("cpu"), layer_name="test"
        )
        src2 = self.tmp / "blk_explicit_300.safetensors"
        dst2 = self.tmp / "blk_explicit_300_out.safetensors"
        write_safetensors(
            src2,
            {
                "blocks.0.attn.wq.weight": pack_tensor(q2, "F8_E4M3"),
                "blocks.0.attn.wq.weight_scale": pack_tensor(s2, "F32"),
                "blocks.0.attn.wq.comfy_quant": pack_comfy_quant({
                    "format": "float8_e4m3fn_blockwise",
                    "weight_block_size": [128, 128],
                }),
                "blocks.0.mlp.gate.weight": pack_tensor(w1, "BF16"),
                "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
            },
        )
        rc, _, err = run_cli([
            "--in", str(src2), "--out", str(dst2), "--device", "cpu", "--chunk-rows", "64", "--verify"
        ])
        self.assertEqual(rc, 0, err)
        # Verify dequantization used bh=128 (NOT bh=100) by comparing reconstructed rows 100..128!
        _, _, raw2 = read_all_tensors(dst2)
        q2_out = qcc.bytes_to_tensor(raw2["blocks.0.attn.wq.weight"], "I8", (300, 512)).float()
        s2_out = qcc.bytes_to_tensor(raw2["blocks.0.attn.wq.weight_scale"], "F32", (300, 1))
        w2_rec = qcc.unrotate_chunk(q2_out * s2_out, 256, torch.device("cpu"))
        rel_err = float(torch.linalg.norm(w2_rec - w2_true_deq) / torch.linalg.norm(w2_true_deq))
        self.assertLess(rel_err, 0.02)
        # Confirm rows 100..128 stayed at ~0.01 scale (bh=128), NOT blown up 100x by bh=100!
        self.assertLess(float(w2_rec[100:128].abs().max().item()), 0.15)

        # (3) No explicit block_size + non-divisible N=260, N_b=3 -> exit 4
        w3 = torch.randn((260, 512), generator=gen) * 0.1
        q3, s3 = quantize_fp8_tensor(w3, "F8_E4M3", "blockwise", (128, 128))
        src3 = self.tmp / "blk_nondiv.safetensors"
        write_safetensors(src3, {
            "blocks.0.attn.wq.weight": pack_tensor(q3, "F8_E4M3"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s3, "F32"),
            "blocks.0.mlp.gate.weight": pack_tensor(w1, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc, _, _ = run_cli(["--in", str(src3), "--out", str(self.tmp / "no3.safetensors"), "--device", "cpu"])
        self.assertEqual(rc, 4)

        # (4) Explicit block_size conflicting with (N_b, K_b) -> exit 4
        src4 = self.tmp / "blk_conflict.safetensors"
        write_safetensors(src4, {
            "blocks.0.attn.wq.weight": pack_tensor(q1, "F8_E4M3"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s1, "F32"),
            "blocks.0.attn.wq.comfy_quant": pack_comfy_quant({
                "format": "float8_e4m3fn_blockwise",
                "weight_block_size": [64, 128],  # ceil(256/64)=4 != 2
            }),
            "blocks.0.mlp.gate.weight": pack_tensor(w1, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc, _, _ = run_cli(["--in", str(src4), "--out", str(self.tmp / "no4.safetensors"), "--device", "cpu"])
        self.assertEqual(rc, 4)


# ---------------------------------------------------------------------------
# T07 - T11, T39, T40: Mode B (INT8)
# ---------------------------------------------------------------------------

class TestModeB(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_modeb_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lossless_repack_metadata_only_and_scale_alias(self) -> None:
        """T07: Mode B lossless repack from _quantization_metadata only + BF16 1D .scale_weight + .input_scale."""
        gen = torch.Generator().manual_seed(70)
        w1 = torch.randn((256, 512), generator=gen) * 0.1
        w2 = torch.randn((256, 512), generator=gen) * 0.1
        t = {}
        t.update(make_canonical_int8_slot(
            w1, "blocks.0.attn.wq", scale_suffix=".scale_weight", scale_dtype="BF16",
            scale_shape_mode="1d", include_cq=False
        ))
        t.update(make_canonical_int8_slot(
            w2, "blocks.0.mlp.gate", scale_suffix=".scale_weight", scale_dtype="BF16",
            scale_shape_mode="1d", include_cq=False
        ))
        t["blocks.0.attn.wq.input_scale"] = pack_tensor(torch.tensor(0.5), "F32")
        t["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
        qmeta = {
            "layers": {
                "blocks.0.attn.wq": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
                "blocks.0.mlp.gate": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
            }
        }
        src = self.tmp / "meta_only.safetensors"
        dst = self.tmp / "meta_only_out.safetensors"
        write_safetensors(src, t, metadata={"_quantization_metadata": json.dumps(qmeta)})

        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertEqual(rep["counts"]["slots_normalize_lossless_int8"], 2)
        self.assertTrue(rep["verify"]["passed"])
        out_t, out_meta, out_raw = read_all_tensors(dst)
        self.assertNotIn("_quantization_metadata", out_meta)
        self.assertNotIn("blocks.0.attn.wq.input_scale", out_t)
        self.assertNotIn("blocks.0.attn.wq.scale_weight", out_t)
        self.assertEqual(out_raw["blocks.0.attn.wq.weight"], t["blocks.0.attn.wq.weight"][2])
        self.assertEqual(out_t["blocks.0.attn.wq.weight_scale"].dtype, "F32")
        self.assertEqual(out_t["blocks.0.attn.wq.weight_scale"].shape, (256, 1))
        self.assertEqual(out_raw["blocks.0.attn.wq.comfy_quant"], qcc.CANONICAL_COMFY_QUANT_BYTES)
        qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")

    def test_lossless_repack_nul_padded_cq_and_scalar_scale(self) -> None:
        """T08: NUL-padded .comfy_quant with nested params sub-object + scalar () scale."""
        gen = torch.Generator().manual_seed(80)
        w1 = torch.randn((256, 512), generator=gen) * 0.1
        nested_cq = {"format": "int8_tensorwise", "params": {"convrot": True, "convrot_groupsize": 256}}
        t = {}
        t.update(make_canonical_int8_slot(
            w1, "blocks.0.attn.wq", scale_shape_mode="scalar", cq_obj=nested_cq, trailing_nuls=8
        ))
        t.update(make_canonical_int8_slot(w1, "blocks.0.mlp.gate"))
        t["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
        src = self.tmp / "nul_cq.safetensors"
        dst = self.tmp / "nul_cq_out.safetensors"
        write_safetensors(src, t)

        rc, _out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
        self.assertEqual(rc, 0, err)
        out_t, _, out_raw = read_all_tensors(dst)
        self.assertEqual(out_raw["blocks.0.attn.wq.comfy_quant"], qcc.CANONICAL_COMFY_QUANT_BYTES)
        self.assertNotIn(b"\x00", out_raw["blocks.0.attn.wq.comfy_quant"])
        self.assertEqual(out_t["blocks.0.attn.wq.weight_scale"].shape, (256, 1))
        self.assertEqual(out_raw["blocks.0.attn.wq.weight"], t["blocks.0.attn.wq.weight"][2])

    def test_unrotated_int8_requantize_with_convrot(self) -> None:
        """T09: Explicit convrot:false AND omitted convrot both trigger ConvRot re-quantization."""
        gen = torch.Generator().manual_seed(90)
        w1 = torch.randn((256, 512), generator=gen) * 0.1
        w2 = torch.randn((256, 512), generator=gen) * 0.1
        s1 = (w1.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-30)
        q1 = (w1 / s1).round().clamp(-127, 127).to(torch.int8)
        s2 = (w2.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-30)
        q2 = (w2 / s2).round().clamp(-127, 127).to(torch.int8)

        src = self.tmp / "unrot.safetensors"
        dst = self.tmp / "unrot_out.safetensors"
        write_safetensors(src, {
            "blocks.0.attn.wq.weight": pack_tensor(q1, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s1, "F32"),
            "blocks.0.attn.wq.comfy_quant": pack_comfy_quant({"format": "int8_tensorwise", "convrot": False}),
            "blocks.0.mlp.gate.weight": pack_tensor(q2, "I8"),
            "blocks.0.mlp.gate.weight_scale": pack_tensor(s2, "F32"),
            "blocks.0.mlp.gate.comfy_quant": pack_comfy_quant({"format": "int8_tensorwise"}),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertEqual(rep["counts"]["slots_requantize_unrotated_int8"], 2)
        self.assertEqual(rep["re_quantized_layers"]["count"], 2)
        self.assertIn("re-quantized with ConvRot", err)
        self.assertTrue(rep["verify"]["passed"])

    def test_convrot_gs64_unrotate_and_rerotate_256(self) -> None:
        """T10: Existing convrot_groupsize=64 unrotated by H64 and re-rotated to H256."""
        gen = torch.Generator().manual_seed(100)
        w = torch.randn((256, 512), generator=gen) * 0.1
        h64 = qcc.build_convrot_basis(64, device="cpu")
        w_rot64 = torch.matmul(w.reshape(256, 512 // 64, 64), h64.T).reshape(256, 512)
        s = (w_rot64.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-30)
        q = (w_rot64 / s).round().clamp(-127, 127).to(torch.int8)

        src = self.tmp / "gs64.safetensors"
        dst = self.tmp / "gs64_out.safetensors"
        write_safetensors(src, {
            "blocks.0.attn.wq.weight": pack_tensor(q, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s, "F32"),
            "blocks.0.attn.wq.comfy_quant": pack_comfy_quant({
                "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64
            }),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertEqual(rep["counts"]["slots_requantize_other_gs_int8"], 1)
        self.assertIn("re-quantized from convrot_gs=64", err)
        self.assertGreaterEqual(rep["verify"]["min_cos_sim_fp32_act"], 0.999)

    def test_bare_int8_with_explicit_assume_flags(self) -> None:
        """T11: Bare INT8 with --assume-unrotated or --assume-rotated-gs256."""
        gen = torch.Generator().manual_seed(110)
        w = torch.randn((256, 512), generator=gen) * 0.1
        # Unrotated bare INT8
        s_u = (w.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-30)
        q_u = (w / s_u).round().clamp(-127, 127).to(torch.int8)
        src_u = self.tmp / "bare_u.safetensors"
        dst_u = self.tmp / "bare_u_out.safetensors"
        write_safetensors(src_u, {
            "blocks.0.attn.wq.weight": pack_tensor(q_u, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s_u, "F32"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc, out, err = run_cli([
            "--in", str(src_u), "--out", str(dst_u), "--device", "cpu",
            "--assume-unrotated", "--verify", "--json"
        ])
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["verify"]["passed"])

        # Rotated gs=256 bare INT8
        t_r = make_canonical_int8_slot(w, "blocks.0.attn.wq", include_cq=False)
        t_r["blocks.0.mlp.gate.weight"] = pack_tensor(w, "BF16")
        t_r["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
        src_r = self.tmp / "bare_r.safetensors"
        dst_r = self.tmp / "bare_r_out.safetensors"
        write_safetensors(src_r, t_r)
        rc, out, err = run_cli([
            "--in", str(src_r), "--out", str(dst_r), "--device", "cpu",
            "--assume-rotated-gs256", "--verify", "--json"
        ])
        self.assertEqual(rc, 0, err)
        _, _, raw_r = read_all_tensors(dst_r)
        self.assertEqual(raw_r["blocks.0.attn.wq.weight"], t_r["blocks.0.attn.wq.weight"][2])

    def test_lossless_zero_requantization_bit_exact(self) -> None:
        """T39: Lossless Mode B preserves INT8 bytes bit-exact even with deliberately suboptimal scale."""
        gen = torch.Generator().manual_seed(390)
        q_sub = torch.randint(-60, 61, (256, 512), generator=gen, dtype=torch.int8)
        s_sub = torch.full((256, 1), 0.12345, dtype=torch.float32)  # suboptimal scale
        src = self.tmp / "subopt.safetensors"
        dst = self.tmp / "subopt_out.safetensors"
        t = {
            "blocks.0.attn.wq.weight": pack_tensor(q_sub, "I8"),
            "blocks.0.attn.wq.scale_weight": pack_tensor(s_sub, "F32"),
            "blocks.0.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
            "blocks.0.mlp.gate.weight": pack_tensor(torch.randn((256, 512), generator=gen) * 0.1, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        }
        write_safetensors(src, t)
        rc, _, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
        self.assertEqual(rc, 0, err)
        _, _, raw = read_all_tensors(dst)
        self.assertEqual(raw["blocks.0.attn.wq.weight"], t["blocks.0.attn.wq.weight"][2])

    def test_comfy_quant_precedence_over_qmeta(self) -> None:
        """T40: Per-layer .comfy_quant strictly takes precedence over __metadata__._quantization_metadata."""
        gen = torch.Generator().manual_seed(400)
        w = torch.randn((256, 512), generator=gen) * 0.1
        t = make_canonical_int8_slot(w, "blocks.0.attn.wq", scale_suffix=".scale_weight")
        t["blocks.0.mlp.gate.weight"] = pack_tensor(w, "BF16")
        t["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
        # Conflicting _quantization_metadata claims convrot: false
        qmeta = {"layers": {"blocks.0.attn.wq": {"format": "int8_tensorwise", "convrot": False}}}
        src = self.tmp / "prec.safetensors"
        dst = self.tmp / "prec_out.safetensors"
        write_safetensors(src, t, metadata={"_quantization_metadata": json.dumps(qmeta)})
        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertEqual(rep["counts"]["slots_normalize_lossless_int8"], 1)
        self.assertEqual(rep["counts"]["slots_requantize_unrotated_int8"], 0)
        _, _, raw = read_all_tensors(dst)
        self.assertEqual(raw["blocks.0.attn.wq.weight"], t["blocks.0.attn.wq.weight"][2])


# ---------------------------------------------------------------------------
# T12: Hybrid / Mixed
# ---------------------------------------------------------------------------

class TestMixed(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_mixed_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hybrid_per_layer_dispatch(self) -> None:
        """T12: Mixed checkpoint dispatches canonical, lossless, unrotated, BF16, FP8, dense FP8, dense BF16."""
        gen = torch.Generator().manual_seed(120)
        w1 = torch.randn((256, 512), generator=gen) * 0.1
        w2 = torch.randn((256, 512), generator=gen) * 0.1
        w3 = torch.randn((256, 512), generator=gen) * 0.1
        w4 = torch.randn((256, 512), generator=gen) * 0.1
        w5 = torch.randn((256, 512), generator=gen) * 0.1
        q_fp8, s_fp8 = quantize_fp8_tensor(w5, "F8_E4M3", "per_row_2d")
        q_txt, s_txt = quantize_fp8_tensor(torch.randn((64, 128), generator=gen) * 0.1, "F8_E4M3", "scalar")
        s_u = (w3.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-30)
        q_u = (w3 / s_u).round().clamp(-127, 127).to(torch.int8)

        t: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        t.update(make_canonical_int8_slot(w1, "blocks.0.attn.wq"))  # canonical passthrough
        t.update(make_canonical_int8_slot(w2, "blocks.0.attn.wk", scale_suffix=".scale_weight"))  # lossless
        t["blocks.0.attn.wv.weight"] = pack_tensor(q_u, "I8")  # unrotated
        t["blocks.0.attn.wv.weight_scale"] = pack_tensor(s_u, "F32")
        t["blocks.0.attn.wv.comfy_quant"] = pack_comfy_quant({"format": "int8_tensorwise", "convrot": False})
        t["blocks.0.mlp.gate.weight"] = pack_tensor(w4, "BF16")  # mode A float
        t["blocks.0.mlp.up.weight"] = pack_tensor(q_fp8, "F8_E4M3")  # mode A fp8
        t["blocks.0.mlp.up.weight_scale"] = pack_tensor(s_fp8, "F32")
        t["txtfusion.projector.weight"] = pack_tensor(q_txt, "F8_E4M3")  # dense dequant
        t["txtfusion.projector.weight_scale"] = pack_tensor(s_txt, "F32")
        t["first.weight"] = pack_tensor(torch.randn((64, 64), generator=gen) * 0.1, "BF16")  # dense pass

        src = self.tmp / "hybrid.safetensors"
        dst = self.tmp / "hybrid_out.safetensors"
        write_safetensors(src, t)

        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertEqual(rep["mode"], "mixed")
        c = rep["counts"]
        self.assertEqual(c["slots_already_canonical_passthrough"], 1)
        self.assertEqual(c["slots_normalize_lossless_int8"], 1)
        self.assertEqual(c["slots_requantize_unrotated_int8"], 1)
        self.assertEqual(c["slots_quantize_from_float_or_fp8"], 2)
        self.assertEqual(c["dense_dequantize_from_fp8_or_int8"], 1)
        self.assertEqual(c["dense_passthrough"], 1)
        _, _, raw = read_all_tensors(dst)
        self.assertEqual(raw["blocks.0.attn.wq.weight"], t["blocks.0.attn.wq.weight"][2])
        self.assertEqual(raw["blocks.0.attn.wk.weight"], t["blocks.0.attn.wk.weight"][2])


# ---------------------------------------------------------------------------
# T13, T51: All 8 Families & Architecture Contracts
# ---------------------------------------------------------------------------

class TestFamilies(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_fam_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_all_8_families_whitelist_and_dense_protection(self) -> None:
        """T13: All 8 families + variants whitelist quantization & must-stay-dense protection."""
        gen = torch.Generator().manual_seed(130)

        def w(r: int = 256, c: int = 512) -> tuple[str, tuple[int, ...], bytes]:
            return pack_tensor(torch.randn((r, c), generator=gen) * 0.1, "BF16")

        cases = [
            # 1a. krea2 BFL
            (
                "krea2",
                "krea2_bfl",
                {
                    "blocks.0.attn.wq.weight": w(),
                    "blocks.0.mlp.gate.weight": w(),
                    "txtfusion.projector.weight": w(256, 512),
                },
                ["blocks.0.attn.wq", "blocks.0.mlp.gate"],
                ["txtfusion.projector.weight"],
                [],
                True,
            ),
            # 1b. krea2 Diffusers
            (
                "krea2",
                "krea2_diffusers",
                {
                    "transformer_blocks.0.attn.to_gate.weight": w(),
                    "transformer_blocks.0.ff.gate.weight": w(),
                    "text_fusion.projector.weight": w(256, 512),
                },
                ["transformer_blocks.0.attn.to_gate", "transformer_blocks.0.ff.gate"],
                ["text_fusion.projector.weight"],
                [],
                True,
            ),
            # 2. ltx2 (with to_gate_logits protected & embedded connector)
            (
                "ltx2",
                "ltx2_main",
                {
                    "transformer_blocks.0.attn1.to_q.weight": w(),
                    "transformer_blocks.0.audio_attn1.to_q.weight": w(),
                    "transformer_blocks.0.attn1.to_gate_logits.weight": w(256, 512),
                    "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight": w(),
                },
                [
                    "transformer_blocks.0.attn1.to_q",
                    "transformer_blocks.0.audio_attn1.to_q",
                    "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q",
                ],
                ["transformer_blocks.0.attn1.to_gate_logits.weight"],
                [],
                True,
            ),
            # 3. ltx2-connectors
            (
                "ltx2-connectors",
                "ltx2_conn",
                {
                    "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight": w(),
                    "video_embeddings_connector.transformer_1d_blocks.0.ff.net.2.weight": w(),
                    "video_embeddings_connector.learnable_registers": w(16, 256),
                },
                [
                    "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q",
                    "video_embeddings_connector.transformer_1d_blocks.0.ff.net.2",
                ],
                ["video_embeddings_connector.learnable_registers"],
                [],
                False,
            ),
            # 4a. minimax-h3 (default: token_refiner dense)
            (
                "minimax-h3",
                "h3_av_default",
                {
                    "blocks.0.attn.qkv_proj.weight": w(),
                    "blocks.0.mlp.fc1.weight": w(),
                    "blocks.0.adaln_proj.linear.weight": w(256, 512),
                    "token_refiner.blocks.0.attn.qkv_proj.weight": w(256, 512),
                    "final_layer.audio_out.weight": pack_tensor(torch.randn((64, 512), generator=gen) * 0.1, "F32"),
                },
                ["blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1"],
                [
                    "blocks.0.adaln_proj.linear.weight",
                    "token_refiner.blocks.0.attn.qkv_proj.weight",
                    "final_layer.audio_out.weight",
                ],
                [],
                True,
            ),
            # 4b. minimax-h3 with --quantize-refiner
            (
                "minimax-h3",
                "h3_av_refiner",
                {
                    "blocks.0.attn.qkv_proj.weight": w(),
                    "blocks.0.mlp.fc1.weight": w(),
                    "token_refiner.blocks.0.attn.qkv_proj.weight": w(256, 512),
                    "audio_patch_proj.weight": w(256, 512),
                },
                ["blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1", "token_refiner.blocks.0.attn.qkv_proj"],
                ["audio_patch_proj.weight"],
                ["--quantize-refiner"],
                True,
            ),
            # 5. minimax-h3-image
            (
                "minimax-h3-image",
                "h3_img",
                {
                    "blocks.0.attn.qkv_proj.weight": w(),
                    "blocks.0.mlp.fc1.weight": w(),
                    "final_layer.video_out.weight": w(256, 512),
                },
                ["blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1"],
                ["final_layer.video_out.weight"],
                [],
                True,
            ),
            # 6. qwenimage21
            (
                "qwenimage21",
                "qwen21",
                {
                    "transformer_blocks.0.attn.to_q.weight": w(),
                    "transformer_blocks.0.img_mlp.gate_up.weight": w(),
                    "txt_in.text_norm.weight": w(256, 512),
                    "modulation.1.weight": w(256, 512),
                },
                ["transformer_blocks.0.attn.to_q", "transformer_blocks.0.img_mlp.gate_up"],
                ["txt_in.text_norm.weight", "modulation.1.weight"],
                [],
                True,
            ),
            # 7a. moss-image fused 4-slot
            (
                "moss-image",
                "moss_fused",
                {
                    "shared_block_modulation.weight": w(64, 512),
                    "video_head_modulation.weight": w(64, 512),
                    "layers.0.proj.qkv.weight": w(),
                    "layers.0.proj.ffn_up_gate.weight": w(),
                    "text_embedder.blocks.0.proj.qkv.weight": w(256, 512),
                },
                ["layers.0.proj.qkv", "layers.0.proj.ffn_up_gate"],
                ["shared_block_modulation.weight", "text_embedder.blocks.0.proj.qkv.weight"],
                [],
                True,
            ),
            # 7b. moss-image unfused 6-slot
            (
                "moss-image",
                "moss_unfused",
                {
                    "shared_block_modulation.weight": w(64, 512),
                    "layers.0.proj.q.weight": w(),
                    "layers.0.proj.k.weight": w(),
                    "layers.0.proj.v.weight": w(),
                    "layers.0.proj.o.weight": w(),
                    "layers.0.proj.ffn_up_gate.weight": w(),
                    "layers.0.proj.ffn_down.weight": w(),
                    "text_embedder.blocks.0.proj.q.weight": w(256, 512),
                },
                [
                    "layers.0.proj.q", "layers.0.proj.k", "layers.0.proj.v",
                    "layers.0.proj.o", "layers.0.proj.ffn_up_gate", "layers.0.proj.ffn_down",
                ],
                ["text_embedder.blocks.0.proj.q.weight"],
                [],
                True,
            ),
            # 8a. h3-video-vae standard
            (
                "h3-video-vae",
                "h3_vae_sol",
                {
                    "decoder.blocks.0.attn.to_qkv.weight": w(),
                    "decoder.blocks.0.ff.w1.weight": w(),
                    "decoder.proj_out.weight": w(256, 512),
                },
                ["decoder.blocks.0.attn.to_qkv", "decoder.blocks.0.ff.w1"],
                ["decoder.proj_out.weight"],
                [],
                False,
            ),
            # 8b. h3-video-vae refiner-prefixed
            (
                "h3-video-vae",
                "h3_vae_dwd",
                {
                    "dwd_pixel_refiner.feature_expand.weight": w(256, 512),
                    "dwd_pixel_refiner.blocks.0.attn.to_qkv.weight": w(),
                    "dwd_pixel_refiner.blocks.0.ff.w2.weight": w(),
                },
                ["dwd_pixel_refiner.blocks.0.attn.to_qkv", "dwd_pixel_refiner.blocks.0.ff.w2"],
                ["dwd_pixel_refiner.feature_expand.weight"],
                [],
                False,
            ),
            # 8c. h3-video-vae Native
            (
                "h3-video-vae",
                "h3_vae_native",
                {
                    "decoder.transformer_blocks.0.attn.to_qkv.weight": w(),
                    "decoder.transformer_blocks.0.ff.w1.weight": w(),
                    "decoder.norm_out.weight": w(256, 512),
                },
                ["decoder.transformer_blocks.0.attn.to_qkv", "decoder.transformer_blocks.0.ff.w1"],
                ["decoder.norm_out.weight"],
                [],
                False,
            ),
        ]

        for exp_fam, name, tensors, exp_q, exp_dense, extra_args, is_tx in cases:
            with self.subTest(case=name):
                src = self.tmp / f"{name}.safetensors"
                dst = self.tmp / f"{name}_out.safetensors"
                write_safetensors(src, tensors)
                rc, out, err = run_cli(
                    ["--in", str(src), "--out", str(dst), "--device", "cpu", "--json"] + extra_args
                )
                self.assertEqual(rc, 0, f"{name}: {err}")
                rep = json.loads(out)
                self.assertEqual(rep["family"], exp_fam)
                out_t, _, _ = read_all_tensors(dst)
                for qslot in exp_q:
                    self.assertEqual(out_t[f"{qslot}.weight"].dtype, "I8", f"{name}:{qslot}")
                    self.assertIn(f"{qslot}.comfy_quant", out_t)
                for dk in exp_dense:
                    self.assertIn(dk, out_t)
                    self.assertNotEqual(out_t[dk].dtype, "I8", f"{name}:{dk} was quantized!")
                    base = dk[:-len(".weight")] if dk.endswith(".weight") else dk
                    self.assertNotIn(f"{base}.comfy_quant", out_t)
                if is_tx:
                    qf_file_hints.verify_checkpoint_header_for_family(str(dst), exp_fam)


class TestArchContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_arch_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_krea2_diffusers_dwd_connectors_h3vae_and_family_override(self) -> None:
        """T51: C3/C4/C5 + Round 2 arch & wrapper contracts across krea2/refiner-prefixed/connectors/h3-vae/--family."""
        gen = torch.Generator().manual_seed(510)

        def w(r: int = 256, c: int = 512) -> tuple[str, tuple[int, ...], bytes]:
            return pack_tensor(torch.randn((r, c), generator=gen) * 0.1, "BF16")

        # 1. krea2 Diffusers: mlp.gate_proj MUST stay dense while ff.gate is quantized
        src_k = self.tmp / "krea_diff.safetensors"
        dst_k = self.tmp / "krea_diff_out.safetensors"
        write_safetensors(src_k, {
            "transformer_blocks.0.attn.to_gate.weight": w(),
            "transformer_blocks.0.ff.gate.weight": w(),
            "transformer_blocks.0.mlp.gate_proj.weight": w(),
        })
        rc, _, err = run_cli(["--in", str(src_k), "--out", str(dst_k), "--device", "cpu"])
        self.assertEqual(rc, 0, err)
        out_k, _, _ = read_all_tensors(dst_k)
        self.assertEqual(out_k["transformer_blocks.0.ff.gate.weight"].dtype, "I8")
        self.assertEqual(out_k["transformer_blocks.0.mlp.gate_proj.weight"].dtype, "BF16")
        self.assertNotIn("transformer_blocks.0.mlp.gate_proj.comfy_quant", out_k)

        # 2. Refiner-prefixed h3-video-vae: legal 4 prefixes accepted, transformer. rejected(2), bare model.diffusion_model. rejected(2)
        for pfx in ("", "dwd_pixel_refiner.", "model.diffusion_model.dwd_pixel_refiner.", "diffusion_model.dwd_pixel_refiner."):
            src_d = self.tmp / f"dwd_{len(pfx)}.safetensors"
            dst_d = self.tmp / f"dwd_{len(pfx)}_out.safetensors"
            write_safetensors(src_d, {
                f"{pfx}feature_expand.weight": w(),
                f"{pfx}blocks.0.attn.to_qkv.weight": w(),
            })
            rc, _, err = run_cli(["--in", str(src_d), "--out", str(dst_d), "--device", "cpu", "--wrapper", "keep"])
            self.assertEqual(rc, 0, f"pfx={pfx!r}: {err}")
            rc_bad, _, _ = run_cli([
                "--in", str(src_d), "--out", str(self.tmp / "bad_tx.safetensors"),
                "--device", "cpu", "--wrapper", "transformer."
            ])
            self.assertEqual(rc_bad, 2)
        # Bare refiner-prefixed with --wrapper model.diffusion_model. -> exit 2
        src_bare_dwd = self.tmp / "dwd_0.safetensors"
        rc_bare, _, _ = run_cli([
            "--in", str(src_bare_dwd), "--out", str(self.tmp / "bad_bare.safetensors"),
            "--device", "cpu", "--wrapper", "model.diffusion_model."
        ])
        self.assertEqual(rc_bare, 2)

        # 3. ltx2-connectors: short alias strips to "" under auto, rejects explicit wrapper (2);
        #    refuses standalone *_embeddings_connector.transformer_blocks. (3) and keeps it unquantized in main ltx2 DiT
        src_short = self.tmp / "conn_short.safetensors"
        dst_short = self.tmp / "conn_short_out.safetensors"
        write_safetensors(src_short, {
            "model.diffusion_model.video_connector.transformer_blocks.0.attn1.to_q.weight": w(),
            "model.diffusion_model.video_connector.transformer_1d_blocks.0.attn1.to_q.weight": w(),
        })
        rc_exp, _, _ = run_cli([
            "--in", str(src_short), "--out", str(self.tmp / "no_conn.safetensors"),
            "--device", "cpu", "--wrapper", "model.diffusion_model."
        ])
        self.assertEqual(rc_exp, 2)
        rc_exp2, _, _ = run_cli([
            "--in", str(src_short), "--out", str(self.tmp / "no_conn2.safetensors"),
            "--device", "cpu", "--wrapper", "transformer."
        ])
        self.assertEqual(rc_exp2, 2)
        rc_auto, out_s, err_s = run_cli([
            "--in", str(src_short), "--out", str(dst_short), "--device", "cpu", "--json"
        ])
        self.assertEqual(rc_auto, 0, err_s)
        self.assertEqual(json.loads(out_s)["output_wrapper"], "")

        # Non-native standalone connector -> exit 3
        src_noncpp = self.tmp / "conn_noncpp.safetensors"
        write_safetensors(src_noncpp, {
            "video_embeddings_connector.transformer_blocks.0.attn1.to_q.weight": w(),
        })
        rc_nc, _, _ = run_cli(["--in", str(src_noncpp), "--inspect"])
        self.assertEqual(rc_nc, 3)
        rc_nc2, _, _ = run_cli(["--in", str(src_noncpp), "--inspect", "--family", "ltx2-connectors"])
        self.assertEqual(rc_nc2, 3)

        # Main ltx2 DiT + canonical connector supports --wrapper model.diffusion_model.,
        # and non-native *_embeddings_connector.transformer_blocks.* stays unquantized
        src_ltx = self.tmp / "ltx_main_mix.safetensors"
        dst_ltx = self.tmp / "ltx_main_mix_out.safetensors"
        write_safetensors(src_ltx, {
            "transformer_blocks.0.attn1.to_q.weight": w(),
            "transformer_blocks.0.audio_attn1.to_q.weight": w(),
            "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight": w(),
            "video_embeddings_connector.transformer_blocks.0.attn1.to_q.weight": w(),
        })
        rc_ltx, _, err_ltx = run_cli([
            "--in", str(src_ltx), "--out", str(dst_ltx), "--device", "cpu",
            "--wrapper", "model.diffusion_model."
        ])
        self.assertEqual(rc_ltx, 0, err_ltx)
        out_ltx, _, _ = read_all_tensors(dst_ltx)
        self.assertEqual(
            out_ltx["model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight"].dtype,
            "I8",
        )
        self.assertEqual(
            out_ltx["model.diffusion_model.video_embeddings_connector.transformer_blocks.0.attn1.to_q.weight"].dtype,
            "BF16",
        )

        # 4. h3-video-vae recognizes decoder.x_embedder.weight and refuses decoder.pre_block.attn.zero_k_bias & decoder.up_blocks.
        src_xemb = self.tmp / "vae_xemb.safetensors"
        write_safetensors(src_xemb, {
            "decoder.x_embedder.weight": w(),
            "decoder.blocks.0.attn.to_qkv.weight": w(),
        })
        rc_xe, out_xe, _ = run_cli(["--in", str(src_xemb), "--inspect", "--json"])
        self.assertEqual(rc_xe, 0)
        self.assertEqual(json.loads(out_xe)["family"], "h3-video-vae")

        for bad_k in ("decoder.pre_block.attn.zero_k_bias", "decoder.up_blocks.0.conv.weight"):
            src_badv = self.tmp / f"bad_vae_{abs(hash(bad_k))}.safetensors"
            write_safetensors(src_badv, {
                "decoder.blocks.0.attn.to_qkv.weight": w(),
                "decoder.x_embedder.weight": w(),
                bad_k: w(16, 16),
            })
            rc_bv, _, _ = run_cli(["--in", str(src_badv), "--inspect", "--family", "h3-video-vae"])
            self.assertEqual(rc_bv, 3)

        # 5. Explicit --family takes over anchorless h3-video-vae & ltx2-connectors, refuses mutually exclusive family
        src_no_anc_vae = self.tmp / "vae_no_anchor.safetensors"
        write_safetensors(src_no_anc_vae, {"decoder.blocks.0.attn.to_qkv.weight": w()})
        self.assertEqual(run_cli(["--in", str(src_no_anc_vae), "--inspect"])[0], 3)
        rc_ov, out_ov, _ = run_cli([
            "--in", str(src_no_anc_vae), "--inspect", "--family", "h3-video-vae", "--json"
        ])
        self.assertEqual(rc_ov, 0)
        self.assertEqual(json.loads(out_ov)["family"], "h3-video-vae")

        src_no_anc_conn = self.tmp / "conn_no_anchor.safetensors"
        write_safetensors(src_no_anc_conn, {
            "video_embeddings_connector.transformer_1d_blocks.1.attn1.to_k.weight": w()
        })
        self.assertEqual(run_cli(["--in", str(src_no_anc_conn), "--inspect"])[0], 3)
        rc_oc, out_oc, _ = run_cli([
            "--in", str(src_no_anc_conn), "--inspect", "--family", "ltx2-connectors", "--json"
        ])
        self.assertEqual(rc_oc, 0)
        self.assertEqual(json.loads(out_oc)["family"], "ltx2-connectors")

        # Mutually exclusive detected family conflict -> exit 3
        self.assertEqual(run_cli(["--in", str(src_k), "--inspect", "--family", "ltx2"])[0], 3)


# ---------------------------------------------------------------------------
# T14, T15, T16, T17, T18, T19: Wrapper, Metadata, Streaming, Inspect, Canonical
# ---------------------------------------------------------------------------

class TestWrapper(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_wrap_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_wrapper_auto_strip_keep_and_h3_block_norm(self) -> None:
        """T14: diffusion_model./model. -> '', keep legal wrappers, strip, and H3 transformer_blocks -> blocks."""
        # Non-native diffusion_model. -> stripped to "" under auto
        src_dm = self.tmp / "dm.safetensors"
        dst_dm = self.tmp / "dm_out.safetensors"
        write_safetensors(src_dm, make_krea2_dense_tensors(wrapper="diffusion_model."))
        rc, out, err = run_cli(["--in", str(src_dm), "--out", str(dst_dm), "--device", "cpu", "--json"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["output_wrapper"], "")

        # Legal model.diffusion_model. preserved under auto & keep; stripped under strip
        src_mdm = self.tmp / "mdm.safetensors"
        write_safetensors(src_mdm, make_krea2_dense_tensors(wrapper="model.diffusion_model."))
        dst_keep = self.tmp / "mdm_keep.safetensors"
        rc, out, _ = run_cli([
            "--in", str(src_mdm), "--out", str(dst_keep), "--device", "cpu", "--wrapper", "keep", "--json"
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["output_wrapper"], "model.diffusion_model.")
        dst_strip = self.tmp / "mdm_strip.safetensors"
        rc, out, _ = run_cli([
            "--in", str(src_mdm), "--out", str(dst_strip), "--device", "cpu", "--wrapper", "strip", "--json"
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["output_wrapper"], "")

        # H3 transformer_blocks.0.* -> blocks.0.*
        gen = torch.Generator().manual_seed(140)
        src_h3 = self.tmp / "h3_tb.safetensors"
        dst_h3 = self.tmp / "h3_tb_out.safetensors"
        write_safetensors(src_h3, {
            "transformer_blocks.0.attn.qkv_proj.weight": pack_tensor(torch.randn((256, 512), generator=gen) * 0.1, "BF16"),
            "transformer_blocks.0.mlp.fc1.weight": pack_tensor(torch.randn((256, 512), generator=gen) * 0.1, "BF16"),
            "final_layer.video_out.weight": pack_tensor(torch.randn((64, 512), generator=gen) * 0.1, "F32"),
        })
        rc, _, err = run_cli(["--in", str(src_h3), "--out", str(dst_h3), "--device", "cpu"])
        self.assertEqual(rc, 0, err)
        out_h3, _, _ = read_all_tensors(dst_h3)
        self.assertIn("blocks.0.attn.qkv_proj.weight", out_h3)
        self.assertNotIn("transformer_blocks.0.attn.qkv_proj.weight", out_h3)
        qf_file_hints.verify_checkpoint_header_for_family(str(dst_h3), "minimax-h3-image")


class TestMetadata(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_meta_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_preserve_non_quant_meta_and_strip_qmeta(self) -> None:
        """T15: Preserve non-quantization metadata keys while deleting _quantization_metadata & quantization_config."""
        src = self.tmp / "meta.safetensors"
        dst = self.tmp / "meta_out.safetensors"
        meta = {
            "config": '{"dim": 256}',
            "adaln_fold": "1",
            "norm_prebaked": "true",
            "license": "apache-2.0",
            "minimax_h3_video_vae": "sol",
            "_quantization_metadata": json.dumps({"layers": {"blocks.0.attn.wq": {"format": "float8_e4m3fn"}}}),
            "quantization_config": json.dumps({"quant_method": "fp8"}),
        }
        write_safetensors(src, make_krea2_dense_tensors(), metadata=meta)
        rc, _, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])
        self.assertEqual(rc, 0, err)
        _, out_meta, _ = read_all_tensors(dst)
        for k in ("config", "adaln_fold", "norm_prebaked", "license", "minimax_h3_video_vae"):
            self.assertEqual(out_meta.get(k), meta[k])
        self.assertNotIn("_quantization_metadata", out_meta)
        self.assertNotIn("quantization_config", out_meta)


class TestStreaming(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_stream_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_chunk_size_invariance_and_zero_row(self) -> None:
        """T16: --chunk-rows 64 vs 4096 yields byte-identical output; all-zero row produces q=0, scale=1e-30."""
        gen = torch.Generator().manual_seed(160)
        w = torch.randn((256, 512), generator=gen) * 0.1
        w[13, :] = 0.0  # all-zero row
        src = self.tmp / "zero_row.safetensors"
        dst64 = self.tmp / "out64.safetensors"
        dst4096 = self.tmp / "out4096.safetensors"
        write_safetensors(src, {
            "blocks.0.attn.wq.weight": pack_tensor(w, "F32"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "F32"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc1, _, e1 = run_cli(["--in", str(src), "--out", str(dst64), "--device", "cpu", "--chunk-rows", "64", "--verify"])
        rc2, _, e2 = run_cli(["--in", str(src), "--out", str(dst4096), "--device", "cpu", "--chunk-rows", "4096", "--verify"])
        self.assertEqual(rc1, 0, e1)
        self.assertEqual(rc2, 0, e2)
        self.assertEqual(dst64.read_bytes(), dst4096.read_bytes())
        _, _, raw = read_all_tensors(dst64)
        q = qcc.bytes_to_tensor(raw["blocks.0.attn.wq.weight"], "I8", (256, 512))
        s = qcc.bytes_to_tensor(raw["blocks.0.attn.wq.weight_scale"], "F32", (256, 1))
        self.assertTrue((q[13] == 0).all())
        expected_min_f32 = float(torch.tensor(qcc.MIN_SCALE_CLAMP, dtype=torch.float32).item())
        self.assertEqual(float(s[13, 0].item()), expected_min_f32)

    def test_adjacent_slot_offsets_for_coalescing(self) -> None:
        """T19: Every quantized slot's .weight, .weight_scale, .comfy_quant are strictly contiguous."""
        src = self.tmp / "adj.safetensors"
        dst = self.tmp / "adj_out.safetensors"
        write_safetensors(src, make_krea2_dense_tensors())
        rc, _, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])
        self.assertEqual(rc, 0, err)
        out_t, _, _ = read_all_tensors(dst)
        for slot in ("blocks.0.attn.wq", "blocks.0.mlp.gate"):
            w_i = out_t[f"{slot}.weight"]
            s_i = out_t[f"{slot}.weight_scale"]
            c_i = out_t[f"{slot}.comfy_quant"]
            self.assertEqual(w_i.end, s_i.begin)
            self.assertEqual(s_i.end, c_i.begin)


class TestInspect(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_insp_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_inspect_without_torch_and_json_schema(self) -> None:
        """T17: --inspect --json succeeds with torch blocked and conforms to full JSON schema."""
        src = self.tmp / "insp.safetensors"
        write_safetensors(src, make_krea2_dense_tensors())

        # In-process with sys.modules['torch'] = None
        with mock.patch.dict(sys.modules, {"torch": None}):
            rc, out, err = run_cli(["--in", str(src), "--inspect", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        required_top = {
            "schema_version", "command", "path", "file_size_bytes", "status",
            "convertible", "mode", "family", "key_style", "input_wrappers",
            "output_wrapper", "detected_input_formats", "counts",
            "estimated_output_bytes", "warnings", "block_reasons",
        }
        self.assertTrue(required_top.issubset(rep.keys()))
        required_counts = {
            "total_input_tensors", "total_output_tensors",
            "slots_quantize_from_float_or_fp8", "slots_normalize_lossless_int8",
            "slots_requantize_unrotated_int8", "slots_requantize_other_gs_int8",
            "slots_already_canonical_passthrough", "dense_dequantize_from_fp8_or_int8",
            "dense_passthrough", "dropped_auxiliary_tensors", "skipped_unaligned_k_slots",
        }
        self.assertTrue(required_counts.issubset(rep["counts"].keys()))

        # Subprocess with real torch import blocker (verifies top-level zero torch import)
        code = (
            "import sys; sys.modules['torch'] = None; "
            f"sys.path.insert(0, {str(SCRIPT_DIR)!r}); "
            "import qf_checkpoint_convert as m; "
            f"raise SystemExit(m.main(['--in', {str(src)!r}, '--inspect', '--json']))"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sub_rep = json.loads(proc.stdout)
        self.assertEqual(sub_rep["family"], "krea2")


class TestCanonical(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_canon_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_already_canonical_noop_idempotent(self) -> None:
        """T18: Canonical checkpoint reports already_canonical/canonical_noop and re-conversion is byte-identical."""
        src = self.tmp / "raw.safetensors"
        c1 = self.tmp / "c1.safetensors"
        c2 = self.tmp / "c2.safetensors"
        write_safetensors(src, make_krea2_dense_tensors())
        self.assertEqual(run_cli(["--in", str(src), "--out", str(c1), "--device", "cpu"])[0], 0)

        rc_i, out_i, _ = run_cli(["--in", str(c1), "--inspect", "--json"])
        self.assertEqual(rc_i, 0)
        rep = json.loads(out_i)
        self.assertEqual(rep["status"], "already_canonical")
        self.assertEqual(rep["mode"], "canonical_noop")

        rc_2, _, err_2 = run_cli(["--in", str(c1), "--out", str(c2), "--device", "cpu", "--verify"])
        self.assertEqual(rc_2, 0, err_2)
        self.assertEqual(c1.read_bytes(), c2.read_bytes())


# ---------------------------------------------------------------------------
# T20 - T28, T41: Negative, Security, Verify, Atomicity, CLI
# ---------------------------------------------------------------------------

class TestNegative(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_neg_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_bare_int8_without_assume_refused(self) -> None:
        """T20: Bare INT8 without metadata or --assume-* fails closed with exit 3."""
        gen = torch.Generator().manual_seed(200)
        w = torch.randn((256, 512), generator=gen) * 0.1
        t = make_canonical_int8_slot(w, "blocks.0.attn.wq", include_cq=False)
        t["blocks.0.mlp.gate.weight"] = pack_tensor(w, "BF16")
        t["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
        src = self.tmp / "bare.safetensors"
        dst = self.tmp / "bare_out.safetensors"
        write_safetensors(src, t)

        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])
        self.assertEqual(rc, 3)
        self.assertIn("--assume-unrotated", err)
        self.assertIn("--assume-rotated-gs256", err)
        self.assertFalse(dst.exists())
        self.assertEqual(list(self.tmp.glob(".qf_convert_*.tmp")), [])

    def test_assume_flags_mutual_exclusion_and_contradiction(self) -> None:
        """T21: Mutual exclusion (exit 2) and contradiction with explicit metadata (exit 3)."""
        gen = torch.Generator().manual_seed(210)
        w = torch.randn((256, 512), generator=gen) * 0.1
        src_rot = self.tmp / "rot.safetensors"
        t_rot = make_canonical_int8_slot(w, "blocks.0.attn.wq")
        t_rot["blocks.0.mlp.gate.weight"] = pack_tensor(w, "BF16")
        t_rot["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
        write_safetensors(src_rot, t_rot)

        # Mutual exclusion -> exit 2
        rc, _, _ = run_cli([
            "--in", str(src_rot), "--inspect", "--assume-unrotated", "--assume-rotated-gs256"
        ])
        self.assertEqual(rc, 2)

        # Explicit convrot=true + --assume-unrotated -> exit 3
        rc, _, _ = run_cli(["--in", str(src_rot), "--inspect", "--assume-unrotated"])
        self.assertEqual(rc, 3)

        # Explicit convrot=false + --assume-rotated-gs256 -> exit 3
        src_unrot = self.tmp / "unrot.safetensors"
        t_unrot = make_canonical_int8_slot(
            w, "blocks.0.attn.wq", cq_obj={"format": "int8_tensorwise", "convrot": False}
        )
        t_unrot["blocks.0.mlp.gate.weight"] = pack_tensor(w, "BF16")
        t_unrot["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
        write_safetensors(src_unrot, t_unrot)
        rc, _, _ = run_cli(["--in", str(src_unrot), "--inspect", "--assume-rotated-gs256"])
        self.assertEqual(rc, 3)

    def test_all_unsupported_formats_and_archs_refused(self) -> None:
        """T22: All 17 unsupported containers, quantization formats, and architectures refused with exit 3."""
        dummy = pack_tensor(torch.zeros((16, 16), dtype=torch.float32), "F32")
        krea = make_krea2_dense_tensors(seed=22)

        # Binary / JSON non-safetensors files
        p_gguf = self.tmp / "m.gguf"
        p_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 32)
        p_zip = self.tmp / "m.pt"
        p_zip.write_bytes(b"PK\x03\x04" + b"\x00" * 32)
        p_pkl = self.tmp / "m.pkl"
        p_pkl.write_bytes(b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00}q\x00.")
        p_idx = self.tmp / "model.safetensors.index.json"
        p_idx.write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}), encoding="utf-8")

        files: list[tuple[str, Path]] = [
            ("gguf", p_gguf),
            ("zip", p_zip),
            ("pickle", p_pkl),
            ("index_json", p_idx),
            ("lora", write_safetensors(self.tmp / "lora.safetensors", {"lora_unet_down.weight": dummy})),
            ("packed_int4", write_safetensors(self.tmp / "packed_int4.safetensors", {**krea, "blocks.0.attn.wq.qweight": dummy, "blocks.0.attn.wq.wscales": dummy})),
            ("nvfp4", write_safetensors(self.tmp / "nvfp4.safetensors", {**krea, "blocks.0.attn.wq.weight_scale_2": dummy})),
            ("asym_w4a8", write_safetensors(self.tmp / "asym.safetensors", {**krea, "blocks.0.attn.wq.weight_s_rel": dummy})),
            ("convrot_mixed_int4", write_safetensors(self.tmp / "mixed_int4.safetensors", {
                **krea,
                "blocks.0.attn.wq.comfy_quant": pack_comfy_quant({"format": _CONVROT_MIXED_FMT, "linear_dtype": "int4"}),
            })),
            ("gptq", write_safetensors(self.tmp / "gptq.safetensors", {**krea, "blocks.0.attn.wq.qzeros": dummy})),
            ("awq", write_safetensors(self.tmp / "awq.safetensors", {**krea, "blocks.0.attn.wq.g_idx": dummy})),
            ("bnb", write_safetensors(self.tmp / "bnb.safetensors", {**krea, "blocks.0.attn.wq.absmax": dummy})),
            ("sealed", write_safetensors(self.tmp / "sealed.safetensors", krea, metadata={"quantfunc_metadata_kv": "1"})),
            ("legacy_flux", write_safetensors(self.tmp / "flux.safetensors", {"double_blocks.0.img_attn.qkv.weight": dummy})),
            ("legacy_wan", write_safetensors(self.tmp / "wan.safetensors", {"blocks.0.self_attn.q.weight": dummy})),
            ("unknown_arch", write_safetensors(self.tmp / "unk.safetensors", {"custom_net.fc.weight": dummy})),
            ("audio_vae", write_safetensors(self.tmp / "avae.safetensors", {"pre_block.attn.zero_k_bias": dummy})),
            ("conv_vae", write_safetensors(self.tmp / "cvae.safetensors", {"decoder.up_blocks.0.resnets.0.conv1.weight": dummy})),
        ]

        for label, path in files:
            with self.subTest(case=label):
                rc, out, _ = run_cli(["--in", str(path), "--inspect", "--json"])
                self.assertEqual(rc, 3, f"{label} expected rc=3, got {rc}")
                rep = json.loads(out)
                self.assertFalse(rep["convertible"])
                self.assertEqual(rep["status"], "blocked")
                self.assertTrue(rep["block_reasons"])
                dst = self.tmp / f"out_{label}.safetensors"
                rc2, _, _ = run_cli(["--in", str(path), "--out", str(dst), "--device", "cpu"])
                self.assertEqual(rc2, 3)
                self.assertFalse(dst.exists())

    def test_non_power_of_4_convrot_groupsize_refused(self) -> None:
        """T23: Non-power-of-4 convrot_groupsize (128, 512) refused with exit 3."""
        gen = torch.Generator().manual_seed(230)
        w = torch.randn((256, 512), generator=gen) * 0.1
        for bad_gs in (128, 512):
            src = self.tmp / f"gs_{bad_gs}.safetensors"
            t = make_canonical_int8_slot(
                w, "blocks.0.attn.wq",
                cq_obj={"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": bad_gs}
            )
            t["blocks.0.mlp.gate.weight"] = pack_tensor(w, "BF16")
            t["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")
            write_safetensors(src, t)
            self.assertEqual(run_cli(["--in", str(src), "--inspect"])[0], 3)

    def test_nonfinite_and_negative_scale_refused(self) -> None:
        """T25: NaN/Inf weights, FP8 0x7F NaN, NaN/Inf/neg scale, inv+zero scale, passthrough NaN -> exit 4."""
        gen = torch.Generator().manual_seed(250)
        base_w = torch.randn((256, 512), generator=gen) * 0.1
        txt_w = torch.randn((64, 128), generator=gen) * 0.1

        def check_exit4(name: str, tensors: dict[str, tuple[str, tuple[int, ...], bytes]], extra: list[str] = []) -> None:
            src = self.tmp / f"{name}.safetensors"
            dst = self.tmp / f"{name}_out.safetensors"
            write_safetensors(src, tensors)
            rc, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"] + extra)
            self.assertEqual(rc, 4, f"{name} expected exit 4, got {rc}")
            self.assertFalse(dst.exists())
            self.assertEqual(list(self.tmp.glob(".qf_convert_*.tmp")), [])

        w_nan = base_w.clone()
        w_nan[0, 0] = float("nan")
        check_exit4("w_nan", {"blocks.0.attn.wq.weight": pack_tensor(w_nan, "F32"), "blocks.0.mlp.gate.weight": pack_tensor(base_w, "F32"), "txtfusion.projector.weight": pack_tensor(txt_w, "BF16")})

        w_inf = base_w.clone()
        w_inf[0, 0] = float("inf")
        check_exit4("w_inf", {"blocks.0.attn.wq.weight": pack_tensor(w_inf, "F32"), "blocks.0.mlp.gate.weight": pack_tensor(base_w, "F32"), "txtfusion.projector.weight": pack_tensor(txt_w, "BF16")})

        # FP8 E4M3 0x7F is NaN
        fp8_raw = bytearray(256 * 512)
        fp8_raw[10] = 0x7F
        check_exit4("fp8_nan", {
            "blocks.0.attn.wq.weight": ("F8_E4M3", (256, 512), bytes(fp8_raw)),
            "blocks.0.attn.wq.weight_scale": pack_tensor(torch.tensor(1.0), "F32"),
            "blocks.0.mlp.gate.weight": pack_tensor(base_w, "F32"),
            "txtfusion.projector.weight": pack_tensor(txt_w, "BF16"),
        })

        q_fp8, s_fp8 = quantize_fp8_tensor(base_w, "F8_E4M3", "per_row_2d")
        s_neg = s_fp8.clone()
        s_neg[0, 0] = -0.1
        check_exit4("s_neg", {"blocks.0.attn.wq.weight": pack_tensor(q_fp8, "F8_E4M3"), "blocks.0.attn.wq.weight_scale": pack_tensor(s_neg, "F32"), "blocks.0.mlp.gate.weight": pack_tensor(base_w, "F32"), "txtfusion.projector.weight": pack_tensor(txt_w, "BF16")})

        s_nan = s_fp8.clone()
        s_nan[0, 0] = float("nan")
        check_exit4("s_nan", {"blocks.0.attn.wq.weight": pack_tensor(q_fp8, "F8_E4M3"), "blocks.0.attn.wq.weight_scale": pack_tensor(s_nan, "F32"), "blocks.0.mlp.gate.weight": pack_tensor(base_w, "F32"), "txtfusion.projector.weight": pack_tensor(txt_w, "BF16")})

        s_zero = s_fp8.clone()
        s_zero[0, 0] = 0.0
        check_exit4("s_inv_zero", {"blocks.0.attn.wq.weight": pack_tensor(q_fp8, "F8_E4M3"), "blocks.0.attn.wq.weight_scale": pack_tensor(s_zero, "F32"), "blocks.0.mlp.gate.weight": pack_tensor(base_w, "F32"), "txtfusion.projector.weight": pack_tensor(txt_w, "BF16")}, ["--scale-semantics", "inv"])

        txt_nan = txt_w.clone()
        txt_nan[0, 0] = float("nan")
        check_exit4("pass_nan", {"blocks.0.attn.wq.weight": pack_tensor(base_w, "BF16"), "blocks.0.mlp.gate.weight": pack_tensor(base_w, "BF16"), "txtfusion.projector.weight": pack_tensor(txt_nan, "F32")})

    def test_unaligned_k_handling_and_strict_mode(self) -> None:
        """T26: K%256!=0 kept dense by default with warning, exit 4 under --strict-slots, exit 4 if convrot=true."""
        gen = torch.Generator().manual_seed(260)
        w_ok = torch.randn((256, 512), generator=gen) * 0.1
        w_badk = torch.randn((256, 300), generator=gen) * 0.1
        src = self.tmp / "unaligned.safetensors"
        dst = self.tmp / "unaligned_out.safetensors"
        write_safetensors(src, {
            "blocks.0.attn.wq.weight": pack_tensor(w_ok, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w_badk, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        # Default: keep unaligned dense + warning
        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertEqual(rep["counts"]["skipped_unaligned_k_slots"], 1)
        out_t, _, _ = read_all_tensors(dst)
        self.assertEqual(out_t["blocks.0.mlp.gate.weight"].dtype, "BF16")

        # --strict-slots -> exit 4
        rc_s, _, _ = run_cli([
            "--in", str(src), "--out", str(self.tmp / "strict.safetensors"), "--device", "cpu", "--strict-slots"
        ])
        self.assertEqual(rc_s, 4)

        # Source claims convrot=true with K=300 -> exit 4
        src_cr = self.tmp / "convrot_badk.safetensors"
        write_safetensors(src_cr, {
            "blocks.0.attn.wq.weight": pack_tensor(torch.zeros((256, 300), dtype=torch.int8), "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(torch.ones((256, 1)), "F32"),
            "blocks.0.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
            "blocks.0.mlp.gate.weight": pack_tensor(w_ok, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        self.assertEqual(run_cli(["--in", str(src_cr), "--inspect"])[0], 4)

    def test_key_collision_and_ambiguous_scale_refused(self) -> None:
        """T28: Output key collision after wrapper strip & multiple scale suffixes on same layer -> exit 4."""
        gen = torch.Generator().manual_seed(280)
        w = torch.randn((256, 512), generator=gen) * 0.1
        # Collision after wrapper normalization
        src_col = self.tmp / "col.safetensors"
        write_safetensors(src_col, {
            "model.diffusion_model.blocks.0.attn.wq.weight": pack_tensor(w, "BF16"),
            "blocks.0.attn.wq.weight": pack_tensor(w, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc_c, _, err_c = run_cli(["--in", str(src_col), "--inspect"])
        self.assertEqual(rc_c, 4)
        self.assertIn("blocks.0.attn.wq.weight", err_c)

        # Ambiguous multiple scales
        q_fp8, s_fp8 = quantize_fp8_tensor(w, "F8_E4M3", "per_row_2d")
        src_amb = self.tmp / "amb.safetensors"
        write_safetensors(src_amb, {
            "blocks.0.attn.wq.weight": pack_tensor(q_fp8, "F8_E4M3"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s_fp8, "F32"),
            "blocks.0.attn.wq.scale_weight": pack_tensor(s_fp8, "F32"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        rc_a, _, err_a = run_cli(["--in", str(src_amb), "--inspect"])
        self.assertEqual(rc_a, 4)
        self.assertIn("scale_weight", err_a)

    def test_empty_safetensors_refused(self) -> None:
        """T41: 0-tensor safetensors and metadata-only safetensors refused with exit 4."""
        for name, hdr in (("empty", {}), ("meta_only", {"__metadata__": {"a": "b"}})):
            p = self.tmp / f"{name}.safetensors"
            hb = json.dumps(hdr).encode("utf-8")
            p.write_bytes(struct.pack("<Q", len(hb)) + hb)
            self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 4)


class TestSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_sec_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_malformed_and_adversarial_headers(self) -> None:
        """T24: Truncated, hdr_len=0, hdr_len>128MiB, NUL in header, dup JSON key, bad offsets -> 4; family conflict -> 3."""
        p_trunc = self.tmp / "trunc.safetensors"
        p_trunc.write_bytes(b"\x01\x02\x03")
        self.assertEqual(run_cli(["--in", str(p_trunc), "--inspect"])[0], 4)

        p_zero = self.tmp / "zero.safetensors"
        p_zero.write_bytes(struct.pack("<Q", 0))
        self.assertEqual(run_cli(["--in", str(p_zero), "--inspect"])[0], 4)

        p_big = self.tmp / "big.safetensors"
        p_big.write_bytes(struct.pack("<Q", 200 * 1024 * 1024) + b"{}")
        self.assertEqual(run_cli(["--in", str(p_big), "--inspect"])[0], 4)

        p_nul = self.tmp / "nul.safetensors"
        hb_nul = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}\x00'
        p_nul.write_bytes(struct.pack("<Q", len(hb_nul)) + hb_nul + b"\x00" * 4)
        self.assertEqual(run_cli(["--in", str(p_nul), "--inspect"])[0], 4)

        p_dup = self.tmp / "dup.safetensors"
        hb_dup = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        p_dup.write_bytes(struct.pack("<Q", len(hb_dup)) + hb_dup + b"\x00" * 4)
        self.assertEqual(run_cli(["--in", str(p_dup), "--inspect"])[0], 4)

        p_oob = self.tmp / "oob.safetensors"
        hb_oob = json.dumps({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
        p_oob.write_bytes(struct.pack("<Q", len(hb_oob)) + hb_oob + b"\x00" * 4)
        self.assertEqual(run_cli(["--in", str(p_oob), "--inspect"])[0], 4)

        # --family conflict -> exit 3
        p_krea = write_safetensors(self.tmp / "k.safetensors", make_krea2_dense_tensors())
        self.assertEqual(run_cli(["--in", str(p_krea), "--inspect", "--family", "qwenimage21"])[0], 3)

    def test_header_shape_bounds_json_const_recursion_meta_types(self) -> None:
        """T47: Negative dim, dim>2^31-1, ndim>16, bool dim, JSON NaN/Inf, RecursionError, non-str metadata -> exit 4."""
        def write_raw_hdr(name: str, raw_hdr: bytes, payload: bytes = b"") -> Path:
            p = self.tmp / f"{name}.safetensors"
            p.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + payload)
            return p

        cases = [
            write_raw_hdr("neg_dim", json.dumps({"a": {"dtype": "F32", "shape": [-2, -4], "data_offsets": [0, 32]}}).encode(), b"\x00" * 32),
            write_raw_hdr("huge_dim", json.dumps({"a": {"dtype": "U8", "shape": [2**31], "data_offsets": [0, 0]}}).encode()),
            write_raw_hdr("ndim17", json.dumps({"a": {"dtype": "U8", "shape": [1] * 17, "data_offsets": [0, 1]}}).encode(), b"\x00"),
            write_raw_hdr("bool_dim", b'{"a":{"dtype":"F32","shape":[true,256],"data_offsets":[0,1024]}}', b"\x00" * 1024),
            write_raw_hdr("json_nan", b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"x":NaN}}', b"\x00" * 4),
            write_raw_hdr("json_inf", b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"x":Infinity}}', b"\x00" * 4),
            write_raw_hdr("deep_nest", (b'{"a":' * 1500) + b"1" + (b"}" * 1500)),
            write_raw_hdr("meta_int", b'{"__metadata__":{"k":123},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', b"\x00" * 4),
        ]
        for p in cases:
            with self.subTest(case=p.name):
                self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 4)

    def test_filesystem_guards_fifo_same_file_overwrite_diskspace(self) -> None:
        """T27: Dir input, FIFO input (<0.5s), nonexistent, --in==--out (same/sym/hard), existing --out, low disk -> exit 5."""
        src = write_safetensors(self.tmp / "src.safetensors", make_krea2_dense_tensors())
        dst = self.tmp / "dst.safetensors"

        # Directory input
        self.assertEqual(run_cli(["--in", str(self.tmp), "--inspect"])[0], 5)
        # Nonexistent input
        self.assertEqual(run_cli(["--in", str(self.tmp / "missing.safetensors"), "--inspect"])[0], 5)
        # FIFO input must NOT block (< 0.5s)
        fifo = self.tmp / "pipe.safetensors"
        os.mkfifo(fifo)
        t0 = time.monotonic()
        rc_fifo, _, _ = run_cli(["--in", str(fifo), "--inspect"])
        self.assertEqual(rc_fifo, 5)
        self.assertLess(time.monotonic() - t0, 0.5)

        # --in == --out (same path, symlink, hardlink)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(src), "--device", "cpu", "--overwrite"])[0], 5)
        sym = self.tmp / "sym.safetensors"
        os.symlink(src, sym)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(sym), "--device", "cpu", "--overwrite"])[0], 5)
        hlink = self.tmp / "hard.safetensors"
        os.link(src, hlink)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(hlink), "--device", "cpu", "--overwrite"])[0], 5)

        # Existing --out without --overwrite -> exit 5, content untouched
        sentinel = b"DO_NOT_CLOBBER"
        dst.write_bytes(sentinel)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])[0], 5)
        self.assertEqual(dst.read_bytes(), sentinel)

        # Disk space guard -> exit 5
        fake_usage = shutil._ntuple_diskusage(1024, 1024, 1024)
        with mock.patch("shutil.disk_usage", return_value=fake_usage):
            self.assertEqual(run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--overwrite"])[0], 5)
        self.assertEqual(dst.read_bytes(), sentinel)

        # --overwrite succeeds atomically
        self.assertEqual(run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--overwrite"])[0], 0)
        self.assertNotEqual(dst.read_bytes(), sentinel)

    def test_dangling_symlink_fifo_out_mkstemp_and_sigint_130(self) -> None:
        """T48: Dangling symlink --out (incl. os.link ENOTSUP lexists fallback), FIFO/dir --out, mkstemp, SIGINT->130."""
        src = write_safetensors(self.tmp / "src.safetensors", make_krea2_dense_tensors())

        # Dangling symlink --out
        dangling_target = self.tmp / "does_not_exist_target.safetensors"
        dangling_link = self.tmp / "dangling_out.safetensors"
        os.symlink(dangling_target, dangling_link)
        # Without --overwrite -> exit 5
        self.assertEqual(run_cli(["--in", str(src), "--out", str(dangling_link), "--device", "cpu"])[0], 5)
        self.assertTrue(os.path.islink(dangling_link))
        self.assertFalse(dangling_target.exists())

        # Direct atomic_publish test with os.link raising ENOTSUP -> lexists catches dangling symlink!
        tmp_f = self.tmp / ".qf_convert_fake.tmp"
        tmp_f.write_bytes(b"payload")
        with mock.patch("os.link", side_effect=OSError(errno.ENOTSUP, "hardlinks unsupported")):
            with self.assertRaises(qcc.IoEnvError):
                qcc.atomic_publish(str(tmp_f), str(dangling_link), overwrite=False)
        self.assertTrue(os.path.islink(dangling_link))
        self.assertFalse(dangling_target.exists())
        tmp_f.unlink()

        # With --overwrite -> atomically replaces symlink itself (never creates dangling_target)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(dangling_link), "--device", "cpu", "--overwrite"])[0], 0)
        self.assertFalse(os.path.islink(dangling_link))
        self.assertTrue(dangling_link.is_file())
        self.assertFalse(dangling_target.exists())

        # FIFO and directory as --out refused even WITH --overwrite -> exit 5
        out_fifo = self.tmp / "out_fifo.safetensors"
        os.mkfifo(out_fifo)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(out_fifo), "--device", "cpu", "--overwrite"])[0], 5)
        out_dir = self.tmp / "out_dir"
        out_dir.mkdir()
        self.assertEqual(run_cli(["--in", str(src), "--out", str(out_dir), "--device", "cpu", "--overwrite"])[0], 5)

        # SIGINT during write -> cleans .tmp and returns exit 130
        dst_sig = self.tmp / "sig_out.safetensors"
        real_write_slot = qcc._write_slot

        def _trigger_sigint(*args, **kwargs):
            os.kill(os.getpid(), signal.SIGINT)
            return real_write_slot(*args, **kwargs)

        with mock.patch.object(qcc, "_write_slot", side_effect=_trigger_sigint):
            rc_sig, _, _ = run_cli(["--in", str(src), "--out", str(dst_sig), "--device", "cpu"])
        self.assertEqual(rc_sig, 130)
        self.assertFalse(dst_sig.exists())
        self.assertEqual(list(self.tmp.glob(".qf_convert_*.tmp")), [])


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_ver_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_verify_catches_corrupted_weight_before_publish(self) -> None:
        """T29: Corrupted quantized weights caught by --verify before atomic publish; zero .out or .tmp."""
        src = write_safetensors(self.tmp / "v.safetensors", make_krea2_dense_tensors())
        dst = self.tmp / "v_out.safetensors"

        orig_quant = qcc.quantize_convrot256_chunk

        def bad_quant(w_chunk_f32: torch.Tensor, device: torch.device):
            q, s = orig_quant(w_chunk_f32, device)
            return -q, s  # sign flip -> cos_sim == -1.0

        with mock.patch.object(qcc, "quantize_convrot256_chunk", side_effect=bad_quant):
            rc, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
        self.assertEqual(rc, 4)
        self.assertFalse(dst.exists())
        self.assertEqual(list(self.tmp.glob(".qf_convert_*.tmp")), [])


class TestAtomicity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_atom_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mid_write_exception_cleans_tmp(self) -> None:
        """T30: Mid-write exception deletes .tmp and preserves existing --out."""
        src = write_safetensors(self.tmp / "a.safetensors", make_krea2_dense_tensors())
        dst = self.tmp / "a_out.safetensors"
        dst.write_bytes(b"ORIGINAL_VALID_TARGET")

        with mock.patch.object(qcc, "_write_dense", side_effect=qcc.DataIntegrityError("boom")):
            rc, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--overwrite"])
        self.assertEqual(rc, 4)
        self.assertEqual(dst.read_bytes(), b"ORIGINAL_VALID_TARGET")
        self.assertEqual(list(self.tmp.glob(".qf_convert_*.tmp")), [])


class TestCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_cli_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_invalid_cli_args_exit_2(self) -> None:
        """T31: Missing --out, non-positive --verify-samples, unsupported --wrapper keep -> exit 2."""
        src = write_safetensors(self.tmp / "c.safetensors", make_krea2_dense_tensors(wrapper="diffusion_model."))
        self.assertEqual(run_cli(["--in", str(src)])[0], 2)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(self.tmp / "o.safetensors"), "--verify-samples", "0"])[0], 2)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(self.tmp / "o.safetensors"), "--verify-samples", "-3"])[0], 2)
        self.assertEqual(run_cli(["--in", str(src), "--out", str(self.tmp / "o.safetensors"), "--wrapper", "keep"])[0], 2)

    def test_convert_json_schema_and_explicit_valid_wrappers(self) -> None:
        """T54: Convert mode --json full schema + explicit valid wrappers pass qf_file_hints."""
        src = write_safetensors(self.tmp / "c54.safetensors", make_krea2_dense_tensors())
        for wrap in ("model.diffusion_model.", "transformer."):
            dst = self.tmp / f"out_{wrap.replace('.', '_')}.safetensors"
            rc, out, err = run_cli([
                "--in", str(src), "--out", str(dst), "--device", "cpu",
                "--wrapper", wrap, "--verify", "--json"
            ])
            self.assertEqual(rc, 0, err)
            rep = json.loads(out)
            self.assertEqual(rep["command"], "convert")
            self.assertEqual(rep["output_wrapper"], wrap)
            self.assertEqual(rep["header_self_check"], "pass")
            for k in ("output_path", "elapsed_seconds", "peak_rss_mb", "peak_vram_mb", "re_quantized_layers", "verify"):
                self.assertIn(k, rep)
            for vk in ("samples", "min_cos_sim_fp32_act", "max_rel_l2_fp32_act", "min_cos_sim_w8a8", "max_rel_l2_w8a8", "max_abs_err", "passed"):
                self.assertIn(vk, rep["verify"])
            self.assertTrue(rep["verify"]["passed"])
            qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")


# ---------------------------------------------------------------------------
# T42 - T46, T50, T52, T53: Device, Env, Shards, DenseINT8, Geometry, Serial, Positivity, Dialects
# ---------------------------------------------------------------------------

class TestDevice(unittest.TestCase):
    def test_cuda_cpu_parity(self) -> None:
        """T42: CUDA path and CPU path numerical parity on ConvRot256 quantization."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        gen = torch.Generator().manual_seed(420)
        w = torch.randn((512, 512), generator=gen, dtype=torch.float32) * 0.2
        q_cpu, s_cpu = qcc.quantize_convrot256_chunk(w, device=torch.device("cpu"))
        q_gpu, s_gpu = qcc.quantize_convrot256_chunk(w, device=torch.device("cuda"))
        q_gpu_c = q_gpu.cpu()
        s_gpu_c = s_gpu.cpu()
        s_max_rel = float(((s_cpu - s_gpu_c).abs() / s_cpu).max().item())
        max_q_diff = int((q_cpu.to(torch.int32) - q_gpu_c.to(torch.int32)).abs().max().item())
        cos = float(
            torch.nn.functional.cosine_similarity(
                (q_cpu.float() * s_cpu).reshape(-1),
                (q_gpu_c.float() * s_gpu_c).reshape(-1),
                dim=0,
            ).item()
        )
        self.assertLess(s_max_rel, 1e-5)
        self.assertLessEqual(max_q_diff, 1)
        self.assertGreaterEqual(cos, 0.999999)


class TestEnvAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_env_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cuda_unavail_no_torch_convert_and_bad_enums(self) -> None:
        """T43: --device cuda without GPU -> 5; no torch in convert -> 5; --chunk-rows<=0 & bad enums -> 2."""
        src = write_safetensors(self.tmp / "e.safetensors", make_krea2_dense_tensors())
        dst = self.tmp / "e_out.safetensors"

        with mock.patch("torch.cuda.is_available", return_value=False):
            rc, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cuda"])
        self.assertEqual(rc, 5)

        with mock.patch.dict(sys.modules, {"torch": None}):
            rc_nt, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])
        self.assertEqual(rc_nt, 5)

        for bad_args in (
            ["--in", str(src), "--out", str(dst), "--chunk-rows", "0"],
            ["--in", str(src), "--out", str(dst), "--chunk-rows", "-1"],
            ["--in", str(src), "--inspect", "--family", "unknown_fam"],
            ["--in", str(src), "--inspect", "--dense-dtype", "fp64"],
            ["--in", str(src), "--inspect", "--scale-semantics", "div"],
            ["--in", str(src), "--inspect", "--wrapper", "diffusion_model."],
        ):
            with self.subTest(args=bad_args):
                self.assertEqual(run_cli(bad_args)[0], 2)


class TestInputFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_in_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_shard_naming_heuristic_and_valid_symlink(self) -> None:
        """T44: Shard filename missing anchors -> 3; complete structure -> 0 + warning; valid symlink -> 0."""
        gen = torch.Generator().manual_seed(440)
        p_partial = self.tmp / "model-00001-of-00004.safetensors"
        write_safetensors(p_partial, {"blocks.5.attn.wq.weight": pack_tensor(torch.randn((256, 512), generator=gen), "BF16")})
        self.assertEqual(run_cli(["--in", str(p_partial), "--inspect"])[0], 3)

        p_full_shard = self.tmp / "krea2-00001-of-00004.safetensors"
        write_safetensors(p_full_shard, make_krea2_dense_tensors())
        rc, out, _ = run_cli(["--in", str(p_full_shard), "--inspect", "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(any("multi-shard" in w for w in json.loads(out)["warnings"]))

        # Valid symlink to regular safetensors
        sym_in = self.tmp / "link_in.safetensors"
        os.symlink(p_full_shard, sym_in)
        dst = self.tmp / "sym_out.safetensors"
        rc_s, _, err_s = run_cli(["--in", str(sym_in), "--out", str(dst), "--device", "cpu"])
        self.assertEqual(rc_s, 0, err_s)


class TestDenseInt8(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_di8_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_int8_on_must_stay_dense_all_three_cases(self) -> None:
        """T45: Must-stay-dense I8: (1) rotated->unrotate+dequant, (2) unrotated->dequant, (3) bare->exit 3."""
        gen = torch.Generator().manual_seed(450)
        w_slot = torch.randn((256, 512), generator=gen) * 0.1
        w_dense = torch.randn((128, 256), generator=gen) * 0.1

        # Case 1: convrot=true gs=256 on txtfusion.projector
        t1 = {
            "blocks.0.attn.wq.weight": pack_tensor(w_slot, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w_slot, "BF16"),
            **make_canonical_int8_slot(w_dense, "txtfusion.projector"),
        }
        src1 = self.tmp / "di8_rot.safetensors"
        dst1 = self.tmp / "di8_rot_out.safetensors"
        write_safetensors(src1, t1)
        rc1, _, e1 = run_cli(["--in", str(src1), "--out", str(dst1), "--device", "cpu", "--dense-dtype", "fp32"])
        self.assertEqual(rc1, 0, e1)
        out_t1, _, raw1 = read_all_tensors(dst1)
        self.assertEqual(out_t1["txtfusion.projector.weight"].dtype, "F32")
        self.assertNotIn("txtfusion.projector.comfy_quant", out_t1)
        w_rec = qcc.bytes_to_tensor(raw1["txtfusion.projector.weight"], "F32", (128, 256))
        cos = float(torch.nn.functional.cosine_similarity(w_rec.reshape(-1), w_dense.reshape(-1), dim=0).item())
        self.assertGreater(cos, 0.999)

        # Case 2: convrot=false on txtfusion.projector
        s_u = (w_dense.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-30)
        q_u = (w_dense / s_u).round().clamp(-127, 127).to(torch.int8)
        src2 = self.tmp / "di8_unrot.safetensors"
        dst2 = self.tmp / "di8_unrot_out.safetensors"
        write_safetensors(src2, {
            "blocks.0.attn.wq.weight": pack_tensor(w_slot, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w_slot, "BF16"),
            "txtfusion.projector.weight": pack_tensor(q_u, "I8"),
            "txtfusion.projector.weight_scale": pack_tensor(s_u, "F32"),
            "txtfusion.projector.comfy_quant": pack_comfy_quant({"format": "int8_tensorwise", "convrot": False}),
        })
        rc2, _, e2 = run_cli(["--in", str(src2), "--out", str(dst2), "--device", "cpu", "--dense-dtype", "fp32"])
        self.assertEqual(rc2, 0, e2)
        _, _, raw2 = read_all_tensors(dst2)
        w_rec2 = qcc.bytes_to_tensor(raw2["txtfusion.projector.weight"], "F32", (128, 256))
        cos2 = float(torch.nn.functional.cosine_similarity(w_rec2.reshape(-1), w_dense.reshape(-1), dim=0).item())
        self.assertGreater(cos2, 0.999)

        # Case 3: bare INT8 on txtfusion.projector without --assume-* -> exit 3
        src3 = self.tmp / "di8_bare.safetensors"
        write_safetensors(src3, {
            "blocks.0.attn.wq.weight": pack_tensor(w_slot, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w_slot, "BF16"),
            "txtfusion.projector.weight": pack_tensor(q_u, "I8"),
            "txtfusion.projector.weight_scale": pack_tensor(s_u, "F32"),
        })
        self.assertEqual(run_cli(["--in", str(src3), "--inspect"])[0], 3)


class TestGeometryAndDoS(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_geom_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_groupsize_bounds_zero_k_zero_slots_missing_scale(self) -> None:
        """T46: gs=1024&K=512->4; gs=16384->3; gs=True->4; K=0->4; 0 effective slots->3; bare INT8 no scale->4."""
        gen = torch.Generator().manual_seed(460)
        w = torch.randn((256, 512), generator=gen) * 0.1
        txt = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")

        # 1. gs=1024 > K=512 -> exit 4
        p1 = write_safetensors(self.tmp / "gs1024.safetensors", {
            **make_canonical_int8_slot(w, "blocks.0.attn.wq", cq_obj={"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 1024}),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p1), "--inspect"])[0], 4)

        # 2. gs=16384 (> 4096 DoS guard) -> exit 3
        p2 = write_safetensors(self.tmp / "gs16384.safetensors", {
            **make_canonical_int8_slot(w, "blocks.0.attn.wq", cq_obj={"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16384}),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p2), "--inspect"])[0], 3)

        # 3. gs=True (bool!) -> exit 4
        p3 = write_safetensors(self.tmp / "gsbool.safetensors", {
            **make_canonical_int8_slot(w, "blocks.0.attn.wq", cq_obj={"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": True}),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p3), "--inspect"])[0], 4)

        # 4. K=0 slot -> exit 4
        p4 = write_safetensors(self.tmp / "kzero.safetensors", {
            "blocks.0.attn.wq.weight": ("BF16", (256, 0), b""),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p4), "--inspect"])[0], 4)

        # 5. All whitelist slots have K%256!=0 -> effective quantized slots == 0 -> exit 3
        p5 = write_safetensors(self.tmp / "zeroslots.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(torch.randn((256, 300), generator=gen), "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(torch.randn((256, 300), generator=gen), "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p5), "--inspect"])[0], 3)

        # 6. Bare INT8 missing scale -> exit 4
        p6 = write_safetensors(self.tmp / "noscale.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(torch.zeros((256, 512), dtype=torch.int8), "I8"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p6), "--inspect"])[0], 4)


class TestSerialization(unittest.TestCase):
    def test_zero_numel_0d_scalars_slice_isolation_and_zero_warnings(self) -> None:
        """T50: 0-numel, 0-D multi-byte scalars (BF16/FP32/FP16/F8_E4M3), slice isolation, zero UserWarning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # 0-numel
            t0 = qcc.bytes_to_tensor(b"", "F32", (0, 256))
            self.assertEqual(tuple(t0.shape), (0, 256))
            self.assertEqual(qcc.tensor_to_bytes(t0), b"")

            # 0-D multi-byte & 1-byte scalars
            for dt_name, exp_len, val in (
                ("BF16", 2, 1.5),
                ("F32", 4, 3.25),
                ("F16", 2, -2.5),
                ("F8_E4M3", 1, 2.0),
            ):
                dt = qcc._torch_dtype(torch, dt_name)
                sc = torch.tensor(val, dtype=dt)
                self.assertEqual(sc.ndim, 0)
                raw = qcc.tensor_to_bytes(sc)
                self.assertEqual(len(raw), exp_len)
                rec = qcc.bytes_to_tensor(raw, dt_name, ())
                self.assertEqual(rec.ndim, 0)
                self.assertEqual(float(rec.float().item()), float(sc.float().item()))

            # Non-zero-offset contiguous slice isolation
            parent = torch.arange(5 * 256, dtype=torch.float32).reshape(5, 256)
            sub = parent[1:3]
            self.assertNotEqual(sub.storage_offset(), 0)
            raw_sub = qcc.tensor_to_bytes(sub)
            self.assertEqual(len(raw_sub), 2 * 256 * 4)
            rec_sub = qcc.bytes_to_tensor(raw_sub, "F32", (2, 256))
            self.assertTrue(torch.equal(rec_sub, sub))

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(len(user_warnings), 0, f"unexpected UserWarnings: {user_warnings}")


class TestScalePositivity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_pos_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_zero_scale_zero_row_clamp_nonzero_row_refused_and_zero_ref_verify(self) -> None:
        """T52: Mode B scale==0 on zero row->clamped 1e-30 + verify pass; nonzero row->exit 4; all-zero layer verify pass."""
        gen = torch.Generator().manual_seed(520)
        w = torch.randn((256, 512), generator=gen) * 0.1
        q, s = qcc.quantize_convrot256_chunk(w, device=torch.device("cpu"))
        txt = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")

        # 1. Zero scale on all-zero INT8 row -> clamped to 1e-30 + warning + --verify passes
        q_z = q.clone()
        s_z = s.clone()
        q_z[5, :] = 0
        s_z[5, 0] = 0.0
        src1 = self.tmp / "zrow_ok.safetensors"
        dst1 = self.tmp / "zrow_ok_out.safetensors"
        write_safetensors(src1, {
            "blocks.0.attn.wq.weight": pack_tensor(q_z, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s_z, "F32"),
            "blocks.0.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
            "blocks.0.mlp.gate.weight": pack_tensor(torch.zeros((256, 512), dtype=torch.float32), "F32"),  # all-zero ref layer!
            "txtfusion.projector.weight": txt,
        })
        rc1, out1, err1 = run_cli(["--in", str(src1), "--out", str(dst1), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc1, 0, err1)
        rep1 = json.loads(out1)
        self.assertTrue(rep1["verify"]["passed"])
        self.assertTrue(any("clamped" in wm for wm in rep1["warnings"]))
        _, _, raw1 = read_all_tensors(dst1)
        s_out = qcc.bytes_to_tensor(raw1["blocks.0.attn.wq.weight_scale"], "F32", (256, 1))
        self.assertTrue((s_out > 0.0).all())
        expected_min_f32 = float(torch.tensor(qcc.MIN_SCALE_CLAMP, dtype=torch.float32).item())
        self.assertEqual(float(s_out[5, 0].item()), expected_min_f32)

        # 2. Zero scale on non-zero INT8 row -> exit 4
        q_bad = q.clone()
        s_bad = s.clone()
        q_bad[5, 0] = 7
        s_bad[5, 0] = 0.0
        src2 = self.tmp / "zrow_bad.safetensors"
        dst2 = self.tmp / "zrow_bad_out.safetensors"
        write_safetensors(src2, {
            "blocks.0.attn.wq.weight": pack_tensor(q_bad, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s_bad, "F32"),
            "blocks.0.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(src2), "--out", str(dst2), "--device", "cpu"])[0], 4)
        self.assertFalse(dst2.exists())


class TestDialects(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_dial_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_comfy_quant_fp8_1x1_scale_root_sentinel_and_nonweight_fp8(self) -> None:
        """T53: Per-layer .comfy_quant FP8, INT8 [1,1] scale, root scaled_fp8 sentinel, non-weight FP8 buffer."""
        gen = torch.Generator().manual_seed(530)
        w1 = torch.randn((256, 512), generator=gen) * 0.1
        w2 = torch.randn((256, 512), generator=gen) * 0.1
        w3 = torch.randn((256, 512), generator=gen) * 0.1
        w4 = torch.randn((256, 512), generator=gen) * 0.1
        q1, s1 = quantize_fp8_tensor(w1, "F8_E4M3", "per_row_2d")
        q2, s2 = quantize_fp8_tensor(w2, "F8_E4M3", "blockwise", (128, 128))
        q3, s3 = quantize_fp8_tensor(w3, "F8_E5M2", "scalar")
        q_txt, s_txt = quantize_fp8_tensor(torch.randn((64, 128), generator=gen) * 0.1, "F8_E4M3", "scalar")
        buf_fp8 = (torch.randn((2, 64), generator=gen) * 0.1).to(torch.float8_e4m3fn)

        pfx = "model.diffusion_model."
        t: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            # Root sentinel WITHOUT wrapper must NOT break wrapper uniformity!
            "scaled_fp8": ("BF16", (0,), b""),
            f"{pfx}blocks.0.attn.wq.weight": pack_tensor(q1, "F8_E4M3"),
            f"{pfx}blocks.0.attn.wq.weight_scale": pack_tensor(s1, "F32"),
            f"{pfx}blocks.0.attn.wq.comfy_quant": pack_comfy_quant({"format": "float8_e4m3fn"}),
            f"{pfx}blocks.0.attn.wk.weight": pack_tensor(q2, "F8_E4M3"),
            f"{pfx}blocks.0.attn.wk.weight_scale": pack_tensor(s2, "F32"),
            f"{pfx}blocks.0.attn.wk.comfy_quant": pack_comfy_quant({
                "format": "float8_e4m3fn_blockwise", "weight_block_size": [128, 128]
            }),
            f"{pfx}blocks.0.attn.wv.weight": pack_tensor(q3, "F8_E5M2"),
            f"{pfx}blocks.0.attn.wv.weight_scale": pack_tensor(s3, "F32"),
            f"{pfx}blocks.0.attn.wv.comfy_quant": pack_comfy_quant({"format": "float8_e5m2"}),
            # INT8 with [1, 1] scale
            **make_canonical_int8_slot(w4, f"{pfx}blocks.0.mlp.gate", scale_shape_mode="1x1"),
            # Dense FP8 with stale .comfy_quant
            f"{pfx}txtfusion.projector.weight": pack_tensor(q_txt, "F8_E4M3"),
            f"{pfx}txtfusion.projector.weight_scale": pack_tensor(s_txt, "F32"),
            f"{pfx}txtfusion.projector.comfy_quant": pack_comfy_quant({"format": "float8_e4m3fn"}),
            # Non-.weight FP8 buffer
            f"{pfx}blocks.0.scale_shift_table": pack_tensor(buf_fp8, "F8_E4M3"),
        }
        src = self.tmp / "dialects.safetensors"
        dst = self.tmp / "dialects_out.safetensors"
        write_safetensors(src, t)

        rc, out, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify", "--json"])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertEqual(rep["output_wrapper"], pfx)  # wrapper uniformity preserved despite root scaled_fp8!
        out_t, _, out_raw = read_all_tensors(dst)
        self.assertEqual([k for k, v in out_t.items() if v.dtype in qcc.FP8_DTYPES], [])
        self.assertNotIn("scaled_fp8", out_t)
        self.assertNotIn(f"{pfx}txtfusion.projector.comfy_quant", out_t)
        self.assertEqual(out_t[f"{pfx}blocks.0.scale_shift_table"].dtype, "BF16")
        self.assertEqual(out_t[f"{pfx}blocks.0.mlp.gate.weight_scale"].shape, (256, 1))
        self.assertEqual(out_raw[f"{pfx}blocks.0.attn.wq.comfy_quant"], qcc.CANONICAL_COMFY_QUANT_BYTES)
        qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")


# ---------------------------------------------------------------------------
# T32 - T38, T55: 8 Real Executable Mutation Tests (mock.patch)
# ---------------------------------------------------------------------------

class TestMutation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_mut_"))

    def tearDown(self) -> None:
        qcc._ROT_CACHE.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mut_walsh_instead_of_regular_convrot_basis(self) -> None:
        """T32 (Mutation M1): Replacing Regular H4 with Walsh basis MUST fail math & ref verify."""
        walsh_h4 = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
        gen = torch.Generator().manual_seed(320)
        w = torch.randn((256, 512), generator=gen) * 0.1
        x = torch.randn((16, 512), generator=gen)
        # True ConvRot regular basis reference (unmutated)
        qcc._ROT_CACHE.clear()
        h256_true = qcc.build_convrot_basis(256, device="cpu")
        x_rot_true = torch.matmul(x.reshape(16, 2, 256), h256_true).reshape(16, 512)
        y_ref = x @ w.T

        with mock.patch.object(qcc, "H4_ROWS", walsh_h4):
            qcc._ROT_CACHE.clear()
            # Mutated quantization uses Walsh instead of ConvRot regular basis
            q_mut, s_mut = qcc.quantize_convrot256_chunk(w, device=torch.device("cpu"))
            # Must fail TestMath H16 diamond check
            with self.assertRaises(AssertionError):
                TestMath("test_convrot_basis_properties_and_h16_equiv").test_convrot_basis_properties_and_h16_equiv()

        # Engine online activation uses TRUE ConvRot regular basis -> cos_sim collapses to ~0!
        y_mut = (x_rot_true @ q_mut.float().T) * s_mut.T
        cos = float(torch.nn.functional.cosine_similarity(y_ref.reshape(-1), y_mut.reshape(-1), dim=0).item())
        self.assertLess(abs(cos), 0.25)

    def test_mut_inverted_scale_direction(self) -> None:
        """T33 (Mutation M2): Inverting quantization scale direction MUST fail verify_converted_checkpoint."""
        src = write_safetensors(self.tmp / "m2.safetensors", make_krea2_dense_tensors())
        dst = self.tmp / "m2_out.safetensors"

        orig_quant = qcc.quantize_convrot256_chunk

        def bad_quant(w_chunk_f32: torch.Tensor, device: torch.device):
            q, s = orig_quant(w_chunk_f32, device)
            return q, (1.0 / s)  # inverted scale direction!

        with mock.patch.object(qcc, "quantize_convrot256_chunk", side_effect=bad_quant):
            rc, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
        self.assertEqual(rc, 4)
        self.assertFalse(dst.exists())

    def test_mut_dense_layer_accidentally_quantized(self) -> None:
        """T34 (Mutation M3): Relaxing whitelist to allow txtfusion.*/to_gate_logits MUST fail TestFamilies."""
        orig_match = qcc.match_quantizable_slot

        def leaky_match(family: str, normalized_slot: str) -> str | None:
            if normalized_slot.startswith("txtfusion.") or normalized_slot.endswith(".to_gate_logits"):
                return "main"
            return orig_match(family, normalized_slot)

        with mock.patch.object(qcc, "match_quantizable_slot", side_effect=leaky_match):
            t = TestFamilies("test_all_8_families_whitelist_and_dense_protection")
            t.setUp()
            try:
                with self.assertRaises(AssertionError):
                    t.test_all_8_families_whitelist_and_dense_protection()
            finally:
                t.tearDown()

    def test_mut_bare_int8_silent_guess(self) -> None:
        """T35 (Mutation M4): Bypassing bare INT8 fail-closed guard MUST fail TestNegative bare INT8 test."""
        with mock.patch.object(qcc, "_resolve_bare_int8_assumption", return_value=(False, None)):
            t = TestNegative("test_bare_int8_without_assume_refused")
            t.setUp()
            try:
                with self.assertRaises(AssertionError):
                    t.test_bare_int8_without_assume_refused()
            finally:
                t.tearDown()

    def test_mut_leaked_fp8_quantization_metadata(self) -> None:
        """T36 (Mutation M5): Disabling _quantization_metadata stripping MUST fail self_check & qf_file_hints."""
        src = write_safetensors(
            self.tmp / "m5.safetensors",
            make_krea2_dense_tensors(),
            metadata={"_quantization_metadata": json.dumps({"layers": {"blocks.0.attn.wq": {"format": "float8_e4m3fn"}}})},
        )
        dst = self.tmp / "m5_out.safetensors"
        fh, st = qcc.open_regular_file_nonblock(str(src))
        with fh:
            tensors, meta, data_start = qcc.read_safetensors_header(fh, st.st_size, path=str(src))
            cq = qcc.read_comfy_quant_payloads(fh, tensors, data_start)
            # Mutate ONLY planning so _quantization_metadata leaks into output_header_bytes
            with mock.patch.object(qcc, "STRIP_META_KEYS", frozenset()):
                plan = qcc.build_conversion_plan(str(src), st.st_size, data_start, tensors, meta, cq)
            self.assertIn("_quantization_metadata", plan.output_metadata)
            # Unmutated self_check_output_header MUST reject the leaked metadata
            with self.assertRaises(qcc.DataIntegrityError):
                qcc.write_converted_checkpoint(fh, st, plan, str(dst), device_arg="cpu")
            # And if published bypassing self_check, qf_file_hints MUST also reject!
            with mock.patch.object(qcc, "self_check_output_header"):
                qcc.write_converted_checkpoint(fh, st, plan, str(dst), device_arg="cpu")
            with self.assertRaises(RuntimeError):
                qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")

    def test_mut_leaked_fp8_on_must_stay_dense(self) -> None:
        """T37 (Mutation M6): Bypassing dense FP8 dequantization MUST fail self_check & qf_file_hints."""
        gen = torch.Generator().manual_seed(370)
        q_txt, s_txt = quantize_fp8_tensor(torch.randn((64, 128), generator=gen) * 0.1, "F8_E4M3", "scalar")
        t = make_krea2_dense_tensors(seed=37)
        t["txtfusion.projector.weight"] = pack_tensor(q_txt, "F8_E4M3")
        t["txtfusion.projector.weight_scale"] = pack_tensor(s_txt, "F32")
        src = write_safetensors(self.tmp / "m6.safetensors", t)
        dst = self.tmp / "m6_out.safetensors"

        fh, st = qcc.open_regular_file_nonblock(str(src))
        with fh:
            tensors, meta, data_start = qcc.read_safetensors_header(fh, st.st_size, path=str(src))
            cq = qcc.read_comfy_quant_payloads(fh, tensors, data_start)
            # Mutate FP8_DTYPES during planning so dense FP8 passes through without dequantization
            with mock.patch.object(qcc, "FP8_DTYPES", frozenset()):
                plan = qcc.build_conversion_plan(str(src), st.st_size, data_start, tensors, meta, cq)
            # Unmutated self_check_output_header MUST catch leaked FP8
            with self.assertRaises(qcc.DataIntegrityError):
                qcc.write_converted_checkpoint(fh, st, plan, str(dst), device_arg="cpu")
            # And qf_file_hints MUST also catch leaked FP8 if self_check were bypassed
            with mock.patch.object(qcc, "self_check_output_header"):
                qcc.write_converted_checkpoint(fh, st, plan, str(dst), device_arg="cpu")
            with self.assertRaises(RuntimeError):
                qf_file_hints.verify_checkpoint_header_for_family(str(dst), "krea2")

    def test_mut_bypass_dup_key_and_header_guard(self) -> None:
        """T38 (Mutation M7): Bypassing _no_dup_hook MUST fail duplicate-key header security test."""
        p_dup = self.tmp / "dup_m7.safetensors"
        hb_dup = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        p_dup.write_bytes(struct.pack("<Q", len(hb_dup)) + hb_dup + b"\x00" * 4)
        # Unmutated: raises DataIntegrityError
        fh, st = qcc.open_regular_file_nonblock(str(p_dup))
        with fh:
            with self.assertRaises(qcc.DataIntegrityError):
                qcc.read_safetensors_header(fh, st.st_size, path=str(p_dup))
        # Mutated: _no_dup_hook replaced with dict -> fails to raise!
        with mock.patch.object(qcc, "_no_dup_hook", dict):
            fh2, st2 = qcc.open_regular_file_nonblock(str(p_dup))
            with fh2:
                with self.assertRaises(AssertionError):
                    with self.assertRaises(qcc.DataIntegrityError):
                        qcc.read_safetensors_header(fh2, st2.st_size, path=str(p_dup))

    def test_mut_allow_zero_weight_scale_output(self) -> None:
        """T55 (Mutation M8): Removing weight_scale > 0 clamp/guard MUST fail self_check & T52 positivity."""
        gen = torch.Generator().manual_seed(550)
        w = torch.randn((256, 512), generator=gen) * 0.1
        q, s = qcc.quantize_convrot256_chunk(w, device=torch.device("cpu"))
        q[0, :] = 0
        s[0, 0] = 0.0
        src = write_safetensors(self.tmp / "m8.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(q, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s, "F32"),
            "blocks.0.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        dst = self.tmp / "m8_out.safetensors"
        orig_norm = qcc.normalize_scale_tensor

        def leaky_norm(*args, **kwargs):
            kwargs["enforce_positive"] = False
            return orig_norm(*args, **kwargs)

        # 1. With normalize_scale_tensor leaking 0.0, self_check_output_header MUST reject (exit 4)
        with mock.patch.object(qcc, "normalize_scale_tensor", side_effect=leaky_norm):
            rc, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])
        self.assertEqual(rc, 4)
        self.assertFalse(dst.exists())

        # 2. If self_check were also bypassed, emitted scale has 0.0 so T52 positivity assertion MUST fail
        with mock.patch.object(qcc, "normalize_scale_tensor", side_effect=leaky_norm), \
                mock.patch.object(qcc, "self_check_output_header"):
            rc2, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])
        self.assertEqual(rc2, 0)
        _, _, raw = read_all_tensors(dst)
        s_out = qcc.bytes_to_tensor(raw["blocks.0.attn.wq.weight_scale"], "F32", (256, 1))
        with self.assertRaises(AssertionError):
            self.assertTrue((s_out > 0.0).all())

    def test_mut_allow_nonfloat_scale_dtype(self) -> None:
        """T63 (Mutation M9): Bypassing non-float scale dtype guard MUST fail --inspect & convert checks."""
        gen = torch.Generator().manual_seed(630)
        w = torch.randn((256, 512), generator=gen) * 0.1
        q, _s = qcc.quantize_convrot256_chunk(w, device=torch.device("cpu"))
        src = write_safetensors(self.tmp / "m9.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(q, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(torch.ones((256, 1), dtype=torch.int32), "I32"),
            "blocks.0.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16"),
        })
        dst = self.tmp / "m9_out.safetensors"

        # Unmutated: --inspect fails closed with rc=4
        self.assertEqual(run_cli(["--in", str(src), "--inspect"])[0], 4)

        # Mutate planning guard: --inspect test MUST turn red (no longer returns 4)
        with mock.patch.object(qcc, "_validate_scale_dtype", lambda *a, **kw: None):
            rc_insp, _, _ = run_cli(["--in", str(src), "--inspect"])
            with self.assertRaises(AssertionError):
                self.assertEqual(rc_insp, 4)
            # Defense-in-depth in _prepare_scale_f32 STILL rejects conversion with rc=4!
            rc_conv, _, _ = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu"])
            self.assertEqual(rc_conv, 4)
            self.assertFalse(dst.exists())


# ---------------------------------------------------------------------------
# T56 - T62: Code CR Round 1 Full Coverage & Hardening Tests
# ---------------------------------------------------------------------------

class TestCRCoverage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_cr1_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_nonweight_fp8_all_suffixes_global_blocksize_and_rejections(self) -> None:
        """T56: Non-.weight FP8 all 8 scale suffixes, global weight_block_size 2D, bad shape & non-float scale rc=4."""
        gen = torch.Generator().manual_seed(560)
        base_krea = make_krea2_dense_tensors(seed=56)

        # 1. All 8 companion scale suffixes numerically dequantized & zero companion scale leaked
        tensors = dict(base_krea)
        expected_vals: dict[str, torch.Tensor] = {}
        for idx, sfx in enumerate(qcc.NONWEIGHT_SCALE_SUFFIXES):
            buf_name = f"blocks.0.extra_buf_{idx}"
            buf_f32 = torch.randn((32,), generator=gen, dtype=torch.float32) * 0.25
            s_val = torch.tensor(0.05 + 0.01 * idx, dtype=torch.float32).reshape(())
            q_fp8 = (buf_f32 / s_val).to(torch.float8_e4m3fn)
            tensors[buf_name] = pack_tensor(q_fp8, "F8_E4M3")
            tensors[buf_name + sfx] = pack_tensor(s_val, "F32")
            expected_vals[buf_name] = q_fp8.float() * s_val

        # Also test .scale_inv median > 10 warning under auto AND exact reciprocal under --scale-semantics inv
        inv_buf = "blocks.0.extra_inv_buf"
        inv_f32 = torch.randn((32,), generator=gen, dtype=torch.float32) * 0.2
        inv_s_mul = (inv_f32.abs().max() / 448.0).clamp(min=1e-12).reshape(())
        inv_q = (inv_f32 / inv_s_mul).to(torch.float8_e4m3fn)
        inv_s_recip = 1.0 / inv_s_mul  # >> 10.0
        tensors[inv_buf] = pack_tensor(inv_q, "F8_E4M3")
        tensors[inv_buf + ".scale_inv"] = pack_tensor(inv_s_recip, "F32")

        # Also test non-2D elementwise same-shape FP8 buffer scale
        elem_buf = "blocks.0.extra_elem_buf"
        elem_f32 = torch.randn((2, 16), generator=gen, dtype=torch.float32) * 0.2
        elem_3d = elem_f32.reshape(2, 4, 4)
        elem_s = torch.full((2, 4, 4), 0.05, dtype=torch.float32)
        elem_q = (elem_3d / elem_s).to(torch.float8_e4m3fn)
        tensors[elem_buf] = pack_tensor(elem_q, "F8_E4M3")
        tensors[elem_buf + "_scale"] = pack_tensor(elem_s, "F32")

        src = write_safetensors(self.tmp / "nw_all_sfx.safetensors", tensors)
        dst = self.tmp / "nw_all_sfx_out.safetensors"
        rc, out, err = run_cli([
            "--in", str(src), "--out", str(dst), "--device", "cpu", "--dense-dtype", "fp32", "--json"
        ])
        self.assertEqual(rc, 0, err)
        rep = json.loads(out)
        self.assertTrue(any(".scale_inv" in w and "median >" in w for w in rep["warnings"]))
        out_t, _, out_raw = read_all_tensors(dst)
        self.assertEqual([k for k, v in out_t.items() if v.dtype in qcc.FP8_DTYPES], [])
        for idx, sfx in enumerate(qcc.NONWEIGHT_SCALE_SUFFIXES):
            buf_name = f"blocks.0.extra_buf_{idx}"
            self.assertNotIn(buf_name + sfx, out_t)
            self.assertEqual(out_t[buf_name].dtype, "F32")
            got = qcc.bytes_to_tensor(out_raw[buf_name], "F32", (32,))
            self.assertLess(float((got - expected_vals[buf_name]).abs().max().item()), 1e-6)
        self.assertNotIn(inv_buf + ".scale_inv", out_t)
        self.assertNotIn(elem_buf + "_scale", out_t)
        got_elem = qcc.bytes_to_tensor(out_raw[elem_buf], "F32", (2, 4, 4))
        self.assertLess(float((got_elem - elem_q.float() * elem_s).abs().max().item()), 1e-6)

        # Verify --scale-semantics inv on .scale_inv
        dst_inv = self.tmp / "nw_inv_out.safetensors"
        rc_inv, _, err_inv = run_cli([
            "--in", str(src), "--out", str(dst_inv), "--device", "cpu",
            "--dense-dtype", "fp32", "--scale-semantics", "inv"
        ])
        self.assertEqual(rc_inv, 0, err_inv)
        _, _, raw_inv = read_all_tensors(dst_inv)
        got_inv = qcc.bytes_to_tensor(raw_inv[inv_buf], "F32", (32,))
        self.assertLess(float((got_inv - inv_q.float() * inv_s_mul).abs().max().item()), 1e-5)

        # 2. 2D non-.weight FP8 buffer hitting global quantization_config.weight_block_size=[128,128] on N=300, N_b=3
        w2 = torch.randn((300, 512), generator=gen) * 0.1
        w2[0:128] *= 0.1
        w2[128:256] *= 10.0
        w2[256:300] *= 0.5
        q2, s2 = quantize_fp8_tensor(w2, "F8_E4M3", "blockwise", (128, 128))
        true_deq = qcc.dequantize_fp8_chunk(
            q2, s2, w_full_shape=(300, 512), r0=0, r1=300,
            layout="blockwise_2d", block_hw=(128, 128), device=torch.device("cpu"), layer_name="nw2d"
        )
        t_2d = dict(base_krea)
        t_2d["blocks.0.scale_shift_table"] = pack_tensor(q2, "F8_E4M3")
        t_2d["blocks.0.scale_shift_table_scale"] = pack_tensor(s2, "F32")
        src_2d = write_safetensors(
            self.tmp / "nw_2d_blk.safetensors",
            t_2d,
            metadata={"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [128, 128]})},
        )
        dst_2d = self.tmp / "nw_2d_blk_out.safetensors"
        rc2, _, e2 = run_cli([
            "--in", str(src_2d), "--out", str(dst_2d), "--device", "cpu",
            "--dense-dtype", "fp32", "--chunk-rows", "64"
        ])
        self.assertEqual(rc2, 0, e2)
        out_t2, _, raw2 = read_all_tensors(dst_2d)
        self.assertNotIn("blocks.0.scale_shift_table_scale", out_t2)
        got2 = qcc.bytes_to_tensor(raw2["blocks.0.scale_shift_table"], "F32", (300, 512))
        self.assertLess(float((got2 - true_deq).abs().max().item()), 1e-6)

        # 3. Invalid 2D scale shape on non-.weight FP8 -> rc=4 in BOTH --inspect and convert
        t_bad_2d = dict(base_krea)
        w3 = torch.randn((260, 512), generator=gen) * 0.1
        q3, s3 = quantize_fp8_tensor(w3, "F8_E4M3", "blockwise", (128, 128))
        t_bad_2d["blocks.0.scale_shift_table"] = pack_tensor(q3, "F8_E4M3")
        t_bad_2d["blocks.0.scale_shift_table_scale"] = pack_tensor(s3, "F32")
        src_bad2d = write_safetensors(self.tmp / "nw_bad2d.safetensors", t_bad_2d)
        self.assertEqual(run_cli(["--in", str(src_bad2d), "--inspect"])[0], 4)
        self.assertEqual(run_cli(["--in", str(src_bad2d), "--out", str(self.tmp / "no.safetensors"), "--device", "cpu"])[0], 4)

        # Invalid non-2D scale shape on 1D non-.weight FP8 -> rc=4 in --inspect
        t_bad_1d = dict(base_krea)
        t_bad_1d["blocks.0.buf1d"] = pack_tensor(torch.zeros((32,), dtype=torch.float8_e4m3fn), "F8_E4M3")
        t_bad_1d["blocks.0.buf1d_scale"] = pack_tensor(torch.ones((7,), dtype=torch.float32), "F32")
        src_bad1d = write_safetensors(self.tmp / "nw_bad1d.safetensors", t_bad_1d)
        self.assertEqual(run_cli(["--in", str(src_bad1d), "--inspect"])[0], 4)

        # 4. Non-float companion scale on non-.weight FP8 -> rc=4 in BOTH --inspect and convert
        for bad_dt, t_val in (("I32", torch.ones((1,), dtype=torch.int32)), ("BOOL", torch.ones((1,), dtype=torch.bool))):
            t_nf = dict(base_krea)
            t_nf["blocks.0.buf_nf"] = pack_tensor(torch.zeros((32,), dtype=torch.float8_e4m3fn), "F8_E4M3")
            t_nf["blocks.0.buf_nf_scale"] = pack_tensor(t_val, bad_dt)
            src_nf = write_safetensors(self.tmp / f"nw_nf_{bad_dt}.safetensors", t_nf)
            self.assertEqual(run_cli(["--in", str(src_nf), "--inspect"])[0], 4)
            self.assertEqual(run_cli(["--in", str(src_nf), "--out", str(self.tmp / f"no_{bad_dt}.safetensors"), "--device", "cpu"])[0], 4)

        # 5. Ambiguous multiple scale suffixes on non-.weight FP8 -> rc=4
        t_amb = dict(base_krea)
        t_amb["blocks.0.buf_amb"] = pack_tensor(torch.zeros((32,), dtype=torch.float8_e4m3fn), "F8_E4M3")
        t_amb["blocks.0.buf_amb_scale"] = pack_tensor(torch.ones(()), "F32")
        t_amb["blocks.0.buf_amb.scale"] = pack_tensor(torch.ones(()), "F32")
        src_amb = write_safetensors(self.tmp / "nw_amb.safetensors", t_amb)
        self.assertEqual(run_cli(["--in", str(src_amb), "--inspect"])[0], 4)

    def test_nonfloat_weight_scale_dtype_rejected_and_prepare_defense(self) -> None:
        """T57: BOOL/I8/I32/U32 .weight_scale rejected (rc=4) on I8 & FP8 slots in --inspect/convert + _prepare_scale_f32 guard."""
        gen = torch.Generator().manual_seed(570)
        w = torch.randn((256, 512), generator=gen) * 0.1
        q_i8, _ = qcc.quantize_convrot256_chunk(w, device=torch.device("cpu"))
        q_fp8, _ = quantize_fp8_tensor(w, "F8_E4M3", "per_row_2d")
        txt = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")

        bad_scales = [
            ("BOOL", (256, 1), b"\x01" * 256),
            ("I8", (256, 1), b"\x01" * 256),
            ("I32", (256, 1), struct.pack("<256i", *([1] * 256))),
            ("U32", (256, 1), struct.pack("<256I", *([1] * 256))),
        ]
        for dt, shp, raw in bad_scales:
            with self.subTest(weight="I8", scale_dtype=dt):
                p = write_safetensors(self.tmp / f"i8_bad_{dt}.safetensors", {
                    "blocks.0.attn.wq.weight": pack_tensor(q_i8, "I8"),
                    "blocks.0.attn.wq.weight_scale": (dt, shp, raw),
                    "blocks.0.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
                    "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
                    "txtfusion.projector.weight": txt,
                })
                self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 4)
                self.assertEqual(run_cli(["--in", str(p), "--out", str(self.tmp / f"o1_{dt}.safetensors"), "--device", "cpu"])[0], 4)

            with self.subTest(weight="F8_E4M3", scale_dtype=dt):
                p = write_safetensors(self.tmp / f"fp8_bad_{dt}.safetensors", {
                    "blocks.0.attn.wq.weight": pack_tensor(q_fp8, "F8_E4M3"),
                    "blocks.0.attn.wq.weight_scale": (dt, shp, raw),
                    "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
                    "txtfusion.projector.weight": txt,
                })
                self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 4)
                self.assertEqual(run_cli(["--in", str(p), "--out", str(self.tmp / f"o2_{dt}.safetensors"), "--device", "cpu"])[0], 4)

        # Direct defense-in-depth test on _prepare_scale_f32
        for bad_t in (torch.ones((4,), dtype=torch.int32), torch.ones((4,), dtype=torch.bool)):
            with self.assertRaises(qcc.DataIntegrityError):
                qcc._prepare_scale_f32(bad_t, scale_suffix=".weight_scale", scale_semantics="auto", layer_name="x")

    def test_global_quantization_config_priority1_and_bad_methods(self) -> None:
        """T58: Global __metadata__.quantization_config Priority 1 blockwise FP8 + unsupported quant_method rejections."""
        gen = torch.Generator().manual_seed(580)
        w = torch.randn((300, 512), generator=gen) * 0.1
        w[0:128] *= 0.1
        w[128:256] *= 10.0
        w[256:300] *= 0.5
        q, s = quantize_fp8_tensor(w, "F8_E4M3", "blockwise", (128, 128))
        w_ok = torch.randn((256, 512), generator=gen) * 0.1
        txt = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")

        # Valid global weight_block_size=[128,128] on N=300, N_b=3 -> Priority 1 wins over 300//3=100!
        src = write_safetensors(
            self.tmp / "gqcfg_ok.safetensors",
            {
                "blocks.0.attn.wq.weight": pack_tensor(q, "F8_E4M3"),
                "blocks.0.attn.wq.weight_scale": pack_tensor(s, "F32"),
                "blocks.0.mlp.gate.weight": pack_tensor(w_ok, "BF16"),
                "txtfusion.projector.weight": txt,
            },
            metadata={"quantization_config": json.dumps({"quant_method": "fp8", "weight_block_size": [128, 128]})},
        )
        dst = self.tmp / "gqcfg_ok_out.safetensors"
        rc, _, err = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
        self.assertEqual(rc, 0, err)
        _, _, raw = read_all_tensors(dst)
        q_o = qcc.bytes_to_tensor(raw["blocks.0.attn.wq.weight"], "I8", (300, 512)).float()
        s_o = qcc.bytes_to_tensor(raw["blocks.0.attn.wq.weight_scale"], "F32", (300, 1))
        w_rec = qcc.unrotate_chunk(q_o * s_o, 256, torch.device("cpu"))
        self.assertLess(float(w_rec[100:128].abs().max().item()), 0.15)

        # Global block_size mismatch -> rc=4
        src_mis = write_safetensors(
            self.tmp / "gqcfg_mis.safetensors",
            {
                "blocks.0.attn.wq.weight": pack_tensor(q, "F8_E4M3"),
                "blocks.0.attn.wq.weight_scale": pack_tensor(s, "F32"),
                "blocks.0.mlp.gate.weight": pack_tensor(w_ok, "BF16"),
                "txtfusion.projector.weight": txt,
            },
            metadata={"quantization_config": json.dumps({"quant_method": "fp8", "block_size": [64, 128]})},
        )
        self.assertEqual(run_cli(["--in", str(src_mis), "--inspect"])[0], 4)

        # Unsupported quant_method -> rc=3
        krea = make_krea2_dense_tensors(seed=58)
        for bad_m in ("gptq", "awq", "bitsandbytes", "nvfp4"):
            with self.subTest(quant_method=bad_m):
                p = write_safetensors(
                    self.tmp / f"qcfg_{bad_m}.safetensors",
                    krea,
                    metadata={"quantization_config": json.dumps({"quant_method": bad_m})},
                )
                self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 3)

        # Malformed quantization_config & block_size -> rc=4
        for idx, bad_meta in enumerate((
            "[]",
            json.dumps({"weight_block_size": [True, 128]}),
            json.dumps({"weight_block_size": [0, 128]}),
            json.dumps({"weight_block_size": [128]}),
        )):
            p = write_safetensors(self.tmp / f"qcfg_bad_{idx}.safetensors", krea, metadata={"quantization_config": bad_meta})
            self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 4)

    def test_comfy_quant_and_qmeta_all_rejected_formats(self) -> None:
        """T59: .comfy_quant & _quantization_metadata reject nvfp4, A8W4, pure convrot mixed int4, mixed hash, unknown format."""
        krea = make_krea2_dense_tensors(seed=59)

        rejected_rc3 = [
            ("nvfp4", {"format": "nvfp4"}),
            ("asym_w4a8", {"format": "asym_w4a8"}),
            ("asym_w4a8_int8", {"format": "asym_w4a8_int8"}),
            ("pure_convrot_mixed_int4", {"format": _CONVROT_MIXED_FMT}),
            ("unknown_fmt", {"format": "foo_bar"}),
        ]
        for name, cfg in rejected_rc3:
            with self.subTest(via="comfy_quant", fmt=name):
                p = write_safetensors(
                    self.tmp / f"cq_{name}.safetensors",
                    {**krea, "blocks.0.attn.wq.comfy_quant": pack_comfy_quant(cfg)},
                )
                self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 3)
            with self.subTest(via="qmeta", fmt=name):
                p = write_safetensors(
                    self.tmp / f"qm_{name}.safetensors",
                    krea,
                    metadata={"_quantization_metadata": json.dumps({"layers": {"blocks.0.attn.wq": cfg}})},
                )
                self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 3)

        # _CONVROT_MIXED_FMT_HASH branch
        fake_fmt = "convrot_mixed_secret_fmt"
        fake_hash = hashlib.sha256(fake_fmt.encode("utf-8")).hexdigest()
        p_hash = write_safetensors(
            self.tmp / "cq_hash.safetensors",
            {**krea, "blocks.0.attn.wq.comfy_quant": pack_comfy_quant({"format": fake_fmt})},
        )
        with mock.patch.object(qcc, "_CONVROT_MIXED_FMT_HASH", fake_hash):
            self.assertEqual(run_cli(["--in", str(p_hash), "--inspect"])[0], 3)

        # Malformed descriptors -> rc=4
        for idx, bad_cfg in enumerate((
            {},
            {"format": "int8_tensorwise", "convrot": "yes"},
            {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 0},
        )):
            p_b = write_safetensors(
                self.tmp / f"cq_mal_{idx}.safetensors",
                {**krea, "blocks.0.attn.wq.comfy_quant": pack_comfy_quant(bad_cfg)},
            )
            self.assertEqual(run_cli(["--in", str(p_b), "--inspect"])[0], 4)

    def test_wrapper_matrix_self_check_h3vae_and_family_override_negatives(self) -> None:
        """T60: Full wrapper matrix, direct self_check_output_header h3-vae/connectors checks, --family negatives."""
        gen = torch.Generator().manual_seed(600)

        def w(r: int = 256, c: int = 512) -> tuple[str, tuple[int, ...], bytes]:
            return pack_tensor(torch.randn((r, c), generator=gen) * 0.1, "BF16")

        # 1. h3-video-vae refiner-prefixed wrapper matrix (auto/strip/keep/explicit)
        for bad_pfx in ("transformer.", "model."):
            p_dwd = write_safetensors(self.tmp / f"dwd_{bad_pfx}st", {
                f"{bad_pfx}dwd_pixel_refiner.feature_expand.weight": w(),
                f"{bad_pfx}dwd_pixel_refiner.blocks.0.attn.to_qkv.weight": w(),
            })
            rc_a, out_a, _ = run_cli(["--in", str(p_dwd), "--inspect", "--wrapper", "auto", "--json"])
            self.assertEqual(rc_a, 0)
            self.assertEqual(json.loads(out_a)["output_wrapper"], "")
            self.assertEqual(run_cli(["--in", str(p_dwd), "--inspect", "--wrapper", "strip"])[0], 0)
            self.assertEqual(run_cli(["--in", str(p_dwd), "--inspect", "--wrapper", "keep"])[0], 2)
            self.assertEqual(run_cli(["--in", str(p_dwd), "--inspect", "--wrapper", "model.diffusion_model."])[0], 0)
            self.assertEqual(run_cli(["--in", str(p_dwd), "--inspect", "--wrapper", "transformer."])[0], 2)

        # 2. h3-video-vae standard wrapper matrix
        p_sol_bad = write_safetensors(self.tmp / "sol_mdm.safetensors", {
            "model.diffusion_model.decoder.x_embedder.weight": w(),
            "model.diffusion_model.decoder.blocks.0.attn.to_qkv.weight": w(),
        })
        rc_sa, out_sa, _ = run_cli(["--in", str(p_sol_bad), "--inspect", "--wrapper", "auto", "--json"])
        self.assertEqual(rc_sa, 0)
        self.assertEqual(json.loads(out_sa)["output_wrapper"], "")
        self.assertEqual(run_cli(["--in", str(p_sol_bad), "--inspect", "--wrapper", "strip"])[0], 0)
        self.assertEqual(run_cli(["--in", str(p_sol_bad), "--inspect", "--wrapper", "keep"])[0], 2)
        self.assertEqual(run_cli(["--in", str(p_sol_bad), "--inspect", "--wrapper", "model.diffusion_model."])[0], 2)
        self.assertEqual(run_cli(["--in", str(p_sol_bad), "--inspect", "--wrapper", "transformer."])[0], 2)

        p_sol_ok = write_safetensors(self.tmp / "sol_ok.safetensors", {
            "decoder.x_embedder.weight": w(),
            "decoder.blocks.0.attn.to_qkv.weight": w(),
        })
        self.assertEqual(run_cli(["--in", str(p_sol_ok), "--inspect", "--wrapper", "keep"])[0], 0)

        # 3. ltx2-connectors short-alias & canonical wrapper matrix
        p_cshort_wrap = write_safetensors(self.tmp / "cshort_w.safetensors", {
            "model.diffusion_model.video_connector.transformer_blocks.0.attn1.to_q.weight": w(),
        })
        self.assertEqual(run_cli(["--in", str(p_cshort_wrap), "--inspect", "--wrapper", "keep"])[0], 2)
        self.assertEqual(run_cli(["--in", str(p_cshort_wrap), "--inspect", "--wrapper", "strip"])[0], 0)
        p_cshort_clean = write_safetensors(self.tmp / "cshort_c.safetensors", {
            "video_connector.transformer_blocks.0.attn1.to_q.weight": w(),
        })
        self.assertEqual(run_cli(["--in", str(p_cshort_clean), "--inspect", "--wrapper", "keep"])[0], 0)

        p_ccan = write_safetensors(self.tmp / "ccan.safetensors", {
            "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight": w(),
        })
        for wmode in ("auto", "strip", "keep", "model.diffusion_model.", "transformer."):
            self.assertEqual(run_cli(["--in", str(p_ccan), "--inspect", "--wrapper", wmode])[0], 0)

        # 4. Direct self_check_output_header tests for h3-video-vae & ltx2-connectors
        w_f = torch.randn((256, 512), generator=gen) * 0.1
        for bad_slot in (
            "diffusion_model.decoder.blocks.0.attn.to_qkv",
            "model.decoder.blocks.0.attn.to_qkv",
            "model.dwd_pixel_refiner.blocks.0.attn.to_qkv",
            "transformer.dwd_pixel_refiner.blocks.0.attn.to_qkv",
            "model.diffusion_model.decoder.blocks.0.attn.to_qkv",
        ):
            p_sc = write_safetensors(
                self.tmp / f"sc_vae_{abs(hash(bad_slot))}.safetensors",
                make_canonical_int8_slot(w_f, bad_slot),
            )
            with self.assertRaises(qcc.DataIntegrityError, msg=bad_slot):
                qcc.self_check_output_header(str(p_sc), "h3-video-vae")

        # Valid refiner-prefixed with diffusion_model.dwd_pixel_refiner. passes self_check
        p_sc_ok = write_safetensors(
            self.tmp / "sc_vae_dwd_ok.safetensors",
            make_canonical_int8_slot(w_f, "diffusion_model.dwd_pixel_refiner.blocks.0.attn.to_qkv"),
        )
        qcc.self_check_output_header(str(p_sc_ok), "h3-video-vae")

        # self_check rejects wrapped short-alias connector and non-native quantized connector
        for bad_conn_slot in (
            "model.diffusion_model.video_connector.transformer_1d_blocks.0.attn1.to_q",
            "video_embeddings_connector.transformer_blocks.0.attn1.to_q",
        ):
            p_scc = write_safetensors(
                self.tmp / f"sc_conn_{abs(hash(bad_conn_slot))}.safetensors",
                make_canonical_int8_slot(w_f, bad_conn_slot),
            )
            with self.assertRaises(qcc.DataIntegrityError, msg=bad_conn_slot):
                qcc.self_check_output_header(str(p_scc), "ltx2-connectors")

        # 5. --family override negative paths (rc=3)
        p_unk = write_safetensors(self.tmp / "unk_ov.safetensors", {"mystery.fc.weight": w()})
        self.assertEqual(run_cli(["--in", str(p_unk), "--inspect", "--family", "krea2"])[0], 3)
        self.assertEqual(run_cli(["--in", str(p_unk), "--inspect", "--family", "h3-video-vae"])[0], 3)
        self.assertEqual(run_cli(["--in", str(p_unk), "--inspect", "--family", "ltx2-connectors"])[0], 3)
        p_dit = write_safetensors(self.tmp / "dit_ov.safetensors", {
            "transformer_blocks.0.attn1.to_q.weight": w(),
            "video_embeddings_connector.transformer_1d_blocks.1.attn1.to_k.weight": w(),
        })
        self.assertEqual(run_cli(["--in", str(p_dit), "--inspect", "--family", "ltx2-connectors"])[0], 3)

    def test_json_unicode_nul_injection_leading_cq_nul_and_hdr_len_379(self) -> None:
        """T61: JSON \\u0000 NUL rejection in header/.comfy_quant, leading/embedded raw NUL, and hdr_len=379 ('{')."""
        def write_raw(name: str, hdr_raw: bytes, payload: bytes) -> Path:
            p = self.tmp / name
            p.write_bytes(struct.pack("<Q", len(hdr_raw)) + hdr_raw + payload)
            return p

        # 1. JSON \u0000 in metadata key, metadata value, and tensor name -> rc=4
        for name, hdr_bytes in (
            ("u0_mkey.safetensors", b'{"__metadata__":{"a\\u0000b":"v"},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'),
            ("u0_mval.safetensors", b'{"__metadata__":{"a":"x\\u0000y"},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'),
            ("u0_tkey.safetensors", b'{"blocks.0\\u0000.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'),
        ):
            p = write_raw(name, hdr_bytes, b"\x00" * 4)
            self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 4, name)

        # 2. .comfy_quant JSON \u0000 in value & nested list, plus leading/embedded raw \x00 -> rc=4; trailing \x00 -> rc=0
        gen = torch.Generator().manual_seed(610)
        w = torch.randn((256, 512), generator=gen) * 0.1
        base = make_canonical_int8_slot(w, "blocks.0.attn.wq")
        base["blocks.0.mlp.gate.weight"] = pack_tensor(w, "BF16")
        base["txtfusion.projector.weight"] = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")

        bad_cq_payloads = [
            ("u0_val", b'{"format":"int8_tensorwise\\u0000","convrot":true,"convrot_groupsize":256}'),
            ("u0_key", b'{"format":"int8_tensorwise","convrot":true,"bad\\u0000k":1}'),
            ("u0_nested", b'{"format":"int8_tensorwise","convrot":true,"params":{"tags":["ok","bad\\u0000"]}}'),
            ("lead_nul", b"\x00" + qcc.CANONICAL_COMFY_QUANT_BYTES),
            ("embed_nul", qcc.CANONICAL_COMFY_QUANT_BYTES[:10] + b"\x00" + qcc.CANONICAL_COMFY_QUANT_BYTES[10:]),
        ]
        for label, payload in bad_cq_payloads:
            t = dict(base)
            t["blocks.0.attn.wq.comfy_quant"] = ("U8", (len(payload),), payload)
            p = write_safetensors(self.tmp / f"cq_{label}.safetensors", t)
            self.assertEqual(run_cli(["--in", str(p), "--inspect"])[0], 4, label)

        # Trailing NUL remains valid
        t_trail = dict(base)
        trail_b = qcc.CANONICAL_COMFY_QUANT_BYTES + b"\x00\x00\x00"
        t_trail["blocks.0.attn.wq.comfy_quant"] = ("U8", (len(trail_b),), trail_b)
        p_trail = write_safetensors(self.tmp / "cq_trail.safetensors", t_trail)
        self.assertEqual(run_cli(["--in", str(p_trail), "--inspect"])[0], 0)

        # 3. Valid safetensors with hdr_len == 379 (0x017b, first byte 0x7b == '{') does NOT read body in --inspect!
        t_379 = make_krea2_dense_tensors(seed=61, n_out=256, k_in=512)
        hdr_dict: dict[str, object] = {}
        cursor = 0
        payload_chunks: list[bytes] = []
        for k, (dt, shp, raw) in t_379.items():
            hdr_dict[k] = {"dtype": dt, "shape": list(shp), "data_offsets": [cursor, cursor + len(raw)]}
            payload_chunks.append(raw)
            cursor += len(raw)
        hdr_bytes = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(hdr_bytes), 379)
        hdr_379 = hdr_bytes + b" " * (379 - len(hdr_bytes))
        self.assertEqual(len(hdr_379), 379)
        self.assertEqual(struct.pack("<Q", 379)[0], ord("{"))
        p_379 = self.tmp / "hdr379.safetensors"
        with open(p_379, "wb") as fh:
            fh.write(struct.pack("<Q", 379))
            fh.write(hdr_379)
            for ch in payload_chunks:
                fh.write(ch)

        # Spy on file reads to prove body (file_size) is never read during --inspect
        read_sizes: list[int] = []
        fh_real, st_real = qcc.open_regular_file_nonblock(str(p_379))

        class _ReadSpy:
            def __init__(self, inner):
                self._inner = inner

            def read(self, n: int = -1):
                read_sizes.append(n)
                return self._inner.read(n)

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        spy = _ReadSpy(fh_real)
        with spy:
            tensors_out, _, _ = qcc.read_safetensors_header(spy, st_real.st_size, path=str(p_379))
        self.assertNotIn(st_real.st_size, read_sizes)
        self.assertEqual(len(tensors_out), len(t_379))
        rc_379, out_379, err_379 = run_cli(["--in", str(p_379), "--inspect", "--json"])
        self.assertEqual(rc_379, 0, err_379)
        self.assertEqual(json.loads(out_379)["family"], "krea2")

    def test_remaining_edge_branches_and_full_cuda_verify(self) -> None:
        """T62: Remaining branches: orphan cq, I8+FP8 desc, non-2D slot, bad dense I8, stale cq, dense collision, 2D blk dense, non-2D I8, sub-sampling, --device auto & full CUDA convert+verify."""
        gen = torch.Generator().manual_seed(620)
        w = torch.randn((256, 512), generator=gen) * 0.1
        txt = pack_tensor(torch.randn((64, 128), generator=gen) * 0.1, "BF16")

        # 1. Orphaned .comfy_quant (no sibling .weight) -> rc=4
        p_orph = write_safetensors(self.tmp / "orphan.safetensors", {
            **make_krea2_dense_tensors(seed=62),
            "blocks.99.attn.wq.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
        })
        self.assertEqual(run_cli(["--in", str(p_orph), "--inspect"])[0], 4)

        # 2. I8 weight paired with FP8 descriptor -> rc=4
        q_i8, s_i8 = qcc.quantize_convrot256_chunk(w, device=torch.device("cpu"))
        p_mis = write_safetensors(self.tmp / "i8_fp8desc.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(q_i8, "I8"),
            "blocks.0.attn.wq.weight_scale": pack_tensor(s_i8, "F32"),
            "blocks.0.attn.wq.comfy_quant": pack_comfy_quant({"format": "float8_e4m3fn"}),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p_mis), "--inspect"])[0], 4)

        # 3. Non-2D quantizable slot -> rc=4
        p_1d_slot = write_safetensors(self.tmp / "slot_1d.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(torch.randn((512,), generator=gen), "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
        })
        self.assertEqual(run_cli(["--in", str(p_1d_slot), "--inspect"])[0], 4)

        # 4. Must-stay-dense convrot I8 with bad geometry (K=100, gs=256) & non-2D -> rc=4
        p_di8_badk = write_safetensors(self.tmp / "di8_badk.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(w, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.zeros((64, 100), dtype=torch.int8), "I8"),
            "txtfusion.projector.weight_scale": pack_tensor(torch.ones((64, 1)), "F32"),
            "txtfusion.projector.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
        })
        self.assertEqual(run_cli(["--in", str(p_di8_badk), "--inspect"])[0], 4)

        p_di8_1d_cr = write_safetensors(self.tmp / "di8_1d_cr.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(w, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(torch.zeros((256,), dtype=torch.int8), "I8"),
            "txtfusion.projector.weight_scale": pack_tensor(torch.ones(()), "F32"),
            "txtfusion.projector.comfy_quant": ("U8", (72,), qcc.CANONICAL_COMFY_QUANT_BYTES),
        })
        self.assertEqual(run_cli(["--in", str(p_di8_1d_cr), "--inspect"])[0], 4)

        # 5. Dense float .weight with stale .comfy_quant -> dropped with warning, passes qf_file_hints
        p_stale = write_safetensors(self.tmp / "stale_cq.safetensors", {
            **make_krea2_dense_tensors(seed=62),
            "txtfusion.projector.comfy_quant": pack_comfy_quant({"format": "float8_e4m3fn"}),
        })
        dst_stale = self.tmp / "stale_cq_out.safetensors"
        rc_st, out_st, err_st = run_cli(["--in", str(p_stale), "--out", str(dst_stale), "--device", "cpu", "--json"])
        self.assertEqual(rc_st, 0, err_st)
        self.assertTrue(any("stale .comfy_quant" in wm for wm in json.loads(out_st)["warnings"]))
        qf_file_hints.verify_checkpoint_header_for_family(str(dst_stale), "krea2")

        # 6. Dense output key collision in _finalize_output_header_plan -> raises DataIntegrityError
        dummy_ti = qcc.TensorInfo("a", "BF16", (256, 512), 0, 256 * 512 * 2)
        with self.assertRaises(qcc.DataIntegrityError):
            qcc._finalize_output_header_plan(
                "x", 100, 8, family="krea2", key_style="bfl_comfy", input_wrappers=[""], out_wrapper="",
                metadata={},
                slots=[qcc.SlotPlan("mode_a_float", "blocks.0.attn.wq", "blocks.0.attn.wq", dummy_ti)],
                denses=[qcc.DensePlan("passthrough", dummy_ti, "blocks.0.attn.wq.weight", "BF16")],
                detected_formats={"dense_bf16"}, counts=qcc._empty_counts(2), dropped_aux_count=0,
                any_key_renamed=False, warnings=[], re_quantized_layers=[],
            )

        # 7. 2D blockwise dense FP8 with chunk_rows=64 < bh=128 + non-2D dequant_int8 (1D scalar + 3D elemwise)
        w_blk_d = torch.randn((256, 256), generator=gen) * 0.1
        q_blk_d, s_blk_d = quantize_fp8_tensor(w_blk_d, "F8_E4M3", "blockwise", (128, 128))
        n1_i8 = torch.randint(-50, 50, (64,), generator=gen, dtype=torch.int8)
        n1_s = torch.tensor(0.02, dtype=torch.float32)
        n3_i8 = torch.randint(-50, 50, (2, 4, 8), generator=gen, dtype=torch.int8)
        n3_s = torch.full((2, 4, 8), 0.03, dtype=torch.float32)
        p_combo = write_safetensors(self.tmp / "combo_dense.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(w, "BF16"),
            "blocks.0.attn.wk.weight": pack_tensor(w, "BF16"),
            "blocks.0.attn.wv.weight": pack_tensor(w, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": pack_tensor(q_blk_d, "F8_E4M3"),
            "txtfusion.projector.weight_scale": pack_tensor(s_blk_d, "F32"),
            "blocks.0.norm1d.weight": pack_tensor(n1_i8, "I8"),
            "blocks.0.norm1d.weight_scale": pack_tensor(n1_s, "F32"),
            "blocks.0.norm1d.comfy_quant": pack_comfy_quant({"format": "int8_tensorwise", "convrot": False}),
            "blocks.0.conv3d.weight": pack_tensor(n3_i8, "I8"),
            "blocks.0.conv3d.weight_scale": pack_tensor(n3_s, "F32"),
            "blocks.0.conv3d.comfy_quant": pack_comfy_quant({"format": "int8_tensorwise", "convrot": False}),
        })
        dst_combo = self.tmp / "combo_dense_out.safetensors"
        # Exercises chunk_rows=64 < bh=128 AND --verify-samples 2 (< 4 slots sub-sampling)
        rc_c, out_c, err_c = run_cli([
            "--in", str(p_combo), "--out", str(dst_combo), "--device", "cpu",
            "--dense-dtype", "fp32", "--chunk-rows", "64", "--verify", "--verify-samples", "2", "--json"
        ])
        self.assertEqual(rc_c, 0, err_c)
        rep_c = json.loads(out_c)
        self.assertEqual(rep_c["verify"]["samples"], 2)
        _, _, raw_c = read_all_tensors(dst_combo)
        self.assertLess(
            float((qcc.bytes_to_tensor(raw_c["blocks.0.norm1d.weight"], "F32", (64,)) - n1_i8.float() * n1_s).abs().max().item()),
            1e-6,
        )
        self.assertLess(
            float((qcc.bytes_to_tensor(raw_c["blocks.0.conv3d.weight"], "F32", (2, 4, 8)) - n3_i8.float() * n3_s).abs().max().item()),
            1e-6,
        )

        # Also test --verify-samples 1 sub-sampling branch
        dst_s1 = self.tmp / "combo_s1.safetensors"
        rc_s1, out_s1, err_s1 = run_cli([
            "--in", str(p_combo), "--out", str(dst_s1), "--device", "cpu",
            "--verify", "--verify-samples", "1", "--json"
        ])
        self.assertEqual(rc_s1, 0, err_s1)
        self.assertEqual(json.loads(out_s1)["verify"]["samples"], 1)

        # Incompatible non-2D INT8 scale shape -> rc=4
        p_bad_n2i8 = write_safetensors(self.tmp / "bad_n2i8.safetensors", {
            "blocks.0.attn.wq.weight": pack_tensor(w, "BF16"),
            "blocks.0.mlp.gate.weight": pack_tensor(w, "BF16"),
            "txtfusion.projector.weight": txt,
            "blocks.0.norm1d.weight": pack_tensor(n1_i8, "I8"),
            "blocks.0.norm1d.weight_scale": pack_tensor(torch.ones((7,)), "F32"),
            "blocks.0.norm1d.comfy_quant": pack_comfy_quant({"format": "int8_tensorwise", "convrot": False}),
        })
        self.assertEqual(run_cli(["--in", str(p_bad_n2i8), "--out", str(self.tmp / "no_n2.safetensors"), "--device", "cpu"])[0], 4)

        # 8. _read_process_umask fallback & --device auto (CPU fallback and real CUDA) + full CUDA convert & verify
        with mock.patch("builtins.open", side_effect=OSError("no /proc")):
            self.assertEqual(qcc._read_process_umask(), 0o022)
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(qcc.resolve_device("auto").type, "cpu")
        if torch.cuda.is_available():
            self.assertEqual(qcc.resolve_device("auto").type, "cuda")
            dst_gpu = self.tmp / "combo_gpu_out.safetensors"
            rc_g, out_g, err_g = run_cli([
                "--in", str(p_combo), "--out", str(dst_gpu), "--device", "cuda",
                "--verify", "--verify-samples", "2", "--json"
            ])
            self.assertEqual(rc_g, 0, err_g)
            rep_g = json.loads(out_g)
            self.assertTrue(rep_g["verify"]["passed"])
            self.assertGreater(rep_g["peak_vram_mb"], 0.0)


class TestWindowsCrossPlatformCompat(unittest.TestCase):
    """T64-T66: Windows portability guards (missing resource, O_BINARY, non-UTF-8 console)."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_qcc_win_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_missing_resource_module_subprocess_and_windows_rss_fallback(self) -> None:
        """T64 (W1): Subprocess with resource=None passes --inspect/convert+--verify; Windows RSS ctypes fallback."""
        src = write_safetensors(self.tmp / "win_res_in.safetensors", make_krea2_dense_tensors(seed=17))
        dst = self.tmp / "win_res_out.safetensors"
        script_path = SCRIPT_DIR / "qf_checkpoint_convert.py"
        child_code = (
            "import importlib.util, io, json, sys, contextlib\n"
            "sys.modules['resource'] = None\n"
            f"spec = importlib.util.spec_from_file_location('qcc_win_probe', {str(script_path)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['qcc_win_probe'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "assert mod._resource is None\n"
            "out_i, out_c = io.StringIO(), io.StringIO()\n"
            "with contextlib.redirect_stdout(out_i):\n"
            f"    rc_i = mod.main(['--in', {str(src)!r}, '--inspect', '--json'])\n"
            "with contextlib.redirect_stdout(out_c):\n"
            f"    rc_c = mod.main(['--in', {str(src)!r}, '--out', {str(dst)!r}, '--device', 'cpu', '--verify', '--json'])\n"
            "print(json.dumps({'rc_i': rc_i, 'rc_c': rc_c, 'inspect': json.loads(out_i.getvalue()), 'convert': json.loads(out_c.getvalue())}))\n"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        payload = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(payload["rc_i"], 0)
        self.assertEqual(payload["inspect"]["status"], "ready")
        self.assertEqual(payload["rc_c"], 0)
        self.assertTrue(payload["convert"]["verify"]["passed"])
        self.assertGreaterEqual(payload["convert"]["peak_rss_mb"], 0.0)
        self.assertTrue(dst.is_file())

        # Direct unit checks for _get_peak_rss_mb() Windows ctypes path and safe failure fallbacks
        import ctypes
        import types

        def _fake_get_current_process():
            return 0x1234

        def _fake_k32_get_mem(_handle, ptr, _cb):
            ptr._obj.PeakWorkingSetSize = 64 * 1024 * 1024
            return 1

        def _fake_psapi_get_mem(_handle, ptr, _cb):
            ptr._obj.PeakWorkingSetSize = 32 * 1024 * 1024
            return 1

        def _fake_fail_get_mem(_handle, _ptr, _cb):
            return 0

        with mock.patch.object(qcc, "_resource", None), \
             mock.patch.object(sys, "platform", "win32"):
            fake_windll = types.SimpleNamespace(
                kernel32=types.SimpleNamespace(
                    GetCurrentProcess=_fake_get_current_process,
                    K32GetProcessMemoryInfo=_fake_k32_get_mem,
                ),
                psapi=None,
            )
            with mock.patch.object(ctypes, "windll", fake_windll, create=True):
                self.assertAlmostEqual(qcc._get_peak_rss_mb(), 64.0, places=3)
                # Repeat call verifies module-scoped _WinProcessMemoryCounters argtypes reuse cleanly
                self.assertAlmostEqual(qcc._get_peak_rss_mb(), 64.0, places=3)
            psapi_windll = types.SimpleNamespace(
                kernel32=types.SimpleNamespace(GetCurrentProcess=_fake_get_current_process),
                psapi=types.SimpleNamespace(GetProcessMemoryInfo=_fake_psapi_get_mem),
            )
            with mock.patch.object(ctypes, "windll", psapi_windll, create=True):
                self.assertAlmostEqual(qcc._get_peak_rss_mb(), 32.0, places=3)
            fail_windll = types.SimpleNamespace(
                kernel32=types.SimpleNamespace(
                    GetCurrentProcess=_fake_get_current_process,
                    K32GetProcessMemoryInfo=_fake_fail_get_mem,
                ),
                psapi=None,
            )
            with mock.patch.object(ctypes, "windll", fail_windll, create=True):
                self.assertEqual(qcc._get_peak_rss_mb(), 0.0)
            with mock.patch.object(ctypes, "windll", None, create=True):
                self.assertEqual(qcc._get_peak_rss_mb(), 0.0)

    def test_open_regular_file_nonblock_passes_o_binary_when_defined(self) -> None:
        """T65 (W2): open_regular_file_nonblock ORs os.O_BINARY (0x8000) into os.open flags."""
        src = write_safetensors(self.tmp / "binary_flag.safetensors", {
            "blocks.0.attn.wq.weight": ("U8", (8,), b"\x1a\x00\x1a\xff" * 2),
        })
        orig_open = os.open
        orig_has_obinary = hasattr(os, "O_BINARY")
        flags_seen: list[int] = []

        def _spy_open(path_arg: str, flags_arg: int, *rest: object) -> int:
            flags_seen.append(flags_arg)
            call_flags = flags_arg if orig_has_obinary else (flags_arg & ~0x8000)
            return orig_open(path_arg, call_flags, *rest)

        with mock.patch.object(os, "O_BINARY", 0x8000, create=True), \
             mock.patch("os.open", side_effect=_spy_open):
            fh, st = qcc.open_regular_file_nonblock(str(src))
            with fh:
                tensors, _, data_start = qcc.read_safetensors_header(fh, st.st_size, path=str(src))
                fh.seek(data_start + tensors["blocks.0.attn.wq.weight"].begin)
                payload = fh.read(tensors["blocks.0.attn.wq.weight"].nbytes)
        self.assertEqual(len(flags_seen), 1)
        self.assertEqual(flags_seen[0] & 0x8000, 0x8000)
        self.assertEqual(payload, b"\x1a\x00\x1a\xff" * 2)

        # Negative/contrast arm: removing O_BINARY drops bit 0x8000 cleanly on POSIX without crashing
        if not orig_has_obinary:
            flags_posix: list[int] = []

            def _spy_posix(path_arg: str, flags_arg: int, *rest: object) -> int:
                flags_posix.append(flags_arg)
                return orig_open(path_arg, flags_arg, *rest)

            with mock.patch("os.open", side_effect=_spy_posix):
                fh2, _ = qcc.open_regular_file_nonblock(str(src))
                fh2.close()
            self.assertEqual(len(flags_posix), 1)
            self.assertEqual(flags_posix[0] & 0x8000, 0)

    def test_cp932_console_code_page_with_non_cp932_cjk_paths(self) -> None:
        """T66 (W3): PYTHONIOENCODING=cp932 PYTHONUTF8=0 handles CJK paths on --inspect, --help & errors."""
        zh_stem = "\u4e2d\u6587\u6d4b\u8bd5"
        with self.assertRaises(UnicodeEncodeError):
            zh_stem.encode("cp932", "strict")

        script_path = str(SCRIPT_DIR / "qf_checkpoint_convert.py")
        cp_env = dict(os.environ)
        cp_env["PYTHONIOENCODING"] = "cp932"
        cp_env["PYTHONUTF8"] = "0"

        # 1. Valid checkpoint with unencodable cp932 characters in filename (--inspect human output)
        p_valid = write_safetensors(self.tmp / f"{zh_stem}_krea2.safetensors", make_krea2_dense_tensors(seed=3))
        r_ok = subprocess.run([sys.executable, script_path, "--in", str(p_valid), "--inspect"], env=cp_env, capture_output=True)
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr.decode("cp932", "replace"))
        self.assertNotIn(b"UnicodeEncodeError", r_ok.stderr)
        out_text = r_ok.stdout.decode("cp932", "strict")
        self.assertIn("Status:       ready", out_text)
        self.assertIn("\\u6d4b\\u8bd5", out_text)

        # 2. --help under cp932
        r_help = subprocess.run([sys.executable, script_path, "--help"], env=cp_env, capture_output=True)
        self.assertEqual(r_help.returncode, 0, r_help.stderr.decode("cp932", "replace"))
        self.assertIn("--inspect", r_help.stdout.decode("cp932", "strict"))

        # 3. Unsupported format (GGUF) + CJK filename -> rc=3, no UnicodeEncodeError on --inspect or convert stderr
        p_gguf = self.tmp / f"{zh_stem}_bad.gguf"
        p_gguf.write_bytes(b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00")
        r_gi = subprocess.run([sys.executable, script_path, "--in", str(p_gguf), "--inspect"], env=cp_env, capture_output=True)
        self.assertEqual(r_gi.returncode, 3)
        self.assertNotIn(b"UnicodeEncodeError", r_gi.stderr)
        self.assertIn("GGUF", r_gi.stdout.decode("cp932", "strict"))

        r_gc = subprocess.run(
            [sys.executable, script_path, "--in", str(p_gguf), "--out", str(self.tmp / "unused_out.safetensors"), "--device", "cpu"],
            env=cp_env,
            capture_output=True,
        )
        self.assertEqual(r_gc.returncode, 3)
        self.assertNotIn(b"UnicodeEncodeError", r_gc.stderr)
        self.assertIn("GGUF checkpoints are not supported", r_gc.stderr.decode("cp932", "strict"))

        # 4. Missing input file with CJK filename -> rc=5 stderr prints escaped path without UnicodeEncodeError
        p_missing = self.tmp / f"{zh_stem}_missing.safetensors"
        r_miss = subprocess.run([sys.executable, script_path, "--in", str(p_missing), "--inspect"], env=cp_env, capture_output=True)
        self.assertEqual(r_miss.returncode, 5)
        self.assertNotIn(b"UnicodeEncodeError", r_miss.stderr)
        err_text = r_miss.stderr.decode("cp932", "strict")
        self.assertIn("\\u6d4b\\u8bd5", err_text)

        # 5. Broken reconfigure stream negative guard: raising reconfigure() never breaks main()
        class _BrokenStream(io.StringIO):
            def reconfigure(self, **_kwargs: object) -> None:
                raise OSError("broken console reconfigure")

        broken_out, broken_err = _BrokenStream(), _BrokenStream()
        with contextlib.redirect_stdout(broken_out), contextlib.redirect_stderr(broken_err):
            rc_broken = qcc.main(["--in", str(p_missing), "--inspect"])
        self.assertEqual(rc_broken, 5)

    def test_v027_new_transformer_and_conv_vae_families_convert_and_verify(self) -> None:
        """v0.0.27: 7 new Transformer families + 4D/5D Conv-ResNet VAE int8_tensorwise + --verify."""
        gen = torch.Generator().manual_seed(2701)
        w2d = torch.randn((256, 512), generator=gen) * 0.1
        small = torch.randn((32, 32), generator=gen) * 0.1

        new_xfm_cases = [
            ("flux2", {
                "double_stream_modulation_img.lin.weight": pack_tensor(small, "BF16"),
                "double_stream_modulation_txt.lin.weight": pack_tensor(small, "BF16"),
                "single_stream_modulation.lin.weight": pack_tensor(small, "BF16"),
                "double_blocks.0.img_attn.qkv.weight": pack_tensor(w2d, "BF16"),
            }),
            ("flux3", {
                "content_mode_blocks.image.0.attn.qkv.weight": pack_tensor(w2d, "BF16"),
                "txt_mode_blocks.0.attn.qkv.weight": pack_tensor(w2d, "BF16"),
                "single_stream_modulations.txt.lin.weight": pack_tensor(small, "BF16"),
            }),
            ("qwen-image", {
                "img_in.weight": pack_tensor(small, "BF16"),
                "txt_norm.weight": pack_tensor(torch.ones((32,), dtype=torch.float32), "BF16"),
                "txt_in.weight": pack_tensor(small, "BF16"),
                "transformer_blocks.0.img_mod.1.weight": pack_tensor(small, "BF16"),
                "transformer_blocks.0.attn.to_q.weight": pack_tensor(w2d, "BF16"),
            }),
            ("wan", {
                "head.modulation": pack_tensor(torch.zeros((1, 2, 3072), dtype=torch.float32), "F32"),
                "patch_embedding.weight": pack_tensor(torch.randn((3072, 16, 1, 2, 2), generator=gen) * 0.05, "F32"),
                "blocks.0.self_attn.q.weight": pack_tensor(w2d, "BF16"),
            }),
            ("ideogram46", {
                "ref_latent_proj.weight": pack_tensor(small, "BF16"),
                "reference_latent_indicator.weight": pack_tensor(small, "BF16"),
                "embed_image_indicator.weight": pack_tensor(small, "BF16"),
                "input_proj.weight": pack_tensor(small, "BF16"),
                "blocks.0.attn.qkv.weight": pack_tensor(w2d, "BF16"),
            }),
            ("zimage", {
                "cap_pad_token": pack_tensor(small, "BF16"),
                "x_pad_token": pack_tensor(small, "BF16"),
                "noise_refiner.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                "context_refiner.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                "layers.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
            }),
            ("fibo2", {
                "perceiver.latent_queries": pack_tensor(small, "BF16"),
                "final_layer.linear.weight": pack_tensor(small, "BF16"),
                "layers.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
            }),
        ]
        for fam, tensors in new_xfm_cases:
            with self.subTest(family=fam):
                src = self.tmp / f"v027_{fam}_src.safetensors"
                dst = self.tmp / f"v027_{fam}_out.safetensors"
                write_safetensors(src, tensors)
                rc_i, out_i, _ = run_cli(["--in", str(src), "--inspect", "--json"])
                self.assertEqual(rc_i, 0, out_i)
                rep = json.loads(out_i)
                self.assertEqual(rep["family"], fam)
                self.assertTrue(rep["convertible"])
                rc_c, out_c, err_c = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
                self.assertEqual(rc_c, 0, f"{fam}: out={out_c} err={err_c}")
                self.assertTrue(dst.is_file())

        # 4D flux2-vae (32ch + bn.running_mean) & 5D wan-vae (16ch) Conv-ResNet VAE -> int8_tensorwise (convrot=false) + --verify
        conv4d = torch.randn((32, 32, 3, 3), generator=gen) * 0.1
        conv5d = torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1
        vae_cases = [
            ("flux2-vae", {
                "bn.running_mean": pack_tensor(torch.zeros((32,), dtype=torch.float32), "F32"),
                "bn.running_var": pack_tensor(torch.ones((32,), dtype=torch.float32), "F32"),
                "decoder.conv_in.weight": pack_tensor(torch.randn((32, 32, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.conv_out.weight": pack_tensor(torch.randn((3, 32, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.mid.block_1.conv1.weight": pack_tensor(conv4d, "BF16"),
                "decoder.up.0.block.0.conv1.weight": pack_tensor(conv4d, "BF16"),
            }, "decoder.up.0.block.0.conv1"),
            ("wan-vae", {
                "decoder.conv1.weight": pack_tensor(torch.randn((32, 16, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.head.2.weight": pack_tensor(torch.randn((3, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.middle.0.residual.2.weight": pack_tensor(conv5d, "BF16"),
                "decoder.upsamples.0.residual.2.weight": pack_tensor(conv5d, "BF16"),
            }, "decoder.upsamples.0.residual.2"),
        ]
        for vfam, tensors, quant_stem in vae_cases:
            with self.subTest(vae_family=vfam):
                src = self.tmp / f"v027_{vfam}_src.safetensors"
                dst = self.tmp / f"v027_{vfam}_out.safetensors"
                write_safetensors(src, tensors)
                rc_i, out_i, _ = run_cli(["--in", str(src), "--inspect", "--json"])
                self.assertEqual(rc_i, 0, out_i)
                self.assertEqual(json.loads(out_i)["family"], vfam)
                rc_c, out_c, err_c = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
                self.assertEqual(rc_c, 0, f"{vfam}: out={out_c} err={err_c}")
                with open(dst, "rb") as fh:
                    hdr, _, _ = qcc.read_safetensors_header(fh, dst.stat().st_size, path=str(dst))
                self.assertEqual(hdr[f"{quant_stem}.weight"].dtype, "I8")
                self.assertEqual(list(hdr[f"{quant_stem}.weight_scale"].shape), [32])
                self.assertEqual(hdr[f"{quant_stem}.weight_scale"].dtype, "F32")
                self.assertIn(f"{quant_stem}.comfy_quant", hdr)

    def test_wan_vae_outlier_gamma_protection_nested_and_diffusers(self) -> None:
        """wan-vae keeps Conv3d slots dense when predecessor norm gamma has outlier channels, without touching normal slots."""
        gen = torch.Generator().manual_seed(2801)
        g_norm = torch.ones((32, 1, 1, 1), dtype=torch.float32)
        g_high_max = torch.ones((32, 1, 1, 1), dtype=torch.float32)
        g_high_max[3, 0, 0, 0] = 9.5
        g_border_outlier = torch.full((32, 1, 1, 1), 0.5, dtype=torch.float32)
        g_border_outlier[7, 0, 0, 0] = 4.8
        g_border_ok = torch.full((32, 1, 1, 1), 1.5, dtype=torch.float32)
        g_border_ok[1, 0, 0, 0] = 4.7
        g_small_max_high_ratio = torch.full((32, 1, 1, 1), 0.2, dtype=torch.float32)
        g_small_max_high_ratio[2, 0, 0, 0] = 4.0
        g_wide_outlier = torch.full((1152, 1, 1, 1), 0.6, dtype=torch.float32)
        g_wide_outlier[17, 0, 0, 0] = 5.1

        nested_src = self.tmp / "wan_vae_nested_outlier.safetensors"
        write_safetensors(
            nested_src,
            {
                "decoder.conv1.weight": pack_tensor(torch.randn((32, 16, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.head.2.weight": pack_tensor(torch.randn((3, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.middle.0.residual.0.gamma": pack_tensor(g_norm, "BF16"),
                "decoder.middle.0.residual.2.weight": pack_tensor(torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.middle.0.residual.3.gamma": pack_tensor(g_high_max, "BF16"),
                "decoder.middle.0.residual.6.weight": pack_tensor(torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.upsamples.0.upsamples.0.residual.0.gamma": pack_tensor(g_border_outlier, "BF16"),
                "decoder.upsamples.0.upsamples.0.residual.2.weight": pack_tensor(torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.upsamples.0.upsamples.0.residual.3.gamma": pack_tensor(g_border_ok, "BF16"),
                "decoder.upsamples.0.upsamples.0.residual.6.weight": pack_tensor(torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.upsamples.1.upsamples.0.residual.0.gamma": pack_tensor(g_small_max_high_ratio, "BF16"),
                "decoder.upsamples.1.upsamples.0.residual.2.weight": pack_tensor(torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.upsamples.1.upsamples.0.residual.3.gamma": pack_tensor(g_wide_outlier, "BF16"),
                "decoder.upsamples.1.upsamples.0.residual.6.weight": pack_tensor(torch.randn((16, 1152, 1, 1, 1), generator=gen) * 0.05, "BF16"),
            },
        )
        nested_dst = self.tmp / "wan_vae_nested_outlier_out.safetensors"

        with mock.patch.dict(sys.modules, {"torch": None}):
            rc_i, out_i, err_i = run_cli(["--in", str(nested_src), "--inspect", "--json"])
        self.assertEqual(rc_i, 0, err_i)
        rep_i = json.loads(out_i)
        self.assertEqual(rep_i["family"], "wan-vae")
        self.assertEqual(rep_i["counts"]["skipped_outlier_gamma_slots"], 3)
        self.assertEqual(rep_i["counts"]["slots_quantize_from_float_or_fp8"], 3)

        fh_p, st_p = qcc.open_regular_file_nonblock(str(nested_src))
        with fh_p:
            t_p, m_p, ds_p = qcc.read_safetensors_header(fh_p, st_p.st_size, path=str(nested_src))
            cq_p = qcc.read_comfy_quant_payloads(fh_p, t_p, ds_p)
        plan_no_fh = qcc.build_conversion_plan(str(nested_src), st_p.st_size, ds_p, t_p, m_p, cq_p)
        self.assertEqual(plan_no_fh.counts["skipped_outlier_gamma_slots"], 3)
        self.assertEqual(plan_no_fh.counts["slots_quantize_from_float_or_fp8"], 3)

        rc_c, out_c, err_c = run_cli(["--in", str(nested_src), "--out", str(nested_dst), "--device", "cpu", "--verify"])
        self.assertEqual(rc_c, 0, f"out={out_c} err={err_c}")
        with open(nested_dst, "rb") as fh_o:
            hdr_o, _, _ = qcc.read_safetensors_header(fh_o, nested_dst.stat().st_size, path=str(nested_dst))
        for kept_dense in (
            "decoder.middle.0.residual.6",
            "decoder.upsamples.0.upsamples.0.residual.2",
            "decoder.upsamples.1.upsamples.0.residual.6",
        ):
            self.assertEqual(hdr_o[f"{kept_dense}.weight"].dtype, "BF16")
            self.assertNotIn(f"{kept_dense}.comfy_quant", hdr_o)
            self.assertNotIn(f"{kept_dense}.weight_scale", hdr_o)
        for quantized in (
            "decoder.middle.0.residual.2",
            "decoder.upsamples.0.upsamples.0.residual.6",
            "decoder.upsamples.1.upsamples.0.residual.2",
        ):
            self.assertEqual(hdr_o[f"{quantized}.weight"].dtype, "I8")
            self.assertIn(f"{quantized}.comfy_quant", hdr_o)
            self.assertIn(f"{quantized}.weight_scale", hdr_o)

        diffusers_src = self.tmp / "wan_vae_diffusers_outlier.safetensors"
        write_safetensors(
            diffusers_src,
            {
                "decoder.conv_in.weight": pack_tensor(torch.randn((32, 16, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.conv_out.weight": pack_tensor(torch.randn((3, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.up_blocks.0.resnets.0.norm1.gamma": pack_tensor(g_norm.reshape(32), "F16"),
                "decoder.up_blocks.0.resnets.0.conv1.weight": pack_tensor(torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
                "decoder.up_blocks.0.resnets.0.norm2.gamma": pack_tensor(g_high_max, "F32"),
                "decoder.up_blocks.0.resnets.0.conv2.weight": pack_tensor(torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1, "BF16"),
            },
        )
        diffusers_dst = self.tmp / "wan_vae_diffusers_outlier_out.safetensors"
        rc_dc, out_dc, err_dc = run_cli(["--in", str(diffusers_src), "--out", str(diffusers_dst), "--device", "cpu", "--verify"])
        self.assertEqual(rc_dc, 0, f"out={out_dc} err={err_dc}")
        with open(diffusers_dst, "rb") as fh_d:
            hdr_d, _, _ = qcc.read_safetensors_header(fh_d, diffusers_dst.stat().st_size, path=str(diffusers_dst))
        self.assertEqual(hdr_d["decoder.up_blocks.0.resnets.0.conv1.weight"].dtype, "I8")
        self.assertEqual(hdr_d["decoder.up_blocks.0.resnets.0.conv2.weight"].dtype, "BF16")
        self.assertNotIn("decoder.up_blocks.0.resnets.0.conv2.comfy_quant", hdr_d)

        mut_dst = self.tmp / "wan_vae_nested_mut_out.safetensors"
        with (
            mock.patch.object(qcc, "CONV_GAMMA_OUTLIER_MAX_ABS", 1e9),
            mock.patch.object(qcc, "CONV_GAMMA_OUTLIER_BORDER_MAX_ABS", 1e9),
        ):
            rc_m, out_m, err_m = run_cli(["--in", str(nested_src), "--out", str(mut_dst), "--device", "cpu"])
            self.assertEqual(rc_m, 0, f"out={out_m} err={err_m}")
        with open(mut_dst, "rb") as fh_m:
            hdr_m, _, _ = qcc.read_safetensors_header(fh_m, mut_dst.stat().st_size, path=str(mut_dst))
        self.assertEqual(hdr_m["decoder.middle.0.residual.6.weight"].dtype, "I8")

    def test_diffusers_qwen_image_and_qwenimage21_with_time_text_embed_detect_while_flux1_rejects(self):
        # 1) Realistic Diffusers Qwen-Image 60L header carrying time_text_embed.* detects as qwen-image
        qi60_keys = {
            "img_in.weight",
            "txt_norm.weight",
            "txt_in.weight",
            "time_text_embed.timestep_embedder.linear_1.weight",
            "time_text_embed.addition_t_embedding.weight",
            "transformer_blocks.0.img_mod.1.weight",
            "transformer_blocks.0.txt_mod.1.weight",
            "transformer_blocks.0.attn.add_q_proj.weight",
            "transformer_blocks.0.attn.to_q.weight",
        }
        self.assertEqual(qcc._detect_transformer_family_from_stripped(qi60_keys), "qwen-image")

        # 2) Realistic Diffusers Qwen-Image-2.1 header carrying time_text_embed.* detects as qwenimage21
        qi21_keys = {
            "txt_in.text_norm.weight",
            "modulation.1.weight",
            "time_text_embed.timestep_embedder.linear_1.weight",
            "transformer_blocks.0.img_mlp.gate_up.weight",
        }
        self.assertEqual(qcc._detect_transformer_family_from_stripped(qi21_keys), "qwenimage21")

        # 3) End-to-end CLI --inspect accepts Diffusers Qwen-Image with time_text_embed.*
        gen = torch.Generator().manual_seed(919)
        w2d = torch.randn((256, 256), generator=gen) * 0.1
        small = torch.randn((32, 32), generator=gen) * 0.1
        p_qi60 = self.tmp / "qwen_image_diffusers_tte.safetensors"
        write_safetensors(p_qi60, {
            "img_in.weight": pack_tensor(small, "BF16"),
            "txt_norm.weight": pack_tensor(torch.ones((32,), dtype=torch.float32), "BF16"),
            "txt_in.weight": pack_tensor(small, "BF16"),
            "time_text_embed.timestep_embedder.linear_1.weight": pack_tensor(small, "BF16"),
            "time_text_embed.addition_t_embedding.weight": pack_tensor(small, "BF16"),
            "transformer_blocks.0.img_mod.1.weight": pack_tensor(small, "BF16"),
            "transformer_blocks.0.attn.add_q_proj.weight": pack_tensor(w2d, "BF16"),
            "transformer_blocks.0.attn.to_q.weight": pack_tensor(w2d, "BF16"),
        })
        rc_i, out_i, _ = run_cli(["--in", str(p_qi60), "--inspect", "--json"])
        self.assertEqual(rc_i, 0, out_i)
        rep = json.loads(out_i)
        self.assertEqual(rep["family"], "qwen-image")
        self.assertTrue(rep["convertible"])

        # 4) Negative: Legacy FLUX.1 checkpoints (time_text_embed.* without Qwen-Image/FLUX.2 anchors
        #    or carrying FLUX-exclusive blocks) MUST still fail closed (UnsupportedFormatError / exit 3)
        for bad_keys in (
            {"time_text_embed.timestep_embedder.linear_1.weight", "transformer_blocks.0.attn.to_q.weight"},
            {
                "time_text_embed.timestep_embedder.linear_1.weight",
                "transformer_blocks.0.norm1.linear.weight",
                "single_transformer_blocks.0.norm.linear.weight",
            },
            {
                "double_blocks.0.img_mod.lin.weight",
                "img_in.weight",
                "txt_norm.weight",
                "txt_in.weight",
                "time_text_embed.timestep_embedder.linear_1.weight",
            },
        ):
            with self.assertRaises(qcc.UnsupportedFormatError):
                qcc._detect_transformer_family_from_stripped(bad_keys)

        p_flux1 = self.tmp / "legacy_flux1_tte.safetensors"
        write_safetensors(p_flux1, {
            "time_text_embed.timestep_embedder.linear_1.weight": pack_tensor(small, "BF16"),
            "transformer_blocks.0.norm1.linear.weight": pack_tensor(small, "BF16"),
            "transformer_blocks.0.attn.to_q.weight": pack_tensor(w2d, "BF16"),
        })
        rc_f1, _, _ = run_cli(["--in", str(p_flux1), "--inspect", "--json"])
        self.assertEqual(rc_f1, 3)

    def test_v027_real_engine_slot_whitelists_match_and_convert_end_to_end(self):
        gen = torch.Generator().manual_seed(920)
        w2d = torch.randn((256, 256), generator=gen) * 0.1
        small = torch.randn((32, 32), generator=gen) * 0.1

        # 1. Exact slot-matcher positive + dense-guard negative matrix aligned with C++ engine transformers
        positive_slots = {
            "flux3": [
                "content_mode_blocks.image.0.qkv",
                "content_mode_blocks.image.0.mlp_in",
                "content_mode_blocks.image.0.attn_out",
                "content_mode_blocks.image.0.mlp_out",
                "content_mode_blocks.image_cond.0.q_proj",
                "content_mode_blocks.image_cond.0.k_proj",
                "content_mode_blocks.image_cond.0.v_proj",
                "txt_mode_blocks.0.qkv",
                "txt_mode_blocks.0.mlp_in",
                "txt_mode_blocks.0.attn_out",
                "txt_mode_blocks.0.mlp_out",
                "single_blocks.0.qkv",
                "single_blocks.0.mlp_in",
                "single_blocks.0.attn_out",
                "single_blocks.0.mlp_out",
            ],
            "qwen-image": [
                "transformer_blocks.0.attn.to_qkv",
                "transformer_blocks.0.attn.add_qkv_proj",
            ],
            "ideogram46": [
                "layers.0.attention.qkv",
                "layers.0.attention.o",
                "layers.0.attention.to_q",
                "layers.0.attention.to_out.0",
                "layers.0.feed_forward.w1",
                "layers.0.feed_forward.w2",
                "layers.0.feed_forward.w3",
                "transformer_blocks.0.attention.out",
                "transformer_blocks.0.ff.net.0.proj",
                "transformer_blocks.0.ff.net.2",
            ],
            "zimage": [
                "layers.0.feed_forward.net.0.proj",
                "layers.0.feed_forward.net.2",
                "noise_refiner.0.feed_forward.net.0.proj",
                "context_refiner.0.feed_forward.net.2",
                "siglip_refiner.0.attention.qkv",
                "siglip_refiner.0.feed_forward.net.0.proj",
            ],
            "fibo2": [
                "noise_refiner.0.attention.qkv",
                "noise_refiner.0.attention.out",
                "noise_refiner.0.feed_forward.w13",
                "layers.0.cross_attention.to_q",
                "layers.0.cross_attention.to_kv",
                "layers.0.cross_attention.to_out",
                "layers.0.cross_attention.to_out.0",
                "layers.0.ffn.w1",
                "layers.0.ffn.w2",
                "layers.0.ffn.w3",
                "perceiver.layers.0.cross_attention.to_q",
                "perceiver.layers.0.cross_attention.to_kv",
                "perceiver.layers.0.cross_attention.to_out",
                "perceiver.layers.0.self_attention.to_q",
                "perceiver.layers.0.self_attention.to_kv",
                "perceiver.layers.0.self_attention.to_out.0",
                "perceiver.layers.0.ffn.w13",
                "perceiver.layers.0.ffn.w2",
                "perceiver.blocks.0.feed_forward.w1",
            ],
        }
        for fam, slots in positive_slots.items():
            for slot in slots:
                with self.subTest(family=fam, slot=slot):
                    self.assertEqual(qcc.match_quantizable_slot(fam, slot), "main")

        dense_protected = {
            "flux3": ["emb_in.image", "single_stream_modulations.txt.lin", "final_layer.image.linear"],
            "qwen-image": ["img_in", "txt_in", "transformer_blocks.0.img_mod.1"],
            "ideogram46": ["input_proj", "ref_latent_proj", "layers.0.adaln_modulation"],
            "zimage": ["cap_pad_token", "x_pad_token", "layers.0.adaLN_modulation.0"],
            "fibo2": ["perceiver.latent_queries", "perceiver.norm_out", "final_layer.linear", "x_embedder"],
        }
        for fam, slots in dense_protected.items():
            for slot in slots:
                with self.subTest(family=fam, dense_slot=slot):
                    self.assertIsNone(qcc.match_quantizable_slot(fam, slot))

        # 2. End-to-end CLI conversion + --verify using REAL engine slot layouts (zero synthetic attn.* aliases)
        real_engine_cases = [
            (
                "flux3",
                {
                    "emb_in.image.weight": pack_tensor(small, "BF16"),
                    "single_stream_modulations.txt.lin.weight": pack_tensor(small, "BF16"),
                    "content_mode_blocks.image.0.qkv.weight": pack_tensor(w2d, "BF16"),
                    "content_mode_blocks.image.0.mlp_in.weight": pack_tensor(w2d, "BF16"),
                    "content_mode_blocks.image.0.attn_out.weight": pack_tensor(w2d, "BF16"),
                    "content_mode_blocks.image.0.mlp_out.weight": pack_tensor(w2d, "BF16"),
                    "txt_mode_blocks.0.q_proj.weight": pack_tensor(w2d, "BF16"),
                    "single_blocks.0.mlp_out.weight": pack_tensor(w2d, "BF16"),
                },
                [
                    "content_mode_blocks.image.0.qkv",
                    "content_mode_blocks.image.0.mlp_in",
                    "content_mode_blocks.image.0.attn_out",
                    "content_mode_blocks.image.0.mlp_out",
                    "txt_mode_blocks.0.q_proj",
                    "single_blocks.0.mlp_out",
                ],
                ["emb_in.image"],
            ),
            (
                "qwen-image",
                {
                    "img_in.weight": pack_tensor(small, "BF16"),
                    "txt_norm.weight": pack_tensor(torch.ones((32,), dtype=torch.float32), "BF16"),
                    "txt_in.weight": pack_tensor(small, "BF16"),
                    "time_text_embed.timestep_embedder.linear_1.weight": pack_tensor(small, "BF16"),
                    "transformer_blocks.0.img_mod.1.weight": pack_tensor(small, "BF16"),
                    "transformer_blocks.0.attn.to_qkv.weight": pack_tensor(w2d, "BF16"),
                    "transformer_blocks.0.attn.add_qkv_proj.weight": pack_tensor(w2d, "BF16"),
                },
                ["transformer_blocks.0.attn.to_qkv", "transformer_blocks.0.attn.add_qkv_proj"],
                ["img_in", "transformer_blocks.0.img_mod.1"],
            ),
            (
                "ideogram46",
                {
                    "ref_latent_proj.weight": pack_tensor(small, "BF16"),
                    "reference_latent_indicator.weight": pack_tensor(small, "BF16"),
                    "embed_image_indicator.weight": pack_tensor(small, "BF16"),
                    "input_proj.weight": pack_tensor(small, "BF16"),
                    "layers.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                    "layers.0.attention.o.weight": pack_tensor(w2d, "BF16"),
                    "layers.0.feed_forward.w1.weight": pack_tensor(w2d, "BF16"),
                },
                ["layers.0.attention.qkv", "layers.0.attention.o", "layers.0.feed_forward.w1"],
                ["input_proj"],
            ),
            (
                "zimage",
                {
                    "cap_pad_token": pack_tensor(small, "BF16"),
                    "x_pad_token": pack_tensor(small, "BF16"),
                    "noise_refiner.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                    "context_refiner.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                    "layers.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                    "layers.0.feed_forward.net.0.proj.weight": pack_tensor(w2d, "BF16"),
                    "layers.0.feed_forward.net.2.weight": pack_tensor(w2d, "BF16"),
                    "siglip_refiner.0.feed_forward.net.0.proj.weight": pack_tensor(w2d, "BF16"),
                },
                [
                    "layers.0.feed_forward.net.0.proj",
                    "layers.0.feed_forward.net.2",
                    "siglip_refiner.0.feed_forward.net.0.proj",
                ],
                [],
            ),
            (
                "fibo2",
                {
                    "perceiver.latent_queries": pack_tensor(small, "BF16"),
                    "final_layer.linear.weight": pack_tensor(small, "BF16"),
                    "layers.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                    "layers.0.cross_attention.to_kv.weight": pack_tensor(w2d, "BF16"),
                    "layers.0.cross_attention.to_out.weight": pack_tensor(w2d, "BF16"),
                    "noise_refiner.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
                    "perceiver.layers.0.cross_attention.to_kv.weight": pack_tensor(w2d, "BF16"),
                    "perceiver.layers.0.self_attention.to_out.weight": pack_tensor(w2d, "BF16"),
                    "perceiver.layers.0.ffn.w13.weight": pack_tensor(w2d, "BF16"),
                },
                [
                    "layers.0.cross_attention.to_kv",
                    "layers.0.cross_attention.to_out",
                    "noise_refiner.0.attention.qkv",
                    "perceiver.layers.0.cross_attention.to_kv",
                    "perceiver.layers.0.self_attention.to_out",
                    "perceiver.layers.0.ffn.w13",
                ],
                ["final_layer.linear"],
            ),
        ]
        for fam, tensors, must_quant, must_dense in real_engine_cases:
            with self.subTest(e2e_family=fam):
                src = self.tmp / f"real_engine_{fam}_src.safetensors"
                dst = self.tmp / f"real_engine_{fam}_out.safetensors"
                write_safetensors(src, tensors)
                rc_c, out_c, err_c = run_cli(["--in", str(src), "--out", str(dst), "--device", "cpu", "--verify"])
                self.assertEqual(rc_c, 0, f"{fam}: out={out_c} err={err_c}")
                with open(dst, "rb") as fh_o:
                    hdr_o, _, _ = qcc.read_safetensors_header(fh_o, dst.stat().st_size, path=str(dst))
                for qslot in must_quant:
                    self.assertEqual(hdr_o[f"{qslot}.weight"].dtype, "I8", f"{fam}:{qslot} not quantized")
                    self.assertIn(f"{qslot}.comfy_quant", hdr_o)
                    self.assertIn(f"{qslot}.weight_scale", hdr_o)
                for dslot in must_dense:
                    self.assertEqual(hdr_o[f"{dslot}.weight"].dtype, "BF16", f"{fam}:{dslot} unexpectedly quantized")
                    self.assertNotIn(f"{dslot}.comfy_quant", hdr_o)

    def test_v027_fail_closed_conformance_wan21_hunyuan_svd_mingimage(self):
        gen = torch.Generator().manual_seed(921)
        w2d = torch.randn((256, 256), generator=gen) * 0.1
        small = torch.randn((32, 32), generator=gen) * 0.1

        # 1a) Wan 2.1 1.3B (dim=1536) rejected under BOTH --family auto and explicit --family wan
        p_wan13_pe = self.tmp / "wan21_13b_pe.safetensors"
        write_safetensors(p_wan13_pe, {
            "head.modulation": pack_tensor(torch.zeros((1, 2, 1536), dtype=torch.float32), "F32"),
            "patch_embedding.weight": pack_tensor(torch.randn((1536, 16, 1, 2, 2), generator=gen) * 0.05, "F32"),
            "blocks.0.self_attn.q.weight": pack_tensor(w2d, "BF16"),
        })
        for fam_args in ([], ["--family", "wan"]):
            rc, out, _ = run_cli(["--in", str(p_wan13_pe), "--inspect", "--json", *fam_args])
            self.assertEqual(rc, 3, f"expected rc=3 for Wan 2.1 1.3B ({fam_args}): {out}")

        # 1b) Wan 2.1 1.3B without patch_embedding.weight still rejected via blocks.0.{self_attn.q|attn1.to_q} dim=1536
        for q_key in ("blocks.0.self_attn.q.weight", "blocks.0.attn1.to_q.weight"):
            p_wan13_q = self.tmp / f"wan21_13b_{q_key.replace('.', '_')}.safetensors"
            write_safetensors(p_wan13_q, {
                "head.modulation": pack_tensor(torch.zeros((1, 2, 1536), dtype=torch.float32), "F32"),
                q_key: pack_tensor(torch.randn((1536, 256), generator=gen) * 0.05, "BF16"),
            })
            for fam_args in ([], ["--family", "wan"]):
                rc, out, _ = run_cli(["--in", str(p_wan13_q), "--inspect", "--json", *fam_args])
                self.assertEqual(rc, 3, f"expected rc=3 for {q_key} dim=1536 ({fam_args}): {out}")

        # 1c) Positive: Wan 2.2 TI2V-5B (dim=3072) and A14B (dim=5120) both accepted
        for ok_dim in (3072, 5120):
            p_wan22 = self.tmp / f"wan22_ok_{ok_dim}.safetensors"
            write_safetensors(p_wan22, {
                "head.modulation": pack_tensor(torch.zeros((1, 2, ok_dim), dtype=torch.float32), "F32"),
                "patch_embedding.weight": pack_tensor(torch.randn((ok_dim, 16, 1, 2, 2), generator=gen) * 0.05, "F32"),
                "blocks.0.self_attn.q.weight": pack_tensor(w2d, "BF16"),
            })
            rc, out, _ = run_cli(["--in", str(p_wan22), "--inspect", "--json"])
            self.assertEqual(rc, 0, out)
            self.assertEqual(json.loads(out)["family"], "wan")

        # 1d) All 9 unsupported Wan 2.1 / extension prefixes rejected under both auto and --family wan
        for ext_pfx in (
            "control_adapter.",
            "casual_audio_encoder.",
            "audio_proj.",
            "face_adapter.",
            "patch_embedding_pose.",
            "patch_embedding_mask.",
            "patch_embedding_global.",
            "lq_proj_in.",
            "ref_conv.",
        ):
            with self.subTest(wan_ext=ext_pfx):
                p_ext = self.tmp / f"wan_ext_{ext_pfx.strip('.')}.safetensors"
                write_safetensors(p_ext, {
                    "head.modulation": pack_tensor(torch.zeros((1, 2, 5120), dtype=torch.float32), "F32"),
                    "patch_embedding.weight": pack_tensor(torch.randn((5120, 16, 1, 2, 2), generator=gen) * 0.05, "F32"),
                    f"{ext_pfx}weight": pack_tensor(small, "BF16"),
                    "blocks.0.self_attn.q.weight": pack_tensor(w2d, "BF16"),
                })
                for fam_args in ([], ["--family", "wan"]):
                    rc, out, _ = run_cli(["--in", str(p_ext), "--inspect", "--json", *fam_args])
                    self.assertEqual(rc, 3, f"expected rc=3 for {ext_pfx} ({fam_args}): {out}")

        # 2a) 5D HunyuanVideo VAE rejected for BOTH flux1-vae and flux2-vae (auto and explicit --family)
        conv4d = torch.randn((32, 32, 3, 3), generator=gen) * 0.1
        conv5d_cin = torch.randn((32, 32, 3, 3, 3), generator=gen) * 0.1
        p_hy5d_f1 = self.tmp / "hunyuan_5d_f1.safetensors"
        write_safetensors(p_hy5d_f1, {
            "decoder.conv_in.weight": pack_tensor(conv5d_cin, "BF16"),
            "decoder.conv_out.weight": pack_tensor(torch.randn((3, 32, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.up.0.block.0.conv1.weight": pack_tensor(conv4d, "BF16"),
        })
        for fam_args in ([], ["--family", "flux1-vae"]):
            rc, out, _ = run_cli(["--in", str(p_hy5d_f1), "--inspect", "--json", *fam_args])
            self.assertEqual(rc, 3, f"expected rc=3 for 5D Hunyuan flux1-vae ({fam_args}): {out}")

        p_hy5d_f2 = self.tmp / "hunyuan_5d_f2.safetensors"
        write_safetensors(p_hy5d_f2, {
            "bn.running_mean": pack_tensor(torch.zeros((32,), dtype=torch.float32), "F32"),
            "bn.running_var": pack_tensor(torch.ones((32,), dtype=torch.float32), "F32"),
            "decoder.conv_in.weight": pack_tensor(conv5d_cin, "BF16"),
            "decoder.conv_out.weight": pack_tensor(torch.randn((3, 32, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.up.0.block.0.conv1.weight": pack_tensor(conv4d, "BF16"),
        })
        for fam_args in ([], ["--family", "flux2-vae"]):
            rc, out, _ = run_cli(["--in", str(p_hy5d_f2), "--inspect", "--json", *fam_args])
            self.assertEqual(rc, 3, f"expected rc=3 for 5D Hunyuan flux2-vae ({fam_args}): {out}")

        # 2b) 4D 64ch 32x HunyuanVideo VAE rejected for flux1-vae (auto and explicit --family flux1-vae)
        p_hy4d_64 = self.tmp / "hunyuan_4d_64ch.safetensors"
        write_safetensors(p_hy4d_64, {
            "decoder.conv_in.weight": pack_tensor(torch.randn((32, 64, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.conv_out.weight": pack_tensor(torch.randn((3, 32, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.up.0.block.0.conv1.weight": pack_tensor(conv4d, "BF16"),
        })
        for fam_args in ([], ["--family", "flux1-vae"]):
            rc, out, _ = run_cli(["--in", str(p_hy4d_64), "--inspect", "--json", *fam_args])
            self.assertEqual(rc, 3, f"expected rc=3 for 4D 64ch Hunyuan VAE ({fam_args}): {out}")

        # 2c) Positive: standard 4D 16ch flux1-vae and 4D 32ch flux2-vae still pass
        p_f1_ok = self.tmp / "flux1_vae_16ch_ok.safetensors"
        write_safetensors(p_f1_ok, {
            "decoder.conv_in.weight": pack_tensor(torch.randn((32, 16, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.conv_out.weight": pack_tensor(torch.randn((3, 32, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.up.0.block.0.conv1.weight": pack_tensor(conv4d, "BF16"),
        })
        rc_f1, out_f1, _ = run_cli(["--in", str(p_f1_ok), "--inspect", "--json"])
        self.assertEqual(rc_f1, 0, out_f1)
        self.assertEqual(json.loads(out_f1)["family"], "flux1-vae")

        # 2d) SVD VAE with .time_mix_blocks. rejected globally (auto and explicit --family)
        p_svd = self.tmp / "svd_time_mix_blocks.safetensors"
        write_safetensors(p_svd, {
            "decoder.conv_in.weight": pack_tensor(torch.randn((32, 4, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.conv_out.weight": pack_tensor(torch.randn((3, 32, 3, 3), generator=gen) * 0.1, "BF16"),
            "decoder.up_blocks.0.resnets.0.conv1.weight": pack_tensor(conv4d, "BF16"),
            "decoder.up_blocks.0.resnets.0.time_mix_blocks.0.weight": pack_tensor(small, "BF16"),
        })
        for fam_args in ([], ["--family", "flux1-vae"]):
            rc, out, _ = run_cli(["--in", str(p_svd), "--inspect", "--json", *fam_args])
            self.assertEqual(rc, 3, f"expected rc=3 for SVD .time_mix_blocks. ({fam_args}): {out}")

        # 3) MingImage (__ming_image__.weight) rejected even with Z-Image anchors (auto and --family zimage)
        p_ming = self.tmp / "ming_image_zimage_anchors.safetensors"
        write_safetensors(p_ming, {
            "cap_pad_token": pack_tensor(small, "BF16"),
            "x_pad_token": pack_tensor(small, "BF16"),
            "noise_refiner.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
            "context_refiner.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
            "layers.0.attention.qkv.weight": pack_tensor(w2d, "BF16"),
            "__ming_image__.weight": pack_tensor(small, "BF16"),
        })
        for fam_args in ([], ["--family", "zimage"]):
            rc, out, _ = run_cli(["--in", str(p_ming), "--inspect", "--json", *fam_args])
            self.assertEqual(rc, 3, f"expected rc=3 for __ming_image__ ({fam_args}): {out}")


if __name__ == "__main__":
    unittest.main()
