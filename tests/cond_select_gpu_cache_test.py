#!/usr/bin/env python3
"""Unit tests U19-U24 for P4 native_mb GPU vectorization, bounded content-digest LRU, and OFF bypass.

Runs pure-CPU with ZERO local GPU execution:
  CUDA_VISIBLE_DEVICES="" python3 -B -m unittest tests/cond_select_gpu_cache_test.py
"""

from __future__ import annotations

import ast
import gc
import importlib.util
import os
from pathlib import Path
import sys
import threading
import types
from typing import Any
import unittest
from unittest import mock
import weakref

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402

import qf_cond_select as qfcs  # noqa: E402


class _StubModel:
    _SUPPORTS_COND_SELECT = True
    _TAG = "StubH3"

    def __init__(self) -> None:
        self._cond_select_options = None


class _StubPatcher:
    def __init__(self) -> None:
        self.model = _StubModel()
        self.model_options: dict = {}

    def clone(self) -> "_StubPatcher":
        cp = _StubPatcher()
        cp.model_options = dict(self.model_options)
        return cp


def _run_torch_vector_scores(
    pixels: torch.Tensor,
    orig_grid: tuple[int, int, int],
    *,
    temporal_grid: tuple[int, int | None] | None = None,
    chunk_size: int = 2,
):
    """Execute the exact PyTorch vectorized GPU algorithm on CPU tensors (no local GPU)."""
    t_tok, h_tok, w_tok = orig_grid
    prov = qfcs.NativeMacroblockProvider()
    with mock.patch.object(qfcs, "_select_mb_gpu_plan", return_value=(torch.device("cpu"), chunk_size)):
        return prov.compute_token_scores(pixels, orig_grid, temporal_grid=temporal_grid)


def _scores_to_keep_mask(
    motion_mag: torch.Tensor,
    res_energy: torch.Tensor,
    orig_hw: tuple[int, int],
    orig_grid: tuple[int, int, int],
    cfg: qfcs.ConditionSelectConfig,
) -> torch.Tensor:
    is_image = orig_grid[0] == 1
    tau_r0 = cfg.image_tau_r if is_image else cfg.tau_r
    short_side = qfcs.REF_IMAGE_SHORT_SIDE if is_image else None
    tau_m, tau_r = qfcs.rescale_thresholds(
        orig_hw[0], orig_hw[1], tau_m0=cfg.tau_m, tau_r0=tau_r0, residual_short_side=short_side
    )
    keep_np = qfcs._select_mask_from_scores(
        motion_mag.numpy(),
        res_energy.numpy(),
        mode=cfg.mode,
        tau_m=tau_m,
        tau_r=tau_r,
        target_drop_ratio=cfg.target_drop_ratio,
        priority_lambda=cfg.priority_lambda,
    )
    return torch.from_numpy(keep_np.copy())


def _make_moving_clip(t_len: int, h: int, w: int, *, channels: int = 3) -> torch.Tensor:
    yy = torch.arange(h, dtype=torch.float32).view(1, h, 1, 1)
    xx = torch.arange(w, dtype=torch.float32).view(1, 1, w, 1)
    bg = ((yy / max(1, h - 1)) * 0.15 + (xx / max(1, w - 1)) * 0.10 + 0.05).expand(t_len, h, w, channels).clone()
    box_h = max(8, min(32, h // 3))
    box_w = max(8, min(32, w // 3))
    for t in range(t_len):
        y0 = min(h - box_h, 4 + t * 3)
        x0 = min(w - box_w, 4 + t * 5)
        patch_y = torch.arange(box_h, dtype=torch.float32).view(box_h, 1, 1)
        patch_x = torch.arange(box_w, dtype=torch.float32).view(1, box_w, 1)
        pat = (((patch_y.long() // 4) + (patch_x.long() // 4)) % 2 == 0).float() * 0.65 + 0.2
        bg[t, y0 : y0 + box_h, x0 : x0 + box_w, :] = pat
    return bg


class CondSelectGpuCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        qfcs._clear_cond_select_cache()

    def tearDown(self) -> None:
        qfcs._clear_cond_select_cache()

    # ------------------------------------------------------------------
    # U19: GPU vs CPU numerical parity, small-frame pad, global prescan, zero-copy
    # ------------------------------------------------------------------

    def test_u19_gpu_cpu_parity_zero_copy_and_edges(self) -> None:
        src = read_logical_source(ROOT, "qf_cond_select.py")
        tree = ast.parse(src)
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertNotIn("torch", top_imports)
        self.assertNotIn("numpy", top_imports)
        self.assertEqual(qfcs.LOCAL_NATIVE_MB_ALGO_VERSION, 2)

        prov = qfcs.NativeMacroblockProvider()

        # 1) Single-image T=1 textured & gradient
        yy = torch.arange(128).view(1, 128, 1, 1)
        xx = torch.arange(128).view(1, 1, 128, 1)
        checker = (((yy // 4) + (xx // 4)) % 2 == 0).float() * 0.8 + 0.1
        img_t1 = torch.where((yy >= 32) & (yy < 96) & (xx >= 32) & (xx < 96), checker, torch.full((1, 128, 128, 3), 0.1))

        # 2) T=9 moving video
        vid_t9 = _make_moving_clip(9, 128, 160)

        # 3) Non-16-divisible 250x190 video
        vid_non16 = _make_moving_clip(5, 250, 190)

        # 4) Tiny frames (1x1, 2x2, 8x8) exercising replicate pad when pad >= dim or dim == 1
        img_1x1 = torch.tensor([[[[0.2, 0.5, 0.8]]]], dtype=torch.float32)
        vid_2x2 = torch.tensor(
            [
                [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [0.2, 0.3, 0.4]]],
                [[[0.9, 0.1, 0.2], [0.3, 0.4, 0.5]], [[0.6, 0.7, 0.8], [0.1, 0.2, 0.3]]],
            ],
            dtype=torch.float32,
        )
        img_8x8 = _make_moving_clip(1, 8, 8)

        # 5) All-static video (zero-MV SKIP)
        static_frame = _make_moving_clip(1, 64, 64)
        vid_static = static_frame.repeat(5, 1, 1, 1)

        # 6) Symmetric periodic checkerboard (exact equal-SAD tie-breaking)
        cy = torch.arange(64).view(1, 64, 1, 1)
        cx = torch.arange(64).view(1, 1, 64, 1)
        cb0 = (((cy // 4) + (cx // 4)) % 2 == 0).float() * 0.85 + 0.05
        cb1 = torch.roll(cb0, shifts=(4, 4), dims=(1, 2))
        vid_tie = torch.cat([cb0, cb1, cb0], dim=0).expand(3, 64, 64, 3).contiguous()

        # 7) Chunk-0 dark/small [0, 0.5] + Chunk-1 bright [0, 255] global min/max scaling parity
        vid_chunk_scale = torch.zeros((6, 64, 64, 3), dtype=torch.float32)
        vid_chunk_scale[0:3, 16:48, 16:48, :] = 0.45  # in [0, 255] units, NOT [0, 1]
        vid_chunk_scale[3:6, 8:56, 8:56, :] = 210.0

        # 8) Negative [-1, 1] and bfloat16 and uint8
        vid_neg1 = _make_moving_clip(5, 64, 64) * 2.0 - 1.0
        vid_bf16 = _make_moving_clip(5, 64, 64).to(dtype=torch.bfloat16)
        vid_u8 = (_make_moving_clip(5, 64, 64) * 255.0).round().to(dtype=torch.uint8)

        cases = [
            ("t1_img", img_t1, (1, 4, 4), qfcs.IMAGE_TEMPORAL_GRID, 2),
            ("t9_vid", vid_t9, (3, 4, 5), qfcs.MINIMAX_H3_TEMPORAL_GRID, 3),
            ("non16_250x190", vid_non16, (2, 8, 6), qfcs.MINIMAX_H3_TEMPORAL_GRID, 2),
            ("tiny_1x1", img_1x1, (1, 1, 1), qfcs.IMAGE_TEMPORAL_GRID, 1),
            ("tiny_2x2", vid_2x2, (2, 1, 1), None, 1),
            ("tiny_8x8", img_8x8, (1, 1, 1), qfcs.IMAGE_TEMPORAL_GRID, 1),
            ("all_static", vid_static, (2, 2, 2), qfcs.MINIMAX_H3_TEMPORAL_GRID, 2),
            ("tie_checker", vid_tie, (3, 2, 2), None, 2),
            ("chunk0_black_chunk1_255", vid_chunk_scale, (2, 2, 2), None, 2),
            ("neg1_pos1", vid_neg1, (2, 2, 2), qfcs.MINIMAX_H3_TEMPORAL_GRID, 2),
            ("bfloat16", vid_bf16, (2, 2, 2), qfcs.MINIMAX_H3_TEMPORAL_GRID, 2),
            ("uint8", vid_u8, (2, 2, 2), qfcs.MINIMAX_H3_TEMPORAL_GRID, 2),
        ]

        with mock.patch.dict(os.environ, {"QF_COND_SELECT_DEVICE": "cpu"}):
            for label, px, grid, tgrid, ch_sz in cases:
                m_cpu, r_cpu, hw_cpu = prov.compute_token_scores(px, grid, temporal_grid=tgrid)
                m_vec, r_vec, hw_vec = _run_torch_vector_scores(px, grid, temporal_grid=tgrid, chunk_size=ch_sz)
                self.assertEqual(hw_cpu, hw_vec, msg=label)
                m_err = float((m_cpu - m_vec).abs().max().item())
                r_err = float((r_cpu - r_vec).abs().max().item())
                self.assertLessEqual(m_err, 1e-4, msg=f"{label}: motion max error {m_err}")
                self.assertLessEqual(r_err, 1e-4, msg=f"{label}: residual max error {r_err}")

                for mode, drop in (("threshold", None), ("priority", 0.5), ("hybrid", 0.5)):
                    cfg = qfcs.ConditionSelectConfig(enabled=True, mode=mode, target_drop_ratio=drop)
                    k_cpu = _scores_to_keep_mask(m_cpu, r_cpu, hw_cpu, grid, cfg)
                    k_vec = _scores_to_keep_mask(m_vec, r_vec, hw_vec, grid, cfg)
                    match_rate = float((k_cpu == k_vec).float().mean().item())
                    self.assertGreaterEqual(match_rate, 0.999, msg=f"{label}/{mode}: match_rate={match_rate}")

        # Verify all-static inter frames produce strictly 0 motion & 0 residual on tail slot
        m_st, r_st, _ = _run_torch_vector_scores(
            vid_static, (2, 2, 2), temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID, chunk_size=2
        )
        self.assertEqual(float(m_st[1].abs().max().item()), 0.0)
        self.assertEqual(float(r_st[1].abs().max().item()), 0.0)

        # Verify chunk0_black_chunk1_255 matches NumPy whole-clip extraction directly
        luma_np, _, _ = qfcs._extract_luma_frames(vid_chunk_scale.numpy(), is_video=True)
        self.assertLess(float(luma_np[0].max()), 1.0)
        m_np_ref, r_np_ref, _ = prov.compute_token_scores(vid_chunk_scale.numpy(), (2, 2, 2), temporal_grid=None)
        m_vec_sc, r_vec_sc, _ = _run_torch_vector_scores(vid_chunk_scale, (2, 2, 2), temporal_grid=None, chunk_size=2)
        self.assertLessEqual(float((m_np_ref - m_vec_sc).abs().max().item()), 1e-4)
        self.assertLessEqual(float((r_np_ref - r_vec_sc).abs().max().item()), 1e-4)

        # Late-frame NaN caught by streaming pre-scan
        bad_late = torch.zeros((6, 32, 32, 3), dtype=torch.float32)
        bad_late[5, 10, 10, 1] = float("nan")
        with self.assertRaises(ValueError):
            prov.compute_token_scores(bad_late, (2, 2, 2))

        # Zero-copy RGBA torch.Tensor & bfloat16: ZERO _to_numpy_array calls across all torch paths
        rgba = torch.cat([vid_t9, torch.full((9, 128, 160, 1), 0.77, dtype=torch.float32)], dim=-1)
        rgba_bf16 = rgba.to(dtype=torch.bfloat16)
        with mock.patch.object(qfcs, "_to_numpy_array", wraps=qfcs._to_numpy_array) as spy_np:
            stripped = qfcs._strip_alpha_if_rgba(rgba)
            self.assertIsInstance(stripped, torch.Tensor)
            self.assertEqual(tuple(stripped.shape), (9, 128, 160, 3))
            self.assertFalse(stripped.is_contiguous())
            self.assertEqual(stripped.untyped_storage().data_ptr(), rgba.untyped_storage().data_ptr())
            self.assertEqual(qfcs._peek_frame_count(stripped), 9)

            # 5D channel-first RGBA zero-copy view
            rgba_5d = torch.zeros((1, 4, 3, 32, 32), dtype=torch.float32)
            s5 = qfcs._strip_alpha_if_rgba(rgba_5d)
            self.assertIsInstance(s5, torch.Tensor)
            self.assertEqual(tuple(s5.shape), (1, 3, 3, 32, 32))
            self.assertEqual(s5.untyped_storage().data_ptr(), rgba_5d.untyped_storage().data_ptr())

            cfg_on = qfcs.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5)
            k_rgba, _ = prov.compute_keep_mask(rgba, (3, 4, 5), cfg_on, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
            k_bf16, _ = prov.compute_keep_mask(
                rgba_bf16, (3, 4, 5), cfg_on, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID
            )
            self.assertEqual(tuple(k_rgba.shape), (3, 4, 5))
            self.assertEqual(tuple(k_bf16.shape), (3, 4, 5))
            self.assertEqual(spy_np.call_count, 0)

    # ------------------------------------------------------------------
    # U20: Mutation arms (global prescan, strict '<' tie-breaking, zero-copy)
    # ------------------------------------------------------------------

    def test_u20_mutation_prescan_tiebreak_and_zero_copy(self) -> None:
        # Mutation 1: dropping global min/max pre-scan causes chunk 0 [0, 0.45] to mis-scale by 255x
        vid_chunk_scale = torch.zeros((6, 64, 64, 3), dtype=torch.float32)
        vid_chunk_scale[0:3, 16:48, 16:48, :] = 0.45
        vid_chunk_scale[3:6, 8:56, 8:56, :] = 210.0
        global_mode = qfcs._prescan_torch_scale_mode(vid_chunk_scale)
        local_chunk0_mode = qfcs._prescan_torch_scale_mode(vid_chunk_scale[0:2])
        self.assertEqual(global_mode, "zero_255")
        self.assertEqual(local_chunk0_mode, "zero_one")
        luma_global = qfcs._frames_slice_to_luma_torch(vid_chunk_scale[0:1], global_mode, torch.device("cpu"))
        luma_bad_local = qfcs._frames_slice_to_luma_torch(vid_chunk_scale[0:1], local_chunk0_mode, torch.device("cpu"))
        self.assertGreater(float((luma_global - luma_bad_local).abs().max().item()), 100.0)

        # Mutation 2: mutating strict '<' to '<=' in _compute_inter_macroblock_signals_batch_torch
        # breaks coarse equal-SAD tie-breaking on a periodic half-res pattern with distinct full-res detail
        h, w = 48, 48
        cy = torch.arange(h).view(h, 1)
        cx = torch.arange(w).view(1, w)
        # Half-res 2x2 averages form a pure period-4 checkerboard (value 100 vs 20)
        base_half = (((cy // 4) + (cx // 4)) % 2 == 0).float() * 80.0 + 20.0
        # Zero-mean 1px high-frequency ripple (invisible after 2x2 avg_pool2d!)
        hf = (((cy % 2) == 0).float() * 2.0 - 1.0) * 18.0
        # Interior block [1, 1] has exact half-res tie among (-2,0), (0,-2), (0,2), (2,0):
        # cur_f[16:32, 16:32] matches flat ref_f[12:28, 16:32] (dy=-4, dx=0),
        # while ref_f[20:36, 16:32] (dy=+4, dx=0) carries strong zero-mean HF ripple.
        ref_f = base_half.clone()
        ref_f[20:36, 16:32] = ref_f[20:36, 16:32] + hf[20:36, :]
        cur_f = base_half.clone()
        cur_f[16:32, 16:32] = base_half[12:28, 16:32]

        dct_c = qfcs._dct8_matrix_torch_cpu()
        m_clean, r_clean, _ = qfcs._compute_inter_macroblock_signals_batch_torch(
            cur_f.unsqueeze(0),
            ref_f.unsqueeze(0),
            skip_sad=qfcs.SKIP_MAD_THRESH,
            intra_deadzone=qfcs.VIDEO_INTRA_DEADZONE,
            dct_c=dct_c,
        )
        # Verify production PyTorch path matches CPU bit-for-bit on the tie-breaking block [1, 1]
        m_cpu_tie, r_cpu_tie, _ = qfcs._compute_inter_macroblock_signals(
            cur_f.numpy(),
            ref_f.numpy(),
            skip_sad=qfcs.SKIP_MAD_THRESH,
            intra_deadzone=qfcs.VIDEO_INTRA_DEADZONE,
        )
        self.assertLessEqual(float(abs(float(r_clean[0, 1, 1]) - float(r_cpu_tie[1, 1]))), 1e-4)
        self.assertEqual(float(m_clean[0, 1, 1]), float(m_cpu_tie[1, 1]))

        # Mutate production source: break strict '<' to '<=' in coarse search
        mb_path = ROOT / "qf_internal" / "cond_select" / "motion_mb.py"
        src_orig = mb_path.read_text(encoding="utf-8")
        anchor = "        row_min_cost, row_min_idx = row_costs.min(dim=0)\n        del row_costs\n        better = row_min_cost < best_cost"
        self.assertIn(anchor, src_orig)
        src_mut = src_orig.replace(anchor, anchor.replace("row_min_cost < best_cost", "row_min_cost <= best_cost"), 1)
        mut_mod = types.ModuleType("_qf_mut_tiebreak")
        mut_mod.__package__ = "qf_internal.cond_select"
        sys.modules[mut_mod.__name__] = mut_mod
        try:
            exec(compile(src_mut, str(mb_path), "exec"), mut_mod.__dict__)
        finally:
            sys.modules.pop(mut_mod.__name__, None)
        _, r_mut, _ = mut_mod._compute_inter_macroblock_signals_batch_torch(
            cur_f.unsqueeze(0),
            ref_f.unsqueeze(0),
            skip_sad=qfcs.SKIP_MAD_THRESH,
            intra_deadzone=qfcs.VIDEO_INTRA_DEADZONE,
            dct_c=dct_c,
        )
        # Mutated '<=' picks (dy=+2, dx=0) -> full-res (+4, 0) hitting the HF ripple -> large residual mismatch!
        self.assertGreater(float(abs(float(r_mut[0, 1, 1]) - float(r_cpu_tie[1, 1]))), 100.0)

        # Mutation 3: calling _to_numpy_array on a torch.Tensor trips the spy (> 0)
        rgba = torch.zeros((2, 32, 32, 4), dtype=torch.float32)
        with mock.patch.object(qfcs, "_to_numpy_array", wraps=qfcs._to_numpy_array) as spy_np:
            _ = qfcs._strip_alpha_if_rgba(rgba)
            self.assertEqual(spy_np.call_count, 0)
            _ = qfcs._to_numpy_array(rgba)
            self.assertGreater(spy_np.call_count, 0)

    # ------------------------------------------------------------------
    # U21: QF_COND_SELECT_DEVICE, <=128 MiB cap, 4K CPU fallback, OOM halving & empty_cache()
    # ------------------------------------------------------------------

    def test_u21_device_env_4k_cap_oom_and_empty_cache(self) -> None:
        gib = 1024 * 1024 * 1024
        mib = 1024 * 1024
        dummy_t = torch.zeros((10, 64, 64, 3), dtype=torch.float32)

        # Pure chunk-size budget calculations
        # 1) 1152x896 on 24 GiB free VRAM -> frame_bytes ~ 3.94 MiB, 6*frame_bytes ~ 23.6 MiB, budget=96 MiB -> chunk=4
        self.assertEqual(qfcs._compute_gpu_chunk_size(24 * gib, 896, 1152, 248), 4)
        # 2) Free VRAM < 256 MiB -> 0 (CPU fallback)
        self.assertEqual(qfcs._compute_gpu_chunk_size(255 * mib, 896, 1152, 248), 0)
        # 3) 4K 3840x2160: 6 * 31.64 MiB = 189.84 MiB > 128 MiB -> MUST return 0 (NEVER clamp to 1!)
        self.assertEqual(qfcs._compute_gpu_chunk_size(24 * gib, 2160, 3840, 16), 0)
        # 4) 8K 7680x4320 -> 0
        self.assertEqual(qfcs._compute_gpu_chunk_size(48 * gib, 4320, 7680, 16), 0)
        # 5) 2048x2048 (6*16=96 MiB) with 300 MiB free (budget=75 MiB < 96 MiB): raw_chunk=0 -> MUST NOT clamp up to 1!
        self.assertEqual(qfcs._compute_gpu_chunk_size(300 * mib, 2048, 2048, 10), 0)
        # 6) 2048x2048 with 24 GiB free (budget=96 MiB == 96 MiB): raw_chunk=1 -> 1
        self.assertEqual(qfcs._compute_gpu_chunk_size(24 * gib, 2048, 2048, 10), 1)

        # Env var QF_COND_SELECT_DEVICE tri-state + invalid fallback
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(24 * gib, 24 * gib)),
        ):
            with mock.patch.dict(os.environ, {"QF_COND_SELECT_DEVICE": "cpu"}):
                self.assertEqual(qfcs._select_mb_gpu_plan(dummy_t, 896, 1152, 248), (None, 0))
            with mock.patch.dict(os.environ, {"QF_COND_SELECT_DEVICE": "auto"}):
                dev, ch = qfcs._select_mb_gpu_plan(dummy_t, 896, 1152, 248)
                self.assertEqual((dev.type, dev.index, ch), ("cuda", 0, 4))
                # 4K falls back to CPU even with 24 GiB free
                self.assertEqual(qfcs._select_mb_gpu_plan(dummy_t, 2160, 3840, 16), (None, 0))
            with mock.patch.dict(os.environ, {"QF_COND_SELECT_DEVICE": "cuda"}):
                dev, ch = qfcs._select_mb_gpu_plan(dummy_t, 896, 1152, 248)
                self.assertEqual((dev.type, dev.index, ch), ("cuda", 0, 4))
                # Even under 'cuda', 4K > 128 MiB hard cap MUST fall back safely to CPU
                self.assertEqual(qfcs._select_mb_gpu_plan(dummy_t, 2160, 3840, 16), (None, 0))
            with mock.patch.dict(os.environ, {"QF_COND_SELECT_DEVICE": "invalid_value"}):
                self.assertEqual(qfcs._resolve_cond_select_device_mode(), "auto")

        # Mocked GPU execution: verify empty_cache() called unconditionally in finally
        vid = _make_moving_clip(7, 64, 64)
        prov = qfcs.NativeMacroblockProvider()
        with mock.patch.dict(os.environ, {"QF_COND_SELECT_DEVICE": "cpu"}):
            ref_m, ref_r, _ = prov.compute_token_scores(vid, (3, 2, 2), temporal_grid=None)

        with (
            mock.patch.object(qfcs, "_select_mb_gpu_plan", return_value=(torch.device("cpu"), 4)),
            mock.patch.object(qfcs, "_is_cuda_device", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache") as spy_ec,
        ):
            m_gpu, r_gpu, _ = prov.compute_token_scores(vid, (3, 2, 2), temporal_grid=None)
            self.assertGreaterEqual(spy_ec.call_count, 1)
            self.assertLessEqual(float((ref_m - m_gpu).abs().max().item()), 1e-4)
            self.assertLessEqual(float((ref_r - r_gpu).abs().max().item()), 1e-4)

        # Mocked CUDA OOM halving: chunk 4 -> 2 succeeds without CPU fallback, calls empty_cache() on OOM & finally
        real_inter = qfcs._compute_inter_macroblock_signals_batch_torch
        seen_batch_sizes: list[int] = []

        def _oom_above_2(cur_f, ref_f, **kw):
            bsz = int(cur_f.shape[0])
            seen_batch_sizes.append(bsz)
            if bsz > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 64 MiB")
            return real_inter(cur_f, ref_f, **kw)

        with (
            mock.patch.object(qfcs, "_select_mb_gpu_plan", return_value=(torch.device("cpu"), 4)),
            mock.patch.object(qfcs, "_is_cuda_device", return_value=True),
            mock.patch.object(qfcs, "_compute_inter_macroblock_signals_batch_torch", side_effect=_oom_above_2),
            mock.patch.object(qfcs, "_compute_signals_cpu", wraps=qfcs._compute_signals_cpu) as spy_cpu,
            mock.patch.object(torch.cuda, "empty_cache") as spy_ec,
        ):
            m_half, r_half, _ = prov.compute_token_scores(vid, (3, 2, 2), temporal_grid=None)
            self.assertEqual(seen_batch_sizes[0], 4)
            self.assertIn(2, seen_batch_sizes)
            self.assertEqual(spy_cpu.call_count, 0)
            self.assertGreaterEqual(spy_ec.call_count, 2)  # OOM retry + finally
            self.assertLessEqual(float((ref_m - m_half).abs().max().item()), 1e-4)
            self.assertLessEqual(float((ref_r - r_half).abs().max().item()), 1e-4)

        # Persistent CUDA OOM even at chunk==1 -> cleanly falls back to CPU & calls empty_cache()
        seen_persistent: list[int] = []

        def _always_oom(cur_f, ref_f, **kw):
            seen_persistent.append(int(cur_f.shape[0]))
            raise RuntimeError("CUDA out of memory")

        with (
            mock.patch.object(qfcs, "_select_mb_gpu_plan", return_value=(torch.device("cpu"), 4)),
            mock.patch.object(qfcs, "_is_cuda_device", return_value=True),
            mock.patch.object(qfcs, "_compute_inter_macroblock_signals_batch_torch", side_effect=_always_oom),
            mock.patch.object(qfcs, "_compute_signals_cpu", wraps=qfcs._compute_signals_cpu) as spy_cpu,
            mock.patch.object(torch.cuda, "empty_cache") as spy_ec,
        ):
            m_fb, r_fb, _ = prov.compute_token_scores(vid, (3, 2, 2), temporal_grid=None)
            self.assertEqual(seen_persistent, [4, 2, 1])
            self.assertEqual(spy_cpu.call_count, 1)
            self.assertGreaterEqual(spy_ec.call_count, 3)
            self.assertTrue(torch.equal(ref_m, m_fb))
            self.assertTrue(torch.equal(ref_r, r_fb))

    # ------------------------------------------------------------------
    # U22: Bounded <=32 MiB slice digest & LRU cache anti-stale, clone isolation, eviction, weakref
    # ------------------------------------------------------------------

    def test_u22_bounded_slice_digest_and_lru_anti_stale(self) -> None:
        prov = qfcs.NativeMacroblockProvider()
        cfg = qfcs.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5, select_vlm_vision=True)

        # 1) Cache hit/miss & config sensitivity
        vid = _make_moving_clip(9, 64, 64)
        with mock.patch.object(prov, "compute_token_scores", wraps=prov.compute_token_scores) as spy_scores:
            k1, v1 = prov.compute_keep_mask(vid, (3, 2, 2), cfg, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
            self.assertEqual(spy_scores.call_count, 1)

            k2, v2 = prov.compute_keep_mask(vid, (3, 2, 2), cfg, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
            self.assertEqual(spy_scores.call_count, 1)  # LRU hit!
            self.assertTrue(torch.equal(k1, k2))
            self.assertTrue(torch.equal(v1, v2))

            # Clone isolation: mutating returned masks cannot poison cached entry
            k2.fill_(False)
            v2.fill_(False)
            k3, v3 = prov.compute_keep_mask(vid, (3, 2, 2), cfg, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
            self.assertEqual(spy_scores.call_count, 1)
            self.assertTrue(torch.equal(k1, k3))
            self.assertTrue(torch.equal(v1, v3))

            # Config change -> miss
            cfg_alt = qfcs.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.25)
            prov.compute_keep_mask(vid, (3, 2, 2), cfg_alt, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
            self.assertEqual(spy_scores.call_count, 2)

            # In-place 1-pixel mutation in MIDDLE frame at exact same data_ptr -> MUST MISS!
            ptr_before = vid.data_ptr()
            d_before = qfcs._compute_pixels_content_digest(vid)
            vid[4, 32, 32, 1] += 0.25
            self.assertEqual(vid.data_ptr(), ptr_before)
            d_after = qfcs._compute_pixels_content_digest(vid)
            self.assertNotEqual(d_before, d_after)
            prov.compute_keep_mask(vid, (3, 2, 2), cfg, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
            self.assertEqual(spy_scores.call_count, 3)

        # 2) Non-contiguous RGBA view t[..., :3] & bfloat16: bounded slices & CPU/mocked-CUDA digest parity
        rgba = torch.rand((12, 64, 64, 4), dtype=torch.float32)
        rgb_view = rgba[..., :3]
        self.assertFalse(rgb_view.is_contiguous())

        # Both <= direct threshold and > direct threshold (chunked parallel CRC32 + blake2b)
        for slice_cap, direct_cap in (
            (qfcs._SLICE_BUDGET_BYTES, qfcs._DIGEST_DIRECT_MAX_BYTES),
            (64 * 1024, 128 * 1024),
            (32 * 1024, 64 * 1024),
        ):
            with (
                mock.patch.object(qfcs, "_SLICE_BUDGET_BYTES", slice_cap),
                mock.patch.object(qfcs, "_DIGEST_DIRECT_MAX_BYTES", direct_cap),
                mock.patch.object(torch.cuda, "empty_cache") as spy_ec,
            ):
                slices = list(qfcs._iter_bounded_tensor_slices(rgb_view, slice_cap))
                self.assertGreaterEqual(len(slices), 1)
                for sl in slices:
                    self.assertLessEqual(int(sl.numel()) * int(sl.element_size()), slice_cap)

                d_view_cpu = qfcs._digest_torch_tensor(rgb_view, force_device_copy=False)
                d_contig_cpu = qfcs._digest_torch_tensor(rgb_view.contiguous(), force_device_copy=False)
                d_view_cuda = qfcs._digest_torch_tensor(rgb_view, force_device_copy=True)
                d_contig_cuda = qfcs._digest_torch_tensor(rgb_view.contiguous(), force_device_copy=True)
                d_np = qfcs._digest_ndarray(rgb_view.contiguous().numpy())

                self.assertEqual(d_view_cpu, d_contig_cpu)
                self.assertEqual(d_view_cpu, d_view_cuda)
                self.assertEqual(d_view_cpu, d_contig_cuda)
                self.assertEqual(d_view_cpu, d_np)
                # Non-contiguous CUDA-copy path must invoke empty_cache() in finally
                self.assertGreaterEqual(spy_ec.call_count, 1)

                # Mid-frame 1-pixel mutation in chunked CRC32+blake2b path changes digest
                rgba_mut = rgba.clone()
                rgba_mut[6, 31, 31, 0] += 0.125
                d_mut = qfcs._digest_torch_tensor(rgba_mut[..., :3], force_device_copy=False)
                self.assertNotEqual(d_view_cpu, d_mut)

        # bfloat16 non-contiguous RGBA view hashes cleanly without crash
        bf16_rgba = rgba.to(dtype=torch.bfloat16)
        bf16_view = bf16_rgba[..., :3]
        self.assertFalse(bf16_view.is_contiguous())
        d_bf_a = qfcs._digest_torch_tensor(bf16_view, force_device_copy=False)
        d_bf_b = qfcs._digest_torch_tensor(bf16_view, force_device_copy=True)
        self.assertEqual(d_bf_a, d_bf_b)
        bf16_rgba[5, 10, 10, 2] = bf16_rgba[5, 10, 10, 2] + 1.0
        self.assertNotEqual(d_bf_a, qfcs._digest_torch_tensor(bf16_view, force_device_copy=False))

        # Single frame larger than slice_cap (e.g. 4K-like frame > cap) recursively slices along rows
        with mock.patch.object(qfcs, "_SLICE_BUDGET_BYTES", 8 * 1024):
            wide = torch.rand((2, 64, 64, 3), dtype=torch.float32)  # 48 KiB per frame > 8 KiB
            sub_slices = list(qfcs._iter_bounded_tensor_slices(wide, 8 * 1024))
            self.assertGreater(len(sub_slices), 2)
            for sl in sub_slices:
                self.assertLessEqual(int(sl.numel()) * int(sl.element_size()), 8 * 1024)
            self.assertEqual(
                qfcs._digest_torch_tensor(wide, force_device_copy=False),
                qfcs._digest_torch_tensor(wide, force_device_copy=True),
            )

        # Real > 64 MiB unmocked tensor exercising default >64 MiB parallel CRC32 + blake2b path
        big_u8 = torch.zeros((68, 1024, 1024, 1), dtype=torch.uint8)  # 68 MiB > 64 MiB
        big_u8[0, 0, 0, 0] = 7
        big_u8[67, 1023, 1023, 0] = 9
        d_big_cpu = qfcs._digest_torch_tensor(big_u8, force_device_copy=False)
        d_big_cuda = qfcs._digest_torch_tensor(big_u8, force_device_copy=True)
        self.assertEqual(d_big_cpu, d_big_cuda)
        big_u8[34, 512, 512, 0] = 1
        self.assertNotEqual(d_big_cpu, qfcs._digest_torch_tensor(big_u8, force_device_copy=False))
        del big_u8

        # 3) 16-entry LRU eviction policy (MRU refresh keeps entry 0, evicts entry 1)
        qfcs._clear_cond_select_cache()
        cfg_thr = qfcs.ConditionSelectConfig(enabled=True, mode="threshold")
        imgs = [torch.full((1, 32, 32, 3), float(i + 1) / 30.0, dtype=torch.float32) for i in range(17)]
        for i in range(16):
            prov.compute_keep_mask(imgs[i], (1, 1, 1), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
        self.assertEqual(len(qfcs._COND_SELECT_MASK_CACHE), qfcs._COND_SELECT_CACHE_MAX_ENTRIES)

        with mock.patch.object(prov, "compute_token_scores", wraps=prov.compute_token_scores) as spy_lru:
            # Touch entry 0 -> moves to MRU
            prov.compute_keep_mask(imgs[0], (1, 1, 1), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
            self.assertEqual(spy_lru.call_count, 0)
            # Insert entry 16 -> evicts entry 1 (LRU), retains entry 0
            prov.compute_keep_mask(imgs[16], (1, 1, 1), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
            self.assertEqual(spy_lru.call_count, 1)
            self.assertEqual(len(qfcs._COND_SELECT_MASK_CACHE), 16)
            # Entry 0 still hits
            prov.compute_keep_mask(imgs[0], (1, 1, 1), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
            self.assertEqual(spy_lru.call_count, 1)
            # Entry 1 was evicted -> misses
            prov.compute_keep_mask(imgs[1], (1, 1, 1), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
            self.assertEqual(spy_lru.call_count, 2)

        # 4) Zero strong reference to input pixels (weakref GC to None) for both image & video
        qfcs._clear_cond_select_cache()
        ephemeral_vid = torch.rand((3, 32, 32, 3), dtype=torch.float32)
        wref_vid = weakref.ref(ephemeral_vid)
        prov.compute_keep_mask(ephemeral_vid, (2, 1, 1), cfg_thr, temporal_grid=None)
        del ephemeral_vid
        ephemeral_img = torch.rand((1, 32, 32, 3), dtype=torch.float32)
        wref_img = weakref.ref(ephemeral_img)
        prov.compute_keep_mask(ephemeral_img, (1, 1, 1), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
        del ephemeral_img
        gc.collect()
        self.assertIsNone(wref_vid())
        self.assertIsNone(wref_img())

        # 5) Concurrent thread-safety of LRU cache
        qfcs._clear_cond_select_cache()
        shared_img = _make_moving_clip(1, 64, 64)
        errs: list[BaseException] = []
        results: list[torch.Tensor] = []
        lock = threading.Lock()

        def _worker() -> None:
            try:
                km, _ = prov.compute_keep_mask(shared_img, (1, 2, 2), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
                with lock:
                    results.append(km)
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errs.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errs, [])
        self.assertEqual(len(results), 8)
        for r in results[1:]:
            self.assertTrue(torch.equal(results[0], r))

    # ------------------------------------------------------------------
    # U23: Mutation arms (identity/sampling shortcuts & direct non-contiguous view)
    # ------------------------------------------------------------------

    def test_u23_mutation_anti_stale_and_non_contiguous(self) -> None:
        # Mutation 1: (id, data_ptr) or first/last-frame sampling would miss middle-frame edit
        vid = torch.zeros((9, 32, 32, 3), dtype=torch.float32)
        key_id_before = (id(vid), vid.data_ptr(), float(vid[0].sum()), float(vid[-1].sum()))
        dig_before = qfcs._compute_pixels_content_digest(vid)
        vid[4, 15, 15, 2] = 0.5
        key_id_after = (id(vid), vid.data_ptr(), float(vid[0].sum()), float(vid[-1].sum()))
        dig_after = qfcs._compute_pixels_content_digest(vid)
        self.assertEqual(key_id_before, key_id_after)
        self.assertNotEqual(dig_before, dig_after)

        # Mutation 2: raw .view(-1).view(torch.uint8) on non-contiguous RGBA slice or
        # raw .view(torch.uint8) on non-unit-stride channel-first slice crashes with RuntimeError
        rgba = torch.rand((2, 16, 16, 4), dtype=torch.float32)
        rgb_view = rgba[..., :3]
        self.assertFalse(rgb_view.is_contiguous())
        with self.assertRaises(RuntimeError):
            _ = rgb_view.view(-1).view(torch.uint8)
        nchw_view = rgb_view.permute(0, 3, 1, 2)
        with self.assertRaises(RuntimeError):
            _ = nchw_view.view(torch.uint8)
        # Our bounded slice digest handles both non-contiguous views cleanly
        self.assertEqual(len(qfcs._digest_torch_tensor(rgb_view)), 32)
        self.assertEqual(len(qfcs._digest_torch_tensor(nchw_view)), 32)

    # ------------------------------------------------------------------
    # U24: CodecOPSD OFF (enabled=False) true 0-overhead bypass & zero strong ref
    # ------------------------------------------------------------------

    def test_u24_codecopsd_off_zero_overhead_bypass(self) -> None:
        # Load qf_cond_select under a minimal stub package so QuantFuncConditionSelect.apply()
        # resolves `from . import qf_modelpatcher` without requiring ComfyUI on host.
        pkg_name = "_qf_u24_stub_pkg"
        stub_pkg = types.ModuleType(pkg_name)
        stub_pkg.__path__ = [str(ROOT)]
        stub_mp = types.ModuleType(f"{pkg_name}.qf_modelpatcher")
        stub_mp.rebuild_of = lambda _m: None
        stub_mp.lora_stack_of = lambda _m: []
        stub_mp_pkg = types.ModuleType(f"{pkg_name}.qf_internal.model_patchers")
        stub_mp_pkg.__path__ = []
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.qf_cond_select", str(ROOT / "qf_cond_select.py"))
        pkg_qfcs = importlib.util.module_from_spec(spec)
        with mock.patch.dict(
            sys.modules,
            {
                pkg_name: stub_pkg,
                f"{pkg_name}.qf_modelpatcher": stub_mp,
                f"{pkg_name}.qf_internal.model_patchers": stub_mp_pkg,
                f"{pkg_name}.qf_internal.model_patchers._facade_ns": stub_mp,
                f"{pkg_name}.qf_cond_select": pkg_qfcs,
            },
        ):
            spec.loader.exec_module(pkg_qfcs)
            node = pkg_qfcs.QuantFuncConditionSelect()
            patcher = _StubPatcher()

            big_px = torch.rand((8, 64, 64, 3), dtype=torch.float32)
            big_msk = torch.ones((8, 64, 64), dtype=torch.float32)
            ref_px = weakref.ref(big_px)
            ref_msk = weakref.ref(big_msk)

            (off_patcher,) = node.apply(
                patcher,
                enabled=False,
                provider="native_mb",
                reference_pixels=big_px,
                custom_keep_mask=big_msk,
            )
            att = off_patcher.model_options["transformer_options"]["qf_cond_select"]
            self.assertFalse(att.config.enabled)
            self.assertIsNone(att.reference_pixels)
            self.assertIsNone(att.custom_keep_mask)

            # Big input tensors MUST be GC-reclaimed immediately (zero strong reference retained!)
            del big_px, big_msk
            gc.collect()
            self.assertIsNone(ref_px())
            self.assertIsNone(ref_msk())

            # Positive OFF bypass: 0 native_mb calls, 0 digest calls, 0 LRU reads/writes, 0 VRAM
            probe_px = torch.rand((4, 32, 32, 3), dtype=torch.float32)
            prov = pkg_qfcs.NativeMacroblockProvider()
            pkg_qfcs._clear_cond_select_cache()

            with (
                mock.patch.object(pkg_qfcs.NativeMacroblockProvider, "compute_token_scores") as spy_scores,
                mock.patch.object(pkg_qfcs, "_compute_pixels_content_digest") as spy_digest,
                mock.patch.object(pkg_qfcs, "_cond_select_cache_get") as spy_get,
                mock.patch.object(pkg_qfcs, "_cond_select_cache_put") as spy_put,
                mock.patch.object(pkg_qfcs, "_to_numpy_array") as spy_np,
            ):
                conds = [{"kind": "video", "latent_dims": [1, 24, 2, 16, 16]}]
                self.assertEqual(pkg_qfcs.build_av_cond_select_plan(att, conds, patch_hw=(2, 2)), (None, None))
                self.assertNotIn("keep_mask_b64", conds[0])

                ref_lats = [torch.zeros((1, 16, 8, 8))]
                self.assertEqual(pkg_qfcs.build_step_ref_session_opts(att, ref_lats), {})

                km_entry, vlm_entry = pkg_qfcs._compute_entry_mask(
                    att, (2, 4, 4), probe_px, None, temporal_grid=pkg_qfcs.MINIMAX_H3_TEMPORAL_GRID
                )
                self.assertTrue(bool(km_entry.all().item()))
                self.assertIsNone(vlm_entry)

                cfg_off_vlm = pkg_qfcs.ConditionSelectConfig(enabled=False, select_vlm_vision=True)
                km_prov, vlm_prov = prov.compute_keep_mask(probe_px, (2, 4, 4), cfg_off_vlm)
                self.assertTrue(bool(km_prov.all().item()))
                self.assertIsNotNone(vlm_prov)
                self.assertTrue(bool(vlm_prov.all().item()))

                self.assertEqual(spy_scores.call_count, 0)
                self.assertEqual(spy_digest.call_count, 0)
                self.assertEqual(spy_get.call_count, 0)
                self.assertEqual(spy_put.call_count, 0)
                self.assertEqual(spy_np.call_count, 0)
                self.assertEqual(len(pkg_qfcs._COND_SELECT_MASK_CACHE), 0)

            # Mutation check: retaining reference_pixels on CondSelectAttachment prevents GC
            leaked = torch.rand((4, 32, 32, 3), dtype=torch.float32)
            ref_leaked = weakref.ref(leaked)
            bad_att = pkg_qfcs.CondSelectAttachment(
                config=pkg_qfcs.ConditionSelectConfig(enabled=False),
                reference_pixels=leaked,
            )
            del leaked
            gc.collect()
            self.assertIsNotNone(ref_leaked())
            del bad_att
            gc.collect()
            self.assertIsNone(ref_leaked())

    def test_u24b_cold_dct8_torch_cpu_no_reentrant_lock_deadlock(self) -> None:
        """Calling _dct8_matrix_torch_cpu() on cold caches must not self-deadlock on _DCT_8X8_LOCK,
        must preserve singleton identity under concurrent cold contention, must isolate torch memory
        from _DCT_8X8_NP via copy(), and must fail if _dct8_matrix() is moved inside _DCT_8X8_LOCK."""
        import threading

        prev_np = qfcs._DCT_8X8_NP
        prev_t = qfcs._DCT_8X8_TORCH_CPU
        try:
            # 1) Cold 8-thread Barrier race: exercises both outer `None` check, inner `None` -> create,
            #    and inner `not None` (False branch at qf_cond_select.py:741) double-checked return.
            qfcs._DCT_8X8_NP = None
            qfcs._DCT_8X8_TORCH_CPU = None
            num_threads = 8
            barrier = threading.Barrier(num_threads)
            results: list[Any] = [None] * num_threads
            errs: list[BaseException] = []
            err_lock = threading.Lock()

            def _race_worker(idx: int) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    results[idx] = qfcs._dct8_matrix_torch_cpu()
                except BaseException as exc:  # noqa: BLE001
                    with err_lock:
                        errs.append(exc)

            threads = [threading.Thread(target=_race_worker, args=(i,), daemon=True) for i in range(num_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            self.assertFalse(any(t.is_alive() for t in threads), "_dct8_matrix_torch_cpu deadlocked under cold race!")
            self.assertEqual(errs, [])
            self.assertIsNotNone(qfcs._DCT_8X8_NP)
            self.assertIsNotNone(qfcs._DCT_8X8_TORCH_CPU)

            singleton = results[0]
            self.assertIsNotNone(singleton)
            self.assertEqual(tuple(singleton.shape), (8, 8))
            self.assertEqual(singleton.dtype, torch.float32)
            for idx, r in enumerate(results):
                self.assertIs(r, singleton, f"thread {idx} did not receive the same singleton tensor")
            self.assertTrue(
                np.allclose(singleton.cpu().numpy(), qfcs._DCT_8X8_NP, atol=1e-6),
                "cold _DCT_8X8_TORCH_CPU values diverged from _DCT_8X8_NP",
            )

            # 2) Memory isolation check: mat_np.copy() ensures torch tensor does not alias _DCT_8X8_NP storage.
            self.assertNotEqual(
                singleton.data_ptr(),
                int(qfcs._DCT_8X8_NP.ctypes.data),
                "_DCT_8X8_TORCH_CPU must not share memory with _DCT_8X8_NP",
            )
            orig_val = float(singleton[0, 0].item())
            np_backup = float(qfcs._DCT_8X8_NP[0, 0])
            try:
                qfcs._DCT_8X8_NP[0, 0] = -999.0
                self.assertAlmostEqual(float(singleton[0, 0].item()), orig_val, places=6)
            finally:
                qfcs._DCT_8X8_NP[0, 0] = np_backup

            # 3) Mutation arm: reproduce the exact pre-fix defect using the real _DCT_8X8_LOCK and
            #    real _dct8_matrix() on cold cache (acquiring _DCT_8X8_LOCK before _dct8_matrix()).
            qfcs._DCT_8X8_NP = None
            qfcs._DCT_8X8_TORCH_CPU = None
            mut_entered = threading.Event()
            mut_errs: list[BaseException] = []

            def _mutant_reverted_call() -> None:
                qfcs._DCT_8X8_LOCK.acquire()
                mut_entered.set()
                try:
                    qfcs._dct8_matrix()
                except BaseException as exc:  # noqa: BLE001
                    mut_errs.append(exc)
                finally:
                    try:
                        qfcs._DCT_8X8_LOCK.release()
                    except RuntimeError:
                        pass

            t_mut = threading.Thread(target=_mutant_reverted_call, daemon=True)
            t_mut.start()
            self.assertTrue(mut_entered.wait(timeout=2.0), "mutant thread failed to acquire _DCT_8X8_LOCK")
            t_mut.join(timeout=0.25)
            try:
                self.assertTrue(
                    t_mut.is_alive(),
                    "Expected reverted _DCT_8X8_LOCK -> _dct8_matrix() call order to self-deadlock",
                )
            finally:
                # Release outer lock so the blocked _dct8_matrix() unblocks and finishes cleanly.
                try:
                    qfcs._DCT_8X8_LOCK.release()
                except RuntimeError:
                    pass
                t_mut.join(timeout=2.0)
            self.assertFalse(t_mut.is_alive(), "mutant thread did not terminate after lock release")
            self.assertEqual(mut_errs, [])
        finally:
            qfcs._DCT_8X8_NP = prev_np
            qfcs._DCT_8X8_TORCH_CPU = prev_t


if __name__ == "__main__":
    unittest.main()
