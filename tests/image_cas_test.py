#!/usr/bin/env python3
"""Unit, transparent VAEDecode hook, GPU-offload/OOM-fallback, negative, degraded-import,
and mutation tests for qf_image_cas.py.

100% CPU-only (mocked CUDA device for offload/OOM arms), zero SKIP.

Run:
  CUDA_VISIBLE_DEVICES="" COMFY_ROOT=/path/to/ComfyUI python3 tests/image_cas_test.py -v
"""

from contextlib import contextmanager
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest import mock
import weakref

import torch

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TESTS_DIR.parent
MODULE_PATH = PLUGIN_ROOT / "qf_image_cas.py"
INIT_PATH = PLUGIN_ROOT / "__init__.py"

sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(TESTS_DIR))
import _banned_terms as bt  # noqa: E402
import qf_image_cas as cas_mod  # noqa: E402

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
        import comfy.ldm.minimax.audio_vae as minimax_audio_vae
        import comfy.ldm.minimax.vae as minimax_vae
        import comfy.model_management as mm
        import nodes
    finally:
        sys.argv = saved_argv

    raw_vae_decode = nodes.VAEDecode.decode
    raw_vae_decode_tiled = nodes.VAEDecodeTiled.decode

    pkg_name = "qf_image_cas_plugin_under_test"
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
        "minimax_vae": minimax_vae,
        "minimax_audio_vae": minimax_audio_vae,
        "raw_vae_decode": raw_vae_decode,
        "raw_vae_decode_tiled": raw_vae_decode_tiled,
    }
    return _COMFY_ENV_CACHE


@contextmanager
def _clean_vae_hooks(env, mod):
    """Temporarily restore raw ComfyUI VAEDecode/VAEDecodeTiled methods for isolated hook tests."""
    nodes = env["nodes"]
    prev_dec = nodes.VAEDecode.decode
    prev_tiled = nodes.VAEDecodeTiled.decode
    prev_state = (mod._installed, mod._ORIG_VAE_DECODE, mod._ORIG_VAE_DECODE_TILED)
    nodes.VAEDecode.decode = env["raw_vae_decode"]
    nodes.VAEDecodeTiled.decode = env["raw_vae_decode_tiled"]
    mod._installed = False
    mod._ORIG_VAE_DECODE = None
    mod._ORIG_VAE_DECODE_TILED = None
    try:
        yield nodes
    finally:
        try:
            mod.uninstall()
        except Exception:
            pass
        nodes.VAEDecode.decode = prev_dec
        nodes.VAEDecodeTiled.decode = prev_tiled
        mod._installed, mod._ORIG_VAE_DECODE, mod._ORIG_VAE_DECODE_TILED = prev_state


def _make_edge_image(b=2, h=16, w=16):
    edge = torch.full((b, h, w, 3), 0.3, dtype=torch.float32)
    edge[:, :, w // 2 :, :] = 0.7
    return edge


def _make_h3_vae_stub(env, out_img, *, oom_fallback_to_tiled=False, fresh_copy=False):
    class _H3VideoStub(env["minimax_vae"].MiniMaxH3VideoVAE):
        pass

    first_stage = object.__new__(_H3VideoStub)

    class _VAEWrapper:
        def __init__(self):
            self.first_stage_model = first_stage
            self.decode_calls = 0
            self.decode_tiled_calls = 0
            self.last_returned = None

        def temporal_compression_decode(self):
            return 4

        def spacial_compression_decode(self):
            return 16

        def decode(self, latent):
            self.decode_calls += 1
            if oom_fallback_to_tiled:
                return self.decode_tiled(latent)
            ret = out_img.clone() if fresh_copy else out_img
            self.last_returned = ret
            return ret

        def decode_tiled(self, latent, **kwargs):
            self.decode_tiled_calls += 1
            ret = out_img.clone() if fresh_copy else out_img
            self.last_returned = ret
            return ret

    return _VAEWrapper()


def _make_other_vae_stub(out_img, first_stage=None, *, fresh_copy=False):
    class _OtherVAEWrapper:
        def __init__(self):
            self.first_stage_model = first_stage
            self.last_returned = None

        def temporal_compression_decode(self):
            return 4

        def spacial_compression_decode(self):
            return 16

        def decode(self, latent):
            ret = out_img.clone() if fresh_copy else out_img
            self.last_returned = ret
            return ret

        def decode_tiled(self, latent, **kwargs):
            ret = out_img.clone() if fresh_copy else out_img
            self.last_returned = ret
            return ret

    return _OtherVAEWrapper()


def _laplacian_var(img_bhwc):
    x = img_bhwc.to(torch.float32).permute(0, 3, 1, 2)
    lap = -4.0 * x[:, :, 1:-1, 1:-1] + x[:, :, :-2, 1:-1] + x[:, :, 2:, 1:-1] + x[:, :, 1:-1, :-2] + x[:, :, 1:-1, 2:]
    return float(lap.var().item())


class TestImageCASCore(unittest.TestCase):
    def test_shapes_dtypes_noncontiguous_zero_copy_and_range(self):
        self.assertEqual(cas_mod.CAS_CHUNK_FRAMES, 2)
        self.assertEqual(cas_mod.CAS_STRENGTH_DEFAULT, 0.12)
        self.assertAlmostEqual(cas_mod._CAS_LUMA_R + cas_mod._CAS_LUMA_G + cas_mod._CAS_LUMA_B, 1.0, places=6)
        self.assertEqual(cas_mod._CAS_CORING_LO, 0.02)
        self.assertEqual(cas_mod._CAS_CORING_HI, 0.08)

        for shape in ((1, 1, 1, 3), (1, 1, 7, 3), (1, 7, 1, 3), (1, 16, 24, 3), (17, 12, 16, 3), (32, 8, 8, 3)):
            for dt in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(shape=shape, dtype=dt):
                    img = torch.rand(shape, dtype=dt)
                    out = cas_mod.apply_image_cas(img, strength=0.25)
                    self.assertEqual((out.device, out.dtype, tuple(out.shape)), (img.device, dt, shape))
                    self.assertGreaterEqual(float(out.min().item()), 0.0)
                    self.assertLessEqual(float(out.max().item()), 1.0)
                    self.assertFalse(out.is_inference())
                    out_copy = out.clone()
                    out_copy.add_(0.0)

        # Non-contiguous tensor
        nc = torch.rand(4, 20, 16, 3).transpose(1, 2)
        self.assertFalse(nc.is_contiguous())
        out_nc = cas_mod.apply_image_cas(nc, strength=0.25)
        self.assertEqual((out_nc.device, out_nc.dtype, tuple(out_nc.shape)), (nc.device, nc.dtype, tuple(nc.shape)))

        # Zero-copy bypass when strength == 0.0
        src = torch.rand(3, 8, 8, 3)
        bypass = cas_mod.apply_image_cas(src, strength=0.0)
        self.assertIs(bypass, src)

        # Out-of-[0, 1] finite inputs get clamped to [0.0, 1.0] on output without mutating caller's tensor
        over = torch.full((2, 8, 8, 3), 1.5)
        over[:, :, 4:, :] = -0.3
        over_orig = over.clone()
        out_over = cas_mod.apply_image_cas(over, strength=0.5)
        self.assertGreaterEqual(float(out_over.min().item()), 0.0)
        self.assertLessEqual(float(out_over.max().item()), 1.0)
        self.assertTrue(torch.equal(over, over_orig))

    def test_chunked_finiteness_validation_bounds_batch_size(self):
        img7 = torch.rand(7, 8, 8, 3, dtype=torch.float16)
        orig_isfinite = torch.isfinite
        orig_aminmax = torch.aminmax
        for s in (0.25, 0.0):
            seen_b = []

            def spy_isfinite(t, *args, **kwargs):
                if t.ndim >= 4:
                    seen_b.append(int(t.shape[0]))
                return orig_isfinite(t, *args, **kwargs)

            def spy_aminmax(t, *args, **kwargs):
                seen_b.append(int(t.shape[0]))
                return orig_aminmax(t, *args, **kwargs)

            with self.subTest(strength=s):
                with (
                    mock.patch.object(torch, "isfinite", new=spy_isfinite),
                    mock.patch.object(torch, "aminmax", new=spy_aminmax),
                ):
                    out = cas_mod.apply_image_cas(img7, strength=s, chunk_frames=2)
                self.assertEqual(tuple(out.shape), (7, 8, 8, 3))
                self.assertTrue(seen_b, "finiteness scan was never called")
                self.assertLessEqual(max(seen_b), 2, f"finiteness scan saw batch > chunk_frames: {seen_b}")
                self.assertEqual(sum(seen_b), 7, f"finiteness scan did not check all frames: {seen_b}")

        seen_direct = []

        def spy_aminmax_direct(t, *args, **kwargs):
            seen_direct.append(int(t.shape[0]))
            return orig_aminmax(t, *args, **kwargs)

        with mock.patch.object(torch, "aminmax", new=spy_aminmax_direct):
            cas_mod.validate_cas_images(img7, chunk_frames=3)
        self.assertEqual(seen_direct, [3, 3, 1])

    def test_constant_invariance_anti_ringing_mid_contrast_and_chunk_parity(self):
        for val in (0.0, 0.5, 1.0):
            img = torch.full((2, 16, 16, 3), val, dtype=torch.float32)
            out = cas_mod.apply_image_cas(img, strength=1.0)
            max_diff = float((out - img).abs().max().item())
            self.assertLess(max_diff, 1e-6, f"constant {val} drifted by {max_diff}")

        # 0/1 high-contrast checkerboard -> anti-ringing forces amp == 0 => max_diff == 0.0
        yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
        checker = ((yy + xx) % 2).to(torch.float32).unsqueeze(0).unsqueeze(-1).expand(2, 16, 16, 3).contiguous()
        out_chk = cas_mod.apply_image_cas(checker, strength=1.0)
        self.assertEqual(float((out_chk - checker).abs().max().item()), 0.0)

        # Flat-region low-contrast micro-noise (contrast = 0.01 < _CAS_CORING_LO = 0.02) -> exact zero delta!
        flat_skin = torch.full((2, 16, 16, 3), 0.50, dtype=torch.float32)
        flat_skin[:, :, 8:, :] = 0.51
        out_flat = cas_mod.apply_image_cas(flat_skin, strength=1.0)
        self.assertEqual(float((out_flat - flat_skin).abs().max().item()), 0.0)

        # Intermediate coring contrast (0.05 = midpoint between 0.02 and 0.08 -> smoothstep gate == 0.5)
        mid_c = torch.full((1, 16, 16, 3), 0.50, dtype=torch.float32)
        mid_c[:, :, 8:, :] = 0.55
        out_mid_c = cas_mod.apply_image_cas(mid_c, strength=1.0)
        amp_mid = (0.45 / 0.55) ** 0.5
        w_mid = -0.125 * amp_mid
        cas_y_l = (0.50 + w_mid * (0.50 + 0.50 + 0.50 + 0.55)) / (1.0 + 4.0 * w_mid)
        exp_mid_l = 0.50 + 0.5 * (cas_y_l - 0.50)
        self.assertAlmostEqual(float(out_mid_c[0, 8, 7, 0].item()), exp_mid_l, delta=1e-5)

        # Chroma conservation AND exact Rec.709 luminance analytic match on colored edge!
        colored = torch.empty((1, 16, 16, 3), dtype=torch.float32)
        colored[:, :, :8, 0] = 0.65
        colored[:, :, :8, 1] = 0.45
        colored[:, :, :8, 2] = 0.35
        colored[:, :, 8:, 0] = 0.25
        colored[:, :, 8:, 1] = 0.18
        colored[:, :, 8:, 2] = 0.14
        out_col = cas_mod.apply_image_cas(colored, strength=0.5)
        self.assertGreater(float((out_col - colored).abs().max().item()), 1e-3)
        rg_in = colored[..., 0] - colored[..., 1]
        rg_out = out_col[..., 0] - out_col[..., 1]
        gb_in = colored[..., 1] - colored[..., 2]
        gb_out = out_col[..., 1] - out_col[..., 2]
        self.assertLess(float((rg_out - rg_in).abs().max().item()), 1e-5)
        self.assertLess(float((gb_out - gb_in).abs().max().item()), 1e-5)
        y_l = 0.2126 * 0.65 + 0.7152 * 0.45 + 0.0722 * 0.35
        y_r = 0.2126 * 0.25 + 0.7152 * 0.18 + 0.0722 * 0.14
        amp_col = (min(y_r, 1.0 - y_l) / y_l) ** 0.5
        w_col = -0.125 * amp_col
        cas_y_col_l = (y_l + w_col * (3.0 * y_l + y_r)) / (1.0 + 4.0 * w_col)
        exp_col_l_r = 0.65 + 0.5 * (cas_y_col_l - y_l)
        self.assertAlmostEqual(float(out_col[0, 8, 7, 0].item()), exp_col_l_r, delta=1e-5)

        # Mid-contrast edge (0.3 / 0.7) -> Laplacian variance strictly increases, exact analytic CAS match, & linear blend
        edge = _make_edge_image()
        out_025 = cas_mod.apply_image_cas(edge, strength=0.25)
        out_100 = cas_mod.apply_image_cas(edge, strength=1.0)
        v_in = _laplacian_var(edge)
        v_025 = _laplacian_var(out_025)
        v_100 = _laplacian_var(out_100)
        self.assertGreater(v_025, v_in)
        self.assertGreater(v_100, v_025)
        amp_ref = (0.3 / 0.7) ** 0.5
        w_ref = -0.125 * amp_ref
        exp_left_edge = (0.3 + w_ref * (0.3 + 0.3 + 0.3 + 0.7)) / (1.0 + 4.0 * w_ref)
        exp_right_edge = (0.7 + w_ref * (0.7 + 0.7 + 0.3 + 0.7)) / (1.0 + 4.0 * w_ref)
        self.assertAlmostEqual(float(out_100[0, 8, 7, 0].item()), exp_left_edge, delta=1e-5)
        self.assertAlmostEqual(float(out_100[0, 8, 8, 0].item()), exp_right_edge, delta=1e-5)
        expected_025 = (0.75 * edge + 0.25 * out_100).clamp(0.0, 1.0)
        self.assertLess(float((out_025 - expected_025).abs().max().item()), 1e-6)

        # Exact chunk parity: chunk_frames=2 (default) and chunk_frames=4 vs unchunked chunk_frames=100
        batch17 = torch.rand(17, 16, 20, 3, dtype=torch.float32)
        ref_full = cas_mod.apply_image_cas(batch17, strength=cas_mod.CAS_STRENGTH_DEFAULT, chunk_frames=100)
        got_c2 = cas_mod.apply_image_cas(batch17, strength=cas_mod.CAS_STRENGTH_DEFAULT, chunk_frames=cas_mod.CAS_CHUNK_FRAMES)
        got_c4 = cas_mod.apply_image_cas(batch17, strength=cas_mod.CAS_STRENGTH_DEFAULT, chunk_frames=4)
        self.assertEqual(float((got_c2 - ref_full).abs().max().item()), 0.0)
        self.assertEqual(float((got_c4 - ref_full).abs().max().item()), 0.0)

    def test_inplace_contiguous_planar_default_and_unsafe_fallbacks(self):
        # Positive 1: in_place=True on contiguous [B, H, W, 3] reuses buffer (zero empty_like), 0-ULP parity
        src_c = torch.rand(5, 16, 16, 3, dtype=torch.float32)
        ref_c = cas_mod.apply_image_cas(src_c, strength=0.25, chunk_frames=2, in_place=False)
        buf_c = src_c.clone()
        ptr_c = buf_c.data_ptr()
        with mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")):
            out_c = cas_mod.apply_image_cas(buf_c, strength=0.25, chunk_frames=2, in_place=True)
        self.assertIs(out_c, buf_c)
        self.assertEqual(out_c.data_ptr(), ptr_c)
        self.assertTrue(torch.equal(out_c, ref_c))

        # Positive 2: in_place=True on ComfyUI planar movedim(1,-1).reshape(T,H,W,3) non-contiguous view
        raw_5d = torch.rand(1, 3, 5, 16, 16, dtype=torch.float32)
        planar_ref_in = raw_5d.clone().movedim(1, -1).reshape(5, 16, 16, 3)
        planar_in = raw_5d.movedim(1, -1).reshape(5, 16, 16, 3)
        self.assertFalse(planar_in.is_contiguous())
        self.assertEqual(planar_in.stride(), (16 * 16, 16, 1, 5 * 16 * 16))
        ref_p = cas_mod.apply_image_cas(planar_ref_in, strength=0.25, chunk_frames=2, in_place=False)
        ptr_p = planar_in.data_ptr()
        with mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")):
            out_p = cas_mod.apply_image_cas(planar_in, strength=0.25, chunk_frames=2, in_place=True)
        self.assertIs(out_p, planar_in)
        self.assertEqual(out_p.data_ptr(), ptr_p)
        self.assertTrue(torch.equal(out_p, ref_p))

        # Single-frame planar view (T=1 has equal dim-0 and dim-3 strides) is still safe because size-1 dims are ignored
        planar_t1 = torch.rand(1, 3, 1, 16, 16, dtype=torch.float32).movedim(1, -1).reshape(1, 16, 16, 3)
        ref_t1 = cas_mod.apply_image_cas(planar_t1.clone(), strength=0.25, in_place=False)
        with mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")):
            out_t1 = cas_mod.apply_image_cas(planar_t1, strength=0.25, in_place=True)
        self.assertIs(out_t1, planar_t1)
        self.assertTrue(torch.equal(out_t1, ref_t1))

        # Positive 3: default in_place=False allocates fresh buffer and leaves input untouched
        imm = _make_edge_image(b=3, h=12, w=12)
        imm_snap = imm.clone()
        out_def = cas_mod.apply_image_cas(imm, strength=0.25)
        self.assertIsNot(out_def, imm)
        self.assertNotEqual(out_def.data_ptr(), imm.data_ptr())
        self.assertTrue(torch.equal(imm, imm_snap))

        # Negative 2a: expanded zero-stride tensor falls back to fresh allocation without corrupting broadcast source
        exp_src = _make_edge_image(b=1, h=12, w=12)
        exp_snap = exp_src.clone()
        exp_view = exp_src.expand(4, 12, 12, 3)
        ref_exp = cas_mod.apply_image_cas(exp_view, strength=0.25, in_place=False)
        out_exp = cas_mod.apply_image_cas(exp_view, strength=0.25, in_place=True)
        self.assertIsNot(out_exp, exp_view)
        self.assertTrue(torch.equal(exp_src, exp_snap))
        self.assertTrue(torch.equal(out_exp, ref_exp))

        # Negative 2b: overlapping as_strided view falls back to fresh allocation without corrupting base
        ov_base = torch.rand(10, 12, 12, 3, dtype=torch.float32)
        ov_snap = ov_base.clone()
        ov_view = ov_base.as_strided((4, 12, 12, 3), (12, 36, 3, 1))
        self.assertFalse(cas_mod._is_safe_inplace_target(ov_view))
        ref_ov = cas_mod.apply_image_cas(ov_view, strength=0.25, in_place=False)
        out_ov = cas_mod.apply_image_cas(ov_view, strength=0.25, in_place=True)
        self.assertIsNot(out_ov, ov_view)
        self.assertTrue(torch.equal(ov_base, ov_snap))
        self.assertTrue(torch.equal(out_ov, ref_ov))

        # Negative 2c: requires_grad=True falls back to fresh allocation without autograd error
        grad_in = _make_edge_image(b=2, h=12, w=12).requires_grad_(True)
        grad_snap = grad_in.detach().clone()
        ref_grad = cas_mod.apply_image_cas(grad_in.detach(), strength=0.25, in_place=False)
        out_grad = cas_mod.apply_image_cas(grad_in, strength=0.25, in_place=True)
        self.assertIsNot(out_grad, grad_in)
        self.assertTrue(torch.equal(grad_in.detach(), grad_snap))
        self.assertTrue(torch.equal(out_grad, ref_grad))

        # Negative 2d: inference tensor passed outside inference_mode falls back cleanly without RuntimeError;
        # inside torch.inference_mode() (ComfyUI execution.py runtime) it takes the in-place zero-copy path.
        with torch.inference_mode():
            inf_t = _make_edge_image(b=2, h=12, w=12)
        ref_inf = cas_mod.apply_image_cas(inf_t.clone(), strength=0.25, in_place=False)
        out_inf = cas_mod.apply_image_cas(inf_t, strength=0.25, in_place=True)
        self.assertIsNot(out_inf, inf_t)
        self.assertTrue(torch.equal(out_inf, ref_inf))
        with torch.inference_mode():
            inf_planar = torch.rand(1, 3, 4, 12, 12, dtype=torch.float32).movedim(1, -1).reshape(4, 12, 12, 3)
            ref_inf_p = cas_mod.apply_image_cas(inf_planar.clone(), strength=0.25, in_place=False)
            with mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")):
                out_inf_p = cas_mod.apply_image_cas(inf_planar, strength=0.25, in_place=True)
            self.assertIs(out_inf_p, inf_planar)
            self.assertTrue(torch.equal(out_inf_p, ref_inf_p))

    def test_inplace_oom_halving_and_nan_rejection(self):
        env = _get_comfy_env()
        mm = env["mm"]
        img8 = _make_edge_image(b=8, h=12, w=12)
        ref8 = cas_mod.apply_image_cas(img8, strength=0.25, chunk_frames=2, in_place=False)
        buf8 = img8.clone()
        ptr8 = buf8.data_ptr()
        fake_cuda = types.SimpleNamespace(type="cuda")
        orig_chunk = cas_mod._cas_chunk
        attempts = []

        def oom_above_2(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None):
            attempts.append(int(chunk.shape[0]))
            if compute_dev is fake_cuda and int(chunk.shape[0]) > 2:
                raise mm.OOM_EXCEPTION("CUDA OOM")
            actual_dev = torch.device("cpu") if compute_dev is fake_cuda else compute_dev
            return orig_chunk(chunk, s, actual_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=dst)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)),
            mock.patch.object(mm, "soft_empty_cache"),
            mock.patch.object(cas_mod, "_cas_chunk", side_effect=oom_above_2),
            mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")),
        ):
            out8 = cas_mod.apply_image_cas(buf8, strength=0.25, chunk_frames=None, in_place=True)
        self.assertEqual(attempts, [8, 4, 2, 2, 2, 2])
        self.assertIs(out8, buf8)
        self.assertEqual(out8.data_ptr(), ptr8)
        self.assertTrue(torch.equal(out8, ref8))

        # NaN/Inf in later chunk still raises ValueError strictly under in_place=True
        for nonfin in (float("nan"), float("inf")):
            bad = _make_edge_image(b=4, h=8, w=8)
            bad[3, 2, 2, 1] = nonfin
            with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                cas_mod.apply_image_cas(bad, strength=0.25, chunk_frames=2, in_place=True)


class TestImageCASGpuOffloadAndOOM(unittest.TestCase):
    def test_compute_device_resolution_gpu_offload_and_oom_cpu_fallback(self):
        env = _get_comfy_env()
        mm = env["mm"]
        img_cpu = _make_edge_image(b=5, h=12, w=12)
        ref_cpu = cas_mod.apply_image_cas(img_cpu, strength=0.25, chunk_frames=2)

        # 1. _resolve_cas_compute_device: CPU input + CUDA Comfy -> CUDA; CPU Comfy -> CPU;
        #    non-CPU input on cuda:1 must preserve cuda:1 even when Comfy reports cuda:0
        fake_cuda = types.SimpleNamespace(type="cuda")
        cuda0 = torch.device("cuda:0")
        cuda1 = torch.device("cuda:1")
        with mock.patch.object(mm, "get_torch_device", return_value=fake_cuda):
            self.assertIs(cas_mod._resolve_cas_compute_device(img_cpu), fake_cuda)
        with mock.patch.object(mm, "get_torch_device", return_value=torch.device("cpu")):
            self.assertEqual(cas_mod._resolve_cas_compute_device(img_cpu), torch.device("cpu"))
        fake_cuda1_tensor = types.SimpleNamespace(device=cuda1)
        with mock.patch.object(mm, "get_torch_device", return_value=cuda0):
            self.assertEqual(cas_mod._resolve_cas_compute_device(fake_cuda1_tensor), cuda1)

        # 2. GPU chunk offload executes every chunk on mocked CUDA device and returns exact CPU (device, dtype, shape)
        orig_chunk = cas_mod._cas_chunk
        seen_devs = []

        def fake_gpu_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None):
            seen_devs.append(getattr(compute_dev, "type", "cpu"))
            actual_dev = torch.device("cpu") if compute_dev is fake_cuda else compute_dev
            return orig_chunk(chunk, s, actual_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=dst)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(cas_mod, "_cas_chunk", side_effect=fake_gpu_chunk),
        ):
            out_gpu = cas_mod.apply_image_cas(img_cpu, strength=0.25, chunk_frames=2)
        self.assertEqual(seen_devs, ["cuda", "cuda", "cuda"])
        self.assertEqual((out_gpu.device, out_gpu.dtype, tuple(out_gpu.shape)), (img_cpu.device, img_cpu.dtype, tuple(img_cpu.shape)))
        self.assertEqual(float((out_gpu - ref_cpu).abs().max().item()), 0.0)

        # 3. CUDA OOM (both mm.OOM_EXCEPTION and RuntimeError("CUDA out of memory")) triggers soft_empty_cache
        #    AFTER exiting `except` (sys.exc_info()[2] is None & OOM frame locals released) and falls back to CPU
        class _FrameLocalSentinel:
            pass

        for oom_tag, make_oom_exc in (
            ("mm_oom_exception", lambda: mm.OOM_EXCEPTION("CUDA OOM")),
            ("runtime_oom_str", lambda: RuntimeError("CUDA out of memory while allocating chunk")),
        ):
            with self.subTest(oom=oom_tag):
                chunk_devs = []
                soft_empty_calls = []
                tb_at_empty = []
                sentinel_alive_at_empty = []
                sentinel_holder = [None]

                def oom_on_second_gpu_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None, factory=make_oom_exc):
                    dtype_tag = getattr(compute_dev, "type", "cpu")
                    chunk_devs.append(dtype_tag)
                    if compute_dev is fake_cuda and len(chunk_devs) == 2:
                        local_buf = _FrameLocalSentinel()
                        sentinel_holder[0] = weakref.ref(local_buf)
                        raise factory()
                    actual_dev = torch.device("cpu") if compute_dev is fake_cuda else compute_dev
                    return orig_chunk(chunk, s, actual_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=dst)

                def spy_soft_empty():
                    soft_empty_calls.append(1)
                    tb_at_empty.append(sys.exc_info()[2])
                    sentinel_alive_at_empty.append(sentinel_holder[0] is not None and sentinel_holder[0]() is not None)

                with (
                    mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
                    mock.patch.object(mm, "soft_empty_cache", side_effect=spy_soft_empty),
                    mock.patch.object(cas_mod, "_cas_chunk", side_effect=oom_on_second_gpu_chunk),
                ):
                    out_fb = cas_mod.apply_image_cas(img_cpu, strength=0.25, chunk_frames=2)
                # Chunk 0: cuda -> ok; Chunk 1: cuda -> OOM -> exit except -> soft_empty_cache -> retry cpu; Chunk 2: stays cpu
                self.assertEqual(chunk_devs, ["cuda", "cuda", "cpu", "cpu"])
                self.assertEqual(len(soft_empty_calls), 1)
                self.assertEqual(tb_at_empty, [None], "soft_empty_cache must run AFTER exiting except block")
                self.assertEqual(sentinel_alive_at_empty, [False], "OOM frame locals must be freed before soft_empty_cache")
                self.assertEqual((out_fb.device, out_fb.dtype, tuple(out_fb.shape)), (img_cpu.device, img_cpu.dtype, tuple(img_cpu.shape)))
                self.assertEqual(float((out_fb - ref_cpu).abs().max().item()), 0.0)

        # 4. Non-OOM GPU error must NEVER trigger CPU retry or soft_empty_cache (conditional on compute_dev so non-tautological!)
        non_oom_devs = []
        non_oom_empty = []

        def non_oom_gpu_only(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None):
            dev_type = getattr(compute_dev, "type", "cpu")
            non_oom_devs.append(dev_type)
            if dev_type != "cpu":
                raise RuntimeError("illegal memory access")
            return orig_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=dst)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: non_oom_empty.append(1)),
            mock.patch.object(cas_mod, "_cas_chunk", side_effect=non_oom_gpu_only),
        ):
            with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                cas_mod.apply_image_cas(img_cpu, strength=0.25, chunk_frames=2)
        self.assertEqual(non_oom_devs, ["cuda"])
        self.assertEqual(len(non_oom_empty), 0)

        # 5. CPU-side OOM must NOT retry or call soft_empty_cache (raises on call 1, succeeds if retried on call 2)
        cpu_oom_calls = []
        cpu_oom_empty = []

        def cpu_oom_first_call_only(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None):
            cpu_oom_calls.append(getattr(compute_dev, "type", "cpu"))
            if len(cpu_oom_calls) == 1:
                raise RuntimeError("out of memory")
            return orig_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=dst)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=torch.device("cpu")),
            mock.patch.object(mm, "soft_empty_cache", side_effect=lambda: cpu_oom_empty.append(1)),
            mock.patch.object(cas_mod, "_cas_chunk", side_effect=cpu_oom_first_call_only),
        ):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                cas_mod.apply_image_cas(img_cpu, strength=0.25, chunk_frames=2)
        self.assertEqual(cpu_oom_calls, ["cpu"])
        self.assertEqual(len(cpu_oom_empty), 0)

    def test_adaptive_batch_and_single_sync(self):
        env = _get_comfy_env()
        mm = env["mm"]
        fake_cuda = types.SimpleNamespace(type="cuda")

        # 1. Adaptive planner math on 121-frame 720p FP16 at 12 GiB free -> 2 batches (112 + 9),
        #    low-VRAM floor -> 1, CPU compute_dev -> CAS_CHUNK_FRAMES without querying free VRAM.
        meta_720p = torch.empty((121, 720, 1280, 3), dtype=torch.float16, device="meta")
        with mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)):
            planned_720p = cas_mod._plan_cas_chunk_frames(meta_720p, fake_cuda)
        self.assertEqual(planned_720p, 112)
        self.assertEqual((121 + planned_720p - 1) // planned_720p, 2)
        with mock.patch.object(mm, "get_free_memory", return_value=128 * (1 << 20)):
            self.assertEqual(cas_mod._plan_cas_chunk_frames(meta_720p, fake_cuda), 1)
        cpu_free_queries = []
        with mock.patch.object(mm, "get_free_memory", side_effect=lambda d: (cpu_free_queries.append(d), 0)[1]):
            self.assertEqual(cas_mod._plan_cas_chunk_frames(meta_720p, torch.device("cpu")), cas_mod.CAS_CHUNK_FRAMES)
        self.assertEqual(cpu_free_queries, [], "CPU compute_dev must not query free VRAM")
        # 1b. get_free_memory failure falls back cleanly to CAS_CHUNK_FRAMES without crashing CAS
        with mock.patch.object(mm, "get_free_memory", side_effect=RuntimeError("nvml query failed")):
            self.assertEqual(cas_mod._plan_cas_chunk_frames(meta_720p, fake_cuda), cas_mod.CAS_CHUNK_FRAMES)

        # 2. End-to-end 121-frame adaptive CAS through REAL _cas_chunk with simulated CUDA compute device:
        #    <= 2 batches, strictly 1 .item() sync across all chunks, parity <= 1e-5 vs chunk_frames=2.
        img121 = torch.rand((121, 12, 16, 3), dtype=torch.float16)
        ref121 = cas_mod.apply_image_cas(img121, strength=0.25, chunk_frames=2)
        per_frame_b = 12 * 16 * (cas_mod._CAS_WORK_FP32_CHANNELS * 4 + 3 * img121.element_size() * 2)
        free_for_80 = cas_mod._CAS_VRAM_HEADROOM_MIN_BYTES + int(80 * per_frame_b / cas_mod._CAS_VRAM_BUDGET_FRAC)

        orig_to = torch.Tensor.to
        orig_isfinite = torch.isfinite
        orig_item = torch.Tensor.item
        seen_batches = []
        item_calls = []

        def sim_to(self_t, *args, **kwargs):
            dev_arg = kwargs.get("device") if "device" in kwargs else (args[0] if args else None)
            if dev_arg is fake_cuda:
                if "device" in kwargs:
                    kwargs = dict(kwargs, device=torch.device("cpu"))
                else:
                    args = (torch.device("cpu"),) + args[1:]
            return orig_to(self_t, *args, **kwargs)

        def spy_isfinite(t, *args, **kwargs):
            seen_batches.append(int(t.shape[0]))
            return orig_isfinite(t, *args, **kwargs)

        def spy_item(self_t):
            item_calls.append(tuple(self_t.shape))
            return orig_item(self_t)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", return_value=free_for_80),
            mock.patch.object(torch.Tensor, "to", sim_to),
            mock.patch.object(torch, "isfinite", new=spy_isfinite),
            mock.patch.object(torch.Tensor, "item", spy_item),
        ):
            out121 = cas_mod.apply_image_cas(img121, strength=0.25, chunk_frames=None)
        self.assertEqual(seen_batches, [80, 41])
        self.assertLessEqual(len(seen_batches), 2)
        self.assertEqual(len(item_calls), 1)
        self.assertLessEqual(float((out121 - ref121).abs().max().item()), 1e-5)

        # Also verify 12 GiB free batches all 121 frames into 1 batch with 1 .item() sync
        seen_batches.clear()
        item_calls.clear()
        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)),
            mock.patch.object(torch.Tensor, "to", sim_to),
            mock.patch.object(torch, "isfinite", new=spy_isfinite),
            mock.patch.object(torch.Tensor, "item", spy_item),
        ):
            out121_full = cas_mod.apply_image_cas(img121, strength=0.25, chunk_frames=None)
        self.assertEqual(seen_batches, [121])
        self.assertEqual(len(item_calls), 1)
        self.assertLessEqual(float((out121_full - ref121).abs().max().item()), 1e-5)

        # 3. Last-frame NaN/Inf on deferred GPU path MUST fail-closed with ValueError (M16 oracle)
        for nonfin in (float("nan"), float("inf")):
            img_bad = img121.clone()
            img_bad[-1, 3, 4, 1] = nonfin
            with (
                mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
                mock.patch.object(mm, "get_free_memory", return_value=free_for_80),
                mock.patch.object(torch.Tensor, "to", sim_to),
            ):
                with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                    cas_mod.apply_image_cas(img_bad, strength=0.25, chunk_frames=None)

        # Direct standalone _cas_chunk call (deferred inactive) still raises immediately on GPU compute_dev
        with mock.patch.object(torch.Tensor, "to", sim_to):
            with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                cas_mod._cas_chunk(
                    img121[:1].masked_fill(torch.ones((1, 12, 16, 3), dtype=torch.bool), float("nan")),
                    0.25, fake_cuda, img121.device, img121.dtype, torch, torch.nn.functional,
                )

    def test_adaptive_oom_halving_to_one_then_cpu(self):
        env = _get_comfy_env()
        mm = env["mm"]
        img8 = _make_edge_image(b=8, h=12, w=12)
        ref8 = cas_mod.apply_image_cas(img8, strength=0.25, chunk_frames=2)
        fake_cuda = types.SimpleNamespace(type="cuda")
        orig_chunk = cas_mod._cas_chunk

        class _FrameLocalSentinel:
            pass

        # 1. Adaptive OOM halves 8 -> 4 -> 2 and succeeds on CUDA without CPU fallback
        attempts = []
        empty_calls = []
        tb_at_empty = []
        alive_at_empty = []
        holder = [None]

        def oom_above_2(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None):
            dev_tag = getattr(compute_dev, "type", "cpu")
            attempts.append((int(chunk.shape[0]), dev_tag))
            if compute_dev is fake_cuda and int(chunk.shape[0]) > 2:
                buf = _FrameLocalSentinel()
                holder[0] = weakref.ref(buf)
                raise mm.OOM_EXCEPTION("CUDA OOM on large batch")
            actual_dev = torch.device("cpu") if compute_dev is fake_cuda else compute_dev
            return orig_chunk(chunk, s, actual_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=dst)

        def spy_empty():
            empty_calls.append(1)
            tb_at_empty.append(sys.exc_info()[2])
            alive_at_empty.append(holder[0] is not None and holder[0]() is not None)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)),
            mock.patch.object(mm, "soft_empty_cache", side_effect=spy_empty),
            mock.patch.object(cas_mod, "_cas_chunk", side_effect=oom_above_2),
        ):
            out_halved = cas_mod.apply_image_cas(img8, strength=0.25, chunk_frames=None)
        self.assertEqual(attempts, [(8, "cuda"), (4, "cuda"), (2, "cuda"), (2, "cuda"), (2, "cuda"), (2, "cuda")])
        self.assertEqual(len(empty_calls), 2)
        self.assertEqual(tb_at_empty, [None, None])
        self.assertEqual(alive_at_empty, [False, False])
        self.assertEqual(float((out_halved - ref8).abs().max().item()), 0.0)

        # 2. Persistent CUDA OOM halves 8 -> 4 -> 2 -> 1 and ONLY falls back to CPU once cur_chunk == 1 OOMs
        attempts.clear()
        empty_calls.clear()
        tb_at_empty.clear()
        alive_at_empty.clear()
        holder[0] = None

        def oom_all_cuda(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=None):
            dev_tag = getattr(compute_dev, "type", "cpu")
            attempts.append((int(chunk.shape[0]), dev_tag))
            if compute_dev is fake_cuda:
                buf = _FrameLocalSentinel()
                holder[0] = weakref.ref(buf)
                raise RuntimeError("CUDA out of memory")
            return orig_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch_mod, F_mod, dst=dst)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)),
            mock.patch.object(mm, "soft_empty_cache", side_effect=spy_empty),
            mock.patch.object(cas_mod, "_cas_chunk", side_effect=oom_all_cuda),
        ):
            out_cpu_fb = cas_mod.apply_image_cas(img8, strength=0.25, chunk_frames=None)
        self.assertEqual(
            attempts,
            [(8, "cuda"), (4, "cuda"), (2, "cuda"), (1, "cuda")] + [(1, "cpu")] * 8,
        )
        self.assertEqual(len(empty_calls), 4)
        self.assertEqual(tb_at_empty, [None] * 4)
        self.assertEqual(alive_at_empty, [False] * 4)
        self.assertEqual(float((out_cpu_fb - ref8).abs().max().item()), 0.0)

        # 3. adaptive=False with explicit chunk_frames=4 (> CAS_CHUNK_FRAMES) halves 4 -> 2, then falls back to CPU
        img4 = img8[:4]
        ref4 = ref8[:4]
        attempts.clear()
        empty_calls.clear()
        tb_at_empty.clear()
        alive_at_empty.clear()
        holder[0] = None
        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "soft_empty_cache", side_effect=spy_empty),
            mock.patch.object(cas_mod, "_cas_chunk", side_effect=oom_all_cuda),
        ):
            out_explicit_halve = cas_mod.apply_image_cas(img4, strength=0.25, chunk_frames=4)
        self.assertEqual(attempts, [(4, "cuda"), (2, "cuda"), (2, "cpu"), (2, "cpu")])
        self.assertEqual(len(empty_calls), 2)
        self.assertEqual(tb_at_empty, [None, None])
        self.assertEqual(alive_at_empty, [False, False])
        self.assertEqual(float((out_explicit_halve - ref4).abs().max().item()), 0.0)

    def test_validate_none_strength0_cpu_vs_cuda(self):
        env = _get_comfy_env()
        mm = env["mm"]
        img5 = torch.rand((5, 8, 8, 3), dtype=torch.float16)
        orig_isfinite = torch.isfinite
        orig_item = torch.Tensor.item

        # 1. CPU input with chunk_frames=None & strength=0.0: 0 calls to get_free_memory even when Comfy compute device is CUDA
        #    and uses single-pass torch.aminmax (0 full-tensor bool mask allocation, ~22x faster on 4.5 GB video).
        fake_cuda = types.SimpleNamespace(type="cuda")
        seen_cpu_aminmax = []
        cpu_free_queries = []
        cpu_items = []
        orig_aminmax = torch.aminmax

        def spy_aminmax(t, *args, **kwargs):
            seen_cpu_aminmax.append(int(t.shape[0]))
            return orig_aminmax(t, *args, **kwargs)

        def spy_item_cpu(self_t):
            cpu_items.append(1)
            return orig_item(self_t)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", side_effect=lambda d: (cpu_free_queries.append(d), 1 << 30)[1]),
            mock.patch.object(torch, "aminmax", new=spy_aminmax),
            mock.patch.object(torch.Tensor, "item", spy_item_cpu),
        ):
            cas_mod.validate_cas_images(img5, chunk_frames=None)
            out0 = cas_mod.apply_image_cas(img5, strength=0.0, chunk_frames=None)
        self.assertEqual(cpu_free_queries, [], "CPU validate_cas_images must not query GPU free memory")
        self.assertEqual(cpu_items, [], "CPU validate_cas_images must not take CUDA .item() deferred sync path")
        self.assertIs(out0, img5)
        self.assertEqual(seen_cpu_aminmax, [5, 5])
        # Verify NaN/+Inf/-Inf detection on CPU aminmax path across fp32/fp16/bf16
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                bad_cpu = torch.zeros((2, 4, 4, 3), dtype=dt)
                bad_cpu[1, 2, 3, 1] = bad_val
                with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                    cas_mod.validate_cas_images(bad_cpu, chunk_frames=None)

        # 2. CUDA input with chunk_frames=None & strength=0.0: adaptive chunking + strictly 1 .item() sync + NaN guard
        per_frame_w2 = 8 * 8 * (2 * 4 + 3 * img5.element_size() * 2)
        free_for_3 = cas_mod._CAS_VRAM_HEADROOM_MIN_BYTES + int(3 * per_frame_w2 / cas_mod._CAS_VRAM_BUDGET_FRAC)

        seen_cuda = []
        cuda_items = []
        free_queries = []

        def spy_isfinite_cuda(t, *args, **kwargs):
            seen_cuda.append(int(t.shape[0]))
            return orig_isfinite(t, *args, **kwargs)

        def spy_item_cuda(self_t):
            cuda_items.append(1)
            return orig_item(self_t)

        with (
            mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", side_effect=lambda d: (free_queries.append(d), free_for_3)[1]),
            mock.patch.object(torch, "isfinite", new=spy_isfinite_cuda),
            mock.patch.object(torch.Tensor, "item", spy_item_cuda),
        ):
            out0_cuda = cas_mod.apply_image_cas(img5, strength=0.0, chunk_frames=None)
        self.assertIs(out0_cuda, img5)
        self.assertEqual(free_queries, [fake_cuda])
        self.assertEqual(seen_cuda, [3, 2])
        self.assertEqual(len(cuda_items), 1)

        img5_nan = img5.clone()
        img5_nan[-1, 2, 3, 1] = float("nan")
        with (
            mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", return_value=free_for_3),
        ):
            with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                cas_mod.validate_cas_images(img5_nan, chunk_frames=None)

    def test_cpu_staging_cap_and_d2h_subsliced_copy(self):
        env = _get_comfy_env()
        mm = env["mm"]
        fake_cuda = types.SimpleNamespace(type="cuda")
        cpu_dev = torch.device("cpu")

        # Positive 1: High free VRAM + CPU video tensor is capped by _CAS_CPU_STAGE_MAX_BYTES (32 MiB),
        # while an identical CUDA-resident tensor keeps full VRAM-planned batching.
        def _fake_tensor_meta(shape, dev, elem_bytes):
            return types.SimpleNamespace(shape=shape, device=dev, element_size=lambda b=elem_bytes: b)

        cpu_480p = _fake_tensor_meta((124, 480, 768, 3), cpu_dev, 4)
        cuda_480p = _fake_tensor_meta((124, 480, 768, 3), fake_cuda, 4)
        cpu_768p = _fake_tensor_meta((124, 768, 1280, 3), cpu_dev, 4)
        cpu_1080p = _fake_tensor_meta((124, 1080, 1920, 3), cpu_dev, 4)
        cpu_4k = _fake_tensor_meta((124, 2160, 3840, 3), cpu_dev, 4)
        with mock.patch.object(mm, "get_free_memory", return_value=8 * (1 << 30)):
            cap_cpu_480p = cas_mod._plan_cas_chunk_frames(cpu_480p, fake_cuda)
            cap_cuda_480p = cas_mod._plan_cas_chunk_frames(cuda_480p, fake_cuda)
        frame_bytes_480p = 480 * 768 * 3 * 4
        expected_cpu_480p = cas_mod._CAS_CPU_STAGE_MAX_BYTES // frame_bytes_480p
        self.assertEqual(cap_cpu_480p, expected_cpu_480p)
        self.assertLess(cap_cpu_480p, 124)
        self.assertLessEqual(cap_cpu_480p * frame_bytes_480p, cas_mod._CAS_CPU_STAGE_MAX_BYTES)
        self.assertEqual(cap_cuda_480p, 124)

        with mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)):
            self.assertEqual(
                cas_mod._plan_cas_chunk_frames(cpu_768p, fake_cuda),
                max(1, cas_mod._CAS_CPU_STAGE_MAX_BYTES // (768 * 1280 * 3 * 4)),
            )
            self.assertEqual(
                cas_mod._plan_cas_chunk_frames(cpu_1080p, fake_cuda),
                max(1, cas_mod._CAS_CPU_STAGE_MAX_BYTES // (1080 * 1920 * 3 * 4)),
            )
            self.assertEqual(cas_mod._plan_cas_chunk_frames(cpu_4k, fake_cuda), 1)

        # Positive 2: in_place=True on planar non-contiguous CPU video with simulated GPU compute
        # and explicit large chunk_frames=10 writes back in <= stage_budget sub-slices via dst[i:j].copy_
        # without ever allocating a full-chunk x.to(device=cpu) buffer or torch.empty_like.
        orig_to = torch.Tensor.to
        orig_copy = torch.Tensor.copy_

        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                raw_5d = torch.rand(1, 3, 10, 64, 64, dtype=dtype)
                planar_ref_in = raw_5d.clone().movedim(1, -1).reshape(10, 64, 64, 3)
                planar_in = raw_5d.movedim(1, -1).reshape(10, 64, 64, 3)
                self.assertFalse(planar_in.is_contiguous())
                with mock.patch.object(mm, "get_torch_device", return_value=cpu_dev):
                    ref_out = cas_mod.apply_image_cas(planar_ref_in, strength=0.25, chunk_frames=2, in_place=False)

                frame_bytes = 64 * 64 * 3 * planar_in.element_size()
                stage_budget = 3 * frame_bytes
                d2h_to_calls = []
                copy_slices = []
                copy_bytes = []

                def sim_to(self_t, *args, **kwargs):
                    dev_arg = kwargs.get("device") if "device" in kwargs else (args[0] if args else None)
                    if dev_arg is fake_cuda:
                        if "device" in kwargs:
                            kwargs = dict(kwargs, device=cpu_dev)
                        else:
                            args = (cpu_dev,) + args[1:]
                    elif isinstance(dev_arg, torch.device) and dev_arg.type == "cpu":
                        d2h_to_calls.append(tuple(self_t.shape))
                    return orig_to(self_t, *args, **kwargs)

                def spy_copy(self_t, src, *args, **kwargs):
                    copy_slices.append(int(src.shape[0]))
                    copy_bytes.append(int(src.numel()) * int(self_t.element_size()))
                    return orig_copy(self_t, src, *args, **kwargs)

                ptr_in = planar_in.data_ptr()
                with (
                    mock.patch.object(cas_mod, "_CAS_CPU_STAGE_MAX_BYTES", stage_budget),
                    mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
                    mock.patch.object(torch.Tensor, "to", sim_to),
                    mock.patch.object(torch.Tensor, "copy_", spy_copy),
                    mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")),
                ):
                    out_p = cas_mod.apply_image_cas(planar_in, strength=0.25, chunk_frames=10, in_place=True)

                self.assertIs(out_p, planar_in)
                self.assertEqual(out_p.data_ptr(), ptr_in)
                self.assertEqual(d2h_to_calls, [], "dst write-back must not allocate full-chunk x.to(device=cpu)")
                self.assertEqual(copy_slices, [3, 3, 3, 1])
                self.assertTrue(all(b <= stage_budget for b in copy_bytes))
                self.assertTrue(torch.equal(out_p, ref_out))

        # CPU->CPU direct dst.copy_ path (no sub-slicing split, zero full res .to(device=cpu))
        cpu_buf = _make_edge_image(b=6, h=16, w=16)
        with mock.patch.object(mm, "get_torch_device", return_value=cpu_dev):
            cpu_ref = cas_mod.apply_image_cas(cpu_buf.clone(), strength=0.25, chunk_frames=6, in_place=False)
        cpu_copy_slices = []

        def spy_cpu_copy(self_t, src, *args, **kwargs):
            cpu_copy_slices.append(int(src.shape[0]))
            return orig_copy(self_t, src, *args, **kwargs)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=cpu_dev),
            mock.patch.object(torch.Tensor, "copy_", spy_cpu_copy),
            mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")),
        ):
            out_cpu = cas_mod.apply_image_cas(cpu_buf, strength=0.25, chunk_frames=6, in_place=True)
        self.assertIs(out_cpu, cpu_buf)
        self.assertEqual(cpu_copy_slices, [6])
        self.assertTrue(torch.equal(out_cpu, cpu_ref))

        # Backward-compat direct _cas_chunk(..., dst=None) still returns sharpened tensor
        direct_out = cas_mod._cas_chunk(
            cpu_ref[:2], 0.25, cpu_dev, cpu_dev, torch.float32, torch, torch.nn.functional,
        )
        self.assertIsInstance(direct_out, torch.Tensor)
        self.assertEqual(tuple(direct_out.shape), (2, 16, 16, 3))

        # Negative: OOM halving before dst write leaves out intact + NaN/Inf still raises on dst write-back path
        oom_src = _make_edge_image(b=8, h=12, w=12)
        oom_ref = cas_mod.apply_image_cas(oom_src.clone(), strength=0.25, chunk_frames=2, in_place=False)
        oom_buf = oom_src.clone()
        oom_attempts = []

        def sim_to_oom_above_2(self_t, *args, **kwargs):
            dev_arg = kwargs.get("device") if "device" in kwargs else (args[0] if args else None)
            if dev_arg is fake_cuda:
                oom_attempts.append(int(self_t.shape[0]))
                if int(self_t.shape[0]) > 2:
                    raise mm.OOM_EXCEPTION("CUDA OOM during H2D")
                if "device" in kwargs:
                    kwargs = dict(kwargs, device=cpu_dev)
                else:
                    args = (cpu_dev,) + args[1:]
            return orig_to(self_t, *args, **kwargs)

        with (
            mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
            mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)),
            mock.patch.object(mm, "soft_empty_cache"),
            mock.patch.object(torch.Tensor, "to", sim_to_oom_above_2),
            mock.patch.object(torch, "empty_like", side_effect=AssertionError("empty_like must not be called")),
        ):
            oom_out = cas_mod.apply_image_cas(oom_buf, strength=0.25, chunk_frames=None, in_place=True)
        self.assertEqual(oom_attempts, [8, 4, 2, 2, 2, 2])
        self.assertIs(oom_out, oom_buf)
        self.assertTrue(torch.equal(oom_out, oom_ref))

        for nonfin in (float("nan"), float("inf")):
            bad_d2h = _make_edge_image(b=4, h=8, w=8)
            bad_d2h[-1, 2, 3, 0] = nonfin

            def sim_to_ok(self_t, *args, **kwargs):
                dev_arg = kwargs.get("device") if "device" in kwargs else (args[0] if args else None)
                if dev_arg is fake_cuda:
                    if "device" in kwargs:
                        kwargs = dict(kwargs, device=cpu_dev)
                    else:
                        args = (cpu_dev,) + args[1:]
                return orig_to(self_t, *args, **kwargs)

            with (
                mock.patch.object(mm, "get_torch_device", return_value=fake_cuda),
                mock.patch.object(mm, "get_free_memory", return_value=12 * (1 << 30)),
                mock.patch.object(torch.Tensor, "to", sim_to_ok),
            ):
                with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                    cas_mod.apply_image_cas(bad_d2h, strength=0.25, chunk_frames=None, in_place=True)


class TestImageCASTransparentHook(unittest.TestCase):
    def test_no_comfy_node_exposed_plugin_auto_installs_hook_and_hygiene(self):
        env = _get_comfy_env()
        plugin = env["plugin"]
        nodes = env["nodes"]

        self.assertNotIn("QuantFuncImageCAS", plugin.NODE_CLASS_MAPPINGS)
        self.assertNotIn("QuantFuncImageCAS", plugin.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertFalse(hasattr(cas_mod, "QuantFuncImageCAS"))
        self.assertTrue(getattr(nodes.VAEDecode.decode, "_qf_h3_cas_wrapped", False))
        self.assertTrue(getattr(nodes.VAEDecodeTiled.decode, "_qf_h3_cas_wrapped", False))

        # Banned terms hygiene on module & test file
        for p in (MODULE_PATH, Path(__file__).resolve()):
            txt = p.read_text(encoding="utf-8")
            self.assertEqual(bt.term_hits(txt) + bt.mode_id_hits(txt), [], f"banned term in {p.name}")

    def test_install_idempotency_signature_and_uninstall_restore(self):
        env = _get_comfy_env()
        edge = _make_edge_image()
        single_ref = cas_mod.apply_image_cas(edge, strength=cas_mod.CAS_STRENGTH_DEFAULT)
        double_ref = cas_mod.apply_image_cas(single_ref, strength=cas_mod.CAS_STRENGTH_DEFAULT)
        self.assertGreater(float((double_ref - single_ref).abs().max().item()), 1e-3)

        h3_vae = _make_h3_vae_stub(env, edge, fresh_copy=True)
        h3_vae_raw = _make_h3_vae_stub(env, edge)
        samples = {"samples": torch.zeros(1, 24, 1, 2, 2)}

        with _clean_vae_hooks(env, cas_mod) as nodes:
            raw_dec = nodes.VAEDecode.decode
            raw_tiled = nodes.VAEDecodeTiled.decode
            raw_dec_sig = inspect.signature(raw_dec)
            raw_tiled_sig = inspect.signature(raw_tiled)

            # Idempotent repeated install must NEVER double-wrap or double-apply CAS
            cas_mod.install()
            cas_mod.install()
            self.assertEqual(inspect.signature(nodes.VAEDecode.decode), raw_dec_sig)
            self.assertEqual(inspect.signature(nodes.VAEDecodeTiled.decode), raw_tiled_sig)

            # Positional call and keyword-arg call (as ComfyUI execution.py invokes) both apply CAS exactly once in place
            with mock.patch.object(torch, "empty_like", side_effect=AssertionError("hook must sharpen in place")):
                (out_pos,) = nodes.VAEDecode().decode(h3_vae, samples)
                pos_buf = h3_vae.last_returned
                (out_kw,) = nodes.VAEDecode().decode(vae=h3_vae, samples=samples)
                kw_buf = h3_vae.last_returned
            self.assertIs(out_pos, pos_buf)
            self.assertEqual(out_pos.data_ptr(), pos_buf.data_ptr())
            self.assertIs(out_kw, kw_buf)
            self.assertEqual(out_kw.data_ptr(), kw_buf.data_ptr())
            for out in (out_pos, out_kw):
                self.assertLess(float((out - single_ref).abs().max().item()), 1e-6)
                self.assertGreater(float((out - double_ref).abs().max().item()), 1e-3)
                self.assertGreater(float((out - edge).abs().max().item()), 1e-3)

            # uninstall() restores exact original methods cleanly
            cas_mod.uninstall()
            self.assertIs(nodes.VAEDecode.decode, raw_dec)
            self.assertIs(nodes.VAEDecodeTiled.decode, raw_tiled)
            (out_raw,) = nodes.VAEDecode().decode(h3_vae_raw, samples)
            self.assertIs(out_raw, edge)

    def test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once(self):
        env = _get_comfy_env()
        edge = _make_edge_image()
        single_ref = cas_mod.apply_image_cas(edge, strength=cas_mod.CAS_STRENGTH_DEFAULT)
        samples = {"samples": torch.zeros(1, 24, 1, 2, 2)}

        class _AudioVAEStub(env["minimax_audio_vae"].MiniMaxH3AudioVAE):
            pass

        audio_first_stage = object.__new__(_AudioVAEStub)
        h3_vae = _make_h3_vae_stub(env, edge, fresh_copy=True)
        h3_oom_vae = _make_h3_vae_stub(env, edge, oom_fallback_to_tiled=True, fresh_copy=True)
        non_h3_vaes = (
            ("dummy_obj", _make_other_vae_stub(edge, first_stage=object())),
            ("none_first_stage", _make_other_vae_stub(edge, first_stage=None)),
            ("h3_audio_vae", _make_other_vae_stub(edge, first_stage=audio_first_stage)),
        )

        with _clean_vae_hooks(env, cas_mod) as nodes:
            cas_mod.install()

            # 1. VAEDecodeTiled on MiniMaxH3VideoVAE applies exact single CAS in place (reuses decoded buffer)
            with mock.patch.object(torch, "empty_like", side_effect=AssertionError("hook must sharpen in place")):
                (out_tiled,) = nodes.VAEDecodeTiled().decode(h3_vae, samples, tile_size=512)
            self.assertIs(out_tiled, h3_vae.last_returned)
            self.assertLess(float((out_tiled - single_ref).abs().max().item()), 1e-6)
            self.assertGreater(float((out_tiled - edge).abs().max().item()), 1e-3)

            # 2. Non-H3 VAEs return exact original tensor object byte-unchanged on BOTH VAEDecode & VAEDecodeTiled
            edge_snap = edge.clone()
            for tag, other_vae in non_h3_vaes:
                with self.subTest(non_h3=tag):
                    (out_d,) = nodes.VAEDecode().decode(other_vae, samples)
                    (out_t,) = nodes.VAEDecodeTiled().decode(other_vae, samples, tile_size=512)
                    self.assertIs(out_d, edge)
                    self.assertIs(out_t, edge)
                    self.assertTrue(torch.equal(edge, edge_snap))

            # 3. Internal VAE.decode -> decode_tiled OOM fallback applies CAS EXACTLY ONCE
            with mock.patch.object(cas_mod, "apply_image_cas", wraps=cas_mod.apply_image_cas) as cas_spy:
                (out_oom,) = nodes.VAEDecode().decode(h3_oom_vae, samples)
            self.assertEqual(h3_oom_vae.decode_calls, 1)
            self.assertEqual(h3_oom_vae.decode_tiled_calls, 1)
            self.assertEqual(cas_spy.call_count, 1)
            self.assertLess(float((out_oom - single_ref).abs().max().item()), 1e-6)

            # 4. _wrap_vae_decode guard passthroughs on MiniMaxH3VideoVAE: 3D, uint8, B=0, RGBA -> untouched;
            #    4D float RGB with NaN -> ValueError propagates through the hook
            for g_tag, weird_img in (
                ("rgba_4ch", torch.rand(2, 8, 8, 4)),
                ("rank_3d", torch.rand(4, 4, 3)),
                ("dtype_uint8", torch.zeros(2, 8, 8, 3, dtype=torch.uint8)),
                ("batch_zero", torch.zeros(0, 4, 4, 3, dtype=torch.float32)),
            ):
                with self.subTest(hook_passthrough=g_tag):
                    h3_weird = _make_h3_vae_stub(env, weird_img)
                    (out_weird,) = nodes.VAEDecode().decode(h3_weird, samples)
                    self.assertIs(out_weird, weird_img)

            nan_img = edge.clone()
            nan_img[0, 1, 1, 0] = float("nan")
            h3_nan = _make_h3_vae_stub(env, nan_img)
            with self.assertRaises(ValueError):
                nodes.VAEDecode().decode(h3_nan, samples)

        # 5. Non-tuple and empty-tuple returns from wrapped decode pass through verbatim
        for raw_tag, raw_ret in (("non_tuple", "not-tuple"), ("empty_tuple", ())):
            with self.subTest(hook_raw_return=raw_tag):
                with _clean_vae_hooks(env, cas_mod) as nodes:
                    def _stub_decode(self_node, vae, s, ret=raw_ret):
                        return ret

                    nodes.VAEDecode.decode = _stub_decode
                    cas_mod.install()
                    got = nodes.VAEDecode().decode(h3_vae, samples)
                    self.assertIs(got, raw_ret)

    def test_qf_marker_triggers_cas_and_magicmock_never_false_triggers(self):
        env = _get_comfy_env()
        edge = _make_edge_image()
        single_ref = cas_mod.apply_image_cas(edge, strength=cas_mod.CAS_STRENGTH_DEFAULT)
        samples = {"samples": torch.zeros(1, 24, 1, 2, 2)}

        class _MarkedSolStub:
            _qf_is_minimax_h3_video_vae = True

        marked_vae = _make_other_vae_stub(edge, first_stage=_MarkedSolStub(), fresh_copy=True)
        mock_vae = _make_other_vae_stub(edge, first_stage=mock.MagicMock())
        int_marker_vae = _make_other_vae_stub(
            edge, first_stage=types.SimpleNamespace(_qf_is_minimax_h3_video_vae=1)
        )
        false_marker_vae = _make_other_vae_stub(
            edge, first_stage=types.SimpleNamespace(_qf_is_minimax_h3_video_vae=False)
        )

        self.assertTrue(cas_mod._is_minimax_h3_video_vae(marked_vae))
        self.assertFalse(cas_mod._is_minimax_h3_video_vae(mock_vae))
        self.assertFalse(cas_mod._is_minimax_h3_video_vae(int_marker_vae))
        self.assertFalse(cas_mod._is_minimax_h3_video_vae(false_marker_vae))

        with _clean_vae_hooks(env, cas_mod) as nodes:
            cas_mod.install()
            (out_d,) = nodes.VAEDecode().decode(marked_vae, samples)
            (out_t,) = nodes.VAEDecodeTiled().decode(marked_vae, samples, tile_size=512)
            self.assertLess(float((out_d - single_ref).abs().max().item()), 1e-6)
            self.assertLess(float((out_t - single_ref).abs().max().item()), 1e-6)

            for tag, non_h3 in (("magicmock", mock_vae), ("int_1", int_marker_vae), ("false", false_marker_vae)):
                with self.subTest(marker_neg=tag):
                    (out_nd,) = nodes.VAEDecode().decode(non_h3, samples)
                    (out_nt,) = nodes.VAEDecodeTiled().decode(non_h3, samples, tile_size=512)
                    self.assertIs(out_nd, edge)
                    self.assertIs(out_nt, edge)

    def test_neural_upscaled_skip_preserves_nan_guard_and_env_override(self):
        env = _get_comfy_env()
        edge = _make_edge_image()
        ref_default = cas_mod.apply_image_cas(edge, strength=cas_mod.CAS_STRENGTH_DEFAULT)
        ref_050 = cas_mod.apply_image_cas(edge, strength=0.5)
        h3_vae = _make_h3_vae_stub(env, edge)
        h3_vae_fresh = _make_h3_vae_stub(env, edge, fresh_copy=True)
        other_vae = _make_other_vae_stub(edge, first_stage=object())

        samples_plain = {"samples": torch.zeros(1, 24, 1, 2, 2)}
        samples_neural = {"samples": torch.zeros(1, 24, 1, 2, 2), "qf_neural_upscaled": True}
        samples_classic = {"samples": torch.zeros(1, 24, 1, 2, 2), "qf_neural_upscaled": False}

        with _clean_vae_hooks(env, cas_mod) as nodes:
            cas_mod.install()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("QUANTFUNC_H3_CAS_STRENGTH", None)

                # 1. Neural-upscaled samples skip sharpening (strength=0.0 zero-copy) but STILL call apply_image_cas(imgs, 0.0)
                with mock.patch.object(cas_mod, "apply_image_cas", wraps=cas_mod.apply_image_cas) as spy:
                    (out_n_pos,) = nodes.VAEDecode().decode(h3_vae, samples_neural)
                    (out_n_kw,) = nodes.VAEDecode().decode(vae=h3_vae, samples=samples_neural)
                    (out_n_tiled,) = nodes.VAEDecodeTiled().decode(h3_vae, samples_neural, tile_size=512)
                self.assertIs(out_n_pos, edge)
                self.assertIs(out_n_kw, edge)
                self.assertIs(out_n_tiled, edge)
                self.assertEqual(spy.call_count, 3)
                for call in spy.call_args_list:
                    self.assertEqual(call.kwargs.get("strength"), 0.0)

                # 2. NaN/Inf image on neural-upscaled samples MUST STILL raise ValueError (M14 contract!)
                nan_img = edge.clone()
                nan_img[0, 2, 3, 1] = float("nan")
                h3_nan = _make_h3_vae_stub(env, nan_img)
                with self.assertRaises(ValueError):
                    nodes.VAEDecode().decode(h3_nan, samples_neural)
                inf_img = edge.clone()
                inf_img[0, 2, 3, 2] = float("inf")
                h3_inf = _make_h3_vae_stub(env, inf_img)
                with self.assertRaises(ValueError):
                    nodes.VAEDecodeTiled().decode(h3_inf, samples_neural, tile_size=512)

                # 3. Classic / plain samples apply post-decode sharpening at CAS_STRENGTH_DEFAULT
                for s_dict in (samples_plain, samples_classic):
                    (out_c,) = nodes.VAEDecode().decode(h3_vae_fresh, s_dict)
                    self.assertIs(out_c, h3_vae_fresh.last_returned)
                    self.assertLess(float((out_c - ref_default).abs().max().item()), 1e-6)
                    self.assertGreater(float((out_c - edge).abs().max().item()), 1e-3)

            # 4. QUANTFUNC_H3_CAS_STRENGTH env override takes precedence over both default and qf_neural_upscaled
            with mock.patch.dict(os.environ, {"QUANTFUNC_H3_CAS_STRENGTH": "0.5"}, clear=False):
                (out_ov,) = nodes.VAEDecode().decode(h3_vae_fresh, samples_neural)
                self.assertIs(out_ov, h3_vae_fresh.last_returned)
                self.assertLess(float((out_ov - ref_050).abs().max().item()), 1e-6)
                self.assertGreater(float((out_ov - edge).abs().max().item()), 1e-3)

            with mock.patch.dict(os.environ, {"QUANTFUNC_H3_CAS_STRENGTH": "0.0"}, clear=False):
                (out_zero,) = nodes.VAEDecode().decode(h3_vae, samples_plain)
                self.assertIs(out_zero, edge)

            # 5. Invalid QUANTFUNC_H3_CAS_STRENGTH raises ValueError on H3 VAE, never affects non-H3 VAE
            for bad_env in ("not_a_float", "", "   ", "nan", "inf", "-inf", "-0.01", "1.01"):
                with self.subTest(bad_env=bad_env):
                    with mock.patch.dict(os.environ, {"QUANTFUNC_H3_CAS_STRENGTH": bad_env}, clear=False):
                        with self.assertRaises(ValueError):
                            nodes.VAEDecode().decode(h3_vae, samples_plain)
                        (out_other,) = nodes.VAEDecode().decode(other_vae, samples_plain)
                        self.assertIs(out_other, edge)


class TestImageCASNegative(unittest.TestCase):
    def test_invalid_images_strength_and_chunks_rejected(self):
        good_img = torch.rand(2, 8, 8, 3)

        bad_imgs = (
            None,
            [[[0.5, 0.5, 0.5]]],
            torch.rand(8, 8, 3),            # 3D
            torch.rand(1, 2, 8, 8, 3),      # 5D
            torch.zeros(0, 8, 8, 3),        # B=0
            torch.zeros(2, 0, 8, 3),        # H=0
            torch.zeros(2, 8, 0, 3),        # W=0
            torch.rand(2, 8, 8, 1),         # C=1
            torch.rand(2, 8, 8, 4),         # C=4 RGBA
            torch.zeros(2, 8, 8, 3, dtype=torch.uint8),
            torch.zeros(2, 8, 8, 3, dtype=torch.int32),
            torch.zeros(2, 8, 8, 3, dtype=torch.bool),
        )
        for bad in bad_imgs:
            for s in (0.25, 0.0):  # Must fail even when strength == 0.0!
                with self.subTest(bad_type=type(bad).__name__, s=s):
                    with self.assertRaises(ValueError):
                        cas_mod.apply_image_cas(bad, strength=s)

        for nonfin in (float("nan"), float("inf"), float("-inf")):
            img_nf = good_img.clone()
            img_nf[0, 1, 2, 1] = nonfin
            for s in (0.25, 0.0):
                with self.subTest(nonfin=nonfin, s=s):
                    with self.assertRaises(ValueError):
                        cas_mod.apply_image_cas(img_nf, strength=s)

            # Non-finite value in the LAST frame (index 4 of B=5 with chunk_frames=2) must be rejected even at strength=0.0
            img_last = torch.rand(5, 8, 8, 3)
            img_last[4, 3, 5, 2] = nonfin
            for s in (0.25, 0.0):
                with self.subTest(last_frame_nonfin=nonfin, s=s):
                    with self.assertRaises(ValueError):
                        cas_mod.apply_image_cas(img_last, strength=s, chunk_frames=2)

        for bad_s in (-0.01, 1.01, True, False, None, "0.25", float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(bad_strength=bad_s):
                with self.assertRaises(ValueError):
                    cas_mod.apply_image_cas(good_img, strength=bad_s)

        for bad_c in (0, -2, True, False, 1.5, "2"):
            with self.subTest(bad_chunk=bad_c):
                with self.assertRaises(ValueError):
                    cas_mod.apply_image_cas(good_img, strength=0.25, chunk_frames=bad_c)
                with self.assertRaises(ValueError):
                    cas_mod.validate_cas_images(good_img, chunk_frames=bad_c)

        # Negative 1: non-bool in_place must raise ValueError at both strength=0.25 and strength=0.0
        for bad_ip in (1, 0, "true", "false", None, [True]):
            for s in (0.25, 0.0):
                with self.subTest(bad_in_place=bad_ip, strength=s):
                    with self.assertRaisesRegex(ValueError, "in_place"):
                        cas_mod.apply_image_cas(good_img, strength=s, in_place=bad_ip)

    def test_degraded_import_without_torch_or_comfy(self):
        child_code = (
            "import importlib.util, sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['comfy'] = None\n"
            "sys.modules['nodes'] = None\n"
            f"spec = importlib.util.spec_from_file_location('qf_cas_pure', {str(MODULE_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "assert mod.validate_cas_strength(0.25) == 0.25\n"
            "assert mod.CAS_CHUNK_FRAMES == 2\n"
            "assert not hasattr(mod, 'QuantFuncImageCAS')\n"
            "mod.install()\n"
            "mod.uninstall()\n"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")


class TestImageCASMutations(unittest.TestCase):
    def _exec_mutated(self, mutator_fn):
        orig_src = MODULE_PATH.read_text(encoding="utf-8")
        mut_src = mutator_fn(orig_src)
        self.assertNotEqual(mut_src, orig_src, "mutation did not alter source")
        mod = types.ModuleType("qf_image_cas_mutated")
        mod.__file__ = str(MODULE_PATH)
        exec(compile(mut_src, str(MODULE_PATH), "exec"), mod.__dict__)
        return mod

    def test_cas_math_guard_hook_and_oom_mutations_caught(self):
        mutations = [
            (
                "wrong_peak_coeff",
                "_CAS_PEAK = -0.125",
                "_CAS_PEAK = -0.2",
                TestImageCASCore,
                "test_constant_invariance_anti_ringing_mid_contrast_and_chunk_parity",
                AssertionError,
            ),
            (
                "drop_strength_blend",
                "delta_y = cas_y.sub_(c).mul_(gate).mul_(s).permute(0, 2, 3, 1)",
                "delta_y = cas_y.sub_(c).mul_(gate).permute(0, 2, 3, 1)",
                TestImageCASCore,
                "test_constant_invariance_anti_ringing_mid_contrast_and_chunk_parity",
                AssertionError,
            ),
            (
                "drop_coring_gate",
                "gate = coring_t * coring_t * (3.0 - 2.0 * coring_t)",
                "gate = torch_mod.ones_like(c)",
                TestImageCASCore,
                "test_constant_invariance_anti_ringing_mid_contrast_and_chunk_parity",
                AssertionError,
            ),
            (
                "drop_luma_weights_to_r_only",
                "        x[..., 0] * _CAS_LUMA_R\n        + x[..., 1] * _CAS_LUMA_G\n        + x[..., 2] * _CAS_LUMA_B",
                "        x[..., 0] * 1.0",
                TestImageCASCore,
                "test_constant_invariance_anti_ringing_mid_contrast_and_chunk_parity",
                AssertionError,
            ),
            (
                "m14_skip_apply_image_cas_on_neural_upscaled",
                "                strength = _resolve_hook_cas_strength(samples)\n                sharpened = apply_image_cas(imgs, strength=strength, in_place=True)",
                "                strength = _resolve_hook_cas_strength(samples)\n                if strength == 0.0:\n                    return res\n                sharpened = apply_image_cas(imgs, strength=strength, in_place=True)",
                TestImageCASTransparentHook,
                "test_neural_upscaled_skip_preserves_nan_guard_and_env_override",
                AssertionError,
            ),
            (
                "drop_env_strength_override",
                "    raw = os.environ.get(_CAS_ENV_STRENGTH)",
                "    raw = None",
                TestImageCASTransparentHook,
                "test_neural_upscaled_skip_preserves_nan_guard_and_env_override",
                AssertionError,
            ),
            (
                "bypass_before_validate",
                "    s = validate_cas_strength(strength)\n    if s == 0.0:\n        validate_cas_images(images, chunk_frames=chunk_frames)\n        return images",
                "    if strength == 0.0:\n        return images\n    s = validate_cas_strength(strength)",
                TestImageCASNegative,
                "test_invalid_images_strength_and_chunks_rejected",
                AssertionError,
            ),
            (
                "drop_output_clamp",
                "x.clamp_(0.0, 1.0)",
                "pass",
                TestImageCASCore,
                "test_shapes_dtypes_noncontiguous_zero_copy_and_range",
                AssertionError,
            ),
            (
                "drop_anti_ringing_min",
                "w = mn.clamp_(0.0, 1.0).sqrt_().mul_(_CAS_PEAK)",
                "w = torch_mod.full_like(c, _CAS_PEAK)",
                TestImageCASCore,
                "test_constant_invariance_anti_ringing_mid_contrast_and_chunk_parity",
                AssertionError,
            ),
            (
                "unchunked_isfinite",
                '                for start in range(0, b, cpu_chunk):\n                    end = min(b, start + cpu_chunk)\n                    lo, hi = aminmax_fn(images[start:end])\n                    if not (bool(torch.isfinite(lo)) and bool(torch.isfinite(hi))):\n                        raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")',
                '                lo, hi = aminmax_fn(images)\n                if not (bool(torch.isfinite(lo)) and bool(torch.isfinite(hi))):\n                    raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")',
                TestImageCASCore,
                "test_chunked_finiteness_validation_bounds_batch_size",
                AssertionError,
            ),
            (
                "m16_drop_deferred_gpu_isfinite_raise",
                '        gpu_all_finite = getattr(_CAS_DEFERRED_FINITE, "gpu_all_finite", None)\n        if gpu_all_finite is not None and not bool(gpu_all_finite.item()):\n            raise ValueError("qf_image_cas: images tensor contains NaN or Inf values")',
                '        gpu_all_finite = getattr(_CAS_DEFERRED_FINITE, "gpu_all_finite", None)',
                TestImageCASGpuOffloadAndOOM,
                "test_adaptive_batch_and_single_sync",
                AssertionError,
            ),
            (
                "drop_adaptive_oom_halving",
                '                    if (adaptive or cur_chunk > CAS_CHUNK_FRAMES) and cur_chunk > 1:',
                '                    if False:',
                TestImageCASGpuOffloadAndOOM,
                "test_adaptive_oom_halving_to_one_then_cpu",
                AssertionError,
            ),
            (
                "validate_queries_gpu_on_cpu",
                '    elif is_cuda:\n        eff_chunk = _plan_cas_chunk_frames(images, images.device, work_channels=2)',
                '    elif True:\n        eff_chunk = _plan_cas_chunk_frames(images, _resolve_cas_compute_device(images), work_channels=2)',
                TestImageCASGpuOffloadAndOOM,
                "test_validate_none_strength0_cpu_vs_cuda",
                AssertionError,
            ),
            (
                "hook_non_h3_vae",
                "    return isinstance(first_stage, MiniMaxH3VideoVAE)",
                "    return True",
                TestImageCASTransparentHook,
                "test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once",
                AssertionError,
            ),
            (
                "skip_vaedecode_tiled_hook",
                "    if vae_dec_tiled is not None:",
                "    if False:",
                TestImageCASTransparentHook,
                "test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once",
                AssertionError,
            ),
            (
                "double_apply_on_repeat_install",
                "    if _installed:\n        return",
                "    pass",
                TestImageCASTransparentHook,
                "test_install_idempotency_signature_and_uninstall_restore",
                AssertionError,
            ),
            (
                "drop_gpu_oom_cpu_fallback",
                '                if getattr(compute_dev, "type", "cpu") == "cpu" or not _is_oom_error(exc):',
                "                if True:",
                TestImageCASGpuOffloadAndOOM,
                "test_compute_device_resolution_gpu_offload_and_oom_cpu_fallback",
                (AssertionError, RuntimeError),
            ),
            (
                "drop_non_oom_guard",
                '                if getattr(compute_dev, "type", "cpu") == "cpu" or not _is_oom_error(exc):',
                '                if getattr(compute_dev, "type", "cpu") == "cpu":',
                TestImageCASGpuOffloadAndOOM,
                "test_compute_device_resolution_gpu_offload_and_oom_cpu_fallback",
                AssertionError,
            ),
            (
                "drop_cpu_oom_skip_guard",
                '                if getattr(compute_dev, "type", "cpu") == "cpu" or not _is_oom_error(exc):',
                "                if not _is_oom_error(exc):",
                TestImageCASGpuOffloadAndOOM,
                "test_compute_device_resolution_gpu_offload_and_oom_cpu_fallback",
                AssertionError,
            ),
            (
                "soft_empty_inside_except",
                "                        oom_fallback = True\n                if oom_halve:\n                    del chunk, dst\n                    _soft_empty_cache()\n                    cur_chunk = max(1, cur_chunk // 2)\n                    continue\n                if oom_fallback:\n                    _soft_empty_cache()\n                    compute_dev = cpu_dev\n                    _cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch, F, dst=dst)",
                "                        _soft_empty_cache()\n                        compute_dev = cpu_dev\n                        _cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype, torch, F, dst=dst)",
                TestImageCASGpuOffloadAndOOM,
                "test_compute_device_resolution_gpu_offload_and_oom_cpu_fallback",
                AssertionError,
            ),
            (
                "drop_non_cpu_input_dev",
                '    if getattr(images.device, "type", "cpu") != "cpu":',
                "    if False:",
                TestImageCASGpuOffloadAndOOM,
                "test_compute_device_resolution_gpu_offload_and_oom_cpu_fallback",
                AssertionError,
            ),
            (
                "drop_wrap_tuple_guard",
                "        if isinstance(res, tuple) and len(res) >= 1:",
                "        if True:",
                TestImageCASTransparentHook,
                "test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once",
                (AssertionError, IndexError, TypeError),
            ),
            (
                "drop_wrap_ndim4_guard",
                "                and imgs.ndim == 4",
                "                and True",
                TestImageCASTransparentHook,
                "test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once",
                (AssertionError, ValueError, IndexError),
            ),
            (
                "drop_wrap_float_guard",
                "                and imgs.is_floating_point()",
                "                and True",
                TestImageCASTransparentHook,
                "test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once",
                (AssertionError, ValueError),
            ),
            (
                "drop_wrap_pos_b_guard",
                "                and imgs.shape[0] > 0",
                "                and True",
                TestImageCASTransparentHook,
                "test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once",
                (AssertionError, ValueError),
            ),
            (
                "drop_wrap_rgb3_guard",
                "                and imgs.shape[3] == 3",
                "                and True",
                TestImageCASTransparentHook,
                "test_vaedecode_tiled_non_h3_byte_unchanged_and_oom_fallback_once",
                (AssertionError, ValueError),
            ),
            (
                "qf_marker_truthy_instead_of_is_true",
                '    if getattr(first_stage, "_qf_is_minimax_h3_video_vae", False) is True:',
                '    if bool(getattr(first_stage, "_qf_is_minimax_h3_video_vae", False)):',
                TestImageCASTransparentHook,
                "test_qf_marker_triggers_cas_and_magicmock_never_false_triggers",
                AssertionError,
            ),
            (
                "drop_inplace_bool_check",
                '    if not isinstance(in_place, bool):\n        raise ValueError(f"qf_image_cas: in_place must be a bool, got {in_place!r}")',
                "    pass",
                TestImageCASNegative,
                "test_invalid_images_strength_and_chunks_rejected",
                AssertionError,
            ),
            (
                "drop_inplace_buffer_reuse",
                "    out = images if (in_place and _is_safe_inplace_target(images)) else torch.empty_like(images)",
                "    out = torch.empty_like(images)",
                TestImageCASCore,
                "test_inplace_contiguous_planar_default_and_unsafe_fallbacks",
                AssertionError,
            ),
            (
                "drop_inplace_overlap_check",
                "        if next_stride < prev_stride * prev_size:\n            return False",
                "        pass",
                TestImageCASCore,
                "test_inplace_contiguous_planar_default_and_unsafe_fallbacks",
                AssertionError,
            ),
            (
                "drop_inplace_zero_stride_check",
                "            if stride <= 0:\n                return False",
                "            pass",
                TestImageCASCore,
                "test_inplace_contiguous_planar_default_and_unsafe_fallbacks",
                (AssertionError, RuntimeError),
            ),
            (
                "drop_inplace_requires_grad_check",
                '    if getattr(tensor, "requires_grad", False):\n        return False',
                "    pass",
                TestImageCASCore,
                "test_inplace_contiguous_planar_default_and_unsafe_fallbacks",
                (AssertionError, RuntimeError),
            ),
            (
                "drop_inplace_inference_mode_check",
                "    if tensor.is_inference() and not torch.is_inference_mode_enabled():\n        return False",
                "    pass",
                TestImageCASCore,
                "test_inplace_contiguous_planar_default_and_unsafe_fallbacks",
                (AssertionError, RuntimeError),
            ),
            (
                "drop_hook_inplace_true",
                "                sharpened = apply_image_cas(imgs, strength=strength, in_place=True)",
                "                sharpened = apply_image_cas(imgs, strength=strength, in_place=False)",
                TestImageCASTransparentHook,
                "test_install_idempotency_signature_and_uninstall_restore",
                AssertionError,
            ),
            (
                "drop_plan_cpu_stage_cap",
                '    if getattr(images.device, "type", "cpu") == "cpu":',
                "    if False:",
                TestImageCASGpuOffloadAndOOM,
                "test_cpu_staging_cap_and_d2h_subsliced_copy",
                AssertionError,
            ),
            (
                "drop_d2h_subslice_copy",
                '        if getattr(orig_device, "type", "cpu") == "cpu" and getattr(compute_dev, "type", "cpu") != "cpu":',
                "        if False:",
                TestImageCASGpuOffloadAndOOM,
                "test_cpu_staging_cap_and_d2h_subsliced_copy",
                AssertionError,
            ),
            (
                "drop_dst_direct_copy",
                "    if dst is not None:",
                "    if False:",
                TestImageCASGpuOffloadAndOOM,
                "test_cpu_staging_cap_and_d2h_subsliced_copy",
                AssertionError,
            ),
        ]
        for label, old, new, target_cls, target_method, expected_exc in mutations:
            with self.subTest(mutation=label):
                def _mut(src, o=old, n=new, lbl=label):
                    self.assertIn(o, src)
                    out = src.replace(o, n, 1)
                    if lbl == "drop_output_clamp":
                        out = out.replace(
                            "x.add_(delta_y).clamp_(0.0, 1.0)",
                            "x.add_(delta_y)",
                            1,
                        )
                    elif lbl == "double_apply_on_repeat_install":
                        out = out.replace(
                            'if callable(orig_dec) and not getattr(orig_dec, "_qf_h3_cas_wrapped", False):',
                            "if callable(orig_dec):",
                            1,
                        )
                    return out

                mut_mod = self._exec_mutated(_mut)
                with mock.patch.object(sys.modules[__name__], "cas_mod", mut_mod):
                    with self.assertRaises(expected_exc):
                        target_cls(target_method).debug()


if __name__ == "__main__":
    unittest.main()
