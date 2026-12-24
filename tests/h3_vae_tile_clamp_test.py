#!/usr/bin/env python3
"""Unit tests for H3 VAE RoPE 16x16 defense-in-depth spatial tile clamping in ComfyUI."""
from __future__ import annotations

from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from qf_internal.vae import h3_audio_vae as _h3a  # noqa: E402
from qf_internal.vae import h3_image_vae as _h3i  # noqa: E402


def _make_native_vae(arch: str, *, vae_ratio_t: int = 4, sealed_arch_hint: str | None = None):
    spec = types.SimpleNamespace(
        arch=arch,
        sealed_arch_hint=sealed_arch_hint,
        latent_channels=24,
        out_channels=3,
        vae_ratio=16,
        vae_ratio_t=vae_ratio_t,
        has_encoder=False,
        latents_mean=[0.0] * 24,
        latents_std=[1.0] * 24,
    )
    return _h3i._QuantFuncNativeVaeModel(
        spec=spec,
        handle=None,
        target_dtype=torch.float16,
        attention_mode="auto",
        require_native=True,
    )


class TestNativeH3VaeTileClamp(unittest.TestCase):
    """Verify defense-in-depth 16x16 RoPE tile & (edge-1)//2 overlap clamp for native H3 variants."""

    def _run_native_decode_tiled(self, model, z, **kwargs):
        captured: list[dict[str, int]] = []

        def _fake_decode_native(
            z_in,
            *,
            output_buffer=None,
            tile_h=0,
            tile_w=0,
            tile_overlap=0,
            tile_t=0,
            parallel_rank_pin=None,
        ):
            captured.append(
                {
                    "tile_h": int(tile_h),
                    "tile_w": int(tile_w),
                    "tile_overlap": int(tile_overlap),
                    "tile_t": int(tile_t),
                }
            )
            return torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)

        with (
            mock.patch.object(model, "_ensure_native_handle_or_fallback", return_value=True),
            mock.patch.object(model, "_decode_native", side_effect=_fake_decode_native),
        ):
            model.decode_tiled(z, **kwargs)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_vit3d_480x832_and_768x1344_vaedecode_tiled_512_clamped_to_16(self):
        model = _make_native_vae("vit3d", vae_ratio_t=4)
        # 480x832 -> latent 30x52; VAEDecodeTiled(tile_size=512, overlap=64) -> tile_x=32, tile_y=32, overlap=4
        z_480 = torch.zeros((1, 24, 5, 30, 52), dtype=torch.float16)
        rec_480 = self._run_native_decode_tiled(model, z_480, tile_x=32, tile_y=32, overlap=4)
        self.assertEqual((rec_480["tile_h"], rec_480["tile_w"], rec_480["tile_overlap"]), (16, 16, 4))

        # 768x1344 -> latent 48x84; VAEDecodeTiled(tile_size=512, overlap=64) -> clamped to 16x16
        z_768 = torch.zeros((1, 24, 5, 48, 84), dtype=torch.float16)
        rec_768 = self._run_native_decode_tiled(model, z_768, tile_x=32, tile_y=32, overlap=4)
        self.assertEqual((rec_768["tile_h"], rec_768["tile_w"], rec_768["tile_overlap"]), (16, 16, 4))

        # Excessive overlap clamped to (min(eff_h, eff_w) - 1) // 2 == 7
        rec_ov = self._run_native_decode_tiled(model, z_768, tile_x=32, tile_y=32, overlap=16)
        self.assertEqual((rec_ov["tile_h"], rec_ov["tile_w"], rec_ov["tile_overlap"]), (16, 16, 7))

        # Asymmetric tile_y=None, tile_x=32 -> BOTH axes clamped to 16
        rec_asym = self._run_native_decode_tiled(model, z_480, tile_x=32, tile_y=None, overlap=4)
        self.assertEqual((rec_asym["tile_h"], rec_asym["tile_w"], rec_asym["tile_overlap"]), (16, 16, 4))

        # Small latent <= 16x16 disables redundant tiling cleanly
        z_small = torch.zeros((1, 24, 2, 8, 8), dtype=torch.float16)
        rec_small = self._run_native_decode_tiled(model, z_small, tile_x=32, tile_y=32, overlap=4)
        self.assertEqual((rec_small["tile_h"], rec_small["tile_w"], rec_small["tile_overlap"]), (0, 0, 0))

        # Explicit shrink < 16 preserved with (edge_min - 1) // 2 overlap cap
        rec_shrink = self._run_native_decode_tiled(model, z_480, tile_x=8, tile_y=8, overlap=6)
        self.assertEqual((rec_shrink["tile_h"], rec_shrink["tile_w"], rec_shrink["tile_overlap"]), (8, 8, 3))

    def test_vit2d_ph3_and_sealed_native_variants_clamped(self):
        z_4d = torch.zeros((1, 24, 48, 84), dtype=torch.float16)
        z_5d = torch.zeros((1, 24, 5, 48, 84), dtype=torch.float16)
        for arch, rt, hint, z in (
            ("vit2d", 1, None, z_4d),
            ("ph3_vit", 1, None, z_4d),
            ("sealed_h3", 4, "minimax_h3_native", z_5d),
            ("sealed_h3", 1, "minimax_h3_image", z_4d),
            ("sealed_h3", 4, None, z_5d),
        ):
            with self.subTest(arch=arch, hint=hint):
                model = _make_native_vae(arch, vae_ratio_t=rt, sealed_arch_hint=hint)
                rec = self._run_native_decode_tiled(model, z, tile_x=32, tile_y=32, overlap=16)
                self.assertEqual((rec["tile_h"], rec["tile_w"], rec["tile_overlap"]), (16, 16, 7))

    def test_sol_and_sealed_sol_not_wrongly_clamped(self):
        z_768 = torch.zeros((1, 24, 5, 48, 84), dtype=torch.float16)
        for arch, hint in (("sol", None), ("sealed_h3", "minimax_h3_sol")):
            with self.subTest(arch=arch, hint=hint):
                model = _make_native_vae(arch, vae_ratio_t=4, sealed_arch_hint=hint)
                rec = self._run_native_decode_tiled(model, z_768, tile_x=32, tile_y=32, overlap=4)
                self.assertEqual((rec["tile_h"], rec["tile_w"], rec["tile_overlap"]), (32, 32, 4))
                rec_ov = self._run_native_decode_tiled(model, z_768, tile_x=32, tile_y=32, overlap=16)
                self.assertEqual((rec_ov["tile_h"], rec_ov["tile_w"], rec_ov["tile_overlap"]), (32, 32, 16))


class TestPythonFallback36LTileClamp(unittest.TestCase):
    """Verify _QuantFunc36LVideoVAE.decode_tiled clamps eff_tx/eff_ty <= self.tile_size (256px)."""

    def _get_36l_cls(self):
        if _h3a._COMFY_CLASSES_CACHE is not None:
            return _h3a._COMFY_CLASSES_CACHE[0], None
        saved_mods = {}
        fake_names = (
            "comfy",
            "comfy.model_management",
            "comfy.model_patcher",
            "comfy.sd",
            "comfy.ldm",
            "comfy.ldm.minimax",
            "comfy.ldm.minimax.vae",
        )
        need_stubs = False
        try:
            import comfy.ldm.minimax.vae  # noqa: F401, PLC0415
        except Exception:  # noqa: BLE001
            need_stubs = True
        if need_stubs:
            for name in fake_names:
                saved_mods[name] = sys.modules.get(name)
            comfy_pkg = types.ModuleType("comfy")
            mm_mod = types.ModuleType("comfy.model_management")
            mp_mod = types.ModuleType("comfy.model_patcher")
            mp_mod.ModelPatcher = type("ModelPatcher", (), {})
            sd_mod = types.ModuleType("comfy.sd")
            sd_mod.VAE = type("VAE", (), {})
            ldm_pkg = types.ModuleType("comfy.ldm")
            mmx_pkg = types.ModuleType("comfy.ldm.minimax")
            vae_mod = types.ModuleType("comfy.ldm.minimax.vae")
            vae_mod.MiniMaxH3VideoVAE = type("MiniMaxH3VideoVAE", (nn.Module,), {})
            for name, mod in (
                ("comfy", comfy_pkg),
                ("comfy.model_management", mm_mod),
                ("comfy.model_patcher", mp_mod),
                ("comfy.sd", sd_mod),
                ("comfy.ldm", ldm_pkg),
                ("comfy.ldm.minimax", mmx_pkg),
                ("comfy.ldm.minimax.vae", vae_mod),
            ):
                sys.modules[name] = mod
        cls_tuple = _h3i._get_comfy_vae_classes()
        if not need_stubs:
            return cls_tuple[0], None

        def _cleanup():
            _h3a._COMFY_CLASSES_CACHE = None
            for name, old in saved_mods.items():
                if old is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old

        return cls_tuple[0], _cleanup

    def test_python_fallback_clamps_tx_ty_to_256px_and_keeps_overlap_valid(self):
        cls_36l, cleanup = self._get_36l_cls()
        try:
            obj = cls_36l.__new__(cls_36l)
            nn.Module.__init__(obj)
            obj.arch = "vit3d"
            obj.vae_ratio = 16
            obj.vae_ratio_t = 4
            obj.latent_channels = 24
            obj.out_channels = 3
            obj.tile_size = 256
            obj.tile_overlap_min = 64
            obj.time_block = 5
            obj.tokens_chunk_size = 5
            obj.token_overlap = 2
            obj.frame_pre_padding = 3
            obj.register_buffer("latents_mean", torch.zeros(24, dtype=torch.float32))
            obj.register_buffer("latents_std", torch.ones(24, dtype=torch.float32))

            still_calls: list[dict[str, int]] = []
            temp_calls: list[dict[str, int]] = []

            def _fake_still(z_d, *, tile_y_px, tile_x_px, overlap_y_px, overlap_x_px):
                still_calls.append(
                    {
                        "ty": int(tile_y_px),
                        "tx": int(tile_x_px),
                        "oy": int(overlap_y_px),
                        "ox": int(overlap_x_px),
                    }
                )
                return torch.zeros((1, 3, 1, z_d.shape[-2] * 16, z_d.shape[-1] * 16), dtype=torch.float32)

            def _fake_temp(z_d, *, output_buffer=None, tile_y_px, tile_x_px, overlap_y_px, overlap_x_px):
                temp_calls.append(
                    {
                        "ty": int(tile_y_px),
                        "tx": int(tile_x_px),
                        "oy": int(overlap_y_px),
                        "ox": int(overlap_x_px),
                    }
                )
                return output_buffer

            obj._decode_still_frame = _fake_still
            obj.decode_temporal = _fake_temp
            obj._validate_latent_z = lambda _z: None
            obj.decode_output_shape = lambda shp: (
                int(shp[0]),
                3,
                1 if len(shp) == 4 or int(shp[2]) == 1 else int(shp[2]) * 4,
                int(shp[-2]) * 16,
                int(shp[-1]) * 16,
            )

            with mock.patch.object(_h3a, "_intermediate_device", return_value=torch.device("cpu")):
                # VAEDecodeTiled(512, 64) on multi-frame 480x832 & 768x1344 -> clamped to 256px, overlap=64 < 256
                obj.decode_tiled(torch.zeros((1, 24, 2, 30, 52), dtype=torch.float32), tile_x=32, tile_y=32, overlap=4)
                obj.decode_tiled(torch.zeros((1, 24, 2, 48, 84), dtype=torch.float32), tile_x=32, tile_y=32, overlap=24)
                # Still-frame path with smaller tile (128px) preserved & overlap < eff_t
                obj.decode_tiled(torch.zeros((1, 24, 1, 30, 52), dtype=torch.float32), tile_x=32, tile_y=8, overlap=24)

            self.assertEqual(temp_calls[0], {"ty": 256, "tx": 256, "oy": 64, "ox": 64})
            self.assertEqual(temp_calls[1], {"ty": 256, "tx": 256, "oy": 240, "ox": 240})
            self.assertLess(temp_calls[1]["oy"], temp_calls[1]["ty"])
            self.assertLess(temp_calls[1]["ox"], temp_calls[1]["tx"])
            self.assertEqual(still_calls[0], {"ty": 128, "tx": 256, "oy": 112, "ox": 240})
            self.assertLess(still_calls[0]["oy"], still_calls[0]["ty"])
            self.assertLess(still_calls[0]["ox"], still_calls[0]["tx"])
        finally:
            if cleanup is not None:
                cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
