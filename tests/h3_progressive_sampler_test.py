#!/usr/bin/env python3
"""Unit, audio_scale=4.0 round-trip parity, negative, legacy-engine, and mutation tests
for QuantFuncH3ProgressiveSampler (qf_h3_progressive_sampler.py).

Covers Design Rev 1.4 matrix:
  C04 (53-symbol legacy fail-closed), C08 (no api_key),
  C10 (audio_scale=4.0 H3 process_latent_in parity, video-only mode, invalid input guards),
  M-C6 (hardcoded audio_scale=1.0 mutation caught).

Run:
  CUDA_VISIBLE_DEVICES="" python3 tests/h3_progressive_sampler_test.py -v
"""

import ctypes
import importlib.util
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SAMPLER_PATH = PLUGIN_ROOT / "qf_h3_progressive_sampler.py"
ENGINE_PATH = PLUGIN_ROOT / "qf_engine.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


REAL_SAMPLER_MOD = _load_module("qf_h3_progressive_sampler_under_test", SAMPLER_PATH)
sampler_mod = REAL_SAMPLER_MOD


class _TestNestedTensor:
    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True

    def unbind(self):
        return self.tensors

    def to(self, *args, **kwargs):
        return _TestNestedTensor([t.to(*args, **kwargs) for t in self.tensors])

    @property
    def shape(self):
        return self.tensors[0].shape

    @property
    def device(self):
        return self.tensors[0].device

    @property
    def dtype(self):
        return self.tensors[0].dtype


def _make_fake_comfy_modules():
    """Minimal pure-CPU ComfyUI module stubs so tests run hermetically without COMFY_ROOT."""
    def _prepare_noise(latent_image, seed):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        if getattr(latent_image, "is_nested", False):
            return _TestNestedTensor([
                torch.randn(t.shape, dtype=torch.float32, generator=g).to(dtype=t.dtype)
                for t in latent_image.unbind()
            ])
        return torch.randn(latent_image.shape, dtype=torch.float32, generator=g).to(dtype=latent_image.dtype)

    def _prepare_empty_noise(latent_image):
        if getattr(latent_image, "is_nested", False):
            return _TestNestedTensor([torch.zeros_like(t, device="cpu") for t in latent_image.unbind()])
        return torch.zeros_like(latent_image, device="cpu")

    def _common_upscale(samples, width, height, upscale_method, crop):
        import torch.nn.functional as F  # noqa: PLC0415

        b, c, t, h, w = samples.shape
        flat = samples.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        up = F.interpolate(flat, size=(height, width), mode="bilinear", align_corners=False)
        return up.reshape(b, t, c, height, width).permute(0, 2, 1, 3, 4)

    comfy_mm = SimpleNamespace(intermediate_device=lambda: torch.device("cpu"))
    comfy_sample = SimpleNamespace(prepare_noise=_prepare_noise, prepare_empty_noise=_prepare_empty_noise)
    comfy_samplers = SimpleNamespace(ksampler=lambda name: SimpleNamespace(name=name))
    comfy_utils = SimpleNamespace(PROGRESS_BAR_ENABLED=False, common_upscale=_common_upscale)
    comfy_nested = SimpleNamespace(NestedTensor=_TestNestedTensor)
    comfy_pkg = SimpleNamespace(
        model_management=comfy_mm,
        sample=comfy_sample,
        samplers=comfy_samplers,
        utils=comfy_utils,
        nested_tensor=comfy_nested,
    )
    return {
        "comfy": comfy_pkg,
        "comfy.model_management": comfy_mm,
        "comfy.sample": comfy_sample,
        "comfy.samplers": comfy_samplers,
        "comfy.utils": comfy_utils,
        "comfy.nested_tensor": comfy_nested,
    }


def _make_fake_57_handoff_lib():
    """Exact FP64-scalar reference implementation of qf_enhance_progressive_step(HANDOFF_AV)."""
    calls = []

    def _prog(params_ptr):
        p = params_ptr.contents
        mode = int(p.mode)
        if mode != 1:
            return 1
        sigma_km1 = float(p.sigma_km1)
        sigma_k = float(p.sigma_k)
        noise_scale = float(p.noise_scale)
        audio_scale = float(p.audio_scale)
        if not (sigma_km1 > sigma_k > 0.0) or sigma_k > 1.0 - 1e-5:
            return 1
        if not (noise_scale > 0.0 and audio_scale > 0.0):
            return 1
        v_n = int(p.video_numel)
        a_n = int(p.audio_numel)
        calls.append({
            "mode": mode,
            "sigma_km1": sigma_km1,
            "sigma_k": sigma_k,
            "noise_scale": noise_scale,
            "audio_scale": audio_scale,
            "video_numel": v_n,
            "audio_numel": a_n,
            "audio_ptrs_null": (not bool(p.audio_x_km1)) and (not bool(p.audio_x0_km1)) and (not bool(p.out_audio_resume)),
        })

        vx0 = np.ctypeslib.as_array((ctypes.c_float * v_n).from_address(ctypes.addressof(p.video_x0_high.contents)))
        vno = np.ctypeslib.as_array((ctypes.c_float * v_n).from_address(ctypes.addressof(p.video_noise_high.contents)))
        vout = np.ctypeslib.as_array((ctypes.c_float * v_n).from_address(ctypes.addressof(p.out_video_resume.contents)))
        one_minus = 1.0 - sigma_k
        v_xk = sigma_k * noise_scale * vno.astype(np.float64) + one_minus * vx0.astype(np.float64)
        vout[:] = (v_xk / one_minus).astype(np.float32)

        if a_n > 0:
            ax = np.ctypeslib.as_array((ctypes.c_float * a_n).from_address(ctypes.addressof(p.audio_x_km1.contents)))
            ax0 = np.ctypeslib.as_array((ctypes.c_float * a_n).from_address(ctypes.addressof(p.audio_x0_km1.contents)))
            aout = np.ctypeslib.as_array((ctypes.c_float * a_n).from_address(ctypes.addressof(p.out_audio_resume.contents)))
            dt = sigma_k - sigma_km1
            a_xk = ax.astype(np.float64) + dt * (ax.astype(np.float64) - ax0.astype(np.float64)) / sigma_km1
            aout[:] = (a_xk / (one_minus * audio_scale)).astype(np.float32)
        return 0

    return SimpleNamespace(
        qf_enhance_plan_regions=lambda _p: 0,
        qf_enhance_crop_regions=lambda _p: 0,
        qf_enhance_stitch_regions=lambda _p: 0,
        qf_enhance_progressive_step=_prog,
        qf_last_error=lambda: b"",
        _calls=calls,
    )


class _H3ModelWithAudioScale:
    """Mirrors real MiniMaxH3.process_latent_in / process_latent_out with audio_scale = shift / audio_shift = 4.0."""

    def __init__(self, shift=12.0, audio_shift=3.0, noise_scale=1.0):
        self.model_sampling = SimpleNamespace(
            shift=shift,
            audio_shift=audio_shift,
            audio_scale=shift / audio_shift,
            noise_scale=noise_scale,
        )
        self.latent_format = SimpleNamespace(
            scale_factor=1.0,
            process_in=lambda z: z,
            process_out=lambda z: z,
        )

    def process_latent_in(self, latent):
        if getattr(latent, "is_nested", False):
            v, a = latent.unbind()
            return _TestNestedTensor([self.latent_format.process_in(v), a * self.model_sampling.audio_scale])
        return self.latent_format.process_in(latent)

    def process_latent_out(self, latent):
        if getattr(latent, "is_nested", False):
            v, a = latent.unbind()
            return _TestNestedTensor([self.latent_format.process_out(v), a / self.model_sampling.audio_scale])
        return self.latent_format.process_out(latent)


class _H3Patcher:
    def __init__(self, inner):
        self.model = inner

    def get_model_object(self, name):
        return getattr(self.model, name, None)


class TestProgressiveSampler(unittest.TestCase):
    # C10 (AV audio_scale=4.0 parity + audio zero-restart)
    def test_handoff_av_parity_with_h3_process_latent_in_audio_scale_4(self):
        fake_lib = _make_fake_57_handoff_lib()
        inner = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0, noise_scale=1.0)
        model = _H3Patcher(inner)

        sigmas = torch.tensor([1.0, 0.968610, 0.880309, 0.620690, 0.0], dtype=torch.float32)
        split_step = 1
        sigma_km1 = float(sigmas[0])
        sigma_k = float(sigmas[1])

        # Stage 1 known model-input states (audio already scaled by audio_scale=4.0)
        vid_x_km1 = torch.randn(1, 24, 2, 8, 8, dtype=torch.float32)
        vid_x0_km1 = torch.randn(1, 24, 2, 8, 8, dtype=torch.float32)
        aud_x_km1 = torch.randn(1, 32, 2, 16, dtype=torch.float32) * 4.0
        aud_x0_km1 = torch.randn(1, 32, 2, 16, dtype=torch.float32) * 4.0

        # Exact analytic Stage 1 Euler target at sigma_k in model-input space
        expected_aud_xk = aud_x_km1 + (sigma_k - sigma_km1) * (aud_x_km1 - aud_x0_km1) / sigma_km1

        stage2_observed = {}

        class _GuiderLow:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                callback(0, _TestNestedTensor([vid_x0_km1, aud_x0_km1]), _TestNestedTensor([vid_x_km1, aud_x_km1]), len(sigs) - 1)
                return _TestNestedTensor([vid_x0_km1, aud_x0_km1])

        class _GuiderHigh:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                # Mirror real CFGGuider.inner_sample + KSampler.sample CONST.noise_scaling
                n_v, n_a = noise.unbind()
                stage2_observed["zero_noise_max"] = max(float(n_v.abs().max()), float(n_a.abs().max()))
                lat_in = inner.process_latent_in(latent_image)
                v_in, a_in = lat_in.unbind()
                s0 = float(sigs[0])
                # CONST.noise_scaling(s0, zeros, lat_in) = s0 * 0 + (1 - s0) * lat_in
                stage2_observed["video_start"] = s0 * n_v + (1.0 - s0) * v_in
                stage2_observed["audio_start"] = s0 * n_a + (1.0 - s0) * a_in
                if callback is not None:
                    callback(len(sigs) - 2, lat_in, lat_in, len(sigs) - 1)
                stage2_observed["last_x0"] = lat_in
                # Simulate real ComfyUI clearing transient latent_shapes before node return
                inner.latent_shapes = None
                return inner.process_latent_out(lat_in)

        low_lat = {"samples": _TestNestedTensor([torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 16)])}
        hi_tpl = {"samples": _TestNestedTensor([torch.zeros(1, 24, 2, 16, 16), torch.zeros(1, 32, 2, 16)])}

        node = sampler_mod.QuantFuncH3ProgressiveSampler()
        with (
            mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
            mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
        ):
            out, out_den = node.sample(
                model=model,
                guider_low=_GuiderLow(),
                guider_high=_GuiderHigh(),
                sigmas=sigmas,
                latent_low=low_lat,
                latent_high_template=hi_tpl,
                noise_seed=42,
                split_step=split_step,
                upscale_method="bilinear",
                upscale_model="none",
                sharpness=1,
            )

        self.assertEqual(fake_lib._calls[0]["audio_scale"], 4.0)
        self.assertEqual(stage2_observed["zero_noise_max"], 0.0)
        # Key invariant: after real H3 process_latent_in(*4.0) + CONST.noise_scaling(sigma_k, zeros, .),
        # Stage 2 audio start reproduces exact Stage 1 Euler audio_x_k within < 1e-5 (ZERO double-scaling)!
        aud_err = float((stage2_observed["audio_start"] - expected_aud_xk).abs().max().item())
        self.assertLess(aud_err, 1e-5, f"audio_scale=4.0 roundtrip drift {aud_err} >= 1e-5")

        # Changing Stage 2 seed changes video noise but leaves Stage 2 audio start bit-identical (zero audio restart)
        aud_start_seed42 = stage2_observed["audio_start"].clone()
        vid_start_seed42 = stage2_observed["video_start"].clone()
        last_x0_seed42 = stage2_observed["last_x0"]
        with (
            mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
            mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
        ):
            node.sample(
                model=model,
                guider_low=_GuiderLow(),
                guider_high=_GuiderHigh(),
                sigmas=sigmas,
                latent_low=low_lat,
                latent_high_template=hi_tpl,
                noise_seed=99,
                split_step=split_step,
                upscale_method="bilinear",
                upscale_model="none",
                sharpness=1,
            )
        self.assertTrue(torch.equal(stage2_observed["audio_start"], aud_start_seed42))
        self.assertGreater(float((stage2_observed["video_start"] - vid_start_seed42).abs().max().item()), 1e-3)
        self.assertIn("samples", out)
        self.assertIn("samples", out_den)
        # Verify denoised_output exact numerical parity (video process_out AND audio / 4.0) even with latent_shapes=None
        v_den, a_den = out_den["samples"].unbind()
        v_x0_ref, a_x0_ref = last_x0_seed42.unbind()
        self.assertLess(
            float((v_den - inner.latent_format.process_out(v_x0_ref)).abs().max().item()),
            1e-5,
            "denoised video latent must use latent_format.process_out",
        )
        self.assertLess(
            float((a_den - (a_x0_ref / 4.0)).abs().max().item()),
            1e-5,
            "denoised audio latent must be divided by audio_scale=4.0 without relying on latent_shapes",
        )

    # C10 (video-only audio=None / audio_numel=0)
    def test_video_only_progressive_handoff(self):
        fake_lib = _make_fake_57_handoff_lib()
        inner = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0)
        model = _H3Patcher(inner)
        sigmas = torch.tensor([1.0, 0.8, 0.4, 0.0], dtype=torch.float32)

        class _VidGuiderLow:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                x0 = torch.full_like(latent_image, 0.25)
                callback(0, x0, latent_image, len(sigs) - 1)
                return x0

        class _VidGuiderHigh:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                if callback is not None:
                    callback(0, latent_image, latent_image, len(sigs) - 1)
                return latent_image

        low_lat = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_tpl = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()
        with (
            mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
            mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
        ):
            out, out_den = node.sample(
                model=model, guider_low=_VidGuiderLow(), guider_high=_VidGuiderHigh(),
                sigmas=sigmas, latent_low=low_lat, latent_high_template=hi_tpl,
                noise_seed=1, split_step=1, upscale_method="bilinear",
            )
        self.assertEqual(fake_lib._calls[0]["audio_numel"], 0)
        self.assertTrue(fake_lib._calls[0]["audio_ptrs_null"])
        self.assertEqual(tuple(out["samples"].shape), (1, 24, 2, 16, 16))
        self.assertLess(
            float((out_den["samples"] - inner.latent_format.process_out(out["samples"])).abs().max().item()),
            1e-5,
            "video-only denoised output must apply latent_format.process_out",
        )

    # C10 (negative validation guards)
    def test_invalid_inputs_rejected(self):
        inner = _H3ModelWithAudioScale()
        model = _H3Patcher(inner)
        dummy_guider = SimpleNamespace(model_patcher=model, sample=lambda *a, **k: None)
        valid_sig = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()

        with mock.patch.dict(sys.modules, _make_fake_comfy_modules()):
            # Bad split_step (0, >= total_steps, bool)
            for bad_split in (0, 3, 4, True):
                with self.assertRaises(ValueError):
                    node.sample(model, dummy_guider, dummy_guider, valid_sig, low_v, hi_v, split_step=bad_split)

            # Non-monotonic, non-zero terminal, too-short, NaN sigmas
            for bad_sig in (
                torch.tensor([1.0, 0.5, 0.6, 0.0]),
                torch.tensor([1.0, 0.5, 0.1]),
                torch.tensor([1.0, 0.0]),
                torch.tensor([1.0, float("nan"), 0.0]),
            ):
                with self.assertRaises(ValueError):
                    node.sample(model, dummy_guider, dummy_guider, bad_sig, low_v, hi_v, split_step=1)

            # Channel mismatch, downscaling, noise_mask, AV vs video mismatch
            bad_templates = (
                {"samples": torch.zeros(1, 16, 2, 16, 16)},
                {"samples": torch.zeros(1, 24, 3, 16, 16)},
                {"samples": torch.zeros(1, 24, 2, 4, 16)},
                {"samples": torch.zeros(1, 24, 2, 16, 16), "noise_mask": torch.ones(1, 1, 2, 16, 16)},
                {"samples": _TestNestedTensor([torch.zeros(1, 24, 2, 16, 16), torch.zeros(1, 32, 2, 16)])},
            )
            for bt in bad_templates:
                with self.assertRaises(ValueError):
                    node.sample(model, dummy_guider, dummy_guider, valid_sig, low_v, bt, split_step=1)

    # C04
    def test_legacy_53_symbol_engine_fail_closed(self):
        qfe = _load_module("qf_engine_for_prog_c04", ENGINE_PATH)
        attrs = {sym: mock.MagicMock(name=sym) for sym, _, _ in qfe._CAPI_SIGNATURES}
        attrs["qf_last_error"] = lambda: b"legacy"
        lib53 = SimpleNamespace(**attrs)
        qfe._bind(lib53)

        inner = _H3ModelWithAudioScale()
        model = _H3Patcher(inner)
        dummy_guider = SimpleNamespace(model_patcher=model, sample=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should fail before stage 1")))
        sigmas = torch.tensor([1.0, 0.8, 0.4, 0.0], dtype=torch.float32)
        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}

        with (
            mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
            mock.patch.object(sampler_mod, "_import_qf_modules", return_value=(None, SimpleNamespace(load_lib=lambda: lib53), None)),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                sampler_mod.QuantFuncH3ProgressiveSampler().sample(
                    model, dummy_guider, dummy_guider, sigmas, low_v, hi_v, split_step=1
                )
        self.assertIn("update.py --engine-only", str(ctx.exception))

    # C08
    def test_no_api_key_hidden_input(self):
        cls = sampler_mod.QuantFuncH3ProgressiveSampler
        self.assertFalse(cls.__name__.endswith("Loader"))
        spec = cls.INPUT_TYPES()
        for bucket in ("required", "optional", "hidden"):
            self.assertNotIn("api_key", spec.get(bucket, {}))

    def test_input_types_optional_sigmas_and_sampler_sockets(self):
        spec = sampler_mod.QuantFuncH3ProgressiveSampler.INPUT_TYPES()
        req = spec["required"]
        opt = spec["optional"]
        self.assertNotIn("sigmas", req)
        self.assertNotIn("sampler", req)
        self.assertIn("sigmas", opt)
        self.assertIn("sampler", opt)
        self.assertEqual(opt["sigmas"][0], "SIGMAS")
        self.assertEqual(opt["sampler"][0], "SAMPLER")
        # Widget order must stay invariant (noise_seed, split_step, upscale_method, upscale_model, sharpness)
        req_widgets = [k for k, v in req.items() if v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN") or isinstance(v[0], list)]
        opt_widgets = [k for k, v in opt.items() if v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN") or isinstance(v[0], list)]
        self.assertEqual(req_widgets, ["noise_seed", "split_step", "upscale_method"])
        self.assertEqual(opt_widgets, ["upscale_model", "sharpness"])

    def test_default_sampler_none_uses_lcm(self):
        fake_lib = _make_fake_57_handoff_lib()
        inner = _H3ModelWithAudioScale()
        model = _H3Patcher(inner)
        sigmas = torch.tensor([1.0, 0.8, 0.4, 0.0], dtype=torch.float32)
        seen_samplers = []
        ksampler_calls = []

        class _GuiderLow:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                seen_samplers.append(("low", sampler))
                callback(0, torch.full_like(latent_image, 0.25), latent_image, len(sigs) - 1)
                return latent_image

        class _GuiderHigh:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                seen_samplers.append(("high", sampler))
                callback(0, latent_image, latent_image, len(sigs) - 1)
                return latent_image

        fake_mods = _make_fake_comfy_modules()
        lcm_sentinel = SimpleNamespace(name="lcm")

        def _ksampler(name):
            ksampler_calls.append(name)
            return lcm_sentinel

        fake_mods["comfy.samplers"] = SimpleNamespace(ksampler=_ksampler)
        fake_mods["comfy"].samplers = fake_mods["comfy.samplers"]

        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()
        with (
            mock.patch.dict(sys.modules, fake_mods),
            mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
        ):
            node.sample(
                model=model,
                guider_low=_GuiderLow(),
                guider_high=_GuiderHigh(),
                sigmas=sigmas,
                latent_low=low_v,
                latent_high_template=hi_v,
                noise_seed=7,
                split_step=1,
                upscale_method="bilinear",
                sampler=None,
            )

        self.assertEqual(ksampler_calls, ["lcm"])
        self.assertEqual(seen_samplers, [("low", lcm_sentinel), ("high", lcm_sentinel)])

    def test_custom_sampler_passed_to_both_stages(self):
        fake_lib = _make_fake_57_handoff_lib()
        inner = _H3ModelWithAudioScale()
        model = _H3Patcher(inner)
        sigmas = torch.tensor([1.0, 0.8, 0.4, 0.0], dtype=torch.float32)
        seen_samplers = []
        ksampler_calls = []

        class _CustomEulerSampler:
            name = "euler"

            def sample(self, *args, **kwargs):
                return None

        custom_sampler = _CustomEulerSampler()

        class _GuiderLow:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                seen_samplers.append(("low", sampler))
                callback(0, torch.full_like(latent_image, 0.25), latent_image, len(sigs) - 1)
                return latent_image

        class _GuiderHigh:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                seen_samplers.append(("high", sampler))
                callback(0, latent_image, latent_image, len(sigs) - 1)
                return latent_image

        fake_mods = _make_fake_comfy_modules()

        def _ksampler(name):
            ksampler_calls.append(name)
            return SimpleNamespace(name=name)

        fake_mods["comfy.samplers"] = SimpleNamespace(ksampler=_ksampler)
        fake_mods["comfy"].samplers = fake_mods["comfy.samplers"]

        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()
        with (
            mock.patch.dict(sys.modules, fake_mods),
            mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
        ):
            node.sample(
                model=model,
                guider_low=_GuiderLow(),
                guider_high=_GuiderHigh(),
                sigmas=sigmas,
                latent_low=low_v,
                latent_high_template=hi_v,
                noise_seed=11,
                split_step=1,
                upscale_method="bilinear",
                sampler=custom_sampler,
            )

        self.assertEqual(ksampler_calls, [])
        self.assertEqual(len(seen_samplers), 2)
        self.assertIs(seen_samplers[0][1], custom_sampler)
        self.assertIs(seen_samplers[1][1], custom_sampler)

    def test_invalid_sampler_rejected(self):
        inner = _H3ModelWithAudioScale()
        model = _H3Patcher(inner)
        dummy_guider = SimpleNamespace(
            model_patcher=model,
            sample=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should fail before stage 1")),
        )
        valid_sig = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()

        with mock.patch.dict(sys.modules, _make_fake_comfy_modules()):
            for bad_sampler in ("lcm", 123, object(), SimpleNamespace(), SimpleNamespace(sample="not-callable")):
                with self.subTest(bad_sampler=bad_sampler):
                    with self.assertRaisesRegex(ValueError, "callable \\.sample"):
                        node.sample(
                            model=model,
                            guider_low=dummy_guider,
                            guider_high=dummy_guider,
                            sigmas=valid_sig,
                            latent_low=low_v,
                            latent_high_template=hi_v,
                            split_step=1,
                            sampler=bad_sampler,
                        )

    def test_sigmas_none_auto_fallback_4step_and_6step(self):
        fake_lib = _make_fake_57_handoff_lib()
        inner = _H3ModelWithAudioScale()
        model = _H3Patcher(inner)
        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()

        # Verify INPUT_TYPES tooltips document standard fallback (no stale curved_4step / two_stage_sharp)
        schema = sampler_mod.QuantFuncH3ProgressiveSampler.INPUT_TYPES()
        for tip_text in (
            schema["required"]["split_step"][1]["tooltip"],
            schema["optional"]["sigmas"][1]["tooltip"],
        ):
            self.assertIn("standard", tip_text)
            self.assertNotIn("curved_4step", tip_text)
            self.assertNotIn("two_stage_sharp", tip_text)

        sched_table = {
            ("4", "standard"): [1.0, 0.90, 0.72, 0.38, 0.0],
            ("6", "standard"): [1.0, 0.94, 0.85, 0.70, 0.42, 0.14, 0.0],
        }

        for split_step, exp_steps, exp_sched in (
            (1, "4", "standard"),
            (2, "4", "standard"),
            (3, "6", "standard"),
            (4, "6", "standard"),
        ):
            with self.subTest(split_step=split_step, exp_steps=exp_steps, exp_sched=exp_sched):
                sched_calls = []
                stage_sigmas = {}

                def _fake_compute(m, steps="6", schedule="standard"):
                    sched_calls.append((m, steps, schedule))
                    return list(sched_table[(steps, schedule)])

                class _GuiderLow:
                    model_patcher = model

                    def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                        stage_sigmas["low"] = sigs.clone()
                        callback(split_step - 1, torch.full_like(latent_image, 0.25), latent_image, len(sigs) - 1)
                        return latent_image

                class _GuiderHigh:
                    model_patcher = model

                    def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                        stage_sigmas["high"] = sigs.clone()
                        callback(len(sigs) - 2, latent_image, latent_image, len(sigs) - 1)
                        return latent_image

                with (
                    mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
                    mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
                    mock.patch.object(
                        sampler_mod,
                        "_import_flex_scheduler",
                        return_value=SimpleNamespace(compute_sigmas_list=_fake_compute),
                    ),
                ):
                    node.sample(
                        model=model,
                        guider_low=_GuiderLow(),
                        guider_high=_GuiderHigh(),
                        sigmas=None,
                        latent_low=low_v,
                        latent_high_template=hi_v,
                        noise_seed=19,
                        split_step=split_step,
                        upscale_method="bilinear",
                    )

                self.assertEqual(sched_calls, [(model, exp_steps, exp_sched)])
                ref = torch.tensor(sched_table[(exp_steps, exp_sched)], dtype=torch.float32, device="cpu")
                self.assertEqual(stage_sigmas["low"].dtype, torch.float32)
                self.assertEqual(stage_sigmas["low"].device.type, "cpu")
                self.assertTrue(torch.equal(stage_sigmas["low"], ref[: split_step + 1]))
                self.assertTrue(torch.equal(stage_sigmas["high"], ref[split_step:]))

        # Invalid split_step with sigmas=None fails fast before invoking scheduler
        called_on_bad = []
        dummy_guider = SimpleNamespace(model_patcher=model, sample=lambda *a, **k: None)
        with (
            mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
            mock.patch.object(
                sampler_mod,
                "_import_flex_scheduler",
                return_value=SimpleNamespace(compute_sigmas_list=lambda *a, **k: called_on_bad.append((a, k))),
            ),
        ):
            for bad_split in (0, -1, True):
                with self.assertRaises(ValueError):
                    node.sample(
                        model=model,
                        guider_low=dummy_guider,
                        guider_high=dummy_guider,
                        sigmas=None,
                        latent_low=low_v,
                        latent_high_template=hi_v,
                        split_step=bad_split,
                    )
        self.assertEqual(called_on_bad, [])

    def test_sigmas_none_missing_flex_scheduler_raises_runtime_error(self):
        inner = _H3ModelWithAudioScale()
        model = _H3Patcher(inner)
        dummy_guider = SimpleNamespace(
            model_patcher=model,
            sample=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should fail before stage 1")),
        )
        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()

        for bad_mod in (None, SimpleNamespace(), SimpleNamespace(compute_sigmas_list="not-callable")):
            with self.subTest(bad_mod=bad_mod):
                with (
                    mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
                    mock.patch.object(sampler_mod, "_import_flex_scheduler", return_value=bad_mod),
                ):
                    with self.assertRaisesRegex(RuntimeError, "qf_h3_flex_scheduler"):
                        node.sample(
                            model=model,
                            guider_low=dummy_guider,
                            guider_high=dummy_guider,
                            sigmas=None,
                            latent_low=low_v,
                            latent_high_template=hi_v,
                            split_step=2,
                        )

    def test_unmocked_import_flex_scheduler_and_default_sigmas_integration(self):
        # Directly exercise real _import_flex_scheduler() without mocking it
        real_flex = sampler_mod._import_flex_scheduler()
        self.assertIsNotNone(real_flex)
        self.assertTrue(callable(getattr(real_flex, "compute_sigmas_list", None)))

        # Build a live model_sampling stub supporting percent_to_sigma + sigma_max
        inner = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0)
        inner.model_sampling.sigma_max = 1.0
        inner.model_sampling.percent_to_sigma = lambda p: max(0.0, 1.0 - float(p))
        model = _H3Patcher(inner)
        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}
        node = sampler_mod.QuantFuncH3ProgressiveSampler()

        # 1) Pure-Python standard path (split_step=3 -> 6-step standard) completely unmocked scheduler
        fake_lib_handoff = _make_fake_57_handoff_lib()
        obs_6 = {}

        class _GuiderLow6:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                obs_6["low"] = sigs.clone()
                callback(2, torch.full_like(latent_image, 0.25), latent_image, len(sigs) - 1)
                return latent_image

        class _GuiderHigh6:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                obs_6["high"] = sigs.clone()
                callback(len(sigs) - 2, latent_image, latent_image, len(sigs) - 1)
                return latent_image

        with (
            mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
            mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib_handoff),
        ):
            node.sample(
                model=model,
                guider_low=_GuiderLow6(),
                guider_high=_GuiderHigh6(),
                sigmas=None,
                latent_low=low_v,
                latent_high_template=hi_v,
                noise_seed=23,
                split_step=3,
                upscale_method="bilinear",
            )
        ref_6 = torch.tensor(
            real_flex.compute_sigmas_list(model, steps="6", schedule="standard"),
            dtype=torch.float32,
            device="cpu",
        )
        ref_6_sharp = torch.tensor(
            real_flex.compute_sigmas_list(model, steps="6", schedule="two_stage_sharp"),
            dtype=torch.float32,
            device="cpu",
        )
        self.assertTrue(torch.equal(obs_6["low"], ref_6[:4]))
        self.assertTrue(torch.equal(obs_6["high"], ref_6[3:]))
        # Mutation guard: must use standard, NOT stale two_stage_sharp
        self.assertFalse(torch.equal(obs_6["low"], ref_6_sharp[:4]))

        # 2) Pure-Python 4-step standard path (split_step=1 & split_step=2 <= 2 -> 4-step standard, zero native mode=0 calls)
        native_mode0_calls = []

        def _guard_no_mode0_prog(params_ptr):
            p = params_ptr.contents
            if int(p.mode) == 0:
                native_mode0_calls.append(int(p.curve_preset))
                raise AssertionError("sigmas=None 4-step fallback must use pure-Python 'standard', not native curved_4step")
            return fake_lib_handoff.qf_enhance_progressive_step(params_ptr)

        guarded_lib = SimpleNamespace(
            qf_enhance_plan_regions=lambda _p: 0,
            qf_enhance_crop_regions=lambda _p: 0,
            qf_enhance_stitch_regions=lambda _p: 0,
            qf_enhance_progressive_step=_guard_no_mode0_prog,
            qf_last_error=lambda: b"",
        )
        ref_4 = torch.tensor(
            real_flex.compute_sigmas_list(model, steps="4", schedule="standard"),
            dtype=torch.float32,
            device="cpu",
        )
        ref_4_simple = torch.tensor(
            real_flex.compute_sigmas_list(model, steps="4", schedule="simple"),
            dtype=torch.float32,
            device="cpu",
        )
        for sp_4 in (1, 2):
            obs_4 = {}

            class _GuiderLow4:
                model_patcher = model

                def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                    obs_4["low"] = sigs.clone()
                    callback(sp_4 - 1, torch.full_like(latent_image, 0.25), latent_image, len(sigs) - 1)
                    return latent_image

            class _GuiderHigh4:
                model_patcher = model

                def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                    obs_4["high"] = sigs.clone()
                    callback(len(sigs) - 2, latent_image, latent_image, len(sigs) - 1)
                    return latent_image

            with (
                mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
                mock.patch.dict(sys.modules, {"qf_h3_flex_scheduler": real_flex}),
                mock.patch.object(real_flex, "_require_enhance_lib", return_value=guarded_lib),
                mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=guarded_lib),
            ):
                node.sample(
                    model=model,
                    guider_low=_GuiderLow4(),
                    guider_high=_GuiderHigh4(),
                    sigmas=None,
                    latent_low=low_v,
                    latent_high_template=hi_v,
                    noise_seed=29,
                    split_step=sp_4,
                    upscale_method="bilinear",
                )
            self.assertTrue(torch.equal(obs_4["low"], ref_4[: sp_4 + 1]))
            self.assertTrue(torch.equal(obs_4["high"], ref_4[sp_4:]))
            # Mutation guard: must use standard, NOT simple
            self.assertFalse(torch.equal(obs_4["high"], ref_4_simple[sp_4:]))
        self.assertEqual(native_mode0_calls, [])

    def test_shared_model_refine_steps_split_matrix_restore_and_isolation(self):
        """Global refine_steps splits cleanly across Stage 1/2 for shared model, restores on error, ignores independent loaders."""
        fake_lib = _make_fake_57_handoff_lib()
        node = sampler_mod.QuantFuncH3ProgressiveSampler()

        def _run_case(total_steps, split_step, *, low_nested, init_steps=None, init_pct=None, init_anchor=None,
                      env_patch=None, independent_models=False, fail_stage=None):
            inner_low = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0)
            inner_high = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0) if independent_models else inner_low
            if init_steps is not None:
                inner_low._qf_refine_steps = init_steps
            if init_pct is not None:
                inner_low._qf_refine_step_pct = init_pct
            if init_anchor is not None:
                inner_low._qf_refine_step_anchor = init_anchor
            if independent_models:
                inner_high._qf_refine_steps = 1
                inner_high._qf_refine_step_pct = None
                inner_high._qf_refine_step_anchor = "last"

            patcher_low = _H3Patcher(inner_low)
            patcher_high = _H3Patcher(inner_high)
            sigmas = torch.linspace(1.0, 0.0, total_steps + 1, dtype=torch.float32)

            if low_nested:
                low_lat = {"samples": sampler_mod._make_nested((torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 8, 16, 4)))}
                hi_lat = {"samples": sampler_mod._make_nested((torch.zeros(1, 24, 2, 16, 16), torch.zeros(1, 8, 16, 4)))}
            else:
                low_lat = {"samples": torch.zeros(1, 24, 2, 8, 8)}
                hi_lat = {"samples": torch.zeros(1, 24, 2, 16, 16)}

            seen = {}

            class _GLow:
                model_patcher = patcher_low

                def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                    seen["s1"] = (
                        getattr(inner_low, "_qf_refine_steps", None),
                        getattr(inner_low, "_qf_refine_step_pct", None),
                        getattr(inner_low, "_qf_refine_step_anchor", None),
                    )
                    if fail_stage == 1:
                        raise RuntimeError("injected stage1 failure")
                    callback(split_step - 1, latent_image, latent_image, len(sigs) - 1)
                    return latent_image

            class _GHigh:
                model_patcher = patcher_high

                def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                    seen["s2"] = (
                        getattr(inner_high, "_qf_refine_steps", None),
                        getattr(inner_high, "_qf_refine_step_pct", None),
                        getattr(inner_high, "_qf_refine_step_anchor", None),
                    )
                    if fail_stage == 2:
                        raise RuntimeError("injected stage2 failure")
                    callback(len(sigs) - 2, latent_image, latent_image, len(sigs) - 1)
                    return latent_image

            env_cm = mock.patch.dict(os.environ, env_patch or {}, clear=False)
            with (
                env_cm,
                mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
                mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
            ):
                if not env_patch or "QF_REFINE_STEP_PCT" not in env_patch:
                    os.environ.pop("QF_REFINE_STEP_PCT", None)
                if not env_patch or "QF_REFINE_STEP_ANCHOR" not in env_patch:
                    os.environ.pop("QF_REFINE_STEP_ANCHOR", None)
                node.sample(
                    model=patcher_low,
                    guider_low=_GLow(),
                    guider_high=_GHigh(),
                    sigmas=sigmas,
                    latent_low=low_lat,
                    latent_high_template=hi_lat,
                    noise_seed=11,
                    split_step=split_step,
                    upscale_method="bilinear",
                )
            return seen, inner_low, inner_high

        # 1) Core split matrix: 2+2 R=2 first, 3+3 R=3 first, 3+3 R=1 first, 3+3 R=4 first, 3+3 R=2 last/auto-AV/auto-video, R=0
        cases = [
            ("2+2_R2_first", 4, 2, True, 2, None, "first", (2, None, "first"), (0, None, "first")),
            ("3+3_R3_first", 6, 3, True, 3, None, "first", (3, None, "first"), (0, None, "first")),
            ("3+3_R1_first", 6, 3, True, 1, None, "first", (1, None, "first"), (0, None, "first")),
            ("3+3_R4_first", 6, 3, True, 4, None, "first", (3, None, "first"), (1, None, "first")),
            ("3+3_R2_last", 6, 3, True, 2, None, "last", (0, None, "last"), (2, None, "last")),
            ("3+3_R4_last", 6, 3, True, 4, None, "last", (1, None, "last"), (3, None, "last")),
            ("3+3_R2_auto_av", 6, 3, True, 2, None, "auto", (0, None, "last"), (2, None, "last")),
            ("3+3_R2_auto_video", 6, 3, False, 2, None, "auto", (2, None, "first"), (0, None, "first")),
            ("3+3_R0_first", 6, 3, True, 0, None, "first", (0, None, "first"), (0, None, "first")),
            ("3+3_legacy_pct50_first", 6, 3, True, None, 50.0, "first", (3, None, "first"), (0, None, "first")),
        ]
        for label, tot, sp, av, rs, rpct, anc, want_s1, want_s2 in cases:
            with self.subTest(case=label):
                seen, inner_low, _ = _run_case(tot, sp, low_nested=av, init_steps=rs, init_pct=rpct, init_anchor=anc)
                self.assertEqual(seen["s1"], want_s1)
                self.assertEqual(seen["s2"], want_s2)
                # Original attributes 100% restored after sample()
                self.assertEqual(getattr(inner_low, "_qf_refine_steps", None), rs)
                self.assertEqual(getattr(inner_low, "_qf_refine_step_pct", None), rpct)
                self.assertEqual(getattr(inner_low, "_qf_refine_step_anchor", None), anc)

        # 2) Env-var fallback on model without explicit refine attrs (restores deleted attrs cleanly)
        seen_env, inner_env, _ = _run_case(
            6, 3, low_nested=True,
            env_patch={"QF_REFINE_STEP_PCT": "50", "QF_REFINE_STEP_ANCHOR": "first"},
        )
        self.assertEqual(seen_env["s1"], (3, None, "first"))
        self.assertEqual(seen_env["s2"], (0, None, "first"))
        self.assertFalse(hasattr(inner_env, "_qf_refine_steps"))
        self.assertFalse(hasattr(inner_env, "_qf_refine_step_pct"))
        self.assertFalse(hasattr(inner_env, "_qf_refine_step_anchor"))

        # 3) Exception in Stage 1 or Stage 2 still restores original attributes
        for fail_st in (1, 2):
            with self.subTest(fail_stage=fail_st):
                inner_err = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0)
                inner_err._qf_refine_steps = 3
                inner_err._qf_refine_step_pct = None
                inner_err._qf_refine_step_anchor = "first"
                patcher_err = _H3Patcher(inner_err)
                sigmas = torch.linspace(1.0, 0.0, 7, dtype=torch.float32)
                low_v = {"samples": torch.zeros(1, 24, 2, 8, 8)}
                hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16)}

                class _GLowErr:
                    model_patcher = patcher_err

                    def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                        if fail_st == 1:
                            raise RuntimeError("boom s1")
                        callback(2, latent_image, latent_image, len(sigs) - 1)
                        return latent_image

                class _GHighErr:
                    model_patcher = patcher_err

                    def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                        raise RuntimeError("boom s2")

                with (
                    mock.patch.dict(sys.modules, _make_fake_comfy_modules()),
                    mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
                    self.assertRaisesRegex(RuntimeError, "boom"),
                ):
                    node.sample(
                        model=patcher_err, guider_low=_GLowErr(), guider_high=_GHighErr(),
                        sigmas=sigmas, latent_low=low_v, latent_high_template=hi_v,
                        noise_seed=7, split_step=3, upscale_method="bilinear",
                    )
                self.assertEqual(inner_err._qf_refine_steps, 3)
                self.assertIsNone(inner_err._qf_refine_step_pct)
                self.assertEqual(inner_err._qf_refine_step_anchor, "first")

        # 4) Independent loaders (mm_low is not mm_high) are NOT split
        seen_ind, inner_ind_low, inner_ind_high = _run_case(
            6, 3, low_nested=True, init_steps=2, init_anchor="first", independent_models=True
        )
        self.assertEqual(seen_ind["s1"], (2, None, "first"))
        self.assertEqual(seen_ind["s2"], (1, None, "last"))
        self.assertEqual(inner_ind_low._qf_refine_steps, 2)
        self.assertEqual(inner_ind_high._qf_refine_steps, 1)

    def test_progressive_sampler_passes_keep_patchers(self):
        """C08-P: sample() passes keep_patchers=(model,) through upscale_video_latent to reclaim_comfy_vram_for_stage."""
        qfc = _load_module("qf_capi_c08_test", PLUGIN_ROOT / "qf_capi.py")
        qfe = _load_module("qf_engine_c08_test", PLUGIN_ROOT / "qf_engine.py")
        up_mod = _load_module("qf_h3_latent_upscaler_c08_test", PLUGIN_ROOT / "qf_h3_latent_upscaler.py")
        up_mod.clear_native_upscaler_cache()

        fake_lib = _make_fake_57_handoff_lib()
        reclaim_calls = []

        class _UpscalerLib:
            def qf_version(self):
                return b"0.0.29"

            def qf_auth_configure(self, _c):
                return qfc.QF_OK

            def qf_last_error(self):
                return b""

            def qf_default_upscaler_create_params(self):
                return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

            def qf_default_upscaler_run_params(self):
                return qfc.QFUpscalerRunParams(struct_size=ctypes.sizeof(qfc.QFUpscalerRunParams))

            def qf_upscaler_estimate_vram(self, _p, est_ptr):
                est = ctypes.cast(est_ptr, ctypes.POINTER(qfc.QFVramEstimate)).contents
                est.resident_weight_bytes = 64 * 1024 * 1024
                est.working_set_floor_bytes = 32 * 1024 * 1024
                return qfc.QF_OK

            def qf_upscaler_create(self, _p, out_h):
                out_h._obj.value = 0x9101
                return qfc.QF_OK

            def qf_upscaler_run(self, _h, r_ptr):
                rp = ctypes.cast(r_ptr, ctypes.POINTER(qfc.QFUpscalerRunParams)).contents
                b, c, t, _ih, _iw = (int(rp.in_dims[i]) for i in range(5))
                shape = (b, c, t, int(rp.target_latent_h), int(rp.target_latent_w))
                buf = torch.zeros(shape, dtype=torch.float32).contiguous()
                ctypes.memmove(int(rp.latent_out), int(buf.data_ptr()), min(int(rp.latent_out_capacity), int(buf.numel()) * 4))
                return qfc.QF_OK

            def qf_upscaler_destroy(self, _h):
                return

        up_lib = _UpscalerLib()
        inner = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0, noise_scale=1.0)
        model = _H3Patcher(inner)
        sigmas = torch.linspace(1.0, 0.0, 4, dtype=torch.float32)
        low_v = {"samples": torch.zeros(1, 24, 2, 8, 8, dtype=torch.float32)}
        hi_v = {"samples": torch.zeros(1, 24, 2, 16, 16, dtype=torch.float32)}

        class _GLow:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                callback(0, latent_image, latent_image, len(sigs) - 1)
                return latent_image

        class _GHigh:
            model_patcher = model

            def sample(self, noise, latent_image, sampler, sigs, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                callback(len(sigs) - 2, latent_image, latent_image, len(sigs) - 1)
                return latent_image

        fake_dev = SimpleNamespace(type="cuda", index=0)
        fake_comfy = _make_fake_comfy_modules()
        fake_comfy["comfy.model_management"].get_torch_device = lambda: fake_dev
        fake_comfy["comfy.model_management"].soft_empty_cache = lambda: None
        orig_tensor_to = torch.Tensor.to
        orig_empty = torch.empty

        def _patched_to(self_t, *args, **kwargs):
            if args and getattr(args[0], "type", None) == "cuda":
                args = ("cpu",) + args[1:]
            if getattr(kwargs.get("device"), "type", None) == "cuda":
                kwargs = dict(kwargs, device="cpu")
            return orig_tensor_to(self_t, *args, **kwargs)

        def _patched_empty(*args, **kwargs):
            dev_kw = kwargs.get("device")
            if getattr(dev_kw, "type", None) == "cuda" or (isinstance(dev_kw, str) and dev_kw.startswith("cuda")):
                kwargs = dict(kwargs, device="cpu")
            return orig_empty(*args, **kwargs)

        try:
            with (
                mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.dict(sys.modules, fake_comfy),
                mock.patch.object(torch.Tensor, "to", _patched_to),
                mock.patch.object(torch, "empty", _patched_empty),
                mock.patch.object(sampler_mod, "_require_enhance_lib", return_value=fake_lib),
                mock.patch.object(sampler_mod, "_import_qf_modules", return_value=(qfe, None, up_mod)),
                mock.patch.object(up_mod, "resolve_latent_upscale_model_path", return_value="/tmp/h3_upscaler_test.safetensors"),
                mock.patch.object(up_mod, "_get_minimax_norm_stats", return_value=(torch.zeros(1, 24, 1, 1, 1), torch.ones(1, 24, 1, 1, 1))),
                mock.patch.object(up_mod, "_qfe", qfe),
                mock.patch.object(up_mod, "_qfc", qfc),
                mock.patch.object(qfe, "has_ready_so", return_value=True),
                mock.patch.object(qfe, "load_lib", return_value=up_lib),
                mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                mock.patch.object(
                    qfe,
                    "reclaim_comfy_vram_for_stage",
                    side_effect=lambda need, dev, keep_patchers=None: reclaim_calls.append((need, dev, keep_patchers)),
                ),
            ):
                sampler_mod.QuantFuncH3ProgressiveSampler().sample(
                    model=model,
                    guider_low=_GLow(),
                    guider_high=_GHigh(),
                    sigmas=sigmas,
                    latent_low=low_v,
                    latent_high_template=hi_v,
                    noise_seed=11,
                    split_step=1,
                    upscale_method="bilinear",
                    upscale_model="minimax_h3_upscaler.safetensors",
                    sharpness=1,
                )
        finally:
            up_mod.clear_native_upscaler_cache()

        self.assertTrue(reclaim_calls, "reclaim_comfy_vram_for_stage must be called during upscaler reclaim")
        self.assertTrue(
            any(kp is not None and model in kp for _need, _dev, kp in reclaim_calls),
            f"expected model in keep_patchers, got {reclaim_calls!r}",
        )

    def test_ends_anchor_exact_and_overflow_split(self):
        """UT-A2-12: Exact global Ends split (Cases 1-4), Case 5 overflow fallback, and v0.0.30 default split."""
        qfe_mod = _load_module("qf_engine_ends_split_test", PLUGIN_ROOT / "qf_engine.py")

        def _split(s1, s2, r=None, anc="ends", *, eng_ver=None, has_default=False):
            m = _H3ModelWithAudioScale(shift=12.0, audio_shift=3.0)
            m._qf_refine_steps = r
            m._qf_refine_step_pct = None
            m._qf_refine_step_anchor = anc
            m._ENGINE_HAS_DEFAULT_REFINE = has_default
            if eng_ver is not None:
                m._qf = SimpleNamespace(lib=SimpleNamespace(qf_version=lambda: eng_ver))
            with mock.patch.object(sampler_mod, "_import_qf_modules", return_value=(None, qfe_mod, None)):
                return sampler_mod._plan_shared_model_refine_split(
                    m, m, s1 + s2, s1, low_nested=True
                )

        # Case 1 (exact non-overflow)
        self.assertEqual(_split(3, 3, 2, "ends"), ((1, "first"), (1, "last")))
        self.assertEqual(_split(3, 3, 1, "ends"), ((0, "first"), (1, "last")))
        self.assertEqual(_split(2, 4, 4, "ends"), ((2, "first"), (2, "last")))
        self.assertEqual(_split(4, 2, 4, "ends"), ((2, "first"), (2, "last")))
        self.assertEqual(_split(3, 3, 0, "ends"), ((0, "first"), (0, "last")))
        # Case 2 (full refine)
        self.assertEqual(_split(3, 3, 6, "ends"), ((3, "first"), (3, "last")))
        # Case 3 (exact left overflow) & Case 4 (exact right overflow)
        self.assertEqual(_split(1, 5, 4, "ends"), ((1, "first"), (3, "ends")))
        self.assertEqual(_split(5, 1, 5, "ends"), ((4, "ends"), (1, "last")))
        # Case 5 (inexpressible overflow endpoint-preserving fallback)
        self.assertEqual(_split(1, 5, 5, "ends"), ((1, "first"), (4, "last")))
        self.assertEqual(_split(5, 1, 4, "ends"), ((3, "first"), (1, "last")))
        # Engine 0.0.30 default split (no explicit refine attrs) vs 0.0.29 returning None
        self.assertEqual(_split(3, 3, None, "auto", eng_ver=b"0.0.30", has_default=True), ((1, "first"), (1, "last")))
        self.assertEqual(_split(2, 2, None, "auto", eng_ver=b"0.0.30", has_default=True), ((1, "first"), (1, "last")))
        self.assertIsNone(_split(3, 3, None, "auto", eng_ver=b"0.0.29", has_default=True))
        # Explicit steps with auto anchor follow engine version (including 2+2 double-sampling refine_steps=2)
        self.assertEqual(_split(3, 3, 2, "auto", eng_ver=b"0.0.30"), ((1, "first"), (1, "last")))
        self.assertEqual(_split(3, 3, 2, "auto", eng_ver=b"0.0.29"), ((0, "last"), (2, "last")))
        self.assertEqual(_split(2, 2, 2, "auto", eng_ver=b"0.0.30"), ((1, "first"), (1, "last")))
        self.assertEqual(_split(2, 2, 2, "auto", eng_ver=b"0.0.29"), ((0, "last"), (2, "last")))
        # Explicit 'ends' fails closed upfront on real/versioned Engine < 0.0.30 when global_r > 0
        for s1_bad, s2_bad, r_bad in ((3, 3, 2), (1, 5, 4)):
            with self.assertRaisesRegex(RuntimeError, r"0\.0\.30"):
                _split(s1_bad, s2_bad, r_bad, "ends", eng_ver=b"0.0.29")
        # Safe suppression: explicit r=0 with 'ends' on 0.0.29 does not raise
        self.assertEqual(_split(3, 3, 0, "ends", eng_ver=b"0.0.29"), ((0, "first"), (0, "last")))
        # Global qfe._LIB isolation: engine-less stub model must NOT inherit global _LIB=0.0.30
        with mock.patch.object(qfe_mod, "_LIB", SimpleNamespace(qf_version=lambda: b"0.0.30")):
            self.assertEqual(_split(3, 3, 2, "auto", eng_ver=None), ((0, "last"), (2, "last")))
            self.assertIsNone(_split(3, 3, None, "auto", eng_ver=None, has_default=True))
        # Invalid anchor fails closed with CA_OPT_RANC instead of silent fallback overwrite
        with self.assertRaisesRegex(ValueError, "CA_OPT_RANC"):
            _split(3, 3, 2, "bogus", eng_ver=b"0.0.30")
        with self.assertRaisesRegex(ValueError, "CA_OPT_RANC"):
            _split(3, 3, 2, "", eng_ver=b"0.0.30")


class TestMutations(unittest.TestCase):
    # M-C6
    def test_mutation_hardcoded_audio_scale_one_caught(self):
        orig = SAMPLER_PATH.read_text(encoding="utf-8")
        target = 'raw_audio_scale = getattr(ms, "audio_scale", 1.0) if ms is not None else 1.0'
        self.assertIn(target, orig)
        mutated = orig.replace(target, "raw_audio_scale = 1.0", 1)
        self.assertNotEqual(mutated, orig)

        mut_mod = types.ModuleType("qf_h3_progressive_sampler_mutated")
        mut_mod.__file__ = str(SAMPLER_PATH)
        exec(compile(mutated, str(SAMPLER_PATH), "exec"), mut_mod.__dict__)
        with mock.patch.object(sys.modules[__name__], "sampler_mod", mut_mod):
            with self.assertRaises(AssertionError):
                TestProgressiveSampler("test_handoff_av_parity_with_h3_process_latent_in_audio_scale_4").debug()

    def test_mutation_dropping_sampler_passthrough_caught(self):
        orig = SAMPLER_PATH.read_text(encoding="utf-8")
        target = 'active_sampler = csamplers.ksampler("lcm") if sampler is None else sampler'
        self.assertIn(target, orig)
        mutated = orig.replace(target, 'active_sampler = csamplers.ksampler("lcm")', 1)
        self.assertNotEqual(mutated, orig)

        mut_mod = types.ModuleType("qf_h3_progressive_sampler_mutated_sampler")
        mut_mod.__file__ = str(SAMPLER_PATH)
        exec(compile(mutated, str(SAMPLER_PATH), "exec"), mut_mod.__dict__)
        with mock.patch.object(sys.modules[__name__], "sampler_mod", mut_mod):
            with self.assertRaises(AssertionError):
                TestProgressiveSampler("test_custom_sampler_passed_to_both_stages").debug()

    def test_mutation_dropping_stage2_refine_split_caught(self):
        orig = SAMPLER_PATH.read_text(encoding="utf-8")
        target = "s2_refine = refine_split[1] if refine_split is not None else None"
        self.assertIn(target, orig)
        mutated = orig.replace(target, "s2_refine = None", 1)
        self.assertNotEqual(mutated, orig)

        mut_mod = types.ModuleType("qf_h3_progressive_sampler_mutated_refine")
        mut_mod.__file__ = str(SAMPLER_PATH)
        exec(compile(mutated, str(SAMPLER_PATH), "exec"), mut_mod.__dict__)
        with mock.patch.object(sys.modules[__name__], "sampler_mod", mut_mod):
            with self.assertRaises(AssertionError):
                TestProgressiveSampler("test_shared_model_refine_steps_split_matrix_restore_and_isolation").debug()

    # M-C08
    def test_mutation_dropping_keep_patchers_caught(self):
        orig = SAMPLER_PATH.read_text(encoding="utf-8")
        target = "keep_patchers = (high_patcher,) if high_patcher is not None else (model,)"
        self.assertIn(target, orig)
        mutated = orig.replace(target, "keep_patchers = None", 1)
        self.assertNotEqual(mutated, orig)

        mut_mod = types.ModuleType("qf_h3_progressive_sampler_mutated_keep_patchers")
        mut_mod.__file__ = str(SAMPLER_PATH)
        exec(compile(mutated, str(SAMPLER_PATH), "exec"), mut_mod.__dict__)
        with mock.patch.object(sys.modules[__name__], "sampler_mod", mut_mod):
            with self.assertRaises(AssertionError):
                TestProgressiveSampler("test_progressive_sampler_passes_keep_patchers").debug()

    # UT-A2-M5
    def test_mutation_ends_split_and_overflow_fallback_caught(self):
        orig = SAMPLER_PATH.read_text(encoding="utf-8")
        for label, old, new in (
            ("drop_ends_choice", 'if norm_anc in ("first", "last", "ends"):', 'if norm_anc in ("first", "last"):'),
            ("break_case3_left_overflow", '            return ((s1_total, "first"), (r - s1_total, "ends"))', '            return ((s1_total, "first"), (r - s1_total, "last"))'),
            ("break_case5_right_overflow", '        return ((r - s2_total, "first"), (s2_total, "last"))', '        return ((r - s2_total, "ends"), (s2_total, "last"))'),
            ("break_auto_to_ends", "    elif supports_v030:", "    elif False:"),
            ("drop_v030_ends_gate", 'if norm_anc == "ends" and global_r > 0 and is_real_or_ver and not supports_v030:', "if False:"),
            ("leak_global_lib", "supports_v030 = bool(lib is not None and callable(supports_v030_fn) and supports_v030_fn(lib))", "supports_v030 = bool(callable(supports_v030_fn) and supports_v030_fn(lib))"),
            ("swallow_invalid_anchor", "        if not isinstance(cand_anc, str) or cand_anc.strip().lower() not in valid_ancs:", "        if False:"),
        ):
            with self.subTest(mutant=label):
                self.assertIn(old, orig)
                mut_mod = types.ModuleType(f"qf_h3_prog_mut_{label}")
                mut_mod.__file__ = str(SAMPLER_PATH)
                exec(compile(orig.replace(old, new, 1), str(SAMPLER_PATH), "exec"), mut_mod.__dict__)
                with mock.patch.object(sys.modules[__name__], "sampler_mod", mut_mod):
                    with self.assertRaises((AssertionError, RuntimeError, ValueError)):
                        TestProgressiveSampler("test_ends_anchor_exact_and_overflow_split").debug()

    def test_package_import_marks_neural_upscaled_storage_in_package_and_top_namespaces(self):
        """Regression: when loaded as ComfyUI custom-node package, _mark_neural_upscaled_storage marks package qf_image_cas."""
        pkg_name = "_qf_fake_pkg_cas_test"
        pkg_mod = types.ModuleType(pkg_name)
        pkg_mod.__path__ = [str(PLUGIN_ROOT)]

        pkg_marks = []
        top_marks = []
        pkg_cas = types.ModuleType(f"{pkg_name}.qf_image_cas")
        pkg_cas.mark_neural_upscaled_tensor = lambda t: pkg_marks.append(t)
        top_cas = types.ModuleType("qf_image_cas")
        top_cas.mark_neural_upscaled_tensor = lambda t: top_marks.append(t)

        # Load progressive sampler inside fake package namespace
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.qf_h3_progressive_sampler", str(SAMPLER_PATH))
        pkg_sampler = importlib.util.module_from_spec(spec)
        pkg_sampler.__package__ = pkg_name
        spec.loader.exec_module(pkg_sampler)

        sentinel = object()
        # (a) Package-only: top-level qf_image_cas blocked (ModuleNotFoundError) -> package qf_image_cas MUST be marked!
        with mock.patch.dict(
            sys.modules,
            {
                pkg_name: pkg_mod,
                f"{pkg_name}.qf_image_cas": pkg_cas,
                f"{pkg_name}.qf_h3_progressive_sampler": pkg_sampler,
                "qf_image_cas": None,
            },
        ):
            pkg_sampler._mark_neural_upscaled_storage(sentinel)
        self.assertEqual(pkg_marks, [sentinel])
        self.assertEqual(top_marks, [])

        # (b) Dual-namespace: both package & top-level qf_image_cas present -> BOTH registries marked!
        pkg_marks.clear()
        top_marks.clear()
        with mock.patch.dict(
            sys.modules,
            {
                pkg_name: pkg_mod,
                f"{pkg_name}.qf_image_cas": pkg_cas,
                f"{pkg_name}.qf_h3_progressive_sampler": pkg_sampler,
                "qf_image_cas": top_cas,
            },
        ):
            pkg_sampler._mark_neural_upscaled_storage(sentinel)
        self.assertEqual(pkg_marks, [sentinel])
        self.assertEqual(top_marks, [sentinel])


if __name__ == "__main__":
    unittest.main()
