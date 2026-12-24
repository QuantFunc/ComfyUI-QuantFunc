#!/usr/bin/env python3
"""Unit, contract, provenance, and mutation tests for audio reference condition selection.

Covers U9, U10, U12, U13 and real source-mutation kills M4, M5, M6, M7, M10.
Runs pure-CPU (no GPU / no native build required) via:
  COMFY_ROOT=/path/to/ComfyUI CUDA_VISIBLE_DEVICES="" python3 -B tests/cond_select_audio_test.py
"""

from __future__ import annotations

import ast
import ctypes
import gc
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import weakref

import torch

ROOT = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402

import qf_cond_select as qfcs  # noqa: E402
import qf_cond_select_audio as qfcsa  # noqa: E402
import qf_engine as qfe  # noqa: E402


def _find_comfy_root() -> Path:
    env = os.environ.get("COMFY_ROOT")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    cand = ROOT.parents[1] / "ComfyUI"
    if cand.is_dir():
        return cand
    raise RuntimeError("COMFY_ROOT is required for pure-CPU audio condition-select tests")


def _load_plugin_pkg(alias: str = "qfn_audio_cs_test_pkg"):
    comfy_root = _find_comfy_root()
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    if "comfy.cli_args" not in sys.modules:
        saved_argv = sys.argv[:]
        try:
            sys.argv = [saved_argv[0], "--cpu"]
            import comfy.cli_args  # noqa: PLC0415
        finally:
            sys.argv = saved_argv
    else:
        import comfy.cli_args  # noqa: PLC0415
    comfy.cli_args.args.cpu = True
    import comfy.conds  # noqa: F401, PLC0415
    import comfy.model_base  # noqa: F401, PLC0415
    import comfy.sd  # noqa: F401, PLC0415
    import comfy.supported_models  # noqa: F401, PLC0415

    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(
        alias,
        str(ROOT / "__init__.py"),
        submodule_search_locations=[str(ROOT)],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[alias] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _exec_mutated_module(src_path: Path, old: str, new: str, *, pkg_name: str, mod_name: str):
    rel_name = src_path.name
    candidates = [src_path] + [ROOT / sub for sub in LEGACY_TO_SUBMODULES.get(rel_name, ())]
    chosen = None
    src = ""
    for cand in candidates:
        if not cand.is_file():
            continue
        txt = cand.read_text(encoding="utf-8")
        if old in txt:
            chosen = cand
            src = txt
            break
    if chosen is None:
        raise AssertionError(f"Mutation anchor not found in {rel_name}: {old!r}")
    mutated = src.replace(old, new, 1)
    assert mutated != src
    rel_parts = chosen.relative_to(ROOT).with_suffix("").parts
    eff_pkg = ".".join(rel_parts[:-1]) if len(rel_parts) > 1 else pkg_name
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(chosen)
    mod.__package__ = eff_pkg
    sys.modules[mod_name] = mod
    try:
        exec(compile(mutated, str(chosen), "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _make_speech_like_stereo(
    sample_rate: int = 32000,
    duration_sec: float = 2.5,
    *,
    channels: int = 2,
    antiphase: bool = False,
    hard_mono_right_zero: bool = False,
    leading_silence_frac: float = 0.25,
    trailing_silence_frac: float = 0.25,
    peak_gain: float = 0.6,
) -> torch.Tensor:
    """Create deterministic synthetic speech-like waveform: silence -> FM bursts -> silence."""
    total = max(1, int(round(sample_rate * duration_sec)))
    t = torch.arange(total, dtype=torch.float32) / float(sample_rate)
    s0 = int(total * leading_silence_frac)
    s1 = int(total * (1.0 - trailing_silence_frac))
    mono = torch.zeros((total,), dtype=torch.float32)
    if s1 > s0:
        t_act = t[s0:s1]
        # Modulated harmonic bursts producing strong spectral flux and onsets
        env = 0.5 * (1.0 + torch.sin(2.0 * math.pi * 6.0 * t_act))
        freq_mod = 220.0 + 600.0 * (0.5 + 0.5 * torch.sin(2.0 * math.pi * 3.5 * t_act))
        phase = torch.cumsum(2.0 * math.pi * freq_mod / float(sample_rate), dim=0)
        sig = (0.65 * torch.sin(phase) + 0.35 * torch.sin(2.7 * phase)) * env
        # Sharp transient clicks every ~0.25s
        step_n = max(1, int(sample_rate * 0.25))
        for k in range(0, len(t_act), step_n):
            k_end = min(len(t_act), k + max(1, sample_rate // 100))
            sig[k:k_end] = 1.0 * torch.sin(2.0 * math.pi * 1800.0 * t_act[k:k_end])
        mono[s0:s1] = peak_gain * sig

    if channels == 1:
        return mono.unsqueeze(0)
    if antiphase:
        assert channels == 2
        return torch.stack([mono, -mono], dim=0)
    if hard_mono_right_zero:
        assert channels == 2
        return torch.stack([mono, torch.zeros_like(mono)], dim=0)
    ch_list = [mono * (1.0 - 0.05 * c) for c in range(channels)]
    return torch.stack(ch_list, dim=0)


class _RecordingLib:
    def __init__(self, version: bytes | None = b"0.0.27"):
        self._version = version
        self.begin_opts: list[dict] = []
        self.lora_calls: list[list[dict]] = []

    def qf_version(self):
        return self._version

    def qf_last_error(self):
        return b"stub error"

    def qf_xfm_session_begin(self, _xfm, bpx_ptr, sess_out):
        bpx = ctypes.cast(bpx_ptr, ctypes.POINTER(qfe.QFSessionBeginParams)).contents
        opts_raw = ctypes.string_at(bpx.options_json).decode("utf-8") if bpx.options_json else "{}"
        self.begin_opts.append(json.loads(opts_raw))
        sess_out_ptr = ctypes.cast(sess_out, ctypes.POINTER(ctypes.c_void_p))
        sess_out_ptr.contents.value = 0xD90000 + len(self.begin_opts)
        return qfe.QF_OK

    def qf_xfm_session_end(self, *_args):
        return qfe.QF_OK

    def qf_xfm_set_loras(self, _xfm, payload_bytes):
        self.lora_calls.append(json.loads(payload_bytes.decode("utf-8")))
        return qfe.QF_OK


class _MissingVersionLib(_RecordingLib):
    qf_version = None


class _FakeLazyEngine:
    def __init__(self, lib: _RecordingLib):
        self.lib = lib
        self.xfm = ctypes.c_void_p(0xCAFE0027)
        self.current_session = None
        self.step_count = 0
        self.sampler_step_count = 0
        self.device_id = -1

    def end_session_if_open(self):
        was = self.current_session is not None
        self.current_session = None
        return (was, True)

    def retain_reference_audio(self, ref):
        self._retained_ref_audio = ref

    def reference_audio_pending(self):
        return False

    def reference_audio_copy_completed(self):
        return None


class _DummyPatcher:
    def __init__(self, model):
        self.model = model
        self.model_options: dict = {}

    def clone(self):
        cp = _DummyPatcher(self.model)
        cp.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in self.model_options.items()
        }
        return cp


class _CapturingHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class _FakeH3AudioVAE:
    """Minimal H3 Audio VAE double mirroring comfy.sd.VAE audio attributes and crop behavior."""

    latent_dim = 2
    extra_1d_channel = None
    crop_input = True
    downscale_ratio = 800
    output_channels = 2
    pad_channel_value = "replicate"
    audio_sample_rate = 32000

    def spacial_compression_encode(self):
        return self.downscale_ratio

    def vae_encode_crop_pixels(self, pixels):
        # Mirrors comfy.sd.VAE.vae_encode_crop_pixels on [1, L, C]
        if self.crop_input:
            l_in = int(pixels.shape[1])
            l_out = (l_in // self.downscale_ratio) * self.downscale_ratio
            off = (l_in % self.downscale_ratio) // 2
            if l_out != l_in:
                pixels = pixels.narrow(1, off, l_out)
        if int(pixels.shape[-1]) > self.output_channels:
            pixels = pixels[..., : self.output_channels]
        elif int(pixels.shape[-1]) < self.output_channels:
            pad_c = self.output_channels - int(pixels.shape[-1])
            pixels = torch.nn.functional.pad(pixels, (0, pad_c), mode="replicate")
        return pixels

    def encode(self, pixel_samples):
        c = self.vae_encode_crop_pixels(pixel_samples)
        ta = max(1, int(c.shape[1]) // self.downscale_ratio)
        return torch.randn((1, 32, 2, ta), dtype=torch.float32)


class _FakeMultiChAudioVAE(_FakeH3AudioVAE):
    output_channels = 4


class _FakeAudio1DVAE(_FakeH3AudioVAE):
    latent_dim = 1


class _FakeExtra1DAudioVAE(_FakeH3AudioVAE):
    latent_dim = 2
    extra_1d_channel = 8


class CondSelectAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pkg = _load_plugin_pkg()
        cls.qfcs = cls.pkg.qf_cond_select
        cls.qfcsa = cls.pkg.qf_cond_select_audio
        cls.qfe = cls.pkg.qf_engine
        cls.qfmp = cls.pkg.qf_modelpatcher
        cls.qh3 = cls.pkg.qf_h3_modelpatcher

    def setUp(self):
        qfcsa._clear_audio_select_cache()
        qfcsa._clear_audio_latent_provenance()
        qfcs._clear_latent_provenance()
        self.qfcsa._clear_audio_select_cache()
        self.qfcsa._clear_audio_latent_provenance()
        self.qfcs._clear_latent_provenance()
        self.qfcs._AUDIO_UNSUPPORTED_ENGINE_WARNED = False
        qfcs._AUDIO_UNSUPPORTED_ENGINE_WARNED = False

    def tearDown(self):
        qfcsa._clear_audio_select_cache()
        qfcsa._clear_audio_latent_provenance()
        qfcs._clear_latent_provenance()
        self.qfcsa._clear_audio_select_cache()
        self.qfcsa._clear_audio_latent_provenance()
        self.qfcs._clear_latent_provenance()

    def _make_h3_model(self, version: bytes = b"0.0.27"):
        import comfy.supported_models  # noqa: PLC0415

        lib = _RecordingLib(version=version)
        eng = _FakeLazyEngine(lib)
        cfg = self.qfmp.ensure_model_config_attrs(
            comfy.supported_models.MiniMaxH3({"image_model": "minimax_h3", "disable_unet_model_creation": True})
        )
        m = self.qh3.QFH3Model(cfg, eng, device=torch.device("cpu"))
        m.set_attn_backend("i4xi8")
        m.set_sol_options(self.pkg.qf_sol.from_loader(sparse_attn="off"))
        m.set_video_enhance(False)
        m._num_steps = 6
        m._stage_last_sigma = 0.0
        return m, lib

    # ------------------------------------------------------------------
    # Clean-room AST and dependency hygiene
    # ------------------------------------------------------------------

    def test_cleanroom_audio_module_ast_and_zero_external_deps(self):
        src = read_logical_source(ROOT, "qf_cond_select_audio.py")
        low = src.lower()
        for banned in ("subprocess", "ffmpeg", "torchaudio", "librosa", "latent_fallback"):
            self.assertNotIn(banned, low, f"forbidden token {banned!r} in qf_cond_select_audio.py")

        tree = ast.parse(src)
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertNotIn("torch", top_imports)
        self.assertNotIn("numpy", top_imports)
        self.assertEqual(qfcsa.LOCAL_NATIVE_AUDIO_ALGO_VERSION, 1)

    # ------------------------------------------------------------------
    # U9: NativeAudioCodecProvider physics, sample rates, <=64 MiB chunks, zero NaN, LRU
    # ------------------------------------------------------------------

    def test_u9_native_audio_sample_rates_filterbank_and_chunk_budget(self):
        prov = qfcsa.NativeAudioCodecProvider()
        expected_nfft = {
            1000: 256,
            16000: 1024,
            32000: 2048,
            48000: 2048,
            96000: 4096,
            192000: 8192,
        }
        for sr, want_nfft in expected_nfft.items():
            self.assertEqual(qfcsa._compute_n_fft(sr), want_nfft, f"sr={sr}")
            fb = qfcsa._build_log_triangular_filterbank(want_nfft, sr, torch.device("cpu"))
            self.assertEqual(tuple(fb.shape), (24, want_nfft // 2 + 1))
            self.assertTrue(bool((fb.sum(dim=1) > 0.0).all().item()), f"empty filterbank band at sr={sr}")

        for sr in (16000, 32000, 48000, 192000):
            wf = _make_speech_like_stereo(sample_rate=sr, duration_sec=2.0, channels=2)
            ta = 80
            cfg = qfcsa.AudioSelectConfig(enabled=True, mode="threshold")
            mask = prov.compute_keep_mask({"waveform": wf.unsqueeze(0), "sample_rate": sr}, ta, cfg)
            self.assertEqual(tuple(mask.shape), (ta,))
            self.assertEqual(mask.dtype, torch.bool)
            self.assertGreaterEqual(int(mask.sum().item()), int(math.ceil((1.0 - cfg.max_drop_ratio) * ta)))
            self.assertTrue(bool(mask[0].item()))
            self.assertTrue(bool(mask[ta - 1].item()))

        # Strict <= 64 MiB chunk budget verification for extreme channel count + 192 kHz
        for c_ch, sr, ta in ((2, 48000, 4000), (16, 192000, 400), (16, 32000, 2000)):
            n_fft = qfcsa._compute_n_fft(sr)
            cf = qfcsa._compute_audio_stft_chunk_frames(c_ch, n_fft, ta)
            self.assertGreaterEqual(cf, 1)
            self.assertLessEqual(cf * c_ch * n_fft * qfcsa._AUDIO_STFT_BYTES_PER_SAMPLE, 64 * 1024 * 1024)

        # Forced multi-chunk STFT matches single-chunk STFT bit-for-bit
        wf = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.0, channels=2)
        cfg = qfcsa.AudioSelectConfig(enabled=True, mode="threshold")
        feats_full = prov.compute_frame_scores(wf, 80, sample_rate=32000, config=cfg)
        feats_chunked = prov.compute_frame_scores(
            wf, 80, sample_rate=32000, config=cfg, chunk_budget_bytes=256 * 1024
        )
        self.assertLess(feats_chunked["chunk_frames"], 80)
        self.assertGreater(feats_chunked["chunk_frames"], 0)
        for k in ("r_a", "o_a", "e_db", "score"):
            self.assertTrue(torch.allclose(feats_full[k], feats_chunked[k], atol=1e-6), f"chunk mismatch on {k}")
        m_full = prov.compute_keep_mask(wf, 80, cfg, sample_rate=32000)
        m_chunked = prov.compute_keep_mask(wf, 80, cfg, sample_rate=32000, chunk_budget_bytes=256 * 1024)
        self.assertTrue(torch.equal(m_full, m_chunked))

    def test_u9_silence_anchors_modes_short_clip_stereo_and_rejections(self):
        prov = qfcsa.NativeAudioCodecProvider()
        wf = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.5, channels=2)
        ta = 100

        # 1) Leading silence & all-silence: R_a[0]==0, O_a[0]==0, score 100% finite
        feats = prov.compute_frame_scores(wf, ta, sample_rate=32000)
        self.assertTrue(bool(feats["silent"][0].item()), "leading frame must be silent")
        self.assertEqual(float(feats["r_a"][0].item()), 0.0)
        self.assertEqual(float(feats["o_a"][0].item()), 0.0)
        self.assertTrue(bool(torch.isfinite(feats["score"]).all().item()))

        zeros_wf = torch.zeros((2, 32000), dtype=torch.float32)
        z_feats = prov.compute_frame_scores(zeros_wf, ta, sample_rate=32000)
        self.assertTrue(bool(torch.isfinite(z_feats["score"]).all().item()))
        z_mask = prov.compute_keep_mask(zeros_wf, ta, qfcsa.AudioSelectConfig(enabled=True), sample_rate=32000)
        self.assertEqual(int(z_mask.sum().item()), 65)

        # 2) Modes: threshold, priority, hybrid, max_drop_ratio=0.0, enabled=False, short clip Ta < 20
        for mode in ("threshold", "priority", "hybrid"):
            cfg = qfcsa.AudioSelectConfig(enabled=True, mode=mode, max_drop_ratio=0.35)
            m = prov.compute_keep_mask(wf, ta, cfg, sample_rate=32000)
            kept = int(m.sum().item())
            self.assertGreaterEqual(kept, 65, f"mode={mode} violated conservative floor")
            if mode == "priority":
                self.assertEqual(kept, 65)
            # Active speech center must be preserved more densely than silent ends
            self.assertGreater(float(m[25:75].float().mean().item()), float(m[:20].float().mean().item()))
            # Anchors 0, Ta-1, and peak must always be kept
            self.assertTrue(bool(m[0].item()))
            self.assertTrue(bool(m[ta - 1].item()))
            self.assertTrue(bool(m[feats["peak_idx"]].item()))

        m_zero_drop = prov.compute_keep_mask(
            wf, ta, qfcsa.AudioSelectConfig(enabled=True, max_drop_ratio=0.0), sample_rate=32000
        )
        self.assertTrue(bool(m_zero_drop.all().item()))

        m_disabled = prov.compute_keep_mask(
            wf, ta, qfcsa.AudioSelectConfig(enabled=False), sample_rate=32000
        )
        self.assertTrue(bool(m_disabled.all().item()))

        for short_ta in (1, 5, 19):
            m_short = prov.compute_keep_mask(wf, short_ta, qfcsa.AudioSelectConfig(enabled=True), sample_rate=32000)
            self.assertEqual(tuple(m_short.shape), (short_ta,))
            self.assertTrue(bool(m_short.all().item()))

        # 3) Antiphase stereo (L, -L) and hard-mono stereo (L, 0) match mono exactly
        wf_mono = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.5, channels=1)
        wf_anti = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.5, channels=2, antiphase=True)
        wf_hard = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.5, channels=2, hard_mono_right_zero=True)
        cfg_t = qfcsa.AudioSelectConfig(enabled=True, mode="threshold")
        m_mono = prov.compute_keep_mask(wf_mono, ta, cfg_t, sample_rate=32000)
        m_anti = prov.compute_keep_mask(wf_anti, ta, cfg_t, sample_rate=32000)
        m_hard = prov.compute_keep_mask(wf_hard, ta, cfg_t, sample_rate=32000)
        self.assertTrue(torch.equal(m_mono, m_anti))
        self.assertTrue(torch.equal(m_mono, m_hard))

        # 4) Reject invalid inputs (even when Ta < 20!)
        for bad_sr in (125, 999, 0, -32000, float("nan"), float("inf"), True, "32000"):
            with self.assertRaises(ValueError):
                prov.compute_keep_mask(wf, 10, cfg_t, sample_rate=bad_sr)
        for bad_wf in (
            torch.zeros((17, 16000)),
            torch.zeros((0, 16000)),
            torch.zeros((2, 2, 16000)),
            torch.zeros((1, 2, 2, 16000)),
            torch.tensor(1.0),
            torch.zeros((2, 16000), dtype=torch.bool),
            torch.full((2, 16000), float("nan")),
            torch.full((2, 16000), float("inf")),
        ):
            with self.assertRaises(ValueError):
                prov.compute_keep_mask(bad_wf, 10, cfg_t, sample_rate=32000)
        for bad_ta in (0, -4, True, qfcs.MAX_COND_KEEP_TOKENS + 1):
            with self.assertRaises(ValueError):
                prov.compute_keep_mask(wf, bad_ta, cfg_t, sample_rate=32000)
        for bad_cfg in (
            {"enabled": 1},
            {"mode": "invalid"},
            {"tau_r": -0.1},
            {"tau_r": float("nan")},
            {"max_drop_ratio": 0.61},
            {"max_drop_ratio": -0.01},
            {"target_drop_ratio": 0.70},
            {"silence_db_margin": 0.0},
            {"boundary_pad": -1},
            {"anchor_stride": 0},
            {"min_keep_frames": 0},
        ):
            with self.assertRaises(ValueError):
                qfcsa.AudioSelectConfig(**bad_cfg)

        # 5) LRU cache hit, content invalidation, and eviction cap (16)
        qfcsa._clear_audio_select_cache()
        with mock.patch.object(
            qfcsa.NativeAudioCodecProvider, "compute_frame_scores", wraps=prov.compute_frame_scores
        ) as spy:
            m1 = prov.compute_keep_mask(wf, ta, cfg_t, sample_rate=32000)
            m2 = prov.compute_keep_mask(wf, ta, cfg_t, sample_rate=32000)
            self.assertTrue(torch.equal(m1, m2))
            self.assertEqual(spy.call_count, 1)
            wf_mod = wf.clone()
            wf_mod[0, 500] += 0.25
            _ = prov.compute_keep_mask(wf_mod, ta, cfg_t, sample_rate=32000)
            self.assertEqual(spy.call_count, 2)

        for i in range(20):
            w_i = torch.full((1, 8000), 0.01 * (i + 1), dtype=torch.float32)
            prov.compute_keep_mask(w_i, 24, cfg_t, sample_rate=16000)
        self.assertLessEqual(len(qfcsa._AUDIO_MASK_CACHE), qfcsa._AUDIO_CACHE_MAX_ENTRIES)

        # 6) SDK audio algorithm version mismatch fails closed
        fake_sel = types.ModuleType("quantfunc.core.cond_select")
        fake_sel.NATIVE_AUDIO_ALGO_VERSION = 999
        fake_prov = types.ModuleType("quantfunc.core.cond_select_providers")
        with mock.patch.dict(
            sys.modules,
            {
                "quantfunc": types.ModuleType("quantfunc"),
                "quantfunc.core": types.ModuleType("quantfunc.core"),
                "quantfunc.core.cond_select": fake_sel,
                "quantfunc.core.cond_select_providers": fake_prov,
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "NATIVE_AUDIO_ALGO_VERSION"):
                qfcsa._resolve_sdk_audio_cond_select()

    # ------------------------------------------------------------------
    # U10: CustomAudioMaskProvider strict shapes and conservative 0.35 default
    # ------------------------------------------------------------------

    def test_u10_custom_audio_mask_provider_shapes_and_defaults(self):
        cp = qfcsa.CustomAudioMaskProvider()
        ta = 100
        bits = [(i % 2 == 0) for i in range(ta)]
        b64 = qfcs.encode_keep_mask_b64(bits)

        self.assertEqual(cp.align_mask(b64, ta).tolist(), bits)
        self.assertEqual(cp.align_mask(torch.tensor(bits, dtype=torch.bool), ta).tolist(), bits)
        self.assertEqual(cp.align_mask(torch.tensor(bits, dtype=torch.bool).view(1, ta), ta).tolist(), bits)
        self.assertEqual(cp.align_mask(torch.tensor(bits, dtype=torch.bool).view(ta, 1), ta).tolist(), bits)
        self.assertEqual(cp.align_mask(torch.tensor(bits, dtype=torch.bool).view(1, 1, ta), ta).tolist(), bits)
        self.assertEqual(cp.align_mask([1 if b else 0 for b in bits], ta).tolist(), bits)

        # Continuous float salience in priority mode defaults to conservative 0.35 (65 kept, NOT 0.70/30!)
        salience = torch.linspace(0.01, 1.0, ta, dtype=torch.float32)
        cfg_pri = qfcsa.AudioSelectConfig(enabled=True, mode="priority")
        out_pri = cp.align_mask(salience, ta, config=cfg_pri)
        self.assertEqual(int(out_pri.sum().item()), 65)
        self.assertTrue(bool(out_pri[-65:].all().item()))
        self.assertFalse(bool(out_pri[:35].any().item()))

        # Invalid shapes, ranks, values, and all-zero masks strictly rejected
        for bad in (
            None,
            b"\x01\x02",
            torch.tensor(1.0),
            torch.ones((ta - 1,), dtype=torch.bool),
            torch.ones((ta + 1,), dtype=torch.bool),
            torch.ones((2, ta), dtype=torch.bool),
            torch.ones((ta, 2), dtype=torch.bool),
            torch.ones((1, ta, 1), dtype=torch.bool),
            torch.ones((2, 1, ta), dtype=torch.bool),
            torch.ones((1, 1, 1, ta), dtype=torch.bool),
            torch.zeros((ta,), dtype=torch.bool),
            torch.zeros((ta,), dtype=torch.int32),
            torch.zeros((ta,), dtype=torch.float32),
            torch.full((ta,), float("nan")),
            torch.full((ta,), float("inf")),
            torch.tensor([0, 2] + [1] * (ta - 2), dtype=torch.int32),
        ):
            with self.assertRaises(ValueError, msg=f"should reject {type(bad).__name__}"):
                cp.align_mask(bad, ta)
        # All-zero float also rejected in priority mode
        with self.assertRaises(ValueError):
            cp.align_mask(torch.zeros((ta,), dtype=torch.float32), ta, config=cfg_pri)

    # ------------------------------------------------------------------
    # U12: Node order lock, audio-only/mask-only plans, <0.0.27 gates, Seat B check
    # ------------------------------------------------------------------

    def test_u12_node_order_audio_only_branches_and_version_gates(self):
        node_cls = self.pkg.NODE_CLASS_MAPPINGS["QuantFuncConditionSelect"]
        it = node_cls.INPUT_TYPES()
        req_keys = list(it["required"].keys())
        self.assertEqual(
            req_keys,
            [
                "model",
                "enabled",
                "mode",
                "target_drop_ratio",
                "residual_threshold",
                "motion_threshold",
                "schedule",
                "dense_tail_steps",
                "select_vlm_vision",
            ],
        )
        opt_keys = list(it["optional"].keys())
        self.assertEqual(opt_keys[0], "provider", "provider must stay locked at optional[0] (widgets_values[8])")
        self.assertEqual(opt_keys[-3:], ["audio_mode", "audio_residual_threshold", "audio_max_drop_ratio"])

        node = node_cls()
        h3_m27, lib27 = self._make_h3_model(version=b"0.0.27")
        h3_patcher = _DummyPatcher(h3_m27)

        wf = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.0, channels=2)
        aud_dict = {"waveform": wf.unsqueeze(0), "sample_rate": 32000}
        aud_mask_64 = torch.tensor([(i % 2 == 0) for i in range(64)], dtype=torch.float32)
        vis_mask = torch.ones((1, 8, 8), dtype=torch.float32)
        px = torch.rand((1, 64, 64, 3), dtype=torch.float32)

        # Seat B guard: provider="custom_mask" with ONLY visual custom_keep_mask disables audio config (None)
        (p_cm_vis,) = node.apply(h3_patcher, enabled=True, provider="custom_mask", custom_keep_mask=vis_mask)
        att_cm_vis = p_cm_vis.model_options["transformer_options"]["qf_cond_select"]
        self.assertIsNone(att_cm_vis.config.audio)
        conds_mixed = [
            {"kind": "image", "latent_dims": [1, 24, 1, 16, 16]},
            {"kind": "audio", "audio_latent_dims": [1, 32, 2, 64]},
        ]
        self.qfcs.build_av_cond_select_plan(att_cm_vis, conds_mixed, patch_hw=(2, 2))
        self.assertIn("keep_mask_b64", conds_mixed[0])
        self.assertNotIn("audio_keep_mask_b64", conds_mixed[1])

        # Audio-only wiring (no reference_pixels) skips missing visual slots and retains cond_select_schedule
        (p_aud_only,) = node.apply(
            h3_patcher,
            enabled=True,
            provider="native_mb",
            schedule="prefix_sparse_tail_full",
            dense_tail_steps=2,
            reference_audio=aud_dict,
        )
        att_aud = p_aud_only.model_options["transformer_options"]["qf_cond_select"]
        self.assertIsNotNone(att_aud.config.audio)
        conds_aonly = [
            {"kind": "image", "latent_dims": [1, 24, 1, 16, 16]},
            {"kind": "audio", "audio_latent_dims": [1, 32, 2, 64]},
            {"kind": "video_audio", "latent_dims": [1, 24, 2, 16, 16], "audio_latent_dims": [1, 32, 2, 64]},
        ]
        # 2 audio conds with 1 reference_audio fails closed cleanly
        with self.assertRaisesRegex(ValueError, "2 audio conditions require"):
            self.qfcs.build_av_cond_select_plan(att_aud, conds_aonly, patch_hw=(2, 2))

        (p_aud_2,) = node.apply(
            h3_patcher,
            enabled=True,
            provider="native_mb",
            schedule="prefix_sparse_tail_full",
            dense_tail_steps=2,
            reference_audio=aud_dict,
            reference_audio_2=aud_dict,
        )
        att_aud2 = p_aud_2.model_options["transformer_options"]["qf_cond_select"]
        _, sched = self.qfcs.build_av_cond_select_plan(att_aud2, conds_aonly, patch_hw=(2, 2))
        self.assertEqual(sched, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2})
        self.assertNotIn("keep_mask_b64", conds_aonly[0])
        self.assertNotIn("keep_mask_b64", conds_aonly[2])
        self.assertIn("audio_keep_mask_b64", conds_aonly[1])
        self.assertIn("audio_keep_mask_b64", conds_aonly[2])

        # Custom audio mask only (provider="custom_mask", no visual mask) skips visual and retains schedule
        (p_amsk_only,) = node.apply(
            h3_patcher,
            enabled=True,
            provider="custom_mask",
            schedule="prefix_sparse_tail_full",
            dense_tail_steps=1,
            custom_audio_keep_mask=aud_mask_64,
        )
        att_amsk = p_amsk_only.model_options["transformer_options"]["qf_cond_select"]
        conds_am = [
            {"kind": "image", "latent_dims": [1, 24, 1, 16, 16]},
            {"kind": "audio", "audio_latent_dims": [1, 32, 2, 64]},
        ]
        _, sched_am = self.qfcs.build_av_cond_select_plan(att_amsk, conds_am, patch_hw=(2, 2))
        self.assertEqual(sched_am, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})
        self.assertNotIn("keep_mask_b64", conds_am[0])
        self.assertEqual(
            self.qfcs.decode_keep_mask_b64(conds_am[1]["audio_keep_mask_b64"], 64),
            [bool(v > 0.5) for v in aud_mask_64.tolist()],
        )

        # Sparse numeric ordering for audio slots (2 < 5 < 16) + out-of-range rejection
        a2, a5, a16 = {"waveform": wf.unsqueeze(0), "sample_rate": 32000}, {"waveform": wf.unsqueeze(0) * 0.5, "sample_rate": 32000}, {"waveform": wf.unsqueeze(0) * 0.25, "sample_rate": 32000}
        (p_sp_aud,) = node.apply(
            h3_patcher, enabled=True, reference_audio_16=a16, reference_audio_5=a5, reference_audio_2=a2
        )
        self.assertEqual(
            p_sp_aud.model_options["transformer_options"]["qf_cond_select"].reference_audio,
            [a2, a5, a16],
        )
        for bad_kw in ({"reference_audio_17": a2}, {"reference_audio_0": a2}, {"custom_audio_keep_mask_17": aud_mask_64}):
            with self.assertRaisesRegex(ValueError, "unexpected input slot"):
                node.apply(h3_patcher, enabled=True, **bad_kw)

        # enabled=False releases strong audio tensor references immediately
        temp_aud = {"waveform": torch.rand((1, 2, 16000)), "sample_rate": 32000}
        temp_amsk = torch.ones((64,), dtype=torch.float32)
        ref_aud = weakref.ref(temp_aud["waveform"])
        ref_amsk = weakref.ref(temp_amsk)
        (p_off,) = node.apply(h3_patcher, enabled=False, reference_audio=temp_aud, custom_audio_keep_mask=temp_amsk)
        att_off = p_off.model_options["transformer_options"]["qf_cond_select"]
        self.assertIsNone(att_off.reference_audio)
        self.assertIsNone(att_off.custom_audio_keep_mask)
        self.assertIsNone(att_off.config.audio)
        del temp_aud, temp_amsk
        gc.collect()
        self.assertIsNone(ref_aud())
        self.assertIsNone(ref_amsk())

        # Non-audio models refuse audio inputs at node.apply() and in _open_native_session(), but allow visual-only
        for non_aud_cls in (
            self.pkg.qf_h3_image_modelpatcher.QFH3ImageModel,
            self.pkg.qf_qwenimage21_modelpatcher.QFQwenImage21Model,
            self.pkg.qf_moss_modelpatcher.QFMossImageModel,
        ):
            self.assertFalse(getattr(non_aud_cls, "_SUPPORTS_AUDIO_COND_SELECT", False))
            inst = non_aud_cls.__new__(non_aud_cls)
            inst._qf = _FakeLazyEngine(_RecordingLib(version=b"0.0.27"))
            inst._ctx_key_assigner = types.SimpleNamespace(reset=lambda: None)
            inst._num_steps = 4
            inst._max_ctx_seq = 8
            p_non = _DummyPatcher(inst)
            # Visual-only succeeds with audio=None
            (p_ok,) = node.apply(p_non, enabled=True, reference_pixels=px)
            self.assertIsNone(p_ok.model_options["transformer_options"]["qf_cond_select"].config.audio)
            # Wiring reference_audio or custom_audio_keep_mask fails closed
            with self.assertRaisesRegex(RuntimeError, "audio reference condition selection"):
                node.apply(p_non, enabled=True, reference_audio=aud_dict)
            with self.assertRaisesRegex(RuntimeError, "audio reference condition selection"):
                node.apply(p_non, enabled=True, provider="custom_mask", custom_audio_keep_mask=aud_mask_64)
            # Direct session begin with audio_keep_mask_b64 fails closed
            with self.assertRaisesRegex(RuntimeError, "audio condition selection is not supported"):
                inst._open_native_session(
                    "NonAud",
                    (1, 8, 64),
                    0,
                    512,
                    512,
                    {"av_conds": [{"kind": "audio", "audio_keep_mask_b64": qfcs.encode_keep_mask_b64([True] * 8)}]},
                )

        # End-to-end QFH3Model._begin on 0.0.27 (dual visual+audio video_audio) and 0.0.26 (auto_bind skip vs explicit fail-closed)
        x_v = torch.zeros((1, 24, 2, 16, 16), dtype=torch.bfloat16)
        x_a = torch.zeros((1, 32, 2, 64), dtype=torch.bfloat16)
        vemb = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
        ref_v = torch.randn((1, 24, 2, 16, 16))
        ref_a = torch.randn((1, 32, 2, 64))
        # Non-contiguous audio latent to verify audio_orig_latents captured BEFORE .contiguous()
        ref_a_nc = ref_a.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2)
        self.assertFalse(ref_a_nc.is_contiguous())
        # Use a low-salience static visual clip above small-ref exemption (128 tokens > 64)
        self.qfcs.register_latent_provenance(ref_v, torch.full((5, 256, 256, 3), 0.5, dtype=torch.float32))
        self.qfcsa.register_audio_latent_provenance(ref_a_nc, wf, 32000)

        # 0.0.27 auto_bind=True populates BOTH keep_mask_b64 AND audio_keep_mask_b64 on video_audio
        h3_m27.set_refs_speedup(True)
        h3_m27._capture_cond_select_options({})
        h3_m27._begin(
            x_v,
            x_a,
            vemb,
            {"keyframes": [], "refs": [{"kind": "video_audio", "latent": ref_v, "audio_latent": ref_a_nc}]},
        )
        c27 = lib27.begin_opts[-1]["av_conds"][0]
        self.assertIn("keep_mask_b64", c27)
        self.assertIn("audio_keep_mask_b64", c27)
        self.assertEqual(len(self.qfcs.decode_keep_mask_b64(c27["audio_keep_mask_b64"], 64)), 64)

        # 0.0.26 auto_bind=True gracefully skips audio selection with a single warning, keeping visual acceleration active
        h3_m26, lib26 = self._make_h3_model(version=b"0.0.26")
        h3_m26.set_refs_speedup(True)
        h3_m26._capture_cond_select_options({})
        handler = _CapturingHandler()
        self.qfcs._log.addHandler(handler)
        try:
            for _ in range(2):
                h3_m26._begin(
                    x_v,
                    x_a,
                    vemb,
                    {"keyframes": [], "refs": [{"kind": "video_audio", "latent": ref_v, "audio_latent": ref_a_nc}]},
                )
        finally:
            self.qfcs._log.removeHandler(handler)
        c26 = lib26.begin_opts[-1]["av_conds"][0]
        self.assertIn("keep_mask_b64", c26)
        self.assertNotIn("audio_keep_mask_b64", c26)
        warn_hits = [m for m in handler.messages if "0.0.27" in m]
        self.assertEqual(len(warn_hits), 1, f"expected exactly 1 warning, got {warn_hits!r}")

        # 0.0.26 explicit QuantFuncConditionSelect with reference_audio fails CLOSED
        h3_m26._capture_cond_select_options({"qf_cond_select": att_aud})
        with self.assertRaisesRegex(RuntimeError, "0.0.27"):
            h3_m26._begin(
                x_v,
                x_a,
                vemb,
                {"keyframes": [], "refs": [{"kind": "audio", "audio_latent": ref_a_nc}]},
            )

        # set_loras scope="ref_audio_only" gate on 0.0.26 / legacy / missing vs 0.0.27
        for old_lib in (
            _RecordingLib(version=b"0.0.26"),
            _RecordingLib(version=b"0.0.25"),
            _RecordingLib(version=b"1.0.0-pc"),
            _MissingVersionLib(),
        ):
            h_old = self.qfe.QFEngineHandle(old_lib, ctypes.c_void_p(0x9999))
            with self.assertRaisesRegex(RuntimeError, "0.0.27"):
                h_old.set_loras([{"path": "/aud.safetensors", "scale": 0.5, "scope": "ref_audio_only"}])
        h_ok = self.qfe.QFEngineHandle(_RecordingLib(version=b"0.0.27"), ctypes.c_void_p(0x9998))
        h_ok.set_loras([{"path": "/aud.safetensors", "scale": 0.5, "scope": "ref_audio_only"}])
        self.assertEqual(h_ok.lib.lora_calls[-1], [{"path": "/aud.safetensors", "scale": 0.5, "scope": "ref_audio_only"}])

    # ------------------------------------------------------------------
    # U13: _AUDIO_PROVENANCE_REGISTRY crop, float16 >1.0, multichannel, LRU, GC, isolation
    # ------------------------------------------------------------------

    def test_u13_audio_provenance_crop_f16_multich_lru_gc_and_isolation(self):
        class _LocalH3AudVAE(_FakeH3AudioVAE):
            pass

        class _LocalMultiChVAE(_FakeMultiChAudioVAE):
            pass

        class _Local1DVAE(_FakeAudio1DVAE):
            pass

        class _LocalExtra1DVAE(_FakeExtra1DAudioVAE):
            pass

        for cls in (_LocalH3AudVAE, _LocalMultiChVAE, _Local1DVAE, _LocalExtra1DVAE):
            self.qfcs.install_vae_provenance_hook(cls)
        try:
            # 1) Unaligned length 32500 -> cropped to 32000; mono [1, 32500, 1] replicated to [2, 32000];
            #    peak amplitude 2.5 (>1.0) preserved without clipping in CPU float16
            avae = _LocalH3AudVAE()
            raw_mono = torch.linspace(-2.5, 2.5, 32500, dtype=torch.float32).view(1, 32500, 1)
            lat = avae.encode(raw_mono)
            hit = self.qfcsa.lookup_audio_latent_provenance(lat)
            self.assertIsNotNone(hit)
            wf_f16, sr = hit
            self.assertEqual(sr, 32000)
            self.assertEqual(wf_f16.dtype, torch.float16)
            self.assertEqual(wf_f16.device.type, "cpu")
            self.assertEqual(tuple(wf_f16.shape), (2, 32000))
            self.assertGreater(float(wf_f16.abs().max().item()), 2.4)
            # Zero pollution into visual _PROVENANCE_REGISTRY
            self.assertIsNone(self.qfcs.lookup_latent_provenance(lat))
            self.assertEqual(self.qfcs._provenance_registry_stats()["entries"], 0)

            # -50 dB active signal vs -60 dB silence precision preserved in float16
            low_sig = torch.full((1, 16000, 2), 10.0 ** (-50.0 / 20.0), dtype=torch.float32)
            sil_sig = torch.full((1, 16000, 2), 10.0 ** (-60.0 / 20.0), dtype=torch.float32)
            lat_low = avae.encode(low_sig)
            lat_sil = avae.encode(sil_sig)
            wf_low, _ = self.qfcsa.lookup_audio_latent_provenance(lat_low)
            wf_sil, _ = self.qfcsa.lookup_audio_latent_provenance(lat_sil)
            prov = self.qfcsa.NativeAudioCodecProvider()
            e_low = prov.compute_frame_scores(wf_low, 20, sample_rate=32000)["e_db"].mean().item()
            e_sil = prov.compute_frame_scores(wf_sil, 20, sample_rate=32000)["e_db"].mean().item()
            self.assertGreater(e_low, -55.0)
            self.assertLess(e_sil, -55.0)

            # 2) Multi-channel (4 ch) capture
            mc_vae = _LocalMultiChVAE()
            mc_in = torch.randn((1, 16000, 4), dtype=torch.float32)
            mc_lat = mc_vae.encode(mc_in)
            mc_hit = self.qfcsa.lookup_audio_latent_provenance(mc_lat)
            self.assertIsNotNone(mc_hit)
            self.assertEqual(tuple(mc_hit[0].shape), (4, 16000))

            # 3) Non-H3 audio VAEs (latent_dim==1 or extra_1d_channel!=None) completely isolated
            self.assertIsNone(self.qfcsa.lookup_audio_latent_provenance(_Local1DVAE().encode(mc_in[..., :2])))
            self.assertIsNone(self.qfcsa.lookup_audio_latent_provenance(_LocalExtra1DVAE().encode(mc_in[..., :2])))
            self.assertEqual(self.qfcs._provenance_registry_stats()["entries"], 0)

            # 4) GC auto-reclamation via weakref finalizer
            del lat, lat_low, lat_sil, mc_lat
            gc.collect()
            st_gc = self.qfcsa._audio_provenance_registry_stats()
            self.assertEqual(st_gc["entries"], 0)
            self.assertEqual(st_gc["total_bytes"], 0)

            # 5) Entry-count LRU eviction (>64) & total-byte LRU eviction & O(1) entry-cap guard
            reg = self.qfcsa._AUDIO_PROVENANCE_REGISTRY
            keep = []
            for i in range(70):
                lt = torch.full((1, 32, 2, 4), float(i))
                keep.append(lt)
                self.qfcsa.register_audio_latent_provenance(lt, torch.zeros((2, 256)), 32000)
            self.assertLessEqual(self.qfcsa._audio_provenance_registry_stats()["entries"], 64)
            self.assertIsNone(self.qfcsa.lookup_audio_latent_provenance(keep[0]))
            self.assertIsNotNone(self.qfcsa.lookup_audio_latent_provenance(keep[-1]))
            self.qfcsa._clear_audio_latent_provenance()
            keep.clear()

            orig_tot = reg._max_total_bytes
            orig_ent = reg._max_entry_bytes
            try:
                reg._max_total_bytes = 2048  # fits 2 entries of (2, 256) float16 = 1024 B each
                a, b, c = torch.zeros(1), torch.zeros(1), torch.zeros(1)
                self.assertTrue(self.qfcsa.register_audio_latent_provenance(a, torch.zeros((2, 256)), 32000))
                self.assertTrue(self.qfcsa.register_audio_latent_provenance(b, torch.zeros((2, 256)), 32000))
                self.assertIsNotNone(self.qfcsa.lookup_audio_latent_provenance(a))  # refresh a
                self.assertTrue(self.qfcsa.register_audio_latent_provenance(c, torch.zeros((2, 256)), 32000))
                self.assertLessEqual(self.qfcsa._audio_provenance_registry_stats()["total_bytes"], 2048)
                self.assertIsNone(self.qfcsa.lookup_audio_latent_provenance(b))
                self.assertIsNotNone(self.qfcsa.lookup_audio_latent_provenance(a))
                self.assertIsNotNone(self.qfcsa.lookup_audio_latent_provenance(c))

                # O(1) per-entry cap rejects oversized audio BEFORE allocating float16 buffer
                reg._max_entry_bytes = 512
                self.assertFalse(self.qfcsa.register_audio_latent_provenance(torch.zeros(1), torch.zeros((2, 512)), 32000))
            finally:
                reg._max_total_bytes = orig_tot
                reg._max_entry_bytes = orig_ent
                self.qfcsa._clear_audio_latent_provenance()
        finally:
            for cls in (_LocalH3AudVAE, _LocalMultiChVAE, _Local1DVAE, _LocalExtra1DVAE):
                self.qfcs.uninstall_vae_provenance_hook(cls)

    # ------------------------------------------------------------------
    # Real source-mutation kills: M4, M5, M6, M7, M10
    # ------------------------------------------------------------------

    def test_mutations_m4_m5_m6_m7_m10_killed(self):
        # M4: removing K_min floor or changing default max_drop_ratio -> 0.70 violates kept_ratio >= 1 - max_drop_ratio
        zeros_wf = torch.zeros((2, 32000), dtype=torch.float32)
        clean_m = qfcsa.NativeAudioCodecProvider().compute_keep_mask(zeros_wf, 100, sample_rate=32000)
        self.assertGreaterEqual(int(clean_m.sum().item()) / len(clean_m), 1.0 - qfcsa.DEFAULT_AUDIO_MAX_DROP_RATIO)

        mut_m4 = _exec_mutated_module(
            ROOT / "qf_cond_select_audio.py",
            "        k_min = min(ta, max(int(cfg.min_keep_frames), int(math.ceil((1.0 - d_max) * ta))))",
            "        k_min = 1",
            pkg_name="",
            mod_name="_mut_audio_m4",
        )
        m4_out = mut_m4.NativeAudioCodecProvider().compute_keep_mask(zeros_wf, 100, sample_rate=32000)
        self.assertLess(
            int(m4_out.sum().item()) / len(m4_out),
            1.0 - qfcsa.DEFAULT_AUDIO_MAX_DROP_RATIO,
            "M4 mutant without K_min floor must break conservative retention floor",
        )

        # M5: replacing max_c stereo aggregation with mean (L+R)/2 destroys antiphase stereo energy & active frames
        wf_anti = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.0, channels=2, antiphase=True)
        clean_anti_scores = qfcsa.NativeAudioCodecProvider().compute_frame_scores(wf_anti, 80, sample_rate=32000)
        self.assertFalse(bool(clean_anti_scores["silent"][25:55].all().item()))

        mut_m5 = _exec_mutated_module(
            ROOT / "qf_cond_select_audio.py",
            "                rms_chunk = torch.sqrt(frames_buf.square().mean(dim=-1) + _AUDIO_RMS_EPS).max(dim=1).values",
            "                rms_chunk = torch.sqrt(frames_buf.mean(dim=1).square().mean(dim=-1) + _AUDIO_RMS_EPS)",
            pkg_name="",
            mod_name="_mut_audio_m5",
        )
        m5_scores = mut_m5.NativeAudioCodecProvider().compute_frame_scores(wf_anti, 80, sample_rate=32000)
        self.assertTrue(
            bool(m5_scores["silent"][25:55].all().item()),
            "M5 mutant averaging antiphase L/R must collapse active speech to silence",
        )

        # M6: removing audio_keep_mask_b64 / ref_audio_only from qf_engine version gate breaks 0.0.26 fail-closed
        lib26 = _RecordingLib(version=b"0.0.26")
        opts_aud = {"av_conds": [{"kind": "audio", "audio_keep_mask_b64": qfcs.encode_keep_mask_b64([True] * 8)}]}
        self.assertTrue(qfe.options_use_audio_cond_select(opts_aud))

        mut_m6a = _exec_mutated_module(
            ROOT / "qf_engine.py",
            '            if isinstance(cond, dict) and cond.get("audio_keep_mask_b64") is not None:\n'
            '                return True',
            "            if False:\n                return True",
            pkg_name=self.pkg.__name__,
            mod_name=f"{self.pkg.__name__}._mut_qfe_m6a",
        )
        self.assertFalse(mut_m6a.options_use_audio_cond_select(opts_aud))

        mut_m6b = _exec_mutated_module(
            ROOT / "qf_engine.py",
            '                    if scope == "ref_audio_only":\n'
            '                        _vp.assert_engine_supports_audio_cond_select(self.lib, f"LoRA scope={scope!r}")\n'
            '                        item["scope"] = scope\n'
            '                    elif eng_ver is None or eng_ver < _cs._MIN_ENGINE_VERSION_COND_SELECT:',
            "                    if eng_ver is None or eng_ver < _cs._MIN_ENGINE_VERSION_COND_SELECT:",
            pkg_name=self.pkg.__name__,
            mod_name=f"{self.pkg.__name__}._mut_qfe_m6b",
        )
        h_m6b = mut_m6b.QFEngineHandle(lib26, ctypes.c_void_p(0x7777))
        # Mutant wrongly accepts ref_audio_only on 0.0.26 instead of raising RuntimeError
        h_m6b.set_loras([{"path": "/aud.safetensors", "scale": 0.5, "scope": "ref_audio_only"}])
        self.assertEqual(lib26.lora_calls[-1][0]["scope"], "ref_audio_only")

        # M7: audio 3D encode mistakenly writing into visual _PROVENANCE_REGISTRY pollutes visual provenance
        mut_m7 = _exec_mutated_module(
            ROOT / "qf_cond_select.py",
            "                    _cfg._audio_mod().register_audio_latent_provenance(out, waveform_cl, audio_sr)",
            "                    _PROVENANCE_REGISTRY.bind_payload(out, _ProvenancePayload(torch.zeros((1, 1, 1, 1), dtype=torch.uint8), 1))",
            pkg_name=self.pkg.__name__,
            mod_name=f"{self.pkg.__name__}._mut_qfcs_m7",
        )
        avae = _FakeH3AudioVAE()
        raw_a = torch.zeros((1, 16000, 2), dtype=torch.float32)
        out_a = avae.encode(raw_a)
        mut_m7._record_vae_encode_provenance(avae, raw_a, out_a, tiled=False)
        self.assertGreater(
            mut_m7._provenance_registry_stats()["entries"],
            0,
            "M7 mutant must visibly pollute visual _PROVENANCE_REGISTRY",
        )

        # M10: setting R_a[0] = +inf and multiplying by (~silent).float() triggers 0.0 * inf = NaN on silent frame 0
        wf_lead_sil = _make_speech_like_stereo(sample_rate=32000, duration_sec=2.0, channels=2, leading_silence_frac=0.3)
        audio_owner = ROOT / "qf_internal" / "cond_select" / "audio.py"
        src_m10 = audio_owner.read_text(encoding="utf-8")
        old_m10_a = "            r_a = torch.zeros((ta,), dtype=torch.float32)"
        old_m10_b = "score = torch.where(~silent, raw_score, zero_f)"
        self.assertIn(old_m10_a, src_m10)
        self.assertIn(old_m10_b, src_m10)
        src_m10 = src_m10.replace(
            old_m10_a,
            "            r_a = torch.zeros((ta,), dtype=torch.float32)\n            r_a[0] = float('inf')",
            1,
        ).replace(
            old_m10_b,
            "score = raw_score * (~silent).to(dtype=torch.float32)",
            1,
        )
        m10_name = "_mut_audio_m10"
        m10_mod = types.ModuleType(m10_name)
        m10_mod.__file__ = str(audio_owner)
        m10_mod.__package__ = "qf_internal.cond_select"
        sys.modules[m10_name] = m10_mod
        try:
            exec(compile(src_m10, m10_mod.__file__, "exec"), m10_mod.__dict__)
        finally:
            sys.modules.pop(m10_name, None)
        m10_scores = m10_mod.NativeAudioCodecProvider().compute_frame_scores(wf_lead_sil, 80, sample_rate=32000)
        self.assertFalse(
            bool(torch.isfinite(m10_scores["score"]).all().item()),
            "M10 mutant must produce NaN on leading silent frame",
        )

    def test_parity_alignment_invariants(self):
        prov = qfcsa.NativeAudioCodecProvider()
        # 1) _AUDIO_RMS_EPS matches 1e-12 and yields deterministic silence dB floor
        self.assertEqual(qfcsa._AUDIO_RMS_EPS, 1e-12)
        zeros_wf = torch.zeros((2, 32000), dtype=torch.float32)
        z_feats = prov.compute_frame_scores(zeros_wf, 100, sample_rate=32000)
        expected_zero_db = 20.0 * math.log10(math.sqrt(1e-12) + qfcsa._AUDIO_DB_EPS)
        self.assertAlmostEqual(float(z_feats["e_db"][0].item()), expected_zero_db, places=4)

        # 2) Global anchor stride: non-silent frames match global index % stride == 0
        wf_off = _make_speech_like_stereo(
            sample_rate=32000,
            duration_sec=2.5,
            leading_silence_frac=0.27,
            trailing_silence_frac=0.23,
        )
        cfg_stride = qfcsa.AudioSelectConfig(enabled=True, mode="priority", anchor_stride=8)
        off_feats = prov.compute_frame_scores(wf_off, 100, sample_rate=32000, config=cfg_stride)
        non_sil = ~off_feats["silent"]
        expected_anchors = torch.zeros((100,), dtype=torch.bool)
        expected_anchors[0] = True
        expected_anchors[99] = True
        expected_anchors[int(off_feats["peak_idx"])] = True
        expected_anchors[::8] |= non_sil[::8]
        self.assertTrue(torch.equal(off_feats["anchor"], expected_anchors))

        # 3) Priority mode preserves all anchors even when anchor_count > target_k
        wf_dense = _make_speech_like_stereo(
            sample_rate=32000,
            duration_sec=3.0,
            leading_silence_frac=0.05,
            trailing_silence_frac=0.05,
        )
        cfg_dense = qfcsa.AudioSelectConfig(
            enabled=True,
            mode="priority",
            anchor_stride=1,
            max_drop_ratio=0.35,
            target_drop_ratio=0.35,
        )
        dense_feats = prov.compute_frame_scores(wf_dense, 100, sample_rate=32000, config=cfg_dense)
        dense_mask = prov.compute_keep_mask(wf_dense, 100, cfg_dense, sample_rate=32000)
        self.assertGreater(int(dense_feats["anchor"].sum().item()), 65)
        self.assertTrue(torch.equal(dense_mask, dense_feats["anchor"]))

        # 4) High sample rate (192 kHz) and float32 quantile path produce clean finite masks
        wf_192k = _make_speech_like_stereo(sample_rate=192000, duration_sec=2.0)
        m_192k = prov.compute_keep_mask(
            wf_192k,
            75,
            qfcsa.AudioSelectConfig(enabled=True, mode="hybrid"),
            sample_rate=192000,
        )
        self.assertEqual(tuple(m_192k.shape), (75,))
        self.assertGreaterEqual(int(m_192k.sum().item()), 49)

        # 5) Pure stdlib top-level import invariant preserved in qf_cond_select_audio.py
        tree = ast.parse(read_logical_source(ROOT, "qf_cond_select_audio.py"))
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertFalse(top_imports & {"torch", "numpy"})

    def test_auto_bind_zero_drop_strips_audio_keep_mask_b64(self):
        att_auto = qfcs.build_loader_default_attachment(is_video_model=True, num_steps=4, last_sigma=0.0)
        self.assertTrue(att_auto.auto_bind)

        # Positive & boundary: Ta <= min_keep_frames (12 and 16) drops 0 audio frames ->
        # auto_bind MUST strip audio_keep_mask_b64 so options_use_audio_cond_select stays False.
        wf = _make_speech_like_stereo(sample_rate=32000, duration_sec=0.5)
        for ta in (12, 16):
            with self.subTest(ta=ta):
                alat = torch.randn((1, 8, 1, ta), dtype=torch.float32)
                qfcsa.register_audio_latent_provenance(alat, wf, 32000)
                av_conds = [{"kind": "audio", "audio_latent_dims": [1, 8, 1, ta]}]
                tp, sched = qfcs.build_av_cond_select_plan(
                    att_auto,
                    av_conds,
                    patch_hw=(2, 2),
                    audio_orig_latents=[alat],
                    engine_supports_audio=True,
                )
                self.assertIsNone(tp)
                self.assertIsNone(sched)
                self.assertNotIn("audio_keep_mask_b64", av_conds[0])
                self.assertFalse(qfe.options_use_audio_cond_select({"av_conds": av_conds}))
                self.assertFalse(qfe.options_use_cond_select({"av_conds": av_conds}))

        # Negative: explicit QuantFuncConditionSelect (auto_bind=False) preserves audio_keep_mask_b64 even when Ta <= 16
        att_explicit = qfcs.CondSelectAttachment(
            config=att_auto.config,
            reference_audio={"waveform": wf.unsqueeze(0), "sample_rate": 32000},
            auto_bind=False,
        )
        av_conds_exp = [{"kind": "audio", "audio_latent_dims": [1, 8, 1, 12]}]
        _, sched_exp = qfcs.build_av_cond_select_plan(
            att_explicit,
            av_conds_exp,
            patch_hw=(2, 2),
            engine_supports_audio=True,
        )
        self.assertIn("audio_keep_mask_b64", av_conds_exp[0])
        self.assertIsNotNone(sched_exp)
        self.assertTrue(qfe.options_use_audio_cond_select({"av_conds": av_conds_exp}))

    def _compile_mutated(self, path: Path, target: str, replacement: str, mod_name: str):
        import types as _types  # noqa: PLC0415

        rel_name = path.name
        candidates = [path] + [ROOT / sub for sub in LEGACY_TO_SUBMODULES.get(rel_name, ())]
        chosen = None
        src = ""
        for cand in candidates:
            if not cand.is_file():
                continue
            txt = cand.read_text(encoding="utf-8")
            if target in txt:
                chosen = cand
                src = txt
                break
        self.assertIsNotNone(chosen, f"expected unique target in {rel_name}: {target!r}")
        self.assertEqual(src.count(target), 1, f"expected unique target in {chosen.name}: {target!r}")
        mut_src = src.replace(target, replacement, 1)
        rel_parts = chosen.relative_to(ROOT).with_suffix("").parts
        eff_pkg = ".".join(rel_parts[:-1]) if len(rel_parts) > 1 else self.pkg.__name__
        full_name = f"{eff_pkg}.{mod_name}" if eff_pkg else mod_name
        mut_mod = _types.ModuleType(full_name)
        mut_mod.__package__ = eff_pkg
        mut_mod.__file__ = str(chosen)
        sys.modules[full_name] = mut_mod
        try:
            exec(compile(mut_src, str(chosen), "exec"), mut_mod.__dict__)  # noqa: S102
        finally:
            sys.modules.pop(full_name, None)
        return mut_mod

    def test_ltx25_extra_1d_channel_16_gate_and_sr_fallback(self):
        """C5 + M-C2(a): extra_1d_channel==16 + (1,8,R,16) (R=25 & R=2) + 16000 Hz fallback vs extra_1d_channel==8 skip."""
        wf = _make_speech_like_stereo(sample_rate=16000, duration_sec=2.0)
        wf_3d = wf.t().unsqueeze(0)

        class _FakeLtxAudioVAE:
            latent_dim = 2
            extra_1d_channel = 16
            audio_sample_rate = 16000

        class _FakeLtxAudioVAENoSR:
            latent_dim = 2
            extra_1d_channel = 16

        class _FakeLtxAudioVAEFirstStageSR:
            latent_dim = 2
            extra_1d_channel = 16
            first_stage_model = types.SimpleNamespace(sample_rate=24000)

        for r_frames in (25, 2):
            for vae_cls, exp_sr in (
                (_FakeLtxAudioVAE, 16000),
                (_FakeLtxAudioVAEFirstStageSR, 24000),
                (_FakeLtxAudioVAENoSR, 16000),
            ):
                with self.subTest(R=r_frames, vae=vae_cls.__name__):
                    self.qfcsa._clear_audio_latent_provenance()
                    lat = torch.randn((1, 8, r_frames, 16), dtype=torch.float32)
                    self.qfcs._record_vae_encode_provenance(vae_cls(), wf_3d, lat, tiled=False)
                    fp = self.qfcsa.compute_ltx_audio_fingerprint(lat)
                    self.assertIsNotNone(fp)
                    got = self.qfcsa.lookup_audio_latent_provenance(lat, content_fp=fp)
                    self.assertIsNotNone(got)
                    self.assertEqual(got[1], exp_sr)
                    self.assertEqual(self.qfcsa._audio_provenance_registry_stats()["fp_entries"], 1)

        # Negative: extra_1d_channel==8 OR extra_1d_channel==16 with wrong shape strictly skipped
        for bad_vae, bad_shape in (
            (_FakeExtra1DAudioVAE(), (1, 8, 25, 16)),
            (_FakeLtxAudioVAE(), (1, 8, 25, 8)),
            (_FakeLtxAudioVAE(), (1, 4, 25, 16)),
            (_FakeLtxAudioVAE(), (1, 25, 128)),
        ):
            with self.subTest(bad_shape=bad_shape, extra_ch=bad_vae.extra_1d_channel):
                self.qfcsa._clear_audio_latent_provenance()
                lat_bad = torch.randn(bad_shape, dtype=torch.float32)
                self.qfcs._record_vae_encode_provenance(bad_vae, wf_3d, lat_bad, tiled=False)
                self.assertIsNone(self.qfcsa.lookup_audio_latent_provenance(lat_bad))
                self.assertEqual(self.qfcsa._audio_provenance_registry_stats()["fp_entries"], 0)

        # M-C2(a) mutation: reverting extra_1d_channel guard back to unconditional skip breaks LTX provenance
        m_c2a = self._compile_mutated(
            ROOT / "qf_cond_select.py",
            '        extra_1d = getattr(vae, "extra_1d_channel", None)\n'
            '        is_ltx25_audio_out = (\n'
            '            extra_1d == _cfg._LTX25_AUDIO_EXTRA_1D_CH\n'
            '            and int(pixel_samples.ndim) == 3\n'
            '            and int(pixel_samples.shape[0]) == 1\n'
            '            and int(out.ndim) == 4\n'
            '            and int(out.shape[0]) == 1\n'
            '            and int(out.shape[1]) == _cfg._LTX25_AUDIO_LATENT_CH\n'
            '            and int(out.shape[2]) >= 1\n'
            '            and int(out.shape[3]) == _cfg._LTX25_AUDIO_LATENT_MEL\n'
            '        )\n'
            '        if extra_1d is not None and not is_ltx25_audio_out:\n'
            '            return',
            '        if getattr(vae, "extra_1d_channel", None) is not None:\n            return',
            "qf_cond_select_mut_mc2a",
        )
        self.qfcsa._clear_audio_latent_provenance()
        lat_m = torch.randn((1, 8, 25, 16), dtype=torch.float32)
        m_c2a._record_vae_encode_provenance(_FakeLtxAudioVAE(), wf_3d, lat_m, tiled=False)
        self.assertIsNone(self.qfcsa.lookup_audio_latent_provenance(lat_m, content_fp=self.qfcsa.compute_ltx_audio_fingerprint(lat_m)))

    def test_ltx25_ref_audio_provenance_survives_reshape_and_gc(self):
        """C6: [1,8,25,16] provenance survives permute/reshape([1,25,128])+BF16+GC and wires through QFLTXAVModel._begin."""
        import gc  # noqa: PLC0415
        import json  # noqa: PLC0415
        import comfy.supported_models  # noqa: PLC0415

        self.assertIn("fp_keys", self.qfcsa._AudioProvenancePayload.__slots__)
        wf = _make_speech_like_stereo(sample_rate=16000, duration_sec=4.0, leading_silence_frac=0.35, trailing_silence_frac=0.35)
        lat_4d = torch.randn((1, 8, 50, 16), dtype=torch.float32)
        fp_4d = self.qfcsa.compute_ltx_audio_fingerprint(lat_4d)
        self.assertIsNotNone(fp_4d)
        self.assertTrue(self.qfcsa.register_audio_latent_provenance(lat_4d, wf, 16000, content_fp=fp_4d))

        # Mirror LTXVReferenceAudio: permute(0,2,1,3).reshape(1,R,128) + BF16 + GC original 4D tensor
        ref_tokens = lat_4d.permute(0, 2, 1, 3).reshape(1, 50, 128).to(torch.bfloat16).contiguous()
        del lat_4d
        gc.collect()
        fp_3d = self.qfcsa.compute_ltx_audio_fingerprint(ref_tokens)
        self.assertEqual(fp_3d, fp_4d)
        hit = self.qfcsa.lookup_audio_latent_provenance(ref_tokens, content_fp=fp_3d)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[1], 16000)

        # End-to-end QFLTXAVModel._begin with refs_speedup=True emits av_conds[0]["audio_keep_mask_b64"] + schedule
        lib = _RecordingLib(version=b"0.0.30")
        eng = _FakeLazyEngine(lib)
        cfg = self.qfmp.ensure_model_config_attrs(
            comfy.supported_models.LTXV({"image_model": "ltxv", "disable_unet_model_creation": True})
        )
        m = self.pkg.qf_ltx_modelpatcher.QFLTXAVModel(cfg, eng, device=torch.device("cpu"))
        m.set_attn_backend("fp16")
        m.set_video_enhance(False)
        m.set_refs_speedup(True)
        m._num_steps = 8
        m._stage_last_sigma = 0.0
        m._num_frames = 17
        m._fps = 24.0
        m._ctx_unprocessed = True
        m._audio_rows = 40
        m._audio_pack = 128
        m._audio_reference = (ref_tokens, tuple(ref_tokens.shape), ref_tokens.dtype, ref_tokens.clone(), ref_tokens.clone())
        m._begin(torch.randn((1, 128, 3, 4, 4), dtype=torch.bfloat16), torch.randn((1, 8, 64), dtype=torch.bfloat16))
        self.assertGreaterEqual(len(lib.begin_opts), 1)
        opts = lib.begin_opts[-1]
        self.assertIn("av_conds", opts)
        self.assertIn("audio_keep_mask_b64", opts["av_conds"][0])
        self.assertEqual(opts.get("cond_select_schedule"), {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2})

    def test_ltx25_hardened_fingerprint_and_registry_accounting(self):
        """C8 + M-C2(b): hardened BF16 fingerprint, LRU cap 16, zero double-count, clear(), video content_fp, mutations."""
        import gc  # noqa: PLC0415

        self.assertIn("fp_keys", self.qfcs._ProvenancePayload.__slots__)
        self.assertIn("fp_keys", self.qfcsa._AudioProvenancePayload.__slots__)

        # (a) Reject all-zero, NaN, Inf, int32([0,1]), bool, complex, zero-variance constant, meta, sparse, >cap
        bad_aud = [
            torch.zeros((1, 8, 4, 16), dtype=torch.float32),
            torch.full((1, 8, 4, 16), float("nan"), dtype=torch.float32),
            torch.full((1, 8, 4, 16), float("inf"), dtype=torch.float32),
            torch.tensor([[[[0, 1] * 8] * 4] * 8], dtype=torch.int32),
            torch.ones((1, 8, 4, 16), dtype=torch.bool),
            torch.randn((1, 8, 4, 16), dtype=torch.complex64),
            torch.full((1, 8, 4, 16), 0.5, dtype=torch.float32),
            torch.empty((1, 8, 4, 16), dtype=torch.float32, device="meta"),
            torch.zeros((1, 8, 4, 16), dtype=torch.float32).to_sparse(),
        ]
        for idx, t in enumerate(bad_aud):
            with self.subTest(bad_aud_idx=idx, dtype=str(t.dtype)):
                self.assertIsNone(self.qfcsa.compute_ltx_audio_fingerprint(t))

        bad_vid = [
            torch.zeros((1, 128, 1, 2, 2), dtype=torch.float32),
            torch.full((1, 128, 1, 2, 2), float("nan"), dtype=torch.float32),
            torch.full((1, 128, 1, 2, 2), float("-inf"), dtype=torch.float32),
            torch.tensor([[[[[0, 1], [1, 0]]]] * 128], dtype=torch.int32),
            torch.ones((1, 128, 1, 2, 2), dtype=torch.bool),
            torch.randn((1, 128, 1, 2, 2), dtype=torch.complex64),
            torch.full((1, 128, 1, 2, 2), 0.25, dtype=torch.float32),
            torch.empty((1, 128, 1, 2, 2), dtype=torch.float32, device="meta"),
            torch.zeros((1, 128, 1, 2, 2), dtype=torch.float32).to_sparse(),
        ]
        for idx, t in enumerate(bad_vid):
            with self.subTest(bad_vid_idx=idx, dtype=str(t.dtype)):
                self.assertIsNone(self.qfcs.compute_video_prefix_fingerprint(t))

        # Exceeding numel cap returns None
        with mock.patch.object(self.qfcsa, "_FP_MAX_NUMEL", 64):
            self.assertIsNone(self.qfcsa.compute_ltx_audio_fingerprint(torch.randn((1, 8, 1, 16))))
        with mock.patch.object(self.qfcs, "_FP_MAX_NUMEL", 64):
            self.assertIsNone(self.qfcs.compute_video_prefix_fingerprint(torch.randn((1, 128, 1, 1, 2))))

        # (b) numel < 256 supported
        small_aud = torch.randn((1, 8, 1, 16), dtype=torch.float32)  # 128 elems
        self.assertIsNotNone(self.qfcsa.compute_ltx_audio_fingerprint(small_aud))
        small_vid = torch.randn((1, 128, 1, 1, 1), dtype=torch.float32)  # 128 elems
        self.assertIsNotNone(self.qfcs.compute_video_prefix_fingerprint(small_vid))

        # (c) Difference at an arbitrary interior non-sampled index produces different digests
        a1 = torch.randn((1, 8, 10, 16), dtype=torch.float32)
        a2 = a1.clone()
        a2[0, 3, 7, 11] += 1.0
        self.assertNotEqual(
            self.qfcsa.compute_ltx_audio_fingerprint(a1),
            self.qfcsa.compute_ltx_audio_fingerprint(a2),
        )
        v1 = torch.randn((1, 128, 2, 4, 4), dtype=torch.float32)
        v2 = v1.clone()
        v2[0, 5, 1, 2, 3] += 1.0
        self.assertNotEqual(
            self.qfcs.compute_video_prefix_fingerprint(v1),
            self.qfcs.compute_video_prefix_fingerprint(v2),
        )

        # (d) -0.0 and +0.0 produce identical digests
        z_pos = torch.randn((1, 8, 4, 16), dtype=torch.float32)
        z_pos[0, 0, 0, 0] = 0.0
        z_neg = z_pos.clone()
        z_neg[0, 0, 0, 0] = -0.0
        self.assertEqual(
            self.qfcsa.compute_ltx_audio_fingerprint(z_pos),
            self.qfcsa.compute_ltx_audio_fingerprint(z_neg),
        )
        vz_pos = torch.randn((1, 128, 1, 4, 4), dtype=torch.float32)
        vz_pos[0, 0, 0, 0, 0] = 0.0
        vz_neg = vz_pos.clone()
        vz_neg[0, 0, 0, 0, 0] = -0.0
        self.assertEqual(
            self.qfcs.compute_video_prefix_fingerprint(vz_pos),
            self.qfcs.compute_video_prefix_fingerprint(vz_neg),
        )

        # (e)(f)(g) LRU cap 16, zero double-count, clear() empties _fp_entries & payload.fp_keys, independent video content_fp
        self.qfcs._clear_latent_provenance()
        px = torch.rand((1, 32, 32, 3), dtype=torch.float32)
        v_lat = torch.randn((1, 128, 2, 4, 4), dtype=torch.float32)
        v_fp = self.qfcs.compute_video_prefix_fingerprint(v_lat)
        self.assertTrue(self.qfcs.register_latent_provenance(v_lat, px, content_fp=v_fp))
        st_both = self.qfcs._provenance_registry_stats()
        payload_ref = self.qfcs._PROVENANCE_REGISTRY._entries[id(v_lat)].payload
        self.assertEqual(st_both["entries"], 1)
        self.assertEqual(st_both["fp_entries"], 1)
        self.assertEqual(st_both["total_bytes"], payload_ref.nbytes)
        self.assertIn(v_fp, payload_ref.fp_keys)

        # Surviving GC via content_fp
        v_copy = v_lat.clone()
        del v_lat
        gc.collect()
        self.assertIsNotNone(self.qfcs.lookup_latent_provenance(v_copy, content_fp=v_fp))

        # clear() empties both _fp_entries and payload.fp_keys
        self.qfcs._PROVENANCE_REGISTRY.clear()
        self.assertEqual(self.qfcs._provenance_registry_stats()["fp_entries"], 0)
        self.assertEqual(self.qfcs._provenance_registry_stats()["total_bytes"], 0)
        self.assertEqual(len(payload_ref.fp_keys), 0)

        # LRU cap 16 on _fp_entries
        wf_small = _make_speech_like_stereo(sample_rate=16000, duration_sec=0.25)
        keep_refs = []
        for i in range(20):
            t = torch.randn((1, 8, 2, 16), dtype=torch.float32) + float(i) * 0.1
            fp = self.qfcsa.compute_ltx_audio_fingerprint(t)
            self.assertTrue(self.qfcsa.register_audio_latent_provenance(t, wf_small, 16000, content_fp=fp))
            keep_refs.append(t)
        self.assertLessEqual(self.qfcsa._audio_provenance_registry_stats()["fp_entries"], 16)
        keep_refs.clear()
        self.qfcsa._clear_audio_latent_provenance()

        # (h) Non-LTX (content_fp=None) GC leaves entries==0, total_bytes==0
        self.qfcs._clear_latent_provenance()
        tmp_t = torch.randn((1, 24, 1, 4, 4), dtype=torch.float32)
        self.assertTrue(self.qfcs.register_latent_provenance(tmp_t, px))
        del tmp_t
        gc.collect()
        self.assertEqual(self.qfcs._provenance_registry_stats()["entries"], 0)
        self.assertEqual(self.qfcs._provenance_registry_stats()["total_bytes"], 0)

        # M-C2(b) mutations: dropping constant check or -0.0 zeroing breaks assertions
        m_const = self._compile_mutated(
            ROOT / "qf_cond_select_audio.py",
            "        if bool((flat.min() == flat.max()).item()):\n            return None",
            "        if False:\n            return None",
            "qf_cond_select_audio_mut_const",
        )
        self.assertIsNotNone(m_const.compute_ltx_audio_fingerprint(torch.full((1, 8, 4, 16), 0.5)))

        m_neg0 = self._compile_mutated(
            ROOT / "qf_cond_select_audio.py",
            "        norm = torch.where(flat == 0, torch.zeros_like(flat), flat).contiguous()",
            "        norm = flat.contiguous()",
            "qf_cond_select_audio_mut_neg0",
        )
        self.assertNotEqual(
            m_neg0.compute_ltx_audio_fingerprint(z_pos),
            m_neg0.compute_ltx_audio_fingerprint(z_neg),
        )

    def test_ltx25_v030_engine_version_gate(self):
        """C9 + M-C3: Engine 0.0.29/0.0.28/unparseable auto_bind 0-op vs explicit & _open_native_session RuntimeError('0.0.30')."""
        att_auto = self.qfcs.build_loader_default_attachment(is_video_model=True, num_steps=8, last_sigma=0.0)
        wf = _make_speech_like_stereo(sample_rate=16000, duration_sec=2.0)
        att_exp = self.qfcs.CondSelectAttachment(
            config=att_auto.config,
            reference_audio={"waveform": wf.unsqueeze(0), "sample_rate": 16000},
            auto_bind=False,
        )

        # 1) apply_ltx25_cond_select with engine_supports_v030=False
        opts_auto = {"av_conds": [{"kind": "audio", "audio_latent_dims": [1, 40, 128]}]}
        self.qfcs.apply_ltx25_cond_select(opts_auto, attachment=att_auto, engine_supports_v030=False)
        self.assertNotIn("audio_keep_mask_b64", opts_auto["av_conds"][0])
        self.assertNotIn("cond_select_schedule", opts_auto)

        opts_exp = {"av_conds": [{"kind": "audio", "audio_latent_dims": [1, 40, 128]}]}
        with self.assertRaisesRegex(RuntimeError, "0.0.30"):
            self.qfcs.apply_ltx25_cond_select(opts_exp, attachment=att_exp, engine_supports_v030=False)

        # 2) _open_native_session("LTX"|"LTX-AV", ...) refuses Engine 0.0.29 / 0.0.28 / bad version
        for bad_ver in (b"0.0.29", b"0.0.28", b"bad"):
            for arch_name in ("LTX", "LTX-AV"):
                for payload in (
                    {"step_ref_keep_masks": [{"orig_tokens": 4, "keep_mask_b64": "AQ=="}]},
                    {"av_conds": [{"kind": "audio", "audio_keep_mask_b64": "AQ=="}]},
                    {"cond_select_schedule": {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}},
                ):
                    with self.subTest(ver=bad_ver, arch=arch_name, keys=tuple(payload.keys())):
                        lib_old = _RecordingLib(version=bad_ver)
                        mm = self.qfmp.QFSessionModelMixin()
                        mm._SUPPORTS_COND_SELECT = True
                        mm._init_session_state(_FakeLazyEngine(lib_old))
                        mm._num_steps = 4
                        with self.assertRaisesRegex(RuntimeError, "0.0.30"):
                            mm._open_native_session(arch_name, (1, 128, 3, 4, 4), 1, 64, 64, dict(payload))

        # 3) M-C3 mutation: dropping LTX v0.0.30 assertion in qf_modelpatcher.py lets 0.0.29 slip through
        m_mp = self._compile_mutated(
            ROOT / "qf_modelpatcher.py",
            '        if tag in ("LTX", "LTX-AV") and (has_audio_cs or has_cond_cs):\n'
            '            assert_v030 = getattr(qfe, "assert_engine_supports_v030", None)\n'
            '            if callable(assert_v030):\n'
            '                assert_v030(lib, "LTX-2.5 condition selection")',
            '        if False and tag in ("LTX", "LTX-AV") and (has_audio_cs or has_cond_cs):\n'
            '            assert_v030 = getattr(qfe, "assert_engine_supports_v030", None)\n'
            '            if callable(assert_v030):\n'
            '                assert_v030(lib, "LTX-2.5 condition selection")',
            "qf_modelpatcher_mut_mc3",
        )
        lib_29 = _RecordingLib(version=b"0.0.29")
        mm_mut = m_mp.QFSessionModelMixin()
        mm_mut._SUPPORTS_COND_SELECT = True
        mm_mut._SUPPORTS_AUDIO_COND_SELECT = True
        mm_mut._init_session_state(_FakeLazyEngine(lib_29))
        mm_mut._num_steps = 4
        mm_mut._open_native_session(
            "LTX-AV", (1, 128, 3, 4, 4), 1, 64, 64,
            {"av_conds": [{"kind": "audio", "audio_keep_mask_b64": "AQ=="}]},
        )
        self.assertEqual(len(lib_29.begin_opts), 1)

    def test_shared_audio_helper_h3_and_ltx25_parity(self):
        """C11: shared _apply_audio_cond_select_entries handles H3 4D adims[3] & LTX 3D/4D and rolls back low-ROI drop."""
        wf = _make_speech_like_stereo(sample_rate=16000, duration_sec=3.0, leading_silence_frac=0.35, trailing_silence_frac=0.35)
        att_auto = self.qfcs.build_loader_default_attachment(is_video_model=True, num_steps=8, last_sigma=0.0)

        # Positive parity: H3 [1,32,2,40] vs LTX [1,40,128] & [1,8,40,16] all produce identical frame-count keep masks
        lat_h3 = torch.randn((1, 32, 2, 40), dtype=torch.float32)
        self.qfcsa.register_audio_latent_provenance(lat_h3, wf, 16000)
        conds_h3 = [{"kind": "audio", "audio_latent_dims": [1, 32, 2, 40]}]
        _, sched_h3 = self.qfcs.build_av_cond_select_plan(
            att_auto, conds_h3, patch_hw=(2, 2), audio_orig_latents=[lat_h3], engine_supports_audio=True
        )
        self.assertIn("audio_keep_mask_b64", conds_h3[0])
        self.assertIsNotNone(sched_h3)

        for ltx_shape, ltx_dims in (((1, 8, 40, 16), [1, 40, 128]), ((1, 8, 40, 16), [1, 8, 40, 16])):
            lat_ltx = torch.randn(ltx_shape, dtype=torch.float32)
            fp = self.qfcsa.compute_ltx_audio_fingerprint(lat_ltx)
            self.qfcsa.register_audio_latent_provenance(lat_ltx, wf, 16000, content_fp=fp)
            opts_ltx = {"av_conds": [{"kind": "audio", "audio_latent_dims": ltx_dims}]}
            self.qfcs.apply_ltx25_cond_select(
                opts_ltx, attachment=att_auto, ref_audio_tokens=lat_ltx, engine_supports_v030=True
            )
            self.assertEqual(opts_ltx["av_conds"][0]["audio_keep_mask_b64"], conds_h3[0]["audio_keep_mask_b64"])
            self.assertEqual(opts_ltx.get("cond_select_schedule"), sched_h3)

        # Low-ROI rollback (< _AUTO_BIND_MIN_DROP_FRAC): rolls back both audio_keep_mask_b64 and cond_select_schedule
        low_mask = torch.ones((40,), dtype=torch.bool)
        low_mask[0] = False  # 1/40 = 2.5% < 10%
        lat_low = torch.randn((1, 8, 40, 16), dtype=torch.float32)
        self.qfcsa.register_audio_latent_provenance(
            lat_low, wf, 16000, content_fp=self.qfcsa.compute_ltx_audio_fingerprint(lat_low)
        )
        opts_low = {"av_conds": [{"kind": "audio", "audio_latent_dims": [1, 40, 128]}]}
        with mock.patch.object(self.qfcsa, "compute_audio_entry_mask", return_value=low_mask):
            self.qfcs.apply_ltx25_cond_select(
                opts_low, attachment=att_auto, ref_audio_tokens=lat_low, engine_supports_v030=True
            )
        self.assertNotIn("audio_keep_mask_b64", opts_low["av_conds"][0])
        self.assertNotIn("cond_select_schedule", opts_low)


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    print(f"COND_SELECT_AUDIO: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
