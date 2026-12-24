#!/usr/bin/env python3
"""Unit, integration, negative, and mutation tests for the simplified QuantFuncH3FlexScheduler.

Run:
  CUDA_VISIBLE_DEVICES="" python3 tests/h3_flex_scheduler_test.py -v
  COMFY_ROOT=/path/to/ComfyUI CUDA_VISIBLE_DEVICES="" python3 tests/h3_flex_scheduler_test.py -v
"""

import ast
import asyncio
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PLUGIN_ROOT / "qf_h3_flex_scheduler.py"
INIT_PATH = PLUGIN_ROOT / "__init__.py"
_COMFY_ROOT = os.environ.get("COMFY_ROOT")

_PIKA_6STEP_REF = [
    1.0,
    0.9729729890823364,
    0.9230769276618958,
    0.800000011920929,
    0.5714285969734192,
    0.3333333432674408,
    0.0,
]
_MANUAL_6STEP_STR = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]


def _load_sched_module(name="qf_h3_flex_scheduler_under_test"):
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REAL_SCHED_MOD = _load_sched_module()
sched_mod = REAL_SCHED_MOD


def _time_snr_shift(shift, q):
    if shift == 1.0:
        return q
    return shift * q / (1.0 + (shift - 1.0) * q)


def _flux_time_shift(mu, sigma, q):
    return math.exp(mu) / (math.exp(mu) + (1.0 / q - 1.0) ** sigma)


class _FakeDiscreteFlow:
    def __init__(self, shift=12.0, multiplier=1000):
        self.shift = shift
        self.multiplier = multiplier
        self.sigma_max = torch.tensor(1.0, dtype=torch.float32)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return _time_snr_shift(self.shift, 1.0 - percent)


class _FakeModelSamplingAV(_FakeDiscreteFlow):
    def __init__(self, shift=12.0, audio_shift=3.0):
        super().__init__(shift=shift, multiplier=1000)
        self.audio_shift = audio_shift


class _FakeFlux:
    def __init__(self, shift=1.15):
        self.shift = shift
        self.sigma_max = torch.tensor(1.0, dtype=torch.float32)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return _flux_time_shift(self.shift, 1.0, 1.0 - percent)


class _FakeDiscrete:
    def __init__(self, sigma_max=14.614641, sigma_min=0.0291675):
        self.sigma_max = torch.tensor(sigma_max, dtype=torch.float32)
        self.sigma_min = torch.tensor(sigma_min, dtype=torch.float32)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 999999999.9
        if percent >= 1.0:
            return 0.0
        q = 1.0 - percent
        return float(self.sigma_min) * (float(self.sigma_max) / float(self.sigma_min)) ** q


class _FakeEDM:
    def __init__(self, sigma_min=0.002, sigma_max=120.0):
        self.sigma_min = torch.tensor(sigma_min, dtype=torch.float32)
        self.sigma_max = torch.tensor(sigma_max, dtype=torch.float32)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 999999999.9
        if percent >= 1.0:
            return 0.0
        q = 1.0 - percent
        log_min = math.log(float(self.sigma_min))
        log_max = math.log(float(self.sigma_max))
        return math.exp((log_max - log_min) * q + log_min)


class _FakeStableCascade:
    def __init__(self, sigma_max=99.995, sigma_min=0.01):
        self.sigma_max = torch.tensor(sigma_max, dtype=torch.float32)
        self.sigma_min = torch.tensor(sigma_min, dtype=torch.float32)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 999999999.9
        if percent >= 1.0:
            return 0.0
        q = 1.0 - percent
        val = float(self.sigma_min) + (float(self.sigma_max) - float(self.sigma_min)) * (q ** 2)
        return torch.tensor(val, dtype=torch.float32)


class _FakeSenseNova:
    def __init__(self, shift=3.0, multiplier=1000.0):
        self.shift = shift
        self.multiplier = multiplier
        self.sigma_max = torch.tensor(1.0, dtype=torch.float32)

    def sigma(self, timestep):
        t_norm = 1.0 - float(timestep) / self.multiplier
        return _time_snr_shift(self.shift, t_norm)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return _time_snr_shift(self.shift, 1.0 - percent)


class _MinimalDuckSampling:
    def __init__(self, shift=4.0):
        self.shift = shift

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return _time_snr_shift(self.shift, 1.0 - percent)


def _wrap_model(model_sampling):
    return SimpleNamespace(get_model_object=lambda k: model_sampling if k == "model_sampling" else None)


_COMFY_CACHE = {}


def _maybe_get_comfy_env():
    if "env" in _COMFY_CACHE:
        return _COMFY_CACHE["env"]
    if not _COMFY_ROOT:
        _COMFY_CACHE["env"] = None
        return None
    comfy_path = Path(_COMFY_ROOT)
    if not (comfy_path / "comfy/model_sampling.py").is_file():
        raise AssertionError(f"COMFY_ROOT does not look like a ComfyUI checkout: {comfy_path}")
    if str(comfy_path) not in sys.path:
        sys.path.insert(0, str(comfy_path))
    saved_argv = sys.argv
    sys.argv = [sys.argv[0], "--cpu"]
    try:
        import comfy.options
        comfy.options.enable_args_parsing()
        import execution
        import comfy.model_sampling as ms
        import comfy.supported_models as sm
        from comfy_extras.nodes_custom_sampler import ManualSigmas, SplitSigmas
    finally:
        sys.argv = saved_argv

    pkg_name = "qf_h3_flex_simple_live_plugin"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            INIT_PATH,
            submodule_search_locations=[str(PLUGIN_ROOT)],
        )
        plugin = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = plugin
        spec.loader.exec_module(plugin)
    else:
        plugin = sys.modules[pkg_name]

    env = {
        "execution": execution,
        "ms": ms,
        "sm": sm,
        "ManualSigmas": ManualSigmas,
        "SplitSigmas": SplitSigmas,
        "plugin": plugin,
    }
    _COMFY_CACHE["env"] = env
    return env


def _assert_init_registration_order(init_src):
    tree = ast.parse(init_src)
    reg_class_lines = []
    reg_display_lines = []
    attach_lines = []
    wrap_lines = []
    has_import = False
    registered_class_entry = False
    registered_display_entry = False

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "qf_h3_flex_scheduler":
            if any(a.name == "QuantFuncH3FlexScheduler" for a in node.names):
                has_import = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "import_root_module":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "qf_h3_flex_scheduler":
                has_import = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
            _tgt_id = node.func.value.id if isinstance(node.func.value, ast.Name) else (
                node.func.value.attr if isinstance(node.func.value, ast.Attribute) else None
            )
            if _tgt_id == "NODE_CLASS_MAPPINGS":
                reg_class_lines.append(node.lineno)
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        for k, v in zip(arg.keys, arg.values):
                            if isinstance(k, ast.Constant) and k.value == "QuantFuncH3FlexScheduler":
                                if isinstance(v, ast.Name) and v.id == "QuantFuncH3FlexScheduler":
                                    registered_class_entry = True
            elif _tgt_id == "NODE_DISPLAY_NAME_MAPPINGS":
                reg_display_lines.append(node.lineno)
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        for k, v in zip(arg.keys, arg.values):
                            if isinstance(k, ast.Constant) and k.value == "QuantFuncH3FlexScheduler":
                                if isinstance(v, ast.Constant) and v.value == "QuantFunc MiniMax-H3 Flex Scheduler":
                                    registered_display_entry = True
        if isinstance(node, ast.Assign):
            for tg in node.targets:
                if isinstance(tg, ast.Subscript):
                    _sub_id = tg.value.id if isinstance(tg.value, ast.Name) else (
                        tg.value.attr if isinstance(tg.value, ast.Attribute) else None
                    )
                    key = tg.slice.value if isinstance(tg.slice, ast.Constant) else None
                    if _sub_id == "NODE_CLASS_MAPPINGS" and key == "QuantFuncH3FlexScheduler":
                        reg_class_lines.append(node.lineno)
                        registered_class_entry = True
                    elif _sub_id == "NODE_DISPLAY_NAME_MAPPINGS" and key == "QuantFuncH3FlexScheduler":
                        reg_display_lines.append(node.lineno)
                        registered_display_entry = True
        if isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == "_qf_add_log_level")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "_qf_add_log_level")
        ):
            attach_lines.append(node.lineno)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("console_safe_nodes"):
            if "NODE_CLASS_MAPPINGS" in ast.unparse(node):
                wrap_lines.append(node.lineno)

    if not has_import:
        raise AssertionError("__init__.py does not import QuantFuncH3FlexScheduler from .qf_h3_flex_scheduler")
    if not registered_class_entry:
        raise AssertionError("__init__.py does not register QuantFuncH3FlexScheduler in NODE_CLASS_MAPPINGS")
    if not registered_display_entry:
        raise AssertionError(
            "__init__.py does not register 'QuantFunc MiniMax-H3 Flex Scheduler' in NODE_DISPLAY_NAME_MAPPINGS"
        )
    if not attach_lines or not wrap_lines:
        raise AssertionError("__init__.py missing _qf_add_log_level or console_safe_nodes call")
    if max(reg_class_lines) >= min(attach_lines):
        raise AssertionError("NODE_CLASS_MAPPINGS registration appears at or after _qf_add_log_level")
    if max(reg_class_lines) >= min(wrap_lines):
        raise AssertionError("NODE_CLASS_MAPPINGS registration appears at or after console_safe_nodes")
    if max(reg_display_lines) >= min(wrap_lines):
        raise AssertionError("NODE_DISPLAY_NAME_MAPPINGS registration appears at or after console_safe_nodes")


class TestSchedules(unittest.TestCase):
    def setUp(self):
        self.node = sched_mod.QuantFuncH3FlexScheduler()
        self.h3_model = _wrap_model(_FakeModelSamplingAV(shift=12.0))

    def test_6step_exact_pika_and_manual_sigmas_parity_plus_split_3_3(self):
        (sig6,) = self.node.get_sigmas(self.h3_model, "6")
        (sig_default,) = self.node.get_sigmas(self.h3_model)
        self.assertTrue(torch.equal(sig6, sig_default))
        self.assertEqual(sig6.ndim, 1)
        self.assertEqual(sig6.shape, (7,))
        self.assertEqual(sig6.dtype, torch.float32)
        self.assertEqual(sig6.device.type, "cpu")
        self.assertEqual(sig6[0].item(), 1.0)
        self.assertEqual(sig6[-1].item(), 0.0)
        ref = torch.tensor(_PIKA_6STEP_REF, dtype=torch.float32)
        self.assertTrue(torch.equal(sig6, ref), f"got {sig6.tolist()} != ref {ref.tolist()}")
        manual = torch.tensor(_MANUAL_6STEP_STR, dtype=torch.float32)
        self.assertLess(float((sig6 - manual).abs().max().item()), 5e-7)

        # SplitSigmas(step=3) (3 + 3 Flex double-sampling) & generic SplitSigmas(step=2) compatibility
        for step, exp_hi_len, exp_lo_len, exp_split in (
            (3, 4, 4, 0.8),
            (2, 3, 5, 0.9230769276618958),
        ):
            hi = sig6[: step + 1]
            lo = sig6[step:]
            self.assertEqual(len(hi), exp_hi_len)
            self.assertEqual(len(lo), exp_lo_len)
            self.assertTrue(torch.equal(hi[-1], lo[0]))
            self.assertAlmostEqual(hi[-1].item(), exp_split, delta=1e-6)
            for seg in (hi, lo):
                self.assertGreaterEqual(len(seg), 2)
                self.assertTrue(bool(torch.all(torch.isfinite(seg))))
                self.assertGreater(seg[0].item(), seg[-1].item())
                self.assertTrue(bool(torch.all(seg[:-1] > seg[1:])))

        raw_ref = os.environ.get("H3_FLEX_REF_SRC", "").strip()
        ref_src = Path(raw_ref) if raw_ref else None
        if ref_src is not None and ref_src.is_dir():
            sys.path.insert(0, str(ref_src))
            try:
                import importlib as _imp

                sched_ref_mod = _imp.import_module("schedules")
                ref_cls = getattr(sched_ref_mod, "H3SigmaSchedule", None)
                if ref_cls is not None:
                    ref_ladder = ref_cls(
                        {"denoising_step_list": [1000, 750, 500, 250, 100, 40, 0]}
                    ).video_ladder
                    self.assertTrue(torch.equal(sig6, ref_ladder))
            except ImportError:
                pass
            finally:
                if sys.path and sys.path[0] == str(ref_src):
                    sys.path.pop(0)

        comfy_env = _maybe_get_comfy_env()
        if comfy_env is not None and sched_mod is REAL_SCHED_MOD:
            h3_ms = comfy_env["ms"].ModelSamplingAV(comfy_env["sm"].MiniMaxH3({"image_model": "minimax_h3"}))
            live_model = _wrap_model(h3_ms)
            live_node = comfy_env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3FlexScheduler"]()
            (live_sig6,) = live_node.get_sigmas(live_model, "6")
            (manual_live,) = comfy_env["ManualSigmas"].execute(
                "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
            )
            self.assertTrue(torch.equal(live_sig6, ref))
            self.assertLess(float((live_sig6 - manual_live).abs().max().item()), 5e-7)

            hi3_live, lo3_live = comfy_env["SplitSigmas"].execute(live_sig6, 3)
            self.assertEqual(hi3_live.shape, (4,))
            self.assertEqual(lo3_live.shape, (4,))
            self.assertTrue(torch.equal(hi3_live, ref[:4]))
            self.assertTrue(torch.equal(lo3_live, ref[3:]))
            self.assertTrue(torch.equal(hi3_live[-1], lo3_live[0]))
            self.assertAlmostEqual(hi3_live[-1].item(), 0.8, delta=1e-6)
            for seg in (hi3_live, lo3_live):
                self.assertTrue(bool(torch.all(torch.isfinite(seg))))
                self.assertTrue(bool(torch.all(seg[:-1] > seg[1:])))

            hi2_live, lo2_live = comfy_env["SplitSigmas"].execute(live_sig6, 2)
            self.assertEqual(hi2_live.shape, (3,))
            self.assertEqual(lo2_live.shape, (5,))
            self.assertTrue(torch.equal(hi2_live[-1], lo2_live[0]))

    def test_all_five_dropdown_choices_6_to_10(self):
        comfy_env = _maybe_get_comfy_env()
        live_model = None
        live_node = None
        if comfy_env is not None and sched_mod is REAL_SCHED_MOD:
            h3_ms = comfy_env["ms"].ModelSamplingAV(comfy_env["sm"].MiniMaxH3({"image_model": "minimax_h3"}))
            live_model = _wrap_model(h3_ms)
            live_node = comfy_env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3FlexScheduler"]()

        for choice in ("4", "6", "7", "8", "9", "10"):
            k = int(choice)
            (sig,) = self.node.get_sigmas(self.h3_model, choice)
            self.assertEqual(sig.ndim, 1)
            self.assertEqual(sig.shape, (k + 1,))
            self.assertEqual(sig.dtype, torch.float32)
            self.assertEqual(sig.device.type, "cpu")
            self.assertEqual(sig[0].item(), 1.0)
            self.assertEqual(sig[-1].item(), 0.0)
            self.assertTrue(bool(torch.all(torch.isfinite(sig))))
            self.assertTrue(bool(torch.all(sig[:-1] > sig[1:])), f"not strictly decreasing for steps={choice}")
            if live_node is not None:
                (live_sig,) = live_node.get_sigmas(live_model, choice)
                self.assertTrue(torch.equal(live_sig, sig))

    def test_4step_and_curved_4step_native_solver(self):
        # Pure-Python 4-step standard and two_stage_sharp remain strictly decreasing length-5 schedules
        for sched_name in ("standard", "two_stage_sharp", "simple"):
            (sig4,) = self.node.get_sigmas(self.h3_model, "4", sched_name)
            self.assertEqual(sig4.shape, (5,))
            self.assertEqual(sig4[0].item(), 1.0)
            self.assertEqual(sig4[-1].item(), 0.0)
            self.assertTrue(bool(torch.all(sig4[:-1] > sig4[1:])))

        # Native qf_enhance_progressive_step(SOLVE_SIGMAS) path for curved_4step
        seen_calls = []
        curved_anchors = (1.0, 0.72, 0.38, 0.12, 0.0)

        def _fake_prog_step(params_ptr):
            p = params_ptr.contents
            seen_calls.append({
                "mode": int(p.mode),
                "curve_preset": int(p.curve_preset),
                "num_steps": int(p.num_steps),
                "shift_video": float(p.shift_video),
                "shift_audio": float(p.shift_audio),
                "sigmas_capacity": int(p.sigmas_capacity),
            })
            if int(p.mode) != 0 or int(p.curve_preset) != 1:
                return 1
            n = int(p.num_steps)
            if int(p.sigmas_capacity) < n + 1:
                return 1
            sv = float(p.shift_video)
            sa = float(p.shift_audio)
            knots = sched_mod.flex_interp_knots(n, anchors=curved_anchors)
            for i, q in enumerate(knots):
                p.out_video_sigmas[i] = float(_time_snr_shift(sv, q))
                if p.out_audio_sigmas:
                    p.out_audio_sigmas[i] = float(_time_snr_shift(sa, q))
            return 0

        fake_lib = SimpleNamespace(
            qf_enhance_plan_regions=lambda _p: 0,
            qf_enhance_crop_regions=lambda _p: 0,
            qf_enhance_stitch_regions=lambda _p: 0,
            qf_enhance_progressive_step=_fake_prog_step,
            qf_last_error=lambda: b"",
        )

        with mock.patch.object(sched_mod, "_require_enhance_lib", return_value=fake_lib):
            (sig4_curved,) = self.node.get_sigmas(self.h3_model, "4", "curved_4step")
        expected_v = torch.tensor([1.0, 0.968610, 0.880309, 0.620690, 0.0], dtype=torch.float32)
        self.assertEqual(sig4_curved.shape, (5,))
        self.assertLess(float((sig4_curved - expected_v).abs().max().item()), 1e-5)
        self.assertEqual(len(seen_calls), 1)
        self.assertEqual(seen_calls[0]["mode"], 0)
        self.assertEqual(seen_calls[0]["curve_preset"], 1)
        self.assertEqual(seen_calls[0]["num_steps"], 4)
        self.assertEqual(seen_calls[0]["shift_video"], 12.0)
        self.assertEqual(seen_calls[0]["shift_audio"], 3.0)

        # Follows live shift on non-12.0 model_sampling and supports 6-step curved schedule too
        m5 = _wrap_model(_FakeModelSamplingAV(shift=5.0, audio_shift=2.0))
        with mock.patch.object(sched_mod, "_require_enhance_lib", return_value=fake_lib):
            (sig4_m5,) = self.node.get_sigmas(m5, "4", "curved_4step")
            (sig6_curved,) = self.node.get_sigmas(self.h3_model, "6", "curved_4step")
        self.assertGreater(float((sig4_m5 - sig4_curved).abs().max().item()), 0.05)
        self.assertEqual(sig6_curved.shape, (7,))
        self.assertTrue(bool(torch.all(sig6_curved[:-1] > sig6_curved[1:])))
        self.assertEqual(seen_calls[-2]["shift_video"], 5.0)
        self.assertEqual(seen_calls[-2]["shift_audio"], 2.0)
        self.assertEqual(seen_calls[-1]["num_steps"], 6)
        # Generic math supports arbitrary steps >= 2
        knots2 = sched_mod.flex_interp_knots(2)
        self.assertEqual(len(knots2), 3)
        self.assertTrue(knots2[0] > knots2[1] > knots2[2])

    def test_flex_interp_knots_exact_divmod_hits(self):
        anchors = [float(p.strip()) for p in sched_mod.DEFAULT_FLEX_ANCHORS.split(",")]
        self.assertEqual(sched_mod.flex_interp_knots(6), anchors)
        self.assertEqual(sched_mod.flex_interp_knots(3), [1.0, 0.5, 0.1, 0.0])

        knots12 = sched_mod.flex_interp_knots(12)
        self.assertEqual(len(knots12), 13)
        for j in range(7):
            self.assertEqual(knots12[2 * j], anchors[j])
        for j in range(6):
            self.assertAlmostEqual(knots12[2 * j + 1], 0.5 * (anchors[j] + anchors[j + 1]), places=15)

        # M07 witness: m=22, steps=22, i=15 -> (15 / 22) * 22 == 14.999999999999998
        anchors22 = [round(1.0 - j / 23.0, 6) for j in range(22)] + [0.0]
        anchors22[0] = 1.0
        knots22 = sched_mod.flex_interp_knots(22, anchors=anchors22)
        self.assertEqual(knots22[15], anchors22[15])
        self.assertEqual(knots22, anchors22)

    def test_two_stage_sharp_preset_6step_kn897_8step_kn8_and_all_step_counts(self):
        # 6-step two_stage_sharp == kn897 exact shift=12 curve
        kn897_anchors = [1.0, 0.80, 0.60, 0.42, 0.15, 0.03, 0.0]
        ref_kn897 = torch.tensor([_time_snr_shift(12.0, q) for q in kn897_anchors], dtype=torch.float32)
        (sig6_sharp,) = self.node.get_sigmas(self.h3_model, "6", "two_stage_sharp")
        self.assertTrue(torch.equal(sig6_sharp, ref_kn897))
        self.assertAlmostEqual(sig6_sharp[3].item(), 0.8967971801757812, delta=1e-6)
        (sig6_std,) = self.node.get_sigmas(self.h3_model, "6", "standard")
        self.assertGreater(sig6_sharp[3].item(), sig6_std[3].item() + 0.09)

        # 8-step two_stage_sharp == kn8 exact float32 match
        kn8_knots = [1.0, 0.85, 0.70, 0.555, 0.42, 0.2175, 0.09, 0.0225, 0.0]
        ref_kn8 = torch.tensor([_time_snr_shift(12.0, q) for q in kn8_knots], dtype=torch.float32)
        (sig8_sharp,) = self.node.get_sigmas(self.h3_model, "8", "two_stage_sharp")
        self.assertTrue(torch.equal(sig8_sharp, ref_kn8))
        self.assertAlmostEqual(sig8_sharp[3].item(), 0.9373680949211121, delta=1e-5)
        self.assertAlmostEqual(sig8_sharp[5].item(), 0.7693440914154053, delta=1e-5)

        # All 5 choices (6/7/8/9/10) strictly decreasing and finite under two_stage_sharp
        for choice in ("6", "7", "8", "9", "10"):
            k = int(choice)
            (sig,) = self.node.get_sigmas(self.h3_model, choice, "two_stage_sharp")
            self.assertEqual(sig.shape, (k + 1,))
            self.assertEqual(sig[0].item(), 1.0)
            self.assertEqual(sig[-1].item(), 0.0)
            self.assertTrue(bool(torch.all(torch.isfinite(sig))))
            self.assertTrue(bool(torch.all(sig[:-1] > sig[1:])), f"two_stage_sharp not decreasing for {choice}")

        # Live arbitrary shift polymorphism under two_stage_sharp
        for live_shift in (5.0, 3.7, 1.0):
            m_live = _wrap_model(_FakeDiscreteFlow(shift=live_shift))
            (sig_live,) = self.node.get_sigmas(m_live, "8", "two_stage_sharp")
            exp_live = torch.tensor([_time_snr_shift(live_shift, q) for q in kn8_knots], dtype=torch.float32)
            self.assertTrue(torch.equal(sig_live, exp_live))
            self.assertGreater(float((sig_live - sig8_sharp).abs().max().item()), 0.03)

    def test_simple_preset_uniform_q_grid_and_pure_python(self):
        # 4-step simple at shift=12 matches official LightX2V / BasicScheduler(simple, 4) exact sigmas
        ref4_s12 = torch.tensor(
            [_time_snr_shift(12.0, q) for q in (1.0, 0.75, 0.5, 0.25, 0.0)],
            dtype=torch.float32,
        )
        with mock.patch.object(
            sched_mod, "_require_enhance_lib", side_effect=AssertionError("simple must stay pure-Python")
        ):
            (sig4,) = self.node.get_sigmas(self.h3_model, "4", "simple")
        self.assertTrue(torch.equal(sig4, ref4_s12))
        self.assertAlmostEqual(sig4[1].item(), 12.0 * 0.75 / (1.0 + 11.0 * 0.75), delta=1e-6)
        self.assertAlmostEqual(sig4[2].item(), 12.0 * 0.5 / (1.0 + 11.0 * 0.5), delta=1e-6)
        self.assertAlmostEqual(sig4[3].item(), 0.8, delta=1e-6)

        # Tracks live shift (e.g. shift=6 for 768p FL2VA Turbo)
        m6 = _wrap_model(_FakeModelSamplingAV(shift=6.0, audio_shift=3.0))
        ref4_s6 = torch.tensor(
            [_time_snr_shift(6.0, q) for q in (1.0, 0.75, 0.5, 0.25, 0.0)],
            dtype=torch.float32,
        )
        (sig4_s6,) = self.node.get_sigmas(m6, "4", "simple")
        self.assertTrue(torch.equal(sig4_s6, ref4_s6))

        # All step choices (4/6/7/8/9/10) produce exact uniform q-grid sigmas
        for choice in sched_mod.STEP_CHOICES:
            k = int(choice)
            ref = torch.tensor(
                [_time_snr_shift(12.0, (k - i) / k) for i in range(k + 1)],
                dtype=torch.float32,
            )
            (sig,) = self.node.get_sigmas(self.h3_model, choice, "simple")
            self.assertEqual(sig.shape, (k + 1,))
            self.assertTrue(torch.equal(sig, ref))


class TestModelSampling(unittest.TestCase):
    def setUp(self):
        self.node = sched_mod.QuantFuncH3FlexScheduler()

    def test_follows_live_arbitrary_model_sampling_shift(self):
        m12 = _wrap_model(_FakeModelSamplingAV(shift=12.0))
        mutable_ms = _FakeDiscreteFlow(shift=12.0)
        mutable_model = _wrap_model(mutable_ms)

        for live_shift in (5.0, 3.7, 1.0):
            model = _wrap_model(_FakeDiscreteFlow(shift=live_shift))
            for choice in ("6", "7", "8", "9", "10"):
                (s12,) = self.node.get_sigmas(m12, choice)
                (s_live,) = self.node.get_sigmas(model, choice)
                knots = sched_mod.flex_interp_knots(int(choice))
                expected = torch.tensor([_time_snr_shift(live_shift, q) for q in knots], dtype=torch.float32)
                self.assertTrue(torch.equal(s_live, expected))
                self.assertGreater(float((s_live - s12).abs().max().item()), 0.03)

        mutable_ms.shift = 5.0
        (s_mut,) = self.node.get_sigmas(mutable_model, "6")
        (s_ref5,) = self.node.get_sigmas(_wrap_model(_FakeDiscreteFlow(shift=5.0)), "6")
        self.assertTrue(torch.equal(s_mut, s_ref5))

        comfy_env = _maybe_get_comfy_env()
        if comfy_env is not None and sched_mod is REAL_SCHED_MOD:
            for live_shift in (5.0, 3.7):
                flow = comfy_env["ms"].ModelSamplingDiscreteFlow()
                flow.set_parameters(shift=live_shift)
                (s_live,) = self.node.get_sigmas(_wrap_model(flow), "6")
                self.assertAlmostEqual(s_live[1].item(), _time_snr_shift(live_shift, 0.75), delta=1e-6)

    def test_non_flow_polymorphic_and_edge_guards(self):
        (s_flux,) = self.node.get_sigmas(_wrap_model(_FakeFlux()), "6")
        self.assertEqual(s_flux[0].item(), 1.0)
        self.assertEqual(s_flux[-1].item(), 0.0)
        self.assertTrue(bool(torch.all(s_flux[:-1] > s_flux[1:])))

        (s_disc,) = self.node.get_sigmas(_wrap_model(_FakeDiscrete(14.614641)), "6")
        self.assertLess(s_disc[0].item(), 100.0)
        self.assertAlmostEqual(s_disc[0].item(), 14.614641, delta=1e-5)
        self.assertTrue(bool(torch.all(s_disc[:-1] > s_disc[1:])))

        (s_edm,) = self.node.get_sigmas(_wrap_model(_FakeEDM(0.002, 120.0)), "6")
        self.assertEqual(s_edm[0].item(), 120.0)
        self.assertTrue(bool(torch.all(s_edm[:-1] > s_edm[1:])))

        (s_sc,) = self.node.get_sigmas(_wrap_model(_FakeStableCascade()), "6")
        self.assertLess(s_sc[0].item(), 100.0)
        self.assertTrue(bool(torch.all(s_sc[:-1] > s_sc[1:])))

        (s_sn,) = self.node.get_sigmas(_wrap_model(_FakeSenseNova(shift=3.0)), "6")
        self.assertEqual(s_sn[0].item(), 1.0)
        self.assertEqual(s_sn[-1].item(), 0.0)
        self.assertTrue(bool(torch.all(s_sn[:-1] > s_sn[1:])))

        (s_min,) = self.node.get_sigmas(_wrap_model(_MinimalDuckSampling(shift=4.0)), "6")
        self.assertEqual(s_min[0].item(), 1.0)
        self.assertTrue(bool(torch.all(s_min[:-1] > s_min[1:])))

        # -0.0 normalization to +0.0
        neg_zero_scalar = sched_mod._as_scalar_float(-0.0, "neg_zero")
        self.assertEqual(neg_zero_scalar, 0.0)
        self.assertGreater(math.copysign(1.0, neg_zero_scalar), 0.0)
        ms_neg_zero = SimpleNamespace(sigma_max=1.0, percent_to_sigma=lambda p: -0.0)
        sig_neg_zero = sched_mod._sigma_from_q(ms_neg_zero, 0.5)
        self.assertEqual(sig_neg_zero, 0.0)
        self.assertGreater(math.copysign(1.0, sig_neg_zero), 0.0)

        # Tiny positive q = 1e-18 (M04 nextafter guard)
        tiny_sigma = sched_mod._sigma_from_q(_FakeDiscreteFlow(shift=12.0), 1e-18)
        self.assertGreater(tiny_sigma, 0.0)

        comfy_env = _maybe_get_comfy_env()
        if comfy_env is not None and sched_mod is REAL_SCHED_MOD:
            ms = comfy_env["ms"]
            for variant in (
                ms.ModelSamplingAV(comfy_env["sm"].MiniMaxH3({"image_model": "minimax_h3"})),
                ms.ModelSamplingDiscreteFlow(),
                ms.ModelSamplingFlux(),
                ms.ModelSamplingDiscrete(),
                ms.ModelSamplingContinuousEDM(),
                ms.StableCascadeSampling(),
            ):
                (s_real,) = self.node.get_sigmas(_wrap_model(variant), "6")
                self.assertLess(s_real[0].item(), 1000.0)
                self.assertAlmostEqual(s_real[0].item(), float(variant.sigma_max), delta=1e-4)
                self.assertTrue(bool(torch.all(s_real[:-1] > s_real[1:])))


class TestNodeContract(unittest.TestCase):
    def test_node_schema_registration_execution_and_console_safe(self):
        cls = sched_mod.QuantFuncH3FlexScheduler
        spec = cls.INPUT_TYPES()
        self.assertEqual(set(spec), {"required", "optional"})
        self.assertEqual(list(spec["required"]), ["model", "steps"])
        self.assertEqual(spec["required"]["model"], ("MODEL",))
        choices, opts = spec["required"]["steps"]
        self.assertEqual(choices, ["4", "6", "7", "8", "9", "10"])
        self.assertEqual(opts.get("default"), "6")
        self.assertIsInstance(opts.get("tooltip"), str)
        self.assertTrue(opts.get("tooltip"))
        self.assertEqual(list(spec["optional"]), ["schedule"])
        s_choices, s_opts = spec["optional"]["schedule"]
        self.assertEqual(s_choices, ["standard", "two_stage_sharp", "curved_4step", "simple"])
        self.assertEqual(s_opts.get("default"), "standard")
        self.assertIsInstance(s_opts.get("tooltip"), str)
        self.assertTrue(s_opts.get("tooltip"))
        self.assertNotIn("hidden", spec)

        self.assertEqual(cls.RETURN_TYPES, ("SIGMAS",))
        self.assertEqual(cls.FUNCTION, "get_sigmas")
        self.assertEqual(cls.CATEGORY, "model/sampling/schedulers")
        self.assertIsInstance(cls.DESCRIPTION, str)
        self.assertTrue(cls.DESCRIPTION)

        from _source_map import read_logical_source as _rls
        init_src = _rls(PLUGIN_ROOT, "__init__.py")
        _assert_init_registration_order(init_src)

        qfe_spec = importlib.util.spec_from_file_location("qf_engine_for_sched_test", PLUGIN_ROOT / "qf_engine.py")
        qfe = importlib.util.module_from_spec(qfe_spec)
        qfe_spec.loader.exec_module(qfe)

        class WrappedScheduler(cls):
            pass

        before_input_spec = inspect.getfullargspec(WrappedScheduler.INPUT_TYPES)
        before_fn_spec = inspect.getfullargspec(WrappedScheduler.get_sigmas)
        qfe.console_safe_nodes({"QuantFuncH3FlexScheduler": WrappedScheduler})
        self.assertTrue(getattr(WrappedScheduler.get_sigmas, "__qf_console_safe__", False))
        self.assertEqual(inspect.getfullargspec(WrappedScheduler.INPUT_TYPES), before_input_spec)
        self.assertEqual(inspect.getfullargspec(WrappedScheduler.get_sigmas), before_fn_spec)

        child_code = (
            "import importlib.util, sys, types\n"
            f"qfe_s = importlib.util.spec_from_file_location('qfe', {str(PLUGIN_ROOT / 'qf_engine.py')!r})\n"
            "qfe = importlib.util.module_from_spec(qfe_s); qfe_s.loader.exec_module(qfe)\n"
            f"mod_s = importlib.util.spec_from_file_location('qfs', {str(MODULE_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(mod_s); mod_s.loader.exec_module(mod)\n"
            "class W(mod.QuantFuncH3FlexScheduler): pass\n"
            "qfe.console_safe_nodes({'QuantFuncH3FlexScheduler': W})\n"
            "def _bad_get(k):\n"
            "    raise ValueError('bad \\u5f20\\u4e09\\U0001f600')\n"
            "m = types.SimpleNamespace(get_model_object=_bad_get)\n"
            "try:\n"
            "    W().get_sigmas(m, '6')\n"
            "    raise SystemExit(2)\n"
            "except ValueError as exc:\n"
            "    msg = str(exc)\n"
            "    msg.encode('cp932', 'strict')\n"
            "    assert hasattr(exc, 'qf_console_original'), 'missing qf_console_original'\n"
            "    assert '\\u5f20\\u4e09' in exc.qf_console_original\n"
        )
        env = dict(os.environ, PYTHONIOENCODING="cp932", PYTHONUTF8="0")
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            env=env,
            capture_output=True,
            encoding="cp932",
            errors="replace",
        )
        self.assertEqual(proc.returncode, 0, f"cp932 child failed: stdout={proc.stdout!r} stderr={proc.stderr!r}")

        comfy_env = _maybe_get_comfy_env()
        if comfy_env is not None and sched_mod is REAL_SCHED_MOD:
            import nodes as comfy_nodes

            live_cls = comfy_env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3FlexScheduler"]
            self.assertEqual(
                comfy_env["plugin"].NODE_DISPLAY_NAME_MAPPINGS["QuantFuncH3FlexScheduler"],
                "QuantFunc MiniMax-H3 Flex Scheduler",
            )
            self.assertTrue(getattr(live_cls.get_sigmas, "__qf_console_safe__", False))

            class _MockModelSrc:
                RETURN_TYPES = ("MODEL",)

            prompt = {
                "1": {"class_type": "_MockModelSrc", "inputs": {}},
                "12": {"class_type": "QuantFuncH3FlexScheduler", "inputs": {"model": ["1", 0], "steps": "6"}},
            }
            with mock.patch.dict(
                comfy_nodes.NODE_CLASS_MAPPINGS,
                {"_MockModelSrc": _MockModelSrc, "QuantFuncH3FlexScheduler": live_cls},
            ):
                for choice in ("4", "6", "7", "8", "9", "10"):
                    prompt["12"]["inputs"]["steps"] = choice
                    ok, errs, _ = asyncio.run(
                        comfy_env["execution"].validate_inputs("p", prompt, "12", {"1": (True, [], [])})
                    )
                    self.assertTrue(ok, f"validate_inputs failed for {choice}: {errs}")

                for bad_choice in ("5", "11", 6):
                    prompt["12"]["inputs"]["steps"] = bad_choice
                    ok, errs, _ = asyncio.run(
                        comfy_env["execution"].validate_inputs("p", prompt, "12", {"1": (True, [], [])})
                    )
                    self.assertFalse(ok, f"validate_inputs unexpectedly accepted {bad_choice!r}")

                prompt["12"]["inputs"]["steps"] = "8"
                for sched_choice in ("standard", "two_stage_sharp", "curved_4step", "simple"):
                    prompt["12"]["inputs"]["schedule"] = sched_choice
                    ok, errs, _ = asyncio.run(
                        comfy_env["execution"].validate_inputs("p", prompt, "12", {"1": (True, [], [])})
                    )
                    self.assertTrue(ok, f"validate_inputs failed for schedule={sched_choice}: {errs}")

                for bad_sched in ("lowtail", "STANDARD", "", None, True, 123):
                    prompt["12"]["inputs"]["schedule"] = bad_sched
                    ok, errs, _ = asyncio.run(
                        comfy_env["execution"].validate_inputs("p", prompt, "12", {"1": (True, [], [])})
                    )
                    self.assertFalse(ok, f"validate_inputs unexpectedly accepted schedule={bad_sched!r}")

            inputs, _, _ = comfy_env["execution"].get_input_data(
                {"model": ["1", 0], "steps": "8", "schedule": "two_stage_sharp"}, live_cls, "12"
            )
            self.assertEqual(inputs["steps"], ["8"])
            self.assertEqual(inputs["schedule"], ["two_stage_sharp"])

    def test_degraded_import_keeps_node_mappings_empty(self):
        child_code = (
            "import importlib.util, sys\n"
            "for k in ('comfy', 'comfy.model_management', 'comfy.supported_models'):\n"
            "    sys.modules[k] = None\n"
            f"spec = importlib.util.spec_from_file_location('qf_degraded_pkg', {str(INIT_PATH)!r}, "
            f"submodule_search_locations=[{str(PLUGIN_ROOT)!r}])\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['qf_degraded_pkg'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "assert mod._IMPORT_OK is False, mod._IMPORT_OK\n"
            "assert mod.NODE_CLASS_MAPPINGS == {}, mod.NODE_CLASS_MAPPINGS\n"
            "assert mod.NODE_DISPLAY_NAME_MAPPINGS == {}, mod.NODE_DISPLAY_NAME_MAPPINGS\n"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, f"degraded import failed: stdout={proc.stdout!r} stderr={proc.stderr!r}")

    def test_module_imports_without_torch_or_comfy(self):
        child_code = (
            "import importlib.util, json, sys, types\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['comfy'] = None\n"
            f"spec = importlib.util.spec_from_file_location('qf_pure', {str(MODULE_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "ms = types.SimpleNamespace(\n"
            "    sigma_max=1.0,\n"
            "    percent_to_sigma=lambda p: 12.0 * (1.0 - p) / (1.0 + 11.0 * (1.0 - p)),\n"
            ")\n"
            "m = types.SimpleNamespace(get_model_object=lambda k: ms if k == 'model_sampling' else None)\n"
            "out = {s: mod.compute_sigmas_list(m, s, 'two_stage_sharp') for s in mod.STEP_CHOICES}\n"
            "assert all(len(v) == int(s) + 1 and v[0] == 1.0 and v[-1] == 0.0 for s, v in out.items())\n"
            "print(json.dumps(out))\n"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, f"pure-python import failed: stdout={proc.stdout!r} stderr={proc.stderr!r}")
        data = json.loads(proc.stdout)
        self.assertEqual(set(data), {"4", "6", "7", "8", "9", "10"})


class TestNegative(unittest.TestCase):
    def setUp(self):
        self.node = sched_mod.QuantFuncH3FlexScheduler()
        self.h3_model = _wrap_model(_FakeModelSamplingAV(shift=12.0))

    def test_invalid_steps_rejected(self):
        for bad_steps in ("5", "11", "0", "-6", "6.0", " 6 ", "", 6, True, False, None, 10 ** 400):
            with self.subTest(bad_steps=bad_steps):
                with self.assertRaises(ValueError):
                    sched_mod.compute_sigmas_list(self.h3_model, bad_steps)
                with self.assertRaises(ValueError):
                    self.node.get_sigmas(self.h3_model, bad_steps)

    def test_invalid_schedule_rejected(self):
        for bad_sched in ("lowtail", "STANDARD", " two_stage_sharp ", "", None, True, False, 123, ["standard"]):
            with self.subTest(bad_schedule=bad_sched):
                with self.assertRaises(ValueError):
                    sched_mod.compute_sigmas_list(self.h3_model, "6", bad_sched)
                with self.assertRaises(ValueError):
                    self.node.get_sigmas(self.h3_model, "6", bad_sched)

    def test_flex_interp_knots_bad_inputs_rejected(self):
        for bad_steps in (0, -1, True, False, 5.5, 10001, 10 ** 400):
            with self.subTest(bad_steps=bad_steps):
                with self.assertRaises(ValueError):
                    sched_mod.flex_interp_knots(bad_steps)

        for bad_anchors in ("bad", [1.0], [True, 0.0], [1.0, 10 ** 400, 0.0], [1.0, float("nan"), 0.0]):
            with self.subTest(bad_anchors=bad_anchors):
                with self.assertRaises(ValueError):
                    sched_mod.flex_interp_knots(6, anchors=bad_anchors)

    def test_invalid_model_and_broken_model_sampling(self):
        bad_models = (
            None,
            SimpleNamespace(),
            SimpleNamespace(get_model_object=123),
            SimpleNamespace(get_model_object=lambda k: None),
            SimpleNamespace(get_model_object=lambda k: SimpleNamespace(percent_to_sigma=123)),
        )
        for m in bad_models:
            with self.assertRaises(ValueError):
                self.node.get_sigmas(m, "6")

        def _raise_val(msg):
            raise ValueError(msg)

        def _raise_rt(msg):
            raise RuntimeError(msg)

        for fn in (lambda k: _raise_val("bad get"), lambda k: _raise_rt("broken get")):
            with self.assertRaises(ValueError):
                self.node.get_sigmas(SimpleNamespace(get_model_object=fn), "6")

        class _RaisingSigmaMax:
            def __init__(self, exc_cls):
                self._exc_cls = exc_cls

            @property
            def sigma_max(self):
                raise self._exc_cls("broken sigma_max")

            def percent_to_sigma(self, p):
                return 1.0 - p

        for exc_cls in (ValueError, RuntimeError):
            with self.assertRaises(ValueError):
                self.node.get_sigmas(_wrap_model(_RaisingSigmaMax(exc_cls)), "6")

        for bad_smax in ("bad", True, torch.tensor([1.0, 2.0]), 10 ** 400, float("nan"), -0.1):
            ms = SimpleNamespace(sigma_max=bad_smax, percent_to_sigma=lambda p: 1.0 - p)
            with self.assertRaises(ValueError):
                self.node.get_sigmas(_wrap_model(ms), "6")

        for fn in (lambda p: _raise_val("bad p0"), lambda p: _raise_rt("broken p0")):
            ms_no_smax = SimpleNamespace(percent_to_sigma=fn)
            with self.assertRaises(ValueError):
                self.node.get_sigmas(_wrap_model(ms_no_smax), "6")

        for fn in (lambda p: _raise_val("bad p"), lambda p: _raise_rt("broken p")):
            ms_mid = SimpleNamespace(sigma_max=1.0, percent_to_sigma=fn)
            with self.assertRaises(ValueError):
                self.node.get_sigmas(_wrap_model(ms_mid), "6")

        for bad_pts in (
            lambda p: None,
            lambda p: True,
            lambda p: torch.tensor(True),
            lambda p: torch.tensor([0.5, 0.4]),
            lambda p: float("nan"),
            lambda p: float("inf"),
            lambda p: -0.1,
            lambda p: 10 ** 400,
            lambda p: p,  # non-decreasing (yields increasing sigmas)
        ):
            ms = SimpleNamespace(sigma_max=1.0, percent_to_sigma=bad_pts)
            with self.assertRaises(ValueError):
                self.node.get_sigmas(_wrap_model(ms), "6")

    def test_curved_4step_legacy_53_symbol_engine_fail_closed(self):
        qfe_spec = importlib.util.spec_from_file_location("qf_engine_for_sched_c04", PLUGIN_ROOT / "qf_engine.py")
        qfe = importlib.util.module_from_spec(qfe_spec)
        qfe_spec.loader.exec_module(qfe)
        attrs = {sym: mock.MagicMock(name=sym) for sym, _, _ in qfe._CAPI_SIGNATURES}
        attrs["qf_last_error"] = lambda: b"legacy"
        lib53 = SimpleNamespace(**attrs)
        qfe._bind(lib53)

        with mock.patch.object(sched_mod, "_import_qf_modules", return_value=(None, SimpleNamespace(load_lib=lambda: lib53))):
            with self.assertRaises(RuntimeError) as ctx1:
                sched_mod.compute_sigmas_list(self.h3_model, "4", "curved_4step")
            with self.assertRaises(RuntimeError) as ctx2:
                self.node.get_sigmas(self.h3_model, "4", "curved_4step")
        self.assertIn("update.py --engine-only", str(ctx1.exception))
        self.assertIn("update.py --engine-only", str(ctx2.exception))

    def test_float32_quantization_collapse_rejected(self):
        # Strictly decreasing in float64 (1.0 > 1.0 - 1e-10 > ... > 0.0), collapses to duplicate 1.0 in float32.
        class _NearOneCollapseSampling:
            sigma_max = 1.0

            def percent_to_sigma(self, percent):
                return 1.0 - 1e-10 * percent

        model = _wrap_model(_NearOneCollapseSampling())
        f64 = sched_mod.compute_sigmas_list(model, "6")
        self.assertEqual(len(f64), 7)
        self.assertTrue(all(a > b for a, b in zip(f64, f64[1:])))
        with self.assertRaises(ValueError):
            self.node.get_sigmas(model, "6")


class TestMutations(unittest.TestCase):
    def _run_with_mutated_module(self, mutator_fn, test_case_cls, method_name):
        orig_src = MODULE_PATH.read_text(encoding="utf-8")
        mutated_src = mutator_fn(orig_src)
        self.assertNotEqual(mutated_src, orig_src, "mutation did not alter module source")
        ns = {"__name__": "qf_h3_flex_scheduler_mutated"}
        exec(compile(mutated_src, str(MODULE_PATH), "exec"), ns)
        mutated_mod = SimpleNamespace(**ns)
        with mock.patch.object(sys.modules[__name__], "sched_mod", mutated_mod):
            with self.assertRaises(AssertionError):
                test_case_cls(method_name).debug()

    def _replace_func_ast(self, src, func_name, new_func_src):
        tree = ast.parse(src)
        new_fn = ast.parse(new_func_src).body[0]
        replaced = False
        for i, node in enumerate(tree.body):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                tree.body[i] = new_fn
                replaced = True
                break
        if not replaced:
            raise AssertionError(f"function {func_name} not found in module")
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)

    # M01
    def test_mutation_hardcoded_shift_12_fails(self):
        mutated_fn = (
            "def _sigma_from_q(model_sampling, q):\n"
            "    if q <= 0.0:\n"
            "        return 0.0\n"
            "    if q >= 1.0:\n"
            "        return 1.0\n"
            "    return 12.0 * q / (1.0 + 11.0 * q)\n"
        )
        self._run_with_mutated_module(
            lambda src: self._replace_func_ast(src, "_sigma_from_q", mutated_fn),
            TestModelSampling,
            "test_follows_live_arbitrary_model_sampling_shift",
        )

    # M02
    def test_mutation_missing_sigma_max_sentinel_guard_fails(self):
        def mutate(src):
            target = (
                "        if smax is not None:\n"
                "            return _as_scalar_float(smax, \"model_sampling.sigma_max\")"
            )
            self.assertIn(target, src)
            return src.replace(target, "        if False:\n            return 0.0", 1)

        self._run_with_mutated_module(
            mutate, TestModelSampling, "test_non_flow_polymorphic_and_edge_guards"
        )

    # M03
    def test_mutation_omit_float32_postcheck_fails(self):
        def mutate(src):
            target = (
                "        if out.numel() >= 2 and not (bool(torch.all(torch.isfinite(out))) "
                "and bool(torch.all(out[:-1] > out[1:]))):"
            )
            self.assertIn(target, src)
            return src.replace(target, "        if False:", 1)

        self._run_with_mutated_module(mutate, TestNegative, "test_float32_quantization_collapse_rejected")

    # M04
    def test_mutation_omit_nextafter_guard_fails(self):
        def mutate(src):
            target = "    if percent >= 1.0:\n        percent = math.nextafter(1.0, 0.0)"
            self.assertIn(target, src)
            return src.replace(target, "    if False:\n        pass", 1)

        self._run_with_mutated_module(
            mutate, TestModelSampling, "test_non_flow_polymorphic_and_edge_guards"
        )

    # M05
    def test_mutation_missing_strict_steps_validation_fails(self):
        mutated_fn = (
            "def _validate_step_choice(steps):\n"
            "    return int(steps)\n"
        )
        self._run_with_mutated_module(
            lambda src: self._replace_func_ast(src, "_validate_step_choice", mutated_fn),
            TestNegative,
            "test_invalid_steps_rejected",
        )

    # M06
    def test_mutation_registration_after_wrappers_fails(self):
        from _source_map import read_logical_source as _rls
        init_src = _rls(PLUGIN_ROOT, "__init__.py")
        mutated = init_src.replace('        "QuantFuncH3FlexScheduler": QuantFuncH3FlexScheduler,\n', "", 1)
        mutated = mutated.replace(
            '        "QuantFuncH3FlexScheduler": "QuantFunc MiniMax-H3 Flex Scheduler",\n', "", 1
        )
        mutated += (
            '\nNODE_CLASS_MAPPINGS["QuantFuncH3FlexScheduler"] = QuantFuncH3FlexScheduler\n'
            'NODE_DISPLAY_NAME_MAPPINGS["QuantFuncH3FlexScheduler"] = "QuantFunc MiniMax-H3 Flex Scheduler"\n'
        )
        self.assertNotEqual(mutated, init_src)
        with self.assertRaises(AssertionError):
            _assert_init_registration_order(mutated)

    # M07
    def test_mutation_float_division_instead_of_divmod_fails(self):
        def mutate(src):
            target = (
                "        idx, rem = divmod(i * m, steps)\n"
                "        if rem == 0:\n"
                "            out.append(seq[idx])\n"
                "        else:\n"
                "            frac = rem / steps\n"
                "            out.append((1.0 - frac) * seq[idx] + frac * seq[idx + 1])"
            )
            replacement = (
                "        u = (i / steps) * m\n"
                "        idx = int(u)\n"
                "        if idx >= m:\n"
                "            out.append(seq[m])\n"
                "        else:\n"
                "            frac = u - idx\n"
                "            out.append((1.0 - frac) * seq[idx] + frac * seq[idx + 1])"
            )
            self.assertIn(target, src)
            return src.replace(target, replacement, 1)

        self._run_with_mutated_module(mutate, TestSchedules, "test_flex_interp_knots_exact_divmod_hits")

    # M08 (Design M06): ignoring schedule="two_stage_sharp" or dropping _validate_schedule_choice must fail
    def test_mutation_schedule_preset_and_guard_caught(self):
        def mut_ignore_schedule(src):
            target = "anchors = [float(part.strip()) for part in SCHEDULE_ANCHORS[sched_key].split(\",\")]"
            self.assertIn(target, src)
            return src.replace(
                target,
                "anchors = [float(part.strip()) for part in DEFAULT_FLEX_ANCHORS.split(\",\")]",
                1,
            )

        self._run_with_mutated_module(
            mut_ignore_schedule,
            TestSchedules,
            "test_two_stage_sharp_preset_6step_kn897_8step_kn8_and_all_step_counts",
        )

        mutated_validator = (
            "def _validate_schedule_choice(schedule):\n"
            "    return 'standard'\n"
        )
        self._run_with_mutated_module(
            lambda src: self._replace_func_ast(src, "_validate_schedule_choice", mutated_validator),
            TestNegative,
            "test_invalid_schedule_rejected",
        )

    # M09: bypassing curved_4step native solver must fail
    def test_mutation_curved_4step_routing_caught(self):
        def mut_bypass_curved(src):
            target = '    if sched_key == "curved_4step":\n        sigmas = _solve_native_curved_4step_sigmas(model_sampling, num_steps)'
            self.assertIn(target, src)
            return src.replace(
                target,
                '    if False:\n        sigmas = []\n    elif sched_key == "curved_4step":\n        sigmas = [_sigma_from_q(model_sampling, q) for q in flex_interp_knots(num_steps)]',
                1,
            )

        self._run_with_mutated_module(
            mut_bypass_curved,
            TestSchedules,
            "test_4step_and_curved_4step_native_solver",
        )

    # M10: redirecting simple anchors to standard anchors must fail
    def test_mutation_simple_anchors_caught(self):
        def mut_simple_to_std(src):
            target = '"simple": SIMPLE_ANCHORS,'
            self.assertIn(target, src)
            return src.replace(target, '"simple": DEFAULT_FLEX_ANCHORS,', 1)

        self._run_with_mutated_module(
            mut_simple_to_std,
            TestSchedules,
            "test_simple_preset_uniform_q_grid_and_pure_python",
        )


if __name__ == "__main__":
    unittest.main()
