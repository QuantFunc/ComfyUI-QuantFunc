#!/usr/bin/env python3
"""Contract, parity, ComfyUI integration, JS DOM/prototype-safety, and mutation tests
for QuantFuncVideoResolution, web/quantfunc_resolution_preview.js, and QuantFuncH3LatentUpscale
exact target dimensions.

Covers Design §4 U01-U17 and M01-M07 + M09 (M08 lives in example_workflows_contract_test.py).

Run:
  COMFY_ROOT=/path/to/ComfyUI CUDA_VISIBLE_DEVICES="" python3 tests/video_resolution_test.py
"""
import asyncio
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TESTS_DIR.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402

MODULE_PATH = PLUGIN_ROOT / "qf_video_resolution.py"
JS_PATH = PLUGIN_ROOT / "web" / "quantfunc_resolution_preview.js"
INIT_PATH = PLUGIN_ROOT / "__init__.py"

sys.path.insert(0, str(PLUGIN_ROOT))
sys.path.insert(0, str(TESTS_DIR))
import _banned_terms as bt  # noqa: E402
import qf_video_resolution as vres_mod  # noqa: E402

GOLDEN_63 = {
    ("320p", "16:9 (Widescreen)"): (576, 320, 384, 224),
    ("320p", "9:16 (Portrait Widescreen)"): (320, 576, 224, 384),
    ("320p", "1:1 (Square)"): (448, 448, 288, 288),
    ("320p", "4:3 (Standard)"): (512, 384, 352, 256),
    ("320p", "3:4 (Portrait Standard)"): (384, 512, 256, 352),
    ("320p", "3:2 (Photo)"): (512, 320, 352, 224),
    ("320p", "2:3 (Portrait Photo)"): (320, 512, 224, 352),
    ("320p", "21:9 (Ultrawide)"): (640, 256, 416, 160),
    ("320p", "9:21 (Portrait Ultrawide)"): (256, 640, 160, 416),
    ("480p", "16:9 (Widescreen)"): (832, 448, 544, 288),
    ("480p", "9:16 (Portrait Widescreen)"): (448, 832, 288, 544),
    ("480p", "1:1 (Square)"): (640, 640, 416, 416),
    ("480p", "4:3 (Standard)"): (704, 576, 480, 384),
    ("480p", "3:4 (Portrait Standard)"): (576, 704, 384, 480),
    ("480p", "3:2 (Photo)"): (768, 512, 512, 352),
    ("480p", "2:3 (Portrait Photo)"): (512, 768, 352, 512),
    ("480p", "21:9 (Ultrawide)"): (960, 384, 640, 256),
    ("480p", "9:21 (Portrait Ultrawide)"): (384, 960, 256, 640),
    ("720p", "16:9 (Widescreen)"): (1280, 704, 864, 480),
    ("720p", "9:16 (Portrait Widescreen)"): (704, 1280, 480, 864),
    ("720p", "1:1 (Square)"): (960, 960, 640, 640),
    ("720p", "4:3 (Standard)"): (1088, 832, 736, 544),
    ("720p", "3:4 (Portrait Standard)"): (832, 1088, 544, 736),
    ("720p", "3:2 (Photo)"): (1152, 768, 768, 512),
    ("720p", "2:3 (Portrait Photo)"): (768, 1152, 512, 768),
    ("720p", "21:9 (Ultrawide)"): (1472, 640, 992, 416),
    ("720p", "9:21 (Portrait Ultrawide)"): (640, 1472, 416, 992),
    ("768p", "16:9 (Widescreen)"): (1344, 768, 896, 512),
    ("768p", "9:16 (Portrait Widescreen)"): (768, 1344, 512, 896),
    ("768p", "1:1 (Square)"): (1024, 1024, 672, 672),
    ("768p", "4:3 (Standard)"): (1152, 896, 768, 608),
    ("768p", "3:4 (Portrait Standard)"): (896, 1152, 608, 768),
    ("768p", "3:2 (Photo)"): (1216, 832, 800, 544),
    ("768p", "2:3 (Portrait Photo)"): (832, 1216, 544, 800),
    ("768p", "21:9 (Ultrawide)"): (1536, 640, 1024, 416),
    ("768p", "9:21 (Portrait Ultrawide)"): (640, 1536, 416, 1024),
    ("1080p", "16:9 (Widescreen)"): (1920, 1088, 1280, 736),
    ("1080p", "9:16 (Portrait Widescreen)"): (1088, 1920, 736, 1280),
    ("1080p", "1:1 (Square)"): (1472, 1472, 992, 992),
    ("1080p", "4:3 (Standard)"): (1664, 1216, 1120, 800),
    ("1080p", "3:4 (Portrait Standard)"): (1216, 1664, 800, 1120),
    ("1080p", "3:2 (Photo)"): (1792, 1152, 1184, 768),
    ("1080p", "2:3 (Portrait Photo)"): (1152, 1792, 768, 1184),
    ("1080p", "21:9 (Ultrawide)"): (2176, 960, 1440, 640),
    ("1080p", "9:21 (Portrait Ultrawide)"): (960, 2176, 640, 1440),
    ("2k", "16:9 (Widescreen)"): (2560, 1472, 1696, 992),
    ("2k", "9:16 (Portrait Widescreen)"): (1472, 2560, 992, 1696),
    ("2k", "1:1 (Square)"): (1920, 1920, 1280, 1280),
    ("2k", "4:3 (Standard)"): (2240, 1664, 1504, 1120),
    ("2k", "3:4 (Portrait Standard)"): (1664, 2240, 1120, 1504),
    ("2k", "3:2 (Photo)"): (2368, 1536, 1568, 1024),
    ("2k", "2:3 (Portrait Photo)"): (1536, 2368, 1024, 1568),
    ("2k", "21:9 (Ultrawide)"): (2944, 1280, 1952, 864),
    ("2k", "9:21 (Portrait Ultrawide)"): (1280, 2944, 864, 1952),
    ("4k", "16:9 (Widescreen)"): (3840, 2176, 2560, 1440),
    ("4k", "9:16 (Portrait Widescreen)"): (2176, 3840, 1440, 2560),
    ("4k", "1:1 (Square)"): (2880, 2880, 1920, 1920),
    ("4k", "4:3 (Standard)"): (3328, 2496, 2208, 1664),
    ("4k", "3:4 (Portrait Standard)"): (2496, 3328, 1664, 2208),
    ("4k", "3:2 (Photo)"): (3520, 2368, 2336, 1568),
    ("4k", "2:3 (Portrait Photo)"): (2368, 3520, 1568, 2336),
    ("4k", "21:9 (Ultrawide)"): (4416, 1856, 2944, 1248),
    ("4k", "9:21 (Portrait Ultrawide)"): (1856, 4416, 1248, 2944),
}

_COMFY_ENV_CACHE = None
_COMFY_INIT_ATTEMPTED = False
_ANY_SKIPPED = False


def _maybe_get_comfy_env():
    global _COMFY_ENV_CACHE, _COMFY_INIT_ATTEMPTED
    if _COMFY_INIT_ATTEMPTED:
        return _COMFY_ENV_CACHE
    _COMFY_INIT_ATTEMPTED = True

    candidates = []
    if os.environ.get("COMFY_ROOT"):
        candidates.append(Path(os.environ["COMFY_ROOT"]))
    candidates.append(PLUGIN_ROOT.parent.parent)

    comfy_root = next(
        (c for c in candidates if (c / "comfy" / "model_management.py").is_file() and (c / "execution.py").is_file()),
        None,
    )
    if comfy_root is None:
        return None

    try:
        sys.argv = [sys.argv[0], "--cpu"]
        if str(comfy_root) not in sys.path:
            sys.path.insert(0, str(comfy_root))
        import comfy.options

        comfy.options.enable_args_parsing()
        import comfy.latent_formats
        import comfy.model_management  # noqa: F401
        import comfy.nested_tensor
        import execution
        import nodes
        import torch

        asyncio.run(nodes.load_custom_node(str(comfy_root / "comfy_extras" / "nodes_logic.py")))
        asyncio.run(nodes.load_custom_node(str(comfy_root / "comfy_extras" / "nodes_lt.py")))
        from comfy_extras import nodes_minimax_h3

        pkg_name = "qf_video_res_plugin_under_test"
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(INIT_PATH),
            submodule_search_locations=[str(PLUGIN_ROOT)],
        )
        plugin = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = plugin
        spec.loader.exec_module(plugin)
        if not getattr(plugin, "_IMPORT_OK", False):
            return None

        _COMFY_ENV_CACHE = {
            "comfy_root": comfy_root,
            "plugin": plugin,
            "nodes": nodes,
            "execution": execution,
            "torch": torch,
            "latent_formats": comfy.latent_formats,
            "nested_tensor": comfy.nested_tensor,
            "nodes_minimax_h3": nodes_minimax_h3,
        }
        return _COMFY_ENV_CACHE
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[video_resolution_test] ComfyUI init skipped: {exc!r}\n")
        return None


def _require_comfy(testcase):
    global _ANY_SKIPPED
    env = _maybe_get_comfy_env()
    if env is None:
        _ANY_SKIPPED = True
        print("[SKIP] ComfyUI/torch unavailable; pass COMFY_ROOT=<ComfyUI> with torch to run")
        testcase.skipTest("ComfyUI/torch unavailable")
    return env


def _run_node_module(js_source, driver_code):
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("node binary is required for web/quantfunc_resolution_preview.js tests")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "package.json").write_text('{"type": "module"}\n', encoding="utf-8")
        (root / "scripts").mkdir()
        ext_dir = root / "web" / "sub"
        ext_dir.mkdir(parents=True)
        (root / "scripts" / "app.js").write_text(
            "export const app = globalThis.__QF_TEST_APP__;\n",
            encoding="utf-8",
        )
        (ext_dir / "quantfunc_resolution_preview.js").write_text(js_source, encoding="utf-8")
        (root / "run.mjs").write_text(driver_code, encoding="utf-8")
        return subprocess.run(
            [node_bin, str(root / "run.mjs")],
            cwd=str(root),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )


class VideoResolutionCoreTest(unittest.TestCase):
    # U01
    def test_all_63_cells_exact_table(self):
        self.assertEqual(len(GOLDEN_63), 63)
        self.assertTrue(hasattr(vres_mod, "RESOLUTION_TIER_PIXELS"))
        self.assertFalse(hasattr(vres_mod, "RESOLUTION_TIER_RULES"))
        self.assertFalse(hasattr(vres_mod, "MODEL_FAMILY_CHOICES"))
        self.assertFalse(hasattr(vres_mod, "FAMILY_GRID_RULES"))
        node = vres_mod.QuantFuncVideoResolution()
        seen = set()
        for res in vres_mod.RESOLUTION_CHOICES:
            for ar in vres_mod.ASPECT_RATIO_CHOICES:
                seen.add((res, ar))
                expected_15 = GOLDEN_63[(res, ar)]
                exp_w, exp_h, exp_s1w_15, exp_s1h_15 = expected_15
                expected_default = (exp_w, exp_h, exp_w // 2, exp_h // 2)
                got_fn = vres_mod.compute_video_resolution(res, ar)
                got_fn_15 = vres_mod.compute_video_resolution(res, ar, 1.5)
                got_node = node.resolve(res, ar)
                got_node_15 = node.resolve(res, ar, 1.5)
                self.assertEqual(got_fn, expected_default, (res, ar))
                self.assertEqual(got_fn_15, expected_15, (res, ar))
                self.assertEqual(got_node, (exp_w // 2, exp_h // 2, exp_w, exp_h, "nearest-exact"), (res, ar))
                self.assertEqual(got_node_15, (exp_s1w_15, exp_s1h_15, exp_w, exp_h, "nearest-exact"), (res, ar))
                for m in vres_mod.UPSCALE_METHOD_CHOICES:
                    self.assertEqual(
                        node.resolve(res, ar, 1.5, m),
                        (exp_s1w_15, exp_s1h_15, exp_w, exp_h, m),
                        (res, ar, m),
                    )
                    self.assertEqual(vres_mod.validate_upscale_method(m), m)
                self.assertEqual(len(got_fn), 4)
                self.assertEqual(len(got_node), 5)
                self.assertTrue(all(type(v) is int for v in got_fn), (res, ar, got_fn))
                w, h, s1w, s1h = got_fn
                self.assertEqual(w % 64, 0, (res, ar, got_fn))
                self.assertEqual(h % 64, 0, (res, ar, got_fn))
                self.assertGreaterEqual(w, 128)
                self.assertGreaterEqual(h, 128)
                self.assertEqual(s1w % 32, 0, (res, ar, got_fn))
                self.assertEqual(s1h % 32, 0, (res, ar, got_fn))
                self.assertGreaterEqual(s1w, 32)
                self.assertGreaterEqual(s1h, 32)
                self.assertLess(s1w, w)
                self.assertLess(s1h, h)

                # Exact 2.0x and 1.0x branches on every cell
                got_2x = vres_mod.compute_video_resolution(res, ar, 2.0)
                self.assertEqual(got_2x, (w, h, w // 2, h // 2), (res, ar))
                self.assertEqual(got_2x[2] % 32, 0)
                self.assertEqual(got_2x[3] % 32, 0)
                self.assertEqual(vres_mod.compute_video_resolution(res, ar, 1.0), (w, h, w, h))
        self.assertEqual(seen, set(GOLDEN_63))

    # U02
    def test_constant_area_milestones_9_21_and_transpose_symmetry(self):
        milestones = [
            (("320p", "16:9 (Widescreen)", 1.5), (576, 320, 384, 224)),
            (("320p", "1:1 (Square)", 1.5), (448, 448, 288, 288)),
            (("480p", "16:9 (Widescreen)", 1.5), (832, 448, 544, 288)),
            (("480p", "1:1 (Square)", 1.5), (640, 640, 416, 416)),
            (("720p", "16:9 (Widescreen)", 2.0), (1280, 704, 640, 352)),
            (("720p", "1:1 (Square)", 1.5), (960, 960, 640, 640)),
            (("720p", "1:1 (Square)", 2.0), (960, 960, 480, 480)),
            (("768p", "16:9 (Widescreen)", 1.5), (1344, 768, 896, 512)),
            (("768p", "16:9 (Widescreen)", 2.0), (1344, 768, 672, 384)),
            (("768p", "1:1 (Square)", 1.5), (1024, 1024, 672, 672)),
            (("768p", "1:1 (Square)", 2.0), (1024, 1024, 512, 512)),
            (("1080p", "16:9 (Widescreen)", 1.5), (1920, 1088, 1280, 736)),
            (("1080p", "1:1 (Square)", 1.5), (1472, 1472, 992, 992)),
            (("2k", "16:9 (Widescreen)", 1.5), (2560, 1472, 1696, 992)),
            (("2k", "1:1 (Square)", 2.0), (1920, 1920, 960, 960)),
            (("4k", "16:9 (Widescreen)", 1.5), (3840, 2176, 2560, 1440)),
            (("4k", "1:1 (Square)", 1.5), (2880, 2880, 1920, 1920)),
            (("720p", "9:21 (Portrait Ultrawide)", 1.5), (640, 1472, 416, 992)),
        ]
        for args, expected in milestones:
            self.assertEqual(vres_mod.compute_video_resolution(*args), expected, args)
        pairs = (
            ("16:9 (Widescreen)", "9:16 (Portrait Widescreen)"),
            ("4:3 (Standard)", "3:4 (Portrait Standard)"),
            ("3:2 (Photo)", "2:3 (Portrait Photo)"),
            ("21:9 (Ultrawide)", "9:21 (Portrait Ultrawide)"),
        )
        for res in vres_mod.RESOLUTION_CHOICES:
            for r in (1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0):
                for land, port in pairs:
                    w, h, s1w, s1h = vres_mod.compute_video_resolution(res, land, r)
                    pw, ph, ps1w, ps1h = vres_mod.compute_video_resolution(res, port, r)
                    self.assertEqual((pw, ph, ps1w, ps1h), (h, w, s1h, s1w), (res, r, land))

    # U03
    def test_exact_half_ties_round_half_up(self):
        for val, exp in ((0.5, 1), (2.5, 3), (6.5, 7), (7.5, 8), (25.5, 26)):
            self.assertEqual(vres_mod._round_half_up(val), exp, val)
        # Real 6.5x32 half-tie at 480p 16:9 with 4.0x upscale_ratio (832 / 4 / 32 = 6.5 -> 7*32 = 224)
        self.assertEqual(
            vres_mod.compute_video_resolution("480p", "16:9 (Widescreen)", 4.0),
            (832, 448, 224, 128),
        )
        ties = [
            ("320p", "16:9 (Widescreen)", (576, 320)),
            ("480p", "1:1 (Square)", (640, 640)),
            ("720p", "1:1 (Square)", (960, 960)),
            ("768p", "1:1 (Square)", (1024, 1024)),
            ("1080p", "16:9 (Widescreen)", (1920, 1088)),
        ]
        for res, ar, wh in ties:
            self.assertEqual(vres_mod.compute_video_resolution(res, ar)[:2], wh, (res, ar))

    # U04
    def test_stage1_1_5_and_general_bounds_equivalence(self):
        for k in range(1, 257):
            dim = 32 * k
            int_stage1 = max(32, ((2 * k + 1) // 3) * 32)
            float_stage1 = max(32, vres_mod._round_half_up((dim / 1.5) / 32.0) * 32)
            self.assertEqual(int_stage1, float_stage1, f"k={k}")
            self.assertEqual(vres_mod._stage1_dim(dim, 1.5), int_stage1, f"k={k}")
            self.assertGreaterEqual(int_stage1, 32)
            self.assertEqual(int_stage1 % 32, 0)
        for res in vres_mod.RESOLUTION_CHOICES:
            for ar in vres_mod.ASPECT_RATIO_CHOICES:
                for r in (1.0, 1.05, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0):
                    w, h, s1w, s1h = vres_mod.compute_video_resolution(res, ar, r)
                    self.assertTrue(32 <= s1w <= w and s1w % 32 == 0)
                    self.assertTrue(32 <= s1h <= h and s1h % 32 == 0)

    # U06
    def test_invalid_inputs_rejected_and_comfy_validate_prompt_wiring(self):
        node = vres_mod.QuantFuncVideoResolution()
        for bad_res in ("540p", "8k", "720P", " 720p ", "", None, True, False, 720, {"a": 1}, object()):
            with self.assertRaises(ValueError):
                vres_mod.compute_video_resolution(bad_res, "16:9 (Widescreen)")
            with self.assertRaises(ValueError):
                node.resolve(bad_res, "16:9 (Widescreen)")

        for bad_ar in ("9:22", "16:9", " 16:9 (Widescreen)", "", None, True, False, 16, {"a": 1}, object()):
            with self.assertRaises(ValueError):
                vres_mod.compute_video_resolution("720p", bad_ar)
            with self.assertRaises(ValueError):
                node.resolve("720p", bad_ar)

        for bad_r in (
            True,
            False,
            "1.5",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
            0.99,
            0.0,
            -1.5,
            4.01,
            100.0,
            10**400,
            -10**400,
            object(),
        ):
            with self.assertRaises(ValueError):
                vres_mod.compute_video_resolution("720p", "16:9 (Widescreen)", bad_r)
            with self.assertRaises(ValueError):
                node.resolve("720p", "16:9 (Widescreen)", bad_r)

        # Strict integer upscale_ratio (not bool) is accepted
        self.assertEqual(vres_mod.compute_video_resolution("720p", "16:9 (Widescreen)", 2), (1280, 704, 640, 352))

        for bad_method in ("lanczos", "NEAREST-EXACT", " bilinear ", "", None, True, False, 123, {}, object()):
            with self.subTest(bad_method=bad_method):
                with self.assertRaises(ValueError):
                    vres_mod.validate_upscale_method(bad_method)
                with self.assertRaises(ValueError):
                    node.resolve("720p", "16:9 (Widescreen)", 1.5, bad_method)

        env = _require_comfy(self)
        live_cls = env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncVideoResolution"]
        upscaler_cls = env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]
        upscaler = upscaler_cls()
        torch = env["torch"]
        px = env["latent_formats"].MiniMaxH3Video.spacial_downscale_ratio
        sample_av = {
            "samples": env["nested_tensor"].NestedTensor(
                (torch.randn(1, 24, 3, 480 // px, 480 // px), torch.randn(1, 32, 2, 208))
            )
        }
        for bad_method in ("lanczos", "NEAREST-EXACT", " bilinear ", "", None, True, 123, {}, object()):
            with self.subTest(h3_bad_method=bad_method):
                with self.assertRaises(ValueError):
                    upscaler.upscale(sample_av, 1.5, bad_method)
                with self.assertRaises(ValueError):
                    upscaler.upscale(sample_av, 1.5, bad_method, target_width=704, target_height=704)

        class _AnyStarStub:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {}}

            RETURN_TYPES = ("*",)
            FUNCTION = "emit"
            CATEGORY = "utilities"

            def emit(self):
                return ("720p",)

        class _LatentStub:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {}}

            RETURN_TYPES = ("LATENT",)
            FUNCTION = "emit"
            CATEGORY = "utilities"

            def emit(self):
                return (sample_av,)

        class _SinkOutputNode:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"x": ("INT", {"forceInput": True})}}

            RETURN_TYPES = ()
            OUTPUT_NODE = True
            FUNCTION = "sink"
            CATEGORY = "utilities"

            def sink(self, x):
                return ()

        class _LatentSinkOutputNode:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"samples": ("LATENT",)}}

            RETURN_TYPES = ()
            OUTPUT_NODE = True
            FUNCTION = "sink"
            CATEGORY = "utilities"

            def sink(self, samples):
                return ()

        with mock.patch.dict(
            env["nodes"].NODE_CLASS_MAPPINGS,
            {
                "QuantFuncVideoResolution": live_cls,
                "QuantFuncH3LatentUpscale": upscaler_cls,
                "_AnyStarStub": _AnyStarStub,
                "_LatentStub": _LatentStub,
                "_SinkOutputNode": _SinkOutputNode,
                "_LatentSinkOutputNode": _LatentSinkOutputNode,
            },
        ):
            # Unwired invalid literals rejected with value_not_in_list
            for field, bad_lit in (
                ("resolution", "540p"),
                ("resolution", "8k"),
                ("resolution", None),
                ("resolution", True),
                ("resolution", 123),
                ("aspect_ratio", "9:22"),
                ("aspect_ratio", "16:9"),
                ("upscale_method", "lanczos"),
                ("upscale_method", "NEAREST-EXACT"),
                ("upscale_method", None),
                ("upscale_method", 123),
            ):
                inputs = {
                    "resolution": "720p",
                    "aspect_ratio": "16:9 (Widescreen)",
                }
                inputs[field] = bad_lit
                prompt = {
                    "10": {"class_type": "QuantFuncVideoResolution", "inputs": inputs},
                    "20": {"class_type": "_SinkOutputNode", "inputs": {"x": ["10", 0]}},
                }
                ok, err, _outputs, node_errs = asyncio.run(
                    env["execution"].validate_prompt("p_bad", prompt, None)
                )
                self.assertFalse(ok, f"{field}={bad_lit!r} unexpectedly passed validate_prompt")
                err_types = {e["type"] for e in (node_errs.get("10", {}).get("errors") or [])}
                if err:
                    err_types.add(err.get("type"))
                self.assertIn("value_not_in_list", err_types, (field, bad_lit, err, node_errs))

            # Optional upscale_ratio / upscale_method omitted or explicitly supplied -> accepted!
            for tag, extra_inputs in (
                ("omitted", {}),
                ("low_320p", {"resolution": "320p"}),
                ("explicit_2x", {"upscale_ratio": 2.0}),
                ("explicit_bicubic", {"upscale_method": "bicubic"}),
                ("portrait_9_21", {"aspect_ratio": "9:21 (Portrait Ultrawide)"}),
            ):
                ok_inputs = {"resolution": "720p", "aspect_ratio": "16:9 (Widescreen)", **extra_inputs}
                ok_prompt = {
                    "10": {"class_type": "QuantFuncVideoResolution", "inputs": ok_inputs},
                    "20": {"class_type": "_SinkOutputNode", "inputs": {"x": ["10", 0]}},
                }
                ok, err, _outputs, node_errs = asyncio.run(
                    env["execution"].validate_prompt(f"p_{tag}", ok_prompt, None)
                )
                self.assertTrue(ok, f"{tag} rejected: err={err}, node_errs={node_errs}")

            # Linking QuantFuncVideoResolution slot 4 (upscale_method) to QuantFuncH3LatentUpscale AND LatentUpscaleBy -> accepted!
            h3_link_prompt = {
                "5": {"class_type": "_LatentStub", "inputs": {}},
                "10": {
                    "class_type": "QuantFuncVideoResolution",
                    "inputs": {
                        "resolution": "768p",
                        "aspect_ratio": "16:9 (Widescreen)",
                        "upscale_ratio": 1.5,
                        "upscale_method": "nearest-exact",
                    },
                },
                "21": {
                    "class_type": "QuantFuncH3LatentUpscale",
                    "inputs": {
                        "samples": ["5", 0],
                        "scale_by": 1.5,
                        "upscale_method": ["10", 4],
                        "target_width": ["10", 2],
                        "target_height": ["10", 3],
                    },
                },
                "30": {"class_type": "_LatentSinkOutputNode", "inputs": {"samples": ["21", 0]}},
            }
            ok, err, _outputs, node_errs = asyncio.run(
                env["execution"].validate_prompt("p_h3_upscale_link", h3_link_prompt, None)
            )
            self.assertTrue(ok, f"QuantFuncH3LatentUpscale slot 4 link rejected: err={err}, node_errs={node_errs}")

            stock_link_prompt = {
                "5": {"class_type": "_LatentStub", "inputs": {}},
                "10": {
                    "class_type": "QuantFuncVideoResolution",
                    "inputs": {
                        "resolution": "768p",
                        "aspect_ratio": "16:9 (Widescreen)",
                        "upscale_ratio": 1.5,
                        "upscale_method": "nearest-exact",
                    },
                },
                "22": {
                    "class_type": "LatentUpscaleBy",
                    "inputs": {
                        "samples": ["5", 0],
                        "upscale_method": ["10", 4],
                        "scale_by": 1.5,
                    },
                },
                "30": {"class_type": "_LatentSinkOutputNode", "inputs": {"samples": ["22", 0]}},
            }
            ok, err, _outputs, node_errs = asyncio.run(
                env["execution"].validate_prompt("p_stock_upscale_link", stock_link_prompt, None)
            )
            self.assertTrue(ok, f"Stock LatentUpscaleBy slot 4 link rejected: err={err}, node_errs={node_errs}")

            # Linking wrong slot (INT slot 0 -> upscale_method COMBO) must fail return_type_mismatch!
            bad_slot_prompt = {
                "5": {"class_type": "_LatentStub", "inputs": {}},
                "10": {
                    "class_type": "QuantFuncVideoResolution",
                    "inputs": {"resolution": "768p", "aspect_ratio": "16:9 (Widescreen)"},
                },
                "21": {
                    "class_type": "QuantFuncH3LatentUpscale",
                    "inputs": {
                        "samples": ["5", 0],
                        "scale_by": 1.5,
                        "upscale_method": ["10", 0],
                    },
                },
                "30": {"class_type": "_LatentSinkOutputNode", "inputs": {"samples": ["21", 0]}},
            }
            ok, err, _outputs, node_errs = asyncio.run(
                env["execution"].validate_prompt("p_bad_slot_type", bad_slot_prompt, None)
            )
            self.assertFalse(ok, "INT slot 0 wired into upscale_method unexpectedly passed validate_prompt")
            err_types = {e["type"] for e in (node_errs.get("21", {}).get("errors") or [])}
            self.assertIn("return_type_mismatch", err_types, (err, node_errs))

            # Out-of-bounds optional upscale_ratio rejected by ComfyUI schema validator
            for bad_r in (0.5, 4.5):
                bad_r_prompt = {
                    "10": {
                        "class_type": "QuantFuncVideoResolution",
                        "inputs": {
                            "resolution": "720p",
                            "aspect_ratio": "16:9 (Widescreen)",
                            "upscale_ratio": bad_r,
                        },
                    },
                    "20": {"class_type": "_SinkOutputNode", "inputs": {"x": ["10", 0]}},
                }
                ok, err, _outputs, node_errs = asyncio.run(
                    env["execution"].validate_prompt(f"p_bad_r_{bad_r}", bad_r_prompt, None)
                )
                self.assertFalse(ok, f"upscale_ratio={bad_r} unexpectedly passed validate_prompt")

            # Wired upstream ComfySwitchNode (MatchType) -> accepted!
            switch_prompt = {
                "1": {
                    "class_type": "ComfySwitchNode",
                    "inputs": {"switch": True, "on_true": "720p", "on_false": "480p"},
                },
                "2": {
                    "class_type": "ComfySwitchNode",
                    "inputs": {"switch": True, "on_true": "16:9 (Widescreen)", "on_false": "1:1 (Square)"},
                },
                "3": {
                    "class_type": "ComfySwitchNode",
                    "inputs": {"switch": True, "on_true": "nearest-exact", "on_false": "bilinear"},
                },
                "10": {
                    "class_type": "QuantFuncVideoResolution",
                    "inputs": {
                        "resolution": ["1", 0],
                        "aspect_ratio": ["2", 0],
                        "upscale_method": ["3", 0],
                    },
                },
                "20": {"class_type": "_SinkOutputNode", "inputs": {"x": ["10", 0]}},
            }
            ok, err, _outputs, node_errs = asyncio.run(
                env["execution"].validate_prompt("p_switch", switch_prompt, None)
            )
            self.assertTrue(ok, f"ComfySwitchNode wiring rejected: err={err}, node_errs={node_errs}")

            # Wired upstream "*" AnyType stub -> accepted!
            star_prompt = {
                "1": {"class_type": "_AnyStarStub", "inputs": {}},
                "10": {
                    "class_type": "QuantFuncVideoResolution",
                    "inputs": {
                        "resolution": ["1", 0],
                        "aspect_ratio": "16:9 (Widescreen)",
                        "upscale_method": ["1", 0],
                    },
                },
                "20": {"class_type": "_SinkOutputNode", "inputs": {"x": ["10", 0]}},
            }
            ok, err, _outputs, node_errs = asyncio.run(
                env["execution"].validate_prompt("p_star", star_prompt, None)
            )
            self.assertTrue(ok, f"AnyType '*' wiring rejected: err={err}, node_errs={node_errs}")

    # U17
    def test_module_imports_and_runs_without_torch_or_comfy(self):
        child_code = (
            "import importlib.util, json, sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['comfy'] = None\n"
            "sys.modules['nodes'] = None\n"
            f"spec = importlib.util.spec_from_file_location('qf_vres_pure', {str(MODULE_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "node = mod.QuantFuncVideoResolution()\n"
            "rows = []\n"
            "for res in mod.RESOLUTION_CHOICES:\n"
            "    for ar in mod.ASPECT_RATIO_CHOICES:\n"
            "        rows.append([res, ar, list(node.resolve(res, ar))])\n"
            "assert len(rows) == 63\n"
            "print(json.dumps(rows))\n"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, encoding="utf-8")
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
        rows = json.loads(proc.stdout)
        self.assertEqual(len(rows), 63)
        for res, ar, got in rows:
            w, h, _s1w_15, _s1h_15 = GOLDEN_63[(res, ar)]
            self.assertEqual(tuple(got), (w // 2, h // 2, w, h, "nearest-exact"))

    # M05
    def test_python_mutations_caught(self):
        with mock.patch.object(vres_mod, "OUTPUT_MULTIPLE", 32):
            self.assertEqual(vres_mod.compute_video_resolution("720p", "16:9 (Widescreen)")[:2], (1280, 736))
            with self.assertRaises(AssertionError):
                VideoResolutionCoreTest("test_all_63_cells_exact_table").debug()

        with mock.patch.object(vres_mod, "_round_half_up", round):
            with self.assertRaises(AssertionError):
                VideoResolutionCoreTest("test_exact_half_ties_round_half_up").debug()

        with mock.patch.object(vres_mod, "UPSCALE_METHOD_CHOICES", ("nearest-exact", "bilinear", "area", "bicubic")):
            with self.assertRaises(AssertionError):
                VideoResolutionNodeSchemaTest("test_schema_defaults_tooltips_and_no_custom_validate_inputs").debug()

        with mock.patch.object(
            vres_mod.QuantFuncVideoResolution,
            "RETURN_NAMES",
            ("output_width", "output_height", "stage1_width", "stage1_height", "upscale_method"),
        ):
            with self.assertRaises(AssertionError):
                VideoResolutionNodeSchemaTest("test_schema_defaults_tooltips_and_no_custom_validate_inputs").debug()

        orig_resolve = vres_mod.QuantFuncVideoResolution.resolve

        def swapped_resolve(self, resolution="720p", aspect_ratio="16:9 (Widescreen)",
                            upscale_ratio=vres_mod.UPSCALE_RATIO_DEFAULT,
                            upscale_method=vres_mod.UPSCALE_METHOD_DEFAULT):
            s1w, s1h, ow, oh, m = orig_resolve(self, resolution, aspect_ratio, upscale_ratio, upscale_method)
            return (ow, oh, s1w, s1h, m)

        with mock.patch.object(vres_mod.QuantFuncVideoResolution, "resolve", swapped_resolve):
            with self.assertRaises(AssertionError):
                VideoResolutionCoreTest("test_all_63_cells_exact_table").debug()

        orig_input_types = vres_mod.QuantFuncVideoResolution.INPUT_TYPES

        @classmethod
        def re_advanced_input_types(cls):
            spec = orig_input_types()
            spec["optional"]["upscale_ratio"][1]["advanced"] = True
            return spec

        with mock.patch.object(vres_mod.QuantFuncVideoResolution, "INPUT_TYPES", re_advanced_input_types):
            with self.assertRaises(AssertionError):
                VideoResolutionNodeSchemaTest("test_schema_defaults_tooltips_and_no_custom_validate_inputs").debug()


class VideoResolutionNodeSchemaTest(unittest.TestCase):
    # U05
    def test_schema_defaults_tooltips_and_no_custom_validate_inputs(self):
        cls = vres_mod.QuantFuncVideoResolution
        spec = cls.INPUT_TYPES()
        self.assertEqual(set(spec), {"required", "optional"})
        req = spec["required"]
        self.assertEqual(list(req), ["resolution", "aspect_ratio"])
        self.assertEqual(req["resolution"][0], ["320p", "480p", "720p", "768p", "1080p", "2k", "4k"])
        for t in ("320p", "480p", "720p", "768p", "1080p", "2k", "4k"):
            self.assertIn(t, req["resolution"][1]["tooltip"])
            self.assertIn(t, cls.DESCRIPTION)
        self.assertEqual(req["resolution"][1]["default"], "720p")
        self.assertEqual(len(req["aspect_ratio"][0]), 9)
        self.assertEqual(req["aspect_ratio"][0][-1], "9:21 (Portrait Ultrawide)")
        self.assertEqual(req["aspect_ratio"][1]["default"], "16:9 (Widescreen)")

        opt = spec["optional"]
        self.assertEqual(list(opt), ["upscale_ratio", "upscale_method"])
        ratio_typ, ratio_opts = opt["upscale_ratio"]
        self.assertEqual(ratio_typ, "FLOAT")
        self.assertEqual(ratio_opts["default"], 2.0)
        self.assertEqual(ratio_opts["min"], 1.0)
        self.assertEqual(ratio_opts["max"], 4.0)
        self.assertEqual(ratio_opts["step"], 0.05)
        self.assertNotIn("advanced", ratio_opts)
        self.assertIsInstance(ratio_opts["tooltip"], str)
        self.assertTrue(ratio_opts["tooltip"].strip())

        method_choices, method_opts = opt["upscale_method"]
        self.assertEqual(method_choices, ["nearest-exact", "bilinear", "area", "bicubic", "bislerp"])
        self.assertEqual(method_opts["default"], "nearest-exact")
        self.assertNotIn("advanced", method_opts)
        self.assertIsInstance(method_opts["tooltip"], str)
        self.assertTrue(method_opts["tooltip"].strip())

        self.assertEqual(
            cls.RETURN_TYPES,
            ("INT", "INT", "INT", "INT", ["nearest-exact", "bilinear", "area", "bicubic", "bislerp"]),
        )
        self.assertEqual(
            cls.RETURN_NAMES,
            ("stage1_width", "stage1_height", "output_width", "output_height", "upscale_method"),
        )
        self.assertIsInstance(cls.OUTPUT_TOOLTIPS, tuple)
        self.assertEqual(len(cls.OUTPUT_TOOLTIPS), 5)
        self.assertTrue(all(isinstance(t, str) and t.strip() for t in cls.OUTPUT_TOOLTIPS))
        self.assertIsInstance(cls.DESCRIPTION, str)
        self.assertTrue(cls.DESCRIPTION.strip())
        self.assertIn("upscale method", cls.DESCRIPTION.lower())
        self.assertEqual(cls.FUNCTION, "resolve")
        self.assertEqual(cls.CATEGORY, "utilities")
        self.assertFalse(hasattr(cls, "VALIDATE_INPUTS"))


class PluginRegistrationTest(unittest.TestCase):
    # U07
    def test_registered_in_plugin_console_safe_and_no_loader_hidden_inputs(self):
        env = _require_comfy(self)
        plugin = env["plugin"]
        cls = plugin.NODE_CLASS_MAPPINGS["QuantFuncVideoResolution"]
        self.assertEqual(
            plugin.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncVideoResolution"],
            "QuantFunc Video Resolution",
        )
        spec = cls.INPUT_TYPES()
        self.assertNotIn("hidden", spec)
        self.assertNotIn("model_family", spec.get("required", {}))
        self.assertIn("upscale_ratio", spec.get("optional", {}))
        self.assertIn("upscale_method", spec.get("optional", {}))
        self.assertNotIn("api_key", spec.get("required", {}))
        self.assertNotIn("log_level", spec.get("required", {}))
        self.assertTrue(getattr(cls.resolve, "__qf_console_safe__", False))
        self.assertTrue(getattr(cls.INPUT_TYPES.__func__, "__qf_console_safe__", False))
        self.assertEqual(
            list(vres_mod.UPSCALE_METHOD_CHOICES),
            list(env["nodes"].LatentUpscaleBy.upscale_methods),
        )

        self.assertEqual(env["nodes_minimax_h3"].CANVAS_MULTIPLE, 32)
        ltx_schema = env["nodes"].NODE_CLASS_MAPPINGS["EmptyLTXVLatentVideo"].define_schema()
        ltx_inputs = {inp.id: inp for inp in ltx_schema.inputs}
        self.assertEqual((ltx_inputs["width"].min, ltx_inputs["width"].step), (64, 32))
        self.assertEqual((ltx_inputs["height"].min, ltx_inputs["height"].step), (64, 32))


class H3LatentUpscaleTargetOverrideTest(unittest.TestCase):
    def _make_av_samples(self, env, width, height, channels=24):
        torch = env["torch"]
        px = env["latent_formats"].MiniMaxH3Video.spacial_downscale_ratio
        video = torch.randn(1, channels, 3, height // px, width // px)
        audio = torch.randn(1, 32, 2, 208)
        return {"samples": env["nested_tensor"].NestedTensor((video, audio))}, video, audio, px

    # U08
    def test_optional_target_inputs_use_force_input(self):
        env = _require_comfy(self)
        cls = env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]
        spec = cls.INPUT_TYPES()
        self.assertEqual(list(spec["required"]), ["samples", "scale_by", "upscale_method"])
        scale_typ, scale_opts = spec["required"]["scale_by"]
        self.assertEqual(scale_typ, "FLOAT")
        self.assertIs(scale_opts["advanced"], True)
        self.assertIn("fallback", scale_opts["tooltip"].lower())
        method_choices, method_opts = spec["required"]["upscale_method"]
        self.assertEqual(list(method_choices), list(env["nodes"].LatentUpscaleBy.upscale_methods))
        self.assertEqual(method_opts["default"], "bilinear")
        self.assertTrue(method_opts["tooltip"].strip())
        self.assertEqual(
            list(spec["optional"]),
            ["target_width", "target_height", "upscale_model", "sharpness", "parallel_config"],
        )
        self.assertEqual(spec["optional"]["parallel_config"][0], "QF_PARALLEL_CONFIG")
        for name in ("target_width", "target_height"):
            typ, opts = spec["optional"][name]
            self.assertEqual(typ, "INT")
            self.assertIs(opts["forceInput"], True)
        um_choices, um_opts = spec["optional"]["upscale_model"]
        self.assertIsInstance(um_choices, list)
        self.assertEqual(um_choices[0], "none")
        self.assertEqual(um_opts["default"], "none")
        self.assertTrue(um_opts["tooltip"].strip())
        sh_typ, sh_opts = spec["optional"]["sharpness"]
        self.assertEqual(sh_typ, "INT")
        self.assertEqual((sh_opts["default"], sh_opts["min"], sh_opts["max"], sh_opts["step"]), (1, 1, 6, 1))
        self.assertTrue(sh_opts["tooltip"].strip())
        self.assertIsInstance(cls.DESCRIPTION, str)
        self.assertTrue(cls.DESCRIPTION.strip())
        self.assertTrue(callable(getattr(cls, "VALIDATE_INPUTS", None)))

    # U09
    def test_exact_target_width_height_zero_drift_and_audio_preserved(self):
        env = _require_comfy(self)
        torch = env["torch"]
        upscaler = env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]()

        # 480p 21:9 (640x288 -> 960x416) is unreachable by scale_by=1.5 alone
        samples, _v, audio, px = self._make_av_samples(env, 640, 288)
        out, out_w, out_h = upscaler.upscale(samples, 1.5, "nearest-exact", target_width=960, target_height=416)
        v_out, a_out = out["samples"].unbind()
        self.assertEqual((out_w, out_h), (960, 416))
        self.assertEqual((v_out.shape[-1] * px, v_out.shape[-2] * px), (960, 416))
        self.assertTrue(torch.equal(a_out, audio))

        # 720p 1:1 (480x480 -> 704x704)
        samples_720, _v2, audio2, px = self._make_av_samples(env, 480, 480)
        out2, out_w2, out_h2 = upscaler.upscale(samples_720, 1.5, "nearest-exact", target_width=704, target_height=704)
        v2, a2 = out2["samples"].unbind()
        self.assertEqual((out_w2, out_h2), (704, 704))
        self.assertEqual((v2.shape[-1] * px, v2.shape[-2] * px), (704, 704))
        self.assertTrue(torch.equal(a2, audio2))

        # 1.0x equal size (480x480 -> 480x480)
        out3, out_w3, out_h3 = upscaler.upscale(samples_720, 1.5, "nearest-exact", target_width=480, target_height=480)
        v3, a3 = out3["samples"].unbind()
        self.assertEqual((out_w3, out_h3), (480, 480))
        self.assertEqual((v3.shape[-1] * px, v3.shape[-2] * px), (480, 480))
        self.assertTrue(torch.equal(a3, audio2))

        # All 5 valid upscale_method choices execute common_upscale cleanly with zero drift & audio preserved
        for method in vres_mod.UPSCALE_METHOD_CHOICES:
            with self.subTest(upscale_method=method):
                out_m, mw, mh = upscaler.upscale(samples_720, 1.5, method, target_width=704, target_height=704)
                vm, am = out_m["samples"].unbind()
                self.assertEqual((mw, mh), (704, 704))
                self.assertEqual((vm.shape[-1] * px, vm.shape[-2] * px), (704, 704))
                self.assertTrue(torch.equal(am, audio2))

        # Lower boundary: target_width == CANVAS_MULTIPLE (32), target_height == 32 on 2x2 latent (32x32 px)
        canvas_min = env["nodes_minimax_h3"].CANVAS_MULTIPLE
        samples_min, _vmin, audio_min, _px = self._make_av_samples(env, canvas_min, canvas_min)
        out_min, min_w, min_h = upscaler.upscale(
            samples_min, 1.5, "nearest-exact", target_width=canvas_min, target_height=canvas_min
        )
        vmin_out, amin_out = out_min["samples"].unbind()
        self.assertEqual((min_w, min_h), (canvas_min, canvas_min))
        self.assertEqual((vmin_out.shape[-1] * px, vmin_out.shape[-2] * px), (canvas_min, canvas_min))
        self.assertTrue(torch.equal(amin_out, audio_min))

        # Upper boundary: target_width == MAX_RESOLUTION, target_height == MAX_RESOLUTION (mock common_upscale to avoid OOM)
        max_res = env["nodes"].MAX_RESOLUTION
        import comfy.utils as _comfy_utils

        with mock.patch.object(_comfy_utils, "common_upscale", return_value=_v) as cu_spy:
            out_max, max_w, max_h = upscaler.upscale(
                samples, 1.5, "nearest-exact", target_width=max_res, target_height=max_res
            )
        self.assertEqual((max_w, max_h), (max_res, max_res))
        cu_spy.assert_called_once()
        self.assertEqual(cu_spy.call_args[0][1:4], (max_res // px, max_res // px, "nearest-exact"))
        self.assertTrue(torch.equal(out_max["samples"].unbind()[1], audio))

    # U10
    def test_legacy_scale_by_path_unchanged(self):
        env = _require_comfy(self)
        torch = env["torch"]
        upscaler = env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]()
        samples, _v, audio, px = self._make_av_samples(env, 640, 288)
        out_pos, w_pos, h_pos = upscaler.upscale(samples, 1.5, "nearest-exact")
        out_none, w_none, h_none = upscaler.upscale(samples, 1.5, "nearest-exact", target_width=None, target_height=None)
        self.assertEqual((w_pos, h_pos), (960, 448))
        self.assertEqual((w_none, h_none), (960, 448))
        v_pos, a_pos = out_pos["samples"].unbind()
        v_none, a_none = out_none["samples"].unbind()
        self.assertEqual((v_pos.shape[-1] * px, v_pos.shape[-2] * px), (960, 448))
        self.assertTrue(torch.equal(a_pos, audio))
        self.assertTrue(torch.equal(v_none, v_pos))
        self.assertTrue(torch.equal(a_none, audio))

    # U11
    def test_invalid_target_overrides_and_zero_latent_fail_closed(self):
        env = _require_comfy(self)
        upscaler = env["plugin"].NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]()
        torch = env["torch"]
        samples, _v, _a, _px = self._make_av_samples(env, 480, 480)
        max_res = env["nodes"].MAX_RESOLUTION

        # 1-2: both half-wired forms
        with self.assertRaises(ValueError):
            upscaler.upscale(samples, 1.5, "nearest-exact", target_width=704, target_height=None)
        with self.assertRaises(ValueError):
            upscaler.upscale(samples, 1.5, "nearest-exact", target_width=None, target_height=704)

        # 3-8: bool, float, str, <=0, non-multiple of 32, > MAX_RESOLUTION
        bad_vals = (True, False, 704.0, "704", 0, -32, 500, max_res + 32)
        for bad in bad_vals:
            with self.subTest(bad_target_width=bad):
                with self.assertRaises(ValueError):
                    upscaler.upscale(samples, 1.5, "nearest-exact", target_width=bad, target_height=704)
            with self.subTest(bad_target_height=bad):
                with self.assertRaises(ValueError):
                    upscaler.upscale(samples, 1.5, "nearest-exact", target_width=704, target_height=bad)

        # 9-10: bidirectional single-axis downscale
        with self.assertRaises(ValueError):
            upscaler.upscale(samples, 1.5, "nearest-exact", target_width=320, target_height=480)
        with self.assertRaises(ValueError):
            upscaler.upscale(samples, 1.5, "nearest-exact", target_width=480, target_height=320)

        # 11: zero spatial dimensions on input video latent
        for z_shape in ((1, 24, 3, 30, 0), (1, 24, 3, 0, 30)):
            z_samples = {"samples": env["nested_tensor"].NestedTensor((torch.zeros(*z_shape), torch.zeros(1, 32, 2, 208)))}
            with self.assertRaises(ValueError):
                upscaler.upscale(z_samples, 1.5, "nearest-exact", target_width=704, target_height=704)
            with self.assertRaises(ValueError):
                upscaler.upscale(z_samples, 1.5, "nearest-exact")

        # 12: noise_mask present
        masked = dict(samples, noise_mask=torch.ones(1, 1, 3, 30, 30))
        with self.assertRaises(ValueError):
            upscaler.upscale(masked, 1.5, "nearest-exact", target_width=704, target_height=704)

        # 13: malformed NestedTensor / wrong ndim / wrong channel count
        bad_latents = (
            {"samples": torch.zeros(1, 24, 3, 30, 30)},
            {"samples": env["nested_tensor"].NestedTensor((torch.zeros(1, 24, 30, 30), torch.zeros(1, 32, 2, 208)))},
            {"samples": env["nested_tensor"].NestedTensor((torch.zeros(1, 16, 3, 30, 30), torch.zeros(1, 32, 2, 208)))},
        )
        for bad_s in bad_latents:
            with self.assertRaises(ValueError):
                upscaler.upscale(bad_s, 1.5, "nearest-exact", target_width=704, target_height=704)

        # 14: invalid scale_by and invalid sharpness (even when upscale_model='none')
        for bad_sb in (0.5, 4.5, True, False, None, "1.5", float("nan"), float("inf"), 10**400):
            with self.subTest(bad_scale_by=bad_sb):
                with self.assertRaises(ValueError):
                    upscaler.upscale(samples, bad_sb, "nearest-exact")
        for bad_sh in (0, 7, -1, True, False, 3.0, "3", None):
            with self.subTest(bad_sharpness=bad_sh):
                with self.assertRaises(ValueError):
                    upscaler.upscale(samples, 1.5, "nearest-exact", sharpness=bad_sh)

    # M06
    def test_upscale_override_mutation_caught(self):
        env = _require_comfy(self)
        orig = env["plugin"].QuantFuncH3LatentUpscale.upscale
        src = (PLUGIN_ROOT / "qf_internal" / "nodes" / "utility_nodes.py").read_text(encoding="utf-8")
        needle = "            if target_width is not None:"
        self.assertIn(needle, src)
        # Simulate reverting override branch back to scale_by while keeping type checks
        mutated_src = src.replace(
            "                out_w, out_h = target_width, target_height",
            "                out_w, out_h = (max(CANVAS_MULTIPLE, round(n * px * scale_by / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for n in (video.shape[-1], video.shape[-2]))",
            1,
        )
        self.assertNotEqual(mutated_src, src)
        ns = dict(getattr(__import__("inspect").unwrap(orig), "__globals__", vars(env["plugin"])))
        start = mutated_src.index("        def upscale(self, samples, scale_by, upscale_method")
        end = mutated_src.index("            return (out, out_w, out_h)", start) + len("            return (out, out_w, out_h)")
        fn_src = "\n".join(line[8:] for line in mutated_src[start:end].splitlines())
        exec(compile(fn_src, str(INIT_PATH), "exec"), ns)
        with mock.patch.object(env["plugin"].QuantFuncH3LatentUpscale, "upscale", ns["upscale"]):
            with self.assertRaises(AssertionError):
                H3LatentUpscaleTargetOverrideTest("test_exact_target_width_height_zero_drift_and_audio_preserved").debug()
        self.assertIs(env["plugin"].QuantFuncH3LatentUpscale.upscale, orig)

    # M07
    def test_upscale_guard_mutations_caught(self):
        env = _require_comfy(self)
        src = (PLUGIN_ROOT / "qf_internal" / "nodes" / "utility_nodes.py").read_text(encoding="utf-8")
        start = src.index("        def upscale(self, samples, scale_by, upscale_method")
        end = src.index("            return (out, out_w, out_h)", start) + len("            return (out, out_w, out_h)")
        base_fn = "\n".join(line[8:] for line in src[start:end].splitlines())

        mutations = [
            (
                "drop_half_wired_guard",
                "if (target_width is None) != (target_height is None):",
                "if False:",
                AssertionError,
            ),
            (
                "drop_downscale_guard",
                "if target_width < in_w or target_height < in_h:",
                "if False:",
                AssertionError,
            ),
            (
                "drop_zero_latent_guard",
                "if in_w <= 0 or in_h <= 0:",
                "if False:",
                RuntimeError,
            ),
            (
                "drop_type_guard",
                "if isinstance(val, bool) or not isinstance(val, int):",
                "if False:",
                (TypeError, AssertionError),
            ),
            (
                "drop_range_multiple_guard",
                "if val < CANVAS_MULTIPLE or val > _comfy_nodes.MAX_RESOLUTION or val % CANVAS_MULTIPLE != 0:",
                "if False:",
                AssertionError,
            ),
            (
                "drop_upscale_method_guard",
                "if not isinstance(upscale_method, str) or upscale_method not in _comfy_nodes.LatentUpscaleBy.upscale_methods:",
                "if False:",
                (ValueError, KeyError, TypeError, AssertionError, RuntimeError),
            ),
            (
                "drop_scale_by_range_guard",
                "if not _math.isfinite(sb) or sb < 1.0 or sb > 4.0:",
                "if False:",
                (AssertionError, OverflowError),
            ),
            (
                "drop_sharpness_guard",
                "sharp = qfh3up.validate_sharpness(sharpness)",
                "sharp = sharpness",
                AssertionError,
            ),
        ]
        for label, old, new, expected_exc in mutations:
            with self.subTest(mutation=label):
                self.assertIn(old, base_fn)
                mut_fn = base_fn.replace(old, new, 1)
                if label == "drop_half_wired_guard":
                    mut_fn = mut_fn.replace(
                        "if target_width is not None:",
                        "if target_width is not None and target_height is not None:",
                        1,
                    )
                ns = dict(vars(env["plugin"]))
                exec(compile(mut_fn, str(INIT_PATH), "exec"), ns)
                with mock.patch.object(env["plugin"].QuantFuncH3LatentUpscale, "upscale", ns["upscale"]):
                    target_test = (
                        "test_invalid_inputs_rejected_and_comfy_validate_prompt_wiring"
                        if label == "drop_upscale_method_guard"
                        else "test_invalid_target_overrides_and_zero_latent_fail_closed"
                    )
                    target_cls = VideoResolutionCoreTest if label == "drop_upscale_method_guard" else H3LatentUpscaleTargetOverrideTest
                    with self.assertRaises(expected_exc):
                        target_cls(target_test).debug()


class FrontendPreviewJsTest(unittest.TestCase):
    # U12
    def test_js_ascii_imports_no_innerhtml_and_margin(self):
        js_src = JS_PATH.read_text(encoding="utf-8")
        self.assertTrue(all(ord(c) < 128 for c in js_src), "JS must be pure ASCII")
        self.assertIn('import { app } from "../../scripts/app.js";', js_src)
        self.assertNotIn("inner" + "HTML", js_src)
        self.assertNotIn("outer" + "HTML", js_src)
        self.assertNotIn("/scripts/ui", js_src)
        self.assertNotIn("/extensions/core/", js_src)
        self.assertNotIn("MODEL_FAMILIES", js_src)
        self.assertIn("qf-resolution-preview", js_src)
        self.assertIn("qf-resolution-preview-layout", js_src)
        self.assertIn("ensurePreviewLayoutStyle", js_src)
        self.assertIn("order: 1;", js_src)
        self.assertIn("order: 2;", js_src)
        self.assertIn("order: 3;", js_src)
        self.assertIn("margin: 4", js_src)
        self.assertIn("getMinHeight: () => 56", js_src)
        self.assertIn("getMaxHeight: () => 68", js_src)

        # Also enforce banned-terms check directly on all newly added files (even before git add)
        for path in (MODULE_PATH, JS_PATH, Path(__file__).resolve()):
            txt = path.read_text(encoding="utf-8")
            self.assertEqual(bt.term_hits(txt) + bt.mode_id_hits(txt), [], f"banned term in {path.name}")
        cls = vres_mod.QuantFuncVideoResolution
        spec = cls.INPUT_TYPES()
        ui_texts = [cls.DESCRIPTION, *cls.OUTPUT_TOOLTIPS]
        for group in ("required", "optional"):
            for _k, (_t, opts) in spec[group].items():
                if "tooltip" in opts:
                    ui_texts.append(opts["tooltip"])
        for utxt in ui_texts:
            self.assertEqual(bt.desc_hits(utxt), [], f"inner vocab in UI text: {utxt!r}")

    # U13
    def test_python_js_504_cell_exact_parity(self):
        ratios = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
        driver = f"""
import assert from "node:assert/strict";
globalThis.__QF_TEST_APP__ = {{ extensions: [], registerExtension(e) {{ this.extensions.push(e); }} }};
const mod = await import("./web/sub/quantfunc_resolution_preview.js");
assert.deepEqual(mod.UPSCALE_METHODS, {json.dumps(list(vres_mod.UPSCALE_METHOD_CHOICES))});
assert.equal(mod.UPSCALE_METHOD_DEFAULT, {json.dumps(vres_mod.UPSCALE_METHOD_DEFAULT)});
const ratios = {json.dumps(list(ratios))};
const out = {{}};
for (const res of Object.keys(mod.RESOLUTIONS)) {{
  for (const ar of Object.keys(mod.ASPECT_RATIOS)) {{
    for (const ratio of ratios) {{
      const r = mod.computeVideoResolution(res, ar, ratio);
      assert.ok(r, `null for ${{res}}/${{ar}}/${{ratio}}`);
      out[`${{res}}|${{ar}}|${{ratio.toFixed(2)}}`] = [r.outputWidth, r.outputHeight, r.stage1Width, r.stage1Height, r.mpLabel];
    }}
  }}
}}
assert.equal(mod.UPSCALE_RATIO_DEFAULT, 2.0);
const rDefault = mod.computeVideoResolution("720p", "16:9 (Widescreen)");
assert.deepEqual([rDefault.outputWidth, rDefault.outputHeight, rDefault.stage1Width, rDefault.stage1Height], [1280, 704, 640, 352]);
const fp768 = mod.formatResolutionPreview("768p", "16:9 (Widescreen)", 1.5, "nearest-exact");
assert.equal(fp768.stage1Label, "Stage 1 (1.5x \\u00b7 nearest-exact): ");
assert.equal(fp768.stage1Value, "896 \\u00d7 512");
assert.equal(fp768.outputLabel, "Output: ");
assert.equal(fp768.outputValue, "1344 \\u00d7 768 (0.98 MP)");
console.log(JSON.stringify(out));
"""
        proc = _run_node_module(JS_PATH.read_text(encoding="utf-8"), driver)
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        js_cells = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(len(js_cells), 504)
        for res in vres_mod.RESOLUTION_CHOICES:
            for ar in vres_mod.ASPECT_RATIO_CHOICES:
                for ratio in ratios:
                    w, h, s1w, s1h = vres_mod.compute_video_resolution(res, ar, ratio)
                    mp_label = f"{(w * h) / 1048576:.2f} MP"
                    self.assertEqual(
                        js_cells[f"{res}|{ar}|{ratio:.2f}"],
                        [w, h, s1w, s1h, mp_label],
                        (res, ar, ratio),
                    )

    # U14
    def test_js_extension_lifecycle_prototype_safety_and_headless(self):
        driver = """
import assert from "node:assert/strict";

class FakeEl {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.style = {};
    this._text = "";
    this.className = "";
    this.id = "";
  }
  appendChild(ch) { this.children.push(ch); return ch; }
  set textContent(v) { this._text = String(v ?? ""); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
}

const headEl = new FakeEl("head");
globalThis.document = {
  head: headEl,
  createElement(tag) { return new FakeEl(tag); },
  getElementById(id) { return headEl.children.find((el) => el.id === id) || null; },
};

const registered = [];
const appState = {
  graph: { _nodes: [] },
  canvas: { graph: null },
  registerExtension(ext) { registered.push(ext); },
};
globalThis.__QF_TEST_APP__ = appState;

const mod = await import("./web/sub/quantfunc_resolution_preview.js");
assert.equal(registered.length, 1);
const ext = registered[0];
assert.equal(ext.name, "QuantFunc.ResolutionPreview");

// 0. setup() injects Vue Nodes 2.0 layout <style> idempotently
ext.setup();
ext.setup();
assert.equal(headEl.children.length, 1, "layout style must be injected once");
const layoutStyleEl = headEl.children[0];
assert.equal(layoutStyleEl.id, "qf-resolution-preview-layout");
assert.ok(layoutStyleEl.textContent.includes('[data-testid^="node-body-"]'), layoutStyleEl.textContent);
assert.ok(layoutStyleEl.textContent.includes(".qf-resolution-preview"), layoutStyleEl.textContent);
assert.ok(layoutStyleEl.textContent.includes("order: 1;"));
assert.ok(layoutStyleEl.textContent.includes("order: 2;"));
assert.ok(layoutStyleEl.textContent.includes("order: 3;"));

function FakeNodeType() {}
FakeNodeType.prototype = {
  onConfigure() {},
  onWidgetChanged() {},
};
ext.beforeRegisterNodeDef(FakeNodeType, { name: "QuantFuncVideoResolution" });

function makeVideoNode(
  res = "720p",
  ar = "16:9 (Widescreen)",
  ratio = 1.5,
  includeRatioWidget = true,
  method = "nearest-exact",
  includeMethodWidget = true
) {
  const node = Object.create(FakeNodeType.prototype);
  node.comfyClass = "QuantFuncVideoResolution";
  node.widgets = [
    { name: "resolution", value: res, callback: () => {} },
    { name: "aspect_ratio", value: ar, callback: () => {} },
  ];
  if (includeRatioWidget) {
    node.widgets.push({ name: "upscale_ratio", value: ratio, callback: () => {} });
  }
  if (includeMethodWidget) {
    node.widgets.push({ name: "upscale_method", value: method, callback: () => {} });
  }
  node.domWidgets = [];
  node.dirtyCalls = 0;
  node.setDirtyCanvas = () => { node.dirtyCalls += 1; };
  node.addDOMWidget = (name, type, el, opts) => {
    const w = { name, type, element: el, options: { ...opts }, serialize: opts.serialize };
    node.widgets.push(w);
    node.domWidgets.push(w);
    return w;
  };
  return node;
}

// 1. Fresh creation + serialization guards + margin + height + 2.0x ratio + Stage 1 row BEFORE Output row
const n1 = makeVideoNode("720p", "16:9 (Widescreen)", 2.0, true, "nearest-exact", true);
appState.graph._nodes = [n1];
ext.nodeCreated(n1);
ext.nodeCreated(n1); // idempotency
assert.equal(headEl.children.length, 1, "nodeCreated must not duplicate layout style");
assert.equal(n1.domWidgets.length, 1, "duplicate nodeCreated must be idempotent");
const pw = n1.domWidgets[0];
assert.equal(pw.element.className, "qf-resolution-preview");
assert.strictEqual(pw.serialize, false);
assert.strictEqual(pw.options.serialize, false);
assert.strictEqual(pw.options.margin, 4);
assert.strictEqual(pw.options.getMinHeight(), 56);
assert.strictEqual(pw.options.getMaxHeight(), 68);
assert.equal(pw.element.children.length, 2);
assert.ok(pw.element.children[0].textContent.startsWith("Stage 1 (2x \\u00b7 nearest-exact): "), pw.element.children[0].textContent);
assert.ok(pw.element.children[1].textContent.startsWith("Output: "), pw.element.children[1].textContent);
assert.ok(pw.element.textContent.includes("Stage 1 (2x \\u00b7 nearest-exact): 640 \\u00d7 352"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Output: 1280 \\u00d7 704 (0.86 MP)"), pw.element.textContent);
assert.equal(n1.widgets.filter((w) => w.serialize !== false).length, 4);

// 2. Widget callback on upscale_ratio & upscale_method (Vue Nodes 2.0 / LiteGraph widget callback)
n1.widgets[2].value = 1.5;
n1.widgets[2].callback(1.5);
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 864 \\u00d7 480"), pw.element.textContent);

n1.widgets[3].value = "bicubic";
n1.widgets[3].callback("bicubic");
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 bicubic): 864 \\u00d7 480"), pw.element.textContent);

n1.widgets[3].value = "bislerp";
n1.onWidgetChanged("upscale_method", "bislerp");
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 bislerp): 864 \\u00d7 480"), pw.element.textContent);

n1.widgets[3].value = "nearest-exact";
n1.onWidgetChanged("upscale_method", "nearest-exact");

// 3. onWidgetChanged path (9:21 ratio) + else branch for non-watched widget
n1.widgets[1].value = "9:21 (Portrait Ultrawide)";
n1.onWidgetChanged("aspect_ratio", "9:21 (Portrait Ultrawide)");
assert.ok(pw.element.textContent.includes("Output: 640 \\u00d7 1472 (0.90 MP)"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 416 \\u00d7 992"), pw.element.textContent);

n1.widgets[0].value = "1080p";
n1.widgets[1].value = "16:9 (Widescreen)";
n1.onWidgetChanged("some_other_widget", "noop");
assert.ok(pw.element.textContent.includes("Output: 1920 \\u00d7 1088 (1.99 MP)"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 1280 \\u00d7 736"), pw.element.textContent);

// 4. onConfigure path (simulates loading saved 1080p 21:9 workflow)
n1.widgets[0].value = "1080p";
n1.widgets[1].value = "21:9 (Ultrawide)";
n1.onConfigure({});
assert.ok(pw.element.textContent.includes("Output: 2176 \\u00d7 960 (1.99 MP)"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 1440 \\u00d7 640"), pw.element.textContent);

// 4b. 768p 1:1 (1024 x 1024, 1.00 MP) & 768p 16:9 (1344 x 768) & 320p 16:9 (576 x 320)
n1.widgets[0].value = "768p";
n1.widgets[1].value = "1:1 (Square)";
n1.onConfigure({});
assert.ok(pw.element.textContent.includes("Output: 1024 \\u00d7 1024 (1.00 MP)"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 672 \\u00d7 672"), pw.element.textContent);

n1.widgets[1].value = "16:9 (Widescreen)";
n1.onWidgetChanged("aspect_ratio", "16:9 (Widescreen)");
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 896 \\u00d7 512"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Output: 1344 \\u00d7 768 (0.98 MP)"), pw.element.textContent);

n1.widgets[0].value = "320p";
n1.onWidgetChanged("resolution", "320p");
assert.ok(pw.element.textContent.includes("Output: 576 \\u00d7 320 (0.18 MP)"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 384 \\u00d7 224"), pw.element.textContent);

// 5. afterConfigureGraph path (480p 1:1 -> 640 x 640, Stage 1 416 x 416)
n1.widgets[0].value = "480p";
n1.widgets[1].value = "1:1 (Square)";
ext.afterConfigureGraph();
assert.ok(pw.element.textContent.includes("Output: 640 \\u00d7 640 (0.39 MP)"), pw.element.textContent);
assert.ok(pw.element.textContent.includes("Stage 1 (1.5x \\u00b7 nearest-exact): 416 \\u00d7 416"), pw.element.textContent);

// 5b. Absent / uninitialized upscale_ratio and upscale_method widgets default to 2.0 and nearest-exact
const nNoRatio = makeVideoNode("720p", "16:9 (Widescreen)", 2.0, false, "nearest-exact", false);
ext.nodeCreated(nNoRatio);
assert.ok(nNoRatio.domWidgets[0].element.textContent.includes("Stage 1 (2x \\u00b7 nearest-exact): 640 \\u00d7 352"), nNoRatio.domWidgets[0].element.textContent);

// 6. Unrelated node untouched
const other = { comfyClass: "KSampler", widgets: [{ name: "steps", value: 20 }], addDOMWidget() { throw Error("should not attach"); } };
ext.beforeRegisterNodeDef({ prototype: {} }, { name: "KSampler" });
ext.nodeCreated(other);
assert.equal(other.widgets.length, 1);

// 7. Prototype-key injection, non-string keys, roundHalfUp edge cases, invalid upscale_ratio / upscale_method & XSS resilience
assert.strictEqual(mod.computeVideoResolution(null, "16:9 (Widescreen)"), null);
assert.strictEqual(mod.computeVideoResolution(720, "16:9 (Widescreen)"), null);
assert.strictEqual(mod.computeVideoResolution("720p", {}), null);
assert.strictEqual(mod.computeVideoResolution("720p", 123), null);
assert.ok(Number.isNaN(mod.roundHalfUp(NaN)));
assert.ok(Number.isNaN(mod.roundHalfUp(Infinity)));
assert.ok(Number.isNaN(mod.roundHalfUp(-Infinity)));
assert.ok(Number.isNaN(mod.roundHalfUp("1.5")));
assert.ok(Object.is(mod.roundHalfUp(-0.5), 0));

for (const protoKey of ["constructor", "toString", "__proto__", "hasOwnProperty"]) {
  assert.strictEqual(mod.computeVideoResolution(protoKey, "16:9 (Widescreen)", 1.5), null);
  assert.strictEqual(mod.computeVideoResolution("720p", protoKey, 1.5), null);
  n1.widgets[0].value = protoKey;
  n1.onWidgetChanged("resolution", protoKey);
  assert.ok(pw.element.textContent.includes("\\u2014"), pw.element.textContent);
}
n1.widgets[0].value = "720p";
n1.widgets[1].value = "16:9 (Widescreen)";
for (const badMethod of ["constructor", "__proto__", "toString", "<img src=x onerror=alert(1)>", null, 123]) {
  const fBad = mod.formatResolutionPreview("768p", "16:9 (Widescreen)", 1.5, badMethod);
  assert.equal(fBad.stage1Label, "Stage 1 (1.5x \\u00b7 \\u2014): ");
  n1.widgets[3].value = badMethod;
  n1.onWidgetChanged("upscale_method", badMethod);
  assert.ok(pw.element.children[0].textContent.includes("\\u2014"), pw.element.children[0].textContent);
  assert.equal(pw.element.children[0].children[0].children.length, 0);
  assert.equal(pw.element.children[0].children[1].children.length, 0);
}
n1.widgets[3].value = "nearest-exact";
n1.onWidgetChanged("upscale_method", "nearest-exact");
for (const badR of [0.5, 4.5, NaN, "bad"]) {
  assert.strictEqual(mod.computeVideoResolution("720p", "16:9 (Widescreen)", badR), null);
}
const xss = "<script>alert(1)</script>";
assert.strictEqual(mod.computeVideoResolution("720p", xss, 1.5), null);
n1.widgets[1].value = xss;
n1.onWidgetChanged("aspect_ratio", xss);
assert.ok(pw.element.textContent.includes("\\u2014"));
assert.equal(pw.element.children[0].children[1].children.length, 0);

// 8. Headless degradation (no document, no document.head, no addDOMWidget, no queueMicrotask)
const savedDoc = globalThis.document;
const savedMicro = globalThis.queueMicrotask;
delete globalThis.document;
globalThis.queueMicrotask = undefined;
try {
  mod.ensurePreviewLayoutStyle();
  const headlessNode = { comfyClass: "QuantFuncVideoResolution", widgets: [{ name: "resolution", value: "720p" }] };
  ext.nodeCreated(headlessNode);
  globalThis.document = { createElement: (tag) => new FakeEl(tag) }; // no document.head
  mod.ensurePreviewLayoutStyle();
  const noDomWidgetNode = { comfyClass: "QuantFuncVideoResolution", widgets: [{ name: "resolution", value: "720p" }] };
  globalThis.document = savedDoc;
  ext.nodeCreated(noDomWidgetNode);
  ext.afterConfigureGraph();
} finally {
  globalThis.document = savedDoc;
  globalThis.queueMicrotask = savedMicro;
}

console.log(JSON.stringify({ ok: true }));
"""
        proc = _run_node_module(JS_PATH.read_text(encoding="utf-8"), driver)
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertTrue(json.loads(proc.stdout.strip().splitlines()[-1])["ok"])

    # M01-M04
    def test_js_mutations_caught(self):
        src = JS_PATH.read_text(encoding="utf-8")

        parity_driver = """
import assert from "node:assert/strict";
globalThis.__QF_TEST_APP__ = { registerExtension() {} };
const mod = await import("./web/sub/quantfunc_resolution_preview.js");
const r = mod.computeVideoResolution("480p", "16:9 (Widescreen)", 4.0);
assert.equal(r.stage1Width, 224);
"""

        lifecycle_driver = """
import assert from "node:assert/strict";
class FakeEl {
  constructor(tag) { this.tagName = tag; this.children = []; this.style = {}; this._t = ""; this.className = ""; this.id = ""; }
  appendChild(c) { this.children.push(c); return c; }
  set textContent(v) { this._t = String(v ?? ""); }
  get textContent() { return this._t + this.children.map((c) => c.textContent).join(""); }
}
const headEl = new FakeEl("head");
globalThis.document = {
  head: headEl,
  createElement: (t) => new FakeEl(t),
  getElementById: (id) => headEl.children.find((c) => c.id === id) || null,
};
let ext = null;
globalThis.__QF_TEST_APP__ = { registerExtension(e) { ext = e; } };
const mod = await import("./web/sub/quantfunc_resolution_preview.js");
ext.setup();
assert.equal(headEl.children.length, 1);
function T() {}
T.prototype = { onConfigure() {}, onWidgetChanged() {} };
ext.beforeRegisterNodeDef(T, { name: "QuantFuncVideoResolution" });
const n = Object.create(T.prototype);
n.comfyClass = "QuantFuncVideoResolution";
n.widgets = [
  { name: "resolution", value: "720p" },
  { name: "aspect_ratio", value: "1:1 (Square)" },
  { name: "upscale_ratio", value: 1.5 },
  { name: "upscale_method", value: "nearest-exact", callback: () => {} },
];
let pw = null;
n.addDOMWidget = (_n, _t, el, opts) => {
  pw = { element: el, options: { ...opts }, serialize: opts.serialize };
  n.widgets.push(pw);
  return pw;
};
ext.nodeCreated(n);
assert.equal(pw.element.className, "qf-resolution-preview");
assert.ok(pw.element.children[0].textContent.startsWith("Stage 1 "), "Stage 1 row must be first");
assert.ok(pw.element.children[1].textContent.startsWith("Output: "), "Output row must be second");
assert.strictEqual(pw.serialize, false);
assert.strictEqual(pw.options.serialize, false);
n.widgets[0].value = "1080p";
n.onConfigure({});
assert.ok(pw.element.textContent.includes("1472 \\u00d7 1472"), "onConfigure missed");
n.widgets[0].value = "480p";
n.onWidgetChanged("resolution", "480p");
assert.ok(pw.element.textContent.includes("640 \\u00d7 640"), "onWidgetChanged missed");
n.widgets[0].value = "1080p";
n.widgets[1].value = "16:9 (Widescreen)";
n.widgets[3].value = "nearest-exact";
n.onWidgetChanged("some_other_widget", "noop");
assert.ok(pw.element.textContent.includes("1920 \\u00d7 1088"), "onWidgetChanged else branch missed");
assert.ok(pw.element.textContent.includes("1280 \\u00d7 736"), "onWidgetChanged else branch Stage 1 missed");
n.widgets[0].value = "480p";
n.widgets[1].value = "1:1 (Square)";
n.onConfigure({});
n.widgets[3].callback("bicubic");
assert.ok(pw.element.textContent.includes("bicubic"), "upscale_method callback watch missed");
n.onWidgetChanged("upscale_method", "bislerp");
assert.ok(pw.element.textContent.includes("bislerp"), "upscale_method onWidgetChanged override missed");
assert.ok(mod.formatResolutionPreview("768p", "16:9 (Widescreen)", 1.5, "constructor").stage1Label.includes("\\u2014"), "prototype-safe method guard missed");
assert.strictEqual(mod.computeVideoResolution("constructor", "1:1 (Square)", 1.5), null);
"""

        mutations = [
            (
                "drop_half_up_offset",
                "const out = Math.floor(value + 0.5);",
                "const out = Math.floor(value);",
                parity_driver,
            ),
            (
                "serialize_true",
                "        serialize: false,",
                "        serialize: true,",
                lifecycle_driver,
            ),
            (
                "drop_on_configure",
                "    nodeType.prototype.onConfigure = function () {\n      const out = origOnConfigure?.apply(this, arguments);\n      refreshNodePreview(this);\n      return out;\n    };",
                "    // removed onConfigure",
                lifecycle_driver,
            ),
            (
                "drop_on_widget_changed",
                "    nodeType.prototype.onWidgetChanged = function (name, value) {",
                "    nodeType.prototype.onWidgetChangedDisabled = function (name, value) {",
                lifecycle_driver,
            ),
            (
                "drop_on_widget_changed_else",
                "      if (WATCHED_WIDGETS.has(name)) {\n        refreshNodePreview(this, { [name]: value });\n      } else {\n        refreshNodePreview(this);\n      }",
                "      if (WATCHED_WIDGETS.has(name)) {\n        refreshNodePreview(this, { [name]: value });\n      }",
                lifecycle_driver,
            ),
            (
                "drop_has_own_guard",
                "  const has = typeof Object.hasOwn === \"function\"\n    ? Object.hasOwn(table, key)\n    : Object.prototype.hasOwnProperty.call(table, key);\n  return has ? table[key] : null;",
                "  return table[key] ?? null;",
                lifecycle_driver,
            ),
            (
                "drop_preview_class",
                '  container.className = "qf-resolution-preview";',
                '  container.className = "qf-other";',
                lifecycle_driver,
            ),
            (
                "drop_layout_style_inject",
                "  if (typeof document.head.appendChild === \"function\") {\n    document.head.appendChild(styleEl);\n  }",
                "  // skipped appendChild",
                lifecycle_driver,
            ),
            (
                "swap_preview_dom_rows",
                "  const s1Row = mkRow();\n  const outRow = mkRow();",
                "  const outRow = mkRow();\n  const s1Row = mkRow();",
                lifecycle_driver,
            ),
            (
                "drop_upscale_method_watch",
                'const WATCHED_WIDGETS = new Set(["resolution", "aspect_ratio", "upscale_ratio", "upscale_method"]);',
                'const WATCHED_WIDGETS = new Set(["resolution", "aspect_ratio", "upscale_ratio"]);',
                lifecycle_driver,
            ),
            (
                "drop_method_set_guard",
                'const methodValid = typeof upscaleMethod === "string" && UPSCALE_METHOD_SET.has(upscaleMethod);',
                'const methodValid = typeof upscaleMethod === "string";',
                lifecycle_driver,
            ),
        ]

        for label, old, new, drv in mutations:
            with self.subTest(mutation=label):
                self.assertIn(old, src)
                mut = src.replace(old, new, 1)
                if label == "serialize_true":
                    mut = mut.replace("widget.serialize = false;", "widget.serialize = true;", 1).replace("serialize: false, margin: 4", "serialize: true, margin: 4", 1)
                proc = _run_node_module(mut, drv)
                self.assertNotEqual(proc.returncode, 0, f"mutation {label} unexpectedly passed")

    # M09
    def test_no_hardcoded_values_mutation_caught(self):
        nhv_spec = importlib.util.spec_from_file_location("nhv_under_test", TESTS_DIR / "no_hardcoded_values_test.py")
        nhv = importlib.util.module_from_spec(nhv_spec)
        nhv_spec.loader.exec_module(nhv)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_plugin = Path(tmp)
            for pyf in PLUGIN_ROOT.glob("*.py"):
                content = pyf.read_text(encoding="utf-8")
                if pyf.name == "qf_video_resolution.py":
                    content += "\n_BOGUS = 42\n"
                (tmp_plugin / pyf.name).write_text(content, encoding="utf-8")

            buf = io.StringIO()
            with mock.patch.object(nhv, "PLUGIN", str(tmp_plugin)), mock.patch("sys.stdout", buf):
                rc = nhv.main()
            self.assertNotEqual(rc, 0)
            self.assertIn("FAIL R1 qf_video_resolution.py", buf.getvalue())
            self.assertIn("_BOGUS", buf.getvalue())


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    status = "PASS" if result.wasSuccessful() else "FAIL"
    print(f"VIDEO_RESOLUTION: {status} ({result.testsRun} tests)")
    if not result.wasSuccessful():
        raise SystemExit(1)
    if _ANY_SKIPPED:
        raise SystemExit(77)
    raise SystemExit(0)
