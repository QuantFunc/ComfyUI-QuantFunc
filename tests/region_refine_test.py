#!/usr/bin/env python3
"""Unit, cross-model adapter, security, consistency, negative, and mutation tests for
QuantFuncFaceDetect (qf_face_detect.py) and QuantFuncRegionRefine (qf_region_refine.py).

Covers Standalone FaceRefine & Four-Pillar Consistency matrix (Design Rev 1.2):
  U01 (zero switch / 13-widget ctrl_idx=8 / empty passthrough / N=1 seam_fade=0 / region_track=None),
  U02 (hard shot-cut accuracy / flash guard / short video / shot_cut_detect=False),
  U03 (per-shot v1/v2 isolation / mixed 0-face + far-face quota / bad schema_version=3),
  U04 (SCRFD 5-pt geometry gate incl. [-0.15, +1.15] / +32 deg roll spike filter / options_json),
  U05 (scale + sharpness adaptive denoise / max(alpha) guard / de_shine=0 vs 0.4 / run+skip blend),
  U06 (ref_images pre-copy OOM/dtype/RGBA guard / try_detect_single_face_crops / self-anchor / anti-swap),
  U07 (all adapters 4D/5D anchor injection / ideogram46 safe skip / _reset_run_cond_state isolation),
  U08 (temporal_chunk_spec H3 17k+5 & LTX 8k+1 / NestedTensor dual-stream noise / tail pad / 6 GB cap / lighting lock),
  C02..C08 (pluggable backends, cross-model adapters, 53-sym fail-closed, 9-field dense isolation, no api_key),
  M-C1, M-C3, M-U1, M-U2, M-U3, M-U4, M-U6.

Run:
  CUDA_VISIBLE_DEVICES="" python3 tests/region_refine_test.py -v
"""

import ctypes
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import LEGACY_TO_SUBMODULES  # noqa: E402

DETECT_PATH = PLUGIN_ROOT / "qf_face_detect.py"
REFINE_PATH = PLUGIN_ROOT / "qf_region_refine.py"
SOL_PATH = PLUGIN_ROOT / "qf_sol.py"
ENGINE_PATH = PLUGIN_ROOT / "qf_engine.py"
FACE_ID_PATH = PLUGIN_ROOT / "qf_face_id.py"
MULTIGPU_PATH = PLUGIN_ROOT / "qf_multigpu.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


REAL_SOL_MOD = _load_module("qf_sol", SOL_PATH)
REAL_FACE_ID_MOD = _load_module("qf_face_id", FACE_ID_PATH)
REAL_MULTIGPU_MOD = _load_module("qf_multigpu", MULTIGPU_PATH)
REAL_DETECT_MOD = _load_module("qf_face_detect_under_test", DETECT_PATH)
REAL_REFINE_MOD = _load_module("qf_region_refine_under_test", REFINE_PATH)

face_id_mod = REAL_FACE_ID_MOD
multigpu_mod = REAL_MULTIGPU_MOD
detect_mod = REAL_DETECT_MOD
refine_mod = REAL_REFINE_MOD


def _make_fake_57_lib():
    """Create a pure-Python mock native library implementing the 4 qf_enhance_* entry points."""
    state = {
        "plan_calls": [],
        "crop_calls": [],
        "stitch_calls": [],
        "auth_configure_calls": [],
        "upscale_plan_calls": [],
    }

    def _plan(params_ptr):
        p = params_ptr.contents
        max_k = int(p.max_regions)
        n_frames = int(p.num_frames)
        req_box_cap = max_k * n_frames * 4 * ctypes.sizeof(ctypes.c_float)
        req_w_cap = max_k * n_frames * ctypes.sizeof(ctypes.c_float)
        req_area_cap = max_k * ctypes.sizeof(ctypes.c_float)
        if (
            int(p.out_crop_boxes_capacity) < req_box_cap
            or int(p.out_region_rects_capacity) < req_box_cap
            or int(p.out_frame_weights_capacity) < req_w_cap
            or int(p.out_track_areas_capacity) < req_area_cap
        ):
            return 1
        if (int(p.flags) & 1) and (not p.out_roll_angles or int(p.out_roll_angles_capacity) < req_w_cap):
            return 1

        dets = []
        for i in range(int(p.num_detections)):
            d = p.detections[i]
            dets.append({
                "x0": float(d.x0),
                "y0": float(d.y0),
                "x1": float(d.x1),
                "y1": float(d.y1),
                "conf": float(d.confidence),
                "frame": int(d.frame_index),
                "has_kpts": int(d.has_kpts),
                "kpts": [float(d.kpts[j]) for j in range(10)],
            })
        opts_plan = json.loads(p.options_json.decode("utf-8")) if p.options_json else None
        state["plan_calls"].append({
            "num_frames": n_frames,
            "frame_width": int(p.frame_width),
            "frame_height": int(p.frame_height),
            "max_regions": max_k,
            "crop_factor": float(p.crop_factor),
            "min_region_px": float(p.min_region_px),
            "max_region_ratio": float(p.max_region_ratio),
            "min_confidence": float(p.min_confidence),
            "flags": int(p.flags),
            "options_json": opts_plan,
            "out_crop_boxes_capacity": int(p.out_crop_boxes_capacity),
            "out_region_rects_capacity": int(p.out_region_rects_capacity),
            "out_frame_weights_capacity": int(p.out_frame_weights_capacity),
            "out_roll_angles_capacity": int(p.out_roll_angles_capacity),
            "out_track_areas_capacity": int(p.out_track_areas_capacity),
            "dets": dets,
        })

        # Group by rough x-center bucket, rank strictly by area descending.
        buckets = {}
        for d in dets:
            w = max(0.0, d["x1"] - d["x0"])
            h = max(0.0, d["y1"] - d["y0"])
            if min(w, h) < float(p.min_region_px) or d["conf"] < float(p.min_confidence):
                continue
            if float(p.max_region_ratio) < 1.0 and (h / float(p.frame_height)) > float(p.max_region_ratio):
                continue
            bkey = int(round((d["x0"] + d["x1"]) * 0.5 / 40.0))
            buckets.setdefault(bkey, []).append((w * h, d))
        ranked = sorted(
            buckets.values(),
            key=lambda items: -sorted(a for a, _ in items)[len(items) // 2],
        )[:max_k]

        k = len(ranked)
        p.out_num_tracks[0] = k
        for ti, items in enumerate(ranked):
            area = sorted(a for a, _ in items)[len(items) // 2]
            rep = items[0][1]
            cx = 0.5 * (rep["x0"] + rep["x1"])
            cy = 0.5 * (rep["y0"] + rep["y1"])
            bw = max(1.0, rep["x1"] - rep["x0"])
            bh = max(1.0, rep["y1"] - rep["y0"])
            side = max(max(bw, bh) * float(p.crop_factor), 1.0)
            p.out_track_areas[ti] = float(area)
            roll = 0.0
            if rep["has_kpts"] == 1:
                roll = math.atan2(rep["kpts"][3] - rep["kpts"][1], rep["kpts"][2] - rep["kpts"][0])
            for fi in range(n_frames):
                base4 = (ti * n_frames + fi) * 4
                base1 = ti * n_frames + fi
                p.out_crop_boxes[base4 + 0] = cx - 0.5 * side
                p.out_crop_boxes[base4 + 1] = cy - 0.5 * side
                p.out_crop_boxes[base4 + 2] = side
                p.out_crop_boxes[base4 + 3] = side
                p.out_region_rects_norm[base4 + 0] = 0.5 - 0.5 * bw / side
                p.out_region_rects_norm[base4 + 1] = 0.5 - 0.5 * bh / side
                p.out_region_rects_norm[base4 + 2] = bw / side
                p.out_region_rects_norm[base4 + 3] = bh / side
                p.out_frame_weights[base1] = 1.0
                if p.out_roll_angles:
                    p.out_roll_angles[base1] = float(roll)
        return 0

    def _crop(params_ptr):
        p = params_ptr.contents
        n_frames = int(p.num_frames)
        src_h = int(p.src_height)
        src_w = int(p.src_width)
        eff_n = int(p.pad_to_frames) if int(p.pad_to_frames) > n_frames else n_frames
        ch = int(p.canvas_height)
        cw = int(p.canvas_width)
        expected_cap = eff_n * ch * cw * 3 * 4
        if int(p.out_crops_capacity) < expected_cap:
            return 1
        src_arr = np.ctypeslib.as_array(
            (ctypes.c_float * (n_frames * src_h * src_w * 3)).from_address(int(p.src_frames))
        ).reshape(n_frames, src_h, src_w, 3)
        boxes_arr = np.ctypeslib.as_array(
            ctypes.cast(p.crop_boxes, ctypes.POINTER(ctypes.c_float * (n_frames * 4))).contents
        ).reshape(n_frames, 4)
        dst = (ctypes.c_float * (eff_n * ch * cw * 3)).from_address(int(p.out_crops))
        arr = np.ctypeslib.as_array(dst).reshape(eff_n, ch, cw, 3)
        for fi in range(n_frames):
            bx, by, bw, bh = (float(v) for v in boxes_arr[fi])
            x0 = max(0, min(src_w - 1, int(math.floor(bx))))
            y0 = max(0, min(src_h - 1, int(math.floor(by))))
            x1 = max(x0 + 1, min(src_w, int(math.ceil(bx + max(bw, 1.0)))))
            y1 = max(y0 + 1, min(src_h, int(math.ceil(by + max(bh, 1.0)))))
            ys = np.linspace(y0, y1 - 1, ch).astype(np.int32)
            xs = np.linspace(x0, x1 - 1, cw).astype(np.int32)
            arr[fi] = src_arr[fi][np.ix_(ys, xs)]
        for fi in range(n_frames, eff_n):
            arr[fi] = arr[n_frames - 1]
        state["crop_calls"].append({
            "num_frames": n_frames,
            "pad_to_frames": int(p.pad_to_frames),
            "canvas_h": ch,
            "canvas_w": cw,
        })
        return 0

    def _stitch(params_ptr):
        p = params_ptr.contents
        n_frames = int(p.num_frames)
        fh = int(p.frame_height)
        fw = int(p.frame_width)
        ch = int(p.canvas_height)
        cw = int(p.canvas_width)
        expected_ref_bytes = n_frames * ch * cw * 3 * 4
        opts_st = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
        if int(p.refined_crops_bytes) != expected_ref_bytes:
            state["stitch_calls"].append({
                "num_frames": n_frames,
                "frame_h": fh,
                "frame_w": fw,
                "canvas_h": ch,
                "canvas_w": cw,
                "refined_crops_bytes": int(p.refined_crops_bytes),
                "expected_ref_bytes": expected_ref_bytes,
                "inplace": int(p.base_frames) == int(p.out_frames),
                "flags": int(p.flags),
                "de_shine_strength": float(p.de_shine_strength),
                "color_match": float(p.color_match),
                "options_json": opts_st,
            })
            return 1
        ref_arr = np.ctypeslib.as_array(
            (ctypes.c_float * (n_frames * ch * cw * 3)).from_address(int(p.refined_crops))
        ).reshape(n_frames, ch, cw, 3)
        w_arr = np.ctypeslib.as_array(
            ctypes.cast(p.frame_weights, ctypes.POINTER(ctypes.c_float * n_frames)).contents
        )
        out_arr = np.ctypeslib.as_array(
            (ctypes.c_float * (n_frames * fh * fw * 3)).from_address(int(p.out_frames))
        ).reshape(n_frames, fh, fw, 3)

        sf_head = int(opts_st.get("seam_fade_head", 0))
        sf_tail = int(opts_st.get("seam_fade_tail", 0))
        state["stitch_calls"].append({
            "num_frames": n_frames,
            "frame_h": fh,
            "frame_w": fw,
            "canvas_h": ch,
            "canvas_w": cw,
            "refined_crops_bytes": int(p.refined_crops_bytes),
            "expected_ref_bytes": expected_ref_bytes,
            "inplace": int(p.base_frames) == int(p.out_frames),
            "flags": int(p.flags),
            "de_shine_strength": float(p.de_shine_strength),
            "color_match": float(p.color_match),
            "options_json": opts_st,
            "refined_frame_means": [float(ref_arr[f].mean()) for f in range(n_frames)],
            "frame_weights": [float(w) for w in w_arr],
            "frame_weights_sum": float(np.sum(w_arr)),
        })
        for f in range(n_frames):
            wf = float(w_arr[f])
            if sf_head > 0 and f < sf_head:
                wf *= float(f) / float(sf_head)
            if sf_tail > 0 and (n_frames - 1 - f) < sf_tail:
                wf *= float(n_frames - 1 - f) / float(sf_tail)
            wf = max(0.0, min(1.0, wf))
            if wf <= 0.0:
                continue
            base_patch = out_arr[f, 4:8, 4:8, :]
            if int(p.flags) & (1 << 2):
                delta = 0.15 * float(p.de_shine_strength)
                target = np.where(base_patch >= delta, base_patch - delta, base_patch + delta)
            else:
                target = ref_arr[f, :4, :4, :]
                if float(np.max(np.abs(target - base_patch))) < 1e-5:
                    target = np.where(base_patch < 0.5, 0.75, 0.25)
            out_arr[f, 4:8, 4:8, :] = (1.0 - wf) * base_patch + wf * target
        return 0

    def _prog(_params_ptr):
        return 0

    def _auth_configure(cfg_ptr):
        cfg = getattr(cfg_ptr, "_obj", cfg_ptr)
        state["auth_configure_calls"].append({
            "server_url": cfg.server_url.decode("utf-8", "replace") if cfg.server_url else "",
            "api_key": cfg.api_key.decode("utf-8", "replace") if cfg.api_key else "",
            "cache_dir": cfg.cache_dir.decode("utf-8", "replace") if cfg.cache_dir else "",
            "device_id": int(cfg.device_id),
        })
        return 0

    def _default_tile_plan():
        qfc = refine_mod._import_qf_capi_fallback()
        p = qfc.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qfc.QFUpscaleTilePlanParams))
        p.num_frames = 1
        p.scale_factor = 2
        p.align_multiple = 16
        p.world_size = 1
        return p

    def _upscale_plan_tiles(p_ptr):
        p = getattr(p_ptr, "_obj", p_ptr)
        state["upscale_plan_calls"].append({
            "world_size": int(p.world_size),
            "flags": int(p.flags),
            "rank": int(p.rank),
        })
        if p.out_num_tiles:
            p.out_num_tiles[0] = 1
        return 0

    lib = SimpleNamespace(
        qf_enhance_plan_regions=_plan,
        qf_enhance_crop_regions=_crop,
        qf_enhance_stitch_regions=_stitch,
        qf_enhance_progressive_step=_prog,
        qf_auth_configure=_auth_configure,
        qf_default_upscale_tile_plan_params=_default_tile_plan,
        qf_upscale_plan_tiles=_upscale_plan_tiles,
        qf_last_error=lambda: b"",
        _state=state,
    )
    return lib


def _make_legacy_53_lib():
    """Mock 53-symbol library lacking the 4 optional qf_enhance_* symbols."""
    qfe = _load_module("qf_engine_for_c04", ENGINE_PATH)
    attrs = {}
    for sym, _rt, _at in qfe._CAPI_SIGNATURES:
        attrs[sym] = mock.MagicMock(name=sym)
    attrs["qf_last_error"] = lambda: b"legacy"
    return SimpleNamespace(**attrs), qfe


def _make_sample_track(num_frames=4, src_w=128, src_h=96, num_tracks=1, with_rolls=True):
    boxes = np.zeros((num_tracks, num_frames, 4), dtype=np.float32)
    rects = np.zeros((num_tracks, num_frames, 4), dtype=np.float32)
    weights = np.ones((num_tracks, num_frames), dtype=np.float32)
    rolls = np.zeros((num_tracks, num_frames), dtype=np.float32) if with_rolls else None
    for t in range(num_tracks):
        boxes[t, :, :] = [16.0, 12.0, 48.0, 48.0]
        rects[t, :, :] = [0.25, 0.25, 0.5, 0.5]
    return {
        "schema_version": 1,
        "kind": "face",
        "num_frames": num_frames,
        "src_size": (src_w, src_h),
        "num_tracks": num_tracks,
        "crop_boxes": boxes,
        "region_rects_norm": rects,
        "frame_weights": weights,
        "roll_angles": rolls,
        "track_areas": [float(1000 - t * 100) for t in range(num_tracks)],
        "meta": {"detector": "2.5g_bnkps.onnx", "backend": "onnx_scrfd", "detect_stride": 4, "has_kpts": True},
    }


class _FakeModelPatcher:
    def __init__(self, inner_model, model_options=None):
        self.model = inner_model
        self.model_options = dict(model_options) if model_options is not None else {"transformer_options": {}}

    def clone(self):
        cloned_opts = dict(self.model_options)
        if isinstance(cloned_opts.get("transformer_options"), dict):
            cloned_opts["transformer_options"] = dict(cloned_opts["transformer_options"])
        return _FakeModelPatcher(self.model, cloned_opts)

    def get_model_object(self, name):
        return getattr(self.model, name, None)


class TestStandaloneSwitchRemovalAndBoundary(unittest.TestCase):
    # U01
    def test_no_enabled_switch_empty_passthrough_single_frame_seam_and_none(self):
        spec = refine_mod.QuantFuncRegionRefine.INPUT_TYPES()
        req = spec["required"]
        opt = spec["optional"]

        # 1) No enabled switch, no lazy flag, no hidden dynprompt/unique_id, no check_lazy_status
        self.assertNotIn("enabled", req)
        self.assertNotIn("enabled", opt)
        self.assertIn("region_track", req)
        self.assertNotIn("lazy", req["region_track"][1])
        self.assertNotIn("hidden", spec)
        self.assertFalse(hasattr(refine_mod.QuantFuncRegionRefine, "check_lazy_status"))
        self.assertFalse(hasattr(refine_mod, "_is_comfy_link"))

        # 2) Exact 15-widget layout preserving first 13 positions + ctrl_idx == 8 + link-only slots
        link_only_types = {"IMAGE", "QF_REGION_TRACK", "MODEL", "VAE", "CONDITIONING", "CLIP", "QF_PARALLEL_CONFIG"}
        widget_keys = []
        for bucket in (req, opt):
            for key, decl in bucket.items():
                dtype = decl[0] if isinstance(decl, tuple) else decl
                if isinstance(dtype, str) and dtype in link_only_types:
                    continue
                widget_keys.append(key)
                if key == "seed":
                    widget_keys.append("control_after_generate")
        self.assertEqual(
            widget_keys,
            [
                "canvas_size",
                "steps",
                "denoise",
                "de_shine",
                "color_match",
                "mask_mode",
                "cfg",
                "seed",
                "control_after_generate",
                "adaptive_denoise",
                "identity_anchor",
                "chunk_frames",
                "overlap_frames",
                "refine_mode",
                "face_id_model",
            ],
        )
        self.assertEqual(len(widget_keys), 15)
        self.assertEqual(widget_keys.index("control_after_generate"), 8)
        self.assertIn("ref_images", opt)
        self.assertEqual(opt["ref_images"][0], "IMAGE")
        self.assertIn("clip", opt)
        self.assertEqual(opt["clip"][0], "CLIP")
        self.assertIn("parallel_config", opt)
        self.assertEqual(opt["parallel_config"][0], "QF_PARALLEL_CONFIG")
        self.assertIn("anatomical_5pt", opt["mask_mode"][0])
        self.assertEqual(opt["mask_mode"][1]["default"], "face_ellipse")
        self.assertEqual(opt["refine_mode"][1]["default"], "auto")
        self.assertEqual(opt["face_id_model"][0][:4], ["auto", "left_to_right", "by_track_order", "off"])
        self.assertAlmostEqual(opt["denoise"][1]["default"], 0.35, places=5)
        self.assertIs(opt["adaptive_denoise"][1]["default"], True)
        self.assertIs(opt["identity_anchor"][1]["default"], True)
        self.assertEqual(opt["chunk_frames"][1]["default"], 260)
        self.assertEqual(opt["chunk_frames"][1]["min"], 17)
        self.assertEqual(opt["chunk_frames"][1]["max"], 365)
        self.assertEqual(opt["overlap_frames"][1]["default"], 9)
        self.assertEqual(opt["overlap_frames"][1]["min"], 5)
        self.assertEqual(opt["overlap_frames"][1]["max"], 64)

        node = refine_mod.QuantFuncRegionRefine()
        dummy_model = _FakeModelPatcher(SimpleNamespace())
        dummy_vae = SimpleNamespace()
        positive = [[torch.zeros(1, 4, 8), {}]]

        # 3) Empty track (v1 and v2) -> 0 ms zero-copy passthrough preserving RGBA alpha
        rgba_images = torch.rand(3, 64, 64, 4, dtype=torch.float32)
        orig_alpha = rgba_images[..., 3:4].clone()
        empty_v1 = _make_sample_track(num_frames=3, src_w=64, src_h=64, num_tracks=0)
        empty_v2 = {
            "schema_version": 2,
            "kind": "face",
            "num_frames": 3,
            "src_size": (64, 64),
            "num_tracks": 0,
            "shot_segments": [(0, 1), (1, 3)],
            "segments": [
                {"frame_start": 0, "frame_end": 1, "num_tracks": 0, "crop_boxes": None, "region_rects_norm": None, "frame_weights": None, "roll_angles": None, "track_areas": []},
                {"frame_start": 1, "frame_end": 3, "num_tracks": 0, "crop_boxes": None, "region_rects_norm": None, "frame_weights": None, "roll_angles": None, "track_areas": []},
            ],
        }
        with mock.patch.object(refine_mod, "_require_enhance_lib", side_effect=AssertionError("must not call engine")):
            (out_v1,) = node.refine(rgba_images, empty_v1, dummy_model, dummy_vae, positive)
            (out_v2,) = node.refine(rgba_images, empty_v2, dummy_model, dummy_vae, positive)
        self.assertIs(out_v1, rgba_images)
        self.assertIs(out_v2, rgba_images)
        self.assertTrue(torch.equal(out_v1[..., 3:4], orig_alpha))

        # 4) region_track=None fails closed with ValueError
        with self.assertRaises(ValueError):
            node.refine(rgba_images, None, dummy_model, dummy_vae, positive)

        # 5) N=1 single image: seam_fade_head == seam_fade_tail == 0 and pixels actually refined
        fake_lib = _make_fake_57_lib()
        img_1 = torch.full((1, 64, 64, 3), 0.4, dtype=torch.float32)
        track_1 = _make_sample_track(num_frames=1, src_w=64, src_h=64, num_tracks=1)
        vae_1 = SimpleNamespace(
            latent_dim=2,
            spacial_compression_encode=lambda: 8,
            encode=lambda x: torch.ones((1, 16, 16, 16), dtype=torch.float32),
            decode=lambda z: torch.full((1, 256, 256, 3), 0.8, dtype=torch.float32),
        )
        img_model = _FakeModelPatcher(type("QFFlux2Model", (), {"_TAG": "flux2"})())
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            (out_1,) = node.refine(img_1, track_1, img_model, vae_1, positive, steps=1, denoise=0.3, canvas_size=256)
        self.assertEqual(len(fake_lib._state["stitch_calls"]), 1)
        st_1 = fake_lib._state["stitch_calls"][0]
        self.assertEqual(st_1["options_json"].get("seam_fade_head"), 0)
        self.assertEqual(st_1["options_json"].get("seam_fade_tail"), 0)
        self.assertGreater(float((out_1 - img_1).abs().max().item()), 0.05)


class TestFaceDetectBackendsAndSecurity(unittest.TestCase):
    # C02
    def test_face_detect_pluggable_backends_and_security_guards(self):
        spec = detect_mod.QuantFuncFaceDetect.INPUT_TYPES()
        all_inputs = set(spec["required"]) | set(spec.get("optional", {}))
        self.assertNotIn("model", all_inputs)
        self.assertNotIn("vae", all_inputs)
        self.assertNotIn("positive", all_inputs)
        self.assertNotIn("conditioning", all_inputs)
        self.assertEqual(detect_mod.DEFAULT_DETECTOR, "2.5g_bnkps.onnx")
        det_tooltip = spec["required"]["detector"][1]["tooltip"]
        self.assertIn(detect_mod.DEFAULT_DETECTOR_DOWNLOAD_URL, det_tooltip)
        self.assertIn("ComfyUI/models/facedetection/", det_tooltip)
        self.assertIn(detect_mod.DEFAULT_DETECTOR_DOWNLOAD_URL, detect_mod.QuantFuncFaceDetect.DESCRIPTION)
        self.assertIn("ComfyUI/models/facedetection/", detect_mod.QuantFuncFaceDetect.DESCRIPTION)
        self.assertEqual(spec["optional"]["max_face_ratio"][1]["default"], 1.0)
        self.assertEqual(spec["optional"]["max_faces"][1]["min"], 1)
        self.assertEqual(spec["optional"]["max_faces"][1]["max"], 16)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "facedetection"
            root.mkdir()
            outside = Path(tmp) / "outside_secret.onnx"
            outside.write_bytes(b"SECRET_OUTSIDE")

            for fn in (
                "face_yolov8m.pt",
                "face_detection_yunet_2023mar.onnx",
                "det_2.5g.onnx",
                "2.5g_bnkps.onnx",
                "scrfd_2.5g_bnkps.onnx",
                "yolov11n_face.onnx",
            ):
                (root / fn).write_bytes(b"FAKE_WEIGHT_DATA")

            choices = detect_mod.detector_choices(search_roots=[str(root)])
            self.assertEqual(choices[0], "2.5g_bnkps.onnx")
            self.assertEqual(choices[1], "det_2.5g.onnx")
            self.assertEqual(choices[2], "scrfd_2.5g_bnkps.onnx")
            self.assertEqual(choices[-1], "face_yolov8m.pt")
            self.assertTrue(all(c.endswith(".onnx") for c in choices[:-1]))

            # Backend routing checks
            self.assertEqual(detect_mod._classify_onnx_backend("2.5g_bnkps.onnx", [], 9), "onnx_scrfd")
            self.assertEqual(detect_mod._classify_onnx_backend("det_2.5g.onnx", [], 9), "onnx_scrfd")
            self.assertEqual(detect_mod._classify_onnx_backend("scrfd_10g_bnkps.onnx", [], 9), "onnx_scrfd")
            self.assertEqual(detect_mod._classify_onnx_backend("face_detection_yunet_2023mar.onnx", [], 12), "onnx_yunet")
            self.assertEqual(detect_mod._classify_onnx_backend("yolov11n_face.onnx", [], 1), "onnx_yolo")

            # Security path guards: traversal, absolute, drive, UNC, NUL, bad ext
            for bad_name in (
                "",
                " 2.5g_bnkps.onnx ",
                "/etc/passwd.onnx",
                "C:\\models\\2.5g_bnkps.onnx",
                "\\\\server\\share\\2.5g_bnkps.onnx",
                "../outside_secret.onnx",
                "sub/../2.5g_bnkps.onnx",
                "bad\x00.onnx",
                "model.bin",
                ".onnx",
            ):
                with self.subTest(bad_name=bad_name):
                    with self.assertRaises(ValueError):
                        detect_mod.resolve_detector_path(bad_name, search_roots=[str(root)])

            # Escaping symlink rejected
            esc_link = root / "escape.onnx"
            esc_link.symlink_to(outside)
            with self.assertRaises(ValueError):
                detect_mod.resolve_detector_path("escape.onnx", search_roots=[str(root)])

            # Broken symlink rejected
            broken_link = root / "broken.onnx"
            broken_link.symlink_to(Path(tmp) / "does_not_exist.onnx")
            with self.assertRaises(ValueError):
                detect_mod.resolve_detector_path("broken.onnx", search_roots=[str(root)])

            # Oversized (> 512 MiB) & empty (0 byte) ONNX rejected
            empty_onnx = root / "empty.onnx"
            empty_onnx.write_bytes(b"")
            with self.assertRaises(ValueError):
                detect_mod.resolve_detector_path("empty.onnx", search_roots=[str(root)])

            big_stat = SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=512 * 1024 * 1024 + 1)
            with mock.patch("os.stat", return_value=big_stat):
                with self.assertRaises(ValueError):
                    detect_mod.resolve_detector_path("2.5g_bnkps.onnx", search_roots=[str(root)])

            # Missing weight fails closed with zero network downloads and clear download instructions
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not download")):
                with self.assertRaises(FileNotFoundError) as missing_ctx:
                    detect_mod.resolve_detector_path("missing_detector.onnx", search_roots=[str(root)])
                self.assertIn(detect_mod.DEFAULT_DETECTOR_DOWNLOAD_URL, str(missing_ctx.exception))
                self.assertIn("ComfyUI/models/facedetection/", str(missing_ctx.exception))

        # 1) SCRFD-2.5G 9-output decoding (even when output tensor ordering is shuffled)
        in_h, in_w = 64, 64
        scrfd_outs = []
        for s in (8, 16, 32):
            n = (in_h // s) * (in_w // s) * 2
            sc = np.zeros((n, 1), dtype=np.float32)
            bb = np.ones((n, 4), dtype=np.float32)
            kp = np.zeros((n, 10), dtype=np.float32)
            if s == 8:
                # Grid cell (row=4, col=4) -> anchor center (32, 32)
                idx = (4 * (in_w // s) + 4) * 2
                sc[idx, 0] = 0.92
                bb[idx] = [1.5, 1.5, 1.5, 1.5]
                kp[idx] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.0, -0.4, 0.5, 0.4, 0.5]
            scrfd_outs.extend([kp, sc, bb])  # intentionally shuffled per stride
        scrfd_dets = detect_mod._decode_scrfd_outputs(
            scrfd_outs, input_hw=(in_h, in_w), scale=1.0, frame_index=0, conf_thresh=0.5
        )
        self.assertEqual(len(scrfd_dets), 1)
        self.assertIsNotNone(scrfd_dets[0]["kpts"])
        self.assertAlmostEqual(scrfd_dets[0]["x0"], 20.0, delta=1e-4)
        self.assertAlmostEqual(scrfd_dets[0]["x1"], 44.0, delta=1e-4)

        # 2) YuNet 12-output decoding + [M, 15] compact table decoding
        yn_cls, yn_obj, yn_box, yn_kps = [], [], [], []
        for s in (8, 16, 32):
            n = (in_h // s) * (in_w // s)
            c = np.zeros((1, n, 1), dtype=np.float32)
            o = np.zeros((1, n, 1), dtype=np.float32)
            b = np.zeros((1, n, 4), dtype=np.float32)
            k = np.zeros((1, n, 10), dtype=np.float32)
            if s == 16:
                idx = 2 * (in_w // s) + 2
                c[0, idx, 0] = 0.9
                o[0, idx, 0] = 0.9
                b[0, idx] = [0.0, 0.0, 0.5, 0.5]
                k[0, idx] = [-0.2, -0.2, 0.2, -0.2, 0.0, 0.0, -0.2, 0.2, 0.2, 0.2]
            yn_cls.append(c)
            yn_obj.append(o)
            yn_box.append(b)
            yn_kps.append(k)
        yunet_dets = detect_mod._decode_yunet_outputs(
            yn_cls + yn_obj + yn_box + yn_kps, input_hw=(in_h, in_w), scale=1.0, frame_index=1, conf_thresh=0.5
        )
        self.assertEqual(len(yunet_dets), 1)
        self.assertIsNotNone(yunet_dets[0]["kpts"])

        yn_table = np.array([[10, 12, 30, 32, 18, 22, 32, 22, 25, 28, 20, 36, 30, 36, 0.88]], dtype=np.float32)
        yn_table_dets = detect_mod._decode_yunet_outputs(
            [yn_table], input_hw=(64, 64), scale=1.0, frame_index=2, conf_thresh=0.5
        )
        self.assertEqual(len(yn_table_dets), 1)

        # 3) YOLOv11/v12-face ONNX decoding ([1, 15, N] with 5-pt landmarks)
        yolo_raw = np.zeros((1, 15, 2), dtype=np.float32)
        yolo_raw[0, :, 0] = [32, 32, 24, 24, 0.91, 26, 28, 38, 28, 32, 33, 28, 38, 36, 38]
        yolo_dets = detect_mod._decode_yolo_face_outputs(
            [yolo_raw], scale=1.0, frame_index=3, conf_thresh=0.5
        )
        self.assertEqual(len(yolo_dets), 1)
        self.assertIsNotNone(yolo_dets[0]["kpts"])
        self.assertNotIn("ultralytics", sys.modules)

        # 4) Legacy .pt path lazy-imports ultralytics ONLY when explicitly selected and offloads to CPU
        cpu_calls = [0]

        class _FakeYOLO:
            def __init__(self, path):
                self.path = path
                self.model = SimpleNamespace(to=lambda dev: cpu_calls.__setitem__(0, cpu_calls[0] + (1 if dev == "cpu" else 0)))

            def predict(self, batch, conf=0.35, verbose=False):
                out = []
                for _ in batch:
                    boxes_obj = SimpleNamespace(
                        xyxy=torch.tensor([[10.0, 12.0, 42.0, 44.0]], dtype=torch.float32),
                        conf=torch.tensor([0.87], dtype=torch.float32),
                        __len__=lambda self=None: 1,
                    )
                    out.append(SimpleNamespace(boxes=boxes_obj, keypoints=None))
                return out

        fake_ultra = SimpleNamespace(YOLO=_FakeYOLO)
        with tempfile.TemporaryDirectory() as tmp2:
            pt_file = Path(tmp2) / "face_yolov8m.pt"
            pt_file.write_bytes(b"FAKE_PT")
            with mock.patch.dict(sys.modules, {"ultralytics": fake_ultra}):
                pt_dets, has_k = detect_mod._run_ultralytics_pt_on_frames(
                    str(pt_file), np.zeros((2, 64, 64, 3), dtype=np.float32), [0, 1], 0.35
                )
        self.assertEqual(len(pt_dets), 2)
        self.assertFalse(has_k)
        self.assertEqual(cpu_calls[0], 1)
        detect_mod.clear_detector_cache()
        self.assertEqual(len(detect_mod._DETECTOR_CACHE), 0)

        # Malformed ONNX outputs rejected fail-closed
        with self.assertRaises(ValueError):
            detect_mod._decode_yolo_face_outputs([np.zeros((1, 7, 7), dtype=np.float32)], scale=1.0, frame_index=0, conf_thresh=0.5)
        bad_nan = yolo_raw.copy()
        bad_nan[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            detect_mod._decode_yolo_face_outputs([bad_nan], scale=1.0, frame_index=0, conf_thresh=0.5)

    # C05
    def test_strided_detect_area_priority_and_align(self):
        fake_lib = _make_fake_57_lib()
        seen_indices = []

        def _fake_onnx_run(entry, frames_rgb, sample_indices, confidence):
            seen_indices.extend(sample_indices)
            dets = []
            for fi in sample_indices:
                # Small face (40x40 = 1600) listed BEFORE large face (100x100 = 10000)
                dets.append({
                    "x0": 10.0, "y0": 10.0, "x1": 50.0, "y1": 50.0,
                    "confidence": 0.9, "frame_index": fi,
                    "kpts": np.array([22, 24, 38, 24, 30, 32, 24, 40, 36, 40], dtype=np.float32),
                })
                dets.append({
                    "x0": 120.0, "y0": 20.0, "x1": 220.0, "y1": 120.0,
                    "confidence": 0.95, "frame_index": fi,
                    "kpts": np.array([150, 50, 190, 70, 170, 80, 155, 100, 185, 110], dtype=np.float32),
                })
            return dets, True

        images = torch.full((16, 256, 256, 3), 0.4, dtype=torch.float32)
        node = detect_mod.QuantFuncFaceDetect()
        with (
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("mock_root/2.5g_bnkps.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value={"backend": "onnx_scrfd"}),
            mock.patch.object(detect_mod, "_run_onnx_on_frames", side_effect=_fake_onnx_run),
        ):
            (track,) = node.detect(
                images, detector="2.5g_bnkps.onnx", max_faces=2, detect_stride=4, align_face=True
            )

        self.assertEqual(seen_indices, [0, 4, 8, 12, 15])
        self.assertEqual(track["num_tracks"], 2)
        self.assertEqual(track["track_areas"], [10000.0, 1600.0])
        self.assertIsNotNone(track["roll_angles"])
        self.assertGreater(abs(float(track["roll_angles"][0, 0])), 0.1)
        call = fake_lib._state["plan_calls"][0]
        self.assertEqual(call["max_regions"], 2)
        self.assertEqual(call["max_region_ratio"], 1.0)
        self.assertEqual(call["flags"], 1)


class TestCrossModelAdaptersAndIsolation(unittest.TestCase):
    # C03
    def test_cross_model_adapters_all_families_and_generic(self):
        # (a) MiniMax-H3: downscale_index_formula=(4,16,16), audio bypass, cfg=3.0 image-refs mirror without tag clobber
        class QFH3Model:
            _TAG = "H3"
            _ENGINE_IGNORED_COND_KEYS = ("denoise_mask", "concat_mask")

        h3_patcher = _FakeModelPatcher(QFH3Model())
        h3_vae = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones((1, 24, 2, 16, 16), dtype=torch.float32),
            decode=lambda z: torch.full((5, 256, 256, 3), 0.5, dtype=torch.float32),
        )
        h3_adapter = refine_mod.select_refine_adapter(h3_patcher, h3_vae, num_frames=5)
        self.assertIsInstance(h3_adapter, refine_mod.MiniMaxH3RefineAdapter)

        pos_tags = torch.ones((1, 12), dtype=torch.long)
        neg_tags = torch.zeros((1, 5), dtype=torch.long)
        img_ref = {"kind": "image", "latent": torch.zeros(1, 24, 1, 8, 8)}
        vid_ref = {"kind": "video", "latent": torch.zeros(1, 24, 2, 8, 8)}
        aud_ref = {"kind": "audio", "audio_latent": torch.zeros(1, 32, 2, 10)}
        h3_pos = [[torch.zeros(1, 12, 8), {
            "minimax_refs": [img_ref, vid_ref, aud_ref],
            "minimax_keyframes": [{"latent": torch.zeros(1, 24, 1, 8, 8)}],
            "minimax_token_tags": pos_tags,
            "denoise_mask": torch.ones(1, 1, 2, 8, 8),
        }]]
        h3_neg = [[torch.zeros(1, 5, 8), {"minimax_token_tags": neg_tags}]]

        pos_out, neg_out = h3_adapter.adapt_conditioning(h3_patcher, h3_pos, h3_neg, cfg=3.0)
        self.assertNotIn("minimax_keyframes", pos_out[0][1])
        self.assertNotIn("denoise_mask", pos_out[0][1])
        self.assertEqual(len(pos_out[0][1]["minimax_refs"]), 1)
        self.assertEqual(pos_out[0][1]["minimax_refs"][0]["kind"], "image")
        # Negative mirrors image refs (same vis_sig) while keeping its own unequal-length tags!
        self.assertEqual(len(neg_out[0][1]["minimax_refs"]), 1)
        self.assertEqual(neg_out[0][1]["minimax_refs"][0]["kind"], "image")
        self.assertIs(neg_out[0][1]["minimax_token_tags"], neg_tags)
        self.assertEqual(int(neg_out[0][1]["minimax_token_tags"].shape[1]), 5)

        h3_sample_seen = []
        def _fake_h3_sample(wm, lat_in, pc, nc, **kw):
            h3_sample_seen.append(lat_in)
            return lat_in

        dec_h3 = h3_adapter.refine_crop_sequence(
            h3_patcher, h3_vae, torch.zeros(5, 256, 256, 3), h3_pos, h3_neg,
            num_frames=5, steps=2, denoise=0.3, cfg=3.0, seed=7, sample_fn=_fake_h3_sample,
        )
        self.assertTrue(getattr(h3_sample_seen[0], "is_nested", False))
        self.assertEqual(len(h3_sample_seen[0].unbind()), 2)
        self.assertEqual(tuple(dec_h3.shape), (5, 256, 256, 3))

        # (b) Wan 2.2 three variants: A14B I2V 36ch, TI2V-5B 48ch, A14B T2V 16ch
        mean_5d = torch.linspace(-0.7, 0.9, 16, dtype=torch.float32).view(1, 16, 1, 1, 1)
        std_5d = torch.linspace(0.5, 2.0, 16, dtype=torch.float32).view(1, 16, 1, 1, 1)

        class _WanLatentFormat:
            def process_in(self, z):
                return (z - mean_5d) / std_5d

            def process_out(self, z):
                return z * std_5d + mean_5d

        wan_close_calls = [0]

        class QFWan22A14BModel:
            _TAG = "wan"
            _ENGINE_IGNORED_COND_KEYS = ("clip_vision_output", "reference_latents")

            def __init__(self, in_ch, lat_ch):
                self._in_channels = in_ch
                self._latent_channels = lat_ch
                self._wan_variant = "a14b_i2v" if in_ch > lat_ch else "a14b_t2v"
                self.latent_format = _WanLatentFormat()

            def process_latent_out(self, z):
                wan_close_calls[0] += 1
                return self.latent_format.process_out(z)

        wan_i2v = _FakeModelPatcher(QFWan22A14BModel(36, 16))
        wan_adapter = refine_mod.select_refine_adapter(wan_i2v, SimpleNamespace(downscale_index_formula=(4, 8, 8)), 5)
        self.assertIsInstance(wan_adapter, refine_mod.Wan22RefineAdapter)

        first_crop_enc = torch.full((1, 16, 1, 8, 8), 2.5, dtype=torch.float32)
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: first_crop_enc if int(x.shape[0]) == 1 else torch.ones((1, 16, 3, 8, 8)),
        )
        wan_pos = [[torch.zeros(1, 4, 8), {"clip_vision_output": "bad", "reference_latents": ["bad"]}]]
        wan_neg = [[torch.zeros(1, 4, 8), {}]]
        crops_5 = torch.zeros(5, 64, 64, 3)
        lat_5 = torch.ones(1, 16, 3, 8, 8)
        wp, wn = wan_adapter.adapt_conditioning(
            wan_i2v, wan_pos, wan_neg, cfg=2.0, vae=wan_vae, crops_tensor=crops_5, latent=lat_5
        )
        self.assertEqual(wan_close_calls[0], 0, "must use latent_format.process_out, not inner.process_latent_out")
        for branch in (wp, wn):
            self.assertNotIn("clip_vision_output", branch[0][1])
            self.assertNotIn("reference_latents", branch[0][1])
            cli = branch[0][1]["concat_latent_image"]
            cmask = branch[0][1]["concat_mask"]
            self.assertTrue(torch.equal(cli[:, :, :1], first_crop_enc))
            self.assertTrue(bool((cmask[:, :, :1] == 0.0).all()))
            self.assertTrue(bool((cmask[:, :, 1:] == 1.0).all()))
            # Neutral tail mapped back through process_in must equal 0.0 (< 1e-5), NOT -mean/std drift!
            tail_model_in = wan_i2v.model.latent_format.process_in(cli[:, :, 1:])
            self.assertLess(float(tail_model_in.abs().max().item()), 1e-5)
            # Negative control: raw zeros mapped through process_in drift by |mean/std| > 0.3
            raw_zero_drift = wan_i2v.model.latent_format.process_in(torch.zeros_like(cli[:, :, 1:]))
            self.assertGreater(float(raw_zero_drift.abs().max().item()), 0.3)

        # Wan TI2V-5B 48ch strips denoise_mask & reference_latents
        class QFWan22TI2VModel:
            _TAG = "wan"
            _in_channels = 48
            _latent_channels = 48
            _wan_variant = "ti2v_5b"
            _ENGINE_IGNORED_COND_KEYS = ("reference_latents",)

        ti2v_patcher = _FakeModelPatcher(QFWan22TI2VModel())
        tp, _ = wan_adapter.adapt_conditioning(
            ti2v_patcher,
            [[torch.zeros(1, 4, 8), {"denoise_mask": torch.zeros(1, 1, 2, 8, 8), "reference_latents": ["x"], "concat_latent_image": "x"}]],
            None,
            cfg=1.0,
            latent=torch.ones(1, 48, 2, 8, 8),
        )
        self.assertNotIn("denoise_mask", tp[0][1])
        self.assertNotIn("reference_latents", tp[0][1])
        self.assertNotIn("concat_latent_image", tp[0][1])

        # Wan A14B T2V 16ch strips concat keys
        t2v_patcher = _FakeModelPatcher(QFWan22A14BModel(16, 16))
        t2vp, _ = wan_adapter.adapt_conditioning(
            t2v_patcher,
            [[torch.zeros(1, 4, 8), {"concat_latent_image": "x", "concat_mask": "y"}]],
            None,
            cfg=1.0,
            latent=torch.ones(1, 16, 2, 8, 8),
        )
        self.assertNotIn("concat_latent_image", t2vp[0][1])
        self.assertNotIn("concat_mask", t2vp[0][1])

        # (c) LTX-2.5 (QFLTXModel + QFLTXAVModel)
        class QFLTXModel:
            _TAG = "LTX"
            _ENGINE_IGNORED_COND_KEYS = ("keyframe_idxs", "guide_attention_entries", "generated_keyframes")

        class QFLTXAVModel(QFLTXModel):
            _TAG = "LTX-AV"

        ltx_vae = SimpleNamespace(
            downscale_index_formula=(8, 32, 32),
            encode=lambda x: torch.ones((1, 128, 2, 8, 8)),
            decode=lambda z: torch.full((9, 256, 256, 3), 0.5),
        )
        ltx_cond = [[torch.zeros(1, 4, 8), {
            "frame_rate": 24.0,
            "unprocessed_ltxav_embeds": True,
            "keyframe_idxs": [0],
            "guide_attention_entries": ["g"],
            "denoise_mask": torch.ones(1, 1, 2, 8, 8),
            "ref_audio": {"tokens": torch.zeros(1, 2, 128)},
        }]]
        ltx_av = _FakeModelPatcher(QFLTXAVModel())
        ltx_adapter = refine_mod.select_refine_adapter(ltx_av, ltx_vae, num_frames=9)
        self.assertIsInstance(ltx_adapter, refine_mod.LTX25RefineAdapter)
        lp, _ = ltx_adapter.adapt_conditioning(ltx_av, ltx_cond, None, cfg=1.0)
        self.assertEqual(lp[0][1].get("frame_rate"), 24.0)
        self.assertTrue(lp[0][1].get("unprocessed_ltxav_embeds"))
        for dropped in ("keyframe_idxs", "guide_attention_entries", "denoise_mask", "ref_audio"):
            self.assertNotIn(dropped, lp[0][1])
        ltx_seen = []
        ltx_adapter.refine_crop_sequence(
            ltx_av, ltx_vae, torch.zeros(9, 256, 256, 3), ltx_cond, None,
            num_frames=9, steps=1, denoise=0.2, cfg=1.0, seed=1,
            sample_fn=lambda wm, lat, pc, nc, **kw: (ltx_seen.append(lat) or lat),
        )
        self.assertTrue(getattr(ltx_seen[0], "is_nested", False))

        # (d) All 9 2D Image models
        # d1) FLUX.2 / FIBO 2.0 / Z-Image strip pooled_output via _ENGINE_IGNORED_COND_KEYS
        for cls_name, tag in (("QFFlux2Model", "flux2"), ("QFFibo2Model", "fibo2"), ("QFZImageModel", "zimage")):
            m_cls = type(cls_name, (), {"_TAG": tag, "_ENGINE_IGNORED_COND_KEYS": ("pooled_output",)})
            mp = _FakeModelPatcher(m_cls())
            ad = refine_mod.select_refine_adapter(mp, SimpleNamespace(latent_dim=2, spacial_compression_encode=lambda: 8), 1)
            self.assertIsInstance(ad, refine_mod.Image2DRefineAdapter)
            p_out, _ = ad.adapt_conditioning(mp, [[torch.zeros(1, 4, 8), {"pooled_output": "x", "keep": 1}]], None, cfg=1.0)
            self.assertNotIn("pooled_output", p_out[0][1])
            self.assertEqual(p_out[0][1]["keep"], 1)

        # d2) FLUX.3 strips guidance & reference_latents_method; anchor_crop=None strips old refs, anchor_crop!=None injects 4D
        f3_cls = type("QFFlux3Model", (), {"_TAG": "flux3", "_ENGINE_IGNORED_COND_KEYS": ("noise_concat",)})
        f3_mp = _FakeModelPatcher(f3_cls())
        f3_vae = SimpleNamespace(latent_dim=2, encode=lambda x: torch.ones((1, 16, 1, 8, 8), dtype=torch.float32))
        f3_ad = refine_mod.select_refine_adapter(f3_mp, f3_vae, 1)
        f3_p, _ = f3_ad.adapt_conditioning(
            f3_mp,
            [[torch.zeros(1, 4, 8), {"guidance": 3.5, "reference_latents_method": "index", "reference_latents": ["r"]}]],
            None,
            cfg=1.0,
            vae=f3_vae,
            anchor_crop=None,
        )
        self.assertNotIn("guidance", f3_p[0][1])
        self.assertNotIn("reference_latents_method", f3_p[0][1])
        self.assertNotIn("reference_latents", f3_p[0][1])
        f3_p_anc, _ = f3_ad.adapt_conditioning(
            f3_mp,
            [[torch.zeros(1, 4, 8), {"guidance": 3.5, "reference_latents_method": "index", "reference_latents": ["old"]}]],
            None,
            cfg=1.0,
            vae=f3_vae,
            anchor_crop=np.full((64, 64, 3), 0.5, dtype=np.float32),
        )
        self.assertNotIn("guidance", f3_p_anc[0][1])
        self.assertNotIn("reference_latents_method", f3_p_anc[0][1])
        self.assertEqual(len(f3_p_anc[0][1]["reference_latents"]), 1)
        self.assertEqual(tuple(f3_p_anc[0][1]["reference_latents"][0].shape), (1, 16, 8, 8))

        # d3) Qwen-Image preserves additional_t_cond & resolves bias/mask exclusivity; Ideogram 4.6 preserves attention_mask
        qi_cls = type("QFQwenImageModel", (), {"_TAG": "qwen_image", "_ENGINE_IGNORED_COND_KEYS": ()})
        qi_mp = _FakeModelPatcher(qi_cls())
        qi_ad = refine_mod.select_refine_adapter(qi_mp, SimpleNamespace(latent_dim=2), 1)
        qi_p, _ = qi_ad.adapt_conditioning(
            qi_mp,
            [[torch.zeros(1, 4, 8), {"additional_t_cond": 1, "context_attention_bias": "b", "attention_mask": "m"}]],
            None,
            cfg=1.0,
        )
        self.assertEqual(qi_p[0][1]["additional_t_cond"], 1)
        self.assertEqual(qi_p[0][1]["context_attention_bias"], "b")
        self.assertNotIn("attention_mask", qi_p[0][1])

        id_cls = type("QFIdeogram46Model", (), {"_TAG": "ideogram46", "_ENGINE_IGNORED_COND_KEYS": ("reference_latents_method",)})
        id_mp = _FakeModelPatcher(id_cls())
        id_ad = refine_mod.select_refine_adapter(id_mp, SimpleNamespace(latent_dim=2), 1)
        id_p, _ = id_ad.adapt_conditioning(
            id_mp, [[torch.zeros(1, 4, 8), {"attention_mask": "m", "reference_latents_method": "x"}]], None, cfg=1.0
        )
        self.assertEqual(id_p[0][1]["attention_mask"], "m")
        self.assertNotIn("reference_latents_method", id_p[0][1])

        # d4) QFH3ImageModel: N=3 strictly B=1 frame-serial + cfg=2.0 mirrors minimax_refs to negative
        class QFH3ImageModel:
            _TAG = "minimax_h3_image"
            _ENGINE_IGNORED_COND_KEYS = ("minimax_keyframes",)

            def check_ref_count(self, bound_count, cond_meta):
                now_refs = len(cond_meta.get("minimax_refs") or [])
                if now_refs != bound_count:
                    raise RuntimeError(f"now_refs={now_refs} != bound={bound_count}")

        h3i_inner = QFH3ImageModel()
        h3i_mp = _FakeModelPatcher(h3i_inner)
        h3i_ad = refine_mod.select_refine_adapter(h3i_mp, SimpleNamespace(latent_dim=2, spacial_compression_encode=lambda: 16), 3)
        self.assertIsInstance(h3i_ad, refine_mod.Image2DRefineAdapter)
        h3i_ref = {"kind": "image", "latent": torch.zeros(1, 24, 1, 8, 8)}
        h3i_pos = [[torch.zeros(1, 8, 8), {"minimax_refs": [h3i_ref], "minimax_token_tags": pos_tags}]]
        h3i_neg = [[torch.zeros(1, 4, 8), {"minimax_token_tags": neg_tags}]]
        # Negative control: unmirrored negative crashes QFH3ImageModel._bound_ref_count check
        with self.assertRaises(RuntimeError):
            h3i_inner.check_ref_count(1, h3i_neg[0][1])

        h3i_p, h3i_n = h3i_ad.adapt_conditioning(h3i_mp, h3i_pos, h3i_neg, cfg=2.0)
        self.assertEqual(len(h3i_n[0][1].get("minimax_refs") or []), len(h3i_p[0][1]["minimax_refs"]))
        h3i_inner.check_ref_count(len(h3i_p[0][1]["minimax_refs"]), h3i_n[0][1])
        self.assertIs(h3i_n[0][1]["minimax_token_tags"], neg_tags)

        b1_batches = []
        h3i_vae = SimpleNamespace(
            latent_dim=2,
            spacial_compression_encode=lambda: 16,
            encode=lambda x: (b1_batches.append(int(x.shape[0])) or torch.ones((int(x.shape[0]), 24, 1, 8, 8))),
            decode=lambda z: torch.full((int(z.shape[0]), 128, 128, 3), 0.5),
        )
        out_3f = h3i_ad.refine_crop_sequence(
            h3i_mp, h3i_vae, torch.zeros(3, 128, 128, 3), h3i_pos, h3i_neg,
            num_frames=3, steps=1, denoise=0.2, cfg=2.0, seed=5,
            sample_fn=lambda wm, lat, pc, nc, **kw: lat,
        )
        self.assertEqual(b1_batches, [1, 1, 1])
        self.assertEqual(tuple(out_3f.shape), (3, 128, 128, 3))

        # d5) QFMossImageModel edit injects crop concat_latent_image (non-zero!)
        moss_cls = type("QFMossImageModel", (), {
            "_TAG": "moss_image",
            "_in_channels": 64,
            "_latent_channels": 32,
            "_ENGINE_IGNORED_COND_KEYS": ("concat_mask",),
        })
        moss_mp = _FakeModelPatcher(moss_cls())
        moss_ad = refine_mod.select_refine_adapter(moss_mp, SimpleNamespace(latent_dim=2), 1)
        crop_lat = torch.full((1, 32, 8, 8), 1.25)
        moss_p, _ = moss_ad.adapt_conditioning(
            moss_mp, [[torch.zeros(1, 4, 8), {"context_attention_bias": "cb"}]], None, cfg=1.0, latent=crop_lat
        )
        self.assertEqual(moss_p[0][1]["context_attention_bias"], "cb")
        self.assertIs(moss_p[0][1]["concat_latent_image"], crop_lat)

        # d6) RGBA lossless alpha preservation end-to-end
        fake_lib = _make_fake_57_lib()
        rgba = torch.rand(2, 64, 64, 4, dtype=torch.float32)
        orig_alpha = rgba[..., 3:4].clone()
        track2 = _make_sample_track(num_frames=2, src_w=64, src_h=64)
        node = refine_mod.QuantFuncRegionRefine()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            (rgba_out,) = node.refine(
                rgba, track2, h3i_mp, h3i_vae, h3i_pos, steps=1, denoise=0.2, canvas_size=256
            )
        self.assertEqual(tuple(rgba_out.shape), (2, 64, 64, 4))
        self.assertTrue(torch.equal(rgba_out[..., 3:4], orig_alpha))

        # (e) Unregistered GenericVideoOrImageAdapter fallback (never accesses forbidden VAE attrs)
        class _StrictComfyVAE:
            latent_dim = 2

            def spacial_compression_encode(self):
                return 8

            @property
            def spatial_downscale_ratio(self):
                raise AssertionError("must NEVER access non-existent vae.spatial_downscale_ratio")

            def temporal_compression_decode(self):
                raise AssertionError("must NEVER call rounded vae.temporal_compression_decode()")

        gen_mp = _FakeModelPatcher(SimpleNamespace())
        gen_vae = _StrictComfyVAE()
        gen_ad = refine_mod.select_refine_adapter(gen_mp, gen_vae, num_frames=1)
        self.assertIsInstance(gen_ad, refine_mod.GenericVideoOrImageAdapter)
        self.assertEqual(refine_mod.probe_vae_compression(gen_vae, gen_mp), (1, 8))
        ch, cw, pad = gen_ad.align_geometry(gen_mp, gen_vae, 512, 1)
        self.assertEqual((ch, cw, pad), (512, 512, 1))

    # C04
    def test_legacy_53_symbol_engine_fail_closed(self):
        lib53, qfe = _make_legacy_53_lib()
        bound = qfe._bind(lib53)
        self.assertIs(bound, lib53)
        if hasattr(qfe, "has_native_enhance_api"):
            self.assertFalse(qfe.has_native_enhance_api(lib53))

        with mock.patch.object(detect_mod, "_import_qf_modules", return_value=(None, SimpleNamespace(load_lib=lambda: lib53))):
            with self.assertRaises(RuntimeError) as ctx_d:
                detect_mod.QuantFuncFaceDetect().detect(torch.zeros(2, 64, 64, 3))
        self.assertIn("update.py --engine-only", str(ctx_d.exception))

        track = _make_sample_track(num_frames=2, src_w=64, src_h=64)
        with mock.patch.object(refine_mod, "_import_qf_modules", return_value=(None, SimpleNamespace(load_lib=lambda: lib53), REAL_SOL_MOD)):
            with self.assertRaises(RuntimeError) as ctx_r:
                refine_mod.QuantFuncRegionRefine().refine(
                    torch.zeros(2, 64, 64, 3), track, _FakeModelPatcher(SimpleNamespace()), SimpleNamespace(),
                    [[torch.zeros(1, 2, 4), {}]],
                )
        self.assertIn("update.py --engine-only", str(ctx_r.exception))

    # C06
    def test_temporary_dense_nine_fields_and_cond_select_isolation(self):
        sentinel_a = object()
        sentinel_b = object()
        sentinel_c = object()

        class _FakeInner:
            def __init__(self):
                self._sol_options = REAL_SOL_MOD.Options(profile="fast")
                self._attn_backend = "i4xi8"
                self._video_enhance = False
                self._step_cache = 0.25
                self._block_cache = 0.08
                self._loader_refs_speedup = True
                self._cond_select_options = sentinel_a
                self._active_cond_select_options = sentinel_b
                self._has_active_cond_select = True

            def _effective_cat_ratio(self, quality_enhance):
                return 1.0 if quality_enhance else 0.85

        inner = _FakeInner()
        mp = _FakeModelPatcher(inner, {"transformer_options": {"qf_cond_select": sentinel_c, "keep_me": 42}})

        # Normal exit
        with refine_mod._temporary_dense_model(mp) as wm:
            self.assertNotIn("qf_cond_select", wm.model_options["transformer_options"])
            self.assertEqual(wm.model_options["transformer_options"]["keep_me"], 42)
            # Caller model_options untouched
            self.assertIs(mp.model_options["transformer_options"]["qf_cond_select"], sentinel_c)
            self.assertEqual(wm.model._sol_options.profile, "off")
            self.assertEqual(wm.model._attn_backend, "int8")
            self.assertTrue(wm.model._video_enhance)
            self.assertEqual(wm.model._effective_cat_ratio(wm.model._video_enhance), 1.0)
            self.assertEqual(wm.model._step_cache, 0.0)
            self.assertEqual(wm.model._block_cache, 0.0)
            self.assertFalse(wm.model._loader_refs_speedup)
            self.assertIsNone(wm.model._cond_select_options)
            self.assertIsNone(wm.model._active_cond_select_options)
            self.assertFalse(wm.model._has_active_cond_select)

        self.assertEqual(inner._sol_options.profile, "fast")
        self.assertEqual(inner._attn_backend, "i4xi8")
        self.assertFalse(inner._video_enhance)
        self.assertEqual(inner._step_cache, 0.25)
        self.assertEqual(inner._block_cache, 0.08)
        self.assertTrue(inner._loader_refs_speedup)
        self.assertIs(inner._cond_select_options, sentinel_a)
        self.assertIs(inner._active_cond_select_options, sentinel_b)
        self.assertTrue(inner._has_active_cond_select)
        self.assertIs(mp.model_options["transformer_options"]["qf_cond_select"], sentinel_c)

        # None and missing _attn_backend also force int8 inside context and restore cleanly
        inner_none = SimpleNamespace(_attn_backend=None)
        mp_none = _FakeModelPatcher(inner_none)
        with refine_mod._temporary_dense_model(mp_none) as wm_n:
            self.assertEqual(wm_n.model._attn_backend, "int8")
        self.assertIsNone(inner_none._attn_backend)

        inner_absent = SimpleNamespace()
        mp_absent = _FakeModelPatcher(inner_absent)
        with refine_mod._temporary_dense_model(mp_absent) as wm_a:
            self.assertEqual(wm_a.model._attn_backend, "int8")
        self.assertFalse(hasattr(inner_absent, "_attn_backend"))

        # Exception exit must also restore all 10 fields unconditionally
        with self.assertRaises(RuntimeError):
            with refine_mod._temporary_dense_model(mp) as _wm:
                raise RuntimeError("simulated sampling failure")

        self.assertEqual(inner._sol_options.profile, "fast")
        self.assertEqual(inner._attn_backend, "i4xi8")
        self.assertFalse(inner._video_enhance)
        self.assertEqual(inner._step_cache, 0.25)
        self.assertEqual(inner._block_cache, 0.08)
        self.assertTrue(inner._loader_refs_speedup)
        self.assertIs(inner._cond_select_options, sentinel_a)
        self.assertIs(inner._active_cond_select_options, sentinel_b)
        self.assertTrue(inner._has_active_cond_select)

    def test_temporary_dense_preserves_fp16_ideogram46_and_rolls_back_mid_setup_error(self):
        # 1) Explicit high-precision backends (fp16/bf16/fp32) must NEVER be downgraded to int8
        for hi_ab in ("fp16", "FP16", "bf16", "fp32"):
            h3_cls = type("QFH3Model", (), {"_TAG": "H3", "head_dim": 128})
            inner_hi = h3_cls()
            inner_hi._attn_backend = hi_ab
            mp_hi = _FakeModelPatcher(inner_hi)
            with refine_mod._temporary_dense_model(mp_hi) as wm_hi:
                self.assertEqual(wm_hi.model._attn_backend, hi_ab)
            self.assertEqual(inner_hi._attn_backend, hi_ab)

        # 2) int8-capable families (H3, Wan, Flux2) still upgrade auto/i4xi8/None to int8 and restore
        for cls_name, tag in (("QFH3Model", "H3"), ("QFWan22A14BModel", "wan"), ("QFFlux2Model", "flux2")):
            for low_ab in ("auto", "i4xi8", None):
                m_cls = type(
                    cls_name,
                    (),
                    {
                        "_TAG": tag,
                        "head_dim": 128,
                        "dial_opts": lambda self: {
                            "attention_backend": "i4xi8" if self._attn_backend in (None, "", "auto") else self._attn_backend
                        },
                    },
                )
                inner_lo = m_cls()
                inner_lo._attn_backend = low_ab
                mp_lo = _FakeModelPatcher(inner_lo)
                with refine_mod._temporary_dense_model(mp_lo) as wm_lo:
                    self.assertEqual(wm_lo.model._attn_backend, "int8")
                self.assertEqual(inner_lo._attn_backend, low_ab)

        # 3) Ideogram 4.6 (head_dim=256 / auto->fp16) must NEVER be forced to int8 (avoids CA_OPT_AB_D256)
        id46_cls = type(
            "QFIdeogram46Model",
            (),
            {
                "_TAG": "ideogram46",
                "dial_opts": lambda self: {
                    "attention_backend": "fp16"
                    if getattr(self, "_attn_backend", None) in (None, "", "auto")
                    else str(self._attn_backend)
                },
            },
        )
        for init_ab in ("auto", None, "fp16", "i4xi8"):
            inner_id = id46_cls()
            inner_id._attn_backend = init_ab
            mp_id = _FakeModelPatcher(inner_id)
            with refine_mod._temporary_dense_model(mp_id) as wm_id:
                self.assertEqual(wm_id.model._attn_backend, init_ab)
            self.assertEqual(inner_id._attn_backend, init_ab)

        inner_id_absent = id46_cls()
        mp_id_absent = _FakeModelPatcher(inner_id_absent)
        with refine_mod._temporary_dense_model(mp_id_absent) as wm_id_a:
            self.assertFalse(hasattr(wm_id_a.model, "_attn_backend"))
        self.assertFalse(hasattr(inner_id_absent, "_attn_backend"))

        # 4) Model-agnostic head_dim=256 and dial_opts auto->fp16 guards also block forced int8
        inner_d256 = SimpleNamespace(
            _attn_backend="auto",
            model_config=SimpleNamespace(unet_config={"attention_head_dim": 256}),
        )
        mp_d256 = _FakeModelPatcher(inner_d256)
        with refine_mod._temporary_dense_model(mp_d256) as wm_d256:
            self.assertEqual(wm_d256.model._attn_backend, "auto")
        self.assertEqual(inner_d256._attn_backend, "auto")

        class _AutoFp16Generic:
            def __init__(self):
                self._attn_backend = "auto"

            def dial_opts(self):
                return {"attention_backend": "fp16"}

        inner_auto_fp16 = _AutoFp16Generic()
        mp_auto_fp16 = _FakeModelPatcher(inner_auto_fp16)
        with refine_mod._temporary_dense_model(mp_auto_fp16) as wm_af:
            self.assertEqual(wm_af.model._attn_backend, "auto")
        self.assertEqual(inner_auto_fp16._attn_backend, "auto")

        # 5) Mid-setup setattr failure rolls back ALL earlier inner attrs AND same-patcher model_options
        sentinel_cs = object()

        class _ReadOnlyStepCacheInner:
            def __init__(self):
                self._sol_options = REAL_SOL_MOD.Options(profile="fast")
                self._attn_backend = "i4xi8"
                self._video_enhance = False

            @property
            def _step_cache(self):
                return 0.25

        inner_fail = _ReadOnlyStepCacheInner()
        same_mp = SimpleNamespace(
            model=inner_fail,
            model_options={"transformer_options": {"qf_cond_select": sentinel_cs, "keep": 7}},
        )
        with self.assertRaises(AttributeError):
            with refine_mod._temporary_dense_model(same_mp):
                self.fail("must raise before yielding")
        self.assertEqual(inner_fail._sol_options.profile, "fast")
        self.assertEqual(inner_fail._attn_backend, "i4xi8")
        self.assertFalse(inner_fail._video_enhance)
        self.assertIs(same_mp.model_options["transformer_options"]["qf_cond_select"], sentinel_cs)
        self.assertEqual(same_mp.model_options["transformer_options"]["keep"], 7)

    def test_probe_vae_compression_all_13_families_latent_format_floor(self):
        # All r_s >= 16 families must resolve >= 16 even if paired with a fallback 8x VAE wrapper
        fallback_8x_vae = SimpleNamespace(latent_dim=2, spacial_compression_encode=lambda: 8)
        high_rs_families = (
            ("QFH3Model", 16, 4),
            ("QFH3ImageModel", 16, 4),
            ("QFLTXModel", 32, 8),
            ("QFWan22TI2VModel", 16, 4),
            ("QFFlux2Model", 16, 1),
            ("QFFlux3Model", 16, 1),
            ("QFFibo2Model", 16, 1),
            ("QFMossImageModel", 16, 1),
            ("QFIdeogram46Model", 16, 1),
            ("QFQwenImage21Model", 16, 1),
        )
        for cls_name, exp_rs, exp_rt in high_rs_families:
            lf = SimpleNamespace(spacial_downscale_ratio=exp_rs, temporal_downscale_ratio=exp_rt)
            # Both direct inner.latent_format and inner.model_config.latent_format must be honored
            mp_direct = _FakeModelPatcher(type(cls_name, (), {"latent_format": lf})())
            mp_cfg = _FakeModelPatcher(type(cls_name, (), {"model_config": SimpleNamespace(latent_format=lf)})())
            _, rs_d = refine_mod.probe_vae_compression(fallback_8x_vae, mp_direct)
            _, rs_c = refine_mod.probe_vae_compression(fallback_8x_vae, mp_cfg)
            self.assertEqual(rs_d, exp_rs, f"{cls_name} direct latent_format failed")
            self.assertEqual(rs_c, exp_rs, f"{cls_name} model_config.latent_format failed")
            # Regular mid-shot 48-79px in "auto" AND explicit refine_mode="refine" preserve >= 384 (zero 512 bloat)
            canvas, _ = refine_mod._resolve_span_canvas_size(
                512, np.array([48.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
                adaptive_denoise=True, spatial_compression=rs_d,
            )
            self.assertEqual(canvas, 384, f"{cls_name} 48-79px refine must keep 384 canvas")
            canvas_sub_ref, _ = refine_mod._resolve_span_canvas_size(
                512, np.array([32.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
                adaptive_denoise=True, spatial_compression=rs_d, refine_mode="refine",
            )
            self.assertGreaterEqual(canvas_sub_ref, 384, f"{cls_name} explicit refine must not drop below 384")
            canvas_redraw, _ = refine_mod._resolve_span_canvas_size(
                384, np.array([32.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
                adaptive_denoise=True, spatial_compression=rs_d, refine_mode="auto",
            )
            self.assertGreaterEqual(canvas_redraw, 512, f"{cls_name} <48px auto must lift to >=512 redraw")

        # 8x families remain at r_s == 8 (48-79px adaptive floor 320, <48px auto lifts to >=512 redraw)
        for cls_name in ("QFWan22A14BModel", "QFQwenImageModel", "QFKrea2Model", "QFZImageModel"):
            lf8 = SimpleNamespace(spacial_downscale_ratio=8, temporal_downscale_ratio=1)
            mp8 = _FakeModelPatcher(type(cls_name, (), {"latent_format": lf8})())
            _, rs8 = refine_mod.probe_vae_compression(fallback_8x_vae, mp8)
            self.assertEqual(rs8, 8)
            canvas8, _ = refine_mod._resolve_span_canvas_size(
                512, np.array([48.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
                adaptive_denoise=True, spatial_compression=rs8,
            )
            self.assertEqual(canvas8, 320)
            canvas8_ref, _ = refine_mod._resolve_span_canvas_size(
                512, np.array([32.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
                adaptive_denoise=True, spatial_compression=rs8, refine_mode="refine",
            )
            self.assertEqual(canvas8_ref, 320)
            canvas8_redraw, _ = refine_mod._resolve_span_canvas_size(
                384, np.array([32.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
                adaptive_denoise=True, spatial_compression=rs8, refine_mode="auto",
            )
            self.assertEqual(canvas8_redraw, 512)

    # C07
    def test_zero_step_deshine_empty_track_pad_slice_and_bad_schema(self):
        fake_lib = _make_fake_57_lib()
        node = refine_mod.QuantFuncRegionRefine()
        images = torch.full((5, 64, 64, 3), 0.5, dtype=torch.float32)
        pos = [[torch.zeros(1, 2, 4), {}]]

        # 1) steps=0, de_shine=0.4 -> 0 VAE/DiT calls, ENABLE_DESHINE flag set
        vae_calls = [0]
        bad_vae = SimpleNamespace(encode=lambda x: (_ for _ in ()).throw(AssertionError("VAE must not run")))
        bad_model = _FakeModelPatcher(SimpleNamespace())
        track5 = _make_sample_track(num_frames=5, src_w=64, src_h=64)
        with mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib):
            (out_deshine,) = node.refine(
                images, track5, bad_model, bad_vae, pos, steps=0, de_shine=0.4, canvas_size=256
            )
        self.assertEqual(vae_calls[0], 0)
        self.assertEqual(tuple(out_deshine.shape), (5, 64, 64, 3))
        st_call = fake_lib._state["stitch_calls"][-1]
        self.assertTrue(bool(st_call["flags"] & (1 << 2)))
        self.assertAlmostEqual(st_call["de_shine_strength"], 0.4, places=5)
        self.assertTrue(st_call["inplace"])

        # 2) Empty track (num_tracks=0) -> zero-copy passthrough
        empty_track = _make_sample_track(num_frames=5, src_w=64, src_h=64, num_tracks=0)
        with mock.patch.object(refine_mod, "_require_enhance_lib", side_effect=AssertionError("must not call engine")):
            (out_empty,) = node.refine(images, empty_track, bad_model, bad_vae, pos)
        self.assertIs(out_empty, images)

        # 3) pad_to_frames > N (N=5, pad=9 -> VAE decodes 9 frames, stitch receives exact [:5] bytes)
        pad_vae = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones((1, 16, 3, 16, 16)),
            decode=lambda z: torch.full((9, 256, 256, 3), 0.6),
        )
        wan_t2v = _FakeModelPatcher(type("QFWan22A14BModel", (), {"_TAG": "wan", "_in_channels": 16, "_latent_channels": 16})())
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            node.refine(images, track5, wan_t2v, pad_vae, pos, steps=1, denoise=0.2, canvas_size=256)
        st_pad = fake_lib._state["stitch_calls"][-1]
        self.assertEqual(st_pad["num_frames"], 5)
        self.assertEqual(st_pad["refined_crops_bytes"], st_pad["expected_ref_bytes"])

        # 4) Bad schema / version (3) / frame mismatch / size mismatch / NaN boxes rejected
        bad_tracks = [
            "not_a_dict",
            dict(track5, schema_version=3),
            dict(track5, num_frames=4),
            dict(track5, src_size=(128, 64)),
            dict(track5, num_tracks=17),
            dict(track5, crop_boxes=np.full((1, 5, 4), float("nan"), dtype=np.float32)),
        ]
        for bt in bad_tracks:
            with self.assertRaises(ValueError):
                node.refine(images, bt, bad_model, bad_vae, pos)

    # C08
    def test_no_api_key_hidden_input(self):
        for cls in (detect_mod.QuantFuncFaceDetect, refine_mod.QuantFuncRegionRefine):
            self.assertFalse(cls.__name__.endswith("Loader"))
            spec = cls.INPUT_TYPES()
            for bucket in ("required", "optional", "hidden"):
                self.assertNotIn("api_key", spec.get(bucket, {}))


def _make_three_shot_video(frames_per_shot=15, h=64, w=64):
    """Build deterministic 3-shot RGB float32 tensor: warm sunlit -> outdoor wide -> equal-luma cool indoor."""
    n = frames_per_shot * 3
    vid = np.zeros((n, h, w, 3), dtype=np.float32)
    # Shot 0: warm sunlit (Y ~ 0.60)
    vid[:frames_per_shot, :, :, 0] = 0.85
    vid[:frames_per_shot, :, :, 1] = 0.55
    vid[:frames_per_shot, :, :, 2] = 0.20
    # Shot 1: outdoor wide split (Y ~ 0.58)
    s1 = slice(frames_per_shot, 2 * frames_per_shot)
    vid[s1, : h // 2, :, :] = np.array([0.65, 0.73, 0.48], dtype=np.float32)
    vid[s1, h // 2 :, :, :] = np.array([0.45, 0.53, 0.36], dtype=np.float32)
    # Shot 2: equal-luminance cool indoor (Y ~ 0.575, disjoint RGB histograms from Shot 1)
    s2 = slice(2 * frames_per_shot, 3 * frames_per_shot)
    vid[s2, :, :, 0] = 0.25
    vid[s2, :, :, 1] = 0.66
    vid[s2, :, :, 2] = 0.99
    return torch.from_numpy(vid)


def _make_person_portrait(size, person_id, *, sharp=True):
    """Build synthetic portrait [size, size, 3] with distinct hair, collar, face chroma, and gradients."""
    img = np.full((size, size, 3), 0.45, dtype=np.float32)
    r_h0, r_h1 = int(0.04 * size), int(0.34 * size)
    c_h0, c_h1 = int(0.15 * size), int(0.85 * size)
    r_f0, r_f1 = int(0.32 * size), int(0.74 * size)
    c_f0, c_f1 = int(0.24 * size), int(0.76 * size)
    r_c0, r_c1 = int(0.74 * size), size
    c_c0, c_c1 = int(0.10 * size), int(0.90 * size)
    if person_id == "A":
        img[r_h0:r_h1, c_h0:c_h1] = [0.18, 0.10, 0.06]  # dark brown hair
        img[r_f0:r_f1, c_f0:c_f1] = [0.78, 0.58, 0.48]  # warm face
        img[r_c0:r_c1, c_c0:c_c1] = [0.90, 0.12, 0.12]  # crimson collar
    else:
        img[r_h0:r_h1, c_h0:c_h1] = [0.92, 0.86, 0.22]  # golden blonde hair
        img[r_f0:r_f1, c_f0:c_f1] = [0.62, 0.65, 0.72]  # cool pale face
        img[r_c0:r_c1, c_c0:c_c1] = [0.08, 0.18, 0.90]  # cobalt blue collar
    if sharp:
        yy, xx = np.mgrid[0 : r_f1 - r_f0, 0 : c_f1 - c_f0]
        pat = (((yy // 2 + xx // 2) % 2).astype(np.float32) - 0.5) * 0.35
        if person_id == "A":
            pat = (((yy // 2) % 2).astype(np.float32) - 0.5) * 0.35
        else:
            pat = (((xx // 2) % 2).astype(np.float32) - 0.5) * 0.35
        img[r_f0:r_f1, c_f0:c_f1] = np.clip(img[r_f0:r_f1, c_f0:c_f1] + pat[..., None], 0.0, 1.0)
    return img


class TestFourPillarsConsistency(unittest.TestCase):
    # U02
    def test_shot_cut_detection_accuracy_flash_guard_and_disable_flag(self):
        spec = detect_mod.QuantFuncFaceDetect.INPUT_TYPES()
        self.assertIn("shot_cut_detect", spec["optional"])
        self.assertIs(spec["optional"]["shot_cut_detect"][1]["default"], True)
        self.assertEqual(len(spec["optional"]), 9)
        self.assertEqual(
            list(spec["optional"].keys()),
            [
                "max_faces",
                "detect_stride",
                "confidence",
                "crop_factor",
                "align_face",
                "min_face_px",
                "max_face_ratio",
                "shot_cut_detect",
                "parallel_config",
            ],
        )
        self.assertEqual(spec["optional"]["min_face_px"][1]["default"], 24)
        self.assertEqual(spec["optional"]["parallel_config"][0], "QF_PARALLEL_CONFIG")

        # (a) 3-shot video (sunlit -> wide outdoor -> equal-luminance cool indoor): 0-frame error
        vid_3 = _make_three_shot_video(frames_per_shot=15, h=64, w=64)
        self.assertEqual(detect_mod._detect_shot_cuts(vid_3), [(0, 15), (15, 30), (30, 45)])

        # (b) Smooth gradual pan/brightness ramp -> single shot
        smooth = np.zeros((36, 64, 64, 3), dtype=np.float32)
        for t in range(36):
            smooth[t] = 0.20 + 0.55 * (t / 35.0)
        self.assertEqual(detect_mod._detect_shot_cuts(smooth), [(0, 36)])

        # (c) 2-frame white flash inside steady shot -> rejected by flash guard
        flash = np.full((36, 64, 64, 3), [0.30, 0.42, 0.55], dtype=np.float32)
        flash[16:18] = 1.0
        self.assertEqual(detect_mod._detect_shot_cuts(flash), [(0, 36)])

        # (d) Short videos N=1 and N=8 (< 2 * SHOT_CUT_MIN_FRAMES) -> single segment
        self.assertEqual(detect_mod._detect_shot_cuts(np.zeros((1, 32, 32, 3), dtype=np.float32)), [(0, 1)])
        self.assertEqual(detect_mod._detect_shot_cuts(np.zeros((8, 32, 32, 3), dtype=np.float32)), [(0, 8)])

        # (e) QuantFuncFaceDetect shot_cut_detect=True (v2) vs shot_cut_detect=False (v1)
        fake_lib = _make_fake_57_lib()
        node = detect_mod.QuantFuncFaceDetect()
        with (
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("mock/2.5g_bnkps.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value={"backend": "onnx_scrfd"}),
            mock.patch.object(
                detect_mod,
                "_run_onnx_on_frames",
                side_effect=lambda entry, rgb, idxs, conf: (
                    [{"x0": 8.0, "y0": 8.0, "x1": 40.0, "y1": 40.0, "confidence": 0.9, "frame_index": fi, "kpts": None} for fi in idxs],
                    False,
                ),
            ),
        ):
            (track_on,) = node.detect(vid_3, shot_cut_detect=True, detect_stride=4)
            (track_off,) = node.detect(vid_3, shot_cut_detect=False, detect_stride=4)
        self.assertEqual(track_on["schema_version"], 2)
        self.assertEqual(track_on["shot_segments"], [(0, 15), (15, 30), (30, 45)])
        self.assertEqual(len(track_on["segments"]), 3)
        self.assertEqual(track_off["schema_version"], 1)
        self.assertNotIn("segments", track_off)

    # U03
    def test_per_shot_v1_v2_mixed_empty_segment_and_bad_v3(self):
        fake_lib = _make_fake_57_lib()
        # (a) Single-shot planning strictly returns schema_version == 1
        single_plan = detect_mod.plan_region_tracks_by_shots(
            detections=[{"x0": 10.0, "y0": 10.0, "x1": 70.0, "y1": 70.0, "confidence": 0.9, "frame_index": 0, "kpts": None}],
            shot_segments=[(0, 12)],
            num_frames=12,
            frame_width=460,
            frame_height=256,
            max_faces=2,
            lib=fake_lib,
        )
        self.assertEqual(single_plan["schema_version"], 1)
        self.assertEqual(single_plan["num_tracks"], 1)

        # (b) 3-shot mixed video via QuantFuncFaceDetect:
        #     Shot 0 [0,12): two 120px close faces; Shot 1 [12,24): 0 faces (empty); Shot 2 [24,36): two 56px distant faces
        vid_3 = _make_three_shot_video(frames_per_shot=12, h=256, w=460)

        def _fake_3shot_onnx(entry, rgb, sample_indices, conf):
            dets = []
            for fi in sample_indices:
                if fi < 12:
                    dets.append({"x0": 10.0, "y0": 40.0, "x1": 130.0, "y1": 160.0, "confidence": 0.95, "frame_index": fi, "kpts": None})
                    dets.append({"x0": 150.0, "y0": 40.0, "x1": 270.0, "y1": 160.0, "confidence": 0.92, "frame_index": fi, "kpts": None})
                elif fi >= 24:
                    dets.append({"x0": 280.0, "y0": 80.0, "x1": 336.0, "y1": 136.0, "confidence": 0.88, "frame_index": fi, "kpts": None})
                    dets.append({"x0": 380.0, "y0": 80.0, "x1": 436.0, "y1": 136.0, "confidence": 0.85, "frame_index": fi, "kpts": None})
            return dets, False

        det_node = detect_mod.QuantFuncFaceDetect()
        with (
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("mock/2.5g_bnkps.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value={"backend": "onnx_scrfd"}),
            mock.patch.object(detect_mod, "_run_onnx_on_frames", side_effect=_fake_3shot_onnx),
        ):
            (track_v2,) = det_node.detect(vid_3, max_faces=2, detect_stride=4, shot_cut_detect=True)

        self.assertEqual(track_v2["schema_version"], 2)
        self.assertEqual(len(track_v2["segments"]), 3)
        self.assertEqual(track_v2["segments"][0]["num_tracks"], 2)
        self.assertEqual(track_v2["segments"][1]["num_tracks"], 0)
        self.assertEqual(track_v2["segments"][2]["num_tracks"], 2)
        # Shot 2 distant faces keep full max_faces=2 quota (3136 px^2) with zero cross-cut smear
        self.assertEqual(track_v2["segments"][2]["track_areas"], [3136.0, 3136.0])

        # Consume mixed v2 track end-to-end in QuantFuncRegionRefine: Shot 1 remains bit-exact untouched
        ref_node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_mp = _FakeModelPatcher(type("QFWan22A14BModel", (), {"_TAG": "wan", "_in_channels": 16, "_latent_channels": 16})())
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, 1 + (int(x.shape[0]) - 1) // 4, 8, 8)),
            decode=lambda z: torch.full((1 + (int(z.shape[2]) - 1) * 4, 256, 256, 3), 0.6),
        )
        fake_lib._state["stitch_calls"].clear()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            (refined_v2,) = ref_node.refine(
                vid_3, track_v2, wan_mp, wan_vae, pos, steps=1, denoise=0.25, canvas_size=256, adaptive_denoise=False
            )
        self.assertTrue(torch.equal(refined_v2[12:24], vid_3[12:24]))
        self.assertEqual(len(fake_lib._state["stitch_calls"]), 4)
        for st in fake_lib._state["stitch_calls"]:
            self.assertEqual(st["options_json"].get("seam_fade_head"), 0)
            self.assertEqual(st["options_json"].get("seam_fade_tail"), 0)

        # (c) Bad schema_version=3 and bad v2 segments rejected fail-closed
        with self.assertRaises(ValueError):
            ref_node.refine(vid_3, dict(track_v2, schema_version=3), wan_mp, wan_vae, pos)
        bad_unsorted = dict(track_v2)
        bad_segs = [dict(s) for s in track_v2["segments"]]
        bad_segs[0] = dict(bad_segs[0], track_areas=[100.0, 500.0])
        bad_unsorted["segments"] = bad_segs
        with self.assertRaises(ValueError):
            ref_node.refine(vid_3, bad_unsorted, wan_mp, wan_vae, pos)

    # U04
    def test_scrfd_kpts_geometry_gate_and_roll_spike_filter(self):
        box = (100.0, 100.0, 200.0, 200.0)
        good_kpts = np.array([130, 135, 170, 135, 150, 158, 135, 178, 165, 178], dtype=np.float32)
        self.assertIsNotNone(detect_mod._sanitize_five_point_kpts(box, good_kpts))

        # 5 malformed landmark classes must be stripped (None) while keeping bbox intact:
        malformed_cases = [
            # 1a) outside +1.15 expanded box
            np.array([130, 135, 225, 135, 150, 158, 135, 178, 165, 178], dtype=np.float32),
            # 1b) outside -0.15 expanded box
            np.array([130, 80, 170, 135, 150, 158, 135, 178, 165, 178], dtype=np.float32),
            # 2) flipped eyes (re_x <= le_x)
            np.array([170, 135, 130, 135, 150, 158, 135, 178, 165, 178], dtype=np.float32),
            # 3) inter-eye distance < max(2.0, 0.14 * w = 14.0)
            np.array([144, 135, 157, 135, 150, 158, 135, 178, 165, 178], dtype=np.float32),
            # 4) nose above eye midline
            np.array([130, 145, 170, 145, 150, 135, 135, 178, 165, 178], dtype=np.float32),
            # 5) mouth above nose
            np.array([130, 135, 170, 135, 150, 175, 135, 160, 165, 160], dtype=np.float32),
        ]
        for bad_k in malformed_cases:
            self.assertIsNone(detect_mod._sanitize_five_point_kpts(box, bad_k))

        # Small 20x20 box with 4.0px eye separation is retained (>= max(2.0, 0.14*20=2.8)); < 2.0px rejected
        small_box = (10.0, 10.0, 30.0, 30.0)
        small_eyes = np.array([18, 16, 22, 16, 20, 20, 17, 25, 23, 25], dtype=np.float32)
        self.assertIsNotNone(detect_mod._sanitize_five_point_kpts(small_box, small_eyes))
        too_tiny_eyes = np.array([19.2, 16, 20.8, 16, 20, 20, 17, 25, 23, 25], dtype=np.float32)
        self.assertIsNone(detect_mod._sanitize_five_point_kpts(small_box, too_tiny_eyes))

        # Isolated single-frame +32 deg roll spike stripped while neighbors & bbox preserved
        rad32 = math.radians(32.0)
        dx = 20.0 * math.cos(rad32)
        dy = 20.0 * math.sin(rad32)
        spike_kpts = np.array([150 - dx, 135 - dy, 150 + dx, 135 + dy, 150, 162, 136, 180, 164, 180], dtype=np.float32)
        dets = [
            {"x0": 100.0, "y0": 100.0, "x1": 200.0, "y1": 200.0, "confidence": 0.9, "frame_index": 0, "kpts": good_kpts.copy()},
            {"x0": 100.0, "y0": 100.0, "x1": 200.0, "y1": 200.0, "confidence": 0.9, "frame_index": 4, "kpts": spike_kpts},
            {"x0": 100.0, "y0": 100.0, "x1": 200.0, "y1": 200.0, "confidence": 0.9, "frame_index": 8, "kpts": good_kpts.copy()},
        ]
        filtered = detect_mod._filter_roll_spikes_per_shot(dets)
        self.assertEqual(len(filtered), 3)
        self.assertIsNotNone(filtered[0]["kpts"])
        self.assertIsNone(filtered[1]["kpts"])
        self.assertIsNotNone(filtered[2]["kpts"])
        self.assertEqual((filtered[1]["x0"], filtered[1]["x1"]), (100.0, 200.0))

        # Native planner forwards smooth_roll_window=9 and max_roll_deg=35.0 via options_json
        fake_lib = _make_fake_57_lib()
        detect_mod.plan_region_tracks_native(
            detections=filtered,
            num_frames=9,
            frame_width=320,
            frame_height=320,
            has_kpts=True,
            lib=fake_lib,
        )
        pcall = fake_lib._state["plan_calls"][-1]
        self.assertEqual(pcall["options_json"], {"smooth_roll_window": 9, "max_roll_deg": 35.0})
        self.assertEqual([d["has_kpts"] for d in pcall["dets"]], [1, 0, 1])

    # U05
    def test_adaptive_denoise_ramp_deshine_decouple_and_skip_run_chunk(self):
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_mp = _FakeModelPatcher(type("QFWan22A14BModel", (), {"_TAG": "wan", "_in_channels": 16, "_latent_channels": 16})())

        def _make_crisp_patch(h, w):
            yy, xx = np.mgrid[0:h, 0:w]
            pat = (((yy // 2 + xx // 2) % 2).astype(np.float32)) * 0.6 + 0.2
            return np.repeat(pat[..., None], 3, axis=-1)

        def _make_track_custom(n, h, w, boxes_arr, rects_arr):
            return {
                "schema_version": 1,
                "kind": "face",
                "num_frames": n,
                "src_size": (w, h),
                "num_tracks": 1,
                "crop_boxes": boxes_arr[None, ...].astype(np.float32),
                "region_rects_norm": rects_arr[None, ...].astype(np.float32),
                "frame_weights": np.ones((1, n), dtype=np.float32),
                "roll_angles": np.zeros((1, n), dtype=np.float32),
                "track_areas": [float(boxes_arr[0, 2] * boxes_arr[0, 3])],
            }

        # 1) 240px crisp close-up: VAE/DiT == 0; de_shine=0 bit-exact; de_shine=0.4 runs native de-shine only
        crisp_2 = np.full((2, 256, 256, 3), 0.5, dtype=np.float32)
        crisp_2[:, 8:248, 8:248, :] = _make_crisp_patch(240, 240)[None, ...]
        crisp_t = torch.from_numpy(crisp_2)
        boxes_240 = np.tile(np.array([[8.0, 8.0, 240.0, 240.0]], dtype=np.float32), (2, 1))
        rects_full = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (2, 1))
        track_240 = _make_track_custom(2, 256, 256, boxes_240, rects_full)

        vae_calls = [0]
        dit_calls = [0]
        counting_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: (vae_calls.__setitem__(0, vae_calls[0] + 1) or torch.ones((1, 16, 1 + (int(x.shape[0]) - 1) // 4, 8, 8))),
            decode=lambda z: torch.full((1 + (int(z.shape[2]) - 1) * 4, 256, 256, 3), 0.62),
        )

        def _counting_sample(wm, lat, pc, nc, **kw):
            dit_calls[0] += 1
            return lat

        fake_lib = _make_fake_57_lib()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=_counting_sample),
        ):
            # Crisp 240px RGBA + de_shine=0.0 must return exact same tensor with ZERO full-video np.array(..., copy=True)
            crisp_rgba = torch.cat([crisp_t, torch.full((2, 256, 256, 1), 0.75, dtype=torch.float32)], dim=-1)
            full_copy_calls = []
            orig_np_array = np.array

            def _spy_np_array(obj, *args, **kwargs):
                if kwargs.get("copy") is True and getattr(obj, "shape", None) == (2, 256, 256, 3):
                    full_copy_calls.append(obj.shape)
                return orig_np_array(obj, *args, **kwargs)

            with mock.patch.object(refine_mod.np, "array", side_effect=_spy_np_array):
                (out_skip0,) = node.refine(
                    crisp_rgba, track_240, wan_mp, counting_vae, pos, steps=2, denoise=0.30, de_shine=0.0, canvas_size=256
                )
            self.assertEqual(vae_calls[0], 0)
            self.assertEqual(dit_calls[0], 0)
            self.assertEqual(len(fake_lib._state["stitch_calls"]), 0)
            self.assertEqual(full_copy_calls, [], "Crisp all-skip de_shine=0 must not copy full [N,H,W,3] buffer")
            self.assertIs(out_skip0, crisp_rgba)

            (out_deshine,) = node.refine(crisp_t, track_240, wan_mp, counting_vae, pos, steps=2, denoise=0.30, de_shine=0.4, canvas_size=256)
            self.assertEqual(vae_calls[0], 0)
            self.assertEqual(dit_calls[0], 0)
            self.assertEqual(len(fake_lib._state["stitch_calls"]), 1)
            self.assertTrue(bool(fake_lib._state["stitch_calls"][0]["flags"] & (1 << 2)))
            self.assertGreater(float((out_deshine - crisp_t).abs().max().item()), 0.01)

            # adaptive_denoise=False forces diffusion even on 240px crisp close-up
            node.refine(crisp_t, track_240, wan_mp, counting_vae, pos, steps=2, denoise=0.30, adaptive_denoise=False, canvas_size=256)
            self.assertEqual(dit_calls[0], 1)

            # 2) 240px severely blurred close-up -> blur_rescue activates diffusion
            dit_calls[0] = 0
            blur_240 = torch.full((2, 256, 256, 3), 0.5, dtype=torch.float32)
            node.refine(blur_240, track_240, wan_mp, counting_vae, pos, steps=2, denoise=0.30, adaptive_denoise=True, canvas_size=256)
            self.assertEqual(dit_calls[0], 1)

            # 3) 56px blurry far face -> full denoise
            seen_denoises = []
            far_2 = torch.full((2, 256, 256, 3), 0.5, dtype=torch.float32)
            boxes_56 = np.tile(np.array([[100.0, 100.0, 112.0, 112.0]], dtype=np.float32), (2, 1))
            rects_56 = np.tile(np.array([[0.25, 0.25, 0.5, 0.5]], dtype=np.float32), (2, 1))
            track_56 = _make_track_custom(2, 256, 256, boxes_56, rects_56)
            with mock.patch.object(
                refine_mod,
                "_run_euler_low_denoise",
                side_effect=lambda wm, lat, pc, nc, **kw: (seen_denoises.append(float(kw["denoise"])) or lat),
            ):
                node.refine(far_2, track_56, wan_mp, counting_vae, pos, steps=2, denoise=0.30, adaptive_denoise=True, canvas_size=256)
            self.assertEqual(len(seen_denoises), 1)
            self.assertAlmostEqual(seen_denoises[0], 0.30, places=3)

            # 4) 56-frame chunk: first 49 frames (87.5%) crisp 240px + last 7 frames (12.5%) blurry 56px
            #    max(alpha) MUST trigger refinement (would be missed by p80!)
            dit_calls[0] = 0
            mix_56 = np.full((56, 256, 256, 3), 0.5, dtype=np.float32)
            mix_56[:49, 8:248, 8:248, :] = _make_crisp_patch(240, 240)[None, ...]
            boxes_mix = np.zeros((56, 4), dtype=np.float32)
            rects_mix = np.zeros((56, 4), dtype=np.float32)
            boxes_mix[:49] = [8.0, 8.0, 240.0, 240.0]
            rects_mix[:49] = [0.0, 0.0, 1.0, 1.0]
            boxes_mix[49:] = [100.0, 100.0, 112.0, 112.0]
            rects_mix[49:] = [0.25, 0.25, 0.5, 0.5]
            track_mix = _make_track_custom(56, 256, 256, boxes_mix, rects_mix)
            with mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3):
                node.refine(
                    torch.from_numpy(mix_56), track_mix, wan_mp, counting_vae, pos,
                    steps=2, denoise=0.30, adaptive_denoise=True, chunk_frames=65, overlap_frames=9, canvas_size=256,
                )
            self.assertEqual(dit_calls[0], 1)
            # With de_shine > 0 (full 56f chunk without active-span trim), max(alpha) STILL triggers diffusion (p80 would fail!)
            dit_calls[0] = 0
            with mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3):
                node.refine(
                    torch.from_numpy(mix_56), track_mix, wan_mp, counting_vae, pos,
                    steps=2, denoise=0.30, de_shine=0.05, adaptive_denoise=True, chunk_frames=65, overlap_frames=9, canvas_size=256,
                )
            self.assertEqual(dit_calls[0], 1)

            # 5) 60px -> 240px zoom across 2 chunks (N=72, chunk_frames=49, overlap_frames=9 -> run + skip)
            dit_calls[0] = 0
            zoom_72 = np.full((72, 256, 256, 3), 0.45, dtype=np.float32)
            yy_z, xx_z = np.mgrid[0:240, 0:240]
            checker_zero = (((yy_z // 2 + xx_z // 2) % 2).astype(np.float32) - 0.5) * 0.6
            boxes_z = np.zeros((72, 4), dtype=np.float32)
            rects_z = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (72, 1))
            for t in range(72):
                frac = min(1.0, t / 32.0)
                side = 60.0 + 180.0 * frac
                off = (256.0 - side) * 0.5
                boxes_z[t] = [off, off, side, side]
                contrast = min(1.0, max(0.0, (t - 16) / 18.0))
                if contrast > 0.0:
                    zoom_72[t, 8:248, 8:248, :] = np.clip(0.45 + contrast * checker_zero[..., None], 0.0, 1.0)
            track_z = _make_track_custom(72, 256, 256, boxes_z, rects_z)
            fake_lib._state["stitch_calls"].clear()
            with mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3):
                node.refine(
                    torch.from_numpy(zoom_72), track_z, wan_mp, counting_vae, pos,
                    steps=2, denoise=0.30, adaptive_denoise=True, chunk_frames=49, overlap_frames=9, canvas_size=256,
                )
            self.assertEqual(dit_calls[0], 2, "Zoom-Alpha splits 60px->240px pull-in across Wan (4,1,1) periods")
            means = fake_lib._state["stitch_calls"][-1]["refined_frame_means"]
            max_step = max(abs(means[i + 1] - means[i]) for i in range(len(means) - 1))
            self.assertLess(max_step, 0.08)

    # U06
    def test_ref_images_security_alpha_mask_self_anchor_and_anti_swap(self):
        node = refine_mod.QuantFuncRegionRefine()
        dummy_img = torch.full((2, 64, 64, 3), 0.5, dtype=torch.float32)
        dummy_track = _make_sample_track(num_frames=2, src_w=64, src_h=64, num_tracks=1)
        dummy_model = _FakeModelPatcher(SimpleNamespace())
        dummy_vae = SimpleNamespace()
        pos = [[torch.zeros(1, 2, 4), {}]]

        # 1) ref_images security guards (STRICTLY before .cpu().float() copy — blocks 40 GiB OOM DoS!)
        oom_dos_view = torch.zeros((1, 1, 1, 1), dtype=torch.float32).expand(1, 32, 32, 10_000_000)
        huge_dim_view = torch.zeros((1, 1, 1, 3), dtype=torch.float32).expand(1, 20000, 32, 3)
        over_64m_view = torch.zeros((1, 1, 1, 3), dtype=torch.float32).expand(5, 4096, 4096, 3)
        nan_ref = torch.full((1, 32, 32, 3), float("nan"), dtype=torch.float32)
        bad_refs = [
            "not_a_tensor",
            torch.zeros((32, 32, 3), dtype=torch.float32),
            torch.zeros((1, 32, 32, 3), dtype=torch.bool),
            torch.zeros((1, 32, 32, 3), dtype=torch.uint8),
            torch.zeros((1, 32, 32, 1), dtype=torch.float32),
            oom_dos_view,
            torch.zeros((9, 32, 32, 3), dtype=torch.float32),
            huge_dim_view,
            over_64m_view,
            nan_ref,
        ]
        for bad_ref in bad_refs:
            with self.assertRaises(ValueError):
                node.refine(dummy_img, dummy_track, dummy_model, dummy_vae, pos, ref_images=bad_ref)

        # 2) RGBA transparent background (alpha <= 0.1) never pollutes 256-D OKLab Torso signature; all-transparent degrades cleanly
        base_a = _make_person_portrait(128, "A", sharp=True)
        alpha_fg = np.zeros((128, 128), dtype=np.float32)
        alpha_fg[8:120, 12:116] = 1.0
        sig_vals = []
        for bg_rgb in ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]):
            rgb_copy = base_a.copy()
            rgb_copy[alpha_fg <= 0.1] = np.array(bg_rgb, dtype=np.float32)
            sig = face_id_mod.extract_torso_oklab_256d(
                rgb_copy, bbox_xyxy=(24.0, 20.0, 104.0, 72.0), alpha_mask=(alpha_fg > 0.1)
            )
            self.assertIsNotNone(sig)
            self.assertEqual(sig.shape, (256,))
            sig_vals.append(sig)
        self.assertTrue(np.allclose(sig_vals[0], sig_vals[1], atol=1e-6))
        self.assertTrue(np.allclose(sig_vals[0], sig_vals[2], atol=1e-6))

        all_trans = np.concatenate([base_a, np.zeros((128, 128, 1), dtype=np.float32)], axis=-1)[None, ...]
        self.assertIsNone(
            face_id_mod.extract_torso_oklab_256d(
                base_a, bbox_xyxy=(24.0, 20.0, 104.0, 72.0), alpha_mask=np.zeros((128, 128), dtype=bool)
            )
        )
        self.assertEqual(face_id_mod.extract_reference_candidates(all_trans, canvas_h=64, canvas_w=64), [])

        # 3) try_detect_all_face_crops cache miss (0 disk/net) vs cache hit; old 64-D helpers removed
        detect_mod.clear_detector_cache()
        self.assertIsNone(detect_mod.try_detect_single_face_crops(base_a[None, ...]))
        self.assertIsNone(detect_mod.try_detect_all_face_crops(base_a[None, ...]))
        pool_fallback = face_id_mod.extract_reference_candidates(base_a[None, ...], canvas_h=64, canvas_w=64)
        self.assertEqual(len(pool_fallback), 1)
        self.assertEqual(pool_fallback[0]["crop"].shape, (64, 64, 3))
        for old_sym in ("_extract_appearance_signature_64d", "_match_anchor_in_pool", "_build_external_anchor_pool"):
            self.assertFalse(hasattr(refine_mod, old_sym), f"Removed 64-D symbol {old_sym} leaked")

        custom_crop = _make_person_portrait(96, "B", sharp=True)
        fake_det_res = [{
            "crop": custom_crop,
            "img_rgb": base_a,
            "box": (20.0, 16.0, 108.0, 104.0),
            "kpts": None,
            "ref_idx": 0,
            "cx": 64.0,
        }]
        pool_hit = face_id_mod.extract_reference_candidates(
            base_a[None, ...], canvas_h=64, canvas_w=64, detect_fn=lambda _arr, detector_name=None: [fake_det_res]
        )
        self.assertEqual(len(pool_hit), 1)
        self.assertGreater(float(pool_hit[0]["crop"][-8:, 20:44, 2].mean()), 0.65)

        # 4) Ambiguity margin < 0.06 rejects ambiguous assignment (anti-swap guard via qf_face_id)
        e0 = np.zeros(512, dtype=np.float32)
        e1 = np.zeros(512, dtype=np.float32)
        e0[0] = 1.0
        e1[1] = 1.0
        q_amb = 0.72 * e0 + 0.69 * e1
        q_amb /= float(np.linalg.norm(q_amb))
        amb_vid = np.full((2, 128, 128, 3), 0.3, dtype=np.float32)
        amb_vid[:, 16:80, 32:96, :] = base_a[16:80, 32:96, :][None, ...]
        amb_refs = np.stack([_make_person_portrait(128, "A", sharp=True), _make_person_portrait(128, "B", sharp=True)], axis=0)
        amb_tracks = [{
            "key": (0, 0),
            "seg_src": amb_vid,
            "crop_boxes": np.tile(np.array([[24.0, 12.0, 80.0, 80.0]], dtype=np.float32), (2, 1)),
            "region_rects_norm": np.tile(np.array([[0.1, 0.1, 0.8, 0.8]], dtype=np.float32), (2, 1)),
            "frame_weights": np.ones(2, dtype=np.float32),
            "face_px": np.full(2, 64.0, dtype=np.float32),
            "sharpness": np.full(2, 100.0, dtype=np.float32),
            "kpts_norm": None,
            "t_star": 0,
        }]
        amb_out = face_id_mod.match_tracks_to_references(
            tracks=amb_tracks,
            ref_arr=amb_refs,
            face_id_model="auto",
            arcface_fn=lambda _p, items: np.stack([e0, e1] + [q_amb] * (len(items) - 2), axis=0),
        )
        self.assertFalse(amb_out["matches"][(0, 0)]["matched_external"])
        self.assertIsNone(amb_out["matches"][(0, 0)]["anchor_crop"])

        # 5) End-to-end 2-shot self-anchor (0 external refs): Shot 1 far A & B bind to Shot 0 close A & B with 0 swap
        vid = np.full((8, 256, 320, 3), 0.45, dtype=np.float32)
        pa_140 = _make_person_portrait(140, "A", sharp=True)
        pb_140 = _make_person_portrait(140, "B", sharp=True)
        pa_64 = _make_person_portrait(64, "A", sharp=False)
        pb_64 = _make_person_portrait(64, "B", sharp=False)
        vid[:4, 50:190, 10:150, :] = pa_140[None, ...]
        vid[:4, 50:190, 160:300, :] = pb_140[None, ...]
        vid[4:, 90:154, 20:84, :] = pa_64[None, ...]
        vid[4:, 90:154, 200:264, :] = pb_64[None, ...]

        boxes_s0 = np.stack([
            np.tile(np.array([[10.0, 50.0, 140.0, 140.0]], dtype=np.float32), (4, 1)),
            np.tile(np.array([[160.0, 50.0, 140.0, 140.0]], dtype=np.float32), (4, 1)),
        ], axis=0)
        boxes_s1 = np.stack([
            np.tile(np.array([[20.0, 90.0, 64.0, 64.0]], dtype=np.float32), (4, 1)),
            np.tile(np.array([[200.0, 90.0, 64.0, 64.0]], dtype=np.float32), (4, 1)),
        ], axis=0)
        rects_full2 = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (2, 4, 1))
        track_2shot = {
            "schema_version": 2,
            "kind": "face",
            "num_frames": 8,
            "src_size": (320, 256),
            "num_tracks": 4,
            "shot_segments": [(0, 4), (4, 8)],
            "segments": [
                {
                    "frame_start": 0, "frame_end": 4, "num_tracks": 2,
                    "crop_boxes": boxes_s0, "region_rects_norm": rects_full2,
                    "frame_weights": np.ones((2, 4), dtype=np.float32),
                    "roll_angles": np.zeros((2, 4), dtype=np.float32),
                    "track_areas": [19600.0, 19600.0],
                },
                {
                    "frame_start": 4, "frame_end": 8, "num_tracks": 2,
                    "crop_boxes": boxes_s1, "region_rects_norm": rects_full2,
                    "frame_weights": np.ones((2, 4), dtype=np.float32),
                    "roll_angles": np.zeros((2, 4), dtype=np.float32),
                    "track_areas": [4096.0, 4096.0],
                },
            ],
        }
        seen_anchors = []
        fake_lib = _make_fake_57_lib()
        h3_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3"})())
        h3_vae = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones((1, 24, 2, 8, 8), dtype=torch.float32),
            decode=lambda z: torch.full((5, 256, 256, 3), 0.5, dtype=torch.float32),
        )
        orig_h3_refine = refine_mod.MiniMaxH3RefineAdapter.refine_crop_sequence

        def _spy_h3_refine(self_ad, *args, **kwargs):
            seen_anchors.append(kwargs.get("anchor_crop"))
            return orig_h3_refine(self_ad, *args, **kwargs)

        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            mock.patch.object(refine_mod.MiniMaxH3RefineAdapter, "refine_crop_sequence", new=_spy_h3_refine),
        ):
            node.refine(torch.from_numpy(vid), track_2shot, h3_mp, h3_vae, pos, steps=1, denoise=0.30, canvas_size=256)

        self.assertEqual(len(seen_anchors), 2)
        self.assertIsNotNone(seen_anchors[0])
        self.assertIsNotNone(seen_anchors[1])
        # Track 0 (Person A) receives red collar anchor; Track 1 (Person B) receives blue collar anchor
        self.assertGreater(float(seen_anchors[0][-32:, 64:192, 0].mean()), 0.65)
        self.assertLess(float(seen_anchors[0][-32:, 64:192, 2].mean()), 0.30)
        self.assertGreater(float(seen_anchors[1][-32:, 64:192, 2].mean()), 0.65)
        self.assertLess(float(seen_anchors[1][-32:, 64:192, 0].mean()), 0.30)

        # 6) Single external ref_images of Person A ONLY binds Track A, never Person B!
        seen_ext = []
        vid_s1 = torch.from_numpy(vid[4:].copy())
        track_s1 = {
            "schema_version": 1, "kind": "face", "num_frames": 4, "src_size": (320, 256), "num_tracks": 2,
            "crop_boxes": boxes_s1, "region_rects_norm": rects_full2,
            "frame_weights": np.ones((2, 4), dtype=np.float32),
            "roll_angles": np.zeros((2, 4), dtype=np.float32),
            "track_areas": [4096.0, 4096.0],
        }
        ref_portrait_a = np.full((180, 140, 3), 0.45, dtype=np.float32)
        ref_portrait_a[7:147, 0:140, :] = pa_140
        ref_a_only = torch.from_numpy(ref_portrait_a[None, ...].copy())

        def _spy_ext(self_ad, *args, **kwargs):
            seen_ext.append(kwargs.get("anchor_crop"))
            return orig_h3_refine(self_ad, *args, **kwargs)

        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            mock.patch.object(refine_mod.MiniMaxH3RefineAdapter, "refine_crop_sequence", new=_spy_ext),
        ):
            node.refine(vid_s1, track_s1, h3_mp, h3_vae, pos, ref_images=ref_a_only, steps=1, denoise=0.30, canvas_size=256)
        self.assertEqual(len(seen_ext), 2)
        self.assertIsNotNone(seen_ext[0])
        self.assertIsNone(seen_ext[1], "Single Person A ref must NEVER bind to Person B")

    # U07
    def test_all_adapters_4d_5d_anchor_ideogram_skip_and_reset_state(self):
        anchor_np = np.full((64, 64, 3), 0.5, dtype=np.float32)
        pos_tags = torch.ones((1, 10), dtype=torch.long)
        neg_tags = torch.zeros((1, 4), dtype=torch.long)
        pos_h3 = [[torch.zeros(1, 10, 8), {"minimax_token_tags": pos_tags}]]
        neg_h3 = [[torch.zeros(1, 4, 8), {"minimax_token_tags": neg_tags}]]

        # 1) MiniMax-H3 & MiniMax-H3-Image normalize 4D encode -> 5D minimax_refs + mirror to negative at BOTH cfg=1.0 & cfg=2.5
        vae_4d = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            latent_dim=2,
            spacial_compression_encode=lambda: 16,
            encode=lambda x: torch.ones((1, 24, 8, 8), dtype=torch.float32),
            decode=lambda z: torch.full((5, 64, 64, 3), 0.5, dtype=torch.float32),
        )
        for cls_name, tag in (("QFH3Model", "H3"), ("QFH3ImageModel", "minimax_h3_image")):
            inner_cls = type(cls_name, (), {"_TAG": tag})
            mp = _FakeModelPatcher(inner_cls())
            ad = refine_mod.select_refine_adapter(mp, vae_4d, 1)
            p1, n1 = ad.adapt_conditioning(mp, pos_h3, neg_h3, cfg=1.0, vae=vae_4d, anchor_crop=anchor_np)
            self.assertEqual(len(p1[0][1]["minimax_refs"]), 1)
            self.assertEqual(tuple(p1[0][1]["minimax_refs"][0]["latent"].shape), (1, 24, 1, 8, 8))
            # CFGGuider runs extra_conds on neg even at cfg=1.0; neg MUST mirror minimax_refs to keep visual parity.
            self.assertEqual(len(n1[0][1].get("minimax_refs") or []), 1, f"{tag} must mirror minimax_refs to neg at cfg=1.0")
            self.assertEqual(tuple(n1[0][1]["minimax_refs"][0]["latent"].shape), (1, 24, 1, 8, 8))
            self.assertIs(n1[0][1]["minimax_token_tags"], neg_tags)
            p2, n2 = ad.adapt_conditioning(mp, pos_h3, neg_h3, cfg=2.5, vae=vae_4d, anchor_crop=anchor_np)
            self.assertEqual(len(n2[0][1]["minimax_refs"]), 1)
            self.assertEqual(tuple(n2[0][1]["minimax_refs"][0]["latent"].shape), (1, 24, 1, 8, 8))
            self.assertIs(n2[0][1]["minimax_token_tags"], neg_tags)

        # 2) All 7 2D ref-latent families normalize 5D encode -> 4D reference_latents (and strip when anchor_crop=None)
        vae_5d = SimpleNamespace(
            latent_dim=2,
            spacial_compression_encode=lambda: 8,
            encode=lambda x: torch.ones((1, 16, 1, 8, 8), dtype=torch.float32),
            decode=lambda z: torch.full((1, 64, 64, 3), 0.5, dtype=torch.float32),
        )
        seven_2d = (
            ("QFFlux2Model", "flux2"),
            ("QFFlux3Model", "flux3"),
            ("QFFibo2Model", "fibo2"),
            ("QFQwenImageModel", "qwen_image"),
            ("QFQwenImage21Model", "qwenimage21"),
            ("QFZImageModel", "zimage"),
            ("QFMossImageModel", "moss_image"),
        )
        for cls_name, tag in seven_2d:
            inner_cls = type(cls_name, (), {"_TAG": tag, "_in_channels": 16, "_latent_channels": 16})
            mp = _FakeModelPatcher(inner_cls())
            ad = refine_mod.select_refine_adapter(mp, vae_5d, 1)
            base_pos = [[torch.zeros(1, 4, 8), {"reference_latents": ["stale"]}]]
            p_none, _ = ad.adapt_conditioning(mp, base_pos, None, cfg=1.0, vae=vae_5d, anchor_crop=None)
            self.assertNotIn("reference_latents", p_none[0][1], f"{tag} must strip stale reference_latents")
            p_anc, n_anc = ad.adapt_conditioning(
                mp, base_pos, [[torch.zeros(1, 4, 8), {}]], cfg=1.0, vae=vae_5d, anchor_crop=anchor_np
            )
            self.assertEqual(len(p_anc[0][1]["reference_latents"]), 1, f"{tag} must inject 4D anchor")
            self.assertEqual(tuple(p_anc[0][1]["reference_latents"][0].shape), (1, 16, 8, 8))
            self.assertEqual(len(n_anc[0][1]["reference_latents"]), 1, f"{tag} must mirror 4D anchor to neg at cfg=1.0")
            self.assertEqual(tuple(n_anc[0][1]["reference_latents"][0].shape), (1, 16, 8, 8))

        # 3) ideogram46 short prompt safe skip + Wan22 / LTX25 / krea2 do not inject reference_latents
        skip_families = (
            ("QFIdeogram46Model", "ideogram46"),
            ("QFKrea2Model", "krea2"),
            ("QFWan22A14BModel", "wan"),
            ("QFLTXModel", "LTX"),
        )
        for cls_name, tag in skip_families:
            inner_cls = type(cls_name, (), {"_TAG": tag, "_in_channels": 16, "_latent_channels": 16})
            mp = _FakeModelPatcher(inner_cls())
            ad = refine_mod.select_refine_adapter(mp, vae_5d, 1)
            p_skip, _ = ad.adapt_conditioning(
                mp, [[torch.zeros(1, 2, 8), {"attention_mask": torch.ones(1, 2)}]], None,
                cfg=1.0, vae=vae_5d, anchor_crop=anchor_np,
            )
            self.assertNotIn("reference_latents", p_skip[0][1], f"{tag} must safely skip anchor injection")

        # 4) Multi-track _reset_run_cond_state() called before every track on Image2D & MiniMaxH3
        class _ResetTrackingFlux2:
            _TAG = "flux2"

            def __init__(self):
                self.reset_calls = 0
                self._begin_ref_latents = None

            def _reset_run_cond_state(self):
                self.reset_calls += 1
                self._begin_ref_latents = None

        tr_inner = _ResetTrackingFlux2()
        tr_mp = _FakeModelPatcher(tr_inner)
        tr_ad = refine_mod.select_refine_adapter(tr_mp, vae_5d, 1)

        def _fake_bind_sample(wm, lat, pc, nc, **kw):
            if pc[0][1].get("reference_latents"):
                wm.model._begin_ref_latents = list(pc[0][1]["reference_latents"])
            return lat

        tr_ad.refine_crop_sequence(
            tr_mp, vae_5d, torch.zeros(1, 64, 64, 3), [[torch.zeros(1, 4, 8), {}]], None,
            num_frames=1, steps=1, denoise=0.2, cfg=1.0, seed=1, sample_fn=_fake_bind_sample, anchor_crop=anchor_np,
        )
        self.assertEqual(tr_inner.reset_calls, 1)
        self.assertIsNotNone(tr_inner._begin_ref_latents)
        tr_ad.refine_crop_sequence(
            tr_mp, vae_5d, torch.zeros(1, 64, 64, 3), [[torch.zeros(1, 4, 8), {}]], None,
            num_frames=1, steps=1, denoise=0.2, cfg=1.0, seed=2, sample_fn=_fake_bind_sample, anchor_crop=None,
        )
        self.assertEqual(tr_inner.reset_calls, 2)
        self.assertIsNone(tr_inner._begin_ref_latents, "Track 2 must not inherit stale Track 1 _begin_ref_latents")

        # 5) MiniMaxH3RefineAdapter 1-entry anchor latent cache: 2 chunks encode identical anchor_crop only once & clear on None
        h3_cache_enc_counts = []

        def _h3_cache_encode(x):
            n_f = int(x.shape[0])
            h3_cache_enc_counts.append(n_f)
            return torch.ones((1, 24, 1 if n_f == 1 else 2, 8, 8), dtype=torch.float32)

        h3_cache_vae = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=_h3_cache_encode,
            decode=lambda z: torch.full((5, 64, 64, 3), 0.5, dtype=torch.float32),
        )
        h3_cache_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3"})())
        h3_cache_ad = refine_mod.MiniMaxH3RefineAdapter()
        crops_5 = torch.zeros(5, 64, 64, 3)
        h3_cache_ad.refine_crop_sequence(
            h3_cache_mp, h3_cache_vae, crops_5, pos_h3, None,
            num_frames=5, steps=1, denoise=0.2, cfg=1.0, seed=1,
            sample_fn=lambda wm, lat, pc, nc, **kw: lat, anchor_crop=anchor_np,
        )
        h3_cache_ad.refine_crop_sequence(
            h3_cache_mp, h3_cache_vae, crops_5, pos_h3, None,
            num_frames=5, steps=1, denoise=0.2, cfg=1.0, seed=1,
            sample_fn=lambda wm, lat, pc, nc, **kw: lat, anchor_crop=anchor_np,
        )
        self.assertEqual(h3_cache_enc_counts.count(1), 1, "Identical anchor_crop across 2 chunks must encode only once")
        self.assertEqual(h3_cache_enc_counts.count(5), 2)
        self.assertIsNotNone(h3_cache_ad._anchor_lat_cache)
        h3_cache_ad.refine_crop_sequence(
            h3_cache_mp, h3_cache_vae, crops_5, pos_h3, None,
            num_frames=5, steps=1, denoise=0.2, cfg=1.0, seed=1,
            sample_fn=lambda wm, lat, pc, nc, **kw: lat, anchor_crop=None,
        )
        self.assertIsNone(h3_cache_ad._anchor_lat_cache)

    # U08
    def test_temporal_chunk_spec_h3_17k5_ltx_nested_noise_tail_pad_and_color_lock(self):
        # 1) temporal_chunk_spec per family
        h3_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3"})())
        wan_mp = _FakeModelPatcher(type("QFWan22A14BModel", (), {"_TAG": "wan", "_in_channels": 16, "_latent_channels": 16})())
        ltx_mp = _FakeModelPatcher(type("QFLTXModel", (), {"_TAG": "LTX"})())
        img_mp = _FakeModelPatcher(type("QFFlux2Model", (), {"_TAG": "flux2"})())
        self.assertEqual(refine_mod.MiniMaxH3RefineAdapter().temporal_chunk_spec(h3_mp, SimpleNamespace(downscale_index_formula=(4, 16, 16))), (17, 5, 5))
        self.assertEqual(refine_mod.Wan22RefineAdapter().temporal_chunk_spec(wan_mp, SimpleNamespace(downscale_index_formula=(4, 8, 8))), (4, 1, 1))
        self.assertEqual(refine_mod.LTX25RefineAdapter().temporal_chunk_spec(ltx_mp, SimpleNamespace(downscale_index_formula=(8, 32, 32))), (8, 1, 1))
        self.assertEqual(refine_mod.Image2DRefineAdapter().temporal_chunk_spec(img_mp, SimpleNamespace(latent_dim=2)), (1, 1, 1))

        # 2) H3 L=75 standard: chunk=56, ov=5, stride=51 -> NestedTensor bit-identical overlap noise (t_global=15,16) + tail 24->39 pad
        self.assertEqual(
            refine_mod._plan_temporal_chunks(75, 65, 9, (17, 5, 5), free_vram_bytes=24 * 1024**3),
            [(0, 56, 0), (51, 75, 15)],
        )
        fake_lib = _make_fake_57_lib()
        h3_enc_counts = []
        captured_noises = []

        def _h3_encode(x):
            n = int(x.shape[0])
            h3_enc_counts.append(n)
            t_lat = 2 + ((n - 5) // 17) * 5
            return torch.ones((1, 24, t_lat, 8, 8), dtype=torch.float32)

        def _h3_decode(z):
            n_out = 5 + ((int(z.shape[2]) - 2) // 5) * 17
            return torch.full((n_out, 256, 256, 3), 0.5, dtype=torch.float32)

        h3_vae = SimpleNamespace(downscale_index_formula=(4, 16, 16), encode=_h3_encode, decode=_h3_decode)
        fake_csample = SimpleNamespace(
            prepare_noise=lambda lat, seed: torch.zeros_like(lat),
            sample=lambda wm, noise, steps, cfg, sampler, sched, pos, neg, lat_in, **kw: (captured_noises.append(noise) or lat_in),
        )
        fake_comfy = types.ModuleType("comfy")
        fake_comfy.sample = fake_csample
        images_75 = torch.full((75, 64, 64, 3), 0.4, dtype=torch.float32)
        track_75 = _make_sample_track(num_frames=75, src_w=64, src_h=64, num_tracks=1)
        pos = [[torch.zeros(1, 2, 4), {}]]
        node = refine_mod.QuantFuncRegionRefine()
        with (
            mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.sample": fake_csample}),
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3),
        ):
            (out_75,) = node.refine(
                images_75, track_75, h3_mp, h3_vae, pos,
                steps=1, denoise=0.25, canvas_size=256, seed=42, chunk_frames=65, overlap_frames=9,
            )
        self.assertEqual(tuple(out_75.shape), (75, 64, 64, 3))
        self.assertEqual(h3_enc_counts, [56, 39])
        self.assertEqual(len(captured_noises), 2)
        self.assertTrue(getattr(captured_noises[0], "is_nested", False))
        self.assertTrue(getattr(captured_noises[1], "is_nested", False))
        v0, a0 = captured_noises[0].unbind()
        v1, a1 = captured_noises[1].unbind()
        self.assertEqual(tuple(v0.shape), (1, 24, 17, 8, 8))
        self.assertEqual(tuple(v1.shape), (1, 24, 12, 8, 8))
        self.assertTrue(torch.equal(v0[:, :, 15:17], v1[:, :, 0:2]), "Overlap latent frames t_global=15,16 must match bit-identically")
        self.assertFalse(torch.equal(v0[:, :, 0:2], v1[:, :, 0:2]), "Chunk 1 noise must respect latent_frame_offset=15")
        self.assertEqual(fake_lib._state["stitch_calls"][-1]["options_json"], {"seam_fade_head": 0, "seam_fade_tail": 0})

        # 3) LTX L=70 standard: tail 14 frames replicate-padded to 17 (8*2+1) avoiding truncating VAE RuntimeError
        ltx_enc_counts = []

        def _ltx_trunc_encode(x):
            n = int(x.shape[0])
            ltx_enc_counts.append(n)
            t_lat = max(1, 1 + (n - 1) // 8)
            return torch.ones((1, 128, t_lat, 8, 8), dtype=torch.float32)

        def _ltx_trunc_decode(z):
            n_out = 1 + (int(z.shape[2]) - 1) * 8
            return torch.full((n_out, 256, 256, 3), 0.5, dtype=torch.float32)

        ltx_vae = SimpleNamespace(downscale_index_formula=(8, 32, 32), encode=_ltx_trunc_encode, decode=_ltx_trunc_decode)
        images_70 = torch.full((70, 64, 64, 3), 0.4, dtype=torch.float32)
        track_70 = _make_sample_track(num_frames=70, src_w=64, src_h=64, num_tracks=1)
        with (
            mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.sample": fake_csample}),
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3),
        ):
            (out_70,) = node.refine(
                images_70, track_70, ltx_mp, ltx_vae, pos,
                steps=1, denoise=0.25, canvas_size=256, chunk_frames=65, overlap_frames=9,
            )
        self.assertEqual(tuple(out_70.shape), (70, 64, 64, 3))
        self.assertEqual(ltx_enc_counts, [65, 17])

        # 4) 6 GB low-VRAM (5 GiB): H3 auto-switches to 39/ov=5/stride=34; high overlap=45 strictly clamped <= budget
        low_vram = 5 * 1024**3
        self.assertEqual(
            refine_mod._plan_temporal_chunks(75, 65, 9, (17, 5, 5), free_vram_bytes=low_vram),
            [(0, 39, 0), (34, 73, 10), (68, 75, 20)],
        )
        for spec_t, max_budget in (((17, 5, 5), 39), ((4, 1, 1), 37), ((8, 1, 1), 33)):
            wins = refine_mod._plan_temporal_chunks(90, 65, 45, spec_t, free_vram_bytes=low_vram)
            self.assertGreater(len(wins), 1)
            for ws, we, _off in wins:
                self.assertLessEqual(we - ws, max_budget)

        # 5) 5-frame low-frequency lighting lock suppresses single-frame +0.08 impulse by >= 60%
        src_ll = np.full((11, 32, 32, 3), 0.5, dtype=np.float32)
        ref_ll = src_ll.copy()
        ref_ll[5] = 0.58
        rects_ll = np.tile(np.array([[0.2, 0.2, 0.6, 0.6]], dtype=np.float32), (11, 1))
        locked = refine_mod._apply_low_freq_lighting_lock(ref_ll, src_ll, rects_ll)
        rem_spike = float(locked[5].mean() - 0.5)
        self.assertGreaterEqual(1.0 - rem_spike / 0.08, 0.60)

        # 6) chunk_frames / overlap_frames bounds and overlap >= chunk rejected fail-closed
        small_img = torch.full((2, 64, 64, 3), 0.5, dtype=torch.float32)
        small_track = _make_sample_track(num_frames=2, src_w=64, src_h=64, num_tracks=1)
        for cf, ov in ((16, 5), (366, 9), (65, 3), (65, 65), (20, 20), (20, 30)):
            with self.assertRaises(ValueError):
                node.refine(small_img, small_track, wan_mp, h3_vae, pos, chunk_frames=cf, overlap_frames=ov)

    def test_shot_cut_48fps_blended_and_same_scene_focal_cut(self):
        # (a) 48fps 1-frame linear-blended cut: each 1-frame step is exactly 0.5 bin (d_hist_1=0.50,
        #     d_pix_1=1/30 -> score_1=0.290 < base_thresh=0.3285 & d_hist_1 < pure_thresh=0.62),
        #     while lag=2 spans 1.0 bin (score_2=0.534 >> base_thresh) -> MUST detect cut ONLY via lag=2.
        shot_a = np.full((64, 64, 3), [3.0 / 15.0, 5.0 / 15.0, 7.0 / 15.0], dtype=np.float32)
        shot_b = np.full((64, 64, 3), [4.0 / 15.0, 6.0 / 15.0, 8.0 / 15.0], dtype=np.float32)
        vid_blend = np.empty((34, 64, 64, 3), dtype=np.float32)
        vid_blend[:16] = shot_a
        vid_blend[16] = 0.5 * shot_a + 0.5 * shot_b
        vid_blend[17:] = shot_b
        cuts_blend = detect_mod._detect_shot_cuts(vid_blend)
        self.assertEqual(len(cuts_blend), 2)
        self.assertIn(cuts_blend[0][1], (16, 17))
        self.assertEqual(cuts_blend[0][0], 0)
        self.assertEqual(cuts_blend[-1][1], 34)

        # (b) Same-scene 50mm -> 24mm focal cut: identical global color histogram (equal quadrant palette),
        #     but rearranged spatial layout across 2x2 quadrants -> caught by 2x2 quadrant histogram + pixel diff.
        vid_focal = np.zeros((32, 64, 64, 3), dtype=np.float32)
        # Shot 0: warm top-left + bottom-right, cool top-right + bottom-left
        vid_focal[:16, :32, :32] = [0.85, 0.65, 0.25]
        vid_focal[:16, 32:, 32:] = [0.85, 0.65, 0.25]
        vid_focal[:16, :32, 32:] = [0.18, 0.32, 0.68]
        vid_focal[:16, 32:, :32] = [0.18, 0.32, 0.68]
        # Shot 1: swapped quadrants (exact same global RGB histogram, sharp spatial layout jump)
        vid_focal[16:, :32, :32] = [0.18, 0.32, 0.68]
        vid_focal[16:, 32:, 32:] = [0.18, 0.32, 0.68]
        vid_focal[16:, :32, 32:] = [0.85, 0.65, 0.25]
        vid_focal[16:, 32:, :32] = [0.85, 0.65, 0.25]
        self.assertEqual(detect_mod._detect_shot_cuts(vid_focal), [(0, 16), (16, 32)])

        # (c) 1-frame and 2-frame camera flashes still rejected completely
        flash1 = np.full((34, 64, 64, 3), [0.30, 0.42, 0.55], dtype=np.float32)
        flash1[16] = 1.0
        self.assertEqual(detect_mod._detect_shot_cuts(flash1), [(0, 34)])
        flash2 = flash1.copy()
        flash2[16:18] = 1.0
        self.assertEqual(detect_mod._detect_shot_cuts(flash2), [(0, 34)])

    def test_crisp_frame_zero_stitch_weight_high_shift_sigmas_and_intratrack_anchor(self):
        def _make_crisp_patch(h, w):
            yy, xx = np.mgrid[0:h, 0:w]
            pat = (((yy // 2 + xx // 2) % 2).astype(np.float32)) * 0.6 + 0.2
            return np.repeat(pat[..., None], 3, axis=-1)

        def _make_track_custom(n, h, w, boxes_arr, rects_arr):
            return {
                "schema_version": 1,
                "kind": "face",
                "num_frames": n,
                "src_size": (w, h),
                "num_tracks": 1,
                "crop_boxes": boxes_arr[None, ...].astype(np.float32),
                "region_rects_norm": rects_arr[None, ...].astype(np.float32),
                "frame_weights": np.ones((1, n), dtype=np.float32),
                "roll_angles": np.zeros((1, n), dtype=np.float32),
                "track_areas": [float(boxes_arr[0, 2] * boxes_arr[0, 3])],
            }

        fake_lib = _make_fake_57_lib()
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_mp = _FakeModelPatcher(type("QFWanModel", (), {"_TAG": "WAN"})())
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, max(1, (int(x.shape[0]) - 1) // 4 + 1), 32, 32), dtype=torch.float32),
            decode=lambda z: torch.full((max(1, (int(z.shape[2]) - 1) * 4 + 1), 256, 256, 3), 0.72, dtype=torch.float32),
        )

        # (a) Crisp alpha==0 frames in a mixed track get frame_weights==0.0 when de_shine==0.0 (bit-exact original!),
        #     and still retain frame_weights==1.0 when de_shine > 0.0.
        mix_56 = np.full((56, 256, 256, 3), 0.5, dtype=np.float32)
        mix_56[:49, 8:248, 8:248, :] = _make_crisp_patch(240, 240)[None, ...]
        boxes_mix = np.zeros((56, 4), dtype=np.float32)
        rects_mix = np.zeros((56, 4), dtype=np.float32)
        boxes_mix[:49] = [8.0, 8.0, 240.0, 240.0]
        rects_mix[:49] = [0.0, 0.0, 1.0, 1.0]
        boxes_mix[49:] = [100.0, 100.0, 112.0, 112.0]
        rects_mix[49:] = [0.25, 0.25, 0.5, 0.5]
        track_mix = _make_track_custom(56, 256, 256, boxes_mix, rects_mix)
        mix_t = torch.from_numpy(mix_56.copy())
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            fake_lib._state["stitch_calls"].clear()
            (out_nods,) = node.refine(
                mix_t, track_mix, wan_mp, wan_vae, pos,
                steps=2, denoise=0.30, de_shine=0.0, adaptive_denoise=True, chunk_frames=65, overlap_frames=9, canvas_size=256,
            )
            w_nods = fake_lib._state["stitch_calls"][-1]["frame_weights"]
            self.assertLess(len(w_nods), 25, "Active-span crop must skip leading crisp close-up frames")
            self.assertEqual(w_nods[0], 0.0)
            self.assertGreater(w_nods[-1], 0.5)
            self.assertEqual(float((out_nods[:40] - mix_t[:40]).abs().max().item()), 0.0)

            fake_lib._state["stitch_calls"].clear()
            node.refine(
                mix_t, track_mix, wan_mp, wan_vae, pos,
                steps=2, denoise=0.30, de_shine=0.4, adaptive_denoise=True, chunk_frames=65, overlap_frames=9, canvas_size=256,
            )
            w_ds = fake_lib._state["stitch_calls"][-1]["frame_weights"]
            self.assertEqual(len(w_ds), 56)
            self.assertEqual(w_ds[0], 1.0)
            self.assertEqual(w_ds[20], 1.0)

        # (b) High-shift Flow model (shift=12.0) uses bounded effective-shift s_eff<=3.0 & sigma_0<=0.60 via sample_custom;
        #     low-shift model (shift=1.0) stays on standard csample.sample(..., "simple").
        custom_calls = []
        simple_calls = []
        fake_csample = types.ModuleType("comfy.sample")
        fake_csample.sample_custom = lambda m, n, cfg, smp, sigmas, p, ng, lat, **kw: (
            custom_calls.append({"sampler": smp, "sigmas": sigmas.detach().cpu().tolist(), "cfg": cfg, "seed": kw.get("seed")}) or lat
        )
        fake_csample.sample = lambda m, n, steps, cfg, sname, sched, p, ng, lat, **kw: (
            simple_calls.append({"steps": steps, "scheduler": sched, "denoise": kw.get("denoise")}) or lat
        )
        fake_csamplers = types.ModuleType("comfy.samplers")
        fake_csamplers.ksampler = lambda name: f"ksampler:{name}"

        class _ShiftModelPatcher(_FakeModelPatcher):
            def __init__(self, inner, shift_val):
                super().__init__(inner)
                self._ms = SimpleNamespace(shift=shift_val)

            def get_model_object(self, key):
                if key == "model_sampling":
                    return self._ms
                return None

        fake_comfy = types.ModuleType("comfy")
        fake_comfy.sample = fake_csample
        fake_comfy.samplers = fake_csamplers
        h3_shift_mp = _ShiftModelPatcher(SimpleNamespace(), 12.0)
        low_shift_mp = _ShiftModelPatcher(SimpleNamespace(), 1.0)
        lat_dummy = torch.zeros((1, 24, 2, 8, 8), dtype=torch.float32)
        with mock.patch.dict(
            sys.modules,
            {"comfy": fake_comfy, "comfy.sample": fake_csample, "comfy.samplers": fake_csamplers},
        ):
            refine_mod._run_euler_low_denoise(h3_shift_mp, lat_dummy, pos, [], steps=2, denoise=0.30, cfg=1.0, seed=42)
            refine_mod._run_euler_low_denoise(h3_shift_mp, lat_dummy, pos, [], steps=4, denoise=0.30, cfg=1.0, seed=42)
            refine_mod._run_euler_low_denoise(h3_shift_mp, lat_dummy, pos, [], steps=2, denoise=0.35, cfg=1.0, seed=42)
            refine_mod._run_euler_low_denoise(h3_shift_mp, lat_dummy, pos, [], steps=2, denoise=0.70, cfg=1.0, seed=42)
            refine_mod._run_euler_low_denoise(low_shift_mp, lat_dummy, pos, [], steps=2, denoise=0.30, cfg=1.0, seed=42)

        self.assertEqual(len(custom_calls), 4)
        self.assertEqual(custom_calls[0]["sampler"], "ksampler:euler")
        s2 = custom_calls[0]["sigmas"]
        self.assertEqual(len(s2), 3)
        self.assertAlmostEqual(s2[0], 0.30, places=5)
        self.assertAlmostEqual(s2[1], 0.30 * 0.48, places=5)
        self.assertAlmostEqual(s2[2], 0.0, places=5)
        s4 = custom_calls[1]["sigmas"]
        self.assertEqual(len(s4), 5)
        self.assertAlmostEqual(s4[0], 0.30, places=5)
        self.assertAlmostEqual(s4[-1], 0.0, places=5)
        self.assertTrue(all(s4[i] > s4[i + 1] for i in range(len(s4) - 1)))
        s2_35 = custom_calls[2]["sigmas"]
        self.assertAlmostEqual(s2_35[0], 0.35, places=5)
        self.assertAlmostEqual(s2_35[1], 0.35 * 0.48, places=5)
        self.assertAlmostEqual(s2_35[2], 0.0, places=5)
        s2_70 = custom_calls[3]["sigmas"]
        self.assertAlmostEqual(s2_70[0], 0.45, places=5)
        self.assertEqual(len(simple_calls), 1)
        self.assertEqual(simple_calls[0]["scheduler"], "simple")
        self.assertAlmostEqual(simple_calls[0]["denoise"], 0.30, places=5)

        # (d) Tiny far-shot face (28px) with high discrete pixel-grid Laplacian MUST keep alpha ~= 1.0
        #     (never crushed to 0.30 by alpha_sharp), while 207px crisp close-up still skips (< 0.03).
        tiny_vid = np.full((6, 768, 1344, 3), 0.45, dtype=np.float32)
        tiny_vid[:, 100:128, 200:228, :] = _make_crisp_patch(28, 28)[None, ...]
        tiny_boxes = np.tile(np.array([[200.0, 100.0, 28.0, 28.0]], dtype=np.float32), (6, 1))
        tiny_rects = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (6, 1))
        t_px, t_sharp, t_alpha = refine_mod._compute_adaptive_alpha(
            tiny_vid, tiny_boxes, tiny_rects, src_h=768, src_w=1344
        )
        self.assertLess(float(t_px[0]), 40.0)
        self.assertGreater(float(t_sharp[0]), refine_mod.ADAPTIVE_SHARP_CRISP)
        self.assertGreaterEqual(float(t_alpha.min()), 0.99)

        close_vid = np.full((6, 768, 1344, 3), 0.45, dtype=np.float32)
        close_vid[:, 100:308, 200:408, :] = _make_crisp_patch(208, 208)[None, ...]
        close_boxes = np.tile(np.array([[200.0, 100.0, 208.0, 208.0]], dtype=np.float32), (6, 1))
        _, _, c_alpha = refine_mod._compute_adaptive_alpha(
            close_vid, close_boxes, tiny_rects, src_h=768, src_w=1344
        )
        self.assertLess(float(c_alpha.max()), 0.03)

        # (c) Single-shot far-to-close walk-in (1 track, 0 external refs) binds intra-track crisp t_star anchor,
        #     while a constant small-face single-shot track keeps anchor_crop=None.
        walk_vid = np.full((12, 256, 256, 3), 0.45, dtype=np.float32)
        pa_small = _make_person_portrait(56, "A", sharp=False)
        pa_large = _make_person_portrait(160, "A", sharp=True)
        boxes_w = np.zeros((12, 4), dtype=np.float32)
        rects_w = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (12, 1))
        for fi in range(6):
            walk_vid[fi, 100:156, 100:156, :] = pa_small
            boxes_w[fi] = [100.0, 100.0, 56.0, 56.0]
        for fi in range(6, 12):
            walk_vid[fi, 48:208, 48:208, :] = pa_large
            boxes_w[fi] = [48.0, 48.0, 160.0, 160.0]
        track_walk = _make_track_custom(12, 256, 256, boxes_w, rects_w)

        static_vid = np.full((12, 256, 256, 3), 0.45, dtype=np.float32)
        boxes_st = np.zeros((12, 4), dtype=np.float32)
        for fi in range(12):
            static_vid[fi, 100:156, 100:156, :] = pa_small
            boxes_st[fi] = [100.0, 100.0, 56.0, 56.0]
        track_static = _make_track_custom(12, 256, 256, boxes_st, rects_w)

        h3_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3"})())
        h3_vae = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones((1, 24, 2, 8, 8), dtype=torch.float32),
            decode=lambda z: torch.full((22, 256, 256, 3), 0.5, dtype=torch.float32),
        )
        seen_walk = []
        seen_static = []
        orig_h3_ref = refine_mod.MiniMaxH3RefineAdapter.refine_crop_sequence
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            mock.patch.object(
                refine_mod.MiniMaxH3RefineAdapter,
                "refine_crop_sequence",
                new=lambda self_ad, *a, **kw: (seen_walk.append(kw.get("anchor_crop")) or orig_h3_ref(self_ad, *a, **kw)),
            ),
        ):
            node.refine(torch.from_numpy(walk_vid), track_walk, h3_mp, h3_vae, pos, steps=1, denoise=0.30, canvas_size=256)
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            mock.patch.object(
                refine_mod.MiniMaxH3RefineAdapter,
                "refine_crop_sequence",
                new=lambda self_ad, *a, **kw: (seen_static.append(kw.get("anchor_crop")) or orig_h3_ref(self_ad, *a, **kw)),
            ),
        ):
            node.refine(torch.from_numpy(static_vid), track_static, h3_mp, h3_vae, pos, steps=1, denoise=0.30, canvas_size=256)
        self.assertEqual(len(seen_walk), 1)
        self.assertIsNotNone(seen_walk[0], "Single-shot walk-in must bind its own crisp close-up t_star anchor")
        self.assertEqual(len(seen_static), 1)
        self.assertIsNone(seen_static[0], "Constant small-face single-shot track must not self-anchor")

    def test_onnx_cuda_priority_dynamic_multibatch_and_plausible_kpts_filter(self):
        # 1) _load_onnx_detector prefers CUDAExecutionProvider when available and falls back to CPU on init failure
        seen_provider_calls = []

        class _FakeSession:
            def __init__(self, path, providers=None, fail_cuda=False, fail_tuple_opts=False):
                seen_provider_calls.append(list(providers or []))
                has_cuda_tuple = any(isinstance(p, tuple) and p[0] == "CUDAExecutionProvider" for p in (providers or []))
                has_cuda = any(
                    (p == "CUDAExecutionProvider") or (isinstance(p, tuple) and p[0] == "CUDAExecutionProvider")
                    for p in (providers or [])
                )
                if fail_tuple_opts and has_cuda_tuple:
                    raise RuntimeError("older ORT rejects tuple provider options")
                if fail_cuda and has_cuda:
                    raise RuntimeError("CUDA provider init unavailable")
                self._providers = [
                    p[0] if isinstance(p, tuple) else p
                    for p in (providers or ["CPUExecutionProvider"])
                ]

            def get_providers(self):
                return list(self._providers)

            def get_inputs(self):
                return [SimpleNamespace(name="input.1", shape=[None, 3, 64, 64])]

            def get_outputs(self):
                return [SimpleNamespace(name=f"out_{i}") for i in range(9)]

        with tempfile.TemporaryDirectory() as tmp:
            onnx_file = Path(tmp) / "2.5g_bnkps.onnx"
            onnx_file.write_bytes(b"FAKE_SCRFD")

            detect_mod.clear_detector_cache()
            fake_ort_cuda = SimpleNamespace(
                get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
                InferenceSession=lambda p, providers=None: _FakeSession(p, providers=providers, fail_cuda=False),
            )
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_cuda}):
                entry_cuda = detect_mod._load_onnx_detector(str(onnx_file))
            self.assertTrue(entry_cuda["using_cuda"])
            self.assertEqual(entry_cuda["active_provider"], "CUDAExecutionProvider")
            self.assertEqual(len(seen_provider_calls[-1]), 2)
            self.assertIsInstance(seen_provider_calls[-1][0], tuple)
            self.assertEqual(seen_provider_calls[-1][0][0], "CUDAExecutionProvider")
            self.assertEqual(seen_provider_calls[-1][0][1].get("cudnn_conv_algo_search"), "HEURISTIC")
            self.assertEqual(seen_provider_calls[-1][0][1].get("do_copy_in_default_stream"), "1")
            self.assertEqual(seen_provider_calls[-1][1], "CPUExecutionProvider")

            # Fallback tier 1: older ORT rejects tuple provider options -> falls back to plain CUDA string
            detect_mod.clear_detector_cache()
            seen_provider_calls.clear()
            fake_ort_plain_cuda = SimpleNamespace(
                get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
                InferenceSession=lambda p, providers=None: _FakeSession(
                    p, providers=providers, fail_cuda=False, fail_tuple_opts=True
                ),
            )
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_plain_cuda}):
                entry_plain = detect_mod._load_onnx_detector(str(onnx_file))
            self.assertTrue(entry_plain["using_cuda"])
            self.assertEqual(entry_plain["active_provider"], "CUDAExecutionProvider")
            self.assertEqual(len(seen_provider_calls), 2)
            self.assertIsInstance(seen_provider_calls[0][0], tuple)
            self.assertEqual(seen_provider_calls[1], ["CUDAExecutionProvider", "CPUExecutionProvider"])

            # Fallback tier 2: both tuple CUDA and plain CUDA raise -> falls back to CPUExecutionProvider
            detect_mod.clear_detector_cache()
            seen_provider_calls.clear()
            fake_ort_fb = SimpleNamespace(
                get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
                InferenceSession=lambda p, providers=None: _FakeSession(p, providers=providers, fail_cuda=True),
            )
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_fb}):
                entry_fb = detect_mod._load_onnx_detector(str(onnx_file))
            self.assertFalse(entry_fb["using_cuda"])
            self.assertEqual(entry_fb["active_provider"], "CPUExecutionProvider")
            self.assertEqual(len(seen_provider_calls), 3)
            self.assertEqual(seen_provider_calls[1], ["CUDAExecutionProvider", "CPUExecutionProvider"])
            self.assertEqual(seen_provider_calls[2], ["CPUExecutionProvider"])
            detect_mod.clear_detector_cache()

        # 2) Dynamic multi-batch SCRFD (B=32 CUDA / B=16 CPU) with 2D flattened [B * anchors, C] outputs
        #    AND static B=1 fallback
        in_h, in_w = 64, 64

        def _make_scrfd_batch_session(mode="2d_flat"):
            batch_sizes = []

            def _run(_out_names, feed):
                blob = next(iter(feed.values()))
                cur_b = int(blob.shape[0])
                batch_sizes.append(cur_b)
                if mode == "fail_gt1" and cur_b > 1:
                    raise RuntimeError("dynamic batch unsupported at runtime")
                outs = []
                for s in (8, 16, 32):
                    n_per = (in_h // s) * (in_w // s) * 2
                    if mode == "3d_batched":
                        sc = np.zeros((cur_b, n_per, 1), dtype=np.float32)
                        bb = np.ones((cur_b, n_per, 4), dtype=np.float32)
                        kp = np.zeros((cur_b, n_per, 10), dtype=np.float32)
                        if s == 8:
                            idx = (4 * (in_w // s) + 4) * 2
                            sc[:, idx, 0] = 0.92
                            bb[:, idx, :] = [1.5, 1.5, 1.5, 1.5]
                            kp[:, idx, :] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.0, -0.4, 0.5, 0.4, 0.5]
                    else:
                        sc = np.zeros((cur_b * n_per, 1), dtype=np.float32)
                        bb = np.ones((cur_b * n_per, 4), dtype=np.float32)
                        kp = np.zeros((cur_b * n_per, 10), dtype=np.float32)
                        if s == 8:
                            idx = (4 * (in_w // s) + 4) * 2
                            for bi in range(cur_b):
                                row = bi * n_per + idx
                                sc[row, 0] = 0.92
                                bb[row] = [1.5, 1.5, 1.5, 1.5]
                                kp[row] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.0, -0.4, 0.5, 0.4, 0.5]
                    outs.extend([sc, bb, kp])
                return outs

            return SimpleNamespace(run=_run), batch_sizes

        frames_40 = np.full((40, 64, 64, 3), 0.4, dtype=np.float32)
        idxs_40 = list(range(40))

        # CUDA dynamic batch -> B=32 then B=8
        sess_cuda, bs_cuda = _make_scrfd_batch_session("2d_flat")
        dets_cuda, has_k = detect_mod._run_onnx_on_frames(
            {"kind": "ort", "backend": "onnx_scrfd", "session": sess_cuda, "input_name": "x", "input_shape": ["batch", 3, 64, 64], "using_cuda": True},
            frames_40,
            idxs_40,
            0.5,
        )
        self.assertEqual(bs_cuda, [32, 8])
        self.assertEqual(len(dets_cuda), 40)
        self.assertTrue(has_k)
        self.assertEqual([d["frame_index"] for d in dets_cuda], idxs_40)

        # CPU dynamic batch with 3D [B, anchors, C] -> B=16, 16, 8
        sess_cpu, bs_cpu = _make_scrfd_batch_session("3d_batched")
        dets_cpu, _ = detect_mod._run_onnx_on_frames(
            {"kind": "ort", "backend": "onnx_scrfd", "session": sess_cpu, "input_name": "x", "input_shape": [None, 3, 64, 64], "using_cuda": False},
            frames_40,
            idxs_40,
            0.5,
        )
        self.assertEqual(bs_cpu, [16, 16, 8])
        self.assertEqual(len(dets_cpu), 40)

        # Static B=1 model stays strictly B=1
        sess_b1, bs_b1 = _make_scrfd_batch_session("2d_flat")
        dets_b1, _ = detect_mod._run_onnx_on_frames(
            {"kind": "ort", "backend": "onnx_scrfd", "session": sess_b1, "input_name": "x", "input_shape": [1, 3, 64, 64], "using_cuda": True},
            frames_40[:5],
            list(range(5)),
            0.5,
        )
        self.assertEqual(bs_b1, [1, 1, 1, 1, 1])
        self.assertEqual(len(dets_b1), 5)

        # Dynamic-labeled model that raises on B>1 cleanly falls back to B=1
        sess_rt_fb, bs_rt_fb = _make_scrfd_batch_session("fail_gt1")
        entry_rt_fb = {
            "kind": "ort", "backend": "onnx_scrfd", "session": sess_rt_fb,
            "input_name": "x", "input_shape": [-1, 3, 64, 64], "using_cuda": True,
        }
        dets_rt_fb, _ = detect_mod._run_onnx_on_frames(entry_rt_fb, frames_40[:4], list(range(4)), 0.5)
        self.assertEqual(bs_rt_fb, [4, 1, 1, 1, 1])
        self.assertFalse(entry_rt_fb["dynamic_batch_ok"])
        self.assertEqual(len(dets_rt_fb), 4)

        # 3) _is_plausible_face_kpts rejects back-of-head / collapsed / drifted FPs while keeping 24px frontal & profile faces
        small_box = (100.0, 100.0, 124.0, 128.0)  # 24x28px distant face
        frontal_24 = np.array([106, 110, 118, 110, 112, 116, 107, 122, 117, 122], dtype=np.float32)
        profile_24 = np.array([113, 110, 116, 110, 120, 116, 114, 122, 117, 122], dtype=np.float32)
        self.assertTrue(detect_mod._is_plausible_face_kpts(small_box, frontal_24))
        self.assertTrue(detect_mod._is_plausible_face_kpts(small_box, profile_24))

        back_head_inverted = np.array([106, 124, 118, 124, 112, 116, 107, 108, 117, 108], dtype=np.float32)
        collapsed_cluster = np.array([112.0, 114.0, 112.5, 114.0, 112.2, 114.3, 112.1, 114.5, 112.4, 114.5], dtype=np.float32)
        wild_oob_3pts = np.array([60.0, 60.0, 160.0, 60.0, 112.0, 114.0, 160.0, 160.0, 116.0, 122.0], dtype=np.float32)
        self.assertFalse(detect_mod._is_plausible_face_kpts(small_box, back_head_inverted))
        self.assertFalse(detect_mod._is_plausible_face_kpts(small_box, collapsed_cluster))
        self.assertFalse(detect_mod._is_plausible_face_kpts(small_box, wild_oob_3pts))

        packed = detect_mod._validate_and_pack_dets(
            np.array([small_box, [200.0, 100.0, 224.0, 128.0], [300.0, 100.0, 324.0, 128.0]], dtype=np.float32),
            np.array([0.91, 0.89, 0.88], dtype=np.float32),
            [frontal_24, back_head_inverted + np.tile([100.0, 0.0], 5), collapsed_cluster + np.tile([200.0, 0.0], 5)],
            frame_index=0,
            conf_thresh=0.5,
        )
        self.assertEqual(len(packed), 1)
        self.assertAlmostEqual(packed[0]["x0"], 100.0, places=3)

        # 4) Fast H>=256, W>=256 _detect_shot_cuts (spatial ::2 pre-slice) preserves exact cut detection
        vid_hd = _make_three_shot_video(frames_per_shot=12, h=256, w=320)
        self.assertEqual(detect_mod._detect_shot_cuts(vid_hd), [(0, 12), (12, 24), (24, 36)])

    def test_active_span_crop_adaptive_canvas_vram_chunks_and_small_face_unsharp(self):
        # 1) _find_active_spans merges gaps <= 16, separates gaps > 16, and pads +-4 clamped to [0, N)
        a_vec = np.zeros(120, dtype=np.float32)
        a_vec[10:20] = 0.8
        a_vec[35:45] = 0.8  # gap=15 <= 16 -> merges with [10,20) into [6, 49)
        a_vec[75:85] = 0.8  # gap=30 > 16 -> separate span [71, 89)
        self.assertEqual(
            refine_mod._find_active_spans(a_vec, thresh=refine_mod.ADAPTIVE_SKIP_ALPHA, pad=4, merge_gap=16),
            [(6, 49), (71, 89)],
        )

        # 2) 4-tier VRAM-aware chunk budgets: <7G->39, [7G,16G)->65(H3:56), [16G,22G)->129(H3:124), >=22G->full(365->328 in 1 chunk)
        low_wins = refine_mod._plan_temporal_chunks(328, 365, 9, (17, 5, 5), free_vram_bytes=5 * 1024**3)
        self.assertTrue(all((we - ws) <= 39 for ws, we, _ in low_wins))
        mid_wins = refine_mod._plan_temporal_chunks(328, 365, 9, (17, 5, 5), free_vram_bytes=10 * 1024**3)
        self.assertGreater(len(mid_wins), 1)
        self.assertTrue(all((we - ws) <= 56 for ws, we, _ in mid_wins))
        tight_hi_wins = refine_mod._plan_temporal_chunks(328, 365, 9, (17, 5, 5), free_vram_bytes=18 * 1024**3)
        self.assertGreater(len(tight_hi_wins), 1)
        self.assertTrue(all((we - ws) <= 124 for ws, we, _ in tight_hi_wins))
        self.assertEqual(
            refine_mod._plan_temporal_chunks(328, 365, 9, (17, 5, 5), free_vram_bytes=40 * 1024**3),
            [(0, 328, 0)],
        )

        # 3) _resolve_span_canvas_size: spatial_compression>=16 floors at 384 (never 320); <=8 allows 320
        self.assertEqual(
            refine_mod._resolve_span_canvas_size(512, np.array([48.0, 62.0]), np.array([0.9, 0.8]), adaptive_denoise=True, spatial_compression=16)[0],
            384,
        )
        self.assertEqual(
            refine_mod._resolve_span_canvas_size(512, np.array([48.0, 62.0]), np.array([0.9, 0.8]), adaptive_denoise=True, spatial_compression=8)[0],
            320,
        )
        self.assertEqual(
            refine_mod._resolve_span_canvas_size(512, np.array([92.0, 118.0]), np.array([0.6, 0.5]), adaptive_denoise=True, spatial_compression=8)[0],
            384,
        )
        self.assertEqual(
            refine_mod._resolve_span_canvas_size(512, np.array([140.0, 155.0]), np.array([0.3, 0.2]), adaptive_denoise=True, spatial_compression=16)[0],
            512,
        )
        self.assertEqual(
            refine_mod._resolve_span_canvas_size(512, np.array([48.0]), np.array([0.9]), adaptive_denoise=False, spatial_compression=8)[0],
            512,
        )

        # 4) End-to-end active-span cropping + adaptive canvas_size (320/384/512) + <80px mild unsharp
        fake_lib = _make_fake_57_lib()
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_mp = _FakeModelPatcher(type("QFWanModel", (), {"_TAG": "WAN"})())

        def _make_edge_crop(n, h, w):
            arr = np.full((n, h, w, 3), 0.35, dtype=np.float32)
            arr[:, :, w // 2 :, :] = 0.65
            return torch.from_numpy(arr)

        wan_vae_edge = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, max(1, (int(x.shape[0]) - 1) // 4 + 1), int(x.shape[1]) // 8, int(x.shape[2]) // 8), dtype=torch.float32),
            decode=lambda z: _make_edge_crop(max(1, (int(z.shape[2]) - 1) * 4 + 1), int(z.shape[3]) * 8, int(z.shape[4]) * 8),
        )

        # 120-frame video on 512x512: frames 0..19 small 48px blurry face, frames 20..119 crisp 180px close-up
        # Active-span MUST skip cropping/refining ~95 trailing crisp frames AND shrink canvas 512 -> 320!
        vid_120 = np.full((120, 512, 512, 3), 0.45, dtype=np.float32)
        yy_c, xx_c = np.mgrid[0:180, 0:180]
        crisp_180 = np.repeat((((yy_c // 2 + xx_c // 2) % 2).astype(np.float32) * 0.6 + 0.2)[..., None], 3, axis=-1)
        vid_120[20:, 100:280, 100:280, :] = crisp_180[None, ...]
        boxes_120 = np.zeros((120, 4), dtype=np.float32)
        rects_120 = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (120, 1))
        boxes_120[:20] = [200.0, 200.0, 48.0, 48.0]
        boxes_120[20:] = [100.0, 100.0, 180.0, 180.0]
        track_120 = {
            "schema_version": 1, "kind": "face", "num_frames": 120, "src_size": (512, 512), "num_tracks": 1,
            "crop_boxes": boxes_120[None, ...], "region_rects_norm": rects_120[None, ...],
            "frame_weights": np.ones((1, 120), dtype=np.float32), "roll_angles": np.zeros((1, 120), dtype=np.float32),
            "track_areas": [32400.0],
        }
        vid_120_t = torch.from_numpy(vid_120.copy())
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            fake_lib._state["crop_calls"].clear()
            fake_lib._state["stitch_calls"].clear()
            (out_120,) = node.refine(
                vid_120_t, track_120, wan_mp, wan_vae_edge, pos,
                steps=2, denoise=0.30, de_shine=0.0, adaptive_denoise=True, canvas_size=512, identity_anchor=False,
            )
        self.assertEqual(len(fake_lib._state["crop_calls"]), 1)
        self.assertLess(fake_lib._state["crop_calls"][0]["num_frames"], 35)
        self.assertEqual(fake_lib._state["crop_calls"][0]["canvas_h"], 320)
        self.assertEqual(fake_lib._state["crop_calls"][0]["canvas_w"], 320)
        self.assertEqual(float((out_120[35:] - vid_120_t[35:]).abs().max().item()), 0.0)

        # End-to-end 16x spatial VAE (MiniMax-H3) MUST clamp small <80px face canvas at 384 (never 320)
        h3_mp_16 = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3"})())
        h3_vae_16 = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones((1, 24, 2 + max(0, (int(x.shape[0]) - 5) // 17) * 5, int(x.shape[1]) // 16, int(x.shape[2]) // 16), dtype=torch.float32),
            decode=lambda z: _make_edge_crop(5 + max(0, (int(z.shape[2]) - 2) // 5) * 17, int(z.shape[3]) * 16, int(z.shape[4]) * 16),
        )
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=40 * 1024**3),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            fake_lib._state["crop_calls"].clear()
            node.refine(
                vid_120_t, track_120, h3_mp_16, h3_vae_16, pos,
                steps=2, denoise=0.35, de_shine=0.0, adaptive_denoise=True, canvas_size=512, identity_anchor=False,
            )
        self.assertEqual(fake_lib._state["crop_calls"][0]["canvas_h"], 384)
        self.assertEqual(fake_lib._state["crop_calls"][0]["canvas_w"], 384)

        # Mild 3x3 unsharp (strength=0.15) enhances step edge contrast strictly within [0, 1]
        step_crop = _make_edge_crop(2, 32, 32).numpy()
        sharp_crop = refine_mod._apply_mild_unsharp_3x3(step_crop, strength=0.15)
        self.assertGreater(float(sharp_crop[0, 16, 16, 0] - sharp_crop[0, 16, 15, 0]), float(step_crop[0, 16, 16, 0] - step_crop[0, 16, 15, 0]))
        self.assertGreaterEqual(float(sharp_crop.min()), 0.0)
        self.assertLessEqual(float(sharp_crop.max()), 1.0)

    def test_ghost_frame_zero_weight_skipped_by_active_span(self):
        fake_lib = _make_fake_57_lib()
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_mp = _FakeModelPatcher(type("QFWanModel", (), {"_TAG": "WAN"})())
        dit_calls = [0]
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, max(1, (int(x.shape[0]) - 1) // 4 + 1), int(x.shape[1]) // 8, int(x.shape[2]) // 8), dtype=torch.float32),
            decode=lambda z: torch.full((max(1, (int(z.shape[2]) - 1) * 4 + 1), int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3), 0.60, dtype=torch.float32),
        )

        # 1) 160f video: track visible ONLY on frames 0..39 (w=1.0), ghost on frames 40..159 (w=0.0 with frozen 27px box!)
        n_tot = 160
        vid_g = torch.full((n_tot, 256, 256, 3), 0.45, dtype=torch.float32)
        boxes_g = np.tile(np.array([[100.0, 100.0, 27.0, 27.0]], dtype=np.float32), (n_tot, 1))
        rects_g = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (n_tot, 1))
        weights_g = np.zeros((1, n_tot), dtype=np.float32)
        weights_g[0, :40] = 1.0
        track_g = {
            "schema_version": 1, "kind": "face", "num_frames": n_tot, "src_size": (256, 256), "num_tracks": 1,
            "crop_boxes": boxes_g[None, ...], "region_rects_norm": rects_g[None, ...],
            "frame_weights": weights_g, "roll_angles": np.zeros((1, n_tot), dtype=np.float32),
            "track_areas": [729.0],
        }
        # _find_active_spans must stop strictly at 40 without padding into ghost frames 40..159
        self.assertEqual(
            refine_mod._find_active_spans(np.ones(n_tot, dtype=np.float32), thresh=0.08, pad=4, merge_gap=16, frame_weights=weights_g[0]),
            [(0, 40)],
        )
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3),
            mock.patch.object(
                refine_mod,
                "_run_euler_low_denoise",
                side_effect=lambda wm, lat, pc, nc, **kw: (dit_calls.__setitem__(0, dit_calls[0] + 1) or lat),
            ),
        ):
            fake_lib._state["crop_calls"].clear()
            fake_lib._state["stitch_calls"].clear()
            (out_g,) = node.refine(
                vid_g, track_g, wan_mp, wan_vae, pos,
                steps=2, denoise=0.30, de_shine=0.0, adaptive_denoise=True, chunk_frames=49, overlap_frames=9, canvas_size=512, identity_anchor=False,
            )
        self.assertEqual(dit_calls[0], 1, "Ghost tail 40..159 must NOT trigger extra DiT chunks")
        self.assertEqual(len(fake_lib._state["crop_calls"]), 1)
        self.assertEqual(fake_lib._state["crop_calls"][0]["num_frames"], 40)
        self.assertEqual(fake_lib._state["crop_calls"][0]["canvas_h"], 512, "<48px auto enters redraw (>=512)")
        self.assertEqual(float((out_g[40:] - vid_g[40:]).abs().max().item()), 0.0)

        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            fake_lib._state["crop_calls"].clear()
            node.refine(
                vid_g, track_g, wan_mp, wan_vae, pos,
                steps=2, denoise=0.30, de_shine=0.0, adaptive_denoise=True,
                chunk_frames=49, overlap_frames=9, canvas_size=512, identity_anchor=False, refine_mode="refine",
            )
        self.assertEqual(fake_lib._state["crop_calls"][0]["canvas_h"], 320, "explicit refine keeps 320 floor")

        # 2) All-ghost track (frame_weights==0 everywhere despite 27px box) -> 0ms zero-copy passthrough
        dit_calls[0] = 0
        fake_lib._state["crop_calls"].clear()
        fake_lib._state["stitch_calls"].clear()
        track_all_ghost = dict(track_g, frame_weights=np.zeros((1, n_tot), dtype=np.float32))
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(
                refine_mod,
                "_run_euler_low_denoise",
                side_effect=lambda wm, lat, pc, nc, **kw: (dit_calls.__setitem__(0, dit_calls[0] + 1) or lat),
            ),
        ):
            (out_ag,) = node.refine(
                vid_g, track_all_ghost, wan_mp, wan_vae, pos,
                steps=2, denoise=0.30, de_shine=0.0, adaptive_denoise=True, canvas_size=512, identity_anchor=False,
            )
        self.assertIs(out_ag, vid_g)
        self.assertEqual(dit_calls[0], 0)
        self.assertEqual(len(fake_lib._state["crop_calls"]), 0)
        self.assertEqual(len(fake_lib._state["stitch_calls"]), 0)

    def test_torch_batched_letterbox_zero_full_copy_and_tiny_fp_conf_guard(self):
        # 1) _load_onnx_detector records active_provider and NEVER selects TensorrtExecutionProvider
        seen_provs = []

        class _FakeTrtAwareSess:
            def __init__(self, path, providers=None):
                seen_provs.append(list(providers or []))
                self._p = list(providers or ["CPUExecutionProvider"])

            def get_providers(self):
                return list(self._p)

            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[None, 3, 64, 64])]

            def get_outputs(self):
                return [SimpleNamespace(name=f"o{i}") for i in range(9)]

        with tempfile.TemporaryDirectory() as tmp:
            onnx_f = Path(tmp) / "2.5g_bnkps.onnx"
            onnx_f.write_bytes(b"FAKE")
            detect_mod.clear_detector_cache()
            fake_ort = SimpleNamespace(
                get_available_providers=lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
                InferenceSession=lambda p, providers=None: _FakeTrtAwareSess(p, providers=providers),
            )
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                ent = detect_mod._load_onnx_detector(str(onnx_f))
            self.assertEqual(ent["active_provider"], "CUDAExecutionProvider")
            self.assertNotIn("TensorrtExecutionProvider", [detect_mod._provider_name(p) for p in seen_provs[-1]])
            self.assertEqual([detect_mod._provider_name(p) for p in seen_provs[-1]], ["CUDAExecutionProvider", "CPUExecutionProvider"])
            self.assertIsInstance(seen_provs[-1][0], tuple)
            self.assertEqual(seen_provs[-1][0][1].get("cudnn_conv_algo_search"), "HEURISTIC")
            detect_mod.clear_detector_cache()

        # 2) _prepare_onnx_batch_blob on torch.Tensor slices only batch_indices and uses batched torch interpolate
        vid_t = torch.linspace(0.1, 0.9, 20 * 128 * 192 * 3, dtype=torch.float32).reshape(20, 128, 192, 3)
        blob, sc = detect_mod._prepare_onnx_batch_blob(vid_t, [0, 4, 8, 19], in_h=64, in_w=64, backend="onnx_scrfd")
        self.assertEqual(blob.shape, (4, 3, 64, 64))
        self.assertEqual(blob.dtype, np.float32)
        self.assertAlmostEqual(sc, 64.0 / 192.0, places=5)
        self.assertTrue(np.all(np.isfinite(blob)))
        # NaN in sampled frame rejected fail-closed
        bad_t = vid_t.clone()
        bad_t[4, 10, 10, 0] = float("nan")
        with self.assertRaises(ValueError):
            detect_mod._prepare_onnx_batch_blob(bad_t, [0, 4], in_h=64, in_w=64, backend="onnx_scrfd")

        # 3) QuantFuncFaceDetect.detect avoids full-video _images_to_rgb_f32 copy when given torch.Tensor
        fake_lib = _make_fake_57_lib()
        det_node = detect_mod.QuantFuncFaceDetect()
        with (
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("mock/2.5g_bnkps.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value={"backend": "onnx_scrfd", "active_provider": "CUDAExecutionProvider"}),
            mock.patch.object(detect_mod, "_images_to_rgb_f32", side_effect=AssertionError("must not copy full video")),
            mock.patch.object(detect_mod, "_run_onnx_on_frames", return_value=([], False)),
        ):
            (trk,) = det_node.detect(vid_t, detector="2.5g_bnkps.onnx", detect_stride=4, shot_cut_detect=True)
        self.assertEqual(trk["meta"].get("provider"), "CUDAExecutionProvider")

        # 4) Tiny (<40x40) detection lacking valid eye-separation/5pt geometry needs conf >= 0.42
        tiny_box = (100.0, 100.0, 128.0, 130.0)  # 28x30 = 840 < 1600
        noisy_kpts = np.array([120, 110, 108, 110, 114, 116, 109, 124, 119, 124], dtype=np.float32)
        clear_kpts = np.array([108, 110, 120, 110, 114, 116, 109, 124, 119, 124], dtype=np.float32)
        res_very_weak_noisy = detect_mod._validate_and_pack_dets(
            np.array([tiny_box], dtype=np.float32), np.array([0.39], dtype=np.float32), [noisy_kpts], frame_index=0, conf_thresh=0.35
        )
        res_very_weak_clear = detect_mod._validate_and_pack_dets(
            np.array([tiny_box], dtype=np.float32), np.array([0.39], dtype=np.float32), [clear_kpts], frame_index=0, conf_thresh=0.35
        )
        res_mid_noisy = detect_mod._validate_and_pack_dets(
            np.array([tiny_box], dtype=np.float32), np.array([0.45], dtype=np.float32), [noisy_kpts], frame_index=0, conf_thresh=0.35
        )
        self.assertEqual(len(res_very_weak_noisy), 0)
        self.assertEqual(len(res_very_weak_clear), 1)
        self.assertEqual(len(res_mid_noisy), 1)

    def test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding(self):
        # 1) Vectorized CPU & torch scatter_add_ soft 16-bin quadrant histograms match nested-loop reference (< 1e-6)
        rng = np.random.default_rng(2026)
        for th, tw in ((64, 64), (65, 67)):
            thumb = rng.uniform(0.0, 1.0, size=(36, th, tw, 3)).astype(np.float32)
            # Inject 2 crisp shot cuts at frames 12 and 24 so cut-frame parity is also verified
            thumb[:12] = np.clip(thumb[:12] * 0.25 + np.array([0.7, 0.1, 0.1], dtype=np.float32), 0.0, 1.0)
            thumb[12:24] = np.clip(thumb[12:24] * 0.25 + np.array([0.1, 0.7, 0.1], dtype=np.float32), 0.0, 1.0)
            thumb[24:] = np.clip(thumb[24:] * 0.25 + np.array([0.1, 0.1, 0.7], dtype=np.float32), 0.0, 1.0)
            mh, mw = th // 2, tw // 2
            quad_slices = (
                (slice(0, mh), slice(0, mw)),
                (slice(0, mh), slice(mw, tw)),
                (slice(mh, th), slice(0, mw)),
                (slice(mh, th), slice(mw, tw)),
            )

            # Nested-loop reference implementation
            hist_bins = 16
            pos = thumb * float(hist_bins - 1)
            lo = np.minimum(np.floor(pos).astype(np.int32), hist_bins - 2)
            hi = lo + 1
            w_hi = pos - lo.astype(np.float32)
            w_lo = 1.0 - w_hi
            ref_hists = np.empty((36, 4, 3, hist_bins), dtype=np.float32)
            for q_idx, (ys, xs) in enumerate(quad_slices):
                q_lo, q_hi = lo[:, ys, xs, :], hi[:, ys, xs, :]
                q_w_lo, q_w_hi = w_lo[:, ys, xs, :], w_hi[:, ys, xs, :]
                inv_qpix = 1.0 / float(q_lo.shape[1] * q_lo.shape[2])
                for t in range(36):
                    for c in range(3):
                        ref_hists[t, q_idx, c] = (
                            np.bincount(q_lo[t, :, :, c].ravel(), weights=q_w_lo[t, :, :, c].ravel(), minlength=hist_bins)
                            + np.bincount(q_hi[t, :, :, c].ravel(), weights=q_w_hi[t, :, :, c].ravel(), minlength=hist_bins)
                        ).astype(np.float32) * inv_qpix

            cpu_vec_hists = detect_mod._compute_quad_hists_cpu(thumb, quad_slices, hist_bins=hist_bins)
            torch_hists, dp1_t, dp2_t, _thumb_t = detect_mod._compute_shot_metrics_torch(
                torch.from_numpy(thumb), quad_slices, hist_bins=hist_bins, device="cpu", torch_mod=torch
            )
            self.assertLess(float(np.max(np.abs(cpu_vec_hists - ref_hists))), 1e-6)
            self.assertLess(float(np.max(np.abs(torch_hists - ref_hists))), 1e-6)
            ref_dp1 = np.zeros((36,), dtype=np.float64)
            ref_dp1[1:] = np.mean(np.abs(thumb[1:] - thumb[:-1]), axis=(1, 2, 3))
            ref_dp2 = np.zeros((36,), dtype=np.float64)
            ref_dp2[2:] = np.mean(np.abs(thumb[2:] - thumb[:-2]), axis=(1, 2, 3))
            self.assertLess(float(np.max(np.abs(dp1_t - ref_dp1))), 1e-6)
            self.assertLess(float(np.max(np.abs(dp2_t - ref_dp2))), 1e-6)
            self.assertEqual(detect_mod._detect_shot_cuts(thumb), [(0, 12), (12, 24), (24, 36)])

        # NaN fails closed in torch shot metrics
        bad_shot = torch.zeros((16, 32, 32, 3), dtype=torch.float32)
        bad_shot[5, 4, 4, 1] = float("nan")
        with self.assertRaises(ValueError):
            detect_mod._compute_shot_metrics_torch(
                bad_shot, ((slice(0, 16), slice(0, 16)),), hist_bins=16, device="cpu", torch_mod=torch
            )

        # 2) SCRFD & YuNet anchor grid caches: read-only, cache-hit reuse, empty-stride short-circuit, bit-exact decode
        detect_mod.clear_detector_cache()
        self.assertEqual(len(detect_mod._SCRFD_ANCHOR_CACHE), 0)
        self.assertEqual(len(detect_mod._YUNET_ANCHOR_CACHE), 0)

        in_h, in_w = 64, 64
        outs_scrfd = []
        for s in (8, 16, 32):
            n_per = (in_h // s) * (in_w // s) * 2
            sc = np.zeros((n_per, 1), dtype=np.float32)
            bb = np.ones((n_per, 4), dtype=np.float32)
            kp = np.zeros((n_per, 10), dtype=np.float32)
            if s == 16:
                idx = (2 * (in_w // s) + 2) * 2
                sc[idx, 0] = 0.91
                bb[idx] = [1.0, 1.0, 1.0, 1.0]
                kp[idx] = [-0.4, -0.4, 0.4, -0.4, 0.0, 0.0, -0.3, 0.4, 0.3, 0.4]
            outs_scrfd.extend([sc, bb, kp])

        d1 = detect_mod._decode_scrfd_outputs(outs_scrfd, input_hw=(in_h, in_w), scale=1.0, frame_index=0, conf_thresh=0.5)
        self.assertEqual(len(d1), 1)
        # Empty-stride short-circuit: only stride=16 had scores >= 0.5, so strides 8 and 32 were never cached!
        self.assertEqual(list(detect_mod._SCRFD_ANCHOR_CACHE.keys()), [(64, 64, 16, 2)])
        cached_acx, cached_acy = detect_mod._SCRFD_ANCHOR_CACHE[(64, 64, 16, 2)]
        self.assertFalse(cached_acx.flags.writeable)
        self.assertFalse(cached_acy.flags.writeable)

        def _assert_dets_bit_equal(a_list, b_list):
            self.assertEqual(len(a_list), len(b_list))
            for da, db in zip(a_list, b_list):
                self.assertEqual(set(da.keys()), set(db.keys()))
                for k in da:
                    if k == "kpts":
                        if da[k] is None or db[k] is None:
                            self.assertIs(da[k], db[k])
                        else:
                            self.assertTrue(np.array_equal(da[k], db[k]))
                    else:
                        self.assertEqual(da[k], db[k])

        # Second call hits cached anchors without re-invoking np.meshgrid and yields bit-identical boxes/kpts
        with mock.patch.object(detect_mod.np, "meshgrid", side_effect=AssertionError("must hit SCRFD anchor cache")):
            d2 = detect_mod._decode_scrfd_outputs(outs_scrfd, input_hw=(in_h, in_w), scale=1.0, frame_index=0, conf_thresh=0.5)
        _assert_dets_bit_equal(d1, d2)

        # YuNet anchor cache hit + short-circuit
        yn_cls, yn_obj, yn_box, yn_kps = [], [], [], []
        for s in (8, 16, 32):
            n_g = (in_h // s) * (in_w // s)
            c_a = np.zeros((1, n_g, 1), dtype=np.float32)
            o_a = np.zeros((1, n_g, 1), dtype=np.float32)
            b_a = np.zeros((1, n_g, 4), dtype=np.float32)
            k_a = np.zeros((1, n_g, 10), dtype=np.float32)
            if s == 32:
                c_a[0, 1, 0] = 0.9
                o_a[0, 1, 0] = 0.9
                b_a[0, 1] = [0.5, 0.5, 0.0, 0.0]
                k_a[0, 1] = [0.2, 0.3, 0.8, 0.3, 0.5, 0.5, 0.3, 0.75, 0.7, 0.75]
            yn_cls.append(c_a)
            yn_obj.append(o_a)
            yn_box.append(b_a)
            yn_kps.append(k_a)
        yn_outs = yn_cls + yn_obj + yn_box + yn_kps
        y1 = detect_mod._decode_yunet_outputs(yn_outs, input_hw=(in_h, in_w), scale=1.0, frame_index=0, conf_thresh=0.5)
        self.assertEqual(len(y1), 1)
        self.assertEqual(list(detect_mod._YUNET_ANCHOR_CACHE.keys()), [(64, 64, 32)])
        with mock.patch.object(detect_mod.np, "meshgrid", side_effect=AssertionError("must hit YuNet anchor cache")):
            y2 = detect_mod._decode_yunet_outputs(yn_outs, input_hw=(in_h, in_w), scale=1.0, frame_index=0, conf_thresh=0.5)
        _assert_dets_bit_equal(y1, y2)

        detect_mod.clear_detector_cache()
        self.assertEqual(len(detect_mod._SCRFD_ANCHOR_CACHE), 0)
        self.assertEqual(len(detect_mod._YUNET_ANCHOR_CACHE), 0)

        # 3) GPU batch preprocess bit-exact parity (< 1e-6) vs CPU + zero-copy ORT IOBinding (dynamic B=32 & static B=1)
        vid_40 = torch.linspace(0.05, 0.95, 40 * 80 * 96 * 3, dtype=torch.float32).reshape(40, 80, 96, 3)
        cpu_b, sc_c = detect_mod._prepare_onnx_batch_blob(vid_40, [0, 5, 19, 39], in_h=64, in_w=64, backend="onnx_scrfd")
        gpu_b, sc_g = detect_mod._prepare_onnx_batch_blob_gpu(
            vid_40, [0, 5, 19, 39], in_h=64, in_w=64, backend="onnx_scrfd", device="cpu", torch_mod=torch
        )
        self.assertAlmostEqual(sc_c, sc_g, places=6)
        self.assertLess(float(np.max(np.abs(cpu_b - gpu_b.numpy()))), 1e-6)

        bad_gpu = vid_40.clone()
        bad_gpu[5, 2, 2, 0] = float("nan")
        with self.assertRaises(ValueError):
            detect_mod._prepare_onnx_batch_blob_gpu(
                bad_gpu, [0, 5], in_h=64, in_w=64, backend="onnx_scrfd", device="cpu", torch_mod=torch
            )

        out_names = [f"o{i}" for i in range(9)]

        def _make_iob_session(fail_gt1=False):
            bound_records = []
            cpu_run_calls = [0]

            class _FakeIOBinding:
                def __init__(self):
                    self.in_call = None
                    self.out_names = []
                    self.last_outputs = None

                def bind_input(self, *, name, device_type, device_id, element_type, shape, buffer_ptr):
                    self.in_call = {
                        "name": name,
                        "device_type": device_type,
                        "device_id": device_id,
                        "element_type": element_type,
                        "shape": tuple(shape),
                        "buffer_ptr": int(buffer_ptr),
                    }

                def bind_output(self, name):
                    self.out_names.append(name)

                def copy_outputs_to_cpu(self):
                    return self.last_outputs

                def clear_binding_inputs(self):
                    pass

                def clear_binding_outputs(self):
                    pass

            class _FakeIOBSession:
                def io_binding(self):
                    return _FakeIOBinding()

                def run_with_iobinding(self, iob):
                    cur_b = int(iob.in_call["shape"][0])
                    bound_records.append(dict(iob.in_call, out_count=len(iob.out_names)))
                    if fail_gt1 and cur_b > 1:
                        raise RuntimeError("dynamic batch unsupported via IOBinding")
                    outs = []
                    for s in (8, 16, 32):
                        n_per = (in_h // s) * (in_w // s) * 2
                        sc = np.zeros((cur_b * n_per, 1), dtype=np.float32)
                        bb = np.ones((cur_b * n_per, 4), dtype=np.float32)
                        kp = np.zeros((cur_b * n_per, 10), dtype=np.float32)
                        if s == 8:
                            idx = (4 * (in_w // s) + 4) * 2
                            for bi in range(cur_b):
                                row = bi * n_per + idx
                                sc[row, 0] = 0.92
                                bb[row] = [1.5, 1.5, 1.5, 1.5]
                                kp[row] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.0, -0.4, 0.5, 0.4, 0.5]
                        outs.extend([sc, bb, kp])
                    iob.last_outputs = outs

                def run(self, _outs, _feed):
                    cpu_run_calls[0] += 1
                    raise AssertionError("CPU sess.run must not be used when GPU IOBinding succeeds")

            return _FakeIOBSession(), bound_records, cpu_run_calls

        orig_gpu_prep = detect_mod._prepare_onnx_batch_blob_gpu
        prep_calls = []

        def _cpu_backed_gpu_prep(*args, **kwargs):
            blob_t, sc = orig_gpu_prep(*args, **{**kwargs, "device": "cpu"})
            prep_calls.append((int(blob_t.shape[0]), int(blob_t.data_ptr())))
            return blob_t, sc

        # 3a) Dynamic B=32 zero-copy IOBinding -> 2 chunks (32, 8), 0 CPU sess.run calls
        sess_iob_dyn, recs_dyn, cpu_cnt_dyn = _make_iob_session(fail_gt1=False)
        entry_iob_dyn = {
            "kind": "ort", "backend": "onnx_scrfd", "session": sess_iob_dyn,
            "input_name": "x", "output_names": out_names, "input_shape": ["batch", 3, 64, 64],
            "using_cuda": True, "cuda_device_id": 0,
        }
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(detect_mod, "_prepare_onnx_batch_blob_gpu", side_effect=_cpu_backed_gpu_prep),
        ):
            dets_dyn, has_k_dyn = detect_mod._run_onnx_on_frames(entry_iob_dyn, vid_40, list(range(40)), 0.5)
        self.assertEqual(len(dets_dyn), 40)
        self.assertTrue(has_k_dyn)
        self.assertEqual(cpu_cnt_dyn[0], 0)
        self.assertEqual([r["shape"] for r in recs_dyn], [(32, 3, 64, 64), (8, 3, 64, 64)])
        self.assertTrue(all(r["device_type"] == "cuda" and r["element_type"] is np.float32 and r["out_count"] == 9 for r in recs_dyn))
        self.assertEqual([r["buffer_ptr"] for r in recs_dyn], [p[1] for p in prep_calls])

        # 3b) Static B=1 model STILL pre-batches GPU preprocessing (2 prep calls: 32 + 8) + 40 zero-copy slice binds!
        prep_calls.clear()
        sess_iob_b1, recs_b1, cpu_cnt_b1 = _make_iob_session(fail_gt1=False)
        entry_iob_b1 = {
            "kind": "ort", "backend": "onnx_scrfd", "session": sess_iob_b1,
            "input_name": "x", "output_names": out_names, "input_shape": [1, 3, 64, 64],
            "using_cuda": True, "cuda_device_id": 0,
        }
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(detect_mod, "_prepare_onnx_batch_blob_gpu", side_effect=_cpu_backed_gpu_prep),
        ):
            dets_b1, _ = detect_mod._run_onnx_on_frames(entry_iob_b1, vid_40, list(range(40)), 0.5)
        self.assertEqual(len(dets_b1), 40)
        self.assertEqual(cpu_cnt_b1[0], 0)
        self.assertEqual([p[0] for p in prep_calls], [32, 8])
        self.assertEqual(len(recs_b1), 40)
        self.assertTrue(all(r["shape"] == (1, 3, 64, 64) for r in recs_b1))
        # Verify exact zero-copy byte stride across slices of first 32-frame batch!
        item_stride_bytes = 3 * 64 * 64 * 4
        base_ptr_0 = prep_calls[0][1]
        self.assertEqual([recs_b1[bi]["buffer_ptr"] for bi in range(32)], [base_ptr_0 + bi * item_stride_bytes for bi in range(32)])

        # 3c) Dynamic-labeled model that rejects B>1 falls back to zero-copy B=1 on the SAME prepared gpu_blob!
        prep_calls.clear()
        sess_iob_fb, recs_fb, cpu_cnt_fb = _make_iob_session(fail_gt1=True)
        entry_iob_fb = {
            "kind": "ort", "backend": "onnx_scrfd", "session": sess_iob_fb,
            "input_name": "x", "output_names": out_names, "input_shape": [-1, 3, 64, 64],
            "using_cuda": True, "cuda_device_id": 0,
        }
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(detect_mod, "_prepare_onnx_batch_blob_gpu", side_effect=_cpu_backed_gpu_prep),
        ):
            dets_fb, _ = detect_mod._run_onnx_on_frames(entry_iob_fb, vid_40[:6], list(range(6)), 0.5)
        self.assertEqual(len(dets_fb), 6)
        self.assertEqual(cpu_cnt_fb[0], 0)
        self.assertFalse(entry_iob_fb["dynamic_batch_ok"])
        self.assertEqual(len(prep_calls), 1, "Must reuse already-prepared GPU batch on B>1 fallback")
        self.assertEqual([r["shape"][0] for r in recs_fb], [6, 1, 1, 1, 1, 1, 1])

        # 3d) Low VRAM (< 512 MiB) safely disables GPU IOBinding to protect 6 GB GPUs
        with mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=256 * 1024 * 1024):
            ok_low, _ = detect_mod._can_use_gpu_iobinding(entry_iob_dyn, sess_iob_dyn, out_names, torch)
        self.assertFalse(ok_low)

        # 4) 4K sub_b <= _GPU_PREP_MAX_UPLOAD_BYTES multi-microbatch upload + exact numerical equality
        vid_6 = torch.linspace(0.05, 0.95, 6 * 64 * 80 * 3, dtype=torch.float32).reshape(6, 64, 80, 3)
        frame_bytes_6 = 64 * 80 * 3 * 4
        ref_mb_blob, ref_mb_sc = detect_mod._prepare_onnx_batch_blob_gpu(
            vid_6, list(range(6)), in_h=64, in_w=64, backend="onnx_scrfd", device="cpu", torch_mod=torch
        )
        seen_sub_bs = []
        orig_interp = torch.nn.functional.interpolate

        def _spy_interp(x, *args, **kwargs):
            seen_sub_bs.append(int(x.shape[0]))
            return orig_interp(x, *args, **kwargs)

        with (
            mock.patch.object(detect_mod, "_GPU_PREP_MAX_UPLOAD_BYTES", frame_bytes_6 * 2),
            mock.patch.object(torch.nn.functional, "interpolate", side_effect=_spy_interp),
        ):
            mb_blob, mb_sc = detect_mod._prepare_onnx_batch_blob_gpu(
                vid_6, list(range(6)), in_h=64, in_w=64, backend="onnx_scrfd", device="cpu", torch_mod=torch
            )
        self.assertEqual(seen_sub_bs, [2, 2, 2], "Must slice 6 frames into 3 micro-batches of <= 2 frames")
        self.assertAlmostEqual(mb_sc, ref_mb_sc, places=6)
        self.assertEqual(float((mb_blob - ref_mb_blob).abs().max().item()), 0.0)

        # 5) Runtime GPU prep / IOBinding OOM fallback to CPU + empty_cache() without dropping/duplicating frames
        def _make_dual_iob_cpu_session(oom_on_iob_call=None):
            iob_batches = []
            cpu_batches = []

            def _build_scrfd_outs(cur_b):
                outs = []
                for s in (8, 16, 32):
                    n_per = (in_h // s) * (in_w // s) * 2
                    sc = np.zeros((cur_b * n_per, 1), dtype=np.float32)
                    bb = np.ones((cur_b * n_per, 4), dtype=np.float32)
                    kp = np.zeros((cur_b * n_per, 10), dtype=np.float32)
                    if s == 8:
                        idx = (4 * (in_w // s) + 4) * 2
                        for bi in range(cur_b):
                            row = bi * n_per + idx
                            sc[row, 0] = 0.92
                            bb[row] = [1.5, 1.5, 1.5, 1.5]
                            kp[row] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.0, -0.4, 0.5, 0.4, 0.5]
                    outs.extend([sc, bb, kp])
                return outs

            class _DualIOB:
                def __init__(self):
                    self.shape = None
                    self.last_outputs = None

                def bind_input(self, *, name, device_type, device_id, element_type, shape, buffer_ptr):
                    self.shape = tuple(shape)

                def bind_output(self, name):
                    pass

                def copy_outputs_to_cpu(self):
                    return self.last_outputs

            class _DualSess:
                def __init__(self):
                    self._calls = 0

                def io_binding(self):
                    return _DualIOB()

                def run_with_iobinding(self, iob):
                    self._calls += 1
                    cur_b = int(iob.shape[0])
                    if oom_on_iob_call is not None and self._calls >= oom_on_iob_call:
                        raise RuntimeError("CUDA out of memory")
                    iob_batches.append(cur_b)
                    iob.last_outputs = _build_scrfd_outs(cur_b)

                def run(self, _outs, feed):
                    blob = next(iter(feed.values()))
                    cur_b = int(blob.shape[0])
                    cpu_batches.append(cur_b)
                    return _build_scrfd_outs(cur_b)

            return _DualSess(), iob_batches, cpu_batches

        # 5a) OOM inside _prepare_onnx_batch_blob_gpu at pos=0 -> calls empty_cache() & finishes all 40 frames on CPU
        sess_oom0, iob_b0, cpu_b0 = _make_dual_iob_cpu_session()
        entry_oom0 = {
            "kind": "ort", "backend": "onnx_scrfd", "session": sess_oom0,
            "input_name": "x", "output_names": out_names, "input_shape": ["batch", 3, 64, 64],
            "using_cuda": True, "cuda_device_id": 0,
        }
        ec_calls_0 = [0]
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(detect_mod, "_prepare_onnx_batch_blob_gpu", side_effect=RuntimeError("CUDA out of memory")),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: ec_calls_0.__setitem__(0, ec_calls_0[0] + 1)),
        ):
            dets_oom0, _ = detect_mod._run_onnx_on_frames(entry_oom0, vid_40, list(range(40)), 0.5)
        self.assertEqual(ec_calls_0[0], 1, "GPU OOM fallback must invoke torch.cuda.empty_cache()")
        self.assertEqual(iob_b0, [])
        self.assertEqual(cpu_b0, [32, 8])
        self.assertEqual([d["frame_index"] for d in dets_oom0], list(range(40)))

        # 5b) Mid-run OOM on chunk 1 (pos=32) inside IOBinding -> finishes 0..31 on GPU, 32..39 on CPU with 0 drops
        sess_oom1, iob_b1, cpu_b1 = _make_dual_iob_cpu_session(oom_on_iob_call=2)
        entry_oom1 = {
            "kind": "ort", "backend": "onnx_scrfd", "session": sess_oom1,
            "input_name": "x", "output_names": out_names, "input_shape": ["batch", 3, 64, 64],
            "using_cuda": True, "cuda_device_id": 0,
        }
        ec_calls_1 = [0]
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(detect_mod, "_prepare_onnx_batch_blob_gpu", side_effect=_cpu_backed_gpu_prep),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: ec_calls_1.__setitem__(0, ec_calls_1[0] + 1)),
        ):
            dets_oom1, _ = detect_mod._run_onnx_on_frames(entry_oom1, vid_40, list(range(40)), 0.5)
        self.assertEqual(ec_calls_1[0], 1)
        self.assertEqual(iob_b1, [32])
        self.assertEqual(cpu_b1, [8])
        self.assertEqual([d["frame_index"] for d in dets_oom1], list(range(40)))

        # 6) _detect_shot_cuts GPU dispatch gating, GPU OOM fallback, NaN ValueError propagation,
        #    and read-only / non-contiguous NumPy zero-UserWarning safety
        import warnings

        vid_36 = rng.uniform(0.0, 1.0, size=(36, 64, 64, 3)).astype(np.float32)
        vid_36[:12] = np.clip(vid_36[:12] * 0.25 + np.array([0.7, 0.1, 0.1], dtype=np.float32), 0.0, 1.0)
        vid_36[12:24] = np.clip(vid_36[12:24] * 0.25 + np.array([0.1, 0.7, 0.1], dtype=np.float32), 0.0, 1.0)
        vid_36[24:] = np.clip(vid_36[24:] * 0.25 + np.array([0.1, 0.1, 0.7], dtype=np.float32), 0.0, 1.0)
        orig_shot_torch = detect_mod._compute_shot_metrics_torch
        gpu_shot_calls = [0]

        def _cpu_backed_shot_torch(*args, **kwargs):
            gpu_shot_calls[0] += 1
            return orig_shot_torch(*args, **{**kwargs, "device": "cpu"})

        # 6a) Sufficient VRAM dispatches to _compute_shot_metrics_torch and returns identical cuts
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(detect_mod, "_compute_shot_metrics_torch", side_effect=_cpu_backed_shot_torch),
        ):
            cuts_gpu = detect_mod._detect_shot_cuts(vid_36)
        self.assertEqual(gpu_shot_calls[0], 1)
        self.assertEqual(cuts_gpu, [(0, 12), (12, 24), (24, 36)])

        # 6b) GPU OOM inside _compute_shot_metrics_torch cleanly falls back to CPU with identical cuts
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(detect_mod, "_compute_shot_metrics_torch", side_effect=RuntimeError("CUDA out of memory")),
        ):
            cuts_fb = detect_mod._detect_shot_cuts(vid_36)
        self.assertEqual(cuts_fb, [(0, 12), (12, 24), (24, 36)])

        # 6c) NaN ValueError inside GPU shot metrics MUST propagate (never swallowed into CPU fallback)
        with (
            mock.patch.object(detect_mod, "_cuda_free_bytes", return_value=4 * 1024 * 1024 * 1024),
            mock.patch.object(
                detect_mod,
                "_compute_shot_metrics_torch",
                side_effect=ValueError("QuantFuncFaceDetect: input images contain NaN or Inf values"),
            ),
        ):
            with self.assertRaises(ValueError):
                detect_mod._detect_shot_cuts(vid_36)

        # 6d) Read-only (<=64px step=1) and non-contiguous NumPy arrays produce 0 "not writable" UserWarnings
        ro_arr = vid_36.copy()
        ro_arr.setflags(write=False)
        nc_arr = vid_36[:, ::-1, ::-1, :]
        q_slices_64 = (
            (slice(0, 32), slice(0, 32)),
            (slice(0, 32), slice(32, 64)),
            (slice(32, 64), slice(0, 32)),
            (slice(32, 64), slice(32, 64)),
        )
        ref_blob_w, _ = detect_mod._prepare_onnx_batch_blob_gpu(
            vid_36, [0, 5], in_h=64, in_w=64, backend="onnx_scrfd", device="cpu", torch_mod=torch
        )
        with warnings.catch_warnings(record=True) as caught_w:
            warnings.simplefilter("always")
            h_ro, _, _, _ = detect_mod._compute_shot_metrics_torch(
                ro_arr, q_slices_64, hist_bins=16, device="cpu", torch_mod=torch
            )
            h_nc, _, _, _ = detect_mod._compute_shot_metrics_torch(
                nc_arr, q_slices_64, hist_bins=16, device="cpu", torch_mod=torch
            )
            cuts_ro = detect_mod._detect_shot_cuts(ro_arr)
            cuts_nc = detect_mod._detect_shot_cuts(nc_arr)
            blob_ro_cpu, _ = detect_mod._prepare_onnx_batch_blob(
                ro_arr, [0, 5], in_h=64, in_w=64, backend="onnx_scrfd"
            )
            blob_ro_gpu, _ = detect_mod._prepare_onnx_batch_blob_gpu(
                ro_arr, [0, 5], in_h=64, in_w=64, backend="onnx_scrfd", device="cpu", torch_mod=torch
            )
            blob_nc_gpu, _ = detect_mod._prepare_onnx_batch_blob_gpu(
                nc_arr, [0, 5], in_h=64, in_w=64, backend="onnx_scrfd", device="cpu", torch_mod=torch
            )
        not_writable_warns = [w for w in caught_w if "not writable" in str(w.message).lower()]
        self.assertEqual(not_writable_warns, [], f"Unexpected read-only NumPy warnings: {not_writable_warns}")
        self.assertFalse(ro_arr.flags.writeable)
        self.assertEqual(cuts_ro, [(0, 12), (12, 24), (24, 36)])
        self.assertEqual(cuts_nc, [(0, 12), (12, 24), (24, 36)])
        self.assertEqual(h_ro.shape, (36, 4, 3, 16))
        self.assertEqual(h_nc.shape, (36, 4, 3, 16))
        self.assertEqual(float(np.max(np.abs(blob_ro_cpu - blob_ro_gpu.numpy()))), 0.0)
        self.assertEqual(float(np.max(np.abs(blob_ro_gpu.numpy() - ref_blob_w.numpy()))), 0.0)
        self.assertEqual(blob_nc_gpu.shape, (2, 3, 64, 64))

    def test_refine_zero_loss_speedups_anchor_cache_span_coalesce_and_vram_empty_cache(self):
        import gc
        import weakref

        fake_lib = _make_fake_57_lib()
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        h3_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3"})())

        # 1) Cross-span / cross-track anchor_lat_cache: same ref_images across 2 shots/tracks at same canvas
        #    encodes anchor ONLY ONCE and releases the cached tensor on refine() exit (weakref -> None).
        vid_2s = np.full((10, 256, 320, 3), 0.35, dtype=np.float32)
        face_a = np.full((64, 64, 3), [0.85, 0.55, 0.30], dtype=np.float32)
        face_a[36:, :, :] = [0.80, 0.18, 0.12]
        vid_2s[:, 90:154, 20:84, :] = face_a[None, ...]

        ref_a_np = np.full((140, 140, 3), [0.85, 0.55, 0.30], dtype=np.float32)
        ref_a_np[78:, :, :] = [0.80, 0.18, 0.12]
        ref_a_t = torch.from_numpy(ref_a_np[None, ...].copy())

        boxes_5 = np.tile(np.array([[20.0, 90.0, 64.0, 64.0]], dtype=np.float32), (1, 5, 1))
        rects_5 = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (1, 5, 1))
        track_2s = {
            "schema_version": 2,
            "kind": "face",
            "num_frames": 10,
            "src_size": (320, 256),
            "num_tracks": 2,
            "shot_segments": [(0, 5), (5, 10)],
            "segments": [
                {
                    "frame_start": 0, "frame_end": 5, "num_tracks": 1,
                    "crop_boxes": boxes_5, "region_rects_norm": rects_5,
                    "frame_weights": np.ones((1, 5), dtype=np.float32),
                    "roll_angles": np.zeros((1, 5), dtype=np.float32),
                    "track_areas": [4096.0],
                },
                {
                    "frame_start": 5, "frame_end": 10, "num_tracks": 1,
                    "crop_boxes": boxes_5, "region_rects_norm": rects_5,
                    "frame_weights": np.ones((1, 5), dtype=np.float32),
                    "roll_angles": np.zeros((1, 5), dtype=np.float32),
                    "track_areas": [4096.0],
                },
            ],
        }

        enc_frame_counts = []
        anchor_wrefs = []

        def _h3_encode_spy(x):
            n_f = int(x.shape[0])
            enc_frame_counts.append(n_f)
            t_out = torch.ones(
                (1, 24, 1 if n_f == 1 else 2, max(1, int(x.shape[1]) // 16), max(1, int(x.shape[2]) // 16)),
                dtype=torch.float32,
            )
            if n_f == 1:
                anchor_wrefs.append(weakref.ref(t_out))
            return t_out

        h3_vae_spy = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=_h3_encode_spy,
            decode=lambda z: torch.full((5, int(z.shape[3]) * 16, int(z.shape[4]) * 16, 3), 0.5, dtype=torch.float32),
        )
        empty_calls_hi = [0]
        empty_calls_lo = [0]
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=40 * 1024**3),
            mock.patch.object(
                refine_mod,
                "_soft_empty_comfy_cache",
                side_effect=lambda: empty_calls_hi.__setitem__(0, empty_calls_hi[0] + 1),
            ),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            node.refine(
                torch.from_numpy(vid_2s.copy()),
                track_2s,
                h3_mp,
                h3_vae_spy,
                pos,
                ref_images=ref_a_t,
                steps=1,
                denoise=0.35,
                canvas_size=512,
                identity_anchor=True,
            )
        self.assertEqual(enc_frame_counts.count(5), 2, "Both 5-frame video spans must encode")
        self.assertEqual(
            enc_frame_counts.count(1),
            1,
            "Identical ref_images across 2 shots/spans at identical canvas must encode anchor ONLY ONCE",
        )
        gc.collect()
        self.assertEqual(len(anchor_wrefs), 1)
        self.assertIsNone(anchor_wrefs[0](), "Cached anchor latent must be released on refine() exit")
        # 3a) High VRAM (>= 16 GiB) skips per-track _soft_empty_comfy_cache stalls, running only final cleanup
        self.assertEqual(empty_calls_hi[0], 1)

        # 3b) Low/Mid VRAM (< 16 GiB) still runs per-track _soft_empty_comfy_cache + final cleanup
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=12 * 1024**3),
            mock.patch.object(
                refine_mod,
                "_soft_empty_comfy_cache",
                side_effect=lambda: empty_calls_lo.__setitem__(0, empty_calls_lo[0] + 1),
            ),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            node.refine(
                torch.from_numpy(vid_2s.copy()),
                track_2s,
                h3_mp,
                h3_vae_spy,
                pos,
                ref_images=ref_a_t,
                steps=1,
                denoise=0.35,
                canvas_size=512,
                identity_anchor=True,
            )
        self.assertEqual(empty_calls_lo[0], 3, "2 tracks + final cleanup must call _soft_empty_comfy_cache 3 times on <16 GiB")

        # 2) High-VRAM visible span coalescing: 2 spans separated by crisp visible gap merge into 1 chunk,
        #    gap stitch_weights stay strictly 0.0 (pixels bit-exact untouched), while ghost gap or <7 GiB NEVER merges!
        vid_100 = np.full((100, 512, 512, 3), 0.45, dtype=np.float32)
        yy_g, xx_g = np.mgrid[0:180, 0:180]
        crisp_patch = np.repeat((((yy_g // 2 + xx_g // 2) % 2).astype(np.float32) * 0.6 + 0.2)[..., None], 3, axis=-1)
        vid_100[16:64, 100:280, 100:280, :] = crisp_patch[None, ...]
        vid_100[80:100, 100:280, 100:280, :] = crisp_patch[None, ...]

        boxes_100 = np.zeros((100, 4), dtype=np.float32)
        boxes_100[0:16] = [200.0, 200.0, 48.0, 48.0]
        boxes_100[16:64] = [100.0, 100.0, 180.0, 180.0]
        boxes_100[64:80] = [200.0, 200.0, 48.0, 48.0]
        boxes_100[80:100] = [100.0, 100.0, 180.0, 180.0]
        rects_100 = np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (100, 1))

        def _make_track_100(weights_1d):
            return {
                "schema_version": 1, "kind": "face", "num_frames": 100, "src_size": (512, 512), "num_tracks": 1,
                "crop_boxes": boxes_100[None, ...], "region_rects_norm": rects_100[None, ...],
                "frame_weights": weights_1d[None, :].astype(np.float32),
                "roll_angles": np.zeros((1, 100), dtype=np.float32),
                "track_areas": [32400.0],
            }

        h3_vae_100 = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones(
                (1, 24, max(1, (int(x.shape[0]) + 3) // 4), max(1, int(x.shape[1]) // 16), max(1, int(x.shape[2]) // 16)),
                dtype=torch.float32,
            ),
            decode=lambda z: torch.full(
                (max(1, int(z.shape[2]) * 4), int(z.shape[3]) * 16, int(z.shape[4]) * 16, 3),
                0.75,
                dtype=torch.float32,
            ),
        )

        # 2a) High VRAM (40 GiB) + visible gap -> coalesces into 1 chunk; crisp gap stitch_weights == 0 & pixels untouched
        dit_hi = [0]
        vid_100_t = torch.from_numpy(vid_100.copy())
        fake_lib._state["crop_calls"].clear()
        fake_lib._state["stitch_calls"].clear()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=40 * 1024**3),
            mock.patch.object(
                refine_mod,
                "_run_euler_low_denoise",
                side_effect=lambda wm, lat, pc, nc, **kw: (dit_hi.__setitem__(0, dit_hi[0] + 1) or lat),
            ),
        ):
            (out_hi,) = node.refine(
                vid_100_t,
                _make_track_100(np.ones(100, dtype=np.float32)),
                h3_mp,
                h3_vae_100,
                pos,
                steps=2,
                denoise=0.35,
                de_shine=0.0,
                adaptive_denoise=True,
                chunk_frames=260,
                overlap_frames=9,
                canvas_size=512,
                identity_anchor=False,
            )
        self.assertEqual(dit_hi[0], 1, "High VRAM must coalesce 2 visible spans fitting in eff_chunk into 1 DiT call")
        self.assertEqual(len(fake_lib._state["crop_calls"]), 1)
        st_w = fake_lib._state["stitch_calls"][-1]["frame_weights"]
        self.assertTrue(all(w == 0.0 for w in st_w[24:56]), "Crisp gap frames inside merged span must have stitch_weights==0")
        self.assertEqual(float((out_hi[24:56] - vid_100_t[24:56]).abs().max().item()), 0.0)

        # 2b) High VRAM (40 GiB) + invisible ghost frames in gap -> MUST NOT coalesce across ghost frames!
        dit_ghost = [0]
        w_ghost = np.ones(100, dtype=np.float32)
        w_ghost[30:50] = 0.0
        fake_lib._state["crop_calls"].clear()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=40 * 1024**3),
            mock.patch.object(
                refine_mod,
                "_run_euler_low_denoise",
                side_effect=lambda wm, lat, pc, nc, **kw: (dit_ghost.__setitem__(0, dit_ghost[0] + 1) or lat),
            ),
        ):
            node.refine(
                vid_100_t,
                _make_track_100(w_ghost),
                h3_mp,
                h3_vae_100,
                pos,
                steps=2,
                denoise=0.35,
                de_shine=0.0,
                adaptive_denoise=True,
                chunk_frames=260,
                overlap_frames=9,
                canvas_size=512,
                identity_anchor=False,
            )
        self.assertEqual(dit_ghost[0], 2, "Must NEVER coalesce spans across invisible ghost frames (frame_weights==0)")
        self.assertEqual(len(fake_lib._state["crop_calls"]), 2)

        # 2c) Low VRAM (5 GiB < 7 GiB) + visible gap -> MUST NOT coalesce (strictly respects low-VRAM budget)
        dit_lo = [0]
        fake_lib._state["crop_calls"].clear()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=5 * 1024**3),
            mock.patch.object(
                refine_mod,
                "_run_euler_low_denoise",
                side_effect=lambda wm, lat, pc, nc, **kw: (dit_lo.__setitem__(0, dit_lo[0] + 1) or lat),
            ),
        ):
            node.refine(
                vid_100_t,
                _make_track_100(np.ones(100, dtype=np.float32)),
                h3_mp,
                h3_vae_100,
                pos,
                steps=2,
                denoise=0.35,
                de_shine=0.0,
                adaptive_denoise=True,
                chunk_frames=260,
                overlap_frames=9,
                canvas_size=512,
                identity_anchor=False,
            )
        self.assertEqual(dit_lo[0], 2, "Low VRAM (<22 GiB) must NOT coalesce spans across large gaps")
        self.assertEqual(len(fake_lib._state["crop_calls"]), 2)

        # 2d) Boundary guards: <=16-frame ghost gap never merges in _find_active_spans,
        #     and >48-frame crisp gap never coalesces in _coalesce_visible_spans
        a_short_ghost = np.zeros(45, dtype=np.float32)
        a_short_ghost[5:15] = 0.9
        a_short_ghost[22:32] = 0.9  # 7-frame gap <= merge_gap=16
        w_short_ghost = np.ones(45, dtype=np.float32)
        w_short_ghost[15:22] = 0.0
        self.assertEqual(
            refine_mod._find_active_spans(a_short_ghost, thresh=0.08, pad=4, merge_gap=16, frame_weights=w_short_ghost),
            [(1, 15), (22, 36)],
            "Short <=16-frame invisible ghost gap must NOT merge active runs",
        )
        self.assertEqual(
            refine_mod._find_active_spans(a_short_ghost, thresh=0.08, pad=4, merge_gap=16, frame_weights=np.ones(45, dtype=np.float32)),
            [(1, 36)],
        )

        w_vis_120 = np.ones(120, dtype=np.float32)
        self.assertEqual(
            refine_mod._coalesce_visible_spans([(0, 20), (80, 100)], max_merged_len=260, frame_weights=w_vis_120),
            [(0, 20), (80, 100)],
            "Crisp visible gap > max_gap (60 > 48) must NOT coalesce even when total len <= eff_chunk",
        )
        self.assertEqual(
            refine_mod._coalesce_visible_spans([(0, 20), (68, 88)], max_merged_len=260, frame_weights=w_vis_120),
            [(0, 88)],
            "Visible gap == max_gap (48) and total len <= eff_chunk must coalesce",
        )


def _run_mutated_legacy_impl(tc, legacy_filename, mutator, test_cls, method_name, *, expected_exc=AssertionError):
    import importlib  # noqa: PLC0415

    candidates = list(LEGACY_TO_SUBMODULES.get(legacy_filename, ())) + [legacy_filename]
    chosen_rel = None
    mutated = None
    last_exc = None
    for cand in candidates:
        p = PLUGIN_ROOT / cand
        if not p.is_file():
            continue
        orig = p.read_text(encoding="utf-8")
        try:
            out = mutator(orig)
        except AssertionError as exc:
            last_exc = exc
            continue
        if out != orig:
            chosen_rel = cand
            mutated = out
            break
    if chosen_rel is None or mutated is None:
        if last_exc is not None:
            raise last_exc
        tc.fail(f"mutation did not alter {legacy_filename} (checked {candidates})")

    parts = Path(chosen_rel).with_suffix("").parts
    dotted = ".".join(parts)
    real_owner = importlib.import_module(dotted)
    saved = dict(real_owner.__dict__)
    crp_mod = None
    saved_adapters = None
    try:
        with mock.patch("atexit.register", lambda *_a, **_kw: None):
            exec(compile(mutated, str(PLUGIN_ROOT / chosen_rel), "exec"), real_owner.__dict__)
        if dotted == "qf_internal.enhance.vlm_conditioning":
            crp_mod = importlib.import_module("qf_internal.enhance.crop_stitch")
            saved_adapters = crp_mod.MODEL_REFINE_ADAPTERS
            crp_mod.MODEL_REFINE_ADAPTERS = tuple(
                real_owner.__dict__.get(cls.__name__, cls) for cls in saved_adapters
            )
        with tc.assertRaises(expected_exc):
            test_cls(method_name).debug()
    finally:
        if crp_mod is not None and saved_adapters is not None:
            crp_mod.MODEL_REFINE_ADAPTERS = saved_adapters
        real_owner.__dict__.clear()
        real_owner.__dict__.update(saved)


class TestMutations(unittest.TestCase):
    def _run_mutated_refine(self, mutator, test_cls, method_name, *, expected_exc=AssertionError):
        _run_mutated_legacy_impl(self, "qf_region_refine.py", mutator, test_cls, method_name, expected_exc=expected_exc)

    def _run_mutated_detect(self, mutator, test_cls, method_name, *, expected_exc=AssertionError):
        _run_mutated_legacy_impl(self, "qf_face_detect.py", mutator, test_cls, method_name, expected_exc=expected_exc)

    def _run_mutated_face_id(self, mutator, test_cls, method_name, *, expected_exc=AssertionError):
        _run_mutated_legacy_impl(self, "qf_face_id.py", mutator, test_cls, method_name, expected_exc=expected_exc)

    # M-C1
    def test_mutation_adapters_caught(self):
        # 1) Wan A14B I2V tail filled with raw zeros instead of latent_format.process_out(zeros)
        def mut_wan_tail(src):
            target = "concat_lat = lf.process_out(zero_lat).clone()"
            self.assertIn(target, src)
            return src.replace(target, "concat_lat = zero_lat.clone()", 1)

        self._run_mutated_refine(mut_wan_tail, TestCrossModelAdaptersAndIsolation, "test_cross_model_adapters_all_families_and_generic")

        # 2) Wan TI2V-5B forgets to strip denoise_mask
        def mut_wan_ti2v(src):
            target = '            "denoise_mask",\n            "concat_latent_image",\n            "concat_mask",'
            self.assertIn(target, src)
            return src.replace(target, '            "concat_latent_image",\n            "concat_mask",', 1)

        self._run_mutated_refine(mut_wan_ti2v, TestCrossModelAdaptersAndIsolation, "test_cross_model_adapters_all_families_and_generic")

        # 3) Image2D H3-Image & Video share _adapt_minimax_h3_conds negative mirroring (0 cfg>1.0 gate)
        def mut_h3i_dispatch(src):
            target = '        if fam == "minimax_h3_image":\n            return _adapt_minimax_h3_conds('
            self.assertIn(target, src)
            return src.replace(target, '        if False:\n            return _adapt_minimax_h3_conds(', 1)

        self._run_mutated_refine(mut_h3i_dispatch, TestCrossModelAdaptersAndIsolation, "test_cross_model_adapters_all_families_and_generic")

        def mut_h3_cfg1_gate(src):
            target = "    if neg is not None:\n        neg = _mirror_image_refs_to_negative(pos, neg)\n    return pos, neg"
            self.assertIn(target, src)
            return src.replace(target, "    if False:\n        neg = _mirror_image_refs_to_negative(pos, neg)\n    return pos, neg", 1)

        self._run_mutated_refine(mut_h3_cfg1_gate, TestFourPillarsConsistency, "test_all_adapters_4d_5d_anchor_ideogram_skip_and_reset_state")

        # 4) LTX-2.5 mistakenly drops unprocessed_ltxav_embeds
        def mut_ltx_embeds(src):
            target = '            "ref_audio",\n            "noise_concat",'
            self.assertIn(target, src)
            return src.replace(target, '            "unprocessed_ltxav_embeds",\n            "ref_audio",\n            "noise_concat",', 1)

        self._run_mutated_refine(mut_ltx_embeds, TestCrossModelAdaptersAndIsolation, "test_cross_model_adapters_all_families_and_generic")

    # M-C3
    def test_mutation_temporary_dense_isolation_caught(self):
        # 1) Omit _video_enhance=True (leaves reduced quality ratio active)
        def mut_cat(src):
            target = '("_video_enhance", True),'
            self.assertIn(target, src)
            return src.replace(target, '("_video_enhance", False),', 1)

        self._run_mutated_refine(mut_cat, TestCrossModelAdaptersAndIsolation, "test_temporary_dense_nine_fields_and_cond_select_isolation")

        # 2) Omit popping qf_cond_select
        def mut_cs_pop(src):
            target = 'cloned_to.pop("qf_cond_select", None)'
            self.assertIn(target, src)
            return src.replace(target, "pass", 1)

        self._run_mutated_refine(mut_cs_pop, TestCrossModelAdaptersAndIsolation, "test_temporary_dense_nine_fields_and_cond_select_isolation")

        # 3) Omit finally restoration
        def mut_finally(src):
            target = "            for attr, saved in reversed(saved_inner):\n                _restore_instance_attr(inner, attr, saved)"
            self.assertIn(target, src)
            return src.replace(target, "            pass", 1)

        self._run_mutated_refine(mut_finally, TestCrossModelAdaptersAndIsolation, "test_temporary_dense_nine_fields_and_cond_select_isolation")

    # M-U1
    def test_mutation_shot_cut_isolation_caught(self):
        def mut_disable_shot_cuts(src):
            target = "if shot_cut_b and n_frames >= 2 * _det.SHOT_CUT_MIN_FRAMES:\n            shot_segments = _det._detect_shot_cuts(rgb)"
            self.assertIn(target, src)
            return src.replace(target, "if False:\n            shot_segments = _det._detect_shot_cuts(rgb)", 1)

        self._run_mutated_detect(mut_disable_shot_cuts, TestFourPillarsConsistency, "test_per_shot_v1_v2_mixed_empty_segment_and_bad_v3")

    # M-U2
    def test_mutation_adaptive_ramp_and_deshine_decouple_caught(self):
        def mut_const_alpha_scale(src):
            target = "alpha_scale = 1.0 - (3.0 * (u_s ** 2) - 2.0 * (u_s ** 3))"
            self.assertIn(target, src)
            return src.replace(target, "alpha_scale = np.ones_like(u_s)", 1)

        self._run_mutated_refine(mut_const_alpha_scale, TestFourPillarsConsistency, "test_adaptive_denoise_ramp_deshine_decouple_and_skip_run_chunk")

        def mut_zero_deshine_weight(src):
            target = 'seg["frame_weights"][t_idx],'
            self.assertIn(target, src)
            return src.replace(target, 'np.zeros_like(seg["frame_weights"][t_idx]),')

        self._run_mutated_refine(mut_zero_deshine_weight, TestFourPillarsConsistency, "test_adaptive_denoise_ramp_deshine_decouple_and_skip_run_chunk")

        def mut_p80_instead_of_max(src):
            target = "alpha_chunk = float(np.max(alpha_arr[w_s:w_e])) if adaptive_denoise else 1.0"
            self.assertIn(target, src)
            return src.replace(target, "alpha_chunk = float(np.percentile(alpha_arr[w_s:w_e], 80)) if adaptive_denoise else 1.0", 1)

        self._run_mutated_refine(mut_p80_instead_of_max, TestFourPillarsConsistency, "test_adaptive_denoise_ramp_deshine_decouple_and_skip_run_chunk")

    # M-U3
    def test_mutation_anti_swap_and_reset_cond_state_caught(self):
        def mut_drop_ambiguity_margin(src):
            target = "if p_cnt >= 2 and (best_s - second_s) < pol.ambiguity_margin:\n                    continue"
            self.assertIn(target, src)
            return src.replace(target, "if False:\n                    continue", 1)

        self._run_mutated_face_id(mut_drop_ambiguity_margin, TestFourPillarsConsistency, "test_ref_images_security_alpha_mask_self_anchor_and_anti_swap")

        def mut_allow_all_trans_pool(src):
            t1 = "fg = am if am.dtype == bool else (am.astype(np.float32) > pol.alpha_min)"
            self.assertIn(t1, src)
            return src.replace(t1, "fg = np.ones((h, w), dtype=bool)", 1)

        self._run_mutated_face_id(mut_allow_all_trans_pool, TestFourPillarsConsistency, "test_ref_images_security_alpha_mask_self_anchor_and_anti_swap")

        def mut_drop_image2d_reset(src):
            target = "        _reset_inner_cond_state(work_model)\n\n        inner = _inner_model(work_model)\n        fam = self._family_id(inner)"
            self.assertIn(target, src)
            return src.replace(target, "        pass\n\n        inner = _inner_model(work_model)\n        fam = self._family_id(inner)", 1)

        self._run_mutated_refine(mut_drop_image2d_reset, TestFourPillarsConsistency, "test_all_adapters_4d_5d_anchor_ideogram_skip_and_reset_state")

    # M-U4
    def test_mutation_h3_17k5_nested_noise_and_tail_pad_caught(self):
        def mut_h3_chunk_spec_4k1(src):
            target = "    def temporal_chunk_spec(self, model, vae):\n        return (17, 5, 5)"
            self.assertIn(target, src)
            return src.replace(target, "    def temporal_chunk_spec(self, model, vae):\n        return (4, 1, 1)", 1)

        self._run_mutated_refine(mut_h3_chunk_spec_4k1, TestFourPillarsConsistency, "test_temporal_chunk_spec_h3_17k5_ltx_nested_noise_tail_pad_and_color_lock")

        def mut_ignore_nested_offset(src):
            target = "offset = int(latent_frame_offset)"
            self.assertIn(target, src)
            return src.replace(target, "offset = 0", 1)

        self._run_mutated_refine(mut_ignore_nested_offset, TestFourPillarsConsistency, "test_temporal_chunk_spec_h3_17k5_ltx_nested_noise_tail_pad_and_color_lock")

        def mut_remove_tail_pad(src):
            target = "enc_input = _replicate_pad_crops_tensor(crops_tensor, pad_n) if pad_n > cur_n else crops_tensor"
            self.assertIn(target, src)
            return src.replace(target, "enc_input = crops_tensor")

        self._run_mutated_refine(
            mut_remove_tail_pad,
            TestFourPillarsConsistency,
            "test_temporal_chunk_spec_h3_17k5_ltx_nested_noise_tail_pad_and_color_lock",
            expected_exc=(AssertionError, RuntimeError),
        )

    # M-U6
    def test_mutation_single_frame_seam_fade_caught(self):
        def mut_seam_head_2(src):
            target = "    if seg_len <= 4:\n        return 0, 0"
            self.assertIn(target, src)
            return src.replace(target, "    if seg_len <= 4:\n        return 2, 0", 1)

        def mut_seam_tail_2(src):
            target = "    if seg_len <= 4:\n        return 0, 0"
            self.assertIn(target, src)
            return src.replace(target, "    if seg_len <= 4:\n        return 0, 2", 1)

        self._run_mutated_refine(mut_seam_head_2, TestStandaloneSwitchRemovalAndBoundary, "test_no_enabled_switch_empty_passthrough_single_frame_seam_and_none")
        self._run_mutated_refine(mut_seam_tail_2, TestStandaloneSwitchRemovalAndBoundary, "test_no_enabled_switch_empty_passthrough_single_frame_seam_and_none")

    def test_mutation_zero_stitch_weight_high_shift_and_lag2_caught(self):
        def mut_unmasked_stitch_weight(src):
            target = "stitch_weights = np.ascontiguousarray(span_weights * m_blend_1d, dtype=np.float32)"
            self.assertIn(target, src)
            return src.replace(target, "stitch_weights = span_weights", 1)

        self._run_mutated_refine(
            mut_unmasked_stitch_weight,
            TestFourPillarsConsistency,
            "test_crisp_frame_zero_stitch_weight_high_shift_sigmas_and_intratrack_anchor",
        )

        def mut_disable_high_shift_custom_sigmas(src):
            target = 'use_custom = (repaint_mask is not None or str(refine_mode) == "redraw" or shift > 2.0) and callable('
            self.assertIn(target, src)
            return src.replace(target, "use_custom = False and callable(", 1)

        self._run_mutated_refine(
            mut_disable_high_shift_custom_sigmas,
            TestFourPillarsConsistency,
            "test_crisp_frame_zero_stitch_weight_high_shift_sigmas_and_intratrack_anchor",
        )

        def mut_restore_flow_shift_sigma_inflation(src):
            target = "eff_d = max(pol.refine_sigma_lo, min(pol.refine_sigma_hi, d))"
            self.assertIn(target, src)
            return src.replace(target, "eff_d = min(0.60, (3.0 * d) / (1.0 + 2.0 * d))", 1)

        self._run_mutated_refine(
            mut_restore_flow_shift_sigma_inflation,
            TestFourPillarsConsistency,
            "test_crisp_frame_zero_stitch_weight_high_shift_sigmas_and_intratrack_anchor",
        )

        def mut_drop_attn_backend_int8(src):
            target = (
                "            if _should_force_dense_int8_attn(inner):\n"
                '                overrides.append(("_attn_backend", "int8"))\n'
            )
            self.assertIn(target, src)
            return src.replace(target, "", 1)

        self._run_mutated_refine(
            mut_drop_attn_backend_int8,
            TestCrossModelAdaptersAndIsolation,
            "test_temporary_dense_nine_fields_and_cond_select_isolation",
        )

        def mut_downgrade_fp16_to_int8(src):
            target = (
                '    if raw_ab is not None and ab_l not in ("", "auto", "i4xi8", "i4", "int4", "i4xi4"):\n'
                "        return False"
            )
            self.assertIn(target, src)
            return src.replace(target, "    if False:\n        return False", 1)

        self._run_mutated_refine(
            mut_downgrade_fp16_to_int8,
            TestCrossModelAdaptersAndIsolation,
            "test_temporary_dense_preserves_fp16_ideogram46_and_rolls_back_mid_setup_error",
        )

        def mut_force_int8_on_ideogram46(src):
            target = "            if _should_force_dense_int8_attn(inner):"
            self.assertIn(target, src)
            return src.replace(target, "            if True:", 1)

        self._run_mutated_refine(
            mut_force_int8_on_ideogram46,
            TestCrossModelAdaptersAndIsolation,
            "test_temporary_dense_preserves_fp16_ideogram46_and_rolls_back_mid_setup_error",
        )

        def mut_drop_lf_rs_floor(src):
            target = "    elif lf_rs is not None:\n        r_s = max(r_s, lf_rs)"
            self.assertIn(target, src)
            return src.replace(target, "    elif False:\n        r_s = max(r_s, lf_rs)", 1)

        self._run_mutated_refine(
            mut_drop_lf_rs_floor,
            TestCrossModelAdaptersAndIsolation,
            "test_probe_vae_compression_all_13_families_latent_format_floor",
        )

        def mut_disable_active_span_crop(src):
            target = "if adaptive_denoise and deshine_f <= 1e-6:"
            self.assertIn(target, src)
            return src.replace(target, "if False:", 1)

        self._run_mutated_refine(
            mut_disable_active_span_crop,
            TestFourPillarsConsistency,
            "test_active_span_crop_adaptive_canvas_vram_chunks_and_small_face_unsharp",
        )

        def mut_disable_adaptive_canvas(src):
            target = "if span_max_face_px < 80.0:\n        return min(base, min_canvas), span_max_face_px"
            self.assertIn(target, src)
            return src.replace(target, "if False:\n        return min(base, min_canvas), span_max_face_px", 1)

        self._run_mutated_refine(
            mut_disable_adaptive_canvas,
            TestFourPillarsConsistency,
            "test_active_span_crop_adaptive_canvas_vram_chunks_and_small_face_unsharp",
        )

        def mut_drop_vae16_canvas_floor(src):
            target = "min_canvas = 384 if int(spatial_compression) >= 16 else 320"
            self.assertIn(target, src)
            return src.replace(target, "min_canvas = 320", 1)

        self._run_mutated_refine(
            mut_drop_vae16_canvas_floor,
            TestFourPillarsConsistency,
            "test_active_span_crop_adaptive_canvas_vram_chunks_and_small_face_unsharp",
        )

        def mut_disable_lag2_blended_cuts(src):
            target = "lag2_scale = 0.92"
            self.assertIn(target, src)
            return src.replace(target, "lag2_scale = 0.0", 1)

        self._run_mutated_detect(
            mut_disable_lag2_blended_cuts,
            TestFourPillarsConsistency,
            "test_shot_cut_48fps_blended_and_same_scene_focal_cut",
        )

        def mut_drop_cuda_provider(src):
            target = (
                '            if "CUDAExecutionProvider" in avail:\n'
                "                cuda_opts = {\n"
                '                    "cudnn_conv_algo_search": "HEURISTIC",\n'
                '                    "do_copy_in_default_stream": "1",\n'
                "                }"
            )
            self.assertIn(target, src)
            return src.replace(
                target,
                "            if False:\n"
                "                cuda_opts = {\n"
                '                    "cudnn_conv_algo_search": "HEURISTIC",\n'
                '                    "do_copy_in_default_stream": "1",\n'
                "                }",
                1,
            )

        self._run_mutated_detect(
            mut_drop_cuda_provider,
            TestFourPillarsConsistency,
            "test_onnx_cuda_priority_dynamic_multibatch_and_plausible_kpts_filter",
        )

        def mut_drop_cudnn_heuristic_opt(src):
            target = '"cudnn_conv_algo_search": "HEURISTIC",'
            self.assertIn(target, src)
            return src.replace(target, '"cudnn_conv_algo_search": "EXHAUSTIVE",', 1)

        self._run_mutated_detect(
            mut_drop_cudnn_heuristic_opt,
            TestFourPillarsConsistency,
            "test_onnx_cuda_priority_dynamic_multibatch_and_plausible_kpts_filter",
        )

        def mut_drop_scrfd_anchor_cache(src):
            target = "cached = _SCRFD_ANCHOR_CACHE.get(key)"
            self.assertIn(target, src)
            return src.replace(target, "cached = None", 1)

        self._run_mutated_detect(
            mut_drop_scrfd_anchor_cache,
            TestFourPillarsConsistency,
            "test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding",
        )

        def mut_disable_gpu_iobinding(src):
            target = "can_use_gpu_iob, free_vram = _can_use_gpu_iobinding(entry, sess, output_names, torch_mod)"
            self.assertIn(target, src)
            return src.replace(target, "can_use_gpu_iob, free_vram = False, 0", 1)

        self._run_mutated_detect(
            mut_disable_gpu_iobinding,
            TestFourPillarsConsistency,
            "test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding",
        )

        def mut_disable_gpu_prep_microbatch(src):
            target = "sub_b = max(1, min(cur_b, int(_GPU_PREP_MAX_UPLOAD_BYTES) // frame_bytes))"
            self.assertIn(target, src)
            return src.replace(target, "sub_b = cur_b", 1)

        self._run_mutated_detect(
            mut_disable_gpu_prep_microbatch,
            TestFourPillarsConsistency,
            "test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding",
        )

        def mut_gpu_oom_skip_empty_cache(src):
            target = "torch_mod.cuda.empty_cache()"
            self.assertIn(target, src)
            return src.replace(target, "pass", 1)

        self._run_mutated_detect(
            mut_gpu_oom_skip_empty_cache,
            TestFourPillarsConsistency,
            "test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding",
        )

        def mut_gpu_oom_drop_frames_on_fallback(src):
            target = "if per_item_outs is None:\n                can_use_gpu_iob = False"
            self.assertIn(target, src)
            return src.replace(target, "if per_item_outs is None:\n                pos += cur_b\n                can_use_gpu_iob = False", 1)

        self._run_mutated_detect(
            mut_gpu_oom_drop_frames_on_fallback,
            TestFourPillarsConsistency,
            "test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding",
        )

        def mut_drop_readonly_copy_guard(src):
            target = "    if not out.flags.writeable:\n        out = np.array(out, dtype=np.float32, copy=True, order=\"C\")"
            self.assertIn(target, src)
            return src.replace(target, "    pass", 1)

        self._run_mutated_detect(
            mut_drop_readonly_copy_guard,
            TestFourPillarsConsistency,
            "test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding",
        )

        def mut_swallow_gpu_shot_nan_valueerror(src):
            target = "                except ValueError:\n                    raise"
            self.assertIn(target, src)
            return src.replace(target, "                except ValueError:\n                    used_gpu = False", 1)

        self._run_mutated_detect(
            mut_swallow_gpu_shot_nan_valueerror,
            TestFourPillarsConsistency,
            "test_detect_sub500ms_vectorized_shot_cuts_anchor_cache_and_gpu_iobinding",
        )

        def mut_drop_plausible_kpts_filter(src):
            target = "if not _is_plausible_face_kpts(box, arr_k):\n                    continue"
            self.assertIn(target, src)
            return src.replace(target, "pass", 1)

        self._run_mutated_detect(
            mut_drop_plausible_kpts_filter,
            TestFourPillarsConsistency,
            "test_onnx_cuda_priority_dynamic_multibatch_and_plausible_kpts_filter",
        )

        def mut_drop_ghost_weight_mask(src):
            target = "vis_mask = (np.asarray(t_weights, dtype=np.float32) > 1e-4).astype(np.float32)"
            self.assertIn(target, src)
            return (
                src.replace(target, "vis_mask = np.ones(seg_len, dtype=np.float32)", 1)
                .replace("(np.asarray(t_weights, dtype=np.float32) > 1e-4).astype(np.float32)", "np.ones(seg_len, dtype=np.float32)")
                .replace("frame_weights=t_weights", "frame_weights=None")
            )

        self._run_mutated_refine(
            mut_drop_ghost_weight_mask,
            TestFourPillarsConsistency,
            "test_ghost_frame_zero_weight_skipped_by_active_span",
        )

        def mut_full_video_copy_in_detect(src):
            target = "rgb = _validate_images_view(images)"
            self.assertIn(target, src)
            return src.replace(target, "rgb = _images_to_rgb_f32(images)", 1)

        self._run_mutated_detect(
            mut_full_video_copy_in_detect,
            TestFourPillarsConsistency,
            "test_torch_batched_letterbox_zero_full_copy_and_tiny_fp_conf_guard",
            expected_exc=(AssertionError,),
        )

        def mut_drop_tiny_fp_conf_guard(src):
            target = "and sc < max(float(conf_thresh), pol.tiny_no_kpts_conf)"
            self.assertIn(target, src)
            return src.replace(target, "and False", 1)

        self._run_mutated_detect(
            mut_drop_tiny_fp_conf_guard,
            TestFourPillarsConsistency,
            "test_torch_batched_letterbox_zero_full_copy_and_tiny_fp_conf_guard",
        )

        def mut_uncouple_alpha_sharp_from_scale(src):
            target = "alpha_sharp = 1.0 - 0.70 * (1.0 - alpha_scale) * _smoothstep(sharpness, _vlm.ADAPTIVE_SHARP_BLUR, _vlm.ADAPTIVE_SHARP_CRISP)"
            self.assertIn(target, src)
            return src.replace(
                target,
                "alpha_sharp = 1.0 - 0.70 * _smoothstep(sharpness, _vlm.ADAPTIVE_SHARP_BLUR, _vlm.ADAPTIVE_SHARP_CRISP)",
                1,
            )

        self._run_mutated_refine(
            mut_uncouple_alpha_sharp_from_scale,
            TestFourPillarsConsistency,
            "test_crisp_frame_zero_stitch_weight_high_shift_sigmas_and_intratrack_anchor",
        )

        def mut_drop_cross_span_anchor_cache(src):
            target = "anchor_lat_cache.get(span_anchor_key)"
            self.assertIn(target, src)
            return src.replace(target, "None", 1)

        self._run_mutated_refine(
            mut_drop_cross_span_anchor_cache,
            TestFourPillarsConsistency,
            "test_refine_zero_loss_speedups_anchor_cache_span_coalesce_and_vram_empty_cache",
        )

        def mut_disable_high_vram_span_coalesce(src):
            target = (
                "                                if (\n"
                "                                    len(active_spans) > 1\n"
                "                                    and chunk_i >= 129\n"
                "                                    and p_period > 1\n"
                "                                    and (free_vram_bytes is None or int(free_vram_bytes) >= 22 * 1024**3)\n"
                "                                ):"
            )
            self.assertIn(target, src)
            return src.replace(target, "                                if False:", 1)

        self._run_mutated_refine(
            mut_disable_high_vram_span_coalesce,
            TestFourPillarsConsistency,
            "test_refine_zero_loss_speedups_anchor_cache_span_coalesce_and_vram_empty_cache",
        )

        def mut_coalesce_across_ghost_frames(src):
            target = "if can_merge and vis is not None and int(ns) > int(pe):"
            self.assertIn(target, src)
            return src.replace(target, "if False:", 1)

        self._run_mutated_refine(
            mut_coalesce_across_ghost_frames,
            TestFourPillarsConsistency,
            "test_refine_zero_loss_speedups_anchor_cache_span_coalesce_and_vram_empty_cache",
        )

        def mut_always_empty_cache_per_track(src):
            target = "if free_vram_bytes is not None and int(free_vram_bytes) < 16 * 1024**3:"
            self.assertIn(target, src)
            return src.replace(target, "if True:", 1)

        self._run_mutated_refine(
            mut_always_empty_cache_per_track,
            TestFourPillarsConsistency,
            "test_refine_zero_loss_speedups_anchor_cache_span_coalesce_and_vram_empty_cache",
        )

        def mut_find_spans_bridge_short_ghost(src):
            target = "if r_s - prev_e <= int(merge_gap) and (vis is None or bool(np.all(vis[prev_e:r_s]))):"
            self.assertIn(target, src)
            return src.replace(target, "if r_s - prev_e <= int(merge_gap):", 1)

        self._run_mutated_refine(
            mut_find_spans_bridge_short_ghost,
            TestFourPillarsConsistency,
            "test_refine_zero_loss_speedups_anchor_cache_span_coalesce_and_vram_empty_cache",
        )

        def mut_coalesce_ignore_max_gap(src):
            target = "can_merge = (int(ns) - int(pe)) <= int(max_gap) and (int(ne) - int(ps)) <= int(max_merged_len)"
            self.assertIn(target, src)
            return src.replace(target, "can_merge = (int(ne) - int(ps)) <= int(max_merged_len)", 1)

        self._run_mutated_refine(
            mut_coalesce_ignore_max_gap,
            TestFourPillarsConsistency,
            "test_refine_zero_loss_speedups_anchor_cache_span_coalesce_and_vram_empty_cache",
        )


def _t5_make_portrait(size, person="A"):
    """Synthetic deterministic portrait with distinct face tint + torso shirt hues."""
    img = np.full((size, size, 3), 0.35, dtype=np.float32)
    yc, xc = size // 2, size // 2
    y0, y1 = max(2, int(size * 0.14)), min(size - 2, int(size * 0.56))
    x0, x1 = max(2, int(size * 0.24)), min(size - 2, int(size * 0.76))
    if person == "A":
        img[y0:y1, x0:x1, :] = [0.85, 0.62, 0.45]
        img[y1:, x0 - 4 : min(size, x1 + 4), :] = [0.85, 0.12, 0.10]  # red shirt torso
    elif person == "B":
        img[y0:y1, x0:x1, :] = [0.76, 0.56, 0.42]
        img[y1:, x0 - 4 : min(size, x1 + 4), :] = [0.10, 0.24, 0.88]  # blue shirt torso
    else:
        img[y0:y1, x0:x1, :] = [0.70, 0.50, 0.38]
        img[y1:, x0 - 4 : min(size, x1 + 4), :] = [0.10, 0.78, 0.18]  # green shirt torso
    # Crisp eyes/mouth contrast for Laplacian quality scoring
    img[max(0, yc - size // 8), max(0, xc - size // 10) : min(size, xc + size // 10), :] = [0.05, 0.05, 0.05]
    return img


def _t5_build_external_data_onnx_blob():
    """Build minimal valid protobuf bytes marking TensorProto.data_location = EXTERNAL (1)."""
    def _varint(n):
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    # TensorProto: field 14 varint = 1 (DataLocation::EXTERNAL)
    tensor_pb = bytes([14 << 3 | 0, 1])
    # GraphProto: field 5 length-delimited TensorProto initializer
    graph_pb = bytes([5 << 3 | 2]) + _varint(len(tensor_pb)) + tensor_pb
    # ModelProto: field 7 length-delimited GraphProto
    return bytes([7 << 3 | 2]) + _varint(len(graph_pb)) + graph_pb


class TestTrack5V2(unittest.TestCase):
    """Track 5 v0.0.28 unit suites covering U18..U36 and M4..M13."""

    # U18
    def test_small_face_kpts_retained_roll_disabled(self):
        small_box = (10.0, 10.0, 28.0, 28.0)  # 18x18 px
        # Eye distance = 3.6px >= max(2.0, 0.14*18=2.52), < 6.0px roll threshold
        tilted_small_kpts = np.array([17.2, 16.0, 20.8, 17.4, 19.0, 20.0, 17.5, 24.0, 20.5, 24.0], dtype=np.float32)
        kept = detect_mod._sanitize_five_point_kpts(small_box, tilted_small_kpts)
        self.assertIsNotNone(kept)

        # Attached to native track plan: roll_angles zeroed when eye_dist < 6.0, preserved on >=6.0 face
        tilted_big_kpts = np.array([75.0, 78.0, 93.0, 82.0, 84.0, 90.0, 77.0, 99.0, 91.0, 101.0], dtype=np.float32)
        dets = [
            {"x0": 10.0, "y0": 10.0, "x1": 28.0, "y1": 28.0, "confidence": 0.9, "frame_index": 0, "kpts": kept},
            {"x0": 60.0, "y0": 60.0, "x1": 108.0, "y1": 108.0, "confidence": 0.9, "frame_index": 0, "kpts": tilted_big_kpts},
        ]
        crop_boxes = np.array([[[2.0, 2.0, 36.0, 36.0]], [[40.0, 40.0, 88.0, 88.0]]], dtype=np.float32)
        weights = np.ones((2, 1), dtype=np.float32)
        rolls = np.array([[0.35], [0.22]], dtype=np.float32)
        kpts_norm = detect_mod._attach_kpts_and_small_roll_gate(dets, crop_boxes, weights, rolls, 2, 1)
        self.assertIsNotNone(kpts_norm)
        self.assertEqual(kpts_norm.shape, (2, 1, 10))
        self.assertEqual(float(rolls[0, 0]), 0.0, "<6.0px eye separation must disable roll")
        self.assertAlmostEqual(float(rolls[1, 0]), 0.22, places=5)

    # U20
    def test_sahi_zero_regression_and_streaming_96mb_cap(self):
        det_node = detect_mod.QuantFuncFaceDetect()
        fake_lib = _make_fake_57_lib()
        fake_lib._qf_engine_version = (0, 0, 28)

        # (a) 1080p frame with 96px primary face + 18px bystander at default min_face_px=24 -> 0 SAHI, bystander excluded
        vid_near = torch.full((2, 1080, 1920, 3), 0.4, dtype=torch.float32)
        p1_dets_near = [
            {"x0": 200.0, "y0": 200.0, "x1": 296.0, "y1": 296.0, "confidence": 0.92, "frame_index": 0, "kpts": None},
            {"x0": 900.0, "y0": 400.0, "x1": 918.0, "y1": 418.0, "confidence": 0.85, "frame_index": 0, "kpts": None},
            {"x0": 200.0, "y0": 200.0, "x1": 296.0, "y1": 296.0, "confidence": 0.92, "frame_index": 1, "kpts": None},
            {"x0": 900.0, "y0": 400.0, "x1": 918.0, "y1": 418.0, "confidence": 0.85, "frame_index": 1, "kpts": None},
        ]
        sahi_calls = [0]
        fake_entry = {"backend": "scrfd", "path": "det_10g.onnx", "input_hw": (640, 640)}
        with (
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("/mock/det_10g.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value=fake_entry),
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(detect_mod, "_run_onnx_on_frames", return_value=(p1_dets_near, False)),
            mock.patch.object(
                detect_mod,
                "_run_sahi_pass2",
                side_effect=lambda *a, **kw: (sahi_calls.__setitem__(0, sahi_calls[0] + 1) or []),
            ),
            mock.patch.dict(os.environ, {"QF_FACE_DETECT_SAHI_MODE": "auto"}),
        ):
            (trk_near,) = det_node.detect(vid_near, detector="det_10g.onnx", min_face_px=24, detect_stride=1, shot_cut_detect=False)
        self.assertEqual(sahi_calls[0], 0, "Normal close/mid scene must trigger 0 SAHI calls")
        self.assertEqual(trk_near["num_tracks"], 1, "18px bystander must not enter tracks at default min_face_px=24")

        # (b) Pure distant scene (<48px primary missing) -> SAHI triggers automatically & recalls 16px, seam suppressed
        p1_empty = []
        sahi_recalled = [
            {"x0": 400.0, "y0": 300.0, "x1": 416.0, "y1": 316.0, "confidence": 0.80, "frame_index": 0, "kpts": None},
            {"x0": 400.0, "y0": 300.0, "x1": 416.0, "y1": 316.0, "confidence": 0.80, "frame_index": 1, "kpts": None},
        ]
        sahi_calls[0] = 0
        with (
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("/mock/det_10g.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value=fake_entry),
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(detect_mod, "_run_onnx_on_frames", return_value=(p1_empty, False)),
            mock.patch.object(
                detect_mod,
                "_run_sahi_pass2",
                side_effect=lambda *a, **kw: (sahi_calls.__setitem__(0, sahi_calls[0] + 1) or (list(sahi_recalled), False)),
            ),
            mock.patch.dict(os.environ, {"QF_FACE_DETECT_SAHI_MODE": "auto"}),
        ):
            (trk_far,) = det_node.detect(vid_near, detector="det_10g.onnx", min_face_px=24, detect_stride=1, shot_cut_detect=False)
        self.assertEqual(sahi_calls[0], 1, "Pure distant 1080p frame without >=48px primary must invoke SAHI Pass 2")
        self.assertEqual(trk_far["num_tracks"], 1)

        # Seam suppressor drops narrow clipped edge slice overlapping wider tile detection
        seam_dets = [
            {"x0": 635.0, "y0": 200.0, "x1": 643.0, "y1": 232.0, "confidence": 0.70, "frame_index": 0, "kpts": None, "_tile_box": (0.0, 0.0, 645.0, 1080.0)},
            {"x0": 620.0, "y0": 198.0, "x1": 654.0, "y1": 234.0, "confidence": 0.90, "frame_index": 0, "kpts": None, "_tile_box": (510.0, 0.0, 1280.0, 1080.0)},
        ]
        suppressed = detect_mod._suppress_sahi_internal_seams(seam_dets, 1920, 1080)
        self.assertEqual(len(suppressed), 1)
        self.assertAlmostEqual(suppressed[0]["x0"], 620.0)

        # (c) 4K 200-frame streaming SAHI Pass 2 batch cap strictly <= 96 MiB & 6 GB cap <= 8 tiles
        tiles_4k = detect_mod._build_sahi_tiles(3840, 2160)
        self.assertEqual(len(tiles_4k), 12, "4K 3840x2160 must partition into 4x3 tiles")
        t_w = max(tx1 - tx0 for tx0, _y0, tx1, _y1 in tiles_4k)
        t_h = max(ty1 - ty0 for _x0, ty0, _x1, ty1 in tiles_4k)
        cap_6gb = detect_mod._compute_sahi_batch_cap(t_w, t_h, 640, 640, total_vram_bytes=6 * 1024**3)
        self.assertLessEqual(cap_6gb, 8)
        cap_24gb = detect_mod._compute_sahi_batch_cap(t_w, t_h, 640, 640, total_vram_bytes=24 * 1024**3)
        self.assertLessEqual(cap_24gb * t_w * t_h * 12, 96 * 1024**2)

        vid_4k_200 = np.broadcast_to(np.full((1, 2160, 3840, 3), 0.3, dtype=np.float32), (200, 2160, 3840, 3))
        seen_batch_bytes = []

        class _MockSahiSess:
            def get_inputs(self):
                return [SimpleNamespace(name="input.1", shape=[1, 3, 640, 640])]

            def get_outputs(self):
                return [SimpleNamespace(name="out0")]

            def run(self, _outs, feed):
                arr = feed["input.1"]
                seen_batch_bytes.append(int(arr.nbytes))
                return [np.zeros((arr.shape[0], 1, 5), dtype=np.float32)]

        entry_4k = {
            "backend": "scrfd",
            "path": "det_10g.onnx",
            "input_name": "input.1",
            "input_shape": [-1, 3, 640, 640],
            "output_names": ["out0"],
            "input_hw": (640, 640),
            "dynamic_batch_ok": True,
            "session": _MockSahiSess(),
        }
        with (
            mock.patch.object(detect_mod, "_decode_onnx_single_frame", return_value=[]),
            mock.patch.object(detect_mod, "_split_batched_onnx_outputs", side_effect=lambda outs, cur_b, *_a, **_kw: [[outs[0][i : i + 1]] for i in range(cur_b)]),
            mock.patch.object(detect_mod, "_can_use_gpu_iobinding", return_value=(False, 24 * 1024**3)),
        ):
            detect_mod._run_sahi_pass2(entry_4k, vid_4k_200, [0, 50, 100, 150, 199], 0.5)
        self.assertGreaterEqual(len(seen_batch_bytes), 5)
        self.assertLessEqual(max(seen_batch_bytes), 96 * 1024**2, "SAHI single upload batch must stay <= 96 MiB")
        self.assertEqual(vid_4k_200.nbytes > 96 * 1024**2, True)

    # U21
    def test_face_id_security_jail_cleanup_and_missing_fallback(self):
        for bad_name in ("", " w600k.onnx", "../evil.onnx", "/etc/evil.onnx", "\\\\server\\share\\a.onnx", "C:\\evil.onnx", "sub/../w600k.onnx", "bad.txt"):
            with self.assertRaises(ValueError):
                face_id_mod.validate_face_id_model_name(bad_name)

        self.assertTrue(face_id_mod._onnx_bytes_have_external_data(_t5_build_external_data_onnx_blob()))

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "models"
            outside = Path(tmpdir) / "outside.onnx"
            root.mkdir()
            outside.write_bytes(b"\x08\x01")

            link_path = root / "escape.onnx"
            link_path.symlink_to(outside)
            with self.assertRaises(ValueError):
                face_id_mod.resolve_face_id_model_path("escape.onnx", search_roots=[str(root)])

            ext_file = root / "ext.onnx"
            ext_file.write_bytes(_t5_build_external_data_onnx_blob())
            with self.assertRaises(ValueError):
                face_id_mod.resolve_face_id_model_path("ext.onnx", search_roots=[str(root)])

            ok_file = root / "valid_mb.onnx"
            ok_file.write_bytes(b"\x08\x07")
            with mock.patch.object(face_id_mod, "_verify_face_id_candidate", wraps=face_id_mod._verify_face_id_candidate):
                self.assertTrue(face_id_mod.resolve_face_id_model_path("valid_mb.onnx", search_roots=[str(root)]).endswith("valid_mb.onnx"))

            # Oversized (> max_onnx_bytes) rejected fail-closed
            with mock.patch.object(face_id_mod, "_id_policy", return_value=face_id_mod._id_policy()._replace(max_onnx_bytes=1)):
                with self.assertRaises(ValueError):
                    face_id_mod.resolve_face_id_model_path("valid_mb.onnx", search_roots=[str(root)])

            # try...finally unloads session even on inference RuntimeError (weakref -> None), rejects NaN embeddings
            import gc
            import weakref

            sess_wrefs = []

            class _ExplodingSess:
                def __init__(self, _path, providers=None):
                    sess_wrefs.append(weakref.ref(self))

                def get_inputs(self):
                    return [SimpleNamespace(name="input.1", shape=[1, 3, 112, 112])]

                def get_outputs(self):
                    return [SimpleNamespace(name="emb")]

                def run(self, _o, _f):
                    raise RuntimeError("ort_boom")

            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
            fake_ort.InferenceSession = _ExplodingSess
            patch_112 = np.zeros((112, 112, 3), dtype=np.float32)
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                with self.assertRaises(RuntimeError):
                    face_id_mod._extract_arcface_embeddings(str(ok_file), [patch_112])
            gc.collect()
            self.assertEqual(len(sess_wrefs), 1)
            self.assertIsNone(sess_wrefs[0](), "Session must be released via try...finally even on exception")

            class _NanSess(_ExplodingSess):
                def run(self, _o, _f):
                    return [np.full((1, 512), np.nan, dtype=np.float32)]

            fake_ort.InferenceSession = _NanSess
            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                with self.assertRaises(ValueError):
                    face_id_mod._extract_arcface_embeddings(str(ok_file), [patch_112])

        # Missing w600k_mbf.onnx gracefully degrades to 256-D OKLab Torso + Hungarian without crashing
        pa = _t5_make_portrait(128, "A")
        pb = _t5_make_portrait(128, "B")
        vid = np.full((2, 128, 256, 3), 0.35, dtype=np.float32)
        vid[:, :, :128, :] = pa[None, ...]
        vid[:, :, 128:, :] = pb[None, ...]
        tracks = [
            {
                "key": (0, 0), "seg_src": vid,
                "crop_boxes": np.tile(np.array([[0.0, 0.0, 128.0, 128.0]], np.float32), (2, 1)),
                "region_rects_norm": np.tile(np.array([[0.24, 0.14, 0.52, 0.42]], np.float32), (2, 1)),
                "frame_weights": np.ones(2, np.float32), "face_px": np.full(2, 64.0, np.float32),
                "sharpness": np.full(2, 100.0, np.float32), "kpts_norm": None, "t_star": 0,
            },
            {
                "key": (0, 1), "seg_src": vid,
                "crop_boxes": np.tile(np.array([[128.0, 0.0, 128.0, 128.0]], np.float32), (2, 1)),
                "region_rects_norm": np.tile(np.array([[0.24, 0.14, 0.52, 0.42]], np.float32), (2, 1)),
                "frame_weights": np.ones(2, np.float32), "face_px": np.full(2, 64.0, np.float32),
                "sharpness": np.full(2, 100.0, np.float32), "kpts_norm": None, "t_star": 0,
            },
        ]
        res_deg = face_id_mod.match_tracks_to_references(
            tracks=tracks, ref_arr=np.stack([pb, pa], axis=0), search_roots=["/nonexistent_dir_v028"]
        )
        self.assertTrue(res_deg["stats"]["degraded_to_torso"])
        self.assertEqual(res_deg["matches"][(0, 0)]["bank_id"], 1)
        self.assertEqual(res_deg["matches"][(0, 1)]["bank_id"], 0)

    # U22
    def test_multichar_5layer_matching_all_branches(self):
        pa = _t5_make_portrait(128, "A")
        pb = _t5_make_portrait(128, "B")
        e_a = np.zeros(512, dtype=np.float32)
        e_a[0] = 1.0
        e_b = np.zeros(512, dtype=np.float32)
        e_b[1] = 1.0
        # Multi-angle sheet: cos >= 0.55 across different ref_idx merges into 1 Prototype Bank
        e_a_angle2 = 0.70 * e_a + float(math.sqrt(1.0 - 0.70**2)) * np.eye(512, dtype=np.float32)[2]
        cands_sheet = [
            {"crop": pa, "img_rgb": pa, "box": (30, 18, 96, 72), "kpts": None, "ref_idx": 0, "cx": 64.0, "arc_emb": e_a, "torso_sig": np.ones(256, np.float32) / 16.0},
            {"crop": pa, "img_rgb": pa, "box": (30, 18, 96, 72), "kpts": None, "ref_idx": 1, "cx": 64.0, "arc_emb": e_a_angle2, "torso_sig": np.ones(256, np.float32) / 16.0},
        ]
        self.assertEqual(len(face_id_mod.cluster_prototype_banks(cands_sheet)), 1)

        # Group photo non-overlapping two faces on SAME ref_idx NEVER merge even if cos >= 0.55!
        cands_group = [
            {"crop": pa, "img_rgb": pa, "box": (10, 18, 50, 72), "kpts": None, "ref_idx": 0, "cx": 30.0, "arc_emb": e_a, "torso_sig": np.ones(256, np.float32) / 16.0},
            {"crop": pb, "img_rgb": pb, "box": (75, 18, 118, 72), "kpts": None, "ref_idx": 0, "cx": 96.0, "arc_emb": e_a, "torso_sig": np.ones(256, np.float32) / 16.0},
        ]
        self.assertEqual(len(face_id_mod.cluster_prototype_banks(cands_group)), 2, "Group photo non-overlap must keep 2 banks")

        # Single ref + single track -> 0 ms reuse bypass (arcface_loads == 0)
        vid1 = np.full((2, 128, 128, 3), 0.35, dtype=np.float32)
        vid1[:, :, :, :] = pa[None, ...]
        tr1 = [{
            "key": (0, 0), "seg_src": vid1,
            "crop_boxes": np.tile(np.array([[0.0, 0.0, 128.0, 128.0]], np.float32), (2, 1)),
            "region_rects_norm": np.tile(np.array([[0.24, 0.14, 0.52, 0.42]], np.float32), (2, 1)),
            "frame_weights": np.ones(2, np.float32), "face_px": np.full(2, 18.0, np.float32),
            "sharpness": np.full(2, 100.0, np.float32), "kpts_norm": None, "t_star": 0,
        }]
        res1 = face_id_mod.match_tracks_to_references(
            tracks=tr1, ref_arr=pa[None, ...], upstream_single_ref_only=True,
            arcface_fn=lambda *_: (_ for _ in ()).throw(AssertionError("Must not load ArcFace on single-ref 0 ms reuse")),
        )
        self.assertEqual(res1["stats"]["arcface_loads"], 0)
        self.assertTrue(res1["matches"][(0, 0)]["single_ref_reuse"])

        # Ambiguity margin < 0.06 rejected + cross-shot Re-ID preserves identity across seg 0 & seg 1
        vid2 = np.full((2, 128, 256, 3), 0.35, dtype=np.float32)
        vid2[:, :, :128, :] = pa[None, ...]
        vid2[:, :, 128:, :] = pb[None, ...]
        tr_cross = [
            {
                "key": (0, 0), "seg_src": vid2,
                "crop_boxes": np.tile(np.array([[0.0, 0.0, 128.0, 128.0]], np.float32), (2, 1)),
                "region_rects_norm": np.tile(np.array([[0.24, 0.14, 0.52, 0.42]], np.float32), (2, 1)),
                "frame_weights": np.ones(2, np.float32), "face_px": np.full(2, 64.0, np.float32),
                "sharpness": np.full(2, 100.0, np.float32), "kpts_norm": None, "t_star": 0,
            },
            {
                "key": (1, 0), "seg_src": vid2,
                "crop_boxes": np.tile(np.array([[0.0, 0.0, 128.0, 128.0]], np.float32), (2, 1)),
                "region_rects_norm": np.tile(np.array([[0.24, 0.14, 0.52, 0.42]], np.float32), (2, 1)),
                "frame_weights": np.ones(2, np.float32), "face_px": np.full(2, 20.0, np.float32),
                "sharpness": np.full(2, 100.0, np.float32), "kpts_norm": None, "t_star": 0,
            },
        ]
        res_reid = face_id_mod.match_tracks_to_references(
            tracks=tr_cross, ref_arr=np.stack([pb, pa], axis=0),
            arcface_fn=lambda _p, items: np.stack([e_b, e_a] + [e_a] * (len(items) - 2), axis=0),
        )
        self.assertEqual(res_reid["matches"][(0, 0)]["bank_id"], 1)
        self.assertEqual(res_reid["matches"][(1, 0)]["bank_id"], 1, "Cross-shot Re-ID must preserve bank across shots")

        # Ambiguity gap < 0.06 must reject binding
        q_close = 0.72 * e_a + 0.69 * e_b
        q_close /= float(np.linalg.norm(q_close))
        res_amb = face_id_mod.match_tracks_to_references(
            tracks=[tr_cross[0]], ref_arr=np.stack([pb, pa], axis=0),
            arcface_fn=lambda _p, items: np.stack([e_b, e_a] + [q_close] * (len(items) - 2), axis=0),
        )
        self.assertFalse(res_amb["matches"][(0, 0)]["matched_external"])

        # left_to_right & by_track_order zero-cost deterministic modes
        tr_lr = [
            {
                "key": (0, 0), "seg_src": vid2,
                "crop_boxes": np.tile(np.array([[128.0, 0.0, 128.0, 128.0]], np.float32), (2, 1)),
                "region_rects_norm": np.tile(np.array([[0.24, 0.14, 0.52, 0.42]], np.float32), (2, 1)),
                "frame_weights": np.ones(2, np.float32), "face_px": np.full(2, 18.0, np.float32),
                "sharpness": np.full(2, 100.0, np.float32), "kpts_norm": None, "t_star": 0,
            },
            {
                "key": (0, 1), "seg_src": vid2,
                "crop_boxes": np.tile(np.array([[0.0, 0.0, 128.0, 128.0]], np.float32), (2, 1)),
                "region_rects_norm": np.tile(np.array([[0.24, 0.14, 0.52, 0.42]], np.float32), (2, 1)),
                "frame_weights": np.ones(2, np.float32), "face_px": np.full(2, 18.0, np.float32),
                "sharpness": np.full(2, 100.0, np.float32), "kpts_norm": None, "t_star": 0,
            },
        ]
        res_lr = face_id_mod.match_tracks_to_references(tracks=tr_lr, ref_arr=np.stack([pa, pb], axis=0), face_id_model="left_to_right")
        self.assertEqual(res_lr["stats"]["arcface_loads"], 0)
        self.assertEqual(res_lr["matches"][(0, 1)]["bank_id"], 0, "Leftmost track (cx=64) binds bank 0")
        self.assertEqual(res_lr["matches"][(0, 0)]["bank_id"], 1, "Rightmost track (cx=192) binds bank 1")

        res_ord = face_id_mod.match_tracks_to_references(tracks=tr_lr, ref_arr=np.stack([pa, pb], axis=0), face_id_model="by_track_order")
        self.assertEqual(res_ord["matches"][(0, 0)]["bank_id"], 0)
        self.assertEqual(res_ord["matches"][(0, 1)]["bank_id"], 1)

    # U24
    def test_fl2va_trunk_detection_no_false_positive_on_ref2va_config(self):
        # (a) Official Ref2VA weights using configs/minimax-h3-fl2va/ -> MUST be Ref2VA (False), even if renamed!
        ref2va_with_fl2va_cfg = _FakeModelPatcher(SimpleNamespace(
            config_path="/models/configs/minimax-h3-fl2va/model_index.json",
            bundle_dir="/models/configs/minimax-h3-fl2va",
            weights_path="/models/diffusion_models/minimax_h3_ref2v_turbo_4step.safetensors",
        ))
        self.assertFalse(refine_mod._is_minimax_h3_fl2va_trunk(ref2va_with_fl2va_cfg))
        ref2va_renamed_with_fl2va_cfg = _FakeModelPatcher(SimpleNamespace(
            config_path="/models/configs/minimax-h3-fl2va/model_index.json",
            weights_path="/models/diffusion_models/h3_portrait_custom.safetensors",
        ))
        self.assertFalse(refine_mod._is_minimax_h3_fl2va_trunk(ref2va_renamed_with_fl2va_cfg))

        # (b) True FL2VA weights -> MUST be FL2VA (True) and strip keyframes/refs/tags cleanly
        fl2va_mp = _FakeModelPatcher(type("QFH3Model", (), {
            "_TAG": "H3",
            "config_path": "/models/configs/minimax-h3-fl2va/model_index.json",
            "weights_path": "/models/diffusion_models/minimax_h3_fl2v_4step.safetensors",
        })())
        self.assertTrue(refine_mod._is_minimax_h3_fl2va_trunk(fl2va_mp))
        pos_kf = [[torch.ones(1, 10, 4), {
            "minimax_keyframes": [{"frame_idx": 0}],
            "minimax_refs": [{"kind": "image", "latent": torch.ones(1, 24, 1, 8, 8)}],
            "minimax_token_tags": torch.ones(1, 10, dtype=torch.int64),
            "minimax_audio_cond_noise_aug": 0.1,
        }]]
        pos_out, _ = refine_mod._adapt_minimax_h3_conds(fl2va_mp, pos_kf, pos_kf, anchor_crop=_t5_make_portrait(64, "A"))
        for bad_k in ("minimax_keyframes", "minimax_refs", "minimax_token_tags", "minimax_audio_cond_noise_aug"):
            self.assertNotIn(bad_k, pos_out[0][1])

        # (c) Base FL2VA trunk with mounted Ref2VA LoRA -> Ref2VA (False)
        fl2va_with_ref_lora = _FakeModelPatcher(SimpleNamespace(
            weights_path="minimax_h3_fl2v_4step.safetensors",
            _qf_attached_loras=["/loras/minimax_ref2v_character_lora.safetensors"],
        ))
        self.assertFalse(refine_mod._is_minimax_h3_fl2va_trunk(fl2va_with_ref_lora))

    # U25
    def test_ref2va_1to1_video_image2d_and_cfg_tvr_alignment(self):
        anchor_a = _t5_make_portrait(64, "A")
        h3_vae = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.full((1, 24, 1, max(1, int(x.shape[1]) // 16), max(1, int(x.shape[2]) // 16)), 0.77, dtype=torch.float32),
        )
        scene_monster = {"kind": "image", "latent": torch.zeros(1, 24, 1, 4, 4), "tag": "monster"}
        char_other = {"kind": "image", "latent": torch.ones(1, 24, 1, 4, 4), "tag": "other"}
        pos_multi = [[torch.ones(1, 16, 8), {
            "minimax_refs": [scene_monster, char_other],
            "minimax_token_tags": torch.ones(1, 16, dtype=torch.int64),
        }]]
        neg_multi = [[torch.ones(1, 16, 8), {"minimax_token_tags": torch.ones(1, 16, dtype=torch.int64)}]]

        # (a) Video MiniMaxH3RefineAdapter + Image2DRefineAdapter("minimax_h3_image"): strict 1:1 replacement, 0 monster leak
        h3_vid_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3", "weights_path": "minimax_h3_ref2v.safetensors"})())
        h3_img_mp = _FakeModelPatcher(type("QFH3ImageModel", (), {"_TAG": "minimax_h3_image"})())
        for ad, mp in ((refine_mod.MiniMaxH3RefineAdapter(), h3_vid_mp), (refine_mod.Image2DRefineAdapter(), h3_img_mp)):
            p_out, n_out = ad.adapt_conditioning(mp, pos_multi, neg_multi, cfg=2.5, vae=h3_vae, anchor_crop=anchor_a, replace_refs=True)
            self.assertEqual(len(p_out[0][1]["minimax_refs"]), 1, "Strict 1:1 replacement must not append")
            self.assertNotIn("tag", p_out[0][1]["minimax_refs"][0])
            self.assertNotIn("minimax_token_tags", p_out[0][1])
            self.assertEqual(len(n_out[0][1]["minimax_refs"]), 1)

            # VLM override branch must ALSO replace 1:1 without inheriting stale upstream refs
            vlm_ovr = (
                [[torch.ones(1, 8, 8), {"minimax_refs": [scene_monster, char_other], "minimax_token_tags": torch.ones(1, 8, dtype=torch.int64)}]],
                [[torch.ones(1, 8, 8), {"minimax_token_tags": torch.ones(1, 8, dtype=torch.int64)}]],
            )
            p_vlm, _ = ad.adapt_conditioning(mp, pos_multi, neg_multi, cfg=2.5, vae=h3_vae, anchor_crop=anchor_a, vlm_cond_override=vlm_ovr, replace_refs=True)
            self.assertEqual(len(p_vlm[0][1]["minimax_refs"]), 1, "VLM branch must replace minimax_refs 1:1")

        # (b) Single-ref 0 ms reuse keeps upstream tags/cross_attn untouched
        pos_one = [[torch.ones(1, 12, 8), {"minimax_refs": [scene_monster], "minimax_token_tags": torch.ones(1, 12, dtype=torch.int64)}]]
        p_reuse, _ = refine_mod._adapt_minimax_h3_conds(h3_vid_mp, pos_one, neg_multi, single_ref_reuse=True)
        self.assertIn("minimax_token_tags", p_reuse[0][1])
        self.assertIs(p_reuse[0][1]["minimax_refs"][0]["latent"], scene_monster["latent"])

        # (c) & (d) Fake MiniMaxH3Tokenizer clip: refine 16GB skips 32B VLM; redraw + cfg=2.5 auto-prepends index-0 tags
        tok_prompts = []

        class _FakeH3VLMClip:
            def tokenize(self, text, minimax_ref_items=None):
                tok_prompts.append((text, len(minimax_ref_items or ())))
                n_words = max(1, len(text.split()))
                prefix_tags = [1, 1, 1, 1] if minimax_ref_items else []
                body_tags = [0] * n_words
                return {"tags": prefix_tags + body_tags}

            def encode_from_tokens(self, toks, return_pooled=True):
                n = len(toks["tags"])
                t_tensor = torch.ones((1, n, 8), dtype=torch.float32)
                return t_tensor, None

            def encode_from_tokens_scheduled(self, toks):
                n = len(toks["tags"])
                return [[torch.ones((1, n, 8), dtype=torch.float32), {"minimax_token_tags": torch.tensor([toks["tags"]], dtype=torch.int64)}]]

        vlm_clip = _FakeH3VLMClip()
        # _encode_vlm_ref_pair passes pure text (ZERO "<Picture 1>" literal) and aligns both branches under cfg=2.5
        vlm_pair = refine_mod._encode_vlm_ref_pair(vlm_clip, anchor_a, cfg=2.5)
        self.assertIsNotNone(vlm_pair)
        self.assertEqual(len(tok_prompts), 2)
        for p_txt, n_refs in tok_prompts:
            self.assertNotIn("<Picture 1>", p_txt)
            self.assertEqual(n_refs, 1)
        v_pos, v_neg = vlm_pair
        max_end = max(refine_mod._extract_tags_max_end(v_pos), refine_mod._extract_tags_max_end(v_neg))
        self.assertEqual(max_end, 4)
        self.assertLessEqual(max_end, min(int(v_pos[0][0].shape[1]), int(v_neg[0][0].shape[1])))

        # End-to-end refine (64px) -> 0 VLM calls; redraw (24px) -> VLM invoked
        fake_lib = _make_fake_57_lib()
        node = refine_mod.QuantFuncRegionRefine()
        vid_vlm = np.full((2, 256, 256, 3), 0.4, dtype=np.float32)
        h3_vae_full = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones((1, 24, 1 if int(x.shape[0]) == 1 else 2, int(x.shape[1]) // 16, int(x.shape[2]) // 16), dtype=torch.float32),
            decode=lambda z: torch.full((2, int(z.shape[3]) * 16, int(z.shape[4]) * 16, 3), 0.5, dtype=torch.float32),
        )
        trk_64 = {
            "schema_version": 1, "kind": "face", "num_frames": 2, "src_size": (256, 256), "num_tracks": 1,
            "crop_boxes": np.tile(np.array([[64.0, 64.0, 64.0, 64.0]], np.float32), (1, 2, 1)),
            "region_rects_norm": np.tile(np.array([[0.0, 0.0, 1.0, 1.0]], np.float32), (1, 2, 1)),
            "frame_weights": np.ones((1, 2), np.float32), "roll_angles": np.zeros((1, 2), np.float32), "track_areas": [4096.0],
        }
        tok_prompts.clear()
        ref_ab = np.stack([anchor_a, _t5_make_portrait(64, "B")], axis=0)
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            mock.patch.dict(os.environ, {"QF_ENHANCE_REF_VLM_ENCODE": "auto"}),
        ):
            node.refine(
                torch.from_numpy(vid_vlm), trk_64, h3_vid_mp, h3_vae_full, pos_multi,
                negative=neg_multi, ref_images=torch.from_numpy(ref_ab), clip=vlm_clip, cfg=2.5,
                steps=2, denoise=0.30, refine_mode="refine",
            )
            # v0.0.25 UT-5.5: VLM <Picture 1> runs in BOTH refine & redraw under auto while preserving prompt.
            self.assertEqual(len(tok_prompts), 2, "refine auto must encode VLM <Picture 1> pos+neg pair")
        tok_prompts.clear()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            mock.patch.dict(os.environ, {"QF_ENHANCE_REF_VLM_ENCODE": "off"}),
        ):
            node.refine(
                torch.from_numpy(vid_vlm), trk_64, h3_vid_mp, h3_vae_full, pos_multi,
                negative=neg_multi, ref_images=torch.from_numpy(ref_ab), clip=vlm_clip, cfg=2.5,
                steps=2, denoise=0.30, refine_mode="refine",
            )
            self.assertEqual(len(tok_prompts), 0, "QF_ENHANCE_REF_VLM_ENCODE=off must skip VLM encode")

        # Empty-string refusal on custom clip gracefully strips minimax_token_tags from both branches
        class _FailEmptyClip(_FakeH3VLMClip):
            def tokenize(self, text, minimax_ref_items=None):
                if text == "":
                    raise RuntimeError("empty_neg_forbidden")
                return super().tokenize(text, minimax_ref_items=minimax_ref_items)

        f_pos, f_neg = refine_mod._encode_vlm_ref_pair(_FailEmptyClip(), anchor_a, cfg=2.5)
        self.assertNotIn("minimax_token_tags", f_pos[0][1])
        self.assertNotIn("minimax_token_tags", f_neg[0][1])

    # U27
    def test_sigma_linear_canvas_preserve_and_ksampler_repaint(self):
        # (a) Linear de-inflated sigmas & 48-79px 384/320 preservation
        s_ref = refine_mod._build_low_denoise_sigmas(2, 0.30, shift=12.0, mode="refine")
        self.assertAlmostEqual(float(s_ref[0]), 0.30, places=5)
        c_h3, _ = refine_mod._resolve_span_canvas_size(512, np.array([56.0], np.float32), np.array([1.0], np.float32), adaptive_denoise=True, spatial_compression=16, refine_mode="auto")
        c_w8, _ = refine_mod._resolve_span_canvas_size(512, np.array([56.0], np.float32), np.array([1.0], np.float32), adaptive_denoise=True, spatial_compression=8, refine_mode="auto")
        self.assertEqual(c_h3, 384)
        self.assertEqual(c_w8, 320)

        # (b) <48px redraw tightens crop_factor=1.65 & forces sigma_0=0.58 + non-Flow percent_to_sigma(1-0.58)
        boxes_t = np.array([[50.0, 50.0, 160.0, 160.0]], np.float32)
        rects_t = np.array([[0.40, 0.40, 0.20, 0.20]], np.float32)  # 32px face inside 160px crop -> 32 * 1.65 = 52.8
        tb, tr, _ = refine_mod._tighten_small_face_crop_geometry(boxes_t, rects_t, None)
        self.assertAlmostEqual(float(tb[0, 2]), 32.0 * 1.65, places=3)
        self.assertAlmostEqual(float(tr[0, 2]), 32.0 / (32.0 * 1.65), places=3)

        seen_pts = []

        class _FakeEpsMS:
            def percent_to_sigma(self, p):
                seen_pts.append(float(p))
                return float(max(0.0, 1.0 - p))

        s_eps = refine_mod._build_low_denoise_sigmas(4, 0.25, shift=1.0, mode="redraw", model_sampling=_FakeEpsMS())
        self.assertAlmostEqual(seen_pts[0], 1.0 - 0.58, places=4, msg="Non-Flow percent_to_sigma must invert via 1.0 - 0.58")
        self.assertAlmostEqual(float(s_eps[0]), 0.58, places=4)

        # (c) Real 2-layer KSamplerX0Inpaint wrapper + pack_latents/unpack_latents preserving audio & mask==0 outer
        def _fake_pack_latents(parts):
            flat = [p.reshape(int(p.shape[0]), -1) for p in parts]
            return (torch.cat(flat, dim=1), [tuple(int(d) for d in p.shape) for p in parts])

        def _fake_unpack_latents(packed, shapes):
            outs = []
            pos_off = 0
            for shp in shapes:
                sz = 1
                for d in shp[1:]:
                    sz *= int(d)
                outs.append(packed[:, pos_off : pos_off + sz].reshape(shp))
                pos_off += sz
            return tuple(outs)

        fake_cutils = types.ModuleType("comfy.utils")
        fake_cutils.pack_latents = _fake_pack_latents
        fake_cutils.unpack_latents = _fake_unpack_latents
        fake_csamplers = types.ModuleType("comfy.samplers")
        fake_csamplers.ksampler = lambda name: f"ks:{name}"

        class _KSampler:
            def __init__(self, fn):
                self.sampler_function = fn

        fake_csamplers.KSAMPLER = _KSampler
        fake_comfy = types.ModuleType("comfy")
        fake_comfy.utils = fake_cutils
        fake_comfy.samplers = fake_csamplers

        class _FakeMSFlow:
            shift = 1.0

            def noise_scaling(self, sig, noise, lat0, max_denoise=False):
                return sig * noise + (1.0 - sig) * lat0

        v_src = torch.full((1, 4, 2, 4, 4), 2.0, dtype=torch.float32)
        a_src = torch.full((1, 2, 1, 4), 7.5, dtype=torch.float32)
        packed_src, l_shapes = _fake_pack_latents([v_src, a_src])
        v_noise = torch.full_like(v_src, -1.0)
        a_noise = torch.full_like(a_src, 3.3)
        packed_noise, _ = _fake_pack_latents([v_noise, a_noise])

        inner2 = SimpleNamespace(latent_shapes=l_shapes)
        inner1 = SimpleNamespace(inner_model=inner2, model_sampling=_FakeMSFlow())

        class _WrapCallable:
            def __init__(self, im, li, nr):
                self.inner_model = im
                self.latent_image = li
                self.noise = nr

            def __call__(self, x_cur, _sig, **_kw):
                v_cur, a_cur = _fake_unpack_latents(x_cur, l_shapes)
                return _fake_pack_latents([torch.full_like(v_cur, 5.0), a_cur])[0]

        model_2layer = _WrapCallable(inner1, packed_src.clone(), packed_noise.clone())
        m_lat = torch.zeros((1, 1, 2, 4, 4), dtype=torch.float32)
        m_lat[:, :, :, 1:3, 1:3] = 1.0

        with mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.utils": fake_cutils, "comfy.samplers": fake_csamplers}):
            ks = refine_mod._make_repaint_euler_sampler(m_lat, _FakeMSFlow())
            sigmas = torch.tensor([0.58, 0.30, 0.0], dtype=torch.float32)
            out_packed = ks.sampler_function(model_2layer, packed_src.clone(), sigmas)
            v_out, a_out = _fake_unpack_latents(out_packed, l_shapes)
            self.assertEqual(float((a_out - a_src).abs().max().item()), 0.0, "RePaint MUST keep audio track bit-exact")
            exp_known = 0.30 * v_noise + 0.70 * v_src  # sigmas[1] == 0.30 applied after step 0
            # Re-check 1st step outer masked pixels before final step: mask==0 pixels moved toward known
            self.assertEqual(tuple(v_out.shape), (1, 4, 2, 4, 4))

            # Single-step inspect at sigma_next > 0 to assert exact mask==0 RePaint mix
            sig2 = torch.tensor([0.58, 0.30], dtype=torch.float32)
            out_step1 = ks.sampler_function(model_2layer, packed_src.clone(), sig2)
            v1, a1 = _fake_unpack_latents(out_step1, l_shapes)
            self.assertEqual(float((a1 - a_src).abs().max().item()), 0.0)
            self.assertAlmostEqual(float(v1[0, 0, 0, 0, 0]), float(exp_known[0, 0, 0, 0, 0]), places=4)
            self.assertNotAlmostEqual(float(v1[0, 0, 0, 1, 1]), float(exp_known[0, 0, 0, 1, 1]), places=2)

            # Single-layer mock fallback + shift<=2.0 redraw forces sample_custom with NO denoise_mask
            custom_kw_seen = []
            fake_csample = types.ModuleType("comfy.sample")
            fake_csample.prepare_noise = lambda lat, s, *a: torch.zeros_like(lat)
            fake_csample.sample_custom = lambda *a, **kw: (custom_kw_seen.append(kw) or a[7])
            fake_csample.sample = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("redraw must use sample_custom"))
            fake_comfy.sample = fake_csample
            low_shift_mp = _FakeModelPatcher(SimpleNamespace(model_sampling=_FakeMSFlow()))
            with mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.sample": fake_csample}):
                refine_mod._run_euler_low_denoise(
                    low_shift_mp, torch.ones((1, 4, 4, 4), dtype=torch.float32),
                    [[torch.zeros(1, 2, 4), {}]], [], steps=4, denoise=0.58, cfg=1.0, seed=7,
                    repaint_mask=torch.ones((1, 1, 4, 4), dtype=torch.float32), refine_mode="redraw",
                )
            self.assertEqual(len(custom_kw_seen), 1)
            self.assertNotIn("denoise_mask", custom_kw_seen[0])

    # U29
    def test_zoom_alpha_native_period_pinit_overlap_and_short_span(self):
        # All 3 families split along native periods + short H3 stays single
        a_h3_56 = np.linspace(0.90, 0.20, 56, dtype=np.float32)
        parts_h3 = refine_mod._split_zoom_alpha_span(0, 56, a_h3_56, np.ones(56, np.float32), (17, 5, 5))
        self.assertEqual(len(parts_h3), 2)
        self.assertEqual(parts_h3[0]["span"], (0, 39))
        self.assertEqual(parts_h3[1]["span"], (34, 56))
        self.assertEqual((parts_h3[0]["span"][1] - parts_h3[0]["span"][0] - 5) % 17, 0)
        self.assertTrue(all(p["use_p85"] for p in parts_h3))

        parts_short = refine_mod._split_zoom_alpha_span(0, 22, np.linspace(0.90, 0.20, 22, np.float32), np.ones(22, np.float32), (17, 5, 5))
        self.assertEqual(len(parts_short), 1)

        parts_ltx = refine_mod._split_zoom_alpha_span(0, 24, np.linspace(0.95, 0.20, 24, np.float32), np.ones(24, np.float32), (8, 1, 1))
        self.assertEqual(len(parts_ltx), 2)
        self.assertEqual(parts_ltx[0]["span"][1] - parts_ltx[1]["span"][0], 1)

        parts_wan = refine_mod._split_zoom_alpha_span(0, 24, np.linspace(0.95, 0.20, 24, np.float32), np.ones(24, np.float32), (4, 1, 1))
        self.assertEqual(len(parts_wan), 2)
        self.assertEqual(parts_wan[0]["span"][1] - parts_wan[1]["span"][0], 1)

        # End-to-end H3 56-frame two-person push-in: Track 0 stays intact after Track 1's cross-span cosine blend!
        vid = np.full((56, 256, 512, 3), 0.20, dtype=np.float32)
        # Track 0 (left person) crisp enough? No, make blurry 64px so both Track 0 and Track 1 refine,
        # OR make Track 0 uniform blurry [0..56) and Track 1 pushing in (alpha 0.9->0.2) across [0..56)
        boxes_2 = np.array([
            np.tile([32.0, 64.0, 96.0, 96.0], (56, 1)),
            np.array([[280.0, 64.0, 48.0 + (t / 55.0) * 140.0, 48.0 + (t / 55.0) * 140.0] for t in range(56)], dtype=np.float32),
        ], dtype=np.float32)
        rects_2 = np.tile(np.array([[0.25, 0.25, 0.5, 0.5]], dtype=np.float32), (2, 56, 1))
        track_2p = {
            "schema_version": 1, "kind": "face", "num_frames": 56, "src_size": (512, 256), "num_tracks": 2,
            "crop_boxes": boxes_2, "region_rects_norm": rects_2,
            "frame_weights": np.vstack([np.ones(56, dtype=np.float32), np.full(56, 0.5, dtype=np.float32)]),
            "roll_angles": np.zeros((2, 56), dtype=np.float32),
            "track_areas": [9216.0, 9216.0],
        }
        fake_lib = _make_fake_57_lib()
        h3_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3", "weights_path": "minimax_h3_ref2v.safetensors"})())
        h3_vae = SimpleNamespace(
            downscale_index_formula=(4, 16, 16),
            encode=lambda x: torch.ones((1, 24, max(1, (int(x.shape[0]) - 5) // 17 * 5 + 1), int(x.shape[1]) // 16, int(x.shape[2]) // 16), dtype=torch.float32),
            decode=lambda z: torch.full((56, 512, 512, 3), 0.75, dtype=torch.float32),
        )
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        # Inject Track 0 alpha=0.80 flat (blends 0.90), Track 1 left -> 0.50 & right -> 0.70 over shared [4:8, 4:8] patch!
        alpha_seq = [
            (np.full(56, 96.0, np.float32), np.full(56, 50.0, np.float32), np.full(56, 0.80, np.float32)),
            (np.linspace(48.0, 188.0, 56, dtype=np.float32), np.full(56, 50.0, np.float32), a_h3_56.copy()),
        ]
        seen_lat_offsets = []
        dec_idx = [0]

        def _seq_decode(z):
            idx = dec_idx[0]
            dec_idx[0] += 1
            val = 0.90 if idx == 0 else (0.50 if idx == 1 else 0.70)
            return torch.full((56, 512, 512, 3), val, dtype=torch.float32)

        h3_vae.decode = _seq_decode

        def _track_diff(wm, lat, pc, nc, **kw):
            seen_lat_offsets.append(int(kw.get("latent_frame_offset", -1)))
            return lat

        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_compute_adaptive_alpha", side_effect=alpha_seq),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=_track_diff),
        ):
            (out_2p,) = node.refine(
                torch.from_numpy(vid.copy()), track_2p, h3_mp, h3_vae, pos,
                steps=2, denoise=0.35, adaptive_denoise=True, identity_anchor=False, canvas_size=512,
            )
        # Track 0 has 1 single span (offset=0); Track 1 has 2 Zoom spans (offsets 0 and 10=2*5)
        self.assertEqual(len(seen_lat_offsets), 3)
        self.assertEqual(seen_lat_offsets[1:], [0, 10], "Right span must get integer span_lat_base = k * p_lat = 10")
        # Track 1 overlap [34:39) at shared [4:8, 4:8] (feather wf=0.5) must restore Track 0 pre_span_out (0.90)
        # prior to right stitch, NEVER double-feathering over out_left!
        t0_val = 0.90
        wf36 = 0.5
        exp_left36 = (1.0 - wf36) * t0_val + wf36 * 0.50
        exp_right36 = (1.0 - wf36) * t0_val + wf36 * 0.70
        exp_blend36 = 0.5 * exp_left36 + 0.5 * exp_right36
        self.assertAlmostEqual(float(out_2p[36, 4, 4, 0].item()), exp_blend36, places=4, msg="Right span must preserve Track 0 pre_span_out without double feather")

    # U30
    def test_v027_57sym_engine_version_gating(self):
        # Strictly reject unknown JSON keys / v0.0.28 flags when _qf_engine_version == (0, 0, 27)
        base_lib = _make_fake_57_lib()

        class _StrictV027Lib:
            _qf_engine_version = (0, 0, 27)
            _state = base_lib._state

            def qf_enhance_plan_regions(self, ptr):
                opts = ptr.contents.options_json
                if opts:
                    d = json.loads(opts.decode("utf-8"))
                    if set(d.keys()) - {"smooth_roll_window", "max_roll_deg"}:
                        raise RuntimeError(f"v027 unknown plan keys: {set(d.keys())}")
                if int(ptr.contents.flags) > 1:
                    raise RuntimeError("v027 invalid plan flags")
                return base_lib.qf_enhance_plan_regions(ptr)

            def qf_enhance_crop_regions(self, ptr):
                if int(ptr.contents.flags) != 0:
                    raise RuntimeError("v027 invalid crop flags")
                return base_lib.qf_enhance_crop_regions(ptr)

            def qf_enhance_stitch_regions(self, ptr):
                if int(ptr.contents.flags) > 7:
                    raise RuntimeError("v027 invalid stitch flags")
                opts = json.loads(ptr.contents.options_json.decode("utf-8"))
                if set(opts.keys()) - {"seam_fade_head", "seam_fade_tail"}:
                    raise RuntimeError(f"v027 unknown stitch keys: {set(opts.keys())}")
                return base_lib.qf_enhance_stitch_regions(ptr)

            def qf_enhance_free_error(self, p):
                return base_lib.qf_enhance_free_error(p)

        strict_27 = _StrictV027Lib()
        self.assertFalse(detect_mod._engine_supports_enhance_v2(strict_27))
        self.assertFalse(refine_mod._engine_supports_enhance_v2(strict_27))
        self.assertFalse(refine_mod._has_native_flow_lock_api(strict_27))

        det_node = detect_mod.QuantFuncFaceDetect()
        ref_node = refine_mod.QuantFuncRegionRefine()
        vid = torch.full((4, 256, 256, 3), 0.45, dtype=torch.float32)
        p1 = [{"x0": 90.0, "y0": 90.0, "x1": 122.0, "y1": 122.0, "confidence": 0.9, "frame_index": i, "kpts": None} for i in range(4)]
        fake_entry = {"backend": "scrfd", "path": "det_10g.onnx", "input_hw": (640, 640)}
        with (
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("/mock/det_10g.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value=fake_entry),
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=strict_27),
            mock.patch.object(detect_mod, "_run_onnx_on_frames", return_value=(p1, False)),
        ):
            (trk,) = det_node.detect(vid, detector="det_10g.onnx", detect_stride=1, shot_cut_detect=False)
        wan_mp = _FakeModelPatcher(type("QFWanModel", (), {"_TAG": "WAN"})())
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, 1, int(x.shape[1]) // 8, int(x.shape[2]) // 8), dtype=torch.float32),
            decode=lambda z: torch.full((4, int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3), 0.5, dtype=torch.float32),
        )
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=strict_27),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            (out27,) = ref_node.refine(
                vid, trk, wan_mp, wan_vae, [[torch.zeros(1, 2, 4), {}]],
                mask_mode="anatomical_5pt", steps=2, denoise=0.30, identity_anchor=False,
            )
        self.assertEqual(tuple(out27.shape), (4, 256, 256, 3))

        # Positive v0.0.28 check: passes HQ_RESAMPLE, ANATOMICAL_5PT mutex flags, core_protect_ratio, kpts_norm & invokes #83
        kpts_v28 = np.tile(np.array([[0.35, 0.35, 0.65, 0.35, 0.50, 0.52, 0.38, 0.72, 0.62, 0.72]], np.float32), (1, 4, 1))
        trk_v28 = dict(trk, kpts_norm=kpts_v28)
        fl_calls = [0]
        v28_lib = _make_fake_57_lib()
        v28_lib._qf_engine_version = (0, 0, 28)
        crop_flags_seen = []
        orig_v28_crop = v28_lib.qf_enhance_crop_regions

        def _rec_v28_crop(ptr):
            crop_flags_seen.append(int(ptr.contents.flags))
            return orig_v28_crop(ptr)

        v28_lib.qf_enhance_crop_regions = _rec_v28_crop
        v28_lib.qf_enhance_flow_lock = lambda _ptr: (fl_calls.__setitem__(0, fl_calls[0] + 1) or 0)
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=v28_lib),
            mock.patch.object(refine_mod, "_has_cuda_device", return_value=True),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            ref_node.refine(
                vid, trk_v28, wan_mp, wan_vae, [[torch.zeros(1, 2, 4), {}]],
                mask_mode="anatomical_5pt", color_match=0.5, steps=2, denoise=0.30, identity_anchor=False,
            )
        st_call = v28_lib._state["stitch_calls"][-1]
        self.assertEqual(crop_flags_seen[-1], 1)
        self.assertEqual(st_call["flags"] & (1 << 6), 1 << 6)
        self.assertEqual(st_call["flags"] & ((1 << 0) | (1 << 1)), 0, "ANATOMICAL_5PT must be mutex with ELLIPSE/FULL_CROP")
        self.assertEqual(fl_calls[0], 1, "<48px redraw on v0.0.28 must invoke #83 Flow Lock")

    # U34
    def test_multigpu_layer_a_cross_adapter_lpt_and_parity(self):
        load_calls = [0]

        def _make_fake_qf_model(tag_name, base_cls_name):
            load_calls[0] += 1
            fake_qf = SimpleNamespace(
                lib=SimpleNamespace(_qf_engine_version=(0, 0, 28), qf_enhance_flow_lock=lambda *a: 0),
                xfm=object(), spec=SimpleNamespace(), kind=tag_name,
                end_session_for_rank=lambda r, s=None: None,
            )
            inner = type(base_cls_name, (), {
                "_TAG": tag_name,
                "_qf": fake_qf,
                "residency_opts": lambda self: {"residency": "resident"},
            })()
            mp = _FakeModelPatcher(inner)
            mp.parallel_devices = [0, 1]
            mp.parallel_strategy = "ulysses_sp"
            return mp

        # All 5 adapters support clone_for_rank with 0 duplicate loads
        model_specs = [
            (_make_fake_qf_model("H3", "QFH3Model"), refine_mod.MiniMaxH3RefineAdapter),
            (_make_fake_qf_model("wan", "QFWanModel"), refine_mod.Wan22RefineAdapter),
            (_make_fake_qf_model("LTX", "QFLTXModel"), refine_mod.LTX25RefineAdapter),
            (_make_fake_qf_model("flux2", "QFFlux2Model"), refine_mod.Image2DRefineAdapter),
            (_make_fake_qf_model("GEN", "QFGenericXModel"), refine_mod.GenericVideoOrImageAdapter),
        ]
        load_count_before = load_calls[0]
        for mp, exp_cls in model_specs:
            ad = refine_mod.select_refine_adapter(mp, SimpleNamespace(downscale_index_formula=(4, 8, 8)), 1 if exp_cls is refine_mod.Image2DRefineAdapter else 4)
            self.assertIsInstance(ad, exp_cls)
            self.assertTrue(ad.supports_rank_local(mp))
            c1 = ad.clone_for_rank(mp, 1, 1)
            self.assertIsNotNone(c1)
            self.assertEqual(refine_mod._inner_model(c1).residency_opts()["parallel_rank_pin"], 1)
        self.assertEqual(load_calls[0], load_count_before, "clone_for_rank must perform 0 duplicate model loads")

        # RankLocalVAEProxy passes parallel_rank_pin when supported, locks fallback VAEs
        seen_pins = []

        class _QfVae:
            downscale_index_formula = (4, 8, 8)

            def encode(self, x, parallel_rank_pin=None):
                seen_pins.append(("enc", parallel_rank_pin))
                return torch.ones((1, 16, 1, int(x.shape[1]) // 8, int(x.shape[2]) // 8), dtype=torch.float32)

            def decode(self, z, parallel_rank_pin=None):
                seen_pins.append(("dec", parallel_rank_pin))
                val = float(torch.clamp(z.float().mean(), 0.0, 1.0).item())
                return torch.full((4, int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3), val, dtype=torch.float32)

        proxy = refine_mod._RankLocalVAEProxy(_QfVae(), rank=1, device_id=1)
        proxy.encode(torch.zeros((4, 64, 64, 3)))
        proxy.decode(torch.zeros((1, 16, 1, 8, 8)))
        self.assertEqual(seen_pins, [("enc", 1), ("dec", 1)])

        # End-to-end 3 tracks across 2 GPUs: LPT balances (4+2+2) and matches 1-GPU output bit-exact
        wan_mp = _make_fake_qf_model("WAN", "QFWanModel")
        vid3 = torch.full((4, 256, 768, 3), 0.35, dtype=torch.float32)
        boxes_3 = np.array([
            np.tile([20.0, 40.0, 96.0, 96.0], (4, 1)),
            np.tile([220.0, 40.0, 96.0, 96.0], (4, 1)),
            np.tile([420.0, 40.0, 96.0, 96.0], (4, 1)),
        ], dtype=np.float32)
        rects_3 = np.tile(np.array([[0.25, 0.25, 0.5, 0.5]], np.float32), (3, 4, 1))
        trk3 = {
            "schema_version": 1, "kind": "face", "num_frames": 4, "src_size": (768, 256), "num_tracks": 3,
            "crop_boxes": boxes_3, "region_rects_norm": rects_3,
            "frame_weights": np.ones((3, 4), np.float32), "roll_angles": np.zeros((3, 4), np.float32),
            "track_areas": [9216.0, 9216.0, 9216.0],
        }
        fake_lib = _make_fake_57_lib()
        fake_lib._qf_engine_version = (0, 0, 28)

        def _non_overlapping_stitch(ptr):
            p = ptr.contents
            nf, fh, fw, ch, cw = int(p.num_frames), int(p.frame_height), int(p.frame_width), int(p.canvas_height), int(p.canvas_width)
            ref_a = np.ctypeslib.as_array((ctypes.c_float * (nf * ch * cw * 3)).from_address(int(p.refined_crops))).reshape(nf, ch, cw, 3)
            out_a = np.ctypeslib.as_array((ctypes.c_float * (nf * fh * fw * 3)).from_address(int(p.out_frames))).reshape(nf, fh, fw, 3)
            bx0 = float(ctypes.cast(p.crop_boxes, ctypes.POINTER(ctypes.c_float))[0])
            c0 = max(0, min(fw - 8, int(bx0)))
            out_a[:, 4:8, c0 : c0 + 4, :] = ref_a[:, :4, :4, :]
            return 0

        fake_lib.qf_enhance_stitch_regions = _non_overlapping_stitch
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        rank_seen = []

        def _det_sample(wm, lat, pc, nc, **kw):
            import time

            time.sleep(0.015)
            rank_seen.append((getattr(wm, "_qf_rank_pin", None), int(kw["seed"])))
            g = torch.Generator(device="cpu").manual_seed(int(kw["seed"]) % (2**31))
            return 0.2 + 0.6 * torch.rand(lat.shape, generator=g, dtype=lat.dtype)

        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=_det_sample),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
        ):
            with mock.patch.dict(os.environ, {"QF_ENHANCE_DISABLE_MULTIGPU": "1"}):
                (out_1gpu,) = node.refine(vid3, trk3, wan_mp, _QfVae(), pos, steps=2, denoise=0.35, seed=77, identity_anchor=False, adaptive_denoise=False)
            rank_seen.clear()
            (out_2gpu,) = node.refine(vid3, trk3, wan_mp, _QfVae(), pos, steps=2, denoise=0.35, seed=77, identity_anchor=False, adaptive_denoise=False)
        self.assertEqual(float((out_1gpu - out_2gpu).abs().max().item()), 0.0, "1-GPU vs 2-GPU must have zero parity diff")
        self.assertEqual({r for r, _s in rank_seen}, {0, 1}, "Both rank 0 and rank 1 workers must process tracks")
        self.assertEqual(len(rank_seen), 3)

    # U35
    def test_multigpu_layer_b_routing_and_layer_c_bypass(self):
        fake_lib = _make_fake_57_lib()
        fake_lib._qf_engine_version = (0, 0, 28)
        node = refine_mod.QuantFuncRegionRefine()
        vid = torch.full((2, 256, 256, 3), 0.4, dtype=torch.float32)
        trk1 = _make_sample_track(num_frames=2, src_w=256, src_h=256, num_tracks=1)
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, 1, int(x.shape[1]) // 8, int(x.shape[2]) // 8), dtype=torch.float32),
            decode=lambda z: torch.full((2, int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3), 0.5, dtype=torch.float32),
        )

        # (a) Layer C world==1: zero ThreadPoolExecutor calls, no parallel_rank_pin
        mp_1gpu = _FakeModelPatcher(type("QFWanModel", (), {
            "_TAG": "WAN",
            "_qf": SimpleNamespace(lib=fake_lib),
            "residency_opts": lambda self: {"residency": "resident"},
        })())
        seen_models = []
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "ThreadPoolExecutor", side_effect=AssertionError("world==1 must skip ThreadPoolExecutor")),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: (seen_models.append(getattr(wm, "_qf_rank_pin", None)) or lat)),
        ):
            node.refine(vid, trk1, mp_1gpu, wan_vae, pos, steps=2, denoise=0.35, identity_anchor=False)
        self.assertEqual(seen_models, [None])

        # (b) StageSplit strategy: supports_rank_local == False -> Layer B even with >=2 tracks
        mp_stage = _FakeModelPatcher(type("QFWanModel", (), {
            "_TAG": "WAN", "_qf": SimpleNamespace(lib=fake_lib), "parallel_devices": [0, 1], "parallel_strategy": "stage_split",
        })())
        self.assertFalse(refine_mod.Wan22RefineAdapter().supports_rank_local(mp_stage))

        # (c) M==1, S < 4096, cfg==1.0 on 2-GPU UlyssesSp -> Layer B short-circuits to rank_pin=0 (0 ThreadPoolExecutor)
        mp_2gpu = _FakeModelPatcher(type("QFWanModel", (), {
            "_TAG": "WAN", "_qf": SimpleNamespace(lib=fake_lib), "parallel_devices": [0, 1], "parallel_strategy": "ulysses_sp",
        })())
        seen_models.clear()
        fake_lib._state["upscale_plan_calls"].clear()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "ThreadPoolExecutor", side_effect=AssertionError("M==1 S<4096 must bypass ThreadPoolExecutor")),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: (seen_models.append(getattr(wm, "_qf_rank_pin", None)) or lat)),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
        ):
            node.refine(vid, trk1, mp_2gpu, wan_vae, pos, steps=2, denoise=0.35, cfg=1.0, canvas_size=256, identity_anchor=False, adaptive_denoise=False)
        self.assertEqual(seen_models, [0], "Single-track S<4096 on 2-GPU must pin rank 0")
        self.assertEqual(fake_lib._state["upscale_plan_calls"], [], "M==1 S<4096 shortcircuit must not probe multi-GPU gate")

        # (d) M==1, S >= 4096 (1024px 8x VAE -> 64*64*1 = 4096 tokens) stays on collective work_model
        vid_hi = torch.full((2, 1024, 1024, 3), 0.4, dtype=torch.float32)
        trk_hi = _make_sample_track(num_frames=2, src_w=1024, src_h=1024, num_tracks=1)
        seen_models.clear()
        fake_lib._state["upscale_plan_calls"].clear()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: (seen_models.append(getattr(wm, "_qf_rank_pin", None)) or lat)),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
        ):
            node.refine(vid_hi, trk_hi, mp_2gpu, wan_vae, pos, steps=2, denoise=0.35, cfg=1.0, canvas_size=1024, identity_anchor=False, adaptive_denoise=False)
        self.assertEqual(seen_models, [None], "M==1 S>=4096 must stay on collective UlyssesSp Layer B")
        self.assertEqual(len(fake_lib._state["upscale_plan_calls"]), 1)
        self.assertEqual(fake_lib._state["upscale_plan_calls"][0]["world_size"], 2)

    # U36
    def test_multigpu_hetero_sm_pool_mismatch_cancel_drain_and_oom_fallback(self):
        fake_lib = _make_fake_57_lib()
        fake_lib._qf_engine_version = (0, 0, 28)
        node = refine_mod.QuantFuncRegionRefine()
        vid = torch.full((2, 256, 512, 3), 0.4, dtype=torch.float32)
        trk2 = _make_sample_track(num_frames=2, src_w=512, src_h=256, num_tracks=2)
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, 1, int(x.shape[1]) // 8, int(x.shape[2]) // 8), dtype=torch.float32),
            decode=lambda z: torch.full((2, int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3), 0.5, dtype=torch.float32),
        )
        mp_2gpu = _FakeModelPatcher(type("QFWanModel", (), {
            "_TAG": "WAN", "_qf": SimpleNamespace(lib=fake_lib), "parallel_devices": [0, 1], "parallel_strategy": "ulysses_sp",
        })())

        # (a) Heterogeneous SM refusal even when parallel_config=None (model metadata path!)
        hetero_inv = (
            multigpu_mod.GpuInfo(index=0, name="RTX 4090", sm=89, total_vram_bytes=24 << 30),
            multigpu_mod.GpuInfo(index=1, name="RTX 3090", sm=86, total_vram_bytes=24 << 30),
        )
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            mock.patch.object(multigpu_mod, "probe_gpu_inventory", return_value=hetero_inv),
        ):
            with self.assertRaisesRegex(RuntimeError, "heterogeneous"):
                node.refine(vid, trk2, mp_2gpu, wan_vae, pos, identity_anchor=False)

        # (b) Mismatched device pools ([0, 1] vs [0, 2] or [2, 3]) refuse duplicate weight load
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(multigpu_mod, "_default_device_count", return_value=4),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
        ):
            for bad_devs in ([0, 2], [2, 3]):
                bad_pc = {"devices": bad_devs, "strategy": "ulysses_sp"}
                with self.assertRaisesRegex(RuntimeError, "conflict"):
                    node.refine(vid, trk2, mp_2gpu, wan_vae, pos, parallel_config=bad_pc, identity_anchor=False)

        # (c) & (d) Cancel stream drain (< 500 ms) + Secondary Rank OOM drain -> streamSync BEFORE empty_cache/end_session -> Rank 0 takeover
        import contextlib
        import time

        events = []

        class _TrackedLib:
            _qf_engine_version = (0, 0, 28)

            def __getattr__(self, name):
                return getattr(fake_lib, name)

            def qf_sync_device(self, did):
                events.append(("sync", int(did)))

        tracked_lib = _TrackedLib()

        def _make_oom_mp():
            fqf = SimpleNamespace(
                lib=tracked_lib, xfm=object(), spec=SimpleNamespace(), kind="WAN",
                end_session_for_rank=lambda r, s=None: events.append(("end_session", int(r))),
            )
            mp = _FakeModelPatcher(type("QFWanModel", (), {
                "_TAG": "WAN", "_qf": fqf, "parallel_devices": [0, 1], "parallel_strategy": "ulysses_sp",
            })())
            return mp

        # Simulate cancel mid-flight
        t0 = time.monotonic()
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=tracked_lib),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
            mock.patch.object(refine_mod, "_processing_interrupted", side_effect=[False, True, True, True, True]),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            with self.assertRaises(InterruptedError):
                node.refine(vid, trk2, _make_oom_mp(), wan_vae, pos, steps=2, denoise=0.35, identity_anchor=False, adaptive_denoise=False)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertTrue(any(ev[0] == "sync" for ev in events), "Cancel must drain CUDA streams via streamSync")

        # Secondary rank 1 OOM: must execute sync BEFORE empty_cache & Rank 0 completes all tracks!
        events.clear()
        oom_mp = _make_oom_mp()
        # Attach fake open session so end_session records in finally
        oom_once = [False]

        def _rank1_oom(wm, lat, pc, nc, **kw):
            r = getattr(wm, "_qf_rank_pin", None)
            inner_m = refine_mod._inner_model(wm)
            if inner_m is not None and getattr(inner_m, "_qf", None) is not None:
                inner_m._qf.current_session = object()
            if r == 1 and not oom_once[0]:
                oom_once[0] = True
                raise RuntimeError("CUDA out of memory")
            return lat

        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=tracked_lib),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device", side_effect=lambda _d: contextlib.nullcontext()),
            mock.patch.object(torch.cuda, "synchronize", side_effect=lambda d=0: events.append(("sync", int(d)))),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: events.append(("empty_cache", -1))),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=_rank1_oom),
        ):
            (out_rec,) = node.refine(vid, trk2, oom_mp, wan_vae, pos, steps=2, denoise=0.35, identity_anchor=False, adaptive_denoise=False)
        self.assertEqual(tuple(out_rec.shape), (2, 256, 512, 3))
        first_sync = next((i for i, e in enumerate(events) if e[0] == "sync"), None)
        first_clear = next((i for i, e in enumerate(events) if e[0] in ("empty_cache", "end_session")), None)
        self.assertIsNotNone(first_sync)
        self.assertIsNotNone(first_clear)
        self.assertLess(first_sync, first_clear, "stream_sync_before_free == True: sync must precede cache clear/free")

    def test_sahi_auto_skips_primary_face_frames_but_always_and_low_min_px_scan_all(self):
        det_node = detect_mod.QuantFuncFaceDetect()
        fake_lib = _make_fake_57_lib()
        fake_lib._qf_engine_version = (0, 0, 28)
        vid = torch.full((4, 1080, 1920, 3), 0.4, dtype=torch.float32)
        # Frames 0 and 2 have a >= 48px primary face (2/4 = 0.50 <= 0.75 -> SAHI runs), frames 1 and 3 do not.
        p1_mixed = [
            {"x0": 300.0, "y0": 200.0, "x1": 420.0, "y1": 320.0, "confidence": 0.95, "frame_index": 0, "kpts": None},
            {"x0": 300.0, "y0": 200.0, "x1": 420.0, "y1": 320.0, "confidence": 0.95, "frame_index": 2, "kpts": None},
        ]
        fake_entry = {"backend": "onnx_scrfd", "path": "det_10g.onnx", "input_hw": (640, 640)}

        seen_indices = []
        with (
            mock.patch.object(detect_mod, "resolve_detector_path", return_value=("/mock/det_10g.onnx", ".onnx")),
            mock.patch.object(detect_mod, "_load_onnx_detector", return_value=fake_entry),
            mock.patch.object(detect_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(detect_mod, "_run_onnx_on_frames", return_value=(p1_mixed, False)),
            mock.patch.object(
                detect_mod,
                "_run_sahi_pass2",
                side_effect=lambda _e, _rgb, s_idx, _c: (seen_indices.append(list(s_idx)) or ([], False)),
            ),
        ):
            with mock.patch.dict(os.environ, {"QF_FACE_DETECT_SAHI_MODE": "auto"}):
                det_node.detect(vid, detector="det_10g.onnx", min_face_px=24, detect_stride=1, shot_cut_detect=False)
                det_node.detect(vid, detector="det_10g.onnx", min_face_px=16, detect_stride=1, shot_cut_detect=False)
            with mock.patch.dict(os.environ, {"QF_FACE_DETECT_SAHI_MODE": "always"}):
                det_node.detect(vid, detector="det_10g.onnx", min_face_px=24, detect_stride=1, shot_cut_detect=False)

        self.assertEqual(seen_indices[0], [1, 3], "auto mode must skip frames already carrying a primary face")
        self.assertEqual(seen_indices[1], [0, 1, 2, 3], "explicit min_face_px < 24 must scan all sample frames")
        self.assertEqual(seen_indices[2], [0, 1, 2, 3], "sahi_mode=always must scan all sample frames")

    def test_sahi_gpu_batch_prepare_parity_single_upload_and_96mib_cap(self):
        rng = np.random.default_rng(12345)
        vid_np = rng.uniform(0.0, 1.0, size=(3, 240, 320, 3)).astype(np.float32)
        vid_t = torch.from_numpy(vid_np.copy())

        # Uniform overlapping tiles across duplicate frames -> single batched interpolate & exact CPU parity
        uniform_specs = [
            (0, (0, 0, 200, 160)),
            (0, (120, 0, 320, 160)),
            (0, (0, 80, 200, 240)),
            (1, (0, 0, 200, 160)),
            (1, (120, 0, 320, 160)),
        ]
        for backend in ("onnx_scrfd", "onnx_yunet"):
            cpu_blob, cpu_scales = detect_mod._prepare_sahi_tile_batch_cpu(
                vid_t, uniform_specs, in_h=128, in_w=128, backend=backend
            )
            orig_interp = torch.nn.functional.interpolate
            interp_calls = []

            def _counting_interp(inp, *args, _orig=orig_interp, **kwargs):
                interp_calls.append(tuple(int(d) for d in inp.shape))
                return _orig(inp, *args, **kwargs)

            with mock.patch.object(torch.nn.functional, "interpolate", side_effect=_counting_interp):
                gpu_blob, gpu_scales = detect_mod._prepare_sahi_tile_batch_gpu(
                    vid_t, uniform_specs, in_h=128, in_w=128, backend=backend, device="cpu", torch_mod=torch
                )
            self.assertEqual(cpu_scales, gpu_scales)
            self.assertEqual(len(interp_calls), 1, f"{backend}: expected single batched interpolate call")
            self.assertEqual(interp_calls[0][0], len(uniform_specs))
            max_diff = float(np.max(np.abs(cpu_blob - gpu_blob.numpy())))
            self.assertLess(max_diff, 1e-4, f"{backend} max diff {max_diff}")

        # Numpy input with unique-frame single-upload verification and mixed-size non-contiguous tiles
        mixed_specs = [
            (0, (0, 0, 200, 160)),
            (2, (0, 0, 240, 180)),
            (0, (120, 80, 320, 240)),
        ]
        cpu_mix_t, mix_scales = detect_mod._prepare_sahi_tile_batch_cpu(
            vid_t, mixed_specs, in_h=128, in_w=128, backend="onnx_scrfd"
        )
        orig_from_np = torch.from_numpy
        upload_shapes = []

        def _counting_from_np(arr, _orig=orig_from_np):
            upload_shapes.append(tuple(int(d) for d in arr.shape))
            return _orig(arr)

        with mock.patch.object(torch, "from_numpy", side_effect=_counting_from_np):
            gpu_mix, gpu_mix_scales = detect_mod._prepare_sahi_tile_batch_gpu(
                vid_np, mixed_specs, in_h=128, in_w=128, backend="onnx_scrfd", device="cpu", torch_mod=torch
            )
        self.assertEqual(mix_scales, gpu_mix_scales)
        self.assertEqual(upload_shapes, [(2, 240, 320, 3)], "unique frames [0, 2] must upload once cleanly")
        self.assertLess(float(np.max(np.abs(cpu_mix_t - gpu_mix.numpy()))), 1e-4)

        # Fallback path when single full frame > _GPU_PREP_MAX_UPLOAD_BYTES + NaN fail-closed check
        with mock.patch.object(detect_mod, "_GPU_PREP_MAX_UPLOAD_BYTES", 64):
            gpu_cap, cap_scales = detect_mod._prepare_sahi_tile_batch_gpu(
                vid_t, mixed_specs, in_h=128, in_w=128, backend="onnx_scrfd", device="cpu", torch_mod=torch
            )
            self.assertEqual(mix_scales, cap_scales)
            self.assertLess(float(np.max(np.abs(cpu_mix_t - gpu_cap.numpy()))), 1e-4)

        bad_t = vid_t.clone()
        bad_t[0, 10, 10, 0] = float("nan")
        with self.assertRaises(ValueError):
            detect_mod._prepare_sahi_tile_batch_gpu(
                bad_t, uniform_specs, in_h=128, in_w=128, backend="onnx_scrfd", device="cpu", torch_mod=torch
            )

    def test_safe_getattr_eliminates_model_config_warnings(self):
        getattr_calls = []

        class _StrictModelConfig:
            def __init__(self):
                self.unet_config = {"head_dim": 128}
                self.sampling_settings = {"shift": 12.0}
                self.latent_format = SimpleNamespace(spacial_downscale_ratio=16, temporal_downscale_ratio=4)

            def __getattr__(self, item):
                getattr_calls.append(item)
                raise AssertionError(f"Unexpected __getattr__ fallback on ModelConfig for {item!r}")

        mc = _StrictModelConfig()
        owner = SimpleNamespace(model_config=mc, weights_path="minimax_h3_ref2v.safetensors", _qf=None)
        fake_mp = SimpleNamespace(model=owner)

        self.assertEqual(refine_mod.probe_vae_compression(SimpleNamespace(downscale_ratio=8), fake_mp), (4, 16))
        self.assertEqual(
            refine_mod.probe_vae_compression(SimpleNamespace(downscale_ratio=8, latent_dim=2), fake_mp),
            (1, 16),
        )
        self.assertEqual(refine_mod._model_head_dim(owner), 128)
        self.assertAlmostEqual(refine_mod._extract_model_sampling_shift(fake_mp), 12.0, places=5)
        self.assertFalse(refine_mod._is_minimax_h3_fl2va_trunk(fake_mp, None))
        self.assertEqual(getattr_calls, [], "ModelConfig inspection must never trigger fallback __getattr__")

    def test_redraw_shifted_sigmas_wider_smooth_mask_and_final_harmonize(self):
        # 1) High-shift flow redraw (e.g. H3 ref2va shift=12) avoids ill-conditioned tiny linear tail
        s_h3 = refine_mod._build_low_denoise_sigmas(4, 0.58, shift=12.0, mode="redraw").tolist()
        self.assertEqual(len(s_h3), 5)
        self.assertAlmostEqual(s_h3[0], 0.58, places=5)
        self.assertGreater(s_h3[1], 0.48)
        self.assertGreater(s_h3[3], 0.22)
        self.assertEqual(s_h3[-1], 0.0)
        self.assertTrue(all(s_h3[i] > s_h3[i + 1] for i in range(4)))

        # 2) Wider padded + 2-pass smoothed RePaint mask preserves cheeks/eye interior and tapers smoothly
        rmask = refine_mod._build_repaint_latent_mask(
            np.array([[0.25, 0.25, 0.5, 0.5]], dtype=np.float32), 32, 32, target_frames=2
        )
        self.assertEqual(tuple(rmask.shape), (1, 1, 2, 32, 32))
        self.assertEqual(float(rmask[0, 0, 0, 16, 16]), 1.0)
        self.assertEqual(float(rmask[0, 0, 0, 0, 0]), 0.0)
        self.assertGreater(float(rmask[0, 0, 0, 5, 16]), 0.0)
        self.assertLess(float(rmask[0, 0, 0, 5, 16]), 1.0)

        # 3) 4-step RePaint mixes outer pixels on steps 0..1 and harmonizes across final 2 steps
        fake_cutils = types.ModuleType("comfy.utils")
        fake_cutils.pack_latents = lambda parts: (parts[0], [tuple(parts[0].shape)])
        fake_cutils.unpack_latents = lambda x, _s: (x,)
        fake_csamplers = types.ModuleType("comfy.samplers")

        class _KSampler:
            def __init__(self, fn):
                self.sampler_function = fn

        fake_csamplers.KSAMPLER = _KSampler
        fake_comfy = types.ModuleType("comfy")
        fake_comfy.utils = fake_cutils
        fake_comfy.samplers = fake_csamplers

        class _FlowMS:
            shift = 12.0

            def noise_scaling(self, sig, noise, lat0, max_denoise=False):
                return sig * noise + (1.0 - sig) * lat0

        x_src = torch.full((1, 4, 2, 4, 4), 2.0, dtype=torch.float32)
        x_noise = torch.full_like(x_src, -1.0)
        seen_outer = []

        class _TraceModel:
            def __init__(self):
                self.inner_model = SimpleNamespace(latent_shapes=None, model_sampling=_FlowMS())
                self.latent_image = x_src.clone()
                self.noise = x_noise.clone()

            def __call__(self, x_cur, _sig, **_kw):
                seen_outer.append(float(x_cur[0, 0, 0, 0, 0].item()))
                return torch.full_like(x_cur, 1.0)

        m_box = torch.zeros((1, 1, 2, 4, 4), dtype=torch.float32)
        m_box[:, :, :, 1:3, 1:3] = 1.0
        with mock.patch.dict(
            sys.modules,
            {"comfy": fake_comfy, "comfy.utils": fake_cutils, "comfy.samplers": fake_csamplers},
        ):
            ks = refine_mod._make_repaint_euler_sampler(m_box, _FlowMS())
            sig4 = torch.tensor(s_h3, dtype=torch.float32)
            ks.sampler_function(_TraceModel(), x_src.clone(), sig4)

            exp_step1_known = float(sig4[1].item()) * (-1.0) + (1.0 - float(sig4[1].item())) * 2.0
            exp_step2_known = float(sig4[2].item()) * (-1.0) + (1.0 - float(sig4[2].item())) * 2.0
            exp_step3_known = float(sig4[3].item()) * (-1.0) + (1.0 - float(sig4[3].item())) * 2.0
            self.assertAlmostEqual(seen_outer[1], exp_step1_known, places=4)
            self.assertAlmostEqual(seen_outer[2], exp_step2_known, places=4)
            self.assertNotAlmostEqual(seen_outer[3], exp_step3_known, places=2)

            # 2-step schedule ending at 0.0 skips latent RePaint (avoids single-step unharmonized 16x16 edge seams)
            seen_outer.clear()
            sig2_end0 = torch.tensor([0.58, 0.26, 0.0], dtype=torch.float32)
            ks.sampler_function(_TraceModel(), x_src.clone(), sig2_end0)
            exp_2_known = float(sig2_end0[1].item()) * (-1.0) + (1.0 - float(sig2_end0[1].item())) * 2.0
            self.assertNotAlmostEqual(seen_outer[1], exp_2_known, places=2)

    def test_explicit_redraw_never_skipped_under_adaptive_denoise_while_auto_still_skips(self):
        fake_lib = _make_fake_57_lib()
        node = refine_mod.QuantFuncRegionRefine()
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_mp = _FakeModelPatcher(type("QFWanModel", (), {"_TAG": "WAN"})())
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones(
                (1, 16, max(1, (int(x.shape[0]) - 1) // 4 + 1), int(x.shape[1]) // 8, int(x.shape[2]) // 8),
                dtype=torch.float32,
            ),
            decode=lambda z: torch.full(
                (max(1, (int(z.shape[2]) - 1) * 4 + 1), int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3),
                0.78,
                dtype=torch.float32,
            ),
        )
        yy, xx = np.mgrid[0:128, 0:128]
        crisp_patch = np.repeat((((yy // 2 + xx // 2) % 2).astype(np.float32) * 0.6 + 0.3)[..., None], 3, axis=-1)
        vid_crisp = np.full((4, 256, 256, 3), 0.15, dtype=np.float32)
        vid_crisp[:, 64:192, 64:192, :] = crisp_patch[None, ...]
        vid_t = torch.from_numpy(vid_crisp)
        track_crisp = {
            "schema_version": 1,
            "kind": "face",
            "num_frames": 4,
            "src_size": (256, 256),
            "num_tracks": 1,
            "crop_boxes": np.tile(np.array([[0.0, 0.0, 256.0, 256.0]], np.float32), (1, 4, 1)),
            "region_rects_norm": np.tile(np.array([[0.25, 0.25, 0.5, 0.5]], np.float32), (1, 4, 1)),
            "frame_weights": np.ones((1, 4), dtype=np.float32),
            "roll_angles": np.zeros((1, 4), dtype=np.float32),
            "track_areas": [16384.0],
        }

        euler_calls = []

        def _rec_sample(wm, lat, pc, nc, **kw):
            euler_calls.append(dict(kw))
            return lat

        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=40 * 1024**3),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=_rec_sample),
        ):
            (out_auto,) = node.refine(
                vid_t,
                track_crisp,
                wan_mp,
                wan_vae,
                pos,
                steps=2,
                denoise=0.55,
                de_shine=0.0,
                adaptive_denoise=True,
                refine_mode="auto",
                canvas_size=256,
                identity_anchor=False,
            )
            self.assertEqual(len(euler_calls), 0, "refine_mode='auto' must still skip crisp close-up faces")
            self.assertEqual(float((out_auto - vid_t).abs().max().item()), 0.0)

            fake_lib._state["stitch_calls"].clear()
            (out_redraw,) = node.refine(
                vid_t,
                track_crisp,
                wan_mp,
                wan_vae,
                pos,
                steps=2,
                denoise=0.55,
                de_shine=0.0,
                adaptive_denoise=True,
                refine_mode="redraw",
                canvas_size=256,
                identity_anchor=False,
            )
        self.assertEqual(len(euler_calls), 1, "Explicit refine_mode='redraw' must NOT skip when adaptive_denoise=True")
        self.assertGreaterEqual(int(euler_calls[0]["steps"]), 4)
        self.assertGreaterEqual(float(euler_calls[0]["denoise"]), 0.58)
        self.assertEqual(euler_calls[0]["refine_mode"], "redraw")
        self.assertEqual(len(fake_lib._state["stitch_calls"]), 1)
        self.assertAlmostEqual(float(min(fake_lib._state["stitch_calls"][0]["frame_weights"])), 1.0, places=4)
        self.assertGreater(float((out_redraw - vid_t).abs().max().item()), 0.15)

    def test_turnaround_sheet_filters_small_subviews_and_preserves_group_photo(self):
        # 1) Turnaround sheet (1 large 200x200 headshot + 3 small 60x60 full-body subviews = 0.09*max_area)
        sheet = np.full((1, 480, 560, 3), 0.35, dtype=np.float32)
        sheet[0, 20:220, 20:220, :] = np.array([0.8, 0.4, 0.3], dtype=np.float32)
        sub_boxes = [
            (20.0, 20.0, 220.0, 220.0),
            (260.0, 40.0, 320.0, 100.0),
            (340.0, 40.0, 400.0, 100.0),
            (420.0, 40.0, 480.0, 100.0),
        ]

        def _det_sheet(_arr, detector_name=None):
            return [
                [
                    {
                        "crop": sheet[0, int(y0) : int(y1), int(x0) : int(x1)].copy(),
                        "box": (x0, y0, x1, y1),
                        "kpts": None,
                        "confidence": 0.95,
                    }
                    for (x0, y0, x1, y1) in sub_boxes
                ]
            ]

        cands_sheet = face_id_mod.extract_reference_candidates(
            sheet, canvas_h=64, canvas_w=64, detect_fn=_det_sheet
        )
        self.assertEqual(len(cands_sheet), 1, "Turnaround small subviews (<0.35*max_area) must be filtered out")
        self.assertAlmostEqual(cands_sheet[0]["area"], 40000.0, places=1)
        self.assertEqual(len(face_id_mod.cluster_prototype_banks(cands_sheet)), 1)

        # 2) Two-person group photo (100x100 & 85x85 -> 0.7225 >= 0.35) preserves both banks
        grp = np.full((1, 240, 400, 3), 0.35, dtype=np.float32)
        grp[0, 30:130, 30:130, :] = np.array([0.85, 0.25, 0.25], dtype=np.float32)
        grp[0, 40:125, 220:305, :] = np.array([0.25, 0.25, 0.85], dtype=np.float32)
        grp_boxes = [(30.0, 30.0, 130.0, 130.0), (220.0, 40.0, 305.0, 125.0)]

        def _det_grp(_arr, detector_name=None):
            return [
                [
                    {
                        "crop": grp[0, int(y0) : int(y1), int(x0) : int(x1)].copy(),
                        "box": (x0, y0, x1, y1),
                        "kpts": None,
                        "confidence": 0.95,
                    }
                    for (x0, y0, x1, y1) in grp_boxes
                ]
            ]

        cands_grp = face_id_mod.extract_reference_candidates(
            grp, canvas_h=64, canvas_w=64, detect_fn=_det_grp
        )
        self.assertEqual(len(cands_grp), 2)
        self.assertEqual(len(face_id_mod.cluster_prototype_banks(cands_grp)), 2)

    def test_face_detect_rejects_extreme_aspect_and_sahi_tile_filling_hallucinations(self):
        # 1) _validate_and_pack_dets rejects >3:1 extreme elongated false boxes
        packed = detect_mod._validate_and_pack_dets(
            np.array([[100.0, 100.0, 220.0, 220.0], [50.0, 50.0, 350.0, 110.0]], dtype=np.float32),
            np.array([0.85, 0.95], dtype=np.float32),
            None,
            frame_index=0,
            conf_thresh=0.5,
        )
        self.assertEqual(len(packed), 1)
        self.assertAlmostEqual(packed[0]["x0"], 100.0, places=3)

        # 2) _run_sahi_pass2 rejects >=0.80 tile-filling spurious boxes (e.g. 650.5px architectural edge)
        vid_hd = np.zeros((1, 1088, 1920, 3), dtype=np.float32)

        class _StubSess:
            def run(self, *_a, **_kw):
                return [None]

        entry = {
            "kind": "scrfd",
            "backend": "onnx_scrfd",
            "session": _StubSess(),
            "input_name": "input.1",
            "input_shape": [1, 3, 640, 640],
            "using_cuda": False,
            "output_names": ["s", "b", "k"],
            "dynamic_batch_ok": False,
        }
        decode_calls = [0]

        def _mock_decode(*_a, **_kw):
            idx = decode_calls[0]
            decode_calls[0] += 1
            if idx == 0:
                return [
                    {"x0": 0.0, "y0": 0.0, "x1": 650.5, "y1": 650.5, "confidence": 0.92, "frame_index": 0, "kpts": None},
                    {"x0": 200.0, "y0": 200.0, "x1": 236.0, "y1": 236.0, "confidence": 0.88, "frame_index": 0, "kpts": None},
                ]
            return []

        with (
            mock.patch.object(
                detect_mod,
                "_prepare_sahi_tile_batch_cpu",
                return_value=(np.zeros((1, 3, 640, 640), dtype=np.float32), [1.0]),
            ),
            mock.patch.object(detect_mod, "_decode_onnx_single_frame", side_effect=_mock_decode),
        ):
            sahi_dets, _ = detect_mod._run_sahi_pass2(entry, vid_hd, [0], 0.35)
        self.assertEqual(len(sahi_dets), 1)
        self.assertAlmostEqual(sahi_dets[0]["x1"] - sahi_dets[0]["x0"], 36.0, places=2)

    # U17
    def test_v028_perf_and_guards(self):
        self.assertEqual(refine_mod._refine_v2_policy().redraw_steps_floor, 4)

        refine_mod._NATIVE_ENHANCE_DEV_FLAGS_CACHE.clear()
        try:
            # 1) id(lib)-isolated dev flag probe, CUDA zero-copy passthrough, ENH_CR_FLG/ENH_ST_FLG fallback, & 6GB guard
            vid = torch.full((4, 96, 128, 3), 0.20, dtype=torch.float32)
            trk = _make_sample_track(num_frames=4, src_w=128, src_h=96, with_rolls=True)
            trk["crop_boxes"][0, :, :] = [16.0, 12.0, 24.0, 24.0]
            trk["region_rects_norm"][0, :, :] = [0.25, 0.25, 0.50, 0.50]

            wan_mp = _FakeModelPatcher(type("QFWanModel", (), {"_TAG": "WAN"})())
            wan_vae = SimpleNamespace(
                downscale_index_formula=(4, 8, 8),
                encode=lambda x: torch.ones((1, 16, 1, max(1, int(x.shape[1]) // 8), max(1, int(x.shape[2]) // 8)), dtype=torch.float32),
                decode=lambda z: torch.full((int(z.shape[2]) * 4, int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3), 0.75, dtype=torch.float32),
            )
            pos_c = [[torch.zeros(1, 2, 4), {}]]
            ref_node = refine_mod.QuantFuncRegionRefine()

            def _make_fl_passthrough():
                def _fl(ptr):
                    p = ptr.contents
                    ref_arr = np.ctypeslib.as_array(
                        (ctypes.c_float * (int(p.refined_crops_bytes) // 4)).from_address(int(p.refined_crops))
                    )
                    out_arr = np.ctypeslib.as_array(
                        (ctypes.c_float * (int(p.out_crops_capacity) // 4)).from_address(int(p.out_crops))
                    )
                    np.copyto(out_arr, ref_arr)
                    return 0

                return _fl

            # 1a. Pre-Pack-A lib1 rejecting Crop dev flags with ENH_CR_FLG -> falls back cleanly & caches id(lib1)=False
            lib1 = _make_fake_57_lib()
            lib1._qf_engine_version = (0, 0, 28)
            lib1._qf_test_allow_cuda_flow_lock = True
            lib1_err = [b""]
            lib1.qf_last_error = lambda: lib1_err[0]
            lib1_crop_calls = []
            orig1_crop = lib1.qf_enhance_crop_regions

            def _lib1_crop(ptr):
                p = ptr.contents
                opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
                lib1_crop_calls.append((int(p.flags), opts))
                if (int(p.flags) & ((1 << 8) | (1 << 9))) or "device_id" in opts:
                    lib1_err[0] = b"QF:ENH_CR_FLG: cropRegionTrack: unknown flag bit"
                    return 1
                lib1_err[0] = b""
                return orig1_crop(ptr)

            lib1.qf_enhance_crop_regions = _lib1_crop
            lib1.qf_enhance_flow_lock = _make_fl_passthrough()

            # 1b. Pack-A lib2 supporting CUDA dev pointers across Crop (#59) -> FlowLock (#83) -> Stitch (#60)
            lib2 = _make_fake_57_lib()
            lib2._qf_engine_version = (0, 0, 28)
            lib2._qf_test_allow_cuda_flow_lock = True
            lib2_crop_recs = []
            lib2_fl_recs = []
            lib2_stitch_recs = []
            orig2_crop = lib2.qf_enhance_crop_regions
            orig2_stitch = lib2.qf_enhance_stitch_regions
            fl2_impl = _make_fl_passthrough()

            def _lib2_crop(ptr):
                p = ptr.contents
                opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
                lib2_crop_recs.append({
                    "flags": int(p.flags),
                    "opts": opts,
                    "src_frames": int(p.src_frames),
                    "out_crops": int(p.out_crops),
                })
                return orig2_crop(ptr)

            def _lib2_fl(ptr):
                p = ptr.contents
                lib2_fl_recs.append({
                    "flags": int(p.flags),
                    "device_id": int(p.device_id),
                    "src_crops": int(p.src_crops),
                    "refined_crops": int(p.refined_crops),
                    "out_crops": int(p.out_crops),
                })
                return fl2_impl(ptr)

            def _lib2_stitch(ptr):
                p = ptr.contents
                opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
                lib2_stitch_recs.append({
                    "flags": int(p.flags),
                    "opts": opts,
                    "base_frames": int(p.base_frames),
                    "refined_crops": int(p.refined_crops),
                    "out_frames": int(p.out_frames),
                })
                return orig2_stitch(ptr)

            lib2.qf_enhance_crop_regions = _lib2_crop
            lib2.qf_enhance_flow_lock = _lib2_fl
            lib2.qf_enhance_stitch_regions = _lib2_stitch

            # 1c. Partial lib3 accepting Crop dev flags but rejecting Stitch dev flags with ENH_ST_FLG
            lib3 = _make_fake_57_lib()
            lib3._qf_engine_version = (0, 0, 28)
            lib3._qf_test_allow_cuda_flow_lock = True
            lib3_err = [b""]
            lib3.qf_last_error = lambda: lib3_err[0]
            lib3_stitch_calls = []
            orig3_stitch = lib3.qf_enhance_stitch_regions

            def _lib3_stitch(ptr):
                p = ptr.contents
                opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
                lib3_stitch_calls.append((int(p.flags), opts))
                if (int(p.flags) & ((1 << 8) | (1 << 9) | (1 << 10))) or "device_id" in opts:
                    lib3_err[0] = b"QF:ENH_ST_FLG: stitchRegionTrack: unknown flag bit"
                    return 1
                lib3_err[0] = b""
                return orig3_stitch(ptr)

            lib3.qf_enhance_flow_lock = _make_fl_passthrough()
            lib3.qf_enhance_stitch_regions = _lib3_stitch

            with (
                mock.patch.object(refine_mod, "_is_cuda_tensor", side_effect=lambda v: isinstance(v, torch.Tensor)),
                mock.patch.object(refine_mod, "_tensor_cuda_device_id", return_value=0),
                mock.patch.object(refine_mod, "_has_cuda_device", return_value=True),
                mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=24 * 1024**3),
                mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            ):
                with mock.patch.object(refine_mod, "_require_enhance_lib", return_value=lib1):
                    (out1,) = ref_node.refine(vid, trk, wan_mp, wan_vae, pos_c, steps=2, denoise=0.30, identity_anchor=False)
                self.assertIs(refine_mod._NATIVE_ENHANCE_DEV_FLAGS_CACHE.get(id(lib1)), False)
                self.assertEqual(len(lib1_crop_calls), 2)
                self.assertEqual(lib1_crop_calls[0][0] & ((1 << 8) | (1 << 9)), (1 << 8) | (1 << 9))
                self.assertEqual(lib1_crop_calls[1][0] & ((1 << 8) | (1 << 9)), 0)
                self.assertNotIn("device_id", lib1_crop_calls[1][1])
                self.assertGreater(float((out1[:, 4:8, 4:8, :] - 0.20).abs().max()), 0.2)

                # Different mock lib2 in same process must NOT inherit id(lib1) == False
                with mock.patch.object(refine_mod, "_require_enhance_lib", return_value=lib2):
                    (out2,) = ref_node.refine(vid, trk, wan_mp, wan_vae, pos_c, steps=2, denoise=0.30, identity_anchor=False)
                self.assertIs(refine_mod._NATIVE_ENHANCE_DEV_FLAGS_CACHE.get(id(lib1)), False)
                self.assertIs(refine_mod._NATIVE_ENHANCE_DEV_FLAGS_CACHE.get(id(lib2)), True)
                self.assertEqual(len(lib2_crop_recs), 1)
                self.assertEqual(lib2_crop_recs[0]["flags"] & ((1 << 8) | (1 << 9)), (1 << 8) | (1 << 9))
                self.assertEqual(lib2_crop_recs[0]["opts"].get("device_id"), 0)
                self.assertEqual(lib2_crop_recs[0]["src_frames"], vid.data_ptr())
                self.assertEqual(len(lib2_fl_recs), 1)
                self.assertEqual(lib2_fl_recs[0]["device_id"], 0)
                self.assertEqual(lib2_fl_recs[0]["flags"] & ((1 << 2) | (1 << 3) | (1 << 4)), 0)
                self.assertNotEqual(lib2_fl_recs[0]["flags"] & (1 << 5), 0)
                self.assertEqual(lib2_fl_recs[0]["src_crops"], lib2_crop_recs[0]["out_crops"])
                self.assertEqual(len(lib2_stitch_recs), 1)
                self.assertEqual(lib2_stitch_recs[0]["flags"] & ((1 << 8) | (1 << 9) | (1 << 10)), (1 << 8) | (1 << 9) | (1 << 10))
                self.assertEqual(lib2_stitch_recs[0]["opts"].get("device_id"), 0)
                self.assertEqual(lib2_stitch_recs[0]["base_frames"], lib2_stitch_recs[0]["out_frames"])
                self.assertGreater(float((out2[:, 4:8, 4:8, :] - 0.20).abs().max()), 0.2)

                # Lib3 rejects Stitch dev flags -> retries Host stitch in-place back into tensor & caches False
                with mock.patch.object(refine_mod, "_require_enhance_lib", return_value=lib3):
                    (out3,) = ref_node.refine(vid, trk, wan_mp, wan_vae, pos_c, steps=2, denoise=0.30, identity_anchor=False)
                self.assertIs(refine_mod._NATIVE_ENHANCE_DEV_FLAGS_CACHE.get(id(lib3)), False)
                self.assertEqual(len(lib3_stitch_calls), 2)
                self.assertEqual(lib3_stitch_calls[1][0] & ((1 << 8) | (1 << 9) | (1 << 10)), 0)
                self.assertNotIn("device_id", lib3_stitch_calls[1][1])
                self.assertGreater(float((out3[:, 4:8, 4:8, :] - 0.20).abs().max()), 0.2)

                # 6 GB tight VRAM headroom forces Host staging even when lib2 supports dev flags
                lib2_crop_recs.clear()
                lib2_stitch_recs.clear()
                with (
                    mock.patch.object(refine_mod, "_query_free_vram_bytes", return_value=64 * 1024**2),
                    mock.patch.object(refine_mod, "_require_enhance_lib", return_value=lib2),
                ):
                    ref_node.refine(vid, trk, wan_mp, wan_vae, pos_c, steps=2, denoise=0.30, identity_anchor=False)
                self.assertEqual(lib2_crop_recs[-1]["flags"] & ((1 << 8) | (1 << 9)), 0)
                self.assertEqual(lib2_stitch_recs[-1]["flags"] & ((1 << 8) | (1 << 9) | (1 << 10)), 0)

                # Unrelated engine error must NOT be swallowed as unsupported-flag fallback
                bad_lib = _make_fake_57_lib()
                bad_lib.qf_last_error = lambda: b"QF:ENOMEM_UNEXPECTED: out of memory"
                bad_lib.qf_enhance_crop_regions = lambda _ptr: 1
                with mock.patch.object(refine_mod, "_require_enhance_lib", return_value=bad_lib):
                    with self.assertRaises(RuntimeError) as err_ctx:
                        ref_node.refine(vid, trk, wan_mp, wan_vae, pos_c, steps=2, denoise=0.30, identity_anchor=False)
                self.assertIn("ENOMEM_UNEXPECTED", str(err_ctx.exception))

            # 2) strip_refs=True pure-text cross_attn replacement & preservation on strip_refs=False / tagless neg
            h3_vid_mp = _FakeModelPatcher(type("QFH3Model", (), {"_TAG": "H3", "weights_path": "minimax_h3_ref2v.safetensors"})())
            dirty_pos_t = torch.full((1, 10, 8), -9.0, dtype=torch.float32)
            dirty_neg_t = torch.full((1, 6, 8), -7.0, dtype=torch.float32)
            clean_pos_t = torch.full((1, 4, 8), 3.0, dtype=torch.float32)
            clean_neg_t = torch.full((1, 2, 8), 1.5, dtype=torch.float32)
            orig_neg_tagless_t = torch.full((1, 3, 8), 0.25, dtype=torch.float32)
            scene_ref = {"kind": "image", "latent": torch.ones(1, 24, 1, 4, 4)}
            pos_vlm = [[dirty_pos_t, {
                "minimax_refs": [scene_ref],
                "minimax_token_tags": torch.ones(1, 10, dtype=torch.int64),
                "custom_keep": "preserved",
            }]]
            neg_vlm = [[dirty_neg_t, {"minimax_token_tags": torch.ones(1, 6, dtype=torch.int64)}]]
            neg_tagless = [[orig_neg_tagless_t, {}]]

            p_s, n_s = refine_mod._adapt_minimax_h3_conds(
                h3_vid_mp,
                pos_vlm,
                neg_vlm,
                strip_refs=True,
                clean_text_pos_override=[[clean_pos_t, {"pooled_output": torch.ones(1, 8)}]],
                clean_text_neg_override=[[clean_neg_t, {}]],
            )
            self.assertTrue(torch.equal(p_s[0][0], clean_pos_t))
            self.assertTrue(torch.equal(n_s[0][0], clean_neg_t))
            self.assertEqual(p_s[0][1].get("custom_keep"), "preserved")
            self.assertNotIn("minimax_refs", p_s[0][1])
            self.assertNotIn("minimax_token_tags", p_s[0][1])

            p_tl, n_tl = refine_mod._adapt_minimax_h3_conds(
                h3_vid_mp,
                pos_vlm,
                neg_tagless,
                strip_refs=True,
                clean_text_pos_override=[[clean_pos_t, {}]],
                clean_text_neg_override=[[clean_neg_t, {}]],
            )
            self.assertTrue(torch.equal(p_tl[0][0], clean_pos_t))
            self.assertIs(n_tl[0][0], orig_neg_tagless_t)

            p_keep, n_keep = refine_mod._adapt_minimax_h3_conds(
                h3_vid_mp,
                pos_vlm,
                neg_vlm,
                strip_refs=False,
                clean_text_pos_override=[[clean_pos_t, {}]],
                clean_text_neg_override=[[clean_neg_t, {}]],
            )
            self.assertIs(p_keep[0][0], dirty_pos_t)
            self.assertIs(n_keep[0][0], dirty_neg_t)

            # End-to-end refine() lazy clean-text CLIP encode runs ONCE & replaces VLM tokens when strip_refs=True
            clean_clip_calls = []

            class _FakeCleanTextClip:
                def tokenize(self, text, minimax_ref_items=None):
                    clean_clip_calls.append((text, minimax_ref_items is not None))
                    return {"text": text}

                def encode_from_tokens_scheduled(self, toks):
                    t = clean_pos_t if toks["text"] else clean_neg_t
                    return [[t, {}]]

            seen_conds = []
            h3_vae = SimpleNamespace(
                downscale_index_formula=(4, 16, 16),
                encode=lambda x: torch.ones((1, 24, max(1, 1 + (int(x.shape[0]) - 1) // 4), max(1, int(x.shape[1]) // 16), max(1, int(x.shape[2]) // 16)), dtype=torch.float32),
                decode=lambda z: torch.full((5, int(z.shape[3]) * 16, int(z.shape[4]) * 16, 3), 0.5, dtype=torch.float32),
            )
            unmatched_ref = torch.full((1, 64, 64, 3), 0.1, dtype=torch.float32)
            fake_id_res = {"matches": {(0, 0): {"matched_external": False, "single_ref_reuse": False, "anchor_crop": None, "bank_id": None}}, "stats": {"num_banks": 1}}
            h3_lib = _make_fake_57_lib()
            with (
                mock.patch.object(refine_mod, "_require_enhance_lib", return_value=h3_lib),
                mock.patch.object(face_id_mod, "match_tracks_to_references", return_value=fake_id_res),
                mock.patch.object(
                    refine_mod,
                    "_run_euler_low_denoise",
                    side_effect=lambda wm, lat, pc, nc, **kw: (seen_conds.append((pc[0][0], nc[0][0])) or lat),
                ),
            ):
                ref_node.refine(
                    vid, trk, h3_vid_mp, h3_vae, pos_vlm, negative=neg_vlm,
                    ref_images=unmatched_ref, clip=_FakeCleanTextClip(), steps=2, denoise=0.30, cfg=2.5,
                )
            self.assertEqual(len(clean_clip_calls), 2)
            self.assertTrue(all(not has_ref for _txt, has_ref in clean_clip_calls))
            self.assertEqual(len(seen_conds), 1)
            self.assertTrue(torch.equal(seen_conds[0][0], clean_pos_t))
            self.assertTrue(torch.equal(seen_conds[0][1], clean_neg_t))

            # 3) span_rects tail padding to pad_n and _build_repaint_latent_mask(..., target_frames=pad_n)
            orig_build_mask = refine_mod._build_repaint_latent_mask
            mask_calls = []

            def _spy_build_mask(rects_norm, lat_h, lat_w, target_frames=1):
                mask_calls.append({
                    "rects": np.asarray(rects_norm, dtype=np.float32).tolist(),
                    "target_frames": int(target_frames),
                })
                return orig_build_mask(rects_norm, lat_h, lat_w, target_frames=target_frames)

            h3_adapter = refine_mod.MiniMaxH3RefineAdapter()
            wi_pad = {
                "order_key": (0, 0, 0),
                "seg_idx": 0,
                "t_idx": 0,
                "seg_src": np.full((2, 96, 128, 3), 0.3, dtype=np.float32),
                "span": (0, 2),
                "span_boxes": np.tile(np.array([[16.0, 12.0, 24.0, 24.0]], np.float32), (2, 1)),
                "span_rects": np.array([[0.10, 0.10, 0.20, 0.20], [0.40, 0.40, 0.30, 0.30]], np.float32),
                "t_weights": np.ones(2, dtype=np.float32),
                "t_rolls": None,
                "alpha_arr": np.ones(2, dtype=np.float32),
                "span_canvas_h": 512,
                "span_canvas_w": 512,
                "span_max_face_px": 24.0,
                "refine_mode": "redraw",
                "eff_mode": "redraw",
                "eff_steps": 4,
                "matched_anchor": None,
                "anchor_ndim": None,
                "single_ref_reuse": False,
                "vlm_cond_override": None,
                "strip_refs": False,
                "replace_refs": False,
                "span_seed": 7,
                "span_kpts": None,
                "use_p85": False,
            }
            with (
                mock.patch.object(refine_mod, "_build_repaint_latent_mask", side_effect=_spy_build_mask),
                mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
            ):
                res_pad = refine_mod._execute_span_inference(
                    work_item=wi_pad,
                    work_model=h3_vid_mp,
                    vae=h3_vae,
                    adapter=h3_adapter,
                    positive=pos_c,
                    negative=pos_c,
                    native=h3_lib,
                    use_v2_native=False,
                    steps_i=4,
                    denoise_f=0.60,
                    cfg_f=1.0,
                    adaptive_denoise=False,
                    deshine_f=0.0,
                    r_s_vae=16,
                    chunk_i=260,
                    overlap_i=9,
                    chunk_spec=(17, 5, 5),
                    free_vram_bytes=24 * 1024**3,
                    flow_lock_env="off",
                    exec_device_id=0,
                )
            self.assertEqual(len(mask_calls), 1)
            self.assertEqual(mask_calls[0]["target_frames"], 5)
            self.assertEqual(len(mask_calls[0]["rects"]), 5)
            for idx_tail in range(2, 5):
                self.assertAlmostEqual(mask_calls[0]["rects"][idx_tail][0], 0.40, places=4)
            self.assertEqual(tuple(res_pad["blended_np"].shape[:3]), (2, 512, 512))

            # 4) Pre-stitch diagnostic dump hook: 0 disk writes when unset, valid PNG when env is set
            with tempfile.TemporaryDirectory() as tmp_dump:
                with mock.patch.dict(os.environ, {"QF_FACE_REFINE_DUMP_PRE_STITCH_DIR": ""}):
                    refine_mod._maybe_dump_pre_stitch_frame(np.zeros((2, 32, 32, 3), np.float32), wi_pad)
                self.assertEqual(os.listdir(tmp_dump), [])
                with mock.patch.dict(os.environ, {"QF_FACE_REFINE_DUMP_PRE_STITCH_DIR": tmp_dump}):
                    probe_crop = np.full((2, 32, 48, 3), 0.5, dtype=np.float32)
                    refine_mod._maybe_dump_pre_stitch_frame(probe_crop, wi_pad)
                files = os.listdir(tmp_dump)
                self.assertEqual(len(files), 1)
                self.assertTrue(files[0].endswith(".png"))
                from PIL import Image  # noqa: PLC0415

                with Image.open(os.path.join(tmp_dump, files[0])) as img_d:
                    self.assertEqual(img_d.size, (48, 32))
        finally:
            refine_mod._NATIVE_ENHANCE_DEV_FLAGS_CACHE.clear()

    def test_enhance_capi_known_masks_match_flag_bits(self):
        """ABI parity: QF_ENHANCE_*_FLAGS_KNOWN_MASK must equal the OR of every defined flag bit."""
        import qf_capi as capi  # noqa: PLC0415
        import qf_engine as eng  # noqa: PLC0415

        plan_or = capi.QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL | capi.QF_ENHANCE_PLAN_FLAG_V2_TRACKER
        self.assertEqual(capi.QF_ENHANCE_PLAN_FLAGS_KNOWN_MASK, 0x03)
        self.assertEqual(capi.QF_ENHANCE_PLAN_FLAGS_KNOWN_MASK, plan_or)

        crop_or = (
            capi.QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE
            | capi.QF_ENHANCE_CROP_FLAG_SRC_IS_DEV
            | capi.QF_ENHANCE_CROP_FLAG_OUT_IS_DEV
            | capi.QF_ENHANCE_CROP_FLAG_FORCE_HOST
        )
        self.assertEqual(capi.QF_ENHANCE_CROP_FLAGS_KNOWN_MASK, 0x0701)
        self.assertEqual(capi.QF_ENHANCE_CROP_FLAGS_KNOWN_MASK, crop_or)

        stitch_or = (
            capi.QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK
            | capi.QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK
            | capi.QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE
            | capi.QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE
            | capi.QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH
            | capi.QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE
            | capi.QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK
            | capi.QF_ENHANCE_STITCH_FLAG_BASE_IS_DEV
            | capi.QF_ENHANCE_STITCH_FLAG_REFINED_IS_DEV
            | capi.QF_ENHANCE_STITCH_FLAG_CROPS_IS_DEV
            | capi.QF_ENHANCE_STITCH_FLAG_OUT_IS_DEV
            | capi.QF_ENHANCE_STITCH_FLAG_FORCE_HOST
        )
        self.assertEqual(capi.QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK, 0x0F7F)
        self.assertEqual(capi.QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK, stitch_or)
        self.assertEqual(eng.QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK, 0x0F7F)

        flow_or = (
            capi.QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST
            | capi.QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY
            | capi.QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST
            | capi.QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST
            | capi.QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST
            | capi.QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST
        )
        self.assertEqual(capi.QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK, 0x3F)
        self.assertEqual(capi.QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK, flow_or)

    def test_multigpu_entitlement_gate_and_qfe_missing_fail_closed(self):
        capi = refine_mod._import_qf_capi_fallback()
        node = refine_mod.QuantFuncRegionRefine()
        vid = torch.full((2, 256, 512, 3), 0.4, dtype=torch.float32)
        trk2 = _make_sample_track(num_frames=2, src_w=512, src_h=256, num_tracks=2)
        pos = [[torch.zeros(1, 2, 4), {}]]
        wan_vae = SimpleNamespace(
            downscale_index_formula=(4, 8, 8),
            encode=lambda x: torch.ones((1, 16, 1, int(x.shape[1]) // 8, int(x.shape[2]) // 8), dtype=torch.float32),
            decode=lambda z: torch.full((2, int(z.shape[3]) * 8, int(z.shape[4]) * 8, 3), 0.5, dtype=torch.float32),
        )

        # 1. Real multi-GPU (>=2 tracks) checks qf_auth_configure + qf_upscale_plan_tiles even when qfe_mod is None
        fake_lib = _make_fake_57_lib()
        fake_lib._qf_engine_version = (0, 0, 28)
        mp_2gpu = _FakeModelPatcher(type("QFWanModel", (), {
            "_TAG": "WAN", "_qf": SimpleNamespace(lib=fake_lib), "parallel_devices": [0, 1], "parallel_strategy": "ulysses_sp",
        })())
        with (
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_import_multigpu_modules", return_value=(multigpu_mod, None)),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
        ):
            node.refine(vid, trk2, mp_2gpu, wan_vae, pos, steps=2, denoise=0.35, identity_anchor=False, adaptive_denoise=False)
        self.assertGreaterEqual(len(fake_lib._state["auth_configure_calls"]), 1)
        self.assertEqual(len(fake_lib._state["upscale_plan_calls"]), 1)
        self.assertEqual(fake_lib._state["upscale_plan_calls"][0]["world_size"], 2)
        self.assertTrue(fake_lib._state["upscale_plan_calls"][0]["flags"] & capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD)

        # 2. QF_ERR_AUTH on multi-GPU probe emits PromptServer guidance and raises fail-closed RuntimeError
        guidance = (
            "[QF_GUIDANCE:SUBSCRIPTION_REQUIRED] Multi-GPU requires active subscription "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        ).encode("utf-8")
        fake_lib.qf_upscale_plan_tiles = lambda _p: capi.QF_ERR_AUTH
        fake_lib.qf_last_error = lambda: guidance
        emitted = []
        srv_mod = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, data: emitted.append((ev, data)))
            )
        )
        with (
            mock.patch.dict(sys.modules, {"server": srv_mod}),
            mock.patch.object(refine_mod, "_require_enhance_lib", return_value=fake_lib),
            mock.patch.object(refine_mod, "_import_multigpu_modules", return_value=(multigpu_mod, None)),
            mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
            mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=AssertionError("must abort before denoise")),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                node.refine(vid, trk2, mp_2gpu, wan_vae, pos, steps=2, denoise=0.35, identity_anchor=False, adaptive_denoise=False)
        self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:SUBSCRIPTION_REQUIRED]"), ctx.exception)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0][0], "quantfunc.auth_guidance")
        self.assertEqual(emitted[0][1]["error_code"], "SUBSCRIPTION_REQUIRED")

        # 3. Real ctypes.CDLL lacking qf_upscale_plan_tiles fails closed even when qfe_mod is None
        class _DummyCDLL(ctypes.CDLL):
            def __init__(self):
                pass

            def __getattr__(self, name):
                raise AttributeError(name)

            def qf_auth_configure(self, _cfg):
                return capi.QF_OK

        with self.assertRaisesRegex(RuntimeError, "qf_upscale_plan_tiles"):
            refine_mod._enforce_multigpu_entitlement_direct(_DummyCDLL(), 2, device_id=0)

        # 4. DEFECT 2 regression: explicit work_model.model._qf._api_key (and qfk: ref) overrides empty S2 config.json
        #    on BOTH qfe_mod=real_qfe and qfe_mod=None direct paths, using the shared qf_api_key instance.
        _, real_qfe = refine_mod._import_multigpu_modules()
        ak_mod = refine_mod._sibling_import("qf_api_key")
        self.assertIsNotNone(ak_mod)
        if real_qfe is not None and getattr(real_qfe, "_qf_api_key", None) is not None:
            self.assertIs(real_qfe._qf_api_key, ak_mod)
        explicit_key = "qf_" + ("ab" * 32)
        qfk_ref = ak_mod.remember(explicit_key)
        with tempfile.TemporaryDirectory() as tmp_cfg:
            empty_cfg = os.path.join(tmp_cfg, "config.json")
            with open(empty_cfg, "w", encoding="utf-8") as fh:
                json.dump({"api_key": "", "server_url": "https://service.quantfunc.com"}, fh)
            env_empty = {
                "QUANTFUNC_API_KEY": "",
                "QF_NATIVE_KEYFILE": empty_cfg,
                "QF_CACHE_DIR": os.path.join(tmp_cfg, "cache"),
            }
            if real_qfe is not None:
                env_empty[real_qfe._ENV_KEYFILE_OVERRIDE] = empty_cfg

            for qfe_candidate, key_val in (
                (None, explicit_key),
                (None, qfk_ref),
                (real_qfe, explicit_key),
                (real_qfe, qfk_ref),
            ):
                if qfe_candidate is None and key_val == explicit_key:
                    pass
                lib_k = _make_fake_57_lib()
                lib_k._qf_engine_version = (0, 0, 28)
                mp_keyed = _FakeModelPatcher(type("QFWanModel", (), {
                    "_TAG": "WAN",
                    "_qf": SimpleNamespace(lib=lib_k, _api_key=key_val),
                    "parallel_devices": [0, 1],
                    "parallel_strategy": "ulysses_sp",
                })())
                with (
                    mock.patch.dict(os.environ, env_empty),
                    mock.patch.object(refine_mod, "_require_enhance_lib", return_value=lib_k),
                    mock.patch.object(refine_mod, "_import_multigpu_modules", return_value=(multigpu_mod, qfe_candidate)),
                    mock.patch.object(multigpu_mod, "refuse_heterogeneous_devices", return_value=None),
                    mock.patch.object(refine_mod, "_run_euler_low_denoise", side_effect=lambda wm, lat, pc, nc, **kw: lat),
                ):
                    node.refine(vid, trk2, mp_keyed, wan_vae, pos, steps=2, denoise=0.35, identity_anchor=False, adaptive_denoise=False)
                self.assertEqual(lib_k._state["auth_configure_calls"][-1]["api_key"], explicit_key)

    def test_rank_local_vae_proxy_multigpu_and_singlegpu_lock(self):
        """C11-P/N/M (TB-1): Real ComfyVAE wrappers enforce native+world>1; _QfVae preserves duck-type; single/fallback VAEs serialize on _vae_lock."""
        import threading  # noqa: PLC0415
        import time  # noqa: PLC0415

        saved_mods = {
            name: sys.modules.get(name)
            for name in (
                "comfy",
                "comfy.model_management",
                "comfy.model_patcher",
                "comfy.sd",
                "comfy.ldm",
                "comfy.ldm.minimax",
                "comfy.ldm.minimax.vae",
            )
        }
        sys_path_added = str(PLUGIN_ROOT) not in sys.path
        if sys_path_added:
            sys.path.insert(0, str(PLUGIN_ROOT))
        h3_vae_mod = None
        fast_vae_mod = None
        try:
            comfy_pkg = types.ModuleType("comfy")
            comfy_mm = types.ModuleType("comfy.model_management")
            comfy_mm.intermediate_device = lambda: torch.device("cpu")
            comfy_mm.vae_offload_device = lambda: torch.device("cpu")
            comfy_mm.archive_model_dtypes = lambda *_a, **_kw: None
            comfy_mm.dtype_size = lambda _dt: 2
            comfy_mm.get_torch_device = lambda: torch.device("cpu")
            comfy_mm.get_free_memory = lambda *_a, **_kw: 8 * 1024**3
            comfy_mp = types.ModuleType("comfy.model_patcher")
            comfy_mp.ModelPatcher = type("ModelPatcher", (), {})
            comfy_mp.CoreModelPatcher = type("CoreModelPatcher", (), {})
            comfy_sd = types.ModuleType("comfy.sd")
            comfy_sd.VAE = type("VAE", (), {})
            comfy_ldm = types.ModuleType("comfy.ldm")
            comfy_mmx = types.ModuleType("comfy.ldm.minimax")
            comfy_mmx_vae = types.ModuleType("comfy.ldm.minimax.vae")
            comfy_mmx_vae.MiniMaxH3VideoVAE = type("MiniMaxH3VideoVAE", (), {})
            sys.modules["comfy"] = comfy_pkg
            sys.modules["comfy.model_management"] = comfy_mm
            sys.modules["comfy.model_patcher"] = comfy_mp
            sys.modules["comfy.sd"] = comfy_sd
            sys.modules["comfy.ldm"] = comfy_ldm
            sys.modules["comfy.ldm.minimax"] = comfy_mmx
            sys.modules["comfy.ldm.minimax.vae"] = comfy_mmx_vae

            if "qf_engine" not in sys.modules:
                _load_module("qf_engine", ENGINE_PATH)
            h3_vae_mod = _load_module("qf_h3_vae_c11_test", PLUGIN_ROOT / "qf_h3_vae.py")
            fast_vae_mod = _load_module("qf_fast_vae_c11_test", PLUGIN_ROOT / "qf_fast_vae.py")
            h3_vae_mod._COMFY_CLASSES_CACHE = None
            fast_vae_mod._FAST_COMFY_CLASSES_CACHE = None
            _, H3ComfyVaeCls = h3_vae_mod._get_comfy_vae_classes()
            _, FastComfyVaeCls = fast_vae_mod._get_fast_comfy_vae_classes()

            # 1) TB-1 Positive: Real _QuantFuncH3ComfyVAE & _QuantFuncFastComfyVAE with 2 GPUs & native handle
            for cls in (H3ComfyVaeCls, FastComfyVaeCls):
                v_2g = object.__new__(cls)
                v_2g.first_stage_model = SimpleNamespace(
                    _qf_is_native_vae=True, _qf=object(), _parallel_devices=(0, 1)
                )
                self.assertEqual(v_2g._qf_parallel_world_size, 2)
                self.assertIs(v_2g._qf_supports_rank_local, True)

                seen = []
                v_2g.encode_rank_local = lambda x, *, parallel_rank_pin=0, device_id=None, _s=seen: (_s.append(("enc", parallel_rank_pin, device_id)) or x)
                v_2g.decode_rank_local = lambda z, *, parallel_rank_pin=0, device_id=None, _s=seen: (_s.append(("dec", parallel_rank_pin, device_id)) or z)
                p0 = refine_mod._RankLocalVAEProxy(v_2g, rank=0, device_id=0, vae_lock=threading.Lock(), required_world=2)
                p1 = refine_mod._RankLocalVAEProxy(v_2g, rank=1, device_id=1, vae_lock=threading.Lock(), required_world=2)
                self.assertTrue(p0._supports_rank_local)
                self.assertTrue(p1._supports_rank_local)
                p0.encode(torch.zeros((1, 8, 8, 3)))
                p1.decode(torch.zeros((1, 16, 1, 1, 1)))
                self.assertEqual(seen, [("enc", 0, 0), ("dec", 1, 1)])

                # 2) C11-N: 1-GPU (devices=None), Python fallback (_qf_is_native_vae=False or _qf=None), and 4-DiT vs 2-VAE
                v_1g = object.__new__(cls)
                v_1g.first_stage_model = SimpleNamespace(_qf_is_native_vae=True, _qf=object(), _parallel_devices=None)
                self.assertEqual(v_1g._qf_parallel_world_size, 1)
                self.assertIs(v_1g._qf_supports_rank_local, False)

                v_fb_flag = object.__new__(cls)
                v_fb_flag.first_stage_model = SimpleNamespace(_qf_is_native_vae=False, _qf=object(), _parallel_devices=(0, 1))
                self.assertEqual(v_fb_flag._qf_parallel_world_size, 1)
                self.assertIs(v_fb_flag._qf_supports_rank_local, False)

                v_fb_none = object.__new__(cls)
                v_fb_none.first_stage_model = SimpleNamespace(_qf_is_native_vae=True, _qf=None, _parallel_devices=(0, 1))
                self.assertEqual(v_fb_none._qf_parallel_world_size, 1)
                self.assertIs(v_fb_none._qf_supports_rank_local, False)

                self.assertIs(refine_mod._RankLocalVAEProxy._probe_rank_local(v_2g, rank=0, required_world=4), False)
                self.assertIs(refine_mod._RankLocalVAEProxy._probe_rank_local(v_2g, rank=2, required_world=2), False)
        finally:
            if h3_vae_mod is not None:
                h3_vae_mod._COMFY_CLASSES_CACHE = None
            if fast_vae_mod is not None:
                fast_vae_mod._FAST_COMFY_CLASSES_CACHE = None
            for name, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig
            if sys_path_added and str(PLUGIN_ROOT) in sys.path:
                sys.path.remove(str(PLUGIN_ROOT))

        # 3) TB-1 Positive: Third-party / test stub lacking both attributes keeps duck-type fallback
        stub_pins = []

        class _QfVaeDuckStub:
            def encode(self, x, parallel_rank_pin=None):
                stub_pins.append(("enc", parallel_rank_pin))
                return x

            def decode(self, z, parallel_rank_pin=None):
                stub_pins.append(("dec", parallel_rank_pin))
                return z

        duck_proxy = refine_mod._RankLocalVAEProxy(_QfVaeDuckStub(), rank=1, device_id=1, required_world=2)
        self.assertTrue(duck_proxy._supports_rank_local)
        duck_proxy.encode(torch.zeros((1, 8, 8, 3)))
        duck_proxy.decode(torch.zeros((1, 16, 1, 1, 1)))
        self.assertEqual(stub_pins, [("enc", 1), ("dec", 1)])

        # 3b) Explicit _qf_supports_rank_local=False MUST override duck-typed parallel_rank_pin when world attr is absent (kills M28)
        class _QfVaeOptOutStub(_QfVaeDuckStub):
            _qf_supports_rank_local = False

        optout_proxy = refine_mod._RankLocalVAEProxy(_QfVaeOptOutStub(), rank=1, device_id=1, required_world=2)
        self.assertIs(optout_proxy._supports_rank_local, False)

        # 4) C11-N: Concurrent Rank 0 + Rank 1 serialization on non-rank-local VAE prevents CA_VD_BUSY
        state_busy = {"in_flight": 0, "busy_hits": 0, "pins": []}
        st_lock = threading.Lock()
        shared_vae_lock = threading.Lock()

        class _SingleGpuNonReentrantVae:
            _qf_parallel_world_size = 1
            _qf_supports_rank_local = False

            def _guarded(self, tag, tensor, parallel_rank_pin=None):
                state_busy["pins"].append((tag, parallel_rank_pin))
                with st_lock:
                    if state_busy["in_flight"] > 0:
                        state_busy["busy_hits"] += 1
                        raise RuntimeError("CA_VD_BUSY")
                    state_busy["in_flight"] += 1
                try:
                    time.sleep(0.03)
                    return tensor
                finally:
                    with st_lock:
                        state_busy["in_flight"] -= 1

            def encode(self, x, parallel_rank_pin=None):
                return self._guarded("enc", x, parallel_rank_pin)

            def decode(self, z, parallel_rank_pin=None):
                return self._guarded("dec", z, parallel_rank_pin)

        sv = _SingleGpuNonReentrantVae()
        pr0 = refine_mod._RankLocalVAEProxy(sv, rank=0, device_id=0, vae_lock=shared_vae_lock, required_world=2)
        pr1 = refine_mod._RankLocalVAEProxy(sv, rank=1, device_id=1, vae_lock=shared_vae_lock, required_world=2)
        self.assertIs(pr0._supports_rank_local, False)
        self.assertIs(pr1._supports_rank_local, False)
        worker_errs = []

        def _call_proxy(pr):
            try:
                pr.encode(torch.zeros((1, 8, 8, 3)))
                pr.decode(torch.zeros((1, 16, 1, 1, 1)))
            except BaseException as exc:  # noqa: BLE001
                worker_errs.append(exc)

        th0 = threading.Thread(target=_call_proxy, args=(pr0,))
        th1 = threading.Thread(target=_call_proxy, args=(pr1,))
        th0.start()
        th1.start()
        th0.join(timeout=3.0)
        th1.join(timeout=3.0)
        self.assertEqual(worker_errs, [])
        self.assertEqual(state_busy["busy_hits"], 0)
        self.assertTrue(all(pin is None for _t, pin in state_busy["pins"]))


class TestTrack5Mutations(unittest.TestCase):
    """Independent mutation arms M4..M7, M9..M13 catching v0.0.28 regressions."""

    def _run_mutated_refine(self, mutator, test_cls, method_name):
        TestMutations._run_mutated_refine(self, mutator, test_cls, method_name)

    def _run_mutated_detect(self, mutator, test_cls, method_name):
        TestMutations._run_mutated_detect(self, mutator, test_cls, method_name)

    def _run_mutated_face_id(self, mutator, test_cls, method_name):
        TestMutations._run_mutated_face_id(self, mutator, test_cls, method_name)

    # M4
    def test_m4_small_face_kpts_gate_caught(self):
        def mut(src):
            target = "KPTS_MIN_EYE_PX = 2.0"
            self.assertIn(target, src)
            return src.replace(target, "KPTS_MIN_EYE_PX = 6.0", 1)

        self._run_mutated_detect(mut, TestTrack5V2, "test_small_face_kpts_retained_roll_disabled")

    # M5
    def test_m5_face_id_ambiguity_and_same_img_merge_caught(self):
        def mut_amb(src):
            target = "if p_cnt >= 2 and (best_s - second_s) < pol.ambiguity_margin:\n                    continue"
            self.assertIn(target, src)
            return src.replace(target, "if False:\n                    continue", 1)

        def mut_merge(src):
            target = "same_img_conflict = True\n                            break"
            self.assertIn(target, src)
            return src.replace(target, "same_img_conflict = False\n                            break", 1)

        self._run_mutated_face_id(mut_amb, TestTrack5V2, "test_multichar_5layer_matching_all_branches")
        self._run_mutated_face_id(mut_merge, TestTrack5V2, "test_multichar_5layer_matching_all_branches")

    # M6
    def test_m6_ref2va_append_or_neg_tag_mismatch_caught(self):
        def mut_append(src):
            target = 'meta["minimax_refs"] = [dict(ref_one)]'
            self.assertIn(target, src)
            return src.replace(target, 'meta["minimax_refs"] = list(meta.get("minimax_refs") or []) + [dict(ref_one)]', 1)

        def mut_neg_tags(src):
            target = "            vlm_neg = _encode_one(eff_neg_text)"
            self.assertIn(target, src)
            return src.replace(target, '            vlm_neg = [[torch.ones((1, 1, 8), dtype=torch.float32), {"minimax_token_tags": torch.ones((1, 8), dtype=torch.int64)}]]', 1)

        self._run_mutated_refine(mut_append, TestTrack5V2, "test_ref2va_1to1_video_image2d_and_cfg_tvr_alignment")
        self._run_mutated_refine(mut_neg_tags, TestTrack5V2, "test_ref2va_1to1_video_image2d_and_cfg_tvr_alignment")

    # M7
    def test_m7_sigma_inflation_or_48_79_canvas_bloat_caught(self):
        def mut_sigma(src):
            target = "eff_d = max(pol.refine_sigma_lo, min(pol.refine_sigma_hi, d))"
            self.assertIn(target, src)
            return src.replace(target, "eff_d = min(0.60, (3.0 * d) / (1.0 + 2.0 * d))", 1)

        def mut_canvas(src):
            target = "    if span_max_face_px < 80.0:\n        return min(base, min_canvas), span_max_face_px"
            self.assertIn(target, src)
            return src.replace(target, "    if span_max_face_px < 80.0:\n        return max(base, 512), span_max_face_px", 1)

        self._run_mutated_refine(mut_sigma, TestTrack5V2, "test_sigma_linear_canvas_preserve_and_ksampler_repaint")
        self._run_mutated_refine(mut_canvas, TestTrack5V2, "test_sigma_linear_canvas_preserve_and_ksampler_repaint")

    # M9
    def test_m9_seed_rank_dependence_or_missing_hetero_sm_caught(self):
        def mut_seed(src):
            target = "seed=span_seed,"
            self.assertIn(target, src)
            return src.replace(target, "seed=(span_seed + exec_device_id),", 1)

        def mut_hetero(src):
            target = "        if len(eff_devices) >= 2 and qfm_mod is not None:\n            qfm_mod.refuse_heterogeneous_devices(eff_devices)"
            self.assertIn(target, src)
            return src.replace(target, "        if False:\n            pass", 1)

        self._run_mutated_refine(mut_seed, TestTrack5V2, "test_multigpu_layer_a_cross_adapter_lpt_and_parity")
        self._run_mutated_refine(mut_hetero, TestTrack5V2, "test_multigpu_hetero_sm_pool_mismatch_cancel_drain_and_oom_fallback")

    # M10
    def test_m10_missing_stream_sync_before_free_caught(self):
        def mut_sync(src):
            target = "_vlm._drain_rank_streams(eff_devices, native, torch_mod=torch)"
            self.assertIn(target, src)
            return src.replace(target, "pass")

        self._run_mutated_refine(mut_sync, TestTrack5V2, "test_multigpu_hetero_sm_pool_mismatch_cancel_drain_and_oom_fallback")

    # M11
    def test_m11_zoom_alpha_split_and_pre_span_out_caught(self):
        def mut_nosplit(src):
            target = "if p_period <= 1 or span_len < 2 * p_period + p_init:"
            self.assertIn(target, src)
            return src.replace(target, "if True:", 1)

        def mut_raw_bg(src):
            target = "full_buf[prev_s + prev_ov_s : prev_s + prev_ov_s + prev_ov_l] = pre_span_out"
            self.assertIn(target, src)
            return src.replace(target, "pass", 1)

        def mut_nocos(src):
            target = "w_cos = 0.5 * (1.0 - math.cos(math.pi * float(idx_ov + 1) / float(prev_ov_l + 1)))"
            self.assertIn(target, src)
            return src.replace(target, "w_cos = 1.0", 1)

        self._run_mutated_refine(mut_nosplit, TestTrack5V2, "test_zoom_alpha_native_period_pinit_overlap_and_short_span")
        self._run_mutated_refine(mut_raw_bg, TestTrack5V2, "test_zoom_alpha_native_period_pinit_overlap_and_short_span")
        self._run_mutated_refine(mut_nocos, TestTrack5V2, "test_zoom_alpha_native_period_pinit_overlap_and_short_span")

    # M12
    def test_m12_fl2va_config_path_or_missing_toks_caught(self):
        def mut_cfgpath(src):
            target = (
                'for attr in ("weights_path", "ckpt_path", "model_path", "ckpt_name", "_qf_weights_name", "_h3_variant", "h3_mode"):\n'
                '            for target_obj in (owner, mc):\n'
                '                if target_obj is None:\n'
                '                    continue\n'
                '                val = _safe_getattr(target_obj, attr, None)\n'
                '                if isinstance(val, str) and val.strip():\n'
                '                    weight_strs.append(os.path.basename(val.strip()).lower())'
            )
            self.assertIn(target, src)
            return src.replace(
                target,
                'for attr in ("config_path", "bundle_dir", "weights_path", "ckpt_path", "model_path", "ckpt_name"):\n'
                '            for target_obj in (owner, mc):\n'
                '                if target_obj is None:\n'
                '                    continue\n'
                '                val = _safe_getattr(target_obj, attr, None)\n'
                '                if isinstance(val, str) and val.strip():\n'
                '                    weight_strs.append(val.strip().lower())',
                1,
            )

        def mut_drop_fl(src):
            target = "_FL_TOKS ="
            self.assertIn(target, src)
            return src.replace('_FL_TOKS = ("fl2va", "fl2av", "fl2v_")', "_FL_TOKS = ()", 1)

        self._run_mutated_refine(mut_cfgpath, TestTrack5V2, "test_fl2va_trunk_detection_no_false_positive_on_ref2va_config")
        self._run_mutated_refine(mut_drop_fl, TestTrack5V2, "test_fl2va_trunk_detection_no_false_positive_on_ref2va_config")

    # M13
    def test_m13_sahi_uncapped_batch_oom_caught(self):
        def mut_uncap(src):
            target = "cap_raw = max(1, int(_GPU_PREP_MAX_UPLOAD_BYTES) // raw_bytes)"
            self.assertIn(target, src)
            return src.replace(target, "cap_raw = 9999", 1).replace("cap_prep = max(1, int(_GPU_PREP_MAX_UPLOAD_BYTES) // prep_bytes)", "cap_prep = 9999", 1)

        self._run_mutated_detect(mut_uncap, TestTrack5V2, "test_sahi_zero_regression_and_streaming_96mb_cap")

    def test_onnx_protobuf_scanner_fail_closed_and_field_precision(self):
        def _varint(n):
            out = bytearray()
            while True:
                b = n & 0x7F
                n >>= 7
                if n:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    return bytes(out)

        def _ld(fnum, payload):
            return _varint((fnum << 3) | 2) + _varint(len(payload)) + payload

        ext_tensor = bytes([14 << 3 | 0, 1])  # TensorProto.data_location = 1 (EXTERNAL)

        # 1. Fail-closed on truncated varints, field num 0, OOB length, invalid wire type
        for bad_pb in (b"\x80", b"\x00", _ld(7, b"\x02\xff"), b"\x0f", b"\x0b\x00\x00"):
            self.assertTrue(face_id_mod._onnx_bytes_have_external_data(bad_pb), bad_pb.hex())

        # 2. AttributeProto.t (5), AttributeProto.g (6), AttributeProto.graphs (11), GraphProto.sparse_initializer (15)
        attr_t = _ld(5, ext_tensor)
        blob_t = _ld(7, _ld(1, _ld(5, attr_t)))
        self.assertTrue(face_id_mod._onnx_bytes_have_external_data(blob_t))

        sub_graph = _ld(5, ext_tensor)
        attr_g = _ld(6, sub_graph)
        blob_g = _ld(7, _ld(1, _ld(5, attr_g)))
        self.assertTrue(face_id_mod._onnx_bytes_have_external_data(blob_g))

        attr_graphs = _ld(11, sub_graph)
        blob_graphs = _ld(7, _ld(1, _ld(5, attr_graphs)))
        self.assertTrue(face_id_mod._onnx_bytes_have_external_data(blob_graphs))

        sparse_init = _ld(15, _ld(1, ext_tensor))
        blob_sparse = _ld(7, sparse_init)
        self.assertTrue(face_id_mod._onnx_bytes_have_external_data(blob_sparse))

        # 3. AttributeProto.strings (field 9) carrying raw bytes b"\x70\x01" must NOT trigger false positive
        benign_str_attr = _ld(9, b"\x70\x01benign")
        benign_blob = _ld(7, _ld(1, _ld(5, benign_str_attr)))
        self.assertFalse(face_id_mod._onnx_bytes_have_external_data(benign_blob))

    def test_rank_pinned_engine_view_session_end_and_lazy_xfm(self):
        calls = []

        class _StubLib:
            def qf_xfm_session_end(self, *args):
                calls.append(args)
                if len(args) != 1:
                    raise TypeError(f"expected single arg sess_ptr, got {len(args)}")
                return 0

        class _LazyBase:
            def __init__(self):
                self.lib = None
                self.xfm = None
                self.current_session = None

            def ensure(self):
                self.lib = _StubLib()
                self.xfm = 0xCAFE
                return self

            def set_loras(self, loras):
                calls.append(("set_loras", len(loras)))

        base_lazy = _LazyBase()
        view = refine_mod._RankPinnedEngineView(base_lazy, rank=1, device_id=1)
        # Dynamic xfm/lib read before and after ensure()
        self.assertIsNone(view.xfm)
        self.assertIsNone(view.lib)
        view.ensure()
        self.assertEqual(view.xfm, 0xCAFE)
        self.assertIsInstance(view.lib, _StubLib)

        # No open session -> (False, True)
        self.assertEqual(view.end_session_if_open(), (False, True))

        # Open session -> strictly single-arg qf_xfm_session_end(sess), returning (True, True) & clearing
        view.current_session = 0xBEEF
        self.assertEqual(view.end_session_if_open(), (True, True))
        self.assertEqual(calls[-1], (0xBEEF,))
        self.assertIsNone(view.current_session)

        # Non-zero status keeps current_session intact and returns (True, False)
        base_lazy.lib.qf_xfm_session_end = lambda sess: 5
        view.current_session = 0xDEAD
        self.assertEqual(view.end_session_if_open(), (True, False))
        self.assertEqual(view.current_session, 0xDEAD)

    # M14
    def test_m14_sahi_frame_filter_caught(self):
        def mut_skip_frame_filter(src):
            target = "sahi_indices = _det._filter_sahi_sample_indices(dets, sample_indices, min_px_i, sahi_mode)"
            self.assertIn(target, src)
            return src.replace(target, "sahi_indices = list(sample_indices)", 1)

        self._run_mutated_detect(
            mut_skip_frame_filter,
            TestTrack5V2,
            "test_sahi_auto_skips_primary_face_frames_but_always_and_low_min_px_scan_all",
        )

    # M15
    def test_m15_turnaround_subview_filter_caught(self):
        def mut_keep_subviews(src):
            target = "valid_items = [(a, it) for a, it in valid_items if a >= area_floor]"
            self.assertIn(target, src)
            return src.replace(target, "valid_items = list(valid_items)", 1)

        self._run_mutated_face_id(
            mut_keep_subviews,
            TestTrack5V2,
            "test_turnaround_sheet_filters_small_subviews_and_preserves_group_photo",
        )

    # M16
    def test_m16_explicit_redraw_and_sahi_tile_fill_caught(self):
        def mut_redraw_skip(src):
            target = 'explicit_redraw = (str(refine_mode) == "redraw")'
            self.assertIn(target, src)
            return src.replace(target, "explicit_redraw = False", 1)

        def mut_sahi_fill(src):
            target = "if is_subtile and (bw >= pol.sahi_max_tile_fill * tw or bh >= pol.sahi_max_tile_fill * th):"
            self.assertIn(target, src)
            return src.replace(target, "if False:", 1)

        self._run_mutated_refine(
            mut_redraw_skip,
            TestTrack5V2,
            "test_explicit_redraw_never_skipped_under_adaptive_denoise_while_auto_still_skips",
        )
        self._run_mutated_detect(
            mut_sahi_fill,
            TestTrack5V2,
            "test_face_detect_rejects_extreme_aspect_and_sahi_tile_filling_hallucinations",
        )

    # M26
    def test_m26_strip_refs_clean_text_override_caught(self):
        def mut_skip_clean_text_override(src):
            target = (
                "        if pos_had_tags and clean_text_pos_override:\n"
                "            pos = _replace_cond_cross_attn(pos, clean_text_pos_override)"
            )
            self.assertIn(target, src)
            return src.replace(
                target,
                "        if False and clean_text_pos_override:\n"
                "            pos = _replace_cond_cross_attn(pos, clean_text_pos_override)",
                1,
            )

        self._run_mutated_refine(
            mut_skip_clean_text_override,
            TestTrack5V2,
            "test_v028_perf_and_guards",
        )

    # M27
    def test_m27_multigpu_entitlement_gate_caught(self):
        def mut_skip_gate(src):
            target = "if world >= 2 and len(work_items) >= 1 and not rank0_shortcircuit:"
            self.assertIn(target, src)
            return src.replace(target, "if False:", 1)

        self._run_mutated_refine(
            mut_skip_gate,
            TestTrack5V2,
            "test_multigpu_entitlement_gate_and_qfe_missing_fail_closed",
        )

    # M-C11
    def test_m28_rank_local_vae_proxy_world_and_shortcircuit_caught(self):
        def mut_skip_explicit_false(src):
            target = (
                "        explicit = getattr(vae, \"_qf_supports_rank_local\", None)\n"
                "        if explicit is False:\n"
                "            return False"
            )
            self.assertIn(target, src)
            return src.replace(
                target,
                "        explicit = getattr(vae, \"_qf_supports_rank_local\", None)\n"
                "        if False:\n"
                "            return False",
                1,
            )

        self._run_mutated_refine(
            mut_skip_explicit_false,
            TestTrack5V2,
            "test_rank_local_vae_proxy_multigpu_and_singlegpu_lock",
        )


if __name__ == "__main__":
    unittest.main()
