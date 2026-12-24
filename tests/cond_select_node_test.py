#!/usr/bin/env python3
"""Track T16 unit & contract tests for QuantFuncConditionSelect, LoRA scope, and 4-model patchers.

Runs pure-CPU (no GPU / no C++ compilation required) via both:
  CUDA_VISIBLE_DEVICES="" pytest -q tests/cond_select_node_test.py
  CUDA_VISIBLE_DEVICES="" python3 tests/cond_select_node_test.py
"""

from __future__ import annotations

import ast
import base64
import ctypes
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402

import qf_cond_select as qfcs  # noqa: E402
import qf_engine as qfe  # noqa: E402


def _find_comfy_root() -> Path | None:
    env = os.environ.get("COMFY_ROOT")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    cand = ROOT.parents[1] / "ComfyUI"
    return cand if cand.is_dir() else None


def _find_sdk_root() -> Path | None:
    env = os.environ.get("QF_SDK_ROOT")
    if env:
        p = Path(env)
        if (p / "quantfunc" / "core" / "cond_select.py").is_file():
            return p
    for name in ("qf-python-sdk-v030", "Quantfunc-Python-SDK", "qf-python-sdk-t16-codecopsd"):
        cand = ROOT.parent / name
        if (cand / "quantfunc" / "core" / "cond_select.py").is_file():
            return cand
    return None


def _load_plugin_pkg(alias: str = "qfn_t16_test_pkg"):
    """Load the repo root package cleanly against ComfyUI without global namespace collisions."""
    comfy_root = _find_comfy_root()
    if comfy_root is None:
        pytest.skip("COMFY_ROOT not present on host")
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


class _RecordingLib:
    """Minimal pure-Python C-API library double recording session_begin and set_loras payloads."""

    def __init__(self, version: bytes | None = b"0.0.26", set_loras_rc: int = 0):
        self._version = version
        self._set_loras_rc = set_loras_rc
        self.begin_opts: list[dict] = []
        self.begin_dims: list[tuple[int, int, int]] = []
        self.lora_calls: list[list[dict]] = []
        self.end_calls = 0

    def qf_version(self):
        return self._version

    def qf_last_error(self):
        return b"stub error"

    def qf_xfm_session_begin(self, _xfm, bpx_ptr, sess_out):
        bpx = ctypes.cast(bpx_ptr, ctypes.POINTER(qfe.QFSessionBeginParams)).contents
        opts_raw = ctypes.string_at(bpx.options_json).decode("utf-8") if bpx.options_json else "{}"
        self.begin_opts.append(json.loads(opts_raw))
        self.begin_dims.append(tuple(int(d) for d in bpx.max_context_dims))
        sess_out_ptr = ctypes.cast(sess_out, ctypes.POINTER(ctypes.c_void_p))
        sess_out_ptr.contents.value = 0xCAFE0000 + len(self.begin_opts)
        return qfe.QF_OK

    def qf_xfm_session_end(self, _sess):
        self.end_calls += 1
        return qfe.QF_OK

    def qf_xfm_set_loras(self, _xfm, payload_bytes):
        self.lora_calls.append(json.loads(payload_bytes.decode("utf-8")))
        return self._set_loras_rc


class _MissingVersionLib(_RecordingLib):
    """Stub C-API lib intentionally lacking qf_version."""

    qf_version = None


class _FakeLazyEngine:
    def __init__(self, lib: _RecordingLib):
        self.lib = lib
        self.xfm = ctypes.c_void_p(0xBEEF0001)
        self.current_session = None
        self.step_count = 0
        self.sampler_step_count = 0
        self.device_id = 0

    def end_session_if_open(self):
        was = self.current_session is not None
        self.current_session = None
        return (was, True)


class _DummyPatcher:
    def __init__(self, model):
        self.model = model
        self.model_options = {}
        self.backup = {}
        self.backup_buffers = {}
        self.object_patches_backup = {}
        self.pinned = set()

    def clone(self, model_override=None):
        new_model = model_override[0] if model_override else self.model
        cp = _DummyPatcher(new_model)
        cp.model_options = dict(self.model_options)
        return cp


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]):
    header = {"__metadata__": metadata}
    offset = 0
    blobs = []
    for key, t in tensors.items():
        raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        dtype_name = {
            torch.float32: "F32",
            torch.float16: "F16",
            torch.bfloat16: "BF16",
        }[t.dtype]
        header[key] = {
            "dtype": dtype_name,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _read_safetensors_meta_and_keys(path: Path) -> tuple[dict[str, str], dict]:
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    meta = header.pop("__metadata__", {})
    return meta, header


# ---------------------------------------------------------------------------
# U01a: Clean-room isolation, bitmask codec, config validation, and Eq. 8 math
# ---------------------------------------------------------------------------


def test_cleanroom_ast_and_lazy_imports():
    src = read_logical_source(ROOT, "qf_cond_select.py")
    low = src.lower()
    assert "subprocess" not in low
    assert "externalprocess" not in low
    assert "ffmpeg" not in low
    assert "libx264" not in low
    assert "latent_fallback" not in low

    tree = ast.parse(src)
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert "torch" not in top_imports
    assert "numpy" not in top_imports


def test_keep_mask_b64_strict_lsb_and_rejections():
    bits = [True, False, False, False, True, False, False, False]
    b64 = qfcs.encode_keep_mask_b64(bits)
    assert b64 == base64.b64encode(b"\x11").decode("ascii")
    assert qfcs.decode_keep_mask_b64(b64, 8) == bits

    for n in (1, 5, 7, 8, 9, 13, 17, 65):
        mask = [(i % 3 == 0) or (i == n - 1) for i in range(n)]
        enc = qfcs.encode_keep_mask_b64(mask)
        assert qfcs.decode_keep_mask_b64(enc, n) == mask

    # Strict element validation: reject strings, NaN/Inf, -1, 2
    for bad_seq in (
        [],
        [False, False, False],
        "0101",
        b"0101",
        ["0", "1"],
        [1, float("nan")],
        [1, float("inf")],
        [1, -1],
        [1, 2],
        [1, 0.5],
        ["x"],
    ):
        with pytest.raises(ValueError):
            qfcs.encode_keep_mask_b64(bad_seq)

    with pytest.raises(ValueError):
        qfcs.decode_keep_mask_b64("EQ==", 0)
    with pytest.raises(ValueError):
        qfcs.decode_keep_mask_b64("EQ==", -3)
    with pytest.raises(ValueError):
        qfcs.decode_keep_mask_b64("EQ==", qfcs.MAX_COND_KEEP_TOKENS + 1)
    with pytest.raises(ValueError):
        qfcs.decode_keep_mask_b64("EQ=", 8)
    with pytest.raises(ValueError):
        qfcs.decode_keep_mask_b64("AA==", 5)
    bad_tail = base64.b64encode(b"\x21").decode("ascii")
    with pytest.raises(ValueError):
        qfcs.decode_keep_mask_b64(bad_tail, 5)
    with pytest.raises(ValueError):
        qfcs.decode_keep_mask_b64("EB==", 8)


def test_config_validation_and_split_per_cond_sources():
    for kwargs in (
        {"enabled": 1},
        {"select_vlm_vision": "no"},
        {"provider": "unknown"},
        {"mode": "bogus"},
        {"schedule_mode": "invalid"},
        {"target_drop_ratio": 1.0},
        {"target_drop_ratio": -0.1},
        {"target_drop_ratio": float("nan")},
        {"dense_tail_steps": -1},
        {"dense_tail_steps": True},
        {"vlm_image_tau_scale": 0.0},
        {"vlm_image_tau_scale": 1.01},
        {"vlm_image_tau_scale": float("inf")},
        {"max_workers": 0},
    ):
        with pytest.raises(ValueError):
            qfcs.ConditionSelectConfig(**kwargs)

    assert qfcs.ConditionSelectConfig(enabled=True, vlm_image_tau_scale=1.0).vlm_image_tau_scale == 1.0

    # Batch mismatch rejected cleanly
    with pytest.raises(ValueError, match="batch size 3 != visual condition count 2"):
        qfcs._split_per_cond_sources(torch.zeros((3, 64, 64, 3)), 2, [False, False], "reference_pixels")
    with pytest.raises(ValueError, match="sequence length 1 != visual condition count 2"):
        qfcs._split_per_cond_sources([torch.zeros((1, 64, 64, 3))], 2, [False, False], "reference_pixels")


def test_sdk_bit_exact_parity_images_gradients_rgba_and_video():
    sdk_root = _find_sdk_root()
    if sdk_root is None:
        pytest.skip("Quantfunc-Python-SDK cond_select module not present in sibling worktree")
    if str(sdk_root) not in sys.path:
        sys.path.insert(0, str(sdk_root))
    import quantfunc.core.cond_select as sdk_sel  # noqa: PLC0415
    import quantfunc.core.cond_select_providers as sdk_prov  # noqa: PLC0415

    assert sdk_sel.NATIVE_MB_ALGO_VERSION == qfcs.LOCAL_NATIVE_MB_ALGO_VERSION
    for n in (1, 5, 9, 17, 64):
        mask = [(i % 2 == 0) for i in range(n)]
        assert qfcs.encode_keep_mask_b64(mask) == sdk_sel.pack_keep_mask_b64(mask)
        assert qfcs.decode_keep_mask_b64(qfcs.encode_keep_mask_b64(mask), n) == sdk_sel.unpack_keep_mask_b64(
            sdk_sel.pack_keep_mask_b64(mask), n
        )

    local_mb = qfcs.NativeMacroblockProvider()
    sdk_mb = sdk_prov.NativeMacroblockProvider()

    # 1) Textured checkerboard across threshold / priority / hybrid + VLM
    tex = torch.full((1, 128, 128, 3), 0.1, dtype=torch.float32)
    yy = torch.arange(128).view(1, 128, 1, 1)
    xx = torch.arange(128).view(1, 1, 128, 1)
    checker = (((yy // 4) + (xx // 4)) % 2 == 0).float() * 0.8 + 0.1
    tex = torch.where((yy >= 32) & (yy < 96) & (xx >= 32) & (xx < 96), checker, tex)

    # 2) Smooth linear 2-D gradient image (exercises DCT deadzone & tie breaks)
    grad = ((yy.float() / 127.0) * 0.6 + (xx.float() / 127.0) * 0.4).expand(1, 128, 128, 3).clone()

    for name, img in (("textured", tex), ("gradient", grad)):
        for mode, drop in (("threshold", None), ("priority", 0.70), ("hybrid", 0.50)):
            cfg_l = qfcs.ConditionSelectConfig(
                enabled=True, mode=mode, target_drop_ratio=drop, select_vlm_vision=True
            )
            cfg_s = sdk_sel.ConditionSelectConfig(
                enabled=True, mode=mode, target_drop_ratio=drop, select_vlm_vision=True
            )
            k_loc, v_loc = local_mb.compute_keep_mask(img, (1, 4, 4), cfg_l, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
            ent = sdk_mb.compute_entry(img, cond_index=0, orig_grid=(1, 4, 4), config=cfg_s, is_video=False)
            assert k_loc.reshape(-1).tolist() == list(ent.keep_mask), f"mismatch on {name}/{mode}"
            assert v_loc.reshape(-1).tolist() == list(ent.vlm_keep_mask), f"VLM mismatch on {name}/{mode}"

    # 3) 4-channel RGBA image: local NativeMB, RGBA->_compute_entry_mask->SDK bridge, and RGB->SDK match bit-for-bit
    rgba = torch.cat([tex, torch.full((1, 128, 128, 1), 0.42, dtype=torch.float32)], dim=-1)
    cfg_rgba = qfcs.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5)
    k_rgba_loc, _ = local_mb.compute_keep_mask(rgba, (1, 4, 4), cfg_rgba, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    k_rgba_bridge, _ = qfcs._compute_entry_mask(
        qfcs.CondSelectAttachment(config=cfg_rgba, reference_pixels=rgba),
        (1, 4, 4),
        rgba,
        None,
        temporal_grid=qfcs.IMAGE_TEMPORAL_GRID,
    )
    k_rgb_sdk = sdk_mb.compute_entry(
        tex,
        cond_index=0,
        orig_grid=(1, 4, 4),
        config=sdk_sel.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5),
        is_video=False,
    )
    assert k_rgba_loc.reshape(-1).tolist() == list(k_rgb_sdk.keep_mask)
    assert k_rgba_bridge.reshape(-1).tolist() == list(k_rgb_sdk.keep_mask)

    # 4) Video clip [17, 128, 128, 3] -> (5, 4, 4) matches SDK bit-for-bit
    clip = torch.full((17, 128, 128, 3), 0.1, dtype=torch.float32)
    for t in range(17):
        x0 = 8 + t * 5
        clip[t, 32:80, x0 : x0 + 24, :] = 0.85 if (t % 2 == 0) else 0.70
    cfg_v_loc = qfcs.ConditionSelectConfig(enabled=True, mode="threshold")
    cfg_v_sdk = sdk_sel.ConditionSelectConfig(enabled=True, mode="threshold")
    kv_loc, _ = local_mb.compute_keep_mask(clip, (5, 4, 4), cfg_v_loc, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
    kv_sdk = sdk_mb.compute_entry(
        clip,
        cond_index=0,
        orig_grid=(5, 4, 4),
        config=cfg_v_sdk,
        is_video=True,
        temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID,
    )
    assert kv_loc.reshape(-1).tolist() == list(kv_sdk.keep_mask)

    # 5) Non-(5+17n) video length (e.g., 10 frames for T_tok=5) works seamlessly through _compute_entry_mask
    clip_10 = clip[:10]
    kv_10, _ = qfcs._compute_entry_mask(
        qfcs.CondSelectAttachment(config=cfg_v_loc, reference_pixels=clip_10),
        (5, 4, 4),
        clip_10,
        None,
        temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID,
    )
    assert tuple(kv_10.shape) == (5, 4, 4) and int(kv_10.sum()) >= 1


def test_rescale_thresholds_and_frame_groups():
    tm, tr = qfcs.rescale_thresholds(480, 640, tau_m0=5.0, tau_r0=1.5, residual_short_side=480)
    assert math.isclose(tm, 5.0, rel_tol=1e-6)
    assert math.isclose(tr, 1.5, rel_tol=1e-6)

    tm2, tr2 = qfcs.rescale_thresholds(960, 1280, tau_m0=5.0, tau_r0=1.5, residual_short_side=480)
    assert math.isclose(tm2, 10.0, rel_tol=1e-6)
    assert math.isclose(tr2, 1.5 * math.sqrt(480.0 / 960.0), rel_tol=1e-6)

    with pytest.raises(ValueError):
        qfcs.rescale_thresholds(0, 640)
    with pytest.raises(ValueError):
        qfcs.rescale_thresholds(True, 640)

    assert qfcs.frame_groups(17, qfcs.MINIMAX_H3_TEMPORAL_GRID) == [
        [0], [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16],
    ]
    assert qfcs.frame_groups(18, qfcs.MINIMAX_H3_TEMPORAL_GRID) == [
        [0], [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17],
    ]


# ---------------------------------------------------------------------------
# U01b: Clean-room NativeMacroblockProvider & CustomMaskProvider
# ---------------------------------------------------------------------------


def test_native_macroblock_image_solid_textured_and_rgba():
    prov = qfcs.NativeMacroblockProvider()

    solid = torch.full((1, 384, 384, 3), 0.5, dtype=torch.float32)
    cfg_thr = qfcs.ConditionSelectConfig(enabled=True, mode="threshold")
    keep_solid, _ = prov.compute_keep_mask(solid, (1, 12, 12), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert tuple(keep_solid.shape) == (1, 12, 12)
    # Origin-aligned 0::4 spatial anchor grid on 12x12 keeps 3x3 = 9 anchors on flat inputs.
    assert int(keep_solid.sum()) == 9
    assert bool(keep_solid[0, 0::4, 0::4].all().item()) is True

    img = torch.full((1, 384, 384, 3), 0.1, dtype=torch.float32)
    yy = torch.arange(384).view(1, 384, 1, 1)
    xx = torch.arange(384).view(1, 1, 384, 1)
    checker = (((yy // 8) + (xx // 8)) % 2 == 0).float() * 0.8 + 0.1
    roi = (yy >= 128) & (yy < 256) & (xx >= 128) & (xx < 256)
    img = torch.where(roi, checker, img)
    keep_img, _ = prov.compute_keep_mask(img, (1, 12, 12), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert 1 <= int(keep_img.sum()) < 144
    assert bool(keep_img[0, 5, 5].item()) is True
    assert bool(keep_img[0, 0, 0].item()) is True  # origin-aligned 0::4 spatial anchor
    assert bool(keep_img[0, 0, 1].item()) is False  # non-anchor flat background dropped

    rgba = torch.cat([img, torch.ones((1, 384, 384, 1), dtype=torch.float32)], dim=-1)
    keep_rgba, _ = prov.compute_keep_mask(rgba, (1, 12, 12), cfg_thr, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert torch.equal(keep_img, keep_rgba)

    cfg_pri = qfcs.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.75)
    keep_pri, _ = prov.compute_keep_mask(img, (1, 12, 12), cfg_pri, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert int(keep_pri.sum()) == int(round(0.25 * 144))

    cfg_hyb = qfcs.ConditionSelectConfig(enabled=True, mode="hybrid", target_drop_ratio=0.50)
    keep_hyb, _ = prov.compute_keep_mask(img, (1, 12, 12), cfg_hyb, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert int(keep_hyb.sum()) <= min(int(round(0.50 * 144)), 144)

    cfg_vlm = qfcs.ConditionSelectConfig(enabled=True, mode="threshold", select_vlm_vision=True)
    keep_v, vlm_v = prov.compute_keep_mask(img, (1, 12, 12), cfg_vlm, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert vlm_v is not None
    assert bool((keep_v <= vlm_v).all())


def test_native_macroblock_video_skip_and_motion():
    prov = qfcs.NativeMacroblockProvider()
    cfg = qfcs.ConditionSelectConfig(enabled=True, mode="threshold")

    clip = torch.full((17, 256, 256, 3), 0.2, dtype=torch.float32)
    yy = torch.arange(256).view(1, 256, 1, 1)
    xx = torch.arange(256).view(1, 1, 256, 1)
    patch = (((yy // 4) + (xx // 4)) % 2 == 0).float() * 0.7 + 0.1
    clip = torch.where((yy >= 64) & (yy < 128) & (xx >= 64) & (xx < 128), patch, clip)
    keep_static, _ = prov.compute_keep_mask(clip, (5, 16, 16), cfg, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
    assert tuple(keep_static.shape) == (5, 16, 16)
    tail_kept = int(keep_static[1:].sum())
    assert tail_kept <= int(0.05 * 4 * 256)

    moving = torch.full((17, 256, 256, 3), 0.1, dtype=torch.float32)
    for t in range(17):
        x0 = 16 + t * 10
        moving[t, 96:160, x0 : x0 + 32, :] = ((t % 2) * 0.15) + 0.85
    keep_mov, _ = prov.compute_keep_mask(moving, (5, 16, 16), cfg, temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
    assert int(keep_mov[1:].sum()) > tail_kept

    bad_nan = torch.full((1, 64, 64, 3), float("nan"))
    with pytest.raises(ValueError):
        prov.compute_keep_mask(bad_nan, (1, 4, 4), cfg)
    with pytest.raises(ValueError):
        prov.compute_keep_mask(torch.zeros((1, 64, 64, 3), dtype=torch.bool), (1, 4, 4), cfg)


def test_custom_mask_provider_continuous_float_and_video_pixel_masks(monkeypatch):
    cp = qfcs.CustomMaskProvider()

    # 1) Continuous float salience preservation in priority mode (both standalone AND via _compute_entry_mask)
    salience = torch.tensor([[0.6, 0.9], [0.7, 0.8]], dtype=torch.float32)
    cfg_pri = qfcs.ConditionSelectConfig(enabled=True, provider="custom_mask", mode="priority", target_drop_ratio=0.5)
    out_pri = cp.align_mask(salience, (1, 2, 2), config=cfg_pri)
    assert out_pri.reshape(-1).tolist() == [False, True, False, True]

    # Check _compute_entry_mask WITH SDK (if installed) AND WITHOUT SDK both produce [False, True, False, True]
    att_sal = qfcs.CondSelectAttachment(config=cfg_pri, custom_keep_mask=salience)
    k_sdk, _ = qfcs._compute_entry_mask(att_sal, (1, 2, 2), None, salience, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert k_sdk.reshape(-1).tolist() == [False, True, False, True]

    monkeypatch.setitem(sys.modules, "quantfunc.core.cond_select", None)
    monkeypatch.setitem(sys.modules, "quantfunc.core.cond_select_providers", None)
    k_st, _ = qfcs._compute_entry_mask(att_sal, (1, 2, 2), None, salience, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert k_st.reshape(-1).tolist() == [False, True, False, True]

    # 2) Video pixel-space 3D (17, 64, 64) -> (5, 4, 4) and 2D (64, 64) -> (5, 4, 4)
    vid3d = torch.zeros((17, 64, 64), dtype=torch.float32)
    vid3d[0, 0:16, 0:16] = 1.0
    vid3d[2, 32:48, 32:48] = 1.0
    out_v3 = cp.align_mask(vid3d, (5, 4, 4), temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
    assert tuple(out_v3.shape) == (5, 4, 4)
    assert bool(out_v3[0, 0, 0]) is True and bool(out_v3[1, 2, 2]) is True and int(out_v3.sum()) == 2

    vid2d = torch.zeros((64, 64), dtype=torch.float32)
    vid2d[0:16, 0:16] = 1.0
    out_v2 = cp.align_mask(vid2d, (5, 4, 4), temporal_grid=qfcs.MINIMAX_H3_TEMPORAL_GRID)
    assert tuple(out_v2.shape) == (5, 4, 4) and int(out_v2.sum()) == 5

    # 3) Standard 2D/3D/1D & rejections
    m2d = torch.zeros((256, 256), dtype=torch.float32)
    m2d[0:32, 0:32] = 1.0
    assert int(cp.align_mask(m2d, (1, 16, 16)).sum()) == 4

    m1d = [1 if i % 4 == 0 else 0 for i in range(64)]
    assert int(cp.align_mask(m1d, (1, 8, 8)).sum()) == 16

    for bad in (
        None,
        torch.zeros((8, 8)),
        [1, 0, 1],
        torch.zeros((2, 8, 8)),
        torch.full((8, 8), float("nan")),
        torch.tensor([0, 2, 1, 0]),
    ):
        with pytest.raises(ValueError):
            cp.align_mask(bad, (1, 8, 8))


def test_sdk_version_mismatch_fails_closed(monkeypatch):
    monkeypatch.setitem(sys.modules, "quantfunc.core.cond_select", None)
    monkeypatch.setitem(sys.modules, "quantfunc.core.cond_select_providers", None)
    px = torch.zeros((1, 256, 256, 3), dtype=torch.float32)
    px[:, 64:192, 64:192, :] = 0.8
    att_standalone = qfcs.CondSelectAttachment(
        config=qfcs.ConditionSelectConfig(enabled=True, provider="native_mb", mode="threshold"),
        reference_pixels=px,
    )
    m_st, _ = qfcs._compute_entry_mask(att_standalone, (1, 16, 16), px, None, temporal_grid=qfcs.IMAGE_TEMPORAL_GRID)
    assert tuple(m_st.shape) == (1, 16, 16) and 1 <= int(m_st.sum()) < 256

    fake_sel = types.ModuleType("quantfunc.core.cond_select")
    fake_sel.NATIVE_MB_ALGO_VERSION = 999
    fake_providers = types.ModuleType("quantfunc.core.cond_select_providers")
    fake_core = types.ModuleType("quantfunc.core")
    fake_pkg = types.ModuleType("quantfunc")
    monkeypatch.setitem(sys.modules, "quantfunc", fake_pkg)
    monkeypatch.setitem(sys.modules, "quantfunc.core", fake_core)
    monkeypatch.setitem(sys.modules, "quantfunc.core.cond_select", fake_sel)
    monkeypatch.setitem(sys.modules, "quantfunc.core.cond_select_providers", fake_providers)

    with pytest.raises(RuntimeError, match="NATIVE_MB_ALGO_VERSION"):
        qfcs._resolve_sdk_cond_select()


# ---------------------------------------------------------------------------
# U01c + U02 + U03: Node UI, Clone/Rebuild Isolation, Unsupported Refusal, 4 Patchers, LoRA Scope & Version Gate
# ---------------------------------------------------------------------------


def _make_rebuild_patcher(pkg, model_cls, lib: _RecordingLib):
    inner = _make_stub_model(model_cls, lib)
    patcher = _DummyPatcher(inner)
    stacks_log = []

    def _rebuild(stack):
        new_inner = _make_stub_model(model_cls, lib)
        new_patcher = _DummyPatcher(new_inner)
        new_patcher.adopt_comfy_state_from = lambda src: _adopt_helper(new_patcher, src)
        setattr(new_inner, pkg.qf_modelpatcher.QF_LORA_REBUILD_ATTR, _rebuild)
        setattr(new_inner, pkg.qf_modelpatcher.QF_LORA_STACK_ATTR, list(stack))
        stacks_log.append(list(stack))
        return new_patcher

    def _adopt_helper(dst_p, src_p):
        dst_p.model.adopt_session_dials_from(src_p.model)
        dst_p.model_options = dict(src_p.model_options)
        return dst_p

    setattr(inner, pkg.qf_modelpatcher.QF_LORA_REBUILD_ATTR, _rebuild)
    setattr(inner, pkg.qf_modelpatcher.QF_LORA_STACK_ATTR, [])
    patcher.adopt_comfy_state_from = lambda src: _adopt_helper(patcher, src)
    return patcher, stacks_log


def test_node_schema_clone_rebuild_lora_chain_and_unsupported_refusal(monkeypatch):
    pkg = _load_plugin_pkg()
    assert "QuantFuncConditionSelect" in pkg.NODE_CLASS_MAPPINGS
    assert pkg.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncConditionSelect"] == "QuantFunc Condition Select"

    node_cls = pkg.NODE_CLASS_MAPPINGS["QuantFuncConditionSelect"]
    it = node_cls.INPUT_TYPES()
    assert "model" in it["required"]
    assert "enabled" in it["required"]
    assert "select_vlm_vision" in it["required"]
    assert "provider" in it["optional"]
    assert "reference_pixels" in it["optional"]
    assert "custom_keep_mask" in it["optional"]

    lib = _RecordingLib(version=b"0.0.26")
    base_patcher, _ = _make_rebuild_patcher(pkg, pkg.qf_h3_modelpatcher.QFH3Model, lib)
    px = torch.rand((1, 64, 64, 3), dtype=torch.float32)

    node = node_cls()
    # provider='custom_mask' without any custom_keep_mask* still fails closed immediately at apply()
    with pytest.raises(ValueError, match="custom_keep_mask"):
        node.apply(base_patcher, enabled=True, provider="custom_mask", reference_pixels=px)
    # provider='native_mb' with all pixels=None (e.g. all LoadImage bypassed for T2V/T2I) passes through as
    # 0-op when no visual conditions exist, and fails closed at session-begin when visual conditions exist.
    (empty_native_p,) = node.apply(base_patcher, enabled=True)
    att_empty = empty_native_p.model._cond_select_options
    assert att_empty.config.enabled is True and att_empty.reference_pixels is None
    assert qfcs.build_av_cond_select_plan(att_empty, [], patch_hw=(2, 2)) == (None, None)
    assert qfcs.build_av_cond_select_plan(
        att_empty, [{"kind": "audio", "audio_latent_dims": [1, 8, 4, 24]}], patch_hw=(2, 2)
    ) == (None, None)
    assert qfcs.build_step_ref_select_plan(att_empty, []) == (None, None)
    with pytest.raises(ValueError, match="reference_pixels"):
        qfcs.build_av_cond_select_plan(
            att_empty, [{"kind": "image", "latent_dims": [1, 24, 1, 16, 16]}], patch_hw=(2, 2)
        )
    with pytest.raises(ValueError, match="reference_pixels"):
        qfcs.build_step_ref_select_plan(att_empty, [torch.zeros((1, 16, 8, 8))])

    # Exercises rebuild is not None + adopt_comfy_state_from + clone isolation
    (disabled_p,) = node.apply(base_patcher, enabled=False)
    assert base_patcher.model._cond_select_options is None
    assert "qf_cond_select" not in base_patcher.model_options.get("transformer_options", {})
    assert disabled_p.model._cond_select_options.config.enabled is False

    (enabled_p,) = node.apply(
        disabled_p,
        enabled=True,
        reference_pixels=px,
        schedule="prefix_sparse_tail_full",
        dense_tail_steps=3,
    )
    assert disabled_p.model._cond_select_options.config.enabled is False
    att = enabled_p.model_options["transformer_options"]["qf_cond_select"]
    assert enabled_p.model._cond_select_options is att
    assert att.config.enabled is True and att.config.dense_tail_steps == 3

    # Chaining QuantFuncNativeLoRA downstream preserves _cond_select_options & transformer_options via adopt_session_dials_from
    lora_cls = pkg.NODE_CLASS_MAPPINGS["QuantFuncNativeLoRA"]
    with tempfile.TemporaryDirectory() as td:
        lora_file = Path(td) / "demo.safetensors"
        _write_safetensors(lora_file, {"blocks.0.attn.to_q.lora_A.weight": torch.zeros((4, 8), dtype=torch.float16)}, {})
        monkeypatch.setattr(pkg, "_resolve_lora", lambda _n: str(lora_file))
        monkeypatch.setattr(lora_cls, "_refuse_foreign_lora_format", classmethod(lambda cls, p: None))
        monkeypatch.setattr(lora_cls, "_preflight_lora_compatibility", classmethod(lambda cls, p, m: None))
        (chained_p,) = lora_cls().apply(enabled_p, "demo.safetensors", 0.6, scope="ref_visual_only")
        assert chained_p.model._cond_select_options is att
        assert chained_p.model_options["transformer_options"]["qf_cond_select"] is att

    # Supported architectures include LTX-2.5 (11 families total); Krea-2 & Wan 2.2 fail closed immediately.
    supported_names = (
        "MiniMax-H3",
        "MiniMax-H3-Image",
        "Qwen-Image-2.1",
        "MOSS-Image",
        "Qwen-Image",
        "FLUX.2",
        "FLUX.3",
        "Ideogram 4.6 dev",
        "Z-Image",
        "FIBO 2.0",
        "LTX-2.5",
    )
    for fam_name in supported_names:
        assert fam_name in node_cls.DESCRIPTION
    ltx_cls = pkg.qf_ltx_modelpatcher.QFLTXModel
    ltxav_cls = pkg.qf_ltx_modelpatcher.QFLTXAVModel
    assert ltx_cls._SUPPORTS_COND_SELECT is True
    assert ltx_cls._SUPPORTS_AUDIO_COND_SELECT is False
    assert ltxav_cls._SUPPORTS_COND_SELECT is True
    assert ltxav_cls._SUPPORTS_AUDIO_COND_SELECT is True
    # QFLTXModel accepts visual cond_select but rejects reference_audio slots; QFLTXAVModel accepts both
    ltx_inner = ltx_cls.__new__(ltx_cls)
    (ltx_ok_p,) = node.apply(_DummyPatcher(ltx_inner), enabled=True, reference_pixels=px)
    ltx_att = ltx_ok_p.model_options["transformer_options"]["qf_cond_select"]
    assert ltx_att is not None and ltx_att.config.enabled is True and ltx_att.config.audio is None
    fake_aud = {"waveform": torch.randn((1, 2, 16000)), "sample_rate": 16000}
    with pytest.raises(RuntimeError, match="does not support audio"):
        node.apply(_DummyPatcher(ltx_inner), enabled=True, reference_audio=fake_aud)
    ltxav_inner = ltxav_cls.__new__(ltxav_cls)
    (ltxav_ok_p,) = node.apply(_DummyPatcher(ltxav_inner), enabled=True, reference_pixels=px, reference_audio=fake_aud)
    ltxav_att = ltxav_ok_p.model_options["transformer_options"]["qf_cond_select"]
    assert ltxav_att is not None and ltxav_att.config.enabled is True and ltxav_att.config.audio is not None

    krea_cls = pkg.qf_krea2_modelpatcher.QFKrea2Model
    wan_a14b_cls = pkg.qf_wan_modelpatcher.QFWan22A14BModel
    wan_ti2v_cls = pkg.qf_wan_modelpatcher.QFWan22TI2VModel
    for bad_cls in (krea_cls, wan_a14b_cls, wan_ti2v_cls):
        assert bad_cls._SUPPORTS_COND_SELECT is False
        bad_inner = bad_cls.__new__(bad_cls)
        with pytest.raises(RuntimeError, match="does not support") as exc_info:
            node.apply(_DummyPatcher(bad_inner), enabled=True, reference_pixels=px)
        err_msg = str(exc_info.value)
        for fam_name in supported_names:
            assert fam_name in err_msg, f"missing {fam_name!r} in unsupported error: {err_msg}"


def test_node_multi_slot_reference_pixels_and_custom_masks():
    pkg = _load_plugin_pkg()
    node_cls = pkg.NODE_CLASS_MAPPINGS["QuantFuncConditionSelect"]
    assert qfcs.MAX_REF_SLOTS == 16
    it = node_cls.INPUT_TYPES()
    assert type(it["optional"]) is dict
    # Must remain strictly JSON-serializable for ComfyUI /object_info.
    json.dumps(it)
    expected_px_keys = ["reference_pixels"] + [f"reference_pixels_{i}" for i in range(2, qfcs.MAX_REF_SLOTS + 1)]
    expected_msk_keys = ["custom_keep_mask"] + [f"custom_keep_mask_{i}" for i in range(2, qfcs.MAX_REF_SLOTS + 1)]
    expected_aud_keys = ["reference_audio"] + [f"reference_audio_{i}" for i in range(2, qfcs.MAX_REF_SLOTS + 1)]
    expected_amsk_keys = ["custom_audio_keep_mask"] + [
        f"custom_audio_keep_mask_{i}" for i in range(2, qfcs.MAX_REF_SLOTS + 1)
    ]
    opt_keys = list(it["optional"].keys())
    assert opt_keys[0] == "provider"
    assert opt_keys == (
        ["provider", "reference_pixels", "custom_keep_mask", "reference_audio", "custom_audio_keep_mask"]
        + expected_px_keys[1:]
        + expected_msk_keys[1:]
        + expected_aud_keys[1:]
        + expected_amsk_keys[1:]
        + ["audio_mode", "audio_residual_threshold", "audio_max_drop_ratio"]
    )
    for k in expected_px_keys:
        assert it["optional"][k][0] == "IMAGE"
    for k in expected_msk_keys:
        assert it["optional"][k][0] == "MASK"
    for k in expected_aud_keys:
        assert it["optional"][k][0] == "AUDIO"
    for k in expected_amsk_keys:
        assert it["optional"][k][0] == "MASK"

    lib = _RecordingLib(version=b"0.0.26")
    base_patcher, _ = _make_rebuild_patcher(pkg, pkg.qf_h3_modelpatcher.QFH3Model, lib)
    node = node_cls()

    px1 = torch.rand((1, 128, 192, 3), dtype=torch.float32)
    px2 = torch.rand((1, 192, 128, 3), dtype=torch.float32)
    px3 = torch.rand((1, 96, 160, 3), dtype=torch.float32)
    px4 = torch.rand((1, 160, 96, 3), dtype=torch.float32)
    vid2 = torch.rand((5, 128, 128, 3), dtype=torch.float32)
    m1 = torch.ones((1, 64, 96), dtype=torch.float32)
    m2 = torch.ones((1, 96, 64), dtype=torch.float32)
    m3 = torch.ones((1, 48, 80), dtype=torch.float32)
    m4 = torch.ones((1, 80, 48), dtype=torch.float32)

    # 1. Single-slot backward compat: tensor stays unwrapped (not a 1-element list); programmatic list preserved
    (p_single,) = node.apply(base_patcher, enabled=True, reference_pixels=px1)
    att_single = p_single.model._cond_select_options
    assert att_single.reference_pixels is px1
    assert att_single.custom_keep_mask is None
    (p_legacy_list,) = node.apply(base_patcher, enabled=True, reference_pixels=[px1, px2])
    assert p_legacy_list.model._cond_select_options.reference_pixels == [px1, px2]

    # 2. Dual-slot different resolutions -> list fed cleanly to step-ref (QI21/MOSS) and H3 Stage 1 & Stage 2 av_conds
    (p_dual,) = node.apply(
        base_patcher,
        enabled=True,
        mode="priority",
        target_drop_ratio=0.5,
        reference_pixels=px1,
        reference_pixels_2=px2,
    )
    att_dual = p_dual.model._cond_select_options
    assert isinstance(att_dual.reference_pixels, list) and len(att_dual.reference_pixels) == 2
    assert att_dual.reference_pixels[0] is px1 and att_dual.reference_pixels[1] is px2

    ref_lats_2 = [torch.zeros((1, 16, 8, 12)), torch.zeros((1, 16, 12, 8))]
    sref_masks, _ = qfcs.build_step_ref_select_plan(att_dual, ref_lats_2)
    assert len(sref_masks) == 2
    assert sref_masks[0]["orig_tokens"] == 96 and sref_masks[1]["orig_tokens"] == 96

    # H3 Stage 1 (low-res) and Stage 2 (high-res) keyframes both have 2 visual av_conds matching [px1, px2]
    stage1_conds = [
        {"kind": "keyframe", "frame_index": 0, "latent_dims": [1, 24, 1, 16, 24]},
        {"kind": "keyframe", "frame_index": -1, "latent_dims": [1, 24, 1, 16, 24]},
    ]
    stage2_conds = [
        {"kind": "keyframe", "frame_index": 0, "latent_dims": [1, 24, 1, 32, 48]},
        {"kind": "keyframe", "frame_index": -1, "latent_dims": [1, 24, 1, 32, 48]},
    ]
    qfcs.build_av_cond_select_plan(att_dual, stage1_conds, patch_hw=(2, 2))
    qfcs.build_av_cond_select_plan(att_dual, stage2_conds, patch_hw=(2, 2))
    assert all("keep_mask_b64" in c for c in stage1_conds)
    assert all("keep_mask_b64" in c for c in stage2_conds)
    assert len(qfcs.decode_keep_mask_b64(stage1_conds[0]["keep_mask_b64"], 96)) == 96
    assert len(qfcs.decode_keep_mask_b64(stage2_conds[0]["keep_mask_b64"], 384)) == 384

    # Mixed image + video across slots 1 & 2 works without ImageBatch resize conflict
    (p_mix,) = node.apply(base_patcher, enabled=True, mode="priority", target_drop_ratio=0.5, reference_pixels=px1, reference_pixels_2=vid2)
    mix_conds = [
        {"kind": "image", "latent_dims": [1, 24, 1, 16, 24]},
        {"kind": "video", "latent_dims": [1, 24, 2, 16, 16]},
    ]
    qfcs.build_av_cond_select_plan(p_mix.model._cond_select_options, mix_conds, patch_hw=(2, 2))
    assert all("keep_mask_b64" in c for c in mix_conds)

    # 3. All 4 slots wired with distinct resolutions
    (p_quad,) = node.apply(
        base_patcher,
        enabled=True,
        mode="priority",
        target_drop_ratio=0.5,
        reference_pixels=px1,
        reference_pixels_2=px2,
        reference_pixels_3=px3,
        reference_pixels_4=px4,
    )
    att_quad = p_quad.model._cond_select_options
    assert att_quad.reference_pixels == [px1, px2, px3, px4]
    ref_lats_4 = [
        torch.zeros((1, 16, 8, 12)),
        torch.zeros((1, 16, 12, 8)),
        torch.zeros((1, 16, 6, 10)),
        torch.zeros((1, 16, 10, 6)),
    ]
    sref_4, _ = qfcs.build_step_ref_select_plan(att_quad, ref_lats_4)
    assert [m["orig_tokens"] for m in sref_4] == [96, 96, 60, 60]

    # 4. Sparse slots (only _2 -> unwrapped single tensor; _2 + _4 -> ordered 2-element list)
    (p_sparse1,) = node.apply(base_patcher, enabled=True, reference_pixels_2=px2)
    assert p_sparse1.model._cond_select_options.reference_pixels is px2
    (p_sparse2,) = node.apply(base_patcher, enabled=True, reference_pixels_2=px2, reference_pixels_4=px4)
    assert p_sparse2.model._cond_select_options.reference_pixels == [px2, px4]

    # 5. Multi-slot and sparse custom_keep_mask with provider="custom_mask"
    (p_msk_sparse,) = node.apply(base_patcher, enabled=True, provider="custom_mask", custom_keep_mask_3=m3)
    assert p_msk_sparse.model._cond_select_options.custom_keep_mask is m3

    (p_msk_quad,) = node.apply(
        base_patcher,
        enabled=True,
        provider="custom_mask",
        custom_keep_mask=m1,
        custom_keep_mask_2=m2,
        custom_keep_mask_3=m3,
        custom_keep_mask_4=m4,
    )
    att_msk = p_msk_quad.model._cond_select_options
    assert att_msk.custom_keep_mask == [m1, m2, m3, m4]
    msk_4, _ = qfcs.build_step_ref_select_plan(att_msk, ref_lats_4)
    assert len(msk_4) == 4

    # 6. Scheme A positive/negative boundary checks:
    #    - native_mb with all slots empty -> 0-op on pure T2V/T2I, strict fail-closed on non-empty visual conds / ref_latents
    #    - custom_mask with all mask slots empty -> immediate ValueError at apply() AND at plan builders
    #    - slot count mismatch -> ValueError
    (p_t2v,) = node.apply(base_patcher, enabled=True, schedule="prefix_sparse_tail_full", dense_tail_steps=1)
    att_t2v = p_t2v.model._cond_select_options
    assert qfcs.build_av_cond_select_plan(att_t2v, [], patch_hw=(2, 2)) == (None, None)
    assert qfcs.build_step_ref_select_plan(att_t2v, []) == (None, None)
    with pytest.raises(ValueError, match="reference_pixels"):
        qfcs.build_av_cond_select_plan(att_t2v, [dict(stage1_conds[0])], patch_hw=(2, 2))
    with pytest.raises(ValueError, match="reference_pixels"):
        qfcs.build_step_ref_select_plan(att_t2v, ref_lats_2[:1])

    with pytest.raises(ValueError, match="custom_keep_mask"):
        node.apply(base_patcher, enabled=True, provider="custom_mask", reference_pixels_2=px2)
    att_bad_cm = qfcs.CondSelectAttachment(
        config=qfcs.ConditionSelectConfig(enabled=True, provider="custom_mask"),
    )
    with pytest.raises(ValueError, match="custom_keep_mask"):
        qfcs.build_av_cond_select_plan(att_bad_cm, [], patch_hw=(2, 2))
    with pytest.raises(ValueError, match="custom_keep_mask"):
        qfcs.build_step_ref_select_plan(att_bad_cm, [])
    with pytest.raises(ValueError, match="sequence length 2 != visual condition count 3"):
        qfcs.build_step_ref_select_plan(att_dual, ref_lats_4[:3])

    # 7. Edge cases:
    #    (a) enabled=False + provider="custom_mask" + custom_keep_mask=None must NOT be rejected
    (p_cm_off,) = node.apply(base_patcher, enabled=False, provider="custom_mask")
    att_cm_off = p_cm_off.model._cond_select_options
    assert att_cm_off.config.enabled is False
    assert att_cm_off.config.provider == "custom_mask"
    assert att_cm_off.custom_keep_mask is None

    #    (b) select_vlm_vision=True + provider="native_mb" + reference_pixels=None:
    #        pure T2V (visual_indices==[]) safely returns (None, None) with no spurious text_plan,
    #        while non-empty visual_indices strictly raises ValueError.
    (p_vlm_empty,) = node.apply(base_patcher, enabled=True, select_vlm_vision=True, provider="native_mb")
    att_vlm_empty = p_vlm_empty.model._cond_select_options
    tags_5 = torch.tensor([1, 0, 0, 0, 1])
    assert qfcs.build_av_cond_select_plan(
        att_vlm_empty, [], patch_hw=(2, 2), text_token_tags=tags_5, expected_text_len=5
    ) == (None, None)
    with pytest.raises(ValueError, match="reference_pixels"):
        qfcs.build_av_cond_select_plan(
            att_vlm_empty,
            [dict(stage1_conds[0])],
            patch_hw=(2, 2),
            text_token_tags=tags_5,
            expected_text_len=5,
        )

    # 8. Dynamic 5-slot, 12-slot (9 images + 3 videos), and 16-slot collection & numeric ordering
    px_pool = [torch.rand((1, 64 + (i % 4) * 16, 64 + ((i + 1) % 4) * 16, 3), dtype=torch.float32) for i in range(16)]
    vid_pool = [torch.rand((5, 64, 64, 3), dtype=torch.float32) for _ in range(3)]
    msk_pool = [torch.ones((1, 32, 32), dtype=torch.float32) for _ in range(16)]

    # 5-slot mixed (3 images + 1 video + 1 extra image)
    kw_5 = {
        "reference_pixels": px_pool[0],
        "reference_pixels_2": px_pool[1],
        "reference_pixels_3": px_pool[2],
        "reference_pixels_4": vid_pool[0],
        "reference_pixels_5": px_pool[4],
    }
    (p_5,) = node.apply(base_patcher, enabled=True, mode="priority", target_drop_ratio=0.5, **kw_5)
    assert p_5.model._cond_select_options.reference_pixels == [
        px_pool[0], px_pool[1], px_pool[2], vid_pool[0], px_pool[4]
    ]
    conds_5 = [
        {"kind": "image", "latent_dims": [1, 24, 1, 8, 10]},
        {"kind": "image", "latent_dims": [1, 24, 1, 10, 12]},
        {"kind": "image", "latent_dims": [1, 24, 1, 12, 14]},
        {"kind": "video", "latent_dims": [1, 24, 2, 8, 8]},
        {"kind": "image", "latent_dims": [1, 24, 1, 8, 10]},
    ]
    qfcs.build_av_cond_select_plan(p_5.model._cond_select_options, conds_5, patch_hw=(2, 2))
    assert all("keep_mask_b64" in c for c in conds_5)

    # 12-slot MiniMax-H3 max mix (9 images + 3 videos)
    items_12 = px_pool[:9] + vid_pool[:3]
    kw_12 = {"reference_pixels": items_12[0]}
    for idx in range(2, 13):
        kw_12[f"reference_pixels_{idx}"] = items_12[idx - 1]
    (p_12,) = node.apply(base_patcher, enabled=True, mode="priority", target_drop_ratio=0.5, **kw_12)
    assert p_12.model._cond_select_options.reference_pixels == items_12
    conds_12 = [
        {"kind": "image", "latent_dims": [1, 24, 1, 8, 8]} for _ in range(9)
    ] + [
        {"kind": "video", "latent_dims": [1, 24, 2, 8, 8]} for _ in range(3)
    ]
    qfcs.build_av_cond_select_plan(p_12.model._cond_select_options, conds_12, patch_hw=(2, 2))
    assert all("keep_mask_b64" in c for c in conds_12)

    # Full 16-slot pixels & masks (matches engine QF_MAX_STEP_REFS=16)
    kw_16_px = {"reference_pixels": px_pool[0]}
    kw_16_msk = {"custom_keep_mask": msk_pool[0]}
    for idx in range(2, 17):
        kw_16_px[f"reference_pixels_{idx}"] = px_pool[idx - 1]
        kw_16_msk[f"custom_keep_mask_{idx}"] = msk_pool[idx - 1]
    (p_16,) = node.apply(base_patcher, enabled=True, mode="priority", target_drop_ratio=0.5, **kw_16_px)
    assert p_16.model._cond_select_options.reference_pixels == px_pool
    ref_lats_16 = [torch.zeros((1, 16, 4, 4)) for _ in range(16)]
    sref_16, _ = qfcs.build_step_ref_select_plan(p_16.model._cond_select_options, ref_lats_16)
    assert len(sref_16) == 16

    (p_16_m,) = node.apply(base_patcher, enabled=True, provider="custom_mask", **kw_16_msk)
    assert p_16_m.model._cond_select_options.custom_keep_mask == msk_pool
    sref_16_m, _ = qfcs.build_step_ref_select_plan(p_16_m.model._cond_select_options, ref_lats_16)
    assert len(sref_16_m) == 16

    # Sparse slots passed in reverse/non-numeric dict order MUST sort numerically (2 < 5 < 16, NOT "16" < "2")
    (p_sp_px,) = node.apply(
        base_patcher,
        enabled=True,
        reference_pixels_16=px_pool[15],
        reference_pixels_5=px_pool[4],
        reference_pixels_2=px_pool[1],
    )
    assert p_sp_px.model._cond_select_options.reference_pixels == [px_pool[1], px_pool[4], px_pool[15]]

    (p_sp_msk,) = node.apply(
        base_patcher,
        enabled=True,
        provider="custom_mask",
        custom_keep_mask_16=msk_pool[15],
        custom_keep_mask_5=msk_pool[4],
        custom_keep_mask_2=msk_pool[1],
    )
    assert p_sp_msk.model._cond_select_options.custom_keep_mask == [msk_pool[1], msk_pool[4], msk_pool[15]]

    # Out-of-range and unknown slot kwargs fail closed with ValueError (even when value is None)
    for bad_kw in (
        {"reference_pixels_17": px1},
        {"reference_pixels_17": None},
        {"reference_pixels_0": px1},
        {"reference_pixels_1": px1},
        {"custom_keep_mask_17": m1},
        {"custom_keep_mask_0": m1},
        {"custom_keep_mask_1": m1},
        {"foo": px1},
    ):
        with pytest.raises(ValueError, match="unexpected input slot"):
            node.apply(base_patcher, enabled=True, reference_pixels=px1, **bad_kw)


def test_mutation_multi_slot_and_empty_native_guards_killed():
    pkg = _load_plugin_pkg()
    lib = _RecordingLib(version=b"0.0.26")
    base_patcher, _ = _make_rebuild_patcher(pkg, pkg.qf_h3_modelpatcher.QFH3Model, lib)
    px1 = torch.rand((1, 64, 96, 3), dtype=torch.float32)
    px2 = torch.rand((1, 96, 64, 3), dtype=torch.float32)
    m1 = torch.ones((1, 32, 48), dtype=torch.float32)
    m2 = torch.ones((1, 48, 32), dtype=torch.float32)

    def _exec_mutated(label: str, old: str, new: str):
        candidates = [ROOT / sub for sub in LEGACY_TO_SUBMODULES.get("qf_cond_select.py", ())]
        chosen = None
        orig_src = ""
        for cand in candidates:
            if not cand.is_file():
                continue
            txt = cand.read_text(encoding="utf-8")
            if old in txt:
                chosen = cand
                orig_src = txt
                break
        assert chosen is not None, f"mutation {label}: anchor not found in qf_cond_select.py submodules"
        mut_src = orig_src.replace(old, new, 1)
        assert mut_src != orig_src, f"mutation {label}: source unchanged"
        rel_parts = chosen.relative_to(ROOT).with_suffix("").parts
        eff_pkg = ".".join(rel_parts[:-1])
        mod_name = f"{eff_pkg}._qf_cond_select_mut_{label}"
        mod = types.ModuleType(mod_name)
        mod.__file__ = str(chosen)
        mod.__package__ = eff_pkg
        sys.modules[mod_name] = mod
        try:
            exec(compile(mut_src, mod.__file__, "exec"), mod.__dict__)
        finally:
            sys.modules.pop(mod_name, None)
        if not hasattr(mod, "CondSelectAttachment"):
            mod.CondSelectAttachment = pkg.qf_cond_select.CondSelectAttachment
        if not hasattr(mod, "ConditionSelectConfig"):
            mod.ConditionSelectConfig = pkg.qf_cond_select.ConditionSelectConfig
        return mod

    def _oracle_apply_custom_mask_guard(mod):
        raised = False
        try:
            mod.QuantFuncConditionSelect().apply(
                base_patcher, enabled=True, provider="custom_mask", reference_pixels_2=px2
            )
        except ValueError:
            raised = True
        assert raised, "provider='custom_mask' without custom_keep_mask* must raise ValueError"

    def _oracle_av_empty_px_noop(mod):
        att = mod.CondSelectAttachment(
            config=mod.ConditionSelectConfig(enabled=True, provider="native_mb", schedule_mode="prefix_sparse_tail_full", dense_tail_steps=1),
        )
        assert mod.build_av_cond_select_plan(att, [], patch_hw=(2, 2)) == (None, None)

    def _oracle_step_ref_custom_mask_guard(mod):
        att = mod.CondSelectAttachment(
            config=mod.ConditionSelectConfig(enabled=True, provider="custom_mask"),
        )
        raised = False
        try:
            mod.build_step_ref_select_plan(att, [])
        except ValueError:
            raised = True
        assert raised, "build_step_ref_select_plan with provider='custom_mask' and no mask must raise ValueError"

    def _oracle_multi_slot_merge(mod):
        (p_px,) = mod.QuantFuncConditionSelect().apply(
            base_patcher, enabled=True, reference_pixels=px1, reference_pixels_2=px2
        )
        att_px = p_px.model._cond_select_options
        assert isinstance(att_px.reference_pixels, list) and len(att_px.reference_pixels) == 2
        assert att_px.reference_pixels[0] is px1 and att_px.reference_pixels[1] is px2

        (p_msk,) = mod.QuantFuncConditionSelect().apply(
            base_patcher, enabled=True, provider="custom_mask", custom_keep_mask=m1, custom_keep_mask_2=m2
        )
        att_msk = p_msk.model._cond_select_options
        assert isinstance(att_msk.custom_keep_mask, list) and len(att_msk.custom_keep_mask) == 2
        assert att_msk.custom_keep_mask[0] is m1 and att_msk.custom_keep_mask[1] is m2

    def _oracle_unknown_slot_guard(mod):
        raised = False
        try:
            mod.QuantFuncConditionSelect().apply(
                base_patcher, enabled=True, reference_pixels=px1, reference_pixels_17=px2
            )
        except ValueError:
            raised = True
        assert raised, "out-of-range reference_pixels_17 must raise ValueError"

    mutations = (
        (
            "drop_apply_custom_mask_guard",
            '        if enabled and provider == "custom_mask" and merged_msk is None and merged_amsk is None:\n'
            '            raise ValueError(\n'
            '                "QuantFuncConditionSelect: provider=\'custom_mask\' requires custom_keep_mask or custom_audio_keep_mask (MASK); "\n'
            '                "latent fallback is not allowed."\n'
            '            )',
            "        pass",
            _oracle_apply_custom_mask_guard,
            AssertionError,
        ),
        (
            "restore_av_empty_px_block",
            '    elif cfg.provider == "custom_mask" and attachment.custom_keep_mask is None and attachment.custom_audio_keep_mask is None:',
            "    elif attachment.reference_pixels is None and attachment.custom_keep_mask is None:",
            _oracle_av_empty_px_noop,
            ValueError,
        ),
        (
            "drop_step_ref_custom_mask_guard",
            '    if cfg.provider == "custom_mask" and attachment.custom_keep_mask is None:\n'
            '        raise ValueError(\n'
            '            "qf_cond_select: custom_mask provider requires custom_keep_mask (MASK); latent fallback is forbidden"\n'
            '        )',
            "    pass",
            _oracle_step_ref_custom_mask_guard,
            AssertionError,
        ),
        (
            "drop_multi_slot_merge",
            "        px_list = [\n"
            "            p for p in (reference_pixels, *(kwargs.get(name) for name in _cfg._REF_PIXEL_SLOT_NAMES[1:]))\n"
            "            if p is not None\n"
            "        ]\n"
            "        msk_list = [\n"
            "            m for m in (custom_keep_mask, *(kwargs.get(name) for name in _cfg._CUSTOM_MASK_SLOT_NAMES[1:]))\n"
            "            if m is not None\n"
            "        ]",
            "        px_list = [p for p in (reference_pixels,) if p is not None]\n"
            "        msk_list = [m for m in (custom_keep_mask,) if m is not None]",
            _oracle_multi_slot_merge,
            AssertionError,
        ),
        (
            "drop_unknown_slot_guard",
            "        unknown_kwargs = sorted(k for k in kwargs if k not in _cfg._ALLOWED_EXTRA_SLOT_KWARGS)\n"
            "        if unknown_kwargs:\n"
            "            raise ValueError(\n"
            "                f\"QuantFuncConditionSelect: unexpected input slot(s) {unknown_kwargs!r} \"\n"
            "                f\"(allowed extra slots: reference_pixels_2..{_cfg.MAX_REF_SLOTS}, custom_keep_mask_2..{_cfg.MAX_REF_SLOTS}, \"\n"
            "                f\"reference_audio_2..{_cfg.MAX_REF_SLOTS}, custom_audio_keep_mask_2..{_cfg.MAX_REF_SLOTS}).\"\n"
            "            )",
            "        pass",
            _oracle_unknown_slot_guard,
            AssertionError,
        ),
    )

    clean_mod = pkg.qf_cond_select
    for label, old, new, oracle, expected_exc in mutations:
        # Clean production module MUST satisfy the oracle before verifying the mutant kills it.
        oracle(clean_mod)
        mut_mod = _exec_mutated(label, old, new)
        with pytest.raises(expected_exc):
            oracle(mut_mod)


def test_web_cond_select_dynamic_js_syntax_behavior_and_mutations():
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    js_path = ROOT / "web" / "quantfunc_cond_select_dynamic.js"
    src = js_path.read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in src), "web/quantfunc_cond_select_dynamic.js must be pure ASCII"
    assert 'import { app } from "../../scripts/app.js";' in src
    for forbidden in ("/scripts/ui", "/extensions/core/", "widgetInputs.js", ".splice(", ".target_slot", "graph.links"):
        assert forbidden not in src, f"forbidden pattern {forbidden!r} found in {js_path.name}"

    node_bin = shutil.which("node")
    assert node_bin, "node binary is required to verify web/quantfunc_cond_select_dynamic.js"
    chk = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, encoding="utf-8", timeout=15)
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"

    harness = r"""
import assert from "node:assert/strict";

let registeredExt = null;
const appObj = {
  graph: null,
  canvas: { graph: null },
  registerExtension(ext) { registeredExt = ext; },
};
globalThis.__QF_TEST_APP__ = appObj;

const mod = await import("./web/sub/quantfunc_cond_select_dynamic.js");
assert.ok(registeredExt, "extension must register");
assert.equal(registeredExt.name, "QuantFunc.CondSelectDynamicSlots");
assert.equal(mod.MAX_REF_SLOTS, 16);
assert.equal(mod.computeVisibleCount([], 16), 1);
assert.equal(mod.computeVisibleCount([0], 16), 2);
assert.equal(mod.computeVisibleCount([15], 16), 16);

const flush = () => new Promise((r) => setTimeout(r, 0));

// Authentic @comfyorg/litegraph 1.61.13 fixture:
// - NodeInputSlot.link is a dynamic getter backed by graph targetIndex via inputs.indexOf(this)
// - LLink.target_slot setter enforces occupied-target collision rejection
// - node.isInputConnected(i) queries targetIndex directly (zero deprecated slot.link writes)
// - node.removeInput(i) performs atomic captureInputLayout + batch replaceNodeInputs
class FakeLLink {
  constructor(graph, id, type, targetId, targetSlot) {
    this._graph = graph;
    this.id = id;
    this.type = type;
    this.target_id = targetId;
    this._target_slot = targetSlot;
  }
  get target_slot() {
    return this._target_slot;
  }
  set target_slot(nextSlot) {
    const key = `${this.target_id}:${nextSlot}`;
    const existing = this._graph._targetIndex.get(key);
    if (existing !== undefined && existing !== this.id) {
      throw new Error(`occupied-target collision at ${key} (existing=${existing}, incoming=${this.id})`);
    }
    const oldKey = `${this.target_id}:${this._target_slot}`;
    if (this._graph._targetIndex.get(oldKey) === this.id) {
      this._graph._targetIndex.delete(oldKey);
    }
    this._target_slot = nextSlot;
    this._graph._targetIndex.set(key, this.id);
  }
}

class FakeGraph {
  constructor() {
    this._nodes = [];
    this.links = new Map();
    this._targetIndex = new Map();
    this._subgraphs = new Map();
    this._nextNodeId = 1;
    this._nextLinkId = 100;
    this.dirtyCount = 0;
  }
  add(node) {
    if (node.id == null) node.id = this._nextNodeId++;
    node.graph = this;
    this._nodes.push(node);
    return node;
  }
  attachLink(node, slotIndex, type, forcedId = null) {
    const id = forcedId ?? this._nextLinkId++;
    const key = `${node.id}:${slotIndex}`;
    if (this._targetIndex.has(key)) {
      throw new Error(`occupied-target at ${key}`);
    }
    const lk = new FakeLLink(this, id, type, node.id, slotIndex);
    this.links.set(id, lk);
    this._targetIndex.set(key, id);
    return lk;
  }
  detachLinkAt(node, slotIndex) {
    const key = `${node.id}:${slotIndex}`;
    const lid = this._targetIndex.get(key);
    if (lid !== undefined) {
      this._targetIndex.delete(key);
      this.links.delete(lid);
    }
    return lid ?? null;
  }
  getLinkAt(node, slotIndex) {
    const lid = this._targetIndex.get(`${node.id}:${slotIndex}`);
    return lid === undefined ? null : (this.links.get(lid) ?? null);
  }
  replaceNodeInputs(node, nextInputs, survivingLinks) {
    // Atomic batch rebuild of targetIndex + LLink._target_slot (mirrors litegraph replaceNodeInputs)
    for (let i = 0; i < node.inputs.length; i += 1) {
      this._targetIndex.delete(`${node.id}:${i}`);
    }
    node.inputs.splice(0, node.inputs.length, ...nextInputs);
    for (const [slotObj, lk] of survivingLinks) {
      const newIdx = node.inputs.indexOf(slotObj);
      assert.notEqual(newIdx, -1, "surviving linked slot must remain in node.inputs");
      lk._target_slot = newIdx;
      this._targetIndex.set(`${node.id}:${newIdx}`, lk.id);
    }
  }
  setDirtyCanvas() {
    this.dirtyCount += 1;
  }
}

class FakeNodeInputSlot {
  constructor(node, spec) {
    this._node = node;
    this.name = spec.name;
    this.type = spec.type;
    if (spec.shape !== undefined) this.shape = spec.shape;
    if (spec.widget !== undefined) this.widget = spec.widget;
  }
  get link() {
    const idx = this._node.inputs.indexOf(this);
    if (idx === -1 || !this._node.graph) return null;
    const lk = this._node.graph.getLinkAt(this._node, idx);
    return lk ? lk.id : null;
  }
  set link(_v) {
    throw new Error("direct assignment to NodeInputSlot.link is deprecated/forbidden");
  }
}

function makeFullSlotSpecs() {
  const specs = [
    { name: "model", type: "MODEL" },
    { name: "reference_pixels", type: "IMAGE", shape: 7 },
    { name: "custom_keep_mask", type: "MASK", shape: 7 },
    { name: "reference_audio", type: "AUDIO", shape: 7 },
    { name: "custom_audio_keep_mask", type: "MASK", shape: 7 },
  ];
  for (let i = 2; i <= 16; i += 1) {
    specs.push({ name: `reference_pixels_${i}`, type: "IMAGE", shape: 7 });
  }
  for (let i = 2; i <= 16; i += 1) {
    specs.push({ name: `custom_keep_mask_${i}`, type: "MASK", shape: 7 });
  }
  for (let i = 2; i <= 16; i += 1) {
    specs.push({ name: `reference_audio_${i}`, type: "AUDIO", shape: 7 });
  }
  for (let i = 2; i <= 16; i += 1) {
    specs.push({ name: `custom_audio_keep_mask_${i}`, type: "MASK", shape: 7 });
  }
  return specs;
}

function makeNodeClass(comfyClass) {
  function FakeNode(graph) {
    this.id = null;
    this.comfyClass = comfyClass;
    this.type = comfyClass;
    this.graph = null;
    this.inputs = [];
    for (const spec of makeFullSlotSpecs()) {
      this.inputs.push(new FakeNodeInputSlot(this, spec));
    }
    this.widgets = [{ name: "enabled", value: true }, { name: "provider", value: "native_mb" }];
    this.size = [320, 200];
    this.dirtyCount = 0;
    if (graph) graph.add(this);
  }
  FakeNode.prototype.isInputConnected = function (slotIdx) {
    if (!this.graph) return false;
    return this.graph.getLinkAt(this, slotIdx) !== null;
  };
  FakeNode.prototype.getInputLink = function (slotIdx) {
    return this.graph ? this.graph.getLinkAt(this, slotIdx) : null;
  };
  FakeNode.prototype.addInput = function (name, type, extra) {
    const slot = new FakeNodeInputSlot(this, { name, type, ...(extra || {}) });
    this.inputs.push(slot);
    return slot;
  };
  FakeNode.prototype.removeInput = function (idx) {
    if (idx < 0 || idx >= this.inputs.length) return;
    if (this.graph) {
      // captureInputLayout + atomic replaceNodeInputs
      const surviving = [];
      const nextInputs = [];
      for (let i = 0; i < this.inputs.length; i += 1) {
        if (i === idx) {
          this.graph.detachLinkAt(this, i);
          continue;
        }
        const slot = this.inputs[i];
        nextInputs.push(slot);
        const lk = this.graph.getLinkAt(this, i);
        if (lk) surviving.push([slot, lk]);
      }
      this.graph.replaceNodeInputs(this, nextInputs, surviving);
    } else {
      this.inputs.splice(idx, 1);
    }
    this.setDirtyCanvas(true, true);
  };
  FakeNode.prototype.computeSize = function () {
    return [300, 120 + this.inputs.length * 20];
  };
  FakeNode.prototype.setSize = function (sz) {
    this.size = [sz[0], sz[1]];
  };
  FakeNode.prototype.setDirtyCanvas = function () {
    this.dirtyCount += 1;
  };
  FakeNode.prototype.configure = function (info) {
    if (this.graph) {
      for (let i = 0; i < this.inputs.length; i += 1) {
        this.graph.detachLinkAt(this, i);
      }
    }
    this.inputs = info.inputs.map((spec) => new FakeNodeInputSlot(this, spec));
    if (this.graph) {
      for (let t = 0; t < info.inputs.length; t += 1) {
        if (info.inputs[t].link != null) {
          this.graph.attachLink(this, t, info.inputs[t].type, info.inputs[t].link);
        }
      }
    }
    // Mirror @comfyorg/litegraph: fire onConnectionsChange while iterating inputs!
    for (let t = 0; t < this.inputs.length; t += 1) {
      const slot = this.inputs[t];
      assert.equal(slot.name, info.inputs[t].name, "inputs must not shift mid-configure()");
      if (this.isInputConnected(t)) {
        this.onConnectionsChange?.(1, t, true, this.getInputLink(t), slot);
      }
    }
    this.onConfigure?.(info);
  };
  FakeNode.prototype.onNodeCreated = function () {};
  FakeNode.prototype.onConfigure = function () {};
  FakeNode.prototype.onConnectionsChange = function () {};
  return FakeNode;
}

function connectByName(nd, slotName) {
  const idx = nd.inputs.findIndex((s) => s.name === slotName);
  assert.notEqual(idx, -1, `slot ${slotName} must exist before connect`);
  const lk = nd.graph.attachLink(nd, idx, nd.inputs[idx].type);
  nd.onConnectionsChange(1, idx, true, lk, nd.inputs[idx]);
  return lk;
}

function disconnectByName(nd, slotName) {
  const idx = nd.inputs.findIndex((s) => s.name === slotName);
  assert.notEqual(idx, -1, `slot ${slotName} must exist before disconnect`);
  nd.graph.detachLinkAt(nd, idx);
  nd.onConnectionsChange(1, idx, false, null, nd.inputs[idx]);
}

function linkedSlotLink(nd, slotName) {
  const idx = nd.inputs.findIndex((s) => s.name === slotName);
  if (idx === -1) return null;
  return nd.getInputLink(idx);
}

// 1. Non-target node is completely untouched
const OtherClass = makeNodeClass("QuantFuncH3Loader");
const origOtherCreated = OtherClass.prototype.onNodeCreated;
registeredExt.beforeRegisterNodeDef(OtherClass, { name: "QuantFuncH3Loader" });
assert.equal(OtherClass.prototype.onNodeCreated, origOtherCreated);

// 2. Fresh QuantFuncConditionSelect collapses to 5 base inputs (1 IMAGE + 1 MASK + 1 AUDIO + 1 audio MASK)
const CSClass = makeNodeClass("QuantFuncConditionSelect");
registeredExt.beforeRegisterNodeDef(CSClass, { name: "QuantFuncConditionSelect" });
assert.equal(mod.SLOT_GROUPS.length, 4);

const g1 = new FakeGraph();
const node = new CSClass(g1);
const origInputsRef = node.inputs;
node.onNodeCreated();
assert.equal(node.inputs, origInputsRef, "inputs array identity must be preserved for Vue proxy");
assert.deepEqual(node.inputs.map((s) => s.name), [
  "model", "reference_pixels", "custom_keep_mask", "reference_audio", "custom_audio_keep_mask",
]);
assert.equal(node.size[0], 320, "user width preserved");
assert.ok(node.dirtyCount >= 1);

// 3. Output slot change (type === 2) must be ignored completely (no slot changes, no extra dirty)
const dirtyBeforeOut = node.dirtyCount;
const fakeMissingMask = node.inputs.findIndex((s) => s.name === "custom_keep_mask");
g1.attachLink(node, fakeMissingMask, "MASK", 777);
// Firing type=2 (OUTPUT) must NOT grow custom_keep_mask_2!
node.onConnectionsChange(2, 0, true, null, null);
assert.deepEqual(node.inputs.map((s) => s.name), [
  "model", "reference_pixels", "custom_keep_mask", "reference_audio", "custom_audio_keep_mask",
]);
assert.equal(node.dirtyCount, dirtyBeforeOut);
g1.detachLinkAt(node, fakeMissingMask);

// 4. Scenario B: connect custom_keep_mask FIRST, then reference_pixels, then reference_pixels_2
//    -> zero MASK->IMAGE hijacking; custom_keep_mask stays stably connected at index 2 with its exact MASK link!
const mskLk0 = connectByName(node, "custom_keep_mask");
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.id, mskLk0.id);
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.type, "MASK");
assert.deepEqual(node.inputs.map((s) => s.name), [
  "model", "reference_pixels", "custom_keep_mask", "reference_audio", "custom_audio_keep_mask", "custom_keep_mask_2",
]);

const pxLk0 = connectByName(node, "reference_pixels");
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.id, mskLk0.id);
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.type, "MASK");
assert.equal(linkedSlotLink(node, "reference_pixels")?.id, pxLk0.id);
assert.equal(linkedSlotLink(node, "reference_pixels_2"), null);
assert.ok(node.inputs.some((s) => s.name === "reference_pixels_2"));

const pxLk1 = connectByName(node, "reference_pixels_2");
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.id, mskLk0.id);
assert.equal(linkedSlotLink(node, "reference_pixels_2")?.id, pxLk1.id);
assert.ok(node.inputs.some((s) => s.name === "reference_pixels_3"));

// 5. Independent custom_keep_mask 1..16 growth (pxCount < mskCount) and full collapse
for (let i = 2; i <= 16; i += 1) {
  const lk = connectByName(node, `custom_keep_mask_${i}`);
  assert.equal(linkedSlotLink(node, `custom_keep_mask_${i}`)?.id, lk.id);
}
assert.equal(node.inputs.filter((s) => s.name.startsWith("custom_keep_mask")).length, 16);
assert.equal(node.inputs.filter((s) => s.name.startsWith("reference_pixels")).length, 3);
assert.equal(linkedSlotLink(node, "reference_pixels_2")?.id, pxLk1.id);

for (let i = 16; i >= 2; i -= 1) {
  disconnectByName(node, `custom_keep_mask_${i}`);
}
await flush();
assert.equal(node.inputs.filter((s) => s.name.startsWith("custom_keep_mask")).length, 2);
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.id, mskLk0.id);
assert.equal(linkedSlotLink(node, "reference_pixels_2")?.id, pxLk1.id);

// 5b. Independent reference_audio and custom_audio_keep_mask 1..16 growth & collapse
const audLk0 = connectByName(node, "reference_audio");
assert.equal(linkedSlotLink(node, "reference_audio")?.id, audLk0.id);
assert.equal(linkedSlotLink(node, "reference_audio")?.type, "AUDIO");
assert.ok(node.inputs.some((s) => s.name === "reference_audio_2"));
for (let i = 2; i <= 16; i += 1) {
  const lk = connectByName(node, `reference_audio_${i}`);
  assert.equal(linkedSlotLink(node, `reference_audio_${i}`)?.id, lk.id);
}
assert.equal(node.inputs.filter((s) => s.name.startsWith("reference_audio")).length, 16);
for (let i = 16; i >= 1; i -= 1) {
  disconnectByName(node, i === 1 ? "reference_audio" : `reference_audio_${i}`);
}
await flush();
assert.equal(node.inputs.filter((s) => s.name.startsWith("reference_audio")).length, 1);

const amskLk0 = connectByName(node, "custom_audio_keep_mask");
assert.equal(linkedSlotLink(node, "custom_audio_keep_mask")?.id, amskLk0.id);
assert.ok(node.inputs.some((s) => s.name === "custom_audio_keep_mask_2"));
disconnectByName(node, "custom_audio_keep_mask");
await flush();
assert.equal(node.inputs.filter((s) => s.name.startsWith("custom_audio_keep_mask")).length, 1);

// 6. Grow reference_pixels up to 16 (stopping cleanly at 16, no _17), then collapse back to 3 connected + 1 empty
for (let i = 3; i <= 16; i += 1) {
  connectByName(node, `reference_pixels_${i}`);
}
assert.equal(node.inputs.filter((s) => s.name.startsWith("reference_pixels")).length, 16);
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.id, mskLk0.id);
for (let i = 16; i >= 4; i -= 1) {
  disconnectByName(node, `reference_pixels_${i}`);
}
await flush();
assert.equal(node.inputs.filter((s) => s.name.startsWith("reference_pixels")).length, 4);
assert.ok(node.inputs.some((s) => s.name === "reference_pixels_4"));
assert.equal(linkedSlotLink(node, "custom_keep_mask")?.id, mskLk0.id);

// 7. Sparse wire-swap on reference_pixels_3 while _2 is empty preserves _3 connected
disconnectByName(node, "reference_pixels_2");
await flush();
assert.ok(node.inputs.some((s) => s.name === "reference_pixels_4"));
disconnectByName(node, "reference_pixels_3");
const swappedLk = connectByName(node, "reference_pixels_3");
await flush();
assert.equal(linkedSlotLink(node, "reference_pixels_3")?.id, swappedLk.id);
assert.ok(node.inputs.some((s) => s.name === "reference_pixels_4"));

// 8. Scenario A: Legacy multi-ref saved JSON restore (configure + afterConfigureGraph)
//    Old saved JSON has no audio slots; after sync, 6 surviving inputs stay in-place with
//    residual_threshold.target_slot === 5, and reference_audio + custom_audio_keep_mask append at [6, 7] (8 total).
const gSaved = new FakeGraph();
const nSaved = new CSClass(gSaved);
nSaved.onNodeCreated();
nSaved.configure({
  inputs: [
    { name: "model", type: "MODEL", link: 13 },
    { name: "reference_pixels", type: "IMAGE", shape: 7, link: 14 },
    { name: "custom_keep_mask", type: "MASK", shape: 7, link: null },
    { name: "reference_pixels_2", type: "IMAGE", shape: 7, link: 15 },
    { name: "reference_pixels_3", type: "IMAGE", shape: 7, link: null },
    { name: "reference_pixels_4", type: "IMAGE", shape: 7, link: null },
    { name: "custom_keep_mask_2", type: "MASK", shape: 7, link: null },
    { name: "custom_keep_mask_3", type: "MASK", shape: 7, link: null },
    { name: "custom_keep_mask_4", type: "MASK", shape: 7, link: null },
    { name: "residual_threshold", type: "FLOAT", widget: { name: "residual_threshold" }, link: 99 },
  ],
});
appObj.graph = gSaved;
appObj.canvas.graph = null;
registeredExt.afterConfigureGraph();
await flush();
assert.deepEqual(nSaved.inputs.map((s) => s.name), [
  "model", "reference_pixels", "custom_keep_mask",
  "reference_pixels_2", "reference_pixels_3", "residual_threshold",
  "reference_audio", "custom_audio_keep_mask",
]);
assert.equal(linkedSlotLink(nSaved, "model")?.id, 13);
assert.equal(linkedSlotLink(nSaved, "reference_pixels")?.id, 14);
assert.equal(linkedSlotLink(nSaved, "custom_keep_mask"), null);
assert.equal(linkedSlotLink(nSaved, "reference_pixels_2")?.id, 15);
assert.equal(linkedSlotLink(nSaved, "reference_pixels_2")?.target_slot, 3);
assert.equal(linkedSlotLink(nSaved, "residual_threshold")?.id, 99);
assert.equal(linkedSlotLink(nSaved, "residual_threshold")?.target_slot, 5);

// 9. afterConfigureGraph covers app.canvas.graph !== app.graph + nested _subgraphs with cycle guard
const gCanvas = new FakeGraph();
const nCanvas = new CSClass(gCanvas);
const gSub1 = new FakeGraph();
const nSub1 = new CSClass(gSub1);
const gSub2 = new FakeGraph();
const nSub2 = new CSClass(gSub2);
gCanvas._subgraphs.set("sub1", gSub1);
gSub1._subgraphs.set("sub2", gSub2);
// Intentional cycle back to root and self to prove visited guard prevents infinite recursion!
gSub2._subgraphs.set("cycle_root", gCanvas);
gSub2._subgraphs.set("cycle_self", gSub2);
appObj.graph = gSaved;
appObj.canvas.graph = gCanvas;
registeredExt.afterConfigureGraph();
const expectedIdleSlots = [
  "model", "reference_pixels", "custom_keep_mask", "reference_audio", "custom_audio_keep_mask",
];
assert.deepEqual(nCanvas.inputs.map((s) => s.name), expectedIdleSlots);
assert.deepEqual(nSub1.inputs.map((s) => s.name), expectedIdleSlots);
assert.deepEqual(nSub2.inputs.map((s) => s.name), expectedIdleSlots);

// 10. Prototype pollution negative test on minimal classic stub (no isInputConnected, plain links={})
const plainGraph = { links: {}, setDirtyCanvas() {} };
const protoNode = {
  comfyClass: "QuantFuncConditionSelect",
  graph: plainGraph,
  inputs: [
    { name: "model", type: "MODEL", link: 1 },
    { name: "reference_pixels", type: "IMAGE", link: "__proto__" },
    { name: "reference_pixels_2", type: "IMAGE", link: null },
    { name: "custom_keep_mask", type: "MASK", link: null },
  ],
  addInput(name, type, extra) { this.inputs.push({ name, type, link: null, ...(extra || {}) }); },
  removeInput(idx) { this.inputs.splice(idx, 1); },
};
mod.syncDynamicSlots(protoNode);
assert.equal(({}).target_slot, undefined, "Object.prototype must never be polluted");
assert.equal(Object.prototype.target_slot, undefined);
assert.deepEqual(protoNode.inputs.map((s) => s.name), expectedIdleSlots);

// 11. queueMicrotask absent fallback branch still collapses cleanly synchronously
const savedQM = globalThis.queueMicrotask;
globalThis.queueMicrotask = undefined;
try {
  const gSync = new FakeGraph();
  const nSync = new CSClass(gSync);
  nSync.onNodeCreated();
  connectByName(nSync, "reference_pixels");
  assert.ok(nSync.inputs.some((s) => s.name === "reference_pixels_2"));
  disconnectByName(nSync, "reference_pixels");
  assert.deepEqual(nSync.inputs.map((s) => s.name), expectedIdleSlots);
} finally {
  globalThis.queueMicrotask = savedQM;
}

console.log(JSON.stringify({ ok: true }));
"""

    def _run_js(js_src: str):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "package.json").write_text('{"type": "module"}\n', encoding="utf-8")
            (root / "scripts").mkdir()
            (root / "web" / "sub").mkdir(parents=True)
            (root / "scripts" / "app.js").write_text(
                "export const app = globalThis.__QF_TEST_APP__;\n",
                encoding="utf-8",
            )
            (root / "web" / "sub" / "quantfunc_cond_select_dynamic.js").write_text(js_src, encoding="utf-8")
            (root / "run.mjs").write_text(harness, encoding="utf-8")
            return subprocess.run(
                [node_bin, str(root / "run.mjs")],
                cwd=str(root),
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )

    proc = _run_js(src)
    assert proc.returncode == 0, f"JS harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True

    js_mutations = (
        ("drop_target_node_filter", "if (nodeData?.name !== TARGET_NODE) return;", "// removed"),
        ("drop_max_slots_cap", "return Math.min(lastConnected + 2, maxSlots);", "return lastConnected + 2;"),
        ("drop_configuring_guard", "CONFIGURING.add(this);", "// removed"),
        ("drop_output_type_filter", "(type === undefined || type === INPUT_SLOT_TYPE)", "true"),
        ("drop_subgraph_recursion", "for (const sub of iterCollection(graph._subgraphs)) {", "if (false) for (const sub of iterCollection(graph._subgraphs)) {"),
        (
            "drop_audio_slot_group",
            '  { key: "reference_audio", type: "AUDIO", slots: AUDIO_SLOTS, index: new Map(AUDIO_SLOTS.map((name, idx) => [name, idx])) },\n',
            "",
        ),
    )
    for label, old, new in js_mutations:
        assert old in src, f"JS mutation {label}: anchor missing"
        mut_proc = _run_js(src.replace(old, new, 1))
        assert mut_proc.returncode != 0, f"JS mutation {label} unexpectedly passed harness"


def _make_stub_model(cls, lib: _RecordingLib):
    obj = cls.__new__(cls)
    torch.nn.Module.__init__(obj)
    obj._qf = _FakeLazyEngine(lib)
    obj._ctx_key_assigner = types.SimpleNamespace(
        _uuid_to_key={}, reset=lambda: None, key=lambda _u=None: 0
    )
    obj._num_steps = 8
    obj._max_ctx_seq = 0
    obj._min_ctx_seq = None
    obj._step_cache = 0.0
    obj._block_cache = 0.0
    obj._attn_backend = "i4xi8"
    obj._sol_tau = 1.0
    obj._sol_options = None
    obj._video_enhance = False
    obj._cond_select_options = None
    obj._active_cond_select_options = None
    obj._has_active_cond_select = False
    obj._step_i = 0
    obj._sess_denoise = 0
    obj._kf_keep = []
    obj._bound_payload = {}
    obj._sample_sigmas = [1.0, 0.5, 0.0]
    obj.latent_format = types.SimpleNamespace(spacial_downscale_ratio=8)
    obj.model_sampling = types.SimpleNamespace(shift=1.0, audio_shift=1.0)
    return obj


def test_patcher_h3_and_h3_image_wiring_and_version_guards():
    pkg = _load_plugin_pkg()

    lib = _RecordingLib(version=b"0.0.26")
    h3 = _make_stub_model(pkg.qf_h3_modelpatcher.QFH3Model, lib)
    h3._audio_enhance = False
    h3._num_frames = 17
    h3._fps = 24.0
    h3._frozen_av_template = None
    h3._run_audio_cond_noise_aug = None
    h3._run_seen_audio_split = False

    img_px = torch.rand((1, 128, 128, 3), dtype=torch.float32)
    vid_px = torch.rand((5, 128, 128, 3), dtype=torch.float32)
    tags = torch.tensor([1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1])
    att = qfcs.CondSelectAttachment(
        config=qfcs.ConditionSelectConfig(
            enabled=True,
            mode="priority",
            target_drop_ratio=0.5,
            schedule_mode="prefix_sparse_tail_full",
            dense_tail_steps=2,
            select_vlm_vision=True,
        ),
        reference_pixels=[img_px, vid_px],
    )
    h3._max_ctx_seq = 12
    h3._min_ctx_seq = 12

    x_vid = torch.zeros((1, 24, 5, 16, 16), dtype=torch.bfloat16)
    x_aud = torch.zeros((1, 8, 4, 24), dtype=torch.bfloat16)
    vemb = torch.zeros((1, 12, 64), dtype=torch.bfloat16)
    ref_img_lat = torch.zeros((1, 24, 1, 16, 16), dtype=torch.bfloat16)
    ref_vid_lat = torch.zeros((1, 24, 2, 16, 16), dtype=torch.bfloat16)
    ref_aud_lat = torch.zeros((1, 8, 4, 24), dtype=torch.bfloat16)
    av_payload = {
        "refs": [
            {"kind": "image", "latent": ref_img_lat},
            {"kind": "audio", "audio_latent": ref_aud_lat},
            {"kind": "video", "latent": ref_vid_lat},
        ],
        "text_token_tags": tags,
    }
    h3._capture_cond_select_options({"qf_cond_select": att})
    h3._begin(x_vid, x_aud, vemb, av_payload=av_payload)

    opts = lib.begin_opts[-1]
    assert opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
    avc = opts["av_conds"]
    assert "keep_mask_b64" in avc[0]
    assert "keep_mask_b64" not in avc[1]
    assert "keep_mask_b64" in avc[2]
    assert len(qfcs.decode_keep_mask_b64(avc[0]["keep_mask_b64"], 64)) == 64
    assert len(qfcs.decode_keep_mask_b64(avc[2]["keep_mask_b64"], 128)) == 128
    tkp = opts["text_keep_plan"]
    assert tkp["orig_len"] == 12 and tkp["already_compacted"] is False
    assert len(qfcs.decode_keep_mask_b64(tkp["keep_mask_b64"], 12)) == 12

    h3._min_ctx_seq = 6
    h3._max_ctx_seq = 12
    h3._begin(x_vid, x_aud, vemb, av_payload=av_payload)
    assert "text_keep_plan" not in lib.begin_opts[-1]

    # H3 enabled=False is strict 0-op
    att_off = qfcs.CondSelectAttachment(config=qfcs.ConditionSelectConfig(enabled=False))
    h3._capture_cond_select_options({"qf_cond_select": att_off})
    h3._begin(x_vid, x_aud, vemb, av_payload=av_payload)
    off_opts = lib.begin_opts[-1]
    assert "cond_select_schedule" not in off_opts and "text_keep_plan" not in off_opts
    assert all("keep_mask_b64" not in c for c in off_opts["av_conds"])

    # Missing pixels fails closed even bypassing node apply()
    att_bad = qfcs.CondSelectAttachment(config=qfcs.ConditionSelectConfig(enabled=True))
    h3._capture_cond_select_options({"qf_cond_select": att_bad})
    with pytest.raises(ValueError, match="reference_pixels"):
        h3._begin(x_vid, x_aud, vemb, av_payload=av_payload)

    # H3 version gate: 0.0.25, b"dev-snapshot", and missing qf_version all fail CLOSED
    for bad_lib in (
        _RecordingLib(version=b"0.0.25"),
        _RecordingLib(version=b"dev-snapshot"),
        _RecordingLib(version=b""),
        _MissingVersionLib(),
    ):
        h3_bad = _make_stub_model(pkg.qf_h3_modelpatcher.QFH3Model, bad_lib)
        h3_bad._audio_enhance = False
        h3_bad._num_frames = 17
        h3_bad._fps = 24.0
        h3_bad._frozen_av_template = None
        h3_bad._run_audio_cond_noise_aug = None
        h3_bad._run_seen_audio_split = False
        h3_bad._max_ctx_seq = 12
        h3_bad._min_ctx_seq = 12
        h3_bad._capture_cond_select_options({"qf_cond_select": att})
        with pytest.raises(RuntimeError, match="0.0.26"):
            h3_bad._begin(x_vid, x_aud, vemb, av_payload=av_payload)

    # 2) QFH3ImageModel: visual keep_mask_b64, VLM vision equal-len vs mismatch-len, enabled=False 0-op, version gate
    h3img = _make_stub_model(pkg.qf_h3_image_modelpatcher.QFH3ImageModel, lib)
    h3img._bound_payload = {"refs": [{"kind": "image", "latent": ref_img_lat}], "text_token_tags": tags}
    h3img._max_ctx_seq = 12
    h3img._min_ctx_seq = 12
    h3img._capture_cond_select_options(
        {"qf_cond_select": qfcs.CondSelectAttachment(
            config=qfcs.ConditionSelectConfig(
                enabled=True,
                mode="priority",
                target_drop_ratio=0.5,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=2,
                select_vlm_vision=True,
            ),
            reference_pixels=img_px,
        )}
    )
    h3img._begin(torch.zeros((1, 24, 1, 16, 16)), torch.zeros((1, 12, 64)))
    img_opts = lib.begin_opts[-1]
    assert len(qfcs.decode_keep_mask_b64(img_opts["av_conds"][0]["keep_mask_b64"], 64)) == 64
    assert img_opts["text_keep_plan"]["orig_len"] == 12
    assert img_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}

    h3img._min_ctx_seq = 7
    h3img._max_ctx_seq = 12
    h3img._begin(torch.zeros((1, 24, 1, 16, 16)), torch.zeros((1, 12, 64)))
    assert "text_keep_plan" not in lib.begin_opts[-1]

    h3img._capture_cond_select_options({"qf_cond_select": att_off})
    h3img._begin(torch.zeros((1, 24, 1, 16, 16)), torch.zeros((1, 12, 64)))
    assert "cond_select_schedule" not in lib.begin_opts[-1]
    assert "keep_mask_b64" not in lib.begin_opts[-1]["av_conds"][0]

    for bad_lib in (_RecordingLib(version=b"0.0.25"), _RecordingLib(version=b"dev-snapshot")):
        h3img_old = _make_stub_model(pkg.qf_h3_image_modelpatcher.QFH3ImageModel, bad_lib)
        h3img_old._bound_payload = {"refs": [{"kind": "image", "latent": ref_img_lat}]}
        h3img_old._capture_cond_select_options(
            {"qf_cond_select": qfcs.CondSelectAttachment(
                config=qfcs.ConditionSelectConfig(enabled=True), reference_pixels=img_px
            )}
        )
        with pytest.raises(RuntimeError, match="0.0.26"):
            h3img_old._begin(torch.zeros((1, 24, 1, 16, 16)), torch.zeros((1, 8, 64)))


def test_patcher_qi21_moss_reopen_0op_and_unsupported_session_guards():
    pkg = _load_plugin_pkg()
    lib = _RecordingLib(version=b"0.0.26")
    px = torch.rand((1, 128, 128, 3), dtype=torch.float32)
    ref_lat = torch.zeros((1, 16, 12, 16), dtype=torch.bfloat16)

    for cls, extra_init in (
        (pkg.qf_qwenimage21_modelpatcher.QFQwenImage21Model, {"_run_has_refs": True, "_run_batch": 1, "_run_single_cond_group": True}),
        (pkg.qf_moss_modelpatcher.QFMossImageModel, {"_run_ref_latents_method": None, "_run_rope_options": None, "_ctx_biases_by_key": {}, "_ctx_bias_digests": {}, "_bound_bias_digests": {}}),
    ):
        m = _make_stub_model(cls, lib)
        for k, v in extra_init.items():
            setattr(m, k, v)
        att = qfcs.CondSelectAttachment(
            config=qfcs.ConditionSelectConfig(
                enabled=True,
                mode="priority",
                target_drop_ratio=0.5,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=4,
            ),
            reference_pixels=px,
        )
        m._prepare_begin_context(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)), {"qf_cond_select": att}, {"ref_latents": [ref_lat]})
        m._begin(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)))
        opts = lib.begin_opts[-1]
        if getattr(m, "_HAS_EXACT_PREFIX_CACHE", False):
            # Sacrosanct Invariant S-1: Qwen-Image-2.1 clamps explicit schedule -> ('static', 0) (omitted on wire).
            assert "cond_select_schedule" not in opts
        else:
            assert opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 4}
        srefs = opts["step_ref_keep_masks"]
        assert len(srefs) == 1 and srefs[0]["orig_tokens"] == 192
        assert sum(qfcs.decode_keep_mask_b64(srefs[0]["keep_mask_b64"], 192, max_tokens=qfcs.MAX_STEP_REF_MASK_TOKENS)) == 96

        # enabled=False is strict 0-op even with ref_latents
        att_off = qfcs.CondSelectAttachment(config=qfcs.ConditionSelectConfig(enabled=False))
        m._prepare_begin_context(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)), {"qf_cond_select": att_off}, {"ref_latents": [ref_lat]})
        m._begin(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)))
        assert "step_ref_keep_masks" not in lib.begin_opts[-1]
        assert "cond_select_schedule" not in lib.begin_opts[-1]

        # Fresh T2I (no ref_latents recorded) is 0-op
        m._reset_run_cond_state()
        m._prepare_begin_context(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)), {"qf_cond_select": att}, {})
        m._begin(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)))
        assert "step_ref_keep_masks" not in lib.begin_opts[-1]
        assert "cond_select_schedule" not in lib.begin_opts[-1]

        # Missing pixels with ref_latents present fails closed
        att_missing = qfcs.CondSelectAttachment(config=qfcs.ConditionSelectConfig(enabled=True))
        m._prepare_begin_context(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)), {"qf_cond_select": att_missing}, {"ref_latents": [ref_lat]})
        with pytest.raises(ValueError, match="reference_pixels"):
            m._begin(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)))

        # < (0,0,26) & unparseable versions fail closed on both QI21 and MOSS when ref_latents present
        for bad_lib in (_RecordingLib(version=b"0.0.25"), _RecordingLib(version=b"dev-snapshot")):
            m_old = _make_stub_model(cls, bad_lib)
            for k, v in extra_init.items():
                setattr(m_old, k, v)
            m_old._prepare_begin_context(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)), {"qf_cond_select": att}, {"ref_latents": [ref_lat]})
            with pytest.raises(RuntimeError, match="0.0.26"):
                m_old._begin(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)))

    # MOSS split-CFG bias_changed=True reopen where negative branch omits ref_latents retains cached _begin_ref_latents
    moss = _make_stub_model(pkg.qf_moss_modelpatcher.QFMossImageModel, lib)
    for k, v in (
        ("_run_ref_latents_method", None),
        ("_run_rope_options", None),
        ("_ctx_biases_by_key", {}),
        ("_ctx_bias_digests", {}),
        ("_bound_bias_digests", {}),
    ):
        setattr(moss, k, v)
    att = qfcs.CondSelectAttachment(
        config=qfcs.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5, schedule_mode="prefix_sparse_tail_full", dense_tail_steps=2),
        reference_pixels=px,
    )
    moss._prepare_begin_context(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)), {"qf_cond_select": att}, {"ref_latents": [ref_lat]})
    moss._begin(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)))
    # Reopen pass on negative branch (bias_changed=True, kwargs omits ref_latents): must keep step_ref_keep_masks!
    moss._prepare_begin_context(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)), {"qf_cond_select": att}, {})
    moss._begin(torch.zeros((1, 16, 12, 16)), torch.zeros((1, 8, 64)))
    assert "step_ref_keep_masks" in lib.begin_opts[-1]
    assert lib.begin_opts[-1]["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}

    # Unsupported _SUPPORTS_COND_SELECT=False models (Krea2, Wan2.2) refuse cond-select opts in _open_native_session
    for unsup_cls, tag in (
        (pkg.qf_krea2_modelpatcher.QFKrea2Model, "krea2"),
        (pkg.qf_wan_modelpatcher.QFWan22A14BModel, "wan"),
        (pkg.qf_wan_modelpatcher.QFWan22TI2VModel, "wan"),
    ):
        unsup = _make_stub_model(unsup_cls, lib)
        with pytest.raises(RuntimeError, match="not supported"):
            unsup._open_native_session(tag, (1, 8, 64), 0, 512, 512, {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}})

    # LTX / LTX-AV accept cond-select opts on engine >= 0.0.30 and fail closed on engine < 0.0.30
    old_lib = _RecordingLib(version="0.0.29")
    for ltx_cls, tag in (
        (pkg.qf_ltx_modelpatcher.QFLTXModel, "LTX"),
        (pkg.qf_ltx_modelpatcher.QFLTXAVModel, "LTX-AV"),
    ):
        m_ok = _make_stub_model(ltx_cls, _RecordingLib(version="0.0.30"))
        m_ok._open_native_session(tag, (1, 8, 64), 0, 512, 512, {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}})
        m_old = _make_stub_model(ltx_cls, old_lib)
        with pytest.raises(RuntimeError, match="0.0.30"):
            m_old._open_native_session(tag, (1, 8, 64), 0, 512, 512, {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}})


def test_native_lora_scope_node_and_engine_version_gate(monkeypatch):
    pkg = _load_plugin_pkg()
    lora_cls = pkg.NODE_CLASS_MAPPINGS["QuantFuncNativeLoRA"]
    it = lora_cls.INPUT_TYPES()
    assert it["optional"]["scope"][0] == ["auto", "all", "ref_visual_only", "ref_audio_only"]
    assert it["optional"]["scope"][1]["default"] == "auto"

    with tempfile.TemporaryDirectory() as td:
        lora_file = Path(td) / "demo_h3.safetensors"
        _write_safetensors(
            lora_file,
            {"blocks.0.attn.to_q.lora_A.weight": torch.zeros((8, 16), dtype=torch.float16)},
            {"gazer": "codec"},
        )
        stacks_seen = []

        def fake_rebuild(stack):
            out_m = types.SimpleNamespace(adopt_session_dials_from=lambda _s: None)
            out_p = _DummyPatcher(out_m)
            setattr(out_m, pkg.qf_modelpatcher.QF_LORA_REBUILD_ATTR, fake_rebuild)
            setattr(out_m, pkg.qf_modelpatcher.QF_LORA_STACK_ATTR, list(stack))
            out_p.adopt_comfy_state_from = lambda src: out_p
            stacks_seen.append([dict(e) for e in stack])
            return out_p

        model = _DummyPatcher(types.SimpleNamespace())
        setattr(model.model, pkg.qf_modelpatcher.QF_LORA_REBUILD_ATTR, fake_rebuild)
        setattr(model.model, pkg.qf_modelpatcher.QF_LORA_STACK_ATTR, [])
        monkeypatch.setattr(pkg, "_resolve_lora", lambda _n: str(lora_file))
        monkeypatch.setattr(lora_cls, "_refuse_foreign_lora_format", classmethod(lambda cls, p: None))
        monkeypatch.setattr(lora_cls, "_preflight_lora_compatibility", classmethod(lambda cls, p, m: None))

        node = lora_cls()
        node.apply(model, "demo.safetensors", 0.8)
        assert stacks_seen[-1] == [{"path": str(lora_file), "scale": 0.8}]

        node.apply(model, "demo.safetensors", 0.8, scope="ref_visual_only")
        assert stacks_seen[-1] == [{"path": str(lora_file), "scale": 0.8, "scope": "ref_visual_only"}]

        node.apply(model, "demo.safetensors", 0.8, scope="ref_audio_only")
        assert stacks_seen[-1] == [{"path": str(lora_file), "scale": 0.8, "scope": "ref_audio_only"}]

        node.apply(model, "demo.safetensors", 0.8, scope="all")
        assert stacks_seen[-1] == [{"path": str(lora_file), "scale": 0.8, "scope": "all"}]

        with pytest.raises(ValueError, match="invalid scope"):
            node.apply(model, "demo.safetensors", 0.8, scope="bogus")

    lib26 = _RecordingLib(version=b"quantfunc 0.0.26")
    h26 = qfe.QFEngineHandle(lib26, ctypes.c_void_p(0x1111))
    h26.set_loras([
        {"path": "/a.safetensors", "scale": 1.0},
        {"path": "/b.safetensors", "scale": 0.7, "scope": "ref_visual_only"},
    ])
    assert lib26.lora_calls[-1] == [
        {"path": "/a.safetensors", "scale": 1.0},
        {"path": "/b.safetensors", "scale": 0.7, "scope": "ref_visual_only"},
    ]
    # ref_audio_only requires >= 0.0.27; 0.0.26 fails CLOSED
    with pytest.raises(RuntimeError, match="0.0.27"):
        h26.set_loras([{"path": "/a.safetensors", "scale": 0.5, "scope": "ref_audio_only"}])

    lib27 = _RecordingLib(version=b"quantfunc 0.0.27")
    h27 = qfe.QFEngineHandle(lib27, ctypes.c_void_p(0x1112))
    h27.set_loras([
        {"path": "/a.safetensors", "scale": 1.0, "scope": "ref_visual_only"},
        {"path": "/b.safetensors", "scale": 0.6, "scope": "ref_audio_only"},
    ])
    assert lib27.lora_calls[-1] == [
        {"path": "/a.safetensors", "scale": 1.0, "scope": "ref_visual_only"},
        {"path": "/b.safetensors", "scale": 0.6, "scope": "ref_audio_only"},
    ]

    # 0.0.25 (including historical "1.0.0-pc" placeholder) and missing/unparseable versions:
    # auto/all succeed safely without "scope"; ref_visual_only/ref_only fail CLOSED
    for bad_lib in (
        _RecordingLib(version=b"0.0.25"),
        _RecordingLib(version=b"1.0.0-pc"),
        _RecordingLib(version=b"dev-build"),
        _RecordingLib(version=b"1.0.0-pc-dirty"),
        _RecordingLib(version=b"dev-snapshot"),
        _RecordingLib(version=b""),
        _MissingVersionLib(),
    ):
        h_old = qfe.QFEngineHandle(bad_lib, ctypes.c_void_p(0x2222))
        h_old.set_loras([{"path": "/a.safetensors", "scale": 0.9, "scope": "all"}])
        assert bad_lib.lora_calls[-1] == [{"path": "/a.safetensors", "scale": 0.9}]

        for gated_scope in ("ref_visual_only", "ref_only"):
            with pytest.raises(RuntimeError, match="0.0.26"):
                h_old.set_loras([{"path": "/b.safetensors", "scale": 0.5, "scope": gated_scope}])

    with pytest.raises(ValueError, match="invalid LoRA scope"):
        h26.set_loras([{"path": "/c.safetensors", "scale": 1.0, "scope": "unknown"}])


def test_lora_convert_preserves_gazer_alpha_and_ff_net():
    import scripts.qf_lora_convert as conv  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.safetensors"
        dst = Path(td) / "out.safetensors"
        _write_safetensors(
            src,
            {
                "lora_unet_blocks_0_ff_net_0_proj.lora_down.weight": torch.zeros((8, 16), dtype=torch.float16),
                "lora_unet_blocks_0_ff_net_0_proj.lora_up.weight": torch.zeros((32, 8), dtype=torch.float16),
                "lora_unet_blocks_0_ff_net_0_proj.alpha": torch.tensor(64.0, dtype=torch.float32),
            },
            {"gazer": "codec", "lora_alpha": "64"},
        )
        conv.convert_file(str(src), str(dst), verbose=False)
        meta, header = _read_safetensors_meta_and_keys(dst)
        assert meta.get("gazer") == "codec"
        assert meta.get("lora_alpha") == "64"
        assert "blocks.0.ff.net.0.proj.lora_A.weight" in header
        assert "blocks.0.ff.net.0.proj.lora_B.weight" in header
        assert "blocks.0.ff.net.0.proj.alpha" in header


# ---------------------------------------------------------------------------
# M-U1: Mutation Self-Checks (verify hygiene and hardcoded checks can fail!)
# ---------------------------------------------------------------------------


def test_mutation_banned_term_and_unlisted_constant_detected():
    tests_dir = str(ROOT / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import _banned_terms as bt  # noqa: PLC0415
    import no_hardcoded_values_test as nhv  # noqa: PLC0415
    import public_opsec_ip_hygiene_test as opsec  # noqa: PLC0415

    canary_word = bytes.fromhex("77346134").decode("ascii")
    assert bt.term_hits(f"uses {canary_word} projection") == [canary_word]

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        fake_ui = tmp_root / "qf_cond_select.py"
        fake_ui.write_text(
            f'class FakeNode:\n    DESCRIPTION = "Uses {canary_word} transforms."\n',
            encoding="utf-8",
        )
        t2_errs = opsec.check_tier2(
            tmp_root,
            skip_docs=frozenset({
                "README.md", "README_zh.md", "CHANGELOG.md", "SECURITY.md",
                "LICENSE", ".gitignore", "requirements.txt", "example_workflows/assets/README.md",
            }),
        )
        assert any("UI:qf_cond_select.py" in e for e in t2_errs)

    import _source_map as _sm  # noqa: PLC0415
    mutated_src = _sm.read_logical_source(ROOT, "qf_cond_select.py") + "\n_M_U1_UNREGISTERED = 42\n"
    tree = ast.parse(mutated_src)
    found_names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and nhv._numeric(node.value):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    found_names.add(t.id)
    assert "_M_U1_UNREGISTERED" in found_names
    assert ("qf_cond_select.py", "_M_U1_UNREGISTERED") not in nhv.ALLOWED

    for bad_lib in (
        _RecordingLib(version=b"0.0.25"),
        _RecordingLib(version=b"1.0.0-pc"),
        _RecordingLib(version=b"1.0.0-pc-dirty"),
        _RecordingLib(version=b"dev-build"),
        _RecordingLib(version=b"dev-snapshot"),
    ):
        with pytest.raises(RuntimeError, match="0.0.26"):
            qfe.assert_engine_supports_cond_select(bad_lib, "condition selection")


def test_engine_version_strict_legacy_pc_and_marker_gate(monkeypatch):
    # Real 0.0.25 binaries return historical placeholder "1.0.0-pc"; must classify as (0, 0, 0) and fail CLOSED.
    for raw_legacy, expected_sub in (
        (b"1.0.0-pc", "1.0.0-pc"),
        (b"quantfunc 1.0.0-pc", "1.0.0-pc"),
        (b" 1.0.0-pc\n", "1.0.0-pc"),
        (b"2.0.0-pc", "2.0.0-pc"),
    ):
        lib_legacy = _RecordingLib(version=raw_legacy)
        assert qfe.engine_version_tuple(lib_legacy) == (0, 0, 0)
        with pytest.raises(RuntimeError) as exc_info:
            qfe.assert_engine_supports_cond_select(lib_legacy, "condition selection")
        msg = str(exc_info.value)
        assert expected_sub in msg
        assert "upgrade QuantFunc PC Engine to >= 0.0.26" in msg

    # Accepted strictly anchored releases (including formal 1.0.0 without -pc suffix)
    for raw_ok, want_ver in (
        (b"0.0.26", (0, 0, 26)),
        (b"quantfunc 0.0.26", (0, 0, 26)),
        (b"v0.0.26+cu13", (0, 0, 26)),
        (b"1.0.0", (1, 0, 0)),
    ):
        lib_ok = _RecordingLib(version=raw_ok)
        assert qfe.engine_version_tuple(lib_ok) == want_ver
        qfe.assert_engine_supports_cond_select(lib_ok, "condition selection")

    # Unparseable / dirty strings must parse to None and fail CLOSED
    for raw_bad in (b"dev-build", b"1.0.0-pc-dirty", b"dev-snapshot", b"", b"   "):
        lib_bad = _RecordingLib(version=raw_bad)
        assert qfe.engine_version_tuple(lib_bad) is None
        with pytest.raises(RuntimeError, match="upgrade QuantFunc PC Engine to >= 0.0.26"):
            qfe.assert_engine_supports_cond_select(lib_bad, "condition selection")

    # min(marker_ver, runtime_ver) prevents downgrade/mismatch bypass, while _qf_engine_version override takes priority
    lib_downgrade = _RecordingLib(version=b"0.0.26")
    lib_downgrade._qf_marker_version = (0, 0, 25)
    assert qfe.engine_version_tuple(lib_downgrade) == (0, 0, 25)
    with pytest.raises(RuntimeError, match="upgrade QuantFunc PC Engine to >= 0.0.26"):
        qfe.assert_engine_supports_cond_select(lib_downgrade, "condition selection")

    lib_dirty_marker = _RecordingLib(version=b"1.0.0-pc-dirty")
    lib_dirty_marker._qf_marker_version = (0, 0, 26)
    assert qfe.engine_version_tuple(lib_dirty_marker) is None
    with pytest.raises(RuntimeError, match="upgrade QuantFunc PC Engine to >= 0.0.26"):
        qfe.assert_engine_supports_cond_select(lib_dirty_marker, "condition selection")

    lib_override = _RecordingLib(version=b"0.0.26")
    lib_override._qf_engine_version = (0, 0, 25)
    assert qfe.engine_version_tuple(lib_override) == (0, 0, 25)

    # load_lib() populates _qf_marker_version from managed pair dir and sibling version.json
    with tempfile.TemporaryDirectory() as td:
        bin_dir = Path(td)
        pair_dir = bin_dir / "0.0.25-sm89-cu13"
        pair_dir.mkdir(parents=True)
        so_file = pair_dir / "libquantfunc.so"
        so_file.write_bytes(b"\x7fELF")

        vjson_dir = bin_dir / "local_vjson"
        vjson_dir.mkdir(parents=True)
        so_vjson = vjson_dir / "libquantfunc.so"
        so_vjson.write_bytes(b"\x7fELF")
        (vjson_dir / "version.json").write_text('{"engine": "0.0.25"}', encoding="utf-8")

        monkeypatch.setattr(qfe, "_engine_bin_dir", lambda: str(bin_dir))
        assert qfe._managed_marker_version(str(so_file)) == (0, 0, 25)
        assert qfe._managed_marker_version(str(so_vjson)) == (0, 0, 25)

        fake_loaded = _RecordingLib(version=b"0.0.26")
        monkeypatch.setattr(qfe, "_LIB", None)
        monkeypatch.setattr(qfe, "_LIB_PATH", None)
        monkeypatch.setattr(qfe, "_FINGERPRINT_PENDING", None)
        monkeypatch.setattr(qfe, "resolve_so_path", lambda: str(so_file))
        monkeypatch.setattr(qfe, "assert_toolchain_compatible", lambda _p: None)
        monkeypatch.setattr(qfe, "_engine_cuda_needs", lambda _p: set())
        monkeypatch.setattr(qfe, "_torch_cuda_plan", lambda *_a: (set(), set(), []))
        monkeypatch.setattr(qfe, "_sidecar_preloads", lambda _p: [])
        monkeypatch.setattr(qfe, "_engine_load_ok", lambda _p: None)
        monkeypatch.setattr(qfe, "_assert_torch_cuda_family", lambda *_a: None)
        monkeypatch.setattr(qfe, "_emit_fingerprint", lambda: None)
        monkeypatch.setattr(qfe, "_bind", lambda lib: lib)
        monkeypatch.setattr(qfe.ctypes, "CDLL", lambda *_a, **_k: fake_loaded)
        try:
            loaded = qfe.load_lib()
            assert getattr(loaded, "_qf_marker_version", None) == (0, 0, 25)
            assert qfe.engine_version_tuple(loaded) == (0, 0, 25)
            with pytest.raises(RuntimeError, match="upgrade QuantFunc PC Engine to >= 0.0.26"):
                qfe.assert_engine_supports_cond_select(loaded, "condition selection")
        finally:
            qfe._LIB = None
            qfe._LIB_PATH = None


def test_ltxav_prepare_session_clears_stale_cond_select():
    """C4: QFLTXAVModel._av_prepare_session(opening=True) unconditionally refreshes cond-select capture."""
    pkg = _load_plugin_pkg()
    ltxav_cls = pkg.qf_ltx_modelpatcher.QFLTXAVModel
    m = _make_stub_model(ltxav_cls, _RecordingLib(version="0.0.30"))
    m.latent_format = types.SimpleNamespace(temporal_downscale_ratio=8, spacial_downscale_ratio=32)
    m._stage_schedule = lambda *_a, **_k: None
    m._prepare_audio_reference = lambda *_a, **_k: False
    m._begin = lambda *_a, **_k: None
    m._slice_ctx_row = lambda v, i, _kw: v[i:i + 1]
    m._prepare_step0_b2_cfg_pair = lambda *_a, **_k: (None, False)

    att = qfcs.CondSelectAttachment(
        config=qfcs.ConditionSelectConfig(enabled=True, mode="threshold"),
        reference_pixels=torch.rand((1, 64, 64, 3)),
    )
    xin = torch.ones((1, 128, 3, 4, 4), dtype=torch.bfloat16)
    x_audio = torch.ones((1, 8, 12, 16), dtype=torch.float32)
    vemb = torch.ones((1, 8, 64), dtype=torch.bfloat16)

    # First run with attachment captures it
    m._av_prepare_session(xin, x_audio, vemb, {"qf_cond_select": att}, {"frame_rate": 24.0}, opening=True)
    assert m._active_cond_select_options is att
    assert m._has_active_cond_select is True
    assert m._effective_cond_select_options() is att

    # Second run without QuantFuncConditionSelect (clean clone where _cond_select_options is None) clears stale options
    m._cond_select_options = None
    m._loader_refs_speedup = False
    m._av_prepare_session(xin, x_audio, vemb, {}, {"frame_rate": 24.0}, opening=True)
    assert m._active_cond_select_options is None
    assert m._has_active_cond_select is True
    assert m._effective_cond_select_options() is None


def test_step_ref_patchers_reset_and_moss_reopen_parity():
    """C12 + C13 (M-C4): all 6 step-ref patchers clear stale _begin_ref_latents on new T2I runs while moss/qwen_image preserve on in-session reopen."""
    pkg = _load_plugin_pkg()
    lib = _RecordingLib(version="0.0.30")
    att = qfcs.CondSelectAttachment(
        config=qfcs.ConditionSelectConfig(enabled=True, mode="threshold"),
        reference_pixels=torch.rand((1, 64, 64, 3)),
    )
    ref_lat = torch.randn((1, 16, 8, 8))
    xin = torch.zeros((1, 16, 8, 8))
    ctx = torch.zeros((1, 8, 64))

    # 1) All 4 direct-reset patchers clear _begin_ref_latents when incoming_refs is None
    for mod_name, cls_name, extra_attrs in (
        ("qf_qwenimage21_modelpatcher", "QFQwenImage21Model", {}),
        (
            "qf_flux2_modelpatcher",
            "QFFlux2Model",
            {
                "_rope_scale_min": 0.0,
                "_rope_scale_max": 10.0,
                "_guidance_embed": False,
                "_default_guidance": 1.0,
                "_run_guidance": None,
                "_run_ref_latents_method": None,
                "_run_rope_options": None,
            },
        ),
        ("qf_flux3_modelpatcher", "QFFlux3Model", {"_min_sigmas_len": 2, "_max_sigmas_len": 1024}),
        ("qf_ideogram46_modelpatcher", "QFIdeogram46Model", {}),
    ):
        cls = getattr(getattr(pkg, mod_name), cls_name)
        m = _make_stub_model(cls, lib)
        for ak, av in extra_attrs.items():
            setattr(m, ak, av)
        m._begin_ref_latents = [ref_lat]
        m._prepare_begin_context(
            xin, ctx, {"qf_cond_select": att, "sample_sigmas": [1.0, 0.5, 0.0]}, {}
        )
        assert m._begin_ref_latents is None, f"{cls_name} leaked stale _begin_ref_latents"

    # 2) MOSS & Qwen-Image clear on new run (preserve_cached_refs=False or _qf_needs_begin=True),
    #    and preserve on in-session split-CFG reopen (preserve_cached_refs=True or stub current_session open)
    for mod_name, cls_name, extra_attrs in (
        (
            "qf_moss_modelpatcher",
            "QFMossImageModel",
            {"_run_ref_latents_method": None, "_run_rope_options": None, "_ctx_biases_by_key": {}},
        ),
        (
            "qf_qwen_image_modelpatcher",
            "QFQwenImageModel",
            {
                "_latent_channels": 16,
                "_use_additional_t_cond": False,
                "_run_ref_latents_method": None,
                "_run_additional_t_cond": None,
            },
        ),
    ):
        cls = getattr(getattr(pkg, mod_name), cls_name)
        m = _make_stub_model(cls, lib)
        for ak, av in extra_attrs.items():
            setattr(m, ak, av)
        m._begin_ref_latents = [ref_lat]
        # New T2I run (explicit preserve_cached_refs=False): MUST clear!
        m._prepare_begin_context(xin, ctx, {"qf_cond_select": att}, {}, preserve_cached_refs=False)
        assert m._begin_ref_latents is None, f"{cls_name} leaked _begin_ref_latents on new T2I run"
        # New T2I run via default fallback (_qf_needs_begin=True): MUST clear!
        m._begin_ref_latents = [ref_lat]
        m._qf_needs_begin = True
        m._prepare_begin_context(xin, ctx, {"qf_cond_select": att}, {})
        assert m._begin_ref_latents is None, f"{cls_name} leaked _begin_ref_latents when _qf_needs_begin=True"
        # In-session reopen (preserve_cached_refs=True): MUST preserve!
        m._begin_ref_latents = [ref_lat]
        m._prepare_begin_context(xin, ctx, {"qf_cond_select": att}, {}, preserve_cached_refs=True)
        assert m._begin_ref_latents == [ref_lat], f"{cls_name} dropped _begin_ref_latents on in-session reopen"
        # In-session reopen via default fallback (current_session open, _qf_needs_begin=False): MUST preserve!
        m._qf.current_session = object()
        m._qf_needs_begin = False
        m._prepare_begin_context(xin, ctx, {"qf_cond_select": att}, {})
        assert m._begin_ref_latents == [ref_lat], f"{cls_name} dropped _begin_ref_latents on open-session default reopen"

    # 3) M-C4 executable compiled-mutant check: removing either reset guard MUST leak stale _begin_ref_latents
    def _compile_mutant(mod_name: str, target: str, replacement: str):
        candidates = [ROOT / f"{mod_name}.py"] + [ROOT / sub for sub in LEGACY_TO_SUBMODULES.get(f"{mod_name}.py", ())]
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
        assert chosen is not None, f"expected unique M-C4 target in {mod_name}.py: {target!r}"
        assert src.count(target) == 1, f"expected unique M-C4 target in {chosen.name}: {target!r}"
        mut_src = src.replace(target, replacement, 1)
        rel_parts = chosen.relative_to(ROOT).with_suffix("").parts
        eff_pkg = ".".join(rel_parts[:-1]) if len(rel_parts) > 1 else pkg.__name__
        full_name = f"{eff_pkg}._mut_{mod_name}"
        mut_mod = types.ModuleType(full_name)
        mut_mod.__package__ = eff_pkg
        mut_mod.__file__ = str(chosen)
        sys.modules[full_name] = mut_mod
        try:
            exec(compile(mut_src, str(chosen), "exec"), mut_mod.__dict__)  # noqa: S102
        finally:
            sys.modules.pop(full_name, None)
        return mut_mod

    mut_moss = _compile_mutant(
        "qf_moss_modelpatcher",
        "        elif not eff_preserve:\n            self._begin_ref_latents = None",
        "        elif False:\n            self._begin_ref_latents = None",
    )
    m_mut_moss = _make_stub_model(mut_moss.QFMossImageModel, lib)
    m_mut_moss._run_ref_latents_method = None
    m_mut_moss._run_rope_options = None
    m_mut_moss._ctx_biases_by_key = {}
    m_mut_moss._begin_ref_latents = [ref_lat]
    m_mut_moss._prepare_begin_context(xin, ctx, {"qf_cond_select": att}, {}, preserve_cached_refs=False)
    assert m_mut_moss._begin_ref_latents == [ref_lat], "M-C4 mutant failed to leak stale _begin_ref_latents in MOSS"

    mut_qi21 = _compile_mutant(
        "qf_qwenimage21_modelpatcher",
        "        else:\n            self._begin_ref_latents = None",
        "        else:\n            pass",
    )
    m_mut_qi21 = _make_stub_model(mut_qi21.QFQwenImage21Model, lib)
    m_mut_qi21._begin_ref_latents = [ref_lat]
    m_mut_qi21._prepare_begin_context(
        xin, ctx, {"qf_cond_select": att, "sample_sigmas": [1.0, 0.5, 0.0]}, {}
    )
    assert m_mut_qi21._begin_ref_latents == [ref_lat], "M-C4 mutant failed to leak stale _begin_ref_latents in QwenImage21"


if __name__ == "__main__":
    sys.exit(pytest.main(["-p", "no:cacheprovider", __file__, "-q"]))
