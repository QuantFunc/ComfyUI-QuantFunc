#!/usr/bin/env python3
"""Pure-CPU unit, contract, hygiene, and mutation tests for QuantFuncOpenH3Regenerate.

Covers:
  - U43: Open-H3-Regenerate-2K & -IC node surface, upstream H3 DiT/VAE reuse (zero double load),
         no redundant QuantFuncOpenH3SharpApply node, 100T vs 516T Sharp split-routing,
         QF_PARALLEL_CONFIG pure-wire 0 widget & PAR_HETEROG_SM refusal
  - U44 (Mutation M10): fl2va strictly forbids upscale_method='nearest-exact' + executable mutation
  - U32: silence_audio_124f.safetensors framing (65f / 124f / 200f) + missing/corrupt guidance
  - U20 security boundary subset: lms_curve.bin symlink/reparse, >4MiB, non-32B, NaN rejection
  - U18 sigma schedule accuracy (regenerate_2k 1..3 steps & regenerate_2k_ic up3/up4/hf8)
  - U27/U29 4K native (3840x2160 odd H_lat=135) padding & #73 step_roi RAII reset
  - U36: < 0.0.28 engine version gate & ABI v17 symbol verification
  - Workflow topology, MarkdownNote parity, _banned_terms & AST zero-hardcoded check
"""

from __future__ import annotations

import ast
import ctypes
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest import mock as _mock

import torch

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402
PLUGIN_ROOT = TESTS_DIR.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _banned_terms as bt  # noqa: E402
import qf_capi  # noqa: E402
import qf_engine  # noqa: E402
import qf_openh3_regenerate as qhr  # noqa: E402


def _write_safetensors_raw(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> str:
    header: dict[str, Any] = {}
    blobs = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        begin = len(blobs)
        blobs.extend(data)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, len(blobs)]}
    raw_hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blobs))
    return str(path)


def _stub_folder_paths(root: Path) -> Any:
    return SimpleNamespace(
        get_folder_paths=lambda _f: [str(root)],
        get_full_path=lambda _f, name: str(root / name),
        get_filename_list=lambda _f: sorted(os.listdir(root)) if root.is_dir() else [],
    )


def _assert_raises(exc_type: type[BaseException], fn: Any, *args: Any, match: str | None = None, **kwargs: Any) -> str:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        msg = str(exc)
        if match is not None and match not in msg:
            raise AssertionError(f"Expected {exc_type.__name__} matching {match!r}, got {msg!r}") from exc
        return msg
    raise AssertionError(f"Expected {exc_type.__name__} to be raised by {fn}")


def test_openh3_sigma_schedules_and_4k_odd_padding() -> None:
    s1 = qhr.build_openh3_regen_sigmas("regenerate_2k", 1)
    assert len(s1) == 2 and abs(s1[0] - (2.0 / 3.0)) < 1e-6 and s1[-1] == 0.0
    s3 = qhr.build_openh3_regen_sigmas("regenerate_2k", 3)
    assert len(s3) == 4 and abs(s3[0] - 0.909375) < 1e-6 and s3[-1] == 0.0
    _assert_raises(ValueError, qhr.build_openh3_regen_sigmas, "regenerate_2k", 4, match="ENH_PR_H3S")

    ic3 = qhr.build_openh3_regen_sigmas("regenerate_2k_ic", 3)
    assert ic3 == (0.834942, 0.696852, 0.468753, 0.0)
    ic4 = qhr.build_openh3_regen_sigmas("regenerate_2k_ic", 4)
    assert len(ic4) == 5 and abs(ic4[0] - 0.923077) < 1e-6
    ic8 = qhr.build_openh3_regen_sigmas("regenerate_2k_ic", 8)
    assert len(ic8) == 9 and ic8[0] == 1.0 and ic8[-1] == 0.0
    _assert_raises(ValueError, qhr.build_openh3_regen_sigmas, "regenerate_2k_ic", 5, match="ENH_PR_ICS")

    # 3840x2160 odd latent H=135 -> pad_h=1 -> 68 patches (2176px internal canvas)
    pad = qhr.compute_latent_padding_4k(3840, 2160)
    assert (pad["lat_w"], pad["lat_h"]) == (240, 135)
    assert (pad["pad_w"], pad["pad_h"]) == (0, 1)
    assert (pad["full_pw"], pad["full_ph"]) == (120, 68)


def test_sharp_split_routing_and_lms_curve_security() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        s100 = root / "sharp_curve_branches.safetensors"
        _write_safetensors_raw(
            s100,
            {
                "transformer.transformer_blocks.0.adaln_proj.linear.curve_A.weight": ("F32", [1, 1], b"\x00" * 4),
                "transformer.transformer_blocks.0.adaln_proj.linear.curve_B.weight": ("F32", [1, 1], b"\x00" * 4),
            },
        )
        r100 = qhr.inspect_sharp_model_routing(str(s100))
        assert r100["format"] == "sharp_100t"
        assert r100["split_lora_exclude_prefix"] is None

        s516 = root / "minimax_h3_lms_v1.0_r64.safetensors"
        _write_safetensors_raw(
            s516,
            {
                "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
                "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight": ("F16", [1, 1], b"\x00" * 2),
                "diffusion_model.blocks.0.attn.to_q.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
                "diffusion_model.blocks.0.attn.to_q.lora_B.weight": ("F16", [1, 1], b"\x00" * 2),
            },
        )
        r516 = qhr.inspect_sharp_model_routing(str(s516))
        assert r516["format"] == "lms_516t_split"
        assert r516["split_lora_exclude_prefix"] == "adaln_proj.linear"

        # Valid curve bin (8 floats = 32 bytes per row, 4 rows)
        good_bin = root / "lms_curve.bin"
        good_bin.write_bytes(struct.pack("<32f", *[float(i) * 0.01 for i in range(32)]))
        rows, raw = qhr.validate_sharp_curve_bin(str(good_bin))
        assert rows == 4 and len(raw) == 128

        # Symlink rejected
        sym_bin = root / "sym_lms_curve.bin"
        os.symlink(str(good_bin), str(sym_bin))
        _assert_raises(ValueError, qhr.validate_sharp_curve_bin, str(sym_bin), match="SHARP_CURVE_BAD")

        # Non-32B aligned rejected
        bad_align = root / "bad_align.bin"
        bad_align.write_bytes(b"\x00" * 36)
        _assert_raises(ValueError, qhr.validate_sharp_curve_bin, str(bad_align), match="SHARP_CURVE_BAD")

        # NaN rejected
        nan_bin = root / "nan.bin"
        nan_bin.write_bytes(struct.pack("<8f", 0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        _assert_raises(ValueError, qhr.validate_sharp_curve_bin, str(nan_bin), match="SHARP_CURVE_BAD")

        # >4MiB rejected
        big_bin = root / "big.bin"
        big_bin.write_bytes(b"\x00" * (4 * 1024 * 1024 + 32))
        _assert_raises(ValueError, qhr.validate_sharp_curve_bin, str(big_bin), match="SHARP_CURVE_BAD")


def test_silence_audio_framing_and_missing_guidance() -> None:
    _assert_raises(FileNotFoundError, qhr.load_and_frame_silence_audio, None, 124, torch_mod=torch, match="silence_audio_124f.safetensors")

    with tempfile.TemporaryDirectory() as tmp:
        sil = Path(tmp) / "silence_audio_124f.safetensors"
        arr = torch.arange(124 * 64, dtype=torch.float32).reshape(1, 124, 64)
        _write_safetensors_raw(sil, {"audio_latent": ("F32", [1, 124, 64], arr.numpy().tobytes())})

        t124 = qhr.load_and_frame_silence_audio(str(sil), 124, torch_mod=torch)
        assert tuple(t124.shape) == (1, 32, 2, 124)
        t65 = qhr.load_and_frame_silence_audio(str(sil), 65, torch_mod=torch)
        assert tuple(t65.shape) == (1, 32, 2, 65)
        t200 = qhr.load_and_frame_silence_audio(str(sil), 200, torch_mod=torch)
        assert tuple(t200.shape) == (1, 32, 2, 200)
        assert torch.equal(t200[:, :, :, 123], t200[:, :, :, 199])

        # Non-finite payload rejected
        bad_sil = Path(tmp) / "bad_silence.safetensors"
        bad_arr = torch.full((1, 8, 4), float("nan"), dtype=torch.float32)
        _write_safetensors_raw(bad_sil, {"audio_latent": ("F32", [1, 8, 4], bad_arr.numpy().tobytes())})
        _assert_raises(ValueError, qhr.load_and_frame_silence_audio, str(bad_sil), 8, torch_mod=torch)


def test_openh3_node_reuse_fl2va_guard_roi_reset_and_parallel() -> None:
    cls = qhr.QuantFuncOpenH3Regenerate
    assert "QuantFuncOpenH3SharpApply" not in qhr.NODE_CLASS_MAPPINGS
    spec = cls.INPUT_TYPES()
    assert spec["optional"]["parallel_config"][0] == "QF_PARALLEL_CONFIG"

    node = cls()
    fake_model = SimpleNamespace(xfm=0x1234)
    fake_vae = SimpleNamespace(decode=lambda lat: torch.zeros((4, 2160, 3840, 3)))
    pos_fl2va = [[torch.zeros((1, 8, 4096)), {"minimax_keyframes": torch.zeros((1, 24, 1, 48, 84))}]]
    samples = {"samples": torch.randn((1, 24, 37, 48, 84))}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(
            sil,
            {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
        )
        lms = root / "minimax_h3_lms_v1.0_r64.safetensors"
        _write_safetensors_raw(
            lms,
            {
                "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
                "diffusion_model.blocks.0.attn.to_q.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
            },
        )
        fp = _stub_folder_paths(root)

        # U43/U44: FL2VA strictly forbids nearest-exact
        _assert_raises(
            ValueError,
            node.regenerate,
            fake_model,
            fake_vae,
            pos_fl2va,
            samples,
            variant="regenerate_2k",
            upscale_method="nearest-exact",
            _folder_paths=fp,
            match="nearest-exact",
        )
        # Even regenerate_2k_ic with minimax_keyframes rejects nearest-exact
        _assert_raises(
            ValueError,
            node.regenerate,
            fake_model,
            fake_vae,
            pos_fl2va,
            samples,
            variant="regenerate_2k_ic",
            upscale_method="nearest-exact",
            _folder_paths=fp,
            match="nearest-exact",
        )

        # Heterogeneous SM rejected cleanly
        _assert_raises(
            RuntimeError,
            node.regenerate,
            fake_model,
            fake_vae,
            [[torch.zeros((1, 8, 4096)), {}]],
            samples,
            variant="regenerate_2k_ic",
            target_resolution="4k",
            upscale_method="bilinear",
            parallel_config={"devices": [0, 1], "strategy": "stage_split"},
            _folder_paths=fp,
            _sm_probe=lambda idx: 75 if idx == 0 else 120,
            _device_count_probe=lambda: 2,
            match="heterogeneous",
        )

        # Verify #73 step_roi is reset in finally block even if runner fails
        roi_calls: list[Any] = []
        fake_lib = SimpleNamespace(
            qf_xfm_set_step_roi=lambda xfm, ptr: (roi_calls.append((xfm, ptr)), 0)[1],
        )

        def _failing_runner(**kw: Any) -> Any:
            kw["set_roi_fn"](qhr.QFStepRoi())
            raise RuntimeError("boom_mid_step")

        _assert_raises(
            RuntimeError,
            node.regenerate,
            fake_model,
            fake_vae,
            [[torch.zeros((1, 8, 4096)), {}]],
            samples,
            variant="regenerate_2k_ic",
            target_resolution="4k",
            sharp_model="minimax_h3_lms_v1.0_r64.safetensors",
            _folder_paths=fp,
            _lib=fake_lib,
            _runner=_failing_runner,
            match="boom_mid_step",
        )
        assert len(roi_calls) == 2 and roi_calls[-1][1] is None

        # Happy 4K run
        out_lat, out_img = node.regenerate(
            fake_model,
            fake_vae,
            pos_fl2va,
            samples,
            variant="regenerate_2k",
            target_resolution="4k",
            sharp_model="minimax_h3_lms_v1.0_r64.safetensors",
            parallel_config={"devices": [0, 1], "strategy": "ulysses_sp"},
            _folder_paths=fp,
            _lib=fake_lib,
            _sm_probe=lambda _idx: 89,
            _device_count_probe=lambda: 2,
            _runner=lambda **kw: {
                "latent": torch.zeros((1, 24, 37, 135, 240)),
                "image": torch.zeros((4, 2160, 3840, 3)),
            },
        )
        assert tuple(out_lat["samples"].shape) == (1, 24, 37, 135, 240)
        assert tuple(out_img.shape) == (4, 2160, 3840, 3)
        assert out_lat["regen_meta"]["parallel"]["strategy"] == "ulysses_sp"


def test_mutation_m10_fl2va_nearest_exact_and_version_gate() -> None:
    src_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
    src = src_path.read_text(encoding="utf-8")
    mutated = src.replace(
        'if upscale_method == "nearest-exact" and is_fl2va:',
        'if False and upscale_method == "nearest-exact" and is_fl2va:',
        1,
    )
    assert mutated != src
    ns: dict[str, Any] = {
        "__file__": str(src_path),
        "__name__": "_mut_openh3_regen_m10",
        "__package__": "qf_internal.vsr",
    }
    exec(compile(mutated, str(src_path), "exec"), ns)  # noqa: S102
    mut_node = ns["QuantFuncOpenH3Regenerate"]()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(
            sil,
            {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
        )
        fp = _stub_folder_paths(root)
        # Mutated module lets nearest-exact slip through instead of raising ValueError
        mut_node.regenerate(
            SimpleNamespace(xfm=None),
            SimpleNamespace(),
            [[torch.zeros((1, 4, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 37, 48, 84))},
            variant="regenerate_2k",
            upscale_method="nearest-exact",
            decode_output=False,
            _folder_paths=fp,
            _runner=lambda **kw: {"latent": kw["vid_lat"], "image": torch.zeros((1, 1440, 2560, 3))},
        )

    # U36 engine version gate < 0.0.28
    old_lib = SimpleNamespace(qf_version=lambda: b"0.0.27")
    _assert_raises(RuntimeError, qhr.assert_openh3_regen_engine_version, old_lib, match="0.0.28")


def test_workflows_markdown_hygiene_and_zero_hardcoded_values() -> None:
    src = read_logical_source(PLUGIN_ROOT, "qf_openh3_regenerate.py")
    tree = ast.parse(src)
    bodies = [tree.body] + [c.body for c in ast.walk(tree) if isinstance(c, ast.ClassDef)]
    for body in bodies:
        for node in body:
            val_node = None
            if isinstance(node, ast.Assign):
                val_node = node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                val_node = node.value
            if val_node is not None:
                for val in ast.walk(val_node):
                    if isinstance(val, ast.Constant) and isinstance(val.value, (int, float)) and not isinstance(val.value, bool):
                        raise AssertionError(
                            f"Module/class-level numeric literal in qf_openh3_regenerate.py:{node.lineno}"
                        )

    assert not bt.desc_hits(qhr.QuantFuncOpenH3Regenerate.DESCRIPTION)
    spec = qhr.QuantFuncOpenH3Regenerate.INPUT_TYPES()
    for sec in ("required", "optional"):
        for v in spec[sec].values():
            if len(v) > 1 and isinstance(v[1], dict) and "tooltip" in v[1]:
                assert not bt.desc_hits(v[1]["tooltip"]), f"Banned tooltip hit: {v[1]['tooltip']}"
    for wf_name in (
        "QuantFunc-OpenH3-Regenerate-2K-IC.json",
        "QuantFunc-OpenH3-Regenerate-4K.json",
    ):
        wf_path = PLUGIN_ROOT / "example_workflows" / wf_name
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        notes = [n for n in wf["nodes"] if n.get("type") == "MarkdownNote"]
        assert len(notes) == 1
        assert notes[0]["widgets_values"][0] == notes[0]["widgets_values_named"]["text"]
        note_text = notes[0]["widgets_values"][0]
        assert not bt.term_hits(note_text)
        assert not bt.desc_hits(note_text, words=set(), parts=bt.NOTE_PARTS, phrases=set())
        masked_note = bt._MODEL_FILE.sub(" ", note_text)
        assert not bt.desc_hits(masked_note)
        node_ids = {n["id"] for n in wf["nodes"]}
        for link in wf["links"]:
            assert link[1] in node_ids and link[3] in node_ids


def test_openh3_native_capi_non_runner_e2e_and_qf_modelpatcher_resolution() -> None:
    calls: dict[str, Any] = {
        "ensure": 0,
        "sharp": None,
        "up_create": 0,
        "up_run": 0,
        "up_destroy": 0,
        "up_sharpness": [],
        "up_in_norm_ok": False,
        "bp_dims": [],
        "roi": [],
        "sess_begin": 0,
        "sess_opts": [],
        "max_ctx": [],
        "steps": 0,
        "sess_end": 0,
        "vae_decode": 0,
    }
    xfm_h, up_h, sess_h = 0x8101, 0x8102, 0x8103

    class _MockOh3Lib:
        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, _p: Any, out_p: Any) -> int:
            calls["up_create"] += 1
            out_p._obj.value = up_h
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, u: Any) -> None:
            assert int(getattr(u, "value", u)) == up_h
            calls["up_destroy"] += 1

        def qf_upscaler_run(self, u: Any, p_ptr: Any) -> int:
            assert int(getattr(u, "value", u)) == up_h
            p = p_ptr._obj
            assert (p.target_latent_h, p.target_latent_w) == (135, 240)
            assert 1 <= int(p.sharpness) <= 6
            calls["up_sharpness"].append(int(p.sharpness))
            # Verify normalized input (x - LATENTS_MEAN) / LATENTS_STD, and write normalized constant 1.0 to output
            in_buf = (ctypes.c_float * (24 * 2 * 16 * 16)).from_address(p.latent_in)
            out_buf = (ctypes.c_float * (24 * 2 * 135 * 240)).from_address(p.latent_out)
            calls["up_in_norm_ok"] = abs(float(in_buf[0])) > 0.1
            for idx in range(len(out_buf)):
                out_buf[idx] = 1.0
            calls["up_run"] += 1
            return qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, _u: Any, _req: int, _out: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, _out: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, xfm: Any, sp: Any, cp: Any, strength: Any) -> int:
            assert int(getattr(xfm, "value", xfm)) == xfm_h
            val = (sp, cp, float(getattr(strength, "value", strength)))
            calls["sharp"] = val
            calls.setdefault("sharp_hist", []).append(val)
            return qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, xfm: Any, ptr: Any) -> int:
            assert int(getattr(xfm, "value", xfm)) == xfm_h
            calls["roi"].append(ptr._obj if ptr is not None else None)
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, xfm: Any, bp_ptr: Any, out_s: Any) -> int:
            assert int(getattr(xfm, "value", xfm)) == xfm_h
            bp = bp_ptr._obj
            sopts = json.loads(bp.options_json.decode("utf-8"))
            assert set(sopts.keys()) <= qf_engine.SESSION_OPTIONS_ALLOWLIST
            assert sopts["num_frames"] == 5
            assert tuple(bp.max_context_dims) == (1, 8, 4096)
            calls["bp_dims"].append((int(bp.width), int(bp.height)))
            calls["sess_opts"].append(sopts)
            calls["max_ctx"].append(tuple(bp.max_context_dims))
            calls["sess_begin"] += 1
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, s: Any) -> int:
            assert int(getattr(s, "value", s)) == sess_h
            calls["sess_end"] += 1
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, sess: Any, sp_ptr: Any) -> int:
            assert int(getattr(sess, "value", sess)) == sess_h and int(getattr(sess, "value", sess)) != xfm_h
            assert sp_ptr._obj.latent_in != sp_ptr._obj.velocity_out
            calls["steps"] += 1
            return qf_capi.QF_OK

    mock_lib = _MockOh3Lib()

    class _LazyQF:
        def __init__(self) -> None:
            self.lib = mock_lib
            self.xfm: Any = None

        def ensure(self) -> None:
            calls["ensure"] += 1
            self.xfm = xfm_h

    lazy_qf = _LazyQF()
    mp_model = SimpleNamespace(model=SimpleNamespace(_qf=lazy_qf))
    fake_vae = SimpleNamespace(decode=lambda lat: (calls.__setitem__("vae_decode", calls["vae_decode"] + 1) or torch.zeros((1, 2160, 3840, 3))))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(sil, {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())})
        up_st = root / "minimax_h3_upscaler.safetensors"
        _write_safetensors_raw(up_st, {"up.weight": ("F16", [1, 1], b"\x00" * 2)})
        lms = root / "minimax_h3_lms_v1.0_r64.safetensors"
        _write_safetensors_raw(lms, {"diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": ("F16", [1, 1], b"\x00" * 2), "diffusion_model.blocks.0.attn.to_q.lora_A.weight": ("F16", [1, 1], b"\x00" * 2)})
        cbin = root / "lms_curve.bin"
        cbin.write_bytes(struct.pack("<8f", *[0.01 * i for i in range(8)]))
        fp = _stub_folder_paths(root)

        assert qhr._latent_t_to_h3_num_frames(2) == 5
        assert qhr._latent_t_to_h3_num_frames(7) == 22
        assert qhr._latent_t_to_h3_num_frames(37) == 124
        # Fallback VAE stats work cleanly even without COMFY_ROOT if first_stage_model exposes stats
        fake_vae.first_stage_model = SimpleNamespace(
            latents_mean=[0.25 * (i + 1) for i in range(24)],
            latents_std=[0.5 + 0.05 * i for i in range(24)],
        )
        # Sharpness=0 must be rejected ([1..6])
        _assert_raises(
            ValueError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            mp_model,
            fake_vae,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            sharpness=0,
            _folder_paths=fp,
        )

        qhr.clear_upscaler_cache()
        out_lat, out_img = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_model,
            fake_vae,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k_ic",
            target_resolution="4k",
            upscale_model="minimax_h3_upscaler.safetensors",
            refine_steps=3,
            sharp_model="minimax_h3_lms_v1.0_r64.safetensors",
            sharp_strength=0.8,
            sharp_curve_file="lms_curve.bin",
            latent_tile_size=64,
            latent_tile_overlap=8,
            decode_output=True,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert calls["ensure"] == 1
        eff_tile = int(out_lat["regen_meta"]["latent_tile_size"])
        exp_bp_w = min((eff_tile // 2) * 32, 3840)
        exp_bp_h = min((eff_tile // 2) * 32, 2176)
        assert calls["bp_dims"] == [(exp_bp_w, exp_bp_h)]
        assert exp_bp_w < 3840
        assert calls.get("sharp_hist") and abs(calls["sharp_hist"][0][2] - 0.8) < 1e-6
        assert calls["sharp_hist"][-1] == (None, None, 0.0)
        # Cached upscaler handle stays resident across calls until LRU eviction or clear_upscaler_cache().
        assert calls["up_create"] == 1 and calls["up_run"] == 1 and calls["up_destroy"] == 0
        assert calls["up_in_norm_ok"] is True and calls["up_sharpness"] == [1]
        assert calls["sess_begin"] == 1 and calls["sess_end"] == 1 and calls["steps"] >= 3
        assert calls["max_ctx"] == [(1, 8, 4096)]
        assert len(calls["roi"]) >= 2 and calls["roi"][-1] is None
        assert calls["vae_decode"] == 1
        assert tuple(out_lat["samples"].shape) == (1, 24, 2, 135, 240)
        # Second invocation with identical upscaler path hits _UPSCALER_CACHE (up_create stays 1, up_run == 2).
        qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_model,
            fake_vae,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k_ic",
            target_resolution="4k",
            upscale_model="minimax_h3_upscaler.safetensors",
            refine_steps=3,
            sharp_model="minimax_h3_lms_v1.0_r64.safetensors",
            sharp_strength=0.8,
            sharp_curve_file="lms_curve.bin",
            latent_tile_size=64,
            latent_tile_overlap=8,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert calls["up_create"] == 1 and calls["up_run"] == 2 and calls["up_destroy"] == 0
        qhr.clear_upscaler_cache()
        assert calls["up_destroy"] == 1
        # Verify denormalization after qf_upscaler_run + sigma_0 flow noise initialization (seed=0)
        mean_vec, std_vec = qhr._resolve_openh3_norm_stats(24, torch.device("cpu"), torch.float32, vae=fake_vae)
        clean_0 = float(mean_vec[0, 0, 0, 0, 0] + std_vec[0, 0, 0, 0, 0])
        s0 = float(qhr._regen_specs().sigmas_ic_up3[0])
        gen_ref = torch.Generator(device="cpu").manual_seed(qhr._regen_specs().default_seed)
        noise_ref = torch.randn((1, 24, 2, 136, 240), generator=gen_ref, dtype=torch.float32)
        exp_noisy_0 = (1.0 - s0) * clean_0 + s0 * float(noise_ref[0, 0, 0, 0, 0])
        assert abs(float(out_lat["samples"][0, 0, 0, 0, 0]) - exp_noisy_0) < 1e-3
        assert tuple(out_img.shape) == (1, 2160, 3840, 3)

        mock_lib._qf_requires_device_ptrs = True
        try:
            with _mock.patch.object(torch.cuda, "is_available", return_value=False):
                _assert_raises(
                    RuntimeError,
                    qhr.QuantFuncOpenH3Regenerate().regenerate,
                    mp_model,
                    fake_vae,
                    [[torch.zeros((1, 8, 4096)), {}]],
                    {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
                    _folder_paths=fp,
                    match="CUDA",
                )
        finally:
            mock_lib._qf_requires_device_ptrs = False

        # Missing engine or missing xfm handle fails closed without _runner
        orig_load = qhr._qfe.load_lib
        qhr._qfe.load_lib = lambda *a, **k: None
        try:
            _assert_raises(
                RuntimeError,
                qhr.QuantFuncOpenH3Regenerate().regenerate,
                SimpleNamespace(model=SimpleNamespace()),
                fake_vae,
                [[torch.zeros((1, 8, 4096)), {}]],
                {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
                _folder_paths=fp,
                match="0.0.28",
            )
        finally:
            qhr._qfe.load_lib = orig_load


def test_openh3_5p0_p1_4k_bp_sigma0_multidiffusion_ensure_and_last_error() -> None:
    """Cover Open-H3 5 fixes: 4K padded bp height, sigma_0 seed noise, MultiDiffusion order+feather, ensure, last_err."""
    xfm_h, up_h, sess_h = 0x8201, 0x8202, 0x8203

    class _Regen5FixLib:
        def __init__(self, *, fail_op: str | None = None, last_err_bytes: bytes = b"", with_last_err: bool = True) -> None:
            self.fail_op = fail_op
            self.last_err_bytes = last_err_bytes
            if with_last_err:
                self.qf_last_error = lambda: self.last_err_bytes
            self.bp_dims: list[tuple[int, int]] = []
            self.roi_trace: list[tuple[int, int] | None] = []
            self.step_trace: list[tuple[int, int, int]] = []
            self.streams: list[tuple[str, int]] = []
            self.cur_roi: tuple[int, int] = (0, 0)
            self.step0_tile_corners: list[float] = []
            self.seam_bias_mode = False

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, _p: Any, out_p: Any) -> int:
            if self.fail_op == "up_create":
                return qf_capi.QF_ERR_INVALID_ARG
            out_p._obj.value = up_h
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, _u: Any) -> None:
            return None

        def qf_upscaler_run(self, _u: Any, p_ptr: Any) -> int:
            self.streams.append(("upscaler_run", int(p_ptr._obj.producer_stream)))
            return qf_capi.QF_ERR_INVALID_ARG if self.fail_op == "up_run" else qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, _u: Any, _req: int, _out: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, _out: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, _x: Any, _sp: Any, _cp: Any, _s: Any) -> int:
            return qf_capi.QF_ERR_INVALID_ARG if self.fail_op == "sharp" else qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, _x: Any, ptr: Any) -> int:
            if self.fail_op == "roi" and ptr is not None:
                return qf_capi.QF_ERR_INVALID_ARG
            if ptr is None:
                self.roi_trace.append(None)
            else:
                r = ptr._obj
                self.cur_roi = (int(r.target_patch_y0), int(r.target_patch_x0))
                self.roi_trace.append(self.cur_roi)
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            bp = bp_ptr._obj
            self.streams.append(("session_begin", int(bp.producer_stream)))
            self.bp_dims.append((int(bp.width), int(bp.height)))
            if self.fail_op == "session_begin":
                return qf_capi.QF_ERR_INVALID_ARG
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_ERR_INVALID_ARG if self.fail_op == "session_end" else qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _sess: Any, sp_ptr: Any) -> int:
            if self.fail_op == "step":
                return qf_capi.QF_ERR_INVALID_ARG
            sp = sp_ptr._obj
            self.streams.append(("step", int(sp.producer_stream)))
            self.step_trace.append((int(sp.step_index), self.cur_roi[0], self.cur_roi[1]))
            if int(sp.step_index) == 0:
                first_f = ctypes.c_float.from_address(int(sp.latent_in)).value
                self.step0_tile_corners.append(float(first_f))
            if self.seam_bias_mode and self.cur_roi == (0, 0):
                n_el = sp.velocity_out_capacity // 4
                vel = (ctypes.c_float * n_el).from_address(int(sp.velocity_out))
                for i in range(n_el):
                    vel[i] = -1.0
            return qf_capi.QF_OK

    ensure_calls = 0

    class _PreloadedQF:
        def __init__(self, lib_obj: Any) -> None:
            self.lib = lib_obj
            self.xfm = xfm_h

        def ensure(self) -> None:
            nonlocal ensure_calls
            ensure_calls += 1

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(sil, {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())})
        up_st = root / "minimax_h3_upscaler.safetensors"
        _write_safetensors_raw(up_st, {"up.weight": ("F16", [1, 1], b"\x00" * 2)})
        lms = root / "minimax_h3_lms_v1.0_r64.safetensors"
        _write_safetensors_raw(
            lms,
            {
                "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
                "diffusion_model.blocks.0.attn.to_q.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
            },
        )
        fp = _stub_folder_paths(root)

        # 1) 4K (3840x2160) -> tiled bp_dims shrink to active tile (2048x2048), step-outer/tile-inner order, crop to (1,24,2,135,240), ensure() called even when xfm != None!
        lib_4k = _Regen5FixLib()
        mp_preloaded = SimpleNamespace(model=SimpleNamespace(_qf=_PreloadedQF(lib_4k)))
        out_4k_a, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_preloaded,
            None,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k_ic",
            target_resolution="4k",
            refine_steps=3,
            seed=42,
            tile_mode="tiled",
            latent_tile_size=128,
            latent_tile_overlap=16,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert ensure_calls == 1  # unconditional ensure() hot-syncs even when xfm was already populated
        assert lib_4k.bp_dims == [(2048, 2048)]
        assert tuple(out_4k_a["samples"].shape) == (1, 24, 2, 135, 240)
        # Step-outer / tile-inner order: all tiles at step 0, then step 1, then step 2
        step_indices = [item[0] for item in lib_4k.step_trace]
        n_tiles = len(set((y, x) for _, y, x in lib_4k.step_trace))
        assert n_tiles > 1
        assert step_indices == [s for s in range(3) for _ in range(n_tiles)]
        assert lib_4k.step_trace[:n_tiles] == lib_4k.step_trace[n_tiles : 2 * n_tiles] or [
            (y, x) for _, y, x in lib_4k.step_trace[:n_tiles]
        ] == [(y, x) for _, y, x in lib_4k.step_trace[n_tiles : 2 * n_tiles]]

        # Determinism & seed variance for sigma_0 noise
        out_4k_same, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_preloaded,
            None,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k_ic",
            target_resolution="4k",
            refine_steps=3,
            seed=42,
            tile_mode="tiled",
            latent_tile_size=128,
            latent_tile_overlap=16,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert ensure_calls == 2
        assert torch.equal(out_4k_a["samples"], out_4k_same["samples"])

        out_4k_diff, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_preloaded,
            None,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k_ic",
            target_resolution="4k",
            refine_steps=3,
            seed=99,
            tile_mode="tiled",
            latent_tile_size=128,
            latent_tile_overlap=16,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert not torch.equal(out_4k_a["samples"], out_4k_diff["samples"])

        # 2) RaisedCosine mask border & smoothness check + smooth overlap blend under asymmetric tile velocities
        plans = qhr._build_openh3_multidiffusion_tiles(68, 120, 64, 64, 8, patch=2, device=torch.device("cpu"), torch_mod=torch)
        first_mask = plans[0][5][0, 0, 0]
        last_mask = plans[-1][5][0, 0, 0]
        assert float(first_mask[0, 0].item()) == 1.0  # outer canvas border stays 1.0
        assert float(last_mask[-1, -1].item()) == 1.0  # outer canvas border stays 1.0
        assert float(first_mask.min().item()) >= float(torch.tensor(1e-4, dtype=torch.float32).item()) > 0.0

        lib_seam = _Regen5FixLib()
        lib_seam.seam_bias_mode = True
        mp_seam = SimpleNamespace(model=SimpleNamespace(_qf=_PreloadedQF(lib_seam)))
        out_seam, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_seam,
            None,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k",
            target_resolution="2k",
            refine_steps=3,
            seed=0,
            tile_mode="tiled",
            latent_tile_size=128,
            latent_tile_overlap=16,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert lib_seam.bp_dims == [(2048, 1440)]
        assert tuple(out_seam["samples"].shape) == (1, 24, 2, 90, 160)
        # Across overlap x=[112..128) (win_pw=64 -> x1=128, next_x0=56 -> x0=112), RaisedCosine transitions strictly monotonically!
        # Compare vs zero-seed noise baseline to isolate the blended tile delta cleanly:
        gen_b = torch.Generator(device="cpu").manual_seed(0)
        s0_2k = float(qhr._regen_specs().sigmas_2k_3step[0])
        noise_b = torch.randn((1, 24, 2, 90, 160), generator=gen_b, dtype=torch.float32) * s0_2k
        delta_row = out_seam["samples"][0, 0, 0, 10, 112:128] - noise_b[0, 0, 0, 10, 112:128]
        assert float(delta_row[0].item()) > float(delta_row[-1].item()) > 0.0
        diffs = delta_row[:-1] - delta_row[1:]
        assert bool((diffs > 0.0).all().item())

        # 3) Single-tile 2K direct route: clears residual ROI via set_roi_fn(None) and NEVER sets active QFStepRoi
        lib_2k_direct = _Regen5FixLib()
        mp_2k = SimpleNamespace(model=SimpleNamespace(_qf=_PreloadedQF(lib_2k_direct)))
        out_2k, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_2k,
            None,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k",
            target_resolution="2k",
            refine_steps=3,
            tile_mode="full",
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert lib_2k_direct.bp_dims == [(2560, 1440)]
        assert lib_2k_direct.roi_trace == [None]
        assert [x[0] for x in lib_2k_direct.step_trace] == [0, 1, 2]
        assert lib_2k_direct.streams == [("session_begin", 0), ("step", 0), ("step", 0), ("step", 0)]

        # 3b) Mocked CUDA stream passthrough: default 0 -> 1 sentinel & custom 0xFACE9999 preserved across upscaler_run/session_begin/step
        err_vae = SimpleNamespace(
            first_stage_model=SimpleNamespace(
                latents_mean=[0.25 * (i + 1) for i in range(24)],
                latents_std=[0.5 + 0.05 * i for i in range(24)],
            )
        )
        for mock_raw_stream, exp_ps in ((0, 1), (0xFACE9999, 0xFACE9999)):
            lib_ps = _Regen5FixLib()
            mp_ps = SimpleNamespace(model=SimpleNamespace(_qf=_PreloadedQF(lib_ps)))
            orig_stream_fn = qhr._qf_vsr._cuda_stream_ptr  # noqa: SLF001
            fake_torch_cuda = SimpleNamespace(
                current_stream=lambda _d: SimpleNamespace(cuda_stream=mock_raw_stream),
                is_available=lambda: True,
            )
            fake_cuda_dev = SimpleNamespace(type="cuda", index=0)
            qhr._qf_vsr._cuda_stream_ptr = (  # noqa: SLF001
                lambda _dev, _tm: orig_stream_fn(fake_cuda_dev, SimpleNamespace(cuda=fake_torch_cuda))
            )
            try:
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_ps,
                    err_vae,
                    [[torch.zeros((1, 8, 4096)), {}]],
                    {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.bfloat16)},
                    variant="regenerate_2k",
                    target_resolution="2k",
                    upscale_model="minimax_h3_upscaler.safetensors",
                    sharpness=3,
                    refine_steps=1,
                    tile_mode="full",
                    decode_output=False,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            finally:
                qhr._qf_vsr._cuda_stream_ptr = orig_stream_fn  # noqa: SLF001
            assert lib_ps.streams == [("upscaler_run", exp_ps), ("session_begin", exp_ps), ("step", exp_ps)]

        # 4) C-API error diagnostics propagate qf_last_error() cleanly & survive missing qf_last_error
        for fail_op, diag in (
            ("sharp", b"QF:SHARP_DIAG: invalid curve"),
            ("up_create", b"QF:UP_CREATE_DIAG: bad upscaler weights"),
            ("up_run", b"QF:UP_RUN_DIAG: upscaler shape mismatch"),
            ("session_begin", b"QF:MHP_PATCH: even patch grid required"),
            ("step", b"QF:STEP_DIAG: transformer failure"),
            ("session_end", b"QF:END_DIAG: session finalize failed"),
            ("roi", b"QF:ROI_DIAG: invalid roi"),
        ):
            lib_err = _Regen5FixLib(fail_op=fail_op, last_err_bytes=diag)
            mp_err = SimpleNamespace(model=SimpleNamespace(_qf=_PreloadedQF(lib_err)))
            _assert_raises(
                RuntimeError,
                qhr.QuantFuncOpenH3Regenerate().regenerate,
                mp_err,
                err_vae,
                [[torch.zeros((1, 8, 4096)), {}]],
                {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
                variant="regenerate_2k",
                target_resolution="2k",
                upscale_model="minimax_h3_upscaler.safetensors",
                sharp_model="minimax_h3_lms_v1.0_r64.safetensors",
                tile_mode="tiled" if fail_op == "roi" else "auto",
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
                match=diag.decode("utf-8").split(":")[1],
            )
        qhr.clear_upscaler_cache()

        lib_no_le = _Regen5FixLib(fail_op="session_begin", with_last_err=False)
        mp_no_le = SimpleNamespace(model=SimpleNamespace(_qf=_PreloadedQF(lib_no_le)))
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            mp_no_le,
            None,
            [[torch.zeros((1, 8, 4096)), {}]],
            {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
            variant="regenerate_2k",
            target_resolution="2k",
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
            match="qf_xfm_session_begin",
        )


def test_openh3_4k_axis_tile_intervals_uniform_symmetric_overlap() -> None:
    # 4K (full_pw=120, full_ph=68) with tile=64 (32 patches), overlap=8 (4 patches) -> symmetric intervals
    x_4k = qhr._axis_tile_intervals(120, 32, 4)  # noqa: SLF001
    assert x_4k == [(0, 32), (22, 54), (44, 76), (66, 98), (88, 120)]
    x_overlaps = [x_4k[i][1] - x_4k[i + 1][0] for i in range(len(x_4k) - 1)]
    assert x_overlaps == [10, 10, 10, 10]

    y_4k = qhr._axis_tile_intervals(68, 32, 4)  # noqa: SLF001
    assert y_4k == [(0, 32), (18, 50), (36, 68)]
    assert [y_4k[i][1] - y_4k[i + 1][0] for i in range(len(y_4k) - 1)] == [14, 14]

    # 2K exact regression check
    assert qhr._axis_tile_intervals(80, 64, 8) == [(0, 64), (16, 80)]  # noqa: SLF001

    # Partition-of-unity sum across all 4K columns (eliminates tail 8/56 overlap kink)
    plans = qhr._build_openh3_multidiffusion_tiles(  # noqa: SLF001
        68, 120, 32, 32, 4, patch=2, device=torch.device("cpu"), torch_mod=torch
    )
    w_sum = torch.zeros((136, 240), dtype=torch.float32)
    for y0, y1, x0, x1, _roi, mask_2d in plans:
        w_sum[y0:y1, x0:x1] += mask_2d[0, 0, 0]
    assert float((w_sum - 1.0).abs().max().item()) < 1e-4


def test_openh3_upscaler_cache_lru_low_vram_and_auto_tile_t32() -> None:
    """T32: single-tile zero ROI, LRU upscaler cache/evict/low-VRAM unload, latent_tile_size=0 auto tile & bounds."""
    spec = qhr.QuantFuncOpenH3Regenerate.INPUT_TYPES()
    assert spec["optional"]["latent_tile_size"][1]["min"] == 0
    specs = qhr._regen_specs()  # noqa: SLF001
    assert specs.upscaler_cache_max_entries == 2

    class _T32Lib:
        def __init__(self) -> None:
            self.next_h = 0x9100
            self.up_create = 0
            self.up_run = 0
            self.up_unload: list[tuple[int, int]] = []
            self.up_destroy: list[int] = []
            self.up_tiles: list[tuple[int, int]] = []
            self.roi_trace: list[Any] = []
            self.step_count = 0

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, _p: Any, out_p: Any) -> int:
            self.up_create += 1
            self.next_h += 1
            out_p._obj.value = self.next_h
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, u: Any) -> None:
            self.up_destroy.append(int(getattr(u, "value", u)))

        def qf_upscaler_run(self, _u: Any, p_ptr: Any) -> int:
            p = p_ptr._obj
            self.up_run += 1
            self.up_tiles.append((int(p.tile_h), int(p.tile_w)))
            return qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, u: Any, req: Any, out_freed: Any) -> int:
            self.up_unload.append((int(getattr(u, "value", u)), int(getattr(req, "value", req))))
            out_freed._obj.value = 1024
            return qf_capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, out_b: Any) -> int:
            out_b._obj.value = 0
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, _x: Any, _sp: Any, _cp: Any, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, _x: Any, ptr: Any) -> int:
            self.roi_trace.append(None if ptr is None else (int(ptr._obj.target_patch_y0), int(ptr._obj.target_patch_x0)))
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            out_s._obj.value = 0x9901
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            self.step_count += 1
            return qf_capi.QF_OK

    qhr.clear_upscaler_cache()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(
            sil,
            {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
        )
        for idx in (1, 2, 3):
            _write_safetensors_raw(root / f"up_{idx}.safetensors", {f"w{idx}": ("F16", [1, 1], b"\x00" * 2)})
        fp = _stub_folder_paths(root)
        fake_vae = SimpleNamespace(
            first_stage_model=SimpleNamespace(
                latents_mean=[0.1] * 24,
                latents_std=[1.0] * 24,
            )
        )

        gib = 1024 * 1024 * 1024
        lib = _T32Lib()
        mp = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib, xfm=0x9001, ensure=lambda: None)))
        base_pos = [[torch.zeros((1, 4, 4096)), {}]]
        base_samples = {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)}

        # 1) 24 GiB VRAM + latent_tile_size=0: 2K -> 1 tile (roi_trace==[None], no unload), 4K -> <=4 tiles (2 tiles)!
        env_clean = {k: v for k, v in os.environ.items() if k != "QF_VRAM_BUDGET_MB"}
        with _mock.patch.dict(os.environ, env_clean, clear=True), \
             _mock.patch.object(torch.cuda, "is_available", return_value=True), \
             _mock.patch.object(torch.cuda, "mem_get_info", return_value=(22 * gib, 24 * gib)):
            out_2k, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                upscale_model="up_1.safetensors",
                refine_steps=2,
                tile_mode="auto",
                latent_tile_size=0,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_2k["regen_meta"]["latent_tile_size"] == 160
            assert lib.roi_trace == [None]
            assert lib.step_count == 2  # 2K single tile -> 1 tile * 2 steps
            assert lib.up_create == 1 and lib.up_run == 1 and len(lib.up_destroy) == 0
            assert len(lib.up_unload) == 0

            # 4K on 24 GiB with latent_tile_size=0 -> eff_tile=160 -> 2 tiles (<= 4 tiles) & hits cache for up_1!
            lib.roi_trace.clear()
            lib.step_count = 0
            out_4k, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="4k",
                upscale_model="up_1.safetensors",
                refine_steps=1,
                tile_mode="auto",
                latent_tile_size=0,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_4k["regen_meta"]["latent_tile_size"] == 160
            assert 2 <= lib.step_count <= 4
            assert lib.roi_trace[-1] is None
            assert lib.up_create == 1 and lib.up_run == 2 and len(lib.up_destroy) == 0

            # Explicit tile_mode="tiled", latent_tile_size=64 on 24 GiB obeys caller strictly (64).
            out_expl_tiled, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                refine_steps=1,
                tile_mode="tiled",
                latent_tile_size=64,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_expl_tiled["regen_meta"]["latent_tile_size"] == 64

            # Explicit custom latent_tile_size=128 in tile_mode="auto" obeys caller strictly (128).
            out_expl_auto, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                refine_steps=1,
                tile_mode="auto",
                latent_tile_size=128,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_expl_auto["regen_meta"]["latent_tile_size"] == 128

            # LRU eviction on max_entries=2: load up_2 (cached), load up_3 -> evicts & destroys up_1!
            qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                upscale_model="up_2.safetensors",
                refine_steps=1,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert lib.up_create == 2 and len(lib.up_destroy) == 0

            qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                upscale_model="up_3.safetensors",
                refine_steps=1,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert lib.up_create == 3 and len(lib.up_destroy) == 1
            assert lib.up_destroy[0] == 0x9101  # Oldest LRU entry (up_1) evicted first

        # 2) Mid VRAM (15 GiB T4) -> eff_tile=112
        with _mock.patch.dict(os.environ, env_clean, clear=True), \
             _mock.patch.object(torch.cuda, "is_available", return_value=True), \
             _mock.patch.object(torch.cuda, "mem_get_info", return_value=(14 * gib, 15 * gib)):
            out_t4, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                refine_steps=1,
                tile_mode="auto",
                latent_tile_size=0,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_t4["regen_meta"]["latent_tile_size"] == 112

        # 3) Low VRAM (6 GiB via mem_get_info AND 48 GiB capped by QF_VRAM_BUDGET_MB=5200) -> tile=64 & up_unload!
        with _mock.patch.dict(os.environ, env_clean, clear=True), \
             _mock.patch.object(torch.cuda, "is_available", return_value=True), \
             _mock.patch.object(torch.cuda, "mem_get_info", return_value=(5 * gib, 6 * gib)):
            out_6g, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                upscale_model="up_3.safetensors",
                refine_steps=1,
                tile_mode="auto",
                latent_tile_size=0,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_6g["regen_meta"]["latent_tile_size"] == 64
            assert len(lib.up_unload) == 1 and lib.up_unload[0][1] == qf_capi.QF_UINT64_MAX

        with _mock.patch.dict(os.environ, {**env_clean, "QF_VRAM_BUDGET_MB": "5200"}, clear=True), \
             _mock.patch.object(torch.cuda, "is_available", return_value=True), \
             _mock.patch.object(torch.cuda, "mem_get_info", return_value=(44 * gib, 48 * gib)):
            out_cap, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                upscale_model="up_3.safetensors",
                refine_steps=1,
                tile_mode="auto",
                latent_tile_size=0,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_cap["regen_meta"]["latent_tile_size"] == 64
            assert len(lib.up_unload) == 2

            # Negative control: overlap >= resolved eff_tile_size (64) rejected!
            _assert_raises(
                ValueError,
                qhr.QuantFuncOpenH3Regenerate().regenerate,
                mp,
                fake_vae,
                base_pos,
                base_samples,
                variant="regenerate_2k",
                target_resolution="2k",
                tile_mode="auto",
                latent_tile_size=0,
                latent_tile_overlap=64,
                decode_output=False,
                _folder_paths=fp,
                match="latent_tile_overlap",
            )

        # Negative controls for invalid latent_tile_size
        for bad_tile in (-8, 8, True, 520):
            _assert_raises(
                ValueError,
                qhr.QuantFuncOpenH3Regenerate().regenerate,
                mp,
                fake_vae,
                base_pos,
                base_samples,
                latent_tile_size=bad_tile,
                decode_output=False,
                _folder_paths=fp,
                match="latent_tile_size",
            )

        qhr.clear_upscaler_cache()
        # up_1@24G, up_2@24G, up_3@24G, up_3@6G, up_3@5200M (vram_budget_mb separates cache keys) -> 5 created & destroyed
        assert lib.up_create == 5 and len(lib.up_destroy) == 5


def test_upscaler_cache_multithread_lock_safety() -> None:
    """T43: 4 threads concurrently running regenerate + LRU eviction + clear_upscaler_cache -> 0 UAF/race/leak."""
    qhr.clear_upscaler_cache()

    class _ThreadSafeAuditLib:
        def __init__(self) -> None:
            self.mu = threading.Lock()
            self.next_h = 0xA000
            self.created: set[int] = set()
            self.destroyed: set[int] = set()
            self.active_ops: dict[int, int] = {}
            self.violations: list[str] = []
            self.run_count = 0
            self.unload_count = 0

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, _p: Any, out_p: Any) -> int:
            with self.mu:
                self.next_h += 1
                h = self.next_h
                self.created.add(h)
                self.active_ops[h] = 0
            out_p._obj.value = h
            return qf_capi.QF_OK

        def qf_upscaler_run(self, u: Any, _p: Any) -> int:
            h = int(getattr(u, "value", u))
            with self.mu:
                if h in self.destroyed:
                    self.violations.append(f"UAF: run on destroyed handle {h:#x}")
                if self.active_ops.get(h, 0) > 0:
                    self.violations.append(f"RACE: concurrent op on handle {h:#x}")
                self.active_ops[h] = self.active_ops.get(h, 0) + 1
                self.run_count += 1
            time.sleep(0.002)
            with self.mu:
                if h in self.destroyed:
                    self.violations.append(f"UAF: handle {h:#x} destroyed mid-run")
                self.active_ops[h] -= 1
            return qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, u: Any, _req: int, out_freed: Any) -> int:
            h = int(getattr(u, "value", u))
            with self.mu:
                if h in self.destroyed:
                    self.violations.append(f"UAF: unload on destroyed handle {h:#x}")
                if self.active_ops.get(h, 0) > 0:
                    self.violations.append(f"RACE: concurrent unload on handle {h:#x}")
                self.active_ops[h] = self.active_ops.get(h, 0) + 1
                self.unload_count += 1
            time.sleep(0.001)
            with self.mu:
                if h in self.destroyed:
                    self.violations.append(f"UAF: handle {h:#x} destroyed mid-unload")
                self.active_ops[h] -= 1
            out_freed._obj.value = 512
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, u: Any) -> None:
            h = int(getattr(u, "value", u))
            with self.mu:
                if h in self.destroyed:
                    self.violations.append(f"DOUBLE_DESTROY: handle {h:#x}")
                if self.active_ops.get(h, 0) > 0:
                    self.violations.append(f"UAF: destroy while handle {h:#x} is active ({self.active_ops[h]})")
                self.destroyed.add(h)

        def qf_upscaler_resident_vram_bytes(self, _u: Any, out_b: Any) -> int:
            out_b._obj.value = 0
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, _x: Any, _sp: Any, _cp: Any, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, _x: Any, _ptr: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            out_s._obj.value = 0xA901
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(
            sil,
            {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
        )
        up_names = [f"mt_up_{i}.safetensors" for i in range(3)]
        for name in up_names:
            _write_safetensors_raw(root / name, {"w": ("F16", [1, 1], b"\x00" * 2)})
        fp = _stub_folder_paths(root)
        fake_vae = SimpleNamespace(first_stage_model=SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24))
        lib = _ThreadSafeAuditLib()
        mp = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib, xfm=0xA101, ensure=lambda: None)))

        errors: list[BaseException] = []
        barrier = threading.Barrier(4)

        def _worker(tid: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                node = qhr.QuantFuncOpenH3Regenerate()
                for step in range(8):
                    up_name = up_names[(tid + step) % len(up_names)]
                    node.regenerate(
                        mp,
                        fake_vae,
                        [[torch.zeros((1, 4, 4096)), {}]],
                        {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
                        variant="regenerate_2k",
                        target_resolution="2k",
                        upscale_model=up_name,
                        refine_steps=1,
                        tile_mode="full",
                        decode_output=False,
                        freeze_clean_audio=True,
                        _folder_paths=fp,
                    )
                    if (step + tid) % 3 == 0:
                        qhr.clear_upscaler_cache()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with _mock.patch.dict(os.environ, {"QF_VRAM_BUDGET_MB": "5200"}):
            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
                assert not t.is_alive(), "Worker thread deadlocked"

        qhr.clear_upscaler_cache()
        assert not errors, f"Worker exceptions: {errors!r}"
        assert not lib.violations, f"Concurrency/UAF violations: {lib.violations!r}"
        assert lib.run_count == 32
        assert lib.unload_count == 32
        assert len(lib.created) >= 3
        assert lib.destroyed == lib.created


def test_openh3_regen_dial_opts_passthrough_and_tiled_bp_dims() -> None:
    """Verify QFModelPatcher.dial_opts() (attention_backend/sparse) passthrough & tiled bp_dims clamping."""

    class _DialAuditLib:
        def __init__(self) -> None:
            self.bp_dims: list[tuple[int, int]] = []
            self.sess_opts: list[dict[str, Any]] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, _p: Any, _out: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, _u: Any) -> None:
            return None

        def qf_upscaler_run(self, _u: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, _u: Any, _t: Any, _o: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, _o: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, _x: Any, _a: Any, _b: Any, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, _x: Any, _ptr: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            bp = bp_ptr._obj
            self.bp_dims.append((int(bp.width), int(bp.height)))
            raw_json = bp.options_json.decode("utf-8") if bp.options_json else "{}"
            self.sess_opts.append(json.loads(raw_json))
            out_s._obj.value = 0xB101
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(
            sil,
            {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
        )
        fp = _stub_folder_paths(root)
        fake_vae = SimpleNamespace(first_stage_model=SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24))
        base_pos = [[torch.zeros((1, 4, 4096)), {}]]
        base_samples = {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)}

        # 1) Real QFModelPatcher topology: dial_opts() lives on model.model (inner QFH3Model),
        #    while tiled 4K shrinks bp_dims to active tile size (2048x2048).
        #    8-step Stage-2 preserves dial sparse={"topk": 16}; <=4-step forces {"enabled": False}.
        lib = _DialAuditLib()
        mp_dial = SimpleNamespace(
            model=SimpleNamespace(
                _qf=SimpleNamespace(lib=lib, xfm=0xB201, ensure=lambda: None),
                dial_opts=lambda: {
                    "attention_backend": "int8",
                    "sparse": {"topk": 16},
                },
            ),
        )
        qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_dial,
            fake_vae,
            base_pos,
            base_samples,
            variant="regenerate_2k_ic",
            target_resolution="4k",
            refine_steps=8,
            tile_mode="tiled",
            latent_tile_size=128,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert lib.bp_dims == [(2048, 2048)]
        assert lib.sess_opts[0]["attention_backend"] == "int8"
        assert lib.sess_opts[0]["sparse"] == {"topk": 16}

        # 2) <=4-step forces sparse={"enabled": False} (even when dial_opts returns {"topk": 16} or fails);
        #    tile_mode="full" preserves full 4K bp_dims.
        qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_dial,
            fake_vae,
            base_pos,
            base_samples,
            variant="regenerate_2k",
            target_resolution="4k",
            refine_steps=1,
            tile_mode="tiled",
            latent_tile_size=128,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert lib.sess_opts[1]["attention_backend"] == "int8"
        assert lib.sess_opts[1]["sparse"] == {"enabled": False}

        def _broken_dial() -> dict[str, Any]:
            raise RuntimeError("_video_enhance not configured")

        mp_broken = SimpleNamespace(
            model=SimpleNamespace(
                _qf=SimpleNamespace(lib=lib, xfm=0xB201, ensure=lambda: None),
                dial_opts=_broken_dial,
            ),
        )
        qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_broken,
            fake_vae,
            base_pos,
            base_samples,
            variant="regenerate_2k",
            target_resolution="4k",
            refine_steps=1,
            tile_mode="full",
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert lib.bp_dims == [(2048, 2048), (2048, 2048), (3840, 2176)]
        assert "attention_backend" not in lib.sess_opts[2]
        assert lib.sess_opts[2]["sparse"] == {"enabled": False}

        # 3) Mutation arm: removing model.model unwrap drops inner dial_opts() from QFModelPatcher
        qhr_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
        qhr_src = qhr_path.read_text(encoding="utf-8")
        dial_anchor = '    inner_model = getattr(model, "model", model)\n'
        assert dial_anchor in qhr_src
        mut_src = qhr_src.replace(dial_anchor, "    inner_model = model\n", 1)
        mut_ns: dict[str, Any] = {
            "__file__": str(qhr_path),
            "__name__": "_mut_qhr_dial_unwrap",
            "__package__": "qf_internal.vsr",
        }
        exec(compile(mut_src, str(qhr_path), "exec"), mut_ns)  # noqa: S102
        mut_lib = _DialAuditLib()
        mut_mp = SimpleNamespace(
            model=SimpleNamespace(
                _qf=SimpleNamespace(lib=mut_lib, xfm=0xB201, ensure=lambda: None),
                dial_opts=lambda: {"attention_backend": "int8", "sparse": {"topk": 16}},
            ),
        )
        mut_ns["QuantFuncOpenH3Regenerate"]().regenerate(
            mut_mp,
            fake_vae,
            base_pos,
            base_samples,
            variant="regenerate_2k_ic",
            target_resolution="4k",
            refine_steps=8,
            tile_mode="tiled",
            latent_tile_size=128,
            decode_output=False,
            freeze_clean_audio=True,
            _folder_paths=fp,
        )
        assert "attention_backend" not in mut_lib.sess_opts[0]
        assert "sparse" not in mut_lib.sess_opts[0]


def test_openh3_regen_6gb_upscaler_budget_unload_and_token_tags() -> None:
    """Verify up_create.config_json vram_budget_mb + cache separation, <=7 GiB pre-decode xfm_unload, and minimax_token_tags."""

    class _VramBudgetLib:
        def __init__(self) -> None:
            self.up_cfgs: list[dict[str, Any]] = []
            self.up_handles = 0
            self.xfm_unloads: list[int] = []
            self.sess_opts: list[dict[str, Any]] = []
            self.events: list[str] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, p_ptr: Any, out_p: Any) -> int:
            p = p_ptr._obj
            cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
            self.up_cfgs.append(cfg)
            self.up_handles += 1
            out_p._obj.value = 0xC100 + self.up_handles
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, _u: Any) -> None:
            return None

        def qf_upscaler_run(self, _u: Any, _p: Any) -> int:
            self.events.append("upscaler_run")
            return qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, _u: Any, _t: Any, _o: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, _o: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, _x: Any, _a: Any, _b: Any, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, _x: Any, _ptr: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_unload_vram(self, _x: Any, bytes_requested: Any, out_freed: Any) -> int:
            self.xfm_unloads.append(int(getattr(bytes_requested, "value", bytes_requested)))
            self.events.append("xfm_unload")
            if out_freed is not None:
                out_freed._obj.value = 128 * 1024 * 1024
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            bp = bp_ptr._obj
            self.sess_opts.append(json.loads(bp.options_json.decode("utf-8")) if bp.options_json else {})
            out_s._obj.value = 0xC201
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            self.events.append("step")
            return qf_capi.QF_OK

    qhr.clear_upscaler_cache()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_safetensors_raw(
                root / "silence_audio_124f.safetensors",
                {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
            )
            _write_safetensors_raw(root / "up_1.safetensors", {"w1": ("F16", [1, 1], b"\x00" * 2)})
            fp = _stub_folder_paths(root)
            lib = _VramBudgetLib()
            mp = SimpleNamespace(
                model=SimpleNamespace(_qf=SimpleNamespace(lib=lib, xfm=0xC001, ensure=lambda: None)),
            )

            class _FakeVae:
                first_stage_model = SimpleNamespace(
                    latents_mean=[0.1] * 24,
                    latents_std=[1.0] * 24,
                )

                def decode(self, _lat: Any) -> torch.Tensor:
                    lib.events.append("vae_decode")
                    return torch.zeros((1, 1, 8, 8, 3), dtype=torch.float32)

            fake_vae = _FakeVae()
            pos_tagged = [[torch.zeros((1, 4, 4096), dtype=torch.float32), {"minimax_token_tags": [1, 0, 0, 1]}]]
            lat_in = {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)}

            gib = 1024 * 1024 * 1024
            prev_env = os.environ.get("QF_VRAM_BUDGET_MB")
            try:
                with _mock.patch.object(torch.cuda, "mem_get_info", return_value=(44 * gib, 48 * gib)):
                    # 1) 6 GiB (<= 7 GiB): config_json gets vram_budget_mb=6144, tags mapped, xfm_unload(QF_UINT64_MAX) before vae.decode
                    os.environ["QF_VRAM_BUDGET_MB"] = "6144"
                    qhr.QuantFuncOpenH3Regenerate().regenerate(
                        mp,
                        fake_vae,
                        pos_tagged,
                        lat_in,
                        variant="regenerate_2k",
                        target_resolution="4k",
                        upscale_model="up_1.safetensors",
                        refine_steps=1,
                        tile_mode="tiled",
                        latent_tile_size=128,
                        decode_output=True,
                        freeze_clean_audio=True,
                        _folder_paths=fp,
                    )
                    assert lib.up_cfgs == [{"vram_budget_mb": 6144}]
                    assert lib.sess_opts[0]["text_vision_row_ranges"] == [[1, 2]]
                    assert lib.xfm_unloads == [qf_capi.QF_UINT64_MAX] and lib.xfm_unloads[0] > 0
                    assert "xfm_unload" in lib.events and "vae_decode" in lib.events
                    assert lib.events.index("xfm_unload") < lib.events.index("vae_decode")

                    # 2) 16 GiB (> 7 GiB): distinct cache key creates fresh upscaler with 16384 and skips xfm_unload before decode
                    os.environ["QF_VRAM_BUDGET_MB"] = "16384"
                    qhr.QuantFuncOpenH3Regenerate().regenerate(
                        mp,
                        fake_vae,
                        pos_tagged,
                        lat_in,
                        variant="regenerate_2k",
                        target_resolution="4k",
                        upscale_model="up_1.safetensors",
                        refine_steps=1,
                        tile_mode="tiled",
                        latent_tile_size=128,
                        decode_output=True,
                        freeze_clean_audio=True,
                        _folder_paths=fp,
                    )
                    assert lib.up_cfgs == [{"vram_budget_mb": 6144}, {"vram_budget_mb": 16384}]
                    assert lib.up_handles == 2
                    assert lib.xfm_unloads == [qf_capi.QF_UINT64_MAX]
            finally:
                if prev_env is None:
                    os.environ.pop("QF_VRAM_BUDGET_MB", None)
                else:
                    os.environ["QF_VRAM_BUDGET_MB"] = prev_env
    finally:
        qhr.clear_upscaler_cache()


def test_openh3_regen_6gb_unload_uint64_max_empty_cache_and_bf16_euler() -> None:
    """Verify 5632 MB xfm_unload(QF_UINT64_MAX), low-VRAM upscaler empty_cache, 48G zero-unload, and FP32 Euler on BF16."""

    class _UnloadAndEulerLib:
        def __init__(self, *, euler_step_fn: Any = None, fail_up_run: bool = False) -> None:
            self.up_cfgs: list[dict[str, Any]] = []
            self.up_handles = 0
            self.up_unloads: list[int] = []
            self.xfm_unloads: list[int] = []
            self.events: list[str] = []
            self.euler_step_fn = euler_step_fn
            self.fail_up_run = fail_up_run

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"QF:UP_RUN_ERR: injected upscaler failure" if self.fail_up_run else b""

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, p_ptr: Any, out_p: Any) -> int:
            p = p_ptr._obj
            cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
            self.up_cfgs.append(cfg)
            self.up_handles += 1
            out_p._obj.value = 0xD100 + self.up_handles
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, _u: Any) -> None:
            return None

        def qf_upscaler_run(self, _u: Any, _p: Any) -> int:
            self.events.append("upscaler_run")
            return qf_capi.QF_ERR_INTERNAL if self.fail_up_run else qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, _u: Any, bytes_requested: Any, out_freed: Any) -> int:
            self.up_unloads.append(int(getattr(bytes_requested, "value", bytes_requested)))
            self.events.append("upscaler_unload")
            if out_freed is not None:
                out_freed._obj.value = 64 * 1024 * 1024
            return qf_capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, _o: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, _x: Any, _a: Any, _b: Any, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, _x: Any, _ptr: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_unload_vram(self, _x: Any, bytes_requested: Any, out_freed: Any) -> int:
            self.xfm_unloads.append(int(getattr(bytes_requested, "value", bytes_requested)))
            self.events.append("xfm_unload")
            if out_freed is not None:
                out_freed._obj.value = 128 * 1024 * 1024
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp_ptr: Any, out_s: Any) -> int:
            out_s._obj.value = 0xD201
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, sp_ptr: Any) -> int:
            self.events.append("step")
            if self.euler_step_fn is not None:
                self.euler_step_fn(sp_ptr._obj)
            return qf_capi.QF_OK

    class _FakeVae:
        first_stage_model = SimpleNamespace(latents_mean=[0.1] * 24, latents_std=[1.0] * 24)

        def __init__(self, events: list[str]) -> None:
            self._events = events

        def decode(self, _lat: Any) -> torch.Tensor:
            self._events.append("vae_decode")
            return torch.zeros((1, 1, 8, 8, 3), dtype=torch.float32)

    qhr.clear_upscaler_cache()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_safetensors_raw(
                root / "silence_audio_124f.safetensors",
                {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
            )
            _write_safetensors_raw(root / "up_1.safetensors", {"w1": ("F16", [1, 1], b"\x00" * 2)})
            fp = _stub_folder_paths(root)
            gib = 1024 * 1024 * 1024
            env_clean = {k: v for k, v in os.environ.items() if k != "QF_VRAM_BUDGET_MB"}
            pos_in = [[torch.zeros((1, 4, 4096), dtype=torch.float32), {}]]
            lat_in = {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)}

            # 1) Low VRAM (vram_budget_mb=5632 on 48 GiB): upscaler_unload(QF_UINT64_MAX) + empty_cache, then xfm_unload(QF_UINT64_MAX) + empty_cache before vae.decode
            lib_5632 = _UnloadAndEulerLib()
            mp_5632 = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_5632, xfm=0xD001, ensure=lambda: None)))
            with _mock.patch.dict(os.environ, {**env_clean, "QF_VRAM_BUDGET_MB": "5632"}, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", return_value=(44 * gib, 48 * gib)), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_5632.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_5632,
                    _FakeVae(lib_5632.events),
                    pos_in,
                    lat_in,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert lib_5632.up_cfgs == [{"vram_budget_mb": 5632}]
            assert lib_5632.up_unloads == [qf_capi.QF_UINT64_MAX]
            assert lib_5632.xfm_unloads == [qf_capi.QF_UINT64_MAX] and lib_5632.xfm_unloads[0] > 0
            up_un_idx = lib_5632.events.index("upscaler_unload")
            step_idx = lib_5632.events.index("step")
            xfm_un_idx = lib_5632.events.index("xfm_unload")
            dec_idx = lib_5632.events.index("vae_decode")
            assert lib_5632.events.index("upscaler_run") < up_un_idx < step_idx < xfm_un_idx < dec_idx
            assert "empty_cache" in lib_5632.events[up_un_idx + 1 : step_idx]
            assert "empty_cache" in lib_5632.events[xfm_un_idx + 1 : dec_idx]
            assert lib_5632.events.count("empty_cache") == 2

            # 1b) Low VRAM upscaler failure still runs finally cleanup + empty_cache without masking RuntimeError
            lib_fail = _UnloadAndEulerLib(fail_up_run=True)
            mp_fail = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_fail, xfm=0xD002, ensure=lambda: None)))
            with _mock.patch.dict(os.environ, {**env_clean, "QF_VRAM_BUDGET_MB": "5632"}, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", return_value=(44 * gib, 48 * gib)), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_fail.events.append("empty_cache")):
                _assert_raises(
                    RuntimeError,
                    qhr.QuantFuncOpenH3Regenerate().regenerate,
                    mp_fail,
                    _FakeVae(lib_fail.events),
                    pos_in,
                    lat_in,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    _folder_paths=fp,
                    match="UP_RUN_ERR",
                )
            assert lib_fail.up_unloads == [qf_capi.QF_UINT64_MAX]
            assert lib_fail.events == ["upscaler_run", "upscaler_unload", "empty_cache"]

            # 2) High VRAM (48 GiB, vram_budget_mb=0): zero upscaler/xfm unload and zero empty_cache overhead
            lib_48g = _UnloadAndEulerLib()
            mp_48g = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_48g, xfm=0xD003, ensure=lambda: None)))
            with _mock.patch.dict(os.environ, env_clean, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", return_value=(44 * gib, 48 * gib)), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_48g.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_48g,
                    _FakeVae(lib_48g.events),
                    pos_in,
                    lat_in,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert lib_48g.up_cfgs == [{"vram_budget_mb": 48 * 1024}]
            assert lib_48g.up_unloads == []
            assert lib_48g.xfm_unloads == []
            assert "empty_cache" not in lib_48g.events
            assert "vae_decode" in lib_48g.events

            # 2b) 44 GiB card with tight free VRAM (1.5 GiB) after DiT: unload(0) frees transient scratch to 22 GiB -> zero weight eviction
            lib_l40s = _UnloadAndEulerLib()
            mp_l40s = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_l40s, xfm=0xD005, ensure=lambda: None)))
            l40s_mem = iter([(int(1.5 * gib), 44 * gib), (int(1.5 * gib), 44 * gib), (int(1.5 * gib), 44 * gib), (22 * gib, 44 * gib)])
            with _mock.patch.dict(os.environ, env_clean, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=0: next(l40s_mem, (22 * gib, 44 * gib))), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_l40s.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_l40s,
                    _FakeVae(lib_l40s.events),
                    pos_in,
                    lat_in,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert lib_l40s.up_unloads == []
            assert lib_l40s.xfm_unloads == [0]
            assert lib_l40s.events.index("xfm_unload") < lib_l40s.events.index("vae_decode")
            assert lib_l40s.events.count("empty_cache") == 1

            # 2c) 24 GiB card where unload(0) still leaves 4 GiB < 12 GiB: second call evicts exact 8 GiB shortfall
            lib_24g = _UnloadAndEulerLib()
            mp_24g = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_24g, xfm=0xD006, ensure=lambda: None)))
            m24_mem = iter([(2 * gib, 24 * gib), (2 * gib, 24 * gib), (2 * gib, 24 * gib), (4 * gib, 24 * gib)])
            with _mock.patch.dict(os.environ, env_clean, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=0: next(m24_mem, (4 * gib, 24 * gib))), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_24g.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_24g,
                    _FakeVae(lib_24g.events),
                    pos_in,
                    lat_in,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert lib_24g.xfm_unloads == [0, 8 * gib]
            assert lib_24g.events.count("empty_cache") == 2

            # 2d) 44 GiB L40S where free VRAM (14 GiB) > 12 GiB floor but < vae.memory_used_decode (18 GiB):
            # unload(0) triggers to avoid comfy.sd.VAE.decode tiled fallback (x=1280 seam & 4x slower decode)
            lib_est = _UnloadAndEulerLib()
            mp_est = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_est, xfm=0xD007, ensure=lambda: None)))
            est_vae = _FakeVae(lib_est.events)
            est_vae.vae_dtype = torch.float16
            est_vae.memory_used_decode = lambda _sh, _dt=None: 18 * gib
            est_mem = iter([(14 * gib, 44 * gib), (14 * gib, 44 * gib), (14 * gib, 44 * gib), (24 * gib, 44 * gib)])
            with _mock.patch.dict(os.environ, env_clean, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=0: next(est_mem, (24 * gib, 44 * gib))), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_est.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_est,
                    est_vae,
                    pos_in,
                    lat_in,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert lib_est.xfm_unloads == [0]
            assert lib_est.events.count("empty_cache") == 1

            # 2e) 45 GiB L40S with native QuantFuncFastVAE (no memory_used_decode) at 4K 56f (T=14, H=90, W=160):
            # free VRAM (18 GiB) > 12 GiB floor but < ~22.9 GiB shape-aware native estimate -> unload(0) + shortfall
            lib_nat = _UnloadAndEulerLib()
            mp_nat = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_nat, xfm=0xD008, ensure=lambda: None)))
            nat_vae = _FakeVae(lib_nat.events)
            lat_4k_56f = {"samples": torch.zeros((1, 24, 14, 24, 40), dtype=torch.float16)}
            nat_mem = iter([(18 * gib, 45 * gib), (18 * gib, 45 * gib), (18 * gib, 45 * gib), (20 * gib, 45 * gib)])
            with _mock.patch.dict(os.environ, env_clean, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=0: next(nat_mem, (20 * gib, 45 * gib))), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_nat.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_nat,
                    nat_vae,
                    pos_in,
                    lat_4k_56f,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert len(lib_nat.xfm_unloads) == 2 and lib_nat.xfm_unloads[0] == 0 and lib_nat.xfm_unloads[1] > 2 * gib
            assert lib_nat.events.count("empty_cache") == 2

            # 2f) 45 GiB L40S where _QuantFuncFastComfyVAE exposes a Conv-ResNet memory_used_decode (~15 GiB)
            # that underestimates 56f 3D video VAE working set (~28 GiB): shape-aware 5D floor MUST
            # still take max() over est_b and trigger unload(0) + shortfall instead of skipping via elif!
            lib_fvae = _UnloadAndEulerLib()
            mp_fvae = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_fvae, xfm=0xD009, ensure=lambda: None)))
            fvae_under = _FakeVae(lib_fvae.events)
            fvae_under.vae_dtype = torch.bfloat16
            fvae_under.memory_used_decode = lambda _sh, _dt=None: 15 * gib
            fvae_mem = iter([(20 * gib, 45 * gib), (20 * gib, 45 * gib), (20 * gib, 45 * gib), (21 * gib, 45 * gib)])
            with _mock.patch.dict(os.environ, env_clean, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=0: next(fvae_mem, (21 * gib, 45 * gib))), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_fvae.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_fvae,
                    fvae_under,
                    pos_in,
                    lat_4k_56f,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert len(lib_fvae.xfm_unloads) == 2 and lib_fvae.xfm_unloads[0] == 0 and lib_fvae.xfm_unloads[1] > 5 * gib
            assert lib_fvae.events.count("empty_cache") == 2

            # 1c) Low VRAM (5632 MB) with real-shaped VAE patcher: evicts resident VAE both before DiT and after decode
            lib_vaeu = _UnloadAndEulerLib()
            mp_vaeu = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_vaeu, xfm=0xD00A, ensure=lambda: None)))
            vae_unloads: list[tuple[Any, int]] = []
            patched_vae = _FakeVae(lib_vaeu.events)
            patched_vae.patcher = SimpleNamespace(
                offload_device="cpu",
                model_size=lambda: 3 * gib,
                partially_unload=lambda dev, sz: (vae_unloads.append((dev, int(sz))), lib_vaeu.events.append("vae_unload")),
            )
            with _mock.patch.dict(os.environ, {**env_clean, "QF_VRAM_BUDGET_MB": "5632"}, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 _mock.patch.object(torch.cuda, "mem_get_info", return_value=(44 * gib, 48 * gib)), \
                 _mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: lib_vaeu.events.append("empty_cache")):
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_vaeu,
                    patched_vae,
                    pos_in,
                    lat_in,
                    variant="regenerate_2k",
                    target_resolution="4k",
                    upscale_model="up_1.safetensors",
                    refine_steps=1,
                    tile_mode="tiled",
                    latent_tile_size=128,
                    decode_output=True,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert vae_unloads == [("cpu", 3 * gib), ("cpu", 3 * gib)]
            assert lib_vaeu.events.index("vae_unload") < lib_vaeu.events.index("upscaler_run")
            assert lib_vaeu.events[-2:] == ["vae_unload", "empty_cache"]

            # 3) Mutation arm: passing 0 to qf_xfm_unload_vram under 5632 MB is caught
            qhr_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
            qhr_src = qhr_path.read_text(encoding="utf-8")
            unload_anchor = "unload_fn(xfm_ptr, _cabi.c_uint64(_qf_capi.QF_UINT64_MAX), _cabi.byref(freed_u64))"
            assert unload_anchor in qhr_src
            mut_unload_src = qhr_src.replace(unload_anchor, "unload_fn(xfm_ptr, 0, _cabi.byref(freed_u64))", 1)
            mut_unload_ns: dict[str, Any] = {
                "__file__": str(qhr_path),
                "__name__": "_mut_qhr_unload_zero",
                "__package__": "qf_internal.vsr",
            }
            exec(compile(mut_unload_src, str(qhr_path), "exec"), mut_unload_ns)  # noqa: S102
            lib_mut_u = _UnloadAndEulerLib()
            mp_mut_u = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_mut_u, xfm=0xD004, ensure=lambda: None)))
            try:
                with _mock.patch.dict(os.environ, {**env_clean, "QF_VRAM_BUDGET_MB": "5632"}, clear=True), \
                     _mock.patch.object(torch.cuda, "is_available", return_value=True), \
                     _mock.patch.object(torch.cuda, "mem_get_info", return_value=(44 * gib, 48 * gib)), \
                     _mock.patch.object(torch.cuda, "empty_cache", return_value=None):
                    mut_unload_ns["QuantFuncOpenH3Regenerate"]().regenerate(
                        mp_mut_u,
                        _FakeVae(lib_mut_u.events),
                        pos_in,
                        lat_in,
                        variant="regenerate_2k",
                        target_resolution="4k",
                        upscale_model="up_1.safetensors",
                        refine_steps=1,
                        tile_mode="tiled",
                        latent_tile_size=128,
                        decode_output=True,
                        freeze_clean_audio=True,
                        _folder_paths=fp,
                    )
                assert lib_mut_u.xfm_unloads == [0]
                assert lib_mut_u.xfm_unloads != [qf_capi.QF_UINT64_MAX]
            finally:
                mut_unload_ns["clear_upscaler_cache"]()

            # 4) Unchunked BF16 Euler update accumulates in FP32 without BF16 double-rounding truncation (+ mutation kill)
            bf16_lat_in = {"samples": torch.ones((1, 24, 2, 4, 4), dtype=torch.bfloat16)}
            sigmas_3 = qhr.build_openh3_regen_sigmas("regenerate_2k", 3)
            step_dts = [float(sigmas_3[i] - sigmas_3[i + 1]) for i in range(len(sigmas_3) - 1)]
            recorded_steps: list[tuple[torch.Tensor, torch.Tensor, float]] = []

            def _run_bf16_euler_step(
                sp: Any,
                sink: list[tuple[torch.Tensor, torch.Tensor, float]] | None,
            ) -> None:
                raw_in = ctypes.string_at(int(sp.latent_in), int(sp.velocity_out_capacity))
                lat_cur = torch.frombuffer(bytearray(raw_in), dtype=torch.bfloat16).clone().reshape(1, 24, 2, 4, 4)
                vel_cur = (lat_cur.float() * 0.375 + 0.5).to(dtype=torch.bfloat16).contiguous()
                ctypes.memmove(int(sp.velocity_out), int(vel_cur.data_ptr()), int(sp.velocity_out_capacity))
                if sink is not None:
                    sink.append((lat_cur, vel_cur, step_dts[int(sp.step_index)]))

            lib_euler = _UnloadAndEulerLib(euler_step_fn=lambda sp: _run_bf16_euler_step(sp, recorded_steps))
            mp_euler = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_euler, xfm=0xD005, ensure=lambda: None)))
            with _mock.patch.dict(os.environ, env_clean, clear=True), \
                 _mock.patch.object(torch.cuda, "is_available", return_value=False):
                out_euler, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                    mp_euler,
                    None,
                    pos_in,
                    bf16_lat_in,
                    variant="regenerate_2k",
                    target_resolution="custom",
                    target_width=64,
                    target_height=64,
                    upscale_model="none",
                    refine_steps=3,
                    seed=42,
                    tile_mode="full",
                    decode_output=False,
                    freeze_clean_audio=True,
                    _folder_paths=fp,
                )
            assert len(recorded_steps) == 3
            cur_fp32 = recorded_steps[0][0].clone()
            cur_bf16 = recorded_steps[0][0].clone()
            for idx, (lat_seen, vel_seen, dt_val) in enumerate(recorded_steps):
                assert torch.equal(lat_seen, cur_fp32), f"Step {idx} input diverged from FP32 Euler trajectory"
                cur_fp32 = (cur_fp32.float() - vel_seen.float() * dt_val).to(dtype=torch.bfloat16)
                cur_bf16 = cur_bf16 - vel_seen * dt_val
            assert out_euler["samples"].dtype == torch.bfloat16
            assert torch.equal(out_euler["samples"], cur_fp32)
            assert not torch.equal(cur_fp32, cur_bf16)

            euler_anchor = "canvas_lat = (canvas_lat.float() - vel_lat.float() * dt).to(dtype=work_lat.dtype).contiguous()"
            assert euler_anchor in qhr_src
            mut_euler_src = qhr_src.replace(euler_anchor, "canvas_lat = (canvas_lat - vel_lat * dt).contiguous()", 1)
            mut_euler_ns: dict[str, Any] = {
                "__file__": str(qhr_path),
                "__name__": "_mut_qhr_euler_bf16",
                "__package__": "qf_internal.vsr",
            }
            exec(compile(mut_euler_src, str(qhr_path), "exec"), mut_euler_ns)  # noqa: S102

            lib_mut_e = _UnloadAndEulerLib(euler_step_fn=lambda sp: _run_bf16_euler_step(sp, None))
            mp_mut_e = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_mut_e, xfm=0xD006, ensure=lambda: None)))
            try:
                with _mock.patch.dict(os.environ, env_clean, clear=True), \
                     _mock.patch.object(torch.cuda, "is_available", return_value=False):
                    mut_out_euler, _ = mut_euler_ns["QuantFuncOpenH3Regenerate"]().regenerate(
                        mp_mut_e,
                        None,
                        pos_in,
                        bf16_lat_in,
                        variant="regenerate_2k",
                        target_resolution="custom",
                        target_width=64,
                        target_height=64,
                        upscale_model="none",
                        refine_steps=3,
                        seed=42,
                        tile_mode="full",
                        decode_output=False,
                        freeze_clean_audio=True,
                        _folder_paths=fp,
                    )
                assert not torch.equal(mut_out_euler["samples"], cur_fp32)
            finally:
                mut_euler_ns["clear_upscaler_cache"]()
    finally:
        qhr.clear_upscaler_cache()


def test_openh3_native_multigpu_reconcile_entitlement_and_fail_closed() -> None:
    """Verify Open-H3-Regenerate native multi-GPU reconciliation, regen_meta accuracy, entitlement, and fail-closed."""

    class _NativeMgOpenH3Lib:
        def __init__(self) -> None:
            self.authorized = True
            self.entitlement_checks: list[tuple[int, int]] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"multi-gpu license required" if not self.authorized else b""

        def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
            return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
            return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

        def qf_upscaler_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = 0xE101
            return qf_capi.QF_OK

        def qf_upscaler_destroy(self, _u: Any) -> None:
            return None

        def qf_upscaler_run(self, _u: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscaler_unload_vram(self, _u: Any, _b: Any, out_f: Any) -> int:
            if out_f is not None:
                out_f._obj.value = 0
            return qf_capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, out_b: Any) -> int:
            if out_b is not None:
                out_b._obj.value = 0
            return qf_capi.QF_OK

        def qf_xfm_set_sharp_branches(self, _x: Any, _a: Any, _b: Any, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_set_step_roi(self, _x: Any, _ptr: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            out_s._obj.value = 0xE201
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if (int(p.flags) & qf_capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD) and int(p.world_size) >= 2:
                self.entitlement_checks.append((int(p.world_size), int(p.rank)))
                if not self.authorized:
                    return qf_capi.QF_ERR_AUTH
            p.out_num_tiles[0] = 1
            return qf_capi.QF_OK

    node = qhr.QuantFuncOpenH3Regenerate()
    pos_in = [[torch.zeros((1, 4, 4096), dtype=torch.float32), {}]]
    lat_in = {
        "samples": torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32),
        "audio_samples": torch.zeros((1, 124, 64), dtype=torch.float32),
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(
            sil,
            {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
        )
        fp = _stub_folder_paths(root)

        # Shared helper delegation sanity checks
        assert "silence_audio_124f.safetensors" in qhr._list_choices(("audio",), (".safetensors",), folder_paths_mod=fp)
        assert qhr._resolve_file("none", ("audio",), sentinel="none", folder_paths_mod=fp) is None
        sil_hdr, _, _ = qhr._read_safetensors_header(str(sil))
        assert "audio_latent" in sil_hdr

        h3_lib = _NativeMgOpenH3Lib()
        mp_1g = SimpleNamespace(
            model=SimpleNamespace(_qf=SimpleNamespace(lib=h3_lib, xfm=0xE001, device_id=0, ensure=lambda: None))
        )
        mp_2g = SimpleNamespace(
            load_device=torch.device("cuda", 0),
            model=SimpleNamespace(
                _qf=SimpleNamespace(lib=h3_lib, xfm=0xE002, device_id=0, ensure=lambda: None),
                _qf_parallel_cfg={"devices": [0, 1], "strategy": "ulysses_sp"},
            ),
        )
        mp_cold_1g = SimpleNamespace(
            model=SimpleNamespace(
                _qf=SimpleNamespace(
                    _real=None,
                    device_id=0,
                    ensure=lambda: (_ for _ in ()).throw(AssertionError("QFLazyEngine.ensure() must not run on conflict")),
                )
            )
        )

        with _mock.patch.object(
            qf_engine, "enforce_multigpu_entitlement", wraps=qf_engine.enforce_multigpu_entitlement
        ) as spy_ent, _mock.patch.object(torch.cuda, "is_available", return_value=False):
            # 1) 1-GPU native free path (None and matching single-device [0]): 0 entitlement & regen_meta['parallel'] is None
            out_1g, _ = node.regenerate(
                mp_1g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
            assert out_1g["regen_meta"]["parallel"] is None
            out_1g_single, _ = node.regenerate(
                mp_1g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [0], "strategy": "auto"},
                freeze_clean_audio=True,
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
            )
            assert out_1g_single["regen_meta"]["parallel"] is None
            assert spy_ent.call_count == 0
            assert h3_lib.entitlement_checks == []

            # 2) Conflict: 1-GPU loaded model (incl. cold lazy proxy) + multi-GPU override -> fail-closed BEFORE ensure()
            _assert_raises(
                ValueError,
                node.regenerate,
                mp_cold_1g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [0, 1], "strategy": "ulysses_sp"},
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
                match="Loader",
            )
            _assert_raises(
                ValueError,
                node.regenerate,
                mp_1g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [1], "strategy": "auto"},
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
                match="Loader",
            )

            # 3) Positive: matching 2-GPU native execution succeeds, verifies entitlement, and populates regen_meta
            out_2g, _ = node.regenerate(
                mp_2g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [0, 1], "strategy": "ulysses_sp"},
                freeze_clean_audio=True,
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
            )
            assert out_2g["regen_meta"]["parallel"]["devices"] == [0, 1]
            assert out_2g["regen_meta"]["parallel"]["strategy"] == "ulysses_sp"
            assert spy_ent.call_count == 1
            assert h3_lib.entitlement_checks == [(2, 0)]

            # 3b) Inheriting upstream 2-GPU topology when execution parallel_config=None preserves parallel metadata & checks entitlement
            out_2g_inherit, _ = node.regenerate(
                mp_2g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config=None,
                freeze_clean_audio=True,
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
            )
            assert out_2g_inherit["regen_meta"]["parallel"]["devices"] == [0, 1]
            assert spy_ent.call_count == 2

            # 4) Conflict: mismatched devices or strategy against loaded 2-GPU model -> fail-closed ValueError
            _assert_raises(
                ValueError,
                node.regenerate,
                mp_2g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [1, 0], "strategy": "ulysses_sp"},
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
                match="Loader",
            )
            _assert_raises(
                ValueError,
                node.regenerate,
                mp_2g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [0, 1], "strategy": "stage_split"},
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
                match="Loader",
            )

            # 5) Negative: unauthorized multi-GPU entitlement fails closed on native and _runner when lib is supplied
            h3_lib.authorized = False
            _assert_raises(
                RuntimeError,
                node.regenerate,
                mp_2g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [0, 1], "strategy": "ulysses_sp"},
                _folder_paths=fp,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
            )
            _assert_raises(
                RuntimeError,
                node.regenerate,
                mp_2g,
                None,
                pos_in,
                lat_in,
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                parallel_config={"devices": [0, 1], "strategy": "ulysses_sp"},
                _folder_paths=fp,
                _lib=h3_lib,
                _runner=lambda **_kw: {"latent": lat_in["samples"]},
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
            )


class _OpenH3AbiV17StubMixin:
    """Provide minimal ABI v17 Open-H3 symbol stubs (#64..#73) for mock libraries."""

    def qf_default_upscaler_create_params(self) -> qf_capi.QFUpscalerCreateParams:
        return qf_capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerCreateParams))

    def qf_default_upscaler_run_params(self) -> qf_capi.QFUpscalerRunParams:
        return qf_capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(qf_capi.QFUpscalerRunParams))

    def qf_upscaler_create(self, _p: Any, out_p: Any) -> int:
        out_p._obj.value = 0xE101
        return qf_capi.QF_OK

    def qf_upscaler_destroy(self, _u: Any) -> None:
        return None

    def qf_upscaler_run(self, _u: Any, _p: Any) -> int:
        return qf_capi.QF_OK

    def qf_upscaler_unload_vram(self, _u: Any, _b: Any, out_f: Any) -> int:
        if out_f is not None:
            out_f._obj.value = 0
        return qf_capi.QF_OK

    def qf_upscaler_resident_vram_bytes(self, _u: Any, out_b: Any) -> int:
        if out_b is not None:
            out_b._obj.value = 0
        return qf_capi.QF_OK

    def qf_xfm_set_sharp_branches(self, _x: Any, _a: Any, _b: Any, _s: Any) -> int:
        return qf_capi.QF_OK


def test_stable_ctx_key_and_nonfinite_vel_guard() -> None:
    """C12-P/N/M: Stable non-zero cfg_context_key across 3 steps & tiles + non-finite velocity_out RuntimeError + M-C12."""
    xfm_h = 0xAA01
    sess_h = 0xBB02

    def _run_native(node_cls: Any, pos_val: float, *, refine_steps: int = 3, target_res: str = "custom",
                    tile_size: int = 0, poison_val: float | None = None) -> tuple[list[tuple[tuple[int, ...], int]], int]:
        step_log: list[tuple[tuple[int, ...], int]] = []
        cur_roi: list[tuple[int, ...]] = [()]

        class _MockLib(_OpenH3AbiV17StubMixin):
            def qf_version(self) -> bytes:
                return b"0.0.29"

            def qf_auth_configure(self, _cfg: Any) -> int:
                return qf_capi.QF_OK

            def qf_last_error(self) -> bytes:
                return b""

            def qf_xfm_set_step_roi(self, _xfm: Any, ptr: Any) -> int:
                if ptr is None:
                    cur_roi[0] = ()
                else:
                    r = ptr._obj
                    cur_roi[0] = (
                        int(r.target_patch_y0),
                        int(r.target_patch_x0),
                        int(r.target_full_ph),
                        int(r.target_full_pw),
                    )
                return qf_capi.QF_OK

            def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
                return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

            def qf_xfm_session_begin(self, _xfm: Any, _bp: Any, out_s: Any) -> int:
                out_s._obj.value = sess_h
                return qf_capi.QF_OK

            def qf_xfm_session_end(self, _s: Any) -> int:
                return qf_capi.QF_OK

            def qf_default_step_params(self) -> qf_capi.QFStepParams:
                return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

            def qf_xfm_step(self, _sess: Any, sp_ptr: Any) -> int:
                sp = sp_ptr._obj
                step_log.append((cur_roi[0], int(getattr(sp, "cfg_context_key", 0))))
                if poison_val is not None:
                    dt_map = {
                        int(qf_capi.QF_DTYPE_FP32): torch.float32,
                        int(qf_capi.QF_DTYPE_FP16): torch.float16,
                        int(qf_capi.QF_DTYPE_BF16): torch.bfloat16,
                    }
                    dt = dt_map[int(sp.dtype)]
                    elem_sz = torch.tensor([], dtype=dt).element_size()
                    n_elems = max(1, int(sp.velocity_out_capacity) // elem_sz)
                    bad_bytes = torch.full((n_elems,), poison_val, dtype=dt).contiguous().view(torch.uint8)
                    ctypes.memmove(int(sp.velocity_out), bad_bytes.numpy().tobytes(), min(int(sp.velocity_out_capacity), n_elems * elem_sz))
                return qf_capi.QF_OK

        mock_lib = _MockLib()
        lazy_qf = SimpleNamespace(lib=mock_lib, xfm=xfm_h, ensure=lambda: None)
        mp_model = SimpleNamespace(model=SimpleNamespace(_qf=lazy_qf))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sil = root / "silence_audio_124f.safetensors"
            _write_safetensors_raw(
                sil,
                {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
            )
            fp = _stub_folder_paths(root)
            tw, th = (64, 64) if target_res == "custom" else (3840, 2160)
            tmode = "full" if tile_size == 0 else "tiled"
            node_cls().regenerate(
                mp_model,
                SimpleNamespace(),
                [[torch.full((1, 8, 4096), pos_val, dtype=torch.float32), {}]],
                {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
                variant="regenerate_2k",
                target_resolution=target_res,
                target_width=tw,
                target_height=th,
                upscale_model="none",
                refine_steps=refine_steps,
                tile_mode=tmode,
                latent_tile_size=tile_size if tile_size > 0 else 64,
                latent_tile_overlap=8,
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=fp,
            )
        return step_log, len(step_log)

    # C12-P1: 3-step single-tile (max valid steps for regenerate_2k) yields constant non-zero cfg_context_key; distinct context changes key
    log_a, cnt_a = _run_native(qhr.QuantFuncOpenH3Regenerate, 1.0, refine_steps=3)
    keys_a = [k for _roi, k in log_a]
    assert cnt_a == 3 and keys_a[0] != 0 and len(set(keys_a)) == 1
    log_b, cnt_b = _run_native(qhr.QuantFuncOpenH3Regenerate, 2.5, refine_steps=3)
    keys_b = [k for _roi, k in log_b]
    assert cnt_b == 3 and keys_b[0] != 0 and keys_b[0] != keys_a[0]

    # C12-P2: Multi-tile 4K yields distinct keys across tiles, constant across steps per tile
    log_tiles, _ = _run_native(
        qhr.QuantFuncOpenH3Regenerate, 1.0, refine_steps=2, target_res="4k", tile_size=64
    )
    by_tile: dict[tuple[int, ...], set[int]] = {}
    for roi, key in log_tiles:
        assert key != 0
        by_tile.setdefault(roi, set()).add(key)
    assert len(by_tile) >= 2
    assert all(len(ks) == 1 for ks in by_tile.values())
    assert len({next(iter(ks)) for ks in by_tile.values()}) == len(by_tile)

    # C12-N: NaN and Inf vel_out fail immediately with non-finite RuntimeError
    for bad in (float("nan"), float("inf")):
        _assert_raises(
            RuntimeError,
            _run_native,
            qhr.QuantFuncOpenH3Regenerate,
            1.0,
            refine_steps=3,
            poison_val=bad,
            match="non-finite",
        )

    # C12-M: Mutations reverting cfg_context_key or isfinite guard fail immediately
    src_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
    src = src_path.read_text(encoding="utf-8")
    target_key = "        if hasattr(sp, \"cfg_context_key\"):\n            sp.cfg_context_key = _tile_ctx_key(tile_idx)"
    assert target_key in src
    ns_nokey: dict[str, Any] = {
        "__file__": str(src_path),
        "__name__": "_mut_qhr_nokey",
        "__package__": "qf_internal.vsr",
    }
    exec(compile(src.replace(target_key, "        pass", 1), str(src_path), "exec"), ns_nokey)  # noqa: S102
    bad_log, _ = _run_native(ns_nokey["QuantFuncOpenH3Regenerate"], 1.0, refine_steps=2)
    assert all(k == 0 for _r, k in bad_log)

    target_fin = "        if not bool(torch_mod.isfinite(vel_out).all()):"
    assert target_fin in src
    ns_nofin: dict[str, Any] = {
        "__file__": str(src_path),
        "__name__": "_mut_qhr_nofin",
        "__package__": "qf_internal.vsr",
    }
    exec(compile(src.replace(target_fin, "        if False:", 1), str(src_path), "exec"), ns_nofin)  # noqa: S102
    # Mutant lets NaN pass without raising RuntimeError
    _run_native(ns_nofin["QuantFuncOpenH3Regenerate"], 1.0, refine_steps=1, poison_val=float("nan"))


def test_openh3_regen_refine_passthrough_and_default() -> None:
    """UT-A2-12b: OpenH3Regenerate merges _effective_refine_opts (stripping refine_algo), sends native refine_steps on >=0.0.30."""
    from qf_internal.runtime_policy import refine_wire as _qf_refine_wire  # noqa: PLC0415

    mp_path = PLUGIN_ROOT / "qf_internal" / "model_patchers" / "session_mixin.py"
    mp_tree = ast.parse(mp_path.read_text(encoding="utf-8"), filename=str(mp_path))
    mixin_cls = next(n for n in mp_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
    eff_fn = next(n for n in mixin_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_effective_refine_opts")
    eff_ns: dict[str, Any] = {"os": os, "qfe": qf_engine, "_qf_refine_wire": _qf_refine_wire}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[eff_fn], type_ignores=[])), str(mp_path), "exec"), eff_ns)
    real_eff_refine = eff_ns["_effective_refine_opts"]

    def _run_with_refine(node_cls: Any, *, version: bytes, steps: int | None, anchor: str | None = None,
                         custom_opts: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        seen: list[dict[str, Any]] = []

        class _RefLib(_OpenH3AbiV17StubMixin):
            def qf_version(self) -> bytes:
                return version

            def qf_last_error(self) -> bytes:
                return b""

            def qf_xfm_set_step_roi(self, _x: Any, _p: Any) -> int:
                return qf_capi.QF_OK

            def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
                return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

            def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
                raw = bp_ptr._obj.options_json.decode("utf-8") if bp_ptr._obj.options_json else "{}"
                seen.append(json.loads(raw))
                out_s._obj.value = 0xC101
                return qf_capi.QF_OK

            def qf_xfm_session_end(self, _s: Any) -> int:
                return qf_capi.QF_OK

            def qf_default_step_params(self) -> qf_capi.QFStepParams:
                return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

            def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
                return qf_capi.QF_OK

        lib = _RefLib()
        inner = SimpleNamespace(
            _qf=SimpleNamespace(lib=lib, xfm=0xC201, ensure=lambda: None),
            _ENGINE_HAS_DEFAULT_REFINE=True,
            _has_engine_default_refine=lambda: True,
            _qf_refine_steps=steps,
            _qf_refine_step_pct=None,
            _qf_refine_step_anchor=anchor,
        )
        if custom_opts is not None:
            inner._effective_refine_opts = lambda total_steps=None: dict(custom_opts)
        else:
            inner._effective_refine_opts = lambda total_steps=None: real_eff_refine(inner, total_steps=total_steps)
        mp = SimpleNamespace(model=inner)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sil = root / "silence_audio_124f.safetensors"
            _write_safetensors_raw(
                sil,
                {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
            )
            node_cls().regenerate(
                mp,
                SimpleNamespace(),
                [[torch.zeros((1, 4, 4096)), {}]],
                {"samples": torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32)},
                variant="regenerate_2k",
                target_resolution="custom",
                target_width=64,
                target_height=64,
                upscale_model="none",
                refine_steps=3,
                tile_mode="full",
                decode_output=False,
                freeze_clean_audio=True,
                _folder_paths=_stub_folder_paths(root),
            )
        return seen

    # Default H3 Loader (refine_steps=2, anchor='auto') sends single-key native refine_steps on >=0.0.30
    opts_def = _run_with_refine(qhr.QuantFuncOpenH3Regenerate, version=b"0.0.30", steps=2, anchor="auto")[-1]
    assert opts_def["refine_steps"] == 2
    assert "refine_step_pct" not in opts_def
    assert opts_def["refine_step_anchor"] == "auto"
    assert "refine_algo" not in opts_def
    # Explicit refine_steps=0 sends native integer 0 suppression on >=0.0.30
    opts_zero = _run_with_refine(qhr.QuantFuncOpenH3Regenerate, version=b"0.0.30", steps=0)[-1]
    assert opts_zero["refine_steps"] == 0
    assert "refine_step_pct" not in opts_zero
    assert "refine_algo" not in opts_zero
    assert "refine_step_anchor" not in opts_zero
    # Legacy 0.0.29 fallback translates refine_steps to refine_step_pct when anchor is omitted
    opts_v29 = _run_with_refine(qhr.QuantFuncOpenH3Regenerate, version=b"0.0.29", steps=2, anchor=None)[-1]
    assert opts_v29["refine_step_pct"] == qf_engine.refine_steps_to_pct(2, 3)
    assert "refine_steps" not in opts_v29
    # Unconfigured model omits refine_* keys so Engine 0.0.30 applies model default
    opts_none = _run_with_refine(qhr.QuantFuncOpenH3Regenerate, version=b"0.0.30", steps=None)[-1]
    assert not any(k.startswith("refine_") for k in opts_none)
    # Defensive strip even if a custom _effective_refine_opts returns refine_algo
    opts_strip = _run_with_refine(
        qhr.QuantFuncOpenH3Regenerate,
        version=b"0.0.30",
        steps=None,
        custom_opts={"refine_step_pct": 25.0, "refine_algo": "int8convrot", "refine_step_anchor": "ends"},
    )[-1]
    assert opts_strip["refine_step_pct"] == 25.0
    assert opts_strip["refine_step_anchor"] == "ends"
    assert "refine_algo" not in opts_strip
    # Old 0.0.29 engine rejects refine_step_anchor='ends'
    _assert_raises(
        RuntimeError,
        _run_with_refine,
        qhr.QuantFuncOpenH3Regenerate,
        version=b"0.0.29",
        steps=2,
        anchor="ends",
        match="0.0.30",
    )
    # Mutation arm: dropping _effective_refine_opts merge leaves refine_steps missing
    qhr_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
    qhr_src = qhr_path.read_text(encoding="utf-8")
    anchor = '    eff_ref_fn = getattr(inner_model, "_effective_refine_opts", None)\n'
    assert anchor in qhr_src
    mut_ns: dict[str, Any] = {
        "__file__": str(qhr_path),
        "__name__": "_mut_qhr_no_refine",
        "__package__": "qf_internal.vsr",
    }
    exec(compile(qhr_src.replace(anchor, "    eff_ref_fn = None\n", 1), str(qhr_path), "exec"), mut_ns)  # noqa: S102
    mut_opts = _run_with_refine(mut_ns["QuantFuncOpenH3Regenerate"], version=b"0.0.30", steps=2, anchor="auto")[-1]
    assert "refine_steps" not in mut_opts and "refine_step_pct" not in mut_opts


def test_nested_av_latent_roundtrip_and_mutations():
    class _FakeNestedTensor:
        is_nested = True

        def __init__(self, tensors):
            self._tensors = tuple(tensors)

        def unbind(self):
            return self._tensors

    def _run_regen(mod_obj, samples_in):
        pos_in = [[torch.zeros((1, 4, 4096), dtype=torch.float32), {}]]
        lib = SimpleNamespace(qf_version=lambda: b"0.0.31", qf_last_error=lambda: b"")
        mp = SimpleNamespace(
            model=SimpleNamespace(_qf=SimpleNamespace(lib=lib, xfm=0xE010, device_id=0, ensure=lambda: None))
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_safetensors_raw(
                root / "silence_audio_124f.safetensors",
                {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
            )
            fp = _stub_folder_paths(root)
            with (
                _mock.patch.dict(
                    mod_obj.QuantFuncOpenH3Regenerate.regenerate.__globals__,
                    {"_execute_native_openh3_regenerate": lambda *_a, **_kw: out_vid_24},
                ),
                _mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                out_dict, _ = mod_obj.QuantFuncOpenH3Regenerate().regenerate(
                    mp,
                    None,
                    pos_in,
                    samples_in,
                    variant="regenerate_2k",
                    target_resolution="custom",
                    target_width=64,
                    target_height=64,
                    upscale_model="none",
                    refine_steps=3,
                    tile_mode="full",
                    decode_output=False,
                    silence_audio_file="auto",
                    _folder_paths=fp,
                )
        return out_dict

    import importlib.util

    vid_24 = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    out_vid_24 = torch.full_like(vid_24, 7.0)
    aud_32 = torch.ones((1, 32, 16), dtype=torch.float32)

    # Positive 1: NestedTensor-like input preserves container class, refined 24ch video, 32ch audio, and audio_samples
    out_nested = _run_regen(qhr, {"samples": _FakeNestedTensor((vid_24, aud_32))})
    s_nested = out_nested["samples"]
    assert getattr(s_nested, "is_nested", False) is True
    assert type(s_nested) is _FakeNestedTensor
    assert s_nested.unbind()[0].shape[1] == 24
    assert torch.equal(s_nested.unbind()[0], out_vid_24)
    aud_for_vae = s_nested.unbind()[-1] if getattr(s_nested, "is_nested", False) else s_nested
    assert aud_for_vae.shape[1] == 32
    assert torch.equal(aud_for_vae, aud_32)
    assert torch.equal(out_nested["audio_samples"], aud_32)

    # Positive 2: tuple nested input wraps as NestedTensor when comfy.nested_tensor is importable, else tuple
    has_comfy_nested = (
        importlib.util.find_spec("comfy") is not None
        and importlib.util.find_spec("comfy.nested_tensor") is not None
    )
    out_tuple = _run_regen(qhr, {"samples": (vid_24, aud_32)})
    s_tuple = out_tuple["samples"]
    if has_comfy_nested:
        assert getattr(s_tuple, "is_nested", False) is True
        assert s_tuple.unbind()[0].shape[1] == 24
        assert torch.equal(s_tuple.unbind()[0], out_vid_24)
        assert s_tuple.unbind()[-1].shape[1] == 32
        assert torch.equal(s_tuple.unbind()[-1], aud_32)
    else:
        assert isinstance(s_tuple, tuple)
        assert s_tuple[0].shape[1] == 24
        assert torch.equal(s_tuple[0], out_vid_24)
        assert s_tuple[-1].shape[1] == 32
        assert torch.equal(s_tuple[-1], aud_32)

    # Negative / boundary: plain non-nested tensor stays non-nested (with and without audio_samples)
    for plain_in in (
        {"samples": vid_24},
        {"samples": vid_24, "audio_samples": aud_32},
    ):
        out_plain = _run_regen(qhr, plain_in)
        s_plain = out_plain["samples"]
        assert torch.is_tensor(s_plain)
        assert not getattr(s_plain, "is_nested", False)
        assert s_plain.shape[1] == 24
        assert torch.equal(s_plain, out_vid_24)

    # Mutation: disabling was_nested repacking breaks simulated VAEDecodeAudio (gets 24ch instead of 32ch)
    qhr_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
    qhr_src = qhr_path.read_text(encoding="utf-8")
    anchor = "        if was_nested and aud_lat is not None:\n"
    assert anchor in qhr_src
    mut_ns: dict[str, Any] = {
        "__file__": str(qhr_path),
        "__name__": "_mut_qhr_drop_nested",
        "__package__": "qf_internal.vsr",
    }
    exec(compile(qhr_src.replace(anchor, "        if False:\n", 1), str(qhr_path), "exec"), mut_ns)  # noqa: S102
    mut_mod = SimpleNamespace(**mut_ns)
    mut_out = _run_regen(mut_mod, {"samples": _FakeNestedTensor((vid_24, aud_32))})
    mut_s = mut_out["samples"]
    mut_aud = mut_s.unbind()[-1] if getattr(mut_s, "is_nested", False) else mut_s
    _assert_raises(AssertionError, lambda: (_ for _ in ()).throw(AssertionError()) if mut_aud.shape[1] != 32 else None)
    assert mut_aud.shape[1] == 24


def test_decoded_5d_video_flattened_to_4d_image_and_mutation():
    vid_24 = torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32)
    aud_32 = torch.ones((1, 32, 16), dtype=torch.float32)
    pos_in = [[torch.zeros((1, 4, 4096), dtype=torch.float32), {}]]

    def _run_decode(mod_obj, fake_decoded, *, decode_output=True):
        lib = SimpleNamespace(qf_version=lambda: b"0.0.31", qf_last_error=lambda: b"")
        mp = SimpleNamespace(
            model=SimpleNamespace(_qf=SimpleNamespace(lib=lib, xfm=0xE020, device_id=0, ensure=lambda: None))
        )
        fake_vae = SimpleNamespace(decode=lambda _lat: fake_decoded)
        with tempfile.TemporaryDirectory() as tmp:
            fp = _stub_folder_paths(Path(tmp))
            with (
                _mock.patch.dict(
                    mod_obj.QuantFuncOpenH3Regenerate.regenerate.__globals__,
                    {"_execute_native_openh3_regenerate": lambda *_a, **_kw: vid_24},
                ),
                _mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                _lat, img = mod_obj.QuantFuncOpenH3Regenerate().regenerate(
                    mp,
                    fake_vae,
                    pos_in,
                    {"samples": vid_24, "audio_samples": aud_32},
                    variant="regenerate_2k",
                    target_resolution="custom",
                    target_width=64,
                    target_height=64,
                    upscale_model="none",
                    refine_steps=3,
                    tile_mode="full",
                    decode_output=decode_output,
                    silence_audio_file="auto",
                    _folder_paths=fp,
                )
        return img

    # Positive: 5D [B, T, H, W, C] outputs (B=1 and B=2) are flattened to 4D [B*T, H, W, C]
    for b, t in ((1, 12), (2, 6)):
        img_5d = torch.arange(b * t * 64 * 64 * 3, dtype=torch.float32).reshape(b, t, 64, 64, 3)
        out_img = _run_decode(qhr, img_5d)
        assert out_img.ndim == 4
        assert tuple(out_img.shape) == (b * t, 64, 64, 3)
        assert torch.equal(out_img, img_5d.reshape(b * t, 64, 64, 3))

    # Negative / boundary: already-4D decode and decode_output=False stay 4D unchanged
    img_4d = torch.ones((12, 64, 64, 3), dtype=torch.float32)
    out_4d = _run_decode(qhr, img_4d)
    assert out_4d.ndim == 4 and tuple(out_4d.shape) == (12, 64, 64, 3)
    out_nodecode = _run_decode(qhr, img_4d, decode_output=False)
    assert out_nodecode.ndim == 4 and tuple(out_nodecode.shape) == (1, 64, 64, 3)

    # Mutation: removing the 5D->4D flatten leaves a 5D tensor that breaks 4D IMAGE contract
    qhr_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
    qhr_src = qhr_path.read_text(encoding="utf-8")
    anchor = '        if out_img is not None and torch.is_tensor(out_img) and out_img.ndim == len(("b", "t", "h", "w", "c")):\n'
    assert anchor in qhr_src
    mut_ns: dict[str, Any] = {
        "__file__": str(qhr_path),
        "__name__": "_mut_qhr_no_5d_flatten",
        "__package__": "qf_internal.vsr",
    }
    exec(compile(qhr_src.replace(anchor, "        if False:\n", 1), str(qhr_path), "exec"), mut_ns)  # noqa: S102
    mut_img = _run_decode(SimpleNamespace(**mut_ns), torch.zeros((1, 12, 64, 64, 3), dtype=torch.float32))
    _assert_raises(AssertionError, lambda: (_ for _ in ()).throw(AssertionError()) if mut_img.ndim != 4 else None)
    assert mut_img.ndim == 5


def test_openh3_part2_av_conds_step_av_sparse_and_mutations() -> None:
    """Cover 2k_ic av_conds/ref_patch/lifetime, real QFStepAvParams & ModelSamplingAV, sparse<=4 vs 8, stereo & mutations."""
    import io
    import contextlib
    import gc
    import weakref

    class _AvAuditLib(_OpenH3AbiV17StubMixin):
        def __init__(self, *, vid_vel_scale: float = 0.0, aud_vel_fn: Any = None) -> None:
            self.vid_vel_scale = vid_vel_scale
            self.aud_vel_fn = aud_vel_fn
            self.sess_opts: list[dict[str, Any]] = []
            self.rois: list[tuple[int, int, int, int, int, int, int, int] | None] = []
            self.av_calls: list[dict[str, Any]] = []
            self.step_calls = 0
            self.begin_cb: Any = None
            self.end_cb: Any = None

        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_xfm_set_step_roi(self, _x: Any, p: Any) -> int:
            if not p:
                self.rois.append(None)
            else:
                r = p._obj
                self.rois.append((
                    int(r.target_patch_y0), int(r.target_patch_x0),
                    int(r.target_full_ph), int(r.target_full_pw),
                    int(r.ref_patch_y0), int(r.ref_patch_x0),
                    int(r.ref_patch_h), int(r.ref_patch_w),
                ))
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            raw = bp_ptr._obj.options_json.decode("utf-8") if bp_ptr._obj.options_json else "{}"
            opts = json.loads(raw)
            self.sess_opts.append(opts)
            if callable(self.begin_cb):
                self.begin_cb(opts)
            out_s._obj.value = 0xE501
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            if callable(self.end_cb):
                self.end_cb()
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_default_step_av_params(self) -> qf_capi.QFStepAvParams:
            return qf_capi.QFStepAvParams(struct_size=ctypes.sizeof(qf_capi.QFStepAvParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            self.step_calls += 1
            return qf_capi.QF_OK

        def qf_xfm_step_av(self, _s: Any, avp_ptr: Any) -> int:
            avp = avp_ptr._obj
            a_dims = tuple(int(d) for d in avp.audio_dims)
            n_el = a_dims[0] * a_dims[1] * a_dims[2]
            raw_in = ctypes.string_at(avp.audio_latent_in, n_el * 4)
            aud_in_t = torch.frombuffer(bytearray(raw_in), dtype=torch.float32).reshape(a_dims[:3]).clone()
            vel_t = self.aud_vel_fn(aud_in_t, len(self.av_calls), avp) if callable(self.aud_vel_fn) else torch.zeros_like(aud_in_t)
            ctypes.memmove(avp.audio_velocity_out, vel_t.contiguous().numpy().tobytes(), n_el * 4)
            self.av_calls.append({
                "struct_size": int(avp.struct_size),
                "audio_dims": a_dims,
                "audio_dtype": int(avp.audio_dtype),
                "audio_scale": float(avp.audio_scale),
                "audio_capacity": int(avp.audio_velocity_out_capacity),
                "audio_reference_active": int(avp.audio_reference_active),
                "step_index": int(avp.base.step_index),
                "total_steps": int(avp.base.total_steps),
                "aud_in": aud_in_t,
            })
            return qf_capi.QF_OK

    class _FakeNested:
        is_nested = True

        def __init__(self, parts: tuple[Any, ...]) -> None:
            self._parts = parts

        def unbind(self) -> tuple[Any, ...]:
            return self._parts

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sil = root / "silence_audio_124f.safetensors"
        _write_safetensors_raw(
            sil,
            {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
        )
        fp = _stub_folder_paths(root)
        pos_in = [[torch.zeros((1, 4, 4096), dtype=torch.float32), {}]]

        # 1) Stereo L != R pack/unpack round-trip & 4D silence framing
        aud_stereo = torch.zeros((1, 32, 2, 10), dtype=torch.float32)
        aud_stereo[:, :, 0, :] = torch.arange(320, dtype=torch.float32).reshape(1, 32, 10) + 1.0
        aud_stereo[:, :, 1, :] = -(torch.arange(320, dtype=torch.float32).reshape(1, 32, 10) + 100.0)
        packed = qhr._pack_h3_audio_3d(aud_stereo)
        assert tuple(packed.shape) == (1, 20, 32)
        unpacked = qhr._unpack_h3_audio_4d(packed)
        assert torch.equal(unpacked, aud_stereo)

        # U-3 real production silence_audio_124f.safetensors layout: key="audio_latents", BF16, [stereo=2, C=32, Ta=207]
        sil_real = root / "silence_real_u3.safetensors"
        arr_real = torch.zeros((2, 32, 207), dtype=torch.bfloat16)
        arr_real[0, 5, 19] = 1.25
        arr_real[1, 5, 19] = -2.5
        arr_real[0, 31, 206] = 0.75
        arr_real_bytes = arr_real.view(torch.uint8).numpy().tobytes()
        _write_safetensors_raw(sil_real, {"dummy": ("F32", [2, 2], b"\x00" * 16), "audio_latents": ("BF16", [2, 32, 207], arr_real_bytes)})
        framed_real_207 = qhr.load_and_frame_silence_audio(str(sil_real), 207, torch_mod=torch)
        assert tuple(framed_real_207.shape) == (1, 32, 2, 207) and framed_real_207.dtype == torch.float32
        assert float(framed_real_207[0, 5, 0, 19]) == 1.25 and float(framed_real_207[0, 5, 1, 19]) == -2.5
        assert float(framed_real_207[0, 31, 0, 206]) == 0.75
        # Crop and pad strictly along canonical Ta (dim=-1), never corrupting C=32
        framed_real_64 = qhr.load_and_frame_silence_audio(str(sil_real), 64, torch_mod=torch)
        assert tuple(framed_real_64.shape) == (1, 32, 2, 64) and float(framed_real_64[0, 5, 1, 19]) == -2.5
        framed_real_220 = qhr.load_and_frame_silence_audio(str(sil_real), 220, torch_mod=torch)
        assert tuple(framed_real_220.shape) == (1, 32, 2, 220) and float(framed_real_220[0, 31, 0, 219]) == 0.75
        # 4D [1, 2, 32, Ta] layout framing + normalization
        sil_4d_chc = root / "sil4d_chc.safetensors"
        arr_4d_chc = arr_real.unsqueeze(0)
        _write_safetensors_raw(sil_4d_chc, {"audio_latents": ("BF16", [1, 2, 32, 207], arr_4d_chc.view(torch.uint8).numpy().tobytes())})
        framed_chc = qhr.load_and_frame_silence_audio(str(sil_4d_chc), 32, torch_mod=torch)
        assert tuple(framed_chc.shape) == (1, 32, 2, 32)
        assert float(framed_chc[0, 5, 0, 19]) == 1.25 and float(framed_chc[0, 5, 1, 19]) == -2.5
        # Packed 3D [1, 2*Ta, 32] (e.g. [1, 16, 32] with Ta=8): both stereo channels 0 & 1 preserved!
        sil_packed = root / "sil_packed.safetensors"
        arr_pk = torch.zeros((1, 16, 32), dtype=torch.float32)
        arr_pk[0, 0:8, 3] = 1.5
        arr_pk[0, 8:16, 3] = -3.5
        _write_safetensors_raw(sil_packed, {"audio_latent": ("F32", [1, 16, 32], arr_pk.numpy().tobytes())})
        framed_pk = qhr.load_and_frame_silence_audio(str(sil_packed), 8, torch_mod=torch)
        assert tuple(framed_pk.shape) == (1, 32, 2, 8)
        assert torch.allclose(framed_pk[0, 3, 0, :], torch.full((8,), 1.5))
        assert torch.allclose(framed_pk[0, 3, 1, :], torch.full((8,), -3.5))
        # End-to-end regenerate() call with t_lat=37 (124 video frames) keeps all 207 audio frames intact
        lib_u3 = _AvAuditLib()
        mp_u3 = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_u3, xfm=0xF107, ensure=lambda: None)))
        with tempfile.TemporaryDirectory() as u3_tmp:
            u3_root = Path(u3_tmp)
            _write_safetensors_raw(u3_root / "silence_audio_124f.safetensors", {"audio_latents": ("BF16", [2, 32, 207], arr_real_bytes)})
            vid_37 = torch.zeros((1, 24, 37, 4, 4), dtype=torch.float32)
            qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp_u3, None, pos_in, {"samples": vid_37},
                variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
                upscale_model="none", refine_steps=1, tile_mode="full", freeze_clean_audio=True,
                decode_output=False, silence_audio_file="auto", _folder_paths=_stub_folder_paths(u3_root),
            )
        assert lib_u3.sess_opts[0]["audio_dims"] == [1, 32, 2, 207]
        assert lib_u3.av_calls[0]["audio_dims"] == (1, 414, 32, 0)
        unp_u3 = qhr._unpack_h3_audio_4d(lib_u3.av_calls[0]["aud_in"])
        assert float(unp_u3[0, 5, 0, 19]) == 1.25 and float(unp_u3[0, 5, 1, 19]) == -2.5

        sil_4d = root / "sil4d.safetensors"
        arr_4d = torch.zeros((1, 32, 2, 124), dtype=torch.float32)
        arr_4d[:, 0, 1, 7] = 3.5
        _write_safetensors_raw(sil_4d, {"audio_latent": ("F32", [1, 32, 2, 124], arr_4d.numpy().tobytes())})
        framed_4d = qhr.load_and_frame_silence_audio(str(sil_4d), 16, torch_mod=torch)
        assert tuple(framed_4d.shape) == (1, 32, 2, 16) and float(framed_4d[0, 0, 1, 7]) == 3.5

        # 2D [64, 124] & [124, 64] normalize FIRST then frame along canonical Ta (never raises OPENH3_AUD_SHAPE!)
        sil_2d_ct = root / "sil2d_ct.safetensors"
        arr_2d_ct = torch.arange(64 * 124, dtype=torch.float32).reshape(64, 124)
        _write_safetensors_raw(sil_2d_ct, {"audio_latent": ("F32", [64, 124], arr_2d_ct.numpy().tobytes())})
        framed_2d_ct = qhr.load_and_frame_silence_audio(str(sil_2d_ct), 16, torch_mod=torch)
        assert tuple(framed_2d_ct.shape) == (1, 32, 2, 16)
        assert torch.equal(framed_2d_ct, arr_2d_ct.reshape(2, 32, 124).permute(1, 0, 2).unsqueeze(0)[:, :, :, :16])

        sil_2d_tc = root / "sil2d_tc.safetensors"
        arr_2d_tc = torch.arange(124 * 64, dtype=torch.float32).reshape(124, 64)
        _write_safetensors_raw(sil_2d_tc, {"audio_latent": ("F32", [124, 64], arr_2d_tc.numpy().tobytes())})
        framed_2d_tc = qhr.load_and_frame_silence_audio(str(sil_2d_tc), 16, torch_mod=torch)
        assert tuple(framed_2d_tc.shape) == (1, 32, 2, 16)
        assert torch.equal(framed_2d_tc, arr_2d_tc.reshape(124, 2, 32).permute(2, 1, 0).unsqueeze(0)[:, :, :, :16])

        # Ambiguous 2D [64, 64] MUST match [1, 64, 64] ([Ta, 64] priority over [64, Ta])
        arr_2d_sq = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
        assert torch.equal(
            qhr._normalize_h3_audio_latent_4d(arr_2d_sq, torch),
            qhr._normalize_h3_audio_latent_4d(arr_2d_sq.unsqueeze(0), torch),
        )

        # Illegal 4D & 5D silence audio assets fail closed
        bad_sil_4d = root / "bad_sil4d.safetensors"
        _write_safetensors_raw(bad_sil_4d, {"audio_latent": ("F32", [1, 16, 2, 124], torch.zeros((1, 16, 2, 124), dtype=torch.float32).numpy().tobytes())})
        _assert_raises(ValueError, qhr.load_and_frame_silence_audio, str(bad_sil_4d), 16, torch_mod=torch, match="OPENH3_AUD_SHAPE")
        bad_sil_5d = root / "bad_sil5d.safetensors"
        _write_safetensors_raw(bad_sil_5d, {"audio_latent": ("F32", [1, 1, 32, 2, 4], torch.zeros((1, 1, 32, 2, 4), dtype=torch.float32).numpy().tobytes())})
        _assert_raises(ValueError, qhr.load_and_frame_silence_audio, str(bad_sil_5d), 4, torch_mod=torch, match="OPENH3_AUD_SHAPE")

        # _normalize_h3_audio_latent_4d: 3D [1, Ta, 64], 3D [1, 2*Ta, 32], fp16/bf16 positive casts, non-floating rejected
        aud_3d_64 = torch.arange(1 * 10 * 64, dtype=torch.float32).reshape(1, 10, 64)
        norm_64 = qhr._normalize_h3_audio_latent_4d(aud_3d_64, torch)
        assert tuple(norm_64.shape) == (1, 32, 2, 10) and norm_64.dtype == torch.float32
        assert torch.equal(norm_64, aud_3d_64.reshape(1, 10, 2, 32).permute(0, 3, 2, 1))
        norm_32 = qhr._normalize_h3_audio_latent_4d(packed, torch)
        assert tuple(norm_32.shape) == (1, 32, 2, 10) and torch.equal(norm_32, aud_stereo)
        for fdt in (torch.float16, torch.bfloat16):
            norm_f = qhr._normalize_h3_audio_latent_4d(aud_stereo.to(dtype=fdt), torch)
            assert norm_f.dtype == torch.float32 and tuple(norm_f.shape) == (1, 32, 2, 10)
        for bad_dt in (torch.int64, torch.bool, torch.uint8):
            _assert_raises(
                ValueError, qhr._normalize_h3_audio_latent_4d,
                torch.zeros((1, 32, 2, 4), dtype=bad_dt), torch, match="OPENH3_AUD_SHAPE",
            )

        # 2) Separate ms.shift vs ms.audio_shift vs ms.audio_scale (audio_scale=2.5 != shift_v/shift_a=4.0!)
        ms_av = SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=2.5)
        # Also verify ms present with audio_shift=None inherits shift_v (families/h3.py:439 parity)
        assert qhr._resolve_openh3_model_sampling(SimpleNamespace(model_sampling=SimpleNamespace(shift=10.0, audio_shift=None)), None) == (10.0, 10.0, 1.0)
        lib_ic = _AvAuditLib(aud_vel_fn=lambda a, idx, _avp: torch.full_like(a, float(idx % 2 + 1)))
        vid_in = torch.full((1, 24, 2, 16, 16), 0.25, dtype=torch.float32)
        # Keep pointer-lifetime check: verify ref tensor passed to session_begin stays alive across GC
        alive_in_begin: list[bool] = []
        alive_in_end: list[bool] = []
        ref_holder_wrefs: list[weakref.ReferenceType[Any]] = []
        vid_noncontig = vid_in.permute(0, 1, 2, 4, 3)  # non-contiguous -> forces fresh contiguous copy
        assert not vid_noncontig.is_contiguous()

        def _check_ref_alive(opts: dict[str, Any]) -> None:
            avc = opts.get("av_conds") or []
            if avc:
                ptr_val = int(avc[0]["latent_ptr"], 16)
                gc.collect()
                matched = [
                    o for o in gc.get_objects()
                    if torch.is_tensor(o) and o.ndim == 5 and int(o.data_ptr()) == ptr_val
                ]
                alive_in_begin.append(bool(matched))
                if matched:
                    ref_holder_wrefs.append(weakref.ref(matched[0]))

        def _check_ref_alive_at_end() -> None:
            gc.collect()
            alive_in_end.append(bool(ref_holder_wrefs and ref_holder_wrefs[0]() is not None))

        lib_ic.begin_cb = _check_ref_alive
        lib_ic.end_cb = _check_ref_alive_at_end
        captured_buf = io.StringIO()
        mp_ic = SimpleNamespace(
            model=SimpleNamespace(
                _qf=SimpleNamespace(lib=lib_ic, xfm=0xF101, ensure=lambda: None),
                model_sampling=ms_av,
                dial_opts=lambda: {"attention_backend": "int8", "sparse": {"topk": 32}},
            )
        )
        with contextlib.redirect_stdout(captured_buf), contextlib.redirect_stderr(captured_buf):
            out_ic, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp_ic,
                None,
                pos_in,
                {"samples": _FakeNested((vid_noncontig, aud_stereo.clone()))},
                variant="regenerate_2k_ic",
                target_resolution="4k",
                upscale_model="none",
                refine_steps=3,
                tile_mode="tiled",
                latent_tile_size=128,
                latent_tile_overlap=16,
                freeze_clean_audio=False,
                decode_output=False,
                _folder_paths=fp,
            )
        assert alive_in_begin == [True]
        assert alive_in_end == [True]
        # After regenerate returns, ref_vid_keep was cleared in finally: so the temporary copy can be collected
        gc.collect()
        assert ref_holder_wrefs and ref_holder_wrefs[0]() is None
        # No raw latent_ptr leaked to logs
        assert "latent_ptr" not in captured_buf.getvalue()
        assert hex(int(vid_noncontig.data_ptr())) not in captured_buf.getvalue()
        opts_ic = lib_ic.sess_opts[0]
        assert opts_ic["sparse"] == {"enabled": False}
        assert opts_ic["audio_dims"] == [1, 32, 2, 10]
        assert opts_ic["av_sigma_shift_video"] == 12.0
        assert opts_ic["av_sigma_shift_audio"] == 3.0
        assert len(opts_ic["av_conds"]) == 1
        assert opts_ic["av_conds"][0]["kind"] == "video"
        assert opts_ic["av_conds"][0]["latent_dims"] == [1, 24, 2, 16, 16]
        # Multi-tile ref_patch_* strictly within ref grid (8x8)
        tile_rois = [r for r in lib_ic.rois if r is not None]
        assert len(tile_rois) > 1
        for _py0, _px0, _fph, _fpw, ry0, rx0, rh, rw in tile_rois:
            assert 0 <= ry0 < 8 and 0 <= rx0 < 8 and rh >= 1 and rw >= 1
            assert ry0 + rh <= 8 and rx0 + rw <= 8
        # Real QFStepAvParams contract
        assert lib_ic.step_calls == 0 and len(lib_ic.av_calls) > 1
        av0 = lib_ic.av_calls[0]
        assert av0["struct_size"] == ctypes.sizeof(qf_capi.QFStepAvParams)
        assert av0["audio_dims"] == (1, 20, 32, 0)
        assert av0["audio_dtype"] == qf_capi.QF_DTYPE_FP32
        assert av0["audio_scale"] == 2.5
        assert av0["audio_capacity"] == 20 * 32 * 4
        assert av0["audio_reference_active"] == 0
        assert torch.equal(qhr._unpack_h3_audio_4d(av0["aud_in"]), aud_stereo)
        # Multi-tile freeze_clean_audio=False averages tile velocities once per step and updates NestedTensor audio
        sigmas_ic3 = qhr.build_openh3_regen_sigmas("regenerate_2k_ic", 3)
        n_tiles = len(set((r[0], r[1]) for r in tile_rois))
        expected_aud = aud_stereo.clone()
        call_cursor = 0
        for s_i in range(3):
            dt = float(sigmas_ic3[s_i] - sigmas_ic3[s_i + 1])
            avg_v = sum(float((call_cursor + t_i) % 2 + 1) for t_i in range(n_tiles)) / float(n_tiles)
            expected_aud = expected_aud - avg_v * dt
            call_cursor += n_tiles
        out_samples = out_ic["samples"]
        assert getattr(out_samples, "is_nested", False) is True
        assert torch.allclose(out_samples.unbind()[1], expected_aud, atol=1e-5)
        assert torch.allclose(out_ic["audio_samples"], expected_aud, atol=1e-5)

        # 3) Absent model_sampling -> shift_v=12.0, shift_a=3.0, audio_scale=1.0 (NOT 4.0!); freeze_clean_audio=True preserves audio
        lib_frz = _AvAuditLib(aud_vel_fn=lambda a, _idx, _avp: torch.full_like(a, 5.0))
        mp_frz = SimpleNamespace(
            model=SimpleNamespace(
                _qf=SimpleNamespace(lib=lib_frz, xfm=0xF102, ensure=lambda: None),
                dial_opts=lambda: {"sparse": {"topk": 16}},
            )
        )
        out_frz, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_frz,
            None,
            pos_in,
            {"samples": _FakeNested((vid_in, aud_stereo.clone()))},
            variant="regenerate_2k",
            target_resolution="custom",
            target_width=64,
            target_height=64,
            upscale_model="none",
            refine_steps=2,
            tile_mode="full",
            freeze_clean_audio=True,
            decode_output=False,
            _folder_paths=fp,
        )
        assert lib_frz.sess_opts[0]["av_sigma_shift_video"] == 12.0
        assert lib_frz.sess_opts[0]["av_sigma_shift_audio"] == 3.0
        assert "av_conds" not in lib_frz.sess_opts[0]
        assert lib_frz.av_calls[0]["audio_scale"] == 1.0
        assert torch.equal(out_frz["samples"].unbind()[1], aud_stereo)
        assert torch.equal(out_frz["audio_samples"], aud_stereo)

        # 3b) Single-tile (tile_mode="full") freeze_clean_audio=False Euler update & post-update overflow non-finite check
        lib_st = _AvAuditLib(aud_vel_fn=lambda a, idx, _avp: torch.full_like(a, float(idx + 1)))
        mp_st = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_st, xfm=0xF105, ensure=lambda: None)))
        out_st, _ = qhr.QuantFuncOpenH3Regenerate().regenerate(
            mp_st, None, pos_in, {"samples": _FakeNested((vid_in, aud_stereo.clone()))},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=2, tile_mode="full", freeze_clean_audio=False,
            decode_output=False, _folder_paths=fp,
        )
        sig2 = qhr.build_openh3_regen_sigmas("regenerate_2k", 2)
        exp_st_aud = aud_stereo.clone()
        for s_i in range(2):
            exp_st_aud = exp_st_aud - float(s_i + 1) * float(sig2[s_i] - sig2[s_i + 1])
        assert torch.allclose(out_st["samples"].unbind()[1], exp_st_aud, atol=1e-5)
        assert torch.allclose(out_st["audio_samples"], exp_st_aud, atol=1e-5)

        lib_ovf_av = _AvAuditLib(aud_vel_fn=lambda a, _idx, _avp: torch.full_like(a, -3.4e38))
        aud_ovf = torch.full((1, 32, 2, 10), 3.4e38, dtype=torch.float32)
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_ovf_av, xfm=0xF106, ensure=lambda: None))),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_ovf},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=1, tile_mode="full", freeze_clean_audio=False,
            decode_output=False, _folder_paths=fp,
            match="non-finite updated audio latent",
        )

        # 4) Custom model_sampling + 1/2/3/4/8-step sparse policy (<=4 disables with JSON object, 8 preserves!)
        for var, steps, exp_sparse in (
            ("regenerate_2k", 1, {"enabled": False}),
            ("regenerate_2k", 2, {"enabled": False}),
            ("regenerate_2k", 3, {"enabled": False}),
            ("regenerate_2k_ic", 4, {"enabled": False}),
            ("regenerate_2k_ic", 8, {"topk": 64}),
        ):
            lib_sp = _AvAuditLib()
            mp_sp = SimpleNamespace(
                model=SimpleNamespace(
                    _qf=SimpleNamespace(lib=lib_sp, xfm=0xF103, ensure=lambda: None),
                    model_sampling=SimpleNamespace(shift=10.0, audio_shift=2.5, audio_scale=1.75),
                    dial_opts=lambda: {"sparse": {"topk": 64}},
                )
            )
            qhr.QuantFuncOpenH3Regenerate().regenerate(
                mp_sp, None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
                variant=var, target_resolution="custom", target_width=64, target_height=64,
                upscale_model="none", refine_steps=steps, tile_mode="full", decode_output=False, _folder_paths=fp,
            )
            assert lib_sp.sess_opts[0]["sparse"] == exp_sparse and isinstance(lib_sp.sess_opts[0]["sparse"], dict)
            assert lib_sp.sess_opts[0]["av_sigma_shift_video"] == 10.0
            assert lib_sp.sess_opts[0]["av_sigma_shift_audio"] == 2.5
            assert lib_sp.av_calls[0]["audio_scale"] == 1.75

        # 5) Negative controls: NaN ref_vid_lat (no raw ptr leak), bad model_sampling, OPENH3_AUD_SHAPE, NaN audio vel
        bad_vid = vid_in.clone()
        bad_vid[0, 0, 0, 0, 0] = float("nan")
        err_vid = _assert_raises(
            ValueError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            mp_ic, None, pos_in, {"samples": bad_vid, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=3, tile_mode="full", decode_output=False, _folder_paths=fp,
            match="non-finite",
        )
        assert hex(int(bad_vid.data_ptr())) not in err_vid

        for bad_shape in (
            (2, 32, 2, 10), (1, 16, 2, 10), (1, 32, 3, 10), (1, 32, 2, 0),
            (1, 15, 32), (1, 10, 17), (1, 32, 2, 10, 1),
        ):
            _assert_raises(
                ValueError,
                qhr._normalize_h3_audio_latent_4d,
                torch.zeros(bad_shape, dtype=torch.float32),
                torch,
                match="OPENH3_AUD_SHAPE",
            )
        bad_aud_nan = aud_stereo.clone()
        bad_aud_nan[0, 0, 0, 0] = float("nan")
        _assert_raises(ValueError, qhr._normalize_h3_audio_latent_4d, bad_aud_nan, torch, match="OPENH3_AUD_SHAPE")

        for bad_ms in (
            SimpleNamespace(shift=0.0, audio_shift=3.0, audio_scale=1.0),
            SimpleNamespace(shift=12.0, audio_shift=float("nan"), audio_scale=1.0),
            SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=True),
            SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=-1.0),
            SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=1e39),   # float32 overflow -> inf
            SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=1e-50),  # float32 underflow -> 0.0
        ):
            _assert_raises(ValueError, qhr._resolve_openh3_model_sampling, SimpleNamespace(model_sampling=bad_ms), None)

        # Missing qf_xfm_step_av with freeze_clean_audio=False MUST fail closed!
        class _NoStepAvLib(_OpenH3AbiV17StubMixin):
            def qf_version(self) -> bytes:
                return b"0.0.31"
            def qf_last_error(self) -> bytes:
                return b""
            def qf_xfm_set_step_roi(self, _x: Any, _p: Any) -> int:
                return qf_capi.QF_OK
            def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
                return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))
            def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
                out_s._obj.value = 0xE601
                return qf_capi.QF_OK
            def qf_xfm_session_end(self, _s: Any) -> int:
                return qf_capi.QF_OK
            def qf_default_step_params(self) -> qf_capi.QFStepParams:
                return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))
            def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
                return qf_capi.QF_OK

        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=_NoStepAvLib(), xfm=0xF301, ensure=lambda: None))),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=1, tile_mode="full", freeze_clean_audio=False,
            decode_output=False, _folder_paths=fp, match="qf_xfm_step_av",
        )

        # sharp_model="none" resets residual sharp_bank_, and 2K-IC resets INSIDE _begin/_end_handle_native_call
        sharp_log: list[tuple[Any, Any, float, int]] = []

        class _SharpAndEndErrLib(_AvAuditLib):
            def __init__(self, *, end_rc: int = 0, step_rc: int = 0, reset_rc: int = 0, reset_exc: bool = False) -> None:
                super().__init__()
                self.end_rc = end_rc
                self.step_rc = step_rc
                self.reset_rc = reset_rc
                self.reset_exc = reset_exc
                self.handle_ref: Any = None
            def qf_xfm_set_sharp_branches(self, _x: Any, sp: Any, cp: Any, s: Any) -> int:
                act = int(getattr(self.handle_ref, "_active_native_calls", -1)) if self.handle_ref is not None else -1
                sv = float(getattr(s, "value", s))
                sharp_log.append((sp, cp, sv, act))
                if sp is None and cp is None:
                    if self.reset_exc:
                        raise RuntimeError("boom_sharp_reset")
                    if self.reset_rc != 0:
                        return self.reset_rc
                return qf_capi.QF_OK
            def qf_xfm_step_av(self, s: Any, avp_ptr: Any) -> int:
                if self.step_rc != 0:
                    return self.step_rc
                return super().qf_xfm_step_av(s, avp_ptr)
            def qf_xfm_session_end(self, _s: Any) -> int:
                return self.end_rc

        lib_sh_none = _SharpAndEndErrLib()
        h_sh_none = SimpleNamespace(lib=lib_sh_none, xfm=0xF302, ensure=lambda: None, _active_native_calls=0, current_session=None)
        lib_sh_none.handle_ref = h_sh_none
        qhr.QuantFuncOpenH3Regenerate().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=h_sh_none)),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", sharp_model="none", refine_steps=1, tile_mode="full",
            freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
        )
        assert sharp_log == [(None, None, 0.0, 1)] and h_sh_none._active_native_calls == 0

        sharp_log.clear()
        lms_f = root / "minimax_h3_lms_v1.0_r64.safetensors"
        _write_safetensors_raw(lms_f, {"diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": ("F16", [1, 1], b"\x00" * 2), "diffusion_model.blocks.0.attn.to_q.lora_A.weight": ("F16", [1, 1], b"\x00" * 2)})
        lib_sh_err = _SharpAndEndErrLib(step_rc=2)
        h_sh_err = SimpleNamespace(lib=lib_sh_err, xfm=0xF303, ensure=lambda: None, _active_native_calls=0, current_session=None)
        lib_sh_err.handle_ref = h_sh_err
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            SimpleNamespace(model=SimpleNamespace(_qf=h_sh_err)),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", sharp_model=lms_f.name, sharp_strength=0.7, refine_steps=3,
            tile_mode="full", freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
        )
        assert len(sharp_log) == 2 and abs(sharp_log[0][2] - 0.7) < 1e-6 and sharp_log[0][3] == 1
        assert sharp_log[1] == (None, None, 0.0, 1) and h_sh_err._active_native_calls == 0

        # Exit set_sharp_fn returning 1 or raising on a clean step MUST fail closed AND release _active_native_calls!
        for rst_kw, match_tok in (({"reset_rc": 1}, "qf_xfm_set_sharp_branches reset"), ({"reset_exc": True}, "boom_sharp_reset")):
            sharp_log.clear()
            lib_rst_bad = _SharpAndEndErrLib(**rst_kw)
            h_rst_bad = SimpleNamespace(lib=lib_rst_bad, xfm=0xF305, ensure=lambda: None, _active_native_calls=0, current_session=None)
            lib_rst_bad.handle_ref = h_rst_bad
            _assert_raises(
                RuntimeError,
                qhr.QuantFuncOpenH3Regenerate().regenerate,
                SimpleNamespace(model=SimpleNamespace(_qf=h_rst_bad)),
                None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
                variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
                upscale_model="none", sharp_model=lms_f.name, sharp_strength=0.7, refine_steps=3,
                tile_mode="full", freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
                match=match_tok,
            )
            assert sharp_log[-1] == (None, None, 0.0, 1) and h_rst_bad._active_native_calls == 0

        # session_end returning 1 MUST still decrement _active_native_calls back to 0!
        lib_end_err = _SharpAndEndErrLib(end_rc=1)
        h_end_err = SimpleNamespace(lib=lib_end_err, xfm=0xF304, ensure=lambda: None, _active_native_calls=0, current_session=None)
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            SimpleNamespace(model=SimpleNamespace(_qf=h_end_err)),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=1, tile_mode="full", freeze_clean_audio=True,
            decode_output=False, _folder_paths=fp, match="qf_xfm_session_end",
        )
        assert h_end_err._active_native_calls == 0

        # R3 (1): Entry set_sharp_fn returning 1 (both sharp-enabled & sharp=none) MUST abort and NOT return latents
        class _R3SharpLifeLib(_AvAuditLib):
            def __init__(
                self, *, entry_sharp_rc: int = 0, step_rc: int = 0, end_rc: int = 0,
                end_exc: Exception | None = None, reset_rc: int = 0,
                reset_exc: Exception | None = None, destroy_in_end: bool = False,
            ) -> None:
                super().__init__()
                self.entry_sharp_rc = entry_sharp_rc
                self.step_rc = step_rc
                self.end_rc = end_rc
                self.end_exc = end_exc
                self.reset_rc = reset_rc
                self.reset_exc = reset_exc
                self.destroy_in_end = destroy_in_end
                self.handle_ref: Any = None
                self.events: list[tuple[str, Any]] = []

            def _rec(self, ev: str) -> None:
                xfm_v = getattr(self.handle_ref, "xfm", None) if self.handle_ref is not None else "NO_HANDLE"
                self.events.append((ev, xfm_v))

            def qf_xfm_set_sharp_branches(self, _x: Any, sp: Any, cp: Any, _s: Any) -> int:
                if sp is None and cp is None:
                    self._rec("sharp_reset")
                    if self.reset_exc is not None:
                        raise self.reset_exc
                    if self.reset_rc != 0:
                        return self.reset_rc
                    return self.entry_sharp_rc if len(self.events) == 1 else qf_capi.QF_OK
                self._rec("sharp_apply")
                return self.entry_sharp_rc

            def qf_xfm_set_step_roi(self, _x: Any, p: Any) -> int:
                self._rec("clear_roi" if not p else "set_roi")
                return super().qf_xfm_set_step_roi(_x, p)

            def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
                if self.step_rc != 0:
                    return self.step_rc
                return super().qf_xfm_step(_s, _sp)

            def qf_xfm_step_av(self, s: Any, avp_ptr: Any) -> int:
                if self.step_rc != 0:
                    return self.step_rc
                return super().qf_xfm_step_av(s, avp_ptr)

            def qf_xfm_session_end(self, _s: Any) -> int:
                self._rec("session_end")
                if self.destroy_in_end and self.handle_ref is not None:
                    self.handle_ref.destroy_nonblocking()
                if self.end_exc is not None:
                    raise self.end_exc
                return self.end_rc

        for sh_arg in ("none", lms_f.name):
            lib_es = _R3SharpLifeLib(entry_sharp_rc=1)
            h_es = SimpleNamespace(lib=lib_es, xfm=0xF401, ensure=lambda: None, _active_native_calls=0, current_session=None)
            lib_es.handle_ref = h_es
            _assert_raises(
                RuntimeError,
                qhr.QuantFuncOpenH3Regenerate().regenerate,
                SimpleNamespace(model=SimpleNamespace(_qf=h_es)),
                None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
                variant="regenerate_2k_ic" if sh_arg != "none" else "regenerate_2k",
                target_resolution="custom", target_width=64, target_height=64,
                upscale_model="none", sharp_model=sh_arg, sharp_strength=0.7 if sh_arg != "none" else 0.0,
                refine_steps=3 if sh_arg != "none" else 1, tile_mode="full",
                freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
                match="qf_xfm_set_sharp_branches",
            )
            assert h_es._active_native_calls == 0

        # R3 (2): session_end rc=1 AND exit sharp reset rc=1 -> session_end error preserved (kills `and end_ok`!)
        lib_both_err = _R3SharpLifeLib(end_rc=1, reset_rc=1)
        h_both_err = SimpleNamespace(lib=lib_both_err, xfm=0xF402, ensure=lambda: None, _active_native_calls=0, current_session=None)
        lib_both_err.handle_ref = h_both_err
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            SimpleNamespace(model=SimpleNamespace(_qf=h_both_err)),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", sharp_model=lms_f.name, sharp_strength=0.7, refine_steps=3,
            tile_mode="full", freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
            match="qf_xfm_session_end",
        )
        assert getattr(h_both_err, "_qf_sharp_dirty", False) is True and h_both_err._active_native_calls == 0

        # R3 (3): step error + session_end raising OSError -> primary step error preserved (not masked!)
        lib_end_os = _R3SharpLifeLib(step_rc=2, end_exc=OSError("end_io_boom"))
        h_end_os = SimpleNamespace(lib=lib_end_os, xfm=0xF403, ensure=lambda: None, _active_native_calls=0, current_session=None)
        lib_end_os.handle_ref = h_end_os
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            SimpleNamespace(model=SimpleNamespace(_qf=h_end_os)),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=1, tile_mode="full", freeze_clean_audio=True,
            decode_output=False, _folder_paths=fp, match="qf_xfm_step",
        )
        assert h_end_os._active_native_calls == 0

        # R3 (4): clean step & session_end + exit sharp reset raising OSError -> wrapped RuntimeError + poisoned
        lib_rst_os = _R3SharpLifeLib(reset_exc=OSError("sharp_io_boom"))
        h_rst_os = SimpleNamespace(lib=lib_rst_os, xfm=0xF404, ensure=lambda: None, _active_native_calls=0, current_session=None)
        lib_rst_os.handle_ref = h_rst_os
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            SimpleNamespace(model=SimpleNamespace(_qf=h_rst_os)),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", sharp_model=lms_f.name, sharp_strength=0.7, refine_steps=3,
            tile_mode="full", freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
            match="sharp_io_boom",
        )
        assert h_rst_os._active_native_calls == 0 and getattr(h_rst_os, "_qf_sharp_dirty", False) is True

        # R3 (5): Tiled 4K mode with destroy_nonblocking() called during session_end (normal & step error)
        #         MUST run session_end -> clear_roi -> sharp_reset -> destroy (ZERO calls after destroy, xfm alive!)
        class _DeferDestroyHandle:
            def __init__(self, lib_ref: Any, xfm_val: int) -> None:
                self.lib = lib_ref
                self.xfm: int | None = xfm_val
                self._active_native_calls = 0
                self._destroy_pending = False
                self.current_session = None

            def ensure(self) -> None:
                return None

            def _begin_native_call(self, missing_msg: str = "") -> int:
                if self.xfm is None:
                    raise RuntimeError(missing_msg or "destroyed")
                self._active_native_calls += 1
                return self.xfm

            def _end_native_call(self) -> None:
                self._active_native_calls -= 1
                if self._active_native_calls == 0 and self._destroy_pending and self.xfm is not None:
                    self.lib.events.append(("destroy", self.xfm))
                    self.xfm = None
                    self._destroy_pending = False

            def destroy_nonblocking(self) -> None:
                if self._active_native_calls > 0:
                    self._destroy_pending = True
                elif self.xfm is not None:
                    self.lib.events.append(("destroy", self.xfm))
                    self.xfm = None

        vid_tiled = torch.zeros((1, 24, 2, 32, 32), dtype=torch.float32)
        for st_rc in (0, 2):
            lib_td = _R3SharpLifeLib(step_rc=st_rc, destroy_in_end=True)
            h_td = _DeferDestroyHandle(lib_td, 0xF405)
            lib_td.handle_ref = h_td
            call_kw = dict(
                variant="regenerate_2k", target_resolution="custom", target_width=512, target_height=512,
                upscale_model="none", sharp_model=lms_f.name, sharp_strength=0.6, refine_steps=3,
                tile_mode="tiled", latent_tile_size=16, latent_tile_overlap=4,
                freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
            )
            if st_rc == 0:
                qhr.QuantFuncOpenH3Regenerate().regenerate(
                    SimpleNamespace(model=SimpleNamespace(_qf=h_td)),
                    None, pos_in, {"samples": vid_tiled, "audio_samples": aud_stereo}, **call_kw,
                )
            else:
                _assert_raises(
                    RuntimeError,
                    qhr.QuantFuncOpenH3Regenerate().regenerate,
                    SimpleNamespace(model=SimpleNamespace(_qf=h_td)),
                    None, pos_in, {"samples": vid_tiled, "audio_samples": aud_stereo}, **call_kw,
                )
            ev_names = [e for e, _ in lib_td.events]
            assert "set_roi" in ev_names and "destroy" in ev_names and ev_names[-1] == "destroy", ev_names
            d_idx = ev_names.index("destroy")
            assert ev_names.index("session_end") < ev_names.index("clear_roi") < ev_names.index("sharp_reset") < d_idx, ev_names
            assert all(xv is not None for e, xv in lib_td.events[:d_idx] if e in ("clear_roi", "sharp_reset"))
            assert h_td._active_native_calls == 0 and h_td.xfm is None

        # R3 (6): Poisoned handle after failed Sharp exit reset refuses QFSessionModelMixin._open_native_session("H3", ...);
        #         positive control (clean reset) passes dirty guard cleanly (CPU-safe AST exec, no CUDA init).
        import ast as _ast
        sm_src = (PLUGIN_ROOT / "qf_internal" / "model_patchers" / "session_mixin.py").read_text(encoding="utf-8")
        sm_tree = _ast.parse(sm_src)
        open_fn_node = next(n for n in _ast.walk(sm_tree) if isinstance(n, _ast.FunctionDef) and n.name == "_open_native_session")
        sm_ns: dict[str, Any] = {}
        exec(compile(_ast.fix_missing_locations(_ast.Module(body=[open_fn_node], type_ignores=[])), "session_mixin.py", "exec"), sm_ns)  # noqa: S102
        _assert_raises(
            RuntimeError,
            sm_ns["_open_native_session"],
            SimpleNamespace(_qf=h_rst_os), "H3", (1, 1, 1), 0, 64, 64, {},
            match="poisoned after a failed Sharp reset",
        )

        # QFLazyEngine-shaped wrappers (NO __getattr__, NO _qf_sharp_dirty on wrapper):
        # 1) Pre-bound _real poisoned handle MUST be rejected before .lib is touched.
        class _FakeLazyWrapper:
            def __init__(self, real: Any = None, adopt_on_lib: Any = None) -> None:
                self._real = real
                self._adopt_on_lib = adopt_on_lib

            @property
            def lib(self) -> Any:
                if self._adopt_on_lib is not None:
                    self._real = self._adopt_on_lib
                return object()

        class _PassedDirtyGuard(Exception):
            pass

        def _make_sess_probe(qf_obj: Any) -> Any:
            def _boom() -> None:
                raise _PassedDirtyGuard()

            return SimpleNamespace(_qf=qf_obj, _clear_pending_cfg_state=_boom)

        _assert_raises(
            RuntimeError,
            sm_ns["_open_native_session"],
            _make_sess_probe(_FakeLazyWrapper(real=h_rst_os)), "H3", (1, 1, 1), 0, 64, 64, {},
            match="poisoned after a failed Sharp reset",
        )
        # 2) Sibling lazy wrapper starting with _real=None that adopts poisoned cached _real inside .lib MUST be rejected.
        _assert_raises(
            RuntimeError,
            sm_ns["_open_native_session"],
            _make_sess_probe(_FakeLazyWrapper(real=None, adopt_on_lib=h_rst_os)), "H3", (1, 1, 1), 0, 64, 64, {},
            match="poisoned after a failed Sharp reset",
        )
        lib_clean_ok = _R3SharpLifeLib()
        h_clean_ok = _DeferDestroyHandle(lib_clean_ok, 0xF406)
        lib_clean_ok.handle_ref = h_clean_ok
        qhr.QuantFuncOpenH3Regenerate().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=h_clean_ok)),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", sharp_model=lms_f.name, sharp_strength=0.7, refine_steps=3,
            tile_mode="full", freeze_clean_audio=True, decode_output=False, _folder_paths=fp,
        )
        assert not getattr(h_clean_ok, "_qf_sharp_dirty", False) and h_clean_ok.xfm is not None
        # 3) Dead poisoned _real (xfm=None) replaced by fresh clean _real during .lib MUST succeed past dirty guard!
        h_dead_poisoned = SimpleNamespace(xfm=None, _qf_sharp_dirty=True)
        _assert_raises(
            _PassedDirtyGuard,
            sm_ns["_open_native_session"],
            _make_sess_probe(_FakeLazyWrapper(real=h_dead_poisoned, adopt_on_lib=h_clean_ok)),
            "H3", (1, 1, 1), 0, 64, 64, {},
        )

        class _GuardProbe:
            _qf_sharp_dirty = False

            @property
            def lib(self) -> Any:
                return object()

        _assert_raises(
            _PassedDirtyGuard,
            sm_ns["_open_native_session"],
            _make_sess_probe(_GuardProbe()), "H3", (1, 1, 1), 0, 64, 64, {},
        )

        lib_nan_av = _AvAuditLib(aud_vel_fn=lambda a, _idx, _avp: torch.full_like(a, float("nan")))
        mp_nan_av = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_nan_av, xfm=0xF104, ensure=lambda: None)))
        _assert_raises(
            RuntimeError,
            qhr.QuantFuncOpenH3Regenerate().regenerate,
            mp_nan_av, None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=1, tile_mode="full", decode_output=False, _folder_paths=fp,
            match="non-finite audio velocity",
        )

        # 6) Executable mutations
        qhr_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "openh3_regen.py"
        qhr_src = qhr_path.read_text(encoding="utf-8")

        def _exec_mut(name: str, old: str, new: str) -> Any:
            assert old in qhr_src, f"missing anchor: {old!r}"
            ns: dict[str, Any] = {"__file__": str(qhr_path), "__name__": name, "__package__": "qf_internal.vsr"}
            exec(compile(qhr_src.replace(old, new, 1), str(qhr_path), "exec"), ns)  # noqa: S102
            return ns

        # Mutation (a): dropping variant=variant suppresses av_conds on 2k_ic
        mut_var = _exec_mut("_mut_no_variant", "                    variant=variant,\n", "")
        lib_mv = _AvAuditLib()
        mut_var["QuantFuncOpenH3Regenerate"]().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_mv, xfm=0xF201, ensure=lambda: None))),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=3, tile_mode="full", decode_output=False, _folder_paths=fp,
        )
        assert "av_conds" not in lib_mv.sess_opts[0]

        # Mutation (b): audio_scale = shift_v / shift_a yields 4.0 when audio_scale is absent (expected 1.0)
        mut_as = _exec_mut(
            "_mut_audio_scale_ratio",
            '    audio_scale = 1.0 if audio_scale_raw is None else _pos_finite(audio_scale_raw, "model_sampling.audio_scale")\n',
            "    audio_scale = shift_v / shift_a\n",
        )
        _, _, bad_scale = mut_as["_resolve_openh3_model_sampling"](SimpleNamespace(model_sampling=SimpleNamespace(shift=12.0, audio_shift=3.0)), None)
        assert bad_scale == 4.0

        # Mutation (c): bare string sparse="off" violates JSON object contract
        mut_sp = _exec_mut(
            "_mut_sparse_str",
            '        raw_sess_opts["sparse"] = {"enabled": False}\n',
            '        raw_sess_opts["sparse"] = "off"\n',
        )
        lib_ms = _AvAuditLib()
        mut_sp["QuantFuncOpenH3Regenerate"]().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_ms, xfm=0xF202, ensure=lambda: None))),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=1, tile_mode="full", decode_output=False, _folder_paths=fp,
        )
        assert lib_ms.sess_opts[0]["sparse"] == "off" and not isinstance(lib_ms.sess_opts[0]["sparse"], dict)

        # Mutation (d): reusing ms.shift for shift_a corrupts av_sigma_shift_audio
        mut_sa = _exec_mut(
            "_mut_shift_a_reuse",
            '    shift_a = shift_v if audio_shift_raw is None else _pos_finite(audio_shift_raw, "model_sampling.audio_shift")\n',
            "    shift_a = shift_v\n",
        )
        _, bad_sa, _ = mut_sa["_resolve_openh3_model_sampling"](SimpleNamespace(model_sampling=SimpleNamespace(shift=12.0, audio_shift=3.0, audio_scale=4.0)), None)
        assert bad_sa == 12.0 and bad_sa != 3.0

        # Mutation (e): removing ref_vid_keep.append (and dropping the local alias after serialization) loses the strong ref before session_begin
        keep_anchor = "        ref_vid_keep.append(ref_vid_lat)\n"
        avc_end_anchor = '                "latent_dtype": int(qf_dtype),\n            }\n        ]\n'
        assert keep_anchor in qhr_src and avc_end_anchor in qhr_src
        mut_keep_src = qhr_src.replace(keep_anchor, "", 1).replace(
            avc_end_anchor, avc_end_anchor + "        del ref_vid_lat\n", 1
        )
        mut_keep: dict[str, Any] = {"__file__": str(qhr_path), "__name__": "_mut_no_ref_keep", "__package__": "qf_internal.vsr"}
        exec(compile(mut_keep_src, str(qhr_path), "exec"), mut_keep)  # noqa: S102
        alive_mut: list[bool] = []
        lib_mk = _AvAuditLib()
        lib_mk.begin_cb = lambda opts: (
            gc.collect(),
            alive_mut.append(any(
                torch.is_tensor(o) and o.ndim == 5 and int(o.data_ptr()) == int(opts["av_conds"][0]["latent_ptr"], 16)
                for o in gc.get_objects()
            )),
        )
        mut_keep["QuantFuncOpenH3Regenerate"]().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_mk, xfm=0xF203, ensure=lambda: None))),
            None, pos_in, {"samples": vid_in.permute(0, 1, 2, 4, 3), "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=3, tile_mode="full", decode_output=False, _folder_paths=fp,
        )
        assert alive_mut == [False]

        # Mutation (f): removing isfinite(ref_vid_lat) lets NaN ref_vid_lat slip into av_conds
        mut_fin = _exec_mut("_mut_no_ref_isfinite", "        if not bool(torch_mod.isfinite(ref_vid_lat).all()):\n", "        if False:\n")
        lib_mf = _AvAuditLib()
        mut_fin["QuantFuncOpenH3Regenerate"]().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_mf, xfm=0xF204, ensure=lambda: None))),
            None, pos_in, {"samples": bad_vid, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=3, tile_mode="full", decode_output=False, _folder_paths=fp,
        )
        assert "av_conds" in lib_mf.sess_opts[0]

        # Mutation (g): omitting ref_grid=ref_grid leaves ref_patch_* at (-1, -1, 0, 0) on multi-tile 2k_ic
        mut_rg = _exec_mut("_mut_no_ref_grid", "                ref_grid=ref_grid,\n", "")
        lib_mrg = _AvAuditLib()
        mut_rg["QuantFuncOpenH3Regenerate"]().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_mrg, xfm=0xF205, ensure=lambda: None))),
            None, pos_in, {"samples": vid_in, "audio_samples": aud_stereo},
            variant="regenerate_2k_ic", target_resolution="4k", upscale_model="none", refine_steps=3,
            tile_mode="tiled", latent_tile_size=128, latent_tile_overlap=16, decode_output=False, _folder_paths=fp,
        )
        assert all(r[4:] == (-1, -1, 0, 0) for r in lib_mrg.rois if r is not None)

        # Mutation (h): omitting / float(len(tile_plans)) breaks multi-tile audio average update
        mut_div = _exec_mut(
            "_mut_no_aud_avg_div",
            "aud_work = (aud_work - (aud_vel_accum / float(len(tile_plans))) * dt).contiguous()",
            "aud_work = (aud_work - aud_vel_accum * dt).contiguous()",
        )
        lib_md = _AvAuditLib(aud_vel_fn=lambda a, idx, _avp: torch.full_like(a, float(idx % 2 + 1)))
        out_md, _ = mut_div["QuantFuncOpenH3Regenerate"]().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_md, xfm=0xF206, ensure=lambda: None), model_sampling=ms_av)),
            None, pos_in, {"samples": _FakeNested((vid_in, aud_stereo.clone()))},
            variant="regenerate_2k_ic", target_resolution="4k", upscale_model="none", refine_steps=3,
            tile_mode="tiled", latent_tile_size=128, latent_tile_overlap=16, freeze_clean_audio=False,
            decode_output=False, _folder_paths=fp,
        )
        assert not torch.allclose(out_md["samples"].unbind()[1], expected_aud, atol=1e-5)

        # Mutation (i): breaking not freeze_clean_audio guards mutates frozen audio
        mut_frz_src = qhr_src.replace("not freeze_clean_audio", "True")
        assert mut_frz_src != qhr_src
        mut_frz: dict[str, Any] = {"__file__": str(qhr_path), "__name__": "_mut_break_freeze_audio", "__package__": "qf_internal.vsr"}
        exec(compile(mut_frz_src, str(qhr_path), "exec"), mut_frz)  # noqa: S102
        lib_mfr = _AvAuditLib(aud_vel_fn=lambda a, _idx, _avp: torch.full_like(a, 5.0))
        out_mfr, _ = mut_frz["QuantFuncOpenH3Regenerate"]().regenerate(
            SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(lib=lib_mfr, xfm=0xF207, ensure=lambda: None))),
            None, pos_in, {"samples": _FakeNested((vid_in, aud_stereo.clone()))},
            variant="regenerate_2k", target_resolution="custom", target_width=64, target_height=64,
            upscale_model="none", refine_steps=2, tile_mode="full", freeze_clean_audio=True,
            decode_output=False, _folder_paths=fp,
        )
        assert not torch.equal(out_mfr["samples"].unbind()[1], aud_stereo)


if __name__ == "__main__":
    test_fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for fn in test_fns:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
            import traceback

            traceback.print_exc()
    sys.exit(1 if failures else 0)
