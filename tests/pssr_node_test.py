#!/usr/bin/env python3
"""Pure-CPU unit, contract, hygiene, and mutation tests for ComfyUI PSSR nodes (qf_pssr.py).

Covers:
  - U42: QuantFuncPSSRLoader (attention_backend, pinned_memory=False, qfmp.LOADER_API_KEY.get(),
         QF_PARALLEL_CONFIG pure-wire 0 widget, WAN_LEGACY_21 rejection, empty_prompt_context
         validation) & QuantFuncPSSRUpscale (fast vs quality, temporal_affine/none, RGBA alpha,
         lossless AUDIO passthrough, temporal window skip_leading & short videos F=1/2/4/5/33/34)
  - U08/U09 (Mutation M5): PSSR_NO_DRAFT, PSSR_NO_CTX, PSSR_FAST_NO_DETAIL + executable mutation
         guard proving unguarded fast+detail_restore>0 is caught immediately
  - U36: < 0.0.28 engine version gate & ABI v17 symbol probe fail-closed
  - Multi-GPU PAR_HETEROG_SM & cfg_parallel rejection on PSSR
  - Workflow topology & MarkdownNote parity + _banned_terms hygiene + AST zero-hardcoded check
"""

from __future__ import annotations

import ast
import ctypes
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import tempfile
from typing import Any
from unittest import mock

import torch

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TESTS_DIR.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _banned_terms as bt  # noqa: E402
import qf_capi  # noqa: E402
import qf_engine  # noqa: E402
import qf_pssr  # noqa: E402
import qf_vsr_common  # noqa: E402


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> str:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + 4]}
        offset += 4
    raw_hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + (b"\x00" * offset))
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


def _make_valid_pssr_dir(root: Path, *, with_draft: bool = True, with_ctx: bool = True) -> dict[str, str]:
    files: dict[str, str] = {}
    files["base"] = _write_safetensors(
        root / "pssr_base_30l_bf16.safetensors",
        {
            "patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2]),
            "blocks.0.self_attn.q.weight": ("BF16", [1536, 1536]),
            "time_embedding.0.weight": ("BF16", [1536, 256]),
        },
    )
    files["vae"] = _write_safetensors(
        root / "Wan2.1_VAE.safetensors",
        {"decoder.conv1.weight": ("F16", [16, 16, 3, 3, 3])},
    )
    if with_draft:
        files["draft"] = _write_safetensors(
            root / "pssr_draft_10l_bf16.safetensors",
            {
                "blocks.0.fusion_fc.weight": ("BF16", [1536, 1536]),
                "blocks.0.self_attn.q.weight": ("BF16", [1536, 1536]),
            },
        )
    if with_ctx:
        files["ctx"] = _write_safetensors(
            root / "empty_prompt_context.safetensors",
            {"context": ("BF16", [1, 512, 4096])},
        )
    return files


def test_pssr_loader_surface_api_key_and_wan21_rejection() -> None:
    loader_cls = qf_pssr.QuantFuncPSSRLoader
    upscale_cls = qf_pssr.QuantFuncPSSRUpscale
    assert qf_pssr.QuantFuncPSSRVideoUpscale is upscale_cls

    loader_spec = loader_cls.INPUT_TYPES()
    req = loader_spec["required"]
    assert "attention_backend" in req
    assert "pinned_memory" in req
    assert req["pinned_memory"][0] == "BOOLEAN"
    assert req["pinned_memory"][1]["default"] is False
    assert "api_key" not in req and "api_key" not in loader_spec["optional"]
    assert loader_spec["optional"]["parallel_config"][0] == "QF_PARALLEL_CONFIG"

    up_spec = upscale_cls.INPUT_TYPES()
    assert up_spec["optional"]["color_match"][0] == ["temporal_affine", "none"]
    assert "cie_lab_reinhard" not in up_spec["optional"]["color_match"][0]
    assert up_spec["optional"]["parallel_config"][0] == "QF_PARALLEL_CONFIG"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        _write_safetensors(
            root / "wan21_t2v_1.3b.safetensors",
            {"patch_embedding.weight": ("BF16", [1536, 16, 1, 2, 2])},
        )
        _write_safetensors(
            root / "bad_ctx_shape.safetensors",
            {"context": ("BF16", [1, 512, 2048])},
        )
        fp = _stub_folder_paths(root)
        loader = loader_cls()
        qfmp = qf_vsr_common.get_qfmp_module()

        tok = qfmp.LOADER_API_KEY.set("qf_test_pssr_secret_token")
        try:
            (pipe,) = loader.load(
                base_model="pssr_base_30l_bf16.safetensors",
                draft_model="pssr_draft_10l_bf16.safetensors",
                vae_name="Wan2.1_VAE.safetensors",
                empty_context_file="auto",
                offload_mode="auto",
                attention_backend="int8",
                vram_budget_mb=4096,
                pinned_memory=False,
                parallel_config={"devices": [0, 1], "strategy": "auto"},
                _folder_paths=fp,
                _runner=lambda **_kw: None,
                _sm_probe=lambda _idx: 89,
                _device_count_probe=lambda: 2,
            )
            assert pipe["family"] == "pssr"
            assert pipe["api_key_present"] is True
            assert "qf_test_pssr_secret_token" not in repr(pipe)
            auth_cfg = qf_vsr_common.build_create_config_with_auth(pipe)
            assert set(auth_cfg.keys()) <= qf_engine.CREATE_CONFIG_ALLOWLIST
            assert auth_cfg["api_key"] == "qf_test_pssr_secret_token"
            assert auth_cfg["model_arch"] == "pssr"
            assert "parallel" in auth_cfg
        finally:
            qfmp.LOADER_API_KEY.reset(tok)

        # Reject Wan 2.1 16-channel checkpoint
        _assert_raises(
            ValueError,
            loader.load,
            base_model="wan21_t2v_1.3b.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            match="WAN_LEGACY_21",
        )

        # Reject malformed empty_prompt_context
        _assert_raises(
            ValueError,
            loader.load,
            base_model="pssr_base_30l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            empty_context_file="bad_ctx_shape.safetensors",
            _folder_paths=fp,
            match="PSSR_NO_CTX",
        )

        # Reject heterogeneous SM & unsupported cfg_parallel
        _assert_raises(
            RuntimeError,
            loader.load,
            base_model="pssr_base_30l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            parallel_config={"devices": [0, 1], "strategy": "auto"},
            _folder_paths=fp,
            _sm_probe=lambda idx: 75 if idx == 0 else 89,
            _device_count_probe=lambda: 2,
            match="heterogeneous",
        )
        _assert_raises(
            ValueError,
            loader.load,
            base_model="pssr_base_30l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            parallel_config={"devices": [0, 1], "strategy": "cfg_parallel"},
            _folder_paths=fp,
            _sm_probe=lambda _idx: 89,
            _device_count_probe=lambda: 2,
        )


def test_pssr_upscale_dual_mode_alpha_audio_and_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root, with_draft=False, with_ctx=False)
        _write_safetensors(
            root / "pssr_draft_10l_bf16.safetensors",
            {"blocks.0.fusion_fc.weight": ("BF16", [1536, 1536])},
        )
        fp = _stub_folder_paths(root)
        loader = qf_pssr.QuantFuncPSSRLoader()
        upscaler = qf_pssr.QuantFuncPSSRUpscale()

        (pipe_no_draft_no_ctx,) = loader.load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="none",
            vae_name="Wan2.1_VAE.safetensors",
            empty_context_file="auto",
            _folder_paths=fp,
            _runner=lambda **_kw: None,
        )
        (pipe_with_draft,) = loader.load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            empty_context_file="auto",
            _folder_paths=fp,
            _runner=lambda **_kw: None,
        )

        vid_rgba = torch.rand((5, 64, 96, 4), dtype=torch.float32)
        wav = torch.randn((1, 2, 1600), dtype=torch.float32)
        audio_in = {"waveform": wav, "sample_rate": 32000}
        ext_cond = [[torch.zeros((1, 8, 4096)), {}]]

        # U08: missing both empty_context_path and external conditioning -> PSSR_NO_CTX
        _assert_raises(
            ValueError,
            upscaler.upscale,
            pipe_no_draft_no_ctx,
            vid_rgba,
            mode="fast (base_only)",
            match="PSSR_NO_CTX",
        )
        # U08: quality without draft -> PSSR_NO_DRAFT
        _assert_raises(
            ValueError,
            upscaler.upscale,
            pipe_no_draft_no_ctx,
            vid_rgba,
            mode="quality (base+draft refine)",
            conditioning=ext_cond,
            match="PSSR_NO_DRAFT",
        )
        # U08: fast + detail_restore > 0 -> PSSR_FAST_NO_DETAIL
        _assert_raises(
            ValueError,
            upscaler.upscale,
            pipe_with_draft,
            vid_rgba,
            mode="fast (base_only)",
            detail_restore=0.35,
            conditioning=ext_cond,
            match="PSSR_FAST_NO_DETAIL",
        )
        # U08: cie_lab_reinhard forbidden
        _assert_raises(
            ValueError,
            upscaler.upscale,
            pipe_with_draft,
            vid_rgba,
            mode="quality (base+draft refine)",
            color_match="cie_lab_reinhard",
            conditioning=ext_cond,
        )

        # Positive fast & quality runs + RGBA + lossless audio passthrough
        captured_specs: list[dict[str, Any]] = []

        def _fake_runner(*, rgb: Any, pipe: Any, spec: dict[str, Any], conditioning: Any) -> Any:
            captured_specs.append(spec)
            f, _, _, c = rgb.shape
            return torch.full((f, spec["out_h"], spec["out_w"], c), 0.5, dtype=rgb.dtype)

        out_fast, out_aud_fast = upscaler.upscale(
            pipe_with_draft,
            vid_rgba,
            mode="fast (base_only)",
            scale=2.0,
            conditioning=ext_cond,
            audio=audio_in,
            _runner=_fake_runner,
        )
        assert tuple(out_fast.shape) == (5, 128, 192, 4)
        assert out_aud_fast["sample_rate"] == 32000
        assert torch.equal(out_aud_fast["waveform"], wav)
        assert captured_specs[-1]["total_steps"] == 1
        assert captured_specs[-1]["nominal_times"] == (699,)

        out_qual, out_aud_qual = upscaler.upscale(
            pipe_with_draft,
            vid_rgba,
            mode="quality (base+draft refine)",
            scale=1.5,
            detail_restore=0.6,
            conditioning=ext_cond,
            audio=audio_in,
            _runner=_fake_runner,
        )
        assert tuple(out_qual.shape) == (5, 96, 144, 4)
        assert captured_specs[-1]["total_steps"] == 4
        assert captured_specs[-1]["nominal_times"] == (699, 599, 499, 399)
        assert torch.equal(out_aud_qual["waveform"], wav)

        # Small inputs obey min_resolution=64 floor
        out_min, _ = upscaler.upscale(
            pipe_with_draft,
            torch.rand((1, 32, 48, 3)),
            mode="fast (base_only)",
            scale=1.5,
            conditioning=ext_cond,
            _runner=_fake_runner,
        )
        assert tuple(out_min.shape) == (1, 64, 80, 3)


def test_mutation_m5_fast_detail_guard() -> None:
    """Mutation M5: temporarily disable detail_restore>0 check on fast mode -> test MUST go RED."""
    src_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "pssr.py"
    src = src_path.read_text(encoding="utf-8")
    mutated = src.replace(
        'if resolved_mode == "fast" and d_restore > 0.0:',
        'if False and resolved_mode == "fast" and d_restore > 0.0:',
        1,
    )
    assert mutated != src, "Mutation anchor missing in qf_pssr.py"
    ns: dict[str, Any] = {"__file__": str(src_path), "__package__": "qf_internal.vsr"}
    exec(compile(mutated, str(src_path), "exec"), ns)  # noqa: S102
    mut_upscaler = ns["QuantFuncPSSRUpscale"]()
    fake_pipe = {
        "family": "pssr",
        "draft_path": None,
        "empty_context_path": "/tmp/fake.safetensors",
        "manifest": qf_pssr.load_pssr_manifest(),
    }
    ext_cond = [[torch.zeros((1, 4, 4096)), {}]]
    try:
        mut_upscaler.upscale(
            fake_pipe,
            torch.rand((1, 64, 64, 3)),
            mode="fast (base_only)",
            detail_restore=0.5,
            conditioning=ext_cond,
            _runner=lambda **kw: torch.zeros((1, 128, 128, 3)),
        )
    except ValueError as exc:
        if "PSSR_FAST_NO_DETAIL" in str(exc):
            raise AssertionError("Mutation M5 failed to drop PSSR_FAST_NO_DETAIL guard") from exc
    # Verified mutated code allowed fast+detail_restore=0.5 without raising PSSR_FAST_NO_DETAIL!


def test_temporal_windows_short_videos_and_engine_version_gate() -> None:
    # U12 short video window planning F=1, 2, 4, 5, 33 + full tail-backtrack 4k+1 windows
    for f in (1, 2, 4, 5, 33):
        wins = qf_pssr.plan_pssr_temporal_windows(f, 33, 16)
        assert wins == [{"start": 0, "count": f, "overlap_prev": 0, "skip_leading": 0}]
    wins_21 = qf_pssr.plan_pssr_temporal_windows(21, 17, 8)
    assert wins_21 == [
        {"start": 0, "count": 17, "overlap_prev": 0, "skip_leading": 0},
        {"start": 4, "count": 17, "overlap_prev": 13, "skip_leading": 1},
    ]
    wins_long = qf_pssr.plan_pssr_temporal_windows(65, 33, 16)
    assert wins_long == [
        {"start": 0, "count": 33, "overlap_prev": 0, "skip_leading": 0},
        {"start": 17, "count": 33, "overlap_prev": 16, "skip_leading": 1},
        {"start": 32, "count": 33, "overlap_prev": 18, "skip_leading": 1},
    ]

    # FlowScheduler check (scalar formula + BF16-rounded 1000-entry LUT lookup)
    assert abs(qf_pssr.pssr_flow_sigma(0.5) - (2.5 / 3.0)) < 1e-9
    lut_sigmas = qf_pssr.resolve_pssr_flow_sigmas([699, 599, 499, 399], 5.0)
    for got, exp in zip(lut_sigmas, (0.699824, 0.600312, 0.500600, 0.400815), strict=True):
        assert abs(got - exp) < 1e-4, f"LUT mismatch: {got} vs {exp}"

    # U36: engine < 0.0.28 rejected cleanly
    old_lib = SimpleNamespace(qf_version=lambda: b"0.0.27")
    _assert_raises(RuntimeError, qf_pssr.assert_pssr_engine_version, old_lib, match="0.0.28")
    missing_syms = SimpleNamespace(qf_version=lambda: b"0.0.28")
    _assert_raises(RuntimeError, qf_pssr.assert_pssr_engine_version, missing_syms, match="ABI v17")


def test_workflow_graph_markdown_parity_and_static_hygiene() -> None:
    # Check AST zero module/class-level numeric constants (R1)
    src = read_logical_source(PLUGIN_ROOT, "qf_pssr.py")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for val in ast.walk(node.value):
                if isinstance(val, ast.Constant) and isinstance(val.value, (int, float)):
                    raise AssertionError(f"Module-level numeric literal in qf_pssr.py:{node.lineno}")

    # Check PSSR workflow JSON + MarkdownNote parity + _banned_terms check
    wf_path = PLUGIN_ROOT / "example_workflows" / "QuantFunc-PSSR-VideoUpscale.json"
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    notes = [n for n in wf["nodes"] if n.get("type") == "MarkdownNote"]
    assert len(notes) == 1
    assert notes[0]["widgets_values"][0] == notes[0]["widgets_values_named"]["text"]
    note_text = notes[0]["widgets_values"][0]
    assert not bt.desc_hits(note_text), f"Banned vocab in workflow MarkdownNote: {bt.desc_hits(note_text)}"
    assert not bt.term_hits(note_text)
    for cls in (qf_pssr.QuantFuncPSSRLoader, qf_pssr.QuantFuncPSSRUpscale):
        assert not bt.desc_hits(cls.DESCRIPTION)
        spec = cls.INPUT_TYPES()
        for sec in ("required", "optional"):
            for v in spec[sec].values():
                if len(v) > 1 and isinstance(v[1], dict) and "tooltip" in v[1]:
                    assert not bt.desc_hits(v[1]["tooltip"]), f"Banned tooltip hit: {v[1]['tooltip']}"

    # Verify links reference existing nodes
    node_ids = {n["id"] for n in wf["nodes"]}
    for link in wf["links"]:
        assert link[1] in node_ids and link[3] in node_ids

    # Check config qf_native.json matches pssr hints
    manifest = qf_pssr.load_pssr_manifest()
    assert manifest["family"] == "pssr"
    assert manifest["pssr_config"]["in_dim"] == 32
    assert "bicubic" not in src


def test_pssr_native_capi_non_runner_e2e_and_fail_closed() -> None:
    calls: dict[str, Any] = {
        "post_ops": [],
        "sigmas": [],
        "sess": [],
        "max_ctx": [],
        "ctx_dims": [],
        "enc": 0,
        "dec": 0,
        "end": 0,
        "plan": 0,
    }
    xfm_h, vae_h, sess_h = 0x7101, 0x7102, 0x7103

    class _MockPssrLib:
        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, p: Any, out_p: Any) -> int:
            vcfg = json.loads(p._obj.config_json.decode("utf-8"))
            assert set(vcfg.keys()) <= qf_vsr_common.VAE_CREATE_CONFIG_ALLOWLIST
            assert "model_arch" not in vcfg and "api_key" not in vcfg
            assert vcfg["vae_arch"] == "wan21_causal3d"
            pssr_ref = qf_pssr.load_pssr_manifest()["pssr_config"]
            assert len(vcfg["latents_mean"]) == 16 and len(vcfg["latents_std"]) == 16
            assert vcfg["latents_mean"] == [float(v) for v in pssr_ref["vae_latents_mean"]]
            assert vcfg["latents_std"] == [float(v) for v in pssr_ref["vae_latents_std"]]
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            bp = bp_ptr._obj
            sopts = json.loads(bp.options_json.decode("utf-8"))
            assert set(sopts.keys()) <= qf_engine.SESSION_OPTIONS_ALLOWLIST
            assert "sample_sigmas" not in sopts
            calls["max_ctx"].append(tuple(bp.max_context_dims))
            calls["sess"].append(sopts)
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, s: Any) -> int:
            assert int(getattr(s, "value", s)) == sess_h
            calls["end"] += 1
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, sess: Any, sp_ptr: Any) -> int:
            assert int(getattr(sess, "value", sess)) == sess_h and int(getattr(sess, "value", sess)) != xfm_h
            sp = sp_ptr._obj
            assert sp.latent_in != sp.velocity_out
            assert tuple(sp.dims) == (1, 32, 1, 16, 16)
            assert sp.velocity_out_capacity == 1 * 16 * 1 * 16 * 16 * ctypes.sizeof(ctypes.c_float) or sp.velocity_out_capacity > 0
            assert 0.0 <= sp.sigma <= 100.0
            calls["sigmas"].append(round(float(sp.sigma), 4))
            if sp.context:
                calls["ctx_dims"].append(tuple(sp.context_dims))
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, vae: Any, ep_ptr: Any) -> int:
            assert int(getattr(vae, "value", vae)) == vae_h
            assert ep_ptr._obj.flags & qf_engine._QF_VAE_ENC_FLAG_PIXELS_IS_HOST
            calls["enc"] += 1
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, vae: Any, dp_ptr: Any) -> int:
            assert int(getattr(vae, "value", vae)) == vae_h
            assert dp_ptr._obj.flags & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST
            calls["dec"] += 1
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, pp_ptr: Any) -> int:
            pp = pp_ptr._obj
            op = int(pp.op_mode)
            opts = json.loads(pp.options_json.decode("utf-8")) if pp.options_json else {}
            if op == qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE:
                assert pp.dtype == qf_capi.QF_DTYPE_FP32
                assert tuple(pp.dims_b) == (1, 3, 1, 128, 128)
                assert pp.src_b is None and pp.src_b_bytes == 0
                assert opts == {"clamp_unit": True}
            elif op == qf_capi.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE:
                assert pp.dtype == qf_capi.QF_DTYPE_FP32
                assert opts == {"alpha": 1.0}
            elif op == qf_capi.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE:
                assert pp.src_b is not None and pp.src_b_bytes == pp.src_a_bytes
                assert pp.dst != pp.src_b
                assert opts == {"strength": 0.3, "thresh_lo": 0.04, "thresh_hi": 0.14, "radius": 2}
            elif op == qf_capi.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE:
                assert pp.dtype == qf_capi.QF_DTYPE_FP32
            calls["post_ops"].append(op)
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            calls["plan"] += 1
            p = p_ptr._obj
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 128
            p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 128, 128
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)
        mock_lib = _MockPssrLib()
        (pipe,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=mock_lib,
        )
        assert int(pipe["_xfm_ctx"].xfm.value) == xfm_h
        assert int(pipe["_vae_ctx"].vae.value) == vae_h
        cond = [[torch.zeros((1, 8, 4096), dtype=torch.float32), {}]]
        out_img, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe,
            torch.zeros((1, 64, 64, 3), dtype=torch.float16),
            mode="quality (base+draft refine)",
            scale=2.0,
            detail_restore=0.35,
            static_stabilize=0.3,
            color_match="temporal_affine",
            tile_size=128,
            tile_overlap=16,
            conditioning=cond,
        )
        assert tuple(out_img.shape) == (1, 128, 128, 3)
        assert calls["sigmas"] == [0.699, 0.599, 0.499, 0.399]
        # Single-window clip: Lanczos4(0), Stabilize(1) x2 (draft+base), FFT fuse(3), NO lq TemporalBlend(2)
        assert calls["post_ops"] == [0, 1, 1, 3]
        assert calls["max_ctx"] == [(1, 8, 4096)]
        assert calls["ctx_dims"] == [(1, 8, 4096)] * 4
        assert calls["enc"] == 1 and calls["dec"] == 2 and calls["end"] == 1

        # Negative/mutation check: Lanczos4Resize must fail closed if a C++ backend rejects zero dims_b
        class _StrictDimsBLib:
            def qf_enhance_vsr_postprocess(self, pp_ptr: Any) -> int:
                return qf_capi.QF_ERR_INVALID_ARG if tuple(pp_ptr._obj.dims_b) == (0, 0, 0, 0, 0) else qf_capi.QF_OK

        src_l4 = torch.zeros((1, 3, 2, 32, 32), dtype=torch.float32)
        dst_l4 = torch.zeros((1, 3, 2, 64, 64), dtype=torch.float32)
        qf_pssr._run_pssr_postprocess_op(
            _StrictDimsBLib(),
            op_mode=qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE,
            xfm_ptr=xfm_h,
            src_a=src_l4,
            dst=dst_l4,
            options={"clamp_unit": True},
            torch_mod=torch,
        )
        # Mutating dims_b back to all-zeros catches VSR_PP_L4SH immediately
        _assert_raises(
            RuntimeError,
            qf_pssr._run_pssr_postprocess_op,
            SimpleNamespace(qf_enhance_vsr_postprocess=lambda _p: qf_capi.QF_ERR_INVALID_ARG),
            op_mode=qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE,
            xfm_ptr=xfm_h,
            src_a=src_l4,
            dst=dst_l4,
            options={"clamp_unit": True},
            torch_mod=torch,
        )

        mock_lib._qf_requires_device_ptrs = True
        try:
            from unittest import mock as _mock

            with _mock.patch.object(torch.cuda, "is_available", return_value=False):
                _assert_raises(
                    RuntimeError,
                    qf_pssr.QuantFuncPSSRUpscale().upscale,
                    pipe,
                    torch.zeros((1, 64, 64, 3), dtype=torch.float32),
                    mode="fast (base_only)",
                    scale=2.0,
                    tile_size=128,
                    tile_overlap=16,
                    match="CUDA",
                )
        finally:
            mock_lib._qf_requires_device_ptrs = False

        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None

        orig_res = qf_pssr._resolve_pssr_lib
        qf_pssr._resolve_pssr_lib = lambda lib=None: None  # type: ignore[assignment]
        try:
            _assert_raises(
                RuntimeError,
                qf_pssr.QuantFuncPSSRLoader().load,
                base_model="pssr_base_30l_bf16.safetensors",
                vae_name="Wan2.1_VAE.safetensors",
                _folder_paths=fp,
                match="0.0.28",
            )
            _assert_raises(
                RuntimeError,
                qf_pssr.QuantFuncPSSRUpscale().upscale,
                {"family": "pssr", "empty_context_path": "/x", "manifest": qf_pssr.load_pssr_manifest()},
                torch.zeros((1, 64, 64, 3), dtype=torch.float32),
                match="0.0.28",
            )
        finally:
            qf_pssr._resolve_pssr_lib = orig_res  # type: ignore[assignment]


def test_pssr_compute_dtype_sm89_bf16_sm75_fp16_and_last_error() -> None:
    """ComfyUI float32 IMAGE uses FP32 for Lanczos4/FFT/Affine and BF16 (SM89) or FP16 (SM75) for VAE/DiT."""
    xfm_h, vae_h, sess_h = 0x7201, 0x7202, 0x7203

    class _DTypeMockPssrLib:
        def __init__(self, arch_code: int, *, fail_op: str | None = None, last_err_bytes: bytes = b"") -> None:
            self.arch_code = arch_code
            self.fail_op = fail_op
            self.last_err_bytes = last_err_bytes
            self.seen: dict[str, list[Any]] = {
                "enc": [],
                "sess_cond": [],
                "step": [],
                "step_ctx": [],
                "dec": [],
                "post_l4": [],
                "post_stab": [],
                "post_fft": [],
                "post_aff": [],
            }

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return self.last_err_bytes

        def qf_device_query_caps(self, device_id: int, out_ptr: Any) -> int:
            caps = out_ptr._obj
            caps.device_id = int(device_id)
            caps.arch_code = int(self.arch_code)
            return qf_capi.QF_OK

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            self.seen["sess_cond"].append(int(bp_ptr._obj.cond_dtype))
            if self.fail_op == "session_begin":
                return qf_capi.QF_ERR_INVALID_ARG
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _sess: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            self.seen["step"].append(int(sp.dtype))
            self.seen["step_ctx"].append(int(sp.context_dtype))
            if self.fail_op == "step":
                return qf_capi.QF_ERR_INVALID_ARG
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _vae: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            self.seen["enc"].append((int(ep.pixels_dtype), int(ep.out_dtype)))
            if self.fail_op == "vae_encode":
                return qf_capi.QF_ERR_INVALID_ARG
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _vae: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            self.seen["dec"].append((int(dp.latent_dtype), int(dp.out_dtype)))
            if self.fail_op == "vae_decode":
                return qf_capi.QF_ERR_INVALID_ARG
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, pp_ptr: Any) -> int:
            pp = pp_ptr._obj
            op = int(pp.op_mode)
            if op == qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE:
                self.seen["post_l4"].append(int(pp.dtype))
            elif op == qf_capi.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE:
                self.seen["post_stab"].append(int(pp.dtype))
            elif op == qf_capi.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE:
                self.seen["post_fft"].append(int(pp.dtype))
            elif op == qf_capi.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE:
                self.seen["post_aff"].append(int(pp.dtype))
            if self.fail_op == "postprocess":
                return qf_capi.QF_ERR_INVALID_ARG
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 128
            p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 128, 128
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)

        # 1) SM89 (BF16) with ComfyUI standard float32 input and conditioning=None + non-None
        lib89 = _DTypeMockPssrLib(89)
        (pipe89,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=lib89,
        )
        out89, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe89,
            torch.zeros((1, 64, 64, 3), dtype=torch.float32),
            mode="quality (base+draft refine)",
            scale=2.0,
            detail_restore=0.35,
            static_stabilize=0.3,
            color_match="temporal_affine",
            tile_size=128,
            tile_overlap=16,
            conditioning=None,
        )
        assert out89.dtype == torch.float32
        assert lib89.seen["post_l4"] == [qf_capi.QF_DTYPE_FP32]
        assert lib89.seen["post_fft"] == [qf_capi.QF_DTYPE_FP32]
        assert lib89.seen["post_aff"] == []
        assert lib89.seen["post_stab"] == [qf_capi.QF_DTYPE_BF16, qf_capi.QF_DTYPE_BF16]
        assert lib89.seen["enc"] == [(qf_capi.QF_DTYPE_BF16, qf_capi.QF_DTYPE_BF16)]
        assert lib89.seen["sess_cond"] == [qf_capi.QF_DTYPE_BF16]
        assert lib89.seen["step"] == [qf_capi.QF_DTYPE_BF16] * 4
        assert lib89.seen["step_ctx"] == [qf_capi.QF_DTYPE_BF16] * 4
        assert lib89.seen["dec"] == [(qf_capi.QF_DTYPE_BF16, qf_capi.QF_DTYPE_BF16)] * 2

        # 2) SM75 (FP16) via qf_device_query_caps AND via CUDA get_device_capability mock
        lib75 = _DTypeMockPssrLib(75)
        (pipe75,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=lib75,
        )
        out75, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe75,
            torch.zeros((1, 64, 64, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            detail_restore=0.0,
            static_stabilize=0.2,
            color_match="none",
            tile_size=128,
            tile_overlap=16,
            conditioning=[[torch.zeros((1, 8, 4096), dtype=torch.float32), {}]],
        )
        assert out75.dtype == torch.float32
        assert lib75.seen["post_l4"] == [qf_capi.QF_DTYPE_FP32]
        assert lib75.seen["post_stab"] == [qf_capi.QF_DTYPE_FP16]
        assert lib75.seen["enc"] == [(qf_capi.QF_DTYPE_FP16, qf_capi.QF_DTYPE_FP16)]
        assert lib75.seen["sess_cond"] == [qf_capi.QF_DTYPE_FP16]
        assert lib75.seen["step"] == [qf_capi.QF_DTYPE_FP16]
        assert lib75.seen["step_ctx"] == [qf_capi.QF_DTYPE_FP16]
        assert lib75.seen["dec"] == [(qf_capi.QF_DTYPE_FP16, qf_capi.QF_DTYPE_FP16)]

        with mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
            assert (
                qf_vsr_common._resolve_vsr_compute_dtype(
                    SimpleNamespace(), 0, torch.device("cuda", 0), torch, torch.float32
                )
                == torch.float16
            )
        with mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)):
            assert (
                qf_vsr_common._resolve_vsr_compute_dtype(
                    SimpleNamespace(), 0, torch.device("cuda", 0), torch, torch.float32
                )
                == torch.bfloat16
            )

        # 3) Negative tests: qf_last_error() diagnostic is surfaced in RuntimeError
        for fail_op, diag in (
            ("step", b"QF:PSSR_DTI_MIS: input activation dtype mismatch"),
            ("vae_encode", b"QF:PSSR_ENC_ERR: encode buffer mismatch"),
            ("vae_decode", b"QF:PSSR_DEC_ERR: decode buffer mismatch"),
            ("postprocess", b"QF:PSSR_L4_ERR: postprocess op failed"),
        ):
            lib_err = _DTypeMockPssrLib(89, fail_op=fail_op, last_err_bytes=diag)
            (pipe_err,) = qf_pssr.QuantFuncPSSRLoader().load(
                base_model="pssr_base_30l_bf16.safetensors",
                vae_name="Wan2.1_VAE.safetensors",
                _folder_paths=fp,
                _lib=lib_err,
            )
            _assert_raises(
                RuntimeError,
                qf_pssr.QuantFuncPSSRUpscale().upscale,
                pipe_err,
                torch.zeros((1, 64, 64, 3), dtype=torch.float32),
                mode="fast (base_only)",
                scale=2.0,
                tile_size=128,
                tile_overlap=16,
                match=diag.decode("utf-8").split(":")[1],
            )
            pipe_err["_vae_ctx"].vae = None
            pipe_err["_xfm_ctx"].xfm = None

        pipe89["_vae_ctx"].vae = None
        pipe89["_xfm_ctx"].xfm = None
        pipe75["_vae_ctx"].vae = None
        pipe75["_xfm_ctx"].xfm = None


def test_pssr_orchestration_5p0_p1_regressions() -> None:
    """Verify all 5 PSSR orchestration fixes: window blend, 4k+1 pad/crop, LUT, post-DiT stabilize, FFT fusion."""
    xfm_h, vae_h, sess_h = 0x7301, 0x7302, 0x7303

    class _RegMockLib:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.enc_dims: list[tuple[int, ...]] = []
            self.dec_dims: list[tuple[int, ...]] = []
            self.stab_checks: list[dict[str, Any]] = []
            self.blend_calls: list[dict[str, Any]] = []
            self.fft_calls: list[dict[str, Any]] = []
            self.step_lats: list[float] = []
            self.enc_fill = 0.0
            self.l4_fill = 0.05
            self.dec_vals_by_window: list[float] = []
            self.dec_mode = "constant"
            self.win_idx = 0

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = 89
            return qf_capi.QF_OK

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _sess: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            self.events.append(f"step:{sp.step_index}")
            n_lat = 1 * 16 * sp.dims[2] * sp.dims[3] * sp.dims[4]
            lat_in = (ctypes.c_uint16 * (n_lat * 2)).from_address(int(sp.latent_in))
            # Decode first BF16 element of lat_state to track Euler sigma deltas
            top16 = lat_in[0]
            self.step_lats.append(struct.unpack("<f", struct.pack("<I", top16 << 16))[0])
            # Write vel_out = +1.0 in BF16 (0x3F80) for base step (s_idx=0) or -0.5 (0xBF00) for draft
            bf16_bits = 0x3F80 if sp.step_index == 0 else 0xBF00
            vel = (ctypes.c_uint16 * n_lat).from_address(int(sp.velocity_out))
            for i in range(n_lat):
                vel[i] = bf16_bits
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _vae: Any, ep_ptr: Any) -> int:
            self.events.append("enc")
            ep = ep_ptr._obj
            dims = tuple(ep.dims)
            self.enc_dims.append(dims)
            _, _, f_pad, h_out, w_out = dims
            t_lat = (f_pad - 1) // 4 + 1
            n_lat = 1 * 16 * t_lat * (h_out // 8) * (w_out // 8)
            u32 = struct.unpack("<I", struct.pack("<f", self.enc_fill))[0]
            bf16_bits = (u32 >> 16) & 0xFFFF
            out = (ctypes.c_uint16 * n_lat).from_address(int(ep.latent_out))
            for i in range(n_lat):
                out[i] = bf16_bits
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _vae: Any, dp_ptr: Any) -> int:
            self.events.append("dec")
            dp = dp_ptr._obj
            self.dec_dims.append(tuple(dp.dims))
            n_px = dp.pixels_out_capacity // 2
            if self.dec_mode == "base_vs_draft":
                first_u16 = ctypes.c_uint16.from_address(int(dp.latent_in)).value
                lat_val = struct.unpack("<f", struct.pack("<I", first_u16 << 16))[0]
                fill_f = 0.2 if lat_val < -0.1 else 0.6
            else:
                fill_f = self.dec_vals_by_window[min(self.win_idx, len(self.dec_vals_by_window) - 1)]
                self.win_idx += 1
            u32 = struct.unpack("<I", struct.pack("<f", fill_f))[0]
            bf16_bits = (u32 >> 16) & 0xFFFF
            out = (ctypes.c_uint16 * n_px).from_address(int(dp.pixels_out))
            for i in range(n_px):
                out[i] = bf16_bits
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, pp_ptr: Any) -> int:
            pp = pp_ptr._obj
            op = int(pp.op_mode)
            opts = json.loads(pp.options_json.decode("utf-8")) if pp.options_json else {}
            if op == qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE:
                self.events.append("l4")
                n_f = pp.dst_capacity // 4
                dst = (ctypes.c_float * n_f).from_address(int(pp.dst))
                for i in range(n_f):
                    dst[i] = self.l4_fill
            elif op == qf_capi.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE:
                self.events.append("stab")
                self.stab_checks.append(
                    {
                        "has_src_b": pp.src_b is not None,
                        "dst_ne_src_b": int(pp.dst) != int(pp.src_b or 0),
                        "dst_ne_src_a": int(pp.dst) != int(pp.src_a),
                        "src_b": int(pp.src_b or 0),
                        "opts": opts,
                    }
                )
                # Copy src_a -> dst cleanly
                ctypes.memmove(int(pp.dst), int(pp.src_a), int(pp.dst_capacity))
            elif op == qf_capi.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE:
                self.events.append("blend")
                n_f = pp.dst_capacity // 4
                pa = (ctypes.c_float * n_f).from_address(int(pp.src_a))
                pb = (ctypes.c_float * n_f).from_address(int(pp.src_b))
                pd = (ctypes.c_float * n_f).from_address(int(pp.dst))
                a_vals = [float(pa[i]) for i in range(min(4, n_f))]
                b_vals = [float(pb[i]) for i in range(min(4, n_f))]
                self.blend_calls.append({"dims": tuple(pp.dims_a), "opts": opts, "a0": a_vals[0], "b0": b_vals[0]})
                for i in range(n_f):
                    pd[i] = 0.5 * (float(pa[i]) + float(pb[i]))
            elif op == qf_capi.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE:
                self.events.append("fft")
                n_f = pp.dst_capacity // 4
                pa = (ctypes.c_float * n_f).from_address(int(pp.src_a))
                pb = (ctypes.c_float * n_f).from_address(int(pp.src_b))
                pd = (ctypes.c_float * n_f).from_address(int(pp.dst))
                self.fft_calls.append({"opts": opts, "a0": float(pa[0]), "b0": float(pb[0])})
                for i in range(n_f):
                    pd[i] = 1.0
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 128
            p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 128, 128
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)

        # Case A (P0 #1 + P0 #2 tail backtrack + P0 #3 fast LUT + P1 #4 post-DiT stabilize):
        # 21 frames with window=17, overlap=8 -> 2 full windows [0..17) and [4..21), overlap=13
        lib_a = _RegMockLib()
        lib_a.dec_vals_by_window = [0.8, 0.4]
        (pipe_a,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=lib_a,
        )
        out_21, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_a,
            torch.full((21, 64, 64, 3), 0.1, dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            window_frames=17,
            window_overlap=8,
            static_stabilize=0.3,
            color_match="temporal_affine",
            tile_size=128,
            tile_overlap=16,
        )
        assert tuple(out_21.shape) == (21, 128, 128, 3)
        # TemporalBlendAffine ONLY called once on the 13-frame overlap between Window 0 (0.8) & Window 1 (0.4), NEVER 0.1 LQ!
        assert len(lib_a.blend_calls) == 1
        assert lib_a.blend_calls[0]["dims"] == (1, 3, 13, 128, 128)
        assert lib_a.blend_calls[0]["opts"] == {"skip_leading": 1, "color_match": True}
        assert abs(lib_a.blend_calls[0]["a0"] - 0.8) < 1e-2
        assert abs(lib_a.blend_calls[0]["b0"] - 0.4) < 1e-2
        assert torch.allclose(out_21[0], torch.full((128, 128, 3), 0.8), atol=1e-2)
        assert torch.allclose(out_21[10], torch.full((128, 128, 3), 0.6), atol=1e-2)
        # With color_match="temporal_affine", tail frames inherit clamped bc=+0.08 -> 0.4 + 0.08 = 0.48
        assert torch.allclose(out_21[20], torch.full((128, 128, 3), 0.48), atol=1e-2)
        # StaticLatentStabilize strictly AFTER step:0 and BEFORE dec, with non-None src_b != dst
        assert lib_a.events[:5] == ["l4", "enc", "step:0", "stab", "dec"]
        assert len(lib_a.stab_checks) == 2
        assert all(c["has_src_b"] and c["dst_ne_src_b"] and c["dst_ne_src_a"] for c in lib_a.stab_checks)
        assert lib_a.stab_checks[0]["opts"] == {"strength": 0.3, "thresh_lo": 0.04, "thresh_hi": 0.14, "radius": 2}

        # Case B (P0 #2 non-4k+1 short clip 12 frames -> padded to 13 for encode/decode, cropped back to 12 non-zero tail)
        lib_b = _RegMockLib()
        lib_b.dec_vals_by_window = [0.75]
        (pipe_b,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=lib_b,
        )
        out_12, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_b,
            torch.zeros((12, 64, 64, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            window_frames=33,
            window_overlap=16,
            static_stabilize=0.0,
            color_match="temporal_affine",
            tile_size=128,
            tile_overlap=16,
        )
        assert tuple(out_12.shape) == (12, 128, 128, 3)
        assert lib_b.enc_dims == [(1, 3, 13, 128, 128)]
        assert lib_b.dec_dims == [(1, 16, 4, 16, 16)]
        assert len(lib_b.blend_calls) == 0  # single window never calls TemporalBlendAffine
        assert float(out_12[9:12].abs().min().item()) > 0.7

        # Case C (P0 #3 exact LUT trajectory + P1 #5 detail_restore=0.25 base+draft FFT fuse with alpha=1.0)
        lib_c = _RegMockLib()
        lib_c.dec_mode = "base_vs_draft"
        (pipe_c,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=lib_c,
        )
        out_fft, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_c,
            torch.zeros((1, 64, 64, 3), dtype=torch.float32),
            mode="quality (base+draft refine)",
            scale=2.0,
            detail_restore=0.25,
            static_stabilize=0.0,
            color_match="none",
            tile_size=128,
            tile_overlap=16,
        )
        # Verify step 1 latent equals cond_lat(0.0) - vel0(1.0) * (0.699824 - 0.600312) ~= -0.0995 (not 0.9207 - ...)
        expected_step1 = -(0.699824 - 0.600312)
        assert abs(lib_c.step_lats[1] - expected_step1) < 2e-3, f"step1 lat {lib_c.step_lats[1]} vs {expected_step1}"
        assert len(lib_c.fft_calls) == 1
        assert lib_c.fft_calls[0]["opts"] == {"alpha": 1.0}
        assert abs(lib_c.fft_calls[0]["a0"] - 0.2) < 1e-2  # base_rgb
        assert abs(lib_c.fft_calls[0]["b0"] - 0.6) < 1e-2  # draft_rgb (NOT 0.05 Lanczos LQ!)
        assert torch.allclose(out_fft, torch.full((1, 128, 128, 3), 0.70), atol=1e-2)

        for p in (pipe_a, pipe_b, pipe_c):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_pssr_temporal_affine_tail_continuity_and_producer_stream() -> None:
    """TemporalBlendAffine extends solved (gc, bc) onto tail frames (f=16->17 zero jump), and producer_stream is passed."""
    xfm_h, vae_h, sess_h = 0x7401, 0x7402, 0x7403

    class _AffineStreamLib:
        def __init__(self, win_vals: list[float]) -> None:
            self.win_vals = list(win_vals)
            self.win_idx = 0
            self.streams: dict[str, list[int]] = {"l4": [], "enc": [], "bp": [], "sp": [], "dec": [], "blend": []}

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = 89
            return qf_capi.QF_OK

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            self.streams["bp"].append(int(bp_ptr._obj.producer_stream))
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _sess: Any, sp_ptr: Any) -> int:
            self.streams["sp"].append(int(sp_ptr._obj.producer_stream))
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _vae: Any, ep_ptr: Any) -> int:
            self.streams["enc"].append(int(ep_ptr._obj.producer_stream))
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _vae: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            self.streams["dec"].append(int(dp.producer_stream))
            fill_f = self.win_vals[min(self.win_idx, len(self.win_vals) - 1)]
            self.win_idx += 1
            u32 = struct.unpack("<I", struct.pack("<f", fill_f))[0]
            bf16_bits = (u32 >> 16) & 0xFFFF
            n_px = dp.pixels_out_capacity // 2
            out = (ctypes.c_uint16 * n_px).from_address(int(dp.pixels_out))
            for i in range(n_px):
                out[i] = bf16_bits
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, pp_ptr: Any) -> int:
            pp = pp_ptr._obj
            op = int(pp.op_mode)
            if op == qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE:
                self.streams["l4"].append(int(pp.producer_stream))
            elif op == qf_capi.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE:
                self.streams["blend"].append(int(pp.producer_stream))
                opts = json.loads(pp.options_json.decode("utf-8")) if pp.options_json else {}
                do_cm = bool(opts.get("color_match", True))
                b, c, t, h, w = tuple(int(d) for d in pp.dims_a)
                pa = torch.frombuffer((ctypes.c_float * (b * c * t * h * w)).from_address(int(pp.src_a)), dtype=torch.float32).reshape(b, c, t, h, w)
                pb = torch.frombuffer((ctypes.c_float * (b * c * t * h * w)).from_address(int(pp.src_b)), dtype=torch.float32).reshape(b, c, t, h, w)
                if do_cm:
                    g, bias = qf_pssr._solve_temporal_color_affine(pa, pb, skip_leading=int(opts.get("skip_leading", 0)), torch_mod=torch)  # noqa: SLF001
                    pb_adj = pb * g.float().view(1, c, 1, 1, 1) + bias.float().view(1, c, 1, 1, 1)
                else:
                    pb_adj = pb
                # C++ Hann blend reaches alpha=1.0 at the final overlap frame t-1
                alphas = torch.linspace(0.0, 1.0, t, dtype=torch.float32).view(1, 1, t, 1, 1)
                blended = pa * (1.0 - alphas) + pb_adj * alphas
                dst = (ctypes.c_float * (b * c * t * h * w)).from_address(int(pp.dst))
                ctypes.memmove(dst, int(blended.contiguous().data_ptr()), int(pp.dst_capacity))
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 128
            p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 128, 128
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)

        # Within max_bias_dev=0.08: win0=0.50, win1=0.45 -> bc=+0.05 -> f=16==0.50 and f=17..20==0.50
        lib_cm = _AffineStreamLib([0.50, 0.45])
        (pipe_cm,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=lib_cm,
        )
        out_cm, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_cm,
            torch.zeros((21, 64, 64, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            window_frames=17,
            window_overlap=8,
            static_stabilize=0.0,
            color_match="temporal_affine",
            tile_size=128,
            tile_overlap=16,
        )
        assert abs(float(out_cm[16].mean().item()) - 0.50) < 1e-2
        assert abs(float(out_cm[17].mean().item()) - float(out_cm[16].mean().item())) < 1e-4
        assert abs(float(out_cm[20].mean().item()) - 0.50) < 1e-2
        for k, vals in lib_cm.streams.items():
            assert vals and all(v == 0 for v in vals), f"{k} streams: {vals}"

        # color_match="none" must NOT apply affine shift to tail frames
        lib_no = _AffineStreamLib([0.50, 0.45])
        (pipe_no,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=lib_no,
        )
        out_no, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_no,
            torch.zeros((21, 64, 64, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            window_frames=17,
            window_overlap=8,
            static_stabilize=0.0,
            color_match="none",
            tile_size=128,
            tile_overlap=16,
        )
        assert abs(float(out_no[20].mean().item()) - 0.45) < 1e-2

        # CUDA stream pointer propagation verification via lightweight fake CUDA objects
        class _FakeCudaTorch:
            float32 = torch.float32
            float16 = torch.float16
            bfloat16 = torch.bfloat16

            class cuda:
                @staticmethod
                def current_stream(_dev: Any) -> Any:
                    return SimpleNamespace(cuda_stream=0xFACE1234)

        class _FakeCudaBuf:
            def __init__(self, t: torch.Tensor) -> None:
                self._t = t
                self.shape = t.shape
                self.ndim = t.ndim
                self.dtype = t.dtype
                self.device = SimpleNamespace(type="cuda", index=0)

            def data_ptr(self) -> int:
                return int(self._t.data_ptr())

            def numel(self) -> int:
                return int(self._t.numel())

            def element_size(self) -> int:
                return int(self._t.element_size())

        seen_ps: list[int] = []

        class _StreamProbeLib:
            def qf_enhance_vsr_postprocess(self, pp_ptr: Any) -> int:
                seen_ps.append(int(pp_ptr._obj.producer_stream))
                return qf_capi.QF_OK

        qf_pssr._run_pssr_postprocess_op(  # noqa: SLF001
            _StreamProbeLib(),
            op_mode=qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE,
            xfm_ptr=xfm_h,
            src_a=_FakeCudaBuf(torch.zeros((1, 3, 2, 32, 32), dtype=torch.float32)),
            dst=_FakeCudaBuf(torch.zeros((1, 3, 2, 64, 64), dtype=torch.float32)),
            options={"clamp_unit": True},
            torch_mod=_FakeCudaTorch,
        )
        assert seen_ps == [0xFACE1234]

        for p in (pipe_cm, pipe_no):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_temporal_color_affine_no_fp64() -> None:
    """T14: qf_pssr.py eliminates float64, releases encode temps early, and matches FP64 reference <= 1e-5 at 1e3 offset."""
    src = read_logical_source(PLUGIN_ROOT, "qf_pssr.py")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("float64", "double"):
            raise AssertionError(f"Forbidden FP64 reference '.{node.attr}' in qf_pssr.py:{node.lineno}")
    # Verify _execute_native_pssr_window_tile deletes src_bcthw_f32 and up_bcthw_f32 early before DiT
    win_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_execute_native_pssr_window_tile"
    )
    deleted_names: set[str] = set()
    for node in ast.walk(win_fn):
        if isinstance(node, ast.Delete):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    deleted_names.add(tgt.id)
    assert "src_bcthw_f32" in deleted_names and "up_bcthw_f32" in deleted_names

    def _ref_affine_f64(pa_bcthw: torch.Tensor, pb_bcthw: torch.Tensor, skip_leading: int) -> tuple[torch.Tensor, torch.Tensor]:
        ov = int(pa_bcthw.shape[2])
        eff_skip = 0 if (ov <= 1 or skip_leading <= 0) else min(int(skip_leading), ov - 1)
        a64 = pa_bcthw[0, :, eff_skip:, :, :].to(dtype=torch.float64)
        b64 = pb_bcthw[0, :, eff_skip:, :, :].to(dtype=torch.float64)
        ma = a64.mean(dim=(1, 2, 3))
        mb = b64.mean(dim=(1, 2, 3))
        va = ((a64 - ma.view(-1, 1, 1, 1)) ** 2).mean(dim=(1, 2, 3)).clamp(min=0.0)
        vb = ((b64 - mb.view(-1, 1, 1, 1)) ** 2).mean(dim=(1, 2, 3)).clamp(min=0.0)
        sa, sb = torch.sqrt(va), torch.sqrt(vb)
        rg = torch.where(sb > 1e-4, sa / sb.clamp(min=1e-4), torch.ones_like(sb))
        g = rg.clamp(0.92, 1.08)
        b = (ma - g * mb).clamp(-0.08, 0.08)
        return g, b

    gen = torch.Generator(device="cpu").manual_seed(2026)

    # 1) Standard [0, 1] range overlap
    pb_unit = torch.rand((1, 3, 5, 32, 32), generator=gen, dtype=torch.float32)
    pa_unit = (pb_unit * torch.tensor([1.03, 0.96, 1.05]).view(1, 3, 1, 1, 1)
               + torch.tensor([0.02, -0.03, 0.01]).view(1, 3, 1, 1, 1))
    g_u, b_u = qf_pssr._solve_temporal_color_affine(pa_unit, pb_unit, skip_leading=1, torch_mod=torch)  # noqa: SLF001
    rg_u, rb_u = _ref_affine_f64(pa_unit, pb_unit, skip_leading=1)
    assert g_u.dtype == torch.float32 and b_u.dtype == torch.float32
    assert float((g_u.double() - rg_u).abs().max().item()) <= 1e-5
    assert float((b_u.double() - rb_u).abs().max().item()) <= 1e-5

    # 2) Large 1e3 offset: variance/gain accuracy and pure-shift unclamped bias accuracy <= 1e-5
    noise = torch.randn((1, 3, 4, 32, 32), generator=gen, dtype=torch.float32) * 0.25
    pb_1e3 = 1000.0 + noise
    pa_1e3_scaled = 1000.0 + noise * torch.tensor([1.04, 0.95, 1.02]).view(1, 3, 1, 1, 1) + 0.03
    g_s, b_s = qf_pssr._solve_temporal_color_affine(pa_1e3_scaled, pb_1e3, skip_leading=1, torch_mod=torch)  # noqa: SLF001
    rg_s, rb_s = _ref_affine_f64(pa_1e3_scaled, pb_1e3, skip_leading=1)
    assert g_s.dtype == torch.float32 and b_s.dtype == torch.float32
    assert float((g_s.double() - rg_s).abs().max().item()) <= 1e-5
    assert float((b_s.double() - rb_s).abs().max().item()) <= 1e-5

    pa_1e3_shift = pb_1e3 + torch.tensor([0.04, -0.03, 0.02]).view(1, 3, 1, 1, 1)
    g_sh, b_sh = qf_pssr._solve_temporal_color_affine(pa_1e3_shift, pb_1e3, skip_leading=1, torch_mod=torch)  # noqa: SLF001
    rg_sh, rb_sh = _ref_affine_f64(pa_1e3_shift, pb_1e3, skip_leading=1)
    assert g_sh.dtype == torch.float32 and b_sh.dtype == torch.float32
    assert float((g_sh.double() - rg_sh).abs().max().item()) <= 1e-5
    assert float((b_sh.double() - rb_sh).abs().max().item()) <= 1e-5

    # 3) Zero-variance constant 1e3 offset (degenerate std_b == 0 -> gain == 1.0, finite bias)
    pb_const = torch.full((1, 3, 3, 16, 16), 1000.0, dtype=torch.float32)
    pa_const = torch.full((1, 3, 3, 16, 16), 1000.05, dtype=torch.float32)
    g_c, b_c = qf_pssr._solve_temporal_color_affine(pa_const, pb_const, skip_leading=0, torch_mod=torch)  # noqa: SLF001
    rg_c, rb_c = _ref_affine_f64(pa_const, pb_const, skip_leading=0)
    assert g_c.dtype == torch.float32 and b_c.dtype == torch.float32
    assert torch.isfinite(g_c).all() and torch.isfinite(b_c).all()
    assert float((g_c.double() - rg_c).abs().max().item()) <= 1e-5
    assert float((b_c.double() - rb_c).abs().max().item()) <= 1e-5

    # 4) Streaming BF16 overlap=[1,3,12,64,64] matches FP64 reference and blended_ov_bcthw is freed before solve
    pb_bf = (0.5 + 0.1 * torch.randn((1, 3, 12, 64, 64), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    pa_bf = (pb_bf.float() * 1.04 - 0.02).to(torch.bfloat16)
    g_bf, b_bf = qf_pssr._solve_temporal_color_affine(pa_bf, pb_bf, skip_leading=2, torch_mod=torch)  # noqa: SLF001
    rg_bf, rb_bf = _ref_affine_f64(pa_bf, pb_bf, skip_leading=2)
    assert float((g_bf.double() - rg_bf).abs().max().item()) <= 1e-5
    assert float((b_bf.double() - rb_bf).abs().max().item()) <= 1e-5
    pssr_src = read_logical_source(PLUGIN_ROOT, "qf_pssr.py")
    idx_del = pssr_src.find("del blended_ov_bcthw")
    idx_solve = pssr_src.find("gain, bias = _solve_temporal_color_affine(")
    assert 0 < idx_del < idx_solve, "blended_ov_bcthw must be deleted before _solve_temporal_color_affine"


def test_pssr_session_hoisting_and_6gb_release() -> None:
    """T44: PSSR hoists session across 4-tile window (incl. corner tiles); 6 GB calls session_end -> unload(0) -> decode."""
    xfm_h, vae_h, sess_h = 0x7501, 0x7502, 0x7503

    class _HoistPssrLib:
        def __init__(self, *, fail_on_step: int | None = None) -> None:
            self.fail_on_step = fail_on_step
            self.events: list[Any] = []
            self.bp_wh: list[tuple[int, int]] = []
            self.dec_hw: list[tuple[int, int]] = []
            self.step_count = 0

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"injected PSSR step failure"

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = 89
            return qf_capi.QF_OK

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_xfm_unload_vram(self, _x: Any, bytes_requested: Any, out_freed: Any) -> int:
            req_val = int(getattr(bytes_requested, "value", bytes_requested))
            self.events.append(("xfm_unload", req_val))
            if out_freed is not None:
                out_freed._obj.value = 64 * 1024 * 1024
            return qf_capi.QF_OK

        def qf_vae_unload_vram(self, _v: Any, bytes_requested: Any, _out_freed: Any) -> int:
            req_val = int(getattr(bytes_requested, "value", bytes_requested))
            self.events.append(("vae_unload", req_val))
            return qf_capi.QF_OK

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            bp = bp_ptr._obj
            self.bp_wh.append((int(bp.width), int(bp.height)))
            self.events.append("sess_begin")
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.events.append("sess_end")
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _sess: Any, _sp_ptr: Any) -> int:
            self.step_count += 1
            self.events.append("step")
            if self.fail_on_step is not None and self.step_count == self.fail_on_step:
                return qf_capi.QF_ERR_BACKEND
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _vae: Any, _ep_ptr: Any) -> int:
            self.events.append("enc")
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _vae: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            self.dec_hw.append((int(dp.dims[3]), int(dp.dims[4])))
            self.events.append("dec")
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_xfm_step_vsr(self, _s: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, _pp_ptr: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            # 4 tiles covering 192x192 with smaller right/bottom corner tiles: 128x128, 64x128, 128x64, 64x64
            specs = [
                (0, 0, 128, 128, 0, 0, 64, 64, 0),
                (128, 0, 192, 128, 64, 0, 96, 64, 1),
                (0, 128, 128, 192, 0, 64, 64, 96, 2),
                (128, 128, 192, 192, 64, 64, 96, 96, 3),
            ]
            p = p_ptr._obj
            p.out_num_tiles[0] = len(specs)
            p.out_eff_tile_h[0] = 128
            p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= len(specs):
                for idx, (ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1, tid) in enumerate(specs):
                    r = p.out_tiles[idx]
                    r.in_x0, r.in_y0, r.in_x1, r.in_y1 = ix0, iy0, ix1, iy1
                    r.out_x0, r.out_y0, r.out_x1, r.out_y1 = ox0, oy0, ox1, oy1
                    r.tile_index = tid
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)

        # Arm A: High-VRAM (>= 48 GiB) 4-tile window -> session_begin == 1, session_end == 1 across all tiles, 0 unloads
        lib_hi = _HoistPssrLib()
        (pipe_hi,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            vram_budget_mb=49152,
            _folder_paths=fp,
            _lib=lib_hi,
        )
        out_hi, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_hi,
            torch.zeros((1, 96, 96, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            static_stabilize=0.0,
            color_match="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_hi.shape) == (1, 192, 192, 3)
        assert lib_hi.events.count("sess_begin") == 1
        assert lib_hi.events.count("sess_end") == 1
        assert lib_hi.events.count("step") == 4
        assert lib_hi.events.count("dec") == 4
        assert lib_hi.dec_hw == [(16, 16), (16, 8), (8, 16), (8, 8)]
        assert lib_hi.bp_wh == [(128, 128)]
        assert not any(isinstance(e, tuple) and e[0] == "xfm_unload" for e in lib_hi.events)
        assert not any(isinstance(e, tuple) and e[0] == "vae_unload" for e in lib_hi.events)

        # Arm B: 6 GB tier (5200 MiB) -> ALL tiles release xfm before encode + boundary unloads
        lib_6g = _HoistPssrLib()
        (pipe_6g,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            vram_budget_mb=5200,
            _folder_paths=fp,
            _lib=lib_6g,
        )
        out_6g, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_6g,
            torch.zeros((1, 96, 96, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            static_stabilize=0.0,
            color_match="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_6g.shape) == (1, 192, 192, 3)
        xfm_unloads = [e for e in lib_6g.events if isinstance(e, tuple) and e[0] == "xfm_unload"]
        vae_unloads = [e for e in lib_6g.events if isinstance(e, tuple) and e[0] == "vae_unload"]
        assert len(xfm_unloads) == 8
        assert len(vae_unloads) == 8
        assert all(req == qf_capi.QF_UINT64_MAX for _, req in xfm_unloads), (
            f"Must pass bytes_requested=QF_UINT64_MAX, got {xfm_unloads}"
        )
        assert all(req == qf_capi.QF_UINT64_MAX for _, req in vae_unloads), (
            f"Must pass bytes_requested=QF_UINT64_MAX for VAE unload, got {vae_unloads}"
        )
        expected_tile0 = [
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "enc",
            ("vae_unload", qf_capi.QF_UINT64_MAX),
            "sess_begin",
            "step",
            "sess_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "dec",
            ("vae_unload", qf_capi.QF_UINT64_MAX),
        ]
        assert lib_6g.events == expected_tile0 * 4

        # Arm C: Exception inside hoisted session closes session cleanly without leaking
        lib_err = _HoistPssrLib(fail_on_step=2)
        (pipe_err,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            vram_budget_mb=49152,
            _folder_paths=fp,
            _lib=lib_err,
        )
        _assert_raises(
            RuntimeError,
            qf_pssr.QuantFuncPSSRUpscale().upscale,
            pipe_err,
            torch.zeros((1, 96, 96, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            static_stabilize=0.0,
            color_match="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert lib_err.events.count("sess_begin") == 1
        assert lib_err.events.count("sess_end") == 1

        # Arm D: Mid-VRAM (<= 24 GiB, e.g., T4 16 GiB / A10G 24 GiB) performs inter-stage VAE/DiT mutual-exclusion unload
        # (post-encode vae_unload + post-DiT xfm_unload) without low_vram CPU chunking, & manifest default_tile_size == 0
        expected_mid_tile = [
            "enc",
            ("vae_unload", qf_capi.QF_UINT64_MAX),
            "sess_begin",
            "step",
            "sess_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "dec",
        ]
        for mid_mb in (16384, 24576):
            lib_mid = _HoistPssrLib()
            (pipe_mid,) = qf_pssr.QuantFuncPSSRLoader().load(
                base_model="pssr_base_30l_bf16.safetensors",
                draft_model="pssr_draft_10l_bf16.safetensors",
                vae_name="Wan2.1_VAE.safetensors",
                vram_budget_mb=mid_mb,
                _folder_paths=fp,
                _lib=lib_mid,
            )
            out_mid, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
                pipe_mid,
                torch.zeros((1, 96, 96, 3), dtype=torch.float32),
                mode="fast (base_only)",
                scale=2.0,
                static_stabilize=0.0,
                color_match="none",
                tile_size=128,
                tile_overlap=0,
            )
            assert tuple(out_mid.shape) == (1, 192, 192, 3)
            assert lib_mid.events == expected_mid_tile * 4, (
                f"Expected mid-VRAM ({mid_mb} MiB) inter-stage unload order, got {lib_mid.events}"
            )
            pipe_mid["_vae_ctx"].vae = None
            pipe_mid["_xfm_ctx"].xfm = None

        assert qf_pssr.load_pssr_manifest()["pssr_config"]["default_tile_size"] == 0
        assert qf_pssr.QuantFuncPSSRUpscale.INPUT_TYPES()["optional"]["tile_size"][1]["default"] == 0

        for p in (pipe_hi, pipe_6g, pipe_err):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_pssr_heterog_multigpu_gpu1_24gb_no_false_low_vram() -> None:
    """Heterog multi-GPU Dir B: GPU 1 (24 GiB & 48 GiB) probes GPU 1 only (no 6 GiB degrade); 24 GiB unloads stages, 48 GiB keeps 0 unloads."""
    xfm_h, vae_h, sess_h = 0x7601, 0x7602, 0x7603
    six_gib = 6 * 1024 * 1024 * 1024
    big_gib = 24 * 1024 * 1024 * 1024
    l40s_gib = 48 * 1024 * 1024 * 1024

    class _HetPssrLib:
        def __init__(self, vram_by_dev: dict[int, int]) -> None:
            self.vram_by_dev = dict(vram_by_dev)
            self.queried_devs: list[int] = []
            self.planned_budgets: list[int] = []
            self.events: list[Any] = []
            self.xfm_unloads: list[int] = []
            self.vae_unloads: list[int] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            d = int(dev_id)
            self.queried_devs.append(d)
            out_ptr._obj.device_id = d
            out_ptr._obj.arch_code = 89
            out_ptr._obj.total_vram_bytes = int(self.vram_by_dev.get(d, 0))
            return qf_capi.QF_OK

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_xfm_unload_vram(self, _x: Any, bytes_requested: Any, out_freed: Any) -> int:
            val = int(getattr(bytes_requested, "value", bytes_requested))
            self.xfm_unloads.append(val)
            self.events.append(("xfm_unload", val))
            if out_freed is not None:
                out_freed._obj.value = 64 * 1024 * 1024
            return qf_capi.QF_OK

        def qf_vae_unload_vram(self, _v: Any, bytes_requested: Any, _out_freed: Any) -> int:
            val = int(getattr(bytes_requested, "value", bytes_requested))
            self.vae_unloads.append(val)
            self.events.append(("vae_unload", val))
            return qf_capi.QF_OK

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            self.events.append("sess_begin")
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.events.append("sess_end")
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _sess: Any, _sp_ptr: Any) -> int:
            self.events.append("step")
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _vae: Any, _ep_ptr: Any) -> int:
            self.events.append("enc")
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _vae: Any, _dp_ptr: Any) -> int:
            self.events.append("dec")
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_xfm_step_vsr(self, _s: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, _pp_ptr: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            self.planned_budgets.append(int(p.vram_budget_bytes))
            specs = [
                (0, 0, 128, 128, 0, 0, 64, 64, 0),
                (128, 0, 192, 128, 64, 0, 96, 64, 1),
                (0, 128, 128, 192, 0, 64, 64, 96, 2),
                (128, 128, 192, 192, 64, 64, 96, 96, 3),
            ]
            p.out_num_tiles[0] = len(specs)
            p.out_eff_tile_h[0] = 128
            p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= len(specs):
                for idx, (ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1, tid) in enumerate(specs):
                    r = p.out_tiles[idx]
                    r.in_x0, r.in_y0, r.in_x1, r.in_y1 = ix0, iy0, ix1, iy1
                    r.out_x0, r.out_y0, r.out_x1, r.out_y1 = ox0, oy0, ox1, oy1
                    r.tile_index = tid
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)

        plib = _HetPssrLib({0: six_gib, 1: big_gib})
        (pipe,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            vram_budget_mb=0,
            parallel_config={"devices": [1], "strategy": "auto"},
            _folder_paths=fp,
            _lib=plib,
            _sm_probe=lambda _idx: 89,
            _device_count_probe=lambda: 2,
        )
        assert pipe["primary_device"] == 1
        plib.queried_devs.clear()
        out_het, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe,
            torch.zeros((1, 96, 96, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            static_stabilize=0.0,
            color_match="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_het.shape) == (1, 192, 192, 3)
        assert 1 in plib.queried_devs and 0 not in plib.queried_devs, (
            f"PSSR on GPU 1 must probe only GPU 1 (not GPU 0), got {plib.queried_devs}"
        )
        assert plib.planned_budgets and all(b == big_gib for b in plib.planned_budgets), (
            f"GPU 1 (24 GiB) must not be degraded by GPU 0 (6 GiB), got {plib.planned_budgets}"
        )
        expected_mid_seq = [
            "enc",
            ("vae_unload", qf_capi.QF_UINT64_MAX),
            "sess_begin",
            "step",
            "sess_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "dec",
        ]
        assert plib.events == expected_mid_seq * 4, (
            f"24 GiB mid-VRAM GPU 1 must use inter-stage unload without 6 GB pre-enc/post-dec unload, got {plib.events}"
        )
        assert plib.xfm_unloads == [qf_capi.QF_UINT64_MAX] * 4
        assert plib.vae_unloads == [qf_capi.QF_UINT64_MAX] * 4

        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None

        # High-VRAM GPU 1 (48 GiB) with GPU 0 = 6 GiB keeps hoisted session and 0 extra unload
        plib_48 = _HetPssrLib({0: six_gib, 1: l40s_gib})
        (pipe_48,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            vram_budget_mb=0,
            parallel_config={"devices": [1], "strategy": "auto"},
            _folder_paths=fp,
            _lib=plib_48,
            _sm_probe=lambda _idx: 89,
            _device_count_probe=lambda: 2,
        )
        out_48, _ = qf_pssr.QuantFuncPSSRUpscale().upscale(
            pipe_48,
            torch.zeros((1, 96, 96, 3), dtype=torch.float32),
            mode="fast (base_only)",
            scale=2.0,
            static_stabilize=0.0,
            color_match="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_48.shape) == (1, 192, 192, 3)
        assert plib_48.planned_budgets and all(b == l40s_gib for b in plib_48.planned_budgets)
        assert plib_48.events.count("sess_begin") == 1
        assert plib_48.events.count("sess_end") == 1
        assert plib_48.events.count("step") == 4
        assert plib_48.xfm_unloads == [] and plib_48.vae_unloads == []

        pipe_48["_vae_ctx"].vae = None
        pipe_48["_xfm_ctx"].xfm = None


def test_pssr_6gb_host_streaming_num_frames_t_lat_and_cpu_overlap_blend() -> None:
    """Verify PSSR 6 GB chunked L4->HOST encode, HOST decode, num_frames=t_lat, and CPU/threshold temporal blend."""
    xfm_h, vae_h, sess_h = 0x7701, 0x7702, 0x7703
    from unittest import mock as _mock

    records: dict[str, Any] = {
        "l4_t_dims": [],
        "enc_flags": [],
        "dec_flags": [],
        "bp_num_frames": [],
        "blend_flags": [],
        "empty_cache_calls": 0,
    }
    cuda_dev = SimpleNamespace(type="cuda", index=0)
    cpu_dev = SimpleNamespace(type="cpu", index=None)

    class _CudaPssrTensor:
        def __init__(self, t: torch.Tensor, dev: Any) -> None:
            self._t = t
            self.shape = t.shape
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.device = dev

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

        def element_size(self) -> int:
            return int(self._t.element_size())

        def unsqueeze(self, dim: int) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.unsqueeze(dim), self.device)

        def permute(self, *dims: int) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.permute(*dims), self.device)

        def contiguous(self) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.contiguous(), self.device)

        def float(self) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.float(), self.device)

        def to(self, device: Any = None, dtype: Any = None) -> _CudaPssrTensor:
            new_dev = self.device
            if device is not None:
                new_dev = cuda_dev if (isinstance(device, str) and device == "cuda") or getattr(device, "type", None) == "cuda" else cpu_dev
            new_dt = dtype if dtype is not None else self.dtype
            return _CudaPssrTensor(self._t.to(dtype=new_dt), new_dev)

        def clone(self) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.clone(), self.device)

        def view(self, *shape: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.view(*shape), self.device)

        def expand(self, *sizes: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.expand(*sizes), self.device)

        def div_(self, other: Any) -> _CudaPssrTensor:
            self._t.div_(self._raw(other))
            return self

        def clamp_(self, min: float | None = None, max: float | None = None) -> _CudaPssrTensor:
            self._t.clamp_(min=min, max=max)
            return self

        def mean(self, dim: Any = None, keepdim: bool = False) -> _CudaPssrTensor:
            t = self._t.mean() if dim is None else self._t.mean(dim=dim, keepdim=keepdim)
            return _CudaPssrTensor(t, self.device)

        def sum(self, dim: Any = None, keepdim: bool = False) -> _CudaPssrTensor:
            t = self._t.sum() if dim is None else self._t.sum(dim=dim, keepdim=keepdim)
            return _CudaPssrTensor(t, self.device)

        def clamp(self, min: float | None = None, max: float | None = None) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t.clamp(min=min, max=max), self.device)

        @staticmethod
        def _raw(x: Any) -> Any:
            return x._t if isinstance(x, _CudaPssrTensor) else x

        def __add__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t + self._raw(other), self.device)

        def __radd__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._raw(other) + self._t, self.device)

        def __sub__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t - self._raw(other), self.device)

        def __rsub__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._raw(other) - self._t, self.device)

        def __mul__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t * self._raw(other), self.device)

        def __rmul__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._raw(other) * self._t, self.device)

        def __truediv__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t / self._raw(other), self.device)

        def __rtruediv__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._raw(other) / self._t, self.device)

        def __gt__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t > self._raw(other), self.device)

        def __lt__(self, other: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t < self._raw(other), self.device)

        def __getitem__(self, idx: Any) -> _CudaPssrTensor:
            return _CudaPssrTensor(self._t[idx], self.device)

        def __setitem__(self, idx: Any, val: Any) -> None:
            rhs = val._t if isinstance(val, _CudaPssrTensor) else val
            self._t[idx] = rhs

    class _FakeCudaPssrTorch:
        float32 = torch.float32
        float16 = torch.float16
        bfloat16 = torch.bfloat16

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def empty_cache() -> None:
                records["empty_cache_calls"] += 1

            @staticmethod
            def current_stream(_d: Any) -> Any:
                return SimpleNamespace(cuda_stream=0)

        @staticmethod
        def device(arg: Any, idx: int | None = None) -> Any:
            return cuda_dev if arg == "cuda" else cpu_dev

        @staticmethod
        def empty(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _CudaPssrTensor:
            dev = cuda_dev if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev
            return _CudaPssrTensor(torch.zeros(shape, dtype=dtype), dev)

        @staticmethod
        def zeros(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _CudaPssrTensor:
            dev = cuda_dev if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev
            return _CudaPssrTensor(torch.zeros(shape, dtype=dtype), dev)

        @staticmethod
        def zeros_like(t: _CudaPssrTensor) -> _CudaPssrTensor:
            return _CudaPssrTensor(torch.zeros_like(t._t), t.device)

        @staticmethod
        def cat(tensors: list[_CudaPssrTensor], dim: int = 0) -> _CudaPssrTensor:
            return _CudaPssrTensor(torch.cat([x._t for x in tensors], dim=dim), tensors[0].device)

        @staticmethod
        def sqrt(t: _CudaPssrTensor) -> _CudaPssrTensor:
            return _CudaPssrTensor(torch.sqrt(t._t), t.device)

        @staticmethod
        def where(cond: _CudaPssrTensor, x: Any, y: Any) -> _CudaPssrTensor:
            raw_x = x._t if isinstance(x, _CudaPssrTensor) else x
            raw_y = y._t if isinstance(y, _CudaPssrTensor) else y
            return _CudaPssrTensor(torch.where(cond._t, raw_x, raw_y), x.device if isinstance(x, _CudaPssrTensor) else cpu_dev)

    class _HostPssrLib:
        _qf_requires_device_ptrs = True

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = 89
            out_ptr._obj.vram_total_bytes = 6 * (1 << 30)
            out_ptr._obj.vram_free_bytes = 4 * (1 << 30)
            return qf_capi.QF_OK

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_xfm_unload_vram(self, _x: Any, _req: Any, _out: Any) -> int:
            return qf_capi.QF_OK

        def qf_vae_unload_vram(self, _v: Any, _req: Any, _out: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            sopts = json.loads(bp_ptr._obj.options_json.decode("utf-8"))
            records["bp_num_frames"].append(int(sopts["num_frames"]))
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, ep_ptr: Any) -> int:
            records["enc_flags"].append(int(ep_ptr._obj.flags))
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, dp_ptr: Any) -> int:
            records["dec_flags"].append(int(dp_ptr._obj.flags))
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, pp_ptr: Any) -> int:
            pp = pp_ptr._obj
            if int(pp.op_mode) == qf_capi.QF_VSR_POST_OP_LANCZOS4_RESIZE:
                records["l4_t_dims"].append(int(pp.dims_b[2]))
            elif int(pp.op_mode) == qf_capi.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE:
                records["blend_flags"].append(int(pp.flags))
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 128
            p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 64, 64
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)
        hlib = _HostPssrLib()
        (pipe,) = qf_pssr.QuantFuncPSSRLoader().load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            vram_budget_mb=5200,
            _folder_paths=fp,
            _lib=hlib,
        )
        pipe["_xfm_ctx"].device_id = 0
        pipe["_vae_ctx"].device_id = 0

        cond_12 = [[_CudaPssrTensor(torch.zeros((1, 8, 4096), dtype=torch.float32), cpu_dev), {}]]
        # 1) 12 frames -> f_pad=13 -> t_lat=4, chunked Lanczos4 [4,4,4,1], PIXELS_IS_HOST, OUTPUT_IS_HOST, num_frames=4
        win_12 = qf_pssr.plan_pssr_temporal_windows(12, 33, 16, temporal_scale=4)
        out_12 = qf_pssr._execute_native_pssr_pipeline(  # noqa: SLF001
            hlib,
            pssr_pipe=pipe,
            rgb=_CudaPssrTensor(torch.zeros((12, 64, 64, 3), dtype=torch.float32), cpu_dev),
            out_h=128,
            out_w=128,
            tile_size=128,
            tile_overlap=0,
            windows=win_12,
            nominal_times=(1000,),
            color_match="none",
            detail_restore=0.0,
            static_stabilize=0.0,
            conditioning=cond_12,
            torch_mod=_FakeCudaPssrTorch,
        )
        assert tuple(out_12.shape) == (12, 128, 128, 3)
        assert records["l4_t_dims"] == [4, 4, 4, 1]
        assert (records["enc_flags"][0] & qf_engine._QF_VAE_ENC_FLAG_PIXELS_IS_HOST) != 0
        assert (records["dec_flags"][0] & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0
        assert records["bp_num_frames"] == [4]
        assert records["empty_cache_calls"] >= 3

        # 2) Multi-window overlap blend under low_vram_mode sets HOST INPUT & OUTPUT flags
        records["blend_flags"].clear()
        win_21 = qf_pssr.plan_pssr_temporal_windows(21, 17, 8, temporal_scale=4)
        out_21 = qf_pssr._execute_native_pssr_pipeline(  # noqa: SLF001
            hlib,
            pssr_pipe=pipe,
            rgb=_CudaPssrTensor(torch.zeros((21, 64, 64, 3), dtype=torch.float32), cpu_dev),
            out_h=128,
            out_w=128,
            tile_size=128,
            tile_overlap=0,
            windows=win_21,
            nominal_times=(1000,),
            color_match="temporal_affine",
            detail_restore=0.0,
            static_stabilize=0.0,
            conditioning=cond_12,
            torch_mod=_FakeCudaPssrTorch,
        )
        assert tuple(out_21.shape) == (21, 128, 128, 3)
        host_both = qf_capi.QF_VSR_POST_FLAG_INPUT_IS_HOST | qf_capi.QF_VSR_POST_FLAG_OUTPUT_IS_HOST
        assert records["blend_flags"] and (records["blend_flags"][0] & host_both) == host_both

        # 3) High-VRAM threshold (> temporal_blend_gpu_max_bytes) also stages overlap blend on HOST
        records["blend_flags"].clear()
        small_lim = qf_pssr._pssr_limits()._replace(temporal_blend_gpu_max_bytes=1024)
        with (
            _mock.patch.object(qf_pssr, "_pssr_limits", return_value=small_lim),
            _mock.patch.object(
                hlib,
                "qf_device_query_caps",
                side_effect=lambda d, p: (
                    setattr(p._obj, "arch_code", 89),
                    setattr(p._obj, "vram_total_bytes", 24 * (1 << 30)),
                    qf_capi.QF_OK,
                )[2],
            ),
        ):
            (pipe_hi,) = qf_pssr.QuantFuncPSSRLoader().load(
                base_model="pssr_base_30l_bf16.safetensors",
                draft_model="pssr_draft_10l_bf16.safetensors",
                vae_name="Wan2.1_VAE.safetensors",
                vram_budget_mb=24576,
                _folder_paths=fp,
                _lib=hlib,
            )
            pipe_hi["_xfm_ctx"].device_id = 0
            pipe_hi["_vae_ctx"].device_id = 0
            qf_pssr._execute_native_pssr_pipeline(  # noqa: SLF001
                hlib,
                pssr_pipe=pipe_hi,
                rgb=_CudaPssrTensor(torch.zeros((21, 64, 64, 3), dtype=torch.float32), cpu_dev),
                out_h=128,
                out_w=128,
                tile_size=128,
                tile_overlap=0,
                windows=win_21,
                nominal_times=(1000,),
                color_match="temporal_affine",
                detail_restore=0.0,
                static_stabilize=0.0,
                conditioning=cond_12,
                torch_mod=_FakeCudaPssrTorch,
            )
            assert records["blend_flags"] and (records["blend_flags"][0] & host_both) == host_both
            pipe_hi["_vae_ctx"].vae = None
            pipe_hi["_xfm_ctx"].xfm = None

        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None


def test_pssr_native_multigpu_reconcile_entitlement_and_fail_closed() -> None:
    """Verify PSSR native (non-_runner) multi-GPU reconciliation, entitlement, conflict fail-closed, and shared helpers."""
    xfm_h, vae_h, sess_h = 0x8401, 0x8402, 0x8403

    class _NativeMgPssrLib:
        def __init__(self) -> None:
            self.authorized = True
            self.entitlement_checks: list[tuple[int, int]] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"multi-gpu license required" if not self.authorized else b""

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = xfm_h
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> None:
            return None

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, _ep: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, _dp: Any) -> int:
            return qf_capi.QF_OK

        def qf_enhance_vsr_postprocess(self, _pp: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_capi.QFUpscaleTilePlanParams:
            return qf_capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_capi.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if (int(p.flags) & qf_capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD) and int(p.world_size) >= 2:
                self.entitlement_checks.append((int(p.world_size), int(p.rank)))
                if not self.authorized:
                    return qf_capi.QF_ERR_AUTH
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 128
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 64, 64
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)

        # Shared-helper delegation sanity checks
        assert "pssr_base_30l_bf16.safetensors" in qf_pssr._list_model_choices(("diffusion_models",), folder_paths_mod=fp)
        assert qf_pssr._resolve_model_file("none", ("diffusion_models",), allow_sentinel="none", folder_paths_mod=fp) is None
        hdr = qf_pssr.sniff_safetensors_header_safe(files["base"])
        assert "patch_embedding.weight" in hdr
        rgb_t, alpha_t = qf_pssr._split_rgb_alpha(torch.zeros((1, 16, 16, 4)), torch)
        assert tuple(rgb_t.shape) == (1, 16, 16, 3) and tuple(alpha_t.shape) == (1, 16, 16, 1)

        mg_lib = _NativeMgPssrLib()
        loader = qf_pssr.QuantFuncPSSRLoader()
        upscaler = qf_pssr.QuantFuncPSSRUpscale()
        inp = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

        (pipe_1g,) = loader.load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            _folder_paths=fp,
            _lib=mg_lib,
        )
        (pipe_2g,) = loader.load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            parallel_config={"devices": [0, 1], "strategy": "auto"},
            _folder_paths=fp,
            _lib=mg_lib,
            _sm_probe=lambda _i: 89,
            _device_count_probe=lambda: 2,
        )
        try:
            with mock.patch.object(
                qf_engine, "enforce_multigpu_entitlement", wraps=qf_engine.enforce_multigpu_entitlement
            ) as spy_ent:
                # 1) 1-GPU free path -> zero entitlement call
                out_1g, _ = upscaler.upscale(
                    pipe_1g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    color_match="none",
                    tile_size=128,
                    tile_overlap=0,
                )
                assert tuple(out_1g.shape) == (1, 128, 128, 3)
                out_1g_match, _ = upscaler.upscale(
                    pipe_1g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    color_match="none",
                    tile_size=128,
                    tile_overlap=0,
                    parallel_config={"devices": [0], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert tuple(out_1g_match.shape) == (1, 128, 128, 3)
                assert spy_ent.call_count == 0
                assert mg_lib.entitlement_checks == []

                # 2) Conflict: 1-GPU pipe + multi-GPU override -> fail-closed ValueError referencing QuantFuncPSSRLoader
                _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_1g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                    match="QuantFuncPSSRLoader",
                )
                _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_1g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    parallel_config={"devices": [1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                    match="QuantFuncPSSRLoader",
                )

                # 3) Reject forbidden cfg_parallel strategy on upscale node
                _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    parallel_config={"devices": [0, 1], "strategy": "cfg_parallel"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )

                # 4) Positive: matching 2-GPU native execution invokes entitlement once and succeeds
                out_2g, _ = upscaler.upscale(
                    pipe_2g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    color_match="none",
                    tile_size=128,
                    tile_overlap=0,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert tuple(out_2g.shape) == (1, 128, 128, 3)
                assert spy_ent.call_count == 1
                assert mg_lib.entitlement_checks == [(2, 0)]

                # 5) Conflict: mismatched devices against loaded 2-GPU pipe & forbidden strategies -> ValueError
                _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    parallel_config={"devices": [1, 0], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                    match="QuantFuncPSSRLoader",
                )
                for bad_strat in ("stage_split", "ulysses_sp", "pipeline_split"):
                    msg_bad = _assert_raises(
                        ValueError,
                        upscaler.upscale,
                        pipe_2g,
                        inp,
                        mode="fast (base_only)",
                        scale=2.0,
                        static_stabilize=0.0,
                        parallel_config={"devices": [0, 1], "strategy": bad_strat},
                        _sm_probe=lambda _i: 89,
                        _device_count_probe=lambda: 2,
                        match="use 'auto'",
                    )
                    assert "'stage_split'" not in msg_bad and "'ulysses_sp'" not in msg_bad

                # 6) Unauthorized entitlement fails closed on native and _runner paths
                mg_lib.authorized = False
                _assert_raises(
                    RuntimeError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    color_match="none",
                    tile_size=128,
                    tile_overlap=0,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                _assert_raises(
                    RuntimeError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    mode="fast (base_only)",
                    scale=2.0,
                    static_stabilize=0.0,
                    color_match="none",
                    tile_size=128,
                    tile_overlap=0,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _runner=lambda **_kw: torch.zeros((1, 128, 128, 3)),
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
        finally:
            for p in (pipe_1g, pipe_2g):
                p["_vae_ctx"].vae = None
                p["_xfm_ctx"].xfm = None


def test_pssr_parallel_strategy_allowlist() -> None:
    """C13-P/N/M: PSSR accepts 'auto' (incl. 1-GPU (0, None)) and rejects forbidden strategies & pipeline_split."""
    loader = qf_pssr.QuantFuncPSSRLoader()
    upscaler = qf_pssr.QuantFuncPSSRUpscale()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_valid_pssr_dir(root)
        fp = _stub_folder_paths(root)
        prim_1g, pay_1g = qf_pssr._validate_pssr_parallel_config(  # noqa: SLF001
            {"devices": [0], "strategy": "auto"},
            sm_probe=lambda _i: 89,
            device_count_probe=lambda: 2,
        )
        assert prim_1g == 0 and pay_1g is None
        prim_2g, pay_2g = qf_pssr._validate_pssr_parallel_config(  # noqa: SLF001
            {"devices": [0, 1], "strategy": "auto"},
            sm_probe=lambda _i: 89,
            device_count_probe=lambda: 2,
        )
        assert prim_2g == 0 and isinstance(pay_2g, dict) and pay_2g["devices"] == [0, 1]

        for strat in ("cfg_parallel", "hybrid_cfg_sp", "ulysses_sp", "stage_split", "pipeline_split"):
            msg_2g = _assert_raises(
                ValueError,
                qf_pssr._validate_pssr_parallel_config,  # noqa: SLF001
                {"devices": [0, 1], "strategy": strat},
                role="transformer",
                sm_probe=lambda _i: 89,
                device_count_probe=lambda: 2,
            )
            assert "use 'auto'" in msg_2g
            assert "'stage_split'" not in msg_2g and "'ulysses_sp'" not in msg_2g
            _assert_raises(
                ValueError,
                loader.load,
                base_model="pssr_base_30l_bf16.safetensors",
                draft_model="pssr_draft_10l_bf16.safetensors",
                vae_name="Wan2.1_VAE.safetensors",
                parallel_config={"devices": [0, 1], "strategy": strat},
                _folder_paths=fp,
                _runner=lambda **_kw: None,
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
            )

        for single_role in ("transformer", "vae"):
            msg_1g_ps = _assert_raises(
                ValueError,
                qf_pssr._validate_pssr_parallel_config,  # noqa: SLF001
                {"devices": [0], "strategy": "pipeline_split"},
                role=single_role,
                sm_probe=lambda _i: 89,
                device_count_probe=lambda: 2,
            )
            assert "use 'auto'" in msg_1g_ps
            msg_2g_vae = _assert_raises(
                ValueError,
                qf_pssr._validate_pssr_parallel_config,  # noqa: SLF001
                {"devices": [0, 1], "strategy": "pipeline_split"},
                role=single_role,
                sm_probe=lambda _i: 89,
                device_count_probe=lambda: 2,
            )
            assert "use 'auto'" in msg_2g_vae

        (pipe_2g,) = loader.load(
            base_model="pssr_base_30l_bf16.safetensors",
            draft_model="pssr_draft_10l_bf16.safetensors",
            vae_name="Wan2.1_VAE.safetensors",
            parallel_config={"devices": [0, 1], "strategy": "auto"},
            _folder_paths=fp,
            _runner=lambda **_kw: None,
            _sm_probe=lambda _i: 89,
            _device_count_probe=lambda: 2,
        )
        inp = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        for strat in ("cfg_parallel", "hybrid_cfg_sp", "ulysses_sp", "stage_split", "pipeline_split"):
            msg_up = _assert_raises(
                ValueError,
                upscaler.upscale,
                pipe_2g,
                inp,
                parallel_config={"devices": [0, 1], "strategy": strat},
                _runner=lambda **_kw: torch.zeros((1, 128, 128, 3)),
                _sm_probe=lambda _i: 89,
                _device_count_probe=lambda: 2,
            )
            assert "use 'auto'" in msg_up
            assert "'stage_split'" not in msg_up and "'ulysses_sp'" not in msg_up


def test_mutation_m_c13_pipeline_split_and_forbidden_guard() -> None:
    """M-C13: disabling forbidden strategy guards in qf_pssr.py lets 'pipeline_split' slip past validation."""
    src_path = PLUGIN_ROOT / "qf_internal" / "vsr" / "pssr.py"
    src = src_path.read_text(encoding="utf-8")
    t1 = "if raw_strat in _PSSR_FORBIDDEN_PARALLEL_STRATEGIES:"
    t2 = "if norm_strat in _PSSR_FORBIDDEN_PARALLEL_STRATEGIES:"
    assert src.count(t1) == 1 and src.count(t2) == 1
    mutated = src.replace(t1, "if False:", 1).replace(t2, "if False:", 1)
    ns: dict[str, Any] = {"__file__": str(src_path), "__package__": "qf_internal.vsr"}
    exec(compile(mutated, str(src_path), "exec"), ns)  # noqa: S102
    mut_fn = ns["_validate_pssr_parallel_config"]
    _assert_raises(
        AssertionError,
        lambda: _assert_raises(
            ValueError,
            mut_fn,
            {"devices": [0, 1], "strategy": "pipeline_split"},
            role="transformer",
            sm_probe=lambda _i: 89,
            device_count_probe=lambda: 2,
        ),
    )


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
