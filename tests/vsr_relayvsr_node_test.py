"""Pure-CPU unit tests for QuantFunc RelayVSR (x2 / x4) ComfyUI nodes."""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import qf_capi  # noqa: E402
import qf_engine  # noqa: E402
import qf_vsr_common  # noqa: E402
import qf_vsr_relayvsr  # noqa: E402


def _write_safetensors(path: str, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + 4]}
        offset += 4
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b"\x00" * offset)


def _stub_folder_paths(root: str) -> Any:
    return SimpleNamespace(
        get_folder_paths=lambda folder: [root],
        get_full_path=lambda folder, name: os.path.join(root, name),
        get_filename_list=lambda folder: sorted(os.listdir(root)) if os.path.isdir(root) else [],
    )


def _assert_raises(exc_type: type[BaseException], fn: Any, *args: Any, **kwargs: Any) -> str:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return str(exc)
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_relayvsr_scale_validation_and_header_crosscheck() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        x4_dit = os.path.join(tmp, "relayvsr_x4.safetensors")
        x2_dit = os.path.join(tmp, "relayvsr_x2.safetensors")
        ambig_x4 = os.path.join(tmp, "relayvsr_model.safetensors")
        vae = os.path.join(tmp, "relayvsr_flash_vae.safetensors")
        _write_safetensors(
            x4_dit,
            {
                "lq_proj_in.conv1.weight": ("BF16", [1536, 768, 1, 1]),
                "positive_conditioning": ("BF16", [1, 8, 64]),
                "patch_embedding.weight": ("BF16", [1536, 48]),
            },
        )
        _write_safetensors(
            x2_dit,
            {
                "lq_proj_in.conv1.weight": ("BF16", [1536, 192, 1, 1]),
                "positive_conditioning": ("BF16", [1, 8, 64]),
                "patch_embedding.weight": ("BF16", [1536, 48]),
            },
        )
        _write_safetensors(
            ambig_x4,
            {
                "lq_proj_in.conv1.weight": ("BF16", [1536, 768, 1, 1]),
                "positive_conditioning": ("BF16", [1, 8, 64]),
            },
        )
        _write_safetensors(vae, {"decoder.conv_out.weight": ("BF16", [3, 48, 3, 3, 3])})
        fp = _stub_folder_paths(tmp)

        qfmp = qf_vsr_common.get_qfmp_module()
        tok = qfmp.LOADER_API_KEY.set("qf_relay_test_key")
        try:
            loader = qf_vsr_relayvsr.QuantFuncRelayVSRLoader()
            for cls in (qf_vsr_relayvsr.QuantFuncRelayVSRLoader, qf_vsr_relayvsr.QuantFuncRelayVSRUpscale):
                opt = cls.INPUT_TYPES()["optional"]
                assert opt["parallel_config"][0] == "QF_PARALLEL_CONFIG"

            (pipe_x4,) = loader.load(
                "relayvsr_x4.safetensors",
                "relayvsr_flash_vae.safetensors",
                upscale_factor="4",
                parallel_config={"devices": [0, 1], "strategy": "auto"},
                _folder_paths=fp,
                _runner=lambda **_kw: None,
                _sm_probe=lambda _idx: 89,
                _device_count_probe=lambda: 2,
            )
            assert pipe_x4["upscale_factor"] == 4
            assert pipe_x4["api_key_present"] is True
            assert "qf_relay_test_key" not in repr(pipe_x4)
            assert set(pipe_x4["create_config"].keys()) <= qf_engine.CREATE_CONFIG_ALLOWLIST
            assert pipe_x4["node_metadata"]["keyframe_stride"] == 15

            (pipe_x2,) = loader.load(
                "relayvsr_x2.safetensors",
                "relayvsr_flash_vae.safetensors",
                upscale_factor="2",
                _folder_paths=fp,
                _runner=lambda **_kw: None,
            )
            assert pipe_x2["upscale_factor"] == 2

            # Mutation: filename mismatch
            _assert_raises(
                ValueError,
                loader.load,
                "relayvsr_x4.safetensors",
                "relayvsr_flash_vae.safetensors",
                upscale_factor="2",
                _folder_paths=fp,
            )
            # Mutation: header in_channels=768 mismatch with upscale_factor=2 without x4 in name
            msg_hdr = _assert_raises(
                ValueError,
                loader.load,
                "relayvsr_model.safetensors",
                "relayvsr_flash_vae.safetensors",
                upscale_factor="2",
                _folder_paths=fp,
            )
            assert "768" in msg_hdr
            # Unsupported scale factor 3
            _assert_raises(
                ValueError,
                loader.load,
                "relayvsr_model.safetensors",
                "relayvsr_flash_vae.safetensors",
                upscale_factor="3",
                _folder_paths=fp,
            )
        finally:
            qfmp.LOADER_API_KEY.reset(tok)


def test_relayvsr_keyframes_x2_x4_detail_audio_and_mutations() -> None:
    assert qf_vsr_common.relayvsr_keyframes(1) == [0]
    assert qf_vsr_common.relayvsr_keyframes(16) == [0, 15]
    assert qf_vsr_common.relayvsr_keyframes(35) == [0, 15, 30, 34]

    with tempfile.TemporaryDirectory() as tmp:
        x2_dit = os.path.join(tmp, "relayvsr_x2.safetensors")
        x4_dit = os.path.join(tmp, "relayvsr_x4.safetensors")
        vae = os.path.join(tmp, "relayvsr_flash_vae.safetensors")
        _write_safetensors(x2_dit, {})
        _write_safetensors(x4_dit, {})
        _write_safetensors(vae, {})
        fp = _stub_folder_paths(tmp)

        captured: list[dict[str, Any]] = []

        def _mock_runner(**kwargs: Any) -> torch.Tensor:
            captured.append(kwargs)
            frames = kwargs["frames"]
            nchw = frames.permute(0, 3, 1, 2).float()
            up = torch.nn.functional.interpolate(
                nchw, size=(kwargs["out_h"], kwargs["out_w"]), mode="bilinear", align_corners=False
            )
            return up.permute(0, 2, 3, 1).to(dtype=frames.dtype)

        loader = qf_vsr_relayvsr.QuantFuncRelayVSRLoader()
        upscaler = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale()

        # x2 test with non-16-aligned input dims (20x28 -> output exact 40x56) and RGBA
        (pipe_x2,) = loader.load("relayvsr_x2.safetensors", "relayvsr_flash_vae.safetensors", upscale_factor=2, _folder_paths=fp, _runner=_mock_runner)
        audio_obj = {"waveform": torch.ones((1, 2, 4000)), "sample_rate": 32000}
        out_x2, out_aud2 = upscaler.upscale(
            pipe_x2,
            torch.rand((16, 20, 28, 4), dtype=torch.float32),
            detail=1.25,
            color_correction="lab",
            fidelity_blend=0.75,
            tile_size=128,
            tile_overlap=16,
            audio=audio_obj,
        )
        assert tuple(out_x2.shape) == (16, 40, 56, 4)
        assert out_aud2 is audio_obj
        assert captured[0]["keyframes"] == [0, 15]
        assert captured[0]["detail"] == 1.25

        # x4 test with tile split + default shipped preset (detail=1.4, color_correction="wavelet")
        captured.clear()
        (pipe_x4,) = loader.load("relayvsr_x4.safetensors", "relayvsr_flash_vae.safetensors", upscale_factor=4, _folder_paths=fp, _runner=_mock_runner)
        out_x4, _ = upscaler.upscale(
            pipe_x4,
            torch.rand((4, 32, 32, 3), dtype=torch.float32),
            detail=2.0,
            color_correction="none",
            tile_size=64,
            tile_overlap=16,
        )
        assert tuple(out_x4.shape) == (4, 128, 128, 3)
        assert len(captured) >= 4
        captured.clear()
        cc_calls = []
        orig_cc = qf_vsr_common.apply_vsr_color_fix_streaming

        def _spy_cc(*a, **kw):
            cc_calls.append(kw.get("mode"))
            return orig_cc(*a, **kw)

        def _shifted_runner(**kw):
            captured.append(kw)
            up = _mock_runner(**kw)
            return (up - 0.25).clamp(0.0, 1.0)

        (pipe_cc,) = loader.load("relayvsr_x4.safetensors", "relayvsr_flash_vae.safetensors", upscale_factor=4, _folder_paths=fp, _runner=_shifted_runner)
        src_cc_img = torch.zeros((4, 32, 32, 3), dtype=torch.float32)
        src_cc_img[..., 0] = 0.9
        src_cc_img[..., 1] = 0.5
        src_cc_img[..., 2] = 0.3
        out_none, _ = upscaler.upscale(
            pipe_cc,
            src_cc_img,
            detail=1.4,
            color_correction="none",
            tile_size=64,
            tile_overlap=16,
        )
        captured.clear()
        with mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", side_effect=_spy_cc):
            out_preset, _ = upscaler.upscale(
                pipe_cc,
                src_cc_img,
                detail=1.4,
                color_correction="wavelet",
                tile_size=64,
                tile_overlap=16,
            )
        assert tuple(out_preset.shape) == (4, 128, 128, 3)
        assert captured[0]["detail"] == 1.4
        assert cc_calls == ["wavelet"], cc_calls
        assert float((out_preset - out_none).abs().max().item()) > 1e-3, "wavelet color_correction must modify shifted output"

        # Invalid detail & negative audio frame mismatch mutation arm
        _assert_raises(ValueError, upscaler.upscale, pipe_x4, torch.rand((2, 16, 16, 3)), detail=2.1)
        _assert_raises(ValueError, upscaler.upscale, pipe_x4, torch.rand((2, 16, 16, 3)), detail=-0.1)
        _assert_raises(ValueError, upscaler.upscale, {"family": "seedvr2"}, torch.rand((2, 16, 16, 3)))
        msg_aud = _assert_raises(
            ValueError,
            qf_vsr_common.passthrough_vsr_audio,
            audio_obj,
            expected_frames=16,
            actual_frames=15,
        )
        assert "frame-count mismatch" in msg_aud


def test_relayvsr_native_capi_non_runner_e2e_and_fail_closed() -> None:
    calls = {"sess": 0, "step": 0, "dec": 0, "end": 0}
    xfm_h, vae_h, sess_h = 0x5101, 0x5102, 0x5103

    class _MockRelayLib:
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
            assert vcfg["vae_arch"] == "relayvsr_flash"
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            calls["sess"] += 1
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, s: Any) -> int:
            assert int(getattr(s, "value", s)) == sess_h
            calls["end"] += 1
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, sess: Any, p_ptr: Any) -> int:
            assert int(getattr(sess, "value", sess)) == sess_h and int(getattr(sess, "value", sess)) != xfm_h
            sp = p_ptr._obj
            expected_k = calls["expected_k"]
            expected_hw = calls["expected_lat_hw"]
            assert tuple(sp.base.dims) == (1, 48, expected_k, expected_hw, expected_hw)
            assert tuple(sp.cond_dims) == (1, 3, expected_k, 16, 16)
            assert sp.vsr_flags & qf_capi.QF_VSR_STEP_FLAG_COND_IS_HOST
            calls["step"] += 1
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, vae: Any, p_ptr: Any) -> int:
            assert int(getattr(vae, "value", vae)) == vae_h
            dp = p_ptr._obj
            expected_k = calls["expected_k"]
            expected_f = calls["expected_f"]
            expected_hw = calls["expected_lat_hw"]
            assert tuple(dp.base.dims) == (1, 48, expected_k, expected_hw, expected_hw)
            assert tuple(dp.cond_dims) == (1, expected_f, 16, 16, 3)
            calls["dec"] += 1
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 64
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 16, 16
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    calls["expected_k"] = 2
    calls["expected_f"] = 2
    calls["expected_lat_hw"] = 4
    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "relayvsr_x4.safetensors")
        vae = os.path.join(tmp, "relayvsr_flash_vae.safetensors")
        _write_safetensors(dit, {})
        _write_safetensors(vae, {})
        mock_lib = _MockRelayLib()
        (pipe,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            _folder_paths=_stub_folder_paths(tmp),
            _lib=mock_lib,
        )
        out_img, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
            pipe,
            torch.zeros((2, 16, 16, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=64,
            tile_overlap=16,
        )
        assert tuple(out_img.shape) == (2, 64, 64, 3)
        assert calls["sess"] == 1 and calls["step"] == 1 and calls["dec"] == 1 and calls["end"] == 1

        # Multi-keyframe (F=17 -> K=3) and 2x scale stride=16 -> ((16+15)//16)*2 = 2
        calls["expected_k"] = 3
        calls["expected_f"] = 17
        calls["expected_lat_hw"] = 2
        res_x2 = qf_vsr_common.execute_native_vsr_step(
            mock_lib,
            xfm_ctx=pipe["_xfm_ctx"],
            vae_ctx=pipe["_vae_ctx"],
            tile_rgb=torch.zeros((17, 16, 16, 3), dtype=torch.float32),
            out_h=32,
            out_w=32,
            sigma=1.0,
            seed=1,
            arch="relayvsr",
            upscale_factor=2,
            torch_mod=torch,
        )
        assert tuple(res_x2.shape) == (17, 32, 32, 3)
        assert calls["step"] == 2 and calls["dec"] == 2

        mock_lib._qf_requires_device_ptrs = True
        try:
            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                _assert_raises(
                    RuntimeError,
                    qf_vsr_common.execute_native_vsr_step,
                    mock_lib,
                    xfm_ctx=pipe["_xfm_ctx"],
                    vae_ctx=pipe["_vae_ctx"],
                    tile_rgb=torch.zeros((2, 16, 16, 3), dtype=torch.float32),
                    out_h=64,
                    out_w=64,
                    sigma=1.0,
                    seed=1,
                    arch="relayvsr",
                    upscale_factor=4,
                    torch_mod=torch,
                )
        finally:
            mock_lib._qf_requires_device_ptrs = False

        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None

        orig_try = qf_vsr_common.try_resolve_native_lib
        qf_vsr_common.try_resolve_native_lib = lambda lib=None: None  # type: ignore[assignment]
        try:
            _assert_raises(
                RuntimeError,
                qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load,
                "relayvsr_x4.safetensors",
                "relayvsr_flash_vae.safetensors",
                _folder_paths=_stub_folder_paths(tmp),
            )
        finally:
            qf_vsr_common.try_resolve_native_lib = orig_try  # type: ignore[assignment]


def test_relayvsr_compute_dtype_sm89_sm75_and_last_error() -> None:
    """RelayVSR uses BF16 (SM89) or FP16 (SM75) on native C-API, returns float32, and propagates qf_last_error."""
    xfm_h, vae_h, sess_h = 0x5511, 0x6611, 0x7711

    class _DTypeRelayLib:
        def __init__(self, arch_code: int, *, fail_dec: bool = False, err: bytes = b"") -> None:
            self.arch_code = arch_code
            self.fail_dec = fail_dec
            self.err = err
            self.step_dts: list[tuple[int, int, int]] = []
            self.dec_dts: list[tuple[int, int, int]] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return self.err

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = int(self.arch_code)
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

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, p_ptr: Any) -> int:
            sp = p_ptr._obj
            self.step_dts.append((int(sp.base.dtype), int(sp.cond_dtype), int(sp.base.context_dtype)))
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, p_ptr: Any) -> int:
            dp = p_ptr._obj
            self.dec_dts.append((int(dp.base.latent_dtype), int(dp.base.out_dtype), int(dp.cond_dtype)))
            return qf_capi.QF_ERR_INVALID_ARG if self.fail_dec else qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 64
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 16, 16
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "relayvsr_x4.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "relayvsr_flash_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)
        for arch_code, exp_dt in ((89, qf_capi.QF_DTYPE_BF16), (75, qf_capi.QF_DTYPE_FP16)):
            lib = _DTypeRelayLib(arch_code)
            (pipe,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
                "relayvsr_x4.safetensors",
                "relayvsr_flash_vae.safetensors",
                upscale_factor="4",
                _folder_paths=fp,
                _lib=lib,
            )
            out_img, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
                pipe,
                torch.zeros((2, 16, 16, 3), dtype=torch.float32),
                color_correction="none",
                tile_size=64,
                tile_overlap=16,
            )
            assert out_img.dtype == torch.float32
            assert lib.step_dts == [(exp_dt, exp_dt, exp_dt)]
            assert lib.dec_dts == [(exp_dt, exp_dt, exp_dt)]
            pipe["_vae_ctx"].vae = None
            pipe["_xfm_ctx"].xfm = None

        lib_err = _DTypeRelayLib(89, fail_dec=True, err=b"QF:RELAY_DECODE_DIAG: cond mismatch")
        (pipe_err,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            _folder_paths=fp,
            _lib=lib_err,
        )
        msg = _assert_raises(
            RuntimeError,
            qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale,
            pipe_err,
            torch.zeros((2, 16, 16, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=64,
            tile_overlap=16,
        )
        assert "RELAY_DECODE_DIAG" in msg
        pipe_err["_vae_ctx"].vae = None
        pipe_err["_xfm_ctx"].xfm = None


def test_relayvsr_cond_range_seeded_euler_and_producer_stream() -> None:
    """RelayVSR step_cond is [-1, 1], dec_cond stays [0, 1], latent uses seeded Gaussian + Euler, and producer_stream is forwarded."""
    xfm_h, vae_h, sess_h = 0x5601, 0x5602, 0x5603

    def _read_bf16_buf(ptr: int, shape: tuple[int, ...]) -> torch.Tensor:
        numel = 1
        for d in shape:
            numel *= int(d)
        raw = (ctypes.c_uint16 * numel).from_address(int(ptr))
        u16 = torch.tensor([int(raw[i]) for i in range(numel)], dtype=torch.int32)
        u32 = (u16 << 16).numpy().view("float32")
        return torch.from_numpy(u32.copy()).reshape(shape)

    class _EulerRelayLib:
        def __init__(self, v_pred_f: float = 0.25) -> None:
            self.v_pred_f = float(v_pred_f)
            self.step_conds: list[torch.Tensor] = []
            self.dec_conds: list[torch.Tensor] = []
            self.xt_bufs: list[torch.Tensor] = []
            self.dec_lats: list[torch.Tensor] = []
            self.streams: list[int] = []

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

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            self.streams.append(int(bp_ptr._obj.producer_stream))
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, p_ptr: Any) -> int:
            sp = p_ptr._obj
            self.streams.append(int(sp.base.producer_stream))
            self.step_conds.append(_read_bf16_buf(sp.cond_tensor, tuple(int(d) for d in sp.cond_dims)))
            shape = tuple(int(d) for d in sp.base.dims)
            self.xt_bufs.append(_read_bf16_buf(sp.base.latent_in, shape))
            u32 = struct.unpack("<I", struct.pack("<f", self.v_pred_f))[0]
            bf16_bits = (u32 >> 16) & 0xFFFF
            numel = sp.base.velocity_out_capacity // 2
            vel = (ctypes.c_uint16 * numel).from_address(int(sp.base.velocity_out))
            for i in range(numel):
                vel[i] = bf16_bits
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, p_ptr: Any) -> int:
            dp = p_ptr._obj
            self.streams.append(int(dp.base.producer_stream))
            self.dec_lats.append(_read_bf16_buf(dp.base.latent_in, tuple(int(d) for d in dp.base.dims)))
            self.dec_conds.append(_read_bf16_buf(dp.cond_pixels, tuple(int(d) for d in dp.cond_dims)))
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 64
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 16, 16
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "relayvsr_x4.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "relayvsr_flash_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)
        lib = _EulerRelayLib(v_pred_f=0.25)
        (pipe,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            _folder_paths=fp,
            _lib=lib,
        )
        tile_rgb = torch.empty((2, 16, 16, 3), dtype=torch.float32)
        tile_rgb[..., 0] = 0.0
        tile_rgb[..., 1] = 0.5
        tile_rgb[..., 2] = 1.0

        for seed in (42, 42, 43):
            qf_vsr_common.execute_native_vsr_step(
                lib,
                xfm_ctx=pipe["_xfm_ctx"],
                vae_ctx=pipe["_vae_ctx"],
                tile_rgb=tile_rgb,
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=seed,
                arch="relayvsr",
                upscale_factor=4,
                torch_mod=torch,
            )

        sc = lib.step_conds[0]
        assert abs(float(sc[0, 0].mean().item()) - (-1.0)) < 1e-2
        assert abs(float(sc[0, 1].mean().item()) - 0.0) < 1e-2
        assert abs(float(sc[0, 2].mean().item()) - 1.0) < 1e-2
        dc = lib.dec_conds[0]
        assert abs(float(dc[..., 0].mean().item()) - 0.0) < 1e-2
        assert abs(float(dc[..., 1].mean().item()) - 0.5) < 1e-2
        assert abs(float(dc[..., 2].mean().item()) - 1.0) < 1e-2

        assert float(lib.xt_bufs[0].abs().max().item()) > 0.5
        assert torch.equal(lib.xt_bufs[0], lib.xt_bufs[1])
        assert not torch.equal(lib.xt_bufs[0], lib.xt_bufs[2])

        expected_dec = (lib.xt_bufs[0].float() - 1.0 * 0.25).to(torch.bfloat16).float()
        assert torch.allclose(lib.dec_lats[0], expected_dec, atol=2e-2)
        assert lib.streams == [0] * len(lib.streams)

        # Verify CUDA producer_stream passthrough in _decode_vsr_latent via lightweight mock device
        class _FakeCudaTorch:
            class cuda:
                @staticmethod
                def current_stream(_dev: Any) -> Any:
                    return SimpleNamespace(cuda_stream=0xCAFEBABE)

        class _HostBufOnFakeCuda:
            def __init__(self, t: torch.Tensor) -> None:
                self._t = t
                self.shape = t.shape
                self.device = SimpleNamespace(type="cuda", index=0)

            def data_ptr(self) -> int:
                return int(self._t.data_ptr())

            def numel(self) -> int:
                return int(self._t.numel())

            def element_size(self) -> int:
                return int(self._t.element_size())

        fake_lat = _HostBufOnFakeCuda(torch.zeros((1, 48, 2, 4, 4), dtype=torch.bfloat16))
        fake_out = _HostBufOnFakeCuda(torch.zeros((1, 2, 64, 64, 3), dtype=torch.bfloat16))
        fake_cond = _HostBufOnFakeCuda(torch.zeros((1, 2, 16, 16, 3), dtype=torch.bfloat16))
        lib.streams.clear()
        qf_vsr_common._decode_vsr_latent(  # noqa: SLF001
            lib,
            arch="relayvsr",
            vae_arch="relayvsr_flash",
            vae_ctx=pipe["_vae_ctx"],
            velocity_buf=fake_lat,
            out_rgb=fake_out,
            dec_cond=fake_cond,
            c_lat=48,
            t_lat=2,
            h_lat=4,
            w_lat=4,
            qf_dtype=qf_capi.QF_DTYPE_BF16,
            tile_index=0,
            detail=1.0,
            reset_cache=True,
            dec_bytes=b"",
            step_device=SimpleNamespace(type="cuda", index=0),
            torch_mod=_FakeCudaTorch,
        )
        assert lib.streams == [0xCAFEBABE]

        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None


def test_relayvsr_session_hoisting_corner_tiles_and_6gb_release() -> None:
    """T33: RelayVSR hoists session across 4 tiles incl. smaller corner tiles; 6 GB releases workspace via unload(0)."""
    xfm_h, vae_h, sess_h = 0x5701, 0x5702, 0x5703

    class _HoistRelayLib:
        def __init__(self, *, fail_step_at: int | None = None) -> None:
            self.fail_step_at = fail_step_at
            self.events: list[Any] = []
            self.bp_wh: list[tuple[int, int]] = []
            self.bp_opts: list[dict[str, Any]] = []
            self.sess_begin = 0
            self.sess_end = 0
            self.step_count = 0
            self.dec_count = 0
            self.vae_unloads: list[int] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"injected RelayVSR step failure"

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
            self.vae_unloads.append(req_val)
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
            self.sess_begin += 1
            self.bp_wh.append((int(bp.width), int(bp.height)))
            self.bp_opts.append(json.loads(bp.options_json.decode("utf-8")) if bp.options_json else {})
            self.events.append("session_begin")
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.sess_end += 1
            self.events.append("session_end")
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, _sp: Any) -> int:
            self.step_count += 1
            self.events.append("step_vsr")
            if self.fail_step_at is not None and self.step_count == self.fail_step_at:
                return qf_capi.QF_ERR_BACKEND
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            self.dec_count += 1
            self.events.append("decode_cond")
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            # 4 tiles covering 96x96 (input 24x24 * 4 = 96x96) with smaller corner tiles: 64x64, 32x64, 64x32, 32x32
            specs = [
                (0, 0, 64, 64, 0, 0, 16, 16, 0),
                (64, 0, 96, 64, 16, 0, 24, 16, 1),
                (0, 64, 64, 96, 0, 16, 16, 24, 2),
                (64, 64, 96, 96, 16, 16, 24, 24, 3),
            ]
            p = p_ptr._obj
            p.out_num_tiles[0] = len(specs)
            p.out_eff_tile_h[0] = 64
            p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= len(specs):
                for idx, (ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1, tid) in enumerate(specs):
                    r = p.out_tiles[idx]
                    r.in_x0, r.in_y0, r.in_x1, r.in_y1 = ix0, iy0, ix1, iy1
                    r.out_x0, r.out_y0, r.out_x1, r.out_y1 = ox0, oy0, ox1, oy1
                    r.tile_index = tid
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "relayvsr_x4.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "relayvsr_flash_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)

        # Arm 1: 4 tiles incl. corner smaller tiles in 16 GiB -> session_begin == 1, session_end == 1
        rlib = _HoistRelayLib()
        (pipe_hi,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=rlib,
        )
        out_hi, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
            pipe_hi,
            torch.zeros((2, 24, 24, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=64,
            tile_overlap=0,
        )
        assert tuple(out_hi.shape) == (2, 96, 96, 3)
        assert rlib.sess_begin == 1 and rlib.sess_end == 1 and rlib.step_count == 4 and rlib.dec_count == 4
        assert rlib.bp_wh == [(64, 64)]
        assert "vsr_tile_index" not in rlib.bp_opts[0] and "vsr_lcsa" not in rlib.bp_opts[0]
        assert rlib.vae_unloads == []

        # Arm 2: 6 GB (5200 MiB) -> 2-phase low-VRAM: 1 session for all 4 DiT tiles -> single xfm_unload -> 4 decode_cond
        rlib_6g = _HoistRelayLib()
        (pipe_6g,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            vram_budget_mb=5200,
            _folder_paths=fp,
            _lib=rlib_6g,
        )
        out_6g, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
            pipe_6g,
            torch.zeros((2, 24, 24, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=64,
            tile_overlap=0,
        )
        assert tuple(out_6g.shape) == (2, 96, 96, 3)
        assert rlib_6g.vae_unloads == []
        assert rlib_6g.events == [
            "session_begin",
            "step_vsr",
            "step_vsr",
            "step_vsr",
            "step_vsr",
            "session_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "decode_cond",
            "decode_cond",
            "decode_cond",
            "decode_cond",
        ]

        # Arm 3: Exception mid-tiling closes hoisted session cleanly without leaks
        rlib_err = _HoistRelayLib(fail_step_at=2)
        (pipe_err,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=rlib_err,
        )
        _assert_raises(
            RuntimeError,
            qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale,
            pipe_err,
            torch.zeros((2, 24, 24, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=64,
            tile_overlap=0,
        )
        assert rlib_err.sess_begin == 1 and rlib_err.sess_end == 1

        for p in (pipe_hi, pipe_6g, pipe_err):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_relayvsr_auto_vram_6gb_and_heterog_multigpu_budget() -> None:
    """Auto VRAM budget (vram_budget_mb=0, tile_size=0) clamps 6 GB before plan_vsr_tiles and respects GPU 1 in heterog multi-GPU."""
    xfm_h, vae_h, sess_h = 0x5801, 0x5802, 0x5803
    six_gib = 6 * 1024 * 1024 * 1024
    big_gib = 24 * 1024 * 1024 * 1024
    sixteen_gib = 16 * 1024 * 1024 * 1024

    class _AutoBudgetRelayLib:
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
            req_val = int(getattr(bytes_requested, "value", bytes_requested))
            self.xfm_unloads.append(req_val)
            self.events.append(("xfm_unload", req_val))
            if out_freed is not None:
                out_freed._obj.value = 64 * 1024 * 1024
            return qf_capi.QF_OK

        def qf_vae_unload_vram(self, _v: Any, bytes_requested: Any, _out_freed: Any) -> int:
            self.vae_unloads.append(int(getattr(bytes_requested, "value", bytes_requested)))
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
            self.events.append("session_begin")
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.events.append("session_end")
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, _sp: Any) -> int:
            self.events.append("step_vsr")
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            self.events.append("decode_cond")
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            self.planned_budgets.append(int(p.vram_budget_bytes))
            specs = [
                (0, 0, 64, 64, 0, 0, 16, 16, 0),
                (64, 0, 128, 64, 16, 0, 32, 16, 1),
            ]
            p.out_num_tiles[0] = len(specs)
            p.out_eff_tile_h[0] = 64
            p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= len(specs):
                for idx, (ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1, tid) in enumerate(specs):
                    r = p.out_tiles[idx]
                    r.in_x0, r.in_y0, r.in_x1, r.in_y1 = ix0, iy0, ix1, iy1
                    r.out_x0, r.out_y0, r.out_x1, r.out_y1 = ox0, oy0, ox1, oy1
                    r.tile_index = tid
            return qf_capi.QF_OK

    alloc_devs: list[str] = []

    class _AllocTensor:
        def __init__(self, t: torch.Tensor, dev: Any) -> None:
            self._t = t
            self.shape = t.shape
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.device = dev

        def __getitem__(self, idx: Any) -> "_AllocTensor":
            return _AllocTensor(self._t[idx], self.device)

        def __setitem__(self, idx: Any, val: Any) -> None:
            self._t[idx] = val._t if isinstance(val, _AllocTensor) else val

        def __add__(self, other: Any) -> "_AllocTensor":
            o = other._t if isinstance(other, _AllocTensor) else other
            return _AllocTensor(self._t + o, self.device)

        def __mul__(self, other: Any) -> "_AllocTensor":
            o = other._t if isinstance(other, _AllocTensor) else other
            return _AllocTensor(self._t * o, self.device)

        def __truediv__(self, other: Any) -> "_AllocTensor":
            o = other._t if isinstance(other, _AllocTensor) else other
            return _AllocTensor(self._t / o, self.device)

        def float(self) -> "_AllocTensor":
            return _AllocTensor(self._t.float(), self.device)

        def contiguous(self) -> "_AllocTensor":
            return _AllocTensor(self._t.contiguous(), self.device)

        def view(self, *s: int) -> "_AllocTensor":
            return _AllocTensor(self._t.view(*s), self.device)

        def clamp(self, *a: Any, **kw: Any) -> "_AllocTensor":
            return _AllocTensor(self._t.clamp(*a, **kw), self.device)

        def to(self, *a: Any, **kw: Any) -> "_AllocTensor":
            dev = kw.get("device", a[0] if a else self.device)
            return _AllocTensor(self._t, dev)

    class _AllocTorchShim:
        float32 = torch.float32

        @staticmethod
        def device(kind: str, idx: int | None = None) -> Any:
            return SimpleNamespace(type=kind, index=idx)

        @staticmethod
        def zeros(shape: tuple[int, ...], device: Any = None, dtype: Any = None) -> _AllocTensor:
            alloc_devs.append(str(getattr(device, "type", "cpu")))
            return _AllocTensor(
                torch.zeros(shape, dtype=dtype or torch.float32),
                device or SimpleNamespace(type="cpu", index=None),
            )

        @staticmethod
        def ones(shape: Any, device: Any = None, dtype: Any = None) -> _AllocTensor:
            return _AllocTensor(
                torch.ones(shape, dtype=dtype or torch.float32),
                device or SimpleNamespace(type="cpu", index=None),
            )

        @staticmethod
        def arange(*a: Any, device: Any = None, dtype: Any = None) -> _AllocTensor:
            return _AllocTensor(
                torch.arange(*a, dtype=dtype or torch.float32),
                device or SimpleNamespace(type="cpu", index=None),
            )

        @staticmethod
        def minimum(a: _AllocTensor, b: _AllocTensor) -> _AllocTensor:
            return _AllocTensor(torch.minimum(a._t, b._t), a.device)

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "relayvsr_x4.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "relayvsr_flash_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)

        # Arm 1: 6 GB GPU with vram_budget_mb=0 + tile_size=0 -> plan_vsr_tiles sees <= 6 GiB (never 16 GiB), low_vram=True, unload(0), CPU accum
        lib_6g = _AutoBudgetRelayLib({0: six_gib})
        (pipe_6g,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            vram_budget_mb=0,
            _folder_paths=fp,
            _lib=lib_6g,
        )
        out_6g, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
            pipe_6g,
            torch.zeros((2, 16, 32, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=0,
            tile_overlap=0,
        )
        assert tuple(out_6g.shape) == (2, 64, 128, 3)
        assert lib_6g.planned_budgets and all(b == six_gib for b in lib_6g.planned_budgets), (
            f"6 GB auto-tiling must pass <= 6 GiB (not 16 GiB) to plan_vsr_tiles, got {lib_6g.planned_budgets}"
        )
        assert lib_6g.xfm_unloads == [qf_capi.QF_UINT64_MAX] and lib_6g.vae_unloads == []
        assert lib_6g.events == [
            "session_begin",
            "step_vsr",
            "step_vsr",
            "session_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "decode_cond",
            "decode_cond",
        ]

        # Verify CPU accum when run_tiled_upscale receives 16 GiB default on a 6 GB card
        alloc_devs.clear()
        lib_6g.planned_budgets.clear()
        cuda_dev0 = SimpleNamespace(type="cuda", index=0)
        cpu_dev = SimpleNamespace(type="cpu", index=None)
        out_cpu_acc = qf_vsr_common.run_tiled_upscale(
            _AllocTensor(torch.zeros((2, 16, 32, 3), dtype=torch.float32), cpu_dev),
            64,
            128,
            scale_factor=4,
            align_multiple=16,
            tile_size=0,
            tile_overlap=0,
            vram_budget_bytes=sixteen_gib,
            bytes_per_out_px=96,
            tile_fn=lambda _t, th, tw, _r: _AllocTensor(torch.zeros((2, th, tw, 3), dtype=torch.float32), cuda_dev0),
            lib=lib_6g,
            device_id=0,
            torch_mod=_AllocTorchShim,
        )
        assert tuple(out_cpu_acc.shape) == (2, 64, 128, 3)
        assert alloc_devs == ["cpu", "cpu"], f"6 GB auto-clamped run_tiled_upscale must use CPU accum, got {alloc_devs}"
        assert lib_6g.planned_budgets and all(b == six_gib for b in lib_6g.planned_budgets)

        # Arm 2: Heterog multi-GPU Dir A (GPU 0 = 24 GiB, GPU 1 = 6 GiB, primary_device_id = 1, vram_budget_mb = 0)
        lib_het = _AutoBudgetRelayLib({0: big_gib, 1: six_gib})
        (pipe_het,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            vram_budget_mb=0,
            parallel_config={"devices": [1], "strategy": "auto"},
            _folder_paths=fp,
            _lib=lib_het,
            _sm_probe=lambda _idx: 89,
            _device_count_probe=lambda: 2,
        )
        assert pipe_het["primary_device_id"] == 1
        lib_het.queried_devs.clear()
        out_het, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
            pipe_het,
            torch.zeros((2, 16, 32, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=0,
            tile_overlap=0,
        )
        assert tuple(out_het.shape) == (2, 64, 128, 3)
        assert 1 in lib_het.queried_devs and 0 not in lib_het.queried_devs, (
            f"RelayVSR on GPU 1 must probe only GPU 1, got {lib_het.queried_devs}"
        )
        assert lib_het.planned_budgets and all(b == six_gib for b in lib_het.planned_budgets)
        assert lib_het.xfm_unloads == [qf_capi.QF_UINT64_MAX] and lib_het.vae_unloads == []
        assert lib_het.events == [
            "session_begin",
            "step_vsr",
            "step_vsr",
            "session_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "decode_cond",
            "decode_cond",
        ]

        for p in (pipe_6g, pipe_het):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_relayvsr_p0_speedup_and_pinned_host_output() -> None:
    """Verify default tile_size=0, color_correction=none/blend=0 short-circuit, and pinned FP32 host streaming."""
    # 1) Manifest and INPUT_TYPES default tile_size=0
    cfg_path = os.path.join(REPO_ROOT, "configs", "relayvsr", "qf_native.json")
    with open(cfg_path, encoding="utf-8") as fh:
        vcfg = json.load(fh)["vsr_config"]
    assert int(vcfg["default_tile_h"]) == 0 and int(vcfg["default_tile_w"]) == 0
    ui = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale.INPUT_TYPES()
    assert ui["required"]["tile_size"][1]["default"] == 0

    # 2) color_correction="none" or fidelity_blend=0.0 skips resize_reference_frames & apply_vsr_color_fix_streaming
    with tempfile.TemporaryDirectory() as tmp:
        x4_dit = os.path.join(tmp, "relayvsr_x4.safetensors")
        vae = os.path.join(tmp, "relayvsr_flash_vae.safetensors")
        _write_safetensors(x4_dit, {})
        _write_safetensors(vae, {})
        fp = _stub_folder_paths(tmp)
        loader = qf_vsr_relayvsr.QuantFuncRelayVSRLoader()
        upscaler = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale()
        produced: list[torch.Tensor] = []

        def _ret_runner(**kw: Any) -> torch.Tensor:
            out_t = torch.full((int(kw["frames"].shape[0]), kw["out_h"], kw["out_w"], 3), 0.25, dtype=torch.float32)
            produced.append(out_t)
            return out_t

        (pipe,) = loader.load("relayvsr_x4.safetensors", "relayvsr_flash_vae.safetensors", upscale_factor="4", _folder_paths=fp, _runner=_ret_runner)
        ref_calls: list[int] = []
        cf_calls: list[int] = []

        def _spy_ref(*_a: Any, **_kw: Any) -> torch.Tensor:
            ref_calls.append(1)
            return torch.zeros((2, 64, 64, 3), dtype=torch.float32)

        def _spy_cf(src: Any, *_a: Any, **_kw: Any) -> Any:
            cf_calls.append(1)
            return src.clone()

        with (
            mock.patch.object(qf_vsr_common, "resize_reference_frames", side_effect=_spy_ref),
            mock.patch.object(qf_vsr_common, "apply_vsr_color_fix_streaming", side_effect=_spy_cf),
        ):
            out_none, _ = upscaler.upscale(pipe, torch.zeros((2, 16, 16, 3), dtype=torch.float32), color_correction="none")
            assert ref_calls == [] and cf_calls == [] and out_none.data_ptr() == produced[-1].data_ptr()
            out_zblend, _ = upscaler.upscale(pipe, torch.zeros((2, 16, 16, 3), dtype=torch.float32), color_correction="lab", fidelity_blend=0.0)
            assert ref_calls == [] and cf_calls == [] and out_zblend.data_ptr() == produced[-1].data_ptr()
            out_lab, _ = upscaler.upscale(pipe, torch.zeros((2, 16, 16, 3), dtype=torch.float32), color_correction="lab", fidelity_blend=0.75)
            assert len(ref_calls) == 1 and len(cf_calls) == 1 and out_lab.data_ptr() != produced[-1].data_ptr()

        # 3) Pinned FP32 host streaming for relayvsr_flash (single-tile vs multi-tile prefer_gpu_output)
        dec_records: list[tuple[int, int, int, str, Any]] = []
        pin_requests: list[tuple[tuple[int, ...], Any, Any, bool]] = []

        class _PinnedLib:
            _qf_requires_device_ptrs = True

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
                out_p._obj.value = 0x8801
                return qf_capi.QF_OK

            def qf_xfm_destroy(self, _x: Any) -> None:
                return None

            def qf_xfm_unload_vram(self, _x: Any, _r: Any, out_f: Any) -> int:
                if out_f is not None:
                    out_f._obj.value = 0
                return qf_capi.QF_OK

            def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
                return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

            def qf_vae_create(self, _p: Any, out_p: Any) -> int:
                out_p._obj.value = 0x8802
                return qf_capi.QF_OK

            def qf_vae_destroy(self, _v: Any) -> None:
                return None

            def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
                return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

            def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
                out_s._obj.value = 0x8803
                return qf_capi.QF_OK

            def qf_xfm_session_end(self, _s: Any) -> int:
                return qf_capi.QF_OK

            def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
                return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

            def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
                return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

            def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
                return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

            def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
                return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

            def qf_xfm_step_vsr(self, _s: Any, _sp: Any) -> int:
                return qf_capi.QF_OK

            def qf_vae_decode_cond(self, _v: Any, dp_ptr: Any) -> int:
                dp = dp_ptr._obj
                dec_records.append((int(dp.base.flags), int(dp.base.out_dtype), int(dp.base.latent_dtype), "", 0))
                return qf_capi.QF_OK

            def qf_vsr_color_fix(self, _p: Any) -> int:
                return qf_capi.QF_OK

            def qf_upscale_plan_tiles(self, _p: Any) -> int:
                return qf_capi.QF_OK

        class _PinTensor:
            def __init__(self, t: torch.Tensor, dev: Any, pinned: bool = False) -> None:
                self._t = t
                self.shape = t.shape
                self.dtype = t.dtype
                self.device = dev
                self.pinned = pinned
                self.to_calls = 0

            def data_ptr(self) -> int:
                return int(self._t.data_ptr())

            def numel(self) -> int:
                return int(self._t.numel())

            def element_size(self) -> int:
                return int(self._t.element_size())

            def unsqueeze(self, dim: int) -> _PinTensor:
                return _PinTensor(self._t.unsqueeze(dim), self.device, self.pinned)

            def contiguous(self) -> _PinTensor:
                return self

            def permute(self, *dims: int) -> _PinTensor:
                return _PinTensor(self._t.permute(*dims), self.device, self.pinned)

            def float(self) -> _PinTensor:
                return _PinTensor(self._t.float(), self.device, self.pinned)

            def to(self, device: Any = None, dtype: Any = None) -> _PinTensor:
                self.to_calls += 1
                new_dev = device if device is not None else self.device
                if isinstance(new_dev, str):
                    new_dev = SimpleNamespace(type=new_dev, index=0 if new_dev == "cuda" else None)
                new_dt = dtype if dtype is not None else self.dtype
                return _PinTensor(self._t.to(dtype=new_dt), new_dev, self.pinned)

            def __mul__(self, _v: Any) -> _PinTensor:
                return self

            def __rmul__(self, _v: Any) -> _PinTensor:
                return self

            def __sub__(self, _v: Any) -> _PinTensor:
                return self

            def __rsub__(self, _v: Any) -> _PinTensor:
                return self

            def __getitem__(self, idx: Any) -> _PinTensor:
                return _PinTensor(self._t[idx], self.device, self.pinned)

        cuda_dev = SimpleNamespace(type="cuda", index=0)
        cpu_dev = SimpleNamespace(type="cpu", index=None)
        empty_cache_calls = 0

        class _PinTorchShim:
            float32 = torch.float32
            float16 = torch.float16
            bfloat16 = torch.bfloat16

            class cuda:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def current_stream(_d: Any) -> Any:
                    return SimpleNamespace(cuda_stream=0)

                @staticmethod
                def empty_cache() -> None:
                    nonlocal empty_cache_calls
                    empty_cache_calls += 1

            @staticmethod
            def device(arg: Any, idx: int | None = None) -> Any:
                if arg == "cuda":
                    return cuda_dev
                return cpu_dev

            @staticmethod
            def empty(shape: tuple[int, ...], dtype: Any = None, device: Any = None, pin_memory: bool = False) -> _PinTensor:
                pin_requests.append((tuple(shape), dtype, device, bool(pin_memory)))
                return _PinTensor(torch.zeros(shape, dtype=dtype), cpu_dev if device == "cpu" else device, pinned=pin_memory)

            @staticmethod
            def zeros(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _PinTensor:
                return _PinTensor(torch.zeros(shape, dtype=dtype), cuda_dev if getattr(device, "type", None) == "cuda" else cpu_dev)

            @staticmethod
            def zeros_like(t: _PinTensor) -> _PinTensor:
                return _PinTensor(torch.zeros_like(t._t), t.device)

            @staticmethod
            def randn(shape: tuple[int, ...], dtype: Any = None, device: Any = None, generator: Any = None) -> _PinTensor:
                return _PinTensor(torch.zeros(shape, dtype=dtype), device)

            class Generator:
                def __init__(self, device: Any = None) -> None:
                    del device

                def manual_seed(self, _s: int) -> Any:
                    return self

        pin_lib = _PinnedLib()
        (pipe_pin,) = loader.load("relayvsr_x4.safetensors", "relayvsr_flash_vae.safetensors", upscale_factor="4", _folder_paths=fp, _lib=pin_lib)
        cpu_in = _PinTensor(torch.zeros((2, 16, 16, 3), dtype=torch.float32), cpu_dev)
        with mock.patch.object(qf_vsr_common, "_resolve_vsr_compute_dtype", return_value=torch.bfloat16):
            res_pin = qf_vsr_common.execute_native_vsr_step(
                pin_lib,
                xfm_ctx=pipe_pin["_xfm_ctx"],
                vae_ctx=pipe_pin["_vae_ctx"],
                tile_rgb=cpu_in,
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="relayvsr",
                vae_arch="relayvsr_flash",
                torch_mod=_PinTorchShim,
            )
            assert res_pin.pinned is False and res_pin.dtype == torch.float32 and res_pin.device.type == "cpu"
            assert res_pin.to_calls == 0
            assert pin_requests and pin_requests[-1][3] is False
            assert (dec_records[-1][0] & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0
            assert dec_records[-1][1] == qf_capi.QF_DTYPE_FP32 and dec_records[-1][2] == qf_capi.QF_DTYPE_BF16

            # Multi-tile GPU blend (prefer_gpu_output=True) keeps out_rgb on CUDA BF16 (0 OUTPUT_IS_HOST)
            with qf_vsr_common.vsr_session_scope(max_tile_w=64, max_tile_h=64, low_vram_mode=False) as sc:
                sc.prefer_gpu_output = True
                res_gpu = qf_vsr_common.execute_native_vsr_step(
                    pin_lib,
                    xfm_ctx=pipe_pin["_xfm_ctx"],
                    vae_ctx=pipe_pin["_vae_ctx"],
                    tile_rgb=cpu_in,
                    out_h=64,
                    out_w=64,
                    sigma=1.0,
                    seed=42,
                    arch="relayvsr",
                    vae_arch="relayvsr_flash",
                    torch_mod=_PinTorchShim,
                )
            assert res_gpu.pinned is False and res_gpu.device.type == "cuda"
            assert (dec_records[-1][0] & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST) == 0
            assert dec_records[-1][1] == qf_capi.QF_DTYPE_BF16
            assert empty_cache_calls == 0, (
                f"High-VRAM warm RelayVSR must skip torch.cuda.empty_cache(), got {empty_cache_calls}"
            )
            qf_vsr_common.execute_native_vsr_step(
                pin_lib,
                xfm_ctx=pipe_pin["_xfm_ctx"],
                vae_ctx=pipe_pin["_vae_ctx"],
                tile_rgb=cpu_in,
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="relayvsr",
                vae_arch="relayvsr_flash",
                vram_budget_mb=5200,
                torch_mod=_PinTorchShim,
            )
            assert empty_cache_calls >= 1, "Low-VRAM 6 GB must still invoke torch.cuda.empty_cache()"
            assert (dec_records[-1][0] & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0
            assert dec_records[-1][1] == qf_capi.QF_DTYPE_FP32

        pipe_pin["_vae_ctx"].vae = None
        pipe_pin["_xfm_ctx"].xfm = None

    # 4) Auto-tile overlap clamping on budget-shrunk / small inputs (Python + C-API) + explicit fail-closed + mutation
    eff_th_s, eff_tw_s, rects_s = qf_vsr_common.plan_vsr_tiles(
        16,
        16,
        num_frames=2,
        scale_factor=4,
        align_multiple=16,
        tile_h=0,
        tile_w=0,
        overlap_h=64,
        overlap_w=64,
        lib=None,
    )
    assert eff_th_s == 64 and eff_tw_s == 64 and len(rects_s) == 1
    assert (rects_s[0]["out_x0"], rects_s[0]["out_y0"], rects_s[0]["out_x1"], rects_s[0]["out_y1"]) == (0, 0, 64, 64)

    eff_th_b, eff_tw_b, rects_b = qf_vsr_common.plan_vsr_tiles(
        512,
        512,
        num_frames=400,
        scale_factor=1,
        align_multiple=16,
        tile_h=0,
        tile_w=0,
        overlap_h=64,
        overlap_w=64,
        vram_budget_bytes=512 * 1024 * 1024,
        bytes_per_out_px=96,
        lib=None,
    )
    assert eff_th_b == 112 and eff_tw_b == 112 and rects_b
    assert rects_b[0]["out_x0"] == 0 and rects_b[0]["out_y0"] == 0
    assert rects_b[-1]["out_x1"] == 512 and rects_b[-1]["out_y1"] == 512
    for r_b in rects_b:
        assert max(r_b["feather_left"], r_b["feather_right"]) <= eff_tw_b // 2
        assert max(r_b["feather_top"], r_b["feather_bottom"]) <= eff_th_b // 2

    # C-API path also clamps overlap_h/overlap_w against budget-shrunk est_side when tile_h==0/tile_w==0
    seen_capi_ov: list[tuple[int, int]] = []

    class _OvPlanLib:
        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_xfm_step_vsr(self, *_a: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_vae_decode_cond(self, *_a: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_vsr_color_fix(self, *_a: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            seen_capi_ov.append((int(p.overlap_h), int(p.overlap_w)))
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 112
            p.out_eff_tile_w[0] = 112
            if p.out_tiles and int(p.out_tiles_cap) >= 1:
                r = p.out_tiles[0]
                r.in_x1, r.in_y1, r.out_x1, r.out_y1 = 512, 512, 512, 512
            return qf_capi.QF_OK

    qf_vsr_common.plan_vsr_tiles(
        512,
        512,
        num_frames=400,
        scale_factor=1,
        align_multiple=16,
        tile_h=0,
        tile_w=0,
        overlap_h=64,
        overlap_w=64,
        vram_budget_bytes=512 * 1024 * 1024,
        bytes_per_out_px=96,
        lib=_OvPlanLib(),
    )
    assert seen_capi_ov and seen_capi_ov[0] == (56, 56), seen_capi_ov

    # Negative: explicit tile_size=128 with overlap=96 MUST fail closed
    msg_bad_ov = _assert_raises(
        ValueError,
        qf_vsr_common.plan_vsr_tiles,
        512,
        512,
        tile_h=128,
        tile_w=128,
        overlap_h=96,
        overlap_w=96,
        lib=None,
    )
    assert "exceeds half" in msg_bad_ov

    # Mutation: removing tile_h == 0 clamp causes budget-shrunk plan_vsr_tiles to raise ValueError
    common_path = os.path.join(REPO_ROOT, "qf_internal", "vsr", "tile_stream_planner.py")
    with open(common_path, encoding="utf-8") as cfh:
        common_src = cfh.read()
    clamp_anchor = "    eff_ov_h = min(overlap_h, eff_th // 2) if tile_h == 0 else overlap_h\n"
    assert clamp_anchor in common_src
    mut_src = common_src.replace(clamp_anchor, "    eff_ov_h = overlap_h\n", 1)
    mut_ns: dict[str, Any] = {"__file__": common_path, "__name__": "qf_internal.vsr._mut_vsr_ov_clamp", "__package__": "qf_internal.vsr"}
    exec(compile(mut_src, common_path, "exec"), mut_ns)  # noqa: S102
    _assert_raises(
        ValueError,
        mut_ns["plan_vsr_tiles"],
        512,
        512,
        num_frames=400,
        scale_factor=1,
        align_multiple=16,
        tile_h=0,
        tile_w=0,
        overlap_h=64,
        overlap_w=64,
        vram_budget_bytes=512 * 1024 * 1024,
        bytes_per_out_px=96,
        lib=None,
    )


def test_relayvsr_keyframes_only_to_dit_and_two_phase_equivalence() -> None:
    """Verify RelayVSR transfers only K keyframes to DiT while RelayFlash gets all T frames, plus 2-phase equivalence."""
    xfm_h, vae_h, sess_h = 0x5501, 0x5502, 0x5503
    seen: dict[str, Any] = {"bp_opts": [], "sp_cond": [], "dp_cond": [], "events": []}

    class _KfRelayLib:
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

        def qf_xfm_unload_vram(self, _x: Any, bytes_requested: Any, out_freed: Any) -> int:
            seen["events"].append(("xfm_unload", int(getattr(bytes_requested, "value", bytes_requested))))
            if out_freed is not None:
                out_freed._obj.value = 128 * 1024 * 1024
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
            seen["bp_opts"].append(json.loads(bp.options_json.decode("utf-8")) if bp.options_json else {})
            seen["events"].append("session_begin")
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            seen["events"].append("session_end")
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            seen["sp_cond"].append(tuple(int(d) for d in sp.cond_dims))
            seen["events"].append("step_vsr")
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            seen["dp_cond"].append(tuple(int(d) for d in dp.cond_dims))
            seen["events"].append("decode_cond")
            # Write deterministic value into pixels_out respecting out_dtype & byte capacity
            cap_bytes = int(dp.base.pixels_out_capacity)
            if int(dp.base.out_dtype) == int(qf_capi.QF_DTYPE_FP32):
                numel = cap_bytes // 4
                arr_f = (ctypes.c_float * numel).from_address(int(dp.base.pixels_out))
                for i in range(numel):
                    arr_f[i] = 0.5
            else:
                numel = cap_bytes // 2
                arr = (ctypes.c_uint16 * numel).from_address(int(dp.base.pixels_out))
                u32 = struct.unpack("<I", struct.pack("<f", 0.5))[0]
                bf16_val = (u32 >> 16) & 0xFFFF
                for i in range(numel):
                    arr[i] = bf16_val
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            specs = [
                (0, 0, 64, 64, 0, 0, 16, 16, 0),
                (64, 0, 96, 64, 16, 0, 24, 16, 1),
            ]
            p.out_num_tiles[0] = 2
            p.out_eff_tile_h[0] = 64
            p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 2:
                for idx, (ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1, tid) in enumerate(specs):
                    r = p.out_tiles[idx]
                    r.in_x0, r.in_y0, r.in_x1, r.in_y1 = ix0, iy0, ix1, iy1
                    r.out_x0, r.out_y0, r.out_x1, r.out_y1 = ox0, oy0, ox1, oy1
                    r.tile_index = tid
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "relayvsr_x4.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "relayvsr_flash_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)
        klib = _KfRelayLib()
        inp_17 = torch.zeros((17, 16, 24, 3), dtype=torch.float32)

        (pipe_hi,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=klib,
        )
        out_hi, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
            pipe_hi, inp_17, color_correction="none", tile_size=64, tile_overlap=0
        )
        # 17f with keyframe_stride=8 has 3 keyframes [0, 8, 16]; DiT receives 3 frames, decoder gets all 17 frames
        assert seen["bp_opts"][0]["num_frames"] == 3
        assert seen["sp_cond"] == [(1, 3, 3, 16, 16), (1, 3, 3, 16, 8)]
        assert seen["dp_cond"] == [(1, 17, 16, 16, 3), (1, 17, 16, 8, 3)]

        seen["events"].clear()
        (pipe_6g,) = qf_vsr_relayvsr.QuantFuncRelayVSRLoader().load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            vram_budget_mb=5200,
            _folder_paths=fp,
            _lib=klib,
        )
        out_6g, _ = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale().upscale(
            pipe_6g, inp_17, color_correction="none", tile_size=64, tile_overlap=0
        )
        assert seen["events"] == [
            "session_begin",
            "step_vsr",
            "step_vsr",
            "session_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "decode_cond",
            "decode_cond",
        ]
        assert torch.allclose(out_hi, out_6g, atol=1e-4)

        for p in (pipe_hi, pipe_6g):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_relayvsr_native_multigpu_reconcile_entitlement_and_fail_closed() -> None:
    """Verify RelayVSR native (non-_runner) multi-GPU reconciliation, entitlement, and conflict fail-closed."""
    xfm_h, vae_h, sess_h = 0x8201, 0x8202, 0x8203

    class _NativeMgRelayLib:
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

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if (int(p.flags) & qf_capi.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD) and int(p.world_size) >= 2:
                self.entitlement_checks.append((int(p.world_size), int(p.rank)))
                if not self.authorized:
                    return qf_capi.QF_ERR_AUTH
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 64
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 16, 16
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "relayvsr_x4.safetensors")
        vae = os.path.join(tmp, "relayvsr_flash_vae.safetensors")
        _write_safetensors(dit, {})
        _write_safetensors(vae, {})
        fp = _stub_folder_paths(tmp)
        mg_lib = _NativeMgRelayLib()
        loader = qf_vsr_relayvsr.QuantFuncRelayVSRLoader()
        upscaler = qf_vsr_relayvsr.QuantFuncRelayVSRUpscale()
        inp = torch.zeros((2, 16, 16, 3), dtype=torch.float32)

        (pipe_1g,) = loader.load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
            _folder_paths=fp,
            _lib=mg_lib,
        )
        (pipe_2g,) = loader.load(
            "relayvsr_x4.safetensors",
            "relayvsr_flash_vae.safetensors",
            upscale_factor="4",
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
                out_1g, _ = upscaler.upscale(
                    pipe_1g, inp, color_correction="none", tile_size=64, tile_overlap=16
                )
                assert tuple(out_1g.shape) == (2, 64, 64, 3)
                out_1g_match, _ = upscaler.upscale(
                    pipe_1g,
                    inp,
                    color_correction="none",
                    tile_size=64,
                    tile_overlap=16,
                    parallel_config={"devices": [0], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert tuple(out_1g_match.shape) == (2, 64, 64, 3)
                assert spy_ent.call_count == 0
                assert mg_lib.entitlement_checks == []

                msg_1g_to_2g = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_1g,
                    inp,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncRelayVSRLoader" in msg_1g_to_2g

                msg_dev_mismatch = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_1g,
                    inp,
                    parallel_config={"devices": [1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncRelayVSRLoader" in msg_dev_mismatch

                out_2g, _ = upscaler.upscale(
                    pipe_2g,
                    inp,
                    color_correction="none",
                    tile_size=64,
                    tile_overlap=16,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert tuple(out_2g.shape) == (2, 64, 64, 3)
                assert spy_ent.call_count == 1
                assert mg_lib.entitlement_checks == [(2, 0)]

                msg_swap_devs = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    parallel_config={"devices": [1, 0], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncRelayVSRLoader" in msg_swap_devs
                for bad_strat, exp_code in (
                    ("stage_split", "PAR_STRAT_UNSUP"),
                    ("pipeline_split", "PAR_STRAT_UNSUP"),
                    ("ulysses_sp", "VSR_PAR_ULYSSES_UNSUP"),
                ):
                    msg_bad = _assert_raises(
                        ValueError,
                        upscaler.upscale,
                        pipe_2g,
                        inp,
                        parallel_config={"devices": [0, 1], "strategy": bad_strat},
                        _sm_probe=lambda _i: 89,
                        _device_count_probe=lambda: 2,
                    )
                    assert exp_code in msg_bad and "use 'auto'" in msg_bad
                    _assert_raises(
                        ValueError,
                        loader.load,
                        "relayvsr_x4.safetensors",
                        "relayvsr_flash_vae.safetensors",
                        upscale_factor="4",
                        parallel_config={"devices": [0, 1], "strategy": bad_strat},
                        _folder_paths=fp,
                        _lib=mg_lib,
                        _sm_probe=lambda _i: 89,
                        _device_count_probe=lambda: 2,
                    )
                msg_swap_strat = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    parallel_config={"devices": [0, 1], "strategy": "cfg_parallel"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncRelayVSRLoader" in msg_swap_strat

                mg_lib.authorized = False
                _assert_raises(
                    RuntimeError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    color_correction="none",
                    tile_size=64,
                    tile_overlap=16,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                _assert_raises(
                    RuntimeError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    color_correction="none",
                    tile_size=64,
                    tile_overlap=16,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _runner=lambda **_kw: torch.zeros((2, 64, 64, 3)),
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
        finally:
            for p in (pipe_1g, pipe_2g):
                p["_vae_ctx"].vae = None
                p["_xfm_ctx"].xfm = None


def run_all() -> None:
    test_relayvsr_scale_validation_and_header_crosscheck()
    test_relayvsr_keyframes_x2_x4_detail_audio_and_mutations()
    test_relayvsr_native_capi_non_runner_e2e_and_fail_closed()
    test_relayvsr_compute_dtype_sm89_sm75_and_last_error()
    test_relayvsr_cond_range_seeded_euler_and_producer_stream()
    test_relayvsr_session_hoisting_corner_tiles_and_6gb_release()
    test_relayvsr_auto_vram_6gb_and_heterog_multigpu_budget()
    test_relayvsr_p0_speedup_and_pinned_host_output()
    test_relayvsr_keyframes_only_to_dit_and_two_phase_equivalence()
    test_relayvsr_native_multigpu_reconcile_entitlement_and_fail_closed()
    print("OK: vsr_relayvsr_node_test passed (10/10)")


if __name__ == "__main__":
    run_all()
