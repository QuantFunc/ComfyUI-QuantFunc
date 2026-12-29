"""Pure-CPU unit tests for QuantFunc SeedVR2 ComfyUI nodes and ABI v17 helpers."""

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
import qf_vsr_seedvr2  # noqa: E402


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


def test_seedvr2_loader_auth_and_parallel_config() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "seedvr2_ema_3b.safetensors")
        vae = os.path.join(tmp, "seedvr2_ema_vae.safetensors")
        _write_safetensors(
            dit,
            {
                "vid_in.proj.weight": ("F16", [16, 16]),
                "txt_in.weight": ("F16", [16, 16]),
                "positive_conditioning": ("F16", [1, 5120]),
            },
        )
        _write_safetensors(vae, {"encoder.conv_in.weight": ("F16", [16, 3, 3, 3, 3])})
        fp = _stub_folder_paths(tmp)

        qfmp = qf_vsr_common.get_qfmp_module()
        token = qfmp.LOADER_API_KEY.set("qf_secret_token_do_not_leak")
        try:
            loader = qf_vsr_seedvr2.QuantFuncSeedVR2Loader()
            # Ensure QF_PARALLEL_CONFIG pure-wire input exists on all nodes with 0 added widgets
            for cls in (qf_vsr_seedvr2.QuantFuncSeedVR2Loader, qf_vsr_seedvr2.QuantFuncSeedVR2Upscale):
                opt = cls.INPUT_TYPES()["optional"]
                assert "parallel_config" in opt
                assert opt["parallel_config"][0] == "QF_PARALLEL_CONFIG"

            par_cfg = {"devices": [0, 1], "strategy": "auto"}
            (pipe,) = loader.load(
                "seedvr2_ema_3b.safetensors",
                "seedvr2_ema_vae.safetensors",
                variant="auto",
                attention_backend="int8",
                offload_mode="auto",
                vram_budget_mb=4096,
                parallel_config=par_cfg,
                _folder_paths=fp,
                _runner=lambda **_kw: None,
                _sm_probe=lambda _idx: 89,
                _device_count_probe=lambda: 2,
            )
            assert pipe["family"] == "seedvr2"
            assert pipe["variant"] == "3b"
            assert pipe["api_key_present"] is True
            assert "qf_secret_token_do_not_leak" not in repr(pipe)
            cfg_auth = qf_vsr_common.build_create_config_with_auth(pipe)
            assert cfg_auth["api_key"] == "qf_secret_token_do_not_leak"
            assert set(pipe["create_config"].keys()) <= qf_engine.CREATE_CONFIG_ALLOWLIST
            assert pipe["create_config"]["model_arch"] == "seedvr2"
            assert "family" not in pipe["create_config"]
            assert "vae_parallel" not in pipe["create_config"]
            assert pipe["node_metadata"]["variant"] == "3b"
            assert "parallel" in pipe["create_config"]

            # Missing engine without _runner fails closed cleanly
            orig_try = qf_vsr_common.try_resolve_native_lib
            qf_vsr_common.try_resolve_native_lib = lambda lib=None: None  # type: ignore[assignment]
            try:
                msg_missing = _assert_raises(
                    RuntimeError,
                    loader.load,
                    "seedvr2_ema_3b.safetensors",
                    "seedvr2_ema_vae.safetensors",
                    _folder_paths=fp,
                )
                assert "0.0.28" in msg_missing
            finally:
                qf_vsr_common.try_resolve_native_lib = orig_try  # type: ignore[assignment]

            # Reject heterogeneous SM
            msg_sm = _assert_raises(
                RuntimeError,
                loader.load,
                "seedvr2_ema_3b.safetensors",
                "seedvr2_ema_vae.safetensors",
                parallel_config={"devices": [0, 1], "strategy": "auto"},
                _folder_paths=fp,
                _sm_probe=lambda idx: 89 if idx == 0 else 86,
                _device_count_probe=lambda: 2,
            )
            assert "heterogeneous" in msg_sm.lower()

            # Reject ulysses_sp in Phase 1
            msg_ul = _assert_raises(
                ValueError,
                loader.load,
                "seedvr2_ema_3b.safetensors",
                "seedvr2_ema_vae.safetensors",
                parallel_config={"devices": [0, 1], "strategy": "ulysses_sp"},
                _folder_paths=fp,
                _sm_probe=lambda _idx: 89,
                _device_count_probe=lambda: 2,
            )
            assert "VSR_PAR_ULYSSES_UNSUP" in msg_ul

            # Variant vs filename conflict
            msg_var = _assert_raises(
                ValueError,
                loader.load,
                "seedvr2_ema_3b.safetensors",
                "seedvr2_ema_vae.safetensors",
                variant="7b",
                _folder_paths=fp,
            )
            assert "conflicts" in msg_var
        finally:
            qfmp.LOADER_API_KEY.reset(token)


def test_seedvr2_upscale_video_rgba_tiling_and_color_fix() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "seedvr2_ema_7b.safetensors")
        vae = os.path.join(tmp, "seedvr2_ema_vae.safetensors")
        _write_safetensors(dit, {"vid_in.proj.weight": ("F16", [16, 16])})
        _write_safetensors(vae, {"encoder.conv_in.weight": ("F16", [16, 3, 3, 3, 3])})
        fp = _stub_folder_paths(tmp)

        seen_calls: list[dict[str, Any]] = []

        def _mock_runner(**kwargs: Any) -> torch.Tensor:
            seen_calls.append(kwargs)
            frames = kwargs["frames"]
            out_h = kwargs["out_h"]
            out_w = kwargs["out_w"]
            nchw = frames.permute(0, 3, 1, 2).float()
            up = torch.nn.functional.interpolate(nchw, size=(out_h, out_w), mode="bilinear", align_corners=False)
            return up.permute(0, 2, 3, 1).to(dtype=frames.dtype)

        loader = qf_vsr_seedvr2.QuantFuncSeedVR2Loader()
        (pipe,) = loader.load(
            "seedvr2_ema_7b.safetensors",
            "seedvr2_ema_vae.safetensors",
            _folder_paths=fp,
            _runner=_mock_runner,
        )
        upscaler = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale()

        # 1) Video clip with F=6 -> padded to 4n+1=9 -> trimmed to 6; audio lossless passthrough; multi-tile
        vid_in = torch.rand((6, 32, 48, 3), dtype=torch.float32)
        audio_in = {"waveform": torch.zeros((1, 2, 16000)), "sample_rate": 32000}
        out_vid, out_aud = upscaler.upscale(
            pipe,
            vid_in,
            target_resolution=128,
            batch_size=9,
            seed=7,
            noise_scale=0.5,
            color_correction="lab",
            fidelity_blend=0.85,
            tile_size=128,
            tile_overlap=32,
            audio=audio_in,
        )
        assert tuple(out_vid.shape) == (6, 128, 192, 3)
        assert out_aud is audio_in
        assert torch.isfinite(out_vid).all()
        assert len(seen_calls) >= 2  # multi-tile executed
        assert all(c["padded_chunk_len"] == 9 for c in seen_calls)

        # 2) RGBA single image F=1 -> preserves 4th alpha channel
        seen_calls.clear()
        img_rgba = torch.rand((1, 32, 32, 4), dtype=torch.float32)
        out_rgba, out_none = upscaler.upscale(
            pipe,
            img_rgba,
            target_resolution=64,
            batch_size=5,
            color_correction="wavelet",
            fidelity_blend=0.5,
            tile_size=64,
            tile_overlap=16,
        )
        assert tuple(out_rgba.shape) == (1, 64, 64, 4)
        assert out_none is None
        assert len(seen_calls) == 1 and seen_calls[0]["padded_chunk_len"] == 1

        # 3) Cross-family rejection
        bad_pipe = {"family": "relayvsr"}
        msg_cross = _assert_raises(ValueError, upscaler.upscale, bad_pipe, vid_in)
        assert "SeedVR2" in msg_cross

        # 4) Engine version < 0.0.28 gate
        old_lib = SimpleNamespace(qf_version=lambda: b"0.0.27")
        msg_ver = _assert_raises(RuntimeError, qf_vsr_common.assert_vsr_engine_version, old_lib)
        assert "0.0.28" in msg_ver


def test_seedvr2_native_capi_step_path() -> None:
    calls: dict[str, int] = {
        "xfm_create": 0,
        "vae_create": 0,
        "sess_begin": 0,
        "sess_end": 0,
        "step": 0,
        "decode": 0,
        "color": 0,
        "plan": 0,
    }
    xfm_handle_val = 0x1111
    vae_handle_val = 0x2222
    sess_handle_val = 0x3333

    class _MockLib:
        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, p_ptr: Any, out_ptr: Any) -> int:
            cfg = json.loads(p_ptr._obj.config_json.decode("utf-8"))
            assert set(cfg.keys()) <= qf_engine.CREATE_CONFIG_ALLOWLIST
            out_ptr._obj.value = xfm_handle_val
            calls["xfm_create"] += 1
            return qf_capi.QF_OK

        def qf_xfm_destroy(self, _xfm: Any) -> None:
            return None

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, p_ptr: Any, out_ptr: Any) -> int:
            vcfg = json.loads(p_ptr._obj.config_json.decode("utf-8"))
            assert set(vcfg.keys()) <= qf_vsr_common.VAE_CREATE_CONFIG_ALLOWLIST
            assert "model_arch" not in vcfg and "api_key" not in vcfg
            assert vcfg["vae_arch"] == "seedvr2_causal3d"
            out_ptr._obj.value = vae_handle_val
            calls["vae_create"] += 1
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _vae: Any) -> None:
            return None

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, vae: Any, ep_ptr: Any) -> int:
            assert int(getattr(vae, "value", vae)) == vae_handle_val
            ep = ep_ptr._obj
            assert tuple(ep.dims) == (1, 3, 5, 64, 64)
            assert ep.in_layout == qf_capi.QF_VAE_LAYOUT_BCTHW
            assert ep.flags & qf_engine._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
            assert ep.flags & qf_engine._QF_VAE_ENC_FLAG_PIXELS_IS_HOST
            calls["encode"] = calls.get("encode", 0) + 1
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, vae: Any, dp_ptr: Any) -> int:
            assert int(getattr(vae, "value", vae)) == vae_handle_val
            dp = dp_ptr._obj
            assert dp.struct_size == ctypes.sizeof(qf_capi.QFVaeDecodeParams)
            assert tuple(dp.dims) == (1, 16, 2, 8, 8)
            assert dp.flags & qf_capi.QF_VAE_FLAG_LATENT_IS_HOST
            assert dp.flags & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST
            calls["decode"] += 1
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, xfm: Any, bp_ptr: Any, sess_out: Any) -> int:
            xfm_raw = getattr(xfm, "value", xfm)
            assert int(xfm_raw) == xfm_handle_val
            sopts = json.loads(bp_ptr._obj.options_json.decode("utf-8"))
            assert set(sopts.keys()) <= qf_engine.SESSION_OPTIONS_ALLOWLIST
            sess_out._obj.value = sess_handle_val
            calls["sess_begin"] += 1
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, sess: Any) -> int:
            assert int(getattr(sess, "value", sess)) == sess_handle_val
            calls["sess_end"] += 1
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
            sess_raw = int(getattr(sess, "value", sess))
            assert sess_raw == sess_handle_val and sess_raw != xfm_handle_val
            sp = p_ptr._obj
            assert sp.struct_size == ctypes.sizeof(qf_vsr_common.QFStepVsrParams)
            assert abs(sp.base.sigma - 1.0) < 1e-6
            assert sp.base.latent_in != sp.base.velocity_out
            assert tuple(sp.base.dims) == (1, 16, 2, 8, 8)
            assert tuple(sp.cond_dims) == (1, 17, 2, 8, 8)
            assert sp.vsr_flags & qf_capi.QF_VSR_STEP_FLAG_COND_IS_HOST
            s_opts = json.loads(sp.options_json.decode("utf-8"))
            assert set(s_opts.keys()) <= {"vsr_tile_index", "vsr_lcsa"}
            assert "seed" not in s_opts
            calls["step"] += 1
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _vae: Any, _p_ptr: Any) -> int:
            raise AssertionError("SeedVR2CausalVaeImpl does not support decode_cond; must call qf_vae_decode")

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            assert not (p.vae_ctx is not None and p.xfm_ctx is not None)
            assert (p.vae_ctx is not None) or (p.xfm_ctx is not None)
            calls["color"] += 1
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            calls["plan"] += 1
            p = p_ptr._obj
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 64
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0 = 0
                r.in_y0 = 0
                r.in_x1 = 32
                r.in_y1 = 32
                r.out_x0 = 0
                r.out_y0 = 0
                r.out_x1 = 64
                r.out_y1 = 64
                r.tile_index = 0
            return qf_capi.QF_OK

    mock_lib = _MockLib()
    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "seedvr2_ema_3b.safetensors")
        vae = os.path.join(tmp, "seedvr2_ema_vae.safetensors")
        _write_safetensors(dit, {})
        _write_safetensors(vae, {})
        (pipe,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            _folder_paths=_stub_folder_paths(tmp),
            _lib=mock_lib,
        )
        assert calls["xfm_create"] == 1 and calls["vae_create"] == 1
        assert int(pipe["_xfm_ctx"].xfm.value) == xfm_handle_val
        assert int(pipe["_vae_ctx"].vae.value) == vae_handle_val

        out_img, _ = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe,
            torch.zeros((2, 32, 32, 3), dtype=torch.float32),
            target_resolution=64,
            batch_size=5,
            color_correction="lab",
            tile_size=64,
            tile_overlap=16,
        )
        assert tuple(out_img.shape) == (2, 64, 64, 3)
        assert calls["sess_begin"] == 1 and calls["sess_end"] == 1
        assert calls["encode"] == 1 and calls["step"] == 1 and calls["decode"] == 1
        assert calls["color"] == 2  # F_chunk=1 streaming across 2 assembled frames
        assert calls["plan"] == 2  # two-pass size query + fill

        # _qf_requires_device_ptrs must fail closed when CUDA is unavailable
        mock_lib._qf_requires_device_ptrs = True
        try:
            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                _assert_raises(
                    RuntimeError,
                    qf_vsr_common.execute_native_vsr_step,
                    mock_lib,
                    xfm_ctx=pipe["_xfm_ctx"],
                    vae_ctx=pipe["_vae_ctx"],
                    tile_rgb=torch.zeros((2, 32, 32, 3), dtype=torch.float32),
                    out_h=64,
                    out_w=64,
                    sigma=1.0,
                    seed=1,
                    arch="seedvr2",
                    torch_mod=torch,
                )
        finally:
            mock_lib._qf_requires_device_ptrs = False

        # Removed forbidden backend alias fails closed
        removed_alias = "".join(chr(c) for c in (113, 102, 97))
        _assert_raises(ValueError, qf_vsr_common.normalize_attention_backend, removed_alias)

        # Verify xfm-only color_fix mutual exclusion arm when vae_ctx is None
        _ = qf_vsr_common.apply_vsr_color_fix_streaming(
            torch.zeros((1, 32, 32, 3), dtype=torch.float32),
            torch.zeros((1, 32, 32, 3), dtype=torch.float32),
            mode="lab",
            lib=mock_lib,
            vae_ctx=None,
            xfm_ctx=ctypes.c_void_p(xfm_handle_val),
            torch_mod=torch,
        )
        assert calls["color"] == 3

        # Invalid session option must fail closed
        _assert_raises(
            ValueError,
            qf_vsr_common.execute_native_vsr_step,
            mock_lib,
            xfm_ctx=pipe["_xfm_ctx"],
            vae_ctx=pipe["_vae_ctx"],
            tile_rgb=torch.zeros((2, 32, 32, 3), dtype=torch.float32),
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=1,
            step_extra_json={"unauthorized_session_key": 1},
            torch_mod=torch,
        )
        # Clear handles safely in test scope
        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None


def test_seedvr2_compute_dtype_sm89_sm75_and_last_error() -> None:
    """SeedVR2 converts ComfyUI float32 inputs to BF16 (SM89) or FP16 (SM75), returns float32, and surfaces last_err."""
    xfm_h, vae_h, sess_h = 0x1211, 0x2211, 0x3211

    class _DTypeSeedVRLib:
        def __init__(self, arch_code: int, *, fail_op: str | None = None, err: bytes = b"") -> None:
            self.arch_code = arch_code
            self.fail_op = fail_op
            self.err = err
            self.dtypes: dict[str, list[Any]] = {"enc": [], "sess": [], "step": [], "dec": []}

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

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            self.dtypes["enc"].append((int(ep.pixels_dtype), int(ep.out_dtype)))
            if self.fail_op == "vae_encode":
                return qf_capi.QF_ERR_INVALID_ARG
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            self.dtypes["dec"].append((int(dp.latent_dtype), int(dp.out_dtype)))
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            self.dtypes["sess"].append(int(bp_ptr._obj.cond_dtype))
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

        def qf_xfm_step_vsr(self, _s: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            self.dtypes["step"].append((int(sp.base.dtype), int(sp.cond_dtype), int(sp.base.context_dtype)))
            if self.fail_op == "step_vsr":
                return qf_capi.QF_ERR_INVALID_ARG
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _vae: Any, _p_ptr: Any) -> int:
            raise AssertionError("SeedVR2CausalVaeImpl does not support decode_cond")

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            self.captured_streams.append(("color_fix", int(p_ptr._obj.producer_stream)))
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
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 32, 32
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_3b.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)
        for arch_code, exp_dt in ((89, qf_capi.QF_DTYPE_BF16), (75, qf_capi.QF_DTYPE_FP16)):
            lib = _DTypeSeedVRLib(arch_code)
            (pipe,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
                "seedvr2_ema_3b.safetensors",
                "seedvr2_ema_vae.safetensors",
                _folder_paths=fp,
                _lib=lib,
            )
            out_img, _ = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
                pipe,
                torch.zeros((2, 32, 32, 3), dtype=torch.float32),
                target_resolution=64,
                batch_size=5,
                color_correction="none",
                tile_size=64,
                tile_overlap=16,
            )
            assert out_img.dtype == torch.float32
            assert lib.dtypes["enc"] == [(exp_dt, exp_dt)]
            assert lib.dtypes["sess"] == [exp_dt]
            assert lib.dtypes["step"] == [(exp_dt, exp_dt, exp_dt)]
            assert lib.dtypes["dec"] == [(exp_dt, exp_dt)]
            pipe["_vae_ctx"].vae = None
            pipe["_xfm_ctx"].xfm = None

        for fail_op, diag in (
            ("step_vsr", b"QF:SEEDVR2_DTI_MIS: input activation dtype mismatch"),
            ("vae_encode", b"QF:SEEDVR2_ENC_ERR: encode dtype mismatch"),
        ):
            lib_err = _DTypeSeedVRLib(89, fail_op=fail_op, err=diag)
            (pipe_err,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
                "seedvr2_ema_3b.safetensors",
                "seedvr2_ema_vae.safetensors",
                _folder_paths=fp,
                _lib=lib_err,
            )
            msg = _assert_raises(
                RuntimeError,
                qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale,
                pipe_err,
                torch.zeros((2, 32, 32, 3), dtype=torch.float32),
                target_resolution=64,
                batch_size=5,
                color_correction="none",
                tile_size=64,
                tile_overlap=16,
            )
            assert diag.decode("utf-8") in msg
            pipe_err["_vae_ctx"].vae = None
            pipe_err["_xfm_ctx"].xfm = None


def test_seedvr2_math_fidelity_euler_denorm_sigma_clamp_and_context() -> None:
    """Verify SeedVR2 seeded noise init, 1-step Euler x_0 = x_T - sigma*v, denorm flag, sigma clamp, and context_emb."""
    xfm_h, vae_h, sess_h = 0x1311, 0x2311, 0x3311

    class _MathLib:
        def __init__(self, v_pred_val: float = 0.25) -> None:
            self.v_pred_val = float(v_pred_val)
            self.captured_xt: list[torch.Tensor] = []
            self.captured_decode_lat: list[torch.Tensor] = []
            self.captured_decode_flags: list[int] = []
            self.captured_sigmas: list[float] = []
            self.captured_bp_max_ctx: list[tuple[int, int, int]] = []
            self.captured_sp_ctx: list[tuple[int, tuple[int, int, int], int, torch.Tensor | None]] = []
            self.captured_streams: list[tuple[str, int]] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = 89
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, ep_ptr: Any) -> int:
            self.captured_streams.append(("vae_encode", int(ep_ptr._obj.producer_stream)))
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            self.captured_streams.append(("vae_decode", int(dp.producer_stream)))
            dims = tuple(int(d) for d in dp.dims)
            n_bytes = int(math.prod(dims)) * 2
            raw = ctypes.string_at(dp.latent_in, n_bytes)
            dec_t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(dims).clone()
            self.captured_decode_lat.append(dec_t)
            self.captured_decode_flags.append(int(dp.flags))
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            bp = bp_ptr._obj
            self.captured_streams.append(("session_begin", int(bp.producer_stream)))
            self.captured_bp_max_ctx.append(tuple(int(d) for d in bp.max_context_dims))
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

        def qf_xfm_step_vsr(self, _s: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            self.captured_streams.append(("step_vsr", int(sp.base.producer_stream)))
            dims = tuple(int(d) for d in sp.base.dims)
            n_bytes = int(math.prod(dims)) * 2
            raw_in = ctypes.string_at(sp.base.latent_in, n_bytes)
            xt = torch.frombuffer(bytearray(raw_in), dtype=torch.bfloat16).reshape(dims).clone()
            self.captured_xt.append(xt)
            self.captured_sigmas.append(float(sp.base.sigma))

            ctx_ptr = int(sp.base.context or 0)
            ctx_dims = tuple(int(d) for d in sp.base.context_dims)
            ctx_t: torch.Tensor | None = None
            if ctx_ptr:
                c_bytes = int(math.prod(ctx_dims)) * 2
                raw_ctx = ctypes.string_at(ctx_ptr, c_bytes)
                ctx_t = torch.frombuffer(bytearray(raw_ctx), dtype=torch.bfloat16).reshape(ctx_dims).clone()
            self.captured_sp_ctx.append((ctx_ptr, ctx_dims, int(sp.base.context_dtype), ctx_t))

            # Populate velocity_out deterministically: v_pred = v_pred_val + 0.1 * xt
            v_pred = (self.v_pred_val + 0.1 * xt.float()).to(dtype=torch.bfloat16).contiguous()
            v_bytes = v_pred.view(torch.uint8).numpy().tobytes()
            ctypes.memmove(sp.base.velocity_out, v_bytes, len(v_bytes))
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _vae: Any, _p_ptr: Any) -> int:
            raise AssertionError("SeedVR2 must not invoke qf_vae_decode_cond")

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            self.captured_streams.append(("color_fix", int(p_ptr._obj.producer_stream)))
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, _p: Any) -> int:
            return qf_capi.QF_OK

    import math

    # 1) Seeded Gaussian noise + 1-step Euler denoising + APPLY_LATENT_DENORM + deterministic seeds
    mlib = _MathLib(v_pred_val=0.375)
    tile = torch.zeros((2, 32, 32, 3), dtype=torch.float32)
    qf_vsr_common.execute_native_vsr_step(
        mlib,
        xfm_ctx=ctypes.c_void_p(xfm_h),
        vae_ctx=ctypes.c_void_p(vae_h),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=0.8,
        seed=42,
        arch="seedvr2",
        torch_mod=torch,
    )
    assert len(mlib.captured_xt) == 1
    xt_42 = mlib.captured_xt[0]
    assert float(xt_42.float().abs().max().item()) > 0.5
    gen_exp = torch.Generator(device="cpu").manual_seed(42)
    exp_xt_42 = torch.randn(xt_42.shape, generator=gen_exp, dtype=torch.float32).to(dtype=torch.bfloat16)
    assert torch.equal(xt_42, exp_xt_42)
    assert abs(mlib.captured_sigmas[0] - 0.8) < 1e-6
    assert mlib.captured_decode_flags[0] & qf_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM
    assert mlib.captured_streams[:4] == [
        ("vae_encode", 0),
        ("session_begin", 0),
        ("step_vsr", 0),
        ("vae_decode", 0),
    ]

    exp_v_42 = (0.375 + 0.1 * xt_42.float()).to(dtype=torch.bfloat16)
    exp_x0_42 = (xt_42.float() - 0.8 * exp_v_42.float()).to(dtype=torch.bfloat16)
    assert torch.equal(mlib.captured_decode_lat[0], exp_x0_42)

    # Different seed yields different x_T, and sigma > 1.0 clamps sp.base.sigma to 1.0 while scaling x_T
    qf_vsr_common.execute_native_vsr_step(
        mlib,
        xfm_ctx=ctypes.c_void_p(xfm_h),
        vae_ctx=ctypes.c_void_p(vae_h),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.6,
        seed=99,
        arch="seedvr2",
        torch_mod=torch,
    )
    xt_99_scaled = mlib.captured_xt[1]
    assert not torch.equal(xt_99_scaled, xt_42)
    assert abs(mlib.captured_sigmas[1] - 1.0) < 1e-6, "sigma > 1.0 must clamp sp.base.sigma to 1.0"
    gen_99 = torch.Generator(device="cpu").manual_seed(99)
    exp_xt_99 = (torch.randn(xt_99_scaled.shape, generator=gen_99, dtype=torch.float32) * 1.6).to(dtype=torch.bfloat16)
    assert torch.equal(xt_99_scaled, exp_xt_99)
    exp_v_99 = (0.375 + 0.1 * xt_99_scaled.float()).to(dtype=torch.bfloat16)
    exp_x0_99 = (xt_99_scaled.float() - 1.0 * exp_v_99.float()).to(dtype=torch.bfloat16)
    assert torch.equal(mlib.captured_decode_lat[1], exp_x0_99)

    # 2) Optional context_emb (2D [L, 5120] and 3D [1, L, 5120]) sets bp.max_context_dims and sp.base.context
    ctx_2d = torch.randn((7, 5120), dtype=torch.float32)
    qf_vsr_common.execute_native_vsr_step(
        mlib,
        xfm_ctx=ctypes.c_void_p(xfm_h),
        vae_ctx=ctypes.c_void_p(vae_h),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=42,
        arch="seedvr2",
        context_emb=ctx_2d,
        torch_mod=torch,
    )
    assert mlib.captured_bp_max_ctx[0] == (0, 0, 0)
    assert mlib.captured_bp_max_ctx[2] == (1, 7, 5120)
    cptr, cdims, cdt, ct = mlib.captured_sp_ctx[2]
    assert cptr != 0 and cdims == (1, 7, 5120) and cdt == qf_capi.QF_DTYPE_BF16
    assert ct is not None and torch.equal(ct, ctx_2d.unsqueeze(0).to(dtype=torch.bfloat16))

    ctx_3d = torch.randn((1, 5, 5120), dtype=torch.float32)
    qf_vsr_common.execute_native_vsr_step(
        mlib,
        xfm_ctx=ctypes.c_void_p(xfm_h),
        vae_ctx=ctypes.c_void_p(vae_h),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=42,
        arch="seedvr2",
        context_emb=ctx_3d,
        torch_mod=torch,
    )
    assert mlib.captured_bp_max_ctx[3] == (1, 5, 5120)
    assert mlib.captured_sp_ctx[3][1] == (1, 5, 5120)

    # 3) Negative tests: invalid sigma and invalid context_emb fail closed
    for bad_sig in (-0.1, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            qf_vsr_common.execute_native_vsr_step,
            mlib,
            xfm_ctx=ctypes.c_void_p(xfm_h),
            vae_ctx=ctypes.c_void_p(vae_h),
            tile_rgb=tile,
            out_h=64,
            out_w=64,
            sigma=bad_sig,
            seed=42,
            arch="seedvr2",
            torch_mod=torch,
        )
    for bad_ctx in (
        torch.randn((7, 4096), dtype=torch.float32),
        torch.randn((1, 1, 7, 5120), dtype=torch.float32),
        torch.full((4, 5120), float("nan"), dtype=torch.float32),
    ):
        _assert_raises(
            ValueError,
            qf_vsr_common.execute_native_vsr_step,
            mlib,
            xfm_ctx=ctypes.c_void_p(xfm_h),
            vae_ctx=ctypes.c_void_p(vae_h),
            tile_rgb=tile,
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=42,
            arch="seedvr2",
            context_emb=bad_ctx,
            torch_mod=torch,
        )


def test_seedvr2_vae_tiling_session_hoisting_and_batched_gpu_color_fix() -> None:
    """T33: SeedVR2 VAE tiling passthrough, hoisted corner-tile session reuse, dynamic opt stripping, batched GPU color_fix."""
    xfm_h, vae_h, sess_h = 0x1411, 0x2411, 0x3411

    class _HoistSeedVRLib:
        def __init__(self, *, multi_tile: bool = True, fail_step_at: int | None = None) -> None:
            self.multi_tile = multi_tile
            self.fail_step_at = fail_step_at
            self.enc_tiles: list[tuple[int, int, int]] = []
            self.dec_tiles: list[tuple[int, int, int]] = []
            self.bp_wh: list[tuple[int, int]] = []
            self.bp_opts: list[dict[str, Any]] = []
            self.sp_opts: list[dict[str, Any]] = []
            self.cfg_keys: list[int] = []
            self.sess_begin = 0
            self.sess_end = 0
            self.step_count = 0

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"injected SeedVR2 step failure"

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

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            self.enc_tiles.append((int(ep.tile_h), int(ep.tile_w), int(ep.tile_overlap)))
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            self.dec_tiles.append((int(dp.tile_h), int(dp.tile_w), int(dp.tile_overlap)))
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_ptr: Any, out_s: Any) -> int:
            bp = bp_ptr._obj
            self.sess_begin += 1
            self.bp_wh.append((int(bp.width), int(bp.height)))
            self.bp_opts.append(json.loads(bp.options_json.decode("utf-8")) if bp.options_json else {})
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.sess_end += 1
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_vsr_common.QFStepVsrParams:
            return qf_vsr_common.QFStepVsrParams(struct_size=ctypes.sizeof(qf_vsr_common.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            self.step_count += 1
            self.cfg_keys.append(int(sp.base.cfg_context_key))
            self.sp_opts.append(json.loads(sp.options_json.decode("utf-8")) if sp.options_json else {})
            if self.fail_step_at is not None and self.step_count == self.fail_step_at:
                return qf_capi.QF_ERR_BACKEND
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            raise AssertionError("SeedVR2 must not call qf_vae_decode_cond")

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if self.multi_tile:
                # 4 tiles with smaller right/bottom corner tiles (128x128, 64x128, 128x64, 64x64) -> 192x192
                specs = [
                    (0, 0, 128, 128, 0, 0, 64, 64, 0),
                    (128, 0, 192, 128, 64, 0, 96, 64, 1),
                    (0, 128, 128, 192, 0, 64, 64, 96, 2),
                    (128, 128, 192, 192, 64, 64, 96, 96, 3),
                ]
            else:
                specs = [(0, 0, 64, 64, 0, 0, 32, 32, 0)]
            p.out_num_tiles[0] = len(specs)
            p.out_eff_tile_h[0] = specs[0][3]
            p.out_eff_tile_w[0] = specs[0][2]
            if p.out_tiles_cap >= len(specs):
                for idx, (ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1, tid) in enumerate(specs):
                    r = p.out_tiles[idx]
                    r.in_x0, r.in_y0, r.in_x1, r.in_y1 = ix0, iy0, ix1, iy1
                    r.out_x0, r.out_y0, r.out_x1, r.out_y1 = ox0, oy0, ox1, oy1
                    r.tile_index = tid
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_3b.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)

        # 1) 4-tile upscale with smaller corner tiles -> ep.tile_h=512/ov=64, dp.tile_h=64/ov=8, session_begin=1, session_end=1
        hlib = _HoistSeedVRLib(multi_tile=True)
        (pipe,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=hlib,
        )
        out_4t, _ = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe,
            torch.zeros((5, 96, 96, 3), dtype=torch.float32),
            target_resolution=192,
            batch_size=5,
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_4t.shape) == (5, 192, 192, 3)
        assert hlib.enc_tiles == [(512, 512, 64)] * 4
        assert hlib.dec_tiles == [(64, 64, 8)] * 4
        assert hlib.sess_begin == 1 and hlib.sess_end == 1 and hlib.step_count == 4
        assert hlib.bp_wh == [(128, 128)]
        assert hlib.cfg_keys == [42, 42, 42, 42]
        assert "vsr_tile_index" not in hlib.bp_opts[0] and "vsr_lcsa" not in hlib.bp_opts[0]
        assert [o["vsr_tile_index"] for o in hlib.sp_opts] == [0, 1, 2, 3]

        # Direct vsr_session_scope with dynamic vsr_lcsa + vsr_tile_index stripped from bp.options_json
        hlib2 = _HoistSeedVRLib(multi_tile=False)
        with qf_vsr_common.vsr_session_scope(max_tile_w=128, max_tile_h=128, low_vram_mode=False):
            for tid, (tw, th) in enumerate(((128, 128), (64, 128), (128, 64), (64, 64))):
                qf_vsr_common.execute_native_vsr_step(
                    hlib2,
                    xfm_ctx=pipe["_xfm_ctx"],
                    vae_ctx=pipe["_vae_ctx"],
                    tile_rgb=torch.zeros((5, th // 2, tw // 2, 3), dtype=torch.float32),
                    out_h=th,
                    out_w=tw,
                    sigma=1.0,
                    seed=42,
                    arch="seedvr2",
                    tile_index=tid,
                    step_extra_json={"vsr_lcsa": {"topk_ratio": 2.0 + tid}},
                    torch_mod=torch,
                )
        assert hlib2.sess_begin == 1 and hlib2.sess_end == 1 and hlib2.step_count == 4
        assert "vsr_tile_index" not in hlib2.bp_opts[0] and "vsr_lcsa" not in hlib2.bp_opts[0]
        assert all("vsr_lcsa" in o and "vsr_tile_index" in o for o in hlib2.sp_opts)

        # 2) Multi-chunk SeedVR2 upscale (F=10, batch_size=5 -> 2 chunks) reuses 1 hoisted session across chunks
        hlib_mc = _HoistSeedVRLib(multi_tile=False)
        (pipe_mc,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=hlib_mc,
        )
        out_mc, _ = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe_mc,
            torch.zeros((10, 32, 32, 3), dtype=torch.float32),
            target_resolution=64,
            batch_size=5,
            color_correction="none",
            tile_size=64,
            tile_overlap=0,
        )
        assert tuple(out_mc.shape) == (10, 64, 64, 3)
        assert hlib_mc.sess_begin == 1 and hlib_mc.sess_end == 1 and hlib_mc.step_count == 2
        assert hlib_mc.cfg_keys == [42, 43], (
            f"Multi-chunk SeedVR2 must advance seed per 5-frame batch (0->42, 1->43), got {hlib_mc.cfg_keys}"
        )

        # 3) Exception inside hoisted session closes session cleanly with zero leaks
        hlib_err = _HoistSeedVRLib(multi_tile=True, fail_step_at=2)
        (pipe_err,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=hlib_err,
        )
        _assert_raises(
            RuntimeError,
            qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale,
            pipe_err,
            torch.zeros((5, 96, 96, 3), dtype=torch.float32),
            target_resolution=192,
            batch_size=5,
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert hlib_err.sess_begin == 1 and hlib_err.sess_end == 1

        # 4) Batched GPU apply_vsr_color_fix_streaming (F_batch > 1, 0 HOST flags) + NaN/bad-mode negative controls
        cf_calls: list[tuple[tuple[int, ...], int, int]] = []

        class _GpuColorLib(_HoistSeedVRLib):
            def qf_vsr_color_fix(self, p_ptr: Any) -> int:
                p = p_ptr._obj
                cf_calls.append((tuple(int(d) for d in p.dims), int(p.flags), int(p.producer_stream)))
                return qf_capi.QF_OK

        class _FakeCudaBuf:
            def __init__(self, t: torch.Tensor, dev: Any) -> None:
                self._t = t
                self.shape = t.shape
                self.ndim = t.ndim
                self.dtype = t.dtype
                self.device = dev

            def __getitem__(self, idx: Any) -> "_FakeCudaBuf":
                return _FakeCudaBuf(self._t[idx], self.device)

            def __setitem__(self, idx: Any, val: Any) -> None:
                self._t[idx] = val._t if isinstance(val, _FakeCudaBuf) else val

            def clone(self) -> "_FakeCudaBuf":
                return _FakeCudaBuf(self._t.clone(), self.device)

            def contiguous(self) -> "_FakeCudaBuf":
                return self

            def data_ptr(self) -> int:
                return int(self._t.data_ptr())

            def numel(self) -> int:
                return int(self._t.numel())

            def element_size(self) -> int:
                return int(self._t.element_size())

            def to(self, *a: Any, **kw: Any) -> "_FakeCudaBuf":
                dev = kw.get("device", self.device)
                return _FakeCudaBuf(self._t, dev)

        class _FakeCudaTorch:
            Tensor = _FakeCudaBuf
            float32 = torch.float32
            float16 = torch.float16
            bfloat16 = torch.bfloat16

            class cuda:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def current_stream(_d: Any) -> Any:
                    return SimpleNamespace(cuda_stream=0xABCD1234)

            @staticmethod
            def device(kind: str, idx: int | None = None) -> Any:
                return SimpleNamespace(type=kind, index=idx)

            @staticmethod
            def zeros_like(buf: _FakeCudaBuf) -> _FakeCudaBuf:
                return _FakeCudaBuf(torch.zeros_like(buf._t), buf.device)

        dev0 = SimpleNamespace(type="cuda", index=0)
        src_cuda = _FakeCudaBuf(torch.zeros((4, 64, 64, 3), dtype=torch.float32), dev0)
        ref_cuda = _FakeCudaBuf(torch.zeros((4, 64, 64, 3), dtype=torch.float32), dev0)
        qf_vsr_common.apply_vsr_color_fix_streaming(
            src_cuda,
            ref_cuda,
            mode="lab",
            lib=_GpuColorLib(),
            vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(vae_h), device_id=0),
            torch_mod=_FakeCudaTorch,
        )
        assert len(cf_calls) == 1
        dims_seen, flags_seen, stream_seen = cf_calls[0]
        assert dims_seen == (1, 4, 64, 64, 3), f"Expected batched F_batch=4, got {dims_seen}"
        assert flags_seen == qf_capi.QF_VSR_COLOR_FLAG_LAYOUT_BTHWC, f"Expected 0 HOST flags, got {flags_seen:#x}"
        assert stream_seen == 0xABCD1234

        # (4b) Low-VRAM color_fix clamps F_batch=1 on CUDA to eliminate multi-frame peak VRAM spike
        cf_calls.clear()
        qf_vsr_common.apply_vsr_color_fix_streaming(
            src_cuda,
            ref_cuda,
            mode="lab",
            lib=_GpuColorLib(),
            vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(vae_h), device_id=0),
            torch_mod=_FakeCudaTorch,
            is_low_vram=True,
        )
        assert len(cf_calls) == 4, f"Expected is_low_vram=True F_batch=1 across 4 frames, got {cf_calls}"
        assert all(d == (1, 1, 64, 64, 3) for d, _, _ in cf_calls), f"Unexpected is_low_vram color_fix dims: {cf_calls}"

        # Negative controls: NaN src/ref and invalid mode fail closed with ValueError
        nan_src = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
        nan_src[0, 0, 0, 0] = float("nan")
        ok_ref = torch.zeros((2, 16, 16, 3), dtype=torch.float32)
        _assert_raises(ValueError, qf_vsr_common.apply_vsr_color_fix_streaming, nan_src, ok_ref, mode="lab", torch_mod=torch)
        _assert_raises(ValueError, qf_vsr_common.apply_vsr_color_fix_streaming, ok_ref, nan_src, mode="lab", torch_mod=torch)
        _assert_raises(ValueError, qf_vsr_common.apply_vsr_color_fix_streaming, ok_ref, ok_ref, mode="invalid_color", torch_mod=torch)

        for p in (pipe, pipe_mc, pipe_err):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_mutation_session_key_frame_dtype_isolation() -> None:
    """T34 (Mutation M-PY1): changing frame count t or compute_qf_dtype forces a fresh session; mutating key goes RED."""
    xfm_h, vae_h, sess_h = 0x1511, 0x2511, 0x3511

    class _KeyIsoLib:
        def __init__(self, arch_code: int = 89) -> None:
            self.arch_code = arch_code
            self.sess_begin = 0
            self.sess_end = 0

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = int(self.arch_code)
            return qf_capi.QF_OK

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, _ep: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, _dp: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            self.sess_begin += 1
            out_s._obj.value = sess_h + self.sess_begin
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.sess_end += 1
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

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, _p: Any) -> int:
            return qf_capi.QF_OK

    # 1) Frame count change (t=5 -> t=9) must reopen session (session_begin == 2, session_end == 2)
    lib_t = _KeyIsoLib(arch_code=89)
    with qf_vsr_common.vsr_session_scope(max_tile_w=64, max_tile_h=64):
        for n_f in (5, 9):
            qf_vsr_common.execute_native_vsr_step(
                lib_t,
                xfm_ctx=ctypes.c_void_p(xfm_h),
                vae_ctx=ctypes.c_void_p(vae_h),
                tile_rgb=torch.zeros((n_f, 32, 32, 3), dtype=torch.float32),
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="seedvr2",
                torch_mod=torch,
            )
    assert lib_t.sess_begin == 2 and lib_t.sess_end == 2

    # 2) Compute dtype change (BF16 SM89 -> FP16 SM75) must reopen session (session_begin == 2, session_end == 2)
    lib_dt = _KeyIsoLib(arch_code=89)
    with qf_vsr_common.vsr_session_scope(max_tile_w=64, max_tile_h=64):
        for ac in (89, 75):
            lib_dt.arch_code = ac
            qf_vsr_common.execute_native_vsr_step(
                lib_dt,
                xfm_ctx=ctypes.c_void_p(xfm_h),
                vae_ctx=ctypes.c_void_p(vae_h),
                tile_rgb=torch.zeros((5, 32, 32, 3), dtype=torch.float32),
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="seedvr2",
                torch_mod=torch,
            )
    assert lib_dt.sess_begin == 2 and lib_dt.sess_end == 2

    # 3) Executable Mutation M-PY1: omitting int(t) or int(compute_qf_dtype) from reuse_key causes assert == 2 to FAIL
    common_path = os.path.join(REPO_ROOT, "qf_internal", "vsr", "execute_step.py")
    with open(common_path, encoding="utf-8") as fh:
        common_src = fh.read()

    for replacements, run_kind in (
        (
            [
                ('sess_opts = _qfe.validate_session_options({"num_frames": sess_t_lat}, lib=lib)', 'sess_opts = _qfe.validate_session_options({}, lib=lib)'),
                ("        int(t),\n        int(compute_qf_dtype),", "        0,\n        int(compute_qf_dtype),"),
            ],
            "frames",
        ),
        (
            [
                ("        int(t),\n        int(compute_qf_dtype),", "        int(t),\n        0,"),
            ],
            "dtype",
        ),
    ):
        mut_src = common_src
        for old_tok, new_tok in replacements:
            assert old_tok in mut_src, f"Mutation anchor missing in qf_vsr_common.py: {old_tok!r}"
            mut_src = mut_src.replace(old_tok, new_tok, 1)
        ns: dict[str, Any] = {
            "__file__": common_path,
            "__name__": "_mut_qf_vsr_common",
            "__package__": "qf_internal.vsr",
        }
        exec(compile(mut_src, common_path, "exec"), ns)  # noqa: S102
        mlib = _KeyIsoLib(arch_code=89)
        with qf_vsr_common.vsr_session_scope(max_tile_w=64, max_tile_h=64):
            if run_kind == "frames":
                for n_f in (5, 9):
                    ns["execute_native_vsr_step"](
                        mlib,
                        xfm_ctx=ctypes.c_void_p(xfm_h),
                        vae_ctx=ctypes.c_void_p(vae_h),
                        tile_rgb=torch.zeros((n_f, 32, 32, 3), dtype=torch.float32),
                        out_h=64,
                        out_w=64,
                        sigma=1.0,
                        seed=42,
                        arch="seedvr2",
                        torch_mod=torch,
                    )
            else:
                for ac in (89, 75):
                    mlib.arch_code = ac
                    ns["execute_native_vsr_step"](
                        mlib,
                        xfm_ctx=ctypes.c_void_p(xfm_h),
                        vae_ctx=ctypes.c_void_p(vae_h),
                        tile_rgb=torch.zeros((5, 32, 32, 3), dtype=torch.float32),
                        out_h=64,
                        out_w=64,
                        sigma=1.0,
                        seed=42,
                        arch="seedvr2",
                        torch_mod=torch,
                    )
        assert mlib.sess_begin == 1, f"Mutation M-PY1 ({run_kind}) must falsely reuse session (got {mlib.sess_begin})"


def test_color_fix_multigpu_device_and_oversized_frame_fallback() -> None:
    """T45: apply_vsr_color_fix_streaming aligns to vae_ctx/xfm_ctx device_id and guards >256M single frames against CA_VCF_VOL."""
    queried_stream_devs: list[Any] = []
    moved_devices: list[tuple[str, Any]] = []
    native_cf_calls: list[dict[str, Any]] = []

    class _MgpuColorLib:
        def __init__(self, *, forbid_native: bool = False) -> None:
            self.forbid_native = forbid_native

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"CA_VCF_VOL"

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

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            if self.forbid_native:
                raise AssertionError("qf_vsr_color_fix must not be invoked for oversized >256M single frame (CA_VCF_VOL)")
            p = p_ptr._obj
            native_cf_calls.append(
                {
                    "dims": tuple(int(d) for d in p.dims),
                    "flags": int(p.flags),
                    "stream": int(p.producer_stream),
                }
            )
            return qf_capi.QF_OK

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, _p: Any) -> int:
            return qf_capi.QF_OK

    class _TrackedCudaBuf:
        def __init__(self, t: torch.Tensor, dev: Any, tag: str = "") -> None:
            self._t = t
            self.shape = t.shape
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.device = dev
            self.tag = tag

        def __getitem__(self, idx: Any) -> "_TrackedCudaBuf":
            return _TrackedCudaBuf(self._t[idx], self.device, self.tag)

        def __setitem__(self, idx: Any, val: Any) -> None:
            self._t[idx] = val._t if isinstance(val, _TrackedCudaBuf) else val

        def clone(self) -> "_TrackedCudaBuf":
            return _TrackedCudaBuf(self._t.clone(), self.device, self.tag)

        def contiguous(self) -> "_TrackedCudaBuf":
            return self

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

        def element_size(self) -> int:
            return int(self._t.element_size())

        def to(self, *a: Any, **kw: Any) -> "_TrackedCudaBuf":
            dev = kw.get("device", a[0] if a else self.device)
            moved_devices.append((self.tag, (getattr(dev, "type", None), getattr(dev, "index", None))))
            return _TrackedCudaBuf(self._t, dev, self.tag)

    class _MgpuCudaTorch:
        Tensor = _TrackedCudaBuf
        float32 = torch.float32
        float16 = torch.float16
        bfloat16 = torch.bfloat16

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def current_stream(dev: Any) -> Any:
                queried_stream_devs.append((getattr(dev, "type", None), getattr(dev, "index", None)))
                return SimpleNamespace(cuda_stream=0x1000 + int(getattr(dev, "index", 0) or 0))

        @staticmethod
        def device(kind: str, idx: int | None = None) -> Any:
            return SimpleNamespace(type=kind, index=idx)

        @staticmethod
        def zeros_like(buf: _TrackedCudaBuf) -> _TrackedCudaBuf:
            return _TrackedCudaBuf(torch.zeros_like(buf._t), buf.device, "dst")

    # Arm 1a: src/ref on cuda:0, vae_ctx on device_id=1 -> aligned to cuda:1 with 0 HOST flags
    dev0 = SimpleNamespace(type="cuda", index=0)
    src_t = _TrackedCudaBuf(torch.zeros((2, 32, 32, 3), dtype=torch.float32), dev0, "src")
    ref_t = _TrackedCudaBuf(torch.zeros((2, 32, 32, 3), dtype=torch.float32), dev0, "ref")
    qf_vsr_common.apply_vsr_color_fix_streaming(
        src_t,
        ref_t,
        mode="lab",
        lib=_MgpuColorLib(),
        vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(0x2222), device_id=1),
        torch_mod=_MgpuCudaTorch,
    )
    assert ("src", ("cuda", 1)) in moved_devices and ("ref", ("cuda", 1)) in moved_devices
    assert queried_stream_devs == [("cuda", 1)]
    assert native_cf_calls[-1]["flags"] == qf_capi.QF_VSR_COLOR_FLAG_LAYOUT_BTHWC
    assert native_cf_calls[-1]["stream"] == 0x1001

    # Arm 1b: vae_ctx=None, xfm_ctx on device_id=2 -> aligned to cuda:2
    queried_stream_devs.clear()
    moved_devices.clear()
    qf_vsr_common.apply_vsr_color_fix_streaming(
        src_t,
        ref_t,
        mode="wavelet",
        lib=_MgpuColorLib(),
        vae_ctx=None,
        xfm_ctx=SimpleNamespace(xfm=ctypes.c_void_p(0x1111), device_id=2),
        torch_mod=_MgpuCudaTorch,
    )
    assert ("src", ("cuda", 2)) in moved_devices and ("ref", ("cuda", 2)) in moved_devices
    assert queried_stream_devs == [("cuda", 2)]
    assert native_cf_calls[-1]["stream"] == 0x1002

    # Arm 2: Single frame exceeding color_fix_max_elements (256M) safely falls back to _color_fix_frame_torch (0 CA_VCF_VOL)
    orig_limits = qf_vsr_common.vsr_limits
    try:
        qf_vsr_common.vsr_limits = lambda: orig_limits()._replace(color_fix_max_elements=100)
        src_big = torch.rand((1, 16, 16, 3), dtype=torch.float32)  # 768 > 100 simulates >256M single frame
        ref_big = torch.rand((1, 16, 16, 3), dtype=torch.float32)
        got_fb = qf_vsr_common.apply_vsr_color_fix_streaming(
            src_big,
            ref_big,
            mode="adain",
            fidelity_blend=0.75,
            lib=_MgpuColorLib(forbid_native=True),
            vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(0x2222), device_id=0),
            torch_mod=torch,
        )
        exp_fb = qf_vsr_common._color_fix_frame_torch(  # noqa: SLF001
            src_big[0],
            ref_big[0],
            mode="adain",
            luminance_weight=0.8,
            fidelity_blend=0.75,
            wavelet_levels=5,
            torch_mod=torch,
        )
        assert tuple(got_fb.shape) == (1, 16, 16, 3)
        assert torch.isfinite(got_fb).all()
        assert torch.allclose(got_fb[0], exp_fb, atol=1e-6)
    finally:
        qf_vsr_common.vsr_limits = orig_limits


def test_6gb_stage_unload_vram_zero_and_no_vae_unload() -> None:
    """T46: 6 GB releases VAE after encode, DiT after step, DiT+VAE before streaming F_batch=1 color_fix, + host decode."""
    xfm_h, vae_h, sess_h = 0x1611, 0x2611, 0x3611

    class _SixGbSeedVRLib:
        def __init__(self) -> None:
            self.events: list[Any] = []
            self.vae_unload_calls = 0
            self.dec_flags: list[int] = []
            self.cf_dims: list[tuple[int, ...]] = []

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

        def qf_xfm_unload_vram(self, _x: Any, bytes_requested: Any, out_freed: Any) -> int:
            req_val = int(getattr(bytes_requested, "value", bytes_requested))
            self.events.append(("xfm_unload", req_val))
            if out_freed is not None:
                out_freed._obj.value = 128 * 1024 * 1024
            return qf_capi.QF_OK

        def qf_vae_unload_vram(self, _v: Any, bytes_requested: Any, _out_freed: Any) -> int:
            self.vae_unload_calls += 1
            self.events.append(("vae_unload", int(getattr(bytes_requested, "value", bytes_requested))))
            return qf_capi.QF_OK

        def qf_default_vae_create_params(self) -> qf_engine._QFVaeCreateParams:
            return qf_engine._QFVaeCreateParams(struct_size=ctypes.sizeof(qf_engine._QFVaeCreateParams))

        def qf_vae_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, _ep: Any) -> int:
            self.events.append("vae_encode")
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, dp_ptr: Any) -> int:
            self.dec_flags.append(int(dp_ptr._obj.flags))
            self.events.append("vae_decode")
            return qf_capi.QF_OK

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
            raise AssertionError("SeedVR2 must not invoke qf_vae_decode_cond")

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            self.cf_dims.append(tuple(int(d) for d in p.dims))
            self.events.append("color_fix")
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            specs = [
                (0, 0, 64, 64, 0, 0, 32, 32, 0),
                (64, 0, 128, 64, 32, 0, 64, 32, 1),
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
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_3b.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)

        slib = _SixGbSeedVRLib()
        (pipe_6g,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=5325,  # ~5.2 GiB <= 7 GiB low_vram_mode
            _folder_paths=fp,
            _lib=slib,
        )
        out_6g, _ = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe_6g,
            torch.zeros((5, 32, 64, 3), dtype=torch.float32),
            target_resolution=64,
            batch_size=5,
            color_correction="none",
            tile_size=64,
            tile_overlap=0,
        )
        assert tuple(out_6g.shape) == (5, 64, 128, 3)
        assert slib.vae_unload_calls == 2, (
            f"Expected 6 GB SeedVR2 post-encode qf_vae_unload_vram per tile (2), got {slib.vae_unload_calls}"
        )
        expected_tile_seq = [
            "vae_encode",
            ("vae_unload", qf_capi.QF_UINT64_MAX),
            "session_begin",
            "step_vsr",
            "session_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
            "vae_decode",
        ]
        assert slib.events == expected_tile_seq * 2, f"Unexpected 6 GB event order: {slib.events}"

        # Arm 1b: 6 GB with color_correction='lab' pre-unloads DiT & VAE before streaming color_fix
        slib.events.clear()
        slib.vae_unload_calls = 0
        out_6g_cf, _ = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe_6g,
            torch.zeros((2, 32, 64, 3), dtype=torch.float32),
            target_resolution=64,
            batch_size=5,
            color_correction="lab",
            tile_size=64,
            tile_overlap=0,
        )
        assert tuple(out_6g_cf.shape) == (2, 64, 128, 3)
        assert slib.events == (
            expected_tile_seq * 2
            + [("xfm_unload", qf_capi.QF_UINT64_MAX), ("vae_unload", qf_capi.QF_UINT64_MAX), "color_fix", "color_fix"]
        ), f"Unexpected 6 GB color_fix stage unload sequence: {slib.events}"

        # Arm 1c: High-VRAM preserves 0 vae_unload & 0 xfm_unload (zero overhead outside low_vram_mode)
        slib_hi = _SixGbSeedVRLib()
        (pipe_hi_cf,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=slib_hi,
        )
        qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe_hi_cf,
            torch.zeros((2, 32, 64, 3), dtype=torch.float32),
            target_resolution=64,
            batch_size=5,
            color_correction="lab",
            tile_size=64,
            tile_overlap=0,
        )
        assert slib_hi.vae_unload_calls == 0
        assert not any(isinstance(e, tuple) and e[0] == "xfm_unload" for e in slib_hi.events)

        # Arm 1d: seedvr2_causal3d uses host-streamed FP32 output (pin_memory=False) strictly under is_low_vram=True
        host_pin_req: list[bool] = []
        cuda_dev_s = SimpleNamespace(type="cuda", index=0)
        cpu_dev_s = SimpleNamespace(type="cpu", index=None)

        class _HostSeedTensor:
            def __init__(self, t: torch.Tensor, dev: Any, pinned: bool = False) -> None:
                self._t = t
                self.shape = t.shape
                self.ndim = t.ndim
                self.dtype = t.dtype
                self.device = dev
                self.pinned = pinned

            def data_ptr(self) -> int:
                return int(self._t.data_ptr())

            def numel(self) -> int:
                return int(self._t.numel())

            def element_size(self) -> int:
                return int(self._t.element_size())

            def contiguous(self) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.contiguous(), self.device, self.pinned)

            def reshape(self, *shape: int) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.reshape(*shape), self.device, self.pinned)

            def view(self, *shape: int) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.view(*shape), self.device, self.pinned)

            def squeeze(self, *args: Any) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.squeeze(*args), self.device, self.pinned)

            def clone(self) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.clone(), self.device, self.pinned)

            def clamp(self, min: float | None = None, max: float | None = None) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.clamp(min=min, max=max), self.device, self.pinned)

            def float(self) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.float(), self.device, self.pinned)

            def permute(self, *dims: int) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.permute(*dims), self.device, self.pinned)

            def unsqueeze(self, dim: int) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t.unsqueeze(dim), self.device, self.pinned)

            def to(self, device: Any = None, dtype: Any = None) -> "_HostSeedTensor":
                new_dev = self.device
                if device is not None:
                    new_dev = (
                        cuda_dev_s
                        if (isinstance(device, str) and device.startswith("cuda")) or getattr(device, "type", None) == "cuda"
                        else cpu_dev_s
                    )
                new_dt = dtype if dtype is not None else self.dtype
                return _HostSeedTensor(self._t.to(dtype=new_dt), new_dev, self.pinned)

            def __getitem__(self, idx: Any) -> "_HostSeedTensor":
                return _HostSeedTensor(self._t[idx], self.device, self.pinned)

            def __mul__(self, v: Any) -> "_HostSeedTensor":
                raw = v._t if isinstance(v, _HostSeedTensor) else v
                return _HostSeedTensor(self._t * raw, self.device, self.pinned)

            def __rmul__(self, v: Any) -> "_HostSeedTensor":
                raw = v._t if isinstance(v, _HostSeedTensor) else v
                return _HostSeedTensor(raw * self._t, self.device, self.pinned)

            def __sub__(self, v: Any) -> "_HostSeedTensor":
                raw = v._t if isinstance(v, _HostSeedTensor) else v
                return _HostSeedTensor(self._t - raw, self.device, self.pinned)

            def __rsub__(self, v: Any) -> "_HostSeedTensor":
                raw = v._t if isinstance(v, _HostSeedTensor) else v
                return _HostSeedTensor(raw - self._t, self.device, self.pinned)

        class _HostSeedTorchShim:
            Tensor = _HostSeedTensor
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
                    return None

            class nn:
                class functional:
                    @staticmethod
                    def interpolate(x: Any, size: Any = None, mode: str = "bicubic", align_corners: bool = False) -> Any:
                        raw = x._t if isinstance(x, _HostSeedTensor) else x
                        out_t = torch.nn.functional.interpolate(
                            raw.float() if raw.dtype != torch.float32 else raw,
                            size=size,
                            mode=mode,
                            align_corners=align_corners,
                        ).to(dtype=raw.dtype)
                        return _HostSeedTensor(out_t, x.device if isinstance(x, _HostSeedTensor) else cpu_dev_s)

            @staticmethod
            def device(kind: str, idx: int | None = None) -> Any:
                return cuda_dev_s if kind == "cuda" else cpu_dev_s

            @staticmethod
            def empty(shape: tuple[int, ...], dtype: Any = None, device: Any = None, pin_memory: bool = False) -> _HostSeedTensor:
                dev = cuda_dev_s if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev_s
                if dev.type == "cpu":
                    host_pin_req.append(bool(pin_memory))
                return _HostSeedTensor(torch.zeros(shape, dtype=dtype), dev, pinned=pin_memory)

            @staticmethod
            def zeros(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _HostSeedTensor:
                dev = cuda_dev_s if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev_s
                return _HostSeedTensor(torch.zeros(shape, dtype=dtype), dev)

            @staticmethod
            def ones(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _HostSeedTensor:
                dev = cuda_dev_s if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev_s
                return _HostSeedTensor(torch.ones(shape, dtype=dtype), dev)

            @staticmethod
            def zeros_like(t: _HostSeedTensor) -> _HostSeedTensor:
                return _HostSeedTensor(torch.zeros_like(t._t), t.device)

            @staticmethod
            def cat(tensors: list[_HostSeedTensor], dim: int = 0) -> _HostSeedTensor:
                return _HostSeedTensor(torch.cat([x._t for x in tensors], dim=dim), tensors[0].device)

            @staticmethod
            def randn(shape: tuple[int, ...], dtype: Any = None, device: Any = None, generator: Any = None) -> _HostSeedTensor:
                del generator
                dev = cuda_dev_s if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev_s
                return _HostSeedTensor(torch.zeros(shape, dtype=dtype), dev)

            class Generator:
                def __init__(self, device: Any = None) -> None:
                    del device

                def manual_seed(self, _s: int) -> Any:
                    return self

        slib_stream = _SixGbSeedVRLib()
        slib_stream._qf_requires_device_ptrs = True
        cpu_tile = _HostSeedTensor(torch.zeros((5, 32, 32, 3), dtype=torch.float32), cpu_dev_s)
        with mock.patch.object(qf_vsr_common, "_resolve_vsr_compute_dtype", return_value=torch.bfloat16):
            res_low_stream = qf_vsr_common.execute_native_vsr_step(
                slib_stream,
                xfm_ctx=SimpleNamespace(xfm=ctypes.c_void_p(xfm_h), device_id=0),
                vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(vae_h), device_id=0),
                tile_rgb=cpu_tile,
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=7,
                arch="seedvr2",
                vae_arch="seedvr2_causal3d",
                vram_budget_mb=5325,
                torch_mod=_HostSeedTorchShim,
            )
            assert res_low_stream.device.type == "cpu" and res_low_stream.dtype == torch.float32
            assert host_pin_req == [False]
            assert (slib_stream.dec_flags[-1] & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0

            res_hi_stream = qf_vsr_common.execute_native_vsr_step(
                slib_stream,
                xfm_ctx=SimpleNamespace(xfm=ctypes.c_void_p(xfm_h), device_id=0),
                vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(vae_h), device_id=0),
                tile_rgb=cpu_tile,
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=7,
                arch="seedvr2",
                vae_arch="seedvr2_causal3d",
                vram_budget_mb=16384,
                torch_mod=_HostSeedTorchShim,
            )
            assert (slib_stream.dec_flags[-1] & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST) == 0
            assert res_hi_stream.device.type == "cpu"

        pipe_hi_cf["_vae_ctx"].vae = None
        pipe_hi_cf["_xfm_ctx"].xfm = None
        pipe_6g["_vae_ctx"].vae = None
        pipe_6g["_xfm_ctx"].xfm = None

    # Arm 2: Verify run_tiled_upscale skips full-frame GPU accum at 5.2 GiB (uses CPU), and uses GPU accum at 16 GiB
    alloc_devs: list[str] = []

    class _BlendTensor:
        def __init__(self, t: torch.Tensor, dev: Any) -> None:
            self._t = t
            self.shape = t.shape
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.device = dev

        def __getitem__(self, idx: Any) -> "_BlendTensor":
            return _BlendTensor(self._t[idx], self.device)

        def __setitem__(self, idx: Any, val: Any) -> None:
            self._t[idx] = val._t if isinstance(val, _BlendTensor) else val

        def __add__(self, other: Any) -> "_BlendTensor":
            o = other._t if isinstance(other, _BlendTensor) else other
            return _BlendTensor(self._t + o, self.device)

        def __sub__(self, other: Any) -> "_BlendTensor":
            o = other._t if isinstance(other, _BlendTensor) else other
            return _BlendTensor(self._t - o, self.device)

        def __rsub__(self, other: Any) -> "_BlendTensor":
            o = other._t if isinstance(other, _BlendTensor) else other
            return _BlendTensor(o - self._t, self.device)

        def __mul__(self, other: Any) -> "_BlendTensor":
            o = other._t if isinstance(other, _BlendTensor) else other
            return _BlendTensor(self._t * o, self.device)

        def __rmul__(self, other: Any) -> "_BlendTensor":
            o = other._t if isinstance(other, _BlendTensor) else other
            return _BlendTensor(o * self._t, self.device)

        def __truediv__(self, other: Any) -> "_BlendTensor":
            o = other._t if isinstance(other, _BlendTensor) else other
            return _BlendTensor(self._t / o, self.device)

        def abs(self) -> "_BlendTensor":
            return _BlendTensor(self._t.abs(), self.device)

        def __abs__(self) -> "_BlendTensor":
            return self.abs()

        def float(self) -> "_BlendTensor":
            return _BlendTensor(self._t.float(), self.device)

        def contiguous(self) -> "_BlendTensor":
            return _BlendTensor(self._t.contiguous(), self.device)

        def view(self, *s: int) -> "_BlendTensor":
            return _BlendTensor(self._t.view(*s), self.device)

        def clamp(self, *a: Any, **kw: Any) -> "_BlendTensor":
            return _BlendTensor(self._t.clamp(*a, **kw), self.device)

        def to(self, *a: Any, **kw: Any) -> "_BlendTensor":
            dev = kw.get("device", a[0] if a else self.device)
            return _BlendTensor(self._t, dev)

    class _BlendTorchShim:
        float32 = torch.float32

        @staticmethod
        def device(kind: str, idx: int | None = None) -> Any:
            return SimpleNamespace(type=kind, index=idx)

        @staticmethod
        def zeros(shape: tuple[int, ...], device: Any = None, dtype: Any = None) -> _BlendTensor:
            alloc_devs.append(str(getattr(device, "type", "cpu")))
            return _BlendTensor(torch.zeros(shape, dtype=dtype or torch.float32), device or SimpleNamespace(type="cpu", index=None))

        @staticmethod
        def ones(shape: Any, device: Any = None, dtype: Any = None) -> _BlendTensor:
            return _BlendTensor(torch.ones(shape, dtype=dtype or torch.float32), device or SimpleNamespace(type="cpu", index=None))

        @staticmethod
        def arange(*a: Any, device: Any = None, dtype: Any = None) -> _BlendTensor:
            return _BlendTensor(torch.arange(*a, dtype=dtype or torch.float32), device or SimpleNamespace(type="cpu", index=None))

        @staticmethod
        def cos(x: _BlendTensor) -> _BlendTensor:
            return _BlendTensor(torch.cos(x._t), x.device)

        @staticmethod
        def minimum(a: _BlendTensor, b: _BlendTensor) -> _BlendTensor:
            return _BlendTensor(torch.minimum(a._t, b._t), a.device)

    cuda_dev = SimpleNamespace(type="cuda", index=0)
    cpu_dev = SimpleNamespace(type="cpu", index=None)
    rgb_cpu = _BlendTensor(torch.zeros((2, 32, 64, 3), dtype=torch.float32), cpu_dev)

    def _cuda_tile_fn(_tile_in: Any, th: int, tw: int, _rect: dict[str, int]) -> _BlendTensor:
        return _BlendTensor(torch.full((2, th, tw, 3), 0.5, dtype=torch.float32), cuda_dev)

    # 5.2 GiB low_vram -> skips GPU accum (allocates accum/weights on CPU)
    alloc_devs.clear()
    out_low = qf_vsr_common.run_tiled_upscale(
        rgb_cpu,
        64,
        128,
        scale_factor=2,
        align_multiple=16,
        tile_size=64,
        tile_overlap=16,
        vram_budget_bytes=int(5.2 * 1024 * 1024 * 1024),
        bytes_per_out_px=128,
        tile_fn=_cuda_tile_fn,
        torch_mod=_BlendTorchShim,
    )
    assert tuple(out_low.shape) == (2, 64, 128, 3)
    assert alloc_devs == ["cpu", "cpu"], f"6 GB tier must skip GPU accum, got {alloc_devs}"

    # 16 GiB T4/16GB OOM guard (< 20 GiB) keeps accum on CPU
    alloc_devs.clear()
    out_16g = qf_vsr_common.run_tiled_upscale(
        rgb_cpu,
        64,
        128,
        scale_factor=2,
        align_multiple=16,
        tile_size=64,
        tile_overlap=16,
        vram_budget_bytes=16 * 1024 * 1024 * 1024,
        bytes_per_out_px=128,
        tile_fn=_cuda_tile_fn,
        torch_mod=_BlendTorchShim,
    )
    assert tuple(out_16g.shape) == (2, 64, 128, 3)
    assert alloc_devs == ["cpu", "cpu"], f"<= 16 GiB must keep accum on CPU, got {alloc_devs}"

    # 24 GiB high-VRAM tier (>= 20 GiB, phys_free == 0 fallback) blends directly on GPU
    alloc_devs.clear()
    out_hi = qf_vsr_common.run_tiled_upscale(
        rgb_cpu,
        64,
        128,
        scale_factor=2,
        align_multiple=16,
        tile_size=64,
        tile_overlap=16,
        vram_budget_bytes=24 * 1024 * 1024 * 1024,
        bytes_per_out_px=128,
        tile_fn=_cuda_tile_fn,
        torch_mod=_BlendTorchShim,
    )
    assert tuple(out_hi.shape) == (2, 64, 128, 3)
    assert alloc_devs == ["cuda", "cuda"], f"High-VRAM tier should blend on GPU, got {alloc_devs}"

    # Verify _BlendTorchShim / _BlendTensor supports raised_cosine + actual_overlap_feather cleanly (no torch.minimum!)
    alloc_devs.clear()
    out_rc_shim = qf_vsr_common.run_tiled_upscale(
        rgb_cpu,
        64,
        128,
        scale_factor=2,
        align_multiple=16,
        tile_size=64,
        tile_overlap=16,
        vram_budget_bytes=24 * 1024 * 1024 * 1024,
        bytes_per_out_px=128,
        tile_fn=_cuda_tile_fn,
        torch_mod=_BlendTorchShim,
        blend_curve="raised_cosine",
        actual_overlap_feather=True,
    )
    assert tuple(out_rc_shim.shape) == (2, 64, 128, 3)
    assert torch.allclose(out_rc_shim._t, torch.full((2, 64, 128, 3), 0.5, dtype=torch.float32), atol=1e-6)
    assert alloc_devs == ["cuda", "cuda"], f"High-VRAM raised_cosine should blend on GPU, got {alloc_devs}"

    # Also exercise _BlendTorchShim on overlapping ramps (n_s + n_e > length -> __sub__ / abs path)
    w_ov_shim = qf_vsr_common.make_axis_blend_weights_1d(
        64, 48, 48, blend_curve="raised_cosine", device=cpu_dev, torch_mod=_BlendTorchShim
    )
    w_ov_ref = qf_vsr_common.make_axis_blend_weights_1d(
        64, 48, 48, blend_curve="raised_cosine", device=torch.device("cpu"), torch_mod=torch
    )
    assert torch.allclose(w_ov_shim._t, w_ov_ref, atol=1e-6)


def test_seedvr2_heterog_multigpu_gpu1_24gb_and_budget_clamp_mutation() -> None:
    """Heterog multi-GPU Dir B (GPU 0=6 GiB, GPU 1=24 GiB, primary=1, budget=0) + executable mutation guards."""
    xfm_h, vae_h, sess_h = 0x1711, 0x2711, 0x3711
    six_gib = 6 * 1024 * 1024 * 1024
    big_gib = 24 * 1024 * 1024 * 1024
    sixteen_gib = 16 * 1024 * 1024 * 1024

    class _HetSeedVRLib:
        def __init__(self, vram_by_dev: dict[int, int]) -> None:
            self.vram_by_dev = dict(vram_by_dev)
            self.queried_devs: list[int] = []
            self.planned_budgets: list[int] = []
            self.xfm_unloads: list[int] = []
            self.vae_unloads: list[int] = []
            self.sess_begin = 0
            self.sess_end = 0
            self.step_count = 0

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
            self.xfm_unloads.append(int(getattr(bytes_requested, "value", bytes_requested)))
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

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, _ep: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, _dp: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            self.sess_begin += 1
            out_s._obj.value = sess_h
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.sess_end += 1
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
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            self.planned_budgets.append(int(p.vram_budget_bytes))
            specs = [
                (0, 0, 64, 64, 0, 0, 32, 32, 0),
                (64, 0, 128, 64, 32, 0, 64, 32, 1),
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

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_3b.safetensors"), {})
        _write_safetensors(os.path.join(tmp, "seedvr2_ema_vae.safetensors"), {})
        fp = _stub_folder_paths(tmp)

        # Arm 1: Heterog multi-GPU Dir B (GPU 0 = 6 GiB, GPU 1 = 24 GiB, primary_device_id = 1, vram_budget_mb = 0)
        slib = _HetSeedVRLib({0: six_gib, 1: big_gib})
        (pipe,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=0,
            parallel_config={"devices": [1], "strategy": "auto"},
            _folder_paths=fp,
            _lib=slib,
            _sm_probe=lambda _idx: 89,
            _device_count_probe=lambda: 2,
        )
        assert pipe["primary_device_id"] == 1
        slib.queried_devs.clear()
        out_het, _ = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe,
            torch.zeros((5, 32, 64, 3), dtype=torch.float32),
            target_resolution=64,
            batch_size=5,
            color_correction="none",
            tile_size=64,
            tile_overlap=0,
        )
        assert tuple(out_het.shape) == (5, 64, 128, 3)
        assert 1 in slib.queried_devs and 0 not in slib.queried_devs, (
            f"SeedVR2 on GPU 1 must probe only GPU 1 (not GPU 0), got {slib.queried_devs}"
        )
        assert slib.planned_budgets and all(b == big_gib for b in slib.planned_budgets), (
            f"GPU 1 (24 GiB) must not be degraded by GPU 0 (6 GiB), got {slib.planned_budgets}"
        )
        assert slib.sess_begin == 1 and slib.sess_end == 1 and slib.step_count == 2
        assert slib.xfm_unloads == [] and slib.vae_unloads == []

        # Arm 2: _probe_total_vram_bytes uses input_device.index when device_id is None
        assert qf_vsr_common._probe_total_vram_bytes(  # noqa: SLF001
            lib=slib,
            device_id=None,
            input_device=SimpleNamespace(type="cuda", index=1),
        ) == big_gib
        assert qf_vsr_common._probe_total_vram_bytes(  # noqa: SLF001
            lib=slib,
            device_id=None,
            input_device=SimpleNamespace(type="cpu", index=None),
        ) == six_gib

        # Arm 3: Executable mutation guards proving unclamped 16 GiB or wrong GPU-0 probing immediately fails
        common_path = os.path.join(REPO_ROOT, "qf_internal", "vsr", "execute_step.py")
        with open(common_path, encoding="utf-8") as fh:
            common_src = fh.read()

        # Mutation A: reverting eff_budget_bytes -> vram_budget_bytes in plan_vsr_tiles leaks 16 GiB on a 6 GB card
        old_plan_arg = "            vram_budget_bytes=eff_budget_bytes,"
        assert common_src.count(old_plan_arg) == 2, "Mutation A anchor missing in execute_step.py"
        mut_a_src = common_src.replace(old_plan_arg, "            vram_budget_bytes=vram_budget_bytes,")
        ns_a: dict[str, Any] = {"__file__": common_path, "__name__": "qf_internal.vsr._mut_budget_clamp_a", "__package__": "qf_internal.vsr"}
        exec(compile(mut_a_src, common_path, "exec"), ns_a)  # noqa: S102
        mlib_a = _HetSeedVRLib({0: six_gib})
        ns_a["run_tiled_upscale"](
            torch.zeros((2, 32, 64, 3), dtype=torch.float32),
            64,
            128,
            scale_factor=2,
            align_multiple=16,
            tile_size=0,
            tile_overlap=0,
            vram_budget_bytes=sixteen_gib,
            bytes_per_out_px=128,
            tile_fn=lambda _t, th, tw, _r: torch.zeros((2, th, tw, 3), dtype=torch.float32),
            lib=mlib_a,
            device_id=0,
            torch_mod=torch,
        )
        assert mlib_a.planned_budgets and mlib_a.planned_budgets[0] == sixteen_gib, (
            f"Mutation A must leak unclamped 16 GiB to plan_vsr_tiles, got {mlib_a.planned_budgets}"
        )

        # Mutation B: hardcoding device_id=0 inside run_tiled_upscale degrades GPU 1 (24 GiB) using GPU 0 (6 GiB)
        old_probe_blk = (
            "    phys_total = _vabi._probe_total_vram_bytes(\n"
            "        lib=lib,\n"
            "        device_id=device_id,\n"
            "        torch_mod=torch_mod,\n"
            "        input_device=rgb.device,\n"
            "    )"
        )
        assert old_probe_blk in common_src, "Mutation B anchor missing in execute_step.py"
        mut_b_src = common_src.replace(old_probe_blk, old_probe_blk.replace("device_id=device_id,", "device_id=0,"), 1)
        ns_b: dict[str, Any] = {"__file__": common_path, "__name__": "_mut_budget_dev0_b", "__package__": "qf_internal.vsr"}
        exec(compile(mut_b_src, common_path, "exec"), ns_b)  # noqa: S102
        mlib_b = _HetSeedVRLib({0: six_gib, 1: big_gib})
        ns_b["run_tiled_upscale"](
            torch.zeros((2, 32, 64, 3), dtype=torch.float32),
            64,
            128,
            scale_factor=2,
            align_multiple=16,
            tile_size=64,
            tile_overlap=0,
            vram_budget_bytes=big_gib,
            bytes_per_out_px=128,
            tile_fn=lambda _t, th, tw, _r: torch.zeros((2, th, tw, 3), dtype=torch.float32),
            lib=mlib_b,
            device_id=1,
            torch_mod=torch,
        )
        assert 0 in mlib_b.queried_devs and mlib_b.planned_budgets[0] == six_gib, (
            f"Mutation B must falsely probe GPU 0 (6 GiB), got devs={mlib_b.queried_devs} budgets={mlib_b.planned_budgets}"
        )

        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None


def test_seedvr2_bicubic_adaptive_tile_and_pos_emb_discovery() -> None:
    """Verify bicubic resize parity, adaptive vae_tile_size under low VRAM/auto budget, and safe pos_emb discovery."""
    # 1) _resize_bcthw_video uses bicubic with align_corners=False clamped to [0, 1]
    vid = torch.rand((1, 3, 2, 16, 16), dtype=torch.float32)
    out_bic = qf_vsr_common._resize_bcthw_video(vid, 32, 32, torch)  # noqa: SLF001
    ref_bic = torch.nn.functional.interpolate(
        vid.permute(0, 2, 1, 3, 4).reshape(2, 3, 16, 16),
        size=(32, 32),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0).reshape(1, 2, 3, 32, 32).permute(0, 2, 1, 3, 4)
    assert torch.allclose(out_bic, ref_bic, atol=1e-6)

    # 2) Adaptive vae_tile_size + pos_emb auto-discovery & graceful missing fallback
    class _CtxTileAuditLib:
        def __init__(self, *, total_vram_bytes: int = 24 * 1024 * 1024 * 1024) -> None:
            self.total_vram_bytes = int(total_vram_bytes)
            self.enc_tiles: list[int] = []
            self.dec_tiles: list[int] = []
            self.ctx_dims: list[tuple[int, int, int]] = []
            self.ctx_ptrs: list[int] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = 89
            out_ptr._obj.total_vram_bytes = self.total_vram_bytes
            return qf_capi.QF_OK

        def qf_default_xfm_create_params(self) -> qf_capi.QFXfmCreateParams:
            return qf_capi.QFXfmCreateParams(struct_size=ctypes.sizeof(qf_capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p: Any, out_p: Any) -> int:
            out_p._obj.value = 0x7101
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
            out_p._obj.value = 0x7102
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, ep_p: Any) -> int:
            self.enc_tiles.append(int(ep_p._obj.tile_h))
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, bp_p: Any, out_s: Any) -> int:
            self.ctx_dims.append(tuple(int(d) for d in bp_p._obj.max_context_dims))
            out_s._obj.value = 0x7103
            return qf_capi.QF_OK

        def qf_default_step_vsr_params(self) -> qf_capi.QFStepVsrParams:
            return qf_capi.QFStepVsrParams(struct_size=ctypes.sizeof(qf_capi.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, sp_p: Any) -> int:
            sp = sp_p._obj
            self.ctx_ptrs.append(int(sp.base.context or 0))
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, dp_p: Any) -> int:
            self.dec_tiles.append(int(dp_p._obj.tile_h))
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_p: Any) -> int:
            p = p_p._obj
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 64
            p.out_eff_tile_w[0] = 128
            if p.out_tiles and int(p.out_tiles_cap) >= 1:
                p.out_tiles[0].tile_index = 0
                p.out_tiles[0].in_x0 = 0
                p.out_tiles[0].in_y0 = 0
                p.out_tiles[0].in_x1 = 64
                p.out_tiles[0].in_y1 = 32
                p.out_tiles[0].out_x0 = 0
                p.out_tiles[0].out_y0 = 0
                p.out_tiles[0].out_x1 = 128
                p.out_tiles[0].out_y1 = 64
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        dit_p = os.path.join(tmp, "seedvr2_ema_3b.safetensors")
        vae_p = os.path.join(tmp, "seedvr2_ema_vae.safetensors")
        _write_safetensors(dit_p, {})
        _write_safetensors(vae_p, {})
        fp = _stub_folder_paths(tmp)

        # (2a) Missing pos_emb -> graceful None + high-VRAM vram_budget_mb=0 passes tile_h=0
        lib_auto = _CtxTileAuditLib()
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            (pipe_auto,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
                "seedvr2_ema_3b.safetensors",
                "seedvr2_ema_vae.safetensors",
                vram_budget_mb=0,
                _folder_paths=fp,
                _lib=lib_auto,
            )
            assert pipe_auto["context_emb"] is None
            qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
                pipe_auto,
                torch.zeros((1, 32, 64, 3), dtype=torch.float32),
                target_resolution=64,
                batch_size=1,
                color_correction="none",
                tile_size=0,
                tile_overlap=0,
            )
        assert lib_auto.enc_tiles == [0] and lib_auto.dec_tiles == [0]
        assert lib_auto.ctx_dims == [(0, 0, 0)] and lib_auto.ctx_ptrs == [0]

        # (2b) Corrupt / wrong-dim / NaN pos_emb.pt ignored cleanly; valid pos_emb.pt + low_vram_mode=True -> delegates vae_tile_size=0 to C++ 256px auto-tiling & forwards context
        pos_pt = os.path.join(tmp, "pos_emb.pt")
        torch.save(torch.full((1, 4, 5120), float("nan")), pos_pt)
        assert qf_vsr_seedvr2._discover_seedvr2_pos_emb(dit_p, expected_dim=5120) is None  # noqa: SLF001
        torch.save(torch.ones((1, 3, 5120), dtype=torch.float32), pos_pt)
        lib_6g = _CtxTileAuditLib(total_vram_bytes=6 * 1024 * 1024 * 1024)
        (pipe_6g,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=5325,
            _folder_paths=fp,
            _lib=lib_6g,
        )
        assert pipe_6g["context_emb"] is not None and tuple(pipe_6g["context_emb"].shape) == (1, 3, 5120)
        seen_resize_dtypes: list[Any] = []
        orig_resize_fn = qf_vsr_common._resize_bcthw_video

        def _spy_resize(*a: Any, **kw: Any) -> Any:
            seen_resize_dtypes.append(kw.get("target_dtype"))
            return orig_resize_fn(*a, **kw)

        with mock.patch.object(qf_vsr_common, "_resize_bcthw_video", side_effect=_spy_resize):
            qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
                pipe_6g,
                torch.zeros((1, 32, 64, 3), dtype=torch.float32),
                target_resolution=64,
                batch_size=1,
                color_correction="none",
                tile_size=0,
                tile_overlap=0,
            )
        assert lib_6g.enc_tiles == [0] and lib_6g.dec_tiles == [0]
        assert seen_resize_dtypes == [torch.bfloat16], (
            f"Expected SeedVR2 encode resize to pass target_dtype=act_dtype, got {seen_resize_dtypes}"
        )
        assert lib_6g.ctx_dims == [(1, 3, 5120)] and lib_6g.ctx_ptrs[0] != 0

        # (2c) High-VRAM with explicit vram_budget_mb=16384 preserves manifest vae_tile_size=512 (dp=64)
        lib_exp = _CtxTileAuditLib(total_vram_bytes=24 * 1024 * 1024 * 1024)
        (pipe_exp,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=lib_exp,
        )
        qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            pipe_exp,
            torch.zeros((1, 32, 64, 3), dtype=torch.float32),
            target_resolution=64,
            batch_size=1,
            color_correction="none",
            tile_size=0,
            tile_overlap=0,
        )
        assert lib_exp.enc_tiles == [512] and lib_exp.dec_tiles == [64]

        for p_b in (pipe_auto, pipe_6g, pipe_exp):
            p_b["_vae_ctx"].vae = None
            p_b["_xfm_ctx"].xfm = None


def test_lab_luminance_weight_and_t_lat_session_frames() -> None:
    """Verify lab color_fix respects luminance_weight == 1.0/0.0/0.8 after wavelet low-freq transfer."""
    # High-frequency contrast src [0.15, 0.85] (std=0.35, mean=0.50) survives wavelet high-pass,
    # while narrow ref [0.45, 0.55] (std=0.05, mean=0.50) has same DC mean but 7x narrower luma spread.
    src_vals = torch.tensor([0.15, 0.85], dtype=torch.float32).view(1, 1, 2, 1).repeat(1, 4, 2, 3).clone()
    ref_vals = torch.tensor([0.45, 0.55], dtype=torch.float32).view(1, 1, 2, 1).repeat(1, 4, 2, 3).clone()

    out_wav = qf_vsr_common.apply_vsr_color_fix_streaming(
        src_vals,
        ref_vals,
        mode="wavelet",
        luminance_weight=1.0,
        fidelity_blend=1.0,
        torch_mod=torch,
    )
    out_keep = qf_vsr_common.apply_vsr_color_fix_streaming(
        src_vals,
        ref_vals,
        mode="lab",
        luminance_weight=1.0,
        fidelity_blend=1.0,
        torch_mod=torch,
    )
    out_match = qf_vsr_common.apply_vsr_color_fix_streaming(
        src_vals,
        ref_vals,
        mode="lab",
        luminance_weight=0.0,
        fidelity_blend=1.0,
        torch_mod=torch,
    )
    out_mix = qf_vsr_common.apply_vsr_color_fix_streaming(
        src_vals,
        ref_vals,
        mode="lab",
        luminance_weight=0.8,
        fidelity_blend=1.0,
        torch_mod=torch,
    )

    std_wav = float(out_wav.std(unbiased=False).item())
    std_ref = float(ref_vals.std(unbiased=False).item())
    std_keep = float(out_keep.std(unbiased=False).item())
    std_match = float(out_match.std(unbiased=False).item())
    std_mix = float(out_mix.std(unbiased=False).item())
    assert abs(std_keep - std_wav) < 1e-4, f"luminance_weight=1.0 must preserve post-wavelet luma std {std_wav}, got {std_keep}"
    assert abs(std_match - std_ref) < 1e-4, f"luminance_weight=0.0 must match ref luma std {std_ref}, got {std_match}"

    def _cie_l_star(rgb: torch.Tensor) -> torch.Tensor:
        c01 = rgb.clamp(0.0, 1.0)
        lin = torch.where(c01 <= 0.04045, c01 / 12.92, ((c01 + 0.055) / 1.055).clamp_min(1e-8).pow(2.4))
        y = 0.2126729 * lin[..., 0:1] + 0.7151522 * lin[..., 1:2] + 0.0721750 * lin[..., 2:3]
        d3 = (6.0 / 29.0) ** 3
        k = 1.0 / (3.0 * (6.0 / 29.0) ** 2)
        fy = torch.where(y > d3, y.clamp_min(1e-8).pow(1.0 / 3.0), y * k + (4.0 / 29.0))
        return 116.0 * fy - 16.0

    expected_l_mix = 0.8 * _cie_l_star(out_keep) + 0.2 * _cie_l_star(out_match)
    assert torch.allclose(_cie_l_star(out_mix), expected_l_mix, atol=1e-4), (
        "luminance_weight=0.8 must linearly blend CIE L* as 0.8*L_keep + 0.2*L_match"
    )
    assert std_match < std_mix < std_keep and std_mix > 0.20, (
        f"luminance_weight=0.8 monotonicity failed: std_mix={std_mix}, keep={std_keep}, match={std_match}"
    )
    assert abs(std_mix - (0.8 * std_keep + 0.2 * std_match)) < 5e-3, (
        f"luminance_weight=0.8 std_mix drifted from sRGB blend estimate: std_mix={std_mix}, keep={std_keep}, match={std_match}"
    )


def test_seedvr2_native_multigpu_reconcile_entitlement_and_fail_closed() -> None:
    """Verify SeedVR2 default_vram_budget_mb manifest alignment and native multi-GPU reconciliation/entitlement."""
    manifest = qf_vsr_common.load_vsr_manifest("seedvr2")
    assert int(manifest["vsr_config"]["default_vram_budget_mb"]) == 0
    assert int(qf_vsr_seedvr2.QuantFuncSeedVR2Loader.INPUT_TYPES()["required"]["vram_budget_mb"][1]["default"]) == 0

    xfm_h, vae_h, sess_h = 0x8301, 0x8302, 0x8303

    class _NativeMgSeedVR2Lib:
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

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_vae_encode(self, _v: Any, _ep: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, _dp: Any) -> int:
            return qf_capi.QF_OK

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
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 32, 32
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "seedvr2_ema_3b.safetensors")
        vae = os.path.join(tmp, "seedvr2_ema_vae.safetensors")
        _write_safetensors(dit, {})
        _write_safetensors(vae, {})
        fp = _stub_folder_paths(tmp)
        mg_lib = _NativeMgSeedVR2Lib()
        loader = qf_vsr_seedvr2.QuantFuncSeedVR2Loader()
        upscaler = qf_vsr_seedvr2.QuantFuncSeedVR2Upscale()
        inp = torch.zeros((2, 32, 32, 3), dtype=torch.float32)

        (pipe_1g,) = loader.load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
            _folder_paths=fp,
            _lib=mg_lib,
        )
        (pipe_2g,) = loader.load(
            "seedvr2_ema_3b.safetensors",
            "seedvr2_ema_vae.safetensors",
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
                    pipe_1g,
                    inp,
                    target_resolution=64,
                    batch_size=5,
                    color_correction="none",
                    tile_size=64,
                    tile_overlap=16,
                )
                assert tuple(out_1g.shape) == (2, 64, 64, 3)
                out_1g_match, _ = upscaler.upscale(
                    pipe_1g,
                    inp,
                    target_resolution=64,
                    batch_size=5,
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
                    target_resolution=64,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncSeedVR2Loader" in msg_1g_to_2g

                msg_dev_mismatch = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_1g,
                    inp,
                    target_resolution=64,
                    parallel_config={"devices": [1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncSeedVR2Loader" in msg_dev_mismatch

                out_2g, _ = upscaler.upscale(
                    pipe_2g,
                    inp,
                    target_resolution=64,
                    batch_size=5,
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
                    target_resolution=64,
                    parallel_config={"devices": [1, 0], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncSeedVR2Loader" in msg_swap_devs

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
                        target_resolution=64,
                        parallel_config={"devices": [0, 1], "strategy": bad_strat},
                        _sm_probe=lambda _i: 89,
                        _device_count_probe=lambda: 2,
                    )
                    assert exp_code in msg_bad and "use 'auto'" in msg_bad
                    _assert_raises(
                        ValueError,
                        loader.load,
                        "seedvr2_ema_3b.safetensors",
                        "seedvr2_ema_vae.safetensors",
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
                    target_resolution=64,
                    parallel_config={"devices": [0, 1], "strategy": "cfg_parallel"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncSeedVR2Loader" in msg_swap_strat

                mg_lib.authorized = False
                _assert_raises(
                    RuntimeError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    target_resolution=64,
                    batch_size=5,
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
                    target_resolution=64,
                    batch_size=5,
                    color_correction="none",
                    tile_size=64,
                    tile_overlap=16,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _runner=lambda **_kw: torch.zeros((5, 64, 64, 3)),
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
        finally:
            for p in (pipe_1g, pipe_2g):
                p["_vae_ctx"].vae = None
                p["_xfm_ctx"].xfm = None


def test_r161_seedvr2_missing_pos_emb_fail_closed_and_discovery() -> None:
    """U10 & M9: fail-closed missing positive_conditioning, bounded single-fd/FIFO/symlink discovery, strict env."""
    with tempfile.TemporaryDirectory() as tmp:
        dit_dir = os.path.join(tmp, "models")
        snap_dir = os.path.join(tmp, "hf_snap")
        outside_dir = os.path.join(tmp, "outside")
        for d in (dit_dir, snap_dir, outside_dir):
            os.makedirs(d, exist_ok=True)
        vae_p = os.path.join(dit_dir, "seedvr2_ema_vae.safetensors")
        _write_safetensors(vae_p, {})
        _seedvr2_sig = {
            "vid_in.proj.weight": ("F16", [16, 16]),
            "txt_in.weight": ("F16", [16, 16]),
            "vid_out.proj.weight": ("F16", [16, 16]),
        }
        bare_dit = os.path.join(dit_dir, "seedvr2_ema_7b_bare.safetensors")
        _write_safetensors(bare_dit, {**_seedvr2_sig, "blocks.0.attn.weight": ("F16", [16, 16])})
        fake_key_dit = os.path.join(dit_dir, "seedvr2_ema_7b_fakekey.safetensors")
        _write_safetensors(fake_key_dit, {**_seedvr2_sig, "foo_positive_conditioning": ("F16", [1, 5120])})
        emb_dit = os.path.join(dit_dir, "seedvr2_ema_7b_emb.safetensors")
        _write_safetensors(emb_dit, {**_seedvr2_sig, "positive_conditioning": ("F16", [4, 5120])})
        wrap_dit = os.path.join(dit_dir, "seedvr2_ema_7b_wrap.safetensors")
        _write_safetensors(wrap_dit, {**_seedvr2_sig, "model.diffusion_model.positive_conditioning": ("F16", [4, 5120])})
        empty_dit = os.path.join(dit_dir, "seedvr2_ema_3b_empty.safetensors")
        _write_safetensors(empty_dit, {})

        fp = _stub_folder_paths(dit_dir)
        create_calls: list[int] = []
        fake_lib = SimpleNamespace(
            qf_version=lambda: b"0.0.30",
        )

        # (a) Bare checkpoint + no pos_emb + _runner=None -> ValueError BEFORE create_vsr_pipe_bundle
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}), \
             mock.patch.object(qf_vsr_common, "create_vsr_pipe_bundle", side_effect=lambda **_kw: create_calls.append(1)):
            msg = _assert_raises(
                ValueError,
                qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load,
                "seedvr2_ema_7b_bare.safetensors",
                "seedvr2_ema_vae.safetensors",
                _folder_paths=fp,
                _lib=fake_lib,
            )
            assert "positive_conditioning" in msg and "pos_emb" in msg
            assert create_calls == [], f"must fail before create_vsr_pipe_bundle, got {create_calls}"

            # (b) Near-miss key foo_positive_conditioning MUST still fail closed
            msg_fake = _assert_raises(
                ValueError,
                qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load,
                "seedvr2_ema_7b_fakekey.safetensors",
                "seedvr2_ema_vae.safetensors",
                _folder_paths=fp,
                _lib=fake_lib,
            )
            assert "positive_conditioning" in msg_fake
            assert create_calls == []

        # (c) Embedded positive_conditioning (exact & dot-prefixed) and (h) empty {} / _runner!=None succeed
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            for fn in ("seedvr2_ema_7b_emb.safetensors", "seedvr2_ema_7b_wrap.safetensors", "seedvr2_ema_3b_empty.safetensors"):
                (b_ok,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
                    fn, "seedvr2_ema_vae.safetensors", _folder_paths=fp, _runner=lambda **_kw: None,
                )
                assert b_ok["context_emb"] is None
            # Empty {} header passes even when _runner is None (stubbed create_vsr_pipe_bundle)
            with mock.patch.object(qf_vsr_common, "create_vsr_pipe_bundle", return_value={"family": "seedvr2"}):
                (b_empty,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
                    "seedvr2_ema_3b_empty.safetensors", "seedvr2_ema_vae.safetensors", _folder_paths=fp, _lib=fake_lib,
                )
                assert b_empty["context_emb"] is None
            # Bare checkpoint with _runner!=None succeeds
            (b_run,) = qf_vsr_seedvr2.QuantFuncSeedVR2Loader().load(
                "seedvr2_ema_7b_bare.safetensors", "seedvr2_ema_vae.safetensors", _folder_paths=fp, _runner=lambda **_kw: None,
            )
            assert b_run["context_emb"] is None

        # (d) Auto-discovery: dit_dir/text_embeddings, HF snapshot symlink dit_abspath_dir, valid QF_SEEDVR2_POS_EMB_PATH
        te_dir = os.path.join(dit_dir, "text_embeddings")
        os.makedirs(te_dir, exist_ok=True)
        te_pos = os.path.join(te_dir, "pos_emb.pt")
        torch.save(torch.ones((1, 2, 5120), dtype=torch.float32), te_pos)
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            got_te = qf_vsr_seedvr2._discover_seedvr2_pos_emb(bare_dit, expected_dim=5120, extra_dirs=[dit_dir])  # noqa: SLF001
            assert got_te is not None and tuple(got_te.shape) == (1, 2, 5120)
        os.unlink(te_pos)

        snap_dit_link = os.path.join(snap_dir, "seedvr2_ema_7b_bare.safetensors")
        os.symlink(bare_dit, snap_dit_link)
        snap_pos = os.path.join(snap_dir, "pos_emb.pt")
        torch.save(torch.full((3, 5120), 2.0, dtype=torch.float32), snap_pos)
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            cands = qf_vsr_seedvr2._candidate_seedvr2_pos_emb_paths(snap_dit_link)  # noqa: SLF001
            assert isinstance(cands, list) and snap_pos in cands
            got_snap = qf_vsr_seedvr2._discover_seedvr2_pos_emb(snap_dit_link, expected_dim=5120)  # noqa: SLF001
            assert got_snap is not None and tuple(got_snap.shape) == (3, 5120)
        os.unlink(snap_pos)

        # (e) Explicit QF_SEEDVR2_POS_EMB_PATH: valid (incl. symlink!) succeeds; missing/corrupt/NaN/wrong-dim/oversized raise ValueError
        ext_pos = os.path.join(outside_dir, "explicit_pos.pt")
        torch.save(torch.ones((1, 4, 5120), dtype=torch.float32), ext_pos)
        ext_link = os.path.join(outside_dir, "explicit_link.pt")
        os.symlink(ext_pos, ext_link)
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ext_link}):
            got_env = qf_vsr_seedvr2._discover_seedvr2_pos_emb(bare_dit, expected_dim=5120)  # noqa: SLF001
            assert got_env is not None and tuple(got_env.shape) == (1, 4, 5120)

        bad_corrupt = os.path.join(outside_dir, "corrupt.pt")
        with open(bad_corrupt, "wb") as f:
            f.write(b"not-a-valid-pt")
        bad_nan = os.path.join(outside_dir, "nan.pt")
        torch.save(torch.full((1, 2, 5120), float("nan")), bad_nan)
        bad_dim = os.path.join(outside_dir, "bad_dim.pt")
        torch.save(torch.ones((1, 2, 256)), bad_dim)
        bad_big = os.path.join(outside_dir, "big.pt")
        with open(bad_big, "wb") as f:
            f.write(b"\x00" * 1024)
        for bad_env in (os.path.join(outside_dir, "missing.pt"), bad_corrupt, bad_nan, bad_dim):
            with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": bad_env}):
                _assert_raises(ValueError, qf_vsr_seedvr2._discover_seedvr2_pos_emb, bare_dit, expected_dim=5120)  # noqa: SLF001
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": bad_big}):
            _assert_raises(
                ValueError,
                qf_vsr_seedvr2._load_pos_emb_from_path_bounded,  # noqa: SLF001
                bad_big, expected_dim=5120, max_bytes=128,
                follow_symlink=True, allowed_real_roots=None, strict_errors=True,
            )

        # (f) Auto-discovery symlink outside allowed_real_roots + FIFO safely rejected (never hang!)
        escape_link = os.path.join(dit_dir, "pos_emb.pt")
        os.symlink(ext_pos, escape_link)
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            assert qf_vsr_seedvr2._discover_seedvr2_pos_emb(bare_dit, expected_dim=5120, extra_dirs=[dit_dir]) is None  # noqa: SLF001
            _assert_raises(
                ValueError,
                qf_vsr_seedvr2._load_pos_emb_from_path_bounded,  # noqa: SLF001
                escape_link, expected_dim=5120, max_bytes=1 << 20,
                follow_symlink=False, allowed_real_roots=[dit_dir], strict_errors=True,
            )
        os.unlink(escape_link)

        # Valid in-root symlink in auto-discovery succeeds cleanly
        inroot_real = os.path.join(te_dir, "real_inroot.pt")
        torch.save(torch.ones((1, 5, 5120), dtype=torch.float32), inroot_real)
        os.symlink(inroot_real, escape_link)
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            got_in = qf_vsr_seedvr2._discover_seedvr2_pos_emb(bare_dit, expected_dim=5120, extra_dirs=[dit_dir])  # noqa: SLF001
            assert got_in is not None and tuple(got_in.shape) == (1, 5, 5120)
        os.unlink(escape_link)
        os.unlink(inroot_real)

        if hasattr(os, "mkfifo"):
            fifo_p = os.path.join(dit_dir, "pos_emb.pt")
            os.mkfifo(fifo_p)
            try:
                with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
                    assert qf_vsr_seedvr2._discover_seedvr2_pos_emb(bare_dit, expected_dim=5120, extra_dirs=[dit_dir]) is None  # noqa: SLF001
                with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": fifo_p}):
                    _assert_raises(ValueError, qf_vsr_seedvr2._discover_seedvr2_pos_emb, bare_dit, expected_dim=5120)  # noqa: SLF001
            finally:
                os.unlink(fifo_p)

        # M9 mutation self-check: widening allowed_real_roots to parent directory falsely admits outside symlink
        escape_link_m9 = os.path.join(dit_dir, "pos_emb.pt")
        os.symlink(ext_pos, escape_link_m9)
        try:
            wide_got = qf_vsr_seedvr2._load_pos_emb_from_path_bounded(  # noqa: SLF001
                escape_link_m9, expected_dim=5120, max_bytes=1 << 20,
                follow_symlink=False, allowed_real_roots=[tmp], strict_errors=False,
            )
            assert wide_got is not None, "M9 mutant control: widening root must admit outside symlink"
            narrow_got = qf_vsr_seedvr2._load_pos_emb_from_path_bounded(  # noqa: SLF001
                escape_link_m9, expected_dim=5120, max_bytes=1 << 20,
                follow_symlink=False, allowed_real_roots=[dit_dir], strict_errors=False,
            )
            assert narrow_got is None, "narrow allowed_real_roots must block outside symlink"
        finally:
            os.unlink(escape_link_m9)

        # (g) Intermediate/parent-directory symlink escape: <dit_dir>/text_embeddings -> outside_dir
        os.rmdir(te_dir)
        outside_te_pos = os.path.join(outside_dir, "pos_emb.pt")
        torch.save(torch.ones((1, 4, 5120), dtype=torch.float32), outside_te_pos)
        os.symlink(outside_dir, te_dir)
        try:
            parent_escape_leaf = os.path.join(te_dir, "pos_emb.pt")
            assert not os.path.islink(parent_escape_leaf)
            with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
                assert qf_vsr_seedvr2._discover_seedvr2_pos_emb(bare_dit, expected_dim=5120, extra_dirs=[dit_dir]) is None  # noqa: SLF001
                _assert_raises(
                    ValueError,
                    qf_vsr_seedvr2._load_pos_emb_from_path_bounded,  # noqa: SLF001
                    parent_escape_leaf, expected_dim=5120, max_bytes=1 << 20,
                    follow_symlink=False, allowed_real_roots=[dit_dir], strict_errors=True,
                )
            # M9b mutation self-check: reverting containment behind leaf-only islink admits parent-dir symlink escape
            seedvr2_src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "qf_internal", "vsr", "seedvr2.py")
            with open(seedvr2_src_path, "r", encoding="utf-8") as sf:
                seedvr2_src = sf.read()
            anchor_m9b = "    open_path = path\n    if not follow_symlink:\n"
            assert anchor_m9b in seedvr2_src, "M9b anchor missing in seedvr2.py"
            mut_src = seedvr2_src.replace(
                anchor_m9b,
                "    open_path = path\n    if not follow_symlink and os.path.islink(path):\n",
                1,
            )
            import qf_internal.vsr.seedvr2 as _real_seedvr2  # noqa: PLC0415
            mut_ns = dict(_real_seedvr2.__dict__)
            exec(compile(mut_src, seedvr2_src_path, "exec"), mut_ns)  # noqa: S102
            mut_got = mut_ns["_load_pos_emb_from_path_bounded"](
                parent_escape_leaf, expected_dim=5120, max_bytes=1 << 20,
                follow_symlink=False, allowed_real_roots=[dit_dir], strict_errors=False,
            )
            assert mut_got is not None, "M9b mutant control: leaf-only islink must admit parent-dir symlink escape"
        finally:
            os.unlink(te_dir)
            os.unlink(outside_te_pos)

        # (h) HF Hub cache symlink layout: snapshots/rev1/{seedvr2_7b,pos_emb}.safetensors -> ../../blobs/<sha256>
        from safetensors.torch import save_file as st_save_file  # noqa: PLC0415

        hf_repo = os.path.join(tmp, "models--org--seedvr2")
        hf_blobs = os.path.join(hf_repo, "blobs")
        hf_snap = os.path.join(hf_repo, "snapshots", "rev1")
        os.makedirs(hf_blobs, exist_ok=True)
        os.makedirs(hf_snap, exist_ok=True)
        blob_dit = os.path.join(hf_blobs, "a" * 64)
        blob_pos = os.path.join(hf_blobs, "b" * 64)
        _write_safetensors(blob_dit, {**_seedvr2_sig, "blocks.0.attn.weight": ("F16", [16, 16])})
        st_save_file({"pos_emb": torch.full((1, 4, 5120), 3.0, dtype=torch.float32)}, blob_pos)
        snap_dit_hf = os.path.join(hf_snap, "seedvr2_7b.safetensors")
        snap_pos_hf = os.path.join(hf_snap, "pos_emb.safetensors")
        os.symlink(os.path.join("..", "..", "blobs", "a" * 64), snap_dit_hf)
        os.symlink(os.path.join("..", "..", "blobs", "b" * 64), snap_pos_hf)
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            got_hf = qf_vsr_seedvr2._discover_seedvr2_pos_emb(snap_dit_hf, expected_dim=5120)  # noqa: SLF001
            assert got_hf is not None and tuple(got_hf.shape) == (1, 4, 5120), got_hf
            # Also verify extensionless safetensors blob header sniffing when loaded directly
            got_blob = qf_vsr_seedvr2._load_pos_emb_from_path_bounded(  # noqa: SLF001
                blob_pos, expected_dim=5120, max_bytes=1 << 20,
                follow_symlink=False, allowed_real_roots=[hf_blobs], strict_errors=True,
            )
            assert got_blob is not None and tuple(got_blob.shape) == (1, 4, 5120), got_blob

        # Negative: HF Hub snapshot symlink pointing outside allowed_real_roots MUST still be rejected
        ext_pos_st = os.path.join(outside_dir, "pos_emb.safetensors")
        st_save_file({"pos_emb": torch.ones((1, 4, 5120), dtype=torch.float32)}, ext_pos_st)
        os.unlink(snap_pos_hf)
        os.symlink(ext_pos_st, snap_pos_hf)
        with mock.patch.dict(os.environ, {"QF_SEEDVR2_POS_EMB_PATH": ""}):
            assert qf_vsr_seedvr2._discover_seedvr2_pos_emb(snap_dit_hf, expected_dim=5120) is None  # noqa: SLF001
            _assert_raises(
                ValueError,
                qf_vsr_seedvr2._load_pos_emb_from_path_bounded,  # noqa: SLF001
                snap_pos_hf, expected_dim=5120, max_bytes=1 << 20,
                follow_symlink=False, allowed_real_roots=[hf_snap, hf_blobs], strict_errors=True,
            )


def test_seedvr2_960_raised_cosine_tail_overlap_and_linear_isolation() -> None:
    """Verify SeedVR2 960 default, raised_cosine math, 768px fallback tail overlap, and linear isolation for other VSRs."""
    import inspect
    from pathlib import Path

    root = Path(REPO_ROOT)

    # 1) Defaults unified at 960 across manifest, node schema, signature, and workflow JSON
    cfg_path = root / "configs" / "seedvr2" / "qf_native.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["vsr_config"]["default_tile_h"] == 960 and cfg["vsr_config"]["default_tile_w"] == 960
    assert qf_vsr_seedvr2.QuantFuncSeedVR2Upscale.INPUT_TYPES()["required"]["tile_size"][1]["default"] == 960
    assert inspect.signature(qf_vsr_seedvr2.QuantFuncSeedVR2Upscale.upscale).parameters["tile_size"].default == 960
    wf_doc = json.loads((root / "example_workflows" / "QuantFunc-Upscale-SeedVR2-4K.json").read_text(encoding="utf-8"))
    n5 = next(n for n in wf_doc["nodes"] if n["type"] == "QuantFuncSeedVR2Upscale")
    assert n5["widgets_values"][7] == 960 and n5["widgets_values_named"]["tile_size"] == 960

    # 2) Fallback tail overlap: 4K 3840x2160 with tile_size=960, overlap=64
    _, _, rects_sv = qf_vsr_common.plan_vsr_tiles(
        2160, 3840, num_frames=1, scale_factor=1, align_multiple=16,
        tile_h=960, tile_w=960, overlap_h=64, overlap_w=64, actual_overlap_feather=True,
    )
    row0_sv = [r for r in rects_sv if r["out_y0"] == 0]
    assert len(row0_sv) == 5
    assert row0_sv[3]["feather_left"] == 64 and row0_sv[3]["feather_right"] == 768
    assert row0_sv[4]["feather_left"] == 768 and row0_sv[4]["feather_right"] == 0
    col0_sv = [r for r in rects_sv if r["out_x0"] == 0]
    assert len(col0_sv) == 3
    assert col0_sv[1]["feather_bottom"] == 656 and col0_sv[2]["feather_top"] == 656

    # FlashVSR/RelayVSR/PSSR default (actual_overlap_feather=False) keeps exact legacy behavior
    _, _, rects_leg = qf_vsr_common.plan_vsr_tiles(
        2160, 3840, num_frames=1, scale_factor=1, align_multiple=16,
        tile_h=960, tile_w=960, overlap_h=64, overlap_w=64,
    )
    row0_leg = [r for r in rects_leg if r["out_y0"] == 0]
    assert row0_leg[3]["feather_right"] == 64 and row0_leg[4]["feather_left"] == 64
    col0_leg = [r for r in rects_leg if r["out_x0"] == 0]
    assert col0_leg[2]["feather_top"] == 64

    # 2b) Native C-API path: even if native qf_upscale_plan_tiles emits nominal 64px feather,
    #     actual_overlap_feather=True recomputes 768px/656px from actual adjacent tile coordinates!
    class _NominalFeatherPlanLib:
        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            ys = [(0, 960), (896, 1856), (1200, 2160)]
            xs = [(0, 960), (896, 1856), (1792, 2752), (2688, 3648), (2880, 3840)]
            total = len(ys) * len(xs)
            p.out_num_tiles[0] = total
            p.out_eff_tile_h[0] = 960
            p.out_eff_tile_w[0] = 960
            if p.out_tiles:
                idx = 0
                for yi, (oy0, oy1) in enumerate(ys):
                    for xi, (ox0, ox1) in enumerate(xs):
                        r = p.out_tiles[idx]
                        r.in_x0, r.in_y0, r.in_x1, r.in_y1 = ox0, oy0, ox1, oy1
                        r.out_x0, r.out_y0, r.out_x1, r.out_y1 = ox0, oy0, ox1, oy1
                        r.feather_left = 64 if xi > 0 else 0
                        r.feather_right = 64 if xi + 1 < len(xs) else 0
                        r.feather_top = 64 if yi > 0 else 0
                        r.feather_bottom = 64 if yi + 1 < len(ys) else 0
                        r.tile_index = idx
                        idx += 1
            return qf_capi.QF_OK

    mock_native = _NominalFeatherPlanLib()
    with mock.patch.object(qf_vsr_common._vabi, "has_vsr_capi", return_value=True):
        _, _, nat_sv = qf_vsr_common.plan_vsr_tiles(
            2160, 3840, num_frames=1, scale_factor=1, align_multiple=16,
            tile_h=960, tile_w=960, overlap_h=64, overlap_w=64, lib=mock_native, actual_overlap_feather=True,
        )
        _, _, nat_leg = qf_vsr_common.plan_vsr_tiles(
            2160, 3840, num_frames=1, scale_factor=1, align_multiple=16,
            tile_h=960, tile_w=960, overlap_h=64, overlap_w=64, lib=mock_native, actual_overlap_feather=False,
        )
    assert nat_sv[-1]["feather_left"] == 768 and nat_sv[-1]["feather_top"] == 656
    assert nat_sv[0]["feather_left"] == 0 and nat_sv[0]["feather_top"] == 0
    assert nat_sv[3]["feather_right"] == 768 and nat_sv[5]["feather_bottom"] == 656
    assert nat_leg[-1]["feather_left"] == 64 and nat_leg[-1]["feather_top"] == 64

    # 3) RaisedCosine 2-tile complementary sum == 1.0, overlapping ramps without torch.minimum, invalid curve rejected
    dev = torch.device("cpu")
    wa = qf_vsr_common.make_axis_blend_weights_1d(960, 0, 768, blend_curve="raised_cosine", device=dev, torch_mod=torch)
    wb = qf_vsr_common.make_axis_blend_weights_1d(960, 768, 0, blend_curve="raised_cosine", device=dev, torch_mod=torch)
    assert float(wa[0]) == 1.0 and float(wb[-1]) == 1.0
    assert float((wa[960 - 768 :] + wb[:768] - 1.0).abs().max()) <= 1e-6
    # 3-tile & clamped/overlapping ramps (ov_start + ov_end > length) match exact min(ramp_s, ramp_e)
    import math as _math
    w_ov = qf_vsr_common.make_axis_blend_weights_1d(64, 48, 48, blend_curve="raised_cosine", device=dev, torch_mod=torch)
    ramp_s_exp = torch.ones(64, dtype=torch.float32)
    t48 = (torch.arange(48, dtype=torch.float32) + 0.5) / 48.0
    ramp_s_exp[:48] = ((1.0 - torch.cos(t48 * _math.pi)) * 0.5).clamp(min=1e-6)
    ramp_e_exp = torch.ones(64, dtype=torch.float32)
    ramp_e_exp[16:] = ((1.0 - torch.cos((1.0 - t48) * _math.pi)) * 0.5).clamp(min=1e-6)
    assert torch.allclose(w_ov, torch.minimum(ramp_s_exp, ramp_e_exp), atol=1e-6)
    assert float(w_ov.min()) >= 1e-6 and float(w_ov.max()) <= 1.0
    assert torch.allclose(w_ov, w_ov.flip(0), atol=1e-6)
    _assert_raises(
        ValueError, qf_vsr_common.make_axis_blend_weights_1d, 64, 16, 16,
        blend_curve="invalid_curve", device=dev, torch_mod=torch,
    )

    # 4) Verify default linear curve stays byte-for-byte identical to legacy linear ramp
    w_lin = qf_vsr_common.make_axis_blend_weights_1d(32, 8, 8, device=dev, torch_mod=torch)
    exp_head = torch.arange(1, 9, dtype=torch.float32) / 9.0
    assert torch.equal(w_lin[:8], exp_head)
    assert torch.equal(w_lin[24:], exp_head.flip(0))
    assert not torch.allclose(w_lin[:8], qf_vsr_common.make_axis_blend_weights_1d(32, 8, 8, blend_curve="raised_cosine", device=dev, torch_mod=torch)[:8])

    # 5) 3-tile raised_cosine normalized blend through run_tiled_upscale reconstructs constant 0.5 exactly
    out_rc = qf_vsr_common.run_tiled_upscale(
        torch.zeros((1, 64, 192, 3), dtype=torch.float32), 64, 192,
        scale_factor=1, align_multiple=16, tile_size=96, tile_overlap=32,
        vram_budget_bytes=24 * 1024 * 1024 * 1024, bytes_per_out_px=128,
        tile_fn=lambda _t, th, tw, _r: torch.full((1, th, tw, 3), 0.5, dtype=torch.float32),
        torch_mod=torch, blend_curve="raised_cosine", actual_overlap_feather=True,
    )
    assert torch.allclose(out_rc, torch.full_like(out_rc, 0.5), atol=1e-6)

    # 6) Runtime spy verifying proportional_map=True forwards actual_overlap_feather=True
    from qf_internal.vsr import execute_step as _vsr_exec_step
    seen_plan_flags: list[bool] = []
    real_plan = _vsr_exec_step._vtp.plan_vsr_tiles

    def _spy_plan(*args: Any, **kwargs: Any) -> Any:
        seen_plan_flags.append(bool(kwargs.get("actual_overlap_feather", False)))
        return real_plan(*args, **kwargs)

    with mock.patch.object(_vsr_exec_step._vtp, "plan_vsr_tiles", side_effect=_spy_plan):
        out_prop = qf_vsr_common.run_tiled_upscale(
            torch.zeros((1, 64, 128, 3), dtype=torch.float32), 100, 200,
            scale_factor=None, align_multiple=16, tile_size=80, tile_overlap=16,
            vram_budget_bytes=24 * 1024 * 1024 * 1024, bytes_per_out_px=128,
            tile_fn=lambda _t, th, tw, _r: torch.full((1, th, tw, 3), 0.25, dtype=torch.float32),
            torch_mod=torch, blend_curve="raised_cosine", actual_overlap_feather=True,
        )
    assert seen_plan_flags == [True]
    assert torch.allclose(out_prop, torch.full_like(out_prop, 0.25), atol=1e-6)

    # 6b) Runtime call spy proving SeedVR2 upscale() passes blend_curve="raised_cosine" + actual_overlap_feather=True
    seen_sv_kwargs: list[dict[str, Any]] = []
    real_run_tiled = qf_vsr_common.run_tiled_upscale

    def _spy_run_tiled(*args: Any, **kwargs: Any) -> Any:
        seen_sv_kwargs.append({"blend_curve": kwargs.get("blend_curve"), "actual_overlap_feather": kwargs.get("actual_overlap_feather")})
        return real_run_tiled(*args, **kwargs)

    fake_pipe_sv = {
        "family": "seedvr2",
        "primary_device_id": 0,
        "vram_budget_mb": 0,
        "_context_emb_resolved": True,
        "_runner": lambda **_kw: torch.full((int(_kw["frames"].shape[0]), _kw["out_h"], _kw["out_w"], 3), 0.5, dtype=torch.float32),
    }
    with mock.patch.object(qf_vsr_common, "run_tiled_upscale", side_effect=_spy_run_tiled):
        qf_vsr_seedvr2.QuantFuncSeedVR2Upscale().upscale(
            fake_pipe_sv,
            torch.zeros((1, 64, 64, 3), dtype=torch.float32),
            target_resolution=128,
            batch_size=1,
            color_correction="none",
            tile_size=80,
            tile_overlap=16,
        )
    assert seen_sv_kwargs == [{"blend_curve": "raised_cosine", "actual_overlap_feather": True}]
    for other in ("flashvsr.py", "relayvsr.py", "pssr.py"):
        src_o = (root / "qf_internal" / "vsr" / other).read_text(encoding="utf-8")
        assert "raised_cosine" not in src_o and "actual_overlap_feather" not in src_o, other

    # 7) Executable mutation: disabling native _apply_actual_overlap_feathers leaves nominal 64px,
    #    and mutating the Python fallback inline overlap formula hardcodes tail feather back to 64.
    tsp_path = root / "qf_internal" / "vsr" / "tile_stream_planner.py"
    tsp_src = tsp_path.read_text(encoding="utf-8")
    anchor = '"feather_left": ov_left if actual_overlap_feather else (eff_ov_w if xi > 0 else 0),'
    post_nat = "        if actual_overlap_feather:\n            _apply_actual_overlap_feathers(rects)"
    assert anchor in tsp_src and tsp_src.count(post_nat) == 1 and tsp_src.count("_apply_actual_overlap_feathers(rects)") == 1
    mut_nat_ns: dict[str, Any] = {"__file__": str(tsp_path), "__name__": "_mut_tsp_nat64", "__package__": "qf_internal.vsr"}
    exec(compile(tsp_src.replace(post_nat, "        if False:\n            _apply_actual_overlap_feathers(rects)", 1), str(tsp_path), "exec"), mut_nat_ns)  # noqa: S102
    with mock.patch.object(mut_nat_ns["_vabi"], "has_vsr_capi", return_value=True):
        _, _, bad_nat = mut_nat_ns["plan_vsr_tiles"](
            2160, 3840, num_frames=1, scale_factor=1, align_multiple=16,
            tile_h=960, tile_w=960, overlap_h=64, overlap_w=64, lib=mock_native, actual_overlap_feather=True,
        )
    assert [r for r in bad_nat if r["out_y0"] == 0][4]["feather_left"] == 64

    mut_ns: dict[str, Any] = {"__file__": str(tsp_path), "__name__": "_mut_tsp_64", "__package__": "qf_internal.vsr"}
    exec(compile(tsp_src.replace(anchor, '"feather_left": eff_ov_w if xi > 0 else 0,', 1), str(tsp_path), "exec"), mut_ns)  # noqa: S102
    _, _, bad_rects = mut_ns["plan_vsr_tiles"](
        2160, 3840, num_frames=1, scale_factor=1, align_multiple=16,
        tile_h=960, tile_w=960, overlap_h=64, overlap_w=64, actual_overlap_feather=True,
    )
    bad_row0 = [r for r in bad_rects if r["out_y0"] == 0]
    assert bad_row0[4]["feather_left"] == 64 and bad_row0[4]["feather_left"] != 768

    # 8) Executable mutation: flipping default blend_curve breaks linear parity
    assert 'blend_curve: str = "linear"' in tsp_src
    mut_lin: dict[str, Any] = {"__file__": str(tsp_path), "__name__": "_mut_tsp_rc_def", "__package__": "qf_internal.vsr"}
    exec(compile(tsp_src.replace('blend_curve: str = "linear"', 'blend_curve: str = "raised_cosine"', 1), str(tsp_path), "exec"), mut_lin)  # noqa: S102
    bad_lin = mut_lin["make_axis_blend_weights_1d"](32, 8, 8, device=dev, torch_mod=torch)
    assert not torch.equal(bad_lin[:8], exp_head)


def run_all() -> None:
    test_seedvr2_loader_auth_and_parallel_config()
    test_seedvr2_upscale_video_rgba_tiling_and_color_fix()
    test_seedvr2_native_capi_step_path()
    test_seedvr2_compute_dtype_sm89_sm75_and_last_error()
    test_seedvr2_math_fidelity_euler_denorm_sigma_clamp_and_context()
    test_seedvr2_vae_tiling_session_hoisting_and_batched_gpu_color_fix()
    test_mutation_session_key_frame_dtype_isolation()
    test_color_fix_multigpu_device_and_oversized_frame_fallback()
    test_6gb_stage_unload_vram_zero_and_no_vae_unload()
    test_seedvr2_heterog_multigpu_gpu1_24gb_and_budget_clamp_mutation()
    test_seedvr2_bicubic_adaptive_tile_and_pos_emb_discovery()
    test_lab_luminance_weight_and_t_lat_session_frames()
    test_seedvr2_native_multigpu_reconcile_entitlement_and_fail_closed()
    test_r161_seedvr2_missing_pos_emb_fail_closed_and_discovery()
    test_seedvr2_960_raised_cosine_tail_overlap_and_linear_isolation()
    print("OK: vsr_seedvr2_node_test passed (15/15)")


if __name__ == "__main__":
    run_all()
