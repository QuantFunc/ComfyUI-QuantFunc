"""Pure-CPU unit tests for QuantFunc FlashVSR / FlashVSR+ nodes & U27/U28 security bridge."""

from __future__ import annotations

import ctypes
import json
import os
import stat
import struct
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock
import zipfile

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import qf_capi  # noqa: E402
import qf_engine  # noqa: E402
import qf_vsr_common  # noqa: E402
import qf_vsr_flashvsr  # noqa: E402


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


def _write_safetensors_empty(path: str) -> None:
    with open(path, "wb") as f:
        hdr = json.dumps({}).encode("utf-8")
        f.write(len(hdr).to_bytes(8, "little"))
        f.write(hdr)


def test_u27_u28_legacy_ckpt_pth_security_bridge() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        models_dir = os.path.join(tmp, "models")
        cache_dir = os.path.join(tmp, "vsr_cache")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        old_env = os.environ.get("QF_VSR_CACHE_DIR")
        os.environ["QF_VSR_CACHE_DIR"] = cache_dir
        try:
            # 1) Legacy NON-ZIP .pth single tensor (posi_prompt_emb.pth): tests f.seek(0) outside is_zipfile!
            prompt_pth = os.path.join(models_dir, "posi_prompt_emb.pth")
            torch.save(torch.randn((1, 8, 64), dtype=torch.float16), prompt_pth, _use_new_zipfile_serialization=False)
            assert not zipfile.is_zipfile(prompt_pth)
            out_prompt_st = qf_vsr_common.ensure_safetensors_artifact(prompt_pth, allowed_roots=[models_dir])
            assert out_prompt_st.startswith(cache_dir) and out_prompt_st.endswith(".safetensors")
            assert os.path.isfile(out_prompt_st)
            keys_p, shapes_p = qf_vsr_common.sniff_safetensors_header(out_prompt_st)
            assert keys_p == ["positive_conditioning"]
            assert shapes_p["positive_conditioning"] == [1, 8, 64]

            # Cache hit preserves file path
            out_prompt_st2 = qf_vsr_common.ensure_safetensors_artifact(prompt_pth, allowed_roots=[models_dir])
            assert out_prompt_st2 == out_prompt_st

            # 2) ZIP .ckpt with nested state_dict wrapper (TCDecoder.ckpt)
            tcd_ckpt = os.path.join(models_dir, "TCDecoder.ckpt")
            torch.save(
                {"state_dict": {"decoder.conv.weight": torch.zeros((4, 3, 3, 3), dtype=torch.float32)}},
                tcd_ckpt,
                _use_new_zipfile_serialization=True,
            )
            assert zipfile.is_zipfile(tcd_ckpt)
            out_tcd_st = qf_vsr_common.ensure_safetensors_artifact(tcd_ckpt, allowed_roots=[models_dir])
            keys_t, shapes_t = qf_vsr_common.sniff_safetensors_header(out_tcd_st)
            assert keys_t == ["decoder.conv.weight"]
            assert shapes_t["decoder.conv.weight"] == [4, 3, 3, 3]

            # 3) Path traversal / outside root escape rejected
            outside = os.path.join(tmp, "outside.pth")
            torch.save({"w": torch.zeros((2, 2))}, outside, _use_new_zipfile_serialization=False)
            _assert_raises(ValueError, qf_vsr_common.ensure_safetensors_artifact, outside, allowed_roots=[models_dir])
            _assert_raises(
                ValueError,
                qf_vsr_common.ensure_safetensors_artifact,
                os.path.join(models_dir, "..", "outside.pth"),
                allowed_roots=[models_dir],
            )

            # 4) POSIX symlink rejected by os.lstat for legacy .pth/.ckpt checkpoints
            sym = os.path.join(models_dir, "link.pth")
            os.symlink(prompt_pth, sym)
            msg_sym = _assert_raises(ValueError, qf_vsr_common.ensure_safetensors_artifact, sym, allowed_roots=[models_dir])
            assert "symlink" in msg_sym.lower() or "reparse" in msg_sym.lower()

            # 4b) HF Hub .safetensors symlink -> extensionless blob (outside or inside root) succeeds when header-valid,
            # while non-safetensors or dangling .safetensors symlinks fail closed
            hf_blobs = os.path.join(tmp, "hf_hub", "blobs")
            os.makedirs(hf_blobs)
            ext_blob = os.path.join(hf_blobs, "a1b2c3d4" * 8)
            _write_safetensors_dict(ext_blob, {"w": ("BF16", [2, 2], b"\x00" * 8)})
            st_ext_sym = os.path.join(models_dir, "hub_model.safetensors")
            os.symlink(ext_blob, st_ext_sym)
            resolved_ext = qf_vsr_common.ensure_safetensors_artifact(st_ext_sym, allowed_roots=[models_dir])
            assert resolved_ext == os.path.realpath(ext_blob)

            in_blob = os.path.join(models_dir, "f0e1d2c3" * 8)
            _write_safetensors_dict(in_blob, {"w": ("BF16", [2, 2], b"\x00" * 8)})
            st_in_sym = os.path.join(models_dir, "in_root_blob.safetensors")
            os.symlink(in_blob, st_in_sym)
            assert qf_vsr_common.ensure_safetensors_artifact(st_in_sym, allowed_roots=[models_dir]) == os.path.realpath(in_blob)

            non_st = os.path.join(hf_blobs, "not_safetensors_blob")
            with open(non_st, "wb") as nf:
                nf.write(b"plain text file not a safetensors header")
            bad_st_sym = os.path.join(models_dir, "spoofed.safetensors")
            os.symlink(non_st, bad_st_sym)
            _assert_raises(ValueError, qf_vsr_common.ensure_safetensors_artifact, bad_st_sym, allowed_roots=[models_dir])

            dangling_st = os.path.join(models_dir, "dangling.safetensors")
            os.symlink(os.path.join(hf_blobs, "missing_blob"), dangling_st)
            _assert_raises(ValueError, qf_vsr_common.ensure_safetensors_artifact, dangling_st, allowed_roots=[models_dir])

            # 5) Windows FILE_ATTRIBUTE_REPARSE_POINT (0x0400) rejected
            orig_lstat = os.lstat
            try:
                os.lstat = lambda p, *a, **kw: SimpleNamespace(
                    st_mode=stat.S_IFREG | 0o644,
                    st_size=128,
                    st_dev=1,
                    st_ino=1,
                    st_file_attributes=0x0400,
                )
                msg_win = _assert_raises(
                    ValueError, qf_vsr_common.ensure_safetensors_artifact, prompt_pth, allowed_roots=[models_dir]
                )
                assert "reparse" in msg_win.lower()
            finally:
                os.lstat = orig_lstat

            # 6) Anti-TOCTOU (st_dev, st_ino) mismatch rejected
            orig_fstat = os.fstat
            try:
                os.fstat = lambda fd: SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=128, st_dev=999, st_ino=888)
                msg_toctou = _assert_raises(
                    ValueError, qf_vsr_common.ensure_safetensors_artifact, prompt_pth, allowed_roots=[models_dir]
                )
                assert "toctou" in msg_toctou.lower() or "mismatch" in msg_toctou.lower()
            finally:
                os.fstat = orig_fstat

            # 7) Oversized > 2 GiB file rejected
            huge_pth = os.path.join(models_dir, "huge.pth")
            with open(huge_pth, "wb") as hf:
                hf.write(b"x")
            real_lstat = os.lstat(huge_pth)
            orig_lstat2, orig_fstat2 = os.lstat, os.fstat
            try:
                spoof = SimpleNamespace(
                    st_mode=real_lstat.st_mode,
                    st_size=(3 * 1024 * 1024 * 1024),
                    st_dev=real_lstat.st_dev,
                    st_ino=real_lstat.st_ino,
                )
                os.lstat = lambda p, *a, **kw: spoof
                os.fstat = lambda fd: spoof
                msg_2g = _assert_raises(
                    ValueError, qf_vsr_common.ensure_safetensors_artifact, huge_pth, allowed_roots=[models_dir]
                )
                assert "2 gib" in msg_2g.lower() or "exceeds" in msg_2g.lower()
            finally:
                os.lstat, os.fstat = orig_lstat2, orig_fstat2

            # 8) ZIP bomb > 4 GiB uncompressed rejected & zero temp files left behind
            bomb_zip = os.path.join(models_dir, "bomb.pth")
            with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("archive/data.pkl", b"dummy")
            orig_zip = zipfile.ZipFile

            class _BombZip:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self._inner = orig_zip(*args, **kwargs)

                def __enter__(self) -> "_BombZip":
                    return self

                def __exit__(self, *args: Any) -> None:
                    self._inner.close()

                def infolist(self) -> list[Any]:
                    return [SimpleNamespace(file_size=5 * 1024 * 1024 * 1024)]

            zipfile.ZipFile = _BombZip  # type: ignore[misc]
            try:
                msg_bomb = _assert_raises(
                    ValueError, qf_vsr_common.ensure_safetensors_artifact, bomb_zip, allowed_roots=[models_dir]
                )
                assert "4 gib" in msg_bomb.lower() or "uncompressed" in msg_bomb.lower()
            finally:
                zipfile.ZipFile = orig_zip  # type: ignore[misc]

            # 9) Non-strided sparse layout & storage alias expansion > ceiling rejected with zero temp leak
            sparse_pth = os.path.join(models_dir, "sparse_bad.pth")
            sp_t = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2))
            torch.save({"sp": sp_t}, sparse_pth, _use_new_zipfile_serialization=False)
            msg_sp = _assert_raises(
                ValueError, qf_vsr_common.ensure_safetensors_artifact, sparse_pth, allowed_roots=[models_dir]
            )
            assert "strided" in msg_sp.lower() or "weights_only" in msg_sp.lower() or "unsupported" in msg_sp.lower()

            # Verify shared-storage logical amplification rejection with low ceiling monkeypatch
            shared_pth = os.path.join(models_dir, "shared.pth")
            backing = torch.zeros((256,), dtype=torch.float32)
            views = {f"v{i}": backing.as_strided((128,), (1,)) for i in range(4)}
            torch.save(views, shared_pth, _use_new_zipfile_serialization=False)
            orig_limits = qf_vsr_common.vsr_limits
            try:
                qf_vsr_common.vsr_limits = lambda: orig_limits()._replace(max_unpacked_bytes=1200)
                msg_amp = _assert_raises(
                    ValueError, qf_vsr_common.ensure_safetensors_artifact, shared_pth, allowed_roots=[models_dir]
                )
                assert "exceed" in msg_amp.lower() or "4 gib" in msg_amp.lower()
            finally:
                qf_vsr_common.vsr_limits = orig_limits

            # Confirm zero leftover temp files remain in cache_dir
            leftovers = [n for n in os.listdir(cache_dir) if ".tmp." in n]
            assert leftovers == [], f"Found leaked temp files: {leftovers}"
        finally:
            if old_env is None:
                os.environ.pop("QF_VSR_CACHE_DIR", None)
            else:
                os.environ["QF_VSR_CACHE_DIR"] = old_env


def test_flashvsr_loader_4artifacts_and_upscale() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        models_dir = os.path.join(tmp, "models")
        cache_dir = os.path.join(tmp, "cache")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        dit_st = os.path.join(models_dir, "flashvsr_1_3b.safetensors")
        lq_st = os.path.join(models_dir, "flashvsr_lq_proj.safetensors")
        tcd_pth = os.path.join(models_dir, "TCDecoder.pth")
        prompt_pth = os.path.join(models_dir, "posi_prompt_emb.pth")
        vae_st = os.path.join(models_dir, "wan_vae.safetensors")
        _write_safetensors_empty(dit_st)
        _write_safetensors_empty(lq_st)
        _write_safetensors_empty(vae_st)
        torch.save({"decoder.conv.weight": torch.zeros((4, 3, 3, 3), dtype=torch.float32)}, tcd_pth, _use_new_zipfile_serialization=False)
        torch.save(torch.ones((1, 4, 32), dtype=torch.float16), prompt_pth, _use_new_zipfile_serialization=False)
        fp = _stub_folder_paths(models_dir)

        qfmp = qf_vsr_common.get_qfmp_module()
        tok = qfmp.LOADER_API_KEY.set("qf_flash_key")
        try:
            loader = qf_vsr_flashvsr.QuantFuncFlashVSRLoader()
            for cls in (qf_vsr_flashvsr.QuantFuncFlashVSRLoader, qf_vsr_flashvsr.QuantFuncFlashVSRUpscale):
                opt = cls.INPUT_TYPES()["optional"]
                assert opt["parallel_config"][0] == "QF_PARALLEL_CONFIG"

            # Mode full must reject TCDecoder
            _assert_raises(
                ValueError,
                loader.load,
                "flashvsr_1_3b.safetensors",
                "embedded",
                "TCDecoder.pth",
                "embedded",
                lq_proj_mode="buffer",
                mode="full",
                _folder_paths=fp,
                _cache_dir=cache_dir,
            )

            seen: list[dict[str, Any]] = []

            def _mock_runner(**kwargs: Any) -> torch.Tensor:
                seen.append(kwargs)
                frames = kwargs["frames"]
                nchw = frames.permute(0, 3, 1, 2).float()
                up = torch.nn.functional.interpolate(
                    nchw, size=(kwargs["out_h"], kwargs["out_w"]), mode="bilinear", align_corners=False
                )
                return up.permute(0, 2, 3, 1).to(dtype=frames.dtype)

            (pipe,) = loader.load(
                "flashvsr_1_3b.safetensors",
                "flashvsr_lq_proj.safetensors",
                "TCDecoder.pth",
                "posi_prompt_emb.pth",
                lq_proj_mode="buffer",
                mode="tiny_long",
                upscale_factor="4",
                attention_backend="int8",
                parallel_config={"devices": [0, 1], "strategy": "auto"},
                _folder_paths=fp,
                _cache_dir=cache_dir,
                _runner=_mock_runner,
                _sm_probe=lambda _i: 120,
                _device_count_probe=lambda: 2,
            )
            assert pipe["family"] == "flashvsr"
            assert pipe["mode"] == "tiny_long"
            assert pipe["lq_proj_mode"] == "buffer"
            assert pipe["lq_proj_path"].endswith(".safetensors")
            assert pipe["vae_path"].endswith(".safetensors")
            assert pipe["prompt_emb_path"].endswith(".safetensors")
            assert pipe["api_key_present"] is True
            assert set(pipe["create_config"].keys()) <= qf_engine.CREATE_CONFIG_ALLOWLIST
            assert pipe["create_config"]["aux_weights_path"] == pipe["lq_proj_path"]
            assert pipe["create_config"]["prompt_weights_path"] == pipe["prompt_emb_path"]
            assert "mode" not in pipe["create_config"]
            assert "lq_proj_path" not in pipe["create_config"]
            assert pipe["node_metadata"]["mode"] == "tiny_long"

            upscaler = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale()
            audio_in = {"waveform": torch.zeros((1, 2, 8000)), "sample_rate": 32000}
            # F=10 -> effective_frames=25 -> trimmed back to exact 10 frames; non-128px input 24x32 padded & cropped to 96x128
            out_img, out_aud = upscaler.upscale(
                pipe,
                torch.rand((10, 24, 32, 4), dtype=torch.float32),
                topk_ratio=2.5,
                kv_ratio=4.0,
                local_range=9,
                color_correction="wavelet",
                fidelity_blend=1.0,
                tile_size=128,
                tile_overlap=0,
                audio=audio_in,
            )
            assert tuple(out_img.shape) == (10, 96, 128, 4)
            assert out_aud is audio_in
            assert seen[0]["effective_frames"] == 25
            assert seen[0]["lq_proj_mode"] == "buffer"

            # LCSA parameter validation negatives
            _assert_raises(ValueError, upscaler.upscale, pipe, torch.rand((2, 16, 16, 3)), local_range=8)
            _assert_raises(ValueError, upscaler.upscale, pipe, torch.rand((2, 16, 16, 3)), local_range=1)
            _assert_raises(ValueError, upscaler.upscale, pipe, torch.rand((2, 16, 16, 3)), topk_ratio=0.0)
            _assert_raises(ValueError, upscaler.upscale, pipe, torch.rand((2, 16, 16, 3)), kv_ratio=0.5)
            _assert_raises(ValueError, upscaler.upscale, {"family": "seedvr2"}, torch.rand((2, 16, 16, 3)))
        finally:
            qfmp.LOADER_API_KEY.reset(tok)


def test_flashvsr_native_capi_non_runner_e2e_and_fail_closed() -> None:
    calls = {"sess": 0, "step": 0, "dec": 0, "end": 0}
    xfm_h, vae_h, sess_h = 0x6101, 0x6102, 0x6103

    class _MockFlashLib:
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
            assert vcfg["vae_arch"] in ("flashvsr_tcdecoder", "wan21_causal3d")
            assert vcfg["vae_arch"] != "wan_vae"
            if vcfg["vae_arch"] == "wan21_causal3d":
                pssr_cfg_p = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "configs",
                    "pssr",
                    "qf_native.json",
                )
                with open(pssr_cfg_p, encoding="utf-8") as pfh:
                    pssr_cfg = json.load(pfh)["pssr_config"]
                assert vcfg.get("latents_mean") == pssr_cfg["vae_latents_mean"]
                assert vcfg.get("latents_std") == pssr_cfg["vae_latents_std"]
                calls["wan21_stats_ok"] = True
            calls["vae_arch"] = vcfg["vae_arch"]
            out_p._obj.value = vae_h
            return qf_capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> None:
            return None

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, vae: Any, p_ptr: Any) -> int:
            assert calls.get("vae_arch") == "wan21_causal3d"
            assert int(getattr(vae, "value", vae)) == vae_h
            dp = p_ptr._obj
            assert tuple(dp.dims) == (1, 16, 7, 16, 16)
            assert dp.flags & qf_capi.QF_VAE_FLAG_LATENT_IS_HOST
            assert dp.flags & qf_capi.QF_VAE_FLAG_APPLY_LATENT_DENORM
            calls["dec_std"] = calls.get("dec_std", 0) + 1
            return qf_capi.QF_OK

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
            expected_t_lat = 7 if calls.get("vae_arch") == "wan21_causal3d" else 6
            assert tuple(sp.base.dims) == (1, 16, expected_t_lat, 16, 16)
            assert tuple(sp.cond_dims) == (1, 3, 25, 128, 128)
            assert sp.vsr_flags & qf_capi.QF_VSR_STEP_FLAG_COND_IS_HOST
            calls["step"] += 1
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, vae: Any, p_ptr: Any) -> int:
            assert calls.get("vae_arch") == "flashvsr_tcdecoder"
            assert int(getattr(vae, "value", vae)) == vae_h
            dp = p_ptr._obj
            assert tuple(dp.base.dims) == (1, 16, 6, 16, 16)
            assert tuple(dp.cond_dims) == (1, 21, 128, 128, 3)
            assert dp.base.flags & qf_capi.QF_VAE_FLAG_LATENT_IS_HOST
            assert dp.cond_flags & qf_capi.QF_VAE_COND_FLAG_IS_HOST
            calls["dec"] += 1
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 128
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 32, 32
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "flashvsr_1_3b.safetensors")
        vae = os.path.join(tmp, "wan_vae.safetensors")
        tc_vae = os.path.join(tmp, "flashvsr_tcdecoder.safetensors")
        _write_safetensors_empty(dit)
        _write_safetensors_empty(vae)
        _write_safetensors_empty(tc_vae)
        mock_lib = _MockFlashLib()

        # 1) tiny_long -> flashvsr_tcdecoder -> qf_vae_decode_cond with [out_h, out_w] cond
        (pipe_tl,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            _folder_paths=_stub_folder_paths(tmp),
            _lib=mock_lib,
        )
        out_tl, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe_tl,
            torch.zeros((2, 16, 16, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_tl.shape) == (2, 64, 64, 3)
        assert calls["sess"] == 1 and calls["step"] == 1 and calls["dec"] == 1 and calls["end"] == 1
        pipe_tl["_vae_ctx"].vae = None
        pipe_tl["_xfm_ctx"].xfm = None

        # 2) full -> wan21_causal3d -> qf_vae_decode (never qf_vae_decode_cond)
        (pipe,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "wan_vae.safetensors",
            "embedded",
            mode="full",
            _folder_paths=_stub_folder_paths(tmp),
            _lib=mock_lib,
        )
        out_img, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe,
            torch.zeros((2, 16, 16, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_img.shape) == (2, 64, 64, 3)
        assert calls["sess"] == 2 and calls["step"] == 2 and calls["dec_std"] == 1 and calls["end"] == 2
        assert calls.get("wan21_stats_ok") is True

        mock_lib._qf_requires_device_ptrs = True
        try:
            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                _assert_raises(
                    RuntimeError,
                    qf_vsr_common.execute_native_vsr_step,
                    mock_lib,
                    xfm_ctx=pipe["_xfm_ctx"],
                    vae_ctx=pipe["_vae_ctx"],
                    tile_rgb=torch.zeros((25, 16, 16, 3), dtype=torch.float32),
                    out_h=128,
                    out_w=128,
                    sigma=1.0,
                    seed=1,
                    arch="flashvsr",
                    vae_arch="wan21_causal3d",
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
                qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load,
                "flashvsr_1_3b.safetensors",
                "embedded",
                "wan_vae.safetensors",
                "embedded",
                mode="full",
                _folder_paths=_stub_folder_paths(tmp),
            )
        finally:
            qf_vsr_common.try_resolve_native_lib = orig_try  # type: ignore[assignment]


def test_flashvsr_compute_dtype_sm89_sm75_and_last_error() -> None:
    """FlashVSR uses BF16 (SM89) or FP16 (SM75) on step_vsr & decode/decode_cond and surfaces qf_last_error."""
    xfm_h, vae_h, sess_h = 0x9911, 0xAA11, 0xBB11

    class _DTypeFlashLib:
        def __init__(self, arch_code: int, *, fail_step: bool = False, err: bytes = b"") -> None:
            self.arch_code = arch_code
            self.fail_step = fail_step
            self.err = err
            self.step_dts: list[tuple[int, int, int]] = []
            self.dec_cond_dts: list[tuple[int, int, int]] = []
            self.dec_std_dts: list[tuple[int, int]] = []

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

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, p_ptr: Any) -> int:
            dp = p_ptr._obj
            self.dec_std_dts.append((int(dp.latent_dtype), int(dp.out_dtype)))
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

        def qf_default_vae_decode_cond_params(self) -> qf_vsr_common.QFVaeDecodeCondParams:
            return qf_vsr_common.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> qf_vsr_common.QFVsrColorFixParams:
            return qf_vsr_common.QFVsrColorFixParams(struct_size=ctypes.sizeof(qf_vsr_common.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> qf_vsr_common.QFUpscaleTilePlanParams:
            return qf_vsr_common.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qf_vsr_common.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, p_ptr: Any) -> int:
            sp = p_ptr._obj
            self.step_dts.append((int(sp.base.dtype), int(sp.cond_dtype), int(sp.base.context_dtype)))
            return qf_capi.QF_ERR_INVALID_ARG if self.fail_step else qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, p_ptr: Any) -> int:
            dp = p_ptr._obj
            self.dec_cond_dts.append((int(dp.base.latent_dtype), int(dp.base.out_dtype), int(dp.cond_dtype)))
            return qf_capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            if p.out_num_tiles:
                p.out_num_tiles[0] = 1
            if p.out_eff_tile_h:
                p.out_eff_tile_h[0] = 128
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 32, 32
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 128, 128
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_1_3b.safetensors"))
        _write_safetensors_empty(os.path.join(tmp, "wan_vae.safetensors"))
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_tcdecoder.safetensors"))
        fp = _stub_folder_paths(tmp)
        for arch_code, exp_dt in ((89, qf_capi.QF_DTYPE_BF16), (75, qf_capi.QF_DTYPE_FP16)):
            lib = _DTypeFlashLib(arch_code)
            (pipe_tl,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
                "flashvsr_1_3b.safetensors",
                "embedded",
                "flashvsr_tcdecoder.safetensors",
                "embedded",
                mode="tiny_long",
                _folder_paths=fp,
                _lib=lib,
            )
            out_tl, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
                pipe_tl,
                torch.zeros((2, 16, 16, 3), dtype=torch.float32),
                color_correction="none",
                tile_size=128,
                tile_overlap=0,
            )
            assert out_tl.dtype == torch.float32
            assert lib.step_dts == [(exp_dt, exp_dt, exp_dt)]
            assert lib.dec_cond_dts == [(exp_dt, exp_dt, exp_dt)]
            pipe_tl["_vae_ctx"].vae = None
            pipe_tl["_xfm_ctx"].xfm = None

        lib_full = _DTypeFlashLib(89)
        (pipe_full,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "wan_vae.safetensors",
            "embedded",
            mode="full",
            _folder_paths=fp,
            _lib=lib_full,
        )
        out_full, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe_full,
            torch.zeros((2, 16, 16, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert out_full.dtype == torch.float32
        assert lib_full.step_dts == [(qf_capi.QF_DTYPE_BF16, qf_capi.QF_DTYPE_BF16, qf_capi.QF_DTYPE_BF16)]
        assert lib_full.dec_std_dts == [(qf_capi.QF_DTYPE_BF16, qf_capi.QF_DTYPE_BF16)]
        pipe_full["_vae_ctx"].vae = None
        pipe_full["_xfm_ctx"].xfm = None

        lib_err = _DTypeFlashLib(89, fail_step=True, err=b"QF:FLASHVSR_STEP_DIAG: dtype mismatch")
        (pipe_err,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            _folder_paths=fp,
            _lib=lib_err,
        )
        msg = _assert_raises(
            RuntimeError,
            qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale,
            pipe_err,
            torch.zeros((2, 16, 16, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert "FLASHVSR_STEP_DIAG" in msg
        pipe_err["_vae_ctx"].vae = None
        pipe_err["_xfm_ctx"].xfm = None


def test_flashvsr_cond_range_seeded_euler_and_producer_stream() -> None:
    """FlashVSR step_cond is [-1, 1], dec_cond stays [0, 1], latent uses seeded Gaussian + Euler, and producer_stream propagates."""
    xfm_h, vae_h, sess_h = 0x6701, 0x6702, 0x6703

    def _read_bf16_buf(ptr: int, shape: tuple[int, ...]) -> torch.Tensor:
        numel = 1
        for d in shape:
            numel *= int(d)
        raw = (ctypes.c_uint16 * numel).from_address(int(ptr))
        u16 = torch.tensor([int(raw[i]) for i in range(numel)], dtype=torch.int32)
        u32 = (u16 << 16).numpy().view("float32")
        return torch.from_numpy(u32.copy()).reshape(shape)

    class _EulerFlashLib:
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

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, p_ptr: Any) -> int:
            self.streams.append(int(p_ptr._obj.producer_stream))
            return qf_capi.QF_OK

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
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 64
            p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 1:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 16, 16
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_1_3b.safetensors"))
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_tcdecoder.safetensors"))
        fp = _stub_folder_paths(tmp)
        lib = _EulerFlashLib(v_pred_f=0.25)
        (pipe_tl,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            _folder_paths=fp,
            _lib=lib,
        )
        tile_rgb = torch.empty((2, 16, 16, 3), dtype=torch.float32)
        tile_rgb[..., 0] = 0.0
        tile_rgb[..., 1] = 0.5
        tile_rgb[..., 2] = 1.0

        for seed in (7, 7, 8):
            qf_vsr_common.execute_native_vsr_step(
                lib,
                xfm_ctx=pipe_tl["_xfm_ctx"],
                vae_ctx=pipe_tl["_vae_ctx"],
                tile_rgb=tile_rgb,
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=seed,
                arch="flashvsr",
                vae_arch="flashvsr_tcdecoder",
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

        class _FakeCudaTorch:
            class cuda:
                @staticmethod
                def current_stream(_dev: Any) -> Any:
                    return SimpleNamespace(cuda_stream=0xBEEF0011)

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

        fake_lat = _HostBufOnFakeCuda(torch.zeros((1, 16, 7, 8, 8), dtype=torch.bfloat16))
        fake_out = _HostBufOnFakeCuda(torch.zeros((1, 25, 64, 64, 3), dtype=torch.bfloat16))
        lib.streams.clear()
        qf_vsr_common._decode_vsr_latent(  # noqa: SLF001
            lib,
            arch="flashvsr",
            vae_arch="wan21_causal3d",
            vae_ctx=pipe_tl["_vae_ctx"],
            velocity_buf=fake_lat,
            out_rgb=fake_out,
            dec_cond=None,
            c_lat=16,
            t_lat=7,
            h_lat=8,
            w_lat=8,
            qf_dtype=qf_capi.QF_DTYPE_BF16,
            tile_index=0,
            detail=1.0,
            reset_cache=True,
            dec_bytes=b"",
            step_device=SimpleNamespace(type="cuda", index=0),
            torch_mod=_FakeCudaTorch,
        )
        assert lib.streams == [0xBEEF0011]

        pipe_tl["_vae_ctx"].vae = None
        pipe_tl["_xfm_ctx"].xfm = None


def _write_safetensors_dict(path: str, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, Any] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hdr = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(len(hdr).to_bytes(8, "little"))
        f.write(hdr)
        f.write(bytes(body))


def test_flashvsr_loader_requires_posi_prompt_when_dit_lacks_embedded_cond() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dit_no_cond = os.path.join(tmp, "flashvsr_v1_1.safetensors")
        dit_with_cond = os.path.join(tmp, "flashvsr_embedded.safetensors")
        tc_vae = os.path.join(tmp, "flashvsr_tcdecoder.safetensors")
        prompt_pth = os.path.join(tmp, "posi_prompt_emb.pth")
        _write_safetensors_dict(dit_no_cond, {"blocks.0.self_attn.q.weight": ("F16", [1, 1], b"\x00\x00")})
        _write_safetensors_dict(
            dit_with_cond,
            {
                "blocks.0.self_attn.q.weight": ("F16", [1, 1], b"\x00\x00"),
                "positive_conditioning": ("F16", [1, 4], b"\x00" * 8),
            },
        )
        _write_safetensors_empty(tc_vae)
        torch.save(torch.ones((1, 4, 32), dtype=torch.float16), prompt_pth, _use_new_zipfile_serialization=False)
        fp = _stub_folder_paths(tmp)
        qfmp = qf_vsr_common.get_qfmp_module()
        tok = qfmp.LOADER_API_KEY.set("qf_flash_key")
        loader = qf_vsr_flashvsr.QuantFuncFlashVSRLoader()
        try:
            # 1) Populated DiT lacking positive_conditioning + prompt_emb_name='embedded' fails loudly with actionable message
            msg = _assert_raises(
                ValueError,
                loader.load,
                "flashvsr_v1_1.safetensors",
                "embedded",
                "flashvsr_tcdecoder.safetensors",
                "embedded",
                mode="tiny_long",
                _folder_paths=fp,
                _cache_dir=tmp,
            )
            assert "posi_prompt" in msg and "positive_conditioning" in msg

            # 2) Same DiT succeeds once explicit posi_prompt artifact is selected or embedded positive_conditioning exists
            with mock.patch.object(
                qf_vsr_common,
                "create_vsr_pipe_bundle",
                return_value={"_xfm_ctx": None, "_vae_ctx": None},
            ):
                (p_explicit,) = loader.load(
                    "flashvsr_v1_1.safetensors",
                    "embedded",
                    "flashvsr_tcdecoder.safetensors",
                    "posi_prompt_emb.pth",
                    mode="tiny_long",
                    _folder_paths=fp,
                    _cache_dir=tmp,
                )
                assert p_explicit["prompt_emb_path"] is not None
                (p_emb,) = loader.load(
                    "flashvsr_embedded.safetensors",
                    "embedded",
                    "flashvsr_tcdecoder.safetensors",
                    "embedded",
                    mode="tiny_long",
                    _folder_paths=fp,
                    _cache_dir=tmp,
                )
                assert p_emb["prompt_emb_path"] is None
        finally:
            qfmp.LOADER_API_KEY.reset(tok)


def test_flashvsr_session_hoisting_corner_tiles_and_6gb_deferred_unload() -> None:
    """T33 + FlashVSR 6 GB invariant: hoist session across corner tiles; NEVER unload_vram between streaming chunks."""
    xfm_h, vae_h, sess_h = 0x6801, 0x6802, 0x6803

    class _HoistFlashLib:
        def __init__(self, *, fail_step_at: int | None = None) -> None:
            self.fail_step_at = fail_step_at
            self.events: list[Any] = []
            self.bp_wh: list[tuple[int, int]] = []
            self.bp_opts: list[dict[str, Any]] = []
            self.sp_opts: list[dict[str, Any]] = []
            self.sess_begin = 0
            self.sess_end = 0
            self.step_count = 0
            self.events: list[str] = []
            self.dec_count = 0
            self.xfm_unloads: list[int] = []
            self.vae_unloads: list[int] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b"injected FlashVSR step failure"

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
            self.xfm_unloads.append(req_val)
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

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, _p: Any) -> int:
            return qf_capi.QF_OK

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

        def qf_xfm_step_vsr(self, _s: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            self.step_count += 1
            self.sp_opts.append(json.loads(sp.options_json.decode("utf-8")) if sp.options_json else {})
            self.events.append(f"step_vsr:{int(sp.stream_chunk_index)}")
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
            # 4 tiles covering 256x256 (padded from 48x48 * 4 = 192x192 -> aligned 256x256)
            specs = [
                (0, 0, 128, 128, 0, 0, 32, 32, 0),
                (128, 0, 256, 128, 32, 0, 64, 32, 1),
                (0, 128, 128, 256, 0, 32, 32, 64, 2),
                (128, 128, 256, 256, 32, 32, 64, 64, 3),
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
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_1_3b.safetensors"))
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_tcdecoder.safetensors"))
        fp = _stub_folder_paths(tmp)

        # Arm 1: 4 tiles in > 18 GiB VRAM (24576 MiB) -> session_begin == 1, num_frames == t_lat (6)
        flib = _HoistFlashLib()
        (pipe,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            vram_budget_mb=24576,
            _folder_paths=fp,
            _lib=flib,
        )
        out_4t, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe,
            torch.zeros((2, 48, 48, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_4t.shape) == (2, 192, 192, 3)
        assert flib.sess_begin == 1 and flib.sess_end == 1 and flib.step_count == 4 and flib.dec_count == 4
        assert flib.bp_wh == [(128, 128)]
        assert flib.bp_opts[0]["num_frames"] == 6
        assert "vsr_tile_index" not in flib.bp_opts[0] and "vsr_lcsa" not in flib.bp_opts[0]
        assert flib.xfm_unloads == [] and flib.vae_unloads == []

        # Arm 1b: 16 GiB / T4 protection (<= 18 GiB) unloads DiT before TCDecoder per spatial tile
        flib_16g = _HoistFlashLib()
        (pipe_16g,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            vram_budget_mb=16384,
            _folder_paths=fp,
            _lib=flib_16g,
        )
        out_16g, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe_16g,
            torch.zeros((2, 48, 48, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_16g.shape) == (2, 192, 192, 3)
        assert flib_16g.sess_begin == 4 and flib_16g.sess_end == 4 and flib_16g.step_count == 4 and flib_16g.dec_count == 4
        assert flib_16g.xfm_unloads == [qf_capi.QF_UINT64_MAX] * 4
        pipe_16g["_vae_ctx"].vae = None
        pipe_16g["_xfm_ctx"].xfm = None

        # Arm 2: FlashVSR 6 GB low_vram_mode streaming chunks -> ZERO unload_vram between chunks; 1 unload(0) AFTER scope exit
        flib_stream = _HoistFlashLib()
        with qf_vsr_common.vsr_session_scope(max_tile_w=128, max_tile_h=128, low_vram_mode=True):
            for c_idx, (tw, th, reset_c) in enumerate(((128, 128, True), (64, 128, False))):
                qf_vsr_common.execute_native_vsr_step(
                    flib_stream,
                    xfm_ctx=pipe["_xfm_ctx"],
                    vae_ctx=pipe["_vae_ctx"],
                    tile_rgb=torch.zeros((8, th // 4, tw // 4, 3), dtype=torch.float32),
                    out_h=th,
                    out_w=tw,
                    sigma=1.0,
                    seed=7,
                    arch="flashvsr",
                    vae_arch="flashvsr_tcdecoder",
                    reset_cache=reset_c,
                    stream_chunk_index=c_idx,
                    tile_index=0,
                    torch_mod=torch,
                )
            # Inside scope after consecutive chunks: session STILL hoisted and ZERO unload_vram calls!
            assert flib_stream.sess_begin == 1 and flib_stream.sess_end == 0
            assert flib_stream.xfm_unloads == [], f"Must NOT unload_vram between FlashVSR chunks: {flib_stream.events}"
            assert flib_stream.vae_unloads == []
        # After scope exit: session_end followed by exactly ONE qf_xfm_unload_vram(QF_UINT64_MAX), ZERO vae_unload
        assert flib_stream.sess_begin == 1 and flib_stream.sess_end == 1
        assert flib_stream.xfm_unloads == [qf_capi.QF_UINT64_MAX]
        assert flib_stream.vae_unloads == []
        assert flib_stream.events == [
            "session_begin",
            "step_vsr:0",
            "decode_cond",
            "step_vsr:1",
            "decode_cond",
            "session_end",
            ("xfm_unload", qf_capi.QF_UINT64_MAX),
        ]

        # Verify FlashVSR 21f pure tail pad (21f -> 25f, zero leading duplicate, [:21] trim)
        padded_21, eff_21 = qf_vsr_common.flashvsr_frame_plan(21)
        assert (padded_21, eff_21) == (21, 25)
        seen_21_seq: list[torch.Tensor] = []
        inp_21 = torch.arange(21, dtype=torch.float32).view(21, 1, 1, 1).expand(21, 48, 48, 3).contiguous() / 21.0
        out_21, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe,
            inp_21,
            color_correction="none",
            tile_size=128,
            tile_overlap=0,
            _runner=lambda **kw: (
                seen_21_seq.append(kw["frames"][:, 0, 0, 0].clone()),
                kw["frames"].repeat_interleave(4, dim=1).repeat_interleave(4, dim=2),
            )[1],
        )
        assert [int(s.shape[0]) for s in seen_21_seq] == [25, 25, 25, 25]
        # Pure tail pad: first 21 frames equal input[0..20] (no leading 3x frame-0 pad) and tail repeats frame 20
        assert torch.allclose(seen_21_seq[0][:21], inp_21[:, 0, 0, 0])
        assert torch.allclose(seen_21_seq[0][21:], inp_21[-1:, 0, 0, 0].expand(4))
        assert tuple(out_21.shape) == (21, 192, 192, 3)
        assert torch.allclose(out_21[:, 0, 0, 0], inp_21[:, 0, 0, 0])

        # Also verify native 4-tile 21f C-API flow produces (21, 192, 192, 3) via t_lat=6 / dec_cond=21
        out_21_native, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe, inp_21, color_correction="none", tile_size=128, tile_overlap=0
        )
        assert tuple(out_21_native.shape) == (21, 192, 192, 3)

        # Arm 3: Exception mid-stream closes hoisted session cleanly without leaks
        flib_err = _HoistFlashLib(fail_step_at=2)
        _assert_raises(
            RuntimeError,
            lambda: _run_flash_two_chunks_err(flib_err, pipe),
        )
        assert flib_err.sess_begin == 1 and flib_err.sess_end == 1

        pipe["_vae_ctx"].vae = None
        pipe["_xfm_ctx"].xfm = None


def _run_flash_two_chunks_err(flib_err: Any, pipe: dict[str, Any]) -> None:
    with qf_vsr_common.vsr_session_scope(max_tile_w=128, max_tile_h=128, low_vram_mode=False):
        for c_idx in (0, 1):
            qf_vsr_common.execute_native_vsr_step(
                flib_err,
                xfm_ctx=pipe["_xfm_ctx"],
                vae_ctx=pipe["_vae_ctx"],
                tile_rgb=torch.zeros((8, 32, 32, 3), dtype=torch.float32),
                out_h=128,
                out_w=128,
                sigma=1.0,
                seed=7,
                arch="flashvsr",
                vae_arch="flashvsr_tcdecoder",
                reset_cache=(c_idx == 0),
                stream_chunk_index=c_idx,
                torch_mod=torch,
            )


def test_flashvsr_auto_vram_6gb_and_heterog_multigpu_budget() -> None:
    """Auto VRAM budget (vram_budget_mb=0, tile_size=0) clamps 6 GB before plan_vsr_tiles and respects GPU 1 in heterog multi-GPU."""
    xfm_h, vae_h, sess_h = 0x6901, 0x6902, 0x6903
    six_gib = 6 * 1024 * 1024 * 1024
    big_gib = 24 * 1024 * 1024 * 1024
    sixteen_gib = 16 * 1024 * 1024 * 1024

    class _AutoBudgetFlashLib:
        def __init__(self, vram_by_dev: dict[int, int]) -> None:
            self.vram_by_dev = dict(vram_by_dev)
            self.queried_devs: list[int] = []
            self.planned_budgets: list[int] = []
            self.xfm_unloads: list[int] = []
            self.vae_unloads: list[int] = []
            self.sess_begin = 0
            self.sess_end = 0
            self.step_count = 0
            self.events: list[str] = []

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
            self.events.append("xfm_unload")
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

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_decode(self, _v: Any, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, _bp: Any, out_s: Any) -> int:
            self.sess_begin += 1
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
                (0, 0, 128, 128, 0, 0, 32, 32, 0),
                (128, 0, 256, 128, 32, 0, 64, 32, 1),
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
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_1_3b.safetensors"))
        _write_safetensors_empty(os.path.join(tmp, "flashvsr_tcdecoder.safetensors"))
        fp = _stub_folder_paths(tmp)

        # Arm 1: 6 GB GPU with vram_budget_mb=0 + tile_size=0 -> plan_vsr_tiles sees <= 6 GiB (never 16 GiB), low_vram=True, per-tile DiT end+unload(QF_UINT64_MAX) before TCDecoder, CPU accum
        lib_6g = _AutoBudgetFlashLib({0: six_gib})
        (pipe_6g,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            vram_budget_mb=0,
            _folder_paths=fp,
            _lib=lib_6g,
        )
        out_6g, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe_6g,
            torch.zeros((2, 32, 64, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=0,
            tile_overlap=0,
        )
        assert tuple(out_6g.shape) == (2, 128, 256, 3)
        assert lib_6g.planned_budgets and all(b == six_gib for b in lib_6g.planned_budgets), (
            f"6 GB auto-tiling must pass <= 6 GiB (not 16 GiB) to plan_vsr_tiles, got {lib_6g.planned_budgets}"
        )
        assert lib_6g.sess_begin == 2 and lib_6g.sess_end == 2 and lib_6g.step_count == 2
        assert lib_6g.xfm_unloads == [qf_capi.QF_UINT64_MAX, qf_capi.QF_UINT64_MAX] and lib_6g.vae_unloads == []
        assert lib_6g.events == [
            "session_begin", "step_vsr", "session_end", "xfm_unload", "decode_cond",
            "session_begin", "step_vsr", "session_end", "xfm_unload", "decode_cond",
        ], f"6 GB spatial tiles must close and unload DiT before TCDecoder: {lib_6g.events}"

        # Verify CPU accum when run_tiled_upscale receives 16 GiB default on a 6 GB card
        alloc_devs.clear()
        lib_6g.planned_budgets.clear()
        cuda_dev0 = SimpleNamespace(type="cuda", index=0)
        cpu_dev = SimpleNamespace(type="cpu", index=None)
        out_cpu_acc = qf_vsr_common.run_tiled_upscale(
            _AllocTensor(torch.zeros((2, 32, 64, 3), dtype=torch.float32), cpu_dev),
            128,
            256,
            scale_factor=4,
            align_multiple=128,
            tile_size=0,
            tile_overlap=0,
            vram_budget_bytes=sixteen_gib,
            bytes_per_out_px=96,
            tile_fn=lambda _t, th, tw, _r: _AllocTensor(torch.zeros((2, th, tw, 3), dtype=torch.float32), cuda_dev0),
            lib=lib_6g,
            device_id=0,
            torch_mod=_AllocTorchShim,
        )
        assert tuple(out_cpu_acc.shape) == (2, 128, 256, 3)
        assert alloc_devs == ["cpu", "cpu"], f"6 GB auto-clamped run_tiled_upscale must use CPU accum, got {alloc_devs}"
        assert lib_6g.planned_budgets and all(b == six_gib for b in lib_6g.planned_budgets)

        # Arm 2: Heterog multi-GPU Dir A (GPU 0 = 24 GiB, GPU 1 = 6 GiB, primary_device_id = 1, vram_budget_mb = 0)
        lib_het = _AutoBudgetFlashLib({0: big_gib, 1: six_gib})
        (pipe_het,) = qf_vsr_flashvsr.QuantFuncFlashVSRLoader().load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            vram_budget_mb=0,
            parallel_config={"devices": [1], "strategy": "auto"},
            _folder_paths=fp,
            _lib=lib_het,
            _sm_probe=lambda _idx: 89,
            _device_count_probe=lambda: 2,
        )
        assert pipe_het["primary_device_id"] == 1
        lib_het.queried_devs.clear()
        out_het, _ = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale().upscale(
            pipe_het,
            torch.zeros((2, 32, 64, 3), dtype=torch.float32),
            color_correction="none",
            tile_size=0,
            tile_overlap=0,
        )
        assert tuple(out_het.shape) == (2, 128, 256, 3)
        assert 1 in lib_het.queried_devs and 0 not in lib_het.queried_devs, (
            f"FlashVSR on GPU 1 must probe only GPU 1, got {lib_het.queried_devs}"
        )
        assert lib_het.planned_budgets and all(b == six_gib for b in lib_het.planned_budgets)
        assert lib_het.xfm_unloads == [qf_capi.QF_UINT64_MAX, qf_capi.QF_UINT64_MAX] and lib_het.vae_unloads == []

        for p in (pipe_6g, pipe_het):
            p["_vae_ctx"].vae = None
            p["_xfm_ctx"].xfm = None


def test_flashvsr_t4_16gb_protection_cpu_dec_cond_and_host_out() -> None:
    """Verify FlashVSR low-VRAM dec_cond CPU stay, flashvsr_tcdecoder host streaming, empty_cache, GPU blend >=20G, in-place norm."""
    xfm_h, vae_h, sess_h = 0x5101, 0x5102, 0x5103
    records: dict[str, Any] = {
        "bp_opts": [],
        "dec_flags": [],
        "dec_cond_flags": [],
        "dec_cond_devs": [],
        "dec_out_dt": [],
        "pin_flags": [],
        "empty_cache_calls": 0,
        "scope_prefers": [],
    }
    cuda_dev = SimpleNamespace(type="cuda", index=0)
    cpu_dev = SimpleNamespace(type="cpu", index=None)

    class _LowFlashTensor:
        def __init__(self, t: torch.Tensor, dev: Any, pinned: bool = False) -> None:
            self._t = t
            self.shape = t.shape
            self.dtype = t.dtype
            self.device = dev
            self.pinned = pinned

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

        def element_size(self) -> int:
            return int(self._t.element_size())

        def unsqueeze(self, dim: int) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.unsqueeze(dim), self.device, self.pinned)

        def permute(self, *dims: int) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.permute(*dims), self.device, self.pinned)

        def contiguous(self) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.contiguous(), self.device, self.pinned)

        def reshape(self, *shape: int) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.reshape(*shape), self.device, self.pinned)

        def view(self, *shape: int) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.view(*shape), self.device, self.pinned)

        def clone(self) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.clone(), self.device, self.pinned)

        def squeeze(self, *args: Any) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.squeeze(*args), self.device, self.pinned)

        def clamp(self, min: float | None = None, max: float | None = None) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.clamp(min=min, max=max), self.device, self.pinned)

        def float(self) -> _LowFlashTensor:
            return _LowFlashTensor(self._t.float(), self.device, self.pinned)

        def to(self, device: Any = None, dtype: Any = None) -> _LowFlashTensor:
            new_dev = self.device
            if device is not None:
                new_dev = cuda_dev if (isinstance(device, str) and device == "cuda") or getattr(device, "type", None) == "cuda" else cpu_dev
            new_dt = dtype if dtype is not None else self.dtype
            return _LowFlashTensor(self._t.to(dtype=new_dt), new_dev, self.pinned)

        def sub_(self, val: float) -> _LowFlashTensor:
            self._t.sub_(val)
            return self

        def div_(self, other: Any) -> _LowFlashTensor:
            rhs = other._t if isinstance(other, _LowFlashTensor) else other
            self._t.div_(rhs)
            return self

        def clamp_(self, min: float | None = None, max: float | None = None) -> _LowFlashTensor:
            self._t.clamp_(min=min, max=max)
            return self

        def __mul__(self, v: Any) -> _LowFlashTensor:
            rhs = v._t if isinstance(v, _LowFlashTensor) else v
            return _LowFlashTensor(self._t * rhs, self.device, self.pinned)

        def __rmul__(self, v: Any) -> _LowFlashTensor:
            lhs = v._t if isinstance(v, _LowFlashTensor) else v
            return _LowFlashTensor(lhs * self._t, self.device, self.pinned)

        def __sub__(self, v: Any) -> _LowFlashTensor:
            rhs = v._t if isinstance(v, _LowFlashTensor) else v
            return _LowFlashTensor(self._t - rhs, self.device, self.pinned)

        def __getitem__(self, idx: Any) -> _LowFlashTensor:
            return _LowFlashTensor(self._t[idx], self.device, self.pinned)

    class _CudaShim:
        float32 = torch.float32
        float16 = torch.float16
        bfloat16 = torch.bfloat16

        class nn:
            class functional:
                @staticmethod
                def interpolate(x: Any, size: Any = None, mode: str = "bilinear", align_corners: bool = False) -> Any:
                    out_t = torch.nn.functional.interpolate(
                        x._t if isinstance(x, _LowFlashTensor) else x,
                        size=size,
                        mode=mode,
                        align_corners=align_corners,
                    )
                    dev = x.device if isinstance(x, _LowFlashTensor) else cpu_dev
                    return _LowFlashTensor(out_t, dev)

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

        class Generator:
            def __init__(self, device: Any = None) -> None:
                self._g = torch.Generator()

            def manual_seed(self, seed: int) -> None:
                self._g.manual_seed(seed)

        @staticmethod
        def device(arg: Any, idx: int | None = None) -> Any:
            return cuda_dev if arg == "cuda" else cpu_dev

        @staticmethod
        def empty(shape: tuple[int, ...], dtype: Any = None, device: Any = None, pin_memory: bool = False) -> _LowFlashTensor:
            dev = cuda_dev if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev
            if dev.type == "cpu":
                records["pin_flags"].append(bool(pin_memory))
            return _LowFlashTensor(torch.zeros(shape, dtype=dtype), dev, pinned=pin_memory)

        @staticmethod
        def zeros(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _LowFlashTensor:
            dev = cuda_dev if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev
            return _LowFlashTensor(torch.zeros(shape, dtype=dtype), dev)

        @staticmethod
        def zeros_like(x: _LowFlashTensor) -> _LowFlashTensor:
            return _LowFlashTensor(torch.zeros_like(x._t), x.device)

        @staticmethod
        def randn(shape: tuple[int, ...], dtype: Any = None, device: Any = None, generator: Any = None) -> _LowFlashTensor:
            dev = cuda_dev if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev
            return _LowFlashTensor(torch.zeros(shape, dtype=dtype), dev)

        @staticmethod
        def ones(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _LowFlashTensor:
            dev = cuda_dev if (device == "cuda" or getattr(device, "type", None) == "cuda") else cpu_dev
            return _LowFlashTensor(torch.ones(shape, dtype=dtype), dev)

    class _LowVramFlashLib:
        _qf_requires_device_ptrs = True

        def __init__(self, total_bytes: int, free_bytes: int) -> None:
            self.total_bytes = int(total_bytes)
            self.free_bytes = int(free_bytes)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_device_query_caps(self, dev_id: int, out_ptr: Any) -> int:
            out_ptr._obj.device_id = int(dev_id)
            out_ptr._obj.arch_code = 89
            out_ptr._obj.total_vram_bytes = self.total_bytes
            out_ptr._obj.free_vram_bytes = self.free_bytes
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
            records["bp_opts"].append(json.loads(bp.options_json.decode("utf-8")) if bp.options_json else {})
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

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return qf_capi.QF_OK

        def qf_xfm_step_vsr(self, _s: Any, _sp: Any) -> int:
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _v: Any, dp_ptr: Any) -> int:
            dp = dp_ptr._obj
            records["dec_flags"].append(int(dp.base.flags))
            records["dec_cond_flags"].append(int(dp.cond_flags))
            records["dec_out_dt"].append(int(dp.base.out_dtype))
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            specs = [(0, 0, 64, 64, 0, 0, 16, 16, 0), (64, 0, 128, 64, 16, 0, 32, 16, 1)]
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

    # 1) 6 GB single-tile FlashVSR: dec_cond stays HOST, flashvsr_tcdecoder gets OUTPUT_IS_HOST FP32 w/ pin_memory=False, empty_cache called
    lib_6g = _LowVramFlashLib(6 * (1 << 30), 4 * (1 << 30))
    cpu_tile = _LowFlashTensor(torch.zeros((25, 16, 16, 3), dtype=torch.float32), cpu_dev)
    res_tc = qf_vsr_common.execute_native_vsr_step(
        lib_6g,
        xfm_ctx=SimpleNamespace(xfm=ctypes.c_void_p(xfm_h), device_id=0),
        vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(vae_h), device_id=0),
        tile_rgb=cpu_tile,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=5,
        arch="flashvsr",
        vae_arch="flashvsr_tcdecoder",
        vram_budget_mb=5200,
        torch_mod=_CudaShim,
    )
    assert res_tc.device.type == "cpu" and res_tc.dtype == torch.float32
    assert tuple(res_tc.shape) == (21, 64, 64, 3)
    assert records["bp_opts"][0]["num_frames"] == 6
    assert (records["dec_cond_flags"][0] & qf_capi.QF_VAE_COND_FLAG_IS_HOST) != 0
    assert (records["dec_flags"][0] & qf_capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0
    assert records["dec_out_dt"][0] == qf_capi.QF_DTYPE_FP32
    assert records["pin_flags"] == [False]
    assert records["empty_cache_calls"] >= 2

    # 2) !reset_cache streaming chunk t=24 -> t_lat = 24 // 4 = 6
    records["bp_opts"].clear()
    qf_vsr_common.execute_native_vsr_step(
        lib_6g,
        xfm_ctx=SimpleNamespace(xfm=ctypes.c_void_p(xfm_h), device_id=0),
        vae_ctx=SimpleNamespace(vae=ctypes.c_void_p(vae_h), device_id=0),
        tile_rgb=_LowFlashTensor(torch.zeros((24, 16, 16, 3), dtype=torch.float32), cpu_dev),
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=5,
        arch="flashvsr",
        vae_arch="flashvsr_tcdecoder",
        reset_cache=False,
        vram_budget_mb=16384,
        torch_mod=_CudaShim,
    )
    assert records["bp_opts"][0]["num_frames"] == 6

    # 3) allow_gpu_blend gating: 16 GiB -> False; 24 GiB w/ 2 GiB free -> False; 24 GiB w/ 16 GiB free -> True + in-place norm
    for tot, free, expected_gpu in (
        (16 * (1 << 30), 14 * (1 << 30), False),
        (24 * (1 << 30), 2 * (1 << 30), False),
        (24 * (1 << 30), 16 * (1 << 30), True),
    ):
        probe_lib = _LowVramFlashLib(tot, free)
        seen_pref: list[bool] = []

        def _tile_cb(tile_in: Any, th: int, tw: int, _rect: Any) -> Any:
            sc = qf_vsr_common._current_vsr_session_scope()  # noqa: SLF001
            seen_pref.append(bool(sc and sc.prefer_gpu_output))
            out = torch.full((int(tile_in.shape[0]), th, tw, 3), 1.5, dtype=torch.float32)
            return out

        blended = qf_vsr_common.run_tiled_upscale(
            torch.zeros((4, 16, 32, 3), dtype=torch.float32),
            64,
            128,
            scale_factor=4,
            align_multiple=64,
            tile_size=64,
            tile_overlap=0,
            vram_budget_bytes=tot,
            bytes_per_out_px=12,
            tile_fn=_tile_cb,
            lib=probe_lib,
            device_id=0,
            torch_mod=torch,
        )
        assert seen_pref == [expected_gpu, expected_gpu], (
            f"GPU blend gating mismatch for tot={tot} free={free}: expected {[expected_gpu, expected_gpu]}, got {seen_pref}"
        )
        # In-place accum clamp_(0.0, 1.0) clamps 1.5 -> 1.0 cleanly
        assert float(blended.max().item()) == 1.0 and float(blended.min().item()) == 1.0


def test_flashvsr_native_multigpu_reconcile_entitlement_and_fail_closed() -> None:
    """Verify FlashVSR native (non-_runner) multi-GPU reconciliation, entitlement, and conflict fail-closed."""
    xfm_h, vae_h, sess_h = 0x8101, 0x8102, 0x8103

    class _NativeMgFlashLib:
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
                p.out_eff_tile_h[0] = 128
            if p.out_eff_tile_w:
                p.out_eff_tile_w[0] = 128
            if p.out_tiles_cap >= 1 and p.out_tiles:
                r = p.out_tiles[0]
                r.in_x0, r.in_y0, r.in_x1, r.in_y1 = 0, 0, 16, 16
                r.out_x0, r.out_y0, r.out_x1, r.out_y1 = 0, 0, 64, 64
                r.tile_index = 0
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        dit = os.path.join(tmp, "flashvsr_1_3b.safetensors")
        tc_vae = os.path.join(tmp, "flashvsr_tcdecoder.safetensors")
        _write_safetensors_empty(dit)
        _write_safetensors_empty(tc_vae)
        fp = _stub_folder_paths(tmp)
        mg_lib = _NativeMgFlashLib()
        loader = qf_vsr_flashvsr.QuantFuncFlashVSRLoader()
        upscaler = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale()
        inp = torch.zeros((2, 16, 16, 3), dtype=torch.float32)

        (pipe_1g,) = loader.load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
            _folder_paths=fp,
            _lib=mg_lib,
        )
        (pipe_2g,) = loader.load(
            "flashvsr_1_3b.safetensors",
            "embedded",
            "flashvsr_tcdecoder.safetensors",
            "embedded",
            mode="tiny_long",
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
                # 1) 1-GPU free paths (parallel_config=None and matching single-device) make zero entitlement calls
                out_1g, _ = upscaler.upscale(
                    pipe_1g, inp, color_correction="none", tile_size=128, tile_overlap=0
                )
                assert tuple(out_1g.shape) == (2, 64, 64, 3)
                out_1g_match, _ = upscaler.upscale(
                    pipe_1g,
                    inp,
                    color_correction="none",
                    tile_size=128,
                    tile_overlap=0,
                    parallel_config={"devices": [0], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert tuple(out_1g_match.shape) == (2, 64, 64, 3)
                assert spy_ent.call_count == 0
                assert mg_lib.entitlement_checks == []

                # 2) Conflict: 1-GPU pipe + multi-GPU execution override -> fail-closed ValueError referencing Loader
                msg_1g_to_2g = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_1g,
                    inp,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncFlashVSRLoader" in msg_1g_to_2g

                # 3) Conflict: 1-GPU pipe (dev 0) + wrong single-device override [1] -> fail-closed ValueError
                msg_dev_mismatch = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_1g,
                    inp,
                    parallel_config={"devices": [1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncFlashVSRLoader" in msg_dev_mismatch

                # 4) Positive: matching 2-GPU native execution invokes entitlement once and succeeds
                out_2g, _ = upscaler.upscale(
                    pipe_2g,
                    inp,
                    color_correction="none",
                    tile_size=128,
                    tile_overlap=0,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert tuple(out_2g.shape) == (2, 64, 64, 3)
                assert spy_ent.call_count == 1
                assert mg_lib.entitlement_checks == [(2, 0)]

                # 5) Conflict: mismatched device order or strategy against loaded 2-GPU pipe -> ValueError
                msg_swap_devs = _assert_raises(
                    ValueError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    parallel_config={"devices": [1, 0], "strategy": "auto"},
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
                assert "QuantFuncFlashVSRLoader" in msg_swap_devs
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
                        "flashvsr_1_3b.safetensors",
                        "embedded",
                        "flashvsr_tcdecoder.safetensors",
                        "embedded",
                        mode="tiny_long",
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
                assert "QuantFuncFlashVSRLoader" in msg_swap_strat

                # 6) Negative: multi-GPU entitlement failure fails closed on both native and _runner paths
                mg_lib.authorized = False
                _assert_raises(
                    RuntimeError,
                    upscaler.upscale,
                    pipe_2g,
                    inp,
                    color_correction="none",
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
                    color_correction="none",
                    tile_size=128,
                    tile_overlap=0,
                    parallel_config={"devices": [0, 1], "strategy": "auto"},
                    _runner=lambda **_kw: torch.zeros((2, 64, 64, 3)),
                    _sm_probe=lambda _i: 89,
                    _device_count_probe=lambda: 2,
                )
        finally:
            for p in (pipe_1g, pipe_2g):
                p["_vae_ctx"].vae = None
                p["_xfm_ctx"].xfm = None


def test_torch216_restricted_legacy_nonzip_pth_security_and_parity() -> None:
    """Verify PyTorch >= 2.16 non-ZIP `.pth` fallback: positive roundtrip, SeedVR2 pos_emb, CWE-908, CWE-770, RCE, sparse & mutations."""
    import collections
    import io
    import pickle
    import struct
    from qf_internal.vsr import ckpt_convert as cc
    from qf_internal.vsr import seedvr2 as sv2

    class _Torch216Proxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(torch, name)

        def load(self, f: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("weights_only", False):
                raise pickle.UnpicklingError(
                    "Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format"
                )
            return torch.load(f, *args, **kwargs)

    class _TorchOtherUnpicklingProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(torch, name)

        def load(self, f: Any, *args: Any, **kwargs: Any) -> Any:
            raise pickle.UnpicklingError("Weights only load failed: unsupported global foo.Bar")

    t216 = _Torch216Proxy()

    with tempfile.TemporaryDirectory() as tmp:
        models_dir = os.path.join(tmp, "models")
        cache_dir = os.path.join(tmp, "cache")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        # 1) Positive: single FP16 tensor, nested OrderedDict, and shared storage views under simulated PyTorch 2.16
        want_t = torch.arange(24, dtype=torch.float16).reshape(1, 3, 8)
        p_single = os.path.join(models_dir, "posi_prompt_emb.pth")
        torch.save(want_t, p_single, _use_new_zipfile_serialization=False)
        out_st = cc.ensure_safetensors_artifact(p_single, allowed_roots=[models_dir], cache_dir=cache_dir, torch_mod=t216)
        from safetensors.torch import load_file as _st_load_file
        assert torch.equal(_st_load_file(out_st)["positive_conditioning"], want_t)

        backing = torch.arange(16, dtype=torch.float32)
        nested = collections.OrderedDict([("state_dict", collections.OrderedDict([("a", backing[:8]), ("b", backing[8:])]))])
        p_nested = os.path.join(models_dir, "nested.pth")
        torch.save(nested, p_nested, _use_new_zipfile_serialization=False)
        out_nested = cc.ensure_safetensors_artifact(p_nested, allowed_roots=[models_dir], cache_dir=cache_dir, torch_mod=t216)
        got_nested = _st_load_file(out_nested)
        assert torch.equal(got_nested["a"], backing[:8]) and torch.equal(got_nested["b"], backing[8:])

        # 2) Positive: SeedVR2 pos_emb legacy non-ZIP `.pth` routed through load_torch_weights_only_compat
        p_pos = os.path.join(models_dir, "pos_emb.pth")
        want_pos = torch.randn((4, 5120), dtype=torch.bfloat16)
        torch.save(want_pos, p_pos, _use_new_zipfile_serialization=False)
        orig_torch_load = torch.load
        try:
            torch.load = t216.load  # type: ignore[assignment]
            got_pos = sv2._load_pos_emb_from_path_bounded(
                p_pos,
                expected_dim=5120,
                max_bytes=16 << 20,
                follow_symlink=False,
                allowed_real_roots=[os.path.realpath(models_dir)],
                strict_errors=True,
            )
            assert got_pos is not None and torch.equal(got_pos, want_pos)
        finally:
            torch.load = orig_torch_load

        # 3) Negative: non-zipfile UnpicklingError converts cleanly to ValueError("weights_only")
        msg_other = _assert_raises(
            ValueError,
            cc.load_torch_weights_only_compat,
            io.BytesIO(b"junk"),
            _TorchOtherUnpicklingProxy(),
            max_unpacked_bytes=1024,
        )
        assert "weights_only" in msg_other.lower()

        # 4) Negative: RCE os.system & sparse tensor rejected under weights_only (zero execution)
        class _RCE:
            def __reduce__(self) -> tuple[Any, tuple[str]]:
                return (os.system, ("echo SHOULD_NEVER_EXEC_RCE",))

        p_rce = os.path.join(models_dir, "rce.pth")
        torch.save({"evil": _RCE()}, p_rce, _use_new_zipfile_serialization=False)
        msg_rce = _assert_raises(
            ValueError,
            cc.ensure_safetensors_artifact,
            p_rce,
            allowed_roots=[models_dir],
            cache_dir=cache_dir,
            torch_mod=t216,
        )
        assert "weights_only" in msg_rce.lower() and "disallowed global" in msg_rce.lower()

        p_sp = os.path.join(models_dir, "sparse.pth")
        torch.save(
            {"sp": torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2))},
            p_sp,
            _use_new_zipfile_serialization=False,
        )
        msg_sp = _assert_raises(
            ValueError,
            cc.ensure_safetensors_artifact,
            p_sp,
            allowed_roots=[models_dir],
            cache_dir=cache_dir,
            torch_mod=t216,
        )
        assert "weights_only" in msg_sp.lower()

        # 5) Negative CWE-908: omitted storage_keys (uninitialized heap leak), duplicate storage_key, and view_key in storage_keys
        def _craft_legacy(storage_numel: int, keys_list: list[Any], raw_tail: bytes = b"", view_meta: Any = None) -> io.BytesIO:
            buf = io.BytesIO()
            pickle.dump(torch.serialization.MAGIC_NUMBER, buf, protocol=2)
            pickle.dump(torch.serialization.PROTOCOL_VERSION, buf, protocol=2)
            pickle.dump({"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 4}}, buf, protocol=2)

            class _Ref:
                pass

            class _P(pickle.Pickler):
                def persistent_id(self, obj: Any) -> Any:
                    if isinstance(obj, _Ref):
                        return ("storage", torch.ByteStorage, "0", "cpu", storage_numel, view_meta)
                    return None

            _P(buf, protocol=2).dump(_Ref())
            pickle.dump(keys_list, buf, protocol=2)
            buf.write(raw_tail)
            buf.seek(0)
            return buf

        # 5a) Omitted root storage key -> rejected (CWE-908)
        msg_unpop = _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_legacy(16, []),
            torch,
            max_unpacked_bytes=1 << 20,
        )
        assert "unpopulated" in msg_unpop.lower()

        # 5b) Duplicate root storage key -> rejected
        tail_dup = struct.pack("<q", 4) + b"AAAA" + struct.pack("<q", 4) + b"BBBB"
        msg_dup = _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_legacy(4, ["0", "0"], tail_dup),
            torch,
            max_unpacked_bytes=1 << 20,
        )
        assert "duplicate" in msg_dup.lower()

        # 5c) View key passed in storage_keys -> rejected
        tail_v = struct.pack("<q", 4) + b"AAAA" + struct.pack("<q", 4) + b"BBBB"
        msg_vk = _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_legacy(4, ["0", "v0"], tail_v, view_meta=("v0", 0, 4)),
            torch,
            max_unpacked_bytes=1 << 20,
        )
        assert "unknown storage key" in msg_vk.lower()

        # 6) Negative CWE-770: tiny file claiming 512 MiB storage MUST fail before allocation
        msg_dos = _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_legacy(512 * 1024 * 1024, ["0"]),
            torch,
            max_unpacked_bytes=4 << 30,
        )
        assert "exceeds limit" in msg_dos.lower()

        # 7) Custom max_unpacked_bytes error message reports actual limit (not hardcoded 4 GiB)
        with open(p_single, "rb") as fh:
            msg_cap = _assert_raises(
                ValueError,
                cc._load_legacy_nonzip_pth_restricted,
                fh,
                torch,
                max_unpacked_bytes=16,
            )
            assert "max_unpacked_bytes=16" in msg_cap

        # 8) Multi-chunk readinto loop (> 4 MiB: 4 MiB + 16 B) verifies multi-iteration copy & tail chunk
        want_big = torch.arange(2_097_160, dtype=torch.int16)
        p_big = os.path.join(models_dir, "big_chunked.pth")
        torch.save(want_big, p_big, _use_new_zipfile_serialization=False)
        with open(p_big, "rb") as fh:
            got_big = cc.load_torch_weights_only_compat(fh, t216, max_unpacked_bytes=16 << 20)
        assert torch.equal(got_big, want_big)

        # 9) Positive view_metadata slice value verification & empty 0-numel storage
        tail_view = struct.pack("<q", 8) + bytes(range(10, 18))
        got_view = cc._load_legacy_nonzip_pth_restricted(
            _craft_legacy(8, ["0"], tail_view, view_meta=("v0", 2, 4)),
            torch,
            max_unpacked_bytes=1 << 20,
        )
        assert list(got_view) == [12, 13, 14, 15]
        got_empty = cc._load_legacy_nonzip_pth_restricted(
            _craft_legacy(0, ["0"], struct.pack("<q", 0)),
            torch,
            max_unpacked_bytes=1 << 20,
        )
        assert len(got_empty) == 0

        # 10) Complete negative branch matrix: empty/magic/proto/endian/BUILD/collisions/hashability/truncation
        def _craft_custom(
            refs: list[tuple[Any, ...]],
            keys_list: Any,
            raw_tail: bytes = b"",
            *,
            magic: Any = torch.serialization.MAGIC_NUMBER,
            proto: Any = torch.serialization.PROTOCOL_VERSION,
            sys_info: Any = None,
        ) -> io.BytesIO:
            buf = io.BytesIO()
            pickle.dump(magic, buf, protocol=2)
            pickle.dump(proto, buf, protocol=2)
            pickle.dump(
                {"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 4}}
                if sys_info is None
                else sys_info,
                buf,
                protocol=2,
            )
            markers = [object() for _ in refs]
            ref_map = {id(m): r for m, r in zip(markers, refs)}

            class _P2(pickle.Pickler):
                def persistent_id(self, obj: Any) -> Any:
                    return ref_map.get(id(obj))

            _P2(buf, protocol=2).dump(markers)
            pickle.dump(keys_list, buf, protocol=2)
            buf.write(raw_tail)
            buf.seek(0)
            return buf

        assert "empty file" in _assert_raises(ValueError, cc._load_legacy_nonzip_pth_restricted, io.BytesIO(b""), torch, max_unpacked_bytes=1024).lower()
        assert "invalid magic number" in _assert_raises(ValueError, cc._load_legacy_nonzip_pth_restricted, _craft_custom([], [], magic=12345), torch, max_unpacked_bytes=1024).lower()
        assert "unsupported protocol version" in _assert_raises(ValueError, cc._load_legacy_nonzip_pth_restricted, _craft_custom([], [], proto=999), torch, max_unpacked_bytes=1024).lower()
        assert "unsupported sys_info endianness" in _assert_raises(ValueError, cc._load_legacy_nonzip_pth_restricted, _craft_custom([], [], sys_info={"little_endian": False}), torch, max_unpacked_bytes=1024).lower()

        # Pickle BUILD opcode targeting _StorageTag.__setstate__ -> rejected
        buf_build = io.BytesIO()
        pickle.dump(torch.serialization.MAGIC_NUMBER, buf_build, protocol=2)
        pickle.dump(torch.serialization.PROTOCOL_VERSION, buf_build, protocol=2)
        pickle.dump({"little_endian": True}, buf_build, protocol=2)
        buf_build.write(b"\x80\x02ctorch\nByteStorage\n}\x8c\x05dtypeq\x00Nsb.")
        buf_build.seek(0)
        assert "storage tag mutation forbidden" in _assert_raises(ValueError, cc._load_legacy_nonzip_pth_restricted, buf_build, torch, max_unpacked_bytes=1024).lower()

        assert "storage dtype mismatch" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom(
                [("storage", torch.ByteStorage, "0", "cpu", 4, None), ("storage", torch.FloatStorage, "0", "cpu", 4, None)],
                ["0"],
                struct.pack("<q", 4) + b"AAAA",
            ),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "view/root key collision" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, ("0", 0, 2))], ["0"], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "root/view key collision" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom(
                [("storage", torch.ByteStorage, "0", "cpu", 4, ("v0", 0, 2)), ("storage", torch.ByteStorage, "v0", "cpu", 4, None)],
                ["0", "v0"],
                struct.pack("<q", 4) + b"AAAA" + struct.pack("<q", 4) + b"BBBB",
            ),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "non-hashable root_key" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom([("storage", torch.ByteStorage, ["bad"], "cpu", 4, None)], [], b""),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "non-hashable view_key" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, (["bad"], 0, 2))], ["0"], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "non-hashable storage_key" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, None)], [["bad"]], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "storage view out of range" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, ("v0", 2, 4))], ["0"], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "invalid storage key table" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, None)], "0", struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "truncated storage header" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_legacy(4, ["0"], b"\x01\x02"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "storage length mismatch" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_legacy(4, ["0"], struct.pack("<q", 2) + b"AA"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()
        assert "truncated storage payload" in _assert_raises(
            ValueError,
            cc._load_legacy_nonzip_pth_restricted,
            _craft_legacy(4, ["0"], struct.pack("<q", 4) + b"AA"),
            torch,
            max_unpacked_bytes=1 << 20,
        ).lower()


def test_flashvsr_lq_proj_mode_default_buffer_and_v1_v11_contract() -> None:
    """Verify FlashVSR defaults to buffer (v1.0), docs/tooltip match v1.0/v1.1, and causal (v1.1) override passes through."""
    import inspect
    from pathlib import Path

    root = Path(REPO_ROOT)
    cfg = json.loads((root / "configs" / "flashvsr" / "qf_native.json").read_text(encoding="utf-8"))
    assert cfg["vsr_config"]["default_lq_proj_mode"] == "buffer"

    lqp_spec = qf_vsr_flashvsr.QuantFuncFlashVSRLoader.INPUT_TYPES()["required"]["lq_proj_mode"]
    assert lqp_spec[1]["default"] == "buffer"
    tip = lqp_spec[1]["tooltip"]
    assert "buffer (FlashVSR v1.0)" in tip and "causal (FlashVSR v1.1)" in tip
    assert "causal (v1)" not in tip and "buffer (v1.1" not in tip
    assert inspect.signature(qf_vsr_flashvsr.QuantFuncFlashVSRLoader.load).parameters["lq_proj_mode"].default == "buffer"

    wf = json.loads((root / "example_workflows" / "QuantFunc-Upscale-FlashVSR-4K.json").read_text(encoding="utf-8"))
    note = next(n for n in wf["nodes"] if n["type"] == "MarkdownNote")
    for txt in (note["widgets_values"][0], note["widgets_values_named"]["text"]):
        assert "`buffer` for FlashVSR v1.0, `causal` for FlashVSR v1.1" in txt
        assert "`buffer` 对应 FlashVSR v1.0，`causal` 对应 FlashVSR v1.1" in txt
        assert "`causal` for FlashVSR v1," not in txt and "`buffer` for FlashVSR+ v1.1" not in txt
        assert "`causal` 对应 FlashVSR，" not in txt and "`buffer` 对应 FlashVSR+" not in txt
    n_loader = next(n for n in wf["nodes"] if n["type"] == "QuantFuncFlashVSRLoader")
    assert n_loader["widgets_values"][4] == "buffer"
    assert n_loader["widgets_values_named"]["lq_proj_mode"] == "buffer"

    # Runtime default ("buffer"), missing-key fallback ("buffer"), explicit override ("causal"), and invalid rejection
    with tempfile.TemporaryDirectory() as tmp:
        models_dir = os.path.join(tmp, "models")
        cache_dir = os.path.join(tmp, "cache")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
        _write_safetensors_empty(os.path.join(models_dir, "flashvsr_1_3b.safetensors"))
        _write_safetensors_empty(os.path.join(models_dir, "tcdecoder.safetensors"))
        fp = _stub_folder_paths(models_dir)
        qfmp = qf_vsr_common.get_qfmp_module()
        tok = qfmp.LOADER_API_KEY.set("qf_flash_key")
        try:
            seen_modes: list[str] = []

            def _runner(**kwargs: Any) -> torch.Tensor:
                seen_modes.append(str(kwargs["lq_proj_mode"]))
                fr = kwargs["frames"]
                return torch.zeros((int(fr.shape[0]), kwargs["out_h"], kwargs["out_w"], 3), dtype=fr.dtype)

            loader = qf_vsr_flashvsr.QuantFuncFlashVSRLoader()
            (pipe_def,) = loader.load(
                "flashvsr_1_3b.safetensors",
                "embedded",
                "tcdecoder.safetensors",
                "embedded",
                _folder_paths=fp,
                _cache_dir=cache_dir,
                _runner=_runner,
                _sm_probe=lambda _i: 120,
                _device_count_probe=lambda: 1,
            )
            assert pipe_def["lq_proj_mode"] == "buffer"
            assert pipe_def["create_config"]["lq_proj_mode"] == "buffer"
            assert pipe_def["node_metadata"]["lq_proj_mode"] == "buffer"

            (pipe_v11,) = loader.load(
                "flashvsr_1_3b.safetensors",
                "embedded",
                "tcdecoder.safetensors",
                "embedded",
                lq_proj_mode="causal",
                _folder_paths=fp,
                _cache_dir=cache_dir,
                _runner=_runner,
                _sm_probe=lambda _i: 120,
                _device_count_probe=lambda: 1,
            )
            assert pipe_v11["lq_proj_mode"] == "causal"
            assert pipe_v11["create_config"]["lq_proj_mode"] == "causal"

            upscaler = qf_vsr_flashvsr.QuantFuncFlashVSRUpscale()
            pipe_missing = {k: v for k, v in pipe_def.items() if k != "lq_proj_mode"}
            upscaler.upscale(pipe_missing, torch.zeros((2, 16, 16, 3)), tile_size=128, tile_overlap=0)
            upscaler.upscale(pipe_v11, torch.zeros((2, 16, 16, 3)), tile_size=128, tile_overlap=0)
            assert seen_modes == ["buffer", "causal"]

            _assert_raises(
                ValueError,
                loader.load,
                "flashvsr_1_3b.safetensors",
                "embedded",
                "tcdecoder.safetensors",
                "embedded",
                lq_proj_mode="bogus",
                _folder_paths=fp,
                _cache_dir=cache_dir,
            )
        finally:
            qfmp.LOADER_API_KEY.reset(tok)

    # Source mutation check: neither loader default nor upscale fallback may regress to "causal"
    fv_src = (root / "qf_internal" / "vsr" / "flashvsr.py").read_text(encoding="utf-8")
    assert 'lq_proj_mode: str = "buffer",' in fv_src
    assert 'flashvsr_pipe.get("lq_proj_mode", "buffer")' in fv_src
    assert 'lq_proj_mode: str = "causal"' not in fv_src
    assert 'flashvsr_pipe.get("lq_proj_mode", "causal")' not in fv_src


def run_all() -> None:
    test_u27_u28_legacy_ckpt_pth_security_bridge()
    test_flashvsr_loader_4artifacts_and_upscale()
    test_flashvsr_lq_proj_mode_default_buffer_and_v1_v11_contract()
    test_flashvsr_native_capi_non_runner_e2e_and_fail_closed()
    test_flashvsr_compute_dtype_sm89_sm75_and_last_error()
    test_flashvsr_cond_range_seeded_euler_and_producer_stream()
    test_flashvsr_loader_requires_posi_prompt_when_dit_lacks_embedded_cond()
    test_flashvsr_session_hoisting_corner_tiles_and_6gb_deferred_unload()
    test_flashvsr_auto_vram_6gb_and_heterog_multigpu_budget()
    test_flashvsr_t4_16gb_protection_cpu_dec_cond_and_host_out()
    test_flashvsr_native_multigpu_reconcile_entitlement_and_fail_closed()
    test_torch216_restricted_legacy_nonzip_pth_security_and_parity()
    print("OK: vsr_flashvsr_node_test passed (12/12)")


if __name__ == "__main__":
    run_all()
