"""Unit, end-to-end, security, OpSec, and mutation tests for `QuantFuncSaveVideo`."""
from __future__ import annotations

import ast
from fractions import Fraction
import inspect
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
from unittest import mock

import av
import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _banned_terms  # noqa: E402
from qf_internal.nodes import save_video_node as sv  # noqa: E402
from qf_internal.runtime_policy import cache_registry as cr  # noqa: E402


def _make_fake_folder_paths(output_dir: Path, *, override_folder: Path | None = None):
    counter_box = [1]

    def get_output_directory():
        return str(output_dir)

    def get_save_image_path(prefix, out_dir, _w=0, _h=0):
        rel = Path(prefix.replace("\\", "/"))
        sub = "" if str(rel.parent) == "." else str(rel.parent)
        base = rel.name
        folder = override_folder if override_folder is not None else (Path(out_dir) / sub)
        c = counter_box[0]
        counter_box[0] += 1
        return str(folder), base, c, sub, prefix

    return SimpleNamespace(
        get_output_directory=get_output_directory,
        get_save_image_path=get_save_image_path,
    )


def _run_save_with_output_dir(output_dir: Path, *, override_folder: Path | None = None, **kwargs):
    fp_stub = _make_fake_folder_paths(output_dir, override_folder=override_folder)
    node = sv.QuantFuncSaveVideo()
    with mock.patch.dict(sys.modules, {"folder_paths": fp_stub}):
        return node.save_video(**kwargs)


def _probe_mp4(path: Path) -> dict:
    with av.open(str(path)) as container:
        vstreams = [s for s in container.streams if s.type == "video"]
        astreams = [s for s in container.streams if s.type == "audio"]
        frame_count = 0
        width = height = 0
        pix_fmt = None
        if vstreams:
            vs = vstreams[0]
            width, height = int(vs.codec_context.width), int(vs.codec_context.height)
            pix_fmt = vs.codec_context.pix_fmt
            for _frame in container.decode(video=0):
                frame_count += 1
        chapters = list(container.chapters()) if callable(getattr(container, "chapters", None)) else []
        return {
            "video_streams": len(vstreams),
            "audio_streams": len(astreams),
            "audio_codec": astreams[0].codec_context.name if astreams else None,
            "audio_channels": astreams[0].codec_context.channels if astreams else 0,
            "audio_sample_rate": astreams[0].codec_context.sample_rate if astreams else 0,
            "video_codec": vstreams[0].codec_context.name if vstreams else None,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "pix_fmt": pix_fmt,
            "metadata": dict(container.metadata or {}),
            "chapters": chapters,
        }


def _make_gradient_frames(t: int, h: int, w: int, *, channels: int = 3, dtype=torch.float32) -> torch.Tensor:
    y = torch.linspace(0.0, 1.0, h, dtype=torch.float32).view(1, h, 1, 1)
    x = torch.linspace(0.0, 1.0, w, dtype=torch.float32).view(1, 1, w, 1)
    f = torch.linspace(0.0, 1.0, t, dtype=torch.float32).view(t, 1, 1, 1)
    r = (x + 0.5 * f).clamp(0.0, 1.0)
    g = (y + 0.25 * f).clamp(0.0, 1.0)
    b = (1.0 - x * 0.5).clamp(0.0, 1.0)
    rgb = torch.cat([r.expand(t, h, w, 1), g.expand(t, h, w, 1), b.expand(t, h, w, 1)], dim=-1)
    if channels == 4:
        rgb = torch.cat([rgb, torch.ones((t, h, w, 1), dtype=torch.float32)], dim=-1)
    if dtype == torch.uint8:
        return (rgb * 255.0).clamp(0.0, 255.0).to(torch.uint8)
    return rgb.to(dtype=dtype)


def _make_sine_audio(duration_sec: float = 0.5, sample_rate: int = 48000, channels: int = 2, batch: bool = True):
    n = int(duration_sec * sample_rate)
    t = torch.arange(n, dtype=torch.float32) / float(sample_rate)
    sig = 0.25 * torch.sin(2.0 * np.pi * 440.0 * t)
    wav = sig.unsqueeze(0).expand(channels, n).contiguous().clone()
    if batch:
        wav = wav.unsqueeze(0)
    return {"waveform": wav, "sample_rate": sample_rate}


def test_registry_and_node_contract_and_banned_terms():
    probe = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
        f"sys.path.insert(0, {str(_TESTS_DIR)!r})\n"
        "from _source_map import install_comfy_stubs\n"
        "with install_comfy_stubs():\n"
        "    reg = importlib.import_module('qf_internal.nodes.registry')\n"
        "    from qf_internal.nodes.save_video_node import QuantFuncSaveVideo\n"
        "    assert 'QuantFuncSaveVideo' in reg.NODE_CLASS_MAPPINGS\n"
        "    assert reg.NODE_CLASS_MAPPINGS['QuantFuncSaveVideo'] is QuantFuncSaveVideo\n"
        "    assert reg.NODE_DISPLAY_NAME_MAPPINGS['QuantFuncSaveVideo'] == 'QuantFunc Save Video'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"registry probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    cls = sv.QuantFuncSaveVideo
    assert cls.OUTPUT_NODE is True
    assert cls.RETURN_TYPES == ("VIDEO",)
    assert cls.RETURN_NAMES == ("video",)
    assert cls.FUNCTION == "save_video"
    spec = cls.INPUT_TYPES()
    assert set(spec["required"]) == {"filename_prefix", "encoder", "crf", "preset"}
    assert set(spec["optional"]) == {"video", "images", "audio", "fps"}
    assert set(spec["hidden"]) == {"prompt", "extra_pnginfo"}
    assert spec["required"]["encoder"][0] == ["auto", "nvenc", "libx264"]
    assert spec["required"]["preset"][0] == ["fast", "veryfast", "medium"]
    assert spec["required"]["crf"][1]["default"] == 18
    assert spec["optional"]["fps"][1]["default"] == 24.0

    # OpSec / banned-term audit on description, tooltips, and entire source file
    texts = [cls.DESCRIPTION]
    for grp in ("required", "optional"):
        for _k, v in spec[grp].items():
            if len(v) > 1 and isinstance(v[1], dict) and "tooltip" in v[1]:
                texts.append(v[1]["tooltip"])
    for txt in texts:
        assert _banned_terms.desc_hits(txt) == [], txt
        assert _banned_terms.term_hits(txt) == [], txt
    src = Path(sv.__file__).read_text(encoding="utf-8")
    assert _banned_terms.term_hits(src) == []


def test_e2e_ffmpeg_images_audio_metadata_roundtrip_and_permissions():
    ffmpeg_exe = sv._find_ffmpeg_executable()
    assert ffmpeg_exe is not None, "Expected bundled imageio_ffmpeg or system ffmpeg in test environment"

    sv._clear_nvenc_probe_cache()
    frames = _make_gradient_frames(20, 64, 64, dtype=torch.float32)
    audio = _make_sine_audio(duration_sec=0.8, sample_rate=48000, channels=2, batch=True)
    prompt = {"1": {"class_type": "QuantFuncSaveVideo"}}
    tricky_extra = {
        "a": "end\\",
        "b": "secret",
        "[CHAPTER]": "secval",
        "c": "after",
        "extra": "C:\\dir\\",
        "eq_key=x": "eqval",
        "cr_val": "line1\r\nline2",
        "workflow": {"ok": True, "notes": "hello=world;semi#hash\r\nline2"},
        "large_blob": "L" * 20_000,
    }
    raw_meta = sv._build_metadata_dict(prompt, tricky_extra)
    cli_split, file_split = sv._split_ffmpeg_metadata(raw_meta)
    # Normal prompt/workflow/metadata stay out of /proc/<pid>/cmdline; eq_key=x stays in ffmetadata.txt
    assert "prompt" in file_split and "prompt" not in cli_split
    assert "workflow" in file_split and "workflow" not in cli_split
    assert "b" in file_split and "[CHAPTER]" in file_split and "c" in file_split
    assert "eq_key=x" in file_split and "eq_key=x" not in cli_split
    assert "a" in cli_split and "extra" in cli_split and "cr_val" in cli_split
    # Oversized 150 KiB trailing-'\\' value stays in file_meta (never causes E2BIG)
    big_bs_cli, big_bs_file = sv._split_ffmpeg_metadata({"huge_bs": "X" * 150_000 + "\\", "after_k": "ok"})
    assert "huge_bs" not in big_bs_cli and "huge_bs" in big_bs_file
    assert list(big_bs_file.keys())[-1] == "huge_bs"

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        old_umask = os.umask(0o022)
        try:
            res = _run_save_with_output_dir(
                out_dir,
                filename_prefix="video/test_e2e",
                encoder="auto",
                crf=18,
                preset="veryfast",
                images=frames,
                audio=audio,
                fps=24.0,
                prompt=prompt,
                extra_pnginfo=tricky_extra,
            )
        finally:
            os.umask(old_umask)
        assert res["ui"]["animated"] == (True,)
        assert "result" in res and isinstance(res["result"], tuple) and len(res["result"]) == 1
        entry = res["ui"]["images"][0]
        assert entry["subfolder"] == "video"
        assert entry["type"] == "output"
        assert entry["filename"].endswith(".mp4")

        mp4 = out_dir / entry["subfolder"] / entry["filename"]
        assert mp4.is_file() and mp4.stat().st_size > 0
        if os.name != "nt":
            mode = stat.S_IMODE(mp4.stat().st_mode)
            assert mode == 0o644, f"Expected 0o644 under umask 0o022, got {oct(mode)}"
        assert list((out_dir / "video").glob("*.tmp.mp4")) == []

        info = _probe_mp4(mp4)
        assert info["video_streams"] == 1
        assert info["audio_streams"] == 1
        assert info["video_codec"] == "h264"
        assert info["audio_codec"] == "aac"
        assert info["audio_channels"] == 2
        assert info["frame_count"] == 20
        assert (info["width"], info["height"]) == (64, 64)
        assert info["pix_fmt"] == "yuv420p"
        assert info["chapters"] == []
        assert json.loads(info["metadata"]["prompt"]) == prompt
        assert info["metadata"]["a"] == "end\\"
        assert info["metadata"]["b"] == "secret"
        assert info["metadata"]["[CHAPTER]"] == "secval"
        assert info["metadata"]["c"] == "after"
        assert info["metadata"]["extra"] == "C:\\dir\\"
        assert info["metadata"]["eq_key=x"] == "eqval"
        assert info["metadata"]["cr_val"] == "line1\r\nline2"
        assert json.loads(info["metadata"]["workflow"]) == tricky_extra["workflow"]
        assert info["metadata"]["large_blob"] == tricky_extra["large_blob"]

        # End-to-end oversized 150 KiB trailing-'\\' metadata completes cleanly with exact 150001-byte roundtrip
        huge_val = "X" * 150_000 + "\\"
        r_big = _run_save_with_output_dir(
            out_dir, filename_prefix="big_bs_pyav", images=frames[:2], encoder="libx264", preset="veryfast",
            extra_pnginfo={"huge_bs": huge_val, "ok_key": "ok"},
        )
        info_big = _probe_mp4(out_dir / r_big["ui"]["images"][0]["filename"])
        assert info_big["metadata"].get("ok_key") == "ok"
        assert info_big["metadata"].get("huge_bs") == huge_val

        with mock.patch.object(sv, "_pyav_available", return_value=False):
            r_big_ff = _run_save_with_output_dir(
                out_dir, filename_prefix="big_bs_ff", images=frames[:2], encoder="libx264", preset="veryfast",
                extra_pnginfo={"huge_bs": huge_val, "ok_key": "ok"},
            )
        info_big_ff = _probe_mp4(out_dir / r_big_ff["ui"]["images"][0]["filename"])
        assert info_big_ff["metadata"].get("ok_key") == "ok"
        assert info_big_ff["metadata"].get("huge_bs") == huge_val

    # Direct escape check on _escape_ffmetadata_value
    esc = sv._escape_ffmetadata_value("[CHAPTER]=a;b#c\\d\r\ne")
    assert "\\[" in esc and "\\]" in esc and "\\=" in esc and "\\;" in esc and "\\#" in esc and "\r" not in esc


def test_disable_metadata_suppresses_ffmpeg_and_pyav_metadata():
    frames = _make_gradient_frames(4, 32, 32, dtype=torch.float32)
    prompt = {"1": {"class_type": "SecretPrompt"}}
    extra = {"workflow": {"secret": True}}
    fake_cli = SimpleNamespace(args=SimpleNamespace(disable_metadata=True))

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        with mock.patch.dict(sys.modules, {"comfy.cli_args": fake_cli}):
            with mock.patch.object(sv, "_pyav_available", return_value=False):
                r_ff = _run_save_with_output_dir(
                    out_dir, filename_prefix="nometa_ff", images=frames, encoder="libx264", preset="veryfast",
                    prompt=prompt, extra_pnginfo=extra,
                )
            with mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[]):
                r_av = _run_save_with_output_dir(
                    out_dir, filename_prefix="nometa_av", images=frames, encoder="libx264", preset="veryfast",
                    prompt=prompt, extra_pnginfo=extra,
                )

        info_ff = _probe_mp4(out_dir / r_ff["ui"]["images"][0]["filename"])
        info_av = _probe_mp4(out_dir / r_av["ui"]["images"][0]["filename"])
        assert "prompt" not in info_ff["metadata"] and "workflow" not in info_ff["metadata"]
        assert "prompt" not in info_av["metadata"] and "workflow" not in info_av["metadata"]


def test_e2e_video_components_dropin_and_uint8_fp16_bf16_rgba_odd_dims_and_nan():
    class _FakeVideo:
        def __init__(self, images, audio, frame_rate):
            self._c = SimpleNamespace(images=images, audio=audio, frame_rate=frame_rate)

        def get_components(self):
            return self._c

    u8_frames = _make_gradient_frames(5, 64, 64, dtype=torch.uint8).contiguous()
    u8_yuv = sv._tensor_chunk_to_bt709_yuv(u8_frames, pad_h=0, pad_w=0, pix_fmt="yuv420p", target_device="cpu")
    assert u8_yuv.dtype == torch.uint8 and u8_yuv.shape == (5, 64 * 64 * 3 // 2)

    # NaN/Inf float frames sanitized to finite BT.709 TV-range YUV
    nan_frames = torch.tensor(
        [[[[float("nan"), float("inf"), float("-inf")], [0.0, 0.5, 1.0]],
          [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]],
        dtype=torch.float32,
    )
    san_f32 = sv._tensor_chunk_to_bt709_yuv(nan_frames, pad_h=0, pad_w=0, pix_fmt="yuv420p", target_device="cpu")
    san_fp16 = sv._tensor_chunk_to_bt709_yuv(
        nan_frames.to(dtype=torch.float16), pad_h=0, pad_w=0, pix_fmt="yuv420p", target_device="cpu"
    )
    assert san_f32.shape == (1, 6) and san_fp16.shape == (1, 6)
    assert int(san_f32[0, 2]) == 16 and int(san_f32[0, 3]) == 235
    assert torch.equal(san_f32, san_fp16)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        vid = _FakeVideo(u8_frames, _make_sine_audio(0.25, 44100, channels=1, batch=False), Fraction(24000, 1001))
        res_u8 = _run_save_with_output_dir(out_dir, filename_prefix="dropin", video=vid, encoder="libx264", preset="veryfast")
        # Drop-in VIDEO output passes input video object through unchanged
        assert res_u8["result"] == (vid,)
        info_u8 = _probe_mp4(out_dir / res_u8["ui"]["images"][0]["filename"])
        assert info_u8["frame_count"] == 5
        assert info_u8["audio_streams"] == 1
        assert info_u8["audio_channels"] == 1

        # VIDEO lacking audio/frame_rate falls back to standalone audio/fps inputs
        vid_partial = _FakeVideo(u8_frames, None, None)
        res_partial = _run_save_with_output_dir(
            out_dir, filename_prefix="dropin_partial", video=vid_partial,
            audio=_make_sine_audio(0.25, 44100, channels=2, batch=True), fps=15.0,
            encoder="libx264", preset="veryfast",
        )
        info_partial = _probe_mp4(out_dir / res_partial["ui"]["images"][0]["filename"])
        assert info_partial["frame_count"] == 5
        assert info_partial["audio_streams"] == 1
        assert info_partial["audio_channels"] == 2

        for tag, tensor, exp_hw in (
            ("fp16", _make_gradient_frames(4, 64, 64, dtype=torch.float16), (64, 64)),
            ("bf16", _make_gradient_frames(4, 64, 64, dtype=torch.bfloat16), (64, 64)),
            ("rgba", _make_gradient_frames(4, 64, 64, channels=4, dtype=torch.float32), (64, 64)),
            ("odd", _make_gradient_frames(4, 65, 67, dtype=torch.float32), (68, 66)),
        ):
            r = _run_save_with_output_dir(
                out_dir,
                filename_prefix=f"fmt_{tag}",
                images=tensor,
                encoder="libx264",
                preset="veryfast",
                fps=24.0,
            )
            info = _probe_mp4(out_dir / r["ui"]["images"][0]["filename"])
            assert info["frame_count"] == 4
            assert (info["width"], info["height"]) == exp_hw
            assert info["audio_streams"] == 0


def test_chunked_encoding_bounds_per_call_size():
    frames = _make_gradient_frames(40, 32, 32, dtype=torch.float32)
    seen_chunks: list[int] = []
    orig_conv = sv._convert_chunk_to_yuv_cpu_into

    def _spy_conv(chunk, out_slot, *, pad_h, pad_w, pix_fmt):
        seen_chunks.append(int(chunk.shape[0]))
        return orig_conv(chunk, out_slot, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt)

    with tempfile.TemporaryDirectory() as td:
        with (
            mock.patch.object(sv, "_plan_yuv_conversion", return_value=(False, sv._FRAME_CHUNK_SIZE, False)),
            mock.patch.object(sv, "_convert_chunk_to_yuv_cpu_into", side_effect=_spy_conv),
        ):
            res = _run_save_with_output_dir(Path(td), filename_prefix="chunked", images=frames, encoder="libx264", preset="veryfast")
        assert seen_chunks == [16, 16, 8]
        assert max(seen_chunks) <= sv._FRAME_CHUNK_SIZE
        assert _probe_mp4(Path(td) / res["ui"]["images"][0]["filename"])["frame_count"] == 40


def test_nvenc_probe_cache_key_ttl_gpu_registry_and_flags():
    sv._clear_nvenc_probe_cache()
    frames = _make_gradient_frames(3, 32, 32, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        fake_ff = out_dir / "ffmpeg"
        fake_ff.write_bytes(b"v1")
        probe_calls: list[list[str]] = []
        run_codecs: list[str] = []

        def _fake_probe_run(cmd, **kwargs):
            assert kwargs.get("shell") is False
            probe_calls.append(list(cmd))
            return SimpleNamespace(returncode=1, stderr=b"no nvenc")

        def _fake_encode(_exe, _imgs, **kw):
            run_codecs.append(kw["codec"])
            Path(kw["out_path"]).write_bytes(b"mp4bytes")

        with (
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[str(fake_ff)]),
            mock.patch.object(sv, "_pyav_available", return_value=False),
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
            mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
            mock.patch.object(sv, "_plan_yuv_conversion", return_value=(False, 3, True)),
            mock.patch.object(sv, "_active_cuda_device_index", return_value=0),
            mock.patch.object(sv.subprocess, "run", side_effect=_fake_probe_run),
            mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=_fake_encode),
        ):
            _run_save_with_output_dir(out_dir, filename_prefix="c1", images=frames, encoder="auto")
            _run_save_with_output_dir(out_dir, filename_prefix="c2", images=frames, encoder="auto")
            assert len(probe_calls) == 1
            assert probe_calls[0][probe_calls[0].index("-gpu") + 1] == "0"
            assert run_codecs == ["libx264", "libx264"]

            # Changing GPU index re-probes separately
            with mock.patch.object(sv, "_active_cuda_device_index", return_value=1):
                _run_save_with_output_dir(out_dir, filename_prefix="c_gpu1", images=frames, encoder="auto")
                assert len(probe_calls) == 2
                assert probe_calls[1][probe_calls[1].index("-gpu") + 1] == "1"

            # Changing binary stat invalidates cache key
            fake_ff.write_bytes(b"v2_longer")
            _run_save_with_output_dir(out_dir, filename_prefix="c_stat", images=frames, encoder="auto")
            assert len(probe_calls) == 3

            # Negative TTL expiry re-probes transient failure
            with mock.patch.object(sv.time, "monotonic", return_value=time.monotonic() + sv._NVENC_NEG_CACHE_TTL_SEC + 5.0):
                _run_save_with_output_dir(out_dir, filename_prefix="c_ttl", images=frames, encoder="auto")
                assert len(probe_calls) == 4

            # CACHE_REGISTRY release_all clears _NVENC_PROBE_CACHE; offload_vram is None (non-GPU cache)
            assert len(sv._NVENC_PROBE_CACHE) > 0
            pools = [p for p in cr.CACHE_REGISTRY.list_pools() if "_NVENC_PROBE_CACHE" in p.symbols]
            assert len(pools) == 1
            assert pools[0].offload_vram is None
            assert pools[0].holds_gpu_resources is False
            pools[0].release_all(None)
            assert len(sv._NVENC_PROBE_CACHE) == 0

            with pytest.raises(RuntimeError, match="h264_nvenc is unavailable"):
                _run_save_with_output_dir(out_dir, filename_prefix="c3", images=frames, encoder="nvenc")

    # Verify auto retries libx264 when NVENC probe passed but runtime encode fails
    sv._clear_nvenc_probe_cache()
    seen_codecs: list[str] = []

    def _flaky_nvenc(_exe, _imgs, **kw):
        seen_codecs.append(kw["codec"])
        if kw["codec"] == "nvenc":
            raise RuntimeError("session limit exceeded")
        Path(kw["out_path"]).write_bytes(b"mp4bytes")

    with tempfile.TemporaryDirectory() as td:
        fake_nv = Path(td) / "ffmpeg_nv"
        fake_nv.write_bytes(b"nv")
        with (
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[str(fake_nv)]),
            mock.patch.object(sv, "_pyav_available", return_value=False),
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
            mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
            mock.patch.object(sv, "_plan_yuv_conversion", return_value=(False, 3, True)),
            mock.patch.object(sv.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr=b"")),
            mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=_flaky_nvenc),
        ):
            _run_save_with_output_dir(Path(td), filename_prefix="retry", images=frames, encoder="auto")
        assert seen_codecs == ["nvenc", "libx264"]

    # Verify CLI flags including -gpu and leading '-' path defense
    nv_cmd = sv._build_ffmpeg_command(
        "/bin/ffmpeg", width=64, height=64, fps=24.0, codec="nvenc", crf=19, preset="fast",
        wav_path="-a.wav", meta_path="-m.txt", cli_meta={"prompt": "{}"}, gpu_index=2, out_path="-o.mp4",
    )
    assert nv_cmd[nv_cmd.index("-i", nv_cmd.index("pipe:0")) + 1] == "./-a.wav"
    assert "./-m.txt" in nv_cmd
    assert nv_cmd[-1] == "./-o.mp4"
    nv_out = nv_cmd.index("-c:v")
    for pair in (("-c:v", "h264_nvenc"), ("-gpu", "2"), ("-preset", "p5"), ("-rc", "vbr"), ("-cq", "19"),
                 ("-b:v", "0"), ("-pix_fmt", "yuv420p"), ("-colorspace", "bt709"), ("-color_primaries", "bt709"),
                 ("-color_trc", "bt709"), ("-c:a", "aac"), ("-b:a", "192k")):
        assert nv_cmd[nv_cmd.index(pair[0], nv_out) + 1] == pair[1]
    assert "+use_metadata_tags" in nv_cmd[nv_cmd.index("-movflags", nv_out) + 1]
    assert "-x264-params" not in nv_cmd

    x264_cmd = sv._build_ffmpeg_command(
        "/bin/ffmpeg", width=64, height=64, fps=24.0, codec="libx264", crf=21, preset="medium",
        wav_path=None, meta_path=None, out_path="/tmp/o.mp4",
    )
    x264_out = x264_cmd.index("-c:v")
    for pair in (("-c:v", "libx264"), ("-preset", "medium"), ("-crf", "21"), ("-threads", "0"),
                 ("-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off"),
                 ("-pix_fmt", "yuv420p"), ("-colorspace", "bt709"), ("-movflags", "+faststart")):
        assert x264_cmd[x264_out:][x264_cmd[x264_out:].index(pair[0]) + 1] == pair[1]


def test_pyav_fallback_metadata_8ch_and_192khz():
    frames = _make_gradient_frames(10, 64, 64, dtype=torch.float32)
    stereo = _make_sine_audio(0.4, 48000, channels=2, batch=True)
    mono = _make_sine_audio(0.4, 44100, channels=1, batch=False)
    ch8_192k = _make_sine_audio(0.2, 192000, channels=8, batch=True)
    prompt = {"1": {"class_type": "PyAVTest"}}
    extra = {"workflow": {"ok": True}, "[CHAPTER]": "secval", "trail": "C:\\dir\\"}

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        with (
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[]),
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
        ):
            res_st = _run_save_with_output_dir(
                out_dir, filename_prefix="pyav_st", images=frames, audio=stereo, fps=24.0,
                encoder="auto", preset="veryfast", prompt=prompt, extra_pnginfo=extra,
            )
            res_mo = _run_save_with_output_dir(
                out_dir, filename_prefix="pyav_mo", images=frames, audio=mono, fps=24.0,
                encoder="libx264", preset="veryfast",
            )
            res_8 = _run_save_with_output_dir(
                out_dir, filename_prefix="pyav_8ch_192k", images=frames, audio=ch8_192k, fps=24.0,
                encoder="auto", preset="veryfast", prompt=prompt,
            )
            with pytest.raises(RuntimeError, match="h264_nvenc is unavailable"):
                _run_save_with_output_dir(out_dir, filename_prefix="pyav_nv", images=frames, encoder="nvenc")

        info_st = _probe_mp4(out_dir / res_st["ui"]["images"][0]["filename"])
        assert info_st["frame_count"] == 10
        assert info_st["audio_streams"] == 1
        assert info_st["audio_codec"] == "aac"
        assert info_st["audio_channels"] == 2
        assert info_st["pix_fmt"] == "yuv420p"
        assert json.loads(info_st["metadata"]["prompt"]) == prompt
        assert json.loads(info_st["metadata"]["workflow"]) == extra["workflow"]
        assert info_st["metadata"]["[CHAPTER]"] == "secval"
        assert info_st["metadata"]["trail"] == "C:\\dir\\"

        info_mo = _probe_mp4(out_dir / res_mo["ui"]["images"][0]["filename"])
        assert info_mo["frame_count"] == 10
        assert info_mo["audio_channels"] == 1

        info_8 = _probe_mp4(out_dir / res_8["ui"]["images"][0]["filename"])
        assert info_8["frame_count"] == 10
        assert info_8["audio_streams"] == 1
        assert info_8["audio_channels"] == 2
        assert info_8["audio_sample_rate"] == 96000


def test_audio_edge_cases_and_validation():
    assert sv._normalize_audio(None) is None
    assert sv._normalize_audio({}) is None
    assert sv._normalize_audio({"waveform": None, "sample_rate": 48000}) is None
    assert sv._normalize_audio({"waveform": torch.zeros((1, 2, 0)), "sample_rate": 48000}) is None

    w1, sr1 = sv._normalize_audio({"waveform": torch.tensor([float("nan"), float("inf"), -2.0, 0.0]), "sample_rate": 16000})
    assert w1.shape == (1, 4) and sr1 == 16000
    assert bool(torch.isfinite(w1).all())
    assert float(w1.min()) >= -1.0 and float(w1.max()) <= 1.0

    with pytest.raises(ValueError, match="sample_rate"):
        sv._normalize_audio({"waveform": torch.zeros((2, 16)), "sample_rate": 0})
    with pytest.raises(ValueError, match="sample_rate"):
        sv._normalize_audio({"waveform": torch.zeros((2, 16)), "sample_rate": True})
    with pytest.raises(ValueError, match="1D/2D/3D"):
        sv._normalize_audio({"waveform": torch.zeros((1, 1, 2, 16)), "sample_rate": 48000})
    with pytest.raises(ValueError, match="exceeds max"):
        sv._normalize_audio({"waveform": torch.zeros((10, 16)), "sample_rate": 48000})


def test_atomic_cleanup_timeout_fd_bounded_stderr_and_security():
    frames = _make_gradient_frames(4, 32, 32, dtype=torch.float32)

    # 1. Static AST audit: zero shell=True anywhere in save_video_node.py
    src = Path(sv.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=sv.__file__)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "shell":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is False

    # 2. Bounded stderr drain caps captured bytes while fully draining pipe
    class _FloodPipe:
        def __init__(self, total_bytes: int):
            self.left = total_bytes

        def read(self, n: int):
            if self.left <= 0:
                return b""
            take = min(n, self.left)
            self.left -= take
            return b"E" * take

    flood = _FloodPipe(200_000)
    buf = bytearray()
    sv._drain_pipe_bounded(flood, buf)
    assert flood.left == 0
    assert len(buf) == sv._STDERR_MAX_CAPTURE_BYTES

    # 3. Path traversal / bad inputs rejected
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "out"
        out_dir.mkdir()
        outside = Path(td) / "outside"
        outside.mkdir()
        for bad_prefix in ("../escape", "sub/../../escape", "/abs/path", "C:\\win\\abs", "bad\x00name", "  ", 123):
            with pytest.raises(ValueError):
                _run_save_with_output_dir(out_dir, filename_prefix=bad_prefix, images=frames)
        with pytest.raises(ValueError, match="escapes output root"):
            _run_save_with_output_dir(out_dir, override_folder=outside, filename_prefix="ok", images=frames)

        with pytest.raises(ValueError, match="encoder"):
            _run_save_with_output_dir(out_dir, filename_prefix="v", images=frames, encoder="hevc")
        with pytest.raises(ValueError, match="preset"):
            _run_save_with_output_dir(out_dir, filename_prefix="v", images=frames, preset="placebo")
        for bad_crf in (True, -1, 52, 18.5):
            with pytest.raises(ValueError, match="crf"):
                _run_save_with_output_dir(out_dir, filename_prefix="v", images=frames, crf=bad_crf)
        for bad_fps in (True, 0.0, 121.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="fps"):
                _run_save_with_output_dir(out_dir, filename_prefix="v", images=frames, fps=bad_fps)
        with pytest.raises(ValueError, match=">= 2x2"):
            _run_save_with_output_dir(out_dir, filename_prefix="v", images=torch.zeros((2, 1, 8, 3)))
        with pytest.raises(ValueError, match="3 or 4 channels"):
            _run_save_with_output_dir(out_dir, filename_prefix="v", images=torch.zeros((2, 8, 8, 5)))
        with pytest.raises(ValueError, match="at least 1 frame"):
            _run_save_with_output_dir(out_dir, filename_prefix="v", images=torch.zeros((0, 8, 8, 3)))
        with pytest.raises(ValueError, match="get_components"):
            _run_save_with_output_dir(out_dir, filename_prefix="v", video=object())

        # Empty output leaves zero final or temp files
        with (
            mock.patch.object(sv, "_pyav_available", return_value=False),
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/fake/ffmpeg"]),
            mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=lambda *_a, **kw: Path(kw["out_path"]).write_bytes(b"")),
        ):
            with pytest.raises(RuntimeError, match="empty output"):
                _run_save_with_output_dir(out_dir, filename_prefix="empty", images=frames, encoder="libx264")
        assert list(out_dir.iterdir()) == []

        # Timeout triggers kill() + wait() + stdin.close() + stderr.close() and cleans temp file
        killed = [0]
        waited = [0]
        stdin_closed = [0]
        stderr_closed = [0]

        class _FakeStdin:
            def write(self, _data):
                return None

            def close(self):
                stdin_closed[0] += 1

        class _FakeStderr:
            def read(self, _n=4096):
                return b""

            def close(self):
                stderr_closed[0] += 1

        class _HangingProc:
            def __init__(self, *_a, **_kw):
                self.stdin = _FakeStdin()
                self.stderr = _FakeStderr()
                self._alive = True
                self._first_wait = True

            def poll(self):
                return None if self._alive else -9

            def kill(self):
                killed[0] += 1
                self._alive = False

            def wait(self, timeout=None):
                waited[0] += 1
                if self._first_wait:
                    self._first_wait = False
                    raise subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=timeout or 1.0)
                return -9

        with (
            mock.patch.object(sv, "_pyav_available", return_value=False),
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/fake/ffmpeg"]),
            mock.patch.object(sv.subprocess, "Popen", side_effect=_HangingProc),
        ):
            with pytest.raises(RuntimeError, match="timed out"):
                _run_save_with_output_dir(out_dir, filename_prefix="hang", images=frames, encoder="libx264")
        assert killed[0] == 1
        assert waited[0] == 2
        assert stdin_closed[0] >= 1
        assert stderr_closed[0] >= 1
        assert list(out_dir.iterdir()) == []

        # Non-timeout rc != 0 and BrokenPipeError surface stderr cleanly
        class _BrokenPipeStdin:
            def write(self, _data):
                raise BrokenPipeError("broken")

            def close(self):
                return None

        class _ErrStderr:
            def __init__(self):
                self._done = False

            def read(self, _n=4096):
                if self._done:
                    return b""
                self._done = True
                return b"boom-stderr-detail"

            def close(self):
                return None

        class _FailingProc:
            def __init__(self, *_a, **_kw):
                self.stdin = _BrokenPipeStdin()
                self.stderr = _ErrStderr()

            def poll(self):
                return 1

            def kill(self):
                return None

            def wait(self, timeout=None):
                return 1

        with (
            mock.patch.object(sv, "_pyav_available", return_value=False),
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/fake/ffmpeg"]),
            mock.patch.object(sv.subprocess, "Popen", side_effect=_FailingProc),
        ):
            with pytest.raises(RuntimeError, match="boom-stderr-detail"):
                _run_save_with_output_dir(out_dir, filename_prefix="bp", images=frames, encoder="libx264")
        assert list(out_dir.iterdir()) == []


def test_mutation_arms():
    # M1: Breaking uint8 [0,255]->[0,1] normalization in _prepare_rgb_float turns BT.709 YUV check RED
    prep_src = textwrap.dedent(inspect.getsource(sv._prepare_rgb_float))
    target_m1 = "    if rgb.dtype == torch.uint8:\n        return rgb.to(dtype=torch.float32) * (1.0 / 255.0)"
    assert target_m1 in prep_src
    ns_m1 = dict(sv._prepare_rgb_float.__globals__)
    exec(compile(prep_src.replace(target_m1, "    if False:\n        return rgb.to(dtype=torch.float32)", 1), "<mutated:sv_prep_m1>", "exec"), ns_m1)
    mid_u8 = torch.full((1, 4, 4, 3), 128, dtype=torch.uint8)
    good_f = sv._prepare_rgb_float(mid_u8, target_device="cpu")
    bad_f = ns_m1["_prepare_rgb_float"](mid_u8, target_device="cpu")
    assert abs(float(good_f.mean()) - 128.0 / 255.0) < 1e-4
    with pytest.raises(AssertionError):
        assert abs(float(bad_f.mean()) - 128.0 / 255.0) < 1e-4

    # M2: Removing commonpath containment guard turns escape rejection RED
    res_src = textwrap.dedent(inspect.getsource(sv._resolve_output_target))
    target_m2 = "    if common != output_root:"
    assert target_m2 in res_src
    ns_m2 = dict(sv._resolve_output_target.__globals__)
    exec(compile(res_src.replace(target_m2, "    if False:", 1), "<mutated:sv_resolve_m2>", "exec"), ns_m2)
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "out"
        outside = Path(td) / "outside"
        out_dir.mkdir()
        outside.mkdir()
        fp_stub = _make_fake_folder_paths(out_dir, override_folder=outside)
        with mock.patch.dict(sys.modules, {"folder_paths": fp_stub}):
            raised_escape = False
            try:
                ns_m2["_resolve_output_target"]("ok", 16, 16)
            except ValueError as exc:
                raised_escape = "escapes output root" in str(exc)
            with pytest.raises(AssertionError):
                assert raised_escape

    # M3: Removing proc.kill() in _reap_process turns hang kill check RED
    reap_src = textwrap.dedent(inspect.getsource(sv._reap_process))
    target_m3 = "            proc.kill()"
    assert target_m3 in reap_src
    ns_m3 = dict(sv._reap_process.__globals__)
    exec(compile(reap_src.replace(target_m3, "            pass", 1), "<mutated:sv_reap_m3>", "exec"), ns_m3)
    k = [0]
    fake_p = SimpleNamespace(poll=lambda: None, kill=lambda: k.__setitem__(0, k[0] + 1), wait=lambda timeout=None: 0)
    ns_m3["_reap_process"](fake_p)
    with pytest.raises(AssertionError):
        assert k[0] == 1

    # M4: Dropping +use_metadata_tags in PyAV turns metadata round-trip RED
    pyav_src = textwrap.dedent(inspect.getsource(sv._encode_with_pyav))
    target_m4 = 'movflags = "+faststart+use_metadata_tags" if meta else "+faststart"'
    assert target_m4 in pyav_src
    ns_m4 = dict(sv._encode_with_pyav.__globals__)
    exec(compile(pyav_src.replace(target_m4, 'movflags = "+faststart"', 1), "<mutated:sv_pyav_m4>", "exec"), ns_m4)
    with tempfile.TemporaryDirectory() as td:
        mp4_m4 = Path(td) / "m4.mp4"
        ns_m4["_encode_with_pyav"](
            _make_gradient_frames(2, 16, 16), width=16, height=16, pad_h=0, pad_w=0,
            fps=24.0, crf=18, preset="veryfast", audio_pair=None,
            meta={"prompt": '{"a":1}', "[CHAPTER]": "x"}, out_path=str(mp4_m4),
        )
        m4_info = _probe_mp4(mp4_m4)
        with pytest.raises(AssertionError):
            assert m4_info["metadata"].get("[CHAPTER]") == "x"

    # M5: Dropping '[' / ']' escaping in _escape_ffmetadata_value leaves raw [CHAPTER] unescaped
    esc_src = textwrap.dedent(inspect.getsource(sv._escape_ffmetadata_value))
    target_m5 = '        .replace("[", "\\\\[")\n        .replace("]", "\\\\]")\n'
    assert target_m5 in esc_src
    ns_m5 = dict(sv._escape_ffmetadata_value.__globals__)
    exec(compile(esc_src.replace(target_m5, "", 1), "<mutated:sv_esc_m5>", "exec"), ns_m5)
    with pytest.raises(AssertionError):
        assert "\\[" in ns_m5["_escape_ffmetadata_value"]("[CHAPTER]")


def test_nv12_async_slow_writer_33_frames_zero_byte_loss_and_mutation():
    """Regression: normal shutdown with slow consumer (50ms/write) MUST NOT drain queued chunks (33 frames = 3 chunks)."""
    frames = _make_gradient_frames(33, 8, 8, dtype=torch.float32)
    expected = bytearray()
    for start in range(0, 33, sv._FRAME_CHUNK_SIZE):
        expected.extend(
            sv._tensor_chunk_to_bt709_yuv(
                frames[start : start + sv._FRAME_CHUNK_SIZE],
                pad_h=0,
                pad_w=0,
                pix_fmt="nv12",
                target_device="cpu",
            ).numpy().tobytes()
        )
    expected_bytes = bytes(expected)
    assert len(expected_bytes) == 33 * 12 * 8

    def _run_slow(fn):
        written = bytearray()
        writes = [0]

        def _slow_consume(slot_cpu, _cnt):
            writes[0] += 1
            time.sleep(0.05)
            written.extend(slot_cpu.numpy().tobytes())

        broken = fn(
            frames,
            _slow_consume,
            width=8,
            height=8,
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=False,
            chunk_frames=sv._FRAME_CHUNK_SIZE,
            gpu_index=None,
            thread_name="qf-test-slow-writer",
        )
        return broken, bytes(written), writes[0]

    broken, got_bytes, n_writes = _run_slow(sv._run_async_yuv_pipeline)
    assert broken is False
    assert n_writes == 3
    assert len(got_bytes) == len(expected_bytes) == 33 * 12 * 8
    assert got_bytes == expected_bytes

    # Mutation check: restoring eager put_nowait + _drain_queue_nowait on normal completion drops queued frames!
    src = textwrap.dedent(inspect.getsource(sv._run_async_yuv_pipeline))
    anchor = "        if had_producer_exc or stop_event.is_set():"
    assert anchor in src
    ns_mut = dict(sv._run_async_yuv_pipeline.__globals__)
    exec(compile(src.replace(anchor, "        if True:", 1), "<mutated:sv_drain_normal>", "exec"), ns_mut)
    _mb, mut_bytes, _mw = _run_slow(ns_mut["_run_async_yuv_pipeline"])
    assert len(mut_bytes) < len(expected_bytes)


def test_nv12_async_timeout_no_deadlock_blocked_first_write_and_full_queue():
    """Negative: blocked first write & full-queue sentinel timeout MUST abort cleanly with zero lingering writer thread."""
    import threading

    # Case 1: Blocked first write with 48 frames (3 chunks > queue max=2) -> producer hits free_q deadline, calls abort, exits!
    frames_48 = _make_gradient_frames(48, 8, 8, dtype=torch.float32)
    unblock_1 = threading.Event()
    killed_1 = [0]

    def _blocked_consumer(_slot_cpu, _cnt):
        unblock_1.wait(timeout=5.0)
        raise BrokenPipeError("closed after timeout")

    def _abort_1():
        killed_1[0] += 1
        unblock_1.set()

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        sv._run_async_yuv_pipeline(
            frames_48,
            _blocked_consumer,
            width=8,
            height=8,
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=False,
            chunk_frames=sv._FRAME_CHUNK_SIZE,
            gpu_index=None,
            timeout_sec=0.05,
            on_timeout_or_error=_abort_1,
            thread_name="qf-ffmpeg-nv12-writer",
        )
    assert (time.monotonic() - t0) < 1.5
    assert killed_1[0] == 1
    assert not any(t.name == "qf-ffmpeg-nv12-writer" and t.is_alive() for t in threading.enumerate())

    # Case 2: True full-queue put(None) timeout — block consumer BEFORE first filled_q.get() so queue is full!
    # Also verify timeout cleanup invokes abort callback ONCE (zero double reap/close).
    frames_32 = _make_gradient_frames(32, 8, 8, dtype=torch.float32)
    release_get = threading.Event()
    aborts_2 = [0]

    def _abort_2():
        aborts_2[0] += 1
        release_get.set()

    orig_queue_cls = sv.queue.Queue

    class _GateFirstGetQueue(orig_queue_cls):
        def __init__(self, maxsize=0):
            super().__init__(maxsize=maxsize)
            self._gated = False

        def get(self, block=True, timeout=None):
            if (
                not self._gated
                and self.maxsize == 2
                and threading.current_thread().name == "qf-ffmpeg-nv12-writer"
            ):
                self._gated = True
                release_get.wait(timeout=5.0)
            return super().get(block=block, timeout=timeout)

    t1 = time.monotonic()
    with mock.patch.object(sv.queue, "Queue", _GateFirstGetQueue):
        with pytest.raises(RuntimeError, match="timed out"):
            sv._run_async_yuv_pipeline(
                frames_32,
                lambda _s, _c: None,
                width=8,
                height=8,
                pad_h=0,
                pad_w=0,
                pix_fmt="nv12",
                use_gpu=False,
                chunk_frames=sv._FRAME_CHUNK_SIZE,
                gpu_index=None,
                timeout_sec=0.05,
                on_timeout_or_error=_abort_2,
                thread_name="qf-ffmpeg-nv12-writer",
            )
    assert (time.monotonic() - t1) < 1.5
    assert aborts_2[0] == 1, f"expected single abort callback, got {aborts_2[0]}"
    assert not any(t.name == "qf-ffmpeg-nv12-writer" and t.is_alive() for t in threading.enumerate())


def test_p1_auto_mode_missing_nvenc_and_libx264_falls_back_to_pyav_and_rgb_deadline():
    """P1: 4-tier software fallback (PyAV missing libx264 -> FFmpeg) & hung FFmpeg stdin deadline reap."""
    frames = _make_gradient_frames(6, 32, 32, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        # 1) PyAV reports Unknown encoder 'libx264' -> auto falls back to FFmpeg libx264!
        with (
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
            mock.patch.object(sv, "_probe_nvenc", return_value=False),
            mock.patch.object(
                sv,
                "_encode_with_pyav",
                side_effect=ValueError("Unknown encoder 'libx264'"),
            ),
        ):
            res_auto = _run_save_with_output_dir(
                out_dir, filename_prefix="auto_ff_fb", images=frames, fps=24.0, encoder="auto"
            )
            saved_path = out_dir / res_auto["ui"]["images"][0]["filename"]
            info = _probe_mp4(saved_path)
            assert info["frame_count"] == 6 and info["width"] == 32 and info["height"] == 32

            # Negative arm B: when FFmpeg is also unavailable, original PyAV error propagates
            with mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[]):
                with pytest.raises(ValueError, match="Unknown encoder 'libx264'"):
                    _run_save_with_output_dir(
                        out_dir, filename_prefix="no_ff", images=frames, fps=24.0, encoder="auto"
                    )

        # Negative arm C: non-missing-encoder PyAV failures (ENOSPC/transient/layout/protocol) MUST NOT fall back to FFmpeg
        for bad_err in (
            "No space left on device",
            "Resource temporarily unavailable",
            "Unsupported channel layout",
            "Protocol not found",
        ):
            ff_called = [0]
            with (
                mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
                mock.patch.object(sv, "_encode_with_pyav", side_effect=RuntimeError(bad_err)),
                mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=lambda *_a, **_kw: ff_called.__setitem__(0, ff_called[0] + 1)),
            ):
                with pytest.raises(RuntimeError):
                    _run_save_with_output_dir(
                        out_dir, filename_prefix="non_enc_err", images=frames, fps=24.0, encoder="auto"
                    )
            assert ff_called[0] == 0, f"unexpected FFmpeg fallback on: {bad_err}"

        # Negative arm D: TimeoutExpired (direct or __cause__) MUST NOT trigger fallback under auto
        def _raise_chained_timeout(*_a, **_kw):
            cause = subprocess.TimeoutExpired(["ffmpeg"], 1.0)
            raise RuntimeError("QuantFuncSaveVideo: async encoder timed out after 1.0s: Unknown encoder 'libx264'") from cause

        for timeout_fn, expected_exc in (
            (_raise_chained_timeout, RuntimeError),
            (lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["ffmpeg"], 1.0)), subprocess.TimeoutExpired),
        ):
            ff_called = [0]
            with (
                mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
                mock.patch.object(sv, "_encode_with_pyav", side_effect=timeout_fn),
                mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=lambda *_a, **_kw: ff_called.__setitem__(0, ff_called[0] + 1)),
            ):
                with pytest.raises(expected_exc):
                    _run_save_with_output_dir(
                        out_dir, filename_prefix="timeout_no_fb", images=frames, fps=24.0, encoder="auto"
                    )
            assert ff_called[0] == 0, "timeout must never be swallowed into fallback"

        # Positive matcher sanity for real missing-encoder diagnostics
        assert sv._is_ffmpeg_missing_encoder_error(
            RuntimeError("QuantFuncSaveVideo: ffmpeg (libx264) failed (rc=1): Encoder 'libx264' not found"), "libx264"
        )
        assert sv._is_ffmpeg_missing_encoder_error(
            RuntimeError("QuantFuncSaveVideo: ffmpeg (libx264) failed (rc=1): Unrecognized option 'crf'."), "libx264"
        )
        assert not sv._is_ffmpeg_missing_encoder_error(
            RuntimeError("QuantFuncSaveVideo: ffmpeg (libx264) failed (rc=1): Resource temporarily unavailable"), "libx264"
        )
        assert not sv._is_ffmpeg_missing_encoder_error(
            RuntimeError("QuantFuncSaveVideo: ffmpeg (libx264) failed (rc=1): Unsupported channel layout"), "libx264"
        )
        assert not sv._is_ffmpeg_missing_encoder_error(
            RuntimeError("QuantFuncSaveVideo: ffmpeg (libx264) failed (rc=1): Protocol not found"), "libx264"
        )

        # 2) YUV stdin write/close/wait deadline with real hung child subprocess blocking pipe write!
        big_frames = _make_gradient_frames(40, 256, 256, dtype=torch.float32)  # ~3.9 MiB YUV420P -> fills OS pipe buffer
        hang_dir = Path(td) / "hang"
        hang_dir.mkdir()
        t0 = time.monotonic()
        with (
            mock.patch.object(sv, "_pyav_available", return_value=False),
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[sys.executable]),
            mock.patch.object(sv, "_probe_nvenc", return_value=False),
            mock.patch.object(sv, "_ENCODE_MIN_TIMEOUT_SEC", 0.25),
            mock.patch.object(sv, "_ENCODE_TIMEOUT_PER_FRAME_SEC", 0.005),
            mock.patch.object(
                sv,
                "_build_ffmpeg_command",
                return_value=[sys.executable, "-c", "import time; time.sleep(30)"],
            ),
        ):
            with pytest.raises(RuntimeError, match="timed out"):
                _run_save_with_output_dir(
                    hang_dir, filename_prefix="yuv_hang", images=big_frames, fps=24.0, encoder="libx264"
                )
        elapsed = time.monotonic() - t0
        assert elapsed < 6.0, f"YUV stdin write hung past deadline ({elapsed:.2f}s)"
        assert list(hang_dir.iterdir()) == [], "temp file must be cleaned up on timeout"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
