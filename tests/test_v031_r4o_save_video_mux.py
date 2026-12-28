"""Track B3 (v0.3.1 R4o) unit & mutation tests (C1-C12, M1-M10) for Universal Fast Video Mux (ComfyUI)."""
from __future__ import annotations

import contextlib
from fractions import Fraction
import importlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import tracemalloc
from types import SimpleNamespace
from unittest import mock

import av
import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qf_internal.introspection import telemetry as qf_tel  # noqa: E402
from qf_internal.nodes import save_video_node as sv  # noqa: E402
from qf_internal.runtime_policy import cache_registry as cr  # noqa: E402


def _make_fake_folder_paths(out_dir: Path, *, override_folder: Path | None = None):
    counters: dict[str, int] = {}

    def get_output_directory():
        return str(out_dir)

    def get_save_image_path(prefix: str, output_dir: str, _w: int = 0, _h: int = 0):
        norm = prefix.replace("\\", "/")
        parts = norm.rsplit("/", 1)
        if len(parts) == 2:
            subfolder, base = parts[0], parts[1]
        else:
            subfolder, base = "", parts[0]
        full_folder = str(override_folder) if override_folder is not None else os.path.join(output_dir, subfolder)
        key = os.path.join(full_folder, base)
        counters[key] = counters.get(key, 0) + 1
        return full_folder, base, counters[key], subfolder, prefix

    return SimpleNamespace(
        get_output_directory=get_output_directory,
        get_save_image_path=get_save_image_path,
    )


def _run_save(out_dir: Path, **kwargs):
    node = sv.QuantFuncSaveVideo()
    with mock.patch.dict(sys.modules, {"folder_paths": _make_fake_folder_paths(out_dir)}):
        return node.save_video(**kwargs)


def _make_frames(n: int, h: int, w: int, *, channels: int = 3, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    y = torch.linspace(0.0, 1.0, h, dtype=torch.float32).view(1, h, 1, 1)
    x = torch.linspace(0.0, 1.0, w, dtype=torch.float32).view(1, 1, w, 1)
    t = torch.linspace(0.0, 1.0, max(n, 2), dtype=torch.float32)[:n].view(n, 1, 1, 1)
    r = (x * 0.7 + t * 0.3).expand(n, h, w, 1)
    g = (y * 0.8 + (1.0 - t) * 0.2).expand(n, h, w, 1)
    b = ((x + y) * 0.5).expand(n, h, w, 1)
    cols = [r, g, b]
    if channels == 4:
        cols.append(torch.ones((n, h, w, 1), dtype=torch.float32))
    out = torch.cat(cols, dim=-1)
    if dtype == torch.uint8:
        return (out * 255.0).round().to(torch.uint8)
    return out.to(dtype=dtype)


def _make_sine_audio(dur_s: float, sr: int, *, channels: int = 2) -> dict[str, object]:
    n = max(1, int(round(dur_s * sr)))
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    sig = 0.4 * torch.sin(2.0 * math.pi * 440.0 * t)
    wav = sig.unsqueeze(0).repeat(channels, 1).unsqueeze(0).contiguous()
    return {"waveform": wav, "sample_rate": sr}


def _probe_mp4(path: Path) -> dict[str, object]:
    with av.open(str(path), mode="r") as c:
        vs = c.streams.video[0]
        cc = vs.codec_context
        v_dur_ms = float(vs.duration * vs.time_base) * 1000.0 if vs.duration is not None else 0.0
        a_info: dict[str, object] = {
            "audio_streams": len(c.streams.audio),
            "audio_channels": 0,
            "audio_sample_rate": 0,
            "audio_dur_ms": 0.0,
            "audio_start_ms": 0.0,
        }
        if c.streams.audio:
            ast = c.streams.audio[0]
            a_dur_ms = float(ast.duration * ast.time_base) * 1000.0 if ast.duration is not None else 0.0
            a_start_ms = float((ast.start_time or 0) * ast.time_base) * 1000.0
            a_info.update({
                "audio_channels": ast.channels,
                "audio_sample_rate": ast.rate,
                "audio_dur_ms": a_dur_ms,
                "audio_start_ms": a_start_ms,
            })
        frames = sum(1 for _ in c.decode(video=0))
        return {
            "width": vs.width,
            "height": vs.height,
            "pix_fmt": vs.pix_fmt,
            "video_codec": vs.codec_context.name,
            "frame_count": frames,
            "video_dur_ms": v_dur_ms,
            "vui": (cc.color_primaries, cc.color_trc, cc.colorspace, cc.color_range),
            "metadata": dict(c.metadata),
            **a_info,
        }


def _independent_bt709_ref(frames: torch.Tensor, *, pad_h: int = 0, pad_w: int = 0, pix_fmt: str = "yuv420p") -> np.ndarray:
    rgb = frames[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy()
    if frames.dtype == torch.uint8:
        rgb = rgb * np.float32(1.0 / 255.0)
    else:
        rgb = np.clip(np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    if pad_h:
        rgb = np.concatenate([rgb, rgb[:, -1:, :, :]], axis=1)
    if pad_w:
        rgb = np.concatenate([rgb, rgb[:, :, -1:, :]], axis=2)
    n, h, w, _ = rgb.shape
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y_lin = np.float32(0.2126) * r + np.float32(0.7152) * g + np.float32(0.0722) * b
    y_u8 = np.clip(np.rint(y_lin * np.float32(219.0) + np.float32(16.0)), 16, 235).astype(np.uint8)
    y2 = y_lin.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    b2 = b.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    r2 = r.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    cb = (b2 - y2) * np.float32(1.0 / (2.0 * (1.0 - 0.0722)))
    cr = (r2 - y2) * np.float32(1.0 / (2.0 * (1.0 - 0.2126)))
    u_u8 = np.clip(np.rint(cb * np.float32(224.0) + np.float32(128.0)), 16, 240).astype(np.uint8)
    v_u8 = np.clip(np.rint(cr * np.float32(224.0) + np.float32(128.0)), 16, 240).astype(np.uint8)
    if pix_fmt == "nv12":
        uv = np.stack([u_u8, v_u8], axis=-1).reshape(n, -1)
        return np.concatenate([y_u8.reshape(n, -1), uv], axis=1)
    return np.concatenate([y_u8.reshape(n, -1), u_u8.reshape(n, -1), v_u8.reshape(n, -1)], axis=1)


# ---------------------------------------------------------------------------
# C1: Param endpoints, string fps, security, shell=False & cmd[0]
# ---------------------------------------------------------------------------
def test_node_param_endpoints_string_fps_and_security(tmp_path: Path):
    assert sv._validate_crf(0) == 0
    assert sv._validate_crf(51) == 51
    for bad_crf in (-1, 52, True, False, 18.0, "18"):
        with pytest.raises(ValueError, match="crf"):
            sv._validate_crf(bad_crf)

    assert sv._validate_fps(1.0) == 1.0
    assert sv._validate_fps(120.0) == 120.0
    assert sv._validate_fps(24) == 24.0
    assert abs(sv._validate_fps(Fraction(24000, 1001)) - 23.976023976) < 1e-6
    assert sv._validate_fps("24") == 24.0
    for bad_fps in (True, False, "not-a-number", 0.5, 120.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fps"):
            sv._validate_fps(bad_fps)

    for bad_choice in (123, None, True, "nvenc_fake"):
        with pytest.raises(ValueError):
            sv._validate_choice("encoder", bad_choice, sv.VALID_ENCODERS)
        with pytest.raises(ValueError):
            sv._validate_choice("preset", bad_choice, sv.VALID_PRESETS)

    for bad_prefix in (123, "", "   ", "bad\x00name", "/abs/path", "C:\\win\\path", "../escape", "a/../b"):
        with pytest.raises(ValueError):
            sv._validate_filename_prefix(bad_prefix)

    # Symlink escape rejected by _resolve_output_target
    out_root = tmp_path / "out"
    outside = tmp_path / "outside"
    out_root.mkdir()
    outside.mkdir()
    sym_sub = out_root / "link"
    sym_sub.symlink_to(outside)
    with mock.patch.dict(sys.modules, {"folder_paths": _make_fake_folder_paths(out_root)}):
        with pytest.raises(ValueError, match="escapes output root"):
            sv._resolve_output_target("link/vid", 64, 64)

    # Leading '-' safe path normalization
    assert sv._ffmpeg_safe_path("-lead.mp4") == "./-lead.mp4"
    assert sv._ffmpeg_safe_path("normal.mp4") == "normal.mp4"

    # Real Popen & probe run receive shell=False and selected cmd[0]
    seen_popen: list[tuple[list[str], bool | None]] = []
    seen_run: list[tuple[list[str], bool | None]] = []
    fake_exe = str(tmp_path / "custom_ffmpeg")
    Path(fake_exe).write_bytes(b"bin")

    def _spy_run(cmd, **kw):
        seen_run.append((list(cmd), kw.get("shell")))
        return SimpleNamespace(returncode=1, stderr=b"")

    def _spy_popen(cmd, **kw):
        seen_popen.append((list(cmd), kw.get("shell")))
        Path(cmd[-1]).write_bytes(b"mp4data")
        return SimpleNamespace(
            stdin=SimpleNamespace(write=lambda _d: None, close=lambda: None),
            stderr=SimpleNamespace(read=lambda _n=4096: b"", close=lambda: None),
            poll=lambda: 0,
            kill=lambda: None,
            wait=lambda timeout=None: 0,
        )

    sv._clear_nvenc_probe_cache()
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv.subprocess, "run", side_effect=_spy_run),
        mock.patch.object(sv.subprocess, "Popen", side_effect=_spy_popen),
    ):
        assert sv._probe_nvenc(fake_exe, gpu_index=0) is False
        sv._encode_with_ffmpeg(
            fake_exe,
            _make_frames(2, 16, 16),
            width=16,
            height=16,
            pad_h=0,
            pad_w=0,
            fps=24.0,
            codec="libx264",
            crf=18,
            preset="fast",
            wav_path=None,
            meta_path=None,
            use_gpu=False,
            chunk_frames=16,
            out_path=str(tmp_path / "out.mp4"),
        )
    assert seen_run and seen_run[0][0][0] == fake_exe and seen_run[0][1] is False
    assert seen_popen and seen_popen[0][0][0] == fake_exe and seen_popen[0][1] is False


# ---------------------------------------------------------------------------
# C2: Tier 1 PyAV h264_nvenc priority, bit_rate=0 readback, 0 temp files
# ---------------------------------------------------------------------------
def test_tier1_pyav_nvenc_bitrate_readback_and_zero_temp_files(tmp_path: Path):
    # Verify real PyAV bit_rate=0 readback in (0, None) vs 12345 -> 12345 and non-empty packet encode
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4", options={}) as c:
        vs = c.add_stream("libx264", rate=Fraction(24, 1))
        vs.width, vs.height, vs.pix_fmt = 32, 32, "yuv420p"
        vs.bit_rate = 12345
        assert vs.bit_rate == 12345
        vs.bit_rate = 0
        assert vs.bit_rate in (0, None)
        vs.codec_context.open(True)
        vf = av.VideoFrame(32, 32, "yuv420p")
        for p in vf.planes:
            p.update(bytes(p.buffer_size))
        pkts = 0
        for pkt in vs.encode(vf):
            c.mux(pkt)
            pkts += 1
        for pkt in vs.encode(None):
            c.mux(pkt)
            pkts += 1
    assert pkts > 0 and buf.tell() > 0

    frames = _make_frames(4, 32, 32)
    audio = _make_sine_audio(0.2, 48000, channels=2)
    for has_ff in (False, True):
        out_dir = tmp_path / f"tier1_{has_ff}"
        out_dir.mkdir()
        pyav_codecs: list[str] = []
        ff_calls = [0]
        wav_calls = [0]
        meta_calls = [0]

        def _fake_pyav(_imgs, **kw):
            pyav_codecs.append(kw["codec"])
            Path(kw["out_path"]).write_bytes(b"nvenc-mp4")

        with (
            mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
            mock.patch.object(sv, "_plan_yuv_conversion", return_value=(True, 4, True)),
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=True),
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"] if has_ff else []),
            mock.patch.object(sv, "_encode_with_pyav", side_effect=_fake_pyav),
            mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=lambda *_a, **_kw: ff_calls.__setitem__(0, ff_calls[0] + 1)),
            mock.patch.object(sv, "_write_temp_wav", side_effect=lambda *_a, **_kw: wav_calls.__setitem__(0, wav_calls[0] + 1)),
            mock.patch.object(sv, "_write_ffmetadata", side_effect=lambda *_a, **_kw: meta_calls.__setitem__(0, meta_calls[0] + 1)),
        ):
            res = _run_save(out_dir, filename_prefix="t1", images=frames, audio=audio, encoder="auto", prompt={"1": "p"})
        assert pyav_codecs == ["h264_nvenc"]
        assert ff_calls[0] == 0 and wav_calls[0] == 0 and meta_calls[0] == 0
        assert (out_dir / res["ui"]["images"][0]["filename"]).read_bytes() == b"nvenc-mp4"


# ---------------------------------------------------------------------------
# C3: 4-tier waterfall, NV1->NV2, smart skip, ENOSPC fail-closed, stage cleanup
# ---------------------------------------------------------------------------
def test_four_tier_waterfall_nv1_to_nv2_smart_skip_and_cleanup(tmp_path: Path):
    frames = _make_frames(4, 32, 32)
    audio = _make_sine_audio(0.2, 48000, channels=2)

    # 1) Full Tier 1 -> Tier 2 -> Tier 3 -> Tier 4 cascade
    trace: list[str] = []

    def _pyav_cascade(_imgs, **kw):
        trace.append(f"pyav:{kw['codec']}")
        if kw["codec"] == "h264_nvenc":
            raise RuntimeError("pyav wrapper transient")
        raise ValueError("Unknown encoder 'libx264'")

    def _ff_cascade(_exe, _imgs, **kw):
        trace.append(f"ff:{kw['codec']}")
        if kw["codec"] == "nvenc":
            raise RuntimeError("ffmpeg nvenc non-hw failure")
        Path(kw["out_path"]).write_bytes(b"tier4-ok")

    d1 = tmp_path / "cascade"
    d1.mkdir()
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_plan_yuv_conversion", return_value=(False, 4, True)),
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=True),
        mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
        mock.patch.object(sv, "_probe_nvenc", return_value=True),
        mock.patch.object(sv, "_encode_with_pyav", side_effect=_pyav_cascade),
        mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=_ff_cascade),
    ):
        _run_save(d1, filename_prefix="casc", images=frames, encoder="auto")
    assert trace == ["pyav:h264_nvenc", "ff:nvenc", "pyav:libx264", "ff:libx264"]

    # 2) NV1 -> NV2 under explicit encoder="nvenc"
    nv_trace: list[str] = []
    d2 = tmp_path / "nv12"
    d2.mkdir()
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_plan_yuv_conversion", return_value=(True, 4, True)),
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=True),
        mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
        mock.patch.object(sv, "_probe_nvenc", return_value=True),
        mock.patch.object(
            sv,
            "_encode_with_pyav",
            side_effect=lambda *_a, **kw: (nv_trace.append(f"pyav:{kw['codec']}"), (_ for _ in ()).throw(RuntimeError("pyav nvenc fail"))),
        ),
        mock.patch.object(
            sv,
            "_encode_with_ffmpeg",
            side_effect=lambda _e, _i, **kw: (nv_trace.append(f"ff:{kw['codec']}"), Path(kw["out_path"]).write_bytes(b"nv2-ok")),
        ),
    ):
        _run_save(d2, filename_prefix="nv12", images=frames, encoder="nvenc")
    assert nv_trace == ["pyav:h264_nvenc", "ff:nvenc"]

    # 3) Smart skip on OOM / session limit / >4096 / nvenc_vram_ok=False jumps straight to Tier 3 (0 FFmpeg NVENC calls)
    for idx_r, reason in enumerate(("CUDA out of memory", "session limit exceeded", "width exceeds 4096")):
        sk_trace: list[str] = []
        d_sk = tmp_path / f"skip_{idx_r}"
        d_sk.mkdir()
        with (
            mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
            mock.patch.object(sv, "_plan_yuv_conversion", return_value=(True, 4, True)),
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=True),
            mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
            mock.patch.object(sv, "_probe_nvenc", return_value=True),
            mock.patch.object(
                sv,
                "_encode_with_pyav",
                side_effect=lambda _i, **kw: (
                    sk_trace.append(f"pyav:{kw['codec']}"),
                    (_ for _ in ()).throw(RuntimeError(reason)) if kw["codec"] == "h264_nvenc" else Path(kw["out_path"]).write_bytes(b"t3-ok"),
                ),
            ),
            mock.patch.object(
                sv, "_encode_with_ffmpeg", side_effect=lambda *_a, **kw: sk_trace.append(f"ff:{kw['codec']}")
            ),
        ):
            _run_save(d_sk, filename_prefix="sk", images=frames, encoder="auto")
        assert sk_trace == ["pyav:h264_nvenc", "pyav:libx264"], reason

    # nvenc_vram_ok=False skips both Tier 1 and Tier 2
    vram_trace: list[str] = []
    d_vr = tmp_path / "skip_vram"
    d_vr.mkdir()
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_plan_yuv_conversion", return_value=(False, 4, False)),
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=True),
        mock.patch.object(sv, "_probe_nvenc", return_value=True),
        mock.patch.object(
            sv, "_encode_with_pyav", side_effect=lambda _i, **kw: (vram_trace.append(f"pyav:{kw['codec']}"), Path(kw["out_path"]).write_bytes(b"t3-vram"))
        ),
    ):
        _run_save(d_vr, filename_prefix="vr", images=frames, encoder="auto")
    assert vram_trace == ["pyav:libx264"]

    # 4) Tier 3 ENOSPC fails closed (0 Tier 4 calls)
    ff_enospc = [0]
    d_en = tmp_path / "enospc"
    d_en.mkdir()
    with (
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
        mock.patch.object(sv, "_encode_with_pyav", side_effect=OSError(28, "No space left on device")),
        mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=lambda *_a, **_kw: ff_enospc.__setitem__(0, ff_enospc[0] + 1)),
    ):
        with pytest.raises(OSError, match="No space left on device"):
            _run_save(d_en, filename_prefix="en", images=frames, encoder="auto")
    assert ff_enospc[0] == 0
    assert list(d_en.iterdir()) == []

    # 5) Tier 2 creates temp WAV/ffmetadata, fails, falls back to Tier 3 -> zero leftover temp files!
    d_cl = tmp_path / "t2_to_t3_clean"
    d_cl.mkdir()
    seen_stage_files: list[str] = []

    def _ff_t2_fail(_exe, _imgs, **kw):
        assert kw["wav_path"] and os.path.isfile(kw["wav_path"])
        seen_stage_files.append(kw["wav_path"])
        if kw["meta_path"]:
            seen_stage_files.append(kw["meta_path"])
        raise RuntimeError("tier2 transient failure")

    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_plan_yuv_conversion", return_value=(False, 4, True)),
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
        mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
        mock.patch.object(sv, "_probe_nvenc", return_value=True),
        mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=_ff_t2_fail),
    ):
        res = _run_save(d_cl, filename_prefix="clean", images=frames, audio=audio, encoder="auto", prompt={"1": "x"})
    assert len(seen_stage_files) == 2
    for sf in seen_stage_files:
        assert not os.path.exists(sf), f"stage temp leaked: {sf}"
    assert [p.name for p in d_cl.iterdir()] == [res["ui"]["images"][0]["filename"]]


# ---------------------------------------------------------------------------
# C4: Safe _iter_ffmpeg_executables (security, multi-cand, symlink dedup, OS)
# ---------------------------------------------------------------------------
def test_iter_ffmpeg_executables_security_multicand_and_os_variants(tmp_path: Path):
    bin1 = tmp_path / "bin1"
    bin2 = tmp_path / "bin2"
    bin_nx = tmp_path / "bin_nx"
    bin_sym = tmp_path / "bin_sym"
    rel_dir = tmp_path / "rel_bin"
    for d in (bin1, bin2, bin_nx, bin_sym, rel_dir):
        d.mkdir()

    ff1 = bin1 / "ffmpeg"
    ff2 = bin2 / "ffmpeg"
    ff_nx = bin_nx / "ffmpeg"
    ff_rel = rel_dir / "ffmpeg"
    for p in (ff1, ff2, ff_rel):
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        p.chmod(0o755)
    ff_nx.write_text("#!/bin/sh\n", encoding="utf-8")
    ff_nx.chmod(0o644)
    (bin_sym / "ffmpeg").symlink_to(ff1)

    bundled = tmp_path / "bundled_ffmpeg"
    bundled.write_text("#!/bin/sh\n", encoding="utf-8")
    bundled.chmod(0o755)
    fake_iio = SimpleNamespace(get_ffmpeg_exe=lambda: str(bundled))

    path_str = os.pathsep.join(["", "rel_bin", ".", str(bin_nx), str(bin1), str(bin_sym), str(bin2)])
    with (
        mock.patch.dict(os.environ, {"PATH": path_str}),
        mock.patch.dict(sys.modules, {"imageio_ffmpeg": fake_iio}),
        mock.patch.object(sv, "_POSIX_FALLBACK_FFMPEG_PATHS", ()),
    ):
        cands = sv._iter_ffmpeg_executables()
        assert cands == [str(ff1), str(ff2), str(bundled)]
        assert sv._find_ffmpeg_executable() == str(ff1)

    # Multi-candidate penetration: ff1 has no NVENC, ff2 has NVENC -> ff2 selected!
    probed: list[str] = []
    chosen_ff: list[str] = []
    out_dir = tmp_path / "pen"
    out_dir.mkdir()
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_plan_yuv_conversion", return_value=(False, 4, True)),
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
        mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[str(ff1), str(ff2)]),
        mock.patch.object(
            sv,
            "_probe_nvenc",
            side_effect=lambda exe, gpu_index=None: (probed.append(exe), exe == str(ff2))[1],
        ),
        mock.patch.object(
            sv,
            "_encode_with_ffmpeg",
            side_effect=lambda exe, _i, **kw: (chosen_ff.append(exe), Path(kw["out_path"]).write_bytes(b"ok")),
        ),
    ):
        _run_save(out_dir, filename_prefix="pen", images=_make_frames(2, 16, 16), encoder="auto")
    assert probed == [str(ff1), str(ff2)]
    assert chosen_ff == [str(ff2)]

    # Windows variant: ';' separator + ffmpeg.exe only (ignores bare 'ffmpeg' & rejects drive-relative '\foo')
    win_dir = tmp_path / "win_bin"
    win_dir.mkdir()
    win_exe = win_dir / "ffmpeg.exe"
    win_exe.write_bytes(b"MZ")
    win_exe.chmod(0o755)
    (win_dir / "ffmpeg").write_bytes(b"posix")
    (win_dir / "ffmpeg").chmod(0o755)
    with (
        mock.patch.object(sv.os, "name", "nt"),
        mock.patch.object(sv.os, "pathsep", ";"),
        mock.patch.dict(os.environ, {"PATH": f";rel_dir;\\drive_rel;{win_dir}"}),
        mock.patch.dict(sys.modules, {"imageio_ffmpeg": None}),
    ):
        win_cands = sv._iter_ffmpeg_executables()
        assert win_cands == [str(win_exe)]

    # POSIX standard paths included
    std_ff = tmp_path / "std_usr_bin_ffmpeg"
    std_ff.write_text("#!/bin/sh\n", encoding="utf-8")
    std_ff.chmod(0o755)
    with (
        mock.patch.dict(os.environ, {"PATH": ""}),
        mock.patch.dict(sys.modules, {"imageio_ffmpeg": None}),
        mock.patch.object(sv, "_POSIX_FALLBACK_FFMPEG_PATHS", (str(std_ff),)),
    ):
        assert sv._iter_ffmpeg_executables() == [str(std_ff)]

    # All backends missing raises RuntimeError
    with (
        mock.patch.object(sv, "_pyav_available", return_value=False),
        mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[]),
    ):
        with pytest.raises(RuntimeError, match="neither PyAV nor ffmpeg.*install imageio-ffmpeg or system ffmpeg"):
            _run_save(out_dir, filename_prefix="none", images=_make_frames(2, 16, 16), encoder="auto")


# ---------------------------------------------------------------------------
# C5: Explicit encoders, presets, ThreadType.AUTO + real SEI threads & VUI 1/1/1/1
# ---------------------------------------------------------------------------
def test_explicit_encoders_presets_sei_multithread_and_vui(tmp_path: Path):
    # Explicit nvenc fails closed with 0 software calls
    sw_calls = [0]
    with (
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
        mock.patch.object(sv, "_probe_nvenc", return_value=False),
        mock.patch.object(sv, "_encode_with_pyav", side_effect=lambda *_a, **_kw: sw_calls.__setitem__(0, sw_calls[0] + 1)),
        mock.patch.object(sv, "_encode_with_ffmpeg", side_effect=lambda *_a, **_kw: sw_calls.__setitem__(0, sw_calls[0] + 1)),
    ):
        with pytest.raises(RuntimeError, match="h264_nvenc is unavailable"):
            _run_save(tmp_path, filename_prefix="nv_fc", images=_make_frames(2, 16, 16), encoder="nvenc")
    assert sw_calls[0] == 0

    # Presets + crf forwarded to PyAV + ThreadType.AUTO enum + real SEI threads>1 vs 1-thread control + VUI 1/1/1/1
    frames = _make_frames(4, 256, 384)
    seen_opts: list[tuple[dict[str, str], object]] = []
    orig_av_open = av.open

    class _SpyCodecCtx:
        def __init__(self, real_stream):
            self._real_stream = real_stream
            self._real_ctx = real_stream.codec_context

        def open(self, *a, **kw):
            seen_opts.append((dict(self._real_stream.options), self._real_ctx.thread_type))
            return self._real_ctx.open(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._real_ctx, name)

        def __setattr__(self, name, val):
            if name in ("_real_stream", "_real_ctx"):
                object.__setattr__(self, name, val)
            else:
                setattr(self._real_ctx, name, val)

    class _SpyStream:
        def __init__(self, real_stream):
            self._real = real_stream
            self._ctx = _SpyCodecCtx(real_stream)

        @property
        def codec_context(self):
            return self._ctx

        def __getattr__(self, name):
            return getattr(self._real, name)

        def __setattr__(self, name, val):
            if name in ("_real", "_ctx"):
                object.__setattr__(self, name, val)
            else:
                setattr(self._real, name, val)

    class _SpyContainer:
        def __init__(self, real):
            self._real = real

        def add_stream(self, codec, *aa, **kk):
            return _SpyStream(self._real.add_stream(codec, *aa, **kk))

        def __getattr__(self, name):
            return getattr(self._real, name)

    def _spy_av_open(*a, **kw):
        return _SpyContainer(orig_av_open(*a, **kw))

    for preset, crf in (("veryfast", 23), ("fast", 18), ("medium", 20)):
        seen_opts.clear()
        with mock.patch.object(av, "open", side_effect=_spy_av_open):
            res = _run_save(tmp_path, filename_prefix=f"p_{preset}", images=frames, encoder="libx264", preset=preset, crf=crf)
        assert seen_opts and seen_opts[0][0] == {"crf": str(crf), "preset": preset}
        assert seen_opts[0][1] == av.codec.context.ThreadType.AUTO
        mp4 = tmp_path / res["ui"]["images"][0]["filename"]
        info = _probe_mp4(mp4)
        assert info["vui"] == (1, 1, 1, 1)
        assert info["pix_fmt"] == "yuv420p"
        if preset == "fast":
            m_auto = re.search(rb"threads=(\d+)", mp4.read_bytes())
            assert m_auto is not None
            auto_threads = int(m_auto.group(1))
            if (os.cpu_count() or 1) > 1:
                assert auto_threads > 1, f"Expected multi-threaded x264 SEI threads>1, got {auto_threads}"

    # 1-thread control confirms SEI threads=1
    buf_1t = io.BytesIO()
    with av.open(buf_1t, mode="w", format="mp4", options={}) as c1:
        vs1 = c1.add_stream("libx264", rate=Fraction(24, 1))
        vs1.width, vs1.height, vs1.pix_fmt = 384, 256, "yuv420p"
        vs1.options = {"crf": "18", "preset": "fast"}
        vs1.codec_context.thread_count = 1
        vs1.codec_context.open(True)
        vf = av.VideoFrame(384, 256, "yuv420p")
        for p in vf.planes:
            p.update(bytes(p.buffer_size))
        for _ in range(4):
            for pkt in vs1.encode(vf):
                c1.mux(pkt)
        for pkt in vs1.encode(None):
            c1.mux(pkt)
    m_1t = re.search(rb"threads=(\d+)", buf_1t.getvalue())
    assert m_1t is not None and int(m_1t.group(1)) == 1


# ---------------------------------------------------------------------------
# C6: Probe cache, BytesIO options={}, multi-GPU, CUDA_VISIBLE_DEVICES, timeout no poison
# ---------------------------------------------------------------------------
def test_probe_cache_bytesio_multigpu_env_and_timeout_no_poison(tmp_path: Path):
    sv._clear_nvenc_probe_cache()

    # 1) _probe_pyav_nvenc uses BytesIO + options={} and caches positive permanently / negative 60s
    open_calls: list[tuple[type, dict[str, str]]] = []

    class _FakeStream:
        def __init__(self):
            self.width = 0
            self.height = 0
            self.pix_fmt = ""
            self.bit_rate = None
            self.options = {}
            self.codec_context = SimpleNamespace(open=lambda *_a, **_kw: None)

        def encode(self, frame=None):
            return [b"pkt"] if frame is not None else []

    class _FakeContainer:
        def __init__(self, bio):
            self._bio = bio

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def add_stream(self, _codec, **_kw):
            return _FakeStream()

        def mux(self, pkt):
            self._bio.write(pkt)

    def _fake_av_open(target, **kw):
        open_calls.append((type(target), dict(kw.get("options") or {})))
        return _FakeContainer(target)

    fake_av = SimpleNamespace(
        open=_fake_av_open,
        VideoFrame=lambda w, h, fmt: SimpleNamespace(
            planes=[
                SimpleNamespace(buffer_size=w * h, update=lambda _b: None),
                SimpleNamespace(buffer_size=w * h // 2, update=lambda _b: None),
            ],
            pts=0,
        ),
    )
    with (
        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}),
        mock.patch.dict(sys.modules, {"av": fake_av}),
    ):
        assert sv._probe_pyav_nvenc(gpu_index=0) is True
        assert sv._probe_pyav_nvenc(gpu_index=0) is True  # cached permanently
    assert len(open_calls) == 1
    assert open_calls[0] == (io.BytesIO, {})

    # 2) CUDA_VISIBLE_DEVICES masks probing without poisoning cache
    for mask_val in ("", "-1", "   ", "-1, -1"):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask_val}):
            assert sv._cuda_masked_by_env() is True
            assert sv._probe_pyav_nvenc(gpu_index=0) is False
    with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
        assert sv._cuda_masked_by_env() is False
        assert sv._probe_pyav_nvenc(gpu_index=0) is True  # still positive-cached!

    # 3) Multi-GPU: images.device.index takes precedence over _active_cuda_device_index()
    fake_cuda_t = SimpleNamespace(device=torch.device("cuda", 1))
    with mock.patch.object(sv, "_active_cuda_device_index", return_value=0):
        assert sv._resolve_gpu_index(fake_cuda_t) == 1
        assert sv._resolve_gpu_index(_make_frames(1, 4, 4)) == 0

    # 4) _probe_nvenc TimeoutExpired MUST NOT write negative cache
    sv._clear_nvenc_probe_cache()
    ff_bin = tmp_path / "fake_ff"
    ff_bin.write_bytes(b"v1")
    with (
        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
        mock.patch.object(sv.subprocess, "run", side_effect=subprocess.TimeoutExpired(["ffmpeg"], 5.0)),
    ):
        assert sv._probe_nvenc(str(ff_bin), gpu_index=0) is False
    assert len(sv._NVENC_PROBE_CACHE) == 0, "Timeout must NOT poison _NVENC_PROBE_CACHE"

    # Non-timeout failure writes 60s negative cache; stat change & TTL & CACHE_REGISTRY clear it
    with (
        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
        mock.patch.object(sv.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr=b"")),
    ):
        assert sv._probe_nvenc(str(ff_bin), gpu_index=0) is False
    assert len(sv._NVENC_PROBE_CACHE) == 1
    pools = [p for p in cr.CACHE_REGISTRY.list_pools() if "_NVENC_PROBE_CACHE" in p.symbols]
    assert len(pools) == 1
    pools[0].release_all(None)
    assert len(sv._NVENC_PROBE_CACHE) == 0


# ---------------------------------------------------------------------------
# C7: BT.709 0-diff independent ref (incl. half-integer), fp64, strips, plane guards
# ---------------------------------------------------------------------------
def test_bt709_independent_ref_fp64_strips_and_plane_guards():
    # Two exact 1x2x2 FP32 half-integer counterexamples where pre-averaging RGB diverges by 1 LSB from y_lin 2x2 order
    # (exact U=54 vs pre-avg 55, and exact U=147 vs pre-avg 146)
    half_int_cases = [
        torch.tensor(
            [[[
                [0.9100000262260437, 0.8899999856948853, 0.12447890639305115],
                [0.8299999833106995, 0.7300000190734863, 0.1944785863161087],
            ], [
                [0.7699999809265137, 0.6700000166893005, 0.09447859227657318],
                [0.6899999976158142, 0.8100000023841858, 0.08447858691215515],
            ]]],
            dtype=torch.float32,
        ),
        torch.tensor(
            [[[
                [0.12999999523162842, 0.17000000178813934, 0.40715864300727844],
                [0.38999998569488525, 0.4300000071525574, 0.5371585488319397],
            ], [
                [0.27000001072883606, 0.09000000357627869, 0.33715853095054626],
                [0.07000000029802322, 0.3100000023841858, 0.3471585214138031],
            ]]],
            dtype=torch.float32,
        ),
    ]
    rng = torch.Generator().manual_seed(2026)
    rand_batch = torch.rand((3, 50, 66, 3), generator=rng, dtype=torch.float32)

    for pix_fmt in ("nv12", "yuv420p"):
        for sample in (*half_int_cases, rand_batch):
            ref = _independent_bt709_ref(sample, pix_fmt=pix_fmt)
            got = sv._tensor_chunk_to_bt709_yuv(sample, pad_h=0, pad_w=0, pix_fmt=pix_fmt, target_device="cpu").numpy()
            assert int(np.abs(got.astype(np.int32) - ref.astype(np.int32)).max()) == 0, pix_fmt

    # All valid dtypes incl. float64 + RGBA + 2x2 + single/dual-axis odd replicate padding
    for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.uint8):
        inp = _make_frames(2, 6, 8, channels=4, dtype=dt)
        ref = _independent_bt709_ref(inp, pix_fmt="yuv420p")
        got = sv._tensor_chunk_to_bt709_yuv(inp, pad_h=0, pad_w=0, pix_fmt="yuv420p", target_device="cpu").numpy()
        assert int(np.abs(got.astype(np.int32) - ref.astype(np.int32)).max()) == 0, dt

    for h, w in ((2, 2), (50, 66), (65, 64), (64, 65), (65, 67)):
        pad_h, pad_w = h & 1, w & 1
        inp = _make_frames(1, h, w, dtype=torch.float32)
        ref = _independent_bt709_ref(inp, pad_h=pad_h, pad_w=pad_w, pix_fmt="yuv420p")
        got = sv._tensor_chunk_to_bt709_yuv(inp, pad_h=pad_h, pad_w=pad_w, pix_fmt="yuv420p", target_device="cpu").numpy()
        assert np.array_equal(got, ref), (h, w)
        # Verify odd-axis replicate padding duplicates exact last row/col
        enc_h, enc_w = h + pad_h, w + pad_w
        y_plane = got[0, : enc_h * enc_w].reshape(enc_h, enc_w)
        if pad_h:
            assert np.array_equal(y_plane[-1, :], y_plane[-2, :])
        if pad_w:
            assert np.array_equal(y_plane[:, -1], y_plane[:, -2])

    # Reject int32 / int64 / bool
    for bad_dt in (torch.int32, torch.int64, torch.bool):
        with pytest.raises(ValueError, match="dtype"):
            sv._prepare_rgb_float(torch.zeros((1, 4, 4, 3), dtype=bad_dt))

    # 4K (3840x2160) CPU strip conversion == full-frame BT.709 with 0-byte diff!
    frame_4k = torch.zeros((1, 2160, 3840, 3), dtype=torch.uint8)
    frame_4k[0, ::17, ::19, 0] = 200
    frame_4k[0, 1::13, 2::23, 1] = 150
    frame_4k[0, 3::11, 5::29, 2] = 90
    for pix_fmt in ("yuv420p", "nv12"):
        full_4k = sv._tensor_chunk_to_bt709_yuv(frame_4k, pad_h=0, pad_w=0, pix_fmt=pix_fmt, target_device="cpu")
        strip_slot = torch.empty_like(full_4k)
        sv._convert_chunk_to_yuv_cpu_into(frame_4k, strip_slot, pad_h=0, pad_w=0, pix_fmt=pix_fmt)
        assert torch.equal(strip_slot, full_4k), f"4K strip mismatch for {pix_fmt}"

    # _update_video_plane guards: line_size < w_p rejected, non-contiguous slice works, torch.zeros zero-pads stride tail
    bad_plane = SimpleNamespace(line_size=16, buffer_size=64, update=lambda _b: None)
    with pytest.raises(ValueError, match="line_size"):
        sv._update_video_plane(bad_plane, torch.zeros((4, 20), dtype=torch.uint8))

    captured: list[bytes] = []
    padded_plane = SimpleNamespace(line_size=16, buffer_size=4 * 16, update=lambda b: captured.append(bytes(b)))
    non_contig = torch.arange(4 * 20, dtype=torch.uint8).reshape(4, 20)[:, ::2]  # (4, 10) non-contiguous!
    assert not non_contig.is_contiguous()
    cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
    sv._update_video_plane(padded_plane, non_contig, cache)
    assert len(captured) == 1 and len(captured[0]) == 64
    arr = np.frombuffer(captured[0], dtype=np.uint8).reshape(4, 16)
    assert np.array_equal(arr[:, :10], non_contig.contiguous().numpy())
    assert int(arr[:, 10:].max()) == 0, "stride padding tail must be strictly zeroed"


# ---------------------------------------------------------------------------
# C8: AAC rates, 8ch both backends, <8000 Hz reject, sync, \x00 & 150 KiB huge_bs
# ---------------------------------------------------------------------------
def test_aac_rates_8ch_both_backends_low_sr_reject_and_metadata_exact(tmp_path: Path):
    assert sv._select_aac_sample_rate(12345) == 12000
    assert sv._select_aac_sample_rate(50000) == 48000
    assert sv._select_aac_sample_rate(192000) == 96000
    assert sv._select_aac_sample_rate(48000) == 48000
    for low_sr in (8, 24, 7999, 0, -1, True):
        with pytest.raises(ValueError, match="sample_rate"):
            sv._select_aac_sample_rate(low_sr)
        with pytest.raises(ValueError, match="sample_rate"):
            sv._normalize_audio({"waveform": torch.zeros((1, 100)), "sample_rate": low_sr})

    # _build_ffmpeg_command allows yuv420p, adds -color_range tv, -ar <target_sr>, and -ac 2 for >2ch
    cmd_8 = sv._build_ffmpeg_command(
        "/bin/ffmpeg",
        width=64,
        height=64,
        fps=24.0,
        codec="libx264",
        crf=18,
        preset="fast",
        wav_path="/tmp/a.wav",
        meta_path=None,
        input_pix_fmt="yuv420p",
        audio_sample_rate=12345,
        audio_channels=8,
        out_path="/tmp/o.mp4",
    )
    assert cmd_8[cmd_8.index("-pix_fmt") + 1] == "yuv420p"
    assert "-color_range" in cmd_8 and cmd_8[cmd_8.index("-color_range") + 1] == "tv"
    assert "-x264-params" in cmd_8
    assert cmd_8[cmd_8.index("-x264-params") + 1] == "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off"
    assert "-ar" in cmd_8 and cmd_8[cmd_8.index("-ar") + 1] == "12000"
    assert "-ac" in cmd_8 and cmd_8[cmd_8.index("-ac") + 1] == "2"
    cmd_nv = sv._build_ffmpeg_command(
        "/bin/ffmpeg",
        width=64,
        height=64,
        fps=24.0,
        codec="nvenc",
        crf=18,
        preset="fast",
        wav_path=None,
        meta_path=None,
        input_pix_fmt="nv12",
        gpu_index=0,
        out_path="/tmp/nv.mp4",
    )
    assert "-x264-params" not in cmd_nv
    with pytest.raises(ValueError, match="input_pix_fmt"):
        sv._build_ffmpeg_command(
            "/bin/ffmpeg", width=64, height=64, fps=24.0, codec="libx264", crf=18, preset="fast",
            wav_path=None, meta_path=None, input_pix_fmt="bgr24", out_path="/tmp/o.mp4",
        )

    # 8ch downmix + \x00 strip + 150 KiB huge_bs exact roundtrip on BOTH PyAV and FFmpeg
    frames = _make_frames(8, 32, 32)
    aud_8ch = _make_sine_audio(8 / 24.0, 50000, channels=8)
    huge_bs = "X" * 150_000 + "\\"
    meta_extra = {"null_val": "ab\x00cd", "k\x00ey": "v\x00al", "huge_bs": huge_bs}

    for tag, patch_ctx in (
        ("pyav", mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=[])),
        ("ffmpeg", mock.patch.object(sv, "_pyav_available", return_value=False)),
    ):
        d = tmp_path / f"both_{tag}"
        d.mkdir()
        with patch_ctx:
            res = _run_save(
                d, filename_prefix=f"m_{tag}", images=frames, audio=aud_8ch, fps=24.0,
                encoder="libx264", preset="veryfast", extra_pnginfo=meta_extra,
            )
        info = _probe_mp4(d / res["ui"]["images"][0]["filename"])
        assert info["audio_channels"] == 2, tag
        assert info["audio_sample_rate"] == 48000, tag
        assert info["metadata"].get("null_val") == "abcd", tag
        assert info["metadata"].get("key") == "val", tag
        assert info["metadata"].get("huge_bs") == huge_bs, (tag, len(info["metadata"].get("huge_bs", "")))
        assert info["vui"] == (1, 1, 1, 1), tag

    # 12345 Hz 64-frame duration sync check + 200ms offset negative control
    frames_64 = _make_frames(64, 32, 32)
    dur_64 = 64.0 / 24.0
    aud_12345 = _make_sine_audio(dur_64, 12345, channels=2)
    d_sync = tmp_path / "sync12345"
    d_sync.mkdir()
    res_s = _run_save(d_sync, filename_prefix="s12345", images=frames_64, audio=aud_12345, fps=24.0, encoder="libx264", preset="veryfast")
    info_s = _probe_mp4(d_sync / res_s["ui"]["images"][0]["filename"])
    max_tol_ms = max(50.0, math.ceil(1.5 * 1024.0 / 12000.0 * 1000.0))
    assert info_s["audio_sample_rate"] == 12000
    assert abs(float(info_s["video_dur_ms"]) - float(info_s["audio_dur_ms"])) <= max_tol_ms
    assert abs(float(info_s["audio_start_ms"])) < 50.0

    # Negative control: 200ms shorter audio exceeds tolerance (proving the sync check has real bite)
    aud_short = _make_sine_audio(dur_64 - 0.35, 12345, channels=2)
    res_bad = _run_save(d_sync, filename_prefix="s12345_short", images=frames_64, audio=aud_short, fps=24.0, encoder="libx264", preset="veryfast")
    info_bad = _probe_mp4(d_sync / res_bad["ui"]["images"][0]["filename"])
    assert abs(float(info_bad["video_dur_ms"]) - float(info_bad["audio_dur_ms"])) > max_tol_ms


# ---------------------------------------------------------------------------
# C9: Dual-budget order, 4K RAM cap <=150 MiB, d2h_ev.synchronize() before read, OOM
# ---------------------------------------------------------------------------
def test_dual_budget_order_4k_ram_cap_d2h_sync_and_oom():
    frames_4k_stub = SimpleNamespace(
        device=torch.device("cpu"),
        shape=(8, 2160, 3840, 3),
        element_size=lambda: 4,
    )
    # 1) 4K + 8 GiB VRAM + 128 MiB Host RAM -> ram_capped_chunk=1, gpu_fit>=2 -> eff_chunk=1 < 2 -> use_gpu=False!
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda _idx=0: (8 * (1 << 30), 12 * (1 << 30)),
    )
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_get_effective_host_ram_bytes", return_value=128 * 1024 * 1024),
        mock.patch.object(torch, "cuda", fake_cuda),
    ):
        use_gpu, chunk, nv_ok = sv._plan_yuv_conversion(frames_4k_stub, enc_w=3840, enc_h=2160, num_frames=8, gpu_index=0)
    assert use_gpu is False and chunk == 1 and nv_ok is True

    # 2) mem_get_info exception -> nvenc_vram_ok=False
    bad_cuda = SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda _idx=0: (_ for _ in ()).throw(RuntimeError("driver error")),
    )
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_get_effective_host_ram_bytes", return_value=16 * (1 << 30)),
        mock.patch.object(torch, "cuda", bad_cuda),
    ):
        use_gpu2, _c2, nv_ok2 = sv._plan_yuv_conversion(frames_4k_stub, enc_w=3840, enc_h=2160, num_frames=8, gpu_index=0)
    assert use_gpu2 is False and nv_ok2 is False

    # 3) 4K CPU strip fallback + 2 slots total encoder peak RAM <= 150 MiB
    yuv_4k_bytes = (3840 * 2160 * 3) // 2
    slot_cap = sv._CPU_YUV_SLOT_BUDGET_BYTES
    ram_chunk = min(sv._FRAME_CHUNK_SIZE, max(1, slot_cap // yuv_4k_bytes))
    strip_h = max(2, (sv._CPU_YUV_STRIP_WORK_BUDGET_BYTES // max(1, 3840 * sv._GPU_YUV_WORK_BPP)) & ~1)
    assert 2 * ram_chunk * yuv_4k_bytes + strip_h * 3840 * sv._GPU_YUV_WORK_BPP <= 150 * 1024 * 1024

    frame_4k = torch.zeros((2, 2160, 3840, 3), dtype=torch.uint8)
    tracemalloc.start()
    try:
        out_slot = torch.empty((1, yuv_4k_bytes), dtype=torch.uint8)
        sv._convert_chunk_to_yuv_cpu_into(frame_4k[:1], out_slot, pad_h=0, pad_w=0, pix_fmt="yuv420p")
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak <= 150 * 1024 * 1024

    # 4) use_gpu=False -> 0 pin_memory=True and 0 torch.cuda.Stream calls
    pin_calls = [0]
    stream_calls = [0]
    orig_empty = torch.empty

    def _spy_empty(*a, **kw):
        if kw.get("pin_memory"):
            pin_calls[0] += 1
        return orig_empty(*a, **kw)

    with (
        mock.patch.object(torch, "empty", side_effect=_spy_empty),
        mock.patch.object(torch.cuda, "Stream", side_effect=lambda *_a, **_kw: stream_calls.__setitem__(0, stream_calls[0] + 1)),
    ):
        sv._run_async_yuv_pipeline(
            _make_frames(20, 16, 16),
            lambda _s, _c: None,
            width=16,
            height=16,
            pad_h=0,
            pad_w=0,
            pix_fmt="yuv420p",
            use_gpu=False,
            chunk_frames=8,
            gpu_index=None,
        )
    assert pin_calls[0] == 0 and stream_calls[0] == 0

    # 5) Shared consumer entry calls d2h_ev.synchronize() strictly BEFORE consumer_fn reads slot
    gate = threading.Event()
    order: list[str] = []

    class _DelayedEvent:
        def __init__(self):
            self.is_d2h = False

        def record(self, stream=None):
            if stream is not None and getattr(stream, "is_copy", False):
                self.is_d2h = True

        def synchronize(self):
            if self.is_d2h:
                gate.wait(timeout=3.0)
                order.append("d2h_sync")

    class _FakeStream:
        def __init__(self, device=None, is_copy=True):
            self.is_copy = is_copy

        def wait_event(self, _ev):
            return None

        def synchronize(self):
            return None

    fake_cuda_ev = SimpleNamespace(
        is_available=lambda: True,
        Stream=lambda device=None: _FakeStream(device=device, is_copy=True),
        Event=_DelayedEvent,
        current_stream=lambda device=None: _FakeStream(device=device, is_copy=False),
        stream=lambda _s: contextlib.nullcontext(),
        empty_cache=lambda: None,
    )

    class _FakeGpuOut:
        def __init__(self, cpu_t):
            self._t = cpu_t
            self.device = SimpleNamespace(type="cuda", index=0)

        def record_stream(self, _s):
            return None

        def to(self, device=None):
            return self._t

    orig_yuv = sv._tensor_chunk_to_bt709_yuv
    orig_copy = torch.Tensor.copy_

    def _fake_copy(self, src, non_blocking=False):
        if isinstance(src, _FakeGpuOut):
            return orig_copy(self, src._t, non_blocking=False)
        return orig_copy(self, src, non_blocking=non_blocking)

    def _release_later():
        time.sleep(0.06)
        assert order == [], f"consumer ran before d2h_ev.synchronize(): {order}"
        gate.set()

    releaser = threading.Thread(target=_release_later, daemon=True)
    releaser.start()
    with (
        mock.patch.object(torch, "cuda", fake_cuda_ev),
        mock.patch.object(torch, "empty", side_effect=lambda *a, **kw: orig_empty(*a, **{k: v for k, v in kw.items() if k != "pin_memory"})),
        mock.patch.object(torch.Tensor, "copy_", _fake_copy),
        mock.patch.object(
            sv,
            "_tensor_chunk_to_bt709_yuv",
            side_effect=lambda c, *, pad_h, pad_w, pix_fmt="nv12", target_device=None: _FakeGpuOut(
                orig_yuv(c, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device="cpu")
            ),
        ),
    ):
        sv._run_async_yuv_pipeline(
            _make_frames(12, 8, 8),
            lambda _s, _c: order.append("consume"),
            width=8,
            height=8,
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=True,
            chunk_frames=6,
            gpu_index=0,
        )
    releaser.join(timeout=2.0)
    assert order == ["d2h_sync", "consume", "d2h_sync", "consume"]

    # 6) Real _encode_with_ffmpeg 4K CPU fallback writes per-frame (<=12 MiB/write) & peak <=150 MiB
    f4k_5 = torch.zeros((5, 2160, 3840, 3), dtype=torch.uint8)
    frame_yuv_b = (3840 * 2160 * 3) // 2
    write_sizes: list[int] = []

    class _CountingStdin:
        def write(self, data):
            write_sizes.append(len(data))
            return len(data)

        def close(self):
            return None

    def _fake_popen_4k(_cmd, **_kw):
        return SimpleNamespace(
            stdin=_CountingStdin(),
            stderr=SimpleNamespace(read=lambda _n=4096: b"", close=lambda: None),
            poll=lambda: 0,
            kill=lambda: None,
            wait=lambda timeout=None: 0,
        )

    with mock.patch.object(sv.subprocess, "Popen", side_effect=_fake_popen_4k):
        sv._encode_with_ffmpeg(
            "/fake/ffmpeg",
            f4k_5,
            width=3840,
            height=2160,
            pad_h=0,
            pad_w=0,
            fps=24.0,
            codec="libx264",
            crf=18,
            preset="veryfast",
            wav_path=None,
            meta_path=None,
            use_gpu=False,
            chunk_frames=4,
            out_path="/tmp/unused_4k.mp4",
        )
    assert write_sizes == [frame_yuv_b] * 5
    assert max(write_sizes) <= 12 * 1024 * 1024
    assert 2 * 4 * frame_yuv_b + sv._CPU_YUV_STRIP_WORK_BUDGET_BYTES + max(write_sizes) <= 150 * 1024 * 1024


# ---------------------------------------------------------------------------
# C10: 33-frame PyAV same-thread affinity, dual-side errors, hung PyAV, timeout>BrokenPipe
# ---------------------------------------------------------------------------
def test_async_pipeline_affinity_hung_pyav_and_timeout_priority(tmp_path: Path):
    # 1) 33-frame PyAV multi-chunk encode: open, every encode, and close on SAME thread + slow write 0 frame loss
    frames_33 = _make_frames(33, 32, 32)
    tids: dict[str, set[int]] = {"open": set(), "encode": set(), "close": set()}
    orig_av_open = av.open

    class _AffinityStream:
        def __init__(self, real):
            self._real = real

        def encode(self, frame=None):
            tids["encode"].add(threading.get_ident())
            if frame is not None:
                time.sleep(0.002)
            return self._real.encode(frame)

        def __getattr__(self, name):
            return getattr(self._real, name)

        def __setattr__(self, name, val):
            if name == "_real":
                object.__setattr__(self, name, val)
            else:
                setattr(self._real, name, val)

    class _AffinityContainer:
        def __init__(self, real):
            self._real = real

        def add_stream(self, *aa, **kk):
            return _AffinityStream(self._real.add_stream(*aa, **kk))

        def close(self):
            tids["close"].add(threading.get_ident())
            return self._real.close()

        def __getattr__(self, name):
            return getattr(self._real, name)

    def _spy_affinity_open(*a, **kw):
        tids["open"].add(threading.get_ident())
        return _AffinityContainer(orig_av_open(*a, **kw))

    mp4_33 = tmp_path / "aff33.mp4"
    with mock.patch.object(av, "open", side_effect=_spy_affinity_open):
        sv._encode_with_pyav(
            frames_33, width=32, height=32, pad_h=0, pad_w=0, fps=24.0, crf=18, preset="veryfast",
            audio_pair=None, meta={}, out_path=str(mp4_33), use_gpu=False, chunk_frames=16,
        )
    assert len(tids["open"]) == 1 and tids["open"] == tids["encode"] == tids["close"]
    assert _probe_mp4(mp4_33)["frame_count"] == 33

    # 2) Hung PyAV consumer thread on timeout: copy_stream.synchronize() runs, NO os.replace, NO unlink of live tmp_path!
    hang_release = threading.Event()
    hung_tmp_paths: list[str] = []
    out_hang = tmp_path / "hung_out"
    out_hang.mkdir()
    orig_replace = os.replace
    replace_calls = [0]

    def _spy_replace(src, dst):
        replace_calls[0] += 1
        return orig_replace(src, dst)

    def _hung_pyav_encode(imgs, **kw):
        hung_tmp_paths.append(kw["out_path"])
        sv._run_async_yuv_pipeline(
            imgs,
            lambda _s, _c: hang_release.wait(timeout=5.0),
            width=kw["width"],
            height=kw["height"],
            pad_h=0,
            pad_w=0,
            pix_fmt="yuv420p",
            use_gpu=False,
            chunk_frames=8,
            gpu_index=None,
            timeout_sec=0.05,
            consumer_alive_out=kw.get("consumer_alive_out"),
            thread_name="qf-hung-pyav-test",
        )

    try:
        with (
            mock.patch.object(sv, "_WRITER_JOIN_TIMEOUT_SEC", 0.05),
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
            mock.patch.object(sv, "_encode_with_pyav", side_effect=_hung_pyav_encode),
            mock.patch.object(sv.os, "replace", side_effect=_spy_replace),
        ):
            with pytest.raises(RuntimeError, match="timed out"):
                _run_save(out_hang, filename_prefix="hung", images=_make_frames(20, 16, 16), encoder="libx264")
        assert replace_calls[0] == 0
        assert hung_tmp_paths and os.path.exists(hung_tmp_paths[0]), "in-use tmp_path must NOT be unlinked while hung thread lives"
        assert not any(p.name.endswith("_.mp4") for p in out_hang.iterdir())
    finally:
        hang_release.set()
        for t in threading.enumerate():
            if t.name == "qf-hung-pyav-test":
                t.join(timeout=2.0)

    # 2b) Hung PyAV consumer with use_gpu=True (mock copy_stream): MUST call copy_stream.synchronize(),
    #     0 os.replace calls, and 0 unlink of live tmp_path!
    gpu_hang_release = threading.Event()
    gpu_hung_tmp_paths: list[str] = []
    gpu_out_hang = tmp_path / "hung_out_gpu"
    gpu_out_hang.mkdir()
    gpu_replace_calls = [0]
    spy_streams: list[Any] = []
    orig_empty_c10 = torch.empty
    orig_yuv_c10 = sv._tensor_chunk_to_bt709_yuv
    orig_copy_c10 = torch.Tensor.copy_

    class _SpyCopyStream:
        def __init__(self, device=None, is_copy=True):
            self.device = device
            self.is_copy = is_copy
            self.sync_calls = 0

        def wait_event(self, _ev):
            return None

        def synchronize(self):
            self.sync_calls += 1

    class _DummyEvent:
        def record(self, _stream=None):
            return None

        def synchronize(self):
            return None

    class _FakeGpuYuv:
        def __init__(self, cpu_t):
            self._t = cpu_t
            self.device = SimpleNamespace(type="cuda", index=0)

        def record_stream(self, _s):
            return None

        def to(self, device=None):
            return self._t

    def _make_spy_stream(device=None):
        s = _SpyCopyStream(device=device, is_copy=True)
        spy_streams.append(s)
        return s

    fake_cuda_c10 = SimpleNamespace(
        is_available=lambda: True,
        Stream=_make_spy_stream,
        Event=_DummyEvent,
        current_stream=lambda device=None: _SpyCopyStream(device=device, is_copy=False),
        stream=lambda _s: contextlib.nullcontext(),
        empty_cache=lambda: None,
    )

    def _fake_copy_c10(self, src, non_blocking=False):
        if isinstance(src, _FakeGpuYuv):
            return orig_copy_c10(self, src._t, non_blocking=False)
        return orig_copy_c10(self, src, non_blocking=non_blocking)

    def _spy_replace_gpu(src, dst):
        gpu_replace_calls[0] += 1
        return orig_replace(src, dst)

    def _hung_pyav_gpu_encode(imgs, **kw):
        gpu_hung_tmp_paths.append(kw["out_path"])
        sv._run_async_yuv_pipeline(
            imgs,
            lambda _s, _c: gpu_hang_release.wait(timeout=5.0),
            width=kw["width"],
            height=kw["height"],
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=True,
            chunk_frames=8,
            gpu_index=0,
            timeout_sec=0.05,
            consumer_alive_out=kw.get("consumer_alive_out"),
            thread_name="qf-hung-pyav-gpu-test",
        )

    try:
        with (
            mock.patch.object(torch, "cuda", fake_cuda_c10),
            mock.patch.object(
                torch,
                "empty",
                side_effect=lambda *a, **kw: orig_empty_c10(*a, **{k: v for k, v in kw.items() if k != "pin_memory"}),
            ),
            mock.patch.object(torch.Tensor, "copy_", _fake_copy_c10),
            mock.patch.object(
                sv,
                "_tensor_chunk_to_bt709_yuv",
                side_effect=lambda c, *, pad_h, pad_w, pix_fmt="nv12", target_device=None: _FakeGpuYuv(
                    orig_yuv_c10(c, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device="cpu")
                ),
            ),
            mock.patch.object(sv, "_WRITER_JOIN_TIMEOUT_SEC", 0.05),
            mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
            mock.patch.object(sv, "_encode_with_pyav", side_effect=_hung_pyav_gpu_encode),
            mock.patch.object(sv.os, "replace", side_effect=_spy_replace_gpu),
        ):
            with pytest.raises(RuntimeError, match="timed out"):
                _run_save(gpu_out_hang, filename_prefix="hung_gpu", images=_make_frames(20, 16, 16), encoder="libx264")
        assert len(spy_streams) == 1 and spy_streams[0].sync_calls >= 1, (
            f"copy_stream.synchronize() MUST run before returning on hung PyAV GPU timeout: {spy_streams}"
        )
        assert gpu_replace_calls[0] == 0
        assert gpu_hung_tmp_paths and os.path.exists(gpu_hung_tmp_paths[0]), (
            "in-use tmp_path must NOT be unlinked while hung GPU PyAV thread lives"
        )
        assert not any(p.name.endswith("_.mp4") for p in gpu_out_hang.iterdir())
    finally:
        gpu_hang_release.set()
        for t in threading.enumerate():
            if t.name == "qf-hung-pyav-gpu-test":
                t.join(timeout=2.0)

    # 3) FFmpeg timeout priority over secondary BrokenPipeError (no fallback!)
    class _TimeoutBpStdin:
        def __init__(self, ev):
            self._ev = ev

        def write(self, _d):
            self._ev.wait(timeout=2.0)
            raise BrokenPipeError("pipe broken after kill")

        def close(self):
            return None

    t_ev = threading.Event()

    def _fake_popen_to(_cmd, **_kw):
        return SimpleNamespace(
            stdin=_TimeoutBpStdin(t_ev),
            stderr=SimpleNamespace(read=lambda _n=4096: b"", close=lambda: None),
            poll=lambda: None if not t_ev.is_set() else -9,
            kill=lambda: t_ev.set(),
            wait=lambda timeout=None: -9,
        )

    with (
        mock.patch.object(sv, "_pyav_available", return_value=False),
        mock.patch.object(sv, "_iter_ffmpeg_executables", return_value=["/fake/ffmpeg"]),
        mock.patch.object(sv, "_ENCODE_MIN_TIMEOUT_SEC", 0.05),
        mock.patch.object(sv, "_ENCODE_TIMEOUT_PER_FRAME_SEC", 0.001),
        mock.patch.object(sv.subprocess, "Popen", side_effect=_fake_popen_to),
    ):
        with pytest.raises(RuntimeError, match="timed out"):
            _run_save(tmp_path, filename_prefix="to_bp", images=_make_frames(4, 16, 16), encoder="libx264")


# ---------------------------------------------------------------------------
# C11: FaceRefine 8-slot + 22/22 workflows + telemetry.py hierarchical cgroup v2
# ---------------------------------------------------------------------------
def test_facerefine_8slot_22wf_and_telemetry_cgroup_parity(tmp_path: Path):
    wf_path = _REPO_ROOT / "example_workflows" / "QuantFunc-FaceRefine-Video.json"
    doc = json.loads(wf_path.read_text(encoding="utf-8"))
    node12 = next(n for n in doc["nodes"] if n["id"] == 12)
    assert node12["type"] == "QuantFuncSaveVideo"
    assert node12["properties"]["Node name for S&R"] == "QuantFuncSaveVideo"
    assert [(i["name"], i["type"]) for i in node12["inputs"]] == [
        ("video", "VIDEO"),
        ("images", "IMAGE"),
        ("audio", "AUDIO"),
        ("filename_prefix", "STRING"),
        ("encoder", "COMBO"),
        ("crf", "INT"),
        ("preset", "COMBO"),
        ("fps", "FLOAT"),
    ]
    assert node12["widgets_values"] == ["video/QuantFunc_FaceRefine_Video", "auto", 18, "fast", 24.0]
    assert node12["widgets_values_named"] == {
        "filename_prefix": "video/QuantFunc_FaceRefine_Video",
        "encoder": "auto",
        "crf": 18,
        "preset": "fast",
        "fps": 24.0,
    }
    node1 = next(n for n in doc["nodes"] if n["id"] == 1)
    assert node1["widgets_values"][0] == node1["widgets_values_named"]["text"]
    assert "QuantFuncSaveVideo" in node1["widgets_values"][0]
    assert "8-bit BT.709 H.264 + AAC" in node1["widgets_values"][0]

    # 22/22 video workflows use QuantFuncSaveVideo with matching upstream fps (18x24.0 + 4x16.0)
    fps_counts: dict[float, int] = {}
    for p in sorted((_REPO_ROOT / "example_workflows").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        assert not [n for n in d.get("nodes", []) if n.get("type") == "SaveVideo"], p.name
        qfs = [n for n in d.get("nodes", []) if n.get("type") == "QuantFuncSaveVideo"]
        if qfs:
            fps_val = float(qfs[0]["widgets_values"][4])
            fps_counts[fps_val] = fps_counts.get(fps_val, 0) + 1
    assert sum(fps_counts.values()) == 22 and fps_counts.get(24.0) == 18 and fps_counts.get(16.0) == 4

    # Hierarchical cgroup v2: parent cap (2 GiB - 512 MiB = 1.5 GiB) tighter than leaf cap (4 GiB - 1 GiB = 3 GiB)
    cg_root = tmp_path / "custom_cg2"
    parent_dir = cg_root / "kubepods"
    leaf_dir = parent_dir / "pod1"
    leaf_dir.mkdir(parents=True)
    (cg_root / "memory.max").write_text("max\n", encoding="ascii")
    (cg_root / "memory.current").write_text("0\n", encoding="ascii")
    (parent_dir / "memory.max").write_text(str(2 * (1 << 30)), encoding="ascii")
    (parent_dir / "memory.current").write_text(str(512 * (1 << 20)), encoding="ascii")
    (leaf_dir / "memory.max").write_text(str(4 * (1 << 30)), encoding="ascii")
    (leaf_dir / "memory.current").write_text(str(1 * (1 << 30)), encoding="ascii")

    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/kubepods/pod1\n", encoding="utf-8")
    proc_mi = tmp_path / "proc_mountinfo"
    proc_mi.write_text(f"29 22 0:26 / {cg_root} rw,nosuid - cgroup2 cgroup2 rw\n", encoding="utf-8")

    capped, avail = qf_tel._read_cgroup_v2_ram_cap_readonly(
        proc_cgroup_path=str(proc_cg),
        proc_mountinfo_path=str(proc_mi),
    )
    assert capped is True and avail == (2 * (1 << 30) - 512 * (1 << 20))

    # Traversal attempt in /proc/self/cgroup is rejected by commonpath guard
    proc_cg_bad = tmp_path / "proc_cgroup_bad"
    proc_cg_bad.write_text("0::/../../etc\n", encoding="utf-8")
    assert qf_tel._resolve_cgroup_v2_dir_readonly(
        proc_cgroup_path=str(proc_cg_bad),
        proc_mountinfo_path=str(proc_mi),
    ) is None


# ---------------------------------------------------------------------------
# C12: ComfyUI Mutation Arms M1-M10 (every mutation turns its target assertion RED)
# ---------------------------------------------------------------------------
def test_mutations_b3_comfy(tmp_path: Path):
    # M1: _iter_ffmpeg_executables stops at first candidate -> multi-candidate list loses 2nd candidate
    src_iter = textwrap.dedent(inspect.getsource(sv._iter_ffmpeg_executables))
    anchor_m1 = "        found.append(cand)"
    assert anchor_m1 in src_iter
    ns_m1 = dict(sv._iter_ffmpeg_executables.__globals__)
    exec(compile(src_iter.replace(anchor_m1, "        found.append(cand)\n        break", 1), "<mut:m1>", "exec"), ns_m1)
    d1, d2 = tmp_path / "m1a", tmp_path / "m1b"
    d1.mkdir(); d2.mkdir()
    for d in (d1, d2):
        f = d / "ffmpeg"; f.write_text("#!/bin/sh\n", encoding="utf-8"); f.chmod(0o755)
    with mock.patch.dict(os.environ, {"PATH": f"{d1}{os.pathsep}{d2}"}), mock.patch.dict(sys.modules, {"imageio_ffmpeg": None}), mock.patch.object(sv, "_POSIX_FALLBACK_FFMPEG_PATHS", ()):
        assert len(sv._iter_ffmpeg_executables()) == 2
        with pytest.raises(AssertionError):
            assert len(ns_m1["_iter_ffmpeg_executables"]()) == 2

    # M2: _is_safe_abs_dir allows relative PATH -> relative dir passes
    src_abs = textwrap.dedent(inspect.getsource(sv._is_safe_abs_dir))
    ns_m2 = dict(sv._is_safe_abs_dir.__globals__)
    exec(compile(src_abs.replace("return os.path.isabs(entry)", "return True", 1), "<mut:m2>", "exec"), ns_m2)
    assert sv._is_safe_abs_dir("rel/bin", is_win=False) is False
    with pytest.raises(AssertionError):
        assert ns_m2["_is_safe_abs_dir"]("rel/bin", is_win=False) is False

    # M3: _plan_yuv_conversion checks gpu_fit >= min(num_frames, 2) BEFORE clamping by ram_capped_chunk
    src_plan = textwrap.dedent(inspect.getsource(sv._plan_yuv_conversion))
    anchor_m3 = "    eff_chunk = min(gpu_fit, ram_capped_chunk)\n    if eff_chunk < min(int(num_frames), 2):"
    assert anchor_m3 in src_plan
    ns_m3 = dict(sv._plan_yuv_conversion.__globals__)
    exec(
        compile(
            src_plan.replace(anchor_m3, "    eff_chunk = min(gpu_fit, ram_capped_chunk)\n    if gpu_fit < min(int(num_frames), 2):", 1),
            "<mut:m3>",
            "exec",
        ),
        ns_m3,
    )
    stub_4k = SimpleNamespace(device=torch.device("cpu"), shape=(8, 2160, 3840, 3), element_size=lambda: 4)
    fake_cuda = SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _i=0: (8 * (1 << 30), 12 * (1 << 30)))
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(sv, "_get_effective_host_ram_bytes", return_value=128 * 1024 * 1024),
        mock.patch.object(torch, "cuda", fake_cuda),
    ):
        u_good, _, _ = sv._plan_yuv_conversion(stub_4k, enc_w=3840, enc_h=2160, num_frames=8, gpu_index=0)
        ns_m3["_cuda_masked_by_env"] = lambda: False
        ns_m3["_get_effective_host_ram_bytes"] = lambda: 128 * 1024 * 1024
        u_bad, _, _ = ns_m3["_plan_yuv_conversion"](stub_4k, enc_w=3840, enc_h=2160, num_frames=8, gpu_index=0)
    assert u_good is False
    with pytest.raises(AssertionError):
        assert u_bad is False

    # M4: encoder="nvenc" wrongly falls back to _run_software_tiers()
    src_sv = textwrap.dedent(inspect.getsource(sv.QuantFuncSaveVideo.save_video))
    anchor_m4 = (
        '                    raise RuntimeError(\n'
        '                        "QuantFuncSaveVideo: encoder=\'nvenc\' requested, but h264_nvenc is unavailable "\n'
        '                        "on this system; choose \'auto\' or \'libx264\'"\n'
        '                    )'
    )
    assert anchor_m4 in src_sv
    mut_m4 = src_sv.replace(anchor_m4, "                    _run_software_tiers()", 1)
    ns_m4 = dict(sv.QuantFuncSaveVideo.save_video.__globals__)
    exec(compile(mut_m4, "<mut:m4>", "exec"), ns_m4)
    d_m4 = tmp_path / "m4"
    d_m4.mkdir()
    with (
        mock.patch.object(sv, "_probe_pyav_nvenc", return_value=False),
        mock.patch.object(sv, "_probe_nvenc", return_value=False),
        mock.patch.dict(sys.modules, {"folder_paths": _make_fake_folder_paths(d_m4)}),
    ):
        with pytest.raises((AssertionError, pytest.fail.Exception)):
            with pytest.raises(RuntimeError, match="h264_nvenc is unavailable"):
                ns_m4["save_video"](sv.QuantFuncSaveVideo(), filename_prefix="m4", images=_make_frames(2, 16, 16), encoder="nvenc")

    # M5: BT.709 pre-averages RGB before computing y_2x2 -> breaks exact 0-diff on half-integer input
    src_bt = textwrap.dedent(inspect.getsource(sv._rgb_float_to_bt709_yuv_planes))
    anchor_m5 = "    y_2x2 = y_lin.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))"
    assert anchor_m5 in src_bt
    mut_m5 = src_bt.replace(
        anchor_m5,
        "    g_2x2 = g.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))\n"
        "    y_2x2 = _BT709_KR * r.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4)) + _BT709_KG * g_2x2 + _BT709_KB * b.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))",
        1,
    )
    ns_m5 = dict(sv._rgb_float_to_bt709_yuv_planes.__globals__)
    exec(compile(mut_m5, "<mut:m5>", "exec"), ns_m5)
    # Exact 1x2x2 FP32 half-integer blocks (U=54 vs pre-avg 55, and U=147 vs pre-avg 146)
    for exp_u, probe_vals in (
        (54, [[[[0.9100000262260437, 0.8899999856948853, 0.12447890639305115], [0.8299999833106995, 0.7300000190734863, 0.1944785863161087]], [[0.7699999809265137, 0.6700000166893005, 0.09447859227657318], [0.6899999976158142, 0.8100000023841858, 0.08447858691215515]]]]),
        (147, [[[[0.12999999523162842, 0.17000000178813934, 0.40715864300727844], [0.38999998569488525, 0.4300000071525574, 0.5371585488319397]], [[0.27000001072883606, 0.09000000357627869, 0.33715853095054626], [0.07000000029802322, 0.3100000023841858, 0.3471585214138031]]]]),
    ):
        probe_rgb = torch.tensor(probe_vals, dtype=torch.float32)
        _, u_ref, _ = sv._rgb_float_to_bt709_yuv_planes(probe_rgb)
        _, u_m5, _ = ns_m5["_rgb_float_to_bt709_yuv_planes"](probe_rgb)
        assert int(u_ref.item()) == exp_u
        with pytest.raises(AssertionError):
            assert int(u_m5.item()) == exp_u

    # M6: yuv420p chroma reshaped by enc_h // 4 fails on 66x50 (H % 4 == 2)
    src_yuv = textwrap.dedent(inspect.getsource(sv._tensor_chunk_to_bt709_yuv))
    anchor_m6 = "    return torch.cat((y_u8.reshape(n, -1), u_u8.reshape(n, -1), v_u8.reshape(n, -1)), dim=1).contiguous()"
    assert anchor_m6 in src_yuv
    mut_m6 = src_yuv.replace(
        anchor_m6,
        "    enc_h, enc_w = int(rgb_f.shape[1]), int(rgb_f.shape[2])\n"
        "    return torch.cat((y_u8, u_u8.reshape(n, enc_h // 4, enc_w), v_u8.reshape(n, enc_h // 4, enc_w)), dim=1).reshape(n, -1)",
        1,
    )
    ns_m6 = dict(sv._tensor_chunk_to_bt709_yuv.__globals__)
    exec(compile(mut_m6, "<mut:m6>", "exec"), ns_m6)
    f66x50 = _make_frames(1, 50, 66)
    assert sv._tensor_chunk_to_bt709_yuv(f66x50, pad_h=0, pad_w=0, pix_fmt="yuv420p", target_device="cpu").shape == (1, 4950)
    with pytest.raises(RuntimeError):
        ns_m6["_tensor_chunk_to_bt709_yuv"](f66x50, pad_h=0, pad_w=0, pix_fmt="yuv420p", target_device="cpu")

    # M7: deleting d2h_event.synchronize() in shared consumer entry turns sync-before-read RED
    src_pipe = textwrap.dedent(inspect.getsource(sv._run_async_yuv_pipeline))
    anchor_m7 = "                    if d2h_event is not None:\n                        d2h_event.synchronize()"
    assert anchor_m7 in src_pipe
    ns_m7 = dict(sv._run_async_yuv_pipeline.__globals__)
    exec(compile(src_pipe.replace(anchor_m7, "                    pass", 1), "<mut:m7>", "exec"), ns_m7)
    synced_m7 = [0]

    class _EvM7:
        def record(self, _s=None):
            return None

        def synchronize(self):
            synced_m7[0] += 1

    fake_cuda_m7 = SimpleNamespace(
        is_available=lambda: True,
        Stream=lambda device=None: SimpleNamespace(wait_event=lambda _e: None, synchronize=lambda: None),
        Event=_EvM7,
        current_stream=lambda device=None: SimpleNamespace(),
        stream=lambda _s: contextlib.nullcontext(),
        empty_cache=lambda: None,
    )
    orig_empty = torch.empty
    orig_copy = torch.Tensor.copy_
    orig_yuv = sv._tensor_chunk_to_bt709_yuv

    class _GpuWrap:
        def __init__(self, t):
            self._t = t
            self.device = SimpleNamespace(type="cuda", index=0)

        def record_stream(self, _s):
            return None

    with (
        mock.patch.object(torch, "cuda", fake_cuda_m7),
        mock.patch.object(torch, "empty", side_effect=lambda *a, **kw: orig_empty(*a, **{k: v for k, v in kw.items() if k != "pin_memory"})),
        mock.patch.object(torch.Tensor, "copy_", lambda self, s, non_blocking=False: orig_copy(self, s._t if isinstance(s, _GpuWrap) else s, non_blocking=False)),
    ):
        ns_m7["_tensor_chunk_to_bt709_yuv"] = lambda c, *, pad_h, pad_w, pix_fmt="nv12", target_device=None: _GpuWrap(orig_yuv(c, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device="cpu"))
        ns_m7["_run_async_yuv_pipeline"](
            _make_frames(12, 8, 8), lambda _s, _c: None, width=8, height=8, pad_h=0, pad_w=0,
            pix_fmt="nv12", use_gpu=True, chunk_frames=6, gpu_index=0,
        )
    with pytest.raises(AssertionError):
        assert synced_m7[0] == 2

    # M8: normal completion draining filled_q drops queued frames on 33-frame slow consumer
    anchor_m8 = "        if had_producer_exc or stop_event.is_set():"
    assert anchor_m8 in src_pipe
    ns_m8 = dict(sv._run_async_yuv_pipeline.__globals__)
    exec(compile(src_pipe.replace(anchor_m8, "        if True:", 1), "<mut:m8>", "exec"), ns_m8)
    got_m8 = [0]
    ns_m8["_run_async_yuv_pipeline"](
        _make_frames(33, 8, 8),
        lambda _s, cnt: (time.sleep(0.04), got_m8.__setitem__(0, got_m8[0] + cnt)),
        width=8, height=8, pad_h=0, pad_w=0, pix_fmt="yuv420p", use_gpu=False, chunk_frames=16, gpu_index=None,
    )
    with pytest.raises(AssertionError):
        assert got_m8[0] == 33

    # M9: removing \x00 strip in _build_metadata_dict & trailing-\\ guard in _write_ffmetadata turns both RED
    src_meta = textwrap.dedent(inspect.getsource(sv._build_metadata_dict))
    ns_m9a = dict(sv._build_metadata_dict.__globals__)
    exec(compile(src_meta.replace('.replace("\\x00", "")', ""), "<mut:m9a>", "exec"), ns_m9a)
    with pytest.raises(AssertionError):
        assert ns_m9a["_build_metadata_dict"](None, {"k": "a\x00b"})["k"] == "ab"

    src_wff = textwrap.dedent(inspect.getsource(sv._write_ffmetadata))
    anchor_m9b = '    if not body.endswith("\\\\"):\n        body += "\\n"'
    assert anchor_m9b in src_wff
    ns_m9b = dict(sv._write_ffmetadata.__globals__)
    exec(compile(src_wff.replace(anchor_m9b, '    body += "\\n"', 1), "<mut:m9b>", "exec"), ns_m9b)
    p_m9 = tmp_path / "m9.ffmeta"
    ns_m9b["_write_ffmetadata"]({"huge_bs": "X" * 10 + "\\"}, str(p_m9))
    with pytest.raises(AssertionError):
        assert not p_m9.read_text(encoding="utf-8").endswith("\\\n")

    # M10: removing -ac 2 and -color_range tv from _build_ffmpeg_command turns both assertions RED
    src_cmd = textwrap.dedent(inspect.getsource(sv._build_ffmpeg_command))
    mut_m10 = src_cmd.replace('        "-color_range", "tv",\n', "", 1).replace('        if int(audio_channels) > 2:\n            cmd.extend(["-ac", "2"])\n', "", 1)
    assert mut_m10 != src_cmd
    ns_m10 = dict(sv._build_ffmpeg_command.__globals__)
    exec(compile(mut_m10, "<mut:m10>", "exec"), ns_m10)
    bad_cmd = ns_m10["_build_ffmpeg_command"](
        "/bin/ffmpeg", width=64, height=64, fps=24.0, codec="libx264", crf=18, preset="fast",
        wav_path="/tmp/a.wav", meta_path=None, input_pix_fmt="yuv420p", audio_sample_rate=48000, audio_channels=8, out_path="/tmp/o.mp4",
    )
    with pytest.raises(AssertionError):
        assert "-color_range" in bad_cmd
    with pytest.raises(AssertionError):
        assert "-ac" in bad_cmd

    # M10b: removing -x264-params from _build_ffmpeg_command turns the libx264 BT.709 VUI assertion RED
    x264_line = '            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",\n'
    assert x264_line in src_cmd
    ns_m10b = dict(sv._build_ffmpeg_command.__globals__)
    exec(compile(src_cmd.replace(x264_line, "", 1), "<mut:m10b>", "exec"), ns_m10b)
    bad_cmd_m10b = ns_m10b["_build_ffmpeg_command"](
        "/bin/ffmpeg", width=64, height=64, fps=24.0, codec="libx264", crf=18, preset="fast",
        wav_path=None, meta_path=None, input_pix_fmt="yuv420p", out_path="/tmp/o.mp4",
    )
    with pytest.raises(AssertionError):
        assert "-x264-params" in bad_cmd_m10b


def test_r2_audio_trim_single_chunk_pyav_timeout_and_broken_pipe_propagation(tmp_path: Path):
    """Part B #9a:
    - Audio longer than video duration is trimmed before PyAV & FFmpeg muxing.
    - Single-chunk PyAV path enforces timeout_sec when configured (does not hang synchronously).
    - BrokenPipeError in PyAV path propagates instead of silently publishing truncated output."""
    # 1) Audio longer than video duration is trimmed before BOTH PyAV and FFmpeg muxing
    frames = _make_frames(12, 32, 32)  # 0.5s @ 24fps
    long_audio = _make_sine_audio(2.0, 48000, channels=2)  # 4x longer than video!
    trimmed_pair = sv._trim_audio_to_video_duration(
        sv._normalize_audio(long_audio), num_frames=12, fps=24.0
    )
    assert trimmed_pair is not None
    assert trimmed_pair[0].shape == (2, 24000)

    for tag, use_pyav in (("pyav", True), ("ffmpeg", False)):
        d = tmp_path / f"trim_{tag}"
        d.mkdir()
        with mock.patch.object(sv, "_pyav_available", return_value=use_pyav):
            res = _run_save(
                d, filename_prefix=f"trim_{tag}", images=frames, audio=long_audio,
                fps=24.0, encoder="libx264", preset="veryfast",
            )
        info = _probe_mp4(d / res["ui"]["images"][0]["filename"])
        assert info["audio_streams"] == 1
        assert float(info["audio_dur_ms"]) <= float(info["video_dur_ms"]) + 100.0, (tag, info)

    # 2) Single-chunk PyAV path (num_frames <= chunk_frames) enforces timeout_sec!
    small_frames = _make_frames(4, 16, 16)
    unblock = threading.Event()

    def _hung_consumer(_slot, _cnt):
        unblock.wait(timeout=5.0)

    t0 = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            sv._run_async_yuv_pipeline(
                small_frames,
                _hung_consumer,
                width=16,
                height=16,
                pad_h=0,
                pad_w=0,
                pix_fmt="yuv420p",
                use_gpu=False,
                chunk_frames=16,
                gpu_index=None,
                timeout_sec=0.05,
                on_timeout_or_error=unblock.set,
                allow_sync_single_chunk=True,
                swallow_broken_pipe=False,
            )
    finally:
        unblock.set()
    assert (time.monotonic() - t0) < 1.5

    # 3) BrokenPipeError propagates when swallow_broken_pipe=False (both sync and async paths!)
    def _pipe_fail(_slot, _cnt):
        raise BrokenPipeError("pyav mux write failed")

    # Sync single-chunk path (timeout_sec=None)
    with pytest.raises(BrokenPipeError, match="pyav mux write failed"):
        sv._run_async_yuv_pipeline(
            small_frames, _pipe_fail, width=16, height=16, pad_h=0, pad_w=0,
            pix_fmt="yuv420p", use_gpu=False, chunk_frames=16, gpu_index=None,
            timeout_sec=None, allow_sync_single_chunk=True, swallow_broken_pipe=False,
        )
    # Async path (timeout_sec set)
    with pytest.raises(BrokenPipeError, match="pyav mux write failed"):
        sv._run_async_yuv_pipeline(
            small_frames, _pipe_fail, width=16, height=16, pad_h=0, pad_w=0,
            pix_fmt="yuv420p", use_gpu=False, chunk_frames=16, gpu_index=None,
            timeout_sec=2.0, allow_sync_single_chunk=True, swallow_broken_pipe=False,
        )
    # Contrast: FFmpeg default (swallow_broken_pipe=True) still returns pipe_broken=True cleanly
    assert (
        sv._run_async_yuv_pipeline(
            small_frames, _pipe_fail, width=16, height=16, pad_h=0, pad_w=0,
            pix_fmt="yuv420p", use_gpu=False, chunk_frames=16, gpu_index=None,
            timeout_sec=None, allow_sync_single_chunk=True, swallow_broken_pipe=True,
        )
        is True
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
