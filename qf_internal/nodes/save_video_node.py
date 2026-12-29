"""L4 ComfyUI componentized video saver node (`QuantFuncSaveVideo`).

Supports both drop-in `VIDEO` (`CreateVideo` / `VideoFromComponents`) replacement and
direct `IMAGE` + optional `AUDIO` + `fps` inputs (bypassing `CreateVideo`). Uses a
4-tier encoding waterfall (PyAV `h264_nvenc` -> multi-candidate FFmpeg `h264_nvenc` ->
PyAV multi-threaded `libx264` -> multi-candidate FFmpeg `libx264`) backed by a shared
dual-budget (VRAM + Host-RAM) BT.709 TV-range YUV conversion and 2-slot async pipeline
with zero NumPy requirement and zero SDK dependency.
"""
from __future__ import annotations

from fractions import Fraction
import io
import json
import logging
import math
import ntpath
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import wave

_log = logging.getLogger(__name__)

VALID_ENCODERS: tuple[str, ...] = ("auto", "nvenc", "libx264")
VALID_PRESETS: tuple[str, ...] = ("fast", "veryfast", "medium")

_FRAME_CHUNK_SIZE = 16
_DEFAULT_FPS = 24.0
_MIN_FPS = 1.0
_MAX_FPS = 120.0
_DEFAULT_CRF = 18
_MIN_CRF = 0
_MAX_CRF = 51
_MIN_DIM_PX = 2
_NVENC_MAX_DIM_PX = 4096
_NVENC_PROBE_SIZE = 256
_NVENC_PROBE_TIMEOUT_SEC = 5.0
_NVENC_NEG_CACHE_TTL_SEC = 60.0
_ENCODE_MIN_TIMEOUT_SEC = 60.0
_ENCODE_TIMEOUT_PER_FRAME_SEC = 2.0
_PROCESS_WAIT_KILL_TIMEOUT_SEC = 10.0
_AUDIO_BITRATE_BPS = 192_000
_AUDIO_BITRATE_ARG = "192k"
_AAC_MAX_SAMPLE_RATE = 96_000
_AAC_MAX_CHANNELS = 8
_AAC_VALID_SAMPLE_RATES: tuple[int, ...] = (
    8000,
    11025,
    12000,
    16000,
    22050,
    24000,
    32000,
    44100,
    48000,
    64000,
    88200,
    96000,
)
_PCM16_MAX_INT = 32767
_FPS_DENOM_LIMIT = 1_000_000
_BT709_COLOR_CODE = 1
_STDERR_TAIL_MAX_CHARS = 4096
_STDERR_MAX_CAPTURE_BYTES = 65_536
_STDERR_READ_CHUNK_BYTES = 4096
_CLI_METADATA_MAX_BYTES = 16_384
_POSIX_FILE_MODE_BASE = 0o666
_POSIX_DEFAULT_UMASK = 0o022
_BT709_Y_OFF = 16.0
_BT709_Y_SCALE = 219.0
_BT709_UV_OFF = 128.0
_BT709_UV_SCALE = 224.0
_BT709_KR = 0.2126
_BT709_KG = 0.7152
_BT709_KB = 0.0722
_BT709_Y_MIN = 16
_BT709_Y_MAX = 235
_BT709_UV_MIN = 16
_BT709_UV_MAX = 240
_NV12_QUEUE_MAX = 2
_WRITER_JOIN_TIMEOUT_SEC = 2.0
_WRITER_POLL_TIMEOUT_SEC = 0.05
_CPU_YUV_SLOT_BUDGET_BYTES = 56 * 1024 * 1024
_CPU_YUV_STRIP_WORK_BUDGET_BYTES = 32 * 1024 * 1024
_HOST_RAM_SLOT_BUDGET_FRAC = 0.04
_GPU_YUV_VRAM_BUDGET_FRAC = 0.25
_NVENC_VRAM_RESERVE_BPP = 32
_GPU_YUV_WORK_BPP = 40

_POSIX_FALLBACK_FFMPEG_PATHS: tuple[str, ...] = (
    "/usr/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
    "/opt/homebrew/bin/ffmpeg",
)
_PYAV_NVENC_CACHE_TAG = "pyav:h264_nvenc"
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_UMASK_LOCK = threading.Lock()
_NVENC_PROBE_LOCK = threading.Lock()
# Key: (realpath_or_tag, mtime_ns, size, gpu_index) -> (supported, expires_at_monotonic_or_None)
_NVENC_PROBE_CACHE: dict[tuple[str, int, int, int], tuple[bool, float | None]] = {}

_PYAV_CHANNEL_LAYOUTS: dict[int, str] = {
    1: "mono",
    2: "stereo",
    3: "3.0",
    4: "4.0",
    5: "5.0",
    6: "5.1",
    7: "6.1",
    8: "7.1",
}


from ..capi.tensor_buffer import tensor_to_buffer_readonly as _tensor_to_buffer_readonly


def _validate_filename_prefix(prefix: Any) -> str:
    if not isinstance(prefix, str):
        raise ValueError(f"QuantFuncSaveVideo: filename_prefix must be a string, got {type(prefix).__name__}")
    if "\x00" in prefix:
        raise ValueError("QuantFuncSaveVideo: filename_prefix must not contain null bytes")
    cleaned = prefix.strip()
    if not cleaned:
        raise ValueError("QuantFuncSaveVideo: filename_prefix must not be empty")
    if os.path.isabs(cleaned) or _WIN_DRIVE_RE.match(cleaned) or cleaned.startswith(("/", "\\")):
        raise ValueError(f"QuantFuncSaveVideo: filename_prefix must be relative, got {prefix!r}")
    norm_parts = Path(cleaned.replace("\\", "/")).parts
    if any(part == ".." for part in norm_parts):
        raise ValueError(f"QuantFuncSaveVideo: filename_prefix must not traverse directories ('..'), got {prefix!r}")
    return cleaned


def _resolve_output_target(filename_prefix: str, width: int, height: int) -> tuple[str, str, str, str]:
    """Resolve and containment-check `(full_output_folder, out_filename, subfolder, output_dir)`."""
    import folder_paths  # noqa: PLC0415

    output_dir = folder_paths.get_output_directory()
    full_output_folder, filename, counter, subfolder, _prefix = folder_paths.get_save_image_path(
        filename_prefix,
        output_dir,
        int(width),
        int(height),
    )
    if "\x00" in full_output_folder or "\x00" in filename:
        raise ValueError("QuantFuncSaveVideo: resolved output path contains null bytes")
    output_root = os.path.realpath(output_dir)
    resolved_folder = os.path.realpath(full_output_folder)
    try:
        common = os.path.commonpath([output_root, resolved_folder])
    except ValueError as exc:
        raise ValueError(
            f"QuantFuncSaveVideo: output folder {resolved_folder!r} escapes output root {output_root!r}"
        ) from exc
    if common != output_root:
        raise ValueError(
            f"QuantFuncSaveVideo: output folder {resolved_folder!r} escapes output root {output_root!r}"
        )
    out_filename = f"{filename}_{int(counter):05}_.mp4"
    if os.sep in out_filename or "/" in out_filename or "\\" in out_filename or out_filename in (".", ".."):
        raise ValueError(f"QuantFuncSaveVideo: unsafe output filename {out_filename!r}")
    return resolved_folder, out_filename, subfolder, output_dir


def _ffmpeg_safe_path(path: str) -> str:
    """Prevent leading '-' from being parsed as an ffmpeg option flag."""
    return f"./{path}" if path.startswith("-") else path


def _default_posix_file_mode() -> int:
    """Return `0o666 & ~umask` without clobbering global process umask on Linux."""
    if os.name == "nt":
        return _POSIX_FILE_MODE_BASE
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Umask:"):
                    return _POSIX_FILE_MODE_BASE & ~int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    with _UMASK_LOCK:
        cur = os.umask(_POSIX_DEFAULT_UMASK)
        os.umask(cur)
    return _POSIX_FILE_MODE_BASE & ~cur


def _validate_fps(fps: Any) -> float:
    if isinstance(fps, bool):
        raise ValueError(f"QuantFuncSaveVideo: fps must be a finite number, got {fps!r}")
    try:
        val = float(fps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"QuantFuncSaveVideo: fps must be a finite number, got {fps!r}") from exc
    if not math.isfinite(val) or val < _MIN_FPS or val > _MAX_FPS:
        raise ValueError(f"QuantFuncSaveVideo: fps must be within [{_MIN_FPS}, {_MAX_FPS}], got {val!r}")
    return val


def _validate_crf(crf: Any) -> int:
    if isinstance(crf, bool) or not isinstance(crf, int):
        raise ValueError(f"QuantFuncSaveVideo: crf must be an int, got {crf!r}")
    if crf < _MIN_CRF or crf > _MAX_CRF:
        raise ValueError(f"QuantFuncSaveVideo: crf must be within [{_MIN_CRF}, {_MAX_CRF}], got {crf}")
    return crf


def _validate_choice(name: str, value: Any, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"QuantFuncSaveVideo: {name} must be one of {list(allowed)}, got {value!r}")
    return value


def _unpack_video_components(video: Any) -> tuple[Any, Any, Any]:
    get_comp = getattr(video, "get_components", None)
    if not callable(get_comp):
        raise ValueError("QuantFuncSaveVideo: VIDEO input must provide a callable get_components() method")
    comp = get_comp()
    images = getattr(comp, "images", None)
    audio = getattr(comp, "audio", None)
    frame_rate = getattr(comp, "frame_rate", None)
    return images, audio, frame_rate


def _metadata_disabled() -> bool:
    try:
        from comfy.cli_args import args as cli_args  # noqa: PLC0415

        return bool(getattr(cli_args, "disable_metadata", False))
    except Exception:  # noqa: BLE001
        return False


def _cuda_masked_by_env() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return False
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    return not tokens or all(tok == "-1" for tok in tokens)


def _active_cuda_device_index() -> int:
    if _cuda_masked_by_env():
        return 0
    try:
        import torch  # noqa: PLC0415

        cuda = getattr(torch, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            return max(0, int(cuda.current_device()))
    except Exception:  # noqa: BLE001
        pass
    return 0


def _resolve_gpu_index(images: Any) -> int:
    dev = getattr(images, "device", None)
    if getattr(dev, "type", None) == "cuda":
        idx = getattr(dev, "index", None)
        if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0:
            return idx
    return _active_cuda_device_index()


def _pyav_available() -> bool:
    try:
        import av  # noqa: PLC0415

        return av is not None
    except Exception:  # noqa: BLE001
        return False


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, subprocess.TimeoutExpired) or isinstance(
        getattr(exc, "__cause__", None), subprocess.TimeoutExpired
    ):
        return True
    return "timed out" in str(exc).lower()


def _is_ffmpeg_missing_encoder_error(exc: BaseException, codec: str) -> bool:
    if _is_timeout_error(exc):
        return False
    raw_l = str(exc).lower()
    # Strip the outer "ffmpeg (<codec>) failed (rc=N): " wrapper so we inspect only raw stderr.
    stderr_l = raw_l
    m_prefix = re.search(r"ffmpeg\s*\([^)]*\)\s*failed\s*\(rc=-?\d+\)\s*:\s*", raw_l)
    if m_prefix is not None:
        stderr_l = raw_l[m_prefix.end() :]
    codec_l = re.escape(codec.lower())
    return bool(
        re.search(
            rf"(?:unknown|no\s+such)\s+encoder\b"
            rf"|encoder\s+['\"]?{codec_l}['\"]?\s+(?:not\s+found|is\s+not\s+(?:available|supported)|unavailable)"
            rf"|encoder\s+not\s+found\b"
            rf"|unrecognized\s+option\s+['\"]?-?(?:crf|preset|x264-params)['\"]?",
            stderr_l,
        )
    )


def _is_pyav_missing_encoder_error(exc: BaseException, codec: str) -> bool:
    if _is_timeout_error(exc):
        return False
    if isinstance(exc, ImportError):
        return True
    raw_l = str(exc).lower()
    codec_l = re.escape(codec.lower())
    return bool(
        re.search(
            rf"(?:unknown|no\s+such|invalid)\s+(?:codec|encoder)\b"
            rf"|(?:codec|encoder)\s+['\"]?{codec_l}['\"]?\s+(?:not\s+found|is\s+not\s+(?:available|supported)|unavailable)"
            rf"|cannot\s+find\s+(?:codec|encoder)\b",
            raw_l,
        )
    )


def _is_nvenc_hw_or_limit_error(exc: BaseException) -> bool:
    if _is_timeout_error(exc):
        return False
    msg_l = str(exc).lower()
    return any(
        tok in msg_l
        for tok in (
            "out of memory",
            "nv_enc_err_out_of_memory",
            "session limit",
            "maximum number of simultaneous",
            "incompatible client key",
            "exceeds maximum",
            "max width",
            "max height",
            "4096",
            "unsupported device",
            "no capable devices",
            "cannot load libcuda",
            "cannot load libnvidia-encode",
            "minimum required nvidia driver",
            "does not support",
            "hardware is not",
        )
    )


def _is_safe_abs_dir(entry: str, *, is_win: bool) -> bool:
    if not entry:
        return False
    if is_win:
        if entry.startswith("\\") and not entry.startswith("\\\\"):
            return False
        return ntpath.isabs(entry)
    return os.path.isabs(entry)


def _iter_ffmpeg_executables() -> list[str]:
    """Return deduplicated, verified absolute ffmpeg executable paths (PATH -> POSIX std -> imageio_ffmpeg)."""
    is_win = os.name == "nt"
    exe_name = "ffmpeg.exe" if is_win else "ffmpeg"
    raw_candidates: list[str] = []

    path_env = os.environ.get("PATH", "")
    for raw_entry in path_env.split(os.pathsep):
        entry = raw_entry.strip('"') if is_win else raw_entry
        if not _is_safe_abs_dir(entry, is_win=is_win):
            continue
        raw_candidates.append(os.path.join(entry, exe_name))

    if not is_win:
        raw_candidates.extend(_POSIX_FALLBACK_FFMPEG_PATHS)

    try:
        import imageio_ffmpeg  # noqa: PLC0415

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if isinstance(bundled, str) and bundled and _is_safe_abs_dir(bundled, is_win=is_win):
            raw_candidates.append(bundled)
    except Exception:  # noqa: BLE001
        pass

    found: list[str] = []
    seen: set[str] = set()
    for cand in raw_candidates:
        if not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            continue
        key = os.path.normcase(os.path.realpath(cand))
        if key in seen:
            continue
        seen.add(key)
        found.append(cand)
    return found


def _find_ffmpeg_executable() -> str | None:
    cands = _iter_ffmpeg_executables()
    return cands[0] if cands else None


def _clear_nvenc_probe_cache() -> None:
    with _NVENC_PROBE_LOCK:
        _NVENC_PROBE_CACHE.clear()


def _release_nvenc_probe_cache(_ctx: Any = None) -> int:
    _clear_nvenc_probe_cache()
    return 0


from ..runtime_policy import cache_registry as _qf_cache_reg_sv  # noqa: E402

_qf_cache_reg_sv.CACHE_REGISTRY.register_cache(
    "qf_internal.nodes.save_video_node.nvenc_probe_cache",
    offload_vram=None,
    release_all=_release_nvenc_probe_cache,
    holds_gpu_resources=False,
    symbols=("_NVENC_PROBE_CACHE",),
)


def _nvenc_cache_key(ffmpeg_exe: str, gpu_index: int) -> tuple[str, int, int, int] | None:
    try:
        real = os.path.realpath(ffmpeg_exe)
        st = os.stat(real)
        return (real, int(st.st_mtime_ns), int(st.st_size), int(gpu_index))
    except OSError:
        return None


def _probe_pyav_nvenc(*, gpu_index: int | None = None) -> bool:
    """In-process 1-frame PyAV `h264_nvenc` probe via BytesIO (options={}; zero disk/NumPy)."""
    if _cuda_masked_by_env():
        return False
    eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
    cache_key = (_PYAV_NVENC_CACHE_TAG, 0, 0, eff_gpu)
    now = time.monotonic()
    with _NVENC_PROBE_LOCK:
        cached = _NVENC_PROBE_CACHE.get(cache_key)
    if cached is not None:
        supported, expires_at = cached
        if expires_at is None or now < expires_at:
            return supported

    try:
        import av  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False

    supported = False
    buf = io.BytesIO()
    try:
        with av.open(buf, mode="w", format="mp4", options={}) as container:
            vstream = container.add_stream("h264_nvenc", rate=Fraction(25, 1))
            vstream.width = _NVENC_PROBE_SIZE
            vstream.height = _NVENC_PROBE_SIZE
            vstream.pix_fmt = "nv12"
            vstream.bit_rate = 0
            vstream.options = {
                "gpu": str(eff_gpu),
                "preset": "p5",
                "rc": "vbr",
                "cq": "23",
            }
            vstream.codec_context.open(True)
            frame = av.VideoFrame(_NVENC_PROBE_SIZE, _NVENC_PROBE_SIZE, "nv12")
            frame.planes[0].update(bytes([_BT709_Y_MIN]) * int(frame.planes[0].buffer_size))
            frame.planes[1].update(bytes([int(_BT709_UV_OFF)]) * int(frame.planes[1].buffer_size))
            frame.pts = 0
            pkts = 0
            for pkt in vstream.encode(frame):
                container.mux(pkt)
                pkts += 1
            for pkt in vstream.encode(None):
                container.mux(pkt)
                pkts += 1
        supported = pkts > 0 and buf.tell() > 0
    except Exception as exc:  # noqa: BLE001
        _log.debug("[qf_save_video] pyav h264_nvenc probe failed (gpu=%d): %s", eff_gpu, exc)
        supported = False

    expires_at = None if supported else (time.monotonic() + _NVENC_NEG_CACHE_TTL_SEC)
    with _NVENC_PROBE_LOCK:
        _NVENC_PROBE_CACHE[cache_key] = (supported, expires_at)
    return supported


def _probe_nvenc(ffmpeg_exe: str, *, gpu_index: int | None = None) -> bool:
    """Run a binary/GPU-keyed 1-frame hardware dry-run for `h264_nvenc` (never uses shell=True)."""
    if _cuda_masked_by_env():
        return False
    eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
    cache_key = _nvenc_cache_key(ffmpeg_exe, eff_gpu)
    now = time.monotonic()
    if cache_key is not None:
        with _NVENC_PROBE_LOCK:
            cached = _NVENC_PROBE_CACHE.get(cache_key)
        if cached is not None:
            supported, expires_at = cached
            if expires_at is None or now < expires_at:
                return supported

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s={_NVENC_PROBE_SIZE}x{_NVENC_PROBE_SIZE}:d=0.04:r=25",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-gpu",
        str(eff_gpu),
        "-f",
        "null",
        "-",
    ]
    supported = False
    timed_out = False
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=_NVENC_PROBE_TIMEOUT_SEC,
            shell=False,
            check=False,
        )
        supported = res.returncode == 0
    except subprocess.TimeoutExpired as exc:
        _log.debug("[qf_save_video] h264_nvenc probe timed out for %s (gpu=%d): %s", ffmpeg_exe, eff_gpu, exc)
        supported = False
        timed_out = True
    except (OSError, subprocess.SubprocessError) as exc:
        _log.debug("[qf_save_video] h264_nvenc probe failed for %s (gpu=%d): %s", ffmpeg_exe, eff_gpu, exc)
        supported = False

    if cache_key is not None and not timed_out:
        expires_at = None if supported else (time.monotonic() + _NVENC_NEG_CACHE_TTL_SEC)
        with _NVENC_PROBE_LOCK:
            _NVENC_PROBE_CACHE[cache_key] = (supported, expires_at)
    return supported


def _select_aac_sample_rate(sample_rate: Any) -> int:
    """Validate and map integer sample_rate >= 8000 Hz into the standard AAC sample rate set."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise ValueError(f"QuantFuncSaveVideo: audio['sample_rate'] must be an int >= 8000, got {sample_rate!r}")
    if sample_rate < _AAC_VALID_SAMPLE_RATES[0]:
        raise ValueError(
            f"QuantFuncSaveVideo: audio['sample_rate'] must be >= {_AAC_VALID_SAMPLE_RATES[0]} Hz for AAC, "
            f"got {sample_rate}"
        )
    if sample_rate in _AAC_VALID_SAMPLE_RATES:
        return sample_rate
    if sample_rate > _AAC_MAX_SAMPLE_RATE:
        return _AAC_MAX_SAMPLE_RATE
    return min(_AAC_VALID_SAMPLE_RATES, key=lambda r: (abs(r - sample_rate), -r))


def _normalize_audio(audio: Any) -> tuple[Any, int] | None:
    """Extract `(waveform_cs_f32_cpu, sample_rate)` from a ComfyUI AUDIO dict, or None when empty."""
    import torch  # noqa: PLC0415

    if audio is None:
        return None
    if not isinstance(audio, dict):
        raise ValueError(
            f"QuantFuncSaveVideo: audio must be a dict with 'waveform' and 'sample_rate', got {type(audio).__name__}"
        )
    waveform = audio.get("waveform")
    if waveform is None:
        return None
    if not isinstance(waveform, torch.Tensor):
        raise ValueError(f"QuantFuncSaveVideo: audio['waveform'] must be a torch.Tensor, got {type(waveform).__name__}")
    if waveform.numel() == 0:
        return None
    sample_rate = audio.get("sample_rate")
    _select_aac_sample_rate(sample_rate)
    if waveform.ndim == 3:
        wav_cs = waveform[0]
    elif waveform.ndim == 2:
        wav_cs = waveform
    elif waveform.ndim == 1:
        wav_cs = waveform.unsqueeze(0)
    else:
        raise ValueError(
            f"QuantFuncSaveVideo: audio['waveform'] must be 1D/2D/3D, got shape {tuple(waveform.shape)}"
        )
    if wav_cs.shape[0] <= 0 or wav_cs.shape[1] <= 0:
        return None
    if int(wav_cs.shape[0]) > _AAC_MAX_CHANNELS:
        raise ValueError(
            f"QuantFuncSaveVideo: audio channel count {int(wav_cs.shape[0])} exceeds max {_AAC_MAX_CHANNELS}"
        )
    wav_cpu = wav_cs.detach().to(device="cpu", dtype=torch.float32)
    wav_cpu = torch.nan_to_num(wav_cpu, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    return wav_cpu.contiguous(), int(sample_rate)


def _write_temp_wav(wav_cs: Any, sample_rate: int, wav_path: str) -> None:
    """Write 16-bit PCM WAV without NumPy and close the handle strictly before returning."""
    import torch  # noqa: PLC0415

    channels = int(wav_cs.shape[0])
    pcm_sc = (wav_cs.transpose(0, 1).contiguous() * float(_PCM16_MAX_INT)).round().to(torch.int16)
    mv = _tensor_to_buffer_readonly(pcm_sc)
    try:
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(mv)
    finally:
        mv.release()


def _escape_ffmetadata_value(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("\r", "")
        .replace("\n", "\\\n")
    )


def _build_metadata_dict(prompt: Any, extra_pnginfo: Any) -> dict[str, str]:
    meta: dict[str, str] = {}
    if prompt is not None:
        meta["prompt"] = json.dumps(prompt, ensure_ascii=False, default=str).replace("\x00", "")
    if isinstance(extra_pnginfo, dict):
        for key, value in extra_pnginfo.items():
            if not isinstance(key, str):
                continue
            clean_k = key.replace("\x00", "").strip()
            if not clean_k:
                continue
            raw_v = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
            meta[clean_k] = raw_v.replace("\x00", "")
    return meta


def _split_ffmpeg_metadata(meta: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Keep normal metadata inside 0o700 ffmetadata.txt; route small trailing-'\\'/'\\r' keys to CLI."""
    cli_meta: dict[str, str] = {}
    file_meta: dict[str, str] = {}
    overflow_trailing_bs: dict[str, str] = {}
    cli_bytes = 0
    for key, value in meta.items():
        clean_k = key.replace("\x00", "")
        clean_v = value.replace("\x00", "")
        entry_bytes = len(clean_k.encode("utf-8")) + len(clean_v.encode("utf-8")) + 16
        needs_cli = (
            clean_v.endswith("\\")
            or clean_k.endswith("\\")
            or "\r" in clean_v
            or "\r" in clean_k
        )
        if (
            needs_cli
            and ("=" not in clean_k)
            and entry_bytes <= _CLI_METADATA_MAX_BYTES
            and (cli_bytes + entry_bytes) <= _CLI_METADATA_MAX_BYTES
        ):
            cli_meta[clean_k] = clean_v
            cli_bytes += entry_bytes
        elif clean_v.endswith("\\"):
            overflow_trailing_bs[clean_k] = clean_v
        else:
            file_meta[clean_k] = clean_v
    file_meta.update(overflow_trailing_bs)
    return cli_meta, file_meta


def _write_ffmetadata(meta: dict[str, str], meta_path: str) -> None:
    lines = [";FFMETADATA1"]
    for key, value in meta.items():
        lines.append(f"{_escape_ffmetadata_value(key)}={_escape_ffmetadata_value(value)}")
    body = "\n".join(lines)
    if not body.endswith("\\"):
        body += "\n"
    Path(meta_path).write_text(body, encoding="utf-8")


def _is_cuda_oom_error(exc: BaseException) -> bool:
    try:
        import torch  # noqa: PLC0415

        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:  # noqa: BLE001
        pass
    return "out of memory" in str(exc).lower()


def _rgb_float_to_bt709_yuv_planes(rgb_f: Any) -> tuple[Any, Any, Any]:
    """Exact BT.709 TV-range conversion preserving FP32 order: y_lin -> 2x2 averages -> U/V."""
    import torch  # noqa: PLC0415

    n, enc_h, enc_w, _c = rgb_f.shape
    r = rgb_f[..., 0]
    g = rgb_f[..., 1]
    b = rgb_f[..., 2]
    y_lin = _BT709_KR * r + _BT709_KG * g + _BT709_KB * b
    y_u8 = (y_lin * _BT709_Y_SCALE + _BT709_Y_OFF).round_().clamp_(_BT709_Y_MIN, _BT709_Y_MAX).to(torch.uint8)
    y_2x2 = y_lin.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))
    b_2x2 = b.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))
    r_2x2 = r.reshape(n, enc_h // 2, 2, enc_w // 2, 2).mean(dim=(2, 4))
    cb = (b_2x2 - y_2x2) * (1.0 / (2.0 * (1.0 - _BT709_KB)))
    cr = (r_2x2 - y_2x2) * (1.0 / (2.0 * (1.0 - _BT709_KR)))
    u_u8 = (cb * _BT709_UV_SCALE + _BT709_UV_OFF).round_().clamp_(_BT709_UV_MIN, _BT709_UV_MAX).to(torch.uint8)
    v_u8 = (cr * _BT709_UV_SCALE + _BT709_UV_OFF).round_().clamp_(_BT709_UV_MIN, _BT709_UV_MAX).to(torch.uint8)
    return y_u8, u_u8, v_u8


def _prepare_rgb_float(rgb: Any, *, target_device: Any = None) -> Any:
    import torch  # noqa: PLC0415

    if not (rgb.dtype == torch.uint8 or rgb.is_floating_point()):
        raise ValueError(
            f"QuantFuncSaveVideo: images dtype must be floating-point or uint8, got {rgb.dtype}"
        )
    if target_device is not None and rgb.device != torch.device(target_device):
        rgb = rgb.to(device=target_device)
    if rgb.dtype == torch.uint8:
        return rgb.to(dtype=torch.float32) * (1.0 / 255.0)
    return torch.nan_to_num(rgb.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)


def _tensor_chunk_to_bt709_yuv(
    chunk: Any,
    *,
    pad_h: int,
    pad_w: int,
    pix_fmt: str = "nv12",
    target_device: Any = None,
) -> Any:
    """Convert `[N, H, W, C]` to flat BT.709 TV-range YUV `[N, 3*enc_h*enc_w//2]` uint8 (`nv12` or `yuv420p`)."""
    import torch  # noqa: PLC0415

    if pix_fmt not in ("nv12", "yuv420p"):
        raise ValueError(f"QuantFuncSaveVideo: unsupported YUV pix_fmt {pix_fmt!r}")
    rgb_f = _prepare_rgb_float(chunk[..., :3], target_device=target_device)
    if pad_h:
        rgb_f = torch.cat((rgb_f, rgb_f[:, -1:, :, :]), dim=1)
    if pad_w:
        rgb_f = torch.cat((rgb_f, rgb_f[:, :, -1:, :]), dim=2)
    n = int(rgb_f.shape[0])
    y_u8, u_u8, v_u8 = _rgb_float_to_bt709_yuv_planes(rgb_f)
    if pix_fmt == "nv12":
        uv = torch.stack((u_u8, v_u8), dim=-1).reshape(n, -1)
        return torch.cat((y_u8.reshape(n, -1), uv), dim=1).contiguous()
    return torch.cat((y_u8.reshape(n, -1), u_u8.reshape(n, -1), v_u8.reshape(n, -1)), dim=1).contiguous()


def _tensor_chunk_to_bt709_nv12(
    chunk: Any,
    *,
    pad_h: int,
    pad_w: int,
    target_device: Any = None,
) -> Any:
    """Convert `[N, H, W, C]` to BT.709 TV-range NV12 `[N, 3*enc_h//2, enc_w]` uint8."""
    n = int(chunk.shape[0])
    enc_h = int(chunk.shape[1]) + pad_h
    enc_w = int(chunk.shape[2]) + pad_w
    flat = _tensor_chunk_to_bt709_yuv(
        chunk, pad_h=pad_h, pad_w=pad_w, pix_fmt="nv12", target_device=target_device
    )
    return flat.reshape(n, (3 * enc_h) // 2, enc_w)


def _convert_chunk_to_yuv_cpu_into(
    chunk: Any,
    out_slot: Any,
    *,
    pad_h: int,
    pad_w: int,
    pix_fmt: str,
) -> None:
    """Convert `[N, H, W, C]` on CPU by even-row strips (<= 32 MiB workspace) into flat `[N, yuv_bytes]`."""
    import torch  # noqa: PLC0415

    if pix_fmt not in ("nv12", "yuv420p"):
        raise ValueError(f"QuantFuncSaveVideo: unsupported YUV pix_fmt {pix_fmt!r}")
    cnt, src_h, src_w, _ = (int(d) for d in chunk.shape)
    enc_h = src_h + pad_h
    enc_w = src_w + pad_w
    y_bytes = enc_h * enc_w
    uv_plane_bytes = (enc_h // 2) * (enc_w // 2)
    frame_work = enc_h * enc_w * _GPU_YUV_WORK_BPP
    strip_h = max(2, (_CPU_YUV_STRIP_WORK_BUDGET_BYTES // max(1, enc_w * _GPU_YUV_WORK_BPP)) & ~1)

    with torch.no_grad():
        if frame_work <= _CPU_YUV_STRIP_WORK_BUDGET_BYTES:
            batch_n = max(1, _CPU_YUV_STRIP_WORK_BUDGET_BYTES // max(1, frame_work))
            for f0 in range(0, cnt, batch_n):
                f1 = min(cnt, f0 + batch_n)
                rgb_f = _prepare_rgb_float(chunk[f0:f1, :, :, :3], target_device="cpu")
                if pad_h:
                    rgb_f = torch.cat((rgb_f, rgb_f[:, -1:, :, :]), dim=1)
                if pad_w:
                    rgb_f = torch.cat((rgb_f, rgb_f[:, :, -1:, :]), dim=2)
                y_u8, u_u8, v_u8 = _rgb_float_to_bt709_yuv_planes(rgb_f)
                n_b = f1 - f0
                out_slot[f0:f1, :y_bytes].copy_(y_u8.reshape(n_b, y_bytes))
                if pix_fmt == "nv12":
                    out_slot[f0:f1, y_bytes:].copy_(
                        torch.stack((u_u8, v_u8), dim=-1).reshape(n_b, 2 * uv_plane_bytes)
                    )
                else:
                    out_slot[f0:f1, y_bytes : y_bytes + uv_plane_bytes].copy_(u_u8.reshape(n_b, uv_plane_bytes))
                    out_slot[f0:f1, y_bytes + uv_plane_bytes :].copy_(v_u8.reshape(n_b, uv_plane_bytes))
            return

        for fi in range(cnt):
            y_out = out_slot[fi, :y_bytes].view(enc_h, enc_w)
            if pix_fmt == "nv12":
                uv_out = out_slot[fi, y_bytes:].view(enc_h // 2, enc_w)
            else:
                u_out = out_slot[fi, y_bytes : y_bytes + uv_plane_bytes].view(enc_h // 2, enc_w // 2)
                v_out = out_slot[fi, y_bytes + uv_plane_bytes :].view(enc_h // 2, enc_w // 2)

            for y0 in range(0, enc_h, strip_h):
                y1 = min(enc_h, y0 + strip_h)
                if y1 <= src_h:
                    sub = chunk[fi : fi + 1, y0:y1, :, :3]
                    rgb_f = _prepare_rgb_float(sub, target_device="cpu")
                else:
                    sub = chunk[fi : fi + 1, y0:src_h, :, :3]
                    rgb_f = _prepare_rgb_float(sub, target_device="cpu")
                    rgb_f = torch.cat((rgb_f, rgb_f[:, -1:, :, :]), dim=1)
                if pad_w:
                    rgb_f = torch.cat((rgb_f, rgb_f[:, :, -1:, :]), dim=2)
                y_s, u_s, v_s = _rgb_float_to_bt709_yuv_planes(rgb_f)
                y_out[y0:y1].copy_(y_s[0])
                cy0, cy1 = y0 // 2, y1 // 2
                if pix_fmt == "nv12":
                    uv_out[cy0:cy1].copy_(torch.stack((u_s[0], v_s[0]), dim=-1).reshape(cy1 - cy0, enc_w))
                else:
                    u_out[cy0:cy1].copy_(u_s[0])
                    v_out[cy0:cy1].copy_(v_s[0])


def _get_effective_host_ram_bytes() -> int | None:
    try:
        from ..introspection.telemetry import _read_host_ram_readonly  # noqa: PLC0415

        info = _read_host_ram_readonly()
        val = info.get("effective_available_bytes") if isinstance(info, dict) else None
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    except Exception:  # noqa: BLE001
        pass
    return None


def _plan_yuv_conversion(
    images: Any,
    *,
    enc_w: int,
    enc_h: int,
    num_frames: int,
    gpu_index: int | None,
) -> tuple[bool, int, bool]:
    """Dual-budget (Host-RAM + VRAM) planner returning `(use_gpu, chunk_frames, nvenc_vram_ok)`."""
    import torch  # noqa: PLC0415

    yuv_frame_bytes = (int(enc_h) * int(enc_w) * 3) // 2
    eff_host_ram = _get_effective_host_ram_bytes()
    if eff_host_ram is not None:
        slot_cap = min(
            _CPU_YUV_SLOT_BUDGET_BYTES,
            max(yuv_frame_bytes, int(eff_host_ram * _HOST_RAM_SLOT_BUDGET_FRAC)),
        )
    else:
        slot_cap = max(yuv_frame_bytes, _CPU_YUV_SLOT_BUDGET_BYTES)
    ram_capped_chunk = min(_FRAME_CHUNK_SIZE, max(1, int(num_frames)), max(1, slot_cap // max(1, yuv_frame_bytes)))

    if gpu_index is None or _cuda_masked_by_env():
        return False, ram_capped_chunk, False

    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not callable(getattr(cuda, "is_available", None)) or not cuda.is_available():
            return False, ram_capped_chunk, False
        free_vram, _total_vram = cuda.mem_get_info(max(0, int(gpu_index)))
        free_vram_i = int(free_vram)
    except Exception:  # noqa: BLE001
        return False, ram_capped_chunk, False

    nvenc_reserve = int(enc_h) * int(enc_w) * _NVENC_VRAM_RESERVE_BPP
    nvenc_vram_ok = free_vram_i > nvenc_reserve
    img_dev = getattr(images, "device", None)
    if getattr(img_dev, "type", "cpu") == "cuda":
        h2d_bpp = 0
    else:
        h2d_bpp = int(images.shape[-1]) * int(images.element_size())
    bpf = (h2d_bpp + _GPU_YUV_WORK_BPP) * int(enc_h) * int(enc_w)
    gpu_budget = max(0, int((free_vram_i - nvenc_reserve) * _GPU_YUV_VRAM_BUDGET_FRAC))
    gpu_fit = gpu_budget // max(1, bpf)

    eff_chunk = min(gpu_fit, ram_capped_chunk)
    if eff_chunk < min(int(num_frames), 2):
        return False, ram_capped_chunk, nvenc_vram_ok
    return True, eff_chunk, nvenc_vram_ok


def _update_video_plane(
    plane: Any,
    tensor_2d: Any,
    stride_cache: dict[tuple[int, int, int, int], Any] | None = None,
) -> None:
    """Copy a 2D uint8 plane into a PyAV VideoPlane with zero-padded stride reuse and bounds checks."""
    import torch  # noqa: PLC0415

    h_p, w_p = int(tensor_2d.shape[0]), int(tensor_2d.shape[1])
    stride = int(plane.line_size)
    buf_size = int(plane.buffer_size)
    if stride < w_p:
        raise ValueError(
            f"QuantFuncSaveVideo: video plane line_size ({stride}) < plane width ({w_p})"
        )
    src = tensor_2d.detach().to(device="cpu").contiguous()
    if stride == w_p and buf_size == h_p * w_p:
        raw = _tensor_to_buffer_readonly(src)
        try:
            plane.update(raw)
        finally:
            raw.release()
        return

    rows = max(h_p, (buf_size + stride - 1) // max(1, stride))
    key = (rows, stride, h_p, w_p)
    padded = stride_cache.get(key) if stride_cache is not None else None
    if padded is None:
        padded = torch.zeros((rows, stride), dtype=torch.uint8)
        if stride_cache is not None:
            stride_cache[key] = padded
    padded[:h_p, :w_p].copy_(src)
    raw = _tensor_to_buffer_readonly(padded)
    try:
        if len(raw) == buf_size:
            plane.update(raw)
        else:
            sub = raw[:buf_size]
            try:
                plane.update(sub)
            finally:
                sub.release()
    finally:
        raw.release()


def _build_ffmpeg_command(
    ffmpeg_exe: str,
    *,
    width: int,
    height: int,
    fps: float,
    codec: str,
    crf: int,
    preset: str,
    wav_path: str | None,
    meta_path: str | None,
    cli_meta: dict[str, str] | None = None,
    gpu_index: int | None = None,
    input_pix_fmt: str = "rgb24",
    audio_sample_rate: int | None = None,
    audio_channels: int = 0,
    out_path: str,
) -> list[str]:
    if input_pix_fmt not in ("rgb24", "nv12", "yuv420p"):
        raise ValueError(f"QuantFuncSaveVideo: unsupported input_pix_fmt {input_pix_fmt!r}")
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        input_pix_fmt,
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
    ]
    next_idx = 1
    audio_idx: int | None = None
    meta_idx: int | None = None
    if wav_path is not None:
        cmd.extend(["-i", _ffmpeg_safe_path(wav_path)])
        audio_idx = next_idx
        next_idx += 1
    if meta_path is not None:
        cmd.extend(["-f", "ffmetadata", "-i", _ffmpeg_safe_path(meta_path)])
        meta_idx = next_idx
        next_idx += 1

    cmd.extend(["-map", "0:v:0"])
    if audio_idx is not None:
        cmd.extend(["-map", f"{audio_idx}:a:0"])
    if meta_idx is not None:
        cmd.extend(["-map_metadata", str(meta_idx)])
    has_meta = bool(meta_idx is not None or cli_meta)
    if cli_meta:
        for key, value in cli_meta.items():
            cmd.extend(["-metadata", f"{key}={value}"])

    if codec == "nvenc":
        eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
        cmd.extend([
            "-c:v", "h264_nvenc",
            "-gpu", str(eff_gpu),
            "-preset", "p5",
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
        ])
    else:
        cmd.extend([
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-threads", "0",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
        ])

    movflags = "+faststart+use_metadata_tags" if has_meta else "+faststart"
    cmd.extend([
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        "-movflags", movflags,
    ])
    if audio_idx is not None:
        cmd.extend(["-c:a", "aac", "-b:a", _AUDIO_BITRATE_ARG])
        if audio_sample_rate is not None:
            cmd.extend(["-ar", str(_select_aac_sample_rate(int(audio_sample_rate)))])
        if int(audio_channels) > 2:
            cmd.extend(["-ac", "2"])
    cmd.append(_ffmpeg_safe_path(out_path))
    return cmd


def _reap_process(proc: subprocess.Popen[bytes]) -> None:
    try:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=_PROCESS_WAIT_KILL_TIMEOUT_SEC)
    except Exception:  # noqa: BLE001
        pass


def _drain_pipe_bounded(pipe: Any, out_buf: bytearray, max_bytes: int = _STDERR_MAX_CAPTURE_BYTES) -> None:
    if pipe is None:
        return
    try:
        while True:
            chunk = pipe.read(_STDERR_READ_CHUNK_BYTES)
            if not chunk:
                break
            if len(out_buf) < max_bytes:
                take = min(len(chunk), max_bytes - len(out_buf))
                out_buf.extend(chunk[:take])
    except Exception:  # noqa: BLE001
        pass


def _drain_queue_nowait(q: queue.Queue[Any]) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


def _run_async_yuv_pipeline(
    images: Any,
    consumer_fn: Any,
    *,
    width: int,
    height: int,
    pad_h: int,
    pad_w: int,
    pix_fmt: str,
    use_gpu: bool,
    chunk_frames: int,
    gpu_index: int | None,
    timeout_sec: float | None = None,
    on_start: Any = None,
    on_finish: Any = None,
    on_cleanup: Any = None,
    on_timeout_or_error: Any = None,
    timed_out_ev: threading.Event | None = None,
    consumer_alive_out: list[bool] | None = None,
    thread_name: str = "qf-yuv-writer",
    allow_sync_single_chunk: bool = True,
    swallow_broken_pipe: bool = True,
) -> bool:
    """Shared BT.709 YUV conversion & 2-slot async producer-consumer pipeline for FFmpeg and PyAV."""
    import torch  # noqa: PLC0415

    num_frames = int(images.shape[0])
    eff_chunk = max(1, min(int(chunk_frames), num_frames))
    yuv_frame_bytes = (int(height) * int(width) * 3) // 2
    cuda_dev = torch.device("cuda", max(0, int(gpu_index or 0))) if use_gpu else None

    # Direct single-chunk synchronous mode (avoids thread/pinned-memory overhead when num_frames <= eff_chunk
    # and no timeout deadline requires async watchdog supervision).
    if allow_sync_single_chunk and num_frames <= eff_chunk and timeout_sec is None:
        slot_cpu = torch.empty((num_frames, yuv_frame_bytes), dtype=torch.uint8, device="cpu")
        pipe_broken_sync = False
        try:
            if on_start is not None:
                on_start()
            used_cpu_fb = not use_gpu
            if use_gpu and cuda_dev is not None:
                try:
                    with torch.no_grad():
                        yuv_gpu = _tensor_chunk_to_bt709_yuv(
                            images, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device=cuda_dev
                        )
                    slot_cpu.copy_(yuv_gpu.to(device="cpu"))
                    del yuv_gpu
                except Exception as exc:  # noqa: BLE001
                    if not _is_cuda_oom_error(exc):
                        raise
                    _log.warning(
                        "[qf_save_video] CUDA OOM during GPU %s conversion; continuing with CPU strips: %s",
                        pix_fmt,
                        exc,
                    )
                    used_cpu_fb = True
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
            if used_cpu_fb:
                _convert_chunk_to_yuv_cpu_into(
                    images, slot_cpu, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt
                )
            try:
                consumer_fn(slot_cpu, num_frames)
            except BrokenPipeError:
                if not swallow_broken_pipe:
                    raise
                pipe_broken_sync = True
            if not pipe_broken_sync and on_finish is not None:
                on_finish()
        except BaseException:
            if on_timeout_or_error is not None:
                on_timeout_or_error()
            raise
        finally:
            if on_cleanup is not None:
                on_cleanup()
        return pipe_broken_sync

    use_pinned = False
    copy_stream = None
    if use_gpu and cuda_dev is not None:
        try:
            slot_tensors = [
                torch.empty((eff_chunk, yuv_frame_bytes), dtype=torch.uint8, device="cpu", pin_memory=True)
                for _ in range(_NV12_QUEUE_MAX)
            ]
            if torch.cuda.is_available() and callable(getattr(torch.cuda, "Stream", None)):
                copy_stream = torch.cuda.Stream(device=cuda_dev)
                use_pinned = True
        except Exception:  # noqa: BLE001
            slot_tensors = [
                torch.empty((eff_chunk, yuv_frame_bytes), dtype=torch.uint8, device="cpu")
                for _ in range(_NV12_QUEUE_MAX)
            ]
            copy_stream = None
    else:
        slot_tensors = [
            torch.empty((eff_chunk, yuv_frame_bytes), dtype=torch.uint8, device="cpu")
            for _ in range(_NV12_QUEUE_MAX)
        ]

    filled_q: queue.Queue[Any] = queue.Queue(maxsize=_NV12_QUEUE_MAX)
    free_q: queue.Queue[int] = queue.Queue(maxsize=_NV12_QUEUE_MAX)
    for idx in range(_NV12_QUEUE_MAX):
        free_q.put(idx)
    stop_event = threading.Event()
    started_event = threading.Event()
    pipe_broken = [False]
    consumer_err: list[BaseException] = []

    def _consumer_loop() -> None:
        try:
            if on_start is not None:
                on_start()
            started_event.set()
            while True:
                try:
                    item = filled_q.get(timeout=_WRITER_POLL_TIMEOUT_SEC)
                except queue.Empty:
                    if stop_event.is_set():
                        return
                    continue
                if item is None:
                    if not stop_event.is_set() and on_finish is not None:
                        on_finish()
                    return
                slot_idx, cnt, d2h_event = item
                try:
                    if stop_event.is_set():
                        return
                    if d2h_event is not None:
                        d2h_event.synchronize()
                    consumer_fn(slot_tensors[slot_idx][:cnt], cnt)
                except BrokenPipeError as exc:
                    if swallow_broken_pipe:
                        pipe_broken[0] = True
                    else:
                        consumer_err.append(exc)
                    stop_event.set()
                    _drain_queue_nowait(filled_q)
                    return
                except BaseException as exc:  # noqa: BLE001
                    consumer_err.append(exc)
                    stop_event.set()
                    _drain_queue_nowait(filled_q)
                    return
                finally:
                    try:
                        free_q.put_nowait(slot_idx)
                    except queue.Full:
                        pass
        except BrokenPipeError as exc:
            if swallow_broken_pipe:
                pipe_broken[0] = True
            else:
                consumer_err.append(exc)
            stop_event.set()
            _drain_queue_nowait(filled_q)
        except BaseException as exc:  # noqa: BLE001
            consumer_err.append(exc)
            stop_event.set()
            _drain_queue_nowait(filled_q)
        finally:
            started_event.set()
            if on_cleanup is not None:
                try:
                    on_cleanup()
                except BaseException as exc:  # noqa: BLE001
                    if not consumer_err:
                        consumer_err.append(exc)

    consumer_thread = threading.Thread(target=_consumer_loop, name=thread_name, daemon=True)
    consumer_thread.start()

    cpu_fallback = not use_gpu
    had_producer_exc = False
    flush_timed_out = False
    abort_called = [False]

    def _call_abort_once() -> None:
        if not abort_called[0] and on_timeout_or_error is not None:
            abort_called[0] = True
            on_timeout_or_error()

    eff_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else max(_ENCODE_MIN_TIMEOUT_SEC, float(num_frames) * _ENCODE_TIMEOUT_PER_FRAME_SEC)
    )
    deadline = time.monotonic() + eff_timeout
    try:
        if on_start is not None:
            while not started_event.is_set() and consumer_thread.is_alive():
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                started_event.wait(timeout=_WRITER_POLL_TIMEOUT_SEC)

        for start in range(0, num_frames, eff_chunk):
            if stop_event.is_set() or not consumer_thread.is_alive():
                break
            slot_idx = None
            while slot_idx is None:
                if stop_event.is_set() or not consumer_thread.is_alive():
                    break
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                try:
                    slot_idx = free_q.get(timeout=_WRITER_POLL_TIMEOUT_SEC)
                except queue.Empty:
                    continue
            if slot_idx is None:
                break

            chunk = images[start : start + eff_chunk]
            cnt = int(chunk.shape[0])
            d2h_ev = None
            if not cpu_fallback and cuda_dev is not None:
                try:
                    with torch.no_grad():
                        yuv_gpu = _tensor_chunk_to_bt709_yuv(
                            chunk, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device=cuda_dev
                        )
                    if use_pinned and copy_stream is not None and getattr(yuv_gpu.device, "type", "cpu") == "cuda":
                        cur_ev = torch.cuda.Event()
                        cur_ev.record(torch.cuda.current_stream(device=cuda_dev))
                        with torch.cuda.stream(copy_stream):
                            copy_stream.wait_event(cur_ev)
                            if callable(getattr(yuv_gpu, "record_stream", None)):
                                yuv_gpu.record_stream(copy_stream)
                            slot_tensors[slot_idx][:cnt].copy_(yuv_gpu, non_blocking=True)
                            d2h_ev = torch.cuda.Event()
                            d2h_ev.record(copy_stream)
                    else:
                        slot_tensors[slot_idx][:cnt].copy_(yuv_gpu.to(device="cpu"))
                    del yuv_gpu
                except Exception as exc:  # noqa: BLE001
                    if not _is_cuda_oom_error(exc):
                        raise
                    _log.warning(
                        "[qf_save_video] CUDA OOM during GPU %s conversion; continuing with CPU strips: %s",
                        pix_fmt,
                        exc,
                    )
                    cpu_fallback = True
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
            if cpu_fallback:
                _convert_chunk_to_yuv_cpu_into(
                    chunk, slot_tensors[slot_idx][:cnt], pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt
                )
                d2h_ev = None

            enqueued = False
            while not enqueued:
                if stop_event.is_set() or not consumer_thread.is_alive():
                    break
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                try:
                    filled_q.put((slot_idx, cnt, d2h_ev), timeout=_WRITER_POLL_TIMEOUT_SEC)
                    enqueued = True
                except queue.Full:
                    continue
            if not enqueued:
                break
    except BaseException:
        had_producer_exc = True
        stop_event.set()
        _drain_queue_nowait(filled_q)
        raise
    finally:
        # Normal completion MUST NEVER drain queued frames; wait for consumer before posting None.
        if had_producer_exc or stop_event.is_set():
            stop_event.set()
            _drain_queue_nowait(filled_q)
            while consumer_thread.is_alive():
                try:
                    filled_q.put_nowait(None)
                    break
                except queue.Full:
                    _drain_queue_nowait(filled_q)
            if not flush_timed_out:
                consumer_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
        else:
            sentinel_sent = False
            while not sentinel_sent and consumer_thread.is_alive() and not stop_event.is_set():
                if (timed_out_ev is not None and timed_out_ev.is_set()) or time.monotonic() >= deadline:
                    flush_timed_out = True
                    stop_event.set()
                    break
                try:
                    filled_q.put(None, timeout=_WRITER_POLL_TIMEOUT_SEC)
                    sentinel_sent = True
                except queue.Full:
                    continue
            if not flush_timed_out and not stop_event.is_set():
                join_timeout = (
                    max(0.0, deadline - time.monotonic())
                    if timeout_sec is not None
                    else max(_WRITER_JOIN_TIMEOUT_SEC, deadline - time.monotonic())
                )
                consumer_thread.join(timeout=join_timeout)
                if consumer_thread.is_alive():
                    flush_timed_out = True
                    stop_event.set()
            elif not flush_timed_out:
                consumer_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)

        if consumer_thread.is_alive() or flush_timed_out or had_producer_exc:
            _call_abort_once()
            _drain_queue_nowait(filled_q)
            if consumer_thread.is_alive():
                consumer_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)

        if copy_stream is not None:
            try:
                copy_stream.synchronize()
            except Exception:  # noqa: BLE001
                pass

        if consumer_thread.is_alive():
            if consumer_alive_out is not None:
                consumer_alive_out[0] = True
            if not had_producer_exc:
                raise RuntimeError("QuantFuncSaveVideo: async encoder thread timed out and did not exit cleanly")
        if (flush_timed_out or (timed_out_ev is not None and timed_out_ev.is_set())) and not had_producer_exc:
            raise RuntimeError("QuantFuncSaveVideo: async encoder timed out flushing queued frames")

    if consumer_err:
        raise consumer_err[0]
    return pipe_broken[0]


def _encode_with_ffmpeg(
    ffmpeg_exe: str,
    images: Any,
    *,
    width: int,
    height: int,
    pad_h: int,
    pad_w: int,
    fps: float,
    codec: str,
    crf: int,
    preset: str,
    wav_path: str | None,
    meta_path: str | None,
    cli_meta: dict[str, str] | None = None,
    gpu_index: int | None = None,
    use_gpu: bool | None = None,
    chunk_frames: int | None = None,
    audio_sample_rate: int | None = None,
    audio_channels: int = 0,
    out_path: str,
) -> None:
    num_frames = int(images.shape[0])
    timeout_sec = max(_ENCODE_MIN_TIMEOUT_SEC, float(num_frames) * _ENCODE_TIMEOUT_PER_FRAME_SEC)
    if use_gpu is None or chunk_frames is None:
        plan_gpu, plan_chunk, _nv_ok = _plan_yuv_conversion(
            images, enc_w=width, enc_h=height, num_frames=num_frames, gpu_index=gpu_index
        )
        eff_use_gpu = plan_gpu if use_gpu is None else bool(use_gpu)
        eff_chunk = plan_chunk if chunk_frames is None else int(chunk_frames)
    else:
        eff_use_gpu = bool(use_gpu)
        eff_chunk = int(chunk_frames)

    input_pix_fmt = "nv12" if codec == "nvenc" else "yuv420p"
    cmd = _build_ffmpeg_command(
        ffmpeg_exe,
        width=width,
        height=height,
        fps=fps,
        codec=codec,
        crf=crf,
        preset=preset,
        wav_path=wav_path,
        meta_path=meta_path,
        cli_meta=cli_meta,
        gpu_index=gpu_index,
        input_pix_fmt=input_pix_fmt,
        audio_sample_rate=audio_sample_rate,
        audio_channels=audio_channels,
        out_path=out_path,
    )
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        shell=False,
    )
    stderr_buf = bytearray()
    stderr_thread = threading.Thread(
        target=_drain_pipe_bounded,
        args=(proc.stderr, stderr_buf),
        name="qf-ffmpeg-stderr",
        daemon=True,
    )
    stderr_thread.start()
    deadline = time.monotonic() + timeout_sec
    timed_out_ev = threading.Event()

    def _on_encode_deadline() -> None:
        timed_out_ev.set()
        _reap_process(proc)

    watchdog = threading.Timer(timeout_sec, _on_encode_deadline)
    watchdog.daemon = True
    watchdog.start()

    stdin_closed_flag = [False]

    def _abort_ffmpeg_pipes() -> None:
        _reap_process(proc)
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        stdin_closed_flag[0] = True
        stderr_thread.join(timeout=min(_WRITER_JOIN_TIMEOUT_SEC, 0.75))
        if not stderr_thread.is_alive() and proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:  # noqa: BLE001
                pass

    def _write_slot_to_stdin(slot_cpu: Any, cnt: int) -> None:
        assert proc.stdin is not None
        for i in range(cnt):
            mv = _tensor_to_buffer_readonly(slot_cpu[i])
            try:
                proc.stdin.write(mv)
            finally:
                mv.release()

    pipe_broken = False
    try:
        if proc.stdin is None:
            _reap_process(proc)
            raise RuntimeError(f"QuantFuncSaveVideo: ffmpeg ({codec}) stdin pipe unavailable")
        try:
            pipe_broken = _run_async_yuv_pipeline(
                images,
                _write_slot_to_stdin,
                width=width,
                height=height,
                pad_h=pad_h,
                pad_w=pad_w,
                pix_fmt=input_pix_fmt,
                use_gpu=eff_use_gpu,
                chunk_frames=eff_chunk,
                gpu_index=gpu_index,
                timeout_sec=max(0.0, deadline - time.monotonic()),
                on_timeout_or_error=_abort_ffmpeg_pipes,
                timed_out_ev=timed_out_ev,
                thread_name="qf-ffmpeg-yuv-writer",
                allow_sync_single_chunk=True,
            )
        except OSError:
            if timed_out_ev.is_set() or time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd, timeout_sec) from None
            pipe_broken = True
        except RuntimeError as rt_exc:
            if timed_out_ev.is_set() or _is_timeout_error(rt_exc):
                raise subprocess.TimeoutExpired(cmd, timeout_sec) from rt_exc
            raise

        if timed_out_ev.is_set() or time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(cmd, timeout_sec)
        if not stdin_closed_flag[0]:
            try:
                proc.stdin.close()
                stdin_closed_flag[0] = True
            except (BrokenPipeError, OSError):
                stdin_closed_flag[0] = True
                if timed_out_ev.is_set() or time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, timeout_sec) from None
                pipe_broken = True
        if timed_out_ev.is_set():
            raise subprocess.TimeoutExpired(cmd, timeout_sec)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise subprocess.TimeoutExpired(cmd, timeout_sec)
        rc = proc.wait(timeout=remaining)
        if timed_out_ev.is_set():
            raise subprocess.TimeoutExpired(cmd, timeout_sec)
    except subprocess.TimeoutExpired as exc:
        _reap_process(proc)
        stderr_thread.join(timeout=min(_WRITER_JOIN_TIMEOUT_SEC, 0.75))
        stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace")[-_STDERR_TAIL_MAX_CHARS:]
        raise RuntimeError(
            f"QuantFuncSaveVideo: ffmpeg ({codec}) timed out after {timeout_sec:.1f}s: {stderr_text}"
        ) from exc
    except BaseException:
        _reap_process(proc)
        stderr_thread.join(timeout=min(_WRITER_JOIN_TIMEOUT_SEC, 0.75))
        raise
    finally:
        watchdog.cancel()
        if proc.stdin is not None and not stdin_closed_flag[0]:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        if proc.stderr is not None and not stderr_thread.is_alive():
            try:
                proc.stderr.close()
            except Exception:  # noqa: BLE001
                pass

    stderr_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
    if stderr_thread.is_alive():
        _reap_process(proc)
        stderr_thread.join(timeout=_WRITER_JOIN_TIMEOUT_SEC)
    stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace")[-_STDERR_TAIL_MAX_CHARS:]
    if rc != 0 or pipe_broken:
        raise RuntimeError(
            f"QuantFuncSaveVideo: ffmpeg ({codec}) failed (rc={rc}): {stderr_text.strip() or 'broken pipe'}"
        )


def _trim_audio_to_video_duration(
    audio_pair: tuple[Any, int] | None,
    *,
    num_frames: int,
    fps: float,
) -> tuple[Any, int] | None:
    """Trim audio strictly longer than video duration before PyAV/FFmpeg muxing."""
    if audio_pair is None:
        return None
    wav_cs, sample_rate = audio_pair
    sr_i = int(sample_rate)
    if num_frames <= 0 or fps <= 0.0 or sr_i <= 0:
        return wav_cs, sr_i
    fps_frac = Fraction(fps).limit_denominator(_FPS_DENOM_LIMIT)
    max_samples = max(1, int(math.ceil((Fraction(int(num_frames), 1) / fps_frac) * sr_i)))
    if int(wav_cs.shape[1]) > max_samples:
        wav_cs = wav_cs[:, :max_samples].contiguous()
    return wav_cs, sr_i


def _pyav_audio_layout(channels: int) -> str:
    layout = _PYAV_CHANNEL_LAYOUTS.get(channels)
    if layout is None:
        raise ValueError(f"QuantFuncSaveVideo: unsupported audio channel count {channels} for PyAV AAC")
    return layout


def _mux_pyav_audio_zero_numpy(
    av: Any,
    container: Any,
    astream: Any,
    wav_cs: Any,
    sample_rate: int,
    *,
    in_layout: str,
    out_layout: str,
    target_sr: int,
) -> None:
    """Mux float32 `[C, S]` audio into PyAV AAC stream without NumPy (supports 1..8ch & resampling)."""
    channels, total_samples = int(wav_cs.shape[0]), int(wav_cs.shape[1])
    frame_size = int(getattr(astream.codec_context, "frame_size", 0) or 1024)
    needs_resample = int(sample_rate) != int(target_sr) or channels > 2
    resampler = (
        av.AudioResampler(format="fltp", layout=out_layout, rate=int(target_sr))
        if needs_resample
        else None
    )
    in_tb = Fraction(1, int(sample_rate))
    out_tb = Fraction(1, int(target_sr))
    out_pts = 0

    for off in range(0, total_samples, frame_size):
        clen = min(frame_size, total_samples - off)
        if channels > 2:
            aframe = av.AudioFrame(format="flt", layout=in_layout, samples=clen)
            inter = wav_cs[:, off : off + clen].transpose(0, 1).contiguous()
            mv = _tensor_to_buffer_readonly(inter)
            try:
                pl = aframe.planes[0]
                if len(mv) == pl.buffer_size:
                    pl.update(mv)
                else:
                    sub = mv[: pl.buffer_size]
                    try:
                        pl.update(sub)
                    finally:
                        sub.release()
            finally:
                mv.release()
        else:
            aframe = av.AudioFrame(format="fltp", layout=in_layout, samples=clen)
            for ci in range(channels):
                ch_slice = wav_cs[ci, off : off + clen].contiguous()
                mv = _tensor_to_buffer_readonly(ch_slice)
                try:
                    pl = aframe.planes[ci]
                    if len(mv) == pl.buffer_size:
                        pl.update(mv)
                    else:
                        sub = mv[: pl.buffer_size]
                        try:
                            pl.update(sub)
                        finally:
                            sub.release()
                finally:
                    mv.release()
        aframe.sample_rate = int(sample_rate)
        aframe.time_base = in_tb
        aframe.pts = off

        out_frames = list(resampler.resample(aframe)) if resampler is not None else [aframe]
        for rf in out_frames:
            rf.pts = out_pts
            rf.time_base = out_tb
            out_pts += int(rf.samples)
            for packet in astream.encode(rf):
                container.mux(packet)

    if resampler is not None:
        for rf in resampler.resample(None):
            rf.pts = out_pts
            rf.time_base = out_tb
            out_pts += int(rf.samples)
            for packet in astream.encode(rf):
                container.mux(packet)

    for packet in astream.encode(None):
        container.mux(packet)


def _encode_with_pyav(
    images: Any,
    *,
    width: int,
    height: int,
    pad_h: int,
    pad_w: int,
    fps: float,
    crf: int,
    preset: str,
    audio_pair: tuple[Any, int] | None,
    meta: dict[str, str],
    out_path: str,
    codec: str = "libx264",
    gpu_index: int | None = None,
    use_gpu: bool | None = None,
    chunk_frames: int | None = None,
    timeout_sec: float | None = None,
    consumer_alive_out: list[bool] | None = None,
) -> None:
    try:
        import av  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "QuantFuncSaveVideo: neither ffmpeg nor PyAV ('av') is available to encode MP4 video"
        ) from exc

    num_frames = int(images.shape[0])
    audio_pair = _trim_audio_to_video_duration(audio_pair, num_frames=num_frames, fps=fps)
    if use_gpu is None or chunk_frames is None:
        plan_gpu, plan_chunk, _nv_ok = _plan_yuv_conversion(
            images, enc_w=width, enc_h=height, num_frames=num_frames, gpu_index=gpu_index
        )
        eff_use_gpu = plan_gpu if use_gpu is None else bool(use_gpu)
        eff_chunk = plan_chunk if chunk_frames is None else int(chunk_frames)
    else:
        eff_use_gpu = bool(use_gpu)
        eff_chunk = int(chunk_frames)

    pix_fmt = "nv12" if codec == "h264_nvenc" else "yuv420p"
    fps_frac = Fraction(fps).limit_denominator(_FPS_DENOM_LIMIT)
    movflags = "+faststart+use_metadata_tags" if meta else "+faststart"
    y_bytes = int(height) * int(width)
    uv_plane_bytes = (int(height) // 2) * (int(width) // 2)
    eff_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else max(_ENCODE_MIN_TIMEOUT_SEC, float(num_frames) * _ENCODE_TIMEOUT_PER_FRAME_SEC)
    )

    state: dict[str, Any] = {
        "container": None,
        "vstream": None,
        "astream": None,
        "in_layout": None,
        "out_layout": None,
        "target_sr": 0,
        "frame_pts": 0,
        "stride_cache": {},
    }

    def _on_start() -> None:
        container = av.open(out_path, mode="w", format="mp4", options={"movflags": movflags})
        state["container"] = container
        for key, value in meta.items():
            clean_k = str(key).replace("\x00", "")
            clean_v = str(value).replace("\x00", "")
            if clean_k:
                container.metadata[clean_k] = clean_v

        vstream = container.add_stream(codec, rate=fps_frac)
        vstream.width = int(width)
        vstream.height = int(height)
        vstream.pix_fmt = pix_fmt
        ctx = vstream.codec_context
        if codec == "h264_nvenc":
            eff_gpu = _active_cuda_device_index() if gpu_index is None else max(0, int(gpu_index))
            vstream.bit_rate = 0
            vstream.options = {
                "gpu": str(eff_gpu),
                "preset": "p5",
                "rc": "vbr",
                "cq": str(crf),
            }
        else:
            vstream.options = {"crf": str(crf), "preset": preset}
            ctx.thread_type = "AUTO"

        for attr in ("color_primaries", "color_trc", "colorspace", "color_range"):
            if hasattr(ctx, attr):
                try:
                    setattr(ctx, attr, _BT709_COLOR_CODE)
                except Exception:  # noqa: BLE001
                    pass
        ctx.open(True)
        state["vstream"] = vstream

        if audio_pair is not None:
            wav_cs, sample_rate = audio_pair
            channels = int(wav_cs.shape[0])
            in_layout = _pyav_audio_layout(channels)
            out_layout = "mono" if channels == 1 else "stereo"
            target_sr = _select_aac_sample_rate(int(sample_rate))
            astream = container.add_stream("aac", rate=target_sr)
            astream.bit_rate = _AUDIO_BITRATE_BPS
            astream.layout = out_layout
            state["astream"] = astream
            state["in_layout"] = in_layout
            state["out_layout"] = out_layout
            state["target_sr"] = target_sr

    def _consume_chunk(slot_cpu: Any, cnt: int) -> None:
        container = state["container"]
        vstream = state["vstream"]
        stride_cache = state["stride_cache"]
        for i in range(cnt):
            frame_flat = slot_cpu[i]
            vframe = av.VideoFrame(int(width), int(height), pix_fmt)
            if pix_fmt == "nv12":
                _update_video_plane(vframe.planes[0], frame_flat[:y_bytes].view(int(height), int(width)), stride_cache)
                _update_video_plane(
                    vframe.planes[1], frame_flat[y_bytes:].view(int(height) // 2, int(width)), stride_cache
                )
            else:
                _update_video_plane(vframe.planes[0], frame_flat[:y_bytes].view(int(height), int(width)), stride_cache)
                _update_video_plane(
                    vframe.planes[1],
                    frame_flat[y_bytes : y_bytes + uv_plane_bytes].view(int(height) // 2, int(width) // 2),
                    stride_cache,
                )
                _update_video_plane(
                    vframe.planes[2],
                    frame_flat[y_bytes + uv_plane_bytes :].view(int(height) // 2, int(width) // 2),
                    stride_cache,
                )
            vframe.pts = state["frame_pts"]
            state["frame_pts"] += 1
            for packet in vstream.encode(vframe):
                container.mux(packet)

    def _on_finish() -> None:
        container = state["container"]
        vstream = state["vstream"]
        for packet in vstream.encode(None):
            container.mux(packet)
        astream = state["astream"]
        if astream is not None and audio_pair is not None:
            wav_cs, sample_rate = audio_pair
            _mux_pyav_audio_zero_numpy(
                av,
                container,
                astream,
                wav_cs,
                int(sample_rate),
                in_layout=state["in_layout"],
                out_layout=state["out_layout"],
                target_sr=state["target_sr"],
            )

    def _on_cleanup() -> None:
        container = state["container"]
        state["container"] = None
        if container is not None:
            container.close()

    _run_async_yuv_pipeline(
        images,
        _consume_chunk,
        width=width,
        height=height,
        pad_h=pad_h,
        pad_w=pad_w,
        pix_fmt=pix_fmt,
        use_gpu=eff_use_gpu,
        chunk_frames=eff_chunk,
        gpu_index=gpu_index,
        timeout_sec=eff_timeout,
        on_start=_on_start,
        on_finish=_on_finish,
        on_cleanup=_on_cleanup,
        consumer_alive_out=consumer_alive_out,
        thread_name="qf-pyav-yuv-writer",
        allow_sync_single_chunk=(timeout_sec is None),
        swallow_broken_pipe=False,
    )


def _wrap_saved_video(final_path: str) -> Any:
    try:
        from comfy_api.input_impl import VideoFromFile  # noqa: PLC0415

        return VideoFromFile(final_path)
    except Exception:  # noqa: BLE001
        return None


class QuantFuncSaveVideo:
    """Fast chunked MP4 video saver supporting `VIDEO` drop-in replacement or direct `IMAGE` + `AUDIO`."""

    CATEGORY = "QuantFunc/Video"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "save_video"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Saves videos to MP4 using chunked low-memory BT.709 YUV conversion, 4-tier hardware/software "
        "encoding (PyAV h264_nvenc -> FFmpeg h264_nvenc -> PyAV multi-threaded libx264 -> FFmpeg libx264), "
        "and AAC audio muxing."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "video/QuantFunc",
                        "tooltip": "Relative path prefix under ComfyUI's output directory.",
                    },
                ),
                "encoder": (
                    list(VALID_ENCODERS),
                    {
                        "default": "auto",
                        "tooltip": "auto probes h264_nvenc per GPU and falls back to multi-threaded libx264 or PyAV.",
                    },
                ),
                "crf": (
                    "INT",
                    {
                        "default": _DEFAULT_CRF,
                        "min": _MIN_CRF,
                        "max": _MAX_CRF,
                        "step": 1,
                        "tooltip": "Constant quality target (lower means higher quality and larger file).",
                    },
                ),
                "preset": (
                    list(VALID_PRESETS),
                    {
                        "default": "fast",
                        "tooltip": "Speed/compression preset used by libx264 software encoding.",
                    },
                ),
            },
            "optional": {
                "video": (
                    "VIDEO",
                    {
                        "tooltip": "Optional ComfyUI VIDEO input (single-node drop-in replacement for SaveVideo).",
                    },
                ),
                "images": (
                    "IMAGE",
                    {
                        "tooltip": "Optional image batch [T, H, W, C] (FP32/FP16/BF16 in [0,1] or 8-bit [0,255]).",
                    },
                ),
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": "Optional audio track muxed as AAC 192 kbps.",
                    },
                ),
                "fps": (
                    "FLOAT",
                    {
                        "default": _DEFAULT_FPS,
                        "min": _MIN_FPS,
                        "max": _MAX_FPS,
                        "step": 0.01,
                        "tooltip": "Frame rate used when saving directly from IMAGE without a VIDEO wrapper.",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    def save_video(
        self,
        filename_prefix: str = "video/QuantFunc",
        encoder: str = "auto",
        crf: int = _DEFAULT_CRF,
        preset: str = "fast",
        video: Any = None,
        images: Any = None,
        audio: Any = None,
        fps: float = _DEFAULT_FPS,
        prompt: Any = None,
        extra_pnginfo: Any = None,
    ):
        import torch  # noqa: PLC0415

        prefix = _validate_filename_prefix(filename_prefix)
        enc_choice = _validate_choice("encoder", encoder, VALID_ENCODERS)
        crf_val = _validate_crf(crf)
        preset_val = _validate_choice("preset", preset, VALID_PRESETS)

        eff_images = images
        eff_audio = audio
        eff_fps = fps
        if video is not None:
            v_images, v_audio, v_fps = _unpack_video_components(video)
            eff_images = v_images
            if v_audio is not None:
                eff_audio = v_audio
            if v_fps is not None:
                eff_fps = v_fps

        fps_val = _validate_fps(eff_fps)
        if not isinstance(eff_images, torch.Tensor) or eff_images.ndim != 4:
            raise ValueError(
                "QuantFuncSaveVideo: expected 4D IMAGE tensor [T, H, W, C] via 'video' or 'images'"
            )
        num_frames, height, width, channels = (int(d) for d in eff_images.shape)
        if num_frames < 1:
            raise ValueError("QuantFuncSaveVideo: image batch must contain at least 1 frame")
        if height < _MIN_DIM_PX or width < _MIN_DIM_PX:
            raise ValueError(
                f"QuantFuncSaveVideo: frame dimensions must be >= {_MIN_DIM_PX}x{_MIN_DIM_PX}, got {width}x{height}"
            )
        if channels not in (3, 4):
            raise ValueError(f"QuantFuncSaveVideo: expected 3 or 4 channels (RGB/RGBA), got {channels}")
        if not (eff_images.dtype == torch.uint8 or eff_images.is_floating_point()):
            raise ValueError(
                f"QuantFuncSaveVideo: images dtype must be floating-point or 8-bit integer, got {eff_images.dtype}"
            )

        pad_h = height & 1
        pad_w = width & 1
        enc_h = height + pad_h
        enc_w = width + pad_w
        if pad_h or pad_w:
            _log.warning(
                "[qf_save_video] odd frame size %dx%d replicate-padded to even %dx%d for yuv420p",
                width,
                height,
                enc_w,
                enc_h,
            )

        audio_pair = _trim_audio_to_video_duration(
            _normalize_audio(eff_audio), num_frames=num_frames, fps=fps_val
        )
        meta = {} if _metadata_disabled() else _build_metadata_dict(prompt, extra_pnginfo)
        full_output_folder, out_filename, subfolder, _output_dir = _resolve_output_target(prefix, enc_w, enc_h)
        os.makedirs(full_output_folder, exist_ok=True)
        final_path = os.path.join(full_output_folder, out_filename)

        gpu_index = _resolve_gpu_index(eff_images)
        use_gpu, chunk_frames, nvenc_vram_ok = _plan_yuv_conversion(
            eff_images, enc_w=enc_w, enc_h=enc_h, num_frames=num_frames, gpu_index=gpu_index
        )
        nvenc_dim_ok = enc_w <= _NVENC_MAX_DIM_PX and enc_h <= _NVENC_MAX_DIM_PX

        tmp_path: str | None = None
        consumer_alive = [False]
        try:
            with tempfile.NamedTemporaryFile(
                dir=full_output_folder,
                prefix=f".{Path(out_filename).stem}.",
                suffix=".tmp.mp4",
                delete=False,
            ) as tmp_fh:
                tmp_path = tmp_fh.name

            with tempfile.TemporaryDirectory(prefix="qf_save_video_") as stage_dir:
                stage_state: dict[str, Any] = {
                    "ready": False,
                    "wav_path": None,
                    "meta_path": None,
                    "cli_meta": {},
                }

                def _ensure_ffmpeg_stage() -> tuple[str | None, str | None, dict[str, str]]:
                    if not stage_state["ready"]:
                        if audio_pair is not None:
                            wp = os.path.join(stage_dir, "audio.wav")
                            _write_temp_wav(audio_pair[0], audio_pair[1], wp)
                            stage_state["wav_path"] = wp
                        if meta:
                            cli_m, file_m = _split_ffmpeg_metadata(meta)
                            stage_state["cli_meta"] = cli_m
                            if file_m:
                                mp = os.path.join(stage_dir, "ffmetadata.txt")
                                _write_ffmetadata(file_m, mp)
                                stage_state["meta_path"] = mp
                        stage_state["ready"] = True
                    return stage_state["wav_path"], stage_state["meta_path"], stage_state["cli_meta"]

                def _run_pyav(pyav_codec: str) -> None:
                    assert tmp_path is not None
                    _encode_with_pyav(
                        eff_images,
                        width=enc_w,
                        height=enc_h,
                        pad_h=pad_h,
                        pad_w=pad_w,
                        fps=fps_val,
                        crf=crf_val,
                        preset=preset_val,
                        audio_pair=audio_pair,
                        meta=meta,
                        out_path=tmp_path,
                        codec=pyav_codec,
                        gpu_index=gpu_index,
                        use_gpu=use_gpu,
                        chunk_frames=chunk_frames,
                        consumer_alive_out=consumer_alive,
                    )

                def _run_ff(ffmpeg_exe: str, ff_codec: str) -> None:
                    assert tmp_path is not None
                    wav_p, meta_p, cli_m = _ensure_ffmpeg_stage()
                    aud_sr = audio_pair[1] if audio_pair is not None else None
                    aud_ch = int(audio_pair[0].shape[0]) if audio_pair is not None else 0
                    _encode_with_ffmpeg(
                        ffmpeg_exe,
                        eff_images,
                        width=enc_w,
                        height=enc_h,
                        pad_h=pad_h,
                        pad_w=pad_w,
                        fps=fps_val,
                        codec=ff_codec,
                        crf=crf_val,
                        preset=preset_val,
                        wav_path=wav_p,
                        meta_path=meta_p,
                        cli_meta=cli_m,
                        gpu_index=gpu_index,
                        use_gpu=use_gpu,
                        chunk_frames=chunk_frames,
                        audio_sample_rate=aud_sr,
                        audio_channels=aud_ch,
                        out_path=tmp_path,
                    )

                def _run_software_tiers() -> None:
                    last_err: BaseException | None = None
                    if _pyav_available():
                        try:
                            _run_pyav("libx264")
                            _log.info("[qf_save_video] encoded via pyav:libx264")
                            return
                        except Exception as exc:  # noqa: BLE001
                            if consumer_alive[0] or _is_timeout_error(exc):
                                raise
                            if not _is_pyav_missing_encoder_error(exc, "libx264"):
                                raise
                            _log.warning(
                                "[qf_save_video] PyAV lacks libx264; falling back to FFmpeg candidates: %s",
                                exc,
                            )
                            last_err = exc

                    for exe in _iter_ffmpeg_executables():
                        try:
                            _run_ff(exe, "libx264")
                            _log.info("[qf_save_video] encoded via ffmpeg:libx264 (%s)", exe)
                            return
                        except RuntimeError as exc:
                            if _is_timeout_error(exc):
                                raise
                            if _is_ffmpeg_missing_encoder_error(exc, "libx264"):
                                _log.warning(
                                    "[qf_save_video] ffmpeg candidate %s lacks libx264; trying next: %s",
                                    exe,
                                    exc,
                                )
                                last_err = exc
                                continue
                            raise

                    if last_err is not None:
                        raise last_err
                    raise RuntimeError(
                        "QuantFuncSaveVideo: neither PyAV nor ffmpeg is available to encode MP4 video "
                        "(install imageio-ffmpeg or system ffmpeg)"
                    )

                if enc_choice == "nvenc":
                    encoded = False
                    last_nv_err: BaseException | None = None
                    if _pyav_available() and _probe_pyav_nvenc(gpu_index=gpu_index):
                        try:
                            _run_pyav("h264_nvenc")
                            _log.info("[qf_save_video] encoded via pyav:h264_nvenc")
                            encoded = True
                        except Exception as exc:  # noqa: BLE001
                            if consumer_alive[0] or _is_timeout_error(exc):
                                raise
                            _log.warning(
                                "[qf_save_video] pyav h264_nvenc failed under encoder='nvenc'; trying ffmpeg: %s",
                                exc,
                            )
                            last_nv_err = exc
                    if not encoded:
                        for exe in _iter_ffmpeg_executables():
                            if not _probe_nvenc(exe, gpu_index=gpu_index):
                                continue
                            try:
                                _run_ff(exe, "nvenc")
                                _log.info("[qf_save_video] encoded via ffmpeg:h264_nvenc (%s)", exe)
                                encoded = True
                                break
                            except RuntimeError as exc:
                                if _is_timeout_error(exc):
                                    raise
                                last_nv_err = exc
                                continue
                    if not encoded:
                        if last_nv_err is not None:
                            raise last_nv_err
                        raise RuntimeError(
                            "QuantFuncSaveVideo: encoder='nvenc' requested, but h264_nvenc is unavailable "
                            "on this system; choose 'auto' or 'libx264'"
                        )
                elif enc_choice == "libx264":
                    _run_software_tiers()
                else:
                    # auto: 4-tier waterfall with smart skip to Tier 3 on VRAM/dim/hw/limit errors
                    encoded = False
                    skip_tier2 = False
                    if nvenc_vram_ok and nvenc_dim_ok and not _cuda_masked_by_env():
                        if _pyav_available() and _probe_pyav_nvenc(gpu_index=gpu_index):
                            try:
                                _run_pyav("h264_nvenc")
                                _log.info("[qf_save_video] encoded via pyav:h264_nvenc")
                                encoded = True
                            except Exception as exc:  # noqa: BLE001
                                if consumer_alive[0] or _is_timeout_error(exc):
                                    raise
                                if _is_nvenc_hw_or_limit_error(exc):
                                    _log.warning(
                                        "[qf_save_video] pyav h264_nvenc hit hw/limit under auto; "
                                        "skipping FFmpeg NVENC -> PyAV libx264: %s",
                                        exc,
                                    )
                                    skip_tier2 = True
                                else:
                                    _log.warning(
                                        "[qf_save_video] pyav h264_nvenc failed under auto; trying FFmpeg NVENC: %s",
                                        exc,
                                    )
                        if not encoded and not skip_tier2:
                            for exe in _iter_ffmpeg_executables():
                                if not _probe_nvenc(exe, gpu_index=gpu_index):
                                    continue
                                try:
                                    _run_ff(exe, "nvenc")
                                    _log.info("[qf_save_video] encoded via ffmpeg:h264_nvenc (%s)", exe)
                                    encoded = True
                                    break
                                except RuntimeError as exc:
                                    if _is_timeout_error(exc):
                                        raise
                                    if _is_nvenc_hw_or_limit_error(exc):
                                        _log.warning(
                                            "[qf_save_video] ffmpeg h264_nvenc hit hw/limit under auto; "
                                            "switching to software libx264: %s",
                                            exc,
                                        )
                                        break
                                    _log.warning(
                                        "[qf_save_video] ffmpeg h264_nvenc failed for %s under auto: %s",
                                        exe,
                                        exc,
                                    )
                    if not encoded:
                        _run_software_tiers()

            if consumer_alive[0]:
                tmp_path = None
                raise RuntimeError("QuantFuncSaveVideo: async encoder thread still alive; refusing to publish output")
            if not tmp_path or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) <= 0:
                raise RuntimeError("QuantFuncSaveVideo: encoder produced an empty output file")
            if os.name != "nt":
                try:
                    os.chmod(tmp_path, _default_posix_file_mode())
                except OSError:
                    pass
            os.replace(tmp_path, final_path)
            tmp_path = None
        except BaseException:
            if consumer_alive[0]:
                # Hung thread still holds tmp_path open; do not unlink or reuse it from caller thread.
                tmp_path = None
            raise
        finally:
            if tmp_path is not None and not consumer_alive[0] and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        out_video = video if video is not None else _wrap_saved_video(final_path)
        return {
            "ui": {
                "images": [
                    {
                        "filename": out_filename,
                        "subfolder": subfolder,
                        "type": "output",
                    }
                ],
                "animated": (True,),
            },
            "result": (out_video,),
        }
