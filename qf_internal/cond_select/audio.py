"""Clean-room audio reference condition selection core and audio latent provenance registry.

Module top-level is pure Python stdlib; torch / numpy / optional SDK modules are
imported lazily inside functions. Zero external audio libraries, zero external
media encoder processes, and zero latent fallback.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import math
import struct
import threading
from typing import Any

_log = logging.getLogger(__name__)

LOCAL_NATIVE_AUDIO_ALGO_VERSION = 1
NATIVE_AUDIO_ALGO_VERSION = LOCAL_NATIVE_AUDIO_ALGO_VERSION

DEFAULT_AUDIO_MODE = "threshold"
DEFAULT_AUDIO_TAU_R = 0.65
DEFAULT_AUDIO_MAX_DROP_RATIO = 0.35
MAX_AUDIO_DROP_RATIO = 0.60
AUDIO_TAU_R_MIN = 0.05
AUDIO_TAU_R_MAX = 5.0

DEFAULT_AUDIO_SILENCE_DB_FLOOR = -55.0
DEFAULT_AUDIO_SILENCE_DB_MARGIN = 35.0
MIN_AUDIO_SILENCE_DB_FLOOR = -200.0
DEFAULT_AUDIO_BOUNDARY_PAD = 2
DEFAULT_AUDIO_ANCHOR_STRIDE = 8
DEFAULT_AUDIO_MIN_KEEP_FRAMES = 16
MIN_AUDIO_SELECT_FRAMES = 20

MIN_AUDIO_SAMPLE_RATE = 1000
MAX_AUDIO_CHANNELS = 16

_AUDIO_FFT_WINDOW_SEC = 0.040
_AUDIO_FFT_MIN_SIZE = 256
_AUDIO_FFT_MAX_SIZE = 16384
_AUDIO_NUM_BANDS = 24
_AUDIO_BAND_LOW_HZ = 60.0
_AUDIO_BAND_HIGH_HZ = 12000.0
_AUDIO_BAND_NYQUIST_FRAC = 0.48
_AUDIO_STFT_CHUNK_BUDGET_BYTES = 64 * 1024 * 1024
_AUDIO_STFT_BYTES_PER_SAMPLE = 16
_AUDIO_SCAN_SLICE_BYTES = 32 * 1024 * 1024

_AUDIO_POWER_EPS = 1e-10
_AUDIO_RMS_EPS = 1e-12
_AUDIO_DB_EPS = 1e-7
_AUDIO_QUANTILE_P95 = 0.95
_AUDIO_ONSET_TAU_SCALE = 1.25
_AUDIO_ONSET_SCORE_WEIGHT = 1.5
_AUDIO_ENERGY_SCORE_WEIGHT = 0.25
_AUDIO_PAD_SCORE_BONUS = 0.1
_AUDIO_FLOAT16_BYTES = 2

_AUDIO_CACHE_MAX_ENTRIES = 16
_AUDIO_PROVENANCE_MAX_ENTRIES = 64
_AUDIO_PROVENANCE_MAX_ENTRY_BYTES = 32 * 1024 * 1024
_AUDIO_PROVENANCE_MAX_TOTAL_BYTES = 128 * 1024 * 1024
_AUDIO_FP_MAX_ENTRIES = 16
_AUDIO_FP_MAX_TOTAL_BYTES = 32 * 1024 * 1024
_FP_MAX_NUMEL = 4 * 1024 * 1024
_LTX25_AUDIO_CH = 8
_LTX25_AUDIO_MEL = 16
_LTX25_AUDIO_PACK = _LTX25_AUDIO_CH * _LTX25_AUDIO_MEL
_LTX25_AUDIO_FP_DOMAIN = b"ltx25_aud_v2"

_VALID_AUDIO_MODES = ("threshold", "priority", "hybrid")

_AUDIO_MASK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_AUDIO_CACHE_LOCK = threading.Lock()


def _load_qfcs():
    from . import _facade_ns as mod  # noqa: PLC0415

    return mod


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_gt_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} out of float range: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if strict_gt_min:
            if out <= min_val:
                raise ValueError(f"{name} must be > {min_val}, got {out!r}")
        elif out < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {out!r}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out!r}")
    return 0.0 if out == 0.0 else out


def _resolve_sdk_audio_cond_select():
    """Import QuantFunc Python SDK audio selection modules if present and verify algorithm parity."""
    try:
        import quantfunc.core.cond_select as sdk_sel  # noqa: PLC0415
        import quantfunc.core.cond_select_providers as sdk_providers  # noqa: PLC0415
    except ImportError:
        return None, None
    sdk_ver = getattr(sdk_sel, "NATIVE_AUDIO_ALGO_VERSION", None)
    if sdk_ver is None:
        return None, None
    if sdk_ver != LOCAL_NATIVE_AUDIO_ALGO_VERSION:
        raise RuntimeError(
            f"qf_cond_select_audio: Python SDK NATIVE_AUDIO_ALGO_VERSION={sdk_ver!r} mismatches "
            f"plugin version {LOCAL_NATIVE_AUDIO_ALGO_VERSION}; update ComfyUI-QuantFunc and Quantfunc-Python-SDK together."
        )
    return sdk_sel, sdk_providers


@dataclass(frozen=True)
class AudioSelectConfig:
    """Validated audio reference condition-token selection configuration."""

    enabled: bool = True
    mode: str = DEFAULT_AUDIO_MODE
    tau_r: float = DEFAULT_AUDIO_TAU_R
    max_drop_ratio: float = DEFAULT_AUDIO_MAX_DROP_RATIO
    target_drop_ratio: float | None = None
    silence_db_floor: float = DEFAULT_AUDIO_SILENCE_DB_FLOOR
    silence_db_margin: float = DEFAULT_AUDIO_SILENCE_DB_MARGIN
    boundary_pad: int = DEFAULT_AUDIO_BOUNDARY_PAD
    anchor_stride: int = DEFAULT_AUDIO_ANCHOR_STRIDE
    min_keep_frames: int = DEFAULT_AUDIO_MIN_KEEP_FRAMES

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"AudioSelectConfig.enabled must be bool, got {self.enabled!r}")
        if not isinstance(self.mode, str) or self.mode not in _VALID_AUDIO_MODES:
            raise ValueError(f"AudioSelectConfig.mode must be one of {_VALID_AUDIO_MODES}, got {self.mode!r}")
        object.__setattr__(self, "tau_r", _validate_finite_float(self.tau_r, "audio.tau_r", min_val=0.0))
        object.__setattr__(
            self,
            "max_drop_ratio",
            _validate_finite_float(
                self.max_drop_ratio,
                "audio.max_drop_ratio",
                min_val=0.0,
                max_val=MAX_AUDIO_DROP_RATIO,
            ),
        )
        if self.target_drop_ratio is not None:
            object.__setattr__(
                self,
                "target_drop_ratio",
                _validate_finite_float(
                    self.target_drop_ratio,
                    "audio.target_drop_ratio",
                    min_val=0.0,
                    max_val=MAX_AUDIO_DROP_RATIO,
                ),
            )
        object.__setattr__(
            self,
            "silence_db_floor",
            _validate_finite_float(
                self.silence_db_floor,
                "audio.silence_db_floor",
                min_val=MIN_AUDIO_SILENCE_DB_FLOOR,
                max_val=0.0,
            ),
        )
        object.__setattr__(
            self,
            "silence_db_margin",
            _validate_finite_float(
                self.silence_db_margin,
                "audio.silence_db_margin",
                min_val=0.0,
                strict_gt_min=True,
            ),
        )
        if not _is_strict_int(self.boundary_pad) or self.boundary_pad < 0:
            raise ValueError(f"AudioSelectConfig.boundary_pad must be int >= 0, got {self.boundary_pad!r}")
        if not _is_strict_int(self.anchor_stride) or self.anchor_stride < 1:
            raise ValueError(f"AudioSelectConfig.anchor_stride must be int >= 1, got {self.anchor_stride!r}")
        if not _is_strict_int(self.min_keep_frames) or self.min_keep_frames < 1:
            raise ValueError(f"AudioSelectConfig.min_keep_frames must be int >= 1, got {self.min_keep_frames!r}")


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _compute_n_fft(sample_rate: float) -> int:
    raw = max(_AUDIO_FFT_MIN_SIZE, int(round(_AUDIO_FFT_WINDOW_SEC * float(sample_rate))))
    return min(_AUDIO_FFT_MAX_SIZE, max(_AUDIO_FFT_MIN_SIZE, _next_pow2(raw)))


def _compute_audio_stft_chunk_frames(
    num_channels: int,
    n_fft: int,
    num_frames: int,
    *,
    budget_bytes: int = _AUDIO_STFT_CHUNK_BUDGET_BYTES,
) -> int:
    bytes_per_frame = max(1, int(num_channels) * int(n_fft) * _AUDIO_STFT_BYTES_PER_SAMPLE)
    return max(1, min(int(num_frames), max(1, int(budget_bytes)) // bytes_per_frame))


def _build_log_triangular_filterbank(n_fft: int, sample_rate: float, device: Any):
    """Build [24, N_fft//2+1] log-spaced triangular filterbank over [60 Hz, min(12 kHz, 0.48*sr)]."""
    import torch  # noqa: PLC0415

    n_bins = n_fft // 2 + 1
    df = float(sample_rate) / float(n_fft)
    f_low = _AUDIO_BAND_LOW_HZ
    f_high = min(_AUDIO_BAND_HIGH_HZ, _AUDIO_BAND_NYQUIST_FRAC * float(sample_rate))
    if f_high <= f_low:
        raise ValueError(f"sample_rate={sample_rate!r} too low to form audio filterbank above {f_low} Hz")

    edges = f_low * torch.pow(
        f_high / f_low,
        torch.linspace(0.0, 1.0, _AUDIO_NUM_BANDS + 2, dtype=torch.float64),
    )
    freqs = torch.arange(n_bins, dtype=torch.float64) * df
    fb = torch.zeros((_AUDIO_NUM_BANDS, n_bins), dtype=torch.float32)
    for b in range(_AUDIO_NUM_BANDS):
        f_lo = float(edges[b].item())
        f_mid = float(edges[b + 1].item())
        f_hi = float(edges[b + 2].item())
        row = torch.zeros((n_bins,), dtype=torch.float64)
        if f_mid > f_lo:
            up = (freqs > f_lo) & (freqs <= f_mid)
            row[up] = (freqs[up] - f_lo) / (f_mid - f_lo)
        if f_hi > f_mid:
            dn = (freqs > f_mid) & (freqs < f_hi)
            row[dn] = (f_hi - freqs[dn]) / (f_hi - f_mid)
        if float(row.sum().item()) <= 0.0:
            nearest_k = max(0, min(n_bins - 1, int(round(f_mid / df))))
            row[nearest_k] = 1.0
        fb[b] = row.to(dtype=torch.float32)
    return fb.to(device=device)


def _unpack_audio_input(audio: Any, sample_rate: int | float | None = None) -> tuple[Any, int]:
    """Unpack ComfyUI AUDIO dict, (waveform, sample_rate) tuple, or raw waveform + sample_rate."""
    if audio is None:
        raise ValueError("reference_audio must not be None")
    if isinstance(audio, dict):
        if "waveform" not in audio or "sample_rate" not in audio:
            raise ValueError("ComfyUI AUDIO dict must contain 'waveform' and 'sample_rate'")
        wf = audio["waveform"]
        sr_raw = audio["sample_rate"] if sample_rate is None else sample_rate
    elif (
        sample_rate is None
        and isinstance(audio, tuple)
        and len(audio) == 2
        and not isinstance(audio[1], bool)
        and isinstance(audio[1], (int, float))
    ):
        wf, sr_raw = audio
    else:
        wf = audio
        sr_raw = sample_rate

    if sr_raw is None or isinstance(sr_raw, bool) or not isinstance(sr_raw, (int, float)):
        raise ValueError(f"audio sample_rate must be a finite number >= {MIN_AUDIO_SAMPLE_RATE}, got {sr_raw!r}")
    try:
        sr_f = float(sr_raw)
    except OverflowError as exc:
        raise ValueError(f"audio sample_rate out of range: {sr_raw!r}") from exc
    if not math.isfinite(sr_f) or sr_f < float(MIN_AUDIO_SAMPLE_RATE):
        raise ValueError(f"audio sample_rate must be finite and >= {MIN_AUDIO_SAMPLE_RATE}, got {sr_raw!r}")
    return wf, int(round(sr_f))


def _normalize_waveform_tensor(waveform: Any):
    """Normalize numeric waveform into [C, L] torch.Tensor without full-buffer float32 copy."""
    import torch  # noqa: PLC0415

    if isinstance(waveform, (str, bytes, bytearray)):
        raise ValueError(f"reference_audio waveform must be numeric tensor/array, not {type(waveform).__name__}")
    t = waveform.detach() if torch.is_tensor(waveform) else torch.as_tensor(waveform)
    if int(t.ndim) == 0 or int(t.numel()) == 0:
        raise ValueError(f"reference_audio waveform must be non-empty, got shape {tuple(int(d) for d in t.shape)}")
    if t.dtype == torch.bool:
        raise ValueError("reference_audio waveform must be numeric, not bool")
    if not t.dtype.is_floating_point and t.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"Unsupported reference_audio waveform dtype {t.dtype}")

    ndim = int(t.ndim)
    if ndim == 1:
        w_cl = t.unsqueeze(0)
    elif ndim == 2:
        w_cl = t
    elif ndim == 3:
        if int(t.shape[0]) != 1:
            raise ValueError(f"reference_audio expects batch=1, got shape {tuple(int(d) for d in t.shape)}")
        w_cl = t[0]
    else:
        raise ValueError(f"reference_audio waveform must be 1D..3D, got {ndim}D shape {tuple(int(d) for d in t.shape)}")

    c_ch, l_len = int(w_cl.shape[0]), int(w_cl.shape[1])
    if c_ch < 1 or c_ch > MAX_AUDIO_CHANNELS:
        raise ValueError(f"reference_audio channel count {c_ch} out of range [1, {MAX_AUDIO_CHANNELS}]")
    if l_len < 1:
        raise ValueError(f"reference_audio sample length {l_len} must be >= 1")
    return w_cl


def _validate_waveform_finite_streaming(w_cl: Any) -> None:
    """Streaming finiteness scan over [C, L] waveform in <= 32 MiB chunks."""
    import torch  # noqa: PLC0415

    if not w_cl.dtype.is_floating_point:
        return
    c_ch, l_len = int(w_cl.shape[0]), int(w_cl.shape[1])
    elem_size = max(1, int(w_cl.element_size()))
    step = max(1, _AUDIO_SCAN_SLICE_BYTES // max(1, c_ch * elem_size))
    with torch.inference_mode():
        for s0 in range(0, l_len, step):
            s1 = min(l_len, s0 + step)
            if not bool(torch.isfinite(w_cl[:, s0:s1]).all().item()):
                raise ValueError("reference_audio waveform contains NaN or Inf values")


def _build_audio_cache_key(
    *,
    algo_version: int,
    w_cl: Any,
    sample_rate: int,
    num_frames: int,
    config: AudioSelectConfig,
) -> tuple[Any, ...]:
    qfcs = _load_qfcs()
    shape = tuple(int(d) for d in w_cl.shape)
    dtype_str = qfcs._canonical_dtype_str(w_cl)
    canonical_cfg = (
        config.mode,
        float(config.tau_r),
        float(config.max_drop_ratio),
        None if config.target_drop_ratio is None else float(config.target_drop_ratio),
        float(config.silence_db_floor),
        float(config.silence_db_margin),
        int(config.boundary_pad),
        int(config.anchor_stride),
        int(config.min_keep_frames),
    )
    digest = qfcs._digest_torch_tensor(w_cl)
    return (int(algo_version), shape, dtype_str, int(sample_rate), int(num_frames), canonical_cfg, digest)


def _audio_cache_get(cache_key: tuple[Any, ...]):
    with _AUDIO_CACHE_LOCK:
        entry = _AUDIO_MASK_CACHE.get(cache_key)
        if entry is None:
            return None
        _AUDIO_MASK_CACHE.move_to_end(cache_key)
    return entry.clone()


def _audio_cache_put(cache_key: tuple[Any, ...], keep_mask: Any) -> None:
    store = keep_mask.detach().to(device="cpu").clone()
    with _AUDIO_CACHE_LOCK:
        _AUDIO_MASK_CACHE[cache_key] = store
        _AUDIO_MASK_CACHE.move_to_end(cache_key)
        while len(_AUDIO_MASK_CACHE) > _AUDIO_CACHE_MAX_ENTRIES:
            _AUDIO_MASK_CACHE.popitem(last=False)


def _clear_audio_select_cache() -> None:
    with _AUDIO_CACHE_LOCK:
        _AUDIO_MASK_CACHE.clear()


class NativeAudioCodecProvider:
    """Pure-PyTorch streaming STFT + 24-band log-spectrum audio reference frame selector."""

    algo_version = LOCAL_NATIVE_AUDIO_ALGO_VERSION

    def compute_frame_scores(
        self,
        audio: Any,
        num_frames: int,
        *,
        sample_rate: int | float | None = None,
        config: AudioSelectConfig | None = None,
        chunk_budget_bytes: int = _AUDIO_STFT_CHUNK_BUDGET_BYTES,
    ) -> dict[str, Any]:
        """Compute per-frame (r_a, o_a, e_db, e_rel, silent, anchor, pad_mask, score) CPU tensors."""
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        qfcs = _load_qfcs()
        if not _is_strict_int(num_frames) or num_frames < 1 or num_frames > qfcs.MAX_COND_KEEP_TOKENS:
            raise ValueError(
                f"num_frames must be an int in [1, {qfcs.MAX_COND_KEEP_TOKENS}], got {num_frames!r}"
            )
        cfg = AudioSelectConfig() if config is None else config
        wf_raw, sr = _unpack_audio_input(audio, sample_rate=sample_rate)
        w_cl = _normalize_waveform_tensor(wf_raw)
        _validate_waveform_finite_streaming(w_cl)

        c_ch, l_len = int(w_cl.shape[0]), int(w_cl.shape[1])
        ta = int(num_frames)
        n_fft = _compute_n_fft(sr)
        chunk_frames = _compute_audio_stft_chunk_frames(
            c_ch, n_fft, ta, budget_bytes=chunk_budget_bytes
        )
        work_dev = w_cl.device

        with torch.inference_mode():
            hann = torch.hann_window(n_fft, periodic=True, dtype=torch.float32, device=work_dev)
            fb = _build_log_triangular_filterbank(n_fft, sr, work_dev)
            fb_t = fb.transpose(0, 1).contiguous().to(dtype=torch.float64)
            log_bands = torch.empty((ta, _AUDIO_NUM_BANDS), dtype=torch.float32, device=work_dev)
            rms_all = torch.empty((ta,), dtype=torch.float32, device=work_dev)
            half_fft = n_fft // 2

            for t0 in range(0, ta, chunk_frames):
                t1 = min(ta, t0 + chunk_frames)
                b_sz = t1 - t0
                frames_buf = torch.zeros((b_sz, c_ch, n_fft), dtype=torch.float32, device=work_dev)
                for local_i, t_idx in enumerate(range(t0, t1)):
                    center = ((2 * t_idx + 1) * l_len) // (2 * ta)
                    start = center - half_fft
                    end = start + n_fft
                    src_s = max(0, start)
                    src_e = min(l_len, end)
                    if src_e > src_s:
                        dst_s = src_s - start
                        dst_e = dst_s + (src_e - src_s)
                        frames_buf[local_i, :, dst_s:dst_e] = w_cl[:, src_s:src_e].to(dtype=torch.float32)

                rms_chunk = torch.sqrt(frames_buf.square().mean(dim=-1) + _AUDIO_RMS_EPS).max(dim=1).values
                rms_all[t0:t1] = rms_chunk
                del rms_chunk

                frames_buf.mul_(hann)
                # Compute rfft & power in float64 to guarantee <=1e-6 CPU/CUDA parity on near-floor bins.
                spec = torch.fft.rfft(frames_buf.to(dtype=torch.float64), n=n_fft, dim=-1)
                del frames_buf
                power = (spec.real.square() + spec.imag.square()).max(dim=1).values
                del spec
                band_e = torch.matmul(power, fb_t).to(dtype=torch.float32)
                del power
                log_bands[t0:t1] = torch.log(band_e + _AUDIO_POWER_EPS)
                del band_e

            e_db = (20.0 * torch.log10(rms_all + _AUDIO_DB_EPS)).to(device="cpu", dtype=torch.float32)
            log_bands_c = log_bands.to(device="cpu", dtype=torch.float32)
            del log_bands, rms_all, hann, fb, fb_t

            p95 = torch.quantile(e_db, _AUDIO_QUANTILE_P95)
            e_rel = e_db - p95
            silent = (e_db < float(cfg.silence_db_floor)) | (e_rel < -float(cfg.silence_db_margin))

            r_a = torch.zeros((ta,), dtype=torch.float32)
            o_a = torch.zeros((ta,), dtype=torch.float32)
            if ta > 1:
                diff = log_bands_c[1:] - log_bands_c[:-1]
                r_a[1:] = diff.abs().mean(dim=1)
                o_a[1:] = diff.clamp_min(0.0).mean(dim=1)

            anchor = torch.zeros((ta,), dtype=torch.bool)
            anchor[0] = True
            anchor[ta - 1] = True
            peak_idx = int(torch.argmax(e_db).item())
            anchor[peak_idx] = True
            stride_mask = torch.zeros((ta,), dtype=torch.bool)
            stride_mask[:: int(cfg.anchor_stride)] = True
            anchor |= (~silent) & stride_mask

            tau_ar = float(cfg.tau_r)
            core = (~silent) & ((r_a > tau_ar) | (o_a > _AUDIO_ONSET_TAU_SCALE * tau_ar) | anchor)

            transition = torch.zeros((ta,), dtype=torch.bool)
            if ta > 1:
                edge = silent[1:] != silent[:-1]
                transition[:-1] |= edge
                transition[1:] |= edge

            seed = core | transition
            pad_r = int(cfg.boundary_pad)
            if pad_r > 0:
                pad_mask = (
                    F.max_pool1d(
                        seed.to(dtype=torch.float32).view(1, 1, ta),
                        kernel_size=2 * pad_r + 1,
                        stride=1,
                        padding=pad_r,
                    ).view(ta)
                    > 0.5
                )
            else:
                pad_mask = seed.clone()

            m_db = float(cfg.silence_db_margin)
            e_norm = ((e_rel + m_db) / m_db).clamp(0.0, 1.0)
            zero_f = torch.zeros((), dtype=torch.float32)
            raw_score = r_a + _AUDIO_ONSET_SCORE_WEIGHT * o_a + _AUDIO_ENERGY_SCORE_WEIGHT * e_norm
            score = torch.where(~silent, raw_score, zero_f) + torch.where(pad_mask, _AUDIO_PAD_SCORE_BONUS, zero_f)

        return {
            "r_a": r_a,
            "o_a": o_a,
            "e_db": e_db,
            "e_rel": e_rel,
            "silent": silent,
            "anchor": anchor,
            "pad_mask": pad_mask,
            "score": score,
            "peak_idx": peak_idx,
            "n_fft": n_fft,
            "chunk_frames": chunk_frames,
        }

    def compute_keep_mask(
        self,
        audio: Any,
        num_frames: int,
        config: AudioSelectConfig | None = None,
        *,
        sample_rate: int | float | None = None,
        chunk_budget_bytes: int = _AUDIO_STFT_CHUNK_BUDGET_BYTES,
    ):
        """Return bool CPU Tensor [Ta] choosing kept audio reference frames."""
        import torch  # noqa: PLC0415

        qfcs = _load_qfcs()
        if not _is_strict_int(num_frames) or num_frames < 1 or num_frames > qfcs.MAX_COND_KEEP_TOKENS:
            raise ValueError(
                f"num_frames must be an int in [1, {qfcs.MAX_COND_KEEP_TOKENS}], got {num_frames!r}"
            )
        cfg = AudioSelectConfig() if config is None else config
        ta = int(num_frames)
        if not cfg.enabled:
            return torch.ones((ta,), dtype=torch.bool)

        wf_raw, sr = _unpack_audio_input(audio, sample_rate=sample_rate)
        w_cl = _normalize_waveform_tensor(wf_raw)
        _validate_waveform_finite_streaming(w_cl)

        if ta < MIN_AUDIO_SELECT_FRAMES:
            return torch.ones((ta,), dtype=torch.bool)

        use_cache = (chunk_budget_bytes == _AUDIO_STFT_CHUNK_BUDGET_BYTES)
        cache_key = None
        if use_cache:
            cache_key = _build_audio_cache_key(
                algo_version=int(self.algo_version),
                w_cl=w_cl,
                sample_rate=sr,
                num_frames=ta,
                config=cfg,
            )
            cached = _audio_cache_get(cache_key)
            if cached is not None:
                return cached

        feats = self.compute_frame_scores(
            w_cl,
            ta,
            sample_rate=sr,
            config=cfg,
            chunk_budget_bytes=chunk_budget_bytes,
        )
        anchor = feats["anchor"]
        pad_mask = feats["pad_mask"]
        score = feats["score"]

        d_max = float(cfg.max_drop_ratio)
        k_min = min(ta, max(int(cfg.min_keep_frames), int(math.ceil((1.0 - d_max) * ta))))

        score_list = score.tolist()
        order_desc = sorted(range(ta), key=lambda idx: (-score_list[idx], idx))

        keep_thresh = (pad_mask | anchor).clone()
        cur_kept = int(keep_thresh.sum().item())
        if cur_kept < k_min:
            need = k_min - cur_kept
            for idx in order_desc:
                if not bool(keep_thresh[idx].item()):
                    keep_thresh[idx] = True
                    need -= 1
                    if need == 0:
                        break

        if cfg.mode == "threshold":
            keep = keep_thresh
        else:
            raw_drop = d_max if cfg.target_drop_ratio is None else float(cfg.target_drop_ratio)
            eff_drop = min(d_max, max(0.0, raw_drop))
            target_k = max(k_min, min(ta, int(math.ceil((1.0 - eff_drop) * ta))))

            keep_prio = anchor.clone()
            p_kept = int(keep_prio.sum().item())
            if p_kept < target_k:
                for idx in order_desc:
                    if not bool(keep_prio[idx].item()):
                        keep_prio[idx] = True
                        p_kept += 1
                        if p_kept >= target_k:
                            break

            if cfg.mode == "priority":
                keep = keep_prio
            elif cfg.mode == "hybrid":
                keep = keep_thresh if int(keep_thresh.sum().item()) <= target_k else keep_prio
            else:
                raise ValueError(f"Unsupported audio selection mode {cfg.mode!r}")

        if cache_key is not None:
            _audio_cache_put(cache_key, keep)
        return keep


class CustomAudioMaskProvider:
    """Validates and aligns explicit user audio keep masks or continuous salience vectors to [Ta]."""

    def align_values(self, mask: Any, num_frames: int):
        """Align b64 or 1D/[1,Ta]/[Ta,1]/[1,1,Ta] mask to 1-D CPU tensor [Ta] without binarizing floats."""
        import torch  # noqa: PLC0415

        qfcs = _load_qfcs()
        if not _is_strict_int(num_frames) or num_frames < 1 or num_frames > qfcs.MAX_COND_KEEP_TOKENS:
            raise ValueError(
                f"num_frames must be an int in [1, {qfcs.MAX_COND_KEEP_TOKENS}], got {num_frames!r}"
            )
        ta = int(num_frames)
        if mask is None:
            raise ValueError("custom_audio_keep_mask must not be None")
        if isinstance(mask, str):
            bits = qfcs.decode_keep_mask_b64(mask, ta)
            return torch.tensor(bits, dtype=torch.bool)
        if isinstance(mask, (bytes, bytearray)):
            raise ValueError(f"custom_audio_keep_mask must not be {type(mask).__name__}")

        t = mask if torch.is_tensor(mask) else torch.as_tensor(mask)
        t = t.detach().to(device="cpu")
        if int(t.ndim) == 0 or int(t.numel()) == 0:
            raise ValueError(f"custom_audio_keep_mask must be non-empty 1D..3D, got shape {tuple(int(d) for d in t.shape)}")
        if int(t.ndim) >= 4:
            raise ValueError(f"custom_audio_keep_mask rank {int(t.ndim)} >= 4 is not supported")

        if t.dtype.is_floating_point:
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError("custom_audio_keep_mask contains NaN or Inf")
        elif t.dtype != torch.bool:
            if not bool(((t == 0) | (t == 1)).all().item()):
                raise ValueError("Integer custom_audio_keep_mask entries must be 0 or 1")

        shape = tuple(int(d) for d in t.shape)
        if t.ndim == 1:
            if shape[0] != ta:
                raise ValueError(f"1-D custom_audio_keep_mask length {shape[0]} != Ta {ta}")
            return t.contiguous()
        if t.ndim == 2:
            if shape == (1, ta) or shape == (ta, 1):
                return t.reshape(ta).contiguous()
            raise ValueError(
                f"2-D custom_audio_keep_mask shape {shape} must be (1, {ta}) or ({ta}, 1); multi-row masks rejected"
            )
        if t.ndim == 3:
            if shape == (1, 1, ta):
                return t.reshape(ta).contiguous()
            raise ValueError(
                f"3-D custom_audio_keep_mask shape {shape} must be (1, 1, {ta})"
            )
        raise ValueError(f"custom_audio_keep_mask shape {shape} incompatible with Ta={ta}")

    def materialize_mask(
        self,
        aligned: Any,
        num_frames: int,
        config: AudioSelectConfig | None = None,
    ):
        """Convert aligned bool / 0-1 / continuous float vector into [Ta] bool CPU Tensor."""
        import torch  # noqa: PLC0415

        ta = int(num_frames)
        if int(aligned.ndim) != 1 or int(aligned.shape[0]) != ta:
            raise ValueError(f"aligned audio mask shape {tuple(int(d) for d in aligned.shape)} != ({ta},)")
        if aligned.dtype == torch.bool:
            if not bool(aligned.any().item()):
                raise ValueError("custom_audio_keep_mask keeps 0 frames (popcount == 0)")
            return aligned.contiguous()
        if not aligned.dtype.is_floating_point:
            out = aligned != 0
            if not bool(out.any().item()):
                raise ValueError("custom_audio_keep_mask keeps 0 frames (popcount == 0)")
            return out.contiguous()

        if not bool((aligned != 0.0).any().item()):
            raise ValueError("Floating-point custom_audio_keep_mask is all-zero (popcount == 0)")

        mode = DEFAULT_AUDIO_MODE if config is None else config.mode
        d_max = DEFAULT_AUDIO_MAX_DROP_RATIO if config is None else float(config.max_drop_ratio)
        eff_drop_cfg = None if config is None else config.target_drop_ratio
        if mode in ("priority", "hybrid") or eff_drop_cfg is not None:
            raw_drop = d_max if eff_drop_cfg is None else float(eff_drop_cfg)
            eff_drop = min(d_max, max(0.0, raw_drop))
            target_k = max(1, min(ta, int(math.ceil((1.0 - eff_drop) * ta))))
            vals = aligned.to(dtype=torch.float64).tolist()
            order = sorted(range(ta), key=lambda idx: (-vals[idx], idx))
            keep = torch.zeros((ta,), dtype=torch.bool)
            for idx in order[:target_k]:
                keep[idx] = True
            return keep.contiguous()

        out = aligned > 0.0
        if not bool(out.any().item()):
            raise ValueError("Floating-point custom_audio_keep_mask has zero positive entries (all-zero mask rejected)")
        return out.contiguous()

    def align_mask(
        self,
        mask: Any,
        num_frames: int,
        config: AudioSelectConfig | None = None,
    ):
        """Align explicit mask or continuous salience vector to [Ta] bool CPU Tensor."""
        aligned = self.align_values(mask, num_frames)
        return self.materialize_mask(aligned, num_frames, config=config)


def compute_audio_entry_mask(
    attachment: Any,
    num_frames: int,
    audio_src: Any,
    mask_src: Any,
):
    """Compute [Ta] bool audio keep mask for one av_conds audio entry."""
    import torch  # noqa: PLC0415

    cfg = attachment.config
    audio_cfg = getattr(cfg, "audio", None)
    if not cfg.enabled or audio_cfg is None or not audio_cfg.enabled:
        return torch.ones((int(num_frames),), dtype=torch.bool)

    _resolve_sdk_audio_cond_select()

    use_custom = (cfg.provider == "custom_mask") or (mask_src is not None and audio_src is None)
    if use_custom:
        if mask_src is None:
            raise ValueError(
                "qf_cond_select_audio: custom_mask provider requires custom_audio_keep_mask; latent fallback is forbidden"
            )
        return CustomAudioMaskProvider().align_mask(mask_src, int(num_frames), config=audio_cfg)

    if audio_src is None:
        raise ValueError(
            "qf_cond_select_audio: reference_audio (AUDIO) or custom_audio_keep_mask (MASK) is required; "
            "latent fallback is forbidden"
        )
    return NativeAudioCodecProvider().compute_keep_mask(audio_src, int(num_frames), config=audio_cfg)


class _AudioProvenancePayload:
    """Compact CPU float16 [C, L'] audio waveform + sample_rate provenance payload."""

    __slots__ = ("waveform_f16", "sample_rate", "nbytes", "ref_keys", "fp_keys")

    def __init__(self, waveform_f16: Any, sample_rate: int, nbytes: int):
        self.waveform_f16 = waveform_f16
        self.sample_rate = int(sample_rate)
        self.nbytes = int(nbytes)
        self.ref_keys: set[int] = set()
        self.fp_keys: set[bytes] = set()


def compute_ltx_audio_fingerprint(tensor: Any) -> bytes | None:
    """Compute canonical full-BF16 content fingerprint for an LTX-2.5 audio latent tensor.

    Accepts floating-point strided [1, 8, R, 16] or [1, R, 128] tensors (R >= 1),
    canonicalizing to [R, 128] BF16 on CPU with -0.0 normalized to +0.0. Rejects
    non-floating, meta, non-strided, non-finite, zero-variance/constant, and
    oversized tensors (> _FP_MAX_NUMEL) by returning None.
    """
    import torch  # noqa: PLC0415

    if not torch.is_tensor(tensor):
        return None
    if getattr(tensor, "is_meta", False) or tensor.layout != torch.strided:
        return None
    if not tensor.dtype.is_floating_point:
        return None
    numel = int(tensor.numel())
    if numel <= 0 or numel > _FP_MAX_NUMEL:
        return None

    ndim = int(tensor.ndim)
    if ndim == 4:
        if (
            int(tensor.shape[0]) != 1
            or int(tensor.shape[1]) != _LTX25_AUDIO_CH
            or int(tensor.shape[2]) < 1
            or int(tensor.shape[3]) != _LTX25_AUDIO_MEL
        ):
            return None
        rows = int(tensor.shape[2])
        canonical = tensor.detach().permute(0, 2, 1, 3).reshape(rows, _LTX25_AUDIO_PACK)
    elif ndim == 3:
        if (
            int(tensor.shape[0]) != 1
            or int(tensor.shape[1]) < 1
            or int(tensor.shape[2]) != _LTX25_AUDIO_PACK
        ):
            return None
        rows = int(tensor.shape[1])
        canonical = tensor.detach().reshape(rows, _LTX25_AUDIO_PACK)
    else:
        return None

    with torch.no_grad():
        flat = canonical.to(device="cpu", dtype=torch.bfloat16).contiguous().reshape(-1)
        if not bool(torch.isfinite(flat).all().item()):
            return None
        if bool((flat.min() == flat.max()).item()):
            return None
        norm = torch.where(flat == 0, torch.zeros_like(flat), flat).contiguous()
        nbytes = int(norm.numel()) * int(norm.element_size())
        raw_bytes = bytes(norm.untyped_storage())[:nbytes]

    h = hashlib.blake2b(digest_size=16)
    h.update(_LTX25_AUDIO_FP_DOMAIN)
    h.update(struct.pack("<QQ", rows, _LTX25_AUDIO_PACK))
    h.update(raw_bytes)
    return h.digest()


def _extract_compact_audio_f16(waveform: Any, sample_rate: int, *, max_entry_bytes: int):
    """Extract compact CPU float16 [C, L'] audio waveform (zero clipping > 1.0) with O(1) cap pre-check."""
    import torch  # noqa: PLC0415

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)):
        return None
    sr_f = float(sample_rate)
    if not math.isfinite(sr_f) or sr_f < float(MIN_AUDIO_SAMPLE_RATE):
        return None
    if not torch.is_tensor(waveform) or waveform.dtype == torch.bool:
        return None
    if int(waveform.ndim) == 3 and int(waveform.shape[0]) == 1:
        w = waveform.detach()[0]
    elif int(waveform.ndim) == 2:
        w = waveform.detach()
    else:
        return None

    c_ch, l_len = int(w.shape[0]), int(w.shape[1])
    if c_ch < 1 or c_ch > MAX_AUDIO_CHANNELS or l_len < 1:
        return None
    nbytes = c_ch * l_len * _AUDIO_FLOAT16_BYTES
    if nbytes <= 0 or nbytes > int(max_entry_bytes):
        _log.warning(
            "qf_cond_select_audio: skipping audio VAE provenance for shape (%d, %d) (%d bytes exceeds %d cap)",
            c_ch,
            l_len,
            nbytes,
            int(max_entry_bytes),
        )
        return None

    with torch.no_grad():
        dst = torch.empty((c_ch, l_len), dtype=torch.float16, device="cpu")
        step = max(1, _AUDIO_SCAN_SLICE_BYTES // max(1, c_ch * 4))
        for s0 in range(0, l_len, step):
            s1 = min(l_len, s0 + step)
            chunk = w[:, s0:s1]
            if chunk.dtype.is_floating_point and not bool(torch.isfinite(chunk).all().item()):
                return None
            chunk_f16 = chunk.to(device="cpu", dtype=torch.float16, non_blocking=False)
            if not bool(torch.isfinite(chunk_f16).all().item()):
                return None
            dst[:, s0:s1].copy_(chunk_f16)
            del chunk_f16
    return dst


_AUDIO_PROVENANCE_REGISTRY = _load_qfcs()._LatentProvenanceRegistry(
    max_entries=_AUDIO_PROVENANCE_MAX_ENTRIES,
    max_entry_bytes=_AUDIO_PROVENANCE_MAX_ENTRY_BYTES,
    max_total_bytes=_AUDIO_PROVENANCE_MAX_TOTAL_BYTES,
    max_fp_entries=_AUDIO_FP_MAX_ENTRIES,
    max_fp_total_bytes=_AUDIO_FP_MAX_TOTAL_BYTES,
)


def register_audio_latent_provenance(
    latent: Any,
    waveform: Any,
    sample_rate: int,
    *,
    content_fp: bytes | None = None,
) -> bool:
    """Register compact CPU float16 [C, L'] + sample_rate provenance for an encoded audio latent tensor."""
    if latent is None or waveform is None:
        return False
    cap = _AUDIO_PROVENANCE_REGISTRY.max_entry_bytes()
    wf_f16 = _extract_compact_audio_f16(waveform, sample_rate, max_entry_bytes=cap)
    if wf_f16 is None:
        return False
    nbytes = int(wf_f16.numel()) * int(wf_f16.element_size())
    payload = _AudioProvenancePayload(wf_f16, int(round(float(sample_rate))), nbytes)
    return _AUDIO_PROVENANCE_REGISTRY.bind_payload(latent, payload, content_fp=content_fp)


def propagate_audio_latent_provenance(src: Any, dst: Any) -> None:
    """Alias audio provenance from src latent to dst latent without duplicating waveform bytes."""
    if src is dst:
        return
    _AUDIO_PROVENANCE_REGISTRY.propagate(src, dst)


def lookup_audio_latent_provenance(
    latent: Any,
    *,
    content_fp: bytes | None = None,
) -> tuple[Any, int] | None:
    """Return (CPU float16 [C, L'], sample_rate) for audio latent, or None on miss / stale id."""
    payload = _AUDIO_PROVENANCE_REGISTRY.lookup_payload(latent, content_fp=content_fp)
    if payload is None:
        return None
    return (payload.waveform_f16, payload.sample_rate)


def _clear_audio_latent_provenance() -> None:
    """Clear all entries in the audio latent provenance registry (test helper)."""
    _AUDIO_PROVENANCE_REGISTRY.clear()


def _audio_provenance_registry_stats() -> dict[str, int]:
    """Return read-only entry/payload/byte statistics for the audio provenance registry."""
    return _AUDIO_PROVENANCE_REGISTRY.stats()


def _release_audio_cond_select_caches(_ctx: Any = None) -> int:
    with _AUDIO_CACHE_LOCK:
        n = len(_AUDIO_MASK_CACHE)
        _AUDIO_MASK_CACHE.clear()
    _AUDIO_PROVENANCE_REGISTRY.clear()
    return n


from ..runtime_policy import cache_registry as _qf_cache_reg_aud

_qf_cache_reg_aud.CACHE_REGISTRY.register_cache(
    "qf_cond_select_audio.caches",
    offload_vram=None,
    release_all=_release_audio_cond_select_caches,
    holds_gpu_resources=False,
    symbols=("_AUDIO_MASK_CACHE", "_AUDIO_PROVENANCE_REGISTRY"),
)
