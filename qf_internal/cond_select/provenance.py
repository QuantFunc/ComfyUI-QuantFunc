"""L1 compact latent provenance registry and step-reference auto-bind planner."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import struct
import threading
from typing import Any
import weakref

from . import ycbcra_dct as _qf_ycbcra
from . import spatial_anchor as _qf_anchor
from ..runtime_policy import cache_registry as _qf_cache_reg
from . import config as _cfg
from . import motion_mb as _mb

class _ProvenancePayload:
    """Shared compact CPU uint8 luma [T, H, W, 1] payload with deduplicated alias tracking."""

    __slots__ = ("luma_u8", "nbytes", "ref_keys", "fp_keys")

    def __init__(self, luma_u8: Any, nbytes: int):
        self.luma_u8 = luma_u8
        self.nbytes = int(nbytes)
        self.ref_keys: set[int] = set()
        self.fp_keys: set[bytes] = set()


class _ProvenanceEntry:
    """Per-tensor provenance binding with monotonic token ABA guard and GC finalizer."""

    __slots__ = ("tid", "token", "ref", "payload", "finalizer")

    def __init__(self, tid: int, token: int, ref: Any, payload: _ProvenancePayload, finalizer: Any):
        self.tid = tid
        self.token = token
        self.ref = ref
        self.payload = payload
        self.finalizer = finalizer


class _LatentProvenanceRegistry:
    """Thread-safe bounded LRU mapping encoded latent tensor identity and content fingerprints -> compact provenance."""

    def __init__(
        self,
        *,
        max_entries: int | None = None,
        max_entry_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_fp_entries: int | None = None,
        max_fp_total_bytes: int | None = None,
    ):
        self._lock = threading.RLock()
        self._entries: OrderedDict[int, _ProvenanceEntry] = OrderedDict()
        self._fp_entries: OrderedDict[bytes, Any] = OrderedDict()
        self._total_bytes = 0
        self._fp_bytes = 0
        self._token_seq = 0
        self._max_entries = max_entries
        self._max_entry_bytes = max_entry_bytes
        self._max_total_bytes = max_total_bytes
        self._max_fp_entries = max_fp_entries
        self._max_fp_total_bytes = max_fp_total_bytes

    def max_entries(self) -> int:
        return int(_cfg._PROVENANCE_MAX_ENTRIES if self._max_entries is None else self._max_entries)

    def max_entry_bytes(self) -> int:
        return int(_cfg._PROVENANCE_MAX_ENTRY_BYTES if self._max_entry_bytes is None else self._max_entry_bytes)

    def max_total_bytes(self) -> int:
        return int(_cfg._PROVENANCE_MAX_TOTAL_BYTES if self._max_total_bytes is None else self._max_total_bytes)

    def max_fp_entries(self) -> int:
        return int(_cfg._PROVENANCE_MAX_FP_ENTRIES if self._max_fp_entries is None else self._max_fp_entries)

    def max_fp_total_bytes(self) -> int:
        raw = _cfg._PROVENANCE_MAX_FP_TOTAL_BYTES if self._max_fp_total_bytes is None else self._max_fp_total_bytes
        return min(int(raw), self.max_total_bytes())

    def _remove_entry_locked(self, tid: int, *, detach_finalizer: bool) -> None:
        ent = self._entries.pop(tid, None)
        if ent is None:
            return
        ent.payload.ref_keys.discard(tid)
        if not ent.payload.ref_keys and not ent.payload.fp_keys:
            self._total_bytes = max(0, self._total_bytes - ent.payload.nbytes)
        if detach_finalizer:
            ent.finalizer.detach()

    def _remove_fp_entry_locked(self, fp: bytes) -> None:
        payload = self._fp_entries.pop(fp, None)
        if payload is None:
            return
        payload.fp_keys.discard(fp)
        if not payload.fp_keys:
            self._fp_bytes = max(0, self._fp_bytes - payload.nbytes)
            if not payload.ref_keys:
                self._total_bytes = max(0, self._total_bytes - payload.nbytes)

    def _evict_if_token(self, tid: int, token: int) -> None:
        with self._lock:
            cur = self._entries.get(tid)
            if cur is not None and cur.token == token:
                self._remove_entry_locked(tid, detach_finalizer=False)

    def _enforce_limits_locked(self, protect_tid: int, protect_fp: bytes | None = None) -> None:
        max_ent = self.max_entries()
        max_tot = self.max_total_bytes()
        max_fp_ent = self.max_fp_entries()
        max_fp_tot = self.max_fp_total_bytes()

        while len(self._fp_entries) > max_fp_ent or self._fp_bytes > max_fp_tot:
            victim_fp = next((k for k in self._fp_entries if k != protect_fp), None)
            if victim_fp is None:
                break
            self._remove_fp_entry_locked(victim_fp)

        while self._total_bytes > max_tot:
            victim_fp = next((k for k in self._fp_entries if k != protect_fp), None)
            if victim_fp is not None:
                self._remove_fp_entry_locked(victim_fp)
                continue
            victim_tid = next((k for k in self._entries if k != protect_tid), None)
            if victim_tid is None:
                break
            self._remove_entry_locked(victim_tid, detach_finalizer=True)

        while len(self._entries) > max_ent:
            victim_tid = next((k for k in self._entries if k != protect_tid), None)
            if victim_tid is None:
                break
            self._remove_entry_locked(victim_tid, detach_finalizer=True)

    def _bind_fp_locked(self, content_fp: bytes, payload: Any) -> None:
        if payload.nbytes > self.max_fp_total_bytes():
            return
        old = self._fp_entries.get(content_fp)
        if old is payload:
            self._fp_entries.move_to_end(content_fp)
            return
        if old is not None:
            self._remove_fp_entry_locked(content_fp)
        was_live = bool(payload.ref_keys or payload.fp_keys)
        was_fp = bool(payload.fp_keys)
        payload.fp_keys.add(content_fp)
        if not was_fp:
            self._fp_bytes += payload.nbytes
        if not was_live:
            self._total_bytes += payload.nbytes
        self._fp_entries[content_fp] = payload
        self._fp_entries.move_to_end(content_fp)

    def bind_payload(self, tensor: Any, payload: Any, *, content_fp: bytes | None = None) -> bool:
        if tensor is None or payload is None:
            return False
        if payload.nbytes <= 0 or payload.nbytes > self.max_entry_bytes():
            return False
        fp_key = content_fp if (isinstance(content_fp, bytes) and len(content_fp) > 0) else None
        tid = id(tensor)
        with self._lock:
            cur = self._entries.get(tid)
            if cur is not None:
                if cur.ref() is tensor and cur.payload is payload:
                    self._entries.move_to_end(tid)
                    if fp_key is not None:
                        self._bind_fp_locked(fp_key, payload)
                        self._enforce_limits_locked(tid, protect_fp=fp_key)
                    return True
                self._remove_entry_locked(tid, detach_finalizer=True)
            self._token_seq += 1
            token = self._token_seq
            try:
                ref = weakref.ref(tensor)
                finalizer = weakref.finalize(tensor, self._evict_if_token, tid, token)
            except TypeError:
                return False
            finalizer.atexit = False
            if not payload.ref_keys and not payload.fp_keys:
                self._total_bytes += payload.nbytes
            payload.ref_keys.add(tid)
            self._entries[tid] = _ProvenanceEntry(tid, token, ref, payload, finalizer)
            self._entries.move_to_end(tid)
            if fp_key is not None:
                self._bind_fp_locked(fp_key, payload)
            self._enforce_limits_locked(tid, protect_fp=fp_key)
            return True

    def lookup_payload(self, tensor: Any, *, content_fp: bytes | None = None) -> _ProvenancePayload | None:
        fp_key = content_fp if (isinstance(content_fp, bytes) and len(content_fp) > 0) else None
        with self._lock:
            if tensor is not None:
                tid = id(tensor)
                ent = self._entries.get(tid)
                if ent is not None:
                    if ent.ref() is tensor:
                        self._entries.move_to_end(tid)
                        return ent.payload
                    self._remove_entry_locked(tid, detach_finalizer=True)
            if fp_key is not None:
                payload = self._fp_entries.get(fp_key)
                if payload is not None:
                    self._fp_entries.move_to_end(fp_key)
                    return payload
            return None

    def propagate(self, src: Any, dst: Any) -> None:
        if src is dst:
            return
        if src is None or dst is None:
            return
        with self._lock:
            payload = self.lookup_payload(src)
            if payload is None:
                return
            self.bind_payload(dst, payload)

    def clear(self) -> None:
        with self._lock:
            for tid in list(self._entries.keys()):
                self._remove_entry_locked(tid, detach_finalizer=True)
            for fp in list(self._fp_entries.keys()):
                self._remove_fp_entry_locked(fp)
            self._total_bytes = 0
            self._fp_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            live_payloads = {id(ent.payload) for ent in self._entries.values()} | {
                id(p) for p in self._fp_entries.values()
            }
            return {
                "entries": len(self._entries),
                "fp_entries": len(self._fp_entries),
                "payloads": len(live_payloads),
                "total_bytes": self._total_bytes,
                "fp_bytes": self._fp_bytes,
            }


_PROVENANCE_REGISTRY = _LatentProvenanceRegistry()
_PROVENANCE_HOOK_LOCAL = threading.local()
_PROVENANCE_COND_LIST_CLASSES: dict[type, type] = {}
_PROVENANCE_COND_LIST_LOCK = threading.Lock()


def _extract_compact_luma_u8(pixels: Any):
    """Extract compact CPU uint8 BT.601 luma [T, H, W, 1] with O(1) cap pre-check and <=32 MiB slicing."""
    import torch  # noqa: PLC0415

    if not torch.is_tensor(pixels) or int(pixels.ndim) != 4:
        return None
    t_eff, h_crop, w_crop, c_in = (int(d) for d in pixels.shape)
    if t_eff <= 0 or h_crop <= 0 or w_crop <= 0 or c_in not in (1, 3, 4):
        return None
    nbytes = t_eff * h_crop * w_crop
    if nbytes > _cfg._PROVENANCE_MAX_ENTRY_BYTES:
        _cfg._log.warning(
            "qf_cond_select: skipping VAE provenance for shape (%d, %d, %d) (%d bytes exceeds %d cap)",
            t_eff, h_crop, w_crop, nbytes, _cfg._PROVENANCE_MAX_ENTRY_BYTES,
        )
        return None

    rgb = _cfg._strip_alpha_if_rgba(pixels.detach())
    c_rgb = int(rgb.shape[-1])
    if c_rgb not in (1, 3):
        return None
    scale_mode = _mb._prescan_torch_scale_mode(rgb)

    with torch.no_grad():
        if rgb.dtype == torch.uint8 and c_rgb == 1:
            dst = rgb.to(device="cpu", dtype=torch.uint8).contiguous()
            if dst.data_ptr() == rgb.data_ptr():
                dst = dst.clone()
            return dst

        dst = torch.empty((t_eff, h_crop, w_crop, 1), dtype=torch.uint8, device="cpu")
        frame_f32_bytes = max(1, h_crop * w_crop * c_rgb * 4)
        work_dev = rgb.device
        if frame_f32_bytes <= _cfg._SLICE_BUDGET_BYTES:
            step_t = max(1, _cfg._SLICE_BUDGET_BYTES // frame_f32_bytes)
            for t0 in range(0, t_eff, step_t):
                t1 = min(t_eff, t0 + step_t)
                y = _mb._frames_slice_to_luma_torch(rgb[t0:t1], scale_mode, work_dev)
                dst[t0:t1, :, :, 0].copy_(
                    torch.clamp(torch.round(y), 0.0, 255.0).to(dtype=torch.uint8).cpu(),
                    non_blocking=False,
                )
                del y
        else:
            row_f32_bytes = max(1, w_crop * c_rgb * 4)
            rows_per_chunk = max(1, _cfg._SLICE_BUDGET_BYTES // row_f32_bytes)
            for t in range(t_eff):
                frame_slice = rgb[t : t + 1]
                for y0 in range(0, h_crop, rows_per_chunk):
                    y1 = min(h_crop, y0 + rows_per_chunk)
                    y = _mb._frames_slice_to_luma_torch(frame_slice[:, y0:y1, :, :], scale_mode, work_dev)
                    dst[t : t + 1, y0:y1, :, 0].copy_(
                        torch.clamp(torch.round(y), 0.0, 255.0).to(dtype=torch.uint8).cpu(),
                        non_blocking=False,
                    )
                    del y
    return dst


def compute_video_prefix_fingerprint(tensor: Any) -> bytes | None:
    """Compute canonical full-BF16 content fingerprint for a 5D LTX-2.5 video latent [1, 128, F, H, W].

    Rejects non-floating, meta, non-strided, non-finite, zero-variance/constant, and
    oversized (> _FP_MAX_NUMEL) tensors by returning None.
    """
    import torch  # noqa: PLC0415

    if not torch.is_tensor(tensor):
        return None
    if getattr(tensor, "is_meta", False) or tensor.layout != torch.strided:
        return None
    if not tensor.dtype.is_floating_point:
        return None
    if int(tensor.ndim) != 5:
        return None
    b, c, f_dim, h, w = (int(d) for d in tensor.shape)
    if b != 1 or c != _cfg._LTX25_VIDEO_LATENT_CH or f_dim < 1 or h < 1 or w < 1:
        return None
    numel = int(tensor.numel())
    if numel <= 0 or numel > _cfg._FP_MAX_NUMEL:
        return None

    with torch.no_grad():
        flat = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().reshape(-1)
        if not bool(torch.isfinite(flat).all().item()):
            return None
        if bool((flat.min() == flat.max()).item()):
            return None
        norm = torch.where(flat == 0, torch.zeros_like(flat), flat).contiguous()
        nbytes = int(norm.numel()) * int(norm.element_size())
        raw_bytes = bytes(norm.untyped_storage())[:nbytes]

    h_obj = hashlib.blake2b(digest_size=16)
    h_obj.update(_cfg._LTX25_VIDEO_FP_DOMAIN)
    h_obj.update(struct.pack("<QQQQ", c, f_dim, h, w))
    h_obj.update(raw_bytes)
    return h_obj.digest()


def register_latent_provenance(latent: Any, pixels: Any, *, content_fp: bytes | None = None) -> bool:
    """Register dual-format compact CPU provenance (4-ch image uint8 or 4:2:0 1.5 B/px video)."""
    if latent is None or pixels is None:
        return False
    if _qf_ycbcra.is_ycbcr420_provenance(pixels):
        compact_data = pixels
        nbytes = int(pixels[1].numel()) + int(pixels[2].numel())
    else:
        import torch  # noqa: PLC0415

        if not torch.is_tensor(pixels) or int(pixels.ndim) != 4:
            return False
        t_eff, h_crop, w_crop, c_in = (int(d) for d in pixels.shape)
        if t_eff <= 0 or h_crop <= 0 or w_crop <= 0 or c_in not in (1, 3, 4):
            return False
        est_bytes = (
            t_eff * h_crop * w_crop * c_in
            if t_eff == 1
            else t_eff * (h_crop * w_crop + max(1, (h_crop + 1) // 2) * max(1, (w_crop + 1) // 2) * 2)
        )
        if est_bytes > _cfg._PROVENANCE_MAX_ENTRY_BYTES:
            _cfg._log.warning(
                "qf_cond_select: skipping VAE provenance for shape (%d, %d, %d) (%d bytes exceeds %d cap)",
                t_eff, h_crop, w_crop, est_bytes, _cfg._PROVENANCE_MAX_ENTRY_BYTES,
            )
            return False
        extracted = _qf_ycbcra.extract_compact_provenance_cpu(
            pixels,
            max_entry_bytes=_cfg._PROVENANCE_MAX_ENTRY_BYTES,
            prescan_scale_fn=_mb._prescan_torch_scale_mode,
        )
        if extracted is None:
            return False
        compact_data, nbytes = extracted
    payload = _ProvenancePayload(compact_data, nbytes)
    return _PROVENANCE_REGISTRY.bind_payload(latent, payload, content_fp=content_fp)


def propagate_latent_provenance(src: Any, dst: Any) -> None:
    """Alias provenance from src latent to dst latent without duplicating pixel bytes."""
    if src is dst:
        return
    _PROVENANCE_REGISTRY.propagate(src, dst)


def lookup_latent_provenance(latent: Any, *, content_fp: bytes | None = None) -> Any:
    """Return compact provenance payload (4-ch image uint8 or 4:2:0 video tuple), with O(1) 2D fp fallback."""
    payload = _PROVENANCE_REGISTRY.lookup_payload(latent, content_fp=content_fp)
    if payload is None and content_fp is None and latent is not None:
        img_fp = _cfg.compute_image_latent_fingerprint(latent)
        if img_fp is not None:
            payload = _PROVENANCE_REGISTRY.lookup_payload(None, content_fp=img_fp)
    return None if payload is None else payload.luma_u8


def _clear_latent_provenance() -> None:
    """Clear all entries in the latent provenance registry (test helper)."""
    _PROVENANCE_REGISTRY.clear()


def _provenance_registry_stats() -> dict[str, int]:
    """Return read-only entry/payload/byte statistics for the provenance registry."""
    return _PROVENANCE_REGISTRY.stats()


def _provenance_depth_enter() -> int:
    depth = int(getattr(_PROVENANCE_HOOK_LOCAL, "depth", 0)) + 1
    _PROVENANCE_HOOK_LOCAL.depth = depth
    return depth


def _provenance_depth_exit() -> None:
    depth = int(getattr(_PROVENANCE_HOOK_LOCAL, "depth", 1)) - 1
    _PROVENANCE_HOOK_LOCAL.depth = max(0, depth)


def _record_vae_encode_provenance(vae: Any, pixel_samples: Any, out: Any, *, tiled: bool) -> None:
    try:
        import torch  # noqa: PLC0415

        if getattr(vae, "latent_dim", 2) == 1:
            return
        if not torch.is_tensor(pixel_samples) or not torch.is_tensor(out):
            return
        extra_1d = getattr(vae, "extra_1d_channel", None)
        is_ltx25_audio_out = (
            extra_1d == _cfg._LTX25_AUDIO_EXTRA_1D_CH
            and int(pixel_samples.ndim) == 3
            and int(pixel_samples.shape[0]) == 1
            and int(out.ndim) == 4
            and int(out.shape[0]) == 1
            and int(out.shape[1]) == _cfg._LTX25_AUDIO_LATENT_CH
            and int(out.shape[2]) >= 1
            and int(out.shape[3]) == _cfg._LTX25_AUDIO_LATENT_MEL
        )
        if extra_1d is not None and not is_ltx25_audio_out:
            return
        if int(pixel_samples.ndim) == 3 and int(pixel_samples.shape[0]) == 1 and int(out.ndim) == 4:
            if is_ltx25_audio_out:
                audio_sr = getattr(vae, "audio_sample_rate", None)
                if audio_sr is None:
                    audio_sr = getattr(getattr(vae, "first_stage_model", None), "sample_rate", None)
                if audio_sr is None:
                    audio_sr = _cfg._LTX25_AUDIO_DEFAULT_SAMPLE_RATE
                crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
                cropped_audio = crop_fn(pixel_samples) if callable(crop_fn) else pixel_samples
                if torch.is_tensor(cropped_audio) and int(cropped_audio.ndim) == 3 and int(cropped_audio.shape[0]) == 1:
                    waveform_cl = cropped_audio.movedim(-1, 1)[0]
                    audio_mod = _cfg._audio_mod()
                    audio_fp = audio_mod.compute_ltx_audio_fingerprint(out)
                    audio_mod.register_audio_latent_provenance(out, waveform_cl, audio_sr, content_fp=audio_fp)
                return
            audio_sr = getattr(vae, "audio_sample_rate", None)
            if (
                getattr(vae, "latent_dim", 2) == 2
                and int(out.shape[0]) == 1
                and int(out.shape[2]) == 2
                and audio_sr is not None
            ):
                crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
                cropped_audio = crop_fn(pixel_samples) if callable(crop_fn) else pixel_samples
                if torch.is_tensor(cropped_audio) and int(cropped_audio.ndim) == 3 and int(cropped_audio.shape[0]) == 1:
                    waveform_cl = cropped_audio.movedim(-1, 1)[0]
                    _cfg._audio_mod().register_audio_latent_provenance(out, waveform_cl, audio_sr)
            return
        if int(pixel_samples.ndim) != 4 or int(pixel_samples.shape[-1]) not in (1, 3, 4):
            return
        if int(out.ndim) not in (4, 5):
            return
        is_video_vae = (getattr(vae, "latent_dim", 2) == 3) and not bool(getattr(vae, "not_video", False))
        if not is_video_vae and int(pixel_samples.shape[0]) != 1:
            return

        crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
        cropped = crop_fn(pixel_samples) if callable(crop_fn) else pixel_samples
        if not torch.is_tensor(cropped) or int(cropped.ndim) != 4:
            return

        should_trunc = False
        if tiled and is_video_vae and not bool(getattr(vae, "handles_tiling", False)):
            should_trunc = True
        elif is_video_vae and bool(getattr(vae, "truncates_unaligned_video_frames", False)):
            should_trunc = True
        if should_trunc:
            up_r = getattr(vae, "upscale_ratio", None)
            dn_r = getattr(vae, "downscale_ratio", None)
            if isinstance(up_r, (tuple, list)) and isinstance(dn_r, (tuple, list)) and up_r and dn_r:
                if callable(up_r[0]) and callable(dn_r[0]):
                    maximum = int(up_r[0](dn_r[0](int(cropped.shape[0]))))
                    if maximum <= 0:
                        return
                    if maximum < int(cropped.shape[0]):
                        cropped = cropped[:maximum]

        vid_fp = (
            compute_video_prefix_fingerprint(out)
            if (is_video_vae and int(out.ndim) == 5)
            else _cfg.compute_image_latent_fingerprint(out)
        )
        register_latent_provenance(out, cropped, content_fp=vid_fp)
    except Exception as exc:  # noqa: BLE001
        _cfg._log.debug("qf_cond_select: VAE provenance capture skipped: %s", exc)


def install_vae_provenance_hook(vae_cls: Any = None) -> bool:
    """Idempotently wrap VAE.encode and VAE.encode_tiled to capture compact luma provenance."""
    if vae_cls is None:
        import comfy.sd as csd  # noqa: PLC0415

        vae_cls = csd.VAE
    if vae_cls.__dict__.get("_qf_provenance_wrapped", False):
        return False

    orig_encode = vae_cls.encode
    orig_encode_tiled = getattr(vae_cls, "encode_tiled", None)

    def _wrapped_encode(self, pixel_samples, *args, **kwargs):
        depth = _provenance_depth_enter()
        try:
            out = orig_encode(self, pixel_samples, *args, **kwargs)
            if depth == 1:
                _record_vae_encode_provenance(self, pixel_samples, out, tiled=False)
            return out
        finally:
            _provenance_depth_exit()

    vae_cls._qf_orig_encode = orig_encode
    vae_cls.encode = _wrapped_encode

    if orig_encode_tiled is not None:
        def _wrapped_encode_tiled(self, pixel_samples, *args, **kwargs):
            depth = _provenance_depth_enter()
            try:
                out = orig_encode_tiled(self, pixel_samples, *args, **kwargs)
                if depth == 1:
                    _record_vae_encode_provenance(self, pixel_samples, out, tiled=True)
                return out
            finally:
                _provenance_depth_exit()

        vae_cls._qf_orig_encode_tiled = orig_encode_tiled
        vae_cls.encode_tiled = _wrapped_encode_tiled

    vae_cls._qf_provenance_wrapped = True
    return True


def uninstall_vae_provenance_hook(vae_cls: Any = None) -> bool:
    """Restore original VAE.encode and VAE.encode_tiled methods (test helper)."""
    if vae_cls is None:
        import comfy.sd as csd  # noqa: PLC0415

        vae_cls = csd.VAE
    if not vae_cls.__dict__.get("_qf_provenance_wrapped", False):
        return False
    orig_encode = vae_cls.__dict__.get("_qf_orig_encode")
    orig_encode_tiled = vae_cls.__dict__.get("_qf_orig_encode_tiled")
    if orig_encode is not None:
        vae_cls.encode = orig_encode
    if orig_encode_tiled is not None:
        vae_cls.encode_tiled = orig_encode_tiled
    delattr(vae_cls, "_qf_provenance_wrapped")
    if "_qf_orig_encode" in vae_cls.__dict__:
        delattr(vae_cls, "_qf_orig_encode")
    if "_qf_orig_encode_tiled" in vae_cls.__dict__:
        delattr(vae_cls, "_qf_orig_encode_tiled")
    return True


def _get_provenance_cond_list_class(base_cls: type) -> type:
    with _PROVENANCE_COND_LIST_LOCK:
        sub = _PROVENANCE_COND_LIST_CLASSES.get(base_cls)
        if sub is not None:
            return sub

        class _QFProvenanceCONDList(base_cls):
            _qf_provenance_cond_list_tag = "provenance"

            def process_cond(self, batch_size, **kwargs):
                res = super().process_cond(batch_size, **kwargs)
                res_cond = getattr(res, "cond", None)
                if isinstance(res_cond, (list, tuple)) and len(res_cond) == len(self.cond):
                    for src, dst in zip(self.cond, res_cond):
                        propagate_latent_provenance(src, dst)
                return res

            def concat(self, others):
                out = super().concat(others)
                if not others:
                    if isinstance(out, (list, tuple)) and len(out) == len(self.cond):
                        for src, dst in zip(self.cond, out):
                            propagate_latent_provenance(src, dst)
                    return out
                if not isinstance(out, (list, tuple)):
                    return out
                import torch  # noqa: PLC0415

                branches = [self, *others]
                for idx, dst in enumerate(out):
                    payloads = []
                    for br in branches:
                        bcond = getattr(br, "cond", None)
                        if isinstance(bcond, (list, tuple)) and idx < len(bcond):
                            payloads.append(_PROVENANCE_REGISTRY.lookup_payload(bcond[idx]))
                        else:
                            payloads.append(None)
                    if any(p is None for p in payloads):
                        if any(p is not None for p in payloads):
                            _cfg._log.warning(
                                "qf_cond_select: CFG ref_latents[%d] provenance missing on one or more branches; "
                                "keeping full reference tokens for this slot.",
                                idx,
                            )
                        continue
                    p0 = payloads[0]
                    if all(p is p0 for p in payloads[1:]):
                        _PROVENANCE_REGISTRY.bind_payload(dst, p0)
                        continue
                    matched = True
                    for p in payloads[1:]:
                        if tuple(p.luma_u8.shape) != tuple(p0.luma_u8.shape) or not bool(
                            torch.equal(p.luma_u8, p0.luma_u8)
                        ):
                            matched = False
                            break
                    if matched:
                        _PROVENANCE_REGISTRY.bind_payload(dst, p0)
                    else:
                        _cfg._log.warning(
                            "qf_cond_select: CFG ref_latents[%d] provenance differs across branches; "
                            "keeping full reference tokens for this slot.",
                            idx,
                        )
                return out

        _QFProvenanceCONDList.__name__ = f"_QFProvenance{base_cls.__name__}"
        _PROVENANCE_COND_LIST_CLASSES[base_cls] = _QFProvenanceCONDList
        return _QFProvenanceCONDList


def wrap_provenance_cond_list(cond_list: Any) -> Any:
    """Wrap a ComfyUI CONDList so process_cond and concat propagate latent provenance."""
    if cond_list is None or not hasattr(cond_list, "cond"):
        return cond_list
    if getattr(cond_list, "_qf_provenance_cond_list_tag", None) == "provenance":
        return cond_list
    sub_cls = _get_provenance_cond_list_class(type(cond_list))
    return sub_cls(cond_list.cond)


def resolve_loader_h3_schedule(num_steps: int | None, last_sigma: float | None) -> tuple[str, int]:
    """Choose optimal (schedule_mode, dense_tail_steps) for H3 video Loader refs_speedup."""
    if last_sigma is not None and float(last_sigma) > _cfg._TERMINAL_SIGMA_EPS:
        return ("static", 0)
    n = int(num_steps or 0)
    if n >= _cfg._H3_LOADER_TAIL2_MIN_STEPS:
        return ("prefix_sparse_tail_full", 2)
    if n >= _cfg._H3_LOADER_TAIL1_MIN_STEPS:
        return ("prefix_sparse_tail_full", 1)
    return ("static", 0)


def build_loader_default_attachment(
    *,
    is_video_model: bool,
    num_steps: int | None = None,
    last_sigma: float | None = None,
    supports_audio: bool | None = None,
    has_exact_prefix_cache: bool = False,
) -> _cfg.CondSelectAttachment:
    """Synthesize Loader refs_speedup=True default attachment using VAE provenance auto-binding."""
    sched_mode, dts = _cfg.resolve_loader_cond_select_schedule(
        num_steps,
        last_sigma,
        is_video_model=is_video_model,
        has_exact_prefix_cache=has_exact_prefix_cache,
    )
    enable_audio = bool(is_video_model) if supports_audio is None else bool(supports_audio)
    audio_cfg = _cfg._audio_mod().AudioSelectConfig(enabled=True) if enable_audio else None
    cfg = _cfg.ConditionSelectConfig(
        enabled=True,
        provider="native_mb",
        mode="threshold",
        tau_m=_cfg.DEFAULT_TAU_M,
        tau_r=_cfg.DEFAULT_IMAGE_TAU_R,
        image_tau_r=_cfg.DEFAULT_IMAGE_TAU_R,
        target_drop_ratio=None,
        schedule_mode=sched_mode,
        dense_tail_steps=dts,
        select_vlm_vision=False,
        audio=audio_cfg,
    )
    return _cfg.CondSelectAttachment(config=cfg, auto_bind=True)


def build_cond_select_schedule_dict(cfg: _cfg.ConditionSelectConfig) -> dict[str, Any] | None:
    """Return engine wire cond_select_schedule dict when non-default, else None."""
    if cfg.schedule_mode == "static" and cfg.dense_tail_steps == 0:
        return None
    return {
        "mode": cfg.schedule_mode,
        "dense_tail_steps": int(cfg.dense_tail_steps),
    }


def _resolve_h3_audio_frame_count(adims: Any, cond_idx: int, *, strict: bool) -> int | None:
    if len(adims) != 4:
        if strict:
            raise ValueError(f"av_conds[{cond_idx}] audio_latent_dims must be 4-D, got {adims!r}")
        return None
    return int(adims[3])


def _resolve_ltx25_audio_frame_count(adims: Any, cond_idx: int, *, strict: bool) -> int | None:
    if len(adims) == 3:
        return int(adims[1])
    if len(adims) == 4:
        return int(adims[2])
    if strict:
        raise ValueError(f"av_conds[{cond_idx}] audio_latent_dims must be 3-D or 4-D, got {adims!r}")
    return None


def _apply_audio_cond_select_entries(
    attachment: _cfg.CondSelectAttachment,
    conds: list[dict[str, Any]],
    audio_indices: list[int],
    *,
    audio_orig_latents: list[Any] | tuple[Any, ...] | None,
    engine_supports_audio: bool,
    frame_dim_resolver: Any,
    content_fp_fn: Any = None,
    warn_unsupported_fn: Any = None,
) -> tuple[bool, list[int], int, int]:
    """Shared audio condition-selection entry populator for H3 and LTX-2.5 av_conds."""
    any_audio_masked = False
    audio_masked_indices: list[int] = []
    audio_ref_tokens = 0
    audio_kept_tokens = 0
    audio_cfg = attachment.config.audio
    has_audio_inputs = (attachment.reference_audio is not None) or (attachment.custom_audio_keep_mask is not None)
    if not audio_indices or audio_cfg is None or not audio_cfg.enabled:
        return False, [], 0, 0
    if attachment.auto_bind:
        if not engine_supports_audio:
            if callable(warn_unsupported_fn):
                warn_unsupported_fn()
            else:
                _cfg._warn_audio_cond_select_unsupported_once()
            return False, [], 0, 0
        audio_mod = _cfg._audio_mod()
        aorig_list = list(audio_orig_latents or ())
        for pos, cond_idx in enumerate(audio_indices):
            orig_alat = aorig_list[pos] if pos < len(aorig_list) else None
            fp = content_fp_fn(orig_alat) if (callable(content_fp_fn) and orig_alat is not None) else None
            prov_pair = (
                audio_mod.lookup_audio_latent_provenance(orig_alat, content_fp=fp)
                if (orig_alat is not None or fp is not None)
                else None
            )
            if prov_pair is None:
                _cfg._log.warning(
                    "qf_cond_select: refs_speedup could not find audio VAE provenance for av_conds[%d]; "
                    "keeping full reference audio for this item.",
                    cond_idx,
                )
                continue
            ta = frame_dim_resolver(conds[cond_idx]["audio_latent_dims"], cond_idx, strict=False)
            if ta is None:
                continue
            if ta <= 0 or ta > _cfg.MAX_COND_KEEP_TOKENS:
                raise ValueError(f"av_conds[{cond_idx}] audio frame count {ta} out of bounds")
            keep_audio = audio_mod.compute_audio_entry_mask(attachment, ta, prov_pair, None)
            conds[cond_idx]["audio_keep_mask_b64"] = _cfg.encode_keep_mask_b64(keep_audio)
            any_audio_masked = True
            audio_masked_indices.append(cond_idx)
            audio_ref_tokens += ta
            audio_kept_tokens += int(keep_audio.sum().item())
    elif has_audio_inputs:
        audio_mod = _cfg._audio_mod()
        aud_sources = _mb._split_per_audio_cond_sources(
            attachment.reference_audio, len(audio_indices), "reference_audio"
        )
        amsk_sources = _mb._split_per_audio_cond_sources(
            attachment.custom_audio_keep_mask, len(audio_indices), "custom_audio_keep_mask"
        )
        for pos, cond_idx in enumerate(audio_indices):
            ta = frame_dim_resolver(conds[cond_idx]["audio_latent_dims"], cond_idx, strict=True)
            if ta is None or ta <= 0 or ta > _cfg.MAX_COND_KEEP_TOKENS:
                raise ValueError(f"av_conds[{cond_idx}] audio frame count {ta} out of bounds")
            keep_audio = audio_mod.compute_audio_entry_mask(
                attachment, ta, aud_sources[pos], amsk_sources[pos]
            )
            conds[cond_idx]["audio_keep_mask_b64"] = _cfg.encode_keep_mask_b64(keep_audio)
            any_audio_masked = True
            audio_masked_indices.append(cond_idx)
            audio_ref_tokens += ta
            audio_kept_tokens += int(keep_audio.sum().item())
    return any_audio_masked, audio_masked_indices, audio_ref_tokens, audio_kept_tokens


def build_av_cond_select_plan(
    attachment: _cfg.CondSelectAttachment | None,
    conds: list[dict[str, Any]],
    *,
    patch_hw: tuple[int, int],
    temporal_grid: tuple[int, int | None] | None = _cfg.MINIMAX_H3_TEMPORAL_GRID,
    text_token_tags: Any = None,
    allow_text_select: bool = True,
    expected_text_len: int | None = None,
    visual_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    audio_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    engine_supports_audio: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Populate keep_mask_b64 / audio_keep_mask_b64 onto av_conds and return (text_keep_plan, cond_select_schedule)."""
    if attachment is None or not attachment.config.enabled:
        return None, None
    cfg = attachment.config
    visual_indices = [
        idx for idx, c in enumerate(conds)
        if isinstance(c, dict) and c.get("kind") != "audio" and "latent_dims" in c
    ]
    audio_indices = [
        idx for idx, c in enumerate(conds)
        if isinstance(c, dict) and c.get("kind") in ("audio", "video_audio") and "audio_latent_dims" in c
    ]
    has_visual_inputs = (attachment.reference_pixels is not None) or (attachment.custom_keep_mask is not None)
    has_audio_inputs = (attachment.reference_audio is not None) or (attachment.custom_audio_keep_mask is not None)

    vlm_masks: list[Any] = []
    any_visual_masked = False
    visual_masked_indices: list[int] = []
    total_ref_tokens = 0
    total_kept_tokens = 0
    if visual_indices:
        if attachment.auto_bind or has_visual_inputs or not has_audio_inputs:
            ph, pw = int(patch_hw[0]), int(patch_hw[1])
            if attachment.auto_bind:
                orig_list = list(visual_orig_latents or ())
                px_sources = [
                    lookup_latent_provenance(orig_list[pos]) if pos < len(orig_list) else None
                    for pos in range(len(visual_indices))
                ]
                msk_sources = [None] * len(visual_indices)
            else:
                is_videos = [int(conds[idx]["latent_dims"][2]) > 1 for idx in visual_indices]
                px_sources = _mb._split_per_cond_sources(attachment.reference_pixels, len(visual_indices), is_videos, "reference_pixels")
                msk_sources = _mb._split_per_cond_sources(attachment.custom_keep_mask, len(visual_indices), is_videos, "custom_keep_mask")
            for pos, cond_idx in enumerate(visual_indices):
                if attachment.auto_bind and px_sources[pos] is None:
                    _cfg._log.warning(
                        "qf_cond_select: refs_speedup could not find VAE pixel provenance for av_conds[%d]; "
                        "keeping full reference tokens for this item.",
                        cond_idx,
                    )
                    continue
                dims = conds[cond_idx]["latent_dims"]
                t_tok = int(dims[2])
                h_tok = int(dims[3]) // ph
                w_tok = int(dims[4]) // pw
                orig_grid = (t_tok, h_tok, w_tok)
                orig_count = t_tok * h_tok * w_tok
                if orig_count <= 0 or orig_count > _cfg.MAX_COND_KEEP_TOKENS:
                    raise ValueError(f"av_conds[{cond_idx}] token count {orig_count} out of bounds")
                if attachment.auto_bind and _qf_anchor.is_small_ref_exempt(
                    orig_grid, _qf_ycbcra.provenance_pixel_hw(px_sources[pos])
                ):
                    total_ref_tokens += orig_count
                    total_kept_tokens += orig_count
                    continue
                t_grid = _cfg.IMAGE_TEMPORAL_GRID if t_tok == 1 else temporal_grid
                keep_mask, vlm_mask = _mb._compute_entry_mask(
                    attachment, orig_grid, px_sources[pos], msk_sources[pos], temporal_grid=t_grid
                )
                if len(visual_indices) >= 2:
                    keep_mask = _qf_anchor.enforce_multi_ref_min_keep_quota(
                        keep_mask, num_refs=len(visual_indices)
                    )
                conds[cond_idx]["keep_mask_b64"] = _cfg.encode_keep_mask_b64(keep_mask)
                any_visual_masked = True
                visual_masked_indices.append(cond_idx)
                total_ref_tokens += orig_count
                total_kept_tokens += int(keep_mask.sum().item())
                if vlm_mask is not None:
                    vlm_masks.append(vlm_mask)
    elif cfg.provider == "custom_mask" and attachment.custom_keep_mask is None and attachment.custom_audio_keep_mask is None:
        raise ValueError("qf_cond_select: custom_mask provider requires custom_keep_mask or custom_audio_keep_mask (MASK); latent fallback is forbidden")

    any_audio_masked, audio_masked_indices, audio_ref_toks, audio_kept_toks = (
        _apply_audio_cond_select_entries(
            attachment,
            conds,
            audio_indices,
            audio_orig_latents=audio_orig_latents,
            engine_supports_audio=engine_supports_audio,
            frame_dim_resolver=_resolve_h3_audio_frame_count,
        )
    )
    total_ref_tokens += audio_ref_toks
    total_kept_tokens += audio_kept_toks

    text_plan = None
    if cfg.select_vlm_vision and allow_text_select and text_token_tags is not None and vlm_masks:
        text_plan = _mb._derive_text_keep_plan(text_token_tags, vlm_masks, expected_text_len)
    if not any_visual_masked and not any_audio_masked and text_plan is None:
        return None, None
    if attachment.auto_bind and text_plan is None and total_ref_tokens > 0:
        dropped_tokens = total_ref_tokens - total_kept_tokens
        if dropped_tokens <= 0 or (dropped_tokens / float(total_ref_tokens)) < _cfg._AUTO_BIND_MIN_DROP_FRAC:
            for cond_idx in visual_masked_indices:
                conds[cond_idx].pop("keep_mask_b64", None)
            for cond_idx in audio_masked_indices:
                conds[cond_idx].pop("audio_keep_mask_b64", None)
            return None, None
    sched = build_cond_select_schedule_dict(cfg)
    return text_plan, sched


def apply_h3_av_cond_select(
    opts: dict[str, Any],
    *,
    attachment: _cfg.CondSelectAttachment | None,
    conds: list[dict[str, Any]],
    patch_hw: tuple[int, int],
    temporal_grid: tuple[int, int | None] | None,
    text_token_tags: Any,
    min_ctx_seq: int | None,
    max_ctx_seq: int,
    warn_mismatch_fn: Any = None,
    visual_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    audio_orig_latents: list[Any] | tuple[Any, ...] | None = None,
    engine_supports_audio: bool = True,
) -> None:
    """Shared session-begin wiring populating keep_mask_b64, audio_keep_mask_b64, text_keep_plan, and cond_select_schedule."""
    if attachment is None or not attachment.config.enabled:
        return
    allow_text_select = min_ctx_seq is None or int(min_ctx_seq) == int(max_ctx_seq)
    if not allow_text_select and attachment.config.select_vlm_vision and callable(warn_mismatch_fn):
        warn_mismatch_fn(min_ctx_seq, max_ctx_seq)
    text_plan, sched = build_av_cond_select_plan(
        attachment,
        conds,
        patch_hw=patch_hw,
        temporal_grid=temporal_grid,
        text_token_tags=text_token_tags,
        allow_text_select=allow_text_select,
        expected_text_len=max_ctx_seq,
        visual_orig_latents=visual_orig_latents,
        audio_orig_latents=audio_orig_latents,
        engine_supports_audio=engine_supports_audio,
    )
    if text_plan is not None:
        opts["text_keep_plan"] = text_plan
    if sched is not None:
        opts["cond_select_schedule"] = sched


def apply_ltx25_cond_select(
    opts: dict[str, Any],
    *,
    attachment: _cfg.CondSelectAttachment | None,
    frame_t_scales: list[float] | tuple[float, ...] | None = None,
    frozen_video_latent: Any = None,
    ref_audio_tokens: Any = None,
    engine_supports_v030: bool = True,
) -> None:
    """Populate LTX-2.5 av_conds[].audio_keep_mask_b64, step_ref_keep_masks, and cond_select_schedule."""
    if attachment is None or not attachment.config.enabled:
        return
    if not engine_supports_v030:
        if attachment.auto_bind:
            _cfg._warn_ltx25_cond_select_unsupported_once()
            return
        raise RuntimeError(
            "QuantFuncConditionSelect: QuantFunc PC Engine >= 0.0.30 is required for LTX-2.5 condition selection."
        )
    cfg = attachment.config
    if (
        cfg.provider == "custom_mask"
        and attachment.custom_keep_mask is None
        and attachment.custom_audio_keep_mask is None
    ):
        raise ValueError(
            "qf_cond_select: custom_mask provider requires custom_keep_mask or custom_audio_keep_mask (MASK); "
            "latent fallback is forbidden"
        )

    conds = opts.get("av_conds") if isinstance(opts.get("av_conds"), list) else []
    audio_indices = [
        idx for idx, c in enumerate(conds)
        if isinstance(c, dict) and c.get("kind") == "audio" and "audio_latent_dims" in c
    ]
    audio_mod = _cfg._audio_mod()
    any_audio_masked, audio_masked_indices, total_ref_tokens, total_kept_tokens = (
        _apply_audio_cond_select_entries(
            attachment,
            conds,
            audio_indices,
            audio_orig_latents=([ref_audio_tokens] if ref_audio_tokens is not None else ()),
            engine_supports_audio=engine_supports_v030,
            frame_dim_resolver=_resolve_ltx25_audio_frame_count,
            content_fp_fn=audio_mod.compute_ltx_audio_fingerprint,
            warn_unsupported_fn=_cfg._warn_ltx25_cond_select_unsupported_once,
        )
    )

    strict_frozen_frames = 0
    for sc in frame_t_scales or ():
        if float(sc) == 0.0:
            strict_frozen_frames += 1
        else:
            break

    has_visual_inputs = (attachment.reference_pixels is not None) or (attachment.custom_keep_mask is not None)
    has_audio_inputs = (attachment.reference_audio is not None) or (attachment.custom_audio_keep_mask is not None)
    step_ref_mask: dict[str, Any] | None = None
    if (
        strict_frozen_frames > 0
        and frozen_video_latent is not None
        and getattr(frozen_video_latent, "ndim", 0) == 5
        and int(frozen_video_latent.shape[2]) == strict_frozen_frames
        and (attachment.auto_bind or has_visual_inputs or not has_audio_inputs)
    ):
        if attachment.auto_bind:
            vid_fp = compute_video_prefix_fingerprint(frozen_video_latent)
            px_src = lookup_latent_provenance(frozen_video_latent, content_fp=vid_fp)
            msk_src = None
            if px_src is None:
                _cfg._log.warning(
                    "qf_cond_select: refs_speedup could not find video VAE pixel provenance for LTX-2.5 "
                    "frozen prefix (%d frame(s)); keeping full frozen video tokens.",
                    strict_frozen_frames,
                )
        else:
            px_src = _mb._split_per_cond_sources(
                attachment.reference_pixels, 1, [strict_frozen_frames > 1], "reference_pixels"
            )[0]
            msk_src = _mb._split_per_cond_sources(
                attachment.custom_keep_mask, 1, [strict_frozen_frames > 1], "custom_keep_mask"
            )[0]
        if not attachment.auto_bind or px_src is not None:
            h_tok = int(frozen_video_latent.shape[3])
            w_tok = int(frozen_video_latent.shape[4])
            orig_grid = (strict_frozen_frames, h_tok, w_tok)
            orig_tokens = strict_frozen_frames * h_tok * w_tok
            if orig_tokens <= 0 or orig_tokens > _cfg.MAX_STEP_REF_MASK_TOKENS:
                raise ValueError(
                    f"LTX-2.5 frozen prefix token count {orig_tokens} exceeds cap {_cfg.MAX_STEP_REF_MASK_TOKENS}"
                )
            t_grid = _cfg.IMAGE_TEMPORAL_GRID if strict_frozen_frames == 1 else _cfg.LTX25_TEMPORAL_GRID
            keep_mask, _ = _mb._compute_entry_mask(
                attachment, orig_grid, px_src, msk_src, temporal_grid=t_grid
            )
            step_ref_mask = {
                "orig_tokens": orig_tokens,
                "keep_mask_b64": _cfg.encode_keep_mask_b64(keep_mask),
            }
            total_ref_tokens += orig_tokens
            total_kept_tokens += int(keep_mask.sum().item())

    if not any_audio_masked and step_ref_mask is None:
        return
    if attachment.auto_bind and total_ref_tokens > 0:
        dropped_tokens = total_ref_tokens - total_kept_tokens
        if dropped_tokens <= 0 or (dropped_tokens / float(total_ref_tokens)) < _cfg._AUTO_BIND_MIN_DROP_FRAC:
            for cond_idx in audio_masked_indices:
                conds[cond_idx].pop("audio_keep_mask_b64", None)
            return
    if step_ref_mask is not None:
        opts["step_ref_keep_masks"] = [step_ref_mask]
    sched = build_cond_select_schedule_dict(cfg)
    if sched is not None:
        opts["cond_select_schedule"] = sched


def build_step_ref_select_plan(
    attachment: _cfg.CondSelectAttachment | None,
    ref_latents: list[Any] | tuple[Any, ...],
    *,
    ref_patch_size: int = 1,
    patch_hw: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any] | None] | None, dict[str, Any] | None]:
    """Build step_ref_keep_masks and cond_select_schedule for step-ref models."""
    if attachment is None or not attachment.config.enabled:
        return None, None
    cfg = attachment.config
    if cfg.provider == "custom_mask" and attachment.custom_keep_mask is None:
        raise ValueError(
            "qf_cond_select: custom_mask provider requires custom_keep_mask (MASK); latent fallback is forbidden"
        )
    if patch_hw is not None:
        ph, pw = int(patch_hw[0]), int(patch_hw[1])
    else:
        ps = int(ref_patch_size)
        ph, pw = ps, ps
    if ph <= 0 or pw <= 0:
        raise ValueError(f"qf_cond_select: ref_patch_size/patch_hw must be positive, got ({ph}, {pw})")
    refs = list(ref_latents or ())
    if not refs:
        return None, None
    n_refs = len(refs)
    if attachment.auto_bind:
        px_sources = [lookup_latent_provenance(ref) for ref in refs]
        msk_sources = [None] * n_refs
    else:
        is_videos = [False] * n_refs
        px_sources = _mb._split_per_cond_sources(attachment.reference_pixels, n_refs, is_videos, "reference_pixels")
        msk_sources = _mb._split_per_cond_sources(attachment.custom_keep_mask, n_refs, is_videos, "custom_keep_mask")

    out_masks: list[dict[str, Any] | None] = []
    any_masked = False
    total_ref_tokens = 0
    total_kept_tokens = 0
    for idx, ref in enumerate(refs):
        if attachment.auto_bind and px_sources[idx] is None:
            _cfg._log.warning(
                "qf_cond_select: refs_speedup could not find VAE pixel provenance for ref_latents[%d]; "
                "keeping full reference tokens for this slot.",
                idx,
            )
            out_masks.append(None)
            continue
        rh, rw = int(ref.shape[-2]), int(ref.shape[-1])
        th = (rh + ph - 1) // ph
        tw = (rw + pw - 1) // pw
        orig_tokens = th * tw
        if orig_tokens <= 0 or orig_tokens > _cfg.MAX_STEP_REF_MASK_TOKENS:
            raise ValueError(
                f"step_ref_keep_masks[{idx}] token count {orig_tokens} exceeds cap {_cfg.MAX_STEP_REF_MASK_TOKENS}"
            )
        if attachment.auto_bind and _qf_anchor.is_small_ref_exempt(
            (1, th, tw), _qf_ycbcra.provenance_pixel_hw(px_sources[idx])
        ):
            out_masks.append(None)
            total_ref_tokens += orig_tokens
            total_kept_tokens += orig_tokens
            continue
        keep_mask, _ = _mb._compute_entry_mask(
            attachment, (1, th, tw), px_sources[idx], msk_sources[idx], temporal_grid=_cfg.IMAGE_TEMPORAL_GRID
        )
        if n_refs >= 2:
            keep_mask = _qf_anchor.enforce_multi_ref_min_keep_quota(keep_mask, num_refs=n_refs)
        out_masks.append({"orig_tokens": orig_tokens, "keep_mask_b64": _cfg.encode_keep_mask_b64(keep_mask)})
        any_masked = True
        total_ref_tokens += orig_tokens
        total_kept_tokens += int(keep_mask.sum().item())
    if not any_masked:
        return None, None
    if attachment.auto_bind and total_ref_tokens > 0:
        dropped_tokens = total_ref_tokens - total_kept_tokens
        if dropped_tokens <= 0 or (dropped_tokens / float(total_ref_tokens)) < _cfg._AUTO_BIND_MIN_DROP_FRAC:
            return None, None
    return out_masks, build_cond_select_schedule_dict(cfg)


def build_step_ref_session_opts(
    attachment: _cfg.CondSelectAttachment | None,
    ref_latents: list[Any] | tuple[Any, ...] | None,
    *,
    ref_patch_size: int = 1,
    patch_hw: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build session-options dict fragment for step-ref models."""
    if attachment is None or not attachment.config.enabled:
        return {}
    masks, sched = build_step_ref_select_plan(
        attachment, ref_latents or (), ref_patch_size=ref_patch_size, patch_hw=patch_hw
    )
    extra: dict[str, Any] = {}
    if masks is not None:
        extra["step_ref_keep_masks"] = masks
    if sched is not None:
        extra["cond_select_schedule"] = sched
    return extra


def _release_cond_select_caches(_ctx: Any = None) -> int:
    n = _cfg._clear_cond_select_cache()
    _PROVENANCE_REGISTRY.clear()
    return n


_qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_cond_select.caches",
    offload_vram=None,
    release_all=_release_cond_select_caches,
    holds_gpu_resources=False,
    symbols=("_COND_SELECT_MASK_CACHE", "_PROVENANCE_REGISTRY"),
)
