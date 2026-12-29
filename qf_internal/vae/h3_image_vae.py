"""L2 H3 VAE submodule `h3_image_vae`."""
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from ..capi import abi_helpers as _cabi
import gc
import hashlib
import json
import math
import os
import stat
import sys
import threading
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import _facade as _qf_fac_vae
from ..runtime_policy import _engine_facade as qfe
_log = qfe.logger(__name__)
_console_safe_methods = qfe.console_safe_methods
try:
    import folder_paths as _folder_paths
except Exception:  # noqa: BLE001
    _folder_paths = None
try:
    _qfmg = _qf_fac_vae.import_root_module("qf_multigpu", __name__)
except Exception:  # noqa: BLE001
    _qfmg = None
from . import tile_algebra as _qf_tile_alg

from . import h3_audio_vae as _h3a
from . import h3_video_vae as _h3v

_VALID_VAE_OUTPUT_DTYPES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
}
_TORCH_UINT8 = getattr(torch, "uint8", None)
if _TORCH_UINT8 is not None:
    _VALID_VAE_OUTPUT_DTYPES["uint8"] = _TORCH_UINT8
    _VALID_VAE_OUTPUT_DTYPES["u8"] = _TORCH_UINT8
_VAE_ENV_OUTPUT_DTYPE = "QF_VAE_OUTPUT_DTYPE"
_IN_VRAM_PRESSURE_VAE_SWEEP = ContextVar("qf_in_vram_pressure_vae_sweep", default=False)


@contextmanager
def _vram_pressure_vae_sweep_scope():
    """Mark a CUDA VRAM-pressure dead-VAE sweep so 1 MRU reloadable handle can soft-offload instead of destroy."""
    token = _IN_VRAM_PRESSURE_VAE_SWEEP.set(True)
    try:
        yield
    finally:
        _IN_VRAM_PRESSURE_VAE_SWEEP.reset(token)


def _is_host_ram_healthy_for_mru_vae():
    """Return True iff host RAM has enough headroom to retain 1 passive-GC MRU warm VAE backup."""
    headroom = int(_h3a._VAE_MRU_MIN_HOST_RAM_HEADROOM_BYTES)
    cmm_mem = sys.modules.get("comfy.memory_management")
    if cmm_mem is not None:
        try:
            raw_hr = int(getattr(cmm_mem, "RAM_CACHE_HEADROOM", 0) or 0)
            if raw_hr > headroom:
                headroom = raw_hr
        except Exception:  # noqa: BLE001
            pass
    avail = None
    cmm_mod = sys.modules.get("comfy.model_management")
    if cmm_mod is not None and callable(getattr(cmm_mod, "get_free_memory", None)):
        try:
            raw_avail = cmm_mod.get_free_memory(torch.device("cpu"))
            if isinstance(raw_avail, (int, float)) and not isinstance(raw_avail, bool) and math.isfinite(raw_avail):
                avail = max(0, int(raw_avail))
        except Exception:  # noqa: BLE001
            avail = None
    if avail is None:
        try:
            from ..introspection import telemetry as _qf_tel  # noqa: PLC0415
            ram_info = _qf_tel._read_host_ram_readonly()  # noqa: SLF001
            eff = ram_info.get("effective_available_bytes") if isinstance(ram_info, dict) else None
            if isinstance(eff, int) and not isinstance(eff, bool):
                avail = max(0, eff)
        except Exception:  # noqa: BLE001
            avail = None
    if avail is None:
        return False
    return avail >= headroom


def _is_multiframe_latent_shape(shape):
    """Return True for unknown shape or 5-D multi-frame video latents [B, C, T>1, H, W]."""
    return shape is None or (len(shape) == 5 and int(shape[2]) > 1)


def _wait_if_vae_key_sweeping_locked(ckey):
    """Block other threads until an in-flight MRU soft-offload/retire on ckey finishes (caller holds _VAE_CACHE_LOCK)."""
    tid = threading.get_ident()
    while _h3a._VAE_SWEEPING_KEYS.get(ckey) not in (None, tid):
        _h3a._VAE_SWEEP_COND.wait()


def _resolve_vae_output_dtype(vae_options, default_dtype):
    """Resolve optional VAE decode output_dtype ('fp32'/'fp16'/'uint8') via vae_options or env."""
    raw = None
    if isinstance(vae_options, Mapping) and "output_dtype" in vae_options:
        cand = vae_options["output_dtype"]
        if cand is not None:
            raw = cand
    if raw is None:
        env_raw = os.environ.get(_VAE_ENV_OUTPUT_DTYPE)
        if env_raw is None or env_raw == "":
            return default_dtype
        raw = env_raw
    if isinstance(raw, torch.dtype) and raw in (torch.float32, torch.float16, torch.uint8):
        return raw
    if isinstance(raw, str):
        resolved = _VALID_VAE_OUTPUT_DTYPES.get(raw.strip().lower())
        if resolved is not None:
            return resolved
    raise ValueError(
        f"QuantFuncH3VAE: invalid output_dtype {raw!r}; expected 'fp32', 'fp16', or 'uint8'"
    )


def _is_hard_release_all_active():
    """Delegate hard-release check to single-source unload_node.is_hard_release_all_active()."""
    unload_mod = _qf_fac_vae.loaded_submodule("qf_unload", __package__) or _qf_fac_vae.loaded_internal_submodule(
        "nodes.unload_node", __package__
    )
    fn = getattr(unload_mod, "is_hard_release_all_active", None) if unload_mod is not None else None
    if callable(fn):
        return bool(fn())
    return bool(qfe is not None and callable(getattr(qfe, "in_unload_all_models", None)) and qfe.in_unload_all_models())


def _convert_vae_output_tensor(tensor, device, dtype):
    """Convert decoded VAE tensor to target device/dtype with [0,1]->[0,255] uint8 scaling."""
    if dtype == torch.uint8 and tensor.is_floating_point():
        return (tensor.float().clamp(0.0, 1.0) * 255.0).round().to(device=device, dtype=torch.uint8)
    return tensor.to(device=device, dtype=dtype)


def _describe_native_vae_compute_dtype(model, target_device, target_dtype, requested_dtype):
    """Report actual native C++ VAE compute dtype ('bf16' on SM80+, 'fp16' on SM75) separately from py_dtype."""
    if not getattr(model, "_qf_is_native_vae", False):
        return "n/a"
    req_norm = str(requested_dtype).strip().lower()
    if req_norm != "auto":
        return {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}.get(target_dtype, str(target_dtype))
    dev = torch.device(target_device)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            major, _minor = torch.cuda.get_device_capability(dev)
            return "bf16" if int(major) >= 8 else "fp16"
        except Exception:  # noqa: BLE001
            return "auto"
    return "fp32"


def _get_comfy_vae_classes():
    """Lazily build and cache ComfyUI-facing subclasses decorated with @console_safe_methods."""
    pass  # mutated on owning module
    if _h3a._COMFY_CLASSES_CACHE is not None:
        return _h3a._COMFY_CLASSES_CACHE
    with _h3a._COMFY_CLASSES_LOCK:
        if _h3a._COMFY_CLASSES_CACHE is not None:
            return _h3a._COMFY_CLASSES_CACHE
        import comfy.model_management as mm  # noqa: PLC0415
        import comfy.model_patcher as mp  # noqa: PLC0415
        import comfy.sd as csd  # noqa: PLC0415
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # noqa: PLC0415

        @_console_safe_methods
        class _QuantFunc36LVideoVAE(MiniMaxH3VideoVAE):
            """Subclass of ComfyUI MiniMaxH3VideoVAE with L2-friendly 2D+T batch decode & zero wasted init."""

            comfy_has_chunked_io = True
            _qf_is_minimax_h3_video_vae = True

            def __init__(self, spec, target_dtype, attention_mode, sd, *, defer_encoder=False):
                # Initialize nn.Module directly (bypassing MiniMaxH3VideoVAE.__init__'s unused upstream decoder
                # & unconditional EncoderFCN3D allocation) while preserving full MiniMaxH3VideoVAE contract.
                nn.Module.__init__(self)
                defaults = _h3a._minimax_h3_defaults()
                self.arch = spec.arch
                self.spec = spec
                self.vae_ratio = int(spec.vae_ratio)
                self.vae_ratio_t = int(spec.vae_ratio_t)
                self.latent_channels = int(spec.latent_channels)
                self.out_channels = int(spec.out_channels)
                if self.vae_ratio_t == 1:
                    self.clip_length = 1
                    self.token_drop = 0
                    self.frame_pre_padding = 0
                    self.tokens_chunk_size = 1
                    self.token_overlap = 0
                    self.frame_overlap = 0
                    self.time_block = 1
                else:
                    self.clip_length = int(defaults["clip_length"])
                    self.token_drop = int(defaults["token_drop"])
                    self.frame_pre_padding = (-self.clip_length) % self.vae_ratio_t
                    self.tokens_chunk_size = int(math.ceil(self.clip_length / self.vae_ratio_t))
                    self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
                    self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)
                    self.time_block = self.tokens_chunk_size
                self.noncausal = False
                self.still_frame = None
                self.tiling = True
                self.tile_size = int(defaults["tile_size"])
                self.tile_overlap_min = int(defaults["tile_overlap_min"])
                self.attention_mode = attention_mode
                self.compute_dtype = target_dtype
                self.has_encoder = bool(spec.has_encoder)
                self._tile_batch_override = None
                self._t_batch_override = None
                self._vram_override = None
                self._encoder_lock = threading.Lock()
                self._qf_patchers = weakref.WeakSet()

                self.decoder = _h3v._QuantFunc36LDecoder(spec, target_dtype, attention_mode, sd)
                self._proj_out_fp32 = bool(self.decoder._proj_out_fp32)

                has_pqc_b = f"{spec.post_quant_conv_prefix}post_quant_conv.bias" in sd
                self.post_quant_conv = nn.Conv3d(
                    self.latent_channels, self.latent_channels, 1, bias=has_pqc_b, dtype=target_dtype
                )
                _h3v._load_conv3d_1x1_from_sd(
                    self.post_quant_conv, sd, spec.post_quant_conv_prefix, "post_quant_conv", target_dtype
                )

                if self.has_encoder and int((spec.encoder_config or {}).get("conv_in_ndim", 5)) == 4:
                    self.encoder = None
                    self.quant_conv = None
                elif self.has_encoder and not defer_encoder:
                    self.encoder, self.quant_conv = _h3v._build_and_load_h3_encoder(spec, sd, target_dtype)
                else:
                    self.encoder = None
                    self.quant_conv = None

                self.register_buffer("latents_mean", torch.tensor(spec.latents_mean, dtype=torch.float32))
                self.register_buffer("latents_std", torch.tensor(spec.latents_std, dtype=torch.float32))
                self.register_buffer(
                    "pixel_mean",
                    torch.tensor(defaults["pixel_mean"], dtype=torch.float32).view(1, 3, 1, 1, 1),
                    persistent=False,
                )
                self.register_buffer(
                    "pixel_std",
                    torch.tensor(defaults["pixel_std"], dtype=torch.float32).view(1, 3, 1, 1, 1),
                    persistent=False,
                )

            def decode_output_shape(self, input_shape):
                return _h3v._h3_decode_output_shape(
                    input_shape,
                    latent_channels=self.latent_channels,
                    out_channels=self.out_channels,
                    time_block=self.time_block,
                    vae_ratio_t=self.vae_ratio_t,
                    vae_ratio=self.vae_ratio,
                )

            def _apply(self, fn, recurse=True):
                return _h3v._apply_with_fp32_guard(self, super()._apply, fn, recurse, self.decoder.proj_out)

            def _ensure_encoder(self, target_device=None):
                return _h3v._ensure_h3_encoder(self, target_device=target_device)

            def _encode_moments(self, x):
                dev, dt = _h3v._resolve_encode_target(self, x, device=None)
                self._ensure_encoder(target_device=dev)
                x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
                return _h3v._encode_moments_safe(self.encoder, self.quant_conv, x_in)

            def _decode_pixels(self, z, *, first_token_only=False):
                z_pqc = F.conv3d(
                    z,
                    self.post_quant_conv.weight.to(device=z.device, dtype=z.dtype),
                    None if self.post_quant_conv.bias is None else self.post_quant_conv.bias.to(device=z.device, dtype=z.dtype),
                )
                return self.decoder(z_pqc, first_token_only=first_token_only)

            def _decode_tile_groups_with_backoff(
                self, clip_tensors, y_idx, y_len, x_idx, x_len, *, first_token_only=False
            ):
                """Decode 1..t_batch temporal clips across full 2D grid with L2-friendly batching & OOM backoff."""
                device = clip_tensors[0].device
                dtype = clip_tensors[0].dtype
                b = int(clip_tensors[0].shape[0])
                t_clip = int(clip_tensors[0].shape[2])
                ny, nx = len(y_idx), len(x_idx)
                tiles_per_clip = ny * nx
                max_tile_h = max(y_len) // self.vae_ratio
                max_tile_w = max(x_len) // self.vae_ratio
                seq_len_tile = t_clip * max_tile_h * max_tile_w + 1 + self.decoder.register_count

                if self._tile_batch_override is not None:
                    tile_batch = max(1, min(_h3a._MAX_TILE_BATCH, int(self._tile_batch_override)))
                else:
                    free_v, total_v = (
                        self._vram_override if self._vram_override is not None else _h3a._query_vram_stats(device)
                    )
                    tile_batch = _h3v.plan_adaptive_tile_batch(
                        free_v, total_v, b, seq_len_tile, self.decoder.dim, self.decoder.ffn_dim, dtype
                    )

                cur_t_batch = len(clip_tensors)
                if self._t_batch_override is not None:
                    cur_t_batch = max(1, min(cur_t_batch, int(self._t_batch_override)))
                elif tile_batch <= tiles_per_clip:
                    cur_t_batch = 1
                else:
                    cur_t_batch = min(cur_t_batch, max(1, tile_batch // tiles_per_clip))
                    if seq_len_tile >= 1000 and tiles_per_clip * cur_t_batch > 8:
                        cur_t_batch = min(cur_t_batch, 2)

                while True:
                    oom_hit = False
                    oom_cls = None
                    oom_msg = ""
                    last_actual_batch = tile_batch
                    try:
                        active_clips = clip_tensors[:cur_t_batch]
                        by_shape = OrderedDict()
                        for ci, clip_z in enumerate(active_clips):
                            for i, (yp, yl) in enumerate(zip(y_idx, y_len)):
                                zy, zyl = yp // self.vae_ratio, yl // self.vae_ratio
                                for j, (xp, xl) in enumerate(zip(x_idx, x_len)):
                                    zx, zxl = xp // self.vae_ratio, xl // self.vae_ratio
                                    sl = clip_z[..., zy : zy + zyl, zx : zx + zxl]
                                    by_shape.setdefault((zyl, zxl), []).append((ci, i, j, sl))

                        results = [[[None] * nx for _ in range(ny)] for _ in range(cur_t_batch)]
                        for _shape_key, items in by_shape.items():
                            for k0 in range(0, len(items), tile_batch):
                                batch_items = items[k0 : k0 + tile_batch]
                                last_actual_batch = len(batch_items)
                                if len(batch_items) == 1:
                                    ci, i, j, sl = batch_items[0]
                                    results[ci][i][j] = (
                                        self._decode_pixels(sl, first_token_only=True)
                                        if first_token_only
                                        else self._decode_pixels(sl)
                                    )
                                else:
                                    stacked = torch.cat([it[3] for it in batch_items], dim=0)
                                    dec_batch = (
                                        self._decode_pixels(stacked, first_token_only=True)
                                        if first_token_only
                                        else self._decode_pixels(stacked)
                                    )
                                    decoded_chunks = dec_batch.chunk(len(batch_items), dim=0)
                                    for (ci, i, j, _sl), dec_t in zip(batch_items, decoded_chunks):
                                        results[ci][i][j] = dec_t
                                    del stacked, dec_batch, decoded_chunks
                        return results
                    except Exception as exc:  # noqa: BLE001
                        if not _h3a._is_oom_error(exc):
                            raise
                        oom_hit = True
                        oom_cls = type(exc)
                        oom_msg = str(exc)

                    if oom_hit:
                        gc.collect()
                        _h3a._empty_device_cache(device)
                        if cur_t_batch > 1:
                            cur_t_batch = 1
                        elif min(tile_batch, last_actual_batch) > 1:
                            tile_batch = max(1, min(tile_batch, last_actual_batch) // 2)
                        else:
                            raise oom_cls(oom_msg)

            def tiled_decode(
                self,
                z,
                *,
                tile_y_px=None,
                tile_x_px=None,
                overlap_y_px=None,
                overlap_x_px=None,
                first_token_only=False,
            ):
                height = int(z.shape[-2]) * self.vae_ratio
                width = int(z.shape[-1]) * self.vae_ratio
                ty = self.tile_size if tile_y_px is None else max(self.vae_ratio, int(tile_y_px))
                tx = self.tile_size if tile_x_px is None else max(self.vae_ratio, int(tile_x_px))
                oy = self.tile_overlap_min if overlap_y_px is None else max(0, int(overlap_y_px))
                ox = self.tile_overlap_min if overlap_x_px is None else max(0, int(overlap_x_px))
                y_idx, y_len, y_ov = _h3v._split_axis_with_zero_overlap_guard(height, ty, oy, unit=self.vae_ratio)
                x_idx, x_len, x_ov = _h3v._split_axis_with_zero_overlap_guard(width, tx, ox, unit=self.vae_ratio)
                decoded_grids = self._decode_tile_groups_with_backoff(
                    [z], y_idx, y_len, x_idx, x_len, first_token_only=first_token_only
                )
                return _h3v._stitch_2d_tile_grid(decoded_grids[0], y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width)

            def decode_temporal(
                self, z, output_buffer=None, *, tile_y_px=None, tile_x_px=None, overlap_y_px=None, overlap_x_px=None
            ):
                chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
                split_count = int(self.token_drop > 0) + 1
                if output_buffer is None:
                    output_buffer = torch.empty(
                        self.decode_output_shape(z.shape), dtype=torch.float32, device=_h3a._intermediate_device()
                    )
                pad_tokens, num_chunks = self._decode_temporal_chunks(z.shape[2])
                if pad_tokens > 0:
                    pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
                    z = torch.cat([z, pad_z], dim=2)

                height = int(z.shape[-2]) * self.vae_ratio
                width = int(z.shape[-1]) * self.vae_ratio
                ty = self.tile_size if tile_y_px is None else max(self.vae_ratio, int(tile_y_px))
                tx = self.tile_size if tile_x_px is None else max(self.vae_ratio, int(tile_x_px))
                oy = self.tile_overlap_min if overlap_y_px is None else max(0, int(overlap_y_px))
                ox = self.tile_overlap_min if overlap_x_px is None else max(0, int(overlap_x_px))
                y_idx, y_len, y_ov = _h3v._split_axis_with_zero_overlap_guard(height, ty, oy, unit=self.vae_ratio)
                x_idx, x_len, x_ov = _h3v._split_axis_with_zero_overlap_guard(width, tx, ox, unit=self.vae_ratio)

                clip_ranges = [
                    (i * self.tokens_chunk_size, i * self.tokens_chunk_size + self.tokens_chunk_size + self.token_overlap)
                    for i in range(num_chunks)
                ]
                dec = output_buffer
                dec_overlap = None
                write_pos = 0

                def _write_part(part):
                    nonlocal write_pos
                    part_frames = part.shape[2]
                    if part_frames <= 0:
                        return
                    fin = self._finalize_pixels(part)
                    copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
                    if copy_frames > 0:
                        dec[:, :, write_pos : write_pos + copy_frames, :, :].copy_(
                            fin[:, :, :copy_frames, :, :].to(device=dec.device, dtype=dec.dtype)
                        )
                        write_pos += copy_frames

                ci = 0
                while ci < num_chunks:
                    t0_base, t1_base = clip_ranges[ci]
                    base_slice = z[:, :, t0_base:t1_base, :, :]
                    base_t = base_slice.shape[2]
                    group_clips = [base_slice]
                    cj = ci + 1
                    while cj < num_chunks:
                        ts, te = clip_ranges[cj]
                        nxt = z[:, :, ts:te, :, :]
                        if nxt.shape[2] != base_t:
                            break
                        group_clips.append(nxt)
                        cj += 1

                    decoded_grids = self._decode_tile_groups_with_backoff(
                        group_clips, y_idx, y_len, x_idx, x_len
                    )
                    consumed = len(decoded_grids)
                    for local_idx in range(consumed):
                        chunk_idx = ci + local_idx
                        clip_dec = _h3v._stitch_2d_tile_grid(
                            decoded_grids[local_idx], y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width
                        )
                        for j in range(split_count):
                            f_start = j * chunk_dec
                            f_end = min(f_start + chunk_dec, clip_dec.shape[2])
                            sub = clip_dec[:, :, f_start:f_end, :, :]
                            sub = sub[:, :, self.frame_pre_padding :, :, :]
                            if j == 0:
                                if dec_overlap is not None:
                                    if self.frame_overlap > 0:
                                        sub = _h3v._blend_tiles_linear(dec_overlap, sub, self.frame_overlap, dim=-3)
                                    dec_overlap = None
                                _write_part(sub)
                            else:
                                dec_overlap = sub.contiguous()
                        if chunk_idx == num_chunks - 1 and dec_overlap is not None:
                            _write_part(dec_overlap)
                            dec_overlap = None
                        del clip_dec
                    del group_clips, decoded_grids
                    ci += consumed
                return dec

            def _decode_still_frame(self, z_denorm, *, tile_y_px=None, tile_x_px=None, overlap_y_px=None, overlap_x_px=None):
                if self.vae_ratio_t == 1:
                    raw = self.tiled_decode(
                        z_denorm,
                        tile_y_px=tile_y_px,
                        tile_x_px=tile_x_px,
                        overlap_y_px=overlap_y_px,
                        overlap_x_px=overlap_x_px,
                        first_token_only=True,
                    )
                    return self._finalize_pixels(raw)
                # Upstream ComfyUI repeats lone still latent T==1 to tokens_chunk_size (5),
                # decodes the full 5-latent temporal block, and keeps the 1st valid frame (slice(3, 4)).
                z_rep = z_denorm.repeat(1, 1, self.tokens_chunk_size, 1, 1)
                raw = self.tiled_decode(
                    z_rep,
                    tile_y_px=tile_y_px,
                    tile_x_px=tile_x_px,
                    overlap_y_px=overlap_y_px,
                    overlap_x_px=overlap_x_px,
                    first_token_only=True,
                )
                return self._finalize_pixels(raw[:, :, self.frame_pre_padding : self.frame_pre_padding + 1, :, :])

            def _validate_latent_z(self, z):
                _h3v._validate_h3_latent_z(z, self.latent_channels, vae_ratio_t=self.vae_ratio_t)

            def decode(self, z, output_buffer=None):
                self._validate_latent_z(z)
                is_4d = z.ndim == 4
                out_shape = self.decode_output_shape(z.shape)
                if output_buffer is not None and (
                    not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != out_shape
                ):
                    raise ValueError(
                        f"QuantFuncH3VAE: output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                        f"!= expected {out_shape!r}"
                    )
                z_5d = z.unsqueeze(2) if is_4d else z
                lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                z_denorm = (z_5d.float() * ls + lm).to(dtype=z_5d.dtype)
                if z_denorm.shape[2] == 1:
                    dec = self._decode_still_frame(z_denorm)
                    res_t = dec.squeeze(2) if is_4d else dec
                    if output_buffer is None:
                        return res_t.to(device=_h3a._intermediate_device(), dtype=torch.float32)
                    output_buffer.copy_(res_t.to(device=output_buffer.device, dtype=output_buffer.dtype))
                    return output_buffer
                return self.decode_temporal(z_denorm, output_buffer=output_buffer)

            def decode_tiled(self, z, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
                self._validate_latent_z(z)
                is_4d = z.ndim == 4
                z_5d = z.unsqueeze(2) if is_4d else z
                lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=torch.float32)
                z_denorm = (z_5d.float() * ls + lm).to(dtype=z_5d.dtype)
                # ComfyUI VAEDecodeTiled passes tile_x, tile_y, overlap in latent-cell units.
                # Non-periodic 3D/2D ViT RoPE is trained on self.tile_size (256px = 16x16 latent); clamp oversized requests.
                tx_px = None if tile_x is None else max(self.vae_ratio, int(tile_x) * self.vae_ratio)
                ty_px = None if tile_y is None else max(self.vae_ratio, int(tile_y) * self.vae_ratio)
                eff_tx = self.tile_size if tx_px is None else min(tx_px, self.tile_size)
                eff_ty = self.tile_size if ty_px is None else min(ty_px, self.tile_size)
                if overlap is None:
                    ov_x = min(self.tile_overlap_min, max(0, eff_tx - self.vae_ratio))
                    ov_y = min(self.tile_overlap_min, max(0, eff_ty - self.vae_ratio))
                else:
                    ov_px = max(0, int(overlap) * self.vae_ratio)
                    ov_x = min(ov_px, max(0, eff_tx - self.vae_ratio))
                    ov_y = min(ov_px, max(0, eff_ty - self.vae_ratio))
                output_buffer = torch.empty(
                    self.decode_output_shape(z.shape), dtype=torch.float32, device=_h3a._intermediate_device()
                )
                if z_denorm.shape[2] == 1:
                    fin = self._decode_still_frame(
                        z_denorm, tile_y_px=eff_ty, tile_x_px=eff_tx, overlap_y_px=ov_y, overlap_x_px=ov_x
                    )
                    res_t = fin.squeeze(2) if is_4d else fin
                    output_buffer.copy_(res_t.to(device=output_buffer.device, dtype=output_buffer.dtype))
                    return output_buffer
                return self.decode_temporal(
                    z_denorm,
                    output_buffer=output_buffer,
                    tile_y_px=eff_ty,
                    tile_x_px=eff_tx,
                    overlap_y_px=ov_y,
                    overlap_x_px=ov_x,
                )

            def encode(self, x, device=None):
                dev, dt = _h3v._resolve_encode_target(self, x, device=device)
                self._ensure_encoder(target_device=dev)
                x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
                return _h3v._encode_video_or_tiled(self, x_in, device=dev)

            def encode_tiled(self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
                dev, dt = _h3v._resolve_encode_target(self, x, device=None)
                self._ensure_encoder(target_device=dev)
                x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
                return _h3v._encode_video_or_tiled(self, x_in, device=dev, tile_x=tile_x, tile_y=tile_y, overlap=overlap)

        @_console_safe_methods
        class _QuantFuncNativeVaePatcher(mp.ModelPatcher):
            """ComfyUI ModelPatcher bridge tracking native qf_vae_t VRAM without ModelPatcherDynamic double-unload."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._qf_torch_size_sig = self._torch_size_sig()
                patchers = getattr(self.model, "_qf_patchers", None)
                if patchers is not None:
                    patchers.add(self)

            def _torch_size_sig(self):
                return (
                    id(getattr(self.model, "encoder", None)),
                    id(getattr(self.model, "_python_fallback", None)),
                )

            def _engine(self):
                return getattr(getattr(self, "model", None), "_qf", None)

            def _vae_identity(self):
                eng = self._engine()
                if eng is None:
                    return None
                id_fn = getattr(eng, "_engine_identity", None)
                if callable(id_fn):
                    return id_fn()
                vae_ptr = getattr(eng, "vae", None)
                if vae_ptr is None:
                    return None
                val = getattr(vae_ptr, "value", vae_ptr)
                if val is None:
                    return None
                lib = getattr(eng, "lib", None)
                lib_id = qfe.library_identity(lib) if qfe is not None and lib is not None else ("id", id(lib))
                return ("vae", lib_id, int(val))

            def is_clone(self, other):
                if super().is_clone(other):
                    return True
                if not isinstance(other, _QuantFuncNativeVaePatcher):
                    return False
                self_id = self._vae_identity()
                other_id = other._vae_identity()
                return self_id is not None and self_id == other_id

            def _torch_model_size(self):
                sig = self._torch_size_sig()
                if sig != getattr(self, "_qf_torch_size_sig", None):
                    self.size = 0
                    self._qf_torch_size_sig = sig
                return super().model_size()

            def clone(self, *args, **kwargs):
                cloned = super().clone(*args, **kwargs)
                if isinstance(cloned, _QuantFuncNativeVaePatcher):
                    cloned.size = 0
                    cloned._qf_torch_size_sig = cloned._torch_size_sig()
                    patchers = getattr(cloned.model, "_qf_patchers", None)
                    if patchers is not None:
                        patchers.add(cloned)
                return cloned

            def is_dynamic(self):
                return False

            def loaded_size(self):
                base = super().loaded_size()
                eng = self._engine()
                if eng is None:
                    return base
                return base + int(eng.resident_vram_bytes())

            def current_loaded_device(self):
                eng = self._engine()
                if eng is not None:
                    res_fn = getattr(eng, "resident_vram_bytes", None)
                    if callable(res_fn):
                        try:
                            if int(res_fn()) > 0:
                                return self.load_device
                        except Exception:  # noqa: BLE001
                            pass
                return super().current_loaded_device()

            def model_size(self):
                base = int(self._torch_model_size())
                eng = self._engine()
                if eng is None:
                    return max(1, base)
                resident = int(eng.resident_vram_bytes())
                cap = int(getattr(eng, "capacity_bytes", 0) or 0)
                if resident or cap:
                    return max(1, base + max(resident, cap))
                cold_fn = getattr(eng, "cold_vram_need_bytes", None)
                if callable(cold_fn):
                    try:
                        cold = cold_fn(allow_network_estimate=False)
                    except TypeError:
                        cold = cold_fn()
                else:
                    cold = getattr(eng, "cold_estimate", None)
                cold_bytes = int(getattr(cold, "bytes", 0) or 0) if cold is not None else 0
                if cold is not None and getattr(cold, "bytes", None) is not None and cold_bytes > 0:
                    total_vram = None
                    load_dev = getattr(self, "load_device", None)
                    if getattr(load_dev, "type", None) == "cuda":
                        try:
                            total_vram = int(mm.get_total_memory(load_dev))
                        except Exception:  # noqa: BLE001
                            total_vram = None
                    budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
                    eff_fn = getattr(cold, "effective_model_bytes", None)
                    native_sz = int(eff_fn(total_vram, vram_budget_bytes=budget)) if callable(eff_fn) else cold_bytes
                else:
                    native_sz = int(getattr(self.model, "_qf_cold_fallback_bytes", 0) or 0)
                return max(1, base + native_sz)

            def memory_required(self, input_shape=None, cond_shapes=None, **_kw):
                fn = getattr(self.model, "memory_required", None)
                if callable(fn):
                    return int(fn(input_shape, cond_shapes))
                return int(super().memory_required(input_shape, cond_shapes)) if input_shape is not None else 0

            def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
                torch_size = int(self._torch_model_size())
                if torch_size == 0:
                    return qfe.finish_zero_torch_patcher_load(
                        self,
                        device_to=device_to,
                        lowvram_model_memory=lowvram_model_memory,
                        force_patch_weights=force_patch_weights,
                        full_load=full_load,
                    )
                res = super().load(
                    device_to=device_to,
                    lowvram_model_memory=lowvram_model_memory,
                    force_patch_weights=force_patch_weights,
                    full_load=full_load,
                )
                if getattr(self.model, "model_loaded_weight_memory", 0) > torch_size:
                    self.model.model_loaded_weight_memory = torch_size
                return res

            def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
                if device_to != self.load_device:
                    raise ValueError("a QuantFunc native VAE cannot migrate its native resources")
                if extra_memory < 0:
                    self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
                    return 0
                eng = self._engine()
                before_native = int(eng.resident_vram_bytes()) if eng is not None else 0
                torch_size = int(self._torch_model_size())
                if torch_size == 0:
                    before_torch = 0
                    self.load(device_to=device_to, force_patch_weights=force_patch_weights)
                    after_torch = 0
                else:
                    before_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
                    super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)
                    # ComfyUI's full_load path writes self.model_size() (which includes native bytes) into
                    # model_loaded_weight_memory; clamp to Torch-only size so loaded_size() never double-counts.
                    torch_size = int(self._torch_model_size())
                    if getattr(self.model, "model_loaded_weight_memory", 0) > torch_size:
                        self.model.model_loaded_weight_memory = torch_size
                    after_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
                after_native = int(eng.resident_vram_bytes()) if eng is not None else 0
                return max(0, (after_torch - before_torch) + (after_native - before_native))

            def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
                freed_native = 0
                u64_max = qfe.QF_UINT64_MAX if qfe is not None else (1 << 64) - 1
                if isinstance(memory_to_free, float) and math.isinf(memory_to_free):
                    want = u64_max if memory_to_free > 0 else 0
                else:
                    want = max(0, min(int(memory_to_free), u64_max))
                eng = self._engine()
                hard_release = _is_hard_release_all_active()
                if (hard_release or want > 0) and eng is not None and callable(getattr(eng, "unload_vram", None)):
                    # Reloadable VAE contract: 0ULL -> FullEvict (keep HostWeightBackupSlab),
                    # QF_UINT64_MAX -> ReleaseAll (free HostWeightBackupSlab to 0 B).
                    unload_req = u64_max if hard_release else (0 if want == u64_max else want)
                    try:
                        if qfe is not None and callable(getattr(qfe, "offload_handle_vram_with_oom_fallback", None)):
                            freed_native, retired = qfe.offload_handle_vram_with_oom_fallback(
                                eng, unload_req, allow_retire=True, raise_non_oom=True,
                            )
                            if freed_native > 0 or retired:
                                qfe.note_free_memory_native_freed(max(1, freed_native))
                        else:
                            freed_native = int(eng.unload_vram(unload_req))
                    except Exception as exc:  # noqa: BLE001 - busy / OOM handler must not crash unload
                        _log.warning("[qf_native] VAE partial VRAM unload skipped (busy or error): %s", exc)
                if int(self._torch_model_size()) == 0:
                    if self.model is not None:
                        self.model.model_loaded_weight_memory = 0
                        self.model.model_lowvram = False
                    freed_torch = 0
                else:
                    freed_torch = int(
                        super().partially_unload(device_to, memory_to_free, force_patch_weights=force_patch_weights) or 0
                    )
                extra_freed = 0
                fb = getattr(self.model, "_python_fallback", None)
                if self._engine() is None and want > freed_torch and fb is not None and device_to is not None:
                    seen_ptrs = set()
                    for m in self.model.modules():
                        if want < u64_max and (freed_torch + extra_freed) >= want:
                            break
                        direct_params = list(m.named_parameters(recurse=False))
                        direct_bufs = list(m.named_buffers(recurse=False))
                        has_on_other = any(
                            p.device != device_to for _, p in direct_params if p is not None
                        ) or any(
                            b.device != device_to for _, b in direct_bufs if b is not None
                        )
                        if not has_on_other:
                            continue
                        non_pers = getattr(m, "_non_persistent_buffers_set", set())
                        mod_bytes = 0
                        for _pname, p in direct_params:
                            if p is not None and p.device != device_to:
                                ptr = int(p.data_ptr())
                                if ptr not in seen_ptrs:
                                    seen_ptrs.add(ptr)
                                    mod_bytes += int(p.nbytes)
                        for bname, b in direct_bufs:
                            if b is not None and b.device != device_to and bname not in non_pers:
                                ptr = int(b.data_ptr())
                                if ptr not in seen_ptrs:
                                    seen_ptrs.add(ptr)
                                    mod_bytes += int(b.nbytes)
                        has_children = any(True for _ in m.children())
                        with torch.inference_mode(False), torch.no_grad():
                            _h3v._ensure_non_inference_module(m)
                            if not has_children:
                                m.to(device_to)
                            else:
                                for pname, p in list(m._parameters.items()):
                                    if p is not None and p.device != device_to:
                                        p.data = _h3v._as_non_inference(p.data, device=device_to)
                                for bname, b in list(m._buffers.items()):
                                    if b is not None and b.device != device_to:
                                        m._buffers[bname] = _h3v._as_non_inference(b, device=device_to)
                        if hasattr(m, "comfy_patched_weights"):
                            m.comfy_patched_weights = False
                        extra_freed += mod_bytes
                    if extra_freed > 0:
                        cur = int(getattr(self.model, "model_loaded_weight_memory", 0) or 0)
                        self.model.model_loaded_weight_memory = max(0, cur - extra_freed)
                return freed_native + freed_torch + extra_freed

            def detach(self, unpatch_all=True):
                if sys is None or sys.is_finalizing() or qfe is None:
                    return getattr(self, "model", None)
                _log_ref = _log
                do_free_mem_soft_offload = (
                    not unpatch_all
                    and qfe is not None
                    and qfe.in_free_memory()
                    and not qfe.in_unload_all_models()
                )
                if unpatch_all or do_free_mem_soft_offload:
                    eng = self._engine()
                    skip_native = do_free_mem_soft_offload and qfe.is_handle_protected_in_free_memory(
                        self, getattr(self, "model", None), eng
                    )
                    if not skip_native:
                        retired = False
                        freed_native = 0
                        if unpatch_all and eng is not None and qfe is not None and qfe.in_unload_all_models():
                            retire_fn = getattr(eng, "retire_for_full_unload", None)
                            if callable(retire_fn):
                                try:
                                    retired = bool(retire_fn())
                                except Exception as exc:  # noqa: BLE001
                                    if _log_ref is not None:
                                        _log_ref.warning(
                                            "[qf_native] VAE full-unload retire during detach fell back to unload_vram: %s",
                                            exc,
                                        )
                                    retired = False
                        if not retired and eng is not None and callable(getattr(eng, "unload_vram", None)):
                            try:
                                u64_max = qfe.QF_UINT64_MAX if qfe is not None else (1 << 64) - 1
                                unload_req = u64_max if _is_hard_release_all_active() else 0
                                if qfe is not None and callable(
                                    getattr(qfe, "offload_handle_vram_with_oom_fallback", None)
                                ):
                                    freed_native, retired = qfe.offload_handle_vram_with_oom_fallback(
                                        eng, unload_req, allow_retire=True, raise_non_oom=True,
                                    )
                                else:
                                    freed_native = int(eng.unload_vram(unload_req))
                            except Exception as exc:  # noqa: BLE001 - OOM / POST /free must not raise
                                if _log_ref is not None:
                                    _log_ref.warning("[qf_native] VAE full VRAM unload during detach returned error: %s", exc)
                        if qfe is not None and (freed_native > 0 or retired):
                            qfe.note_free_memory_native_freed(max(1, freed_native))
                if sys is None or sys.is_finalizing() or not hasattr(self, "model"):
                    return getattr(self, "model", None)
                res = super().detach(unpatch_all=unpatch_all)
                if unpatch_all:
                    fb = getattr(self.model, "_python_fallback", None)
                    if self._engine() is None and fb is not None:
                        offload_dev = getattr(self, "offload_device", None)
                        if offload_dev is not None and any(
                            t.device != offload_dev
                            for t in (*fb.parameters(), *fb.buffers())
                            if t is not None
                        ):
                            with torch.inference_mode(False), torch.no_grad():
                                _h3v._ensure_non_inference_module(fb)
                                fb.to(offload_dev)
                            for mod in fb.modules():
                                if hasattr(mod, "comfy_patched_weights"):
                                    del mod.comfy_patched_weights
                        if int(getattr(self.model, "model_loaded_weight_memory", 0) or 0) != 0:
                            self.model.model_loaded_weight_memory = 0
                return res

        @_console_safe_methods
        class _QuantFuncH3ComfyVAE(csd.VAE):
            """ComfyUI comfy.sd.VAE wrapper around lightweight, standard, or native H3 VAE modules."""

            @property
            def _qf_parallel_world_size(self) -> int:
                fsm = getattr(self, "first_stage_model", None)
                if fsm is None or not getattr(fsm, "_qf_is_native_vae", False) or getattr(fsm, "_qf", None) is None:
                    return 1
                devs = getattr(fsm, "_parallel_devices", None)
                return len(devs) if devs else 1

            @property
            def _qf_supports_rank_local(self) -> bool:
                return self._qf_parallel_world_size > 1

            def __init__(self, first_stage_model, *, device, vae_dtype):
                self.first_stage_model = first_stage_model.eval()
                defaults = _h3a._minimax_h3_defaults()
                vae_ratio = int(first_stage_model.vae_ratio)
                vae_ratio_t = int(first_stage_model.vae_ratio_t)
                time_block = int(getattr(first_stage_model, "time_block", defaults["time_block"]))
                clip_length = int(getattr(first_stage_model, "clip_length", defaults["clip_length"]))
                token_overlap = int(getattr(first_stage_model, "token_overlap", defaults["time_shift"]))

                self.latent_channels = int(first_stage_model.latent_channels)
                self.latent_dim = int(defaults["latent_dim"])
                self.output_channels = int(first_stage_model.out_channels)
                self.pad_channel_value = None
                self.extra_1d_channel = None
                self.disable_offload = False
                self.not_video = (vae_ratio_t == 1)
                self.crop_input = True
                self.handles_tiling = True
                self.format_encoded = None
                self.size = None
                self.audio_sample_rate = 44100
                self.working_dtypes = [torch.float16, torch.bfloat16, torch.float32]
                self.process_input = lambda image: image * 2.0 - 1.0
                self.process_output = lambda image: image

                self.upscale_ratio = (
                    lambda a: max(1, vae_ratio_t * a - (vae_ratio_t - 1) * ((a + time_block - 1) // time_block)),
                    vae_ratio,
                    vae_ratio,
                )
                self.upscale_index_formula = (vae_ratio_t, vae_ratio, vae_ratio)
                self.downscale_ratio = (
                    lambda a: max(
                        1,
                        (a - (vae_ratio_t + 1))
                        // (time_block * vae_ratio_t - (vae_ratio_t - 1))
                        * time_block
                        + 2,
                    )
                    if a > 1
                    else 1,
                    vae_ratio,
                    vae_ratio,
                )
                self.downscale_index_formula = (vae_ratio_t, vae_ratio, vae_ratio)

                chunk_frames = (time_block + token_overlap) * vae_ratio_t

                def _estimate_encode_memory(frames, height, width, dt):
                    return _h3_vae_estimate_encode_base(frames, height, width, mm.dtype_size(dt), clip_length)

                def _estimate_decode_memory(frames, height, width, dt):
                    return _h3_vae_estimate_decode_base(frames, height, width, mm.dtype_size(dt), chunk_frames)

                def _shape_thw(shape):
                    if len(shape) == 4:
                        return 1, shape[2], shape[3]
                    return shape[2], shape[3], shape[4]

                def _vae_weights_and_budget():
                    patcher = getattr(self, "patcher", None)
                    weights = 0
                    if patcher is not None:
                        try:
                            weights = int(patcher.model_size() or 0)
                        except Exception:  # noqa: BLE001
                            weights = int(getattr(self, "size", 0) or 0)
                    else:
                        weights = int(getattr(self, "size", 0) or 0)
                    fsm = getattr(self, "first_stage_model", None)
                    eng = getattr(fsm, "_qf", None) if fsm is not None else None
                    budget = int(getattr(eng, "vram_budget_bytes", 0) or 0) if eng is not None else 0
                    return weights, budget

                def _memory_used_decode(shape=None, dt=None, *, device_override=None):
                    eff_dt = vae_dtype if dt is None else dt
                    base_est = (
                        _estimate_decode_memory(
                            self.upscale_ratio[0](_shape_thw(shape)[0]),
                            _shape_thw(shape)[1] * self.upscale_ratio[1],
                            _shape_thw(shape)[2] * self.upscale_ratio[2],
                            eff_dt,
                        )
                        if shape is not None
                        else 0
                    )
                    fsm = getattr(self, "first_stage_model", None)
                    floor = (
                        int(fsm.memory_required(shape) or 0)
                        if (getattr(fsm, "_qf_is_native_vae", False) and hasattr(fsm, "memory_required"))
                        else 0
                    )
                    weights, budget = _vae_weights_and_budget()
                    eff_dev = getattr(self, "device", device) if device_override is None else device_override
                    return _h3_vae_stage_vram_bytes(
                        weights,
                        base_est,
                        floor,
                        eff_dev,
                        vram_budget_bytes=budget,
                        is_video_decode=(not self.not_video and _is_multiframe_latent_shape(shape)),
                    )

                def _memory_used_encode(shape=None, dt=None, *, device_override=None):
                    eff_dt = vae_dtype if dt is None else dt
                    base_est = _estimate_encode_memory(*_shape_thw(shape), eff_dt) if shape is not None else 0
                    fsm = getattr(self, "first_stage_model", None)
                    floor = (
                        int(fsm.memory_required(shape) or 0)
                        if (getattr(fsm, "_qf_is_native_vae", False) and hasattr(fsm, "memory_required"))
                        else 0
                    )
                    weights, budget = _vae_weights_and_budget()
                    eff_dev = getattr(self, "device", device) if device_override is None else device_override
                    return _h3_vae_stage_vram_bytes(
                        weights, base_est, floor, eff_dev, vram_budget_bytes=budget
                    )

                self.memory_used_encode = _memory_used_encode
                self.memory_used_decode = _memory_used_decode

                self.device = device
                self.vae_dtype = vae_dtype
                self.output_device = mm.intermediate_device()
                offload_device = mm.vae_offload_device()
                mm.archive_model_dtypes(self.first_stage_model)
                is_native = getattr(self.first_stage_model, "_qf_is_native_vae", False)
                patcher_cls = _QuantFuncNativeVaePatcher if is_native else mp.CoreModelPatcher
                self.patcher = patcher_cls(
                    self.first_stage_model,
                    load_device=self.device,
                    offload_device=offload_device,
                )
                if not is_native:
                    _h3v._attach_patcher_clone_tracker(self.patcher, self.first_stage_model)
                self.model_size()

            def model_size(self):
                self.size = int(self.patcher.model_size())
                return self.size

            def _decode_tiled_owned(self, samples, **kwargs):
                vae_options = kwargs.pop("vae_options", None)
                target_dt = _resolve_vae_output_dtype(vae_options, self.vae_output_dtype())
                fsm = self.first_stage_model
                if getattr(fsm, "_qf_is_native_vae", False):
                    out = fsm.decode_tiled(
                        samples.to(device=self.device, dtype=self.vae_dtype),
                        output_dtype=target_dt,
                        **kwargs,
                    )
                else:
                    out = fsm.decode_tiled(
                        samples.to(device=self.device, dtype=self.vae_dtype), **kwargs
                    )
                if out.device != self.output_device or out.dtype != target_dt:
                    out = _convert_vae_output_tensor(out, self.output_device, target_dt)
                return self.process_output(out)

            def _decode_impl(self, samples_in, vae_options=None, *, parallel_rank_pin=None, device_id=None):
                self.throw_exception_if_invalid()
                if self.latent_dim == 2 and samples_in.ndim == 5:
                    samples_in = samples_in[:, :, 0]
                pin = None if parallel_rank_pin is None else int(parallel_rank_pin)
                fsm = self.first_stage_model
                if not getattr(fsm, "_qf_is_native_vae", False):
                    if pin is not None:
                        lock = getattr(fsm, "_backend_lock", None)
                        if lock is not None:
                            with lock:
                                return super().decode(samples_in, vae_options=vae_options or {})
                    return super().decode(samples_in, vae_options=vae_options or {})

                eff_dev_id = (
                    int(device_id)
                    if device_id is not None
                    else (fsm._pin_device_id(pin) if pin is not None else None)
                )
                rank_dev = (
                    torch.device("cuda", eff_dev_id)
                    if (eff_dev_id is not None and getattr(self.device, "type", None) == "cuda")
                    else self.device
                )
                try:
                    memory_used = self.memory_used_decode(samples_in.shape, self.vae_dtype, device_override=rank_dev)
                except TypeError:
                    memory_used = self.memory_used_decode(samples_in.shape, self.vae_dtype)
                z_in = samples_in.to(dtype=self.vae_dtype) if samples_in.dtype != self.vae_dtype else samples_in
                is_vid_dec = bool(
                    not getattr(self, "not_video", False)
                    and getattr(fsm, "vae_ratio_t", 1) > 1
                    and _is_multiframe_latent_shape(z_in.shape)
                )
                stage_need = memory_used
                stage_need_fn = getattr(fsm, "_stage_vram_needed_bytes", None)
                if callable(stage_need_fn):
                    try:
                        fsm_need = int(
                            stage_need_fn(z_in.shape, rank_dev, is_encode=False, dtype=z_in.dtype) or 0
                        )
                        if fsm_need > stage_need:
                            stage_need = fsm_need
                    except Exception:  # noqa: BLE001
                        pass
                target_dt = _resolve_vae_output_dtype(vae_options, self.vae_output_dtype())
                keep_extra = (fsm, getattr(fsm, "_qf", None))
                stage_res = qfe.prepare_native_stage_vram(
                    getattr(self, "patcher", None),
                    stage_need,
                    rank_dev,
                    ensure_ready_fn=lambda: fsm._ensure_native_handle_or_fallback(rank_dev),
                    keep_patchers=keep_extra,
                    force_full_load=bool(getattr(self, "disable_offload", False)),
                    register_on_gpu=(pin is None),
                    is_heavy_stage=is_vid_dec,
                    cmm=mm,
                )
                if not stage_res.ready:
                    lock = getattr(fsm, "_backend_lock", None)
                    if lock is not None:
                        with lock:
                            out_fb = fsm.decode(z_in)
                    else:
                        out_fb = fsm.decode(z_in)
                    out_fb = _convert_vae_output_tensor(out_fb, self.output_device, target_dt)
                    out_fb = self.process_output(out_fb)
                    return out_fb.movedim(1, -1)

                out_dev = self.output_device
                try:
                    out = fsm.decode_bthwc(
                        z_in,
                        output_device=out_dev,
                        output_dtype=target_dt,
                        parallel_rank_pin=pin,
                        _skip_reclaim=True,
                    )
                except Exception as exc:
                    if not _h3a._is_oom_error(exc):
                        raise
                    mm.soft_empty_cache()
                    retry_out_dev = out_dev
                    out_dev_obj = torch.device(out_dev) if out_dev is not None else None
                    moved_to_cpu = False
                    if out_dev_obj is not None and out_dev_obj.type == "cuda" and target_dt == torch.float32:
                        retry_out_dev = torch.device("cpu")
                        moved_to_cpu = True
                    sp_fn = getattr(self, "spacial_compression_decode", None)
                    sp_scale = int(sp_fn()) if callable(sp_fn) else int(getattr(fsm, "vae_ratio", 8))
                    min_hw = min(int(z_in.shape[-2]), int(z_in.shape[-1]))
                    fsm_arch = str(getattr(fsm, "arch", "") or "").lower()
                    sealed_hint = str(
                        getattr(fsm, "sealed_arch_hint", None)
                        or getattr(getattr(fsm, "spec", None), "sealed_arch_hint", None)
                        or ""
                    ).lower()
                    is_vit_or_image = bool(
                        getattr(self, "not_video", False)
                        or fsm_arch in ("vit2d", "ph3_vit", "ph3_image", "vit3d")
                        or sealed_hint in (
                            "vit2d",
                            "ph3_vit",
                            "ph3_image",
                            "vit3d",
                            "minimax_h3_native",
                            "minimax_h3_image",
                            "minimax_ph3_image",
                        )
                    )
                    if is_vit_or_image:
                        native_cap = min(16, max(1, 256 // max(1, sp_scale)))
                        start = min(native_cap, min_hw) if min_hw > 0 else native_cap
                        candidates = [t for t in (16, 12, 8, 4) if (t <= start if moved_to_cpu else t < start)]
                        if moved_to_cpu and start > 0 and (not candidates or candidates[0] != start):
                            candidates.insert(0, start)
                        if start > 1:
                            tail_anchor = candidates[-1] if candidates else start
                            if tail_anchor <= 4:
                                half_t = max(1, tail_anchor // 2)
                                if half_t < tail_anchor:
                                    candidates.append(half_t)
                        if not candidates:
                            raise
                        out = None
                        for idx, tile in enumerate(candidates):
                            overlap = min(max(2, tile // 4), max(0, (tile - 1) // 2))
                            try:
                                out = fsm.decode_bthwc(
                                    z_in,
                                    tile_h=tile,
                                    tile_w=tile,
                                    tile_overlap=overlap,
                                    output_device=retry_out_dev,
                                    output_dtype=target_dt,
                                    parallel_rank_pin=pin,
                                    _skip_reclaim=True,
                                )
                                break
                            except Exception as retry_exc:
                                if not _h3a._is_oom_error(retry_exc) or idx == len(candidates) - 1:
                                    raise
                                mm.soft_empty_cache()
                    else:
                        if __package__:
                            from . import tile_algebra as _qf_tile_alg  # noqa: PLC0415
                        else:
                            from . import tile_algebra as _qf_tile_alg  # noqa: PLC0415
                        tile = _qf_tile_alg.compute_oom_emergency_tile(sp_scale)
                        if min_hw > 0 and tile >= min_hw:
                            tile = max(8, min_hw // 2)
                        overlap = min(max(2, tile // 4), max(0, (tile - 1) // 2))
                        out = fsm.decode_bthwc(
                            z_in,
                            tile_h=tile,
                            tile_w=tile,
                            tile_overlap=overlap,
                            output_device=retry_out_dev,
                            output_dtype=target_dt,
                            parallel_rank_pin=pin,
                            _skip_reclaim=True,
                        )
                    if moved_to_cpu:
                        out = self.process_output(out)
                        try:
                            return out.to(device=out_dev_obj)
                        except Exception as move_exc:
                            if not _h3a._is_oom_error(move_exc):
                                raise
                            return out
                return self.process_output(out)

            def decode_rank_local(self, samples_in, *, parallel_rank_pin=0, device_id=None, vae_options=None):
                return self._decode_impl(
                    samples_in,
                    vae_options=vae_options,
                    parallel_rank_pin=int(parallel_rank_pin),
                    device_id=device_id,
                )

            def decode(self, samples_in, vae_options=None, *, parallel_rank_pin=None):
                return self._decode_impl(
                    samples_in,
                    vae_options=vae_options,
                    parallel_rank_pin=parallel_rank_pin,
                )

            def decode_tiled(
                self, samples, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None, vae_options=None
            ):
                fsm = self.first_stage_model
                if not getattr(fsm, "_qf_is_native_vae", False) or qfe is None:
                    return super().decode_tiled(
                        samples, tile_x=tile_x, tile_y=tile_y, overlap=overlap, tile_t=tile_t, overlap_t=overlap_t
                    )
                self.throw_exception_if_invalid()
                bounded_shape = (
                    self._tile_bounded_shape(samples.shape, tile_x, tile_y, tile_t)
                    if callable(getattr(self, "_tile_bounded_shape", None))
                    else samples.shape
                )
                mem_dec_fn = getattr(self, "memory_used_decode", None)
                stage_need = int(mem_dec_fn(bounded_shape, self.vae_dtype) or 0) if callable(mem_dec_fn) else 0
                stage_need_fn = getattr(fsm, "_stage_vram_needed_bytes", None)
                if callable(stage_need_fn):
                    try:
                        fsm_need = int(
                            stage_need_fn(bounded_shape, self.device, is_encode=False, dtype=self.vae_dtype) or 0
                        )
                        if fsm_need > stage_need:
                            stage_need = fsm_need
                    except Exception:  # noqa: BLE001
                        pass
                is_vid_dec = bool(
                    not getattr(self, "not_video", False)
                    and getattr(fsm, "vae_ratio_t", 1) > 1
                    and _is_multiframe_latent_shape(samples.shape)
                )
                keep_extra = (fsm, getattr(fsm, "_qf", None))
                ensure_fn = getattr(fsm, "_ensure_native_handle_or_fallback", None)
                stage_res = qfe.prepare_native_stage_vram(
                    getattr(self, "patcher", None),
                    stage_need,
                    self.device,
                    ensure_ready_fn=(lambda: ensure_fn(self.device)) if callable(ensure_fn) else None,
                    keep_patchers=keep_extra,
                    force_full_load=bool(getattr(self, "disable_offload", False)),
                    register_on_gpu=True,
                    is_heavy_stage=is_vid_dec,
                    cmm=mm,
                )
                if not stage_res.ready:
                    return super().decode_tiled(
                        samples, tile_x=tile_x, tile_y=tile_y, overlap=overlap, tile_t=tile_t, overlap_t=overlap_t
                    )

                import contextlib as _cl  # noqa: PLC0415

                dev_ctx_fn = getattr(mm, "cuda_device_context", None)
                dev_ctx = dev_ctx_fn(self.device) if callable(dev_ctx_fn) else _cl.nullcontext()
                owned_args = (
                    self._owned_tiled_args(tile_x, tile_y, overlap, tile_t, overlap_t)
                    if callable(getattr(self, "_owned_tiled_args", None))
                    else {
                        k: v
                        for k, v in (
                            ("tile_x", tile_x),
                            ("tile_y", tile_y),
                            ("overlap", overlap),
                            ("tile_t", tile_t),
                            ("overlap_t", overlap_t),
                        )
                        if v is not None
                    }
                )
                if vae_options is not None:
                    owned_args["vae_options"] = vae_options
                with dev_ctx:
                    output = self._decode_tiled_owned(samples, **owned_args)
                return output.movedim(1, -1)

            def encode_rank_local(self, pixel_samples, *, parallel_rank_pin=0, device_id=None):
                self.throw_exception_if_invalid()
                pin = int(parallel_rank_pin)
                fsm = self.first_stage_model
                if not getattr(fsm, "_qf_is_native_vae", False):
                    lock = getattr(fsm, "_backend_lock", None)
                    if lock is not None:
                        with lock:
                            return super().encode(pixel_samples)
                    return super().encode(pixel_samples)
                cropped = self.vae_encode_crop_pixels(pixel_samples).movedim(-1, 1)
                if self.latent_dim == 3 and cropped.ndim < 5:
                    if not self.not_video:
                        cropped = cropped.movedim(1, 0).unsqueeze(0)
                    else:
                        cropped = cropped.unsqueeze(2)
                eff_dev_id = fsm._pin_device_id(pin) if device_id is None else int(device_id)
                rank_dev = torch.device("cuda", eff_dev_id) if self.device.type == "cuda" else self.device
                if qfe is not None:
                    mem_enc_fn = getattr(self, "memory_used_encode", None)
                    if callable(mem_enc_fn):
                        try:
                            memory_used = int(mem_enc_fn(cropped.shape, self.vae_dtype, device_override=rank_dev) or 0)
                        except TypeError:
                            memory_used = int(mem_enc_fn(cropped.shape, self.vae_dtype) or 0)
                    else:
                        memory_used = 0
                    keep_extra = (fsm, getattr(fsm, "_qf", None))
                    ensure_fn = getattr(fsm, "_ensure_native_handle_or_fallback", None)
                    stage_res = qfe.prepare_native_stage_vram(
                        getattr(self, "patcher", None),
                        memory_used,
                        rank_dev,
                        ensure_ready_fn=(lambda: ensure_fn(rank_dev)) if callable(ensure_fn) else None,
                        keep_patchers=keep_extra,
                        force_full_load=bool(getattr(self, "disable_offload", False)),
                        register_on_gpu=False,
                        is_heavy_stage=False,
                        cmm=mm,
                    )
                    if not stage_res.ready:
                        lock = getattr(fsm, "_backend_lock", None)
                        if lock is not None:
                            with lock:
                                return super().encode(pixel_samples)
                        return super().encode(pixel_samples)
                pixels_in = self.process_input(cropped).to(dtype=self.vae_dtype)
                out = fsm.encode(pixels_in, device=rank_dev, parallel_rank_pin=pin)
                out = out.to(device=self.output_device, dtype=self.vae_output_dtype())
                if self.format_encoded is not None:
                    out = self.format_encoded(out)
                try:
                    if __package__:
                        from ..cond_select import _facade_ns as _qfcs  # noqa: PLC0415
                    else:
                        from ..cond_select import _facade_ns as _qfcs  # noqa: PLC0415
                except Exception:  # noqa: BLE001
                    _qfcs = None
                if _qfcs is not None and callable(getattr(_qfcs, "_record_vae_encode_provenance", None)):
                    _qfcs._record_vae_encode_provenance(self, pixel_samples, out, tiled=False)
                return out

            def encode_tiled(
                self, pixel_samples, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None
            ):
                fsm = self.first_stage_model
                qf_h = getattr(fsm, "_qf", None)
                qf_lib = getattr(qf_h, "lib", None) if qf_h is not None else None
                can_native_enc = (
                    getattr(fsm, "_qf_is_native_vae", False)
                    and qfe is not None
                    and getattr(self.device, "type", None) == "cuda"
                    and qf_lib is not None
                    and qfe.has_native_vae_encode_api(qf_lib)
                )
                if not can_native_enc:
                    return super().encode_tiled(
                        pixel_samples, tile_x=tile_x, tile_y=tile_y, overlap=overlap, tile_t=tile_t, overlap_t=overlap_t
                    )
                self.throw_exception_if_invalid()
                cropped = self.vae_encode_crop_pixels(pixel_samples).movedim(-1, 1)
                if self.latent_dim == 3 and cropped.ndim < 5:
                    if not self.not_video:
                        cropped = cropped.movedim(1, 0).unsqueeze(0)
                    else:
                        cropped = cropped.unsqueeze(2)
                mem_enc_fn = getattr(self, "memory_used_encode", None)
                memory_used = int(mem_enc_fn(cropped.shape, self.vae_dtype) or 0) if callable(mem_enc_fn) else 0
                keep_extra = (fsm, getattr(fsm, "_qf", None))
                ensure_fn = getattr(fsm, "_ensure_native_handle_or_fallback", None)
                stage_res = qfe.prepare_native_stage_vram(
                    getattr(self, "patcher", None),
                    memory_used,
                    self.device,
                    ensure_ready_fn=(lambda: ensure_fn(self.device)) if callable(ensure_fn) else None,
                    keep_patchers=keep_extra,
                    force_full_load=bool(getattr(self, "disable_offload", False)),
                    register_on_gpu=True,
                    is_heavy_stage=False,
                    cmm=mm,
                )
                if not stage_res.ready:
                    return super().encode_tiled(
                        pixel_samples, tile_x=tile_x, tile_y=tile_y, overlap=overlap, tile_t=tile_t, overlap_t=overlap_t
                    )

                import contextlib as _cl  # noqa: PLC0415

                dev_ctx_fn = getattr(mm, "cuda_device_context", None)
                dev_ctx = dev_ctx_fn(self.device) if callable(dev_ctx_fn) else _cl.nullcontext()
                owned_args = (
                    self._owned_tiled_args(tile_x, tile_y, overlap, tile_t, overlap_t)
                    if callable(getattr(self, "_owned_tiled_args", None))
                    else {
                        k: v
                        for k, v in (
                            ("tile_x", tile_x),
                            ("tile_y", tile_y),
                            ("overlap", overlap),
                            ("tile_t", tile_t),
                            ("overlap_t", overlap_t),
                        )
                        if v is not None
                    }
                )
                with dev_ctx:
                    if callable(getattr(self, "_encode_tiled_owned", None)):
                        samples = self._encode_tiled_owned(cropped, **owned_args)
                    else:
                        x_in = self.process_input(cropped).to(dtype=self.vae_dtype)
                        out = fsm.encode_tiled(x_in.to(self.device), **owned_args)
                        samples = out.to(device=self.output_device, dtype=self.vae_output_dtype())
                if self.format_encoded is not None:
                    samples = self.format_encoded(samples)
                try:
                    if __package__:
                        from ..cond_select import _facade_ns as _qfcs  # noqa: PLC0415
                    else:
                        from ..cond_select import _facade_ns as _qfcs  # noqa: PLC0415
                except Exception:  # noqa: BLE001
                    _qfcs = None
                if _qfcs is not None and callable(getattr(_qfcs, "_record_vae_encode_provenance", None)):
                    _qfcs._record_vae_encode_provenance(self, pixel_samples, samples, tiled=True)
                return samples

            def encode(self, pixel_samples, *, parallel_rank_pin=None):
                if parallel_rank_pin is not None:
                    return self.encode_rank_local(pixel_samples, parallel_rank_pin=parallel_rank_pin)
                fsm = self.first_stage_model
                qf_h = getattr(fsm, "_qf", None)
                qf_lib = getattr(qf_h, "lib", None) if qf_h is not None else None
                can_native_enc = (
                    getattr(fsm, "_qf_is_native_vae", False)
                    and qfe is not None
                    and getattr(self.device, "type", None) == "cuda"
                    and qf_lib is not None
                    and qfe.has_native_vae_encode_api(qf_lib)
                )
                if not can_native_enc:
                    return super().encode(pixel_samples)
                self.throw_exception_if_invalid()
                cropped = self.vae_encode_crop_pixels(pixel_samples).movedim(-1, 1)
                if self.latent_dim == 3 and cropped.ndim < 5:
                    if not self.not_video:
                        cropped = cropped.movedim(1, 0).unsqueeze(0)
                    else:
                        cropped = cropped.unsqueeze(2)
                mem_enc_fn = getattr(self, "memory_used_encode", None)
                memory_used = int(mem_enc_fn(cropped.shape, self.vae_dtype) or 0) if callable(mem_enc_fn) else 0
                keep_extra = (fsm, getattr(fsm, "_qf", None))
                ensure_fn = getattr(fsm, "_ensure_native_handle_or_fallback", None)
                stage_res = qfe.prepare_native_stage_vram(
                    getattr(self, "patcher", None),
                    memory_used,
                    self.device,
                    ensure_ready_fn=(lambda: ensure_fn(self.device)) if callable(ensure_fn) else None,
                    keep_patchers=keep_extra,
                    force_full_load=bool(getattr(self, "disable_offload", False)),
                    register_on_gpu=True,
                    is_heavy_stage=False,
                    cmm=mm,
                )
                if not stage_res.ready:
                    return super().encode(pixel_samples)

                import contextlib as _cl  # noqa: PLC0415

                dev_ctx_fn = getattr(mm, "cuda_device_context", None)
                dev_ctx = dev_ctx_fn(self.device) if callable(dev_ctx_fn) else _cl.nullcontext()
                do_tile = False
                samples = None
                with dev_ctx:
                    try:
                        free_fn = getattr(self.patcher, "get_free_memory", None)
                        free_memory = int(free_fn(self.device)) if callable(free_fn) else 0
                        batch_number = max(1, int(free_memory / max(1, memory_used))) if free_memory > 0 else 1
                        for x in range(0, cropped.shape[0], batch_number):
                            pixels_in = self.process_input(cropped[x : x + batch_number]).to(dtype=self.vae_dtype)
                            if getattr(fsm, "comfy_has_chunked_io", False):
                                out = fsm.encode(pixels_in, device=self.device)
                            else:
                                out = fsm.encode(pixels_in.to(self.device))
                            out = out.to(device=self.output_device, dtype=self.vae_output_dtype())
                            if samples is None:
                                samples = torch.empty(
                                    (cropped.shape[0],) + tuple(out.shape[1:]),
                                    device=self.output_device,
                                    dtype=self.vae_output_dtype(),
                                )
                            samples[x : x + batch_number] = out
                    except Exception as exc:
                        if not _h3a._is_oom_error(exc):
                            raise
                        _log.warning(
                            "Warning: Ran out of memory when regular VAE encoding, retrying with tiled VAE encoding."
                        )
                        do_tile = True
                    if do_tile:
                        mm.soft_empty_cache()
                        if self.latent_dim == 3:
                            tile = 256
                            overlap = tile // 4
                            if getattr(self, "handles_tiling", False) and callable(
                                getattr(self, "_encode_tiled_owned", None)
                            ):
                                samples = self._encode_tiled_owned(
                                    cropped, tile_x=tile, tile_y=tile, overlap=overlap
                                )
                            else:
                                samples = self.encode_tiled_3d(
                                    cropped, tile_x=tile, tile_y=tile, overlap=(1, overlap, overlap)
                                )
                        elif self.latent_dim == 1 or getattr(self, "extra_1d_channel", None) is not None:
                            samples = self.encode_tiled_1d(cropped)
                        else:
                            samples = self.encode_tiled_(cropped)
                if self.format_encoded is not None:
                    samples = self.format_encoded(samples)
                try:
                    if __package__:
                        from ..cond_select import _facade_ns as _qfcs  # noqa: PLC0415
                    else:
                        from ..cond_select import _facade_ns as _qfcs  # noqa: PLC0415
                except Exception:  # noqa: BLE001
                    _qfcs = None
                if _qfcs is not None and callable(getattr(_qfcs, "_record_vae_encode_provenance", None)):
                    _qfcs._record_vae_encode_provenance(self, pixel_samples, samples, tiled=do_tile)
                return samples

        _h3a._COMFY_CLASSES_CACHE = (_QuantFunc36LVideoVAE, _QuantFuncH3ComfyVAE)
        return _h3a._COMFY_CLASSES_CACHE


def _h3_vae_stage_vram_bytes(
    vae_weights_bytes,
    base_work_bytes,
    floor_bytes,
    device,
    *,
    vram_budget_bytes=0,
    is_video_decode=False,
):
    """Compute H3 VAE cross-stage VRAM demand: weights + untiled/balanced working set + reserve, capped at 95%."""
    weights = max(0, int(vae_weights_bytes or 0))
    work_mult = _h3a._H3_VAE_VIDEO_DECODE_WORK_MULT if is_video_decode else _h3a._H3_VAE_UNTILED_WORK_MULT
    work = max(int(base_work_bytes or 0) * work_mult, int(floor_bytes or 0))
    total_vram = qfe.cuda_total_vram_bytes(device) if qfe is not None else 0
    if qfe is not None and callable(getattr(qfe, "stage_vram_safety_margin_bytes", None)):
        headroom = int(
            qfe.stage_vram_safety_margin_bytes(
                device, total_vram_bytes=total_vram, vram_budget_bytes=vram_budget_bytes
            )
        )
    else:
        headroom = _h3a._VRAM_HEADROOM_MIN_BYTES
    raw_total = weights + work + headroom
    if qfe is not None and callable(getattr(qfe, "compute_stage_vram_target_bytes", None)):
        return int(qfe.compute_stage_vram_target_bytes(raw_total, total_vram, is_vae=True))
    return raw_total


def _h3_vae_estimate_decode_base(frames, height, width, dt_size, chunk_frames):
    fixed = 110_000_000 if frames <= 22 else 270_000_000
    f_eff = min(frames, chunk_frames + 2)
    return int((9.5 * f_eff * height * width + fixed) * dt_size * 1.03)


def _h3_vae_estimate_encode_base(frames, height, width, dt_size, clip_length):
    fixed = 110_000_000 if frames == 1 else 1_300_000_000
    epp = 7 if frames == 1 else 9.5
    f_eff = min(frames, clip_length)
    return int((epp * f_eff * height * width + fixed) * dt_size * 1.03)


def _resolve_vae_backend(backend=None):
    if backend is not None:
        if not isinstance(backend, str) or backend not in _h3a._VALID_VAE_BACKENDS:
            raise ValueError(
                f"QuantFuncH3VAE: backend must be one of {list(_h3a._VALID_VAE_BACKENDS)}, got {backend!r}"
            )
        if backend != "auto":
            return backend
    raw = os.environ.get(_h3a._ENV_VAE_BACKEND, "auto")
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    if not mode:
        return "auto"
    if mode not in _h3a._VALID_VAE_BACKENDS:
        raise ValueError(
            f"QuantFuncH3VAE: {_h3a._ENV_VAE_BACKEND} must be one of {list(_h3a._VALID_VAE_BACKENDS)}, got {raw!r}"
        )
    return mode


def _resolve_vae_producer_stream(z_in):
    if getattr(z_in.device, "type", None) != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        cs = torch.cuda.current_stream(z_in.device)
        raw = int(getattr(cs, "cuda_stream", 0) or 0)
        return raw if raw != 0 else 1
    except Exception:  # noqa: BLE001
        return 0


def _torch_to_qf_vae_dtype(dt):
    return {
        torch.float32: qfe.QF_DTYPE_FP32,
        torch.float16: qfe.QF_DTYPE_FP16,
        torch.bfloat16: qfe.QF_DTYPE_BF16,
        torch.uint8: qfe.QF_DTYPE_UINT8,
    }.get(dt)


def _vae_stat_for_cache(path):
    path_s = os.fspath(path)
    if os.path.islink(path_s) and not os.path.exists(path_s):
        raise ValueError(f"QuantFuncH3VAE: checkpoint path is a broken symlink: {path_s!r}")
    try:
        st = os.stat(path_s)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"QuantFuncH3VAE: checkpoint path is not a regular file: {path_s!r}")
    if int(st.st_ino) == 0:
        return None
    return st


def _vae_lib_cache_token(lib):
    handle = getattr(lib, "_handle", None)
    return ("dso", int(handle)) if handle is not None else ("lib_id", id(lib))


def _sanitize_vae_cfg_for_key(create_cfg):
    """Redact api_key to a SHA-256 prefix before storing config in cache/lock/recipe keys."""
    if not isinstance(create_cfg, dict) or not create_cfg.get("api_key"):
        return create_cfg
    redacted = dict(create_cfg)
    raw_key = str(redacted.pop("api_key"))
    redacted["api_key_sha256"] = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    return redacted


def _vae_cache_key(lib, weights_path, device_id, create_cfg):
    st = _vae_stat_for_cache(weights_path)
    if st is None:
        return None
    realpath = os.path.realpath(os.fspath(weights_path))
    cfg_key = json.dumps(
        _sanitize_vae_cfg_for_key(create_cfg), sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    return (
        _vae_lib_cache_token(lib),
        realpath,
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(device_id),
        cfg_key,
    )


def _vae_estimate_cache_key(lib, weights_path, device_id, create_cfg):
    ckey = _vae_cache_key(lib, weights_path, device_id, create_cfg)
    if ckey is None:
        return None
    return ckey + (os.environ.get("QF_BACKEND", ""),)


def _vae_create_lock_for(ckey):
    with _h3a._VAE_CACHE_LOCK:
        lock = _h3a._VAE_CREATE_LOCKS.get(ckey)
        if lock is None:
            lock = threading.Lock()
            _h3a._VAE_CREATE_LOCKS[ckey] = lock
        return lock


def _estimate_vae_vram_cached(lib, weights_path, device_id, create_cfg, *, is_audio=False):
    if qfe is None:
        return None
    if is_audio:
        if not qfe.has_native_audio_api(lib):
            return qfe.ColdNeed(None, None)
    elif not qfe.has_native_vae_api(lib):
        return qfe.ColdNeed(None, None)
    key = _vae_estimate_cache_key(lib, weights_path, device_id, create_cfg)
    if key is not None and _h3a._VAE_ESTIMATE_CACHE is not None:
        hit = _h3a._VAE_ESTIMATE_CACHE.get(key, lib=lib)
        if hit is not None:
            return hit
    ov_key, ov_url, ov_cache = (
        qfe._extract_auth_overrides_from_config(create_cfg)
        if callable(getattr(qfe, "_extract_auth_overrides_from_config", None))
        else (None, None, None)
    )
    _fatal_types = tuple(
        c
        for c in (
            getattr(qfe, "_AuthRuntimeError", None),
            getattr(qfe, "QFVaeUnsupportedError", None),
            RuntimeError,
            MemoryError,
        )
        if isinstance(c, type) and issubclass(c, BaseException)
    )
    try:
        if is_audio:
            params = qfe.make_audio_vae_create_params(
                weights_path=weights_path, device_id=device_id, config_json=create_cfg
            )
            cold = qfe.estimate_audio_vae_vram(
                lib, params, api_key_override=ov_key, server_url=ov_url, cache_dir=ov_cache
            )
        else:
            params = qfe.make_vae_create_params(
                weights_path=weights_path, device_id=device_id, config_json=create_cfg
            )
            cold = qfe.estimate_vae_vram(
                lib, params, api_key_override=ov_key, server_url=ov_url, cache_dir=ov_cache
            )
    except _fatal_types:
        raise
    except Exception as exc:  # noqa: BLE001
        cold = qfe.ColdNeed(None, str(exc))
    if key is not None and _h3a._VAE_ESTIMATE_CACHE is not None and cold is not None and cold.bytes is not None:
        _h3a._VAE_ESTIMATE_CACHE.put(key, cold, lib=lib)
    return cold


def _register_vae_consumer_locked(ckey, consumer):
    if consumer is None:
        return
    refs = [r for r in _h3a._VAE_CONSUMERS.get(ckey, ()) if r() is not None]
    if not any(r() is consumer for r in refs):
        refs.append(weakref.ref(consumer))
    _h3a._VAE_CONSUMERS[ckey] = refs


def _peek_vae_handle(lib, weights_path, device_id, create_cfg):
    ckey = _vae_cache_key(lib, weights_path, device_id, create_cfg)
    if ckey is None:
        return None
    with _h3a._VAE_CACHE_LOCK:
        _wait_if_vae_key_sweeping_locked(ckey)
        eng = _h3a._VAE_CACHE.get(ckey)
        if eng is not None and eng.vae is not None and eng.lib is lib:
            return eng, ckey
    return None


def _retire_vae_handle(ckey, requester=None, *, keep_requester_if_foreign=False, expected_real=None):
    """Unsubscribe requester (unless keep_requester_if_foreign and a foreign consumer lives); destroy outside lock if last."""
    eng = None
    with _h3a._VAE_CACHE_LOCK:
        _wait_if_vae_key_sweeping_locked(ckey)
        if expected_real is not None and _h3a._VAE_CACHE.get(ckey) is not expected_real:
            return False
        if ckey in _h3a._VAE_CONSUMERS:
            all_live = []
            refs = []
            for r in _h3a._VAE_CONSUMERS.get(ckey, ()):
                obj = r()
                if obj is not None:
                    all_live.append(r)
                    if (requester is None or obj is not requester):
                        refs.append(r)
            if refs and keep_requester_if_foreign:
                _h3a._VAE_CONSUMERS[ckey] = all_live
                return False
            if refs:
                _h3a._VAE_CONSUMERS[ckey] = refs
                return False
            _h3a._VAE_CONSUMERS.pop(ckey, None)
        eng = _h3a._VAE_CACHE.pop(ckey, None)
    if eng is not None:
        try:
            eng.destroy()
        except Exception:  # noqa: BLE001
            pass
        return True
    return False


def _dead_vae_handles_bytes():
    """Return (count, held_bytes) for cached native VAE handles with zero live consumers."""
    with _h3a._VAE_CACHE_LOCK:
        count = 0
        total = 0
        for k, h in list(_h3a._VAE_CACHE.items()):
            refs = [r for r in _h3a._VAE_CONSUMERS.get(k, ()) if r() is not None]
            if refs:
                _h3a._VAE_CONSUMERS[k] = refs
                continue
            count += 1
            cold = getattr(h, "cold_estimate", None)
            cold_b = int(getattr(cold, "bytes", 0) or 0) if cold is not None else 0
            total += max(
                int(getattr(h, "host_weight_bytes", 0) or 0),
                int(getattr(h, "capacity_bytes", 0) or 0),
                cold_b,
            )
        return count, total


def _sweep_dead_vae_handles(keep_key=None):
    retain_mru = (
        keep_key is None
        and _IN_VRAM_PRESSURE_VAE_SWEEP.get()
        and not _is_hard_release_all_active()
    )
    tid = threading.get_ident()
    with _h3a._VAE_CACHE_LOCK:
        dead_keys = []
        live_count = 0
        for k in list(_h3a._VAE_CACHE.keys()):
            if k == keep_key or k in _h3a._VAE_SWEEPING_KEYS:
                continue
            refs = [r for r in _h3a._VAE_CONSUMERS.get(k, ()) if r() is not None]
            if refs:
                _h3a._VAE_CONSUMERS[k] = refs
                live_count += 1
            else:
                dead_keys.append(k)
        mru_candidate = None
        if retain_mru and live_count == 0 and dead_keys:
            cand_k = dead_keys[-1]
            cand_eng = _h3a._VAE_CACHE.get(cand_k)
            if (
                qfe is not None
                and cand_eng is not None
                and getattr(cand_eng, "vae", None) is not None
                and callable(getattr(cand_eng, "unload_vram", None))
                and callable(getattr(cand_eng, "resident_vram_bytes", None))
            ):
                _h3a._VAE_SWEEPING_KEYS[cand_k] = tid
                mru_candidate = (cand_k, cand_eng)
                dead_keys = dead_keys[:-1]
    if mru_candidate is not None:
        cand_k, cand_eng = mru_candidate
        keep_mru = False
        try:
            res_before = 0
            freed_reported = False
            if _is_host_ram_healthy_for_mru_vae():
                try:
                    res_before = int(cand_eng.resident_vram_bytes())
                    if res_before > 0:
                        if callable(getattr(qfe, "offload_handle_vram_with_oom_fallback", None)):
                            freed, retired = qfe.offload_handle_vram_with_oom_fallback(
                                cand_eng, 0, allow_retire=True, non_blocking=True, raise_non_oom=True,
                            )
                            freed_reported = bool(retired or int(freed or 0) > 0)
                        else:
                            freed = int(cand_eng.unload_vram(0) or 0)
                            retired = False
                            if freed > 0 and callable(getattr(qfe, "note_free_memory_native_freed", None)):
                                qfe.note_free_memory_native_freed(max(1, freed))
                                freed_reported = True
                        if not retired:
                            res_after = int(cand_eng.resident_vram_bytes())
                            keep_mru = (res_after == 0 and getattr(cand_eng, "vae", None) is not None)
                    else:
                        keep_mru = getattr(cand_eng, "vae", None) is not None
                except Exception:  # noqa: BLE001
                    keep_mru = False
            if not keep_mru:
                if (
                    _retire_vae_handle(cand_k, requester=None, expected_real=cand_eng)
                    and not freed_reported
                    and callable(getattr(qfe, "note_free_memory_native_freed", None))
                ):
                    qfe.note_free_memory_native_freed(max(1, res_before))
        finally:
            with _h3a._VAE_CACHE_LOCK:
                if _h3a._VAE_SWEEPING_KEYS.get(cand_k) == tid:
                    _h3a._VAE_SWEEPING_KEYS.pop(cand_k, None)
                _h3a._VAE_SWEEP_COND.notify_all()
    freed_total = 0
    for k in dead_keys:
        with _h3a._VAE_CACHE_LOCK:
            vh = _h3a._VAE_CACHE.get(k)
        before = qfe.safe_resident_vram_bytes(vh, non_blocking=True) if (qfe is not None and vh is not None) else 0
        if _retire_vae_handle(k, requester=None):
            freed_total += max(0, before)
    return freed_total


def clear_vae_cache():
    """Immediately retire and destroy all cached native VAE handles with zero live consumers."""
    with _h3a._VAE_CACHE_LOCK:
        dead_keys = []
        for k in list(_h3a._VAE_CACHE.keys()):
            refs = [r for r in _h3a._VAE_CONSUMERS.get(k, ()) if r() is not None]
            if refs:
                _h3a._VAE_CONSUMERS[k] = refs
            else:
                dead_keys.append(k)
    retired = 0
    for k in dead_keys:
        if _retire_vae_handle(k, requester=None):
            retired += 1
    return retired


def _get_or_create_vae_handle(
    lib, weights_path, device_id, create_cfg, consumer, *, cold_estimate=None, is_audio=False
):
    handle_cls = qfe.QFAudioVaeEngineHandle if is_audio else qfe.QFVaeEngineHandle
    ckey = _vae_cache_key(lib, weights_path, device_id, create_cfg)
    if ckey is None:
        _sweep_dead_vae_handles(keep_key=None)
        start_epoch = _h3a._VAE_CACHE_STATE.shutdown_epoch
        if sys.is_finalizing():
            raise RuntimeError("QuantFunc VAE create aborted by shutdown")
        real = handle_cls.create(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=create_cfg,
            cold_estimate=cold_estimate,
        )
        if _h3a._VAE_CACHE_STATE.shutdown_epoch != start_epoch or sys.is_finalizing():
            real.destroy()
            raise RuntimeError("QuantFunc VAE create aborted by shutdown")
        return real, None

    with _h3a._VAE_CACHE_LOCK:
        _wait_if_vae_key_sweeping_locked(ckey)
        eng = _h3a._VAE_CACHE.get(ckey)
        if eng is not None:
            if eng.vae is not None and eng.lib is lib:
                _h3a._VAE_CACHE.move_to_end(ckey)
                _register_vae_consumer_locked(ckey, consumer)
                return eng, ckey
            if eng.vae is None:
                _h3a._VAE_CACHE.pop(ckey, None)
                _h3a._VAE_CONSUMERS.pop(ckey, None)

    with _vae_create_lock_for(ckey):
        with _h3a._VAE_CACHE_LOCK:
            _wait_if_vae_key_sweeping_locked(ckey)
            eng = _h3a._VAE_CACHE.get(ckey)
            if eng is not None and eng.vae is not None and eng.lib is lib:
                _h3a._VAE_CACHE.move_to_end(ckey)
                _register_vae_consumer_locked(ckey, consumer)
                return eng, ckey

        _sweep_dead_vae_handles(keep_key=ckey)
        if cold_estimate is None:
            cold_estimate = _estimate_vae_vram_cached(
                lib, weights_path, device_id, create_cfg, is_audio=is_audio
            )

        start_epoch = _h3a._VAE_CACHE_STATE.shutdown_epoch
        if sys.is_finalizing():
            raise RuntimeError("QuantFunc VAE create aborted by shutdown")

        real = handle_cls.create(
            lib,
            weights_path=weights_path,
            device_id=device_id,
            config_json=create_cfg,
            cold_estimate=cold_estimate,
        )

        cold_bytes = int(getattr(cold_estimate, "bytes", 0) or 0) if cold_estimate is not None else 0
        min_off = int(getattr(cold_estimate, "min_offload_bytes", 0) or 0) if cold_estimate is not None else 0
        rec_mode = getattr(cold_estimate, "recommended_offload_mode", None) if cold_estimate is not None else None
        actual_res = 0
        try:
            actual_res = int(real.resident_vram_bytes() or 0)
        except Exception:  # noqa: BLE001
            actual_res = 0
        if cold_bytes > 0:
            if rec_mode == 1 and (actual_res > 0 or min_off > 0):
                real.capacity_bytes = min(cold_bytes, max(actual_res, min_off))
            else:
                real.capacity_bytes = max(actual_res, cold_bytes)
        elif actual_res > 0:
            real.capacity_bytes = max(int(getattr(real, "capacity_bytes", 0) or 0), actual_res)

        evict_engs = []
        stored_ckey = ckey
        with _h3a._VAE_CACHE_LOCK:
            if _h3a._VAE_CACHE_STATE.shutdown_epoch != start_epoch or sys.is_finalizing():
                aborted = True
            else:
                aborted = False
                existing = _h3a._VAE_CACHE.get(ckey)
                if existing is not None and existing.vae is not None and existing.lib is not lib:
                    # Different live lib colliding on ckey: do not clobber existing live consumers.
                    stored_ckey = None
                else:
                    if existing is not None and existing.vae is None:
                        _h3a._VAE_CACHE.pop(ckey, None)
                        _h3a._VAE_CONSUMERS.pop(ckey, None)
                    if ckey not in _h3a._VAE_CACHE and len(_h3a._VAE_CACHE) >= _h3a._VAE_CACHE_MAX_ENTRIES:
                        for old_k in list(_h3a._VAE_CACHE.keys()):
                            if len(_h3a._VAE_CACHE) < _h3a._VAE_CACHE_MAX_ENTRIES:
                                break
                            refs = [r for r in _h3a._VAE_CONSUMERS.get(old_k, ()) if r() is not None]
                            if refs:
                                _h3a._VAE_CONSUMERS[old_k] = refs
                                continue
                            _h3a._VAE_CONSUMERS.pop(old_k, None)
                            old_eng = _h3a._VAE_CACHE.pop(old_k, None)
                            if old_eng is not None:
                                evict_engs.append(old_eng)
                    if ckey in _h3a._VAE_CACHE or len(_h3a._VAE_CACHE) < _h3a._VAE_CACHE_MAX_ENTRIES:
                        _h3a._VAE_CACHE[ckey] = real
                        _h3a._VAE_CACHE.move_to_end(ckey)
                        _register_vae_consumer_locked(ckey, consumer)
                    else:
                        stored_ckey = None
        if aborted:
            try:
                real.destroy()
            finally:
                raise RuntimeError("QuantFunc VAE create aborted by shutdown")
        for old_eng in evict_engs:
            try:
                old_eng.destroy()
            except Exception:  # noqa: BLE001
                pass
        return real, stored_ckey


def _drain_vae_cache_for_shutdown():
    """Drain cached native VAE handles at exit without acquiring per-key create locks."""
    with _h3a._VAE_CACHE_LOCK:
        _h3a._VAE_CACHE_STATE.shutdown_epoch = next(_h3a._VAE_SHUTDOWN_EPOCH_GEN)
        entries = list(_h3a._VAE_CACHE.values())
        _h3a._VAE_CACHE.clear()
        _h3a._VAE_CONSUMERS.clear()
    for eng in entries:
        try:
            fn = getattr(eng, "_destroy_for_shutdown", None)
            if callable(fn):
                fn()
            else:
                eng.destroy()
        except Exception:  # noqa: BLE001
            pass


class QFLazyVaeEngine:
    """Deferred QFVaeEngineHandle proxy: cold queries stay zero-create; materializes on first decode."""

    def __init__(
        self,
        *,
        lib,
        weights_path,
        device_id,
        create_cfg,
        vram_budget_bytes=0,
        recipe_key=None,
        cold_fallback_bytes=0,
        is_audio=False,
        explicit_api_key=True,
        auth_from_defaults=False,
    ):
        self._lib = lib
        self._weights_path = os.fspath(weights_path)
        self._device_id = int(device_id)
        cfg_copy = dict(create_cfg)
        popped_key = cfg_copy.pop("api_key", None)
        self._explicit_api_key = bool(explicit_api_key)
        self._auth_from_defaults = bool(auth_from_defaults)
        self._secret_api_key = popped_key if self._explicit_api_key else None
        self._create_cfg = cfg_copy
        self.vram_budget_bytes = int(vram_budget_bytes or 0)
        self._recipe_key = recipe_key
        self._cold_fallback_bytes = int(cold_fallback_bytes or 0)
        self._is_audio = bool(is_audio)
        self._lock = threading.RLock()
        self._real = None
        self._ckey = None
        self._bound_recipe_key = None
        self._destroyed = False
        self.capacity_bytes = 0
        with _h3a._LIVE_LAZY_VAE_ENGINES_LOCK:
            _h3a._LIVE_LAZY_VAE_ENGINES.add(self)

    def _is_live_defaults(self):
        return bool(getattr(self, "_auth_from_defaults", False) and not getattr(self, "_explicit_api_key", True))

    def _drop_dead_real(self):
        if self._real is not None and getattr(self._real, "vae", None) is None:
            self._real = None
            self._ckey = None
            self._bound_recipe_key = None
            self.capacity_bytes = 0

    @property
    def materialized(self):
        return self._real is not None and getattr(self._real, "vae", None) is not None

    @property
    def device_id(self):
        return self._device_id if self._real is None else int(getattr(self._real, "device_id", self._device_id))

    @property
    def lib(self):
        return self._lib if self._real is None else self._real.lib

    @property
    def vae(self):
        return None if self._real is None else self._real.vae

    def _recipe_key_for_cfg(self, eff_cfg):
        try:
            rk = _vae_cache_key(self._lib, self._weights_path, self._device_id, eff_cfg)
        except ValueError:
            rk = None
        if rk is None:
            # Unique per-instance identity when uncacheable (e.g., st_ino == 0) so
            # unload_node.py never aliases two distinct one-shot VAE handles.
            return ("oneshot_vae", id(self))
        return rk

    def _current_recipe_key(self):
        if self._is_live_defaults():
            return self._recipe_key_for_cfg(self._effective_create_cfg())
        return self._recipe_key

    def _engine_identity(self):
        with self._lock:
            is_live_defaults = self._is_live_defaults()
            if self._real is not None:
                if getattr(self._real, "vae", None) is None:
                    self._drop_dead_real()
                else:
                    if is_live_defaults:
                        live_rk = self._current_recipe_key()
                        bound_rk = getattr(self, "_bound_recipe_key", None)
                        if bound_rk is None:
                            bound_rk = self._ckey
                        if bound_rk is not None and live_rk != bound_rk:
                            return ("stale_vae", bound_rk, live_rk)
                        return ("recipe", bound_rk if bound_rk is not None else live_rk)
                    if self._ckey is not None:
                        return ("recipe", self._ckey)
                    bound_rk = getattr(self, "_bound_recipe_key", None)
                    if bound_rk is not None:
                        return ("recipe", bound_rk)
                    if self._recipe_key is not None:
                        return ("recipe", self._recipe_key)
                    vae_ptr = self._real.vae
                    val = getattr(vae_ptr, "value", vae_ptr)
                    if val is None:
                        return None
                    lib = self._real.lib
                    lib_id = qfe.library_identity(lib) if qfe is not None and lib is not None else ("id", id(lib))
                    return ("vae", lib_id, int(val))
            if self._destroyed:
                return None
            if is_live_defaults:
                return ("recipe", self._current_recipe_key())
            if self._recipe_key is not None:
                return ("recipe", self._recipe_key)
            return None

    def _effective_create_cfg(self):
        cfg = dict(self._create_cfg)
        if getattr(self, "_explicit_api_key", True):
            if getattr(self, "_secret_api_key", None):
                cfg["api_key"] = self._secret_api_key
        elif getattr(self, "_auth_from_defaults", False) and qfe is not None:
            mem_key = None
            ak_mod = _qf_fac_vae.loaded_submodule("qf_api_key", __package__) or sys.modules.get("qf_api_key")
            eff_fn = getattr(ak_mod, "effective_api_key", None) if ak_mod is not None else None
            if callable(eff_fn):
                mem_key = eff_fn()
            auth_reader = getattr(qfe, "_read_auth_config_defaults", None)
            if callable(auth_reader):
                def_key, def_url, def_cache = auth_reader()
                eff_key = mem_key if isinstance(mem_key, str) else def_key
                if isinstance(eff_key, str) and eff_key.strip():
                    cfg["api_key"] = eff_key.strip()
                else:
                    cfg.pop("api_key", None)
                if isinstance(def_url, str) and def_url.strip():
                    cfg["server_url"] = def_url.strip()
                else:
                    cfg.pop("server_url", None)
                if isinstance(def_cache, str) and def_cache.strip():
                    cfg["cache_dir"] = def_cache.strip()
                else:
                    cfg.pop("cache_dir", None)
        return cfg

    def cold_vram_need_bytes(self, *, allow_network_estimate=True):
        with self._lock:
            self._drop_dead_real()
            real = self._real
            bound_rk = getattr(self, "_bound_recipe_key", None)
            if bound_rk is None:
                bound_rk = self._ckey
            is_live_defaults = self._is_live_defaults()
        if real is not None:
            if not is_live_defaults or bound_rk is None or self._current_recipe_key() == bound_rk:
                return real.cold_vram_need_bytes()
        if not allow_network_estimate:
            sealed_fn = getattr(qfe, "is_sealed_safetensors_header_fast", None) if qfe is not None else None
            if callable(sealed_fn) and sealed_fn(self._weights_path):
                return qfe.ColdNeed(None, None)
        return _estimate_vae_vram_cached(
            self._lib, self._weights_path, self._device_id, self._effective_create_cfg(), is_audio=self._is_audio
        )

    def resident_vram_bytes(self):
        with self._lock:
            self._drop_dead_real()
            if self._destroyed or self._real is None:
                return 0
            real = self._real
        return int(real.resident_vram_bytes())

    def unload_vram(self, bytes_requested=_h3a._UNSET):
        u64_max = qfe.QF_UINT64_MAX if qfe is not None else (1 << 64) - 1
        if bytes_requested is _h3a._UNSET:
            bytes_requested = u64_max
        qfe._validate_uint64_bytes(bytes_requested)
        with self._lock:
            self._drop_dead_real()
            if self._destroyed or self._real is None:
                return 0
            real = self._real
        return int(real.unload_vram(bytes_requested))

    def ensure(self):
        old_real = None
        old_ckey = None
        with self._lock:
            self._drop_dead_real()
            if self._destroyed:
                raise RuntimeError("QuantFuncH3VAE: native VAE handle has been destroyed")
            if self._real is not None:
                if self._is_live_defaults():
                    live_rk = self._current_recipe_key()
                    bound_rk = getattr(self, "_bound_recipe_key", None)
                    if bound_rk is None:
                        bound_rk = self._ckey
                    if bound_rk is not None and live_rk == bound_rk:
                        return self._real
                    old_real = self._real
                    old_ckey = self._ckey
                    self._real = None
                    self._ckey = None
                    self._bound_recipe_key = None
                    self.capacity_bytes = 0
                else:
                    return self._real
        if old_real is not None:
            if old_ckey is not None:
                _retire_vae_handle(old_ckey, requester=self, expected_real=old_real)
            else:
                try:
                    old_real.destroy()
                except Exception:  # noqa: BLE001
                    pass
        with self._lock:
            self._drop_dead_real()
            if self._destroyed:
                raise RuntimeError("QuantFuncH3VAE: native VAE handle has been destroyed")
            if self._real is not None:
                return self._real
            eff_cfg = self._effective_create_cfg()
            pre_create_rk = self._recipe_key_for_cfg(eff_cfg)
            cold = _estimate_vae_vram_cached(
                self._lib, self._weights_path, self._device_id, eff_cfg, is_audio=self._is_audio
            )
            real, ckey = _get_or_create_vae_handle(
                self._lib,
                self._weights_path,
                self._device_id,
                eff_cfg,
                self,
                cold_estimate=cold,
                is_audio=self._is_audio,
            )
            self._real = real
            self._ckey = ckey
            bound_rk = ckey if ckey is not None else pre_create_rk
            self._bound_recipe_key = bound_rk
            if self._is_live_defaults():
                self._recipe_key = bound_rk
            self.capacity_bytes = int(getattr(real, "capacity_bytes", 0) or 0)
            return self._real

    def query_output_shape(self, params):
        return self.ensure().query_output_shape(params)

    def decode(self, params):
        return self.ensure().decode(params)

    def decode_batch(self, params):
        return self.ensure().decode_batch(params)

    def has_encoder(self):
        return self.ensure().has_encoder()

    def query_encode_output_shape(self, params):
        return self.ensure().query_encode_output_shape(params)

    def encode(self, params):
        return self.ensure().encode(params)

    def retire_for_full_unload(self):
        """Retire cached or uncached native VAE handle directly (zero D2H) during unload_all_models if unshared."""
        with self._lock:
            self._drop_dead_real()
            if self._destroyed or self._real is None:
                return False
            real = self._real
            ckey = self._ckey
            bound_rk = getattr(self, "_bound_recipe_key", None)
            cap = self.capacity_bytes
            self._real = None
            self._ckey = None
            self._bound_recipe_key = None
            self.capacity_bytes = 0
        retired = False
        if ckey is None:
            try:
                shared = bool(qfe._is_raw_handle_shared_in_caches(real))
                if not shared:
                    with _h3a._LIVE_LAZY_VAE_ENGINES_LOCK:
                        shared = any(
                            eng is not self and getattr(eng, "_real", None) is real
                            for eng in _h3a._LIVE_LAZY_VAE_ENGINES
                        )
                if not shared and int(getattr(real, "_active_native_calls", 0) or 0) == 0:
                    retire_raw = getattr(real, "_retire_on_oom", None)
                    if callable(retire_raw):
                        retired = bool(retire_raw())
            except Exception:  # noqa: BLE001
                retired = False
            finally:
                if not retired:
                    with self._lock:
                        if self._real is None and not self._destroyed and getattr(real, "vae", None) is not None:
                            self._real = real
                            self._ckey = None
                            self._bound_recipe_key = bound_rk
                            self.capacity_bytes = cap
                else:
                    with self._lock:
                        if self._real is real:
                            self._real = None
                            self._ckey = None
                            self._bound_recipe_key = None
                            self.capacity_bytes = 0
            return retired
        try:
            retired = bool(
                _retire_vae_handle(ckey, requester=self, keep_requester_if_foreign=True, expected_real=real)
            )
        finally:
            if not retired:
                with self._lock:
                    if self._real is None and not self._destroyed and getattr(real, "vae", None) is not None:
                        self._real = real
                        self._ckey = ckey
                        self._bound_recipe_key = bound_rk
                        self.capacity_bytes = cap
            else:
                with self._lock:
                    if self._real is real:
                        self._real = None
                        self._ckey = None
                        self._bound_recipe_key = None
                        self.capacity_bytes = 0
        return retired

    def destroy(self):
        with self._lock:
            if self._destroyed:
                return
            self._destroyed = True
            real = self._real
            ckey = self._ckey
            self._real = None
            self._ckey = None
            self._bound_recipe_key = None
            self.capacity_bytes = 0
        if ckey is not None:
            _retire_vae_handle(ckey, requester=self)
        elif real is not None:
            try:
                real.destroy()
            except Exception:  # noqa: BLE001
                pass


@_console_safe_methods
class _QuantFuncNativeVaeModel(nn.Module):
    """ComfyUI first_stage_model backed by PC Engine qf_vae_t with dtype-aware output_buffer writes."""

    comfy_has_chunked_io = True
    _qf_is_minimax_h3_video_vae = True
    _qf_is_native_vae = True

    def __init__(
        self,
        spec,
        target_dtype,
        attention_mode,
        handle,
        *,
        cold_fallback_bytes=0,
        target_device=None,
        require_native=False,
        parallel_devices=None,
    ):
        super().__init__()
        defaults = _h3a._minimax_h3_defaults()
        self.spec = spec
        self.arch = spec.arch
        self.sealed_arch_hint = getattr(spec, "sealed_arch_hint", None)
        self.attention_mode = attention_mode
        self.compute_dtype = target_dtype
        self._qf = handle
        self._qf_cold_fallback_bytes = int(cold_fallback_bytes or 0)
        self._target_device = None if target_device is None else torch.device(target_device)
        self._parallel_devices = tuple(int(d) for d in parallel_devices) if parallel_devices else None
        self._require_native = bool(require_native)
        self._backend_lock = threading.RLock()
        self._python_fallback = None
        self.model_loaded_weight_memory = 0
        self.latent_channels = int(spec.latent_channels)
        self.out_channels = int(spec.out_channels)
        self.vae_ratio = int(spec.vae_ratio)
        self.vae_ratio_t = int(spec.vae_ratio_t)
        if self.vae_ratio_t == 1:
            self.time_block = 1
            self.time_shift = 0
            self.clip_length = 1
            self.token_drop = 0
            self.tokens_chunk_size = 1
            self.token_overlap = 0
        else:
            self.time_block = int(defaults["time_block"])
            self.time_shift = int(defaults["time_shift"])
            self.clip_length = int(defaults["clip_length"])
            self.token_drop = int(defaults["token_drop"])
            self.tokens_chunk_size = self.time_block
            self.token_overlap = self.time_shift
        self.tile_size = int(defaults["tile_size"])
        self.tile_overlap_min = int(defaults["tile_overlap_min"])
        self.noncausal = (spec.arch in ("sol", "crisp"))
        self.still_frame = None
        self.has_encoder = bool(spec.has_encoder)
        self.encoder = None
        self.quant_conv = None
        self._encoder_lock = threading.Lock()
        self._qf_patchers = weakref.WeakSet()

        mean_vals, std_vals = _h3a._validate_latent_stats(spec.latents_mean, spec.latents_std, self.latent_channels)
        self.register_buffer("latents_mean", torch.tensor(mean_vals, dtype=torch.float32))
        self.register_buffer("latents_std", torch.tensor(std_vals, dtype=torch.float32))
        self.register_buffer(
            "pixel_mean",
            torch.tensor(defaults["pixel_mean"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(defaults["pixel_std"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )

    def _apply(self, fn, recurse=True):
        return _h3v._apply_with_fp32_guard(self, super()._apply, fn, recurse, None)

    def decode_output_shape(self, input_shape, *, layout_bthwc=False):
        return _h3v._h3_decode_output_shape(
            input_shape,
            latent_channels=self.latent_channels,
            out_channels=self.out_channels,
            time_block=self.time_block,
            vae_ratio_t=self.vae_ratio_t,
            vae_ratio=self.vae_ratio,
            layout_bthwc=layout_bthwc,
        )

    def memory_required(self, input_shape=None, cond_shapes=None, **_kw):
        if self._qf is not None and callable(getattr(self._qf, "cold_vram_need_bytes", None)):
            try:
                cold = self._qf.cold_vram_need_bytes(allow_network_estimate=False)
            except TypeError:
                cold = self._qf.cold_vram_need_bytes()
            if cold is not None and getattr(cold, "bytes", None) is not None:
                return int(getattr(cold, "working_set_floor_bytes", 0) or 0)
            return int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0)
        return int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0)

    def _validate_latent_z(self, z):
        if isinstance(z, torch.Tensor) and z.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported latent device {z.device!r}; expected 'cpu' or 'cuda'"
            )
        _h3v._validate_h3_latent_z(z, self.latent_channels, vae_ratio_t=self.vae_ratio_t)

    def _validate_output_buffer(self, out_shape, output_buffer):
        if output_buffer is not None:
            if not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != out_shape:
                raise ValueError(
                    f"QuantFuncH3VAE: output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                    f"!= expected {out_shape!r}"
                )
            if output_buffer.device.type not in ("cpu", "cuda"):
                raise ValueError(
                    f"QuantFuncH3VAE: unsupported output_buffer device {output_buffer.device!r}; "
                    "expected 'cpu' or 'cuda'"
                )

    def _stage_keep_objects(self):
        kept = list(getattr(self, "_qf_patchers", ()))
        kept.append(self)
        if self._qf is not None:
            kept.append(self._qf)
        return tuple(kept)

    def _pin_device_id(self, parallel_rank_pin=None):
        if parallel_rank_pin is not None:
            pin = int(parallel_rank_pin)
            if pin < 0:
                raise ValueError(f"QuantFuncH3VAE: parallel_rank_pin must be >= 0, got {pin}")
            if self._parallel_devices and pin < len(self._parallel_devices):
                return int(self._parallel_devices[pin])
            return pin
        return int(self._qf.device_id) if self._qf is not None else 0

    def _resolve_stage_cuda_device(self, tensor_device=None, *, parallel_rank_pin=None):
        if parallel_rank_pin is not None and torch.cuda.is_available():
            return torch.device("cuda", self._pin_device_id(parallel_rank_pin))
        if self._target_device is not None:
            return self._target_device if self._target_device.type == "cuda" else None
        if tensor_device is not None and getattr(tensor_device, "type", None) == "cuda":
            return tensor_device
        for p in list(getattr(self, "_qf_patchers", ())):
            ld = getattr(p, "load_device", None)
            if getattr(ld, "type", None) == "cuda":
                return ld
        did = getattr(self._qf, "device_id", None) if self._qf is not None else None
        if isinstance(did, int) and not isinstance(did, bool) and did >= 0 and torch.cuda.is_available():
            return torch.device("cuda", did)
        return None

    def _stage_vram_needed_bytes(self, shape, cuda_dev, *, is_encode=False, dtype=None):
        eff_dt = self.compute_dtype if dtype is None else dtype
        dt_size = 4 if eff_dt == torch.float32 else 2
        base_est = 0
        if shape is not None and len(shape) in (4, 5):
            if len(shape) == 4:
                t_dim, h_dim, w_dim = 1, int(shape[2]), int(shape[3])
            else:
                t_dim, h_dim, w_dim = int(shape[2]), int(shape[3]), int(shape[4])
            if is_encode:
                base_est = _h3_vae_estimate_encode_base(t_dim, h_dim, w_dim, dt_size, self.clip_length)
            else:
                frames = max(
                    1,
                    self.vae_ratio_t * t_dim
                    - (self.vae_ratio_t - 1) * ((t_dim + self.time_block - 1) // self.time_block),
                )
                chunk_frames = (self.time_block + self.token_overlap) * self.vae_ratio_t
                base_est = _h3_vae_estimate_decode_base(
                    frames, h_dim * self.vae_ratio, w_dim * self.vae_ratio, dt_size, chunk_frames
                )
        weights = 0
        for p in list(getattr(self, "_qf_patchers", ())):
            try:
                weights = max(weights, int(p.model_size() or 0))
            except Exception:  # noqa: BLE001
                pass
        if weights <= 0 and self._qf is not None:
            cap = int(getattr(self._qf, "capacity_bytes", 0) or 0)
            res = 0
            try:
                res = int(self._qf.resident_vram_bytes() or 0)
            except Exception:  # noqa: BLE001
                res = 0
            cold_b = 0
            cold_fn = getattr(self._qf, "cold_vram_need_bytes", None)
            if callable(cold_fn):
                try:
                    try:
                        cold = cold_fn(allow_network_estimate=False)
                    except TypeError:
                        cold = cold_fn()
                    cold_b = int(getattr(cold, "bytes", 0) or 0) if cold is not None else 0
                except Exception:  # noqa: BLE001
                    cold_b = 0
            weights = max(cap, res, cold_b, int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0))
        floor = int(self.memory_required(shape) or 0)
        budget = int(getattr(self._qf, "vram_budget_bytes", 0) or 0) if self._qf is not None else 0
        is_vid_dec = bool(not is_encode and self.vae_ratio_t > 1 and _is_multiframe_latent_shape(shape))
        return _h3_vae_stage_vram_bytes(
            weights,
            base_est,
            floor,
            cuda_dev,
            vram_budget_bytes=budget,
            is_video_decode=is_vid_dec,
        )

    def _reclaim_vram_for_op(
        self, shape, tensor_device=None, *, is_encode=False, dtype=None, parallel_rank_pin=None
    ):
        if qfe is None or not callable(getattr(qfe, "reclaim_comfy_vram_for_stage", None)):
            return 0
        cuda_dev = self._resolve_stage_cuda_device(tensor_device, parallel_rank_pin=parallel_rank_pin)
        if cuda_dev is None:
            return 0
        needed = self._stage_vram_needed_bytes(shape, cuda_dev, is_encode=is_encode, dtype=dtype)
        if needed <= 0:
            return 0
        keep_objs = self._stage_keep_objects()
        residual = qfe.compute_stage_residual_vram_needed(needed, keep_objs, cuda_dev)
        if residual <= 0:
            return 0
        is_vid_dec = bool(not is_encode and self.vae_ratio_t > 1 and _is_multiframe_latent_shape(shape))
        return qfe.reclaim_comfy_vram_for_stage(
            residual,
            cuda_dev,
            keep_patchers=keep_objs,
            allow_surgical_partial=(not is_vid_dec),
        )

    def _ensure_native_handle_or_fallback(self, z_device):
        if not self._qf_is_native_vae or self._qf is None:
            return False
        with self._backend_lock:
            if not self._qf_is_native_vae or self._qf is None:
                return False
            try:
                if callable(getattr(self._qf, "ensure", None)):
                    with qfe.active_stage_patchers(*self._stage_keep_objects()):
                        self._qf.ensure()
                return True
            except qfe.QFVaeUnsupportedError as exc:
                if self._require_native:
                    raise RuntimeError(str(exc)) from exc
                _log.info(
                    "[qf_native] Native VAE refused checkpoint/config during decode, falling back to Python: %s",
                    exc,
                )
                if self.attention_mode == "sparse":
                    _log.warning(
                        "[qf_native] QuantFuncH3VAE: Python fallback executes attention_mode='sparse' with exact SDPA."
                    )
                eff_dev = _h3v._resolve_fallback_device(self._target_device, z_device)
                fb = _build_python_vae_model(
                    self.spec,
                    self.compute_dtype,
                    self.attention_mode,
                    defer_encoder=True,
                )
                try:
                    import comfy.model_management as mm  # noqa: PLC0415

                    mm.archive_model_dtypes(fb)
                except Exception:  # noqa: BLE001
                    pass
                fb = fb.to(eff_dev).eval()
                if eff_dev.type == "cuda":
                    for mod in fb.modules():
                        mod.comfy_patched_weights = True
                    fb_bytes = _h3v._module_weight_bytes(fb)
                    cur_loaded = int(getattr(self, "model_loaded_weight_memory", 0) or 0)
                    self.model_loaded_weight_memory = cur_loaded + fb_bytes
                old_qf = self._qf
                self._qf = None
                self._qf_is_native_vae = False
                self._python_fallback = fb
                for patcher in list(getattr(self, "_qf_patchers", ())):
                    patcher.size = 0
                if old_qf is not None:
                    try:
                        old_qf.destroy()
                    except Exception:  # noqa: BLE001
                        pass
                return False

    def _decode_native(
        self,
        z,
        *,
        output_buffer=None,
        layout_bthwc=False,
        tile_h=0,
        tile_w=0,
        tile_overlap=0,
        tile_t=0,
        output_device=None,
        output_dtype=None,
        parallel_rank_pin=None,
        _skip_reclaim=False,
    ):
        if not isinstance(z, torch.Tensor):
            raise ValueError("QuantFuncH3VAE: latent z must be a floating-point torch.Tensor")
        if z.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported latent device {z.device!r}; expected 'cpu' or 'cuda'"
            )
        self._validate_latent_z(z)
        out_shape = self.decode_output_shape(z.shape, layout_bthwc=layout_bthwc)
        is_4d = z.ndim == 4
        out_dev = _h3a._intermediate_device() if output_device is None else torch.device(output_device)
        out_dt = torch.float32 if output_dtype is None else output_dtype
        if output_buffer is None:
            output_buffer = torch.empty(out_shape, dtype=out_dt, device=out_dev)
        elif not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != out_shape:
            raise ValueError(
                f"QuantFuncH3VAE: output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                f"!= expected {out_shape!r}"
            )
        if output_buffer.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported output_buffer device {output_buffer.device!r}; expected 'cpu' or 'cuda'"
            )

        z_5d = z.unsqueeze(2) if is_4d else z
        buf_5d = (output_buffer.unsqueeze(1) if layout_bthwc else output_buffer.unsqueeze(2)) if is_4d else output_buffer
        out_5d_shape = tuple(buf_5d.shape)

        target_dev_id = self._pin_device_id(parallel_rank_pin)
        in_qf_dt = None if z_5d.dtype == torch.uint8 else _torch_to_qf_vae_dtype(z_5d.dtype)
        if in_qf_dt is None:
            z_in = z_5d.to(dtype=self.compute_dtype if self.compute_dtype in (torch.float16, torch.bfloat16) else torch.float32)
            if z_in.dtype != z_5d.dtype and not bool(torch.isfinite(z_in).all().item()):
                raise ValueError("QuantFuncH3VAE: latent z overflows target compute dtype (non-finite after downcast)")
            in_qf_dt = _torch_to_qf_vae_dtype(z_in.dtype)
        else:
            z_in = z_5d
        if z_in.device.type == "cuda" and int(z_in.device.index or 0) != target_dev_id:
            z_in = z_in.to(device=torch.device("cuda", target_dev_id))
        if not z_in.is_contiguous():
            z_in = z_in.contiguous()

        out_qf_dt = _torch_to_qf_vae_dtype(output_buffer.dtype)
        z_ptr = int(z_in.data_ptr())
        z_end = z_ptr + int(z_in.numel()) * int(z_in.element_size())
        b_ptr = int(buf_5d.data_ptr())
        b_end = b_ptr + int(buf_5d.numel()) * int(buf_5d.element_size())
        mem_aliased = z_in.device == buf_5d.device and z_ptr < b_end and b_ptr < z_end
        direct_write = (
            not mem_aliased
            and out_qf_dt is not None
            and output_buffer.is_contiguous()
            and buf_5d.is_contiguous()
            and (
                output_buffer.device.type == "cpu"
                or (
                    output_buffer.device.type == "cuda"
                    and int(output_buffer.device.index or 0) == target_dev_id
                )
            )
        )
        if direct_write:
            write_buf = buf_5d
        else:
            write_buf = torch.empty(out_5d_shape, dtype=torch.float32, device=torch.device("cpu"))
            out_qf_dt = qfe.QF_DTYPE_FP32

        flags = qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM
        if z_in.device.type == "cpu":
            flags |= qfe._QF_VAE_FLAG_LATENT_IS_HOST
        if write_buf.device.type == "cpu":
            flags |= qfe._QF_VAE_FLAG_OUTPUT_IS_HOST
        if int(z_in.shape[2]) == 1 and int(self.vae_ratio_t) != 1:
            flags |= qfe._QF_VAE_FLAG_STILL_FRAME_SINGLE

        opts_bytes = (
            json.dumps(
                {"parallel_rank_pin": int(parallel_rank_pin)},
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if parallel_rank_pin is not None
            else None
        )
        params = qfe._QFVaeDecodeParams(
            struct_size=_cabi.sizeof(qfe._QFVaeDecodeParams),
            latent_in=z_in.data_ptr(),
            pixels_out=write_buf.data_ptr(),
            pixels_out_capacity=int(write_buf.numel()) * int(write_buf.element_size()),
            dims=(_cabi.c_int32 * 5)(*(int(d) for d in z_in.shape)),
            latent_dtype=int(in_qf_dt),
            out_dtype=int(out_qf_dt),
            out_layout=qfe._QF_VAE_LAYOUT_BTHWC if layout_bthwc else qfe._QF_VAE_LAYOUT_BCTHW,
            color_space=(
                qfe._QF_VAE_COLOR_RGB_U8
                if write_buf.dtype == torch.uint8
                else qfe._QF_VAE_COLOR_RGB_01
            ),
            temporal_mode=qfe._QF_VAE_TEMPORAL_AUTO,
            flags=flags,
            t_global_offset=0,
            tile_h=int(tile_h),
            tile_w=int(tile_w),
            tile_overlap=int(tile_overlap),
            tile_t=int(tile_t),
            producer_stream=_resolve_vae_producer_stream(z_in),
            options_json=opts_bytes,
        )
        # Keep z_in and write_buf alive across the synchronous C-API decode call.
        if not _skip_reclaim:
            self._reclaim_vram_for_op(
                z.shape,
                tensor_device=z_in.device,
                is_encode=False,
                dtype=z_in.dtype,
                parallel_rank_pin=parallel_rank_pin,
            )
        try:
            with qfe.active_stage_patchers(*self._stage_keep_objects()):
                self._qf.decode(params)
        except BaseException as exc:
            try:
                if self._qf is not None and callable(getattr(self._qf, "unload_vram", None)):
                    req = qfe.QF_UINT64_MAX if (_is_hard_release_all_active() or qfe.is_oom_exception(exc)) else 0
                    if req > 0 and callable(getattr(qfe, "offload_handle_vram_with_oom_fallback", None)):
                        qfe.offload_handle_vram_with_oom_fallback(self._qf, req, allow_retire=True)
                    else:
                        self._qf.unload_vram(req)
            except Exception:  # noqa: BLE001
                pass
            raise
        if not direct_write:
            src_out = (write_buf.squeeze(1) if layout_bthwc else write_buf.squeeze(2)) if is_4d else write_buf
            if src_out.dtype != output_buffer.dtype:
                src_out = _convert_vae_output_tensor(src_out, src_out.device, output_buffer.dtype)
            output_buffer.copy_(src_out)
        return output_buffer

    def decode_bthwc(
        self,
        z,
        *,
        tile_h=0,
        tile_w=0,
        tile_overlap=0,
        tile_t=0,
        output_device=None,
        output_dtype=None,
        parallel_rank_pin=None,
        _skip_reclaim=False,
    ):
        self._validate_latent_z(z)
        if not _skip_reclaim:
            self._reclaim_vram_for_op(
                z.shape, tensor_device=z.device, is_encode=False, dtype=z.dtype, parallel_rank_pin=parallel_rank_pin
            )
        if not self._ensure_native_handle_or_fallback(z.device):
            fb = self._python_fallback
            fb_dev = _h3v._module_device(fb)
            z_fb = z if z.device == fb_dev else z.to(device=fb_dev)
            out = fb.decode(z_fb)
            out_dev = _h3a._intermediate_device() if output_device is None else torch.device(output_device)
            out_dt = torch.float32 if output_dtype is None else output_dtype
            out_bthwc = out.movedim(1, -1)
            return _convert_vae_output_tensor(out_bthwc, out_dev, out_dt)
        return self._decode_native(
            z,
            layout_bthwc=True,
            tile_h=tile_h,
            tile_w=tile_w,
            tile_overlap=tile_overlap,
            tile_t=tile_t,
            output_device=output_device,
            output_dtype=output_dtype,
            parallel_rank_pin=parallel_rank_pin,
            _skip_reclaim=True,
        )

    def decode(self, z, output_buffer=None, *, parallel_rank_pin=None):
        self._validate_latent_z(z)
        out_shape = self.decode_output_shape(z.shape)
        self._validate_output_buffer(out_shape, output_buffer)
        self._reclaim_vram_for_op(
            z.shape, tensor_device=z.device, is_encode=False, dtype=z.dtype, parallel_rank_pin=parallel_rank_pin
        )
        if not self._ensure_native_handle_or_fallback(z.device):
            fb = self._python_fallback
            fb_dev = _h3v._module_device(fb)
            z_fb = z if z.device == fb_dev else z.to(device=fb_dev)
            return fb.decode(z_fb, output_buffer=output_buffer)
        return self._decode_native(z, output_buffer=output_buffer, parallel_rank_pin=parallel_rank_pin)

    def decode_tiled(
        self,
        z,
        tile_x=None,
        tile_y=None,
        overlap=None,
        tile_t=None,
        overlap_t=None,
        output_buffer=None,
        *,
        output_dtype=None,
        parallel_rank_pin=None,
    ):
        self._validate_latent_z(z)
        out_shape = self.decode_output_shape(z.shape)
        self._validate_output_buffer(out_shape, output_buffer)
        self._reclaim_vram_for_op(
            z.shape, tensor_device=z.device, is_encode=False, dtype=z.dtype, parallel_rank_pin=parallel_rank_pin
        )
        if not self._ensure_native_handle_or_fallback(z.device):
            fb = self._python_fallback
            fb_dev = _h3v._module_device(fb)
            z_fb = z if z.device == fb_dev else z.to(device=fb_dev)
            res = fb.decode_tiled(
                z_fb,
                tile_x=tile_x,
                tile_y=tile_y,
                overlap=overlap,
                tile_t=tile_t,
                overlap_t=overlap_t,
            )
            if output_buffer is None:
                return _convert_vae_output_tensor(res, res.device, output_dtype) if output_dtype is not None else res
            output_buffer.copy_(_convert_vae_output_tensor(res, output_buffer.device, output_buffer.dtype))
            return output_buffer
        if z.ndim == 4:
            _b, _c, h, w = (int(v) for v in z.shape)
            t_lat = 1
        else:
            _b, _c, t_lat, h, w = (int(v) for v in z.shape)
        is_still = t_lat == 1
        is_native_rope_capped = (
            self.arch not in ("sol", "crisp")
            and self.sealed_arch_hint not in ("minimax_h3_sol", "minimax_h3_crisp")
        )
        max_tile_lat = max(1, int(self.tile_size) // max(1, int(self.vae_ratio)))
        if tile_x is not None or tile_y is not None:
            req_h = h if tile_y is None else max(1, int(tile_y))
            req_w = w if tile_x is None else max(1, int(tile_x))
            if is_native_rope_capped:
                req_h = min(req_h, max_tile_lat)
                req_w = min(req_w, max_tile_lat)
            if req_h >= h and req_w >= w:
                th_lat, tw_lat, ov_lat = 0, 0, 0
            else:
                active_h = min(req_h, h)
                active_w = min(req_w, w)
                th_lat = 0 if req_h >= h else active_h
                tw_lat = 0 if req_w >= w else active_w
                eff_h = th_lat if th_lat > 0 else h
                eff_w = tw_lat if tw_lat > 0 else w
                edge_min = min(eff_h, eff_w)
                ov_req = _h3a._SPATIAL_OVERLAP_LATENT_DEFAULT if overlap is None else max(0, int(overlap))
                if is_native_rope_capped:
                    ov_lat = min(ov_req, max(0, (edge_min - 1) // 2))
                else:
                    ov_lat = min(ov_req, max(0, edge_min - 1))
        else:
            th_lat, tw_lat, ov_lat = 0, 0, 0
        if not is_still and tile_t is not None:
            t_req = max(1, int(tile_t))
            aligned_t = (t_req // self.time_block) * self.time_block if t_req >= self.time_block else t_req
            tt_lat = max(1, min(t_lat, aligned_t))
        else:
            tt_lat = 0
        dec_kw = {
            "output_buffer": output_buffer,
            "tile_h": th_lat,
            "tile_w": tw_lat,
            "tile_overlap": ov_lat,
            "tile_t": tt_lat,
            "parallel_rank_pin": parallel_rank_pin,
        }
        if output_dtype is not None:
            dec_kw["output_dtype"] = output_dtype
        return self._decode_native(z, **dec_kw)

    def _resolve_encode_target(self, x, device=None):
        return _h3v._resolve_encode_target(self, x, device=device)

    def _ensure_encoder(self, target_device=None):
        if self._require_native:
            raise RuntimeError(
                "QuantFuncH3VAE: this native-only VAE cannot construct a Python encoder fallback"
            )
        return _h3v._ensure_h3_encoder(self, target_device=target_device)

    def _encode_native(self, x, *, tile_h=0, tile_w=0, tile_overlap=0, parallel_rank_pin=None):
        if not isinstance(x, torch.Tensor):
            raise ValueError("QuantFuncH3VAE: pixels x must be a floating-point torch.Tensor")
        if x.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"QuantFuncH3VAE: unsupported pixels device {x.device!r}; expected 'cpu' or 'cuda'"
            )
        _h3v._validate_finite_tensor(x, "pixels x")
        x_5d = x.unsqueeze(2) if x.ndim == 4 else x
        if x_5d.ndim != 5:
            raise ValueError(f"QuantFuncH3VAE: expected 4D/5D pixels tensor, got {x.ndim}D")
        b, c_in, f_in, h_px, w_px = (int(v) for v in x_5d.shape)
        if int(self.vae_ratio_t) == 1 and f_in != 1:
            raise ValueError(f"QuantFuncH3VAE: image VAE encode expects T == 1, got {f_in}")
        r_s = int(self.vae_ratio)
        if b <= 0 or f_in <= 0 or h_px <= 0 or w_px <= 0 or (h_px % r_s) != 0 or (w_px % r_s) != 0:
            raise ValueError(
                f"QuantFuncH3VAE: encode spatial dims ({h_px}, {w_px}) must be positive multiples of {r_s}"
            )
        if c_in != 3:
            raise ValueError(f"QuantFuncH3VAE: expected 3 pixel channels for encode, got {c_in}")

        th = int(tile_h)
        tw = int(tile_w)
        ov = int(tile_overlap)
        for name, val in (("tile_h", th), ("tile_w", tw), ("tile_overlap", ov)):
            if val < 0 or (val > 0 and (val % r_s) != 0):
                raise ValueError(f"QuantFuncH3VAE: {name}={val} must be 0 or a multiple of {r_s}")
        act_th = min(h_px, th) if th > 0 else min(h_px, int(self.tile_size))
        act_tw = min(w_px, tw) if tw > 0 else min(w_px, int(self.tile_size))
        edge_min = min(act_th, act_tw)
        if ov > 0 and ov >= edge_min:
            ov = max(0, ((edge_min - r_s) // r_s) * r_s)

        target_dev_id = self._pin_device_id(parallel_rank_pin)
        in_qf_dt = None if x_5d.dtype == torch.uint8 else _torch_to_qf_vae_dtype(x_5d.dtype)
        if in_qf_dt is None:
            x_in = x_5d.to(dtype=torch.float32)
            if not bool(torch.isfinite(x_in).all().item()):
                raise ValueError("QuantFuncH3VAE: pixels x overflows float32 (non-finite after downcast)")
            in_qf_dt = qfe.QF_DTYPE_FP32
        else:
            x_in = x_5d
        if x_in.device.type == "cuda" and int(x_in.device.index or 0) != target_dev_id:
            x_in = x_in.to(device=torch.device("cuda", target_dev_id))
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()

        out_dev = _h3a._intermediate_device()
        out_dt = torch.float32
        out_qf_dt = qfe.QF_DTYPE_FP32

        flags = qfe._QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
        if x_in.device.type == "cpu":
            flags |= qfe._QF_VAE_ENC_FLAG_PIXELS_IS_HOST
        if out_dev.type == "cpu":
            flags |= qfe._QF_VAE_ENC_FLAG_OUTPUT_IS_HOST

        opts_bytes = (
            json.dumps(
                {"parallel_rank_pin": int(parallel_rank_pin)},
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if parallel_rank_pin is not None
            else None
        )
        params = qfe._QFVaeEncodeParams(
            struct_size=_cabi.sizeof(qfe._QFVaeEncodeParams),
            pixels_in=x_in.data_ptr(),
            latent_out=None,
            latent_out_capacity=0,
            dims=(_cabi.c_int32 * 5)(*(int(d) for d in x_in.shape)),
            pixels_dtype=int(in_qf_dt),
            out_dtype=int(out_qf_dt),
            in_layout=qfe._QF_VAE_LAYOUT_BCTHW,
            color_space=qfe._QF_VAE_COLOR_RGB_NEG1_1,
            flags=int(flags),
            tile_h=th,
            tile_w=tw,
            tile_overlap=ov,
            producer_stream=_resolve_vae_producer_stream(x_in),
            options_json=opts_bytes,
        )
        queried_dims, queried_bytes = self._qf.query_encode_output_shape(params)
        if len(queried_dims) != 5 or any(d <= 0 for d in queried_dims):
            raise RuntimeError(
                f"QuantFuncH3VAE: qf_vae_query_encode_output_shape returned invalid dims {queried_dims!r}"
            )
        out_buf = torch.empty(queried_dims, dtype=out_dt, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"QuantFuncH3VAE: allocated encode buffer ({buf_bytes} B) < required ({queried_bytes} B)"
            )
        params.latent_out = out_buf.data_ptr()
        params.latent_out_capacity = buf_bytes
        # Keep x_in and out_buf alive across the synchronous C-API encode call.
        self._reclaim_vram_for_op(
            x.shape,
            tensor_device=x_in.device,
            is_encode=True,
            dtype=x_in.dtype,
            parallel_rank_pin=parallel_rank_pin,
        )
        try:
            with qfe.active_stage_patchers(*self._stage_keep_objects()):
                self._qf.encode(params)
        except BaseException as exc:
            try:
                if self._qf is not None and callable(getattr(self._qf, "unload_vram", None)):
                    req = qfe.QF_UINT64_MAX if (_is_hard_release_all_active() or qfe.is_oom_exception(exc)) else 0
                    if req > 0 and callable(getattr(qfe, "offload_handle_vram_with_oom_fallback", None)):
                        qfe.offload_handle_vram_with_oom_fallback(self._qf, req, allow_retire=True)
                    else:
                        self._qf.unload_vram(req)
            except Exception:  # noqa: BLE001
                pass
            raise
        return out_buf

    def _try_native_encode(self, x, *, device=None, tile_x=None, tile_y=None, overlap=None, parallel_rank_pin=None):
        _h3v._require_5d_encoder_weights(self.spec)
        if not self.has_encoder:
            raise RuntimeError(
                "QuantFuncH3VAE: loaded VAE checkpoint is decoder-only and does not include an encoder"
            )
        if device is not None and torch.device(device).type == "cpu":
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: this native-only VAE encode requires a CUDA device "
                    "(CPU/Python fallback is disabled)"
                )
            return False, None
        if not self._qf_is_native_vae or self._qf is None or qfe is None:
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: this native-only VAE handle is unavailable "
                    "(Python encoder fallback is disabled)"
                )
            return False, None
        if not qfe.has_native_vae_encode_api(self._qf.lib):
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: this native-only VAE encode requires QuantFunc PC Engine "
                    "with qf_vae_encode support; run 'python update.py --engine-only' to upgrade to >= 0.0.28"
                )
            return False, None
        dev, dt = self._resolve_encode_target(x, device=device)
        if isinstance(x, torch.Tensor):
            self._reclaim_vram_for_op(
                x.shape, tensor_device=dev, is_encode=True, dtype=dt, parallel_rank_pin=parallel_rank_pin
            )
        if not self._ensure_native_handle_or_fallback(x.device if isinstance(x, torch.Tensor) else dev):
            if self._require_native:
                raise RuntimeError(
                    "QuantFuncH3VAE: this native-only VAE handle failed to initialize "
                    "(Python encoder fallback is disabled)"
                )
            return False, None
        try:
            if not self._qf.has_encoder():
                if self._require_native:
                    raise RuntimeError(
                        "QuantFuncH3VAE: native VAE handle reports no encoder "
                        "(Python encoder fallback is disabled for native-only VAEs)"
                    )
                _log.info("[qf_native] Native VAE handle reports no encoder, falling back to Python encoder")
                return False, None
            r_s = int(self.vae_ratio)
            th = 0 if tile_y is None else max(r_s, (int(tile_y) // r_s) * r_s)
            tw = 0 if tile_x is None else max(r_s, (int(tile_x) // r_s) * r_s)
            ov = 0 if overlap is None else max(0, (int(overlap) // r_s) * r_s)
            if th > 0 and ov >= th:
                ov = max(0, th - r_s)
            if tw > 0 and ov >= tw:
                ov = max(0, tw - r_s)
            return True, self._encode_native(
                x, tile_h=th, tile_w=tw, tile_overlap=ov, parallel_rank_pin=parallel_rank_pin
            )
        except qfe.QFVaeUnsupportedError as exc:
            if self._require_native:
                raise RuntimeError(str(exc)) from exc
            _log.info(
                "[qf_native] Native VAE encoder unsupported for checkpoint/request, falling back to Python: %s",
                exc,
            )
            return False, None

    def encode(self, x, device=None, *, parallel_rank_pin=None):
        if parallel_rank_pin is None:
            ok, out = self._try_native_encode(x, device=device)
        else:
            ok, out = self._try_native_encode(x, device=device, parallel_rank_pin=parallel_rank_pin)
        if ok:
            return out
        if self._require_native:
            raise RuntimeError(
                "QuantFuncH3VAE: this native-only VAE cannot fall back to the Python encoder"
            )
        dev, dt = self._resolve_encode_target(x, device=device)
        if isinstance(x, torch.Tensor):
            self._reclaim_vram_for_op(x.shape, tensor_device=dev, is_encode=True, dtype=dt)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _h3v._encode_video_or_tiled(self, x_in, device=dev)

    def encode_tiled(
        self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None, *, parallel_rank_pin=None
    ):
        ok, out = self._try_native_encode(
            x, device=None, tile_x=tile_x, tile_y=tile_y, overlap=overlap, parallel_rank_pin=parallel_rank_pin
        )
        if ok:
            return out
        if self._require_native:
            raise RuntimeError(
                "QuantFuncH3VAE: this native-only VAE cannot fall back to the Python encoder"
            )
        dev, dt = self._resolve_encode_target(x, device=None)
        if isinstance(x, torch.Tensor):
            self._reclaim_vram_for_op(x.shape, tensor_device=dev, is_encode=True, dtype=dt)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _h3v._encode_video_or_tiled(self, x_in, device=dev, tile_x=tile_x, tile_y=tile_y, overlap=overlap)


# -- Unified loader entry point -----------------------------------------------

def resolve_compute_dtype(dtype_choice, device):
    """Resolve user dtype choice ('auto'/'fp16'/'bf16'/'fp32') for target device."""
    choice = _h3a.validate_dtype_choice(dtype_choice)
    dev = torch.device(device)
    if choice == "auto":
        return torch.float16 if dev.type == "cuda" else torch.float32
    mapping = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    resolved = mapping[choice]
    if dev.type == "cpu" and resolved == torch.float16:
        raise ValueError(
            "QuantFuncH3VAE: dtype='fp16' is not supported on CPU; select 'auto', 'fp32', or 'bf16'"
        )
    return resolved


def _build_python_vae_model(spec, target_dtype, attention_mode, *, defer_encoder=True):
    if spec.arch == "crisp":
        raise RuntimeError(
            "QuantFuncH3VAE: CrispVAE checkpoints require native CUDA acceleration and cannot fall back to Python"
        )
    sd = _h3v._load_decoder_tensors_selective(spec)
    try:
        if spec.arch == "sol":
            model = _h3v._QuantFuncSolVideoVAE(
                spec, target_dtype, attention_mode, sd, defer_encoder=defer_encoder
            )
        else:
            cls_36l, _cls_comfy = _get_comfy_vae_classes()
            model = cls_36l(
                spec, target_dtype, attention_mode, sd, defer_encoder=defer_encoder
            )
    finally:
        del sd
    return model.eval()


def _is_vae_recipe_cached(lib, recipe_key):
    """Return True iff `recipe_key` already maps to a live cached native VAE handle for `lib`."""
    if lib is None or recipe_key is None:
        return False
    with _h3a._VAE_CACHE_LOCK:
        eng = _h3a._VAE_CACHE.get(recipe_key)
        return eng is not None and getattr(eng, "vae", None) is not None and getattr(eng, "lib", None) is lib


def _try_load_native_vae_model(
    spec,
    target_device,
    target_dtype,
    *,
    dtype,
    attention_mode,
    sparse_attention="auto",
    backend=None,
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    pinned_memory = _h3a.validate_pinned_memory(pinned_memory)
    offload_mode = _h3a.validate_offload_mode(offload_mode)
    vram_budget_mb = _h3a.validate_vram_budget_mb(vram_budget_mb)
    lazy = _h3a.validate_lazy(lazy)
    norm_sparse = _h3a.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)

    is_sealed = bool(getattr(spec, "is_sealed", False))
    is_4bit = bool(getattr(spec, "is_4bit", False))
    is_fp8 = bool(getattr(spec, "is_fp8", False))
    req_nat = getattr(spec, "requires_native", None)
    force_native = bool(req_nat) if req_nat is not None else bool(is_sealed or is_4bit or is_fp8)
    opts_require_native = (attention_mode in _h3a._NATIVE_ONLY_ATTENTION_MODES) or (norm_sparse == "on")

    backend_mode = _resolve_vae_backend(backend)
    if backend_mode == "python":
        if force_native or opts_require_native:
            raise RuntimeError(
                "QuantFuncH3VAE: this MiniMax-H3 VAE checkpoint or attention configuration requires native CUDA "
                "acceleration (backend='python' is unsupported)"
            )
        return None
    require_native = (backend_mode == "native") or force_native or opts_require_native

    if target_device.type != "cuda":
        if require_native:
            raise RuntimeError(
                f"QuantFuncH3VAE: {_h3a._ENV_VAE_BACKEND}='native' (and native-only VAEs/attention modes) "
                f"requires a CUDA device, got {target_device}"
            )
        return None
    if dtype == "fp32":
        if require_native:
            raise RuntimeError(
                f"QuantFuncH3VAE: {_h3a._ENV_VAE_BACKEND}='native' supports dtype 'auto', 'fp16', or 'bf16' (got 'fp32')"
            )
        return None
    if attention_mode == "sdpa":
        if require_native:
            raise RuntimeError(
                f"QuantFuncH3VAE: {_h3a._ENV_VAE_BACKEND}='native' does not support attention_mode='sdpa'"
            )
        return None
    if qfe is None:
        if require_native:
            raise RuntimeError(f"QuantFuncH3VAE: {_h3a._ENV_VAE_BACKEND}='native' requires qf_engine")
        return None

    dev_id = 0 if target_device.index is None else int(target_device.index)
    if not require_native:
        try:
            if not qfe.has_ready_so(device_id=dev_id):
                return None
            lib = qfe.load_lib(device_id=dev_id)
        except Exception as exc:  # noqa: BLE001
            _log.info("[qf_native] QuantFuncH3VAE native probe unavailable, using Python fallback: %s", exc)
            return None
        if not qfe.has_native_vae_api(lib):
            _log.info("[qf_native] Loaded QuantFunc engine lacks native VAE C-API, using Python fallback")
            return None
    else:
        lib = qfe.load_lib(device_id=dev_id)
        if not qfe.has_native_vae_api(lib):
            raise RuntimeError(
                f"QuantFuncH3VAE: {_h3a._ENV_VAE_BACKEND}='native' requested, but loaded engine library lacks qf_vae_* C-API symbols"
            )
        if force_native and qfe.is_real_or_versioned_engine_lib(lib):
            qfe.assert_engine_supports_v028(lib, "native-only MiniMax-H3 VAE acceleration")

    vae_arch_map = {
        "sol": "minimax_h3_sol",
        "crisp": "minimax_h3_crisp",
        "vit2d": "minimax_h3_image",
        "ph3_vit": "minimax_ph3_image",
        "vit3d": "minimax_h3_native",
        "sealed_h3": "auto",
    }
    if spec.arch not in vae_arch_map:
        raise ValueError(f"QuantFuncH3VAE: unsupported VAE arch {spec.arch!r}")
    create_cfg = {
        "vae_arch": vae_arch_map[spec.arch],
        "compute_dtype": "auto" if dtype == "auto" else dtype,
        "attention_mode": attention_mode,
        "offload_mode": offload_mode,
        "pinned_memory": pinned_memory,
        "vram_budget_mb": vram_budget_mb,
        "temporal_mode": "sol_aligned",
    }
    if norm_sparse != "auto":
        create_cfg["sparse_attention"] = norm_sparse
    if not is_sealed:
        mean_vals, std_vals = _h3a._validate_latent_stats(spec.latents_mean, spec.latents_std, int(spec.latent_channels))
        create_cfg["latents_mean"] = mean_vals
        create_cfg["latents_std"] = std_vals
    if is_sealed or is_4bit:
        auth_reader = getattr(qfe, "_read_auth_config_defaults", None)
        if callable(auth_reader):
            eff_key, eff_url, eff_cache = auth_reader()
            if isinstance(eff_key, str) and eff_key.strip():
                create_cfg["api_key"] = eff_key.strip()
            if isinstance(eff_url, str) and eff_url.strip():
                create_cfg["server_url"] = eff_url.strip()
            if isinstance(eff_cache, str) and eff_cache.strip():
                create_cfg["cache_dir"] = eff_cache.strip()
        lic_resolver = getattr(qfe, "resolve_license_path", None)
        if callable(lic_resolver):
            eff_lic = lic_resolver(create_cfg)
            if isinstance(eff_lic, str) and eff_lic.strip():
                create_cfg["license_path"] = eff_lic.strip()
    parallel_devices = None
    if parallel_config is not None and _qfmg is not None:
        dev_id, create_cfg = _qfmg.inject_parallel_into_create_config(
            create_cfg,
            parallel_config,
            role="vae",
            engine_version=qfe.engine_version_tuple(lib),
            default_device_id=dev_id,
        )
        p_payload = create_cfg.get("parallel")
        if isinstance(p_payload, dict) and p_payload.get("devices"):
            parallel_devices = tuple(int(d) for d in p_payload["devices"])
    try:
        file_bytes = int(os.path.getsize(spec.path))
    except OSError:
        file_bytes = 0
    try:
        recipe_key = _vae_cache_key(lib, spec.path, dev_id, create_cfg)
    except ValueError:
        recipe_key = None
    cache_reused = _is_vae_recipe_cached(lib, recipe_key)
    handle = QFLazyVaeEngine(
        lib=lib,
        weights_path=spec.path,
        device_id=dev_id,
        create_cfg=create_cfg,
        vram_budget_bytes=int(vram_budget_mb) << 20,
        recipe_key=recipe_key,
        cold_fallback_bytes=file_bytes,
        explicit_api_key=not bool(is_sealed or is_4bit),
        auth_from_defaults=bool(is_sealed or is_4bit),
    )
    if recipe_key is None:
        # Preserve unique per-instance identity when uncacheable (e.g., st_ino == 0)
        # for both live-defaults and non-live-defaults VAEs.
        handle._recipe_key = ("oneshot_vae", id(handle))
    if not lazy:
        try:
            handle.ensure()
        except qfe.QFVaeUnsupportedError as exc:
            handle.destroy()
            if require_native:
                raise RuntimeError(str(exc)) from exc
            _log.info("[qf_native] Native VAE refused checkpoint/config, falling back to Python: %s", exc)
            return None
        except BaseException:
            handle.destroy()
            raise

    try:
        m = _QuantFuncNativeVaeModel(
            spec,
            target_dtype,
            attention_mode,
            handle,
            cold_fallback_bytes=file_bytes,
            target_device=target_device,
            require_native=require_native,
            parallel_devices=parallel_devices,
        )
        m._qf_cache_reused = bool(cache_reused)  # noqa: SLF001
        return m
    except BaseException:
        handle.destroy()
        raise


def load_h3_vae_model(
    path,
    *,
    device=None,
    dtype="auto",
    attention_mode="auto",
    sparse_attention="auto",
    backend=None,
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
    pre_detected_spec=None,
):
    """Load and validate a MiniMax-H3 VAE checkpoint into its first-stage nn.Module."""
    _h3a.validate_dtype_choice(dtype)
    _h3a.validate_attention_mode(attention_mode)
    norm_sparse = _h3a.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)
    _resolve_vae_backend(backend)
    pinned_memory = _h3a.validate_pinned_memory(pinned_memory)
    offload_mode = _h3a.validate_offload_mode(offload_mode)
    vram_budget_mb = _h3a.validate_vram_budget_mb(vram_budget_mb)
    lazy = _h3a.validate_lazy(lazy)

    spec = (
        pre_detected_spec
        if pre_detected_spec is not None
        else _h3a.detect_h3_vae_checkpoint(path, validate_scales=True)
    )

    if device is None:
        if parallel_config is not None and _qfmg is not None and torch.cuda.is_available():
            prim_dev = _qfmg.primary_device_id(parallel_config, default=0)
            target_device = torch.device("cuda", prim_dev)
        else:
            try:
                import comfy.model_management as mm  # noqa: PLC0415
                target_device = mm.vae_device()
            except Exception:  # noqa: BLE001
                target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    target_dtype = resolve_compute_dtype(dtype, target_device)

    native_model = _try_load_native_vae_model(
        spec,
        target_device,
        target_dtype,
        dtype=dtype,
        attention_mode=attention_mode,
        sparse_attention=norm_sparse,
        backend=backend,
        pinned_memory=pinned_memory,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
        lazy=lazy,
        parallel_config=parallel_config,
    )
    if native_model is not None:
        return native_model.eval(), target_device, target_dtype, spec

    opts_require_native = (attention_mode in _h3a._NATIVE_ONLY_ATTENTION_MODES) or (norm_sparse == "on")
    req_nat = getattr(spec, "requires_native", None)
    spec_requires_native = (
        bool(req_nat)
        if req_nat is not None
        else bool(
            getattr(spec, "is_sealed", False)
            or getattr(spec, "is_4bit", False)
            or getattr(spec, "is_fp8", False)
        )
    )
    if spec_requires_native or opts_require_native:
        raise RuntimeError(
            "QuantFuncH3VAE: this MiniMax-H3 VAE checkpoint or attention configuration requires native CUDA "
            "acceleration and cannot fall back to the Python decoder."
        )

    if attention_mode == "sparse" and norm_sparse == "auto":
        _log.warning(
            "[qf_native] QuantFuncH3VAE: Python fallback executes attention_mode='sparse' with exact SDPA."
        )

    if parallel_config is not None and _qfmg is not None:
        _qfmg.normalize_parallel_config(parallel_config)
    model = _build_python_vae_model(spec, target_dtype, attention_mode, defer_encoder=True)
    return model, target_device, target_dtype, spec


def load_h3_comfy_vae(
    path,
    *,
    device=None,
    dtype="auto",
    attention_mode="auto",
    sparse_attention="auto",
    backend=None,
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
    pre_detected_spec=None,
):
    """Load a MiniMax-H3 VAE checkpoint and wrap it in a full comfy.sd.VAE instance."""
    model, target_device, target_dtype, spec = load_h3_vae_model(
        path,
        device=device,
        dtype=dtype,
        attention_mode=attention_mode,
        sparse_attention=sparse_attention,
        backend=backend,
        pinned_memory=pinned_memory,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
        lazy=lazy,
        parallel_config=parallel_config,
        pre_detected_spec=pre_detected_spec,
    )
    _cls_36l, cls_comfy = _get_comfy_vae_classes()
    vae = cls_comfy(model, device=target_device, vae_dtype=target_dtype)
    action = "reused" if getattr(model, "_qf_cache_reused", False) else "loaded"
    native_dt = _describe_native_vae_compute_dtype(model, target_device, target_dtype, dtype)
    _log.info(
        "[qf_native] QuantFuncH3VAE %s arch=%s backend=%s layers=%d quant=%s native_dtype=%s py_dtype=%s device=%s attention=%s",
        action,
        spec.arch,
        "native" if getattr(model, "_qf_is_native_vae", False) else "python",
        spec.num_layers,
        spec.quant,
        native_dt,
        target_dtype,
        target_device,
        attention_mode,
    )
    return vae


if qfe is not None and callable(getattr(qfe, "register_vae_shutdown_hook", None)):
    qfe.register_vae_shutdown_hook(_drain_vae_cache_for_shutdown)


def _vae_is_active_stage(vh, active_ids, active_idents):
    if id(vh) in active_ids:
        return True
    if not active_idents:
        return False
    id_fn = getattr(vh, "_vae_identity", None)
    if callable(id_fn):
        try:
            ident = id_fn()
            if ident is not None and ident in active_idents:
                return True
        except Exception:  # noqa: BLE001
            pass
    raw_ident = qfe._raw_handle_identity(vh)  # noqa: SLF001
    if raw_ident is not None and raw_ident in active_idents:
        return True
    return False


def _h3_vae_offload_vram(ctx):
    freed = 0
    with _h3a._ORTHO_CACHE_LOCK:
        _h3a._ORTHO_CACHE.clear()
    with _h3a._ROPE_LUT_CACHE_LOCK:
        _h3a._ROPE_LUT_CACHE.clear()
    with _h3a._VAE_CACHE_LOCK:
        entries = list(_h3a._VAE_CACHE.values())
    if qfe is not None and qfe.in_unload_all_models():
        return freed
    active_ids = getattr(ctx, "active_ids", frozenset()) if ctx is not None else frozenset()
    active_idents = getattr(ctx, "active_idents", frozenset()) if ctx is not None else frozenset()
    ctx_mode = getattr(ctx, "mode", "offload_to_ram") if ctx is not None else "offload_to_ram"
    u64_max = qfe.QF_UINT64_MAX if qfe is not None else (1 << 64) - 1
    unload_req = u64_max if (ctx_mode == "release_all" or _is_hard_release_all_active()) else 0
    for vh in entries:
        if _vae_is_active_stage(vh, active_ids, active_idents):
            continue
        unload_fn = getattr(vh, "unload_vram", None)
        if callable(unload_fn):
            try:
                freed += max(0, int(unload_fn(unload_req) or 0))
            except Exception:  # noqa: BLE001
                pass
    return freed


def _h3_vae_release_all(ctx):
    freed = 0
    with _h3a._ORTHO_CACHE_LOCK:
        _h3a._ORTHO_CACHE.clear()
    with _h3a._ROPE_LUT_CACHE_LOCK:
        _h3a._ROPE_LUT_CACHE.clear()
    with _h3a._GEOM_CACHE_LOCK:
        _h3a._GEOM_CACHE.clear()
    if _h3a._VAE_ESTIMATE_CACHE is not None:
        try:
            _h3a._VAE_ESTIMATE_CACHE.clear()
        except Exception:  # noqa: BLE001
            pass
    with _h3a._H3_VAE_HEADER_CACHE_LOCK:
        _h3a._H3_VAE_HEADER_CACHE.clear()
        _h3a._H3_VAE_HEADER_CACHE_STATE.cur_bytes = 0
    _h3a.clear_h3_vae_spec_cache()
    active_ids = getattr(ctx, "active_ids", frozenset()) if ctx is not None else frozenset()
    active_idents = getattr(ctx, "active_idents", frozenset()) if ctx is not None else frozenset()
    with _h3a._VAE_CACHE_LOCK:
        keys_and_handles = list(_h3a._VAE_CACHE.items())
    for ckey, vh in keys_and_handles:
        if _vae_is_active_stage(vh, active_ids, active_idents):
            continue
        # Strictly skip entries with live _VAE_CONSUMERS!
        with _h3a._VAE_CACHE_LOCK:
            live_refs = [r for r in _h3a._VAE_CONSUMERS.get(ckey, ()) if r() is not None]
            if live_refs:
                _h3a._VAE_CONSUMERS[ckey] = live_refs
                continue
        before = qfe.safe_resident_vram_bytes(vh, non_blocking=True) if qfe is not None else 0
        if _retire_vae_handle(ckey, requester=None, expected_real=vh):
            freed += max(0, before)
    return freed


def _h3_vae_owns_handle(handle):
    with _h3a._VAE_CACHE_LOCK:
        return any(eng is handle for eng in _h3a._VAE_CACHE.values())


def _live_lazy_vae_engines():
    with _h3a._LIVE_LAZY_VAE_ENGINES_LOCK:
        return list(_h3a._LIVE_LAZY_VAE_ENGINES)


from ..runtime_policy import cache_registry as _qf_cache_reg_v
_qf_cache_reg_v.CACHE_REGISTRY.register_cache(
        "qf_h3_vae.all_caches",
        offload_vram=_h3_vae_offload_vram,
        release_all=_h3_vae_release_all,
        holds_gpu_resources=True,
        symbols=(
            "_ORTHO_CACHE",
            "_ROPE_LUT_CACHE",
            "_GEOM_CACHE",
            "_VAE_ESTIMATE_CACHE",
            "_VAE_CACHE",
            "_H3_VAE_HEADER_CACHE",
            "_H3_VAE_SPEC_CACHE",
        ),
        owns_handle=_h3_vae_owns_handle,
    )
_qf_cache_reg_v.CACHE_REGISTRY.register_lazy_wrapper_provider(
        "qf_h3_vae.lazy_vae_engines",
        _live_lazy_vae_engines,
        kind="vae",
    )
