"""L2 FastVAE submodule `fast_vae_comfy`."""
import json
import math
import os
import sys
import torch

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
from . import _h3_facade as qfh3
try:
    from ..cond_select import _facade_ns as qfcs
except Exception:  # noqa: BLE001
    qfcs = None

from . import fast_vae_core as _fvc


def _is_hard_release_all_active():
    """Delegate hard-release check to fast_vae_core single-source helper."""
    return _fvc._is_hard_release_all_active(qfe)


# -- ComfyUI ModelPatcher + comfy.sd.VAE wrapper (lazy class factory) ---------

def _get_fast_comfy_vae_classes():
    pass  # mutated on owning module
    if _fvc._FAST_COMFY_CLASSES_CACHE is not None:
        return _fvc._FAST_COMFY_CLASSES_CACHE
    with _fvc._FAST_COMFY_CLASSES_LOCK:
        if _fvc._FAST_COMFY_CLASSES_CACHE is not None:
            return _fvc._FAST_COMFY_CLASSES_CACHE
        import comfy.model_management as mm  # noqa: PLC0415
        import comfy.model_patcher as mp  # noqa: PLC0415
        import comfy.sd as csd  # noqa: PLC0415

        @qfe.console_safe_methods
        class _QuantFuncFastVaePatcher(mp.ModelPatcher):
            """ComfyUI ModelPatcher tracking native qf_vae_t VRAM with zero-residue release."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                patchers = getattr(self.model, "_qf_patchers", None)
                if patchers is not None:
                    patchers.add(self)

            def _engine(self):
                return getattr(getattr(self, "model", None), "_qf", None)

            def _vae_identity(self):
                eng = self._engine()
                if eng is None:
                    return None
                id_fn = getattr(eng, "_engine_identity", None)
                return id_fn() if callable(id_fn) else None

            def is_clone(self, other):
                if super().is_clone(other):
                    return True
                if not isinstance(other, _QuantFuncFastVaePatcher):
                    return False
                self_id = self._vae_identity()
                other_id = other._vae_identity()
                return self_id is not None and self_id == other_id

            def clone(self, *args, **kwargs):
                cloned = super().clone(*args, **kwargs)
                if isinstance(cloned, _QuantFuncFastVaePatcher):
                    cloned.size = 0
                    patchers = getattr(cloned.model, "_qf_patchers", None)
                    if patchers is not None:
                        patchers.add(cloned)
                return cloned

            def is_dynamic(self):
                return False

            def loaded_size(self):
                base = super().loaded_size()
                eng = self._engine()
                return base if eng is None else base + int(eng.resident_vram_bytes())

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
                base = int(super().model_size())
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
                    cold = None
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

            def _torch_model_size(self):
                return int(super().model_size())

            def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
                torch_size = self._torch_model_size()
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
                    raise ValueError("QuantFuncFastVAE: native VAE cannot migrate across devices in-place")
                if extra_memory < 0:
                    self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
                    return 0
                eng = self._engine()
                before_native = int(eng.resident_vram_bytes()) if eng is not None else 0
                torch_size = self._torch_model_size()
                if torch_size == 0:
                    before_torch = 0
                    self.load(device_to=device_to, force_patch_weights=force_patch_weights)
                    after_torch = 0
                else:
                    before_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
                    super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)
                    torch_size = self._torch_model_size()
                    if getattr(self.model, "model_loaded_weight_memory", 0) > torch_size:
                        self.model.model_loaded_weight_memory = torch_size
                    after_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
                after_native = int(eng.resident_vram_bytes()) if eng is not None else 0
                return max(0, (after_torch - before_torch) + (after_native - before_native))

            def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
                freed_native = 0
                u64_max = qfe.QF_UINT64_MAX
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
                        freed_native, retired = qfe.offload_handle_vram_with_oom_fallback(
                            eng, unload_req, allow_retire=True, raise_non_oom=True,
                        )
                        if freed_native > 0 or retired:
                            qfe.note_free_memory_native_freed(max(1, freed_native))
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] Fast VAE partial VRAM unload skipped: %s", exc)
                if self._torch_model_size() == 0:
                    if self.model is not None:
                        self.model.model_loaded_weight_memory = 0
                        self.model.model_lowvram = False
                    freed_torch = 0
                else:
                    freed_torch = int(
                        super().partially_unload(device_to, memory_to_free, force_patch_weights=force_patch_weights) or 0
                    )
                freed_fb = 0
                fb_vae = getattr(getattr(self, "model", None), "_fallback_vae", None)
                fb_patcher = getattr(fb_vae, "patcher", None)
                if fb_patcher is not None and callable(getattr(fb_patcher, "partially_unload", None)):
                    try:
                        freed_fb = int(
                            fb_patcher.partially_unload(
                                device_to, memory_to_free, force_patch_weights=force_patch_weights
                            )
                            or 0
                        )
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] Fast VAE fallback partially_unload skipped: %s", exc)
                return freed_native + freed_torch + freed_fb

            def detach(self, unpatch_all=True):
                if sys is None or sys.is_finalizing() or qfe is None:
                    return getattr(self, "model", None)
                _log_ref = _log
                do_free_mem_soft_offload = (
                    not unpatch_all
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
                        if unpatch_all and eng is not None and qfe.in_unload_all_models():
                            retire_fn = getattr(eng, "retire_for_full_unload", None)
                            if callable(retire_fn):
                                try:
                                    retired = bool(retire_fn())
                                except Exception as exc:  # noqa: BLE001
                                    if _log_ref is not None:
                                        _log_ref.warning("[qf_native] Fast VAE retire fell back to unload_vram: %s", exc)
                                    retired = False
                        if not retired and eng is not None and callable(getattr(eng, "unload_vram", None)):
                            try:
                                unload_req = qfe.QF_UINT64_MAX if _is_hard_release_all_active() else 0
                                freed_native, retired = qfe.offload_handle_vram_with_oom_fallback(
                                    eng, unload_req, allow_retire=True, raise_non_oom=True,
                                )
                            except Exception as exc:  # noqa: BLE001
                                if _log_ref is not None:
                                    _log_ref.warning("[qf_native] Fast VAE full VRAM unload returned error: %s", exc)
                        if freed_native > 0 or retired:
                            qfe.note_free_memory_native_freed(max(1, freed_native))
                fb_vae = getattr(getattr(self, "model", None), "_fallback_vae", None)
                fb_patcher = getattr(fb_vae, "patcher", None)
                if fb_patcher is not None and callable(getattr(fb_patcher, "detach", None)):
                    try:
                        fb_patcher.detach(unpatch_all=unpatch_all)
                    except Exception as exc:  # noqa: BLE001
                        if _log_ref is not None:
                            _log_ref.warning("[qf_native] Fast VAE fallback detach returned error: %s", exc)
                if sys is None or sys.is_finalizing() or not hasattr(self, "model"):
                    return getattr(self, "model", None)
                return super().detach(unpatch_all=unpatch_all)

        @qfe.console_safe_methods
        class _QuantFuncFastComfyVAE(csd.VAE):
            """ComfyUI comfy.sd.VAE wrapper driving universal native Fast VAE decode & encode."""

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
                spec = first_stage_model.spec
                r_s = int(spec.spatial_downscale_ratio)
                r_t = int(spec.temporal_downscale_ratio)

                self.latent_channels = int(spec.latent_channels)
                self.latent_dim = int(spec.latent_dim)
                self.output_channels = int(spec.out_channels)
                self.pad_channel_value = spec.pad_channel_value
                self.extra_1d_channel = (
                    int(getattr(first_stage_model, "latent_frequency_bins", _fvc._ltx25_defaults().audio_freq_bins))
                    if spec.family == "ltx25_audio"
                    else None
                )
                self.disable_offload = bool(spec.family == "ltx25_audio")
                self.not_video = bool(spec.not_video)
                self.crop_input = bool(
                    spec.family not in ("ltx25_video_na", "ltx25_video_conv", "ltx25_audio")
                )
                self.handles_tiling = True
                self.truncates_unaligned_video_frames = bool(spec.truncates_unaligned_video_frames)
                self.format_encoded = None
                self.size = None
                if spec.family == "ltx25_audio":
                    self.audio_sample_rate = int(getattr(first_stage_model, "sample_rate", _fvc._ltx25_defaults().audio_sr_in))
                    self.audio_sample_rate_output = int(
                        getattr(first_stage_model, "output_sample_rate", _fvc._ltx25_defaults().audio_sr_out_bwe)
                    )
                    self.working_dtypes = [torch.float32]
                else:
                    self.audio_sample_rate = 44100
                    self.working_dtypes = [torch.bfloat16, torch.float16, torch.float32]
                # Native engine consumes/produces [0, 1] directly via QF_VAE_COLOR_RGB_01.
                self.process_input = lambda image: image
                self.process_output = lambda image: image

                if spec.family == "ltx25_audio":
                    self.upscale_ratio = r_s
                    self.downscale_ratio = r_s
                    self.upscale_index_formula = None
                    self.downscale_index_formula = None
                elif self.latent_dim == 3 and r_t > 1:
                    self.upscale_ratio = (lambda a, _rt=r_t: max(0, a * _rt - (_rt - 1)), r_s, r_s)
                    self.upscale_index_formula = (r_t, r_s, r_s)
                    self.downscale_ratio = (lambda a, _rt=r_t: max(0, math.floor((a + (_rt - 1)) / _rt)), r_s, r_s)
                    self.downscale_index_formula = (r_t, r_s, r_s)
                else:
                    self.upscale_ratio = r_s
                    self.downscale_ratio = r_s
                    self.upscale_index_formula = None
                    self.downscale_index_formula = None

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
                    eng = getattr(first_stage_model, "_qf", None)
                    budget = int(getattr(eng, "vram_budget_bytes", 0) or 0) if eng is not None else 0
                    return weights, budget

                def _memory_used_decode(shape=None, dt=None):
                    floor = int(first_stage_model.memory_required(shape) or 0)
                    eff_dt = vae_dtype if dt is None else dt
                    if spec.family == "ltx25_audio":
                        d = _fvc._ltx25_defaults()
                        act_work = (
                            max(1, int(shape[0])) * max(1, int(shape[2])) * max(1, int(shape[3])) * d.audio_dec_mem_mult * int(mm.dtype_size(eff_dt))
                            if shape is not None and len(shape) >= 4
                            else 0
                        )
                    else:
                        act_work = (
                            _fvc._fast_vae_working_set_bytes(
                                shape,
                                int(mm.dtype_size(eff_dt)),
                                spatial_ratio=r_s,
                                temporal_ratio=r_t,
                                is_encode=False,
                                family=spec.family,
                            )
                            if shape is not None
                            else 0
                        )
                    weights, budget = _vae_weights_and_budget()
                    return _fvc._fast_vae_stage_vram_bytes(
                        weights,
                        act_work,
                        floor,
                        getattr(self, "device", device),
                        vram_budget_bytes=budget,
                        is_video_decode=(
                            spec.family != "ltx25_audio"
                            and int(r_t or 1) > 1
                            and _fvc._is_multiframe_latent_shape(shape)
                        ),
                    )

                def _memory_used_encode(shape=None, dt=None):
                    floor = int(first_stage_model.memory_required(shape) or 0)
                    eff_dt = vae_dtype if dt is None else dt
                    if spec.family == "ltx25_audio":
                        d = _fvc._ltx25_defaults()
                        act_work = (
                            max(1, int(shape[-1])) * d.audio_enc_mem_mult * int(mm.dtype_size(eff_dt))
                            if shape is not None and len(shape) >= 3
                            else 0
                        )
                    else:
                        act_work = (
                            _fvc._fast_vae_working_set_bytes(
                                shape,
                                int(mm.dtype_size(eff_dt)),
                                spatial_ratio=r_s,
                                temporal_ratio=r_t,
                                is_encode=True,
                                family=spec.family,
                            )
                            if shape is not None
                            else 0
                        )
                    weights, budget = _vae_weights_and_budget()
                    return _fvc._fast_vae_stage_vram_bytes(
                        weights, act_work, floor, getattr(self, "device", device), vram_budget_bytes=budget
                    )

                self.memory_used_decode = _memory_used_decode
                self.memory_used_encode = _memory_used_encode
                self.device = device
                self.vae_dtype = vae_dtype
                self.output_device = mm.intermediate_device()
                offload_device = mm.vae_offload_device()
                mm.archive_model_dtypes(self.first_stage_model)
                self.patcher = _QuantFuncFastVaePatcher(
                    self.first_stage_model,
                    load_device=self.device,
                    offload_device=offload_device,
                )
                self.model_size()

            def model_size(self):
                self.size = int(self.patcher.model_size())
                return self.size

            def clone(self):
                n = super().clone()
                n.truncates_unaligned_video_frames = self.truncates_unaligned_video_frames
                return n

            def _ensure_native_ready(self):
                return self.first_stage_model._ensure_native_or_fallback()

            def _fallback_stock(self):
                fb = self.first_stage_model._fallback_vae
                if fb is None:
                    with self.first_stage_model._backend_lock:
                        self.first_stage_model._activate_fallback_unlocked()
                        fb = self.first_stage_model._fallback_vae
                return fb

            def _reclaim_stage_vram(self, needed_bytes, *, target_device=None, allow_surgical_partial=True):
                keep_objs = (self.patcher, self.first_stage_model, getattr(self.first_stage_model, "_qf", None))
                qfe.reclaim_comfy_vram_for_stage(
                    needed_bytes,
                    self.device if target_device is None else target_device,
                    keep_patchers=keep_objs,
                    allow_surgical_partial=allow_surgical_partial,
                )

            def _is_heavy_video_decode(self, shape):
                fsm = self.first_stage_model
                fn = getattr(fsm, "_is_video_decode_op", None)
                if callable(fn):
                    return bool(fn(shape, is_encode=False))
                return bool(
                    getattr(fsm, "family", None) != "ltx25_audio"
                    and int(getattr(fsm, "temporal_downscale_ratio", 1) or 1) > 1
                    and _fvc._is_multiframe_latent_shape(shape)
                )

            def _prepare_native_stage(
                self,
                needed_bytes,
                rank_dev,
                *,
                ensure_ready_fn,
                parallel_rank_pin=None,
                is_heavy_stage=False,
            ):
                keep_extra = (self.first_stage_model, getattr(self.first_stage_model, "_qf", None))
                return qfe.prepare_native_stage_vram(
                    self.patcher,
                    needed_bytes,
                    rank_dev,
                    ensure_ready_fn=ensure_ready_fn,
                    keep_patchers=keep_extra,
                    force_full_load=self.disable_offload,
                    register_on_gpu=(parallel_rank_pin is None),
                    is_heavy_stage=is_heavy_stage,
                    cmm=mm,
                )

            def _sync_audio_output_sample_rate(self):
                if getattr(self.first_stage_model, "family", None) == "ltx25_audio":
                    sr = int(getattr(self.first_stage_model, "output_sample_rate", 0) or 0)
                    if sr > 0:
                        self.audio_sample_rate_output = sr

            def _rank_stage_device(self, parallel_rank_pin=None, device_id=None):
                if device_id is not None and self.device.type == "cuda":
                    return torch.device("cuda", int(device_id))
                if parallel_rank_pin is not None and self.device.type == "cuda":
                    return torch.device("cuda", self.first_stage_model._pin_device_id(parallel_rank_pin))
                return self.device

            @staticmethod
            def _extract_decode_timestep(vae_options):
                if vae_options is not None and callable(getattr(vae_options, "get", None)):
                    ts = vae_options.get("decode_timestep")
                    if ts is not None:
                        return ts
                    ts = vae_options.get("timestep")
                    if ts is not None:
                        return ts
                return None

            def decode(self, samples_in, vae_options=None, *, parallel_rank_pin=None):
                self.throw_exception_if_invalid()
                if self.first_stage_model.family == "ltx25_audio":
                    memory_used = self.memory_used_decode(samples_in.shape, self.vae_dtype)
                    rank_dev = self._rank_stage_device(parallel_rank_pin)
                    stage_res = self._prepare_native_stage(
                        memory_used,
                        rank_dev,
                        ensure_ready_fn=self._ensure_native_ready,
                        parallel_rank_pin=parallel_rank_pin,
                        is_heavy_stage=False,
                    )
                    if not stage_res.ready:
                        return self._fallback_stock().decode(samples_in, vae_options=vae_options or {})
                    out = self.first_stage_model._decode_audio_native_impl(
                        samples_in, output_device=self.output_device, parallel_rank_pin=parallel_rank_pin
                    )
                    self._sync_audio_output_sample_rate()
                    return out.to(device=self.output_device).movedim(1, -1)

                if self.latent_dim == 2 and samples_in.ndim == 5:
                    samples_in = samples_in[:, :, 0]
                memory_used = self.memory_used_decode(samples_in.shape, self.vae_dtype)
                rank_dev = self._rank_stage_device(parallel_rank_pin)
                is_heavy = self._is_heavy_video_decode(samples_in.shape)
                stage_res = self._prepare_native_stage(
                    memory_used,
                    rank_dev,
                    ensure_ready_fn=self._ensure_native_ready,
                    parallel_rank_pin=parallel_rank_pin,
                    is_heavy_stage=is_heavy,
                )
                if not stage_res.ready:
                    if parallel_rank_pin is not None:
                        with self.first_stage_model._backend_lock:
                            return self._fallback_stock().decode(samples_in, vae_options=vae_options or {})
                    return self._fallback_stock().decode(samples_in, vae_options=vae_options or {})
                decode_ts = self._extract_decode_timestep(vae_options)
                try:
                    return self.first_stage_model.decode_bthwc(
                        samples_in,
                        output_device=self.output_device,
                        output_dtype=self.vae_output_dtype(),
                        parallel_rank_pin=parallel_rank_pin,
                        timestep=decode_ts,
                    )
                except Exception as exc:
                    if not qfh3._is_oom_error(exc):
                        raise
                    mm.soft_empty_cache()
                    tile = _qf_tile_alg.compute_oom_emergency_tile(self.spacial_compression_decode())
                    overlap = max(2, tile // 4)
                    return self.first_stage_model.decode_bthwc(
                        samples_in,
                        tile_h=tile,
                        tile_w=tile,
                        tile_overlap=overlap,
                        output_device=self.output_device,
                        output_dtype=self.vae_output_dtype(),
                        parallel_rank_pin=parallel_rank_pin,
                        timestep=decode_ts,
                    )

            def decode_rank_local(self, samples_in, *, parallel_rank_pin=0, device_id=None, vae_options=None):
                return self.decode(samples_in, vae_options=vae_options, parallel_rank_pin=int(parallel_rank_pin))

            def decode_tiled(
                self,
                samples,
                tile_x=None,
                tile_y=None,
                overlap=None,
                tile_t=None,
                overlap_t=None,
                *,
                parallel_rank_pin=None,
                timestep=None,
            ):
                self.throw_exception_if_invalid()
                if self.first_stage_model.family == "ltx25_audio":
                    memory_used = self.memory_used_decode(samples.shape, self.vae_dtype)
                    rank_dev = self._rank_stage_device(parallel_rank_pin)
                    stage_res = self._prepare_native_stage(
                        memory_used,
                        rank_dev,
                        ensure_ready_fn=self._ensure_native_ready,
                        parallel_rank_pin=parallel_rank_pin,
                        is_heavy_stage=False,
                    )
                    if not stage_res.ready:
                        return self._fallback_stock().decode_tiled(
                            samples,
                            tile_x=tile_x,
                            tile_y=tile_y,
                            overlap=overlap,
                            tile_t=tile_t,
                            overlap_t=overlap_t,
                        )
                    out = self.first_stage_model._decode_audio_native_impl(
                        samples, output_device=self.output_device, parallel_rank_pin=parallel_rank_pin
                    )
                    self._sync_audio_output_sample_rate()
                    return out.to(device=self.output_device).movedim(1, -1)

                if self.latent_dim == 2 and samples.ndim == 5:
                    samples = samples[:, :, 0]
                is_ltx_vid = self.first_stage_model.family in ("ltx25_video_na", "ltx25_video_conv")
                if is_ltx_vid:
                    # Stages 1-4 run at full spatial resolution (only temporal windowing splits T).
                    eff_t_bound = tile_t if (overlap_t is not None and int(overlap_t) > 0) else None
                    est_shape = self._tile_bounded_shape(samples.shape, None, None, eff_t_bound)
                else:
                    est_shape = self._tile_bounded_shape(samples.shape, tile_x, tile_y, tile_t)
                memory_used = self.memory_used_decode(est_shape, self.vae_dtype)
                rank_dev = self._rank_stage_device(parallel_rank_pin)
                is_heavy = self._is_heavy_video_decode(est_shape)
                stage_res = self._prepare_native_stage(
                    memory_used,
                    rank_dev,
                    ensure_ready_fn=self._ensure_native_ready,
                    parallel_rank_pin=parallel_rank_pin,
                    is_heavy_stage=is_heavy,
                )
                if not stage_res.ready:
                    return self._fallback_stock().decode_tiled(
                        samples,
                        tile_x=tile_x,
                        tile_y=tile_y,
                        overlap=overlap,
                        tile_t=tile_t,
                        overlap_t=overlap_t,
                    )

                r_t = max(1, int(self.first_stage_model.temporal_downscale_ratio))
                t_lat = int(samples.shape[2]) if samples.ndim == 5 else 1
                h_lat = int(samples.shape[-2])
                w_lat = int(samples.shape[-1])
                is_causal_t = (
                    samples.ndim == 5
                    and r_t > 1
                    and (self.first_stage_model._expected_out_frames(2) == 1 + r_t)
                )

                def _run_decode_tiled_once(cur_tx, cur_ty, cur_ov, cur_tt, cur_ov_t):
                    th, tw, ov, tt = self.first_stage_model._normalize_decode_tile_args(
                        samples, cur_tx, cur_ty, cur_ov, cur_tt
                    )
                    if samples.ndim == 5 and self.first_stage_model.family != "ltx25_video_na":
                        windows = _qf_tile_alg.compute_causal_decode_windows(
                            t_lat, tt, cur_ov_t, r_t, is_causal_t
                        )
                        if windows is not None:
                            chunks = []
                            for win in windows:
                                z_slice = samples[:, :, win.start : win.end].contiguous()
                                dec = self.first_stage_model.decode_bthwc(
                                    z_slice,
                                    tile_h=th,
                                    tile_w=tw,
                                    tile_overlap=ov,
                                    tile_t=0,
                                    output_device=self.output_device,
                                    output_dtype=self.vae_output_dtype(),
                                    parallel_rank_pin=parallel_rank_pin,
                                    timestep=timestep,
                                )
                                chunks.append((dec, win.overlap_out))
                            return _qf_tile_alg.stitch_temporal_windows(chunks, time_dim=1, torch_mod=torch)
                    return self.first_stage_model.decode_bthwc(
                        samples,
                        tile_h=th,
                        tile_w=tw,
                        tile_overlap=ov,
                        tile_t=tt,
                        output_device=self.output_device,
                        output_dtype=self.vae_output_dtype(),
                        parallel_rank_pin=parallel_rank_pin,
                        timestep=timestep,
                    )

                cur_tx, cur_ty, cur_ov, cur_tt, cur_ov_t = tile_x, tile_y, overlap, tile_t, overlap_t
                max_oom_attempts = 7
                retried_at_floor = False
                for attempt in range(max_oom_attempts):
                    try:
                        return _run_decode_tiled_once(cur_tx, cur_ty, cur_ov, cur_tt, cur_ov_t)
                    except Exception as exc:
                        if not qfh3._is_oom_error(exc) or attempt + 1 >= max_oom_attempts:
                            raise
                        reclaim_target = max(memory_used, int(qfe.cuda_total_vram_bytes(rank_dev) or 0), 1)
                        self._reclaim_stage_vram(reclaim_target, target_device=rank_dev)
                        mm.soft_empty_cache()
                        (next_tx, next_ty, next_ov, next_tt, next_ov_t), shrunk = (
                            _qf_tile_alg.step_down_decode_tiled_oom(
                                ndim=samples.ndim,
                                t_lat=t_lat,
                                h_lat=h_lat,
                                w_lat=w_lat,
                                tile_x=cur_tx,
                                tile_y=cur_ty,
                                overlap=cur_ov,
                                tile_t=cur_tt,
                                overlap_t=cur_ov_t,
                                is_causal_t=is_causal_t,
                            )
                        )
                        if not shrunk:
                            if retried_at_floor:
                                raise
                            retried_at_floor = True
                        cur_tx, cur_ty, cur_ov, cur_tt, cur_ov_t = (
                            next_tx, next_ty, next_ov, next_tt, next_ov_t,
                        )
                raise RuntimeError("QuantFuncFastVAE: decode_tiled OOM retry budget exhausted")

            def _prepare_encode_pixels_bthwc(self, pixel_samples):
                cropped = self.vae_encode_crop_pixels(pixel_samples)
                if self.latent_dim == 3 and cropped.ndim == 4:
                    if not self.not_video:
                        if self.truncates_unaligned_video_frames:
                            up_r = self.upscale_ratio
                            dn_r = self.downscale_ratio
                            if isinstance(up_r, (tuple, list)) and isinstance(dn_r, (tuple, list)):
                                max_f = int(up_r[0](dn_r[0](int(cropped.shape[0]))))
                                if max_f > 0 and max_f < int(cropped.shape[0]):
                                    cropped = cropped[:max_f]
                        # [F, H, W, C] -> [1, F, H, W, C]
                        return cropped.unsqueeze(0)
                    # [B, H, W, C] -> [B, 1, H, W, C]
                    return cropped.unsqueeze(1)
                return cropped

            def encode(self, pixel_samples, *, parallel_rank_pin=None):
                self.throw_exception_if_invalid()
                rank_dev = self._rank_stage_device(parallel_rank_pin)
                if self.first_stage_model.family == "ltx25_audio":
                    pcm_bcl = pixel_samples.movedim(-1, 1) if pixel_samples.ndim == 3 else pixel_samples
                    memory_used = self.memory_used_encode(pcm_bcl.shape, self.vae_dtype)

                    def _ensure_audio_enc_ready():
                        if not self._ensure_native_ready():
                            return False
                        if not qfe.has_native_audio_ex_api(self.first_stage_model._qf.lib):
                            if self.first_stage_model._require_native:
                                raise RuntimeError(
                                    "QuantFuncFastVAE: backend='native' requested for audio encode, "
                                    "but loaded engine library lacks qf_audio_vae_encode_ex C-API"
                                )
                            return False
                        return True

                    stage_res = self._prepare_native_stage(
                        memory_used,
                        rank_dev,
                        ensure_ready_fn=_ensure_audio_enc_ready,
                        parallel_rank_pin=parallel_rank_pin,
                        is_heavy_stage=False,
                    )
                    if not stage_res.ready:
                        return self._fallback_stock().encode(pixel_samples)
                    return self.first_stage_model._encode_audio_native_impl(
                        pcm_bcl,
                        sample_rate=getattr(self, "audio_sample_rate", _fvc._ltx25_defaults().audio_sr_in),
                        output_device=self.output_device,
                        parallel_rank_pin=parallel_rank_pin,
                    )

                px = self._prepare_encode_pixels_bthwc(pixel_samples)
                memory_used = self.memory_used_encode(px.shape, self.vae_dtype)

                def _ensure_vae_enc_ready():
                    if not self._ensure_native_ready():
                        return False
                    if not _fvc.has_native_vae_encode_api(self.first_stage_model._qf.lib):
                        if self.first_stage_model._require_native:
                            raise RuntimeError(
                                "QuantFuncFastVAE: backend='native' requested for encode, "
                                "but loaded engine library lacks qf_vae_encode* C-API symbols"
                            )
                        return False
                    return True

                stage_res = self._prepare_native_stage(
                    memory_used,
                    rank_dev,
                    ensure_ready_fn=_ensure_vae_enc_ready,
                    parallel_rank_pin=parallel_rank_pin,
                    is_heavy_stage=False,
                )
                if not stage_res.ready:
                    if parallel_rank_pin is not None:
                        with self.first_stage_model._backend_lock:
                            return self._fallback_stock().encode(pixel_samples)
                    return self._fallback_stock().encode(pixel_samples)
                try:
                    out = self.first_stage_model.encode_bthwc(
                        px,
                        output_device=self.output_device,
                        output_dtype=self.vae_output_dtype(),
                        parallel_rank_pin=parallel_rank_pin,
                    )
                except Exception as exc:
                    if not qfh3._is_oom_error(exc):
                        raise
                    mm.soft_empty_cache()
                    r_s = self.first_stage_model.spatial_downscale_ratio
                    tile_px = max(r_s, (256 // r_s) * r_s)
                    ov_px = max(0, (tile_px // 4 // r_s) * r_s)
                    out = self.first_stage_model.encode_bthwc(
                        px,
                        tile_h=tile_px,
                        tile_w=tile_px,
                        tile_overlap=ov_px,
                        output_device=self.output_device,
                        output_dtype=self.vae_output_dtype(),
                        parallel_rank_pin=parallel_rank_pin,
                    )
                if self.format_encoded is not None:
                    out = self.format_encoded(out)
                return out

            def encode_rank_local(self, pixel_samples, *, parallel_rank_pin=0, device_id=None):
                return self.encode(pixel_samples, parallel_rank_pin=int(parallel_rank_pin))

            def encode_tiled(
                self,
                pixel_samples,
                tile_x=None,
                tile_y=None,
                overlap=None,
                tile_t=None,
                overlap_t=None,
                *,
                parallel_rank_pin=None,
            ):
                self.throw_exception_if_invalid()
                rank_dev = self._rank_stage_device(parallel_rank_pin)
                if self.first_stage_model.family == "ltx25_audio":
                    pcm_bcl = pixel_samples.movedim(-1, 1) if pixel_samples.ndim == 3 else pixel_samples
                    memory_used = self.memory_used_encode(pcm_bcl.shape, self.vae_dtype)

                    def _ensure_audio_enc_tiled_ready():
                        if not self._ensure_native_ready():
                            return False
                        if not qfe.has_native_audio_ex_api(self.first_stage_model._qf.lib):
                            if self.first_stage_model._require_native:
                                raise RuntimeError(
                                    "QuantFuncFastVAE: backend='native' requested for audio encode_tiled, "
                                    "but loaded engine library lacks qf_audio_vae_encode_ex C-API"
                                )
                            return False
                        return True

                    stage_res = self._prepare_native_stage(
                        memory_used,
                        rank_dev,
                        ensure_ready_fn=_ensure_audio_enc_tiled_ready,
                        parallel_rank_pin=parallel_rank_pin,
                        is_heavy_stage=False,
                    )
                    if not stage_res.ready:
                        return self._fallback_stock().encode_tiled(
                            pixel_samples,
                            tile_x=tile_x,
                            tile_y=tile_y,
                            overlap=overlap,
                            tile_t=tile_t,
                            overlap_t=overlap_t,
                        )
                    return self.first_stage_model._encode_audio_native_impl(
                        pcm_bcl,
                        sample_rate=getattr(self, "audio_sample_rate", _fvc._ltx25_defaults().audio_sr_in),
                        output_device=self.output_device,
                        parallel_rank_pin=parallel_rank_pin,
                    )

                px = self._prepare_encode_pixels_bthwc(pixel_samples)
                memory_used = self.memory_used_encode(px.shape, self.vae_dtype)

                def _ensure_vae_enc_tiled_ready():
                    if not self._ensure_native_ready():
                        return False
                    if not _fvc.has_native_vae_encode_api(self.first_stage_model._qf.lib):
                        if self.first_stage_model._require_native:
                            raise RuntimeError(
                                "QuantFuncFastVAE: backend='native' requested for encode_tiled, "
                                "but loaded engine library lacks qf_vae_encode* C-API symbols"
                            )
                        return False
                    return True

                stage_res = self._prepare_native_stage(
                    memory_used,
                    rank_dev,
                    ensure_ready_fn=_ensure_vae_enc_tiled_ready,
                    parallel_rank_pin=parallel_rank_pin,
                    is_heavy_stage=False,
                )
                if not stage_res.ready:
                    return self._fallback_stock().encode_tiled(
                        pixel_samples,
                        tile_x=tile_x,
                        tile_y=tile_y,
                        overlap=overlap,
                        tile_t=tile_t,
                        overlap_t=overlap_t,
                    )
                r_s = self.first_stage_model.spatial_downscale_ratio
                th, tw, ov = _qf_tile_alg.align_encode_spatial_tiles(tile_x, tile_y, overlap, r_s)
                if px.ndim == 5:
                    r_t = max(1, int(self.first_stage_model.temporal_downscale_ratio))
                    is_causal_t = r_t > 1 and (self.first_stage_model._expected_out_frames(2) == 1 + r_t)
                    windows = _qf_tile_alg.compute_causal_encode_windows(
                        int(px.shape[1]), tile_t, overlap_t, r_t, is_causal_t
                    )
                    if windows is not None:
                        chunks = []
                        for win in windows:
                            px_slice = px[:, win.start : win.end].contiguous()
                            enc = self.first_stage_model.encode_bthwc(
                                px_slice,
                                tile_h=th,
                                tile_w=tw,
                                tile_overlap=ov,
                                output_device=self.output_device,
                                output_dtype=self.vae_output_dtype(),
                                parallel_rank_pin=parallel_rank_pin,
                            )
                            chunks.append((enc, win.overlap_out))
                        out = _qf_tile_alg.stitch_temporal_windows(chunks, time_dim=2, torch_mod=torch)
                        if self.format_encoded is not None:
                            out = self.format_encoded(out)
                        return out
                out = self.first_stage_model.encode_bthwc(
                    px,
                    tile_h=th,
                    tile_w=tw,
                    tile_overlap=ov,
                    output_device=self.output_device,
                    output_dtype=self.vae_output_dtype(),
                    parallel_rank_pin=parallel_rank_pin,
                )
                if self.format_encoded is not None:
                    out = self.format_encoded(out)
                return out

        if qfcs is not None and callable(getattr(qfcs, "install_vae_provenance_hook", None)):
            qfcs.install_vae_provenance_hook(_QuantFuncFastComfyVAE)

        _fvc._FAST_COMFY_CLASSES_CACHE = (_QuantFuncFastVaePatcher, _QuantFuncFastComfyVAE)
        return _fvc._FAST_COMFY_CLASSES_CACHE


# -- Unified loader entry points ----------------------------------------------

def _try_build_native_fast_vae(
    spec,
    target_device,
    target_dtype,
    *,
    precision,
    backend_mode,
    attention_mode="auto",
    sparse_attention="auto",
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    attention_mode = _fvc.validate_attention_mode(attention_mode)
    norm_sparse = _fvc.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)
    is_audio = spec.family == "ltx25_audio"
    is_ltx = spec.family in ("ltx25_video_na", "ltx25_video_conv", "ltx25_audio")
    if is_ltx and norm_sparse != "auto":
        raise ValueError("QuantFuncFastVAE: sparse_attention is not supported for LTX-2.5 VAEs")
    opts_require_native = (attention_mode in _fvc._NATIVE_ONLY_ATTENTION_MODES) or (norm_sparse == "on")
    if backend_mode == "python":
        if opts_require_native:
            raise RuntimeError(
                "QuantFuncFastVAE: selected attention_mode/sparse_attention requires native CUDA acceleration "
                "(backend='python' is unsupported)"
            )
        return None
    require_native = (backend_mode == "native") or opts_require_native

    if target_device.type != "cuda":
        if require_native:
            raise RuntimeError(
                f"QuantFuncFastVAE: backend='native' requires a CUDA device, got {target_device}"
            )
        return None
    if precision == "fp32" and not is_audio:
        if require_native:
            raise RuntimeError(
                "QuantFuncFastVAE: backend='native' supports precision 'auto', 'bf16', or 'fp16' (got 'fp32')"
            )
        return None

    dev_id = 0 if target_device.index is None else int(target_device.index)
    if not require_native:
        try:
            if not qfe.has_ready_so(device_id=dev_id):
                return None
            lib = qfe.load_lib(device_id=dev_id)
        except Exception as exc:  # noqa: BLE001
            _log.info("[qf_native] QuantFuncFastVAE native engine unavailable, falling back: %s", exc)
            return None
        api_ok = (
            qfe.has_native_audio_api(lib) and qfe.has_native_audio_ex_api(lib)
            if is_audio
            else qfe.has_native_vae_api(lib)
        )
        if not api_ok:
            _log.info("[qf_native] Loaded engine lacks native %sVAE C-API, falling back to stock VAE", "Audio " if is_audio else "")
            return None
        try:
            _fvc.assert_engine_supports_fast_vae(lib)
            if is_ltx:
                ver = qfe.engine_version_tuple(lib)
                min_v028 = _fvc._capi_spec().min_v028_engine_version
                if ver is None or ver < min_v028:
                    ver_s = "unknown" if ver is None else ".".join(str(x) for x in ver)
                    raise qfe.QFVaeUnsupportedError(
                        f"LTX-2.5 native VAE requires QuantFunc PC Engine >= 0.0.28 (loaded {ver_s})"
                    )
        except qfe.QFVaeUnsupportedError as exc:
            _log.info("[qf_native] %s; falling back to stock VAE", exc)
            return None
    else:
        lib = qfe.load_lib(device_id=dev_id)
        if is_audio:
            if not (qfe.has_native_audio_api(lib) and qfe.has_native_audio_ex_api(lib)):
                raise RuntimeError(
                    "QuantFuncFastVAE: backend='native' requested, but loaded engine library lacks qf_audio_vae_* symbols"
                )
        elif not qfe.has_native_vae_api(lib):
            raise RuntimeError(
                "QuantFuncFastVAE: backend='native' requested, but loaded engine library lacks qf_vae_* symbols"
            )
        _fvc.assert_engine_supports_fast_vae(lib)
        if is_ltx:
            ver = qfe.engine_version_tuple(lib)
            min_v028 = _fvc._capi_spec().min_v028_engine_version
            if ver is None or ver < min_v028:
                ver_s = "unknown" if ver is None else ".".join(str(x) for x in ver)
                raise RuntimeError(
                    f"QuantFuncFastVAE: backend='native' for LTX-2.5 requires Engine >= 0.0.28 (loaded {ver_s})"
                )

    if not is_audio:
        _fvc.bind_optional_vae_encode(lib)

    eff_dtype = _fvc.resolve_fast_vae_dtype(
        precision,
        target_device,
        lib=lib,
        checkpoint_dtype=spec.checkpoint_dtype,
        family=spec.family,
    )
    if is_audio:
        create_cfg = {
            "pinned_memory": bool(pinned_memory),
            "vram_budget_mb": int(vram_budget_mb),
        }
        parallel_devices = None
        if parallel_config is not None and _qfmg is not None:
            _qfmg.normalize_parallel_config(parallel_config)
    else:
        cfg_dtype = (
            "auto"
            if precision == "auto"
            else ("bf16" if eff_dtype == torch.bfloat16 else "fp16")
        )
        create_cfg = {
            "vae_arch": spec.vae_arch,
            "compute_dtype": cfg_dtype,
            "attention_mode": attention_mode,
            "offload_mode": offload_mode,
            "pinned_memory": bool(pinned_memory),
            "vram_budget_mb": int(vram_budget_mb),
        }
        if not is_ltx and norm_sparse != "auto":
            create_cfg["sparse_attention"] = norm_sparse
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
        recipe_key = qfh3._vae_cache_key(lib, spec.path, dev_id, create_cfg)
    except ValueError:
        recipe_key = None
    if recipe_key is None:
        recipe_key = (
            qfh3._vae_lib_cache_token(lib),
            os.path.realpath(os.fspath(spec.path)),
            int(dev_id),
            json.dumps(create_cfg, sort_keys=True, allow_nan=False, separators=(",", ":")),
        )

    cache_reused = qfh3._is_vae_recipe_cached(lib, recipe_key)
    handle = _fvc.QFLazyFastVaeEngine(
        lib=lib,
        weights_path=spec.path,
        device_id=dev_id,
        create_cfg=create_cfg,
        vram_budget_bytes=int(vram_budget_mb) << 20,
        recipe_key=recipe_key,
        cold_fallback_bytes=file_bytes,
        is_audio=is_audio,
    )
    if not lazy:
        try:
            handle.ensure()
        except qfe.QFVaeUnsupportedError as exc:
            handle.destroy()
            if require_native:
                raise RuntimeError(str(exc)) from exc
            _log.info("[qf_native] Native VAE refused checkpoint/config, falling back to stock VAE: %s", exc)
            return None
        except BaseException:
            handle.destroy()
            raise

    try:
        model = _fvc._QuantFuncFastVaeModel(
            spec,
            eff_dtype,
            handle,
            cold_fallback_bytes=file_bytes,
            target_device=target_device,
            require_native=require_native,
            attention_mode=attention_mode,
            sparse_attention=norm_sparse,
            parallel_devices=parallel_devices,
        )
        model._qf_cache_reused = bool(cache_reused)  # noqa: SLF001
    except BaseException:
        handle.destroy()
        raise
    return model.eval(), eff_dtype


def load_fast_comfy_vae(
    path,
    *,
    device=None,
    backend="auto",
    precision="auto",
    attention_mode="auto",
    sparse_attention="auto",
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    """Load any supported VAE checkpoint and return a ComfyUI-compatible comfy.sd.VAE."""
    backend_mode = _fvc.resolve_effective_backend(backend)
    _fvc.validate_precision_choice(precision)
    attention_mode = _fvc.validate_attention_mode(attention_mode)
    norm_sparse = _fvc.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)
    pinned_memory = qfh3.validate_pinned_memory(pinned_memory)
    offload_mode = qfh3.validate_offload_mode(offload_mode)
    vram_budget_mb = qfh3.validate_vram_budget_mb(vram_budget_mb)
    lazy = qfh3.validate_lazy(lazy)

    spec = _fvc.detect_fast_vae_checkpoint(path, raise_on_unsupported=(backend_mode == "native"))

    if spec.family == "h3":
        # Delegate MiniMax-H3 checkpoints to qf_h3_vae directly without mutating process-global os.environ.
        return qfh3.load_h3_comfy_vae(
            path,
            device=device,
            dtype=precision,
            attention_mode=attention_mode,
            sparse_attention=norm_sparse,
            backend=backend_mode,
            pinned_memory=pinned_memory,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            lazy=lazy,
            parallel_config=parallel_config,
            pre_detected_spec=getattr(spec, "h3_spec", None),
        )

    if spec.family in ("ltx25_video_na", "ltx25_video_conv", "ltx25_audio") and norm_sparse != "auto":
        raise ValueError("QuantFuncFastVAE: sparse_attention is not supported for LTX-2.5 VAEs")

    opts_require_native = (attention_mode in _fvc._NATIVE_ONLY_ATTENTION_MODES) or (norm_sparse == "on")

    if device is None:
        if parallel_config is not None and _qfmg is not None and torch.cuda.is_available():
            target_device = torch.device("cuda", _qfmg.primary_device_id(parallel_config, default=0))
        else:
            try:
                import comfy.model_management as mm  # noqa: PLC0415
                target_device = mm.vae_device()
            except Exception:  # noqa: BLE001
                target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    target_dtype = _fvc.resolve_fast_vae_dtype(
        precision,
        target_device,
        checkpoint_dtype=spec.checkpoint_dtype,
        family=spec.family,
    )

    fallback_path = _fvc._stock_fallback_vae_path(path, spec.path)
    if spec.family == "unsupported":
        if opts_require_native:
            raise RuntimeError(
                "QuantFuncFastVAE: selected attention_mode/sparse_attention requires native CUDA acceleration "
                "and cannot fall back to stock ComfyUI VAE"
            )
        if attention_mode == "sparse" and norm_sparse == "auto":
            _log.warning(
                "[qf_native] QuantFuncFastVAE: stock ComfyUI VAE fallback executes "
                "attention_mode='sparse' with exact attention."
            )
        _log.info(
            "[qf_native] QuantFuncFastVAE checkpoint %s (%s) not natively accelerated; "
            "falling back to stock ComfyUI VAE.",
            os.path.basename(fallback_path),
            spec.unsupported_reason,
        )
        return _fvc._load_stock_comfy_vae(fallback_path, spec=spec, device=target_device, dtype=target_dtype)

    native_pair = _try_build_native_fast_vae(
        spec,
        target_device,
        target_dtype,
        precision=precision,
        backend_mode=backend_mode,
        attention_mode=attention_mode,
        sparse_attention=norm_sparse,
        pinned_memory=pinned_memory,
        offload_mode=offload_mode,
        vram_budget_mb=vram_budget_mb,
        lazy=lazy,
        parallel_config=parallel_config,
    )
    if native_pair is not None:
        native_model, eff_dtype = native_pair
        _patcher_cls, comfy_vae_cls = _get_fast_comfy_vae_classes()
        vae = comfy_vae_cls(native_model, device=target_device, vae_dtype=eff_dtype)
        action = "reused" if getattr(native_model, "_qf_cache_reused", False) else "loaded"
        _log.info(
            "[qf_native] QuantFuncFastVAE %s arch=%s family=%s quant=%s dtype=%s device=%s backend=native",
            action,
            spec.vae_arch,
            spec.family,
            spec.quant,
            eff_dtype,
            target_device,
        )
        return vae

    if opts_require_native:
        raise RuntimeError(
            "QuantFuncFastVAE: selected attention_mode/sparse_attention requires native CUDA acceleration "
            "and cannot fall back to stock ComfyUI VAE"
        )
    if attention_mode == "sparse" and norm_sparse == "auto":
        _log.warning(
            "[qf_native] QuantFuncFastVAE: stock ComfyUI VAE fallback executes "
            "attention_mode='sparse' with exact attention."
        )
    return _fvc._load_stock_comfy_vae(fallback_path, spec=spec, device=target_device, dtype=target_dtype)
