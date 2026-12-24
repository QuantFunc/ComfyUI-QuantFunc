"""qf_h3_modelpatcher -- MiniMax-H3 joint audio+video family seam for QuantFunc PC Engine."""
import inspect
import math
import os

import torch
import comfy.conds
import comfy.model_base
import comfy.supported_models
from comfy.ldm.minimax.model import pack_audio, unpack_audio, patchify_video, unpatchify_video

from ...cond_select import _facade_ns as qf_cond_select
from ...runtime_policy import _engine_facade as qfe
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype, QFSessionModelMixin

FAMILY = "minimax-h3"
_log = qfe.logger(__name__)
_H3_PATCH = tuple(inspect.signature(patchify_video).parameters["patch_size"].default)
_AUDIO_ENHANCE_DEPRECATION_WARNED = False
_H3_PAYLOAD_COND_CACHE = {}
qfe._qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_h3_modelpatcher.payload_cache",
    offload_vram=None,
    release_all=lambda _ctx=None: _H3_PAYLOAD_COND_CACHE.clear() or 0,
    holds_gpu_resources=False,
    symbols=("_H3_PAYLOAD_COND_CACHE",),
)


def _validate_cond_noise_aug(val, key_name="minimax_audio_cond_noise_aug"):
    """Validate conditioning noise aug key as a finite scalar float in [0.0, 1.0]."""
    if isinstance(val, bool):
        raise RuntimeError(
            f"qf_native H3: {key_name} must be a finite scalar in [0.0, 1.0], got bool {val!r}")
    if torch.is_tensor(val):
        if val.dtype == torch.bool or val.ndim != 0 or val.numel() != 1:
            raise RuntimeError(
                f"qf_native H3: {key_name} tensor must be a 0-D non-bool scalar, "
                f"got dtype={val.dtype} shape={tuple(val.shape)}")
        try:
            fval = float(val.item())
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"qf_native H3: {key_name} tensor unreadable: {exc}") from exc
    elif isinstance(val, (int, float)):
        try:
            fval = float(val)
        except OverflowError as exc:
            raise RuntimeError(
                f"qf_native H3: {key_name} out of float range: {val!r}") from exc
    else:
        raise RuntimeError(
            f"qf_native H3: {key_name} must be a finite scalar in [0.0, 1.0], "
            f"got {type(val).__name__}")
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise RuntimeError(
            f"qf_native H3: {key_name} must be finite and in [0.0, 1.0], got {fval!r}")
    return fval


def _validate_audio_cond_noise_aug(val):
    """Validate minimax_audio_cond_noise_aug as a finite scalar float in [0.0, 1.0]."""
    return _validate_cond_noise_aug(val, "minimax_audio_cond_noise_aug")


def _payload_has_audio_refs(payload):
    if not isinstance(payload, dict):
        return False
    return any(isinstance(r, dict) and r.get("kind") in ("audio", "video_audio") for r in (payload.get("refs") or ()))


def _payload_sigs(payload):
    """Return (visual_subsequence_sig, full_av_sig) in a single pass."""
    pl = payload if isinstance(payload, dict) else {}
    kf_sig = []
    for e in (pl.get("keyframes") or ()):
        if not isinstance(e, dict):
            kf_sig.append(("__non_dict__", type(e).__name__, id(e)))
            continue
        lat = e.get("latent")
        if lat is not None:
            kf_sig.append((
                0 if int(e.get("resolved_frame_index", 0)) == 0 else -1,
                tuple(int(d) for d in lat.shape),
                lat.dtype,
            ))
    kf_sig_t = tuple(kf_sig)
    vis_refs = []
    full_refs = []
    for r in (pl.get("refs") or ()):
        if not isinstance(r, dict):
            marker = ("__non_dict__", type(r).__name__, id(r))
            full_refs.append(marker)
            vis_refs.append(marker)
            continue
        kind = r.get("kind")
        lat = r.get("latent")
        alat = r.get("audio_latent")
        lat_sig = (tuple(int(d) for d in lat.shape), lat.dtype) if lat is not None else None
        alat_sig = (tuple(int(d) for d in alat.shape), alat.dtype) if alat is not None else None
        full_refs.append((kind, lat_sig, alat_sig))
        if kind != "audio":
            vis_refs.append(("video" if kind == "video_audio" else kind, lat_sig))
    return (kf_sig_t, tuple(vis_refs)), (kf_sig_t, tuple(full_refs))


def _h3_payload_numel(payload):
    if not isinstance(payload, dict):
        return 0
    total = 0
    for key in ("keyframes", "refs"):
        for entry in (payload.get(key) or ()):
            if not isinstance(entry, dict):
                continue
            for tkey in ("latent", "audio_latent"):
                t = entry.get(tkey)
                if torch.is_tensor(t):
                    total += int(t.numel())
    tags = payload.get("text_token_tags")
    if torch.is_tensor(tags):
        total += int(tags.numel())
    return total


def _make_h3_payload_cond(payload):
    base = comfy.conds.CONDConstant
    if isinstance(base, type) and hasattr(base, "size"):
        cls = _H3_PAYLOAD_COND_CACHE.get(base)
        if cls is None:
            class _H3PayloadCond(base):
                def __init__(self, cond):
                    super().__init__(cond)
                    self._cached_vision_ranges = None

                def _copy_with(self, cond):
                    copied = self.__class__(cond)
                    if (
                        isinstance(self.cond, dict)
                        and isinstance(cond, dict)
                        and cond.get("text_token_tags") is self.cond.get("text_token_tags")
                    ):
                        copied._cached_vision_ranges = self._cached_vision_ranges
                    return copied

                def _vision_ranges(self):
                    cached = self._cached_vision_ranges
                    if cached is not None:
                        return cached
                    p = self.cond if isinstance(self.cond, dict) else None
                    tags = p.get("text_token_tags") if isinstance(p, dict) else None
                    vr = tuple((int(s), int(n)) for s, n in qf_cond_select.token_tags_to_vision_ranges(tags))
                    self._cached_vision_ranges = vr
                    return vr

                def size(self):
                    n = _h3_payload_numel(self.cond)
                    return [n] if n > 1 else [1]

                @staticmethod
                def _values_equal(t0, t1, *, allow_non_tensor=False):
                    if t0 is t1:
                        return True
                    is_ten0, is_ten1 = torch.is_tensor(t0), torch.is_tensor(t1)
                    if is_ten0 != is_ten1:
                        return False
                    if not is_ten0:
                        return bool(t0 == t1) if allow_non_tensor else False
                    if tuple(t0.shape) != tuple(t1.shape) or t0.dtype != t1.dtype:
                        return False
                    return bool(
                        torch.equal(t0, t1)
                        if t0.device == t1.device
                        else torch.equal(t0.detach().to(device="cpu"), t1.detach().to(device="cpu"))
                    )

                def can_concat(self, other):
                    if not isinstance(other, _H3PayloadCond):
                        return False
                    p0 = self.cond if isinstance(self.cond, dict) else None
                    p1 = getattr(other, "cond", None)
                    if not isinstance(p0, dict) or not isinstance(p1, dict):
                        return False
                    if _payload_sigs(p0) != _payload_sigs(p1):
                        return False
                    if (
                        p0.get("audio_cond_noise_aug") != p1.get("audio_cond_noise_aug")
                        or p0.get("video_cond_noise_aug") != p1.get("video_cond_noise_aug")
                        or bool(p0.get("freeze_clean_audio")) != bool(p1.get("freeze_clean_audio"))
                    ):
                        return False
                    for key in ("keyframes", "refs"):
                        l0 = p0.get(key) or ()
                        l1 = p1.get(key) or ()
                        if len(l0) != len(l1):
                            return False
                        for e0, e1 in zip(l0, l1, strict=True):
                            if not (isinstance(e0, dict) and isinstance(e1, dict)):
                                return False
                            for tkey in ("latent", "audio_latent"):
                                if not self._values_equal(e0.get(tkey), e1.get(tkey)):
                                    return False
                    if self._vision_ranges() != other._vision_ranges():
                        return False
                    return True

                def concat(self, others):
                    return self.cond
            cls = _H3PayloadCond
            _H3_PAYLOAD_COND_CACHE[base] = cls
        return cls(payload)
    return base(payload)


def _h3_nodes():
    try:
        from comfy_extras import nodes_minimax_h3
    except ImportError as exc:
        raise RuntimeError(
            "qf_native H3: ComfyUI's comfy_extras.nodes_minimax_h3 is missing - update ComfyUI") from exc
    return nodes_minimax_h3


def _h3_frames_from_latent_t(latent_t):
    n = _h3_nodes()
    lt = int(latent_t)
    fc = n.align_frame_count(1)
    while n.video_latent_t(fc) < lt:
        fc = n.align_frame_count(fc + 1)
    if n.video_latent_t(fc) != lt:
        raise RuntimeError(
            f"qf_native H3: no frame count on ComfyUI's H3 grid has a video latent of length {lt}")
    return fc


def matches(pipeline_class, transformer_class=""):
    return (str(pipeline_class) in ("MiniMaxH3ModularPipeline", "MiniMaxH3Pipeline")
            or str(transformer_class) == "MiniMaxH3Transformer3DModel")


@qfe.console_safe_methods
class QFH3Model(qfmp.QFAVSessionModel, comfy.model_base.MiniMaxH3):
    """MiniMax-H3 joint-AV model wrapper driving qf_xfm_session_begin + qf_xfm_step_av."""

    _TAG = "H3"
    _SUPPORTS_COND_SELECT = True
    _SUPPORTS_AUDIO_COND_SELECT = True
    _COND_SELECT_VIDEO_SCHEDULE = True
    _NO_COND_HINT = "wire the H3 CLIP prompt."
    _ENGINE_HAS_DEFAULT_REFINE = True
    _SESSION_DIALS = QFSessionModelMixin._SESSION_DIALS + ("_audio_enhance",)
    _ENGINE_IGNORED_COND_KEYS = (
        "denoise_mask", "concat_mask", "noise_concat",
        "concat_latent_image", "cross_attn_controlnet",
    )

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._frozen_av_template = None
        self._frozen_av_has_audio = False
        self._frozen_av_visual_sig = None
        self._frozen_av_full_sig = None
        self._run_audio_cond_noise_aug = None
        self._run_video_cond_noise_aug = None
        self._run_seen_audio_split = False
        self._session_audio_ref_gating = False
        self._kf_keep = []

    def extra_conds_shapes(self, **kwargs):
        out = super().extra_conds_shapes(**kwargs)
        kf = kwargs.get("minimax_keyframes")
        if isinstance(kf, (list, tuple)):
            for idx, entry in enumerate(kf):
                if not isinstance(entry, dict):
                    continue
                lat = entry.get("latent")
                if torch.is_tensor(lat):
                    out[f"minimax_keyframe_{idx}"] = tuple(int(d) for d in lat.shape)
                alat = entry.get("audio_latent")
                if torch.is_tensor(alat):
                    out[f"minimax_keyframe_{idx}_audio"] = tuple(int(d) for d in alat.shape)
        refs = kwargs.get("minimax_refs")
        if isinstance(refs, (list, tuple)):
            for idx, entry in enumerate(refs):
                if not isinstance(entry, dict):
                    continue
                lat = entry.get("latent")
                if torch.is_tensor(lat):
                    out[f"minimax_ref_{idx}_latent"] = tuple(int(d) for d in lat.shape)
                alat = entry.get("audio_latent")
                if torch.is_tensor(alat):
                    out[f"minimax_ref_{idx}_audio"] = tuple(int(d) for d in alat.shape)
        tags = kwargs.get("minimax_token_tags")
        if torch.is_tensor(tags):
            out["minimax_token_tags"] = tuple(int(d) for d in tags.shape)
        return out

    def __init__(self, model_config, engine, device=None):
        super().__init__(model_config, device=device)
        self._init_session_state(engine)
        self._num_frames = 0
        self._fps = float(_h3_nodes().FPS)
        self._audio_enhance = False
        self._out_video = None
        self._out_audio = None

    def set_audio_enhance(self, on):
        """Positional-compat switch only: warns once when True and NEVER forwarded to PC Engine."""
        global _AUDIO_ENHANCE_DEPRECATION_WARNED
        self._audio_enhance = bool(on)
        if self._audio_enhance and not _AUDIO_ENHANCE_DEPRECATION_WARNED:
            _AUDIO_ENHANCE_DEPRECATION_WARNED = True
            _log.warning(
                "[qf_native] H3: audio_enhance is deprecated in QuantFunc PC Engine and ignored "
                "(kept only for workflow compatibility).")

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard("H3", noise=kwargs.get("noise"))
        try:
            payload = {}
            kf = kwargs.get("minimax_keyframes")
            if kf is not None:
                for e in kf:
                    lat = e.get("latent")
                    if lat is None or getattr(lat, "ndim", 0) != 5:
                        raise RuntimeError(
                            f"qf_native H3: minimax_keyframes entry lacks a 5-D latent "
                            f"(got {type(lat).__name__}{getattr(lat, 'shape', '')})")
                payload["keyframes"] = kf
            refs = kwargs.get("minimax_refs")
            if refs is not None:
                for r in refs:
                    kind = r.get("kind")
                    if kind in ("image", "video", "video_audio"):
                        lat = r.get("latent")
                        if lat is None or getattr(lat, "ndim", 0) != 5:
                            raise RuntimeError(
                                f"qf_native H3: minimax_refs {kind} entry lacks a 5-D latent "
                                f"(got {type(lat).__name__}{getattr(lat, 'shape', '')})")
                        if kind == "image" and int(lat.shape[2]) != 1:
                            raise RuntimeError(
                                f"qf_native H3: minimax_refs image entry must be single-frame (got T={int(lat.shape[2])})")
                        if kind in ("video", "video_audio") and int(lat.shape[2]) < 1:
                            raise RuntimeError("qf_native H3: minimax_refs video entry has no frames")
                    if kind in ("audio", "video_audio"):
                        alat = r.get("audio_latent")
                        if alat is None or getattr(alat, "ndim", 0) != 4:
                            raise RuntimeError(f"qf_native H3: minimax_refs {kind} entry lacks a 4-D audio latent")
                    if kind not in ("image", "audio", "video", "video_audio"):
                        raise RuntimeError(f"qf_native H3: unknown minimax_refs kind '{kind}'")
                payload["refs"] = refs
            tags = kwargs.get("minimax_token_tags")
            if tags is not None:
                payload["text_token_tags"] = tags
            raw_aug = kwargs.get("minimax_audio_cond_noise_aug")
            if raw_aug is not None:
                aug = _validate_audio_cond_noise_aug(raw_aug)
                prev_aug = getattr(self, "_run_audio_cond_noise_aug", None)
                if prev_aug is not None and prev_aug != aug:
                    raise RuntimeError(
                        f"qf_native H3: minimax_audio_cond_noise_aug differs across cond branches "
                        f"({prev_aug!r} vs {aug!r}) - audio_cond_noise_aug binds session-wide.")
                self._run_audio_cond_noise_aug = aug
                payload["audio_cond_noise_aug"] = aug
            raw_vis_aug = kwargs.get("minimax_visual_cond_noise_aug")
            if raw_vis_aug is not None:
                vis_aug = _validate_cond_noise_aug(raw_vis_aug, "minimax_visual_cond_noise_aug")
                prev_vis_aug = getattr(self, "_run_video_cond_noise_aug", None)
                if prev_vis_aug is not None and prev_vis_aug != vis_aug:
                    raise RuntimeError(
                        f"qf_native H3: minimax_visual_cond_noise_aug differs across cond branches "
                        f"({prev_vis_aug!r} vs {vis_aug!r}) - video_cond_noise_aug binds session-wide.")
                self._run_video_cond_noise_aug = vis_aug
                payload["video_cond_noise_aug"] = vis_aug
            self._reject_ignored_conds(kwargs, "H3")
            has_aud = _payload_has_audio_refs(payload)
            vis_sig, full_sig = _payload_sigs(payload)
            prev_vis_sig = getattr(self, "_frozen_av_visual_sig", None)
            if prev_vis_sig is None:
                self._frozen_av_template = payload
                self._frozen_av_has_audio = has_aud
                self._frozen_av_visual_sig = vis_sig
                self._frozen_av_full_sig = full_sig
            else:
                if vis_sig != prev_vis_sig:
                    raise RuntimeError(
                        "qf_native H3: cond branches carry mismatched visual av_conds - "
                        "av_conds bind session-wide.")
                if has_aud:
                    if not getattr(self, "_frozen_av_has_audio", False):
                        self._frozen_av_template = payload
                        self._frozen_av_has_audio = True
                        self._frozen_av_full_sig = full_sig
                        self._run_seen_audio_split = True
                    elif full_sig != getattr(self, "_frozen_av_full_sig", None):
                        raise RuntimeError(
                            "qf_native H3: cond branches carry mismatched audio av_conds - "
                            "av_conds bind session-wide.")
                elif getattr(self, "_frozen_av_has_audio", False):
                    self._run_seen_audio_split = True
            out = {}
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                out.update(self._make_cfg_crossattn_cond(cross_attn))
                c_len = int(cross_attn.shape[1])
                self._max_ctx_seq = max(self._max_ctx_seq, c_len)
                prev_min = getattr(self, "_min_ctx_seq", None)
                self._min_ctx_seq = c_len if prev_min is None else min(prev_min, c_len)
            if payload:
                out["minimax_payload"] = _make_h3_payload_cond(payload)
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def scale_latent_inpaint(self, *args, **kwargs):
        raise RuntimeError(
            "qf_native H3: a denoise/inpaint mask (SetLatentNoiseMask) is wired, but the QuantFunc H3 "
            "native session does not support masked inpainting. Remove the mask node.")

    def _derive_geometry(self, x_video, transformer_options):
        self._num_frames = _h3_frames_from_latent_t(int(x_video.shape[2]))
        self._stage_schedule(transformer_options, "H3")

    def _engine_supports_track6_av(self):
        lib = getattr(getattr(self, "_qf", None), "lib", None)
        return callable(getattr(lib, "qf_set_host_oom_reclaim_cb", None))

    def _begin(self, x_video, x_audio, vemb, av_payload=None):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(vemb.shape[1]))
        audio_dims = [int(d) for d in x_audio.shape]
        ms = self.model_sampling
        if not hasattr(ms, "shift") or not hasattr(ms, "audio_shift"):
            raise RuntimeError(
                f"qf_native H3: model_sampling is {type(ms).__name__} without audio_shift; "
                f"use ModelSamplingMiniMaxH3 or keep checkpoint defaults.")
        audio_shift = ms.shift if ms.audio_shift is None else ms.audio_shift
        if not all(isinstance(v, (int, float)) and v > 0 for v in (ms.shift, audio_shift)):
            raise RuntimeError(
                f"qf_native H3: shift={ms.shift!r}, audio_shift={ms.audio_shift!r} must both be positive.")
        supports_track6 = self._engine_supports_track6_av()
        frozen = getattr(self, "_frozen_av_template", None)
        pl = frozen if frozen is not None else (av_payload or {})
        raw_aug = getattr(self, "_run_audio_cond_noise_aug", None)
        if raw_aug is None:
            raw_aug = pl.get("audio_cond_noise_aug")
        if raw_aug is None and isinstance(av_payload, dict):
            raw_aug = av_payload.get("audio_cond_noise_aug")
        aug = _validate_audio_cond_noise_aug(raw_aug) if raw_aug is not None else None
        raw_vis_aug = getattr(self, "_run_video_cond_noise_aug", None)
        if raw_vis_aug is None:
            raw_vis_aug = pl.get("video_cond_noise_aug")
        if raw_vis_aug is None and isinstance(av_payload, dict):
            raw_vis_aug = av_payload.get("video_cond_noise_aug")
        vis_aug = (
            _validate_cond_noise_aug(raw_vis_aug, "minimax_visual_cond_noise_aug")
            if raw_vis_aug is not None else None
        )
        raw_freeze_audio = pl.get("freeze_clean_audio")
        if raw_freeze_audio is None and isinstance(av_payload, dict):
            raw_freeze_audio = av_payload.get("freeze_clean_audio")
        if aug is not None and aug != 1.0 and not supports_track6:
            raise RuntimeError(
                f"qf_native H3: minimax_audio_cond_noise_aug={aug!r} (!= 1.0) is not supported by this "
                f"engine version; update QuantFunc PC Engine.")
        if getattr(self, "_run_seen_audio_split", False) and not supports_track6:
            raise RuntimeError(
                "qf_native H3: cond branches differ in audio references, which requires an updated "
                "QuantFunc PC Engine with audio_ref_step_gating - av_conds bind session-wide.")
        opts = {
            **self.residency_opts(),
            "audio_dims": audio_dims,
            "av_sigma_shift_video": float(ms.shift),
            "av_sigma_shift_audio": float(audio_shift),
            "num_frames": self._num_frames,
            "fps": float(self._fps),
        }
        if supports_track6:
            opts["audio_ref_step_gating"] = True
        if aug is not None and aug != 1.0:
            opts["audio_cond_noise_aug"] = aug
        if vis_aug is not None and vis_aug != 1.0:
            opts["video_cond_noise_aug"] = vis_aug
        if bool(raw_freeze_audio):
            opts["freeze_clean_audio"] = True
        self._session_audio_ref_gating = bool(supports_track6)
        self._bound_av_has_audio = _payload_has_audio_refs(pl)
        self._bound_av_visual_sig, self._bound_av_full_sig = _payload_sigs(pl)
        self._kf_keep = []
        try:
            conds = []
            visual_orig_latents = []
            audio_orig_latents = []
            self._bound_av_counts = (len(pl.get("keyframes") or []), len(pl.get("refs") or []))
            for e in (pl.get("keyframes") or []):
                lat = e["latent"]
                visual_orig_latents.append(lat)
                if not lat.is_cuda:
                    lat = lat.to(x_video.device)
                lat = lat.contiguous()
                self._kf_keep.append(lat)
                fidx = int(e.get("resolved_frame_index", 0))
                conds.append({
                    "kind": "keyframe",
                    "frame_index": 0 if fidx == 0 else -1,
                    "latent_ptr": hex(lat.data_ptr()),
                    "latent_dims": [int(d) for d in lat.shape],
                    "latent_dtype": int(_qf_dtype(lat.dtype)),
                })
            for r in (pl.get("refs") or []):
                c = {"kind": r["kind"]}
                if r.get("latent") is not None:
                    lat = r["latent"]
                    if r.get("kind") != "audio":
                        visual_orig_latents.append(lat)
                    if not lat.is_cuda:
                        lat = lat.to(x_video.device)
                    lat = lat.contiguous()
                    self._kf_keep.append(lat)
                    c["latent_ptr"] = hex(lat.data_ptr())
                    c["latent_dims"] = [int(d) for d in lat.shape]
                    c["latent_dtype"] = int(_qf_dtype(lat.dtype))
                if r.get("audio_latent") is not None:
                    alat = r["audio_latent"]
                    if r.get("kind") in ("audio", "video_audio"):
                        audio_orig_latents.append(alat)
                    if not alat.is_cuda:
                        alat = alat.to(x_video.device)
                    alat = alat.contiguous()
                    self._kf_keep.append(alat)
                    c["audio_latent_ptr"] = hex(alat.data_ptr())
                    c["audio_latent_dims"] = [int(d) for d in alat.shape]
                    c["audio_latent_dtype"] = int(_qf_dtype(alat.dtype))
                conds.append(c)
            if conds:
                opts["av_conds"] = conds
            tags = pl.get("text_token_tags")
            if tags is None and isinstance(av_payload, dict):
                tags = av_payload.get("text_token_tags")
            ranges = qf_cond_select.token_tags_to_vision_ranges(tags)
            if ranges:
                opts["text_vision_row_ranges"] = ranges
            qf_cond_select.apply_h3_av_cond_select(
                opts,
                attachment=self._effective_cond_select_options(),
                conds=conds,
                patch_hw=(_H3_PATCH[1], _H3_PATCH[2]),
                temporal_grid=qf_cond_select.MINIMAX_H3_TEMPORAL_GRID,
                text_token_tags=tags,
                min_ctx_seq=getattr(self, "_min_ctx_seq", None),
                max_ctx_seq=max_seq,
                warn_mismatch_fn=lambda mn, mx: _log.warning(
                    "[qf_native] H3: skipping text_keep_plan because positive and negative prompt "
                    "lengths differ (%s != %s).", mn, mx,
                ),
                visual_orig_latents=visual_orig_latents,
                audio_orig_latents=audio_orig_latents,
                engine_supports_audio=qfe.engine_supports_audio_cond_select(self._qf.lib),
            )
            session = self._open_native_session(
                "H3",
                (int(vemb.shape[0]), max_seq, int(vemb.shape[2])),
                _qf_dtype(vemb.dtype),
                int(x_video.shape[-1]) * scale,
                int(x_video.shape[-2]) * scale,
                opts,
                latent_dims=tuple(int(d) for d in x_video.shape),
            )
        finally:
            self._kf_keep = []
        qfe.info(f"[qf_native] H3 SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
                 f"cond={tuple(vemb.shape)} audio_dims={audio_dims} frames={self._num_frames}", flush=True)

    def _av_unpack_and_validate(self, x, c_crossattn, transformer_options):
        nested, x_video, x_audio = self._unpack_av_latent(x)
        dev = x_video.device
        batch = int(x_video.shape[0])
        cou = transformer_options.get("cond_or_uncond") if isinstance(transformer_options, dict) else None
        if batch > 1 and (cou is None or len(cou) != batch):
            raise RuntimeError(
                f"qf_native H3: engine forward is B==1 per cond group (got batch={batch}, cou={cou})")
        vemb = c_crossattn.to(dev, dtype=torch.bfloat16).contiguous()
        meta = qfmp._AVPackedMeta(nested, x, x_video, x_audio, 1)
        return x_video, x_audio, vemb, meta

    def _av_prepare_session(self, x_video, x_audio, vemb, transformer_options, kwargs, opening, sig_vals=None):
        geom = (tuple(int(d) for d in x_video.shape[1:]), tuple(int(d) for d in x_audio.shape[1:]))
        if opening or geom != getattr(self, "_qf_av_geom", None):
            self._derive_geometry(x_video, transformer_options)
            if not opening:
                self._qf_av_geom = geom
        self._step0_b2_pre_parsed = None
        self._step0_b2_refused = False
        if opening:
            qfmp.refuse_all_zero_initial_latent(x_video, "H3")
            self._capture_cond_select_options(transformer_options)
            prep_fn = getattr(self, "_prepare_step0_b2_cfg_pair", None)
            if callable(prep_fn) and not getattr(self, "_run_seen_audio_split", False):
                self._step0_b2_pre_parsed, self._step0_b2_refused = prep_fn(
                    int(x_video.shape[0]),
                    vemb,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    symmetric=(
                        int(vemb.shape[0]) == int(x_video.shape[0])
                        and not getattr(self, "_run_seen_audio_split", False)
                    ),
                    trim_by_mask=True,
                    reset_existing=True,
                )
            self._begin(
                x_video[0:1].contiguous(),
                x_audio[0:1].contiguous(),
                self._slice_ctx_row(vemb, 0, kwargs),
                av_payload=kwargs.get("minimax_payload"),
            )
            self._qf_av_geom = geom
            self._qf_needs_begin = False
        pl_now = kwargs.get("minimax_payload") or {}
        now_has_aud = _payload_has_audio_refs(pl_now)
        now_vis_sig, now_full_sig = _payload_sigs(pl_now)
        bound_vis_sig = getattr(self, "_bound_av_visual_sig", None)
        bound_has_aud = getattr(self, "_bound_av_has_audio", False)
        bound_full_sig = getattr(self, "_bound_av_full_sig", None)
        if bound_vis_sig is not None and now_vis_sig != bound_vis_sig:
            now_counts = (len(pl_now.get("keyframes") or []), len(pl_now.get("refs") or []))
            raise RuntimeError(
                f"qf_native H3: cond group carries (keyframes, refs)={now_counts} with mismatched visual "
                f"av_conds vs session bound {getattr(self, '_bound_av_counts', None)} - av_conds bind session-wide.")
        if now_has_aud:
            if not bound_has_aud or (bound_full_sig is not None and now_full_sig != bound_full_sig):
                now_counts = (len(pl_now.get("keyframes") or []), len(pl_now.get("refs") or []))
                raise RuntimeError(
                    f"qf_native H3: cond group carries (keyframes, refs)={now_counts} with mismatched audio "
                    f"av_conds vs session bound {getattr(self, '_bound_av_counts', None)} - av_conds bind session-wide.")
        elif bound_has_aud and not getattr(self, "_session_audio_ref_gating", False):
            now_counts = (len(pl_now.get("keyframes") or []), len(pl_now.get("refs") or []))
            raise RuntimeError(
                f"qf_native H3: cond group carries (keyframes, refs)={now_counts} without audio refs while "
                f"session bound {getattr(self, '_bound_av_counts', None)} without audio_ref_step_gating - "
                f"av_conds bind session-wide.")

    def _av_step_tensors(self, x_video, x_audio, vemb, meta, sigma, sig_all, transformer_options, kwargs, step_index,
                         sig_vals=None):
        dev = x_video.device
        batch = int(x_video.shape[0])
        _, cv, tv, hv, wv = (int(d) for d in x_video.shape)
        _, ca, ka, ta = (int(d) for d in x_audio.shape)
        n_rows = ka * ta
        pt, ph, pw = _H3_PATCH
        tt, th, tw = tv // pt, hv // ph, wv // pw
        ntok = tt * th * tw
        pch = cv * pt * ph * pw
        self._out_video = self._ensure_scratch("_out_video", (1, ntok, pch), torch.float32, dev)
        self._out_audio = self._ensure_scratch("_out_audio", (1, n_rows, ca), torch.float32, dev)
        cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
        audio_scale = float(getattr(self.model_sampling, "audio_scale", 1.0))
        ref_active = (
            bool(_payload_has_audio_refs(kwargs.get("minimax_payload")))
            if getattr(self, "_session_audio_ref_gating", False)
            else False
        )
        if sig_vals is None:
            sig_vals = self._extract_sigma_values(sigma, sig_all)
        out_video = torch.empty_like(x_video)
        out_audio = torch.empty_like(x_audio)
        min_ctx_seq = getattr(self, "_min_ctx_seq", None)
        raw_lens = kwargs.get("_qf_cfg_ctx_lens")
        lens_sym = raw_lens is None or (
            isinstance(raw_lens, (tuple, list))
            and len(raw_lens) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in raw_lens)
            and raw_lens[0] == raw_lens[1]
        )
        ctx_len_sym = (min_ctx_seq is None or int(min_ctx_seq) == int(vemb.shape[1])) and lens_sym
        am = transformer_options.get("attention_mask") if isinstance(transformer_options, dict) else None
        if am is None:
            am = kwargs.get("attention_mask")
        am_sym = not (
            torch.is_tensor(am) and am.ndim >= 1 and int(am.shape[0]) == batch and batch == 2
            and not bool(torch.equal(am[0], am[1]))
        )
        eng_pairs_fn = getattr(self, "_engine_supports_cfg_context_pairs", None)
        supports_pairs = bool(callable(eng_pairs_fn) and eng_pairs_fn())
        can_b2 = getattr(self, "_can_cfg_parallel_b2", lambda *_a, **_kw: False)(
            batch,
            sig_vals,
            symmetric=(
                int(vemb.shape[0]) == batch
                and not getattr(self, "_run_seen_audio_split", False)
                and (supports_pairs or (ctx_len_sym and am_sym))
            ),
            transformer_options=transformer_options,
        )
        step0_pre = getattr(self, "_step0_b2_pre_parsed", None)
        step0_refused = bool(getattr(self, "_step0_b2_refused", False))
        self._step0_b2_pre_parsed = None
        self._step0_b2_refused = False
        if can_b2 and not step0_refused:
            pair_res = self._prepare_av_cfg_parallel_step(
                vemb,
                transformer_options,
                kwargs,
                cuuids,
                supports_pairs=supports_pairs,
                reopen_begin_fn=lambda: self._begin(
                    x_video[0:1].contiguous(),
                    x_audio[0:1].contiguous(),
                    self._slice_ctx_row(vemb, 0, kwargs),
                    av_payload=kwargs.get("minimax_payload"),
                ),
                pre_parsed=step0_pre,
            )
            if pair_res is not None:
                vi, ctx_key = pair_res
                self._out_video = self._ensure_scratch("_out_video", (2, ntok, pch), torch.float32, dev)
                self._out_audio = self._ensure_scratch("_out_audio", (2, n_rows, ca), torch.float32, dev)
                vid_tok = torch.cat(
                    [patchify_video(x_video[i:i + 1]).to(torch.float32).reshape(1, ntok, pch) for i in range(2)],
                    dim=0,
                ).contiguous()
                xi_audio = torch.stack(
                    [pack_audio(x_audio[i:i + 1].float()) for i in range(2)],
                    dim=0,
                ).contiguous()
                self._execute_av_group_step(
                    vid_in=vid_tok, vid_dims=(2, ntok, pch), vid_out=self._out_video,
                    aud_in=xi_audio, aud_dims=(2, n_rows, ca), aud_out=self._out_audio,
                    vi=vi, sig_i=sig_vals[0], step_index=step_index, ctx_key=ctx_key,
                    audio_scale=audio_scale, ref_active=ref_active, group_i=0,
                )
                for i in range(2):
                    out_video[i:i + 1] = unpatchify_video(
                        self._out_video[i].reshape(ntok, pch), tt, th, tw, cv, patch_size=_H3_PATCH).to(out_video.dtype)
                    out_audio[i:i + 1] = unpack_audio(self._out_audio[i], ch=ka).to(out_audio.dtype)
                return out_video, out_audio
        chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
        for i in range(batch):
            vid_tok = patchify_video(x_video[i:i + 1]).to(torch.float32).contiguous().reshape(1, ntok, pch)
            xi_audio = pack_audio(x_audio[i:i + 1].float()).unsqueeze(0).contiguous()
            vi = self._slice_ctx_row(vemb, i, kwargs)
            sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
            cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
            ctx_key = self._ctx_key_assigner.key(cuid)
            self._execute_av_group_step(
                vid_in=vid_tok, vid_dims=(1, ntok, pch), vid_out=self._out_video,
                aud_in=xi_audio, aud_dims=(1, n_rows, ca), aud_out=self._out_audio,
                vi=vi, sig_i=sig_i, step_index=step_index, ctx_key=ctx_key,
                audio_scale=audio_scale, ref_active=ref_active, group_i=i,
            )
            out_video[i:i + 1] = unpatchify_video(
                self._out_video.reshape(ntok, pch), tt, th, tw, cv, patch_size=_H3_PATCH).to(out_video.dtype)
            out_audio[i:i + 1] = unpack_audio(self._out_audio[0], ch=ka).to(out_audio.dtype)
        return out_video, out_audio


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        config_path = os.path.join(bundle_dir, "transformer", "config.json") if bundle_dir else ""
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native minimax-h3: transformer config missing: {config_path}")
        return qfmp.family_build(
            deps, transformer1_path,
            {"model_arch": "minimax_h3", "config_path": config_path},
            comfy.supported_models.MiniMaxH3,
            {"image_model": "minimax_h3", "disable_unet_model_creation": True},
            QFH3Model,
            f"[qf_native] loaded QuantFuncH3Loader package={os.path.basename(transformer1_path)} (create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
