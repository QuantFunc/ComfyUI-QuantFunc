"""L4 QuantFuncConditionSelect ComfyUI workflow node (decoupled from L1 cond_select)."""
from __future__ import annotations

from typing import Any

from ..cond_select import config as _cfg

class QuantFuncConditionSelect:
    """Configure reference-condition selection for supported multi-reference QuantFunc models."""

    @classmethod
    def INPUT_TYPES(cls):
        audio_mod = _cfg._audio_mod()
        optional: dict[str, Any] = {
            "provider": (
                list(_cfg.VALID_PROVIDERS),
                {
                    "default": "native_mb",
                    "tooltip": "Source used to choose kept reference entries: native_mb analyzes pixels and audio; custom_mask uses explicit MASK inputs.",
                },
            ),
            "reference_pixels": (
                "IMAGE",
                {
                    "tooltip": "Pixel frames of the reference image or video used to score salience.",
                },
            ),
            "custom_keep_mask": (
                "MASK",
                {
                    "tooltip": "Explicit binary keep mask choosing which reference regions to keep.",
                },
            ),
            "reference_audio": (
                "AUDIO",
                {
                    "tooltip": "Reference audio waveform used to score active speech and sound segments on MiniMax-H3.",
                },
            ),
            "custom_audio_keep_mask": (
                "MASK",
                {
                    "tooltip": "Explicit 1-D audio keep mask choosing which reference audio frames to keep on MiniMax-H3.",
                },
            ),
        }
        for slot_idx in range(2, _cfg.MAX_REF_SLOTS + 1):
            optional[f"reference_pixels_{slot_idx}"] = (
                "IMAGE",
                {
                    "tooltip": f"Optional reference image or video #{slot_idx} when multiple visual conditions are wired.",
                },
            )
        for slot_idx in range(2, _cfg.MAX_REF_SLOTS + 1):
            optional[f"custom_keep_mask_{slot_idx}"] = (
                "MASK",
                {
                    "tooltip": f"Optional explicit binary keep mask #{slot_idx} for multi-reference conditions.",
                },
            )
        for slot_idx in range(2, _cfg.MAX_REF_SLOTS + 1):
            optional[f"reference_audio_{slot_idx}"] = (
                "AUDIO",
                {
                    "tooltip": f"Optional reference audio #{slot_idx} when multiple audio conditions are wired on MiniMax-H3.",
                },
            )
        for slot_idx in range(2, _cfg.MAX_REF_SLOTS + 1):
            optional[f"custom_audio_keep_mask_{slot_idx}"] = (
                "MASK",
                {
                    "tooltip": f"Optional explicit audio keep mask #{slot_idx} for multi-reference audio conditions on MiniMax-H3.",
                },
            )
        optional["audio_mode"] = (
            list(_cfg.VALID_MODES),
            {
                "default": audio_mod.DEFAULT_AUDIO_MODE,
                "tooltip": "Audio frame selection strategy: threshold, priority (conservative cap), or hybrid.",
            },
        )
        optional["audio_residual_threshold"] = (
            "FLOAT",
            {
                "default": audio_mod.DEFAULT_AUDIO_TAU_R,
                "min": audio_mod.AUDIO_TAU_R_MIN,
                "max": audio_mod.AUDIO_TAU_R_MAX,
                "step": 0.05,
                "tooltip": "Spectral change threshold above which reference audio frames are preserved.",
            },
        )
        optional["audio_max_drop_ratio"] = (
            "FLOAT",
            {
                "default": audio_mod.DEFAULT_AUDIO_MAX_DROP_RATIO,
                "min": 0.0,
                "max": audio_mod.MAX_AUDIO_DROP_RATIO,
                "step": 0.01,
                "tooltip": "Conservative upper cap on dropped reference audio frames (default 0.35 preserves at least 65%).",
            },
        )
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable or disable reference condition selection on this model branch.",
                    },
                ),
                "mode": (
                    list(_cfg.VALID_MODES),
                    {
                        "default": "threshold",
                        "tooltip": "Selection strategy: threshold, priority (target fraction), or hybrid.",
                    },
                ),
                "target_drop_ratio": (
                    "FLOAT",
                    {
                        "default": _cfg.DEFAULT_DROP_RATIO,
                        "min": 0.0,
                        "max": _cfg.UI_MAX_DROP_RATIO,
                        "step": 0.01,
                        "tooltip": "Target fraction of reference entries to drop in priority or hybrid mode.",
                    },
                ),
                "residual_threshold": (
                    "FLOAT",
                    {
                        "default": _cfg.DEFAULT_IMAGE_TAU_R,
                        "min": _cfg.TAU_R_MIN,
                        "max": _cfg.TAU_R_MAX,
                        "step": 0.05,
                        "tooltip": "Spatial detail threshold above which reference regions are preserved.",
                    },
                ),
                "motion_threshold": (
                    "FLOAT",
                    {
                        "default": _cfg.DEFAULT_TAU_M,
                        "min": _cfg.TAU_M_MIN,
                        "max": _cfg.TAU_M_MAX,
                        "step": 0.1,
                        "tooltip": "Motion threshold above which moving reference video regions are preserved.",
                    },
                ),
                "schedule": (
                    list(_cfg.VALID_SCHEDULES),
                    {
                        "default": "static",
                        "tooltip": "Static keeps one reference selection across the run; the adaptive mode restores full references near the end.",
                    },
                ),
                "dense_tail_steps": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": _cfg.UI_MAX_DENSE_TAIL_STEPS,
                        "step": 1,
                        "tooltip": "Number of final passes that use full references under the adaptive schedule.",
                    },
                ),
                "select_vlm_vision": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Also filter low-salience prompt vision entries when the prompt carries vision spans.",
                    },
                ),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "QuantFunc/Acceleration"
    DESCRIPTION = (
        "Selects high-salience reference condition entries before generation on MiniMax-H3, "
        "MiniMax-H3-Image, LTX-2.5, Qwen-Image-2.1, MOSS-Image, Qwen-Image, FLUX.2, FLUX.3, "
        "Ideogram 4.6 dev, Z-Image, and FIBO 2.0 models using reference pixels or an explicit mask."
    )

    def apply(
        self,
        model,
        enabled=True,
        mode="threshold",
        target_drop_ratio=_cfg.DEFAULT_DROP_RATIO,
        residual_threshold=_cfg.DEFAULT_IMAGE_TAU_R,
        motion_threshold=_cfg.DEFAULT_TAU_M,
        schedule="static",
        dense_tail_steps=0,
        select_vlm_vision=False,
        provider="native_mb",
        reference_pixels=None,
        custom_keep_mask=None,
        reference_audio=None,
        custom_audio_keep_mask=None,
        audio_mode="threshold",
        audio_residual_threshold=0.65,
        audio_max_drop_ratio=0.35,
        **kwargs,
    ):
        unknown_kwargs = sorted(k for k in kwargs if k not in _cfg._ALLOWED_EXTRA_SLOT_KWARGS)
        if unknown_kwargs:
            raise ValueError(
                f"QuantFuncConditionSelect: unexpected input slot(s) {unknown_kwargs!r} "
                f"(allowed extra slots: reference_pixels_2..{_cfg.MAX_REF_SLOTS}, custom_keep_mask_2..{_cfg.MAX_REF_SLOTS}, "
                f"reference_audio_2..{_cfg.MAX_REF_SLOTS}, custom_audio_keep_mask_2..{_cfg.MAX_REF_SLOTS})."
            )
        inner = getattr(model, "model", None)
        tag = getattr(inner, "_TAG", type(inner).__name__ if inner is not None else type(model).__name__)
        if inner is None or not getattr(inner, "_SUPPORTS_COND_SELECT", False):
            raise RuntimeError(
                f"QuantFuncConditionSelect: model '{tag}' does not support reference condition selection "
                "(supported: MiniMax-H3, MiniMax-H3-Image, LTX-2.5, Qwen-Image-2.1, MOSS-Image, Qwen-Image, "
                "FLUX.2, FLUX.3, Ideogram 4.6 dev, Z-Image, FIBO 2.0)."
            )
        if not isinstance(enabled, bool):
            raise ValueError(f"QuantFuncConditionSelect: enabled must be a boolean, got {enabled!r}")
        px_list = [
            p for p in (reference_pixels, *(kwargs.get(name) for name in _cfg._REF_PIXEL_SLOT_NAMES[1:]))
            if p is not None
        ]
        msk_list = [
            m for m in (custom_keep_mask, *(kwargs.get(name) for name in _cfg._CUSTOM_MASK_SLOT_NAMES[1:]))
            if m is not None
        ]
        aud_list = [
            a for a in (reference_audio, *(kwargs.get(name) for name in _cfg._REF_AUDIO_SLOT_NAMES[1:]))
            if a is not None
        ]
        amsk_list = [
            m for m in (custom_audio_keep_mask, *(kwargs.get(name) for name in _cfg._CUSTOM_AUDIO_MASK_SLOT_NAMES[1:]))
            if m is not None
        ]
        merged_px = None if not px_list else (px_list[0] if len(px_list) == 1 else px_list)
        merged_msk = None if not msk_list else (msk_list[0] if len(msk_list) == 1 else msk_list)
        merged_aud = None if not aud_list else (aud_list[0] if len(aud_list) == 1 else aud_list)
        merged_amsk = None if not amsk_list else (amsk_list[0] if len(amsk_list) == 1 else amsk_list)
        supports_audio = bool(getattr(inner, "_SUPPORTS_AUDIO_COND_SELECT", False))
        has_audio_inputs = (merged_aud is not None) or (merged_amsk is not None)
        if enabled and has_audio_inputs and not supports_audio:
            tag = getattr(inner, "_TAG", type(inner).__name__)
            raise RuntimeError(
                f"QuantFuncConditionSelect: model '{tag}' does not support audio reference condition selection "
                "(remove reference_audio / custom_audio_keep_mask inputs)."
            )
        if enabled and provider == "custom_mask" and merged_msk is None and merged_amsk is None:
            raise ValueError(
                "QuantFuncConditionSelect: provider='custom_mask' requires custom_keep_mask or custom_audio_keep_mask (MASK); "
                "latent fallback is not allowed."
            )

        audio_cfg = None
        if enabled and supports_audio and not (provider == "custom_mask" and merged_amsk is None):
            audio_mod = _cfg._audio_mod()
            audio_eff_drop = None if audio_mode == "threshold" else float(audio_max_drop_ratio)
            audio_cfg = audio_mod.AudioSelectConfig(
                enabled=True,
                mode=audio_mode,
                tau_r=float(audio_residual_threshold),
                max_drop_ratio=float(audio_max_drop_ratio),
                target_drop_ratio=audio_eff_drop,
            )

        eff_drop = None if mode == "threshold" else float(target_drop_ratio)
        eff_schedule = schedule
        eff_dense_tail = int(dense_tail_steps)
        if getattr(inner, "_HAS_EXACT_PREFIX_CACHE", False) and (eff_schedule != "static" or eff_dense_tail != 0):
            _cfg._log.warning(
                "QuantFuncConditionSelect: clamping schedule=(%r, %d) -> ('static', 0) on Exact Prefix Cache model %r",
                eff_schedule,
                eff_dense_tail,
                tag,
            )
            eff_schedule = "static"
            eff_dense_tail = 0
        cfg = _cfg.ConditionSelectConfig(
            enabled=enabled,
            provider=provider,
            mode=mode,
            tau_m=float(motion_threshold),
            tau_r=float(residual_threshold),
            image_tau_r=float(residual_threshold),
            target_drop_ratio=eff_drop,
            schedule_mode=eff_schedule,
            dense_tail_steps=eff_dense_tail,
            select_vlm_vision=bool(select_vlm_vision),
            audio=audio_cfg,
        )
        attachment = _cfg.CondSelectAttachment(
            config=cfg,
            reference_pixels=merged_px if enabled else None,
            custom_keep_mask=merged_msk if enabled else None,
            reference_audio=merged_aud if enabled else None,
            custom_audio_keep_mask=merged_amsk if enabled else None,
        )

        from ..model_patchers import _facade_ns as qfmp  # noqa: PLC0415

        rebuild = qfmp.rebuild_of(model)
        if rebuild is not None:
            rebuilt = rebuild(qfmp.lora_stack_of(model))
            cloned = rebuilt.adopt_comfy_state_from(model)
            cloned.model._cond_select_options = attachment
        else:
            cloned = model.clone()

        opts_copy = dict(getattr(cloned, "model_options", {}) or {})
        to_copy = dict(opts_copy.get("transformer_options") or {})
        to_copy["qf_cond_select"] = attachment
        opts_copy["transformer_options"] = to_copy
        cloned.model_options = opts_copy
        return (cloned,)
