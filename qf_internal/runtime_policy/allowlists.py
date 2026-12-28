"""Frozen v0.0.31 create_config (23-key) & session_options (50-key) allowlists and validators.

Byte-locked to v0.0.30 frozen ABI + v0.0.31 additive session options:
  - CREATE_CONFIG_ALLOWLIST (23 keys): + "weight_bit_mode" ("auto"|"w4"|"a4w3"|"a4w2")
  - SESSION_OPTIONS_ALLOWLIST (50 keys): + "ref_mask_flag", "step_cache_diff_beta"
"""
from __future__ import annotations

import math
from typing import Any

CREATE_CONFIG_ALLOWLIST = frozenset({
    "model_arch", "config_path", "connectors_path", "attention_backend",
    "offload_mode", "pinned_memory", "vram_budget_mb", "act_scale_g32",
    "glu_fuse", "server_url", "api_key", "cache_dir", "keep_host_backup",
    "parallel", "pssr_draft_path", "pssr_empty_context_path", "sharp_branches_path",
    "aux_weights_path", "prompt_weights_path", "upscale_factor", "lq_proj_mode",
    "license_path", "weight_bit_mode",
})

SESSION_OPTIONS_ALLOWLIST = frozenset({
    "attention_backend", "step_cache_thresh", "block_cache_thresh",
    "cat_keep_ratio", "cat_external_signal", "sparse", "num_frames", "fps",
    "audio_dims", "av_sigma_shift_video", "av_sigma_shift_audio",
    "av_unprocessed_ctx", "av_conds", "text_vision_row_ranges",
    "frame_t_scales", "audio_frame_t_scales", "stg_blocks",
    "disable_av_cross_attn", "audio_ref_step_gating", "audio_cond_noise_aug",
    "idle_timeout_ms", "sample_sigmas", "rope_options", "ref_latents_method",
    "context_attention_biases", "text_keep_plan", "step_ref_keep_masks",
    "cond_select_schedule", "guidance", "attn_head_chunks",
    "additional_t_cond", "release_on_last_step", "peer_policy",
    "sharp_strength", "freeze_clean_audio", "video_cond_noise_aug",
    "hyperflow_endpoint_mode", "vsr_lcsa", "vsr_tile_index",
    "parallel_rank_pin", "refine_step_pct", "refine_algo", "refine_step_anchor",
    "cfg_context_pairs",
    "refine_steps", "prefix_2x", "cuda_graph_mode", "allow_empty_ref_step",
    "ref_mask_flag", "step_cache_diff_beta",
})

V030_CREATE_CONFIG_KEYS = frozenset({"weight_bit_mode"})
V030_SESSION_KEYS = frozenset({"refine_steps", "prefix_2x", "cuda_graph_mode", "allow_empty_ref_step"})
V031_SESSION_KEYS = frozenset({"ref_mask_flag", "step_cache_diff_beta"})

VALID_WEIGHT_BIT_MODES = frozenset({"auto", "w4", "a4w3", "a4w2"})
VALID_PREFIX_2X_MODES = frozenset({"auto", "on", "off"})
VALID_CUDA_GRAPH_MODES = frozenset({"auto", "on", "off"})

DEFAULT_REFINE_ALGO = "int8convrot"
VALID_REFINE_ALGOS = frozenset((DEFAULT_REFINE_ALGO,))
VALID_REFINE_STEP_ANCHORS = frozenset(("auto", "first", "last", "ends"))
MAX_REFINE_STEPS = 64


def normalize_weight_bit_mode(value: Any) -> str:
    """Validate create_config['weight_bit_mode'] against frozen {'auto','w4','a4w3','a4w2'}."""
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise ValueError(
            f"CA_CFG_WBM: weight_bit_mode must be a string in {sorted(VALID_WEIGHT_BIT_MODES)}, got {value!r}"
        )
    norm = value.strip().lower()
    if norm not in VALID_WEIGHT_BIT_MODES:
        raise ValueError(
            f"CA_CFG_WBM: invalid weight_bit_mode {value!r}; expected one of {sorted(VALID_WEIGHT_BIT_MODES)}"
        )
    return norm


def normalize_prefix_2x(value: Any) -> str:
    """Normalize session option prefix_2x to frozen string enum {'auto','on','off'} (never bool('off'))."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, str):
        raise ValueError(
            f"CA_OPT_P2X: prefix_2x must be 'auto', 'on', 'off', or bool, got {value!r}"
        )
    norm = value.strip().lower()
    if norm not in VALID_PREFIX_2X_MODES:
        raise ValueError(
            f"CA_OPT_P2X: invalid prefix_2x {value!r}; expected one of {sorted(VALID_PREFIX_2X_MODES)}"
        )
    return norm


def normalize_cuda_graph_mode(value: Any) -> str:
    """Normalize session option cuda_graph_mode to frozen string enum {'auto','on','off'}."""
    if not isinstance(value, str):
        raise ValueError(
            f"CA_OPT_CGM: cuda_graph_mode must be a string in {sorted(VALID_CUDA_GRAPH_MODES)}, got {value!r}"
        )
    norm = value.strip().lower()
    if norm not in VALID_CUDA_GRAPH_MODES:
        raise ValueError(
            f"CA_OPT_CGM: invalid cuda_graph_mode {value!r}; expected one of {sorted(VALID_CUDA_GRAPH_MODES)}"
        )
    return norm


def normalize_allow_empty_ref_step(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"CA_OPT_AERS: allow_empty_ref_step must be a boolean, got {value!r}"
        )
    return value


def normalize_ref_mask_flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"CA_OPT_RMF_T: ref_mask_flag must be a boolean, got {value!r}"
        )
    return value


def normalize_step_cache_diff_beta(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"CA_OPT_SCB: step_cache_diff_beta must be a finite number in [0.0, 1.0], got {value!r}"
        )
    fp = float(value)
    if not math.isfinite(fp) or fp < 0.0 or fp > 1.0:
        raise ValueError(
            f"CA_OPT_SCB: step_cache_diff_beta must be finite in [0.0, 1.0], got {value!r}"
        )
    return fp


def normalize_refine_options(opts: Any) -> dict[str, Any]:
    """Validate optional step-level refine options (zero mutation of non-present keys)."""
    if not isinstance(opts, dict):
        return {}
    out: dict[str, Any] = {}
    if "refine_steps" in opts and opts["refine_steps"] is not None:
        steps = opts["refine_steps"]
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise ValueError(
                f"CA_OPT_RSTEPS: refine_steps must be an integer in [0, {MAX_REFINE_STEPS}], got {steps!r}"
            )
        if steps < 0 or steps > MAX_REFINE_STEPS:
            raise ValueError(
                f"CA_OPT_RSTEPS: refine_steps must be an integer in [0, {MAX_REFINE_STEPS}], got {steps!r}"
            )
        out["refine_steps"] = steps
    if "refine_step_pct" in opts and opts["refine_step_pct"] is not None:
        pct = opts["refine_step_pct"]
        if isinstance(pct, bool) or not isinstance(pct, (int, float)):
            raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be finite in [0, 100], got {pct!r}")
        fp = float(pct)
        if not math.isfinite(fp) or fp < 0.0 or fp > 100.0:
            raise ValueError(f"CA_OPT_RPCT: refine_step_pct must be finite in [0, 100], got {pct!r}")
        out["refine_step_pct"] = fp
    if "refine_steps" in out and "refine_step_pct" in out:
        raise ValueError(
            "CA_OPT_RCONFLICT: refine_steps and refine_step_pct are mutually exclusive; specify only one"
        )
    if "refine_algo" in opts and opts["refine_algo"] is not None:
        algo = opts["refine_algo"]
        if not isinstance(algo, str) or algo.strip().lower() not in VALID_REFINE_ALGOS:
            raise ValueError(f"CA_OPT_RALGO: invalid refine_algo {algo!r}; expected one of {sorted(VALID_REFINE_ALGOS)}")
        out["refine_algo"] = algo.strip().lower()
    if "refine_step_anchor" in opts and opts["refine_step_anchor"] is not None:
        anc = opts["refine_step_anchor"]
        if not isinstance(anc, str) or anc.strip().lower() not in VALID_REFINE_STEP_ANCHORS:
            raise ValueError(
                f"CA_OPT_RANC: invalid refine_step_anchor {anc!r}; expected one of {sorted(VALID_REFINE_STEP_ANCHORS)}"
            )
        out["refine_step_anchor"] = anc.strip().lower()
    return out
