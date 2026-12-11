#!/usr/bin/env python3
"""Contract and mutation death-rules for all shipped example_workflows/*.json.

Validates every shipped workflow against the plugin's real __init__.py loader INPUT_TYPES(),
qf_sol.from_loader(), configs/*/qf_native.json file_hints, graph topology invariants,
model/VAE/LoRA/sampler contracts, MarkdownNote parity, and security hygiene.

Pure CPU, stdlib + dependency-free plugin modules (qf_sol, qf_file_hints); zero GPU/CUDA,
zero SKIP arms. Auto-discovered by tests/run_plugin_tests.py.

Run:  CUDA_VISIBLE_DEVICES="" python3 tests/example_workflows_contract_test.py
"""
import ast
import copy
import json
import math
from pathlib import Path
import re
import sys
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN = TESTS_DIR.parent
WORKFLOW_DIR = PLUGIN / "example_workflows"
sys.path.insert(0, str(PLUGIN))
sys.path.insert(0, str(TESTS_DIR))
import _banned_terms as bt  # noqa: E402
from qf_file_hints import name_matches_hints  # noqa: E402
import qf_sol  # noqa: E402
from qf_video_resolution import compute_video_resolution  # noqa: E402

EXPECTED_WORKFLOWS = {
    "QuantFunc-Krea2-t2i.json",
    "QuantFunc-Krea2-t2i-double-sampling.json",
    "QuantFunc-LTX25-t2v.json",
    "QuantFunc-MiniMaxH3-Image-edit.json",
    "QuantFunc-MiniMaxH3-Image-t2i.json",
    "QuantFunc-MiniMaxH3-fl2va-4step.json",
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json",
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
    "QuantFunc-MiniMaxH3-ref2va-4step.json",
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
    "QuantFunc-MiniMaxH3-ref2va-flex-6step.json",
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
    "QuantFunc-MOSS-Image-edit.json",
    "QuantFunc-MOSS-Image-t2i.json",
    "QuantFunc-QwenImage21-edit.json",
    "QuantFunc-QwenImage21-edit-multi-reference.json",
    "QuantFunc-QwenImage21-edit-remove-background.json",
    "QuantFunc-QwenImage21-t2i.json",
    "QuantFunc-QwenImage21-t2i-transparent.json",
}

H3_FLEX_SCHEDULER_TYPE = "QuantFuncH3FlexScheduler"
H3_FLEX_DEFAULT_STEPS = "6"
H3_NEURAL_UPSCALER_FILE = "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
H3_NEURAL_UPSCALER_DIR = "latent_upscale_models"
H3_NEURAL_UPSCALER_URL = (
    "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/"
    "minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
)
H3_NEURAL_UPSCALER_TITLE = "QuantFunc MiniMax-H3 Latent Upscale (Neural Model / Resolution)"
H3_NEURAL_UPSCALER_MODEL_ENTRY = {
    "name": H3_NEURAL_UPSCALER_FILE,
    "url": H3_NEURAL_UPSCALER_URL,
    "directory": H3_NEURAL_UPSCALER_DIR,
}
H3_NEURAL_UPSCALER_SHARPNESS = 3
FORBIDDEN_CAS_NODE_TYPE = "QuantFuncImageCAS"
COND_SELECT_NODE_TYPE = "QuantFuncConditionSelect"
COND_SELECT_WIDGET_KEYS = (
    "enabled",
    "mode",
    "target_drop_ratio",
    "residual_threshold",
    "motion_threshold",
    "schedule",
    "dense_tail_steps",
    "select_vlm_vision",
    "provider",
)
COND_SELECT_MAX_REF_SLOTS = 16
COND_SELECT_PIXEL_SLOTS = ("reference_pixels",) + tuple(
    f"reference_pixels_{i}" for i in range(2, COND_SELECT_MAX_REF_SLOTS + 1)
)
COND_SELECT_MASK_SLOTS = ("custom_keep_mask",) + tuple(
    f"custom_keep_mask_{i}" for i in range(2, COND_SELECT_MAX_REF_SLOTS + 1)
)
COND_SELECT_ALLOWED_INPUT_NAMES = frozenset(("model",) + COND_SELECT_PIXEL_SLOTS + COND_SELECT_MASK_SLOTS)
COND_SELECT_IMAGE_WIDGETS = [True, "threshold", 0.7, 1.5, 5.0, "static", 0, False, "native_mb"]
COND_SELECT_H3_4STEP_WIDGETS = [True, "threshold", 0.7, 1.5, 5.0, "prefix_sparse_tail_full", 1, False, "native_mb"]
COND_SELECT_H3_6STEP_WIDGETS = [True, "threshold", 0.7, 1.5, 5.0, "prefix_sparse_tail_full", 2, False, "native_mb"]

COND_SELECT_WORKFLOW_SPECS = {
    "QuantFunc-QwenImage21-edit.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeQwenImage21", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-QwenImage21-edit-remove-background.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeQwenImage21", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-MOSS-Image-edit.json": {
        "upstream_type": "QuantFuncMOSSImageLoader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeMOSSImageEdit", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-Image-edit.json": {
        "upstream_type": "QuantFuncH3ImageLoader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("MiniMaxH3ImageConditioning", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-QwenImage21-edit-multi-reference.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeQwenImage21", ("images.image_1", "images.image_2")),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-4step.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", "BasicScheduler"),
        "cond_slots": (("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", "BasicScheduler"),
        "cond_slots": (
            ("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
            ("QuantFuncH3ReferenceToVideoStage2", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
        ),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE),
        "cond_slots": (("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE),
        "cond_slots": (
            ("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
            ("QuantFuncH3ReferenceToVideoStage2", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
        ),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-4step.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", "BasicScheduler"),
        "cond_slots": (("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", "BasicScheduler"),
        "cond_slots": (
            ("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),
            ("QuantFuncH3ImageToVideoStage2", ("first_frame", "last_frame")),
        ),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE),
        "cond_slots": (("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json": {
        "upstream_type": "QuantFuncNativeLoRA",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE),
        "cond_slots": (
            ("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),
            ("QuantFuncH3ImageToVideoStage2", ("first_frame", "last_frame")),
        ),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
}

REFS_SPEEDUP_TRUE_WORKFLOWS = frozenset(COND_SELECT_WORKFLOW_SPECS)
REFS_SPEEDUP_FALSE_WORKFLOWS = frozenset({
    "QuantFunc-MiniMaxH3-Image-t2i.json",
    "QuantFunc-MOSS-Image-t2i.json",
    "QuantFunc-QwenImage21-t2i.json",
    "QuantFunc-QwenImage21-t2i-transparent.json",
})

H3_LIGHTX2V_4STEP_SPECS = {
    "QuantFunc-MiniMaxH3-fl2va-4step.json": {
        "transformer": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "lora": "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "steps": 4,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_fl2va_4step",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json": {
        "transformer": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "lora": "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "double_sampling": True,
        "split_step": 1,
        "steps": 4,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_fl2va_4step_two_stage",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-ref2va-4step.json": {
        "transformer": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "lora": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "steps": 4,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_ref2va_4step",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json": {
        "transformer": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "lora": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "double_sampling": True,
        "split_step": 1,
        "steps": 4,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_ref2va_4step_two_stage",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
}

H3_FLEX_6STEP_SPECS = {
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": {
        "transformer": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "lora": "flex_fl2av_adapter-qf-bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": None,
        "canvas": (640, 640, 124),
        "ref_image_size": None,
        "save_prefix": "video/QuantFunc_H3_fl2va_flex_6step",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json": {
        "transformer": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "lora": "flex_fl2av_adapter-qf-bf16.safetensors",
        "double_sampling": True,
        "split_step": 3,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": "QuantFuncH3ImageToVideoStage2",
        "canvas": (672, 384, 124),
        "ref_image_size": None,
        "save_prefix": "video/QuantFunc_H3_fl2va_flex_6step_two_stage",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": {
        "transformer": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "lora": "flex_ref2av_adapter-qf-bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": None,
        "canvas": (640, 640, 124),
        "ref_image_size": "match",
        "save_prefix": "video/QuantFunc_H3_ref2va_flex_6step",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": {
        "transformer": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "lora": "flex_ref2av_adapter-qf-bf16.safetensors",
        "double_sampling": True,
        "split_step": 3,
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": "QuantFuncH3ReferenceToVideoStage2",
        "canvas": (896, 512, 124),
        "ref_image_size": "match",
        "save_prefix": "video/QuantFunc_H3_ref2va_flex_6step_two_stage",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
}

VIDEO_RESOLUTION_SPECS = {
    "QuantFunc-LTX25-t2v.json": {
        "kind": "ltx",
        "expected_widgets": ["720p", "16:9 (Widescreen)", 2.0, "nearest-exact"],
        "stage1_type": "EmptyLTXVLatentVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-fl2va-4step.json": {
        "kind": "h3_single",
        "expected_widgets": ["480p", "1:1 (Square)", 1.5, "nearest-exact"],
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": {
        "kind": "h3_single",
        "expected_widgets": ["480p", "1:1 (Square)", 1.5, "nearest-exact"],
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-ref2va-4step.json": {
        "kind": "h3_single",
        "expected_widgets": ["480p", "1:1 (Square)", 1.5, "nearest-exact"],
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": {
        "kind": "h3_single",
        "expected_widgets": ["480p", "1:1 (Square)", 1.5, "nearest-exact"],
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json": {
        "kind": "h3_double",
        "expected_widgets": ["768p", "16:9 (Widescreen)", 2.0, "nearest-exact"],
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": "QuantFuncH3ImageToVideoStage2",
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json": {
        "kind": "h3_double",
        "expected_widgets": ["768p", "16:9 (Widescreen)", 2.0, "nearest-exact"],
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": "QuantFuncH3ImageToVideoStage2",
    },
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json": {
        "kind": "h3_double",
        "expected_widgets": ["768p", "16:9 (Widescreen)", 1.5, "nearest-exact"],
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": "QuantFuncH3ReferenceToVideoStage2",
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": {
        "kind": "h3_double",
        "expected_widgets": ["768p", "16:9 (Widescreen)", 1.5, "nearest-exact"],
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": "QuantFuncH3ReferenceToVideoStage2",
    },
}


def _expected_sampler_name(name):
    if name.startswith("QuantFunc-MiniMaxH3-Image-"):
        return "euler"
    if name in H3_FLEX_6STEP_SPECS:
        return "lcm"
    return "res_multistep"

QI21_LORA_FILE = "qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors"
H3_VIDEO_VAE_FILE = "minimax_h3_video_vae_int8_convrot.safetensors"
H3_FAST_VIDEO_VAE_FILE = "minimax-h3-fast-vae-int8.safetensors"
H3_FAST_VAE_REPO = "QuantFunc/Minimax-H3-Quantfunc-4bit"
H3_AUDIO_VAE_FILE = "minimax_h3_audio_vae_fp32.safetensors"
_PATH_WIDGET_NODES = {
    "CLIPLoader": 0,
    "VAELoader": 0,
    "QuantFuncH3VAE": 0,
    "QuantFuncNativeLoRA": 0,
    "QuantFuncH3LatentUpscale": 2,
    "LatentUpscaleModelLoader": 0,
    "LoadImage": 0,
    "SaveImage": 0,
    "SaveVideo": 0,
}
_PATH_NAMED_KEYS = {
    "transformer", "model_config", "vae_name", "clip_name",
    "lora_name", "model_name", "upscale_model", "image", "filename_prefix",
}
_ASSET_EXT_RE = re.compile(r"\.(?:safetensors|ckpt|gguf|pth?|bin|onnx|png|jpe?g|webp)$", re.I)
_QF_KEY_RE = re.compile(r"\bqf_[0-9a-f]{64}\b")


def _is_strict_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _no_duplicate_keys_hook(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _load_presets_by_family():
    presets = {}
    hints = {}
    for mf in sorted((PLUGIN / "configs").glob("*/qf_native.json")):
        cfg_name = mf.parent.name
        data = json.loads(mf.read_text(encoding="utf-8"))
        fam = str(data["family"])
        presets.setdefault(fam, []).append(cfg_name)
        hints[cfg_name] = (data.get("file_hints") or {}).get("transformer1") or []
    return presets, hints


def _eval_ast_spec(node, constants, family_presets):
    """Resolve an INPUT_TYPES widget spec AST node from __init__.py."""
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        if fn == "_transformer_choices":
            return ("COMBO_FILE", {"suffix": ".safetensors"})
        if fn == "_attn_backend_input":
            return (list(constants["_ATTN_BACKENDS"]), {"default": "auto"})
        if fn == "_model_config_input":
            fam = ast.literal_eval(node.args[0])
            return (list(family_presets[fam]), {"default": family_presets[fam][0]})
        if fn == "_pinned_memory_input":
            default_on = ast.literal_eval(node.args[0])
            return ("BOOLEAN", {"default": default_on})
    if isinstance(node, ast.Tuple) and len(node.elts) == 2:
        first = _eval_ast_spec(node.elts[0], constants, family_presets)
        second = _eval_ast_spec(node.elts[1], constants, family_presets)
        return (first, second)
    return ast.literal_eval(node)


def _normalize_widget_spec(raw_spec):
    kind_or_choices, opts = raw_spec
    opts = opts if isinstance(opts, dict) else {}
    if kind_or_choices == "COMBO_FILE":
        return {"kind": "COMBO_FILE", "suffix": opts.get("suffix", ".safetensors")}
    if isinstance(kind_or_choices, list):
        return {"kind": "COMBO", "choices": list(kind_or_choices)}
    return {
        "kind": str(kind_or_choices),
        "min": opts.get("min"),
        "max": opts.get("max"),
        "default": opts.get("default"),
    }


def load_loader_schemas():
    """Parse QuantFunc*Loader INPUT_TYPES() directly from __init__.py and configs/*/qf_native.json."""
    tree = ast.parse((PLUGIN / "__init__.py").read_text(encoding="utf-8"))
    family_presets, hints = _load_presets_by_family()

    # Collect module-level and top-level `if _IMPORT_OK:` constant bindings needed by INPUT_TYPES.
    constants = {}
    stmts = list(tree.body)
    for top in tree.body:
        if isinstance(top, ast.If) and isinstance(top.test, ast.Name) and top.test.id == "_IMPORT_OK":
            stmts.extend(top.body)
    for stmt in stmts:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name.startswith("_"):
                try:
                    constants[name] = _eval_ast_spec(stmt.value, constants, family_presets)
                except Exception:
                    continue

    schemas = {}
    for cls_node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        if not (cls_node.name.startswith("QuantFunc") and cls_node.name.endswith("Loader")):
            continue
        family = None
        for item in cls_node.body:
            if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                if item.targets[0].id == "QF_FAMILY":
                    family = ast.literal_eval(item.value)
        fn = next(m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == "INPUT_TYPES")
        ret = next(n for n in ast.walk(fn) if isinstance(n, ast.Return)).value
        widgets = []
        for part_key, part_dict in zip(ret.keys, ret.values):
            if isinstance(part_key, ast.Constant) and part_key.value in ("required", "optional"):
                for k_node, v_node in zip(part_dict.keys, part_dict.values):
                    wname = k_node.value
                    wspec = _normalize_widget_spec(_eval_ast_spec(v_node, constants, family_presets))
                    widgets.append((wname, wspec))
        schemas[cls_node.name] = {
            "family": family,
            "widgets": widgets,
            "hints": hints,
        }
    return schemas


def _check_safe_relpath(val, label):
    if not isinstance(val, str):
        raise ValueError(f"{label}: expected string path, got {type(val).__name__}")
    if "\\" in val:
        raise ValueError(f"{label}: backslash not allowed in workflow asset path {val!r}")
    if val.startswith("/") or re.match(r"^[A-Za-z]:", val):
        raise ValueError(f"{label}: absolute path not allowed in {val!r}")
    if ".." in val.split("/"):
        raise ValueError(f"{label}: path traversal '..' not allowed in {val!r}")


def _check_hygiene(name, raw_text, doc):
    if _QF_KEY_RE.search(raw_text):
        raise ValueError(f"{name}: forbidden literal QuantFunc API key detected")

    def _walk_keys(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() == "api_key":
                    raise ValueError(f"{name}: forbidden 'api_key' field at {path}.{k}")
                _walk_keys(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk_keys(item, f"{path}[{idx}]")

    _walk_keys(doc, "$")

    for node in doc["nodes"]:
        nid = node.get("id")
        ntype = node.get("type") or ""
        if ntype == "QuantFuncApiKey" or "api_key" in ntype.lower():
            raise ValueError(f"{name}: forbidden API-key node id={nid} type={ntype!r}")
        if ntype == FORBIDDEN_CAS_NODE_TYPE:
            raise ValueError(
                f"{name}: forbidden {FORBIDDEN_CAS_NODE_TYPE} node id={nid} "
                f"(MiniMax-H3 post-decode CAS is automatic and requires no workflow node)"
            )
        for inp in node.get("inputs") or []:
            if str(inp.get("name", "")).lower() == "api_key":
                raise ValueError(f"{name}: forbidden 'api_key' input slot on node id={nid}")
        if ntype == "MarkdownNote":
            continue
        wv = node.get("widgets_values")
        if isinstance(wv, list):
            if ntype in _PATH_WIDGET_NODES:
                idx = _PATH_WIDGET_NODES[ntype]
                if idx < len(wv) and isinstance(wv[idx], str):
                    _check_safe_relpath(wv[idx], f"{name}: node {nid} ({ntype}).widgets_values[{idx}]")
            for idx, val in enumerate(wv):
                if isinstance(val, str) and (_ASSET_EXT_RE.search(val) or ".." in val.replace("\\", "/").split("/")):
                    _check_safe_relpath(val, f"{name}: node {nid} ({ntype}).widgets_values[{idx}]")
        wvn = node.get("widgets_values_named")
        if isinstance(wvn, dict):
            for k, val in wvn.items():
                if isinstance(val, str) and (
                    k in _PATH_NAMED_KEYS
                    or _ASSET_EXT_RE.search(val)
                    or ".." in val.replace("\\", "/").split("/")
                ):
                    _check_safe_relpath(val, f"{name}: node {nid} ({ntype}).widgets_values_named[{k!r}]")


def _check_topology(name, doc):
    nodes = doc.get("nodes")
    links = doc.get("links")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError(f"{name}: 'nodes' must be a non-empty list")
    if not isinstance(links, list):
        raise ValueError(f"{name}: 'links' must be a list")

    nodes_by_id = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError(f"{name}: node entry must be an object")
        nid = node.get("id")
        if not _is_strict_int(nid):
            raise ValueError(f"{name}: node id must be strict int, got {nid!r}")
        if nid in nodes_by_id:
            raise ValueError(f"{name}: duplicate node id {nid}")
        nodes_by_id[nid] = node

    last_node_id = doc.get("last_node_id")
    last_link_id = doc.get("last_link_id")
    if not _is_strict_int(last_node_id) or last_node_id < max(nodes_by_id):
        raise ValueError(f"{name}: last_node_id={last_node_id!r} < max(node_ids)={max(nodes_by_id)}")

    links_by_id = {}
    connected = set()
    for link in links:
        if not isinstance(link, list) or len(link) != 6:
            raise ValueError(f"{name}: malformed link entry {link!r}")
        lid, src_id, src_slot, dst_id, dst_slot, ltype = link
        if not all(_is_strict_int(x) for x in (lid, src_id, src_slot, dst_id, dst_slot)) or not isinstance(ltype, str):
            raise ValueError(f"{name}: invalid link field types in {link!r}")
        if lid in links_by_id:
            raise ValueError(f"{name}: duplicate link id {lid}")
        links_by_id[lid] = link
        if src_id not in nodes_by_id or dst_id not in nodes_by_id:
            raise ValueError(f"{name}: dangling link {lid} ({src_id} -> {dst_id})")
        connected.add(src_id)
        connected.add(dst_id)

        src_outputs = nodes_by_id[src_id].get("outputs") or []
        if not (0 <= src_slot < len(src_outputs)):
            raise ValueError(f"{name}: link {lid} invalid src_slot={src_slot} on node {src_id}")
        if lid not in (src_outputs[src_slot].get("links") or []):
            raise ValueError(f"{name}: link {lid} missing from node {src_id}.outputs[{src_slot}].links")
        if src_outputs[src_slot].get("type") != ltype:
            raise ValueError(
                f"{name}: link {lid} src slot type mismatch "
                f"({src_outputs[src_slot].get('type')!r} != {ltype!r})"
            )

        dst_inputs = nodes_by_id[dst_id].get("inputs") or []
        if not (0 <= dst_slot < len(dst_inputs)):
            raise ValueError(f"{name}: link {lid} invalid dst_slot={dst_slot} on node {dst_id}")
        if dst_inputs[dst_slot].get("link") != lid:
            raise ValueError(f"{name}: link {lid} dst node {dst_id}.inputs[{dst_slot}].link mismatch")
        if dst_inputs[dst_slot].get("type") != ltype:
            raise ValueError(
                f"{name}: link {lid} dst slot type mismatch "
                f"({dst_inputs[dst_slot].get('type')!r} != {ltype!r})"
            )

    max_lid = max(links_by_id) if links_by_id else 0
    if not _is_strict_int(last_link_id) or last_link_id < max_lid:
        raise ValueError(f"{name}: last_link_id={last_link_id!r} < max(link_ids)={max_lid}")

    for nid, node in nodes_by_id.items():
        for s_idx, out in enumerate(node.get("outputs") or []):
            for lid in (out.get("links") or []):
                if lid not in links_by_id or links_by_id[lid][1] != nid or links_by_id[lid][2] != s_idx:
                    raise ValueError(f"{name}: node {nid}.outputs[{s_idx}] dangling/mismatched ref {lid}")
        for i_idx, inp in enumerate(node.get("inputs") or []):
            lid = inp.get("link")
            if lid is not None:
                if lid not in links_by_id or links_by_id[lid][3] != nid or links_by_id[lid][4] != i_idx:
                    raise ValueError(f"{name}: node {nid}.inputs[{i_idx}] dangling/mismatched ref {lid}")
        if node.get("type") != "MarkdownNote" and nid not in connected:
            raise ValueError(f"{name}: orphan node id={nid} type={node.get('type')!r}")


class _ContractSampling:
    @staticmethod
    def percent_to_sigma(p):
        return 2.0 / (1.0 + 3.0 * float(p))


def _expected_attention_backend(name):
    if name == "QuantFunc-LTX25-t2v.json":
        return "int8"
    if name in H3_FLEX_6STEP_SPECS:
        return H3_FLEX_6STEP_SPECS[name]["attention_backend"]
    if name in H3_LIGHTX2V_4STEP_SPECS:
        return H3_LIGHTX2V_4STEP_SPECS[name]["attention_backend"]
    return "auto"


def _validate_loader_node(name, node, loader_schemas):
    nid = node["id"]
    ntype = node["type"]
    if ntype not in loader_schemas:
        raise ValueError(f"{name}: unknown QuantFunc loader class {ntype!r} on node {nid}")
    schema = loader_schemas[ntype]
    props = node.get("properties")
    if not isinstance(props, dict):
        raise ValueError(f"{name}: node {nid} ({ntype}) missing properties dict")
    if props.get("qf_layout") != 6 or isinstance(props.get("qf_layout"), bool):
        raise ValueError(f"{name}: node {nid} ({ntype}) properties.qf_layout={props.get('qf_layout')!r} != 6")
    if props.get("qf_sol_version") != 3 or isinstance(props.get("qf_sol_version"), bool):
        raise ValueError(f"{name}: node {nid} ({ntype}) properties.qf_sol_version={props.get('qf_sol_version')!r} != 3")
    if props.get("Node name for S&R") != ntype:
        raise ValueError(f"{name}: node {nid} ({ntype}) S&R={props.get('Node name for S&R')!r} != {ntype!r}")
    for inp in node.get("inputs") or []:
        if inp.get("name") in ("sol_start_percent", "sol_end_percent"):
            raise ValueError(f"{name}: node {nid} ({ntype}) stale input slot {inp.get('name')!r}")

    wv = node.get("widgets_values")
    expected_widgets = schema["widgets"]
    if not isinstance(wv, list) or len(wv) != len(expected_widgets):
        raise ValueError(
            f"{name}: node {nid} ({ntype}) widgets_values len={len(wv) if isinstance(wv, list) else None} "
            f"!= {len(expected_widgets)}"
        )

    by_name = {}
    for (wname, spec), val in zip(expected_widgets, wv):
        kind = spec["kind"]
        label = f"{name}: node {nid} ({ntype}).{wname}"
        if kind == "BOOLEAN":
            if not isinstance(val, bool):
                raise ValueError(f"{label}={val!r} must be strict bool")
        elif kind == "INT":
            if not _is_strict_int(val):
                raise ValueError(f"{label}={val!r} must be strict int")
            if spec["min"] is not None and val < spec["min"]:
                raise ValueError(f"{label}={val!r} < min {spec['min']}")
            if spec["max"] is not None and val > spec["max"]:
                raise ValueError(f"{label}={val!r} > max {spec['max']}")
        elif kind == "FLOAT":
            if not _is_finite_number(val):
                raise ValueError(f"{label}={val!r} must be finite float")
            if spec["min"] is not None and val < spec["min"]:
                raise ValueError(f"{label}={val!r} < min {spec['min']}")
            if spec["max"] is not None and val > spec["max"]:
                raise ValueError(f"{label}={val!r} > max {spec['max']}")
        elif kind == "COMBO":
            if not isinstance(val, str) or val not in spec["choices"]:
                raise ValueError(f"{label}={val!r} not in choices {spec['choices']}")
        elif kind == "COMBO_FILE":
            if not isinstance(val, str) or not val.lower().endswith(spec["suffix"]):
                raise ValueError(f"{label}={val!r} must end with {spec['suffix']}")
            _check_safe_relpath(val, label)
        else:
            if not isinstance(val, str):
                raise ValueError(f"{label}={val!r} must be string")
        by_name[wname] = val

    if "widgets_values_named" in node:
        wvn = node["widgets_values_named"]
        if not isinstance(wvn, dict) or set(wvn) != set(by_name):
            raise ValueError(f"{name}: node {nid} ({ntype}) corrupted widgets_values_named keys")
        for k, v in wvn.items():
            ref = by_name[k]
            if isinstance(v, bool) != isinstance(ref, bool) or v != ref:
                raise ValueError(f"{name}: node {nid} ({ntype}).widgets_values_named[{k!r}]={v!r} != {ref!r}")

    expected_attn = _expected_attention_backend(name)
    if by_name.get("attention_backend") != expected_attn:
        raise ValueError(
            f"{name}: node {nid} ({ntype}).attention_backend={by_name.get('attention_backend')!r} != {expected_attn!r}"
        )
    if "block_cache" in by_name and by_name["block_cache"] > 0.5:
        raise ValueError(f"{name}: node {nid} ({ntype}).block_cache={by_name['block_cache']!r} > 0.5")
    if by_name.get("pinned_memory") is not False:
        raise ValueError(
            f"{name}: node {nid} ({ntype}).pinned_memory={by_name.get('pinned_memory')!r} is not False"
        )
    if name in REFS_SPEEDUP_TRUE_WORKFLOWS:
        if by_name.get("refs_speedup") is not True:
            raise ValueError(
                f"{name}: node {nid} ({ntype}).refs_speedup={by_name.get('refs_speedup')!r} is not True"
            )
    elif name in REFS_SPEEDUP_FALSE_WORKFLOWS:
        if by_name.get("refs_speedup") is not False:
            raise ValueError(
                f"{name}: node {nid} ({ntype}).refs_speedup={by_name.get('refs_speedup')!r} is not False"
            )
    elif "refs_speedup" in by_name:
        raise ValueError(f"{name}: node {nid} ({ntype}) must not expose refs_speedup")

    sol_kwargs = {k: by_name[k] for k in by_name if k == "sparse_attn" or k.startswith("sol_")}
    opt = qf_sol.from_loader(**sol_kwargs)
    if opt.enabled:
        payload = opt.native()
        expected_lsd = 0 if by_name["sparse_attn"] == "fast" else 1
        if (payload != opt.native(_ContractSampling)
                or payload.get("profile") != by_name["sparse_attn"]
                or payload.get("first_steps_dense") != 1
                or payload.get("last_steps_dense") != expected_lsd
                or payload.get("window") is not None
                or "tau" in payload or "selector" in payload):
            raise ValueError(f"{name}: node {nid} ({ntype}) invalid sparse payload {payload!r}")

    hints = schema["hints"].get(by_name["model_config"], [])
    if hints and not name_matches_hints(by_name["transformer"], hints):
        raise ValueError(
            f"{name}: node {nid} ({ntype}).transformer={by_name['transformer']!r} "
            f"does not match file_hints for {by_name['model_config']!r}"
        )
    return by_name


QI21_BASE_ALPHA_WORKFLOWS = frozenset({
    "QuantFunc-QwenImage21-t2i-transparent.json",
})
QI21_FORBIDDEN_ALPHA_LORA_TYPES = frozenset({
    "QuantFuncNativeLoRA",
    "LoraLoader",
    "LoraLoaderModelOnly",
})


def _validate_qi21(name, doc, loaders):
    qi_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncQwenImage21Loader"]
    if not qi_loaders:
        raise ValueError(f"{name}: missing QuantFuncQwenImage21Loader")
    for n, vals in qi_loaders:
        if vals.get("sparse_attn") != "off":
            raise ValueError(f"{name}: QI-2.1 loader sparse_attn={vals.get('sparse_attn')!r} != 'off'")
        if vals.get("quality_enhance") is not True:
            raise ValueError(f"{name}: QI-2.1 loader quality_enhance={vals.get('quality_enhance')!r} is not True")
        if vals.get("pinned_memory") is not False:
            raise ValueError(f"{name}: QI-2.1 loader pinned_memory={vals.get('pinned_memory')!r} is not False")

    samplers = [n for n in doc["nodes"] if n.get("type") == "KSampler" and n.get("mode", 0) == 0]
    if not samplers:
        raise ValueError(f"{name}: QI-2.1 workflow missing active KSampler")
    loader_ids = {n["id"] for n, _ in qi_loaders if n.get("mode", 0) == 0}
    sampler_ids = {n["id"] for n in samplers}
    model_edges = {(l[1], l[3]) for l in doc["links"] if l[5] == "MODEL"}
    loras = [n for n in doc["nodes"] if n.get("type") == "QuantFuncNativeLoRA"]

    if name in QI21_BASE_ALPHA_WORKFLOWS:
        # Pure T2I transparent PNG requires base model (the 4-step RL Lightning LoRA suppresses RGBA alpha).
        forbidden_loras = [n for n in doc["nodes"] if n.get("type") in QI21_FORBIDDEN_ALPHA_LORA_TYPES]
        if forbidden_loras:
            bad_types = sorted({n.get("type") for n in forbidden_loras})
            raise ValueError(
                f"{name}: base RGBA transparent workflow must not attach LoRA nodes {bad_types!r} "
                f"(the 4-step Lightning LoRA breaks text-to-image alpha transparency)"
            )
        for ks in samplers:
            kwv = ks.get("widgets_values")
            if not isinstance(kwv, list) or len(kwv) < 7:
                raise ValueError(f"{name}: malformed KSampler widgets_values {kwv!r}")
            if not _is_strict_int(kwv[2]) or kwv[2] < 20:
                raise ValueError(f"{name}: QI-2.1 base transparent KSampler steps={kwv[2]!r} < 20")
            wvn = ks.get("widgets_values_named")
            if isinstance(wvn, dict) and "steps" in wvn:
                wvn_steps = wvn["steps"]
                if not _is_strict_int(wvn_steps) or wvn_steps < 20 or wvn_steps != kwv[2]:
                    raise ValueError(
                        f"{name}: QI-2.1 base transparent KSampler widgets_values_named['steps']="
                        f"{wvn_steps!r} invalid or disagrees with widgets_values[2]={kwv[2]!r}"
                    )
            sid = ks["id"]
            incoming_models = [src for src, dst in model_edges if dst == sid]
            if not incoming_models or not all(src in loader_ids for src in incoming_models):
                raise ValueError(
                    f"{name}: QI-2.1 base transparent workflow KSampler id={sid} must wire Loader -> KSampler directly"
                )
        return

    if not loras:
        raise ValueError(f"{name}: QI-2.1 workflow missing QuantFuncNativeLoRA node")
    active_loras = [n for n in loras if n.get("mode", 0) == 0]
    if not active_loras:
        raise ValueError(f"{name}: QI-2.1 QuantFuncNativeLoRA must be active (mode == 0)")
    for lora in active_loras:
        lwv = lora.get("widgets_values")
        if not isinstance(lwv, list) or len(lwv) < 2:
            raise ValueError(f"{name}: malformed QuantFuncNativeLoRA widgets_values {lwv!r}")
        if lwv[0] != QI21_LORA_FILE:
            raise ValueError(f"{name}: QI-2.1 LoRA file {lwv[0]!r} != {QI21_LORA_FILE!r}")
        if not _is_finite_number(lwv[1]) or lwv[1] != 1.0:
            raise ValueError(f"{name}: QI-2.1 LoRA strength {lwv[1]!r} != 1.0")

    for ks in samplers:
        kwv = ks.get("widgets_values")
        if not isinstance(kwv, list) or len(kwv) < 7:
            raise ValueError(f"{name}: malformed KSampler widgets_values {kwv!r}")
        if not _is_strict_int(kwv[2]) or kwv[2] != 6:
            raise ValueError(f"{name}: QI-2.1 KSampler steps={kwv[2]!r} != 6")
        if kwv[4] != "res_multistep":
            raise ValueError(f"{name}: QI-2.1 KSampler sampler_name={kwv[4]!r} != 'res_multistep'")

    lora_ids = {n["id"] for n in active_loras}
    if not any((lid, loid) in model_edges and (loid, sid) in model_edges
               for lid in loader_ids for loid in lora_ids for sid in sampler_ids):
        raise ValueError(f"{name}: QI-2.1 must wire QuantFuncQwenImage21Loader -> QuantFuncNativeLoRA -> KSampler")
    if any((lid, sid) in model_edges for lid in loader_ids for sid in sampler_ids):
        raise ValueError(f"{name}: QI-2.1 must not bypass QuantFuncNativeLoRA with direct Loader -> KSampler link")
    if name in COND_SELECT_WORKFLOW_SPECS:
        _validate_visual_ref_slots(name, doc, COND_SELECT_WORKFLOW_SPECS[name]["cond_slots"])


def _validate_video_resolution_wiring(name, doc):
    spec = VIDEO_RESOLUTION_SPECS[name]
    vr_nodes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncVideoResolution"]
    if len(vr_nodes) != 1:
        raise ValueError(f"{name}: expected unique QuantFuncVideoResolution node, got {len(vr_nodes)}")
    vr = vr_nodes[0]
    if vr.get("mode", 0) != 0:
        raise ValueError(f"{name}: QuantFuncVideoResolution id={vr['id']} must be active (mode=0)")
    if vr.get("inputs") != []:
        raise ValueError(f"{name}: QuantFuncVideoResolution id={vr['id']} must declare inputs == []")
    if vr.get("size") != [340, 290]:
        raise ValueError(f"{name}: QuantFuncVideoResolution id={vr['id']} size={vr.get('size')!r} != [340, 290]")
    if (vr.get("properties") or {}).get("Node name for S&R") != "QuantFuncVideoResolution":
        raise ValueError(f"{name}: QuantFuncVideoResolution id={vr['id']} S&R property mismatch")

    vx, vy = vr.get("pos") or [0, 0]
    vw, vh = vr["size"]
    vr_box = (vx, vy - 30, vx + vw, vy + vh)
    for other in doc["nodes"]:
        if other.get("id") == vr["id"]:
            continue
        ox, oy = other.get("pos") or [0, 0]
        ow, oh = other.get("size") or [0, 0]
        obox = (ox, oy - 30, ox + ow, oy + oh)
        if not (obox[2] <= vr_box[0] or vr_box[2] <= obox[0] or obox[3] <= vr_box[1] or vr_box[3] <= obox[1]):
            raise ValueError(
                f"{name}: QuantFuncVideoResolution id={vr['id']} overlaps node {other.get('id')} ({other.get('type')})"
            )

    wv = vr.get("widgets_values")
    if (
        not isinstance(wv, list)
        or len(wv) != 4
        or not isinstance(wv[0], str)
        or not isinstance(wv[1], str)
        or not _is_finite_number(wv[2])
        or not isinstance(wv[3], str)
    ):
        raise ValueError(f"{name}: QuantFuncVideoResolution widgets_values malformed {wv!r}")
    if (
        wv[:2] != spec["expected_widgets"][:2]
        or float(wv[2]) != float(spec["expected_widgets"][2])
        or wv[3] != spec["expected_widgets"][3]
    ):
        raise ValueError(
            f"{name}: QuantFuncVideoResolution widgets_values={wv!r} != {spec['expected_widgets']!r}"
        )
    wvn = vr.get("widgets_values_named")
    expected_named = {
        "resolution": wv[0],
        "aspect_ratio": wv[1],
        "upscale_ratio": wv[2],
        "upscale_method": wv[3],
    }
    if (
        not isinstance(wvn, dict)
        or set(wvn) != set(expected_named)
        or wvn["resolution"] != wv[0]
        or wvn["aspect_ratio"] != wv[1]
        or not _is_finite_number(wvn["upscale_ratio"])
        or float(wvn["upscale_ratio"]) != float(wv[2])
        or wvn["upscale_method"] != wv[3]
    ):
        raise ValueError(
            f"{name}: QuantFuncVideoResolution widgets_values_named={wvn!r} != {expected_named!r}"
        )

    exp_w, exp_h, exp_s1w, exp_s1h = compute_video_resolution(wv[0], wv[1], wv[2])
    links_by_id = {l[0]: l for l in doc["links"]}

    def _assert_wire(src_node, src_slot, dst_node, input_name, expected_type="INT"):
        dst_inputs = dst_node.get("inputs") or []
        match = next(((idx, inp) for idx, inp in enumerate(dst_inputs) if inp.get("name") == input_name), None)
        if match is None:
            raise ValueError(f"{name}: node {dst_node['id']} ({dst_node['type']}) missing input {input_name!r}")
        dst_slot, inp = match
        lid = inp.get("link")
        if lid not in links_by_id:
            raise ValueError(
                f"{name}: node {dst_node['id']} ({dst_node['type']}).{input_name} is unwired"
            )
        link = links_by_id[lid]
        if (
            link[1] != src_node["id"]
            or link[2] != src_slot
            or link[3] != dst_node["id"]
            or link[4] != dst_slot
            or link[5] != expected_type
        ):
            raise ValueError(
                f"{name}: {expected_type} wire mismatch for {dst_node['type']}.{input_name}: "
                f"expected ({src_node['id']}:{src_slot} -> {dst_node['id']}:{dst_slot}), got {link!r}"
            )
        return inp

    s1_nodes = [n for n in doc["nodes"] if n.get("type") == spec["stage1_type"] and n.get("mode", 0) == 0]
    if len(s1_nodes) != 1:
        raise ValueError(f"{name}: expected unique active Stage 1 node {spec['stage1_type']}")
    s1 = s1_nodes[0]

    vr_outputs = vr.get("outputs") or []
    expected_vr_outputs = ["stage1_width", "stage1_height", "output_width", "output_height", "upscale_method"]
    expected_vr_types = ["INT", "INT", "INT", "INT", "COMBO"]
    if [out.get("name") for out in vr_outputs] != expected_vr_outputs:
        raise ValueError(
            f"{name}: QuantFuncVideoResolution outputs={[out.get('name') for out in vr_outputs]!r} != {expected_vr_outputs!r}"
        )
    if [out.get("type") for out in vr_outputs] != expected_vr_types:
        raise ValueError(
            f"{name}: QuantFuncVideoResolution output types={[out.get('type') for out in vr_outputs]!r} != {expected_vr_types!r}"
        )

    kind = spec["kind"]
    if kind == "ltx":
        _assert_wire(vr, 0, s1, "width")
        _assert_wire(vr, 1, s1, "height")
        for slot in (2, 3, 4):
            if vr_outputs[slot].get("links"):
                raise ValueError(f"{name}: LTX QuantFuncVideoResolution slot {slot} should stay unwired")
        s1_wv = s1.get("widgets_values") or []
        s1_wvn = s1.get("widgets_values_named") or {}
        if len(s1_wv) < 2 or s1_wv[0] != exp_s1w or s1_wv[1] != exp_s1h:
            raise ValueError(
                f"{name}: EmptyLTXVLatentVideo fallback size={s1_wv[:2]!r} != [{exp_s1w}, {exp_s1h}]"
            )
        if s1_wvn.get("width") != exp_s1w or s1_wvn.get("height") != exp_s1h:
            raise ValueError(f"{name}: EmptyLTXVLatentVideo widgets_values_named width/height out of sync")
    elif kind == "h3_single":
        _assert_wire(vr, 2, s1, "width")
        _assert_wire(vr, 3, s1, "height")
        for slot in (0, 1, 4):
            if vr_outputs[slot].get("links"):
                raise ValueError(f"{name}: single-stage H3 QuantFuncVideoResolution slot {slot} should stay unwired")
        s1_wv = s1.get("widgets_values") or []
        s1_wvn = s1.get("widgets_values_named") or {}
        if len(s1_wv) < 3 or s1_wv[1] != exp_w or s1_wv[2] != exp_h:
            raise ValueError(
                f"{name}: Stage 1 fallback size={s1_wv[1:3]!r} != [{exp_w}, {exp_h}]"
            )
        if s1_wvn.get("width") != exp_w or s1_wvn.get("height") != exp_h:
            raise ValueError(f"{name}: Stage 1 widgets_values_named width/height out of sync")
    else:
        if any(n.get("type") == "VAEEncode" for n in doc["nodes"]):
            raise ValueError(f"{name}: double-sampling MiniMax-H3 must stay pure latent-space (no VAEEncode)")
        _assert_wire(vr, 0, s1, "width")
        _assert_wire(vr, 1, s1, "height")
        s1_wv = s1.get("widgets_values") or []
        s1_wvn = s1.get("widgets_values_named") or {}
        if len(s1_wv) < 3 or s1_wv[1] != exp_s1w or s1_wv[2] != exp_s1h:
            raise ValueError(
                f"{name}: double-sampling Stage 1 fallback size={s1_wv[1:3]!r} != [{exp_s1w}, {exp_s1h}]"
            )
        if s1_wvn.get("width") != exp_s1w or s1_wvn.get("height") != exp_s1h:
            raise ValueError(f"{name}: Stage 1 widgets_values_named width/height out of sync")

        expected_ratio = float(spec["expected_widgets"][2])
        upscales = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3LatentUpscale" and n.get("mode", 0) == 0]
        if len(upscales) != 1:
            raise ValueError(f"{name}: expected unique active QuantFuncH3LatentUpscale")
        up = upscales[0]
        uwv = up.get("widgets_values")
        uwvn = up.get("widgets_values_named")
        if (
            not isinstance(uwv, list)
            or len(uwv) != 4
            or not _is_finite_number(uwv[0])
            or float(uwv[0]) != expected_ratio
            or uwv[1] != "nearest-exact"
            or uwv[2] != H3_NEURAL_UPSCALER_FILE
            or not _is_strict_int(uwv[3])
            or uwv[3] != H3_NEURAL_UPSCALER_SHARPNESS
        ):
            raise ValueError(
                f"{name}: QuantFuncH3LatentUpscale widgets_values={uwv!r} != "
                f"[{expected_ratio}, 'nearest-exact', {H3_NEURAL_UPSCALER_FILE!r}, {H3_NEURAL_UPSCALER_SHARPNESS}]"
            )
        if (
            not isinstance(uwvn, dict)
            or set(uwvn) != {"scale_by", "upscale_method", "upscale_model", "sharpness"}
            or not _is_finite_number(uwvn["scale_by"])
            or float(uwvn["scale_by"]) != expected_ratio
            or uwvn["upscale_method"] != "nearest-exact"
            or uwvn["upscale_model"] != H3_NEURAL_UPSCALER_FILE
            or not _is_strict_int(uwvn["sharpness"])
            or uwvn["sharpness"] != H3_NEURAL_UPSCALER_SHARPNESS
        ):
            raise ValueError(f"{name}: QuantFuncH3LatentUpscale widgets_values_named={uwvn!r} out of sync")

        if up.get("title") != H3_NEURAL_UPSCALER_TITLE:
            raise ValueError(
                f"{name}: QuantFuncH3LatentUpscale title={up.get('title')!r} != {H3_NEURAL_UPSCALER_TITLE!r}"
            )
        up_props = up.get("properties")
        up_models = up_props.get("models") if isinstance(up_props, dict) else None
        if not isinstance(up_models, list) or up_models != [H3_NEURAL_UPSCALER_MODEL_ENTRY]:
            raise ValueError(
                f"{name}: QuantFuncH3LatentUpscale properties.models={up_models!r} != {[H3_NEURAL_UPSCALER_MODEL_ENTRY]!r}"
            )

        tw_inp = _assert_wire(vr, 2, up, "target_width")
        th_inp = _assert_wire(vr, 3, up, "target_height")
        for slot_name, inp in (("target_width", tw_inp), ("target_height", th_inp)):
            if inp.get("shape") != 7 or "widget" in inp:
                raise ValueError(
                    f"{name}: QuantFuncH3LatentUpscale.{slot_name} must be optional forceInput socket (shape=7, no widget)"
                )
        um_inp = _assert_wire(vr, 4, up, "upscale_method", expected_type="COMBO")
        if (um_inp.get("widget") or {}).get("name") != "upscale_method":
            raise ValueError(
                f"{name}: QuantFuncH3LatentUpscale.upscale_method must retain widget binding"
            )

        s2_nodes = [n for n in doc["nodes"] if n.get("type") == spec["stage2_type"] and n.get("mode", 0) == 0]
        if len(s2_nodes) != 1:
            raise ValueError(f"{name}: expected unique active Stage 2 node {spec['stage2_type']}")
        s2 = s2_nodes[0]
        _assert_wire(up, 1, s2, "width")
        _assert_wire(up, 2, s2, "height")
        s2_wv = s2.get("widgets_values") or []
        s2_wvn = s2.get("widgets_values_named") or {}
        if len(s2_wv) < 2 or s2_wv[0] != exp_w or s2_wv[1] != exp_h:
            raise ValueError(
                f"{name}: Stage 2 fallback size={s2_wv[:2]!r} != [{exp_w}, {exp_h}]"
            )
        if s2_wvn.get("width") != exp_w or s2_wvn.get("height") != exp_h:
            raise ValueError(f"{name}: Stage 2 widgets_values_named width/height out of sync")

        # Verify direct VAEDecode (17) -> CreateVideo (19) via link 36 (CAS runs transparently post-decode)
        vdec_nodes = [n for n in doc["nodes"] if n.get("type") == "VAEDecode" and n.get("mode", 0) == 0]
        cvideo_nodes = [n for n in doc["nodes"] if n.get("type") == "CreateVideo" and n.get("mode", 0) == 0]
        if len(vdec_nodes) != 1 or len(cvideo_nodes) != 1:
            raise ValueError(f"{name}: expected unique active VAEDecode and CreateVideo nodes")
        cv_img_inp = _assert_wire(vdec_nodes[0], 0, cvideo_nodes[0], "images", expected_type="IMAGE")
        if cv_img_inp.get("link") != 36:
            raise ValueError(
                f"{name}: expected direct VAEDecode -> CreateVideo on link 36, got link {cv_img_inp.get('link')!r}"
            )

    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    note_text = note["widgets_values"][0]
    if "QuantFunc Video Resolution" not in note_text:
        raise ValueError(f"{name}: MarkdownNote id=1 must document 'QuantFunc Video Resolution'")
    stale_tokens = [
        "768x768",
        "1152x1152",
        "1024x1024",
        "768\u00d7768",
        "1152\u00d71152",
        "512x512",
        "512\u00d7512",
        "480x480",
        "480\u00d7480",
        "704x704",
        "704\u00d7704",
        "model_family",
    ]
    if kind == "h3_double":
        stale_tokens.extend(["640x640", "960x960", "640\u00d7640", "960\u00d7960", FORBIDDEN_CAS_NODE_TYPE])
        stage1_str = f"{exp_s1w}x{exp_s1h}"
        ratio_str = f"{float(spec['expected_widgets'][2]):.1f}"
        if float(spec["expected_widgets"][2]) == 2.0:
            stale_tokens.extend(["896x512", "896\u00d7512"])
        for req_tok in (
            stage1_str,
            "1344x768",
            "768p",
            "16:9 (Widescreen)",
            f"upscale_ratio {ratio_str}",
            "nearest-exact",
            "upscale_method",
            H3_NEURAL_UPSCALER_FILE,
            H3_NEURAL_UPSCALER_URL,
            "ComfyUI/models/latent_upscale_models/",
        ):
            if req_tok not in note_text:
                raise ValueError(f"{name}: double-sampling MarkdownNote id=1 missing {req_tok!r}")
        zh_marker = "### 用法说明（中文）"
        if zh_marker not in note_text:
            raise ValueError(f"{name}: double-sampling MarkdownNote id=1 missing {zh_marker!r}")
        en_section, zh_section = note_text.split(zh_marker, 1)
        for sec_label, sec_text in (("EN", en_section), ("ZH", zh_section)):
            for sec_tok in (
                H3_NEURAL_UPSCALER_FILE,
                H3_NEURAL_UPSCALER_URL,
                "ComfyUI/models/latent_upscale_models/",
                "QuantFunc MiniMax-H3 Latent Upscale",
                "`upscale_model`",
            ):
                if sec_tok not in sec_text:
                    raise ValueError(
                        f"{name}: double-sampling MarkdownNote id=1 {sec_label} section missing {sec_tok!r}"
                    )
    for stale in stale_tokens:
        if stale in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 contains stale text {stale!r}")
    for lineno, line in enumerate(note_text.splitlines(), 1):
        if all(t in line for t in ("480p", "720p", "1080p")):
            if not ("320p" in line and "768p" in line):
                raise ValueError(
                    f"{name}: MarkdownNote line {lineno} mentions 480p/720p/1080p without 320p and 768p: {line!r}"
                )


def _validate_ltx25(name, doc, loaders):
    ltx_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncLTXLoader"]
    if not ltx_loaders:
        raise ValueError(f"{name}: missing QuantFuncLTXLoader")
    expected_dials = {
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": False,
        "step_cache": 0.0,
        "block_cache": 0.03,
        "pinned_memory": False,
    }
    for n, vals in ltx_loaders:
        for field, expected in expected_dials.items():
            actual = vals.get(field)
            if isinstance(expected, bool):
                if actual is not expected:
                    raise ValueError(f"{name}: LTX-2.5 loader {field}={actual!r} is not {expected!r}")
            elif isinstance(expected, float):
                if not _is_finite_number(actual) or actual != expected:
                    raise ValueError(f"{name}: LTX-2.5 loader {field}={actual!r} != {expected!r}")
            elif actual != expected:
                raise ValueError(f"{name}: LTX-2.5 loader {field}={actual!r} != {expected!r}")
        opt = qf_sol.from_loader(sparse_attn=vals.get("sparse_attn"))
        payload = opt.native()
        if (opt.min_tokens != 0 or payload.get("min_tokens") != 0
                or payload.get("first_steps_dense") != 1 or payload.get("last_steps_dense") != 0
                or payload.get("window") is not None):
            raise ValueError(f"{name}: LTX-2.5 loader must emit min_tokens=0, first_steps_dense=1, last_steps_dense=0, window=None (got {payload!r})")
    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    note_text = note["widgets_values"][0]
    for tok in ("saved as `int8`", "saved as `fast`", "本工作流预置 **`int8`**", "本工作流预置 **`fast`**"):
        if tok not in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 missing preset token {tok!r}")
    for stale in ("default `auto`", "default `balanced`", "默认 `auto`", "默认 **`balanced`**"):
        if stale in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 contains stale default {stale!r}")
    for tok in ("`pinned_memory` is OFF by default.", "`pinned_memory` 默认关闭。"):
        if tok not in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 missing pinned_memory default OFF token {tok!r}")
    for stale in ("`pinned_memory` is ON by default.", "`pinned_memory` 默认开启。"):
        if stale in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 contains stale pinned_memory default ON {stale!r}")
    _validate_video_resolution_wiring(name, doc)


def _validate_quantfunc_h3_vae_node(name, node, expected_file, *, require_compact_270=False):
    nid = node.get("id")
    if node.get("mode", 0) != 0:
        raise ValueError(f"{name}: QuantFuncH3VAE node {nid} must be active (mode=0)")
    if node.get("type") != "QuantFuncH3VAE":
        raise ValueError(f"{name}: node {nid} must have type 'QuantFuncH3VAE', got {node.get('type')!r}")
    props = node.get("properties") or {}
    if props.get("Node name for S&R") != "QuantFuncH3VAE":
        raise ValueError(
            f"{name}: QuantFuncH3VAE node {nid} S&R={props.get('Node name for S&R')!r} != 'QuantFuncH3VAE'"
        )
    size = node.get("size")
    if not isinstance(size, list) or len(size) != 2 or not all(_is_finite_number(x) for x in size):
        raise ValueError(f"{name}: QuantFuncH3VAE node {nid} invalid size {size!r}")
    if require_compact_270 and size != [270, 58]:
        raise ValueError(f"{name}: QuantFuncH3VAE node {nid} size={size!r} != [270, 58]")
    if not (58 <= size[1] <= 60):
        raise ValueError(f"{name}: QuantFuncH3VAE node {nid} height={size[1]!r} must be 58..60")
    wv = node.get("widgets_values")
    if wv != [expected_file]:
        raise ValueError(
            f"{name}: QuantFuncH3VAE node {nid} must have single vae_name widget [{expected_file!r}], got {wv!r}"
        )
    wvn = node.get("widgets_values_named")
    if wvn != {"vae_name": expected_file}:
        raise ValueError(
            f"{name}: QuantFuncH3VAE node {nid} widgets_values_named={wvn!r} != {{'vae_name': {expected_file!r}}}"
        )
    inp_names = [inp.get("name") for inp in (node.get("inputs") or [])]
    if inp_names not in ([], ["vae_name"]):
        raise ValueError(f"{name}: QuantFuncH3VAE node {nid} unexpected inputs {inp_names!r}")
    outs = node.get("outputs") or []
    if not outs or outs[0].get("type") != "VAE" or not (outs[0].get("links") or []):
        raise ValueError(f"{name}: QuantFuncH3VAE node {nid} missing wired VAE output")


def _check_node_no_overlap(name, doc, target_node):
    tx, ty = target_node.get("pos") or [0, 0]
    tw, th = target_node.get("size") or [0, 0]
    tbox = (tx, ty - 30, tx + tw, ty + th)
    for other in doc["nodes"]:
        if other.get("id") == target_node["id"]:
            continue
        ox, oy = other.get("pos") or [0, 0]
        ow, oh = other.get("size") or [0, 0]
        if ow <= 0 and oh <= 0:
            continue
        obox = (ox, oy - 30, ox + ow, oy + oh)
        if not (obox[2] <= tbox[0] or tbox[2] <= obox[0] or obox[3] <= tbox[1] or tbox[3] <= obox[1]):
            raise ValueError(
                f"{name}: {target_node.get('type')} id={target_node['id']} overlaps node {other.get('id')} ({other.get('type')})"
            )


def _validate_h3_lora_and_model_chain(
    name,
    doc,
    loader_node,
    expected_lora,
    *,
    expected_lora_url=None,
    expected_guiders=1,
    sched_node=None,
):
    loras = [n for n in doc["nodes"] if n.get("type") == "QuantFuncNativeLoRA"]
    if len(loras) != 1:
        raise ValueError(f"{name}: expected unique QuantFuncNativeLoRA, got {len(loras)}")
    lora = loras[0]
    if lora.get("mode", 0) != 0:
        raise ValueError(f"{name}: QuantFuncNativeLoRA id={lora['id']} must be active (mode=0)")
    lwv = lora.get("widgets_values")
    if not isinstance(lwv, list) or len(lwv) != 2:
        raise ValueError(f"{name}: malformed QuantFuncNativeLoRA widgets_values {lwv!r}")
    if lwv[0] != expected_lora:
        raise ValueError(f"{name}: QuantFuncNativeLoRA lora_name={lwv[0]!r} != {expected_lora!r}")
    if not _is_finite_number(lwv[1]) or lwv[1] != 1.0:
        raise ValueError(f"{name}: QuantFuncNativeLoRA strength={lwv[1]!r} != 1.0")
    lwvn = lora.get("widgets_values_named")
    if (
        not isinstance(lwvn, dict)
        or set(lwvn) != {"lora_name", "strength"}
        or lwvn["lora_name"] != lwv[0]
        or not _is_finite_number(lwvn["strength"])
        or lwvn["strength"] != lwv[1]
    ):
        raise ValueError(f"{name}: QuantFuncNativeLoRA widgets_values_named={lwvn!r} out of sync with {lwv!r}")

    props = lora.get("properties")
    if not isinstance(props, dict) or props.get("Node name for S&R") != "QuantFuncNativeLoRA":
        raise ValueError(f"{name}: QuantFuncNativeLoRA id={lora['id']} S&R property mismatch")
    if expected_lora_url is not None:
        models = props.get("models")
        expected_entry = [{"name": expected_lora, "url": expected_lora_url, "directory": "loras"}]
        if not isinstance(models, list) or models != expected_entry:
            raise ValueError(f"{name}: QuantFuncNativeLoRA properties.models={models!r} != {expected_entry!r}")

    model_edges = [(l[1], l[3]) for l in doc["links"] if l[5] == "MODEL"]
    loader_id, lora_id = loader_node["id"], lora["id"]
    loader_out = [dst for src, dst in model_edges if src == loader_id]
    if loader_out != [lora_id]:
        raise ValueError(
            f"{name}: QuantFuncH3Loader MODEL output must wire exclusively to QuantFuncNativeLoRA "
            f"id={lora_id} (no bypass), got {loader_out!r}"
        )
    lora_in = [src for src, dst in model_edges if dst == lora_id]
    if lora_in != [loader_id]:
        raise ValueError(
            f"{name}: QuantFuncNativeLoRA MODEL input must wire exclusively from QuantFuncH3Loader "
            f"id={loader_id}, got {lora_in!r}"
        )

    all_guiders = [n for n in doc["nodes"] if n.get("type") == "BasicGuider"]
    active_guiders = [n for n in all_guiders if n.get("mode", 0) == 0]
    if len(all_guiders) != expected_guiders or len(active_guiders) != expected_guiders:
        raise ValueError(
            f"{name}: expected {expected_guiders} active BasicGuider nodes, got {len(active_guiders)}/{len(all_guiders)}"
        )

    consumers = active_guiders + ([sched_node] if sched_node is not None else [])
    consumer_ids = {c["id"] for c in consumers}
    lora_out = [dst for src, dst in model_edges if src == lora_id]
    if len(lora_out) != len(consumers) or set(lora_out) != consumer_ids:
        raise ValueError(
            f"{name}: QuantFuncNativeLoRA MODEL output must wire exclusively to {sorted(consumer_ids)!r} "
            f"(no bypass), got {lora_out!r}"
        )
    for consumer in consumers:
        cid = consumer["id"]
        in_srcs = [src for src, dst in model_edges if dst == cid]
        if in_srcs != [lora_id]:
            raise ValueError(
                f"{name}: {consumer['type']} id={cid} MODEL input must wire exclusively from QuantFuncNativeLoRA "
                f"id={lora_id} (no bypass), got {in_srcs!r}"
            )

    _check_node_no_overlap(name, doc, lora)
    return lora


def _validate_minimax_h3(name, raw_text, doc, loaders):
    h3_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncH3Loader"]
    if not h3_loaders:
        raise ValueError(f"{name}: missing QuantFuncH3Loader")
    for n, vals in h3_loaders:
        opt = qf_sol.from_loader(sparse_attn=vals.get("sparse_attn"))
        payload = opt.native() if opt.enabled else None
        expected_lsd = 0 if vals.get("sparse_attn") == "fast" else 1
        if opt.min_tokens != 0 or (opt.enabled and (
                payload.get("min_tokens") != 0 or payload.get("first_steps_dense") != 1
                or payload.get("last_steps_dense") != expected_lsd or payload.get("window") is not None)):
            raise ValueError(f"{name}: MiniMax-H3 loader invalid sparse payload (got {payload!r})")
    if "sol_vae" in raw_text.lower():
        raise ValueError(f"{name}: forbidden 'sol_vae' reference in MiniMax-H3 workflow")
    qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3VAE"]
    stock_vaes = [n for n in doc["nodes"] if n.get("type") == "VAELoader"]
    if len(qf_vaes) != 1:
        raise ValueError(f"{name}: expected 1 QuantFuncH3VAE video node, got {len(qf_vaes)}")
    _validate_quantfunc_h3_vae_node(name, qf_vaes[0], H3_VIDEO_VAE_FILE, require_compact_270=True)
    if qf_vaes[0].get("title") != "QuantFunc Fast VAE (video)":
        raise ValueError(
            f"{name}: QuantFuncH3VAE video node title={qf_vaes[0].get('title')!r} != 'QuantFunc Fast VAE (video)'"
        )
    if len(stock_vaes) != 1:
        raise ValueError(f"{name}: expected 1 stock VAELoader audio node, got {len(stock_vaes)}")
    audio_vae = stock_vaes[0]
    if (audio_vae.get("properties") or {}).get("Node name for S&R") != "VAELoader":
        raise ValueError(f"{name}: audio VAELoader node {audio_vae['id']} S&R mismatch")
    if audio_vae.get("widgets_values") != [H3_AUDIO_VAE_FILE]:
        raise ValueError(
            f"{name}: audio VAELoader widgets_values={audio_vae.get('widgets_values')!r} != [{H3_AUDIO_VAE_FILE!r}]"
        )
    wvn = audio_vae.get("widgets_values_named")
    if wvn != {"vae_name": H3_AUDIO_VAE_FILE}:
        raise ValueError(f"{name}: VAELoader node {audio_vae['id']} widgets_values_named mismatch: {wvn!r}")

    note = next((n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote"), None)
    if note is None:
        raise ValueError(f"{name}: missing MarkdownNote id=1")
    nwv = note.get("widgets_values")
    if not isinstance(nwv, list) or not nwv or isinstance(nwv[0], str) is False:
        raise ValueError(f"{name}: MarkdownNote id=1 missing widgets_values[0] text")
    text = nwv[0]
    nwvn = note.get("widgets_values_named")
    if isinstance(nwvn, dict) and nwvn.get("text") != text:
        raise ValueError(f"{name}: MarkdownNote id=1 widgets_values_named['text'] out of sync")
    if H3_VIDEO_VAE_FILE not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must mention {H3_VIDEO_VAE_FILE!r}")
    if H3_FAST_VIDEO_VAE_FILE not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must mention optional {H3_FAST_VIDEO_VAE_FILE!r}")
    if H3_FAST_VAE_REPO not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must mention {H3_FAST_VAE_REPO!r}")
    if "QuantFuncH3VAE" not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must document 'QuantFuncH3VAE'")
    if "the VAEs" in text or "视频/音频 VAE" in text:
        raise ValueError(f"{name}: MarkdownNote id=1 contains stale stock-VAE phrasing for video VAE")
    expected_attn = _expected_attention_backend(name)
    if f"attention {expected_attn}." not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must state 'attention {expected_attn}.'")
    if re.search(r"\battention\s+(?:sage|auto)\b", text, re.I):
        raise ValueError(f"{name}: MarkdownNote id=1 contains stale attention backend")
    if re.search(r"Saved seed:.*\(fixed\)", text, re.I):
        raise ValueError(f"{name}: MarkdownNote id=1 contains stale '(fixed)' seed description")
    if "Saved seed:" in text and "(randomize)" not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 Saved seed line must document '(randomize)'")

    for node in doc["nodes"]:
        if node.get("type") == "PrimitiveInt":
            pwv = node.get("widgets_values")
            if not isinstance(pwv, list) or len(pwv) < 2 or pwv[1] != "fixed":
                raise ValueError(
                    f"{name}: PrimitiveInt node {node.get('id')} control_after_generate must stay 'fixed' (got {pwv!r})"
                )
            pwvn = node.get("widgets_values_named")
            if isinstance(pwvn, dict) and "fixed" in pwvn and pwvn["fixed"] != "fixed":
                raise ValueError(
                    f"{name}: PrimitiveInt node {node.get('id')} widgets_values_named['fixed'] must stay 'fixed'"
                )

    if name in H3_LIGHTX2V_4STEP_SPECS:
        sspec = H3_LIGHTX2V_4STEP_SPECS[name]
        if len(h3_loaders) != 1:
            raise ValueError(f"{name}: expected unique QuantFuncH3Loader, got {len(h3_loaders)}")
        loader_node, lvals = h3_loaders[0]
        if loader_node.get("mode", 0) != 0:
            raise ValueError(f"{name}: QuantFuncH3Loader id={loader_node['id']} must be active (mode=0)")
        if lvals.get("transformer") != sspec["transformer"]:
            raise ValueError(
                f"{name}: QuantFuncH3Loader.transformer={lvals.get('transformer')!r} != {sspec['transformer']!r}"
            )
        for field in ("attention_backend", "sparse_attn", "quality_enhance",
                      "step_cache", "block_cache", "audio_enhance", "pinned_memory"):
            expected = sspec[field]
            actual = lvals.get(field)
            if isinstance(expected, bool):
                if actual is not expected:
                    raise ValueError(f"{name}: QuantFuncH3Loader.{field}={actual!r} is not {expected!r}")
            elif isinstance(expected, float):
                if not _is_finite_number(actual) or actual != expected:
                    raise ValueError(f"{name}: QuantFuncH3Loader.{field}={actual!r} != {expected!r}")
            elif actual != expected:
                raise ValueError(f"{name}: QuantFuncH3Loader.{field}={actual!r} != {expected!r}")

        forbidden_scheds = [n for n in doc["nodes"] if n.get("type") in (H3_FLEX_SCHEDULER_TYPE, "ManualSigmas")]
        if forbidden_scheds:
            raise ValueError(
                f"{name}: LightX2V 4-step workflow must use BasicScheduler, not "
                f"{sorted({n.get('type') for n in forbidden_scheds})!r}"
            )
        bscheds = [n for n in doc["nodes"] if n.get("type") == "BasicScheduler"]
        if len(bscheds) != 1:
            raise ValueError(f"{name}: expected unique BasicScheduler, got {len(bscheds)}")
        bs = bscheds[0]
        if bs.get("mode", 0) != 0:
            raise ValueError(f"{name}: BasicScheduler id={bs['id']} must be active (mode=0)")
        bs_inputs = bs.get("inputs") or []
        if not bs_inputs or bs_inputs[0].get("name") != "model" or bs_inputs[0].get("type") != "MODEL":
            raise ValueError(f"{name}: BasicScheduler id={bs['id']} missing MODEL input 'model'")
        bwv = bs.get("widgets_values")
        if bwv != ["simple", sspec["steps"], 1]:
            raise ValueError(f"{name}: BasicScheduler widgets_values={bwv!r} != ['simple', {sspec['steps']}, 1]")
        bwvn = bs.get("widgets_values_named")
        if bwvn != {"scheduler": "simple", "steps": sspec["steps"], "denoise": 1}:
            raise ValueError(f"{name}: BasicScheduler widgets_values_named={bwvn!r} out of sync")

        _validate_h3_lora_and_model_chain(
            name,
            doc,
            loader_node,
            sspec["lora"],
            expected_lora_url=sspec["lora_url"],
            expected_guiders=2 if sspec["double_sampling"] else 1,
            sched_node=bs,
        )

        splits = [n for n in doc["nodes"] if n.get("type") == "SplitSigmas"]
        upscales = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3LatentUpscale"]
        sigmas_edges = {(l[1], l[2], l[3]) for l in doc["links"] if l[5] == "SIGMAS"}
        if not sspec["double_sampling"]:
            if splits or upscales:
                raise ValueError(
                    f"{name}: single-sampling workflow must not contain SplitSigmas or "
                    f"QuantFuncH3LatentUpscale (got {[n.get('type') for n in splits + upscales]!r})"
                )
            scas = [n for n in doc["nodes"] if n.get("type") == "SamplerCustomAdvanced"]
            if len(scas) != 1 or sigmas_edges != {(bs["id"], 0, scas[0]["id"])}:
                raise ValueError(
                    f"{name}: single-sampling BasicScheduler SIGMAS wiring mismatch (got {sorted(sigmas_edges)!r})"
                )
        else:
            if len(splits) != 1 or splits[0].get("mode", 0) != 0:
                raise ValueError(f"{name}: expected unique active SplitSigmas")
            split = splits[0]
            expected_split = sspec["split_step"]
            spwv = split.get("widgets_values")
            if not isinstance(spwv, list) or len(spwv) != 1 or not _is_strict_int(spwv[0]) or spwv[0] != expected_split:
                raise ValueError(f"{name}: SplitSigmas step={spwv!r} must be strict int [{expected_split}] (1+3)")
            spwvn = split.get("widgets_values_named")
            if not isinstance(spwvn, dict) or set(spwvn) != {"step"} or not _is_strict_int(spwvn["step"]) or spwvn["step"] != expected_split:
                raise ValueError(f"{name}: SplitSigmas widgets_values_named={spwvn!r} must be {{'step': {expected_split}}}")
            expected_sig_edges = {
                (bs["id"], 0, split["id"]),
                (split["id"], 0, 13),
                (split["id"], 1, 16),
            }
            if sigmas_edges != expected_sig_edges:
                raise ValueError(
                    f"{name}: double-sampling BasicScheduler -> SplitSigmas -> Stage 1/2 SIGMAS wiring mismatch "
                    f"(got {sorted(sigmas_edges)!r}, expected {sorted(expected_sig_edges)!r})"
                )

        saves = [n for n in doc["nodes"] if n.get("type") == "SaveVideo"]
        if len(saves) != 1 or saves[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: expected unique active SaveVideo node")
        sv = saves[0]
        svwv = sv.get("widgets_values")
        svwvn = sv.get("widgets_values_named")
        if not isinstance(svwv, list) or not svwv or svwv[0] != sspec["save_prefix"]:
            raise ValueError(f"{name}: SaveVideo filename_prefix={svwv!r} != {sspec['save_prefix']!r}")
        if isinstance(svwvn, dict) and svwvn.get("filename_prefix") != sspec["save_prefix"]:
            raise ValueError(f"{name}: SaveVideo widgets_values_named['filename_prefix']={svwvn!r} != {sspec['save_prefix']!r}")

        required_4step_note = [
            sspec["transformer"],
            sspec["lora"],
            "Comfy-Org/MiniMax-H3",
            "lightx2v/Minimax-h3-Turbo",
            "v1.0",
            "v0.1",
            "BasicScheduler",
            "res_multistep",
            "simple",
            "4 total steps",
            "4 步",
            "block_cache = 0.0",
            "pinned_memory",
            sspec["expected_note_mode"],
            sspec["expected_note_qe"],
            "saved as `int8`",
            "saved as `fast`",
            "本工作流预置 **`int8`**",
            "本工作流预置 **`fast`**",
        ]
        if sspec["double_sampling"]:
            required_4step_note.extend(["1+3", "1 step at", "remaining 3 steps", "跑 1 步", "剩余 3 步"])
        for tok in required_4step_note:
            if tok not in text:
                raise ValueError(f"{name}: MarkdownNote id=1 missing {tok!r}")
        for wrong_sp in ("off", "balanced", "quality", "fast"):
            if wrong_sp != sspec["sparse_attn"] and f"sparse_attn {wrong_sp}" in text:
                raise ValueError(f"{name}: MarkdownNote id=1 contains wrong mode 'sparse_attn {wrong_sp}'")
        stale_4step_note = [
            H3_FLEX_SCHEDULER_TYPE,
            "two_stage_sharp",
            "lcm",
            "8 total steps",
            "8-step",
            "8 步",
            "3+5",
            "5 steps",
            "0.03",
            "quantfunc_int4_r128",
            "quantfunc_int4_r64_base",
            "r64_base",
            "MysticXXX",
            "quality_enhance off",
            "default `auto`",
            "kept `off` by default",
            "默认 `auto`",
            "默认关闭（**`off`**）",
            "2+2",
            "2 steps at",
            "remaining 2 steps",
            "跑 2 步",
            "剩余 2 步",
        ]
        if not sspec["double_sampling"]:
            stale_4step_note.extend(["1+3", "3 steps", "remaining 3 steps", "剩余 3 步"])
        for stale_tok in stale_4step_note:
            if stale_tok in text:
                raise ValueError(f"{name}: MarkdownNote id=1 contains stale {stale_tok!r}")

    if name in H3_FLEX_6STEP_SPECS:
        _validate_minimax_h3_flex_6step(name, doc, h3_loaders, text)
    if name in COND_SELECT_WORKFLOW_SPECS:
        _validate_visual_ref_slots(name, doc, COND_SELECT_WORKFLOW_SPECS[name]["cond_slots"], require_parity=True)
    for stale_off in _H3_QE_STALE_DEFAULT_OFF_TOKENS:
        if stale_off in text:
            raise ValueError(f"{name}: MiniMax-H3 MarkdownNote id=1 contains stale default-off wording {stale_off!r}")
    _validate_video_resolution_wiring(name, doc)


def _validate_minimax_h3_flex_6step(name, doc, h3_loaders, note_text):
    spec = H3_FLEX_6STEP_SPECS[name]
    if len(h3_loaders) != 1:
        raise ValueError(f"{name}: expected unique QuantFuncH3Loader, got {len(h3_loaders)}")
    loader_node, lvals = h3_loaders[0]
    if loader_node.get("mode", 0) != 0:
        raise ValueError(f"{name}: QuantFuncH3Loader id={loader_node['id']} must be active (mode=0)")
    if lvals.get("transformer") != spec["transformer"]:
        raise ValueError(
            f"{name}: QuantFuncH3Loader.transformer={lvals.get('transformer')!r} != {spec['transformer']!r}"
        )
    expected_dials = {
        "model_config": "minimax-h3-fl2va",
        "attention_backend": spec["attention_backend"],
        "sparse_attn": spec["sparse_attn"],
        "step_cache": 0.0,
        "block_cache": 0.0,
        "quality_enhance": spec["quality_enhance"],
        "audio_enhance": False,
        "pinned_memory": False,
    }
    for field, expected in expected_dials.items():
        actual = lvals.get(field)
        if isinstance(expected, bool):
            if actual is not expected:
                raise ValueError(f"{name}: QuantFuncH3Loader.{field}={actual!r} is not {expected!r}")
        elif isinstance(expected, int):
            if not _is_strict_int(actual) or actual != expected:
                raise ValueError(f"{name}: QuantFuncH3Loader.{field}={actual!r} != {expected!r}")
        elif isinstance(expected, float):
            if not _is_finite_number(actual) or actual != expected:
                raise ValueError(f"{name}: QuantFuncH3Loader.{field}={actual!r} != {expected!r}")
        elif actual != expected:
            raise ValueError(f"{name}: QuantFuncH3Loader.{field}={actual!r} != {expected!r}")

    stale_scheds = [n for n in doc["nodes"] if n.get("type") in ("BasicScheduler", "ManualSigmas")]
    if stale_scheds:
        raise ValueError(
            f"{name}: Flex 6-step workflow must use {H3_FLEX_SCHEDULER_TYPE}, not "
            f"{sorted({n.get('type') for n in stale_scheds})!r} (got ids {[n.get('id') for n in stale_scheds]!r})"
        )

    all_sigmas = [n for n in doc["nodes"] if n.get("type") == H3_FLEX_SCHEDULER_TYPE]
    if len(all_sigmas) != 1:
        raise ValueError(f"{name}: expected unique {H3_FLEX_SCHEDULER_TYPE}, got {len(all_sigmas)}")
    sig_node = all_sigmas[0]
    if sig_node.get("mode", 0) != 0:
        raise ValueError(f"{name}: {H3_FLEX_SCHEDULER_TYPE} id={sig_node['id']} must be active (mode=0)")
    sig_inputs = sig_node.get("inputs") or []
    if len(sig_inputs) != 1 or sig_inputs[0].get("name") != "model" or sig_inputs[0].get("type") != "MODEL":
        raise ValueError(
            f"{name}: {H3_FLEX_SCHEDULER_TYPE} id={sig_node['id']} must have single MODEL input 'model', got {sig_inputs!r}"
        )

    _validate_h3_lora_and_model_chain(
        name,
        doc,
        loader_node,
        spec["lora"],
        expected_lora_url=None,
        expected_guiders=2 if spec["double_sampling"] else 1,
        sched_node=sig_node,
    )

    swv = sig_node.get("widgets_values")
    swvn = sig_node.get("widgets_values_named")
    if spec["double_sampling"]:
        expected_swv = [H3_FLEX_DEFAULT_STEPS, "two_stage_sharp"]
        expected_swvn = {"steps": H3_FLEX_DEFAULT_STEPS, "schedule": "two_stage_sharp"}
        if not isinstance(swv, list) or swv != expected_swv:
            raise ValueError(
                f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values={swv!r} != {expected_swv!r}"
            )
        if not isinstance(swvn, dict) or swvn != expected_swvn:
            raise ValueError(
                f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values_named={swvn!r} != {expected_swvn!r}"
            )
    else:
        if not isinstance(swv, list) or len(swv) != 1 or swv[0] != H3_FLEX_DEFAULT_STEPS:
            raise ValueError(
                f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values={swv!r} != [{H3_FLEX_DEFAULT_STEPS!r}]"
            )
        if not isinstance(swvn, dict) or set(swvn) != {"steps"} or swvn["steps"] != H3_FLEX_DEFAULT_STEPS:
            raise ValueError(
                f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values_named={swvn!r} out of sync with {swv!r}"
            )

    splits = [n for n in doc["nodes"] if n.get("type") == "SplitSigmas"]
    upscales = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3LatentUpscale"]
    sigmas_edges = {(l[1], l[2], l[3]) for l in doc["links"] if l[5] == "SIGMAS"}
    if not spec["double_sampling"]:
        if splits or upscales:
            raise ValueError(
                f"{name}: single-sampling Flex workflow must not contain SplitSigmas or "
                f"QuantFuncH3LatentUpscale (got {[n.get('type') for n in splits + upscales]!r})"
            )
        scas = [n for n in doc["nodes"] if n.get("type") == "SamplerCustomAdvanced"]
        if len(scas) != 1 or sigmas_edges != {(sig_node["id"], 0, scas[0]["id"])}:
            raise ValueError(
                f"{name}: single-sampling {H3_FLEX_SCHEDULER_TYPE} SIGMAS wiring mismatch (got {sorted(sigmas_edges)!r})"
            )
    else:
        if len(splits) != 1:
            raise ValueError(f"{name}: expected unique SplitSigmas, got {len(splits)}")
        split = splits[0]
        if split.get("mode", 0) != 0:
            raise ValueError(f"{name}: SplitSigmas id={split['id']} must be active (mode=0)")
        expected_split = spec["split_step"]
        spwv = split.get("widgets_values")
        if not isinstance(spwv, list) or len(spwv) != 1 or not _is_strict_int(spwv[0]) or spwv[0] != expected_split:
            raise ValueError(f"{name}: SplitSigmas step={spwv!r} must be strict int [{expected_split}] (3+3)")
        spwvn = split.get("widgets_values_named")
        if not isinstance(spwvn, dict) or set(spwvn) != {"step"} or not _is_strict_int(spwvn["step"]) or spwvn["step"] != expected_split:
            raise ValueError(f"{name}: SplitSigmas widgets_values_named={spwvn!r} must be {{'step': {expected_split}}}")
        expected_sig_edges = {
            (sig_node["id"], 0, split["id"]),
            (split["id"], 0, 13),
            (split["id"], 1, 16),
        }
        if sigmas_edges != expected_sig_edges:
            raise ValueError(
                f"{name}: double-sampling {H3_FLEX_SCHEDULER_TYPE} -> SplitSigmas -> Stage 1/2 SIGMAS wiring mismatch "
                f"(got {sorted(sigmas_edges)!r}, expected {sorted(expected_sig_edges)!r})"
            )

        if len(upscales) != 1:
            raise ValueError(f"{name}: expected unique QuantFuncH3LatentUpscale, got {len(upscales)}")
        up = upscales[0]
        if up.get("mode", 0) != 0:
            raise ValueError(f"{name}: QuantFuncH3LatentUpscale id={up['id']} must be active (mode=0)")
        expected_ratio = float(VIDEO_RESOLUTION_SPECS[name]["expected_widgets"][2])
        uwv = up.get("widgets_values")
        if (
            not isinstance(uwv, list)
            or len(uwv) != 4
            or not _is_finite_number(uwv[0])
            or float(uwv[0]) != expected_ratio
            or uwv[1] != "nearest-exact"
            or uwv[2] != H3_NEURAL_UPSCALER_FILE
            or not _is_strict_int(uwv[3])
            or uwv[3] != H3_NEURAL_UPSCALER_SHARPNESS
        ):
            raise ValueError(
                f"{name}: QuantFuncH3LatentUpscale widgets_values={uwv!r} != "
                f"[{expected_ratio}, 'nearest-exact', {H3_NEURAL_UPSCALER_FILE!r}, {H3_NEURAL_UPSCALER_SHARPNESS}]"
            )
        uwvn = up.get("widgets_values_named")
        if (
            not isinstance(uwvn, dict)
            or set(uwvn) != {"scale_by", "upscale_method", "upscale_model", "sharpness"}
            or not _is_finite_number(uwvn["scale_by"])
            or float(uwvn["scale_by"]) != expected_ratio
            or uwvn["upscale_method"] != "nearest-exact"
            or uwvn["upscale_model"] != H3_NEURAL_UPSCALER_FILE
            or not _is_strict_int(uwvn["sharpness"])
            or uwvn["sharpness"] != H3_NEURAL_UPSCALER_SHARPNESS
        ):
            raise ValueError(f"{name}: QuantFuncH3LatentUpscale widgets_values_named={uwvn!r} out of sync")

    s1_nodes = [n for n in doc["nodes"] if n.get("type") == spec["stage1_type"]]
    if len(s1_nodes) != 1 or s1_nodes[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: missing active Stage 1 {spec['stage1_type']}")
    s1 = s1_nodes[0]
    exp_w, exp_h, exp_len = spec["canvas"]
    s1wv = s1.get("widgets_values")
    s1wvn = s1.get("widgets_values_named")
    min_s1_len = 5 if spec["ref_image_size"] is not None else 4
    if not isinstance(s1wv, list) or len(s1wv) < min_s1_len:
        raise ValueError(f"{name}: malformed {spec['stage1_type']} widgets_values {s1wv!r}")
    if not _is_strict_int(s1wv[1]) or s1wv[1] != exp_w:
        raise ValueError(f"{name}: Stage 1 canvas width={s1wv[1]!r} != {exp_w}")
    if not _is_strict_int(s1wv[2]) or s1wv[2] != exp_h:
        raise ValueError(f"{name}: Stage 1 canvas height={s1wv[2]!r} != {exp_h}")
    if not _is_strict_int(s1wv[3]) or s1wv[3] != exp_len:
        raise ValueError(f"{name}: Stage 1 canvas length={s1wv[3]!r} != {exp_len}")
    if spec["ref_image_size"] is not None and s1wv[4] != spec["ref_image_size"]:
        raise ValueError(f"{name}: Stage 1 ref_image_size={s1wv[4]!r} != {spec['ref_image_size']!r}")
    if (
        not isinstance(s1wvn, dict)
        or not _is_strict_int(s1wvn.get("width"))
        or s1wvn.get("width") != exp_w
        or not _is_strict_int(s1wvn.get("height"))
        or s1wvn.get("height") != exp_h
        or not _is_strict_int(s1wvn.get("length"))
        or s1wvn.get("length") != exp_len
    ):
        raise ValueError(f"{name}: Stage 1 canvas widgets_values_named width/height/length out of sync")
    if spec["ref_image_size"] is not None and s1wvn.get("ref_image_size") != spec["ref_image_size"]:
        raise ValueError(
            f"{name}: Stage 1 widgets_values_named['ref_image_size']={s1wvn.get('ref_image_size')!r} != {spec['ref_image_size']!r}"
        )

    if spec["double_sampling"]:
        s2_nodes = [n for n in doc["nodes"] if n.get("type") == spec["stage2_type"]]
        if len(s2_nodes) != 1 or s2_nodes[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: missing active Stage2 node {spec['stage2_type']}")
        s2 = s2_nodes[0]
        if spec["ref_image_size"] is not None:
            s2wv = s2.get("widgets_values")
            s2wvn = s2.get("widgets_values_named")
            if (
                not isinstance(s2wv, list)
                or len(s2wv) < 4
                or s2wv[3] != spec["ref_image_size"]
                or not isinstance(s2wvn, dict)
                or s2wvn.get("ref_image_size") != spec["ref_image_size"]
            ):
                raise ValueError(f"{name}: Stage2 ref_image_size must be {spec['ref_image_size']!r}")

        prims = [n for n in doc["nodes"] if n.get("type") == "PrimitiveInt"]
        if len(prims) != 1 or prims[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: expected unique active PrimitiveInt node")
        prim = prims[0]
        pwv = prim.get("widgets_values")
        if not isinstance(pwv, list) or len(pwv) < 2 or not _is_strict_int(pwv[0]) or pwv[0] != exp_len or pwv[1] != "fixed":
            raise ValueError(f"{name}: PrimitiveInt id={prim['id']} effective length={pwv!r} != [{exp_len}, 'fixed']")
        pwvn = prim.get("widgets_values_named")
        if (
            not isinstance(pwvn, dict)
            or set(pwvn) != {"value", "fixed"}
            or not _is_strict_int(pwvn["value"])
            or pwvn["value"] != exp_len
            or pwvn["fixed"] != "fixed"
        ):
            raise ValueError(f"{name}: PrimitiveInt id={prim['id']} widgets_values_named={pwvn!r} out of sync")

        links_by_id = {l[0]: l for l in doc["links"]}
        for label, target in (("Stage 1", s1), ("Stage 2", s2)):
            slot = next(
                ((i, inp.get("link")) for i, inp in enumerate(target.get("inputs") or []) if inp.get("name") == "length"),
                None,
            )
            if slot is None or slot[1] not in links_by_id:
                raise ValueError(
                    f"{name}: PrimitiveInt id={prim['id']} must wire INT length to {label} node {target['id']}"
                )
            link = links_by_id[slot[1]]
            if link[1] != prim["id"] or link[2] != 0 or link[3] != target["id"] or link[4] != slot[0] or link[5] != "INT":
                raise ValueError(
                    f"{name}: PrimitiveInt id={prim['id']} length link mismatch on {label}: {link!r}"
                )

        rns = [n for n in doc["nodes"] if n.get("type") == "RandomNoise" and n.get("mode", 0) == 0]
        rn_ids = {n["id"] for n in rns}
        noise_srcs = [
            links_by_id[inp["link"]][1]
            for n in doc["nodes"]
            if n.get("type") == "SamplerCustomAdvanced"
            for inp in (n.get("inputs") or [])
            if inp.get("name") == "noise" and inp.get("link") in links_by_id and links_by_id[inp["link"]][1] in rn_ids
        ]
        if len(rns) != 2 or len(noise_srcs) != 2 or len(set(noise_srcs)) != 2:
            raise ValueError(
                f"{name}: Flex double-sampling requires 2 active independent RandomNoise nodes wired to Stage 1 and Stage 2 "
                f"(got active={len(rns)}, noise_srcs={noise_srcs!r})"
            )
        rn_seeds = []
        for rn in rns:
            seed = rn["widgets_values"][0]
            if not _is_strict_int(seed):
                raise ValueError(f"{name}: RandomNoise id={rn['id']} seed={seed!r} must be strict int")
            rwvn = rn.get("widgets_values_named")
            if not isinstance(rwvn, dict) or not _is_strict_int(rwvn.get("noise_seed")) or rwvn.get("noise_seed") != seed:
                raise ValueError(
                    f"{name}: RandomNoise id={rn['id']} widgets_values_named['noise_seed']={rwvn!r} out of sync with {seed!r}"
                )
            rn_seeds.append(seed)
        if len(set(rn_seeds)) != 2:
            raise ValueError(
                f"{name}: Flex double-sampling Stage 1 and Stage 2 RandomNoise seeds must be distinct (got {rn_seeds!r})"
            )

    saves = [n for n in doc["nodes"] if n.get("type") == "SaveVideo"]
    if len(saves) != 1 or saves[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: expected unique active SaveVideo node")
    sv = saves[0]
    svwv = sv.get("widgets_values")
    svwvn = sv.get("widgets_values_named")
    if not isinstance(svwv, list) or not svwv or svwv[0] != spec["save_prefix"]:
        raise ValueError(f"{name}: SaveVideo filename_prefix={svwv!r} != {spec['save_prefix']!r}")
    if not isinstance(svwvn, dict) or svwvn.get("filename_prefix") != spec["save_prefix"]:
        raise ValueError(f"{name}: SaveVideo widgets_values_named['filename_prefix']={svwvn!r} != {spec['save_prefix']!r}")

    required_note = [
        spec["transformer"],
        spec["lora"],
        "Comfy-Org/MiniMax-H3",
        "QuantFunc INT4",
        "6 total steps",
        "lcm",
        H3_FLEX_SCHEDULER_TYPE,
        "6 / 7 / 8 / 9 / 10",
        spec["expected_note_mode"],
        spec["expected_note_qe"],
    ]
    if spec["double_sampling"]:
        required_note.extend(["3+3", "Stage 1 runs 3 steps", "remaining 3 steps", "跑 3 步", "剩余 3 步", "independent Stage 2 RandomNoise"])
    for token in required_note:
        if token not in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 missing {token!r}")
    stale_note = [
        "8 total steps",
        "8-step",
        "8 步",
        "quantfunc_int4_r64_base",
        "r64_base",
        "2+4",
        "Stage 1 runs 2 steps",
        "remaining 4 steps",
        "remaining 5 steps",
        "跑 2 步",
        "剩余 4 步",
        "res_multistep",
        "BasicScheduler",
        "ManualSigmas",
        "quality_enhance off",
    ]
    if not spec["double_sampling"]:
        stale_note.extend([
            "3+3",
            "Stage 1 runs 3 steps",
            "remaining 3 steps",
            "跑 3 步",
            "剩余 3 步",
        ])
    for stale in stale_note:
        if stale in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 contains stale {stale!r}")
    for wrong_sp in ("off", "balanced", "quality", "fast"):
        if wrong_sp != spec["sparse_attn"] and f"sparse_attn {wrong_sp}" in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 contains wrong mode 'sparse_attn {wrong_sp}'")
    for tok in ("saved as `int8`", "saved as `fast`", "本工作流预置 **`int8`**", "本工作流预置 **`fast`**"):
        if tok not in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 missing preset token {tok!r}")
    for stale in ("default `auto`", "kept `off` by default", "默认 `auto`", "默认关闭（**`off`**）"):
        if stale in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 contains stale default {stale!r}")


def _validate_all_samplers_res_multistep(name, doc):
    expected_sampler = _expected_sampler_name(name)
    sampler_hits = 0
    for node in doc["nodes"]:
        ntype = node.get("type") or ""
        nid = node.get("id")
        wv = node.get("widgets_values")
        wvn = node.get("widgets_values_named")
        if ntype == "KSampler":
            sampler_hits += 1
            if node.get("mode", 0) != 0:
                raise ValueError(f"{name}: KSampler node {nid} must be active (mode=0, got {node.get('mode')!r})")
            if not isinstance(wv, list) or len(wv) < 5:
                raise ValueError(f"{name}: KSampler node {nid} malformed/truncated widgets_values {wv!r}")
            if wv[4] != expected_sampler:
                raise ValueError(f"{name}: KSampler node {nid} sampler_name={wv[4]!r} != {expected_sampler!r}")
            if isinstance(wvn, dict) and "sampler_name" in wvn and wvn["sampler_name"] != expected_sampler:
                raise ValueError(
                    f"{name}: KSampler node {nid} widgets_values_named['sampler_name']="
                    f"{wvn['sampler_name']!r} != {expected_sampler!r}"
                )
        elif ntype == "KSamplerSelect":
            sampler_hits += 1
            if node.get("mode", 0) != 0:
                raise ValueError(f"{name}: KSamplerSelect node {nid} must be active (mode=0, got {node.get('mode')!r})")
            if not isinstance(wv, list) or len(wv) < 1:
                raise ValueError(f"{name}: KSamplerSelect node {nid} malformed/truncated widgets_values {wv!r}")
            if wv[0] != expected_sampler:
                raise ValueError(f"{name}: KSamplerSelect node {nid} sampler_name={wv[0]!r} != {expected_sampler!r}")
            if isinstance(wvn, dict) and "sampler_name" in wvn and wvn["sampler_name"] != expected_sampler:
                raise ValueError(
                    f"{name}: KSamplerSelect node {nid} widgets_values_named['sampler_name']="
                    f"{wvn['sampler_name']!r} != {expected_sampler!r}"
                )
        elif ntype == "MarkdownNote" and not name.startswith("QuantFunc-MiniMaxH3-Image-"):
            note_text = json.dumps(wv) + json.dumps(wvn)
            if "euler" in note_text.lower():
                raise ValueError(f"{name}: MarkdownNote node {nid} contains stale 'euler' reference")
    if sampler_hits < 1:
        raise ValueError(f"{name}: workflow contains zero KSampler/KSamplerSelect nodes")


def _validate_all_seeds_randomize(name, doc):
    seed_hits = 0
    for node in doc["nodes"]:
        ntype = node.get("type") or ""
        nid = node.get("id")
        wv = node.get("widgets_values")
        wvn = node.get("widgets_values_named")
        if ntype in ("KSampler", "RandomNoise"):
            seed_hits += 1
            if not isinstance(wv, list) or len(wv) < 2:
                raise ValueError(f"{name}: {ntype} node {nid} malformed widgets_values {wv!r}")
            if wv[1] != "randomize":
                raise ValueError(
                    f"{name}: {ntype} node {nid} control_after_generate={wv[1]!r} != 'randomize'"
                )
            if isinstance(wvn, dict) and "control_after_generate" in wvn and wvn["control_after_generate"] != "randomize":
                raise ValueError(
                    f"{name}: {ntype} node {nid} widgets_values_named['control_after_generate']="
                    f"{wvn['control_after_generate']!r} != 'randomize'"
                )
    if seed_hits < 1:
        raise ValueError(f"{name}: workflow contains zero KSampler/RandomNoise seed nodes")


_BILINGUAL_NOTE_REQUIRED_TOKENS = (
    "Usage (English)",
    "Best Quality Tips (English)",
    "用法说明（中文）",
    "实现最佳画质建议（中文）",
    "attention_backend",
    "int8",
    "fp16",
    "quality_enhance",
    "sparse_attn",
)
_VIDEO_CACHE_NOTE_TOKENS = ("block_cache", "step_cache", "0.0")
_H3_480P_NOTE_TOKENS = ("480p", "single-stage", "double-sampling", "单采", "双采")
_H3_QE_SCENE_TOKENS = (
    "enabled (`ON`) by default",
    "本工作流默认已**开启**（`ON`）",
    "calm dialogue",
    "action",
    "文戏",
    "武戏",
)
_BROKEN_CJK_BOLD_RE = re.compile(r"\*\*[^\n*]*[（(][^\n*]*[）)]\*\*(?=\w)")
_H3_QE_STALE_DEFAULT_OFF_TOKENS = ("`OFF` (default)", "默认关闭")
_H3_REF2VA_COMBAT_TOKENS = (
    "combat / fighting scenes",
    "set `sparse_attn` to `off`",
    "balance speed vs. quality",
    "打斗场景",
    "稀疏注意力（`sparse_attn`）调到 **`off`**",
    "自行测试与平衡",
)
_DOCS_REQUIRED_TOKENS = (
    "480p",
    "single-stage",
    "double-sampling",
    "单采",
    "双采",
    "enable `quality_enhance` by default",
    "默认开启 `quality_enhance`",
    "calm dialogue",
    "action",
    "文戏",
    "武戏",
    "attention_backend",
    "int8",
    "fp16",
    "quality_enhance",
    "sparse_attn",
    "block_cache",
    "step_cache",
    "LTX-2.5",
    "MiniMax-H3",
)
_DOCS_STALE_QE_OFF_TOKENS = ("disable `quality_enhance` by default", "默认关闭 `quality_enhance`")
_DOCS_PLAIN_RE = re.compile(r"(?<![\d.])0\.\d+\b(?!\.)|\d\s*%|\bquality`? option", re.I)


def _validate_bilingual_usage_and_quality_notes(name, doc, loaders):
    """Ensure every shipped workflow carries clean bilingual (EN + ZH) usage & best-quality tuning notes."""
    note = next((n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote"), None)
    if note is None:
        raise ValueError(f"{name}: missing MarkdownNote id=1")
    wv = note.get("widgets_values")
    if not isinstance(wv, list) or not wv or not isinstance(wv[0], str):
        raise ValueError(f"{name}: MarkdownNote id=1 missing widgets_values[0] text")
    text = wv[0]
    wvn = note.get("widgets_values_named")
    if isinstance(wvn, dict) and "text" in wvn and wvn["text"] != text:
        raise ValueError(f"{name}: MarkdownNote id=1 widgets_values_named['text'] out of sync")
    if "**开启（`ON`）**" in text or _BROKEN_CJK_BOLD_RE.search(text):
        raise ValueError(f"{name}: MarkdownNote id=1 contains broken CommonMark CJK bold formatting")
    for tok in _BILINGUAL_NOTE_REQUIRED_TOKENS:
        if tok not in text:
            raise ValueError(f"{name}: MarkdownNote id=1 missing bilingual/quality token {tok!r}")
    banned = bt.term_hits(text) + bt.mode_id_hits(text) + bt.desc_hits(text, set(), bt.NOTE_PARTS, set())
    if banned:
        raise ValueError(f"{name}: MarkdownNote id=1 contains banned/inner-vocab terms {banned!r}")
    has_caches = any("block_cache" in named and "step_cache" in named for _node, named in loaders)
    if has_caches:
        for cache_tok in _VIDEO_CACHE_NOTE_TOKENS:
            if cache_tok not in text:
                raise ValueError(f"{name}: MarkdownNote id=1 missing video cache token {cache_tok!r}")
    else:
        for cache_tok in ("block_cache", "step_cache"):
            if cache_tok in text:
                raise ValueError(
                    f"{name}: MarkdownNote id=1 mentions {cache_tok!r} even though its loader has no cache widget"
                )
    if name.startswith("QuantFunc-MiniMaxH3-") and not name.startswith("QuantFunc-MiniMaxH3-Image-"):
        for h3_tok in _H3_480P_NOTE_TOKENS:
            if h3_tok not in text:
                raise ValueError(
                    f"{name}: MiniMax-H3 MarkdownNote id=1 missing 480p single/double-sampling guidance {h3_tok!r}"
                )
        for qe_tok in _H3_QE_SCENE_TOKENS:
            if qe_tok not in text:
                raise ValueError(
                    f"{name}: MiniMax-H3 MarkdownNote id=1 missing quality_enhance scene guidance {qe_tok!r}"
                )
        if name.startswith("QuantFunc-MiniMaxH3-ref2va"):
            for combat_tok in _H3_REF2VA_COMBAT_TOKENS:
                if combat_tok not in text:
                    raise ValueError(
                        f"{name}: MiniMax-H3 Ref2VA MarkdownNote id=1 missing combat sparse_attn off guidance {combat_tok!r}"
                    )


def _validate_doc_upscaler_guidance(doc_name, text):
    """Validate direct H3 neural upscaler download URL and placement folder across shipped docs."""
    for req_upscaler_tok in (
        H3_NEURAL_UPSCALER_FILE,
        H3_NEURAL_UPSCALER_URL,
        "ComfyUI/models/latent_upscale_models/",
    ):
        if req_upscaler_tok not in text:
            raise ValueError(f"{doc_name}: missing neural upscaler guidance token {req_upscaler_tok!r}")


def _validate_docs_bilingual_and_guidance(doc_name, text):
    """Validate README.md / docs/USER_GUIDE.md bilingual guidance, video-scoped cache tips, and clean wording."""
    for tok in _DOCS_REQUIRED_TOKENS:
        if tok not in text:
            raise ValueError(f"{doc_name}: missing required guidance token {tok!r}")
    for stale_off in _DOCS_STALE_QE_OFF_TOKENS:
        if stale_off in text:
            raise ValueError(f"{doc_name}: contains stale quality_enhance default-off wording {stale_off!r}")
    qe_paras = [p for p in re.split(r"\n\s*\n", text) if "quality_enhance" in p]
    video_scoped_cache = any(
        ("block_cache" in p and "step_cache" in p and "LTX-2.5" in p and "MiniMax-H3" in p
         and "video loaders" in p.lower() and "视频加载器" in p)
        for p in qe_paras
    )
    if not video_scoped_cache:
        raise ValueError(
            f"{doc_name}: block_cache/step_cache guidance must explicitly scope to video loaders (LTX-2.5 & MiniMax-H3) in EN+ZH"
        )
    all_h3_wfs = sorted(set(H3_LIGHTX2V_4STEP_SPECS) | set(H3_FLEX_6STEP_SPECS))
    for h3_wf in all_h3_wfs:
        needle = f"`{h3_wf}`" if doc_name == "docs/USER_GUIDE.md" else h3_wf
        row = next((ln for ln in text.splitlines() if needle in ln), "")
        if "`attention_backend` int8, `sparse_attn` fast, `quality_enhance` on" not in row:
            raise ValueError(f"{doc_name}: {h3_wf} row must document int8 + fast + quality_enhance on")
        if "r64_base" in row:
            raise ValueError(f"{doc_name}: {h3_wf} row contains stale 'r64_base'")
        if "official `INT8 ConvRot`" not in row:
            raise ValueError(f"{doc_name}: {h3_wf} row must document official `INT8 ConvRot`")
        if h3_wf in H3_FLEX_6STEP_SPECS:
            if "`lcm` + `QuantFuncH3FlexScheduler`" not in row or "6/7/8/9/10" not in row or "ManualSigmas" in row:
                raise ValueError(
                    f"{doc_name}: {h3_wf} row must document `lcm` + `QuantFuncH3FlexScheduler` with 6/7/8/9/10 (not stale ManualSigmas)"
                )
        if h3_wf in H3_LIGHTX2V_4STEP_SPECS:
            if (
                "LightX2V 4-step LoRA" not in row
                or "`res_multistep` + `BasicScheduler`" not in row
                or any(bad in row for bad in (H3_FLEX_SCHEDULER_TYPE, "two_stage_sharp", "lcm", "8-step", "8 steps", "3+5", "5 steps", "2+2", "2 steps at"))
                or (not H3_LIGHTX2V_4STEP_SPECS[h3_wf]["double_sampling"] and "3 steps" in row)
            ):
                raise ValueError(
                    f"{doc_name}: {h3_wf} row must document LightX2V 4-step LoRA + `res_multistep` + `BasicScheduler` (not stale 8-step/lcm)"
                )
            if H3_LIGHTX2V_4STEP_SPECS[h3_wf]["double_sampling"]:
                exp_s1_str = "672x384" if "fl2va" in h3_wf else "896x512"
                if "1+3" not in row or f"1 step at {exp_s1_str}" not in row or "3 steps at 1344x768" not in row:
                    raise ValueError(
                        f"{doc_name}: {h3_wf} row must document 1+3 split with 1 step at {exp_s1_str} and 3 steps at 1344x768"
                    )
        if h3_wf in H3_FLEX_6STEP_SPECS and H3_FLEX_6STEP_SPECS[h3_wf]["double_sampling"]:
            exp_s1_str = "672x384" if "fl2va" in h3_wf else "896x512"
            if "3+3" not in row or "2+4" in row:
                raise ValueError(f"{doc_name}: {h3_wf} row must document 3+3 split (not stale 2+4)")
            if (
                f"3 steps at {exp_s1_str}" not in row
                or "and 3 steps at 1344x768" not in row
                or "2 steps at " in row
                or "4 steps at " in row
            ):
                raise ValueError(
                    f"{doc_name}: {h3_wf} row must document 3 steps at {exp_s1_str} and 3 steps at 1344x768 (not stale 2/4 steps or 640x640/960x960)"
                )
        if "double-sampling" in h3_wf:
            exp_s1_str = "672x384" if "fl2va" in h3_wf else "896x512"
            exp_ratio_tok = "2.0x" if "fl2va" in h3_wf else "1.5x"
            for req_d in ("768p 16:9", exp_s1_str, "1344x768", exp_ratio_tok, "nearest-exact", "QuantFuncH3LatentUpscale"):
                if req_d not in row:
                    raise ValueError(f"{doc_name}: {h3_wf} row missing {req_d!r}")
            for bad_d in ("720p 1:1", "640x640", "960x960", FORBIDDEN_CAS_NODE_TYPE):
                if bad_d in row:
                    raise ValueError(f"{doc_name}: {h3_wf} row contains stale {bad_d!r}")
            if "fl2va" in h3_wf and "896x512" in row:
                raise ValueError(f"{doc_name}: {h3_wf} row contains stale '896x512' (FL2VA double-sampling is 2.0x 672x384)")
    _validate_doc_upscaler_guidance(doc_name, text)
    if FORBIDDEN_CAS_NODE_TYPE in text:
        raise ValueError(f"{doc_name}: must not document removed node {FORBIDDEN_CAS_NODE_TYPE!r}")
    if doc_name == "README.md":
        for attr_tok in ("LBH-123-AI", "MIT License", "Apache-2.0"):
            if attr_tok not in text:
                raise ValueError(f"{doc_name}: missing third-party attribution token {attr_tok!r}")
    if "QuantFunc Video Resolution" not in text or "QuantFuncVideoResolution" not in text:
        raise ValueError(f"{doc_name}: must document QuantFunc Video Resolution (QuantFuncVideoResolution)")
    for lineno, line in enumerate(text.splitlines(), 1):
        if all(t in line for t in ("480p", "720p", "1080p")):
            if not ("320p" in line and "768p" in line):
                raise ValueError(
                    f"{doc_name}: line {lineno} mentions 480p/720p/1080p without 320p and 768p: {line!r}"
                )
    if doc_name == "docs/USER_GUIDE.md":
        ltx_row = next((ln for ln in text.splitlines() if "`QuantFunc-LTX25-t2v.json`" in ln), "")
        if "`attention_backend` int8, `sparse_attn` fast" not in ltx_row:
            raise ValueError(f"{doc_name}: QuantFunc-LTX25-t2v.json row must document int8 + fast preset")
        if "model_family" in text:
            raise ValueError(f"{doc_name}: must not document removed model_family dropdown")
        for video_tip in ("LTX-2.5 and MiniMax-H3", "LTX-2.5 与 MiniMax-H3"):
            if video_tip not in text:
                raise ValueError(f"{doc_name}: missing unified video preset mention {video_tip!r}")
    for p in qe_paras:
        m = _DOCS_PLAIN_RE.search(p)
        if m:
            raise ValueError(f"{doc_name}: quality_enhance paragraph carries disallowed plain pattern {m.group(0)!r}")
        banned = bt.term_hits(p) + bt.mode_id_hits(p) + bt.desc_hits(p, set(), bt.NOTE_PARTS, set())
        if banned:
            raise ValueError(f"{doc_name}: quality_enhance paragraph carries banned/NOTE_PARTS terms {banned!r}")
    if "refs_speedup" not in text:
        raise ValueError(f"{doc_name}: must document Loader refs_speedup switch")


def _check_loader_clip_vae_models(name, doc, expected_models):
    for node_type, want_dir, want_name in expected_models:
        node = next((n for n in doc["nodes"] if n.get("type") == node_type and n.get("mode", 0) == 0), None)
        if node is None:
            raise ValueError(f"{name}: missing active {node_type}")
        models = (node.get("properties") or {}).get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(f"{name}: {node_type} missing properties.models download list")
        entry = next((m for m in models if isinstance(m, dict) and m.get("name") == want_name), None)
        if entry is None:
            raise ValueError(f"{name}: {node_type} properties.models missing {want_name!r}")
        if entry.get("directory") != want_dir:
            raise ValueError(f"{name}: {node_type} properties.models directory={entry.get('directory')!r} != {want_dir!r}")
        url = entry.get("url", "")
        if not isinstance(url, str) or not url.startswith("https://huggingface.co/") or "/resolve/main/" not in url:
            raise ValueError(f"{name}: {node_type} properties.models invalid HF resolve URL {url!r}")


def _validate_h3_image(name, doc, loaders):
    h3_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncH3ImageLoader"]
    if not h3_loaders:
        raise ValueError(f"{name}: missing QuantFuncH3ImageLoader")
    for _n, vals in h3_loaders:
        if vals.get("sparse_attn") != "off":
            raise ValueError(f"{name}: H3-Image loader sparse_attn={vals.get('sparse_attn')!r} != 'off'")
        if vals.get("quality_enhance") is not True:
            raise ValueError(f"{name}: H3-Image loader quality_enhance={vals.get('quality_enhance')!r} is not True")
        if vals.get("pinned_memory") is not False:
            raise ValueError(f"{name}: H3-Image loader pinned_memory={vals.get('pinned_memory')!r} is not False")

    _check_loader_clip_vae_models(name, doc, (
        ("QuantFuncH3ImageLoader", "diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors"),
        ("CLIPLoader", "text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        ("QuantFuncH3VAE", "vae", "minimax_h3_image_vae_fp16.safetensors"),
    ))
    if any(n.get("type") == "VAELoader" for n in doc["nodes"]):
        raise ValueError(f"{name}: H3-Image workflow must use QuantFuncH3VAE instead of stock VAELoader")
    qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3VAE"]
    if len(qf_vaes) != 1:
        raise ValueError(f"{name}: expected 1 QuantFuncH3VAE node, got {len(qf_vaes)}")
    _validate_quantfunc_h3_vae_node(name, qf_vaes[0], "minimax_h3_image_vae_fp16.safetensors")
    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    note_text = note["widgets_values"][0]
    nwvn = note.get("widgets_values_named")
    if isinstance(nwvn, dict) and nwvn.get("text") != note_text:
        raise ValueError(f"{name}: H3-Image MarkdownNote id=1 widgets_values_named['text'] out of sync")
    if "QuantFuncH3VAE" not in note_text or "VAELoader" in note_text:
        raise ValueError(f"{name}: H3-Image MarkdownNote id=1 must reference QuantFuncH3VAE (not VAELoader)")
    if "QuantFunc Fast VAE" not in note_text or "QuantFunc MiniMax-H3 VAE" in note_text:
        raise ValueError(
            f"{name}: H3-Image MarkdownNote id=1 must reference 'QuantFunc Fast VAE' (not 'QuantFunc MiniMax-H3 VAE')"
        )
    clip_node = next(n for n in doc["nodes"] if n.get("type") == "CLIPLoader")
    if clip_node.get("widgets_values", [None, None])[1] != "minimax":
        raise ValueError(f"{name}: H3-Image CLIPLoader type != 'minimax'")
    cond = next((n for n in doc["nodes"] if n.get("type") == "MiniMaxH3ImageConditioning" and n.get("mode", 0) == 0), None)
    if cond is None:
        raise ValueError(f"{name}: missing active MiniMaxH3ImageConditioning")
    if "-edit" in name:
        li = next((n for n in doc["nodes"] if n.get("type") == "LoadImage" and n.get("mode", 0) == 0), None)
        if li is None:
            raise ValueError(f"{name}: edit workflow missing LoadImage")
        img_inp = next((i for i in (cond.get("inputs") or []) if i.get("name") == "images.image_1"), None)
        if img_inp is None or img_inp.get("link") is None:
            raise ValueError(f"{name}: MiniMaxH3ImageConditioning.images.image_1 must be wired in edit workflow")
        if "<Picture 1>" not in str((cond.get("widgets_values") or [""])[0]):
            raise ValueError(f"{name}: edit prompt must reference <Picture 1>")

    samplers = [n for n in doc["nodes"] if n.get("type") == "KSampler" and n.get("mode", 0) == 0]
    if not samplers:
        raise ValueError(f"{name}: H3-Image workflow missing active KSampler")
    for ks in samplers:
        kwv = ks.get("widgets_values") or []
        if len(kwv) < 7 or kwv[2] != 6 or float(kwv[3]) != 1.0 or kwv[4] != "euler" or kwv[5] != "simple":
            raise ValueError(f"{name}: H3-Image KSampler mismatch: {kwv!r}")
    if not any(n.get("type") == "SaveImage" and n.get("mode", 0) == 0 for n in doc["nodes"]):
        raise ValueError(f"{name}: H3-Image workflow missing SaveImage")


def _validate_moss_image(name, doc, loaders):
    moss_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncMOSSImageLoader"]
    if not moss_loaders:
        raise ValueError(f"{name}: missing QuantFuncMOSSImageLoader")
    for _n, vals in moss_loaders:
        if vals.get("sparse_attn") != "off":
            raise ValueError(f"{name}: MOSS-Image loader sparse_attn={vals.get('sparse_attn')!r} != 'off'")
        if vals.get("quality_enhance") is not True:
            raise ValueError(f"{name}: MOSS-Image loader quality_enhance={vals.get('quality_enhance')!r} is not True")
        if vals.get("pinned_memory") is not False:
            raise ValueError(f"{name}: MOSS-Image loader pinned_memory={vals.get('pinned_memory')!r} is not False")

    _check_loader_clip_vae_models(name, doc, (
        ("QuantFuncMOSSImageLoader", "diffusion_models", "moss_image_sft_int8_convrot.safetensors"),
        ("CLIPLoader", "text_encoders", "qwen3.5_9b_w4a8_gptq.safetensors"),
        ("VAELoader", "vae", "flux2-vae.safetensors"),
    ))
    clip_node = next(n for n in doc["nodes"] if n.get("type") == "CLIPLoader")
    if clip_node.get("widgets_values", [None, None])[1] != "moss_image":
        raise ValueError(f"{name}: MOSS-Image CLIPLoader type != 'moss_image'")
    empty = next((n for n in doc["nodes"] if n.get("type") == "EmptyFlux2LatentImage" and n.get("mode", 0) == 0), None)
    if empty is None or empty.get("widgets_values") != [1024, 1024, 1]:
        raise ValueError(f"{name}: MOSS-Image EmptyFlux2LatentImage invalid: {empty and empty.get('widgets_values')!r}")
    if "-edit" in name:
        li = next((n for n in doc["nodes"] if n.get("type") == "LoadImage" and n.get("mode", 0) == 0), None)
        encs = [n for n in doc["nodes"] if n.get("type") == "TextEncodeMOSSImageEdit" and n.get("mode", 0) == 0]
        if li is None or not encs:
            raise ValueError(f"{name}: MOSS-Image edit workflow missing LoadImage or TextEncodeMOSSImageEdit")
        for enc in encs:
            ewv = enc.get("widgets_values") or []
            if len(ewv) < 3 or ewv[1] not in ("ai-toolkit", "Moss-Image-Edit"):
                raise ValueError(f"{name}: TextEncodeMOSSImageEdit invalid edit_format: {ewv!r}")
            img_inp = next((i for i in (enc.get("inputs") or []) if i.get("name") == "images.image_1"), None)
            if img_inp is None or img_inp.get("link") is None:
                raise ValueError(f"{name}: TextEncodeMOSSImageEdit.images.image_1 must be wired")
    samplers = [n for n in doc["nodes"] if n.get("type") == "KSampler" and n.get("mode", 0) == 0]
    if not samplers:
        raise ValueError(f"{name}: MOSS-Image workflow missing active KSampler")
    for ks in samplers:
        kwv = ks.get("widgets_values") or []
        if len(kwv) < 7 or kwv[2] != 20 or float(kwv[3]) != 3.0 or kwv[4] != "res_multistep" or kwv[5] != "simple":
            raise ValueError(f"{name}: MOSS-Image KSampler mismatch: {kwv!r}")
    if not any(n.get("type") == "SaveImage" and n.get("mode", 0) == 0 for n in doc["nodes"]):
        raise ValueError(f"{name}: MOSS-Image workflow missing SaveImage")


def _validate_visual_ref_slots(name, doc, cond_slots, *, require_parity=False):
    """Verify conditioning node visual reference slots wire to LoadImage and (for double-sampling) Stage 2 matches Stage 1."""
    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
    links_by_id = {l[0]: l for l in doc["links"]}
    stage_ref_srcs = []
    for cond_type, slot_names in cond_slots:
        cond_nodes = [n for n in doc["nodes"] if n.get("type") == cond_type and n.get("mode", 0) == 0]
        if not cond_nodes:
            raise ValueError(f"{name}: missing active conditioning node {cond_type} for visual reference parity")
        for cnode in cond_nodes:
            cin_by_name = {inp.get("name"): inp for inp in (cnode.get("inputs") or [])}
            cond_px_srcs = []
            for sname in slot_names:
                cinp = cin_by_name.get(sname)
                if cinp is None or cinp.get("link") is None or cinp["link"] not in links_by_id:
                    raise ValueError(f"{name}: {cond_type} id={cnode['id']} missing wired visual reference slot {sname!r}")
                src_id = links_by_id[cinp["link"]][1]
                src_node = nodes_by_id.get(src_id, {})
                if src_node.get("type") != "LoadImage":
                    raise ValueError(
                        f"{name}: {cond_type}.{sname} must wire from LoadImage, got {src_node.get('type')!r}"
                    )
                cond_px_srcs.append(src_id)
            stage_ref_srcs.append((cond_type, cnode["id"], cond_px_srcs))
    if require_parity and len(stage_ref_srcs) > 1:
        s1_type, _, s1_srcs = stage_ref_srcs[0]
        for s2_type, s2_id, s2_srcs in stage_ref_srcs[1:]:
            if s2_srcs != s1_srcs:
                raise ValueError(
                    f"{name}: {s2_type} id={s2_id} visual reference sources {s2_srcs!r} != {s1_type} sources {s1_srcs!r}"
                )
    return [entry[2] for entry in stage_ref_srcs]


def _validate_standalone_cond_select(name, doc, spec):
    """Validate an optional standalone QuantFuncConditionSelect node (wiring, widgets, and dynamic 1..16 slots)."""
    cs_nodes = [n for n in doc["nodes"] if n.get("type") == COND_SELECT_NODE_TYPE]
    if len(cs_nodes) != 1:
        raise ValueError(f"{name}: expected unique {COND_SELECT_NODE_TYPE} node, got {len(cs_nodes)}")
    cs = cs_nodes[0]
    if cs.get("mode", 0) != 0:
        raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE} id={cs['id']} must be active (mode=0)")

    props = cs.get("properties")
    if not isinstance(props, dict) or props.get("Node name for S&R") != COND_SELECT_NODE_TYPE:
        raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE} id={cs['id']} S&R property mismatch")

    expected_wv = spec["expected_widgets"]
    wv = cs.get("widgets_values")
    if not isinstance(wv, list) or len(wv) != len(COND_SELECT_WIDGET_KEYS):
        raise ValueError(f"{name}: malformed {COND_SELECT_NODE_TYPE} widgets_values {wv!r}")
    for idx, (key, exp) in enumerate(zip(COND_SELECT_WIDGET_KEYS, expected_wv)):
        got = wv[idx]
        if isinstance(exp, bool):
            if got is not exp:
                raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE}.{key}={got!r} != {exp!r}")
        elif isinstance(exp, int):
            if not _is_strict_int(got) or got != exp:
                raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE}.{key}={got!r} != {exp!r}")
        elif isinstance(exp, float):
            if not _is_finite_number(got) or float(got) != exp:
                raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE}.{key}={got!r} != {exp!r}")
        else:
            if got != exp:
                raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE}.{key}={got!r} != {exp!r}")

    wvn = cs.get("widgets_values_named")
    expected_wvn = dict(zip(COND_SELECT_WIDGET_KEYS, expected_wv))
    if not isinstance(wvn, dict) or set(wvn) != set(COND_SELECT_WIDGET_KEYS):
        raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE} widgets_values_named keys invalid: {wvn!r}")
    for key, exp in expected_wvn.items():
        got = wvn[key]
        if isinstance(exp, bool):
            ok = got is exp
        elif isinstance(exp, int):
            ok = _is_strict_int(got) and got == exp
        elif isinstance(exp, float):
            ok = _is_finite_number(got) and float(got) == exp
        else:
            ok = got == exp
        if not ok:
            raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE} widgets_values_named[{key!r}]={got!r} != {exp!r}")

    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
    links_by_id = {l[0]: l for l in doc["links"]}
    model_edges = [(l[1], l[3]) for l in doc["links"] if l[5] == "MODEL"]
    cs_id = cs["id"]

    upstreams = [n for n in doc["nodes"] if n.get("type") == spec["upstream_type"] and n.get("mode", 0) == 0]
    if len(upstreams) != 1:
        raise ValueError(f"{name}: expected unique active {spec['upstream_type']} upstream of {COND_SELECT_NODE_TYPE}")
    up_id = upstreams[0]["id"]
    if [src for src, dst in model_edges if dst == cs_id] != [up_id]:
        raise ValueError(
            f"{name}: {COND_SELECT_NODE_TYPE} id={cs_id} MODEL input must wire exclusively from {spec['upstream_type']} id={up_id}"
        )
    if [dst for src, dst in model_edges if src == up_id] != [cs_id]:
        raise ValueError(
            f"{name}: {spec['upstream_type']} id={up_id} MODEL output must wire exclusively to {COND_SELECT_NODE_TYPE} id={cs_id} (no bypass)"
        )

    consumers = [n for n in doc["nodes"] if n.get("type") in spec["consumer_types"] and n.get("mode", 0) == 0]
    if not consumers:
        raise ValueError(f"{name}: missing active MODEL consumers {spec['consumer_types']!r} downstream of {COND_SELECT_NODE_TYPE}")
    for consumer in consumers:
        cid = consumer["id"]
        in_srcs = [src for src, dst in model_edges if dst == cid]
        if in_srcs != [cs_id]:
            raise ValueError(
                f"{name}: {consumer['type']} id={cid} MODEL input must wire exclusively from {COND_SELECT_NODE_TYPE} id={cs_id} (no bypass), got {in_srcs!r}"
            )

    cs_in_by_name = {}
    for inp in (cs.get("inputs") or []):
        sname = inp.get("name")
        if inp.get("widget") is None and sname not in COND_SELECT_ALLOWED_INPUT_NAMES:
            raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE} has unexpected input slot {sname!r}")
        cs_in_by_name[sname] = inp
    if "reference_pixels" not in cs_in_by_name:
        raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE} missing input slot 'reference_pixels'")
    wired_px_srcs = []
    for slot_name in COND_SELECT_PIXEL_SLOTS:
        inp = cs_in_by_name.get(slot_name)
        if inp is None:
            continue
        lid = inp.get("link")
        if lid is not None:
            src_id = links_by_id[lid][1]
            src_node = nodes_by_id[src_id]
            if src_node.get("type") != "LoadImage":
                raise ValueError(
                    f"{name}: {COND_SELECT_NODE_TYPE}.{slot_name} must wire from LoadImage, got {src_node.get('type')!r}"
                )
            wired_px_srcs.append(src_id)

    for cond_px_srcs in _validate_visual_ref_slots(name, doc, spec["cond_slots"]):
        if wired_px_srcs != cond_px_srcs:
            raise ValueError(
                f"{name}: {COND_SELECT_NODE_TYPE} reference_pixels sources {wired_px_srcs!r} != "
                f"conditioning visual reference sources {cond_px_srcs!r}"
            )

    _check_node_no_overlap(name, doc, cs)
    return cs


def _validate_cond_select(name, doc):
    """Enforce zero standalone QuantFuncConditionSelect across shipped Layout 6 workflows and refs_speedup note parity."""
    cs_nodes = [n for n in doc["nodes"] if n.get("type") == COND_SELECT_NODE_TYPE]
    if cs_nodes:
        raise ValueError(
            f"{name}: shipped workflow must not contain {COND_SELECT_NODE_TYPE} (use Loader refs_speedup instead)"
        )
    if name not in COND_SELECT_WORKFLOW_SPECS:
        return None
    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    ntext = note["widgets_values"][0]
    for tok in (
        "refs_speedup",
        "Reference Speedup",
        "参考条件加速",
        COND_SELECT_NODE_TYPE,
    ):
        if tok not in ntext:
            raise ValueError(f"{name}: MarkdownNote id=1 missing refs_speedup guidance token {tok!r}")
    return None


def validate_workflow(name, raw_text, loader_schemas):
    """Validate one shipped example workflow JSON against all plugin contracts."""
    if not isinstance(raw_text, str):
        raise ValueError(f"{name}: raw_text must be str")
    doc = json.loads(raw_text, object_pairs_hook=_no_duplicate_keys_hook)
    if not isinstance(doc, dict):
        raise ValueError(f"{name}: top-level JSON must be an object")

    _check_topology(name, doc)
    _check_hygiene(name, raw_text, doc)
    _validate_all_samplers_res_multistep(name, doc)
    _validate_all_seeds_randomize(name, doc)

    loaders = []
    for node in doc["nodes"]:
        ntype = node.get("type") or ""
        if ntype.startswith("QuantFunc") and ntype.endswith("Loader"):
            loaders.append((node, _validate_loader_node(name, node, loader_schemas)))
    if not loaders:
        raise ValueError(f"{name}: workflow contains zero QuantFunc*Loader nodes")

    _validate_bilingual_usage_and_quality_notes(name, doc, loaders)
    _validate_cond_select(name, doc)

    if name.startswith("QuantFunc-QwenImage21-"):
        _validate_qi21(name, doc, loaders)
    elif name.startswith("QuantFunc-LTX25-"):
        _validate_ltx25(name, doc, loaders)
    elif name.startswith("QuantFunc-MiniMaxH3-Image-"):
        _validate_h3_image(name, doc, loaders)
    elif name.startswith("QuantFunc-MOSS-Image-"):
        _validate_moss_image(name, doc, loaders)
    elif name.startswith("QuantFunc-MiniMaxH3-"):
        _validate_minimax_h3(name, raw_text, doc, loaders)
    return doc


class ExampleWorkflowsContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = load_loader_schemas()
        cls.raw_workflows = {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(WORKFLOW_DIR.glob("*.json"))
        }

    def _widget_index(self, cls_name, wname):
        return [k for k, _ in self.schemas[cls_name]["widgets"]].index(wname)

    def _mutate_doc(self, wf_name, mutator):
        doc = copy.deepcopy(json.loads(self.raw_workflows[wf_name]))
        mutator(doc)
        return json.dumps(doc, indent=2, ensure_ascii=False)

    def test_exact_20_example_workflows_exist_and_schemas_loaded(self):
        self.assertEqual(set(self.raw_workflows), EXPECTED_WORKFLOWS)
        self.assertEqual(
            set(self.schemas),
            {
                "QuantFuncLTXLoader",
                "QuantFuncKrea2Loader",
                "QuantFuncQwenImage21Loader",
                "QuantFuncH3Loader",
                "QuantFuncH3ImageLoader",
                "QuantFuncMOSSImageLoader",
            },
        )

    def test_all_20_shipped_workflows_pass_contract(self):
        h3_prefixes = []
        img_prefixes = []
        loader_count = 0
        minimax_h3_vae_files = []
        for wf_name, raw_text in sorted(self.raw_workflows.items()):
            with self.subTest(workflow=wf_name):
                doc = validate_workflow(wf_name, raw_text, self.schemas)
                self.assertIsInstance(doc, dict)
                wf_loaders = [
                    n for n in doc["nodes"]
                    if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
                ]
                self.assertTrue(wf_loaders, f"{wf_name} missing QuantFunc loader")
                for lnode in wf_loaders:
                    loader_count += 1
                    self.assertIs(lnode["widgets_values"][-1], False, f"{wf_name} node {lnode['id']}")
                if wf_name.startswith("QuantFunc-MiniMaxH3-"):
                    vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3VAE" and n.get("mode", 0) == 0]
                    self.assertEqual(len(vaes), 1, wf_name)
                    minimax_h3_vae_files.append((wf_name, vaes[0]["widgets_values"][0]))
                if wf_name.startswith("QuantFunc-MiniMaxH3-") and not wf_name.startswith("QuantFunc-MiniMaxH3-Image-"):
                    save = next(n for n in doc["nodes"] if n.get("type") == "SaveVideo")
                    prefix = save["widgets_values"][0]
                    wvn = save.get("widgets_values_named")
                    if isinstance(wvn, dict) and "filename_prefix" in wvn:
                        self.assertEqual(wvn["filename_prefix"], prefix)
                    h3_prefixes.append(prefix)
                elif wf_name.startswith(("QuantFunc-MiniMaxH3-Image-", "QuantFunc-MOSS-Image-")):
                    save = next(n for n in doc["nodes"] if n.get("type") == "SaveImage")
                    img_prefixes.append(save["widgets_values"][0])
        self.assertGreaterEqual(loader_count, 21)
        self.assertEqual(len(minimax_h3_vae_files), 10)
        video_vaes = [(w, v) for w, v in minimax_h3_vae_files if "Image-" not in w]
        self.assertEqual(len(video_vaes), 8)
        self.assertTrue(all(v == H3_VIDEO_VAE_FILE for _, v in video_vaes), video_vaes)
        self.assertEqual(len(h3_prefixes), 8)
        self.assertEqual(len(set(h3_prefixes)), 8, f"Duplicate MiniMax-H3 SaveVideo prefixes: {h3_prefixes!r}")
        self.assertEqual(len(img_prefixes), 4)
        self.assertEqual(len(set(img_prefixes)), 4, f"Duplicate MOSS/H3-Image SaveImage prefixes: {img_prefixes!r}")

    def test_loader_plugin_defaults_all_pinned_memory_false(self):
        src = (PLUGIN / "__init__.py").read_text(encoding="utf-8")
        self.assertNotIn("_PINNED_MEMORY_INPUT_LTX", src)
        tree = ast.parse(src)
        classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        for cls_name, schema in self.schemas.items():
            pm_spec = dict(schema["widgets"])["pinned_memory"]
            self.assertIs(pm_spec["default"], False, cls_name)
            cls_node = classes[cls_name]
            for item in cls_node.body:
                if isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "_DEFAULT_PINNED_MEMORY":
                            self.assertIs(ast.literal_eval(item.value), False, cls_name)
            load_fn = next(m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == "load")
            pos_args = load_fn.args.args
            defaults = load_fn.args.defaults
            arg_defaults = dict(zip(
                [a.arg for a in pos_args[len(pos_args) - len(defaults):]],
                defaults,
            ))
            self.assertIn("pinned_memory", arg_defaults, cls_name)
            self.assertIs(ast.literal_eval(arg_defaults["pinned_memory"]), False, cls_name)

    # ── Negative / Mutation Arms ───────────────────────────────────────────────

    def test_mutation_qf_layout_2_rejected(self):
        for bad_layout in (2, 3, 4, 5):
            with self.subTest(bad_layout=bad_layout):
                def m(doc, lay=bad_layout):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    loader["properties"]["qf_layout"] = lay

                raw = self._mutate_doc("QuantFunc-MiniMaxH3-fl2va-4step.json", m)
                with self.assertRaisesRegex(ValueError, "qf_layout"):
                    validate_workflow("QuantFunc-MiniMaxH3-fl2va-4step.json", raw, self.schemas)

        def m_ver(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
            loader["properties"]["qf_sol_version"] = 2

        raw_ver = self._mutate_doc("QuantFunc-MiniMaxH3-fl2va-4step.json", m_ver)
        with self.assertRaisesRegex(ValueError, "qf_sol_version"):
            validate_workflow("QuantFunc-MiniMaxH3-fl2va-4step.json", raw_ver, self.schemas)

        def m_stale_inp(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
            loader["inputs"].append({"name": "sol_start_percent", "type": "FLOAT", "link": None})

        raw_inp = self._mutate_doc("QuantFunc-MiniMaxH3-fl2va-4step.json", m_stale_inp)
        with self.assertRaisesRegex(ValueError, "stale input slot"):
            validate_workflow("QuantFunc-MiniMaxH3-fl2va-4step.json", raw_inp, self.schemas)

    def test_mutation_stale_attention_backend_rejected(self):
        attn_idx = self._widget_index("QuantFuncH3Loader", "attention_backend")
        for wf, bad in (("QuantFunc-MiniMaxH3-fl2va-4step.json", "sage"),
                        ("QuantFunc-MiniMaxH3-fl2va-4step.json", "auto"),
                        ("QuantFunc-MiniMaxH3-ref2va-4step.json", "auto"),
                        ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "auto"),
                        ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "auto"),
                        ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "auto"),
                        ("QuantFunc-MiniMaxH3-ref2va-flex-6step.json", "sage"),
                        ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "auto"),
                        ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "auto")):
            with self.subTest(wf=wf, bad=bad):
                def m(doc, b=bad):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    loader["widgets_values"][attn_idx] = b

                raw = self._mutate_doc(wf, m)
                with self.assertRaisesRegex(ValueError, "attention_backend"):
                    validate_workflow(wf, raw, self.schemas)
        for wf, loader_cls, bad in (("QuantFunc-Krea2-t2i.json", "QuantFuncKrea2Loader", "int8"),
                                    ("QuantFunc-QwenImage21-t2i.json", "QuantFuncQwenImage21Loader", "int8")):
            idx = self._widget_index(loader_cls, "attention_backend")
            with self.subTest(wf=wf, bad=bad):
                def m_img(doc, cls_n=loader_cls, i=idx, b=bad):
                    loader = next(n for n in doc["nodes"] if n["type"] == cls_n)
                    loader["widgets_values"][i] = b

                with self.assertRaisesRegex(ValueError, "attention_backend"):
                    validate_workflow(wf, self._mutate_doc(wf, m_img), self.schemas)

    def test_mutation_qi21_loader_dials_rejected(self):
        qi_wf = "QuantFunc-QwenImage21-t2i.json"
        cases = [
            ("sparse_attn", "balanced", "sparse_attn"),
            ("sparse_attn", "turbo", "sparse_attn"),
            ("quality_enhance", False, "quality_enhance"),
            ("pinned_memory", True, "pinned_memory"),
        ]
        for field, bad_val, err_pat in cases:
            with self.subTest(field=field, bad_val=bad_val):
                idx = self._widget_index("QuantFuncQwenImage21Loader", field)

                def m(doc, i=idx, v=bad_val):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
                    loader["widgets_values"][i] = v

                raw = self._mutate_doc(qi_wf, m)
                with self.assertRaisesRegex(ValueError, err_pat):
                    validate_workflow(qi_wf, raw, self.schemas)

        def m_layout4_len(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
            wv = loader["widgets_values"]
            loader["widgets_values"] = wv[:4] + [0.2, 0.9] + wv[4:]

        with self.assertRaisesRegex(ValueError, "widgets_values len"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, m_layout4_len), self.schemas)

    def test_mutation_qi21_lora_delete_bypass_wrong_file_strength_and_direct_link(self):
        qi_wf = "QuantFunc-QwenImage21-t2i.json"

        def delete_lora_rewire(doc):
            lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
            ks = next(n for n in doc["nodes"] if n["type"] == "KSampler")
            doc["nodes"] = [n for n in doc["nodes"] if n["id"] != lora["id"]]
            doc["links"] = [l for l in doc["links"] if l[1] != lora["id"] and l[3] != lora["id"]]
            doc["links"] = [l for l in doc["links"] if l[1] != loader["id"]]
            doc["links"].append([99, loader["id"], 0, ks["id"], 0, "MODEL"])
            doc["last_link_id"] = 99
            loader["outputs"][0]["links"] = [99]
            ks["inputs"][0]["link"] = 99

        with self.assertRaisesRegex(ValueError, "missing QuantFuncNativeLoRA"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, delete_lora_rewire), self.schemas)

        def bypass_lora(doc):
            next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")["mode"] = 4

        with self.assertRaisesRegex(ValueError, "active"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, bypass_lora), self.schemas)

        def wrong_lora_file(doc):
            next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")["widgets_values"][0] = "wrong.safetensors"

        with self.assertRaisesRegex(ValueError, "LoRA file"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, wrong_lora_file), self.schemas)

        def wrong_lora_strength(doc):
            next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")["widgets_values"][1] = 0.5

        with self.assertRaisesRegex(ValueError, "LoRA strength"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, wrong_lora_strength), self.schemas)

        def bypass_link_direct(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
            ks = next(n for n in doc["nodes"] if n["type"] == "KSampler")
            old_link = ks["inputs"][0]["link"]
            lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
            lora["outputs"][0]["links"] = []
            doc["links"] = [l for l in doc["links"] if l[0] != old_link]
            doc["links"].append([99, loader["id"], 0, ks["id"], 0, "MODEL"])
            doc["last_link_id"] = 99
            loader["outputs"][0]["links"].append(99)
            ks["inputs"][0]["link"] = 99

        with self.assertRaisesRegex(ValueError, "wire|bypass"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, bypass_link_direct), self.schemas)

    def test_mutation_qi21_ksampler_steps_and_sampler_rejected(self):
        qi_wf = "QuantFunc-QwenImage21-edit.json"

        def bad_steps(doc):
            next(n for n in doc["nodes"] if n["type"] == "KSampler")["widgets_values"][2] = 25

        with self.assertRaisesRegex(ValueError, "steps"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, bad_steps), self.schemas)

        def bad_sampler(doc):
            next(n for n in doc["nodes"] if n["type"] == "KSampler")["widgets_values"][4] = "euler"

        with self.assertRaisesRegex(ValueError, "sampler_name"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, bad_sampler), self.schemas)

    def test_mutation_qi21_transparent_rejects_lightning_lora_and_low_steps(self):
        wf = "QuantFunc-QwenImage21-t2i-transparent.json"

        # (a) Reject QuantFuncNativeLoRA and stock ComfyUI LoraLoader / LoraLoaderModelOnly
        for lora_type in ("QuantFuncNativeLoRA", "LoraLoader", "LoraLoaderModelOnly"):
            with self.subTest(case="forbidden_lora_type", lora_type=lora_type):
                def add_lora(doc, lt=lora_type):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
                    loader["outputs"][0]["links"] = [9]
                    for link in doc["links"]:
                        if link[0] == 2:
                            link[1] = 10
                    doc["links"].append([9, loader["id"], 0, 10, 0, "MODEL"])
                    doc["nodes"].append({
                        "id": 10,
                        "type": lt,
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": 9}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": [2]}],
                        "widgets_values": [QI21_LORA_FILE, 1.0],
                    })
                    doc["last_node_id"] = 10
                    doc["last_link_id"] = 9

                with self.assertRaisesRegex(ValueError, "must not attach LoRA"):
                    validate_workflow(wf, self._mutate_doc(wf, add_lora), self.schemas)

        # (b) Exact boundary steps=20 passes; steps=19, 6, float 25.0, bool True all rejected
        def exact_20_steps(doc):
            next(n for n in doc["nodes"] if n["type"] == "KSampler")["widgets_values"][2] = 20

        self.assertIsInstance(
            validate_workflow(wf, self._mutate_doc(wf, exact_20_steps), self.schemas),
            dict,
        )

        for bad_steps in (6, 19, 25.0, True):
            with self.subTest(case="bad_steps", bad_steps=bad_steps):
                def mut_steps(doc, s=bad_steps):
                    next(n for n in doc["nodes"] if n["type"] == "KSampler")["widgets_values"][2] = s

                with self.assertRaisesRegex(ValueError, "steps"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_steps), self.schemas)

        # (c) Truncated KSampler widgets_values len in (5, 6) rejected cleanly with ValueError
        for trunc_len in (5, 6):
            with self.subTest(case="truncated_kwv", trunc_len=trunc_len):
                def trunc_kwv(doc, n=trunc_len):
                    ks = next(x for x in doc["nodes"] if x["type"] == "KSampler")
                    ks["widgets_values"] = ks["widgets_values"][:n]

                with self.assertRaisesRegex(ValueError, "malformed KSampler widgets_values"):
                    validate_workflow(wf, self._mutate_doc(wf, trunc_kwv), self.schemas)

        # (d) Dual-write drift: widgets_values_named['steps'] disagrees or < 20 -> rejected
        for wvn_steps in (6, 19, 24, 25.0, True):
            with self.subTest(case="wvn_steps_drift", wvn_steps=wvn_steps):
                def mut_wvn_steps(doc, s=wvn_steps):
                    ks = next(x for x in doc["nodes"] if x["type"] == "KSampler")
                    ks["widgets_values_named"] = {"steps": s, "sampler_name": "res_multistep"}

                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wvn_steps), self.schemas)

        def valid_wvn_steps(doc):
            ks = next(x for x in doc["nodes"] if x["type"] == "KSampler")
            ks["widgets_values_named"] = {"steps": 25, "sampler_name": "res_multistep"}

        self.assertIsInstance(
            validate_workflow(wf, self._mutate_doc(wf, valid_wvn_steps), self.schemas),
            dict,
        )

        # (e) Indirect Loader -> intermediate node -> KSampler bypass rejected
        def indirect_model_node(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
            loader["outputs"][0]["links"] = [9]
            for link in doc["links"]:
                if link[0] == 2:
                    link[1] = 10
            doc["links"].append([9, loader["id"], 0, 10, 0, "MODEL"])
            doc["nodes"].append({
                "id": 10,
                "type": "ModelSamplingAuraFlow",
                "mode": 0,
                "inputs": [{"name": "model", "type": "MODEL", "link": 9}],
                "outputs": [{"name": "MODEL", "type": "MODEL", "links": [2]}],
                "widgets_values": [3.0],
            })
            doc["last_node_id"] = 10
            doc["last_link_id"] = 9

        with self.assertRaisesRegex(ValueError, "wire Loader -> KSampler directly"):
            validate_workflow(wf, self._mutate_doc(wf, indirect_model_node), self.schemas)

        # (f) Two-sampler graph where sampler 1 is direct but sampler 2 goes through intermediate node -> rejected
        def second_sampler_indirect(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
            ks1 = next(n for n in doc["nodes"] if n["type"] == "KSampler")
            loader["outputs"][0]["links"].append(9)
            doc["links"].append([9, loader["id"], 0, 10, 0, "MODEL"])
            doc["links"].append([10, 10, 0, 11, 0, "MODEL"])
            doc["nodes"].append({
                "id": 10,
                "type": "ModelSamplingAuraFlow",
                "mode": 0,
                "inputs": [{"name": "model", "type": "MODEL", "link": 9}],
                "outputs": [{"name": "MODEL", "type": "MODEL", "links": [10]}],
                "widgets_values": [3.0],
            })
            ks2 = copy.deepcopy(ks1)
            ks2["id"] = 11
            ks2["inputs"] = [
                {"name": "model", "type": "MODEL", "link": 10},
                {"name": "positive", "type": "CONDITIONING", "link": None},
                {"name": "negative", "type": "CONDITIONING", "link": None},
                {"name": "latent_image", "type": "LATENT", "link": None},
            ]
            ks2["outputs"] = [{"name": "LATENT", "type": "LATENT", "links": []}]
            doc["nodes"].append(ks2)
            doc["last_node_id"] = 11
            doc["last_link_id"] = 10

        with self.assertRaisesRegex(ValueError, "KSampler id=11.*wire Loader -> KSampler directly"):
            validate_workflow(wf, self._mutate_doc(wf, second_sampler_indirect), self.schemas)

    def test_mutation_all_families_res_multistep_and_sampler_boundaries_rejected(self):
        # (a) KSamplerSelect mutated to wrong sampler on non-Flex ("euler"/"lcm") and Flex 6-step ("res_multistep"/"euler").
        for wf, bad_sampler in (
            ("QuantFunc-LTX25-t2v.json", "euler"),
            ("QuantFunc-LTX25-t2v.json", "lcm"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "euler"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "lcm"),
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "euler"),
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "lcm"),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "lcm"),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "euler"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "euler"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "res_multistep"),
        ):
            with self.subTest(case="ksampler_select_wrong", wf=wf, bad_sampler=bad_sampler):
                def mut_select_wrong(doc, bs=bad_sampler):
                    n = next(x for x in doc["nodes"] if x["type"] == "KSamplerSelect")
                    n["widgets_values"][0] = bs
                with self.assertRaisesRegex(ValueError, "KSamplerSelect.*sampler_name"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_select_wrong), self.schemas)

        # (b) Krea2 KSampler mutated back to "euler" (single + both stage 1 and stage 2 of double).
        for wf, occ in (
            ("QuantFunc-Krea2-t2i.json", 0),
            ("QuantFunc-Krea2-t2i-double-sampling.json", 0),
            ("QuantFunc-Krea2-t2i-double-sampling.json", 1),
        ):
            with self.subTest(case="krea2_ksampler_euler", wf=wf, occ=occ):
                def mut_krea_euler(doc, idx=occ):
                    nodes = [x for x in doc["nodes"] if x["type"] == "KSampler"]
                    nodes[idx]["widgets_values"][4] = "euler"
                with self.assertRaisesRegex(ValueError, "KSampler.*sampler_name"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_krea_euler), self.schemas)

        # (c) Dual-write drift: widgets_values stays expected while widgets_values_named drifts.
        for wf, ntype, drift_val in (
            ("QuantFunc-Krea2-t2i.json", "KSampler", "euler"),
            ("QuantFunc-LTX25-t2v.json", "KSamplerSelect", "euler"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "KSamplerSelect", "res_multistep"),
        ):
            with self.subTest(case="wvn_sampler_drift", wf=wf):
                def mut_wvn_drift(doc, t=ntype, dv=drift_val):
                    n = next(x for x in doc["nodes"] if x["type"] == t)
                    n["widgets_values_named"] = {"sampler_name": dv}
                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wvn_drift), self.schemas)

        # (d) Non-QI-2.1 MarkdownNote referencing stale "euler" (in wv or wvn).
        for wf in (
            "QuantFunc-Krea2-t2i.json",
            "QuantFunc-LTX25-t2v.json",
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
        ):
            with self.subTest(case="note_stale_euler", wf=wf):
                def mut_note_euler(doc):
                    note = next(x for x in doc["nodes"] if x["type"] == "MarkdownNote")
                    note["widgets_values"][0] = note["widgets_values"][0] + "\nUse euler sampler."
                with self.assertRaisesRegex(ValueError, "MarkdownNote.*euler"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_note_euler), self.schemas)

        # (e) Bypassed sampler (mode=4) and truncated widgets_values cleanly raise ValueError (never IndexError).
        for wf, ntype in (
            ("QuantFunc-Krea2-t2i.json", "KSampler"),
            ("QuantFunc-LTX25-t2v.json", "KSamplerSelect"),
        ):
            with self.subTest(case="bypassed_sampler", wf=wf):
                def mut_bypass(doc, t=ntype):
                    next(x for x in doc["nodes"] if x["type"] == t)["mode"] = 4
                with self.assertRaisesRegex(ValueError, "active.*mode=0"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass), self.schemas)

            with self.subTest(case="truncated_sampler_wv", wf=wf):
                def mut_trunc(doc, t=ntype):
                    next(x for x in doc["nodes"] if x["type"] == t)["widgets_values"] = []
                with self.assertRaisesRegex(ValueError, "truncated widgets_values"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_trunc), self.schemas)

    def test_mutation_minimax_h3_sol_vae_and_stale_note_rejected(self):
        h3_wf = "QuantFunc-MiniMaxH3-ref2va-4step.json"

        def restore_sol_vae(doc):
            vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
            vae["widgets_values"][0] = "minimax_h3_sol_vae_int8_convrot.safetensors"
            vae["widgets_values_named"]["vae_name"] = "minimax_h3_sol_vae_int8_convrot.safetensors"

        with self.assertRaisesRegex(ValueError, "sol_vae"):
            validate_workflow(h3_wf, self._mutate_doc(h3_wf, restore_sol_vae), self.schemas)

        # All 4 LightX2V 4-step H3 workflows expect attention int8 + sparse_attn fast + quality_enhance on + block_cache 0.0
        for swf, sspec in sorted(H3_LIGHTX2V_4STEP_SPECS.items()):
            bad_bc = 0.03
            for field, bad_val in (
                ("sparse_attn", "balanced"),
                ("sparse_attn", "off"),
                ("step_cache", 0.05),
                ("block_cache", bad_bc),
                ("quality_enhance", False),
                ("audio_enhance", True),
                ("refs_speedup", False),
                ("pinned_memory", True),
            ):
                idx = self._widget_index("QuantFuncH3Loader", field)
                with self.subTest(wf=swf, field=field, bad_val=bad_val):
                    def mut_s(doc, i=idx, v=bad_val):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["widgets_values"][i] = v

                    with self.assertRaisesRegex(ValueError, field):
                        validate_workflow(swf, self._mutate_doc(swf, mut_s), self.schemas)

            for old_s, new_s in (
                ("attention int8.", "attention sage."),
                ("attention int8.", "attention auto."),
                ("sparse_attn fast", "sparse_attn balanced"),
                ("sparse_attn fast", "sparse_attn off"),
                (sspec["expected_note_qe"], "quality_enhance off"),
            ):
                with self.subTest(wf=swf, old=old_s, new=new_s):
                    def mut_snote(doc, o=old_s, n=new_s):
                        note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                        txt = note["widgets_values"][0].replace(o, n)
                        note["widgets_values"][0] = txt
                        if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                            note["widgets_values_named"]["text"] = txt

                    with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                        validate_workflow(swf, self._mutate_doc(swf, mut_snote), self.schemas)

    def test_mutation_minimax_h3_official_int8_lightx2v_4step_contracts_rejected(self):
        all_4step = sorted(H3_LIGHTX2V_4STEP_SPECS)
        single_4step = [w for w, s in H3_LIGHTX2V_4STEP_SPECS.items() if not s["double_sampling"]]
        double_4step = [w for w, s in H3_LIGHTX2V_4STEP_SPECS.items() if s["double_sampling"]]

        def _sync_note(doc, fn):
            note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
            new_txt = fn(note["widgets_values"][0])
            note["widgets_values"][0] = new_txt
            note["widgets_values_named"]["text"] = new_txt

        # 1. Transformer mismatch / bypass / duplicate loader
        xfm_idx = self._widget_index("QuantFuncH3Loader", "transformer")
        for wf in all_4step:
            other_base = (
                "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
                if "fl2va" in wf
                else "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
            )
            for bad_xfm in (
                "minimax_h3_fl2va_4step_quantfunc_int4_r128.safetensors",
                "minimax_h3_fl2va_quantfunc_int4_r64_base.safetensors",
                other_base,
            ):
                with self.subTest(case="wrong_transformer", wf=wf, bad_xfm=bad_xfm):
                    def mut_xfm(doc, x=bad_xfm):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["widgets_values"][xfm_idx] = x

                    with self.assertRaisesRegex(ValueError, "transformer"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_xfm), self.schemas)

            with self.subTest(case="bypass_loader", wf=wf):
                def mut_bypass_loader(doc):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "QuantFuncH3Loader"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_loader), self.schemas)

            with self.subTest(case="missing_loader", wf=wf):
                def mut_missing_loader(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    lid = loader["id"]
                    drop_lids = {l[0] for l in doc["links"] if l[1] == lid or l[3] == lid}
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != lid]
                    doc["links"] = [l for l in doc["links"] if l[0] not in drop_lids]
                    for n in doc["nodes"]:
                        for inp in n.get("inputs") or []:
                            if inp.get("link") in drop_lids:
                                inp["link"] = None

                with self.assertRaisesRegex(ValueError, r"zero QuantFunc\*Loader nodes"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_missing_loader), self.schemas)

            with self.subTest(case="duplicate_loader", wf=wf):
                def mut_dup_loader(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    nid1 = doc["last_node_id"] + 1
                    nid2 = nid1 + 1
                    lid = doc["last_link_id"] + 1
                    loader2 = copy.deepcopy(loader)
                    loader2["id"] = nid1
                    loader2["pos"] = [loader["pos"][0], loader["pos"][1] + 500]
                    loader2["outputs"][0]["links"] = [lid]
                    doc["nodes"].append(loader2)
                    doc["nodes"].append({
                        "id": nid2,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": []}],
                        "widgets_values": [3.0],
                    })
                    doc["links"].append([lid, nid1, 0, nid2, 0, "MODEL"])
                    doc["last_node_id"] = nid2
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "expected unique QuantFuncH3Loader, got 2"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_dup_loader), self.schemas)

        # 2. QuantFuncNativeLoRA missing / bypass / duplicate / wrong lora / wrong strength / wvn drift / properties.models / overlap
        for wf in all_4step:
            spec = H3_LIGHTX2V_4STEP_SPECS[wf]
            with self.subTest(case="lora_delete", wf=wf):
                def mut_del_lora(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    out_links = list(lora["outputs"][0]["links"])
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != lora["id"]]
                    doc["links"] = [l for l in doc["links"] if l[3] != lora["id"]]
                    for l in doc["links"]:
                        if l[1] == lora["id"]:
                            l[1] = loader["id"]
                    loader["outputs"][0]["links"] = out_links

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_del_lora), self.schemas)

            with self.subTest(case="lora_bypass", wf=wf):
                def mut_bypass_lora(doc):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA.*active"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_lora), self.schemas)

            with self.subTest(case="lora_duplicate", wf=wf):
                def mut_dup_lora(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    out_lids = list(lora["outputs"][0]["links"])
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    lora2 = copy.deepcopy(lora)
                    lora2["id"] = nid
                    lora2["inputs"][0]["link"] = lid
                    lora2["outputs"][0]["links"] = out_lids
                    lora["outputs"][0]["links"] = [lid]
                    for l in doc["links"]:
                        if l[0] in out_lids:
                            l[1] = nid
                    doc["links"].append([lid, lora["id"], 0, nid, 0, "MODEL"])
                    doc["nodes"].append(lora2)
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_dup_lora), self.schemas)

            wrong_turbo = (
                H3_LIGHTX2V_4STEP_SPECS["QuantFunc-MiniMaxH3-ref2va-4step.json"]["lora"]
                if "fl2va" in wf
                else H3_LIGHTX2V_4STEP_SPECS["QuantFunc-MiniMaxH3-fl2va-4step.json"]["lora"]
            )
            wrong_flex = (
                "flex_fl2av_adapter-qf-bf16.safetensors"
                if "fl2va" in wf
                else "flex_ref2av_adapter-qf-bf16.safetensors"
            )
            for bad_lora in (wrong_turbo, wrong_flex, "MysticXXX_MMH3-V1-qf.safetensors"):
                with self.subTest(case="lora_wrong_name", wf=wf, bad_lora=bad_lora):
                    def mut_lora_name(doc, ln=bad_lora):
                        lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                        lora["widgets_values"][0] = ln
                        lora["widgets_values_named"]["lora_name"] = ln

                    with self.assertRaisesRegex(ValueError, "lora_name"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_lora_name), self.schemas)

            for bad_str in (0.5, True):
                with self.subTest(case="lora_wrong_strength", wf=wf, bad_str=bad_str):
                    def mut_lora_str(doc, s=bad_str):
                        lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                        lora["widgets_values"][1] = s
                        lora["widgets_values_named"]["strength"] = s

                    with self.assertRaisesRegex(ValueError, "strength"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_lora_str), self.schemas)

            with self.subTest(case="lora_wvn_drift", wf=wf):
                def mut_lora_wvn(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    lora["widgets_values_named"]["strength"] = 0.8

                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_lora_wvn), self.schemas)

            with self.subTest(case="lora_truncated_wv", wf=wf):
                def mut_lora_trunc(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    lora["widgets_values"] = lora["widgets_values"][:1]

                with self.assertRaisesRegex(ValueError, "malformed"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_lora_trunc), self.schemas)

            for bad_models_case, mut_fn in (
                ("missing_models", lambda l: l["properties"].pop("models", None)),
                ("wrong_url", lambda l: l["properties"]["models"][0].__setitem__("url", "https://example.com/bad.safetensors")),
                ("wrong_dir", lambda l: l["properties"]["models"][0].__setitem__("directory", "diffusion_models")),
                ("wrong_name", lambda l: l["properties"]["models"][0].__setitem__("name", "other.safetensors")),
                ("extra_entry", lambda l: l["properties"]["models"].append(dict(l["properties"]["models"][0]))),
            ):
                with self.subTest(case=f"lora_{bad_models_case}", wf=wf):
                    def mut_lora_models(doc, fn=mut_fn):
                        lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                        fn(lora)

                    with self.assertRaisesRegex(ValueError, "properties\\.models"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_lora_models), self.schemas)

            with self.subTest(case="lora_overlap_detected", wf=wf):
                def mut_lora_overlap(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    lora["pos"] = list(loader["pos"])

                with self.assertRaisesRegex(ValueError, "overlaps"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_lora_overlap), self.schemas)

            for bad_sr in ("WrongLoRANode", None):
                with self.subTest(case="lora_sr_mismatch", wf=wf, bad_sr=bad_sr):
                    def mut_lora_sr(doc, sr=bad_sr):
                        lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                        if sr is None:
                            lora["properties"].pop("Node name for S&R", None)
                        else:
                            lora["properties"]["Node name for S&R"] = sr

                    with self.assertRaisesRegex(ValueError, "S&R property mismatch"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_lora_sr), self.schemas)

            with self.subTest(case="lora_in_extra_source", wf=wf):
                def mut_lora_in(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    orig_lid = loader["outputs"][0]["links"][0]
                    extra_slot = len(lora["inputs"])
                    lora["inputs"].append({"name": "model_extra", "type": "MODEL", "link": orig_lid})
                    for l in doc["links"]:
                        if l[0] == orig_lid:
                            l[4] = extra_slot
                    nid = doc["last_node_id"] + 1
                    lid_out = doc["last_link_id"] + 1
                    lid_in = lid_out + 1
                    lora["outputs"][0]["links"].append(lid_out)
                    lora["inputs"][0]["link"] = lid_in
                    doc["nodes"].append({
                        "id": nid,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid_out}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": [lid_in]}],
                        "widgets_values": [3.0],
                    })
                    doc["links"].append([lid_out, lora["id"], 0, nid, 0, "MODEL"])
                    doc["links"].append([lid_in, nid, 0, lora["id"], 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid_in

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA MODEL input must wire exclusively"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_lora_in), self.schemas)

            with self.subTest(case="guider_bypass", wf=wf):
                def mut_guider_bypass(doc):
                    next(n for n in doc["nodes"] if n["type"] == "BasicGuider")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "active BasicGuider nodes"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_guider_bypass), self.schemas)

            with self.subTest(case="guider_duplicate", wf=wf):
                def mut_guider_dup(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    g = next(n for n in doc["nodes"] if n["type"] == "BasicGuider")
                    nid = doc["last_node_id"] + 1
                    g2 = copy.deepcopy(g)
                    g2["id"] = nid
                    g2["outputs"][0]["links"] = []
                    new_links = []
                    next_lid = doc["last_link_id"]
                    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
                    links_by_id = {l[0]: l for l in doc["links"]}
                    for i_idx, inp in enumerate(g2["inputs"]):
                        old_lid = inp.get("link")
                        if old_lid is not None:
                            ol = links_by_id[old_lid]
                            next_lid += 1
                            inp["link"] = next_lid
                            nodes_by_id[ol[1]]["outputs"][ol[2]]["links"].append(next_lid)
                            new_links.append([next_lid, ol[1], ol[2], nid, i_idx, ol[5]])
                    doc["nodes"].append(g2)
                    doc["links"].extend(new_links)
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = next_lid

                with self.assertRaisesRegex(ValueError, "active BasicGuider nodes"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_guider_dup), self.schemas)

        # 3. MODEL wiring bypasses (BasicGuider / Stage 2 BasicGuider / BasicScheduler / extra / indirect)
        for wf in all_4step:
            doc0 = json.loads(self.raw_workflows[wf])
            consumers = [
                n["id"]
                for n in doc0["nodes"]
                if n.get("type") in ("BasicGuider", "BasicScheduler")
            ]
            for cid in consumers:
                with self.subTest(case="direct_bypass", wf=wf, cid=cid):
                    def mut_direct(doc, target_cid=cid):
                        loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                        lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                        consumer = next(n for n in doc["nodes"] if n["id"] == target_cid)
                        lid = consumer["inputs"][0]["link"]
                        lora["outputs"][0]["links"] = [x for x in lora["outputs"][0]["links"] if x != lid]
                        loader["outputs"][0]["links"].append(lid)
                        for l in doc["links"]:
                            if l[0] == lid:
                                l[1] = loader["id"]

                    with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncNativeLoRA|MODEL"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_direct), self.schemas)

            with self.subTest(case="extra_bypass_edge", wf=wf):
                def mut_extra_bypass(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    loader["outputs"][0]["links"].append(lid)
                    doc["nodes"].append({
                        "id": nid,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": []}],
                        "widgets_values": [3.0],
                    })
                    doc["links"].append([lid, loader["id"], 0, nid, 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncNativeLoRA|MODEL"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_extra_bypass), self.schemas)

        # 4. BasicScheduler & SplitSigmas contracts
        for wf in all_4step:
            for bad_wv, bad_wvn in (
                (["simple", 8, 1], {"scheduler": "simple", "steps": 8, "denoise": 1}),
                (["simple", 6, 1], {"scheduler": "simple", "steps": 6, "denoise": 1}),
                (["karras", 4, 1], {"scheduler": "karras", "steps": 4, "denoise": 1}),
                (["simple", 4, 0.8], {"scheduler": "simple", "steps": 4, "denoise": 0.8}),
            ):
                with self.subTest(case="bad_basic_sched", wf=wf, bad_wv=bad_wv):
                    def mut_bs(doc, wv=bad_wv, wvn=bad_wvn):
                        bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                        bs["widgets_values"] = list(wv)
                        bs["widgets_values_named"] = dict(wvn)

                    with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_bs), self.schemas)

            with self.subTest(case="basic_sched_wvn_drift", wf=wf):
                def mut_bs_wvn(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    bs["widgets_values_named"] = {"scheduler": "simple", "steps": 8, "denoise": 1}

                with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_wvn), self.schemas)

            with self.subTest(case="basic_sched_bypass", wf=wf):
                def mut_bs_bypass(doc):
                    next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_bypass), self.schemas)

            with self.subTest(case="revert_to_flex_sched", wf=wf):
                def mut_to_flex(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    bs["type"] = H3_FLEX_SCHEDULER_TYPE
                    bs["inputs"] = [bs["inputs"][0]]
                    bs["widgets_values"] = ["8", "two_stage_sharp"]
                    bs["widgets_values_named"] = {"steps": "8", "schedule": "two_stage_sharp"}

                with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_to_flex), self.schemas)

            with self.subTest(case="basic_sched_delete", wf=wf):
                def mut_bs_delete(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    bs_id = bs["id"]
                    drop_lids = {l[0] for l in doc["links"] if l[1] == bs_id or l[3] == bs_id}
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != bs_id]
                    doc["links"] = [l for l in doc["links"] if l[0] not in drop_lids]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x not in drop_lids]
                        for inp in n.get("inputs") or []:
                            if inp.get("link") in drop_lids:
                                inp["link"] = None

                with self.assertRaisesRegex(ValueError, "expected unique BasicScheduler, got 0"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_delete), self.schemas)

            with self.subTest(case="basic_sched_duplicate", wf=wf):
                def mut_bs_dup(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    bs2 = copy.deepcopy(bs)
                    bs2["id"] = nid
                    bs2["inputs"] = [{"name": "model", "type": "MODEL", "link": lid}]
                    bs2["outputs"][0]["links"] = []
                    lora["outputs"][0]["links"].append(lid)
                    doc["nodes"].append(bs2)
                    doc["links"].append([lid, lora["id"], 0, nid, 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "expected unique BasicScheduler, got 2"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_dup), self.schemas)

            with self.subTest(case="basic_sched_missing_model_slot", wf=wf):
                def mut_bs_no_inputs(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    old_lid = bs["inputs"][0]["link"]
                    bs["inputs"] = []
                    doc["links"] = [l for l in doc["links"] if l[0] != old_lid]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x != old_lid]

                with self.assertRaisesRegex(ValueError, "missing MODEL input 'model'"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_no_inputs), self.schemas)

            with self.subTest(case="basic_sched_wrong_model_input_name", wf=wf):
                def mut_bs_bad_in_name(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    bs["inputs"][0]["name"] = "wrong_model"

                with self.assertRaisesRegex(ValueError, "missing MODEL input 'model'"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_bad_in_name), self.schemas)

            with self.subTest(case="basic_sched_model_disconnected", wf=wf):
                def mut_bs_model_unwired(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    old_lid = bs["inputs"][0]["link"]
                    bs["inputs"][0]["link"] = None
                    doc["links"] = [l for l in doc["links"] if l[0] != old_lid]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x != old_lid]

                with self.assertRaisesRegex(ValueError, r"(?:BasicScheduler.*MODEL input|QuantFuncNativeLoRA MODEL output) must wire exclusively"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_model_unwired), self.schemas)

            with self.subTest(case="basic_sched_model_wrong_src", wf=wf):
                def mut_bs_model_wrong_src(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    old_lid = bs["inputs"][0]["link"]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    for l in doc["links"]:
                        if l[0] == old_lid:
                            l[3] = nid
                            l[4] = 0
                    bs["inputs"][0]["link"] = lid
                    doc["nodes"].append({
                        "id": nid,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": old_lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": [lid]}],
                        "widgets_values": [3.0],
                    })
                    doc["links"].append([lid, nid, 0, bs["id"], 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid
                    self.assertIn(old_lid, lora["outputs"][0]["links"])

                with self.assertRaisesRegex(ValueError, r"(?:BasicScheduler.*MODEL input|QuantFuncNativeLoRA MODEL output) must wire exclusively"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bs_model_wrong_src), self.schemas)

        for wf in double_4step:
            with self.subTest(case="guider_delete", wf=wf):
                def mut_guider_delete(doc):
                    guider = [n for n in doc["nodes"] if n["type"] == "BasicGuider"][1]
                    gid = guider["id"]
                    drop_lids = {l[0] for l in doc["links"] if l[1] == gid or l[3] == gid}
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != gid]
                    doc["links"] = [l for l in doc["links"] if l[0] not in drop_lids]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x not in drop_lids]
                        for inp in n.get("inputs") or []:
                            if inp.get("link") in drop_lids:
                                inp["link"] = None

                with self.assertRaisesRegex(ValueError, "expected 2 active BasicGuider nodes, got 1/1"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_guider_delete), self.schemas)

            with self.subTest(case="split_delete", wf=wf):
                def mut_split_delete(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                    sp_id = sp["id"]
                    in_lid = sp["inputs"][0]["link"]
                    out_lids = list(sp["outputs"][0]["links"]) + list(sp["outputs"][1]["links"])
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != sp_id]
                    doc["links"] = [l for l in doc["links"] if l[0] != in_lid]
                    bs["outputs"][0]["links"] = out_lids
                    for l in doc["links"]:
                        if l[0] in out_lids:
                            l[1] = bs["id"]
                            l[2] = 0

                with self.assertRaisesRegex(ValueError, "expected unique active SplitSigmas"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_delete), self.schemas)

            with self.subTest(case="split_duplicate", wf=wf):
                def mut_split_dup(doc):
                    sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                    low_lid = sp["outputs"][1]["links"][0]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    sp2 = copy.deepcopy(sp)
                    sp2["id"] = nid
                    sp2["inputs"][0]["link"] = lid
                    sp2["outputs"][0]["links"] = [low_lid]
                    sp2["outputs"][1]["links"] = []
                    sp["outputs"][1]["links"] = [lid]
                    for l in doc["links"]:
                        if l[0] == low_lid:
                            l[1] = nid
                            l[2] = 0
                    doc["nodes"].append(sp2)
                    doc["links"].append([lid, sp["id"], 1, nid, 0, "SIGMAS"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "expected unique active SplitSigmas"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_dup), self.schemas)

            with self.subTest(case="split_bypass", wf=wf):
                def mut_split_bypass(doc):
                    next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "expected unique active SplitSigmas"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_bypass), self.schemas)

            with self.subTest(case="split_bypass_stage1_sigmas", wf=wf):
                def mut_bypass_s1_sigmas(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                    s1_lid = sp["outputs"][0]["links"][0]
                    sp["outputs"][0]["links"] = []
                    bs["outputs"][0]["links"].append(s1_lid)
                    for l in doc["links"]:
                        if l[0] == s1_lid:
                            l[1] = bs["id"]
                            l[2] = 0

                with self.assertRaisesRegex(ValueError, "SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_s1_sigmas), self.schemas)
            for bad_split in (2, 3, 2.0, True):
                with self.subTest(case="bad_split_step", wf=wf, bad_split=bad_split):
                    def mut_split(doc, s=bad_split):
                        sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                        sp["widgets_values"] = [s]
                        sp["widgets_values_named"] = {"step": s}

                    with self.assertRaisesRegex(ValueError, "SplitSigmas"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_split), self.schemas)

            with self.subTest(case="split_wvn_drift", wf=wf):
                def mut_split_wvn(doc):
                    next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")["widgets_values_named"] = {"step": 3}

                with self.assertRaisesRegex(ValueError, "SplitSigmas"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_wvn), self.schemas)

            with self.subTest(case="split_swap_sigmas", wf=wf):
                def mut_swap_sigmas(doc):
                    sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                    high_lids = list(sp["outputs"][0]["links"])
                    low_lids = list(sp["outputs"][1]["links"])
                    sp["outputs"][0]["links"] = low_lids
                    sp["outputs"][1]["links"] = high_lids
                    for l in doc["links"]:
                        if l[0] in high_lids:
                            l[2] = 1
                        elif l[0] in low_lids:
                            l[2] = 0

                with self.assertRaisesRegex(ValueError, "SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_swap_sigmas), self.schemas)

        for wf in single_4step:
            with self.subTest(case="single_forbids_split", wf=wf):
                def inject_split(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    sig_lid = bs["outputs"][0]["links"][0]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    bs["outputs"][0]["links"] = [lid]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "SplitSigmas",
                        "mode": 0,
                        "inputs": [{"name": "sigmas", "type": "SIGMAS", "link": lid}],
                        "outputs": [
                            {"name": "high_sigmas", "type": "SIGMAS", "links": [sig_lid]},
                            {"name": "low_sigmas", "type": "SIGMAS", "links": []},
                        ],
                        "widgets_values": [2],
                    })
                    for l in doc["links"]:
                        if l[0] == sig_lid:
                            l[1] = nid
                    doc["links"].append([lid, bs["id"], 0, nid, 0, "SIGMAS"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "single-sampling.*must not contain"):
                    validate_workflow(wf, self._mutate_doc(wf, inject_split), self.schemas)

            with self.subTest(case="single_forbids_latent_upscale", wf=wf):
                def inject_upscale(doc):
                    sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced")
                    lat_lid = sca["outputs"][0]["links"][0]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    sca["outputs"][0]["links"] = [lid if x == lat_lid else x for x in sca["outputs"][0]["links"]]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "QuantFuncH3LatentUpscale",
                        "mode": 0,
                        "inputs": [{"name": "samples", "type": "LATENT", "link": lid}],
                        "outputs": [{"name": "LATENT", "type": "LATENT", "links": [lat_lid]}],
                        "widgets_values": [2.0, "nearest-exact", H3_NEURAL_UPSCALER_FILE, H3_NEURAL_UPSCALER_SHARPNESS],
                    })
                    for l in doc["links"]:
                        if l[0] == lat_lid:
                            l[1] = nid
                            l[2] = 0
                    doc["links"].append([lid, sca["id"], 0, nid, 0, "LATENT"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "single-sampling.*must not contain.*QuantFuncH3LatentUpscale"):
                    validate_workflow(wf, self._mutate_doc(wf, inject_upscale), self.schemas)

            with self.subTest(case="single_duplicate_sampler", wf=wf):
                def mut_dup_sca(doc):
                    sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced")
                    nid = doc["last_node_id"] + 1
                    sca2 = copy.deepcopy(sca)
                    sca2["id"] = nid
                    sca2["outputs"] = [{"name": o["name"], "type": o["type"], "links": []} for o in sca2["outputs"]]
                    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
                    links_by_id = {l[0]: l for l in doc["links"]}
                    next_lid = doc["last_link_id"]
                    for i_idx, inp in enumerate(sca2["inputs"]):
                        old_lid = inp.get("link")
                        if old_lid is not None:
                            ol = links_by_id[old_lid]
                            next_lid += 1
                            inp["link"] = next_lid
                            nodes_by_id[ol[1]]["outputs"][ol[2]]["links"].append(next_lid)
                            doc["links"].append([next_lid, ol[1], ol[2], nid, i_idx, ol[5]])
                    doc["nodes"].append(sca2)
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = next_lid

                with self.assertRaisesRegex(ValueError, "single-sampling BasicScheduler SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_dup_sca), self.schemas)

            with self.subTest(case="single_sigmas_disconnected", wf=wf):
                def mut_sigmas_unwired(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced")
                    sig_lid = bs["outputs"][0]["links"][0]
                    bs["outputs"][0]["links"] = []
                    for inp in sca["inputs"]:
                        if inp.get("link") == sig_lid:
                            inp["link"] = None
                    doc["links"] = [l for l in doc["links"] if l[0] != sig_lid]

                with self.assertRaisesRegex(ValueError, "single-sampling BasicScheduler SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_sigmas_unwired), self.schemas)

            with self.subTest(case="single_insert_flip_sigmas", wf=wf):
                def mut_insert_flip(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    sig_lid = bs["outputs"][0]["links"][0]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    bs["outputs"][0]["links"] = [lid]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "FlipSigmas",
                        "mode": 0,
                        "inputs": [{"name": "sigmas", "type": "SIGMAS", "link": lid}],
                        "outputs": [{"name": "SIGMAS", "type": "SIGMAS", "links": [sig_lid]}],
                    })
                    for l in doc["links"]:
                        if l[0] == sig_lid:
                            l[1] = nid
                            l[2] = 0
                    doc["links"].append([lid, bs["id"], 0, nid, 0, "SIGMAS"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "single-sampling BasicScheduler SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_insert_flip), self.schemas)

        # 5. MarkdownNote parity & stale token rejection
        for wf in all_4step:
            spec = H3_LIGHTX2V_4STEP_SPECS[wf]
            req_tokens = [
                spec["transformer"],
                spec["lora"],
                "Comfy-Org/MiniMax-H3",
                "lightx2v/Minimax-h3-Turbo",
                "v1.0",
                "v0.1",
                "BasicScheduler",
                "res_multistep",
                "4 total steps",
                "4 步",
                "pinned_memory",
            ]
            if spec["double_sampling"]:
                req_tokens.extend(["1+3", "1 step at", "remaining 3 steps", "跑 1 步", "剩余 3 步"])
            for tok in req_tokens:
                with self.subTest(case="missing_note_tok", wf=wf, tok=tok):
                    with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d, t=tok: _sync_note(d, lambda x: x.replace(t, "REMOVED"))), self.schemas)

            stale_tokens = [
                H3_FLEX_SCHEDULER_TYPE,
                "two_stage_sharp",
                "lcm",
                "8 total steps",
                "8-step",
                "8 步",
                "3+5",
                "0.03",
                "quantfunc_int4_r128",
                "r64_base",
                "MysticXXX",
                "2+2",
                "2 steps at",
                "remaining 2 steps",
                "跑 2 步",
                "剩余 2 步",
            ]
            if not spec["double_sampling"]:
                stale_tokens.extend(["1+3", "3 steps", "remaining 3 steps", "剩余 3 步"])
            for stale_tok in stale_tokens:
                with self.subTest(case="stale_note_tok", wf=wf, stale=stale_tok):
                    with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d, s=stale_tok: _sync_note(d, lambda x: x + f"\n{s}")), self.schemas)

    def test_mutation_corrupted_block_cache_and_switches_rejected(self):
        def high_bc(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncLTXLoader")
            loader["widgets_values"][self._widget_index("QuantFuncLTXLoader", "block_cache")] = 0.9

        with self.assertRaisesRegex(ValueError, "block_cache"):
            validate_workflow("QuantFunc-LTX25-t2v.json",
                              self._mutate_doc("QuantFunc-LTX25-t2v.json", high_bc), self.schemas)

        def shifted_qe(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
            loader["widgets_values"][self._widget_index("QuantFuncH3Loader", "quality_enhance")] = 12288

        with self.assertRaisesRegex(ValueError, "quality_enhance.*strict bool"):
            validate_workflow("QuantFunc-MiniMaxH3-ref2va-4step.json",
                              self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", shifted_qe), self.schemas)

        def shifted_ae_pm(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
            loader["widgets_values"][self._widget_index("QuantFuncH3Loader", "audio_enhance")] = "exact_kv_and_rows"
            loader["widgets_values"][self._widget_index("QuantFuncH3Loader", "pinned_memory")] = 2

        with self.assertRaisesRegex(ValueError, "audio_enhance.*strict bool"):
            validate_workflow("QuantFunc-MiniMaxH3-ref2va-4step.json",
                              self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", shifted_ae_pm), self.schemas)

        def shifted_rs(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
            loader["widgets_values"][self._widget_index("QuantFuncH3Loader", "refs_speedup")] = 2

        with self.assertRaisesRegex(ValueError, "refs_speedup.*strict bool"):
            validate_workflow("QuantFunc-MiniMaxH3-ref2va-4step.json",
                              self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", shifted_rs), self.schemas)

        def shifted_pm(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
            loader["widgets_values"][self._widget_index("QuantFuncH3Loader", "pinned_memory")] = 2

        with self.assertRaisesRegex(ValueError, "pinned_memory.*strict bool"):
            validate_workflow("QuantFunc-MiniMaxH3-ref2va-4step.json",
                              self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", shifted_pm), self.schemas)

        def mismatched_named(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncKrea2Loader")
            schema = self.schemas["QuantFuncKrea2Loader"]
            named = dict(zip((k for k, _ in schema["widgets"]), loader["widgets_values"]))
            named["quality_enhance"] = 12288
            loader["widgets_values_named"] = named

        with self.assertRaisesRegex(ValueError, "widgets_values_named"):
            validate_workflow("QuantFunc-Krea2-t2i.json",
                              self._mutate_doc("QuantFunc-Krea2-t2i.json", mismatched_named), self.schemas)

    def test_mutation_topology_dangling_mismatch_and_orphan_rejected(self):
        wf = "QuantFunc-Krea2-t2i.json"

        def dangling(doc):
            doc["links"][0][3] = 9999

        with self.assertRaisesRegex(ValueError, "dangling"):
            validate_workflow(wf, self._mutate_doc(wf, dangling), self.schemas)

        def slot_mismatch(doc):
            doc["links"][0][5] = "LATENT"

        with self.assertRaisesRegex(ValueError, "type mismatch"):
            validate_workflow(wf, self._mutate_doc(wf, slot_mismatch), self.schemas)

        def orphan(doc):
            new_id = doc["last_node_id"] + 1
            doc["last_node_id"] = new_id
            doc["nodes"].append({
                "id": new_id,
                "type": "EmptyLatentImage",
                "pos": [0, 0],
                "size": [100, 100],
                "flags": {},
                "order": 99,
                "mode": 0,
                "inputs": [],
                "outputs": [],
                "properties": {},
                "widgets_values": [512, 512, 1],
            })

        with self.assertRaisesRegex(ValueError, "orphan"):
            validate_workflow(wf, self._mutate_doc(wf, orphan), self.schemas)

        def stale_last_node(doc):
            doc["last_node_id"] = 1

        with self.assertRaisesRegex(ValueError, "last_node_id"):
            validate_workflow(wf, self._mutate_doc(wf, stale_last_node), self.schemas)

        def stale_last_link(doc):
            doc["last_link_id"] = 1

        with self.assertRaisesRegex(ValueError, "last_link_id"):
            validate_workflow(wf, self._mutate_doc(wf, stale_last_link), self.schemas)

    def test_mutation_hygiene_api_key_duplicate_key_and_path_traversal_rejected(self):
        wf = "QuantFunc-Krea2-t2i.json"

        def inject_api_key_field(doc):
            doc["nodes"][1]["properties"]["api_key"] = "placeholder"

        with self.assertRaisesRegex(ValueError, "forbidden 'api_key' field"):
            validate_workflow(wf, self._mutate_doc(wf, inject_api_key_field), self.schemas)

        def inject_literal_api_key(doc):
            doc["nodes"][1]["properties"]["note"] = "qf_" + "0" * 64

        with self.assertRaisesRegex(ValueError, "literal QuantFunc API key"):
            validate_workflow(wf, self._mutate_doc(wf, inject_literal_api_key), self.schemas)

        def inject_api_key_node(doc):
            save_node = next(n for n in doc["nodes"] if n["type"] == "SaveImage")
            save_node["type"] = "QuantFuncApiKey"

        with self.assertRaisesRegex(ValueError, "API-key node"):
            validate_workflow(wf, self._mutate_doc(wf, inject_api_key_node), self.schemas)

        raw_dup = '{"a": 1, "a": 2}'
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            validate_workflow(wf, raw_dup, self.schemas)

        def path_traversal(doc):
            vae = next(n for n in doc["nodes"] if n["type"] == "VAELoader")
            vae["widgets_values"][0] = "../evil.safetensors"

        with self.assertRaisesRegex(ValueError, "traversal"):
            validate_workflow(wf, self._mutate_doc(wf, path_traversal), self.schemas)

        def abs_path(doc):
            clip = next(n for n in doc["nodes"] if n["type"] == "CLIPLoader")
            clip["widgets_values"][0] = "/etc/passwd.safetensors"

        with self.assertRaisesRegex(ValueError, "absolute path"):
            validate_workflow(wf, self._mutate_doc(wf, abs_path), self.schemas)

    def test_mutation_ltx_and_h3_sol_min_tokens_nonzero_rejected(self):
        for cls_name in self.schemas:
            w_names = [k for k, _ in self.schemas[cls_name]["widgets"]]
            self.assertIn("sparse_attn", w_names)
            for retired in ("sol_min_tokens", "sol_start_percent", "sol_end_percent"):
                self.assertNotIn(retired, w_names)
        for field, bad_val in (
            ("attention_backend", "auto"),
            ("attention_backend", "sage"),
            ("sparse_attn", "off"),
            ("sparse_attn", "balanced"),
            ("quality_enhance", True),
            ("step_cache", 0.05),
            ("block_cache", 0.0),
            ("pinned_memory", True),
        ):
            idx_ltx = self._widget_index("QuantFuncLTXLoader", field)
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", field=field, bad_val=bad_val):
                def m_ltx_dial(doc, i=idx_ltx, v=bad_val):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncLTXLoader")["widgets_values"][i] = v

                with self.assertRaisesRegex(ValueError, field):
                    validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", m_ltx_dial), self.schemas)

        # Explicitly verify every shipped LTX & H3 workflow produces min_tokens=0, first_steps_dense=1, last_steps_dense=0 (fast), window=None
        for wf, cls_name in (
            ("QuantFunc-LTX25-t2v.json", "QuantFuncLTXLoader"),
            ("QuantFunc-MiniMaxH3-fl2va-4step.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "QuantFuncH3Loader"),
        ):
            doc = json.loads(self.raw_workflows[wf])
            loader = next(n for n in doc["nodes"] if n["type"] == cls_name)
            vals = dict(zip((k for k, _ in self.schemas[cls_name]["widgets"]), loader["widgets_values"]))
            opt = qf_sol.from_loader(sparse_attn=vals["sparse_attn"])
            self.assertEqual(opt.min_tokens, 0, wf)
            if opt.enabled:
                payload = opt.native()
                self.assertEqual(payload["min_tokens"], 0, wf)
                self.assertEqual(payload["first_steps_dense"], 1, wf)
                self.assertEqual(payload["last_steps_dense"], 0 if vals["sparse_attn"] == "fast" else 1, wf)
                self.assertIsNone(payload["window"], wf)
                self.assertNotIn("plan_interval", payload, wf)
                nodes = doc["nodes"]
                split_n = next((n for n in nodes if n["type"] == "SplitSigmas"), None)
                flex_n = next((n for n in nodes if n["type"] == "QuantFuncH3FlexScheduler"), None)
                basic_n = next((n for n in nodes if n["type"] == "BasicScheduler"), None)
                manual_ns = [n for n in nodes if n["type"] == "ManualSigmas"]
                if flex_n is not None:
                    total = int(flex_n["widgets_values"][0])
                    stage_steps = (int(split_n["widgets_values"][0]), total - int(split_n["widgets_values"][0])) if split_n is not None else (total,)
                elif basic_n is not None:
                    total = int(basic_n["widgets_values"][1])
                    stage_steps = (int(split_n["widgets_values"][0]), total - int(split_n["widgets_values"][0])) if split_n is not None else (total,)
                else:
                    stage_steps = tuple(
                        len([x for x in n["widgets_values"][0].split(",") if x.strip()]) - 1
                        for n in manual_ns
                    )
                self.assertTrue(stage_steps, wf)
                for s in stage_steps:
                    sp = opt.native(total_steps=s)
                    if s <= 6:
                        self.assertEqual(sp.get("plan_interval"), 1, f"{wf} steps={s}")
                    else:
                        self.assertNotIn("plan_interval", sp, f"{wf} steps={s}")

        # LTX-2.5 MarkdownNote id=1 preset parity (EN + ZH)
        for old_s, new_s in (
            ("saved as `int8`", "default `auto`"),
            ("saved as `fast`", "default `balanced`"),
            ("本工作流预置 **`int8`**", "默认 `auto`"),
            ("本工作流预置 **`fast`**", "默认 **`balanced`**"),
        ):
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", old=old_s, new=new_s):
                def m_ltx_note(doc, o=old_s, n=new_s):
                    note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                    txt = note["widgets_values"][0].replace(o, n)
                    note["widgets_values"][0] = txt
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = txt

                with self.assertRaisesRegex(ValueError, "missing preset token"):
                    validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", m_ltx_note), self.schemas)
        for stale in ("default `auto`", "default `balanced`", "默认 `auto`", "默认 **`balanced`**"):
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", stale_append=stale):
                def m_ltx_stale(doc, s=stale):
                    note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                    txt = note["widgets_values"][0] + f"\n{s}"
                    note["widgets_values"][0] = txt
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = txt

                with self.assertRaisesRegex(ValueError, "contains stale default"):
                    validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", m_ltx_stale), self.schemas)

        # Missing target loader branch coverage (_validate_ltx25 & _validate_minimax_h3)
        ltx_doc = json.loads(self.raw_workflows["QuantFunc-LTX25-t2v.json"])
        with self.assertRaisesRegex(ValueError, "missing QuantFuncLTXLoader"):
            _validate_ltx25("QuantFunc-LTX25-t2v.json", ltx_doc, [])
        h3_doc = json.loads(self.raw_workflows["QuantFunc-MiniMaxH3-fl2va-4step.json"])
        with self.assertRaisesRegex(ValueError, "missing QuantFuncH3Loader"):
            _validate_minimax_h3("QuantFunc-MiniMaxH3-fl2va-4step.json", self.raw_workflows["QuantFunc-MiniMaxH3-fl2va-4step.json"], h3_doc, [])

        # H3 MarkdownNote stale '(fixed)' seed description & PrimitiveInt frame-count preservation
        for wf in (
            "QuantFunc-MiniMaxH3-fl2va-4step.json",
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
        ):
            with self.subTest(note_wf=wf):
                def m_note(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
                    note["widgets_values"][0] = note["widgets_values"][0].replace("(randomize).", "(fixed).")
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = note["widgets_values"][0]

                with self.assertRaisesRegex(ValueError, "stale '\\(fixed\\)'"):
                    validate_workflow(wf, self._mutate_doc(wf, m_note), self.schemas)

                def m_note_missing(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
                    note["widgets_values"][0] = note["widgets_values"][0].replace("(randomize).", "(increment).")
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = note["widgets_values"][0]

                with self.assertRaisesRegex(ValueError, "must document '\\(randomize\\)'"):
                    validate_workflow(wf, self._mutate_doc(wf, m_note_missing), self.schemas)

        for wf in (
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
        ):
            with self.subTest(prim_wf=wf):
                def m_prim(doc):
                    prim = next(n for n in doc["nodes"] if n["type"] == "PrimitiveInt")
                    prim["widgets_values"][1] = "randomize"

                with self.assertRaisesRegex(ValueError, "PrimitiveInt.*must stay 'fixed'"):
                    validate_workflow(wf, self._mutate_doc(wf, m_prim), self.schemas)

                def m_prim_named(doc):
                    prim = next(n for n in doc["nodes"] if n["type"] == "PrimitiveInt")
                    prim["widgets_values_named"] = {"value": 124, "fixed": "randomize"}

                with self.assertRaisesRegex(ValueError, "widgets_values_named\\['fixed'\\] must stay 'fixed'"):
                    validate_workflow(wf, self._mutate_doc(wf, m_prim_named), self.schemas)

    def test_mutation_minimax_h3_flex_6step_contracts_rejected(self):
        flex_all = sorted(H3_FLEX_6STEP_SPECS)
        flex_single = [w for w, s in H3_FLEX_6STEP_SPECS.items() if not s["double_sampling"]]
        flex_double = [w for w, s in H3_FLEX_6STEP_SPECS.items() if s["double_sampling"]]

        def _sync_note(doc, fn):
            note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
            new_txt = fn(note["widgets_values"][0])
            note["widgets_values"][0] = new_txt
            note["widgets_values_named"]["text"] = new_txt

        # (#9) Double-sampling PrimitiveInt effective frame count drift & disconnected length links
        for wf in flex_double:
            with self.subTest(case="primitive_int_val_drift", wf=wf):
                def mut_prim_val(doc):
                    prim = next(n for n in doc["nodes"] if n["type"] == "PrimitiveInt")
                    prim["widgets_values"][0] = 85

                with self.assertRaisesRegex(ValueError, "PrimitiveInt"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_prim_val), self.schemas)

                def mut_prim_wvn_val(doc):
                    prim = next(n for n in doc["nodes"] if n["type"] == "PrimitiveInt")
                    prim["widgets_values_named"]["value"] = 85

                with self.assertRaisesRegex(ValueError, "PrimitiveInt"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_prim_wvn_val), self.schemas)

            spec = H3_FLEX_6STEP_SPECS[wf]
            for target_type in (spec["stage1_type"], spec["stage2_type"]):
                with self.subTest(case="primitive_int_unwired", wf=wf, target=target_type):
                    def mut_unwire_len(doc, t=target_type):
                        prim = next(n for n in doc["nodes"] if n["type"] == "PrimitiveInt")
                        target = next(n for n in doc["nodes"] if n["type"] == t)
                        len_inp = next(inp for inp in target["inputs"] if inp.get("name") == "length")
                        lid = len_inp["link"]
                        len_inp["link"] = None
                        prim["outputs"][0]["links"] = [x for x in prim["outputs"][0]["links"] if x != lid]
                        doc["links"] = [l for l in doc["links"] if l[0] != lid]

                    with self.assertRaisesRegex(ValueError, "PrimitiveInt"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_unwire_len), self.schemas)

        # (#10) sparse_attn flipped & invalid
        sol_idx = self._widget_index("QuantFuncH3Loader", "sparse_attn")
        for wf in flex_all:
            for bad_sol in ("balanced", "off", "turbo", True, 1):
                with self.subTest(case="sparse_attn", wf=wf, bad_sol=bad_sol):
                    def mut_sol(doc, v=bad_sol):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["widgets_values"][sol_idx] = v

                    with self.assertRaisesRegex(ValueError, "sparse_attn"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_sol), self.schemas)

        # (#11) Base transformer mismatch + loader bypassed / duplicated
        xfm_idx = self._widget_index("QuantFuncH3Loader", "transformer")
        for wf in flex_all:
            other_base = (
                "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
                if "fl2va" in wf
                else "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
            )
            for bad_xfm in (
                "minimax_h3_fl2va_4step_quantfunc_int4_r128.safetensors",
                "minimax_h3_fl2va_quantfunc_int4_r64_base.safetensors",
                other_base,
            ):
                with self.subTest(case="wrong_transformer", wf=wf, bad_xfm=bad_xfm):
                    def mut_xfm(doc, x=bad_xfm):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["widgets_values"][xfm_idx] = x

                    with self.assertRaisesRegex(ValueError, "transformer"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_xfm), self.schemas)

            with self.subTest(case="bypass_loader", wf=wf):
                def mut_bypass_loader(doc):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "QuantFuncH3Loader"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_loader), self.schemas)

            with self.subTest(case="duplicate_loader", wf=wf):
                def mut_dup_loader(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    dup = copy.deepcopy(loader)
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    dup["id"] = nid
                    dup["outputs"][0]["links"] = [lid]
                    doc["nodes"].append(dup)
                    guider = next(n for n in doc["nodes"] if n["type"] == "BasicGuider")
                    old_lid = guider["inputs"][0]["link"]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x != old_lid]
                    doc["links"] = [l for l in doc["links"] if l[0] != old_lid]
                    guider["inputs"][0]["link"] = lid
                    doc["links"].append([lid, nid, 0, guider["id"], 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "QuantFuncH3Loader"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_dup_loader), self.schemas)

        # (#12) Loader remaining dials shifted
        for wf in ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json"):
            dial_cases = [
                ("attention_backend", "auto"),
                ("block_cache", 0.03),
                ("step_cache", 0.05),
                ("quality_enhance", False),
                ("audio_enhance", True),
                ("pinned_memory", True),
            ]
            for field, bad_val in dial_cases:
                idx = self._widget_index("QuantFuncH3Loader", field)
                with self.subTest(case="loader_dial", wf=wf, field=field):
                    def mut_dial(doc, i=idx, v=bad_val):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["widgets_values"][i] = v

                    with self.assertRaisesRegex(ValueError, field):
                        validate_workflow(wf, self._mutate_doc(wf, mut_dial), self.schemas)

        # (#13) LoRA missing, bypassed, duplicate, wrong file, wrong strength, wvn drift, truncated wv
        for wf in ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json"):
            with self.subTest(case="lora_delete", wf=wf):
                def mut_del_lora(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    out_links = list(lora["outputs"][0]["links"])
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != lora["id"]]
                    doc["links"] = [l for l in doc["links"] if l[3] != lora["id"]]
                    for l in doc["links"]:
                        if l[1] == lora["id"]:
                            l[1] = loader["id"]
                    loader["outputs"][0]["links"] = out_links

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_del_lora), self.schemas)

            with self.subTest(case="lora_bypass", wf=wf):
                def mut_bypass_lora(doc):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "active"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_lora), self.schemas)

            with self.subTest(case="lora_duplicate", wf=wf):
                def mut_dup_lora(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    out_lids = list(lora["outputs"][0]["links"])
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    lora2 = copy.deepcopy(lora)
                    lora2["id"] = nid
                    lora2["inputs"][0]["link"] = lid
                    lora2["outputs"][0]["links"] = out_lids
                    lora["outputs"][0]["links"] = [lid]
                    for l in doc["links"]:
                        if l[0] in out_lids:
                            l[1] = nid
                    doc["links"].append([lid, lora["id"], 0, nid, 0, "MODEL"])
                    doc["nodes"].append(lora2)
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_dup_lora), self.schemas)

            wrong_lora = (
                "flex_ref2av_adapter-qf-bf16.safetensors"
                if "fl2va" in wf
                else "flex_fl2av_adapter-qf-bf16.safetensors"
            )
            for bad_name in (wrong_lora, "MysticXXX_MMH3-V1-qf.safetensors"):
                with self.subTest(case="lora_wrong_name", wf=wf, bad_name=bad_name):
                    def mut_lora_name(doc, n=bad_name):
                        lora = next(x for x in doc["nodes"] if x["type"] == "QuantFuncNativeLoRA")
                        lora["widgets_values"][0] = n
                        lora["widgets_values_named"]["lora_name"] = n

                    with self.assertRaisesRegex(ValueError, "lora_name"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_lora_name), self.schemas)

            for bad_str in (0.5, True):
                with self.subTest(case="lora_wrong_strength", wf=wf, bad_str=bad_str):
                    def mut_lora_str(doc, s=bad_str):
                        lora = next(x for x in doc["nodes"] if x["type"] == "QuantFuncNativeLoRA")
                        lora["widgets_values"][1] = s
                        lora["widgets_values_named"]["strength"] = s

                    with self.assertRaisesRegex(ValueError, "strength"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_lora_str), self.schemas)

            with self.subTest(case="lora_wvn_drift", wf=wf):
                def mut_lora_wvn(doc):
                    lora = next(x for x in doc["nodes"] if x["type"] == "QuantFuncNativeLoRA")
                    lora["widgets_values_named"]["strength"] = 0.8

                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_lora_wvn), self.schemas)

            with self.subTest(case="lora_truncated_wv", wf=wf):
                def mut_lora_trunc(doc):
                    lora = next(x for x in doc["nodes"] if x["type"] == "QuantFuncNativeLoRA")
                    lora["widgets_values"] = lora["widgets_values"][:1]

                with self.assertRaisesRegex(ValueError, "malformed"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_lora_trunc), self.schemas)

        # (#14) MODEL wiring bypasses: direct, extra bypass edge, and indirect intermediate node
        for wf in flex_all:
            doc0 = json.loads(self.raw_workflows[wf])
            consumer_ids = [n["id"] for n in doc0["nodes"] if n.get("type") == "BasicGuider"]
            for cid in consumer_ids:
                with self.subTest(case="direct_bypass", wf=wf, cid=cid):
                    def mut_direct(doc, target_cid=cid):
                        loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                        lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                        consumer = next(n for n in doc["nodes"] if n["id"] == target_cid)
                        lid = consumer["inputs"][0]["link"]
                        lora["outputs"][0]["links"] = [x for x in lora["outputs"][0]["links"] if x != lid]
                        loader["outputs"][0]["links"].append(lid)
                        for l in doc["links"]:
                            if l[0] == lid:
                                l[1] = loader["id"]

                    with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncNativeLoRA|MODEL"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_direct), self.schemas)

            with self.subTest(case="extra_bypass_edge", wf=wf):
                def mut_extra_bypass(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    loader["outputs"][0]["links"].append(lid)
                    doc["nodes"].append({
                        "id": nid,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": []}],
                        "widgets_values": [3.0],
                    })
                    doc["links"].append([lid, loader["id"], 0, nid, 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncNativeLoRA|MODEL"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_extra_bypass), self.schemas)

            with self.subTest(case="indirect_loader_bypass", wf=wf):
                def mut_indirect_loader(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    guider = next(n for n in doc["nodes"] if n["type"] == "BasicGuider")
                    g_lid = guider["inputs"][0]["link"]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    lora["outputs"][0]["links"] = [x for x in lora["outputs"][0]["links"] if x != g_lid]
                    loader["outputs"][0]["links"].append(lid)
                    doc["nodes"].append({
                        "id": nid,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": [g_lid]}],
                        "widgets_values": [3.0],
                    })
                    for l in doc["links"]:
                        if l[0] == g_lid:
                            l[1] = nid
                    doc["links"].append([lid, loader["id"], 0, nid, 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncNativeLoRA|MODEL"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_indirect_loader), self.schemas)

            with self.subTest(case="indirect_after_lora", wf=wf):
                def mut_indirect_after_lora(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    guider = next(n for n in doc["nodes"] if n["type"] == "BasicGuider")
                    g_lid = guider["inputs"][0]["link"]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    lora["outputs"][0]["links"] = [lid if x == g_lid else x for x in lora["outputs"][0]["links"]]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": [g_lid]}],
                        "widgets_values": [3.0],
                    })
                    for l in doc["links"]:
                        if l[0] == g_lid:
                            l[1] = nid
                    doc["links"].append([lid, lora["id"], 0, nid, 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncNativeLoRA|MODEL"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_indirect_after_lora), self.schemas)

        # (#15) QuantFuncH3FlexScheduler missing/duplicate/bypassed/bad steps/wvn drift/wrong model wire & stale ManualSigmas/BasicScheduler rejected
        wf_sched = "QuantFunc-MiniMaxH3-fl2va-flex-6step.json"
        for bad_steps in ("5", "7", "10", "11", 6, ""):
            with self.subTest(case="flex_sched_steps", bad_steps=bad_steps):
                def mut_sched_steps(doc, s=bad_steps):
                    ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    ms["widgets_values"] = [s]
                    ms["widgets_values_named"] = {"steps": s}

                with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                    validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_sched_steps), self.schemas)

        for mut_fn in (
            lambda doc: next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE).__setitem__("mode", 4),
            lambda doc: next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE).__setitem__(
                "widgets_values_named", {"steps": "8"}
            ),
        ):
            with self.subTest(case="flex_sched_param_or_bypass"):
                with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                    validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_fn), self.schemas)

        for bad_inp_case, bad_inputs_fn in (
            ("empty_inputs", lambda inp0: []),
            ("extra_input", lambda inp0: [inp0, {"name": "extra", "type": "INT", "link": None}]),
            ("wrong_name", lambda inp0: [{"name": "conditioning", "type": "MODEL", "link": inp0["link"]}]),
            ("wrong_type", lambda inp0: [{"name": "model", "type": "SIGMAS", "link": None}]),
        ):
            with self.subTest(case=f"flex_sched_inputs_{bad_inp_case}"):
                def mut_sched_inputs(doc, fn=bad_inputs_fn):
                    ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    old_inp = ms["inputs"][0]
                    new_inputs = fn(old_inp)
                    ms["inputs"] = new_inputs
                    if not new_inputs or new_inputs[0].get("link") is None:
                        old_lid = old_inp["link"]
                        for n in doc["nodes"]:
                            for out in n.get("outputs") or []:
                                out["links"] = [x for x in (out.get("links") or []) if x != old_lid]
                        doc["links"] = [l for l in doc["links"] if l[0] != old_lid]

                with self.assertRaisesRegex(ValueError, "single MODEL input 'model'"):
                    validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_sched_inputs), self.schemas)

        with self.subTest(case="flex_sched_disconnected_model_wire"):
            def mut_sched_disconnect(doc):
                ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                old_lid = ms["inputs"][0]["link"]
                ms["inputs"][0]["link"] = None
                for n in doc["nodes"]:
                    for out in n.get("outputs") or []:
                        out["links"] = [x for x in (out.get("links") or []) if x != old_lid]
                doc["links"] = [l for l in doc["links"] if l[0] != old_lid]

            with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA|MODEL"):
                validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_sched_disconnect), self.schemas)

        with self.subTest(case="flex_sched_bypass_lora_model_wire"):
            def mut_sched_direct_loader(doc):
                loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                mlid = ms["inputs"][0]["link"]
                lora["outputs"][0]["links"] = [x for x in lora["outputs"][0]["links"] if x != mlid]
                loader["outputs"][0]["links"].append(mlid)
                for l in doc["links"]:
                    if l[0] == mlid:
                        l[1] = loader["id"]

            with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA|MODEL"):
                validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_sched_direct_loader), self.schemas)

        with self.subTest(case="flex_sched_delete"):
            def mut_del_ms(doc):
                ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                sid = ms["id"]
                in_lid = ms["inputs"][0]["link"]
                out_lids = set(ms["outputs"][0]["links"])
                doc["nodes"] = [n for n in doc["nodes"] if n["id"] != sid]
                for n in doc["nodes"]:
                    for out in n.get("outputs") or []:
                        out["links"] = [x for x in (out.get("links") or []) if x != in_lid]
                    for inp in n.get("inputs") or []:
                        if inp.get("link") in out_lids:
                            inp["link"] = None
                doc["links"] = [l for l in doc["links"] if l[0] != in_lid and l[0] not in out_lids]

            with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_del_ms), self.schemas)

        with self.subTest(case="flex_sched_duplicate"):
            def mut_dup_ms(doc):
                ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced")
                old_lid = next(inp["link"] for inp in sca["inputs"] if inp.get("name") == "sigmas")
                nid = doc["last_node_id"] + 1
                lid_sig = doc["last_link_id"] + 1
                lid_mod = lid_sig + 1
                m2 = copy.deepcopy(ms)
                m2["id"] = nid
                m2["inputs"][0]["link"] = lid_mod
                m2["outputs"][0]["links"] = [lid_sig]
                doc["nodes"].append(m2)
                lora["outputs"][0]["links"].append(lid_mod)
                for inp in sca["inputs"]:
                    if inp.get("name") == "sigmas":
                        inp["link"] = lid_sig
                ms["outputs"][0]["links"] = [old_lid]
                doc["links"].append([lid_sig, nid, 0, sca["id"], 3, "SIGMAS"])
                doc["links"].append([lid_mod, lora["id"], 0, nid, 0, "MODEL"])
                nid2 = nid + 1
                doc["nodes"].append({
                    "id": nid2,
                    "type": "SplitSigmas",
                    "mode": 0,
                    "inputs": [{"name": "sigmas", "type": "SIGMAS", "link": old_lid}],
                    "outputs": [{"name": "high_sigmas", "type": "SIGMAS", "links": []}],
                    "widgets_values": [2],
                })
                for l in doc["links"]:
                    if l[0] == old_lid:
                        l[3] = nid2
                        l[4] = 0
                doc["last_node_id"] = nid2
                doc["last_link_id"] = lid_mod

            with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_dup_ms), self.schemas)

        for stale_cls in ("BasicScheduler", "ManualSigmas"):
            with self.subTest(case="stale_sched_rejected", stale_cls=stale_cls):
                def mut_inject_stale(doc, cls=stale_cls):
                    ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    ms["type"] = cls
                    if cls == "ManualSigmas":
                        in_lid = ms["inputs"][0]["link"]
                        ms["inputs"] = []
                        ms["widgets_values"] = ["1.0, 0.5, 0.0"]
                        ms["widgets_values_named"] = {"sigmas": "1.0, 0.5, 0.0"}
                        for n in doc["nodes"]:
                            for out in n.get("outputs") or []:
                                out["links"] = [x for x in (out.get("links") or []) if x != in_lid]
                        doc["links"] = [l for l in doc["links"] if l[0] != in_lid]
                    else:
                        ms["widgets_values"] = ["simple", 6, 1]
                        ms["widgets_values_named"] = {"scheduler": "simple", "steps": 6, "denoise": 1}

                with self.assertRaisesRegex(ValueError, stale_cls):
                    validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_inject_stale), self.schemas)

        # (#16) Double-sampling SplitSigmas & QuantFuncH3LatentUpscale
        for wf in flex_double:
            for bad_split in (2, 1, 4, 3.0, True):
                with self.subTest(case="split_step", wf=wf, bad_split=bad_split):
                    def mut_split(doc, s=bad_split):
                        sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                        sp["widgets_values"] = [s]
                        sp["widgets_values_named"] = {"step": s}

                    with self.assertRaisesRegex(ValueError, "SplitSigmas"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_split), self.schemas)

            with self.subTest(case="split_wvn_drift", wf=wf):
                def mut_split_wvn(doc):
                    next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")["widgets_values_named"] = {"step": 2}

                with self.assertRaisesRegex(ValueError, "SplitSigmas"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_wvn), self.schemas)

            with self.subTest(case="split_bypass", wf=wf):
                def mut_split_bypass(doc):
                    next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "SplitSigmas"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_bypass), self.schemas)

            with self.subTest(case="split_delete", wf=wf):
                def mut_split_delete(doc):
                    sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                    sched = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    in_lid = sp["inputs"][0]["link"]
                    out_lids = [lid for out in sp["outputs"] for lid in (out.get("links") or [])]
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != sp["id"]]
                    sched["outputs"][0]["links"] = out_lids
                    doc["links"] = [l for l in doc["links"] if l[0] != in_lid]
                    for l in doc["links"]:
                        if l[0] in out_lids:
                            l[1] = sched["id"]
                            l[2] = 0

                with self.assertRaisesRegex(ValueError, "SplitSigmas"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_delete), self.schemas)

            with self.subTest(case="sigmas_bypass_split_stage1_rejected", wf=wf):
                def mut_bypass_split_s1(doc):
                    ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                    s1_sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced" and n["id"] == 13)
                    s1_sig_lid = next(inp["link"] for inp in s1_sca["inputs"] if inp.get("name") == "sigmas")
                    sp["outputs"][0]["links"] = [x for x in sp["outputs"][0]["links"] if x != s1_sig_lid]
                    ms["outputs"][0]["links"].append(s1_sig_lid)
                    for l in doc["links"]:
                        if l[0] == s1_sig_lid:
                            l[1] = ms["id"]
                            l[2] = 0

                with self.assertRaisesRegex(ValueError, "SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_split_s1), self.schemas)

            with self.subTest(case="sigmas_swap_high_low_rejected", wf=wf):
                def mut_swap_sigmas(doc):
                    sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                    high_lids = list(sp["outputs"][0]["links"])
                    low_lids = list(sp["outputs"][1]["links"])
                    sp["outputs"][0]["links"] = low_lids
                    sp["outputs"][1]["links"] = high_lids
                    for l in doc["links"]:
                        if l[0] in high_lids:
                            l[2] = 1
                        elif l[0] in low_lids:
                            l[2] = 0

                with self.assertRaisesRegex(ValueError, "SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_swap_sigmas), self.schemas)

            with self.subTest(case="shared_random_noise_rejected", wf=wf):
                def mut_shared_rn(doc):
                    s1_sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced" and n["id"] == 13)
                    s2_sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced" and n["id"] == 16)
                    links_by_id = {l[0]: l for l in doc["links"]}
                    s1_lid = next(inp["link"] for inp in s1_sca["inputs"] if inp.get("name") == "noise")
                    s2_lid = next(inp["link"] for inp in s2_sca["inputs"] if inp.get("name") == "noise")
                    s1_rn_id = links_by_id[s1_lid][1]
                    s2_rn_id = links_by_id[s2_lid][1]
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != s2_rn_id]
                    s1_rn = next(n for n in doc["nodes"] if n["id"] == s1_rn_id)
                    s1_rn["outputs"][0]["links"].append(s2_lid)
                    for l in doc["links"]:
                        if l[0] == s2_lid:
                            l[1] = s1_rn_id

                with self.assertRaisesRegex(ValueError, "independent RandomNoise"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_shared_rn), self.schemas)

            with self.subTest(case="bypass_stage2_random_noise_rejected", wf=wf):
                def mut_bypass_s2_rn(doc):
                    rns = [n for n in doc["nodes"] if n["type"] == "RandomNoise"]
                    rns[1]["mode"] = 4

                with self.assertRaisesRegex(ValueError, "independent RandomNoise"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_s2_rn), self.schemas)

            for bad_seed in (42.5, True):
                with self.subTest(case="random_noise_non_int_seed_rejected", wf=wf, bad_seed=bad_seed):
                    def mut_bad_rn_seed(doc, bs=bad_seed):
                        rns = [n for n in doc["nodes"] if n["type"] == "RandomNoise"]
                        rns[1]["widgets_values"][0] = bs
                        rns[1]["widgets_values_named"]["noise_seed"] = bs

                    with self.assertRaisesRegex(ValueError, "must be strict int"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_bad_rn_seed), self.schemas)

            with self.subTest(case="random_noise_wvn_seed_drift_rejected", wf=wf):
                def mut_rn_wvn_drift(doc):
                    rns = [n for n in doc["nodes"] if n["type"] == "RandomNoise"]
                    rns[1]["widgets_values_named"]["noise_seed"] = rns[0]["widgets_values"][0]

                with self.assertRaisesRegex(ValueError, "widgets_values_named\\['noise_seed'\\].*out of sync"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_rn_wvn_drift), self.schemas)

            with self.subTest(case="duplicate_random_noise_seed_rejected", wf=wf):
                def mut_dup_rn_seed(doc):
                    rns = [n for n in doc["nodes"] if n["type"] == "RandomNoise"]
                    rns[1]["widgets_values"][0] = rns[0]["widgets_values"][0]
                    rns[1]["widgets_values_named"]["noise_seed"] = rns[0]["widgets_values"][0]

                with self.assertRaisesRegex(ValueError, "RandomNoise seeds must be distinct"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_dup_rn_seed), self.schemas)

            wrong_scale = 1.5 if float(VIDEO_RESOLUTION_SPECS[wf]["expected_widgets"][2]) == 2.0 else 2.0
            for field, val, target in (
                ("scale", wrong_scale, lambda u, v: u["widgets_values"].__setitem__(0, v)),
                ("scale_bool", True, lambda u, v: u["widgets_values"].__setitem__(0, v)),
                ("method", "bilinear", lambda u, v: u["widgets_values"].__setitem__(1, v)),
                (
                    "wvn",
                    {
                        "scale_by": wrong_scale,
                        "upscale_method": "nearest-exact",
                        "upscale_model": H3_NEURAL_UPSCALER_FILE,
                        "sharpness": H3_NEURAL_UPSCALER_SHARPNESS,
                    },
                    lambda u, v: u.__setitem__("widgets_values_named", v),
                ),
                ("bypass", 4, lambda u, v: u.__setitem__("mode", v)),
            ):
                with self.subTest(case=f"upscale_{field}", wf=wf):
                    def mut_up(doc, fn=target, v=val):
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        fn(up, v)

                    with self.assertRaisesRegex(ValueError, "QuantFuncH3LatentUpscale"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_up), self.schemas)

            with self.subTest(case="upscale_delete", wf=wf):
                def mut_up_delete(doc):
                    up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                    s1_samp = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced" and n["id"] == 13)
                    in_lids = {inp["link"] for inp in (up.get("inputs") or []) if inp.get("link") is not None}
                    lat_out_lid = up["outputs"][0]["links"][0]
                    int_lids = set(up["outputs"][1]["links"] + up["outputs"][2]["links"])
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != up["id"]]
                    s1_samp["outputs"][1]["links"] = [lat_out_lid]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x not in in_lids]
                        for inp in n.get("inputs") or []:
                            if inp.get("link") in int_lids:
                                inp["link"] = None
                    doc["links"] = [l for l in doc["links"] if l[0] not in in_lids and l[0] not in int_lids]
                    for l in doc["links"]:
                        if l[0] == lat_out_lid:
                            l[1] = s1_samp["id"]
                            l[2] = 1

                with self.assertRaisesRegex(ValueError, "QuantFuncH3LatentUpscale"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_up_delete), self.schemas)

        # (#17) Single-sampling forbids SplitSigmas & QuantFuncH3LatentUpscale
        for wf in flex_single:
            with self.subTest(case="single_forbids_split", wf=wf):
                def inject_split(doc):
                    sched = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    sig_lid = sched["outputs"][0]["links"][0]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    sched["outputs"][0]["links"] = [lid]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "SplitSigmas",
                        "mode": 0,
                        "inputs": [{"name": "sigmas", "type": "SIGMAS", "link": lid}],
                        "outputs": [
                            {"name": "high_sigmas", "type": "SIGMAS", "links": [sig_lid]},
                            {"name": "low_sigmas", "type": "SIGMAS", "links": []},
                        ],
                        "widgets_values": [2],
                    })
                    for l in doc["links"]:
                        if l[0] == sig_lid:
                            l[1] = nid
                    doc["links"].append([lid, sched["id"], 0, nid, 0, "SIGMAS"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "single-sampling.*must not contain"):
                    validate_workflow(wf, self._mutate_doc(wf, inject_split), self.schemas)

            with self.subTest(case="single_sigmas_indirect_rejected", wf=wf):
                def inject_flip_sigmas(doc):
                    ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    sig_lid = ms["outputs"][0]["links"][0]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    ms["outputs"][0]["links"] = [lid]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "FlipSigmas",
                        "mode": 0,
                        "inputs": [{"name": "sigmas", "type": "SIGMAS", "link": lid}],
                        "outputs": [{"name": "SIGMAS", "type": "SIGMAS", "links": [sig_lid]}],
                    })
                    for l in doc["links"]:
                        if l[0] == sig_lid:
                            l[1] = nid
                    doc["links"].append([lid, ms["id"], 0, nid, 0, "SIGMAS"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, inject_flip_sigmas), self.schemas)

            with self.subTest(case="single_forbids_upscale", wf=wf):
                def inject_upscale(doc):
                    samp = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced")
                    vdec = next(n for n in doc["nodes"] if n["type"] == "VAEDecode")
                    lat_lid = vdec["inputs"][0]["link"]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    samp["outputs"][0]["links"] = [lid if x == lat_lid else x for x in samp["outputs"][0]["links"]]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "QuantFuncH3LatentUpscale",
                        "mode": 0,
                        "inputs": [{"name": "samples", "type": "LATENT", "link": lid}],
                        "outputs": [{"name": "samples", "type": "LATENT", "links": [lat_lid]}],
                        "widgets_values": [1.5, "nearest-exact"],
                    })
                    for l in doc["links"]:
                        if l[0] == lat_lid:
                            l[1] = nid
                    doc["links"].append([lid, samp["id"], 0, nid, 0, "LATENT"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "single-sampling.*must not contain"):
                    validate_workflow(wf, self._mutate_doc(wf, inject_upscale), self.schemas)

        # (#18) Stage 1 canvas / ref_image_size & Stage 2 conditioning reuse
        for wf in flex_all:
            spec = H3_FLEX_6STEP_SPECS[wf]
            for idx, label in ((1, "width"), (2, "height"), (3, "length")):
                with self.subTest(case=f"stage1_{label}", wf=wf):
                    def mut_canvas(doc, i=idx, st=spec["stage1_type"]):
                        s1 = next(n for n in doc["nodes"] if n["type"] == st)
                        s1["widgets_values"][i] = 768

                    with self.assertRaisesRegex(ValueError, f"canvas|{label}"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_canvas), self.schemas)

            with self.subTest(case="stage1_wvn_drift", wf=wf):
                def mut_canvas_wvn(doc, st=spec["stage1_type"]):
                    s1 = next(n for n in doc["nodes"] if n["type"] == st)
                    s1["widgets_values_named"]["width"] = 768

                with self.assertRaisesRegex(ValueError, "canvas|width"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_canvas_wvn), self.schemas)

            if spec["ref_image_size"] is not None:
                with self.subTest(case="ref_image_size", wf=wf):
                    def mut_ref_size(doc, st=spec["stage1_type"]):
                        s1 = next(n for n in doc["nodes"] if n["type"] == st)
                        s1["widgets_values"][4] = "longest"
                        s1["widgets_values_named"]["ref_image_size"] = "longest"

                    with self.assertRaisesRegex(ValueError, "ref_image_size"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_ref_size), self.schemas)

        for wf in flex_double:
            s2_type = H3_FLEX_6STEP_SPECS[wf]["stage2_type"]
            with self.subTest(case="stage2_bypass", wf=wf):
                def mut_s2_bypass(doc, t=s2_type):
                    next(n for n in doc["nodes"] if n["type"] == t)["mode"] = 4

                with self.assertRaisesRegex(ValueError, "Stage2"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_s2_bypass), self.schemas)

            with self.subTest(case="stage2_delete", wf=wf):
                def mut_s2_delete(doc, t=s2_type, st=H3_FLEX_6STEP_SPECS[wf]["stage1_type"]):
                    s1 = next(n for n in doc["nodes"] if n["type"] == st)
                    s2 = next(n for n in doc["nodes"] if n["type"] == t)
                    in_lids = {inp["link"] for inp in s2["inputs"] if inp.get("link") is not None}
                    out_lid = s2["outputs"][0]["links"][0]
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != s2["id"]]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x not in in_lids]
                    s1["outputs"][0]["links"].append(out_lid)
                    doc["links"] = [l for l in doc["links"] if l[0] not in in_lids]
                    for l in doc["links"]:
                        if l[0] == out_lid:
                            l[1] = s1["id"]

                with self.assertRaisesRegex(ValueError, "Stage2"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_s2_delete), self.schemas)

        # (#19) SaveVideo prefix collision & wvn drift
        for wf in ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json"):
            with self.subTest(case="save_prefix_collision", wf=wf):
                def mut_save_wv(doc):
                    sv = next(n for n in doc["nodes"] if n["type"] == "SaveVideo")
                    sv["widgets_values"][0] = "video/QuantFunc_H3_fl2va"
                    sv["widgets_values_named"]["filename_prefix"] = "video/QuantFunc_H3_fl2va"

                with self.assertRaisesRegex(ValueError, "SaveVideo.*filename_prefix"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_save_wv), self.schemas)

            with self.subTest(case="save_prefix_wvn_drift", wf=wf):
                def mut_save_wvn(doc):
                    sv = next(n for n in doc["nodes"] if n["type"] == "SaveVideo")
                    sv["widgets_values_named"]["filename_prefix"] = "video/QuantFunc_H3_fl2va"

                with self.assertRaisesRegex(ValueError, "SaveVideo.*filename_prefix"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_save_wvn), self.schemas)

        # (#20) MarkdownNote stale steps / missing fields / wrong sparse_attn or attention mode
        for wf in flex_all:
            spec = H3_FLEX_6STEP_SPECS[wf]
            stale_replacements = [
                ("6 total steps", "8 total steps"),
                ("6 total steps", "2+4"),
                ("lcm", "res_multistep"),
                (H3_FLEX_SCHEDULER_TYPE, "BasicScheduler"),
                ("6 / 7 / 8 / 9 / 10", "1.0, 0.5, 0.0"),
                (spec["transformer"], "minimax_h3_fl2va_4step_quantfunc_int4_r128.safetensors"),
                (spec["transformer"], "minimax_h3_fl2va_quantfunc_int4_r64_base.safetensors"),
                ("Comfy-Org/MiniMax-H3", "REMOVED_REPO"),
                ("QuantFunc INT4", "REMOVED_INT4"),
                (spec["lora"], "other_lora.safetensors"),
                (spec["expected_note_mode"], "sparse_attn balanced"),
                (spec["expected_note_mode"], "sparse_attn off"),
                (spec["expected_note_qe"], "quality_enhance off"),
                (spec["expected_note_attn"], spec["expected_note_attn"][:-1]),
                (spec["expected_note_attn"], "attention auto."),
                ("saved as `int8`", "default `auto`"),
                ("saved as `fast`", "kept `off` by default"),
                ("本工作流预置 **`int8`**", "默认 `auto`"),
                ("本工作流预置 **`fast`**", "默认关闭（**`off`**）"),
            ]
            if not spec["double_sampling"]:
                stale_replacements.append(("6 total steps", "3+3"))
                stale_append_tokens = ("3+3", "2+4", "8-step", "8 步", "r64_base", "res_multistep", "BasicScheduler", "ManualSigmas", "quality_enhance off")
            else:
                stale_replacements.extend([
                    ("3+3", "3+5"),
                    ("3+3", "2+4"),
                    ("Stage 1 runs 3 steps", "Stage 1 runs 2 steps"),
                    ("remaining 3 steps", "remaining 5 steps"),
                    ("remaining 3 steps", "remaining 4 steps"),
                    ("跑 3 步", "跑 2 步"),
                    ("剩余 3 步", "剩余 4 步"),
                    ("independent Stage 2 RandomNoise", "shared RandomNoise"),
                ])
                stale_append_tokens = ("2+4", "8-step", "8 步", "r64_base", "Stage 1 runs 2 steps", "remaining 4 steps", "跑 2 步", "剩余 4 步", "res_multistep", "BasicScheduler", "ManualSigmas", "quality_enhance off")
            for old_s, new_s in stale_replacements:
                with self.subTest(case="note_parity", wf=wf, old=old_s, new=new_s):
                    def mut_note(doc, o=old_s, n=new_s):
                        _sync_note(doc, lambda t: t.replace(o, n))

                    with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_note), self.schemas)
            for stale_tok in stale_append_tokens:
                with self.subTest(case="note_stale_flex_append", wf=wf, stale=stale_tok):
                    with self.assertRaisesRegex(ValueError, "contains stale"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d, s=stale_tok: _sync_note(d, lambda t: t + f"\n{s}")), self.schemas)
            for stale_append in ("default `auto`", "kept `off` by default", "默认 `auto`", "默认关闭（**`off`**）"):
                with self.subTest(case="note_stale_append", wf=wf, stale=stale_append):
                    with self.assertRaisesRegex(ValueError, "contains stale default"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d, s=stale_append: _sync_note(d, lambda t: t + f"\n{s}")), self.schemas)

    def test_mutation_fixed_seed_rejected(self):
        # Every seed node across all 16 workflows (including Stage 2 KSampler[11] in Krea2 double-sampling)
        for wf in sorted(EXPECTED_WORKFLOWS):
            doc0 = json.loads(self.raw_workflows[wf])
            seed_ids = [n["id"] for n in doc0["nodes"] if n.get("type") in ("KSampler", "RandomNoise")]
            self.assertGreaterEqual(len(seed_ids), 1, f"{wf} missing seed nodes")
            for nid in seed_ids:
                for bad_ctrl in ("fixed", "increment", "decrement"):
                    with self.subTest(wf=wf, nid=nid, bad_ctrl=bad_ctrl):
                        def m(doc, target_id=nid, val=bad_ctrl):
                            node = next(n for n in doc["nodes"] if n["id"] == target_id)
                            node["widgets_values"][1] = val

                        with self.assertRaisesRegex(ValueError, "randomize"):
                            validate_workflow(wf, self._mutate_doc(wf, m), self.schemas)

    def test_docs_bilingual_and_guidance_parity(self):
        for rel in ("README.md", "docs/USER_GUIDE.md"):
            with self.subTest(doc=rel):
                _validate_docs_bilingual_and_guidance(rel, (PLUGIN / rel).read_text(encoding="utf-8"))
        _validate_doc_upscaler_guidance("README_zh.md", (PLUGIN / "README_zh.md").read_text(encoding="utf-8"))

    def test_mutation_bilingual_quality_note_rejected(self):
        def _replace_note(doc, old_s, new_s):
            note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
            text = note["widgets_values"][0].replace(old_s, new_s)
            note["widgets_values"][0] = text
            if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                note["widgets_values_named"]["text"] = text

        def _append_note(doc, suffix):
            note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
            text = note["widgets_values"][0] + suffix
            note["widgets_values"][0] = text
            if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                note["widgets_values_named"]["text"] = text

        # 1. Missing MarkdownNote id=1, malformed widgets_values, and widgets_values_named['text'] drift
        wf_krea = "QuantFunc-Krea2-t2i.json"
        with self.assertRaisesRegex(ValueError, "missing MarkdownNote id=1"):
            validate_workflow(
                wf_krea,
                self._mutate_doc(wf_krea, lambda d: d["nodes"].__setitem__(slice(None), [n for n in d["nodes"] if n.get("id") != 1])),
                self.schemas,
            )

        for bad_wv in (None, [], [123]):
            with self.subTest(case="bad_note_wv", bad_wv=bad_wv):
                def m_bad_wv(doc, val=bad_wv):
                    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
                    note["widgets_values"] = val

                with self.assertRaisesRegex(ValueError, "missing widgets_values\\[0\\] text"):
                    validate_workflow(wf_krea, self._mutate_doc(wf_krea, m_bad_wv), self.schemas)

        def m_note_wvn_drift(doc):
            note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
            note["widgets_values_named"] = {"text": "stale note"}

        with self.assertRaisesRegex(ValueError, "widgets_values_named\\['text'\\] out of sync"):
            validate_workflow(wf_krea, self._mutate_doc(wf_krea, m_note_wvn_drift), self.schemas)

        # 2. All 9/9 general bilingual/quality tokens must be present
        for wf in (wf_krea, "QuantFunc-LTX25-t2v.json", "QuantFunc-QwenImage21-t2i.json"):
            for bad_tok in _BILINGUAL_NOTE_REQUIRED_TOKENS:
                with self.subTest(wf=wf, stripped=bad_tok):
                    with self.assertRaisesRegex(ValueError, "missing bilingual/quality token"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d, t=bad_tok: _replace_note(d, t, "REMOVED")), self.schemas)

        # 3. All 3/3 video cache tokens required on video loaders (LTX-2.5, MiniMax-H3)
        for v_wf in ("QuantFunc-LTX25-t2v.json", "QuantFunc-MiniMaxH3-fl2va-4step.json"):
            for cache_tok in _VIDEO_CACHE_NOTE_TOKENS:
                with self.subTest(wf=v_wf, stripped_cache=cache_tok):
                    with self.assertRaisesRegex(ValueError, "missing video cache token"):
                        validate_workflow(v_wf, self._mutate_doc(v_wf, lambda d, t=cache_tok: _replace_note(d, t, "REMOVED")), self.schemas)

        # 4. Cache widgets must NOT be documented on image loaders (Krea-2, Qwen-Image-2.1)
        for img_wf in (wf_krea, "QuantFunc-QwenImage21-t2i.json"):
            for bad_cache in ("block_cache", "step_cache"):
                with self.subTest(wf=img_wf, planted_cache=bad_cache):
                    with self.assertRaisesRegex(ValueError, "has no cache widget"):
                        validate_workflow(img_wf, self._mutate_doc(img_wf, lambda d, c=bad_cache: _append_note(d, f"\n- {c}")), self.schemas)

        # 5. All 5/5 MiniMax-H3 480p single-stage vs double-sampling tokens, 6/6 quality_enhance default-ON & scene tokens, and stale default-OFF rejection
        for h3_wf in (
            "QuantFunc-MiniMaxH3-fl2va-4step.json",
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
        ):
            for bad_tok in _H3_480P_NOTE_TOKENS:
                with self.subTest(wf=h3_wf, stripped=bad_tok):
                    with self.assertRaisesRegex(ValueError, "480p"):
                        validate_workflow(h3_wf, self._mutate_doc(h3_wf, lambda d, t=bad_tok: _replace_note(d, t, "REMOVED")), self.schemas)
            for qe_tok in _H3_QE_SCENE_TOKENS:
                with self.subTest(wf=h3_wf, stripped_qe_scene=qe_tok):
                    with self.assertRaisesRegex(ValueError, "quality_enhance scene guidance"):
                        validate_workflow(h3_wf, self._mutate_doc(h3_wf, lambda d, t=qe_tok: _replace_note(d, t, "REMOVED")), self.schemas)
            for stale_off in _H3_QE_STALE_DEFAULT_OFF_TOKENS:
                with self.subTest(wf=h3_wf, stale_default_off=stale_off):
                    with self.assertRaisesRegex(ValueError, "stale default-off wording"):
                        validate_workflow(h3_wf, self._mutate_doc(h3_wf, lambda d, s=stale_off: _append_note(d, f"\n{s}")), self.schemas)

        # 5b. All 4/4 Ref2VA combat/fighting sparse_attn=off tokens across all 4 Ref2VA variants
        for ref_wf in (
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
        ):
            for combat_tok in _H3_REF2VA_COMBAT_TOKENS:
                with self.subTest(wf=ref_wf, stripped_combat=combat_tok):
                    with self.assertRaisesRegex(ValueError, "combat sparse_attn off guidance"):
                        validate_workflow(ref_wf, self._mutate_doc(ref_wf, lambda d, t=combat_tok: _replace_note(d, t, "REMOVED")), self.schemas)

        # 5c. Reject broken CommonMark CJK bold formatting on MiniMax-H3 and Qwen-Image-2.1
        for bold_wf in ("QuantFunc-MiniMaxH3-fl2va-4step.json", "QuantFunc-QwenImage21-t2i.json"):
            with self.subTest(case="reverted_broken_cjk_bold", wf=bold_wf):
                with self.assertRaisesRegex(ValueError, "broken CommonMark CJK bold"):
                    validate_workflow(
                        bold_wf,
                        self._mutate_doc(
                            bold_wf,
                            lambda d: _replace_note(d, "本工作流默认已**开启**（`ON`）以", "本工作流默认已**开启（`ON`）**以"),
                        ),
                        self.schemas,
                    )
            with self.subTest(case="generic_broken_cjk_bold", wf=bold_wf):
                with self.assertRaisesRegex(ValueError, "broken CommonMark CJK bold"):
                    validate_workflow(
                        bold_wf,
                        self._mutate_doc(bold_wf, lambda d: _append_note(d, "\n**测试（`X`）**字")),
                        self.schemas,
                    )

        # 6. NOTE_PARTS inner-vocab canary rejected across ALL 4 model families (without spelling banned words)
        with mock.patch.object(bt, "NOTE_PARTS", bt.NOTE_PARTS | {bt.h("zqvcanary")}):
            for wf in (wf_krea, "QuantFunc-LTX25-t2v.json", "QuantFunc-MiniMaxH3-fl2va-4step.json", "QuantFunc-QwenImage21-t2i.json"):
                with self.subTest(case="note_parts_canary", wf=wf):
                    with self.assertRaisesRegex(ValueError, "banned/inner-vocab terms"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d: _append_note(d, "\nzqvcanary")), self.schemas)

        # 7. Seed widgets_values_named drift, truncated widgets_values, and zero seed nodes
        def m_wvn_drift(doc):
            ks = next(n for n in doc["nodes"] if n["type"] == "KSampler")
            ks["widgets_values_named"] = {"control_after_generate": "fixed"}

        with self.assertRaisesRegex(ValueError, "widgets_values_named\\['control_after_generate'\\]"):
            validate_workflow(wf_krea, self._mutate_doc(wf_krea, m_wvn_drift), self.schemas)

        def m_trunc(doc):
            rn = next(n for n in doc["nodes"] if n["type"] == "RandomNoise")
            rn["widgets_values"] = [42]

        with self.assertRaisesRegex(ValueError, "malformed widgets_values"):
            validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", m_trunc), self.schemas)

        with self.assertRaisesRegex(ValueError, "zero KSampler/RandomNoise seed nodes"):
            _validate_all_seeds_randomize("empty.json", {"nodes": []})

    def test_mutation_docs_bilingual_and_guidance_rejected(self):
        for rel in ("README.md", "docs/USER_GUIDE.md"):
            raw = (PLUGIN / rel).read_text(encoding="utf-8")
            for tok in _DOCS_REQUIRED_TOKENS:
                with self.subTest(doc=rel, stripped=tok):
                    with self.assertRaisesRegex(ValueError, "missing required guidance token"):
                        _validate_docs_bilingual_and_guidance(rel, raw.replace(tok, "REMOVED"))
            for stale_off in _DOCS_STALE_QE_OFF_TOKENS:
                with self.subTest(doc=rel, stale_qe_off=stale_off):
                    with self.assertRaisesRegex(ValueError, "stale quality_enhance default-off wording"):
                        _validate_docs_bilingual_and_guidance(rel, raw + f"\n{stale_off}\n")
            for scope_tok in ("video loaders", "视频加载器"):
                with self.subTest(doc=rel, stripped_scope=scope_tok):
                    with self.assertRaisesRegex(ValueError, "scope to video loaders"):
                        _validate_docs_bilingual_and_guidance(rel, re.sub(re.escape(scope_tok), "all loaders", raw, flags=re.I))
            with self.subTest(doc=rel, case="plain_decimal_in_qe_para"):
                mut = raw.replace("(`0`)", "(`0.0`)", 1) if "(`0`)" in raw else raw.replace("`0`", "`0.0`", 1)
                with self.assertRaisesRegex(ValueError, "disallowed plain pattern"):
                    _validate_docs_bilingual_and_guidance(rel, mut)
            with self.subTest(doc=rel, case="note_parts_canary"):
                with mock.patch.object(bt, "NOTE_PARTS", bt.NOTE_PARTS | {bt.h("zqvcanary")}):
                    mut = raw.replace("quality_enhance", "quality_enhance zqvcanary", 1)
                    with self.assertRaisesRegex(ValueError, "banned/NOTE_PARTS terms"):
                        _validate_docs_bilingual_and_guidance(rel, mut)
            all_h3_wfs = sorted(set(H3_LIGHTX2V_4STEP_SPECS) | set(H3_FLEX_6STEP_SPECS))
            for h3_wf in all_h3_wfs:
                needle = f"`{h3_wf}`" if rel == "docs/USER_GUIDE.md" else h3_wf
                with self.subTest(doc=rel, h3_row_qe=h3_wf):
                    mut = "\n".join(
                        ln.replace("`quality_enhance` on", "`quality_enhance` off") if needle in ln else ln
                        for ln in raw.splitlines()
                    )
                    with self.assertRaisesRegex(ValueError, h3_wf):
                        _validate_docs_bilingual_and_guidance(rel, mut)
                with self.subTest(doc=rel, h3_row_stale_r64=h3_wf):
                    mut = "\n".join(
                        ln.replace("official `INT8 ConvRot`", "`r64_base`") if needle in ln else ln
                        for ln in raw.splitlines()
                    )
                    with self.assertRaisesRegex(ValueError, h3_wf):
                        _validate_docs_bilingual_and_guidance(rel, mut)
                if h3_wf in H3_LIGHTX2V_4STEP_SPECS:
                    for doc_case, old_s, new_s in (
                        ("4step_row_lora", "LightX2V 4-step LoRA", "base only"),
                        ("4step_row_sched", "`res_multistep` + `BasicScheduler`", "`lcm` + `QuantFuncH3FlexScheduler`"),
                    ):
                        with self.subTest(doc=rel, case=doc_case, h3_wf=h3_wf):
                            mut = "\n".join(
                                ln.replace(old_s, new_s) if needle in ln else ln
                                for ln in raw.splitlines()
                            )
                            with self.assertRaisesRegex(ValueError, h3_wf):
                                _validate_docs_bilingual_and_guidance(rel, mut)
                    if H3_LIGHTX2V_4STEP_SPECS[h3_wf]["double_sampling"]:
                        exp_s1_str = "672x384" if "fl2va" in h3_wf else "896x512"
                        for old_st, new_st in (
                            ("1+3", "3+5"),
                            ("1+3", "2+2"),
                            (f"1 step at {exp_s1_str}", f"3 steps at {exp_s1_str}"),
                            (f"1 step at {exp_s1_str}", f"2 steps at {exp_s1_str}"),
                            ("3 steps at 1344x768", "5 steps at 1344x768"),
                            ("3 steps at 1344x768", "2 steps at 1344x768"),
                        ):
                            with self.subTest(doc=rel, case="4step_double_split", h3_wf=h3_wf, old=old_st, new=new_st):
                                mut = "\n".join(
                                    ln.replace(old_st, new_st) if needle in ln else ln
                                    for ln in raw.splitlines()
                                )
                                with self.assertRaisesRegex(ValueError, h3_wf):
                                    _validate_docs_bilingual_and_guidance(rel, mut)
                if h3_wf in H3_FLEX_6STEP_SPECS:
                    for doc_case, old_s, new_s in (
                        ("flex_row_lcm", "`lcm` + `QuantFuncH3FlexScheduler`", "`res_multistep`"),
                        ("flex_row_range", "6/7/8/9/10", "6/8"),
                        ("flex_row_stale_manual", "6/7/8/9/10 dropdown", "6/7/8/9/10 dropdown (ManualSigmas)"),
                    ):
                        with self.subTest(doc=rel, case=doc_case, h3_wf=h3_wf):
                            mut = "\n".join(
                                ln.replace(old_s, new_s) if needle in ln else ln
                                for ln in raw.splitlines()
                            )
                            with self.assertRaisesRegex(ValueError, h3_wf):
                                _validate_docs_bilingual_and_guidance(rel, mut)
                    if H3_FLEX_6STEP_SPECS[h3_wf]["double_sampling"]:
                        with self.subTest(doc=rel, flex_row_3plus3=h3_wf):
                            mut = "\n".join(
                                ln.replace("3+3", "2+4") if needle in ln else ln
                                for ln in raw.splitlines()
                            )
                            with self.assertRaisesRegex(ValueError, "3\\+3"):
                                _validate_docs_bilingual_and_guidance(rel, mut)
                        exp_s1_str = "672x384" if "fl2va" in h3_wf else "896x512"
                        for old_st, new_st in ((f"3 steps at {exp_s1_str}", f"2 steps at {exp_s1_str}"), ("3 steps at 1344x768", "4 steps at 1344x768")):
                            with self.subTest(doc=rel, flex_row_steps=h3_wf, old=old_st):
                                mut = "\n".join(
                                    ln.replace(old_st, new_st) if needle in ln else ln
                                    for ln in raw.splitlines()
                                )
                                with self.assertRaisesRegex(ValueError, f"3 steps at {exp_s1_str}"):
                                    _validate_docs_bilingual_and_guidance(rel, mut)
            with self.subTest(doc=rel, case="missing_320p_with_tier_list"):
                with self.assertRaisesRegex(ValueError, "without 320p and 768p"):
                    _validate_docs_bilingual_and_guidance(rel, raw.replace("320p", "240p"))
            for vr_tok in ("QuantFunc Video Resolution", "QuantFuncVideoResolution"):
                with self.subTest(doc=rel, stripped_vr=vr_tok):
                    with self.assertRaisesRegex(ValueError, "QuantFunc Video Resolution"):
                        _validate_docs_bilingual_and_guidance(rel, raw.replace(vr_tok, "ManualPixelInput"))
            for up_tok in (H3_NEURAL_UPSCALER_URL, "ComfyUI/models/latent_upscale_models/"):
                with self.subTest(doc=rel, stripped_upscaler_doc=up_tok):
                    with self.assertRaisesRegex(ValueError, "missing neural upscaler guidance token"):
                        _validate_docs_bilingual_and_guidance(
                            rel,
                            raw.replace(up_tok, "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler"),
                        )
            if rel == "docs/USER_GUIDE.md":
                with self.subTest(doc=rel, case="ltx25_row_missing_preset"):
                    mut = raw.replace("; `attention_backend` int8, `sparse_attn` fast", "", 1)
                    with self.assertRaisesRegex(ValueError, "QuantFunc-LTX25-t2v.json row"):
                        _validate_docs_bilingual_and_guidance(rel, mut)
                with self.subTest(doc=rel, case="stale_model_family_rejected"):
                    with self.assertRaisesRegex(ValueError, "model_family"):
                        _validate_docs_bilingual_and_guidance(rel, raw + "\npick model_family\n")
                for video_tip in ("LTX-2.5 and MiniMax-H3", "LTX-2.5 与 MiniMax-H3"):
                    with self.subTest(doc=rel, stripped_video_tip=video_tip):
                        with self.assertRaisesRegex(ValueError, "unified video preset mention"):
                            _validate_docs_bilingual_and_guidance(rel, raw.replace(video_tip, "MiniMax-H3"))
        zh_raw = (PLUGIN / "README_zh.md").read_text(encoding="utf-8")
        for up_tok in (
            H3_NEURAL_UPSCALER_FILE,
            H3_NEURAL_UPSCALER_URL,
            "ComfyUI/models/latent_upscale_models/",
        ):
            with self.subTest(doc="README_zh.md", stripped_upscaler_doc=up_tok):
                with self.assertRaisesRegex(ValueError, "missing neural upscaler guidance token"):
                    _validate_doc_upscaler_guidance(
                        "README_zh.md",
                        zh_raw.replace(up_tok, "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler"),
                    )

    def test_video_resolution_wiring_mutations_fail(self):
        # M08: all 8 mutation classes across all 9 video workflows must fail loudly.
        for wf, spec in sorted(VIDEO_RESOLUTION_SPECS.items()):
            # (1) Unplug each outgoing link from QuantFuncVideoResolution individually
            doc0 = json.loads(self.raw_workflows[wf])
            vr0 = next(n for n in doc0["nodes"] if n["type"] == "QuantFuncVideoResolution")
            out_links = [
                (s_idx, lid)
                for s_idx, out in enumerate(vr0["outputs"])
                for lid in (out.get("links") or [])
            ]
            self.assertGreaterEqual(len(out_links), 2, wf)
            for s_idx, lid in out_links:
                with self.subTest(case="unplug_vr_link", wf=wf, slot=s_idx, lid=lid):
                    def mut_unplug(doc, slot=s_idx, target_lid=lid):
                        vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                        vr["outputs"][slot]["links"] = [x for x in vr["outputs"][slot]["links"] if x != target_lid]
                        for n in doc["nodes"]:
                            for inp in n.get("inputs") or []:
                                if inp.get("link") == target_lid:
                                    inp["link"] = None
                        doc["links"] = [l for l in doc["links"] if l[0] != target_lid]

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_unplug), self.schemas)

            # (2) Swap width (slot 0) and stage1_width (slot 2)
            with self.subTest(case="swap_width_and_stage1_width", wf=wf):
                def mut_swap_w(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    l0 = list(vr["outputs"][0]["links"])
                    l2 = list(vr["outputs"][2]["links"])
                    vr["outputs"][0]["links"] = l2
                    vr["outputs"][2]["links"] = l0
                    for l in doc["links"]:
                        if l[0] in l0:
                            l[2] = 2
                        elif l[0] in l2:
                            l[2] = 0

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_swap_w), self.schemas)

            # (3) Wrong upscale_ratio, stale model_family, bad output port name, or wrong size
            wrong_ratio = 1.5 if float(spec["expected_widgets"][2]) == 2.0 else 2.0
            for bad_ratio in (wrong_ratio, True, "1.5"):
                with self.subTest(case="wrong_upscale_ratio", wf=wf, bad_ratio=bad_ratio):
                    def mut_ratio(doc, br=bad_ratio):
                        vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                        vr["widgets_values"][2] = br
                        vr["widgets_values_named"]["upscale_ratio"] = br

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_ratio), self.schemas)

            with self.subTest(case="stale_model_family_named", wf=wf):
                def mut_stale_fam(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    vr["widgets_values_named"]["model_family"] = "MiniMax-H3"

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_stale_fam), self.schemas)

            with self.subTest(case="stale_output_port_name", wf=wf):
                def mut_out_name(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    vr["outputs"][0]["name"] = "width"

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_out_name), self.schemas)

            with self.subTest(case="vr_stale_size", wf=wf):
                def mut_vr_size(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    vr["size"] = [320, 236]

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_vr_size), self.schemas)

            # (4) Unplug target_width / target_height / upscale_method individually on double-sampling workflows
            if spec["kind"] == "h3_double":
                for slot_name in ("target_width", "target_height", "upscale_method"):
                    with self.subTest(case="unplug_upscale_target", wf=wf, slot=slot_name):
                        def mut_unplug_up(doc, sn=slot_name):
                            vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                            up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                            inp = next(i for i in up["inputs"] if i.get("name") == sn)
                            lid = inp["link"]
                            inp["link"] = None
                            for out in vr["outputs"]:
                                out["links"] = [x for x in (out.get("links") or []) if x != lid]
                            doc["links"] = [l for l in doc["links"] if l[0] != lid]

                        with self.assertRaises(ValueError):
                            validate_workflow(wf, self._mutate_doc(wf, mut_unplug_up), self.schemas)

                with self.subTest(case="upscale_method_wrong_link_type", wf=wf):
                    def mut_method_type(doc):
                        vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        lid = next(i["link"] for i in up["inputs"] if i.get("name") == "upscale_method")
                        vr["outputs"][4]["type"] = "INT"
                        for i in up["inputs"]:
                            if i.get("name") == "upscale_method":
                                i["type"] = "INT"
                        for l in doc["links"]:
                            if l[0] == lid:
                                l[5] = "INT"

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_method_type), self.schemas)

                with self.subTest(case="upscale_method_wrong_slot", wf=wf):
                    def mut_method_slot(doc):
                        vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        lid = next(i["link"] for i in up["inputs"] if i.get("name") == "upscale_method")
                        vr["outputs"][4]["links"] = []
                        vr["outputs"][0]["links"].append(lid)
                        for l in doc["links"]:
                            if l[0] == lid:
                                l[2] = 0

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_method_slot), self.schemas)

                # (8) Mutate QuantFuncH3LatentUpscale widgets_values length and drop shape:7
                with self.subTest(case="upscale_widget_len_3", wf=wf):
                    def mut_up_len(doc):
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        up["widgets_values"].append(704)

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_up_len), self.schemas)

                with self.subTest(case="upscale_drop_shape7", wf=wf):
                    def mut_shape(doc):
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        for inp in up["inputs"]:
                            if inp.get("name") == "target_width":
                                inp.pop("shape", None)

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_shape), self.schemas)

            with self.subTest(case="vr_wvn_method_drift", wf=wf):
                def mut_wvn_method(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    vr["widgets_values_named"]["upscale_method"] = "bilinear"

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wvn_method), self.schemas)

            with self.subTest(case="vr_overlap_detected", wf=wf):
                def mut_overlap(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    s1 = next(n for n in doc["nodes"] if n.get("type") == spec["stage1_type"])
                    vr["pos"] = list(s1["pos"])

                with self.assertRaisesRegex(ValueError, "overlaps"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_overlap), self.schemas)

            # (5) Desync resolution/aspect_ratio vs Stage 1/Stage 2 fallback dimensions
            with self.subTest(case="fallback_desync", wf=wf):
                def mut_res(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    vr["widgets_values"][0] = "1080p"
                    vr["widgets_values_named"]["resolution"] = "1080p"

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_res), self.schemas)

            # (6) Non-active QuantFuncVideoResolution mode (bypass=4 / mute=2)
            for bad_mode in (4, 2):
                with self.subTest(case="vr_inactive_mode", wf=wf, mode=bad_mode):
                    def mut_mode(doc, m=bad_mode):
                        vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                        vr["mode"] = m

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_mode), self.schemas)

            # (7) Drift widgets_values vs widgets_values_named on QuantFuncVideoResolution
            with self.subTest(case="vr_wvn_drift", wf=wf):
                def mut_wvn(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    vr["widgets_values_named"]["aspect_ratio"] = "21:9 (Ultrawide)"

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wvn), self.schemas)

            with self.subTest(case="vr_wvn_ratio_drift", wf=wf):
                def mut_wvn_ratio(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    vr["widgets_values_named"]["upscale_ratio"] = 1.75

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wvn_ratio), self.schemas)

    # M07: Double-sampling neural upscaler, per-workflow ratios/schedules, CAS wiring, and path-traversal mutations
    def test_mutation_h3_double_sampling_neural_upscaler_schedules_and_cas_rejected(self):
        all_double = (
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
        )
        for wf in all_double:
            # (1) upscale_model reverted to "none"
            with self.subTest(case="upscale_model_none", wf=wf):
                def mut_none(doc):
                    up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                    up["widgets_values"][2] = "none"
                    up["widgets_values_named"]["upscale_model"] = "none"

                with self.assertRaisesRegex(ValueError, "QuantFuncH3LatentUpscale"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_none), self.schemas)

            # (2) sharpness dropped or altered
            for bad_sh in (1, 0, 7, True):
                with self.subTest(case="bad_sharpness", wf=wf, bad_sh=bad_sh):
                    def mut_sh(doc, s=bad_sh):
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        up["widgets_values"][3] = s
                        up["widgets_values_named"]["sharpness"] = s

                    with self.assertRaisesRegex(ValueError, "QuantFuncH3LatentUpscale"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_sh), self.schemas)

            with self.subTest(case="drop_sharpness_widget", wf=wf):
                def mut_drop_sh(doc):
                    up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                    up["widgets_values"] = up["widgets_values"][:3]
                    up["widgets_values_named"].pop("sharpness", None)

                with self.assertRaisesRegex(ValueError, "QuantFuncH3LatentUpscale"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_drop_sh), self.schemas)

            # (3) path traversal in upscale_model rejected by hygiene
            with self.subTest(case="upscale_model_traversal", wf=wf):
                def mut_trav(doc):
                    up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                    up["widgets_values"][2] = "../evil.safetensors"
                    up["widgets_values_named"]["upscale_model"] = "../evil.safetensors"

                with self.assertRaisesRegex(ValueError, "path traversal"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_trav), self.schemas)

            # (3b) node title, properties.models auto-download metadata & EN/ZH MarkdownNote guidance enforced
            for bad_title_case, bad_title in (
                ("stale_upscale_title", "Upscale latent (size & method from QuantFunc Video Resolution)"),
                ("missing_upscale_title", None),
            ):
                with self.subTest(case=bad_title_case, wf=wf):
                    def mut_title(doc, t=bad_title):
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        if t is None:
                            up.pop("title", None)
                        else:
                            up["title"] = t

                    with self.assertRaisesRegex(ValueError, "QuantFuncH3LatentUpscale title"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_title), self.schemas)

            for bad_case, mut_fn in (
                ("missing_properties", lambda u: u.pop("properties", None)),
                ("non_dict_properties", lambda u: u.__setitem__("properties", [])),
                ("missing_models_prop", lambda u: u.get("properties", {}).pop("models", None)),
                ("non_list_models", lambda u: u["properties"].__setitem__("models", {})),
                ("empty_models_list", lambda u: u["properties"].__setitem__("models", [])),
                ("duplicate_models_entry", lambda u: u["properties"]["models"].append(dict(u["properties"]["models"][0]))),
                ("extra_model_key", lambda u: u["properties"]["models"][0].__setitem__("extra", "unexpected")),
                ("wrong_model_dir", lambda u: u["properties"]["models"][0].__setitem__("directory", "diffusion_models")),
                ("wrong_model_url", lambda u: u["properties"]["models"][0].__setitem__("url", "https://example.com/bad.safetensors")),
                ("wrong_model_name", lambda u: u["properties"]["models"][0].__setitem__("name", "other.safetensors")),
            ):
                with self.subTest(case=bad_case, wf=wf):
                    def mut_props(doc, fn=mut_fn):
                        up = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3LatentUpscale")
                        fn(up)

                    with self.assertRaisesRegex(ValueError, "properties\\.models"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_props), self.schemas)

            zh_marker = "### 用法说明（中文）"
            for sec_label in ("EN", "ZH"):
                for missing_tok in (
                    "ComfyUI/models/latent_upscale_models/",
                    H3_NEURAL_UPSCALER_URL,
                    "QuantFunc MiniMax-H3 Latent Upscale",
                    "`upscale_model`",
                ):
                    with self.subTest(case=f"missing_{sec_label}_note_guidance", wf=wf, missing_tok=missing_tok):
                        def mut_note(doc, sec=sec_label, tok=missing_tok):
                            note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
                            en_part, zh_part = note["widgets_values"][0].split(zh_marker, 1)
                            if sec == "EN":
                                en_part = en_part.replace(tok, "REMOVED")
                            else:
                                zh_part = zh_part.replace(tok, "REMOVED")
                            updated = en_part + zh_marker + zh_part
                            note["widgets_values"][0] = updated
                            if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                                note["widgets_values_named"]["text"] = updated

                        with self.assertRaisesRegex(ValueError, f"MarkdownNote id=1 {sec_label} section missing"):
                            validate_workflow(wf, self._mutate_doc(wf, mut_note), self.schemas)

            # (4) Direct VAEDecode -> CreateVideo link broken or removed QuantFuncImageCAS node re-injected
            with self.subTest(case="forbid_cas_node_reinserted", wf=wf):
                def mut_reinsert_cas(doc):
                    new_nid = doc["last_node_id"] + 1
                    new_lid = doc["last_link_id"] + 1
                    doc["last_node_id"] = new_nid
                    doc["last_link_id"] = new_lid
                    doc["nodes"].append({
                        "id": new_nid,
                        "type": FORBIDDEN_CAS_NODE_TYPE,
                        "pos": [2173, 390],
                        "size": [270, 82],
                        "mode": 0,
                        "inputs": [{"name": "images", "type": "IMAGE", "link": 36}],
                        "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [new_lid]}],
                        "properties": {"Node name for S&R": FORBIDDEN_CAS_NODE_TYPE},
                        "widgets_values": [0.25],
                    })
                    for l in doc["links"]:
                        if l[0] == 36:
                            l[3] = new_nid
                            l[4] = 0
                    doc["links"].append([new_lid, new_nid, 0, 19, 0, "IMAGE"])
                    cv = next(n for n in doc["nodes"] if n["id"] == 19)
                    cv["inputs"][0]["link"] = new_lid

                with self.assertRaisesRegex(ValueError, FORBIDDEN_CAS_NODE_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_reinsert_cas), self.schemas)

            with self.subTest(case="unwire_vaedecode_to_createvideo", wf=wf):
                def mut_unwire_vdec(doc):
                    vdec = next(n for n in doc["nodes"] if n["type"] == "VAEDecode")
                    cv = next(n for n in doc["nodes"] if n["type"] == "CreateVideo")
                    vdec["outputs"][0]["links"] = []
                    cv["inputs"][0]["link"] = None
                    doc["links"] = [l for l in doc["links"] if l[0] != 36]

                with self.assertRaises(ValueError):
                    validate_workflow(wf, self._mutate_doc(wf, mut_unwire_vdec), self.schemas)

            with self.subTest(case="wrong_vaedecode_link_id", wf=wf):
                def mut_wrong_lid(doc):
                    new_lid = doc["last_link_id"] + 1
                    doc["last_link_id"] = new_lid
                    vdec = next(n for n in doc["nodes"] if n["type"] == "VAEDecode")
                    cv = next(n for n in doc["nodes"] if n["type"] == "CreateVideo")
                    vdec["outputs"][0]["links"] = [new_lid]
                    cv["inputs"][0]["link"] = new_lid
                    for l in doc["links"]:
                        if l[0] == 36:
                            l[0] = new_lid

                with self.assertRaisesRegex(ValueError, "link 36"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wrong_lid), self.schemas)

        # (5) Flex double-sampling reverting schedule to standard or dropping schedule
        for wf in (
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
        ):
            for bad_wv, bad_wvn in (
                (["6", "standard"], {"steps": "6", "schedule": "standard"}),
                (["6"], {"steps": "6"}),
            ):
                with self.subTest(case="flex_double_bad_schedule", wf=wf, bad_wv=bad_wv):
                    def mut_flex_sched(doc, wv=bad_wv, wvn=bad_wvn):
                        sc = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                        sc["widgets_values"] = list(wv)
                        sc["widgets_values_named"] = dict(wvn)

                    with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_flex_sched), self.schemas)

        # (6) FL2VA & Ref2VA 4-step double-sampling mutated to QuantFuncH3FlexScheduler or wrong step counts
        for wf_4d in (
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
        ):
            with self.subTest(case="double_4step_mutated_to_flex_sched", wf=wf_4d):
                def mut_4d_flex(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    bs["type"] = H3_FLEX_SCHEDULER_TYPE
                    bs["inputs"] = [bs["inputs"][0]]
                    bs["widgets_values"] = ["8", "two_stage_sharp"]
                    bs["widgets_values_named"] = {"steps": "8", "schedule": "two_stage_sharp"}

                with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                    validate_workflow(wf_4d, self._mutate_doc(wf_4d, mut_4d_flex), self.schemas)

            with self.subTest(case="double_4step_reverted_to_8steps", wf=wf_4d):
                def mut_4d_steps(doc):
                    bs = next(n for n in doc["nodes"] if n["type"] == "BasicScheduler")
                    bs["widgets_values"] = ["simple", 8, 1]
                    bs["widgets_values_named"] = {"scheduler": "simple", "steps": 8, "denoise": 1}

                with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                    validate_workflow(wf_4d, self._mutate_doc(wf_4d, mut_4d_steps), self.schemas)

            for bad_split in (2, 3):
                with self.subTest(case=f"double_4step_reverted_split{bad_split}", wf=wf_4d):
                    def mut_4d_split(doc, bs=bad_split):
                        sp = next(n for n in doc["nodes"] if n["type"] == "SplitSigmas")
                        sp["widgets_values"] = [bs]
                        sp["widgets_values_named"] = {"step": bs}

                    with self.assertRaisesRegex(ValueError, "SplitSigmas"):
                        validate_workflow(wf_4d, self._mutate_doc(wf_4d, mut_4d_split), self.schemas)

    def test_mutation_h3_image_and_moss_image_rejected(self):
        # All 4 MiniMax-H3-Image & MOSS-Image workflows must fail-closed on contract drift
        loader_cases = (
            ("QuantFunc-MiniMaxH3-Image-t2i.json", "QuantFuncH3ImageLoader", "moss_image_sft_int8_convrot.safetensors"),
            ("QuantFunc-MiniMaxH3-Image-edit.json", "QuantFuncH3ImageLoader", "moss_image_sft_int8_convrot.safetensors"),
            ("QuantFunc-MOSS-Image-t2i.json", "QuantFuncMOSSImageLoader", "minimax_h3_image_pruned_int8_convrot.safetensors"),
            ("QuantFunc-MOSS-Image-edit.json", "QuantFuncMOSSImageLoader", "minimax_h3_image_pruned_int8_convrot.safetensors"),
        )
        for wf, lcls, wrong_xfm in loader_cases:
            for field, bad_val, pat in (
                ("transformer", wrong_xfm, "file_hints"),
                ("sparse_attn", "balanced", "sparse_attn"),
                ("quality_enhance", False, "quality_enhance"),
                ("pinned_memory", True, "pinned_memory"),
            ):
                with self.subTest(wf=wf, field=field):
                    idx = self._widget_index(lcls, field)

                    def mut_dial(doc, c=lcls, i=idx, v=bad_val):
                        next(n for n in doc["nodes"] if n["type"] == c)["widgets_values"][i] = v

                    with self.assertRaisesRegex(ValueError, pat):
                        validate_workflow(wf, self._mutate_doc(wf, mut_dial), self.schemas)

            vae_cls = "QuantFuncH3VAE" if wf.startswith("QuantFunc-MiniMaxH3-Image-") else "VAELoader"
            for node_type, mut_kind, pat in (
                (lcls, "drop_models", "properties.models"),
                (lcls, "bad_dir", "directory="),
                ("CLIPLoader", "drop_models", "properties.models"),
                (vae_cls, "drop_models", "properties.models"),
                ("SaveImage", "bypass", "SaveImage"),
            ):
                with self.subTest(wf=wf, node_type=node_type, mut_kind=mut_kind):
                    def mut_meta(doc, nt=node_type, mk=mut_kind):
                        node = next(n for n in doc["nodes"] if n["type"] == nt)
                        if mk == "drop_models":
                            node["properties"].pop("models", None)
                        elif mk == "bad_dir":
                            node["properties"]["models"][0]["directory"] = "checkpoints"
                        elif mk == "bypass":
                            node["mode"] = 4

                    with self.assertRaisesRegex(ValueError, pat):
                        validate_workflow(wf, self._mutate_doc(wf, mut_meta), self.schemas)

        def _unwire_image_1(doc, cond_type):
            li = next(n for n in doc["nodes"] if n.get("type") == "LoadImage")
            for cond in doc["nodes"]:
                if cond.get("type") != cond_type:
                    continue
                for inp in cond.get("inputs") or []:
                    if inp.get("name") == "images.image_1" and inp.get("link") is not None:
                        lid = inp["link"]
                        inp["link"] = None
                        doc["links"] = [l for l in doc["links"] if l[0] != lid]
                        for n in doc["nodes"]:
                            for out in n.get("outputs") or []:
                                if lid in (out.get("links") or []):
                                    out["links"] = [x for x in out["links"] if x != lid]
            new_nid = max(n["id"] for n in doc["nodes"]) + 1
            new_lid = doc.get("last_link_id", 100) + 1
            doc["last_node_id"] = new_nid
            doc["last_link_id"] = new_lid
            li["outputs"][0]["links"].append(new_lid)
            doc["links"].append([new_lid, li["id"], 0, new_nid, 0, "IMAGE"])
            doc["nodes"].append({
                "id": new_nid,
                "type": "PreviewImage",
                "mode": 0,
                "inputs": [{"name": "images", "type": "IMAGE", "link": new_lid}],
                "outputs": [],
                "properties": {"Node name for S&R": "PreviewImage"},
                "widgets_values": [],
            })

        # H3-Image specifics: CLIPLoader type, conditioning node, edit <Picture 1> & image_1, KSampler preset
        for h3_wf in ("QuantFunc-MiniMaxH3-Image-t2i.json", "QuantFunc-MiniMaxH3-Image-edit.json"):
            for case, fn, pat in (
                ("bad_clip_type", lambda d: next(n for n in d["nodes"] if n["type"] == "CLIPLoader")["widgets_values"].__setitem__(1, "flux"), "type != 'minimax'"),
                ("bypass_cond", lambda d: next(n for n in d["nodes"] if n["type"] == "MiniMaxH3ImageConditioning").__setitem__("mode", 4), "MiniMaxH3ImageConditioning"),
                ("bad_steps", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(2, 8), "KSampler"),
                ("bad_cfg", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(3, 3.0), "KSampler"),
                ("bad_sampler", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(4, "dpmpp_2m"), "KSampler"),
                ("bad_scheduler", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(5, "karras"), "KSampler"),
            ):
                with self.subTest(wf=h3_wf, case=case):
                    with self.assertRaisesRegex(ValueError, pat):
                        validate_workflow(h3_wf, self._mutate_doc(h3_wf, fn), self.schemas)

        h3_edit = "QuantFunc-MiniMaxH3-Image-edit.json"
        for case, fn, pat in (
            ("bypass_load_image", lambda d: next(n for n in d["nodes"] if n["type"] == "LoadImage").__setitem__("mode", 4), "LoadImage"),
            ("unwire_image_1", lambda d: _unwire_image_1(d, "MiniMaxH3ImageConditioning"), "images.image_1"),
            ("drop_picture_token", lambda d: next(n for n in d["nodes"] if n["type"] == "MiniMaxH3ImageConditioning")["widgets_values"].__setitem__(0, "Restyle under warm sunset lighting"), "<Picture 1>"),
        ):
            with self.subTest(wf=h3_edit, case=case):
                with self.assertRaisesRegex(ValueError, pat):
                    validate_workflow(h3_edit, self._mutate_doc(h3_edit, fn), self.schemas)

        # MOSS-Image specifics: CLIPLoader type, EmptyFlux2LatentImage, edit_format & image_1, KSampler preset
        for moss_wf in ("QuantFunc-MOSS-Image-t2i.json", "QuantFunc-MOSS-Image-edit.json"):
            for case, fn, pat in (
                ("bad_clip_type", lambda d: next(n for n in d["nodes"] if n["type"] == "CLIPLoader")["widgets_values"].__setitem__(1, "flux"), "type != 'moss_image'"),
                ("bad_latent_size", lambda d: next(n for n in d["nodes"] if n["type"] == "EmptyFlux2LatentImage")["widgets_values"].__setitem__(0, 512), "EmptyFlux2LatentImage"),
                ("bypass_empty_latent", lambda d: next(n for n in d["nodes"] if n["type"] == "EmptyFlux2LatentImage").__setitem__("mode", 4), "EmptyFlux2LatentImage"),
                ("bad_steps", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(2, 6), "KSampler"),
                ("bad_cfg", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(3, 1.0), "KSampler"),
                ("bad_sampler", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(4, "euler"), "KSampler"),
                ("bad_scheduler", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(5, "karras"), "KSampler"),
            ):
                with self.subTest(wf=moss_wf, case=case):
                    with self.assertRaisesRegex(ValueError, pat):
                        validate_workflow(moss_wf, self._mutate_doc(moss_wf, fn), self.schemas)

        moss_edit = "QuantFunc-MOSS-Image-edit.json"
        for case, fn, pat in (
            ("bypass_load_image", lambda d: next(n for n in d["nodes"] if n["type"] == "LoadImage").__setitem__("mode", 4), "LoadImage"),
            ("bad_edit_format", lambda d: next(n for n in d["nodes"] if n["type"] == "TextEncodeMOSSImageEdit")["widgets_values"].__setitem__(1, "invalid-edit-format"), "edit_format"),
            ("unwire_image_1", lambda d: _unwire_image_1(d, "TextEncodeMOSSImageEdit"), "images.image_1"),
        ):
            with self.subTest(wf=moss_edit, case=case):
                with self.assertRaisesRegex(ValueError, pat):
                    validate_workflow(moss_edit, self._mutate_doc(moss_edit, fn), self.schemas)

    def test_mutation_minimax_quantfunc_h3_vae_all_10_workflows(self):
        video_wfs = sorted(w for w in EXPECTED_WORKFLOWS if w.startswith("QuantFunc-MiniMaxH3-") and "Image-" not in w)
        image_wfs = sorted(w for w in EXPECTED_WORKFLOWS if w.startswith("QuantFunc-MiniMaxH3-Image-"))
        self.assertEqual((len(video_wfs), len(image_wfs)), (8, 2))

        for wf in video_wfs + image_wfs:
            is_video = wf in video_wfs

            def revert_type(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
                vae["type"] = "VAELoader"

            with self.subTest(wf=wf, case="revert_type_to_VAELoader"):
                with self.assertRaisesRegex(ValueError, "QuantFuncH3VAE"):
                    validate_workflow(wf, self._mutate_doc(wf, revert_type), self.schemas)

            def bad_sr(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
                vae["properties"]["Node name for S&R"] = "VAELoader"

            with self.subTest(wf=wf, case="stale_sr"):
                with self.assertRaisesRegex(ValueError, "S&R"):
                    validate_workflow(wf, self._mutate_doc(wf, bad_sr), self.schemas)

            def extra_widget(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
                vae["widgets_values"].extend(["auto", "auto"])

            with self.subTest(wf=wf, case="extra_optional_widgets"):
                with self.assertRaisesRegex(ValueError, "single vae_name widget"):
                    validate_workflow(wf, self._mutate_doc(wf, extra_widget), self.schemas)

            def drift_wvn(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
                vae["widgets_values_named"] = {"vae_name": vae["widgets_values"][0], "dtype": "auto"}

            with self.subTest(wf=wf, case="drift_widgets_values_named"):
                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, drift_wvn), self.schemas)

            def bloat_size(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
                vae["size"] = [vae["size"][0], 110]

            with self.subTest(wf=wf, case="bloated_height"):
                with self.assertRaisesRegex(ValueError, "58|size"):
                    validate_workflow(wf, self._mutate_doc(wf, bloat_size), self.schemas)

            def drop_note_mention(doc):
                note = next(n for n in doc["nodes"] if n["id"] == 1)
                txt = note["widgets_values"][0].replace("QuantFuncH3VAE", "VAELoader")
                note["widgets_values"][0] = txt
                note["widgets_values_named"]["text"] = txt

            with self.subTest(wf=wf, case="stale_note_VAELoader"):
                with self.assertRaisesRegex(ValueError, "QuantFuncH3VAE"):
                    validate_workflow(wf, self._mutate_doc(wf, drop_note_mention), self.schemas)

            if is_video:
                def upgrade_audio_vae(doc):
                    aud = next(n for n in doc["nodes"] if n["id"] == 5 and n["type"] == "VAELoader")
                    aud["type"] = "QuantFuncH3VAE"
                    aud["properties"]["Node name for S&R"] = "QuantFuncH3VAE"

                with self.subTest(wf=wf, case="audio_vae_must_stay_stock"):
                    with self.assertRaisesRegex(ValueError, "expected 1 QuantFuncH3VAE"):
                        validate_workflow(wf, self._mutate_doc(wf, upgrade_audio_vae), self.schemas)

                def stale_video_vae_title(doc):
                    vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
                    vae["title"] = "Load VAE (video)"

                with self.subTest(wf=wf, case="stale_video_vae_title"):
                    with self.assertRaisesRegex(ValueError, "QuantFunc Fast VAE \\(video\\)"):
                        validate_workflow(wf, self._mutate_doc(wf, stale_video_vae_title), self.schemas)

                def stale_the_vaes_note(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0].replace("the audio VAE", "the VAEs")
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.subTest(wf=wf, case="stale_the_vaes_note"):
                    with self.assertRaisesRegex(ValueError, "stale stock-VAE phrasing"):
                        validate_workflow(wf, self._mutate_doc(wf, stale_the_vaes_note), self.schemas)
            else:
                def stale_image_vae_display_name(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0].replace("QuantFunc Fast VAE", "QuantFunc MiniMax-H3 VAE")
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.subTest(wf=wf, case="stale_image_vae_display_name"):
                    with self.assertRaisesRegex(ValueError, "QuantFunc Fast VAE"):
                        validate_workflow(wf, self._mutate_doc(wf, stale_image_vae_display_name), self.schemas)

                def coexisting_stale_image_vae_name(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0] + "\nQuantFunc MiniMax-H3 VAE"
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.subTest(wf=wf, case="coexisting_stale_image_vae_name"):
                    with self.assertRaisesRegex(ValueError, "QuantFunc MiniMax-H3 VAE"):
                        validate_workflow(wf, self._mutate_doc(wf, coexisting_stale_image_vae_name), self.schemas)

                def drift_image_note_named(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    note["widgets_values_named"]["text"] = note["widgets_values"][0].replace(
                        "QuantFunc Fast VAE", "QuantFunc MiniMax-H3 VAE"
                    )

                with self.subTest(wf=wf, case="drift_image_note_named"):
                    with self.assertRaisesRegex(ValueError, "out of sync"):
                        validate_workflow(wf, self._mutate_doc(wf, drift_image_note_named), self.schemas)

    def test_mutation_pinned_memory_true_and_minimax_fast_vae_note_rejected(self):
        # 1) Krea-2 (single + both #2 and #9 loaders in double-sampling) pinned_memory=True rejected
        krea_idx = self._widget_index("QuantFuncKrea2Loader", "pinned_memory")
        for wf, node_idx in (
            ("QuantFunc-Krea2-t2i.json", 0),
            ("QuantFunc-Krea2-t2i-double-sampling.json", 0),
            ("QuantFunc-Krea2-t2i-double-sampling.json", 1),
        ):
            with self.subTest(wf=wf, loader_occ=node_idx):
                def mut_krea_pm(doc, occ=node_idx):
                    kloaders = [n for n in doc["nodes"] if n["type"] == "QuantFuncKrea2Loader"]
                    kloaders[occ]["widgets_values"][krea_idx] = True

                with self.assertRaisesRegex(ValueError, "pinned_memory"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_krea_pm), self.schemas)

        # 2) LTX-2.5 MarkdownNote reverting pinned_memory to default ON rejected
        for old_s, new_s in (
            ("`pinned_memory` is OFF by default.", "`pinned_memory` is ON by default."),
            ("`pinned_memory` 默认关闭。", "`pinned_memory` 默认开启。"),
        ):
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", reverted=new_s):
                def mut_ltx_pm_note(doc, o=old_s, n=new_s):
                    note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                    txt = note["widgets_values"][0].replace(o, n)
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.assertRaisesRegex(ValueError, "pinned_memory"):
                    validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", mut_ltx_pm_note), self.schemas)

        # 3) All 8 MiniMax-H3 video workflows: default vae_name locked to convrot, and note requires fast-vae-int8 + repo + sync
        video_wfs = sorted(w for w in EXPECTED_WORKFLOWS if w.startswith("QuantFunc-MiniMaxH3-") and "Image-" not in w)
        for wf in video_wfs:
            def swap_to_fast_vae(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3VAE")
                vae["widgets_values"][0] = H3_FAST_VIDEO_VAE_FILE
                vae["widgets_values_named"]["vae_name"] = H3_FAST_VIDEO_VAE_FILE

            with self.subTest(wf=wf, case="swap_default_to_fast_vae"):
                with self.assertRaisesRegex(ValueError, H3_VIDEO_VAE_FILE):
                    validate_workflow(wf, self._mutate_doc(wf, swap_to_fast_vae), self.schemas)

            for tok in (H3_FAST_VIDEO_VAE_FILE, H3_FAST_VAE_REPO):
                with self.subTest(wf=wf, case="strip_note_token", tok=tok):
                    def strip_tok(doc, t=tok):
                        note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                        txt = note["widgets_values"][0].replace(t, "REMOVED")
                        note["widgets_values"][0] = txt
                        note["widgets_values_named"]["text"] = txt

                    with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                        validate_workflow(wf, self._mutate_doc(wf, strip_tok), self.schemas)

            def desync_note(doc):
                note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                note["widgets_values_named"]["text"] = note["widgets_values"][0] + "\nextra"

            with self.subTest(wf=wf, case="note_wvn_desync"):
                with self.assertRaisesRegex(ValueError, "out of sync"):
                    validate_workflow(wf, self._mutate_doc(wf, desync_note), self.schemas)

    def _inject_standalone_cond_select(self, doc, spec):
        up = next(n for n in doc["nodes"] if n.get("type") == spec["upstream_type"] and n.get("mode", 0) == 0)
        cond_type, cond_slots = spec["cond_slots"][0]
        cnode = next(n for n in doc["nodes"] if n.get("type") == cond_type and n.get("mode", 0) == 0)
        links_by_id = {l[0]: l for l in doc["links"]}
        cin_by_name = {i["name"]: i for i in cnode["inputs"]}
        px_srcs = [links_by_id[cin_by_name[s]["link"]][1] for s in cond_slots]

        nid = doc["last_node_id"] + 1
        in_lid = doc["last_link_id"] + 1
        next_lid = in_lid
        out_lids = list(up["outputs"][0]["links"])
        up["outputs"][0]["links"] = [in_lid]
        for l in doc["links"]:
            if l[0] in out_lids:
                l[1] = nid
        doc["links"].append([in_lid, up["id"], 0, nid, 0, "MODEL"])

        inputs = [{"name": "model", "type": "MODEL", "link": in_lid}]
        nodes_by_id = {n["id"]: n for n in doc["nodes"]}
        for idx, slot_name in enumerate(COND_SELECT_PIXEL_SLOTS[:4]):
            link_val = None
            if idx < len(px_srcs):
                next_lid += 1
                src_id = px_srcs[idx]
                link_val = next_lid
                nodes_by_id[src_id]["outputs"][0]["links"].append(link_val)
                doc["links"].append([link_val, src_id, 0, nid, len(inputs), "IMAGE"])
            inputs.append({"name": slot_name, "type": "IMAGE", "shape": 7, "link": link_val})
        for mask_slot in COND_SELECT_MASK_SLOTS[:4]:
            inputs.append({"name": mask_slot, "type": "MASK", "shape": 7, "link": None})

        cs_node = {
            "id": nid,
            "type": COND_SELECT_NODE_TYPE,
            "pos": [3000, -1500],
            "size": [320, 390],
            "mode": 0,
            "inputs": inputs,
            "outputs": [{"name": "MODEL", "type": "MODEL", "links": out_lids}],
            "properties": {"Node name for S&R": COND_SELECT_NODE_TYPE},
            "widgets_values": list(spec["expected_widgets"]),
            "widgets_values_named": dict(zip(COND_SELECT_WIDGET_KEYS, spec["expected_widgets"])),
        }
        doc["nodes"].append(cs_node)
        doc["last_node_id"] = nid
        doc["last_link_id"] = next_lid
        return cs_node

    def test_mutation_cond_select_workflow_contracts_rejected(self):
        # 1) M08: ALL 20 shipped Layout 6 workflows MUST forbid standalone QuantFuncConditionSelect
        self.assertEqual(len(REFS_SPEEDUP_TRUE_WORKFLOWS), 13)
        self.assertEqual(len(REFS_SPEEDUP_FALSE_WORKFLOWS), 4)
        self.assertEqual(len(EXPECTED_WORKFLOWS - REFS_SPEEDUP_TRUE_WORKFLOWS - REFS_SPEEDUP_FALSE_WORKFLOWS), 3)
        for wf in sorted(EXPECTED_WORKFLOWS):
            with self.subTest(case="forbid_standalone_cs_on_shipped", wf=wf):
                def mut_inject_cs(doc):
                    src_node = next(
                        n for n in doc["nodes"]
                        if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
                    )
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    src_node["outputs"][0]["links"].append(lid)
                    doc["nodes"].append({
                        "id": nid,
                        "type": COND_SELECT_NODE_TYPE,
                        "pos": [2000, -1000],
                        "size": [320, 390],
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": []}],
                        "properties": {"Node name for S&R": COND_SELECT_NODE_TYPE},
                        "widgets_values": list(COND_SELECT_IMAGE_WIDGETS),
                    })
                    doc["links"].append([lid, src_node["id"], 0, nid, 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, f"must not contain {COND_SELECT_NODE_TYPE}"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_inject_cs), self.schemas)

        # 2) M08: All 13 reference workflows must enable Loader refs_speedup=True, carry note tokens, and fail on False / non-bool;
        #    all 4 T2I workflows with refs_speedup must stay False
        for wf in sorted(REFS_SPEEDUP_TRUE_WORKFLOWS):
            doc0 = json.loads(self.raw_workflows[wf])
            loader0 = next(
                n for n in doc0["nodes"]
                if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
            )
            rs_idx = self._widget_index(loader0["type"], "refs_speedup")
            with self.subTest(case="refs_speedup_disabled", wf=wf):
                def mut_rs_false(doc, idx=rs_idx):
                    ln = next(
                        n for n in doc["nodes"]
                        if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
                    )
                    ln["widgets_values"][idx] = False

                with self.assertRaisesRegex(ValueError, "refs_speedup"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_rs_false), self.schemas)

            with self.subTest(case="refs_speedup_non_bool", wf=wf):
                def mut_rs_int(doc, idx=rs_idx):
                    ln = next(
                        n for n in doc["nodes"]
                        if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
                    )
                    ln["widgets_values"][idx] = 1

                with self.assertRaisesRegex(ValueError, "strict bool"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_rs_int), self.schemas)

            for tok in ("refs_speedup", "Reference Speedup", "参考条件加速", COND_SELECT_NODE_TYPE):
                with self.subTest(case="strip_note_refs_tok", wf=wf, tok=tok):
                    def mut_strip_note(doc, t=tok):
                        note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
                        new_txt = note["widgets_values"][0].replace(t, "REMOVED")
                        note["widgets_values"][0] = new_txt
                        if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                            note["widgets_values_named"]["text"] = new_txt

                    with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_strip_note), self.schemas)

        for wf in sorted(REFS_SPEEDUP_FALSE_WORKFLOWS):
            doc0 = json.loads(self.raw_workflows[wf])
            loader0 = next(
                n for n in doc0["nodes"]
                if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
            )
            rs_idx = self._widget_index(loader0["type"], "refs_speedup")
            with self.subTest(case="t2i_refs_speedup_true_rejected", wf=wf):
                def mut_rs_true(doc, idx=rs_idx):
                    ln = next(
                        n for n in doc["nodes"]
                        if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
                    )
                    ln["widgets_values"][idx] = True

                with self.assertRaisesRegex(ValueError, "refs_speedup"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_rs_true), self.schemas)

        # 3) Double-sampling Stage 2 visual conditioning mismatch & Stage 1/2 order swap caught immediately
        for ds_wf, s2_type, s2_drop_slot, s2_swap_slot in (
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "QuantFuncH3ImageToVideoStage2", "last_frame", "first_frame"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "QuantFuncH3ReferenceToVideoStage2", "ref_images.ref_image_1", "ref_images.ref_image_0"),
        ):
            with self.subTest(case="stage2_ref_mismatch", wf=ds_wf):
                def mut_s2_drop(doc, stype=s2_type, sslot=s2_drop_slot):
                    s2 = next(n for n in doc["nodes"] if n["type"] == stype)
                    inp = next(i for i in s2["inputs"] if i["name"] == sslot)
                    old_lid = inp["link"]
                    inp["link"] = None
                    doc["links"] = [l for l in doc["links"] if l[0] != old_lid]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x != old_lid]

                with self.assertRaisesRegex(ValueError, f"{s2_type}.*missing wired visual reference slot"):
                    validate_workflow(ds_wf, self._mutate_doc(ds_wf, mut_s2_drop), self.schemas)

            with self.subTest(case="stage2_ref_order_swap", wf=ds_wf):
                def mut_s2_swap(doc, stype=s2_type, slot_a=s2_swap_slot, slot_b=s2_drop_slot):
                    s2 = next(n for n in doc["nodes"] if n["type"] == stype)
                    ia = next(idx for idx, i in enumerate(s2["inputs"]) if i["name"] == slot_a)
                    ib = next(idx for idx, i in enumerate(s2["inputs"]) if i["name"] == slot_b)
                    la, lb = s2["inputs"][ia]["link"], s2["inputs"][ib]["link"]
                    s2["inputs"][ia]["link"], s2["inputs"][ib]["link"] = lb, la
                    for l in doc["links"]:
                        if l[0] == la:
                            l[4] = ib
                        elif l[0] == lb:
                            l[4] = ia

                with self.assertRaisesRegex(ValueError, f"{s2_type}.*visual reference sources"):
                    validate_workflow(ds_wf, self._mutate_doc(ds_wf, mut_s2_swap), self.schemas)

        # 4) Synthetic standalone QuantFuncConditionSelect contract & dynamic 1..16 slot checks
        #    (a) Positive & Negative branches on synthetic copies across all 13 reference workflows
        for wf, spec in sorted(COND_SELECT_WORKFLOW_SPECS.items()):
            def _syn(mutator=None, w=wf, sp=spec):
                doc = copy.deepcopy(json.loads(self.raw_workflows[w]))
                self._inject_standalone_cond_select(doc, sp)
                if mutator is not None:
                    mutator(doc)
                return doc

            with self.subTest(case="synthetic_standalone_positive", wf=wf):
                _validate_standalone_cond_select(wf, _syn(), spec)

            with self.subTest(case="synthetic_bypass_cs", wf=wf):
                with self.assertRaisesRegex(ValueError, "active"):
                    _validate_standalone_cond_select(
                        wf, _syn(lambda d: next(n for n in d["nodes"] if n["type"] == COND_SELECT_NODE_TYPE).__setitem__("mode", 4)), spec
                    )

            with self.subTest(case="synthetic_bad_tail_steps", wf=wf):
                def mut_tail(doc):
                    cs = next(n for n in doc["nodes"] if n["type"] == COND_SELECT_NODE_TYPE)
                    bad_t = 3 if cs["widgets_values"][6] != 3 else 0
                    cs["widgets_values"][6] = bad_t
                    cs["widgets_values_named"]["dense_tail_steps"] = bad_t

                with self.assertRaisesRegex(ValueError, f"{COND_SELECT_NODE_TYPE}\\.dense_tail_steps"):
                    _validate_standalone_cond_select(wf, _syn(mut_tail), spec)

            if len(spec["cond_slots"][0][1]) == 2:
                with self.subTest(case="synthetic_swap_ref1_ref2", wf=wf):
                    def mut_swap_refs(doc):
                        cs = next(n for n in doc["nodes"] if n["type"] == COND_SELECT_NODE_TYPE)
                        i1 = next(idx for idx, i in enumerate(cs["inputs"]) if i["name"] == "reference_pixels")
                        i2 = next(idx for idx, i in enumerate(cs["inputs"]) if i["name"] == "reference_pixels_2")
                        l1, l2 = cs["inputs"][i1]["link"], cs["inputs"][i2]["link"]
                        cs["inputs"][i1]["link"], cs["inputs"][i2]["link"] = l2, l1
                        for l in doc["links"]:
                            if l[0] == l1:
                                l[4] = i2
                            elif l[0] == l2:
                                l[4] = i1

                    with self.assertRaisesRegex(ValueError, "reference_pixels sources"):
                        _validate_standalone_cond_select(wf, _syn(mut_swap_refs), spec)

        #    (b) Dynamic 1..16 slot contract branches on synthetic single-ref workflow copy:
        #        - Positive: compacted [model, reference_pixels, custom_keep_mask] passes
        #        - Negative: out-of-range/unknown slot (reference_pixels_17 / reference_pixels_0 / custom_keep_mask_17) rejected
        #        - Negative: missing base reference_pixels slot rejected
        compact_wf = "QuantFunc-QwenImage21-edit.json"
        compact_spec = COND_SELECT_WORKFLOW_SPECS[compact_wf]

        def _syn_compact(mutator=None):
            doc = copy.deepcopy(json.loads(self.raw_workflows[compact_wf]))
            self._inject_standalone_cond_select(doc, compact_spec)
            if mutator is not None:
                mutator(doc)
            return doc

        with self.subTest(case="compact_dynamic_slots_accepted", wf=compact_wf):
            def mut_compact(doc):
                cs = next(n for n in doc["nodes"] if n["type"] == COND_SELECT_NODE_TYPE)
                cs["inputs"] = [
                    i for i in cs["inputs"]
                    if i["name"] in ("model", "reference_pixels", "custom_keep_mask")
                ]

            _validate_standalone_cond_select(compact_wf, _syn_compact(mut_compact), compact_spec)

        for bad_slot in ("reference_pixels_17", "reference_pixels_0", "custom_keep_mask_17"):
            with self.subTest(case="unexpected_cs_slot_rejected", slot=bad_slot):
                def mut_bad_slot(doc, sname=bad_slot):
                    cs = next(n for n in doc["nodes"] if n["type"] == COND_SELECT_NODE_TYPE)
                    cs["inputs"].append({"name": sname, "type": "IMAGE", "shape": 7, "link": None})

                with self.assertRaisesRegex(ValueError, "unexpected input slot"):
                    _validate_standalone_cond_select(compact_wf, _syn_compact(mut_bad_slot), compact_spec)

        with self.subTest(case="missing_base_reference_pixels_rejected", wf=compact_wf):
            def mut_drop_base_px(doc):
                cs = next(n for n in doc["nodes"] if n["type"] == COND_SELECT_NODE_TYPE)
                idx = next(i for i, inp in enumerate(cs["inputs"]) if inp["name"] == "reference_pixels")
                old_lid = cs["inputs"][idx]["link"]
                cs["inputs"].pop(idx)
                doc["links"] = [l for l in doc["links"] if l[0] != old_lid]
                for l in doc["links"]:
                    if l[3] == cs["id"] and l[4] > idx:
                        l[4] -= 1
                for n in doc["nodes"]:
                    for out in n.get("outputs") or []:
                        out["links"] = [x for x in (out.get("links") or []) if x != old_lid]

            with self.assertRaisesRegex(ValueError, "missing input slot 'reference_pixels'"):
                _validate_standalone_cond_select(compact_wf, _syn_compact(mut_drop_base_px), compact_spec)


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    print(f"EXAMPLE_WORKFLOWS_CONTRACT: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
